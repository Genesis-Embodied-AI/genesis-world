"""The model, state and scratch of the collision detection of the rigid solver."""

import quadrants as qd

from genesis.engine.solvers.rigid.data import GEOMS, LINKS
from genesis.engine.state_change import StateChange
from genesis.utils.data import ENVS, WORKERS, Config, Data, DataKind, Size, field


# Sizes of the collision detection: the link pairs holding a valid geom pair, the valid geom pairs and those the
# broad phase keeps at most
VALID_LINK_PAIRS = Size("valid_link_pairs")
VALID_GEOM_PAIRS = Size("valid_geom_pairs")
BROAD_PAIRS = Size("broad_pairs")
# Contacts the narrow phase detects at most per environment, and per nonconvex pair
RAW_CONTACTS = Size("raw_contacts")
CONTACTS_PER_NONCONVEX_PAIR = Size("contacts_per_nonconvex_pair")
# A pair holds its first contact and its four perturbed ones (see N_PERTURBATIONS in narrowphase.py), or its first
# contact alone under the contact patch
CONTACT_SLOTS = Size("contact_slots")
# Threads of the terrain pass, each testing the prism under one triangle
TERRAIN_THREADS = Size("terrain_threads")

# The scratch of the box-box detection
BOX_BOX = "box_box"
# The warm start of the convex-convex detection, which alone reads the contact cache
WARM_START = "warm_start"
# The inputs of the differentiable contact detection, which the backward pass reads
DIFF_CONTACTS = "diff_contacts"
# The passes over the queued pairs (the split narrowphase and the terrain pass), the split narrowphase alone, and its
# perturbed detections
QUEUED_PASSES = "queued_passes"
SPLIT_NARROWPHASE = "split_narrowphase"
PERTURBED = "perturbed"
# The scratch of the link-pair contact pruning, read by the threads of the block running an environment
PRUNING = "pruning"
# The contact torque, solved when torsional or rolling friction is enabled
TORSIONAL_FRICTION = "torsional_friction"
# The scratch of the cooperative contact sort, which follows the cooperative pruning in the same block
COOP_SORT = "coop_sort"


class ContactData(
    Data,
    kind=DataKind.DERIVED,
    shape=(RAW_CONTACTS, ENVS),
    # The contact points follow the model as well, since the dynamic constraints are model data and drop the pairs of
    # the links they hold (see 'func_is_link_pair_bound').
    invalidated_by=(StateChange.GEOMETRY, StateChange.MODEL),
):
    """The contacts found in each environment: geoms, links, frame, friction, solver parameters and force."""

    geom_a_idx: qd.Tensor = field(int)
    geom_b_idx: qd.Tensor = field(int)
    normal: qd.Tensor = field((float, 3), grad=True)
    pos: qd.Tensor = field((float, 3), grad=True)
    penetration: qd.Tensor = field(float, grad=True)
    friction: qd.Tensor = field(float)
    friction_torsional: qd.Tensor = field(float)
    friction_rolling: qd.Tensor = field(float)
    sol_params: qd.Tensor = field((float, 7))
    # The force and contact torque (from torsional and rolling friction) are solved from the velocities as well
    force: qd.Tensor = field((float, 3), invalidated_by=(StateChange.GEOMETRY, StateChange.DYNAMICS, StateChange.MODEL))
    torque: qd.Tensor = field(
        (float, 3),
        invalidated_by=(StateChange.GEOMETRY, StateChange.DYNAMICS, StateChange.MODEL),
        labels=TORSIONAL_FRICTION,
    )
    link_a_idx: qd.Tensor = field(int)
    link_b_idx: qd.Tensor = field(int)
    pair_idx: qd.Tensor = field(int)


class DiffContactInput(Data, kind=DataKind.SCRATCH):
    """The inputs of the differentiable contact detection, from which the backward pass recomputes each contact."""

    geom_a_idx: qd.Tensor = field(int)
    geom_b_idx: qd.Tensor = field(int)
    # Local positions of the vertices of the two geoms defining the face of the Minkowski difference
    v1_a_local: qd.Tensor = field((float, 3))
    v2_a_local: qd.Tensor = field((float, 3))
    v3_a_local: qd.Tensor = field((float, 3))
    v1_b_local: qd.Tensor = field((float, 3))
    v2_b_local: qd.Tensor = field((float, 3))
    v3_b_local: qd.Tensor = field((float, 3))
    # Local positions of the vertices of the two geoms defining the support point of that face
    support_a_local: qd.Tensor = field((float, 3))
    support_b_local: qd.Tensor = field((float, 3))
    # Support core of the convex geom of a plane-convex contact (box vertex, sphere center, nearest capsule endpoint),
    # in its local frame
    core_local: qd.Tensor = field((float, 3))
    # Plane-convex contacts only: whether the detection clamped the penetration to zero (see
    # func_differentiable_plane_contact)
    has_zero_penetration: qd.Tensor = field(bool)
    ref_idx: qd.Tensor = field(int)
    # Analytic contacts only: the multi-contact detection that found the contact, 0 for the unperturbed one
    detection_idx: qd.Tensor = field(int)
    # Whether the forward and backward passes compute the contact stably
    is_valid: qd.Tensor = field(int)
    # Penetration depth weighting the contact, the input the gradients flow to
    penetration_ref: qd.Tensor = field(float, grad=True)


class SortBuffer(Data, kind=DataKind.STATE, shape=(2 * LINKS, ENVS)):
    """The sorted bounds of the link bounding boxes along the broadphase sweep axis, per environment."""

    value: qd.Tensor = field(float)
    link_idx: qd.Tensor = field(int)
    is_max: qd.Tensor = field(bool)


class ContactCache(Data, kind=DataKind.STATE, shape=(VALID_GEOM_PAIRS, ENVS), invalidated_by=(StateChange.GEOMETRY,)):
    """The contact normal and certified depth bound of each geom pair from earlier steps, in each environment.

    It warm-starts the next detection, until a write of the configuration leaves it stale (see 'Collider.reset').
    """

    normal: qd.Tensor = field((float, 3))
    # Lower bound on the overlap along every non-aligned frame axis when the contact normal was last verified, 0 out of
    # contact, which gates the fallback from MPR to GJK
    depth_bound: qd.Tensor = field(float)


class NarrowphaseWorkQueue(Data, kind=DataKind.SCRATCH, shape=(BROAD_PAIRS * ENVS,)):
    """The queue of geom pairs of the split narrowphase and terrain pass, with their raw contacts."""

    # The pair of every entry (see geom_pair_idx in ColliderInfo), queued for the multicontact pass, then for the
    # terrain pass, which runs after it
    env_idx: qd.Tensor = field(int, labels=QUEUED_PASSES)
    geom_a_idx: qd.Tensor = field(int, labels=QUEUED_PASSES)
    geom_b_idx: qd.Tensor = field(int, labels=QUEUED_PASSES)
    pair_idx: qd.Tensor = field(int, labels=QUEUED_PASSES)
    # Raw contacts of the multicontact pass, one slot per contact a pair can hold. The contact 0 pass stores the
    # first contact of the pair in slot 0, the detections of the pass store theirs in their own slot, and the gather
    # accepts them in slot order according to their status (see MULTICONTACT_SLOT in collider/constants.py). Under the
    # contact patch an entry holds slot 0 alone and no status.
    contact_pos: qd.Tensor = field((float, 3), shape=(BROAD_PAIRS * ENVS, CONTACT_SLOTS), labels=SPLIT_NARROWPHASE)
    contact_normal: qd.Tensor = field((float, 3), shape=(BROAD_PAIRS * ENVS, CONTACT_SLOTS), labels=SPLIT_NARROWPHASE)
    contact_penetration: qd.Tensor = field(float, shape=(BROAD_PAIRS * ENVS, CONTACT_SLOTS), labels=SPLIT_NARROWPHASE)
    contact_status: qd.Tensor = field(int, shape=(BROAD_PAIRS * ENVS, CONTACT_SLOTS), labels=PERTURBED)
    # Where contact 0 of the entry stands (see MULTICONTACT_ENTRY in collider/constants.py). The contact 0 pass leaves
    # it to Gilbert-Johnson-Keerthi (GJK) when the per-pair gate from Minkowski portal refinement (MPR) to GJK fired,
    # and each perturbed contact otherwise falls back from MPR to GJK.
    contact_0_status: qd.Tensor = field(int, labels=SPLIT_NARROWPHASE)
    # The number of pairs queued and claimed so far
    n_pairs_batch: qd.Tensor = field(int, shape=(1,), labels=QUEUED_PASSES)
    n_pairs_claimed_batch: qd.Tensor = field(int, shape=(1,), labels=QUEUED_PASSES)


# The pseudonormals, Morton-sorted vertex chunks, large-face index table, and pair flags of the non-convex narrowphase
NONCONVEX = "nonconvex"
NONCONVEX_VERTS = Size("nonconvex_verts")
NONCONVEX_FACES = Size("nonconvex_faces")
LARGE_FACES = Size("large_faces")
VERT_CHUNKS = Size("vert_chunks")


class ColliderState(Data, kind=DataKind.SCRATCH):
    """The collision detection state of each environment: broadphase buffers, contacts and their scratch."""

    sort_buffer: SortBuffer
    active_links_idx: qd.Tensor = field(int, shape=(LINKS, ENVS))
    # Bounding box of every link, the box of its frame moved with it (see func_collision_clear in broadphase.py)
    links_aabb_min: qd.Tensor = field((float, 3), shape=(LINKS, ENVS))
    links_aabb_max: qd.Tensor = field((float, 3), shape=(LINKS, ENVS))
    # Valid link pairs whose boxes overlap, by index into ColliderInfo.valid_link_pairs_idx
    n_broad_link_pairs: qd.Tensor = field(int, shape=(ENVS,))
    broad_link_pairs_idx: qd.Tensor = field(int, shape=(VALID_LINK_PAIRS, ENVS))
    n_broad_pairs: qd.Tensor = field(int, shape=(ENVS,))
    # The box-box detection: the patch points with their signed distances to the reference face, and the face, edges
    # and corners of the incident box in the frame of the reference face, after and before their projection onto it
    box_dist: qd.Tensor = field(float, shape=(CONTACTS_PER_NONCONVEX_PAIR, ENVS), labels=BOX_BOX)
    box_points: qd.Tensor = field((float, 3), shape=(CONTACTS_PER_NONCONVEX_PAIR, ENVS), labels=BOX_BOX)
    box_inc_face: qd.Tensor = field((float, 3), shape=(6, ENVS), labels=BOX_BOX)
    box_inc_edges: qd.Tensor = field((float, 6), shape=(4, ENVS), labels=BOX_BOX)
    box_inc_edges_unproj: qd.Tensor = field((float, 6), shape=(4, ENVS), labels=BOX_BOX)
    box_inc_face_unproj: qd.Tensor = field((float, 3), shape=(3, ENVS), labels=BOX_BOX)
    box_inc_corners_xy: qd.Tensor = field(float, shape=(4, 2, ENVS), labels=BOX_BOX)
    box_inc_corners_unproj: qd.Tensor = field((float, 3), shape=(4, ENVS), labels=BOX_BOX)
    # The obliquely truncated prism under the triangle every thread of the terrain pass tests, a core sample of the
    # terrain from 1 m below its lowest sample up to the triangle: its three bottom corners first, then the three top
    # corners above them. The pass reads its thread count from its shape.
    prism: qd.Tensor = field((float, 3), shape=(6, TERRAIN_THREADS))
    # See 'ContactData'
    n_contacts: qd.Tensor = field(
        int, shape=(ENVS,), kind=DataKind.DERIVED, invalidated_by=(StateChange.GEOMETRY, StateChange.MODEL)
    )
    # Kept contacts of the sleepers, at the front of the contact buffer with the identity permutation: a hibernated
    # link's contacts against fixed links and other sleepers are carried from step to step with the force of the last
    # solve they took part in, for the contact getters and the per-link contact force alone. Every per-step pass
    # (prune, sort, island edges, constraint rows, noslip) walks the live contacts after them,
    # [n_contacts_hibernated, n_contacts).
    n_contacts_hibernated: qd.Tensor = field(int, shape=(ENVS,), kind=DataKind.DERIVED)
    is_first_time: qd.Tensor = field(bool, shape=(ENVS,), kind=DataKind.STATE, invalidated_by=(StateChange.GEOMETRY,))
    contact_cache: ContactCache = field(labels=WARM_START)
    broad_pairs_idx: qd.Tensor = field((int, 2), shape=(BROAD_PAIRS, ENVS))
    contact_data: ContactData
    # Input data for differentiable contact detection used in the backward pass
    diff_contact_input: DiffContactInput = field(shape=(RAW_CONTACTS, ENVS), labels=DIFF_CONTACTS)
    # Compact worklist of non-plane contacts built by kernel_manual_narrowphase_plane_bw for the autodiff fallback
    nonplane_counts: qd.Tensor = field(int, shape=(2,), labels=DIFF_CONTACTS)
    nonplane_ref_idx: qd.Tensor = field(int, shape=(RAW_CONTACTS, ENVS), labels=DIFF_CONTACTS)
    nonplane_other_idx: qd.Tensor = field(int, shape=(RAW_CONTACTS, ENVS), labels=DIFF_CONTACTS)
    work_queue: NarrowphaseWorkQueue
    contact_sort_key: qd.Tensor = field(float, shape=(RAW_CONTACTS, ENVS))
    # The order of the contacts follows their points (see 'ContactData')
    contact_sort_idx: qd.Tensor = field(
        int, shape=(RAW_CONTACTS, ENVS), kind=DataKind.DERIVED, invalidated_by=(StateChange.GEOMETRY, StateChange.MODEL)
    )
    contact_proj_v: qd.Tensor = field(float, shape=(RAW_CONTACTS, ENVS), labels=PRUNING)
    contact_is_kept: qd.Tensor = field(int, shape=(RAW_CONTACTS, ENVS), labels=PRUNING)
    contact_hull_idx: qd.Tensor = field(int, shape=(RAW_CONTACTS, ENVS), labels=PRUNING)
    # Permutation of the (u, v) lexicographic sort of the cooperative contact deduplication (see
    # func_clamp_prune_contacts_coop)
    contact_lex_idx: qd.Tensor = field(int, shape=(RAW_CONTACTS, ENVS), labels=PRUNING)
    # The position of each contact in the input of the cooperative contact sort, which orders the contacts the sort ties
    # (see func_sort_contacts_coop_per_env)
    contact_sort_input_idx: qd.Tensor = field(int, shape=(RAW_CONTACTS, ENVS), labels=COOP_SORT)
    # Snapshot of n_contacts after the curved vertex pass so multi-split GPU face passes only scan completed contacts
    n_contacts_curved_verts: qd.Tensor = field(int, shape=(ENVS,), labels=NONCONVEX)


class MeshPseudonormals(Data, kind=DataKind.CONSTANT):
    """Precomputed pseudonormals, Morton-sorted vertex chunks, and large-face indices for non-convex pairs."""

    verts_pnormal: qd.Tensor = field((float, 3), shape=(NONCONVEX_VERTS,))
    edges_pnormal: qd.Tensor = field((float, 3), shape=(NONCONVEX_FACES, 3))
    # Offsets mapping global vertex/face indices into verts_pnormal and edges_pnormal for participating geoms
    geoms_vert_pnormal_start: qd.Tensor = field(int, shape=(GEOMS,))
    geoms_face_pnormal_start: qd.Tensor = field(int, shape=(GEOMS,))
    # MESH_REFINE_MODE per geom
    geoms_refine_mode: qd.Tensor = field(int, shape=(GEOMS,))
    # Per-geom slice into large_faces_idx for faces whose centroid-to-furthest-vertex radius exceeds 5% of the geom's
    # AABB diagonal (fewer than ~10 faces across the geom span, where interiors/edges can penetrate between vertices).
    geoms_large_face_start: qd.Tensor = field(int, shape=(GEOMS,))
    geoms_large_face_end: qd.Tensor = field(int, shape=(GEOMS,))
    large_faces_idx: qd.Tensor = field(int, shape=(LARGE_FACES,))
    # Morton-sorted vertex positions and pseudonormals stored as structure-of-arrays (3, NONCONVEX_VERTS) and grouped
    # into 32-vertex spatial chunks for coalesced, culled curved vertex scanning (indexed by geoms_vert_pnormal_start).
    curved_verts_pos: qd.Tensor = field(float, shape=(3, NONCONVEX_VERTS))
    curved_verts_pnormal: qd.Tensor = field(float, shape=(3, NONCONVEX_VERTS))
    vert_chunks_center: qd.Tensor = field((float, 3), shape=(VERT_CHUNKS,))
    vert_chunks_radius: qd.Tensor = field(float, shape=(VERT_CHUNKS,))
    geoms_vert_chunk_start: qd.Tensor = field(int, shape=(GEOMS,))
    geoms_vert_chunk_end: qd.Tensor = field(int, shape=(GEOMS,))


class ColliderConfig(Config):
    """The compile-time configuration of the kernels of the collision detection of the rigid solver."""

    has_terrain: bool
    has_convex_specialization: bool
    has_nonconvex_nonterrain: bool
    # Whether the link-pair contact pruning pass is compiled in, see its resolution in collider.py
    has_prunable_contacts: bool
    # Contacts a convex pair, a terrain pair and a nonconvex (vertex-versus-SDF) pair hold at most
    max_contacts_per_convex_pair: int
    max_contacts_per_terrain_pair: int
    max_contacts_per_nonconvex_pair: int
    ccd_algorithm: int
    # GPU core count, sizing the split narrow phase launches and scratch states
    n_gpu_cores: int


# Sizes of the scratch of Gilbert-Johnson-Keerthi (GJK) and of the expanding polytope algorithm (EPA): the vertices,
# faces, live faces (Euler bound 2V - 4) and horizon edges of the polytope, the contacts of a pair and the vertices of
# a contact polygon
POLYTOPE_VERTS = Size("polytope_verts")
POLYTOPE_FACES = Size("polytope_faces")
POLYTOPE_LIVE_FACES = 2 * POLYTOPE_VERTS - 4
POLYTOPE_HORIZONS = POLYTOPE_VERTS + 1
CONTACTS_PER_PAIR = Size("contacts_per_pair")
CONTACT_POLYGON_VERTS = Size("contact_polygon_verts")
# The arrays of the EPA, of the polygon-clipping contact patch, and of the GJK intersection test
EPA = "epa"
CONTACT_PATCH = "contact_patch"
INTERSECT = "intersect"


class MDVertex(Data, kind=DataKind.SCRATCH):
    """A vertex of the Minkowski difference."""

    pos_a: qd.Tensor = field((float, 3))
    pos_b: qd.Tensor = field((float, 3))
    local_pos_a: qd.Tensor = field((float, 3))
    local_pos_b: qd.Tensor = field((float, 3))
    vert_a_idx: qd.Tensor = field(int)
    vert_b_idx: qd.Tensor = field(int)
    mink: qd.Tensor = field((float, 3))


class GJKSimplex(Data, kind=DataKind.SCRATCH, shape=(WORKERS,)):
    """The vertex count of the Gilbert-Johnson-Keerthi (GJK) simplex of each worker."""

    n_verts: qd.Tensor = field(int)


class EPAPolytope(Data, kind=DataKind.SCRATCH, shape=(WORKERS,)):
    """The vertex, face and horizon counts of the expanding polytope algorithm (EPA) polytope of a worker."""

    n_verts: qd.Tensor = field(int)
    n_faces: qd.Tensor = field(int)
    n_map_faces: qd.Tensor = field(int)
    n_horizon_edges: qd.Tensor = field(int)


class EPAPolytopeFace(Data, kind=DataKind.SCRATCH, shape=(POLYTOPE_FACES, WORKERS)):
    """A face of the expanding polytope algorithm (EPA) polytope: packed vertices and neighbors, normal, distance."""

    # Three vertex indices packed in 8-bit fields (v0 | v1 << 8 | v2 << 16)
    verts_idx: qd.Tensor = field(int, labels=EPA)
    # Three neighbor face indices packed in 10-bit fields (a0 | a1 << 10 | a2 << 20)
    adj_idx: qd.Tensor = field(int, labels=EPA)
    normal: qd.Tensor = field((float, 3), labels=EPA)
    dist_sq: qd.Tensor = field(float, labels=EPA)
    map_idx: qd.Tensor = field(int, labels=EPA)
    is_visited: qd.Tensor = field(int, labels=DIFF_CONTACTS)


class ContactFace(Data, kind=DataKind.SCRATCH, shape=(CONTACT_POLYGON_VERTS, WORKERS)):
    """The vertices and normals of the contact faces of the two geoms of a contact patch, per worker."""

    pos_a: qd.Tensor = field((float, 3))
    pos_b: qd.Tensor = field((float, 3))
    endverts: qd.Tensor = field((float, 3))
    normal_a: qd.Tensor = field((float, 3))
    normal_b: qd.Tensor = field((float, 3))
    face_a_idx: qd.Tensor = field(int)
    face_b_idx: qd.Tensor = field(int)


class ContactNormal(Data, kind=DataKind.SCRATCH, shape=(CONTACT_POLYGON_VERTS, WORKERS)):
    """The candidate face or edge normals of a geom in the multi-contact detection by contact patch, per worker."""

    endverts: qd.Tensor = field((float, 3))
    normal: qd.Tensor = field((float, 3))
    face_idx: qd.Tensor = field(int)


class ContactHalfspace(Data, kind=DataKind.SCRATCH, shape=(CONTACT_POLYGON_VERTS, WORKERS)):
    """The halfspaces clipping the polygon of a contact patch, as a normal and a distance, per worker."""

    normal: qd.Tensor = field((float, 3))
    dist: qd.Tensor = field(float)


class Witness(Data, kind=DataKind.SCRATCH, shape=(CONTACTS_PER_PAIR, WORKERS)):
    """The witness points on the two geoms of each contact of a Gilbert-Johnson-Keerthi (GJK) detection, per worker."""

    point_a: qd.Tensor = field((float, 3))
    point_b: qd.Tensor = field((float, 3))


class GJKState(Data, kind=DataKind.SCRATCH):
    """
    The scratch of a detection by Gilbert-Johnson-Keerthi (GJK) and the expanding polytope algorithm (EPA), one column
    per worker 'i_wk': an environment, or a thread of a split narrowphase pass or of the terrain pass.

    The state of the overlap test alone leaves the arrays labeled EPA unused.
    """

    # GJK simplex
    support_mesh_prev_vertex_idx: qd.Tensor = field(int, shape=(2, WORKERS))
    simplex_verts: MDVertex = field(shape=(4, WORKERS))
    simplex: GJKSimplex
    last_searched_simplex_vertex_idx: qd.Tensor = field(int, shape=(WORKERS,))
    simplex_verts_intersect: MDVertex = field(shape=(4, WORKERS), labels=INTERSECT)
    n_simplex_verts: qd.Tensor = field(int, shape=(WORKERS,))
    # EPA polytope
    polytope: EPAPolytope = field(labels=EPA)
    polytope_verts: MDVertex = field(shape=(POLYTOPE_VERTS, WORKERS), labels=EPA)
    polytope_faces: EPAPolytopeFace
    polytope_map_faces_idx: qd.Tensor = field(int, shape=(POLYTOPE_LIVE_FACES, WORKERS), labels=EPA)
    # Horizon edges and DFS stack packed as (face_idx << 2) | edge_idx; each popped visible face marks itself deleted
    # and pushes at most 2 edges (3 for the seed), so simultaneous stack depth never exceeds POLYTOPE_LIVE_FACES + 2.
    polytope_horizon_edges: qd.Tensor = field(int, shape=(POLYTOPE_HORIZONS, WORKERS), labels=EPA)
    polytope_horizon_stack: qd.Tensor = field(int, shape=(POLYTOPE_LIVE_FACES + 2, WORKERS), labels=EPA)
    # Multi-contact detection by polygon clipping
    contact_faces: ContactFace = field(labels=CONTACT_PATCH)
    contact_normals: ContactNormal = field(labels=CONTACT_PATCH)
    contact_halfspaces: ContactHalfspace = field(labels=CONTACT_PATCH)
    contact_clipped_polygons: qd.Tensor = field(
        (float, 3), shape=(2, CONTACT_POLYGON_VERTS, WORKERS), labels=CONTACT_PATCH
    )
    has_manifold: qd.Tensor = field(bool, shape=(WORKERS,))
    # Results
    witness: Witness
    n_witnesses: qd.Tensor = field(int, shape=(WORKERS,))
    n_contacts: qd.Tensor = field(int, shape=(WORKERS,), labels=EPA)
    contact_pos: qd.Tensor = field((float, 3), shape=(CONTACTS_PER_PAIR, WORKERS), labels=EPA)
    normal: qd.Tensor = field((float, 3), shape=(CONTACTS_PER_PAIR, WORKERS), labels=EPA)
    is_col: qd.Tensor = field(bool, shape=(WORKERS,), labels=EPA)
    penetration: qd.Tensor = field(float, shape=(WORKERS,), labels=EPA)
    distance: qd.Tensor = field(float, shape=(WORKERS,))
    # The EPA polytope face nearest to the origin, -1 when EPA did not run, from whose support simplex the multi-contact
    # perturbation recovers the exact unperturbed normal
    nearest_face_idx: qd.Tensor = field(int, shape=(WORKERS,))
    # Differentiable contact detection
    diff_contact_input: DiffContactInput = field(shape=(CONTACTS_PER_PAIR, WORKERS), labels=DIFF_CONTACTS)
    n_diff_contact_inputs: qd.Tensor = field(int, shape=(WORKERS,), labels=EPA)
    diff_penetration: qd.Tensor = field(float, shape=(CONTACTS_PER_PAIR, WORKERS), labels=DIFF_CONTACTS)
    # Sum of squared norms of the two world support points of each polytope vertex, for the horizon flatness bound
    polytope_verts_support_norm_sq: qd.Tensor = field(float, shape=(POLYTOPE_VERTS, WORKERS), labels=EPA)


class GJKInfo(Data, kind=DataKind.CONSTANT, shape=()):
    """The tolerances and caps of Gilbert-Johnson-Keerthi (GJK) and the expanding polytope algorithm (EPA)."""

    max_contacts_per_pair: qd.Tensor = field(int)
    max_contact_polygon_verts: qd.Tensor = field(int)
    # Iteration caps of GJK and EPA
    max_iters_gjk: qd.Tensor = field(int)
    max_iters_epa: qd.Tensor = field(int)
    FLOAT_MIN: qd.Tensor = field(float)
    FLOAT_MIN_SQ: qd.Tensor = field(float)
    FLOAT_MAX: qd.Tensor = field(float)
    FLOAT_MAX_SQ: qd.Tensor = field(float)
    # Convergence tolerance of GJK and EPA on smooth geometries
    TOLERANCE: qd.Tensor = field(float)
    # Distance below which two geoms collide
    COLLISION_EPS: qd.Tensor = field(float)
    # Degeneracy measure (colinearity, coplanarity) below which safe GJK discards a simplex, degenerate simplices being
    # the main source of EPA errors
    SIMPLEX_MAX_DEGENERACY_SQ: qd.Tensor = field(float)
    max_polytope_faces: qd.Tensor = field(int)
    # Reprojection errors above which the projection of the origin onto a polytope face is rejected when computing the
    # witness points: the point rebuilt from its barycentric coordinates must match it. The relative error catches
    # degenerate faces, and the absolute one keeps the tiny faces of smooth geometries near convergence.
    POLYTOPE_MAX_REL_REPROJECTION_ERROR: qd.Tensor = field(float)
    POLYTOPE_MAX_ABS_REPROJECTION_ERROR: qd.Tensor = field(float)
    # Alignment tolerances of the normals of a face-face and an edge-face parallel contact
    CONTACT_FACE_TOL: qd.Tensor = field(float)
    CONTACT_EDGE_TOL: qd.Tensor = field(float)
    # Minimum squared sine of the corner angles of a valid face of the differentiable contact
    DIFF_CONTACT_MIN_FACE_SINE_SQ: qd.Tensor = field(float)


# The states GJK runs on: one per env for the single-kernel narrowphase, and those of the passes of the split
# narrowphase, one per thread, which the collider opts in as it runs them
class GJKScratch(Data, kind=DataKind.SCRATCH):
    main: GJKState = field(opt_in=True)
    contact_0: GJKState = field(opt_in=True)
    multicontact: GJKState = field(opt_in=True)


class GJKConfig(Config):
    """The compile-time configuration of the kernels of the Gilbert-Johnson-Keerthi (GJK) detection."""

    enable_contact_patch: bool


# The samples of the height field of the terrain
TERRAIN_ROWS = Size("terrain_rows")
TERRAIN_COLS = Size("terrain_cols")


class ColliderInfo(Data, kind=DataKind.CONSTANT):
    """The model of the collision detection: valid pairs, mesh pseudonormals, terrain, contact caps, tolerances."""

    mesh_pseudonormals: MeshPseudonormals = field(labels=NONCONVEX)
    # NONCONVEX_PAIR_FLAG bitmask per valid geom pair
    valid_pairs_nonconvex_flags: qd.Tensor = field(int, shape=(VALID_GEOM_PAIRS,), labels=NONCONVEX)
    # Index of the pair of geoms (i_ga, i_gb) among the valid geom pairs, -1 for an invalid pair
    geom_pair_idx: qd.Tensor = field(int, shape=(GEOMS, GEOMS))
    # Index of the pair of links (i_la, i_lb) in valid_link_pairs_idx, -1 for a pair without a valid geom pair
    link_pair_idx: qd.Tensor = field(int, shape=(LINKS, LINKS))
    # Lower and upper corners of the box of every link in its own frame, bounding the boxes of its geoms
    links_aabb0_min: qd.Tensor = field((float, 3), shape=(LINKS,))
    links_aabb0_max: qd.Tensor = field((float, 3), shape=(LINKS,))
    max_raw_contacts: qd.Tensor = field(int, shape=())
    max_broad_pairs: qd.Tensor = field(int, shape=())
    # Contacts per environment after pruning, which sizes the contact constraints of the constraint solve. Below
    # max_raw_contacts under contact pruning or the option 'max_contacts'.
    max_contacts: qd.Tensor = field(int, shape=())
    # Link pairs holding at least one valid geom pair, the link carrying most geoms first (see func_broad_phase_geoms)
    n_valid_link_pairs: qd.Tensor = field(int, shape=())
    valid_link_pairs_idx: qd.Tensor = field((int, 2), shape=(VALID_LINK_PAIRS,))
    terrain_hf: qd.Tensor = field(float, shape=(TERRAIN_ROWS, TERRAIN_COLS))
    terrain_shape: qd.Tensor = field(int, shape=(2,))
    terrain_scale: qd.Tensor = field(float, shape=(2,))
    # Lower and upper corners of the box of the terrain in its frame, from 1 m below its lowest sample
    terrain_aabb_min: qd.Tensor = field((float, 3), shape=())
    terrain_aabb_max: qd.Tensor = field((float, 3), shape=())
    # Perturbation and tolerance of the multi-contact detection
    MC_PERTURBATION: qd.Tensor = field(float, shape=())
    MC_TOLERANCE: qd.Tensor = field(float, shape=())
    # Tolerances of the differentiable contact
    DIFF_POS_TOLERANCE: qd.Tensor = field(float, shape=())
    DIFF_NORMAL_TOLERANCE: qd.Tensor = field(float, shape=())
    # Tolerances of the differentiable contact: the distance along its normal from a face to the support point, zero on
    # the boundary of the Minkowski difference, the excess of the distance from the origin to the face over the
    # expanding polytope algorithm (EPA) depth, and the excursion of the affine coordinates of the projection of the
    # origin outside [0, 1].
    # FIXME: Calibrate these values on real scenes.
    DIFF_CONTACT_EPS_BOUNDARY: qd.Tensor = field(float, shape=())
    DIFF_CONTACT_EPS_DISTANCE: qd.Tensor = field(float, shape=())
    DIFF_CONTACT_EPS_AFFINE: qd.Tensor = field(float, shape=())
    # Link-pair contact pruning
    contact_pruning_tolerance: qd.Tensor = field(float, shape=())
    PRUNE_DEEP_PENETRATION_RATIO: qd.Tensor = field(float, shape=())
