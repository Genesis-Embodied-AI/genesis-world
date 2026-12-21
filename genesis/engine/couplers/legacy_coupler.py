import math
from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import torch

import igl

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.sdf as sdf
from genesis.engine.boundaries import func_impose_cube_boundary
from genesis.engine.solvers.base_solver import CheckpointMixin, ErrnoMixin, SimulatorState
from genesis.engine.solvers.fem_solver import SURFACES, VERTICES, FEMInfo, FEMState
from genesis.engine.solvers.mpm_solver import (
    MPMInfo,
    MPMState,
    func_point_vel_after_collision_with_rigid_geom,
    func_point_vel_after_two_way_collision_with_rigid_geom,
    func_quadratic_bspline_stencil,
)
from genesis.engine.solvers.particle_solver import (
    ParticlesInfo,
    ParticlesState,
    func_add_particles_velocity,
    func_get_particles_momentum,
)
from genesis.engine.solvers.pbd_solver import PBDInfo, PBDState
from genesis.engine.solvers.rigid.abd.forward_dynamics import func_vel_at_point
from genesis.engine.solvers.rigid.abd.misc import func_add_external_wrench
from genesis.engine.solvers.rigid.data import (
    EntitiesInfo,
    GeomsInfo,
    GeomsState,
    LinksInfo,
    LinksState,
    RigidData,
    RigidInfo,
)
from genesis.engine.solvers.sph_solver import (
    SPHInfo,
    func_liquid_thickness,
    SPHState,
    func_cubic_kernel,
    func_cubic_kernel_derivative,
    func_reorder_particles,
    func_segment_dist,
    func_segment_volume,
)
from genesis.grad.bridge import reversed_with
from genesis.options.solvers import LegacyCouplerOptions
from genesis.repr_base import RBC
from genesis.utils.data import ENVS, Config, Data, DataItem, DataKind, Size, eoa, field, is_opted_in, iter_data, opt_in
from genesis.utils.geom import (
    PARTICLES,
    SpatialHashGrid,
    func_hash_cell_to_slot,
    func_hash_pos_to_cell,
    func_hash_sort_particles,
    func_hash_wrap_cell,
    hash_grid_sizes,
    qd_inv_transform_by_trans_quat,
    qd_quat_to_R,
    qd_rotvec_to_R,
    qd_rotvec_to_quat,
    qd_transform_by_quat_fast,
    qd_transform_by_quat,
    qd_transform_by_trans_quat,
)
from genesis.utils.misc import (
    BatchedMixin,
    BuildableMixin,
    get_gpu_core_count,
    qd_from_torch,
    qd_to_numpy,
    tensor_to_array,
)
from genesis.utils.raycast_qd import ray_aabb_intersection, ray_projection, ray_triangle_edges, triangle_face_normal
from genesis.utils.sdf import SDFInfo
from genesis.utils.simt import (
    ExactSums,
    func_exact_sum_add,
    func_exact_sum_take,
    requires_deterministic_accumulation,
    qd_block_max,
    qd_block_min,
    qd_block_scan,
    qd_block_shuffle,
    qd_block_sum,
    qd_segmented_sum,
    qd_slot_neighbors,
)

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity.rigid_geom import RigidGeom
    from genesis.engine.simulator import Simulator


PBD_PARTICLES = Size("pbd_particles")
# The arrays of the coupling of the rigid geoms with the PBD particles, which a scene without it leaves out
RIGID_PBD = "rigid_pbd"


# The segments of the surfaces of the FEM entities and of the rigid geoms, which a scene without their coupling with
# the SPH liquid leaves out
FEM_SPH = "fem_sph"
RIGID_SPH = "rigid_sph"
# The segments of the fixed rigid geoms other than the planes, which a scene without such geoms coupled with the SPH
# liquid leaves out
FIXED_SPH = "fixed_sph"
FIXED_SPH_PAIRS = "fixed_sph_pairs"
SPH_PARTICLES = Size("sph_particles")
FEM_SEGMENTS = Size("fem_segments")
RIGID_SEGMENTS = Size("rigid_segments")
FIXED_TRIS = Size("fixed_tris")
FIXED_CELLS_TRIS = Size("fixed_cells_tris")
FIXED_GEOMS = Size("fixed_geoms")
FIXED_CELLS = Size("fixed_cells")
FIXED_SPARSE_CELLS = Size("fixed_sparse_cells")
RIGID_LINKS = Size("rigid_links")
RIGID_GEOMS = Size("rigid_geoms")
# The points of the quadrature of a segment (see func_segment_volume)
QUAD_POINTS = Size("quad_points")
EDGE_NODES = Size("edge_nodes")


class SPHSegments(Data, kind=DataKind.SCRATCH, shape=(PARTICLES, ENVS)):
    """
    The segments of the moving boundaries of the SPH liquid over the current substep, triangles of the surfaces.

    The segments of the FEM entities come first, then those of the rigid geoms. The hash grid of the segments takes them
    for particles at their `centroid` (see SPHBoundaries).
    """

    # The corners of the segment of each sorted index of the hash grid of the segments, one per row, its unit normal,
    # which points into the liquid, its velocity, its area and the largest distance from its centroid to its corners,
    # the centroid and the activity being those of each segment. The particles read the segments around them in the
    # order of the hash grid, and the components take dimensions of their own, which the segments run along innermost,
    # so that the lanes reading neighbouring segments read neighbouring addresses (see _build_sph_boundaries).
    corners: qd.Tensor = field(float, shape=(PARTICLES, 3, 3, ENVS))
    normal: qd.Tensor = field(float, shape=(PARTICLES, 3, ENVS))
    centroid: qd.Tensor = field((float, 3))
    vel: qd.Tensor = field(float, shape=(PARTICLES, 3, ENVS))
    area: qd.Tensor = field(float)
    is_active: qd.Tensor = field(bool)
    extent: qd.Tensor = field(float)


class SPHBoundaries(Data, kind=DataKind.SCRATCH):
    """The surfaces of the FEM entities and of the rigid geoms as moving boundaries of the SPH liquid."""

    segments: SPHSegments
    # Rebuilt from the segments every substep
    hash_grid: SpatialHashGrid
    # The impulse that the SPH particles give each segment over the substep, which its surface takes
    segments_impulse: qd.Tensor = field((float, 3), shape=(PARTICLES, ENVS))
    # The barycentric coordinates and the weights of the points of the quadrature of a segment, Radon's 7-point rule on
    # the triangle, exact up to degree 5
    quad_points_bary: qd.Tensor = field((float, 3), shape=(QUAD_POINTS,), kind=DataKind.CONSTANT)
    quad_points_weight: qd.Tensor = field(float, shape=(QUAD_POINTS,), kind=DataKind.CONSTANT)
    # The surface triangle of each FEM segment, and the barycentric coordinates of its corners in the triangle
    fem_segments_tri_idx: qd.Tensor = field(int, shape=(FEM_SEGMENTS,), kind=DataKind.CONSTANT, labels=FEM_SPH)
    fem_segments_corners_bary: qd.Tensor = field(
        (float, (3, 3)), shape=(FEM_SEGMENTS,), kind=DataKind.CONSTANT, labels=FEM_SPH
    )
    # The FEM segments of each surface triangle span fem_tris_segment_start[i_f] to fem_tris_segment_start[i_f + 1]
    fem_tris_segment_start: qd.Tensor = field(int, shape=(SURFACES + 1,), kind=DataKind.CONSTANT, labels=FEM_SPH)
    # The geom of each rigid segment, and its corners in the frame of the geom, the fixed geoms aside but the planes
    rigid_segments_geom_idx: qd.Tensor = field(int, shape=(RIGID_SEGMENTS,), kind=DataKind.CONSTANT, labels=RIGID_SPH)
    rigid_segments_corners: qd.Tensor = field(
        (float, (3, 3)), shape=(RIGID_SEGMENTS,), kind=DataKind.CONSTANT, labels=RIGID_SPH
    )
    # Whether each geom takes part in each environment, the variants of a heterogeneous entity being active in some alone
    geoms_is_active: qd.Tensor = field(bool, shape=(RIGID_GEOMS, ENVS), kind=DataKind.CONSTANT)
    # Whether liquid lies around each segment over the substep
    segments_is_wet: qd.Tensor = field(bool, shape=(PARTICLES, ENVS))
    # The rest density of the densest liquid of the scene (see 'links_added_mass')
    rho0: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT, labels=RIGID_SPH)
    # The mass of a layer of liquid one particle thick over the wet segments of each rigid link. The pressure solve
    # holds the link velocity fixed, which can destabilize a link lighter than the liquid it drags. This mass adds
    # to the inertia of the link while gravity keeps acting on its true mass.
    # FIXME: The added mass also slows down the transients of a light link. Compensating it with the force of the added
    # mass at the previous acceleration of the link, which would restore them, makes the light thin links diverge again.
    links_added_mass: qd.Tensor = field(float, shape=(RIGID_LINKS, ENVS), labels=RIGID_SPH)
    # The added mass of each link summed over its segments, the same whatever the order of the segments
    links_added_mass_sums: ExactSums = field(labels=RIGID_SPH)
    # The largest extent of the segments of each environment over the substep, which bounds the reach of the particles
    # that look for the segments around them through the hash grid of their centroids
    segments_extent_max: qd.Tensor = field(float, shape=(ENVS,))
    # The boundary each segment belongs to. The geoms of a rigid link move together, so their segments form one
    # boundary: boundary i_l holds the geoms of rigid link i_l, fixed or moving, and each FEM entity forms one boundary
    # after those of the links. The approach velocity of a particle is bounded toward each boundary separately, so two
    # fixed links keep two boundaries.
    segments_boundary_idx: qd.Tensor = field(int, shape=(PARTICLES,), kind=DataKind.CONSTANT)
    # Fixed triangles stay in the local frame of the geom. Each integrates over its
    # three edges directly, with the same Gauss nodes and weights for all triangles.
    fixed_tris_corners: qd.Tensor = field(
        (float, (3, 3)), shape=(FIXED_TRIS,), kind=DataKind.CONSTANT, labels=FIXED_SPH
    )
    edge_nodes: qd.Tensor = field(float, shape=(EDGE_NODES,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    edge_weights: qd.Tensor = field(float, shape=(EDGE_NODES,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    # Triangles touching the support ball of any point of a cell, in triangle order
    fixed_cells_tri_reg: qd.Tensor = field(int, shape=(FIXED_CELLS_TRIS,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    # The index of each fixed geom among the rigid geoms, its boundary (see 'segments_boundary_idx'), the lower corner
    # of its grid, the number of cells of the grid along each axis and the largest extent of its segments
    fixed_geoms_idx: qd.Tensor = field(int, shape=(FIXED_GEOMS,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    fixed_geoms_boundary_idx: qd.Tensor = field(int, shape=(FIXED_GEOMS,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    fixed_geoms_grid_lower: qd.Tensor = field(
        (float, 3), shape=(FIXED_GEOMS,), kind=DataKind.CONSTANT, labels=FIXED_SPH
    )
    fixed_geoms_grid_res: qd.Tensor = field((int, 3), shape=(FIXED_GEOMS,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    # The width of the cells of the grids of the fixed geoms
    fixed_cell_size: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    # The cells of the fixed geoms, those of each geom spanning fixed_geoms_cell_start[i_fg] to
    # fixed_geoms_cell_start[i_fg + 1] in ascending order of their index in its grid, every cell of the grid of a dense
    # geom and those holding triangles of the others, whose indices in the grid of their geom are
    # fixed_sparse_cells_grid_idx[i_cell + fixed_geoms_sparse_cell_offset[i_fg]]. The triangles of each cell span
    # fixed_cells_tri_start[i_cell] to fixed_cells_tri_start[i_cell + 1].
    fixed_geoms_cell_start: qd.Tensor = field(int, shape=(FIXED_GEOMS + 1,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    fixed_geoms_is_dense: qd.Tensor = field(bool, shape=(FIXED_GEOMS,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    fixed_geoms_sparse_cell_offset: qd.Tensor = field(
        int, shape=(FIXED_GEOMS,), kind=DataKind.CONSTANT, labels=FIXED_SPH
    )
    fixed_sparse_cells_grid_idx: qd.Tensor = field(
        int, shape=(FIXED_SPARSE_CELLS,), kind=DataKind.CONSTANT, labels=FIXED_SPH
    )
    fixed_cells_tri_start: qd.Tensor = field(int, shape=(FIXED_CELLS + 1,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    # The fixed geoms whose box, widened by the support radius, overlaps the domain in each environment over the
    # substep, the first n_near_fixed_geoms[i_b] of them in ascending order (see kernel_select_sph_fixed_geoms)
    near_fixed_geoms_idx: qd.Tensor = field(int, shape=(FIXED_GEOMS, ENVS), labels=FIXED_SPH)
    n_near_fixed_geoms: qd.Tensor = field(int, shape=(ENVS,), labels=FIXED_SPH)
    links_drop_retention: qd.Tensor = field(float, shape=(RIGID_LINKS,), kind=DataKind.CONSTANT)
    # Number of particles that can exchange a contact impulse with each rigid link this substep
    links_n_contacts: qd.Tensor = field(int, shape=(RIGID_LINKS, ENVS), labels=RIGID_SPH)
    # Samples in the layer exchanging tangential stress with each link
    links_n_shear: qd.Tensor = field(int, shape=(RIGID_LINKS, ENVS), labels=RIGID_SPH)
    # The added inertia is a link-level approximation to the pressure response. A link
    # touching only free droplets has no pressure field to accelerate.
    links_has_pressure: qd.Tensor = field(int, shape=(RIGID_LINKS, ENVS), labels=RIGID_SPH)
    # The two signed distances and gradients of a particle touching exactly two fixed surfaces. Their
    # individual contributions survive the pressure solves, so the contact pass can skip a second traversal.
    has_fixed_pair: qd.Tensor = field(bool, shape=(SPH_PARTICLES, ENVS), labels=FIXED_SPH_PAIRS)
    pair_volume_grad: qd.Tensor = field((float, (2, 3)), shape=(SPH_PARTICLES, ENVS), labels=FIXED_SPH_PAIRS)
    pair_surface_dist: qd.Tensor = field((float, 2), shape=(SPH_PARTICLES, ENVS), labels=FIXED_SPH_PAIRS)

    # Rigid reaction can use a particle's total pressure and contact impulse when the link
    # never shares a kernel with another boundary.
    links_share_support: qd.Tensor = field(int, shape=(RIGID_LINKS, ENVS), labels=RIGID_SPH)
    # Only samples between opposing walls take a squeeze impulse
    links_n_film: qd.Tensor = field(int, shape=(RIGID_LINKS, ENVS), labels=RIGID_SPH)
    film_candidate: qd.Tensor = field(bool, shape=(SPH_PARTICLES, ENVS), labels=RIGID_SPH)
    # Relative approach speed for a crossing of a single rigid boundary after pressure
    crossing_speed: qd.Tensor = field(float, shape=(SPH_PARTICLES, ENVS))
    # Approach left after accounting for the rigid response to all particles
    approach_vel: qd.Tensor = field((float, 3), shape=(SPH_PARTICLES, ENVS))
    links_n_impacts: qd.Tensor = field(int, shape=(RIGID_LINKS, ENVS))
    impact_link: qd.Tensor = field(int, shape=(SPH_PARTICLES, ENVS))
    fixed_clearance: qd.Tensor = field(float, shape=(SPH_PARTICLES, ENVS))
    # About the segment centroid when several links share the particle's support
    segments_angular_impulse: qd.Tensor = field((float, 3), shape=(PARTICLES, ENVS), labels=RIGID_SPH)
    # The moving link hit first by a particle, independent of the pressure neighbors at step start
    swept_link: qd.Tensor = field(int, shape=(SPH_PARTICLES, ENVS))
    swept_shift: qd.Tensor = field((float, 3), shape=(SPH_PARTICLES, ENVS))
    links_sweep_rotation: qd.Tensor = field((float, (3, 3)), shape=(RIGID_LINKS, ENVS))


class LegacyCouplerState(Data, kind=DataKind.STATE):
    """
    Runtime state of the legacy coupler.

    The PBD particles animated by a rigid link follow the point `pbd_particles_attach_local_pos` of the link
    `pbd_particles_attach_link_idx`, -1 for none.
    """

    # The error flags of each env, which no kernel of the coupler raises (see 'ErrnoMixin.register_errors')
    errno: qd.Tensor = field(int, shape=(ENVS,))
    pbd_particles_attach_link_idx: qd.Tensor = field(int, shape=(PBD_PARTICLES, ENVS), labels=RIGID_PBD)
    pbd_particles_attach_local_pos: qd.Tensor = field((float, 3), shape=(PBD_PARTICLES, ENVS), labels=RIGID_PBD)


class LegacyCouplerInfo(Data, kind=DataKind.CONSTANT):
    """
    Model parameters of the legacy coupler.

    `INFLUENCE_MIN` is the influence of a rigid geom at a point below which the geom leaves the particle or vertex there
    untouched, and `animate_inv_dt` the inverse time step the particles attached to links are animated with, that of
    the PBD substep clamped to avoid large jerks. The cells of the MPM grid gather the SPH and PBD particles of a cube
    of `mpm_sph_stencil_size` and `mpm_pbd_stencil_size` cells of their hash grid. `SOFTNESS_MIN` bounds away from zero
    the coupling softness of a rigid geom, which its influence divides the distance by.
    """

    INFLUENCE_MIN: qd.Tensor = field(float, shape=())
    # The tolerance relative to the speed of a particle within which it meets a bound of its velocity (see
    # kernel_sph_boundaries_impulse)
    VELOCITY_TOL: qd.Tensor = field(float, shape=())
    # The determinant of the Gram matrix of unit normals below which they count as dependent (see
    # func_project_on_bounds)
    NORMALS_INDEPENDENCE_MIN: qd.Tensor = field(float, shape=())
    animate_inv_dt: qd.Tensor = field(float, shape=())
    SOFTNESS_MIN: qd.Tensor = field(float, shape=())
    mpm_sph_stencil_size: qd.Tensor = field(int, shape=())
    mpm_pbd_stencil_size: qd.Tensor = field(int, shape=())
    EPS: qd.Tensor = field(float, shape=())


class LegacyCouplerConfig(Config):
    """The couplings of the legacy coupler that its kernels compile in, between the solvers each one names."""

    has_rigid_mpm: bool
    has_rigid_sph: bool
    use_local_segments: bool
    # Whether the liquid queries a grid in the frame of each geom
    has_fixed_rigid_sph: bool
    has_fixed_sph_pairs: bool
    has_drop_retention: bool
    has_free_sph_box: bool
    use_midpoint_rotation: bool
    has_rigid_pbd: bool
    has_rigid_fem: bool
    has_mpm_sph: bool
    has_mpm_pbd: bool
    has_fem_mpm: bool
    has_fem_sph: bool
    # Whether the rigid links hold their info per environment (see 'RigidOptions.batch_links_info')
    batch_links_info: bool
    # Whether the SPH liquid sums its forces on the rigid links exactly (see 'cfrc_external_sums' in LinksState)
    is_external_wrench_exact: bool
    # Share particles across GPU lanes together with the SPH solver. Segments stay cooperative up to
    # 32 per core because only wet segments carry work.
    enable_cooperative_particles: bool
    enable_cooperative_segments: bool
    backend: int


def split_triangles(tris_verts_pos: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Split triangles by halving the longest edge of their parts until all the edges of the parts fit within a size.

    Return the triangle of each part and the barycentric coordinates of its corners in the triangle, the parts sorted by
    triangle.
    """
    n_tris = len(tris_verts_pos)
    parts_tri_idx, parts_bary = np.arange(n_tris), np.tile(np.eye(3), (n_tris, 1, 1))
    kept_parts = [(parts_tri_idx[:0], parts_bary[:0])]
    while len(parts_tri_idx) > 0:
        parts_verts_pos = parts_bary @ tris_verts_pos[parts_tri_idx]
        parts_edges_len = np.linalg.norm(parts_verts_pos - np.roll(parts_verts_pos, -1, axis=1), axis=-1)
        is_split = parts_edges_len.max(axis=-1) > size
        kept_parts.append((parts_tri_idx[~is_split], parts_bary[~is_split]))
        # The longest edge runs from the corner i_corner1 to the next one, i_corner2, opposite to the corner i_corner3
        i_corner1 = parts_edges_len[is_split].argmax(axis=-1)
        i_corner2, i_corner3 = (i_corner1 + 1) % 3, (i_corner1 + 2) % 3
        bary = parts_bary[is_split]
        idx = np.arange(len(bary))
        mid = 0.5 * (bary[idx, i_corner1] + bary[idx, i_corner2])
        parts_bary = np.concatenate(
            [
                np.stack([bary[idx, i_corner1], mid, bary[idx, i_corner3]], 1),
                np.stack([mid, bary[idx, i_corner2], bary[idx, i_corner3]], 1),
            ]
        )
        parts_tri_idx = np.tile(parts_tri_idx[is_split], 2)
    parts_tri_idx, parts_bary = [np.concatenate(arrays) for arrays in zip(*kept_parts)]
    parts_order = np.argsort(parts_tri_idx, kind="stable")
    return parts_tri_idx[parts_order], parts_bary[parts_order]


def clip_triangles(tris_verts_pos: np.ndarray, tris_verts_dist: np.ndarray) -> np.ndarray:
    """
    Clip triangles to the side of a plane where the signed distance to the plane is nonpositive.

    `tris_verts_dist` is the signed distance of each vertex of the triangles to the plane. Return the vertices of the
    triangles making up the clipped parts, wound as the triangle they come from.
    """
    is_in = tris_verts_dist < 0.0
    n_in = np.count_nonzero(is_in, axis=-1)
    # The vertices turn so that the first one lies alone on its side of the plane
    vert_first = np.where(n_in == 1, is_in.argmax(axis=-1), (~is_in).argmax(axis=-1))
    verts_order = (vert_first[:, None] + np.arange(3)) % 3
    verts_dist = np.take_along_axis(tris_verts_dist, verts_order, axis=-1)
    verts_pos = np.take_along_axis(tris_verts_pos, verts_order[..., None], axis=-2)
    # The points where the edges from the first vertex cross the plane, on the triangles that it cuts
    is_cut = (n_in == 1) | (n_in == 2)
    dists_diff = verts_dist[:, :1] - verts_dist[:, 1:]
    edges_param = np.divide(verts_dist[:, :1], dists_diff, out=np.zeros_like(dists_diff), where=is_cut[:, None])
    cross_pos = verts_pos[:, :1] + edges_param[..., None] * (verts_pos[:, 1:] - verts_pos[:, :1])
    # A triangle with two vertices inside keeps a quad, split in two triangles, the second one being empty when its
    # first vertex lies on the plane
    clipped_parts = (
        (n_in == 3, verts_pos),
        (n_in == 1, np.stack([verts_pos[:, 0], cross_pos[:, 0], cross_pos[:, 1]], axis=1)),
        (n_in == 2, np.stack([cross_pos[:, 0], verts_pos[:, 1], verts_pos[:, 2]], axis=1)),
        ((n_in == 2) & (verts_dist[:, 0] > 0.0), np.stack([cross_pos[:, 0], verts_pos[:, 2], cross_pos[:, 1]], axis=1)),
    )
    return np.concatenate([parts_verts_pos[is_kept] for is_kept, parts_verts_pos in clipped_parts])


class LegacyCoupler(BuildableMixin, BatchedMixin, ErrnoMixin, CheckpointMixin, RBC):
    """
    This class handles all the coupling between different solvers. LegacyCoupler will be deprecated in the future.
    """

    # Its whole state, the error flags and the PBD particles attached to rigid links, lives in the arrays 'data'
    # yields (see 'CheckpointMixin').
    is_checkpointable = True

    # ------------------------------------------------------------------------------------
    # --------------------------------- Initialization -----------------------------------
    # ------------------------------------------------------------------------------------

    def __init__(self, simulator: "Simulator", options: "LegacyCouplerOptions") -> None:
        self.sim = simulator
        self.options = options

        self.rigid_solver = self.sim.rigid_solver
        self.mpm_solver = self.sim.mpm_solver
        self.sph_solver = self.sim.sph_solver
        self.pbd_solver = self.sim.pbd_solver
        self.fem_solver = self.sim.fem_solver

        self.legacy_coupler_state: LegacyCouplerState | None = None
        self.legacy_coupler_info: LegacyCouplerInfo | None = None
        self.legacy_coupler_config: LegacyCouplerConfig | None = None
        self.sph_boundaries: SPHBoundaries | None = None

        # The MPM and PBD particles and the FEM vertices collide with the rigid geoms through their SDF
        opt_in(SDFInfo, cond=lambda: any([self.rigid_couplings[i] for i in (0, 2, 3)]))
        # The surfaces of the FEM entities and of the rigid geoms are moving boundaries of the SPH liquid
        opt_in(SPHState.boundary, cond=lambda: self.has_fem_sph or bool(self.rigid_sph_geoms))
        # Make the rigid reaction independent of the order in which wet segments reach the link
        opt_in(
            RigidData.dyn_state.links.cfrc_external_sums,
            cond=lambda: bool(self.rigid_sph_geoms) and requires_deterministic_accumulation(force=True),
        )

    @property
    def data(self) -> Iterator[DataItem]:
        """Yield every array the coupler holds, under the dotted name a checkpoint uses for it (see 'Solver.data')."""
        # A coupler whose build failed holds no array
        if self.legacy_coupler_state is None:
            return
        yield from iter_data(self, "legacy_coupler_state")
        yield from iter_data(self, "sph_boundaries")

    @property
    def has_fem_sph(self) -> bool:
        """Whether the surfaces of the FEM entities couple with the SPH liquid."""
        return self.fem_solver.is_active and self.sph_solver.is_active and self.options.fem_sph

    @property
    def rigid_sph_geoms(self) -> list["RigidGeom"]:
        """The rigid geoms that couple with the SPH liquid through their surface."""
        if not self.rigid_couplings[1]:
            return []
        # A plane bounds the liquid where the domain extends beyond it by more than the support radius. Otherwise, the
        # walls of the domain already bound the liquid there.
        domain_corners = np.stack(
            np.meshgrid(*zip(self.sph_solver.boundary_lower, self.sph_solver.boundary_upper), indexing="ij"), axis=-1
        ).reshape(-1, 3)
        rigid_sph_geoms = []
        links = self.rigid_solver.links
        for entity in self.rigid_solver.entities:
            for link in entity.links:
                for geom in link.geoms:
                    if not geom.needs_coup:
                        continue
                    if geom.type == gs.GEOM_TYPE.PLANE and link.is_fixed:
                        # This check precedes the rigid build. Compose the plane pose from the link descriptions.
                        variant_links = None
                        if link._variant_geom_ranges is not None:
                            for variant, (start, end) in zip(entity.desc.variants[1:], link._variant_geom_ranges[1:]):
                                if start <= geom.idx < end:
                                    variant_links = variant.links
                                    break
                        pos, quat = geom.init_pos, geom.init_quat
                        link_idx = link.idx
                        while link_idx >= 0:
                            ancestor = links[link_idx]
                            desc = ancestor.desc if variant_links is None else variant_links[ancestor.idx_local]
                            pos, quat = gu.transform_pos_quat_by_trans_quat(pos, quat, desc.pos, desc.quat)
                            link_idx = ancestor.parent_idx
                        normal = gu.transform_by_quat(geom.data[:3], quat)
                        distances = np.dot(domain_corners - pos, normal)
                        if distances.min() > -self.sph_solver.support_radius or distances.max() <= 0.0:
                            continue
                    rigid_sph_geoms.append(geom)
        return rigid_sph_geoms

    @property
    def rigid_couplings(self) -> tuple[bool, bool, bool, bool]:
        """Whether the rigid geoms couple with the MPM, SPH, PBD and FEM solvers, in this order."""
        return tuple(
            [
                self.rigid_solver.is_active and solver.is_active and is_enabled
                for solver, is_enabled in (
                    (self.mpm_solver, self.options.rigid_mpm),
                    (self.sph_solver, self.options.rigid_sph),
                    (self.pbd_solver, self.options.rigid_pbd),
                    (self.fem_solver, self.options.rigid_fem),
                )
            ]
        )

    @gs.assert_unbuilt
    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        has_rigid_mpm, _, has_rigid_pbd, has_rigid_fem = self.rigid_couplings
        has_mpm_sph = self.mpm_solver.is_active and self.sph_solver.is_active and self.options.mpm_sph
        has_mpm_pbd = self.mpm_solver.is_active and self.pbd_solver.is_active and self.options.mpm_pbd
        geoms = self.rigid_sph_geoms
        use_local_segments = not self.has_fem_sph and not any(geom.type == gs.GEOM_TYPE.PLANE for geom in geoms)
        has_free_sph_box = any(
            geom.type == gs.GEOM_TYPE.BOX
            and geom.entity.n_links == 1
            and geom.link.n_geoms == 1
            and geom.link.n_dofs == 6
            for geom in geoms
        )
        has_drop_retention = any(geom.entity.material.sph_drop_retention > 0.0 for geom in geoms)
        has_rigid_sph, has_fixed_rigid_sph, has_fixed_sph_pairs = self._build_sph_boundaries(
            geoms, use_local_segments, has_free_sph_box, has_drop_retention
        )
        n_segments = self.sph_boundaries.segments_impulse.shape[0] if has_rigid_sph or self.has_fem_sph else 0
        self.legacy_coupler_config = LegacyCouplerConfig(
            has_rigid_mpm=has_rigid_mpm,
            has_rigid_sph=has_rigid_sph,
            use_local_segments=has_rigid_sph and use_local_segments,
            has_fixed_rigid_sph=has_fixed_rigid_sph,
            has_fixed_sph_pairs=has_fixed_sph_pairs,
            has_drop_retention=has_drop_retention,
            has_free_sph_box=has_free_sph_box,
            use_midpoint_rotation=has_free_sph_box and self.rigid_solver.rigid_config.integrator != gs.integrator.Euler,
            has_rigid_pbd=has_rigid_pbd,
            has_rigid_fem=has_rigid_fem,
            has_mpm_sph=has_mpm_sph,
            has_mpm_pbd=has_mpm_pbd,
            has_fem_mpm=self.fem_solver.is_active and self.mpm_solver.is_active and self.options.fem_mpm,
            has_fem_sph=self.has_fem_sph,
            batch_links_info=self.rigid_solver.rigid_config.batch_links_info,
            is_external_wrench_exact=has_rigid_sph and is_opted_in(RigidData.dyn_state.links.cfrc_external_sums),
            enable_cooperative_particles=self.sph_solver.sph_config.log2_n_neighbor_lanes > 0,
            enable_cooperative_segments=0 < n_segments * self.n_envs_ <= 32 * get_gpu_core_count(),
            backend=gs.backend,
        )

        self.legacy_coupler_state = LegacyCouplerState(
            sizes=dict(pbd_particles=self.pbd_solver.n_particles, envs=self.n_envs_),
            env_first=False,
            unused=dict(rigid_pbd=not has_rigid_pbd),
        )
        if has_rigid_pbd:
            self.legacy_coupler_state.pbd_particles_attach_link_idx.fill(-1)
            self.legacy_coupler_state.pbd_particles_attach_local_pos.fill(0.0)
        self.register_errors(self.legacy_coupler_state.errno, {})

        # The cells of the MPM grid reach the particles of the hash grid cells they overlap, plus one on each side
        mpm_sph_stencil_size = mpm_pbd_stencil_size = 0
        if has_mpm_sph:
            mpm_sph_stencil_size = int(np.floor(self.mpm_solver.dx / self.sph_solver.hash_grid_cell_size) + 2)
        if has_mpm_pbd:
            mpm_pbd_stencil_size = int(np.floor(self.mpm_solver.dx / self.pbd_solver.hash_grid_cell_size) + 2)
        self.legacy_coupler_info = LegacyCouplerInfo(
            values=dict(
                INFLUENCE_MIN=0.1,
                VELOCITY_TOL=1e-6,
                NORMALS_INDEPENDENCE_MIN=1e-6,
                animate_inv_dt=min(1.0 / self.pbd_solver.substep_dt, 50.0),
                SOFTNESS_MIN=1e-10,
                mpm_sph_stencil_size=mpm_sph_stencil_size,
                mpm_pbd_stencil_size=mpm_pbd_stencil_size,
                EPS=gs.EPS,
            )
        )

        if self.legacy_coupler_config.has_rigid_mpm and self.mpm_solver.enable_CPIC:
            kernel_reset_mpm_rigid_normal(self.sim.sanitize_envs_idx(None), self.mpm_solver.mpm_state)
        self._is_built = True

    def destroy(self) -> None:
        self._is_built = False

    def _build_sph_boundaries(
        self,
        geoms: list["RigidGeom"],
        use_local_segments: bool,
        has_free_sph_box: bool,
        has_drop_retention: bool,
    ) -> tuple[bool, bool, bool]:
        """
        Build the segments of the moving boundaries of the SPH liquid.

        Return whether rigid geoms hold any, the fixed geoms other than the planes aside, and whether these fixed geoms
        hold any, and whether at least two distinct links have fixed triangle boundaries.
        """
        has_fem_sph = self.has_fem_sph
        if not (has_fem_sph or geoms):
            self.sph_boundaries = SPHBoundaries(unused=True)
            return False, False, False

        fem_tris_verts_pos = np.zeros((0, 3, 3), dtype=gs.np_float)
        if has_fem_sph:
            fem_tris_verts_pos = np.concatenate(
                [
                    tensor_to_array(entity.init_positions, dtype=gs.np_float)[entity.surface_triangles]
                    for entity in self.fem_solver.entities
                ]
            )
        fem_segments_tri_idx, fem_segments_corners_bary = split_triangles(
            fem_tris_verts_pos, self.sph_solver.particle_size
        )
        fem_tris_segment_start = np.concatenate(
            [[0], np.cumsum(np.bincount(fem_segments_tri_idx, minlength=len(fem_tris_verts_pos)))]
        )

        rigid_tris_verts_pos = np.zeros((0, 3, 3), dtype=gs.np_float)
        if geoms:
            rigid_tris_verts_pos = np.concatenate([geom.init_verts[geom.init_faces] for geom in geoms])
        rigid_tris_geom_idx = np.repeat(
            np.array([geom.idx for geom in geoms], dtype=gs.np_int), [len(geom.init_faces) for geom in geoms]
        )
        rigid_tris_is_fixed = np.repeat(
            np.array([geom.is_fixed for geom in geoms], dtype=bool), [len(geom.init_faces) for geom in geoms]
        )
        # The geoms of the variants of a heterogeneous entity are only active in some environments
        geoms_is_active = np.ones((self.rigid_solver.n_geoms, self.n_envs_), dtype=bool)
        for geom in geoms:
            if geom.active_envs_mask is not None:
                geoms_is_active[geom.idx] = tensor_to_array(geom.active_envs_mask)
        geoms_pos = qd_to_numpy(self.rigid_solver.dyn_state.geoms.pos, transpose=True)
        geoms_quat = qd_to_numpy(self.rigid_solver.dyn_state.geoms.quat, transpose=True)
        # The fixed geoms other than the planes may stand anywhere in each environment, so their triangles stay in the
        # frame of their geom (see 'fixed_tris_corners'). The planes take their segments apart.
        particle_size = self.sph_solver.particle_size
        rigid_tris_is_plane = np.repeat(
            np.array([geom.type == gs.GEOM_TYPE.PLANE for geom in geoms], dtype=bool),
            [len(geom.init_faces) for geom in geoms],
        )
        # Split long edges to bound the number of grid cells each fixed triangle overlaps
        # and the number of rows and columns each moving triangle needs.
        n_split_max = 16
        (tris_idx,) = np.nonzero(~rigid_tris_is_plane)
        parts_tri_idx, parts_bary = split_triangles(rigid_tris_verts_pos[tris_idx], n_split_max * particle_size)
        parts_idx = tris_idx[parts_tri_idx]
        tris_corners = np.einsum("nci,nij->ncj", parts_bary, rigid_tris_verts_pos[parts_idx])
        # The corners turn so that the first one faces the shortest edge, the winding kept
        tris_edges_len = np.linalg.norm(tris_corners - np.roll(tris_corners, -1, axis=1), axis=-1)
        corners_order = (tris_edges_len.argmin(axis=-1)[:, None] + 2 + np.arange(3)) % 3
        tris_corners = np.take_along_axis(tris_corners, corners_order[..., None], axis=1)
        tris_edges_len = np.linalg.norm(tris_corners - np.roll(tris_corners, -1, axis=1), axis=-1)
        # On rigid meshes the panel integral resolves the kernel inside the face.
        # The diameter bounds the span of the velocity samples used for the reaction.
        segment_size = 2.0 * self.sph_solver.support_radius if use_local_segments else particle_size
        n_regular = np.clip(np.ceil(tris_edges_len.max(axis=-1) / segment_size), 1, n_split_max).astype(gs.np_int)
        # The longest edge of the parts of each fan: along the rays, across them, and the diagonals of the cells beyond
        # the first row, the longest at the extreme cells
        fan_n_along, fan_n_across = [
            n.reshape(-1)
            for n in np.meshgrid(np.arange(1, n_split_max + 1), np.arange(1, n_split_max + 1), indexing="ij")
        ]
        tris_split = 256 * n_regular
        # A fan holds at least as many parts across as its opposite edge needs, times twice as many rows as its rays
        # need, so that only the triangles whose regular grid holds more parts look for a fan, the thin ones
        fan_n_parts_min = np.ceil(tris_edges_len[:, 1] / segment_size) * (
            2 * np.ceil(np.maximum(tris_edges_len[:, 0], tris_edges_len[:, 2]) / segment_size) - 1
        )
        (tris_thin_idx,) = np.nonzero(fan_n_parts_min < n_regular**2)
        for chunk in np.array_split(tris_thin_idx, max(1, len(tris_thin_idx) // 16384)):
            corners = tris_corners[chunk, None]
            ray_0, opposite = corners[..., 1, :] - corners[..., 0, :], corners[..., 2, :] - corners[..., 1, :]
            parts_edge_max = np.maximum(
                np.maximum(tris_edges_len[chunk, None, 0], tris_edges_len[chunk, None, 2]) / fan_n_along,
                tris_edges_len[chunk, None, 1] / fan_n_across,
            )
            for s_end in (2.0 / fan_n_along, np.ones(len(fan_n_along))):
                for t_start in (np.zeros(len(fan_n_across)), 1.0 - 1.0 / fan_n_across):
                    diagonal = (ray_0 + t_start[..., None] * opposite) / fan_n_along[..., None] + (
                        s_end[..., None] / fan_n_across[..., None]
                    ) * opposite
                    is_beyond_first_row = fan_n_along > 1
                    parts_edge_max = np.where(
                        is_beyond_first_row,
                        np.maximum(parts_edge_max, np.linalg.norm(diagonal, axis=-1)),
                        parts_edge_max,
                    )
            fan_n_parts = np.where(
                parts_edge_max <= segment_size * (1.0 + 1e-6),
                fan_n_across * (2 * fan_n_along - 1),
                np.inf,
            )
            i_fan = fan_n_parts.argmin(axis=-1)
            is_fan = fan_n_parts[np.arange(len(chunk)), i_fan] < n_regular[chunk] ** 2
            tris_split[chunk] = np.where(
                is_fan, 65536 + 256 * fan_n_along[i_fan] + fan_n_across[i_fan], 256 * n_regular[chunk]
            )
        # Orient regular grids from the corner with the widest angle to minimize skew.
        # The same cyclic ordering fixes the order of the edge sums on stationary faces.
        is_regular = tris_split < 65536
        tris_corners[is_regular] = np.take_along_axis(
            tris_corners[is_regular],
            ((tris_edges_len[is_regular].argmax(axis=-1)[:, None] + 2 + np.arange(3)) % 3)[..., None],
            axis=1,
        )
        # Moving segments enter the spatial hash every substep. Expand each grid once at build time,
        # in triangle order so neighboring segments still belong to the same link.
        is_fixed = rigid_tris_is_fixed[parts_idx]
        (moving_idx,) = np.nonzero(~is_fixed)
        moving_split = tris_split[moving_idx]
        n_along, n_across = moving_split // 256 % 256, moving_split % 256
        n_segments = np.where(n_across == 0, n_along**2, (2 * n_along - 1) * n_across)
        segment_tris = np.repeat(moving_idx, n_segments)
        local_idx = np.arange(len(segment_tris)) - np.repeat(np.cumsum(n_segments) - n_segments, n_segments)
        corners_grid = np.empty((len(segment_tris), 3, 2))
        for is_fan_grid in (False, True):
            mask = is_regular[segment_tris] != is_fan_grid
            grid = tris_split[segment_tris[mask]]
            along = (grid // 256 % 256)[:, None]
            part = local_idx[mask]
            if is_fan_grid:
                # The first row has one segment per column and every later row has two
                across = grid % 256
                row, col = np.divmod(part, across)
                is_down = (row % 2 == 1)[:, None]
                s_grid = ((row[:, None] + 1) // 2 + np.where(is_down, [0, 1, 0], [0, 1, 1])) / along
                t_grid = (col[:, None] + np.where(is_down, [0, 1, 1], [0, 0, 1])) / across[:, None]
                corners_grid[mask, :, 0] = s_grid * (1.0 - t_grid)
                corners_grid[mask, :, 1] = s_grid * t_grid
            else:
                # Row r of the regular grid has 2r + 1 segments, starting at index r squared
                row = np.floor(np.sqrt(part))
                col = part - row**2
                is_down = (col % 2 == 1)[:, None]
                corners_grid[mask, :, 0] = (
                    (row - col // 2)[:, None] + np.where(is_down, [0, 0, -1], [0, 1, 0])
                ) / along
                corners_grid[mask, :, 1] = ((col // 2)[:, None] + np.where(is_down, [0, 1, 1], [0, 0, 1])) / along
        corners_bary = np.concatenate([1.0 - corners_grid.sum(axis=-1, keepdims=True), corners_grid], axis=-1)
        segments_geom_idx_parts = [rigid_tris_geom_idx[parts_idx[segment_tris]]]
        segments_corners_parts = [corners_bary @ tris_corners[segment_tris]]

        # Register a fixed triangle in the cells of its box expanded by the kernel radius.
        # A query now visits just the cell of the particle, with no duplicate triangles.
        fixed_tris_corners = tris_corners[is_fixed]
        edge_nodes, edge_weights = np.polynomial.legendre.leggauss(8)
        grid_geoms = rigid_tris_geom_idx[parts_idx[is_fixed]]
        lower = fixed_tris_corners.min(axis=1) - self.sph_solver.support_radius
        upper = fixed_tris_corners.max(axis=1) + self.sph_solver.support_radius
        if use_local_segments:
            # Each mesh keeps its own index. Moving panels precede the fixed faces
            # in the registration, with the same indices as their reaction impulses.
            seg_corners = segments_corners_parts[0]
            grid_geoms = np.concatenate((segments_geom_idx_parts[0], grid_geoms))
            lower = np.concatenate((seg_corners.min(axis=1) - self.sph_solver.support_radius, lower))
            upper = np.concatenate((seg_corners.max(axis=1) + self.sph_solver.support_radius, upper))
        fixed_geoms_idx, fixed_tris_fixed_geom_idx = np.unique(grid_geoms, return_inverse=True)
        fixed_tris_fixed_geom_idx = fixed_tris_fixed_geom_idx.reshape(-1)
        fixed_cell_size = self.sph_solver.particle_size
        fixed_geoms_grid_lower = np.full((len(fixed_geoms_idx), 3), np.inf)
        fixed_geoms_grid_upper = np.full((len(fixed_geoms_idx), 3), -np.inf)
        np.minimum.at(fixed_geoms_grid_lower, fixed_tris_fixed_geom_idx, lower)
        np.maximum.at(fixed_geoms_grid_upper, fixed_tris_fixed_geom_idx, upper)
        fixed_geoms_grid_res = (
            np.floor((fixed_geoms_grid_upper - fixed_geoms_grid_lower) / fixed_cell_size).astype(gs.np_int) + 1
        )
        if max([math.prod(grid_res) for grid_res in fixed_geoms_grid_res.tolist()], default=0) >= 2**31:
            gs.raise_exception(
                "A fixed rigid geom coupled with the SPH liquid spans more cells of its grid than an index holds."
            )
        tris_grid_lower = fixed_geoms_grid_lower[fixed_tris_fixed_geom_idx]
        tris_grid_res = fixed_geoms_grid_res[fixed_tris_fixed_geom_idx]
        tris_cell_lo = np.floor((lower - tris_grid_lower) / fixed_cell_size).astype(gs.np_int)
        tris_cell_hi = np.floor((upper - tris_grid_lower) / fixed_cell_size).astype(gs.np_int)
        counts = tris_cell_hi - tris_cell_lo + 1
        n_cells = counts.prod(axis=1)
        if n_cells.sum() >= 2**31:
            gs.raise_exception("The fixed SPH boundaries need more triangle references than an index holds.")
        regs_tri_reg = np.repeat(np.arange(len(counts), dtype=gs.np_int), n_cells)
        offset = np.arange(len(regs_tri_reg)) - (n_cells.cumsum() - n_cells)[regs_tri_reg]
        ny, nz = counts[regs_tri_reg, 1], counts[regs_tri_reg, 2]
        regs_cell = tris_cell_lo[regs_tri_reg] + np.column_stack((offset // (ny * nz), offset // nz % ny, offset % nz))
        if use_local_segments:
            corners = np.concatenate((seg_corners, fixed_tris_corners))
            normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            lengths = np.linalg.norm(normals, axis=1)
            support = self.sph_solver.support_radius * lengths + 0.5 * fixed_cell_size * np.abs(normals).sum(axis=1)
            origin = tris_grid_lower + 0.5 * fixed_cell_size - corners[:, 0]
            kept = np.empty(len(regs_tri_reg), dtype=bool)
            for start in range(0, len(regs_tri_reg), 65536):
                span = slice(start, start + 65536)
                tri = regs_tri_reg[span]
                offset = origin[tri] + regs_cell[span] * fixed_cell_size
                kept[span] = np.abs(np.einsum("ni,ni->n", offset, normals[tri])) <= support[tri]
            regs_cell, regs_tri_reg = regs_cell[kept], regs_tri_reg[kept]
        regs_res = tris_grid_res[regs_tri_reg]
        regs_grid_idx = (regs_cell[:, 0] * regs_res[:, 1] + regs_cell[:, 1]) * regs_res[:, 2] + regs_cell[:, 2]
        regs_geom_idx = fixed_tris_fixed_geom_idx[regs_tri_reg]
        regs_order = np.lexsort((regs_grid_idx, regs_geom_idx))
        regs_geom_idx, regs_grid_idx, fixed_cells_tri_reg = [
            array[regs_order] for array in (regs_geom_idx, regs_grid_idx, regs_tri_reg)
        ]
        cells_reg_start = np.flatnonzero(
            (np.diff(regs_geom_idx, prepend=-1) != 0) | (np.diff(regs_grid_idx, prepend=-1) != 0)
        )
        cells_n_tris = np.diff(cells_reg_start, append=len(regs_order))
        cells_fixed_geom_idx, cells_grid_idx = regs_geom_idx[cells_reg_start], regs_grid_idx[cells_reg_start]
        # A geom whose grid holds at most 8 cells per cell holding parts keeps every cell of its grid, which a particle
        # finds at once, while the others keep the cells holding parts alone, found by bisection
        geoms_n_filled_cells = np.bincount(cells_fixed_geom_idx, minlength=len(fixed_geoms_idx))
        fixed_geoms_is_dense = fixed_geoms_grid_res.prod(axis=-1) <= 8 * geoms_n_filled_cells
        geoms_cells_n_tris, geoms_sparse_cells_grid_idx = [], []
        for i_fg, is_dense in enumerate(fixed_geoms_is_dense):
            is_geom_cell = cells_fixed_geom_idx == i_fg
            if is_dense:
                n_grid_cells = fixed_geoms_grid_res[i_fg].prod()
                geoms_cells_n_tris.append(
                    np.bincount(
                        cells_grid_idx[is_geom_cell], weights=cells_n_tris[is_geom_cell], minlength=n_grid_cells
                    ).astype(gs.np_int)
                )
                geoms_sparse_cells_grid_idx.append(cells_grid_idx[:0])
            else:
                geoms_cells_n_tris.append(cells_n_tris[is_geom_cell])
                geoms_sparse_cells_grid_idx.append(cells_grid_idx[is_geom_cell])
        geoms_n_cells = np.array([len(n_tris) for n_tris in geoms_cells_n_tris])
        fixed_geoms_cell_start = np.concatenate([[0], np.cumsum(geoms_n_cells)])
        geoms_n_sparse_cells = np.array([len(grid_idx) for grid_idx in geoms_sparse_cells_grid_idx])
        fixed_geoms_sparse_cell_offset = (
            np.cumsum(geoms_n_sparse_cells) - geoms_n_sparse_cells - fixed_geoms_cell_start[:-1]
        )
        fixed_sparse_cells_grid_idx = np.concatenate([np.zeros(0, dtype=gs.np_int), *geoms_sparse_cells_grid_idx])
        fixed_cells_tri_start = np.concatenate(
            [[0], np.cumsum(np.concatenate([np.zeros(0, dtype=gs.np_int), *geoms_cells_n_tris]))]
        )

        # A plane bounds the half-space behind it, which the walls of the domain cut, their ghost particles standing for
        # the liquid beyond them (see func_wall_volume). The segments of the plane cover the boundary of the solid behind
        # it within the domain, so that the kernel volume of the walls and that of the plane add up without overlap: the
        # plane within the domain, wound about its normal into the liquid, and the faces of the domain behind the plane,
        # wound about their normal out of the domain. These faces stop at the support radius from the plane, beyond which
        # no particle in front of the plane reaches them.
        boundary_lower, boundary_upper = self.sph_solver.boundary_lower, self.sph_solver.boundary_upper
        domain_corners_pos = np.stack(
            np.meshgrid(*zip(boundary_lower, boundary_upper), indexing="ij"), axis=-1
        ).reshape((-1, 3))
        # The corner 4 * i_x + 2 * i_y + i_z lies at the upper bound along the axes whose index is one. The edges of the
        # domain join the corners that differ along one axis, and its faces are split in two triangles.
        domain_edges = np.array(
            [
                [i_corner, i_corner | axis_bit]
                for axis_bit in (1, 2, 4)
                for i_corner in range(8)
                if not i_corner & axis_bit
            ]
        )
        domain_faces_verts_pos = domain_corners_pos[
            np.array(
                [
                    [0, 1, 3],
                    [0, 3, 2],
                    [4, 6, 7],
                    [4, 7, 5],
                    [0, 4, 5],
                    [0, 5, 1],
                    [2, 3, 7],
                    [2, 7, 6],
                    [0, 2, 6],
                    [0, 6, 4],
                    [1, 5, 7],
                    [1, 7, 3],
                ]
            )
        ]
        for geom in geoms:
            if geom.type == gs.GEOM_TYPE.PLANE:
                # Each plane must be clipped in the frame of an environment where its variant is active.
                if geom.active_envs_idx is not None and not len(geom.active_envs_idx):
                    continue
                i_env = 0 if geom.active_envs_idx is None else geom.active_envs_idx[0]
                geom_pos, geom_quat = geoms_pos[i_env, geom.idx], geoms_quat[i_env, geom.idx]
                normal = gu.transform_by_quat(geom.data[:3], geom_quat)
                # The plane cuts the domain along the convex polygon through the points where it crosses the edges of
                # the domain, fanned out in triangles from its first vertex by their angle about the normal of the plane
                edges_verts_dist = ((domain_corners_pos - geom_pos) @ normal)[domain_edges]
                edges_verts_pos = domain_corners_pos[domain_edges]
                is_crossed = (edges_verts_dist[:, 0] < 0.0) != (edges_verts_dist[:, 1] < 0.0)
                edges_dist, edges_pos = edges_verts_dist[is_crossed], edges_verts_pos[is_crossed]
                edges_param = edges_dist[:, :1] / (edges_dist[:, :1] - edges_dist[:, 1:])
                polygon_pos = np.unique(edges_pos[:, 0] + edges_param * (edges_pos[:, 1] - edges_pos[:, 0]), axis=0)
                polygon_offsets = polygon_pos - polygon_pos.mean(axis=0)
                tangent = polygon_offsets[0] / np.linalg.norm(polygon_offsets[0])
                polygon_pos = polygon_pos[
                    np.argsort(
                        np.arctan2(polygon_offsets @ np.cross(normal, tangent), polygon_offsets @ tangent),
                        kind="stable",
                    )
                ]
                plane_tris_verts_pos = np.stack(
                    [
                        np.broadcast_to(polygon_pos[0], (len(polygon_pos) - 2, 3)),
                        polygon_pos[1:-1],
                        polygon_pos[2:],
                    ],
                    axis=1,
                )
                faces_tris_verts_pos = clip_triangles(
                    domain_faces_verts_pos, (domain_faces_verts_pos - geom_pos) @ normal
                )
                faces_tris_verts_pos = clip_triangles(
                    faces_tris_verts_pos,
                    -self.sph_solver.support_radius - (faces_tris_verts_pos - geom_pos) @ normal,
                )
                boundary_tris_verts_pos = np.concatenate([plane_tris_verts_pos, faces_tris_verts_pos])
                tri_idx, corners_bary = split_triangles(boundary_tris_verts_pos, self.sph_solver.particle_size)
                segments_corners_parts.append(
                    gu.inv_transform_by_trans_quat(corners_bary @ boundary_tris_verts_pos[tri_idx], geom_pos, geom_quat)
                )
                segments_geom_idx_parts.append(np.full(len(tri_idx), geom.idx, dtype=gs.np_int))
        rigid_segments_geom_idx = np.concatenate(segments_geom_idx_parts)
        rigid_segments_corners = np.concatenate(segments_corners_parts)
        has_rigid_sph, has_fixed_rigid_sph = len(rigid_segments_geom_idx) > 0, len(fixed_geoms_idx) > 0

        # Radon's 7-point rule on the triangle, exact up to degree 5
        sqrt_15 = math.sqrt(15.0)
        a_1, b_1 = (9.0 - 2.0 * sqrt_15) / 21.0, (6.0 + sqrt_15) / 21.0
        a_2, b_2 = (9.0 + 2.0 * sqrt_15) / 21.0, (6.0 - sqrt_15) / 21.0
        quad_points_bary = np.array(
            [
                [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                [a_1, b_1, b_1],
                [b_1, a_1, b_1],
                [b_1, b_1, a_1],
                [a_2, b_2, b_2],
                [b_2, a_2, b_2],
                [b_2, b_2, a_2],
            ],
            dtype=gs.np_float,
        )
        quad_points_weight = np.array(
            [9.0 / 40.0, *[(155.0 + sqrt_15) / 1200.0] * 3, *[(155.0 - sqrt_15) / 1200.0] * 3], dtype=gs.np_float
        )

        geoms_boundary_idx = np.array([geom.link.idx for geom in self.rigid_solver.geoms], dtype=gs.np_int)
        fixed_boundary_idx = geoms_boundary_idx[fixed_geoms_idx]
        has_fixed_sph_pairs = len(np.unique(fixed_boundary_idx)) > 1
        self.sph_boundaries = SPHBoundaries(
            sizes=dict(
                sph_particles=self.sph_solver.n_particles,
                particles=len(fem_segments_tri_idx) + len(rigid_segments_geom_idx),
                envs=self.n_envs_,
                quad_points=len(quad_points_weight),
                edge_nodes=len(edge_nodes),
                fem_segments=len(fem_segments_tri_idx),
                surfaces=len(fem_tris_verts_pos),
                rigid_segments=len(rigid_segments_geom_idx),
                fixed_tris=len(fixed_tris_corners),
                fixed_cells_tris=len(fixed_cells_tri_reg),
                fixed_geoms=len(fixed_geoms_idx),
                fixed_cells=len(fixed_cells_tri_start) - 1,
                fixed_sparse_cells=len(fixed_sparse_cells_grid_idx),
                rigid_links=self.rigid_solver.n_links,
                rigid_geoms=self.rigid_solver.n_geoms,
                exact_sum_slots=self.rigid_solver.n_links,
                exact_sum_bins=3,
                **hash_grid_sizes(1 if use_local_segments else math.prod(self.sph_solver.hash_grid_res)),
            ),
            values=dict(
                hash_grid=dict(cell_size=self.sph_solver.hash_grid_cell_size, grid_res=self.sph_solver.hash_grid_res),
                fixed_cell_size=fixed_cell_size,
                rho0=max([entity.material.rho for entity in self.sph_solver.entities]),
            ),
            # The lanes of a subgroup read the segments of one environment side by side
            layout={
                SPHBoundaries.segments.corners: (3, 1, 2, 0),
                (SPHBoundaries.segments.normal, SPHBoundaries.segments.vel): (2, 1, 0),
            },
            env_first={
                (
                    SPHBoundaries.segments.centroid,
                    SPHBoundaries.segments.area,
                    SPHBoundaries.segments.is_active,
                    SPHBoundaries.segments.extent,
                ): True,
                (
                    SPHBoundaries.hash_grid,
                    SPHBoundaries.segments_impulse,
                    SPHBoundaries.segments_angular_impulse,
                    SPHBoundaries.geoms_is_active,
                    SPHBoundaries.segments_is_wet,
                    SPHBoundaries.links_added_mass,
                    SPHBoundaries.near_fixed_geoms_idx,
                ): False,
            },
            unused={
                FEM_SPH: not has_fem_sph,
                RIGID_SPH: not has_rigid_sph,
                FIXED_SPH: not has_fixed_rigid_sph,
                FIXED_SPH_PAIRS: not has_fixed_sph_pairs,
                SPHBoundaries.links_drop_retention: not has_drop_retention,
                (
                    SPHBoundaries.approach_vel,
                    SPHBoundaries.links_n_impacts,
                ): not (has_free_sph_box or (has_rigid_sph and use_local_segments)),
                (SPHBoundaries.swept_link, SPHBoundaries.swept_shift, SPHBoundaries.links_sweep_rotation): not (
                    has_rigid_sph and use_local_segments
                ),
                (
                    SPHBoundaries.impact_link,
                    SPHBoundaries.fixed_clearance,
                ): not has_free_sph_box,
                (SPHBoundaries.geoms_is_active, SPHBoundaries.crossing_speed): not (
                    has_rigid_sph or has_fixed_rigid_sph
                ),
            },
        )
        if has_drop_retention:
            retention = np.array(
                [link.entity.material.sph_drop_retention for link in self.rigid_solver.links], dtype=gs.np_float
            )
            self.sph_boundaries.links_drop_retention.from_numpy(retention)
        self.sph_boundaries.quad_points_bary.from_numpy(quad_points_bary)
        fem_tris_entity_idx = np.repeat(
            np.arange(len(self.fem_solver.entities)),
            [len(entity.surface_triangles) for entity in self.fem_solver.entities],
        )
        segments_boundary_idx = np.concatenate(
            [
                self.rigid_solver.n_links + fem_tris_entity_idx[fem_segments_tri_idx],
                geoms_boundary_idx[rigid_segments_geom_idx],
            ]
        )
        # The fixed geoms may bound the liquid alone, their segments lying apart (see 'fixed_tris_corners')
        if len(segments_boundary_idx) > 0:
            self.sph_boundaries.segments_boundary_idx.from_numpy(segments_boundary_idx.astype(gs.np_int))
        self.sph_boundaries.quad_points_weight.from_numpy(quad_points_weight)
        if has_fem_sph:
            self.sph_boundaries.fem_segments_tri_idx.from_numpy(fem_segments_tri_idx.astype(gs.np_int))
            self.sph_boundaries.fem_segments_corners_bary.from_numpy(fem_segments_corners_bary.astype(gs.np_float))
            self.sph_boundaries.fem_tris_segment_start.from_numpy(fem_tris_segment_start.astype(gs.np_int))
        if has_rigid_sph:
            self.sph_boundaries.rigid_segments_geom_idx.from_numpy(rigid_segments_geom_idx)
            self.sph_boundaries.rigid_segments_corners.from_numpy(rigid_segments_corners.astype(gs.np_float))
            # Units from 2^-40 kg up to 2^24 kg, 2^32 apart (see ExactSums)
            self.sph_boundaries.links_added_mass_sums.bins_unit.from_numpy(
                2.0 ** np.array([-40.0, -8.0, 24.0], dtype=gs.np_float)
            )
        if has_fixed_rigid_sph:
            # FIXME: quadrants#1100 - from_numpy holds as much memory as it uploads on a unified-memory GPU, so these
            # arrays, scaling with the area of the fixed geoms, go through their zero-copy view.
            for array, values in (
                (self.sph_boundaries.fixed_tris_corners, fixed_tris_corners),
                (self.sph_boundaries.edge_nodes, edge_nodes),
                (self.sph_boundaries.edge_weights, edge_weights),
                (self.sph_boundaries.fixed_cells_tri_reg, fixed_cells_tri_reg),
                (self.sph_boundaries.fixed_geoms_idx, fixed_geoms_idx),
                (self.sph_boundaries.fixed_geoms_boundary_idx, fixed_boundary_idx),
                (self.sph_boundaries.fixed_geoms_grid_lower, fixed_geoms_grid_lower),
                (self.sph_boundaries.fixed_geoms_grid_res, fixed_geoms_grid_res),
                (self.sph_boundaries.fixed_geoms_is_dense, fixed_geoms_is_dense),
                (self.sph_boundaries.fixed_geoms_cell_start, fixed_geoms_cell_start),
                (self.sph_boundaries.fixed_geoms_sparse_cell_offset, fixed_geoms_sparse_cell_offset),
                (self.sph_boundaries.fixed_cells_tri_start, fixed_cells_tri_start),
            ):
                if len(values) > 0:
                    qd_from_torch(array, torch.from_numpy(values))
            if len(fixed_sparse_cells_grid_idx) > 0:
                qd_from_torch(
                    self.sph_boundaries.fixed_sparse_cells_grid_idx, torch.from_numpy(fixed_sparse_cells_grid_idx)
                )
            if gs.use_zerocopy.is_supported and gs.backend == gs.metal:
                torch.mps.synchronize()
        if has_rigid_sph or has_fixed_rigid_sph:
            self.sph_boundaries.geoms_is_active.from_numpy(geoms_is_active)

        # The liquid sampled inside a coupled rigid geom or FEM entity, or closer to its surface than the half particle
        # size at which liquid rests against a wall, would start within its boundary, which pushes it out at once at any
        # speed, so it is removed. Their surfaces at rest form one triangle soup, signed by its winding number.
        # The open surfaces of the terrains and the planes bound no volume of liquid, the samplers placing the liquid
        # that rests on them at the half particle size of the removal. The environments sharing the same active geoms
        # are handled together.
        rigid_tris_is_closed = ~np.isin(
            np.repeat([geom.type for geom in geoms], [len(geom.init_faces) for geom in geoms]),
            (gs.GEOM_TYPE.TERRAIN, gs.GEOM_TYPE.PLANE),
        )
        particles_pos = qd_to_numpy(self.sph_solver.sph_state.particles.pos, transpose=True)[0]
        offset = 0.5 * self.sph_solver.particle_size
        # A regular sample rests exactly at the offset. Its stored world position and the surface it
        # rests on each round at simulation precision before the distance query in double precision.
        distance_tol = np.finfo(gs.np_float).eps * (np.linalg.norm(particles_pos, axis=1) + offset)
        is_inside = np.zeros((len(particles_pos), self.n_envs_), dtype=bool)
        # The variants of a heterogeneous entity may start at other poses in the environments where they are active, so
        # each group of environments takes the poses of its first one
        tris_is_active, envs_tris_group = np.unique(geoms_is_active[rigid_tris_geom_idx].T, axis=0, return_inverse=True)
        for i_group, tris_is_active_group in enumerate(tris_is_active):
            i_env = np.flatnonzero(envs_tris_group.reshape(-1) == i_group)[0]
            group_tris_verts_pos_world = gu.transform_by_trans_quat(
                rigid_tris_verts_pos,
                geoms_pos[i_env, rigid_tris_geom_idx, None],
                geoms_quat[i_env, rigid_tris_geom_idx, None],
            )
            closed_tris_verts_pos = np.concatenate(
                [fem_tris_verts_pos, group_tris_verts_pos_world[tris_is_active_group & rigid_tris_is_closed]]
            )
            if len(closed_tris_verts_pos) == 0:
                continue
            signed_dist, _, closest, _ = igl.signed_distance(
                particles_pos.astype(np.float64),
                closed_tris_verts_pos.reshape((-1, 3)).astype(np.float64),
                np.arange(closed_tris_verts_pos.size // 3, dtype=np.int64).reshape((-1, 3)),
                sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER,
            )
            # Fast winding numbers approximate the sign with a continuous value. Its magnitude
            # scales the signed distance, so use the closest point for the distance itself.
            particles_dist = np.linalg.norm(particles_pos - closest, axis=1)
            is_displaced = (signed_dist < 0.0) | (particles_dist + distance_tol < offset)
            is_inside[:, envs_tris_group.reshape(-1) == i_group] = is_displaced[:, None]
        for entity in self.sph_solver.entities:
            n_inside = np.count_nonzero(
                is_inside[entity.particle_start : entity.particle_start + entity.n_particles], axis=0
            ).max()
            if n_inside > 0:
                gs.logger.warning(
                    f"{n_inside} particles of the SPH entity {entity.uid} lie inside rigid geoms or FEM "
                    "entities coupled with the liquid, which displace them: they are removed, a volume of "
                    f"{n_inside * self.sph_solver.particle_volume:.3g} m^3."
                )
        if is_inside.any():
            particles_is_active = tensor_to_array(self.sph_solver.get_particles_active()) & ~is_inside.T
            self.sph_solver.set_particles_active(particles_is_active if self.n_envs > 0 else particles_is_active[0])
        return has_rigid_sph, has_fixed_rigid_sph, has_fixed_sph_pairs

    def reset(self, envs_idx=None) -> None:
        # The MPM particles keep the rigid normals they saw in their state, which 'set_state' writes back before the
        # restart, so the restart leaves them as restored.
        pass

    # ------------------------------------------------------------------------------------
    # ------------------------------ PBD particles on links -------------------------------
    # ------------------------------------------------------------------------------------

    def attach_pbd_particles_to_link(self, particles_idx: torch.Tensor, envs_idx: torch.Tensor, link_idx: int) -> None:
        """Animate some PBD particles by a rigid link, keeping their current offset to it."""
        kernel_attach_pbd_to_rigid_link(
            particles_idx,
            envs_idx,
            link_idx,
            self.pbd_solver.pbd_state,
            self.rigid_solver.dyn_state.links,
            self.legacy_coupler_state,
        )

    def detach_pbd_particles(self, particles_idx: torch.Tensor, envs_idx: torch.Tensor) -> None:
        """Detach some PBD particles from the links animating them."""
        kernel_detach_pbd_from_rigid_link(particles_idx, envs_idx, self.legacy_coupler_state)

    # ------------------------------------------------------------------------------------
    # ------------------------------------ stepping --------------------------------------
    # ------------------------------------------------------------------------------------

    def preprocess(self) -> None:
        if self.sph_solver.sph_config.has_boundary:
            if self.legacy_coupler_config.has_fixed_rigid_sph:
                kernel_select_sph_fixed_geoms(
                    self.rigid_solver.dyn_state.geoms,
                    self.sph_boundaries,
                    self.sph_solver.sph_info,
                    self.legacy_coupler_info,
                )
            kernel_prepare_sph_boundaries(
                self.fem_solver.fem_state,
                self.sph_solver.sph_state,
                self.rigid_solver.dyn_state.geoms,
                self.rigid_solver.dyn_state.links,
                self.sph_boundaries,
                self.fem_solver.fem_info,
                self.sph_solver.sph_info,
                self.rigid_solver.dyn_info.geoms,
                self.rigid_solver.dyn_info.links,
                self.rigid_solver.dyn_info.entities,
                self.legacy_coupler_info,
                self.legacy_coupler_config,
            )

            # The rigid solver consumes external forces in its pre-coupling step. Solve against the current
            # boundary velocities and apply the reaction before the links advance, all in the same substep.
            self.sph_solver.advance_velocity()
            if self.legacy_coupler_config.has_rigid_sph or self.legacy_coupler_config.has_fixed_rigid_sph:
                kernel_sph_crossings(
                    self.sph_solver.sph_state,
                    self.rigid_solver.dyn_state.geoms,
                    self.rigid_solver.dyn_state.links,
                    self.sph_boundaries,
                    self.sph_solver.sph_info,
                    self.rigid_solver.dyn_info.geoms,
                    self.rigid_solver.dyn_info.links,
                    self.legacy_coupler_info,
                    self.legacy_coupler_config,
                )
            kernel_sph_boundary_contacts(
                self.sph_solver.sph_state,
                self.rigid_solver.dyn_state.geoms,
                self.rigid_solver.dyn_state.links,
                self.sph_boundaries,
                self.sph_solver.sph_info,
                self.rigid_solver.dyn_info.geoms,
                self.rigid_solver.dyn_info.links,
                self.rigid_solver.dyn_info.entities,
                self.legacy_coupler_info,
                self.legacy_coupler_config,
            )
            if self.legacy_coupler_config.has_fixed_rigid_sph:
                kernel_sweep_sph_walls(
                    self.sph_solver.sph_state,
                    self.rigid_solver.dyn_state.geoms,
                    self.rigid_solver.dyn_state.links,
                    self.sph_boundaries,
                    self.sph_solver.sph_info,
                    self.rigid_solver.dyn_info.geoms,
                    self.rigid_solver.dyn_info.links,
                    self.rigid_solver.dyn_info.entities,
                    self.legacy_coupler_info,
                    self.legacy_coupler_config,
                )
            kernel_sph_boundaries_impulse(
                self.sph_solver.sph_state,
                self.rigid_solver.dyn_state.links,
                self.sph_boundaries,
                self.sph_solver.sph_info,
                self.rigid_solver.dyn_info.links,
                self.legacy_coupler_config,
            )
            # The normal end-of-substep flush comes after rigid integration. Make the exact sums
            # available at the same point as the forces accumulated directly on the links.
            if self.legacy_coupler_config.is_external_wrench_exact:
                self.rigid_solver.flush_external_wrenches()

            if self.legacy_coupler_config.has_free_sph_box:
                # Recompute the net reaction after each correction. Opposing
                # contacts can cancel both force and torque, leaving a residual
                # after the first inertia estimate. Bound the work on device.
                for _ in range(3):
                    kernel_refine_sph_impacts(
                        self.sph_solver.sph_state,
                        self.rigid_solver.dyn_state.geoms,
                        self.rigid_solver.dyn_state.links,
                        self.sph_boundaries,
                        self.sph_solver.sph_info,
                        self.rigid_solver.dyn_info.geoms,
                        self.rigid_solver.dyn_info.links,
                        self.rigid_solver.dyn_info.entities,
                        self.rigid_solver.rigid_info,
                        self.legacy_coupler_info,
                        self.legacy_coupler_config,
                    )
                    if self.legacy_coupler_config.is_external_wrench_exact:
                        self.rigid_solver.flush_external_wrenches()

        # preprocess for MPM CPIC
        if self.legacy_coupler_config.has_rigid_mpm and self.mpm_solver.enable_CPIC:
            kernel_mpm_surface_to_particle(
                self.mpm_solver.mpm_state,
                self.rigid_solver.dyn_state.geoms,
                self.rigid_solver.dyn_info.geoms,
                self.rigid_solver.rigid_info,
                self.rigid_solver.collider.sdf.sdf_info,
            )

    def couple(self) -> None:
        # MPM <-> all others
        if self.mpm_solver.is_active:
            kernel_mpm_grid_update(
                self.sim.sim_state,
                self.mpm_solver.mpm_state,
                self.sph_solver.sph_state,
                self.pbd_solver.pbd_state,
                self.rigid_solver.dyn_state.geoms,
                self.rigid_solver.dyn_state.links,
                self.mpm_solver.mpm_info,
                self.sph_solver.sph_info,
                self.pbd_solver.pbd_info,
                self.rigid_solver.dyn_info.geoms,
                self.rigid_solver.rigid_info,
                self.rigid_solver.collider.sdf.sdf_info,
                self.legacy_coupler_info,
                self.mpm_solver.mpm_config,
                self.legacy_coupler_config,
                self.mpm_solver.force_fields,
                is_backward=False,
            )

        # PBD <-> Rigid
        if self.legacy_coupler_config.has_rigid_pbd:
            kernel_pbd_rigid_collide(
                self.pbd_solver.pbd_state,
                self.rigid_solver.dyn_state.geoms,
                self.rigid_solver.dyn_state.links,
                self.pbd_solver.pbd_info,
                self.rigid_solver.dyn_info.geoms,
                self.rigid_solver.rigid_info,
                self.rigid_solver.collider.sdf.sdf_info,
            )

            # 1-way: animate particles by links, over the substep interval and no faster than the clamp allows.
            kernel_pbd_rigid_solve_animate_particles_by_link(
                self.pbd_solver.pbd_state,
                self.rigid_solver.dyn_state.links,
                self.legacy_coupler_state,
                self.legacy_coupler_info,
            )

        if self.fem_solver.is_active:
            kernel_fem_surface_force(
                self.fem_solver.fem_state,
                self.mpm_solver.mpm_state,
                self.sph_solver.sph_state,
                self.rigid_solver.dyn_state.geoms,
                self.rigid_solver.dyn_state.links,
                self.sph_boundaries,
                self.fem_solver.fem_info,
                self.mpm_solver.mpm_info,
                self.sph_solver.sph_info,
                self.rigid_solver.dyn_info.geoms,
                self.rigid_solver.rigid_info,
                self.rigid_solver.collider.sdf.sdf_info,
                self.legacy_coupler_info,
                self.legacy_coupler_config,
            )

    @property
    def is_differentiable(self) -> bool:
        """
        Whether the coupler supports a scene with `requires_grad` (see 'Solver.is_differentiable').

        The couplings of the FEM solver with the rigid, MPM and SPH solvers carry no gradient: they overwrite the
        velocity of the surface vertices of the FEM entities in place, which the reverse pass cannot undo.
        """
        return not (
            self.legacy_coupler_config.has_rigid_fem
            or self.legacy_coupler_config.has_fem_mpm
            or self.legacy_coupler_config.has_fem_sph
        )


# ------------------------------------------------------------------------------------
# ------------------------------------- kernels --------------------------------------
# ------------------------------------------------------------------------------------


@qd.kernel(fastcache=True)
def kernel_reset_mpm_rigid_normal(envs_idx: qd.types.ndarray(), mpm_state: MPMState):
    for i_p, i_b_ in qd.ndrange(
        mpm_state.particles_cpic.rigid_normal.shape[0],
        envs_idx.shape[0],
        axes=qd.static(eoa(mpm_state.particles_cpic.rigid_normal)),
    ):
        i_b = envs_idx[i_b_]
        for i_g in range(mpm_state.particles_cpic.rigid_normal.shape[1]):
            mpm_state.particles_cpic.rigid_normal[i_p, i_g, i_b] = qd.Vector.zero(gs.qd_float, 3)


@qd.func
def func_rigid_geom_influence(
    i_g: int,
    i_b: int,
    pos_world: qd.types.vector(3),
    geoms_state: GeomsState,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    skip_weak_normal: qd.template(),
):
    """
    Return the signed distance of a point to a rigid geom, the influence of the geom there, and its normal there.

    With `skip_weak_normal`, the normal is left zero where the influence is too weak to matter (see
    'LegacyCouplerInfo'), which spares its evaluation.
    """
    sd = sdf.func_world(i_g, i_b, pos_world, geoms_state, geoms_info, sdf_info)

    # bigger coup_softness implies that the coupling influence extends further away from the object.
    softness = qd.max(legacy_coupler_info.SOFTNESS_MIN[None], geoms_info.coup_softness[i_g])
    influence = qd.min(qd.exp(-sd / softness), 1)

    normal_rigid = qd.Vector.zero(gs.qd_float, 3)
    is_normal_needed = True
    if qd.static(skip_weak_normal):
        is_normal_needed = influence > legacy_coupler_info.INFLUENCE_MIN[None]
    if is_normal_needed:
        normal_rigid = sdf.func_normal_world(i_g, i_b, pos_world, geoms_state, geoms_info, rigid_info, sdf_info)
    return sd, influence, normal_rigid


@qd.func
def func_point_vel_after_collisions_with_rigid_geoms(
    i_b: int,
    pos_world: qd.types.vector(3),
    vel: qd.types.vector(3),
    mass: float,
    mpm_state: MPMState,
    geoms_state: GeomsState,
    links_state: LinksState,
    mpm_info: MPMInfo,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    mpm_config: qd.template(),
    is_backward: qd.template(),
):
    """
    Return the velocity of a cell of the MPM grid of the given mass once it collided with every rigid geom that couples.

    The momentum change of each collision pushes the link of the geom (see func_add_external_wrench), exactly with
    `is_deterministic` (see MPMConfig), except in the variant autodiff reverses (`is_backward`).
    """
    for i_g in range(geoms_info.needs_coup.shape[0]):
        if geoms_info.needs_coup[i_g]:
            _, influence, normal_rigid = func_rigid_geom_influence(
                i_g,
                i_b,
                pos_world,
                geoms_state,
                geoms_info,
                rigid_info,
                sdf_info,
                legacy_coupler_info,
                skip_weak_normal=True,
            )
            if influence > legacy_coupler_info.INFLUENCE_MIN[None]:
                vel, force, is_colliding = func_point_vel_after_two_way_collision_with_rigid_geom(
                    i_g, i_b, pos_world, vel, mass, normal_rigid, influence, links_state, geoms_info, rigid_info
                )
                if is_colliding:
                    func_add_external_wrench(
                        geoms_info.link_idx[i_g],
                        i_b,
                        pos_world,
                        force,
                        torque=qd.Vector.zero(gs.qd_float, 3),
                        links_state=links_state,
                        is_exact=mpm_config.is_deterministic and not is_backward,
                    )
    return vel


@qd.func
def func_mpm_cell_vel_after_exchange_with_particles(
    i_b: int,
    pos: qd.types.vector(3),
    vel: qd.types.vector(3),
    mass: float,
    particles_is_moved: qd.Tensor,
    particles: ParticlesState,
    hash_grid: SpatialHashGrid,
    particles_info: ParticlesInfo,
    half_size: float,
    n_cells: int,
):
    """
    Return the velocity of a cell of the MPM grid once it exchanged momentum with the particles of a solver it holds.

    Exchange enough momentum to bring the cell and the particles to the same center-of-mass velocity.
    Only particles that can receive the impulse contribute to the mass and momentum of the exchange.
    """
    particles_momentum, particles_mass = func_get_particles_momentum(
        i_b, pos, particles_is_moved, particles, hash_grid, particles_info, half_size, n_cells
    )
    if particles_mass > 0.0:
        vel_mean = particles_momentum / particles_mass
        dv = (vel - vel_mean) * (mass / (mass + particles_mass))
        func_add_particles_velocity(i_b, pos, dv, particles_is_moved, particles, hash_grid, half_size, n_cells)
        vel = vel_mean + dv
    return vel


@reversed_with(is_backward=True)
@qd.kernel
def kernel_mpm_grid_update(
    sim_state: SimulatorState,
    mpm_state: MPMState,
    sph_state: SPHState,
    pbd_state: PBDState,
    geoms_state: GeomsState,
    links_state: LinksState,
    mpm_info: MPMInfo,
    sph_info: SPHInfo,
    pbd_info: PBDInfo,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    mpm_config: qd.template(),
    legacy_coupler_config: qd.template(),
    force_fields: qd.template(),
    is_backward: qd.template(),
):
    """
    Update the velocity of the cells of the MPM grid, which the other solvers exchange momentum with.

    The reactions of the rigid geoms add exactly to the coupling forces of their links with `is_deterministic` (see
    MPMConfig), except in the variant autodiff reverses (`is_backward`).
    """
    for i_x, i_y, i_z, i_b in qd.ndrange(*mpm_state.grid.mass.shape):
        mass_cell = mpm_state.grid.mass[i_x, i_y, i_z, i_b]
        if mass_cell > rigid_info.EPS[None]:
            #################### MPM grid update ####################
            # Momentum to velocity, then gravity
            vel_mpm = (1 / mass_cell) * mpm_state.grid.momentum[i_x, i_y, i_z, i_b]
            vel_mpm += mpm_info.substep_dt[None] * mpm_info.gravity[i_b]

            pos = (qd.Vector([i_x, i_y, i_z]) + mpm_info.grid_offset[None]) * mpm_info.dx[None]
            mass_mpm = mass_cell / mpm_info.particle_volume_scale[None]

            # External force fields, each one integrated on its own
            for i_ff in qd.static(range(len(force_fields.fields))):
                acc = force_fields.fields[i_ff].func_get_acc(pos, vel_mpm, sim_state.t[i_b], -1)
                vel_mpm += acc * mpm_info.substep_dt[None]

            #################### MPM <-> Rigid ####################
            if qd.static(legacy_coupler_config.has_rigid_mpm):
                vel_mpm = func_point_vel_after_collisions_with_rigid_geoms(
                    i_b,
                    pos,
                    vel_mpm,
                    mass_mpm,
                    mpm_state,
                    geoms_state,
                    links_state,
                    mpm_info,
                    geoms_info,
                    rigid_info,
                    sdf_info,
                    legacy_coupler_info,
                    mpm_config,
                    is_backward,
                )

            #################### MPM <-> SPH, PBD ####################
            # Of the PBD particles, the free ones alone take momentum
            half_size = 0.5 * mpm_info.dx[None]
            if qd.static(legacy_coupler_config.has_mpm_sph):
                vel_mpm = func_mpm_cell_vel_after_exchange_with_particles(
                    i_b,
                    pos,
                    vel_mpm,
                    mass_mpm,
                    sph_state.particles_reordered.is_active,
                    sph_state.particles_reordered,
                    sph_state.hash_grid,
                    sph_info.particles,
                    half_size,
                    legacy_coupler_info.mpm_sph_stencil_size[None],
                )
            if qd.static(legacy_coupler_config.has_mpm_pbd):
                vel_mpm = func_mpm_cell_vel_after_exchange_with_particles(
                    i_b,
                    pos,
                    vel_mpm,
                    mass_mpm,
                    pbd_state.particles_reordered.is_free,
                    pbd_state.particles_reordered,
                    pbd_state.hash_grid,
                    pbd_info.particles,
                    half_size,
                    legacy_coupler_info.mpm_pbd_stencil_size[None],
                )

            #################### MPM boundary ####################
            _, vel_mpm = func_impose_cube_boundary(pos, vel_mpm, mpm_info.boundary)
            mpm_state.grid.vel_out[i_x, i_y, i_z, i_b] = vel_mpm


@qd.kernel(fastcache=True)
def kernel_mpm_surface_to_particle(
    mpm_state: MPMState,
    geoms_state: GeomsState,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
):
    """Update the normal of the rigid geoms each active MPM particle sees, as long as it stays on the same side."""
    for i_p, i_b in qd.ndrange(
        *mpm_state.particles.pos.shape, axes=qd.static(eoa(mpm_state.particles_cpic.rigid_normal))
    ):
        if mpm_state.particles.is_active[i_p, i_b]:
            for i_g in range(mpm_state.particles_cpic.rigid_normal.shape[1]):
                if geoms_info.needs_coup[i_g]:
                    sdf_normal = sdf.func_normal_world(
                        i_g,
                        i_b,
                        mpm_state.particles.pos[i_p, i_b],
                        geoms_state,
                        geoms_info,
                        rigid_info,
                        sdf_info,
                    )
                    # The normal is updated as long as the particle stays on the same side of the geom
                    if sdf_normal.dot(mpm_state.particles_cpic.rigid_normal[i_p, i_g, i_b]) >= 0:
                        mpm_state.particles_cpic.rigid_normal[i_p, i_g, i_b] = sdf_normal


@qd.kernel(fastcache=True)
def kernel_fem_surface_force(
    fem_state: FEMState,
    mpm_state: MPMState,
    sph_state: SPHState,
    geoms_state: GeomsState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    fem_info: FEMInfo,
    mpm_info: MPMInfo,
    sph_info: SPHInfo,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
):
    """Update the velocity of the surface vertices of the FEM entities by their collisions with the other solvers."""
    # TODO: all collisions are on vertices instead of surface and edge
    # Each surface vertex applies the couplings of its incident triangles in increasing triangle index, which
    # reproduces a serial sweep over the triangles without a write race on the vertices they share.
    for i_v_, i_b in qd.ndrange(
        fem_info.surface_vertices_idx.shape[0],
        fem_state.vertices.pos.shape[1],
        axes=qd.static(eoa(fem_state.vertices.vel)),
    ):
        i_v = fem_info.surface_vertices_idx[i_v_]
        pos = fem_state.vertices.pos[i_v, i_b]
        vel_fem_sv = fem_state.vertices.vel_next[i_v, i_b]
        i_f_start = fem_info.surface_vertices_tris_start[i_v_]
        n_tris = fem_info.surface_vertices_tris_start[i_v_ + 1] - i_f_start

        # FEM <-> Rigid
        # NOTE: collision only on surface vertices
        if qd.static(legacy_coupler_config.has_rigid_fem):
            # The influence, normal and velocity of a rigid geom at the vertex are the same for all its incident
            # triangles, so they are evaluated once, and the momentum the vertex transfers is applied once.
            for i_g in range(geoms_info.needs_coup.shape[0]):
                if geoms_info.needs_coup[i_g]:
                    _, influence, normal_rigid = func_rigid_geom_influence(
                        i_g,
                        i_b,
                        pos,
                        geoms_state,
                        geoms_info,
                        rigid_info,
                        sdf_info,
                        legacy_coupler_info,
                        skip_weak_normal=True,
                    )
                    if influence > legacy_coupler_info.INFLUENCE_MIN[None]:
                        vel_rigid = func_vel_at_point(geoms_info.link_idx[i_g], i_b, pos, links_state)
                        dmv = qd.Vector.zero(gs.qd_float, 3)
                        is_colliding_any = False
                        for i_f_ in range(n_tris):
                            mass = (
                                fem_info.surface_vertices_tris_mass_scaled[i_f_start + i_f_] / fem_info.vol_scale[None]
                            )
                            vel_bounced, is_colliding = func_point_vel_after_collision_with_rigid_geom(
                                i_g, vel_fem_sv, vel_rigid, normal_rigid, influence, geoms_info, rigid_info
                            )
                            if is_colliding:
                                # assume element mass uniformly distributed to vertices
                                dmv = dmv + (mass / 3.0) * (vel_bounced - vel_fem_sv)
                                is_colliding_any = True
                            vel_fem_sv = vel_bounced
                        if is_colliding_any:
                            func_add_external_wrench(
                                geoms_info.link_idx[i_g],
                                i_b,
                                pos,
                                force=-dmv / rigid_info.substep_dt[None],
                                torque=qd.Vector.zero(gs.qd_float, 3),
                                links_state=links_state,
                                is_exact=False,
                            )

        if qd.static(legacy_coupler_config.has_fem_mpm):
            for i_f_ in range(n_tris):
                i_f = fem_info.surface_vertices_tris_idx[i_f_start + i_f_]
                mass = fem_info.surface_vertices_tris_mass_scaled[i_f_start + i_f_] / fem_info.vol_scale[None]

                tri2v_idx = fem_info.surfaces.tri2v_idx[i_f]
                surface_normal = triangle_face_normal(
                    fem_state.vertices.pos[tri2v_idx[0], i_b],
                    fem_state.vertices.pos[tri2v_idx[1], i_b],
                    fem_state.vertices.pos[tri2v_idx[2], i_b],
                    rigid_info.EPS[None],
                )

                # FEM <-> MPM (interact with MPM grid instead of particles)
                # NOTE: not doing this in kernel_mpm_grid_update otherwise we need to search for fem surface for each
                #       particles however, this function is called after mpm boundary conditions.
                if qd.static(legacy_coupler_config.has_fem_mpm):
                    mass_fem_sv = mass / 4.0  # assume element mass uniformly distributed

                    # Following the transfer of the MPM particles to the grid
                    vel_mpm = qd.Vector.zero(gs.qd_float, 3)
                    mass_mpm = gs.qd_float(0.0)
                    mpm_base, _, mpm_w = func_quadratic_bspline_stencil(pos, mpm_info)
                    vel_fem_sv_coupled = vel_fem_sv
                    grid_shape = mpm_state.grid.mass.shape
                    grid_res = qd.Vector([grid_shape[0], grid_shape[1], grid_shape[2]])
                    dx = mpm_info.dx[None]
                    for mpm_offset in qd.static(qd.grouped(qd.ndrange(3, 3, 3))):
                        cell = mpm_base - mpm_info.grid_offset[None] + mpm_offset
                        # A vertex outside the domain of the grid exchanges nothing with the cells the grid lacks
                        is_cell_in_grid = (cell >= 0).all() and (cell < grid_res).all()
                        mpm_grid_mass = gs.qd_float(0.0)
                        if is_cell_in_grid:
                            mpm_grid_mass = (
                                mpm_state.grid.mass[cell[0], cell[1], cell[2], i_b]
                                / mpm_info.particle_volume_scale[None]
                            )

                        mpm_weight = gs.qd_float(1.0)
                        for i in qd.static(range(3)):
                            mpm_weight *= mpm_w[mpm_offset[i], i]

                        # FEM -> MPM, within one cell of the surface
                        mpm_grid_pos = (cell + mpm_info.grid_offset[None]) * dx
                        sd = (mpm_grid_pos - pos).dot(surface_normal)
                        if is_cell_in_grid and sd <= dx:
                            vel_out = mpm_state.grid.vel_out[cell[0], cell[1], cell[2], i_b]
                            mass_mpm_at_cell = mpm_weight * mpm_grid_mass
                            vel_mpm += mpm_weight * vel_out
                            mass_mpm += mass_mpm_at_cell

                            if mass_mpm_at_cell > rigid_info.EPS[None]:
                                # The full mass of the cell, whereas mass_mpm_at_cell carries the weight of the vertex
                                dvel_mpm_at_cell = (vel_fem_sv * mpm_weight - vel_out) * (mpm_grid_mass / mass_fem_sv)
                                qd.atomic_add(mpm_state.grid.vel_out[cell[0], cell[1], cell[2], i_b], dvel_mpm_at_cell)
                                vel_fem_sv_coupled -= dvel_mpm_at_cell * mass_mpm_at_cell / mass_fem_sv

                    # MPM -> FEM
                    if mass_mpm > rigid_info.EPS[None]:
                        vel_fem_sv = vel_fem_sv_coupled

        # FEM <-> SPH, the vertex taking the impulses of the segments of its triangles by the barycentric weight of their
        # centroids
        if qd.static(legacy_coupler_config.has_fem_sph):
            for i_f_ in range(n_tris):
                i_f = fem_info.surface_vertices_tris_idx[i_f_start + i_f_]
                tri2v_idx = fem_info.surfaces.tri2v_idx[i_f]
                for i_corner in qd.static(range(3)):
                    if tri2v_idx[i_corner] == i_v:
                        for i_sg in range(
                            sph_boundaries.fem_tris_segment_start[i_f], sph_boundaries.fem_tris_segment_start[i_f + 1]
                        ):
                            corners_bary = sph_boundaries.fem_segments_corners_bary[i_sg]
                            centroid_bary = (
                                corners_bary[0, i_corner] + corners_bary[1, i_corner] + corners_bary[2, i_corner]
                            ) / 3.0
                            vel_fem_sv = (
                                vel_fem_sv
                                + centroid_bary
                                * sph_boundaries.segments_impulse[i_sg, i_b]
                                * fem_info.vertices.mass_inv[i_v]
                            )

        fem_state.vertices.vel_next[i_v, i_b] = vel_fem_sv


@qd.func
def func_pbd_collide_with_rigid_geom(
    i_p_: int,
    i_g: int,
    i_b: int,
    pos_world: qd.types.vector(3),
    vel: qd.types.vector(3),
    mass: float,
    pbd_state: PBDState,
    geoms_state: GeomsState,
    links_state: LinksState,
    pbd_info: PBDInfo,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
):
    """
    Push a sorted particle penetrating a rigid geom back to its surface, and apply the reaction to the geom.

    The particle takes the velocity of its displacement over the substep, friction left out.
    """
    sd = sdf.func_world(i_g, i_b, pos_world, geoms_state, geoms_info, sdf_info)
    contact_normal = sdf.func_normal_world(i_g, i_b, pos_world, geoms_state, geoms_info, rigid_info, sdf_info)
    pos_proj = pos_world
    vel_proj = vel
    particle_radius = pbd_info.particle_size[None] / 2
    if sd < particle_radius:
        pos_proj = pos_world + contact_normal * (particle_radius - sd)
        vel_proj = (pos_proj - pbd_state.particles_reordered.pos_prev[i_p_, i_b]) / pbd_info.substep_dt[None]

        dmv = mass * (vel_proj - vel)
        force = -dmv / rigid_info.substep_dt[None]
        func_add_external_wrench(
            geoms_info.link_idx[i_g],
            i_b,
            pos_world,
            force,
            torque=qd.Vector.zero(gs.qd_float, 3),
            links_state=links_state,
            is_exact=False,
        )

    return pos_proj, vel_proj


@qd.kernel(fastcache=True)
def kernel_pbd_rigid_collide(
    pbd_state: PBDState,
    geoms_state: GeomsState,
    links_state: LinksState,
    pbd_info: PBDInfo,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
):
    """Collide the sorted active PBD particles with the rigid geoms that couple."""
    for i_p_, i_b in qd.ndrange(
        *pbd_state.particles_reordered.pos.shape, axes=qd.static(eoa(pbd_state.particles_reordered.pos))
    ):
        if pbd_state.particles_reordered.is_active[i_p_, i_b]:
            i_p = pbd_state.hash_grid.particles_idx[i_p_, i_b]
            # A particle fixed in place or to a link collides as a free one, which is physically implausible
            for i_g in range(geoms_info.needs_coup.shape[0]):
                if geoms_info.needs_coup[i_g]:
                    pos, vel = func_pbd_collide_with_rigid_geom(
                        i_p_,
                        i_g,
                        i_b,
                        pbd_state.particles_reordered.pos[i_p_, i_b],
                        pbd_state.particles_reordered.vel[i_p_, i_b],
                        pbd_info.particles.mass[i_p],
                        pbd_state,
                        geoms_state,
                        links_state,
                        pbd_info,
                        geoms_info,
                        rigid_info,
                        sdf_info,
                    )
                    pbd_state.particles_reordered.pos[i_p_, i_b] = pos
                    pbd_state.particles_reordered.vel[i_p_, i_b] = vel


@qd.kernel(fastcache=True)
def kernel_attach_pbd_to_rigid_link(
    particles_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    i_l: int,
    pbd_state: PBDState,
    links_state: LinksState,
    legacy_coupler_state: LegacyCouplerState,
):
    """Set some particles in some environments to be animated by a link, keeping their current offset to it."""
    for i_p_, i_b_ in qd.ndrange(
        particles_idx.shape[1], envs_idx.shape[0], axes=qd.static(eoa(pbd_state.particles.is_free))
    ):
        i_p = particles_idx[i_b_, i_p_]
        i_b = envs_idx[i_b_]
        local_pos = qd_inv_transform_by_trans_quat(
            pbd_state.particles.pos[i_p, i_b], links_state.pos[i_l, i_b], links_state.quat[i_l, i_b]
        )
        pbd_state.particles.is_free[i_p, i_b] = False
        legacy_coupler_state.pbd_particles_attach_link_idx[i_p, i_b] = i_l
        legacy_coupler_state.pbd_particles_attach_local_pos[i_p, i_b] = local_pos


@qd.kernel(fastcache=True)
def kernel_detach_pbd_from_rigid_link(
    particles_idx: qd.types.ndarray(), envs_idx: qd.types.ndarray(), legacy_coupler_state: LegacyCouplerState
):
    """Detach some particles from the links animating them."""
    for i_p_, i_b_ in qd.ndrange(
        particles_idx.shape[1],
        envs_idx.shape[0],
        axes=qd.static(eoa(legacy_coupler_state.pbd_particles_attach_link_idx)),
    ):
        i_p = particles_idx[i_b_, i_p_]
        i_b = envs_idx[i_b_]
        legacy_coupler_state.pbd_particles_attach_link_idx[i_p, i_b] = -1
        legacy_coupler_state.pbd_particles_attach_local_pos[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)


@qd.kernel(fastcache=True)
def kernel_pbd_rigid_solve_animate_particles_by_link(
    pbd_state: PBDState,
    links_state: LinksState,
    legacy_coupler_state: LegacyCouplerState,
    legacy_coupler_info: LegacyCouplerInfo,
):
    """
    Give every particle animated by a link the velocity that brings it to its target on the link.

    The target moves with the link, whose velocity the particle takes, plus the velocity correcting its position over
    the substep, at an inverse time step clamped to avoid large jerks. It runs after both the rigid and the PBD solvers
    updated, so the correction lags one substep behind.
    """
    for i_p_, i_b in qd.ndrange(*pbd_state.particles.pos.shape, axes=qd.static(eoa(pbd_state.particles.pos))):
        i_p = pbd_state.hash_grid.particles_idx[i_p_, i_b]
        i_l = -1
        if pbd_state.particles_reordered.is_active[i_p_, i_b]:
            i_l = legacy_coupler_state.pbd_particles_attach_link_idx[i_p, i_b]
        if i_l >= 0:
            target_world_pos = qd_transform_by_trans_quat(
                legacy_coupler_state.pbd_particles_attach_local_pos[i_p, i_b],
                links_state.pos[i_l, i_b],
                links_state.quat[i_l, i_b],
            )
            link_com_in_world = links_state.root_COM[i_l, i_b] + links_state.inertial_pos[i_l, i_b]
            world_arm = target_world_pos - link_com_in_world
            target_world_vel = links_state.cd_vel[i_l, i_b] + links_state.cd_ang[i_l, i_b].cross(world_arm)

            pos_correction = target_world_pos - pbd_state.particles_reordered.pos[i_p_, i_b]
            corrective_vel = pos_correction * legacy_coupler_info.animate_inv_dt[None]
            pbd_state.particles_reordered.vel[i_p_, i_b] = corrective_vel + target_world_vel


@qd.func
def func_boundary_source_cells(
    i_src: int,
    i_b: int,
    pos: qd.types.vector(3),
    geoms_state: GeomsState,
    sph_boundaries: SPHBoundaries,
    support_radius: float,
    legacy_coupler_config: qd.template(),
    eps: float,
):
    """
    Return the frame of a source of boundary segments, a point in it, the first cell and number of cells along each
    axis of the source within the reach of the point, the lower corner of the first cell in the frame of the source,
    the size of the cells and the reach beyond which a cell holds no segment within the reach of the point.

    Source 0 is the hash grid of the segments placed in the world frame every substep, and source 1 + k the grid of the
    k-th fixed geom near the domain in the environment in its own frame (see 'fixed_tris_corners' and
    'near_fixed_geoms_idx'), which a point reaches where it lies within the support radius plus the largest extent of
    its segments from the cells of the grid.
    """
    pos_src = pos
    rot = qd.Matrix.identity(gs.qd_float, 3)
    cell_start = qd.Vector.zero(gs.qd_int, 3)
    n_cells = qd.Vector.zero(gs.qd_int, 3)
    cell_origin = qd.Vector.zero(gs.qd_float, 3)
    cell_size = gs.qd_float(0.0)
    reach = gs.qd_float(0.0)
    if i_src == 0:
        # The segments overlapping the support radius of the point have their centroid within it plus their extent
        reach = support_radius + sph_boundaries.segments_extent_max[i_b]
        cell_lo = func_hash_pos_to_cell(pos - reach, sph_boundaries.hash_grid)
        cell_hi = func_hash_pos_to_cell(pos + reach, sph_boundaries.hash_grid) + 1
        cell_start = func_hash_wrap_cell(cell_lo, sph_boundaries.hash_grid)
        n_cells = qd.min(cell_hi - cell_lo, sph_boundaries.hash_grid.grid_res[None])
        cell_size = sph_boundaries.hash_grid.cell_size[None]
        cell_origin = cell_lo * cell_size
        # A grid narrower than the box around the point folds several of its cells onto one, which then stands for all
        # of them and is always visited
        if (cell_hi - cell_lo > n_cells).any():
            reach = qd.math.inf
    if qd.static(legacy_coupler_config.has_fixed_rigid_sph):
        if i_src > 0:
            i_fg = sph_boundaries.near_fixed_geoms_idx[i_src - 1, i_b]
            i_g = sph_boundaries.fixed_geoms_idx[i_fg]
            if sph_boundaries.geoms_is_active[i_g, i_b]:
                geom_quat = geoms_state.quat[i_g, i_b]
                pos_src = qd_inv_transform_by_trans_quat(pos, geoms_state.pos[i_g, i_b], geom_quat)
                rot = qd_quat_to_R(geom_quat, eps)
                cell_size = sph_boundaries.fixed_cell_size[None]
                grid_lower = sph_boundaries.fixed_geoms_grid_lower[i_fg]
                cell_start = qd.floor((pos_src - grid_lower) / cell_size, gs.qd_int)
                if (cell_start >= 0).all() and (cell_start < sph_boundaries.fixed_geoms_grid_res[i_fg]).all():
                    n_cells = qd.Vector([1, 1, 1], dt=gs.qd_int)
    return pos_src, rot, cell_start, n_cells, cell_origin, cell_size, reach


@qd.func
def func_boundary_source_cell(
    i_src: int,
    i_b: int,
    cell: qd.types.vector(3, qd.i32),
    sph_boundaries: SPHBoundaries,
    legacy_coupler_config: qd.template(),
):
    """
    Return the first sorted index and the number of the items of a cell of a source of boundary segments.

    The cell of a fixed geom is found at its index in the grid of a dense geom, and by bisection over the indices in
    its grid of the cells holding triangles otherwise. The items of the hash grid of the world frame are segments,
    those of a fixed geom triangles (see func_boundary_walk).
    """
    i_item_start = 0
    n_items = 0
    if i_src == 0:
        i_slot = func_hash_cell_to_slot(cell, sph_boundaries.hash_grid)
        i_item_start = sph_boundaries.hash_grid.slots_particle_start[i_slot, i_b]
        n_items = sph_boundaries.hash_grid.slots_n_particles[i_slot, i_b]
    if qd.static(legacy_coupler_config.has_fixed_rigid_sph):
        if i_src > 0:
            i_fg = sph_boundaries.near_fixed_geoms_idx[i_src - 1, i_b]
            grid_res = sph_boundaries.fixed_geoms_grid_res[i_fg]
            i_cell_ = (cell[0] * grid_res[1] + cell[1]) * grid_res[2] + cell[2]
            i_cell = sph_boundaries.fixed_geoms_cell_start[i_fg] + i_cell_
            is_found = True
            if not sph_boundaries.fixed_geoms_is_dense[i_fg]:
                i_cell_lo = sph_boundaries.fixed_geoms_cell_start[i_fg]
                i_cell_end = sph_boundaries.fixed_geoms_cell_start[i_fg + 1]
                i_cell_hi = i_cell_end
                sparse_offset = sph_boundaries.fixed_geoms_sparse_cell_offset[i_fg]
                # 31 halvings cover any number of cells an index holds
                for _ in range(31):
                    if i_cell_lo < i_cell_hi:
                        i_cell_mid = (i_cell_lo + i_cell_hi) // 2
                        if sph_boundaries.fixed_sparse_cells_grid_idx[i_cell_mid + sparse_offset] < i_cell_:
                            i_cell_lo = i_cell_mid + 1
                        else:
                            i_cell_hi = i_cell_mid
                i_cell = i_cell_lo
                is_found = False
                if i_cell_lo < i_cell_end:
                    is_found = sph_boundaries.fixed_sparse_cells_grid_idx[i_cell_lo + sparse_offset] == i_cell_
            if is_found:
                i_item_start = sph_boundaries.fixed_cells_tri_start[i_cell]
                n_items = sph_boundaries.fixed_cells_tri_start[i_cell + 1] - i_item_start
    return i_item_start, n_items


@qd.func
def func_panel_primitives(q: float):
    """Return H(1)-H(q) and H(1)-A(q) for H'=qW, F'=q^2W, A=H-F/q in units of support radius."""
    qq = q * q
    h = 0.0875 - qq * (0.5 + qq * (1.2 * q - 1.5))
    a = 0.0875 - qq * (1.0 / 6.0 + qq * (0.2 * q - 0.3))
    if q > 0.5:
        u = 1.0 - q
        h = u**4 * (0.5 - 0.4 * u)
        a = (1.0 / 32.0 - u**5 * (0.1 - u / 15.0)) / q
    return h, a


@qd.func
def func_integrate_panel(
    pos: qd.types.vector(3),
    gravity: qd.types.vector(3),
    corners: qd.types.matrix(3, 3),
    sph_boundaries: SPHBoundaries,
    support_radius: float,
    w_norm: float,
):
    """Integrate one triangle by the planar divergence theorem in its current frame.

    Each edge bounds a signed wedge from the point's projection. The radial part integrates
    analytically. Only the span of the edge inside the kernel needs line quadrature.
    """
    volume = gs.qd_float(0.0)
    grad = qd.Vector.zero(gs.qd_float, 3)
    moment = qd.Vector.zero(gs.qd_float, 3)
    dist = gs.qd_float(1e9)
    cross = (corners[1, :] - corners[0, :]).cross(corners[2, :] - corners[0, :])
    # The area scales with length squared. An absolute epsilon here would remove
    # nondegenerate faces when the same geometry is expressed at smaller scales.
    area_twice = cross.norm()
    normal = cross / qd.select(area_twice > 0.0, area_twice, 1.0)
    d = (corners[0, :] - pos).dot(normal) / support_radius
    height = qd.abs(d)
    if height < 1.0 and area_twice > 0.0:
        offsets = qd.Matrix.zero(gs.qd_float, 3, 3)
        for i in qd.static(range(3)):
            offsets[i, :] = (corners[i, :] - pos) / support_radius
        hd, ad = func_panel_primitives(height)
        area_weight = gs.qd_float(0.0)
        first = gs.qd_float(0.0)
        sign = qd.select(d < 0.0, -1.0, 1.0)
        radius_sq = 1.0 - d * d
        nearest_sq = radius_sq
        inside = True
        for i in range(3):
            start = offsets[i, :]
            end = offsets[(i + 1) % 3, :]
            tangent = (end - start) / (end - start).norm()
            outward = tangent.cross(normal)
            b = start.dot(outward)
            low = start.dot(tangent)
            high = end.dot(tangent)
            inside = inside and b >= 0.0
            nearest_sq = qd.min(nearest_sq, b * b + qd.max(low, -high, 0.0) ** 2)
            limit = qd.sqrt(qd.max(radius_sq - b * b, 0.0))
            left = qd.math.clamp(low, -limit, limit)
            right = qd.math.clamp(high, -limit, limit)
            angle = gs.qd_float(0.0)
            if b != 0.0:
                angle = qd.atan2(b * (high - low), b * b + low * high)
            if right > left:
                if b != 0.0:
                    angle = angle - qd.atan2(b * (right - left), b * b + left * right)
                # The solid angle of the part of the wedge inside the support
                sl = qd.sqrt(height * height + b * b + left * left)
                sr = qd.sqrt(height * height + b * b + right * right)
                solid = gs.qd_float(0.0)
                if b != 0.0:
                    solid = (
                        2.0 * sign * qd.atan2(b * (right - left), (sl + height) * (sr + height) + b * b + left * right)
                    )
                vol_sum = gs.qd_float(0.0)
                grad_sum = gs.qd_float(0.0)
                moment_sum = gs.qd_float(0.0)
                half = (right - left) * 0.5
                mid = (right + left) * 0.5
                for i_q in range(sph_boundaries.edge_weights.shape[0]):
                    y = mid + half * sph_boundaries.edge_nodes[i_q]
                    w = sph_boundaries.edge_weights[i_q]
                    r_sq = b * b + y * y
                    h, a = func_panel_primitives(qd.sqrt(d * d + r_sq))
                    if r_sq > 0.0:
                        vol_sum = vol_sum + (ad - a) * w / r_sq
                        grad_sum = grad_sum + (hd - h) * w / r_sq
                    moment_sum = moment_sum - h * w
                volume = volume + d * b * half * vol_sum - solid / 32.0
                area_weight = area_weight + b * half * grad_sum
                first = first + half * moment_sum * outward.dot(gravity)
            volume = volume + (d * ad - sign / 32.0) * angle
            area_weight = area_weight + hd * angle
        if inside:
            nearest_sq = 0.0
        if nearest_sq < radius_sq:
            scale = w_norm * support_radius**3
            volume = volume * scale
            grad = -normal * (scale * area_weight / support_radius)
            moment = volume * gravity - scale * normal * (first + d * area_weight * normal.dot(gravity))
            dist = qd.sqrt(nearest_sq + d * d) * support_radius
        else:
            volume = 0.0
    return volume, grad, moment, dist


@qd.kernel(fastcache=True)
def kernel_select_sph_fixed_geoms(
    geoms_state: GeomsState, sph_boundaries: SPHBoundaries, sph_info: SPHInfo, legacy_coupler_info: LegacyCouplerInfo
):
    """
    List the fixed rigid geoms whose box, widened by the support radius and the largest extent of their segments,
    overlaps the domain of the SPH liquid in each environment, in ascending order.

    The box of a geom spans its grid in its own frame, taken to the world frame as the box bounding it.
    """
    n_fixed_geoms, n_envs = sph_boundaries.near_fixed_geoms_idx.shape
    cell_size = sph_boundaries.fixed_cell_size[None]
    lower, upper = sph_info.boundary.lower[None], sph_info.boundary.upper[None]
    for i_b in range(n_envs):
        i_fg_next = 0
        for i_fg in range(n_fixed_geoms):
            i_g = sph_boundaries.fixed_geoms_idx[i_fg]
            if sph_boundaries.geoms_is_active[i_g, i_b]:
                margin = sph_info.support_radius[None]
                half_size = 0.5 * sph_boundaries.fixed_geoms_grid_res[i_fg] * cell_size + margin
                center_local = (
                    sph_boundaries.fixed_geoms_grid_lower[i_fg]
                    + 0.5 * sph_boundaries.fixed_geoms_grid_res[i_fg] * cell_size
                )
                rot = qd_quat_to_R(geoms_state.quat[i_g, i_b], legacy_coupler_info.EPS[None])
                center = rot @ center_local + geoms_state.pos[i_g, i_b]
                half_size_world = qd.abs(rot) @ half_size
                if (center + half_size_world - lower).min() > 0.0 and (upper - center + half_size_world).min() > 0.0:
                    sph_boundaries.near_fixed_geoms_idx[i_fg_next, i_b] = i_fg
                    i_fg_next = i_fg_next + 1
        sph_boundaries.n_near_fixed_geoms[i_b] = i_fg_next


@qd.func
def func_segment_corners(
    i_sg: int,
    i_b: int,
    fem_state: FEMState,
    geoms_state: GeomsState,
    sph_boundaries: SPHBoundaries,
    fem_info: FEMInfo,
    legacy_coupler_config: qd.template(),
    n_fem_segments: int,
):
    """
    Return the corners of a segment of the moving boundaries of the SPH liquid, one per row, with the velocity of the
    point of its FEM triangle at its centroid, zero for a rigid segment, and whether it takes part in the environment.
    """
    corners = qd.Matrix.zero(gs.qd_float, 3, 3)
    vel = qd.Vector.zero(gs.qd_float, 3)
    is_active = True
    # The single slot of the segments of fixed geoms bounding the liquid alone holds no segment
    if qd.static(not (legacy_coupler_config.has_fem_sph or legacy_coupler_config.has_rigid_sph)):
        is_active = False
    if qd.static(legacy_coupler_config.has_fem_sph):
        if i_sg < n_fem_segments:
            i_f = sph_boundaries.fem_segments_tri_idx[i_sg]
            tri2v_idx = fem_info.surfaces.tri2v_idx[i_f]
            corners_bary = sph_boundaries.fem_segments_corners_bary[i_sg]
            verts_pos = qd.Matrix.zero(gs.qd_float, 3, 3)
            for i_corner in qd.static(range(3)):
                i_v = tri2v_idx[i_corner]
                vert_pos = fem_state.vertices.pos[i_v, i_b]
                for i in qd.static(range(3)):
                    verts_pos[i_corner, i] = vert_pos[i]
                # The segment moves with the point of the triangle at its centroid
                centroid_bary = (
                    corners_bary[0, i_corner] + corners_bary[1, i_corner] + corners_bary[2, i_corner]
                ) / 3.0
                vel = vel + centroid_bary * fem_state.vertices.vel[i_v, i_b]
            corners = corners_bary @ verts_pos
    if qd.static(legacy_coupler_config.has_rigid_sph):
        if i_sg >= n_fem_segments:
            i_sg_ = i_sg - n_fem_segments
            i_g = sph_boundaries.rigid_segments_geom_idx[i_sg_]
            is_active = qd.cast(sph_boundaries.geoms_is_active[i_g, i_b], qd.u1)
            geom_pos, geom_quat = geoms_state.pos[i_g, i_b], geoms_state.quat[i_g, i_b]
            corners_local = sph_boundaries.rigid_segments_corners[i_sg_]
            for i_corner in qd.static(range(3)):
                corner = qd_transform_by_trans_quat(
                    qd.Vector([corners_local[i_corner, 0], corners_local[i_corner, 1], corners_local[i_corner, 2]]),
                    geom_pos,
                    geom_quat,
                )
                for i in qd.static(range(3)):
                    corners[i_corner, i] = corner[i]
    return corners, vel, is_active


@qd.kernel(graph=True, fastcache=True)
def kernel_prepare_sph_boundaries(
    fem_state: FEMState,
    sph_state: SPHState,
    geoms_state: GeomsState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    fem_info: FEMInfo,
    sph_info: SPHInfo,
    geoms_info: GeomsInfo,
    links_info: LinksInfo,
    entities_info: EntitiesInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
):
    # The segment and liquid grids have disjoint inputs and scratch. Join them
    # before the boundary walk, which reads the segments and the liquid positions.
    with qd.graph.parallel_context():
        with qd.graph.parallel():
            func_place_sph_boundary_segments(
                fem_state,
                geoms_state,
                sph_boundaries,
                fem_info,
                legacy_coupler_info,
                legacy_coupler_config,
            )
        with qd.graph.parallel():
            func_reorder_particles(sph_state)

    # The kernel volume of the solids behind the segments around each particle, its gradient and first moment applied to
    # the gravity, the rate at which the moving segments change it, and the boundaries around the particle (see
    # SPHBoundaryParticles). On GPU, the lanes of a subgroup take a particle together, then sum their shares along a
    # fixed tree.
    N_PARTICLE_LANES = qd.static(32 if legacy_coupler_config.enable_cooperative_particles else 1)
    N_BOUNDARIES = qd.static(4)
    n_particles, n_envs = sph_state.particles.pos.shape
    # A particle beside a wall may have hundreds of segments to integrate while its
    # neighbors have none. On CUDA, schedule each cooperative walk as an independent
    # block. Leave threadgroup sizing to Quadrants on Metal.
    if qd.static(legacy_coupler_config.enable_cooperative_particles and legacy_coupler_config.backend == gs.cuda):
        qd.loop_config(name="sph_boundary_walk", block_dim=N_PARTICLE_LANES)
    for i_pb, i_lane in qd.ndrange(n_particles * n_envs, N_PARTICLE_LANES):
        i_p, i_b = i_pb // n_envs, i_pb % n_envs
        ret = qd.Struct(
            volume=gs.qd_float(0.0),
            volume_grad=qd.Vector.zero(gs.qd_float, 3),
            moment_gravity=qd.Vector.zero(gs.qd_float, 3),
            vel_flux=gs.qd_float(0.0),
            surface_dist=gs.qd_float(1e9),
            # The boundaries of lowest index around the particle among the segments of the lane (see
            # func_boundaries_add)
            boundaries_idx=qd.Vector([-1] * N_BOUNDARIES, dt=gs.qd_int),
            pair_volume=qd.Vector.zero(gs.qd_float, 2),
            pair_volume_grad=qd.Matrix.zero(gs.qd_float, N_BOUNDARIES, 3),
            has_moving=0,
            pair_surface_dist=qd.Vector([1e9] * N_BOUNDARIES, dt=gs.qd_float),
            moving=qd.Vector.zero(gs.qd_int, N_BOUNDARIES),
            has_more_boundaries=False,
        )
        if sph_state.particles.is_active[i_p, i_b]:
            func_boundary_walk(
                i_lane,
                i_b,
                sph_state.particles.pos[i_p, i_b],
                ret,
                geoms_state,
                links_state,
                sph_boundaries,
                sph_info,
                legacy_coupler_info,
                legacy_coupler_config,
                func_task_sum_boundaries,
                n_lanes=N_PARTICLE_LANES,
            )
        if qd.static(N_PARTICLE_LANES > 1):
            ret.volume = qd_block_sum(ret.volume)
            ret.vel_flux = qd_block_sum(ret.vel_flux)
            ret.surface_dist = qd_block_min(ret.surface_dist)
            for i in qd.static(range(3)):
                ret.volume_grad[i] = qd_block_sum(ret.volume_grad[i])
                ret.moment_gravity[i] = qd_block_sum(ret.moment_gravity[i])
        boundaries_idx = func_boundaries_merge(ret, n_lanes=N_PARTICLE_LANES)
        film_gradient = gs.qd_float(0.0)
        film_gap = gs.qd_float(0.0)
        film_speed = gs.qd_float(0.0)
        if qd.static(legacy_coupler_config.has_rigid_sph):
            film_candidate = False
            # A backing plate may enter the pressure kernel through the floor of a vessel.
            # Only moving boundaries and fixed walls within the shear layer can take a contact
            # impulse here. Preserve all pressure contributions and any ambiguous contact sets.
            if qd.static(legacy_coupler_config.has_fixed_rigid_sph):
                if boundaries_idx[2] >= 0 and boundaries_idx[3] != -2 and ret.volume >= -1e-3:
                    pair = qd.Vector([-1, -1], dt=gs.qd_int)
                    n_contacts = 0
                    has_moving_contact = 0
                    for i_bd_ in qd.static(range(N_BOUNDARIES)):
                        dist = gs.qd_float(1e9)
                        moving = 0
                        for i_slot in qd.static(range(N_BOUNDARIES)):
                            if ret.boundaries_idx[i_slot] == boundaries_idx[i_bd_]:
                                dist = ret.pair_surface_dist[i_slot]
                                moving = ret.moving[i_slot]
                        if qd.static(N_PARTICLE_LANES > 1):
                            dist = qd_block_min(dist)
                            moving = qd_block_max(moving)
                        if moving != 0 or dist < sph_info.particle_size[None]:
                            pair[0] = pair[1]
                            pair[1] = boundaries_idx[i_bd_]
                            n_contacts = n_contacts + 1
                            has_moving_contact = has_moving_contact | moving
                    if n_contacts == 2 and has_moving_contact != 0:
                        boundaries_idx = qd.Vector([pair[0], pair[1], -1, -1], dt=gs.qd_int)
            impact_link = qd.select(boundaries_idx[1] == -1, boundaries_idx[0], -1)
            fixed_clearance = gs.qd_float(0.0)
            if boundaries_idx[1] >= 0 and boundaries_idx[2] == -1:
                gap = gs.qd_float(0.0)
                relative_speed = gs.qd_float(0.0)
                moving_pair = qd.Vector.zero(gs.qd_int, 2)
                dist_pair = qd.Vector.zero(gs.qd_float, 2)
                grad_pair = qd.Matrix.zero(gs.qd_float, 2, 3)
                for i_side in qd.static(range(2)):
                    # Match each lane's local slot to the same contact before the reduction
                    moving = 0
                    dist = gs.qd_float(1e9)
                    grad = qd.Vector.zero(gs.qd_float, 3)
                    for i_slot in qd.static(range(N_BOUNDARIES)):
                        if ret.boundaries_idx[i_slot] == boundaries_idx[i_side]:
                            dist = ret.pair_surface_dist[i_slot]
                            moving = ret.moving[i_slot]
                            grad = ret.pair_volume_grad[i_slot, :]
                    if qd.static(N_PARTICLE_LANES > 1):
                        dist = qd_block_min(dist)
                        for i in qd.static(range(3)):
                            grad[i] = qd_block_sum(grad[i])
                    if qd.static(legacy_coupler_config.has_free_sph_box):
                        if qd.static(N_PARTICLE_LANES > 1):
                            moving = qd_block_max(moving)
                        moving_pair[i_side] = moving
                        dist_pair[i_side] = dist
                    grad_pair[i_side, :] = grad
                    gap = gap + dist
                # Bound normal closure by the relative speed at the sample. The actual
                # normal velocities enter the impulse after the pressure projection.
                if i_lane == 0:
                    # A gap narrower than two particle spacings can no longer
                    # support two full layers of liquid.
                    reach = 2.0 * sph_info.particle_size[None]
                    if boundaries_idx[1] < links_state.pos.shape[0]:
                        # Closing that the confined layer carries as compression no longer
                        # displaces the bulk over the same time interval.
                        grad0, grad1 = grad_pair[0, :], grad_pair[1, :]
                        if grad0.dot(grad1) < 0.0:
                            length = qd.min(grad0.norm(), grad1.norm())
                            normal0, normal1 = -grad0.normalized(), -grad1.normalized()
                            axis = (normal0 - normal1).normalized()
                            for i_side in range(2):
                                i_l = boundaries_idx[i_side]
                                v = func_vel_at_point(i_l, i_b, sph_state.particles.pos[i_p, i_b], links_state)
                                relative_speed = relative_speed + qd.select(i_side == 0, v, -v).dot(axis)
                            dt = sph_info.substep_dt[None]
                            reach = reach + dt * qd.max(relative_speed, 0.0)
                            if relative_speed > 0.0 and gap < reach:
                                film_gradient = -normal0.dot(normal1) * length
                                film_gap = gap
                                film_speed = relative_speed
                    film_candidate = gap < reach
                    # A candidate film can drain at a box edge. Check the residual motion
                    # after the squeeze impulse and its clearance from the fixed wall in
                    # kernel_refine_sph_impacts, once both velocities are known.
                    if qd.static(legacy_coupler_config.has_free_sph_box):
                        if ret.volume >= 0.0 and moving_pair.sum() == 1:
                            i_moving = moving_pair[1]
                            impact_link = boundaries_idx[i_moving]
                            fixed_clearance = dist_pair[1 - i_moving]
                if i_lane == 0 and film_candidate:
                    for i_side in qd.static(range(2)):
                        i_l = boundaries_idx[i_side]
                        if 0 <= i_l < sph_boundaries.links_n_film.shape[0]:
                            qd.atomic_add(sph_boundaries.links_n_film[i_l, i_b], 1)
            if i_lane == 0:
                if qd.static(legacy_coupler_config.has_free_sph_box):
                    # Only an isolated free box admits the point response below.
                    # Resolve eligibility once, before the contact and refinement passes.
                    i_box = -1
                    if 0 <= impact_link < links_state.pos.shape[0]:
                        I_l = [impact_link, i_b] if qd.static(legacy_coupler_config.batch_links_info) else impact_link
                        i_g = links_info.geom_start[I_l]
                        i_e = links_info.entity_idx[I_l]
                        if (
                            links_info.n_dofs[I_l] == 6
                            and entities_info.link_end[i_e] == entities_info.link_start[i_e] + 1
                            and links_info.geom_end[I_l] == i_g + 1
                            and geoms_info.type[i_g] == gs.GEOM_TYPE.BOX
                        ):
                            i_box = impact_link
                    sph_boundaries.impact_link[i_p, i_b] = i_box
                    sph_boundaries.fixed_clearance[i_p, i_b] = fixed_clearance
                sph_boundaries.film_candidate[i_p, i_b] = film_candidate
        if qd.static(legacy_coupler_config.has_fixed_sph_pairs):
            # Lanes may encounter the two surfaces in either order. Align each sum with the
            # sorted boundary indices before the same reduction used by the contact walk.
            has_moving = ret.has_moving
            if qd.static(N_PARTICLE_LANES > 1):
                has_moving = qd_block_sum(has_moving)
            has_fixed_pair = boundaries_idx[1] != -1 and boundaries_idx[2] == -1 and has_moving == 0
            if i_lane == 0:
                sph_boundaries.has_fixed_pair[i_p, i_b] = has_fixed_pair
            if has_fixed_pair:
                for i_bd_ in qd.static(range(2)):
                    reverse = ret.boundaries_idx[0] == boundaries_idx[1]
                    volume = qd.select(reverse, ret.pair_volume[1 - i_bd_], ret.pair_volume[i_bd_])
                    grad = qd.select(reverse, ret.pair_volume_grad[1 - i_bd_, :], ret.pair_volume_grad[i_bd_, :])
                    dist = qd.select(reverse, ret.pair_surface_dist[1 - i_bd_], ret.pair_surface_dist[i_bd_])
                    if qd.static(N_PARTICLE_LANES > 1):
                        volume = qd_block_sum(volume)
                        dist = qd_block_min(dist)
                        for k in qd.static(range(3)):
                            grad[k] = qd_block_sum(grad[k])
                    if i_lane == 0:
                        sph_boundaries.pair_volume_grad[i_p, i_b][i_bd_, :] = grad
                        sph_boundaries.pair_surface_dist[i_p, i_b][i_bd_] = qd.select(volume < -1e-3, -dist, dist)
        # The divergence theorem counts the kernel at the particle itself out of the volume of a solid that encloses it,
        # which turns it negative
        volume, surface_dist = ret.volume, ret.surface_dist
        if volume < -1e-3:
            volume = volume + 1.0
            surface_dist = -surface_dist
        volume = qd.math.clamp(volume, 0.0, 1.0)
        if i_lane == 0:
            if qd.static(legacy_coupler_config.has_rigid_sph):
                if boundaries_idx[1] >= 0:
                    if boundaries_idx[3] == -2:
                        # The merged slot can include any of the links
                        for i_l in range(sph_boundaries.links_share_support.shape[0]):
                            qd.atomic_or(sph_boundaries.links_share_support[i_l, i_b], 1)
                    else:
                        for i_bd_ in qd.static(range(N_BOUNDARIES)):
                            i_l = boundaries_idx[i_bd_]
                            if 0 <= i_l < sph_boundaries.links_share_support.shape[0]:
                                qd.atomic_or(sph_boundaries.links_share_support[i_l, i_b], 1)
                contact_width = (
                    sph_info.drop_diameter[None] if boundaries_idx[1] != -1 else sph_info.particle_size[None]
                )
                has_shear = sph_info.particles.inv_wall_distance[i_p] > 0.0 and sph_info.particles.mu[i_p] > 0.0
                if surface_dist < 0.5 * contact_width or (has_shear and surface_dist < sph_info.particle_size[None]):
                    for i_bd_ in qd.static(range(N_BOUNDARIES)):
                        i_l = boundaries_idx[i_bd_]
                        if 0 <= i_l < sph_boundaries.links_n_contacts.shape[0]:
                            if has_shear:
                                qd.atomic_add(sph_boundaries.links_n_shear[i_l, i_b], 1)
                            if surface_dist < 0.5 * contact_width:
                                qd.atomic_add(sph_boundaries.links_n_contacts[i_l, i_b], 1)
            sph_state.boundary.volume[i_p, i_b] = volume
            sph_state.boundary.volume_grad[i_p, i_b] = ret.volume_grad
            sph_state.boundary.moment_gravity[i_p, i_b] = ret.moment_gravity
            sph_state.boundary.vel_flux[i_p, i_b] = ret.vel_flux
            sph_state.boundary.film_gradient[i_p, i_b] = film_gradient
            sph_state.boundary.film_gap[i_p, i_b] = film_gap
            sph_state.boundary.film_speed[i_p, i_b] = film_speed
            sph_state.boundary.surface_dist[i_p, i_b] = surface_dist
            sph_state.boundary.impulse_coef[i_p, i_b] = 0.0
            sph_state.boundary.impulse_gravity_coef[i_p, i_b] = 0.0
            sph_state.boundary.boundaries_idx[i_p, i_b] = boundaries_idx
            sph_state.boundary.boundaries_impulse_coef[i_p, i_b] = qd.Vector.zero(gs.qd_float, N_BOUNDARIES)


@qd.func
def func_place_sph_boundary_segments(
    fem_state: FEMState,
    geoms_state: GeomsState,
    sph_boundaries: SPHBoundaries,
    fem_info: FEMInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
):
    """Place the segments of the moving boundaries in their own spatial hash grid."""
    for i_b in range(sph_boundaries.segments_extent_max.shape[0]):
        sph_boundaries.segments_extent_max[i_b] = 0.0

    if qd.static(legacy_coupler_config.has_rigid_sph):
        for i_l, i_b in qd.ndrange(*sph_boundaries.links_n_contacts.shape):
            sph_boundaries.links_n_contacts[i_l, i_b] = 0
            sph_boundaries.links_n_film[i_l, i_b] = 0
            sph_boundaries.links_n_shear[i_l, i_b] = 0
            sph_boundaries.links_has_pressure[i_l, i_b] = 0
            sph_boundaries.links_share_support[i_l, i_b] = 0

    n_fem_segments = 0
    if qd.static(legacy_coupler_config.has_fem_sph):
        n_fem_segments = sph_boundaries.fem_segments_tri_idx.shape[0]
    if qd.static(not (legacy_coupler_config.has_fem_sph or legacy_coupler_config.has_rigid_sph)):
        for i_b in range(sph_boundaries.hash_grid.n_particles.shape[0]):
            sph_boundaries.hash_grid.n_particles[i_b] = 0
    elif qd.static(legacy_coupler_config.use_local_segments):
        for i_b in range(sph_boundaries.segments.centroid.shape[1]):
            sph_boundaries.hash_grid.n_particles[i_b] = sph_boundaries.segments.centroid.shape[0]
    else:
        # Place each segment by its centroid. Reduce extents within the subgroup so just one lane
        # updates the maximum extent of the environment.
        N_SEGMENT_LANES = qd.static(32 if legacy_coupler_config.enable_cooperative_segments else 1)
        n_segments, n_envs = sph_boundaries.segments.centroid.shape
        n_chunks = (n_segments + N_SEGMENT_LANES - 1) // N_SEGMENT_LANES
        for i_b, i_chunk_, i_lane in qd.ndrange(n_envs, n_chunks, N_SEGMENT_LANES):
            i_sg = i_chunk_ * N_SEGMENT_LANES + i_lane
            extent = gs.qd_float(0.0)
            if i_sg < n_segments:
                corners, _, is_active = func_segment_corners(
                    i_sg, i_b, fem_state, geoms_state, sph_boundaries, fem_info, legacy_coupler_config, n_fem_segments
                )
                centroid = (
                    qd.Vector([corners[0, 0], corners[0, 1], corners[0, 2]])
                    + qd.Vector([corners[1, 0], corners[1, 1], corners[1, 2]])
                    + qd.Vector([corners[2, 0], corners[2, 1], corners[2, 2]])
                ) / 3.0
                sph_boundaries.segments.centroid[i_sg, i_b] = centroid
                sph_boundaries.segments.is_active[i_sg, i_b] = is_active
                # The particles around the segment mark it wet as they sum up the boundaries around them, and the wet
                # segments alone take an impulse (see kernel_sph_boundaries_impulse)
                sph_boundaries.segments_is_wet[i_sg, i_b] = False
                sph_boundaries.segments_impulse[i_sg, i_b] = qd.Vector.zero(gs.qd_float, 3)
                # A deformed FEM segment may stretch beyond its extent at rest
                if is_active:
                    for i_corner in qd.static(range(3)):
                        corner = qd.Vector([corners[i_corner, 0], corners[i_corner, 1], corners[i_corner, 2]])
                        extent = qd.max(extent, (corner - centroid).norm())
            if qd.static(N_SEGMENT_LANES > 1):
                extent = qd_block_max(extent)
            if i_lane == 0 and extent > 0.0:
                qd.atomic_max(sph_boundaries.segments_extent_max[i_b], extent)

        func_hash_sort_particles(
            sph_boundaries.segments.centroid, sph_boundaries.segments.is_active, sph_boundaries.hash_grid
        )

    # The other arrays of the segments are stored in the order of their hash grid (see SPHSegments)
    for i_sg_, i_b in qd.ndrange(
        *sph_boundaries.segments.area.shape, axes=qd.static(eoa(sph_boundaries.segments.area))
    ):
        if i_sg_ < sph_boundaries.hash_grid.n_particles[i_b]:
            i_sg = i_sg_
            if qd.static(legacy_coupler_config.use_local_segments):
                sph_boundaries.hash_grid.particles_idx[i_sg_, i_b] = i_sg_
                sph_boundaries.segments_is_wet[i_sg, i_b] = False
                sph_boundaries.segments_impulse[i_sg, i_b] = qd.Vector.zero(gs.qd_float, 3)
            else:
                i_sg = sph_boundaries.hash_grid.particles_idx[i_sg_, i_b]
            corners, vel, is_active = func_segment_corners(
                i_sg, i_b, fem_state, geoms_state, sph_boundaries, fem_info, legacy_coupler_config, n_fem_segments
            )
            corner_1 = qd.Vector([corners[0, 0], corners[0, 1], corners[0, 2]])
            corner_2 = qd.Vector([corners[1, 0], corners[1, 1], corners[1, 2]])
            corner_3 = qd.Vector([corners[2, 0], corners[2, 1], corners[2, 2]])
            # The surfaces wind counterclockwise about their outward normal, which points into the liquid
            area_normal = 0.5 * (corner_2 - corner_1).cross(corner_3 - corner_1)
            area = area_normal.norm()
            centroid = (corner_1 + corner_2 + corner_3) / 3.0
            if qd.static(legacy_coupler_config.use_local_segments):
                sph_boundaries.segments.centroid[i_sg, i_b] = centroid
                sph_boundaries.segments.is_active[i_sg, i_b] = is_active
            normal = area_normal / qd.max(area, legacy_coupler_info.EPS[None])
            for i in qd.static(range(3)):
                for i_corner in qd.static(range(3)):
                    sph_boundaries.segments.corners[i_sg_, i_corner, i, i_b] = corners[i_corner, i]
                sph_boundaries.segments.normal[i_sg_, i, i_b] = normal[i]
                sph_boundaries.segments.vel[i_sg_, i, i_b] = vel[i]
            sph_boundaries.segments.area[i_sg_, i_b] = area
            sph_boundaries.segments.extent[i_sg_, i_b] = qd.sqrt(
                qd.max(
                    (corner_1 - centroid).norm_sqr(), (corner_2 - centroid).norm_sqr(), (corner_3 - centroid).norm_sqr()
                )
            )


@qd.func
def func_boundary_walk(
    i_lane: int,
    i_b: int,
    pos: qd.types.vector(3),
    ret: qd.template(),
    geoms_state: GeomsState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
    func_task: qd.template(),
    n_lanes: qd.template(),
):
    """
    Run a task on every segment of the moving boundaries of the SPH liquid that may lie within the support radius of a
    point.

    The segments come from the hash grid of the segments placed in the world frame, then from the grid of each fixed
    geom near the domain, in the frame of the geom. `func_task` takes the environment, the source of the segment (0 for
    the world frame), the index of the segment in the world frame (-1 for a fixed geom), its boundary,
    its centroid relative to the particle, its kernel volume around the point, the gradient and the first
    moment applied to gravity in the world frame, the velocity of the segment dotted with the gradient,
    the distance from the point to the segment, `ret` and the
    boundaries, in this order, and accumulates its result in `ret`. With `n_lanes` above one, the lanes of a subgroup
    take the point together, each taking its share of the segments, and their shares of `ret` sum up after.
    """
    support_radius, w_norm = sph_info.wall_radius[None], sph_info.wall_w_norm[None]
    EPS = legacy_coupler_info.EPS[None]
    gravity = sph_info.gravity[i_b]
    n_sources = 1
    if qd.static(legacy_coupler_config.has_fixed_rigid_sph):
        n_sources = 1 + sph_boundaries.n_near_fixed_geoms[i_b]
    # Source zero is the world grid. Fixed triangles alone have only their own
    # local grids, so the world grid has no cells to look up in that case.
    HAS_WORLD_GRID = qd.static(
        legacy_coupler_config.has_fem_sph
        or (legacy_coupler_config.has_rigid_sph and not legacy_coupler_config.use_local_segments)
    )
    n_fem_segments = 0
    if qd.static(legacy_coupler_config.has_fem_sph):
        n_fem_segments = sph_boundaries.fem_segments_tri_idx.shape[0]
    FIRST_SOURCE = qd.static(0 if HAS_WORLD_GRID else 1)
    for i_src in range(FIRST_SOURCE, n_sources):
        pos_src, rot, cell_start, n_cells, cell_origin, cell_size, reach = func_boundary_source_cells(
            i_src, i_b, pos, geoms_state, sph_boundaries, support_radius, legacy_coupler_config, EPS
        )
        gravity_src = rot.transpose() @ gravity
        # Each lane looks up the items of one cell, as many cells at a time as lanes, and the lanes number the items of
        # these cells as one run with a prefix sum over the subgroup. Each lane screens one item, a world
        # segment or a fixed triangle. A triangle registered in several cells contributes
        # only in the first cell shared by its bounding box and the query.
        n_cells_yz = n_cells[1] * n_cells[2]
        n_cells_box = n_cells[0] * n_cells_yz
        for i_chunk_ in range((n_cells_box + n_lanes - 1) // n_lanes):
            i_cell_ = i_chunk_ * n_lanes + i_lane
            if qd.static(not HAS_WORLD_GRID):
                i_cell_ = 0
            i_item_start = 0
            n_items = 0
            if i_cell_ < n_cells_box:
                offset = qd.Vector(
                    [i_cell_ // n_cells_yz, i_cell_ // n_cells[2] % n_cells[1], i_cell_ % n_cells[2]], dt=qd.i32
                )
                # A fixed triangle may enter the support ball outside the cell where
                # we account for it. Only cull cells of moving segments by distance.
                cell_lower = cell_origin + offset * cell_size
                if i_src > 0 or qd.max(cell_lower - pos_src, pos_src - cell_lower - cell_size, 0.0).norm() < reach:
                    i_item_start, n_items = func_boundary_source_cell(
                        i_src, i_b, cell_start + offset, sph_boundaries, legacy_coupler_config
                    )
            n_items_incl = n_items
            n_items_chunk = n_items
            if qd.static(n_lanes > 1 and HAS_WORLD_GRID):
                n_items_incl, n_items_chunk = qd_block_scan(n_items)
            for j_chunk_ in range((n_items_chunk + n_lanes - 1) // n_lanes):
                i_item_ = j_chunk_ * n_lanes + i_lane
                i_item = i_item_start + i_item_
                if qd.static(n_lanes > 1 and HAS_WORLD_GRID):
                    j_lane = 0
                    for i_step in qd.static(range(5)):
                        if qd_block_shuffle(n_items_incl, j_lane + (16 >> i_step) - 1) <= i_item_:
                            j_lane = j_lane + (16 >> i_step)
                    n_items_incl_lane = qd_block_shuffle(n_items_incl, j_lane)
                    n_items_lane = qd_block_shuffle(n_items, j_lane)
                    i_item = qd_block_shuffle(i_item_start, j_lane) + i_item_ - (n_items_incl_lane - n_items_lane)
                if i_item_ < n_items_chunk:
                    i_bd = -1
                    i_sg = -1
                    volume = gs.qd_float(0.0)
                    grad = qd.Vector.zero(gs.qd_float, 3)
                    moment = qd.Vector.zero(gs.qd_float, 3)
                    vel_flux = gs.qd_float(0.0)
                    dist = support_radius
                    arm = qd.Vector.zero(gs.qd_float, 3)
                    if qd.static(HAS_WORLD_GRID):
                        if i_src == 0:
                            extent = sph_boundaries.segments.extent[i_item, i_b]
                            i_sg = sph_boundaries.hash_grid.particles_idx[i_item, i_b]
                            centroid = sph_boundaries.segments.centroid[i_sg, i_b]
                            if (centroid - pos).norm() < support_radius + extent:
                                corners = qd.Matrix.zero(gs.qd_float, 3, 3)
                                normal = qd.Vector.zero(gs.qd_float, 3)
                                vel = qd.Vector.zero(gs.qd_float, 3)
                                for i in qd.static(range(3)):
                                    for j in qd.static(range(3)):
                                        corners[j, i] = sph_boundaries.segments.corners[i_item, j, i, i_b]
                                    normal[i] = sph_boundaries.segments.normal[i_item, i, i_b]
                                    if qd.static(legacy_coupler_config.has_fem_sph):
                                        vel[i] = sph_boundaries.segments.vel[i_item, i, i_b]
                                area = sph_boundaries.segments.area[i_item, i_b]
                                i_bd = sph_boundaries.segments_boundary_idx[i_sg]
                                volume, grad, moment = func_segment_volume(
                                    pos,
                                    gravity,
                                    corners,
                                    normal,
                                    area,
                                    extent,
                                    sph_boundaries.quad_points_bary,
                                    sph_boundaries.quad_points_weight,
                                    support_radius,
                                    w_norm,
                                )
                                dist = func_segment_dist(pos, corners, EPS)
                                vel_flux = vel.dot(grad)
                                arm = centroid - pos
                    if qd.static(legacy_coupler_config.has_fixed_rigid_sph):
                        if i_src > 0:
                            i_t = sph_boundaries.fixed_cells_tri_reg[i_item]
                            i_fg = sph_boundaries.near_fixed_geoms_idx[i_src - 1, i_b]
                            i_bd = sph_boundaries.fixed_geoms_boundary_idx[i_fg]
                            if qd.static(legacy_coupler_config.use_local_segments):
                                if i_t < sph_boundaries.rigid_segments_corners.shape[0]:
                                    i_sg = i_t
                                else:
                                    i_t = i_t - sph_boundaries.rigid_segments_corners.shape[0]
                            corners = qd.Matrix.zero(gs.qd_float, 3, 3)
                            point = pos_src
                            acceleration = gravity_src
                            if i_sg >= 0:
                                point = pos
                                acceleration = gravity
                                for i in qd.static(range(3)):
                                    for j in qd.static(range(3)):
                                        corners[j, i] = sph_boundaries.segments.corners[i_sg, j, i, i_b]
                            else:
                                corners = sph_boundaries.fixed_tris_corners[i_t]
                            volume, grad, moment, dist = func_integrate_panel(
                                point, acceleration, corners, sph_boundaries, support_radius, w_norm
                            )
                            if i_sg >= 0:
                                arm = sph_boundaries.segments.centroid[i_sg, i_b] - pos
                            else:
                                grad = rot @ grad
                                moment = rot @ moment
                    if i_bd >= 0:
                        if qd.static(legacy_coupler_config.has_rigid_sph):
                            # Rotation about the particle preserves the integral of a radial
                            # kernel. Its rate therefore uses the rigid velocity at the particle.
                            if i_sg >= n_fem_segments:
                                vel_flux = func_vel_at_point(i_bd, i_b, pos, links_state).dot(grad)
                        func_task(
                            i_b,
                            i_src,
                            i_sg,
                            i_bd,
                            arm,
                            volume,
                            grad,
                            moment,
                            vel_flux,
                            dist,
                            ret,
                            sph_boundaries,
                        )


@qd.func
def func_task_sum_boundaries(
    i_b: int,
    i_src: int,
    i_sg: int,
    i_bd: int,
    arm: qd.types.vector(3),
    volume: float,
    volume_grad: qd.types.vector(3),
    moment_gravity: qd.types.vector(3),
    vel_flux: float,
    surface_dist: float,
    ret: qd.template(),
    sph_boundaries: SPHBoundaries,
):
    ret.volume = ret.volume + volume
    ret.volume_grad = ret.volume_grad + volume_grad
    ret.moment_gravity = ret.moment_gravity + moment_gravity
    ret.vel_flux = ret.vel_flux + vel_flux
    ret.surface_dist = qd.min(ret.surface_dist, surface_dist)
    if volume_grad.norm_sqr() > 0.0:
        func_boundaries_add(i_bd, ret)
        # Only the segments with liquid around them take an impulse (see kernel_sph_boundaries_impulse). Every particle
        # around a segment writes the same flag, whatever their order.
        if i_sg >= 0:
            sph_boundaries.segments_is_wet[i_sg, i_b] = True
            ret.has_moving = 1
        # These slots remain stable unless a boundary overflows the array. Only unmerged pairs use the sums
        for i_side in qd.static(range(ret.boundaries_idx.n)):
            if ret.boundaries_idx[i_side] == i_bd:
                if qd.static(i_side < 2):
                    ret.pair_volume[i_side] = ret.pair_volume[i_side] + volume
                ret.pair_volume_grad[i_side, :] = ret.pair_volume_grad[i_side, :] + volume_grad
                ret.pair_surface_dist[i_side] = qd.min(ret.pair_surface_dist[i_side], surface_dist)
                if i_sg >= 0:
                    ret.moving[i_side] = 1


@qd.func
def func_task_sum_each_boundary(
    i_b: int,
    i_src: int,
    i_sg: int,
    i_bd: int,
    arm: qd.types.vector(3),
    volume: float,
    volume_grad: qd.types.vector(3),
    moment_gravity: qd.types.vector(3),
    vel_flux: float,
    surface_dist: float,
    ret: qd.template(),
    sph_boundaries: SPHBoundaries,
):
    # The boundaries of the particle are known from the placement of the segments, the last one taking all the others
    # when it is marked -2 (see func_boundaries_merge)
    N_BOUNDARIES = qd.static(ret.boundaries_idx.n)
    # Pressure integrates the closed surface. A film can only transmit a
    # contact load to the faces on its side of a moving solid. In particular
    # the back of a side face cannot deflect water under a flat base.
    facing = not ret.is_confined or i_sg < ret.n_fem_segments or arm.dot(volume_grad) >= 0.0
    if volume_grad.norm_sqr() > 0.0 and facing:
        i_bd_ = -1
        for j_bd_ in qd.static(range(N_BOUNDARIES)):
            if ret.boundaries_idx[j_bd_] == i_bd:
                i_bd_ = j_bd_
        if i_bd_ < 0 and ret.boundaries_idx[N_BOUNDARIES - 1] == -2:
            i_bd_ = N_BOUNDARIES - 1
        for j_bd_ in qd.static(range(N_BOUNDARIES)):
            if i_bd_ == j_bd_:
                ret.boundaries_volume[j_bd_] = ret.boundaries_volume[j_bd_] + volume
                for i in qd.static(range(3)):
                    ret.boundaries_volume_grad[j_bd_, i] = ret.boundaries_volume_grad[j_bd_, i] + volume_grad[i]
                ret.boundaries_vel_flux[j_bd_] = ret.boundaries_vel_flux[j_bd_] + vel_flux
                ret.boundaries_surface_dist[j_bd_] = qd.min(ret.boundaries_surface_dist[j_bd_], surface_dist)


@qd.func
def func_boundaries_add(i_bd: int, ret: qd.template()):
    """
    Add a boundary to those of lowest index around a particle.

    A boundary met once the slots are full replaces the one of the highest index if its own index is lower, and the
    boundaries left out mark that there are more. The boundaries of lowest index over the segments are then exactly
    those of the slots, whatever the order in which the segments come.
    """
    N_BOUNDARIES = qd.static(ret.boundaries_idx.n)
    is_known = False
    i_bd_free_ = -1
    i_bd_highest_ = 0
    i_bd_highest = ret.boundaries_idx[0]
    for j_bd_ in qd.static(range(N_BOUNDARIES)):
        if ret.boundaries_idx[j_bd_] == i_bd:
            is_known = True
        if ret.boundaries_idx[j_bd_] < 0 and i_bd_free_ < 0:
            i_bd_free_ = j_bd_
        if ret.boundaries_idx[j_bd_] > i_bd_highest:
            i_bd_highest_ = j_bd_
            i_bd_highest = ret.boundaries_idx[j_bd_]
    if not is_known:
        i_bd_ = i_bd_free_
        if i_bd_free_ < 0:
            ret.has_more_boundaries = True
            if i_bd < i_bd_highest:
                i_bd_ = i_bd_highest_
        for j_bd_ in qd.static(range(N_BOUNDARIES)):
            if i_bd_ == j_bd_:
                ret.boundaries_idx[j_bd_] = i_bd


@qd.func
def func_boundaries_merge(ret: qd.template(), n_lanes: qd.template()):
    """
    Return the boundaries of lowest index around a particle over the lanes taking it, from those of each lane.

    The boundaries come in ascending order, -1 past the last one, the last slot taking all the boundaries from its own
    on, marked -2, when there are more boundaries than slots. Each lane keeps its own boundaries of lowest index (see
    func_boundaries_add), among which lie those of lowest index over all the lanes.
    """
    N_BOUNDARIES = qd.static(ret.boundaries_idx.n)
    boundaries_idx = qd.Vector([-1] * N_BOUNDARIES, dt=gs.qd_int)
    is_merged = ret.has_more_boundaries
    i_bd_prev = -1
    for i_bd_ in qd.static(range(N_BOUNDARIES + 1)):
        i_bd_next = 2147483647
        for j_bd_ in qd.static(range(N_BOUNDARIES)):
            if ret.boundaries_idx[j_bd_] > i_bd_prev:
                i_bd_next = qd.min(i_bd_next, ret.boundaries_idx[j_bd_])
        if qd.static(n_lanes > 1):
            i_bd_next = qd_block_min(i_bd_next)
        if i_bd_next < 2147483647:
            if qd.static(i_bd_ < N_BOUNDARIES):
                boundaries_idx[i_bd_] = i_bd_next
            else:
                is_merged = True
        i_bd_prev = i_bd_next
    if qd.static(n_lanes > 1):
        is_merged = qd_block_max(qd.select(is_merged, 1, 0)) > 0
    if is_merged:
        boundaries_idx[N_BOUNDARIES - 1] = -2
    return boundaries_idx


@qd.func
def func_project_on_bounds(
    vel_free: qd.types.vector(3),
    normals: qd.types.matrix(4, 3),
    bounds: qd.types.vector(4),
    mass_ratios: qd.types.vector(4),
    violation_tol: float,
    legacy_coupler_info: LegacyCouplerInfo,
    n_bounds: int,
):
    """
    Project the free velocity onto the relative normal velocity bounds and return the velocity and multipliers.

    Each link shares its effective mass equally among its candidate contacts. A unit change in the particle
    velocity along a normal changes that link's velocity by the corresponding mass ratio in the opposite
    direction. Including this response in the relative velocity keeps the opposing impulses finite when
    a moving link squeezes liquid against a wall.

    Where the prescribed boundaries would require a speed above sqrt(3) times their largest speed,
    the speed that three bounds at right angles call for, relax them by a shared slack. Two nearly opposite normals
    of approaching prescribed boundaries would otherwise require a speed growing without limit.
    By duality, a velocity meeting the bounds is at least as fast as the mean of the bounds over the length of
    the mean of their normals, for any non-negative weights summing to one. The slack is the largest excess of the mean
    of the bounds over the speed limit times that length, at the weights cancelling the normals of each subset best.
    The nearest velocity then meets as equalities the first set of bounds whose multipliers are non-negative
    and whose solution meets all the others, the solution of a strictly convex problem being unique.
    """
    speed_max = qd.sqrt(3.0) * qd.select(mass_ratios == 0.0, qd.abs(bounds), 0.0).max()
    slack = gs.qd_float(0.0)
    for i_mask in range(3, 1 << n_bounds):
        # The subsets of at least 2 of the bounds, as the columns of the normals and a row of ones, unused ones padded
        normals_aug = qd.Matrix.zero(gs.qd_float, 4, 4)
        n_bounds_subset = 0
        for i_bound in qd.static(range(4)):
            if (i_mask >> i_bound) & 1 and mass_ratios[i_bound] == 0.0:
                for i in qd.static(range(3)):
                    normals_aug[i, i_bound] = normals[i_bound, i]
                normals_aug[3, i_bound] = 1.0
                n_bounds_subset = n_bounds_subset + 1
        if n_bounds_subset >= 2:
            gram = normals_aug.transpose() @ normals_aug
            rhs = normals_aug.transpose() @ qd.Vector([0.0, 0.0, 0.0, 1.0], dt=gs.qd_float)
            for i_bound in qd.static(range(4)):
                if not ((i_mask >> i_bound) & 1):
                    gram[i_bound, i_bound] = 1.0
            if gram.determinant() > legacy_coupler_info.NORMALS_INDEPENDENCE_MIN[None]:
                weights_raw = gram.inverse() @ rhs
                weights_sum = weights_raw.sum()
                if weights_raw.min() >= 0.0 and weights_sum > 0.0:
                    weights = weights_raw / weights_sum
                    normals_mean = normals_aug @ weights
                    normals_mean_norm = normals_mean[:3].norm()
                    slack = qd.max(slack, weights.dot(bounds) - speed_max * normals_mean_norm)
    bounds_relaxed = qd.select(mass_ratios == 0.0, bounds - slack, bounds)
    vel = vel_free
    lambdas = qd.Vector.zero(gs.qd_float, 4)
    violation_best = (bounds_relaxed - normals @ vel_free).max()
    # Enumerate active sets. Inactive rows are identity equations with zero right-hand side
    for i_mask in range(1, 1 << n_bounds):
        if violation_best > violation_tol:
            normals_set = qd.Matrix.zero(gs.qd_float, 4, 3)
            diag = qd.Vector([1.0, 1.0, 1.0, 1.0], dt=gs.qd_float)
            rhs = qd.Vector.zero(gs.qd_float, 4)
            for i_bound in qd.static(range(4)):
                if (i_mask >> i_bound) & 1:
                    normals_set[i_bound, :] = normals[i_bound, :]
                    diag[i_bound] = mass_ratios[i_bound]
                    rhs[i_bound] = bounds_relaxed[i_bound] - normals[i_bound, :].dot(vel_free)
            gram = normals_set @ normals_set.transpose()
            for i_bound in qd.static(range(4)):
                gram[i_bound, i_bound] = gram[i_bound, i_bound] + diag[i_bound]
            if gram.determinant() > legacy_coupler_info.NORMALS_INDEPENDENCE_MIN[None]:
                lambdas_set = gram.inverse() @ rhs
                if lambdas_set.min() >= 0.0:
                    vel_set = vel_free + normals.transpose() @ lambdas_set
                    violation = (bounds_relaxed - normals @ vel_set - mass_ratios * lambdas_set).max()
                    if violation < violation_best:
                        violation_best = violation
                        vel = vel_set
                        lambdas = lambdas_set
    return vel, lambdas


@qd.func
def func_sph_box_surface(
    i_g: int,
    i_b: int,
    pos: qd.types.vector(3),
    geoms_state: GeomsState,
    geoms_info: GeomsInfo,
    legacy_coupler_info: LegacyCouplerInfo,
):
    quat = geoms_state.quat[i_g, i_b]
    local = qd_inv_transform_by_trans_quat(pos, geoms_state.pos[i_g, i_b], quat)
    dist, grad = sdf.func_box_sdf_and_grad(
        local,
        box_half_ext=0.5 * geoms_info.data[i_g][:3],
        eps=legacy_coupler_info.EPS[None],
        need_grad=True,
    )
    return dist, qd_transform_by_quat(grad, quat)


@qd.kernel(fastcache=True)
def kernel_sph_crossings(
    sph_state: SPHState,
    geoms_state: GeomsState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    geoms_info: GeomsInfo,
    links_info: LinksInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
):
    # A sample outside the contact layer can still cross a wall in this step.
    # Count these contacts after pressure, before sharing the inertia of the link.
    n_particles, n_envs = sph_state.particles_reordered.pos.shape
    for i_p_, i_b in qd.ndrange(n_particles, n_envs):
        if sph_state.particles_reordered.is_active[i_p_, i_b]:
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            pair = sph_state.boundary.boundaries_idx[i_p, i_b]
            i_l = pair[0]
            dist = sph_state.boundary.surface_dist[i_p, i_b]
            speed = gs.qd_float(0.0)
            if 0 <= i_l < links_state.pos.shape[0] and pair[1] == -1 and dist >= 0.5 * sph_info.particle_size[None]:
                # A pressure flux integrates velocities at different points. Its
                # gradient can cancel even on a rotating wall with nonzero flux.
                # A point contact uses the velocity at the particle instead.
                pos = sph_state.particles_reordered.pos[i_p_, i_b]
                vel = sph_state.particles_reordered.vel[i_p_, i_b]
                relative = vel - func_vel_at_point(i_l, i_b, pos, links_state)
                grad = sph_state.boundary.volume_grad[i_p, i_b]
                I_l = [i_l, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_l
                if qd.static(legacy_coupler_config.has_free_sph_box):
                    if (
                        sph_boundaries.impact_link[i_p, i_b] == i_l
                        and sph_state.particles_reordered.dfsph_factor[i_p_, i_b] == 0.0
                    ):
                        i_g = links_info.geom_start[I_l]
                        dist, outward = func_sph_box_surface(
                            i_g, i_b, pos, geoms_state, geoms_info, legacy_coupler_info
                        )
                        grad = -outward
                magnitude = grad.norm()
                rate = grad.dot(relative)
                if (
                    not links_info.is_fixed[I_l]
                    and magnitude > 0.0
                    and rate * sph_info.substep_dt[None] >= dist * magnitude
                ):
                    speed = rate / magnitude
                    if qd.static(legacy_coupler_config.has_rigid_sph):
                        qd.atomic_add(sph_boundaries.links_n_contacts[i_l, i_b], 1)
            sph_boundaries.crossing_speed[i_p, i_b] = speed


@qd.func
def func_sph_point_response(
    i_l: int,
    i_b: int,
    pos: qd.types.vector(3),
    normal: qd.types.vector(3),
    links_state: LinksState,
    links_info: LinksInfo,
    entities_info: EntitiesInfo,
    legacy_coupler_config: qd.template(),
    refine_box: qd.template(),
):
    # A thin body can roll easily but resist tipping. Project its inverse
    # inertia on the actual moment arm, both for a sweep and at contact.
    I_l = [i_l, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_l
    i_e = links_info.entity_idx[I_l]
    arm = pos - links_state.root_COM[i_l, i_b]
    translation = gs.qd_float(0.0)
    rotation = gs.qd_float(0.0)
    if links_info.n_dofs[I_l] == 6 and entities_info.link_end[i_e] == entities_info.link_start[i_e] + 1:
        lever = arm.cross(normal)
        translation = 1.0 / links_state.cinr_mass[i_l, i_b]
        rotation = lever.dot(links_state.cinr_inertial[i_l, i_b].inverse() @ lever)
        if qd.static(refine_box and legacy_coupler_config.use_midpoint_rotation):
            rotation = 0.5 * rotation
    else:
        invweight = links_info.invweight[I_l]
        offset = arm - links_state.inertial_pos[i_l, i_b]
        translation = invweight[0]
        rotation = invweight[1] * offset.cross(normal).norm_sqr()
    return translation, rotation


@qd.kernel(fastcache=True)
def kernel_sph_boundary_contacts(
    sph_state: SPHState,
    geoms_state: GeomsState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    geoms_info: GeomsInfo,
    links_info: LinksInfo,
    entities_info: EntitiesInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
):
    """Exchange normal contact impulses and viscous shear between the liquid and its boundaries."""
    # The first boundary walk marks every segment that has a nonzero gradient at a particle
    N_SEGMENT_LANES = qd.static(32 if legacy_coupler_config.enable_cooperative_segments else 1)
    n_segments, n_envs = sph_boundaries.segments_impulse.shape
    n_fem_segments = 0
    if qd.static(legacy_coupler_config.has_fem_sph):
        n_fem_segments = sph_boundaries.fem_segments_tri_idx.shape[0]
    if qd.static(legacy_coupler_config.has_rigid_sph):
        particle_size = sph_info.particle_size[None]
        # On GPU, the lanes of a subgroup take consecutive segments of the hash grid, which mostly belong to the same
        # link, and sum their shares over each run of lanes of the same link before a single lane of the run adds them
        # to the link, sparing the atomic operations that every segment would otherwise queue on the same link.
        n_chunks = (n_segments + N_SEGMENT_LANES - 1) // N_SEGMENT_LANES
        for i_b, i_chunk_, i_lane in qd.ndrange(n_envs, n_chunks, N_SEGMENT_LANES):
            i_sg_ = i_chunk_ * N_SEGMENT_LANES + i_lane
            i_l = -1
            segment_mass = gs.qd_float(0.0)
            if i_sg_ < sph_boundaries.hash_grid.n_particles[i_b]:
                i_sg = sph_boundaries.hash_grid.particles_idx[i_sg_, i_b]
                if i_sg >= n_fem_segments and sph_boundaries.segments_is_wet[i_sg, i_b]:
                    i_g = sph_boundaries.rigid_segments_geom_idx[i_sg - n_fem_segments]
                    i_l = geoms_info.link_idx[i_g]
                    segment_mass = sph_boundaries.rho0[None] * sph_boundaries.segments.area[i_sg_, i_b] * particle_size
            is_tail = i_l >= 0
            if qd.static(N_SEGMENT_LANES > 1):
                i_l_prev, i_l_next = qd_slot_neighbors(i_lane, i_l)
                segment_mass, is_tail = qd_segmented_sum(i_lane, i_l, i_l_prev, i_l_next, segment_mass)
            if is_tail:
                func_exact_sum_add(i_l, i_b, segment_mass, sph_boundaries.links_added_mass_sums)
        for i_l, i_b in qd.ndrange(
            *sph_boundaries.links_added_mass.shape, axes=qd.static(eoa(sph_boundaries.links_added_mass))
        ):
            sph_boundaries.links_added_mass[i_l, i_b] = func_exact_sum_take(
                i_l, i_b, sph_boundaries.links_added_mass_sums
            )

    # A particle reaching a boundary loses its velocity into the boundary, relative to it, the boundary taking the
    # opposite impulse. The density solve holds the liquid off the boundary only where the particle has enough liquid
    # neighbors, which a particle at the free surface lacks. Each boundary near the particle bounds the velocity along
    # its own volume gradient, and the bounds are met jointly: a particle pressed between two boundaries, as under a
    # link resting on another, meets both, where their summed gradient cancels along the direction between them. A
    # particle inside a boundary is moved out to its surface, since the bound only stops it from moving further in.
    # On GPU, the lanes of a subgroup take a particle together, as they do to place the segments
    N_PARTICLE_LANES = qd.static(32 if legacy_coupler_config.enable_cooperative_particles else 1)
    N_BOUNDARIES = qd.static(4)
    n_particles, n_envs = sph_state.particles_reordered.pos.shape
    # The environments run fastest, as the arrays keep them innermost
    for i_p_, i_b, i_lane in qd.ndrange(n_particles, n_envs, N_PARTICLE_LANES):
        i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
        is_bounded = False
        crossing_speed = gs.qd_float(0.0)
        has_shear = False
        if sph_state.particles_reordered.is_active[i_p_, i_b]:
            boundaries_idx = sph_state.boundary.boundaries_idx[i_p, i_b]
            contact_width = sph_info.drop_diameter[None] if boundaries_idx[1] != -1 else sph_info.particle_size[None]
            dist = sph_state.boundary.surface_dist[i_p, i_b]
            is_bounded = dist < 0.5 * contact_width
            if qd.static(legacy_coupler_config.has_rigid_sph):
                is_bounded = is_bounded or sph_boundaries.film_candidate[i_p, i_b] != 0
            if qd.static(legacy_coupler_config.has_rigid_sph or legacy_coupler_config.has_fixed_rigid_sph):
                crossing_speed = sph_boundaries.crossing_speed[i_p, i_b]
                is_bounded = is_bounded or crossing_speed > 0.0
                has_shear = (
                    sph_info.particles.inv_wall_distance[i_p] > 0.0
                    and sph_info.particles.mu[i_p] > 0.0
                    and sph_state.particles_reordered.dfsph_factor[i_p_, i_b] != 0.0
                )
                if has_shear:
                    is_bounded = is_bounded or dist < sph_info.particle_size[None]
        # The kernel volume, its gradient, the rate the moving segments change it and the signed distance to the surface
        # of each boundary around the particle. A particle around a single boundary takes them from its sums over all
        # the segments around it. Two fixed surfaces already have separate sums from the first traversal.
        is_confined = False
        if qd.static(legacy_coupler_config.has_rigid_sph):
            is_confined = (
                sph_boundaries.film_candidate[i_p, i_b] != 0
                and sph_state.boundary.surface_dist[i_p, i_b] > 0.0
                and sph_state.particles_reordered.dfsph_factor[i_p_, i_b] != 0.0
            )
        ret = qd.Struct(
            is_confined=is_confined,
            n_fem_segments=n_fem_segments,
            boundaries_idx=sph_state.boundary.boundaries_idx[i_p, i_b],
            boundaries_volume=qd.Vector.zero(gs.qd_float, N_BOUNDARIES),
            boundaries_volume_grad=qd.Matrix.zero(gs.qd_float, N_BOUNDARIES, 3),
            boundaries_vel_flux=qd.Vector.zero(gs.qd_float, N_BOUNDARIES),
            boundaries_surface_dist=qd.Vector([1e9] * N_BOUNDARIES, dt=gs.qd_float),
        )
        has_fixed_pair = False
        if qd.static(legacy_coupler_config.has_fixed_sph_pairs):
            has_fixed_pair = sph_boundaries.has_fixed_pair[i_p, i_b] != 0
        if is_bounded and ret.boundaries_idx[1] != -1 and not has_fixed_pair:
            func_boundary_walk(
                i_lane,
                i_b,
                sph_state.particles_reordered.pos[i_p_, i_b],
                ret,
                geoms_state,
                links_state,
                sph_boundaries,
                sph_info,
                legacy_coupler_info,
                legacy_coupler_config,
                func_task_sum_each_boundary,
                n_lanes=N_PARTICLE_LANES,
            )
            if qd.static(N_PARTICLE_LANES > 1):
                for i_bd_ in qd.static(range(N_BOUNDARIES)):
                    ret.boundaries_volume[i_bd_] = qd_block_sum(ret.boundaries_volume[i_bd_])
                    ret.boundaries_vel_flux[i_bd_] = qd_block_sum(ret.boundaries_vel_flux[i_bd_])
                    ret.boundaries_surface_dist[i_bd_] = qd_block_min(ret.boundaries_surface_dist[i_bd_])
                    for i in qd.static(range(3)):
                        ret.boundaries_volume_grad[i_bd_, i] = qd_block_sum(ret.boundaries_volume_grad[i_bd_, i])
        film_width = gs.qd_float(0.0)
        drop_compression_speed = gs.qd_float(0.0)
        film_boundaries_idx = qd.Vector([-1, -1], dt=gs.qd_int)
        if is_bounded and i_lane == 0:
            pos = sph_state.particles_reordered.pos[i_p_, i_b]
            vel_free = sph_state.particles_reordered.vel[i_p_, i_b]
            if ret.boundaries_idx[1] == -1:
                volume_grad = sph_state.boundary.volume_grad[i_p, i_b]
                for i in qd.static(range(3)):
                    ret.boundaries_volume_grad[0, i] = volume_grad[i]
                ret.boundaries_vel_flux[0] = sph_state.boundary.vel_flux[i_p, i_b]
                ret.boundaries_surface_dist[0] = sph_state.boundary.surface_dist[i_p, i_b]
            elif has_fixed_pair:
                if qd.static(legacy_coupler_config.has_fixed_sph_pairs):
                    # The fixed mesh traversal carries zero velocity flux on both surfaces
                    for i_bd_ in qd.static(range(2)):
                        ret.boundaries_volume_grad[i_bd_, :] = sph_boundaries.pair_volume_grad[i_p, i_b][i_bd_, :]
                        ret.boundaries_surface_dist[i_bd_] = sph_boundaries.pair_surface_dist[i_p, i_b][i_bd_]
            else:
                # The divergence theorem counts the kernel at the particle itself out of the volume of a solid that
                # encloses it, which turns it negative
                for i_bd_ in qd.static(range(N_BOUNDARIES)):
                    if ret.boundaries_volume[i_bd_] < -1e-3:
                        ret.boundaries_surface_dist[i_bd_] = -ret.boundaries_surface_dist[i_bd_]
            # The approach velocity of the particle toward each boundary close to it, along the volume gradient of the
            # boundary relative to its segments, is bounded from below by zero
            normals = qd.Matrix.zero(gs.qd_float, 4, 3)
            bounds = qd.Vector.zero(gs.qd_float, 4)
            mass_ratios = qd.Vector.zero(gs.qd_float, 4)
            bounds_bd_idx = qd.Vector([-1, -1, -1, -1], dt=gs.qd_int)
            n_bounds = 0
            # A particle can sample a film without lying at its midplane. Test the separation
            # of the faces independently of the position of the particle in that layer.
            gap = ret.boundaries_surface_dist[0] + ret.boundaries_surface_dist[1]
            # Infer the available liquid thickness from the liquid neighbors
            # alone. Solid kernel volume cannot fill a dry part of the gap.
            limit = sph_info.drop_diameter[None]
            in_range = gap < limit
            if qd.static(legacy_coupler_config.has_rigid_sph):
                if sph_state.particles_reordered.dfsph_factor[i_p_, i_b] != 0.0:
                    limit = func_liquid_thickness(sph_state.inv_weight[i_p_, i_b], sph_info)
                    in_range = in_range or sph_boundaries.film_candidate[i_p, i_b] != 0
            is_film = (
                ret.boundaries_idx[2] == -1
                and in_range
                and ret.boundaries_volume_grad[0, :].dot(ret.boundaries_volume_grad[1, :]) < 0.0
            )
            pos_shift = qd.Vector.zero(gs.qd_float, 3)
            for i_bd_ in range(N_BOUNDARIES):
                volume_grad = qd.Vector(
                    [
                        ret.boundaries_volume_grad[i_bd_, 0],
                        ret.boundaries_volume_grad[i_bd_, 1],
                        ret.boundaries_volume_grad[i_bd_, 2],
                    ]
                )
                boundary_grad_norm = volume_grad.norm()
                surface_dist = ret.boundaries_surface_dist[i_bd_]
                i_bd = ret.boundaries_idx[i_bd_]
                if i_bd != -1 and boundary_grad_norm > 0.0:
                    normal = -volume_grad / boundary_grad_norm
                    bound = gs.qd_float(0.0)
                    is_rigid = False
                    is_box_contact = False
                    mass_ratio = gs.qd_float(0.0)
                    if qd.static(legacy_coupler_config.has_rigid_sph or legacy_coupler_config.has_fixed_rigid_sph):
                        # The sides closing a plane against the domain contribute to its kernel volume
                        # but are not contact surfaces. Use the actual plane even at a domain corner.
                        if 0 <= i_bd < links_state.pos.shape[0]:
                            I_l = [i_bd, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_bd
                            i_g = links_info.geom_start[I_l]
                            shear_ratio = gs.qd_float(0.0)
                            drop_ratio = gs.qd_float(0.0)
                            if qd.static(legacy_coupler_config.has_rigid_sph):
                                if not links_info.is_fixed[I_l]:
                                    if qd.static(legacy_coupler_config.has_free_sph_box):
                                        # Supported liquid distributes its load over wet faces.
                                        # A drop without pressure support strikes only the face it touches.
                                        is_box_contact = (
                                            ret.boundaries_idx[1] == -1
                                            and sph_boundaries.impact_link[i_p, i_b] == i_bd
                                            and sph_state.particles_reordered.dfsph_factor[i_p_, i_b] == 0.0
                                        )
                                        if is_box_contact:
                                            surface_dist, normal = func_sph_box_surface(
                                                i_g, i_b, pos, geoms_state, geoms_info, legacy_coupler_info
                                            )
                                    mass = sph_info.particles.mass[i_p]
                                    offset = pos - links_state.root_COM[i_bd, i_b] - links_state.inertial_pos[i_bd, i_b]
                                    invweight = links_info.invweight[I_l]
                                    translation = invweight[0]
                                    rotation = invweight[1] * offset.cross(normal).norm_sqr()
                                    if qd.static(legacy_coupler_config.use_local_segments):
                                        if geoms_info.type[i_g] == gs.GEOM_TYPE.MESH:
                                            translation, rotation = func_sph_point_response(
                                                i_bd,
                                                i_b,
                                                pos,
                                                normal,
                                                links_state,
                                                links_info,
                                                entities_info,
                                                legacy_coupler_config,
                                                refine_box=False,
                                            )
                                    inv_mass = translation + rotation
                                    n_contacts = sph_boundaries.links_n_contacts[i_bd, i_b]
                                    if (
                                        is_film
                                        and ret.boundaries_surface_dist.min() > 0.0
                                        and sph_state.particles_reordered.dfsph_factor[i_p_, i_b] != 0.0
                                    ):
                                        # Use the same inertia here as the reaction of the wet link
                                        n_contacts = sph_boundaries.links_n_film[i_bd, i_b]
                                        # Approximate the film by a uniform translational load and
                                        # independent point torques. Opposite points in a centered
                                        # film do not accelerate the link in the same angular direction.
                                        inv_mass = translation + rotation / n_contacts
                                        link_mass = links_info.inertial_mass[I_l]
                                        inv_mass = (
                                            inv_mass
                                            * link_mass
                                            / (link_mass + sph_boundaries.links_added_mass[i_bd, i_b])
                                        )
                                    mass_ratio = n_contacts * mass * inv_mass
                                    # Upper bound on inverse mass along any tangent
                                    inv_mass_max = invweight[0] + invweight[1] * offset.norm_sqr()
                                    shear_ratio = sph_boundaries.links_n_shear[i_bd, i_b] * mass * inv_mass_max
                                    if qd.static(legacy_coupler_config.has_drop_retention):
                                        drop_ratio = sph_boundaries.links_n_contacts[i_bd, i_b] * mass * inv_mass_max
                                elif links_info.geom_end[I_l] == i_g + 1:
                                    if geoms_info.type[i_g] == gs.GEOM_TYPE.PLANE:
                                        normal = qd_transform_by_quat(
                                            geoms_info.data[i_g][:3], geoms_state.quat[i_g, i_b]
                                        )
                                        surface_dist = (pos - geoms_state.pos[i_g, i_b]).dot(normal)
                            # The integral of the wall gradient magnitude over a flat half-space is
                            # one half. Spread the Navier shear stress over the first liquid layer.
                            spacing = sph_info.particle_size[None]
                            dv = qd.Vector.zero(gs.qd_float, 3)
                            dt = sph_info.substep_dt[None]
                            is_rigid = True
                            wall_vel = func_vel_at_point(i_bd, i_b, pos, links_state)
                            bound = normal.dot(wall_vel)
                            relative = wall_vel - vel_free
                            slip = relative - normal * relative.dot(normal)
                            transfers_shear = has_shear and surface_dist < spacing
                            if transfers_shear:
                                # The velocity sample represents a whole cell. Beyond the first cell
                                # centre the shear length grows with the distance to the wall.
                                inv_dist = sph_info.particles.inv_wall_distance[i_p]
                                extra = qd.max(0.0, surface_dist - 0.5 * spacing)
                                shear = (
                                    2.0
                                    * sph_info.particles.mu[i_p]
                                    * dt
                                    * boundary_grad_norm
                                    * sph_info.shear_scale[None]
                                )
                                shear = shear * inv_dist / (1.0 + extra * inv_dist)
                                # Integrate the relative velocity implicitly, sharing the response of the
                                # link among its wet samples. Pure rigid rotation has zero relative velocity.
                                dv = (shear / (1.0 + shear * (1.0 + shear_ratio))) * slip
                                # The link shares the viscous impulse with the layer of liquid carried
                                # along by its acceleration. Only the link's share leaves the liquid.
                                if qd.static(legacy_coupler_config.has_rigid_sph):
                                    if not links_info.is_fixed[I_l]:
                                        link_mass = links_info.inertial_mass[I_l]
                                        dv = (link_mass / (link_mass + sph_boundaries.links_added_mass[i_bd, i_b])) * dv
                            if qd.static(legacy_coupler_config.has_drop_retention):
                                if (
                                    ret.boundaries_idx[1] == -1
                                    and surface_dist < 0.5 * spacing
                                    and sph_state.particles_reordered.dfsph_factor[i_p_, i_b] == 0.0
                                    and relative.dot(normal) >= 0.0
                                ):
                                    # Furmidge force, with the unknown footprint included in the measured
                                    # retention coefficient. Bound the impulse by the relative speed and recoil.
                                    width = sph_info.drop_diameter[None]
                                    tension = sph_info.particles.surface_tension[i_p]
                                    force_limit = sph_boundaries.links_drop_retention[i_bd] * tension * width
                                    speed = slip.norm()
                                    if force_limit > 0.0 and speed > 0.0:
                                        dv_limit = dt * force_limit / sph_info.particles.mass[i_p]
                                        dv = qd.min(1.0 / (1.0 + drop_ratio), dv_limit / speed) * slip
                                        transfers_shear = True
                            if is_box_contact and surface_dist < 0.5 * spacing:
                                crossing_speed = qd.max(0.0, bound - normal.dot(vel_free))
                                if surface_dist < 0.0:
                                    pos_shift = pos_shift - surface_dist * normal
                            if crossing_speed > 0.0:
                                # The only active normal is orthogonal to the shear impulse.
                                # Its reaction acts at the same point as the approach velocity.
                                dv = dv + (crossing_speed / (1.0 + mass_ratio)) * normal
                                if surface_dist >= 0.5 * spacing:
                                    clearance = surface_dist - 0.5 * spacing
                                    pos_shift = pos_shift - clearance * normal
                            if crossing_speed > 0.0 or transfers_shear:
                                if qd.static(legacy_coupler_config.has_rigid_sph):
                                    if not links_info.is_fixed[I_l]:
                                        force = -(sph_info.particles.mass[i_p] / dt) * dv
                                        func_add_external_wrench(
                                            i_bd,
                                            i_b,
                                            pos,
                                            force,
                                            torque=qd.Vector.zero(gs.qd_float, 3),
                                            links_state=links_state,
                                            is_exact=legacy_coupler_config.is_external_wrench_exact,
                                        )
                                vel_free = vel_free + dv
                    if not is_box_contact and (is_film or surface_dist < 0.5 * sph_info.particle_size[None]):
                        for i in qd.static(range(3)):
                            normals[n_bounds, i] = normal[i]
                        if not is_rigid:
                            bound = -ret.boundaries_vel_flux[i_bd_] / boundary_grad_norm
                        bounds[n_bounds] = bound
                        mass_ratios[n_bounds] = mass_ratio
                        bounds_bd_idx[n_bounds] = i_bd_
                        n_bounds = n_bounds + 1
                        if surface_dist < 0.0:
                            pos_shift = pos_shift - surface_dist * normal
            # The compressed layer follows the linear equation of state of the bulk.
            # Its elastic energy per mass is half the squared sound speed times the
            # squared strain. Integrate with the effective masses of both faces.
            squeeze = qd.Vector.zero(gs.qd_float, 4)
            if n_bounds == 2:
                alignment = -normals[0, :].dot(normals[1, :])
                if alignment > 0.0 and mass_ratios.max() > 0.0:
                    i_first = bounds_bd_idx[0]
                    i_second = bounds_bd_idx[1]
                    h = ret.boundaries_surface_dist[i_first] + ret.boundaries_surface_dist[i_second]
                    grad = normals[0, :] + normals[1, :]
                    closing = bounds[0] + bounds[1] - grad.dot(vel_free)
                    film_boundaries_idx = qd.Vector([ret.boundaries_idx[i_first], ret.boundaries_idx[i_second]])
                    same_pair = (sph_state.boundary.film_boundaries_idx[i_p, i_b] == film_boundaries_idx).all()
                    response = grad.norm_sqr() + mass_ratios[0] + mass_ratios[1]
                    # Once the sheet breaks up, its drops drain around the edge. The
                    # pressure mode and its facing-surface quadrature require the same
                    # support. A matching pair of links alone cannot sustain a film.
                    if is_confined:
                        if same_pair:
                            film_width = sph_state.boundary.film_width[i_p, i_b]
                        if film_width == 0.0 and h > 0.0:
                            # Reconstruct the gap at the start of contact under constant normal speed
                            gap_before = h + sph_info.substep_dt[None] * qd.max(closing, 0.0)
                            film_width = qd.min(gap_before, limit)
                    impulse = gs.qd_float(0.0)
                    if film_width > 0.0:
                        # Until the two walls close on the layer only the displacement
                        # beyond its rest width compresses it.
                        film_width = qd.max(film_width, qd.min(h, limit))
                        # The estimated rest thickness exceeds a single drop diameter only
                        # where neighboring liquid supports a second layer. There, pressure
                        # acts over the column cross section from the start of compression.
                        if film_width > sph_info.drop_diameter[None]:
                            # Integrate acoustic strain and the relative velocity together.
                            # The rigid position is advanced with the final velocity, so
                            # remeasuring strain from the next gap would lose half of
                            # the displacement due to this impulse.
                            compression = gs.qd_float(0.0)
                            if same_pair and sph_state.boundary.film_width[i_p, i_b] > 0.0:
                                compression = sph_state.boundary.drop_compression_speed[i_p, i_b]
                            dt = sph_info.substep_dt[None]
                            if compression == 0.0 and h > film_width:
                                dt = 0.0
                                if closing > 0.0:
                                    dt = sph_info.substep_dt[None] - (h - film_width) / closing
                            if dt > 0.0 and (compression > 0.0 or closing > 0.0):
                                # With t = dt c / width, midpoint gives I = t (s + s') / 2
                                # and s' = s + t (closing - response I / 2).
                                acoustic_step = dt * qd.sqrt(alignment / sph_info.impulse_compliance[None]) / film_width
                                midpoint = (compression + 0.5 * acoustic_step * closing) / (
                                    1.0 + 0.25 * acoustic_step**2 * response
                                )
                                if 2.0 * midpoint >= compression:
                                    impulse = acoustic_step * midpoint
                                    drop_compression_speed = 2.0 * midpoint - compression
                                else:
                                    # Release occurs within the step. At zero strain the
                                    # stored energy has become relative kinetic energy.
                                    speed = qd.sqrt(closing**2 + response * compression**2)
                                    if closing < 0.0:
                                        impulse = compression**2 / (speed - closing)
                                    else:
                                        impulse = (closing + speed) / response
                        else:
                            # In a single layer the contact patch grows as the drop flattens
                            dt = sph_info.substep_dt[None]
                            # The bulk projection covers the travel outside the unloaded
                            # film. Integrate the squeeze only over the compressed part
                            # of the free trajectory, including a late touch or early release.
                            depth = film_width - h
                            if depth < 0.0:
                                if closing > 0.0:
                                    dt = dt + depth / closing
                                    h = film_width
                                    depth = 0.0
                            elif closing < 0.0:
                                dt = qd.min(dt, -depth / closing)
                            if dt > 0.0 and (depth > 0.0 or closing > 0.0):
                                # h_mid = h - dt/2 * (closing - response*impulse/2)
                                # impulse = dt * c^2 * alignment * (1/h_mid - 1/film_width)
                                compression_rate = 2.0 * depth / dt + closing
                                u = 2.0 * h / dt - closing
                                scale = film_width * sph_info.impulse_compliance[None] / (dt * alignment)
                                # Model the compressed patch as a sphere. Its
                                # section at the wall grows from zero to one whole
                                # particle area as the layer is flattened.
                                indentation = 0.5 * dt * compression_rate
                                diameter = film_width
                                section = gs.qd_float(1.0)
                                if indentation < diameter:
                                    section = indentation * (2.0 * diameter - indentation) / diameter**2
                                compression_rate = compression_rate * section
                                a = 0.5 * scale * response
                                b = scale * u + 0.5 * section * response
                                root = qd.sqrt(b * b + 4.0 * a * compression_rate)
                                # Evaluate the positive root without subtractive cancellation
                                if b >= 0.0:
                                    impulse = 2.0 * compression_rate / (root + b)
                                else:
                                    impulse = (root - b) / (2.0 * a)
                    else:
                        # An isolated drop drains sideways at an edge even while
                        # the geometric gap closes. Integrate its compression with
                        # the same normals and effective masses as its reaction.
                        if same_pair and sph_state.boundary.film_width[i_p, i_b] == 0.0:
                            drop_compression_speed = sph_state.boundary.drop_compression_speed[i_p, i_b]
                        weight = qd.sqrt(alignment)
                        drop_compression_speed = qd.max(0.0, drop_compression_speed + weight * closing) / (
                            1.0 + alignment * response
                        )
                        impulse = weight * drop_compression_speed
                    squeeze[0] = impulse
                    squeeze[1] = impulse
                    vel_free = vel_free + impulse * grad
                    bounds = bounds - mass_ratios * squeeze
                    for i_bound in qd.static(range(2)):
                        i_bd_ = bounds_bd_idx[i_bound]
                        clearance = ret.boundaries_surface_dist[i_bd_] - 0.5 * sph_info.particle_size[None]
                        bounds[i_bound] = bounds[i_bound] - qd.max(clearance, 0.0) / sph_info.substep_dt[None]
            violation_tol = legacy_coupler_info.VELOCITY_TOL[None] * (1.0 + vel_free.norm())
            vel, lambdas = func_project_on_bounds(
                vel_free, normals, bounds, mass_ratios, violation_tol, legacy_coupler_info, n_bounds
            )
            lambdas = lambdas + squeeze
            # The multiplier of each bound met as an equality is the velocity the particle takes along its normal
            boundaries_impulse_coef = qd.Vector.zero(gs.qd_float, N_BOUNDARIES)
            for i_bound in qd.static(range(N_BOUNDARIES)):
                if i_bound < n_bounds:
                    i_bd_ = bounds_bd_idx[i_bound]
                    volume_grad = qd.Vector(
                        [
                            ret.boundaries_volume_grad[i_bd_, 0],
                            ret.boundaries_volume_grad[i_bd_, 1],
                            ret.boundaries_volume_grad[i_bd_, 2],
                        ]
                    )
                    boundaries_impulse_coef[i_bd_] = (
                        sph_info.particles.mass[i_p] * lambdas[i_bound] / volume_grad.norm()
                    )
            sph_state.particles_reordered.vel[i_p_, i_b] = vel
            sph_state.particles_reordered.pos[i_p_, i_b] = pos + pos_shift
            sph_state.boundary.boundaries_impulse_coef[i_p, i_b] = boundaries_impulse_coef

        if i_lane == 0 and sph_state.particles_reordered.is_active[i_p_, i_b]:
            sph_state.boundary.film_width[i_p, i_b] = film_width
            sph_state.boundary.drop_compression_speed[i_p, i_b] = drop_compression_speed
            sph_state.boundary.film_boundaries_idx[i_p, i_b] = film_boundaries_idx
            if qd.static(legacy_coupler_config.has_rigid_sph):
                # The liquid pressure solve and a film compressed between two surfaces
                # both carry load.
                if sph_state.particles_reordered.dfsph_factor[i_p_, i_b] != 0.0 or film_width > 0.0:
                    for i_bd_ in qd.static(range(N_BOUNDARIES)):
                        i_l = ret.boundaries_idx[i_bd_]
                        if 0 <= i_l < sph_boundaries.links_has_pressure.shape[0]:
                            qd.atomic_or(sph_boundaries.links_has_pressure[i_l, i_b], 1)


@qd.func
def func_apply_sph_impact(
    i_p_: int,
    i_p: int,
    i_l: int,
    i_b: int,
    pos: qd.types.vector(3),
    approach_vel: qd.types.vector(3),
    sph_state: SPHState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    links_info: LinksInfo,
    entities_info: EntitiesInfo,
    legacy_coupler_config: qd.template(),
    refine_box: qd.template(),
):
    normal = approach_vel.normalized()
    translation, rotation = func_sph_point_response(
        i_l, i_b, pos, normal, links_state, links_info, entities_info, legacy_coupler_config, refine_box
    )
    inv_mass = translation + rotation
    # Bound simultaneous impulses by sharing the link inertia among the incoming samples
    mass = sph_info.particles.mass[i_p]
    response = 1.0 + sph_boundaries.links_n_impacts[i_l, i_b] * mass * inv_mass
    dv = approach_vel / response
    sph_state.particles_reordered.vel[i_p_, i_b] = sph_state.particles_reordered.vel[i_p_, i_b] + dv
    force = -(mass / sph_info.substep_dt[None]) * dv
    func_add_external_wrench(
        i_l,
        i_b,
        pos,
        force,
        torque=qd.Vector.zero(gs.qd_float, 3),
        links_state=links_state,
        is_exact=legacy_coupler_config.is_external_wrench_exact,
    )
    return response


@qd.kernel(fastcache=True)
def kernel_refine_sph_impacts(
    sph_state: SPHState,
    geoms_state: GeomsState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    geoms_info: GeomsInfo,
    links_info: LinksInfo,
    entities_info: EntitiesInfo,
    rigid_info: RigidInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
):
    # The first contact solve shares the rigid inertia among all potential contacts.
    # Opposite impulses can cancel. Use their net wrench to predict the point velocity
    # and share the next impulse among particles still predicted to cross the face.
    # The free-body response applies only to an isolated rigid box at a single boundary.
    for i_l, i_b in qd.ndrange(*sph_boundaries.links_n_impacts.shape):
        sph_boundaries.links_n_impacts[i_l, i_b] = 0

    n_particles, n_envs = sph_state.particles_reordered.pos.shape
    for i_p_, i_b in qd.ndrange(n_particles, n_envs):
        approach_vel = qd.Vector.zero(gs.qd_float, 3)
        if sph_state.particles_reordered.is_active[i_p_, i_b]:
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            i_l = sph_boundaries.impact_link[i_p, i_b]
            if i_l >= 0:
                I_l = [i_l, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_l
                i_g = links_info.geom_start[I_l]
                i_e = links_info.entity_idx[I_l]
                dt = sph_info.substep_dt[None]
                pos = sph_state.particles_reordered.pos[i_p_, i_b]
                dist, normal = func_sph_box_surface(i_g, i_b, pos, geoms_state, geoms_info, legacy_coupler_info)
                arm = pos - links_state.root_COM[i_l, i_b]
                accel = rigid_info.gravity[i_b] * (1.0 - entities_info.gravity_compensation[i_e])
                accel = accel - links_state.cfrc_external_vel[i_l, i_b] / links_state.cinr_mass[i_l, i_b]
                alpha = -(links_state.cinr_inertial[i_l, i_b].inverse() @ links_state.cfrc_external_ang[i_l, i_b])
                # Carry the supporting plane through the predicted rotation. A
                # tangential displacement can cross a turning face even when
                # the instantaneous normal velocity vanishes.
                # For a free body, implicit integration rotates the face at
                # the midpoint angular velocity. Translation of a centered
                # box still takes the full velocity increment.
                angular_dt = 0.5 * dt if qd.static(legacy_coupler_config.use_midpoint_rotation) else dt
                ang = links_state.cd_ang[i_l, i_b] + angular_dt * alpha
                normal_next = qd_transform_by_quat_fast(normal, qd_rotvec_to_quat(dt * ang))
                com_vel = links_state.cd_vel[i_l, i_b] + dt * accel
                vel = sph_state.particles_reordered.vel[i_p_, i_b]
                speed = (normal - normal_next).dot(arm) / dt + normal_next.dot(com_vel - vel)
                crossing = speed > 0.0 and dt * speed > dist
                if crossing and sph_state.boundary.boundaries_idx[i_p, i_b][1] != -1:
                    # The fixed-wall sweep tests particle centers. Include the
                    # shift since the distance query and bound both endpoints
                    # of the range of impulses allowed by the shared inertia.
                    clearance = sph_boundaries.fixed_clearance[i_p, i_b]
                    step = pos - sph_state.particles.pos[i_p, i_b] + dt * vel
                    travel_sq = qd.max(step.norm_sqr(), (step + dt * speed * normal_next).norm_sqr())
                    crossing = clearance > 0.0 and travel_sq < clearance**2
                if crossing:
                    approach_vel = speed * normal_next
                    qd.atomic_add(sph_boundaries.links_n_impacts[i_l, i_b], 1)
        sph_boundaries.approach_vel[i_p_, i_b] = approach_vel

    for i_p_, i_b in qd.ndrange(n_particles, n_envs):
        approach_vel = sph_boundaries.approach_vel[i_p_, i_b]
        if approach_vel.norm_sqr() > 0.0:
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            i_l = sph_boundaries.impact_link[i_p, i_b]
            pos = sph_state.particles_reordered.pos[i_p_, i_b]
            func_apply_sph_impact(
                i_p_,
                i_p,
                i_l,
                i_b,
                pos,
                approach_vel,
                sph_state,
                links_state,
                sph_boundaries,
                sph_info,
                links_info,
                entities_info,
                legacy_coupler_config,
                refine_box=True,
            )


@qd.kernel(fastcache=True)
def kernel_sweep_sph_walls(
    sph_state: SPHState,
    geoms_state: GeomsState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    geoms_info: GeomsInfo,
    links_info: LinksInfo,
    entities_info: EntitiesInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
):
    """Resolve a swept particle against individual faces where the pressure normal averages a corner."""
    if qd.static(legacy_coupler_config.use_local_segments):
        for i_l, i_b in qd.ndrange(*sph_boundaries.links_n_impacts.shape):
            sph_boundaries.links_n_impacts[i_l, i_b] = 0
            rotvec = sph_info.substep_dt[None] * links_state.cd_ang[i_l, i_b]
            sph_boundaries.links_sweep_rotation[i_l, i_b] = qd_rotvec_to_R(rotvec)

    n_particles, n_envs = sph_state.particles_reordered.pos.shape
    # Give a particle a subgroup so even a long list of triangles at a mesh seam
    # can be tested concurrently. All lanes follow the same projected path.
    N_LANES = qd.static(32 if legacy_coupler_config.enable_cooperative_particles else 1)
    if qd.static(N_LANES > 1 and legacy_coupler_config.backend == gs.cuda):
        qd.loop_config(name="sph_wall_sweep", block_dim=N_LANES)
    for i_pb, i_lane in qd.ndrange(n_particles * n_envs, N_LANES):
        i_p_, i_b = i_pb // n_envs, i_pb % n_envs
        swept_link = -1
        approach_vel = qd.Vector.zero(gs.qd_float, 3)
        swept_shift = qd.Vector.zero(gs.qd_float, 3)
        swept_fraction = gs.qd_float(1.0)
        if sph_state.particles_reordered.is_active[i_p_, i_b]:
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            vel = sph_state.particles_reordered.vel[i_p_, i_b]
            dt = sph_info.substep_dt[None]
            pos = sph_state.particles.pos[i_p, i_b]
            shift = sph_state.particles_reordered.pos[i_p_, i_b] - pos
            # Include the displacement from a moving surface in the path tested
            reach = qd.min(sph_state.boundary.surface_dist[i_p, i_b], sph_info.wall_radius[None])
            for i_src in range(1, 1 + sph_boundaries.n_near_fixed_geoms[i_b]):
                i_fg = sph_boundaries.near_fixed_geoms_idx[i_src - 1, i_b]
                i_l = sph_boundaries.fixed_geoms_boundary_idx[i_fg]
                I_l = [i_l, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_l
                i_g = sph_boundaries.fixed_geoms_idx[i_fg]
                fixed = links_info.is_fixed[I_l]
                sweep = fixed
                relative = vel
                margin = gs.qd_float(0.0)
                if qd.static(legacy_coupler_config.use_local_segments):
                    # A particle can enter from outside the pressure support in
                    # one step. The box refinement only sees links registered
                    # at the start. Mesh edges need a sweep even inside support
                    # because the pressure gradient averages adjacent faces.
                    if not fixed:
                        mesh = geoms_info.type[i_g] == gs.GEOM_TYPE.MESH
                        neighbors = sph_state.boundary.boundaries_idx[i_p, i_b]
                        sweep = mesh or not (neighbors == i_l).any()
                        if sweep:
                            # Carry the material point initially at the particle to
                            # the end of the step. The difference to the particle
                            # endpoint belongs in the *final* frame of the face.
                            arm = pos - links_state.root_COM[i_l, i_b]
                            rotated = sph_boundaries.links_sweep_rotation[i_l, i_b] @ arm
                            relative = vel - links_state.cd_vel[i_l, i_b] + (arm - rotated) / dt
                            if mesh:
                                margin = qd.min(0.5 * sph_info.particle_size[None], (shift + dt * relative).norm())
                if sweep and reach < margin + (shift + dt * relative).norm():
                    quat = geoms_state.quat[i_g, i_b]
                    local = qd_inv_transform_by_trans_quat(pos, geoms_state.pos[i_g, i_b], quat)
                    rot = qd_quat_to_R(quat, legacy_coupler_info.EPS[None])
                    if qd.static(legacy_coupler_config.use_local_segments):
                        if not fixed:
                            rot = sph_boundaries.links_sweep_rotation[i_l, i_b] @ rot
                    local_vel = rot.transpose() @ relative
                    step = rot.transpose() @ (shift + dt * relative)
                    ds = qd.Vector.zero(gs.qd_float, 3)
                    dv = qd.Vector.zero(gs.qd_float, 3)
                    # Project the earliest crossing first. Sliding along its face can
                    # expose a second face in a corner, independent of triangle order.
                    hit = gs.qd_float(1.0)
                    crossing = True
                    for i_axis in range(3):
                        if crossing:
                            first = gs.qd_float(1.0)
                            normal = qd.Vector.zero(gs.qd_float, 3)
                            # Each face is registered out to one kernel radius.
                            # A short path needs only its starting cell. Space the
                            # queries of a longer path by at most that radius and
                            # bound their number by the size of the mesh grid.
                            lower = sph_boundaries.fixed_geoms_grid_lower[i_fg]
                            res = sph_boundaries.fixed_geoms_grid_res[i_fg]
                            cell_size = sph_boundaries.fixed_cell_size[None]
                            length = step.norm()
                            radius = sph_info.support_radius[None]
                            start_fraction = gs.qd_float(0.0)
                            stride = gs.qd_float(0.0)
                            n_probes = 1
                            if length >= radius:
                                extent = cell_size * res
                                direction = step / length
                                entry = ray_aabb_intersection(
                                    local,
                                    direction,
                                    lower,
                                    aabb_max=lower + extent,
                                    eps=legacy_coupler_info.EPS[None],
                                )
                                n_probes = 0
                                if 0.0 <= entry < length:
                                    span = qd.min(length - entry, extent.norm())
                                    n_probes = qd.ceil(span / radius, gs.qd_int)
                                    start_fraction = entry / length
                                    stride = span / (length * n_probes)
                            # Even a sub-epsilon step can start on the face. Only a
                            # zero displacement has no direction to project along.
                            axes, shear, valid = ray_projection(step, eps=0.0)
                            for i_probe in range(n_probes):
                                fraction = start_fraction + (i_probe + 0.5) * stride
                                probe = local + fraction * step
                                cell = qd.floor((probe - lower) / cell_size, gs.qd_int)
                                if (cell >= 0).all() and (cell < res).all():
                                    start, count = func_boundary_source_cell(
                                        i_src, i_b, cell, sph_boundaries, legacy_coupler_config
                                    )
                                    i_first = count
                                    for i_chunk_ in range((count + N_LANES - 1) // N_LANES):
                                        i_t_ = i_chunk_ * N_LANES + i_lane
                                        if i_t_ < count:
                                            i_t = sph_boundaries.fixed_cells_tri_reg[start + i_t_]
                                            tri = qd.Matrix.zero(gs.qd_float, 3, 3)
                                            if qd.static(legacy_coupler_config.use_local_segments):
                                                n_panels = sph_boundaries.rigid_segments_corners.shape[0]
                                                if i_t < n_panels:
                                                    tri = sph_boundaries.rigid_segments_corners[i_t]
                                                else:
                                                    tri = sph_boundaries.fixed_tris_corners[i_t - n_panels]
                                            else:
                                                tri = sph_boundaries.fixed_tris_corners[i_t]
                                            a, b, c = tri[0, :], tri[1, :], tri[2, :]
                                            cross = (b - a).cross(c - a)
                                            if cross.norm_sqr() > 0.0:
                                                face_normal = cross.normalized()
                                                d = face_normal.dot(local - a)
                                                advance = -step.dot(face_normal)
                                                gap = qd.max(d - margin, 0.0)
                                                if valid and d >= 0.0 and gap < advance:
                                                    # If the center stops short, test the endpoint projected
                                                    # onto the face. Keep the original ray for a crossing.
                                                    origin = local - qd.max(d - advance, 0.0) * face_normal
                                                    # Both faces must test a shared edge in the same frame
                                                    inside, _, _ = ray_triangle_edges(
                                                        axes, origin, shear, a, b, c, legacy_coupler_info.EPS[None]
                                                    )
                                                    candidate = gap / advance
                                                    if inside and candidate < first:
                                                        i_first = i_t_
                                                        first = candidate
                                                        normal = face_normal
                                    if qd.static(N_LANES > 1):
                                        # Equal fractions on a shared edge take the first triangle in
                                        # registration order, including across chunks. An earlier probe
                                        # wins a tie because each lane improves on its result strictly.
                                        earliest = qd_block_min(first)
                                        winner = qd_block_min(qd.select(first == earliest, i_first, count))
                                        first = earliest
                                        if winner < count:
                                            for i in qd.static(range(3)):
                                                normal[i] = qd_block_shuffle(normal[i], winner % N_LANES)
                            crossing = first < 1.0
                            if crossing:
                                advance = -step.dot(normal)
                                if i_axis == 0:
                                    hit = first
                                # A crossing misses the contact layer in the discrete
                                # solve. Stop at its entrance, or at the starting gap
                                # when the sample was already in contact.
                                travel = qd.max(first * advance - (0.5 * sph_info.particle_size[None] - margin), 0.0)
                                correction = (advance - travel) * normal
                                step = step + correction
                                # Only the incoming normal speed is lost on impact.
                                # Keep the normal travel before impact and the full tangent.
                                impulse = qd.max(0.0, -(local_vel + dv).dot(normal)) * normal
                                dv = dv + impulse
                                ds = ds + correction - dt * impulse
                    if fixed:
                        vel = vel + rot @ dv
                        shift = shift + rot @ ds
                    elif hit < swept_fraction:
                        swept_fraction = hit
                        swept_link = i_l
                        approach_vel = rot @ dv
                        swept_shift = rot @ ds
            if i_lane == 0:
                if qd.static(legacy_coupler_config.use_local_segments):
                    if approach_vel.norm_sqr() > 0.0:
                        sph_boundaries.swept_shift[i_p_, i_b] = swept_shift
                    else:
                        shift = shift + swept_shift
                sph_state.particles_reordered.pos[i_p_, i_b] = pos + shift
                sph_state.particles_reordered.vel[i_p_, i_b] = vel
        if qd.static(legacy_coupler_config.use_local_segments):
            if i_lane == 0:
                sph_boundaries.swept_link[i_p_, i_b] = swept_link
                sph_boundaries.approach_vel[i_p_, i_b] = approach_vel
                if approach_vel.norm_sqr() > 0.0:
                    qd.atomic_add(sph_boundaries.links_n_impacts[swept_link, i_b], 1)

    if qd.static(legacy_coupler_config.use_local_segments):
        for i_p_, i_b in qd.ndrange(n_particles, n_envs):
            approach_vel = sph_boundaries.approach_vel[i_p_, i_b]
            if approach_vel.norm_sqr() > 0.0:
                i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
                i_l = sph_boundaries.swept_link[i_p_, i_b]
                pos = sph_state.particles.pos[i_p, i_b]
                response = func_apply_sph_impact(
                    i_p_,
                    i_p,
                    i_l,
                    i_b,
                    pos,
                    approach_vel,
                    sph_state,
                    links_state,
                    sph_boundaries,
                    sph_info,
                    links_info,
                    entities_info,
                    legacy_coupler_config,
                    refine_box=False,
                )
                # Only rewind the particle's part of the closing speed before impact.
                # Otherwise a light link can recoil farther than the particle traveled.
                shift = sph_boundaries.swept_shift[i_p_, i_b] / response
                sph_state.particles_reordered.pos[i_p_, i_b] = sph_state.particles_reordered.pos[i_p_, i_b] + shift


@qd.kernel(fastcache=True)
def kernel_sph_boundaries_impulse(
    sph_state: SPHState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    links_info: LinksInfo,
    legacy_coupler_config: qd.template(),
):
    """
    Transfer the impulse of the SPH liquid to its moving boundaries over the substep.

    The impulse is the opposite of the one the segment gives the particles around it, so that the momentum of the
    liquid and of the boundaries is conserved. When all the particles near a link see just that boundary, sum the
    reaction per particle. The gradient and gravity moment already used by the pressure solve give the impulse,
    and their moments about the particle place it at the segment centroids. Otherwise each segment recovers its
    own share. The added mass still acts at each wet segment. FEM needs the segment impulses for its vertices.
    """
    support_radius, w_norm = sph_info.wall_radius[None], sph_info.wall_w_norm[None]
    n_fem_segments = 0
    if qd.static(legacy_coupler_config.has_fem_sph):
        n_fem_segments = sph_boundaries.fem_segments_tri_idx.shape[0]

    N_BOUNDARIES = qd.static(4)
    # Each segment takes the opposite of the impulse it gives the particles around it. On GPU, the lanes of a subgroup
    # take a segment together, striding the particles of the cells around it as one run, as a cell holds too few
    # particles for them.
    N_SEGMENT_LANES = qd.static(32 if legacy_coupler_config.enable_cooperative_segments else 1)
    n_segments, n_envs = sph_boundaries.segments_impulse.shape
    # The segments run fastest, in the order of their hash grid, as their arrays keep them (see SPHSegments)
    for i_b, i_sg_, i_lane in qd.ndrange(n_envs, n_segments, N_SEGMENT_LANES):
        angular_impulse = qd.Vector.zero(gs.qd_float, 3)
        impulse = qd.Vector.zero(gs.qd_float, 3)
        n_particles_wet = 0
        i_sg = -1
        is_wet = False
        if i_sg_ < sph_boundaries.hash_grid.n_particles[i_b]:
            i_sg = sph_boundaries.hash_grid.particles_idx[i_sg_, i_b]
            is_wet = qd.cast(sph_boundaries.segments_is_wet[i_sg, i_b], qd.u1)
        # Sum over the liquid again only where the total impulse cannot be assigned
        # to one rigid link. FEM still needs the individual segment impulses.
        needs_segment = is_wet
        if qd.static(legacy_coupler_config.has_rigid_sph):
            if is_wet and i_sg >= n_fem_segments:
                i_l = sph_boundaries.segments_boundary_idx[i_sg]
                needs_segment = sph_boundaries.links_share_support[i_l, i_b] != 0
        if needs_segment:
            corners = qd.Matrix.zero(gs.qd_float, 3, 3)
            normal = qd.Vector.zero(gs.qd_float, 3)
            for i in qd.static(range(3)):
                for i_corner in qd.static(range(3)):
                    corners[i_corner, i] = sph_boundaries.segments.corners[i_sg_, i_corner, i, i_b]
                normal[i] = sph_boundaries.segments.normal[i_sg_, i, i_b]
            centroid = (
                qd.Vector([corners[0, 0], corners[0, 1], corners[0, 2]])
                + qd.Vector([corners[1, 0], corners[1, 1], corners[1, 2]])
                + qd.Vector([corners[2, 0], corners[2, 1], corners[2, 2]])
            ) / 3.0
            area = sph_boundaries.segments.area[i_sg_, i_b]
            gravity = sph_info.gravity[i_b]
            # The particles within the support radius of the segment lie within it plus the extent of the segment from its
            # centroid
            extent = sph_boundaries.segments.extent[i_sg_, i_b]
            i_bd = sph_boundaries.segments_boundary_idx[i_sg]
            reach = support_radius + extent
            cell_lo = func_hash_pos_to_cell(centroid - reach, sph_state.hash_grid)
            cell_hi = func_hash_pos_to_cell(centroid + reach, sph_state.hash_grid) + 1
            cell_start = func_hash_wrap_cell(cell_lo, sph_state.hash_grid)
            n_cells = qd.min(cell_hi - cell_lo, sph_state.hash_grid.grid_res[None])
            n_cells_box = n_cells[0] * n_cells[1] * n_cells[2]
            # Each lane loads the slot of one cell, 32 cells at a time, and the lanes number the particles of these
            # cells as one run with a prefix sum over the subgroup. They take the run in turn, each particle finding its
            # cell by bisection over the prefix sum, so that the lookups of the cells run in parallel.
            for i_chunk_ in range((n_cells_box + N_SEGMENT_LANES - 1) // N_SEGMENT_LANES):
                i_cell_ = i_chunk_ * N_SEGMENT_LANES + i_lane
                j_p_start = 0
                n_particles_cell = 0
                if i_cell_ < n_cells_box:
                    n_cells_yz = n_cells[1] * n_cells[2]
                    offset = qd.Vector(
                        [i_cell_ // n_cells_yz, i_cell_ // n_cells[2] % n_cells[1], i_cell_ % n_cells[2]], dt=gs.qd_int
                    )
                    i_slot = func_hash_cell_to_slot(cell_start + offset, sph_state.hash_grid)
                    j_p_start = sph_state.hash_grid.slots_particle_start[i_slot, i_b]
                    n_particles_cell = sph_state.hash_grid.slots_n_particles[i_slot, i_b]
                n_particles_incl = n_particles_cell
                n_particles_chunk = n_particles_cell
                if qd.static(N_SEGMENT_LANES > 1):
                    n_particles_incl, n_particles_chunk = qd_block_scan(n_particles_cell)
                for j_chunk_ in range((n_particles_chunk + N_SEGMENT_LANES - 1) // N_SEGMENT_LANES):
                    j_p_ = j_chunk_ * N_SEGMENT_LANES + i_lane
                    i_p_ = j_p_start + j_p_
                    if qd.static(N_SEGMENT_LANES > 1):
                        j_lane = 0
                        for i_step in qd.static(range(5)):
                            if qd_block_shuffle(n_particles_incl, j_lane + (16 >> i_step) - 1) <= j_p_:
                                j_lane = j_lane + (16 >> i_step)
                        n_particles_incl_lane = qd_block_shuffle(n_particles_incl, j_lane)
                        n_particles_lane = qd_block_shuffle(n_particles_cell, j_lane)
                        i_p_ = qd_block_shuffle(j_p_start, j_lane) + j_p_ - (n_particles_incl_lane - n_particles_lane)
                    if j_p_ < n_particles_chunk:
                        # The pressure and contact impulses both use the geometry before penetration recovery.
                        # Only the sorted positions have been projected onto the boundaries above.
                        i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
                        segment_volume_grad = qd.Vector.zero(gs.qd_float, 3)
                        segment_moment_gravity = qd.Vector.zero(gs.qd_float, 3)
                        if qd.static(legacy_coupler_config.use_local_segments):
                            segment_volume, segment_volume_grad, segment_moment_gravity, dist = func_integrate_panel(
                                sph_state.particles.pos[i_p, i_b],
                                gravity,
                                corners,
                                sph_boundaries,
                                support_radius,
                                w_norm,
                            )
                        else:
                            segment_volume, segment_volume_grad, segment_moment_gravity = func_segment_volume(
                                sph_state.particles.pos[i_p, i_b],
                                gravity,
                                corners,
                                normal,
                                area,
                                extent,
                                sph_boundaries.quad_points_bary,
                                sph_boundaries.quad_points_weight,
                                support_radius,
                                w_norm,
                            )
                        if segment_volume_grad.norm_sqr() > 0.0:
                            n_particles_wet = n_particles_wet + 1
                            # The impulse of the bound of the boundary of the segment, or of the merged boundaries
                            boundaries_idx = sph_state.boundary.boundaries_idx[i_p, i_b]
                            boundaries_impulse_coef = sph_state.boundary.boundaries_impulse_coef[i_p, i_b]
                            impulse_coef = sph_state.boundary.impulse_coef[i_p, i_b]
                            i_bd_ = qd.select(boundaries_idx[3] == -2, 3, -1)
                            for j_bd_ in qd.static(range(4)):
                                if boundaries_idx[j_bd_] == i_bd:
                                    i_bd_ = j_bd_
                            facing = True
                            if qd.static(legacy_coupler_config.has_rigid_sph):
                                if (
                                    i_sg >= n_fem_segments
                                    and sph_boundaries.film_candidate[i_p, i_b] != 0
                                    and sph_state.boundary.surface_dist[i_p, i_b] > 0.0
                                    and sph_state.particles_reordered.dfsph_factor[i_p_, i_b] != 0.0
                                ):
                                    arm = centroid - sph_state.particles.pos[i_p, i_b]
                                    facing = arm.dot(segment_volume_grad) >= 0.0
                            if i_bd_ >= 0 and facing:
                                impulse_coef = impulse_coef + boundaries_impulse_coef[i_bd_]
                            contribution = (
                                impulse_coef * segment_volume_grad
                                + sph_state.boundary.impulse_gravity_coef[i_p, i_b] * segment_moment_gravity
                            )
                            impulse = impulse + contribution
                            if qd.static(legacy_coupler_config.has_rigid_sph):
                                # A pressure pair must transfer angular momentum about the
                                # same point on both bodies, even when summed by segment.
                                offset = sph_state.particles.pos[i_p, i_b] - centroid
                                angular_impulse = angular_impulse + offset.cross(contribution)
        if qd.static(N_SEGMENT_LANES > 1):
            # The lanes sum scalars alone
            n_particles_wet = qd_block_sum(n_particles_wet)
            for i in qd.static(range(3)):
                impulse[i] = qd_block_sum(impulse[i])
                if qd.static(legacy_coupler_config.has_rigid_sph):
                    angular_impulse[i] = qd_block_sum(angular_impulse[i])
        if i_lane == 0 and is_wet:
            sph_boundaries.segments_impulse[i_sg, i_b] = impulse
            if qd.static(legacy_coupler_config.has_rigid_sph):
                sph_boundaries.segments_angular_impulse[i_sg, i_b] = angular_impulse
            if needs_segment:
                sph_boundaries.segments_is_wet[i_sg, i_b] = n_particles_wet > 0

    # The links of the rigid geoms take the net impulse of their wet segments
    if qd.static(legacy_coupler_config.has_rigid_sph):
        particle_size = sph_info.particle_size[None]
        n_particles = sph_state.particles.pos.shape[0]
        n_chunks = (n_segments + n_particles + N_SEGMENT_LANES - 1) // N_SEGMENT_LANES
        for i_chunk_b, i_lane in qd.ndrange(n_envs * n_chunks, N_SEGMENT_LANES):
            i_b, i_chunk_ = i_chunk_b // n_chunks, i_chunk_b % n_chunks
            i_sg_ = i_chunk_ * N_SEGMENT_LANES + i_lane
            i_l = -1
            force = qd.Vector.zero(gs.qd_float, 3)
            moment = qd.Vector.zero(gs.qd_float, 3)
            pos = qd.Vector.zero(gs.qd_float, 3)
            segment_mass = gs.qd_float(0.0)
            if i_sg_ < sph_boundaries.hash_grid.n_particles[i_b]:
                i_sg = sph_boundaries.hash_grid.particles_idx[i_sg_, i_b]
                if i_sg >= n_fem_segments and sph_boundaries.segments_is_wet[i_sg, i_b]:
                    i_l = sph_boundaries.segments_boundary_idx[i_sg]
                    force = sph_boundaries.segments_impulse[i_sg, i_b]
                    moment = sph_boundaries.segments_angular_impulse[i_sg, i_b]
                    pos = sph_boundaries.segments.centroid[i_sg, i_b]
                    segment_mass = sph_boundaries.rho0[None] * sph_boundaries.segments.area[i_sg_, i_b] * particle_size
            elif n_segments <= i_sg_ < n_segments + n_particles:
                i_p = i_sg_ - n_segments
                i_link = sph_state.boundary.boundaries_idx[i_p, i_b][0]
                if 0 <= i_link < sph_boundaries.links_share_support.shape[0]:
                    if sph_boundaries.links_share_support[i_link, i_b] == 0:
                        i_l = i_link
                        pos = sph_state.particles.pos[i_p, i_b]
                        coef = (
                            sph_state.boundary.impulse_coef[i_p, i_b]
                            + sph_state.boundary.boundaries_impulse_coef[i_p, i_b][0]
                        )
                        gravity_coef = sph_state.boundary.impulse_gravity_coef[i_p, i_b]
                        force = (
                            coef * sph_state.boundary.volume_grad[i_p, i_b]
                            + gravity_coef * sph_state.boundary.moment_gravity[i_p, i_b]
                        )
            if i_l >= 0:
                I_l = [i_l, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_l
                if links_info.is_fixed[I_l]:
                    i_l = -1
                    force = qd.Vector.zero(gs.qd_float, 3)
                    moment = qd.Vector.zero(gs.qd_float, 3)
                else:
                    force = force / sph_info.substep_dt[None]
                    moment = moment / sph_info.substep_dt[None]
                    if sph_boundaries.links_has_pressure[i_l, i_b] != 0:
                        mass = links_info.inertial_mass[I_l]
                        ratio = mass / (mass + sph_boundaries.links_added_mass[i_l, i_b])
                        force = (force - segment_mass * sph_info.gravity[i_b]) * ratio
                        moment = moment * ratio
                    moment = moment + (pos - links_state.root_COM[i_l, i_b]).cross(force)
            is_tail = i_l >= 0
            if qd.static(N_SEGMENT_LANES > 1):
                i_l_prev, i_l_next = qd_slot_neighbors(i_lane, i_l)
                for i in qd.static(range(3)):
                    force[i], is_tail = qd_segmented_sum(i_lane, i_l, i_l_prev, i_l_next, force[i])
                    moment[i], is_tail = qd_segmented_sum(i_lane, i_l, i_l_prev, i_l_next, moment[i])
            if is_tail:
                # The moment summed over the segments of the link is a couple about its center of mass
                func_add_external_wrench(
                    i_l,
                    i_b,
                    links_state.root_COM[i_l, i_b],
                    force,
                    moment,
                    links_state,
                    is_exact=legacy_coupler_config.is_external_wrench_exact,
                )
