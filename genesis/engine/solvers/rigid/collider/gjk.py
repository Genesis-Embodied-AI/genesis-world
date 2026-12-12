import math

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from .constants import EPA_POLY_INIT_RETURN_CODE, GJK_RETURN_CODE, GJK_STAGE, RETURN_CODE
from .data import ColliderState, GJKConfig, GJKInfo, GJKScratch, GJKState
from .epa import (
    func_epa,
    func_epa_init_polytope_2d,
    func_epa_init_polytope_3d,
    func_epa_init_polytope_4d,
    func_safe_epa,
    func_safe_epa_init,
)
from .gjk_support import func_support, func_support_driver
from .gjk_utils import func_project_origin_to_plane
from .multi_contact import func_multi_contact, func_safe_normalize
from .support_field import SupportFieldInfo
from .utils import func_det3, func_is_discrete_geoms


class GJK:
    def __init__(self, rigid_solver):
        self._solver = rigid_solver

        # Resolved by the collider (see '_init_config')
        enable_contact_patch = rigid_solver._options.enable_contact_patch
        gjk_max_iterations = 50
        epa_max_iterations = 50
        # 6 * epa_max_iterations is the maximum number of faces in the polytope.
        max_polytope_verts = 5 + epa_max_iterations
        max_polytope_faces = 6 * epa_max_iterations
        # Face vertex and neighbor indices are bit-packed into 8-bit and 10-bit fields in EPAPolytopeFace.
        assert max_polytope_verts <= 0xFF and max_polytope_faces <= 0x3FF

        if rigid_solver.rigid_config.requires_grad:
            # For differentiable contact detection, we find multiple contact points for each pair.
            max_contacts_per_pair = 20
            max_contact_polygon_verts = 1
        elif enable_contact_patch:
            # The maximum number of contacts per pair is related to the maximum number of contact manifold vertices.
            # MuJoCo sets [max_contacts_per_pair] to 50 and [max_contact_polygon_verts] to 150, when it uses
            # multi-contact detection algorithm, assuming that the faces could have more than 4 vertices. However, we
            # set them to smaller values, because we do not expect the faces to have more than 4 vertices in most cases,
            # and we want to keep the memory usage low.
            max_contacts_per_pair = 8
            max_contact_polygon_verts = 30
        else:
            max_contacts_per_pair = 1
            max_contact_polygon_verts = 1

        self.gjk_config = GJKConfig(enable_contact_patch=enable_contact_patch)

        float_min, float_max = 1e-15, 1e15
        self.gjk_info = GJKInfo(
            values=dict(
                max_contacts_per_pair=max_contacts_per_pair,
                max_contact_polygon_verts=max_contact_polygon_verts,
                max_iters_gjk=gjk_max_iterations,
                max_iters_epa=epa_max_iterations,
                # When using larger minimum values (e.g. gs.EPS), unstability could occur for some examples (e.g. box
                # pyramid). Also, since different backends could have different precisions (e.g. computing vector norm),
                # we use a very small value, so that there is no discrepancy between backends.
                FLOAT_MIN=float_min,
                FLOAT_MIN_SQ=float_min**2,
                FLOAT_MAX=float_max,
                FLOAT_MAX_SQ=float_max**2,
                TOLERANCE=1e-6,
                COLLISION_EPS=1e-6,
                # This value has been experimentally determined based on the examples that we currently have (e.g.
                # pyramid, tower, ...), but it could be further tuned based on the future examples.
                SIMPLEX_MAX_DEGENERACY_SQ=1e-5**2,
                max_polytope_faces=max_polytope_faces,
                # This value has been experimentally determined based on the examples that we currently have (e.g.
                # pyramid, tower, ...). We observed the error usually reaches around 5e-4, so we set the threshold to
                # 1e-4 to be safe. However, this value could be further tuned based on the future examples.
                POLYTOPE_MAX_REL_REPROJECTION_ERROR=1e-4,
                POLYTOPE_MAX_ABS_REPROJECTION_ERROR=1e-4,
                # The values are matching MuJoCo for compatibility. Increasing this value could be useful for detecting
                # contact manifolds even when the normals are not perfectly aligned, but we observed that it leads to
                # more false positives and thus not a perfect solution for the multi-contact detection.
                CONTACT_FACE_TOL=math.cos(1.6e-3),
                CONTACT_EDGE_TOL=math.sin(1.6e-3),
                # We apply sqrt to the 10 * EPS value because we often use the square of the normal norm as the
                # denominator.
                DIFF_CONTACT_MIN_NORMAL_NORM=math.sqrt(gs.EPS * 10.0),
            )
        )

        # The scratch states GJK runs on, the fields of one struct so that the collider opts each in by name and with
        # its own sizes (see GJKScratch). A state detecting overlaps alone runs neither EPA nor differentiable contacts.
        requires_grad = rigid_solver.rigid_config.requires_grad
        unused_contact_patch = not enable_contact_patch
        unused_intersect = not rigid_solver._enable_mujoco_compatibility
        full = dict(
            diff_contacts=not requires_grad,
            contact_patch=unused_contact_patch,
            intersect=unused_intersect,
        )
        scratch = GJKScratch(
            sizes=dict(
                polytope_verts=max_polytope_verts,
                polytope_faces=max_polytope_faces,
                contacts_per_pair=max_contacts_per_pair,
                contact_polygon_verts=max_contact_polygon_verts,
            ),
            # On CPU each thread finishes one worker before moving on (AoS locality); on GPU warp lanes execute
            # adjacent workers in lockstep, so SoA coalesces their accesses and keeps only the active polytope prefix
            # in L2 cache.
            env_first=gs.backend == gs.cpu,
            unused={
                GJKScratch.main: full,
                GJKScratch.contact_0: dict(epa=True, diff_contacts=True, contact_patch=True, intersect=True),
                GJKScratch.multicontact: full,
            },
            requires_grad=requires_grad,
        )
        self.gjk_state = scratch.main
        self.contact_0_gjk_state = scratch.contact_0
        self.multicontact_gjk_state = scratch.multicontact


@qd.func
def func_clear_cache(i_wk: int, gjk_state: GJKState):
    """
    Clear the cache information to prepare for the next GJK-EPA run.

    The cache includes the temporary information about simplex consturction or multi-contact detection.
    """
    gjk_state.support_mesh_prev_vertex_idx[0, i_wk] = -1
    gjk_state.support_mesh_prev_vertex_idx[1, i_wk] = -1
    gjk_state.has_manifold[i_wk] = False
    gjk_state.last_searched_simplex_vertex_idx[i_wk] = 0


@qd.func
def func_gjk_contact(
    i_ga: int,
    i_gb: int,
    i_wk: int,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    dyn_state: DynState,
    collider_state: ColliderState,
    gjk_state: GJKState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    gjk_config: qd.template(),
):
    """
    Detect (possibly multiple) contact between two geometries using GJK and EPA algorithms.

    We first run the GJK algorithm to find the minimum distance between the two geometries. If the distance is
    smaller than the collision epsilon, we consider the geometries colliding. If they are colliding, we run the EPA
    algorithm to find the exact contact points and normals.

    .. seealso::
    MuJoCo's implementation:
    https://github.com/google-deepmind/mujoco/blob/7dc7a349c5ba2db2d3f8ab50a367d08e2f1afbbc/src/engine/engine_collision_gjk.c#L2259
    """
    # Clear the cache to prepare for this GJK-EPA run
    func_clear_cache(i_wk, gjk_state)

    # No EPA penetration face yet; set to the nearest face index below if EPA runs.
    gjk_state.nearest_face_idx[i_wk] = -1

    # We use MuJoCo's GJK implementation when the compatibility mode is enabled
    if qd.static(rigid_config.enable_mujoco_compatibility):
        # If any one of the geometries is a sphere or capsule, which are sphere-swept primitives,
        # we can shrink them to a point or line to detect shallow penetration faster
        is_sphere_swept_geom_a, is_sphere_swept_geom_b = (
            func_is_sphere_swept_geom(i_ga, dyn_info),
            func_is_sphere_swept_geom(i_gb, dyn_info),
        )
        is_shrunk = is_sphere_swept_geom_a or is_sphere_swept_geom_b

        # Run GJK
        for _ in range(2 if is_shrunk else 1):
            distance = func_gjk(
                i_ga,
                i_gb,
                i_wk,
                pos_a,
                quat_a,
                pos_b,
                quat_b,
                collider_state,
                gjk_state,
                dyn_info,
                gjk_info,
                support_field_info,
                rigid_config,
                collider_config,
                overlap_only=False,
                shrink_sphere=is_shrunk,
            )

            if is_shrunk:
                # If we shrunk the sphere and capsule to point and line and the distance is larger than the collision
                # epsilon, it means a shallow penetration. Thus we subtract the radius of the sphere and the capsule to
                # get the actual distance. If the distance is smaller than the collision epsilon, it means a deep
                # penetration, which requires the default GJK handling.
                if distance > gjk_info.COLLISION_EPS[None]:
                    radius_a, radius_b = 0.0, 0.0
                    if is_sphere_swept_geom_a:
                        radius_a = dyn_info.geoms.data[i_ga][0]
                    if is_sphere_swept_geom_b:
                        radius_b = dyn_info.geoms.data[i_gb][0]

                    witness_a = gjk_state.witness.point_a[0, i_wk]
                    witness_b = gjk_state.witness.point_b[0, i_wk]
                    d = func_safe_normalize(witness_b - witness_a, gjk_info)

                    gjk_state.distance[i_wk] = distance - (radius_a + radius_b)
                    gjk_state.witness.point_a[0, i_wk] = witness_a + (radius_a * d)
                    gjk_state.witness.point_b[0, i_wk] = witness_b - (radius_b * d)

                    break

            # Only try shrinking the sphere once
            is_shrunk = False

            distance = gjk_state.distance[i_wk]
            n_simplex_verts = gjk_state.n_simplex_verts[i_wk]
            is_col = distance < gjk_info.COLLISION_EPS[None]

            # To run EPA, we need following conditions:
            # 1. We did not find min. distance with the shrunk spheres
            # 2. We have a valid GJK simplex (n_simplex_verts > 0)
            # 3. We have a collision (distance < COLLISION_EPS)
            is_epa_needed = (not is_shrunk) and is_col and (n_simplex_verts > 0)

            if is_epa_needed:
                # Initialize polytope
                gjk_state.polytope.n_verts[i_wk] = 0
                gjk_state.polytope.n_faces[i_wk] = 0
                gjk_state.polytope.n_map_faces[i_wk] = 0
                gjk_state.polytope.n_horizon_edges[i_wk] = 0

                # Construct the initial polytope from the GJK simplex
                polytope_status = EPA_POLY_INIT_RETURN_CODE.SUCCESS
                if n_simplex_verts == 2:
                    polytope_status = func_epa_init_polytope_2d(
                        i_ga,
                        i_gb,
                        i_wk,
                        pos_a,
                        quat_a,
                        pos_b,
                        quat_b,
                        collider_state,
                        gjk_state,
                        dyn_info,
                        gjk_info,
                        support_field_info,
                        rigid_config,
                        collider_config,
                    )
                elif n_simplex_verts == 4:
                    polytope_status = func_epa_init_polytope_4d(i_wk, gjk_state, gjk_info)

                # Polytope 3D could be used as a fallback for 2D and 4D cases
                if (
                    n_simplex_verts == 3
                    or (polytope_status == EPA_POLY_INIT_RETURN_CODE.P2_FALLBACK3)
                    or (polytope_status == EPA_POLY_INIT_RETURN_CODE.P4_FALLBACK3)
                ):
                    polytope_status = func_epa_init_polytope_3d(
                        i_ga,
                        i_gb,
                        i_wk,
                        pos_a,
                        quat_a,
                        pos_b,
                        quat_b,
                        collider_state,
                        gjk_state,
                        dyn_info,
                        gjk_info,
                        support_field_info,
                        rigid_config,
                        collider_config,
                    )

                # Assume touching. Zeroed only after the initialization above, whose 2-simplex path rejects a
                # separated near-miss by reading the distance GJK reported (see func_epa_init_polytope_3d).
                gjk_state.distance[i_wk] = 0

                # Run EPA from the polytope
                if polytope_status == EPA_POLY_INIT_RETURN_CODE.SUCCESS:
                    i_f = func_epa(
                        i_ga,
                        i_gb,
                        i_wk,
                        pos_a,
                        quat_a,
                        pos_b,
                        quat_b,
                        collider_state,
                        gjk_state,
                        dyn_info,
                        gjk_info,
                        support_field_info,
                        rigid_config,
                        collider_config,
                    )
                    gjk_state.nearest_face_idx[i_wk] = i_f

                    if qd.static(gjk_config.enable_contact_patch):
                        # The patch needs a valid nearest polytope face and two discrete geometries to clip.
                        if i_f >= 0 and func_is_discrete_geoms(i_ga, i_gb, dyn_info):
                            func_multi_contact(
                                i_ga, i_gb, i_wk, i_f, pos_a, quat_a, pos_b, quat_b, gjk_state, dyn_info, gjk_info
                            )
                            gjk_state.has_manifold[i_wk] = True
    else:
        gjk_status = func_safe_gjk(
            i_ga,
            i_gb,
            i_wk,
            pos_a,
            quat_a,
            pos_b,
            quat_b,
            collider_state,
            gjk_state,
            dyn_info,
            rigid_info,
            gjk_info,
            support_field_info,
            rigid_config,
            collider_config,
        )
        if gjk_status == GJK_RETURN_CODE.INTERSECT:
            # Initialize polytope
            gjk_state.polytope.n_verts[i_wk] = 0
            gjk_state.polytope.n_faces[i_wk] = 0
            gjk_state.polytope.n_map_faces[i_wk] = 0
            gjk_state.polytope.n_horizon_edges[i_wk] = 0

            # Construct the initial polytope from the GJK simplex
            func_safe_epa_init(i_wk, gjk_state, gjk_info, rigid_config)

            # Run EPA from the polytope
            gjk_state.nearest_face_idx[i_wk] = func_safe_epa(
                i_ga,
                i_gb,
                i_wk,
                pos_a,
                quat_a,
                pos_b,
                quat_b,
                collider_state,
                gjk_state,
                dyn_info,
                rigid_info,
                gjk_info,
                support_field_info,
                rigid_config,
                collider_config,
            )

            if qd.static(gjk_config.enable_contact_patch):
                # The patch needs a valid nearest polytope face and two discrete geometries to clip.
                i_f = gjk_state.nearest_face_idx[i_wk]
                if i_f >= 0 and func_is_discrete_geoms(i_ga, i_gb, dyn_info):
                    func_multi_contact(
                        i_ga, i_gb, i_wk, i_f, pos_a, quat_a, pos_b, quat_b, gjk_state, dyn_info, gjk_info
                    )
                    gjk_state.has_manifold[i_wk] = True

    # Compute the final contact points and normals
    n_contacts = 0
    gjk_state.is_col[i_wk] = gjk_state.distance[i_wk] < 0.0
    gjk_state.penetration[i_wk] = -gjk_state.distance[i_wk] if gjk_state.is_col[i_wk] else 0.0

    if gjk_state.is_col[i_wk]:
        for i_witness in range(gjk_state.n_witnesses[i_wk]):
            witness_a = gjk_state.witness.point_a[i_witness, i_wk]
            witness_b = gjk_state.witness.point_b[i_witness, i_wk]
            contact_pos = 0.5 * (witness_a + witness_b)

            witness_diff = witness_b - witness_a
            witness_diff_len = witness_diff.norm()
            if witness_diff_len < gjk_info.FLOAT_MIN[None]:
                continue

            normal = witness_diff / witness_diff_len

            # The witness difference witness_b - witness_a of a shallow contact is a tiny vector blended from geom-scale
            # support points, which fp32 rounding tilts by up to tens of degrees, catastrophic for grazing contacts
            # between convex-decomposition pieces, and can even flip. The normal of the face nearest to the origin in
            # the expanding polytope algorithm (EPA) is well-conditioned, pointing out of the Minkowski difference
            # 'a - b', opposite to witness_b - witness_a. The witness normal remains when no polytope was built, and in
            # MuJoCo-compatibility mode to reproduce its contact set exactly.
            if qd.static(not rigid_config.enable_mujoco_compatibility):
                i_f = gjk_state.nearest_face_idx[i_wk]
                if i_f >= 0:
                    normal = -gjk_state.polytope_faces.normal[i_f, i_wk]

            gjk_state.contact_pos[n_contacts, i_wk] = contact_pos
            gjk_state.normal[n_contacts, i_wk] = normal
            n_contacts += 1

    gjk_state.n_contacts[i_wk] = n_contacts
    # If there are no contacts, we set the penetration and is_col to 0
    # FIXME: When we use if statement here, it leads to a bug in some backends (e.g. x86 cpu). Need to investigate.
    gjk_state.is_col[i_wk] = False if n_contacts == 0 else gjk_state.is_col[i_wk]
    gjk_state.penetration[i_wk] = 0.0 if n_contacts == 0 else gjk_state.penetration[i_wk]


@qd.func
def func_gjk(
    i_ga: int,
    i_gb: int,
    i_wk: int,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    collider_state: ColliderState,
    gjk_state: GJKState,
    dyn_info: DynInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    overlap_only: qd.template(),
    shrink_sphere: bool,
):
    """
    GJK algorithm to compute the minimum distance between two convex geoms.

    This implementation is based on the MuJoCo implementation.

    TODO: This implementation could be further improved by referencing the follow-up work shown below.

    Parameters
    ----------
    shrink_sphere: bool
        If True, use point and line support functions for sphere and capsule geometries, respectively. It is more
        efficient and stable for shallow penetrations than the full GJK algorithm. However, if there is a deep
        penetration, we have to fallback to the full GJK algorithm by setting this parameter to False.

    .. seealso::
    MuJoCo's original implementation:
    https://github.com/google-deepmind/mujoco/blob/7dc7a349c5ba2db2d3f8ab50a367d08e2f1afbbc/src/engine/engine_collision_gjk.c#L171

    Original paper:
    Gilbert, Elmer G., Daniel W. Johnson, and S. Sathiya Keerthi.
    "A fast procedure for computing the distance between complex objects in three-dimensional space."
    IEEE Journal on Robotics and Automation 4.2 (2002): 193-203.

    Further improvements:
    Cameron, Stephen. "Enhancing GJK: Computing minimum and penetration distances between convex polyhedra."
    Proceedings of international conference on robotics and automation. Vol. 4. IEEE, 1997.
    https://www.cs.ox.ac.uk/people/stephen.cameron/distances/gjk2.4/

    Montaut, Louis, et al. "Collision detection accelerated: An optimization perspective."
    https://arxiv.org/abs/2205.09663
    """
    # Number of vertices of the current simplex
    n_verts = gs.qd_int(0)
    # Final number of simplex vertices
    n_verts_final = gs.qd_int(0)
    # Number of witness points and distance
    n_witnesses = gs.qd_int(0)
    dist = gs.qd_float(0.0)
    # Lambda for barycentric coordinates
    lambda_ = gs.qd_vec4(1.0, 0.0, 0.0, 0.0)
    # Whether or not we need to compute the exact distance.
    is_dist_needed = shrink_sphere
    # We can use GJK intersection algorithm only for collision detection if we do not have to compute the distance.
    is_intersect_usable = not is_dist_needed
    # Support vector to compute the next support point.
    support_vector = gs.qd_vec3(0.0, 0.0, 0.0)
    support_vector_norm = gs.qd_float(0.0)
    # Whether or not the main loop finished early because intersection or seperation was detected.
    is_stopped_early = False

    # Set initial guess of support vector using the thread-local positions, which should be a non-zero vector.
    support_vector = pos_a - pos_b
    if support_vector.dot(support_vector) < gjk_info.FLOAT_MIN_SQ[None]:
        support_vector = gs.qd_vec3(1.0, 0.0, 0.0)

    # Epsilon for convergence check.
    epsilon = gs.qd_float(0.0)
    if not func_is_discrete_geoms(i_ga, i_gb, dyn_info):
        # If the geoms are smooth, finite convergence is not guaranteed, so we need to set some epsilon
        # to determine convergence.
        epsilon = 0.5 * (gjk_info.TOLERANCE[None] ** 2)

    for i_iter in range(gjk_info.max_iters_gjk[None]):
        # Compute the current support points
        support_vector_norm = support_vector.norm()
        if support_vector_norm < gjk_info.FLOAT_MIN[None]:
            # If the support vector is too small, it means that origin is located in the Minkowski difference
            # with high probability, so we can stop.
            break

        # Dir to compute the support point (pointing from geom a to geom b)
        dir = -support_vector * (1.0 / support_vector_norm)

        v_a, v_b, v_a_local, v_b_local, i_va, i_vb, mink = func_support(
            i_ga,
            i_gb,
            i_wk,
            dir,
            pos_a,
            quat_a,
            pos_b,
            quat_b,
            collider_state,
            gjk_state,
            dyn_info,
            gjk_info,
            support_field_info,
            rigid_config,
            collider_config,
            shrink_sphere,
        )
        gjk_state.simplex_verts.mink[n_verts, i_wk] = mink
        if qd.static(not overlap_only):
            gjk_state.simplex_verts.pos_a[n_verts, i_wk] = v_a
            gjk_state.simplex_verts.pos_b[n_verts, i_wk] = v_b
            gjk_state.simplex_verts.local_pos_a[n_verts, i_wk] = v_a_local
            gjk_state.simplex_verts.local_pos_b[n_verts, i_wk] = v_b_local
            gjk_state.simplex_verts.vert_a_idx[n_verts, i_wk] = i_va
            gjk_state.simplex_verts.vert_b_idx[n_verts, i_wk] = i_vb

        # Early stopping based on Frank-Wolfe duality gap. We need to find the minimum [support_vector_norm],
        # and if we denote it as [x], the problem formulation is: min_x |x|^2.
        # If we denote f(x) = |x|^2, then the Frank-Wolfe duality gap is:
        # |x - x_min|^2 <= < grad f(x), x - s> = < 2x, x - s >,
        # where s ([mink]) is the vertex of the Minkowski difference found by x. Here < 2x, x - s > is guaranteed to be
        # non-negative, and 2 is cancelled out in the definition of the epsilon.
        diff = support_vector - mink
        if diff.dot(support_vector) < epsilon:
            # Convergence condition is met, we can stop.
            if i_iter == 0:
                n_verts = 1
            break

        # Check if the geoms are separated using support vector
        if not is_dist_needed:
            is_separated = support_vector.dot(mink) > 0.0
            if is_separated:
                n_verts_final = 0
                n_witnesses = 0
                dist = gjk_info.FLOAT_MAX[None]
                is_stopped_early = True
                break

        if n_verts == 3 and is_intersect_usable:
            # Tetrahedron is generated, try to detect collision if possible.
            intersect_code = func_gjk_intersect(
                i_ga,
                i_gb,
                i_wk,
                pos_a,
                quat_a,
                pos_b,
                quat_b,
                collider_state,
                gjk_state,
                dyn_info,
                gjk_info,
                support_field_info,
                rigid_config,
                collider_config,
                overlap_only,
            )
            if intersect_code == GJK_RETURN_CODE.SEPARATED:
                # No intersection, geoms are separated
                n_witnesses = 0
                dist = gjk_info.FLOAT_MAX[None]
                n_verts_final = 0
                is_stopped_early = True
                break
            elif intersect_code == GJK_RETURN_CODE.INTERSECT:
                # Intersection found
                n_witnesses = 0
                dist = 0.0
                n_verts_final = 4
                is_stopped_early = True
                break
            else:
                # Since func_gjk_intersect failed (e.g. origin is on the simplex face), fallback to distance computation
                is_intersect_usable = False

        # Compute the barycentric coordinates of the closest point to the origin in the simplex
        lambda_ = func_gjk_subdistance(i_wk, n_verts + 1, gjk_state, gjk_info)

        # Remove vertices from the simplex with zero barycentric coordinates
        n_verts = 0
        for i_s in qd.static(range(4)):
            if lambda_[i_s] > 0:
                if n_verts != i_s:
                    gjk_state.simplex_verts.mink[n_verts, i_wk] = gjk_state.simplex_verts.mink[i_s, i_wk]
                    if qd.static(not overlap_only):
                        gjk_state.simplex_verts.pos_a[n_verts, i_wk] = gjk_state.simplex_verts.pos_a[i_s, i_wk]
                        gjk_state.simplex_verts.pos_b[n_verts, i_wk] = gjk_state.simplex_verts.pos_b[i_s, i_wk]
                        gjk_state.simplex_verts.local_pos_a[n_verts, i_wk] = gjk_state.simplex_verts.local_pos_a[
                            i_s, i_wk
                        ]
                        gjk_state.simplex_verts.local_pos_b[n_verts, i_wk] = gjk_state.simplex_verts.local_pos_b[
                            i_s, i_wk
                        ]
                        gjk_state.simplex_verts.vert_a_idx[n_verts, i_wk] = gjk_state.simplex_verts.vert_a_idx[
                            i_s, i_wk
                        ]
                        gjk_state.simplex_verts.vert_b_idx[n_verts, i_wk] = gjk_state.simplex_verts.vert_b_idx[
                            i_s, i_wk
                        ]
                lambda_[n_verts] = lambda_[i_s]
                n_verts += 1

        # Should not occur
        if n_verts < 1:
            n_verts_final = 0
            n_witnesses = 0
            dist = gjk_info.FLOAT_MAX[None]
            is_stopped_early = True
            break

        # Get the next support vector
        support_vector_next = func_simplex_vertex_linear_comb(i_wk, 2, 0, 1, 2, 3, n_verts, lambda_, gjk_state)
        if gu.qd_is_equal_vec(support_vector_next, support_vector, gjk_info.FLOAT_MIN[None]):
            # If the next support vector is equal to the previous one, we converged to the minimum distance
            break

        support_vector = support_vector_next

        if n_verts == 4:
            # We have a tetrahedron containing the origin, so we can return early. This is because only when
            # the origin is inside the tetrahedron, the barycentric coordinates are all positive. While MuJoCo
            # does not set the [support_vector_norm] to zero as we do, it is necessary, because otherwise the
            # [support_vector_norm] could be non-zero value even if there is contact.
            support_vector_norm = 0
            break

    if not is_stopped_early:
        # If [is_dist_needed] was True and there was no numerical error, GJK succeeded.
        n_witnesses = 1
        n_verts_final = n_verts
        dist = support_vector_norm

        if qd.static(not overlap_only):
            # Compute witness points
            for i_side in range(2):
                witness_point = func_simplex_vertex_linear_comb(
                    i_wk, i_side, 0, 1, 2, 3, n_verts_final, lambda_, gjk_state
                )
                if i_side == 0:
                    gjk_state.witness.point_a[0, i_wk] = witness_point
                else:
                    gjk_state.witness.point_b[0, i_wk] = witness_point

    if qd.static(not overlap_only):
        gjk_state.n_witnesses[i_wk] = n_witnesses
        gjk_state.distance[i_wk] = dist
        gjk_state.n_simplex_verts[i_wk] = n_verts_final

    return dist


@qd.func
def func_gjk_intersect(
    i_ga: int,
    i_gb: int,
    i_wk: int,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    collider_state: ColliderState,
    gjk_state: GJKState,
    dyn_info: DynInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    overlap_only: qd.template(),
):
    """
    Check if the two geoms intersect using the GJK algorithm.

    This function refines the simplex until it contains the origin or it is determined that the geoms are
    separated. It is used to check if the geoms intersect, not to find the minimum distance between them.
    """
    # Keep the 4 Minkowski vertices in registers; only mirror full vertex records when EPA may consume the simplex.
    simplex_mink = qd.Matrix.zero(gs.qd_float, 4, 3)
    for i_s in qd.static(range(4)):
        mink_i = gjk_state.simplex_verts.mink[i_s, i_wk]
        for i in qd.static(range(3)):
            simplex_mink[i_s, i] = mink_i[i]
        if qd.static(not overlap_only):
            gjk_state.simplex_verts_intersect.pos_a[i_s, i_wk] = gjk_state.simplex_verts.pos_a[i_s, i_wk]
            gjk_state.simplex_verts_intersect.pos_b[i_s, i_wk] = gjk_state.simplex_verts.pos_b[i_s, i_wk]
            gjk_state.simplex_verts_intersect.local_pos_a[i_s, i_wk] = gjk_state.simplex_verts.local_pos_a[i_s, i_wk]
            gjk_state.simplex_verts_intersect.local_pos_b[i_s, i_wk] = gjk_state.simplex_verts.local_pos_b[i_s, i_wk]
            gjk_state.simplex_verts_intersect.vert_a_idx[i_s, i_wk] = gjk_state.simplex_verts.vert_a_idx[i_s, i_wk]
            gjk_state.simplex_verts_intersect.vert_b_idx[i_s, i_wk] = gjk_state.simplex_verts.vert_b_idx[i_s, i_wk]
            gjk_state.simplex_verts_intersect.mink[i_s, i_wk] = mink_i

    simplex_order = qd.Vector([0, 1, 2, 3], dt=gs.qd_int)

    status = GJK_RETURN_CODE.NUM_ERROR
    for _ in range(gjk_info.max_iters_gjk[None]):
        # Compute normal and signed distance of the triangle faces of the simplex with respect to the origin.
        # These normals are supposed to point outwards from the simplex.
        # If the origin is inside the plane, [sdist] will be positive.
        is_sdist_all_zero = True
        i_f_min = 0
        normal_min = gs.qd_vec3(0.0, 0.0, 0.0)
        sdist_min = gjk_info.FLOAT_MAX[None]
        # Face i_f is the triangle opposite to vertex i_f. Face 3 is listed apart because the cyclic formula of the
        # others would include vertex 3.
        for i_f in range(4):
            i_s1, i_s2, i_s3 = simplex_order[(i_f + 2) % 3], simplex_order[(i_f + 1) % 3], simplex_order[3]
            if i_f == 3:
                i_s1, i_s2, i_s3 = simplex_order[0], simplex_order[1], simplex_order[2]

            vertex_1 = gs.qd_vec3(simplex_mink[i_s1, 0], simplex_mink[i_s1, 1], simplex_mink[i_s1, 2])
            vertex_2 = gs.qd_vec3(simplex_mink[i_s2, 0], simplex_mink[i_s2, 1], simplex_mink[i_s2, 2])
            vertex_3 = gs.qd_vec3(simplex_mink[i_s3, 0], simplex_mink[i_s3, 1], simplex_mink[i_s3, 2])
            normal, sdist = func_gjk_triangle_info(vertex_1, vertex_2, vertex_3, gjk_info)

            if i_f == 0 or sdist < sdist_min:
                i_f_min = i_f
                normal_min = normal
                sdist_min = sdist

            if qd.abs(sdist) > gjk_info.FLOAT_MIN[None]:
                is_sdist_all_zero = False

        # If the origin is strictly on any affine hull of the faces, convergence will fail, so ignore this case
        if is_sdist_all_zero:
            break

        i_s_min = simplex_order[i_f_min]

        # If origin is inside the simplex, the signed distances will all be positive
        if sdist_min >= 0:
            # Origin is inside the simplex, so we can stop
            status = GJK_RETURN_CODE.INTERSECT

            if qd.static(not overlap_only):
                # Copy the temporary simplex to the main simplex
                for i_s_ in qd.static(range(4)):
                    i_s = simplex_order[i_s_]
                    gjk_state.simplex_verts.pos_a[i_s_, i_wk] = gjk_state.simplex_verts_intersect.pos_a[i_s, i_wk]
                    gjk_state.simplex_verts.pos_b[i_s_, i_wk] = gjk_state.simplex_verts_intersect.pos_b[i_s, i_wk]
                    gjk_state.simplex_verts.local_pos_a[i_s_, i_wk] = gjk_state.simplex_verts_intersect.local_pos_a[
                        i_s, i_wk
                    ]
                    gjk_state.simplex_verts.local_pos_b[i_s_, i_wk] = gjk_state.simplex_verts_intersect.local_pos_b[
                        i_s, i_wk
                    ]
                    gjk_state.simplex_verts.vert_a_idx[i_s_, i_wk] = gjk_state.simplex_verts_intersect.vert_a_idx[
                        i_s, i_wk
                    ]
                    gjk_state.simplex_verts.vert_b_idx[i_s_, i_wk] = gjk_state.simplex_verts_intersect.vert_b_idx[
                        i_s, i_wk
                    ]
                    gjk_state.simplex_verts.mink[i_s_, i_wk] = gjk_state.simplex_verts_intersect.mink[i_s, i_wk]
            break

        # Replace the worst vertex (which has the smallest signed distance) with new candidate
        v_a, v_b, v_a_local, v_b_local, i_va, i_vb, mink_added = func_support(
            i_ga,
            i_gb,
            i_wk,
            normal_min,
            pos_a,
            quat_a,
            pos_b,
            quat_b,
            collider_state,
            gjk_state,
            dyn_info,
            gjk_info,
            support_field_info,
            rigid_config,
            collider_config,
            shrink_sphere=False,
        )
        for i in qd.static(range(3)):
            simplex_mink[i_s_min, i] = mink_added[i]
        if qd.static(not overlap_only):
            gjk_state.simplex_verts_intersect.pos_a[i_s_min, i_wk] = v_a
            gjk_state.simplex_verts_intersect.pos_b[i_s_min, i_wk] = v_b
            gjk_state.simplex_verts_intersect.local_pos_a[i_s_min, i_wk] = v_a_local
            gjk_state.simplex_verts_intersect.local_pos_b[i_s_min, i_wk] = v_b_local
            gjk_state.simplex_verts_intersect.vert_a_idx[i_s_min, i_wk] = i_va
            gjk_state.simplex_verts_intersect.vert_b_idx[i_s_min, i_wk] = i_vb
            gjk_state.simplex_verts_intersect.mink[i_s_min, i_wk] = mink_added

        # Check if the origin is strictly outside of the Minkowski difference (which means there is no collision)
        if mink_added.dot(normal_min) < 0:
            status = GJK_RETURN_CODE.SEPARATED
            break

        # Swap vertices in the simplex to retain orientation
        i_s_ = (i_f_min + 1) % 4
        j_s_ = (i_f_min + 2) % 4
        i_s = simplex_order[i_s_]
        simplex_order[i_s_] = simplex_order[j_s_]
        simplex_order[j_s_] = i_s

    return status


@qd.func
def func_gjk_triangle_info(
    vertex_1: qd.types.vector(3), vertex_2: qd.types.vector(3), vertex_3: qd.types.vector(3), gjk_info: GJKInfo
):
    """
    Compute normal and signed distance of the triangle face on the simplex from the origin.
    """
    normal = (vertex_3 - vertex_1).cross(vertex_2 - vertex_1)
    normal_sq = normal.norm_sqr()

    sdist = gjk_info.FLOAT_MAX[None]
    if (normal_sq > gjk_info.FLOAT_MIN_SQ[None]) and (normal_sq < gjk_info.FLOAT_MAX_SQ[None]):
        normal = normal * qd.rsqrt(normal_sq)
        sdist = normal.dot(vertex_1)

    return normal, sdist


@qd.func
def func_gjk_subdistance(i_wk: int, n_verts: int, gjk_state: GJKState, gjk_info: GJKInfo):
    """
    Compute the barycentric coordinates of the closest point to the origin in the simplex of [n_verts] vertices.

    .. seealso::
    Montanari, Mattia, Nik Petrinic, and Ettore Barbieri. "Improving the GJK algorithm for faster and more reliable
    distance queries between convex objects." ACM Transactions on Graphics (TOG) 36.3 (2017): 1-17.
    https://dl.acm.org/doi/10.1145/3072959.3083724
    """
    lambda_ = qd.math.vec4(1.0, 0.0, 0.0, 0.0)

    # Whether or not the subdistance was computed successfully for the simplex.
    status = RETURN_CODE.SUCCESS

    dist_sq_min = gjk_info.FLOAT_MAX[None]

    if n_verts == 4:
        lambda_, status_3d = func_gjk_subdistance_3d(i_wk, 0, 1, 2, 3, gjk_state)
        status = status_3d

    if (status == RETURN_CODE.FAIL) or n_verts == 3:
        is_3d_failed = n_verts == 4
        n_faces = 1
        if is_3d_failed:
            # Iterate through 4 faces of the tetrahedron
            n_faces = 4

        for i_f in range(n_faces):
            i_s1, i_s2, i_s3 = i_f, (i_f + 1) % 4, (i_f + 2) % 4
            lambda_2d, status_2d = func_gjk_subdistance_2d(i_wk, i_s1, i_s2, i_s3, gjk_state, gjk_info)

            if is_3d_failed:
                if status_2d == RETURN_CODE.SUCCESS:
                    closest_point = func_simplex_vertex_linear_comb(
                        i_wk, 2, i_s1, i_s2, i_s3, 0, 3, lambda_2d, gjk_state
                    )
                    dist_sq = closest_point.dot(closest_point)
                    if dist_sq < dist_sq_min:
                        dist_sq_min = dist_sq
                        lambda_.fill(0.0)
                        lambda_[i_s1] = lambda_2d[0]
                        lambda_[i_s2] = lambda_2d[1]
                        lambda_[i_s3] = lambda_2d[2]
            else:
                if status_2d == RETURN_CODE.SUCCESS:
                    lambda_ = lambda_2d
                status = status_2d

    if (status == RETURN_CODE.FAIL) or n_verts == 2:
        is_3d_failed = n_verts == 4
        is_2d_failed = n_verts == 3

        n_edges = 1
        if is_3d_failed:
            # Iterate through 6 edges of the tetrahedron
            n_edges = 6
        elif is_2d_failed:
            # Iterate through 3 edges of the triangle
            n_edges = 3

        for i_edge in range(n_edges):
            i_s1, i_s2 = i_edge, (i_edge + 1) % 3
            if i_edge >= 3:
                i_s1, i_s2 = i_edge - 3, 3

            lambda_1d = func_gjk_subdistance_1d(i_wk, i_s1, i_s2, gjk_state)

            if is_3d_failed or is_2d_failed:
                closest_point = func_simplex_vertex_linear_comb(i_wk, 2, i_s1, i_s2, 0, 0, 2, lambda_1d, gjk_state)
                dist_sq = closest_point.dot(closest_point)
                if dist_sq < dist_sq_min:
                    dist_sq_min = dist_sq
                    lambda_.fill(0.0)
                    lambda_[i_s1] = lambda_1d[0]
                    lambda_[i_s2] = lambda_1d[1]
            else:
                lambda_ = lambda_1d

    return lambda_


@qd.func
def func_gjk_subdistance_3d(i_wk: int, i_s1: int, i_s2: int, i_s3: int, i_s4: int, gjk_state: GJKState):
    """
    Compute the barycentric coordinates of the closest point to the origin in the 3-simplex (tetrahedron).
    """
    status = RETURN_CODE.FAIL
    lambda_ = gs.qd_vec4(0, 0, 0, 0)

    # Simplex vertices
    v1 = gjk_state.simplex_verts.mink[i_s1, i_wk]
    v2 = gjk_state.simplex_verts.mink[i_s2, i_wk]
    v3 = gjk_state.simplex_verts.mink[i_s3, i_wk]
    v4 = gjk_state.simplex_verts.mink[i_s4, i_wk]

    # Compute the cofactors to find det(M), which corresponds to the signed volume of the tetrahedron
    cofactors = qd.math.vec4(0.0, 0.0, 0.0, 0.0)
    for i_s in range(4):
        face_v1, face_v2, face_v3 = v2, v3, v4
        if i_s == 1:
            face_v1, face_v2, face_v3 = v1, v3, v4
        elif i_s == 2:
            face_v1, face_v2, face_v3 = v1, v2, v4
        elif i_s == 3:
            face_v1, face_v2, face_v3 = v1, v2, v3
        cofactors[i_s] = func_det3(face_v1, face_v2, face_v3)
    cofactors[0], cofactors[2] = -cofactors[0], -cofactors[2]
    det = cofactors.sum()

    # Compare sign of the cofactors with the determinant
    is_same_sign = gs.qd_ivec4(0, 0, 0, 0)
    for i_s in range(4):
        is_same_sign[i_s] = gu.qd_compare_sign(cofactors[i_s], det)

    if is_same_sign.all():
        # If all barycentric coordinates are positive, the origin is inside the tetrahedron
        lambda_ = cofactors / det
        status = RETURN_CODE.SUCCESS

    return lambda_, status


@qd.func
def func_gjk_subdistance_2d(i_wk: int, i_s1: int, i_s2: int, i_s3: int, gjk_state: GJKState, gjk_info: GJKInfo):
    """
    Compute the barycentric coordinates of the closest point to the origin in the 2-simplex (triangle).
    """
    lambda_ = qd.math.vec4(0, 0, 0, 0)
    status = RETURN_CODE.FAIL

    # Project origin onto affine hull of the simplex (triangle)
    proj_origin, proj_status = func_project_origin_to_plane(
        gjk_state.simplex_verts.mink[i_s1, i_wk],
        gjk_state.simplex_verts.mink[i_s2, i_wk],
        gjk_state.simplex_verts.mink[i_s3, i_wk],
        gjk_info,
    )

    if proj_status == RETURN_CODE.SUCCESS:
        # We should find the barycentric coordinates of the projected point, but the linear system is not square:
        # [ v1.x, v2.x, v3.x ] [ l1 ] = [ proj_origin.x ]
        # [ v1.y, v2.y, v3.y ] [ l2 ] = [ proj_origin.y ]
        # [ v1.z, v2.z, v3.z ] [ l3 ] = [ proj_origin.z ]
        # [ 1,    1,    1,   ] [ ?  ] = [ 1.0 ]
        # So we remove one row before solving the system. We exclude the axis with the largest projection of the
        # simplex using the minors of the above linear system.
        v1 = gjk_state.simplex_verts.mink[i_s1, i_wk]
        v2 = gjk_state.simplex_verts.mink[i_s2, i_wk]
        v3 = gjk_state.simplex_verts.mink[i_s3, i_wk]

        minors = gs.qd_vec3(
            v2[1] * v3[2] - v2[2] * v3[1] - v1[1] * v3[2] + v1[2] * v3[1] + v1[1] * v2[2] - v1[2] * v2[1],
            v2[0] * v3[2] - v2[2] * v3[0] - v1[0] * v3[2] + v1[2] * v3[0] + v1[0] * v2[2] - v1[2] * v2[0],
            v2[0] * v3[1] - v2[1] * v3[0] - v1[0] * v3[1] + v1[1] * v3[0] + v1[0] * v2[1] - v1[1] * v2[0],
        )
        minors_abs = qd.abs(minors)

        minor_max = 0.0
        v1_2d, v2_2d, v3_2d = gs.qd_vec2(0, 0), gs.qd_vec2(0, 0), gs.qd_vec2(0, 0)
        proj_origin_2d = gs.qd_vec2(0, 0)

        for i in range(3):
            if minors_abs[i] >= minors_abs[(i + 1) % 3] and minors_abs[i] >= minors_abs[(i + 2) % 3]:
                # Remove the i-th row from the linear system
                minor_max = minors[i]

                j_axis, k_axis = (i + 1) % 3, (i + 2) % 3
                if i == 1:
                    j_axis, k_axis = k_axis, j_axis

                v1_2d[0], v1_2d[1] = v1[j_axis], v1[k_axis]
                v2_2d[0], v2_2d[1] = v2[j_axis], v2[k_axis]
                v3_2d[0], v3_2d[1] = v3[j_axis], v3[k_axis]
                proj_origin_2d[0] = proj_origin[j_axis]
                proj_origin_2d[1] = proj_origin[k_axis]
                break

        # Now we find the barycentric coordinates of the projected point by solving the linear system:
        # [ v1_2d.x, v2_2d.x, v3_2d.x ] [ l1 ] = [ proj_origin_2d.x ]
        # [ v1_2d.y, v2_2d.y, v3_2d.y ] [ l2 ] = [ proj_origin_2d.y ]
        # [ 1,       1,       1,      ] [ l3 ] = [ 1.0 ]
        cofactors = gs.qd_vec3(0, 0, 0)
        for i_s in range(3):
            edge_v1, edge_v2 = v2_2d, v3_2d
            if i_s == 1:
                edge_v1, edge_v2 = v3_2d, v1_2d
            elif i_s == 2:
                edge_v1, edge_v2 = v1_2d, v2_2d
            # Corresponds to the signed area of 2-simplex (triangle): (proj_origin_2d, edge_v1, edge_v2)
            cofactors[i_s] = (
                proj_origin_2d[0] * edge_v1[1]
                + proj_origin_2d[1] * edge_v2[0]
                + edge_v1[0] * edge_v2[1]
                - proj_origin_2d[0] * edge_v2[1]
                - proj_origin_2d[1] * edge_v1[0]
                - edge_v2[0] * edge_v1[1]
            )

        # Compare sign of the cofactors with the determinant
        is_same_sign = gs.qd_ivec3(0, 0, 0)
        for i_s in range(3):
            is_same_sign[i_s] = gu.qd_compare_sign(cofactors[i_s], minor_max)

        if is_same_sign.all():
            # If all barycentric coordinates are positive, the origin is inside the 2-simplex (triangle)
            for i in qd.static(range(3)):
                lambda_[i] = cofactors[i] / minor_max
            status = RETURN_CODE.SUCCESS

    return lambda_, status


@qd.func
def func_gjk_subdistance_1d(i_wk: int, i_s1: int, i_s2: int, gjk_state: GJKState):
    """
    Compute the barycentric coordinates of the closest point to the origin in the 1-simplex (line segment).
    """
    lambda_ = gs.qd_vec4(0, 0, 0, 0)

    v1 = gjk_state.simplex_verts.mink[i_s1, i_wk]
    v2 = gjk_state.simplex_verts.mink[i_s2, i_wk]
    proj_origin = func_project_origin_to_line(v1, v2)

    delta_max = 0.0
    i_axis_max = -1
    for i_axis in range(3):
        delta = v1[i_axis] - v2[i_axis]
        if qd.abs(delta) >= qd.abs(delta_max):
            delta_max = delta
            i_axis_max = i_axis

    cofactor_1 = proj_origin[i_axis_max] - v2[i_axis_max]
    cofactor_2 = v1[i_axis_max] - proj_origin[i_axis_max]

    # Determine if projection of origin lies inside 1-simplex
    if gu.qd_compare_sign(delta_max, cofactor_1) and gu.qd_compare_sign(delta_max, cofactor_2):
        lambda_[0] = cofactor_1 / delta_max
        lambda_[1] = cofactor_2 / delta_max
    else:
        lambda_[0] = 0.0
        lambda_[1] = 1.0

    return lambda_


@qd.func
def func_is_sphere_swept_geom(i_g: int, dyn_info: DynInfo):
    """
    Check if the given geoms are sphere-swept geometries.
    """
    geom_type = dyn_info.geoms.type[i_g]
    return geom_type == gs.GEOM_TYPE.SPHERE or geom_type == gs.GEOM_TYPE.CAPSULE


@qd.func
def func_project_origin_to_line(v1: qd.types.vector(3), v2: qd.types.vector(3)):
    """
    Project the origin onto the line defined by the simplex vertices.

    P = v2 - ((v2 * diff) / (diff * diff)) * diff
    """
    diff = v2 - v1
    ratio = v2.dot(diff) / diff.dot(diff)
    P = v2 - ratio * diff

    return P


@qd.func
def func_simplex_vertex_linear_comb(
    i_wk: int,
    i_side: int,
    i_s0: int,
    i_s1: int,
    i_s2: int,
    i_s3: int,
    n_verts: int,
    lambda_: qd.types.vector(4),
    gjk_state: GJKState,
):
    """
    Compute the linear combination of the simplex vertices

    Parameters:
    ----------
    i_side: int
        Which point to use (0: on geom a, 1: on geom b, 2: Minkowski difference)
    n_verts: int
        Number of vertices to combine, combine the first n_verts vertices
    """
    v = gs.qd_vec3(0, 0, 0)

    v0 = gjk_state.simplex_verts.pos_a[i_s0, i_wk]
    v1 = gjk_state.simplex_verts.pos_a[i_s1, i_wk]
    v2 = gjk_state.simplex_verts.pos_a[i_s2, i_wk]
    v3 = gjk_state.simplex_verts.pos_a[i_s3, i_wk]
    if i_side == 1:
        v0 = gjk_state.simplex_verts.pos_b[i_s0, i_wk]
        v1 = gjk_state.simplex_verts.pos_b[i_s1, i_wk]
        v2 = gjk_state.simplex_verts.pos_b[i_s2, i_wk]
        v3 = gjk_state.simplex_verts.pos_b[i_s3, i_wk]
    elif i_side == 2:
        v0 = gjk_state.simplex_verts.mink[i_s0, i_wk]
        v1 = gjk_state.simplex_verts.mink[i_s1, i_wk]
        v2 = gjk_state.simplex_verts.mink[i_s2, i_wk]
        v3 = gjk_state.simplex_verts.mink[i_s3, i_wk]

    lambda_0 = lambda_[0]
    lambda_1 = lambda_[1]
    lambda_2 = lambda_[2]
    lambda_3 = lambda_[3]

    if n_verts == 1:
        v = v0 * lambda_0
    elif n_verts == 2:
        v = v0 * lambda_0 + v1 * lambda_1
    elif n_verts == 3:
        v = v0 * lambda_0 + v1 * lambda_1 + v2 * lambda_2
    else:
        v = v0 * lambda_0 + v1 * lambda_1 + v2 * lambda_2 + v3 * lambda_3
    return v


@qd.func
def func_safe_gjk(
    i_ga: int,
    i_gb: int,
    i_wk: int,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    collider_state: ColliderState,
    gjk_state: GJKState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
):
    """
    Safe GJK algorithm to compute the minimum distance between two convex geoms.
    using thread-local pos/quat for both geometries.

    Thread-safety note: Geometry indices `i_ga` and `i_gb` are only used for read-only
    metadata access (checking geometry types via `func_is_discrete_geoms`) and passing to
    support functions. They do not access `dyn_state.geoms.pos` or `dyn_state.geoms.quat`.

    This implementation is safer than the one based on the MuJoCo implementation for the following reasons:
    1) It guarantees that the origin is strictly inside the tetrahedron when the intersection is detected.
    2) It guarantees to generate a non-degenerate tetrahedron if there is no numerical error, which is necessary
    for the following EPA algorithm to work correctly.
    3) When computing the face normals on the simplex, it uses a more robust method than using the origin.

    TODO: This implementation could be improved by using shrink_sphere option as the MuJoCo implementation does.
    TODO: This implementation could be further improved by referencing the follow-up work shown below.

    .. seealso::
    Original paper:
    Gilbert, Elmer G., Daniel W. Johnson, and S. Sathiya Keerthi.
    "A fast procedure for computing the distance between complex objects in three-dimensional space."
    IEEE Journal on Robotics and Automation 4.2 (2002): 193-203.

    Further improvements:
    Cameron, Stephen. "Enhancing GJK: Computing minimum and penetration distances between convex polyhedra."
    Proceedings of international conference on robotics and automation. Vol. 4. IEEE, 1997.
    https://www.cs.ox.ac.uk/people/stephen.cameron/distances/gjk2.4/

    Montaut, Louis, et al. "Collision detection accelerated: An optimization perspective."
    https://arxiv.org/abs/2205.09663
    """
    # Every stage (see GJK_STAGE in constants.py) goes through the single support query of the loop below.
    # Keep the 4 Minkowski vertices and discrete vertex ids in registers so face normals, duplicate tests and
    # degeneracy checks avoid global scratch traffic during iteration.
    simplex_mink = qd.Matrix.zero(gs.qd_float, 4, 3)
    simplex_va = qd.Vector.zero(gs.qd_int, 4)
    simplex_vb = qd.Vector.zero(gs.qd_int, 4)
    n_verts = 0
    gjk_status = GJK_RETURN_CODE.SEPARATED
    stage = GJK_STAGE.INITIAL_VERTEX
    i_s_next = 0
    n_iters = 0
    i_search = 0
    search_dir = qd.Vector.zero(gs.qd_float, 3)
    normal_min = qd.Vector.zero(gs.qd_float, 3)
    # Bounded by the 4 initial vertices, the 2 more queries of the last one when searched again (only a triangle gives a
    # search direction), the iterations, and the pass that finds the iterations exhausted
    for _ in range(7 + gjk_info.max_iters_gjk[None]):
        dir = qd.Vector.zero(gs.qd_float, 3)
        if stage == GJK_STAGE.INITIAL_VERTEX:
            dir[2 - i_s_next // 2] = 1.0 - 2.0 * (i_s_next % 2)
        elif stage == GJK_STAGE.VERTEX_SEARCH:
            dir = search_dir if i_search == 0 else -search_dir
        elif stage == GJK_STAGE.ITERATE and n_iters == gjk_info.max_iters_gjk[None]:
            stage = GJK_STAGE.DONE
        elif stage == GJK_STAGE.ITERATE:
            # Compute normal and signed distance of the triangle faces of the simplex with respect to the origin. These
            # normals are supposed to point outwards from the simplex. If the origin is inside the plane, [sdist] will
            # be positive. Faces are indexed as in func_gjk_intersect.
            i_f_min = 0
            sdist_min = gjk_info.FLOAT_MAX[None]
            for i_f in range(4):
                i_s1, i_s2, i_s3 = (i_f + 2) % 3, (i_f + 1) % 3, 3
                if i_f == 3:
                    i_s1, i_s2, i_s3 = 0, 1, 2

                vertex_1 = gs.qd_vec3(simplex_mink[i_s1, 0], simplex_mink[i_s1, 1], simplex_mink[i_s1, 2])
                vertex_2 = gs.qd_vec3(simplex_mink[i_s2, 0], simplex_mink[i_s2, 1], simplex_mink[i_s2, 2])
                vertex_3 = gs.qd_vec3(simplex_mink[i_s3, 0], simplex_mink[i_s3, 1], simplex_mink[i_s3, 2])
                apex_vertex = gs.qd_vec3(simplex_mink[i_f, 0], simplex_mink[i_f, 1], simplex_mink[i_f, 2])
                normal, sdist = func_safe_gjk_triangle_info(vertex_1, vertex_2, vertex_3, apex_vertex)

                if i_f == 0 or sdist < sdist_min:
                    i_f_min = i_f
                    normal_min = normal
                    sdist_min = sdist

            # If origin is inside the simplex, the signed distances will all be positive
            if sdist_min >= 0:
                gjk_status = GJK_RETURN_CODE.INTERSECT
                stage = GJK_STAGE.DONE
            else:
                # Move vertex 3 into the slot of the vertex to replace, opposite to face i_f_min and sharing its index,
                # the new candidate taking slot 3
                i_s_min = i_f_min
                n_verts = 3
                if i_s_min != 3:
                    for i in qd.static(range(3)):
                        simplex_mink[i_s_min, i] = simplex_mink[3, i]
                    simplex_va[i_s_min] = simplex_va[3]
                    simplex_vb[i_s_min] = simplex_vb[3]
                    gjk_state.simplex_verts.pos_a[i_s_min, i_wk] = gjk_state.simplex_verts.pos_a[3, i_wk]
                    gjk_state.simplex_verts.pos_b[i_s_min, i_wk] = gjk_state.simplex_verts.pos_b[3, i_wk]
                    gjk_state.simplex_verts.local_pos_a[i_s_min, i_wk] = gjk_state.simplex_verts.local_pos_a[3, i_wk]
                    gjk_state.simplex_verts.local_pos_b[i_s_min, i_wk] = gjk_state.simplex_verts.local_pos_b[3, i_wk]
                    gjk_state.simplex_verts.vert_a_idx[i_s_min, i_wk] = gjk_state.simplex_verts.vert_a_idx[3, i_wk]
                    gjk_state.simplex_verts.vert_b_idx[i_s_min, i_wk] = gjk_state.simplex_verts.vert_b_idx[3, i_wk]
                    gjk_state.simplex_verts.mink[i_s_min, i_wk] = gjk_state.simplex_verts.mink[3, i_wk]
                # Find a new candidate vertex to replace the worst vertex (which has the smallest signed distance)
                dir = normal_min
        if stage == GJK_STAGE.DONE:
            break

        v_a, v_b, v_a_local, v_b_local, i_va, i_vb, mink, is_vertex_valid = func_safe_gjk_support(
            i_ga,
            i_gb,
            i_wk,
            n_verts,
            pos_a,
            quat_a,
            pos_b,
            quat_b,
            dir,
            simplex_mink,
            simplex_va,
            simplex_vb,
            collider_state,
            gjk_state,
            dyn_info,
            rigid_info,
            gjk_info,
            support_field_info,
            rigid_config,
            collider_config,
        )
        if stage == GJK_STAGE.ITERATE:
            # A duplicate or degenerate new vertex, or the origin outside of the Minkowski difference, means separation
            if not is_vertex_valid or mink.dot(normal_min) < 0.0:
                stage = GJK_STAGE.DONE
            else:
                for i in qd.static(range(3)):
                    simplex_mink[3, i] = mink[i]
                simplex_va[3] = i_va
                simplex_vb[3] = i_vb
                gjk_state.simplex_verts.pos_a[3, i_wk] = v_a
                gjk_state.simplex_verts.pos_b[3, i_wk] = v_b
                gjk_state.simplex_verts.local_pos_a[3, i_wk] = v_a_local
                gjk_state.simplex_verts.local_pos_b[3, i_wk] = v_b_local
                gjk_state.simplex_verts.vert_a_idx[3, i_wk] = i_va
                gjk_state.simplex_verts.vert_b_idx[3, i_wk] = i_vb
                gjk_state.simplex_verts.mink[3, i_wk] = mink
                n_verts = 4
                n_iters += 1
        else:
            if stage == GJK_STAGE.VERTEX_SEARCH:
                if not is_vertex_valid:
                    i_search += 1
                    if i_search == 2:
                        # No valid vertex lies along either search direction
                        stage = GJK_STAGE.DONE
            elif not is_vertex_valid:
                # Fall back to a search of a valid vertex: brute force over the vertices of discrete geometries, or
                # along the normal of the triangle so far otherwise.
                if func_is_discrete_geoms(i_ga, i_gb, dyn_info):
                    v_a, v_b, v_a_local, v_b_local, i_va, i_vb, mink, search_status = func_search_valid_simplex_vertex(
                        i_ga,
                        i_gb,
                        i_wk,
                        n_verts,
                        pos_a,
                        quat_a,
                        pos_b,
                        quat_b,
                        simplex_mink,
                        simplex_va,
                        simplex_vb,
                        gjk_state,
                        dyn_info,
                        gjk_info,
                    )
                    is_vertex_valid = search_status == RETURN_CODE.SUCCESS
                    if not is_vertex_valid:
                        stage = GJK_STAGE.DONE
                elif n_verts == 3:
                    v1 = gs.qd_vec3(simplex_mink[0, 0], simplex_mink[0, 1], simplex_mink[0, 2])
                    v2 = gs.qd_vec3(simplex_mink[1, 0], simplex_mink[1, 1], simplex_mink[1, 2])
                    v3 = gs.qd_vec3(simplex_mink[2, 0], simplex_mink[2, 1], simplex_mink[2, 2])
                    search_dir = (v3 - v1).cross(v2 - v1).normalized()
                    i_search = 0
                    stage = GJK_STAGE.VERTEX_SEARCH
                else:
                    stage = GJK_STAGE.DONE

            if is_vertex_valid:
                for i in qd.static(range(3)):
                    simplex_mink[i_s_next, i] = mink[i]
                simplex_va[i_s_next] = i_va
                simplex_vb[i_s_next] = i_vb
                gjk_state.simplex_verts.pos_a[i_s_next, i_wk] = v_a
                gjk_state.simplex_verts.pos_b[i_s_next, i_wk] = v_b
                gjk_state.simplex_verts.local_pos_a[i_s_next, i_wk] = v_a_local
                gjk_state.simplex_verts.local_pos_b[i_s_next, i_wk] = v_b_local
                gjk_state.simplex_verts.vert_a_idx[i_s_next, i_wk] = i_va
                gjk_state.simplex_verts.vert_b_idx[i_s_next, i_wk] = i_vb
                gjk_state.simplex_verts.mink[i_s_next, i_wk] = mink
                n_verts += 1
                i_s_next += 1
                stage = GJK_STAGE.ITERATE if i_s_next == 4 else GJK_STAGE.INITIAL_VERTEX

    gjk_state.simplex.n_verts[i_wk] = n_verts
    if gjk_status == GJK_RETURN_CODE.INTERSECT:
        gjk_state.distance[i_wk] = 0.0
    else:
        gjk_state.distance[i_wk] = gjk_info.FLOAT_MAX[None]

    return gjk_status


@qd.func
def func_is_candidate_vertex_valid(
    i_va: int,
    i_vb: int,
    n_verts: int,
    mink: qd.types.vector(3),
    simplex_mink: qd.types.matrix(4, 3),
    simplex_va: qd.types.vector(4, dtype=qd.i32),
    simplex_vb: qd.types.vector(4, dtype=qd.i32),
    gjk_info: GJKInfo,
):
    """
    Check validity of the incoming simplex vertex (defined by i_va, i_vb and mink).

    To be a new valid simplex vertex, it should satisfy the following conditions:
    1) The vertex should not be already in the simplex.
    2) The simplex should not be degenerate after insertion.
    """
    return (not func_is_candidate_vertex_duplicate(i_va, i_vb, n_verts, simplex_va, simplex_vb)) and (
        not func_is_candidate_vertex_degenerate(n_verts, mink, simplex_mink, gjk_info)
    )


@qd.func
def func_is_candidate_vertex_duplicate(
    i_va: int,
    i_vb: int,
    n_verts: int,
    simplex_va: qd.types.vector(4, dtype=qd.i32),
    simplex_vb: qd.types.vector(4, dtype=qd.i32),
):
    """
    Check if the incoming simplex vertex is already in the simplex.
    """
    is_found = False
    if i_va != -1 and i_vb != -1:
        for i_s in range(n_verts):
            if simplex_va[i_s] == i_va and simplex_vb[i_s] == i_vb:
                is_found = True
                break
    return is_found


@qd.func
def func_is_candidate_vertex_degenerate(
    n_verts: int, mink: qd.types.vector(3), simplex_mink: qd.types.matrix(4, 3), gjk_info: GJKInfo
):
    """
    Check if the simplex becomes degenerate after inserting a new vertex, assuming that the current simplex is okay.
    """
    is_simplex_degenerate = False

    # Check if the new vertex is not very close to the existing vertices
    for i_s in range(n_verts):
        v_s = gs.qd_vec3(simplex_mink[i_s, 0], simplex_mink[i_s, 1], simplex_mink[i_s, 2])
        if (v_s - mink).norm_sqr() < gjk_info.SIMPLEX_MAX_DEGENERACY_SQ[None]:
            is_simplex_degenerate = True
            break

    if not is_simplex_degenerate:
        # Check the validity based on the simplex dimension
        if n_verts == 2:
            # Becomes a triangle if valid, check if the three vertices are not collinear
            v0 = gs.qd_vec3(simplex_mink[0, 0], simplex_mink[0, 1], simplex_mink[0, 2])
            v1 = gs.qd_vec3(simplex_mink[1, 0], simplex_mink[1, 1], simplex_mink[1, 2])
            is_simplex_degenerate = func_is_colinear(v0, v1, mink, gjk_info)
        elif n_verts == 3:
            # Becomes a tetrahedron if valid, check if the four vertices are not coplanar
            v0 = gs.qd_vec3(simplex_mink[0, 0], simplex_mink[0, 1], simplex_mink[0, 2])
            v1 = gs.qd_vec3(simplex_mink[1, 0], simplex_mink[1, 1], simplex_mink[1, 2])
            v2 = gs.qd_vec3(simplex_mink[2, 0], simplex_mink[2, 1], simplex_mink[2, 2])
            is_simplex_degenerate = func_is_coplanar(v0, v1, v2, mink, gjk_info)

    return is_simplex_degenerate


@qd.func
def func_is_colinear(v1: qd.types.vector(3), v2: qd.types.vector(3), v3: qd.types.vector(3), gjk_info: GJKInfo):
    """
    Check if three points are collinear.

    This function assumes that every pair of points is non-degenerate, i.e. no pair of points is identical.
    """
    edge_1 = v2 - v1
    edge_2 = v3 - v1
    normal = edge_1.cross(edge_2)
    return normal.norm_sqr() < (gjk_info.SIMPLEX_MAX_DEGENERACY_SQ[None]) * edge_1.norm_sqr() * edge_2.norm_sqr()


@qd.func
def func_is_coplanar(
    v1: qd.types.vector(3), v2: qd.types.vector(3), v3: qd.types.vector(3), v4: qd.types.vector(3), gjk_info: GJKInfo
):
    """
    Check if four points are coplanar.

    This function assumes that every triplet of points is non-degenerate, i.e. no triplet of points is collinear.
    """
    e1 = v2 - v1
    e2 = v3 - v1
    edge_1 = e1 * qd.rsqrt(e1.norm_sqr())
    edge_2 = e2 * qd.rsqrt(e2.norm_sqr())
    normal = edge_1.cross(edge_2)
    diff = v4 - v1
    return (normal.dot(diff) ** 2) < (gjk_info.SIMPLEX_MAX_DEGENERACY_SQ[None]) * normal.norm_sqr() * diff.norm_sqr()


@qd.func
def func_search_valid_simplex_vertex(
    i_ga: int,
    i_gb: int,
    i_wk: int,
    n_verts: int,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    simplex_mink: qd.types.matrix(4, 3),
    simplex_va: qd.types.vector(4, dtype=qd.i32),
    simplex_vb: qd.types.vector(4, dtype=qd.i32),
    gjk_state: GJKState,
    dyn_info: DynInfo,
    gjk_info: GJKInfo,
):
    """
    Search the vertex pairs of two discrete geometries for a valid simplex vertex (non-duplicate, non-degenerate).

    pos_a, quat_a, pos_b and quat_b are the thread-local poses of the two geometries. Returns the world positions of the
    two vertices, their positions in the local frame of their geometry, their vertex ids, the Minkowski point (first
    minus second world position), and RETURN_CODE.SUCCESS when a valid pair was found, RETURN_CODE.FAIL otherwise.
    """
    v_a = gs.qd_vec3(0.0, 0.0, 0.0)
    v_b = gs.qd_vec3(0.0, 0.0, 0.0)
    v_a_local = gs.qd_vec3(0.0, 0.0, 0.0)
    v_b_local = gs.qd_vec3(0.0, 0.0, 0.0)
    i_va = -1
    i_vb = -1
    mink = gs.qd_vec3(0.0, 0.0, 0.0)
    status = RETURN_CODE.FAIL

    geoms_n_verts = gs.qd_ivec2(0, 0)
    for i_side in range(2):
        i_g = i_ga if i_side == 0 else i_gb
        geoms_n_verts[i_side] = func_count_discrete_geom_vertices(i_g, dyn_info)

    n_cases = geoms_n_verts[0] * geoms_n_verts[1]
    for i_case_ in range(n_cases):
        i_case = (i_case_ + gjk_state.last_searched_simplex_vertex_idx[i_wk]) % n_cases
        i_va_ = i_case // geoms_n_verts[1]
        i_vb_ = i_case % geoms_n_verts[1]

        i_va = dyn_info.geoms.vert_start[i_ga] + i_va_
        i_vb = dyn_info.geoms.vert_start[i_gb] + i_vb_
        for i_side in range(2):
            i_g = i_ga if i_side == 0 else i_gb
            i_v_ = i_va_ if i_side == 0 else i_vb_
            pos = pos_a if i_side == 0 else pos_b
            quat = quat_a if i_side == 0 else quat_b
            v, v_local = func_get_discrete_geom_vertex(i_g, i_v_, pos, quat, dyn_info)
            if i_side == 0:
                v_a = v
                v_a_local = v_local
            else:
                v_b = v
                v_b_local = v_local
        mink = v_a - v_b

        # Check if the new vertex is valid
        if func_is_candidate_vertex_valid(i_va, i_vb, n_verts, mink, simplex_mink, simplex_va, simplex_vb, gjk_info):
            status = RETURN_CODE.SUCCESS
            # Update buffer
            gjk_state.last_searched_simplex_vertex_idx[i_wk] = (i_case + 1) % n_cases
            break

    return v_a, v_b, v_a_local, v_b_local, i_va, i_vb, mink, status


@qd.func
def func_count_discrete_geom_vertices(i_g: int, dyn_info: DynInfo):
    """
    Count the number of discrete vertices in the geometry.
    """
    i_v_start = dyn_info.geoms.vert_start[i_g]
    i_v_end = dyn_info.geoms.vert_end[i_g]
    n_verts = i_v_end - i_v_start
    return n_verts


@qd.func
def func_get_discrete_geom_vertex(
    i_g: int, i_v_: int, pos: qd.types.vector(3), quat: qd.types.vector(4), dyn_info: DynInfo
):
    """
    Get the discrete vertex of the geometry for the given index [i_v_], counted from the first vertex of the geom.
    """
    geom_type = dyn_info.geoms.type[i_g]

    # Get the vertex position in the local frame of the geometry.
    v_local = qd.Vector([0.0, 0.0, 0.0], dt=gs.qd_float)
    if geom_type == gs.GEOM_TYPE.BOX:
        # For consistency with _func_support_box in support_field.py, the box vertex positions are handled apart from
        # the general mesh.
        v_local = qd.Vector(
            [
                (1.0 if (i_v_ & 1 == 1) else -1.0) * dyn_info.geoms.data[i_g][0] * 0.5,
                (1.0 if (i_v_ & 2 == 2) else -1.0) * dyn_info.geoms.data[i_g][1] * 0.5,
                (1.0 if (i_v_ & 4 == 4) else -1.0) * dyn_info.geoms.data[i_g][2] * 0.5,
            ],
            dt=gs.qd_float,
        )
    elif geom_type == gs.GEOM_TYPE.MESH:
        i_v_start = dyn_info.geoms.vert_start[i_g]
        v_local = dyn_info.verts.init_pos[i_v_start + i_v_]

    # Transform the vertex position to the world frame using thread-local pos/quat
    v = gu.qd_transform_by_trans_quat(v_local, pos, quat)

    return v, v_local


@qd.func
def func_safe_gjk_triangle_info(
    vertex_1: qd.types.vector(3),
    vertex_2: qd.types.vector(3),
    vertex_3: qd.types.vector(3),
    apex_vertex: qd.types.vector(3),
):
    """
    Compute normal and signed distance of the triangle face on the simplex from the origin.

    The triangle is defined by [vertex_1], [vertex_2], and [vertex_3], and [apex_vertex] orients the triangle normal
    outward from the simplex. Thus, if the origin is inside the simplex in terms of this triangle, the signed distance
    will be positive.
    """
    # This normal is guaranteed to be non-zero because we build the simplex avoiding degenerate vertices.
    normal = (vertex_3 - vertex_1).cross(vertex_2 - vertex_1)
    normal = normal * qd.rsqrt(normal.norm_sqr())

    # Reorient the normal to point outward from the simplex
    if normal.dot(apex_vertex - vertex_1) > 0.0:
        normal = -normal

    # Compute the signed distance from the origin to the triangle plane
    sdist = normal.dot(vertex_1)

    return normal, sdist


@qd.func
def func_safe_gjk_support(
    i_ga: int,
    i_gb: int,
    i_wk: int,
    n_verts: int,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    dir: qd.types.vector(3),
    simplex_mink: qd.types.matrix(4, 3),
    simplex_va: qd.types.vector(4, dtype=qd.i32),
    simplex_vb: qd.types.vector(4, dtype=qd.i32),
    collider_state: ColliderState,
    gjk_state: GJKState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
):
    """
    Find support points on the two geoms using [dir] to use in func_safe_gjk.
    Uses thread-local pos/quat for both geometries.

    This is a more robust version of the support function that finds only one pair of support points, because this
    function perturbs the support direction to find the best support points that guarantee non-degenerate simplex
    in the GJK algorithm.

    The support count (number of candidate support vertices tied for the maximum dot product) is only evaluated once
    for the original direction (i_dir=0). For perturbed directions (i_dir=1..8), we skip the count and go straight to
    computing support points and checking simplex validity. This is critical for performance because the count check
    is ineffective for perturbed directions: the support field is discretized on a spherical grid, and an EPS-scale
    perturbation maps to the same grid cells, yielding the same count every time. The previous approach recomputed
    count for all 9 directions, wasting 8 evaluations that always returned > 1 for meshes with flat faces, without
    ever using the perturbed support points.

    Parameters:
    ----------
    dir: qd.types.vector(3)
        The unit direction in which to find the support points, from geom a to geom b.
    """
    EPS = rigid_info.EPS[None]

    v_a = gs.qd_vec3(0.0, 0.0, 0.0)
    v_b = gs.qd_vec3(0.0, 0.0, 0.0)
    v_a_local = gs.qd_vec3(0.0, 0.0, 0.0)
    v_b_local = gs.qd_vec3(0.0, 0.0, 0.0)
    i_va = gs.qd_int(-1)
    i_vb = gs.qd_int(-1)
    mink = v_a - v_b
    is_vertex_valid = False

    for i_dir in range(9):
        dir_offset = dir
        if i_dir > 0:
            i_dir_ = i_dir - 1
            dir_offset[0] += -(1.0 - 2.0 * (i_dir_ & 1)) * EPS
            dir_offset[1] += -(1.0 - 2.0 * (i_dir_ & 2)) * EPS
            dir_offset[2] += -(1.0 - 2.0 * (i_dir_ & 4)) * EPS

        # First order normalization based on Taylor series is accurate enough
        dir_perturbed = dir_offset * (2.0 - dir_offset.dot(dir))

        # Use the current direction to find the support points and whether either side had tied support vertices.
        is_support_tied = False
        for i_side in range(2):
            d = dir_perturbed if i_side == 0 else -dir_perturbed
            i_g = i_ga if i_side == 0 else i_gb
            pos = pos_a if i_side == 0 else pos_b
            quat = quat_a if i_side == 0 else quat_b

            v, v_local, i_v, is_side_tied = func_support_driver(
                i_g,
                i_wk,
                i_side,
                d,
                pos,
                quat,
                collider_state,
                gjk_state,
                dyn_info,
                gjk_info,
                support_field_info,
                rigid_config,
                collider_config,
                check_tie=True,
                shrink_sphere=False,
            )
            if i_side == 0:
                v_a = v
                v_a_local = v_local
                i_va = i_v
            else:
                v_b = v
                v_b_local = v_local
                i_vb = i_v
            if is_side_tied:
                is_support_tied = True

        mink = v_a - v_b
        is_vertex_valid = func_is_candidate_vertex_valid(
            i_va, i_vb, n_verts, mink, simplex_mink, simplex_va, simplex_vb, gjk_info
        )

        # Keep the unperturbed support whenever it is already valid or unique (perturbing a unique support by EPS
        # returns the same vertex). Only retry perturbed directions when a flat-face tie picked a duplicate or
        # degenerate vertex.
        if is_vertex_valid or (i_dir == 0 and not is_support_tied):
            break

    return v_a, v_b, v_a_local, v_b_local, i_va, i_vb, mink, is_vertex_valid
