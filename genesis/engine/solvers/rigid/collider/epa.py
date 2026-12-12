"""
Expanding Polytope Algorithm (EPA) for penetration depth computation.

This module contains the EPA algorithm implementation for computing exact
penetration depth and contact normals for intersecting convex geoms.
Includes both standard and numerically robust ("safe") variants.
"""

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import DynInfo, RigidInfo

from .constants import EPA_POLY_INIT_RETURN_CODE, RETURN_CODE
from .data import ColliderState, GJKInfo, GJKState
from .gjk_support import func_support
from .gjk_utils import (
    func_origin_tetra_intersection,
    func_point_triangle_intersection,
    func_project_origin_to_plane,
    func_ray_triangle_intersection,
    func_triangle_affine_coords,
)
from .support_field import SupportFieldInfo
from .utils import func_is_discrete_geoms


@qd.func
def func_epa(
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
):
    """
    EPA algorithm to find the exact penetration depth and contact normal using the simplex constructed by GJK.

    .. seealso::
    MuJoCo's original implementation:
    https://github.com/google-deepmind/mujoco/blob/7dc7a349c5ba2db2d3f8ab50a367d08e2f1afbbc/src/engine/engine_collision_gjk.c#L1331
    """
    depth_hi = gjk_info.FLOAT_MAX[None]
    depth_hi_sq = gjk_info.FLOAT_MAX_SQ[None]
    depth_lo = 0.0
    tolerance = gjk_info.TOLERANCE[None]

    # Index of the nearest face
    i_f_nearest = -1
    i_f_nearest_prev = -1

    is_discrete = func_is_discrete_geoms(i_ga, i_gb, dyn_info)
    if is_discrete:
        # If the geoms are discrete, we do not use tolerance.
        tolerance = gjk_info.FLOAT_MIN[None]

    max_iters = gjk_info.max_iters_epa[None]
    for _ in range(max_iters):
        i_f_nearest_prev = i_f_nearest

        # Find the polytope face with the smallest distance to the origin
        depth_lo_sq = gjk_info.FLOAT_MAX_SQ[None]

        for i_f_ in range(gjk_state.polytope.n_map_faces[i_wk]):
            i_f = gjk_state.polytope_map_faces_idx[i_f_, i_wk]
            face_dist_sq = gjk_state.polytope_faces.dist_sq[i_f, i_wk]

            if face_dist_sq < depth_lo_sq:
                depth_lo_sq = face_dist_sq
                i_f_nearest = i_f

        if depth_lo_sq > depth_hi_sq or i_f_nearest < 0:
            # Invalid face found, stop the algorithm (lower bound of depth is larger than upper bound)
            i_f_nearest = i_f_nearest_prev
            break

        if depth_lo_sq <= gjk_info.FLOAT_MIN_SQ[None]:
            # Invalid lower bound (0), stop the algorithm (origin is on the affine hull of face)
            break

        # Add to the polytope the support point v_added along the nearest face's normal
        depth_lo = qd.sqrt(depth_lo_sq)
        dir = gjk_state.polytope_faces.normal[i_f_nearest, i_wk]
        i_v_added = func_epa_support(
            i_ga,
            i_gb,
            i_wk,
            pos_a,
            quat_a,
            pos_b,
            quat_b,
            dir,
            depth_lo,
            collider_state,
            gjk_state,
            dyn_info,
            gjk_info,
            support_field_info,
            rigid_config,
            collider_config,
        )
        v_added = gjk_state.polytope_verts.mink[i_v_added, i_wk]

        # The upper bound of depth at this iteration
        depth_hi_k = v_added.dot(dir) / depth_lo
        if depth_hi_k < depth_hi:
            depth_hi = depth_hi_k
            depth_hi_sq = depth_hi**2

        # If the upper bound and lower bound are close enough, we can stop the algorithm
        if (depth_hi - depth_lo) < tolerance:
            break

        if is_discrete:
            is_repeated = False
            for i_v in range(gjk_state.polytope.n_verts[i_wk] - 1):
                if (
                    gjk_state.polytope_verts.vert_a_idx[i_v, i_wk]
                    == gjk_state.polytope_verts.vert_a_idx[i_v_added, i_wk]
                    and gjk_state.polytope_verts.vert_b_idx[i_v, i_wk]
                    == gjk_state.polytope_verts.vert_b_idx[i_v_added, i_wk]
                ):
                    # The vertex v_added is already in the polytope,
                    # so we do not need to add it again.
                    is_repeated = True
                    break
            if is_repeated:
                break

        # Compute horizon
        horizon_status = func_epa_horizon(i_wk, i_f_nearest, i_v_added, v_added, gjk_state, gjk_info, rounding_eps=0.0)

        if horizon_status:
            # There was an error in the horizon construction, so the horizon edge is not a closed loop.
            i_f_nearest = -1
            break

        if gjk_state.polytope.n_horizon_edges[i_wk] < 3:
            # Should not happen, because at least three edges should be in the horizon from one deleted face.
            i_f_nearest = -1
            break

        # Check if the memory space is enough for attaching new faces
        n_faces = gjk_state.polytope.n_faces[i_wk]
        n_edges = gjk_state.polytope.n_horizon_edges[i_wk]
        if n_faces + n_edges >= gjk_info.max_polytope_faces[None]:
            # If the polytope is full, we cannot insert new faces
            break

        # Attach the new faces
        for i_edge_ in range(n_edges):
            # Face id of the current face to attach
            i_f = n_faces + i_edge_
            # Face id of the next face to attach
            i_f_next = n_faces + (i_edge_ + 1) % n_edges

            horizon_entry = gjk_state.polytope_horizon_edges[i_edge_, i_wk]
            i_f_horizon = horizon_entry >> 2
            i_edge = horizon_entry & 3

            horizon_verts = gjk_state.polytope_faces.verts_idx[i_f_horizon, i_wk]
            i_v1 = (horizon_verts >> (i_edge << 3)) & 0xFF
            i_v2 = (horizon_verts >> (((i_edge + 1) % 3) << 3)) & 0xFF

            # Change the adjacent face index of the existing face
            adj_shift = i_edge * 10
            horizon_adj = gjk_state.polytope_faces.adj_idx[i_f_horizon, i_wk]
            gjk_state.polytope_faces.adj_idx[i_f_horizon, i_wk] = horizon_adj ^ (
                (((horizon_adj >> adj_shift) & 0x3FF) ^ i_f) << adj_shift
            )

            # Attach the new face.
            # If this if the first face, will be adjacent to the face that will be attached last.
            i_f_prev = i_f - 1 if (i_edge_ > 0) else n_faces + n_edges - 1

            dist_sq = func_attach_face_to_polytope(
                i_wk, i_v_added, i_v2, i_v1, i_f_next, i_f_horizon, i_f_prev, gjk_state, gjk_info
            )
            if dist_sq <= 0:
                # Unrecoverable numerical issue
                i_f_nearest = -1
                break

            if (dist_sq >= depth_lo_sq) and (dist_sq <= depth_hi_sq):
                # Store face in the map
                i_f_ = gjk_state.polytope.n_map_faces[i_wk]
                gjk_state.polytope_map_faces_idx[i_f_, i_wk] = i_f
                gjk_state.polytope_faces.map_idx[i_f, i_wk] = i_f_
                gjk_state.polytope.n_map_faces[i_wk] += 1

        # Clear the horizon data for the next iteration
        gjk_state.polytope.n_horizon_edges[i_wk] = 0

        if (gjk_state.polytope.n_map_faces[i_wk] == 0) or (i_f_nearest == -1):
            # No face candidate left
            break

    if i_f_nearest != -1:
        # Nearest face found
        dist_sq = gjk_state.polytope_faces.dist_sq[i_f_nearest, i_wk]
        func_epa_witness(i_wk, i_f_nearest, gjk_state)
        gjk_state.n_witnesses[i_wk] = 1
        gjk_state.distance[i_wk] = -qd.sqrt(dist_sq)
    else:
        # No face found, so the geoms are not colliding
        gjk_state.n_witnesses[i_wk] = 0
        gjk_state.distance[i_wk] = 0

    return i_f_nearest


@qd.func
def func_epa_witness(i_wk: int, i_f: int, gjk_state: GJKState):
    """
    Compute the witness points from the geometries for the face i_f of the polytope.
    """
    # Find the affine coordinates of the origin's projection on the face i_f
    verts = gjk_state.polytope_faces.verts_idx[i_f, i_wk]
    i_v1 = verts & 0xFF
    i_v2 = (verts >> 8) & 0xFF
    i_v3 = (verts >> 16) & 0xFF
    face_v1 = gjk_state.polytope_verts.mink[i_v1, i_wk]
    face_v2 = gjk_state.polytope_verts.mink[i_v2, i_wk]
    face_v3 = gjk_state.polytope_verts.mink[i_v3, i_wk]
    face_normal = gjk_state.polytope_faces.normal[i_f, i_wk]

    lambda_ = func_triangle_affine_coords(face_normal, face_v1, face_v2, face_v3)

    # Point on geom a
    v1_a = gjk_state.polytope_verts.pos_a[i_v1, i_wk]
    v2_a = gjk_state.polytope_verts.pos_a[i_v2, i_wk]
    v3_a = gjk_state.polytope_verts.pos_a[i_v3, i_wk]
    witness_a = v1_a * lambda_[0] + v2_a * lambda_[1] + v3_a * lambda_[2]

    # Point on geom b
    v1_b = gjk_state.polytope_verts.pos_b[i_v1, i_wk]
    v2_b = gjk_state.polytope_verts.pos_b[i_v2, i_wk]
    v3_b = gjk_state.polytope_verts.pos_b[i_v3, i_wk]
    witness_b = v1_b * lambda_[0] + v2_b * lambda_[1] + v3_b * lambda_[2]

    gjk_state.witness.point_a[0, i_wk] = witness_a
    gjk_state.witness.point_b[0, i_wk] = witness_b


@qd.func
def func_epa_horizon(
    i_wk: int,
    i_f_nearest: int,
    i_v_added: int,
    v_added: qd.types.vector(3),
    gjk_state: GJKState,
    gjk_info: GJKInfo,
    rounding_eps: float,
):
    """
    Compute the horizon, which represents the area of the polytope that is visible from the added vertex, and thus
    should be deleted for the expansion of the polytope.

    'i_v_added' is the vertex added to the polytope, 'v_added' its Minkowski point, and 'rounding_eps' the relative
    rounding of floating-point values. A face that leaves on the horizon an edge forming with the added vertex a
    triangle flat up to the rounding of its vertices also counts as visible: the added vertex lies on its plane, and
    the face attached to that edge would have no orientation. Zero keeps the strict visibility test.
    """
    v_added_support_norm_sq = gs.qd_float(0.0)
    flat_tol_factor = gs.qd_float(0.0)
    if rounding_eps > 0.0:
        v_added_support_norm_sq = gjk_state.polytope_verts_support_norm_sq[i_v_added, i_wk]
        flat_tol_factor = 48.0 * rounding_eps * rounding_eps

    # Initialize the stack by inserting the nearest face, packed as (face_idx << 2) | edge_idx
    gjk_state.polytope_horizon_stack[0, i_wk] = i_f_nearest << 2
    n_stack = 1
    n_horizon_edges = 0
    is_first = True

    while n_stack > 0:
        # Pop the top face from the stack
        n_stack -= 1
        entry = gjk_state.polytope_horizon_stack[n_stack, i_wk]
        i_f = entry >> 2
        i_edge = entry & 3

        # If the face is already deleted, skip it before reading its geometry
        i_f_map = gjk_state.polytope_faces.map_idx[i_f, i_wk]
        if (not is_first) and (i_f_map == -2):
            continue

        verts = gjk_state.polytope_faces.verts_idx[i_f, i_wk]

        # The first face is always considered visible. For any other face, check visibility:
        # 1. The face normal should point towards the added vertex
        # 2. The added vertex should be on the other side of the face to the origin
        is_visible = True
        if not is_first:
            i_v0 = verts & 0xFF
            v = gjk_state.polytope_verts.mink[i_v0, i_wk]
            is_visible = gjk_state.polytope_faces.normal[i_f, i_wk].dot(v_added - v) > gjk_info.FLOAT_MIN[None]
            if rounding_eps > 0.0 and not is_visible:
                # Every vertex of the polytope is the difference of the support points of both geoms, which rounds with
                # their magnitude. The cross product of two edges from v_added is exact up to the sum of the lengths of
                # the edges times the rounding of the three vertices, doubled to cover the rounding of the products. Both
                # sides are compared squared, the sums of norms bounded by their sums of squares as
                # (a + b)^2 <= 2 (a^2 + b^2) and (sum of 6 norms)^2 <= 6 (sum of their squares), which widens the bound
                # by at most root twelve.
                i_v1 = (verts >> (i_edge << 3)) & 0xFF
                i_v2 = (verts >> (((i_edge + 1) % 3) << 3)) & 0xFF
                edge_1 = gjk_state.polytope_verts.mink[i_v1, i_wk] - v_added
                edge_2 = gjk_state.polytope_verts.mink[i_v2, i_wk] - v_added
                supports_norm_sq = (
                    v_added_support_norm_sq
                    + gjk_state.polytope_verts_support_norm_sq[i_v1, i_wk]
                    + gjk_state.polytope_verts_support_norm_sq[i_v2, i_wk]
                )
                edges_norm_sq = edge_1.norm_sqr() + edge_2.norm_sqr()
                if edge_1.cross(edge_2).norm_sqr() <= flat_tol_factor * edges_norm_sq * supports_norm_sq:
                    is_visible = True

        if is_visible:
            # If visible, delete the face from the polytope
            func_delete_face_from_polytope(i_wk, i_f, i_f_map, gjk_state)

            # Add the other two or three edges of the face to the stack.
            # The order is important to form a closed loop.
            adj = gjk_state.polytope_faces.adj_idx[i_f, i_wk]
            for j_edge_ in range(0 if is_first else 1, 3):
                j_edge = (i_edge + j_edge_) % 3
                i_f_adj = (adj >> (j_edge * 10)) & 0x3FF
                if gjk_state.polytope_faces.map_idx[i_f_adj, i_wk] != -2:
                    # Get the related edge id from the adjacent face. Since adjacent faces have different
                    # orientations, we need to use the ending vertex of the edge.
                    j_v2 = (verts >> (((j_edge + 1) % 3) << 3)) & 0xFF
                    i_edge_adj = func_get_edge_idx(i_wk, i_f_adj, j_v2, gjk_state)

                    gjk_state.polytope_horizon_stack[n_stack, i_wk] = (i_f_adj << 2) | i_edge_adj
                    n_stack += 1
        else:
            # If not visible, add the edge to the horizon.
            gjk_state.polytope_horizon_edges[n_horizon_edges, i_wk] = entry
            n_horizon_edges += 1

        is_first = False

    gjk_state.polytope.n_horizon_edges[i_wk] = n_horizon_edges
    return RETURN_CODE.SUCCESS


@qd.func
def func_get_edge_idx(i_wk: int, i_f: int, i_v: int, gjk_state: GJKState):
    """
    Get the edge index from the face, starting from the vertex i_v.

    If the face is comprised of [v1, v2, v3], the edges are: [v1, v2], [v2, v3], [v3, v1].
    Therefore, if i_v was v1, the edge index is 0, and if i_v was v2, the edge index is 1.
    """
    verts = gjk_state.polytope_faces.verts_idx[i_f, i_wk]
    i_edge = gs.qd_int(2)
    if (verts & 0xFF) == i_v:
        i_edge = 0
    elif ((verts >> 8) & 0xFF) == i_v:
        i_edge = 1
    return i_edge


@qd.func
def func_delete_face_from_polytope(i_wk: int, i_f: int, i_f_map: int, gjk_state: GJKState):
    """
    Delete the face from the polytope.
    """
    if i_f_map >= 0:
        n_map_faces = gjk_state.polytope.n_map_faces[i_wk] - 1
        i_f_last = gjk_state.polytope_map_faces_idx[n_map_faces, i_wk]
        # Make the map to point to the last face
        gjk_state.polytope_map_faces_idx[i_f_map, i_wk] = i_f_last
        # Change map index of the last face
        gjk_state.polytope_faces.map_idx[i_f_last, i_wk] = i_f_map

        # Decrease the number of faces in the polytope
        gjk_state.polytope.n_map_faces[i_wk] = n_map_faces

    # Mark the face as deleted
    gjk_state.polytope_faces.map_idx[i_f, i_wk] = -2


@qd.func
def func_epa_insert_vertex_to_polytope(
    i_wk: int,
    i_va: int,
    i_vb: int,
    v_a: qd.types.vector(3),
    v_b: qd.types.vector(3),
    v_a_local: qd.types.vector(3),
    v_b_local: qd.types.vector(3),
    mink: qd.types.vector(3),
    gjk_state: GJKState,
):
    """
    Copy vertex information into the polytope.
    """
    i_v = gjk_state.polytope.n_verts[i_wk]
    gjk_state.polytope_verts.pos_a[i_v, i_wk] = v_a
    gjk_state.polytope_verts.pos_b[i_v, i_wk] = v_b
    gjk_state.polytope_verts.local_pos_a[i_v, i_wk] = v_a_local
    gjk_state.polytope_verts.local_pos_b[i_v, i_wk] = v_b_local
    gjk_state.polytope_verts.vert_a_idx[i_v, i_wk] = i_va
    gjk_state.polytope_verts.vert_b_idx[i_v, i_wk] = i_vb
    gjk_state.polytope_verts.mink[i_v, i_wk] = mink
    gjk_state.polytope_verts_support_norm_sq[i_v, i_wk] = v_a.norm_sqr() + v_b.norm_sqr()
    gjk_state.polytope.n_verts[i_wk] = i_v + 1
    return i_v


@qd.func
def func_epa_init_polytope_2d(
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
):
    """
    Create the polytope for EPA from a 1-simplex (line segment).

    Returns
    -------
    int
        0 when successful, or a status indicating an error.
    """
    status = EPA_POLY_INIT_RETURN_CODE.SUCCESS

    # Get the simplex vertices
    v1 = gjk_state.simplex_verts.mink[0, i_wk]
    v2 = gjk_state.simplex_verts.mink[1, i_wk]
    diff = v2 - v1

    # Find the element in [diff] with the smallest magnitude, because it will give us the largest cross product
    diff_abs_min = qd.abs(diff[0])
    i_axis = 0
    for i in qd.static(range(1, 3)):
        diff_abs = qd.abs(diff[i])
        if diff_abs < diff_abs_min:
            diff_abs_min = diff_abs
            i_axis = i

    # Cross product with the found axis, then rotate it by 120 degrees around the axis [diff] to get three more
    # points spaced 120 degrees apart
    rotmat = gu.qd_rotvec_to_R(diff * qd.math.radians(120.0))
    axis = gs.qd_vec3(0.0, 0.0, 0.0)
    axis[i_axis] = 1.0

    d1 = axis.cross(diff)
    d2 = rotmat @ d1
    d3 = rotmat @ d2

    # Insert the first two vertices into the polytope
    verts_idx = qd.Vector([0, 0, 0, 0, 0], dt=qd.i32)
    for i_s in range(2):
        verts_idx[i_s] = func_epa_insert_vertex_to_polytope(
            i_wk,
            gjk_state.simplex_verts.vert_a_idx[i_s, i_wk],
            gjk_state.simplex_verts.vert_b_idx[i_s, i_wk],
            gjk_state.simplex_verts.pos_a[i_s, i_wk],
            gjk_state.simplex_verts.pos_b[i_s, i_wk],
            gjk_state.simplex_verts.local_pos_a[i_s, i_wk],
            gjk_state.simplex_verts.local_pos_b[i_s, i_wk],
            gjk_state.simplex_verts.mink[i_s, i_wk],
            gjk_state,
        )

    # Find three more vertices using [d1, d2, d3] as support vectors, and insert them into the polytope
    for i_dir in range(3):
        d = d1
        if i_dir == 1:
            d = d2
        elif i_dir == 2:
            d = d3
        d_norm = d.norm()
        verts_idx[i_dir + 2] = func_epa_support(
            i_ga,
            i_gb,
            i_wk,
            pos_a,
            quat_a,
            pos_b,
            quat_b,
            d,
            d_norm,
            collider_state,
            gjk_state,
            dyn_info,
            gjk_info,
            support_field_info,
            rigid_config,
            collider_config,
        )

    v3 = gjk_state.polytope_verts.mink[verts_idx[2], i_wk]
    v4 = gjk_state.polytope_verts.mink[verts_idx[3], i_wk]
    v5 = gjk_state.polytope_verts.mink[verts_idx[4], i_wk]

    # Build hexahedron (6 faces) from the five vertices.
    # * This hexahedron would have line [v1, v2] as the central axis, and the other three vertices would be on the
    # sides of the hexahedron, as they are spaced 120 degrees apart.
    # * We already know the face and adjacent face indices in building this.
    # * While building the hexahedron by attaching faces, if the face is very close to the origin, we replace the
    # 1-simplex with the 2-simplex, and restart from it.
    for i_f in range(6):
        # Vertex indices for the faces in the hexahedron
        i_v1, i_v2, i_v3 = verts_idx[0], verts_idx[2], verts_idx[3]
        # Adjacent face indices for the faces in the hexahedron
        i_f_adj1, i_f_adj2, i_f_adj3 = 1, 3, 2
        if i_f == 1:
            i_v1, i_v2, i_v3 = verts_idx[0], verts_idx[4], verts_idx[2]
            i_f_adj1, i_f_adj2, i_f_adj3 = 2, 4, 0
        elif i_f == 2:
            i_v1, i_v2, i_v3 = verts_idx[0], verts_idx[3], verts_idx[4]
            i_f_adj1, i_f_adj2, i_f_adj3 = 0, 5, 1
        elif i_f == 3:
            i_v1, i_v2, i_v3 = verts_idx[1], verts_idx[3], verts_idx[2]
            i_f_adj1, i_f_adj2, i_f_adj3 = 5, 0, 4
        elif i_f == 4:
            i_v1, i_v2, i_v3 = verts_idx[1], verts_idx[2], verts_idx[4]
            i_f_adj1, i_f_adj2, i_f_adj3 = 3, 1, 5
        elif i_f == 5:
            i_v1, i_v2, i_v3 = verts_idx[1], verts_idx[4], verts_idx[3]
            i_f_adj1, i_f_adj2, i_f_adj3 = 4, 2, 3

        if (
            func_attach_face_to_polytope(i_wk, i_v1, i_v2, i_v3, i_f_adj1, i_f_adj2, i_f_adj3, gjk_state, gjk_info)
            < gjk_info.FLOAT_MIN_SQ[None]
        ):
            func_replace_simplex_3(i_wk, i_v1, i_v2, i_v3, gjk_state)
            status = EPA_POLY_INIT_RETURN_CODE.P2_FALLBACK3
            break

    if status == RETURN_CODE.SUCCESS:
        if not func_ray_triangle_intersection(v1, v2, v3, v4, v5):
            # The hexahedron should be convex by definition, but somehow if it is not, we return non-convex status
            status = EPA_POLY_INIT_RETURN_CODE.P2_NONCONVEX

    if status == RETURN_CODE.SUCCESS:
        # Initialize face map
        for i_f in qd.static(range(6)):
            gjk_state.polytope_map_faces_idx[i_f, i_wk] = i_f
            gjk_state.polytope_faces.map_idx[i_f, i_wk] = i_f
        gjk_state.polytope.n_map_faces[i_wk] = 6

    return status


@qd.func
def func_epa_init_polytope_3d(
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
):
    """
    Create the polytope for EPA from a 2-simplex (triangle).

    Returns
    -------
    int
        0 when successful, or a status indicating an error.
    """
    status = EPA_POLY_INIT_RETURN_CODE.SUCCESS

    # Get the simplex vertices
    v1 = gjk_state.simplex_verts.mink[0, i_wk]
    v2 = gjk_state.simplex_verts.mink[1, i_wk]
    v3 = gjk_state.simplex_verts.mink[2, i_wk]

    # Get normal; if it is zero, we cannot proceed
    normal = (v2 - v1).cross(v3 - v1)
    normal_norm = normal.norm()
    if normal_norm < gjk_info.FLOAT_MIN[None]:
        status = EPA_POLY_INIT_RETURN_CODE.P3_BAD_NORMAL
    normal_neg = -normal

    # Save vertices in the polytope
    verts_idx = qd.Vector([0, 0, 0, 0, 0], dt=qd.i32)
    for i_s in range(3):
        verts_idx[i_s] = func_epa_insert_vertex_to_polytope(
            i_wk,
            gjk_state.simplex_verts.vert_a_idx[i_s, i_wk],
            gjk_state.simplex_verts.vert_b_idx[i_s, i_wk],
            gjk_state.simplex_verts.pos_a[i_s, i_wk],
            gjk_state.simplex_verts.pos_b[i_s, i_wk],
            gjk_state.simplex_verts.local_pos_a[i_s, i_wk],
            gjk_state.simplex_verts.local_pos_b[i_s, i_wk],
            gjk_state.simplex_verts.mink[i_s, i_wk],
            gjk_state,
        )

    # Find the fourth and fifth vertices using the normal
    # as the support vector. We form a hexahedron (6 faces)
    # with these five vertices.
    for i_dir in range(2):
        dir = normal if i_dir == 0 else normal_neg
        verts_idx[i_dir + 3] = func_epa_support(
            i_ga,
            i_gb,
            i_wk,
            pos_a,
            quat_a,
            pos_b,
            quat_b,
            dir,
            normal_norm,
            collider_state,
            gjk_state,
            dyn_info,
            gjk_info,
            support_field_info,
            rigid_config,
            collider_config,
        )
    v4 = gjk_state.polytope_verts.mink[verts_idx[3], i_wk]
    v5 = gjk_state.polytope_verts.mink[verts_idx[4], i_wk]

    # Check if v4 or v5 located inside the triangle.
    # If so, we do not proceed anymore.
    for i_tet in range(2):
        v = v4 if i_tet == 0 else v5
        if func_point_triangle_intersection(v, v1, v2, v3, gjk_info):
            status = EPA_POLY_INIT_RETURN_CODE.P3_INVALID_V4 if i_tet == 0 else EPA_POLY_INIT_RETURN_CODE.P3_INVALID_V5
            break

    if status == EPA_POLY_INIT_RETURN_CODE.SUCCESS:
        # If origin does not lie inside the triangle, we need to
        # check if the hexahedron contains the origin.

        tets_has_origin = gs.qd_ivec2(0, 0)
        for i_tet in range(2):
            v = v4 if i_tet == 0 else v5
            tets_has_origin[i_tet] = 1 if func_origin_tetra_intersection(v1, v2, v3, v) == RETURN_CODE.SUCCESS else 0

        # @TODO: It's possible for GJK to return a triangle with origin not contained in it but within tolerance
        # from it. In that case, the hexahedron could possibly be constructed that does ont contain the origin, but
        # there is penetration depth.
        # The check only runs when GJK reported a positive separation: a reported penetration means the origin is
        # enclosed up to rounding, where the containment test is not trustworthy.
        if (
            gjk_state.distance[i_wk] > 10 * gjk_info.FLOAT_MIN[None]
            and (not tets_has_origin[0])
            and (not tets_has_origin[1])
        ):
            status = EPA_POLY_INIT_RETURN_CODE.P3_MISSING_ORIGIN
        else:
            # Build hexahedron (6 faces) from the five vertices.
            for i_f in range(6):
                # Vertex indices for the faces in the hexahedron
                i_v1, i_v2, i_v3 = verts_idx[3], verts_idx[0], verts_idx[1]
                # Adjacent face indices for the faces in the hexahedron
                i_f_adj1, i_f_adj2, i_f_adj3 = 1, 3, 2
                if i_f == 1:
                    i_v1, i_v2, i_v3 = verts_idx[3], verts_idx[2], verts_idx[0]
                    i_f_adj1, i_f_adj2, i_f_adj3 = 2, 4, 0
                elif i_f == 2:
                    i_v1, i_v2, i_v3 = verts_idx[3], verts_idx[1], verts_idx[2]
                    i_f_adj1, i_f_adj2, i_f_adj3 = 0, 5, 1
                elif i_f == 3:
                    i_v1, i_v2, i_v3 = verts_idx[4], verts_idx[1], verts_idx[0]
                    i_f_adj1, i_f_adj2, i_f_adj3 = 5, 0, 4
                elif i_f == 4:
                    i_v1, i_v2, i_v3 = verts_idx[4], verts_idx[0], verts_idx[2]
                    i_f_adj1, i_f_adj2, i_f_adj3 = 3, 1, 5
                elif i_f == 5:
                    i_v1, i_v2, i_v3 = verts_idx[4], verts_idx[2], verts_idx[1]
                    i_f_adj1, i_f_adj2, i_f_adj3 = 4, 2, 3

                dist_sq = func_attach_face_to_polytope(
                    i_wk, i_v1, i_v2, i_v3, i_f_adj1, i_f_adj2, i_f_adj3, gjk_state, gjk_info
                )
                if dist_sq < gjk_info.FLOAT_MIN_SQ[None]:
                    status = EPA_POLY_INIT_RETURN_CODE.P3_ORIGIN_ON_FACE
                    break

    if status == EPA_POLY_INIT_RETURN_CODE.SUCCESS:
        # Initialize face map
        for i_f in qd.static(range(6)):
            gjk_state.polytope_map_faces_idx[i_f, i_wk] = i_f
            gjk_state.polytope_faces.map_idx[i_f, i_wk] = i_f
        gjk_state.polytope.n_map_faces[i_wk] = 6

    return status


@qd.func
def func_epa_init_polytope_4d(i_wk: int, gjk_state: GJKState, gjk_info: GJKInfo):
    """
    Create the polytope for EPA from a 3-simplex (tetrahedron).

    Returns
    -------
    int
        0 when successful, or a status indicating an error.
    """
    status = EPA_POLY_INIT_RETURN_CODE.SUCCESS

    # Insert simplex vertices into the polytope
    verts_idx = qd.Vector([0, 0, 0, 0], dt=qd.i32)
    for i_s in range(4):
        verts_idx[i_s] = func_epa_insert_vertex_to_polytope(
            i_wk,
            gjk_state.simplex_verts.vert_a_idx[i_s, i_wk],
            gjk_state.simplex_verts.vert_b_idx[i_s, i_wk],
            gjk_state.simplex_verts.pos_a[i_s, i_wk],
            gjk_state.simplex_verts.pos_b[i_s, i_wk],
            gjk_state.simplex_verts.local_pos_a[i_s, i_wk],
            gjk_state.simplex_verts.local_pos_b[i_s, i_wk],
            gjk_state.simplex_verts.mink[i_s, i_wk],
            gjk_state,
        )

    # If origin is on any face of the tetrahedron, replace the simplex with a 2-simplex (triangle)
    dist_sq_min = gjk_info.FLOAT_MAX[None]
    i_v1_min, i_v2_min, i_v3_min = verts_idx[0], verts_idx[1], verts_idx[2]
    for i_f in range(4):
        # Vertex indices for the faces in the tetrahedron
        i_v1, i_v2, i_v3 = verts_idx[0], verts_idx[1], verts_idx[2]
        # Adjacent face indices for the faces in the tetrahedron
        i_f_adj1, i_f_adj2, i_f_adj3 = 1, 3, 2
        if i_f == 1:
            i_v1, i_v2, i_v3 = verts_idx[0], verts_idx[3], verts_idx[1]
            i_f_adj1, i_f_adj2, i_f_adj3 = 2, 3, 0
        elif i_f == 2:
            i_v1, i_v2, i_v3 = verts_idx[0], verts_idx[2], verts_idx[3]
            i_f_adj1, i_f_adj2, i_f_adj3 = 0, 3, 1
        elif i_f == 3:
            i_v1, i_v2, i_v3 = verts_idx[3], verts_idx[2], verts_idx[1]
            i_f_adj1, i_f_adj2, i_f_adj3 = 2, 0, 1

        dist_sq = func_attach_face_to_polytope(
            i_wk, i_v1, i_v2, i_v3, i_f_adj1, i_f_adj2, i_f_adj3, gjk_state, gjk_info
        )
        if dist_sq < dist_sq_min:
            dist_sq_min = dist_sq
            i_v1_min, i_v2_min, i_v3_min = i_v1, i_v2, i_v3

        if dist_sq < gjk_info.FLOAT_MIN_SQ[None]:
            func_replace_simplex_3(i_wk, i_v1, i_v2, i_v3, gjk_state)
            status = EPA_POLY_INIT_RETURN_CODE.P4_FALLBACK3
            break

    if status == EPA_POLY_INIT_RETURN_CODE.SUCCESS:
        if (
            func_origin_tetra_intersection(
                gjk_state.polytope_verts.mink[verts_idx[0], i_wk],
                gjk_state.polytope_verts.mink[verts_idx[1], i_wk],
                gjk_state.polytope_verts.mink[verts_idx[2], i_wk],
                gjk_state.polytope_verts.mink[verts_idx[3], i_wk],
            )
            == RETURN_CODE.FAIL
        ):
            # A flat contact terminates GJK with a nearly degenerate tetrahedron, on which this strict test flips
            # with rounding, differing across backends and kernels at single precision. Aborting would silently drop
            # a genuine contact, so rebuild from the face nearest the origin through the 2-simplex initialization,
            # which grants deep contacts its own leniency and still rejects a genuinely invalid state. The polytope
            # built above is reset alongside (see func_replace_simplex_3), so that rebuild starts from empty.
            func_replace_simplex_3(i_wk, i_v1_min, i_v2_min, i_v3_min, gjk_state)
            status = EPA_POLY_INIT_RETURN_CODE.P4_FALLBACK3

    if status == EPA_POLY_INIT_RETURN_CODE.SUCCESS:
        # Initialize face map
        for i_f in qd.static(range(4)):
            gjk_state.polytope_map_faces_idx[i_f, i_wk] = i_f
            gjk_state.polytope_faces.map_idx[i_f, i_wk] = i_f
        gjk_state.polytope.n_map_faces[i_wk] = 4

    return status


@qd.func
def func_epa_support(
    i_ga: int,
    i_gb: int,
    i_wk: int,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    dir: qd.types.vector(3),
    dir_norm: float,
    collider_state: ColliderState,
    gjk_state: GJKState,
    dyn_info: DynInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
):
    """
    Find support points on the two geoms using [dir] and insert them into the polytope.

    Parameters
    ----------
    dir: qd.types.vector(3)
        Vector from geom a to geom b.
    """
    d = gs.qd_vec3(1, 0, 0)
    if dir_norm > gjk_info.FLOAT_MIN[None]:
        d = dir / dir_norm

    v_a, v_b, v_a_local, v_b_local, i_va, i_vb, mink = func_support(
        i_ga,
        i_gb,
        i_wk,
        d,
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

    # Insert the support points into the polytope
    i_v = func_epa_insert_vertex_to_polytope(i_wk, i_va, i_vb, v_a, v_b, v_a_local, v_b_local, mink, gjk_state)

    return i_v


@qd.func
def func_attach_face_to_polytope(
    i_wk: int,
    i_v1: int,
    i_v2: int,
    i_v3: int,
    i_f_adj1: int,
    i_f_adj2: int,
    i_f_adj3: int,
    gjk_state: GJKState,
    gjk_info: GJKInfo,
):
    """
    Attach a face to the polytope.

    [i_v1, i_v2, i_v3] are the vertices of the face, [i_f_adj1, i_f_adj2, i_f_adj3] are the adjacent faces.

    Returns
    -------
    float
        Squared distance of the face to the origin.
    """
    dist_sq = 0.0

    i_f = gjk_state.polytope.n_faces[i_wk]
    gjk_state.polytope_faces.verts_idx[i_f, i_wk] = i_v1 | (i_v2 << 8) | (i_v3 << 16)
    gjk_state.polytope_faces.adj_idx[i_f, i_wk] = i_f_adj1 | (i_f_adj2 << 10) | (i_f_adj3 << 20)
    gjk_state.polytope.n_faces[i_wk] = i_f + 1

    # Compute the squared distance of the face to the origin
    normal, status = func_project_origin_to_plane(
        gjk_state.polytope_verts.mink[i_v3, i_wk],
        gjk_state.polytope_verts.mink[i_v2, i_wk],
        gjk_state.polytope_verts.mink[i_v1, i_wk],
        gjk_info,
    )
    gjk_state.polytope_faces.normal[i_f, i_wk] = normal
    if status == RETURN_CODE.SUCCESS:
        dist_sq = normal.dot(normal)
        gjk_state.polytope_faces.dist_sq[i_f, i_wk] = dist_sq
        gjk_state.polytope_faces.map_idx[i_f, i_wk] = -1  # No map index yet

    return dist_sq


@qd.func
def func_replace_simplex_3(i_wk: int, i_v1: int, i_v2: int, i_v3: int, gjk_state: GJKState):
    """
    Replace the simplex with a 2-simplex (triangle) from polytope vertices, and reset the polytope so that a
    subsequent polytope initialization rebuilds it from empty.

    Parameters
    ----------
    i_v1, i_v2, i_v3: int
        Indices of the vertices in the polytope that will be used to form the triangle.
    """
    gjk_state.simplex.n_verts[i_wk] = 3
    for i_s in qd.static(range(3)):
        i_v = i_v1
        if i_s == 1:
            i_v = i_v2
        elif i_s == 2:
            i_v = i_v3
        gjk_state.simplex_verts.pos_a[i_s, i_wk] = gjk_state.polytope_verts.pos_a[i_v, i_wk]
        gjk_state.simplex_verts.pos_b[i_s, i_wk] = gjk_state.polytope_verts.pos_b[i_v, i_wk]
        gjk_state.simplex_verts.local_pos_a[i_s, i_wk] = gjk_state.polytope_verts.local_pos_a[i_v, i_wk]
        gjk_state.simplex_verts.local_pos_b[i_s, i_wk] = gjk_state.polytope_verts.local_pos_b[i_v, i_wk]
        gjk_state.simplex_verts.vert_a_idx[i_s, i_wk] = gjk_state.polytope_verts.vert_a_idx[i_v, i_wk]
        gjk_state.simplex_verts.vert_b_idx[i_s, i_wk] = gjk_state.polytope_verts.vert_b_idx[i_v, i_wk]
        gjk_state.simplex_verts.mink[i_s, i_wk] = gjk_state.polytope_verts.mink[i_v, i_wk]

    # Reset polytope
    gjk_state.polytope.n_verts[i_wk] = 0
    gjk_state.polytope.n_faces[i_wk] = 0
    gjk_state.polytope.n_map_faces[i_wk] = 0


@qd.func
def func_safe_epa(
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
    Safe EPA algorithm to find the exact penetration depth and contact normal using the simplex constructed by GJK.

    This implementation is more robust than the one based on MuJoCo's implementation for the following reasons:
    1) It guarantees that the lower bound of the depth is always smaller than the upper bound, within the tolerance.
    2) This is because we acknowledge that polytope face normal could be unstable when the face is degenerate. Even
    in that case, we can robustly estimate the lower bound of the depth, which gives us more robust results.
    3) In determining the normal direction of a polytope face, we use origin and the polytope vertices altogether
    to get a more stable normal direction, rather than just the origin.
    """
    depth_hi = gjk_info.FLOAT_MAX[None]
    depth_hi_sq = gjk_info.FLOAT_MAX_SQ[None]
    depth_lo = gs.qd_float(0.0)
    tolerance = gjk_info.TOLERANCE[None]

    # Index of the nearest face
    i_f_nearest = gs.qd_int(-1)
    i_f_nearest_prev = gs.qd_int(-1)

    is_discrete = func_is_discrete_geoms(i_ga, i_gb, dyn_info)
    if is_discrete:
        # If the geoms are discrete, we do not use tolerance.
        tolerance = rigid_info.EPS[None]

    max_iters = gjk_info.max_iters_epa[None]
    for _ in range(max_iters):
        i_f_nearest_prev = i_f_nearest

        # Find the polytope face with the smallest distance to the origin
        depth_lo_sq = gjk_info.FLOAT_MAX_SQ[None]

        for i_f_ in range(gjk_state.polytope.n_map_faces[i_wk]):
            i_f = gjk_state.polytope_map_faces_idx[i_f_, i_wk]
            face_dist_sq = gjk_state.polytope_faces.dist_sq[i_f, i_wk]

            if face_dist_sq < depth_lo_sq:
                depth_lo_sq = face_dist_sq
                i_f_nearest = i_f

        # A nearest face past the upper bound by less than the tolerance has converged, the rounding of both bounds
        # allowing it. A face farther than that is invalid, which leaves the previous nearest face.
        if i_f_nearest != -1 and depth_lo_sq > depth_hi_sq and qd.sqrt(depth_lo_sq) - depth_hi < tolerance:
            break
        if depth_lo_sq > depth_hi_sq or i_f_nearest == -1:
            i_f_nearest = i_f_nearest_prev
            break

        # Add to the polytope the support point v_added along the nearest face's normal
        depth_lo = qd.sqrt(depth_lo_sq)
        dir = gjk_state.polytope_faces.normal[i_f_nearest, i_wk]
        i_v_added = func_epa_support(
            i_ga,
            i_gb,
            i_wk,
            pos_a,
            quat_a,
            pos_b,
            quat_b,
            dir,
            1.0,
            collider_state,
            gjk_state,
            dyn_info,
            gjk_info,
            support_field_info,
            rigid_config,
            collider_config,
        )
        v_added = gjk_state.polytope_verts.mink[i_v_added, i_wk]

        # The upper bound of depth at this iteration
        depth_hi_k = v_added.dot(dir)
        if depth_hi_k < depth_hi:
            depth_hi = depth_hi_k
            depth_hi_sq = depth_hi**2

        # The nearest face has converged once its own support point lies on its plane, up to the tolerance or to the
        # rounding of the support, the difference of the world support points of both geoms, which rounds with their
        # magnitude: expanding the polytope by that point would attach faces too thin to be oriented, which aborts it.
        # The best upper bound, which may come from another direction, gives the depth once the nearest face reaches
        # it, while that face may still lie on an unexpanded side of the polytope, its normal far from the direction
        # of the depth or even opposite to it.
        supports_norm = (
            gjk_state.polytope_verts.pos_a[i_v_added, i_wk].norm()
            + gjk_state.polytope_verts.pos_b[i_v_added, i_wk].norm()
        )
        if (depth_hi_k - depth_lo) < qd.max(tolerance, rigid_info.EPS[None] * supports_norm):
            break

        if is_discrete:
            is_repeated = False
            i_va_added = gjk_state.polytope_verts.vert_a_idx[i_v_added, i_wk]
            i_vb_added = gjk_state.polytope_verts.vert_b_idx[i_v_added, i_wk]
            for i_v in range(gjk_state.polytope.n_verts[i_wk] - 1):
                if (
                    gjk_state.polytope_verts.vert_a_idx[i_v, i_wk] == i_va_added
                    and gjk_state.polytope_verts.vert_b_idx[i_v, i_wk] == i_vb_added
                ):
                    # The vertex v_added is already in the polytope, so we do not need to add it again.
                    is_repeated = True
                    break
            if is_repeated:
                break

        # Compute horizon
        horizon_status = func_epa_horizon(
            i_wk, i_f_nearest, i_v_added, v_added, gjk_state, gjk_info, rounding_eps=rigid_info.EPS[None]
        )

        if horizon_status:
            # There was an error in the horizon construction, so the horizon edge is not a closed loop.
            i_f_nearest = -1
            break

        if gjk_state.polytope.n_horizon_edges[i_wk] < 3:
            # Should not happen, because at least three edges should be in the horizon from one deleted face.
            i_f_nearest = -1
            break

        # Check if the memory space is enough for attaching new faces
        n_faces = gjk_state.polytope.n_faces[i_wk]
        n_edges = gjk_state.polytope.n_horizon_edges[i_wk]
        if n_faces + n_edges >= gjk_info.max_polytope_faces[None]:
            # If the polytope is full, we cannot insert new faces
            break

        # Attach the new faces
        # The depth bounds only tighten, so a new face closer than the lower bound is a dent that rounding cut into
        # the polytope, and its witness would extrapolate far outside it. The slack applies to the distance itself,
        # since a slack on its square grows relative to the depth as the depth shrinks.
        dist_sq_lo_bound = qd.max(depth_lo - tolerance, 0.0) ** 2
        dist_sq_hi_bound = (depth_hi + tolerance) ** 2
        n_map_faces = gjk_state.polytope.n_map_faces[i_wk]
        attach_status = RETURN_CODE.SUCCESS
        for i_edge_ in range(n_edges):
            # Face id of the current face to attach
            i_f = n_faces + i_edge_
            # Face id of the next face to attach
            i_f_next = n_faces + (i_edge_ + 1) % n_edges

            horizon_entry = gjk_state.polytope_horizon_edges[i_edge_, i_wk]
            i_f_horizon = horizon_entry >> 2
            i_edge = horizon_entry & 3

            horizon_verts = gjk_state.polytope_faces.verts_idx[i_f_horizon, i_wk]
            i_v1 = (horizon_verts >> (i_edge << 3)) & 0xFF
            i_v2 = (horizon_verts >> (((i_edge + 1) % 3) << 3)) & 0xFF

            # Change the adjacent face index of the existing face
            adj_shift = i_edge * 10
            horizon_adj = gjk_state.polytope_faces.adj_idx[i_f_horizon, i_wk]
            gjk_state.polytope_faces.adj_idx[i_f_horizon, i_wk] = horizon_adj ^ (
                (((horizon_adj >> adj_shift) & 0x3FF) ^ i_f) << adj_shift
            )

            # Attach the new face.
            # If this if the first face, will be adjacent to the face that will be attached last.
            i_f_prev = i_f - 1 if (i_edge_ > 0) else n_faces + n_edges - 1

            attach_status, dist_sq = func_safe_attach_face_to_polytope(
                i_wk, i_v_added, i_v2, i_v1, i_f_next, i_f_horizon, i_f_prev, gjk_state, gjk_info, rigid_config
            )
            if attach_status != RETURN_CODE.SUCCESS:
                # Unrecoverable numerical issue
                break

            if dist_sq >= dist_sq_lo_bound and dist_sq <= dist_sq_hi_bound:
                # Store face in the map
                gjk_state.polytope_map_faces_idx[n_map_faces, i_wk] = i_f
                gjk_state.polytope_faces.map_idx[i_f, i_wk] = n_map_faces
                n_map_faces += 1

        gjk_state.polytope.n_map_faces[i_wk] = n_map_faces

        if attach_status != RETURN_CODE.SUCCESS:
            i_f_nearest = -1
            break

        # Clear the horizon data for the next iteration
        gjk_state.polytope.n_horizon_edges[i_wk] = 0

        if (n_map_faces == 0) or (i_f_nearest == -1):
            # No face candidate left
            i_f_nearest = -1
            break

    # Two parallel faces of the geometries form a flat face of the Minkowski difference, split into coplanar triangles
    # at one distance from the origin, so that the nearest face may be one whose plane the origin projects onto outside
    # of it, its witness points then extrapolating past the faces. Walking to the coplanar neighbour across the edge
    # opposite the most negative barycentric coordinate reaches the triangle holding the projection.
    is_walking = i_f_nearest != -1
    for i_walk in range(gjk_state.polytope.n_map_faces[i_wk]):
        if is_walking:
            verts = gjk_state.polytope_faces.verts_idx[i_f_nearest, i_wk]
            i_v1 = verts & 0xFF
            i_v2 = (verts >> 8) & 0xFF
            i_v3 = (verts >> 16) & 0xFF
            face_v1 = gjk_state.polytope_verts.mink[i_v1, i_wk]
            face_v2 = gjk_state.polytope_verts.mink[i_v2, i_wk]
            face_v3 = gjk_state.polytope_verts.mink[i_v3, i_wk]
            proj_origin, proj_status = func_project_origin_to_plane(face_v1, face_v2, face_v3, gjk_info)
            lambda_ = func_triangle_affine_coords(proj_origin, face_v1, face_v2, face_v3)
            i_edge = 1
            lambda_min = lambda_[0]
            if lambda_[1] < lambda_min:
                i_edge, lambda_min = 2, lambda_[1]
            if lambda_[2] < lambda_min:
                i_edge, lambda_min = 0, lambda_[2]
            is_walking = False
            # A face onto whose plane the origin cannot be projected gives no coordinates to walk by, and only the faces
            # still in the map lie within the bounds of the depth
            if proj_status == RETURN_CODE.SUCCESS and lambda_min < 0.0:
                i_f_adj = (gjk_state.polytope_faces.adj_idx[i_f_nearest, i_wk] >> (i_edge * 10)) & 0x3FF
                if gjk_state.polytope_faces.map_idx[i_f_adj, i_wk] >= 0:
                    normal_adj = gjk_state.polytope_faces.normal[i_f_adj, i_wk]
                    normal_delta = normal_adj - gjk_state.polytope_faces.normal[i_f_nearest, i_wk]
                    if normal_delta.norm() <= gjk_info.POLYTOPE_MAX_REL_REPROJECTION_ERROR[None]:
                        i_f_nearest = i_f_adj
                        is_walking = True

    if i_f_nearest != -1:
        # Nearest face found
        dist_sq = gjk_state.polytope_faces.dist_sq[i_f_nearest, i_wk]
        status = func_safe_epa_witness(i_wk, i_f_nearest, gjk_state, gjk_info)
        if status == RETURN_CODE.SUCCESS:
            gjk_state.n_witnesses[i_wk] = 1
            gjk_state.distance[i_wk] = -qd.sqrt(dist_sq)
        else:
            # Failed to compute witness points, so the geoms are not colliding
            gjk_state.n_witnesses[i_wk] = 0
            gjk_state.distance[i_wk] = 0.0
            i_f_nearest = -1
    else:
        # No face found, so the geoms are not colliding
        gjk_state.n_witnesses[i_wk] = 0
        gjk_state.distance[i_wk] = 0.0

    return i_f_nearest


@qd.func
def func_safe_epa_witness(i_wk: int, i_f: int, gjk_state: GJKState, gjk_info: GJKInfo):
    """
    Compute the witness points from the geometries for the face i_f of the polytope.
    """
    status = RETURN_CODE.SUCCESS

    # Find the affine coordinates of the origin's projection on the face i_f
    verts = gjk_state.polytope_faces.verts_idx[i_f, i_wk]
    i_v1 = verts & 0xFF
    i_v2 = (verts >> 8) & 0xFF
    i_v3 = (verts >> 16) & 0xFF
    face_v1 = gjk_state.polytope_verts.mink[i_v1, i_wk]
    face_v2 = gjk_state.polytope_verts.mink[i_v2, i_wk]
    face_v3 = gjk_state.polytope_verts.mink[i_v3, i_wk]

    # Project origin onto the face plane to get the barycentric coordinates
    proj_origin, _ = func_project_origin_to_plane(face_v1, face_v2, face_v3, gjk_info)
    lambda_ = func_triangle_affine_coords(proj_origin, face_v1, face_v2, face_v3)

    # Check validity of affine coordinates through reprojection
    proj_origin_lambda = face_v1 * lambda_[0] + face_v2 * lambda_[1] + face_v3 * lambda_[2]
    reprojection_error = (proj_origin - proj_origin_lambda).norm()

    # Take into account the face magnitude, as the error is relative to the face size.
    edge_len_max_inv = qd.rsqrt(
        max(
            (face_v1 - face_v2).norm_sqr(),
            (face_v2 - face_v3).norm_sqr(),
            (face_v3 - face_v1).norm_sqr(),
            gjk_info.FLOAT_MIN_SQ[None],
        )
    )
    rel_reprojection_error = reprojection_error * edge_len_max_inv
    # For smooth geometries (e.g. spheres), polytope faces become extremely small near convergence,
    # which amplifies the relative reprojection error even when the absolute error is negligible.
    # To avoid false rejections, we check both relative and absolute reprojection errors.
    if (
        rel_reprojection_error > gjk_info.POLYTOPE_MAX_REL_REPROJECTION_ERROR[None]
        and reprojection_error > gjk_info.POLYTOPE_MAX_ABS_REPROJECTION_ERROR[None]
    ):
        status = RETURN_CODE.FAIL

    if status == RETURN_CODE.SUCCESS:
        # Point on geom a
        v1_a = gjk_state.polytope_verts.pos_a[i_v1, i_wk]
        v2_a = gjk_state.polytope_verts.pos_a[i_v2, i_wk]
        v3_a = gjk_state.polytope_verts.pos_a[i_v3, i_wk]
        witness_a = v1_a * lambda_[0] + v2_a * lambda_[1] + v3_a * lambda_[2]

        # Point on geom b
        v1_b = gjk_state.polytope_verts.pos_b[i_v1, i_wk]
        v2_b = gjk_state.polytope_verts.pos_b[i_v2, i_wk]
        v3_b = gjk_state.polytope_verts.pos_b[i_v3, i_wk]
        witness_b = v1_b * lambda_[0] + v2_b * lambda_[1] + v3_b * lambda_[2]

        gjk_state.witness.point_a[0, i_wk] = witness_a
        gjk_state.witness.point_b[0, i_wk] = witness_b

    return status


@qd.func
def func_safe_epa_init(i_wk: int, gjk_state: GJKState, gjk_info: GJKInfo, rigid_config: qd.template()):
    """
    Create the polytope for safe EPA from a 3-simplex (tetrahedron).

    Assume the tetrahedron is a non-degenerate simplex.
    """

    # Insert simplex vertices into the polytope
    verts_idx = qd.Vector([0, 0, 0, 0], dt=qd.i32)
    for i_s in range(4):
        verts_idx[i_s] = func_epa_insert_vertex_to_polytope(
            i_wk,
            gjk_state.simplex_verts.vert_a_idx[i_s, i_wk],
            gjk_state.simplex_verts.vert_b_idx[i_s, i_wk],
            gjk_state.simplex_verts.pos_a[i_s, i_wk],
            gjk_state.simplex_verts.pos_b[i_s, i_wk],
            gjk_state.simplex_verts.local_pos_a[i_s, i_wk],
            gjk_state.simplex_verts.local_pos_b[i_s, i_wk],
            gjk_state.simplex_verts.mink[i_s, i_wk],
            gjk_state,
        )

    for i_f in range(4):
        # Vertex indices for the faces in the tetrahedron
        i_v1, i_v2, i_v3 = verts_idx[0], verts_idx[1], verts_idx[2]
        # Adjacent face indices for the faces in the tetrahedron
        i_f_adj1, i_f_adj2, i_f_adj3 = 1, 3, 2
        if i_f == 1:
            i_v1, i_v2, i_v3 = verts_idx[0], verts_idx[3], verts_idx[1]
            i_f_adj1, i_f_adj2, i_f_adj3 = 2, 3, 0
        elif i_f == 2:
            i_v1, i_v2, i_v3 = verts_idx[0], verts_idx[2], verts_idx[3]
            i_f_adj1, i_f_adj2, i_f_adj3 = 0, 3, 1
        elif i_f == 3:
            i_v1, i_v2, i_v3 = verts_idx[3], verts_idx[2], verts_idx[1]
            i_f_adj1, i_f_adj2, i_f_adj3 = 2, 0, 1

        func_safe_attach_face_to_polytope(
            i_wk, i_v1, i_v2, i_v3, i_f_adj1, i_f_adj2, i_f_adj3, gjk_state, gjk_info, rigid_config
        )

    # Initialize face map
    for i_f in qd.static(range(4)):
        gjk_state.polytope_map_faces_idx[i_f, i_wk] = i_f
        gjk_state.polytope_faces.map_idx[i_f, i_wk] = i_f
    gjk_state.polytope.n_map_faces[i_wk] = 4


@qd.func
def func_safe_attach_face_to_polytope(
    i_wk: int,
    i_v1: int,
    i_v2: int,
    i_v3: int,
    i_f_adj1: int,
    i_f_adj2: int,
    i_f_adj3: int,
    gjk_state: GJKState,
    gjk_info: GJKInfo,
    rigid_config: qd.template(),
):
    """
    Attach a face to the polytope.

    While attaching the face, 1) determine its normal direction, and 2) estimate the lower bound of the penetration
    depth in robust manner.

    [i_v1, i_v2, i_v3] are the vertices of the face, [i_f_adj1, i_f_adj2, i_f_adj3] are the adjacent faces.
    """
    i_f = gjk_state.polytope.n_faces[i_wk]
    gjk_state.polytope_faces.verts_idx[i_f, i_wk] = i_v1 | (i_v2 << 8) | (i_v3 << 16)
    gjk_state.polytope_faces.adj_idx[i_f, i_wk] = i_f_adj1 | (i_f_adj2 << 10) | (i_f_adj3 << 20)
    if qd.static(rigid_config.requires_grad):
        gjk_state.polytope_faces.is_visited[i_f, i_wk] = 0
    gjk_state.polytope.n_faces[i_wk] = i_f + 1

    v1 = gjk_state.polytope_verts.mink[i_v1, i_wk]
    v2 = gjk_state.polytope_verts.mink[i_v2, i_wk]
    v3 = gjk_state.polytope_verts.mink[i_v3, i_wk]

    # Compute the normal of the plane
    normal, status = func_plane_normal(v3, v2, v1, gjk_info)
    dist_sq_min = gs.qd_float(0.0)
    if status == RETURN_CODE.SUCCESS:
        face_center = (v1 + v2 + v3) * (1.0 / 3.0)

        # Use origin for initialization
        orient_extreme = -normal.dot(face_center)
        orient_abs_max = qd.abs(orient_extreme)

        # Vertices 0..3 form the initial non-degenerate tetrahedron enclosing the origin, so at least one lies
        # strictly on the inward side of any convex polytope face. Scan them first and fall back to the remaining
        # polytope vertices only if all four are nearly coplanar with the face.
        n_verts = gjk_state.polytope.n_verts[i_wk]
        n_verts_init = qd.min(n_verts, 4)
        for i_v in range(n_verts_init):
            if i_v != i_v1 and i_v != i_v2 and i_v != i_v3:
                orient = normal.dot(gjk_state.polytope_verts.mink[i_v, i_wk] - face_center)
                if qd.abs(orient) > orient_abs_max:
                    orient_abs_max = qd.abs(orient)
                    orient_extreme = orient

        face_scale_sq = v1.norm_sqr() + v2.norm_sqr() + v3.norm_sqr()
        orient_tol_sq = gjk_info.POLYTOPE_MAX_REL_REPROJECTION_ERROR[None] ** 2 * face_scale_sq
        if orient_abs_max * orient_abs_max <= qd.max(gjk_info.FLOAT_MIN_SQ[None], orient_tol_sq):
            for i_v in range(n_verts_init, n_verts):
                if i_v != i_v1 and i_v != i_v2 and i_v != i_v3:
                    orient = normal.dot(gjk_state.polytope_verts.mink[i_v, i_wk] - face_center)
                    if qd.abs(orient) > orient_abs_max:
                        orient_abs_max = qd.abs(orient)
                        orient_extreme = orient

        if orient_extreme > 0.0:
            normal = -normal

        gjk_state.polytope_faces.normal[i_f, i_wk] = normal

        # Compute the safe lower bound of the penetration depth. We can do this by taking the minimum dot product
        # between the face normal and the vertices of the polytope face. This is safer than selecting one of the
        # vertices, because the face normal could be unstable, which ends up in significantly different dot product
        # values for different vertices.
        dist_sq_min = qd.min(qd.min(normal.dot(v1) ** 2, normal.dot(v2) ** 2), normal.dot(v3) ** 2)
        gjk_state.polytope_faces.dist_sq[i_f, i_wk] = dist_sq_min
        gjk_state.polytope_faces.map_idx[i_f, i_wk] = -1  # No map index yet

    return status, dist_sq_min


@qd.func
def func_plane_normal(v1: qd.types.vector(3), v2: qd.types.vector(3), v3: qd.types.vector(3), gjk_info: GJKInfo):
    """
    Compute the reliable normal of the plane defined by three points.
    """
    normal, status = gs.qd_vec3(0.0, 0.0, 0.0), RETURN_CODE.FAIL
    is_found = False

    edge_12 = v2 - v1
    edge_13 = v3 - v1
    edge_23 = v3 - v2

    # The three cross products are one quantity up to sign and rounding, which grows with the product of the lengths of
    # their edges, so the ordering leaving out the longest edge comes first: crossing the two long edges of a sliver
    # tilts its normal far beyond the rounding of its vertices. A vanishing product says nothing about the other
    # orderings, so all of them are tried before the triangle is reported degenerate, which discards the contact.
    edge_12_sq = edge_12.norm_sqr()
    edge_13_sq = edge_13.norm_sqr()
    edge_23_sq = edge_23.norm_sqr()
    i_order_start = 1
    if edge_12_sq >= qd.max(edge_13_sq, edge_23_sq):
        i_order_start = 2
    elif edge_13_sq >= edge_23_sq:
        i_order_start = 0
    for i_order_ in qd.static(range(3)):
        if not is_found:
            i_order = (i_order_start + i_order_) % 3
            cross = gs.qd_vec3(0.0, 0.0, 0.0)
            if i_order == 0:
                # Normal = (v1 - v2) x (v3 - v2)
                cross = edge_23.cross(edge_12)
            elif i_order == 1:
                # Normal = (v2 - v1) x (v3 - v1)
                cross = edge_12.cross(edge_13)
            else:
                # Normal = (v1 - v3) x (v2 - v3)
                cross = edge_13.cross(edge_23)
            cross_norm_sq = cross.norm_sqr()
            if cross_norm_sq > gjk_info.FLOAT_MIN_SQ[None]:
                normal = cross * qd.rsqrt(cross_norm_sq)
                status = RETURN_CODE.SUCCESS
                is_found = True

    return normal, status
