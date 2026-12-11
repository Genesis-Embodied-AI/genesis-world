"""
Multi-contact detection for collision handling.

This module contains the multi-contact detection algorithm based on
Sutherland-Hodgman polygon clipping for finding multiple contact points
between colliding geometric features (face-face, edge-face pairs).
"""

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import DynInfo

from .constants import RETURN_CODE
from .data import GJKInfo, GJKState


@qd.func
def func_multi_contact(
    i_ga: int,
    i_gb: int,
    i_wk: int,
    i_f: int,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    gjk_state: GJKState,
    dyn_info: DynInfo,
    gjk_info: GJKInfo,
):
    """
    Multi-contact detection algorithm based on Sutherland-Hodgman polygon clipping algorithm. For the two geometric
    features that form the minimum distance (e.g. face-face, edge-face), this function tests if the pair is
    parallel, and if so, it clips one of the pair against the other to find the contact points.

    Parameters
    ----------
    i_f: int
        Index of the face in the EPA polytope where the minimum distance is found.

    .. seealso::
    MuJoCo's original implementation:
    https://github.com/google-deepmind/mujoco/blob/7dc7a349c5ba2db2d3f8ab50a367d08e2f1afbbc/src/engine/engine_collision_gjk.c#L2112
    """
    # Get vertices of the nearest face from EPA
    i_va1 = gjk_state.polytope_verts.vert_a_idx[gjk_state.polytope_faces.verts_idx[i_f, i_wk][0], i_wk]
    i_va2 = gjk_state.polytope_verts.vert_a_idx[gjk_state.polytope_faces.verts_idx[i_f, i_wk][1], i_wk]
    i_va3 = gjk_state.polytope_verts.vert_a_idx[gjk_state.polytope_faces.verts_idx[i_f, i_wk][2], i_wk]
    i_vb1 = gjk_state.polytope_verts.vert_b_idx[gjk_state.polytope_faces.verts_idx[i_f, i_wk][0], i_wk]
    i_vb2 = gjk_state.polytope_verts.vert_b_idx[gjk_state.polytope_faces.verts_idx[i_f, i_wk][1], i_wk]
    i_vb3 = gjk_state.polytope_verts.vert_b_idx[gjk_state.polytope_faces.verts_idx[i_f, i_wk][2], i_wk]
    v1_a = gjk_state.polytope_verts.pos_a[gjk_state.polytope_faces.verts_idx[i_f, i_wk][0], i_wk]
    v2_a = gjk_state.polytope_verts.pos_a[gjk_state.polytope_faces.verts_idx[i_f, i_wk][1], i_wk]
    v3_a = gjk_state.polytope_verts.pos_a[gjk_state.polytope_faces.verts_idx[i_f, i_wk][2], i_wk]
    v1_b = gjk_state.polytope_verts.pos_b[gjk_state.polytope_faces.verts_idx[i_f, i_wk][0], i_wk]
    v2_b = gjk_state.polytope_verts.pos_b[gjk_state.polytope_faces.verts_idx[i_f, i_wk][1], i_wk]
    v3_b = gjk_state.polytope_verts.pos_b[gjk_state.polytope_faces.verts_idx[i_f, i_wk][2], i_wk]

    # Get the vertex count of the simplex on geoms a and b
    n_simplex_verts_a, n_simplex_verts_b = 0, 0
    for i_side in range(2):
        i_v1, i_v2, i_v3, v1, v2, v3 = i_va1, i_va2, i_va3, v1_a, v2_a, v3_a
        if i_side == 1:
            i_v1, i_v2, i_v3, v1, v2, v3 = i_vb1, i_vb2, i_vb3, v1_b, v2_b, v3_b

        n_simplex_verts, i_v1, i_v2, i_v3, v1, v2, v3 = func_simplex_dim(i_v1, i_v2, i_v3, v1, v2, v3)
        if i_side == 0:
            n_simplex_verts_a, i_va1, i_va2, i_va3, v1_a, v2_a, v3_a = n_simplex_verts, i_v1, i_v2, i_v3, v1, v2, v3
        else:
            n_simplex_verts_b, i_vb1, i_vb2, i_vb3, v1_b, v2_b, v3_b = n_simplex_verts, i_v1, i_v2, i_v3, v1, v2, v3
    dir = gjk_state.witness.point_b[0, i_wk] - gjk_state.witness.point_a[0, i_wk]
    dir_neg = gjk_state.witness.point_a[0, i_wk] - gjk_state.witness.point_b[0, i_wk]

    # Get all possible face normals for each geom
    n_normals_a, n_normals_b = 0, 0
    geom_type_a = dyn_info.geoms.type[i_ga]
    geom_type_b = dyn_info.geoms.type[i_gb]

    for i_side in range(2):
        geom_type = geom_type_a if i_side == 0 else geom_type_b
        i_g = i_ga if i_side == 0 else i_gb
        n_simplex_verts = n_simplex_verts_a if i_side == 0 else n_simplex_verts_b
        i_v1 = i_va1 if i_side == 0 else i_vb1
        i_v2 = i_va2 if i_side == 0 else i_vb2
        i_v3 = i_va3 if i_side == 0 else i_vb3
        d = dir_neg if i_side == 0 else dir

        n_normals = 0
        if geom_type == gs.GEOM_TYPE.BOX:
            quat = quat_a if i_side == 0 else quat_b
            n_normals = func_potential_box_normals(
                i_g, i_wk, n_simplex_verts, i_v1, i_v2, i_v3, quat, d, gjk_state, dyn_info, gjk_info
            )
        elif geom_type == gs.GEOM_TYPE.MESH:
            quat = quat_a if i_side == 0 else quat_b
            n_normals = func_potential_mesh_normals(
                i_g, i_wk, n_simplex_verts, i_v1, i_v2, i_v3, quat, gjk_state, dyn_info, gjk_info
            )

        for i_n in range(n_normals):
            if i_side == 0:
                gjk_state.contact_faces.normal_a[i_n, i_wk] = gjk_state.contact_normals.normal[i_n, i_wk]
                gjk_state.contact_faces.face_a_idx[i_n, i_wk] = gjk_state.contact_normals.face_idx[i_n, i_wk]
                n_normals_a = n_normals
            else:
                gjk_state.contact_faces.normal_b[i_n, i_wk] = gjk_state.contact_normals.normal[i_n, i_wk]
                gjk_state.contact_faces.face_b_idx[i_n, i_wk] = gjk_state.contact_normals.face_idx[i_n, i_wk]
                n_normals_b = n_normals

    # Determine if any two face normals match
    aligned_faces, aligned_faces_status = func_find_aligned_faces(i_wk, n_normals_a, n_normals_b, gjk_state, gjk_info)
    is_single_contact = False
    is_edge_a, is_edge_b = False, False

    if aligned_faces_status == RETURN_CODE.FAIL:
        # No aligned faces found; check if there was edge-face collision
        # [is_edge_face]: geom a is edge, geom b is face
        # [is_face_edge]: geom a is face, geom b is edge
        is_edge_face = (n_simplex_verts_a < 3) and (n_simplex_verts_a <= n_simplex_verts_b)
        is_face_edge = (not is_edge_face) and n_simplex_verts_b < 3

        if is_edge_face or is_face_edge:
            i_g = i_ga if is_edge_face else i_gb
            geom_type = geom_type_a if is_edge_face else geom_type_b
            n_simplex_verts = n_simplex_verts_a if is_edge_face else n_simplex_verts_b
            v1 = v1_a if is_edge_face else v1_b
            v2 = v2_a if is_edge_face else v2_b
            i_v1 = i_va1 if is_edge_face else i_vb1
            i_v2 = i_va2 if is_edge_face else i_vb2

            n_normals = 0
            if geom_type == gs.GEOM_TYPE.BOX:
                pos = pos_a if is_edge_face else pos_b
                quat = quat_a if is_edge_face else quat_b
                n_normals = func_potential_box_edge_normals(
                    i_g, i_wk, n_simplex_verts, i_v1, i_v2, pos, quat, v1, v2, gjk_state, dyn_info, gjk_info
                )
            elif geom_type == gs.GEOM_TYPE.MESH:
                pos = pos_a if is_edge_face else pos_b
                quat = quat_a if is_edge_face else quat_b
                n_normals = func_potential_mesh_edge_normals(
                    i_g, i_wk, n_simplex_verts, i_v1, pos, quat, v1, v2, gjk_state, dyn_info, gjk_info
                )

            if is_edge_face:
                n_normals_a = n_normals
            else:
                n_normals_b = n_normals

            if n_normals > 0:
                for i_n in range(n_normals):
                    if is_edge_face:
                        gjk_state.contact_faces.normal_a[i_n, i_wk] = gjk_state.contact_normals.normal[i_n, i_wk]
                    else:
                        gjk_state.contact_faces.normal_b[i_n, i_wk] = gjk_state.contact_normals.normal[i_n, i_wk]

                    gjk_state.contact_faces.endverts[i_n, i_wk] = gjk_state.contact_normals.endverts[i_n, i_wk]

            # Check if any of the edge normals match
            n_edges, n_faces = n_normals_a, n_normals_b
            if not is_edge_face:
                n_edges, n_faces = n_faces, n_edges
            aligned_faces, aligned_edge_face_status = func_find_aligned_edge_face(
                i_wk, n_edges, n_faces, gjk_state, gjk_info, is_edge_face
            )

            if aligned_edge_face_status == RETURN_CODE.FAIL:
                is_single_contact = True
            else:
                if is_edge_face:
                    is_edge_a = True
                else:
                    is_edge_b = True
        else:
            # No multiple contacts found
            is_single_contact = True

    if not is_single_contact:
        i_n1, i_n2 = aligned_faces[0], aligned_faces[1]

        # Recover matching edge or face from geoms, counting the vertices of the polygon of each
        n_verts_a, n_verts_b = 0, 0
        for i_side in range(2):
            is_edge = is_edge_a if i_side == 0 else is_edge_b
            geom_type = geom_type_a if i_side == 0 else geom_type_b
            i_g = i_ga if i_side == 0 else i_gb

            n_verts = 0
            if is_edge:
                if i_side == 0:
                    gjk_state.contact_faces.pos_a[0, i_wk] = gjk_state.polytope_verts.pos_a[
                        gjk_state.polytope_faces.verts_idx[i_f, i_wk][0], i_wk
                    ]
                    gjk_state.contact_faces.pos_a[1, i_wk] = gjk_state.contact_faces.endverts[i_n1, i_wk]
                else:
                    gjk_state.contact_faces.pos_b[0, i_wk] = gjk_state.polytope_verts.pos_b[
                        gjk_state.polytope_faces.verts_idx[i_f, i_wk][0], i_wk
                    ]
                    # The aligned pair puts the edge index first whichever geom is the edge (see
                    # func_find_aligned_edge_face), and endverts holds the edge geom's candidate endpoints.
                    gjk_state.contact_faces.pos_b[1, i_wk] = gjk_state.contact_faces.endverts[i_n1, i_wk]

                n_verts = 2
            else:
                i_f_normal = gjk_state.contact_faces.face_a_idx[i_n1, i_wk]
                if i_side == 0 and is_edge_b:
                    # Since [i_n1] is the edge idx, use [i_n2]
                    i_f_normal = gjk_state.contact_faces.face_a_idx[i_n2, i_wk]
                elif i_side == 1:
                    i_f_normal = gjk_state.contact_faces.face_b_idx[i_n2, i_wk]

                if geom_type == gs.GEOM_TYPE.BOX:
                    pos = pos_a if i_side == 0 else pos_b
                    quat = quat_a if i_side == 0 else quat_b
                    n_verts = func_box_face(i_g, i_wk, i_side, i_f_normal, pos, quat, gjk_state, dyn_info)
                elif geom_type == gs.GEOM_TYPE.MESH:
                    pos = pos_a if i_side == 0 else pos_b
                    quat = quat_a if i_side == 0 else quat_b
                    n_verts = func_mesh_face(i_wk, i_side, i_f_normal, pos, quat, gjk_state, dyn_info)

            if i_side == 0:
                n_verts_a = n_verts
            else:
                n_verts_b = n_verts

        approx_dir = gs.qd_vec3(0.0, 0.0, 0.0)
        normal = gs.qd_vec3(0.0, 0.0, 0.0)
        if is_edge_a:
            # Face a is an edge, so clip face a against face b
            approx_dir = -gjk_state.contact_faces.normal_b[i_n2, i_wk] * dir.norm()
            normal = gjk_state.contact_faces.normal_b[i_n2, i_wk]
        elif is_edge_b:
            # Face b is an edge, so clip face b against face a
            approx_dir = -gjk_state.contact_faces.normal_a[i_n2, i_wk] * dir.norm()
            normal = gjk_state.contact_faces.normal_a[i_n2, i_wk]
        else:
            # Face-face contact
            approx_dir = gjk_state.contact_faces.normal_b[i_n2, i_wk] * dir.norm()
            normal = gjk_state.contact_faces.normal_a[i_n1, i_wk]

        # The reference engine keeps up to 8 contacts for a box-box pair and reduces any mesh-involved pair to the
        # 4-contact maximum-area quadrilateral.
        max_contacts_per_pair = 8 if geom_type_a == gs.GEOM_TYPE.BOX and geom_type_b == gs.GEOM_TYPE.BOX else 4

        # Clip polygon
        func_clip_polygon(
            i_wk, n_verts_a, n_verts_b, max_contacts_per_pair, normal, approx_dir, gjk_state, gjk_info, is_edge_a
        )


@qd.func
def func_simplex_dim(
    i_v1: int, i_v2: int, i_v3: int, v1: qd.types.vector(3), v2: qd.types.vector(3), v3: qd.types.vector(3)
):
    """
    Count the distinct vertices of the given simplex (1-3).

    If every point is the same, 1 vertex. If two points are the same, 2 vertices. If all points are different, 3.
    """
    n_verts = 0
    i_v1_out, i_v2_out, i_v3_out = i_v1, i_v2, i_v3
    v1_out, v2_out, v3_out = v1, v2, v3
    if i_v1 != i_v2:
        if (i_v1 == i_v3) or (i_v2 == i_v3):
            # Two points are the same
            n_verts = 2
        else:
            # All points are different
            n_verts = 3
    else:
        if i_v1 != i_v3:
            # Two points are the same
            n_verts = 2
            # Swap v2 and v3
            i_v2_out, i_v3_out = i_v3_out, i_v2_out
            v2_out, v3_out = v3_out, v2_out
        else:
            # All points are the same
            n_verts = 1

    return n_verts, i_v1_out, i_v2_out, i_v3_out, v1_out, v2_out, v3_out


@qd.func
def func_potential_box_normals(
    i_g: int,
    i_wk: int,
    n_simplex_verts: int,
    i_v1: int,
    i_v2: int,
    i_v3: int,
    quat: qd.types.vector(4),
    dir: qd.types.vector(3),
    gjk_state: GJKState,
    dyn_info: DynInfo,
    gjk_info: GJKInfo,
):
    """
    For a simplex defined on a box with three vertices [i_v1, i_v2, i_v3], we find which face normals are potentially
    related to the simplex.

    If the simplex is a triangle, at most one face normal is related.
    If the simplex is a line, at most two face normals are related.
    If the simplex is a point, at most three face normals are related.

    We identify related face normals to the simplex by checking the vertex indices of the simplex.
    Thread-safety note: Geometry index `i_g` is only used for read-only metadata access
    (vertex start index). It does not access `dyn_state.geoms.pos` or `dyn_state.geoms.quat`.
    Note that this function only uses quat (not pos) since face normals are orientation-dependent
    but not position-dependent.

    """
    # Change to local vertex indices
    i_v1_ = i_v1 - dyn_info.geoms.vert_start[i_g]
    i_v2_ = i_v2 - dyn_info.geoms.vert_start[i_g]
    i_v3_ = i_v3 - dyn_info.geoms.vert_start[i_g]

    # Number of potential face normals
    n_normals = 0

    # Fallback if the simplex is degenerate
    is_degenerate_simplex = False

    i_n_next = 0
    axes_sign = gs.qd_ivec3(0, 0, 0)
    for i_axis in range(3):
        # 1 when every vertex has positive xyz coordinate,
        # -1 when every vertex has negative xyz coordinate,
        # 0 when vertices are mixed
        axes_sign[i_axis] = func_cmp_bit(i_v1_, i_v2_, i_v3_, n_simplex_verts, i_axis)

    for i_axis in range(1 if n_simplex_verts == 3 else 3):
        # Determine the normal vector in the local space
        normal_local = gs.qd_vec3(axes_sign[0], axes_sign[1], axes_sign[2])
        sign = 1

        if n_simplex_verts == 2:
            sign = axes_sign[i_axis]

        if n_simplex_verts == 2 or n_simplex_verts == 1:
            normal_local = gs.qd_vec3(0, 0, 0)
            normal_local[i_axis] = axes_sign[i_axis]

        normal = gu.qd_transform_by_quat(normal_local, quat)

        if n_simplex_verts == 3:
            gjk_state.contact_normals.normal[0, i_wk] = normal

            # Note that only one of [x, y, z] could be non-zero, because the triangle is on the box face.
            sign_sum = axes_sign.sum()
            for j_axis in range(3):
                if axes_sign[j_axis]:
                    gjk_state.contact_normals.face_idx[i_n_next, i_wk] = j_axis * 2
                    i_n_next += 1

            if sign_sum == -1:
                # Flip if needed
                gjk_state.contact_normals.face_idx[0, i_wk] = gjk_state.contact_normals.face_idx[0, i_wk] + 1

        elif n_simplex_verts == 2:
            if sign:
                if (i_axis == 0) or (i_axis == 1):
                    gjk_state.contact_normals.normal[i_n_next, i_wk] = normal
                else:
                    gjk_state.contact_normals.normal[1, i_wk] = normal

                for j_axis in range(3):
                    if i_axis == j_axis:
                        gjk_state.contact_normals.face_idx[i_n_next, i_wk] = (
                            j_axis * 2 if axes_sign[j_axis] > 0 else j_axis * 2 + 1
                        )
                        break

                i_n_next += 1

        elif n_simplex_verts == 1:
            gjk_state.contact_normals.normal[i_n_next, i_wk] = normal

            for j_axis in range(3):
                if i_axis == j_axis:
                    gjk_state.contact_normals.face_idx[i_n_next, i_wk] = (
                        j_axis * 2 if axes_sign[j_axis] > 0 else j_axis * 2 + 1
                    )
                    break
            i_n_next += 1

    # Check [i_n_next] for detecting degenerate cases
    if n_simplex_verts == 3:
        # [i_n_next] should be 1 in normal case, but it could be other values if the triangle is off the box face.
        n_normals = 1
        is_degenerate_simplex = i_n_next != 1
    elif n_simplex_verts == 2:
        # [i_n_next] should be 2 in normal case, but it could be other values if the edge is off the box edge.
        n_normals = 2
        is_degenerate_simplex = i_n_next != 2
    elif n_simplex_verts == 1:
        n_normals = 3
        is_degenerate_simplex = False

    # If the simplex was degenerate, find the face normal using collision normal
    if is_degenerate_simplex:
        n_normals = (
            1
            if func_box_normal_from_collision_normal(i_wk, quat, dir, gjk_state, gjk_info) == RETURN_CODE.SUCCESS
            else 0
        )

    return n_normals


@qd.func
def func_cmp_bit(i_v1: int, i_v2: int, i_v3: int, n_verts: int, shift: int):
    """
    Compare one bit of the first n_verts of i_v1, i_v2, i_v3, at position `shift` (0 for the LSB, 1 for the next bit).

    Returns:
    -------
    int
        1  if both bits are 1
        -1 if both bits are 0
        0  if bits differ
    """

    b1 = (i_v1 >> shift) & 1  # 0 or 1
    b2 = (i_v2 >> shift) & 1  # 0 or 1
    b3 = (i_v3 >> shift) & 1  # 0 or 1

    bit_cmp = 0
    if n_verts == 3:
        is_all_set = b1 & b2 & b3  # 1 when 11, else 0
        is_all_clear = (b1 ^ 1) & (b2 ^ 1) & (b3 ^ 1)  # 1 when 00, else 0
        bit_cmp = is_all_set - is_all_clear
    elif n_verts == 2:
        is_all_set = b1 & b2  # 1 when 11, else 0
        is_all_clear = (b1 ^ 1) & (b2 ^ 1)  # 1 when 00, else 0
        bit_cmp = is_all_set - is_all_clear
    elif n_verts == 1:
        is_all_set = b1  # 1 when 1, else 0
        is_all_clear = b1 ^ 1  # 1 when 0, else 0
        bit_cmp = is_all_set - is_all_clear

    return bit_cmp


@qd.func
def func_box_normal_from_collision_normal(
    i_wk: int, quat: qd.types.vector(4), dir: qd.types.vector(3), gjk_state: GJKState, gjk_info: GJKInfo
):
    """
    Among the 6 faces of the box, find the one of which normal is closest to the [dir].
    """
    # Every box face normal
    normals = qd.Vector(
        [1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0], dt=gs.qd_float
    )

    # Get local collision normal
    dir_local = gu.qd_transform_by_quat(dir, gu.qd_inv_quat(quat)).normalized()

    # Determine the closest face normal
    status = RETURN_CODE.FAIL
    for i_f in range(6):
        normal = gs.qd_vec3(normals[3 * i_f + 0], normals[3 * i_f + 1], normals[3 * i_f + 2])
        if dir_local.dot(normal) > gjk_info.CONTACT_FACE_TOL[None]:
            status = RETURN_CODE.SUCCESS
            # The candidate normals are compared across the two geoms, so they are stored in world frame (see
            # func_potential_box_normals); only the face id stays local.
            gjk_state.contact_normals.normal[0, i_wk] = gu.qd_transform_by_quat(normal, quat)
            gjk_state.contact_normals.face_idx[0, i_wk] = i_f
            break

    return status


@qd.func
def func_potential_mesh_normals(
    i_g: int,
    i_wk: int,
    n_simplex_verts: int,
    i_v1: int,
    i_v2: int,
    i_v3: int,
    quat: qd.types.vector(4),
    gjk_state: GJKState,
    dyn_info: DynInfo,
    gjk_info: GJKInfo,
):
    """
    For a simplex defined on a mesh with three vertices [i_v1, i_v2, i_v3],
    we find which face normals are potentially related to the simplex.

    If the simplex is a triangle, at most one face normal is related.
    If the simplex is a line, at most two face normals are related.
    If the simplex is a point, multiple faces that are adjacent to the point
    could be related.

    We identify related face normals to the simplex by checking the vertex indices of the simplex.

    Thread-safety note: Geometry index `i_g` is only used for read-only metadata access
    (face start/end indices). It does not access `dyn_state.geoms.pos` or `dyn_state.geoms.quat`.
    Note that this function only uses quat (not pos) since face normals are orientation-dependent
    but not position-dependent.
    """
    # Number of potential face normals
    n_normals = 0

    # Exhaustive search for the face normals
    # @TODO: This would require a lot of cost if the mesh is large. It would be better to precompute adjacency
    # information in the solver and use it here.
    i_f_start = dyn_info.geoms.face_start[i_g]
    i_f_end = dyn_info.geoms.face_end[i_g]

    for i_f in range(i_f_start, i_f_end):
        face = dyn_info.faces.verts_idx[i_f]
        has_verts = gs.qd_ivec3(0, 0, 0)
        if i_v1 == face[0] or i_v1 == face[1] or i_v1 == face[2]:
            has_verts[0] = 1
        if i_v2 == face[0] or i_v2 == face[1] or i_v2 == face[2]:
            has_verts[1] = 1
        if i_v3 == face[0] or i_v3 == face[1] or i_v3 == face[2]:
            has_verts[2] = 1

        is_related = True
        for i_v_ in range(n_simplex_verts):
            is_related = is_related and (has_verts[i_v_] == 1)

        if is_related:
            face_v1 = dyn_info.verts.init_pos[face[0]]
            face_v2 = dyn_info.verts.init_pos[face[1]]
            face_v3 = dyn_info.verts.init_pos[face[2]]

            # Compute the face normal
            normal_local = (face_v2 - face_v1).cross(face_v3 - face_v1).normalized()
            normal = gu.qd_transform_by_quat(normal_local, quat)

            gjk_state.contact_normals.normal[n_normals, i_wk] = normal
            gjk_state.contact_normals.face_idx[n_normals, i_wk] = i_f
            n_normals += 1

            if n_simplex_verts == 3:
                break
            elif n_simplex_verts == 2:
                if n_normals == 2:
                    break
            else:
                if n_normals == gjk_info.max_contact_polygon_verts[None]:
                    break

    return n_normals


@qd.func
def func_find_aligned_faces(i_wk: int, n_normals_a: int, n_normals_b: int, gjk_state: GJKState, gjk_info: GJKInfo):
    """
    Find if any two faces from [contact_faces] are aligned.
    """
    aligned_pair = gs.qd_ivec2(0, 0)
    status = RETURN_CODE.FAIL

    for i_na, i_nb in qd.ndrange(n_normals_a, n_normals_b):
        normal_a = gjk_state.contact_faces.normal_a[i_na, i_wk]
        normal_b = gjk_state.contact_faces.normal_b[i_nb, i_wk]
        if normal_a.dot(normal_b) < -gjk_info.CONTACT_FACE_TOL[None]:
            aligned_pair[0] = i_na
            aligned_pair[1] = i_nb
            status = RETURN_CODE.SUCCESS
            break

    return aligned_pair, status


@qd.func
def func_potential_box_edge_normals(
    i_g: int,
    i_wk: int,
    n_simplex_verts: int,
    i_v1: int,
    i_v2: int,
    pos: qd.types.vector(3),
    quat: qd.types.vector(4),
    v1: qd.types.vector(3),
    v2: qd.types.vector(3),
    gjk_state: GJKState,
    dyn_info: DynInfo,
    gjk_info: GJKInfo,
):
    """
    For a simplex defined on a box with two vertices [v1, v2],
    we find which edge normals are potentially related to the simplex.

    If the simplex is a line, at most one edge normal are related.
    If the simplex is a point, at most three edge normals are related.

    We identify related edge normals to the simplex by checking the vertex indices of the simplex.

    Thread-safety note: Geometry index `i_g` is only used for read-only metadata access
    (geometry size data, vertex start index). It does not access `dyn_state.geoms.pos` or
    `dyn_state.geoms.quat`.
    """
    half_size_x = dyn_info.geoms.data[i_g][0] * 0.5
    half_size_y = dyn_info.geoms.data[i_g][1] * 0.5
    half_size_z = dyn_info.geoms.data[i_g][2] * 0.5

    i_v1_ = i_v1 - dyn_info.geoms.vert_start[i_g]

    n_normals = 0

    if n_simplex_verts == 2:
        # If the nearest face is an edge
        gjk_state.contact_normals.endverts[0, i_wk] = v2
        gjk_state.contact_normals.normal[0, i_wk] = func_safe_normalize(v2 - v1, gjk_info)

        n_normals = 1
    elif n_simplex_verts == 1:
        # If the nearest face is a point, consider three adjacent edges
        x = half_size_x if (i_v1_ & 1) else -half_size_x
        y = half_size_y if (i_v1_ & 2) else -half_size_y
        z = half_size_z if (i_v1_ & 4) else -half_size_z

        for i_n in range(3):
            v_adj_local = gs.qd_vec3(-x, y, z)
            if i_n == 1:
                v_adj_local = gs.qd_vec3(x, -y, z)
            elif i_n == 2:
                v_adj_local = gs.qd_vec3(x, y, -z)
            v_adj = gu.qd_transform_by_trans_quat(v_adj_local, pos, quat)
            d = func_safe_normalize(v_adj - v1, gjk_info)

            gjk_state.contact_normals.endverts[i_n, i_wk] = v_adj
            gjk_state.contact_normals.normal[i_n, i_wk] = d

        n_normals = 3

    return n_normals


@qd.func
def func_potential_mesh_edge_normals(
    i_g: int,
    i_wk: int,
    n_simplex_verts: int,
    i_v1: int,
    pos: qd.types.vector(3),
    quat: qd.types.vector(4),
    v1: qd.types.vector(3),
    v2: qd.types.vector(3),
    gjk_state: GJKState,
    dyn_info: DynInfo,
    gjk_info: GJKInfo,
):
    """
    For a simplex defined on a mesh with two vertices [v1, v2],
    we find which edge normals are potentially related to the simplex.

    If the simplex is a line, at most one edge normal are related.
    If the simplex is a point, multiple edges that are adjacent to the point could be related.

    We identify related edge normals to the simplex by checking the vertex indices of the simplex.

    Thread-safety note: Geometry index `i_g` is only used for read-only metadata access
    (face start/end indices). It does not access `dyn_state.geoms.pos` or `dyn_state.geoms.quat`.
    """
    # Number of potential face normals
    n_normals = 0

    if n_simplex_verts == 2:
        # If the nearest face is an edge
        gjk_state.contact_normals.endverts[0, i_wk] = v2
        gjk_state.contact_normals.normal[0, i_wk] = func_safe_normalize(v2 - v1, gjk_info)

        n_normals = 1

    elif n_simplex_verts == 1:
        # If the nearest face is a point, consider every adjacent edge
        # Exhaustive search for the edge normals
        i_f_start = dyn_info.geoms.face_start[i_g]
        i_f_end = dyn_info.geoms.face_end[i_g]
        for i_f in range(i_f_start, i_f_end):
            face = dyn_info.faces.verts_idx[i_f]

            i_v1_ = -1
            if i_v1 == face[0]:
                i_v1_ = 0
            elif i_v1 == face[1]:
                i_v1_ = 1
            elif i_v1 == face[2]:
                i_v1_ = 2

            if i_v1_ != -1:
                # Consider the next vertex of [v1] in the face
                i_v_next_ = (i_v1_ + 1) % 3
                i_v_next = face[i_v_next_]

                # Compute the edge normal
                v_next_local = dyn_info.verts.init_pos[i_v_next]
                v_next = gu.qd_transform_by_trans_quat(v_next_local, pos, quat)
                d = func_safe_normalize(v_next - v1, gjk_info)

                gjk_state.contact_normals.normal[n_normals, i_wk] = d
                gjk_state.contact_normals.endverts[n_normals, i_wk] = v_next

                n_normals += 1
                if n_normals == gjk_info.max_contact_polygon_verts[None]:
                    break

    return n_normals


@qd.func
def func_safe_normalize(v: qd.types.vector(3), gjk_info: GJKInfo):
    """
    Normalize the vector [v] safely.
    """
    norm = v.norm()

    if norm < gjk_info.FLOAT_MIN[None]:
        # If the vector is too small, set it to a default value
        v[0] = 1.0
        v[1] = 0.0
        v[2] = 0.0
    else:
        # Normalize the vector
        inv_norm = 1.0 / norm
        v *= inv_norm
    return v


@qd.func
def func_find_aligned_edge_face(
    i_wk: int, n_edges: int, n_faces: int, gjk_state: GJKState, gjk_info: GJKInfo, is_edge_face: bool
):
    """
    Find if an edge and face from [contact_faces] are aligned.
    """
    aligned_pair = gs.qd_ivec2(0, 0)
    status = RETURN_CODE.FAIL

    # Face-major search order: with several pairs inside tolerance, the reference selects the first candidate
    # sweeping faces in the outer loop, and the manifold follows from the selected pair.
    for i_n_face, i_n_edge in qd.ndrange(n_faces, n_edges):
        normal_edge = gjk_state.contact_faces.normal_a[i_n_edge, i_wk]
        normal_face = gjk_state.contact_faces.normal_b[i_n_face, i_wk]

        if not is_edge_face:
            # The first normal is the edge normal
            normal_edge = gjk_state.contact_faces.normal_b[i_n_edge, i_wk]
        if not is_edge_face:
            # The second normal is the face normal
            normal_face = gjk_state.contact_faces.normal_a[i_n_face, i_wk]

        if qd.abs(normal_edge.dot(normal_face)) < gjk_info.CONTACT_EDGE_TOL[None]:
            aligned_pair[0] = i_n_edge
            aligned_pair[1] = i_n_face
            status = RETURN_CODE.SUCCESS
            break

    return aligned_pair, status


@qd.func
def func_box_face(
    i_g: int,
    i_wk: int,
    i_side: int,
    i_f: int,
    pos: qd.types.vector(3),
    quat: qd.types.vector(4),
    gjk_state: GJKState,
    dyn_info: DynInfo,
):
    """
    Get the face vertices of the box geometry.

    Thread-safety note: Geometry index `i_g` is only used for read-only metadata access
    (geometry size data). It does not access `dyn_state.geoms.pos` or `dyn_state.geoms.quat`.
    """
    g_size_x = dyn_info.geoms.data[i_g][0]
    g_size_y = dyn_info.geoms.data[i_g][1]
    g_size_z = dyn_info.geoms.data[i_g][2]

    # Axis to fix, 0: x, 1: y, 2: z
    i_axis = i_f // 2
    # Side of the fixed axis, 1: positive, -1: negative
    face_sign = 1 - 2 * (i_f & 1)

    n_verts = 4 if i_f >= 0 and i_f < 6 else 0

    verts = qd.Vector([0.0 for _ in range(3 * 4)], dt=gs.qd_float)
    if n_verts:
        for i_v in qd.static(range(4)):
            bit_0 = i_v & 1
            bit_1 = i_v >> 1
            # +1, +1, -1, -1
            sign_u = 1 - 2 * bit_1
            # +1, -1, -1, +1
            sign_v = 1 - 2 * (bit_0 ^ bit_1)

            signs = gs.qd_vec3(0, 0, 0)
            signs[i_axis] = face_sign
            signs[(i_axis + 1) % 3] = sign_u
            # Flip sign_v with the side of the face
            signs[(i_axis + 2) % 3] = sign_v * face_sign

            verts[3 * i_v + 0] = signs[0] * g_size_x
            verts[3 * i_v + 1] = signs[1] * g_size_y
            verts[3 * i_v + 2] = signs[2] * g_size_z

    # Transform the vertices to the global coordinates
    for i_v in range(n_verts):
        v_local = gs.qd_vec3(verts[3 * i_v + 0], verts[3 * i_v + 1], verts[3 * i_v + 2]) * 0.5
        v = gu.qd_transform_by_trans_quat(v_local, pos, quat)
        if i_side == 0:
            gjk_state.contact_faces.pos_a[i_v, i_wk] = v
        else:
            gjk_state.contact_faces.pos_b[i_v, i_wk] = v

    return n_verts


@qd.func
def func_mesh_face(
    i_wk: int,
    i_side: int,
    i_f: int,
    pos: qd.types.vector(3),
    quat: qd.types.vector(4),
    gjk_state: GJKState,
    dyn_info: DynInfo,
):
    """
    Get the face vertices of the mesh.
    """
    n_verts = 3
    for i_v_ in range(n_verts):
        i_v = dyn_info.faces.verts_idx[i_f][i_v_]
        v_local = dyn_info.verts.init_pos[i_v]
        v = gu.qd_transform_by_trans_quat(v_local, pos, quat)
        if i_side == 0:
            gjk_state.contact_faces.pos_a[i_v_, i_wk] = v
        else:
            gjk_state.contact_faces.pos_b[i_v_, i_wk] = v

    return n_verts


@qd.func
def func_set_witness_pair(
    i_wk: int,
    i_witness: int,
    witness: qd.types.vector(3),
    approx_dir: qd.types.vector(3),
    gjk_state: GJKState,
    is_edge_a: bool,
):
    # The clipped points lie on the subject face, which belongs to geom b except when the edge of geom a was the subject
    # (is_edge_a): the reference swaps the witness pair in that case so each point stays on its own geom.
    witness_clip = witness - approx_dir
    if is_edge_a:
        gjk_state.witness.point_a[i_witness, i_wk] = witness
        gjk_state.witness.point_b[i_witness, i_wk] = witness_clip
    else:
        gjk_state.witness.point_a[i_witness, i_wk] = witness_clip
        gjk_state.witness.point_b[i_witness, i_wk] = witness


@qd.func
def func_clip_polygon(
    i_wk: int,
    n_verts_a: int,
    n_verts_b: int,
    max_contacts_per_pair: int,
    normal: qd.types.vector(3),
    approx_dir: qd.types.vector(3),
    gjk_state: GJKState,
    gjk_info: GJKInfo,
    is_edge_a: bool,
):
    """
    Clip a polygon against the another polygon using Sutherland-Hodgman algorithm.

    Parameters:
    ----------
    max_contacts_per_pair: int
        Contact budget of the pair; a clipped polygon with more vertices reduces to its maximum-area quadrilateral
        when the budget is below 5, and truncates to the budget otherwise.
    normal: qd.types.vector(3)
        The normal of the clipping polygon.
    approx_dir: qd.types.vector(3)
        Preferred separation direction for the clipping.
    """
    i_side_clip = 1 if is_edge_a else 0
    n_verts_clip = n_verts_a if i_side_clip == 0 else n_verts_b

    # The clipping polygon should be at least a triangle
    if n_verts_clip >= 3:
        # For each edge of the clipping polygon, find the half-plane that is defined by the edge and the normal.
        # The normal of half-plane is perpendicular to the edge and face normal.
        for i_edge in range(n_verts_clip):
            v1 = gjk_state.contact_faces.pos_a[i_edge, i_wk]
            v2 = gjk_state.contact_faces.pos_a[(i_edge + 1) % n_verts_clip, i_wk]
            v3 = gjk_state.contact_faces.pos_a[(i_edge + 2) % n_verts_clip, i_wk]

            if i_side_clip == 1:
                v1 = gjk_state.contact_faces.pos_b[i_edge, i_wk]
                v2 = gjk_state.contact_faces.pos_b[(i_edge + 1) % n_verts_clip, i_wk]
                v3 = gjk_state.contact_faces.pos_b[(i_edge + 2) % n_verts_clip, i_wk]

            # Plane normal
            normal_edge = (v2 - v1).cross(normal)

            # Reorient normal if needed
            is_v3_inside = func_is_in_halfspace(v1, normal_edge, v3, gjk_info)
            if not is_v3_inside:
                normal_edge = -normal_edge

            gjk_state.contact_halfspaces.normal[i_edge, i_wk] = normal_edge

            # Plane distance
            gjk_state.contact_halfspaces.dist[i_edge, i_wk] = v1.dot(normal_edge)

        # Initialize buffers to store the clipped polygons
        polygons_n_verts = gs.qd_ivec2(0, 0)
        polygons_n_verts[0] = n_verts_b if i_side_clip == 0 else n_verts_a

        # These values are swapped during the clipping process.
        i_poly, i_poly_next = 0, 1

        for i_v in range(polygons_n_verts[i_poly]):
            if i_side_clip == 0:
                gjk_state.contact_clipped_polygons[i_poly, i_v, i_wk] = gjk_state.contact_faces.pos_b[i_v, i_wk]
            else:
                gjk_state.contact_clipped_polygons[i_poly, i_v, i_wk] = gjk_state.contact_faces.pos_a[i_v, i_wk]

        # For each edge of the clipping polygon, clip the subject polygon against it.
        # Here we use the Sutherland-Hodgman algorithm.
        for i_edge in range(n_verts_clip):
            # Get the point [v_clip] on the clipping polygon edge,
            # and the normal [normal_edge] of the half-plane defined by the edge.
            v_clip = gjk_state.contact_faces.pos_a[i_edge, i_wk]
            if i_side_clip == 1:
                v_clip = gjk_state.contact_faces.pos_b[i_edge, i_wk]
            normal_edge = gjk_state.contact_halfspaces.normal[i_edge, i_wk]
            dist = gjk_state.contact_halfspaces.dist[i_edge, i_wk]

            for i_v in range(polygons_n_verts[i_poly]):
                # Get edge [v1, v2] of the subject polygon
                v1 = gjk_state.contact_clipped_polygons[i_poly, i_v, i_wk]
                v2 = gjk_state.contact_clipped_polygons[i_poly, (i_v + 1) % polygons_n_verts[i_poly], i_wk]

                # Determine if v1 and v2 are inside or outside the half-plane
                is_v1_inside = func_is_in_halfspace(v_clip, normal_edge, v1, gjk_info)
                is_v2_inside = func_is_in_halfspace(v_clip, normal_edge, v2, gjk_info)

                # Edge entirely outside the clipping edge, skip
                if not is_v1_inside and not is_v2_inside:
                    continue

                # Edge entirely inside the clipping edge, add v2 to the clipped polygon
                if is_v1_inside and is_v2_inside:
                    gjk_state.contact_clipped_polygons[i_poly_next, polygons_n_verts[i_poly_next], i_wk] = v2
                    polygons_n_verts[i_poly_next] += 1
                    continue

                # Edge intersects the half-plane, add the intersection point
                t, intersection = func_plane_intersect(normal_edge, dist, v1, v2, gjk_info)
                if t >= 0 and t <= 1:
                    gjk_state.contact_clipped_polygons[i_poly_next, polygons_n_verts[i_poly_next], i_wk] = intersection
                    polygons_n_verts[i_poly_next] += 1

                # If v2 is inside the half-plane, add it to the clipped polygon
                if is_v2_inside:
                    gjk_state.contact_clipped_polygons[i_poly_next, polygons_n_verts[i_poly_next], i_wk] = v2
                    polygons_n_verts[i_poly_next] += 1

            # Swap the buffers for the next edge clipping
            i_poly, i_poly_next = i_poly_next, i_poly

            # Reset the next clipped polygon count
            polygons_n_verts[i_poly_next] = 0

        n_verts_clipped = polygons_n_verts[i_poly]
        n_verts_subject = n_verts_b if i_side_clip == 0 else n_verts_a

        if n_verts_clipped >= 1:
            if max_contacts_per_pair < 5 and n_verts_clipped > 4:
                # Approximate the clipped polygon with a convex quadrilateral
                gjk_state.n_witnesses[i_wk] = 4
                quad_best = func_approximate_polygon_with_quad(i_wk, i_poly, n_verts_clipped, gjk_state)

                for i_witness in range(4):
                    witness = gjk_state.contact_clipped_polygons[i_poly, quad_best[i_witness], i_wk]
                    func_set_witness_pair(i_wk, i_witness, witness, approx_dir, gjk_state, is_edge_a)

            elif n_verts_clipped > max_contacts_per_pair:
                # If the number of contacts exceeds the budget, only use the first [max_contacts_per_pair] contacts.
                gjk_state.n_witnesses[i_wk] = max_contacts_per_pair

                for i_v in range(max_contacts_per_pair):
                    witness = gjk_state.contact_clipped_polygons[i_poly, i_v, i_wk]
                    func_set_witness_pair(i_wk, i_v, witness, approx_dir, gjk_state, is_edge_a)

            elif n_verts_subject == 2 and n_verts_clipped > 2:
                # An edge subject reduces to its two most distant clipped vertices, like the reference does: the
                # clipping may return spurious interior points on the segment.
                i_v_best, j_v_best = 0, 1
                dist_sq_max = gs.qd_float(0.0)
                for i_v in range(n_verts_clipped):
                    for j_v in range(i_v + 1, n_verts_clipped):
                        diff = (
                            gjk_state.contact_clipped_polygons[i_poly, j_v, i_wk]
                            - gjk_state.contact_clipped_polygons[i_poly, i_v, i_wk]
                        )
                        dist_sq = diff.dot(diff)
                        if dist_sq > dist_sq_max:
                            dist_sq_max = dist_sq
                            i_v_best = i_v
                            j_v_best = j_v
                gjk_state.n_witnesses[i_wk] = 2
                func_set_witness_pair(
                    i_wk,
                    0,
                    gjk_state.contact_clipped_polygons[i_poly, i_v_best, i_wk],
                    approx_dir,
                    gjk_state,
                    is_edge_a,
                )
                func_set_witness_pair(
                    i_wk,
                    1,
                    gjk_state.contact_clipped_polygons[i_poly, j_v_best, i_wk],
                    approx_dir,
                    gjk_state,
                    is_edge_a,
                )

            else:
                # Every clipped vertex is a contact, in polygon order, duplicates included, like the reference.
                gjk_state.n_witnesses[i_wk] = n_verts_clipped
                for i_v in range(n_verts_clipped):
                    witness = gjk_state.contact_clipped_polygons[i_poly, i_v, i_wk]
                    func_set_witness_pair(i_wk, i_v, witness, approx_dir, gjk_state, is_edge_a)


@qd.func
def func_is_in_halfspace(
    v_plane: qd.types.vector(3), normal: qd.types.vector(3), v: qd.types.vector(3), gjk_info: GJKInfo
):
    """
    Return whether the point [v] is inside the half-space defined by the plane with normal [normal] and point [v_plane].
    """
    return (v - v_plane).dot(normal) > -gjk_info.FLOAT_MIN[None]


@qd.func
def func_plane_intersect(
    normal: qd.types.vector(3), dist: float, v1: qd.types.vector(3), v2: qd.types.vector(3), gjk_info: GJKInfo
):
    """
    Compute the intersection point of the line segment [v1, v2]
    with the plane defined by the normal [normal] and distance [dist].

    v1 + t * (v2 - v1) = intersection point

    Return:
    -------
    t: float
        The parameter t that defines the intersection point on the line segment.
    """
    t = gjk_info.FLOAT_MAX[None]
    intersection = gs.qd_vec3(0, 0, 0)

    dir = v2 - v1
    normal_dot = normal.dot(dir)
    if qd.abs(normal_dot) > gjk_info.FLOAT_MIN[None]:
        t = (dist - normal.dot(v1)) / normal_dot
        if t >= 0 and t <= 1:
            intersection = v1 + t * dir

    return t, intersection


@qd.func
def func_approximate_polygon_with_quad(i_wk: int, i_poly: int, n_verts: int, gjk_state: GJKState):
    """
    Find a convex quadrilateral that approximates the given N-gon [i_poly], as the four polygon vertices forming
    the maximum-area quadrilateral.

    Vertex [i_v1] sweeps the polygon once; on every gain from advancing [i_v4], vertices [i_v3] then [i_v2] are chased
    forward while they keep improving the area, and the best quadrilateral seen anywhere in the sweep is returned.
    """
    i_v2, i_v3, i_v4 = 1, 2, 3
    quad_best = gs.qd_ivec4(0, 1, 2, 3)
    area = func_quadrilateral_area(i_wk, i_poly, 0, 1, 2, 3, gjk_state)

    for i_v1 in range(n_verts):
        is_improving = True
        while is_improving:
            area_next = func_quadrilateral_area(i_wk, i_poly, i_v1, i_v2, i_v3, (i_v4 + 1) % n_verts, gjk_state)
            if area_next <= area:
                is_improving = False
            else:
                area = area_next
                i_v4 = (i_v4 + 1) % n_verts
                quad_best = gs.qd_ivec4(i_v1, i_v2, i_v3, i_v4)
                is_improving_v3 = True
                while is_improving_v3:
                    area_next = func_quadrilateral_area(i_wk, i_poly, i_v1, i_v2, (i_v3 + 1) % n_verts, i_v4, gjk_state)
                    if area_next <= area:
                        is_improving_v3 = False
                    else:
                        area = area_next
                        i_v3 = (i_v3 + 1) % n_verts
                        quad_best = gs.qd_ivec4(i_v1, i_v2, i_v3, i_v4)
                is_improving_v2 = True
                while is_improving_v2:
                    area_next = func_quadrilateral_area(i_wk, i_poly, i_v1, (i_v2 + 1) % n_verts, i_v3, i_v4, gjk_state)
                    if area_next <= area:
                        is_improving_v2 = False
                    else:
                        area = area_next
                        i_v2 = (i_v2 + 1) % n_verts
                        quad_best = gs.qd_ivec4(i_v1, i_v2, i_v3, i_v4)
        # Keep the running vertices distinct before the next sweep step.
        if i_v2 == i_v1:
            i_v2 = (i_v2 + 1) % n_verts
            if i_v3 == i_v2:
                i_v3 = (i_v3 + 1) % n_verts
                if i_v4 == i_v3:
                    i_v4 = (i_v4 + 1) % n_verts

    return quad_best


@qd.func
def func_quadrilateral_area(i_wk: int, i_poly: int, i_v1: int, i_v2: int, i_v3: int, i_v4: int, gjk_state: GJKState):
    """
    Compute the area of the quadrilateral formed by vertices [i_v1, i_v2, i_v3, i_v4] of the clipped polygon [i_poly].
    """
    v1 = gjk_state.contact_clipped_polygons[i_poly, i_v1, i_wk]
    v2 = gjk_state.contact_clipped_polygons[i_poly, i_v2, i_wk]
    v3 = gjk_state.contact_clipped_polygons[i_poly, i_v3, i_wk]
    v4 = gjk_state.contact_clipped_polygons[i_poly, i_v4, i_wk]
    normal = (v4 - v1).cross(v2 - v4) + (v3 - v2).cross(v1 - v3)

    return 0.5 * normal.norm()
