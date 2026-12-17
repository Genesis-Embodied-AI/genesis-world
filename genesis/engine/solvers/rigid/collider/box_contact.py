"""
Box collision contact detection functions.

This module contains specialized contact detection algorithms for box geometries:
- Plane-box contact detection
- Sphere-box contact detection
- Box-box contact detection (MuJoCo algorithm)
"""

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from . import support_field
from .contact import func_add_contact, func_compute_geom_pair_scale, func_rotaxis, func_rotmatx
from .data import ColliderInfo, ColliderState


@qd.func
def func_sphere_box_contact(
    i_ga: int,
    i_gb: int,
    pos_a: qd.types.vector(3),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
):
    """
    Analytical sphere-box collision detection.

    Reduces to finding the closest point on the box (in the box's local frame) to the sphere center,
    then comparing the distance to the sphere radius. Produces an exact normal aligned with one of the
    box's face axes, avoiding the small tilt that MPR/GJK introduces for shallow contacts.

    Parameters
    ----------
    pos_a : Position of geom a (may be perturbed for multi-contact).
    pos_b, quat_b : Position and orientation of geom b (may be perturbed for multi-contact).
    """
    EPS = rigid_info.EPS[None]

    # Caller guarantees sphere is i_ga and box is i_gb (geoms are sorted by ascending type).
    sphere_radius = dyn_info.geoms.data[i_ga][0]
    box_half_size = qd.Vector(
        [0.5 * dyn_info.geoms.data[i_gb][0], 0.5 * dyn_info.geoms.data[i_gb][1], 0.5 * dyn_info.geoms.data[i_gb][2]],
        dt=gs.qd_float,
    )

    # Express the sphere center in the box's local frame
    center_local = gu.qd_inv_transform_by_trans_quat(pos_a, pos_b, quat_b)

    # Closest point on the box to the sphere center, in the box's local frame
    point_local = qd.Vector(
        [
            qd.math.clamp(center_local[0], -box_half_size[0], box_half_size[0]),
            qd.math.clamp(center_local[1], -box_half_size[1], box_half_size[1]),
            qd.math.clamp(center_local[2], -box_half_size[2], box_half_size[2]),
        ],
        dt=gs.qd_float,
    )
    diff_local = center_local - point_local
    dist_sq = diff_local.dot(diff_local)

    is_col = False
    normal_unit = qd.Vector([1.0, 0.0, 0.0], dt=gs.qd_float)
    contact_pos = qd.Vector.zero(gs.qd_float, 3)
    penetration = gs.qd_float(0.0)

    if dist_sq < sphere_radius * sphere_radius:
        is_col = True
        normal_local = qd.Vector([1.0, 0.0, 0.0], dt=gs.qd_float)
        if dist_sq > EPS:
            # Sphere center outside the box, normal points from box surface to sphere center
            dist = qd.sqrt(dist_sq)
            normal_local = diff_local / dist
            penetration = sphere_radius - dist
        else:
            # Sphere center inside the box. Its gap to the nearest face on axis i is
            # box_half_size[i] - |center_local[i]|. The smallest of those three gaps picks the contact axis, with the
            # normal sign determined by which side the sphere center is on.
            gaps = box_half_size - qd.abs(center_local)
            sign_x = gs.qd_float(1.0) if center_local[0] >= 0.0 else gs.qd_float(-1.0)
            sign_y = gs.qd_float(1.0) if center_local[1] >= 0.0 else gs.qd_float(-1.0)
            sign_z = gs.qd_float(1.0) if center_local[2] >= 0.0 else gs.qd_float(-1.0)
            normal_local = qd.Vector([sign_x, 0.0, 0.0], dt=gs.qd_float)
            gap_min = gaps[0]
            if gaps[1] < gap_min:
                gap_min = gaps[1]
                normal_local = qd.Vector([0.0, sign_y, 0.0], dt=gs.qd_float)
            if gaps[2] < gap_min:
                gap_min = gaps[2]
                normal_local = qd.Vector([0.0, 0.0, sign_z], dt=gs.qd_float)
            penetration = sphere_radius + gap_min

        normal_unit = gu.qd_transform_by_quat(normal_local, quat_b)
        contact_pos = pos_a - (sphere_radius - 0.5 * penetration) * normal_unit

    return is_col, normal_unit, contact_pos, penetration


@qd.func
def func_plane_box_contact(
    i_ga: int,
    i_gb: int,
    i_b: int,
    i_pair_: int,
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    errno: qd.Tensor,
):
    pos_a, quat_a = dyn_state.geoms.pos[i_ga, i_b], dyn_state.geoms.quat[i_ga, i_b]
    pos_b, quat_b = dyn_state.geoms.pos[i_gb, i_b], dyn_state.geoms.quat[i_gb, i_b]

    plane_dir_local = qd.Vector(
        [dyn_info.geoms.data[i_ga][0], dyn_info.geoms.data[i_ga][1], dyn_info.geoms.data[i_ga][2]], dt=gs.qd_float
    )
    plane_dir = gu.qd_transform_by_quat_fast(plane_dir_local, quat_a)
    normal = -plane_dir.normalized()

    v, v_local, _, _ = support_field._func_support_box(i_gb, normal, pos_b, quat_b, dyn_info)
    penetration = normal.dot(v - pos_a)

    if penetration > 0.0:
        contact_pos = v - 0.5 * penetration * normal
        i_c_added = func_add_contact(
            i_ga,
            i_gb,
            i_b,
            i_pair_,
            normal,
            contact_pos,
            penetration,
            dyn_state,
            collider_state,
            dyn_info,
            rigid_info,
            collider_info,
            use_atomic=False,
            errno=errno,
        )
        if qd.static(rigid_config.requires_grad):
            if i_c_added >= 0:
                collider_state.diff_contact_input.geom_a_idx[i_c_added, i_b] = i_ga
                collider_state.diff_contact_input.geom_b_idx[i_c_added, i_b] = i_gb
                collider_state.diff_contact_input.core_local[i_c_added, i_b] = v_local
                collider_state.diff_contact_input.has_zero_penetration[i_c_added, i_b] = False
                collider_state.diff_contact_input.ref_idx[i_c_added, i_b] = i_c_added
                collider_state.diff_contact_input.is_valid[i_c_added, i_b] = 1

        if qd.static(rigid_config.enable_multi_contact):
            n_contacts = 1
            contact_pos_0 = contact_pos
            tolerance = collider_info.MC_TOLERANCE[None] * func_compute_geom_pair_scale(
                i_ga, i_gb, dyn_info, rigid_info
            )
            for i_v in range(dyn_info.geoms.vert_start[i_gb], dyn_info.geoms.vert_end[i_gb]):
                # Plane-box pairs are sized with the convex cap (they are not in the large-contact mask), so the
                # emission must stay within it to avoid overflowing a buffer allocated as a convex pair.
                if n_contacts < qd.static(collider_config.max_contacts_per_convex_pair):
                    pos_corner_local = dyn_info.verts.init_pos[i_v]
                    pos_corner = gu.qd_transform_by_trans_quat_fast(pos_corner_local, pos_b, quat_b)
                    penetration = normal.dot(pos_corner - pos_a)
                    if penetration > 0.0:
                        contact_pos = pos_corner - 0.5 * penetration * normal
                        if (contact_pos - contact_pos_0).norm() > tolerance:
                            i_c_added = func_add_contact(
                                i_ga,
                                i_gb,
                                i_b,
                                i_pair_,
                                normal,
                                contact_pos,
                                penetration,
                                dyn_state,
                                collider_state,
                                dyn_info,
                                rigid_info,
                                collider_info,
                                use_atomic=False,
                                errno=errno,
                            )
                            if qd.static(rigid_config.requires_grad):
                                if i_c_added >= 0:
                                    collider_state.diff_contact_input.geom_a_idx[i_c_added, i_b] = i_ga
                                    collider_state.diff_contact_input.geom_b_idx[i_c_added, i_b] = i_gb
                                    collider_state.diff_contact_input.core_local[i_c_added, i_b] = pos_corner_local
                                    collider_state.diff_contact_input.has_zero_penetration[i_c_added, i_b] = False
                                    collider_state.diff_contact_input.ref_idx[i_c_added, i_b] = i_c_added
                                    collider_state.diff_contact_input.is_valid[i_c_added, i_b] = 1
                            n_contacts = n_contacts + 1


@qd.func
def func_box_box_contact(
    i_ga: int,
    i_gb: int,
    i_b: int,
    i_pair_: int,
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    collider_config: qd.template(),
    errno: qd.Tensor,
):
    """
    Use Mujoco's box-box contact detection algorithm for more stable collision detection.

    The compilation and running time of this function is longer than the MPR-based contact detection.

    Algorithm is from

    https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_collision_box.c
    """
    EPS = rigid_info.EPS[None]

    n_points = 0
    axis_code = -1
    margin = gs.qd_float(0.0)
    is_return = False
    edge_signs_a, edge_signs_b = 0, 0
    is_normal_flipped = 0
    axis = qd.Vector.zero(gs.qd_float, 3)
    R_face_box = qd.Matrix.zero(gs.qd_float, 3, 3)

    pos_a = dyn_state.geoms.pos[i_ga, i_b]
    pos_b = dyn_state.geoms.pos[i_gb, i_b]
    quat_a = dyn_state.geoms.quat[i_ga, i_b]
    quat_b = dyn_state.geoms.quat[i_gb, i_b]

    half_a = (
        qd.Vector(
            [dyn_info.geoms.data[i_ga][0], dyn_info.geoms.data[i_ga][1], dyn_info.geoms.data[i_ga][2]], dt=gs.qd_float
        )
        / 2
    )
    half_b = (
        qd.Vector(
            [dyn_info.geoms.data[i_gb][0], dyn_info.geoms.data[i_gb][1], dyn_info.geoms.data[i_gb][2]], dt=gs.qd_float
        )
        / 2
    )

    R_a, R_b = gu.qd_quat_to_R(quat_a, EPS), gu.qd_quat_to_R(quat_b, EPS)

    pos_ab = R_a.transpose() @ (pos_b - pos_a)
    pos_ba = R_b.transpose() @ (pos_a - pos_b)

    R_ab = R_a.transpose() @ R_b
    R_ba = R_ab.transpose()

    R_ab_abs = qd.abs(R_ab)
    R_ba_abs = qd.abs(R_ba)

    proj_len_b = R_ab_abs @ half_b
    proj_len_a = R_ab_abs.transpose() @ half_a
    penetration = margin
    for i in qd.static(range(3)):
        penetration = penetration + half_a[i] * 3 + half_b[i] * 3
    for i in qd.static(range(3)):
        overlap_a = -qd.abs(pos_ab[i]) + half_a[i] + proj_len_b[i]
        overlap_b = -qd.abs(pos_ba[i]) + half_b[i] + proj_len_a[i]

        if (overlap_a < -margin) or (overlap_b < -margin):
            is_return = True

        if overlap_a < penetration:
            penetration = overlap_a
            axis_code = i + 3 * (pos_ab[i] < 0) + 0

        if overlap_b < penetration:
            penetration = overlap_b
            axis_code = i + 3 * (pos_ba[i] < 0) + 6
    normal_edge = qd.Vector([0.0, 0.0, 0.0], dt=gs.qd_float)
    for i, j in qd.static(qd.ndrange(3, 3)):
        x = R_ba[j, 0]
        y = R_ba[j, 1]
        z = R_ba[j, 2]
        axis_cross = qd.Vector.zero(gs.qd_float, 3)
        if i == 0:
            axis_cross = qd.Vector([0.0, -z, +y], dt=gs.qd_float)
        elif i == 1:
            axis_cross = qd.Vector([+z, 0.0, -x], dt=gs.qd_float)
        else:
            axis_cross = qd.Vector([-y, +x, 0.0], dt=gs.qd_float)

        axis_norm = axis_cross.norm()
        axis = axis_cross / axis_norm
        if axis_norm >= EPS:
            offset = pos_ab.dot(axis)

            # The overlap is computed by projecting both boxes on the normalized axis. Deriving it from the rotation
            # instead divides its rounding errors by the norm of a nearly vanishing cross product, which lets a
            # nearly parallel edge pair report less overlap than a face normal and win the separating axis test.
            overlap = gs.qd_float(0.0)
            for k in qd.static(range(3)):
                overlap = overlap + half_a[k] * qd.abs(axis[k]) + half_b[k] * qd.abs(axis.dot(R_ab[:, k]))
            overlap = overlap - qd.abs(offset)

            if overlap < -margin:
                is_return = True

            if overlap < penetration * (1.0 - 1e-12):
                penetration = overlap
                edge_signs_a = 0
                for k in qd.static(range(3)):
                    if (k != i) and ((axis[k] > 0) ^ (offset < 0)):
                        edge_signs_a = edge_signs_a + (1 << k)

                edge_signs_b = 0
                for k in qd.static(range(3)):
                    if k != j:
                        i_axis = i
                        j_axis = 3 - k - j
                        if k - j > 3:
                            i_axis = i_axis - 1
                            j_axis = j_axis + 3
                        if (R_ab[i_axis, j_axis] > 0) ^ (offset < 0) ^ (qd.raw_mod(k - j + 3, 3) == 1):
                            edge_signs_b = edge_signs_b + (1 << k)

                axis_code = 12 + i * 3 + j
                normal_edge = axis
                is_normal_flipped = offset < 0
    if axis_code == -1:
        is_return = True

    if not is_return:
        if axis_code < 12:
            i_f = axis_code % 6
            is_ref_b = axis_code // 6

            if i_f == 0:
                R_face_box[0, 2] = -1
                R_face_box[1, 1] = +1
                R_face_box[2, 0] = +1
            elif i_f == 1:
                R_face_box[0, 0] = +1
                R_face_box[1, 2] = -1
                R_face_box[2, 1] = +1
            elif i_f == 2:
                R_face_box[0, 0] = +1
                R_face_box[1, 1] = +1
                R_face_box[2, 2] = +1
            elif i_f == 3:
                R_face_box[0, 2] = +1
                R_face_box[1, 1] = +1
                R_face_box[2, 0] = -1
            elif i_f == 4:
                R_face_box[0, 0] = +1
                R_face_box[1, 2] = +1
                R_face_box[2, 1] = -1
            elif i_f == 5:
                R_face_box[0, 0] = -1
                R_face_box[1, 1] = +1
                R_face_box[2, 2] = -1

            i_axis_x = 0
            i_axis_y = 1
            i_axis_z = 2
            sign_x = sign_y = sign_z = 1
            if i_f == 0:
                i_axis_x = 2
                sign_x = -1
                i_axis_z = 0
            elif i_f == 1:
                i_axis_y = 2
                sign_y = -1
                i_axis_z = 1
            elif i_f == 3:
                i_axis_x = 2
                i_axis_z = 0
                sign_z = -1
            elif i_f == 4:
                i_axis_y = 2
                i_axis_z = 1
                sign_z = -1
            elif i_f == 5:
                sign_x = -1
                sign_z = -1

            R_inc = qd.Matrix.zero(gs.qd_float, 3, 3)
            pos_inc = qd.Vector.zero(gs.qd_float, 3)
            half_inc = qd.Vector.zero(gs.qd_float, 3)
            half_ref_signed = qd.Vector.zero(gs.qd_float, 3)
            if is_ref_b:
                R_inc = R_face_box @ R_ab.transpose()
                pos_inc = func_rotaxis(i_axis_x, i_axis_y, i_axis_z, pos_ba, sign_x, sign_y, sign_z)
                half_ref_signed = func_rotaxis(i_axis_x, i_axis_y, i_axis_z, half_b, sign_x, sign_y, sign_z)
                half_inc = half_a
            else:
                R_inc = func_rotmatx(i_axis_x, i_axis_y, i_axis_z, R_ab, sign_x, sign_y, sign_z)
                pos_inc = func_rotaxis(i_axis_x, i_axis_y, i_axis_z, pos_ab, sign_x, sign_y, sign_z)
                half_ref_signed = func_rotaxis(i_axis_x, i_axis_y, i_axis_z, half_a, sign_x, sign_y, sign_z)
                half_inc = half_b

            R_inc_T = R_inc.transpose()
            half_ref = qd.abs(half_ref_signed)
            x_max = half_ref[0]
            y_max = half_ref[1]
            z_max = half_ref[2]
            corner_deep = pos_inc
            corner_deep[2] = pos_inc[2] - z_max

            corner_signs = 0

            for i in qd.static(range(3)):
                if R_inc[2, i] < 0:
                    corner_signs = corner_signs + (1 << i)

            for i in qd.static(range(3)):
                corner_deep = corner_deep + R_inc_T[i, :] * half_inc[i] * (1 if (corner_signs & (1 << i)) else -1)

            n_pts, n_lines = 0, 0
            collider_state.box_inc_face[n_pts, i_b] = corner_deep
            n_pts = n_pts + 1

            for i in qd.static(range(3)):
                if qd.abs(R_inc[2, i]) < 0.5:
                    collider_state.box_inc_face[n_pts, i_b] = (
                        R_inc_T[i, :] * half_inc[i] * (-2 if (corner_signs & (1 << i)) else 2)
                    )
                    n_pts = n_pts + 1

            collider_state.box_inc_face[3, i_b] = (
                collider_state.box_inc_face[0, i_b] + collider_state.box_inc_face[1, i_b]
            )
            collider_state.box_inc_face[4, i_b] = (
                collider_state.box_inc_face[0, i_b] + collider_state.box_inc_face[2, i_b]
            )
            collider_state.box_inc_face[5, i_b] = (
                collider_state.box_inc_face[3, i_b] + collider_state.box_inc_face[2, i_b]
            )

            if n_pts > 1:
                collider_state.box_inc_edges[n_lines, i_b][0:3] = collider_state.box_inc_face[0, i_b]
                collider_state.box_inc_edges[n_lines, i_b][3:6] = collider_state.box_inc_face[1, i_b]
                n_lines = n_lines + 1

            if n_pts > 2:
                collider_state.box_inc_edges[n_lines, i_b][0:3] = collider_state.box_inc_face[0, i_b]
                collider_state.box_inc_edges[n_lines, i_b][3:6] = collider_state.box_inc_face[2, i_b]
                n_lines = n_lines + 1

                collider_state.box_inc_edges[n_lines, i_b][0:3] = collider_state.box_inc_face[3, i_b]
                collider_state.box_inc_edges[n_lines, i_b][3:6] = collider_state.box_inc_face[2, i_b]
                n_lines = n_lines + 1

                collider_state.box_inc_edges[n_lines, i_b][0:3] = collider_state.box_inc_face[4, i_b]
                collider_state.box_inc_edges[n_lines, i_b][3:6] = collider_state.box_inc_face[1, i_b]
                n_lines = n_lines + 1

            for i_line in range(n_lines):
                for i in qd.static(range(2)):
                    origin_x = collider_state.box_inc_edges[i_line, i_b][0 + i]
                    dx = collider_state.box_inc_edges[i_line, i_b][3 + i]
                    origin_y = collider_state.box_inc_edges[i_line, i_b][1 - i]
                    dy = collider_state.box_inc_edges[i_line, i_b][4 - i]
                    if qd.abs(dx) > EPS:
                        for i_bound in qd.static(range(2)):
                            sign = 2 * i_bound - 1
                            x = half_ref[i] * sign
                            t = (x - origin_x) / dx
                            if 0 <= t and t <= 1:
                                y = origin_y + dy * t
                                if qd.abs(y) <= half_ref[1 - i]:
                                    collider_state.box_points[n_points, i_b] = (
                                        collider_state.box_inc_edges[i_line, i_b][0:3]
                                        + collider_state.box_inc_edges[i_line, i_b][3:6] * t
                                    )
                                    n_points = n_points + 1
            x1 = collider_state.box_inc_face[1, i_b][0]
            x2 = collider_state.box_inc_face[2, i_b][0]
            y1 = collider_state.box_inc_face[1, i_b][1]
            y2 = collider_state.box_inc_face[2, i_b][1]
            det = x1 * y2 - x2 * y1

            if n_pts > 2:
                for i_corner in qd.static(range(4)):
                    corner_x = x_max if (i_corner // 2) else -x_max
                    corner_y = y_max if (i_corner % 2) else -y_max

                    x = corner_x - collider_state.box_inc_face[0, i_b][0]
                    y = corner_y - collider_state.box_inc_face[0, i_b][1]

                    t = (x * y2 - y * x2) / det
                    s = (y * x1 - x * y1) / det

                    if 0 < t and t < 1 and 0 < s and s < 1:
                        collider_state.box_points[n_points, i_b] = qd.Vector(
                            [
                                corner_x,
                                corner_y,
                                collider_state.box_inc_face[0, i_b][2]
                                + t * collider_state.box_inc_face[1, i_b][2]
                                + s * collider_state.box_inc_face[2, i_b][2],
                            ]
                        )
                        n_points = n_points + 1

            # The deepest corner of the incident box is the sole candidate of a vertex lying on the face. Otherwise a
            # corner is a patch vertex only inside the reference face, as exactly aligned faces tie all their corners.
            for i_corner in range(1 << (n_pts - 1)):
                corner = collider_state.box_inc_face[0 if i_corner == 0 else i_corner + 2, i_b]
                if n_pts == 1 or not (
                    corner[0] <= -x_max or corner[0] >= x_max or corner[1] <= -y_max or corner[1] >= y_max
                ):
                    collider_state.box_points[n_points, i_b] = corner
                    n_points = n_points + 1
            n_points_clipped = n_points
            n_points = 0

            for i_point in range(n_points_clipped):
                if collider_state.box_points[i_point, i_b][2] <= margin:
                    collider_state.box_points[n_points, i_b] = collider_state.box_points[i_point, i_b]
                    collider_state.box_dist[n_points, i_b] = collider_state.box_points[n_points, i_b][2]
                    collider_state.box_points[n_points, i_b][2] = collider_state.box_points[n_points, i_b][2] * 0.5
                    n_points = n_points + 1
            R_face = (R_b if is_ref_b else R_a) @ R_face_box.transpose()
            pos_face = pos_b if is_ref_b else pos_a
            normal_ab = (-1 if is_ref_b else 1) * R_face[:, 2]

            n_added = 0
            i_c_start = collider_state.n_contacts[i_b]
            for i_point in range(n_points):
                if n_added < qd.static(collider_config.max_contacts_per_nonconvex_pair):
                    dist = collider_state.box_dist[i_point, i_b]
                    collider_state.box_points[i_point, i_b][2] = collider_state.box_points[i_point, i_b][2] + z_max
                    contact_pos = pos_face + R_face @ collider_state.box_points[i_point, i_b]

                    # Filter out redundant contact points
                    is_valid = True
                    for i_c_ in range(n_added):
                        i_c = i_c_start + i_c_
                        if (qd.abs(contact_pos - collider_state.contact_data.pos[i_c, i_b]) < EPS).all():
                            is_valid = False

                    if is_valid:
                        func_add_contact(
                            i_ga,
                            i_gb,
                            i_b,
                            i_pair_,
                            -normal_ab,
                            contact_pos,
                            -dist,
                            dyn_state,
                            collider_state,
                            dyn_info,
                            rigid_info,
                            collider_info,
                            use_atomic=False,
                            errno=errno,
                        )
                        n_added = n_added + 1
        else:
            i_axis = (axis_code - 12) // 3
            j_axis = (axis_code - 12) % 3

            j_axis1, j_axis2 = 0, 0
            i_axis1, i_axis2 = 0, 0

            if j_axis == 0:
                j_axis1, j_axis2 = 1, 2
            elif j_axis == 1:
                j_axis1, j_axis2 = 0, 2
            elif j_axis == 2:
                j_axis1, j_axis2 = 1, 0

            if i_axis == 0:
                i_axis1, i_axis2 = 1, 2
            elif i_axis == 1:
                i_axis1, i_axis2 = 0, 2
            elif i_axis == 2:
                i_axis1, i_axis2 = 1, 0
            if R_ab_abs[i_axis, j_axis1] < R_ab_abs[i_axis, j_axis2]:
                j_axis1 = j_axis2
                j_axis2 = 3 - j_axis - j_axis1

            if R_ba_abs[j_axis, i_axis1] < R_ba_abs[j_axis, i_axis2]:
                i_axis1 = i_axis2
                i_axis2 = 3 - i_axis - i_axis1

            i_f = 0
            if edge_signs_a & (1 << i_axis2):
                i_f = i_axis2
            else:
                i_f = i_axis2 + 3

            R_face_box.fill(0.0)
            if i_f == 0:
                R_face_box[0, 2], R_face_box[1, 1], R_face_box[2, 0] = -1, +1, +1
            elif i_f == 1:
                R_face_box[0, 0], R_face_box[1, 2], R_face_box[2, 1] = +1, -1, +1
            elif i_f == 2:
                R_face_box[0, 0], R_face_box[1, 1], R_face_box[2, 2] = +1, +1, +1
            elif i_f == 3:
                R_face_box[0, 2], R_face_box[1, 1], R_face_box[2, 0] = +1, +1, -1
            elif i_f == 4:
                R_face_box[0, 0], R_face_box[1, 2], R_face_box[2, 1] = +1, +1, -1
            elif i_f == 5:
                R_face_box[0, 0], R_face_box[1, 1], R_face_box[2, 2] = -1, +1, -1

            i_axis_x, i_axis_y, i_axis_z = 0, 1, 2
            sign_x, sign_y, sign_z = 1, 1, 1

            if i_f == 0:
                i_axis_x, i_axis_z, sign_x = 2, 0, -1
            elif i_f == 1:
                i_axis_y, i_axis_z, sign_y = 2, 1, -1
            elif i_f == 3:
                i_axis_x, i_axis_z, sign_z = 2, 0, -1
            elif i_f == 4:
                i_axis_y, i_axis_z, sign_z = 2, 1, -1
            elif i_f == 5:
                sign_x, sign_z = -1, -1

            pos_inc = func_rotaxis(i_axis_x, i_axis_y, i_axis_z, pos_ab, sign_x, sign_y, sign_z)
            normal = func_rotaxis(i_axis_x, i_axis_y, i_axis_z, normal_edge, sign_x, sign_y, sign_z)
            R_inc = func_rotmatx(i_axis_x, i_axis_y, i_axis_z, R_ab, sign_x, sign_y, sign_z)

            # TODO
            half_ref = qd.abs(R_face_box.transpose() @ half_a)
            R_inc_T = R_inc.transpose()

            x_max, y_max, z_max = half_ref[0], half_ref[1], half_ref[2]
            pos_inc_face = pos_inc
            pos_inc_face[2] = pos_inc[2] - z_max

            collider_state.box_points[0, i_b] = pos_inc_face

            collider_state.box_points[0, i_b] = collider_state.box_points[0, i_b] + R_inc_T[j_axis1, :] * half_b[
                j_axis1
            ] * (1 if (edge_signs_b & (1 << j_axis1)) else -1)
            collider_state.box_points[0, i_b] = collider_state.box_points[0, i_b] + R_inc_T[j_axis2, :] * half_b[
                j_axis2
            ] * (1 if (edge_signs_b & (1 << j_axis2)) else -1)

            collider_state.box_points[1, i_b] = collider_state.box_points[0, i_b]
            collider_state.box_points[0, i_b] = collider_state.box_points[0, i_b] + R_inc_T[j_axis, :] * half_b[j_axis]

            collider_state.box_points[1, i_b] = collider_state.box_points[1, i_b] - R_inc_T[j_axis, :] * half_b[j_axis]

            collider_state.box_points[2, i_b] = pos_inc_face
            collider_state.box_points[2, i_b] = collider_state.box_points[2, i_b] + R_inc_T[j_axis1, :] * half_b[
                j_axis1
            ] * (-1 if (edge_signs_b & (1 << j_axis1)) else 1)
            collider_state.box_points[2, i_b] = collider_state.box_points[2, i_b] + R_inc_T[j_axis2, :] * half_b[
                j_axis2
            ] * (1 if (edge_signs_b & (1 << j_axis2)) else -1)

            collider_state.box_points[3, i_b] = collider_state.box_points[2, i_b]
            collider_state.box_points[2, i_b] = collider_state.box_points[2, i_b] + R_inc_T[j_axis, :] * half_b[j_axis]

            collider_state.box_points[3, i_b] = collider_state.box_points[3, i_b] - R_inc_T[j_axis, :] * half_b[j_axis]

            collider_state.box_inc_face_unproj[0, i_b] = collider_state.box_points[0, i_b]
            collider_state.box_inc_face_unproj[1, i_b] = (
                collider_state.box_points[1, i_b] - collider_state.box_points[0, i_b]
            )
            collider_state.box_inc_face_unproj[2, i_b] = (
                collider_state.box_points[2, i_b] - collider_state.box_points[0, i_b]
            )

            if qd.abs(normal[2]) < EPS:
                is_return = True
            if not is_return:
                normal_z_inv = (1 / normal[2]) * (-1 if is_normal_flipped else 1)

                for i_corner in qd.static(range(4)):
                    t = -collider_state.box_points[i_corner, i_b][2] / normal[2]
                    collider_state.box_inc_corners_unproj[i_corner, i_b] = collider_state.box_points[i_corner, i_b]
                    collider_state.box_points[i_corner, i_b] = collider_state.box_points[i_corner, i_b] + t * normal

                    collider_state.box_inc_corners_xy[i_corner, 0, i_b] = collider_state.box_points[i_corner, i_b][0]
                    collider_state.box_inc_corners_xy[i_corner, 1, i_b] = collider_state.box_points[i_corner, i_b][1]
                collider_state.box_inc_face[0, i_b] = collider_state.box_points[0, i_b]
                collider_state.box_inc_face[1, i_b] = (
                    collider_state.box_points[1, i_b] - collider_state.box_points[0, i_b]
                )
                collider_state.box_inc_face[2, i_b] = (
                    collider_state.box_points[2, i_b] - collider_state.box_points[0, i_b]
                )

                n_pts = 3
                n_lines = 0
                n_points = 0

                if n_pts > 1:
                    collider_state.box_inc_edges[n_lines, i_b][0:3] = collider_state.box_inc_face[0, i_b]
                    collider_state.box_inc_edges[n_lines, i_b][3:6] = collider_state.box_inc_face[1, i_b]
                    collider_state.box_inc_edges_unproj[n_lines, i_b][0:3] = collider_state.box_inc_face_unproj[0, i_b]
                    collider_state.box_inc_edges_unproj[n_lines, i_b][3:6] = collider_state.box_inc_face_unproj[1, i_b]
                    n_lines = n_lines + 1

                if n_pts > 2:
                    collider_state.box_inc_edges[n_lines, i_b][0:3] = collider_state.box_inc_face[0, i_b]
                    collider_state.box_inc_edges[n_lines, i_b][3:6] = collider_state.box_inc_face[2, i_b]
                    collider_state.box_inc_edges_unproj[n_lines, i_b][0:3] = collider_state.box_inc_face_unproj[0, i_b]
                    collider_state.box_inc_edges_unproj[n_lines, i_b][3:6] = collider_state.box_inc_face_unproj[2, i_b]
                    n_lines = n_lines + 1

                    collider_state.box_inc_edges[n_lines, i_b][0:3] = (
                        collider_state.box_inc_face[0, i_b] + collider_state.box_inc_face[1, i_b]
                    )
                    collider_state.box_inc_edges[n_lines, i_b][3:6] = collider_state.box_inc_face[2, i_b]
                    collider_state.box_inc_edges_unproj[n_lines, i_b][0:3] = (
                        collider_state.box_inc_face_unproj[0, i_b] + collider_state.box_inc_face_unproj[1, i_b]
                    )
                    collider_state.box_inc_edges_unproj[n_lines, i_b][3:6] = collider_state.box_inc_face_unproj[2, i_b]
                    n_lines = n_lines + 1

                    collider_state.box_inc_edges[n_lines, i_b][0:3] = (
                        collider_state.box_inc_face[0, i_b] + collider_state.box_inc_face[2, i_b]
                    )
                    collider_state.box_inc_edges[n_lines, i_b][3:6] = collider_state.box_inc_face[1, i_b]
                    collider_state.box_inc_edges_unproj[n_lines, i_b][0:3] = (
                        collider_state.box_inc_face_unproj[0, i_b] + collider_state.box_inc_face_unproj[2, i_b]
                    )
                    collider_state.box_inc_edges_unproj[n_lines, i_b][3:6] = collider_state.box_inc_face_unproj[1, i_b]
                    n_lines = n_lines + 1

                for i_line in range(n_lines):
                    for i in qd.static(range(2)):
                        origin_x = collider_state.box_inc_edges[i_line, i_b][i]
                        dx = collider_state.box_inc_edges[i_line, i_b][i + 3]
                        origin_y = collider_state.box_inc_edges[i_line, i_b][1 - i]
                        dy = collider_state.box_inc_edges[i_line, i_b][4 - i]

                        if qd.abs(dx) > EPS:
                            for i_bound in qd.static(range(2)):
                                sign = 2 * i_bound - 1
                                x = half_ref[i] * sign
                                t = (x - origin_x) / dx
                                if 0 <= t and t <= 1:
                                    y = origin_y + dy * t
                                    if (qd.abs(y) <= half_ref[1 - i]) and (
                                        (
                                            collider_state.box_inc_edges_unproj[i_line, i_b][2]
                                            + collider_state.box_inc_edges_unproj[i_line, i_b][5] * t
                                        )
                                        * normal_z_inv
                                        <= margin
                                    ):
                                        collider_state.box_points[n_points, i_b] = (
                                            collider_state.box_inc_edges_unproj[i_line, i_b][0:3] * 0.5
                                            + t * 0.5 * collider_state.box_inc_edges_unproj[i_line, i_b][3:6]
                                        )
                                        collider_state.box_points[n_points, i_b][i] = (
                                            collider_state.box_points[n_points, i_b][i] + 0.5 * x
                                        )
                                        collider_state.box_points[n_points, i_b][1 - i] = (
                                            collider_state.box_points[n_points, i_b][1 - i] + 0.5 * y
                                        )
                                        collider_state.box_dist[n_points, i_b] = (
                                            collider_state.box_points[n_points, i_b][2] * normal_z_inv * 2
                                        )
                                        n_points = n_points + 1

                # The corners of the reference face inside the projected incident face, then the corners of the incident
                # face projected inside the reference face, complete the patch. Either lies on its own face, with its
                # depth along the contact normal.
                x1 = collider_state.box_inc_face[1, i_b][0]
                x2 = collider_state.box_inc_face[2, i_b][0]
                y1 = collider_state.box_inc_face[1, i_b][1]
                y2 = collider_state.box_inc_face[2, i_b][1]
                det = x1 * y2 - x2 * y1

                for i_corner in range(4):
                    corner_x = x_max if (i_corner // 2) else -x_max
                    corner_y = y_max if (i_corner % 2) else -y_max

                    x = corner_x - collider_state.box_inc_face[0, i_b][0]
                    y = corner_y - collider_state.box_inc_face[0, i_b][1]

                    t = (x * y2 - y * x2) / det
                    s = (y * x1 - x * y1) / det

                    if 0 <= t and t <= 1 and 0 <= s and s <= 1:
                        point_inc = (
                            collider_state.box_inc_corners_unproj[0, i_b] * (1 - t - s)
                            + collider_state.box_inc_corners_unproj[1, i_b] * t
                            + collider_state.box_inc_corners_unproj[2, i_b] * s
                        )
                        if point_inc[2] <= margin:
                            corner = qd.Vector([corner_x, corner_y, 0.0], dt=gs.qd_float)
                            collider_state.box_points[n_points, i_b] = 0.5 * (corner + point_inc)
                            collider_state.box_dist[n_points, i_b] = -(corner - point_inc).norm()
                            n_points = n_points + 1

                for i_corner in range(4):
                    x, y = (
                        collider_state.box_inc_corners_xy[i_corner, 0, i_b],
                        collider_state.box_inc_corners_xy[i_corner, 1, i_b],
                    )
                    if -x_max <= x and x <= x_max and -y_max <= y and y <= y_max:
                        corner_unproj = collider_state.box_inc_corners_unproj[i_corner, i_b]
                        if corner_unproj[2] <= margin:
                            point_proj = qd.Vector([x, y, 0.0], dt=gs.qd_float)
                            collider_state.box_points[n_points, i_b] = 0.5 * (point_proj + corner_unproj)
                            collider_state.box_dist[n_points, i_b] = corner_unproj[2] / qd.abs(normal[2])
                            n_points = n_points + 1

                R_face = R_a @ R_face_box.transpose()

                normal_ab = (-1 if is_normal_flipped else 1) * (R_face @ normal)

                n_added = 0
                i_c_start = collider_state.n_contacts[i_b]
                for i_point in range(n_points):
                    if n_added < qd.static(collider_config.max_contacts_per_nonconvex_pair):
                        dist = collider_state.box_dist[i_point, i_b]
                        collider_state.box_points[i_point, i_b][2] = collider_state.box_points[i_point, i_b][2] + z_max
                        contact_pos = pos_a + (R_face @ collider_state.box_points[i_point, i_b])

                        # Filter out redundant contact points
                        is_valid = True
                        for i_c_ in range(n_added):
                            i_c = i_c_start + i_c_
                            if (qd.abs(contact_pos - collider_state.contact_data.pos[i_c, i_b]) < EPS).all():
                                is_valid = False

                        if is_valid:
                            func_add_contact(
                                i_ga,
                                i_gb,
                                i_b,
                                i_pair_,
                                -normal_ab,
                                contact_pos,
                                -dist,
                                dyn_state,
                                collider_state,
                                dyn_info,
                                rigid_info,
                                collider_info,
                                use_atomic=False,
                                errno=errno,
                            )
                            n_added = n_added + 1
