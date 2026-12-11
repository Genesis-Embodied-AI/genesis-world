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
            # Sphere center inside the box. Its gap to the nearest face on axis i is half_size[i] - |center_local[i]|.
            # The smallest of those three gaps picks the contact axis, with the normal sign determined by which side
            # the sphere center is on.
            gaps = box_half_size - qd.abs(center_local)
            sign_x = gs.qd_float(1.0) if center_local[0] >= 0.0 else gs.qd_float(-1.0)
            sign_y = gs.qd_float(1.0) if center_local[1] >= 0.0 else gs.qd_float(-1.0)
            sign_z = gs.qd_float(1.0) if center_local[2] >= 0.0 else gs.qd_float(-1.0)
            normal_local = qd.Vector([sign_x, 0.0, 0.0], dt=gs.qd_float)
            min_gap = gaps[0]
            if gaps[1] < min_gap:
                min_gap = gaps[1]
                normal_local = qd.Vector([0.0, sign_y, 0.0], dt=gs.qd_float)
            if gaps[2] < min_gap:
                min_gap = gaps[2]
                normal_local = qd.Vector([0.0, 0.0, sign_z], dt=gs.qd_float)
            penetration = sphere_radius + min_gap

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

    plane_dir = qd.Vector(
        [dyn_info.geoms.data[i_ga][0], dyn_info.geoms.data[i_ga][1], dyn_info.geoms.data[i_ga][2]], dt=gs.qd_float
    )
    plane_dir = gu.qd_transform_by_quat_fast(plane_dir, quat_a)
    normal = -plane_dir.normalized()

    v1, _, _ = support_field._func_support_box(i_gb, normal, pos_b, quat_b, dyn_info)
    penetration = normal.dot(v1 - pos_a)

    if penetration > 0.0:
        contact_pos = v1 - 0.5 * penetration * normal
        func_add_contact(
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

        if qd.static(rigid_config.enable_multi_contact):
            n_contacts = 1
            contact_pos_0 = contact_pos
            tolerance = collider_info.mc_tolerance[None] * func_compute_geom_pair_scale(
                i_ga, i_gb, dyn_info, rigid_info
            )
            for i_v in range(dyn_info.geoms.vert_start[i_gb], dyn_info.geoms.vert_end[i_gb]):
                # Plane-box pairs are sized with the convex cap (they are not in the large-contact mask), so the
                # emission must stay within it to avoid overflowing a buffer allocated as a convex pair.
                if n_contacts < qd.static(collider_config.max_contacts_per_convex_pair):
                    pos_corner = gu.qd_transform_by_trans_quat_fast(dyn_info.verts.init_pos[i_v], pos_b, quat_b)
                    penetration = normal.dot(pos_corner - pos_a)
                    if penetration > 0.0:
                        contact_pos = pos_corner - 0.5 * penetration * normal
                        if (contact_pos - contact_pos_0).norm() > tolerance:
                            func_add_contact(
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
    code = -1
    margin = gs.qd_float(0.0)
    is_return = False
    edge_bits_a, edge_bits_b = 0, 0
    is_flipped = 0
    axis = qd.Vector.zero(gs.qd_float, 3)
    R_face = qd.Matrix.zero(gs.qd_float, 3, 3)

    pos_a = dyn_state.geoms.pos[i_ga, i_b]
    pos_b = dyn_state.geoms.pos[i_gb, i_b]
    quat_a = dyn_state.geoms.quat[i_ga, i_b]
    quat_b = dyn_state.geoms.quat[i_gb, i_b]

    size_a = (
        qd.Vector(
            [dyn_info.geoms.data[i_ga][0], dyn_info.geoms.data[i_ga][1], dyn_info.geoms.data[i_ga][2]], dt=gs.qd_float
        )
        / 2
    )
    size_b = (
        qd.Vector(
            [dyn_info.geoms.data[i_gb][0], dyn_info.geoms.data[i_gb][1], dyn_info.geoms.data[i_gb][2]], dt=gs.qd_float
        )
        / 2
    )

    R_a, R_b = gu.qd_quat_to_R(quat_a, EPS), gu.qd_quat_to_R(quat_b, EPS)

    tmp1 = pos_b - pos_a
    pos_ab = R_a.transpose() @ tmp1

    tmp1 = pos_a - pos_b
    pos_ba = R_b.transpose() @ tmp1

    R_ab = R_a.transpose() @ R_b
    R_ba = R_ab.transpose()

    R_ab_abs = qd.abs(R_ab)
    R_ba_abs = qd.abs(R_ba)

    proj_len_b = R_ab_abs @ size_b
    proj_len_a = R_ab_abs.transpose() @ size_a
    penetration = margin
    for i in qd.static(range(3)):
        penetration = penetration + size_a[i] * 3 + size_b[i] * 3
    for i in qd.static(range(3)):
        overlap_a = -qd.abs(pos_ab[i]) + size_a[i] + proj_len_b[i]
        overlap_b = -qd.abs(pos_ba[i]) + size_b[i] + proj_len_a[i]

        if (overlap_a < -margin) or (overlap_b < -margin):
            is_return = True

        if overlap_a < penetration:
            penetration = overlap_a
            code = i + 3 * (pos_ab[i] < 0) + 0

        if overlap_b < penetration:
            penetration = overlap_b
            code = i + 3 * (pos_ba[i] < 0) + 6
    normal_edge = qd.Vector([0.0, 0.0, 0.0], dt=gs.qd_float)
    for i, j in qd.static(qd.ndrange(3, 3)):
        x = R_ba[j, 0]
        y = R_ba[j, 1]
        z = R_ba[j, 2]
        if i == 0:
            axis = qd.Vector([0.0, -z, +y], dt=gs.qd_float)
        elif i == 1:
            axis = qd.Vector([+z, 0.0, -x], dt=gs.qd_float)
        else:
            axis = qd.Vector([-y, +x, 0.0], dt=gs.qd_float)

        axis_norm = axis.norm()
        axis = axis / axis_norm
        if axis_norm >= EPS:
            offset = pos_ab.dot(axis)

            # The overlap is computed by projecting both boxes on the normalized axis. Deriving it from the rotation
            # instead divides its rounding errors by the norm of a nearly vanishing cross product, which lets a
            # nearly parallel edge pair report less overlap than a face normal and win the separating axis test.
            overlap = gs.qd_float(0.0)
            for k in qd.static(range(3)):
                overlap = overlap + size_a[k] * qd.abs(axis[k]) + size_b[k] * qd.abs(axis.dot(R_ab[:, k]))
            overlap = overlap - qd.abs(offset)

            if overlap < -margin:
                is_return = True

            if overlap < penetration * (1.0 - 1e-12):
                penetration = overlap
                edge_bits_a = 0
                for k in qd.static(range(3)):
                    if (k != i) and ((axis[k] > 0) ^ (offset < 0)):
                        edge_bits_a = edge_bits_a + (1 << k)

                edge_bits_b = 0
                for k in qd.static(range(3)):
                    if k != j:
                        # The axis indices reuse the contact counter `n`, reset before its next use: a local of their own changes the
                        # code generated for CUDA, and with it the rounding of the contacts.
                        m = i
                        n = 3 - k - j
                        if k - j > 3:
                            m = m - 1
                            n = n + 3
                        if (R_ab[m, n] > 0) ^ (offset < 0) ^ (qd.raw_mod(k - j + 3, 3) == 1):
                            edge_bits_b = edge_bits_b + (1 << k)

                code = 12 + i * 3 + j
                normal_edge = axis
                is_flipped = offset < 0
    if code == -1:
        is_return = True

    if not is_return:
        if code < 12:
            i_f = code % 6
            i_side = code // 6

            if i_f == 0:
                R_face[0, 2] = -1
                R_face[1, 1] = +1
                R_face[2, 0] = +1
            elif i_f == 1:
                R_face[0, 0] = +1
                R_face[1, 2] = -1
                R_face[2, 1] = +1
            elif i_f == 2:
                R_face[0, 0] = +1
                R_face[1, 1] = +1
                R_face[2, 2] = +1
            elif i_f == 3:
                R_face[0, 2] = +1
                R_face[1, 1] = +1
                R_face[2, 0] = -1
            elif i_f == 4:
                R_face[0, 0] = +1
                R_face[1, 2] = +1
                R_face[2, 1] = -1
            elif i_f == 5:
                R_face[0, 0] = -1
                R_face[1, 1] = +1
                R_face[2, 2] = -1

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

            R = qd.Matrix.zero(gs.qd_float, 3, 3)
            pos = qd.Vector.zero(gs.qd_float, 3)
            size = qd.Vector.zero(gs.qd_float, 3)
            if i_side:
                R = R_face @ R_ab.transpose()
                pos = func_rotaxis(i_axis_x, i_axis_y, i_axis_z, pos_ba, sign_x, sign_y, sign_z)
                tmp1 = func_rotaxis(i_axis_x, i_axis_y, i_axis_z, size_b, sign_x, sign_y, sign_z)
                size = size_a
            else:
                R = func_rotmatx(i_axis_x, i_axis_y, i_axis_z, R_ab, sign_x, sign_y, sign_z)
                pos = func_rotaxis(i_axis_x, i_axis_y, i_axis_z, pos_ab, sign_x, sign_y, sign_z)
                tmp1 = func_rotaxis(i_axis_x, i_axis_y, i_axis_z, size_a, sign_x, sign_y, sign_z)
                size = size_b

            R_inv = R.transpose()
            half = qd.abs(tmp1)
            half_x = half[0]
            half_y = half[1]
            half_z = half[2]
            pos[2] = pos[2] - half_z
            pos_corner = pos

            corner_bits = 0

            for i in qd.static(range(3)):
                if R[2, i] < 0:
                    corner_bits = corner_bits + (1 << i)

            for i in qd.static(range(3)):
                pos_corner = pos_corner + R_inv[i, :] * size[i] * (1 if (corner_bits & (1 << i)) else -1)

            n_pts, n_lines = 0, 0
            collider_state.box_pts[n_pts, i_b] = pos_corner
            n_pts = n_pts + 1

            for i in qd.static(range(3)):
                if qd.abs(R[2, i]) < 0.5:
                    collider_state.box_pts[n_pts, i_b] = R_inv[i, :] * size[i] * (-2 if (corner_bits & (1 << i)) else 2)
                    n_pts = n_pts + 1

            collider_state.box_pts[3, i_b] = collider_state.box_pts[0, i_b] + collider_state.box_pts[1, i_b]
            collider_state.box_pts[4, i_b] = collider_state.box_pts[0, i_b] + collider_state.box_pts[2, i_b]
            collider_state.box_pts[5, i_b] = collider_state.box_pts[3, i_b] + collider_state.box_pts[2, i_b]

            if n_pts > 1:
                collider_state.box_lines[n_lines, i_b][0:3] = collider_state.box_pts[0, i_b]
                collider_state.box_lines[n_lines, i_b][3:6] = collider_state.box_pts[1, i_b]
                n_lines = n_lines + 1

            if n_pts > 2:
                collider_state.box_lines[n_lines, i_b][0:3] = collider_state.box_pts[0, i_b]
                collider_state.box_lines[n_lines, i_b][3:6] = collider_state.box_pts[2, i_b]
                n_lines = n_lines + 1

                collider_state.box_lines[n_lines, i_b][0:3] = collider_state.box_pts[3, i_b]
                collider_state.box_lines[n_lines, i_b][3:6] = collider_state.box_pts[2, i_b]
                n_lines = n_lines + 1

                collider_state.box_lines[n_lines, i_b][0:3] = collider_state.box_pts[4, i_b]
                collider_state.box_lines[n_lines, i_b][3:6] = collider_state.box_pts[1, i_b]
                n_lines = n_lines + 1

            for i_seg in range(n_lines):
                for i in qd.static(range(2)):
                    x_origin = collider_state.box_lines[i_seg, i_b][0 + i]
                    dx = collider_state.box_lines[i_seg, i_b][3 + i]
                    y_origin = collider_state.box_lines[i_seg, i_b][1 - i]
                    dy = collider_state.box_lines[i_seg, i_b][4 - i]
                    if qd.abs(dx) > EPS:
                        for j in qd.static(range(2)):
                            sign = 2 * j - 1
                            x = half[i] * sign
                            t = (x - x_origin) / dx
                            if 0 <= t and t <= 1:
                                y = y_origin + dy * t
                                if qd.abs(y) <= half[1 - i]:
                                    collider_state.box_points[n_points, i_b] = (
                                        collider_state.box_lines[i_seg, i_b][0:3]
                                        + collider_state.box_lines[i_seg, i_b][3:6] * t
                                    )
                                    n_points = n_points + 1
            x1 = collider_state.box_pts[1, i_b][0]
            x2 = collider_state.box_pts[2, i_b][0]
            y1 = collider_state.box_pts[1, i_b][1]
            y2 = collider_state.box_pts[2, i_b][1]
            det = x1 * y2 - x2 * y1

            if n_pts > 2:
                for i in qd.static(range(4)):
                    x_corner = half_x if (i // 2) else -half_x
                    y_corner = half_y if (i % 2) else -half_y

                    x = x_corner - collider_state.box_pts[0, i_b][0]
                    y = y_corner - collider_state.box_pts[0, i_b][1]

                    t = (x * y2 - y * x2) / det
                    s = (y * x1 - x * y1) / det

                    if 0 < t and t < 1 and 0 < s and s < 1:
                        collider_state.box_points[n_points, i_b] = qd.Vector(
                            [
                                x_corner,
                                y_corner,
                                collider_state.box_pts[0, i_b][2]
                                + t * collider_state.box_pts[1, i_b][2]
                                + s * collider_state.box_pts[2, i_b][2],
                            ]
                        )
                        n_points = n_points + 1

            # The deepest corner of the incident box is the sole candidate of a vertex lying on the face. Otherwise a
            # corner is a patch vertex only inside the reference face, as exactly aligned faces tie all their corners.
            for i_v in range(1 << (n_pts - 1)):
                corner = collider_state.box_pts[0 if i_v == 0 else i_v + 2, i_b]
                if n_pts == 1 or not (
                    corner[0] <= -half_x or corner[0] >= half_x or corner[1] <= -half_y or corner[1] >= half_y
                ):
                    collider_state.box_points[n_points, i_b] = corner
                    n_points = n_points + 1
            n_points_found = n_points
            n_points = 0

            for i_point in range(n_points_found):
                if collider_state.box_points[i_point, i_b][2] <= margin:
                    collider_state.box_points[n_points, i_b] = collider_state.box_points[i_point, i_b]
                    collider_state.box_depth[n_points, i_b] = collider_state.box_points[n_points, i_b][2]
                    collider_state.box_points[n_points, i_b][2] = collider_state.box_points[n_points, i_b][2] * 0.5
                    n_points = n_points + 1
            R = (R_b if i_side else R_a) @ R_face.transpose()
            pos = pos_b if i_side else pos_a
            face_normal = qd.Vector(
                [(-1 if i_side else 1) * R[0, 2], (-1 if i_side else 1) * R[1, 2], (-1 if i_side else 1) * R[2, 2]],
                dt=gs.qd_float,
            )
            normal = face_normal

            n_added = 0
            i_c_start = collider_state.n_contacts[i_b]
            for i_point in range(n_points):
                if n_added < qd.static(collider_config.max_contacts_per_nonconvex_pair):
                    dist = collider_state.box_depth[i_point, i_b]
                    collider_state.box_points[i_point, i_b][2] = collider_state.box_points[i_point, i_b][2] + half_z
                    contact_pos = pos + R @ collider_state.box_points[i_point, i_b]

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
                            -normal,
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
            code = code - 12

            i_axis = code // 3
            j_axis = code % 3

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
            if edge_bits_a & (1 << i_axis2):
                i_f = i_axis2
            else:
                i_f = i_axis2 + 3

            R_face.fill(0.0)
            if i_f == 0:
                R_face[0, 2], R_face[1, 1], R_face[2, 0] = -1, +1, +1
            elif i_f == 1:
                R_face[0, 0], R_face[1, 2], R_face[2, 1] = +1, -1, +1
            elif i_f == 2:
                R_face[0, 0], R_face[1, 1], R_face[2, 2] = +1, +1, +1
            elif i_f == 3:
                R_face[0, 2], R_face[1, 1], R_face[2, 0] = +1, +1, -1
            elif i_f == 4:
                R_face[0, 0], R_face[1, 2], R_face[2, 1] = +1, +1, -1
            elif i_f == 5:
                R_face[0, 0], R_face[1, 1], R_face[2, 2] = -1, +1, -1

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

            pos = func_rotaxis(i_axis_x, i_axis_y, i_axis_z, pos_ab, sign_x, sign_y, sign_z)
            normal_rot = func_rotaxis(i_axis_x, i_axis_y, i_axis_z, normal_edge, sign_x, sign_y, sign_z)
            R = func_rotmatx(i_axis_x, i_axis_y, i_axis_z, R_ab, sign_x, sign_y, sign_z)

            # TODO
            tmp1 = R_face.transpose() @ size_a

            half = qd.abs(tmp1)
            R_inv = R.transpose()

            half_x, half_y, half_z = half[0], half[1], half[2]
            pos[2] = pos[2] - half_z

            n_points = 0
            collider_state.box_points[n_points, i_b] = pos

            collider_state.box_points[n_points, i_b] = collider_state.box_points[n_points, i_b] + (
                R_inv[j_axis1, :] * size_b[j_axis1]
            ) * (1 if (edge_bits_b & (1 << j_axis1)) else -1)
            collider_state.box_points[n_points, i_b] = collider_state.box_points[n_points, i_b] + (
                R_inv[j_axis2, :] * size_b[j_axis2]
            ) * (1 if (edge_bits_b & (1 << j_axis2)) else -1)

            collider_state.box_points[n_points + 1, i_b] = collider_state.box_points[n_points, i_b]
            collider_state.box_points[n_points, i_b] = (
                collider_state.box_points[n_points, i_b] + R_inv[j_axis, :] * size_b[j_axis]
            )

            n_points = 1
            collider_state.box_points[n_points, i_b] = (
                collider_state.box_points[n_points, i_b] - R_inv[j_axis, :] * size_b[j_axis]
            )

            n_points = 2
            collider_state.box_points[n_points, i_b] = pos
            collider_state.box_points[n_points, i_b] = collider_state.box_points[n_points, i_b] + (
                R_inv[j_axis1, :] * size_b[j_axis1]
            ) * (-1 if (edge_bits_b & (1 << j_axis1)) else 1)
            collider_state.box_points[n_points, i_b] = collider_state.box_points[n_points, i_b] + (
                R_inv[j_axis2, :] * size_b[j_axis2]
            ) * (1 if (edge_bits_b & (1 << j_axis2)) else -1)

            collider_state.box_points[n_points + 1, i_b] = collider_state.box_points[n_points, i_b]
            collider_state.box_points[n_points, i_b] = (
                collider_state.box_points[n_points, i_b] + R_inv[j_axis, :] * size_b[j_axis]
            )

            n_points = 3
            collider_state.box_points[n_points, i_b] = (
                collider_state.box_points[n_points, i_b] - R_inv[j_axis, :] * size_b[j_axis]
            )

            n_points = 4
            collider_state.box_axi[0, i_b] = collider_state.box_points[0, i_b]
            collider_state.box_axi[1, i_b] = collider_state.box_points[1, i_b] - collider_state.box_points[0, i_b]
            collider_state.box_axi[2, i_b] = collider_state.box_points[2, i_b] - collider_state.box_points[0, i_b]

            if qd.abs(normal_rot[2]) < EPS:
                is_return = True
            if not is_return:
                normal_z_inv = (1 / normal_rot[2]) * (-1 if is_flipped else 1)

                for i in qd.static(range(4)):
                    t = -collider_state.box_points[i, i_b][2] / normal_rot[2]
                    collider_state.box_pu[i, i_b] = collider_state.box_points[i, i_b]
                    collider_state.box_points[i, i_b] = collider_state.box_points[i, i_b] + t * normal_rot

                    collider_state.box_ppts2[i, 0, i_b] = collider_state.box_points[i, i_b][0]
                    collider_state.box_ppts2[i, 1, i_b] = collider_state.box_points[i, i_b][1]
                collider_state.box_pts[0, i_b] = collider_state.box_points[0, i_b]
                collider_state.box_pts[1, i_b] = collider_state.box_points[1, i_b] - collider_state.box_points[0, i_b]
                collider_state.box_pts[2, i_b] = collider_state.box_points[2, i_b] - collider_state.box_points[0, i_b]

                n_pts = 3
                n_lines = 0
                n_points = 0

                if n_pts > 1:
                    collider_state.box_lines[n_lines, i_b][0:3] = collider_state.box_pts[0, i_b]
                    collider_state.box_lines[n_lines, i_b][3:6] = collider_state.box_pts[1, i_b]
                    collider_state.box_linesu[n_lines, i_b][0:3] = collider_state.box_axi[0, i_b]
                    collider_state.box_linesu[n_lines, i_b][3:6] = collider_state.box_axi[1, i_b]
                    n_lines = n_lines + 1

                if n_pts > 2:
                    collider_state.box_lines[n_lines, i_b][0:3] = collider_state.box_pts[0, i_b]
                    collider_state.box_lines[n_lines, i_b][3:6] = collider_state.box_pts[2, i_b]
                    collider_state.box_linesu[n_lines, i_b][0:3] = collider_state.box_axi[0, i_b]
                    collider_state.box_linesu[n_lines, i_b][3:6] = collider_state.box_axi[2, i_b]
                    n_lines = n_lines + 1

                    collider_state.box_lines[n_lines, i_b][0:3] = (
                        collider_state.box_pts[0, i_b] + collider_state.box_pts[1, i_b]
                    )
                    collider_state.box_lines[n_lines, i_b][3:6] = collider_state.box_pts[2, i_b]
                    collider_state.box_linesu[n_lines, i_b][0:3] = (
                        collider_state.box_axi[0, i_b] + collider_state.box_axi[1, i_b]
                    )
                    collider_state.box_linesu[n_lines, i_b][3:6] = collider_state.box_axi[2, i_b]
                    n_lines = n_lines + 1

                    collider_state.box_lines[n_lines, i_b][0:3] = (
                        collider_state.box_pts[0, i_b] + collider_state.box_pts[2, i_b]
                    )
                    collider_state.box_lines[n_lines, i_b][3:6] = collider_state.box_pts[1, i_b]
                    collider_state.box_linesu[n_lines, i_b][0:3] = (
                        collider_state.box_axi[0, i_b] + collider_state.box_axi[2, i_b]
                    )
                    collider_state.box_linesu[n_lines, i_b][3:6] = collider_state.box_axi[1, i_b]
                    n_lines = n_lines + 1

                for i_seg in range(n_lines):
                    for i in qd.static(range(2)):
                        x_origin = collider_state.box_lines[i_seg, i_b][i]
                        dx = collider_state.box_lines[i_seg, i_b][i + 3]
                        y_origin = collider_state.box_lines[i_seg, i_b][1 - i]
                        dy = collider_state.box_lines[i_seg, i_b][4 - i]

                        if qd.abs(dx) > EPS:
                            for j in qd.static(range(2)):
                                sign = 2 * j - 1
                                x = half[i] * sign
                                t = (x - x_origin) / dx
                                if 0 <= t and t <= 1:
                                    y = y_origin + dy * t
                                    if (qd.abs(y) <= half[1 - i]) and (
                                        (
                                            collider_state.box_linesu[i_seg, i_b][2]
                                            + collider_state.box_linesu[i_seg, i_b][5] * t
                                        )
                                        * normal_z_inv
                                        <= margin
                                    ):
                                        collider_state.box_points[n_points, i_b] = (
                                            collider_state.box_linesu[i_seg, i_b][0:3] * 0.5
                                            + t * 0.5 * collider_state.box_linesu[i_seg, i_b][3:6]
                                        )
                                        collider_state.box_points[n_points, i_b][i] = (
                                            collider_state.box_points[n_points, i_b][i] + 0.5 * x
                                        )
                                        collider_state.box_points[n_points, i_b][1 - i] = (
                                            collider_state.box_points[n_points, i_b][1 - i] + 0.5 * y
                                        )
                                        collider_state.box_depth[n_points, i_b] = (
                                            collider_state.box_points[n_points, i_b][2] * normal_z_inv * 2
                                        )
                                        n_points = n_points + 1

                # The corners of the reference face inside the projected incident face, then the corners of the incident
                # face projected inside the reference face, complete the patch. Either lies on its own face, with its
                # depth along the contact normal.
                x1 = collider_state.box_pts[1, i_b][0]
                x2 = collider_state.box_pts[2, i_b][0]
                y1 = collider_state.box_pts[1, i_b][1]
                y2 = collider_state.box_pts[2, i_b][1]
                det = x1 * y2 - x2 * y1

                for i_v in range(4):
                    x_corner = half_x if (i_v // 2) else -half_x
                    y_corner = half_y if (i_v % 2) else -half_y

                    x = x_corner - collider_state.box_pts[0, i_b][0]
                    y = y_corner - collider_state.box_pts[0, i_b][1]

                    t = (x * y2 - y * x2) / det
                    s = (y * x1 - x * y1) / det

                    if 0 <= t and t <= 1 and 0 <= s and s <= 1:
                        point_incident = (
                            collider_state.box_pu[0, i_b] * (1 - t - s)
                            + collider_state.box_pu[1, i_b] * t
                            + collider_state.box_pu[2, i_b] * s
                        )
                        if point_incident[2] <= margin:
                            corner_ref = qd.Vector([x_corner, y_corner, 0.0], dt=gs.qd_float)
                            collider_state.box_points[n_points, i_b] = 0.5 * (corner_ref + point_incident)
                            collider_state.box_depth[n_points, i_b] = -(corner_ref - point_incident).norm()
                            n_points = n_points + 1

                for i_v in range(4):
                    x, y = collider_state.box_ppts2[i_v, 0, i_b], collider_state.box_ppts2[i_v, 1, i_b]
                    if -half_x <= x and x <= half_x and -half_y <= y and y <= half_y:
                        if collider_state.box_pu[i_v, i_b][2] <= margin:
                            corner = qd.Vector([x, y, 0.0], dt=gs.qd_float)
                            collider_state.box_points[n_points, i_b] = 0.5 * (corner + collider_state.box_pu[i_v, i_b])
                            collider_state.box_depth[n_points, i_b] = collider_state.box_pu[i_v, i_b][2] / qd.abs(
                                normal_rot[2]
                            )
                            n_points = n_points + 1

                R = R_a @ R_face.transpose()

                normal = (-1 if is_flipped else 1) * (R @ normal_rot)

                n_added = 0
                i_c_start = collider_state.n_contacts[i_b]
                for i_point in range(n_points):
                    if n_added < qd.static(collider_config.max_contacts_per_nonconvex_pair):
                        dist = collider_state.box_depth[i_point, i_b]
                        collider_state.box_points[i_point, i_b][2] = collider_state.box_points[i_point, i_b][2] + half_z
                        contact_pos = pos_a + (R @ collider_state.box_points[i_point, i_b])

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
                                -normal,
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
