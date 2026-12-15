"""Bounding volume hierarchy overlap queries and filtered ray winding."""

import igl
import numba as nb
import numpy as np

from genesis.utils.mesh import BoxBVH, build_bvh, bvh_stack_depth

from .geometry import point_triangle_dist_sq
from .needles import is_closed_oriented_edges


@nb.njit(cache=True)
def overlapping_box_pairs(lo_a, hi_a, bvh_a, lo_b, hi_b, bvh_b, pad, stop_at_first=False):
    """Return (i_a, i_b) pairs whose AABBs overlap when boxes of A are expanded by pad."""
    if len(bvh_a.lower) == 0 or len(bvh_b.lower) == 0:
        return np.empty((0, 2), dtype=np.int64)
    pending = [(0, 0)]
    pairs = []
    while pending:
        a, b = pending.pop()
        if (
            bvh_a.lower[a, 0] - pad > bvh_b.upper[b, 0]
            or bvh_b.lower[b, 0] > bvh_a.upper[a, 0] + pad
            or bvh_a.lower[a, 1] - pad > bvh_b.upper[b, 1]
            or bvh_b.lower[b, 1] > bvh_a.upper[a, 1] + pad
            or bvh_a.lower[a, 2] - pad > bvh_b.upper[b, 2]
            or bvh_b.lower[b, 2] > bvh_a.upper[a, 2] + pad
        ):
            continue
        left_a, left_b = bvh_a.left[a], bvh_b.left[b]
        if left_a >= 0 or left_b >= 0:
            if left_a >= 0 and (left_b < 0 or bvh_a.end[a] - bvh_a.start[a] >= bvh_b.end[b] - bvh_b.start[b]):
                pending.append((left_a, b))
                pending.append((left_a + 1, b))
            else:
                pending.append((a, left_b))
                pending.append((a, left_b + 1))
            continue
        for i_order in range(bvh_a.start[a], bvh_a.end[a]):
            i_a = bvh_a.order[i_order]
            lo_x, lo_y, lo_z = lo_a[i_a, 0] - pad, lo_a[i_a, 1] - pad, lo_a[i_a, 2] - pad
            hi_x, hi_y, hi_z = hi_a[i_a, 0] + pad, hi_a[i_a, 1] + pad, hi_a[i_a, 2] + pad
            for j_order in range(bvh_b.start[b], bvh_b.end[b]):
                i_b = bvh_b.order[j_order]
                if (
                    lo_x <= hi_b[i_b, 0]
                    and hi_x >= lo_b[i_b, 0]
                    and lo_y <= hi_b[i_b, 1]
                    and hi_y >= lo_b[i_b, 1]
                    and lo_z <= hi_b[i_b, 2]
                    and hi_z >= lo_b[i_b, 2]
                ):
                    pairs.append((i_a, i_b))
                    if stop_at_first:
                        out = np.empty((1, 2), dtype=np.int64)
                        out[0, 0], out[0, 1] = i_a, i_b
                        return out
    result = np.empty((len(pairs), 2), dtype=np.int64)
    for i_p in range(len(pairs)):
        result[i_p, 0], result[i_p, 1] = pairs[i_p]
    return result


@nb.njit(cache=True)
def overlapping_triangle_pairs(triangles, owner_idx):
    """Return unique bounding-box-overlap pairs belonging to different surfaces."""
    if len(owner_idx) != len(triangles):
        raise ValueError("Each triangle must have one surface owner.")
    n = len(triangles)
    if n == 0:
        return np.empty((0, 2), dtype=np.int64)
    lo = np.empty((n, 3))
    hi = np.empty((n, 3))
    for i_t in range(n):
        for i_axis in range(3):
            lo[i_t, i_axis] = min(triangles[i_t, 0, i_axis], triangles[i_t, 1, i_axis], triangles[i_t, 2, i_axis])
            hi[i_t, i_axis] = max(triangles[i_t, 0, i_axis], triangles[i_t, 1, i_axis], triangles[i_t, 2, i_axis])
    bvh = build_bvh(lo, hi)
    pending = [(0, 0)]
    pairs = []
    while pending:
        a, b = pending.pop()
        is_overlap = True
        for i_axis in range(3):
            if bvh.lower[a, i_axis] > bvh.upper[b, i_axis] or bvh.lower[b, i_axis] > bvh.upper[a, i_axis]:
                is_overlap = False
        if not is_overlap:
            continue
        left_a, left_b = bvh.left[a], bvh.left[b]
        if a == b:
            if left_a >= 0:
                pending.append((left_a, left_a))
                pending.append((left_a + 1, left_a + 1))
                pending.append((left_a, left_a + 1))
                continue
        elif left_a >= 0 or left_b >= 0:
            if left_a >= 0 and (left_b < 0 or bvh.end[a] - bvh.start[a] >= bvh.end[b] - bvh.start[b]):
                pending.append((left_a, b))
                pending.append((left_a + 1, b))
            else:
                pending.append((a, left_b))
                pending.append((a, left_b + 1))
            continue
        for i_order in range(bvh.start[a], bvh.end[a]):
            i_t = bvh.order[i_order]
            for j_order in range(bvh.start[b], bvh.end[b]):
                j_t = bvh.order[j_order]
                if (a == b and j_t <= i_t) or owner_idx[i_t] == owner_idx[j_t]:
                    continue
                is_overlap = True
                for i_axis in range(3):
                    lo_i = min(triangles[i_t, 0, i_axis], triangles[i_t, 1, i_axis], triangles[i_t, 2, i_axis])
                    hi_i = max(triangles[i_t, 0, i_axis], triangles[i_t, 1, i_axis], triangles[i_t, 2, i_axis])
                    lo_j = min(triangles[j_t, 0, i_axis], triangles[j_t, 1, i_axis], triangles[j_t, 2, i_axis])
                    hi_j = max(triangles[j_t, 0, i_axis], triangles[j_t, 1, i_axis], triangles[j_t, 2, i_axis])
                    if lo_i > hi_j or lo_j > hi_i:
                        is_overlap = False
                if is_overlap:
                    pairs.append((min(i_t, j_t), max(i_t, j_t)))
    result = np.empty((len(pairs), 2), dtype=np.int64)
    for i_p in range(len(pairs)):
        result[i_p, 0], result[i_p, 1] = pairs[i_p]
    return result


@nb.njit(cache=True)
def overlapping_faces_bvh(bvh, lo, hi, box_lo, box_hi, skip_faces):
    """Return face indices whose AABB overlaps [box_lo, box_hi], excluding skip_faces."""
    hx0, hy0, hz0 = box_lo[0], box_lo[1], box_lo[2]
    hx1, hy1, hz1 = box_hi[0], box_hi[1], box_hi[2]
    n_skip = len(skip_faces)
    out = nb.typed.List.empty_list(nb.int64)
    if len(bvh.lower) == 0:
        return np.empty(0, dtype=np.int64)
    stack = np.empty(bvh_stack_depth(len(bvh.order)), dtype=np.int64)
    stack[0] = 0
    sp = 1
    while sp > 0:
        sp -= 1
        i_n = stack[sp]
        if (
            bvh.lower[i_n, 0] > hx1
            or bvh.upper[i_n, 0] < hx0
            or bvh.lower[i_n, 1] > hy1
            or bvh.upper[i_n, 1] < hy0
            or bvh.lower[i_n, 2] > hz1
            or bvh.upper[i_n, 2] < hz0
        ):
            continue
        child = bvh.left[i_n]
        if child >= 0:
            stack[sp] = child
            stack[sp + 1] = child + 1
            sp += 2
            continue
        for i_f_ in range(bvh.start[i_n], bvh.end[i_n]):
            i_f = bvh.order[i_f_]
            if (
                lo[i_f, 0] > hx1
                or hi[i_f, 0] < hx0
                or lo[i_f, 1] > hy1
                or hi[i_f, 1] < hy0
                or lo[i_f, 2] > hz1
                or hi[i_f, 2] < hz0
            ):
                continue
            if n_skip > 0:
                is_skip = False
                for i_s in range(n_skip):
                    if skip_faces[i_s] == i_f:
                        is_skip = True
                        break
                if is_skip:
                    continue
            out.append(i_f)
    res = np.empty(len(out), dtype=np.int64)
    for i_out in range(len(out)):
        res[i_out] = out[i_out]
    return res


@nb.njit(cache=True)
def faces_overlapping_boxes(face_lo, face_hi, box_lo, box_hi):
    """Return a boolean mask of faces overlapping at least one query bounding box."""
    n_faces = len(face_lo)
    n_boxes = len(box_lo)
    is_hit = np.zeros(n_faces, dtype=np.bool_)
    if n_boxes == 0 or n_faces == 0:
        return is_hit
    if n_boxes <= 64:
        for i_f in range(n_faces):
            fx0, fy0, fz0 = face_lo[i_f, 0], face_lo[i_f, 1], face_lo[i_f, 2]
            fx1, fy1, fz1 = face_hi[i_f, 0], face_hi[i_f, 1], face_hi[i_f, 2]
            for i_b in range(n_boxes):
                if (
                    fx0 <= box_hi[i_b, 0]
                    and fx1 >= box_lo[i_b, 0]
                    and fy0 <= box_hi[i_b, 1]
                    and fy1 >= box_lo[i_b, 1]
                    and fz0 <= box_hi[i_b, 2]
                    and fz1 >= box_lo[i_b, 2]
                ):
                    is_hit[i_f] = True
                    break
        return is_hit
    bvh = build_bvh(box_lo, box_hi)
    stack = np.empty(bvh_stack_depth(len(bvh.order)), dtype=np.int64)
    for i_f in range(n_faces):
        fx0, fy0, fz0 = face_lo[i_f, 0], face_lo[i_f, 1], face_lo[i_f, 2]
        fx1, fy1, fz1 = face_hi[i_f, 0], face_hi[i_f, 1], face_hi[i_f, 2]
        stack[0] = 0
        sp = 1
        is_found = False
        while sp > 0 and not is_found:
            sp -= 1
            i_n = stack[sp]
            if (
                fx0 > bvh.upper[i_n, 0]
                or fx1 < bvh.lower[i_n, 0]
                or fy0 > bvh.upper[i_n, 1]
                or fy1 < bvh.lower[i_n, 1]
                or fz0 > bvh.upper[i_n, 2]
                or fz1 < bvh.lower[i_n, 2]
            ):
                continue
            child = bvh.left[i_n]
            if child >= 0:
                stack[sp] = child
                stack[sp + 1] = child + 1
                sp += 2
                continue
            for i_b_ in range(bvh.start[i_n], bvh.end[i_n]):
                i_b = bvh.order[i_b_]
                if (
                    fx0 <= box_hi[i_b, 0]
                    and fx1 >= box_lo[i_b, 0]
                    and fy0 <= box_hi[i_b, 1]
                    and fy1 >= box_lo[i_b, 1]
                    and fz0 <= box_hi[i_b, 2]
                    and fz1 >= box_lo[i_b, 2]
                ):
                    is_found = True
                    break
        is_hit[i_f] = is_found
    return is_hit


@nb.njit(cache=True)
def ray_winding(triangles, bvh, points):
    """Return integer winding numbers and a mask of queries requiring the winding-sum fallback."""
    n_pts = len(points)
    result = np.zeros(n_pts, dtype=np.float64)
    is_uncertain = np.zeros(n_pts, dtype=np.bool_)
    if len(bvh.lower) == 0:
        return result, is_uncertain
    epsilon = np.finfo(np.float64).eps
    underflow = 16.0 * np.finfo(np.float64).tiny
    stack = np.empty(bvh_stack_depth(len(bvh.order)), dtype=np.int64)
    for i_p in range(n_pts):
        px, py, pz = points[i_p, 0], points[i_p, 1], points[i_p, 2]
        is_ambiguous = True
        for i_axis in range(3):
            if i_axis == 0:
                pa, pf, ps = px, py, pz
                first, second = 1, 2
            elif i_axis == 1:
                pa, pf, ps = py, pz, px
                first, second = 2, 0
            else:
                pa, pf, ps = pz, px, py
                first, second = 0, 1
            count = 0
            is_ambiguous = False
            sp = 1
            stack[0] = 0
            while sp > 0 and not is_ambiguous:
                sp -= 1
                i_n = stack[sp]
                if (
                    pa > bvh.upper[i_n, i_axis]
                    or pf < bvh.lower[i_n, first]
                    or pf > bvh.upper[i_n, first]
                    or ps < bvh.lower[i_n, second]
                    or ps > bvh.upper[i_n, second]
                ):
                    continue
                left = bvh.left[i_n]
                if left >= 0:
                    stack[sp] = left
                    stack[sp + 1] = left + 1
                    sp += 2
                    continue
                for i_t_ in range(bvh.start[i_n], bvh.end[i_n]):
                    i_t = bvh.order[i_t_]
                    a1 = triangles[i_t, 0, first] - pf
                    a2 = triangles[i_t, 0, second] - ps
                    b1 = triangles[i_t, 1, first] - pf
                    b2 = triangles[i_t, 1, second] - ps
                    c1 = triangles[i_t, 2, first] - pf
                    c2 = triangles[i_t, 2, second] - ps
                    p_bc1, p_bc2 = b1 * c2, b2 * c1
                    e1 = p_bc1 - p_bc2
                    p_ca1, p_ca2 = c1 * a2, c2 * a1
                    e2 = p_ca1 - p_ca2
                    p_ab1, p_ab2 = a1 * b2, a2 * b1
                    e3 = p_ab1 - p_ab2
                    err1 = 8.0 * epsilon * (abs(p_bc1) + abs(p_bc2)) + underflow
                    err2 = 8.0 * epsilon * (abs(p_ca1) + abs(p_ca2)) + underflow
                    err3 = 8.0 * epsilon * (abs(p_ab1) + abs(p_ab2)) + underflow
                    if not (np.isfinite(e1) and np.isfinite(e2) and np.isfinite(e3)):
                        is_ambiguous = True
                        break
                    has_positive = e1 > err1 or e2 > err2 or e3 > err3
                    has_negative = e1 < -err1 or e2 < -err2 or e3 < -err3
                    if has_positive and has_negative:
                        continue
                    if abs(e1) <= err1 or abs(e2) <= err2 or abs(e3) <= err3:
                        is_ambiguous = True
                        break
                    x1 = triangles[i_t, 0, i_axis] - pa
                    x2 = triangles[i_t, 1, i_axis] - pa
                    x3 = triangles[i_t, 2, i_axis] - pa
                    ex1, ex2, ex3 = e1 * x1, e2 * x2, e3 * x3
                    distance = ex1 + ex2 + ex3
                    error = (
                        err1 * abs(x1)
                        + err2 * abs(x2)
                        + err3 * abs(x3)
                        + 16.0 * epsilon * (abs(ex1) + abs(ex2) + abs(ex3))
                        + underflow
                    )
                    if not np.isfinite(distance) or abs(distance) <= error:
                        is_ambiguous = True
                        break
                    if (distance > 0.0) == has_positive:
                        count += 1 if has_positive else -1
            if not is_ambiguous:
                result[i_p] = count
                break
        is_uncertain[i_p] = is_ambiguous
    return result, is_uncertain


def winding_numbers(verts, faces, points, *, assume_closed=False, bvh=None, triangles=None):
    """Return winding numbers, accelerating closed surfaces with filtered oriented ray crossings."""
    if len(faces) == 0:
        return np.zeros(len(points))
    if not assume_closed:
        _, inverse = np.unique(verts, axis=0, return_inverse=True)
        if not is_closed_oriented_edges(inverse[faces]):
            return igl.winding_number(verts, faces, points)
    if triangles is None:
        triangles = verts[faces]
    if bvh is None:
        bvh = build_bvh(triangles.min(axis=1), triangles.max(axis=1))
    result, is_uncertain = ray_winding(triangles, bvh, points)
    if is_uncertain.any():
        result[is_uncertain] = igl.winding_number(verts, faces, points[is_uncertain])
    return result


@nb.njit(cache=True)
def all_points_within_dist_bvh(
    points: np.ndarray, verts: np.ndarray, faces: np.ndarray, bvh: BoxBVH, max_dist_sq: float
) -> bool:
    """Return whether every query point lies within sqrt(max_dist_sq) of at least one mesh triangle."""
    order, nodes_lower, nodes_upper, nodes_start, nodes_end, nodes_left = bvh
    if len(nodes_lower) == 0:
        return len(points) == 0
    stack = np.empty(bvh_stack_depth(len(order)), dtype=np.int64)
    for i_p in range(len(points)):
        px, py, pz = points[i_p, 0], points[i_p, 1], points[i_p, 2]
        is_found = False
        stack[0] = 0
        n_stack = 1
        while n_stack > 0:
            n_stack -= 1
            i_n = stack[n_stack]
            dx = 0.0
            if px < nodes_lower[i_n, 0]:
                dx = nodes_lower[i_n, 0] - px
            elif px > nodes_upper[i_n, 0]:
                dx = px - nodes_upper[i_n, 0]
            dy = 0.0
            if py < nodes_lower[i_n, 1]:
                dy = nodes_lower[i_n, 1] - py
            elif py > nodes_upper[i_n, 1]:
                dy = py - nodes_upper[i_n, 1]
            dz = 0.0
            if pz < nodes_lower[i_n, 2]:
                dz = nodes_lower[i_n, 2] - pz
            elif pz > nodes_upper[i_n, 2]:
                dz = pz - nodes_upper[i_n, 2]
            if dx * dx + dy * dy + dz * dz > max_dist_sq:
                continue
            i_l = nodes_left[i_n]
            if i_l < 0:
                for i_k in range(nodes_start[i_n], nodes_end[i_n]):
                    i_f = order[i_k]
                    v1, v2, v3 = faces[i_f, 0], faces[i_f, 1], faces[i_f, 2]
                    if point_triangle_dist_sq(points[i_p], verts[v1], verts[v2], verts[v3]) <= max_dist_sq:
                        is_found = True
                        break
                if is_found:
                    break
            else:
                stack[n_stack] = i_l
                stack[n_stack + 1] = i_l + 1
                n_stack += 2
        if not is_found:
            return False
    return True


@nb.njit(cache=True)
def squared_distance_bvh(
    points: np.ndarray, verts: np.ndarray, faces: np.ndarray, bvh: BoxBVH
) -> tuple[np.ndarray, np.ndarray]:
    """Return squared distance and closest face index for each query point using a BoxBVH."""
    n_pts = len(points)
    out_dist_sq = np.full(n_pts, np.inf, dtype=np.float64)
    out_face = np.full(n_pts, -1, dtype=np.int64)
    order, nodes_lower, nodes_upper, nodes_start, nodes_end, nodes_left = bvh
    if len(nodes_lower) == 0:
        return out_dist_sq, out_face
    stack = np.empty(bvh_stack_depth(len(order)), dtype=np.int64)
    for i_p in range(n_pts):
        px, py, pz = points[i_p, 0], points[i_p, 1], points[i_p, 2]
        best_d2 = np.inf
        best_f = -1
        stack[0] = 0
        n_stack = 1
        while n_stack > 0:
            n_stack -= 1
            i_n = stack[n_stack]
            dx = 0.0
            if px < nodes_lower[i_n, 0]:
                dx = nodes_lower[i_n, 0] - px
            elif px > nodes_upper[i_n, 0]:
                dx = px - nodes_upper[i_n, 0]
            dy = 0.0
            if py < nodes_lower[i_n, 1]:
                dy = nodes_lower[i_n, 1] - py
            elif py > nodes_upper[i_n, 1]:
                dy = py - nodes_upper[i_n, 1]
            dz = 0.0
            if pz < nodes_lower[i_n, 2]:
                dz = nodes_lower[i_n, 2] - pz
            elif pz > nodes_upper[i_n, 2]:
                dz = pz - nodes_upper[i_n, 2]
            if dx * dx + dy * dy + dz * dz >= best_d2:
                continue
            i_l = nodes_left[i_n]
            if i_l < 0:
                for i_k in range(nodes_start[i_n], nodes_end[i_n]):
                    i_f = order[i_k]
                    v1, v2, v3 = faces[i_f, 0], faces[i_f, 1], faces[i_f, 2]
                    d2 = point_triangle_dist_sq(points[i_p], verts[v1], verts[v2], verts[v3])
                    if d2 < best_d2:
                        best_d2 = d2
                        best_f = i_f
            else:
                # Visit closer child first to tighten best_d2 quickly.
                r = i_l + 1
                dlx = 0.0
                if px < nodes_lower[i_l, 0]:
                    dlx = nodes_lower[i_l, 0] - px
                elif px > nodes_upper[i_l, 0]:
                    dlx = px - nodes_upper[i_l, 0]
                dly = 0.0
                if py < nodes_lower[i_l, 1]:
                    dly = nodes_lower[i_l, 1] - py
                elif py > nodes_upper[i_l, 1]:
                    dly = py - nodes_upper[i_l, 1]
                dlz = 0.0
                if pz < nodes_lower[i_l, 2]:
                    dlz = nodes_lower[i_l, 2] - pz
                elif pz > nodes_upper[i_l, 2]:
                    dlz = pz - nodes_upper[i_l, 2]
                drx = 0.0
                if px < nodes_lower[r, 0]:
                    drx = nodes_lower[r, 0] - px
                elif px > nodes_upper[r, 0]:
                    drx = px - nodes_upper[r, 0]
                dry = 0.0
                if py < nodes_lower[r, 1]:
                    dry = nodes_lower[r, 1] - py
                elif py > nodes_upper[r, 1]:
                    dry = py - nodes_upper[r, 1]
                drz = 0.0
                if pz < nodes_lower[r, 2]:
                    drz = nodes_lower[r, 2] - pz
                elif pz > nodes_upper[r, 2]:
                    drz = pz - nodes_upper[r, 2]
                if dlx * dlx + dly * dly + dlz * dlz <= drx * drx + dry * dry + drz * drz:
                    stack[n_stack] = r
                    stack[n_stack + 1] = i_l
                else:
                    stack[n_stack] = i_l
                    stack[n_stack + 1] = r
                n_stack += 2
        out_dist_sq[i_p] = best_d2
        out_face[i_p] = best_f
    return out_dist_sq, out_face
