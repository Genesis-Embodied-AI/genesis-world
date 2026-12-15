"""Pinch splitting and surface-bounded needle removal."""

import numba as nb
import numpy as np
from scipy.spatial import cKDTree

from genesis.utils.mesh import build_bvh, bvh_stack_depth

from .geometry import point_triangle_dist_sq


@nb.njit(inline="always")
def is_point_near(x, y, z, tris, bvh, tol_sq, p_buf, h_x, h_y, h_z, h_val, h_mask, hint_face=-1):
    """Return whether a query point lies within the squared tolerance of the mesh, using a hint face and cache."""
    if hint_face >= 0:
        p_buf[0] = x
        p_buf[1] = y
        p_buf[2] = z
        if point_triangle_dist_sq(p_buf, tris[hint_face, 0], tris[hint_face, 1], tris[hint_face, 2]) <= tol_sq:
            return True
    bx = np.float64(x).view(np.uint64)
    by = np.float64(y).view(np.uint64)
    bz = np.float64(z).view(np.uint64)
    h = (
        (bx * np.uint64(0x9E3779B97F4A7C15))
        ^ (by * np.uint64(0xBF58476D1CE4E5B9))
        ^ (bz * np.uint64(0x94D049BB133111EB))
    )
    slot = np.int64((h ^ (h >> np.uint64(32))) & h_mask)
    if h_val[slot] != 0 and h_x[slot] == x and h_y[slot] == y and h_z[slot] == z:
        return h_val[slot] == 1
    p_buf[0] = x
    p_buf[1] = y
    p_buf[2] = z
    order, nodes_lo, nodes_hi, nodes_start, nodes_end, nodes_left = bvh
    is_near = False
    if box_gap2(p_buf, nodes_lo[0], nodes_hi[0]) <= tol_sq:
        stack = np.empty(bvh_stack_depth(len(order)), dtype=np.int64)
        stack[0] = 0
        top = 1
        while top:
            top -= 1
            i_n = stack[top]
            if nodes_left[i_n] < 0:
                for i_t_ in range(nodes_start[i_n], nodes_end[i_n]):
                    i_t = order[i_t_]
                    if point_triangle_dist_sq(p_buf, tris[i_t, 0], tris[i_t, 1], tris[i_t, 2]) <= tol_sq:
                        is_near = True
                        top = 0
                        break
                continue
            # The nearer child goes on top of the stack, so that a point on the surface meets its triangle first.
            i_l = nodes_left[i_n]
            gap_l = box_gap2(p_buf, nodes_lo[i_l], nodes_hi[i_l])
            gap_r = box_gap2(p_buf, nodes_lo[i_l + 1], nodes_hi[i_l + 1])
            near, far, gap_near, gap_far = (
                (i_l, i_l + 1, gap_l, gap_r) if gap_l <= gap_r else (i_l + 1, i_l, gap_r, gap_l)
            )
            if gap_far <= tol_sq:
                stack[top] = far
                top += 1
            if gap_near <= tol_sq:
                stack[top] = near
                top += 1
    h_x[slot] = x
    h_y[slot] = y
    h_z[slot] = z
    h_val[slot] = np.int8(1 if is_near else -1)
    return is_near


@nb.njit(inline="always")
def box_gap2(p, lo, hi):
    """Return the squared Euclidean distance from a point to an axis-aligned bounding box."""
    gap_sq = 0.0
    for i_axis in range(3):
        gap = max(lo[i_axis] - p[i_axis], p[i_axis] - hi[i_axis], 0.0)
        gap_sq += gap * gap
    return gap_sq


@nb.njit(cache=True)
def find_twin(faces, faces_b, i_vb, i_va):
    """Return the last incident face traversing the directed edge from the second vertex to the first."""
    i_f_twin = -1
    for i_f in faces_b:
        for i_c in range(3):
            if faces[i_f, i_c] == i_vb and faces[i_f, (i_c + 1) % 3] == i_va:
                i_f_twin = i_f
    return i_f_twin


@nb.njit(inline="always")
def _are_tris_near(tris_new, hint_faces, n_tris, tris_in, bvh, tol_sq, p_buf, h_x, h_y, h_z, h_val, h_mask):
    """Return whether the centroids and edge midpoints of all replacement triangles stay within tolerance."""
    # Fail fast on triangle centroids first before checking all 3 edge midpoints
    for i_t in range(n_tris):
        i_f_hint = hint_faces[i_t]
        x1, y1, z1 = tris_new[i_t, 0, 0], tris_new[i_t, 0, 1], tris_new[i_t, 0, 2]
        x2, y2, z2 = tris_new[i_t, 1, 0], tris_new[i_t, 1, 1], tris_new[i_t, 1, 2]
        x3, y3, z3 = tris_new[i_t, 2, 0], tris_new[i_t, 2, 1], tris_new[i_t, 2, 2]
        if not is_point_near(
            (x1 + x2 + x3) / 3.0,
            (y1 + y2 + y3) / 3.0,
            (z1 + z2 + z3) / 3.0,
            tris_in,
            bvh,
            tol_sq,
            p_buf,
            h_x,
            h_y,
            h_z,
            h_val,
            h_mask,
            i_f_hint,
        ):
            return False
    for i_t in range(n_tris):
        i_f_hint = hint_faces[i_t]
        x1, y1, z1 = tris_new[i_t, 0, 0], tris_new[i_t, 0, 1], tris_new[i_t, 0, 2]
        x2, y2, z2 = tris_new[i_t, 1, 0], tris_new[i_t, 1, 1], tris_new[i_t, 1, 2]
        x3, y3, z3 = tris_new[i_t, 2, 0], tris_new[i_t, 2, 1], tris_new[i_t, 2, 2]
        if not is_point_near(
            0.5 * (x1 + x2),
            0.5 * (y1 + y2),
            0.5 * (z1 + z2),
            tris_in,
            bvh,
            tol_sq,
            p_buf,
            h_x,
            h_y,
            h_z,
            h_val,
            h_mask,
            i_f_hint,
        ):
            return False
        if not is_point_near(
            0.5 * (x2 + x3),
            0.5 * (y2 + y3),
            0.5 * (z2 + z3),
            tris_in,
            bvh,
            tol_sq,
            p_buf,
            h_x,
            h_y,
            h_z,
            h_val,
            h_mask,
            i_f_hint,
        ):
            return False
        if not is_point_near(
            0.5 * (x1 + x3),
            0.5 * (y1 + y3),
            0.5 * (z1 + z3),
            tris_in,
            bvh,
            tol_sq,
            p_buf,
            h_x,
            h_y,
            h_z,
            h_val,
            h_mask,
            i_f_hint,
        ):
            return False
    return True


@nb.njit(cache=True)
def _remove_needles(verts, faces, tol, move_tol, max_passes):
    """Collapse short edges and flip obtuse needle triangles while keeping surface deviation bounded."""
    n_faces = len(faces)
    tris_in = np.empty((n_faces, 3, 3), dtype=np.float64)
    tris_lo = np.empty((n_faces, 3), dtype=np.float64)
    tris_hi = np.empty((n_faces, 3), dtype=np.float64)
    for i_f in range(n_faces):
        for k in range(3):
            i_v = faces[i_f, k]
            tris_in[i_f, k, 0] = verts[i_v, 0]
            tris_in[i_f, k, 1] = verts[i_v, 1]
            tris_in[i_f, k, 2] = verts[i_v, 2]
        for a in range(3):
            tris_lo[i_f, a] = min(tris_in[i_f, 0, a], tris_in[i_f, 1, a], tris_in[i_f, 2, a])
            tris_hi[i_f, a] = max(tris_in[i_f, 0, a], tris_in[i_f, 1, a], tris_in[i_f, 2, a])
    bvh = build_bvh(tris_lo, tris_hi)
    move_tol_sq = move_tol * move_tol
    verts = verts.copy()
    faces = faces.copy()
    n_verts = len(verts)
    stamp = np.zeros(n_verts, dtype=np.int64)
    mark = 0

    # Scratch buffers hoisted out of the pass loop to avoid per-iteration heap allocations
    counts = np.empty(n_verts + 1, dtype=np.int64)
    vf_start = np.empty(n_verts + 1, dtype=np.int64)
    vf_end = np.empty(n_verts, dtype=np.int64)
    vf = np.empty(3 * n_faces, dtype=np.int64)
    is_alive = np.empty(n_faces, dtype=np.bool_)
    is_locked = np.empty(n_verts, dtype=np.bool_)
    is_dirty = np.ones(n_verts, dtype=np.bool_)
    lengths = np.empty((n_faces, 3), dtype=np.float64)
    normals = np.empty((n_faces, 3), dtype=np.float64)
    heights = np.empty(n_faces, dtype=np.float64)
    changed_buf = np.empty(0, dtype=np.int64)
    tris_new_buf = np.empty((0, 3, 3), dtype=np.float64)
    flip_changed = np.empty(2, dtype=np.int64)
    flip_tris_new = np.empty((2, 3, 3), dtype=np.float64)
    p_buf = np.empty(3, dtype=np.float64)
    cand_x = np.empty(3, dtype=np.float64)
    cand_y = np.empty(3, dtype=np.float64)
    cand_z = np.empty(3, dtype=np.float64)
    h_size = 65536
    h_mask = np.uint64(h_size - 1)
    h_x = np.empty(h_size, dtype=np.float64)
    h_y = np.empty(h_size, dtype=np.float64)
    h_z = np.empty(h_size, dtype=np.float64)
    h_val = np.zeros(h_size, dtype=np.int8)

    for i_f in range(n_faces):
        is_alive[i_f] = True
    for i_pass in range(max_passes):
        is_changed = False
        for i_v in range(n_verts + 1):
            counts[i_v] = 0
        for i_f in range(n_faces):
            if not is_alive[i_f]:
                continue
            counts[faces[i_f, 0] + 1] += 1
            counts[faces[i_f, 1] + 1] += 1
            counts[faces[i_f, 2] + 1] += 1
        acc = 0
        vf_start[0] = 0
        for i_v in range(n_verts):
            acc += counts[i_v + 1]
            vf_start[i_v + 1] = acc
            vf_end[i_v] = vf_start[i_v]
        for i_f in range(n_faces):
            if not is_alive[i_f]:
                continue
            i_v1 = faces[i_f, 0]
            i_v2 = faces[i_f, 1]
            i_v3 = faces[i_f, 2]
            vf[vf_end[i_v1]] = i_f
            vf_end[i_v1] += 1
            if i_v2 != i_v1:
                vf[vf_end[i_v2]] = i_f
                vf_end[i_v2] += 1
            if i_v3 != i_v1 and i_v3 != i_v2:
                vf[vf_end[i_v3]] = i_f
                vf_end[i_v3] += 1
        for i_v in range(n_verts):
            is_locked[i_v] = False
        n_cands = 0
        for i_f in range(n_faces):
            if not is_alive[i_f]:
                continue
            i_v1, i_v2, i_v3 = faces[i_f, 0], faces[i_f, 1], faces[i_f, 2]
            if not (is_dirty[i_v1] or is_dirty[i_v2] or is_dirty[i_v3]):
                continue
            x1, y1, z1 = verts[i_v1, 0], verts[i_v1, 1], verts[i_v1, 2]
            x2, y2, z2 = verts[i_v2, 0], verts[i_v2, 1], verts[i_v2, 2]
            x3, y3, z3 = verts[i_v3, 0], verts[i_v3, 1], verts[i_v3, 2]
            dx12, dy12, dz12 = x2 - x1, y2 - y1, z2 - z1
            dx23, dy23, dz23 = x3 - x2, y3 - y2, z3 - z2
            dx31, dy31, dz31 = x1 - x3, y1 - y3, z1 - z3
            l1 = np.sqrt(dx12 * dx12 + dy12 * dy12 + dz12 * dz12)
            l2 = np.sqrt(dx23 * dx23 + dy23 * dy23 + dz23 * dz23)
            l3 = np.sqrt(dx31 * dx31 + dy31 * dy31 + dz31 * dz31)
            lengths[i_f, 0] = l1
            lengths[i_f, 1] = l2
            lengths[i_f, 2] = l3
            ex, ey, ez = x3 - x1, y3 - y1, z3 - z1
            nx = dy12 * ez - dz12 * ey
            ny = dz12 * ex - dx12 * ez
            nz = dx12 * ey - dy12 * ex
            normals[i_f, 0] = nx
            normals[i_f, 1] = ny
            normals[i_f, 2] = nz
            lmax = l1
            lmax = max(lmax, l2)
            lmax = max(lmax, l3)
            h = np.sqrt(nx * nx + ny * ny + nz * nz) / lmax if lmax > 0.0 else 0.0
            heights[i_f] = h
            if h < tol:
                n_cands += 1
        if n_cands == 0:
            break
        candidates = np.empty(n_cands, dtype=np.int64)
        c_heights = np.empty(n_cands, dtype=np.float64)
        ci = 0
        for i_f in range(n_faces):
            if is_alive[i_f] and heights[i_f] < tol:
                v0, v1, v2 = faces[i_f, 0], faces[i_f, 1], faces[i_f, 2]
                if is_dirty[v0] or is_dirty[v1] or is_dirty[v2]:
                    candidates[ci] = i_f
                    c_heights[ci] = heights[i_f]
                    ci += 1
        order = np.argsort(c_heights, kind="mergesort")
        for oi in range(n_cands):
            i_f = candidates[order[oi]]
            if not is_alive[i_f]:
                continue
            fv0, fv1, fv2 = faces[i_f, 0], faces[i_f, 1], faces[i_f, 2]
            if is_locked[fv0] or is_locked[fv1] or is_locked[fv2]:
                continue
            l0, l1, l2 = lengths[i_f, 0], lengths[i_f, 1], lengths[i_f, 2]
            k_short = 0
            l_short = l0
            if l1 < l_short:
                k_short = 1
                l_short = l1
            if l2 < l_short:
                k_short = 2
                l_short = l2
            if l_short < tol:
                a = faces[i_f, k_short]
                b = faces[i_f, (k_short + 1) % 3]
                f_twin = find_twin(faces, vf[vf_start[b] : vf_end[b]], b, a)
                if f_twin < 0:
                    continue
                c_own = faces[i_f, (k_short + 2) % 3]
                c_twin = -1
                for k in range(3):
                    v = faces[f_twin, k]
                    if v != a and v != b:
                        c_twin = v
                        break
                mark += 1
                for slot in range(vf_start[a], vf_end[a]):
                    j = vf[slot]
                    stamp[faces[j, 0]] = mark
                    stamp[faces[j, 1]] = mark
                    stamp[faces[j, 2]] = mark
                if stamp[a] == mark:
                    stamp[a] = mark - 1
                n_common = 0
                is_bad = False
                mark2 = mark + 1
                for slot in range(vf_start[b], vf_end[b]):
                    j = vf[slot]
                    for k in range(3):
                        v = faces[j, k]
                        if v == b or stamp[v] != mark:
                            continue
                        stamp[v] = mark2
                        n_common += 1
                        if v != c_own and v != c_twin:
                            is_bad = True
                mark = mark2
                n_opposite = 1 if c_own == c_twin else 2
                if c_twin < 0 or is_bad or n_common != n_opposite:
                    continue
                need = (vf_end[a] - vf_start[a]) + (vf_end[b] - vf_start[b])
                if need > len(changed_buf):
                    changed_buf = np.empty(need, dtype=np.int64)
                    tris_new_buf = np.empty((need, 3, 3), dtype=np.float64)
                n_changed = 0
                for slot in range(vf_start[a], vf_end[a]):
                    j = vf[slot]
                    if j != i_f and j != f_twin:
                        changed_buf[n_changed] = j
                        n_changed += 1
                for slot in range(vf_start[b], vf_end[b]):
                    j = vf[slot]
                    if j == i_f or j == f_twin:
                        continue
                    is_dup = False
                    for m in range(n_changed):
                        if changed_buf[m] == j:
                            is_dup = True
                            break
                    if not is_dup:
                        changed_buf[n_changed] = j
                        n_changed += 1
                ax, ay, az = verts[a, 0], verts[a, 1], verts[a, 2]
                bx, by, bz = verts[b, 0], verts[b, 1], verts[b, 2]
                cand_x[0] = 0.5 * (ax + bx)
                cand_y[0] = 0.5 * (ay + by)
                cand_z[0] = 0.5 * (az + bz)
                cand_x[1] = ax
                cand_y[1] = ay
                cand_z[1] = az
                cand_x[2] = bx
                cand_y[2] = by
                cand_z[2] = bz
                tx = ty = tz = 0.0
                is_found = False
                for i_c in range(3):
                    cx, cy, cz = cand_x[i_c], cand_y[i_c], cand_z[i_c]
                    is_ok = True
                    for m in range(n_changed):
                        j = changed_buf[m]
                        j0, j1, j2 = faces[j, 0], faces[j, 1], faces[j, 2]
                        if j0 == a or j0 == b:
                            p0x, p0y, p0z = cx, cy, cz
                        else:
                            p0x, p0y, p0z = verts[j0, 0], verts[j0, 1], verts[j0, 2]
                        if j1 == a or j1 == b:
                            p1x, p1y, p1z = cx, cy, cz
                        else:
                            p1x, p1y, p1z = verts[j1, 0], verts[j1, 1], verts[j1, 2]
                        if j2 == a or j2 == b:
                            p2x, p2y, p2z = cx, cy, cz
                        else:
                            p2x, p2y, p2z = verts[j2, 0], verts[j2, 1], verts[j2, 2]
                        tris_new_buf[m, 0, 0] = p0x
                        tris_new_buf[m, 0, 1] = p0y
                        tris_new_buf[m, 0, 2] = p0z
                        tris_new_buf[m, 1, 0] = p1x
                        tris_new_buf[m, 1, 1] = p1y
                        tris_new_buf[m, 1, 2] = p1z
                        tris_new_buf[m, 2, 0] = p2x
                        tris_new_buf[m, 2, 1] = p2y
                        tris_new_buf[m, 2, 2] = p2z
                        u1x, u1y, u1z = p1x - p0x, p1y - p0y, p1z - p0z
                        u2x, u2y, u2z = p2x - p0x, p2y - p0y, p2z - p0z
                        nnx = u1y * u2z - u1z * u2y
                        nny = u1z * u2x - u1x * u2z
                        nnz = u1x * u2y - u1y * u2x
                        # Unlocked faces have not moved this pass, so cached normals[j] remain valid
                        if not (normals[j, 0] * nnx + normals[j, 1] * nny + normals[j, 2] * nnz > 0.0):
                            is_ok = False
                            break
                    if is_ok and _are_tris_near(
                        tris_new_buf,
                        changed_buf,
                        n_changed,
                        tris_in,
                        bvh,
                        move_tol_sq,
                        p_buf,
                        h_x,
                        h_y,
                        h_z,
                        h_val,
                        h_mask,
                    ):
                        tx, ty, tz = cx, cy, cz
                        is_found = True
                        break
                if not is_found:
                    continue
                verts[a, 0] = tx
                verts[a, 1] = ty
                verts[a, 2] = tz
                for m in range(n_changed):
                    j = changed_buf[m]
                    if faces[j, 0] == b:
                        faces[j, 0] = a
                    if faces[j, 1] == b:
                        faces[j, 1] = a
                    if faces[j, 2] == b:
                        faces[j, 2] = a
                is_alive[i_f] = False
                is_alive[f_twin] = False
                for slot in range(vf_start[a], vf_end[a]):
                    j = vf[slot]
                    is_locked[faces[j, 0]] = True
                    is_locked[faces[j, 1]] = True
                    is_locked[faces[j, 2]] = True
                for slot in range(vf_start[b], vf_end[b]):
                    j = vf[slot]
                    is_locked[faces[j, 0]] = True
                    is_locked[faces[j, 1]] = True
                    is_locked[faces[j, 2]] = True
                is_locked[a] = True
                is_locked[b] = True
                is_changed = True
            else:
                k_long = 0
                l_long = l0
                if l1 > l_long:
                    k_long = 1
                    l_long = l1
                if l2 > l_long:
                    k_long = 2
                    l_long = l2
                a = faces[i_f, k_long]
                b = faces[i_f, (k_long + 1) % 3]
                c = faces[i_f, (k_long + 2) % 3]
                f_twin = find_twin(faces, vf[vf_start[b] : vf_end[b]], b, a)
                if f_twin < 0 or not is_alive[f_twin]:
                    continue
                d = -1
                for k in range(3):
                    v = faces[f_twin, k]
                    if v != a and v != b:
                        d = v
                        break
                if d < 0:
                    continue
                is_adjacent = False
                for slot in range(vf_start[c], vf_end[c]):
                    j = vf[slot]
                    if faces[j, 0] == d or faces[j, 1] == d or faces[j, 2] == d:
                        is_adjacent = True
                        break
                if is_adjacent:
                    continue
                nrx = normals[i_f, 0] + normals[f_twin, 0]
                nry = normals[i_f, 1] + normals[f_twin, 1]
                nrz = normals[i_f, 2] + normals[f_twin, 2]
                ax, ay, az = verts[a, 0], verts[a, 1], verts[a, 2]
                bx, by, bz = verts[b, 0], verts[b, 1], verts[b, 2]
                cx, cy, cz = verts[c, 0], verts[c, 1], verts[c, 2]
                dx, dy, dz = verts[d, 0], verts[d, 1], verts[d, 2]
                u1x, u1y, u1z = dx - ax, dy - ay, dz - az
                u2x, u2y, u2z = cx - ax, cy - ay, cz - az
                n0x = u1y * u2z - u1z * u2y
                n0y = u1z * u2x - u1x * u2z
                n0z = u1x * u2y - u1y * u2x
                if n0x * nrx + n0y * nry + n0z * nrz <= 0.0:
                    continue
                la0 = np.sqrt(u1x * u1x + u1y * u1y + u1z * u1z)
                la1 = np.sqrt((cx - dx) ** 2 + (cy - dy) ** 2 + (cz - dz) ** 2)
                la2 = np.sqrt(u2x * u2x + u2y * u2y + u2z * u2z)
                lma = la0
                lma = max(lma, la1)
                lma = max(lma, la2)
                h0 = np.sqrt(n0x * n0x + n0y * n0y + n0z * n0z) / lma
                v1x, v1y, v1z = bx - dx, by - dy, bz - dz
                v2x, v2y, v2z = cx - dx, cy - dy, cz - dz
                n1x = v1y * v2z - v1z * v2y
                n1y = v1z * v2x - v1x * v2z
                n1z = v1x * v2y - v1y * v2x
                if n1x * nrx + n1y * nry + n1z * nrz <= 0.0:
                    continue
                lb0 = np.sqrt(v1x * v1x + v1y * v1y + v1z * v1z)
                lb1 = np.sqrt((cx - bx) ** 2 + (cy - by) ** 2 + (cz - bz) ** 2)
                lmb = lb0
                lmb = max(lmb, lb1)
                lmb = max(lmb, la1)
                h1 = np.sqrt(n1x * n1x + n1y * n1y + n1z * n1z) / lmb
                min_new = min(h1, h0)
                min_old = min(heights[f_twin], heights[i_f])
                if min_new <= min_old:
                    continue
                flip_tris_new[0, 0, 0] = ax
                flip_tris_new[0, 0, 1] = ay
                flip_tris_new[0, 0, 2] = az
                flip_tris_new[0, 1, 0] = dx
                flip_tris_new[0, 1, 1] = dy
                flip_tris_new[0, 1, 2] = dz
                flip_tris_new[0, 2, 0] = cx
                flip_tris_new[0, 2, 1] = cy
                flip_tris_new[0, 2, 2] = cz
                flip_tris_new[1, 0, 0] = dx
                flip_tris_new[1, 0, 1] = dy
                flip_tris_new[1, 0, 2] = dz
                flip_tris_new[1, 1, 0] = bx
                flip_tris_new[1, 1, 1] = by
                flip_tris_new[1, 1, 2] = bz
                flip_tris_new[1, 2, 0] = cx
                flip_tris_new[1, 2, 1] = cy
                flip_tris_new[1, 2, 2] = cz
                flip_changed[0] = i_f
                flip_changed[1] = f_twin
                if not _are_tris_near(
                    flip_tris_new, flip_changed, 2, tris_in, bvh, move_tol_sq, p_buf, h_x, h_y, h_z, h_val, h_mask
                ):
                    continue
                faces[i_f, 0] = a
                faces[i_f, 1] = d
                faces[i_f, 2] = c
                faces[f_twin, 0] = d
                faces[f_twin, 1] = b
                faces[f_twin, 2] = c
                is_locked[a] = True
                is_locked[b] = True
                is_locked[c] = True
                is_locked[d] = True
                is_changed = True
        if not is_changed:
            break
        for i_v in range(n_verts):
            is_dirty[i_v] = is_locked[i_v]
        for i_f in range(n_faces):
            if not is_alive[i_f]:
                continue
            i_v1, i_v2, i_v3 = faces[i_f, 0], faces[i_f, 1], faces[i_f, 2]
            if is_locked[i_v1] or is_locked[i_v2] or is_locked[i_v3]:
                is_dirty[i_v1] = True
                is_dirty[i_v2] = True
                is_dirty[i_v3] = True
    n_kept = 0
    for i_f in range(n_faces):
        if is_alive[i_f]:
            faces[n_kept, 0] = faces[i_f, 0]
            faces[n_kept, 1] = faces[i_f, 1]
            faces[n_kept, 2] = faces[i_f, 2]
            n_kept += 1
    return verts, faces[:n_kept]


@nb.njit(cache=True)
def _union_find_min_rep(n, a, b):
    """Connected components via union-find, returning the minimum node id of each component."""
    parent = np.arange(n, dtype=np.int64)
    for i_e in range(len(a)):
        root1 = a[i_e]
        while parent[root1] != root1:
            parent[root1] = parent[parent[root1]]
            root1 = parent[root1]
        root2 = b[i_e]
        while parent[root2] != root2:
            parent[root2] = parent[parent[root2]]
            root2 = parent[root2]
        if root1 < root2:
            parent[root2] = root1
        elif root2 < root1:
            parent[root1] = root2
    for i_node in range(n):
        root = i_node
        while parent[root] != root:
            root = parent[root]
        parent[i_node] = root
    return parent


@nb.njit(cache=True)
def _cancel_opposite_faces_packed(faces):
    """Cancel opposite-orientation duplicate faces and sort lexicographically using packed int64 keys."""
    n_faces = len(faces)
    keys = np.empty(n_faces, dtype=np.int64)
    signs = np.empty(n_faces, dtype=np.int8)
    for i_f in range(n_faces):
        i_v1, i_v2, i_v3 = faces[i_f, 0], faces[i_f, 1], faces[i_f, 2]
        if i_v1 < i_v2 and i_v1 < i_v3:
            c1, c2, c3 = i_v1, i_v2, i_v3
        elif i_v2 < i_v3:
            c1, c2, c3 = i_v2, i_v3, i_v1
        else:
            c1, c2, c3 = i_v3, i_v1, i_v2
        if c2 < c3:
            keys[i_f] = (c1 << 42) | (c2 << 21) | c3
            signs[i_f] = 1
        else:
            keys[i_f] = (c1 << 42) | (c3 << 21) | c2
            signs[i_f] = -1
    order = np.argsort(keys)
    out = np.empty((n_faces, 3), dtype=np.int64)
    m = 0
    i = 0
    while i < n_faces:
        k0 = keys[order[i]]
        net = np.int64(signs[order[i]])
        j = i + 1
        while j < n_faces and keys[order[j]] == k0:
            net += signs[order[j]]
            j += 1
        if net != 0:
            c0 = k0 >> 42
            c1 = (k0 >> 21) & 0x1FFFFF
            c2 = k0 & 0x1FFFFF
            if net > 0:
                for _ in range(net):
                    out[m, 0] = c0
                    out[m, 1] = c1
                    out[m, 2] = c2
                    m += 1
            else:
                for _ in range(-net):
                    out[m, 0] = c0
                    out[m, 1] = c2
                    out[m, 2] = c1
                    m += 1
        i = j
    return out[:m]


def remove_needles(verts: np.ndarray, faces: np.ndarray, tol: float, move_tol: float, max_passes: int = 100):
    """Remove the needles and caps that rounding the exact union to floats leaves, keeping the mesh closed and manifold.

    An edge shorter than 'tol' collapses to its midpoint, or an endpoint, when the link condition holds and no face
    flips. A triangle whose vertex lies within 'tol' of the opposite edge gets that edge flipped, unless the flip folds
    the surface. Every collapse and flip keeps the new faces within 'move_tol' of the input surface. Each pass edits
    faces around unlocked vertices only and locks the vertices it touches, so the adjacency built at its start stays
    valid for every edit it makes.
    """
    verts, faces = _remove_needles(
        np.ascontiguousarray(verts, dtype=np.float64),
        np.ascontiguousarray(faces, dtype=np.int64),
        tol,
        move_tol,
        max_passes,
    )
    used = np.unique(faces)
    remap = np.full(len(verts), -1)
    remap[used] = np.arange(len(used))
    return verts[used], remap[faces]


@nb.njit(cache=True)
def is_closed_oriented_edges(faces):
    """Return whether each edge has two oppositely oriented faces."""
    n_faces = len(faces)
    if n_faces == 0:
        return False
    n_verts = 0
    for i_f in range(n_faces):
        for i in range(3):
            if faces[i_f, i] >= n_verts:
                n_verts = faces[i_f, i] + 1
    fwd = np.empty(3 * n_faces, dtype=np.int64)
    rev = np.empty(3 * n_faces, dtype=np.int64)
    for i_f in range(n_faces):
        i_v1, i_v2, i_v3 = faces[i_f, 0], faces[i_f, 1], faces[i_f, 2]
        if i_v1 == i_v2 or i_v2 == i_v3 or i_v3 == i_v1:
            return False
        fwd[3 * i_f] = i_v1 * n_verts + i_v2
        fwd[3 * i_f + 1] = i_v2 * n_verts + i_v3
        fwd[3 * i_f + 2] = i_v3 * n_verts + i_v1
        rev[3 * i_f] = i_v2 * n_verts + i_v1
        rev[3 * i_f + 1] = i_v3 * n_verts + i_v2
        rev[3 * i_f + 2] = i_v1 * n_verts + i_v3
    fwd.sort()
    rev.sort()
    for i_e in range(3 * n_faces):
        if fwd[i_e] != rev[i_e]:
            return False
        if i_e > 0 and fwd[i_e] == fwd[i_e - 1]:
            return False
    return True


def split_pinches(verts: np.ndarray, faces: np.ndarray, weld_tol: float):
    """Make a closed, consistently oriented mesh manifold by cancelling fins and splitting the vertices of pinches.

    Two faces on the same three vertices with opposite orientations bound no volume: both go. Around an edge held by
    more than two faces, each face is paired with the next one in angular order across the solid wedge between them.
    Every fan of faces joined by those pairs then gets its own copy of the vertex, so that solids touching along an edge
    or at a vertex keep it each. Vertices closer than 'weld_tol' merge first, so that a fin folded onto nearby vertices
    cancels too.
    """
    pairs = cKDTree(verts).query_pairs(weld_tol, output_type="ndarray")
    if len(pairs):
        reps = _union_find_min_rep(len(verts), pairs[:, 0], pairs[:, 1])
        kept, rank = np.unique(reps, return_inverse=True)
        verts, faces = verts[kept], rank[faces]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    if len(faces) and len(verts) < (1 << 21):
        faces = _cancel_opposite_faces_packed(faces)
    else:
        rot = np.argmin(faces, axis=1)
        canon = np.stack([faces[np.arange(len(faces)), (rot + k) % 3] for k in range(3)], axis=1)
        is_fwd = canon[:, 1] < canon[:, 2]
        key = np.where(is_fwd[:, None], canon, canon[:, [0, 2, 1]])
        keys, inverse = np.unique(key, axis=0, return_inverse=True)
        net = np.zeros(len(keys), dtype=np.int64)
        np.add.at(net, inverse.ravel(), np.where(is_fwd, 1, -1))
        faces = np.concatenate(
            [
                np.repeat(keys, np.maximum(net, 0), axis=0),
                np.repeat(keys[:, [0, 2, 1]], np.maximum(-net, 0), axis=0),
            ]
        )
    faces = faces[np.lexsort(faces.T[::-1])]
    n_corners = 3 * len(faces)
    starts, ends = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    corners = np.arange(n_corners)
    # The corner after each corner of a face holds the end of the edge starting at it.
    corners_next = corners - corners % 3 + (corners % 3 + 1) % 3
    lo, hi = np.minimum(starts, ends), np.maximum(starts, ends)
    if len(verts) < (1 << 31):
        ekeys = (lo << 31) | hi
        order = np.argsort(ekeys, kind="stable")
        ek_s = ekeys[order]
        is_new = np.r_[True, ek_s[1:] != ek_s[:-1]]
    else:
        order = np.lexsort((corners, hi, lo))
        is_new = np.r_[True, (lo[order][1:] != lo[order][:-1]) | (hi[order][1:] != hi[order][:-1])]
    group_starts = np.flatnonzero(is_new)
    counts = np.diff(np.r_[group_starts, len(order)])
    first, second = order[group_starts[counts == 2]], order[group_starts[counts == 2] + 1]
    is_twin = starts[first] == ends[second]
    pairs = [np.stack([first[is_twin], second[is_twin]], axis=1)]
    # An edge whose faces cannot pair across solid wedges keeps its two vertices: its corners all join at each end.
    groups_kept = [order[group_starts[i_g] : group_starts[i_g] + 2] for i_g in np.flatnonzero(counts == 2)[~is_twin]]
    groups_paired = []
    for i_g in np.flatnonzero(counts > 2):
        group = order[group_starts[i_g] : group_starts[i_g] + counts[i_g]]
        a, b = lo[group[0]], hi[group[0]]
        edge_vec = verts[b] - verts[a]
        edge_len = np.linalg.norm(edge_vec)
        if edge_len <= 0.0:
            groups_kept.append(group)
            continue
        axis = edge_vec / edge_len
        w = verts[starts[corners_next[corners_next[group]]]] - verts[a]
        w -= (w @ axis)[:, None] * axis
        w_norms = np.linalg.norm(w, axis=1)
        nz = np.flatnonzero(w_norms > 0.0)
        if not len(nz):
            groups_kept.append(group)
            continue
        e_1 = w[nz[0]] / w_norms[nz[0]]
        group = group[np.argsort(np.arctan2(w @ np.cross(axis, e_1), w @ e_1), kind="stable")]
        is_ab = starts[group] == a
        if 2 * is_ab.sum() != len(group):
            groups_kept.append(group)
            continue
        # A face running a to b has its outward normal toward increasing angle, so that the solid lies between it and
        # the face before it, which runs b to a. Each face running b to a opens a wedge that the next unmatched face
        # running a to b closes, as brackets: starting after the lowest running count, no count goes negative.
        depth = np.cumsum(np.where(is_ab, -1, 1))
        k_first = (int(np.argmin(depth)) + 1) % len(group)
        group, is_ab = np.roll(group, -k_first), np.roll(is_ab, -k_first)
        opened, group_pairs = [], []
        for corner, is_close in zip(group, is_ab):
            if is_close:
                group_pairs.append((opened.pop(), corner))
            else:
                opened.append(corner)
        pairs.append(np.array(group_pairs))
        groups_paired.append(group_pairs)
    pairs = np.concatenate(pairs)
    # Twin corners run one edge both ways: the start of each meets the end of the other.
    links = [
        np.stack([pairs[:, 0], corners_next[pairs[:, 1]]], axis=1),
        np.stack([pairs[:, 1], corners_next[pairs[:, 0]]], axis=1),
    ]
    for group in groups_kept:
        ends_corner = np.r_[group, corners_next[group]]
        ends_vert = starts[ends_corner]
        for vert in np.unique(ends_vert):
            same = ends_corner[ends_vert == vert]
            links.append(np.stack([same[:-1], same[1:]], axis=1))
    links = np.concatenate(links)
    reps = _union_find_min_rep(n_corners, links[:, 0], links[:, 1])
    fans, faces_fan = np.unique(reps, return_inverse=True)
    verts, faces = verts[starts[fans]], faces_fan.reshape(-1, 3)
    # Where the faces of two wedges still join around both ends of the edge, no vertex copy separates them: the edge
    # splits at its midpoint instead, with one copy of the midpoint for each pair of faces.
    faces_new, verts_new, is_split = [], [], np.zeros(len(faces), dtype=bool)
    for group_pairs in groups_paired:
        group = np.array(group_pairs).ravel()
        faces_group = group // 3
        if is_split[faces_group].any() or len(np.unique(faces.ravel()[np.r_[group, corners_next[group]]])) > 2:
            continue
        is_split[faces_group] = True
        for pair in group_pairs:
            mid = len(verts) + len(verts_new)
            verts_new.append(0.5 * (verts[faces.ravel()[pair[0]]] + verts[faces.ravel()[corners_next[pair[0]]]]))
            for corner in pair:
                i_f, k = divmod(int(corner), 3)
                start, end, third = faces[i_f, k], faces[i_f, (k + 1) % 3], faces[i_f, (k + 2) % 3]
                faces_new += [(start, mid, third), (mid, end, third)]
    if not faces_new:
        return verts, faces
    return np.concatenate([verts, np.array(verts_new)]), np.concatenate([faces[~is_split], np.array(faces_new)])


def face_components(faces: np.ndarray, *, only_degree2: bool = False, mask: np.ndarray | None = None) -> np.ndarray:
    """Return dense 0..n_comp-1 face connected-component labels across shared edges."""
    n_faces = len(faces)
    if n_faces == 0:
        return np.empty(0, dtype=np.int64)
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape((-1, 2)), axis=1)
    max_v = int(edges[:, 1].max()) + 1
    if max_v < (1 << 31):
        keys = (edges[:, 0] << 31) | edges[:, 1]
        order = np.argsort(keys, kind="stable")
        skeys = keys[order]
        is_same = skeys[1:] == skeys[:-1]
    else:
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        se = edges[order]
        is_same = (se[1:, 0] == se[:-1, 0]) & (se[1:, 1] == se[:-1, 1])
    if only_degree2:
        is_prev_same = np.concatenate(([False], is_same[:-1]))
        is_next_same = np.concatenate((is_same[1:], [False]))
        is_pair = is_same & ~is_prev_same & ~is_next_same
    else:
        is_pair = is_same
    fa = order[:-1][is_pair] // 3
    fb = order[1:][is_pair] // 3
    if mask is not None:
        is_masked = mask[fa] & mask[fb]
        fa = fa[is_masked]
        fb = fb[is_masked]
    reps = _union_find_min_rep(n_faces, fa, fb)
    _, labels = np.unique(reps[mask] if mask is not None else reps, return_inverse=True)
    return labels
