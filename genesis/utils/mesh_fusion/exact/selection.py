"""Boundary region selection via filtered ray casting and exact symbolic winding."""

from typing import NamedTuple

import numba as nb
import numpy as np

from genesis.utils.mesh import BoxBVH, build_bvh, bvh_stack_depth

from .predicates import (
    orientation_interval_2d,
    plane_value,
)


class SelectionPrecomp(NamedTuple):
    """Precomputed face planes, owner groupings, and bounding boxes shared by union_boundary and selection."""

    tri_normals: np.ndarray
    tri_products: np.ndarray
    labels: np.ndarray
    face_order: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    face_lower: np.ndarray
    face_upper: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    owner_bvh: BoxBVH


def _symbolic_winding(triangles, normals, coefficients, denominator, initial=None, initial_count=0):
    """Count signed ray crossings at a polynomial point in a positive infinitesimal, divided by denominator."""
    # A nonzero quadratic in k has at most two roots, so moment-curve directions eventually avoid every edge.
    c0 = coefficients[0]
    n_c = len(coefficients)
    max_attempts = 6 * len(triangles) + 4 if triangles is not None else 1
    attempt = 0
    while attempt < max_attempts:
        if attempt == 0 and initial is not None:
            cand_tris, cand_nrms = initial
            count = initial_count
        else:
            cand_tris, cand_nrms = triangles, normals
            count = 0
        ambiguous = False
        if attempt < 3:
            ax = attempt
            x, y = (ax + 1) % 3, (ax + 2) % 3
            for triangle, normal in zip(cand_tris, cand_nrms):
                facing = normal[ax]
                if facing == 0:
                    continue
                t0 = triangle[0]
                n0, n1, n2 = normal[0], normal[1], normal[2]
                d0 = (
                    n0 * (t0[0] * denominator - c0[0])
                    + n1 * (t0[1] * denominator - c0[1])
                    + n2 * (t0[2] * denominator - c0[2])
                )
                if d0 != 0:
                    distance = 1 if d0 > 0 else -1
                else:
                    distance = 0
                    for coeff in coefficients[1:]:
                        v = -(n0 * coeff[0] + n1 * coeff[1] + n2 * coeff[2])
                        if v != 0:
                            distance = 1 if v > 0 else -1
                            break
                if distance * facing < 0:
                    continue
                has_pos = False
                has_neg = False
                has_zero = False
                for edge in range(3):
                    a = triangle[edge]
                    b = triangle[(edge + 1) % 3]
                    dx = b[x] - a[x]
                    dy = b[y] - a[y]
                    v0 = (a[x] * b[y] - a[y] * b[x]) * denominator + dx * c0[y] - dy * c0[x]
                    if v0 != 0:
                        s = 1 if v0 > 0 else -1
                    else:
                        s = 0
                        for coeff in coefficients[1:]:
                            vo = dx * coeff[y] - dy * coeff[x]
                            if vo != 0:
                                s = 1 if vo > 0 else -1
                                break
                    if s > 0:
                        has_pos = True
                    elif s < 0:
                        has_neg = True
                    else:
                        has_zero = True
                    if has_pos and has_neg:
                        break
                if has_pos and has_neg:
                    continue
                if has_zero:
                    ambiguous = True
                    break
                assert distance != 0, "A symbolic cell sample must leave every boundary it meets."
                count += 1 if facing > 0 else -1
        else:
            direction = (1, attempt - 2, (attempt - 2) ** 2)
            for triangle, normal in zip(cand_tris, cand_nrms):
                facing = normal[0] * direction[0] + normal[1] * direction[1] + normal[2] * direction[2]
                if facing == 0:
                    continue
                dist_terms = (
                    sum(normal[axis] * (triangle[0][axis] * denominator - c0[axis]) for axis in range(3)),
                ) + tuple(
                    -sum(normal[axis] * coefficient[axis] for axis in range(3)) for coefficient in coefficients[1:]
                )
                distance = next((1 if v > 0 else -1 for v in dist_terms if v != 0), 0)
                if distance * facing < 0:
                    continue
                signs = []
                for edge in range(3):
                    a, b = triangle[edge], triangle[(edge + 1) % 3]
                    delta = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
                    values = [0] * n_c
                    for axis in range(3):
                        x, y = (axis + 1) % 3, (axis + 2) % 3
                        values[0] += direction[axis] * (
                            (a[x] * b[y] - a[y] * b[x]) * denominator + delta[x] * c0[y] - delta[y] * c0[x]
                        )
                        for order in range(1, n_c):
                            values[order] += direction[axis] * (
                                delta[x] * coefficients[order][y] - delta[y] * coefficients[order][x]
                            )
                    signs.append(next((1 if v > 0 else -1 for v in values if v != 0), 0))
                if min(signs) < 0 < max(signs):
                    continue
                if 0 in signs:
                    ambiguous = True
                    break
                assert distance != 0, "A symbolic cell sample must leave every boundary it meets."
                count += 1 if facing > 0 else -1
        if not ambiguous:
            return count
        attempt += 1
    raise AssertionError("No generic ray direction found for a symbolic sample.")


def _pack_owner_face_bvhs(face_order, starts, ends, face_lower, face_upper):
    """Build one compact flat BVH array covering every owner with > 16 faces using build_bvh."""
    n_owners = len(starts)
    order = face_order.copy()
    owner_root = np.full(n_owners, -1, dtype=np.int64)
    left_parts: list[np.ndarray] = []
    start_parts: list[np.ndarray] = []
    end_parts: list[np.ndarray] = []
    lo_parts: list[np.ndarray] = []
    hi_parts: list[np.ndarray] = []
    node_offset = 0
    max_owner_faces = 0
    for i_o in range(n_owners):
        s0 = int(starts[i_o])
        e0 = int(ends[i_o])
        cnt_o = e0 - s0
        if cnt_o <= 16:
            continue
        max_owner_faces = max(max_owner_faces, cnt_o)
        owner_faces = face_order[s0:e0]
        bvh = build_bvh(face_lower[owner_faces], face_upper[owner_faces])
        owner_root[i_o] = node_offset
        left_shifted = np.where(bvh.left >= 0, bvh.left + node_offset, -1)
        left_parts.append(left_shifted)
        start_parts.append(bvh.start + s0)
        end_parts.append(bvh.end + s0)
        lo_parts.append(bvh.lower)
        hi_parts.append(bvh.upper)
        order[s0:e0] = owner_faces[bvh.order]
        node_offset += len(bvh.left)
    if node_offset == 0:
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_f64 = np.empty((0, 3), dtype=np.float64)
        return owner_root, empty_i64, empty_i64, empty_i64, empty_f64, empty_f64, order, 1
    return (
        owner_root,
        np.concatenate(left_parts),
        np.concatenate(start_parts),
        np.concatenate(end_parts),
        np.concatenate(lo_parts),
        np.concatenate(hi_parts),
        order,
        int(bvh_stack_depth(max_owner_faces)),
    )


@nb.njit(inline="always")
def _ray_cross_face(
    face,
    verts,
    faces,
    normals,
    products,
    face_lower,
    face_upper,
    all_lo,
    all_hi,
    pt_idx,
    point,
    lo0,
    lo1,
    hi1,
    lo2,
    hi2,
    rad0,
    rad1,
    rad2,
    epsilon,
    underflow,
):
    """Return +1/-1 for a certified ray crossing, 0 for a miss, or 2 when exact fallback is needed."""
    if (
        lo0 > face_upper[face, 0]
        or lo1 > face_upper[face, 1]
        or hi1 < face_lower[face, 1]
        or lo2 > face_upper[face, 2]
        or hi2 < face_lower[face, 2]
    ):
        return 0
    positive = False
    negative = False
    uncertain = False
    for edge in range(3):
        a = faces[face, edge]
        b = faces[face, (edge + 1) % 3]
        low, high = orientation_interval_2d(all_lo, all_hi, pt_idx, a, b, 1, 2)
        if low > 0.0:
            positive = True
        elif high < 0.0:
            negative = True
        else:
            uncertain = True
        if positive and negative:
            return 0
    if uncertain:
        return 2
    value, error = plane_value(verts[faces[face, 0]], normals[face], products[face], point, epsilon, underflow)
    error += (abs(normals[face, 0]) + 64.0 * epsilon * products[face, 0] + underflow) * rad0
    error += (abs(normals[face, 1]) + 64.0 * epsilon * products[face, 1] + underflow) * rad1
    error += (abs(normals[face, 2]) + 64.0 * epsilon * products[face, 2] + underflow) * rad2
    error = np.nextafter(2.0 * error, np.inf)
    if not np.isfinite(value) or not np.isfinite(error) or abs(value) <= error:
        return 2
    if (value < 0.0) == positive:
        return 1 if positive else -1
    return 0


@nb.njit(cache=True)
def _select_early_exit(
    verts,
    faces,
    normals,
    products,
    points,
    pts_lo,
    pts_hi,
    source_owners,
    labels,
    face_order,
    starts,
    ends,
    owner_lower,
    owner_upper,
    face_lower,
    face_upper,
    owner_bvh,
    owner_root,
    fb_left,
    fb_start,
    fb_end,
    fb_lo,
    fb_hi,
    f_order,
    fstack_depth,
):
    """Per-owner BVH + per-owner face-BVH ray classification with +x/+y retries in Numba."""
    n_verts = len(verts)
    n_queries = len(points)
    all_lo = np.empty((n_verts + n_queries, 3), dtype=np.float64)
    all_hi = np.empty((n_verts + n_queries, 3), dtype=np.float64)
    all_lo[:n_verts] = verts
    all_hi[:n_verts] = verts
    all_lo[n_verts:] = pts_lo
    all_hi[n_verts:] = pts_hi
    epsilon = np.finfo(np.float64).eps
    underflow = 64.0 * np.finfo(np.float64).tiny

    is_keep = np.ones(n_queries, dtype=np.bool_)
    unc_q = nb.typed.List.empty_list(nb.int64)
    unc_o = nb.typed.List.empty_list(nb.int64)
    unc_cnt = nb.typed.List.empty_list(nb.int64)
    unc_f_start = nb.typed.List.empty_list(nb.int64)
    unc_faces = nb.typed.List.empty_list(nb.int64)
    stack = np.empty(bvh_stack_depth(len(owner_bvh.order)), dtype=np.int64)
    fstack = np.empty(fstack_depth, dtype=np.int64)

    for query in range(n_queries):
        lo0, lo1, lo2 = pts_lo[query, 0], pts_lo[query, 1], pts_lo[query, 2]
        hi0, hi1, hi2 = pts_hi[query, 0], pts_hi[query, 1], pts_hi[query, 2]
        rad0 = np.nextafter(max(points[query, 0] - lo0, hi0 - points[query, 0]), np.inf)
        rad1 = np.nextafter(max(points[query, 1] - lo1, hi1 - points[query, 1]), np.inf)
        rad2 = np.nextafter(max(points[query, 2] - lo2, hi2 - points[query, 2]), np.inf)
        i_src_owner = source_owners[query]
        pt_idx = n_verts + query
        q_unc_start = len(unc_q)
        is_killed = False

        stack[0] = 0
        sp = 1
        while sp > 0 and not is_killed:
            sp -= 1
            node = stack[sp]
            if (
                hi0 < owner_bvh.lower[node, 0]
                or lo0 > owner_bvh.upper[node, 0]
                or hi1 < owner_bvh.lower[node, 1]
                or lo1 > owner_bvh.upper[node, 1]
                or hi2 < owner_bvh.lower[node, 2]
                or lo2 > owner_bvh.upper[node, 2]
            ):
                continue
            if owner_bvh.left[node] >= 0:
                stack[sp] = owner_bvh.left[node]
                stack[sp + 1] = owner_bvh.left[node] + 1
                sp += 2
                continue
            for slot in range(owner_bvh.start[node], owner_bvh.end[node]):
                i_owner = owner_bvh.order[slot]
                if labels[i_owner] == i_src_owner:
                    continue
                if (
                    hi0 < owner_lower[i_owner, 0]
                    or lo0 > owner_upper[i_owner, 0]
                    or hi1 < owner_lower[i_owner, 1]
                    or lo1 > owner_upper[i_owner, 1]
                    or hi2 < owner_lower[i_owner, 2]
                    or lo2 > owner_upper[i_owner, 2]
                ):
                    continue
                count = 0
                has_unc = False
                f_start_here = len(unc_faces)
                oroot = owner_root[i_owner]
                if oroot >= 0:
                    fsp = 1
                    fstack[0] = oroot
                    while fsp > 0:
                        fsp -= 1
                        nd = fstack[fsp]
                        if (
                            lo0 > fb_hi[nd, 0]
                            or lo1 > fb_hi[nd, 1]
                            or hi1 < fb_lo[nd, 1]
                            or lo2 > fb_hi[nd, 2]
                            or hi2 < fb_lo[nd, 2]
                        ):
                            continue
                        lf = fb_left[nd]
                        if lf >= 0:
                            fstack[fsp] = lf
                            fstack[fsp + 1] = lf + 1
                            fsp += 2
                            continue
                        for fslot in range(fb_start[nd], fb_end[nd]):
                            face = f_order[fslot]
                            delta = _ray_cross_face(
                                face,
                                verts,
                                faces,
                                normals,
                                products,
                                face_lower,
                                face_upper,
                                all_lo,
                                all_hi,
                                pt_idx,
                                points[query],
                                lo0,
                                lo1,
                                hi1,
                                lo2,
                                hi2,
                                rad0,
                                rad1,
                                rad2,
                                epsilon,
                                underflow,
                            )
                            if delta == 2:
                                has_unc = True
                                unc_faces.append(face)
                            else:
                                count += delta
                else:
                    for fslot in range(starts[i_owner], ends[i_owner]):
                        face = f_order[fslot]
                        delta = _ray_cross_face(
                            face,
                            verts,
                            faces,
                            normals,
                            products,
                            face_lower,
                            face_upper,
                            all_lo,
                            all_hi,
                            pt_idx,
                            points[query],
                            lo0,
                            lo1,
                            hi1,
                            lo2,
                            hi2,
                            rad0,
                            rad1,
                            rad2,
                            epsilon,
                            underflow,
                        )
                        if delta == 2:
                            has_unc = True
                            unc_faces.append(face)
                        else:
                            count += delta
                if not has_unc:
                    if count != 0:
                        is_keep[query] = False
                        is_killed = True
                        break
                else:
                    unc_q.append(query)
                    unc_o.append(i_owner)
                    unc_cnt.append(count)
                    unc_f_start.append(f_start_here)
        if is_killed:
            while len(unc_q) > q_unc_start:
                unc_q.pop()
                unc_o.pop()
                unc_cnt.pop()
                fs_old = unc_f_start.pop()
                while len(unc_faces) > fs_old:
                    unc_faces.pop()
    m = len(unc_q)
    out_q = np.empty(m, dtype=np.int64)
    out_o = np.empty(m, dtype=np.int64)
    out_c = np.empty(m, dtype=np.int64)
    out_fs = np.empty(m + 1, dtype=np.int64)
    for i_u in range(m):
        out_q[i_u] = unc_q[i_u]
        out_o[i_u] = unc_o[i_u]
        out_c[i_u] = unc_cnt[i_u]
        out_fs[i_u] = unc_f_start[i_u]
    out_fs[m] = len(unc_faces)
    out_f = np.empty(len(unc_faces), dtype=np.int64)
    for i_uf in range(len(unc_faces)):
        out_f[i_uf] = unc_faces[i_uf]
    return is_keep, out_q, out_o, out_c, out_fs, out_f


def select_boundary_regions(
    verts,
    faces,
    owners,
    arrangement,
    arr_rounded,
    cycles,
    axes,
    exact,
    scale,
    normals,
    *,
    exact_list=None,
    normals_list=None,
    precomp: SelectionPrecomp,
):
    """Select positive-orientation boundary regions lying on the outer surface of the union."""
    selected = np.flatnonzero(cycles.orientation > 0)
    if not len(selected):
        return selected
    halfedges = cycles.halfedges[cycles.offsets[selected]]
    va_idx = arrangement.edges[halfedges // 2, halfedges % 2]
    vb_idx = arrangement.edges[halfedges // 2, 1 - halfedges % 2]
    va_f = arr_rounded[va_idx]
    vb_f = arr_rounded[vb_idx]
    rounded = 0.5 * (va_f + vb_f)
    pts_lo = np.nextafter(0.5 * (np.nextafter(va_f, -np.inf) + np.nextafter(vb_f, -np.inf)), -np.inf)
    pts_hi = np.nextafter(0.5 * (np.nextafter(va_f, np.inf) + np.nextafter(vb_f, np.inf)), np.inf)

    (
        tri_normals,
        tri_products,
        labels,
        face_order,
        starts,
        ends,
        face_lower,
        face_upper,
        lower,
        upper,
        owner_bvh,
    ) = precomp

    owner_root, fb_left, fb_start, fb_end, fb_lo, fb_hi, f_order, fstack_depth = _pack_owner_face_bvhs(
        face_order, starts, ends, face_lower, face_upper
    )
    is_keep, unc_q, unc_o, unc_cnt, unc_fs, unc_faces = _select_early_exit(
        verts,
        faces,
        tri_normals,
        tri_products,
        rounded,
        pts_lo,
        pts_hi,
        owners[cycles.face_idx[selected]],
        labels,
        face_order,
        starts,
        ends,
        lower,
        upper,
        face_lower,
        face_upper,
        owner_bvh,
        owner_root,
        fb_left,
        fb_start,
        fb_end,
        fb_lo,
        fb_hi,
        f_order,
        fstack_depth,
    )
    if not len(unc_q):
        return selected[is_keep]

    if exact_list is None:
        exact_list = exact.tolist()
    if normals_list is None:
        normals_list = normals.tolist()
    faces_list = faces.tolist()
    face_tri_cache = {}
    arr_verts_list = arrangement.vertices.tolist()
    sel_faces = cycles.face_idx[selected]

    for g in range(len(unc_q)):
        query = int(unc_q[g])
        if not is_keep[query]:
            continue
        i_owner = int(unc_o[g])
        count = int(unc_cnt[g])
        cands_list = unc_faces[unc_fs[g] : unc_fs[g + 1]].tolist()
        face = int(sel_faces[query])
        normal = normals_list[face]
        a_pt = arr_verts_list[int(va_idx[query])]
        b_pt = arr_verts_list[int(vb_idx[query])]
        aw, bw = a_pt[3], b_pt[3]
        if aw == bw:
            num0 = a_pt[0] + b_pt[0]
            num1 = a_pt[1] + b_pt[1]
            num2 = a_pt[2] + b_pt[2]
            den = 2 * aw
            d0 = b_pt[0] - a_pt[0]
            d1 = b_pt[1] - a_pt[1]
            d2 = b_pt[2] - a_pt[2]
        else:
            num0 = a_pt[0] * bw + b_pt[0] * aw
            num1 = a_pt[1] * bw + b_pt[1] * aw
            num2 = a_pt[2] * bw + b_pt[2] * aw
            den = 2 * aw * bw
            d0 = b_pt[0] * aw - a_pt[0] * bw
            d1 = b_pt[1] * aw - a_pt[1] * bw
            d2 = b_pt[2] * aw - a_pt[2] * bw
        i0 = normal[1] * d2 - normal[2] * d1
        i1 = normal[2] * d0 - normal[0] * d2
        i2 = normal[0] * d1 - normal[1] * d0
        if normal[int(axes[face])] < 0:
            i0, i1, i2 = -i0, -i1, -i2
        coefficients = (
            (num0, num1, num2),
            (i0 * den, i1 * den, i2 * den),
            (normal[0] * den, normal[1] * den, normal[2] * den),
            (d0 * den, d1 * den, d2 * den),
        )
        init_tris = []
        for fi in cands_list:
            tri = face_tri_cache.get(fi)
            if tri is None:
                f_row = faces_list[fi]
                tri = (exact_list[f_row[0]], exact_list[f_row[1]], exact_list[f_row[2]])
                face_tri_cache[fi] = tri
            init_tris.append(tri)
        init_nrms = [normals_list[fi] for fi in cands_list]
        initial = (init_tris, init_nrms)
        # Three mutually orthogonal perturbation vectors span R^3, so +x ray attempt 0 is never edge-ambiguous
        if _symbolic_winding(None, None, coefficients, den, initial, count) != 0:
            is_keep[query] = False
        elif labels[i_owner] < owners[face]:
            interior = (
                coefficients[0],
                coefficients[1],
                (-coefficients[2][0], -coefficients[2][1], -coefficients[2][2]),
                coefficients[3],
            )
            if _symbolic_winding(None, None, interior, den, initial, count) != 0:
                is_keep[query] = False
    return selected[is_keep]
