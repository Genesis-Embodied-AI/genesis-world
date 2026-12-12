"""Boundary region selection via filtered ray casting and exact symbolic winding."""

from fractions import Fraction
from math import gcd
from typing import NamedTuple

import numba as nb
import numpy as np

from ..bvh import build_bvh, bvh_stack_depth
from .predicates import (
    integer_coordinates,
    orientation_interval_2d,
    plane_value,
    triangle_planes,
)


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


class _OwnerBVHNode(NamedTuple):
    start: int
    end: int
    left: int
    lo_x: float
    lo_y: float
    lo_z: float
    hi_x: float
    hi_y: float
    hi_z: float


_OWNER_BVH_NODE_TYPE = nb.typeof(_OwnerBVHNode(0, 0, -1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))


@nb.njit(cache=True)
def _build_owner_face_bvhs(face_order, starts, ends, face_lower, face_upper):
    """Build one compact flat BVH array covering every owner with > 16 faces."""
    n_owners = len(starts)
    max_owner_faces = 0
    for o in range(n_owners):
        cnt_o = ends[o] - starts[o]
        if cnt_o > 16:
            max_owner_faces = max(max_owner_faces, cnt_o)
    # Each split leaves at least cnt // 8 on each side (or median), bounding tree depth
    stack_depth = 4
    rem = max_owner_faces
    while rem > 8:
        rem = rem - max(rem // 8, 1)
        stack_depth += 1
    nodes = nb.typed.List.empty_list(_OWNER_BVH_NODE_TYPE)
    order = face_order.copy()
    owner_root = np.full(n_owners, -1, dtype=np.int64)
    stack = np.empty(stack_depth, dtype=np.int64)
    centers = np.empty(max(max_owner_faces, 1), dtype=np.float64)

    for o in range(n_owners):
        s0 = starts[o]
        e0 = ends[o]
        if e0 - s0 <= 16:
            continue
        root = len(nodes)
        owner_root[o] = root
        nodes.append(_OwnerBVHNode(s0, e0, -1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        sp = 1
        stack[0] = root
        while sp > 0:
            sp -= 1
            nd = stack[sp]
            s = nodes[nd].start
            e = nodes[nd].end
            lo_x = lo_y = lo_z = np.inf
            hi_x = hi_y = hi_z = -np.inf
            for i_f_ in range(s, e):
                i_f = order[i_f_]
                lo_x = min(lo_x, face_lower[i_f, 0])
                lo_y = min(lo_y, face_lower[i_f, 1])
                lo_z = min(lo_z, face_lower[i_f, 2])
                hi_x = max(hi_x, face_upper[i_f, 0])
                hi_y = max(hi_y, face_upper[i_f, 1])
                hi_z = max(hi_z, face_upper[i_f, 2])
            cnt = e - s
            if cnt <= 8:
                nodes[nd] = _OwnerBVHNode(s, e, -1, lo_x, lo_y, lo_z, hi_x, hi_y, hi_z)
                continue
            dx = hi_x - lo_x
            dy = hi_y - lo_y
            dz = hi_z - lo_z
            axis = 0
            if dy > dx and dy >= dz:
                axis = 1
            elif dz > dx and dz > dy:
                axis = 2
            mid_val = 0.5 * ((lo_x + hi_x) if axis == 0 else ((lo_y + hi_y) if axis == 1 else (lo_z + hi_z)))
            i_l = s
            i_r = e - 1
            while i_l <= i_r:
                f = order[i_l]
                c = 0.5 * (face_lower[f, axis] + face_upper[f, axis])
                if c <= mid_val:
                    i_l += 1
                else:
                    order[i_l], order[i_r] = order[i_r], order[i_l]
                    i_r -= 1
            split = i_l
            if split - s < cnt // 8 or e - split < cnt // 8:
                # Fall back to balanced median split to guarantee O(log N) BVH depth (< 64)
                for i_f_ in range(s, e):
                    i_f = order[i_f_]
                    centers[i_f_ - s] = 0.5 * (face_lower[i_f, axis] + face_upper[i_f, axis])
                local_perm = np.argsort(centers[:cnt])
                tmp = order[s:e].copy()
                for i_f_ in range(cnt):
                    order[s + i_f_] = tmp[local_perm[i_f_]]
                split = (s + e) // 2
            c_left = len(nodes)
            c_right = c_left + 1
            nodes[nd] = _OwnerBVHNode(s, e, c_left, lo_x, lo_y, lo_z, hi_x, hi_y, hi_z)
            nodes.append(_OwnerBVHNode(s, split, -1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            nodes.append(_OwnerBVHNode(split, e, -1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            stack[sp] = c_left
            stack[sp + 1] = c_right
            sp += 2

    node_count = len(nodes)
    left = np.empty(node_count, dtype=np.int64)
    n_start = np.empty(node_count, dtype=np.int64)
    n_end = np.empty(node_count, dtype=np.int64)
    n_lo = np.empty((node_count, 3), dtype=np.float64)
    n_hi = np.empty((node_count, 3), dtype=np.float64)
    for i_n in range(node_count):
        node = nodes[i_n]
        left[i_n] = node.left
        n_start[i_n] = node.start
        n_end[i_n] = node.end
        n_lo[i_n, 0] = node.lo_x
        n_lo[i_n, 1] = node.lo_y
        n_lo[i_n, 2] = node.lo_z
        n_hi[i_n, 0] = node.hi_x
        n_hi[i_n, 1] = node.hi_y
        n_hi[i_n, 2] = node.hi_z
    return owner_root, left, n_start, n_end, n_lo, n_hi, order, stack_depth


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

    owner_root, fb_left, fb_start, fb_end, fb_lo, fb_hi, f_order, fstack_depth = _build_owner_face_bvhs(
        face_order, starts, ends, face_lower, face_upper
    )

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
                            if (
                                lo0 > face_upper[face, 0]
                                or lo1 > face_upper[face, 1]
                                or hi1 < face_lower[face, 1]
                                or lo2 > face_upper[face, 2]
                                or hi2 < face_lower[face, 2]
                            ):
                                continue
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
                                    break
                            if positive and negative:
                                continue
                            if uncertain:
                                has_unc = True
                                unc_faces.append(face)
                                continue
                            value, error = plane_value(
                                verts[faces[face, 0]], normals[face], products[face], points[query], epsilon, underflow
                            )
                            error += (abs(normals[face, 0]) + 64.0 * epsilon * products[face, 0] + underflow) * rad0
                            error += (abs(normals[face, 1]) + 64.0 * epsilon * products[face, 1] + underflow) * rad1
                            error += (abs(normals[face, 2]) + 64.0 * epsilon * products[face, 2] + underflow) * rad2
                            error = np.nextafter(2.0 * error, np.inf)
                            if not np.isfinite(value) or not np.isfinite(error) or abs(value) <= error:
                                has_unc = True
                                unc_faces.append(face)
                                continue
                            if (value < 0.0) == positive:
                                count += 1 if positive else -1
                else:
                    for fslot in range(starts[i_owner], ends[i_owner]):
                        face = f_order[fslot]
                        if (
                            lo0 > face_upper[face, 0]
                            or lo1 > face_upper[face, 1]
                            or hi1 < face_lower[face, 1]
                            or lo2 > face_upper[face, 2]
                            or hi2 < face_lower[face, 2]
                        ):
                            continue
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
                                break
                        if positive and negative:
                            continue
                        if uncertain:
                            has_unc = True
                            unc_faces.append(face)
                            continue
                        value, error = plane_value(
                            verts[faces[face, 0]], normals[face], products[face], points[query], epsilon, underflow
                        )
                        error += (abs(normals[face, 0]) + 64.0 * epsilon * products[face, 0] + underflow) * rad0
                        error += (abs(normals[face, 1]) + 64.0 * epsilon * products[face, 1] + underflow) * rad1
                        error += (abs(normals[face, 2]) + 64.0 * epsilon * products[face, 2] + underflow) * rad2
                        error = np.nextafter(2.0 * error, np.inf)
                        if not np.isfinite(value) or not np.isfinite(error) or abs(value) <= error:
                            has_unc = True
                            unc_faces.append(face)
                            continue
                        if (value < 0.0) == positive:
                            count += 1 if positive else -1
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
    precomp=None,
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

    if precomp is not None:
        (
            tris_f,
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
    else:
        labels, owner_inv_idx = np.unique(owners, return_inverse=True)
        face_order = np.argsort(owner_inv_idx, kind="stable")
        ends = np.cumsum(np.bincount(owner_inv_idx))
        starts = np.concatenate((np.zeros(1, dtype=np.int64), ends[:-1]))
        tris_f = verts[faces]
        face_lower, face_upper = tris_f.min(axis=1), tris_f.max(axis=1)
        lower = np.minimum.reduceat(face_lower[face_order], starts)
        upper = np.maximum.reduceat(face_upper[face_order], starts)
        owner_bvh = build_bvh(lower, upper)
        tri_normals, tri_products = triangle_planes(tris_f)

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
