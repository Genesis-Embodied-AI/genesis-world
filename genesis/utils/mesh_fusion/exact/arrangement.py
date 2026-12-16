"""Exact 2D planar segment arrangements, boundary cycles, and face regions."""

from fractions import Fraction
from functools import cmp_to_key
from math import gcd, ldexp
from typing import NamedTuple

import numba as nb
import numpy as np

from genesis.utils.misc import unique_rows

from ..needles import _union_find_min_rep
from .predicates import (
    compare_points_exact,
    orientation_2d_exact,
    orientation_interval_2d,
)


class SegmentArrangement(NamedTuple):
    """Exact homogeneous vertices, undirected edges per face and vertex-face incidences."""

    vertices: np.ndarray
    edges: np.ndarray
    edge_face_idx: np.ndarray
    incidences: np.ndarray


class BoundaryCycles(NamedTuple):
    """Directed boundary walks, with positive, negative or zero projected orientation.

    Halfedge 2*i follows arrangement.edges[i], and 2*i+1 traverses it in reverse. Walks include exterior boundaries
    and zero-area trees. Separate walks can bound one region, so holes still require association before triangulation.
    """

    halfedges: np.ndarray
    offsets: np.ndarray
    face_idx: np.ndarray
    orientation: np.ndarray
    halfedge_cycle_idx: np.ndarray


class BoundaryRegions(NamedTuple):
    """Containing positive-cycle indices, with -1 for unbounded space.

    cycle_region_idx associates every walk with its region. isolated_incidence_idx indexes arrangement.incidences, and
    isolated_region_idx gives the containing region of each such point.
    """

    cycle_region_idx: np.ndarray
    isolated_incidence_idx: np.ndarray
    isolated_region_idx: np.ndarray


def _compare_directions(first, second):
    if first[0] != second[0]:
        return -1 if first[0] < second[0] else 1
    cross = first[1] * second[2] - first[2] * second[1]
    assert cross != 0, "Arrangement edges overlap along the same outgoing ray."
    return -1 if cross > 0 else 1


@nb.njit(cache=True)
def _walk_boundaries(edge_face_idx, order, starts, ends):
    previous = np.empty(len(order), dtype=np.int64)
    for group in range(len(starts)):
        start, end = starts[group], ends[group]
        for i_he in range(start, end):
            previous[order[i_he]] = order[i_he - 1] if i_he > start else order[end - 1]
    labels = np.full(len(order), -1, dtype=np.int64)
    walks = np.empty(len(order), dtype=np.int64)
    offsets = [0]
    faces = []
    position = 0
    for first in range(len(order)):
        if labels[first] >= 0:
            continue
        cycle = len(faces)
        faces.append(edge_face_idx[first // 2])
        current = first
        while True:
            assert labels[current] < 0
            labels[current] = cycle
            walks[position] = current
            position += 1
            current = previous[current ^ 1]
            if current == first:
                break
        offsets.append(position)
    return walks, np.array(offsets), np.array(faces), labels


@nb.njit(cache=True)
def _boundary_orientations(lower, upper, edges, walks, offsets, faces, labels, axes):
    signs = np.zeros(len(faces), dtype=np.int8)
    uncertain = np.zeros(len(faces), dtype=np.bool_)
    for cycle in range(len(faces)):
        origin = -1
        low, high = 0.0, 0.0
        x, y = (axes[faces[cycle]] + 1) % 3, (axes[faces[cycle]] + 2) % 3
        for index in range(offsets[cycle], offsets[cycle + 1]):
            halfedge = walks[index]
            # A bridge is traversed in both directions by the same walk, and its area cancels exactly.
            if labels[halfedge ^ 1] == cycle:
                continue
            a, b = edges[halfedge // 2, halfedge % 2], edges[halfedge // 2, 1 - halfedge % 2]
            if origin < 0:
                origin = a
            if a == origin or b == origin:
                continue
            first, second = orientation_interval_2d(lower, upper, origin, a, b, x, y)
            low = np.nextafter(low + first, -np.inf)
            high = np.nextafter(high + second, np.inf)
        if origin < 0:
            continue
        if low > 0:
            signs[cycle] = 1
        elif high < 0:
            signs[cycle] = -1
        else:
            uncertain[cycle] = True
    return signs, uncertain


@nb.njit(cache=True)
def _filtered_direction_order(lower, upper, origins, faces, axes, order, starts, ends):
    """Sort outgoing rays with certified comparisons and flag groups needing exact ordering."""
    unresolved = np.zeros(len(starts), dtype=np.bool_)
    for group in range(len(starts)):
        start, end = starts[group], ends[group]
        if end - start <= 2:
            continue
        origin = origins[order[start]]
        face = faces[order[start]]
        x, y = (axes[face] + 1) % 3, (axes[face] + 2) % 3
        halves = np.empty(end - start, dtype=np.int8)
        for i_he in range(start, end):
            target = origins[order[i_he] ^ 1]
            if lower[target, y] > upper[origin, y]:
                halves[i_he - start] = 0
            elif upper[target, y] < lower[origin, y]:
                halves[i_he - start] = 1
            else:
                unresolved[group] = True
                break
        if unresolved[group]:
            continue
        for i_he in range(start + 1, end):
            current, half = order[i_he], halves[i_he - start]
            j_he = i_he
            while j_he > start:
                previous, previous_half = order[j_he - 1], halves[j_he - 1 - start]
                if previous_half != half:
                    before = previous_half < half
                else:
                    low, high = orientation_interval_2d(
                        lower, upper, origin, origins[previous ^ 1], origins[current ^ 1], x, y
                    )
                    if low > 0:
                        before = True
                    elif high < 0:
                        before = False
                    else:
                        unresolved[group] = True
                        break
                if before:
                    break
                order[j_he], halves[j_he - start] = previous, previous_half
                j_he -= 1
            order[j_he], halves[j_he - start] = current, half
            if unresolved[group]:
                break
    return unresolved


def _isolated_incidences(edges, edge_face_idx, incidences):
    if len(incidences) == 0:
        return np.empty(0, dtype=np.int64)
    if len(edges) == 0:
        return np.arange(len(incidences), dtype=np.int64)
    stride = int(max(incidences[:, 1].max(), edge_face_idx.max())) + 1
    inc_keys = incidences[:, 0] * stride + incidences[:, 1]
    query_keys = np.concatenate((edges[:, 0] * stride + edge_face_idx, edges[:, 1] * stride + edge_face_idx))
    pos = np.searchsorted(inc_keys, query_keys)
    assert (pos < len(inc_keys)).all() and (inc_keys[pos] == query_keys).all()
    present = np.zeros(len(inc_keys), dtype=bool)
    present[pos] = True
    return np.flatnonzero(~present)


@nb.njit(cache=True)
def _resolve_region_links(links):
    for cycle in range(len(links)):
        target = cycle
        steps = 0
        while links[target] >= 0 and links[target] != target:
            target = links[target]
            steps += 1
            assert steps < len(links), "Boundary region links must be acyclic."
        region = links[target]
        current = cycle
        while links[current] >= 0 and links[current] != current:
            following = links[current]
            links[current] = region
            current = following
    return links


@nb.njit(cache=True)
def _segment_candidates_sweepline(lower, upper, edges, offsets, axes, par_e0, par_e1):
    """Per-face x-sorted sweep-line returning 4 interval signs and direct known parent-edge T-junction cuts."""
    candidates = []
    direct_segs = []
    direct_vids = []
    has_par = len(par_e0) > 0
    for face in range(len(offsets) - 1):
        start = offsets[face]
        end = offsets[face + 1]
        n = end - start
        if n < 2:
            continue
        x, y = (axes[face] + 1) % 3, (axes[face] + 2) % 3
        min_x = np.empty(n, dtype=np.float64)
        max_x = np.empty(n, dtype=np.float64)
        min_y = np.empty(n, dtype=np.float64)
        max_y = np.empty(n, dtype=np.float64)
        for i_e_ in range(n):
            i_e = start + i_e_
            a, b = edges[i_e, 0], edges[i_e, 1]
            min_x[i_e_] = min(lower[a, x], lower[b, x])
            max_x[i_e_] = max(upper[a, x], upper[b, x])
            min_y[i_e_] = min(lower[a, y], lower[b, y])
            max_y[i_e_] = max(upper[a, y], upper[b, y])
        # Stable sort of segment indices by min_x (insertion sort for small faces, bottom-up mergesort otherwise).
        perm = np.arange(n, dtype=np.int64)
        if n <= 32:
            for ii in range(1, n):
                cur = perm[ii]
                val = min_x[cur]
                jj = ii
                while jj > 0 and min_x[perm[jj - 1]] > val:
                    perm[jj] = perm[jj - 1]
                    jj -= 1
                perm[jj] = cur
        else:
            tmp_perm = np.empty(n, dtype=np.int64)
            width = 1
            while width < n:
                i_lo = 0
                while i_lo < n:
                    i_mid = min(i_lo + width, n)
                    i_hi = min(i_lo + 2 * width, n)
                    p1, p2, po = i_lo, i_mid, i_lo
                    while p1 < i_mid and p2 < i_hi:
                        if min_x[perm[p1]] <= min_x[perm[p2]]:
                            tmp_perm[po] = perm[p1]
                            p1 += 1
                        else:
                            tmp_perm[po] = perm[p2]
                            p2 += 1
                        po += 1
                    while p1 < i_mid:
                        tmp_perm[po] = perm[p1]
                        p1 += 1
                        po += 1
                    while p2 < i_hi:
                        tmp_perm[po] = perm[p2]
                        p2 += 1
                        po += 1
                    i_lo += 2 * width
                perm, tmp_perm = tmp_perm, perm
                width *= 2
        for ii in range(n):
            ki = perm[ii]
            first = start + ki
            a, b = edges[first, 0], edges[first, 1]
            mxi = max_x[ki]
            mnyi = min_y[ki]
            mxyi = max_y[ki]
            for jj in range(ii + 1, n):
                kj = perm[jj]
                if min_x[kj] > mxi:
                    break
                if max_y[kj] < mnyi or min_y[kj] > mxyi:
                    continue
                second = start + kj
                c, d = edges[second, 0], edges[second, 1]
                ac_sign = 0
                ad_sign = 0
                ca_sign = 0
                cb_sign = 0
                if a == c or b == c:
                    low, high = orientation_interval_2d(lower, upper, a, b, d, x, y)
                    if low > 0 or high < 0:
                        continue
                elif a == d or b == d:
                    low, high = orientation_interval_2d(lower, upper, a, b, c, x, y)
                    if low > 0 or high < 0:
                        continue
                else:
                    # Fast exact T-junction check using known parent edges (edges are sorted: a < b, c < d)
                    if has_par:
                        if par_e0[c] == a and par_e1[c] == b:
                            ad0, ad1 = orientation_interval_2d(lower, upper, a, b, d, x, y)
                            if ad0 > 0 or ad1 < 0:
                                direct_segs.append(first)
                                direct_vids.append(c)
                                continue
                        elif par_e0[d] == a and par_e1[d] == b:
                            ac0, ac1 = orientation_interval_2d(lower, upper, a, b, c, x, y)
                            if ac0 > 0 or ac1 < 0:
                                direct_segs.append(first)
                                direct_vids.append(d)
                                continue
                        elif par_e0[a] == c and par_e1[a] == d:
                            cb0, cb1 = orientation_interval_2d(lower, upper, c, d, b, x, y)
                            if cb0 > 0 or cb1 < 0:
                                direct_segs.append(second)
                                direct_vids.append(a)
                                continue
                        elif par_e0[b] == c and par_e1[b] == d:
                            ca0, ca1 = orientation_interval_2d(lower, upper, c, d, a, x, y)
                            if ca0 > 0 or ca1 < 0:
                                direct_segs.append(second)
                                direct_vids.append(b)
                                continue
                    ac0, ac1 = orientation_interval_2d(lower, upper, a, b, c, x, y)
                    ad0, ad1 = orientation_interval_2d(lower, upper, a, b, d, x, y)
                    if (ac0 > 0 and ad0 > 0) or (ac1 < 0 and ad1 < 0):
                        continue
                    ca0, ca1 = orientation_interval_2d(lower, upper, c, d, a, x, y)
                    cb0, cb1 = orientation_interval_2d(lower, upper, c, d, b, x, y)
                    if (ca0 > 0 and cb0 > 0) or (ca1 < 0 and cb1 < 0):
                        continue
                    ac_sign = 1 if ac0 > 0 else (-1 if ac1 < 0 else 0)
                    ad_sign = 1 if ad0 > 0 else (-1 if ad1 < 0 else 0)
                    ca_sign = 1 if ca0 > 0 else (-1 if ca1 < 0 else 0)
                    cb_sign = 1 if cb0 > 0 else (-1 if cb1 < 0 else 0)
                if first < second:
                    candidates.append((first, second, ac_sign, ad_sign, ca_sign, cb_sign))
                else:
                    candidates.append((second, first, ca_sign, cb_sign, ac_sign, ad_sign))
    result = np.empty((len(candidates), 6), dtype=np.int64)
    for i_c in range(len(candidates)):
        result[i_c] = candidates[i_c]
    d_segs = np.empty(len(direct_segs), dtype=np.int64)
    d_vids = np.empty(len(direct_vids), dtype=np.int64)
    for i_d in range(len(direct_segs)):
        d_segs[i_d] = direct_segs[i_d]
        d_vids[i_d] = direct_vids[i_d]
    return result[:, :2], result[:, 2:], d_segs, d_vids


@nb.njit(cache=True)
def _sort_segment_vertices(vertex_idx, cut_offsets, rounded):
    """Sort vertex indices along each segment lexicographically by rounded coordinates."""
    n_segs = len(cut_offsets) - 1
    for i_s in range(n_segs):
        seg_start = cut_offsets[i_s]
        seg_end = cut_offsets[i_s + 1]
        if seg_end - seg_start <= 1:
            continue
        for i_v_ in range(seg_start + 1, seg_end):
            i_v = vertex_idx[i_v_]
            vx, vy, vz = rounded[i_v, 0], rounded[i_v, 1], rounded[i_v, 2]
            j_v_ = i_v_ - 1
            while j_v_ >= seg_start:
                i_u = vertex_idx[j_v_]
                ux, uy, uz = rounded[i_u, 0], rounded[i_u, 1], rounded[i_u, 2]
                if ux > vx or (ux == vx and (uy > vy or (uy == vy and uz > vz))):
                    vertex_idx[j_v_ + 1] = i_u
                    j_v_ -= 1
                else:
                    break
            vertex_idx[j_v_ + 1] = i_v


def arrange_segments(vertices, edges, edge_face_idx, axes, *, n_pre_unique, pre_rounded, scale, hom_parent_edges):
    """Exact segment arrangement using exact IEEE-754 float64 bucketing and 4-sign interval filtering."""
    v_list = vertices if isinstance(vertices, list) else vertices.tolist()
    scale_int = int(scale)
    assert scale_int >= 1 and (scale_int & (scale_int - 1)) == 0, "Exact coordinate scale must be a power of two."
    inv_sc = ldexp(1.0, -(scale_int.bit_length() - 1))

    points = [tuple(row) for row in v_list[:n_pre_unique]]
    remap = np.empty(len(vertices), dtype=np.int64)
    remap[:n_pre_unique] = np.arange(n_pre_unique, dtype=np.int64)
    identities = {points[i_v]: i_v for i_v in range(n_pre_unique)}

    rest_rounded_list = []
    for i_v in range(n_pre_unique, len(v_list)):
        vx, vy, vz, vw = v_list[i_v]
        if vw < 0:
            vx, vy, vz, vw = -vx, -vy, -vz, -vw
        if vw != 1:
            factor = gcd(vx, vy, vz, vw)
            vx, vy, vz, vw = vx // factor, vy // factor, vz // factor, vw // factor
        key = (vx, vy, vz, vw)
        vid = identities.get(key)
        if vid is None:
            vid = len(points)
            identities[key] = vid
            points.append(key)
            rest_rounded_list.append((vx / vw, vy / vw, vz / vw))
        remap[i_v] = vid
    par_e0 = np.full(len(points), -1, dtype=np.int64)
    par_e1 = np.full(len(points), -1, dtype=np.int64)
    hp0, hp1 = hom_parent_edges
    valid_hp = np.flatnonzero(hp0 >= 0)
    if len(valid_hp):
        dst = remap[valid_hp]
        # Only interior crossing vertices (>= n_pre_unique) are guaranteed strictly between their parent endpoints
        keep_hp = dst >= n_pre_unique
        par_e0[dst[keep_hp]] = hp0[valid_hp[keep_hp]]
        par_e1[dst[keep_hp]] = hp1[valid_hp[keep_hp]]
    edges = remap[edges]
    rows = unique_rows(
        np.column_stack((edge_face_idx, np.minimum(edges[:, 0], edges[:, 1]), np.maximum(edges[:, 0], edges[:, 1])))
    )[0]
    edge_face_idx, edges = rows[:, 0], rows[:, 1:]
    if rest_rounded_list:
        rest_rounded = np.array(rest_rounded_list, dtype=np.float64) * inv_sc
        rounded = np.vstack((pre_rounded, rest_rounded))
    else:
        rounded = pre_rounded.copy()
    lower, upper = np.nextafter(rounded, -np.inf), np.nextafter(rounded, np.inf)
    counts = np.bincount(edge_face_idx, minlength=len(axes))
    offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(counts)))
    candidates, signs4, direct_segs, direct_vids = _segment_candidates_sweepline(
        lower, upper, edges, offsets, axes, par_e0, par_e1
    )
    n_initial_pts = len(points)
    new_rounded_list = []
    cut_segs = []
    cut_vids = []
    if len(candidates):
        cand_a = candidates[:, 0]
        cand_b = candidates[:, 1]
        pair_axes = axes[edge_face_idx[cand_a]]
        lo_axes = (lower[:, 0].tolist(), lower[:, 1].tolist(), lower[:, 2].tolist())
        hi_axes = (upper[:, 0].tolist(), upper[:, 1].tolist(), upper[:, 2].tolist())

        for first, second, a_id, b_id, c_id, d_id, x, y, ac_s, ad_s, ca_s, cb_s in zip(
            cand_a.tolist(),
            cand_b.tolist(),
            edges[cand_a, 0].tolist(),
            edges[cand_a, 1].tolist(),
            edges[cand_b, 0].tolist(),
            edges[cand_b, 1].tolist(),
            ((pair_axes + 1) % 3).tolist(),
            ((pair_axes + 2) % 3).tolist(),
            signs4[:, 0].tolist(),
            signs4[:, 1].tolist(),
            signs4[:, 2].tolist(),
            signs4[:, 3].tolist(),
        ):
            a, b, c, d = points[a_id], points[b_id], points[c_id], points[d_id]
            if a_id == c_id or b_id == c_id:
                if orientation_2d_exact(a, b, d, x, y) != 0:
                    continue
                if compare_points_exact(d, a) * compare_points_exact(d, b) <= 0:
                    cut_segs.append(first)
                    cut_vids.append(d_id)
                if compare_points_exact(a, c) * compare_points_exact(a, d) <= 0:
                    cut_segs.append(second)
                    cut_vids.append(a_id)
                if compare_points_exact(b, c) * compare_points_exact(b, d) <= 0:
                    cut_segs.append(second)
                    cut_vids.append(b_id)
                continue
            elif a_id == d_id or b_id == d_id:
                if orientation_2d_exact(a, b, c, x, y) != 0:
                    continue
                if compare_points_exact(c, a) * compare_points_exact(c, b) <= 0:
                    cut_segs.append(first)
                    cut_vids.append(c_id)
                if compare_points_exact(a, c) * compare_points_exact(a, d) <= 0:
                    cut_segs.append(second)
                    cut_vids.append(a_id)
                if compare_points_exact(b, c) * compare_points_exact(b, d) <= 0:
                    cut_segs.append(second)
                    cut_vids.append(b_id)
                continue

            aw = a[3]
            ax, ay = a[x], a[y]
            bx = by = 0
            has_b = False
            if ac_s == 0 or ad_s == 0:
                bx = b[x] * aw - ax * b[3]
                by = b[y] * aw - ay * b[3]
                has_b = True
                ac = (bx * (c[y] * aw - ay * c[3]) - by * (c[x] * aw - ax * c[3])) if ac_s == 0 else ac_s
                ad = (bx * (d[y] * aw - ay * d[3]) - by * (d[x] * aw - ax * d[3])) if ad_s == 0 else ad_s
            else:
                ac, ad = ac_s, ad_s
            if (ac > 0 and ad > 0) or (ac < 0 and ad < 0):
                continue
            if ca_s == 0 or cb_s == 0:
                cw = c[3]
                cx, cy = c[x], c[y]
                dx = d[x] * cw - cx * d[3]
                dy = d[y] * cw - cy * d[3]
                ca = (dx * (ay * cw - cy * aw) - dy * (ax * cw - cx * aw)) if ca_s == 0 else ca_s
                cb = (dx * (b[y] * cw - cy * b[3]) - dy * (b[x] * cw - cx * b[3])) if cb_s == 0 else cb_s
            else:
                ca, cb = ca_s, cb_s
            if (ca > 0 and cb > 0) or (ca < 0 and cb < 0):
                continue
            if ac * ad < 0 and ca * cb < 0:
                if not has_b:
                    bx = b[x] * aw - ax * b[3]
                    by = b[y] * aw - ay * b[3]
                if ac_s != 0:
                    ac = bx * (c[y] * aw - ay * c[3]) - by * (c[x] * aw - ax * c[3])
                if ad_s != 0:
                    ad = bx * (d[y] * aw - ay * d[3]) - by * (d[x] * aw - ax * d[3])
                if aw != 1:
                    ac //= aw
                    ad //= aw
                k0 = d[0] * ac - c[0] * ad
                k1 = d[1] * ac - c[1] * ad
                k2 = d[2] * ac - c[2] * ad
                k3 = d[3] * ac - c[3] * ad
                if k3 < 0:
                    k0, k1, k2, k3 = -k0, -k1, -k2, -k3
                factor = gcd(k0, k1, k2, k3)
                key = (k0 // factor, k1 // factor, k2 // factor, k3 // factor)
                vertex = identities.get(key)
                if vertex is None:
                    vertex = len(points)
                    identities[key] = vertex
                    points.append(key)
                    new_rounded_list.append((key[0] / key[3], key[1] / key[3], key[2] / key[3]))
                cut_segs.append(first)
                cut_vids.append(vertex)
                cut_segs.append(second)
                cut_vids.append(vertex)
            else:
                lx, hx = lo_axes[x], hi_axes[x]
                ly, hy = lo_axes[y], hi_axes[y]
                if (
                    ac == 0
                    and not (
                        hx[c_id] < min(lx[a_id], lx[b_id])
                        or lx[c_id] > max(hx[a_id], hx[b_id])
                        or hy[c_id] < min(ly[a_id], ly[b_id])
                        or ly[c_id] > max(hy[a_id], hy[b_id])
                    )
                    and compare_points_exact(c, a) * compare_points_exact(c, b) <= 0
                ):
                    cut_segs.append(first)
                    cut_vids.append(c_id)
                if (
                    ad == 0
                    and not (
                        hx[d_id] < min(lx[a_id], lx[b_id])
                        or lx[d_id] > max(hx[a_id], hx[b_id])
                        or hy[d_id] < min(ly[a_id], ly[b_id])
                        or ly[d_id] > max(hy[a_id], hy[b_id])
                    )
                    and compare_points_exact(d, a) * compare_points_exact(d, b) <= 0
                ):
                    cut_segs.append(first)
                    cut_vids.append(d_id)
                if (
                    ca == 0
                    and not (
                        hx[a_id] < min(lx[c_id], lx[d_id])
                        or lx[a_id] > max(hx[c_id], hx[d_id])
                        or hy[a_id] < min(ly[c_id], ly[d_id])
                        or ly[a_id] > max(hy[c_id], hy[d_id])
                    )
                    and compare_points_exact(a, c) * compare_points_exact(a, d) <= 0
                ):
                    cut_segs.append(second)
                    cut_vids.append(a_id)
                if (
                    cb == 0
                    and not (
                        hx[b_id] < min(lx[c_id], lx[d_id])
                        or lx[b_id] > max(hx[c_id], hx[d_id])
                        or hy[b_id] < min(ly[c_id], ly[d_id])
                        or ly[b_id] > max(hy[c_id], hy[d_id])
                    )
                    and compare_points_exact(b, c) * compare_points_exact(b, d) <= 0
                ):
                    cut_segs.append(second)
                    cut_vids.append(b_id)

    n_edges = len(edges)
    base_segs = np.repeat(np.arange(n_edges, dtype=np.int64), 2)
    base_vids = edges.reshape((-1,))
    seg_parts = [base_segs]
    vid_parts = [base_vids]
    if len(direct_segs):
        seg_parts.append(direct_segs)
        vid_parts.append(direct_vids)
    if cut_segs:
        seg_parts.append(np.array(cut_segs, dtype=np.int64))
        vid_parts.append(np.array(cut_vids, dtype=np.int64))
    if len(seg_parts) > 1:
        all_sv = unique_rows(np.column_stack((np.concatenate(seg_parts), np.concatenate(vid_parts))))[0]
    else:
        all_sv = unique_rows(np.column_stack((base_segs, base_vids)))[0]
    segment_idx = all_sv[:, 0]
    vertex_idx = all_sv[:, 1]
    counts = np.bincount(segment_idx, minlength=n_edges)
    if len(points) > n_initial_pts:
        new_rounded = np.array(new_rounded_list, dtype=np.float64) * inv_sc
        rounded = np.vstack((rounded, new_rounded))
    cut_offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(counts)))
    _sort_segment_vertices(vertex_idx, cut_offsets, rounded)
    is_same_segment = segment_idx[:-1] == segment_idx[1:]
    ambiguous = np.flatnonzero(is_same_segment & (rounded[vertex_idx[:-1], 0] == rounded[vertex_idx[1:], 0]))
    unordered_segments = set()
    for i_amb in ambiguous:
        if compare_points_exact(points[vertex_idx[i_amb]], points[vertex_idx[i_amb + 1]]) > 0:
            unordered_segments.add(int(segment_idx[i_amb]))
    point_key = cmp_to_key(lambda i, j: compare_points_exact(points[i], points[j]))
    for i_seg in unordered_segments:
        seg_start, seg_end = cut_offsets[i_seg : i_seg + 2]
        vertex_idx[seg_start:seg_end] = sorted(vertex_idx[seg_start:seg_end], key=point_key)
    rows = unique_rows(
        np.column_stack(
            (
                edge_face_idx[segment_idx[:-1][is_same_segment]],
                vertex_idx[:-1][is_same_segment],
                vertex_idx[1:][is_same_segment],
            )
        )
    )[0]
    incidence_rows = unique_rows(np.column_stack((vertex_idx, edge_face_idx[segment_idx])))[0]
    return SegmentArrangement(
        np.array(points, dtype=object).reshape((-1, 4)), rows[:, 1:], rows[:, 0], incidence_rows
    ), rounded


def arrange_intersections(
    verts, faces, graph, face_indices, exact, scale, normal, axes, *, exact_list=None, normals_list=None
):
    """Build exact 2D planar segment arrangements on the selected faces from triangle intersection features."""
    if not len(face_indices):
        return (
            SegmentArrangement(
                np.empty((0, 4), dtype=object),
                np.empty((0, 2), dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty((0, 2), dtype=np.int64),
            ),
            np.empty((0, 3), dtype=np.float64),
        )
    selected = np.zeros(len(faces), dtype=bool)
    selected[face_indices] = True
    segment_faces = np.concatenate(
        (graph.face_pair_idx[:, 0], graph.face_pair_idx[:, 1], graph.point_contacts[:, 1], graph.point_contacts[:, 2])
    )
    point_edges = np.repeat(graph.point_contacts[:, :1], 2, axis=1)
    segments = np.concatenate((graph.segments, graph.segments, point_edges, point_edges))
    is_keep = selected[segment_faces]
    graph_idx, inverse = np.unique(segments[is_keep], return_inverse=True)
    source_idx = np.unique(faces[face_indices])
    source_remap = np.full(len(verts), -1, dtype=np.int64)
    source_remap[source_idx] = np.arange(len(source_idx))
    segment_faces = segment_faces[is_keep]
    source_edges = graph.edge_vertex_idx[graph_idx]
    source_face_idx = graph.opposing_face_idx[graph_idx]
    other_edges = graph.opposing_edge_idx[graph_idx]
    # Reuse original vertices already in source_idx to avoid duplicating them into homogeneous coordinates
    is_original = source_face_idx == -1
    orig_src_vid = np.full(len(graph_idx), -1, dtype=np.int64)
    if is_original.any():
        orig_src_vid[is_original] = source_remap[source_edges[is_original, 0]]
    is_need_hom = orig_src_vid < 0
    n_need = int(is_need_hom.sum())
    graph_to_hom = orig_src_vid.copy()
    graph_to_hom[is_need_hom] = len(source_idx) + np.arange(n_need, dtype=np.int64)
    segments = graph_to_hom[inverse.reshape((-1, 2))]

    if exact_list is None:
        exact_list = exact.tolist()
    if normals_list is None:
        normals_list = normal.tolist()
    n_src = len(source_idx)
    hom_list = [(exact_list[vid][0], exact_list[vid][1], exact_list[vid][2], 1) for vid in source_idx.tolist()]
    hom_p0 = np.full(n_src + n_need, -1, dtype=np.int64)
    hom_p1 = np.full(n_src + n_need, -1, dtype=np.int64)
    if n_need:
        src_faces_need = source_face_idx[is_need_hom]
        src_edges_need = source_edges[is_need_hom]
        oth_edges_need = other_edges[is_need_hom]
        faces_anchor = faces[:, 0].tolist()
        for src_face, (s1, s2), (o1, o2) in zip(
            src_faces_need.tolist(), src_edges_need.tolist(), oth_edges_need.tolist()
        ):
            if src_face >= 0:
                u_x, u_y, u_z = exact_list[s1]
                v_x, v_y, v_z = exact_list[s2]
                a_x, a_y, a_z = exact_list[faces_anchor[src_face]]
                n_x, n_y, n_z = normals_list[src_face]
                du = (u_x - a_x) * n_x + (u_y - a_y) * n_y + (u_z - a_z) * n_z
                dv = (v_x - a_x) * n_x + (v_y - a_y) * n_y + (v_z - a_z) * n_z
                hom_list.append((u_x * dv - v_x * du, u_y * dv - v_y * du, u_z * dv - v_z * du, dv - du))
            elif src_face == -2:
                u_x, u_y, u_z = exact_list[s1]
                v_x, v_y, v_z = exact_list[s2]
                p_x, p_y, p_z = exact_list[o1]
                q_x, q_y, q_z = exact_list[o2]
                du_x, du_y, du_z = v_x - u_x, v_y - u_y, v_z - u_z
                dp_x, dp_y, dp_z = q_x - p_x, q_y - p_y, q_z - p_z
                w_x, w_y, w_z = p_x - u_x, p_y - u_y, p_z - u_z
                cx = abs(du_y * dp_z - du_z * dp_y)
                cy = abs(du_z * dp_x - du_x * dp_z)
                cz = abs(du_x * dp_y - du_y * dp_x)
                if cx >= cy and cx >= cz:
                    denom = du_y * dp_z - du_z * dp_y
                    num = w_y * dp_z - w_z * dp_y
                elif cy >= cz:
                    denom = du_z * dp_x - du_x * dp_z
                    num = w_z * dp_x - w_x * dp_z
                else:
                    denom = du_x * dp_y - du_y * dp_x
                    num = w_x * dp_y - w_y * dp_x
                hom_list.append((u_x * denom + du_x * num, u_y * denom + du_y * num, u_z * denom + du_z * num, denom))
            else:
                u_x, u_y, u_z = exact_list[s1]
                hom_list.append((u_x, u_y, u_z, 1))
        is_crossing = src_faces_need >= 0
        if is_crossing.any():
            u_rem = source_remap[src_edges_need[is_crossing, 0]]
            v_rem = source_remap[src_edges_need[is_crossing, 1]]
            is_both_in = (u_rem >= 0) & (v_rem >= 0)
            cr_idx = n_src + np.flatnonzero(is_crossing)[is_both_in]
            hom_p0[cr_idx] = np.minimum(u_rem[is_both_in], v_rem[is_both_in])
            hom_p1[cr_idx] = np.maximum(u_rem[is_both_in], v_rem[is_both_in])
    boundary_edges = source_remap[faces[face_indices][:, [[0, 1], [1, 2], [2, 0]]]].reshape((-1, 2))
    boundary_faces = np.repeat(face_indices, 3)
    return arrange_segments(
        hom_list,
        np.concatenate((boundary_edges, segments)),
        np.concatenate((boundary_faces, segment_faces)),
        axes,
        n_pre_unique=n_src,
        pre_rounded=verts[source_idx],
        scale=scale,
        hom_parent_edges=(hom_p0, hom_p1),
    )


def boundary_cycles(arrangement, arr_rounded, axes):
    """Exact boundary_cycles reusing precomputed float64 vertex coordinates."""
    edges, edge_face_idx, vertices = arrangement.edges, arrangement.edge_face_idx, arrangement.vertices
    if not len(edges):
        return BoundaryCycles(
            np.empty(0, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.int64),
        )
    origins = edges.reshape((-1,))
    faces = np.repeat(edge_face_idx, 2)
    if len(origins) and int(origins.max()) < (1 << 31):
        order = np.argsort((faces << 31) | origins)
    else:
        order = np.lexsort((origins, faces))
    changes = (origins[order[1:]] != origins[order[:-1]]) | (faces[order[1:]] != faces[order[:-1]])
    starts = np.concatenate((np.zeros(1, dtype=np.int64), np.flatnonzero(changes) + 1))
    ends = np.concatenate((starts[1:], np.array([len(order)])))
    lower, upper = np.nextafter(arr_rounded, -np.inf), np.nextafter(arr_rounded, np.inf)
    unresolved = _filtered_direction_order(lower, upper, origins, faces, axes, order, starts, ends)
    direction_key = cmp_to_key(_compare_directions)
    for group in np.flatnonzero(unresolved):
        start, end = starts[group], ends[group]
        if end - start <= 2:
            continue
        face = faces[order[start]]
        x, y = (axes[face] + 1) % 3, (axes[face] + 2) % 3
        origin = vertices[origins[order[start]]]
        directions = []
        for halfedge in order[start:end]:
            target = vertices[origins[halfedge ^ 1]]
            dx = target[x] * origin[3] - origin[x] * target[3]
            dy = target[y] * origin[3] - origin[y] * target[3]
            is_upper = dy > 0 or (dy == 0 and dx > 0)
            directions.append((0 if is_upper else 1, dx, dy, halfedge))
        directions.sort(key=direction_key)
        order[start:end] = [direction[3] for direction in directions]
    walks, offsets, faces, labels = _walk_boundaries(edge_face_idx, order, starts, ends)
    signs, uncertain = _boundary_orientations(lower, upper, edges, walks, offsets, faces, labels, axes)
    for cycle in np.flatnonzero(uncertain):
        area = Fraction(0)
        origin = None
        x, y = (axes[faces[cycle]] + 1) % 3, (axes[faces[cycle]] + 2) % 3
        for halfedge in walks[offsets[cycle] : offsets[cycle + 1]]:
            if labels[halfedge ^ 1] == cycle:
                continue
            a, b = vertices[origins[halfedge]], vertices[origins[halfedge ^ 1]]
            if origin is None:
                origin = a
            numerator = orientation_2d_exact(origin, a, b, x, y)
            area += Fraction(numerator, origin[3] * origin[3] * a[3] * b[3])
        signs[cycle] = 1 if area > 0 else -1 if area < 0 else 0
    return BoundaryCycles(walks, offsets, faces, signs, labels)


def boundary_regions(arrangement, arr_rounded, cycles, axes):
    """Exact boundary_regions with float64 interval pre-rejection of non-crossing edges."""
    components = _union_find_min_rep(
        len(cycles.face_idx), cycles.halfedge_cycle_idx[0::2], cycles.halfedge_cycle_idx[1::2]
    )
    unique = unique_rows(np.column_stack((cycles.face_idx, components)))[0]
    component_counts = np.bincount(unique[:, 0], minlength=len(axes))
    counts = np.bincount(arrangement.edge_face_idx, minlength=len(axes))
    offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(counts)))
    isolated = _isolated_incidences(arrangement.edges, arrangement.edge_face_idx, arrangement.incidences)
    lower, upper = np.nextafter(arr_rounded, -np.inf), np.nextafter(arr_rounded, np.inf)
    queries = []
    links = np.where(cycles.orientation > 0, np.arange(len(cycles.face_idx)), -1)
    for cycle in np.flatnonzero((cycles.orientation <= 0) & (component_counts[cycles.face_idx] > 1)):
        face = cycles.face_idx[cycle]
        x, y = (axes[face] + 1) % 3, (axes[face] + 2) % 3
        walk = cycles.halfedges[cycles.offsets[cycle] : cycles.offsets[cycle + 1]]
        leftmost = arrangement.edges[walk[0] // 2, walk[0] % 2]
        for halfedge in walk[1:]:
            vertex = arrangement.edges[halfedge // 2, halfedge % 2]
            if lower[vertex, x] > upper[leftmost, x]:
                continue
            if upper[vertex, x] < lower[leftmost, x]:
                leftmost = vertex
                continue
            point, previous = arrangement.vertices[vertex], arrangement.vertices[leftmost]
            dx = point[x] * previous[3] - previous[x] * point[3]
            dy = point[y] * previous[3] - previous[y] * point[3]
            if dx < 0 or (dx == 0 and dy < 0):
                leftmost = vertex
        queries.append((leftmost, face, components[cycle], cycle))
    point_links = np.full(len(isolated), -1, dtype=np.int64)
    for slot, incidence in enumerate(isolated):
        vertex, face = arrangement.incidences[incidence]
        queries.append((vertex, face, -1, -slot - 1))
    edges_arr = arrangement.edges
    arr_verts = arrangement.vertices
    he_cycles = cycles.halfedge_cycle_idx
    if queries:
        axes_l = axes.tolist()
        he_cycles_l = he_cycles.tolist()
        edges_l = edges_arr.tolist()
        comp_l = components.tolist()
        lo_l = lower.tolist()
        hi_l = upper.tolist()
        for vertex, face, excl, output in queries:
            point = arr_verts[vertex]
            ax = axes_l[face]
            x, y = (ax + 1) % 3, (ax + 2) % 3
            py_lo, py_hi, px_hi = lo_l[vertex][y], hi_l[vertex][y], hi_l[vertex][x]
            best_num, best_den, best_dx, best_dy = 0, 1, 0, 1
            target = -1
            for edge in range(int(offsets[face]), int(offsets[face + 1])):
                if comp_l[he_cycles_l[2 * edge]] == excl:
                    continue
                i_v1, i_v2 = edges_l[edge]
                if (hi_l[i_v1][y] < py_lo and hi_l[i_v2][y] < py_lo) or (
                    lo_l[i_v1][y] > py_hi and lo_l[i_v2][y] > py_hi
                ):
                    continue
                if lo_l[i_v1][x] > px_hi and lo_l[i_v2][x] > px_hi:
                    continue
                a, b = arr_verts[i_v1], arr_verts[i_v2]
                dy = b[y] * a[3] - a[y] * b[3]
                if dy == 0:
                    continue
                down = 2 * edge + 1
                if dy < 0:
                    a, b = b, a
                    dy = -dy
                    down = 2 * edge
                if point[y] * a[3] < a[y] * point[3] or point[y] * b[3] >= b[y] * point[3]:
                    continue
                numerator = a[x] * (b[y] * point[3] - point[y] * b[3]) + b[x] * (point[y] * a[3] - a[y] * point[3])
                if numerator >= point[x] * dy:
                    continue
                denominator = point[3] * dy
                dx = b[x] * a[3] - a[x] * b[3]
                difference = numerator * best_den - best_num * denominator
                if target < 0 or difference > 0 or (difference == 0 and dx * best_dy > best_dx * dy):
                    best_num, best_den, best_dx, best_dy = numerator, denominator, dx, dy
                    target = he_cycles_l[down]
            if output >= 0:
                links[output] = target
            else:
                point_links[-output - 1] = target
    links = _resolve_region_links(links)
    is_found = point_links >= 0
    point_links[is_found] = links[point_links[is_found]]
    return BoundaryRegions(links, isolated, point_links)
