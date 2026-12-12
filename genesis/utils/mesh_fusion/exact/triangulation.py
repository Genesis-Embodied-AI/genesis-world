"""Exact region triangulation via interval-filtered ear clipping and coplanar coalescing."""

from fractions import Fraction
from typing import NamedTuple

import numba as nb
import numpy as np

from ..config import UNDERFLOW_EPS
from .arrangement import (
    BoundaryCycles,
    BoundaryRegions,
    SegmentArrangement,
    boundary_cycles,
    boundary_regions,
)
from .predicates import (
    compare_points_exact,
    orientation_2d_exact,
    orientation_interval_2d,
    unique_rows,
)


class RegionTriangles(NamedTuple):
    """Projected counterclockwise triangles indexed into the arrangement's exact vertices."""

    triangles: np.ndarray
    source_face_idx: np.ndarray
    region_idx: np.ndarray


def _in_cone(walk, index, target, points, x, y):
    if len(walk) == 1:
        return True
    previous, current, following = walk[index - 1], walk[index], walk[(index + 1) % len(walk)]
    a, b, c, p = points[previous], points[current], points[following], points[target]
    incoming, outgoing = orientation_2d_exact(a, b, p, x, y), orientation_2d_exact(b, c, p, x, y)
    if previous == following and incoming == 0 and outgoing == 0:
        ux, uy = a[x] * b[3] - b[x] * a[3], a[y] * b[3] - b[y] * a[3]
        vx, vy = p[x] * b[3] - b[x] * p[3], p[y] * b[3] - b[y] * p[3]
        return ux * vx + uy * vy < 0
    if orientation_2d_exact(a, b, c, x, y) > 0:
        return incoming > 0 and outgoing > 0
    return incoming > 0 or outgoing > 0


def _diagonal_clear(first, second, blockers, points, x, y):
    a, b = points[first], points[second]
    for c_id, d_id in blockers:
        if (first == c_id and second == d_id) or (first == d_id and second == c_id):
            continue
        c, d = points[c_id], points[d_id]
        ac, ad = orientation_2d_exact(a, b, c, x, y), orientation_2d_exact(a, b, d, x, y)
        ca, cb = orientation_2d_exact(c, d, a, x, y), orientation_2d_exact(c, d, b, x, y)
        if ac * ad < 0 and ca * cb < 0:
            return False
        for vertex, orientation, start, end, excluded in (
            (c_id, ac, a, b, (first, second)),
            (d_id, ad, a, b, (first, second)),
            (first, ca, c, d, (c_id, d_id)),
            (second, cb, c, d, (c_id, d_id)),
        ):
            if vertex not in excluded and orientation == 0:
                point = points[vertex]
                if compare_points_exact(point, start) * compare_points_exact(point, end) <= 0:
                    return False
    return True


@nb.njit(cache=True)
def _ear_clip_simple_batch(lower, upper, poly_verts, poly_offsets, poly_axes):
    """Interval-certified ear clipping for simple polygons without holes. Returns triangles and fallback mask."""
    n_polys = len(poly_offsets) - 1
    total_tris = 0
    for p in range(n_polys):
        k = poly_offsets[p + 1] - poly_offsets[p]
        if k >= 3:
            total_tris += k - 2
    tris = np.empty((total_tris, 3), dtype=np.int64)
    tri_poly = np.empty(total_tris, dtype=np.int64)
    rem_len = np.zeros(n_polys, dtype=np.int64)
    out = 0
    for p in range(n_polys):
        s = poly_offsets[p]
        e = poly_offsets[p + 1]
        k = e - s
        if k == 3:
            tris[out, 0] = poly_verts[s]
            tris[out, 1] = poly_verts[s + 1]
            tris[out, 2] = poly_verts[s + 2]
            tri_poly[out] = p
            out += 1
            continue
        x = (poly_axes[p] + 1) % 3
        y = (poly_axes[p] + 2) % 3
        ring = poly_verts[s:e].copy()
        n = k
        is_ok = True
        while n > 3:
            is_clipped = False
            for idx in range(n):
                first = ring[n - 1 if idx == 0 else idx - 1]
                cur = ring[idx]
                last = ring[(idx + 1) % n]
                o_lo, _ = orientation_interval_2d(lower, upper, first, cur, last, x, y)
                if o_lo <= 0.0:
                    continue
                ear_lo_x = min(lower[first, x], min(lower[cur, x], lower[last, x]))
                ear_hi_x = max(upper[first, x], max(upper[cur, x], upper[last, x]))
                ear_lo_y = min(lower[first, y], min(lower[cur, y], lower[last, y]))
                ear_hi_y = max(upper[first, y], max(upper[cur, y], upper[last, y]))
                is_blocked = False
                for i_v_ in range(n):
                    v = ring[i_v_]
                    if v == first or v == cur or v == last:
                        continue
                    if (
                        upper[v, x] < ear_lo_x
                        or lower[v, x] > ear_hi_x
                        or upper[v, y] < ear_lo_y
                        or lower[v, y] > ear_hi_y
                    ):
                        continue
                    _, h1 = orientation_interval_2d(lower, upper, first, cur, v, x, y)
                    if h1 < 0.0:
                        continue
                    _, h2 = orientation_interval_2d(lower, upper, cur, last, v, x, y)
                    if h2 < 0.0:
                        continue
                    _, h3 = orientation_interval_2d(lower, upper, last, first, v, x, y)
                    if h3 < 0.0:
                        continue
                    is_blocked = True
                    break
                if is_blocked:
                    continue
                tris[out, 0] = first
                tris[out, 1] = cur
                tris[out, 2] = last
                tri_poly[out] = p
                out += 1
                for j_v_ in range(idx, n - 1):
                    ring[j_v_] = ring[j_v_ + 1]
                n -= 1
                is_clipped = True
                break
            if not is_clipped:
                is_ok = False
                break
        if is_ok:
            o_lo, _ = orientation_interval_2d(lower, upper, ring[0], ring[1], ring[2], x, y)
            if o_lo > 0.0:
                tris[out, 0] = ring[0]
                tris[out, 1] = ring[1]
                tris[out, 2] = ring[2]
                tri_poly[out] = p
                out += 1
            else:
                is_ok = False
        if not is_ok:
            rem_len[p] = n
            for i_v_ in range(n):
                poly_verts[s + i_v_] = ring[i_v_]
    return tris[:out], tri_poly[:out], rem_len


def triangulate_regions(arrangement, arr_rounded, cycles, regions, axes, selected):
    """Triangulate selected regions using interval-certified Numba ear-clipping with exact Python fallback."""
    if not len(selected):
        return RegionTriangles(
            np.empty((0, 3), dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        )
    lower = np.nextafter(arr_rounded, -np.inf)
    upper = np.nextafter(arr_rounded, np.inf)

    valid_idx = np.flatnonzero(regions.cycle_region_idx >= 0)
    order = valid_idx[np.argsort(regions.cycle_region_idx[valid_idx], kind="stable")]
    counts = np.bincount(regions.cycle_region_idx[valid_idx], minlength=len(cycles.face_idx))
    offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(counts)))
    isolated = {}
    for incidence, region in zip(regions.isolated_incidence_idx, regions.isolated_region_idx):
        if region >= 0:
            isolated.setdefault(int(region), []).append(int(arrangement.incidences[incidence, 0]))

    simple_regions = []
    complex_regions = []
    for region in selected:
        r = int(region)
        if offsets[r + 1] - offsets[r] == 1 and r not in isolated:
            simple_regions.append(r)
        else:
            complex_regions.append(r)

    tri_chunks = []
    sf_chunks = []
    reg_chunks = []

    fallback_polys = []
    fallback_regions = []
    fallback_faces = []

    if simple_regions:
        s_arr = np.array(simple_regions, dtype=np.int64)
        c_starts = cycles.offsets[s_arr]
        c_ends = cycles.offsets[s_arr + 1]
        c_lens = c_ends - c_starts
        p_offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(c_lens)))
        he_all = cycles.halfedges
        edges_arr = arrangement.edges
        p_verts = np.empty(int(p_offsets[-1]), dtype=np.int64)
        pos = 0
        for st, en in zip(c_starts.tolist(), c_ends.tolist()):
            hes = he_all[st:en]
            k = en - st
            p_verts[pos : pos + k] = edges_arr[hes // 2, hes % 2]
            pos += k
        p_axes = axes[cycles.face_idx[s_arr]]
        t_fast, tp_fast, rem_fast = _ear_clip_simple_batch(lower, upper, p_verts, p_offsets, p_axes)
        if len(t_fast):
            tri_chunks.append(t_fast)
            reg_idx = s_arr[tp_fast]
            sf_chunks.append(cycles.face_idx[reg_idx])
            reg_chunks.append(reg_idx)
        # Interval ear-clipping stalled on near-collinear/ambiguous ears: defer remainder to exact Python clipping
        if (rem_fast > 0).any():
            for pi in np.flatnonzero(rem_fast > 0).tolist():
                st = int(p_offsets[pi])
                reg_id = int(s_arr[pi])
                fallback_polys.append(p_verts[st : st + int(rem_fast[pi])].tolist())
                fallback_regions.append(reg_id)
                fallback_faces.append(int(cycles.face_idx[reg_id]))

    if complex_regions or fallback_polys:
        # Lazily convert only vertices touched by complex or fallback regions to Python int tuples
        arr_verts = arrangement.vertices
        points = {}

        for region in complex_regions:
            for cycle in order[offsets[region] : offsets[region + 1]]:
                hes = cycles.halfedges[cycles.offsets[cycle] : cycles.offsets[cycle + 1]]
                for v in arrangement.edges[hes // 2].ravel().tolist():
                    if v not in points:
                        row = arr_verts[v]
                        points[v] = (int(row[0]), int(row[1]), int(row[2]), int(row[3]))
            for v in isolated.get(region, ()):
                if v not in points:
                    row = arr_verts[v]
                    points[v] = (int(row[0]), int(row[1]), int(row[2]), int(row[3]))
        for poly in fallback_polys:
            for v in poly:
                if v not in points:
                    row = arr_verts[v]
                    points[v] = (int(row[0]), int(row[1]), int(row[2]), int(row[3]))
        lo_x_all = lower[:, 0].tolist()
        lo_y_all = lower[:, 1].tolist()
        lo_z_all = lower[:, 2].tolist()
        hi_x_all = upper[:, 0].tolist()
        hi_y_all = upper[:, 1].tolist()
        hi_z_all = upper[:, 2].tolist()
        lo_axes = (lo_x_all, lo_y_all, lo_z_all)
        hi_axes = (hi_x_all, hi_y_all, hi_z_all)

        orient_filter_eps = 1e-12

        def _fast_orient_sign(ia, ib, ic, x, y, lx, hx, ly, hy):
            # Interval filter resolves non-degenerate ears in float64 without exact big-int overhead
            ax0, ax1 = lx[ia], hx[ia]
            ay0, ay1 = ly[ia], hy[ia]
            bx0, bx1 = lx[ib], hx[ib]
            by0, by1 = ly[ib], hy[ib]
            cx0, cx1 = lx[ic], hx[ic]
            cy0, cy1 = ly[ic], hy[ic]
            dx1 = 0.5 * ((bx0 + bx1) - (ax0 + ax1))
            dy1 = 0.5 * ((by0 + by1) - (ay0 + ay1))
            dx2 = 0.5 * ((cx0 + cx1) - (ax0 + ax1))
            dy2 = 0.5 * ((cy0 + cy1) - (ay0 + ay1))
            val = dx1 * dy2 - dy1 * dx2
            mag = (abs(bx0) + abs(bx1) + abs(ax0) + abs(ax1)) * (abs(cy0) + abs(cy1) + abs(ay0) + abs(ay1)) + (
                abs(by0) + abs(by1) + abs(ay0) + abs(ay1)
            ) * (abs(cx0) + abs(cx1) + abs(ax0) + abs(ax1))
            err = orient_filter_eps * mag + UNDERFLOW_EPS
            if val > err:
                return 1
            if val < -err:
                return -1
            o = orientation_2d_exact(points[ia], points[ib], points[ic], x, y)
            return 1 if o > 0 else (-1 if o < 0 else 0)

        bridged_polys = []
        bridged_regions = []
        bridged_faces = []
        for region in complex_regions:
            face = cycles.face_idx[region]
            x, y = int((axes[face] + 1) % 3), int((axes[face] + 2) % 3)
            lx, hx = lo_axes[x], hi_axes[x]
            ly, hy = lo_axes[y], hi_axes[y]
            walk_idx = order[offsets[region] : offsets[region + 1]]
            polygon = []
            detached = []
            blockers = set()
            for cycle in walk_idx:
                halfedges = cycles.halfedges[cycles.offsets[cycle] : cycles.offsets[cycle + 1]]
                walk = [int(arrangement.edges[h // 2, h % 2]) for h in halfedges]
                blockers.update(tuple(arrangement.edges[h // 2]) for h in halfedges)
                if cycle == region:
                    polygon = walk
                else:
                    detached.append(walk)
            for vertex in isolated.get(region, ()):
                detached.append([vertex])
                blockers.add((vertex, vertex))
            pending = []
            for walk in detached:
                leftmost = min(
                    walk,
                    key=lambda vertex: (
                        Fraction(points[vertex][x], points[vertex][3]),
                        Fraction(points[vertex][y], points[vertex][3]),
                    ),
                )
                point = points[leftmost]
                pending.append((Fraction(point[x], point[3]), Fraction(point[y], point[3]), leftmost, walk))
            pending.sort(key=lambda item: item[:3])
            blockers = sorted(blockers)
            for _, _, vertex, walk in pending:
                joined = False
                vx0, vx1 = lx[vertex], hx[vertex]
                vy0, vy1 = ly[vertex], hy[vertex]
                for target_index, target in enumerate(polygon):
                    if not _in_cone(polygon, target_index, vertex, points, x, y):
                        continue
                    for start, candidate in enumerate(walk):
                        if candidate != vertex or not _in_cone(walk, start, target, points, x, y):
                            continue
                        dlo_x = min(vx0, lx[target])
                        dhi_x = max(vx1, hx[target])
                        dlo_y = min(vy0, ly[target])
                        dhi_y = max(vy1, hy[target])
                        near_blockers = [
                            b_e
                            for b_e in blockers
                            if not (
                                max(hx[b_e[0]], hx[b_e[1]]) < dlo_x
                                or min(lx[b_e[0]], lx[b_e[1]]) > dhi_x
                                or max(hy[b_e[0]], hy[b_e[1]]) < dlo_y
                                or min(ly[b_e[0]], ly[b_e[1]]) > dhi_y
                            )
                        ]
                        if near_blockers and not _diagonal_clear(vertex, target, near_blockers, points, x, y):
                            continue
                        closed = walk[start:] + walk[:start]
                        if len(walk) > 1:
                            closed.append(vertex)
                        polygon = polygon[: target_index + 1] + closed + [target] + polygon[target_index + 1 :]
                        blockers.append((vertex, target))
                        joined = True
                        break
                    if joined:
                        break
                assert joined
            bridged_polys.append(polygon)
            bridged_regions.append(region)
            bridged_faces.append(face)

        if bridged_polys:
            # Batch interval ear-clipping handles non-degenerate bridged polygons before exact fallback
            b_lens = np.array([len(p) for p in bridged_polys], dtype=np.int64)
            b_offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(b_lens)))
            b_verts = np.array([v for p in bridged_polys for v in p], dtype=np.int64)
            b_faces_arr = np.array(bridged_faces, dtype=np.int64)
            b_reg_arr = np.array(bridged_regions, dtype=np.int64)
            t_br, tp_br, rem_br = _ear_clip_simple_batch(lower, upper, b_verts, b_offsets, axes[b_faces_arr])
            if len(t_br):
                tri_chunks.append(t_br)
                sf_chunks.append(b_faces_arr[tp_br])
                reg_chunks.append(b_reg_arr[tp_br])
            if (rem_br > 0).any():
                for bi in np.flatnonzero(rem_br > 0).tolist():
                    st = int(b_offsets[bi])
                    fallback_polys.append(b_verts[st : st + int(rem_br[bi])].tolist())
                    fallback_regions.append(bridged_regions[bi])
                    fallback_faces.append(bridged_faces[bi])
        if fallback_polys:
            triangles, source_face_idx, triangle_regions = [], [], []
            for polygon, region, face in zip(fallback_polys, fallback_regions, fallback_faces):
                x, y = int((axes[face] + 1) % 3), int((axes[face] + 2) % 3)
                lx, hx = lo_axes[x], hi_axes[x]
                ly, hy = lo_axes[y], hi_axes[y]
                while len(polygon) > 3:
                    clipped = False
                    n_p = len(polygon)
                    for index in range(n_p):
                        current = polygon[index]
                        first = polygon[index - 1]
                        last = polygon[0 if index + 1 == n_p else index + 1]
                        if _fast_orient_sign(first, current, last, x, y, lx, hx, ly, hy) <= 0:
                            continue
                        elo_x = min(lx[first], lx[current], lx[last])
                        ehi_x = max(hx[first], hx[current], hx[last])
                        elo_y = min(ly[first], ly[current], ly[last])
                        ehi_y = max(hy[first], hy[current], hy[last])
                        blocked = False
                        for vertex in polygon:
                            if vertex == first or vertex == current or vertex == last:
                                continue
                            if hx[vertex] < elo_x or lx[vertex] > ehi_x or hy[vertex] < elo_y or ly[vertex] > ehi_y:
                                continue
                            if (
                                _fast_orient_sign(first, current, vertex, x, y, lx, hx, ly, hy) >= 0
                                and _fast_orient_sign(current, last, vertex, x, y, lx, hx, ly, hy) >= 0
                                and _fast_orient_sign(last, first, vertex, x, y, lx, hx, ly, hy) >= 0
                            ):
                                blocked = True
                                break
                        if blocked:
                            continue
                        triangles.append((first, current, last))
                        source_face_idx.append(face)
                        triangle_regions.append(region)
                        polygon.pop(index)
                        clipped = True
                        break
                    assert clipped
                triangles.append(tuple(polygon))
                source_face_idx.append(face)
                triangle_regions.append(region)
            tri_chunks.append(np.array(triangles, dtype=np.int64).reshape((-1, 3)))
            sf_chunks.append(np.array(source_face_idx, dtype=np.int64))
            reg_chunks.append(np.array(triangle_regions, dtype=np.int64))

    return RegionTriangles(np.concatenate(tri_chunks), np.concatenate(sf_chunks), np.concatenate(reg_chunks))


@nb.njit(cache=True)
def _collinear_candidates(n_verts, global_edges, edge_p_vals, edge_p_off, incidence_counts, arr_rounded):
    """Find degree-2 vertices with matching incident planes and near-collinear float64 edges."""
    deg = np.zeros(n_verts, dtype=np.int64)
    nbr0 = np.full(n_verts, -1, dtype=np.int64)
    nbr1 = np.full(n_verts, -1, dtype=np.int64)
    edg0 = np.full(n_verts, -1, dtype=np.int64)
    edg1 = np.full(n_verts, -1, dtype=np.int64)
    for e in range(len(global_edges)):
        u = global_edges[e, 0]
        v = global_edges[e, 1]
        du = deg[u]
        if du == 0:
            nbr0[u] = v
            edg0[u] = e
        elif du == 1:
            nbr1[u] = v
            edg1[u] = e
        deg[u] = du + 1
        dv = deg[v]
        if dv == 0:
            nbr0[v] = u
            edg0[v] = e
        elif dv == 1:
            nbr1[v] = u
            edg1[v] = e
        deg[v] = dv + 1
    cands = nb.typed.List.empty_list(nb.int64)
    # Screen short edges and nearly collinear directions before the exact test
    edge_scale_eps = 1e-9
    collinear_sin2_tol = 1e-6
    for v in range(n_verts):
        if deg[v] != 2:
            continue
        e1 = edg0[v]
        e2 = edg1[v]
        s1, t1 = edge_p_off[e1], edge_p_off[e1 + 1]
        s2, t2 = edge_p_off[e2], edge_p_off[e2 + 1]
        n_planes = t1 - s1
        if n_planes != t2 - s2 or n_planes != incidence_counts[v]:
            continue
        is_same = True
        for i_p in range(n_planes):
            if edge_p_vals[s1 + i_p] != edge_p_vals[s2 + i_p]:
                is_same = False
                break
        if not is_same:
            continue
        u = nbr0[v]
        w = nbr1[v]
        ux = arr_rounded[u, 0] - arr_rounded[v, 0]
        uy = arr_rounded[u, 1] - arr_rounded[v, 1]
        uz = arr_rounded[u, 2] - arr_rounded[v, 2]
        vx = arr_rounded[w, 0] - arr_rounded[v, 0]
        vy = arr_rounded[w, 1] - arr_rounded[v, 1]
        vz = arr_rounded[w, 2] - arr_rounded[v, 2]
        cx = uy * vz - uz * vy
        cy = uz * vx - ux * vz
        cz = ux * vy - uy * vx
        u_sq = ux * ux + uy * uy + uz * uz
        v_sq = vx * vx + vy * vy + vz * vz
        # Conservative float64 prefilter: include any short edge where float rounding could mask exact collinearity.
        scale_u = (
            abs(arr_rounded[u, 0])
            + abs(arr_rounded[u, 1])
            + abs(arr_rounded[u, 2])
            + abs(arr_rounded[v, 0])
            + abs(arr_rounded[v, 1])
            + abs(arr_rounded[v, 2])
        )
        scale_w = (
            abs(arr_rounded[w, 0])
            + abs(arr_rounded[w, 1])
            + abs(arr_rounded[w, 2])
            + abs(arr_rounded[v, 0])
            + abs(arr_rounded[v, 1])
            + abs(arr_rounded[v, 2])
        )
        min_u_sq = (edge_scale_eps * scale_u) ** 2
        min_v_sq = (edge_scale_eps * scale_w) ** 2
        if u_sq <= min_u_sq or v_sq <= min_v_sq or cx * cx + cy * cy + cz * cz <= collinear_sin2_tol * u_sq * v_sq:
            cands.append(v)
    out = np.empty(len(cands), dtype=np.int64)
    for i_cand in range(len(cands)):
        out[i_cand] = cands[i_cand]
    return out, nbr0, nbr1


@nb.njit(cache=True)
def _collapse_edges(rows, balance, is_remove, nbr1, nbr2):
    """Collapse chains through removed degree-2 vertices."""
    n_rows = len(rows)
    out = np.empty((n_rows, 3), dtype=np.int64)
    n_out = 0
    for i_r in range(n_rows):
        plane = rows[i_r, 0]
        first = rows[i_r, 1]
        second = rows[i_r, 2]
        if balance[i_r] < 0:
            first, second = second, first
        if is_remove[first]:
            continue
        prev = first
        target = second
        while is_remove[target]:
            nxt = nbr1[target] if nbr1[target] != prev else nbr2[target]
            prev = target
            target = nxt
        out[n_out, 0] = plane
        out[n_out, 1] = first
        out[n_out, 2] = target
        n_out += 1
    return out[:n_out]


def coalesce_regions(arrangement, arr_rounded, cycles, regions, selected, planes):
    """Coalesce coplanar regions using packed int64 unique_rows and Numba collinearity/chain collapse."""
    vertices = arrangement.vertices
    if not len(selected):
        return np.empty((0, 3), dtype=np.int64), np.empty(0, dtype=np.int64)
    representatives, keys, selected_planes = [], {}, []
    for region in selected:
        source = cycles.face_idx[region]
        key = planes[source]
        if key not in keys:
            keys[key] = len(representatives)
            representatives.append(source)
        selected_planes.append(keys[key])
    representatives = np.array(representatives)
    axes = np.array([max(range(3), key=lambda axis: abs(planes[source][axis])) for source in representatives])
    normal_signs = np.array([1 if planes[source][axis] > 0 else -1 for source, axis in zip(representatives, axes)])
    region_planes = np.full(len(cycles.face_idx), -1, dtype=np.int64)
    region_planes[selected] = selected_planes
    cycle_planes = np.full(len(cycles.face_idx), -1, dtype=np.int64)
    is_valid = regions.cycle_region_idx >= 0
    cycle_planes[is_valid] = region_planes[regions.cycle_region_idx[is_valid]]
    halfedge_planes = np.repeat(cycle_planes, np.diff(cycles.offsets))
    is_kept = halfedge_planes >= 0
    halfedges = cycles.halfedges[is_kept]
    edge_planes = halfedge_planes[is_kept]
    edges = arrangement.edges[halfedges // 2].copy()
    is_reverse = halfedges % 2 == 1
    edges[is_reverse] = edges[is_reverse, ::-1]
    signs = np.where(edges[:, 0] < edges[:, 1], 1, -1) * normal_signs[edge_planes]
    is_isolated_valid = regions.isolated_region_idx >= 0
    isolated_planes = region_planes[regions.isolated_region_idx[is_isolated_valid]]
    isolated = arrangement.incidences[regions.isolated_incidence_idx[is_isolated_valid], 0]
    kept_iso = isolated_planes >= 0
    inc_v = np.concatenate((edges.reshape(-1), isolated[kept_iso]))
    inc_p = np.concatenate((np.repeat(edge_planes, 2), isolated_planes[kept_iso]))
    incidences = unique_rows(np.column_stack((inc_v, inc_p)))[0]
    incidence_counts = np.bincount(incidences[:, 0], minlength=len(vertices))
    e_lo = np.minimum(edges[:, 0], edges[:, 1])
    e_hi = np.maximum(edges[:, 0], edges[:, 1])
    rows, _, inverse, _ = unique_rows(np.column_stack((edge_planes, e_lo, e_hi)))
    balance = np.zeros(len(rows), dtype=np.int64)
    np.add.at(balance, inverse, signs)
    nz = balance != 0
    rows, balance = rows[nz], balance[nz]
    global_edges, _, edge_idx, _ = unique_rows(rows[:, 1:3])
    order = np.argsort(edge_idx, kind="stable")
    offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(np.bincount(edge_idx))))
    edge_p_vals = np.ascontiguousarray(rows[order, 0], dtype=np.int64)
    cands, nbr1, nbr2 = _collinear_candidates(
        len(vertices), global_edges, edge_p_vals, offsets, incidence_counts, arr_rounded
    )
    is_remove = np.zeros(len(vertices), dtype=bool)
    for i_v in cands.tolist():
        first = int(nbr1[i_v])
        second = int(nbr2[i_v])
        v1, v2, v3 = vertices[first], vertices[i_v], vertices[second]
        u = tuple(v1[axis] * v2[3] - v2[axis] * v1[3] for axis in range(3))
        v = tuple(v3[axis] * v2[3] - v2[axis] * v3[3] for axis in range(3))
        if all(u[(axis + 1) % 3] * v[(axis + 2) % 3] == u[(axis + 2) % 3] * v[(axis + 1) % 3] for axis in range(3)):
            is_remove[i_v] = sum(u[axis] * v[axis] for axis in range(3)) < 0
    directed = _collapse_edges(rows, balance, is_remove, nbr1, nbr2)
    signs = np.where(directed[:, 1] < directed[:, 2], 1, -1)
    d_lo = np.minimum(directed[:, 1], directed[:, 2])
    d_hi = np.maximum(directed[:, 1], directed[:, 2])
    rows = np.column_stack((directed[:, 0], d_lo, d_hi))
    order = np.lexsort((d_hi, d_lo, directed[:, 0]))
    rows, signs = rows[order], signs[order]
    contacts = incidences[~is_remove[incidences[:, 0]] & (incidence_counts[incidences[:, 0]] > 1)]
    incidences = unique_rows(
        np.column_stack(
            (
                np.concatenate((rows[:, 1:].reshape(-1), contacts[:, 0])),
                np.concatenate((np.repeat(rows[:, 0], 2), contacts[:, 1])),
            )
        )
    )[0]
    arrangement2 = SegmentArrangement(vertices, rows[:, 1:], rows[:, 0], incidences)
    cycles2 = boundary_cycles(arrangement2, arr_rounded, axes)
    regions2 = boundary_regions(arrangement2, arr_rounded, cycles2, axes)
    first_he = cycles2.halfedges[cycles2.offsets[:-1]]
    filled = signs[first_he // 2] * np.where(first_he % 2 == 0, 1, -1) * normal_signs[cycles2.face_idx] > 0
    selected2 = np.flatnonzero((cycles2.orientation > 0) & filled)
    result = triangulate_regions(arrangement2, arr_rounded, cycles2, regions2, axes, selected2)
    output = result.triangles.copy()
    is_flip = normal_signs[result.source_face_idx] < 0
    output[is_flip] = output[is_flip, ::-1]
    return output, representatives[result.source_face_idx]
