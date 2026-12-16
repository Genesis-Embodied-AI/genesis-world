"""Closest-feature footprint cells and polygon/ellipse clipping for gap fills."""

import numba as nb
import numpy as np
from numba.typed import List

from genesis.utils.geom import orthogonals
from genesis.utils.mesh import BoxBVH, build_bvh
from genesis.utils.misc import unique_rows

from .bvh import overlapping_box_pairs
from .config import COS_CONE
from .geometry import _clip_plane_buf, clip_plane, cross3, point_triangle_dist_sq
from .types import FeatureKind, FootprintCell

# Treat clipped edges and gap vectors below this fraction of their scale as zero
_REL_LENGTH_EPS = 1e-9

_POLY_TYPE = nb.types.float64[:, ::1]
_INT_TYPE = nb.types.int64


class FusionMesh:
    """Adjacency, face normals, and convexity metadata of one closed input mesh."""

    def __init__(self, verts: np.ndarray, faces: np.ndarray, flat_angle: float, *, mesh_label: str = "mesh"):
        self.verts = verts
        self.faces = faces
        normals = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
        norm_len = np.linalg.norm(normals, axis=1)
        if not np.isfinite(norm_len).all():
            raise ValueError(f"{mesh_label} face normal magnitude overflowed finite range.")
        if (norm_len <= 0.0).any():
            raise ValueError(f"{mesh_label} contains a degenerate zero-area triangle.")
        self.faces_normal = normals / norm_len[:, None]
        n_faces = len(faces)
        halfedges = np.stack([faces, np.roll(faces, -1, axis=1)], axis=2).reshape((-1, 2))
        key = np.sort(halfedges, axis=1)
        edges, halfedges_edge = np.unique(key, axis=0, return_inverse=True)
        halfedges_edge = halfedges_edge.ravel()
        order = np.argsort(halfedges_edge, kind="stable")
        self.edges = edges
        self.edges_face = (order // 3).reshape((-1, 2))
        self.faces_edge = halfedges_edge.reshape((n_faces, 3))
        is_first = np.zeros(len(verts) + 1, dtype=np.int64)
        neighbors = np.concatenate([edges, edges[:, ::-1]])
        neighbors = neighbors[np.lexsort((neighbors[:, 1], neighbors[:, 0]))]
        np.add.at(is_first, neighbors[:, 0] + 1, 1)
        self.verts_ring_start = np.cumsum(is_first)
        self.verts_ring = neighbors[:, 1]
        # A concave edge is never the closest feature to a point outside the mesh.
        v1 = verts[faces[self.edges_face[:, 1]]].sum(axis=1) / 3.0
        is_convex = np.einsum("ij,ij->i", v1 - verts[edges[:, 0]], self.faces_normal[self.edges_face[:, 0]]) < 0.0
        self.edges_is_convex = is_convex
        cos = np.einsum("ij,ij->i", self.faces_normal[self.edges_face[:, 0]], self.faces_normal[self.edges_face[:, 1]])
        self.edges_angle = np.arccos(np.clip(cos, -1.0, 1.0))
        # A vertex is sharp only where no incident edge is concave beyond flat_angle.
        is_concave = ~is_convex & (self.edges_angle >= flat_angle)
        self.verts_is_sharp = np.ones(len(verts), dtype=bool)
        self.verts_is_sharp[edges[is_concave].ravel()] = False
        edges_normal = self.faces_normal[self.edges_face].sum(axis=1)
        edges_norm_len = np.linalg.norm(edges_normal, axis=1)
        self.edges_inward = np.zeros_like(edges_normal)
        is_edge_pos = edges_norm_len > 0.0
        self.edges_inward[is_edge_pos] = -edges_normal[is_edge_pos] / edges_norm_len[is_edge_pos, None]
        verts_normal = np.zeros_like(verts)
        for k in range(3):
            np.add.at(verts_normal, faces[:, k], normals)
        verts_norm_len = np.linalg.norm(verts_normal, axis=1)
        self.verts_inward = np.zeros_like(verts_normal)
        is_vert_pos = verts_norm_len > 0.0
        self.verts_inward[is_vert_pos] = -verts_normal[is_vert_pos] / verts_norm_len[is_vert_pos, None]
        self.lo, self.hi = verts.min(axis=0), verts.max(axis=0)


@nb.njit(cache=True)
def clip_ellipse(poly, normal, quad, center, rest, sagitta, max_cuts=16384):
    """Intersect a convex polygon with an outer ellipse approximation within sagitta."""
    if sagitta <= 0.0 or not np.isfinite(sagitta):
        raise ValueError("Ellipse approximation requires a finite positive sagitta.")
    if max_cuts < 0:
        raise ValueError("The ellipse cut budget must be nonnegative.")
    if len(poly) == 0:
        return poly
    e1, e2 = orthogonals(normal)
    e1x, e1y, e1z = e1[0], e1[1], e1[2]
    e2x, e2y, e2z = e2[0], e2[1], e2[2]
    q00, q01, q10, q11 = quad[0, 0], quad[0, 1], quad[1, 0], quad[1, 1]
    cx, cy = center[0], center[1]
    ox, oy, oz = poly[0, 0], poly[0, 1], poly[0, 2]
    m = np.empty(3)
    for i_cut in range(max_cuts + 1):
        n_p = len(poly)
        if n_p == 0:
            break
        worst_excess = -1.0
        worst_r0 = 0.0
        worst_r1 = 0.0
        for i_v in range(n_p):
            dx = poly[i_v, 0] - ox
            dy = poly[i_v, 1] - oy
            dz = poly[i_v, 2] - oz
            r0 = dx * e1x + dy * e1y + dz * e1z - cx
            r1 = dx * e2x + dy * e2y + dz * e2z - cy
            val = (r0 * q00 + r1 * q10) * r0 + (r0 * q01 + r1 * q11) * r1
            scale = np.sqrt(rest / max(val, rest))
            exc = (1.0 - scale) * np.sqrt(r0 * r0 + r1 * r1)
            if exc > worst_excess:
                worst_excess = exc
                worst_r0 = scale * r0
                worst_r1 = scale * r1
        if worst_excess <= sagitta:
            break
        if i_cut == max_cuts:
            raise RuntimeError("Ellipse approximation exhausted its cut budget before reaching sagitta.")
        # Form the gradient before adding the center, which can erase a much smaller radius by cancellation.
        g0 = q00 * worst_r0 + q01 * worst_r1
        g1 = q10 * worst_r0 + q11 * worst_r1
        mx = e1x * g0 + e2x * g1
        my = e1y * g0 + e2y * g1
        mz = e1z * g0 + e2z * g1
        m[0], m[1], m[2] = mx, my, mz
        px = ox + e1x * (cx + worst_r0) + e2x * (cy + worst_r1)
        py = oy + e1y * (cx + worst_r0) + e2y * (cy + worst_r1)
        pz = oz + e1z * (cx + worst_r0) + e2z * (cy + worst_r1)
        c = mx * px + my * py + mz * pz
        clipped = clip_plane(poly, m, c)
        if len(clipped) == n_p and np.all(clipped == poly):
            raise RuntimeError("Ellipse approximation reached floating-point resolution before sagitta.")
        poly = clipped
    return poly


@nb.njit(cache=True)
def _features_near_triangles(
    features,
    verts_a,
    faces_a,
    normals_a,
    verts_b,
    faces_b,
    normals_b,
    edges_b,
    edges_is_convex_b,
    edges_angle_b,
    verts_is_sharp_b,
    max_gap,
    flat_angle,
    contact_reach=0.0,
):
    """Return a boolean mask of candidate features whose bounding sphere reaches the paired triangle."""
    # Pad the reach and below-plane margin to keep grazing features in scope
    reach_pad_factor = 1.01
    reach_below_rel = 1e-3
    reach = reach_pad_factor * max(max_gap, contact_reach)
    is_kept = np.zeros(len(features), dtype=np.bool_)
    for i_feature in range(len(features)):
        i_fa, kind, idx = features[i_feature]
        triangle = verts_a[faces_a[i_fa]]
        radius = 0.0
        if kind == 0:
            corners = verts_b[faces_b[idx]]
            center = (corners[0] + corners[1] + corners[2]) / 3.0
            height_min = np.inf
            height_max = -np.inf
            for i_v in range(3):
                delta = corners[i_v] - center
                radius = max(radius, np.sqrt(delta @ delta))
                height = (triangle[i_v] - corners[0]) @ normals_b[idx]
                height_min = min(height_min, height)
                height_max = max(height_max, height)
            if height_max < -max(reach_below_rel * max_gap, reach_pad_factor * contact_reach) or height_min > reach:
                continue
        elif kind == 1:
            if not edges_is_convex_b[idx] or edges_angle_b[idx] < flat_angle:
                continue
            start, end = verts_b[edges_b[idx, 0]], verts_b[edges_b[idx, 1]]
            center = 0.5 * (start + end)
            delta = end - start
            radius = 0.5 * np.sqrt(delta @ delta)
        else:
            if not verts_is_sharp_b[idx]:
                continue
            center = verts_b[idx]
            height = (center - triangle[0]) @ normals_a[i_fa]
            if abs(height) >= reach:
                continue
        distance = np.sqrt(point_triangle_dist_sq(center, triangle[0], triangle[1], triangle[2]))
        is_kept[i_feature] = distance - radius <= reach
    return is_kept


@nb.njit(cache=True)
def _bridge_all(
    features,
    verts_a,
    faces_a,
    normals_a,
    verts_b,
    faces_b,
    normals_b,
    faces_edge_b,
    edges_b,
    edges_face_b,
    edges_is_convex_b,
    edges_angle_b,
    verts_is_sharp_b,
    ring_b,
    ring_start_b,
    max_gap,
    sagitta,
    flat_angle,
    contact_reach=0.0,
):
    """Clip each candidate face of mesh A to the Voronoi cell and gap region of its paired feature on mesh B."""
    n_feat = len(features)
    polys = List.empty_list(_POLY_TYPE)
    empty_poly = np.empty((0, 3))
    for _ in range(n_feat):
        polys.append(empty_poly)
    buf0 = np.empty((3, 3))
    buf1 = np.empty((3, 3))
    dist_buf = np.empty(3)
    eye2 = np.eye(2)
    # Fall back to the edge side plane when neighboring face normals nearly coincide
    bisector_norm2_eps = 1e-24
    for i_feat in range(n_feat):
        i_fa, kind, idx = features[i_feat, 0], features[i_feat, 1], features[i_feat, 2]
        n_a = normals_a[i_fa]
        if kind == 1 and not (edges_is_convex_b[idx] and edges_angle_b[idx] >= flat_angle):
            continue
        if kind == 2:
            if not verts_is_sharp_b[idx]:
                continue
            v = verts_b[idx]
            height = n_a @ (v - verts_a[faces_a[i_fa, 0]])
            if abs(height) >= max_gap:
                continue
        for j in range(3):
            vi = faces_a[i_fa, j]
            buf0[j, 0] = verts_a[vi, 0]
            buf0[j, 1] = verts_a[vi, 1]
            buf0[j, 2] = verts_a[vi, 2]
        n_p = 3
        if kind == 0:
            n_b = normals_b[idx]
            c0 = verts_b[faces_b[idx, 0]]
            nb_c0 = n_b @ c0
            buf1, dist_buf, r = _clip_plane_buf(
                buf0, n_p, buf1, dist_buf, -n_b[0], -n_b[1], -n_b[2], -nb_c0 + contact_reach
            )
            if r >= 0:
                n_p = r
                buf0, buf1 = buf1, buf0
            if n_p < 3:
                continue
            buf1, dist_buf, r = _clip_plane_buf(buf0, n_p, buf1, dist_buf, n_b[0], n_b[1], n_b[2], nb_c0 + max_gap)
            if r >= 0:
                n_p = r
                buf0, buf1 = buf1, buf0
            if n_p < 3:
                continue
            for j in range(3):
                cj = verts_b[faces_b[idx, j]]
                cn = verts_b[faces_b[idx, (j + 1) % 3]]
                side = cross3(n_b, cn - cj)
                mx, my, mz = -side[0], -side[1], -side[2]
                c = -(side @ cj)
                i_e = faces_edge_b[idx, j]
                if not (edges_is_convex_b[i_e] and edges_angle_b[i_e] >= flat_angle):
                    i_fn = edges_face_b[i_e, 0] + edges_face_b[i_e, 1] - idx
                    bis = n_b - normals_b[i_fn]
                    if edges_is_convex_b[i_e]:
                        bis = -bis
                    if bis @ bis > bisector_norm2_eps:
                        mx, my, mz = bis[0], bis[1], bis[2]
                        c = bis @ cj
                buf1, dist_buf, r = _clip_plane_buf(buf0, n_p, buf1, dist_buf, mx, my, mz, c)
                if r >= 0:
                    n_p = r
                    buf0, buf1 = buf1, buf0
                if n_p < 3:
                    break
            if n_p >= 3:
                polys[i_feat] = buf0[:n_p].copy()
            continue
        if kind == 1:
            u = verts_b[edges_b[idx, 0]]
            w = verts_b[edges_b[idx, 1]]
            length = np.sqrt((w - u) @ (w - u))
            d = (w - u) / length
            du = d @ u
            buf1, dist_buf, r = _clip_plane_buf(buf0, n_p, buf1, dist_buf, -d[0], -d[1], -d[2], -du)
            if r >= 0:
                n_p = r
                buf0, buf1 = buf1, buf0
            if n_p < 3:
                continue
            buf1, dist_buf, r = _clip_plane_buf(buf0, n_p, buf1, dist_buf, d[0], d[1], d[2], du + length)
            if r >= 0:
                n_p = r
                buf0, buf1 = buf1, buf0
            if n_p < 3:
                continue
            for s in range(2):
                i_f = edges_face_b[idx, s]
                n_f = normals_b[i_f]
                t = cross3(n_f, d)
                cen = (verts_b[faces_b[i_f, 0]] + verts_b[faces_b[i_f, 1]] + verts_b[faces_b[i_f, 2]]) / 3.0
                if t @ (cen - u) < 0.0:
                    t = -t
                buf1, dist_buf, r = _clip_plane_buf(buf0, n_p, buf1, dist_buf, t[0], t[1], t[2], t @ u)
                if r >= 0:
                    n_p = r
                    buf0, buf1 = buf1, buf0
                if n_p < 3:
                    break
            if n_p < 3:
                continue
            poly = buf0[:n_p].copy()
            e1, e2 = orthogonals(n_a)
            d1 = e1[0] * d[0] + e1[1] * d[1] + e1[2] * d[2]
            d2 = e2[0] * d[0] + e2[1] * d[1] + e2[2] * d[2]
            q00 = 1.0 - d1 * d1
            q01 = -d1 * d2
            q11 = 1.0 - d2 * d2
            quad = np.empty((2, 2))
            quad[0, 0], quad[0, 1], quad[1, 0], quad[1, 1] = q00, q01, q01, q11
            dx = poly[0, 0] - u[0]
            dy = poly[0, 1] - u[1]
            dz = poly[0, 2] - u[2]
            dd = dx * d[0] + dy * d[1] + dz * d[2]
            px = dx - dd * d[0]
            py = dy - dd * d[1]
            pz = dz - dd * d[2]
            lin0 = e1[0] * px + e1[1] * py + e1[2] * pz
            lin1 = e2[0] * px + e2[1] * py + e2[2] * pz
            det = q00 * q11 - q01 * q01
            trace = q00 + q11
            if det > np.finfo(np.float64).eps * trace * trace:
                sol0 = (q11 * lin0 - q01 * lin1) / det
                sol1 = (q00 * lin1 - q01 * lin0) / det
            elif trace > 0.0:
                inv_tr2 = 1.0 / (trace * trace)
                sol0 = (q00 * lin0 + q01 * lin1) * inv_tr2
                sol1 = (q01 * lin0 + q11 * lin1) * inv_tr2
            else:
                sol0 = 0.0
                sol1 = 0.0
            center = np.empty(2)
            center[0], center[1] = -sol0, -sol1
            rx = dx + e1[0] * center[0] + e2[0] * center[1]
            ry = dy + e1[1] * center[0] + e2[1] * center[1]
            rz = dz + e1[2] * center[0] + e2[2] * center[1]
            rd = rx * d[0] + ry * d[1] + rz * d[2]
            rest = max_gap**2 - (rx * rx + ry * ry + rz * rz - rd * rd)
            if rest <= 0.0:
                continue
            poly = clip_ellipse(poly, n_a, quad, center, rest, sagitta)
            if len(poly) >= 3:
                polys[i_feat] = poly
            continue
        v = verts_b[idx]
        height = n_a @ (v - verts_a[faces_a[i_fa, 0]])
        for i_ring in range(ring_start_b[idx], ring_start_b[idx + 1]):
            wv = verts_b[ring_b[i_ring]]
            m = wv - v
            buf1, dist_buf, r = _clip_plane_buf(buf0, n_p, buf1, dist_buf, m[0], m[1], m[2], m @ v)
            if r >= 0:
                n_p = r
                buf0, buf1 = buf1, buf0
            if n_p < 3:
                break
        if n_p < 3:
            continue
        poly = buf0[:n_p].copy()
        e1, e2 = orthogonals(n_a)
        p = v - height * n_a - poly[0]
        center = np.array([p @ e1, p @ e2])
        rest = max_gap**2 - height**2
        if rest <= 0.0:
            continue
        poly = clip_ellipse(poly, n_a, eye2, center, rest, sagitta)
        if len(poly) >= 3:
            polys[i_feat] = poly
    return polys


@nb.njit(cache=True)
def _poly_area(p):
    s = np.zeros(3)
    for i_v in range(1, len(p) - 1):
        s += cross3(p[i_v] - p[0], p[i_v + 1] - p[0])
    return 0.5 * np.sqrt(s @ s)


@nb.njit(cache=True)
def _poly_planes(poly, normal):
    n = len(poly)
    ms = np.empty((n, 3))
    cs = np.empty(n)
    lmax = 0.0
    for i_v in range(n):
        e = poly[(i_v + 1) % n] - poly[i_v]
        lmax = max(lmax, np.sqrt(e @ e))
    n_planes = 0
    for i_v in range(n):
        e = poly[(i_v + 1) % n] - poly[i_v]
        ln = np.sqrt(e @ e)
        if ln > _REL_LENGTH_EPS * lmax:
            m = cross3(e / ln, normal)
            ms[n_planes] = m
            cs[n_planes] = m @ poly[i_v]
            n_planes += 1
    return ms[:n_planes], cs[:n_planes]


@nb.njit(cache=True)
def _clip_all_buf(poly, ms, cs, buf0, buf1, dist_buf):
    n_p = len(poly)
    n_m = len(ms)
    if n_p == 0 or n_m == 0:
        return poly, buf0, buf1, dist_buf
    if n_p > len(buf0):
        buf0 = np.empty((n_p, 3))
    for i_v in range(n_p):
        buf0[i_v, 0] = poly[i_v, 0]
        buf0[i_v, 1] = poly[i_v, 1]
        buf0[i_v, 2] = poly[i_v, 2]
    for i_m in range(n_m):
        if n_p == 0:
            return poly[:0], buf0, buf1, dist_buf
        buf1, dist_buf, r = _clip_plane_buf(buf0, n_p, buf1, dist_buf, ms[i_m, 0], ms[i_m, 1], ms[i_m, 2], cs[i_m])
        if r >= 0:
            n_p = r
            buf0, buf1 = buf1, buf0
    return buf0[:n_p].copy(), buf0, buf1, dist_buf


@nb.njit(cache=True)
def _subtract_poly_buf(poly, ms, cs, out, buf0, buf1, out_buf, dist_buf):
    n_p = len(poly)
    n_m = len(ms)
    if n_p < 3 or n_m == 0:
        return buf0, buf1, out_buf, dist_buf
    if n_p > len(buf0):
        buf0 = np.empty((n_p, 3))
    for i_v in range(n_p):
        buf0[i_v, 0] = poly[i_v, 0]
        buf0[i_v, 1] = poly[i_v, 1]
        buf0[i_v, 2] = poly[i_v, 2]
    for i_p in range(n_m):
        if n_p < 3:
            break
        mx, my, mz, c = ms[i_p, 0], ms[i_p, 1], ms[i_p, 2], cs[i_p]
        out_buf, dist_buf, r_out = _clip_plane_buf(buf0, n_p, out_buf, dist_buf, -mx, -my, -mz, -c)
        if r_out < 0:
            out.append(buf0[:n_p].copy())
            return buf0, buf1, out_buf, dist_buf
        if r_out >= 3:
            out.append(out_buf[:r_out].copy())
        buf1, dist_buf, r_in = _clip_plane_buf(buf0, n_p, buf1, dist_buf, mx, my, mz, c)
        if r_in >= 0:
            n_p = r_in
            buf0, buf1 = buf1, buf0
    return buf0, buf1, out_buf, dist_buf


@nb.njit(cache=True)
def _closest_point(kind, idx, p, verts_b, faces_b, normals_b, edges_b):
    if kind == 0:
        n = normals_b[idx]
        return p - (p @ n - n @ verts_b[faces_b[idx, 0]]) * n
    if kind == 1:
        u = verts_b[edges_b[idx, 0]]
        w = verts_b[edges_b[idx, 1]]
        d = (w - u) / np.sqrt((w - u) @ (w - u))
        return u + ((p - u) @ d) * d
    return verts_b[idx].copy()


@nb.njit(cache=True)
def _poly_bbox(poly):
    lo_x = hi_x = poly[0, 0]
    lo_y = hi_y = poly[0, 1]
    lo_z = hi_z = poly[0, 2]
    for i_v in range(1, len(poly)):
        x, y, z = poly[i_v, 0], poly[i_v, 1], poly[i_v, 2]
        lo_x = min(lo_x, x)
        hi_x = max(hi_x, x)
        lo_y = min(lo_y, y)
        hi_y = max(hi_y, y)
        lo_z = min(lo_z, z)
        hi_z = max(hi_z, z)
    return lo_x, lo_y, lo_z, hi_x, hi_y, hi_z


@nb.njit(cache=True)
def _resolve_cells(features, polys, normals_a, verts_b, faces_b, normals_b, edges_b, tol):
    """Partition overlapping footprint polygons on each face of mesh A by closest feature on mesh B."""
    tol_sq = tol * tol
    out_polys = List.empty_list(_POLY_TYPE)
    out_feat = List.empty_list(_INT_TYPE)
    n_feat = len(features)
    buf0 = np.empty((3, 3))
    buf1 = np.empty((3, 3))
    out_buf = np.empty((3, 3))
    dist_buf = np.empty(3)
    start = 0
    while start < n_feat:
        i_fa = features[start, 0]
        end = start
        while end < n_feat and features[end, 0] == i_fa:
            end += 1
        normal = normals_a[i_fa]
        pieces = List.empty_list(_POLY_TYPE)
        pieces_feat = List.empty_list(_INT_TYPE)
        for i_feat in range(start, end):
            if len(polys[i_feat]) < 3:
                continue
            poly = polys[i_feat]
            if _poly_area(poly) <= tol_sq:
                continue
            kind, idx = features[i_feat, 1], features[i_feat, 2]
            work = List.empty_list(_POLY_TYPE)
            work.append(poly)
            new_pieces = List.empty_list(_POLY_TYPE)
            new_feat = List.empty_list(_INT_TYPE)
            for i_o in range(len(pieces)):
                other = pieces[i_o]
                olo0, olo1, olo2, ohi0, ohi1, ohi2 = _poly_bbox(other)
                has_overlap = False
                for w in work:
                    wlo0, wlo1, wlo2, whi0, whi1, whi2 = _poly_bbox(w)
                    if not (whi0 < olo0 or wlo0 > ohi0 or whi1 < olo1 or wlo1 > ohi1 or whi2 < olo2 or wlo2 > ohi2):
                        has_overlap = True
                        break
                if not has_overlap:
                    new_pieces.append(other)
                    new_feat.append(pieces_feat[i_o])
                    continue
                okind, oidx = features[pieces_feat[i_o], 1], features[pieces_feat[i_o], 2]
                oms, ocs = _poly_planes(other, normal)
                other_parts = List.empty_list(_POLY_TYPE)
                other_parts.append(other)
                work_next = List.empty_list(_POLY_TYPE)
                for w in work:
                    wlo0, wlo1, wlo2, whi0, whi1, whi2 = _poly_bbox(w)
                    if whi0 < olo0 or wlo0 > ohi0 or whi1 < olo1 or wlo1 > ohi1 or whi2 < olo2 or wlo2 > ohi2:
                        work_next.append(w)
                        continue
                    overlap, buf0, buf1, dist_buf = _clip_all_buf(w, oms, ocs, buf0, buf1, dist_buf)
                    if len(overlap) < 3 or _poly_area(overlap) <= tol_sq:
                        work_next.append(w)
                        continue
                    center = np.zeros(3)
                    for i_v in range(len(overlap)):
                        center += overlap[i_v]
                    center /= len(overlap)
                    d_new = center - _closest_point(kind, idx, center, verts_b, faces_b, normals_b, edges_b)
                    d_old = center - _closest_point(okind, oidx, center, verts_b, faces_b, normals_b, edges_b)
                    l_new = np.sqrt(d_new @ d_new)
                    l_old = np.sqrt(d_old @ d_old)
                    if min(l_new, l_old) <= tol:
                        if l_new <= l_old:
                            to_new = overlap
                            to_old = overlap[:0]
                        else:
                            to_new = overlap[:0]
                            to_old = overlap
                    else:
                        grad = d_new / l_new - d_old / l_old
                        c = grad @ center - (l_new - l_old)
                        to_new = clip_plane(overlap, grad, c)
                        to_old = clip_plane(overlap, -grad, -c)
                    if len(to_new) >= 3:
                        ms, cs = _poly_planes(to_new, normal)
                        parts2 = List.empty_list(_POLY_TYPE)
                        for part in other_parts:
                            buf0, buf1, out_buf, dist_buf = _subtract_poly_buf(
                                part, ms, cs, parts2, buf0, buf1, out_buf, dist_buf
                            )
                        other_parts = parts2
                    if len(to_old) >= 3:
                        ms, cs = _poly_planes(to_old, normal)
                        buf0, buf1, out_buf, dist_buf = _subtract_poly_buf(
                            w, ms, cs, work_next, buf0, buf1, out_buf, dist_buf
                        )
                    else:
                        work_next.append(w)
                work = List.empty_list(_POLY_TYPE)
                for w in work_next:
                    if _poly_area(w) > tol_sq:
                        work.append(w)
                for s in other_parts:
                    if _poly_area(s) > tol_sq:
                        new_pieces.append(s)
                        new_feat.append(pieces_feat[i_o])
            for w in work:
                new_pieces.append(w)
                new_feat.append(i_feat)
            pieces = new_pieces
            pieces_feat = new_feat
        for i_piece in range(len(pieces)):
            out_polys.append(pieces[i_piece])
            out_feat.append(pieces_feat[i_piece])
        start = end
    return out_polys, out_feat


@nb.njit(cache=True)
def _clip_cone_one(poly, kind, idx, n_a, verts_b, normals_b, edges_b, cos_cone, sagitta):
    if kind == 0:
        if -(n_a @ normals_b[idx]) >= cos_cone:
            return poly
        return poly[:0]
    if kind == 1:
        u = verts_b[edges_b[idx, 0]]
        w = verts_b[edges_b[idx, 1]]
        d = (w - u) / np.sqrt((w - u) @ (w - u))
        pn = n_a - (n_a @ d) * d
        pn_norm = np.sqrt(pn @ pn)
        if pn_norm <= cos_cone:
            return poly[:0]
        alpha = np.arccos(cos_cone / pn_norm)
        a = -pn / pn_norm
        b = cross3(d, a)
        for sign in (1.0, -1.0):
            m = -np.sin(alpha) * a + sign * np.cos(alpha) * b
            if len(poly):
                poly = clip_plane(poly, m, m @ u)
        return poly
    v = verts_b[idx]
    height = n_a @ (v - poly[0])
    if height <= 0.0:
        return poly[:0]
    e1, e2 = orthogonals(n_a)
    p = v - height * n_a - poly[0]
    center = np.array([p @ e1, p @ e2])
    return clip_ellipse(poly, n_a, np.eye(2), center, 3.0 * height**2, sagitta)


@nb.njit(cache=True)
def _finalize_cells(
    out_polys,
    out_feat,
    features,
    normals_a,
    verts_b,
    faces_b,
    normals_b,
    edges_b,
    edges_inward_b,
    verts_inward_b,
    is_second,
    tol,
    min_len,
    cos_cone,
    sagitta,
):
    """Clip resolved footprint polygons to the 60-degree cone and compute gap end points and directions."""
    # Skip nearly antiparallel opposing normals to keep face-face cells well conditioned.
    antiparallel_eps = 1e-12
    polys = List.empty_list(_POLY_TYPE)
    ends_list = List.empty_list(_POLY_TYPE)
    dirs_list = List.empty_list(_POLY_TYPE)
    rows = List.empty_list(_INT_TYPE)
    tol_sq = tol * tol
    for i_poly in range(len(out_polys)):
        i_row = out_feat[i_poly]
        i_fa, kind, idx = features[i_row, 0], features[i_row, 1], features[i_row, 2]
        n_a = normals_a[i_fa]
        if kind == 0 and is_second and n_a @ normals_b[idx] < -1.0 + antiparallel_eps:
            continue
        poly = _clip_cone_one(out_polys[i_poly], kind, idx, n_a, verts_b, normals_b, edges_b, cos_cone, sagitta)
        if len(poly) < 3 or _poly_area(poly) <= tol_sq:
            continue
        n = len(poly)
        ends = np.empty((n, 3))
        dirs = np.empty((n, 3))
        scale = 0.0
        for i_v in range(n):
            for c in range(3):
                scale = max(scale, abs(poly[i_v, c]))
        longest = 0.0
        for i_v in range(n):
            q = _closest_point(kind, idx, poly[i_v], verts_b, faces_b, normals_b, edges_b)
            ends[i_v] = q
            gap = q - poly[i_v]
            length = np.sqrt(gap @ gap)
            longest = max(longest, length)
            if kind == 0:
                dirs[i_v] = -normals_b[idx]
            elif scale > 0.0 and length > _REL_LENGTH_EPS * scale:
                dirs[i_v] = gap / length
            elif kind == 1:
                dirs[i_v] = edges_inward_b[idx]
            else:
                dirs[i_v] = verts_inward_b[idx]
        if min_len > 0.0 and longest <= min_len:
            continue
        polys.append(poly)
        ends_list.append(ends)
        dirs_list.append(dirs)
        rows.append(i_row)
    n_cells = len(polys)
    offsets = np.empty(n_cells + 1, dtype=np.int64)
    offsets[0] = 0
    for i_c in range(n_cells):
        offsets[i_c + 1] = offsets[i_c] + len(polys[i_c])
    total_v = offsets[n_cells]
    flat_polys = np.empty((total_v, 3), dtype=np.float64)
    flat_ends = np.empty((total_v, 3), dtype=np.float64)
    flat_dirs = np.empty((total_v, 3), dtype=np.float64)
    rows_arr = np.empty(n_cells, dtype=np.int64)
    for i_c in range(n_cells):
        s, e = offsets[i_c], offsets[i_c + 1]
        flat_polys[s:e] = polys[i_c]
        flat_ends[s:e] = ends_list[i_c]
        flat_dirs[s:e] = dirs_list[i_c]
        rows_arr[i_c] = rows[i_c]
    return flat_polys, flat_ends, flat_dirs, offsets, rows_arr


def feature_closest(
    mesh_b: FusionMesh, kind: FeatureKind, idx: int, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return closest points on a feature of mesh B and unit directions pointing into B."""
    if kind == FeatureKind.FACE:
        n_b = mesh_b.faces_normal[idx]
        ends = points - np.outer(points @ n_b - n_b @ mesh_b.verts[mesh_b.faces[idx, 0]], n_b)
        return ends, np.broadcast_to(-n_b, points.shape)
    if kind == FeatureKind.EDGE:
        u, w = mesh_b.verts[mesh_b.edges[idx]]
        d = (w - u) / np.linalg.norm(w - u)
        ends = u + np.outer((points - u) @ d, d)
        fallback = mesh_b.edges_inward[idx]
    else:
        ends = np.broadcast_to(mesh_b.verts[idx], points.shape)
        fallback = mesh_b.verts_inward[idx]
    gap = ends - points
    length = np.linalg.norm(gap, axis=1)[:, None]
    scale = float(np.abs(points).max())
    is_nonzero = (scale > 0.0) & (length[:, 0] > _REL_LENGTH_EPS * scale)
    dirs = np.broadcast_to(fallback, points.shape).copy()
    dirs[is_nonzero] = gap[is_nonzero] / length[is_nonzero]
    return ends, dirs


def footprint_cells(
    mesh_a: FusionMesh,
    mesh_b: FusionMesh,
    max_gap: float,
    sagitta: float,
    flat_angle: float,
    is_second: bool,
    tol: float,
    min_len: float,
    contact_reach: float = 0.0,
    lo_a: np.ndarray | None = None,
    hi_a: np.ndarray | None = None,
    lo_b: np.ndarray | None = None,
    hi_b: np.ndarray | None = None,
    bvh_a: BoxBVH | None = None,
    bvh_b: BoxBVH | None = None,
) -> list[FootprintCell]:
    """Compute convex footprint cells on mesh A reaching features of mesh B within max_gap."""
    if lo_a is None or hi_a is None:
        tris_a = mesh_a.verts[mesh_a.faces]
        lo_a, hi_a = tris_a.min(axis=1), tris_a.max(axis=1)
    if lo_b is None or hi_b is None:
        tris_b = mesh_b.verts[mesh_b.faces]
        lo_b, hi_b = tris_b.min(axis=1), tris_b.max(axis=1)
    if bvh_a is None:
        bvh_a = build_bvh(lo_a, hi_a)
    if bvh_b is None:
        bvh_b = build_bvh(lo_b, hi_b)
    band = max(max_gap, contact_reach)
    pairs = overlapping_box_pairs(lo_a, hi_a, bvh_a, lo_b, hi_b, bvh_b, band, False)
    if not len(pairs):
        return []
    fa_col = np.repeat(pairs[:, 0], 7)
    fb = pairs[:, 1]
    kind_col = np.tile(np.array([0, 1, 1, 1, 2, 2, 2], dtype=np.int64), len(pairs))
    idx_col = np.column_stack((fb, mesh_b.faces_edge[fb], mesh_b.faces[fb])).reshape((-1,))
    features = unique_rows(np.column_stack((fa_col, kind_col, idx_col)))[0]
    is_near = _features_near_triangles(
        features,
        mesh_a.verts,
        mesh_a.faces,
        mesh_a.faces_normal,
        mesh_b.verts,
        mesh_b.faces,
        mesh_b.faces_normal,
        mesh_b.edges,
        mesh_b.edges_is_convex,
        mesh_b.edges_angle,
        mesh_b.verts_is_sharp,
        max_gap,
        flat_angle,
        contact_reach,
    )
    features = features[is_near]
    if not len(features):
        return []
    polys = _bridge_all(
        features,
        mesh_a.verts,
        mesh_a.faces,
        mesh_a.faces_normal,
        mesh_b.verts,
        mesh_b.faces,
        mesh_b.faces_normal,
        mesh_b.faces_edge,
        mesh_b.edges,
        mesh_b.edges_face,
        mesh_b.edges_is_convex,
        mesh_b.edges_angle,
        mesh_b.verts_is_sharp,
        mesh_b.verts_ring,
        mesh_b.verts_ring_start,
        max_gap,
        sagitta,
        flat_angle,
        contact_reach,
    )
    # Closest-feature Voronoi and cone cells tile the facing footprint so fills cover every gap segment.
    out_polys, out_feat = _resolve_cells(
        features, polys, mesh_a.faces_normal, mesh_b.verts, mesh_b.faces, mesh_b.faces_normal, mesh_b.edges, tol
    )
    flat_polys, flat_ends, flat_dirs, offsets, rows_arr = _finalize_cells(
        out_polys,
        out_feat,
        features,
        mesh_a.faces_normal,
        mesh_b.verts,
        mesh_b.faces,
        mesh_b.faces_normal,
        mesh_b.edges,
        mesh_b.edges_inward,
        mesh_b.verts_inward,
        is_second,
        tol,
        min_len,
        COS_CONE,
        sagitta,
    )
    feat_rows = features[rows_arr].tolist()
    off_list = offsets.tolist()
    return [
        FootprintCell(
            flat_polys[off_list[i] : off_list[i + 1]],
            flat_ends[off_list[i] : off_list[i + 1]],
            flat_dirs[off_list[i] : off_list[i + 1]],
            fr[0],
            FeatureKind(fr[1]),
            fr[2],
        )
        for i, fr in enumerate(feat_rows)
    ]
