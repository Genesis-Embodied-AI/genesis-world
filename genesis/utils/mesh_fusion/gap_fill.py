"""Gap-fill solid construction via planar-group convex hulls, sweeps, and box enclosures."""

import itertools

import igl
import numba as nb
import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree

from genesis.utils.misc import unique_rows

from .bvh import all_points_within_dist_bvh, overlapping_faces_bvh, winding_numbers
from .config import (
    BEND_DEPTH,
    ENCLOSURE_GRID_DIV,
    ENCLOSURE_PAD_REL,
    FILL_EMBED_REL,
    HULL_BBOX_PAD_REL,
    HULL_EXACT_MARGIN_REL,
    MAX_SPLIT,
    NOTCH_REL,
    PLANAR_COS_TOL,
    SHELL_REL,
    TOP_REL,
    TWIST_REL,
    UNDERFLOW_EPS,
    WELD_REL,
)
from .exact.intersections import intersect_triangle_pairs, triangle_intersection_candidates
from .exact.predicates import (
    integer_coordinates,
    intersection_defects,
    triangle_planes,
)
from .footprints import FusionMesh, feature_closest, footprint_cells
from .geometry import clip_plane
from .needles import _union_find_min_rep, is_closed_oriented_edges
from .prepare import PreparedMeshes
from .types import FeatureKind, FootprintCell, MeshPrecomp

_EMPTY_I64 = np.empty(0, dtype=np.int64)
# Cap per-cell box-enclosure fallback to stay within the 2 GB peak-memory budget on dense CAD meshes.
_MAX_ENCLOSURE_CELLS = 2000


def append_gap_fill_solids(prepared: PreparedMeshes, max_gap: float) -> bool:
    """Append solids that bridge the gaps between the prepared meshes, returning False if memory budget is exceeded."""
    infos, solids, depths, precomps, resolution, eps, sagitta, flat_angle = prepared
    grid = np.ldexp(1.0, int(np.floor(np.log2(resolution / ENCLOSURE_GRID_DIV))))
    embed = FILL_EMBED_REL * resolution
    pad = ENCLOSURE_PAD_REL * resolution
    eps64 = np.finfo(float).eps
    tiny64 = np.finfo(float).tiny
    n_enclosure_cells = 0
    for i_a, mesh_a in enumerate(infos):
        for i_b, mesh_b in enumerate(infos):
            if i_a == i_b or (mesh_a.lo > mesh_b.hi + max_gap).any() or (mesh_b.lo > mesh_a.hi + max_gap).any():
                continue
            cells = footprint_cells(
                mesh_a,
                mesh_b,
                max_gap,
                sagitta,
                flat_angle,
                is_second=i_a > i_b,
                tol=WELD_REL * resolution,
                min_len=eps,
                lo_a=precomps[i_a].lower,
                hi_a=precomps[i_a].upper,
                lo_b=precomps[i_b].lower,
                hi_b=precomps[i_b].upper,
                bvh_a=precomps[i_a].bvh,
                bvh_b=precomps[i_b].bvh,
            )
            if not cells:
                continue
            groups: list[list[FootprintCell]] = []
            group_normals: list[np.ndarray] = []
            for cell in cells:
                normal = mesh_a.faces_normal[cell.face_a_idx]
                for i_g, group_normal in enumerate(group_normals):
                    if float(normal @ group_normal) > PLANAR_COS_TOL:
                        groups[i_g].append(cell)
                        break
                else:
                    groups.append([cell])
                    group_normals.append(normal)
            fallback_cells: list[FootprintCell] = []
            for group in groups:
                pts = np.concatenate(
                    [np.concatenate((c.polygon - embed * c.directions, c.ends + embed * c.directions)) for c in group],
                    axis=0,
                )
                try:
                    hull = ConvexHull(pts)
                except QhullError:
                    fallback_cells.extend(group)
                    continue
                hull_verts = pts[hull.vertices]
                index = np.full(len(pts), -1, dtype=np.int64)
                index[hull.vertices] = np.arange(len(hull.vertices))
                hull_faces = index[hull.simplices]
                hull_normals, products = triangle_planes(hull_verts[hull_faces])
                error = 64.0 * eps64 * products + 64.0 * tiny64
                is_uncertain = np.all(np.abs(hull_normals) <= error, axis=1) | ~np.isfinite(hull_normals).all(axis=1)
                is_used_hull = False
                if not is_uncertain.any():
                    is_flip = np.einsum("ij,ij->i", hull_normals, hull.equations[:, :3]) < 0.0
                    hull_faces[is_flip] = hull_faces[is_flip][:, ::-1]
                    hull_normals[is_flip] = -hull_normals[is_flip]
                    if _is_safe_group_hull(
                        hull_verts,
                        hull_faces,
                        hull_normals,
                        group,
                        mesh_a,
                        mesh_b,
                        infos,
                        precomps,
                        i_a,
                        i_b,
                        max_gap,
                        resolution,
                    ):
                        solids.append((hull_verts, hull_faces))
                        is_used_hull = True
                if not is_used_hull:
                    fallback_cells.extend(group)
            if fallback_cells:
                sweep = build_sweep(
                    fallback_cells,
                    mesh_b,
                    depths[i_b],
                    SHELL_REL * eps,
                    WELD_REL * resolution,
                    TOP_REL * resolution,
                    NOTCH_REL * resolution,
                    TWIST_REL * resolution,
                    bvh_b=precomps[i_b].bvh,
                )
                if sweep is None:
                    continue
                sweep_verts, sweep_faces = sweep
                is_valid = is_closed_oriented_edges(sweep_faces)
                if is_valid:
                    pairs = triangle_intersection_candidates(sweep_verts[sweep_faces], np.arange(len(sweep_faces)))
                    if len(pairs):
                        is_valid = not intersection_defects(
                            intersect_triangle_pairs(sweep_verts, sweep_faces, pairs), sweep_faces
                        )
                if is_valid:
                    solids.append(sweep)
                else:
                    n_enclosure_cells += len(fallback_cells)
                    if n_enclosure_cells > _MAX_ENCLOSURE_CELLS:
                        return False
                    for cell in fallback_cells:
                        points = np.concatenate(
                            (cell.polygon - embed * cell.directions, cell.ends + embed * cell.directions)
                        )
                        solids.append(hull_mesh(box_enclosure(points, pad, grid)))
    return True


def exact_hull_mesh(points):
    """Construct a triangular convex hull with exact visibility predicates."""
    exact, _ = integer_coordinates(points)
    first = 0
    relative = exact - exact[first]
    second = int(np.argmax((relative * relative).sum(axis=1)))
    crosses = np.cross(np.broadcast_to(relative[second], relative.shape), relative)
    third = int(np.argmax((crosses * crosses).sum(axis=1)))
    fourth = int(np.argmax(abs(relative @ crosses[third])))
    seed = np.array([first, second, third, fourth])
    assert len(np.unique(seed)) == 4, "A hull must contain a nondegenerate tetrahedron."
    faces = seed[np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])]
    normals = np.cross(exact[faces[:, 1]] - exact[faces[:, 0]], exact[faces[:, 2]] - exact[faces[:, 0]])
    center = exact[seed].sum(axis=0)
    is_flip = (normals * (center - 4 * exact[faces[:, 0]])).sum(axis=1) > 0
    faces[is_flip] = faces[is_flip, ::-1]
    normals[is_flip] = -normals[is_flip]
    for point in range(len(points)):
        visible = (normals * (exact[point] - exact[faces[:, 0]])).sum(axis=1) > 0
        if not visible.any():
            continue
        edges = faces[visible][:, [[0, 1], [1, 2], [2, 0]]].reshape((-1, 2))
        _, indices, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
        assert np.all(counts <= 2), "A visible hull patch must have manifold edges."
        horizon = edges[indices[counts == 1]]
        added = np.column_stack((horizon, np.full(len(horizon), point)))
        added_normals = np.cross(exact[added[:, 1]] - exact[added[:, 0]], exact[added[:, 2]] - exact[added[:, 0]])
        # The initial tetrahedron stays strictly inside every expanded hull.
        assert np.all((added_normals * (center - 4 * exact[added[:, 0]])).sum(axis=1) < 0)
        faces = np.concatenate((faces[~visible], added))
        normals = np.concatenate((normals[~visible], added_normals))
    used, inverse = np.unique(faces, return_inverse=True)
    return points[used], inverse.reshape((-1, 3))


@nb.njit(cache=True)
def _exact_int64_containment(pts, hull_verts, f, p_idx, f_idx):
    """Exact int64 containment check when pts lie on a fine binary grid with small integer span.

    Returns 1 if all (p_idx, f_idx) dot products are <= 0, -1 if any is > 0, or 0 to fall back to big-ints.
    """
    n = len(pts)
    min_q = 1000000
    max_exp = -1000000
    for i_p in range(n):
        for i_axis in range(3):
            x = pts[i_p, i_axis]
            if x == 0.0:
                continue
            u = np.float64(x).view(np.uint64)
            exp_bits = np.int64((u >> np.uint64(52)) & np.uint64(0x7FF))
            if exp_bits == 0 or exp_bits == 0x7FF:
                return 0
            e = exp_bits - 1023
            max_exp = max(max_exp, e)
            mant = (u & np.uint64(0xFFFFFFFFFFFFF)) | np.uint64(0x10000000000000)
            tz = 0
            while (mant & np.uint64(1)) == np.uint64(0):
                mant >>= np.uint64(1)
                tz += 1
            q = e - 52 + tz
            min_q = min(min_q, q)
    if min_q == 1000000:
        return 1
    if max_exp - min_q > 52:
        return 0
    inv_s = np.ldexp(1.0, -min_q)
    if not np.isfinite(inv_s) or inv_s == 0.0:
        return 0
    raw = np.empty((n, 3), dtype=np.int64)
    lo_x = lo_y = lo_z = np.int64(9223372036854775807)
    hi_x = hi_y = hi_z = np.int64(-9223372036854775807)
    for i_p in range(n):
        qx = np.int64(np.rint(pts[i_p, 0] * inv_s))
        qy = np.int64(np.rint(pts[i_p, 1] * inv_s))
        qz = np.int64(np.rint(pts[i_p, 2] * inv_s))
        raw[i_p, 0] = qx
        raw[i_p, 1] = qy
        raw[i_p, 2] = qz
        lo_x = min(lo_x, qx)
        hi_x = max(hi_x, qx)
        lo_y = min(lo_y, qy)
        hi_y = max(hi_y, qy)
        lo_z = min(lo_z, qz)
        hi_z = max(hi_z, qz)
    span = max(hi_x - lo_x, max(hi_y - lo_y, hi_z - lo_z))
    # nx, ny, nz fit in signed int64 when 2 * span^2 < 2^63 (span <= 2e9), and base-2^30 dot product needs span <= 1e9.
    if span > 1000000000:
        return 0
    for i_p in range(n):
        raw[i_p, 0] -= lo_x
        raw[i_p, 1] -= lo_y
        raw[i_p, 2] -= lo_z
    if span <= 1100000:
        for m in range(len(p_idx)):
            pi = p_idx[m]
            fi = f_idx[m]
            a = hull_verts[f[fi, 0]]
            b = hull_verts[f[fi, 1]]
            c = hull_verts[f[fi, 2]]
            ax, ay, az = raw[a, 0], raw[a, 1], raw[a, 2]
            e1x, e1y, e1z = raw[b, 0] - ax, raw[b, 1] - ay, raw[b, 2] - az
            e2x, e2y, e2z = raw[c, 0] - ax, raw[c, 1] - ay, raw[c, 2] - az
            nx = e1y * e2z - e1z * e2y
            ny = e1z * e2x - e1x * e2z
            nz = e1x * e2y - e1y * e2x
            dot = (raw[pi, 0] - ax) * nx + (raw[pi, 1] - ay) * ny + (raw[pi, 2] - az) * nz
            if dot > 0:
                return -1
        return 1
    mask30 = np.int64(0x3FFFFFFF)
    for m in range(len(p_idx)):
        pi = p_idx[m]
        fi = f_idx[m]
        a = hull_verts[f[fi, 0]]
        b = hull_verts[f[fi, 1]]
        c = hull_verts[f[fi, 2]]
        ax, ay, az = raw[a, 0], raw[a, 1], raw[a, 2]
        e1x, e1y, e1z = raw[b, 0] - ax, raw[b, 1] - ay, raw[b, 2] - az
        e2x, e2y, e2z = raw[c, 0] - ax, raw[c, 1] - ay, raw[c, 2] - az
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x
        dx = raw[pi, 0] - ax
        dy = raw[pi, 1] - ay
        dz = raw[pi, 2] - az
        # Exact base-2^30 signed dot product: each term has |n| <= 2*10^18, |d| <= 10^9.
        sum_hi = np.int64(0)
        sum_lo = np.int64(0)
        for t in range(3):
            nv = nx if t == 0 else (ny if t == 1 else nz)
            dv = dx if t == 0 else (dy if t == 1 else dz)
            if nv == 0 or dv == 0:
                continue
            neg = (nv < 0) != (dv < 0)
            an = -nv if nv < 0 else nv
            ad = -dv if dv < 0 else dv
            p_lo = (an & mask30) * ad
            p_hi = (an >> np.int64(30)) * ad + (p_lo >> np.int64(30))
            p_lo = p_lo & mask30
            if neg:
                sum_hi -= p_hi
                sum_lo -= p_lo
            else:
                sum_hi += p_hi
                sum_lo += p_lo
        carry = sum_lo >> np.int64(30)
        sum_hi += carry
        sum_lo -= carry << np.int64(30)
        if sum_hi > 0 or (sum_hi == 0 and sum_lo > 0):
            return -1
    return 1


def hull_mesh(pts):
    """Return an outward-oriented triangle mesh of the convex hull of points."""
    try:
        hull = ConvexHull(pts)
    except QhullError:
        return exact_hull_mesh(pts)
    verts = pts[hull.vertices]
    index = np.full(len(pts), -1)
    index[hull.vertices] = np.arange(len(hull.vertices))
    faces = index[hull.simplices]
    normals, products = triangle_planes(verts[faces])
    error = 64 * np.finfo(float).eps * products + 64 * np.finfo(float).tiny
    is_uncertain = np.all(abs(normals) <= error, axis=1) | ~np.isfinite(normals).all(axis=1)
    is_flip = np.einsum("ij,ij->i", normals, hull.equations[:, :3]) < 0.0
    if is_uncertain.any():
        exact, _ = integer_coordinates(verts)
        exact_normals = np.cross(
            exact[faces[is_uncertain, 1]] - exact[faces[is_uncertain, 0]],
            exact[faces[is_uncertain, 2]] - exact[faces[is_uncertain, 0]],
        )
        # Qhull can triangulate a near-planar facet through collinear vertices.
        # An exact rebuild preserves the hull without deleting a boundary face.
        if np.any(np.all(exact_normals == 0, axis=1)):
            return exact_hull_mesh(pts)
        center = exact.sum(axis=0) - len(verts) * exact[faces[is_uncertain, 0]]
        orientation = (exact_normals * center).sum(axis=1)
        assert np.all(orientation != 0), "A hull facet cannot contain its interior centroid."
        is_flip[is_uncertain] = orientation > 0
    faces[is_flip] = faces[is_flip][:, ::-1]
    normals[is_flip] = -normals[is_flip]
    # Chunked float64 certified containment pre-check: bounds temporary memory on large point sets while
    # verifying exact dot products only where float64 dot + conservative rounding bound could be positive.
    eps64 = np.finfo(float).eps
    tiny64 = np.finfo(float).tiny
    offsets = np.einsum("ij,ij->i", verts[faces[:, 0]], normals)
    abs_v1 = np.abs(verts[faces[:, 0]])
    abs_n = np.abs(normals)
    v1_n_sum = (abs_v1 * abs_n).sum(axis=1)
    v1_err_sum = (abs_v1 * error).sum(axis=1)
    fv_orig = hull.vertices[faces]
    col_idx = np.arange(len(faces))
    n_pts = len(pts)
    chunk_size = max(1, 262144 // max(len(faces), 1))
    p_chunks = []
    f_chunks = []
    for p_start in range(0, n_pts, chunk_size):
        p_end = min(p_start + chunk_size, n_pts)
        pts_chunk = pts[p_start:p_end]
        abs_chunk = np.abs(pts_chunk)
        dots = pts_chunk @ normals.T - offsets[None, :]
        dot_err = 64.0 * eps64 * (abs_chunk @ abs_n.T + v1_n_sum[None, :])
        normal_err = abs_chunk @ error.T + v1_err_sum[None, :]
        bound = dot_err + normal_err + 64.0 * tiny64
        is_susp = (dots + bound > 0.0) | ~np.isfinite(dots) | ~np.isfinite(bound)
        for k in range(3):
            in_chunk = (fv_orig[:, k] >= p_start) & (fv_orig[:, k] < p_end)
            if in_chunk.any():
                is_susp[fv_orig[in_chunk, k] - p_start, col_idx[in_chunk]] = False
        pi, fi = np.nonzero(is_susp)
        if len(pi):
            p_chunks.append(pi + p_start)
            f_chunks.append(fi)
    p_idx = np.concatenate(p_chunks) if p_chunks else _EMPTY_I64
    f_idx = np.concatenate(f_chunks) if f_chunks else _EMPTY_I64
    if len(p_idx):
        status = _exact_int64_containment(pts, hull.vertices, faces, p_idx, f_idx)
        # Qhull dropped an extreme point outside a facet: rebuild with exact visibility hull
        if status < 0:
            return exact_hull_mesh(pts)
        # Coordinates exceeded the base-2^30 int64 span: verify containment with Python big-int arithmetic
        if status == 0:
            exact, _ = integer_coordinates(pts)
            hull_points = exact[hull.vertices]
            uniq_f_idx = np.unique(f_idx)
            cand_faces = faces[uniq_f_idx]
            cand_normals = np.cross(
                hull_points[cand_faces[:, 1]] - hull_points[cand_faces[:, 0]],
                hull_points[cand_faces[:, 2]] - hull_points[cand_faces[:, 0]],
            )
            f_pos = np.searchsorted(uniq_f_idx, f_idx)
            for i_p, i_f, i_pos in zip(p_idx.tolist(), f_idx.tolist(), f_pos.tolist()):
                anchor = hull_points[faces[i_f, 0]]
                nrm = cand_normals[i_pos]
                pt = exact[i_p]
                if (pt[0] - anchor[0]) * nrm[0] + (pt[1] - anchor[1]) * nrm[1] + (pt[2] - anchor[2]) * nrm[2] > 0:
                    return exact_hull_mesh(pts)
    return verts, faces


def box_enclosure(points, margin, grid):
    """Enclose each point and its axis margins with eight binary-grid corners.

    The hull of the result contains the hull of the points expanded by a box of
    half-width margin. Each generated corner is within sqrt(3)*(margin+2.5*grid)
    of its source point. The grid must be a positive finite power of two.
    Coordinates that cannot preserve exact grid arithmetic raise ValueError.
    """
    if not np.isfinite(grid) or grid <= 0 or np.frexp(grid)[0] != 0.5:
        raise ValueError("The enclosure grid must be a finite positive power of two.")
    if not np.isfinite(margin) or margin < 0 or not np.isfinite(points).all():
        raise ValueError("Enclosure points and a nonnegative margin must be finite.")
    with np.errstate(over="ignore", invalid="ignore"):
        radius = np.ceil(margin / grid) + 1
        scaled = points / grid
    if not np.isfinite(radius) or radius >= 2**52 or not np.isfinite(scaled).all():
        raise ValueError("The enclosure exceeds exact binary-grid range.")
    rounded = np.rint(scaled)
    if np.any(np.abs(rounded) > 2**52 - radius):
        raise ValueError("The enclosure exceeds exact binary-grid range.")
    # Integer additions are exact within this range. Power-of-two scaling keeps
    # the grid coordinates exact, including when the result is subnormal.
    signs = 2 * ((np.arange(8)[:, None] >> np.arange(3)) & 1) - 1
    with np.errstate(over="ignore", invalid="ignore"):
        corners = (rounded[:, None] + radius * signs[None]) * grid
    if not np.isfinite(corners).all():
        raise ValueError("The enclosure exceeds finite float coordinates.")
    return np.unique(corners.reshape((-1, 3)), axis=0)


@nb.njit(cache=True)
def _exact_tri_hits_hull(cand_idx, verts, faces, faces_normal, hull_verts, unit_normals, d_minus, tol):
    """Return whether any candidate mesh triangle intersects the shrunk convex hull."""
    n_planes = len(unit_normals)
    n_hull_verts = len(hull_verts)
    tri_buf = np.empty((3, 3), dtype=np.float64)
    for i_cand in range(len(cand_idx)):
        i_f = cand_idx[i_cand]
        v1 = verts[faces[i_f, 0]]
        v2 = verts[faces[i_f, 1]]
        v3 = verts[faces[i_f, 2]]
        is_separated = False
        for i_p in range(n_planes):
            nx, ny, nz = unit_normals[i_p, 0], unit_normals[i_p, 1], unit_normals[i_p, 2]
            dm = d_minus[i_p]
            if (
                v1[0] * nx + v1[1] * ny + v1[2] * nz > dm
                and v2[0] * nx + v2[1] * ny + v2[2] * nz > dm
                and v3[0] * nx + v3[1] * ny + v3[2] * nz > dm
            ):
                is_separated = True
                break
        if is_separated:
            continue
        tnx, tny, tnz = faces_normal[i_f, 0], faces_normal[i_f, 1], faces_normal[i_f, 2]
        td = v1[0] * tnx + v1[1] * tny + v1[2] * tnz
        is_all_pos = True
        is_all_neg = True
        for i_hv in range(n_hull_verts):
            val = hull_verts[i_hv, 0] * tnx + hull_verts[i_hv, 1] * tny + hull_verts[i_hv, 2] * tnz - td
            if val < -tol:
                is_all_pos = False
            if val > tol:
                is_all_neg = False
            if not is_all_pos and not is_all_neg:
                break
        if is_all_pos or is_all_neg:
            continue
        tri_buf[0, 0] = v1[0]
        tri_buf[0, 1] = v1[1]
        tri_buf[0, 2] = v1[2]
        tri_buf[1, 0] = v2[0]
        tri_buf[1, 1] = v2[1]
        tri_buf[1, 2] = v2[2]
        tri_buf[2, 0] = v3[0]
        tri_buf[2, 1] = v3[1]
        tri_buf[2, 2] = v3[2]
        poly = tri_buf
        for i_p in range(n_planes):
            poly = clip_plane(poly, unit_normals[i_p], d_minus[i_p])
            if len(poly) == 0:
                break
        if len(poly) > 0:
            return True
    return False


def build_sweep(
    cells: list,
    mesh_b: FusionMesh,
    depth_b: np.ndarray,
    shell: float,
    weld_tol: float,
    top_tol: float,
    notch_tol: float,
    twist_tol: float,
    bvh_b=None,
):
    """Closed mesh swept by the gap segments starting on the footprint cells.

    The cells are welded: vertices closer than 'weld_tol' merge, and a vertex lying on the edge of another cell splits
    it. Each cell gives a closed prism over its welded corners, from p - shell * u inside A to the far end q of the
    segment toward its own feature of B, stopped short of B. Neighboring cells whose far ends at a shared corner lie
    within 'top_tol' share that top vertex, so their walls cancel. Elsewhere the walls diverge from a shared bottom edge
    buried in A. Cells still overlapping after welding only add to the winding number: the sum is always closed.
    'depth_b' is the depth of the offset of B over each of its faces, which a top stays within.
    """
    points = np.concatenate([cell.polygon for cell in cells])
    ends = np.concatenate([cell.ends for cell in cells])
    dirs = np.concatenate([cell.directions for cell in cells])
    starts = np.cumsum([0] + [len(cell.polygon) for cell in cells])
    pairs = cKDTree(points).query_pairs(weld_tol, output_type="ndarray")
    n_points = len(points)
    if len(pairs):
        points_rep = _union_find_min_rep(n_points, pairs[:, 0], pairs[:, 1])
    else:
        points_rep = np.arange(n_points, dtype=np.int64)
    unique_reps = np.unique(points_rep)
    tree = cKDTree(points[unique_reps])
    # Bottom vertices are the welded points, then one per cell centroid. Top vertices start as a copy of them.
    bottoms, bottoms_dir = [points], [dirs]
    tops, tops_dir = [ends], [dirs]
    n_bottoms = n_tops = n_points
    own_tops = {}
    rings = []
    cell_idx = []
    edge_a_list = []
    edge_b_list = []
    for i_c in range(len(cells)):
        ids = points_rep[starts[i_c] : starts[i_c + 1]]
        if len(ids) > 1:
            ids = ids[ids != np.concatenate((ids[-1:], ids[:-1]))]
        if len(ids) < 3:
            continue
        cell_idx.append((i_c, ids))
        edge_a_list.append(ids)
        edge_b_list.append(np.concatenate((ids[1:], ids[:1])))
    if not cell_idx:
        return None
    all_ea = np.concatenate(edge_a_list)
    all_eb = np.concatenate(edge_b_list)
    all_seg = points[all_eb] - points[all_ea]
    all_len_sq = np.einsum("ij,ij->i", all_seg, all_seg)
    all_mid = 0.5 * (points[all_ea] + points[all_eb])
    all_rad = 0.5 * np.sqrt(all_len_sq) + weld_tol
    all_near = tree.query_ball_point(all_mid, all_rad)
    edge_cursor = 0
    for i_c, ids in cell_idx:
        c = cells[i_c]
        poly, q, u, kind, idx = c.polygon, c.ends, c.directions, c.feature_kind, c.feature_idx
        ring = []
        for i_v_ in range(len(ids)):
            a, b = int(all_ea[edge_cursor]), int(all_eb[edge_cursor])
            ring.append(a)
            nbrs = all_near[edge_cursor]
            if len(nbrs) > 2:
                near = unique_reps[nbrs]
                near = near[(near != a) & (near != b)]
                if len(near):
                    seg = all_seg[edge_cursor]
                    t = (points[near] - points[a]) @ seg / all_len_sq[edge_cursor]
                    dist = np.linalg.norm(points[a] + t[:, None] * seg - points[near], axis=1)
                    is_on = (t > 0.0) & (t < 1.0) & (dist < weld_tol)
                    if is_on.any():
                        ring.extend(near[is_on][np.argsort(t[is_on])])
            edge_cursor += 1
        ring = np.array(ring, dtype=np.int64)
        ring_q, ring_u = feature_closest(mesh_b, kind, idx, points[ring])
        # A shared end outward of the own feature, as across a valley of B, would lift the top out of the offset of B.
        is_lifted = np.einsum("ij,ij->i", ends[ring] - ring_q, ring_u) < -weld_tol
        is_own = is_lifted | (np.linalg.norm(ring_q - ends[ring], axis=1) > top_tol)
        ring_top = ring.copy()
        for i_t in np.flatnonzero(is_own):
            # Cells of one feature compute the same far end at a shared corner: they share its vertex.
            key = (int(ring[i_t]), kind, int(idx))
            if key not in own_tops:
                own_tops[key] = n_tops
                tops.append(ring_q[i_t][None])
                tops_dir.append(ring_u[i_t][None])
                n_tops += 1
            ring_top[i_t] = own_tops[key]
        rings.append((i_c, ring, ring_top, np.where(is_own[:, None], ring_q, ends[ring])))
    if not rings:
        return None
    e_a = np.concatenate([ring for _, ring, _, _ in rings])
    e_b = np.concatenate([np.concatenate((ring[1:], ring[:1])) for _, ring, _, _ in rings])
    e_lo = np.minimum(e_a, e_b)
    e_hi = np.maximum(e_a, e_b)
    e_stride = max(n_points, 1)
    e_keys = e_lo * e_stride + e_hi
    e_u, e_cnt = np.unique(e_keys, return_counts=True)
    e_solo = e_u[e_cnt == 1]
    edges_alone = {(int(k // e_stride), int(k % e_stride)) for k in e_solo}
    tris_bottom, tris_top, walls_key = [], [], []
    for i_c, ring, ring_top, ring_tq in rings:
        c = cells[i_c]
        poly, u, kind, idx = c.polygon, c.directions, c.feature_kind, c.feature_idx
        # The wall over an edge of the sweep boundary is a twisted quad, which the fan around its center cuts into by up
        # to a quarter of the twist: the edge splits until the twist of each piece stays below 'twist_tol'.
        ring_new, ring_top_new = [], []
        for i_r in range(len(ring)):
            a, b, ta, tb = ring[i_r], ring[(i_r + 1) % len(ring)], ring_tq[i_r], ring_tq[(i_r + 1) % len(ring)]
            ring_new.append(a)
            ring_top_new.append(ring_top[i_r])
            if (min(a, b), max(a, b)) not in edges_alone:
                continue
            u_x, u_y, u_z = tb[0] - points[a, 0], tb[1] - points[a, 1], tb[2] - points[a, 2]
            v_x, v_y, v_z = ta[0] - points[b, 0], ta[1] - points[b, 1], ta[2] - points[b, 2]
            nx, ny, nz = u_y * v_z - u_z * v_y, u_z * v_x - u_x * v_z, u_x * v_y - u_y * v_x
            norm = float(np.sqrt(nx * nx + ny * ny + nz * nz))
            if norm > 0.0:
                dx = points[a, 0] - points[b, 0] - ta[0] + tb[0]
                dy = points[a, 1] - points[b, 1] - ta[1] + tb[1]
                dz = points[a, 2] - points[b, 2] - ta[2] + tb[2]
                twist = abs(dx * nx + dy * ny + dz * nz) / norm
            else:
                twist = 0.0
            n_split = min(int(np.ceil(twist / twist_tol)), MAX_SPLIT)
            if n_split < 2:
                continue
            split = points[a] + (np.arange(1, n_split) / n_split)[:, None] * (points[b] - points[a])
            split_q, split_u = feature_closest(mesh_b, kind, idx, split)
            bottoms += [split]
            bottoms_dir += [split_u]
            tops += [split_q]
            tops_dir += [split_u]
            ring_new += list(range(n_bottoms, n_bottoms + n_split - 1))
            ring_top_new += list(range(n_tops, n_tops + n_split - 1))
            n_bottoms += n_split - 1
            n_tops += n_split - 1
        ring, ring_top = np.array(ring_new), np.array(ring_top_new)
        ring_next = np.concatenate((ring[1:], ring[:1]))
        ring_top_next = np.concatenate((ring_top[1:], ring_top[:1]))
        if len(ring) == 3:
            tris_bottom.append(np.array([[ring[0], ring[2], ring[1]]], dtype=np.int64))
            tris_top.append(np.array([[ring_top[0], ring_top[1], ring_top[2]]], dtype=np.int64))
        else:
            center_q, center_u = feature_closest(mesh_b, kind, idx, poly.mean(axis=0)[None])
            mean = u.mean(axis=0)
            bottoms.append(poly.mean(axis=0)[None])
            bottoms_dir.append((mean / np.linalg.norm(mean))[None])
            tops.append(center_q)
            tops_dir.append(center_u)
            tris_bottom.append(np.stack([np.full(len(ring), n_bottoms), ring_next, ring], axis=1))
            tris_top.append(np.stack([np.full(len(ring), n_tops), ring_top, ring_top_next], axis=1))
            n_bottoms += 1
            n_tops += 1
        walls_key.append(np.stack([ring, ring_next, ring_top, ring_top_next], axis=1))
    if not tris_bottom:
        return None
    bottoms, bottoms_dir = np.concatenate(bottoms), np.concatenate(bottoms_dir)
    tops, tops_dir = np.concatenate(tops), np.concatenate(tops_dir)
    walls_key = np.concatenate(walls_key)
    o = len(bottoms)
    # An edge run once each way by two cells gets no wall: the notch between their walls lies above no face of A and
    # within 'max_gap' of both meshes, so it is filled by joining their tops, closed by a triangle at each end. The end
    # triangles of consecutive edges cancel below.
    edges_key = np.minimum(walls_key[:, 0], walls_key[:, 1]) * o + np.maximum(walls_key[:, 0], walls_key[:, 1])
    order = np.lexsort((walls_key[:, 0] > walls_key[:, 1], edges_key))
    keys_sorted = edges_key[order]
    starts_run = np.flatnonzero(np.r_[True, keys_sorted[1:] != keys_sorted[:-1]])
    counts = np.diff(np.r_[starts_run, len(order)])
    is_pair = counts == 2
    first, second = order[starts_run[is_pair]], order[starts_run[is_pair] + 1]
    is_opposite = walls_key[first, 0] == walls_key[second, 1]
    # A wide notch is free space, where another mesh may lie: only a notch thin enough to read as a slit is filled.
    sep_a = np.linalg.norm(tops[walls_key[first, 2]] - tops[walls_key[second, 3]], axis=1)
    sep_b = np.linalg.norm(tops[walls_key[first, 3]] - tops[walls_key[second, 2]], axis=1)
    is_opposite &= np.maximum(sep_a, sep_b) <= notch_tol
    fwd, bwd = walls_key[first[is_opposite]], walls_key[second[is_opposite]]
    is_filled = np.zeros(len(walls_key), dtype=bool)
    is_filled[first[is_opposite]] = True
    is_filled[second[is_opposite]] = True
    walls = walls_key[~is_filled]
    tris_bottom, tris_top = np.concatenate(tris_bottom), np.concatenate(tris_top)
    # Segments converging on an edge or a vertex of B would cross there: the sweep stops short of B, inside its offset.
    gap = np.linalg.norm(tops - np.concatenate([points, np.zeros((len(tops) - n_points, 3))]), axis=1)
    gap[n_points:] = np.inf
    # A clamped mitre leaves the offset of B shallower than 'shell' near a sharp vertex, where a top stops shallower.
    tree_b = igl.AABB()
    tree_b.init(mesh_b.verts, mesh_b.faces)
    _, tops_face, _ = tree_b.squared_distance(mesh_b.verts, mesh_b.faces, tops)
    pull = np.minimum(np.minimum(shell, 0.5 * gap), 0.5 * depth_b[tops_face])
    verts = np.concatenate([bottoms - shell * bottoms_dir, tops - pull[:, None] * tops_dir])
    a, b, ta_x, tb_x = fwd.T
    ta_x, tb_x, ta_y, tb_y = ta_x + o, tb_x + o, bwd[:, 3] + o, bwd[:, 2] + o
    # The tops joined across a notch lie on two features of B: across a valley, the chord between them leaves the offset
    # of B. Each chord bends at points pushed back into B until no midpoint lies farther than 'shell' outside B. Notches
    # sharing a chord share its bends, so that their end triangles cancel.
    # The notches around a corner close with a cone of end triangles over the chords between its tops. Collinear tops
    # make that cone flat, and its triangles cancel only if the chords share their vertices: a chord passing within
    # 'top_tol' of another top of its corner runs through it, before the bends pull the chords together.
    corners_tops = {}
    for v_c, p, q in zip(np.r_[a, b], np.r_[ta_x, tb_x], np.r_[ta_y, tb_y]):
        corners_tops.setdefault(v_c, set()).update((p, q))
    routes = {}
    for v_c, p, q in zip(np.r_[a, b], np.r_[ta_x, tb_x], np.r_[ta_y, tb_y]):
        key = (min(p, q), max(p, q))
        if key in routes or p == q:
            continue
        others = np.array(sorted(corners_tops[v_c] - {p, q}), dtype=np.int64)
        seg = verts[key[1]] - verts[key[0]]
        seg_sq = float(seg @ seg)
        if seg_sq <= 0.0:
            routes[key] = [key[0], key[1]]
            continue
        t = (verts[others] - verts[key[0]]) @ seg / seg_sq
        dist = np.linalg.norm(verts[key[0]] + t[:, None] * seg - verts[others], axis=1)
        is_on = (t > 0.0) & (t < 1.0) & (dist < top_tol)
        routes[key] = [key[0], *others[is_on][np.argsort(t[is_on])], key[1]]
    chords = {}
    chord_keys = []
    chord_seen = set()
    for route in routes.values():
        for p, q in itertools.pairwise(route):
            key = (min(p, q), max(p, q))
            if key not in chord_seen:
                chord_seen.add(key)
                chord_keys.append(key)
    if chord_keys:
        c_lines = [[verts[k[0]], verts[k[1]]] for k in chord_keys]
        c_pending = [[(0, 1)] for _ in chord_keys]
        c_done = [[] for _ in chord_keys]
        shell_sq = shell * shell
        for _ in range(BEND_DEPTH):
            flat_ci = []
            flat_ij = []
            mids_list = []
            for ci, pend in enumerate(c_pending):
                if not pend:
                    continue
                line = c_lines[ci]
                for i_p1, i_p2 in pend:
                    flat_ci.append(ci)
                    flat_ij.append((i_p1, i_p2))
                    mids_list.append(0.5 * (line[i_p1] + line[i_p2]))
            if not mids_list:
                break
            mids = np.array(mids_list, dtype=np.float64)
            dist_sq, _, closest = tree_b.squared_distance(mesh_b.verts, mesh_b.faces, mids)
            far_idx = np.flatnonzero(dist_sq > shell_sq)
            is_out = np.zeros(len(mids), dtype=bool)
            if len(far_idx):
                is_out[far_idx] = (
                    winding_numbers(mesh_b.verts, mesh_b.faces, mids[far_idx], bvh=bvh_b, assume_closed=True) < 0.5
                )
            c_pending = [[] for _ in chord_keys]
            for ci, (i, j), mid, c_pt, d_sq, out in zip(flat_ci, flat_ij, mids, closest, dist_sq, is_out):
                if not out or d_sq <= shell_sq:
                    continue
                line = c_lines[ci]
                line.append(c_pt + shell * (c_pt - mid) / np.sqrt(d_sq))
                nid = len(line) - 1
                c_pending[ci].append((i, nid))
                c_pending[ci].append((nid, j))
                c_done[ci].append((i, j, nid))
        extra_verts = []
        v_cursor = len(verts)
        for ci, key in enumerate(chord_keys):
            line = c_lines[ci]
            order, children = [0, 1], {(i, j): k for i, j, k in c_done[ci]}
            k = 0
            while k < len(order) - 1:
                child = children.get((order[k], order[k + 1]))
                if child is None:
                    k += 1
                else:
                    order.insert(k + 1, child)
            n_mid = len(order) - 2
            ids = [key[0], *range(v_cursor, v_cursor + n_mid), key[1]]
            if n_mid:
                extra_verts.extend(line[i] for i in order[1:-1])
                v_cursor += n_mid
            chords[key] = ids
        if extra_verts:
            verts = np.concatenate([verts, np.array(extra_verts, dtype=np.float64).reshape(-1, 3)])
    lines = {}
    for key, route in routes.items():
        line = [key[0]]
        for p, q in itertools.pairwise(route):
            chord = chords[(min(p, q), max(p, q))]
            line += (chord if chord[0] == p else chord[::-1])[1:]
        lines[key] = line
    fills = []
    for v_a, v_b, p_x, p_y, q_x, q_y in zip(a, b, ta_x, ta_y, tb_x, tb_y):
        line_a = lines.get((min(p_x, p_y), max(p_x, p_y)), [p_x, p_y])
        line_a = line_a if line_a[0] == p_x else line_a[::-1]
        line_b = lines.get((min(q_x, q_y), max(q_x, q_y)), [q_x, q_y])
        line_b = line_b if line_b[0] == q_x else line_b[::-1]
        fills += [(v_a, line_a[i_seg + 1], line_a[i_seg]) for i_seg in range(len(line_a) - 1)]
        fills += [(v_b, line_b[i_seg], line_b[i_seg + 1]) for i_seg in range(len(line_b) - 1)]
        # Zip the two bent chords into a strip, advancing along the one whose next point comes first.
        i = j = 0
        while i < len(line_a) - 1 or j < len(line_b) - 1:
            is_a = j == len(line_b) - 1 or (
                i < len(line_a) - 1 and (i + 1) / (len(line_a) - 1) <= (j + 1) / (len(line_b) - 1)
            )
            if is_a:
                fills.append((line_b[j], line_a[i], line_a[i + 1]))
                i += 1
            else:
                fills.append((line_b[j], line_a[i], line_b[j + 1]))
                j += 1
    fills = np.array(fills, dtype=np.int64).reshape(-1, 3)
    # The tops of an edge or vertex cell lie within 'shell' of B, so a wall split along a diagonal has a triangle
    # holding two tops and one corner: it lies in the plane through that corner and the feature, as does the wall of a
    # cell side along a bisector, and the two fold onto each other. A fan around the center of the wall has no such
    # triangle. A wall and its reverse share the center, so that they still cancel.
    if len(walls):
        is_fwd = walls[:, 0] < walls[:, 1]
        canon = np.where(is_fwd[:, None], walls, walls[:, [1, 0, 3, 2]])
        w_keys, _, w_inv, _ = unique_rows(canon)
        w_net = np.zeros(len(w_keys), dtype=np.int64)
        np.add.at(w_net, w_inv, np.where(is_fwd, 1, -1))
        walls = np.concatenate(
            [
                np.repeat(w_keys, np.maximum(w_net, 0), axis=0),
                np.repeat(w_keys[:, [1, 0, 3, 2]], np.maximum(-w_net, 0), axis=0),
            ]
        )
    if len(walls):
        a, b, ta, tb = walls[:, 0], walls[:, 1], walls[:, 2] + o, walls[:, 3] + o
        va, vb, vta, vtb = verts[a], verts[b], verts[ta], verts[tb]
        d1, d2, d3 = vb - va, vtb - va, vta - va
        vol_f = np.einsum("ij,ij->i", np.cross(d1, d2), d3)
        mag = np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1) * np.linalg.norm(d3, axis=1)
        use_tb = vol_f <= 0.0
        # Use exact arithmetic when roundoff can change the signed-volume test.
        vol_filter_eps = 1e-12
        uncertain = np.abs(vol_f) <= vol_filter_eps * mag + UNDERFLOW_EPS
        if uncertain.any():
            u_idx = np.flatnonzero(uncertain)
            u_verts = np.unique(np.concatenate([a[u_idx], b[u_idx], ta[u_idx], tb[u_idx]]))
            exact, _ = integer_coordinates(verts[u_verts])
            ia = np.searchsorted(u_verts, a[u_idx])
            ib = np.searchsorted(u_verts, b[u_idx])
            ita = np.searchsorted(u_verts, ta[u_idx])
            itb = np.searchsorted(u_verts, tb[u_idx])
            vol_e = (np.cross(exact[ib] - exact[ia], exact[itb] - exact[ia]) * (exact[ita] - exact[ia])).sum(axis=1)
            use_tb[u_idx] = vol_e <= 0
        first = np.stack([a, b, np.where(use_tb, tb, ta)], axis=1)
        second = np.stack([np.where(use_tb, tb, b), np.where(use_tb, ta, tb), np.where(use_tb, a, ta)], axis=1)
        faces = np.concatenate([tris_bottom, tris_top + o, first, second, fills])
    else:
        faces = np.concatenate([tris_bottom, tris_top + o, fills])
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    # Opposite-orientation internal wall triangles between adjacent cells cancel out to leave a closed shell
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
    used = np.unique(faces)
    remap = np.full(len(verts), -1)
    remap[used] = np.arange(len(used))
    return verts[used], remap[faces]


def _is_safe_group_hull(
    hull_verts: np.ndarray,
    hull_faces: np.ndarray,
    hull_normals: np.ndarray,
    group_cells: list[FootprintCell],
    mesh_a: FusionMesh,
    mesh_b: FusionMesh,
    infos: list[FusionMesh],
    precomps: list[MeshPrecomp],
    idx_a: int,
    idx_b: int,
    max_gap: float,
    resolution: float,
) -> bool:
    """Certify that a planar-group convex hull stays within the gap limit without intruding on other surfaces."""
    normal_lens = np.linalg.norm(hull_normals, axis=1)
    # Reject hulls with degenerate sliver facets at the squared weld scale
    hull_normal_eps = (WELD_REL * resolution) ** 2
    if np.any(normal_lens <= hull_normal_eps):
        return False
    unit_normals = hull_normals / normal_lens[:, None]
    offsets = np.einsum("ij,ij->i", hull_verts[hull_faces[:, 0]], unit_normals)
    exact_margin = HULL_EXACT_MARGIN_REL * resolution
    bbox_pad = HULL_BBOX_PAD_REL * resolution
    d_minus = offsets - exact_margin
    hull_lo = hull_verts.min(axis=0) - bbox_pad
    hull_hi = hull_verts.max(axis=0) + bbox_pad
    normal_a = mesh_a.faces_normal[group_cells[0].face_a_idx]
    # Reject hulls whose projection onto normal_a exceeds the footprint cells (bridges a concave notch or channel).
    hull_proj_area = float(0.5 * np.maximum(hull_normals @ normal_a, 0.0).sum())
    cells_proj_area = 0.0
    cells_perim = 0.0
    for cell in group_cells:
        poly = cell.polygon
        rel_p = poly[1:] - poly[0]
        cells_proj_area += abs(float(0.5 * np.sum(np.cross(rel_p[:-1], rel_p[1:]) @ normal_a)))
        cells_perim += float(np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=1).sum())
    if hull_proj_area > cells_proj_area + max_gap * cells_perim:
        return False
    tris = hull_verts[hull_faces]
    sample_pts = np.concatenate((tris.mean(axis=1), (0.5 * (tris + np.roll(tris, -1, axis=1))).reshape((-1, 3))))
    max_gap_sq = max_gap * max_gap
    if not all_points_within_dist_bvh(sample_pts, mesh_a.verts, mesh_a.faces, precomps[idx_a].bvh, max_gap_sq):
        return False
    if not all_points_within_dist_bvh(sample_pts, mesh_b.verts, mesh_b.faces, precomps[idx_b].bvh, max_gap_sq):
        return False
    gap_fa_idx = np.array(sorted({cell.face_a_idx for cell in group_cells}), dtype=np.int64)
    gap_fb_par_idx = np.array(
        sorted(
            {
                cell.feature_idx
                for cell in group_cells
                if cell.feature_kind == FeatureKind.FACE
                and float(mesh_b.faces_normal[cell.feature_idx] @ normal_a) < -PLANAR_COS_TOL
            }
        ),
        dtype=np.int64,
    )
    # A group hull stays within the gap zone and must not cut any mesh face outside its own gap patch.
    lo_x, lo_y, lo_z = float(hull_lo[0]), float(hull_lo[1]), float(hull_lo[2])
    hi_x, hi_y, hi_z = float(hull_hi[0]), float(hull_hi[1]), float(hull_hi[2])
    for i_m, (info, precomp) in enumerate(zip(infos, precomps)):
        if (
            info.lo[0] > hi_x
            or info.lo[1] > hi_y
            or info.lo[2] > hi_z
            or info.hi[0] < lo_x
            or info.hi[1] < lo_y
            or info.hi[2] < lo_z
        ):
            continue
        if i_m == idx_a:
            skip_idx = gap_fa_idx
        elif i_m == idx_b and len(gap_fb_par_idx):
            skip_idx = gap_fb_par_idx
        else:
            skip_idx = _EMPTY_I64
        cand_idx = overlapping_faces_bvh(precomp.bvh, precomp.lower, precomp.upper, hull_lo, hull_hi, skip_idx)
        if not len(cand_idx):
            continue
        # Hull cuts another mesh face outside its own gap patch: reject and fall back to per-cell fills.
        if _exact_tri_hits_hull(
            cand_idx, info.verts, info.faces, info.faces_normal, hull_verts, unit_normals, d_minus, exact_margin
        ):
            return False
    return True
