import json
import tempfile
import webbrowser
from pathlib import Path
from typing import NamedTuple

import numpy as np

import igl
import numba as nb
import trimesh

from genesis.utils.misc import tensor_to_array


class Crossing(NamedTuple):
    """A genuinely-interpenetrating pair of links among those passed to `get_genuine_interpenetration`."""

    link_a: int
    link_b: int
    depth: float  # separating translation for a crossing, deepest incursion for jammed/contact pairs (metres)


@nb.jit(nopython=True, cache=True)
def _get_close_pairs(points, radius):
    """Ordered pairs of distinct points closer than `radius`.

    The points are hashed into cubic cells of that size, so that each point is only compared with those of the 27 cells
    around it. The pairs are counted in a first pass, so that they fill an array of their exact size in the second.
    """
    n_points = len(points)
    lower = np.empty(3)
    for k in range(3):
        lower[k] = points[:, k].min() if n_points else 0.0
    cells = np.empty((n_points, 3), dtype=np.int64)
    dims = np.ones(3, dtype=np.int64)
    for i in range(n_points):
        for k in range(3):
            cells[i, k] = int((points[i, k] - lower[k]) / radius)
            dims[k] = max(dims[k], cells[i, k] + 1)
    keys = (cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2]
    order = np.argsort(keys)
    keys_sorted = keys[order]
    n_pairs = 0
    for i_pass in range(2):
        if i_pass == 1:
            pairs = np.empty((n_pairs, 2), dtype=np.int64)
            n_pairs = 0
        for i in range(n_points):
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    for dz in range(-1, 2):
                        cx, cy, cz = cells[i, 0] + dx, cells[i, 1] + dy, cells[i, 2] + dz
                        if cx < 0 or cy < 0 or cz < 0 or cx >= dims[0] or cy >= dims[1] or cz >= dims[2]:
                            continue
                        key = (cx * dims[1] + cy) * dims[2] + cz
                        for i_key in range(np.searchsorted(keys_sorted, key), len(keys_sorted)):
                            if keys_sorted[i_key] != key:
                                break
                            j = order[i_key]
                            dist2 = 0.0
                            for k in range(3):
                                dist2 += (points[j, k] - points[i, k]) ** 2
                            if j != i and dist2 <= radius * radius:
                                if i_pass == 1:
                                    pairs[n_pairs, 0] = i
                                    pairs[n_pairs, 1] = j
                                n_pairs += 1
    return pairs


def _antipodal_pairs(verts, normals, r_pair):
    """Pairs of vertices closer than `r_pair` with opposing normals aligned with their offset."""
    pairs = _get_close_pairs(verts, r_pair)
    i_v, j_v = pairs.T
    offsets = verts[j_v] - verts[i_v]
    is_opposed = np.einsum("ij,ij->i", normals[i_v], normals[j_v]) < -0.5
    is_aligned = np.abs(np.einsum("ij,ij->i", offsets, normals[i_v])) > 0.7 * np.linalg.norm(offsets, axis=1)
    return pairs[is_opposed & is_aligned]


def get_genuine_interpenetration(links, cross_tol=1e-3, n_dir=40, n_bisect=9, is_exact=True, max_edge=5e-3):
    """Measure the deepest genuine interpenetration over all link pairs among `links` (each a list of
    `(verts, faces)` collision geoms), as the penetration-depth ground truth a collision algorithm is
    expected to resolve.

    Pairs overlapping within `cross_tol` are contacts reporting their incursion; a crossing pair reads, by
    structure:

    - FULL CONTAINMENT (every vert of one link inside the other): the separation - a swallowed body has no
      free surface to heal toward, so only the extraction resolves (an engulfed sphere reads R + r).
    - PARTIAL ENCLOSURE (a quarter or more of one link's verts buried): min(burial incursion, separation) -
      an oversized apple jammed in a cup reads the wall burial, and a hyper-inflated one enclosing the whole
      cup reads the cheaper translation that slides it off.
    - DENT (the breach touches a single face of each wall): the separation when the breach normal is
      coherent (a directional press retracts by its press depth - the unsigned incursion would escape
      through the far face of a thin wall), min(incursion, separation) when it cancels (a sphere seated all
      around a donut hole reads its 2 mm seat; unseating it is no resolution).
    - PIERCE (some wall carries penetrating verts on both of its faces): the separation, which retracts the
      press or backs the rod out. When separating costs an order of magnitude more than the incursion - a
      bore-fit body poking through its container's wall, where the separation is extraction-scale - the
      resolution is instead the push-back heal: the material protrusion past the pierced wall, marched from
      the antipodal-pair verts along the breach normal (the mean normal of the intruder's penetrating verts,
      coherent only for one-faced breaches), floored by the incursion and capped by the separation.

    Separation means zero material overlap, not unlinked: chain-linked donuts pressed together separate by
    the press depth. Insideness is sampled via generalized winding numbers (exact on the overlapping closed
    components of convex decompositions, where pseudonormal signed distances break) on the vertices of each
    mesh, plus its faces near the partner subdivided down to `max_edge`, which must stay below the thinnest
    dimension of the partner. Searches run `n_dir` Fibonacci directions, bracketed on a geometric ladder and
    bisected `n_bisect` times.

    Returns `(max_depth, crossings)`: `max_depth` is the largest depth over ALL overlapping pairs, and
    `crossings` lists the pairs deeper than `cross_tol`, deepest first.

    `is_exact` gates the insideness of the ground-truth `overlap` on the exact `igl.winding_number` wherever the
    faster tree approximation is unreliable; set it False to use the approximation alone, whose platform-dependent
    error can shift `overlap` on borderline geometry (see `inside_of`).
    """
    # Geoms may arrive as torch tensors (verts) or numpy arrays (faces); igl needs float64 verts and int64 faces.
    links = [
        [(tensor_to_array(verts, dtype=np.float64), tensor_to_array(faces, dtype=np.int64)) for verts, faces in geoms]
        for geoms in links
    ]

    # Broad-phase AABB per link, from the full-resolution geoms. A link with no collision geom (e.g. a free-joint
    # base link) gets an inverted AABB so it is rejected against every other link, keeping the link indexing aligned
    # with the caller's list so the returned crossings stay valid indices.
    links_aabb = [
        (
            (np.concatenate([verts for verts, _ in geoms]).min(0), np.concatenate([verts for verts, _ in geoms]).max(0))
            if geoms
            else (np.full(3, np.inf), np.full(3, -np.inf))
        )
        for geoms in links
    ]

    # One concatenated full-resolution mesh per link.
    merged = []
    for geoms in links:
        verts_all, faces_all, offset = [], [], 0
        for verts, faces in geoms:
            verts_all.append(verts)
            faces_all.append(faces + offset)
            offset += len(verts)
        merged.append(
            (np.concatenate(verts_all), np.concatenate(faces_all))
            if verts_all
            else (np.empty((0, 3)), np.empty((0, 3), dtype=np.int64))
        )

    trees = [None] * len(links)
    links_tris = [None] * len(links)

    def inside_of(points, verts_other, faces_other, lo_other, hi_other, dists=None):
        # Winding-number insideness with an AABB prefilter: a point outside the partner's box can't be inside.
        # `igl.fast_winding_number` is a tree approximation whose error is platform-dependent (BLAS order),
        # not float noise, so it can flip a vertex's insideness across platforms. It only errs that far for points
        # almost on the partner's surface, and stays within a small fraction of the threshold everywhere else.
        # Given the distances of the points to that surface, the one-shot calls that set `overlap`'s ground truth
        # settle with the exact `igl.winding_number` the points nearer than a tenth of a millimetre or whose
        # approximation lies near the threshold, the exact winding number of every point costing several times more.
        # The hot `separated_at` search keeps the approximation alone, a wrong result costing one more bisection step.
        is_inside = np.zeros(len(points), dtype=bool)
        is_in_box = ((points >= lo_other) & (points <= hi_other)).all(1)
        if is_in_box.any():
            points_box = points[is_in_box]
            winding = np.abs(igl.fast_winding_number(verts_other, faces_other, points_box))
            if dists is not None:
                is_ambiguous = (dists[is_in_box] < 1e-4) | (np.abs(winding - 0.5) < 0.25)
                if is_ambiguous.any():
                    points_ambiguous = points_box[is_ambiguous]
                    winding[is_ambiguous] = np.abs(igl.winding_number(verts_other, faces_other, points_ambiguous))
            is_inside[is_in_box] = winding > 0.5
        return is_inside

    # Fibonacci direction sphere and the shift grid (each direction times each probe distance).
    golden = 0.5 * (1.0 + 5.0**0.5)
    i_dir = np.arange(n_dir)
    z_dir = 1.0 - 2.0 * (i_dir + 0.5) / n_dir
    r_dir = np.sqrt(1.0 - z_dir * z_dir)
    azimuth = 2.0 * np.pi * i_dir / golden
    dirs = np.stack([r_dir * np.cos(azimuth), r_dir * np.sin(azimuth), z_dir], axis=1)
    probe = np.array([1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 4e-2, 8e-2, 1.2e-1])

    # Distance below which a point counts as touching the partner, even outside it
    touch_dist = 0.6e-3
    max_depth = 0.0
    crossings = []
    for i_la, geoms_a in enumerate(links):
        lo_a, hi_a = links_aabb[i_la]
        for i_lb in range(i_la + 1, len(links)):
            # Broad-phase reject via AABB.
            lo_b, hi_b = links_aabb[i_lb]
            if (lo_a > hi_b).any() or (lo_b > hi_a).any():
                continue
            va, fa = merged[i_la]
            vb, fb = merged[i_lb]
            # Distance tree and faces of a link built once, on its first overlapping pair, and shared by all its pairs
            for i_l in (i_la, i_lb):
                if trees[i_l] is None:
                    verts, faces = merged[i_l]
                    trees[i_l] = igl.AABB()
                    trees[i_l].init(verts, faces)
                    tris = verts[faces]
                    links_tris[i_l] = (tris, tris.min(axis=1), tris.max(axis=1))
            tree_a, tree_b = trees[i_la], trees[i_lb]
            tris_a, lower_a, upper_a = links_tris[i_la]
            tris_b, lower_b, upper_b = links_tris[i_lb]
            # A long face crossing a thin wall of the partner may have no vertex inside it, so the faces of each side
            # closer to the partner than their own size, which may cross it, are sampled down to 'max_edge', the
            # others by their vertices alone. Sampling all of them alike keeps the density of the witnesses even
            # around a crossing, which the pierce classification below relies on.
            samples = []
            for tris, lower, upper, verts, faces, tree_other, verts_other, faces_other, lo_other, hi_other in (
                (tris_a, lower_a, upper_a, va, fa, tree_b, vb, fb, lo_b, hi_b),
                (tris_b, lower_b, upper_b, vb, fb, tree_a, va, fa, lo_a, hi_a),
            ):
                faces_idx = np.flatnonzero(((lower <= hi_other) & (upper >= lo_other)).all(axis=1))
                centers = tris[faces_idx].mean(axis=1)
                radii = np.linalg.norm(tris[faces_idx] - centers[:, None], axis=2).max(axis=1)
                sq_dists = tree_other.squared_distance(verts_other, faces_other, centers)[0]
                faces_idx = faces_idx[sq_dists <= radii**2]
                if not len(faces_idx):
                    samples.append((verts, faces))
                    continue
                faces_is_near = np.zeros(len(faces), dtype=bool)
                faces_is_near[faces_idx] = True
                verts_s, faces_s = trimesh.remesh.subdivide_to_size(verts, faces[faces_is_near], max_edge=max_edge)
                samples.append((verts_s, np.concatenate((faces_s, faces[~faces_is_near]))))
            (pts_a, faces_sa), (pts_b, faces_sb) = samples

            # Incursion magnitudes from unsigned point-mesh distances gated by winding-number insideness. The
            # pseudonormal sign of igl.signed_distance is unreliable on the overlapping closed components of convex
            # decompositions, and for rare points its magnitude depends on the libc rand() state, which whatever ran
            # earlier in the process has advanced.
            # Only the points within the box of the partner, padded by the distance at which a point counts as
            # touching it, can penetrate or touch it, so the others keep an infinite distance
            dists_near = []
            for pts, tree_other, verts_other, faces_other, lo_other, hi_other in (
                (pts_a, tree_b, vb, fb, lo_b, hi_b),
                (pts_b, tree_a, va, fa, lo_a, hi_a),
            ):
                is_near = ((pts >= lo_other - touch_dist) & (pts <= hi_other + touch_dist)).all(axis=1)
                sq_dists, faces_near = np.full(len(pts), np.inf), np.full(len(pts), -1)
                sq_dists[is_near], faces_near[is_near] = tree_other.squared_distance(
                    verts_other, faces_other, pts[is_near]
                )[:2]
                dists_near.append((np.sqrt(sq_dists), faces_near))
            (dist_a0, faces_near_a), (dist_b0, faces_near_b) = dists_near
            is_inside_a0 = inside_of(pts_a, vb, fb, lo_b, hi_b, dists=dist_a0 if is_exact else None)
            is_inside_b0 = inside_of(pts_b, va, fa, lo_a, hi_a, dists=dist_b0 if is_exact else None)
            depth_a0 = np.where(is_inside_a0, dist_a0, 0.0)
            depth_b0 = np.where(is_inside_b0, dist_b0, 0.0)
            overlap = max(depth_a0.max(), depth_b0.max())
            if overlap <= cross_tol:
                # Contact (or cavity containment touching lightly): report the overlap directly.
                max_depth = max(max_depth, overlap)
                continue

            # Dent-vs-pierce classification: a pierced wall carries penetrating verts on BOTH of its
            # faces - a close pair with near-opposite outward normals whose offset is aligned with them
            # (opposite-normal verts offset sideways sit across a breach rim or a hole, not through a
            # wall). Pair distance is capped: beyond ~12 mm two opposite-normal verts belong to opposite
            # sides of a body, not one wall. Near-touching verts count as penetrating here, since a
            # crossing exactly as deep as the wall leaves the far-face verts ON the partner's surface.
            r_pair = min(3.0 * overlap, 12e-3) + 1e-3
            normals_a = igl.per_vertex_normals(pts_a, faces_sa)
            normals_b = igl.per_vertex_normals(pts_b, faces_sb)

            normals_faces_a = np.cross(va[fa[:, 1]] - va[fa[:, 0]], va[fa[:, 2]] - va[fa[:, 0]])
            normals_faces_a /= np.maximum(np.linalg.norm(normals_faces_a, axis=1)[:, None], 1e-30)
            normals_faces_b = np.cross(vb[fb[:, 1]] - vb[fb[:, 0]], vb[fb[:, 2]] - vb[fb[:, 0]])
            normals_faces_b /= np.maximum(np.linalg.norm(normals_faces_b, axis=1)[:, None], 1e-30)
            is_pen_a = is_inside_a0 | (dist_a0 <= touch_dist)
            is_pen_b = is_inside_b0 | (dist_b0 <= touch_dist)
            pairs_a = _antipodal_pairs(pts_a[is_pen_a], normals_a[is_pen_a], r_pair)
            pairs_b = _antipodal_pairs(pts_b[is_pen_b], normals_b[is_pen_b], r_pair)
            has_pierce = bool(len(pairs_a)) or bool(len(pairs_b))

            # The search for separating shifts queries the verts, plus the face samples penetrating at rest, which
            # are the witnesses of the crossing that a separating shift must bring out
            query_a = np.concatenate((va, pts_a[len(va) :][is_pen_a[len(va) :]]))
            query_b = np.concatenate((vb, pts_b[len(vb) :][is_pen_b[len(vb) :]]))

            def separated_at(offsets):
                # A shift separates the pair when no vert of one link samples inside the other. Deeply
                # overlapping shifts are decided by a strided 1/8 vert subsample first (any hit proves
                # overlap); only the undecided shifts pay the full queries, so the result is exact.
                offsets = np.atleast_2d(offsets)
                is_separated = np.ones(len(offsets), dtype=bool)
                for verts_query, sign, verts_other, faces_other, lo_other, hi_other in (
                    (query_a[::8], 1.0, vb, fb, lo_b, hi_b),
                    (query_b[::8], -1.0, va, fa, lo_a, hi_a),
                    (query_a, 1.0, vb, fb, lo_b, hi_b),
                    (query_b, -1.0, va, fa, lo_a, hi_a),
                ):
                    idx = np.flatnonzero(is_separated)
                    if not len(idx):
                        break
                    points = (verts_query[None] + sign * offsets[idx, None]).reshape(-1, 3)
                    is_inside = inside_of(points, verts_other, faces_other, lo_other, hi_other)
                    is_separated[idx[is_inside.reshape(len(idx), -1).any(1)]] = False
                return is_separated

            # Per-side informed escape directions: a side's coherent mean penetrating normal (a one-faced
            # press or bulge) and the local wall axes of its crossings - the normals of the partner faces
            # nearest its antipodal-pair verts, i.e. the faces of the crossed walls themselves. Wall axes
            # carry a pierce whose own vert normals cancel (a stem's ring verts point radially around the
            # stem, and its antipodal-pair axes span the stem's cross-section - both perpendicular to the
            # through-wall direction), and being face-based they survive sparse vert sampling. The axes are
            # clustered (sign-invariant, folded onto each cluster's dominant eigenvector) because one side
            # may cross several walls at once, and each crossing owns its axis and its witness verts - a
            # dominant unrelated contact would otherwise steer the push-back parallel to the pierced wall.
            # Appended to the Fibonacci grid the directions also remove the direction-grid tilt from the
            # separation.
            dirs_informed_sides = []
            is_press_sides = []
            press_probes = []
            clusters_sides = []
            has_press_normal = False
            for normals_pen, verts_pen, faces_near_pen, normals_faces_other, pairs_side, depths_pen in (
                (normals_a[is_inside_a0], pts_a[is_pen_a], faces_near_a[is_pen_a], normals_faces_b, pairs_a, depth_a0),
                (normals_b[is_inside_b0], pts_b[is_pen_b], faces_near_b[is_pen_b], normals_faces_a, pairs_b, depth_b0),
            ):
                side_dirs = []
                side_is_press = []
                side_clusters = []
                press_probes.append(None)
                if len(normals_pen):
                    normal_mean = normals_pen.mean(0)
                    norm = np.linalg.norm(normal_mean)
                    if norm > 0.5:
                        side_dirs.append(np.outer([1.0, -1.0], normal_mean / norm))
                        side_is_press += [True, True]
                        has_press_normal = True
                        press_probes[-1] = (verts_pen[depths_pen[depths_pen > 0.0].argmax()], normal_mean / norm)
                if len(pairs_side):
                    verts_idx = np.unique(pairs_side)
                    axes_pairs = normals_faces_other[faces_near_pen[verts_idx]]
                    remaining = np.ones(len(axes_pairs), dtype=bool)
                    for _ in range(3):
                        if remaining.sum() < 4:
                            break
                        axes_rem = axes_pairs[remaining]
                        axis_dominant = np.linalg.eigh((axes_rem[:, :, None] * axes_rem[:, None, :]).mean(0))[1][:, -1]
                        in_cluster = remaining & (np.abs(axes_pairs @ axis_dominant) > 0.8)
                        if in_cluster.sum() >= 4:
                            axes_cluster = axes_pairs[in_cluster].copy()
                            axes_cluster[axes_cluster @ axis_dominant < 0.0] *= -1.0
                            axis_mean = axes_cluster.mean(0)
                            axis_mean /= np.linalg.norm(axis_mean)
                            side_dirs.append(np.outer([1.0, -1.0], axis_mean))
                            side_is_press += [False, False]
                            # Walls facing the same way at different places (the opposite sides of a container) share
                            # an axis, so each crossing is a patch of witnesses connected within the pair distance. A
                            # crossing has witnesses nearest to both faces of the wall it goes through, whereas a
                            # contact against one face, whose antipodal pairs straddle a sharp ridge of the surface,
                            # has them all on that face, its push-back spanning the whole link.
                            idx_cluster = verts_idx[in_cluster]
                            verts_cluster = verts_pen[idx_cluster]
                            sides_face = axes_pairs[in_cluster] @ axis_mean > 0.0
                            i_edge, j_edge = _get_close_pairs(verts_cluster, r_pair).T
                            # Each witness takes the smallest label among its neighbours, then the label of the
                            # witness its label names, until every patch carries the smallest index of its witnesses.
                            patches = np.arange(len(verts_cluster))
                            for _ in range(len(verts_cluster)):
                                patches_next = patches.copy()
                                np.minimum.at(patches_next, i_edge, patches[j_edge])
                                patches_next = patches_next[patches_next]
                                if (patches_next == patches).all():
                                    break
                                patches = patches_next
                            for i_patch in np.unique(patches):
                                is_patch = patches == i_patch
                                is_through = sides_face[is_patch].any() and not sides_face[is_patch].all()
                                if is_patch.sum() >= 4 and is_through:
                                    side_clusters.append((axis_mean, verts_cluster[is_patch]))
                        remaining &= ~in_cluster
                dirs_informed_sides.append(np.concatenate(side_dirs) if side_dirs else np.empty((0, 3)))
                is_press_sides.append(np.array(side_is_press, dtype=bool))
                clusters_sides.append(side_clusters)
            dirs_search = np.concatenate([dirs, *dirs_informed_sides])
            is_press_dir = np.concatenate([np.zeros(len(dirs), dtype=bool), *is_press_sides])

            # Smallest separating translation: bracket each direction's transition on the geometric ladder,
            # then bisect in lockstep; np.inf when no direction separates within the ladder. Only the minimum over
            # all directions and the minima over the press directions of each side are read, so a direction leaves
            # the search once its lower bound reaches the best upper bound of every group it belongs to: it can no
            # longer hold the minimum of any of them, which leaves every minimum unchanged.
            n_search = len(dirs_search)
            groups_dir = [np.ones(n_search, dtype=bool)]
            i_dir = len(dirs)
            for is_press_side in is_press_sides:
                group_dir = np.zeros(n_search, dtype=bool)
                group_dir[i_dir : i_dir + len(is_press_side)] = is_press_side
                groups_dir.append(group_dir)
                i_dir += len(is_press_side)
            groups_dir = np.stack(groups_dir)
            i_first = np.full(n_search, -1)
            is_active = np.ones(n_search, dtype=bool)
            for i_r in range(len(probe)):
                if not is_active.any():
                    break
                idx = np.flatnonzero(is_active)
                is_separated = separated_at(dirs_search[idx] * probe[i_r])
                i_first[idx[is_separated]] = i_r
                is_active[idx[is_separated]] = False
                # A direction still overlapping at this rung separates beyond it, past every group that already
                # holds a separated direction.
                is_group_open = ~(groups_dir & (i_first >= 0)).any(1)
                is_active &= (groups_dir & is_group_open[:, None]).any(0)
            seps_dir = np.full(n_search, np.inf)
            idx = np.flatnonzero(i_first >= 0)
            if len(idx):
                lo = np.where(i_first[idx] > 0, probe[np.maximum(i_first[idx] - 1, 0)], 0.0)
                hi = probe[i_first[idx]]
                for _ in range(n_bisect):
                    seps_dir[idx] = hi
                    seps_best = np.where(groups_dir, seps_dir, np.inf).min(1)
                    is_bisected = (groups_dir[:, idx] & (lo < seps_best[:, None])).any(0)
                    mid = 0.5 * (lo[is_bisected] + hi[is_bisected])
                    is_separated = separated_at(dirs_search[idx[is_bisected]] * mid[:, None])
                    lo[is_bisected] = np.where(is_separated, lo[is_bisected], mid)
                    hi[is_bisected] = np.where(is_separated, mid, hi[is_bisected])
                seps_dir[idx] = hi
            separation = seps_dir.min() if len(seps_dir) else np.inf
            seps_press_sides = []
            i_dir = len(dirs)
            for is_press_side in is_press_sides:
                n_side = len(is_press_side)
                seps_side = seps_dir[i_dir : i_dir + n_side][is_press_side]
                seps_press_sides.append(seps_side.min() if len(seps_side) else np.inf)
                i_dir += n_side

            if is_inside_a0.all() or is_inside_b0.all():
                # Full containment: a body with every vert inside the partner has no free surface to heal
                # toward - burial is meaningless and only the extraction resolves (an engulfed sphere reads
                # R + r, however deep it is buried).
                depth = separation if np.isfinite(separation) else overlap
            elif max(is_inside_a0.mean(), is_inside_b0.mean()) >= 0.25:
                # Partial enclosure: unseating or extracting resolves nothing a solver would report - the
                # depth is the burial incursion, unless plainly separating is cheaper.
                depth = min(overlap, separation)
            elif not has_pierce:
                # Dent with a coherent breach normal: a directional press, resolved by retracting along
                # that normal - the separation RESTRICTED to the press directions, not the global minimum
                # (for a presser inside its container the global minimum is the extraction through the
                # mouth, which resolves nothing a solver would report). The retraction is only a press
                # resolution while it fits the wall it presses: a press that produced no pierce cannot run
                # deeper than the local wall thickness, so a larger directional separation means the
                # retraction is blocked (a body wedged inside its container escaping diagonally through
                # the mouth) and the depth is the incursion, as for an incoherent all-around seat.
                depth_press = np.inf
                s_probe = np.arange(1, 121) * 1e-3
                for press_probe, sep_press, (verts_other, faces_other, lo_other, hi_other) in zip(
                    press_probes,
                    seps_press_sides,
                    ((vb, fb, lo_b, hi_b), (va, fa, lo_a, hi_a)),
                ):
                    if press_probe is None or not np.isfinite(sep_press):
                        continue
                    vert_deep, normal_press = press_probe
                    thickness = 0.0
                    for sign in (1.0, -1.0):
                        pts = vert_deep[None] + sign * normal_press * s_probe[:, None]
                        is_inside_probe = inside_of(pts, verts_other, faces_other, lo_other, hi_other)
                        thickness += s_probe[-1] if is_inside_probe.all() else s_probe[np.argmin(is_inside_probe)]
                    if sep_press <= thickness + 2e-3:
                        depth_press = min(depth_press, sep_press)
                depth = depth_press if np.isfinite(depth_press) else min(overlap, separation)
            elif separation <= 10.0 * overlap:
                # Ordinary pierce: presses, rods, beams - the separation IS the resolution (it retracts the
                # press or backs the rod out; the breach normals of fully-crossed walls cancel anyway).
                depth = separation
            else:
                # Extraction-scale containment (separating costs an order of magnitude more than the
                # incursion: a bore-fit body poking through its container's wall): the resolution is the
                # push-back heal - the retreat along the wall axis that brings all of the crossing link's
                # material back through the pierced wall entirely. Projection onto the axis gives it
                # exactly: the retreat for a sign is the span from the wall's far face (the cluster's
                # extreme projection against that sign, so walls stacked along one axis - a beam through
                # both tube walls - are cleared together) to the link's farthest material (its stem tip - a
                # compact nub; a crossed plate measures its own half-extent instead and defers to the
                # separation via the near-parity gate below); the cheaper sign is the side to push back
                # through. Rigid translation feasibility is no
                # yardstick here: a bore-fit body cannot actually translate (any push re-presses the far
                # side of the bore), yet the wall crossing is still healed by exactly the protrusion.
                protrusions = []
                for i_side, side_clusters in enumerate(clusters_sides):
                    if not side_clusters:
                        continue
                    verts_side = (pts_a, pts_b)[i_side]
                    heal_side = 0.0
                    for axis, verts_cluster in side_clusters:
                        proj_cluster = verts_cluster @ axis
                        proj_side = verts_side @ axis
                        retreat = min(proj_side.max() - proj_cluster.min(), proj_cluster.max() - proj_side.min())
                        heal_side = max(heal_side, retreat)
                    protrusions.append(heal_side)
                if not protrusions:
                    # No side has a coherent escape direction: crossings pressed from every side, a
                    # seat-family jam whose extraction resolves nothing a solver would report.
                    depth = min(overlap, separation)
                else:
                    heal = max(overlap, min(protrusions))
                    if heal < 0.8 * separation:
                        depth = heal
                    else:
                        # Near-parity means the crossing genuinely resolves by sliding out; the separation
                        # is the exact value while the marched heal carries the 1 mm grid quantization.
                        depth = separation
                if not np.isfinite(depth):
                    depth = overlap
            max_depth = max(max_depth, depth)
            if depth > cross_tol:
                crossings.append(Crossing(i_la, i_lb, depth))

    crossings.sort(key=lambda crossing: crossing.depth, reverse=True)
    return max_depth, crossings


@nb.jit(nopython=True, cache=True)
def _get_height_field_heights(points_xy, height_field, cell_size):
    """Height of a height field under points of its plane, on the triangles its cells are cut into.

    The cells are cut along their diagonal from corner (r + 1, c) to corner (r, c + 1), as the terrain collision does,
    and a point past the samples takes the height of the plane of the nearest triangle.
    """
    n_rows, n_cols = height_field.shape
    heights = np.empty(len(points_xy))
    for i in range(len(points_xy)):
        x, y = points_xy[i, 0] / cell_size, points_xy[i, 1] / cell_size
        r = min(max(int(np.floor(x)), 0), n_rows - 2)
        c = min(max(int(np.floor(y)), 0), n_cols - 2)
        fr, fc = x - r, y - c
        if fr + fc > 1.0:
            h = height_field[r + 1, c + 1]
            heights[i] = h + (1.0 - fr) * (height_field[r, c + 1] - h) + (1.0 - fc) * (height_field[r + 1, c] - h)
        else:
            h = height_field[r, c]
            heights[i] = h + fr * (height_field[r + 1, c] - h) + fc * (height_field[r, c + 1] - h)
    return heights


@nb.jit(nopython=True, cache=True)
def _get_convex_hull_2d(points):
    """Indices of the vertices of the convex hull of points of a plane, counterclockwise (Andrew's monotone chain)."""
    order = np.argsort(points[:, 1], kind="mergesort")
    order = order[np.argsort(points[order, 0], kind="mergesort")]
    hull = np.empty(2 * len(points), dtype=np.int64)
    n_hull = 0
    for i_pass in range(2):
        n_start = n_hull
        for k in range(len(points)):
            i = order[k] if i_pass == 0 else order[len(points) - 1 - k]
            while n_hull - n_start >= 2:
                a, b = points[hull[n_hull - 2]], points[hull[n_hull - 1]]
                if (b[0] - a[0]) * (points[i, 1] - a[1]) - (b[1] - a[1]) * (points[i, 0] - a[0]) > 0.0:
                    break
                n_hull -= 1
            hull[n_hull] = i
            n_hull += 1
        # The last point of each chain starts the other one
        n_hull -= 1
    return hull[:n_hull]


@nb.jit(nopython=True, cache=True)
def _is_inside_convex_polygon(polygon, points, tolerance):
    """Whether points of a plane lie inside a counterclockwise convex polygon or within a distance of its edges."""
    is_inside = np.ones(len(points), dtype=np.bool_)
    for i in range(len(polygon)):
        a, b = polygon[i], polygon[(i + 1) % len(polygon)]
        length = np.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2)
        for k in range(len(points)):
            cross = (b[0] - a[0]) * (points[k, 1] - a[1]) - (b[1] - a[1]) * (points[k, 0] - a[0])
            if cross < -tolerance * length:
                is_inside[k] = False
    return is_inside


def _get_terrain_surface(terrain, terrain_pos, points):
    """Gap of points over a terrain, and normal and offset of the face of the terrain under them on either side.

    The faces come from heights a fraction of a millimeter apart around each point, so that a point over a crease takes
    the faces on both sides of it. The normals have shape (n_points, 2, 3), and the offsets, the dot product of a normal
    with the surface under the point, shape (n_points, 2).
    """
    delta = 1e-4
    offsets = np.array(((0.0, 0.0), (delta, 0.0), (0.0, delta), (-delta, 0.0), (0.0, -delta)))
    queries = (points[:, None, :2] + offsets - terrain_pos[:2]).reshape((-1, 2))
    heights = _get_height_field_heights(queries, terrain.terrain_hf, terrain.terrain_scale[0]) + terrain_pos[2]
    heights = heights.reshape((len(points), len(offsets)))
    slopes = np.stack(((heights[:, 1:3] - heights[:, :1]) / delta, (heights[:, :1] - heights[:, 3:5]) / delta), axis=1)
    normals = np.concatenate((-slopes, np.ones((len(points), 2, 1))), axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    surface = np.concatenate((points[:, :2], heights[:, :1]), axis=-1)
    return points[:, 2] - heights[:, 0], normals, np.einsum("nsj,nj->ns", normals, surface)


def get_terrain_contacts_quality(
    entity,
    terrain,
    verts,
    n_points=4,
    cos_tol=0.995,
    plane_tol=1e-3,
    diameter_min=1e-3,
    line_ratio=0.1,
    edge_resolution=1e-3,
    face_resolution=4e-3,
):
    """Measure how much of the pressed region of an entity its terrain contacts span, and how well they hold its load.

    The contacts are grouped into patches by their normal and their plane. The region of a patch is the part of the
    collision surface of the entity under the terrain whose surface there lies in the plane of the patch, either side of
    a crease counting. Its corners are the collision vertices under the terrain in that plane and the points where a
    collision edge passes over another face of the terrain, the fringe where the surface rises out of the terrain
    carrying nearly no load, found along the collision edges sampled 'edge_resolution' apart. Its center of pressure is
    the centroid of samples of the collision surface 'face_resolution' apart within its corners, weighted by the area
    they stand for and their depth.

    The coverage of a patch is the area its contacts span over the largest area that 'n_points' vertices of its region
    could span. The support of a patch is the distance from its center of pressure to the nearest edge of the polygon of
    its contacts, negative outside it, over the largest one that 'n_points' vertices of its region could keep: the
    contacts carry the load of the region as long as its center of pressure lies inside their polygon, the more so the
    farther from its edges. The load of an entity resting on several patches is shared between them, so that the support
    is measured for an entity resting on a single patch alone.

    A region narrower than 'line_ratio' times its length is a line, a strip of a round surface pressed into the terrain
    along it, along which lengths stand for areas and the distance is taken to the ends of the contacts. A region
    shorter than 'diameter_min' is a point, which any contact of its patch covers and holds.

    Parameters
    ----------
    entity : RigidEntity
        The entity resting on the terrain, in a scene with parallel environments.
    terrain : RigidEntity
        The terrain.
    verts : array_like
        The collision vertices of the entity at the pose the contacts were detected at, as 'get_verts' returns them
        right before the step whose contacts 'get_contacts' returns, of shape (n_envs, n_verts, 3).
    n_points : int, optional
        The number of contacts a patch keeps at most, which sets the largest distance its region could keep. Defaults
        to 4.
    cos_tol : float, optional
        The cosine of the angle within which two normals are the same. Defaults to 0.995.
    plane_tol : float, optional
        The distance in meters within which two parallel planes are the same. Defaults to 1e-3.
    diameter_min : float, optional
        The length in meters below which a region counts as a point. Defaults to 1e-3.
    line_ratio : float, optional
        The width of a region relative to its length below which it counts as a line. Defaults to 0.1.
    edge_resolution : float, optional
        The distance in meters between the samples along the collision edges. Defaults to 1e-3.
    face_resolution : float, optional
        The distance in meters between the samples of the collision faces. Defaults to 4e-3.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The lowest coverage over the patches of each environment, and its support, one where it has none or rests on
        several patches, each of shape (n_envs,).
    """
    verts = tensor_to_array(verts)
    contacts = entity.get_contacts(with_entity=terrain)
    contacts_pos, contacts_normal = tensor_to_array(contacts["position"]), tensor_to_array(contacts["normal"])
    contacts_is_valid = tensor_to_array(contacts["valid_mask"])
    terrains_pos = tensor_to_array(terrain.get_pos())
    vert_start = entity.geoms[0].vert_start
    faces = np.concatenate([np.asarray(geom.init_faces) + geom.vert_start - vert_start for geom in entity.geoms])
    faces_edges = np.unique(np.sort(np.concatenate((faces[:, :2], faces[:, 1:], faces[:, ::2])), axis=1), axis=0)
    coverages = np.ones(len(verts))
    supports = np.ones(len(verts))
    for i_b, env_verts in enumerate(verts):
        # The triangles of the collision surface with a corner under the terrain, sampled on a lattice of their own,
        # corners and edges included, each sample standing for an equal share of the area of its triangle
        verts_gap, verts_normals, verts_offsets = _get_terrain_surface(terrain, terrains_pos[i_b], env_verts)
        triangles = env_verts[faces[(verts_gap[faces] < 0.0).any(axis=1)]]
        if len(triangles) == 0:
            continue
        triangles_edge = np.linalg.norm(np.roll(triangles, -1, axis=1) - triangles, axis=-1).max(axis=-1)
        triangles_area = 0.5 * np.linalg.norm(
            np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=-1
        )
        triangles_n_divisions = np.maximum(np.ceil(triangles_edge / face_resolution).astype(np.int64), 1)
        samples, samples_area = [], []
        for n_divisions in np.unique(triangles_n_divisions):
            is_divided = triangles_n_divisions == n_divisions
            lattice = np.array([(i, j) for i in range(n_divisions + 1) for j in range(n_divisions + 1 - i)])
            corners = triangles[is_divided]
            samples.append(
                (corners[:, None, 0] + lattice @ (corners[:, 1:] - corners[:, :1]) / n_divisions).reshape((-1, 3))
            )
            samples_area.append(np.repeat(triangles_area[is_divided] / len(lattice), len(lattice)))
        samples, samples_area = np.concatenate(samples), np.concatenate(samples_area)
        samples_gap, samples_normals, samples_offsets = _get_terrain_surface(terrain, terrains_pos[i_b], samples)
        # The edges of the collision surface with an end under the terrain, sampled along their length, where they may
        # leave the face of the terrain a patch lies on while still under the terrain
        edges = faces_edges[(verts_gap[faces_edges] < 0.0).any(axis=1)]
        edges_vector = env_verts[edges[:, 1]] - env_verts[edges[:, 0]]
        edges_n_divisions = np.maximum(
            np.ceil(np.linalg.norm(edges_vector, axis=-1) / edge_resolution).astype(np.int64), 1
        )
        # The samples of the edges run edge after edge, those of an edge from its first end to its last
        edges_order = np.argsort(edges_n_divisions, kind="stable")
        edges, edges_vector, edges_n_divisions = (
            edges[edges_order],
            edges_vector[edges_order],
            edges_n_divisions[edges_order],
        )
        edges_samples = []
        for n_divisions in np.unique(edges_n_divisions):
            is_divided = edges_n_divisions == n_divisions
            ratios = np.linspace(0.0, 1.0, n_divisions + 1)
            edges_samples.append(
                (
                    env_verts[edges[is_divided, 0]][:, None] + ratios[:, None] * edges_vector[is_divided][:, None]
                ).reshape((-1, 3))
            )
        edges_n_samples = edges_n_divisions + 1
        edges_samples = np.concatenate(edges_samples)
        is_edge_last = np.zeros(len(edges_samples), dtype=np.bool_)
        is_edge_last[np.cumsum(edges_n_samples) - 1] = True
        is_edge_first = np.roll(is_edge_last, 1)
        edges_samples_gap, edges_samples_normals, edges_samples_offsets = _get_terrain_surface(
            terrain, terrains_pos[i_b], edges_samples
        )
        env_contacts_pos = contacts_pos[i_b][contacts_is_valid[i_b]]
        env_contacts_normal = contacts_normal[i_b][contacts_is_valid[i_b]]
        is_grouped = np.zeros(len(env_contacts_pos), dtype=np.bool_)
        n_patches = 0
        patches_support = []
        for i_c, normal in enumerate(env_contacts_normal):
            if is_grouped[i_c]:
                continue
            # The contacts of a patch share its normal and its plane, a corner pressed deeper than a face being a patch
            # of its own in a parallel plane
            contacts_offset = env_contacts_pos @ normal
            is_patch = (
                ~is_grouped
                & (np.abs(env_contacts_normal @ normal) > cos_tol)
                & (np.abs(contacts_offset - contacts_offset[i_c]) < plane_tol)
            )
            is_grouped |= is_patch
            n_patches += 1
            # The vertices under the surface whose face there, on either side, lies in the plane of the patch, whose
            # contacts lie half their depth off it
            offset = np.median(contacts_offset[is_patch])
            normals_cos = samples_normals @ normal
            is_in_plane = (np.abs(normals_cos) > cos_tol) & (
                np.abs(np.sign(normals_cos) * samples_offsets - offset) < plane_tol
            )
            is_region = (samples_gap < 0.0) & is_in_plane.any(axis=-1)
            if not is_region.any():
                continue
            # The corners of the region are the vertices under the terrain in the plane of the patch, and the points
            # where an edge passes over another face of the terrain. The edges rising out of the face bound a fringe
            # pressed nearly not at all, which no contact on a vertex reaches.
            edges_normals_cos = edges_samples_normals @ normal
            is_edge_in_plane = (np.abs(edges_normals_cos) > cos_tol) & (
                np.abs(np.sign(edges_normals_cos) * edges_samples_offsets - offset) < plane_tol
            )
            is_edge_region = (edges_samples_gap < 0.0) & is_edge_in_plane.any(axis=-1)
            is_off_face = ~is_edge_in_plane.any(axis=-1)
            # A sample of the region is a corner when it ends its edge, or when the next one along the edge lies over
            # another face of the terrain, rather than over the same face rising out of it
            is_corner = np.zeros(len(edges_samples), dtype=np.bool_)
            for step, is_end in ((1, is_edge_last), (-1, is_edge_first)):
                is_next_off = np.roll(is_off_face, -step) & ~np.roll(is_edge_region, -step)
                is_corner |= is_edge_region & (is_end | is_next_off)
            corners = edges_samples[is_corner]
            if len(corners) == 0:
                continue
            axis_0 = np.cross(normal, (1.0, 0.0, 0.0) if abs(normal[0]) < 0.9 else (0.0, 1.0, 0.0))
            axis_0 /= np.linalg.norm(axis_0)
            axis_1 = np.cross(normal, axis_0)
            region = corners @ np.stack((axis_0, axis_1), axis=-1)
            patch = env_contacts_pos[is_patch] @ np.stack((axis_0, axis_1), axis=-1)
            # The load spreads over the samples of the surface within the corners of the region, as they press it
            pressed = samples[is_region] @ np.stack((axis_0, axis_1), axis=-1)
            loads = -samples_gap[is_region] * samples_area[is_region]
            pressure_center = region.mean(axis=0)
            region_centered = region - pressure_center
            # The pressed samples on the border of the region lie on its edges, within the resolution of the samples
            region_tolerance = 0.1 * edge_resolution
            if np.linalg.matrix_rank(region_centered, tol=region_tolerance) == 2:
                is_inside = _is_inside_convex_polygon(region[_get_convex_hull_2d(region)], pressed, region_tolerance)
                if is_inside.any():
                    pressure_center = loads[is_inside] @ pressed[is_inside] / loads[is_inside].sum()
            # The principal axes of the region give its length and its width
            _, _, principal_axes = np.linalg.svd(region_centered, full_matrices=False)
            region_extents = np.ptp(region_centered @ principal_axes.T, axis=0)
            if region_extents[0] < diameter_min:
                continue
            if region_extents[-1] < line_ratio * region_extents[0]:
                # Along a line, the distance from the center of pressure to the nearer end of the contacts, over half
                # the length of the line
                along_patch = (patch - pressure_center) @ principal_axes[0]
                along_region = (region - pressure_center) @ principal_axes[0]
                distance = min(along_patch.max(), -along_patch.min())
                distance_max = min(along_region.max(), -along_region.min())
                coverage = np.ptp(along_patch) / np.ptp(along_region)
            else:
                # The distance from the center of pressure to the nearest edge of a counterclockwise polygon, negative
                # outside it
                hull = region[_get_convex_hull_2d(region)]
                n_hull = len(hull)
                # Every selection of 'n_points' vertices joins a chord between two of them to one vertex on each side,
                # the triangle on either side keeping the center of pressure inside its two edges as far as the vertex
                # allows, and the selection keeping it as far as the nearer of the two sides
                i_chord, j_chord, k_side = np.meshgrid(*(np.arange(n_hull),) * 3, indexing="ij")
                is_left = (i_chord < k_side) & (k_side < j_chord)
                corner_0 = np.where(is_left[..., None], hull[i_chord], hull[j_chord])
                corner_2 = np.where(is_left[..., None], hull[j_chord], hull[i_chord])
                margins = np.full((n_hull, n_hull, n_hull), -np.inf)
                for start, end in ((corner_0, hull[k_side]), (hull[k_side], corner_2)):
                    edge, offset = end - start, pressure_center - start
                    edge_margin = (edge[..., 0] * offset[..., 1] - edge[..., 1] * offset[..., 0]) / np.maximum(
                        np.linalg.norm(edge, axis=-1), np.finfo(edge.dtype).tiny
                    )
                    margins = np.where(np.isinf(margins), edge_margin, np.minimum(margins, edge_margin))
                is_valid = (i_chord < j_chord) & (k_side != i_chord) & (k_side != j_chord)
                margins_left = np.where(is_valid & is_left, margins, -np.inf).max(axis=-1)
                margins_right = np.where(is_valid & ~is_left, margins, -np.inf).max(axis=-1)
                if min(n_points, n_hull) == 3:
                    chords, offsets = hull[None, :] - hull[:, None], pressure_center - hull[:, None]
                    margins_chord = (chords[..., 0] * offsets[..., 1] - chords[..., 1] * offsets[..., 0]) / np.maximum(
                        np.linalg.norm(chords, axis=-1), np.finfo(chords.dtype).tiny
                    )
                    # The vertices running from i to j lie right of the chord from i to j on a counterclockwise polygon
                    distance_max = max(
                        np.minimum(margins_left, -margins_chord).max(), np.minimum(margins_right, margins_chord).max()
                    )
                else:
                    distance_max = np.minimum(margins_left, margins_right).max()
                hull_edges = hull[None, :] - hull[:, None]
                hull_crosses = (
                    hull_edges[:, :, None, 0] * hull_edges[:, None, :, 1]
                    - hull_edges[:, :, None, 1] * hull_edges[:, None, :, 0]
                )
                area_max = 0.5 * np.abs(hull_crosses).max()
                if min(n_points, n_hull) > 3:
                    area_max = 0.5 * (hull_crosses.max(axis=-1) + (-hull_crosses).max(axis=-1)).max()
                distance = -np.inf
                coverage = 0.0
                if len(patch) >= 3 and np.ptp((patch - patch.mean(axis=0)) @ principal_axes[-1]) > 0.0:
                    patch_hull = patch[_get_convex_hull_2d(patch)]
                    patch_edges, offsets = np.roll(patch_hull, -1, axis=0) - patch_hull, pressure_center - patch_hull
                    patch_crosses = patch_hull[:, 0] * patch_edges[:, 1] - patch_hull[:, 1] * patch_edges[:, 0]
                    coverage = 0.5 * patch_crosses.sum() / area_max
                    distance = (
                        (patch_edges[:, 0] * offsets[:, 1] - patch_edges[:, 1] * offsets[:, 0])
                        / np.linalg.norm(patch_edges, axis=-1)
                    ).min()
            coverages[i_b] = min(coverages[i_b], coverage)
            patches_support.append(distance / distance_max)
        if n_patches == 1 and patches_support:
            supports[i_b] = patches_support[0]
    return coverages, supports


def display_collision_pairs(pairs):
    """Open a self-contained interactive 3D viewer of colliding link pairs in the default browser.

    Each entry of `pairs` is `(geoms_a, geoms_b, label)`, where each `geoms` is a list of `(verts, faces)`
    collision meshes (torch or numpy); the geoms of a link are merged and the two links drawn blue and red,
    with a dropdown to switch between pairs. Each bead in the hover overlay marks a surface the cursor ray
    crosses (coloured by link, back walls flagged with a cross); a digit key (numpad or top row) picks the
    N-th surface directly, shift+scroll steps to enclosed surfaces, and clicking two beads reads their
    distance in millimetres.
    """
    data = []
    for geoms_a, geoms_b, label in pairs:
        entry = {"label": label}
        for key, geoms in (("a", geoms_a), ("b", geoms_b)):
            verts_all, faces_all, offset = [], [], 0
            for verts, faces in geoms:
                verts = tensor_to_array(verts, dtype=np.float64)
                faces = tensor_to_array(faces, dtype=np.int64)
                verts_all.append(verts)
                faces_all.append(faces + offset)
                offset += len(verts)
            entry[key] = {"v": np.concatenate(verts_all).tolist(), "f": np.concatenate(faces_all).tolist()}
        data.append(entry)
    template = (Path(__file__).parent / "mesh_pairs_viewer.html").read_text()
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as file:
        file.write(template.replace("__DATA__", json.dumps(data)))
    webbrowser.open(f"file://{file.name}")
