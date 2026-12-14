"""Surface cleanup and manifold validation after the exact union."""

import bisect

import numpy as np

from .bvh import build_bvh, faces_overlapping_boxes, winding_numbers
from .cavities import fill_cavities
from .config import DEFAULT_CONFIG, FusionConfig, get_resolution
from .exact.arrangement import arrange_intersections, boundary_cycles, boundary_regions
from .exact.intersections import intersect_triangle_pairs, triangle_intersection_candidates
from .exact.predicates import exact_triangle_normals_and_axes, integer_coordinates, intersection_defects
from .exact.triangulation import triangulate_regions
from .needles import (
    _union_find_min_rep,
    face_components,
    is_closed_oriented_edges,
    remove_needles,
    split_pinches,
)
from .types import RepairResult, SliverMasks

# Relative minimum triangle area and normal-probe offset used to detect thin slits and fins.
_SLIVER_AREA_REL = 1e-9
_SLIVER_PROBE_REL = 1e-3


def cleanup_surface(
    initial_v: np.ndarray,
    initial_f: np.ndarray,
    max_gap: float,
    resolution: float,
    config: FusionConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Split pinches, remove needles, repair thin slivers, and fill cavities until manifold."""
    verts_split, faces_split = split_pinches(initial_v.copy(), initial_f.copy(), 0.0)
    clean_v, clean_f = remove_needles(
        verts_split, faces_split, config.needle_rel * resolution, config.move_rel * resolution
    )
    weld = config.weld_rel
    vertices, faces = split_pinches(clean_v.copy(), clean_f.copy(), weld * resolution)
    is_unchanged = (
        len(vertices) == len(clean_v)
        and len(faces) == len(clean_f)
        and np.array_equal(faces, clean_f)
        and np.array_equal(vertices, clean_v)
    )
    if not is_unchanged:
        vertices, faces = remove_needles(vertices, faces, config.needle_rel * resolution, config.move_rel * resolution)
    vertices, faces = split_pinches(vertices, faces, weld * resolution)
    if len(faces) == 0:
        return None
    sliver_depth = config.sliver_rel * resolution
    check_lo = check_hi = None
    has_slivers = True
    prev_n_sliv = -1
    use_region_normals = False
    for i_pass in range(config.max_repair_passes + 1):
        if len(faces) == 0:
            return None
        if check_lo is None:
            slivers = find_slivers_subset(vertices, faces, sliver_depth, None)
            is_full = True
        else:
            f_tris = vertices[faces]
            sub_mask = faces_overlapping_boxes(f_tris.min(axis=1), f_tris.max(axis=1), check_lo, check_hi)
            slivers = find_slivers_subset(vertices, faces, sliver_depth, sub_mask)
            is_full = False
        n_sliv = int(slivers.is_thin_solid.sum() + slivers.is_thin_empty.sum())
        if n_sliv == 0:
            if is_full:
                has_slivers = False
                break
            slivers = find_slivers_subset(vertices, faces, sliver_depth, None)
            n_sliv = int(slivers.is_thin_solid.sum() + slivers.is_thin_empty.sum())
            if n_sliv == 0:
                has_slivers = False
                break
        if i_pass == config.max_repair_passes:
            break
        # If the previous pass did not reduce the sliver count, toggle between full-mesh and region-only normals so
        # opposite-facing exterior walls cannot cancel or reverse the move on a folded sliver.
        if prev_n_sliv > 0 and n_sliv >= prev_n_sliv:
            use_region_normals = not use_region_normals
        prev_n_sliv = n_sliv
        repair = local_repair_by_moves(
            vertices, faces, slivers, sliver_depth, resolution, config, use_region_normals=use_region_normals
        )
        vertices, faces, check_lo, check_hi = repair.verts, repair.faces, repair.mod_lo, repair.mod_hi
    if not has_slivers and len(faces) > 0 and is_closed_oriented_edges(faces):
        n_f_before = len(faces)
        faces_before = faces
        vertices, faces = fill_cavities(vertices, faces, max_gap)
        is_unchanged = len(faces) == n_f_before and np.array_equal(faces, faces_before)
        is_manifold, _ = check_manifold_surface(vertices, faces, check_slivers=not is_unchanged)
        if is_manifold:
            return vertices, faces
    return None


def check_manifold_surface(verts: np.ndarray, faces: np.ndarray, *, check_slivers: bool = True) -> tuple[bool, str]:
    """Return whether a mesh is a closed, edge- and vertex-manifold boundary with no thin slivers."""
    if not len(faces):
        return False, "no face"
    n_verts = faces.max() + 1
    faces_next = np.roll(faces, -1, axis=1)
    edges_key = (faces * n_verts + faces_next).ravel()
    twins_key = (faces_next * n_verts + faces).ravel()
    order = np.argsort(edges_key)
    keys_sorted = edges_key[order]
    if (np.diff(keys_sorted) == 0).any():
        return False, "an edge is shared by more than two faces, or two faces run it in the same direction"
    twins_pos = np.minimum(np.searchsorted(keys_sorted, twins_key), len(edges_key) - 1)
    if (keys_sorted[twins_pos] != twins_key).any():
        return False, "an edge is shared by a single face (open surface)"
    twins = order[twins_pos]
    corners_next = twins - twins % 3 + (twins % 3 + 1) % 3
    n_corners = len(edges_key)
    fan_labels = _union_find_min_rep(n_corners, np.arange(n_corners, dtype=np.int64), corners_next)
    n_fans = len(np.unique(fan_labels))
    if n_fans != len(np.unique(faces)):
        return False, "a vertex is shared by several fans of faces (non-manifold vertex)"
    if not check_slivers:
        return True, ""
    tris = verts[faces]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas2 = np.linalg.norm(normals, axis=1)
    diag = np.linalg.norm(np.ptp(verts, axis=0))
    is_judged = areas2 > 2.0 * (_SLIVER_AREA_REL * diag) ** 2
    dist = np.minimum(_SLIVER_PROBE_REL * np.sqrt(0.5 * areas2[is_judged]), get_resolution(diag))
    offset = (dist / areas2[is_judged])[:, None] * normals[is_judged]
    centers = tris[is_judged].mean(axis=1)
    probes = np.concatenate([centers + offset, centers - offset])
    winding = winding_numbers(verts, faces, probes)
    is_thin_solid = winding[len(centers) :] < 0.5
    is_thin_empty = (winding[: len(centers)] > 0.5) & ~is_thin_solid
    if is_thin_solid.any() or is_thin_empty.any():
        return False, "a face has solid on both sides, or empty space on both sides (inner face, slit or fin)"
    return True, ""


def _exact_remesh_self_intersections(v_patch: np.ndarray, f_patch: np.ndarray):
    """Subdivide self-intersecting triangles using exact rational intersections and triangulation."""
    n_orig = len(v_patch)
    n_faces = len(f_patch)
    if n_faces == 0:
        return v_patch, f_patch, np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.int64)
    # Deduplicate identical vertex positions so exact arrangements never see zero-length edges.
    v_uniq, v_inv = np.unique(v_patch, axis=0, return_inverse=True)
    if len(v_uniq) < n_orig:
        f_dedup = v_inv[f_patch]
    else:
        v_uniq = v_patch
        f_dedup = f_patch
    is_valid_f = (f_dedup[:, 0] != f_dedup[:, 1]) & (f_dedup[:, 1] != f_dedup[:, 2]) & (f_dedup[:, 2] != f_dedup[:, 0])
    tris = v_uniq[f_dedup]
    pairs = triangle_intersection_candidates(tris, np.arange(n_faces, dtype=np.int64))
    if len(pairs):
        pairs = pairs[is_valid_f[pairs[:, 0]] & is_valid_f[pairs[:, 1]]]
    if not len(pairs):
        return v_patch, f_patch, np.empty((0, 2), dtype=np.int64), np.arange(n_faces, dtype=np.int64)
    exact, scale = integer_coordinates(v_uniq)
    scale_int = int(scale)
    exact_list = exact.tolist()
    faces_list = f_dedup.tolist()
    normals_list, axes = exact_triangle_normals_and_axes(exact_list, faces_list)
    normals = np.empty((n_faces, 3), dtype=object)
    normals[:] = normals_list
    # Pass all non-degenerate candidate pairs (not just filtered) so shared-edge intersections stay consistent.
    non_degen_mask = np.array([n != (0, 0, 0) for n in normals_list], dtype=bool)
    pairs = pairs[non_degen_mask[pairs[:, 0]] & non_degen_mask[pairs[:, 1]]]
    if not len(pairs):
        return v_patch, f_patch, np.empty((0, 2), dtype=np.int64), np.arange(n_faces, dtype=np.int64)
    graph = intersect_triangle_pairs(
        v_uniq, f_dedup, pairs, integer_verts=exact, denominator=scale_int, exact_normals=normals
    )
    defect_pairs = intersection_defects(graph, f_dedup)
    # Candidate pairs met only along shared manifold edges with no true self-intersection
    if not defect_pairs:
        return v_patch, f_patch, np.empty((0, 2), dtype=np.int64), np.arange(n_faces, dtype=np.int64)
    inter_pairs = np.array(sorted(defect_pairs), dtype=np.int64).reshape((-1, 2))
    active_faces = np.unique(inter_pairs)
    non_degen = active_faces[non_degen_mask[active_faces]]
    if not len(non_degen):
        return v_patch, f_patch, inter_pairs, np.arange(n_faces, dtype=np.int64)
    arrangement, arr_rounded = arrange_intersections(v_uniq, f_dedup, graph, non_degen, exact, scale_int, normals, axes)
    cycles = boundary_cycles(arrangement, arr_rounded, axes)
    regions = boundary_regions(arrangement, arr_rounded, cycles, axes)
    selected = np.flatnonzero(cycles.orientation > 0)
    tri_res = triangulate_regions(arrangement, arr_rounded, cycles, regions, axes, selected)
    sub_tris = tri_res.triangles.copy()
    sub_birth = tri_res.source_face_idx
    if len(sub_tris):
        is_flip = np.array([normals_list[int(fi)][int(axes[fi])] < 0 for fi in sub_birth], dtype=bool)
        sub_tris[is_flip] = sub_tris[is_flip, ::-1]
    # Map arrangement vertices back to v_patch indices via sorted exact coordinates.
    exact_orig, _ = integer_coordinates(v_patch) if len(v_uniq) < n_orig else (exact, scale_int)
    orig_rows = sorted((int(v[0]), int(v[1]), int(v[2]), i) for i, v in enumerate(exact_orig.tolist()))
    orig_keys = [(r[0], r[1], r[2]) for r in orig_rows]
    arr_verts = arrangement.vertices
    v_map = np.empty(len(arr_verts), dtype=np.int64)
    new_verts = []
    for idx_a, pt in enumerate(arr_verts.tolist()):
        x0, x1, x2, w = int(pt[0]), int(pt[1]), int(pt[2]), int(pt[3])
        if w == 1:
            pos = bisect.bisect_left(orig_keys, (x0, x1, x2))
            if pos < len(orig_keys) and orig_keys[pos] == (x0, x1, x2):
                v_map[idx_a] = orig_rows[pos][3]
                continue
        v_map[idx_a] = n_orig + len(new_verts)
        denom = w * scale_int
        new_verts.append((x0 / denom, x1 / denom, x2 / denom))
    if new_verts:
        remesh_verts = np.concatenate([v_patch, np.array(new_verts, dtype=np.float64).reshape((-1, 3))])
    else:
        remesh_verts = v_patch
    is_active = np.zeros(n_faces, dtype=bool)
    is_active[non_degen] = True
    kept_orig_idx = np.flatnonzero(~is_active)
    if len(sub_tris):
        remesh_faces = np.concatenate([f_patch[kept_orig_idx], v_map[sub_tris]])
        birth = np.concatenate([kept_orig_idx, sub_birth])
    else:
        remesh_faces = f_patch[kept_orig_idx]
        birth = kept_orig_idx
    return remesh_verts, remesh_faces, inter_pairs, birth


def grow_regions(verts: np.ndarray, faces: np.ndarray, is_seed: np.ndarray, is_candidate: np.ndarray) -> np.ndarray:
    """Faces connected to a seed through edges of faces that are seeds or candidates."""
    edges = np.sort(np.stack([faces, np.roll(faces, -1, axis=1)], axis=2).reshape((-1, 2)), axis=1)
    keys = edges[:, 0] * len(verts) + edges[:, 1]
    order = np.argsort(keys, kind="stable")
    is_pair = keys[order][1:] == keys[order][:-1]
    faces_a, faces_b = order[:-1][is_pair] // 3, order[1:][is_pair] // 3
    is_member = is_seed | is_candidate
    is_kept = is_member[faces_a] & is_member[faces_b]
    labels = _union_find_min_rep(len(faces), faces_a[is_kept], faces_b[is_kept])
    return np.isin(labels, np.unique(labels[is_seed])) & is_member


def find_slivers_subset(
    verts: np.ndarray, faces: np.ndarray, depth: float, subset_mask: np.ndarray | None = None
) -> SliverMasks:
    """Single-BVH 2-probe-first sliver detection, optionally restricted to subset_mask faces."""
    tris = verts[faces]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas2 = np.linalg.norm(normals, axis=1)
    diag = np.linalg.norm(np.ptp(verts, axis=0))
    is_valid = areas2 > 2.0 * (_SLIVER_AREA_REL * diag) ** 2
    if subset_mask is not None:
        is_valid = is_valid & subset_mask
    normals[is_valid] /= areas2[is_valid, None]
    probes = np.minimum(_SLIVER_PROBE_REL * np.sqrt(0.5 * areas2), get_resolution(diag))
    centers = tris.mean(axis=1)
    v_idx = np.flatnonzero(is_valid)
    is_thin_solid = np.zeros(len(faces), dtype=bool)
    is_thin_empty = np.zeros(len(faces), dtype=bool)
    is_depth_solid = np.zeros(len(faces), dtype=bool)
    is_depth_empty = np.zeros(len(faces), dtype=bool)
    if len(v_idx):
        bvh = build_bvh(tris.min(axis=1), tris.max(axis=1))
        c_v = centers[v_idx]
        n_v = normals[v_idx]
        p_v = probes[v_idx, None] * n_v
        w_p = winding_numbers(
            verts, faces, np.concatenate([c_v + p_v, c_v - p_v]), assume_closed=True, bvh=bvh, triangles=tris
        )
        n_valid = len(v_idx)
        is_thin_solid[v_idx] = w_p[n_valid:] < 0.5
        is_thin_empty[v_idx] = (w_p[:n_valid] > 0.5) & ~is_thin_solid[v_idx]
        if is_thin_solid.any() or is_thin_empty.any():
            cand_mask = is_thin_solid | is_thin_empty
            for _ in range(8):
                is_ring_vert = np.zeros(len(verts), dtype=bool)
                is_ring_vert[faces[cand_mask]] = True
                nxt = is_ring_vert[faces].any(axis=1)
                if np.array_equal(nxt, cand_mask):
                    break
                cand_mask = nxt
            d_idx = np.flatnonzero(is_valid & cand_mask)
            if len(d_idx):
                centers_d = centers[d_idx]
                delta_v = depth * normals[d_idx]
                w_d = winding_numbers(
                    verts,
                    faces,
                    np.concatenate([centers_d + delta_v, centers_d - delta_v]),
                    assume_closed=True,
                    bvh=bvh,
                    triangles=tris,
                )
                n_depth = len(d_idx)
                is_depth_solid[d_idx] = w_d[n_depth:] < 0.5
                is_depth_empty[d_idx] = (w_d[:n_depth] > 0.5) & ~is_depth_solid[d_idx]
    return SliverMasks(is_thin_solid, is_thin_empty, is_depth_solid, is_depth_empty)


def _classify_remesh_components(
    verts: np.ndarray,
    faces: np.ndarray,
    remesh_verts: np.ndarray,
    remesh_faces: np.ndarray,
    sub_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return a boolean mask over the target remesh faces selecting outer boundary components."""
    target_faces = remesh_faces[sub_mask] if sub_mask is not None else remesh_faces
    sub_tris = remesh_verts[target_faces]
    sub_n = np.cross(sub_tris[:, 1] - sub_tris[:, 0], sub_tris[:, 2] - sub_tris[:, 0])
    sub_area2 = np.linalg.norm(sub_n, axis=1)
    sub_comp = face_components(remesh_faces, only_degree2=True, mask=sub_mask)
    n_comp = int(sub_comp.max()) + 1 if len(sub_comp) else 0
    rep_face_idx = np.full(n_comp, -1, dtype=np.int64)
    rep_area = np.full(n_comp, -1.0, dtype=np.float64)
    for i_sub in range(len(target_faces)):
        cid = sub_comp[i_sub]
        area2 = sub_area2[i_sub]
        if area2 > rep_area[cid]:
            rep_area[cid] = area2
            rep_face_idx[cid] = i_sub
    # Only probe a component with a nondegenerate representative face
    diag = np.linalg.norm(np.ptp(verts, axis=0))
    valid_area2_eps = (1e-15 * diag) ** 2
    is_valid_comp = rep_area > valid_area2_eps
    is_keep_comp = np.zeros(n_comp, dtype=bool)
    if is_valid_comp.any():
        rep_idx = rep_face_idx[is_valid_comp]
        rep_area2 = sub_area2[rep_idx]
        # The lower bound keeps probes off the plane of very small triangles
        probe_rel = 1e-7
        probe_min = 1e-12 * diag
        probe_dist = np.maximum(probe_rel * np.sqrt(0.5 * rep_area2), probe_min)
        off = (probe_dist / rep_area2)[:, None] * sub_n[rep_idx]
        centers_rep = sub_tris[rep_idx].mean(axis=1)
        probes = np.concatenate([centers_rep + off, centers_rep - off])
        winding = winding_numbers(verts, faces, probes, assume_closed=True)
        n_rep = len(centers_rep)
        is_keep_comp[is_valid_comp] = (winding[:n_rep] < 0.5) & (winding[n_rep:] > 0.5)
    return is_keep_comp[sub_comp]


def local_repair_by_moves(
    verts: np.ndarray,
    faces: np.ndarray,
    slivers: SliverMasks,
    depth: float,
    resolution: float,
    config: FusionConfig = DEFAULT_CONFIG,
    *,
    use_region_normals: bool = False,
) -> RepairResult:
    """Move sliver regions outward/inward and locally remesh + clean self-intersections."""
    is_region = grow_regions(verts, faces, slivers.is_thin_solid, slivers.is_depth_solid) | grow_regions(
        verts, faces, slivers.is_thin_empty, slivers.is_depth_empty
    )
    normal_faces = faces[is_region] if use_region_normals else faces
    tris = verts[normal_faces]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    vn = np.zeros_like(verts)
    va = np.zeros(len(verts))
    for k in range(3):
        np.add.at(vn, normal_faces[:, k], normals)
        np.add.at(va, normal_faces[:, k], np.linalg.norm(normals, axis=1))
    idx = np.unique(faces[is_region])
    verts = verts.copy()
    va_idx = va[idx]
    is_pos = va_idx > 0.0
    verts[idx[is_pos]] += depth * vn[idx[is_pos]] / va_idx[is_pos, None]

    moved_v = np.zeros(len(verts), dtype=bool)
    moved_v[idx] = True
    moved_f = moved_v[faces].any(axis=1)
    tri_lo = verts[faces].min(axis=1)
    tri_hi = verts[faces].max(axis=1)
    # Pad moved-face boxes at the weld scale so touching neighbors enter the active patch
    patch_bbox_pad = config.weld_rel * resolution
    active = faces_overlapping_boxes(tri_lo, tri_hi, tri_lo[moved_f] - patch_bbox_pad, tri_hi[moved_f] + patch_bbox_pad)
    # Large active sets or patches use the global exact union to bound local work
    active_face_frac = 0.35
    patch_face_frac = 0.45
    if active.sum() < active_face_frac * len(faces):
        ring_v = np.zeros(len(verts), dtype=bool)
        ring_v[faces[active]] = True
        patch_mask = ring_v[faces].any(axis=1)
        if patch_mask.sum() < patch_face_frac * len(faces):
            patch_faces = faces[patch_mask]
            patch_v_ids, inv = np.unique(patch_faces, return_inverse=True)
            v_patch = verts[patch_v_ids]
            f_patch = inv.reshape((-1, 3))
            remesh_verts, remesh_faces, inter_pairs, birth = _exact_remesh_self_intersections(v_patch, f_patch)
            if len(inter_pairs) == 0:
                # Moving the sliver vertices did not intersect any opposing wall: collapse/flip stuck needles within
                # the fallback displacement budget so acute-corner needles do not stall repair.
                v_cand, f_cand = remove_needles(
                    verts, faces, config.needle_rel * resolution, config.fallback_move_rel * resolution
                )
                v_cand, f_cand = split_pinches(v_cand, f_cand, config.weld_rel * resolution)
                return RepairResult(v_cand, f_cand, None, None)
            active_in_patch = active[patch_mask]
            inter_local = np.zeros(len(f_patch), dtype=bool)
            inter_local[inter_pairs.ravel()] = True
            if not np.any(inter_local & ~active_in_patch):
                sub_mask = active_in_patch[birth]
                sub_faces = remesh_faces[sub_mask]
                is_keep_sub = _classify_remesh_components(verts, faces, remesh_verts, remesh_faces, sub_mask)
                kept_patch = np.concatenate([remesh_faces[~sub_mask], sub_faces[is_keep_sub]])
                n_orig = len(patch_v_ids)
                used_idx = np.unique(kept_patch)
                remap = np.full(len(remesh_verts), -1, dtype=np.int64)
                is_orig = used_idx < n_orig
                remap[used_idx[is_orig]] = patch_v_ids[used_idx[is_orig]]
                new_idx = used_idx[~is_orig]
                if len(new_idx):
                    remap[new_idx] = np.arange(len(verts), len(verts) + len(new_idx))
                    v_comb = np.concatenate([verts, remesh_verts[new_idx]])
                else:
                    v_comb = verts
                f_comb = np.concatenate([faces[~patch_mask], remap[kept_patch]])
                v_cand, f_cand = split_pinches(v_comb, f_comb, config.weld_rel * resolution)
                if is_closed_oriented_edges(f_cand):
                    kp_tris = v_comb[remap[kept_patch]]
                    kp_lo = kp_tris.min(axis=1)
                    kp_hi = kp_tris.max(axis=1)
                    v_cand, f_cand = remove_needles(
                        v_cand,
                        f_cand,
                        config.needle_rel * resolution,
                        config.move_rel * resolution,
                    )
                    v_cand, f_cand = split_pinches(v_cand, f_cand, config.weld_rel * resolution)
                    if is_closed_oriented_edges(f_cand):
                        return RepairResult(
                            v_cand,
                            f_cand,
                            kp_lo - config.repair_box_pad_rel * resolution,
                            kp_hi + config.repair_box_pad_rel * resolution,
                        )
    # Local patch repair left self-intersections or exceeded the patch cap: escalate to global exact self-union
    remesh_verts, remesh_faces, inter_pairs, _ = _exact_remesh_self_intersections(verts, faces)
    if len(inter_pairs):
        is_keep_face = _classify_remesh_components(verts, faces, remesh_verts, remesh_faces)
        kept_faces = remesh_faces[is_keep_face]
        used_idx, inv_idx = np.unique(kept_faces, return_inverse=True)
        v_full, f_full = remesh_verts[used_idx], inv_idx.reshape((-1, 3))
    else:
        v_full, f_full = verts, faces
    v_full, f_full = split_pinches(v_full, f_full, config.weld_rel * resolution)
    v_full, f_full = remove_needles(v_full, f_full, config.needle_rel * resolution, config.move_rel * resolution)
    v_full, f_full = split_pinches(v_full, f_full, config.weld_rel * resolution)
    return RepairResult(v_full, f_full, None, None)
