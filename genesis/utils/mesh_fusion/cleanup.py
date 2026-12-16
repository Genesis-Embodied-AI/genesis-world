"""Surface cleanup and manifold validation after the boolean union."""

import igl
import manifold3d as m3d
import numpy as np

from .bvh import build_bvh, faces_overlapping_boxes, winding_numbers
from .cavities import fill_cavities
from .config import (
    FALLBACK_MOVE_REL,
    MAX_REPAIR_PASSES,
    MOVE_REL,
    NEEDLE_REL,
    REPAIR_BOX_PAD_REL,
    SLIVER_REL,
    WELD_REL,
    get_resolution,
)
from .needles import (
    face_components,
    is_closed_oriented_edges,
    remove_needles,
    split_pinches,
)

# Relative minimum triangle area and normal-probe offset used to detect thin slits and fins.
_SLIVER_AREA_REL = 1e-9
_SLIVER_PROBE_REL = 1e-3
# Pad factor applied to each connected sliver component when building convex repair hulls.
_SLIVER_HULL_PAD_MULT = 1.5
# Six axis-aligned unit offsets used to pad sliver vertices into transverse convex hulls.
_AXIS_OFFSETS = np.array(
    [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
    dtype=np.float64,
)


def _find_sliver_seeds(verts: np.ndarray, faces: np.ndarray, subset_mask: np.ndarray | None = None) -> np.ndarray:
    """Return a boolean mask of faces whose thin inward or outward probe lands on the wrong side of the surface."""
    n_faces = len(faces)
    is_sliver = np.zeros(n_faces, dtype=bool)
    tris = verts[faces]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas2 = np.linalg.norm(normals, axis=1)
    diag = np.linalg.norm(np.ptp(verts, axis=0))
    is_valid = areas2 > 2.0 * (_SLIVER_AREA_REL * diag) ** 2
    if subset_mask is not None:
        is_valid &= subset_mask
    valid_idx = np.flatnonzero(is_valid)
    if not len(valid_idx):
        return is_sliver
    dist = np.minimum(_SLIVER_PROBE_REL * np.sqrt(0.5 * areas2[valid_idx]), get_resolution(diag))
    offset = (dist / areas2[valid_idx])[:, None] * normals[valid_idx]
    centers = tris[valid_idx].mean(axis=1)
    probes = np.concatenate([centers + offset, centers - offset])
    bvh = build_bvh(tris.min(axis=1), tris.max(axis=1))
    winding = winding_numbers(verts, faces, probes, assume_closed=True, bvh=bvh, triangles=tris)
    n_valid = len(valid_idx)
    is_thin_solid = winding[n_valid:] < 0.5
    is_thin_empty = (winding[:n_valid] > 0.5) & ~is_thin_solid
    is_sliver[valid_idx] = is_thin_solid | is_thin_empty
    return is_sliver


def _repair_slivers(
    verts: np.ndarray,
    faces: np.ndarray,
    seed_mask: np.ndarray,
    depth: float,
    resolution: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Union padded convex hulls over connected sliver components via manifold3d, then clean needles and pinches."""
    comp = face_components(faces, only_degree2=False, mask=seed_mask)
    sel_faces = faces[seed_mask]
    n_comp = int(comp.max()) + 1 if len(comp) else 0
    pad_offs = _AXIS_OFFSETS * (_SLIVER_HULL_PAD_MULT * depth)
    patches = []
    box_lo = []
    box_hi = []
    for i_c in range(n_comp):
        pts = verts[np.unique(sel_faces[comp == i_c])]
        padded = (pts[:, None, :] + pad_offs[None, :, :]).reshape((-1, 3))
        hull = m3d.Manifold.hull_points(padded)
        if hull.status() == m3d.Error.NoError and not hull.is_empty():
            patches.append(hull)
            box_lo.append(padded.min(axis=0))
            box_hi.append(padded.max(axis=0))

    base = None
    if patches:
        try:
            candidate = m3d.Manifold(
                m3d.Mesh64(
                    vert_properties=np.ascontiguousarray(verts, dtype=np.float64),
                    tri_verts=np.ascontiguousarray(faces, dtype=np.uint32),
                )
            )
            if candidate.status() == m3d.Error.NoError:
                base = candidate
        except m3d.ManifoldError:
            base = None

    if base is None or not patches:
        v_cand, f_cand = remove_needles(verts, faces, NEEDLE_REL * resolution, FALLBACK_MOVE_REL * resolution)
        v_cand, f_cand = split_pinches(v_cand, f_cand, WELD_REL * resolution)
        return v_cand, f_cand, None, None

    out = m3d.Manifold.batch_boolean([base] + patches, m3d.OpType.Add).to_mesh64()
    v_out = np.asarray(out.vert_properties[:, :3], dtype=np.float64)
    f_out = np.asarray(out.tri_verts, dtype=np.int64)
    v_out, f_out = split_pinches(v_out, f_out, WELD_REL * resolution)
    v_out, f_out = remove_needles(v_out, f_out, NEEDLE_REL * resolution, MOVE_REL * resolution)
    v_out, f_out = split_pinches(v_out, f_out, WELD_REL * resolution)
    box_pad = REPAIR_BOX_PAD_REL * resolution
    return v_out, f_out, np.asarray(box_lo, dtype=np.float64) - box_pad, np.asarray(box_hi, dtype=np.float64) + box_pad


def cleanup_surface(
    initial_v: np.ndarray,
    initial_f: np.ndarray,
    max_gap: float,
    resolution: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Split pinches, remove needles, repair thin slivers, and fill cavities until manifold."""
    verts_split, faces_split = split_pinches(initial_v.copy(), initial_f.copy(), 0.0)
    clean_v, clean_f = remove_needles(verts_split, faces_split, NEEDLE_REL * resolution, MOVE_REL * resolution)
    vertices, faces = split_pinches(clean_v.copy(), clean_f.copy(), WELD_REL * resolution)
    is_unchanged = (
        len(vertices) == len(clean_v)
        and len(faces) == len(clean_f)
        and np.array_equal(faces, clean_f)
        and np.array_equal(vertices, clean_v)
    )
    if not is_unchanged:
        vertices, faces = remove_needles(vertices, faces, NEEDLE_REL * resolution, MOVE_REL * resolution)
    vertices, faces = split_pinches(vertices, faces, WELD_REL * resolution)
    if len(faces) == 0:
        return None
    sliver_depth = SLIVER_REL * resolution
    check_lo = check_hi = None
    has_slivers = True
    for i_pass in range(MAX_REPAIR_PASSES + 1):
        if len(faces) == 0:
            return None
        if check_lo is None:
            slivers = _find_sliver_seeds(vertices, faces, None)
            is_full = True
        else:
            f_tris = vertices[faces]
            sub_mask = faces_overlapping_boxes(f_tris.min(axis=1), f_tris.max(axis=1), check_lo, check_hi)
            slivers = _find_sliver_seeds(vertices, faces, sub_mask)
            is_full = False
        if not slivers.any():
            if is_full:
                has_slivers = False
                break
            slivers = _find_sliver_seeds(vertices, faces, None)
            if not slivers.any():
                has_slivers = False
                break
        if i_pass == MAX_REPAIR_PASSES:
            break
        vertices, faces, check_lo, check_hi = _repair_slivers(vertices, faces, slivers, sliver_depth, resolution)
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
    if not igl.is_vertex_manifold(faces).all():
        return False, "a vertex is shared by several fans of faces (non-manifold vertex)"
    if not check_slivers:
        return True, ""
    if _find_sliver_seeds(verts, faces).any():
        return False, "a face has solid on both sides, or empty space on both sides (inner face, slit or fin)"
    return True, ""
