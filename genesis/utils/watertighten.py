"""Watertight wrap of a triangle soup via SDF dual contouring + feature-preserving quadric-error decimation.

The main entrypoint is `watertighten_mesh`; see its docstring for the algorithm steps, parameter meanings, and the
adaptive defaults.
"""

import numpy as np

import igl
import numba as nb

import genesis as gs
from genesis.utils.mesh import get_faces_crossing, get_faces_inner, get_shell_volumes, get_wall_thickness
from genesis.utils.misc import unique_rows


# SDF grid `pitch` is picked as `max(feature_size * PITCH_FEATURE_FRACTION, bbox_diag / MAX_CELLS_AXIS)`, clamped to the
# `[MIN_PITCH_ABS, MAX_ALPHA / PITCH_RATIO]` interval. When the bbox-ratio cap fires we warn that sub-pitch features are
# lost. `alpha = pitch * PITCH_RATIO` keeps the iso-surface always between adjacent grid samples.
MIN_PITCH_ABS = 2e-4
MAX_ALPHA = 0.05
MAX_CELLS_AXIS = 450
PITCH_FEATURE_FRACTION = 0.4
PITCH_RATIO = 1.5
# Low quantile so a small rim region inside a bulkier asset still drives the pitch. The strict minimum is avoided so
# degenerate / grazing / open-shell rays cannot pull the estimate to zero.
FEATURE_SIZE_QUANTILE = 0.1


# ===============================================================================================================
# Numpy / numba vector helpers
# ===============================================================================================================

# Cube corner offsets: 8 corners at the unit cube corners. Edge endpoints: 12 (c0, c1) pairs into the corners array.
# Corners 0..7 are at (0,0,0), (1,0,0), (1,1,0), (0,1,0), (0,0,1), (1,0,1), (1,1,1), (0,1,1).
_CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=np.int32,
)
_EDGE_ENDPOINTS = np.array(
    [(0, 1), (1, 2), (3, 2), (0, 3), (4, 5), (5, 6), (7, 6), (4, 7), (0, 4), (1, 5), (2, 6), (3, 7)],
    dtype=np.int32,
)


def _batched_solve3x3(A: np.ndarray, b: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Solve a batch of symmetric 3x3 systems with per-row fallback on singular blocks.

    Do not replace `np.linalg.solve` here with a numba cofactor loop: the per-row float rounding order differs from
    numpy's LU decomp, and non-convex collision simulations are sensitive to that. The `b[..., None]` / `[..., 0]`
    dance is needed because `np.linalg.solve` treats a 2D RHS as a matrix `(M, K)`, not a stack of column vectors.
    """
    det = np.linalg.det(A)
    ok = np.abs(det) > 1e-12
    out = fallback.copy()
    if ok.any():
        out[ok] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
    return out


# ===============================================================================================================
# Separable 3D Gaussian blur
# ===============================================================================================================


@nb.jit(nopython=True, cache=True)
def _gaussian_axis(field: np.ndarray, kernel: np.ndarray, line_mask: np.ndarray) -> None:
    """Convolve in place the selected lines of a 3D grid along its first axis, with nearest boundary."""
    n = field.shape[0]
    half = kernel.shape[0] // 2
    line = np.empty(n, dtype=field.dtype)
    for j in range(field.shape[1]):
        for k in range(field.shape[2]):
            if not line_mask[j, k]:
                continue
            for i in range(n):
                acc = 0.0
                for t in range(kernel.shape[0]):
                    acc += field[min(max(i + t - half, 0), n - 1), j, k] * kernel[t]
                line[i] = acc
            field[:, j, k] = line


def _dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilate a boolean mask by a cubic structuring element, one axis after the other."""
    for axis in range(mask.ndim):
        # Contiguous along the shifted axis, which makes the shifted ORs several times faster.
        moved = np.moveaxis(mask, axis, 0).copy()
        dilated = moved.copy()
        for shift in range(1, radius + 1):
            dilated[shift:] |= moved[:-shift]
            dilated[:-shift] |= moved[shift:]
        mask = np.moveaxis(dilated, 0, axis)
    return mask


def gaussian_blur_3d(field: np.ndarray, sigma: float, active_mask: np.ndarray) -> None:
    """Blur a 3D grid in place by a separable Gaussian, exactly around its active cells.

    `sigma` is the width of the Gaussian in cells. A grid line keeps its values when it passes farther than the kernel
    radius plus one cell from every cell of `active_mask`.
    """
    if sigma <= 0.0:
        return
    radius = max(1, int(4.0 * sigma + 0.5))
    x = np.arange(-radius, radius + 1, dtype=field.dtype)
    kernel = np.exp(-(x**2) / (2.0 * sigma**2))
    kernel /= kernel.sum()
    for axis in range(3):
        # Lines padded by one more cell than the radius, so that the passes along the next axes and the central
        # differences of the gradient read blurred values alone.
        line_mask = _dilate_mask(active_mask.any(axis=axis), radius + 1)
        _gaussian_axis(np.moveaxis(field, axis, 0), kernel, line_mask)


# ===============================================================================================================
# SDF gradient (central differences)
# ===============================================================================================================


@nb.jit(nopython=True, cache=True)
def _sample_gradient(field: np.ndarray, idx: np.ndarray, pitch: float) -> np.ndarray:
    """Central-difference gradient of a C-contiguous 3D grid at integer grid indices, one-sided on its boundary."""
    inv = 1.0 / pitch
    values = field.reshape(-1)
    strides = (field.shape[1] * field.shape[2], field.shape[2], 1)
    grad = np.empty((idx.shape[0], 3), dtype=field.dtype)
    for r in range(idx.shape[0]):
        i_flat = (idx[r, 0] * field.shape[1] + idx[r, 1]) * field.shape[2] + idx[r, 2]
        for d in range(3):
            i_lo = i_flat - strides[d] if idx[r, d] > 0 else i_flat
            i_hi = i_flat + strides[d] if idx[r, d] < field.shape[d] - 1 else i_flat
            grad[r, d] = (values[i_hi] - values[i_lo]) * (0.5 * inv if i_hi - i_lo == 2 * strides[d] else inv)
    return grad


# ===============================================================================================================
# Dual contouring iso-surface extraction (vectorised over active cells)
# ===============================================================================================================

# Cube faces in a canonical cyclic corner order chosen so the shared face of two neighbouring cells is traversed over
# the same world corners (a cell's +x face matches its +x neighbour's -x face, and so on). That makes the contour
# pairing below a pure function of the face's corner signs, hence identical for both cells - which is what keeps the
# dual mesh manifold across cell boundaries. Each face lists its 4 corners and the 4 edges joining consecutive corners
# (face edge `k` joins corner `k` and corner `k+1`).
_FACE_CORNERS = np.array(
    [[0, 3, 7, 4], [1, 2, 6, 5], [0, 1, 5, 4], [3, 2, 6, 7], [0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32
)
_FACE_EDGES = np.array(
    [[3, 11, 7, 8], [1, 10, 5, 9], [0, 9, 4, 8], [2, 10, 6, 11], [0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32
)


def _union_find_root(parent: list, node: int) -> int:
    """Path-halving find for the import-time edge-component union-find."""
    while parent[node] != node:
        parent[node] = parent[parent[node]]
        node = parent[node]
    return node


def _union_find_merge(parent: list, first: int, second: int) -> None:
    """Merge two union-find sets, keeping the lower index as the root."""
    root_first, root_second = _union_find_root(parent, first), _union_find_root(parent, second)
    if root_first != root_second:
        parent[max(root_first, root_second)] = min(root_first, root_second)


def _build_edge_component_table() -> tuple[np.ndarray, np.ndarray]:
    """Label, per cube sign-configuration (256 of them), the connected surface component of each of the 12 cube edges
    (-1 when the edge is inactive), and count the components per configuration.

    Two active (sign-changing) edges are connected when a cube face links them by its marching-cubes contour: a face
    with exactly two active edges links those two; a saddle face (four active edges, corners alternating in sign) is
    split into two contour segments around two diagonal corners, chosen purely from the first corner's sign so the two
    cells sharing the face split it identically. Manifold dual contouring then emits one vertex per component, which
    removes the 4-face edges a single-vertex-per-cell scheme leaves where the wrap self-touches.
    """
    edge_component = np.full((256, 12), -1, dtype=np.int32)
    n_components = np.zeros(256, dtype=np.int32)
    for config in range(256):
        corner_inside = [(config >> corner) & 1 for corner in range(8)]
        edge_active = [
            corner_inside[_EDGE_ENDPOINTS[edge, 0]] != corner_inside[_EDGE_ENDPOINTS[edge, 1]] for edge in range(12)
        ]
        parent = list(range(12))
        for face in range(6):
            corners = _FACE_CORNERS[face]
            edges = _FACE_EDGES[face]
            active_face_edges = [int(edges[k]) for k in range(4) if edge_active[edges[k]]]
            if len(active_face_edges) == 2:
                _union_find_merge(parent, active_face_edges[0], active_face_edges[1])
            elif len(active_face_edges) == 4:
                # Saddle: pair the contour around two diagonal corners - corners 0 and 2 when corner 0 is inside, else
                # corners 1 and 3. A pure function of the (shared) corner signs, so neighbouring cells agree.
                if corner_inside[corners[0]]:
                    _union_find_merge(parent, int(edges[3]), int(edges[0]))
                    _union_find_merge(parent, int(edges[1]), int(edges[2]))
                else:
                    _union_find_merge(parent, int(edges[0]), int(edges[1]))
                    _union_find_merge(parent, int(edges[2]), int(edges[3]))
        component_of_root = {}
        for edge in range(12):
            if edge_active[edge]:
                root = _union_find_root(parent, edge)
                if root not in component_of_root:
                    component_of_root[root] = len(component_of_root)
                edge_component[config, edge] = component_of_root[root]
        n_components[config] = len(component_of_root)
    return edge_component, n_components


_EDGE_COMPONENT, _N_COMPONENTS = _build_edge_component_table()


@nb.jit(nopython=True, cache=True)
def _find_active_cells(field: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the cells of a 3D grid whose corners lie on both sides of a level, and the bitmask of their inner corners.

    The first pass counts the cells and the second one fills them in, which spares any temporary the size of the grid.
    """
    n_cells = 0
    cell = np.empty((0, 3), dtype=np.int32)
    cell_config = np.empty(0, dtype=np.int64)
    for i_pass in range(2):
        if i_pass == 1:
            cell = np.empty((n_cells, 3), dtype=np.int32)
            cell_config = np.empty(n_cells, dtype=np.int64)
            n_cells = 0
        for i in range(field.shape[0] - 1):
            for j in range(field.shape[1] - 1):
                for k in range(field.shape[2] - 1):
                    config = 0
                    for corner in range(8):
                        if field[i + _CORNERS[corner, 0], j + _CORNERS[corner, 1], k + _CORNERS[corner, 2]] < level:
                            config |= 1 << corner
                    if config != 0 and config != 255:
                        if i_pass == 1:
                            cell[n_cells, 0] = i
                            cell[n_cells, 1] = j
                            cell[n_cells, 2] = k
                            cell_config[n_cells] = config
                        n_cells += 1
    return cell, cell_config


def _extract_dual_contour_mesh(
    field: np.ndarray, level: float, pitch: float, origin: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Manifold dual contouring: one QEF-solved vertex per connected surface component in each active cell + quads per
    sign-changing axis-aligned grid edge.

    A vertex per component (rather than one per cell) keeps the output 2-manifold where the iso-surface self-touches
    inside a cell - a single shared vertex there would leave grid-edge quads meeting at a 4-face edge. Vectorised over
    active cells: each of the 12 cube edges contributes one batched gather, then its iso-crossing is scattered (via
    `np.bincount`) into the component vertex that owns it in each cell; the per-vertex 3x3 QEF solve is one batched
    `np.linalg.solve` (with cell-centre regularisation so coplanar-crossing cells stay well-defined); face emission is
    three slicing passes (one per axis). Flat features land flat regardless of grid orientation (in contrast to naive
    surface nets, which jitters on diagonal walls). Also returns each vertex's owning cell center, whose dual surface
    forms an embedded axis-aligned lattice used as a fallback where QEF or reprojection folds a face.
    """
    shape = field.shape
    cell, cell_config = _find_active_cells(field, level)
    n_active = cell.shape[0]
    if n_active == 0:
        empty_v = np.zeros((0, 3), dtype=np.float64)
        return empty_v, np.zeros((0, 3), dtype=np.int32), empty_v.copy()
    # Each active cell owns one vertex per surface component. `cell_vertex_base` is a cell's first global vertex index;
    # `_EDGE_COMPONENT` maps an active cube edge to its cell-local component, so base + component is the global vertex.
    component_count = _N_COMPONENTS[cell_config]
    cell_vertex_base = np.zeros(n_active, dtype=np.int64)
    np.cumsum(component_count[:-1], out=cell_vertex_base[1:])
    n_verts = int(component_count.sum())
    # (i, j, k) -> active-cell index, used by face emission and edge gathers.
    cell_id = np.full((shape[0] - 1, shape[1] - 1, shape[2] - 1), -1, dtype=np.int32)
    cell_id[cell[:, 0], cell[:, 1], cell[:, 2]] = np.arange(n_active, dtype=np.int32)
    # Global vertex owning each active cube edge of each cell (-1 for inactive edges, never read by face emission).
    cell_edge_vertex = cell_vertex_base[:, None] + _EDGE_COMPONENT[cell_config]
    # Per-vertex owning cell, for the cell-centre regularisation and the bounds check below.
    vertex_cell = np.repeat(np.arange(n_active, dtype=np.int32), component_count)

    # Gather every active edge's iso-crossing (position + interpolated unit normal) along with the global vertex it
    # feeds, then accumulate the per-vertex QEF in one pass. `A` is the 3x3 outer-product sum, `b` is the (A . crossing)
    # sum projected on the normal, `crossing_sum` is the sum of the crossing positions and
    # `crossing_count` the active-edge count. Appending in cube-edge order keeps each vertex's accumulation order fixed.
    edge_vertex_parts = []
    edge_normal_parts = []
    edge_position_parts = []
    for edge in range(12):
        off0 = _CORNERS[_EDGE_ENDPOINTS[edge, 0]]
        off1 = _CORNERS[_EDGE_ENDPOINTS[edge, 1]]
        idx0 = cell + off0  # (n_active, 3) corner-0 grid indices for this edge
        idx1 = cell + off1
        f0 = field[idx0[:, 0], idx0[:, 1], idx0[:, 2]]
        f1 = field[idx1[:, 0], idx1[:, 1], idx1[:, 2]]
        mask = (f0 < level) != (f1 < level)
        if not mask.any():
            continue
        denom = np.where(f1 == f0, 1.0, f1 - f0)
        t = np.where(mask, (level - f0) / denom, 0.0)
        # Iso-crossing position in world units: origin + (grid_index + offset0 + t * (offset1 - offset0)) * pitch.
        position = origin + (idx0 + t[:, None] * (off1 - off0)) * pitch
        # Gradient linearly interpolated between the two corners, sampled at the active edges alone.
        g0 = _sample_gradient(field, idx0[mask], pitch)
        g1 = _sample_gradient(field, idx1[mask], pitch)
        normal = g0 + t[mask][:, None] * (g1 - g0)
        gnorm = np.linalg.norm(normal, axis=1)
        valid = gnorm > 1e-12
        if not valid.any():
            continue
        # Active edges have a non-negative component, so `cell_edge_vertex` is a real global vertex where `valid`.
        edge_vertex_parts.append(cell_edge_vertex[mask, edge][valid])
        edge_normal_parts.append(normal[valid] / gnorm[valid, None])
        edge_position_parts.append(position[mask][valid])

    A = np.zeros((n_verts, 3, 3), dtype=np.float64)
    b = np.zeros((n_verts, 3), dtype=np.float64)
    crossing_sum = np.zeros((n_verts, 3), dtype=np.float64)
    crossing_count = np.zeros(n_verts, dtype=np.float64)
    if edge_vertex_parts:
        edge_vertex = np.concatenate(edge_vertex_parts)
        edge_normal = np.concatenate(edge_normal_parts)
        edge_position = np.concatenate(edge_position_parts)
        projection = np.einsum("ij,ij->i", edge_normal, edge_position)
        for row in range(3):
            for col in range(3):
                A[:, row, col] = np.bincount(edge_vertex, edge_normal[:, row] * edge_normal[:, col], minlength=n_verts)
            b[:, row] = np.bincount(edge_vertex, edge_normal[:, row] * projection, minlength=n_verts)
            crossing_sum[:, row] = np.bincount(edge_vertex, edge_position[:, row], minlength=n_verts)
        crossing_count = np.bincount(edge_vertex, minlength=n_verts).astype(np.float64)

    # Regularise toward the owning cell's center so the solve stays well-defined where all crossings lie on one plane.
    cell_center = origin + (cell[vertex_cell] + 0.5) * pitch
    reg = 1e-3
    A[:, 0, 0] += reg
    A[:, 1, 1] += reg
    A[:, 2, 2] += reg
    b += reg * cell_center
    fallback_center = np.divide(
        crossing_sum, crossing_count[:, None], out=cell_center.copy(), where=crossing_count[:, None] > 0
    )
    pos = _batched_solve3x3(A, b, fallback_center)
    # Clamping an out-of-cell solution can put vertices from adjacent cells on the same face and fold the
    # surface during reprojection. The mean of the edge crossings lies inside the cell on a planar patch.
    cell_min = origin + cell[vertex_cell] * pitch
    outside = ((pos < cell_min) | (pos > cell_min + pitch)).any(axis=1)
    pos[outside] = fallback_center[outside]
    verts = np.ascontiguousarray(pos, dtype=np.float64)

    # Face emission. For each axis-aligned grid edge with a sign change, connect the four surrounding cells; in each
    # cell use the vertex of the component that owns the cube edge coinciding with that grid edge (the cube edge index
    # differs per cell, listed per axis below). The winding flips with the field sign so the outward normal points from
    # `inside` to `outside`.
    faces_axes = []
    # Axis 0: x-edges from (i, j, k) to (i+1, j, k); the four incident cells see them as cube edges 6, 4, 0, 2.
    face_lo = field[:-1, 1:-1, 1:-1]
    face_hi = field[1:, 1:-1, 1:-1]
    crossing = (face_lo < level) != (face_hi < level)
    if crossing.any():
        ii, jj, kk = np.where(crossing)
        below = face_lo[ii, jj, kk] < level
        v0 = cell_edge_vertex[cell_id[ii, jj, kk], 6]
        v1 = cell_edge_vertex[cell_id[ii, jj + 1, kk], 4]
        v2 = cell_edge_vertex[cell_id[ii, jj + 1, kk + 1], 0]
        v3 = cell_edge_vertex[cell_id[ii, jj, kk + 1], 2]
        faces_axes.append(_emit_quads(v0, v1, v2, v3, below, verts))
    # Axis 1: y-edges from (i, j, k) to (i, j+1, k); the four incident cells see them as cube edges 5, 1, 3, 7.
    face_lo = field[1:-1, :-1, 1:-1]
    face_hi = field[1:-1, 1:, 1:-1]
    crossing = (face_lo < level) != (face_hi < level)
    if crossing.any():
        ii, jj, kk = np.where(crossing)
        below = face_lo[ii, jj, kk] < level
        v0 = cell_edge_vertex[cell_id[ii, jj, kk], 5]
        v1 = cell_edge_vertex[cell_id[ii, jj, kk + 1], 1]
        v2 = cell_edge_vertex[cell_id[ii + 1, jj, kk + 1], 3]
        v3 = cell_edge_vertex[cell_id[ii + 1, jj, kk], 7]
        faces_axes.append(_emit_quads(v0, v1, v2, v3, below, verts))
    # Axis 2: z-edges from (i, j, k) to (i, j, k+1); the four incident cells see them as cube edges 10, 11, 8, 9.
    face_lo = field[1:-1, 1:-1, :-1]
    face_hi = field[1:-1, 1:-1, 1:]
    crossing = (face_lo < level) != (face_hi < level)
    if crossing.any():
        ii, jj, kk = np.where(crossing)
        below = face_lo[ii, jj, kk] < level
        v0 = cell_edge_vertex[cell_id[ii, jj, kk], 10]
        v1 = cell_edge_vertex[cell_id[ii + 1, jj, kk], 11]
        v2 = cell_edge_vertex[cell_id[ii + 1, jj + 1, kk], 8]
        v3 = cell_edge_vertex[cell_id[ii, jj + 1, kk], 9]
        faces_axes.append(_emit_quads(v0, v1, v2, v3, below, verts))
    cell_center = np.ascontiguousarray(cell_center, dtype=np.float64)
    if not faces_axes:
        return verts, np.zeros((0, 3), dtype=np.int32), cell_center
    faces = np.concatenate(faces_axes, axis=0)
    return verts, faces, cell_center


def _emit_quads(
    c0: np.ndarray, c1: np.ndarray, c2: np.ndarray, c3: np.ndarray, below: np.ndarray, verts: np.ndarray
) -> np.ndarray:
    """For each sign-changing edge, emit two triangles forming a quad over the 4 surrounding cell-vertices.

    `below` selects the winding (True = inside-to-outside cross, outward normal points along +axis). Each quad is split
    along the diagonal making its two triangles closest to coplanar: cell vertices sit anywhere in their cells, so the
    other diagonal may fold the quad onto itself.
    """
    a, b = np.where(below, c1, c3), np.where(below, c3, c1)
    splits = ((c0, a, c2, c0, c2, b), (c0, a, b, a, c2, b))
    splits_agreement = []
    for i0, i1, i2, j0, j1, j2 in splits:
        normals_0 = np.cross(verts[i1] - verts[i0], verts[i2] - verts[i0])
        normals_1 = np.cross(verts[j1] - verts[j0], verts[j2] - verts[j0])
        norms = np.maximum(np.linalg.norm(normals_0, axis=1) * np.linalg.norm(normals_1, axis=1), 1e-300)
        splits_agreement.append(np.einsum("ij,ij->i", normals_0, normals_1) / norms)
    is_flipped = splits_agreement[1] > splits_agreement[0]
    quads_corners = [np.where(is_flipped, flipped, default) for default, flipped in zip(*splits)]
    faces = np.empty((2 * len(c0), 3), dtype=np.int32)
    faces.reshape((-1, 6))[:] = np.stack(quads_corners, axis=1)
    return faces


# ===============================================================================================================
# Quadric error mesh decimation (Garland-Heckbert with manifold preservation + feature-preserving cost cutoff)
# ===============================================================================================================


@nb.jit(nopython=True, cache=True)
def _quadric_cost(q: np.ndarray, vertex: np.ndarray) -> float:
    """Quadric cost `[vertex; 1]^T Q [vertex; 1]` for the packed 10-element upper-triangular `q`."""
    return (
        q[0] * vertex[0] ** 2
        + 2.0 * q[1] * vertex[0] * vertex[1]
        + 2.0 * q[2] * vertex[0] * vertex[2]
        + 2.0 * q[3] * vertex[0]
        + q[4] * vertex[1] ** 2
        + 2.0 * q[5] * vertex[1] * vertex[2]
        + 2.0 * q[6] * vertex[1]
        + q[7] * vertex[2] ** 2
        + 2.0 * q[8] * vertex[2]
        + q[9]
    )


@nb.jit(nopython=True, cache=True)
def _quadric_optimal_vertex(q: np.ndarray, vertex: np.ndarray) -> None:
    """Overwrite a vertex by the minimiser of a packed-10 quadric, leaving it as it is on a singular 3x3 block."""
    # Cofactor expansion in registers: the decimation loop runs millions of single solves, for which an LU
    # factorization and any array allocation cost more than the solve itself.
    cof0 = q[4] * q[7] - q[5] ** 2
    cof1 = q[2] * q[5] - q[1] * q[7]
    cof2 = q[1] * q[5] - q[2] * q[4]
    det = q[0] * cof0 + q[1] * cof1 + q[2] * cof2
    if abs(det) < 1e-12:
        return
    inv_det = 1.0 / det
    diag_aa = q[0] * q[7] - q[2] ** 2
    diag_bb = q[0] * q[4] - q[1] ** 2
    cross = q[1] * q[2] - q[0] * q[5]
    b0, b1, b2 = -q[3], -q[6], -q[8]
    vertex[0] = (cof0 * b0 + cof1 * b1 + cof2 * b2) * inv_det
    vertex[1] = (cof1 * b0 + diag_aa * b1 + cross * b2) * inv_det
    vertex[2] = (cof2 * b0 + cross * b1 + diag_bb * b2) * inv_det


# Log-spaced bucket heap for quadric-error candidate edges. Push and pop are O(1) (pop scans `bucket_heap_heads`
# forward from the last known min, typically just a handful of empty buckets). Within a bucket the order is LIFO; costs
# in the same bucket are within ~0.1% of each other (`QUADRIC_HEAP_BUCKETS = 1024` over ~15 decades of cost) so the
# quadric-error collapse sequence is essentially unchanged. Storage layout (single unified table):
#   bucket_heap_entries[i]: (cost, u, v, ver_u, ver_v, next_idx) where `next_idx` chains within a bucket or free list.
#   bucket_heap_heads[b]:   first entry index in bucket `b` (-1 if empty).
#   bucket_heap_state:      [free_head, min_bucket_hint, populated_count].
#   bucket_heap_params:     [log_min, log_to_bucket_scale, n_buckets].
QUADRIC_HEAP_BUCKETS = 1024
QUADRIC_HEAP_COST_FLOOR = 1e-30


@nb.jit(nopython=True, cache=True)
def _bucket_heap_index(cost: float, log_min: float, scale: float, n_buckets: int) -> int:
    """Map cost to a bucket index in `[0, n_buckets)`, clamped at both ends and at the `QUADRIC_HEAP_COST_FLOOR`."""
    if cost < QUADRIC_HEAP_COST_FLOOR:
        return 0
    b = int((np.log(cost) - log_min) * scale)
    if b < 0:
        return 0
    if b >= n_buckets:
        return n_buckets - 1
    return b


@nb.jit(nopython=True, cache=True)
def _bucket_heap_push(
    bucket_heap_entries: np.ndarray,
    bucket_heap_heads: np.ndarray,
    bucket_heap_state: np.ndarray,
    bucket_heap_params: np.ndarray,
    cost: float,
    u: int,
    v: int,
    vu: int,
    vv: int,
) -> bool:
    """Push `(cost, u, v, vu, vv)` into its log-range bucket; returns False on a full free list (entry dropped)."""
    free_head = int(bucket_heap_state[0])
    if free_head < 0:
        return False
    idx = free_head
    bucket_heap_state[0] = bucket_heap_entries[idx, 5]
    n_buckets = int(bucket_heap_params[2])
    b = _bucket_heap_index(cost, bucket_heap_params[0], bucket_heap_params[1], n_buckets)
    bucket_heap_entries[idx, 0] = cost
    bucket_heap_entries[idx, 1] = u
    bucket_heap_entries[idx, 2] = v
    bucket_heap_entries[idx, 3] = vu
    bucket_heap_entries[idx, 4] = vv
    bucket_heap_entries[idx, 5] = bucket_heap_heads[b]
    bucket_heap_heads[b] = idx
    if b < int(bucket_heap_state[1]):
        bucket_heap_state[1] = b
    bucket_heap_state[2] += 1
    return True


@nb.jit(nopython=True, cache=True)
def _bucket_heap_pop_min(
    bucket_heap_entries: np.ndarray,
    bucket_heap_heads: np.ndarray,
    bucket_heap_state: np.ndarray,
    bucket_heap_params: np.ndarray,
    popped: np.ndarray,
) -> bool:
    """Pop the head of the lowest non-empty bucket, writing it into `popped` (cost, u, v, vu, vv); False on empty."""
    n_buckets = int(bucket_heap_params[2])
    hint = int(bucket_heap_state[1])
    while hint < n_buckets and bucket_heap_heads[hint] < 0:
        hint += 1
    bucket_heap_state[1] = hint
    if hint >= n_buckets:
        return False
    idx = bucket_heap_heads[hint]
    popped[0] = bucket_heap_entries[idx, 0]
    popped[1] = bucket_heap_entries[idx, 1]
    popped[2] = bucket_heap_entries[idx, 2]
    popped[3] = bucket_heap_entries[idx, 3]
    popped[4] = bucket_heap_entries[idx, 4]
    bucket_heap_heads[hint] = bucket_heap_entries[idx, 5]
    bucket_heap_entries[idx, 5] = bucket_heap_state[0]
    bucket_heap_state[0] = idx
    bucket_heap_state[2] -= 1
    return True


@nb.jit(nopython=True, cache=True)
def _vf_add(v: int, f: int, vf: np.ndarray, n_per: np.ndarray) -> bool:
    """Append face `f` to v's incidence list; False on overflow so the caller can resize and retry."""
    c = n_per[v]
    if c >= vf.shape[1]:
        return False
    vf[v, c] = f
    n_per[v] = c + 1
    return True


@nb.jit(nopython=True, cache=True)
def _vf_remove(v: int, f: int, vf: np.ndarray, n_per: np.ndarray) -> None:
    """Swap-remove face `f` from v's incidence list; no-op if not present."""
    c = n_per[v]
    for k in range(c):
        if vf[v, k] == f:
            vf[v, k] = vf[v, c - 1]
            n_per[v] = c - 1
            return


@nb.jit(nopython=True, cache=True)
def _neighbors(v: int, faces: np.ndarray, vf: np.ndarray, n_per: np.ndarray, out: np.ndarray) -> int:
    """Write distinct vertex neighbours of `v` into `out` and return the count, or -1 on `out` overflow."""
    n = 0
    cap = out.shape[0]
    for k in range(n_per[v]):
        f = vf[v, k]
        for s in range(3):
            u = faces[f, s]
            if u == v:
                continue
            dup = False
            for q in range(n):
                if out[q] == u:
                    dup = True
                    break
            if not dup:
                if n >= cap:
                    return -1
                out[n] = u
                n += 1
    return n


@nb.jit(nopython=True, cache=True)
def _collapse_safe(
    u: int,
    v: int,
    target: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    vf: np.ndarray,
    n_per: np.ndarray,
    ring_u: np.ndarray,
    ring_v: np.ndarray,
) -> bool:
    """Return True iff collapsing edge (u, v) to `target` preserves manifold topology and triangle orientation.

    The link condition (Edelsbrunner) requires exactly two common neighbours of u and v (the wings of the two triangles
    incident on the edge); anything else creates non-manifold topology. Each surviving incident face is then checked
    for a normal flip with the moved vertex plugged in.
    """
    nu = _neighbors(u, faces, vf, n_per, ring_u)
    nv = _neighbors(v, faces, vf, n_per, ring_v)
    if nu < 0 or nv < 0:
        return False
    shared = 0
    for i in range(nu):
        w = ring_u[i]
        for j in range(nv):
            if ring_v[j] == w:
                shared += 1
                break
    if shared != 2:
        return False
    for endpoint in (u, v):
        replaced = u if endpoint == u else v
        for k in range(n_per[endpoint]):
            f = vf[endpoint, k]
            a = faces[f, 0]
            b_ = faces[f, 1]
            c = faces[f, 2]
            if (a == u or b_ == u or c == u) and (a == v or b_ == v or c == v):
                continue  # vanishes on collapse
            ax, ay, az = verts[a, 0], verts[a, 1], verts[a, 2]
            bx, by, bz = verts[b_, 0], verts[b_, 1], verts[b_, 2]
            cx, cy, cz = verts[c, 0], verts[c, 1], verts[c, 2]
            e1x, e1y, e1z = bx - ax, by - ay, bz - az
            e2x, e2y, e2z = cx - ax, cy - ay, cz - az
            nx = e1y * e2z - e1z * e2y
            ny = e1z * e2x - e1x * e2z
            nz = e1x * e2y - e1y * e2x
            if a == replaced:
                ax, ay, az = target[0], target[1], target[2]
            if b_ == replaced:
                bx, by, bz = target[0], target[1], target[2]
            if c == replaced:
                cx, cy, cz = target[0], target[1], target[2]
            e1x, e1y, e1z = bx - ax, by - ay, bz - az
            e2x, e2y, e2z = cx - ax, cy - ay, cz - az
            cnx = e1y * e2z - e1z * e2y
            cny = e1z * e2x - e1x * e2z
            cnz = e1x * e2y - e1y * e2x
            if nx * cnx + ny * cny + nz * cnz <= 0.0:
                return False
    return True


def _seed_quadrics_and_heap(
    verts: np.ndarray,
    faces: np.ndarray,
    v_Q: np.ndarray,
    bucket_heap_entries: np.ndarray,
    bucket_heap_heads: np.ndarray,
    bucket_heap_state: np.ndarray,
    bucket_heap_params: np.ndarray,
    max_cost: float,
) -> int:
    """Vectorised quadric-error warm-start: build per-vertex quadrics + bulk-load the bucket heap. Returns entry count.

    Filters out edges already past `max_cost` so they don't enter the heap at all. The per-edge optimal-collapse
    position uses the symmetric 3x3 upper-left of the quadric (with edge-midpoint fallback on singular blocks),
    matching the `_quadric_optimal_vertex` / `_quadric_cost` semantics the main loop uses.
    """
    # Plane quadric per face: `plane` packs `(normal, d)` as `(n_faces, 4)`, `face_q` is the packed-10 outer product.
    tri = verts[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(normal, axis=1, keepdims=True)
    valid = norm.squeeze(-1) > 1e-30
    normal = np.where(valid[:, None], normal / np.where(norm > 1e-30, norm, 1.0), 0.0)
    plane_offset = -np.einsum("fk,fk->f", normal, tri[:, 0]) * valid
    plane = np.concatenate((normal, plane_offset[:, None]), axis=1)
    Q_I = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 3], dtype=np.int64)
    Q_J = np.array([0, 1, 2, 3, 1, 2, 3, 2, 3, 3], dtype=np.int64)
    face_q = plane[:, Q_I] * plane[:, Q_J]
    np.add.at(v_Q, faces[:, 0], face_q)
    np.add.at(v_Q, faces[:, 1], face_q)
    np.add.at(v_Q, faces[:, 2], face_q)
    # One entry per unique undirected edge; sort each face corner pair into (min, max) and drop duplicates.
    edges, *_ = unique_rows(np.sort(np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2), axis=1))
    u, v = edges[:, 0], edges[:, 1]
    q_sum = v_Q[u] + v_Q[v]
    # Per-edge optimal collapse position via the symmetric 3x3 upper-left quadric block, with edge-midpoint fallback on
    # singular rows (matches `_quadric_optimal_vertex`). `Q_BLOCK` indexes the symmetric 3x3 block out of the
    # packed-10 layout.
    Q_BLOCK = np.array([[0, 1, 2], [1, 4, 5], [2, 5, 7]], dtype=np.int64)
    midpoint = 0.5 * (verts[u] + verts[v])
    opt = _batched_solve3x3(q_sum[:, Q_BLOCK], -q_sum[:, [3, 6, 8]], midpoint)
    # Cost = `[opt; 1]^T Q [opt; 1]` with `Q` rebuilt as a 4x4 symmetric. Same layout as `_quadric_cost`.
    Q_4X4 = np.array([[0, 1, 2, 3], [1, 4, 5, 6], [2, 5, 7, 8], [3, 6, 8, 9]], dtype=np.int64)
    opt_h = np.concatenate((opt, np.ones((opt.shape[0], 1), dtype=opt.dtype)), axis=1)
    cost = np.einsum("ni,nij,nj->n", opt_h, q_sum[:, Q_4X4], opt_h)
    # Drop entries already past `max_cost`; they would never be collapsed.
    keep = cost <= max_cost
    cost_kept = cost[keep]
    u_kept = u[keep]
    v_kept = v[keep]
    capacity = bucket_heap_entries.shape[0]
    n_entries = min(cost_kept.shape[0], capacity)
    cost_kept = cost_kept[:n_entries]
    u_kept = u_kept[:n_entries]
    v_kept = v_kept[:n_entries]
    log_min, scale, n_buckets = bucket_heap_params[0], bucket_heap_params[1], int(bucket_heap_params[2])
    bucket_heap_heads[:] = -1
    if n_entries > 0:
        log_cost = np.log(np.maximum(cost_kept, QUADRIC_HEAP_COST_FLOOR))
        bucket_idx = np.clip(((log_cost - log_min) * scale).astype(np.int64), 0, n_buckets - 1)
        # Sort by (bucket, cost): entries land grouped by bucket and, within each bucket, sorted by cost ascending. The
        # linked list then pops the bucket's cheapest entry first, matching a strict-min priority queue for the initial
        # heap. Re-seeds during the main loop still go LIFO into bucket_heap_heads (their cost is bounded by `max_cost`
        # and they share a bucket with entries within ~0.1% of their own cost, so the order error is small in practice).
        order = np.lexsort((cost_kept, bucket_idx))
        sorted_buckets = bucket_idx[order]
        bucket_heap_entries[:n_entries, 0] = cost_kept[order]
        bucket_heap_entries[:n_entries, 1] = u_kept[order]
        bucket_heap_entries[:n_entries, 2] = v_kept[order]
        bucket_heap_entries[:n_entries, 3:5] = 0
        # `next_idx[k] = k + 1` when entry k+1 is in the same bucket as k; otherwise -1 (end-of-bucket marker).
        next_idx = np.where(sorted_buckets[:-1] == sorted_buckets[1:], np.arange(1, n_entries, dtype=np.int64), -1)
        bucket_heap_entries[: n_entries - 1, 5] = next_idx
        bucket_heap_entries[n_entries - 1, 5] = -1
        # `bucket_heap_heads[b]` is the first entry of bucket `b`, at the first occurrence of `b` in `sorted_buckets`.
        starts = np.concatenate(([True], sorted_buckets[1:] != sorted_buckets[:-1]))
        bucket_heap_heads[sorted_buckets[starts]] = np.flatnonzero(starts)
    # Chain unused slots `n_entries..capacity-1` into the free list; `bucket_heap_state[0]` is the free-list head.
    if n_entries < capacity:
        bucket_heap_entries[n_entries:-1, 5] = np.arange(n_entries + 1, capacity, dtype=np.int64)
        bucket_heap_entries[-1, 5] = -1
        bucket_heap_state[0] = n_entries
    else:
        bucket_heap_state[0] = -1
    bucket_heap_state[1] = sorted_buckets[0] if n_entries > 0 else n_buckets
    bucket_heap_state[2] = n_entries
    return n_entries


# Largest number of input faces the tolerance check of a collapse measures against. A collapse merging more is refused.
MAX_COLLAPSE_REF_FACES = 4096


@nb.jit(nopython=True, cache=True)
def _point_triangle_dist2(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Squared distance between a point and a triangle (closest point by Voronoi region of the triangle)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0.0 and d2 <= 0.0:
        return ap @ ap
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0.0 and d4 <= d3:
        return bp @ bp
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0 and d1 > d3:
        q = a + (d1 / (d1 - d3)) * ab
        return (p - q) @ (p - q)
    cp = p - c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0.0 and d5 <= d6:
        return cp @ cp
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0 and d2 > d6:
        q = a + (d2 / (d2 - d6)) * ac
        return (p - q) @ (p - q)
    va = d3 * d6 - d5 * d4
    d43 = d4 - d3
    d56 = d5 - d6
    if va <= 0.0 and d43 >= 0.0 and d56 >= 0.0 and d43 + d56 > 0.0:
        q = b + (d43 / (d43 + d56)) * (c - b)
        return (p - q) @ (p - q)
    area_sum = va + vb + vc
    if area_sum <= 0.0:
        # Degenerate collinear triangle where rounding bypassed the edge checks: closest point lies on the edges.
        dist2_min = min(ap @ ap, min(bp @ bp, cp @ cp))
        for e0, e1 in ((a, b), (b, c), (c, a)):
            edge = e1 - e0
            edge_len2 = edge @ edge
            if edge_len2 > 0.0:
                t = min(max(((p - e0) @ edge) / edge_len2, 0.0), 1.0)
                q = e0 + t * edge
                dist2_min = min(dist2_min, (p - q) @ (p - q))
        return dist2_min
    denom = 1.0 / area_sum
    q = a + ab * (vb * denom) + ac * (vc * denom)
    return (p - q) @ (p - q)


@nb.jit(nopython=True, cache=True)
def _min_dist2_to_tris(p: np.ndarray, tris: np.ndarray, n_tris: int) -> float:
    dist2_min = np.inf
    for i_t in range(n_tris):
        dist2_min = min(dist2_min, _point_triangle_dist2(p, tris[i_t, 0], tris[i_t, 1], tris[i_t, 2]))
    return dist2_min


@nb.jit(nopython=True, cache=True)
def _collapse_within_tol(
    u: int,
    v: int,
    pos: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    vf: np.ndarray,
    n_per: np.ndarray,
    origin_head: np.ndarray,
    origin_next: np.ndarray,
    verts_ref: np.ndarray,
    faces_ref: np.ndarray,
    ref_vf_start: np.ndarray,
    ref_vf_idx: np.ndarray,
    tris_new: np.ndarray,
    tris_ref: np.ndarray,
    tol2: float,
) -> bool:
    """Return True iff collapsing edge (u, v) to `pos` keeps the surface within the tolerance of the input surface.

    The check runs both ways, sampled locally. The input vertices both ends stand for, and the centroids and edge
    midpoints of the faces replaced, stay within the tolerance of the new faces, which keeps a feature thinner than the
    tolerance from collapsing along its length. The new vertex and the centroids of the new faces stay within the
    tolerance of the input faces around those input vertices.
    """
    n_new = 0
    for w in (u, v):
        for k in range(n_per[w]):
            f = vf[w, k]
            has_u = faces[f, 0] == u or faces[f, 1] == u or faces[f, 2] == u
            has_v = faces[f, 0] == v or faces[f, 1] == v or faces[f, 2] == v
            # A face holding both ends vanishes, and a face holding u alone is listed once, from u.
            if (has_u and has_v) or (w == v and has_u):
                continue
            for s in range(3):
                i_v = faces[f, s]
                tris_new[n_new, s] = pos if i_v == u or i_v == v else verts[i_v]
            n_new += 1
    midpoint = np.empty(3)
    for w in (u, v):
        o = origin_head[w]
        while o >= 0:
            if _min_dist2_to_tris(verts_ref[o], tris_new, n_new) > tol2:
                return False
            o = origin_next[o]
        for k in range(n_per[w]):
            f = vf[w, k]
            a, b, c = verts[faces[f, 0]], verts[faces[f, 1]], verts[faces[f, 2]]
            for i in range(3):
                midpoint[i] = (a[i] + b[i] + c[i]) / 3.0
            if _min_dist2_to_tris(midpoint, tris_new, n_new) > tol2:
                return False
            for e0, e1 in ((a, b), (b, c), (c, a)):
                for i in range(3):
                    midpoint[i] = 0.5 * (e0[i] + e1[i])
                if _min_dist2_to_tris(midpoint, tris_new, n_new) > tol2:
                    return False
    n_ref = 0
    for w in (u, v):
        o = origin_head[w]
        while o >= 0:
            for k in range(ref_vf_start[o], ref_vf_start[o + 1]):
                if n_ref == len(tris_ref):
                    return False
                f = ref_vf_idx[k]
                for s in range(3):
                    tris_ref[n_ref, s] = verts_ref[faces_ref[f, s]]
                n_ref += 1
            o = origin_next[o]
    if _min_dist2_to_tris(pos, tris_ref, n_ref) > tol2:
        return False
    for i_t in range(n_new):
        for i in range(3):
            midpoint[i] = (tris_new[i_t, 0, i] + tris_new[i_t, 1, i] + tris_new[i_t, 2, i]) / 3.0
        if _min_dist2_to_tris(midpoint, tris_ref, n_ref) > tol2:
            return False
    return True


@nb.jit(nopython=True, cache=True)
def _quadric_decimate_loop(
    verts: np.ndarray,
    faces: np.ndarray,
    target_faces: int,
    max_cost: float,
    v_alive: np.ndarray,
    v_Q: np.ndarray,
    v_version: np.ndarray,
    f_alive: np.ndarray,
    vf: np.ndarray,
    n_per: np.ndarray,
    bucket_heap_entries: np.ndarray,
    bucket_heap_heads: np.ndarray,
    bucket_heap_state: np.ndarray,
    bucket_heap_params: np.ndarray,
    verts_is_locked: np.ndarray,
    origin_head: np.ndarray,
    origin_next: np.ndarray,
    origin_tail: np.ndarray,
    verts_ref: np.ndarray,
    faces_ref: np.ndarray,
    ref_vf_start: np.ndarray,
    ref_vf_idx: np.ndarray,
    tol2: float,
) -> int:
    """Garland-Heckbert decimation with manifold guards and a feature-preserving cost cutoff.

    Returns the alive face count on exit (target reached, heap empty, or cost cutoff). Returns -1 on incidence
    buffer overflow; the caller is expected to grow the buffer and retry. The seed quadrics + heap warm-start
    are produced vectorised in `_seed_quadrics_and_heap`; this entry point only runs the inherently serial
    collapse loop, driven by the O(1) bucket-heap `_bucket_heap_push` / `_bucket_heap_pop_min` operations.
    """
    q_sum = np.empty(10, dtype=np.float64)
    ring_u = np.empty(64, dtype=np.int32)
    ring_v = np.empty(64, dtype=np.int32)
    popped = np.empty(5, dtype=np.float64)
    pos = np.empty(3, dtype=np.float64)
    tris_new = np.empty((2 * vf.shape[1], 3, 3), dtype=np.float64)
    tris_ref = np.empty((MAX_COLLAPSE_REF_FACES, 3, 3), dtype=np.float64)

    alive_faces = int(f_alive.sum())

    while alive_faces > target_faces:
        if not _bucket_heap_pop_min(
            bucket_heap_entries, bucket_heap_heads, bucket_heap_state, bucket_heap_params, popped
        ):
            break
        cost = popped[0]
        # Bucket heap pops in approximate cost order; once the head bucket's cost exceeds the cutoff every
        # remaining entry does too, so we stop without touching any feature region.
        if cost > max_cost:
            break
        u = int(popped[1])
        v = int(popped[2])
        vu = int(popped[3])
        vv = int(popped[4])
        if not v_alive[u] or not v_alive[v]:
            continue
        if vu != v_version[u] or vv != v_version[v]:
            continue
        if verts_is_locked[u] or verts_is_locked[v]:
            continue
        for t in range(10):
            q_sum[t] = v_Q[u, t] + v_Q[v, t]
        for i in range(3):
            pos[i] = 0.5 * (verts[u, i] + verts[v, i])
        _quadric_optimal_vertex(q_sum, pos)
        if _quadric_cost(q_sum, pos) > max_cost:
            continue
        if not _collapse_safe(u, v, pos, verts, faces, vf, n_per, ring_u, ring_v):
            continue
        if tol2 < np.inf and not _collapse_within_tol(
            u,
            v,
            pos,
            verts,
            faces,
            vf,
            n_per,
            origin_head,
            origin_next,
            verts_ref,
            faces_ref,
            ref_vf_start,
            ref_vf_idx,
            tris_new,
            tris_ref,
            tol2,
        ):
            continue

        origin_next[origin_tail[u]] = origin_head[v]
        origin_tail[u] = origin_tail[v]
        verts[u] = pos
        v_Q[u] = q_sum
        v_alive[v] = False
        v_version[u] += 1
        v_version[v] += 1

        # Reassign or kill v's incident faces. Snapshot the list first because we mutate vf[v] below.
        n_v = n_per[v]
        snap = vf[v, :n_v].copy()
        n_per[v] = 0
        for k in range(n_v):
            f = snap[k]
            if not f_alive[f]:
                continue
            a = faces[f, 0]
            b_ = faces[f, 1]
            c = faces[f, 2]
            if a == u or b_ == u or c == u:
                f_alive[f] = False
                alive_faces -= 1
                if a != v:
                    _vf_remove(a, f, vf, n_per)
                if b_ != v and b_ != a:
                    _vf_remove(b_, f, vf, n_per)
                if c != v and c != a and c != b_:
                    _vf_remove(c, f, vf, n_per)
                continue
            if a == v:
                faces[f, 0] = u
            if b_ == v:
                faces[f, 1] = u
            if c == v:
                faces[f, 2] = u
            if not _vf_add(u, f, vf, n_per):
                return -1

        # Re-seed candidate edges around the survivor.
        nu = _neighbors(u, faces, vf, n_per, ring_u)
        if nu < 0:
            continue
        for k in range(nu):
            w = ring_u[k]
            if not v_alive[w]:
                continue
            for t in range(10):
                q_sum[t] = v_Q[u, t] + v_Q[w, t]
            for i in range(3):
                pos[i] = 0.5 * (verts[u, i] + verts[w, i])
            _quadric_optimal_vertex(q_sum, pos)
            new_cost = _quadric_cost(q_sum, pos)
            # Skip re-seeds already past the cost cutoff - they would only be popped and immediately discarded.
            if new_cost <= max_cost:
                _bucket_heap_push(
                    bucket_heap_entries,
                    bucket_heap_heads,
                    bucket_heap_state,
                    bucket_heap_params,
                    new_cost,
                    u,
                    w,
                    v_version[u],
                    v_version[w],
                )

    return alive_faces


def _decimate_quadric_error(
    verts: np.ndarray,
    faces: np.ndarray,
    target_faces: int,
    max_cost: float,
    tol: float = np.inf,
    verts_is_locked: np.ndarray | None = None,
):
    """Garland-Heckbert decimation with manifold preservation + feature-preserving cost cutoff.

    Edges collapse by increasing quadric cost until `target_faces` faces remain or the cheapest collapse costs more than
    `max_cost`. A collapse is refused when it moves a vertex of `verts_is_locked`, or when the surface it produces and
    the input surface it replaces stray farther than `tol` from each other.
    """
    verts = np.ascontiguousarray(verts, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int32)
    n_verts = verts.shape[0]
    n_faces = faces.shape[0]
    if n_faces <= target_faces:
        return verts.copy(), faces.copy()
    # `6 * n_faces` slots covers initial unique edges (~3 * n_faces / 2) plus a per-collapse re-seed budget
    # (~6 neighbours * n_faces / 2) on every input we've tried; the 1M floor keeps small assets usable.
    capacity = max(6 * n_faces, 1_000_000)
    bucket_heap_entries = np.zeros((capacity, 6), dtype=np.float64)
    bucket_heap_heads = np.full(QUADRIC_HEAP_BUCKETS, -1, dtype=np.int64)
    bucket_heap_state = np.zeros(3, dtype=np.int64)
    # ~15 decades of log span below `max_cost` matches the quadric-error dynamic range on the reference assets.
    log_max = np.log(max(max_cost, QUADRIC_HEAP_COST_FLOOR)) + 1e-3
    log_min = log_max - 15.0 * np.log(10.0)
    bucket_heap_params = np.array(
        [log_min, QUADRIC_HEAP_BUCKETS / (log_max - log_min), QUADRIC_HEAP_BUCKETS], dtype=np.float64
    )
    if verts_is_locked is None:
        verts_is_locked = np.zeros(n_verts, dtype=np.bool_)
    # Faces around each input vertex, the input surface the tolerance check measures against.
    verts_n_faces = np.bincount(faces.ravel(), minlength=n_verts)
    ref_vf_idx = np.argsort(faces.ravel(), kind="stable") // 3
    ref_vf_start = np.concatenate(([0], np.cumsum(verts_n_faces)))
    # Room for the valence the collapses add, the decimation starting over with twice as much on overflow.
    max_deg = max(64, verts_n_faces.max())
    while True:
        verts_w = verts.copy()
        faces_w = faces.copy()
        vf = np.full((n_verts, max_deg), -1, dtype=np.int32)
        n_per = np.zeros(n_verts, dtype=np.int32)
        v_alive = np.ones(n_verts, dtype=np.bool_)
        v_version = np.zeros(n_verts, dtype=np.int32)
        f_alive = np.ones(n_faces, dtype=np.bool_)
        v_Q = np.zeros((n_verts, 10), dtype=np.float64)
        # Input vertices each vertex stands for, as linked lists merged by the collapses.
        origin_head = np.arange(n_verts, dtype=np.int64)
        origin_tail = np.arange(n_verts, dtype=np.int64)
        origin_next = np.full(n_verts, -1, dtype=np.int64)
        _init_vf(faces_w, vf, n_per)
        _seed_quadrics_and_heap(
            verts_w,
            faces_w,
            v_Q,
            bucket_heap_entries,
            bucket_heap_heads,
            bucket_heap_state,
            bucket_heap_params,
            max_cost,
        )
        result = _quadric_decimate_loop(
            verts_w,
            faces_w,
            target_faces,
            max_cost,
            v_alive,
            v_Q,
            v_version,
            f_alive,
            vf,
            n_per,
            bucket_heap_entries,
            bucket_heap_heads,
            bucket_heap_state,
            bucket_heap_params,
            verts_is_locked,
            origin_head,
            origin_next,
            origin_tail,
            verts,
            faces,
            ref_vf_start,
            ref_vf_idx,
            tol**2,
        )
        if result == -1:
            max_deg *= 2
            continue
        break
    used = v_alive
    new_vid = np.full(n_verts, -1, dtype=np.int32)
    new_vid[used] = np.arange(used.sum(), dtype=np.int32)
    new_verts = verts_w[used]
    new_faces = new_vid[faces_w[f_alive]]
    return new_verts, new_faces


@nb.jit(nopython=True, cache=True)
def _init_vf(faces: np.ndarray, vf: np.ndarray, n_per: np.ndarray) -> None:
    for f in range(faces.shape[0]):
        for s in range(3):
            v = faces[f, s]
            vf[v, n_per[v]] = f
            n_per[v] += 1


# ===============================================================================================================
# Adaptive parameter selection + top-level orchestrator
# ===============================================================================================================


SDF_REFINE_FACTOR = 4
# Largest move of a wrap vertex onto the offset surface of the source, relative to the pitch of the grid (see the
# reprojection in 'watertighten_mesh').
REPROJECTION_MAX_MOVE_PITCH = 0.25
# Largest number of 1-ring relaxation rounds unfolding residual inner or crossing faces on a decimated mesh.
MAX_RELAX_ROUNDS = 16
# Largest number of decimation retries locking neighborhoods around invalid faces before falling back.
MAX_DECIMATION_TRIES = 4
# Largest number of rounds undoing the snap of the wrap onto the source around the faces it invalidates.
MAX_SNAP_ROUNDS = 8


@nb.jit(nopython=True, cache=True)
def _trilinear_upsample(coarse: np.ndarray, refine: int, shape: tuple[int, int, int]) -> np.ndarray:
    """Upsample a 3D grid by an integer factor along every axis, interpolating along x, then y, then z.

    The grid is written cell by cell, which spares the temporaries the size of the output a vectorized version needs.
    """
    lo = np.empty((3, max(shape)), dtype=np.int64)
    hi = np.empty((3, max(shape)), dtype=np.int64)
    weight = np.empty((3, max(shape)), dtype=np.float64)
    for d in range(3):
        for i in range(shape[d]):
            position = i * (1.0 / refine)
            lo[d, i] = min(int(position), coarse.shape[d] - 1)
            hi[d, i] = min(lo[d, i] + 1, coarse.shape[d] - 1)
            weight[d, i] = position - lo[d, i]
    out = np.empty(shape, dtype=np.float64)
    for i in range(shape[0]):
        wx = weight[0, i]
        for j in range(shape[1]):
            wy = weight[1, j]
            for k in range(shape[2]):
                wz = weight[2, k]
                v00 = (1.0 - wx) * coarse[lo[0, i], lo[1, j], lo[2, k]] + wx * coarse[hi[0, i], lo[1, j], lo[2, k]]
                v10 = (1.0 - wx) * coarse[lo[0, i], hi[1, j], lo[2, k]] + wx * coarse[hi[0, i], hi[1, j], lo[2, k]]
                v01 = (1.0 - wx) * coarse[lo[0, i], lo[1, j], hi[2, k]] + wx * coarse[hi[0, i], lo[1, j], hi[2, k]]
                v11 = (1.0 - wx) * coarse[lo[0, i], hi[1, j], hi[2, k]] + wx * coarse[hi[0, i], hi[1, j], hi[2, k]]
                v0 = (1.0 - wy) * v00 + wy * v10
                v1 = (1.0 - wy) * v01 + wy * v11
                out[i, j, k] = (1.0 - wz) * v0 + wz * v1
    return out


def _sdf_field(verts: np.ndarray, faces: np.ndarray, tree: igl.AABB, alpha: float, pitch: float, blur_radius: int):
    """Two-pass unsigned distance field: coarse SDF identifies the iso band, fine SDF is computed only inside it.

    The 1-Lipschitz property of the unsigned distance proves any coarse block whose `[block_min, block_max]` does not
    overlap `[alpha - margin, alpha + margin]` cannot contain an iso-crossing fine cell. The fine band is dilated by
    `blur_radius` voxels so the downstream Gaussian-blur stencil only ever reads cells with real fine SDF (otherwise
    the trilinear-upsampled coarse values bleed into the blurred iso band and the downstream sim assertion is
    sensitive enough to fail). Far cells (outside the dilated band) get trilinear-upsampled coarse values; their sign
    relative to `alpha` is correct by Lipschitz so DC does not emit a vertex there, and their exact value is irrelevant.

    Returns the field (shape `(n_x, n_y, n_z)`), the world-space origin of the `(0, 0, 0)` corner, and the dilated
    narrow-band mask `near_fine`.
    """
    refine = SDF_REFINE_FACTOR
    coarse_pitch = refine * pitch
    aabb_min = verts.min(axis=0) - (alpha + 2.0 * pitch)
    aabb_max = verts.max(axis=0) + (alpha + 2.0 * pitch)
    n_fine = np.ceil((aabb_max - aabb_min) / pitch).astype(np.int64) + 1
    # Round up so fine[::refine] always lands inside the coarse grid even after the upsampling crop below.
    n_coarse = (n_fine + refine - 1) // refine + 1
    coarse_axes = [aabb_min[d] + np.arange(n_coarse[d]) * coarse_pitch for d in range(3)]
    coarse_grid = np.stack(np.meshgrid(*coarse_axes, indexing="ij"), axis=-1)
    sqd_coarse, _, _ = tree.squared_distance(verts, faces, coarse_grid.reshape(-1, 3))
    coarse_field = np.sqrt(sqd_coarse).reshape(n_coarse)

    # Per-coarse-block min/max across the eight cube corners via a 2x2x2 sliding window.
    blocks = np.lib.stride_tricks.sliding_window_view(coarse_field, (2, 2, 2))
    margin = coarse_pitch * (3.0**0.5) * 0.5
    near_block = (blocks.min(axis=(-3, -2, -1)) < alpha + margin) & (blocks.max(axis=(-3, -2, -1)) > alpha - margin)
    # Fine mask: repeat each near-block flag by `refine` along every axis, then trim/pad to `n_fine`. Tail cells outside
    # the coarse-block grid land on the SDF padding region and are safely far from any feature; default to True.
    near_fine = np.repeat(np.repeat(np.repeat(near_block, refine, 0), refine, 1), refine, 2)
    pad_widths = [(0, max(0, n_fine[d] - near_fine.shape[d])) for d in range(3)]
    near_fine = np.pad(near_fine, pad_widths, constant_values=True)[: n_fine[0], : n_fine[1], : n_fine[2]]
    near_fine = _dilate_mask(near_fine, blur_radius)
    # Trilinear upsample of `coarse_field` for the far region (samples at fine[::refine] match coarse exactly; the last
    # `refine - 1` cells along each axis nearest-extrapolate).
    field = _trilinear_upsample(coarse_field, refine, tuple(n_fine))
    if near_fine.any():
        sqd_fine, _, _ = tree.squared_distance(verts, faces, aabb_min + np.argwhere(near_fine) * pitch)
        field[near_fine] = np.sqrt(sqd_fine)
    return field, aabb_min, near_fine


def _adaptive_params(verts: np.ndarray, faces: np.ndarray, aggressiveness: int):
    """Pick alpha / pitch / max_cost from the input's estimated feature size, with a bbox-derived compute floor.

    `pitch` tracks the feature size so the wrap resolution follows the geometry, bounded below by the compute floor
    `bbox_diag / MAX_CELLS_AXIS`; the `MAX_ALPHA` offset cap only tightens it where the compute floor leaves room. This
    keeps the wrap scale-invariant - a scaled-up input yields the scaled-up same wrap rather than a denser, more dented
    one. `max_cost = (aggressiveness * alpha / 1.5)^2` is the empirical cost-to-aggressiveness mapping; it scales
    with `alpha` so decimation strength stays consistent across asset sizes. The 1.5 divisor sets how much a given
    aggressiveness collapses: the default (5) roughly halves the face count of the wrap relative to leaving detail in.
    """
    bbox_diag = np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))
    # The local thickness of the solid bounds the size of its features. It is counted per face rather than per area, so
    # that a finely tessellated small detail drives the pitch and survives the wrap. The bounding box diagonal stands
    # for it when every ray escapes an open surface through its holes.
    feature_size = bbox_diag
    if len(faces) > 0:
        feature_size = min(
            get_wall_thickness(verts, faces, quantile=FEATURE_SIZE_QUANTILE, weight_by_area=False), bbox_diag
        )
    pitch_feature = max(MIN_PITCH_ABS, feature_size * PITCH_FEATURE_FRACTION)
    pitch_compute = bbox_diag / MAX_CELLS_AXIS
    # Cap the feature-driven pitch by the offset limit, but never below the compute floor. On a mesh large enough that
    # `MAX_ALPHA / PITCH_RATIO` drops under `pitch_compute`, an absolute cap would force a grid finer than
    # `MAX_CELLS_AXIS` (more cells, relatively less decimation, more sliver fans) and make the wrap scale-dependent: the
    # same asset scaled up would come out denser and dented. Keeping the compute floor authoritative lets the offset
    # grow with the mesh, so the wrap is scale-invariant (a scaled input gives the scaled-up same wrap).
    pitch = max(pitch_compute, min(pitch_feature, MAX_ALPHA / PITCH_RATIO))
    alpha = pitch * PITCH_RATIO
    if pitch_compute > pitch_feature:
        gs.logger.warning(
            f"Watertighten: compute cap reached (feature_size={feature_size * 1000.0:.2f} mm, "
            f"bbox_diag={bbox_diag * 1000.0:.0f} mm). Sampling at pitch={pitch * 1000.0:.2f} mm to keep the SDF grid "
            f"<= {MAX_CELLS_AXIS}^3 cells; features below ~{2.0 * pitch * 1000.0:.1f} mm will be lost in the wrap."
        )
    max_cost = (aggressiveness * alpha / 1.5) ** 2
    return alpha, pitch, max_cost


def _keep_outer_shell(
    verts: np.ndarray, faces: np.ndarray, verts_safe: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop inverted-winding components produced by dual contouring around internal cavities of the source mesh.

    When the source has hollow regions, dual contouring on the unsigned distance field extracts one outer shell around
    the full source plus one separate inner shell per cavity. The inner shells inherit the outward-from-source gradient
    and end up with INWARD normals relative to their own enclosed volume, so their signed volume is negative. The full
    mesh is "watertight" only in the edge-manifoldness sense, but its divergence-theorem integrals (volume, center of
    mass, inertia) silently cancel outer against inner and produce garbage. Keep only the positive-signed-volume
    components so the wrap really is a single closed envelope of the source.
    """
    if faces.shape[0] == 0:
        return verts, faces, verts_safe
    comp_idx, comp_vols = get_shell_volumes(verts, faces)
    if len(comp_vols) <= 1:
        return verts, faces, verts_safe
    keep_comp = comp_vols > 0.0
    if not keep_comp.any() or keep_comp.all():
        return verts, faces, verts_safe
    used, inv = np.unique(faces[keep_comp[comp_idx]], return_inverse=True)
    return verts[used], inv.reshape((-1, 3)), verts_safe[used]


@nb.jit(nopython=True, cache=True)
def _corner_root(parent: np.ndarray, corner: int) -> int:
    """Path-halving find over the face-corner union-find."""
    while parent[corner] != corner:
        parent[corner] = parent[parent[corner]]
        corner = parent[corner]
    return corner


@nb.jit(nopython=True, cache=True)
def _glue_manifold_corners(
    order: np.ndarray,
    key_lo: np.ndarray,
    key_hi: np.ndarray,
    va: np.ndarray,
    vb: np.ndarray,
    corner0: np.ndarray,
    corner1: np.ndarray,
    n_corners: int,
) -> np.ndarray:
    """Union the two corners meeting at each endpoint of every manifold edge, then return each corner's root.

    A corner is a (face, slot) pair indexed `3 * face + slot`. Corners are merged only across an edge shared by exactly
    two faces; an edge incident to more than two faces (a self-touch pinch) glues nothing, so the sheets meeting there
    keep distinct corners and become distinct vertices. `order` lexically sorts the directed half-edges by their
    (lower, higher) endpoint so each undirected edge is a contiguous run.
    """
    parent = np.arange(n_corners)
    n = order.shape[0]
    i = 0
    while i < n:
        j = i + 1
        while j < n and key_lo[order[j]] == key_lo[order[i]] and key_hi[order[j]] == key_hi[order[i]]:
            j += 1
        if j - i == 2:
            p = order[i]
            q = order[i + 1]
            for corner_p, corner_q in (
                (corner0[p], corner0[q] if va[q] == va[p] else corner1[q]),
                (corner1[p], corner0[q] if va[q] == vb[p] else corner1[q]),
            ):
                root_p = _corner_root(parent, corner_p)
                root_q = _corner_root(parent, corner_q)
                if root_p != root_q:
                    parent[max(root_p, root_q)] = min(root_p, root_q)
        i = j
    for corner in range(n_corners):
        parent[corner] = _corner_root(parent, corner)
    return parent


def _resolve_nonmanifold_edges(
    verts: np.ndarray, faces: np.ndarray, verts_safe: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Un-weld self-touch pinches so every edge is shared by exactly two faces (edge-manifold).

    Manifold dual contouring can still route two iso-surface sheets that pinch inside a single cell through one shared
    vertex pair, leaving an edge incident to four faces. Splitting each vertex into one copy per connected fan of faces
    (fans joined only across manifold edges) separates such sheets. Vertex positions are duplicated unchanged and no face
    or winding is altered, so the divergence-theorem volume, center of mass and inertia are preserved exactly; only the
    connectivity becomes 2-manifold.
    """
    n_f = faces.shape[0]
    if n_f == 0:
        return verts, faces, verts_safe
    slot0 = np.array([0, 1, 2])
    slot1 = np.array([1, 2, 0])
    va = faces[:, slot0].reshape(-1)
    vb = faces[:, slot1].reshape(-1)
    base = (3 * np.arange(n_f, dtype=np.int64))[:, None]
    corner0 = (base + slot0).reshape(-1)
    corner1 = (base + slot1).reshape(-1)
    key_lo = np.minimum(va, vb)
    key_hi = np.maximum(va, vb)
    order = np.lexsort((key_hi, key_lo))
    parent = _glue_manifold_corners(order, key_lo, key_hi, va, vb, corner0, corner1, 3 * n_f)
    unique_roots, new_index = np.unique(parent, return_inverse=True)
    src_vid = faces.reshape(-1)[unique_roots]
    new_verts = verts[src_vid]
    new_verts_safe = verts_safe[src_vid]
    new_faces = new_index.reshape(n_f, 3).astype(np.int32)
    return np.ascontiguousarray(new_verts), np.ascontiguousarray(new_faces), np.ascontiguousarray(new_verts_safe)


def _relax_bad_vertices(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unfold residual inner or crossing faces by pulling their vertices toward their 1-ring neighbour centroids."""
    verts_out = verts.copy()
    for _ in range(MAX_RELAX_ROUNDS):
        res = 1e-5 * np.linalg.norm(np.ptp(verts_out, axis=0))
        faces_is_bad = get_faces_inner(verts_out, faces, res) | get_faces_crossing(verts_out, faces, res)
        if not faces_is_bad.any():
            return verts_out, faces_is_bad
        bad_verts = np.unique(faces[faces_is_bad])
        new_pos = verts_out[bad_verts].copy()
        for i, i_v in enumerate(bad_verts):
            nbrs = np.unique(faces[(faces == i_v).any(axis=1)])
            nbrs = nbrs[nbrs != i_v]
            if len(nbrs):
                new_pos[i] = 0.5 * (verts_out[i_v] + verts_out[nbrs].mean(axis=0))
        verts_out[bad_verts] = new_pos
    res = 1e-5 * np.linalg.norm(np.ptp(verts_out, axis=0))
    return verts_out, get_faces_inner(verts_out, faces, res) | get_faces_crossing(verts_out, faces, res)


def _decimate_solid(
    verts: np.ndarray,
    faces: np.ndarray,
    target_faces: int,
    max_cost: float,
    margin: float,
    verts_safe: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Decimate a closed mesh while keeping every face on the boundary of a solid without self-crossings."""
    if len(faces) == 0:
        return verts.copy(), faces.astype(np.int64)
    verts_work = verts.copy()
    verts_is_locked = np.zeros(len(verts_work), dtype=bool)
    for _ in range(MAX_DECIMATION_TRIES):
        verts_dec, faces_dec = _decimate_quadric_error(
            verts_work, faces, target_faces, max_cost, verts_is_locked=verts_is_locked
        )
        faces_dec = faces_dec.astype(np.int64)
        verts_dec, faces_is_bad = _relax_bad_vertices(verts_dec, faces_dec)
        if not faces_is_bad.any():
            return verts_dec, faces_dec
        tris = verts_dec[faces_dec[faces_is_bad]]
        centers = tris.mean(axis=1)
        radii = np.linalg.norm(tris - centers[:, None], axis=2).max(axis=1)
        near = np.zeros(len(verts_work), dtype=bool)
        for center, radius in zip(centers, radii):
            near |= np.sum((verts_work - center) ** 2, axis=1) <= (radius + margin) ** 2
        if verts_safe is not None:
            verts_work[near] = verts_safe[near]
        verts_is_locked |= near
    fallback = verts if verts_safe is None else verts_safe
    return fallback.copy(), faces.astype(np.int64)


def decimate_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    target_face_num: int = 500,
    aggressiveness: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Manifold-preserving quadric decimation toward `target_face_num` triangles.

    The feature-cost cutoff derived from `aggressiveness` refuses edge collapses that would tear a thin shell,
    so the result stays watertight - a decimated cup keeps both walls and its volume instead of opening up,
    which a plain quadric simplify does not guarantee. Higher `aggressiveness` (0 to 8) raises the cutoff so more
    of the mesh collapses, but even 8 stays bounded by it and preserves the closed shape. Returns the decimated
    `(verts, faces)`.
    """
    target_faces = max(target_face_num, 1)
    if len(faces) <= target_faces:
        return verts.copy(), faces.copy()
    _, pitch, max_cost = _adaptive_params(verts, faces, aggressiveness=aggressiveness)
    return _decimate_solid(verts, faces, target_faces, max_cost, margin=2.0 * pitch)


def watertighten_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    aggressiveness: int = 5,
    target_face_num: int = 500,
    sigma: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a watertight wrap of the input triangle soup, whose vertices lie on its surface.

    Pipeline: padded unsigned distance field on a regular grid (`_sdf_field`); separable Gaussian blur to kill
    sub-voxel aliasing; manifold dual-contouring iso-surface extraction at level `alpha`
    (`_extract_dual_contour_mesh`); analytical snap onto the `alpha`-isosurface to remove SDF-grid noise; quadric-error
    decimation with manifold + normal-flip guards (`_decimate_quadric_error`); snap of each wrap vertex onto its closest
    source point, which removes the `alpha` offset (a vertex bridging a hole of the source lands on its rim), except
    around the faces it would leave crossing each other or with solid or empty space on both sides. All adaptive
    parameters (`alpha`, `pitch`, cost cutoff) come from `_adaptive_params`.

    Parameters
    ----------
    aggressiveness
        Integer 0..8. Pass 0 to bypass the wrap (returns the input unchanged). Higher values collapse more of the
        wrap; 5 (the default) roughly halves the face count while keeping features, and 8 is the strongest
        decimation the feature cutoff still allows (every level stays watertight and preserves the closed shape).
    target_face_num
        Soft floor: decimation stops at this many faces or when the cheapest remaining collapse exceeds the
        aggressiveness-derived cost threshold, whichever happens first.
    sigma
        Gaussian blur width on the SDF in voxel units. The default 0.8 kills sub-voxel aliasing without softening
        real features.
    """
    if aggressiveness <= 0:
        return verts.copy(), faces.copy()
    verts = np.ascontiguousarray(verts, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int32)
    alpha, pitch, max_cost = _adaptive_params(verts, faces, aggressiveness)
    blur_radius = max(1, int(4.0 * sigma + 0.5)) if sigma > 0.0 else 0
    tree = igl.AABB()
    tree.init(verts, faces)
    field, origin, near_fine = _sdf_field(verts, faces, tree, alpha, pitch, blur_radius=blur_radius)
    gaussian_blur_3d(field, sigma, near_fine)
    del near_fine
    v, f, v_center = _extract_dual_contour_mesh(field, alpha, pitch, origin)
    del field
    v, f, v_center = _keep_outer_shell(v, f, v_center)
    v, f, v_center = _resolve_nonmanifold_edges(v, f, v_center)
    # One Newton step on the unsigned distance: snap each wrap vertex to the analytical `alpha`-isosurface of the source
    # mesh. Erases SDF-grid discretisation noise without changing topology - flat source regions stay flat in the wrap.
    # A vertex farther than a fraction of the pitch from that isosurface lies across the medial axis of the source,
    # where its closest point jumps from one sheet to another, so moving it would fold the wrap and it stays.
    _, _, closest = tree.squared_distance(verts, faces, v)
    outward = v - closest
    out_norm = np.linalg.norm(outward, axis=1, keepdims=True)
    is_moved = (out_norm[:, 0] > 1e-9) & (np.abs(out_norm[:, 0] - alpha) <= REPROJECTION_MAX_MOVE_PITCH * pitch)
    v[is_moved] = (closest + alpha * (outward / np.maximum(out_norm, 1e-12)))[is_moved]
    v, f = _decimate_solid(
        v, f, target_faces=max(2 * target_face_num, 1), max_cost=max_cost, margin=2.0 * pitch, verts_safe=v_center
    )
    # Snap of each wrap vertex onto its closest source point. Where two source sheets are close, the snap leaves faces
    # with solid or empty space on both sides, or crossing each other: it is undone around them, round after round.
    _, _, closest = tree.squared_distance(verts, faces, v)
    for _ in range(MAX_SNAP_ROUNDS):
        res = 1e-5 * np.linalg.norm(np.ptp(closest, axis=0))
        faces_is_bad = get_faces_inner(closest, f, res) | get_faces_crossing(closest, f, res)
        if not faces_is_bad.any():
            return closest, f
        verts_idx = np.unique(f[np.isin(f, f[faces_is_bad]).any(axis=1)])
        closest[verts_idx] = v[verts_idx]
    # Snaps still leaving invalid faces after the last round are all dropped
    res = 1e-5 * np.linalg.norm(np.ptp(closest, axis=0))
    if (get_faces_inner(closest, f, res) | get_faces_crossing(closest, f, res)).any():
        return v, f
    return closest, f
