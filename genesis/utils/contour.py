"""Grid contours shared by the watertight wrap of rigid meshes and the surface nets of particle fluids."""

from math import sqrt

import numpy as np

import numba as nb


# Cube corner offsets: 8 corners at the unit cube corners. Edge endpoints: 12 (c0, c1) pairs into the corners array.
# Corners 0..7 are at (0,0,0), (1,0,0), (1,1,0), (0,1,0), (0,0,1), (1,0,1), (1,1,1), (0,1,1).
CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=np.int32,
)
EDGE_ENDPOINTS = np.array(
    [(0, 1), (1, 2), (3, 2), (0, 3), (4, 5), (5, 6), (7, 6), (4, 7), (0, 4), (1, 5), (2, 6), (3, 7)],
    dtype=np.int32,
)


# Neighboring cells see the corners of their shared face in the same cyclic order. Each face edge k joins corners k
# and k+1. Both cells must pair crossings identically, including at a saddle.
_FACE_CORNERS = np.array(
    [[0, 3, 7, 4], [1, 2, 6, 5], [0, 1, 5, 4], [3, 2, 6, 7], [0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32
)
_FACE_EDGES = np.array(
    [[3, 11, 7, 8], [1, 10, 5, 9], [0, 9, 4, 8], [2, 10, 6, 11], [0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32
)


def _union_find_root(parent: list, node: int) -> int:
    while parent[node] != node:
        parent[node] = parent[parent[node]]
        node = parent[node]
    return node


def _union_find_merge(parent: list, first: int, second: int) -> None:
    root_first, root_second = _union_find_root(parent, first), _union_find_root(parent, second)
    if root_first != root_second:
        parent[max(root_first, root_second)] = min(root_first, root_second)


def _build_edge_component_table() -> tuple[np.ndarray, ...]:
    """Label the connected surface component of each active cube edge (-1 for an inactive edge).

    A face with two crossings joins their edges. A saddle face has four crossings and two ways to pair them. Reserve
    one bit per saddle, so a cell with k saddles has 2**k possible rows for its corner signs. The first row separates
    diagonally touching interiors, as required by the rigid wrap. Each set bit connects the interior across that face
    instead. One vertex per component keeps separate sheets apart.
    """
    inside = (np.arange(256)[:, None] & (1 << np.arange(8))) != 0
    active = inside[:, EDGE_ENDPOINTS[:, 0]] != inside[:, EDGE_ENDPOINTS[:, 1]]
    saddle_bit = np.zeros((256, 6), dtype=np.int64)
    counts = np.ones(256, dtype=np.int64)
    for face, edges in enumerate(_FACE_EDGES):
        saddle = active[:, edges].all(axis=1)
        saddle_bit[saddle, face] = counts[saddle]
        counts[saddle] *= 2

    start = np.zeros(257, dtype=np.int64)
    np.cumsum(counts, out=start[1:])
    edge_component = np.full((start[-1], 12), -1, dtype=np.int32)
    n_components = np.zeros(start[-1], dtype=np.int32)
    sign_patterns = np.repeat(np.arange(256), counts)
    first = start[sign_patterns]
    pairings = np.arange(len(sign_patterns)) - first
    for config, signs in enumerate(sign_patterns):
        edge_active = active[signs]
        parent = list(range(12))
        for face, edges in enumerate(_FACE_EDGES):
            active_face_edges = edges[edge_active[edges]]
            if len(active_face_edges) == 2:
                _union_find_merge(parent, active_face_edges[0], active_face_edges[1])
            elif len(active_face_edges) == 4:
                # Pair the edges around the diagonal corners on the disconnected side.
                corner = _FACE_CORNERS[face, 0]
                if inside[signs, corner] != bool(pairings[config] & saddle_bit[signs, face]):
                    _union_find_merge(parent, edges[3], edges[0])
                    _union_find_merge(parent, edges[1], edges[2])
                else:
                    _union_find_merge(parent, edges[0], edges[1])
                    _union_find_merge(parent, edges[2], edges[3])
        component_of_root = {}
        for edge in range(12):
            if edge_active[edge]:
                root = _union_find_root(parent, edge)
                if root not in component_of_root:
                    component_of_root[root] = len(component_of_root)
                edge_component[config, edge] = component_of_root[root]
        n_components[config] = len(component_of_root)
    # When a single component crosses one face twice, switching the pairing splits its loop in two. This can separate
    # two sheets inside a cell without changing the pairing on any of its other faces.
    on_face = edge_component[:, _FACE_EDGES]
    pinched = (on_face[..., 0] >= 0) & (on_face == on_face[..., :1]).all(axis=-1)
    split = np.where(pinched, first[:, None] + (pairings[:, None] ^ saddle_bit[sign_patterns]), -1)
    return edge_component, n_components, split, start, saddle_bit


EDGE_COMPONENT, N_COMPONENTS, SPLIT_CONFIG, _CONFIG_START, _SADDLE_BIT = _build_edge_component_table()


@nb.jit(nopython=True, cache=True)
def resolve_cell_config(
    signs: int, samples: np.ndarray, config_start: np.ndarray, saddle_bit: np.ndarray, face_corners: np.ndarray
) -> int:
    """Resolve the edge component table row of a cell from its corner signs and shifted corner values."""
    config = config_start[signs]
    if config_start[signs + 1] > config + 1:
        for face in range(6):
            bit = saddle_bit[signs, face]
            if bit == 0:
                continue
            a = float(samples[face_corners[face, 0]])
            b = float(samples[face_corners[face, 1]])
            c = float(samples[face_corners[face, 2]])
            d = float(samples[face_corners[face, 3]])
            # The bilinear interpolant connects the diagonal with the larger product. When the saddle lies exactly on
            # the surface, both cells leave the two interiors separate.
            det = a * c - b * d
            if (a < 0.0 and det > 0.0) or (a >= 0.0 and det < 0.0):
                config += bit
    return config


@nb.jit(nopython=True, cache=True)
def find_active_cells(field: np.ndarray, level: float, resolve_saddles: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return the cells crossing the level and their rows in the edge component table.

    Counting active cells before filling the arrays spares a temporary the size of the grid. For a sampled fluid
    surface, resolve_saddles uses the values at all four corners of each ambiguous face.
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
                    signs = 0
                    for corner in range(8):
                        if field[i + CORNERS[corner, 0], j + CORNERS[corner, 1], k + CORNERS[corner, 2]] < level:
                            signs |= 1 << corner
                    if signs != 0 and signs != 255:
                        if i_pass == 1:
                            cell[n_cells, 0] = i
                            cell[n_cells, 1] = j
                            cell[n_cells, 2] = k
                            cell_config[n_cells] = signs
                        n_cells += 1

    # Map each sign pattern to the row for its connectivity. The rigid wrap keeps diagonal interiors apart.
    samples = np.empty(8, dtype=field.dtype)
    for i_cell in range(len(cell_config)):
        signs = cell_config[i_cell]
        if resolve_saddles and _CONFIG_START[signs + 1] > _CONFIG_START[signs] + 1:
            x, y, z = cell[i_cell, 0], cell[i_cell, 1], cell[i_cell, 2]
            for corner in range(8):
                dx, dy, dz = CORNERS[corner, 0], CORNERS[corner, 1], CORNERS[corner, 2]
                samples[corner] = field[x + dx, y + dy, z + dz] - level
            cell_config[i_cell] = resolve_cell_config(signs, samples, _CONFIG_START, _SADDLE_BIT, _FACE_CORNERS)
        else:
            cell_config[i_cell] = _CONFIG_START[signs]
    return cell, cell_config


@nb.jit(nopython=True, cache=True, parallel=True)
def triangulate_quads(
    c0: np.ndarray, c1: np.ndarray, c2: np.ndarray, c3: np.ndarray, below: np.ndarray, verts: np.ndarray
) -> np.ndarray:
    """Emit two triangles per sign-changing edge over the four surrounding cell vertices.

    Each quad is split along the diagonal making its two triangles closest to coplanar: cell vertices sit anywhere in
    their cells, so the other diagonal may fold the quad onto itself.

    Parameters
    ----------
    c0, c1, c2, c3 : np.ndarray, shape (n_quads,)
        Vertex indices around each quad in positive winding order.
    below : np.ndarray, shape (n_quads,)
        Whether the edge crosses from inside to outside (outward normal along the positive axis).
    verts : np.ndarray, shape (n_verts, 3)
        Positions of the dual vertices.

    Returns
    -------
    faces : np.ndarray, shape (2 * n_quads, 3)
        Triangle vertex indices as int32.
    """
    n_quads = len(c0)
    faces = np.empty((2 * n_quads, 3), dtype=np.int32)
    for i_q in nb.prange(n_quads):
        v0 = c0[i_q]
        v2 = c2[i_q]
        if below[i_q]:
            va, vb = c1[i_q], c3[i_q]
        else:
            va, vb = c3[i_q], c1[i_q]

        p0x, p0y, p0z = float(verts[v0, 0]), float(verts[v0, 1]), float(verts[v0, 2])
        pax, pay, paz = float(verts[va, 0]), float(verts[va, 1]), float(verts[va, 2])
        p2x, p2y, p2z = float(verts[v2, 0]), float(verts[v2, 1]), float(verts[v2, 2])
        pbx, pby, pbz = float(verts[vb, 0]), float(verts[vb, 1]), float(verts[vb, 2])

        e1x, e1y, e1z = pax - p0x, pay - p0y, paz - p0z
        e2x, e2y, e2z = p2x - p0x, p2y - p0y, p2z - p0z
        e3x, e3y, e3z = pbx - p0x, pby - p0y, pbz - p0z

        # Default diagonal (v0, v2): triangles (v0, va, v2) and (v0, v2, vb)
        n0x, n0y, n0z = e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z, e1x * e2y - e1y * e2x
        n1x, n1y, n1z = e2y * e3z - e2z * e3y, e2z * e3x - e2x * e3z, e2x * e3y - e2y * e3x
        norm0 = max(sqrt(n0x * n0x + n0y * n0y + n0z * n0z) * sqrt(n1x * n1x + n1y * n1y + n1z * n1z), 1e-300)
        agree0 = (n0x * n1x + n0y * n1y + n0z * n1z) / norm0

        # Flipped diagonal (va, vb): triangles (v0, va, vb) and (va, v2, vb)
        m0x, m0y, m0z = e1y * e3z - e1z * e3y, e1z * e3x - e1x * e3z, e1x * e3y - e1y * e3x
        f1x, f1y, f1z = p2x - pax, p2y - pay, p2z - paz
        f2x, f2y, f2z = pbx - pax, pby - pay, pbz - paz
        m1x, m1y, m1z = f1y * f2z - f1z * f2y, f1z * f2x - f1x * f2z, f1x * f2y - f1y * f2x
        norm1 = max(sqrt(m0x * m0x + m0y * m0y + m0z * m0z) * sqrt(m1x * m1x + m1y * m1y + m1z * m1z), 1e-300)
        agree1 = (m0x * m1x + m0y * m1y + m0z * m1z) / norm1

        f = 2 * i_q
        if agree1 > agree0:
            faces[f, 0], faces[f, 1], faces[f, 2] = v0, va, vb
            faces[f + 1, 0], faces[f + 1, 1], faces[f + 1, 2] = va, v2, vb
        else:
            faces[f, 0], faces[f, 1], faces[f, 2] = v0, va, v2
            faces[f + 1, 0], faces[f + 1, 1], faces[f + 1, 2] = v0, v2, vb
    return faces
