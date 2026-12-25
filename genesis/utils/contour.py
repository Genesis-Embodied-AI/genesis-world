"""Grid contours shared by the watertight wrap of rigid meshes and the surface nets of particle fluids."""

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


# Neighboring cells see the corners of their shared face in the same cyclic order. Each face edge k
# joins corners k and k+1. Both cells must pair crossings identically, including at a saddle.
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


def _build_edge_component_table() -> tuple[np.ndarray, ...]:
    """Label the connected surface component of each active cube edge (-1 for an inactive edge).

    A face with two crossings joins their edges. A saddle face has four crossings and two ways to pair
    them. Reserve one bit per saddle, so a cell with k saddles has 2**k possible rows for its corner signs.
    The first row separates diagonally touching interiors, as required by the rigid wrap. Each set bit
    connects the interior across that face instead. One vertex per component keeps separate sheets apart.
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
    # When a single component crosses one face twice, switching the pairing splits its loop in two.
    # This can separate two sheets inside a cell without changing the pairing on any of its other faces.
    on_face = edge_component[:, _FACE_EDGES]
    pinched = (on_face[..., 0] >= 0) & (on_face == on_face[..., :1]).all(axis=-1)
    split = np.where(pinched, first[:, None] + (pairings[:, None] ^ saddle_bit[sign_patterns]), -1)
    return edge_component, n_components, split, start, saddle_bit


EDGE_COMPONENT, N_COMPONENTS, SPLIT_CONFIG, _CONFIG_START, _SADDLE_BIT = _build_edge_component_table()


@nb.jit(nopython=True, cache=True)
def find_active_cells(field: np.ndarray, level: float, resolve_saddles: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return the cells crossing the level and their rows in the edge component table.

    Counting active cells before filling the arrays spares a temporary the size of the grid. For a sampled
    fluid surface, resolve_saddles uses the values at all four corners of each ambiguous face.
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
    samples = np.empty(4)
    for i_cell, signs in enumerate(cell_config):
        config = _CONFIG_START[signs]
        if resolve_saddles and _CONFIG_START[signs + 1] > config + 1:
            x, y, z = cell[i_cell]
            for face, bit in enumerate(_SADDLE_BIT[signs]):
                if bit == 0:
                    continue
                for vertex, corner in enumerate(_FACE_CORNERS[face]):
                    dx, dy, dz = CORNERS[corner]
                    samples[vertex] = field[x + dx, y + dy, z + dz] - level
                # The bilinear interpolant connects the diagonal with the larger product. When the saddle
                # lies exactly on the surface, both cells leave the two interiors separate.
                a, b, c, d = samples
                det = a * c - b * d
                if (a < 0 and det > 0) or (a >= 0 and det < 0):
                    config += bit
        cell_config[i_cell] = config
    return cell, cell_config


def triangulate_quads(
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
