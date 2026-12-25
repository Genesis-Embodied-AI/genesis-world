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


def _build_edge_component_table() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Label, per cube sign-configuration (256 of them), the connected surface component of each of the 12 cube edges
    (-1 when the edge is inactive), count the components and flag the faces each component crosses twice.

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
            corner_inside[EDGE_ENDPOINTS[edge, 0]] != corner_inside[EDGE_ENDPOINTS[edge, 1]] for edge in range(12)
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
    # A surface can cross a face twice while staying connected inside the cell. Flag the faces where a single
    # component owns all four edges. The faces are paired by axis, negative side first.
    on_face = edge_component[:, _FACE_EDGES]
    pinched_faces = (on_face[..., 0] >= 0) & (on_face == on_face[..., :1]).all(axis=-1)
    return edge_component, n_components, pinched_faces


EDGE_COMPONENT, N_COMPONENTS, PINCHED_FACES = _build_edge_component_table()


@nb.jit(nopython=True, cache=True)
def find_active_cells(field: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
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
                        if field[i + CORNERS[corner, 0], j + CORNERS[corner, 1], k + CORNERS[corner, 2]] < level:
                            config |= 1 << corner
                    if config != 0 and config != 255:
                        if i_pass == 1:
                            cell[n_cells, 0] = i
                            cell[n_cells, 1] = j
                            cell[n_cells, 2] = k
                            cell_config[n_cells] = config
                        n_cells += 1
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


def split_nonmanifold_edges(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Un-weld self-touch pinches so every edge is shared by exactly two faces (edge-manifold).

    Manifold dual contouring can still route two iso-surface sheets that pinch inside a single cell through one shared
    vertex pair, leaving an edge incident to four faces. Splitting each vertex into one copy per connected fan of faces
    (fans joined only across manifold edges) separates such sheets. Vertex positions are duplicated unchanged and no face
    or winding is altered, so the volume, center of mass and inertia stay the same. Return the source index of each
    new vertex and the faces indexing them.
    """
    n_f = faces.shape[0]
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
    return src_vid, new_index.reshape(n_f, 3).astype(faces.dtype, copy=False)
