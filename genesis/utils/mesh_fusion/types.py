"""Shared named data structures passed between mesh-fusion pipeline stages."""

from enum import IntEnum
from typing import NamedTuple

import numpy as np

from genesis.utils.mesh import BoxBVH


class FeatureKind(IntEnum):
    """Target feature type on mesh B for a footprint cell."""

    FACE = 0
    EDGE = 1
    VERTEX = 2


class FusedMesh(NamedTuple):
    """Manifold fused triangle mesh returned by ``fuse_meshes``."""

    verts: np.ndarray
    """Vertex positions, shape (n_verts, 3)."""

    faces: np.ndarray
    """Oriented triangle vertex indices, shape (n_faces, 3)."""


class FootprintCell(NamedTuple):
    """Convex footprint polygon on mesh A paired with its target feature on mesh B."""

    polygon: np.ndarray
    """Footprint polygon vertices on face ``face_a_idx`` of mesh A, shape (n_verts, 3)."""

    ends: np.ndarray
    """Closest points on the target feature of mesh B, shape (n_verts, 3)."""

    directions: np.ndarray
    """Unit segment directions pointing from mesh A toward mesh B, shape (n_verts, 3)."""

    face_a_idx: int
    """Index of the source face on mesh A."""

    feature_kind: FeatureKind
    """Target feature kind on mesh B."""

    feature_idx: int
    """Index of the target feature on mesh B."""


class MeshPrecomp(NamedTuple):
    """Precomputed bounding boxes and BVH for one input mesh."""

    lower: np.ndarray
    """Per-face AABB lower corners, shape (n_faces, 3)."""

    upper: np.ndarray
    """Per-face AABB upper corners, shape (n_faces, 3)."""

    bvh: BoxBVH
    """Box BVH over the mesh faces."""
