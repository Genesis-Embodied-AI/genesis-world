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


class ExactBoundary(NamedTuple):
    """Closed triangle surface with exact rational homogeneous vertex coordinates."""

    vertices: np.ndarray
    """Homogeneous exact integer coordinates (x, y, z, w) of shape (n_verts, 4)."""

    faces: np.ndarray
    """Oriented triangle vertex indices of shape (n_faces, 3)."""

    source_face_idx: np.ndarray
    """Index of the originating input face for each output triangle, shape (n_faces,)."""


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


class SliverMasks(NamedTuple):
    """Per-face boolean masks of detected slivers and depth-band sliver candidates."""

    is_thin_solid: np.ndarray
    """Faces whose inward probe lies outside the solid (thin fin or sliver)."""

    is_thin_empty: np.ndarray
    """Faces whose outward probe lies inside the solid (thin slit)."""

    is_depth_solid: np.ndarray
    """Faces flagged as thin-solid at the deeper repair-growth probe."""

    is_depth_empty: np.ndarray
    """Faces flagged as thin-empty at the deeper repair-growth probe."""


class RepairResult(NamedTuple):
    """Output mesh and optional modified bounding boxes from one local sliver-repair pass."""

    verts: np.ndarray
    """Repaired vertex coordinates, shape (n_verts, 3)."""

    faces: np.ndarray
    """Repaired triangle indices, shape (n_faces, 3)."""

    mod_lo: np.ndarray | None
    """Per-box lower bounds around modified faces, or None after a global rebuild."""

    mod_hi: np.ndarray | None
    """Per-box upper bounds around modified faces, or None after a global rebuild."""
