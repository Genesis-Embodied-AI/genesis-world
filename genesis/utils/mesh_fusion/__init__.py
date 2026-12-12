"""Fuse closed triangle meshes through input preparation, gap filling, exact union, and surface cleanup."""

from collections.abc import Sequence

import numpy as np

from .cavities import fill_thin_exact_cavities
from .cleanup import cleanup_surface
from .config import DEFAULT_CONFIG, FusionConfig, get_resolution
from .exact import union_boundary
from .gap_fill import append_gap_fill_solids
from .prepare import prepare_meshes

__all__ = ["DEFAULT_CONFIG", "FusionConfig", "fuse_meshes", "get_resolution"]


def fuse_meshes(
    meshes: Sequence[tuple[np.ndarray, np.ndarray]],
    max_gap: float,
    config: FusionConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Fuse closed triangle meshes into one manifold surface, filling gaps narrower than max_gap.

    Parameters
    ----------
    meshes : Sequence of (verts, faces)
        Input closed triangle meshes, each with float vertex positions and integer triangle indices.
    max_gap : float
        Maximum gap width to bridge between distinct input meshes, in the same length units as vertices.
    config : FusionConfig, optional
        Geometry tolerances and limits for this fusion. Defaults to DEFAULT_CONFIG.

    Returns
    -------
    tuple[np.ndarray, np.ndarray] | None
        Manifold fused ``(verts, faces)`` arrays, or ``None`` if cleanup fails to produce a manifold surface.

    Notes
    -----
    The pipeline has four stages after input preparation.

    1. **Fill gaps.** Compute closest-feature footprints and build solids that bridge qualifying gaps between
       distinct input meshes.
    2. **Take the exact union.** Extract the boundary of the prepared input solids and the gap fills. Keep its vertex
       coordinates as exact rational numbers through cavity classification.
    3. **Round the boundary.** Fill thin cavities while the boundary is exact, then convert its vertex coordinates to
       float64.
    4. **Clean up the surface.** Split pinches, remove needle triangles, repair slivers, and fill remaining undersized
       cavities. Check that the resulting boundary is manifold.
    """
    prepared = prepare_meshes(meshes, max_gap, config)
    append_gap_fill_solids(prepared, max_gap, config)

    boundary = union_boundary(prepared.solids)
    # Classify thin cavities before rounding can change their connectivity.
    faces_exact = fill_thin_exact_cavities(boundary.vertices, boundary.faces, max_gap)
    used_idx, inverse_idx = np.unique(faces_exact, return_inverse=True)
    points = boundary.vertices[used_idx]
    verts_init = (points[:, :3] / points[:, 3:4]).astype(np.float64)
    faces_init = inverse_idx.reshape((-1, 3))

    out_resolution = get_resolution(np.linalg.norm(np.ptp(verts_init, axis=0)))
    return cleanup_surface(verts_init, faces_init, max_gap, out_resolution, config)
