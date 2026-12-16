"""Fuse closed triangle meshes through input preparation, gap filling, manifold union, and surface cleanup."""

from collections.abc import Sequence

import manifold3d as m3d
import numpy as np

from .cleanup import cleanup_surface
from .config import get_resolution
from .gap_fill import append_gap_fill_solids
from .prepare import prepare_meshes
from .types import FusedMesh

__all__ = ["FusedMesh", "fuse_meshes"]


def _union_solids(solids: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute the boolean union of closed manifold solids via manifold3d."""
    manifolds = []
    for verts, faces in solids:
        mesh = m3d.Mesh64(
            vert_properties=np.ascontiguousarray(verts, dtype=np.float64),
            tri_verts=np.ascontiguousarray(faces, dtype=np.uint32),
        )
        solid = m3d.Manifold(mesh)
        if solid.status() != m3d.Error.NoError:
            return None
        manifolds.append(solid)
    if not manifolds:
        return None
    unioned = manifolds[0] if len(manifolds) == 1 else m3d.Manifold.batch_boolean(manifolds, m3d.OpType.Add)
    if unioned.status() != m3d.Error.NoError:
        return None
    out = unioned.to_mesh64()
    verts_out = np.asarray(out.vert_properties[:, :3], dtype=np.float64)
    faces_out = np.asarray(out.tri_verts, dtype=np.int64)
    if len(faces_out) == 0:
        return None
    return verts_out, faces_out


def fuse_meshes(
    meshes: Sequence[tuple[np.ndarray, np.ndarray]],
    max_gap: float,
) -> FusedMesh | None:
    """Fuse closed triangle meshes into one manifold surface, filling gaps narrower than max_gap.

    Parameters
    ----------
    meshes : Sequence of (verts, faces)
        Input closed triangle meshes, each with float vertex positions and integer triangle indices.
    max_gap : float
        Maximum gap width to bridge between distinct input meshes, in the same length units as vertices.

    Returns
    -------
    FusedMesh | None
        Manifold fused ``FusedMesh(verts, faces)``, or ``None`` if gap filling exceeds its cell cap, the boolean union
        fails, or cleanup fails to produce a manifold surface.

    Notes
    -----
    The pipeline has three stages after input preparation.

    1. **Fill gaps.** Compute closest-feature footprints and build solids that bridge qualifying gaps between
       distinct input meshes.
    2. **Take the manifold union.** Extract the exterior boundary of the prepared input solids and the gap fills via
       ``manifold3d``.
    3. **Clean up the surface.** Split pinches, remove needle triangles, repair slivers, and fill undersized cavities.
       Check that the resulting boundary is manifold.
    """
    prepared = prepare_meshes(meshes, max_gap)
    if not append_gap_fill_solids(prepared, max_gap):
        return None

    unioned = _union_solids(prepared.solids)
    if unioned is None:
        return None
    verts_init, faces_init = unioned

    out_resolution = get_resolution(np.linalg.norm(np.ptp(verts_init, axis=0)))
    cleaned = cleanup_surface(verts_init, faces_init, max_gap, out_resolution)
    if cleaned is None:
        return None
    return FusedMesh(cleaned[0], cleaned[1])
