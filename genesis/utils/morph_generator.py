"""Functions building morphs procedurally, around the entities of a scene."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

import igl
import trimesh
from skimage.measure import marching_cubes

import genesis as gs

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity import RigidLink


def link_shell(links: "Sequence[RigidLink]", thickness: float) -> "gs.morphs.MeshSet":
    """Return a shell of uniform thickness around links of rigid entities, as the morph of a skin of MPM particles.

    Each member of the mesh set wraps one link: it holds the points outside the collision geoms of every link, with a
    small gap, whose distance to the nearest geom of its link lies below 'thickness', and that lie nearer to the geoms of
    its link than to those of the other links, so that the members split the shell where links meet. The members stand
    where the links stand at the neutral configuration of their entities, so add the rigid entities first. Attach the
    particles of each member to its link with ``gs.indices.Particle.nearest`` and ``gs.options.Particle.attached_link``.

    Parameters
    ----------
    links : Sequence[RigidLink]
        The links to wrap, of the rigid entities of a single scene, each holding a collision geom.
    thickness : float
        The thickness (m) of the shell.

    Returns
    -------
    shell : gs.morphs.MeshSet
        The shell, one member per link, in world coordinates.
    """
    if not np.isfinite(thickness) or thickness <= 0.0:
        gs.raise_exception(f"The thickness of a link shell must be positive and finite, got {thickness}.")
    if not links or not all(isinstance(link, gs.engine.entities.rigid_entity.RigidLink) for link in links):
        gs.raise_exception("Expecting a non-empty sequence of links of rigid entities.")
    solver = links[0].entity.solver
    links_geoms_mesh = solver.get_links_neutral_geometry(links)
    for link, geoms_mesh in zip(links, links_geoms_mesh):
        if not geoms_mesh:
            gs.raise_exception(f"Link '{link.name}' has no collision geom to wrap.")

    # A member is the level set of the distance to the geoms of its link offset by the thickness, cut where the geoms
    # of another link lie nearer, so that the members split the shell where links meet, and cut half a node off the
    # geoms of every link, since the grid rounds their edges inward by up to that much. The grid resolves the thickness
    # with three nodes and extends two nodes past the surface, its size being bounded.
    N_NODES_MAX = 128
    spacing = thickness / 3.0
    meshes = []
    for i_l, (link, geoms_mesh) in enumerate(zip(links, links_geoms_mesh)):
        geoms_verts = np.concatenate([verts for verts, _ in geoms_mesh])
        geoms_lower, geoms_upper = geoms_verts.min(axis=0), geoms_verts.max(axis=0)
        extent = (geoms_upper - geoms_lower).max()
        if extent / spacing + 11 > N_NODES_MAX:
            gs.raise_exception(
                f"Link '{link.name}' spans {extent:.3g} m, too large to wrap in a shell thinner than "
                f"{3.0 * extent / (N_NODES_MAX - 11):.3g} m, got {thickness} m."
            )
        lower, upper = geoms_lower - thickness - 2.0 * spacing, geoms_upper + thickness + 2.0 * spacing
        nodes_axis = [
            np.arange(lower_axis, upper_axis + spacing, spacing) for lower_axis, upper_axis in zip(lower, upper)
        ]
        nodes = np.stack(np.meshgrid(*nodes_axis, indexing="ij"), axis=-1).reshape((-1, 3))
        links_nodes_dist = np.stack(
            [
                np.min([igl.signed_distance(nodes, verts, faces)[0] for verts, faces in geoms_mesh], axis=0)
                for geoms_mesh in links_geoms_mesh
            ]
        )
        nodes_level = np.maximum(links_nodes_dist[i_l] - thickness, 0.5 * spacing - links_nodes_dist.min(axis=0))
        for j_l, nodes_dist in enumerate(links_nodes_dist):
            if j_l != i_l:
                nodes_level = np.maximum(nodes_level, links_nodes_dist[i_l] - nodes_dist)
        verts, faces, *_ = marching_cubes(
            nodes_level.reshape(tuple(map(len, nodes_axis))), level=0.0, spacing=(spacing,) * 3
        )
        meshes.append(trimesh.Trimesh(vertices=lower + verts, faces=faces, process=False))
    return gs.morphs.MeshSet(
        files=meshes, poss=[(0.0, 0.0, 0.0)] * len(meshes), eulers=[(0.0, 0.0, 0.0)] * len(meshes), scale=1.0
    )
