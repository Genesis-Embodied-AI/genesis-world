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

    Each member of the mesh set wraps one link: it holds the points whose distance to the nearest collision geom of the
    link lies between 0 and 'thickness', nearer to the geoms of that link than to those of the other links, so that the
    members split the shell where links meet, and hollow where the geoms of any link stand. The members stand where the
    links stand at the neutral configuration of their entities, so add the rigid entities first. Attach the particles of
    each member to its link with ``gs.indices.Particle.nearest`` and ``gs.options.Particle.attached_link``.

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
    *_, links_geoms_mesh = links[0].entity.solver.get_links_neutral_geometry(links)
    for link, geoms_mesh in zip(links, links_geoms_mesh):
        if not geoms_mesh:
            gs.raise_exception(f"Link '{link.name}' has no collision geom to wrap.")

    # The outer surface of a member is the level set of the distance to the geoms of its link, cut where the geoms of
    # another link lie nearer, so that the members split the shell where links meet. It is extracted on a grid fine
    # enough to resolve the thickness, capped for links much larger than it, extending two nodes past the surface.
    N_NODES_MAX = 128
    meshes = []
    for i_l, geoms_mesh in enumerate(links_geoms_mesh):
        geoms_verts = np.concatenate([verts for verts, _ in geoms_mesh])
        geoms_lower, geoms_upper = geoms_verts.min(axis=0), geoms_verts.max(axis=0)
        spacing = max(thickness / 3.0, ((geoms_upper - geoms_lower).max() + 2.0 * thickness) / (N_NODES_MAX - 5))
        lower, upper = geoms_lower - thickness - 2.0 * spacing, geoms_upper + thickness + 2.0 * spacing
        nodes_axis = [
            np.arange(lower_axis, upper_axis + spacing, spacing) for lower_axis, upper_axis in zip(lower, upper)
        ]
        nodes = np.stack(np.meshgrid(*nodes_axis, indexing="ij"), axis=-1).reshape((-1, 3))
        links_nodes_dist = [
            np.min([igl.signed_distance(nodes, verts, faces)[0] for verts, faces in link_geoms_mesh], axis=0)
            for link_geoms_mesh in links_geoms_mesh
        ]
        nodes_level = links_nodes_dist[i_l] - thickness
        for j_l, nodes_dist in enumerate(links_nodes_dist):
            if j_l != i_l:
                nodes_level = np.maximum(nodes_level, links_nodes_dist[i_l] - nodes_dist)
        outer_verts, outer_faces, *_ = marching_cubes(
            nodes_level.reshape(tuple(map(len, nodes_axis))), level=0.0, spacing=(spacing,) * 3
        )
        # The geoms of every link facing inward hollow the shell out: the winding numbers of the outer surface and of
        # a geom cancel inside the geom, and those of overlapping geoms leave their overlap outside too
        all_geoms_mesh = [geom_mesh for link_geoms_mesh in links_geoms_mesh for geom_mesh in link_geoms_mesh]
        verts, faces = trimesh.util.append_faces(
            [lower + outer_verts, *(verts for verts, _ in all_geoms_mesh)],
            [outer_faces, *(faces[:, ::-1] for _, faces in all_geoms_mesh)],
        )
        meshes.append(trimesh.Trimesh(vertices=verts, faces=faces, process=False))
    return gs.morphs.MeshSet(
        files=meshes, poss=[(0.0, 0.0, 0.0)] * len(meshes), eulers=[(0.0, 0.0, 0.0)] * len(meshes), scale=1.0
    )
