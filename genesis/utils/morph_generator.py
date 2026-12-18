"""Functions building morphs procedurally, around the entities of a scene."""

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

import igl
import trimesh
from skimage.measure import marching_cubes

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.entities.rigid_entity.rigid_entity import compute_forward_kinematics

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity import RigidLink


def get_links_neutral_geometry(links: "Sequence[RigidLink]") -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Return the collision geoms of links at the neutral configuration of their entities, before the scene builds.

    Parameters
    ----------
    links : Sequence[RigidLink]
        The links, of the rigid entities of a single scene.

    Returns
    -------
    links_geoms_mesh : list[list[tuple[np.ndarray, np.ndarray]]]
        The world vertices and the faces of each collision geom of each link.
    """
    # FIXME: SIM-782 - Temporary design that runs the forward kinematics of the rigid entities outside their solver,
    # until the entities expose their geometry to the other solvers before the scene builds.
    solver = links[0].entity.solver if links else None
    if solver is None or any(link.entity.solver is not solver for link in links):
        gs.raise_exception("Expecting a non-empty sequence of links of the rigid entities of a single scene.")
    for link in links:
        if link.entity.desc.variants:
            gs.raise_exception(f"Link '{link.name}' belongs to a heterogeneous entity, which has no single geometry.")

    # The kinematics run over every entity of the solver in order, which holds the parent of an attached entity
    _, _, geoms_pos, geoms_quat, *_ = compute_forward_kinematics(solver.entities, n_envs=1)
    links_geoms_mesh = [
        [
            (
                gu.transform_by_trans_quat(geom.init_verts, geoms_pos[0, geom.idx], geoms_quat[0, geom.idx]),
                geom.init_faces,
            )
            for geom in link.geoms
        ]
        for link in links
    ]
    return links_geoms_mesh


def link_shell(links: "Sequence[RigidLink]", thickness: float) -> "gs.morphs.MeshSet":
    """Return a shell around links of rigid entities, as the morph of a skin of MPM particles.

    The shell holds the points whose distance to the nearest collision geom of the links lies between a sixth of
    'thickness' and 'thickness', the gap keeping the particles out of the geoms. It stands where the links stand at the
    neutral configuration of their entities, so add the rigid entities first. Attach each particle to the link nearest
    to it with ``MPMEntity.attach``.

    The cost grows with the volume of the box spanning the links over the cube of 'thickness', and a box too large for
    the thickness is refused: wrap the links in several shells, or thicken the shell.

    Parameters
    ----------
    links : Sequence[RigidLink]
        The links to wrap, of the rigid entities of a single scene, each holding a collision geom.
    thickness : float
        The distance (m) from the geoms to the outer surface of the shell.

    Returns
    -------
    shell : gs.morphs.MeshSet
        The shell, as a single mesh in world coordinates.
    """
    if not np.isfinite(thickness) or thickness <= 0.0:
        gs.raise_exception(f"The thickness of a link shell must be positive and finite, got {thickness}.")
    if not all(isinstance(link, gs.engine.entities.rigid_entity.RigidLink) for link in links):
        gs.raise_exception("Expecting a non-empty sequence of links of rigid entities.")
    links_geoms_mesh = get_links_neutral_geometry(links)
    for link, geoms_mesh in zip(links, links_geoms_mesh):
        if not geoms_mesh:
            gs.raise_exception(f"Link '{link.name}' has no collision geom to wrap.")
    geoms_mesh = [geom_mesh for geoms_mesh in links_geoms_mesh for geom_mesh in geoms_mesh]

    # The shell is the level set of the distance to the geoms offset by the thickness, cut half a node off the geoms,
    # since the grid rounds their edges inward by up to that much. The grid resolves the thickness with three nodes and
    # extends two nodes past the surface. The distance is computed on the nodes near each geom alone, since the others
    # lie farther than the padding from every geom.
    N_NODES_MAX = 1 << 22
    spacing = thickness / 3.0
    padding = thickness + 2.0 * spacing
    geoms_verts = np.concatenate([verts for verts, _ in geoms_mesh])
    lower = geoms_verts.min(axis=0) - padding
    n_nodes_axis = np.floor((geoms_verts.max(axis=0) + padding - lower) / spacing).astype(np.int64) + 1
    # The count is a Python integer, which a box spanning many nodes along each axis cannot overflow
    if math.prod(n_nodes_axis.tolist()) > N_NODES_MAX:
        gs.raise_exception(
            f"The links span a box too large to wrap in a shell of thickness {thickness} m. Wrap fewer or closer links "
            "per shell, or thicken the shell."
        )
    nodes_dist = np.full(n_nodes_axis, padding)
    for verts, faces in geoms_mesh:
        nodes_start = np.floor((verts.min(axis=0) - padding - lower) / spacing).astype(np.int64).clip(0)
        nodes_end = np.ceil((verts.max(axis=0) + padding - lower) / spacing).astype(np.int64) + 1
        nodes_end = np.minimum(nodes_end, n_nodes_axis)
        nodes_idx = np.stack(np.meshgrid(*map(np.arange, nodes_start, nodes_end), indexing="ij"), axis=-1)
        region = tuple(map(slice, nodes_start, nodes_end))
        nodes_pos = (lower + spacing * nodes_idx).reshape((-1, 3))
        geom_dist, *_ = igl.signed_distance(
            nodes_pos, verts, faces, sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER
        )
        nodes_dist[region] = np.minimum(nodes_dist[region], geom_dist.reshape(nodes_idx.shape[:-1]))
    nodes_level = np.maximum(nodes_dist - thickness, 0.5 * spacing - nodes_dist)
    verts, faces, *_ = marching_cubes(nodes_level, level=0.0, spacing=(spacing,) * 3)
    mesh = trimesh.Trimesh(vertices=lower + verts, faces=faces, process=False)
    # MeshSet is the morph taking a mesh held in memory
    return gs.morphs.MeshSet(files=[mesh], poss=[(0.0, 0.0, 0.0)], eulers=[(0.0, 0.0, 0.0)], scale=1.0)
