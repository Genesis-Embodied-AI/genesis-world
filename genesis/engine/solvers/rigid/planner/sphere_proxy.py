from typing import NamedTuple

import numpy as np

import genesis as gs
import genesis.utils.geom as gu


class GeomSphereProxy(NamedTuple):
    """Conservative sphere cover of a single geom, expressed in its link frame."""

    pos: np.ndarray
    radius: np.ndarray


# Coverage targets and sphere candidates are deterministically subsampled to these budgets so the greedy set cover
# stays bounded per geom. The final certificate runs against the full target set, so subsampling never drops coverage.
_MAX_CANDIDATES = 512
_MAX_TARGETS = 2048


def _subsample(points, budget):
    if len(points) <= budget:
        return points
    step = -(-len(points) // budget)
    return points[::step]


def _greedy_sphere_cover(candidates_pos, candidates_radius, targets, delta_cover, n_max_spheres):
    dist = np.linalg.norm(targets[None, :, :] - candidates_pos[:, None, :], axis=-1)
    is_covering = dist <= (candidates_radius[:, None] - delta_cover)

    spheres_idx = []
    is_uncovered = np.ones(len(targets), dtype=bool)
    while is_uncovered.any() and len(spheres_idx) < n_max_spheres:
        gains = (is_covering & is_uncovered).sum(axis=1)
        i_best = np.argmax(gains)
        if gains[i_best] == 0:
            break
        spheres_idx.append(i_best)
        is_uncovered &= ~is_covering[i_best]
    return spheres_idx, not is_uncovered.any()


def _fill_from_sdf(geom, n_max_spheres, sphere_pad):
    sdf_grid = geom.desc.mesh.get_sdf_grid(geom.desc.sdf)
    sdf_val = sdf_grid.value
    # Half grid-cell diagonal bounds the distance from any volume point to the nearest grid node or surface vertex
    delta_cover = 0.5 * np.sqrt(3.0) * np.max(geom.desc.sdf.cell_size)

    nodes_idx = np.argwhere(sdf_val < 0.0)
    T_sdf_to_mesh = np.linalg.inv(sdf_grid.T_mesh_to_sdf)
    interior_pos = (
        nodes_idx @ T_sdf_to_mesh[:3, :3].T + T_sdf_to_mesh[:3, 3]
        if len(nodes_idx)
        else np.zeros((0, 3), dtype=gs.np_float)
    )
    interior_depth = -sdf_val[tuple(nodes_idx.T)] if len(nodes_idx) else np.zeros(0, dtype=gs.np_float)
    surface_pos = geom.init_verts

    targets = np.concatenate([interior_pos, surface_pos], axis=0)
    targets_sub = _subsample(targets, _MAX_TARGETS)

    # Deepest-first ordering keeps the largest inscribed spheres available under the sphere budget
    order = np.argsort(-interior_depth, kind="stable")
    candidates_pos = _subsample(np.concatenate([interior_pos[order], surface_pos], axis=0), _MAX_CANDIDATES)
    candidates_depth = _subsample(
        np.concatenate([interior_depth[order], np.zeros(len(surface_pos), dtype=gs.np_float)]), _MAX_CANDIDATES
    )

    pad = sphere_pad + delta_cover
    while True:
        candidates_radius = candidates_depth + pad
        spheres_idx, is_covered = _greedy_sphere_cover(
            candidates_pos, candidates_radius, targets_sub, delta_cover, n_max_spheres
        )
        if is_covered and spheres_idx:
            pos, radius = candidates_pos[spheres_idx], candidates_radius[spheres_idx]
            dist = np.linalg.norm(targets[None, :, :] - pos[:, None, :], axis=-1)
            if (dist <= (radius[:, None] - delta_cover)).any(axis=0).all():
                return pos, radius
        pad *= 2.0
        gs.logger.debug(f"Sphere proxy of geom {geom.idx} not certified, retrying with padding {pad:.4f}.")


def _fill_box(geom, n_max_spheres):
    """Cover an axis-aligned box with an optimal grid of circumscribing spheres."""
    sx, sy, sz = geom.data[:3]
    best_r = np.inf
    best_n = (1, 1, 1)
    for nx in range(1, n_max_spheres + 1):
        for ny in range(1, n_max_spheres // nx + 1):
            nz = max(1, n_max_spheres // (nx * ny))
            r = 0.5 * np.sqrt((sx / nx) ** 2 + (sy / ny) ** 2 + (sz / nz) ** 2)
            is_tie = np.isclose(r, best_r, rtol=gs.EPS, atol=0.0)
            if (r < best_r and not is_tie) or (is_tie and nx * ny * nz < best_n[0] * best_n[1] * best_n[2]):
                best_r = r
                best_n = (nx, ny, nz)
    nx, ny, nz = best_n
    xs = ((np.arange(nx, dtype=gs.np_float) + 0.5) / nx - 0.5) * sx
    ys = ((np.arange(ny, dtype=gs.np_float) + 0.5) / ny - 0.5) * sy
    zs = ((np.arange(nz, dtype=gs.np_float) + 0.5) / nz - 0.5) * sz
    pos = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    radius = np.full(len(pos), best_r + gs.EPS, dtype=gs.np_float)
    return pos, radius


def build_geom_sphere_proxy(geom, n_max_spheres, sphere_pad):
    """Build a conservative sphere cover of a geom's collision volume in its link frame.

    The union of the returned spheres contains the geom volume. Spherical geoms return a single exact sphere. Box geoms
    return a tight analytical grid cover. Other bounded geoms greedily cover interior signed distance field (SDF) nodes
    and surface vertices, certified against the full target set.

    Parameters
    ----------
    geom : RigidGeom
        The collision geom to cover.
    n_max_spheres : int
        Maximum number of spheres allocated to this geom.
    sphere_pad : float
        Base padding added to each sphere radius, in meters.

    Returns
    -------
    proxy : GeomSphereProxy
        Sphere centers in the link frame and their radii.
    """
    if geom.type == gs.GEOM_TYPE.SPHERE:
        pos_geom = np.zeros((1, 3), dtype=gs.np_float)
        radius = np.array([geom.data[0]], dtype=gs.np_float)
    elif geom.type == gs.GEOM_TYPE.BOX:
        pos_geom, radius = _fill_box(geom, n_max_spheres)
    elif geom.type == gs.GEOM_TYPE.PLANE:
        gs.raise_exception("Sphere proxies cannot cover unbounded plane geoms.")
    else:
        pos_geom, radius = _fill_from_sdf(geom, n_max_spheres, sphere_pad)

    pos_link = gu.transform_by_trans_quat(pos_geom, geom.init_pos, geom.init_quat)
    return GeomSphereProxy(pos=pos_link.astype(gs.np_float), radius=radius.astype(gs.np_float))
