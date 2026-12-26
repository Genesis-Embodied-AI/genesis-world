from functools import lru_cache
from math import ceil, floor, sqrt

import numpy as np

import igl
import manifold3d
import numba as nb
import pysplashsurf
from skimage.measure import marching_cubes
import trimesh

import genesis as gs

from . import contour
from .mesh import MESH_CACHE_MATCH_RTOL, create_ellipsoid, get_ptc_cache


def trimesh_to_particles_simple(mesh, p_size, sampler):
    """Sample the bounding box and keep the particle centers inside the mesh.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Triangle mesh enclosing the volume to sample.
    p_size : float
        Particle diameter in the units of the mesh.
    sampler : str
        'random' draws points uniformly. 'regular' fits a grid to the bounds. 'regular-min-volume' removes layers where
        necessary to keep each cell volume at least p_size**3 within the mesh tolerance.

    Returns
    -------
    positions : np.ndarray, shape (n_particles, 3)
        Particle centers in the frame of the mesh.
    """
    assert sampler in ("random", "regular", "regular-min-volume")

    # The particles the random sampler draws follow the state of the global generator, which 'gs.init' seeds and the
    # sampling advances. An entry is therefore keyed on the state the sampling starts from and holds the state it ends
    # at, which a hit restores, so that a run draws exactly what it would draw without the cache.
    random_state = np.random.get_state() if sampler == "random" else None
    # A change within the mesh cache tolerance can add an entire layer to the fitted grid or change the number
    # of random draws. Both depend on the exact sampling bounds.
    cache = get_ptc_cache(mesh.vertices, mesh.faces, p_size, sampler, random_state, bounds=mesh.bounds)

    entry = cache.load()
    if entry is not None:
        gs.logger.debug("Sampled particles file (`.ptc`) found in cache.")
        positions, random_state_end = entry
        if random_state_end is not None:
            np.random.set_state(random_state_end)
        return positions

    gs.logger.info(f"Sampling particles with ~<{sampler}>~ sampler and generating `.ptc` file...")
    # sample a cube first
    box_size = mesh.bounds[1] - mesh.bounds[0]
    box_center = (mesh.bounds[1] + mesh.bounds[0]) / 2
    positions = _box_to_particles(p_size=p_size, pos=box_center, size=box_size, sampler=sampler)
    # reject out-of-boundary particles
    # See compute_sdf_data in genesis/utils/mesh.py for the sign computation
    sd, *_ = igl.signed_distance(
        positions, mesh.vertices, mesh.faces, sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER
    )
    positions = positions[sd < 0.0]

    cache.save((positions, np.random.get_state() if sampler == "random" else None))

    return positions


def trimesh_to_particles_pbs(mesh, p_size, sampler):
    """Sample particles uniformly in the volume of a mesh, following Kugelstadt et al. 2021.

    Particles are seeded on a lattice inside the mesh, then relaxed by a few smoothed-particle hydrodynamics (SPH) steps
    that even out their density while keeping them inside. The sampler is named 'pbs-<res>', 'res' being the number of
    cells per axis of the signed distance field of the mesh that holds the particles inside.
    """
    assert "pbs" in sampler

    # The physics-based sampler draws nothing from the global generator, which its entries leave out of their key
    cache = get_ptc_cache(mesh.vertices, mesh.faces, p_size, sampler, None)
    positions = cache.load()
    if positions is not None:
        gs.logger.debug("Sampled particles file (`.ptc`) found in cache.")
    else:
        gs.logger.info(f"Sampling particles with ~<{sampler}>~ sampler and generating `.ptc` file...")
        sdf_res = int(sampler.split("-")[-1])
        # This method samples denser particles than the 'random' and 'regular' samplers at the same radius
        radius = 1.104 * p_size / 2

        # Signed distance field, positive inside, over the bounding box of the mesh padded by the support radius
        origin = mesh.bounds[0] - 4.0 * radius
        cell_size = (mesh.bounds[1] + 4.0 * radius - origin) / sdf_res
        nodes = origin + cell_size * np.stack(np.meshgrid(*[np.arange(sdf_res + 1)] * 3, indexing="ij"), axis=-1)
        sdf, *_ = igl.signed_distance(nodes.reshape((-1, 3)), mesh.vertices, mesh.faces)
        sdf = -sdf.reshape((sdf_res + 1,) * 3)

        # The particles are seeded slightly closer than their final spacing, on layers of rows offset by a radius
        # every other row, then relaxed towards a uniform density
        seed_radius = 0.95 * radius
        spacing = np.array([2.0 * seed_radius, np.sqrt(3.0) * seed_radius, 2.0 * seed_radius])
        lattice_x, lattice_y, lattice_z = [
            np.arange(mesh.bounds[0][k], mesh.bounds[1][k] + 0.5 * spacing[k], spacing[k]) for k in range(3)
        ]
        lattice_x, lattice_y, lattice_z = [
            lattice_x[lattice_x <= mesh.bounds[1][0]],
            lattice_y[lattice_y <= mesh.bounds[1][1]],
            lattice_z[lattice_z <= mesh.bounds[1][2]],
        ]
        grid_z, grid_y, grid_x = np.meshgrid(lattice_z, np.arange(len(lattice_y)), lattice_x, indexing="ij")
        is_row_odd = grid_y % 2 == 1
        positions = np.stack(
            (
                grid_x + is_row_odd * seed_radius,
                lattice_y[grid_y] + seed_radius,
                grid_z + ~is_row_odd * seed_radius,
            ),
            axis=-1,
        ).reshape((-1, 3))
        positions = _relax_volume_sampling(positions, sdf, origin, cell_size, radius, n_steps=100)
        cache.save(positions)

    return positions


@nb.jit(nopython=True, cache=True)
def _interpolate_sdf(sdf, origin, cell_size, point):
    """Interpolate trilinearly a signed distance field sampled on the nodes of a regular grid, and its gradient.

    Return the distance followed by the 3 components of its gradient, the distance being infinite outside the grid.
    """
    c_x = (point[0] - origin[0]) / cell_size[0]
    c_y = (point[1] - origin[1]) / cell_size[1]
    c_z = (point[2] - origin[2]) / cell_size[2]
    if not (0.0 <= c_x <= sdf.shape[0] - 1 and 0.0 <= c_y <= sdf.shape[1] - 1 and 0.0 <= c_z <= sdf.shape[2] - 1):
        return np.inf, 0.0, 0.0, 0.0
    i_x, i_y, i_z = min(int(c_x), sdf.shape[0] - 2), min(int(c_y), sdf.shape[1] - 2), min(int(c_z), sdf.shape[2] - 2)
    f_x, f_y, f_z = c_x - i_x, c_y - i_y, c_z - i_z
    dist, grad_x, grad_y, grad_z = 0.0, 0.0, 0.0, 0.0
    for o_x in range(2):
        w_x, dw_x = (f_x, 1.0) if o_x else (1.0 - f_x, -1.0)
        for o_y in range(2):
            w_y, dw_y = (f_y, 1.0) if o_y else (1.0 - f_y, -1.0)
            for o_z in range(2):
                w_z, dw_z = (f_z, 1.0) if o_z else (1.0 - f_z, -1.0)
                value = sdf[i_x + o_x, i_y + o_y, i_z + o_z]
                dist += w_x * w_y * w_z * value
                grad_x += dw_x * w_y * w_z * value
                grad_y += w_x * dw_y * w_z * value
                grad_z += w_x * w_y * dw_z * value
    return dist, grad_x / cell_size[0], grad_y / cell_size[1], grad_z / cell_size[2]


@nb.jit(nopython=True, cache=True, parallel=True)
def _relax_volume_sampling(positions, sdf, origin, cell_size, radius, n_steps):
    """Relax particles sampling the volume of a shape towards a uniform density, keeping them inside the shape.

    The shape is the positive region of a signed distance field sampled on a grid (see '_interpolate_sdf'). Each step
    pulls neighbors to a spacing of one diameter (cohesion) and particles near the boundary towards it (adhesion), then
    corrects the density by one pressure iteration of divergence-free SPH, before projecting back inside any particle
    closer to the boundary than its radius. Only the seeds inside the shape are kept.
    """
    diameter = 2.0 * radius
    support_radius = 4.0 * radius
    volume = diameter**3
    density_rest = 1000.0
    mass = volume * density_rest
    cohesion, adhesion, cfl_factor, eps = 4.0, 2.0, 0.5, 1e-5
    # Coincident particles have no direction to push each other along
    dist_min = 1e-6 * radius

    is_inside = np.empty(len(positions), dtype=np.bool_)
    for i in nb.prange(len(positions)):
        is_inside[i] = 0.0 < _interpolate_sdf(sdf, origin, cell_size, positions[i])[0] < np.inf
    positions = positions[is_inside]

    n_points = len(positions)
    if n_points == 0:
        return positions
    densities = np.empty(n_points, dtype=positions.dtype)
    factors = np.empty(n_points, dtype=positions.dtype)
    corrs = np.empty((n_points, 3), dtype=positions.dtype)
    corrs_sqr = np.empty(n_points, dtype=positions.dtype)
    for i_step in range(n_steps):
        neighbors_start, neighbors_idx = _find_neighbors(positions, positions, support_radius)

        for i in nb.prange(n_points):
            density = 0.0
            for i_n in range(neighbors_start[i], neighbors_start[i + 1]):
                j = neighbors_idx[i_n]
                d_x, d_y, d_z = (
                    positions[i, 0] - positions[j, 0],
                    positions[i, 1] - positions[j, 1],
                    positions[i, 2] - positions[j, 2],
                )
                density += _cubic_spline_kernel(np.sqrt(d_x**2 + d_y**2 + d_z**2), support_radius)
            densities[i] = mass * density

        # Cohesion and adhesion, then the inverse diagonal of the pressure system of divergence-free SPH
        for i in nb.prange(n_points):
            corr_x, corr_y, corr_z = 0.0, 0.0, 0.0
            grad_x, grad_y, grad_z, grad_sqr_sum = 0.0, 0.0, 0.0, 0.0
            for i_n in range(neighbors_start[i], neighbors_start[i + 1]):
                j = neighbors_idx[i_n]
                d_x, d_y, d_z = (
                    positions[i, 0] - positions[j, 0],
                    positions[i, 1] - positions[j, 1],
                    positions[i, 2] - positions[j, 2],
                )
                dist = np.sqrt(d_x**2 + d_y**2 + d_z**2)
                if dist > dist_min:
                    cohesion_scale = cohesion * mass / densities[j] * (dist - diameter)
                    cohesion_scale *= _cubic_spline_kernel(dist, support_radius) / dist
                    corr_x -= cohesion_scale * d_x
                    corr_y -= cohesion_scale * d_y
                    corr_z -= cohesion_scale * d_z
                    grad_scale = volume * _cubic_spline_kernel_derivative(dist, support_radius)
                    grad_x += grad_scale * d_x / dist
                    grad_y += grad_scale * d_y / dist
                    grad_z += grad_scale * d_z / dist
                    grad_sqr_sum += grad_scale**2
            sdf_dist, sdf_grad_x, sdf_grad_y, sdf_grad_z = _interpolate_sdf(sdf, origin, cell_size, positions[i])
            if sdf_dist < support_radius:
                adhesion_scale = adhesion * mass / densities[i] * sdf_dist
                adhesion_scale *= _cubic_spline_kernel(abs(sdf_dist), support_radius)
                adhesion_scale /= np.sqrt(sdf_grad_x**2 + sdf_grad_y**2 + sdf_grad_z**2)
                corr_x -= adhesion_scale * sdf_grad_x
                corr_y -= adhesion_scale * sdf_grad_y
                corr_z -= adhesion_scale * sdf_grad_z
            corrs[i, 0], corrs[i, 1], corrs[i, 2] = corr_x, corr_y, corr_z
            grad_sqr_sum += grad_x**2 + grad_y**2 + grad_z**2
            factors[i] = -1.0 / grad_sqr_sum if grad_sqr_sum > eps else 0.0

        # One pressure iteration of divergence-free SPH towards the rest density
        for i in nb.prange(n_points):
            k_i = (densities[i] / density_rest - 1.0) * factors[i]
            for i_n in range(neighbors_start[i], neighbors_start[i + 1]):
                j = neighbors_idx[i_n]
                k_sum = k_i + (densities[j] / density_rest - 1.0) * factors[j]
                d_x, d_y, d_z = (
                    positions[i, 0] - positions[j, 0],
                    positions[i, 1] - positions[j, 1],
                    positions[i, 2] - positions[j, 2],
                )
                dist = np.sqrt(d_x**2 + d_y**2 + d_z**2)
                if dist > dist_min and abs(k_sum) > eps:
                    pressure_scale = k_sum * volume * _cubic_spline_kernel_derivative(dist, support_radius) / dist
                    corrs[i, 0] += pressure_scale * d_x
                    corrs[i, 1] += pressure_scale * d_y
                    corrs[i, 2] += pressure_scale * d_z
            corrs_sqr[i] = corrs[i, 0] ** 2 + corrs[i, 1] ** 2 + corrs[i, 2] ** 2

        # The step is bounded so that no particle moves farther than a fraction of its diameter
        max_corr_sqr = corrs_sqr.max()
        step_size = min(cfl_factor * 0.4 * diameter / np.sqrt(max_corr_sqr), 1.0) if max_corr_sqr > 0.0 else 1.0
        for i in nb.prange(n_points):
            for k in range(3):
                positions[i, k] += step_size * corrs[i, k]
            sdf_dist, sdf_grad_x, sdf_grad_y, sdf_grad_z = _interpolate_sdf(sdf, origin, cell_size, positions[i])
            if sdf_dist < radius:
                projection_scale = radius - sdf_dist
                projection_scale /= np.sqrt(sdf_grad_x**2 + sdf_grad_y**2 + sdf_grad_z**2)
                positions[i, 0] += projection_scale * sdf_grad_x
                positions[i, 1] += projection_scale * sdf_grad_y
                positions[i, 2] += projection_scale * sdf_grad_z
    return positions


def _box_to_particles(p_size, pos, size, sampler):
    lower = pos - size / 2
    upper = pos + size / 2

    n_particles_axes = np.maximum(np.round(size / p_size).astype(gs.np_int), 1)
    if sampler == "random":
        n_particles = np.prod(n_particles_axes)
        # The draws are scaled by separate numpy operations, each rounded exactly, so that every platform samples the
        # same positions. The compiled scaling of 'np.random.uniform' rounds differently from one platform to another.
        positions = lower + np.random.random((n_particles, 3)) * (upper - lower)
    elif sampler in ("regular", "regular-min-volume"):
        p_lower = lower + 0.5 * p_size
        p_upper = upper - 0.5 * p_size
        if sampler == "regular-min-volume":
            # A wider interval on one axis can compensate for a shorter one on another. A single layer occupies one
            # particle diameter and belongs at the center.
            single_axis_mask = n_particles_axes == 1
            pitch = np.where(single_axis_mask, p_size, (size - p_size) / np.maximum(n_particles_axes - 1, 1))
            # The cache treats meshes within this relative tolerance as the same geometry
            min_pitch = p_size / (1.0 + MESH_CACHE_MATCH_RTOL)
            compressed_mask = (pitch < min_pitch) & (np.prod(pitch) < min_pitch**3)
            n_particles_axes = n_particles_axes - compressed_mask
            # Center whole layers along the compressed axes, leaving the excess at both ends
            half_span = (n_particles_axes - 1) * (0.5 * p_size)
            centered_mask = compressed_mask | single_axis_mask
            p_lower = np.where(centered_mask, pos - half_span, p_lower)
            p_upper = np.where(centered_mask, pos + half_span, p_upper)
        x, y, z = (np.linspace(p_lower[i], p_upper[i], n_particles_axes[i]) for i in range(3))
        positions = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1).reshape((-1, 3))
    else:
        gs.raise_exception(
            f"Unsupported sampler: {sampler!r}. Expected 'pbs-<res>', 'random', 'regular' or 'regular-min-volume'."
        )
    return positions


def _primitive_to_particles(primitive, p_size, sampler):
    """The 'pbs' samplers sample the mesh of the primitive, the others fill the bounding box of the exact primitive."""
    # The random and regular samplers test the exact primitive rather than going through 'trimesh_to_particles_simple',
    # whose signed distance is slower and whose cache would store one entry per emission of the random sampler.
    if "pbs" in sampler:
        return trimesh_to_particles_pbs(primitive, p_size, sampler)
    if isinstance(primitive, trimesh.primitives.Box):
        return _box_to_particles(p_size=p_size, pos=np.zeros(3), size=primitive.primitive.extents, sampler=sampler)
    # The cylinder rejects particles by their distance to the z axis, the sphere by their distance to the origin
    radius = primitive.primitive.radius
    if isinstance(primitive, trimesh.primitives.Cylinder):
        size, n_axes = np.array((2.0 * radius, 2.0 * radius, primitive.primitive.height)), 2
    else:
        size, n_axes = np.full(3, 2.0 * radius), 3
    positions = _box_to_particles(p_size=p_size, pos=np.zeros(3), size=size, sampler=sampler)
    return positions[np.linalg.norm(positions[:, :n_axes], axis=-1) <= radius]


def box_to_particles(p_size=0.01, pos=(0.0, 0.0, 0.0), size=(1.0, 1.0, 1.0), sampler="random"):
    """Sample particles inside a box aligned with the world axes.

    Parameters
    ----------
    p_size : float, optional
        The diameter of the particles. Defaults to 0.01.
    pos : array_like, shape (3,), optional
        The center of the box. Defaults to the origin.
    size : array_like, shape (3,), optional
        The extents of the box along each axis. Defaults to (1.0, 1.0, 1.0).
    sampler : str, optional
        'regular' fits a grid to the bounds. 'regular-min-volume' removes layers where necessary to keep the cell volume
        at least p_size**3. 'pbs-<res>' relaxes a grid using a signed distance field of resolution <res>. The default
        'random' draws points uniformly.

    Returns
    -------
    positions : np.ndarray, shape (n_particles, 3)
        The positions of the particles.
    """
    return _primitive_to_particles(trimesh.primitives.Box(extents=size), p_size, sampler) + pos


def cylinder_to_particles(p_size=0.01, pos=(0.0, 0.0, 0.0), radius=0.5, height=1.0, sampler="random"):
    """Sample particles inside a cylinder whose axis is the z axis.

    Parameters
    ----------
    p_size : float, optional
        The diameter of the particles. Defaults to 0.01.
    pos : array_like, shape (3,), optional
        The center of the cylinder. Defaults to the origin.
    radius : float, optional
        The radius of the cylinder. Defaults to 0.5.
    height : float, optional
        The height of the cylinder. Defaults to 1.0.
    sampler : str, optional
        The sampler (see ``box_to_particles``). Defaults to 'random'.

    Returns
    -------
    positions : np.ndarray, shape (n_particles, 3)
        The positions of the particles.
    """
    return _primitive_to_particles(trimesh.primitives.Cylinder(radius=radius, height=height), p_size, sampler) + pos


def sphere_to_particles(p_size=0.01, pos=(0.0, 0.0, 0.0), radius=0.5, sampler="random"):
    """Sample particles inside a sphere.

    Parameters
    ----------
    p_size : float, optional
        The diameter of the particles. Defaults to 0.01.
    pos : array_like, shape (3,), optional
        The center of the sphere. Defaults to the origin.
    radius : float, optional
        The radius of the sphere. Defaults to 0.5.
    sampler : str, optional
        The sampler (see ``box_to_particles``). Defaults to 'random'.

    Returns
    -------
    positions : np.ndarray, shape (n_particles, 3)
        The positions of the particles.
    """
    return _primitive_to_particles(trimesh.primitives.Sphere(radius=radius), p_size, sampler) + pos


def shell_to_particles(p_size=0.01, pos=(0.0, 0.0, 0.0), inner_radius=0.5, outer_radius=0.7, sampler="random"):
    """Sample particles inside a spherical shell.

    Parameters
    ----------
    p_size : float, optional
        The diameter of the particles. Defaults to 0.01.
    pos : array_like, shape (3,), optional
        The center of the shell. Defaults to the origin.
    inner_radius : float, optional
        The radius of the hollow of the shell. Defaults to 0.5.
    outer_radius : float, optional
        The outer radius of the shell. Defaults to 0.7.
    sampler : str, optional
        The sampler (see ``box_to_particles``). Defaults to 'random'.

    Returns
    -------
    positions : np.ndarray, shape (n_particles, 3)
        The positions of the particles.
    """
    positions = _primitive_to_particles(trimesh.primitives.Sphere(radius=outer_radius), p_size, sampler)
    return positions[np.linalg.norm(positions, axis=-1) >= inner_radius] + pos


def particles_to_mesh(positions, radius, backend):
    """Reconstruct the surface of a set of particles sharing one radius (see 'ParticleVisOptions')."""
    assert backend in ("levelset", "splashsurf", "surface_nets")
    if len(positions) == 0:
        return trimesh.Trimesh(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3)))

    if backend == "surface_nets":
        # A particle represents a cube two radii across. Draw a detached drop at its actual position, scaling the
        # tessellated sphere to that volume so its size stays constant as it crosses the sampling grid.
        sphere_verts, sphere_faces, drop_radius_scale = _unit_drop_sphere()
        drop_radius = drop_radius_scale * radius
        isolated = _isolated_particles(positions, diameter=2.0 * drop_radius)
        drops = positions[isolated]
        if len(drops) == len(positions):
            offsets = sphere_verts * drop_radius
            drop_vertices = (drops[:, None, :] + offsets).reshape((-1, 3))
            first = np.arange(len(drops), dtype=np.uint64) * len(offsets)
            drop_faces = (sphere_faces + first[:, None, None]).reshape((-1, 3))
            return trimesh.Trimesh(drop_vertices, drop_faces, process=False)

        liquid_positions = positions[~isolated] if len(drops) else positions
        vertices, quads, inside = _surface_nets(liquid_positions / radius)
        faces = contour.triangulate_quads(*quads, inside, vertices)
        vertices *= radius
        if len(drops):
            # The surface can extend between several particles beyond their individual spheres. Every point on or
            # inside it lies within (4 + sqrt(3)) * radius of a liquid particle, so only drops inside that reach can
            # touch or sit inside the liquid and need a boolean union to keep a single interface for refraction.
            offsets = sphere_verts * drop_radius
            touches = np.zeros(len(drops), dtype=np.bool_)
            if len(vertices):
                in_box = (
                    (drops >= vertices.min(axis=0) - drop_radius) & (drops <= vertices.max(axis=0) + drop_radius)
                ).all(axis=1)
                reach_sq = ((4.0 + sqrt(3.0)) * radius + drop_radius) ** 2
                for idx in np.flatnonzero(in_box):
                    if ((liquid_positions - drops[idx]) ** 2).sum(axis=-1).min() <= reach_sq:
                        touches[idx] = True
            touching, free = drops[touches], drops[~touches]
            if len(touching):
                touching_verts = (touching[:, None, :] + offsets).reshape((-1, 3))
                first = np.arange(len(touching), dtype=np.uint64) * len(offsets)
                touching_faces = (sphere_faces + first[:, None, None]).reshape((-1, 3))
                liquid = manifold3d.Manifold(manifold3d.Mesh64(vertices, faces))
                droplets = manifold3d.Manifold(manifold3d.Mesh64(touching_verts, touching_faces))
                union = liquid + droplets
                if union.status() != manifold3d.Error.NoError:
                    gs.raise_exception(f"Failed to join the drops to the liquid surface ({union.status()}).")
                mesh = union.to_mesh64()
                # Torch needs writable vertex storage for the render mesh. Mesh64 exposes a read-only view.
                vertices, faces = mesh.vert_properties.copy(), mesh.tri_verts
            if len(free):
                free_verts = (free[:, None, :] + offsets).reshape((-1, 3))
                first = np.arange(len(free), dtype=faces.dtype) * len(offsets) + len(vertices)
                free_faces = (sphere_faces.astype(faces.dtype) + first[:, None, None]).reshape((-1, 3))
                vertices = np.concatenate((vertices, free_verts))
                faces = np.concatenate((faces, free_faces))
        return trimesh.Trimesh(vertices, faces, process=False)

    if backend == "levelset":
        sphere_radius = 2.0 * radius
        radii = np.full(len(positions), sphere_radius, dtype=positions.dtype)
        # The surface is extracted from the distance at the corners of the cells it crosses, which lie within one cell
        # diagonal of it, so the distance only has to be exact within that band around the iso-surface.
        sdf, origin = _rasterize_spheres(positions, radii, sphere_radius, band=2.0 * sphere_radius)
        vertices, faces, _, _ = marching_cubes(
            sdf,
            level=0.0,
            spacing=(sphere_radius,) * 3,
            gradient_direction="descent",
            mask=np.abs(sdf) < 2.0 * sphere_radius,
        )
        return trimesh.Trimesh(origin + vertices, faces, process=False)

    # FIXME: genesis-world#2173 - The memory of the process grows from one reconstruction to the next. See also
    # genesis-world#1531 (comment 3220880318) on the copies the getters of the mesh make.
    mesh_with_data, _ = pysplashsurf.reconstruction_pipeline(
        positions,
        particle_radius=radius,
        smoothing_length=2.0,
        cube_size=0.8,
        iso_surface_threshold=0.6,
        mesh_smoothing_weights=True,
        mesh_smoothing_iters=25,
        mesh_cleanup=True,
        multi_threading=True,
    )
    mesh = trimesh.Trimesh(mesh_with_data.mesh.vertices, mesh_with_data.mesh.triangles, process=False)
    gs.logger.debug(f"[splashsurf]: reconstruct vertices: {mesh.vertices.shape}, {mesh.faces.shape}")
    return mesh


_AXES = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int32)
# Cube edge numbers in the four cells around each outgoing x, y or z edge, in positive winding order
_INCIDENT_EDGES = np.array([[0, 2, 6, 4], [3, 7, 5, 1], [8, 9, 10, 11]], dtype=np.int32)


@lru_cache(maxsize=1)
def _unit_drop_sphere():
    sphere = create_ellipsoid(radii=1.0, subdivisions=2, color=None)
    verts = np.ascontiguousarray(sphere.vertices, dtype=np.float64)
    faces = np.ascontiguousarray(sphere.faces, dtype=np.uint64)
    return verts, faces, float(2.0 / np.cbrt(sphere.volume))


@nb.jit(nopython=True, inline="always")
def _grid_get(is_dense, dense_map, sparse_map, x, y, z, min_x, min_y, min_z, sx, sy, sz):
    if is_dense:
        nx, ny, nz = x - min_x, y - min_y, z - min_z
        if 0 <= nx < sx and 0 <= ny < sy and 0 <= nz < sz:
            return dense_map[(nx * sy + ny) * sz + nz]
        return -1
    key = (x, y, z)
    return sparse_map[key] if key in sparse_map else -1


@nb.jit(nopython=True, inline="always")
def _grid_get_or_add(is_dense, dense_map, sparse_map, x, y, z, min_x, min_y, min_z, sy, sz, count):
    if is_dense:
        slot = ((x - min_x) * sy + (y - min_y)) * sz + (z - min_z)
        idx = dense_map[slot]
        if idx == -1:
            dense_map[slot] = count
            return count, count + 1
        return idx, count
    key = (x, y, z)
    if key in sparse_map:
        return sparse_map[key], count
    sparse_map[key] = count
    return count, count + 1


@nb.jit(nopython=True, cache=True, parallel=True)
def _isolated_particles(points, diameter):
    """Find particles whose volume-equivalent sphere does not overlap any other one."""
    n_pts = len(points)
    isolated = np.ones(n_pts, dtype=np.bool_)
    if n_pts <= 1:
        return isolated
    inv_d = 1.0 / diameter
    d_sq = diameter * diameter

    p_cell = np.empty((n_pts, 3), dtype=np.int64)
    min_x, min_y, min_z = floor(points[0, 0] * inv_d), floor(points[0, 1] * inv_d), floor(points[0, 2] * inv_d)
    max_x, max_y, max_z = min_x, min_y, min_z
    for i in range(n_pts):
        ix, iy, iz = floor(points[i, 0] * inv_d), floor(points[i, 1] * inv_d), floor(points[i, 2] * inv_d)
        p_cell[i, 0], p_cell[i, 1], p_cell[i, 2] = ix, iy, iz
        min_x, min_y, min_z = min(min_x, ix), min(min_y, iy), min(min_z, iz)
        max_x, max_y, max_z = max(max_x, ix), max(max_y, iy), max(max_z, iz)

    sx, sy, sz = max_x - min_x + 1, max_y - min_y + 1, max_z - min_z + 1
    is_dense = sx <= 256 and sy <= 256 and sz <= 256 and sx * sy * sz <= 262144
    dense_map = np.full(sx * sy * sz if is_dense else 1, -1, dtype=np.int32)
    sparse_map = {}
    cell_id = np.empty(n_pts, dtype=np.int32)
    cell_xyz = np.empty((n_pts, 3), dtype=np.int64)
    n_cells = 0
    for i in range(n_pts):
        ix, iy, iz = p_cell[i, 0], p_cell[i, 1], p_cell[i, 2]
        cid, n_next = _grid_get_or_add(
            is_dense, dense_map, sparse_map, ix, iy, iz, min_x, min_y, min_z, sy, sz, n_cells
        )
        if n_next > n_cells:
            cell_xyz[cid, 0], cell_xyz[cid, 1], cell_xyz[cid, 2] = ix, iy, iz
            n_cells = n_next
        cell_id[i] = cid

    cell_start = np.zeros(n_cells + 1, dtype=np.int32)
    for i in range(n_pts):
        cell_start[cell_id[i] + 1] += 1
    for c in range(n_cells):
        cell_start[c + 1] += cell_start[c]
    fill = cell_start[:-1].copy()
    order = np.empty(n_pts, dtype=np.int32)
    for i in range(n_pts):
        c = cell_id[i]
        order[fill[c]] = i
        fill[c] += 1

    # Gather 27-neighbor cell IDs in parallel when dense or serially when sparse (Numba dict is not thread-safe).
    nbr_cells = np.empty((n_cells, 27), dtype=np.int32)
    if is_dense:
        for c in nb.prange(n_cells):
            ix, iy, iz = cell_xyz[c, 0], cell_xyz[c, 1], cell_xyz[c, 2]
            idx27 = 0
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    for dz in range(-1, 2):
                        nbr_cells[c, idx27] = _grid_get(
                            True, dense_map, sparse_map, ix + dx, iy + dy, iz + dz, min_x, min_y, min_z, sx, sy, sz
                        )
                        idx27 += 1
    else:
        for c in range(n_cells):
            ix, iy, iz = cell_xyz[c, 0], cell_xyz[c, 1], cell_xyz[c, 2]
            idx27 = 0
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    for dz in range(-1, 2):
                        nbr_cells[c, idx27] = _grid_get(
                            False, dense_map, sparse_map, ix + dx, iy + dy, iz + dz, min_x, min_y, min_z, sx, sy, sz
                        )
                        idx27 += 1

    for c in nb.prange(n_cells):
        for k in range(cell_start[c], cell_start[c + 1]):
            i = order[k]
            px, py, pz = points[i, 0], points[i, 1], points[i, 2]
            is_iso = True
            for o in range(27):
                nc = nbr_cells[c, o]
                if nc == -1:
                    continue
                for m in range(cell_start[nc], cell_start[nc + 1]):
                    j = order[m]
                    if i != j:
                        dx, dy, dz = px - points[j, 0], py - points[j, 1], pz - points[j, 2]
                        if dx * dx + dy * dy + dz * dz <= d_sq:
                            is_iso = False
                            break
                if not is_iso:
                    break
            isolated[i] = is_iso
    return isolated


@nb.jit(nopython=True, cache=True)
def _bin_owned_blocks(points):
    """Bin particles into the 16**3 density blocks their poly6 support reaches and build the 27-neighbor table."""
    BLOCK_SHIFT = 4
    n_pts = len(points)
    min_x = ((floor(points[0, 0]) - 3) >> BLOCK_SHIFT) - 1
    min_y = ((floor(points[0, 1]) - 3) >> BLOCK_SHIFT) - 1
    min_z = ((floor(points[0, 2]) - 3) >> BLOCK_SHIFT) - 1
    max_x, max_y, max_z = (
        (floor(points[0, 0]) + 4) >> BLOCK_SHIFT,
        (floor(points[0, 1]) + 4) >> BLOCK_SHIFT,
        (floor(points[0, 2]) + 4) >> BLOCK_SHIFT,
    )
    for i in range(1, n_pts):
        fx, fy, fz = floor(points[i, 0]), floor(points[i, 1]), floor(points[i, 2])
        min_x = min(min_x, ((fx - 3) >> BLOCK_SHIFT) - 1)
        min_y = min(min_y, ((fy - 3) >> BLOCK_SHIFT) - 1)
        min_z = min(min_z, ((fz - 3) >> BLOCK_SHIFT) - 1)
        max_x = max(max_x, (fx + 4) >> BLOCK_SHIFT)
        max_y = max(max_y, (fy + 4) >> BLOCK_SHIFT)
        max_z = max(max_z, (fz + 4) >> BLOCK_SHIFT)

    sx, sy, sz = max_x - min_x + 1, max_y - min_y + 1, max_z - min_z + 1
    is_dense = sx <= 64 and sy <= 64 and sz <= 64 and sx * sy * sz <= 65536
    dense_map = np.full(sx * sy * sz if is_dense else 1, -1, dtype=np.int32)
    sparse_map = {}

    p_bcount = np.empty(n_pts, dtype=np.int8)
    p_bids = np.empty((n_pts, 8), dtype=np.int32)
    blk_coords_list = []
    n_density = 0
    total_pairs = 0
    for i in range(n_pts):
        fx, fy, fz = floor(points[i, 0]), floor(points[i, 1]), floor(points[i, 2])
        cnt = 0
        for bx in range((fx - 3) >> BLOCK_SHIFT, ((fx + 4) >> BLOCK_SHIFT) + 1):
            for by in range((fy - 3) >> BLOCK_SHIFT, ((fy + 4) >> BLOCK_SHIFT) + 1):
                for bz in range((fz - 3) >> BLOCK_SHIFT, ((fz + 4) >> BLOCK_SHIFT) + 1):
                    bid, n_next = _grid_get_or_add(
                        is_dense, dense_map, sparse_map, bx, by, bz, min_x, min_y, min_z, sy, sz, n_density
                    )
                    if n_next > n_density:
                        blk_coords_list.append((bx, by, bz))
                        n_density = n_next
                    p_bids[i, cnt] = bid
                    cnt += 1
        p_bcount[i] = cnt
        total_pairs += cnt

    blk_start = np.zeros(n_density + 1, dtype=np.int32)
    for i in range(n_pts):
        for k in range(p_bcount[i]):
            blk_start[p_bids[i, k] + 1] += 1
    for b in range(n_density):
        blk_start[b + 1] += blk_start[b]
    fill = blk_start[:-1].copy()
    blk_pts = np.empty(total_pairs, dtype=np.int32)
    for i in range(n_pts):
        for k in range(p_bcount[i]):
            bid = p_bids[i, k]
            blk_pts[fill[bid]] = i
            fill[bid] += 1

    # Register cell-only -1 boundary blocks whose +1 corners touch a density block.
    n_blks = n_density
    for b in range(n_density):
        bx0, by0, bz0 = blk_coords_list[b]
        for dx in range(2):
            for dy in range(2):
                for dz in range(2):
                    if dx != 0 or dy != 0 or dz != 0:
                        bx, by, bz = bx0 - dx, by0 - dy, bz0 - dz
                        _, n_next = _grid_get_or_add(
                            is_dense, dense_map, sparse_map, bx, by, bz, min_x, min_y, min_z, sy, sz, n_blks
                        )
                        if n_next > n_blks:
                            blk_coords_list.append((bx, by, bz))
                            n_blks = n_next

    blk_coords = np.empty((n_blks, 3), dtype=np.int64)
    nbr_blk = np.empty((n_blks, 27), dtype=np.int32)
    for b in range(n_blks):
        bx0, by0, bz0 = blk_coords_list[b]
        blk_coords[b, 0], blk_coords[b, 1], blk_coords[b, 2] = bx0, by0, bz0
        idx27 = 0
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                for dz in range(-1, 2):
                    nbr_blk[b, idx27] = _grid_get(
                        is_dense, dense_map, sparse_map, bx0 + dx, by0 + dy, bz0 + dz, min_x, min_y, min_z, sx, sy, sz
                    )
                    idx27 += 1
    return blk_coords, blk_start, blk_pts, nbr_blk, n_density


@nb.jit(nopython=True, cache=True)
def _copy_block_halo(src, dst, nbr_blk, b, n_density, halo):
    B = src.shape[1]
    spans = ((B - halo, B, 0), (0, B, halo), (0, halo, B + halo))
    idx27 = 0
    for dx in range(3):
        sx0, sx1, tx0 = spans[dx]
        for dy in range(3):
            sy0, sy1, ty0 = spans[dy]
            for dz in range(3):
                nb_id = nbr_blk[b, idx27]
                if 0 <= nb_id < n_density:
                    sz0, sz1, tz0 = spans[dz]
                    dst[tx0 : tx0 + sx1 - sx0, ty0 : ty0 + sy1 - sy0, tz0 : tz0 + sz1 - sz0] = src[
                        nb_id, sx0:sx1, sy0:sy1, sz0:sz1
                    ]
                idx27 += 1


@nb.jit(nopython=True, cache=True)
def _copy_pos_block_halo(src, dst, nbr_blk, b, n_density):
    B = src.shape[1]
    for dx in range(2):
        sx1, tx0 = (1, B) if dx else (B, 0)
        for dy in range(2):
            sy1, ty0 = (1, B) if dy else (B, 0)
            for dz in range(2):
                nb_id = nbr_blk[b, ((dx + 1) * 3 + (dy + 1)) * 3 + (dz + 1)]
                if 0 <= nb_id < n_density:
                    sz1, tz0 = (1, B) if dz else (B, 0)
                    dst[tx0 : tx0 + sx1, ty0 : ty0 + sy1, tz0 : tz0 + sz1] = src[nb_id, :sx1, :sy1, :sz1]


@nb.jit(nopython=True, inline="always")
def _neighbor_cell_id(blk_cell_id, nbr_blk, b, lx, ly, lz, dx, dy, dz):
    nx, ny, nz = lx + dx, ly + dy, lz + dz
    bx = 0 if nx < 0 else (2 if nx >= 16 else 1)
    by = 0 if ny < 0 else (2 if ny >= 16 else 1)
    bz = 0 if nz < 0 else (2 if nz >= 16 else 1)
    nb_id = nbr_blk[b, bx * 9 + by * 3 + bz]
    return -1 if nb_id == -1 else blk_cell_id[nb_id, nx & 15, ny & 15, nz & 15]


@nb.jit(nopython=True, cache=True)
def _sample_surface_field(density, nearest, field, blend):
    """Correct the half-density contour for curvature and for the lack of support on thin sheets and filaments."""
    # The poly6 kernel has support radius four in grid units. Account for the mean trilinear interpolation error (one
    # twelfth of the Laplacian) at the radius of a sphere with the volume of one particle.
    radius_sq = (3.0 / (32.0 * np.pi)) ** (2.0 / 3.0)
    radius_sq += (0.5 - (2.0 / 3.0) * radius_sq / (1.0 - radius_sq)) / 16.0
    threshold = 315.0 / (512.0 * np.pi) * (1.0 - radius_sq) ** 3
    # Integrating poly6 over a line or a plane of particles gives the two peaks between which we turn on smoothing. At
    # lower densities, averaging over neighboring samples would erase thin streams.
    line_peak = 9.0 / (8.0 * np.pi)
    sheet_peak = 315.0 / 512.0
    inv_one_minus_sheet = 1.0 / (1.0 - sheet_peak)
    inv_sheet_minus_line = 1.0 / (sheet_peak - line_peak)

    # Scalar loops skip zero-density voxels and avoid per-block heap temporaries inside parallel regions.
    nx, ny, nz = field.shape
    for ix in range(nx):
        x = ix + 2
        for iy in range(ny):
            y = iy + 2
            for iz in range(nz):
                z = iz + 2
                center = float(density[x, y, z])
                if center <= 0.0:
                    field[ix, iy, iz] = -0.5
                    blend[ix, iy, iz] = 0.0
                    continue
                # At a curved interface, correct for the first-order bias of the kernel integral. Its second moment
                # along either tangent is h**2 / 10. Sample the derivatives one particle spacing apart.
                value = center - 0.5
                lo_x, hi_x = float(density[x - 2, y, z]), float(density[x + 2, y, z])
                lo_y, hi_y = float(density[x, y - 2, z]), float(density[x, y + 2, z])
                lo_z, hi_z = float(density[x, y, z - 2]), float(density[x, y, z + 2])
                peak = max(center, max(max(lo_x, hi_x), max(max(lo_y, hi_y), max(lo_z, hi_z))))
                gx, gy, gz = 0.25 * (hi_x - lo_x), 0.25 * (hi_y - lo_y), 0.25 * (hi_z - lo_z)
                norm_sq = gx * gx + gy * gy + gz * gz
                if norm_sq > 0.0:
                    # Project the Hessian onto the tangent plane. The three off-diagonal entries each occur twice.
                    dxx = 0.25 * (lo_x + hi_x - 2.0 * center)
                    dyy = 0.25 * (lo_y + hi_y - 2.0 * center)
                    dzz = 0.25 * (lo_z + hi_z - 2.0 * center)
                    dxy = 0.0625 * (
                        (float(density[x + 2, y + 2, z]) - float(density[x + 2, y - 2, z]))
                        - (float(density[x - 2, y + 2, z]) - float(density[x - 2, y - 2, z]))
                    )
                    dyz = 0.0625 * (
                        (float(density[x, y + 2, z + 2]) - float(density[x, y + 2, z - 2]))
                        - (float(density[x, y - 2, z + 2]) - float(density[x, y - 2, z - 2]))
                    )
                    dzx = 0.0625 * (
                        (float(density[x + 2, y, z + 2]) - float(density[x - 2, y, z + 2]))
                        - (float(density[x + 2, y, z - 2]) - float(density[x - 2, y, z - 2]))
                    )
                    trace_scaled = (
                        dxx * (norm_sq - gx * gx)
                        + dyy * (norm_sq - gy * gy)
                        + dzz * (norm_sq - gz * gz)
                        - 2.0 * (dxy * gx * gy + dyz * gy * gz + dzx * gz * gx)
                    )
                    value -= 0.8 * trace_scaled / norm_sq
                # A single layer peaks at 315/512. Below that density, retain at least the contour of the nearest
                # particle. Fade out that bound as the neighborhood fills.
                sparse = min(1.0, max(0.0, (1.0 - peak) * inv_one_minus_sheet))
                if sparse > 0.0:
                    diff = 3.0 * (float(nearest[ix, iy, iz]) - threshold) - value
                    if diff > 0.0:
                        value += sparse * diff
                support = min(1.0, max(0.0, (peak - line_peak) * inv_sheet_minus_line))
                blend[ix, iy, iz] = support * support * (3.0 - 2.0 * support)
                field[ix, iy, iz] = value


@nb.jit(nopython=True, cache=True, parallel=True)
def _extract_surface_net_blocks(
    points,
    blk_coords,
    blk_start,
    blk_pts,
    blk_order,
    nbr_blk,
    n_density,
    corners,
    edge_endpoints,
    edge_component,
    n_components,
    split_config,
    config_start,
    saddle_bit,
    face_corners,
    axes,
    incident_edges,
):
    B = 16
    n_blks = len(blk_coords)
    fzero = points.dtype.type(0.0)
    fone = points.dtype.type(1.0)
    f16 = points.dtype.type(16.0)
    finv16 = points.dtype.type(1.0 / 16.0)
    fpoly6 = points.dtype.type(315.0 / (512.0 * np.pi))

    # 1. Deposit poly6 density and nearest weight onto each block's owned voxels in parallel.
    density = np.empty((n_density, B, B, B), dtype=points.dtype)
    nearest = np.empty((n_density, B, B, B), dtype=points.dtype)
    for idx in nb.prange(n_density):
        b = blk_order[idx]
        ox, oy, oz = float(blk_coords[b, 0] * B), float(blk_coords[b, 1] * B), float(blk_coords[b, 2] * B)
        dens_b, near_b = density[b], nearest[b]
        dens_b[:] = fzero
        near_b[:] = fzero
        for k in range(blk_start[b], blk_start[b + 1]):
            p = blk_pts[k]
            x = points.dtype.type(float(points[p, 0]) - ox)
            y = points.dtype.type(float(points[p, 1]) - oy)
            z = points.dtype.type(float(points[p, 2]) - oz)
            fx, fy, fz = floor(x), floor(y), floor(z)
            ix_lo, ix_hi = max(0, fx - 3), min(B, fx + 5)
            iy_lo, iy_hi = max(0, fy - 3), min(B, fy + 5)
            iz_lo_base, iz_hi_base = max(0, fz - 3), min(B, fz + 5)
            for ix in range(ix_lo, ix_hi):
                dx_ = points.dtype.type(ix) - x
                dx2 = dx_ * dx_
                if dx2 >= f16:
                    continue
                for iy in range(iy_lo, iy_hi):
                    dy_ = points.dtype.type(iy) - y
                    dxy2 = dx2 + dy_ * dy_
                    if dxy2 >= f16:
                        continue
                    dz_max = sqrt(float(f16 - dxy2))
                    iz_lo = max(iz_lo_base, int(ceil(float(z) - dz_max)))
                    iz_hi = min(iz_hi_base, int(floor(float(z) + dz_max)) + 1)
                    for iz in range(iz_lo, iz_hi):
                        dz_ = points.dtype.type(iz) - z
                        u = fone - (dxy2 + dz_ * dz_) * finv16
                        if u > fzero:
                            w = fpoly6 * u * u * u
                            dens_b[ix, iy, iz] += w
                            if w > near_b[ix, iy, iz]:
                                near_b[ix, iy, iz] = w

    # 2. Curvature correction and vectorized separable (1, 2, 1) binomial filter once per voxel.
    raw = np.empty((n_density, B, B, B), dtype=points.dtype)
    blend = np.empty((n_density, B, B, B), dtype=points.dtype)
    for b in nb.prange(n_density):
        dtile = np.zeros((B + 4, B + 4, B + 4), dtype=points.dtype)
        _copy_block_halo(density, dtile, nbr_blk, b, n_density, halo=2)
        _sample_surface_field(dtile, nearest[b], raw[b], blend[b])

    field = np.empty((n_density, B, B, B), dtype=points.dtype)
    for b in nb.prange(n_density):
        rtile = np.full((B + 2, B + 2, B + 2), -0.5, dtype=points.dtype)
        _copy_block_halo(raw, rtile, nbr_blk, b, n_density, halo=1)
        along_x = rtile[:-2, :, :] + 2.0 * rtile[1:-1, :, :] + rtile[2:, :, :]
        along_xy = along_x[:, :-2, :] + 2.0 * along_x[:, 1:-1, :] + along_x[:, 2:, :]
        average = (along_xy[:, :, :-2] + 2.0 * along_xy[:, :, 1:-1] + along_xy[:, :, 2:]) * (1.0 / 64.0)
        t_b = blend[b]
        field[b] = -(rtile[1:-1, 1:-1, 1:-1] * (1.0 - t_b) + t_b * average)

    # 3. Vectorized active-cell detection and saddle resolution.
    blk_n_cells = np.zeros(n_blks + 1, dtype=np.int32)
    blk_cell_id = np.empty((n_blks, B, B, B), dtype=np.int32)
    blk_signs = np.empty((n_blks, B, B, B), dtype=np.uint8)
    for b in nb.prange(n_blks):
        blk_cell_id[b] = -1
        ftile = np.full((B + 1, B + 1, B + 1), 0.5, dtype=points.dtype)
        _copy_pos_block_halo(field, ftile, nbr_blk, b, n_density)
        neg = ftile < fzero
        signs = (
            neg[:-1, :-1, :-1].astype(np.uint8)
            | (neg[1:, :-1, :-1].astype(np.uint8) << np.uint8(1))
            | (neg[1:, 1:, :-1].astype(np.uint8) << np.uint8(2))
            | (neg[:-1, 1:, :-1].astype(np.uint8) << np.uint8(3))
            | (neg[:-1, :-1, 1:].astype(np.uint8) << np.uint8(4))
            | (neg[1:, :-1, 1:].astype(np.uint8) << np.uint8(5))
            | (neg[1:, 1:, 1:].astype(np.uint8) << np.uint8(6))
            | (neg[:-1, 1:, 1:].astype(np.uint8) << np.uint8(7))
        )
        is_active = (signs != 0) & (signs != 255)
        blk_signs[b] = np.where(is_active, signs, np.uint8(0))
        blk_n_cells[b + 1] = np.sum(is_active)

    for b in range(n_blks):
        blk_n_cells[b + 1] += blk_n_cells[b]
    n_cells = int(blk_n_cells[n_blks])
    if n_cells == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((4, 0), dtype=np.int32),
            np.empty(0, dtype=np.bool_),
        )

    cell_blk = np.empty(n_cells, dtype=np.int32)
    cell_lxyz = np.empty((n_cells, 3), dtype=np.int8)
    cell_xyz = np.empty((n_cells, 3), dtype=np.int64)
    cell_config = np.empty(n_cells, dtype=np.int32)
    cell_samples = np.empty((n_cells, 8), dtype=points.dtype)
    cell_blend = np.empty(n_cells, dtype=points.dtype)
    cell_n_quads = np.zeros(n_cells + 1, dtype=np.int32)

    for b in nb.prange(n_blks):
        c_idx = blk_n_cells[b]
        if c_idx == blk_n_cells[b + 1]:
            continue
        ox, oy, oz = blk_coords[b, 0] * B, blk_coords[b, 1] * B, blk_coords[b, 2] * B
        ftile = np.full((B + 1, B + 1, B + 1), 0.5, dtype=points.dtype)
        btile = np.zeros((B + 1, B + 1, B + 1), dtype=points.dtype)
        _copy_pos_block_halo(field, ftile, nbr_blk, b, n_density)
        _copy_pos_block_halo(blend, btile, nbr_blk, b, n_density)
        sb, cid_b = blk_signs[b], blk_cell_id[b]
        for ix in range(B):
            for iy in range(B):
                for iz in range(B):
                    s = int(sb[ix, iy, iz])
                    if s == 0:
                        continue
                    cid_b[ix, iy, iz] = c_idx
                    cell_blk[c_idx] = b
                    cell_lxyz[c_idx, 0], cell_lxyz[c_idx, 1], cell_lxyz[c_idx, 2] = ix, iy, iz
                    cell_xyz[c_idx, 0], cell_xyz[c_idx, 1], cell_xyz[c_idx, 2] = ox + ix, oy + iy, oz + iz
                    wmax = fzero
                    for corner in range(8):
                        dx, dy, dz = corners[corner, 0], corners[corner, 1], corners[corner, 2]
                        cell_samples[c_idx, corner] = ftile[ix + dx, iy + dy, iz + dz]
                        wv = btile[ix + dx, iy + dy, iz + dz]
                        if wv > wmax:
                            wmax = wv
                    cell_blend[c_idx] = wmax
                    cfg = contour.resolve_cell_config(s, cell_samples[c_idx], config_start, saddle_bit, face_corners)
                    cell_config[c_idx] = cfg
                    cell_n_quads[c_idx + 1] = (
                        int(edge_component[cfg, 0] >= 0)
                        + int(edge_component[cfg, 3] >= 0)
                        + int(edge_component[cfg, 8] >= 0)
                    )
                    c_idx += 1

    # 4. Split pinched faces where both cells join all four crossings of their shared face.
    for i in range(n_cells):
        b = cell_blk[i]
        lx, ly, lz = int(cell_lxyz[i, 0]), int(cell_lxyz[i, 1]), int(cell_lxyz[i, 2])
        for axis in range(3):
            split = split_config[cell_config[i], 2 * axis]
            if split >= 0:
                ux, uy, uz = axes[axis, 0], axes[axis, 1], axes[axis, 2]
                j = _neighbor_cell_id(blk_cell_id, nbr_blk, b, lx, ly, lz, -ux, -uy, -uz)
                other_split = split_config[cell_config[j], 2 * axis + 1]
                if other_split >= 0:
                    cell_config[i], cell_config[j] = split, other_split

    start = np.zeros(n_cells + 1, dtype=np.int32)
    for i in range(n_cells):
        start[i + 1] = start[i] + n_components[cell_config[i]]
        cell_n_quads[i + 1] += cell_n_quads[i]
    n_verts, n_crossings = int(start[n_cells]), int(cell_n_quads[n_cells])

    # 5. Place vertices, emit quads, and count 26-connected neighbors in one parallel pass.
    vertices = np.empty((n_verts, 3), dtype=np.float64)
    coverage = np.empty(n_verts, dtype=np.float64)
    strength = np.empty(n_verts, dtype=points.dtype)
    quads = np.empty((4, n_crossings), dtype=np.int32)
    inside = np.empty(n_crossings, dtype=np.bool_)
    csr_start = np.zeros(n_verts + 1, dtype=np.int32)

    for i in nb.prange(n_cells):
        cfg, v0 = cell_config[i], start[i]
        cx_i, cy_i, cz_i = float(cell_xyz[i, 0]), float(cell_xyz[i, 1]), float(cell_xyz[i, 2])
        st_i = cell_blend[i]
        for group in range(n_components[cfg]):
            px, py, pz, cnt = 0.0, 0.0, 0.0, 0
            for edge in range(12):
                if edge_component[cfg, edge] != group:
                    continue
                ea, eb = edge_endpoints[edge, 0], edge_endpoints[edge, 1]
                lo, hi = float(cell_samples[i, ea]), float(cell_samples[i, eb])
                t_e = lo / (lo - hi)
                om_t = 1.0 - t_e
                px += om_t * corners[ea, 0] + t_e * corners[eb, 0]
                py += om_t * corners[ea, 1] + t_e * corners[eb, 1]
                pz += om_t * corners[ea, 2] + t_e * corners[eb, 2]
                cnt += 1
            inv_c = 1.0 / cnt
            px, py, pz = px * inv_c, py * inv_c, pz * inv_c
            dx_, dy_, dz_ = px - 0.5, py - 0.5, pz - 0.5
            v = v0 + group
            coverage[v] = 1.0 - (4.0 / 3.0) * (dx_ * dx_ + dy_ * dy_ + dz_ * dz_)
            vertices[v, 0], vertices[v, 1], vertices[v, 2] = cx_i + px, cy_i + py, cz_i + pz
            strength[v] = st_i

        b = cell_blk[i]
        lx, ly, lz = int(cell_lxyz[i, 0]), int(cell_lxyz[i, 1]), int(cell_lxyz[i, 2])
        q_idx = cell_n_quads[i]
        if q_idx < cell_n_quads[i + 1]:
            is_in = cell_samples[i, 0] < fzero
            for axis in range(3):
                ec0 = edge_component[cfg, incident_edges[axis, 0]]
                if ec0 < 0:
                    continue
                ua, va = (axis + 1) % 3, (axis + 2) % 3
                ux, uy, uz = axes[ua, 0], axes[ua, 1], axes[ua, 2]
                vx, vy, vz = axes[va, 0], axes[va, 1], axes[va, 2]
                k1 = _neighbor_cell_id(blk_cell_id, nbr_blk, b, lx, ly, lz, -ux, -uy, -uz)
                k2 = _neighbor_cell_id(blk_cell_id, nbr_blk, b, lx, ly, lz, -ux - vx, -uy - vy, -uz - vz)
                k3 = _neighbor_cell_id(blk_cell_id, nbr_blk, b, lx, ly, lz, -vx, -vy, -vz)
                quads[0, q_idx] = v0 + ec0
                quads[1, q_idx] = start[k1] + edge_component[cell_config[k1], incident_edges[axis, 1]]
                quads[2, q_idx] = start[k2] + edge_component[cell_config[k2], incident_edges[axis, 2]]
                quads[3, q_idx] = start[k3] + edge_component[cell_config[k3], incident_edges[axis, 3]]
                inside[q_idx] = is_in
                q_idx += 1

        cnt = 0
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                for dz in range(-1, 2):
                    if dx != 0 or dy != 0 or dz != 0:
                        oc = _neighbor_cell_id(blk_cell_id, nbr_blk, b, lx, ly, lz, dx, dy, dz)
                        if oc != -1:
                            cnt += start[oc + 1] - start[oc]
        for v in range(v0, start[i + 1]):
            csr_start[v + 1] = cnt

    # 6. Fill CSR neighbor weights and run 10 alternating Taubin smoothing passes in parallel.
    for v in range(n_verts):
        csr_start[v + 1] += csr_start[v]
    n_edges = int(csr_start[n_verts])
    csr_nbr = np.empty(n_edges, dtype=np.int32)
    csr_w = np.empty(n_edges, dtype=np.float64)

    for c in nb.prange(n_cells):
        b = cell_blk[c]
        lx, ly, lz = int(cell_lxyz[c, 0]), int(cell_lxyz[c, 1]), int(cell_lxyz[c, 2])
        v_lo, v_hi = start[c], start[c + 1]
        e_base = csr_start[v_lo]
        e = e_base
        w_sum = 1.0
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                for dz in range(-1, 2):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    oc = _neighbor_cell_id(blk_cell_id, nbr_blk, b, lx, ly, lz, dx, dy, dz)
                    if oc != -1:
                        dw = 1.0 / (1.0 + dx * dx + dy * dy + dz * dz)
                        for j in range(start[oc], start[oc + 1]):
                            wj = coverage[j] * dw
                            csr_nbr[e], csr_w[e] = j, wj
                            w_sum += wj
                            e += 1
        csr_w[e_base:e] *= 1.0 / w_sum
        deg = e - e_base
        for v in range(v_lo + 1, v_hi):
            ev = csr_start[v]
            csr_nbr[ev : ev + deg] = csr_nbr[e_base:e]
            csr_w[ev : ev + deg] = csr_w[e_base:e]

    buf = np.empty_like(vertices)
    src, dst = vertices, buf
    for i_pass in range(10):
        rate = 0.63 if (i_pass & 1) == 0 else -0.65
        for i in nb.prange(n_verts):
            vx, vy, vz = src[i, 0], src[i, 1], src[i, 2]
            sx, sy, sz = 0.0, 0.0, 0.0
            for e in range(csr_start[i], csr_start[i + 1]):
                j, w = csr_nbr[e], csr_w[e]
                sx += w * (src[j, 0] - vx)
                sy += w * (src[j, 1] - vy)
                sz += w * (src[j, 2] - vz)
            s = rate * float(strength[i])
            dst[i, 0], dst[i, 1], dst[i, 2] = vx + s * sx, vy + s * sy, vz + s * sz
        src, dst = dst, src
    return src, quads, inside


def _surface_nets(points):
    """Fit the surface net to particle positions in units of the particle radius.

    The lattice spacing is one particle radius. Each 16**3 sparse block owns its grid nodes, so every voxel's density,
    curvature correction and filtered field is evaluated once and cells across block seams read identical corner values.
    Empty space between pools costs no memory.
    """
    if len(points) == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((4, 0), dtype=np.int32),
            np.empty(0, dtype=np.bool_),
        )
    blk_coords, blk_start, blk_pts, nbr_blk, n_density = _bin_owned_blocks(points)
    n_threads = nb.get_num_threads()
    heavy = np.argsort(-(blk_start[1:] - blk_start[:-1])).astype(np.int32)
    blk_order = np.concatenate([heavy[t::n_threads] for t in range(n_threads)])
    return _extract_surface_net_blocks(
        points,
        blk_coords,
        blk_start,
        blk_pts,
        blk_order,
        nbr_blk,
        n_density,
        contour.CORNERS,
        contour.EDGE_ENDPOINTS,
        contour.EDGE_COMPONENT,
        contour.N_COMPONENTS,
        contour.SPLIT_CONFIG,
        contour._CONFIG_START,
        contour._SADDLE_BIT,
        contour._FACE_CORNERS,
        _AXES,
        _INCIDENT_EDGES,
    )


@nb.jit(nopython=True, cache=True, parallel=True)
def _rasterize_spheres(positions, radii, voxel_size, band):
    """Sample the signed distance to the union of a set of spheres on a regular grid, clamped to a band.

    The grid covers the spheres padded by the band and one more voxel, so that the surface closes inside it. Return the
    distance and the position of the grid node of index (0, 0, 0), the node of index (i, j, k) lying 'voxel_size *
    (i, j, k)' away from it. The distance is exact wherever it lies within 'band' of the surface, and saturates at
    -band inside and +band outside.
    """
    padding = band + voxel_size
    origin = np.empty(3, dtype=positions.dtype)
    shape = np.empty(3, dtype=np.int64)
    for i_d in range(3):
        lower, upper = np.inf, -np.inf
        for i_p in range(len(positions)):
            lower = min(lower, positions[i_p, i_d] - radii[i_p])
            upper = max(upper, positions[i_p, i_d] + radii[i_p])
        origin[i_d] = lower - padding
        shape[i_d] = int(np.ceil((upper + padding - origin[i_d]) / voxel_size)) + 1
    sdf = np.full((shape[0], shape[1], shape[2]), band, dtype=positions.dtype)

    # Each slab of the grid along the first axis is filled by a single thread, from the spheres that reach it. Binning
    # the spheres by slab makes those of neighboring slabs contiguous.
    spheres_slab = np.empty(len(positions), dtype=np.int64)
    for i_p in range(len(positions)):
        spheres_slab[i_p] = int((positions[i_p, 0] - origin[0]) / voxel_size)
    slabs_start = np.zeros(shape[0] + 1, dtype=np.int64)
    for i_p in range(len(positions)):
        slabs_start[spheres_slab[i_p] + 1] += 1
    slabs_start = np.cumsum(slabs_start)
    slabs_fill = slabs_start[:-1].copy()
    spheres_order = np.empty(len(positions), dtype=np.int64)
    for i_p in range(len(positions)):
        spheres_order[slabs_fill[spheres_slab[i_p]]] = i_p
        slabs_fill[spheres_slab[i_p]] += 1

    reach_slabs = int(np.ceil((radii.max() + band) / voxel_size)) + 1
    for i_x in nb.prange(shape[0]):
        x = origin[0] + i_x * voxel_size
        for i_s in range(slabs_start[max(i_x - reach_slabs, 0)], slabs_start[min(i_x + reach_slabs + 1, shape[0])]):
            i_p = spheres_order[i_s]
            # Only the voxels within reach of the sphere are visited, row by row of the disk it cuts in the slab
            reach = radii[i_p] + band
            dx = x - positions[i_p, 0]
            reach_yz_sqr = reach**2 - dx**2
            if reach_yz_sqr < 0.0:
                continue
            reach_yz = np.sqrt(reach_yz_sqr)
            i_y_min = max(int(np.ceil((positions[i_p, 1] - reach_yz - origin[1]) / voxel_size)), 0)
            i_y_max = min(int(np.floor((positions[i_p, 1] + reach_yz - origin[1]) / voxel_size)), shape[1] - 1)
            for i_y in range(i_y_min, i_y_max + 1):
                dy = origin[1] + i_y * voxel_size - positions[i_p, 1]
                reach_z = np.sqrt(max(reach_yz_sqr - dy**2, 0.0))
                i_z_min = max(int(np.ceil((positions[i_p, 2] - reach_z - origin[2]) / voxel_size)), 0)
                i_z_max = min(int(np.floor((positions[i_p, 2] + reach_z - origin[2]) / voxel_size)), shape[2] - 1)
                for i_z in range(i_z_min, i_z_max + 1):
                    dz = origin[2] + i_z * voxel_size - positions[i_p, 2]
                    dist = np.sqrt(dx**2 + dy**2 + dz**2) - radii[i_p]
                    if dist < sdf[i_x, i_y, i_z]:
                        sdf[i_x, i_y, i_z] = max(dist, -band)
    return sdf, origin


@nb.jit(nopython=True, cache=True)
def _build_cell_grid(points, cell_size):
    """Bin a set of points in cubic cells of a given size over their bounding box, sorted by linear cell index.

    Return the origin and the shape of the grid, the offset of the first point of every column of cells along the last
    axis in sorted order followed by the number of points, the sorted linear cell index of every point, the indices of
    the points in that order, and their positions in that order. Only the columns are indexed densely, so that the
    memory follows the extent of the points in 2 dimensions rather than 3.
    """
    origin = np.zeros(3, dtype=points.dtype)
    shape = np.ones(3, dtype=np.int64)
    if len(points) > 0:
        for i_d in range(3):
            origin[i_d] = points[:, i_d].min()
            shape[i_d] = int((points[:, i_d].max() - origin[i_d]) / cell_size) + 1
    cells_key = np.empty(len(points), dtype=np.int64)
    for i_p in range(len(points)):
        i_x = int((points[i_p, 0] - origin[0]) / cell_size)
        i_y = int((points[i_p, 1] - origin[1]) / cell_size)
        i_z = int((points[i_p, 2] - origin[2]) / cell_size)
        cells_key[i_p] = (i_x * shape[1] + i_y) * shape[2] + i_z
    points_order = np.argsort(cells_key, kind="mergesort")
    cells_key_sorted = cells_key[points_order]
    columns_start = np.searchsorted(cells_key_sorted, np.arange(shape[0] * shape[1] + 1) * shape[2])
    return origin, shape, columns_start, cells_key_sorted, points_order, points[points_order]


@nb.jit(nopython=True, cache=True)
def _find_cell_grid_ranges(origin, shape, columns_start, cells_key_sorted, cell_size, query, ranges):
    """Find the points binned in the 27 cells around the cell of a query point, as ranges of their sorted index.

    A cell grid as wide as a support radius holds all the points closer than that radius to the query point. The 3
    cells of a column are contiguous in sorted order, so that one range holds them, found by binary search within the
    points of the column. The ranges are written in 'ranges', of shape (9, 2), and their number is returned.
    """
    i_x = int(np.floor((query[0] - origin[0]) / cell_size))
    i_y = int(np.floor((query[1] - origin[1]) / cell_size))
    i_z = int(np.floor((query[2] - origin[2]) / cell_size))
    i_z_min, i_z_max = max(i_z - 1, 0), min(i_z + 1, shape[2] - 1)
    n_ranges = 0
    if i_z_min <= i_z_max:
        for i_cx in range(max(i_x - 1, 0), min(i_x + 2, shape[0])):
            for i_cy in range(max(i_y - 1, 0), min(i_y + 2, shape[1])):
                i_c = i_cx * shape[1] + i_cy
                i_start, i_end = columns_start[i_c], columns_start[i_c + 1]
                column_keys = cells_key_sorted[i_start:i_end]
                ranges[n_ranges, 0] = i_start + np.searchsorted(column_keys, i_c * shape[2] + i_z_min, side="left")
                ranges[n_ranges, 1] = i_start + np.searchsorted(column_keys, i_c * shape[2] + i_z_max, side="right")
                n_ranges += 1
    return n_ranges


@nb.vectorize(cache=True)
def _cubic_spline_kernel(dist, support_radius):
    """Evaluate the cubic spline kernel of smoothed-particle hydrodynamics (SPH), vanishing at the support radius."""
    q = dist / support_radius
    scale = 8.0 / (np.pi * support_radius**3)
    if q <= 0.5:
        return scale * (6.0 * (q - 1.0) * q**2 + 1.0)
    if q <= 1.0:
        return 2.0 * scale * (1.0 - q) ** 3
    return 0.0


@nb.vectorize(cache=True)
def _cubic_spline_kernel_derivative(dist, support_radius):
    """Evaluate the derivative with respect to the distance of the cubic spline kernel (see '_cubic_spline_kernel')."""
    q = dist / support_radius
    scale = 48.0 / (np.pi * support_radius**4)
    if q <= 0.5:
        return scale * q * (3.0 * q - 2.0)
    if q <= 1.0:
        return -scale * (1.0 - q) ** 2
    return 0.0


@nb.jit(nopython=True, cache=True, parallel=True)
def _find_neighbors(points, queries, support_radius):
    """Find the points closer than a support radius to each query point, the query point itself included.

    Return the start offset of the neighbors of each query point, then the concatenated indices of these neighbors in
    'points': the neighbors of query point i are 'neighbors_idx[neighbors_start[i]:neighbors_start[i + 1]]'.
    """
    origin, shape, columns_start, cells_key_sorted, points_order, points_sorted = _build_cell_grid(
        points, support_radius
    )

    # The neighbors are counted first, then written once the output is allocated at its exact size
    neighbors_count = np.empty(len(queries), dtype=np.int64)
    neighbors_start = np.zeros(len(queries) + 1, dtype=np.int64)
    neighbors_idx = np.empty(0, dtype=np.int64)
    for i_pass in range(2):
        for i_q in nb.prange(len(queries)):
            ranges = np.empty((9, 2), dtype=np.int64)
            n_ranges = _find_cell_grid_ranges(
                origin, shape, columns_start, cells_key_sorted, support_radius, queries[i_q], ranges
            )
            n_neighbors = 0
            for i_r in range(n_ranges):
                for i_s in range(ranges[i_r, 0], ranges[i_r, 1]):
                    d_x = queries[i_q, 0] - points_sorted[i_s, 0]
                    d_y = queries[i_q, 1] - points_sorted[i_s, 1]
                    d_z = queries[i_q, 2] - points_sorted[i_s, 2]
                    if d_x**2 + d_y**2 + d_z**2 < support_radius**2:
                        if i_pass == 1:
                            neighbors_idx[neighbors_start[i_q] + n_neighbors] = points_order[i_s]
                        n_neighbors += 1
            neighbors_count[i_q] = n_neighbors
        if i_pass == 0:
            neighbors_start[1:] = np.cumsum(neighbors_count)
            neighbors_idx = np.empty(neighbors_start[-1], dtype=np.int64)
    return neighbors_start, neighbors_idx


@nb.jit(nopython=True, cache=True, parallel=True)
def _advect_foams(
    positions,
    velocities,
    foams_pos,
    foams_vel,
    foams_lifetime,
    gravity,
    lower_bound,
    upper_bound,
    time_step,
    support_radius,
    spray_decay,
    foam_decay,
    bubble_decay,
):
    """Classify each foam particle by the fluid particles around it, then advect it over one time step in place.

    Sec. 3.2 of the paper cited by 'FoamGenerator'. A foam particle with fewer than 6 fluid neighbors is spray,
    falling under gravity and air damping. One with more than 20 is an air bubble, rising by buoyancy and dragged by the
    fluid. Any other one is foam, moving with the fluid, whose velocity is the average of that of its neighbors weighted
    by the SPH kernel. Near a wall, the neighbors missing beyond it are added back in proportion to the volume of the
    support sphere it cuts off.

    Return the positions, velocities and lifetimes of the foam particles still alive: inside the domain of the fluid,
    before the end of their lifetime, and with at least 2 fluid neighbors.
    """
    origin, shape, columns_start, cells_key_sorted, points_order, points_sorted = _build_cell_grid(
        positions, support_radius
    )
    is_alive = np.empty(len(foams_pos), dtype=np.bool_)
    for i_f in nb.prange(len(foams_pos)):
        ranges = np.empty((9, 2), dtype=np.int64)
        n_ranges = _find_cell_grid_ranges(
            origin, shape, columns_start, cells_key_sorted, support_radius, foams_pos[i_f], ranges
        )
        n_neighbors, weights_sum = 0, 0.0
        fluid_vel_x, fluid_vel_y, fluid_vel_z = 0.0, 0.0, 0.0
        for i_r in range(n_ranges):
            for i_s in range(ranges[i_r, 0], ranges[i_r, 1]):
                d_x = foams_pos[i_f, 0] - points_sorted[i_s, 0]
                d_y = foams_pos[i_f, 1] - points_sorted[i_s, 1]
                d_z = foams_pos[i_f, 2] - points_sorted[i_s, 2]
                dist_sqr = d_x**2 + d_y**2 + d_z**2
                if dist_sqr < support_radius**2:
                    weight = _cubic_spline_kernel(np.sqrt(dist_sqr), support_radius)
                    i_p = points_order[i_s]
                    fluid_vel_x += weight * velocities[i_p, 0]
                    fluid_vel_y += weight * velocities[i_p, 1]
                    fluid_vel_z += weight * velocities[i_p, 2]
                    weights_sum += weight
                    n_neighbors += 1
        if weights_sum > 0.0:
            fluid_vel_x, fluid_vel_y, fluid_vel_z = (
                fluid_vel_x / weights_sum,
                fluid_vel_y / weights_sum,
                fluid_vel_z / weights_sum,
            )

        is_inside = True
        is_corrected = 6 <= n_neighbors <= 20
        for k in range(3):
            is_inside = is_inside and lower_bound[k] <= foams_pos[i_f, k] <= upper_bound[k]
            for bound_dist in (foams_pos[i_f, k] - lower_bound[k], upper_bound[k] - foams_pos[i_f, k]):
                cap = 1.0 - abs(bound_dist) / support_radius
                if is_corrected and cap > 0.0:
                    n_neighbors += int(np.ceil(n_neighbors * cap**2 * (np.pi / 3.0) * (3.0 - cap)))

        # 3.2: spray moves ballistically. The damping by a factor 0.9 per time step stands for air drag.
        if n_neighbors < 6:
            for k in range(3):
                foams_vel[i_f, k] = 0.9 * (foams_vel[i_f, k] + time_step * gravity[k])
            foams_lifetime[i_f] -= time_step * spray_decay
        # 3.2: bubble update with the buoyancy k_b = 2 and the drag k_d = 0.8, user-defined constants there
        elif n_neighbors > 20:
            foams_vel[i_f, 0] += -2.0 * time_step * gravity[0] + 0.8 * (fluid_vel_x - foams_vel[i_f, 0])
            foams_vel[i_f, 1] += -2.0 * time_step * gravity[1] + 0.8 * (fluid_vel_y - foams_vel[i_f, 1])
            foams_vel[i_f, 2] += -2.0 * time_step * gravity[2] + 0.8 * (fluid_vel_z - foams_vel[i_f, 2])
            foams_lifetime[i_f] -= time_step * bubble_decay
        else:
            foams_vel[i_f, 0], foams_vel[i_f, 1], foams_vel[i_f, 2] = fluid_vel_x, fluid_vel_y, fluid_vel_z
            foams_lifetime[i_f] -= time_step * foam_decay
        for k in range(3):
            foams_pos[i_f, k] += time_step * foams_vel[i_f, k]
        is_alive[i_f] = is_inside and foams_lifetime[i_f] > 0.0 and n_neighbors >= 2

    alive_offsets = np.cumsum(is_alive)
    n_alive = alive_offsets[-1] if len(foams_pos) else 0
    alive_pos = np.empty((n_alive, 3), dtype=foams_pos.dtype)
    alive_vel = np.empty((n_alive, 3), dtype=foams_vel.dtype)
    alive_lifetime = np.empty(n_alive, dtype=foams_lifetime.dtype)
    for i_f in nb.prange(len(foams_pos)):
        if is_alive[i_f]:
            i_a = alive_offsets[i_f] - 1
            for k in range(3):
                alive_pos[i_a, k] = foams_pos[i_f, k]
                alive_vel[i_a, k] = foams_vel[i_f, k]
            alive_lifetime[i_a] = foams_lifetime[i_f]
    return alive_pos, alive_vel, alive_lifetime


@nb.jit(nopython=True, cache=True, parallel=True)
def _compute_emission_potentials(positions, velocities, support_radius, particle_mass, eps):
    """Compute the potentials of each fluid particle to trap air and to form a wave crest (see 'FoamGenerator').

    Return the number of neighbors of each particle, its surface normal, zero away from the free surface, its
    trapped-air potential (Eq. 2) and its wave-crest curvature (Eq. 4 to 6). Distances and normals smaller than 'eps'
    have no direction and contribute nothing.
    """
    neighbors_start, neighbors_idx = _find_neighbors(positions, positions, support_radius)
    n_points = len(positions)
    # The contribution of a particle to its own density is counted twice, once by itself and once among its
    # neighbors. The thresholds of the emission potentials of 'FoamGenerator' are tuned for this density.
    densities = np.empty(n_points, dtype=positions.dtype)
    for i in nb.prange(n_points):
        density = _cubic_spline_kernel(0.0, support_radius)
        for i_n in range(neighbors_start[i], neighbors_start[i + 1]):
            j = neighbors_idx[i_n]
            d_x, d_y, d_z = (
                positions[i, 0] - positions[j, 0],
                positions[i, 1] - positions[j, 1],
                positions[i, 2] - positions[j, 2],
            )
            density += _cubic_spline_kernel(np.sqrt(d_x**2 + d_y**2 + d_z**2), support_radius)
        densities[i] = particle_mass * density

    # Normals only matter near the free surface, which a particle with many neighbors is far from
    normals = np.zeros((n_points, 3), dtype=positions.dtype)
    for i in nb.prange(n_points):
        if neighbors_start[i + 1] - neighbors_start[i] > 20:
            continue
        n_x, n_y, n_z = 0.0, 0.0, 0.0
        for i_n in range(neighbors_start[i], neighbors_start[i + 1]):
            j = neighbors_idx[i_n]
            d_x, d_y, d_z = (
                positions[i, 0] - positions[j, 0],
                positions[i, 1] - positions[j, 1],
                positions[i, 2] - positions[j, 2],
            )
            dist = np.sqrt(d_x**2 + d_y**2 + d_z**2)
            if dist > eps:
                scale = particle_mass / densities[j] * _cubic_spline_kernel_derivative(dist, support_radius) / dist
                n_x -= scale * d_x
                n_y -= scale * d_y
                n_z -= scale * d_z
        norm = np.sqrt(n_x**2 + n_y**2 + n_z**2)
        if norm > eps:
            normals[i, 0], normals[i, 1], normals[i, 2] = n_x / norm, n_y / norm, n_z / norm

    trapped_air = np.zeros(n_points, dtype=positions.dtype)
    curvature = np.zeros(n_points, dtype=positions.dtype)
    for i in nb.prange(n_points):
        for i_n in range(neighbors_start[i], neighbors_start[i + 1]):
            j = neighbors_idx[i_n]
            d_x, d_y, d_z = (
                positions[i, 0] - positions[j, 0],
                positions[i, 1] - positions[j, 1],
                positions[i, 2] - positions[j, 2],
            )
            dist = np.sqrt(d_x**2 + d_y**2 + d_z**2)
            if dist <= eps:
                continue
            d_x, d_y, d_z = d_x / dist, d_y / dist, d_z / dist
            weight = particle_mass / densities[j] * _cubic_spline_kernel(dist, support_radius)
            v_x, v_y, v_z = (
                velocities[i, 0] - velocities[j, 0],
                velocities[i, 1] - velocities[j, 1],
                velocities[i, 2] - velocities[j, 2],
            )
            v_norm = np.sqrt(v_x**2 + v_y**2 + v_z**2)
            if v_norm > 1e-6:
                trapped_air[i] += weight * v_norm * (1.0 - (v_x * d_x + v_y * d_y + v_z * d_z) / v_norm)
            else:
                trapped_air[i] += weight * v_norm
            if d_x * normals[i, 0] + d_y * normals[i, 1] + d_z * normals[i, 2] > 0.0:
                n_dot = normals[i, 0] * normals[j, 0] + normals[i, 1] * normals[j, 1] + normals[i, 2] * normals[j, 2]
                curvature[i] += weight * (1.0 - n_dot)
    return np.diff(neighbors_start), normals, trapped_air, curvature


class FoamGenerator:
    """Generate the spray, foam and air bubble particles of a fluid.

    The model follows Ihmsen et al., "Unified spray, foam and air bubbles for particle-based fluids", The Visual
    Computer, 2012 (doi:10.1007/s00371-012-0697-9): Sec. 3.1 for the emission and Sec. 3.2 for the advection. Fluid
    particles trapping air, at a wave crest, or moving fast emit foam particles at each step. A foam particle surrounded
    by few fluid particles is spray, falling under gravity and air damping. One surrounded by many is an air bubble,
    rising by buoyancy and dragged by the fluid. Any other one is foam, carried along by the fluid. Every foam particle
    disappears at the end of its lifetime or once it leaves the domain of the fluid.

    Parameters
    ----------
    particle_radius : float
        The radius of the fluid particles.
    time_step : float
        The time elapsed between two consecutive calls to 'generate'.
    gravity : array_like, shape (3,)
        The gravity acceleration.
    lower_bound, upper_bound : array_like, shape (3,)
        The corners of the domain of the fluid.
    spray_decay, foam_decay, bubble_decay : float
        The rate at which the lifetime of each kind of foam particle decreases.
    k_foam : float
        The scale of the emission rate. A fluid particle emits up to 20 * k_foam foam particles per unit time, rounded
        to a whole number at each step.
    foam_density : float
        The density of the fluid.
    """

    def __init__(
        self,
        particle_radius,
        time_step,
        gravity,
        lower_bound,
        upper_bound,
        spray_decay,
        foam_decay,
        bubble_decay,
        k_foam,
        foam_density,
    ):
        self.particle_radius = particle_radius
        self.time_step = time_step
        self.gravity = gravity
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.spray_decay = spray_decay
        self.foam_decay = foam_decay
        self.bubble_decay = bubble_decay
        self.k_foam = k_foam
        self.particle_mass = 6.4 * particle_radius**3 * foam_density
        self.support_radius = 4.0 * particle_radius

        self.foams_pos = np.zeros((0, 3), dtype=gs.np_float)
        self.foams_vel = np.zeros((0, 3), dtype=gs.np_float)
        self.foams_lifetime = np.zeros((0,), dtype=gs.np_float)

    def generate(self, positions, velocities):
        """Emit new foam particles from the fluid particles, then advect every foam particle over one time step.

        Return the positions of the foam particles.
        """
        h, m, dt = self.support_radius, self.particle_mass, self.time_step

        # Sec. 3.1 of the paper cited by the class.
        # Eq. 2 and 4-6: trapped-air and wave-crest potentials, with neighbors weighted by their SPH volume.
        n_neighbors, normals, trapped_air, curvature = _compute_emission_potentials(positions, velocities, h, m, gs.EPS)
        speeds = np.linalg.norm(velocities, axis=-1)
        velocities_dir = np.divide(
            velocities, speeds[:, None], out=np.zeros_like(velocities), where=speeds[:, None] > gs.EPS
        )
        # Eq. 1: thresholds tuned to these weighted means, an approach speed of 0.05 to 0.5 m/s and 18 to 60 degrees.
        i_ta = np.clip((trapped_air - 0.05) / (0.5 - 0.05), 0.0, 1.0)
        # Eq. 7: velocity within 53 degrees of the normal.
        is_crest = (velocities_dir * normals).sum(axis=-1) >= 0.6
        i_wc = np.clip((is_crest * curvature - 0.05) / (0.5 - 0.05), 0.0, 1.0)
        # 3.1: kinetic energy, with tau_k scaled by the mass so that it maps speeds of 1.1 to 7.9 m/s at every density.
        i_ke = np.clip((speeds**2 - 1.25) / (62.5 - 1.25), 0.0, 1.0)
        # Eq. 8: k_ta = k_wc = 10 * k_foam, and no emission from fluid particles with fewer than 5 neighbors.
        n_emitted = np.floor(10.0 * (i_ta + i_wc) * self.k_foam * i_ke * dt + 0.5).astype(gs.np_int)
        n_emitted[n_neighbors < 5] = 0

        # Fig. 3: cylinder along the velocity, centered on the fluid particle.
        emitters_i = np.repeat(np.arange(len(positions)), n_emitted)
        emitters_dir = velocities_dir[emitters_i]
        axis_ref = np.where((np.abs(emitters_dir[:, :1]) > 0.999), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]))
        e1 = np.cross(emitters_dir, axis_ref)
        e1 /= np.linalg.norm(e1, axis=-1, keepdims=True)
        e2 = np.cross(emitters_dir, e1)
        samples = np.random.rand(len(emitters_i), 4)
        r = self.particle_radius * np.sqrt(samples[:, 0])
        theta = 2.0 * np.pi * samples[:, 1]
        radial = (r * np.cos(theta))[:, None] * e1 + (r * np.sin(theta))[:, None] * e2
        axial = ((samples[:, 2] - 0.5) * dt * speeds[emitters_i])[:, None] * emitters_dir
        foams_pos = np.concatenate((self.foams_pos, positions[emitters_i] + radial + axial))
        foams_vel = np.concatenate((self.foams_vel, velocities[emitters_i] + radial))
        # 3.2: lifetime from 2 to 5 s, growing with the kinetic energy.
        foams_lifetime = np.concatenate((self.foams_lifetime, 2.0 + 3.0 * i_ke[emitters_i] * samples[:, 3]))

        self.foams_pos, self.foams_vel, self.foams_lifetime = _advect_foams(
            positions,
            velocities,
            foams_pos,
            foams_vel,
            foams_lifetime,
            self.gravity,
            self.lower_bound,
            self.upper_bound,
            dt,
            h,
            self.spray_decay,
            self.foam_decay,
            self.bubble_decay,
        )
        return self.foams_pos
