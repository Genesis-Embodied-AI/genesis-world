# Tests for SPH simulation - initial density and pressure validation
#
# Background:
# SPH is sensitive to the initial particle distribution, as it directly determines the initial density and pressure fields.
# To ensure numerical stability, particles must be initialized using a regular sampler that enforces near-uniform spacing.
# Irregular samplers (e.g. pbs, random) introduce local density fluctuations at initialization, which lead to large
# spurious pressure forces and can cause the simulation to become unstable or diverge.

import pickle

import numpy as np
import pytest
import torch

import genesis as gs
from genesis.engine.solvers.sph_solver import kernel_compute_rho_and_dfsph_factor, kernel_reorder_particles
from genesis.utils.misc import qd_to_numpy, tensor_to_array

from ..utils.assertions import assert_allclose, assert_equal


def create_sph_scene(show_viewer, particle_size=0.01, gravity=-9.81, mu=0.005):
    """Create a basic SPH scene with regular sampler."""
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=4e-3,
            substeps=10,
            gravity=(0.0, 0.0, gravity),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=particle_size,
            lower_bound=(-0.5, -0.5, 0.0),
            upper_bound=(0.5, 0.5, 1),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        show_viewer=show_viewer,
    )

    scene.add_entity(
        gs.morphs.Plane(),
    )

    liquid = scene.add_entity(
        material=gs.materials.SPH.Liquid(
            mu=mu,
            sampler="regular",
        ),
        morph=gs.morphs.Box(
            size=(0.4, 0.4, 0.4),
            pos=(0.0, 0.0, 0.65),
        ),
        surface=gs.surfaces.Default(
            color=(0.4, 0.8, 1.0),
        ),
    )

    scene.build()

    return scene, liquid


@pytest.fixture(scope="function")
def sph_scene(show_viewer):
    """Fixture to create a basic SPH scene with regular sampler."""
    return create_sph_scene(show_viewer)


def get_sph_density(scene, n_particles):
    """
    Helper function to compute and retrieve density from SPH solver.

    This triggers the density computation kernel and returns the computed values.

    Parameters
    ----------
    scene : gs.Scene
        The built scene containing SPH solver.
    n_particles : int
        Number of particles to retrieve.

    Returns
    -------
    densities : np.ndarray
        Array of density values for all particles.
    """
    sph_solver = scene.sph_solver

    # Reorder particles into spatial grid cells for efficient neighbor queries,
    # then compute density. This mirrors what happens in substep_pre_coupling.
    # We must reorder first because kernel_compute_rho_and_dfsph_factor operates on particles_reordered.
    kernel_reorder_particles(sph_solver.sph_state)
    kernel_compute_rho_and_dfsph_factor(sph_solver.sph_state, sph_solver.sph_info, sph_solver.sph_config)

    # Get density values from reordered particles (where kernel_compute_rho_and_dfsph_factor stores results)
    return qd_to_numpy(sph_solver.sph_state.particles_reordered.rho)[:n_particles, 0]


@pytest.mark.required
def test_pressure_diagonal_dense_cells(show_viewer):
    """The pressure pass must revisit every density neighbor exactly once, including later rows of a crowded cell."""
    spacing = 0.01
    scene = gs.Scene(
        sph_options=gs.options.SPHOptions(
            particle_size=spacing,
            lower_bound=(-0.1, -0.1, -0.1),
            upper_bound=(0.1, 0.1, 0.1),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.095, -0.095, 0.075),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    liquid = scene.add_entity(
        gs.morphs.Box(
            size=(4 * spacing,) * 3,
        ),
        material=gs.materials.SPH.Liquid(),
    )
    scene.build(n_envs=2)

    # Pack three sites per axis into the first cell and one into its neighbor. The four occupancy counts (27, 9, 3 and
    # 1) exercise one, two and more than two rows of an eight-lane walk.
    pos = tensor_to_array(liquid.get_particles_pos())
    pos[0] = 0.003 + 0.58 * (pos[0] - pos[0].min(axis=0))
    liquid.set_particles_pos(pos)
    get_sph_density(scene, liquid.n_particles)

    # With no walls in reach, the diagonal is the squared norm of the particle's constraint gradient plus those of its
    # neighbors. Evaluate the cubic spline over all pairs without the hash grid.
    particles = scene.sph_solver.sph_state.particles_reordered
    ordered = qd_to_numpy(particles.pos, transpose=True)
    offset = ordered[:, :, None] - ordered[:, None, :]
    radius = 2 * spacing
    q = np.linalg.norm(offset, axis=-1) / radius
    outer = np.divide((1 - q) ** 2, q, out=np.zeros_like(q), where=(q > 0.5) & (q < 1))
    grad = 6 / (np.pi * radius**2) * np.where(q <= 0.5, 3 * q - 2, -outer)[..., None] * offset
    diagonal = np.square(grad).sum(axis=(-1, -2)) + np.square(grad.sum(axis=-2)).sum(axis=-1)
    # The two sums group the same neighbors differently. Allow about ten rounding units in either precision.
    rtol = 2e-15 if gs.np_float == np.float64 else 1e-6
    assert_allclose(qd_to_numpy(particles.dfsph_factor, transpose=True), -1 / diagonal, rtol=rtol)


@pytest.mark.required
def test_initial_density_regular_sampler(show_viewer, tol):
    # A regular sampler places particles at uniform spacing: interior particles see a consistent near-rest
    # density while boundary particles sit lower (fewer neighbors inside the kernel support), so the mean lands
    # below the rest density with a bounded spread.
    scene, liquid = create_sph_scene(show_viewer)
    rho0 = liquid.material.rho

    # Get initial density values
    densities = get_sph_density(scene, liquid.n_particles)

    # Test 1: Mean density should be within reasonable bounds
    # For regular sampler, mean is typically 70-90% of rho0 due to boundary effects
    density_mean = densities.mean()
    assert 0.5 * rho0 < density_mean < rho0, (
        f"Mean initial density {density_mean:.2f} is outside expected range "
        f"[{0.5 * rho0:.2f}, {rho0:.2f}] for rest density {rho0}"
    )

    # Test 2: Density standard deviation should be bounded
    # Regular sampler produces relatively uniform density distribution
    density_std = densities.std()
    assert density_std < 0.1 * rho0, (
        f"Density standard deviation {density_std:.2f} is too high "
        f"(expected < {0.1 * rho0:.2f} for rest density {rho0})"
    )

    # Test 3: No extreme density values
    assert densities.min() > 0.3 * rho0, (
        f"Minimum density {densities.min():.2f} is too low (expected > {0.3 * rho0:.2f})"
    )
    assert densities.max() < 1.5 * rho0, (
        f"Maximum density {densities.max():.2f} is too high (expected < {1.5 * rho0:.2f})"
    )


@pytest.mark.required
def test_initial_pressure_regular_sampler(show_viewer, tol):
    # Regular sampling yields densities at or below the rest density, so the density solve finds no compression to
    # correct and the initial pressure is zero. A nonzero initial pressure would inject spurious forces that
    # destabilize the simulation. The liquid is inviscid, which leaves the stable timestep unbounded.
    scene, liquid = create_sph_scene(show_viewer, mu=0.0)
    rho0 = liquid.material.rho

    densities = get_sph_density(scene, liquid.n_particles)
    assert (densities <= rho0).all(), (
        f"Maximum initial density {densities.max():.6f} exceeds the rest density {rho0}, which shouldn't happen with "
        f"regular sampler."
    )


@pytest.mark.required
def test_simulation_stability_regular_sampler(show_viewer, tol):
    GRAVITY = -9.81

    scene, liquid = create_sph_scene(show_viewer, gravity=GRAVITY)

    # Get initial positions for comparison
    initial_pos = liquid.get_particles_pos().clone()

    # The upper quarter of the liquid on one side slides through the rest, so that the viscosity acts between particles
    # of different densities along the free surface.
    particles_pos = tensor_to_array(initial_pos)
    is_sliding = (particles_pos[:, 0] < particles_pos[:, 0].mean()) & (particles_pos[:, 2] > particles_pos[:, 2].mean())
    particles_vel = np.zeros((liquid.n_particles, 3))
    particles_vel[is_sliding, 0] = 1.0
    liquid.set_particles_vel(particles_vel)

    # Run simulation for a few steps
    num_steps = 5
    max_velocities = []
    for step in range(num_steps):
        scene.step()
        pos = liquid.get_particles_pos()
        vel = liquid.get_particles_vel()
        assert not pos.isnan().any(), f"NaN values detected in positions at step {step}"
        assert not pos.isinf().any(), f"Inf values detected in positions at step {step}"
        assert not vel.isnan().any(), f"NaN values detected in velocities at step {step}"
        assert not vel.isinf().any(), f"Inf values detected in velocities at step {step}"

        # Track maximum velocity
        max_vel = vel.norm(dim=-1).max()
        max_velocities.append(max_vel)

    # Maximum velocity should be bounded (not exploding)
    # For stable simulation with gravity, velocities should be reasonable
    max_velocity_overall = max(max_velocities)
    assert max_velocity_overall < 10.0, (
        f"Maximum velocity {max_velocity_overall:.2f} exceeds reasonable bounds. This may indicate instability."
    )

    # Get final positions
    final_pos = liquid.get_particles_pos()

    # Check particles haven't moved too far (not exploding)
    displacement = (final_pos - initial_pos).norm(dim=-1).max()
    assert displacement < 1.0, (
        f"Maximum displacement {displacement:.4f} is too large after {num_steps} steps. This may indicate instability."
    )

    # The liquid is still far above the floor, so it is in free fall: the particle interactions are internal and
    # cancel out in the momentum balance, leaving the mean velocity to keep its initial value and to gain gravity times
    # the elapsed time. The tolerance absorbs the momentum drift of the surface tension, which pushes each particle
    # along its own normal to the free surface.
    assert_allclose(
        liquid.get_particles_vel().mean(dim=0),
        particles_vel.mean(axis=0) + (0.0, 0.0, GRAVITY * num_steps * scene.dt),
        tol=2e-6,
    )


@pytest.mark.required
@pytest.mark.parametrize("particle_size", [0.01, 0.02])
def test_density_consistency_different_particle_sizes(show_viewer, particle_size, tol):
    # The SPH kernel support scales with the particle size, so the density distribution normalized by the rest
    # density must be independent of the particle size.
    scene, liquid = create_sph_scene(
        show_viewer,
        particle_size=particle_size,
    )

    rho0 = liquid.material.rho

    # Get density values
    densities = get_sph_density(scene, liquid.n_particles)

    # Normalized metrics should be similar regardless of particle size
    normalized_mean = densities.mean() / rho0
    normalized_std = densities.std() / rho0

    # Mean density should be in similar range (50-100% of rho0)
    assert 0.5 < normalized_mean < 1.0, (
        f"Normalized mean density {normalized_mean:.3f} is outside expected range [0.5, 1.0] "
        f"for particle_size={particle_size}"
    )

    # Standard deviation should be bounded
    assert normalized_std < 0.1, (
        f"Normalized density std {normalized_std:.3f} is too high for particle_size={particle_size}"
    )

    # No particle is compressed, so the initial pressure is still zero
    assert (densities <= rho0).all(), (
        f"Maximum initial density {densities.max():.6f} exceeds the rest density for particle_size={particle_size}"
    )


@pytest.mark.required
def test_pickle_resume(show_viewer):
    LOWER_BOUND, UPPER_BOUND = (-0.5, -0.5, 0.0), (0.5, 0.5, 1.0)
    LIQUID_SIZE = (0.2, 0.2, 0.2)
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=4e-3,
            substeps=10,
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=0.02,
            lower_bound=LOWER_BOUND,
            upper_bound=UPPER_BOUND,
        ),
        pbd_options=gs.options.PBDOptions(
            particle_size=0.02,
            lower_bound=LOWER_BOUND,
            upper_bound=UPPER_BOUND,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, 0.0, 0.8),
            camera_lookat=(0.0, 0.0, 0.2),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    sph_liquid = scene.add_entity(
        morph=gs.morphs.Box(
            size=LIQUID_SIZE,
            pos=(-0.25, 0.0, 0.2),
        ),
        material=gs.materials.SPH.Liquid(
            sampler="regular",
        ),
    )
    pbd_liquid = scene.add_entity(
        morph=gs.morphs.Box(
            size=LIQUID_SIZE,
            pos=(0.25, 0.0, 0.2),
        ),
        material=gs.materials.PBD.Liquid(
            sampler="regular",
        ),
    )
    scene.build(n_envs=2)

    # The liquids are in motion when the state is saved, and the pressure the density solve of DFSPH carries over from
    # one substep to the next is part of the state a restore resumes from
    for _ in range(10):
        scene.step()
    checkpoint_bytes = pickle.dumps(scene.__getstate__())
    for _ in range(10):
        scene.step()
    entities_state = [(entity.get_particles_pos(), entity.get_particles_vel()) for entity in (sph_liquid, pbd_liquid)]
    scene.__setstate__(pickle.loads(checkpoint_bytes))
    for _ in range(10):
        scene.step()
    for entity, (pos, vel) in zip((sph_liquid, pbd_liquid), entities_state):
        assert_allclose(entity.get_particles_pos(), pos, tol=gs.EPS)
        assert_allclose(entity.get_particles_vel(), vel, tol=gs.EPS)


@pytest.mark.required
@pytest.mark.parametrize("max_iters", [1, 100])
def test_divergence_projection_energy_dissipation(show_viewer, max_iters):
    PARTICLE_SIZE = 0.02
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=PARTICLE_SIZE,
            lower_bound=(-0.1, -0.1, -0.1),
            upper_bound=(0.1, 0.1, 0.1),
            max_divergence_error=1e-6,
            max_divergence_solver_iterations=max_iters,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.1045, -0.19, 0.0855),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            size=(5 * PARTICLE_SIZE,) * 3,
        ),
        material=gs.materials.SPH.Liquid(
            mu=0.0,
            surface_tension=0.0,
        ),
    )
    scene.build()

    # Start slightly below rest density so only the divergence solve acts. Overlapping constraints on an inward pulse
    # must not add kinetic energy.
    pos = liquid.get_particles_pos() * 1.01
    liquid.set_particles_pos(pos)
    if max_iters == 1:
        offset = pos - pos.mean(dim=-2, keepdim=True)
        vel = -offset * (-0.5 * (offset / PARTICLE_SIZE).square().sum(dim=-1, keepdim=True)).exp()
    else:
        # Apply the negative of one central pressure impulse. All neighbors lie on the outer branch of the cubic spline,
        # where its derivative scales as (2 - r / spacing)^2. The exact projection leaves the liquid at rest.
        center = pos[(pos - pos.mean(dim=0)).square().sum(dim=-1).argmin()]
        offset = pos - center
        distance = offset.norm(dim=-1, keepdim=True)
        direction = torch.nn.functional.normalize(offset, dim=-1)
        vel = -PARTICLE_SIZE * direction * (2.0 - distance / PARTICLE_SIZE).clamp_min(0.0).square()
    liquid.set_particles_vel(vel)
    scene.step()
    energy_ratio = liquid.get_particles_vel().square().sum() / vel.square().sum()
    # The iterative projection leaves a residual, so bound its energy relative to the energy of the initial pulse.
    assert energy_ratio < (1.0 if max_iters == 1 else 1e-5)


@pytest.mark.required
def test_divergence_velocity_scaling(show_viewer, tol):
    PARTICLE_SIZE = 0.02
    SCALE = 1024
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=PARTICLE_SIZE,
            lower_bound=(-0.1, -0.1, -0.1),
            upper_bound=(0.1, 0.1, 0.1),
            max_divergence_error=1e-6,
            max_divergence_solver_iterations=1,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.2, -0.2, 0.1),
            camera_lookat=(0.0, 0.0, 0.0),
            camera_fov=30,
        ),
        show_viewer=show_viewer,
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            size=(3 * PARTICLE_SIZE,) * 3,
        ),
        material=gs.materials.SPH.Liquid(
            mu=0.0,
            surface_tension=0.0,
        ),
    )
    scene.build(n_envs=2)

    # Only the central particle has a full neighborhood. One divergence iteration projects out its compression, so
    # scaling the incoming velocity scales the result by the same factor, even for small corrections.
    pos = liquid.get_particles_pos()
    vel = -pos
    vel[1] /= SCALE
    liquid.set_particles_vel(vel)
    scene.step()
    vel_next = liquid.get_particles_vel()
    assert vel_next[0].norm() < vel[0].norm()
    assert_allclose(vel_next[1] * SCALE, vel_next[0], atol=tol * PARTICLE_SIZE)

    # Spread one lattice until even its centre has only the six axial neighbors. It now has room to compress. The other
    # environment still needs projection. Swap the lattices to exercise both transitions in the sorted particle data.
    for i_sparse in range(2):
        i_dense = 1 - i_sparse
        mixed_pos = pos.clone()
        mixed_pos[i_sparse] *= 1.5
        liquid.set_particles_pos(mixed_pos)
        liquid.set_particles_vel(vel)
        scene.step()
        projected = liquid.get_particles_vel()
        assert_allclose(projected[i_sparse], vel[i_sparse], atol=tol * PARTICLE_SIZE / SCALE**i_sparse)
        assert_allclose(projected[i_dense], vel_next[i_dense], atol=tol * PARTICLE_SIZE / SCALE**i_dense)


@pytest.mark.required
def test_wall_pressure_work(show_viewer):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=5e-4,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=0.003,
            lower_bound=(-0.03, -0.03, 0.0),
            upper_bound=(0.03, 0.03, 0.03),
            max_divergence_error=100.0,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.04, -0.06, 0.03),
            camera_lookat=(0.0, 0.0, 0.006),
            camera_fov=32,
        ),
        show_viewer=show_viewer,
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.006),
            size=(0.018, 0.018, 0.012),
        ),
        material=gs.materials.SPH.Liquid(
            mu=0.0,
            surface_tension=0.0,
        ),
    )
    scene.build()
    vel = liquid.get_particles_vel()
    vel[..., 2] = -0.5
    liquid.set_particles_vel(vel)
    scene.step()
    end = tensor_to_array(liquid.get_particles_vel())
    state = scene.sph_solver.sph_state.particles_reordered
    pressure = qd_to_numpy(state.p, transpose=True)[0]
    rho = qd_to_numpy(state.rho, transpose=True)[0]
    source = qd_to_numpy(state.dfsph_source, transpose=True)[0]
    # The initial velocity divergence is below the divergence solver tolerance, leaving a single pressure solve. Its
    # force and compression must be adjoints.
    velocity_work = np.sum((end - tensor_to_array(vel)) * end)
    rho0 = liquid.material.rho
    pressure_work = np.sum(pressure * (source - rho / rho0)) / rho0
    assert pressure.max() > 0
    # Subtracting two near-unit densities loses fp32 precision before the work is summed over the entire liquid.
    np.testing.assert_allclose(velocity_work, -pressure_work, atol=2e-5, rtol=2e-5)


@pytest.mark.required
def test_surface_tension_equilibrium(show_viewer):
    # A flat interface meets the walls at right angles. Its curvature and capillary force vanish everywhere, including
    # the contact line. With no gravity the liquid stays at rest.
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=5e-4,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=0.003,
            lower_bound=(-0.015, -0.015, 0.0),
            upper_bound=(0.015, 0.015, 0.03),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.05, -0.05, 0.04),
            camera_lookat=(0.0, 0.0, 0.01),
        ),
        show_viewer=show_viewer,
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.009),
            size=(0.03, 0.03, 0.018),
        ),
        material=gs.materials.SPH.Liquid(
            mu=1e-6,
        ),
    )
    scene.build()
    scene.step()
    # At rest, 1 µm/s limits spurious capillary acceleration to 0.002 m/s² over this step.
    assert_allclose(liquid.get_particles_vel(), 0.0, atol=1e-6)


@pytest.mark.required
def test_regular_sampler_spacing(show_viewer):
    # Rounding the layer counts up can compress the liquid. A uniform pressure error across the interior can accelerate
    # a stationary free surface even before gravity acts.
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=5e-4,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=0.003,
            lower_bound=(-0.05, -0.05, -0.05),
            upper_bound=(0.05, 0.05, 0.05),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.04, -0.12, 0.07),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    # The fitted grid rounds all three counts up. The default grid fits whole cells without compression.
    SIZE = (0.029, 0.029, 0.05)
    fitted = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(-0.02, 0.0, 0.0),
            size=SIZE,
        ),
        material=gs.materials.SPH.Liquid(
            surface_tension=0.0,
            sampler="regular",
        ),
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.02, 0.0, 0.0),
            size=SIZE,
        ),
        material=gs.materials.SPH.Liquid(
            surface_tension=0.0,
        ),
    )
    scene.build(n_envs=2)
    assert fitted.n_particles == 10 * 10 * 17
    assert liquid.n_particles == 9 * 9 * 16
    pos = tensor_to_array(liquid.get_particles_pos())[0]
    pitch = [np.diff(np.unique(axis)).mean() for axis in pos.T]
    # The cell volume is only 27 µL. Allow one part per million for rounding the three pitches and their product.
    assert_allclose(np.prod(pitch), 0.003**3, rtol=1e-6, atol=0.0)
    scene.step()
    assert_equal(liquid.get_particles_vel(), 0.0)


@pytest.mark.required
def test_dfsph_resting_liquid_stability(show_viewer):
    LIQUID_HEIGHT = 0.1
    GRAVITY = -9.81

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=2e-3,
            substeps=10,
            gravity=(0.0, 0.0, GRAVITY),
        ),
        sph_options=gs.options.SPHOptions(
            lower_bound=(-0.1, -0.1, 0.0),
            upper_bound=(0.1, 0.1, 0.5),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.5, -0.5, 0.36),
            camera_lookat=(0.0, 0.0, 0.19),
        ),
        show_viewer=show_viewer,
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.5 * LIQUID_HEIGHT),
            size=(0.2, 0.2, LIQUID_HEIGHT),
        ),
        material=gs.materials.SPH.Liquid(),
    )
    drop = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.4),
            size=(0.04, 0.04, 0.04),
        ),
        material=gs.materials.SPH.Liquid(),
    )
    scene.build(n_envs=2)

    # The liquid starts at rest at its rest density, so its particles only move as it settles under its own weight. The
    # pressure the density solve carries over from one substep to the next must not push the particles apart.
    scene.step()
    first_velocity = liquid.get_particles_vel(envs_idx=0)
    for _ in range(50):
        scene.step()
        assert (liquid.get_particles_vel().norm(dim=-1) < 5e-2).all()

    # Start the first column from rest. The second keeps the pressure supporting its weight
    settled = scene.get_state()
    scene.reset(envs_idx=0)
    # A repeated environment keeps only its last row. Editing the detached drop must leave the reset of the
    # first column pending and the pressure of the second intact.
    scene.sph_solver.set_particles_active(
        False,
        particles_idx=((liquid.particle_start,), (drop.particle_start,), (drop.particle_start,)),
        envs_idx=(1, 1, 0),
    )
    scene.step()
    assert_equal(liquid.get_particles_vel(envs_idx=0), first_velocity)
    velocity = liquid.get_particles_vel(envs_idx=1)
    scene.reset(settled)
    scene.step()
    assert_equal(liquid.get_particles_vel(envs_idx=1), velocity)

    # Restoring the first column must preserve the pressure of the second after an edit to its drop.
    scene.reset(settled)
    scene.sph_solver.set_particles_active(False, particles_idx=drop.particle_start, envs_idx=1)
    scene.reset(settled, envs_idx=0)
    assert_equal(drop.get_particles_active()[:, 0], desired=[True, False])
    scene.step()
    assert_equal(liquid.get_particles_vel(envs_idx=1), velocity)


@pytest.mark.required
# The wide column runs on the GPU alone, as it takes minutes on the CPU
@pytest.mark.parametrize("liquid_width, backend", [(0.3, gs.gpu), (0.02, gs.cpu), (0.02, gs.gpu)])
def test_hydrostatic_pressure(show_viewer, liquid_width):
    GRAVITY = 9.81
    PARTICLE_SIZE = 0.02
    LIQUID_SIZE = (0.3, liquid_width, 0.5)
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-2,
            substeps=10,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=PARTICLE_SIZE,
            lower_bound=(-0.5 * LIQUID_SIZE[0], -0.5 * LIQUID_SIZE[1], 0.0),
            upper_bound=(0.5 * LIQUID_SIZE[0], 0.5 * LIQUID_SIZE[1], 1.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.9, 0.0, 0.5),
            camera_lookat=(0.0, 0.0, 0.25),
            camera_fov=40,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            size=LIQUID_SIZE,
            pos=(0.0, 0.0, 0.5 * LIQUID_SIZE[2]),
        ),
        material=gs.materials.SPH.Liquid(
            sampler="regular",
        ),
    )
    scene.build(n_envs=2)

    # The pressure at the bottom of a settled column carries the weight of the liquid above it. The column keeps
    # sloshing, so the pressure only stays within a loose bound at every step once the column has settled, while its
    # mean over whole periods of the sloshing matches the hydrostatic pressure. The periods are delimited by the steps
    # where the pressure rises through its mean, which cancels the acoustic mode of the column whatever its frequency.
    sph_solver = scene.sph_solver
    particle_weight = qd_to_numpy(sph_solver.sph_info.particles.mass)[0] * GRAVITY
    footprint_area = LIQUID_SIZE[0] * LIQUID_SIZE[1]
    weight_per_area = liquid.n_particles * particle_weight / footprint_area
    # Under gravity tilted away from the vertical, the free surface settles normal to gravity, and the walls carry the
    # hydrostatic pressure of the depth along gravity. The second environment starts at this equilibrium, each column of
    # the lattice of the liquid filled up to the free surface over it, the columns gaining what others lose. The walls
    # along y of a slab thinner than the support radius hold all its particles, which the ratio would then average over.
    is_tilt_checked = liquid_width > 2 * PARTICLE_SIZE
    tilt = np.radians(20.0)
    gravity_tilted = GRAVITY * np.array([np.sin(tilt), 0.0, -np.cos(tilt)])
    if is_tilt_checked:
        sph_solver.set_gravity(gravity_tilted, envs_idx=1)
        particles_pos = tensor_to_array(liquid.get_particles_pos())[1]
        columns_pos = np.unique(particles_pos[:, :2], axis=0)
        layers_height = particles_pos[:, 2].min() + np.arange(0.0, 2.0 * LIQUID_SIZE[2], PARTICLE_SIZE)
        is_filled = layers_height < LIQUID_SIZE[2] + columns_pos[:, :1] * np.tan(tilt)
        columns_layers_pos = np.concatenate(
            [
                np.broadcast_to(columns_pos[:, None], (*is_filled.shape, 2)),
                np.broadcast_to(layers_height[:, None], (*is_filled.shape, 1)),
            ],
            axis=-1,
        )
        liquid.set_particles_pos(columns_layers_pos[is_filled][None], envs_idx=[1])
    # Every other column of the lattice starts a twentieth of a particle size higher, which seeds the packing of
    # staggered columns that the liquid settles into, so that the checks see a settled liquid.
    particles_pos = tensor_to_array(liquid.get_particles_pos())
    is_column_odd = np.round(particles_pos[..., :2] / PARTICLE_SIZE).sum(axis=-1) % 2 > 0.5
    particles_pos[..., 2] += 0.05 * PARTICLE_SIZE * is_column_odd
    liquid.set_particles_pos(particles_pos)
    rho_rest = liquid.material.rho
    p_bottoms, p_middles, p_tops, p_hydrostatics, tilted_ratios = [], [], [], [], []
    # A late reordering of the packing drops a particle at most from its site on the cubic lattice into a hollow of the
    # close-packed layer below, by the difference of their layer spacings at the same density, in free fall.
    speed_max = np.sqrt(2.0 * GRAVITY * (1.0 - 4.0 ** (1.0 / 3.0) / np.sqrt(3.0)) * PARTICLE_SIZE)
    n_steps = 170
    for i_step in range(n_steps):
        scene.step()
        if is_tilt_checked and i_step >= 120:
            pressures = qd_to_numpy(sph_solver.sph_state.particles_reordered.p, transpose=True)[1]
            positions = qd_to_numpy(sph_solver.sph_state.particles_reordered.pos, transpose=True)[1]
            heights = positions @ (-gravity_tilted / GRAVITY)
            depths = heights.max() + 0.5 * PARTICLE_SIZE - heights
            is_wall = (positions[:, 2] < PARTICLE_SIZE) | (
                np.abs(positions[:, :2]) > 0.5 * np.array(LIQUID_SIZE[:2]) - PARTICLE_SIZE
            ).any(axis=-1)
            is_deep_wall = is_wall & (depths > 4 * PARTICLE_SIZE)
            tilted_ratios.append(pressures[is_deep_wall].mean() / (rho_rest * GRAVITY * depths[is_deep_wall]).mean())
        if i_step >= 120:
            assert (liquid.get_particles_vel()[0].norm(dim=-1) < speed_max).all()
            pressures = qd_to_numpy(sph_solver.sph_state.particles_reordered.p, transpose=True)[0]
            heights = qd_to_numpy(sph_solver.sph_state.particles_reordered.pos, transpose=True)[0, :, 2]
            p_bottom = pressures[heights < 0.05].mean()
            if i_step >= 150:
                assert_allclose(p_bottom, weight_per_area, rtol=0.5)
            p_bottoms.append(p_bottom)
            p_middles.append(pressures[(heights >= 0.2) & (heights < 0.25)].mean())
            p_tops.append(pressures[heights >= 0.3].mean())
            # The weight of the liquid above each particle, half its own layer included, spread over the footprint
            ranks = np.argsort(np.argsort(-heights))
            p_hydrostatics.append(((ranks[heights < 0.05] + 0.5) * particle_weight / footprint_area).mean())
    p_bottoms, p_middles, p_tops, p_hydrostatics = map(np.array, (p_bottoms, p_middles, p_tops, p_hydrostatics))
    (rising_idx,) = np.nonzero((p_bottoms[:-1] < p_bottoms.mean()) & (p_bottoms[1:] >= p_bottoms.mean()))
    window = slice(rising_idx[0] + 1, rising_idx[-1] + 1)

    # The kernel moments of the staggered packing set the pressure gradient, and the layers next to the floor shift the
    # bottom pressure.
    assert_allclose(p_bottoms[window].mean(), p_hydrostatics[window].mean(), rtol=0.03)

    if is_tilt_checked:
        # FIXME: The accuracy of the tilted wall pressure is unqualified, and single-precision summation order alone
        # moves this ratio by a sizeable fraction of the bound.
        assert_allclose(np.mean(tilted_ratios), 1.0, atol=2e-2)

    # The staggered packing sums the kernel lower than the lattice, so the liquid compresses until it reaches its rest
    # density again, its top layer sinking at most half a layer, while the seeded columns start higher.
    settlement_max = 0.5 * 4.73e-3 * LIQUID_SIZE[2] + 0.5 * PARTICLE_SIZE / round(LIQUID_SIZE[2] / PARTICLE_SIZE)
    particles_height_mean = liquid.get_particles_pos()[..., 2].mean(dim=-1)
    assert (particles_height_mean > 0.5 * LIQUID_SIZE[2] - settlement_max).all()
    assert (particles_height_mean < 0.5 * LIQUID_SIZE[2] + 0.025 * PARTICLE_SIZE).all()

    # The pressure must decrease with height, following the hydrostatic gradient. The factors are lower bounds
    # on the ratio of the hydrostatic depths at the band centers, with slack for pressure fluctuations.
    assert p_bottoms[window].mean() > 1.5 * p_middles[window].mean()
    assert p_middles[window].mean() > 2.0 * p_tops[window].mean()

    # Stepping from a restored state must reproduce the continuous run bit-identically, whatever the order in which
    # parallel threads sort the particles into the cells of the neighbour search.
    state = scene.get_state()
    for _ in range(5):
        scene.step()
    pos = liquid.get_particles_pos().clone()
    scene.reset(state)
    for _ in range(5):
        scene.step()
    assert_equal(liquid.get_particles_pos(), pos)

    # The trajectory of an environment must not depend on what the other environments simulate alongside it.
    scene.reset(state)
    liquid.set_particles_vel((0.0, 0.0, 0.5), envs_idx=[1])
    for _ in range(5):
        scene.step()
    assert_equal(liquid.get_particles_pos(envs_idx=[0]), pos[[0]])

    # The walls under a shallow pool carry the weight of that pool alone, so it moves like a pool far from any other
    # liquid, whatever lies in the columns that the hash grid wraps onto its own, here a deep pool one period of the
    # default hash grid away (150 cells of twice the particle size).
    scene_pools = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-2,
            substeps=10,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=PARTICLE_SIZE,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(3.0, -6.0, 2.0),
            camera_lookat=(3.0, 0.0, 0.0),
            camera_fov=40,
        ),
        show_viewer=show_viewer,
    )
    scene_pools.add_entity(
        morph=gs.morphs.Box(
            size=(0.3, 0.3, 0.3),
            pos=(0.0, 0.0, 0.15),
        ),
        material=gs.materials.SPH.Liquid(
            sampler="regular",
        ),
    )
    wrapped_pool = scene_pools.add_entity(
        morph=gs.morphs.Box(
            size=(0.3, 0.3, 0.06),
            pos=(6.0, 0.0, 0.03),
        ),
        material=gs.materials.SPH.Liquid(
            sampler="regular",
        ),
    )
    isolated_pool = scene_pools.add_entity(
        morph=gs.morphs.Box(
            size=(0.3, 0.3, 0.06),
            pos=(0.0, 1.0, 0.03),
        ),
        material=gs.materials.SPH.Liquid(
            sampler="regular",
        ),
    )
    scene_pools.build(n_envs=2)
    for _ in range(3):
        scene_pools.step()
        assert_allclose(wrapped_pool.get_particles_vel(), isolated_pool.get_particles_vel(), atol=1e-3)


@pytest.mark.required
def test_thin_sheet_cohesion(show_viewer, tol):
    PARTICLE_SIZE = 0.003
    DT = 0.0005
    TENSION = 0.0728
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=PARTICLE_SIZE,
            lower_bound=(-0.03, -0.03, -0.03),
            upper_bound=(0.03, 0.03, 0.03),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.04, -0.06, 0.02),
            camera_lookat=(0.0, 0.0, 0.0),
            camera_fov=22,
        ),
        show_viewer=show_viewer,
    )
    densities = (1000.0, 800.0)
    drops = [
        scene.add_entity(
            morph=gs.morphs.Box(
                pos=(0.0, 0.0, z),
                size=(PARTICLE_SIZE,) * 3,
            ),
            material=gs.materials.SPH.Liquid(
                rho=density,
                mu=0.0,
                surface_tension=TENSION,
            ),
        )
        for density, z in zip(densities, (-0.01, 0.01))
    ]
    scene.build(n_envs=2)
    # Opposite surface normals give zero curvature. In the first environment the pair shares an interface, in the second
    # it is out of kernel range.
    direction = np.array([0.6, 0.8, 0.0])
    offset = PARTICLE_SIZE * np.array([0.5, 1.5])[:, None, None] * direction
    for drop, sign in zip(drops, (-1, 1)):
        drop.set_particles_pos(sign * offset)
    scene.step()

    # For a cubic kernel of radius R the missing half-space integral per area is 31 R / 280, and |grad W(R/2)| times the
    # particle volume is 1.5 / (pi R).
    radius = 2 * PARTICLE_SIZE
    impulse_density = DT * 2 * TENSION * 280 / (31 * radius) * 1.5 / (np.pi * radius)
    for drop, density, sign in zip(drops, densities, (1, -1)):
        velocity = tensor_to_array(drop.get_particles_vel())[:, 0]
        assert_allclose(velocity[0], sign * impulse_density / density * direction, tol=tol)
        assert_allclose(velocity[1], 0.0, tol=tol)


@pytest.mark.required
def test_bulk_modulus_pressure_response(show_viewer):
    # The same small compression gives the same relative density error. Over a step much shorter than the acoustic
    # crossing time of one particle, the outward acceleration scales as bulk modulus / rest density.
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-8,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=0.01,
            lower_bound=(-0.15, -0.06, -0.06),
            upper_bound=(0.15, 0.06, 0.06),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -0.36, 0.12),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    liquids = [
        scene.add_entity(
            morph=gs.morphs.Box(
                pos=(x, 0.0, 0.0),
                size=(0.05,) * 3,
            ),
            material=gs.materials.SPH.Liquid(
                rho=rho,
                bulk_modulus=modulus,
                mu=0.0,
                surface_tension=0.0,
            ),
        )
        for x, rho, modulus in (
            (-0.08, 1000.0, 2.19e9),
            (0.0, 1000.0, 1.095e9),
            (0.08, 2000.0, 2.19e9),
        )
    ]
    scene.build(n_envs=2)
    for liquid in liquids:
        pos = liquid.get_particles_pos()
        liquid.set_particles_pos(pos + 0.05 * (pos.mean(dim=1, keepdim=True) - pos))
    scene.step()
    speed, softer, denser = (torch.linalg.vector_norm(liquid.get_particles_vel(), dim=(1, 2)) for liquid in liquids)
    assert (speed > 0.0).all()
    # The finite acoustic step perturbs the initial acceleration ratio, so check the half-speed law to 0.1%.
    assert_allclose(softer, 0.5 * speed, rtol=1e-3)
    assert_allclose(denser, 0.5 * speed, rtol=1e-3)


@pytest.mark.required
def test_hydrostatic_equilibrium_timestep_refinement(show_viewer):
    # A resting column carries a small elastic compression. Refining the step must not release it as a pressure pulse
    scenes = []
    for substeps in (1, 4):
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=0.002,
                substeps=substeps,
            ),
            sph_options=gs.options.SPHOptions(
                particle_size=0.003,
                lower_bound=(-0.009, -0.009, 0.0),
                upper_bound=(0.009, 0.009, 0.09),
            ),
            vis_options=gs.options.VisOptions(
                debug=True,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(0.033, -0.06, 0.045),
                camera_lookat=(0.0, 0.0, 0.018),
            ),
            show_viewer=show_viewer,
        )
        liquid = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(0.0, 0.0, 0.018),
                size=(0.018, 0.018, 0.036),
            ),
            material=gs.materials.SPH.Liquid(
                bulk_modulus=56250.0,
                mu=1.0e-4,
                surface_tension=0.0,
            ),
        )
        scene.build()
        scenes.append((scene, liquid))

    (coarse, water), (fine, refined_water) = scenes
    for _ in range(1000):
        coarse.step()
    # Use the same settling threshold before and after refinement, about a tenth of the gravity kick per step.
    assert torch.linalg.vector_norm(water.get_particles_vel(), dim=-1).mean() < 0.002
    fine.reset(state=coarse.get_state())
    fine.step()
    assert torch.linalg.vector_norm(refined_water.get_particles_vel(), dim=-1).mean() < 0.002


@pytest.mark.required
@pytest.mark.parametrize("paired", [False, True])
def test_pressure_isolation(show_viewer, paired):
    # Compress only the distant pool. Interleave the indices in the paired case so the inner blocks must join two
    # existing components when we later bring the pools together.
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.001,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=0.01,
            lower_bound=(-0.12, -0.06, -0.06),
            upper_bound=(0.12, 0.06, 0.06),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.198, -0.36, 0.162),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    centers = (-0.085, 0.085, -0.035, 0.035) if paired else (-0.06, 0.06)
    blocks = [
        scene.add_entity(
            morph=gs.morphs.Box(
                pos=(x, 0.0, 0.0),
                size=(0.05,) * 3,
            ),
            material=gs.materials.SPH.Liquid(
                mu=0.0,
                surface_tension=0.0,
            ),
        )
        for x in centers
    ]
    scene.build(n_envs=2)
    left, right = blocks[::2], blocks[1::2]
    pos = right[0].get_particles_pos()
    pos[1] = pos[1] + 0.1 * (pos[1].mean(dim=0) - pos[1])
    right[0].set_particles_pos(pos)
    initial = left[0].get_particles_pos()
    left[0].set_particles_vel((initial.mean(dim=1, keepdim=True) - initial) * 2.0)
    scene.step()
    for block in left:
        vel = block.get_particles_vel()
        assert vel[0].norm() > 0
        assert torch.equal(vel[0], vel[1])
    other_vel = right[0].get_particles_vel()
    assert not torch.equal(other_vel[0], other_vel[1])

    # Join the pools in just one environment, then separate them again
    scene.reset()
    rest = [block.get_particles_pos() for block in right]
    for block, original in zip(right, rest):
        joined = original.clone()
        joined[1, :, 0] = joined[1, :, 0] - (0.023 if paired else 0.073)
        block.set_particles_pos(joined)
    state = scene.sph_solver.sph_state.envs_solve
    n = sum(block.n_particles for block in left)
    separate = [n, n, 0, 0] if paired else [n, n]
    together = [2 * n, 0, 0, 0] if paired else [2 * n, 0]
    for connected in (True, False):
        scene.step()
        counts = qd_to_numpy(state.n_active_particles, transpose=True)
        assert_equal(counts[0], separate)
        assert_equal(counts[1], together if connected else separate)
        if connected:
            assert left[-1].get_particles_vel()[1, :, 0].mean() < 0.0
            for block, original in zip(right, rest):
                block.set_particles_pos(original)
