import pickle

import numpy as np
import pytest
import torch

import genesis as gs
from genesis.utils.misc import qd_to_numpy, tensor_to_array

from ..utils.assertions import assert_allclose, assert_equal


# At 10 mm spacing, the sheared liquid in the last environment reuses the first environment's pressure buffers
@pytest.mark.required
@pytest.mark.parametrize("particle_size, n_envs", [(0.01, 17), (0.02, 2)])
def test_regular_sampler_equilibrium(particle_size, n_envs, show_viewer, tol):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.0004,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=particle_size,
            lower_bound=(-0.3, -0.3, -0.3),
            upper_bound=(0.3, 0.3, 0.3),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.7, -0.8, 0.5),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.4, 0.3, 0.3),
        ),
        material=gs.materials.SPH.Liquid(
            sampler="regular",
            surface_tension=0.0,
        ),
    )
    scene.build(n_envs=n_envs)
    pos = liquid.get_particles_pos()
    vel = liquid.get_particles_vel(envs_idx=n_envs - 1)[0]
    if n_envs > 2:
        # A small pure shear preserves volume. A liquid at rest must not respond to it as compression
        pos[1, :, 0] *= 1.01
        pos[1, :, 1] /= 1.01
        liquid.set_particles_pos(pos[1:2], envs_idx=1)
    # Shear one quadrant in the last environment. Internal stresses must preserve the initial linear momentum
    vel[(pos[-1, :, 0] < 0.0) & (pos[-1, :, 2] > 0.0), 0] = 1.0
    liquid.set_particles_vel(vel, envs_idx=n_envs - 1)
    gravity = -9.81
    scene.sph_solver.set_gravity(gravity=(0.0, 0.0, gravity), envs_idx=n_envs - 1)
    scene.step()

    # There is no density getter. This first step samples the initial lattice before advection
    density = qd_to_numpy(scene.sph_solver.sph_state.particles_reordered.rho, transpose=True)[0] / liquid.material.rho
    assert 0.5 < density.mean() < 1.0
    assert density.std() < 0.1
    assert density.min() > 0.3
    assert density.max() <= 1.0
    # The first environment now reuses the buffers left by the last. Only gravity can change the mean velocity
    scene.step()
    final_vel = liquid.get_particles_vel()
    assert_equal(liquid.get_particles_pos()[:-1], pos[:-1])
    assert_equal(final_vel[:-1], 0.0)
    expected_vel = vel.mean(dim=0)
    expected_vel[2] += gravity * 2 * scene.dt
    assert_allclose(final_vel[-1].mean(dim=0), expected_vel, tol=tol)
    assert final_vel[-1].var(dim=0).sum() < vel.var(dim=0).sum()


@pytest.mark.required
def test_force_field_isolation(show_viewer, tol):
    # Build identical scenes in one process. A cached step must pick up the force field added to the second scene
    for acceleration in (0.0, 2.0):
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=0.0005,
                gravity=(0.0, 0.0, 0.0),
            ),
            sph_options=gs.options.SPHOptions(
                particle_size=0.01,
                lower_bound=(-0.1,) * 3,
                upper_bound=(0.1,) * 3,
            ),
            vis_options=gs.options.VisOptions(
                debug=True,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(0.1, -0.1, 0.08),
                camera_lookat=(0.0, 0.0, 0.0),
            ),
            show_viewer=show_viewer,
        )
        liquid = scene.add_entity(
            morph=gs.morphs.Box(
                size=(0.04,) * 3,
            ),
            material=gs.materials.SPH.Liquid(
                sampler="regular",
                surface_tension=0.0,
            ),
        )
        if acceleration:
            scene.add_force_field(
                gs.force_fields.Constant(
                    direction=(1.0, 0.0, 0.0),
                    strength=acceleration,
                ),
            )
        scene.build()
        scene.step()
        assert_allclose(liquid.get_particles_vel()[..., 0] / scene.dt, acceleration, tol=tol)
        scene.destroy()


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
        vis_options=gs.options.VisOptions(
            debug=True,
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
            pos=(-0.25, 0.0, 0.2),
            size=LIQUID_SIZE,
        ),
        material=gs.materials.SPH.Liquid(
            sampler="regular",
        ),
    )
    pbd_liquid = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.25, 0.0, 0.2),
            size=LIQUID_SIZE,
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
    checkpoint_bytes = pickle.dumps(scene)
    for _ in range(10):
        scene.step()
    entities_state = [(entity.get_particles_pos(), entity.get_particles_vel()) for entity in (sph_liquid, pbd_liquid)]
    restored = pickle.loads(checkpoint_bytes)
    for _ in range(10):
        restored.step()
    for entity, (pos, vel) in zip(restored.entities[1:], entities_state, strict=True):
        assert_equal(entity.get_particles_pos(), pos)
        assert_equal(entity.get_particles_vel(), vel)


@pytest.mark.required
@pytest.mark.parametrize("max_iters", [1, 100])
def test_divergence_projection(max_iters, show_viewer, tol):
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
    scene.build(n_envs=2)
    # Start slightly below rest density so only the divergence solve acts
    pos = liquid.get_particles_pos() * 1.01
    liquid.set_particles_pos(pos)
    offset = pos - pos.mean(dim=1, keepdim=True)
    if max_iters == 1:
        vel = -offset * (-0.5 * (offset / PARTICLE_SIZE).square().sum(dim=-1, keepdim=True)).exp()
        # A single projection is linear in the incoming speed while the active constraints are unchanged
        vel[1] /= 1024
    else:
        # Reverse a central pressure impulse. The exact projection leaves the liquid at rest
        center = pos[:, offset[0].square().sum(dim=-1).argmin(), :]
        offset = pos - center[:, None, :]
        distance = offset.norm(dim=-1, keepdim=True)
        vel = (
            -PARTICLE_SIZE
            * torch.nn.functional.normalize(offset, dim=-1)
            * (2.0 - distance / PARTICLE_SIZE).clamp_min(0.0).square()
        )
    liquid.set_particles_vel(vel)
    scene.step()
    projected = liquid.get_particles_vel()
    energy = projected.square().sum(dim=(1, 2)) / vel.square().sum(dim=(1, 2))
    # The pulse speed scales with particle spacing. Use that scale even where the projection brings a particle to rest
    speed_tol = tol * PARTICLE_SIZE
    if max_iters == 1:
        assert (energy < 1.0).all()
        assert_allclose(projected[1] * 1024, projected[0], atol=speed_tol)
    else:
        # A residual speed below 0.32% of the pulse leaves less than 1e-5 of its energy
        assert (energy < 1e-5).all()

    # An underfilled region sees no pressure even when the neighboring environment is under compression
    pos[1] *= 1.5
    liquid.set_particles_pos(pos)
    liquid.set_particles_vel(vel)
    scene.step()
    mixed = liquid.get_particles_vel()
    assert_allclose(mixed[0], projected[0], atol=speed_tol)
    assert_equal(mixed[1], vel[1])


@pytest.mark.required
def test_liquid_impact_energy_balance(show_viewer, tol):
    PARTICLE_SIZE = 0.003
    DT = 0.002
    N_STEPS = 10
    GAP = 1.5 * PARTICLE_SIZE
    WALL_Y = -0.05
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=PARTICLE_SIZE,
            lower_bound=(-0.05, WALL_Y, -0.05),
            upper_bound=(0.05,) * 3,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.03, -0.05, 0.01),
            camera_lookat=(0.0, 0.0, 0.0),
            camera_fov=30,
        ),
        show_viewer=show_viewer,
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            size=(5 * PARTICLE_SIZE, 5 * PARTICLE_SIZE, 2 * PARTICLE_SIZE),
        ),
        material=gs.materials.SPH.Liquid(
            mu=0.0,
            surface_tension=0.0,
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, WALL_Y, -0.006),
            size=(0.04, 0.04, 0.012),
            fixed=True,
        ),
    )
    drops = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, WALL_Y + 0.012, 0.012),
            size=(3 * PARTICLE_SIZE, PARTICLE_SIZE, PARTICLE_SIZE),
        ),
        material=liquid.material,
    )
    scene.build(n_envs=3)
    # Two sheets approach fast enough to close the gap in one step. The opposing particles can line up, graze one
    # another or meet the center of a cell. Initially neither sheet stores compression energy.
    pos = liquid.get_particles_pos()
    side = pos[..., 2].sign()
    offsets = pos.new_tensor([0.0, 0.25, 0.5])
    pos[..., :2] += 0.5 * PARTICLE_SIZE * side[..., None] * offsets[:, None, None]
    pos[..., 2] = 0.5 * GAP * side
    vel = torch.zeros_like(pos)
    vel[..., 2] = -0.5 * GAP / DT * side
    liquid.set_particles_pos(pos)
    liquid.set_particles_vel(vel)
    energy_sheets = vel.square().sum(dim=(1, 2))

    # Three drops converge along a fixed wall at the edge of the domain. The walls do no work, and the drops approach
    # from beyond the rest spacing, so neither group can gain kinetic energy.
    row = drops.get_particles_pos()
    clearance = PARTICLE_SIZE * row.new_tensor([0.125, 0.25, 0.5])
    row[..., 0] *= GAP / PARTICLE_SIZE
    row[..., 1] = WALL_Y + clearance[:, None]
    row[..., 2] = clearance[:, None]
    velocity = torch.zeros_like(row)
    velocity[..., 0] = -row[..., 0].sign() * (GAP - PARTICLE_SIZE) / (N_STEPS * DT)
    drops.set_particles_pos(row)
    drops.set_particles_vel(velocity)
    energy_drops = velocity.square().sum(dim=(1, 2))
    for i_step in range(N_STEPS):
        scene.step()
        if i_step == 0:
            # At impact the sheets compress below rest spacing. Free flight would put them on top of each other
            gap = 2 * (side * liquid.get_particles_pos()[..., 2]).mean(dim=1)
            assert ((gap > 0.0) & (gap < PARTICLE_SIZE)).all()
        for entity, energy in ((liquid, energy_sheets), (drops, energy_drops)):
            assert (entity.get_particles_vel().square().sum(dim=(1, 2)) <= (1.0 + tol) * energy).all()

    # Both outer drops must have closed at least half the clearance to the center drop
    assert (drops.get_particles_pos()[..., 0].abs() < (GAP + PARTICLE_SIZE) / 2).all()


@pytest.mark.required
def test_wall_pressure_work(show_viewer, tol):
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
    # Velocity alone cannot check the pressure work identity. The public state omits the pressure and density source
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
    assert_allclose(velocity_work, -pressure_work, tol=tol)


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
    # At rest, 1e-6 m/s limits spurious capillary acceleration to 0.002 m/s^2 over this step
    assert_allclose(liquid.get_particles_vel(), 0.0, atol=1e-6)


@pytest.mark.required
def test_regular_sampler_volume(show_viewer, tol):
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
    # The fitted grid rounds all three counts up. The default grid fits whole cells without compression
    SIZE = (0.029, 0.029, 0.05)
    fitted = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(-0.02, 0.0, 0.0),
            size=SIZE,
        ),
        material=gs.materials.SPH.Liquid(
            sampler="regular",
            surface_tension=0.0,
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
    assert fitted.n_particles == 10**2 * 17
    assert liquid.n_particles == 9**2 * 16
    pos = tensor_to_array(liquid.get_particles_pos())[0]
    pitch = [np.diff(np.unique(axis)).mean() for axis in pos.T]
    # The cell volume is only 27 microliters. Allow one part per million for rounding the three pitches and their
    # product.
    assert_allclose(np.prod(pitch), 0.003**3, rtol=tol)
    scene.step()
    assert_equal(liquid.get_particles_vel(), 0.0)


@pytest.mark.required
def test_resting_liquid_stability(show_viewer):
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
        # Settling must move each particle by less than 0.1 mm per 2 ms step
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
def test_hydrostatic_pressure(liquid_width, show_viewer):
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
        vis_options=gs.options.VisOptions(
            debug=True,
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
            pos=(0.0, 0.0, 0.5 * LIQUID_SIZE[2]),
            size=LIQUID_SIZE,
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
    particle_weight = liquid.get_mass()[0].item() * GRAVITY / liquid.n_particles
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
        particles_pos = tensor_to_array(liquid.get_particles_pos(envs_idx=1)[0])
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
    # The 50-step mean for the thin column can still miss the pressure bound at step 125
    for i_step in range(150):
        scene.step()
        if i_step >= 100:
            assert (liquid.get_particles_vel(envs_idx=0).norm(dim=-1) < speed_max).all()
            # Pressure has no public getter and must be paired with the positions in the same particle order
            particles = sph_solver.sph_state.particles_reordered
            all_pressures = qd_to_numpy(particles.p, transpose=True)
            all_positions = qd_to_numpy(particles.pos, transpose=True)
            if is_tilt_checked:
                pressures = all_pressures[1]
                positions = all_positions[1]
                heights = positions @ (-gravity_tilted / GRAVITY)
                depths = heights.max() + 0.5 * PARTICLE_SIZE - heights
                is_wall = (positions[:, 2] < PARTICLE_SIZE) | (
                    np.abs(positions[:, :2]) > 0.5 * np.array(LIQUID_SIZE[:2]) - PARTICLE_SIZE
                ).any(axis=-1)
                is_deep_wall = is_wall & (depths > 4 * PARTICLE_SIZE)
                tilted_ratios.append(
                    pressures[is_deep_wall].mean() / (rho_rest * GRAVITY * depths[is_deep_wall]).mean()
                )
            pressures = all_pressures[0]
            heights = all_positions[0, :, 2]
            p_bottom = pressures[heights < 0.05].mean()
            if i_step >= 130:
                # Bound pressure oscillations to half the static load. The cycle average below checks accuracy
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


@pytest.mark.required
def test_wall_pressure_isolation(show_viewer, tol):
    PARTICLE_SIZE = 0.02
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-2,
            substeps=10,
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=PARTICLE_SIZE,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(3.0, -6.0, 2.0),
            camera_lookat=(3.0, 0.0, 0.0),
            camera_fov=40,
        ),
        show_viewer=show_viewer,
    )
    deep_pool = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(6.0, 0.0, 0.15),
            size=(0.3, 0.3, 0.3),
        ),
        material=gs.materials.SPH.Liquid(
            sampler="regular",
        ),
    )
    shallow_pool = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.03),
            size=(0.3, 0.3, 0.06),
        ),
        material=gs.materials.SPH.Liquid(
            sampler="regular",
        ),
    )
    scene.build(n_envs=2)

    # Six metres is one hash period. An impact in the deep pool must not affect the shallow pool sharing its columns
    deep_pool.set_particles_vel(vels=(0.0, 0.0, -1.0), envs_idx=[0])
    for _ in range(3):
        scene.step()
        velocity = shallow_pool.get_particles_vel()
        assert_allclose(velocity[0], velocity[1], tol=tol)

    # The impact must have changed the deep pool itself, or equal shallow pools would tell us nothing
    deep_velocity = deep_pool.get_particles_vel()
    assert (deep_velocity[0] - deep_velocity[1]).abs().max() > tol


@pytest.mark.required
def test_surface_tension_momentum_conservation(show_viewer, tol):
    PARTICLE_SIZE = 0.003
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.002,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=PARTICLE_SIZE,
            lower_bound=(-0.03,) * 3,
            upper_bound=(0.03,) * 3,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.025, -0.025, 0.02),
            camera_lookat=(0.0, 0.0, 0.0),
            camera_fov=25,
        ),
        show_viewer=show_viewer,
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            size=(3 * PARTICLE_SIZE,) * 3,
        ),
        material=gs.materials.SPH.Liquid(
            mu=0.0,
        ),
    )
    scene.build()
    # Break the symmetry of the drop so an unbalanced capillary force or torque cannot cancel by symmetry
    pos = liquid.get_particles_pos()
    pos[pos.sum(dim=1).argmax()] += PARTICLE_SIZE * pos.new_tensor([0.1, 0.2, -0.05])
    liquid.set_particles_pos(pos)
    speed = (liquid.material.surface_tension / (liquid.material.rho * PARTICLE_SIZE)) ** 0.5
    for _ in range(10):
        scene.step()
        pos = liquid.get_particles_pos() / PARTICLE_SIZE
        vel = liquid.get_particles_vel() / speed
        assert vel.norm() > tol
        assert_allclose(vel.mean(dim=0), 0.0, tol=tol)
        assert_allclose(torch.linalg.cross(pos, vel).mean(dim=0), 0.0, tol=tol)


@pytest.mark.required
def test_surface_tension_traction(show_viewer, tol):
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
    DENSITIES = (1000.0, 800.0)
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
        for density, z in zip(DENSITIES, (-0.01, 0.01))
    ]
    sheets = [
        scene.add_entity(
            morph=gs.morphs.Box(
                pos=(0.0, 0.0, height),
                size=(16 * PARTICLE_SIZE, 12 * PARTICLE_SIZE, layers * PARTICLE_SIZE),
            ),
            material=drop.material,
        )
        for layers, height, drop in zip((1, 2), (0.012, 0.021), drops)
    ]
    scene.build(n_envs=3)
    # A pair at one spacing, a separated pair, and an inclined pair beside a frictionless wall
    direction = np.array([0.6, 0.8, 0.0])
    offset = PARTICLE_SIZE * np.stack((0.5 * direction, 1.5 * direction, [0.0, 0.3, 0.4]))
    center = np.zeros_like(offset)
    center[2, 2] = -0.03 + 0.9 * PARTICLE_SIZE
    for drop, sign in zip(drops, (-1, 1)):
        drop.set_particles_pos((center + sign * offset)[:, None, :])
    masks = []
    for sheet in sheets:
        pos = sheet.get_particles_pos()
        masks.append((pos[..., 0] > 0) & (pos[..., 1].abs() < 2 * PARTICLE_SIZE))
    scene.step()

    # Each free face transmits one surface tension across the cut, even when both share one particle layer. Measure the
    # inward momentum of the right half away from the side edges.
    for sheet, mask, density in zip(sheets, masks, DENSITIES):
        impulse = -density * PARTICLE_SIZE**3 * (sheet.get_particles_vel()[..., 0] * mask).sum(dim=1)
        assert_allclose(impulse / (DT * 4 * PARTICLE_SIZE), 2 * TENSION, tol=tol)

    # For a cubic kernel of radius R the missing half-space integral per area is 31 R / 280, and |grad W(R/2)| times the
    # particle volume is 1.5 / (pi R).
    radius = 2 * PARTICLE_SIZE
    impulse_density = DT * 2 * TENSION * 280 / (31 * radius) * 1.5 / (np.pi * radius)
    momentum = np.zeros(2)
    for drop, density, sign in zip(drops, DENSITIES, (1, -1)):
        velocity = tensor_to_array(drop.get_particles_vel())[:, 0]
        assert_allclose(velocity[0], sign * impulse_density / density * direction, tol=tol)
        assert_allclose(velocity[1], 0.0, tol=tol)
        momentum += density * velocity[2, :2]
    # The wall can exert a normal force but supplies no tangential impulse
    assert_allclose(momentum / impulse_density, 0.0, tol=tol)


@pytest.mark.required
def test_bulk_modulus_pressure_response(show_viewer):
    # The same compression gives the same relative density error. Over a step much shorter than the acoustic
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
    # The denser layout puts more than one row of neighbors in a hash cell, exercising the full pressure stencil.
    # Compress the remaining blocks more along x than y so the two axes probe different parts of the pressure law.
    EPS = 0.005
    stretch = torch.tensor(
        (
            (0.95, 0.95, 0.95),
            (0.58, 0.58, 0.58),
            (0.5 - EPS, 0.9, 1.0),
            (0.5 + EPS, 0.9, 1.0),
            (0.5, 0.9 - EPS, 1.0),
            (0.5, 0.9 + EPS, 1.0),
        ),
        device=gs.device,
        dtype=gs.tc_float,
    )
    scene.build(n_envs=len(stretch))
    offsets = []
    for liquid in liquids:
        pos = liquid.get_particles_pos()
        center = pos.mean(dim=1, keepdim=True)
        offset = pos - center
        liquid.set_particles_pos(center + stretch[:, None, :] * offset)
        offsets.append(offset)
    scene.step()
    speeds = []
    for liquid, offset in zip(liquids, offsets, strict=True):
        vel = liquid.get_particles_vel()
        speeds.append(torch.linalg.vector_norm(vel, dim=(1, 2)))
        # Work per unit stretch is the impulse dotted with the initial offset, up to a common factor of mass / dt.
        work = (vel[2:] * offset[2:]).sum(dim=1)
        delta_x, delta_y = work[1::2] - work[::2]
        # Stretching either axis relieves pressure along the other.
        assert delta_x[1] < 0.0 and delta_y[0] < 0.0
        # The mixed derivatives of elastic energy agree to the accuracy of the step and the centered differences.
        assert_allclose(delta_x[1], delta_y[0], rtol=2e-4)

    speed, softer, denser = speeds
    assert (speed > 0.0).all()
    # The finite acoustic step perturbs the initial acceleration ratio, so check the half-speed law to 0.1%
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
    # The first quiet interval starts around step 30, before the next rearrangement of the lattice
    for _ in range(40):
        coarse.step()
    # Use the same settling threshold before and after refinement, about a tenth of the gravity kick per step
    assert torch.linalg.vector_norm(water.get_particles_vel(), dim=-1).mean() < 0.002
    fine.reset(state=coarse.get_state())
    fine.step()
    assert torch.linalg.vector_norm(refined_water.get_particles_vel(), dim=-1).mean() < 0.002


@pytest.mark.required
def test_pressure_isolation(show_viewer):
    # Compress only the distant pool. Interleave the indices so the inner blocks must join two existing components when
    # we later bring the pools together.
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
    CENTERS = (-0.085, 0.085, -0.035, 0.035)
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
        for x in CENTERS
    ]
    scene.build(n_envs=2)
    left, right = blocks[::2], blocks[1::2]
    pos = right[0].get_particles_pos()
    pos[1] = pos[1] + 0.1 * (pos[1].mean(dim=0) - pos[1])
    right[0].set_particles_pos(pos)
    initial = left[0].get_particles_pos()
    left[0].set_particles_vel(vels=(initial.mean(dim=1, keepdim=True) - initial) * 2.0)
    scene.step()
    for block in left:
        vel = block.get_particles_vel()
        assert vel[0].norm() > 0
        assert_equal(vel[0], vel[1])
    other_vel = right[0].get_particles_vel()
    assert other_vel[1].norm() > other_vel[0].norm()

    # Connect the pools in just one environment, then pull them apart. The same initial perturbation must once again
    # produce the isolated response, even after the pressure wave crossed the gap.
    scene.reset()
    rest = [block.get_particles_pos() for block in blocks]
    for block, original in zip(right, rest[1::2], strict=True):
        joined = original.clone()
        joined[1, :, 0] -= 0.023
        block.set_particles_pos(joined)
    scene.step()
    assert left[-1].get_particles_vel()[1, :, 0].mean() < 0.0
    for block, original in zip(blocks, rest, strict=True):
        block.set_particles_pos(original)
        block.set_particles_vel(vels=0.0)
    right[0].set_particles_pos(pos)
    left[0].set_particles_vel(vels=(initial.mean(dim=1, keepdim=True) - initial) * 2.0)
    scene.step()
    for block in left:
        vel = block.get_particles_vel()
        assert_equal(vel[0], vel[1])
