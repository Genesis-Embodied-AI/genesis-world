import numpy as np
import pytest
import torch

import trimesh

import genesis as gs
import genesis.utils.geom as gu
from genesis.utils.misc import tensor_to_array

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.slow  # ~300s
@pytest.mark.required
def test_rigid_mpm_muscle(show_viewer):
    BALL_POS_INIT = (0.8, 0.6, 0.12)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=3e-3,
            substeps=10,
        ),
        rigid_options=gs.options.RigidOptions(
            gravity=(0, 0, -9.8),
            constraint_timeconst=0.02,
        ),
        mpm_options=gs.options.MPMOptions(
            gravity=(0.0, 0.0, 0.0),  # mimic gravity compensation
            enable_CPIC=True,
            lower_bound=(0.0, 0.0, -0.2),
            upper_bound=(1.0, 1.0, 1.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, 1.3, 0.5),
            camera_lookat=(0.0, 0.0, 0.0),
            camera_fov=40,
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )

    scene.add_entity(
        gs.morphs.Plane(),
    )
    cube = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.85, 0.1, 0.1),
        ),
        material=gs.materials.MPM.Elastic(),
    )
    robot = scene.add_entity(
        morph=gs.morphs.URDF(
            file="urdf/simple/two_link_arm.urdf",
            pos=(0.45, 0.45, 0.2),
            euler=(0.0, 0.0, 0.0),
            scale=0.2,
            fixed=True,
        ),
        material=gs.materials.Hybrid(
            material_rigid=gs.materials.Rigid(
                gravity_compensation=1.0,
            ),
            material_soft=gs.materials.MPM.Muscle(
                E=1e4,
                nu=0.45,
                rho=1000.0,
                model="neohooken",
            ),
            damping=1000.0,
            thickness=0.05,
        ),
    )
    ball = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=0.12,
            pos=BALL_POS_INIT,
        ),
        material=gs.materials.Rigid(
            rho=1000,
            friction=0.5,
        ),
    )
    scene.build(n_envs=2)

    scene.reset()
    # The soft part of the robot follows its links regardless of the activeness of the particles of another entity
    cube.set_particles_active(gs.INACTIVE, envs_idx=[1])
    for i in range(150):
        robot.control_dofs_velocity(np.array([2.0 * np.sin(2 * np.pi * i * 0.006)] * robot.n_dofs))
        scene.step()

    ball_pos_delta = ball.get_pos() - torch.tensor(BALL_POS_INIT, dtype=gs.tc_float, device=gs.device)
    assert_allclose(ball_pos_delta[..., 0], 0.0, tol=1e-2)
    assert ((0.02 < ball_pos_delta[..., 1]) & (ball_pos_delta[..., 1] < 0.05)).all()
    assert_allclose(ball_pos_delta[..., 2], 0.0, tol=1e-3)
    soft_pos = robot.part_soft.get_particles_pos()
    assert_allclose(soft_pos[0], soft_pos[1], tol=gs.EPS)


@pytest.mark.required
@pytest.mark.parametrize("substeps", [1, 10])
def test_rigid_mpm_legacy_coupling(substeps, show_viewer):
    substep_dt = 4e-4
    horizon_substeps = 100

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=substep_dt * substeps,
            substeps=substeps,
        ),
        mpm_options=gs.options.MPMOptions(
            enable_CPIC=True,
            lower_bound=(-0.5, -1.0, 0.0),
            upper_bound=(0.5, 1.0, 1),
            vis=gs.options.MPMVisOptions(
                boundary=True,
            ),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_fov=30,
        ),
        show_viewer=show_viewer,
    )

    plane = scene.add_entity(
        gs.morphs.Plane(),
    )

    obj_rigid = scene.add_entity(
        material=gs.materials.Rigid(
            rho=1.0,
        ),
        morph=gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, -0.25, 0.1),
        ),
        surface=gs.surfaces.Default(
            color=(1.0, 0.4, 0.4),
        ),
    )

    liquid = scene.add_entity(
        material=gs.materials.MPM.Liquid(),
        morph=gs.morphs.Box(
            size=(0.3, 0.3, 0.3),
            pos=(0.0, 0.0, 0.2),
        ),
        surface=gs.surfaces.Default(
            color=(0.3, 0.3, 1.0),
        ),
    )

    scene.build(n_envs=2)

    horizon = horizon_substeps // substeps
    for i in range(horizon):
        scene.step()

    # The liquid pushes the box along the negative Y direction.
    qpos = obj_rigid.get_qpos()
    velocity = obj_rigid.get_dofs_velocity()
    particles_pos = liquid.get_particles_pos()
    assert (qpos[:, 1] < -0.25).all()

    # Resetting one environment leaves the other one as it was.
    scene.reset(envs_idx=[1])
    assert_equal(obj_rigid.get_qpos()[0], qpos[0])
    assert_equal(liquid.get_particles_pos()[0], particles_pos[0])

    # The liquid and the box must repeat the same motion even while the other environment keeps advancing.
    for i in range(horizon):
        scene.step()
    assert_equal(obj_rigid.get_qpos()[1], qpos[1])
    assert_equal(obj_rigid.get_dofs_velocity()[1], velocity[1])
    assert_equal(liquid.get_particles_pos()[1], particles_pos[1])


@pytest.mark.required
def test_rigid_mpm_implicit_coupling(show_viewer):
    BOX_SIZE = 0.08
    N_STEPS = 50
    # The bodies at rest keep the speed to which the solve resolves the velocities (MPMOptions.newton_velocity_tol)
    REST_SPEED = 5e-2

    scene = gs.Scene(
        mpm_options=gs.options.MPMOptions(
            lower_bound=(-0.5, -0.5, -0.05),
            upper_bound=(0.5, 0.5, 0.6),
            use_implicit_solver=True,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.7, -0.9, 0.45),
            camera_lookat=(0.0, 0.0, 0.08),
            camera_fov=35,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    # A free box dropped on an elastic block resting on the plane
    block = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(-0.2, 0.0, 0.05),
            size=(0.24, 0.24, 0.1),
        ),
        material=gs.materials.MPM.Elastic(
            E=1e5,
            sampler="regular",
        ),
    )
    box_dropped = scene.add_entity(
        gs.morphs.Box(
            pos=(-0.2, 0.0, 0.25),
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
        ),
    )
    # An elastic cube dropped on a free box resting on the plane
    box_resting = scene.add_entity(
        gs.morphs.Box(
            pos=(0.2, 0.0, 0.5 * BOX_SIZE),
            size=(2 * BOX_SIZE, 2 * BOX_SIZE, BOX_SIZE),
        ),
    )
    cube = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.2, 0.0, 0.2),
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
        ),
        material=gs.materials.MPM.Elastic(
            sampler="regular",
        ),
    )
    scene.build(n_envs=4)

    box_dropped.set_dofs_velocity(((0.0,) * 6, (0.0, 0.0, -1.0, 0.0, 0.0, 0.0)) * 2)
    cube.set_velocity(((0.0, 0.0, 0.0), (0.0, 0.0, -1.0)) * 2)
    for _ in range(N_STEPS):
        scene.step()
    softness = box_dropped.material.coup_softness

    # The dropped box comes to rest supported on the block, upright and centered, the particles beneath it kept out of
    # it at the softness of its contact
    block_pos = block.get_particles_pos()
    box_pos = box_dropped.get_pos()
    offset = block_pos - box_pos[:, None]
    assert not (offset.abs() < 0.5 * BOX_SIZE).all(dim=-1).any()
    assert (box_pos[:, 2] > 0.5 * BOX_SIZE + 0.05).all()
    assert_allclose(box_pos[:, :2], (-0.2, 0.0), atol=5e-3)
    assert (box_dropped.get_quat()[:, 0].abs() > 0.99).all()
    is_beneath = (offset[..., :2].abs() < 0.5 * BOX_SIZE - scene.mpm_solver.dx).all(dim=-1)
    top_beneath = torch.where(is_beneath, block_pos[..., 2], -torch.inf).amax(dim=-1)
    assert_allclose(box_pos[:, 2] - 0.5 * BOX_SIZE - top_beneath, softness, atol=1e-3)
    assert_allclose(box_dropped.get_vel(), 0.0, atol=REST_SPEED)

    # The cube comes to rest on the box, which stays on the plane under its weight
    box_resting_pos = box_resting.get_pos()
    assert_allclose(box_resting_pos[..., 2], 0.5 * BOX_SIZE, atol=5e-4)
    cube_pos = cube.get_particles_pos()
    assert_allclose(cube_pos[..., 2].amin(dim=-1) - BOX_SIZE, softness, atol=1e-3)
    assert_allclose(cube.get_particles_vel(), 0.0, atol=REST_SPEED)
    assert_allclose(box_resting.get_vel(), 0.0, atol=REST_SPEED)

    # Identical environment pairs (0 vs 2, 1 vs 3) remain bit-identical under deterministic mode
    assert_equal(block_pos[2:], block_pos[:2])
    assert_equal(cube_pos[2:], cube_pos[:2])
    assert_equal(box_pos[2:], box_pos[:2])
    assert_equal(box_resting_pos[2:], box_resting_pos[:2])


@pytest.mark.required
def test_mesh_mpm_build(show_viewer):
    scene = gs.Scene(
        mpm_options=gs.options.MPMOptions(
            lower_bound=(-0.5, -0.5, -0.5),
            upper_bound=(0.5, 0.5, 0.5),
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    material = gs.materials.Hybrid(
        material_rigid=gs.materials.Rigid(),
        material_soft=gs.materials.MPM.Muscle(),
    )
    ducks = [
        scene.add_entity(
            morph=gs.morphs.Mesh(
                file="meshes/duck.obj",
                scale=0.15,
                pos=(pos_x, 0.0, 0.0),
            ),
            material=material,
        )
        for pos_x in (-0.25, 0.25)
    ]
    scene.build()

    for duck in ducks:
        assert scene.entities[duck.idx] is duck
        assert duck.part_rigid.material.needs_coup


@pytest.mark.required
@pytest.mark.parametrize(
    "liquid_solver, particle_size, fix_particles",
    [
        ("sph", 0.02, False),
        # Several liquid particles share one MPM cell.
        ("sph", 0.01, False),
        ("pbd", 0.01, False),
        ("pbd", 0.01, True),
    ],
)
def test_mpm_particle_momentum_exchange(liquid_solver, particle_size, fix_particles, show_viewer, tol):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-4,
        ),
        mpm_options=gs.options.MPMOptions(
            lower_bound=(-0.15, -0.1, 0.0),
            upper_bound=(0.15, 0.1, 0.2),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=particle_size,
        ),
        pbd_options=gs.options.PBDOptions(
            particle_size=particle_size,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -0.5, 0.3),
            camera_lookat=(0.0, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    cube = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.06, 0.06, 0.06),
            pos=(0.0, 0.0, 0.1),
        ),
        material=gs.materials.MPM.Elastic(),
    )
    if liquid_solver == "sph":
        liquid_material = gs.materials.SPH.Liquid()
    elif fix_particles:
        # Isolate the grid exchange from the reaction of the fixed particles to liquid constraints.
        liquid_material = gs.materials.PBD.Liquid(
            density_relaxation=0.0,
            viscosity_relaxation=0.0,
        )
    else:
        liquid_material = gs.materials.PBD.Liquid()
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.06, 0.06, 0.06),
            pos=(0.0, 0.0, 0.1),
        ),
        material=liquid_material,
    )
    scene.build(n_envs=2)

    # In the second environment only free particles can receive momentum from the grid.
    if fix_particles:
        liquid.fix_particles(particles_idx_local=range(0, liquid.n_particles, 2), envs_idx=1)
    cube.set_velocity((1.0, 0.0, 0.0), envs_idx=0)
    cube.set_velocity((-1.0, 0.0, 0.0), envs_idx=1)
    assert_allclose(liquid.get_mass(), liquid.n_particles * liquid.particle_size**3 * liquid.material.rho, tol=tol)
    momentum_init = cube.get_mass() * cube.get_particles_vel()[..., 0].mean(dim=-1)
    scene.step()

    # The cube moving through a liquid at rest slows down, and the liquid takes the momentum it loses. The opposite
    # velocities of the two environments check that each exchanges momentum with its own particles.
    cube_vel = cube.get_particles_vel()[..., 0].mean(dim=-1)
    liquid_vel = liquid.get_particles_vel()[..., 0].mean(dim=-1)
    momentum = cube.get_mass() * cube_vel + liquid.get_mass() * liquid_vel
    assert (cube_vel.abs() < 0.9).all()
    assert_allclose(momentum, momentum_init, tol=tol)

    # Sharing a cell's momentum cannot inject kinetic energy into the direction of exchange
    twice_energy = cube.get_mass() * cube.get_particles_vel()[..., 0].square().mean(dim=-1)
    twice_energy += liquid.get_mass() * liquid.get_particles_vel()[..., 0].square().mean(dim=-1)
    assert (twice_energy <= cube.get_mass()).all()


@pytest.mark.debug(False)  # Disable debug for speedup
@pytest.mark.required
@pytest.mark.parametrize("backend", [gs.gpu])
def test_deformable_parallel(show_viewer):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=2e-3,
            substeps=10,
        ),
        mpm_options=gs.options.MPMOptions(
            lower_bound=(0.5, -0.1, -0.05),
            upper_bound=(0.7, 0.1, 0.3),
        ),
        sph_options=gs.options.SPHOptions(
            lower_bound=(-0.03, -0.03, -0.08),
            upper_bound=(0.33, 0.33, 1.0),
        ),
        fem_options=gs.options.FEMOptions(
            damping=45.0,
        ),
        pbd_options=gs.options.PBDOptions(
            particle_size=1e-2,
        ),
        vis_options=gs.options.VisOptions(
            rendered_envs_idx=[1],
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(3.5, 0.0, 2.5),
            camera_lookat=(0.0, 0.0, 0.5),
            camera_fov=40,
        ),
        show_viewer=show_viewer,
    )

    plane = scene.add_entity(
        morph=gs.morphs.Plane(),
        material=gs.materials.Rigid(
            needs_coup=True,
            coup_friction=0.0,
        ),
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/cloth.obj",
            scale=0.6,
            pos=(0.0, 0.8, 0.3),
            euler=(180.0, 0.0, 0.0),
        ),
        material=gs.materials.PBD.Cloth(),
        surface=gs.surfaces.Default(
            color=(0.2, 0.4, 0.8, 1.0),
        ),
    )
    water = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.25, 0.25, 0.4),
            pos=(0.15, 0.15, 0.22),
        ),
        material=gs.materials.SPH.Liquid(),
        surface=gs.surfaces.Default(
            color=(0.2, 0.6, 1.0, 1.0),
        ),
    )
    mpm_cube = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.6, 0, 0.1),
        ),
        material=gs.materials.MPM.Elastic(
            rho=200,
        ),
        surface=gs.surfaces.Default(
            color=(0.9, 0.8, 0.2, 1.0),
        ),
    )
    entity_fem = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.8, 0.8, 0.1),
        ),
        material=gs.materials.FEM.Elastic(
            E=3.0e4,
            nu=0.45,
            rho=1000.0,
            model="stable_neohookean",
        ),
    )
    scene.build(n_envs=2)

    init_mpm_cube_pos = mpm_cube.get_particles_pos()
    init_cloth_pos = cloth.get_particles_pos()
    init_water_pos = water.get_particles_pos()

    scene.get_state()
    for i in range(1500):
        scene.step()

    final_mpm_cube_pos = mpm_cube.get_particles_pos()
    final_cloth_pos = cloth.get_particles_pos()
    final_water_pos = water.get_particles_pos()

    # check if the positions are changed
    assert (init_mpm_cube_pos - final_mpm_cube_pos).abs().sum() > 0.1
    assert (init_cloth_pos - final_cloth_pos).abs().sum() > 0.1
    assert (init_water_pos - final_water_pos).abs().sum() > 0.1

    # check if the particles are above the ground
    assert final_mpm_cube_pos[..., 2].min() > -1e-5
    assert final_cloth_pos[..., 2].min() > -1e-5
    assert final_water_pos[..., 2].min() > -1e-5

    # The liquid at rest on a rigid floor stands half a particle size above it, up to the discretization of the boundary
    # FIXME: Within a support radius of a wall, the ghost lattice and the continuous plane disagree on the boundary
    # volume, which lowers the corner layer. Replacing the wall lattice by exact boundaries removes it.
    sph_solver = scene.sph_solver
    water_pos = tensor_to_array(final_water_pos)
    is_middle = (
        (water_pos[..., :2] > sph_solver.boundary_lower[:2] + sph_solver.support_radius)
        & (water_pos[..., :2] < sph_solver.boundary_upper[:2] - sph_solver.support_radius)
    ).all(axis=-1)
    is_bottom_middle = is_middle & (water_pos[..., 2] < sph_solver.particle_size)
    bottom_height = (water_pos[..., 2] * is_bottom_middle).sum(axis=-1) / is_bottom_middle.sum(axis=-1)
    assert_allclose(bottom_height, 0.5 * sph_solver.particle_size, atol=0.1 * sph_solver.particle_size)

    assert_allclose(cloth.get_particles_vel(), 0.0, atol=1e-5)
    assert_allclose(mpm_cube.get_particles_vel(), 0.0, atol=2e-4)
    assert_allclose(entity_fem.get_verts_vel(), 0, atol=1e-3)
    assert_allclose(water.get_particles_vel(), 0.0, atol=5e-2)


@pytest.mark.required
def test_fem_mpm_coupling(precision, show_viewer, tol):
    GRAVITY = -9.81
    DT = 2e-3
    N_STEPS_FREE_FALL = 10
    N_STEPS = 100

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            substeps=10,
            gravity=(0.0, 0.0, GRAVITY),
        ),
        mpm_options=gs.options.MPMOptions(
            lower_bound=(-0.1, -0.1, 0.0),
            upper_bound=(0.1, 0.1, 0.2),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, -1.0, 0.8),
            camera_lookat=(0.2, 0.0, 0.3),
        ),
        show_viewer=show_viewer,
    )
    block = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.035),
            pos=(0.0, 0.0, 0.0675),
        ),
        material=gs.materials.MPM.Elastic(),
    )
    # FIXME: Building should raise when the scene cannot meet the accuracy of the simulation. The explicit time step
    # must stay under about h / c, with h the smallest element size, c = sqrt((lambda + 2 * mu) / rho) the wave speed,
    # lambda = E * nu / ((1 + nu) * (1 - 2 * nu)) and mu = E / (2 * (1 + nu)). The rest shape of a body accumulates
    # a velocity noise of the order of t * E * eps / (rho * h) after a time t, with eps the machine epsilon, which must
    # stay under the tolerance. Meanwhile, single precision takes a softer material.
    box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.05, 0.05, 0.05),
            pos=(0.0, 0.0, 0.12),
        ),
        material=gs.materials.FEM.Elastic(
            E=1e6 if precision == "64" else 1e5,
        ),
    )
    fem = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.4, 0.0, 0.5),
        ),
        material=gs.materials.FEM.Elastic(
            E=1e6 if precision == "64" else 1e5,
        ),
    )
    scene.build(n_envs=2)

    for _ in range(N_STEPS_FREE_FALL):
        scene.step()

    # An unstressed body far from the grid falls freely, every vertex at the same velocity
    assert_allclose(fem.get_verts_vel(), (0.0, 0.0, GRAVITY * DT * N_STEPS_FREE_FALL), tol=tol)

    for _ in range(N_STEPS - N_STEPS_FREE_FALL):
        scene.step()

    # The box dropped on the block comes to rest on top of it. Its surface stands off the topmost particles by less
    # than one grid cell, the reach of the coupling.
    assert_allclose(box.get_verts_vel(), 0.0, atol=5e-3)
    gap = box.get_verts_pos()[..., 2].min(dim=-1).values - block.get_particles_pos()[..., 2].max(dim=-1).values
    assert ((gap > 0.0) & (gap < scene.mpm_solver.dx)).all()


@pytest.mark.parametrize(
    "n_envs, material_type",
    [
        pytest.param(0, gs.materials.SPH.Liquid, marks=pytest.mark.required),
        (1, gs.materials.SPH.Liquid),
        (2, gs.materials.SPH.Liquid),
        pytest.param(2, gs.materials.PBD.Liquid, marks=pytest.mark.required),
        pytest.param(2, gs.materials.MPM.Liquid, marks=pytest.mark.required),
        (2, gs.materials.MPM.Sand),
        (2, gs.materials.MPM.Snow),
        (2, gs.materials.MPM.Elastic),  # This makes little sense but nothing prevents doing this
    ],
)
def test_fluid_emitter(n_envs, material_type, show_viewer):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=4e-3,
            substeps=10,
        ),
        mpm_options=gs.options.MPMOptions(
            lower_bound=(0.0, -1.5, 0.0),
            upper_bound=(1.0, 1.5, 4.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=0.02,
        ),
        pbd_options=gs.options.PBDOptions(
            particle_size=0.02,
        ),
        vis_options=gs.options.VisOptions(
            rendered_envs_idx=[0],
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(5.5, 6.5, 3.2),
            camera_lookat=(0.5, 1.5, 1.5),
            camera_fov=35,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    scene.add_entity(
        gs.morphs.URDF(
            file="urdf/wheel/fancy_wheel.urdf",
            pos=(0.5, 0.25, 1.6),
            euler=(0, 0, 0),
            fixed=True,
            convexify=False,
        ),
    )
    emitter = scene.add_emitter(
        material=material_type(),
        max_particles=5000,
        surface=gs.surfaces.Glass(
            color=(0.7, 0.85, 1.0, 0.7),
        ),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.5, -1.0, 0.2),
        ),
        material=material_type(),
    )
    scene.build(n_envs=n_envs)

    # The particles of the box follow those of the emitter, so an emission running past its last particle moves them.
    # Small emissions fill just over half of the emitter, then a source of twice the radius emits eight times as many
    # particles, more than the emitter has left.
    particle_size = emitter.entity.particle_size
    while np.max(tensor_to_array(emitter.next_particle)) <= emitter.max_particles // 2:
        emitter.emit(droplet_shape="omni", droplet_size=10.0 * particle_size)
    n_emitted = int(np.max(tensor_to_array(emitter.next_particle)))
    emitter.emit(droplet_shape="omni", droplet_size=20.0 * particle_size)
    # The particles are released by the next step alone, which a paused scene does not take
    is_paused = True
    scene.register_pre_step_callback(lambda: is_paused)
    scene.step()
    assert not emitter.entity.get_particles_active().any()
    box_pos = box.get_particles_pos()
    is_paused = False
    scene.step()
    assert emitter.entity.get_particles_active()[..., :n_emitted].all()
    assert_allclose(box.get_particles_pos(), box_pos, atol=0.5 * particle_size)

    for droplet_size in (0.0, float("nan"), float("inf"), (0.1, 0.1)):
        with pytest.raises(gs.GenesisException):
            emitter.emit(droplet_shape="omni", droplet_size=droplet_size)
    for kwargs in (dict(speed=float("nan")), dict(speed=float("inf")), dict(droplet_length=float("nan"))):
        with pytest.raises(gs.GenesisException):
            emitter.emit(droplet_shape="circle", droplet_size=0.25, **kwargs)

    for i in range(5):
        emitter.emit(droplet_shape="circle", droplet_size=0.25)
        scene.step()
    scene.step()

    # A reset must drop the partial droplet of the steps before it. Two steps of 0.4 particle size leave 0.8, which
    # would complete a droplet on the first step after the reset, where a fresh emitter needs three (0.4, 0.8, 1.2).
    speed = 0.4 * particle_size / scene.dt
    for _ in range(2):
        emitter.emit(droplet_shape="circle", droplet_size=0.25, speed=speed)
    # A reset drops the emissions waiting for a step as well
    emitter.emit(droplet_shape="omni", droplet_size=10.0 * particle_size)
    scene.reset()
    scene.step()
    assert not emitter.entity.get_particles_active().any()
    for _ in range(2):
        emitter.emit(droplet_shape="circle", droplet_size=0.25, speed=speed)
        assert_equal(emitter.next_particle, 0)
        scene.step()
    emitter.emit(droplet_shape="circle", droplet_size=0.25, speed=speed)
    scene.step()
    n_droplet = emitter.entity.get_particles_active().sum(dim=-1)
    assert (n_droplet > 0).all()
    assert_equal(emitter.next_particle, n_droplet)

    if n_envs > 1:
        # The last environment restarts from an empty emitter, while the others keep their particles, their partial
        # droplet and the emission waiting for a step
        emitter.emit(droplet_shape="circle", droplet_size=0.25, speed=speed)
        emitter.emit(droplet_shape="omni", droplet_size=10.0 * particle_size)
        n_omni = emitter.next_particle - n_droplet
        scene.reset(envs_idx=n_envs - 1)
        assert_equal(emitter.next_particle[:-1], (n_droplet + n_omni)[:-1])
        assert_equal(emitter.next_particle[-1], 0)
        n_active = []
        for _ in range(3):
            emitter.emit(droplet_shape="circle", droplet_size=0.25, speed=speed)
            scene.step()
            n_active.append(emitter.entity.get_particles_active().sum(dim=-1))
        n_active_kept, n_active_reset = torch.stack(n_active).T
        assert_equal(n_active_kept[0], n_droplet[0] + n_omni[0])
        assert n_active_kept[1] > n_active_kept[0]
        assert_equal(n_active_kept[2], n_active_kept[1])
        assert_equal(n_active_reset[:2], 0)
        assert n_active_reset[2] > 0
        # The same droplet fills different particles in each environment
        emitter.emit(droplet_shape="omni", droplet_size=10.0 * particle_size)
        scene.step()
        assert_equal(emitter.entity.get_particles_active().sum(dim=-1), emitter.next_particle)

    # Emitting particles must not hide the errors flagged by the others. The solver of PBD flags none.
    if material_type is not gs.materials.PBD.Liquid:
        box.set_particles_vel(float("nan"))
        with pytest.raises(gs.GenesisException, match="(?i)nan|non-finite"):
            for _ in range(3):
                emitter.emit(droplet_shape="omni", droplet_size=10.0 * particle_size)
                scene.step()


@pytest.mark.required("sparse")
@pytest.mark.parametrize("batch_links_info", [False, True])
def test_sap_rigid_rigid_hydroelastic_contact(batch_links_info, show_viewer):
    PLANES_HEIGHT = (0.1, 0.3)
    BOX_HALFHEIGHT = 0.1
    DT = 1 / 60
    GRAVITY = 9.81
    MU = 0.5

    # The ground is a single fixed plane facing up, and any other ground is refused
    for ground_morphs in (
        (gs.morphs.Terrain(),),
        (gs.morphs.Plane(normal=(0.0, 0.6, 0.8)),),
        (gs.morphs.Plane(), gs.morphs.Plane(pos=(0.0, 0.0, 1.0))),
    ):
        scene = gs.Scene(coupler_options=gs.options.SAPCouplerOptions(), show_viewer=False)
        for morph in ground_morphs:
            scene.add_entity(morph)
        with pytest.raises(gs.GenesisException, match="single fixed plane facing up"):
            scene.build()

    # A scene of fixed bodies alone, without any degree of freedom, has nothing to solve and steps
    scene = gs.Scene(
        coupler_options=gs.options.SAPCouplerOptions(),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, 1.0, 1.0),
            camera_lookat=(0.0, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    fixed_box = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.5),
            fixed=True,
        ),
    )
    scene.build()
    for _ in range(2):
        scene.step()
    assert_allclose(fixed_box.get_pos(), (0.0, 0.0, 0.5), tol=gs.EPS)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            substeps=2,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            batch_links_info=batch_links_info,
        ),
        coupler_options=gs.options.SAPCouplerOptions(),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    scene.add_entity(
        gs.morphs.Plane(
            pos=(0.0, 0.0, PLANES_HEIGHT[0]),
            batch_fixed_verts=True,
        ),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.5, 0.5, 2 * BOX_HALFHEIGHT),
            pos=(0.0, 0.0, PLANES_HEIGHT[0] + BOX_HALFHEIGHT),
        ),
        material=gs.materials.Rigid(),
    )
    # One box slides on the ground plane, and another one is pushed below the friction limit
    slider = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.2, 0.2, 0.1),
            pos=(1.0, 0.0, PLANES_HEIGHT[0] + 0.05),
        ),
        material=gs.materials.Rigid(
            coup_friction=MU,
        ),
    )
    pushed = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.2, 0.2, 0.1),
            pos=(-1.0, 0.0, PLANES_HEIGHT[0] + 0.05),
        ),
        material=gs.materials.Rigid(
            coup_friction=MU,
        ),
    )
    robot_1 = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/heavy_three_joint_link.xml",
            pos=(-0.2, -0.26, PLANES_HEIGHT[0]),
            scale=0.3,
        ),
    )
    robot_2 = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/heavy_three_joint_link.xml",
            pos=(0.17, -0.26, PLANES_HEIGHT[0] + 0.1),
            euler=(0.0, 0.0, 90.0),
            scale=0.3,
        ),
    )
    scene.build(n_envs=2)

    # The second environment holds the whole scene higher, its ground plane included
    for entity in scene.entities:
        entity_pos = entity.get_pos(envs_idx=[1])
        entity_pos[..., 2] += PLANES_HEIGHT[1] - PLANES_HEIGHT[0]
        entity.set_pos(entity_pos, envs_idx=[1])

    # Run simulation, launching the slider and pushing the other box once the boxes rest on the ground
    for _ in range(10):
        scene.step()
    slider.set_dofs_velocity([1.0], dofs_idx_local=[0])
    push_force = 0.5 * MU * pushed.get_mass() * GRAVITY
    slider_vel, slider_height, pushed_slip = [], [], []
    for _ in range(70):
        pushed.control_dofs_force(push_force[..., None], dofs_idx_local=[0])
        scene.step()
        slider_vel.append(tensor_to_array(slider.get_vel()))
        slider_height.append(tensor_to_array(slider.get_pos()[..., 2]) - PLANES_HEIGHT)
        # The velocity of the center of the bottom face of the pushed box, where it slips on the ground
        pushed_quat = pushed.get_quat()
        bottom_arm = gu.transform_by_quat(
            pushed_quat.new_tensor((0.0, 0.0, -0.05)).expand(*pushed_quat.shape[:-1], 3), pushed_quat
        )
        pushed_slip.append(tensor_to_array(pushed.get_vel() + torch.linalg.cross(pushed.get_ang(), bottom_arm)))
    slider_vel, slider_height, pushed_slip = np.stack(slider_vel), np.stack(slider_height), np.stack(pushed_slip)

    # The sliding box stays on the ground, decelerating at the rate of Coulomb friction until it stops
    assert_allclose(slider_height, 0.05, atol=1e-3)
    assert_allclose(np.diff(slider_vel[:10, ..., 0], axis=0), -MU * GRAVITY * DT, tol=2e-3)
    assert_allclose(slider_vel[15:], 0.0, atol=1e-3)

    # The pushed box sticks, slipping at most at the stiction tolerance. Its center of mass moves faster while the box
    # rocks on its compliant contact, which involves no slip.
    assert (np.linalg.norm(pushed_slip[..., :2], axis=-1) < 1e-4).all()

    # All the entities must be still
    for entity in scene.entities:
        assert_allclose(entity.get_links_vel(), 0.0, atol=0.03)

    # The box should stay at its initial position, resting on the ground plane of each environment
    box_pos = tensor_to_array(box.get_pos())
    assert_allclose(box_pos[..., :2], 0.0, atol=2e-3)
    assert_allclose(box_pos[..., 2] - PLANES_HEIGHT, BOX_HALFHEIGHT, atol=2e-3)

    # The box, and both robots should be laying on top of each other
    robot_1_aabb = tensor_to_array(robot_1.get_AABB())
    robot_2_aabb = tensor_to_array(robot_2.get_AABB())
    assert (robot_1_aabb[..., 0, :2] > -0.4).all() and (robot_2_aabb[..., 0, :2] > -0.4).all()
    assert (robot_1_aabb[..., 0, :2] < 0.4).all() and (robot_2_aabb[..., 0, :2] < 0.4).all()
    assert (robot_1_aabb[..., 1, 2] - PLANES_HEIGHT > 2 * BOX_HALFHEIGHT).all()
    assert (robot_2_aabb[..., 1, 2] > robot_1_aabb[..., 1, 2] + 0.05).all()


@pytest.mark.required
@pytest.mark.parametrize("model_name", ["scaled_mjcf_equalities"])
@pytest.mark.parametrize("n_envs, is_batched", [(0, False), (2, True)])
def test_sap_equality_constraints(show_viewer, xml_path, n_envs, is_batched, tol):
    DT = 1e-2
    GRAVITY = 9.81
    SCALE = 2.0
    COEFFICIENTS = (0.2, 0.4, -0.3, 0.2, -0.1)
    DRIVER_POSITION = 0.5
    DRIVER_VELOCITY = 0.4
    FOLLOWER_POSITION = sum([coefficient * DRIVER_POSITION**degree for degree, coefficient in enumerate(COEFFICIENTS)])
    DERIVATIVE = sum(
        [degree * coefficient * DRIVER_POSITION ** (degree - 1) for degree, coefficient in enumerate(COEFFICIENTS)]
    )
    FOLLOWER_VELOCITY = DRIVER_VELOCITY * DERIVATIVE
    TARGET_POSITION = 0.25
    UNRELATED_POSITION = 1.0
    MAX_RESIDUAL_RATIO = 1e-3
    # Half extents of the welded box and of the bar, whose centers lie that far from the point their anchor holds
    WELDED_HALF_SIZE = 0.05 * SCALE
    BAR_HALF_SIZE = (0.1 * SCALE, 0.02 * SCALE)
    BALL_RADIUS = 0.03 * SCALE
    CUBE_HALF_SIZE = 0.03 * SCALE
    GROUND_HEIGHT = -1.0

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            batch_joints_info=is_batched,
            batch_dofs_info=is_batched,
        ),
        coupler_options=gs.options.SAPCouplerOptions(),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.15, -0.75, 4.0),
            camera_lookat=(0.15, -0.75, 0.0),
            camera_up=(0.0, 1.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    ground = scene.add_entity(
        gs.morphs.Plane(
            pos=(0.0, 0.0, GROUND_HEIGHT),
        ),
    )
    entity = scene.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
            scale=SCALE,
        ),
    )
    scene.build(n_envs=n_envs)

    # Driver and follower joints of each pair, with the scale of their coordinates
    joints_pairs = []
    for driver_type, follower_type in (("hinge", "hinge"), ("slide", "slide"), ("slide", "hinge"), ("hinge", "slide")):
        driver_joint = entity.get_joint(f"{driver_type}_{follower_type}_driver")
        follower_joint = entity.get_joint(f"{driver_type}_{follower_type}_follower")
        driver_scale = SCALE if driver_type == "slide" else 1.0
        follower_scale = SCALE if follower_type == "slide" else 1.0
        joints_pairs.append((driver_joint, follower_joint, driver_scale, follower_scale))
    (i_target_q,) = entity.get_joint("target").qs_idx_local
    (i_unrelated_q,) = entity.get_joint("unrelated").qs_idx_local
    # The coordinates and the dofs of the joints of the joint equalities
    joints = [
        *[joint for joint_pair in joints_pairs for joint in joint_pair[:2]],
        entity.get_joint("target"),
        entity.get_joint("unrelated"),
    ]
    joints_qs_idx = [joint.qs_idx_local[0] for joint in joints]
    joints_dofs_idx = [joint.dofs_idx_local[0] for joint in joints]
    welded, bar, ball, cube = [entity.get_link(name) for name in ("welded", "bar", "ball", "cube")]

    # A velocity tangent to the polynomial triggers no constraint impulse
    qpos = entity.get_qpos()
    dofs_vel = entity.get_dofs_velocity()
    for driver_joint, follower_joint, driver_scale, follower_scale in joints_pairs:
        qpos[..., driver_joint.qs_idx_local[0]] = DRIVER_POSITION * driver_scale
        qpos[..., follower_joint.qs_idx_local[0]] = FOLLOWER_POSITION * follower_scale
        dofs_vel[..., driver_joint.dofs_idx_local[0]] = DRIVER_VELOCITY * driver_scale
        dofs_vel[..., follower_joint.dofs_idx_local[0]] = FOLLOWER_VELOCITY * follower_scale
    qpos[..., i_target_q] = TARGET_POSITION * SCALE
    qpos[..., i_unrelated_q] = UNRELATED_POSITION * SCALE
    entity.set_qpos(qpos)
    # In the last environment alone, the ball moves into its anchor and the cube into the ground, to which welds added
    # after the build hold them
    welded_envs_idx = [n_envs - 1] if is_batched else None
    entity.set_qpos(
        (1.5 * BALL_RADIUS, GROUND_HEIGHT + 0.5 * CUBE_HALF_SIZE),
        [entity.get_joint(name).qs_idx_local[2] for name in ("ball_free", "cube_free")],
        envs_idx=welded_envs_idx,
    )
    entity.set_dofs_velocity(dofs_vel)
    for anchor_link, link in ((entity.get_link("drop_anchor"), ball), (ground.base_link, cube)):
        scene.rigid_solver.add_weld_constraint(anchor_link.idx, link.idx, envs_idx=welded_envs_idx)
    scene.step()
    qpos_expected = qpos[..., joints_qs_idx] + dofs_vel[..., joints_dofs_idx] * DT
    assert_allclose(entity.get_qpos()[..., joints_qs_idx], qpos_expected, tol=tol)

    # Starting from rest, the points held by an equality coupling two links move by the share of the regularization of
    # what gravity alone gives them in a step. They are checked in this step, where no equality starts violated: in
    # single precision, the solve of the next one, which pulls the target joint by half a meter, resolves the light
    # bodies only to the precision of that impulse. The weld also keeps the box from turning about its anchor, which
    # holds it off its center, while the connect lets the bar swing about its end at the angular acceleration of gravity
    # about that point, m g r / (I + m r^2), I the inertia of the bar about its center, in which the mass cancels out.
    free_fall_vel = GRAVITY * DT
    assert_allclose(welded.get_vel(), 0.0, atol=MAX_RESIDUAL_RATIO * free_fall_vel)
    welded_swing = GRAVITY * WELDED_HALF_SIZE / (2.0 * WELDED_HALF_SIZE**2 / 3.0 + WELDED_HALF_SIZE**2)
    assert_allclose(welded.get_ang(), 0.0, atol=MAX_RESIDUAL_RATIO * welded_swing * DT)
    bar_end_offset = torch.tensor((-BAR_HALF_SIZE[0], 0.0, 0.0), dtype=gs.tc_float, device=gs.device)
    bar_end_vel = bar.get_vel() + torch.linalg.cross(bar.get_ang(), bar_end_offset.expand_as(bar.get_ang()))
    assert_allclose(bar_end_vel, 0.0, atol=MAX_RESIDUAL_RATIO * free_fall_vel)
    bar_swing = (
        GRAVITY * BAR_HALF_SIZE[0] / ((BAR_HALF_SIZE[0] ** 2 + BAR_HALF_SIZE[1] ** 2) / 3.0 + BAR_HALF_SIZE[0] ** 2)
    )
    assert_allclose(bar.get_ang()[..., 1], bar_swing * DT, tol=MAX_RESIDUAL_RATIO)

    # The welds hold the ball inside its anchor and the cube inside the ground, their contacts dropped, while in the
    # other environments, which hold no weld, both fall freely.
    for link in (ball, cube):
        link_vel = np.atleast_2d(tensor_to_array(link.get_vel()))
        assert_allclose(link_vel[-1], 0.0, atol=MAX_RESIDUAL_RATIO * free_fall_vel)
        assert_allclose(link_vel[:-1], (0.0, 0.0, -free_fall_vel), tol=tol)

    # From rest, the solve leaves the share R / (R + J M^-1 J^T) of the linearized residual, which the regularization R
    # keeps below MAX_RESIDUAL_RATIO. Every driver at its reference pose checks the Jacobian at poly(0) = a0 and
    # poly'(0) = a1, and the target joint, which has no second joint, is pulled to a0.
    for driver_joint, follower_joint, _, _ in joints_pairs:
        qpos[..., driver_joint.qs_idx_local[0]] = 0.0
        qpos[..., follower_joint.qs_idx_local[0]] = 0.0
    qpos[..., i_target_q] = 0.0
    entity.set_qpos(qpos)
    mass_mat = entity.get_mass_mat()
    scene.step()

    qpos_after = entity.get_qpos()
    for driver_joint, follower_joint, driver_scale, follower_scale in joints_pairs:
        (i_driver_q,) = driver_joint.qs_idx_local
        (i_follower_q,) = follower_joint.qs_idx_local
        (i_driver_d,) = driver_joint.dofs_idx_local
        (i_follower_d,) = follower_joint.dofs_idx_local
        driver_displacement = (qpos_after[..., i_driver_q] - qpos[..., i_driver_q]) / driver_scale
        expected_follower_position = COEFFICIENTS[0] + COEFFICIENTS[1] * driver_displacement
        assert_allclose(
            qpos_after[..., i_follower_q] / follower_scale,
            expected_follower_position,
            atol=MAX_RESIDUAL_RATIO * COEFFICIENTS[0],
        )

        # Each joint has its own root link, so its generalized impulse is M_ii * delta_q / dt. The two impulses have the
        # ratio -poly'(driver), including the scaling of the coordinates.
        driver_impulse = (
            mass_mat[..., i_driver_d, i_driver_d] * (qpos_after[..., i_driver_q] - qpos[..., i_driver_q]) / DT
        )
        follower_impulse = (
            mass_mat[..., i_follower_d, i_follower_d] * (qpos_after[..., i_follower_q] - qpos[..., i_follower_q]) / DT
        )
        assert_allclose(driver_impulse, -COEFFICIENTS[1] * follower_scale / driver_scale * follower_impulse, tol=tol)

    assert_allclose(qpos_after[..., i_target_q] / SCALE, TARGET_POSITION, atol=MAX_RESIDUAL_RATIO * TARGET_POSITION)
    assert_allclose(qpos_after[..., i_unrelated_q] / SCALE, UNRELATED_POSITION, tol=tol)

    # The solve leaves the light bar a velocity error, in the norm of its kinetic energy, of at most its convergence
    # tolerance (MAX_RESIDUAL_RATIO at most by default) times its momentum, which exceeds its impulses, even next to the
    # large corrections of the target pull and of the welds. Its rotation about its center of mass holds over a quarter
    # of the kinetic energy of the bar swinging about its end, so the swing is off by twice that at most.
    assert_allclose(bar.get_ang()[..., 1], bar_swing * DT, rtol=2.0 * MAX_RESIDUAL_RATIO)


@pytest.mark.required
@pytest.mark.parametrize("model_name", ["box_on_masked_stick"])
def test_sap_rigid_floor_contact(xml_path, show_viewer):
    SLAB_SIZE = (0.4, 0.4, 0.2)
    CUBE_SIZE = (0.1, 0.1, 0.1)
    RHO = 1000.0
    GRAVITY = 9.81
    DT = 1 / 60
    SUBSTEPS = 2
    SAP_TAUD = 0.1
    SAP_BETA = 0.125
    # Stiffness of each contact of the vertex floor
    VERT_STIFFNESS = 1e6
    FRICTION_MU = 0.5
    STICTION_TOLERANCE = 1e-4

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            substeps=SUBSTEPS,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        coupler_options=gs.options.SAPCouplerOptions(
            sap_taud=SAP_TAUD,
            sap_beta=SAP_BETA,
            stiction_tolerance=STICTION_TOLERANCE,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, -2.0, 1.0),
            camera_lookat=(0.0, 0.2, 0.1),
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    # A slab in the first environment and a small cube in the second, each starting slightly sunk into the ground. The
    # second environment keeps the slab where it was last placed, sunk deep into the ground, which it must not touch.
    variants = scene.add_entity(
        morph=(
            gs.morphs.Box(
                size=SLAB_SIZE,
                pos=(0.0, 0.0, 0.5 * SLAB_SIZE[2] - 0.002),
            ),
            gs.morphs.Box(
                size=CUBE_SIZE,
                pos=(0.0, 0.0, 0.5 * CUBE_SIZE[2] - 0.002),
            ),
        ),
        material=gs.materials.Rigid(
            rho=RHO,
        ),
    )
    # A small cube dropped from a few centimeters
    dropped_cube = scene.add_entity(
        morph=gs.morphs.Box(
            size=CUBE_SIZE,
            pos=(0.6, 0.0, 0.5 * CUBE_SIZE[2] + 0.048),
        ),
        material=gs.materials.Rigid(
            rho=RHO,
        ),
    )
    # A small cube released on one of its edges, tilted by 20 degrees
    tilted_cube = scene.add_entity(
        morph=gs.morphs.Box(
            size=CUBE_SIZE,
            pos=(-0.6, 0.0, 0.5 * CUBE_SIZE[2] * (np.cos(np.radians(20.0)) + np.sin(np.radians(20.0)))),
            euler=(0.0, 20.0, 0.0),
        ),
        material=gs.materials.Rigid(
            rho=RHO,
        ),
    )
    # A small cube whose faces are split into 4 triangles, with 9 vertices on its bottom face instead of 4
    cube_mesh = trimesh.creation.box(CUBE_SIZE)
    refined_cube_mesh = cube_mesh.subdivide()
    refined_cube = scene.add_entity(
        morph=gs.morphs.MeshSet(
            files=(refined_cube_mesh,),
            pos=(0.0, -0.6, 0.5 * CUBE_SIZE[2]),
            decimate=False,
            convexify=False,
        ),
        material=gs.materials.Rigid(
            rho=RHO,
        ),
    )
    # A slab pushed sideways by half the force that would make it slide
    pushed_slab = scene.add_entity(
        morph=gs.morphs.Box(
            size=SLAB_SIZE,
            pos=(0.0, 0.8, 0.5 * SLAB_SIZE[2]),
        ),
        material=gs.materials.Rigid(
            rho=RHO,
            coup_friction=FRICTION_MU,
        ),
    )
    # A cube resting flat on the ground, a stick hanging below it whose collision mask leaves out the ground
    masked_stick_cube = scene.add_entity(
        morph=gs.morphs.MJCF(
            file=xml_path,
            pos=(1.5, 1.5, 0.5 * CUBE_SIZE[2]),
        ),
        material=gs.materials.Rigid(
            rho=RHO,
        ),
    )
    scene.build(n_envs=2)

    push_force = 0.5 * FRICTION_MU * RHO * np.prod(SLAB_SIZE) * GRAVITY
    for _ in range(100):
        pushed_slab.control_dofs_force(push_force, dofs_idx_local=0)
        scene.step()

    # Each environment rests still on its own variant, and the other cubes rest still, flat on the ground
    for entity in (variants, dropped_cube, tilted_cube, refined_cube, masked_stick_cube):
        assert_allclose(entity.get_vel(), 0.0, atol=1e-5)
        assert_allclose(entity.get_ang(), 0.0, atol=1e-4)
        assert_allclose(entity.get_quat()[..., 1:3], 0.0, atol=1e-3)

    # The pushed slab sticks, creeping at most at the stiction tolerance
    assert (torch.linalg.norm(pushed_slab.get_vel(), dim=-1) < STICTION_TOLERANCE).all()

    # The stick passes through the ground, the cube resting on its own bottom face
    assert_allclose(masked_stick_cube.get_pos()[..., 2], 0.5 * CUBE_SIZE[2], atol=1e-3)

    # The contacts of a body at rest form one patch, regularized as one contact whatever their number. Each contact of
    # stiffness k takes the regularization max(beta^2 / (4 pi^2) * |W| / 3 * K / k, 1 / (dt * k * (dt + taud))), from the
    # Delassus operator W = I / m + [r]x I^-1 [r]x^T of the contact at r from the center of mass and the stiffness K of
    # the patch, the near-rigid one for light bodies and the compliant one for heavy ones. At rest, each contact carries
    # the impulse vn_hat / Rn, vn_hat = depth / (dt + taud), and together they hold the weight. The floor holds a box
    # on the vertices of its bottom face, all of stiffness VERT_STIFFNESS.
    substep_dt = DT / SUBSTEPS
    rest_depths = []
    for size, mesh in (
        (SLAB_SIZE, trimesh.creation.box(SLAB_SIZE)),
        (CUBE_SIZE, cube_mesh),
        (CUBE_SIZE, refined_cube_mesh),
    ):
        mass = RHO * np.prod(size)
        inertia = np.diag(mass / 12.0 * (np.sum(np.square(size)) - np.square(size)))
        arms = mesh.vertices[np.isclose(mesh.vertices[:, 2], -0.5 * size[2])]
        arms_cross = np.cross(arms[:, None], np.eye(3))
        delassus = np.eye(3) / mass + arms_cross @ np.linalg.inv(inertia) @ arms_cross.transpose(0, 2, 1)
        near_rigid_regularizations = SAP_BETA**2 / (4.0 * np.pi**2) * np.linalg.norm(delassus, axis=(1, 2)) / 3.0
        regularizations = np.maximum(
            near_rigid_regularizations * len(arms), 1.0 / (substep_dt * VERT_STIFFNESS * (substep_dt + SAP_TAUD))
        )
        rest_depths.append(mass * GRAVITY * substep_dt * (substep_dt + SAP_TAUD) / np.sum(1.0 / regularizations))
    rest_depths = torch.tensor(rest_depths, dtype=gs.tc_float, device=gs.device)
    rest_heights = 0.5 * torch.tensor((SLAB_SIZE[2], CUBE_SIZE[2]), dtype=gs.tc_float, device=gs.device)
    for entity, entity_rest_heights, entity_rest_depths in (
        (variants, rest_heights, rest_depths[:2]),
        (dropped_cube, rest_heights[1], rest_depths[1]),
        (tilted_cube, rest_heights[1], rest_depths[1]),
        (refined_cube, rest_heights[1], rest_depths[2]),
    ):
        # A few roundings of the height of a body in single precision take a share of its depth
        entity_depths = entity_rest_heights - entity.get_pos()[..., 2]
        assert_allclose(entity_depths, entity_rest_depths, rtol=5e-3)


@pytest.mark.required
@pytest.mark.parametrize("model_name", ["long_chain"])
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_sap_long_kinematic_chain(xml_path, show_viewer):
    CHAIN_HALF_HEIGHT = 0.015

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1 / 60,
            substeps=2,
        ),
        coupler_options=gs.options.SAPCouplerOptions(),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.7, -1.0, 0.6),
            camera_lookat=(0.7, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    chain = scene.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
            pos=(0.0, 0.0, CHAIN_HALF_HEIGHT),
        ),
    )
    scene.build(n_envs=2)

    for _ in range(40):
        scene.step()

    # The chain of 100 dofs lying flat on the ground rests still, every link slightly sunk into it
    assert_allclose(chain.get_dofs_velocity(), 0.0, atol=1e-4)
    chain_depths = CHAIN_HALF_HEIGHT - chain.get_links_pos()[..., 2]
    assert ((chain_depths > 0.0) & (chain_depths < 1e-3)).all()


@pytest.mark.required("sparse")
@pytest.mark.parametrize("enable_lagged_friction", [False, True])
def test_sap_fem_vs_robot(enable_lagged_friction, show_viewer):
    PLANE_HEIGHT = 0.1
    SPHERE_RADIUS = 0.2

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1 / 60,
            substeps=2,
        ),
        fem_options=gs.options.FEMOptions(
            use_implicit_solver=True,
        ),
        # Rigid-FEM contact without FEM self-contact, which no other test covers
        coupler_options=gs.options.SAPCouplerOptions(
            enable_lagged_friction=enable_lagged_friction,
            enable_fem_self_collision=False,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, 1.5, 1.2),
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    scene.add_entity(
        gs.morphs.Plane(
            pos=(0.0, 0.0, PLANE_HEIGHT),
        ),
    )
    sphere = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=SPHERE_RADIUS,
            pos=(0.0, 0.0, PLANE_HEIGHT + SPHERE_RADIUS),
        ),
        material=gs.materials.FEM.Elastic(
            E=1e5,
            nu=0.4,
            model="linear_corotated",
        ),
    )
    robot = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/cross.xml",
            pos=(0.0, 0.0, PLANE_HEIGHT + 2 * SPHERE_RADIUS + 0.04),
            scale=0.5,
        ),
    )
    scene.build()

    # Run the simulation
    for _ in range(50):
        scene.step()

    # Check that the sphere did not move, and is slightly squished on top of the ground plane
    sphere_verts_pos = sphere.get_verts_pos()
    center = sphere_verts_pos.mean(axis=0)
    assert_allclose(center[:2], 0.0, tol=0.01)
    assert center[2] < PLANE_HEIGHT + SPHERE_RADIUS - 0.02
    # FIXME: The SAP solve stops before converging on resting contacts, so the sphere sinks into the ground and
    # oscillates. The bound covers that error until the solve converges.
    assert_allclose(sphere_verts_pos[..., 2].min(), PLANE_HEIGHT, atol=2e-3)

    # Check that the ant is laying on top of the sphere
    robot_pos = robot.get_pos()
    assert_allclose(robot_pos[:2], 0.0, tol=0.03)
    assert robot_pos[2] > (PLANE_HEIGHT + 2 * SPHERE_RADIUS + 0.04) - 0.05

    # Check that the legs of the ants are resting on the sphere
    assert_allclose(robot.get_qpos()[-4:].abs(), 1.0, tol=0.1)


@pytest.mark.required("sparse")
@pytest.mark.parametrize("integrator", [gs.integrator.Euler, gs.integrator.implicitfast])
def test_sap_coupler_implicit_damping(integrator, show_viewer):
    DT = 0.01
    N_STEPS = 10
    SPHERE_RADIUS = 0.1
    SAP_RTOL = 1e-10

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            substeps=1,
            gravity=(0.0, 0.0, 0.0),
        ),
        rigid_options=gs.options.RigidOptions(
            integrator=integrator,
        ),
        fem_options=gs.options.FEMOptions(
            use_implicit_solver=True,
        ),
        coupler_options=gs.options.SAPCouplerOptions(
            sap_convergence_rtol=SAP_RTOL,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, 1.5, 1.0),
            camera_lookat=(0.5, 0.0, 0.3),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    # A resting FEM sphere keeps the SAP solve running, which the damped cube floating away from it goes through
    scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=SPHERE_RADIUS,
            pos=(0.0, 0.0, 0.9 * SPHERE_RADIUS),
        ),
        material=gs.materials.FEM.Elastic(),
    )
    cube = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(1.0, 0.0, 0.5),
        ),
    )
    scene.build()

    dofs_damping = [2.0, 5.0, 10.0, 0.0, 0.0, 0.05]
    cube.set_dofs_damping(dofs_damping)
    vel = np.array([0.5, -0.5, 0.5, 0.0, 0.0, 5.0])
    cube.set_dofs_velocity(vel)
    mass_diag = np.diag(tensor_to_array(cube.get_mass_mat()))
    for _ in range(N_STEPS):
        scene.step()
        # The implicit damping of a free cube spinning about a principal axis decouples its dofs: (M + hD) v' = M v
        vel_prev, vel = vel, vel * mass_diag / (mass_diag + DT * np.array(dofs_damping))
    # Each SAP solve leaves the velocities within its relative tolerance of the velocities of the scene, which the
    # spinning cube dominates, an error the steps add up. Single precision stops that solve at its round-off.
    tol = N_STEPS * SAP_RTOL * np.abs(vel).max() if gs.np_float == np.float64 else 2e-7
    assert_allclose(cube.get_dofs_velocity(), vel, tol=tol)
    # The acceleration of the step is the change of velocity it made, each velocity within the tolerance above
    assert_allclose(cube.get_dofs_acc(), (vel - vel_prev) / DT, atol=2.0 * tol / DT)
