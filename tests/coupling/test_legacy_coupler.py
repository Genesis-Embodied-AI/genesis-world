import pytest

import genesis as gs
from genesis.utils.misc import tensor_to_array

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.required
@pytest.mark.parametrize("substeps", [1, 10])
def test_rigid_mpm_legacy_coupling(substeps, tol, show_viewer):
    # This test is aimining at two things:
    # 1) When substep = 1, the rigid object should be affected by the MPM particles
    # 2) Regardless of substeps, as far as the substep dt is the same, they should give consistent results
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

    obj_sand = scene.add_entity(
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

    # Check that the sand moved the box along the negative Y direction
    pos = obj_rigid.get_pos()
    assert (pos[..., 1] + 0.25 < 0.0).all()

    # Resetting one environment leaves the other one as it was
    sand_pos = obj_sand.get_particles_pos()
    scene.reset(envs_idx=[1])
    assert_equal(obj_rigid.get_pos()[0], pos[0])
    assert_equal(obj_sand.get_particles_pos()[0], sand_pos[0])

    # A rollout after a reset starts free of the coupling wrench the previous one left
    for i in range(horizon):
        scene.step()
    assert_allclose(obj_rigid.get_pos()[1], pos[1], tol=tol)


@pytest.mark.required
@pytest.mark.parametrize(
    "liquid_material_type",
    [
        gs.materials.SPH.Liquid,
        pytest.param(
            gs.materials.PBD.Liquid,
            marks=pytest.mark.xfail(
                reason="PBD particles each take the whole momentum their MPM cell loses, and weigh their density."
            ),
        ),
    ],
)
def test_mpm_particle_momentum_exchange(liquid_material_type, tol, show_viewer):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-4,
        ),
        mpm_options=gs.options.MPMOptions(
            lower_bound=(-0.15, -0.1, 0.0),
            upper_bound=(0.15, 0.1, 0.2),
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
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.06, 0.06, 0.06),
            pos=(0.0, 0.0, 0.1),
        ),
        material=liquid_material_type(),
    )
    scene.build(n_envs=2)

    cube.set_velocity((1.0, 0.0, 0.0), envs_idx=0)
    cube.set_velocity((-1.0, 0.0, 0.0), envs_idx=1)
    momentum_init = cube.get_mass() * cube.get_particles_vel()[..., 0].mean(dim=-1)
    scene.step()

    # The cube moving through a liquid at rest slows down, and the liquid takes the momentum it loses. The opposite
    # velocities of the two environments check that each exchanges momentum with its own particles.
    cube_vel = cube.get_particles_vel()[..., 0].mean(dim=-1)
    liquid_vel = liquid.get_particles_vel()[..., 0].mean(dim=-1)
    momentum = cube.get_mass() * cube_vel + liquid.get_mass() * liquid_vel
    assert (cube_vel.abs() < 0.9).all()
    assert_allclose(momentum, momentum_init, tol=tol)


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
    while emitter.next_particle <= emitter.max_particles // 2:
        emitter.emit(droplet_shape="omni", droplet_size=10.0 * particle_size)
    box_pos = box.get_particles_pos()
    emitter.emit(droplet_shape="omni", droplet_size=20.0 * particle_size)
    assert_equal(box.get_particles_pos(), box_pos)

    for droplet_size in (0.0, float("nan"), float("inf")):
        with pytest.raises(gs.GenesisException):
            emitter.emit(droplet_shape="omni", droplet_size=droplet_size)

    for i in range(5):
        emitter.emit(droplet_shape="circle", droplet_size=0.25)
        scene.step()
    scene.step()

    # A reset must drop the partial droplet of the steps before it. Two steps of 0.4 particle size leave 0.8, which
    # would complete a droplet on the first step after the reset, where a fresh emitter needs three (0.4, 0.8, 1.2).
    speed = 0.4 * particle_size / scene.dt
    for _ in range(2):
        emitter.emit(droplet_shape="circle", droplet_size=0.25, speed=speed)
    scene.reset()
    for _ in range(2):
        emitter.emit(droplet_shape="circle", droplet_size=0.25, speed=speed)
        assert emitter.next_particle == 0
    emitter.emit(droplet_shape="circle", droplet_size=0.25, speed=speed)
    assert emitter.next_particle > 0
