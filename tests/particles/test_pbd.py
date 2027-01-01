import numpy as np
import pytest
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu

from ..utils.assertions import assert_allclose


# Note that "session" scope must NOT be used because the material while be altered without copy when building the scene
@pytest.fixture(scope="function")
def pbd_material():
    """Fixture for common FEM material properties"""
    return gs.materials.PBD.Elastic()


@pytest.mark.required
def test_maxvolume(pbd_material, unit_cube_mesh, show_viewer):
    scene = gs.Scene(
        pbd_options=gs.options.PBDOptions(
            particle_size=0.1,
        ),
        show_viewer=show_viewer,
    )

    # Mesh without any maximum-element-volume constraint
    pbd1 = scene.add_entity(
        morph=gs.morphs.MeshSet(
            files=(unit_cube_mesh,),
            nobisect=False,
        ),
        material=pbd_material,
    )

    # Mesh with maximum element volume limited to 0.001
    pbd2 = scene.add_entity(
        morph=gs.morphs.MeshSet(
            files=(unit_cube_mesh,),
            nobisect=False,
            maxvolume=0.001,
        ),
        material=pbd_material,
    )

    assert pbd1.n_elems < pbd2.n_elems, (
        f"Mesh with maxvolume=0.001 generated {pbd2.n_elems} elements; "
        f"expected more than {pbd1.n_elems} elements without a volume limit."
    )


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_get_mass(n_envs, show_viewer, tol):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=4e-3,
            substeps=10,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/cloth.obj",
            pos=(0, 0, 0.5),
            scale=1.0,
        ),
        material=gs.materials.PBD.Cloth(),
    )
    scene.build(n_envs=n_envs)

    mass = cloth.get_mass()
    expected_n = max(n_envs, 1)
    assert mass.shape == (expected_n,), f"Expected shape ({expected_n},), got {mass.shape}"
    assert (mass > 0).all(), f"Expected positive mass, got {mass}"


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("material_type", [gs.materials.PBD.Cloth])
@pytest.mark.parametrize("backend", [gs.gpu])
def test_cloth_attach_fixed_point(n_envs, material_type, show_viewer, tol):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=4e-3,
            substeps=10,
        ),
        show_viewer=show_viewer,
    )
    plane = scene.add_entity(
        gs.morphs.Plane(),
    )
    cloth_1 = scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/cloth.obj",
            pos=(0, 2.0, 0.5),
            scale=1.0,
        ),
        material=material_type(),
        surface=gs.surfaces.Default(
            color=(1.0, 1.0, 0.2, 1.0),
        ),
    )
    cloth_2 = scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/cloth.obj",
            pos=(0, 0, 0.1),
            scale=2.0,
        ),
        material=material_type(),
        surface=gs.surfaces.Default(
            color=(1.0, 1.0, 0.2, 1.0),
        ),
    )
    scene.build(n_envs=n_envs)

    # Make sure that 'get_position', 'get_velocity' is working
    for cloth in (cloth_1, cloth_2):
        init_com = torch.tensor([2.0, 0.0, 1.0])
        cloth.set_position(init_com)
        poss = cloth.get_particles_pos().clone()
        assert_allclose(poss.mean(dim=-2), init_com, tol=1e-2)
        poss += torch.tensor([0.5, -1.0, -0.5], device=gs.device)
        vels = torch.rand_like(poss)
        cloth.set_velocity(vels)
        cloth.set_position(poss)
        assert_allclose(cloth.get_particles_vel(), 0.0, tol=tol)
        cloth.set_velocity(vels)
        assert_allclose(cloth.get_particles_pos(), poss, tol=tol)
        assert_allclose(cloth.get_particles_vel(), vels, tol=tol)
    scene.reset()

    # Simulate for a while
    for _ in range(40):
        scene.step()

    # Make sure that the cloth is landing perfectly vertically and laying on the ground without moving
    poss = cloth_2.get_particles_pos()
    assert_allclose(poss[..., :2], cloth_2._mesh.verts[..., :2], tol=tol)
    assert_allclose(poss[..., 2], cloth_2._particle_size / 2, tol=tol)
    vels = cloth_2.get_particles_vel()
    assert_allclose(vels, 0.0, tol=tol)

    # Attach top-left corner and simulate for a while
    particle_idx = cloth_2.find_closest_particle((-1, -1, 0))
    particle_pos_ref = (-0.5, -0.5, 0.05)
    cloth_2.set_particles_pos(particle_pos_ref, particle_idx)
    cloth_2.fix_particles(particle_idx)
    for i in range(60):
        scene.step()

    # Make sure that the corner is at the target position, some points are still on the ground, and none are moving
    poss = cloth_2.get_particles_pos()
    if scene.n_envs > 0:
        particle_pos = poss[torch.arange(scene.n_envs), particle_idx]
    else:
        particle_pos = poss[particle_idx]
    assert_allclose(particle_pos, particle_pos_ref, tol=tol)
    assert_allclose(poss[..., 2].min(dim=-1).values, cloth_2._particle_size / 2, tol=tol)
    vels = cloth_2.get_particles_vel()
    assert_allclose(vels[..., 2].mean(dim=-1), 0.0, tol=1e-3)

    # Release cloth
    cloth_2.release_particles(particle_idx)
    for i in range(30):
        scene.step()

    # Make sure that the cloth is laying on the ground without moving
    poss = cloth_2.get_particles_pos()
    assert_allclose(poss[..., 2], cloth_2._particle_size / 2, tol=tol)
    assert -0.6 < poss[..., :1].min() and poss[..., :1].max() < 0.6
    vels = cloth_2.get_particles_vel()
    assert_allclose(vels[..., 2].mean(dim=-1), 0.0, tol=tol)


@pytest.mark.required
def test_cloth_attach_rigid_link(show_viewer):
    particle_size = 0.01
    box_height = 2.25

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=2e-2,
            substeps=10,
            gravity=(0.0, 0.0, 0.0),
        ),
        pbd_options=gs.options.PBDOptions(
            particle_size=particle_size,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.5, 2.0, 4.0),
            camera_lookat=(-1.0, -1.0, 1.0),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
        material=gs.materials.Rigid(
            needs_coup=True,
            coup_friction=0.0,
        ),
    )

    box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.25, 0.25, 0.25),
            pos=(0.25, 0.25, box_height),
        ),
        material=gs.materials.Rigid(
            needs_coup=True,
            coup_friction=0.0,
        ),
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/cloth.obj",
            pos=(0.25, 0.25, box_height + 0.125 + particle_size),
            scale=0.5,
        ),
        material=gs.materials.PBD.Cloth(),
        surface=gs.surfaces.Default(
            color=(0.2, 0.4, 0.8, 1.0),
        ),
    )
    arm = scene.add_entity(
        gs.morphs.URDF(
            file="urdf/simple/two_link_arm.urdf",
            pos=(-2.0, -2.0, 2.0),
            fixed=True,
        ),
    )
    arm_particle = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.02, 0.02, 0.02),
            pos=(-2.0, -2.0, 3.0),
        ),
        material=gs.materials.PBD.Particle(
            sampler="regular",
        ),
    )
    scene.build(n_envs=2)

    # Particles attached right after a setter moved the link keep their offset to its new pose
    box.set_pos((0.25, 0.25, box_height + 0.5))
    particles_idx = [0, 1, 2, 3, 4, 5, 6, 7]
    box_link_idx = box.links[0].idx
    cloth.fix_particles_to_link(box_link_idx, particles_idx_local=particles_idx)

    arm_tip = arm.get_link("arm2")
    arm_particle.fix_particles_to_link(arm_tip.idx)
    arm_local_pos = gu.inv_transform_by_trans_quat(
        arm_particle.get_particles_pos(), arm_tip.get_pos()[:, None], arm_tip.get_quat()[:, None]
    )

    # leftward velocity for both envs on base linear DOFs [3,4,5]
    vel = np.array([[-0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float32)
    box.set_dofs_velocity(vel, dofs_idx_local=[0, 1, 2])
    arm.set_dofs_velocity((2.0, 2.0))

    cloth_pos0 = cloth.get_particles_pos()[:, particles_idx]
    link_pos0 = box.links[0].get_pos()

    for _ in range(20):
        scene.step()

    # While the articulated arm spins, the attached particle tracks the link target without trailing
    arm_target_pos = gu.transform_by_trans_quat(arm_local_pos, arm_tip.get_pos()[:, None], arm_tip.get_quat()[:, None])
    assert_allclose(arm_particle.get_particles_pos(), arm_target_pos, atol=5e-4)

    # wait for the box to stop
    box.set_dofs_velocity(np.zeros_like(vel), dofs_idx_local=[0, 1, 2])
    for _ in range(10):
        scene.step()

    # Check that the attached particles followed the link displacement per env
    cloth_pos1 = cloth.get_particles_pos()[:, particles_idx]
    link_pos1 = box.links[0].get_pos()
    assert_allclose((cloth_pos1 - cloth_pos0).movedim(0, -2), link_pos1 - link_pos0, atol=2e-5)

    # Release cloth and restore box's speed
    box.set_dofs_velocity(vel, dofs_idx_local=[0, 1, 2])
    cloth.release_particles(particles_idx)
    for _ in range(15):
        scene.step()

    # Make sure that the cloth is laying on the ground without moving
    cloth_pos2 = cloth.get_particles_pos()[:, particles_idx]
    link_pos2 = box.links[0].get_pos()
    link_disp = link_pos2 - link_pos1
    cloth_disp = cloth_pos2 - cloth_pos1
    assert ((cloth_disp.movedim(0, -2) - link_disp).norm(dim=-1) > 0.2).all()


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_particles_fix_and_release_without_rigid(n_envs, show_viewer, tol):
    DT = 0.01
    N_STEPS = 10
    GRAVITY = 9.81

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, -1.0, 1.0),
            camera_lookat=(0.0, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
    )
    particles = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.02, 0.02, 0.02),
            pos=(0.0, 0.0, 0.8),
        ),
        material=gs.materials.PBD.Particle(
            sampler="regular",
        ),
    )
    scene.build(n_envs=n_envs)

    init_pos = particles.get_particles_pos()
    particles.fix_particles()
    for _ in range(N_STEPS):
        scene.step()
    assert_allclose(particles.get_particles_pos(), init_pos, tol=tol)

    with pytest.raises(gs.GenesisException, match="active rigid solver"):
        particles.fix_particles_to_link(0)

    particles.release_particles()
    for _ in range(N_STEPS):
        scene.step()
    fall = 0.5 * GRAVITY * DT**2 * N_STEPS * (N_STEPS + 1)
    assert_allclose(particles.get_particles_pos() - init_pos, (0.0, 0.0, -fall), tol=tol)


@pytest.mark.required
def test_force_fields(show_viewer, tol):
    DT, SUBSTEPS, N_STEPS = 1e-2, 2, 10
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            substeps=SUBSTEPS,
            gravity=(0.0, 0.0, 0.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, 0.5, 1.0),
            camera_lookat=(0.0, 0.5, 0.5),
        ),
        show_viewer=show_viewer,
    )
    particles = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.05, 0.05, 0.05),
            pos=(0.0, 0.0, 0.5),
        ),
        material=gs.materials.PBD.Particle(),
    )
    particles_vortex = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.05, 0.05, 0.05),
            pos=(0.0, 1.0, 0.5),
        ),
        material=gs.materials.PBD.Particle(),
    )

    @qd.func
    def acc_growing_with_time(pos, vel, t, i):
        return qd.Vector([t, 0.0, 0.0], dt=gs.qd_float)

    custom = scene.add_force_field(gs.force_fields.Custom(acc_growing_with_time))
    # A vortex about the x-axis through the second box, acting within 0.5m of its axis, far from the first box
    vortex = scene.add_force_field(
        gs.force_fields.Vortex(
            direction=(1.0, 0.0, 0.0),
            center=(0.0, 1.0, 0.5),
            strength_perpendicular=10.0,
            strength_radial=3.0,
            falloff_max=0.5,
        )
    )
    scene.build(n_envs=2)

    # The vortex accelerates the second box in the plane normal to its axis, at the field acceleration of the position
    # of each particle at the start of each substep
    substep_dt = DT / SUBSTEPS
    direction = torch.tensor(vortex.direction, dtype=gs.tc_float, device=gs.device)
    center = torch.tensor(vortex.center, dtype=gs.tc_float, device=gs.device)
    particles_vortex_pos = particles_vortex.get_particles_pos()
    particles_vortex_vel = torch.zeros_like(particles_vortex_pos)
    init_state = scene.get_state()
    scene.step()
    for _ in range(SUBSTEPS):
        relative_pos = particles_vortex_pos - center
        radial_pos = relative_pos - (relative_pos @ direction)[..., None] * direction
        radius = radial_pos.norm(dim=-1, keepdim=True)
        falloff = torch.where(
            radius < vortex.falloff_min, 1.0, 1.0 / (radius - vortex.falloff_min + 1.0) ** vortex.falloff_pow
        )
        perpendicular = torch.cross(direction.expand_as(radial_pos), radial_pos, dim=-1)
        acc = falloff * (vortex.strength_perpendicular * perpendicular - vortex.strength_radial * radial_pos)
        particles_vortex_vel = particles_vortex_vel + substep_dt * acc
        particles_vortex_pos = particles_vortex_pos + substep_dt * particles_vortex_vel
    assert_allclose(particles_vortex.get_particles_vel()[..., 1:], particles_vortex_vel[..., 1:], tol=tol)

    # An environment reset mid-run restarts its clock, which the force fields read, while the other one carries on
    for _ in range(N_STEPS - 1):
        scene.step()
    particles_vel_0 = particles.get_particles_vel()
    # The velocity after n substeps, each reading the time at its start, and n spanning one run then two
    vels_x_ana = [substep_dt**2 * n * (n - 1) / 2 for n in (N_STEPS * SUBSTEPS, 2 * N_STEPS * SUBSTEPS)]
    assert_allclose(particles_vel_0[..., 0], vels_x_ana[0], tol=tol)
    scene.reset(init_state, envs_idx=[1])
    for _ in range(N_STEPS):
        scene.step()
    particles_vel = particles.get_particles_vel()
    assert_allclose(particles_vel[1], particles_vel_0[0], tol=gs.EPS)
    assert_allclose(particles_vel[0, :, 0], vels_x_ana[1], tol=tol)

    # A force field is active once created, and stops accelerating the particles while deactivated
    assert custom.active
    custom.deactivate()
    assert not custom.active
    for _ in range(N_STEPS):
        scene.step()
    assert_allclose(particles.get_particles_vel(), particles_vel, tol=tol)
    custom.activate()
    assert custom.active
    for _ in range(N_STEPS):
        scene.step()
    n_start, n_end = 3 * N_STEPS * SUBSTEPS, 4 * N_STEPS * SUBSTEPS
    vel_x_ana = vels_x_ana[1] + substep_dt**2 * (n_end * (n_end - 1) - n_start * (n_start - 1)) / 2
    assert_allclose(particles.get_particles_vel()[0, :, 0], vel_x_ana, tol=tol)

    # A zero or non-finite direction points nowhere
    for force_field_type in (gs.force_fields.Constant, gs.force_fields.Wind, gs.force_fields.Vortex):
        for direction in ((0.0, 0.0, 0.0), (float("nan"), 0.0, 1.0), (float("inf"), 0.0, 0.0)):
            with pytest.raises(gs.GenesisException):
                force_field_type(direction=direction)
