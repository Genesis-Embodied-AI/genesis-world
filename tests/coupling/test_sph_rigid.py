import numpy as np
import pytest
import torch
import trimesh

import genesis as gs
import genesis.utils.geom as gu
from genesis.utils.misc import qd_to_numpy, qd_to_torch

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.required
def test_liquid_boundary_isolation(boundary_variants, show_viewer, tol):
    PARTICLE_SIZE = 0.02
    SPEED = 0.5
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=PARTICLE_SIZE,
            lower_bound=(-0.1, -0.1, -0.1),
            upper_bound=(0.1, 0.1, 0.2),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.4, -0.4, 0.2),
            camera_lookat=(0.0, 0.0, 0.05),
        ),
        show_viewer=show_viewer,
    )
    # The fourth variant has no active environment from which to read its pose.
    scene.add_entity(
        morph=tuple(
            gs.morphs.MJCF(
                file=model,
            )
            for model in boundary_variants
        ),
    )
    # The attached plane coincides with the domain floor only after applying its parent's translation.
    base = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.08, -0.08, -0.05),
            fixed=True,
            size=(PARTICLE_SIZE,) * 3,
        ),
    )
    floor = scene.add_entity(
        morph=gs.morphs.Plane(
            pos=(0.0, 0.0, -0.05),
        ),
    )
    floor.attach(base, parent_link_name=base.base_link.name)
    drop = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.12),
            size=(PARTICLE_SIZE,) * 3,
        ),
        material=gs.materials.SPH.Liquid(
            surface_tension=0.0,
        ),
    )
    scene.build(n_envs=3)

    # Only the box encloses the initial drop. Only the raised plane stops it at the origin.
    active = drop.get_particles_active()
    assert_equal(active[:, 0], desired=[True, False, True])
    drop.set_particles_pos(poss=(0.0, 0.0, 0.45 * PARTICLE_SIZE))
    drop.set_particles_active(actives=True)
    drop.set_particles_vel(vels=(0.0, 0.0, -SPEED))
    scene.step()
    assert_allclose(drop.get_particles_vel()[:, 0, 2], desired=[-SPEED, -SPEED, 0.0], tol=tol)
    scene.reset()
    assert_equal(drop.get_particles_active(), active)


# On CPU the host reads the state of the liquid through shared memory, which the other backends copy. Without parallel
# environments, the activity of the particles is a single row, which the coupler selects before writing it.
@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_liquid_removal_inside_entities(n_envs):
    PARTICLE_SIZE = 0.02
    BALL_RADIUS = 0.06
    BOX_SIZE = (0.1, 0.1, 0.04)

    scene = gs.Scene(
        sph_options=gs.options.SPHOptions(
            particle_size=PARTICLE_SIZE,
        ),
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.4, 0.3, 0.3),
            pos=(0.0, 0.0, 0.15),
        ),
        material=gs.materials.SPH.Liquid(),
    )
    # The bottom layer rests exactly half a spacing above this floor. Only the ball and tilted box should displace any
    # liquid, even when storing the resting height rounds it down.
    scene.add_entity(
        gs.morphs.Box(
            pos=(0.0, 0.0, -0.5 * PARTICLE_SIZE),
            fixed=True,
            size=(0.4, 0.3, PARTICLE_SIZE),
        ),
    )
    ball = scene.add_entity(
        gs.morphs.Sphere(
            radius=BALL_RADIUS,
            pos=(-0.1, 0.0, 0.15),
        ),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=BOX_SIZE,
            pos=(0.1, 0.0, 0.15),
            euler=(30.0, 0.0, 0.0),
        ),
    )
    scene.build(n_envs=n_envs)

    # The liquid sampled inside the rigid entities, or within half a particle size of their surface where liquid rests
    # against a wall, is removed at build. The ball is a mesh inscribed in its sphere, whose faces lie up to their
    # sagitta inside it, so a particle that close to the inflated sphere may lie on either side of the inflated mesh.
    offset = 0.5 * PARTICLE_SIZE
    (ball_geom,) = ball.geoms
    tris = ball_geom.init_verts[ball_geom.init_faces]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    sagitta = BALL_RADIUS - (np.abs((normals * tris[:, 0]).sum(axis=-1)) / np.linalg.norm(normals, axis=-1)).min()
    particles_pos = liquid.get_particles_pos()
    ball_gaps = (particles_pos - ball.get_pos()[..., None, :]).norm(dim=-1) - (BALL_RADIUS + offset)
    particles_pos_box = gu.inv_transform_by_trans_quat(
        particles_pos, box.get_pos()[..., None, :], box.get_quat()[..., None, :]
    )
    box_offsets = particles_pos_box.abs() - 0.5 * torch.tensor(BOX_SIZE, device=gs.device)
    box_gaps = box_offsets.clamp(min=0.0).norm(dim=-1) + box_offsets.amax(dim=-1).clamp(max=0.0) - offset
    is_far = ball_gaps.abs() > sagitta
    is_removed = ~liquid.get_particles_active().bool()
    assert_equal(is_removed[is_far], ((ball_gaps < 0.0) | (box_gaps < 0.0))[is_far])

    # The liquid grid must include every active particle and skip the ones removed at build, even when the moving
    # surface grid is prepared concurrently.
    scene.step()
    grid = scene.sph_solver.sph_state.hash_grid
    slots = qd_to_torch(grid.particles_slot_idx, transpose=True).reshape(is_removed.shape)
    assert_equal(slots < 0, is_removed)


@pytest.mark.required
def test_contact_impulse_balance(show_viewer):
    PARTICLE_SIZE = 0.02
    SIDE = 4 * PARTICLE_SIZE
    GAP = 1.5 * PARTICLE_SIZE
    SPEED = 0.5
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=PARTICLE_SIZE,
            lower_bound=(-0.2, -0.2, 0.0),
            upper_bound=(0.2, 0.2, 0.3),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.25, -0.25, 0.1),
            camera_lookat=(0.0, 0.0, 0.05),
            camera_fov=30,
        ),
        show_viewer=show_viewer,
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, GAP + 0.5 * SIDE),
            size=(SIDE, SIDE, SIDE),
        ),
    )
    drop = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.5 * GAP),
            size=(2 * PARTICLE_SIZE, PARTICLE_SIZE, PARTICLE_SIZE),
        ),
        material=gs.materials.SPH.Liquid(
            surface_tension=0.0,
        ),
    )
    scene.build(n_envs=5)

    # The pair has room to approach either surface. A single particle touches the descending box from either side of its
    # bottom face. In the last two gaps the walls alone bring a drop above rest density, whether it has a distant
    # neighbor inside its support or none at all.
    narrow_gap = 0.25 * PARTICLE_SIZE
    offset = 0.2 * PARTICLE_SIZE
    box.set_pos((0.0, 0.0, narrow_gap + 0.5 * SIDE), envs_idx=[3, 4])
    drop.set_particles_active([[True, False]] * 3, envs_idx=[1, 2, 3])
    drop.set_particles_pos(
        [[[0.0, 0.0, height]] for height in (GAP - offset, GAP + offset, 0.5 * narrow_gap)],
        particles_idx_local=[0],
        envs_idx=[1, 2, 3],
    )
    drop.set_particles_pos(
        [[x, 0.0, 0.5 * narrow_gap] for x in (-0.75 * PARTICLE_SIZE, 0.75 * PARTICLE_SIZE)],
        envs_idx=4,
    )
    box.set_dofs_velocity([0.0, 0.0, -SPEED, 0.0, 0.0, 0.0])
    scene.step()
    box_vel = box.get_vel()
    drop_vel = drop.get_particles_vel()
    assert_equal(drop_vel[0], 0.0)
    assert_equal(box_vel[0, 2], -SPEED)
    # All contacts must slow the box in this step without reversing it. The floor stops the squeezed drop
    assert ((-SPEED < box_vel[1:, 2]) & (box_vel[1:, 2] < 0.0)).all()
    assert drop_vel[1, 0, 2] < 0.0
    # Projecting a penetrated particle back to the face must preserve the impulse exchanged at contact
    # At 0.5 m/s, 1 µm/s allows two parts per million in the impulse balance even when a component vanishes.
    assert_allclose(drop_vel[1, 0], drop_vel[2, 0], atol=1e-6)
    assert_allclose(box_vel[1, 2], box_vel[2, 2], atol=1e-6)
    # In the absence of a second surface the box and drop conserve their total vertical momentum
    ratio = drop.get_mass() / (drop.n_particles * box.get_mass())
    assert_allclose(box_vel[1:3, 2] + ratio[1:3] * drop_vel[1:3, 0, 2], -SPEED, atol=1e-6)
    assert_equal(drop_vel[3, 0, 2], 0.0)
    # The pressure solve must not eject the pair sideways with more energy than the incoming box
    assert (box_vel[4].square().sum() + ratio[4] * drop_vel[4].square().sum() <= SPEED**2).all()

    # A plate traveling more than a spacing reaches the nearer drop in this step. It must exchange momentum before it
    # crosses the drop's center.
    scene.reset()
    speed = 1.25 * PARTICLE_SIZE / scene.dt
    box.set_pos((0.0, 0.0, 3 * GAP + 0.5 * SIDE))
    drop.set_particles_active([[True, False]] * 5)
    drop.set_particles_pos(
        [[[0.0, 0.0, 3 * GAP - distance * PARTICLE_SIZE]] for distance in (1.0, 1.1, 1.2, 1.5, 1.9)],
        particles_idx_local=[0],
    )
    box.set_dofs_velocity([0.0, 0.0, -speed, 0.0, 0.0, 0.0])
    scene.step()
    z = drop.get_particles_pos()[:, 0, 2]
    bottom = box.get_pos()[:, 2] - 0.5 * SIDE
    assert (z < bottom).all()
    vz = drop.get_particles_vel()[:, 0, 2]
    # At 25–35 m/s, 1e-5 m/s covers a few fp32 rounding units in the impact velocities.
    assert_allclose(vz[:3], box.get_vel()[:3, 2], atol=1e-5)
    # The 10 mm gap comes from subtracting world positions, so bound the error in meters.
    assert_allclose(bottom[:3] - z[:3], 0.5 * PARTICLE_SIZE, atol=1e-6)
    assert_equal(vz[3:], 0.0)
    assert_allclose(box.get_vel()[:, 2] + ratio * vz, -speed, atol=1e-5)

    # Off-center impact transfers angular momentum about the center of the box. The velocity of the contact point
    # includes the resulting rotation.
    scene.reset()
    arm = 0.5 * PARTICLE_SIZE
    speed = 1.75 * PARTICLE_SIZE / scene.dt
    box.set_pos((0.0, 0.0, 3 * GAP + 0.5 * SIDE))
    drop.set_particles_active([[True, False]] * 5)
    drop.set_particles_pos([[[arm, 0.0, 3 * GAP - 1.5 * PARTICLE_SIZE]]] * 5, particles_idx_local=[0])
    box.set_dofs_velocity([0.0, 0.0, -speed, 0.0, 0.0, 0.0])
    scene.step()
    vz = drop.get_particles_vel()[:, 0, 2]
    spin = box.get_ang()[:, 1]
    assert (vz < 0.0).all()
    # The 35 m/s impact amplifies fp32 rounding in both the rebound speed and the angular impulse.
    assert_allclose(vz, box.get_vel()[:, 2] - arm * spin, atol=1e-5)
    assert_allclose(spin, 6 * arm * ratio * vz / SIDE**2, atol=1e-5)

    # Symmetric drops strike opposite faces. The box has no net recoil, so neither particle can keep moving through its
    # face by borrowing the other's inertia.
    scene.reset()
    height = 3 * GAP + 0.5 * SIDE
    box.set_pos((0.0, 0.0, height))
    offsets = 0.5 * SIDE + np.linspace(0.005, 0.025, 5) * PARTICLE_SIZE
    speed = 0.25 * PARTICLE_SIZE / scene.dt
    drop.set_particles_pos([[[0.0, 0.0, height - d], [0.0, 0.0, height + d]] for d in offsets])
    drop.set_particles_vel([[[0.0, 0.0, speed], [0.0, 0.0, -speed]]] * 5)
    scene.step()
    z = drop.get_particles_pos()[:, :, 2] - box.get_pos()[:, 2, None]
    assert (z[:, 0] <= -0.5 * SIDE).all()
    assert (z[:, 1] >= 0.5 * SIDE).all()
    # Opposing impulses at 5 m/s must cancel to within two parts per million of the incident speed.
    assert_allclose(box.get_vel()[:, 2], 0.0, atol=1e-5)

    # A drop leaving the underside of a sliding box has no wall pressure to extrapolate. It must accelerate freely,
    # without taking any tangential motion from the box.
    scene.reset()
    scene.sph_solver.set_gravity((0.0, 0.0, -9.81))
    drop.set_particles_active([[True, False]] * 5)
    box.set_pos((0.0, 0.0, 2 * GAP + 0.5 * SIDE))
    drop.set_particles_pos([[0.0, 0.0, 2 * GAP - 0.5 * PARTICLE_SIZE]], particles_idx_local=[0])
    box.set_dofs_velocity([SPEED, 0.0, 0.0, 0.0, 0.0, 0.0])
    scene.step()
    # A 1 µm/s residual limits spurious wall acceleration to about 0.01% of gravity over this step.
    assert_allclose(drop.get_particles_vel()[:, 0, :2], 0.0, atol=1e-6)
    assert_allclose(drop.get_particles_vel()[:, 0, 2], -9.81 * scene.dt, atol=1e-6)
    # Gravity acts on the liquid alone. The separating drop carries no load on the box
    assert_allclose(box.get_vel()[:, 2], 0.0, atol=1e-6)


@pytest.mark.required
@pytest.mark.parametrize("slip_length", [None, 0.0, 0.01])
@pytest.mark.parametrize("fixed", [False, True])
def test_wall_slip_momentum_transfer(slip_length, fixed, show_viewer, tol):
    PARTICLE_SIZE = 0.02
    SIDE = 10 * PARTICLE_SIZE
    SPEED = 0.5
    VISCOSITY = 0.005
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=PARTICLE_SIZE,
            lower_bound=(-0.2, -0.2, -0.1),
            upper_bound=(0.2, 0.2, 0.2),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.25, -0.25, 0.15),
            camera_lookat=(0.0, 0.0, 0.0),
            camera_fov=30,
        ),
        show_viewer=show_viewer,
    )
    plate = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, -PARTICLE_SIZE),
            fixed=fixed,
            size=(SIDE, SIDE, 2 * PARTICLE_SIZE),
        ),
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, PARTICLE_SIZE),
            size=(2 * PARTICLE_SIZE,) * 3,
        ),
        material=gs.materials.SPH.Liquid(
            mu=VISCOSITY,
            slip_length=slip_length,
            surface_tension=0.0,
        ),
    )
    scene.build(n_envs=0 if fixed else 3)
    pos = liquid.get_particles_pos()
    near = pos[..., 2] < PARTICLE_SIZE
    if fixed:
        # At half a spacing the plane integral of the cubic kernel is 0.4875 / d. With no plate recoil the tangential
        # velocity follows the implicit diffusion step.
        liquid.set_velocity((SPEED, 0.0, 0.0))
        scene.step()
        speed = liquid.get_particles_vel()[:, 0]
        loss = 0.0
        if slip_length is not None:
            rate = 2 * VISCOSITY * 0.4875 / (PARTICLE_SIZE * (0.5 * PARTICLE_SIZE + slip_length))
            loss = SPEED * scene.dt * rate / (1 + scene.dt * rate)
        # The discrete wall samples approximate the continuous plane integral, so allow 1% in the viscous loss.
        assert_allclose(SPEED - speed[near], loss, rtol=0.01, atol=tol)
        assert_allclose(speed[~near], SPEED, atol=tol)
        return

    # A translating plate accelerates the first layer and takes the opposite impulse. A liquid already moving with the
    # plate has no shear. A spinning plate transfers angular momentum.
    plate.set_dofs_velocity([SPEED, 0.0, 0.0, 0.0, 0.0, 0.0], envs_idx=[0, 1])
    plate.set_dofs_velocity([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], envs_idx=2)
    liquid.set_velocity((SPEED, 0.0, 0.0), envs_idx=1)
    momentum_init = plate.get_mass() * plate.get_vel()[:, 0]
    momentum_init += liquid.get_mass() * liquid.get_particles_vel()[..., 0].mean(dim=1)
    scene.step()

    vel = liquid.get_particles_vel()
    wall_vel = plate.get_vel()
    if slip_length is None:
        assert_allclose(vel[0], 0.0, atol=tol)
        assert_allclose(vel[2], 0.0, atol=tol)
    else:
        assert (vel[0, near[0], 0] > 0.0).all()
    assert_allclose(vel[0, ~near[0]], 0.0, atol=tol)
    assert_allclose(vel[1, :, 0], SPEED, atol=tol)
    momentum = plate.get_mass() * wall_vel[:, 0] + liquid.get_mass() * vel[..., 0].mean(dim=1)
    assert_allclose(momentum, momentum_init, atol=tol)
    spin = torch.linalg.cross(pos[2], vel[2])[:, 2].mean() * liquid.get_mass()[2]
    inertia = plate.get_mass() * SIDE**2 / 6.0
    if slip_length is not None:
        assert spin > 0.0
    assert_allclose(spin / inertia + plate.get_ang()[2, 2], 1.0, atol=tol)


@pytest.mark.required
@pytest.mark.parametrize("fixed", [False, True])
def test_drop_retention(fixed, show_viewer, tol):
    SPACING = 0.003
    SIDE = 0.02
    RETENTION = 0.1
    TENSION = 0.0728
    SPEED = 0.2
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.001,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=SPACING,
            lower_bound=(-0.05, -0.05, -0.05),
            upper_bound=(0.05, 0.05, 0.05),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0352, -0.064, 0.0318),
            camera_lookat=(0.0, 0.0, 0.003),
        ),
        show_viewer=show_viewer,
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, -SIDE / 2),
            fixed=fixed,
            size=(SIDE,) * 3,
        ),
        material=gs.materials.Rigid(
            sph_drop_retention=RETENTION,
        ),
    )
    drop = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.02),
            size=(SPACING,) * 3,
        ),
        material=gs.materials.SPH.Liquid(
            mu=0.0,
            surface_tension=TENSION,
        ),
    )
    scene.build(n_envs=4)
    gap = 0.4 * SPACING
    drop.set_particles_pos([[[0.0, 0.0, z]] for z in (gap, gap, SPACING, gap)])
    # Sliding, nearly at rest, airborne and detaching. The limit acts on tangential slip alone
    drop.set_particles_vel([[[SPEED, 0.0, 0.0]], [[0.0001, 0.0, 0.0]], [[SPEED, 0.0, 0.0]], [[SPEED, 0.0, SPEED]]])
    scene.step()

    vel = drop.get_particles_vel()[:, 0]
    diameter = SPACING * (6.0 / np.pi) ** (1.0 / 3.0)
    impulse = scene.dt * RETENTION * TENSION * diameter
    assert_allclose(vel[0, 0], SPEED - impulse / drop.get_mass()[0], atol=tol)
    assert_allclose(vel[2:, 0], SPEED, atol=tol)
    assert_allclose(vel[:, 2], [0.0, 0.0, 0.0, SPEED], atol=tol)
    if fixed:
        assert_allclose(vel[1], 0.0, atol=tol)
    else:
        speed = impulse / box.get_mass()
        assert_allclose(box.get_vel()[0, 0], speed, rtol=tol)
        arm = SIDE / 2 + gap
        assert_allclose(box.get_ang()[0, 1], 6 * arm * speed / SIDE**2, rtol=tol)
        assert vel[1, 0] >= box.get_vel()[1, 0] + arm * box.get_ang()[1, 1] - tol


@pytest.mark.required
@pytest.mark.parametrize("integrator", [gs.integrator.Euler, gs.integrator.approximate_implicitfast])
def test_contact_angular_momentum_conservation(integrator, show_viewer, tol):
    SIDE = 0.02
    SPACING = 0.003
    SPEED = 0.5
    OFFSET = 0.008
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.002,
            gravity=(0.0, 0.0, 0.0),
        ),
        rigid_options=gs.options.RigidOptions(
            integrator=integrator,
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=SPACING,
            lower_bound=(-0.05, -0.05, -0.05),
            upper_bound=(0.05, 0.05, 0.1),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0385, -0.07, 0.0455),
            camera_lookat=(0.0, 0.0, 0.014),
        ),
        show_viewer=show_viewer,
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(SIDE,) * 3,
        ),
    )
    drops = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.04),
            size=(2 * SPACING, SPACING, SPACING),
        ),
        material=gs.materials.SPH.Liquid(
            mu=0.0,
            surface_tension=0.0,
        ),
    )
    scene.build(n_envs=2)

    # A single drop turns the near edge away. The pair strikes opposite faces at the same offset, so their reactions
    # cancel on the box.
    x = SIDE / 2 + 1e-8
    drops.set_particles_active([[True, False]], envs_idx=0)
    drops.set_particles_pos([[[x, OFFSET, 0.0], [-x, OFFSET, 0.0]]] * 2)
    drops.set_particles_vel([[[-SPEED, 0.0, 0.0], [SPEED, 0.0, 0.0]]] * 2)
    vel_init = drops.get_particles_vel()[0, 0]
    scene.step()

    pos = drops.get_particles_pos()
    local = gu.inv_transform_by_trans_quat(pos[:, 0], box.get_pos(), box.get_quat())
    assert (local[:, 0] >= SIDE / 2).all()
    assert pos[1, 1, 0] <= -SIDE / 2
    assert_allclose(box.get_vel()[1], 0.0, atol=tol)
    assert_allclose(box.get_ang()[1], 0.0, atol=tol)

    # The impulse on the first drop accounts for both linear and angular recoil
    ratio = drops.get_mass() / (drops.n_particles * box.get_mass())
    dv = drops.get_particles_vel()[0, 0] - vel_init
    assert_allclose(box.get_vel()[0] + ratio[0] * dv, 0.0, atol=tol)
    angular_impulse = x * dv[1] - OFFSET * dv[0]
    assert_allclose(box.get_ang()[0, 2] + 6.0 * ratio[0] * angular_impulse / SIDE**2, 0.0, atol=tol)


@pytest.mark.required
@pytest.mark.parametrize("use_mesh", [False, True])
def test_rotating_wall_contact_detection(show_viewer, tmp_path, use_mesh):
    SIDE = 0.02
    SPACING = 0.003
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.002,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=SPACING,
            lower_bound=(-0.05, -0.05, -0.05),
            upper_bound=(0.05, 0.05, 0.1),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0374, -0.068, 0.0426),
            camera_lookat=(0.0, 0.0, 0.012),
        ),
        show_viewer=show_viewer,
    )
    if use_mesh:
        mesh = tmp_path / "cube.obj"
        trimesh.creation.box((SIDE,) * 3).export(mesh)
        morph = gs.morphs.Mesh(
            file=str(mesh),
            watertighten=None,
            convexify=False,
            align=False,
        )
    else:
        morph = gs.morphs.Box(
            size=(SIDE,) * 3,
        )
    box = scene.add_entity(
        morph=morph,
    )
    drop = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.04),
            size=(SPACING,) * 3,
        ),
        material=gs.materials.SPH.Liquid(
            mu=0.0,
            surface_tension=0.0,
        ),
    )
    scene.build(n_envs=2)
    # Both drops start with zero normal speed. The face turns into the first path during the step and away from the
    # second.
    box.set_dofs_velocity([0.0, 0.0, 0.0, 0.0, 0.0, 20.0])
    drop.set_particles_pos([[[SIDE / 2 + 0.00002, 0.0, 0.0]]] * 2)
    drop.set_particles_vel([[[0.0, speed, 0.0]] for speed in (-1.0, 1.0)])
    scene.step()

    local = gu.inv_transform_by_trans_quat(drop.get_particles_pos()[:, 0], box.get_pos(), box.get_quat())
    assert (local[:, 0] >= SIDE / 2).all()
    assert_equal(box.get_vel()[1], 0.0)
    ratio = drop.get_mass() / box.get_mass()
    # Normalize the momentum error by box mass and limit it to one millionth of the incident speed.
    assert_allclose(
        box.get_vel()[0] + ratio[0] * drop.get_particles_vel()[0, 0], [0.0, -ratio[0].item(), 0.0], atol=1e-6
    )


@pytest.mark.required
def test_film_compression_onset(show_viewer):
    SPACING = 0.003
    SIDE = 0.02
    GAP = 0.0045
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.002,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=SPACING,
            lower_bound=(-0.05, -0.05, -0.05),
            upper_bound=(0.05, 0.05, 0.1),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0506, -0.092, 0.0554),
            camera_lookat=(0.0, 0.0, 0.014),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, -0.005),
            fixed=True,
            size=(0.07, 0.07, 0.01),
        ),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, GAP + SIDE / 2),
            size=(SIDE,) * 3,
        ),
    )
    water = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.04),
            size=(2 * SPACING, 2 * SPACING, SPACING),
        ),
        material=gs.materials.SPH.Liquid(
            mu=0.0,
            surface_tension=0.0,
        ),
    )
    scene.build(n_envs=2)
    offsets = (-0.00145, 0.00145)
    water.set_particles_pos([[[x, y, 0.0018] for x in offsets for y in offsets]] * 2)
    # This layer has an unloaded width of 3.722 mm. Both gaps exceed it at midstep. Only the second plate compresses the
    # layer before the end of the step. The particles stay clear of both faces, so only the film can slow that plate.
    box.set_dofs_velocity([[0.0, 0.0, speed, 0.0, 0.0, 0.0] for speed in (-0.25, -0.5)])
    scene.step()

    vel = box.get_vel()
    assert_equal(vel[0, 2], -0.25)
    assert -0.5 < vel[1, 2] < 0.0
    # The film forces should cancel to within 1 µm/s, two parts per million of the faster plate speed.
    assert_allclose(water.get_particles_vel(), 0.0, atol=1e-6)


@pytest.mark.required
@pytest.mark.parametrize("with_floor", [False, True])
def test_pressure_moment_arm(show_viewer, with_floor):
    SIDE = 0.036
    SPACING = 0.003
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.002,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=SPACING,
            lower_bound=(-0.06,) * 3,
            upper_bound=(0.06,) * 3,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0457, -0.083, 0.0413),
            camera_lookat=(0.0, 0.0, 0.004),
        ),
        show_viewer=show_viewer,
    )
    if with_floor:
        # The middle layer then shares its kernel support between the floor and the box
        scene.add_entity(
            morph=gs.morphs.Box(
                pos=(0.0, 0.0, -0.014),
                fixed=True,
                size=(0.05, 0.05, 0.01),
            ),
        )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, SIDE / 2),
            size=(SIDE,) * 3,
        ),
    )
    water = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.04, 0.0, 0.0),
            size=(3 * SPACING,) * 3,
        ),
        material=gs.materials.SPH.Liquid(
            mu=0.0,
            surface_tension=0.0,
        ),
    )
    centers = torch.tensor(
        [[0.004, 0.002, -0.0045], [0.0, 0.0, -0.0045], [-0.003, 0.005, -0.0045], [0.002, -0.006, -0.0045]],
        dtype=gs.tc_float,
        device=gs.device,
    )
    scene.build(n_envs=len(centers))
    axis = torch.arange(-1, 2, dtype=gs.tc_float, device=gs.device) * (0.95 * SPACING)
    pos = centers[:, None, :] + torch.cartesian_prod(axis, axis, axis)
    water.set_particles_pos(pos)
    if not with_floor:
        # A common rotation preserves the fluid's distance to the wall at every particle
        omega = torch.tensor([0.25, 0.5, -0.75], dtype=gs.tc_float, device=gs.device)
        vel_water = torch.linalg.cross(omega.expand_as(pos), pos - box.get_pos()[:, None, :])
        water.set_particles_vel(vel_water)
        box.set_dofs_velocity(torch.cat((torch.zeros_like(omega), omega)).expand(len(centers), -1).contiguous())
    scene.step()

    # Each symmetric patch pushes through its center. Recover the line of action from I / m = SIDE^2 / 6
    vel = box.get_dofs_velocity()
    if not with_floor:
        boundary = scene.sph_solver.sph_state.boundary
        grad = qd_to_torch(boundary.volume_grad, transpose=True)
        flux = qd_to_torch(boundary.vel_flux, transpose=True)
        # The flux difference cancels under common rotation, so use an absolute bound where both fluxes vanish.
        assert_allclose(flux, (vel_water * grad).sum(dim=-1), atol=1e-6)
        vel[:, 3:] -= omega
    assert (vel[:, 2] > 0.0).all()
    arm = torch.stack((-vel[:, 4], vel[:, 3]), dim=1) * (SIDE**2 / 6) / vel[:, 2:3]
    # An absolute 1 µm bound resolves shifts below 0.04% of the spacing even for a centered patch.
    assert_allclose(arm, centers[:, :2], atol=1e-6)


@pytest.mark.required
@pytest.mark.parametrize("floor_first", [False, True])
@pytest.mark.parametrize("gap", [0.0058, 0.0064])
def test_contact_impulse_isolation(show_viewer, floor_first, gap):
    SPACING = 0.003
    SIDE = 0.02
    SPEED = 1.05
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.002,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=SPACING,
            lower_bound=(-0.05, -0.05, -0.05),
            upper_bound=(0.05, 0.05, 0.1),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.044, -0.08, 0.047),
            camera_lookat=(0.0, 0.0, 0.011),
        ),
        show_viewer=show_viewer,
    )
    floor = gs.morphs.Box(
        pos=(0.0, 0.0, -0.005),
        fixed=True,
        size=(0.07, 0.07, 0.01),
    )
    if floor_first:
        scene.add_entity(
            morph=floor,
        )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, gap + SIDE / 2),
            size=(SIDE,) * 3,
        ),
    )
    if not floor_first:
        scene.add_entity(
            morph=floor,
        )
    drop = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.04),
            size=(SPACING,) * 3,
        ),
        material=gs.materials.SPH.Liquid(
            mu=0.0,
            surface_tension=0.0,
        ),
    )
    scene.build(n_envs=2)
    # Below two spacings the pair is a film candidate, but a single drop cannot span this gap. Both paths reach the box
    # and travel less than their initial distance to the floor. Only the drop and the free box exchange momentum as the
    # drop reaches its underside.
    drop.set_particles_pos([[[0.0, 0.0, gap - 0.0019]]] * 2)
    drop.set_particles_vel([[[speed, 0.0, SPEED]] for speed in (0.0, 1.6)])
    scene.step()

    assert (drop.get_particles_pos()[:, 0, 2] <= box.get_pos()[:, 2] - SIDE / 2).all()
    expected = SPEED * drop.get_mass() / (drop.get_mass() + box.get_mass())
    # A 1 µm/s residual bounds the impulse error to about one part per million of the incident speed.
    assert_allclose(box.get_vel()[:, 2], expected, atol=1e-6)
    assert_allclose(drop.get_particles_vel()[:, 0, 2], expected, atol=1e-6)


@pytest.mark.required
@pytest.mark.parametrize("backing_first", [False, True])
def test_film_pressure_boundary_selection(show_viewer, tol, backing_first):
    SPACING = 0.003
    SIDE = 0.02
    SPEED = 0.12
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.002,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=SPACING,
            lower_bound=(-0.05, -0.05, -0.05),
            upper_bound=(0.05, 0.05, 0.1),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.044, -0.08, 0.046),
            camera_lookat=(0.0, 0.0, 0.01),
        ),
        show_viewer=show_viewer,
    )
    # The drop samples the plate behind the floor, but only the floor touches it
    plates = ((-0.009, 0.012), (-0.0015, SPACING))
    for height, thickness in plates if backing_first else reversed(plates):
        scene.add_entity(
            morph=gs.morphs.Box(
                pos=(0.0, 0.0, height),
                fixed=True,
                size=(0.07, 0.07, thickness),
            ),
        )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.0035 + SIDE / 2),
            size=(SIDE,) * 3,
        ),
        material=gs.materials.Rigid(
            rho=917.0,
        ),
    )
    drop = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.04),
            size=(SPACING,) * 3,
        ),
        material=gs.materials.SPH.Liquid(
            mu=0.0,
            surface_tension=0.0,
        ),
    )
    scene.build()
    box.set_dofs_velocity([0.0, 0.0, -SPEED, 0.0, 0.0, 0.0])
    drop.set_particles_pos([[0.0, 0.0, 0.0014]])
    scene.step()

    # With parallel faces the two squeeze impulses cancel on the centered drop. The moving plate alone recoils, losing
    # the impulse carried by the drop's compression mode.
    expected = -SPEED / (1.0 + drop.get_mass() / box.get_mass())
    assert_allclose(box.get_vel()[2], expected, atol=tol)


@pytest.mark.required
@pytest.mark.parametrize("rho, n_drops", [(100.0, 1), (10000.0, 1), (100.0, 5), (917.0, 5)])
def test_film_drainage_energy_balance(show_viewer, rho, n_drops):
    PARTICLE_SIZE = 0.003
    SIDE = 0.02
    GAP = 0.0035 if n_drops == 1 else 0.0042
    SPEED = 0.2
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.0005 if n_drops == 1 else 0.002,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=PARTICLE_SIZE,
            lower_bound=(-0.05, -0.05, -0.03),
            upper_bound=(0.05, 0.05, 0.1),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.044, -0.08, 0.046),
            camera_lookat=(0.0, 0.0, 0.01),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, -0.005),
            fixed=True,
            size=(0.07, 0.07, 0.01),
        ),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, GAP + SIDE / 2),
            size=(SIDE,) * 3,
        ),
        material=gs.materials.Rigid(
            rho=rho,
        ),
    )
    drop = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.04),
            size=(PARTICLE_SIZE, n_drops * PARTICLE_SIZE, PARTICLE_SIZE),
        ),
        material=gs.materials.SPH.Liquid(
            mu=0.0,
            surface_tension=0.0,
        ),
    )
    # A drop near the edge of the descending box can drain out of the gap. It starts unloaded and no external work is
    # done. A light box exposes any added liquid mass assigned to a lone drop. In a row of drops, the ends drain first
    # and their neighbors lose pressure support while still sampling both walls.
    offsets = (0.0009, 0.0015, 0.0018) if n_drops == 1 else (0.001,)
    scene.build(n_envs=len(offsets))
    y = (np.arange(n_drops) - n_drops // 2) * PARTICLE_SIZE
    drop.set_particles_pos([[[SIDE / 2 - offset, y_i, GAP / 2] for y_i in y] for offset in offsets])
    box.set_dofs_velocity([0.0, 0.0, -SPEED, 0.0, 0.0, 0.0])
    for _ in range(12):
        scene.step()

    assert (drop.get_particles_pos()[:, :, 0] > SIDE / 2).all()
    # Twice the kinetic energy per unit box mass, including rotation about the box center
    box_speed_sq = box.get_vel().square().sum(dim=-1) + SIDE**2 / 6 * box.get_ang().square().sum(dim=-1)
    drop_speed_sq = drop.get_particles_vel().square().sum(dim=-1).mean(dim=-1)
    assert (box_speed_sq + (drop.get_mass() / box.get_mass()) * drop_speed_sq <= SPEED**2).all()


@pytest.mark.required
# The rigid contact solver autotunes between two floating-point evaluation orders unless deterministic mode pins it.
# Check the liquid and its reaction in default mode too, with no rigid contact solve.
@pytest.mark.parametrize(
    "rigid_contact",
    [
        pytest.param(False, marks=pytest.mark.use_deterministic_algorithms(False)),
        pytest.param(True, marks=pytest.mark.use_deterministic_algorithms(True)),
    ],
)
def test_impact_reset_and_replay_determinism(rigid_contact, show_viewer, tmp_path):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=0.01,
            lower_bound=(-0.1, -0.1, -0.1),
            upper_bound=(0.1, 0.1, 0.2),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.1265, -0.23, 0.1585),
            camera_lookat=(0.0, 0.0, 0.055),
        ),
        show_viewer=show_viewer,
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.005, 0.0, 0.08),
            size=(0.08, 0.08, 0.04),
        ),
    )
    # The box meets the stop after entering the liquid. Both the pressure reaction and the rigid contact solve then feed
    # the next step of the liquid.
    stop = None
    if rigid_contact:
        stop = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(0.0554, 0.0, 0.09),
                fixed=True,
                size=(0.02, 0.08, 0.02),
            ),
        )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.03),
            size=(0.12, 0.12, 0.06),
        ),
        material=gs.materials.SPH.Liquid(
            surface_tension=0.0,
        ),
    )
    path = tmp_path / "impact.gstraj"
    scene.start_recording(
        gs.recorders.TrajectoryFile(
            filename=str(path),
            mode="exact",
            chunk_size=4,
        )
    )
    scene.build(n_envs=2)

    previous = None
    for i_repeat in range(2):
        scene.reset()
        box.set_dofs_velocity([0.1, 0.0, -0.5, 0.0, 0.5, 0.0])
        contacts = []
        for _ in range(12):
            scene.step()
            if stop is not None:
                contacts.append(box.get_contacts(with_entity=stop, is_padded=True)["valid_mask"].any(dim=1))
        if i_repeat == 0:
            scene.stop_recording()
        if stop is not None:
            assert torch.stack(contacts).any(dim=0).all()
        assert (box.get_vel()[:, 2] > -0.5).all()
        state = (box.get_qpos(), box.get_dofs_velocity(), liquid.get_particles_pos(), liquid.get_particles_vel())
        for values in state:
            assert_equal(values[0], values[1])
        if previous is None:
            previous = state
        else:
            for values, reference in zip(state, previous, strict=True):
                assert_equal(values, reference)

    # Resume in the middle of the impact, across a recording chunk boundary. The pressure history and the reaction on
    # the box must survive the seek.
    trajectory = gs.Scene.load_trajectory(path)
    # Reset records the state it leaves behind, then the run has 12 steps and a final frame
    assert len(trajectory) == 14
    replay_box, *_, replay_liquid = trajectory.scene.entities
    trajectory.seek(-6)
    for _ in range(5):
        trajectory.scene.step()
    assert_equal(replay_box.get_qpos(), box.get_qpos())
    assert_equal(replay_box.get_dofs_velocity(), box.get_dofs_velocity())
    assert_equal(replay_liquid.get_particles_pos(), liquid.get_particles_pos())
    assert_equal(replay_liquid.get_particles_vel(), liquid.get_particles_vel())


@pytest.mark.required
@pytest.mark.parametrize("dt", [0.0005, 0.002])
def test_film_pressure_transmission(dt, show_viewer, tol):
    SPACING = 0.003
    SIDE = 0.02
    SPEED = 0.2
    GAP = 2 * SPACING
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=dt,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=SPACING,
            lower_bound=(-0.05, -0.05, -0.03),
            upper_bound=(0.05, 0.05, 0.1),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0468, -0.085, 0.0533),
            camera_lookat=(0.0, 0.0, 0.015),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, -0.005),
            fixed=True,
            size=(0.07, 0.07, 0.01),
        ),
    )
    lid = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, GAP + SIDE / 2),
            size=(SIDE,) * 3,
        ),
        material=gs.materials.Rigid(
            rho=917.0,
        ),
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.04),
            size=(6 * SPACING, 6 * SPACING, GAP),
        ),
        material=gs.materials.SPH.Liquid(
            mu=0.0,
            surface_tension=0.0,
        ),
    )
    scene.build(n_envs=3)

    # Fill the slit in the last two environments. Move the top layer aside in the first one, leaving an air gap wider
    # than the entire lid travel.
    pos = liquid.get_particles_pos()
    pos[:, :, 2] -= 0.04 - GAP / 2
    upper = pos[0, :, 2] > GAP / 2
    pos[0, upper, 0] += 0.035
    pos[0, upper, 2] += 0.015
    liquid.set_particles_pos(pos)
    speeds = (SPEED, SPEED, 0.5 * SPEED)
    lid.set_dofs_velocity([[0.0, 0.0, -speed, 0.0, 0.0, 0.0] for speed in speeds])
    scene.step()

    # With no initial compression the first acoustic impulse in a filled slit is proportional to the closing speed. A
    # spherical contact patch instead shrinks with the speed and loses the linear response at first touch.
    vel = lid.get_vel()
    # The finite step changes the gap during compression, so allow 1% departure from the initial linear response.
    assert_allclose(vel[1, 2] + SPEED, 2.0 * vel[2, 2] + SPEED, rtol=0.01)

    # Compare at 4 ms, before the lid can reach the lower layer across the air gap
    for _ in range(1, round(0.004 / dt)):
        scene.step()

    # Sampling both walls does not establish a load path through the air
    vel = lid.get_vel()
    assert_allclose(vel[0], [0.0, 0.0, -SPEED], atol=tol)
    assert vel[1, 2] > -SPEED


@pytest.mark.required
def test_multiwall_contact_resolution(show_viewer, tol):
    PARTICLE_SIZE = 0.02
    GAP = 0.4 * PARTICLE_SIZE
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=PARTICLE_SIZE,
            lower_bound=(-0.2, -0.2, -0.2),
            upper_bound=(0.2, 0.2, 0.2),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.1705, -0.31, 0.2095),
            camera_lookat=(0.0, 0.0, 0.07),
        ),
        show_viewer=show_viewer,
    )
    for size, pos in (
        ((0.04, 0.36, 0.36), (-0.02, 0.0, 0.0)),
        ((0.36, 0.36, 0.04), (0.0, 0.0, -0.02)),
    ):
        scene.add_entity(
            morph=gs.morphs.Box(
                pos=pos,
                fixed=True,
                size=size,
            ),
        )
    drops = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.08, 0.0, 0.08),
            size=(2 * PARTICLE_SIZE, PARTICLE_SIZE, PARTICLE_SIZE),
        ),
        material=gs.materials.SPH.Liquid(
            mu=0.0,
            surface_tension=0.0,
        ),
    )
    scene.build()

    # Each wall stops only the incoming component. Swap the particles to exercise the transition between one and two
    # surfaces without carrying contact geometry over to the next step.
    positions = torch.tensor([[GAP, -0.06, GAP], [0.08, 0.06, GAP]], device=gs.device, dtype=gs.tc_float)
    velocity = torch.tensor([[-0.3, 0.2, -0.5], [-0.3, 0.2, -0.5]], device=gs.device, dtype=gs.tc_float)
    expected = torch.tensor([[0.0, 0.2, 0.0], [-0.3, 0.2, 0.0]], device=gs.device, dtype=gs.tc_float)
    for _ in range(2):
        drops.set_particles_pos(positions)
        drops.set_particles_vel(velocity)
        scene.step()
        assert_allclose(drops.get_particles_vel(), expected, atol=tol)
        positions = positions.flip(0)
        expected = expected.flip(0)

    # A drop can start outside the contact layer and still cross a face in one step. Only the first drop reaches the
    # floor. Keep the tangential displacement of both.
    drops.set_particles_pos([[0.08, -0.06, 0.012], [0.08, 0.06, 0.012]])
    drops.set_particles_vel([[0.0, 0.2, -16.0], [0.0, 0.2, -8.0]])
    scene.step()
    assert_allclose(drops.get_particles_vel(), [[0.0, 0.2, 0.0], [0.0, 0.2, -8.0]], atol=tol)
    assert_allclose(drops.get_particles_pos(), [[0.08, -0.0598, 0.01], [0.08, 0.0602, 0.004]], atol=tol * PARTICLE_SIZE)
    scene.step()
    assert (drops.get_particles_pos()[:, 2] >= -tol * PARTICLE_SIZE).all()

    # Start beyond both walls' kernel support. The first path crosses the corner and the full wall thickness. The other
    # passes just beyond the floor edge.
    drops.set_particles_pos([[0.08, -0.06, 0.06], [0.08, 0.19, 0.06]])
    drops.set_particles_vel([[-140.0, 0.2, -120.0], [0.0, -0.2, -120.0]])
    scene.step()
    assert_allclose(drops.get_particles_vel(), [[0.0, 0.2, 0.0], [0.0, -0.2, -120.0]], atol=tol)
    assert_allclose(drops.get_particles_pos(), [[0.01, -0.0598, 0.01], [0.08, 0.1898, -0.06]], atol=tol * PARTICLE_SIZE)


@pytest.mark.required
@pytest.mark.parametrize(
    "n_drops, rho, offset, height, speed, use_mesh",
    [
        (1, 2500.0, 0.0, 0.032, 12.0, True),
        (1, 2500.0, 0.02, 0.032, 12.0, True),
        (5, 10.0, 0.0, 0.032, 12.0, True),
        (1, 250.0, 0.04, 0.0085, 0.5, True),
        (1, 2500.0, 0.0, 0.032, 12.0, False),
    ],
)
def test_swept_mesh_contact(show_viewer, tmp_path, tol, n_drops, rho, offset, height, speed, use_mesh):
    # Check the same point response in the contact layer and on a long sweep crossing the whole plate in one step from
    # outside the pressure kernel.
    spacing = 0.01
    dt = 0.003
    size = (0.14 if height < spacing else 0.06, 0.06, 0.008)
    if use_mesh:
        mesh = tmp_path / "plate.obj"
        trimesh.creation.box(size).export(mesh)
        morph = gs.morphs.Mesh(
            file=str(mesh),
            watertighten=None,
            convexify=False,
            align=False,
        )
    else:
        morph = gs.morphs.Box(
            size=size,
        )
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=dt,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=spacing,
            lower_bound=(-0.1, -0.1, -0.1),
            upper_bound=(0.1, 0.1, 0.1),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.099, -0.18, 0.099),
            camera_lookat=(0.0, 0.0, 0.018),
        ),
        show_viewer=show_viewer,
    )
    plate = scene.add_entity(
        morph=morph,
        material=gs.materials.Rigid(
            rho=rho,
            coup_friction=0.0,
        ),
    )
    drop = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(offset, 0.0, 0.032),
            size=(spacing, n_drops * spacing, spacing),
        ),
        material=gs.materials.SPH.Liquid(
            mu=0.0,
            surface_tension=0.0,
        ),
    )
    scene.build()
    if height < spacing:
        drop.set_particles_pos([[offset, 0.0, height]])
    assert drop.get_particles_active().all()
    plate.set_dofs_velocity([0.0, 0.0, 0.4, 0.0, 0.0, 0.0])
    drop.set_velocity((0.3, 0.0, -speed))
    scene.step()
    mass_ratio = drop.get_mass()[0] / plate.get_mass()
    velocities = drop.get_particles_vel()
    assert (drop.get_particles_pos()[:, 2] > plate.get_pos()[2] + 0.5 * size[2]).all()
    if n_drops == 1:
        # The point response depends on the inertia about the transverse axis
        inertia_per_mass = (size[0] ** 2 + size[2] ** 2) / 12.0
        delta_vel = (speed + 0.4) / (1.0 + mass_ratio * (1.0 + offset**2 / inertia_per_mass))
        assert_allclose(velocities[0], [0.3, 0.0, -speed + delta_vel], atol=tol)
        assert_allclose(plate.get_vel(), [0.0, 0.0, 0.4 - mass_ratio * delta_vel], atol=tol)
        assert_allclose(plate.get_ang()[1] * inertia_per_mass, offset * mass_ratio * delta_vel, atol=tol)
    else:
        # The line of simultaneous impacts shares the inertia of a very light plate
        speed_sq = plate.get_vel().square().sum() + mass_ratio * velocities.square().sum(dim=-1).mean()
        assert speed_sq <= 0.4**2 + mass_ratio * (speed**2 + 0.3**2)
        relative_momentum = (plate.get_vel()[2] - 0.4) + mass_ratio * (velocities[:, 2].mean() + speed)
        assert_allclose(relative_momentum / (1.0 + mass_ratio), 0.0, atol=tol)


@pytest.mark.required
@pytest.mark.parametrize("layered", [False, True])
def test_mesh_seam_contact_continuity(show_viewer, tol, tmp_path, layered):
    PARTICLE_SIZE = 0.02
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=PARTICLE_SIZE,
            lower_bound=(-0.2, -0.2, -0.2),
            upper_bound=(0.2, 0.2, 0.2),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.1265, -0.23, 0.1335),
            camera_lookat=(0.0, 0.0, 0.03),
        ),
        show_viewer=show_viewer,
    )
    if layered:
        # The lower plate comes first in the mesh. The sweep crosses both plates, with more than a subgroup of candidate
        # triangles in a single cell.
        plate = trimesh.creation.box(extents=(0.36, 0.36, 0.006))
        for _ in range(3):
            plate = plate.subdivide()
        lower = plate.copy().apply_translation((0.0, 0.0, -0.024))
        mesh = tmp_path / "plates.obj"
        trimesh.util.concatenate((lower, plate)).export(mesh)
        floor = gs.morphs.Mesh(
            pos=(0.0, 0.0, -0.003),
            file=str(mesh),
            watertighten=None,
            convexify=False,
            align=False,
            fixed=True,
        )
    else:
        floor = gs.morphs.Box(
            pos=(0.0, 0.0, -0.02),
            fixed=True,
            size=(0.36, 0.36, 0.04),
        )
    scene.add_entity(
        morph=floor,
    )
    drop = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.06),
            size=(PARTICLE_SIZE,) * 3,
        ),
        material=gs.materials.SPH.Liquid(),
    )
    scene.build(n_envs=32)

    # Sweep through the whole plate along its triangulation seams. Both adjacent triangles can reject the same point if
    # each rounds a separate intersection.
    x = torch.linspace(0.005, 0.16, 32, dtype=gs.tc_float, device=gs.device)
    for sign in (-1, 1):
        pos = torch.stack((x, sign * x, torch.full_like(x, 0.06)), dim=-1)[:, None, :]
        vel = torch.zeros_like(pos)
        vel[..., 2] = -120.0
        drop.set_particles_pos(pos)
        drop.set_particles_vel(vel)
        scene.step()
        pos[..., 2] = 0.5 * PARTICLE_SIZE
        assert_allclose(drop.get_particles_pos(), pos, atol=tol * PARTICLE_SIZE)
        assert_allclose(drop.get_particles_vel(), torch.zeros_like(vel), atol=tol)


@pytest.mark.required
def test_plane_contact_and_film_pressure(show_viewer, tol):
    PARTICLE_SIZE = 0.02
    SIDE = 4 * PARTICLE_SIZE
    GAP = 0.4 * PARTICLE_SIZE
    SPEED = 0.5
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=PARTICLE_SIZE,
            lower_bound=(-0.1, -0.1, -0.1),
            upper_bound=(0.1, 0.1, 0.2),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.3, -0.3, 0.15),
            camera_lookat=(0.05, 0.05, 0.0),
            camera_fov=30,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, GAP + 0.5 * SIDE),
            euler=(0.2, 0.0, 0.0),
            size=(SIDE,) * 3,
        ),
    )
    drop = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.15),
            size=(2 * PARTICLE_SIZE, PARTICLE_SIZE, PARTICLE_SIZE),
        ),
        material=gs.materials.SPH.Liquid(
            surface_tension=0.0,
        ),
    )
    scene.build()

    pos = [[0.098, 0.098, 0.5 * GAP], [0.0, 0.0, 0.5 * GAP]]
    drop.set_particles_pos(pos)
    drop.set_particles_vel([[0.0, 0.0, -SPEED], [0.0, 0.0, 0.0]])
    box.set_dofs_velocity([0.0, 0.0, -SPEED, 0.0, 0.0, 0.0])
    scene.step()

    # Clipping the half-space to the liquid domain must leave the plane's contact normal vertical
    assert_allclose(drop.get_particles_vel()[0], 0.0, atol=tol)
    assert_allclose(drop.get_particles_pos()[0], pos[0], atol=tol * PARTICLE_SIZE)
    # The second drop is squeezed between nearly parallel faces. The reaction must slow the box without launching it as
    # the two normals approach opposite directions.
    assert -SPEED < box.get_vel()[2] < 0.0
    assert drop.get_particles_vel()[1, 1] > 0.0

    # A film already in a narrow gap starts unloaded. Closing the gap stores compression, which unloads when the box
    # stops. Moving the sample to another gap must discard that history.
    scene.reset()
    box.set_quat((1.0, 0.0, 0.0, 0.0))
    drop.set_particles_pos(pos)
    scene.step()
    assert_allclose(box.get_vel(), 0.0, atol=tol)
    box.set_dofs_velocity([0.0, 0.0, -SPEED, 0.0, 0.0, 0.0])
    scene.step()
    box.zero_all_dofs_velocity()
    scene.step()
    assert 0.0 < box.get_vel()[2] < SPEED
    box.zero_all_dofs_velocity()
    drop.set_particles_pos([[0.5 * GAP, 0.0, 0.5 * GAP]], particles_idx_local=[1])
    scene.step()
    assert_allclose(box.get_vel(), 0.0, atol=tol)


# On a GPU with a core per particle, the non-batched scene sums the boundaries around each particle over a subgroup of
# lanes and the batched one over a single lane, so both layouts are kept.
@pytest.mark.parametrize(
    "n_envs",
    [
        pytest.param(0, marks=pytest.mark.required),
        pytest.param(2, marks=pytest.mark.slow),  # ~300s
    ],
)
@pytest.mark.parametrize("backend", [gs.gpu])
def test_flotation(n_envs, show_viewer):
    PARTICLE_SIZE = 0.02
    BALL_RADIUS = 0.06
    RAFT_SIZE = (0.1, 0.1, 0.04)
    RAFT_DENSITY_RATIO = 0.2
    BLOCK_SIZE = 0.1
    BLOCK_DENSITY_RATIO = 0.5
    PILLAR_POS = (-0.19, 0.19, 0.6)
    PILLAR_SIZE = (0.05, 0.05, 0.5)
    PRESSING_BALL_POS = (0.15, -0.15, BALL_RADIUS + 0.4 * PARTICLE_SIZE)
    PRESSING_SPEED = 0.5

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-2,
            substeps=10,
            gravity=(0.0, 0.0, -9.81),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=PARTICLE_SIZE,
            lower_bound=(-0.25, -0.25, -0.1),
            upper_bound=(0.25, 0.25, 1.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.2, 0.0, 0.7),
            camera_lookat=(0.0, 0.0, 0.3),
            camera_fov=40,
        ),
        show_viewer=show_viewer,
    )
    # The floor of the liquid is the plane, which its offset places above the floor of the domain
    scene.add_entity(
        gs.morphs.Plane(
            pos=(0.0, 0.0, -0.1),
            offset_pos=(0.0, 0.0, 0.1),
        ),
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.5, 0.5, 0.5),
            pos=(0.0, 0.0, 0.25),
        ),
        material=gs.materials.SPH.Liquid(
            sampler="regular",
        ),
    )
    light_ball = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=BALL_RADIUS,
            pos=(-0.12, 0.0, 0.25),
        ),
        material=gs.materials.Rigid(
            rho=200.0,
        ),
    )
    heavy_ball = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=BALL_RADIUS,
            pos=(0.12, 0.0, 0.25),
        ),
        material=gs.materials.Rigid(
            rho=1500.0,
        ),
    )
    # This ball starts above the liquid, falls into it and comes to rest on the plane, pressing the liquid under it
    dropped_ball = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=BALL_RADIUS,
            pos=(-0.13, -0.13, 0.5 + BALL_RADIUS + PARTICLE_SIZE),
        ),
        material=gs.materials.Rigid(
            rho=1500.0,
        ),
    )
    # This ball starts just above the plane and is thrown down onto it, squeezing a particle placed under it
    pressing_ball = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=BALL_RADIUS,
            pos=PRESSING_BALL_POS,
        ),
        material=gs.materials.Rigid(
            rho=1500.0,
        ),
    )
    raft = scene.add_entity(
        morph=gs.morphs.Box(
            size=RAFT_SIZE,
            pos=(0.0, 0.12, 0.25),
            euler=(30.0, 0.0, 0.0),
        ),
        material=gs.materials.Rigid(
            rho=200.0,
        ),
    )
    floating_raft = scene.add_entity(
        morph=gs.morphs.Box(
            size=RAFT_SIZE,
            pos=(0.15, 0.15, 0.505 + 0.5 * RAFT_SIZE[2]),
        ),
        material=gs.materials.Rigid(
            rho=RAFT_DENSITY_RATIO * gs.materials.SPH.Liquid().rho,
        ),
    )
    block = scene.add_entity(
        morph=gs.morphs.Box(
            size=(BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE),
            pos=(0.0, -0.13, 0.51 + 0.5 * BLOCK_SIZE),
        ),
        material=gs.materials.FEM.Elastic(
            E=1e5,
            rho=BLOCK_DENSITY_RATIO * gs.materials.SPH.Liquid().rho,
        ),
    )
    # This pillar stands outside of the domain at build, and is moved into the liquid at a corner of the domain after it
    pillar = scene.add_entity(
        gs.morphs.Box(
            size=PILLAR_SIZE,
            pos=(1.0, 0.0, 0.5),
            fixed=True,
        ),
    )
    scene.build(n_envs=n_envs)

    # The liquid that the pillar lands in is removed with it, as the liquid sampled inside the bodies at build
    pillar_pos, pillar_size = torch.tensor(PILLAR_POS, device=gs.device), torch.tensor(PILLAR_SIZE, device=gs.device)
    is_in_pillar = ((liquid.get_particles_pos() - pillar_pos).abs() < 0.5 * (pillar_size + PARTICLE_SIZE)).all(dim=-1)
    particles_is_active = liquid.get_particles_active().bool() & ~is_in_pillar
    # A particle removed at build is placed between the pressing ball and the plane, a twentieth of a particle size off
    # the axis of the ball, where their surfaces face each other almost exactly
    i_squeezed = int(torch.nonzero(~particles_is_active)[0, -1])
    particles_is_active[..., i_squeezed] = True
    squeezed_pos = torch.tensor(
        [[PRESSING_BALL_POS[0] + 0.05 * PARTICLE_SIZE, PRESSING_BALL_POS[1], 0.2 * PARTICLE_SIZE]], device=gs.device
    )
    liquid.set_particles_active(particles_is_active)
    liquid.set_particles_pos(squeezed_pos, particles_idx_local=[i_squeezed])
    pillar.set_pos(PILLAR_POS)
    pressing_ball.set_dofs_velocity([0.0, 0.0, -PRESSING_SPEED, 0.0, 0.0, 0.0])

    # The light ball first sinks with the settling fluid before buoyancy lifts it above the surface
    raft_rolls, floating_raft_drafts, block_drafts = [], [], []
    for i_step in range(100):
        scene.step()
        raft_rolls.append(gu.quat_to_xyz(raft.get_quat(), rpy=True, degrees=True)[..., 0])
        if i_step == 9:
            particles_pos_replayed = liquid.get_particles_pos()

        # The liquid never enters the FEM block, whose surface holds it back like a wall. The particles next to a face
        # stand half a particle size off it, so none lies within the block shrunk by that much.
        verts_pos, particles_pos = block.get_verts_pos(), liquid.get_particles_pos()
        block_center = verts_pos.mean(dim=-2, keepdim=True)
        assert ((particles_pos - block_center).abs().amax(dim=-1) > 0.5 * (BLOCK_SIZE - PARTICLE_SIZE)).all()

        # The pillar holds the liquid back like a wall
        is_in_pillar = ((particles_pos - pillar_pos).abs() < 0.5 * (pillar_size - PARTICLE_SIZE)).all(dim=-1)
        assert not (is_in_pillar & particles_is_active).any()

        # The liquid stays above the plane, the dropped ball pressing it against the plane included, up to the quarter
        # particle size that the coupling lets it approach by
        assert (particles_pos[..., 2] > -0.25 * PARTICLE_SIZE).all()

        # The particle squeezed out from under the pressing ball slows it down without throwing it back up
        assert (pressing_ball.get_pos()[..., 2] < PRESSING_BALL_POS[2]).all()

        # The draft of the block below the free surface of the liquid around it, the surface lying half a particle size
        # above the centers of the topmost particles
        if i_step >= 80:
            offsets = (particles_pos[..., :2] - block_center[..., :2]).abs().amax(dim=-1)
            is_around = (offsets > 0.5 * BLOCK_SIZE + PARTICLE_SIZE) & (offsets < 0.5 * BLOCK_SIZE + 3 * PARTICLE_SIZE)
            heights_around = torch.where(is_around, particles_pos[..., 2], float("-inf"))
            level = heights_around.topk(20, dim=-1).values.mean(dim=-1) + 0.5 * PARTICLE_SIZE
            block_drafts.append(level - verts_pos[..., 2].amin(dim=-1))

            # The untilted raft floats with the draft at which the weight of the liquid it displaces balances its own
            raft_aabb = floating_raft.get_AABB()
            raft_lo, raft_center = raft_aabb[..., 0, :], raft_aabb.mean(dim=-2)
            offsets = (particles_pos[..., :2] - raft_center[..., None, :2]).abs().amax(dim=-1)
            is_around = (offsets > 0.5 * RAFT_SIZE[0] + PARTICLE_SIZE) & (
                offsets < 0.5 * RAFT_SIZE[0] + 3 * PARTICLE_SIZE
            )
            heights_around = torch.where(is_around, particles_pos[..., 2], float("-inf"))
            level = heights_around.topk(20, dim=-1).values.mean(dim=-1) + 0.5 * PARTICLE_SIZE
            floating_raft_drafts.append(level - raft_lo[..., 2])

            # The block rides the waves the other bodies raise, moving vertically with the liquid around it
            verts_lo, verts_hi = verts_pos.amin(dim=-2, keepdim=True), verts_pos.amax(dim=-2, keepdim=True)
            offsets_out = torch.maximum(verts_lo - particles_pos, particles_pos - verts_hi).clamp(min=0.0)
            dists = offsets_out.norm(dim=-1)
            is_near = (dists > 0.0) & (dists < 2 * scene.sph_solver.support_radius)
            particles_vel_z = liquid.get_particles_vel()[..., 2]
            liquid_vel_z = torch.where(is_near, particles_vel_z, 0.0).sum(dim=-1) / is_near.sum(dim=-1)
            assert ((block.get_verts_vel()[..., 2].mean(dim=-1) - liquid_vel_z).abs() < 1e-1).all()
    raft_rolls = torch.stack(raft_rolls)

    # The static fluid pressure must push the light ball (rho well below the fluid rest density) up toward the
    # surface, while the heavy ball (rho well above) must keep sinking: flotation discriminates on the density
    # ratio, which is Archimedes' principle.
    light_z = light_ball.get_pos()[..., 2]
    heavy_z = heavy_ball.get_pos()[..., 2]
    assert (light_z > 0.28).all(), f"Light ball must rise under buoyancy, got z={light_z}"
    assert (heavy_z < 0.22).all(), f"Heavy ball must sink, got z={heavy_z}"
    # The pressure on the tilted raft acts off its center of mass, so the buoyancy torque rocks it about its roll
    # axis. That torque reaches the rigid body through the coupling wrench alone.
    assert (raft_rolls.amax(dim=0) - raft_rolls.amin(dim=0) > 2.0).all(), f"Raft must rock, got rolls={raft_rolls}"
    # The FEM block floats with the draft at which the weight of the liquid it displaces balances its own, up to the
    # smoothing of the surface by the kernel over half a particle size.
    assert_allclose(torch.stack(block_drafts).mean(dim=0), BLOCK_DENSITY_RATIO * BLOCK_SIZE, atol=0.5 * PARTICLE_SIZE)

    # The rollout replays bit for bit, whatever the order in which the threads add up the forces on the rigid bodies
    scene.reset()
    liquid.set_particles_active(particles_is_active)
    liquid.set_particles_pos(squeezed_pos, particles_idx_local=[i_squeezed])
    pillar.set_pos(PILLAR_POS)
    pressing_ball.set_dofs_velocity([0.0, 0.0, -PRESSING_SPEED, 0.0, 0.0, 0.0])
    for _ in range(10):
        scene.step()
    assert_equal(liquid.get_particles_pos(), particles_pos_replayed)
    assert_allclose(
        torch.stack(floating_raft_drafts).mean(dim=0), RAFT_DENSITY_RATIO * RAFT_SIZE[2], atol=0.5 * PARTICLE_SIZE
    )


# On CPU, the test takes several minutes in the configuration of the CI (debug mode, ndarray, one thread per worker)
@pytest.mark.slow("cpu")
@pytest.mark.parametrize("n_envs", [0, pytest.param(2, marks=pytest.mark.required)])
def test_hibernation(n_envs, show_viewer):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-2,
            substeps=10,
            gravity=(0.0, 0.0, -9.81),
        ),
        rigid_options=gs.options.RigidOptions(
            use_hibernation=True,
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=0.02,
            lower_bound=(-0.55, -0.25, 0.0),
            upper_bound=(0.55, 0.25, 1.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, -1.5, 1.0),
            camera_lookat=(0.0, 0.0, 0.2),
            camera_fov=40,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.3, 0.4, 0.3),
            pos=(-0.35, 0.0, 0.15),
        ),
        material=gs.materials.SPH.Liquid(
            sampler="regular",
        ),
    )
    ball = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=0.06,
            pos=(0.35, 0.0, 0.06),
        ),
        material=gs.materials.Rigid(
            rho=200.0,
        ),
    )
    # The island partition, which hibernation builds on, only engages when the scene holds at least two free
    # bodies; this bystander rests dry on the floor for the whole scenario.
    scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=0.06,
            pos=(0.0, 0.0, 0.06),
        ),
        material=gs.materials.Rigid(
            rho=2000.0,
        ),
    )
    scene.build(n_envs=n_envs)

    for _ in range(15):
        scene.step()

    # The dry resting ball must have hibernated, otherwise the scenario would validate flotation instead of the
    # wake-up on coupling forces.
    is_ball_hibernated = qd_to_numpy(scene.rigid_solver.dyn_state.links.is_hibernated, transpose=True)
    assert is_ball_hibernated[..., ball.links[0].idx].all()

    # Dropping the fluid onto the hibernated ball must wake it through the coupling forces alone: there is no awake body
    # around to collide with, so with the ball left asleep the fluid pressure would be silently discarded and the ball
    # would stay frozen on the floor instead of floating up. The fluid starts above the ball, liquid moved inside a
    # coupled body being unsupported.
    liquid.set_position((0.35, 0.0, 0.29))
    for _ in range(40):
        scene.step()
    ball_z = ball.get_pos()[..., 2]
    assert (ball_z > 0.15).all(), f"Submerged ball must wake up and float, got z={ball_z}"
