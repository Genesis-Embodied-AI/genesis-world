import numpy as np
import pytest
import torch

import trimesh

import genesis as gs
import genesis.utils.geom as gu
from genesis.utils.misc import qd_to_numpy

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
def test_initial_liquid_exclusion(n_envs, show_viewer):
    PARTICLE_SIZE = 0.02
    BALL_RADIUS = 0.06
    BOX_SIZE = (0.1, 0.1, 0.04)

    scene = gs.Scene(
        sph_options=gs.options.SPHOptions(
            particle_size=PARTICLE_SIZE,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.45, -0.75, 0.53),
            camera_lookat=(0.0, 0.0, 0.15),
        ),
        show_viewer=show_viewer,
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.15),
            size=(0.4, 0.3, 0.3),
        ),
        material=gs.materials.SPH.Liquid(),
    )
    # The bottom layer rests exactly half a spacing above this floor. Only the ball and tilted box should displace any
    # liquid, even when storing the resting height rounds it down.
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, -0.5 * PARTICLE_SIZE),
            fixed=True,
            size=(0.4, 0.3, PARTICLE_SIZE),
        ),
    )
    ball = scene.add_entity(
        gs.morphs.Sphere(
            pos=(-0.1, 0.0, 0.15),
            radius=BALL_RADIUS,
        ),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            pos=(0.1, 0.0, 0.15),
            euler=(30.0, 0.0, 0.0),
            size=BOX_SIZE,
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
    assert_equal(~liquid.get_particles_active().bool(), is_removed)
    assert_equal(liquid.get_particles_pos()[is_removed], particles_pos[is_removed])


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
    box.set_pos(pos=(0.0, 0.0, narrow_gap + 0.5 * SIDE), envs_idx=[3, 4])
    drop.set_particles_active(actives=[[True, False]] * 3, envs_idx=[1, 2, 3])
    drop.set_particles_pos(
        poss=[[[0.0, 0.0, height]] for height in (GAP - offset, GAP + offset, 0.5 * narrow_gap)],
        particles_idx_local=[0],
        envs_idx=[1, 2, 3],
    )
    drop.set_particles_pos(
        poss=[[x, 0.0, 0.5 * narrow_gap] for x in (-0.75 * PARTICLE_SIZE, 0.75 * PARTICLE_SIZE)],
        envs_idx=4,
    )
    box.set_dofs_velocity(velocity=[0.0, 0.0, -SPEED, 0.0, 0.0, 0.0])
    scene.step()
    box_vel = box.get_vel()
    drop_vel = drop.get_particles_vel()
    assert_equal(drop_vel[0], 0.0)
    assert_equal(box_vel[0, 2], -SPEED)
    # All contacts must slow the box in this step without reversing it. The floor stops the squeezed drop
    assert ((-SPEED < box_vel[1:, 2]) & (box_vel[1:, 2] < 0.0)).all()
    assert drop_vel[1, 0, 2] < 0.0
    # Projecting a particle back to the face must preserve the contact impulse. At 0.5 m/s, 1e-6 m/s allows two parts
    # per million of the impact speed even for components near zero.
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
    box.set_pos(pos=(0.0, 0.0, 3 * GAP + 0.5 * SIDE))
    drop.set_particles_active(actives=[[True, False]] * 5)
    drop.set_particles_pos(
        poss=[[[0.0, 0.0, 3 * GAP - distance * PARTICLE_SIZE]] for distance in (1.0, 1.1, 1.2, 1.5, 1.9)],
        particles_idx_local=[0],
    )
    box.set_dofs_velocity(velocity=[0.0, 0.0, -speed, 0.0, 0.0, 0.0])
    scene.step()
    z = drop.get_particles_pos()[:, 0, 2]
    bottom = box.get_pos()[:, 2] - 0.5 * SIDE
    assert (z < bottom).all()
    vz = drop.get_particles_vel()[:, 0, 2]
    # At 25-35 m/s, 1e-5 m/s covers a few fp32 rounding units in the impact velocities
    assert_allclose(vz[:3], box.get_vel()[:3, 2], atol=1e-5)
    # The 10 mm gap comes from subtracting world positions, so bound the error in meters
    assert_allclose(bottom[:3] - z[:3], 0.5 * PARTICLE_SIZE, atol=1e-6)
    assert_equal(vz[3:], 0.0)
    assert_allclose(box.get_vel()[:, 2] + ratio * vz, -speed, atol=1e-5)

    # Off-center impact transfers angular momentum about the center of the box. The velocity of the contact point
    # includes the resulting rotation.
    scene.reset()
    arm = 0.5 * PARTICLE_SIZE
    speed = 1.75 * PARTICLE_SIZE / scene.dt
    box.set_pos(pos=(0.0, 0.0, 3 * GAP + 0.5 * SIDE))
    drop.set_particles_active(actives=[[True, False]] * 5)
    drop.set_particles_pos(poss=[[[arm, 0.0, 3 * GAP - 1.5 * PARTICLE_SIZE]]] * 5, particles_idx_local=[0])
    box.set_dofs_velocity(velocity=[0.0, 0.0, -speed, 0.0, 0.0, 0.0])
    scene.step()
    vz = drop.get_particles_vel()[:, 0, 2]
    spin = box.get_ang()[:, 1]
    assert (vz < 0.0).all()
    # The 35 m/s impact amplifies fp32 rounding in both the rebound speed and the angular impulse
    assert_allclose(vz, box.get_vel()[:, 2] - arm * spin, atol=1e-5)
    assert_allclose(spin, 6 * arm * ratio * vz / SIDE**2, atol=1e-5)

    # Symmetric drops strike opposite faces. The box has no net recoil, so neither particle can keep moving through its
    # face by borrowing the other's inertia.
    scene.reset()
    height = 3 * GAP + 0.5 * SIDE
    box.set_pos(pos=(0.0, 0.0, height))
    offsets = 0.5 * SIDE + np.linspace(0.005, 0.025, 5) * PARTICLE_SIZE
    speed = 0.25 * PARTICLE_SIZE / scene.dt
    drop.set_particles_pos(poss=[[[0.0, 0.0, height - d], [0.0, 0.0, height + d]] for d in offsets])
    drop.set_particles_vel(vels=[[[0.0, 0.0, speed], [0.0, 0.0, -speed]]] * 5)
    scene.step()
    z = drop.get_particles_pos()[:, :, 2] - box.get_pos()[:, 2, None]
    assert (z[:, 0] <= -0.5 * SIDE).all()
    assert (z[:, 1] >= 0.5 * SIDE).all()
    # Opposing impulses at 5 m/s must cancel to within two parts per million of the incident speed
    assert_allclose(box.get_vel()[:, 2], 0.0, atol=1e-5)

    # A drop leaving the underside of a sliding box has no wall pressure to extrapolate. It must accelerate freely,
    # without taking any tangential motion from the box.
    scene.reset()
    scene.sph_solver.set_gravity(gravity=(0.0, 0.0, -9.81))
    drop.set_particles_active(actives=[[True, False]] * 5)
    box.set_pos(pos=(0.0, 0.0, 2 * GAP + 0.5 * SIDE))
    drop.set_particles_pos(poss=[[0.0, 0.0, 2 * GAP - 0.5 * PARTICLE_SIZE]], particles_idx_local=[0])
    box.set_dofs_velocity(velocity=[SPEED, 0.0, 0.0, 0.0, 0.0, 0.0])
    scene.step()
    # A 1e-6 m/s residual limits spurious wall acceleration to about 0.01% of gravity over this step
    assert_allclose(drop.get_particles_vel()[:, 0, :2], 0.0, atol=1e-6)
    assert_allclose(drop.get_particles_vel()[:, 0, 2], -9.81 * scene.dt, atol=1e-6)
    # Gravity acts on the liquid alone. The separating drop carries no load on the box
    assert_allclose(box.get_vel()[:, 2], 0.0, atol=1e-6)


@pytest.mark.required
@pytest.mark.parametrize("fixed", [False, True])
def test_wall_slip_momentum_transfer(fixed, show_viewer, tol):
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
            lower_bound=(-0.45, -0.3, -0.1),
            upper_bound=(0.45, 0.3, 0.2),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.2, -0.9, 0.7),
            camera_lookat=(0.0, 0.0, 0.0),
            camera_fov=42,
        ),
        show_viewer=show_viewer,
    )
    # Different slip lengths coexist on the same boundary type, with gaps wider than the kernel support
    pairs = []
    for slip_length, x in ((None, -0.26), (0.0, 0.0), (0.01, 0.26)):
        plate = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(x, 0.0, -PARTICLE_SIZE),
                fixed=fixed,
                size=(SIDE, SIDE, 2 * PARTICLE_SIZE),
            ),
        )
        liquid = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(x, 0.0, PARTICLE_SIZE),
                size=(2 * PARTICLE_SIZE,) * 3,
            ),
            material=gs.materials.SPH.Liquid(
                mu=VISCOSITY,
                slip_length=slip_length,
                surface_tension=0.0,
            ),
        )
        pairs.append((plate, liquid))

    scene.build(n_envs=2 if fixed else 3)
    for plate, liquid in pairs:
        if fixed:
            # A sample very near the wall still represents a finite volume of liquid
            pos = liquid.get_particles_pos()
            near_mask = pos[1, :, 2] < PARTICLE_SIZE
            pos[1, near_mask, 2] = 0.01 * PARTICLE_SIZE
            liquid.set_particles_pos(pos)
            liquid.set_particles_active(near_mask[None], envs_idx=1)
            liquid.set_velocity(vels=(SPEED, 0.0, 0.0))
        else:
            plate.set_dofs_velocity(velocity=[SPEED, 0.0, 0.0, 0.0, 0.0, 0.0], envs_idx=[0, 1])
            plate.set_dofs_velocity(velocity=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0], envs_idx=2)
            liquid.set_velocity(vels=(SPEED, 0.0, 0.0), envs_idx=1)

    scene.step()
    for plate, liquid in pairs:
        slip_length = liquid.material.slip_length
        vel = liquid.get_particles_vel()
        pos = liquid.get_particles_pos()
        near_mask = pos[0, :, 2] < PARTICLE_SIZE
        if fixed:
            # At half a spacing the plane integral of the cubic kernel is 0.4875 / d
            loss = 0.0
            if slip_length is not None:
                rate = 2 * VISCOSITY * 0.4875 / (PARTICLE_SIZE * (0.5 * PARTICLE_SIZE + slip_length))
                loss = SPEED * scene.dt * rate / (1 + scene.dt * rate)
            # The discrete wall samples approximate the continuous plane integral, so allow 1% in the viscous loss
            assert_allclose(SPEED - vel[0, near_mask, 0], loss, rtol=0.01, atol=tol)
            assert_allclose(vel[0, ~near_mask, 0], SPEED, tol=tol)

            # At contact the wall weight is below 1 / d and the wet half-layer is centered at d / 4
            if slip_length is None:
                assert_allclose(vel[1, near_mask, 0], SPEED, tol=tol)
            else:
                max_rate = 2 * VISCOSITY / (PARTICLE_SIZE * (0.25 * PARTICLE_SIZE + slip_length))
                speed = vel[1, near_mask, 0]
                assert ((speed > SPEED / (1 + scene.dt * max_rate)) & (speed < SPEED)).all()
        else:
            if slip_length is None:
                assert_allclose(vel[0], 0.0, atol=tol)
                assert_allclose(vel[2], 0.0, atol=tol)
            else:
                assert (vel[0, near_mask, 0] > 0.0).all()
            assert_allclose(vel[0, ~near_mask], 0.0, atol=tol)
            assert_allclose(vel[1, :, 0], SPEED, tol=tol)
            mass_ratio = liquid.get_mass() / plate.get_mass()
            momentum = plate.get_vel()[:, 0] + mass_ratio * vel[..., 0].mean(dim=1)
            assert_allclose(momentum[0], SPEED, tol=tol)
            assert_allclose(momentum[1], SPEED * (1.0 + mass_ratio[1]), tol=tol)
            arm = pos[2] - pos[2].mean(dim=0)
            spin = torch.linalg.cross(arm, vel[2])[:, 2].mean()
            if slip_length is not None:
                assert spin > 0.0
            assert_allclose(6 * mass_ratio[2] * spin / SIDE**2 + plate.get_ang()[2, 2], 1.0, tol=tol)


@pytest.mark.required
def test_drop_retention(show_viewer, tol):
    SPACING = 0.003
    SIDE = 0.02
    RETENTION = 0.1
    TENSION = 0.0728
    SPEED = 0.2
    SLOW_SPEED = 0.0001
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
            camera_pos=(0.02, -0.12, 0.06),
            camera_lookat=(0.0, 0.0, 0.003),
        ),
        show_viewer=show_viewer,
    )
    pairs = []
    for fixed, x in ((False, -0.02), (True, 0.02)):
        box = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(x, 0.0, 0.0),
                fixed=fixed,
                size=(SIDE,) * 3,
            ),
            material=gs.materials.Rigid(
                sph_drop_retention=RETENTION,
            ),
        )
        drop = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(x, 0.0, 0.02),
                size=(SPACING,) * 3,
            ),
            material=gs.materials.SPH.Liquid(
                mu=0.0,
                surface_tension=TENSION,
            ),
        )
        pairs.append((box, drop))
    scene.build(n_envs=5)
    gap = 0.4 * SPACING

    # Reversing the slide must not turn a tangent velocity into separation. A small lift must break contact
    heights = torch.tensor([gap, gap, gap, SPACING, gap], dtype=gs.tc_float, device=gs.device)
    velocities = torch.tensor(
        [[SPEED, 0.0, 0.0], [-SPEED, 0.0, 0.0], [SLOW_SPEED, 0.0, 0.0], [SPEED, 0.0, 0.0], [SPEED, 0.0, SLOW_SPEED]],
        dtype=gs.tc_float,
        device=gs.device,
    )
    for box, drop in pairs:
        pos = drop.get_particles_pos()
        pos[:, 0, 2] = SIDE / 2 + heights
        drop.set_particles_pos(pos)
        drop.set_particles_vel(velocities[:, None, :])
    scene.step()
    diameter = SPACING * (6.0 / np.pi) ** (1.0 / 3.0)
    impulse = scene.dt * RETENTION * TENSION * diameter
    for box, drop in pairs:
        vel = drop.get_particles_vel()[:, 0]
        speed = SPEED - impulse / drop.get_mass()[0]
        assert_allclose(vel[:2, 0], [speed, -speed], atol=tol)
        assert_allclose(vel[3:, 0], SPEED, atol=tol)
        assert_allclose(vel[:, 2], [0.0, 0.0, 0.0, 0.0, SLOW_SPEED], atol=tol)
        if box.base_link.is_fixed:
            assert_allclose(vel[2], 0.0, atol=tol)
        else:
            recoil = impulse / box.get_mass()
            arm = SIDE / 2 + gap
            spin = 6 * arm * recoil / SIDE**2
            box_vel = box.get_vel()[:, 0]
            box_ang = box.get_ang()[:, 1]
            # The recoil is smaller than the absolute tolerance in single precision
            assert_allclose(box_vel[:2], [recoil, -recoil], rtol=tol)
            assert_allclose(box_ang[:2], [spin, -spin], rtol=tol)
            assert vel[2, 0] >= box_vel[2] + arm * box_ang[2] - tol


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
    drops.set_particles_active(actives=[[True, False]], envs_idx=0)
    drops.set_particles_pos(poss=[[[x, OFFSET, 0.0], [-x, OFFSET, 0.0]]] * 2)
    drops.set_particles_vel(vels=[[[-SPEED, 0.0, 0.0], [SPEED, 0.0, 0.0]]] * 2)
    vel_init = drops.get_particles_vel()[0, 0]
    scene.step()

    pos = drops.get_particles_pos()
    local = gu.inv_transform_by_trans_quat(pos[:, 0], trans=box.get_pos(), quat=box.get_quat())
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
def test_rotating_wall_contact_detection(use_mesh, show_viewer):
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
        morph = gs.morphs.MeshSet(
            files=(trimesh.creation.box((SIDE,) * 3),),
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
    box.set_dofs_velocity(velocity=[0.0, 0.0, 0.0, 0.0, 0.0, 20.0])
    drop.set_particles_pos(poss=[[[SIDE / 2 + 0.00002, 0.0, 0.0]]] * 2)
    drop.set_particles_vel(vels=[[[0.0, speed, 0.0]] for speed in (-1.0, 1.0)])
    scene.step()

    local = gu.inv_transform_by_trans_quat(drop.get_particles_pos()[:, 0], trans=box.get_pos(), quat=box.get_quat())
    assert (local[:, 0] >= SIDE / 2).all()
    assert_equal(box.get_vel()[1], 0.0)
    ratio = drop.get_mass() / box.get_mass()
    # Normalize the momentum error by box mass and limit it to one millionth of the incident speed
    assert_allclose(
        box.get_vel()[0] + ratio[0] * drop.get_particles_vel()[0, 0], [0.0, -ratio[0].item(), 0.0], atol=1e-6
    )


@pytest.mark.required
def test_film_compression_onset(show_viewer, tol):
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
    scene.build(n_envs=5)
    OFFSETS = (-0.00145, 0.00145)
    layer = [[x, y, 0.0018] for x in OFFSETS for y in OFFSETS]
    corner = [[x, y, 0.0018] for x in (0.012, 0.0149) for y in OFFSETS]
    edge = [[x, y, 0.0015] for y in (-0.011, -0.0081) for x in (0.0045, 0.0016)]
    water.set_particles_pos(poss=[layer, layer, corner, corner, edge])
    # In the open corners a side face tilts five degrees toward the floor. Start outside and inside the range of a
    # single drop. Both faces finish at the same position, over half a spacing from each particle.
    box.set_pos(pos=[[0.0, 0.0, 0.011], [0.0009, 0.0, 0.011]], envs_idx=[2, 3])
    box.set_quat(quat=gu.euler_to_quat(euler_xyz=(0.0, 5.0, 0.0)), envs_idx=[2, 3])
    # The last patch straddles a rotated edge. One particle barely reaches the lid at the start of compression.
    box.set_pos(pos=(0.0, 0.0, 0.01631), envs_idx=4)
    box.set_quat(quat=gu.euler_to_quat(euler_xyz=(0.0, 0.0, 15.0)), envs_idx=4)
    # The parallel gaps both exceed the unloaded layer width of 3.722 mm at midstep. Only the second plate compresses
    # the layer before the end of the step.
    box.set_dofs_velocity(
        velocity=[
            [0.0, 0.0, -0.25, 0.0, 0.0, 0.0],
            [0.0, 0.0, -0.5, 0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.05, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -2.0, 0.0, 0.0, 0.0],
        ]
    )
    scene.step()

    vel = box.get_vel()
    assert_equal(vel[0, 2], -0.25)
    assert -0.5 < vel[1, 2] < 0.0
    assert_allclose(vel[2:4, 0], [0.5, 0.05], tol=tol)
    water_vel = water.get_particles_vel()
    # The film forces should cancel to within 1e-6 m/s, two parts per million of the faster plate speed
    assert_allclose(water_vel[:4], 0.0, atol=1e-6)

    # The frictionless floor supplies no horizontal impulse as the lid squeezes the patch.
    assert -2.0 < vel[4, 2] < 0.0
    recoil = water.get_mass()[4] / box.get_mass() * water_vel[4, :, :2].mean(dim=0)
    assert_allclose(vel[4, :2] + recoil, 0.0, tol=tol)


@pytest.mark.required
def test_fluid_rigid_momentum_conservation(show_viewer, tol):
    SPACING = 0.003
    SIDE = 7 * SPACING
    WIDTH = 11 * SPACING
    SPEED = 1.5
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.002,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=SPACING,
            lower_bound=(-0.1, -0.1, -0.1),
            upper_bound=(0.1, 0.1, 0.1),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.06, -0.14, 0.05),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    plate = scene.add_entity(
        morph=gs.morphs.Box(
            size=(WIDTH, WIDTH, 2 * SPACING),
        ),
        material=gs.materials.Rigid(
            rho=100.0,
            coup_friction=0.0,
        ),
    )
    water = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.5 * SIDE + 4 * SPACING),
            size=(SIDE,) * 3,
        ),
        material=gs.materials.SPH.Liquid(
            mu=0.0,
            surface_tension=0.0,
        ),
    )
    scene.build(n_envs=2)
    pos = water.get_particles_pos()
    pos[1, :, 0] += 1.5 * SPACING
    water.set_particles_pos(pos)
    water.set_velocity(vels=(0.0, 0.0, -SPEED))

    mass = water.get_mass()
    vel = water.get_particles_vel()
    momentum = mass[:, None] * vel.mean(dim=1)
    angular = torch.linalg.cross(pos, vel).mean(dim=1)
    energy = 0.5 * mass * SPEED**2
    for _ in range(10):
        scene.step()
        vel = water.get_particles_vel()
        total = mass[:, None] * vel.mean(dim=1) + plate.get_mass() * plate.get_vel()
        assert_allclose((total - momentum) / (mass[:, None] * SPEED), 0.0, tol=tol)
        kinetic = 0.5 * mass * vel.square().sum(dim=-1).mean(dim=1) + plate.get_kinetic_energy()
        assert (kinetic <= (1.0 + tol) * energy).all()
    assert (plate.get_vel()[:, 2] < 0.0).all()
    # The offset load turns the plate about y. Subtract the orbital momenta to recover its spin from I_y / m
    transferred = angular - torch.linalg.cross(water.get_particles_pos(), vel).mean(dim=1)
    spin = (mass / plate.get_mass())[:, None] * transferred - torch.linalg.cross(plate.get_pos(), plate.get_vel())
    inertia = (WIDTH**2 + (2 * SPACING) ** 2) / 12
    assert_allclose((plate.get_ang()[:, 1] * inertia - spin[:, 1]) / (WIDTH * SPEED), 0.0, tol=tol)


@pytest.mark.required
def test_pressure_moment_arm(show_viewer):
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
    # Raise half the patches clear of the floor and rotate them together with their boxes
    n_patches = len(centers)
    scene.build(n_envs=2 * n_patches)
    rotating = slice(n_patches, None)
    box.set_pos(pos=(0.0, 0.0, SIDE / 2 + 0.01), envs_idx=rotating)
    centers = centers.repeat(2, 1)
    centers[rotating, 2] += 0.01
    axis = torch.arange(-1, 2, dtype=gs.tc_float, device=gs.device) * (0.95 * SPACING)
    pos = centers[:, None, :] + torch.cartesian_prod(axis, axis, axis)
    water.set_particles_pos(pos)
    omega = torch.tensor([0.25, 0.5, -0.75], dtype=gs.tc_float, device=gs.device)
    arm = pos[rotating] - box.get_pos()[rotating, None, :]
    water.set_particles_vel(vels=torch.linalg.cross(omega.expand_as(arm), arm), envs_idx=rotating)
    box.set_dofs_velocity(velocity=[0.0, 0.0, 0.0, 0.25, 0.5, -0.75], envs_idx=rotating)
    scene.step()

    # Each symmetric patch pushes through its center. Recover the line of action from I / m = SIDE^2 / 6
    vel = box.get_dofs_velocity()
    vel[rotating, 3:] -= omega
    assert (vel[:, 2] > 0.0).all()
    arm = torch.stack((-vel[:, 4], vel[:, 3]), dim=1) * (SIDE**2 / 6) / vel[:, 2:3]
    # An absolute 1e-6 m bound resolves shifts below 0.04% of the spacing even for a centered patch
    assert_allclose(arm, centers[:, :2], atol=1e-6)


@pytest.mark.required
def test_contact_impulse_isolation(show_viewer, tol):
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
            lower_bound=(-0.10, -0.05, -0.05),
            upper_bound=(0.10, 0.05, 0.1),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -0.23, 0.09),
            camera_lookat=(0.0, 0.0, 0.011),
        ),
        show_viewer=show_viewer,
    )
    # Reverse both the rigid insertion order and the order of the two layers under the drop
    pairs = []
    for x in (-0.045, 0.045):
        plates = ((-0.009, 0.012), (-0.0015, SPACING))
        box_morph = gs.morphs.Box(
            pos=(x, 0.0, 0.0035 + SIDE / 2),
            size=(SIDE,) * 3,
        )
        if x < 0:
            box = scene.add_entity(
                morph=box_morph,
            )
        for height, thickness in plates if x < 0 else reversed(plates):
            scene.add_entity(
                morph=gs.morphs.Box(
                    pos=(x, 0.0, height),
                    fixed=True,
                    size=(0.07, 0.07, thickness),
                ),
            )
        if x > 0:
            box = scene.add_entity(
                morph=box_morph,
            )
        drop = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(x, 0.0, 0.04),
                size=(SPACING,) * 3,
            ),
            material=gs.materials.SPH.Liquid(
                mu=0.0,
                surface_tension=0.0,
            ),
        )
        pairs.append((x, box, drop))

    GAPS = (0.0058, 0.0064)
    scene.build(n_envs=5)
    for x, box, drop in pairs:
        for i_gap, gap in enumerate(GAPS):
            envs_idx = [2 * i_gap, 2 * i_gap + 1]
            box.set_pos(pos=(x, 0.0, gap + SIDE / 2), envs_idx=envs_idx)
            drop.set_particles_pos(poss=[[x, 0.0, gap - 0.0019]], envs_idx=envs_idx)
            drop.set_particles_vel(vels=[[[speed, 0.0, SPEED]] for speed in (0.0, 1.6)], envs_idx=envs_idx)
        box.set_dofs_velocity(velocity=[0.0, 0.0, -0.12, 0.0, 0.0, 0.0], envs_idx=4)
        drop.set_particles_pos(poss=[[x, 0.0, 0.0014]], envs_idx=4)
    scene.step()
    for _, box, drop in pairs:
        # Only the free box and the incident drop exchange momentum across the air gap
        assert (drop.get_particles_pos()[:, 0, 2] <= box.get_pos()[:, 2] - SIDE / 2).all()
        ratio = drop.get_mass() / box.get_mass()
        expected = SPEED * ratio[:4] / (1.0 + ratio[:4])
        # A relative bound checks the recoil to the same precision at each mass ratio
        assert_allclose(box.get_vel()[:4, 2], expected, rtol=tol)
        # Subtracting the incident speed to recover the much smaller recoil loses precision
        assert_allclose(drop.get_particles_vel()[:4, 0, 2], expected, atol=tol * SPEED)
        # In a filled gap the backing plate must not contribute a second squeeze impulse
        assert_allclose(box.get_vel()[4, 2], -0.12 / (1.0 + ratio[4]), tol=tol)


@pytest.mark.required
# The isolated drop and the row drain at different time scales and need different time steps
@pytest.mark.parametrize("n_drops, gap, dt, rho", [(1, 0.0035, 0.0005, 10000.0), (5, 0.0042, 0.002, 917.0)])
def test_film_drainage_energy_balance(n_drops, gap, dt, rho, show_viewer, tol):
    PARTICLE_SIZE = 0.003
    SIDE = 0.02
    SPEED = 0.2
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=dt,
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
            camera_pos=(0.03, -0.14, 0.08),
            camera_lookat=(0.0, 0.0, 0.01),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, -0.005),
            fixed=True,
            size=(0.09, 0.07, 0.01),
        ),
    )
    pairs = []
    for x, density in ((-0.02, 100.0), (0.02, rho)):
        box = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(x, 0.0, gap + SIDE / 2),
                size=(SIDE,) * 3,
            ),
            material=gs.materials.Rigid(
                rho=density,
            ),
        )
        drop = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(x, 0.0, 0.04),
                size=(PARTICLE_SIZE, n_drops * PARTICLE_SIZE, PARTICLE_SIZE),
            ),
            material=gs.materials.SPH.Liquid(
                mu=0.0,
                surface_tension=0.0,
            ),
        )
        pairs.append((x, box, drop))
    # A drop near the edge of the descending box can drain out of the gap. It starts unloaded and no external work is
    # done. A light box exposes any added liquid mass assigned to a lone drop. In a row of drops, the ends drain first
    # and their neighbors lose pressure support while still sampling both walls.
    offsets = (0.0009, 0.0015, 0.0018) if n_drops == 1 else (0.001,)
    scene.build(n_envs=len(offsets))
    y = (np.arange(n_drops) - n_drops // 2) * PARTICLE_SIZE
    for x, box, drop in pairs:
        drop.set_particles_pos(poss=[[[x + SIDE / 2 - offset, y_i, gap / 2] for y_i in y] for offset in offsets])
        box.set_dofs_velocity(velocity=[0.0, 0.0, -SPEED, 0.0, 0.0, 0.0])
    for _ in range(20):
        scene.step()
        for _, box, drop in pairs:
            # Twice the kinetic energy per unit box mass, including rotation about the box center
            box_speed_sq = box.get_vel().square().sum(dim=-1) + SIDE**2 / 6 * box.get_ang().square().sum(dim=-1)
            drop_speed_sq = drop.get_particles_vel().square().sum(dim=-1).mean(dim=-1)
            assert (box_speed_sq + (drop.get_mass() / box.get_mass()) * drop_speed_sq <= (1.0 + tol) * SPEED**2).all()

    for x, _, drop in pairs:
        assert (drop.get_particles_pos()[..., 0] > x + SIDE / 2).all()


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
        rec_options=gs.recorders.TrajectoryFile(
            filename=str(path),
            mode="exact",
            chunk_size=4,
        )
    )
    scene.build(n_envs=2)

    previous = None
    for i_repeat in range(2):
        scene.reset()
        box.set_dofs_velocity(velocity=[0.1, 0.0, -0.5, 0.0, 0.5, 0.0])
        contacts = []
        for _ in range(10):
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
    # The recording includes the reset state, ten steps and the final frame
    assert len(trajectory) == 12
    replay_box, *_, replay_liquid = trajectory.scene.entities
    trajectory.seek(index=-6)
    for _ in range(5):
        trajectory.scene.step()
    assert_equal(replay_box.get_qpos(), box.get_qpos())
    assert_equal(replay_box.get_dofs_velocity(), box.get_dofs_velocity())
    assert_equal(replay_liquid.get_particles_pos(), liquid.get_particles_pos())
    assert_equal(replay_liquid.get_particles_vel(), liquid.get_particles_vel())


@pytest.mark.required
@pytest.mark.parametrize("n_layers, dt", [(1, 0.0005), (2, 0.0005), (2, 0.002)])
def test_film_pressure_transmission(n_layers, dt, show_viewer, tol):
    SPACING = 0.003
    SIDE = 0.02
    SPEED = 0.2
    # Start a single layer narrower than a free drop, with enough clearance that the particles cannot strike either
    # plate in the first step. Only the pressure in the film can slow down the lid.
    GAP = (1.125 if n_layers == 1 else n_layers) * SPACING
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
            rho=50.0,
        ),
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.04),
            size=(3 * SPACING, 3 * SPACING, n_layers * SPACING),
        ),
        material=gs.materials.SPH.Liquid(
            mu=0.0,
            surface_tension=0.0,
        ),
    )
    scene.build(n_envs=4)

    # Leave an air gap in the first environment. In the last, load one corner so that the torques reinforce each other.
    # The light lid makes its angular response significant in a single step.
    pos = liquid.get_particles_pos()
    pos[:, :, 2] -= 0.04 - GAP / 2
    upper_mask = pos[0, :, 2] > GAP - SPACING
    pos[0, upper_mask, 0] += 0.035
    pos[0, upper_mask, 2] += 0.015
    # Leave the outer row half a millimeter inside the lid
    pos[3, :, :2] += SIDE / 2 - SPACING - 0.0005
    liquid.set_particles_pos(pos)
    speeds = (SPEED, SPEED, 0.5 * SPEED, SPEED)
    lid.set_dofs_velocity(velocity=[[0.0, 0.0, -speed, 0.0, 0.0, 0.0] for speed in speeds])
    scene.step()

    # The lid supplies all the energy. Its first impulse must slow it down even if it rebounds
    vel = lid.get_vel()
    assert -SPEED < vel[1, 2] < SPEED
    ang = lid.get_ang()[3]
    # Intersect the line of action with the bottom face of the lid using I / m = SIDE^2 / 6
    arm = (torch.stack((-ang[1], ang[0])) * (SIDE**2 / 6) - SIDE / 2 * vel[3, :2]) / (vel[3, 2] + SPEED)
    # The pressure may shift within the three loaded rows, one spacing either side of the patch center
    assert_allclose(arm, pos[3, :, :2].mean(dim=0), atol=SPACING)
    assert_allclose(ang[0], -ang[1], tol=tol)
    assert vel[3].square().sum() + SIDE**2 / 6 * ang.square().sum() <= (1.0 + tol) * SPEED**2

    # Pressure acts over the wetted area. Using the contact patch of a sphere makes the impulse quadratic in speed. The
    # finite step changes the gap during compression, so allow 1% departure from the initial linear response.
    assert_allclose(vel[1, 2] + SPEED, 2.0 * vel[2, 2] + SPEED, rtol=0.01)

    # Compare at 4 ms, before the lid can reach the lower layer across the air gap
    for _ in range(1, round(0.004 / dt)):
        scene.step()

    # Sampling both walls does not establish a load path through the air
    vel = lid.get_vel()
    assert_allclose(vel[0], [0.0, 0.0, -SPEED], atol=tol)
    assert vel[1, 2] > -SPEED


@pytest.mark.required
@pytest.mark.parametrize("single_mesh", [False, True])
def test_multiwall_contact_resolution(single_mesh, show_viewer, tol):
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
    if single_mesh:
        # A joined corner has one pressure gradient but two independent contact normals
        corner = trimesh.creation.extrude_triangulation(
            vertices=np.array([[-0.04, -0.04], [0.18, -0.04], [0.18, 0.0], [0.0, 0.0], [0.0, 0.18], [-0.04, 0.18]]),
            faces=np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]]),
            height=0.36,
        )
        corner.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        corner.apply_translation([0.0, 0.18, 0.0])
        scene.add_entity(
            morph=gs.morphs.MeshSet(
                files=(corner,),
                fixed=True,
                convexify=False,
                align=False,
                watertighten=None,
            ),
        )
    else:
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

    # Sliding into the corner along one wall must not launch the liquid away from it
    drops.set_particles_pos(poss=[[GAP, -0.06, GAP], [GAP, 0.06, GAP]])
    drops.set_particles_vel(vels=[[-0.5, 0.2, 0.0], [0.0, -0.2, -0.5]])
    scene.step()
    assert_allclose(drops.get_particles_vel(), [[0.0, 0.2, 0.0], [0.0, -0.2, 0.0]], tol=tol)

    # A drop can start outside the contact layer and still cross a face in one step. Only the first drop reaches the
    # floor. Keep the tangential displacement of both.
    drops.set_particles_pos(poss=[[0.08, -0.06, 0.012], [0.08, 0.06, 0.012]])
    drops.set_particles_vel(vels=[[0.0, 0.2, -16.0], [0.0, 0.2, -8.0]])
    scene.step()
    assert_allclose(drops.get_particles_vel(), [[0.0, 0.2, 0.0], [0.0, 0.2, -8.0]], atol=tol)
    # Measure contact gaps in particle diameters, independent of the wall's position in the scene
    gap_tol = tol * PARTICLE_SIZE
    assert_allclose(drops.get_particles_pos(), [[0.08, -0.0598, 0.01], [0.08, 0.0602, 0.004]], atol=gap_tol)
    scene.step()
    assert (drops.get_particles_pos()[:, 2] >= -gap_tol).all()

    # Start beyond both walls' kernel support. The first path crosses the corner and the full wall thickness. The other
    # passes just beyond the floor edge.
    drops.set_particles_pos(poss=[[0.08, -0.06, 0.06], [0.08, 0.19, 0.06]])
    drops.set_particles_vel(vels=[[-140.0, 0.2, -120.0], [0.0, -0.2, -120.0]])
    scene.step()
    assert_allclose(drops.get_particles_vel(), [[0.0, 0.2, 0.0], [0.0, -0.2, -120.0]], atol=tol)
    assert_allclose(drops.get_particles_pos(), [[0.01, -0.0598, 0.01], [0.08, 0.1898, -0.06]], atol=gap_tol)


@pytest.mark.required
@pytest.mark.parametrize(
    "n_drops, rho, width, offset, height, speed",
    [
        (1, 2500.0, 0.06, 0.02, 0.032, 12.0),
        (5, 10.0, 0.06, 0.0, 0.032, 12.0),
        (1, 250.0, 0.14, 0.04, 0.0085, 0.5),
    ],
)
def test_moving_plate_impact(n_drops, rho, width, offset, height, speed, show_viewer, tol):
    SPACING = 0.01
    GRAVITY = 9.81
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.003,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=SPACING,
            lower_bound=(-0.3, -0.1, -0.1),
            upper_bound=(0.3, 0.1, 0.1),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.07, -0.63, 0.34),
            camera_lookat=(0.0, 0.0, 0.018),
        ),
        show_viewer=show_viewer,
    )
    # Compare identical primitive and mesh plates for a fast crossing, simultaneous impacts on a light plate and a drop
    # already within the contact layer.
    pairs = []
    for x, use_mesh in ((-0.1, False), (0.1, True)):
        size = (width, 0.06, 0.008)
        if not use_mesh:
            morph = gs.morphs.Box(
                pos=(x, 0.0, 0.0),
                size=size,
            )
        else:
            morph = gs.morphs.MeshSet(
                files=(trimesh.creation.box(size),),
                pos=(x, 0.0, 0.0),
                watertighten=None,
                convexify=False,
                align=False,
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
                pos=(x, 0.0, 0.032),
                size=(SPACING, n_drops * SPACING, SPACING),
            ),
            material=gs.materials.SPH.Liquid(
                mu=0.0,
                surface_tension=0.0,
            ),
        )
        pairs.append((plate, drop))

    scene.build(n_envs=3)
    for plate, drop in pairs:
        plate.set_dofs_velocity(velocity=[0.0, 0.0, 0.4, 0.0, 0.0, 0.0], envs_idx=slice(0, 2))
        pos = drop.get_particles_pos()
        pos[1, :, 0] += offset
        pos[:2, :, 2] = height
        # The last plate and its liquid fall freely together, already within the contact layer
        pos[2, :, 2] = 0.004 + 0.45 * SPACING
        drop.set_particles_pos(pos)
        drop.set_velocity(vels=(0.3, 0.0, -speed), envs_idx=slice(0, 2))

    scene.step()
    for plate, drop in pairs:
        mass_ratio = (drop.get_mass() / plate.get_mass())[:2]
        assert (drop.get_particles_pos()[..., 2] > plate.get_pos()[:, None, 2] + 0.004).all()
        # In a freely falling frame gravity produces neither relative motion nor a pressure load
        velocities = drop.get_particles_vel()
        plate_vel = plate.get_vel()
        velocities[..., 2] += GRAVITY * scene.dt
        plate_vel[:, 2] += GRAVITY * scene.dt
        assert_allclose(velocities[2], 0.0, tol=tol)
        assert_allclose(plate_vel[2], 0.0, tol=tol)
        relative_momentum = plate_vel[:2, 2] - 0.4 + mass_ratio * (velocities[:2, :, 2].mean(dim=1) + speed)
        assert_allclose(relative_momentum / (1.0 + mass_ratio), 0.0, tol=tol)
        if n_drops == 1:
            inertia_per_mass = (width**2 + 0.008**2) / 12.0
            arm = torch.tensor([0.0, offset], dtype=gs.tc_float, device=gs.device)
            delta_vel = (speed + 0.4) / (1.0 + mass_ratio * (1.0 + arm.square() / inertia_per_mass))
            assert_allclose(velocities[:2, 0, 0], 0.3, tol=tol)
            assert_allclose(velocities[:2, 0, 1], 0.0, atol=tol)
            assert_allclose(velocities[:2, 0, 2], -speed + delta_vel, tol=tol)
            assert_allclose(plate.get_ang()[:2, 1] * inertia_per_mass, arm * mass_ratio * delta_vel, atol=tol)
        else:
            speed_sq = plate_vel[:2].square().sum(dim=-1) + mass_ratio * velocities[:2].square().sum(dim=-1).mean(dim=1)
            assert (speed_sq <= 0.4**2 + mass_ratio * (speed**2 + 0.3**2)).all()


@pytest.mark.required
@pytest.mark.precision("32")
def test_wall_pressure_translation_invariance(show_viewer, tol):
    PARTICLE_SIZE = 0.01
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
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
            camera_pos=(0.09, -0.17, 0.10),
            camera_lookat=(0.0, 0.0, 0.03),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, -0.01),
            fixed=True,
            size=(0.24, 0.24, 0.02),
        ),
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.04),
            size=(0.05,) * 3,
        ),
        material=gs.materials.SPH.Liquid(),
    )
    scene.build(n_envs=2)

    # Just inside the support radius the integrated wall volume can round to zero in float32. Translating the compressed
    # liquid along a flat face by one particle spacing must preserve its pressure response.
    pos = liquid.get_particles_pos()
    pos -= pos.mean(dim=1, keepdim=True)
    pos *= 0.99
    vel = -8.0 * pos
    pos[1, :, 0] -= PARTICLE_SIZE
    pos[..., 2] += 1.69 * PARTICLE_SIZE - pos[..., 2].min()
    liquid.set_particles_pos(pos)
    liquid.set_particles_vel(vel)
    scene.step()

    # The pressure impulse opposes compression in both environments
    delta_vel = liquid.get_particles_vel() - vel
    assert ((delta_vel * vel).sum(dim=(1, 2)) < 0.0).all()
    assert_allclose(delta_vel[0], delta_vel[1], tol=tol)


@pytest.mark.required
@pytest.mark.parametrize("layered", [False, True])
def test_mesh_seam_contact_continuity(layered, show_viewer, tol):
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
        floor = gs.morphs.MeshSet(
            files=(trimesh.util.concatenate((lower, plate)),),
            pos=(0.0, 0.0, -0.003),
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
        # Bound gaps relative to the particle diameter equally on both sides of the seam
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
    drop.set_particles_vel(vels=[[0.0, 0.0, -SPEED], [0.0, 0.0, 0.0]])
    box.set_dofs_velocity(velocity=[0.0, 0.0, -SPEED, 0.0, 0.0, 0.0])
    scene.step()

    # Clipping the half-space to the liquid domain must leave the plane's contact normal vertical
    assert_allclose(drop.get_particles_vel()[0], 0.0, atol=tol)
    # Scale the allowable drift by the particle diameter even far from the origin
    assert_allclose(drop.get_particles_pos()[0], pos[0], atol=tol * PARTICLE_SIZE)
    # The second drop is squeezed between nearly parallel faces. The reaction must slow the box without launching it as
    # the two normals approach opposite directions.
    assert -SPEED < box.get_vel()[2] < 0.0
    assert drop.get_particles_vel()[1, 1] > 0.0

    # A film already in a narrow gap starts unloaded. Closing the gap stores compression, which unloads when the box
    # stops. Moving the sample to another gap must discard that history.
    scene.reset()
    box.set_quat(quat=(1.0, 0.0, 0.0, 0.0))
    drop.set_particles_pos(pos)
    scene.step()
    assert_allclose(box.get_vel(), 0.0, atol=tol)
    box.set_dofs_velocity(velocity=[0.0, 0.0, -SPEED, 0.0, 0.0, 0.0])
    scene.step()
    box.zero_all_dofs_velocity()
    compressed = scene.get_state()
    scene.step()
    rebound = box.get_vel()
    assert 0.0 < rebound[2] < SPEED
    box.zero_all_dofs_velocity()
    drop.set_particles_pos(poss=[[0.5 * GAP, 0.0, 0.5 * GAP]], particles_idx_local=[1])
    scene.step()
    assert_allclose(box.get_vel(), 0.0, atol=tol)

    # Restoring the compressed drop and moving an unrelated one must preserve the rebound.
    scene.reset(compressed)
    drop.set_particles_pos(poss=pos[0], particles_idx_local=[0])
    scene.step()
    assert_equal(box.get_vel(), rebound)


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
        vis_options=gs.options.VisOptions(
            debug=True,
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
            pos=(0.0, 0.0, 0.25),
            size=(0.5, 0.5, 0.5),
        ),
        material=gs.materials.SPH.Liquid(
            sampler="regular",
        ),
    )
    light_ball = scene.add_entity(
        morph=gs.morphs.Sphere(
            pos=(-0.12, 0.0, 0.25),
            radius=BALL_RADIUS,
        ),
        material=gs.materials.Rigid(
            rho=200.0,
        ),
    )
    heavy_ball = scene.add_entity(
        morph=gs.morphs.Sphere(
            pos=(0.12, 0.0, 0.25),
            radius=BALL_RADIUS,
        ),
        material=gs.materials.Rigid(
            rho=1500.0,
        ),
    )
    # This ball starts above the liquid, falls into it and comes to rest on the plane, pressing the liquid under it
    dropped_ball = scene.add_entity(
        morph=gs.morphs.Sphere(
            pos=(-0.13, -0.13, 0.5 + BALL_RADIUS + PARTICLE_SIZE),
            radius=BALL_RADIUS,
        ),
        material=gs.materials.Rigid(
            rho=1500.0,
        ),
    )
    # This ball starts just above the plane and is thrown down onto it, squeezing a particle placed under it
    pressing_ball = scene.add_entity(
        morph=gs.morphs.Sphere(
            pos=PRESSING_BALL_POS,
            radius=BALL_RADIUS,
        ),
        material=gs.materials.Rigid(
            rho=1500.0,
        ),
    )
    raft = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.12, 0.25),
            euler=(30.0, 0.0, 0.0),
            size=RAFT_SIZE,
        ),
        material=gs.materials.Rigid(
            rho=200.0,
        ),
    )
    floating_raft = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.15, 0.15, 0.505 + 0.5 * RAFT_SIZE[2]),
            size=RAFT_SIZE,
        ),
        material=gs.materials.Rigid(
            rho=RAFT_DENSITY_RATIO * gs.materials.SPH.Liquid().rho,
        ),
    )
    block = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, -0.13, 0.51 + 0.5 * BLOCK_SIZE),
            size=(BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE),
        ),
        material=gs.materials.FEM.Elastic(
            E=1e5,
            rho=BLOCK_DENSITY_RATIO * gs.materials.SPH.Liquid().rho,
        ),
    )
    # This pillar stands outside of the domain at build, and is moved into the liquid at a corner of the domain after it
    pillar = scene.add_entity(
        gs.morphs.Box(
            pos=(1.0, 0.0, 0.5),
            fixed=True,
            size=PILLAR_SIZE,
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
def test_hibernation_wakeup(n_envs, show_viewer):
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
        vis_options=gs.options.VisOptions(
            debug=True,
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
            pos=(-0.35, 0.0, 0.15),
            size=(0.3, 0.4, 0.3),
        ),
        material=gs.materials.SPH.Liquid(
            sampler="regular",
        ),
    )
    ball = scene.add_entity(
        morph=gs.morphs.Sphere(
            pos=(0.35, 0.0, 0.06),
            radius=0.06,
        ),
        material=gs.materials.Rigid(
            rho=200.0,
        ),
    )
    # The island partition, which hibernation builds on, only engages when the scene holds at least two free
    # bodies; this bystander rests dry on the floor for the whole scenario.
    scene.add_entity(
        morph=gs.morphs.Sphere(
            pos=(0.0, 0.0, 0.06),
            radius=0.06,
        ),
        material=gs.materials.Rigid(
            rho=2000.0,
        ),
    )
    scene.build(n_envs=n_envs)

    for _ in range(10):
        scene.step()

    # Sleep state has no public getter. Without checking it, a floating ball could pass without waking up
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


@pytest.mark.required
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_degenerate_faces_wall_pressure(show_viewer, tol):
    N_SIDES = 16
    DISCS_POS = ((-0.3, 0.0, 0.0), (0.3, 0.0, 0.0))

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=0.02,
            lower_bound=(-1.0, -1.0, -0.5),
            upper_bound=(1.0, 1.0, 1.0),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -1.2, 0.6),
            camera_lookat=(0.0, 0.0, 0.05),
        ),
        show_viewer=show_viewer,
    )
    # A closed disc with an inner ring on its top. The points of the rings of the second disc come in pairs closer than
    # single precision resolves, so that the faces joining them are slivers whose short edge rounds to zero, in the
    # stored corners for the long ones and in the offset of the corners to a particle for those within the inner ring.
    discs = []
    for gaps in ((0.0,), (0.0, 1e-9)):
        angles = np.repeat(np.arange(N_SIDES) * 2.0 * np.pi / N_SIDES, len(gaps))
        radial = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(len(angles))))
        tangential = np.column_stack((-radial[:, 1], radial[:, 0], radial[:, 2]))
        offsets = np.tile(gaps, N_SIDES)[:, None] * tangential
        rings = [radius * radial + offsets + (0.0, 0.0, z) for radius, z in ((0.005, 0.05), (0.2, 0.05), (0.2, -0.05))]
        n = len(angles)
        i, j = np.arange(n), np.roll(np.arange(n), -1)
        faces = [
            np.column_stack((np.full(n, 3 * n), i, j)),
            np.column_stack((np.full(n, 3 * n + 1), 2 * n + j, 2 * n + i)),
        ]
        for k in range(2):
            inner, outer = k * n, (k + 1) * n
            faces += [
                np.column_stack((inner + i, outer + i, outer + j)),
                np.column_stack((inner + i, outer + j, inner + j)),
            ]
        verts = np.concatenate((*rings, ((0.0, 0.0, 0.05), (0.0, 0.0, -0.05))))
        discs.append(trimesh.Trimesh(verts, np.concatenate(faces), process=False))
    liquids = []
    for mesh, pos in zip(discs, DISCS_POS):
        scene.add_entity(
            morph=gs.morphs.MeshSet(
                files=(mesh,),
                pos=pos,
                watertighten=None,
                convexify=False,
                align=False,
                fixed=True,
            ),
        )
        liquids.append(
            scene.add_entity(
                # The liquid starts off the distance at which its particles touch the wall, where rounding alone decides
                # which of them do
                morph=gs.morphs.Box(
                    size=(0.1, 0.1, 0.1),
                    pos=(pos[0], pos[1], 0.103),
                ),
                material=gs.materials.SPH.Liquid(),
            )
        )
    scene.build(n_envs=2)

    # The slivers bound no solid, so both liquids move alike
    for _ in range(3):
        scene.step()
    vel, vel_ref = liquids[1].get_particles_vel(), liquids[0].get_particles_vel()
    assert_allclose(vel, vel_ref, tol=tol)
