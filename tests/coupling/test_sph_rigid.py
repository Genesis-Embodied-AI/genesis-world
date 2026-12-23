import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

import genesis as gs
import genesis.utils.geom as gu
from genesis.utils.misc import qd_to_numpy

from ..utils.assertions import assert_allclose, assert_equal


@pytest.fixture
def boundary_variants():
    # The supports share a local pose. Only the third variant places a plane at the origin.
    models = []
    for height, shape in ((-0.075, "plane"), (0.145, "box"), (0.025, "plane"), (0.05, "plane")):
        mjcf = ET.Element("mujoco")
        world = ET.SubElement(mjcf, "worldbody")
        base = ET.SubElement(world, "body", name="base", pos=f"0 0 {height}")
        support = ET.SubElement(base, "body", name="support", pos="0 0 -0.025")
        size = "0.1 0.1 0.01" if shape == "plane" else "0.03 0.03 0.03"
        ET.SubElement(support, "geom", type=shape, size=size)
        models.append(ET.tostring(mjcf, encoding="unicode"))
    return models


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
