import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

import igl
import trimesh

import genesis as gs
from genesis.engine.interactive_scene import InteractiveScene
from genesis.utils.misc import tensor_to_array
from genesis.utils.morph_generator import link_shell

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.required
def test_particle_constraints(show_viewer, tol):
    GRAVITY = 9.81
    N_STEPS = 5
    # A density that single precision cannot represent
    RHO = 1000.1

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=2e-3,
            substeps=20,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        mpm_options=gs.options.MPMOptions(
            grid_density=64,
            lower_bound=(-1.0, -1.0, 0.0),
            upper_bound=(1.0, 1.0, 1.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, -1.2, 1.0),
            camera_lookat=(0.0, 0.3, 0.35),
            camera_fov=32,
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    scene.add_entity(gs.morphs.Plane())
    rigid_box = scene.add_entity(
        gs.morphs.Box(
            size=(0.12, 0.12, 0.05),
            pos=(0, 0, 0.55),
            fixed=True,
        ),
    )
    mpm_cube = scene.add_entity(
        material=gs.materials.MPM.Elastic(
            E=5e4,
            nu=0.3,
            rho=RHO,
        ),
        morph=gs.morphs.Box(
            size=(0.15, 0.15, 0.15),
            pos=(0, 0, 0.35),
        ),
    )
    # Two copies of one box offset along its local y axis, each placed with its own member pose
    box = trimesh.creation.box(
        extents=(0.04, 0.12, 0.04), transform=trimesh.transformations.translation_matrix((0.0, 0.1, 0.0))
    )
    mpm_mesh_set = scene.add_entity(
        morph=gs.morphs.MeshSet(
            files=(box, box),
            poss=((0.5, 0.5, 0.3), (-0.5, 0.5, 0.3)),
            eulers=((0.0, 0.0, 90.0), (90.0, 0.0, 0.0)),
        ),
        material=gs.materials.MPM.Elastic(
            sampler="regular",
        ),
    )
    moving_box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.05, 0.05, 0.05),
            pos=(0.0, -0.5, 0.85),
        ),
        material=gs.materials.Rigid(
            gravity_compensation=1.0,
        ),
    )
    mpm_follower = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.05, 0.05, 0.05),
            pos=(0.0, -0.5, 0.7),
        ),
        material=gs.materials.MPM.Elastic(),
    )
    # A block held by its middle slab, the particles on either side mirroring each other about it
    mpm_held_block = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.05, 0.05),
            pos=(0.5, -0.5, 0.3),
        ),
        material=gs.materials.MPM.Elastic(
            sampler="regular",
        ),
    )
    scene.build(n_envs=2)

    # The mass of the particles follows the density at the precision of the simulation
    assert_allclose(mpm_cube.get_mass(), mpm_cube.n_particles * scene.mpm_solver.particle_volume_real * RHO, tol=tol)

    # Each member is rotated about its own position: the box offset lands at -x for the member rotated about z and at
    # +z for the one rotated about x, and the long axis follows. A regular lattice spans the box minus one particle.
    particles = mpm_mesh_set.init_particles
    particle_size = mpm_mesh_set.particle_size
    long_span, short_span = 0.12 - particle_size, 0.04 - particle_size
    particles_z90 = particles[particles[:, 0] > 0.0]
    particles_x90 = particles[particles[:, 0] < 0.0]
    assert_allclose(particles_z90.mean(axis=0), (0.4, 0.5, 0.3), tol=tol)
    assert_allclose(np.ptp(particles_z90, axis=0), (long_span, short_span, short_span), tol=tol)
    assert_allclose(particles_x90.mean(axis=0), (-0.5, 0.5, 0.4), tol=tol)
    assert_allclose(np.ptp(particles_x90, axis=0), (short_span, short_span, long_span), tol=tol)
    # The visual mesh carries the same member poses
    assert_allclose(mpm_mesh_set.vmesh.verts.min(axis=0), (-0.52, 0.48, 0.28), tol=tol)
    assert_allclose(mpm_mesh_set.vmesh.verts.max(axis=0), (0.46, 0.52, 0.46), tol=tol)
    # Positioning the set as a whole moves the mean member position there, keeping the members' layout
    mpm_mesh_set.set_position((0.0, 0.5, 0.5))
    assert_allclose(mpm_mesh_set.get_particles_pos(), particles + (0.0, 0.0, 0.2), tol=tol)

    # Test get_particles_in_bbox - returns (n_envs, n_particles) mask
    mask = mpm_cube.get_particles_in_bbox((-0.08, -0.08, 0.41), (0.08, 0.08, 0.44))
    assert mask.shape == (2, mpm_cube.n_particles), "mask should be (n_envs, n_particles)"
    assert mask.any(), "bbox should select some particles"
    assert not mask.all(), "bbox should not select all particles"

    # A checkpoint made before any particle is constrained
    checkpoint_unconstrained = scene.sim.__getstate__()

    # Attach and test following
    link_idx = rigid_box.links[0].idx
    mpm_cube.set_particle_constraints(mask, link_idx, stiffness=1e5)
    initial_rigid_pos = rigid_box.get_pos()
    initial_mpm_x = mpm_cube.get_particles_pos()[:, mask[0], 0].mean()

    pos_diff = torch.tensor([0.2, 0, 0], device=gs.device)
    rigid_box.set_pos(initial_rigid_pos + pos_diff, zero_velocity=False)

    # Particles attached to a link translating at the velocity they share move rigidly with it, in the environment
    # attaching them alone
    follower_mask = np.array([[True], [False]]).repeat(mpm_follower.n_particles, axis=1)
    mpm_follower.set_particle_constraints(follower_mask, moving_box.links[0].idx, stiffness=1e3)
    moving_box.set_dofs_velocity((1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    mpm_follower.set_velocity((1.0, 0.0, 0.0))
    follower_pos_0 = mpm_follower.get_particles_pos()
    moving_box_pos_0 = moving_box.get_pos()

    held_block_offset_x = mpm_held_block.init_particles[:, 0] - 0.5
    mpm_held_block.set_free(np.abs(held_block_offset_x) > mpm_held_block.particle_size)

    for _ in range(30):
        scene.step()

    # The attached particles follow the link, the springs keeping every particle finite whatever their stiffness
    assert mpm_cube.get_particles_vel().isfinite().all()
    mpm_diff = mpm_cube.get_particles_pos()[:, mask[0], 0].mean() - initial_mpm_x
    # The springs deflect under the pull of the rest of the block, so the attached particles lag the link by a physical
    # offset that precision does not bound
    assert_allclose(mpm_diff, pos_diff[0], tol=1e-4)

    # The followers keep their offset to the link along its motion, gravity only sagging them vertically
    moving_box_disp = moving_box.get_pos() - moving_box_pos_0
    assert_allclose(moving_box_disp, (30 * scene.dt, 0.0, 0.0), tol=tol)
    follower_offset = mpm_follower.get_particles_pos() - follower_pos_0 - moving_box_disp[:, None]
    assert_allclose(follower_offset[0, :, :2], 0.0, tol=tol)
    assert_allclose(mpm_follower.get_particles_vel()[1, :, 2], -GRAVITY * 30 * scene.dt, tol=tol)

    # The held particles zero the cells they touch once every particle scattered into them, whatever the order of the
    # particles, so the sides of the block sag alike
    held_block_pos = mpm_held_block.get_particles_pos()
    assert_allclose(
        held_block_pos[:, held_block_offset_x > 0.0, 2].mean(dim=-1),
        held_block_pos[:, held_block_offset_x < 0.0, 2].mean(dim=-1),
        tol=tol,
    )

    # Detached particles fall freely, the link no longer holding them
    mpm_follower.remove_particle_constraints()
    follower_vel_z = mpm_follower.get_particles_vel()[..., 2]
    for _ in range(N_STEPS):
        scene.step()
    assert_allclose(mpm_follower.get_particles_vel()[..., 2] - follower_vel_z, -GRAVITY * N_STEPS * scene.dt, tol=tol)

    # Restoring the checkpoint brings back unconstrained particles, which fall freely
    mpm_follower.set_particle_constraints(True, moving_box.links[0].idx, stiffness=1e3)
    scene.sim.__setstate__(checkpoint_unconstrained)
    for _ in range(N_STEPS):
        scene.step()
    assert_allclose(mpm_follower.get_particles_vel()[..., 2], -GRAVITY * N_STEPS * scene.dt, tol=tol)


@pytest.fixture(scope="session")
def unnamed_links_slider():
    mjcf = ET.Element("mujoco", model="unnamed_links_slider")
    worldbody = ET.SubElement(mjcf, "worldbody")
    base = ET.SubElement(worldbody, "body")
    ET.SubElement(base, "geom", type="box", size="0.025 0.025 0.025")
    slider = ET.SubElement(base, "body", pos="0.2 0.0 0.0")
    ET.SubElement(slider, "joint", type="slide", axis="0 1 0")
    ET.SubElement(slider, "geom", type="box", size="0.025 0.025 0.025")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.mark.required
def test_link_shell():
    THICKNESS = 3e-3
    BOX_SIZE = 0.05

    scene = gs.Scene()
    robot = scene.add_entity(
        morph=gs.morphs.URDF(
            file="urdf/simple/two_link_arm.urdf",
            pos=(0.45, 0.45, 0.2),
            scale=0.2,
            fixed=True,
        ),
    )
    far_box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(3.0, 0.45, 0.2),
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            fixed=True,
        ),
    )
    # Links far apart wrap in a shell around each of them, the space between them costing nothing whatever its size
    shell_verts = link_shell([robot.get_link("arm1"), far_box.links[0]], thickness=THICKNESS).files[0].vertices
    far_shell_verts_x = shell_verts[shell_verts[:, 0] > 2.0, 0]
    assert (shell_verts[:, 0] < 1.0).any()
    far_shell_half_size = 0.5 * BOX_SIZE + THICKNESS
    assert_allclose(
        (far_shell_verts_x.min(), far_shell_verts_x.max()),
        (3.0 - far_shell_half_size, 3.0 + far_shell_half_size),
        tol=gs.EPS,
    )
    # The inner surface of the shell stays outside the geoms, a third of the thickness away from their faces
    far_shell_verts_pos = shell_verts[shell_verts[:, 0] > 2.0]
    far_box_dist = np.abs(far_shell_verts_pos - (3.0, 0.45, 0.2)).max(axis=-1) - 0.5 * BOX_SIZE
    assert (far_box_dist > 0.0).all()
    assert_allclose(far_box_dist[far_box_dist < 0.5 * THICKNESS].max(), THICKNESS / 3, tol=gs.EPS)


@pytest.mark.required
def test_link_attachment(unnamed_links_slider, show_viewer):
    THICKNESS = 0.05
    GRAVITY = 9.81
    SPINNER_BLOCK_VEL = 0.5

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=3e-3,
            substeps=10,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        mpm_options=gs.options.MPMOptions(
            lower_bound=(0.0, 0.0, -0.2),
            upper_bound=(1.0, 1.0, 1.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, 1.3, 0.5),
            camera_lookat=(0.5, 0.5, 0.2),
            camera_fov=40,
        ),
        show_viewer=show_viewer,
    )
    robot = scene.add_entity(
        morph=gs.morphs.URDF(
            file="urdf/simple/two_link_arm.urdf",
            pos=(0.45, 0.45, 0.2),
            scale=0.2,
            fixed=True,
        ),
        material=gs.materials.Rigid(
            gravity_compensation=1.0,
        ),
        name="arm",
    )
    cube = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.15, 0.15, 0.1),
            size=(0.05, 0.05, 0.05),
        ),
        material=gs.materials.MPM.Elastic(),
    )
    arm_links = [robot.get_link(name) for name in ("arm1", "arm2")]
    skin = scene.add_entity(
        morph=link_shell(arm_links, thickness=THICKNESS),
        material=gs.materials.MPM.Elastic(),
    )
    anchor_box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(3.0, 1.0, 0.2),
            size=(0.05, 0.05, 0.05),
            fixed=True,
        ),
    )
    # Blocks held by all their particles from a fixed link, each spring stretched by the weight of its particle alone,
    # since the block translates as a whole
    blocks_stiffness = (1e2, 4e2)
    blocks = []
    for i, stiffness in enumerate(blocks_stiffness):
        block = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(0.8 + 0.1 * i, 0.15, 0.6),
                size=(0.04, 0.04, 0.04),
            ),
            material=gs.materials.MPM.Elastic(),
        )
        block.attach(anchor_box, stiffness=stiffness)
        blocks.append(block)
    # The springs of one side of this block are softer, each stiffness going with the particle selected at its rank. A
    # particle selected twice takes the stiffness of its last rank.
    tilted_block = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.85, 0.4, 0.6),
            size=(0.04, 0.04, 0.04),
        ),
        material=gs.materials.MPM.Elastic(),
    )
    tilted_soft_mask = tilted_block.init_particles[:, 0] < 0.85
    tilted_block.attach(
        anchor_box,
        particles_idx_local=(*range(tilted_block.n_particles), *range(tilted_block.n_particles)[::-1]),
        stiffness=np.concatenate(
            (np.full(tilted_block.n_particles, 1e3), np.where(tilted_soft_mask, *blocks_stiffness)[::-1])
        ),
    )
    # Both links of the slider have the same name, and the block is nearer to the second one
    slider = scene.add_entity(
        morph=gs.morphs.MJCF(
            file=unnamed_links_slider,
            pos=(0.15, 0.6, 0.6),
        ),
    )
    slider_block = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.35, 0.6, 0.645),
            size=(0.03, 0.03, 0.03),
        ),
        material=gs.materials.MPM.Elastic(),
    )
    slider_block.attach(slider)
    spinner = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.6, 0.8, 0.7),
            size=(0.05, 0.05, 0.05),
        ),
        material=gs.materials.Rigid(
            rho=1e4,
        ),
    )
    spinner_block = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.6, 0.845, 0.7),
            size=(0.03, 0.03, 0.03),
        ),
        material=gs.materials.MPM.Elastic(),
    )
    spinner_block.attach(spinner)
    links_name = [link.name for link in arm_links]
    # The later call applies, so that no particle stays attached to the second link wherever the first one is nearer
    skin.attach(robot, parent_links_name=links_name[1])
    skin.attach(robot)
    skin.attach(robot, parent_links_name=links_name, particles_idx_local=slice(0, None, 2), stiffness=5e2)
    scene.build(n_envs=3)
    # The springs of the first block take the stiffness of the second one in the second environment alone
    block_mask = np.array([[False], [True], [False]]).repeat(blocks[0].n_particles, axis=1)
    blocks[0].set_particle_constraints(block_mask, anchor_box.links[0].idx, stiffness=blocks_stiffness[1])
    # The springs of the two sides of the tilted block swap their stiffnesses in the last environment alone
    tilted_mask = np.array([[False], [False], [True]]).repeat(tilted_block.n_particles, axis=1)
    tilted_block.set_particle_constraints(
        tilted_mask, anchor_box.links[0].idx, stiffness=np.where(tilted_soft_mask, *blocks_stiffness[::-1])
    )
    spinner_block.set_velocity((SPINNER_BLOCK_VEL, 0.0, 0.0))
    slider.set_dofs_velocity(0.3)
    slider_block.set_velocity((0.0, 0.3, 0.0))
    # The skin stays attached in each environment whatever the activeness of the particles of another entity, and an
    # inactive skin neither weighs on the links nor moves
    cube.set_particles_active(gs.INACTIVE, envs_idx=[1])
    skin.set_particles_active(gs.INACTIVE, envs_idx=[2])

    # The link each particle is attached to is the one nearest to it as the scene builds
    links_dist = np.stack(
        [
            igl.signed_distance(
                skin.init_particles, tensor_to_array(link.geoms[0].get_verts())[0], link.geoms[0].init_faces
            )[0]
            for link in arm_links
        ]
    )
    particles_link = links_dist.argmin(axis=0)
    assert (np.bincount(particles_link, minlength=len(arm_links)) > 0).all()

    # The weight of the skin turns the arm down about its base hinge, through the reaction of the springs on the links
    for _ in range(10):
        scene.step()
    assert robot.get_qpos()[0, 0] > 5e-3
    assert_equal(robot.get_qpos()[1], robot.get_qpos()[0])
    assert_equal(robot.get_qpos()[2], 0.0)

    # Each joint turns its own way, so that a particle attached to the wrong link leaves the skin
    for _ in range(50):
        robot.control_dofs_velocity([[4.0, -4.0], [-4.0, 4.0], [4.0, -4.0]])
        scene.step()
    assert (robot.get_qpos().abs() > 0.1).all()
    assert_equal(skin.get_particles_vel()[2], 0.0)
    # The springs pull the free box at the points the particles are attached to, off its center of mass, and the
    # momentum they give it along the push is the momentum the block loses
    assert (spinner.get_ang()[..., 2] < -0.2).all()
    spinner_block_momentum_x = spinner_block.get_mass() * spinner_block.get_particles_vel()[..., 0].mean(dim=-1)
    spinner_momentum_x = spinner.get_mass() * spinner.get_vel()[..., 0]
    assert_allclose(
        spinner_momentum_x + spinner_block_momentum_x, SPINNER_BLOCK_VEL * spinner_block.get_mass(), atol=1e-7
    )

    # The block follows the link it is nearest to, whose name is that of the fixed one
    slider_disp = slider.get_qpos()[:, 0]
    assert (slider_disp > 0.02).all()
    slider_block_pos = tensor_to_array(slider_block.get_particles_pos())
    slider_block_disp = (slider_block_pos - slider_block.init_particles)[..., 1].mean(axis=-1)
    assert_allclose(slider_block_disp, slider_disp, atol=2e-6)

    tilted_block_sag = tilted_block.init_particles[:, 2] - tensor_to_array(tilted_block.get_particles_pos())[..., 2]
    tilted_soft_sag = tilted_block_sag[:, tilted_soft_mask].mean(axis=-1)
    tilted_stiff_sag = tilted_block_sag[:, ~tilted_soft_mask].mean(axis=-1)
    assert (tilted_soft_sag[:2] > 1.2 * tilted_stiff_sag[:2]).all()
    assert tilted_stiff_sag[2] > 1.2 * tilted_soft_sag[2]

    # Each block rests where its springs cancel the gravity of a substep, which the backward Euler spring weighs with
    # the damping and the stiffness on top of the mass of a particle: k x = g (m + dt c + dt^2 k), c = 2 sqrt(k m)
    substep_dt = scene.sim.substep_dt
    sag_atol = 2e-15 if gs.np_float == np.float64 else 5e-7
    blocks_envs_stiffness = np.array(blocks_stiffness)[:, None, None].repeat(scene.n_envs, axis=1)
    blocks_envs_stiffness[0, 1] = blocks_stiffness[1]
    for block, stiffness in zip(blocks, blocks_envs_stiffness):
        particle_mass = tensor_to_array(block.get_mass())[:, None] / block.n_particles
        damping = 2.0 * np.sqrt(stiffness * particle_mass)
        block_sag = block.init_particles[:, 2] - tensor_to_array(block.get_particles_pos())[..., 2]
        block_sag_0 = GRAVITY * (particle_mass + substep_dt * damping + substep_dt**2 * stiffness) / stiffness
        assert_allclose(block_sag, block_sag_0.repeat(block.n_particles, axis=-1), atol=sag_atol)

    # Each particle keeps its distance to the geom of the link it is attached to, up to the stretch of its spring
    particles_pos = tensor_to_array(skin.get_particles_pos())
    for i_l, link in enumerate(arm_links):
        geom_verts = tensor_to_array(link.geoms[0].get_verts())
        for i_b in range(2):
            link_particles_pos = particles_pos[i_b, particles_link == i_l]
            particles_dist = igl.signed_distance(link_particles_pos, geom_verts[i_b], link.geoms[0].init_faces)[0]
            assert_allclose(particles_dist, links_dist[i_l, particles_link == i_l], atol=1e-2)

    # Resetting the scene restores the stiffness the springs of the first block were built with in every environment
    scene.reset()
    for _ in range(10):
        scene.step()
    block_pos = blocks[0].get_particles_pos()
    assert (block_pos[..., 2] < torch.from_numpy(blocks[0].init_particles[:, 2]).to(block_pos)).all()
    assert_equal(block_pos[1], block_pos[0])

    # Rebuilding the scene is refused as long as it cannot keep the attachments, the scene staying as it is
    if gs.use_ndarray:
        interactive_scene = InteractiveScene(scene)
        options = scene.options
        specs = {entity.name: {"spec": entity.spec} for entity in scene.entities}
        for kwargs in (
            dict(scene_kwargs=dict(options=options.model_copy(update={"mpm": gs.options.MPMOptions(grid_density=32)}))),
            dict(entities_kwargs={name: spec for name, spec in specs.items() if name != robot.name}),
        ):
            interactive_scene.rebuild(**kwargs)
            with pytest.raises(gs.GenesisException, match="attached to their rigid links"):
                scene.step()
            interactive_scene.rebuild(scene_kwargs=dict(options=options), entities_kwargs=specs)
        assert_equal(blocks[0].get_particles_pos(), block_pos)

        # With other scene options, and another material for the entity holding the links, the attachments hold
        specs[anchor_box.name] = {
            "spec": anchor_box.spec.model_copy(update={"material": gs.materials.Rigid(rho=500.0)}),
        }
        interactive_scene.rebuild(
            scene_kwargs=dict(
                options=options,
                show_viewer=show_viewer,
            ),
            entities_kwargs=specs,
        )
        for _ in range(60):
            scene.step()
        for block, stiffness in zip(blocks, blocks_stiffness):
            block_rebuilt = scene.get_entity(block.name)
            particle_mass = tensor_to_array(block_rebuilt.get_mass())[:, None] / block.n_particles
            damping = 2.0 * np.sqrt(stiffness * particle_mass)
            block_sag = block.init_particles[:, 2] - tensor_to_array(block_rebuilt.get_particles_pos())[..., 2]
            block_sag_0 = GRAVITY * (particle_mass + substep_dt * damping + substep_dt**2 * stiffness) / stiffness
            assert_allclose(block_sag, block_sag_0.repeat(block.n_particles, axis=-1), atol=sag_atol)


@pytest.mark.required
def test_elasto_plastic_uniaxial_yield_stress(show_viewer):
    YIELD_STRESS = 1e4
    RHO = 1000.0
    LENGTH = 0.6
    STRAIN_RATE = 5.0

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
            substeps=10,
            gravity=(0.0, 0.0, 0.0),
        ),
        mpm_options=gs.options.MPMOptions(
            lower_bound=(-0.45, -0.15, -0.15),
            upper_bound=(0.45, 0.15, 0.15),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -1.0, 0.4),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    bar = scene.add_entity(
        morph=gs.morphs.Box(
            size=(LENGTH, 0.06, 0.06),
        ),
        material=gs.materials.MPM.ElastoPlastic(
            rho=RHO,
            sampler="regular",
            von_mises_yield_stress=YIELD_STRESS,
        ),
    )
    scene.build(n_envs=2)

    # Stretch the bar along its axis at constant volume in the first environment, and compress it in the second
    particles_pos = bar.get_particles_pos()
    strain_rates = STRAIN_RATE * torch.tensor(((1.0, -0.5, -0.5), (-1.0, 0.5, 0.5)), device=gs.device)
    bar.set_particles_vel(strain_rates[:, None] * particles_pos)
    half_mask = particles_pos[0, :, 0] > 0.0

    # The middle section yields once the elastic strain is spent, from which point it pulls on each half with the yield
    # stress. The window starts there and spans over two periods of the vibration of the section across the axis.
    for _ in range(3):
        scene.step()
    vel_start = bar.get_particles_vel()[:, half_mask, 0].mean(dim=-1)
    for _ in range(10):
        scene.step()
    vel_end = bar.get_particles_vel()[:, half_mask, 0].mean(dim=-1)
    stress = RHO * (LENGTH / 2) * (vel_start - vel_end) / (10 * scene.dt)
    # The section thins as the bar stretches and thickens as it shortens, by the axial strain of a few percent
    assert_allclose(stress, (YIELD_STRESS, -YIELD_STRESS), rtol=0.05)


@pytest.mark.required
@pytest.mark.parametrize("variant", ["svd", "no_svd"])
def test_perf_dispatch(variant, show_viewer):
    if variant == "svd":
        elastic_model = "corotation"
        liquid_viscous = True
    else:
        elastic_model = "neohooken"
        liquid_viscous = False

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=2e-3,
            substeps=10,
        ),
        mpm_options=gs.options.MPMOptions(
            grid_density=64,
            lower_bound=(-0.4, -0.4, -0.05),
            upper_bound=(0.4, 0.4, 0.5),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    elastic = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.08, 0.08, 0.08),
            pos=(-0.1, 0.0, 0.2),
        ),
        material=gs.materials.MPM.Elastic(
            E=3e5,
            nu=0.2,
            rho=200.0,
            model=elastic_model,
        ),
    )
    elastic_twin = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.08, 0.08, 0.08),
            pos=(-0.1, 0.2, 0.2),
        ),
        material=gs.materials.MPM.Elastic(
            E=3e5,
            nu=0.2,
            rho=200.0,
            model=elastic_model,
        ),
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.08, 0.08, 0.08),
            pos=(0.15, 0.0, 0.2),
        ),
        material=gs.materials.MPM.Liquid(
            viscous=liquid_viscous,
        ),
    )
    scene.build(n_envs=2)

    # Aggregate SVD flag must match the variant for the dispatch path under test to actually run.
    assert scene.mpm_solver.mpm_config.is_svd_needed == (variant == "svd")
    # Materials of the same class and options are one material, which dispatches to one branch of the kernels
    assert elastic_twin.material == elastic.material != liquid.material
    assert len({elastic.material, elastic_twin.material, liquid.material}) == 2

    init_elastic_pos = elastic.get_particles_pos()
    init_liquid_pos = liquid.get_particles_pos()

    for _ in range(100):
        scene.step()

    final_elastic_pos = elastic.get_particles_pos()
    final_liquid_pos = liquid.get_particles_pos()

    # Gravity acted: particles moved down on average.
    assert init_elastic_pos[..., 2].mean() - final_elastic_pos[..., 2].mean() > 0.05
    assert init_liquid_pos[..., 2].mean() - final_liquid_pos[..., 2].mean() > 0.05

    # No ground penetration (plane is at z=0). Non-viscous liquid spreads thin enough that a sub-grid-cell penetration
    # is normal for the MPM coupling, so allow up to 2mm.
    assert final_elastic_pos[..., 2].min() > -1e-3
    assert final_liquid_pos[..., 2].min() > -2e-3


@pytest.mark.required
@pytest.mark.parametrize("precision", ["32"])
def test_nan_halt(show_viewer):
    scene = gs.Scene(
        mpm_options=gs.options.MPMOptions(
            lower_bound=(-0.5, -0.5, 0.0),
            upper_bound=(0.5, 0.5, 1.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.6, 0.6, 0.5),
            camera_lookat=(0.0, 0.0, 0.2),
        ),
        show_viewer=show_viewer,
    )
    block = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.3),
        ),
        material=gs.materials.MPM.Elastic(
            E=1e9,
        ),
    )
    scene.build(n_envs=2)

    # The explicit integration of a stiff block diverges, the block of the second env first since it hits the floor
    # faster. The diverging env is flagged and frozen before its state stops being finite, while the other proceeds.
    block.set_velocity(((0.0, 0.0, 0.0), (0.0, 0.0, -5.0)))
    for _ in range(10):
        scene.step()
        assert block.get_particles_pos().isfinite().all()
        if scene.get_error_envs_mask().any():
            break
    assert_equal(scene.get_error_envs_mask(), (False, True))

    # The error raises at the beginning of the next step on CPU, and at worst of the one after it on GPU, even when
    # another healthy env is reset before every step (non-blocking CUDA check included).
    n_steps_raise = 1 if gs.backend == gs.cpu else 2
    with pytest.raises(
        gs.GenesisException, match=r"(?s)Invalid MPM particle velocities.* Failing environments: \[1\]\.$"
    ):
        for _ in range(n_steps_raise):
            scene.reset(envs_idx=[0])
            scene.step()

    # Resetting the failing env clears the error, so the simulation proceeds without stale false positives
    scene.reset(envs_idx=[1])
    for _ in range(n_steps_raise):
        scene.step()
    assert block.get_particles_pos().isfinite().all()
    assert not scene.get_error_envs_mask().any()
