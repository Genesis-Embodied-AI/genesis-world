import numpy as np
import pytest
import torch
import trimesh

import genesis as gs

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

    # Particles attached to a link translating at the velocity they share move rigidly with it
    mpm_follower.set_particle_constraints(True, moving_box.links[0].idx, stiffness=1e3)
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
    assert_allclose(follower_offset[..., :2], 0.0, tol=tol)

    # The held particles zero the cells they touch once every particle scattered into them, whatever the order of the
    # particles, so the sides of the block sag alike
    held_block_pos = mpm_held_block.get_particles_pos()
    assert_allclose(
        held_block_pos[:, held_block_offset_x > 0.0, 2].mean(dim=-1),
        held_block_pos[:, held_block_offset_x < 0.0, 2].mean(dim=-1),
        tol=tol,
    )

    # Restoring the checkpoint brings back unconstrained particles, which fall freely
    scene.sim.__setstate__(checkpoint_unconstrained)
    for _ in range(N_STEPS):
        scene.step()
    assert_allclose(mpm_follower.get_particles_vel()[..., 2], -GRAVITY * N_STEPS * scene.dt, tol=1e-3)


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
def test_material_dispatch(variant, show_viewer):
    GRAVITY = 9.81
    N_STEPS = 80
    N_STEPS_END = 15

    elastic_model = "corotation" if variant == "svd" else "neohooken"

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=2e-3,
            substeps=10,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        mpm_options=gs.options.MPMOptions(
            grid_density=64,
            lower_bound=(-0.6, -0.55, -0.05),
            upper_bound=(1.0, 0.55, 0.3),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.2, -1.6, 1.0),
            camera_lookat=(0.2, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    # The blocks have the same size and hit the ground at the same speed, clear of each other and of the walls, so that
    # their materials alone make them behave differently
    impacts = {}
    impacts["elastic"] = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(-0.5, 0.35, 0.045),
            size=(0.08, 0.08, 0.08),
        ),
        material=gs.materials.MPM.Elastic(
            sampler="regular",
            model=elastic_model,
        ),
    )
    impacts["liquid"] = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.4, 0.0, 0.045),
            size=(0.08, 0.08, 0.08),
        ),
        material=gs.materials.MPM.Liquid(
            sampler="regular",
        ),
    )
    # In free fall during the whole test
    elastic_twin = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(-0.5, -0.35, 0.2),
            size=(0.08, 0.08, 0.08),
        ),
        material=gs.materials.MPM.Elastic(
            sampler="regular",
            model=elastic_model,
        ),
    )
    # The sand, the elasto-plastic blocks, the snow and the viscous liquid read the singular value decomposition
    if variant == "svd":
        impacts["viscous_liquid"] = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(-0.25, -0.35, 0.045),
                size=(0.08, 0.08, 0.08),
            ),
            material=gs.materials.MPM.Liquid(
                sampler="regular",
                viscous=True,
            ),
        )
        impacts["von_mises"] = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(-0.5, 0.12, 0.045),
                size=(0.08, 0.08, 0.08),
            ),
            material=gs.materials.MPM.ElastoPlastic(
                sampler="regular",
            ),
        )
        # A low compression bound makes the yield clamp flatten the block for good
        impacts["yield_clamp"] = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(-0.25, 0.12, 0.045),
                size=(0.08, 0.08, 0.08),
            ),
            material=gs.materials.MPM.ElastoPlastic(
                sampler="regular",
                yield_lower=5e-3,
                use_von_mises=False,
            ),
        )
        # The snow differs from an elasto-plastic block of the same yield bounds by its hardening under compression
        impacts["snow"] = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(-0.5, -0.12, 0.045),
                size=(0.08, 0.08, 0.08),
            ),
            material=gs.materials.MPM.Snow(
                sampler="regular",
            ),
        )
        impacts["unhardened"] = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(-0.25, -0.12, 0.045),
                size=(0.08, 0.08, 0.08),
            ),
            material=gs.materials.MPM.ElastoPlastic(
                sampler="regular",
                use_von_mises=False,
            ),
        )
        impacts["sand"] = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(-0.25, 0.35, 0.045),
                size=(0.08, 0.08, 0.08),
            ),
            material=gs.materials.MPM.Sand(
                sampler="regular",
            ),
        )
    scene.build(n_envs=2)

    # Aggregate SVD flag must match the variant for the dispatch path under test to actually run.
    assert scene.mpm_solver.mpm_config.is_svd_needed == (variant == "svd")
    # Materials of the same class and options are one material, which dispatches to one branch of the kernels
    assert elastic_twin.material == impacts["elastic"].material != impacts["liquid"].material
    assert len({elastic_twin.material, impacts["elastic"].material, impacts["liquid"].material}) == 2

    twin_init_pos = elastic_twin.get_particles_pos()
    init_heights = {}
    for name, entity in impacts.items():
        entity.set_velocity((0.0, 0.0, -2.0))
        z = entity.get_particles_pos()[..., 2]
        init_heights[name] = z.amax(dim=-1) - z.amin(dim=-1)
    # The blocks vibrate after the impact, so their height and speed are recorded over the last steps
    flattening, speeds = ({name: [] for name in impacts} for _ in range(2))
    for i_step in range(N_STEPS):
        scene.step()
        for name, entity in impacts.items():
            pos = entity.get_particles_pos()
            # No ground penetration, the plane being at z=0
            assert (pos[..., 2] > -1e-4).all()
            if i_step >= N_STEPS - N_STEPS_END:
                height = pos[..., 2].amax(dim=-1) - pos[..., 2].amin(dim=-1)
                flattening[name].append(1.0 - height / init_heights[name])
                speeds[name].append(entity.get_particles_vel().norm(dim=-1).amax(dim=-1))
    flattening = {name: torch.stack(values) for name, values in flattening.items()}
    max_speeds = {name: torch.stack(values).amax(dim=0) for name, values in speeds.items()}
    spreads = {}
    for name, entity in impacts.items():
        pos = entity.get_particles_pos()
        spreads[name] = (pos - pos.mean(dim=-2, keepdim=True))[..., :2].norm(dim=-1).mean(dim=-1)

    # Free fall under the semi-implicit integration of each substep
    n_substeps = N_STEPS * scene.sim.substeps
    fall = 0.5 * GRAVITY * scene.sim.substep_dt**2 * n_substeps * (n_substeps + 1)
    assert_allclose(twin_init_pos - elastic_twin.get_particles_pos(), (0.0, 0.0, fall), tol=2e-6)

    # The elastic block recovers its height after the impact, and the inviscid liquid spreads over the ground
    assert (flattening["elastic"].abs() < 2e-2).all()
    assert (flattening["liquid"] > 5e-1).all()
    assert (spreads["liquid"] > 1e-1).all()
    if variant == "svd":
        # The plastic blocks stay flattened
        assert ((5e-2 < flattening["von_mises"]) & (flattening["von_mises"] < 2e-1)).all()
        assert ((1e-1 < flattening["yield_clamp"]) & (flattening["yield_clamp"] < 5e-1)).all()
        # The sand collapses, and its friction slows its spreading compared to the liquid
        assert (flattening["sand"] > 5e-1).all()
        assert ((5e-2 < spreads["sand"]) & (1.5 * spreads["sand"] < spreads["liquid"])).all()
        # The snow comes to rest before the elastic block, and flattens less than the block without hardening
        assert (max_speeds["snow"] < 1e-1).all()
        assert (max_speeds["elastic"] > 2e-1).all()
        assert (flattening["unhardened"] - flattening["snow"] > 1e-2).all()
        # The viscous liquid resists the shear that spreads the inviscid one
        assert ((1e-1 < flattening["viscous_liquid"]) & (flattening["viscous_liquid"] < 5e-1)).all()
        assert (spreads["liquid"] > 2.0 * spreads["viscous_liquid"]).all()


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


@pytest.mark.required
@pytest.mark.parametrize("backend", [gs.gpu])
def test_batched_determinism(show_viewer):
    GRAVITY = 9.81
    DT = 2e-3
    SUBSTEPS = 10
    N_STEPS = 5

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            substeps=SUBSTEPS,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        mpm_options=gs.options.MPMOptions(
            lower_bound=(-0.5, -0.5, 0.0),
            upper_bound=(0.5, 0.5, 1.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, -1.5, 1.0),
            camera_lookat=(0.0, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
    )
    cube = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.45, 0.45, 0.45),
            pos=(0.0, 0.0, 0.5),
        ),
        material=gs.materials.MPM.Elastic(
            sampler="regular",
        ),
    )
    scene.build(n_envs=16)

    # Identical environments spanning more active (tile, env) pairs than a CUDA grid wave must remain bit-identical.
    init_z = cube.get_particles_pos()[..., 2].mean(dim=-1)
    for _ in range(N_STEPS):
        scene.step()

    pos = cube.get_particles_pos()
    vel = cube.get_particles_vel()
    assert_equal(pos[1:], pos[:1].expand_as(pos[1:]))
    assert_equal(vel[1:], vel[:1].expand_as(vel[1:]))
    n_substeps = N_STEPS * SUBSTEPS
    expected_dz = -0.5 * GRAVITY * (N_STEPS * DT) ** 2 * (n_substeps + 1) / n_substeps
    assert_allclose(pos[..., 2].mean(dim=-1) - init_z, expected_dz, rtol=1e-3)
    assert_allclose(vel[..., 2].mean(dim=-1), -GRAVITY * N_STEPS * DT, rtol=1e-3)
