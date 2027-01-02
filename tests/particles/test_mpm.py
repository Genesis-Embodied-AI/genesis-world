import numpy as np
import pytest
import torch
import trimesh

import genesis as gs

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.required
@pytest.mark.parametrize("use_implicit_solver", [False, True])
def test_particle_constraints(use_implicit_solver, show_viewer, tol):
    GRAVITY = 9.81
    N_STEPS = 30
    N_STEPS_FALL = 5
    VELOCITY = 1.0
    # A density that single precision cannot represent
    RHO = 1000.1

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-2 if use_implicit_solver else 2e-3,
            substeps=1 if use_implicit_solver else 20,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        mpm_options=gs.options.MPMOptions(
            grid_density=64,
            lower_bound=(-1.0, -1.0, 0.0),
            upper_bound=(1.0, 1.0, 1.0),
            use_implicit_solver=use_implicit_solver,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, -1.2, 1.0),
            camera_lookat=(0.0, 0.3, 0.35),
            camera_fov=32,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    rigid_box = scene.add_entity(
        gs.morphs.Box(
            pos=(0.0, 0.0, 0.55),
            fixed=True,
            size=(0.12, 0.12, 0.05),
        ),
    )
    mpm_cube = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.35),
            size=(0.15, 0.15, 0.15),
        ),
        material=gs.materials.MPM.Elastic(
            E=5e4,
            nu=0.3,
            rho=RHO,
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
            pos=(0.0, -0.5, 0.85),
            size=(0.05, 0.05, 0.05),
        ),
        material=gs.materials.Rigid(
            gravity_compensation=1.0,
        ),
    )
    mpm_follower = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, -0.5, 0.7),
            size=(0.05, 0.05, 0.05),
        ),
        material=gs.materials.MPM.Elastic(),
    )
    # A block held by its middle slab, the particles on either side mirroring each other about it
    mpm_held_block = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.5, -0.5, 0.3),
            size=(0.1, 0.05, 0.05),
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
    initial_mpm_x = mpm_cube.get_particles_pos()[:, mask[0], 0].mean(dim=-1)

    pos_diff = torch.tensor((0.2, 0.0, 0.0), dtype=gs.tc_float, device=gs.device)
    rigid_box.set_pos(initial_rigid_pos + pos_diff, zero_velocity=False)

    # Particles attached to a link translating at the velocity they share move rigidly with it
    mpm_follower.set_particle_constraints(True, moving_box.links[0].idx, stiffness=1e3)
    moving_box.set_dofs_velocity((VELOCITY, 0.0, 0.0, 0.0, 0.0, 0.0))
    mpm_follower.set_velocity((VELOCITY, 0.0, 0.0))
    follower_pos_0 = mpm_follower.get_particles_pos()
    moving_box_pos_0 = moving_box.get_pos()

    held_block_offset_x = mpm_held_block.init_particles[:, 0] - 0.5
    mpm_held_block.set_free(np.abs(held_block_offset_x) > mpm_held_block.particle_size)

    for _ in range(N_STEPS):
        scene.step()

    # The attached particles follow the link, the springs keeping every particle finite whatever their stiffness
    assert mpm_cube.get_particles_vel().isfinite().all()
    mpm_diff = mpm_cube.get_particles_pos()[:, mask[0], 0].mean(dim=-1) - initial_mpm_x
    # The springs deflect under the pull of the rest of the block, so the attached particles lag the link by a physical
    # offset that precision does not bound
    assert_allclose(mpm_diff, pos_diff[0], atol=2e-3 if use_implicit_solver else 1e-4)

    # The followers keep their offset to the link along its motion, gravity only sagging them vertically
    step_length = VELOCITY * scene.dt
    moving_box_disp = moving_box.get_pos() - moving_box_pos_0
    follower_offset = mpm_follower.get_particles_pos() - follower_pos_0 - moving_box_disp[:, None]
    if use_implicit_solver:
        assert_allclose(moving_box_disp, (N_STEPS * step_length, 0.0, 0.0), atol=1e-3)
        assert_allclose(follower_offset[..., :2], 0.0, atol=1e-3)
    else:
        assert_allclose(moving_box_disp, (N_STEPS * step_length, 0.0, 0.0), tol=tol)
        assert_allclose(follower_offset[..., :2], 0.0, tol=tol)

    # The held particles zero the cells they touch once every particle scattered into them, whatever the order of the
    # particles, so the sides of the block sag alike
    held_block_pos = mpm_held_block.get_particles_pos()
    assert_allclose(
        held_block_pos[:, held_block_offset_x > 0.0, 2].mean(dim=-1),
        held_block_pos[:, held_block_offset_x < 0.0, 2].mean(dim=-1),
        atol=1e-4 if use_implicit_solver else tol,
    )

    # Restoring the checkpoint brings back unconstrained particles, which fall freely
    scene.sim.__setstate__(checkpoint_unconstrained)
    for _ in range(N_STEPS_FALL):
        scene.step()
    fall_vel = GRAVITY * N_STEPS_FALL * scene.dt
    assert_allclose(mpm_follower.get_particles_vel()[..., 2], -fall_vel, atol=1e-3)


@pytest.mark.required
@pytest.mark.parametrize("use_implicit_solver", [False, True])
def test_elasto_plastic_uniaxial_yield_stress(use_implicit_solver, show_viewer):
    YIELD_STRESS = 1e4
    RHO = 1000.0
    LENGTH = 0.6
    STRAIN_RATE = 5.0

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
            # Operator splitting evaluates trial stress before the G2P return map, so a smaller substep bounds the
            # elastic overshoot within the same 5% window as the cross-section area change.
            substeps=20 if use_implicit_solver else 10,
            gravity=(0.0, 0.0, 0.0),
        ),
        mpm_options=gs.options.MPMOptions(
            lower_bound=(-0.45, -0.15, -0.15),
            upper_bound=(0.45, 0.15, 0.15),
            use_implicit_solver=use_implicit_solver,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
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
@pytest.mark.parametrize("use_implicit_solver", [False, True])
@pytest.mark.parametrize("precision", ["32"])
def test_nan_halt(use_implicit_solver, show_viewer):
    IMPACT_VELOCITY = 5.0
    N_STEPS_IMPLICIT = 50

    scene = gs.Scene(
        mpm_options=gs.options.MPMOptions(
            lower_bound=(-0.5, -0.5, 0.0),
            upper_bound=(0.5, 0.5, 1.0),
            use_implicit_solver=use_implicit_solver,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.6, 0.6, 0.5),
            camera_lookat=(0.0, 0.0, 0.2),
            camera_fov=35,
        ),
        show_viewer=show_viewer,
    )
    block = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.3),
            size=(0.1, 0.1, 0.1),
        ),
        material=gs.materials.MPM.Elastic(
            E=1e9,
            sampler="regular",
        ),
    )
    box = (
        scene.add_entity(
            gs.morphs.Box(
                pos=(0.3, 0.0, 0.9),
                size=(0.05, 0.05, 0.05),
            ),
        )
        if use_implicit_solver
        else None
    )
    scene.build(n_envs=2)
    n_steps_raise = 1 if gs.backend == gs.cpu else 2

    if use_implicit_solver:
        pos_0 = block.get_particles_pos()
        span_0 = pos_0.amax(dim=-2) - pos_0.amin(dim=-2)
        particle_size = block.particle_size

        # A block as stiff as hard plastic falls onto the floor of the domain, thrown at it in the second env. Under
        # the implicit solver it comes to rest on the floor undeformed without flagging any env.
        block.set_velocity(((0.0, 0.0, 0.0), (0.0, 0.0, -IMPACT_VELOCITY)))
        for _ in range(N_STEPS_IMPLICIT):
            scene.step()
        assert not scene.get_error_envs_mask().any()
        pos = block.get_particles_pos()
        assert_allclose(block.get_particles_vel(), 0.0, atol=1e-2)
        assert_allclose(pos[..., 2].amin(dim=-1), scene.mpm_solver.boundary_lower[2], atol=0.5 * particle_size)
        assert_allclose(pos.amax(dim=-2) - pos.amin(dim=-2), span_0, atol=0.1 * particle_size)

        # A non-finite velocity fails the Newton solve of its env, flagging and freezing both its particles and the
        # rigid box joining the solve while the other env proceeds.
        block.set_velocity(((0.0, 0.0, 1.0), (0.0, 0.0, float("nan"))))
        pos_free_0 = block.get_particles_pos(envs_idx=[0])
        pos_failed_0 = block.get_particles_pos(envs_idx=[1])
        box_pos_free_0 = box.get_pos(envs_idx=[0])
        box_qpos_failed_0 = box.get_qpos(envs_idx=[1])
        box_dofs_vel_failed_0 = box.get_dofs_velocity(envs_idx=[1])
        scene.step()
        assert_equal(scene.get_error_envs_mask(), (False, True))
        assert (block.get_particles_pos(envs_idx=[0])[..., 2] > pos_free_0[..., 2]).all()
        assert_equal(block.get_particles_pos(envs_idx=[1]), pos_failed_0)
        assert (box.get_pos(envs_idx=[0])[..., 2] < box_pos_free_0[..., 2]).all()
        assert_equal(box.get_qpos(envs_idx=[1]), box_qpos_failed_0)
        assert_equal(box.get_dofs_velocity(envs_idx=[1]), box_dofs_vel_failed_0)
        error_pattern = r"(?s)Newton solve of the implicit MPM solver.* Failing environments: \[1\]\.$"
    else:
        # The explicit integration of a stiff block diverges, the block of the second env first since it hits the floor
        # faster. The diverging env is flagged and frozen before its state stops being finite, while the other proceeds.
        block.set_velocity(((0.0, 0.0, 0.0), (0.0, 0.0, -IMPACT_VELOCITY)))
        for _ in range(10):
            scene.step()
            assert block.get_particles_pos().isfinite().all()
            if scene.get_error_envs_mask().any():
                break
        assert_equal(scene.get_error_envs_mask(), (False, True))
        error_pattern = r"(?s)Invalid MPM particle velocities.* Failing environments: \[1\]\.$"

    # The error raises at the beginning of the next step on CPU, and at worst of the one after it on GPU, even when
    # another healthy env is reset before every step (non-blocking CUDA check included).
    with pytest.raises(gs.GenesisException, match=error_pattern):
        for _ in range(n_steps_raise):
            scene.reset(envs_idx=[0])
            scene.step()

    # Resetting the failing env clears the error, so both particles and rigid bodies resume moving
    scene.reset(envs_idx=[1])
    box_pos_reset = box.get_pos(envs_idx=[1]).clone() if box is not None else None
    for _ in range(n_steps_raise):
        scene.step()
    assert block.get_particles_pos().isfinite().all()
    assert not scene.get_error_envs_mask().any()
    if box is not None:
        assert (box.get_pos(envs_idx=[1])[..., 2] < box_pos_reset[..., 2]).all()


@pytest.mark.required
@pytest.mark.parametrize("backend", [gs.gpu])
@pytest.mark.parametrize("use_implicit_solver", [False, True])
def test_batched_determinism(use_implicit_solver, show_viewer):
    GRAVITY = 9.81
    DT = 2e-3
    SUBSTEPS = 1 if use_implicit_solver else 10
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
            use_implicit_solver=use_implicit_solver,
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


@pytest.mark.required
def test_implicit_materials(show_viewer):
    BOX_SIZE = 0.1
    DROP_HEIGHT = 0.18
    N_STEPS = 40

    scene = gs.Scene(
        mpm_options=gs.options.MPMOptions(
            lower_bound=(-0.9, -0.5, -0.05),
            upper_bound=(0.9, 0.5, 0.5),
            use_implicit_solver=True,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -1.6, 0.7),
            camera_lookat=(0.0, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    corotated = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(-0.6, -0.2, DROP_HEIGHT),
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
        ),
        material=gs.materials.MPM.Elastic(
            E=5e5,
            sampler="regular",
        ),
    )
    neohookean = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(-0.2, -0.2, DROP_HEIGHT),
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
        ),
        material=gs.materials.MPM.Elastic(
            E=5e5,
            sampler="regular",
            model="neohooken",
        ),
    )
    elasto_plastic = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.2, -0.2, DROP_HEIGHT),
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
        ),
        material=gs.materials.MPM.ElastoPlastic(
            E=5e4,
            sampler="regular",
            use_von_mises=False,
        ),
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.6, -0.2, DROP_HEIGHT),
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
        ),
        material=gs.materials.MPM.Liquid(
            sampler="regular",
        ),
    )
    viscous_liquid = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.6, 0.2, DROP_HEIGHT),
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
        ),
        material=gs.materials.MPM.Liquid(
            sampler="regular",
            viscous=True,
        ),
    )
    sand = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(-0.2, 0.2, DROP_HEIGHT),
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
        ),
        material=gs.materials.MPM.Sand(
            E=5e4,
            sampler="regular",
            friction_angle=20.0,
        ),
    )
    snow = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.2, 0.2, DROP_HEIGHT),
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
        ),
        material=gs.materials.MPM.Snow(
            E=5e4,
            sampler="regular",
        ),
    )
    scene.build(n_envs=2)

    entities = (corotated, neohookean, elasto_plastic, liquid, viscous_liquid, sand, snow)
    spans_0 = {e: e.get_particles_pos().amax(dim=-2) - e.get_particles_pos().amin(dim=-2) for e in entities}
    for _ in range(N_STEPS):
        scene.step()

    assert not scene.get_error_envs_mask().any()
    for entity in entities:
        pos = entity.get_particles_pos()
        assert pos.isfinite().all()
        assert (pos[..., 2] > -entity.particle_size).all()
        assert (pos[..., 2].mean(dim=-1) < DROP_HEIGHT - 0.05).all()

    # Elastic models recover their shape on impact, elasto-plastic yields permanently, liquid spreads widest while
    # viscosity resists spreading, and sand and snow flatten under gravity
    for entity in (corotated, neohookean):
        pos = entity.get_particles_pos()
        span = pos.amax(dim=-2) - pos.amin(dim=-2)
        assert_allclose(span, spans_0[entity], atol=1e-3)
    ep_pos = elasto_plastic.get_particles_pos()
    assert (ep_pos[..., 2].amax(dim=-1) - ep_pos[..., 2].amin(dim=-1) < 0.9 * spans_0[elasto_plastic][..., 2]).all()
    liquid_pos = liquid.get_particles_pos()
    liquid_xy = liquid_pos[..., :2].amax(dim=-2) - liquid_pos[..., :2].amin(dim=-2)
    assert (liquid_xy > 1.5 * BOX_SIZE).all()
    assert (liquid_pos[..., 2].amax(dim=-1) < 0.7 * BOX_SIZE).all()
    viscous_pos = viscous_liquid.get_particles_pos()
    viscous_xy = viscous_pos[..., :2].amax(dim=-2) - viscous_pos[..., :2].amin(dim=-2)
    assert (viscous_xy < liquid_xy).all()
    sand_pos = sand.get_particles_pos()
    sand_xy = sand_pos[..., :2].amax(dim=-2) - sand_pos[..., :2].amin(dim=-2)
    sand_z = sand_pos[..., 2].amax(dim=-1) - sand_pos[..., 2].amin(dim=-1)
    assert (sand_xy > 1.05 * spans_0[sand][..., :2]).all()
    assert (sand_z < 0.95 * spans_0[sand][..., 2]).all()
    snow_pos = snow.get_particles_pos()
    assert (snow_pos[..., 2].amax(dim=-1) - snow_pos[..., 2].amin(dim=-1) < 0.95 * spans_0[snow][..., 2]).all()


@pytest.mark.required
def test_implicit_emitted_particles(show_viewer):
    NOZZLE_HEIGHT = 0.5
    DROPLET_SIZE = 0.1
    N_DROPLETS = 5
    N_STEPS = 50

    scene = gs.Scene(
        mpm_options=gs.options.MPMOptions(
            lower_bound=(-0.5, -0.5, -0.1),
            upper_bound=(0.5, 0.5, 1.0),
            use_implicit_solver=True,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.7, -0.7, 0.55),
            camera_lookat=(0.0, 0.0, 0.2),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    emitter = scene.add_emitter(
        material=gs.materials.MPM.Liquid(),
        max_particles=5000,
    )
    scene.build(n_envs=2)

    # Stepping before any particle is emitted exercises the empty-grid path cleanly
    scene.step()
    assert not scene.get_error_envs_mask().any()

    # Droplets shot down at the plane join the simulation as they are emitted
    for _ in range(N_DROPLETS):
        emitter.emit(droplet_shape="circle", droplet_size=DROPLET_SIZE, pos=(0.0, 0.0, NOZZLE_HEIGHT), speed=2.0)
        scene.step()
    is_emitted = emitter.entity.get_particles_active() != 0
    assert is_emitted.any(dim=-1).all()
    assert_equal(is_emitted[0], is_emitted[1])
    for _ in range(N_STEPS):
        scene.step()

    # They land on the plane and spread over it in every environment independently
    assert not scene.get_error_envs_mask().any()
    pos = emitter.entity.get_particles_pos()[:, is_emitted[0]]
    assert pos.isfinite().all()
    assert (pos[..., 2] > -emitter.entity.particle_size).all()
    assert (pos[..., 2] < 0.2 * NOZZLE_HEIGHT).all()
    assert ((pos[..., :2].amax(dim=-2) - pos[..., :2].amin(dim=-2)) > 2.0 * DROPLET_SIZE).all()
