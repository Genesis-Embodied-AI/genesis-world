import numpy as np
import pytest
import torch

import genesis as gs

from ..utils.assertions import assert_allclose
from .utils import assert_grad_matches_fd, make_diff_scene_pair


@pytest.mark.required
def test_external_wrench_application_point_grad(show_viewer, tol):
    SIDE = 0.1
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, 0.0),
            requires_grad=True,
        ),
        rigid_options=gs.options.RigidOptions(
            enable_collision=False,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.2, -0.3, 0.2),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=(SIDE,) * 3,
        ),
        material=gs.materials.Rigid(rho=1000.0),
    )
    scene.build(n_envs=2)

    # Moving either end of a couple changes its moment by the signed force times the change in separation.
    points = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.0, SIDE, 0.0]]] * 3, dtype=gs.tc_float, device=gs.device, requires_grad=True
    )
    # Each input must receive the gradient of its own environment, in the original order even after grouping.
    box.apply_links_external_wrench(
        force=((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)), links_idx_local=[0, 0], envs_idx=[1, 0, 1], pos=points
    )
    scene.step()
    angular_vel = box.get_ang()
    (angular_vel[0, 2] - angular_vel[1, 2]).backward()
    inertia = box.material.rho * SIDE**5 / 6
    assert_allclose(points.grad[:, :, 1] * (inertia / scene.dt), [[1.0, -1.0], [-1.0, 1.0], [1.0, -1.0]], tol=tol)


@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
@pytest.mark.parametrize(
    "model_name",
    [
        "grad_free",
        "grad_fixed_base",
        "grad_revolute",
        "grad_prismatic",
        pytest.param("grad_spherical", marks=pytest.mark.required),
        pytest.param("grad_slide_ball", marks=pytest.mark.required),
        pytest.param("grad_free_with_revolute", marks=pytest.mark.required),
        "grad_chain3",
        "grad_cartpole",
        pytest.param("grad_hopper", marks=pytest.mark.required),
    ],
)
def test_fk_grad(model_name, request, precision, show_viewer):
    is_tall = model_name in ("grad_cartpole", "grad_hopper")
    B = 2
    pair = make_diff_scene_pair(
        request.getfixturevalue(model_name),
        n_envs=B,
        substeps=4,
        show_viewer=show_viewer,
        camera_pos=(2.5, -2.5, 1.8) if is_tall else (1.2, -1.2, 0.8),
        camera_lookat=(0.0, 0.0, 0.9) if is_tall else (0.0, 0.0, 0.2),
    )
    n_dofs = pair.entity_ana.n_dofs
    n_links = pair.entity_ana.n_links

    # Single-link joints read the entity pose; multi-link topologies read the per-link poses.
    is_single_link = model_name in ("grad_free", "grad_revolute", "grad_prismatic", "grad_spherical", "grad_slide_ball")
    # (setter, output, input_seed) per joint, plus the position and quaternion target seeds. Single-step
    # force->position is only checked on cartpole, where its sensitivity clears the finite-difference floor.
    checks_by_joint = {
        "grad_free": ((("pos", "pos", 10), ("quat", "quat", 11), ("vel", "pos", 12), ("vel", "quat", 13)), 1, 2),
        "grad_fixed_base": (
            (("vel", "pos", 230), ("pos", "pos", 231), ("quat", "quat", 232), ("quat", "pos", 233)),
            221,
            222,
        ),
        "grad_revolute": ((("vel", "quat", 31), ("force", "quat", 32)), 21, 22),
        "grad_prismatic": ((("vel", "pos", 50),), 41, 0),
        "grad_spherical": ((("vel", "quat", 71), ("force", "quat", 72)), 61, 62),
        "grad_slide_ball": ((("vel", "quat", 71), ("vel", "pos", 72)), 61, 62),
        "grad_free_with_revolute": (
            (("pos", "pos", 70), ("quat", "quat", 71), ("vel", "pos", 72), ("vel", "quat", 73)),
            61,
            62,
        ),
        "grad_chain3": ((("vel", "pos", 90), ("vel", "quat", 91)), 81, 82),
        "grad_cartpole": ((("vel", "pos", 190), ("vel", "quat", 191), ("force", "pos", 192)), 181, 182),
        "grad_hopper": ((("vel", "pos", 210), ("vel", "quat", 211)), 201, 202),
    }
    checks, pos_seed, quat_seed = checks_by_joint[model_name]

    # Per-topology tolerances (fp64, fp32), pinned to the measured finite-difference floors
    fp64_tol, fp32_tol = {
        "grad_free": (2e-10, 5e-5),
        "grad_fixed_base": (5e-10, 5e-5),
        "grad_revolute": (1e-10, 5e-7),
        "grad_prismatic": (1e-10, 5e-6),
        "grad_spherical": (1e-10, 1e-6),
        "grad_slide_ball": (1e-10, 5e-6),
        "grad_free_with_revolute": (2e-10, 5e-5),
        "grad_chain3": (1e-10, 1e-4),
        "grad_cartpole": (1e-10, 5e-5),
        "grad_hopper": (1e-10, 1e-4),
    }[model_name]
    # The positions the orientation of a fixed base moves sit far from their target, so the fp32 rollout rounds their
    # loss above the floor of the other checks
    fp32_tol_by_check = {("quat", "pos"): 2e-3}

    pos_shape = (B, 3) if is_single_link else (B, n_links, 3)
    quat_shape = (B, 4) if is_single_link else (B, n_links, 4)
    tgt_pos = torch.tensor(
        np.random.RandomState(pos_seed).standard_normal(pos_shape), dtype=gs.tc_float, device=gs.device
    ).reshape(-1)
    # The orientations stay close to the identity over the rollout, and so does their target, which keeps the loss small
    # enough for its rounding to stay below the finite-difference floor.
    tgt_quat = torch.tensor(
        np.array([1.0, 0.0, 0.0, 0.0]) + 0.1 * np.random.RandomState(quat_seed).standard_normal(quat_shape),
        dtype=gs.tc_float,
        device=gs.device,
    ).reshape(-1)
    for setter, output, input_seed in checks:
        # The setter is given before the first step and again before the second, mid-rollout
        rng = np.random.default_rng(input_seed)
        step_inputs = []
        for _ in range(2):
            if setter == "pos":
                step_input = rng.standard_normal((B, 3))
            elif setter == "quat":
                step_input = np.broadcast_to(np.array([1.0, 0.0, 0.0, 0.0]), (B, 4)).copy()
                step_input = step_input + 0.05 * rng.standard_normal((B, 4))
                step_input = step_input / np.linalg.norm(step_input, axis=-1, keepdims=True)
            else:
                step_input = rng.standard_normal((B, n_dofs))
            step_inputs.append(step_input)

        def apply_vel_per_env(e, x):
            # Same-step per-environment commands, each call keeping its own gradient path
            e.set_dofs_velocity(x[:1], envs_idx=[0])
            e.set_dofs_velocity(x[1:], envs_idx=[1])

        apply_fn = {
            "pos": lambda e, x: e.set_pos(x),
            "quat": lambda e, x: e.set_quat(x),
            "vel": apply_vel_per_env,
            "force": lambda e, x: e.control_dofs_force(x),
        }[setter]

        target = tgt_pos if output == "pos" else tgt_quat

        # A wrench is applied at a world point between each setter and the step it applies to, whose moment arm follows
        # the pose the setter left. The pose is read there too.
        poses = []

        def read_pose(entity, out=output, sl=is_single_link):
            if sl:
                return entity.get_pos() if out == "pos" else entity.get_quat()
            return entity.get_links_pos(relative=False) if out == "pos" else entity.get_links_quat(relative=False)

        def clear_poses(scene, entity):
            poses.clear()

        def push_and_append_pose(entity, i_step):
            entity.apply_links_external_wrench(
                force=(0.3, -0.2, 0.1), links_idx_local=[n_links - 1], pos=(0.1, -0.1, 0.3)
            )
            poses.append(read_pose(entity))

        def loss_fn(scene, entity, tgt=target):
            return sum([((pose.reshape(-1) - tgt) ** 2).sum() for pose in (*poses, read_pose(entity))])

        # The normalization of a quaternion makes its setter the most curved input, which bounds its step by the
        # truncation error. Every other step is bounded by the rounding error alone.
        fp64_eps, fp32_eps = (1.5e-5, 5e-3) if setter == "quat" else (3.6e-4, 1.2e-1)
        tol = fp64_tol if precision == "64" else fp32_tol_by_check.get((setter, output), fp32_tol)
        assert_grad_matches_fd(
            pair,
            step_inputs,
            apply_fn,
            loss_fn,
            rtol=tol,
            atol=tol,
            eps=fp64_eps if precision == "64" else fp32_eps,
            setup_fn=clear_poses,
            step_fn=push_and_append_pose,
        )


@pytest.mark.parametrize(
    "model_name",
    [
        "grad_free",
        "grad_revolute",
        "grad_prismatic",
        pytest.param("grad_free_with_revolute", marks=pytest.mark.required),
        "grad_chain3",
        pytest.param("grad_spherical", marks=pytest.mark.required),
        "grad_cartpole",
        pytest.param("grad_hopper", marks=pytest.mark.required),
    ],
)
@pytest.mark.debug(False)
def test_fk_multistep_force_grad(model_name, request, precision, show_viewer):
    # Distinct control forces over the unroll, each of which must receive an independent adjoint.
    # (output kind: entity state pos / quat or rigid-solver links, per-link output shape, target seed, fp32
    # tolerance). Anchored single-joint topologies (revolute, spherical) read the quaternion: their base link
    # position is pinned at the joint anchor, so a position loss would be constant and the check vacuous.
    output, output_shape, seed, fp32_tol = {
        "grad_free": ("state_pos", (3,), 161, 1e-6),
        "grad_revolute": ("state_quat", (4,), 162, 1e-6),
        "grad_prismatic": ("state_pos", (3,), 163, 5e-6),
        "grad_free_with_revolute": ("links", (2, 3), 164, 1e-5),
        "grad_chain3": ("links", (3, 3), 165, 5e-6),
        "grad_spherical": ("state_quat", (4,), 166, 2e-5),
        "grad_cartpole": ("links", (2, 3), 167, 5e-6),
        "grad_hopper": ("links", (5, 3), 168, 5e-5),
    }[model_name]
    is_tall = model_name in ("grad_cartpole", "grad_hopper")
    pair = make_diff_scene_pair(
        request.getfixturevalue(model_name),
        n_envs=0,
        substeps=4,
        show_viewer=show_viewer,
        camera_pos=(2.5, -2.5, 1.8) if is_tall else (1.2, -1.2, 0.8),
        camera_lookat=(0.0, 0.0, 0.9) if is_tall else (0.0, 0.0, 0.2),
    )
    n_dofs = pair.entity_ana.n_dofs
    target = torch.tensor(
        np.random.RandomState(seed).standard_normal((1, *output_shape)), dtype=gs.tc_float, device=gs.device
    ).reshape(-1)
    # A force is given every third step and holds over the steps in between, the next one overwriting it. An external
    # wrench, whose moment arm follows the pose the earlier forces drove the link to, is applied to one step in between.
    inputs = [
        np.random.default_rng(seed * 100 + t).standard_normal((n_dofs,)) if t % 3 == 0 else None for t in range(10)
    ]
    inputs[4] = np.random.default_rng(seed * 100 + 4).standard_normal((1, 3))

    def loss_fn(scene, entity):
        if output == "state_pos":
            pose = entity.get_pos()
        elif output == "state_quat":
            pose = entity.get_quat()
        else:
            pose = entity.get_links_pos()
        return ((pose.reshape(-1) - target) ** 2).sum()

    def apply_force(entity, force):
        # The wrench is the one input given per link, hence two-dimensional
        if force.ndim == 2:
            entity.apply_links_external_wrench(
                force=force, links_idx_local=[entity.n_links - 1], pos=(0.01, 0.02, -0.03), local=True
            )
        # Split the same-step control across two dof subsets (the standard arm + gripper pattern), each call keeping its
        # own gradient path. The second subset is passed as a slice, and given one scalar broadcast to all its dofs,
        # which receives the gradient summed over them.
        elif n_dofs == 1:
            entity.control_dofs_force(force)
        else:
            entity.control_dofs_force(force[..., :1], dofs_idx_local=[0])
            entity.control_dofs_force(force[..., 1], dofs_idx_local=slice(1, n_dofs))

    # At both precisions, the finite-difference step is bounded by the rounding error alone, which falls as it grows
    assert_grad_matches_fd(
        pair,
        inputs,
        apply_force,
        loss_fn,
        rtol=1e-10 if precision == "64" else fp32_tol,
        atol=1e-10 if precision == "64" else fp32_tol,
        eps=1.2e-4 if precision == "64" else 1.2e-1,
    )


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_per_step_pd_target_grad(n_envs, grad_free_with_revolute, precision, show_viewer):
    # The setters take turns every other step, each target holding over the step in between: position-velocity, then
    # position, then velocity on the hinge alone, then position-velocity again. A target loses its gradient from the
    # steps after the next setter, which overwrites it or switches its dof to a mode that ignores it. The last dimension
    # of a target selects its setter, and the free joint drives its rotation from Euler angle targets. A plain target
    # finally overwrites those of the free joint, while the hinge keeps its last tracked one. Between steps, the loss
    # reads the forces and the acceleration of the dofs over the last step, the control force depending on the targets
    # directly. The final acceleration of the arm also depends on the motion of its free parent.
    pair = make_diff_scene_pair(
        grad_free_with_revolute,
        n_envs=n_envs,
        substeps=4,
        show_viewer=show_viewer,
    )
    for entity in (pair.entity_ana, pair.entity_fd):
        entity.set_dofs_kp(4.0)
        entity.set_dofs_kv(0.8)
    n_dofs = pair.entity_ana.n_dofs
    batch_shape = (n_envs,) if n_envs > 0 else ()
    inputs = [None] * 8
    for i_step, target_shape in ((0, (n_dofs, 2)), (2, (n_dofs,)), (4, (1,)), (6, (n_dofs, 2))):
        inputs[i_step] = 0.3 * np.random.standard_normal((*batch_shape, *target_shape))

    def apply_target(entity, target):
        if target.shape[-1] == 2:
            entity.control_dofs_position_velocity(target[..., 0], target[..., 1])
        elif target.shape[-1] == 1:
            entity.control_dofs_velocity(target, dofs_idx_local=[n_dofs - 1])
        else:
            entity.control_dofs_position(target)

    dofs_readings = []

    def step_fn(entity, i_step):
        if i_step == 0:
            dofs_readings.clear()
        else:
            dofs_readings.extend(
                [
                    entity.get_dofs_control_force(),
                    entity.get_dofs_actuator_force(),
                    entity.get_dofs_force(),
                    entity.get_dofs_acc(),
                ]
            )
        if i_step == len(inputs):
            entity.control_dofs_position(0.1, dofs_idx_local=range(n_dofs - 1))

    def loss_fn(scene, entity):
        dofs_readings.append(entity.get_dofs_control_force())
        arm_acc = entity.get_links_acc()[..., -1, :]
        return (entity.get_dofs_position() ** 2).sum() + sum(value.sum() for value in dofs_readings) + arm_acc.sum()

    assert_grad_matches_fd(
        pair,
        inputs,
        apply_target,
        loss_fn,
        n_steps=10,
        step_fn=step_fn,
        rtol=2e-10 if precision == "64" else 5e-4,
        atol=2e-10 if precision == "64" else 5e-4,
        eps=1e-4 if precision == "64" else 1e-1,
    )


@pytest.mark.required
def test_drive_saturation_grad(grad_free_with_revolute, precision, show_viewer, tol):
    VEL_TARGET = 0.2

    pair = make_diff_scene_pair(
        grad_free_with_revolute,
        show_viewer=show_viewer,
    )

    # Stiff drives whose velocity target alternates between two opposite values. Every dof starts each step beyond its
    # force limit and leaves it before the end of the step, so the implicit share of its gain depends on its state.
    dt = pair.scene_ana.sim.substep_dt
    inertia = pair.entity_ana.get_mass_mat().diagonal(dim1=-2, dim2=-1)
    kv = 10.0 * inertia / dt
    for entity in (pair.entity_ana, pair.entity_fd):
        entity.set_dofs_kv(kv)
        entity.set_dofs_force_range(-0.6 * VEL_TARGET * kv, 0.6 * VEL_TARGET * kv)
    n_dofs = pair.entity_ana.n_dofs
    inputs = [sign * VEL_TARGET * (1.0 + 0.1 * np.random.rand(n_dofs)) for sign in (1.0, -1.0, 1.0)]

    assert_grad_matches_fd(
        pair,
        inputs,
        lambda e, x: e.control_dofs_velocity(x),
        lambda s, e: (e.get_dofs_velocity() ** 2).sum() + (e.get_dofs_position() ** 2).sum(),
        rtol=1e-10 if precision == "64" else 1e-4,
        atol=1e-10 if precision == "64" else 1e-4,
        eps=1e-5 if precision == "64" else 1e-2,
    )
    assert_allclose(pair.entity_fd.get_dofs_control_force().abs(), 0.6 * VEL_TARGET * kv, tol=tol)


@pytest.mark.required
def test_requires_grad_parity(grad_free, grad_hopper, grad_chain3, tol, show_viewer):
    scenes = []
    for requires_grad in (True, False):
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                requires_grad=requires_grad,
            ),
            rigid_options=gs.options.RigidOptions(
                enable_collision=False,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(3.5, -3.5, 2.0),
                camera_lookat=(0.0, 0.0, 0.5),
            ),
            show_viewer=show_viewer and requires_grad,
        )
        for mjcf, pos in (
            (grad_free, (0.0, 0.0, 1.0)),
            (grad_hopper, (1.5, 0.0, 0.0)),
            (grad_chain3, (-1.5, 0.0, 1.0)),
        ):
            scene.add_entity(
                gs.morphs.MJCF(
                    file=mjcf,
                    pos=pos,
                ),
            )
        scene.build(n_envs=2)
        scenes.append(scene)

    for entities in zip(*[scene.entities for scene in scenes]):
        dofs_vel = np.random.uniform(-2.0, 2.0, (2, entities[0].n_dofs))
        for entity in entities:
            entity.set_dofs_velocity(dofs_vel)
    for _ in range(30):
        for scene in scenes:
            scene.step()
        for entity_grad, entity in zip(*[scene.entities for scene in scenes]):
            assert_allclose(entity_grad.get_qpos(), entity.get_qpos(), tol=tol)
            assert_allclose(entity_grad.get_dofs_velocity(), entity.get_dofs_velocity(), tol=tol)
