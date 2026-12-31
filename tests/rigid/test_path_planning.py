import math

import pytest
import torch

import genesis as gs
import genesis.utils.geom as gu

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.required
@pytest.mark.parametrize(
    "n_envs, batch_dofs_info",
    [
        (0, False),
        (2, False),
        (2, True),
    ],
)
def test_qpos_goal_avoidance(n_envs, batch_dofs_info, show_viewer, max_true_penetration, tol):
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            batch_dofs_info=batch_dofs_info,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.5, 1.5, 1.5),
            camera_lookat=(0.3, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    pillar = scene.add_entity(
        gs.morphs.Mesh(
            pos=(0.45, 0.0, 0.6),
            file="meshes/sphere.obj",
            scale=(0.06, 0.06, 0.6),
            fixed=True,
        ),
    )
    franka = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
        ),
    )
    scene.build(n_envs=n_envs)
    franka.set_dofs_vel_limit(2.0)

    qpos_goal = [0.9, 0.6, 0.0, -1.4, 0.0, 2.0, 0.8, 0.02, 0.02]
    qpos_before = franka.get_qpos().clone()
    links_pos_before = scene.rigid_solver.get_links_pos([link.idx for link in franka.links]).clone()

    # The straight joint-space interpolation to this goal sweeps through the pillar, so a certified plan proves
    # obstacle avoidance. Waypoints are spaced at the scene dt by default.
    path = franka.plan_path(qpos_goal, seed=11)
    assert path.is_valid.all()
    assert_allclose(path.dt, scene.dt, tol=tol)
    assert_allclose(path.qpos[0], qpos_before, tol=1e-5)
    assert_allclose(path.qpos[-1], qpos_goal, tol=1e-4)

    # Planning is a pure query: the whole kinematic state is bit-identical afterward.
    assert_equal(franka.get_qpos(), qpos_before)
    assert_equal(scene.rigid_solver.get_links_pos([link.idx for link in franka.links]), links_pos_before)

    # Same seed reproduces the exact plan. A different seed explores differently.
    path_same = franka.plan_path(qpos_goal, seed=11)
    assert_equal(path_same.qpos, path.qpos)
    assert_equal(path_same.dt, path.dt)
    path_other = franka.plan_path(qpos_goal, seed=12)
    assert path_other.qpos.shape != path.qpos.shape or (path_other.qpos - path.qpos).abs().max() > 1e-4

    # Retiming respects velocity and acceleration limits, and velocities are consistent with the waypoint spacing.
    assert (path.dofs_vel.abs() <= 2.0 + 1e-5).all()
    assert (path.dofs_acc.abs() <= 13.0 + 1e-4).all()
    dt_bc = path.dt if n_envs == 0 else path.dt[:, None]
    fd_vel = (path.qpos[2:] - path.qpos[:-2]) / (2.0 * dt_bc)
    assert_allclose(fd_vel, path.dofs_vel[1:-1], atol=0.1)
    assert_allclose(path.dofs_vel[0], 0.0, tol=tol)
    assert_allclose(path.dofs_vel[-1], 0.0, tol=tol)

    # A fixed waypoint count is honored, with the true per-env spacing returned.
    path_fixed = franka.plan_path(qpos_goal, num_waypoints=50, seed=11)
    assert path_fixed.qpos.shape[0] == 50
    assert (path_fixed.dt > 0).all()

    # ignore_collision yields the retimed straight-line interpolation.
    path_line = franka.plan_path(qpos_goal, ignore_collision=True)
    assert path_line.is_valid.all()
    assert_allclose(path_line.qpos[-1], qpos_goal, tol=1e-4)

    # An unobstructed move follows the straight joint-space segment without spurious detours across seeds.
    qpos_free_start = torch.tensor(
        [-1.4, 0.1, 0.0, -1.5, 0.0, 1.6, 0.5, 0.02, 0.02], dtype=gs.tc_float, device=gs.device
    )
    qpos_free_goal = torch.tensor(
        [-0.8, 0.3, -0.3, -1.8, 0.1, 1.9, 0.9, 0.02, 0.02], dtype=gs.tc_float, device=gs.device
    )
    straight_len = (qpos_free_goal - qpos_free_start).norm()
    for seed in (1, 2):
        path_free = franka.plan_path(qpos_free_goal, qpos_start=qpos_free_start, seed=seed)
        assert path_free.is_valid.all()
        arc_len = path_free.qpos.diff(dim=0).norm(dim=-1).sum(dim=0)
        assert_allclose(arc_len, straight_len, tol=1e-3)

    # An unreachable goal (below the floor) reports failure instead of raising, and leaves the state untouched.
    qpos_bad = [0.0, 1.2, 0.0, -0.4, 0.0, 3.4, 0.8, 0.02, 0.02]
    path_bad = franka.plan_path(qpos_bad, max_retry=0)
    assert not path_bad.is_valid.any()
    assert_equal(franka.get_qpos(), qpos_before)

    # Conflicting or incomplete goal specifications raise.
    hand = franka.get_link("hand")
    with pytest.raises(gs.GenesisException):
        franka.plan_path()
    with pytest.raises(gs.GenesisException):
        franka.plan_path(qpos_goal, goal_link=hand, goal_pos=[0.4, 0.0, 0.5])
    with pytest.raises(gs.GenesisException):
        franka.plan_path(goal_pos=[0.4, 0.0, 0.5])
    with pytest.raises(gs.GenesisException):
        franka.plan_path(qpos_goal, ee_link_name="hand")

    if n_envs > 0:
        # Batched planning with per-env goals, and env subsets.
        goals = torch.tensor([qpos_goal] * n_envs, dtype=gs.tc_float, device=gs.device)
        goals[-1, 0] = -0.9
        path_multi = franka.plan_path(goals)
        assert path_multi.is_valid.all()
        assert_allclose(path_multi.qpos[-1], goals, tol=1e-4)
        path_sub = franka.plan_path(qpos_goal, envs_idx=[0])
        assert path_sub.qpos.shape[1] == 1 and path_sub.is_valid.all()

    # Ground truth: sweeping the returned waypoints through the real collider never penetrates the obstacle.
    max_penetration = max_true_penetration(scene, franka, path.qpos, (pillar,), show_viewer)
    assert max_penetration < 5e-3
    franka.set_qpos(qpos_before, zero_velocity=False)

    # Runtime joint limits tightened after build are respected even with ignore_collision=True.
    dof_limit = 0.5
    franka.set_dofs_limit(-dof_limit, dof_limit, dofs_idx_local=slice(0, 7))
    qpos_within = [0.5 * dof_limit] * 7 + [0.02, 0.02]
    path_within = franka.plan_path(qpos_within, ignore_collision=True)
    assert path_within.is_valid.all()
    assert (path_within.qpos[..., :7].abs() <= dof_limit + 1e-4).all()

    qpos_beyond = [2.0 * dof_limit, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.02]
    path_beyond = franka.plan_path(qpos_beyond, ignore_collision=True)
    assert not path_beyond.is_valid.any()


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_attached_entity_avoidance(n_envs, show_viewer):
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.5, 1.5, 1.5),
            camera_lookat=(0.2, 0.0, 0.7),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    scene.add_entity(
        gs.morphs.Box(
            pos=(0.45, 0.0, 0.6),
            fixed=True,
            size=(0.1, 0.1, 1.2),
        ),
    )
    # A thin domino held between the fingertip pads, and a bystander cube on the floor.
    domino_size = (0.088, 0.016, 0.178)
    held = scene.add_entity(
        gs.morphs.Box(
            pos=(0.5, -0.3, 0.335),
            size=domino_size,
        ),
    )
    bystander = scene.add_entity(
        gs.morphs.Box(
            pos=(0.5, 0.35, 0.02),
            size=(0.04, 0.04, 0.04),
        ),
    )
    franka = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
        ),
    )
    scene.build(n_envs=n_envs)

    hand = franka.get_link("hand")
    qpos_start = [-0.6, 0.2, 0.0, -1.7, 0.0, 1.8, 0.2, 0.0075, 0.0075]
    qpos_goal = [0.6, 0.2, 0.0, -1.7, 0.0, 1.8, 0.2, 0.0075, 0.0075]
    franka.set_qpos(qpos_start)

    hand_pos_0 = hand.get_pos()
    hand_quat_0 = hand.get_quat()
    grasp_pos = torch.tensor([0.0, 0.0, 0.165], dtype=gs.tc_float, device=gs.device).expand_as(hand_pos_0)
    grasp_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=gs.tc_float, device=gs.device).expand_as(hand_quat_0)
    domino_pos, domino_quat = gu.transform_pos_quat_by_trans_quat(grasp_pos, grasp_quat, hand_pos_0, hand_quat_0)
    held.set_pos(domino_pos)
    held.set_quat(domino_quat)

    held_pos_before = held.get_pos().clone()
    held_quat_before = held.get_quat().clone()
    bystander_pos_before = bystander.get_pos().clone()

    half_size = 0.5 * torch.tensor(domino_size, dtype=gs.tc_float, device=gs.device)
    corners = half_size * torch.tensor(
        [
            [-1.0, -1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, -1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=gs.tc_float,
        device=gs.device,
    )

    # Explicit attachment and auto-grasp both certify the carried domino clear of the pillar without moving it or
    # opening the fingers mid-flight.
    for path in (
        franka.plan_path(qpos_goal, ee_link_name="hand", with_entity=held, seed=3),
        franka.plan_path(qpos_goal, seed=3),
    ):
        assert path.is_valid.all()
        assert_equal(held.get_pos(), held_pos_before)
        assert_equal(held.get_quat(), held_quat_before)
        assert_equal(bystander.get_pos(), bystander_pos_before)
        assert_allclose(path.qpos[..., -2:], 0.0075, tol=1e-5)

        min_clearance = torch.inf
        for waypoint in path.qpos:
            franka.set_qpos(waypoint, zero_velocity=False)
            obj_pos, obj_quat = gu.transform_pos_quat_by_trans_quat(
                grasp_pos, grasp_quat, hand.get_pos(), hand.get_quat()
            )
            corners_world = obj_pos[..., None, :] + gu.transform_by_quat(
                corners.expand(*obj_pos.shape[:-1], 8, 3), obj_quat[..., None, :].expand(*obj_quat.shape[:-1], 8, 4)
            )
            delta = (
                corners_world - torch.tensor([0.45, 0.0, 0.6], dtype=gs.tc_float, device=gs.device)
            ).abs() - torch.tensor([0.05, 0.05, 0.6], dtype=gs.tc_float, device=gs.device)
            min_clearance = min(min_clearance, float(delta.amax(dim=-1).min()))
        franka.set_qpos(path.qpos[0], zero_velocity=False)
        assert min_clearance > -1e-3

    # A low pose whose hand clears the floor while the hanging domino penetrates it fails iff the domino is carried.
    qpos_low = [-1.1, 0.55, 0.0, -2.0, 0.0, 2.55, 0.2, 0.0075, 0.0075]
    for kwargs in (dict(ee_link_name="hand", with_entity=held), {}):
        path_low = franka.plan_path(qpos_low, max_retry=0, seed=3, **kwargs)
        assert not path_low.is_valid.any()

    if n_envs > 0:
        # Per-environment auto-grasp: env 0 carries the domino (hits floor at qpos_low) while env 1 does not.
        held.set_pos([0.5, -0.3, 0.089], envs_idx=[1])
        path_partial = franka.plan_path(qpos_low, max_retry=0, seed=3)
        assert_equal(path_partial.is_valid, torch.tensor([False, True], dtype=torch.bool, device=gs.device))
        held.set_pos(held_pos_before)
    else:
        held.set_pos([0.5, -0.3, 0.089])
        path_low_free = franka.plan_path(qpos_low, max_retry=0, seed=3)
        assert path_low_free.is_valid.all()
        held.set_pos(held_pos_before)

    # Auto-grasp also detects an elongated domino pinched near its top edge, where center-to-center MPR would align
    # with the long axis instead of the gripped side faces.
    end_grasp_pos = torch.tensor([0.0, 0.0, 0.185], dtype=gs.tc_float, device=gs.device).expand_as(hand_pos_0)
    end_domino_pos, end_domino_quat = gu.transform_pos_quat_by_trans_quat(
        end_grasp_pos, grasp_quat, hand_pos_0, hand_quat_0
    )
    held.set_pos(end_domino_pos)
    held.set_quat(end_domino_quat)
    path_end_grasp = franka.plan_path(qpos_low, max_retry=0, seed=3)
    assert not path_end_grasp.is_valid.any()
    held.set_pos(held_pos_before)
    held.set_quat(held_quat_before)

    # Auto-grasp off: opening the fingers off the domino succeeds through start-contact exclusions.
    qpos_release = [-0.6, 0.2, 0.0, -1.7, 0.0, 1.8, 0.2, 0.04, 0.04]
    path_no_attach = franka.plan_path(qpos_release, attach_held_entities=False, seed=3)
    assert path_no_attach.is_valid.all()

    # Planning toward a pre-grasp pose with open fingers straddling the bystander cube certifies through goal allowance
    # and keeps the non-ancestor finger DOFs locked at their starting opening.
    franka.set_qpos([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.04, 0.04])
    path_pregrasp = franka.plan_path(
        max_retry=2,
        goal_link=hand,
        goal_pos=[0.5, 0.35, 0.12],
        goal_quat=[0.0, 1.0, 0.0, 0.0],
        attach_held_entities=False,
        seed=3,
    )
    assert path_pregrasp.is_valid.all()
    assert_allclose(path_pregrasp.qpos[..., -2:], 0.04, tol=1e-5)
    franka.set_qpos(path_pregrasp.qpos[-1], zero_velocity=False)
    assert_allclose(hand.get_pos(), [0.5, 0.35, 0.12], tol=6e-3)


@pytest.mark.slow
@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_clearance_and_narrow_passage(n_envs, show_viewer, max_true_penetration):
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.5, 1.5, 1.5),
            camera_lookat=(0.4, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    # A radial wall between the start and goal azimuths: the straight sweep hits it, the detour lifts over.
    wall = scene.add_entity(
        gs.morphs.Box(
            pos=(0.42, 0.42, 0.425),
            euler=(0.0, 0.0, 45.0),
            fixed=True,
            size=(0.6, 0.04, 0.85),
        ),
    )
    # A vertical plane on the other side of the robot, facing it
    scene.add_entity(
        gs.morphs.Plane(
            pos=(0.0, -0.4, 0.0),
            normal=(0.0, 1.0, 0.0),
            plane_size=(1.0, 1.0),
        ),
    )
    franka = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
        ),
    )
    scene.build(n_envs=n_envs)

    qpos_start = [0.0, 0.7, 0.0, -1.4, 0.0, 2.1, 0.8, 0.02, 0.02]
    qpos_goal = [1.9, 0.7, 0.0, -1.4, 0.0, 2.1, 0.8, 0.02, 0.02]

    path = franka.plan_path(qpos_goal, qpos_start=qpos_start, max_retry=2, seed=5)
    assert path.is_valid.all()
    max_penetration = max_true_penetration(scene, franka, path.qpos, (wall,), show_viewer)
    assert max_penetration < 5e-3

    # A requested clearance is honored along the whole path, and an impossible clearance reports failure.
    path_margin = franka.plan_path(qpos_goal, qpos_start=qpos_start, max_retry=2, safety_margin=0.03, seed=5)
    assert path_margin.is_valid.all()
    for waypoint in path_margin.qpos:
        franka.set_qpos(waypoint, zero_velocity=False)
        scene.rigid_solver.detect_collision()
        contacts = franka.get_contacts(with_entity=wall)
        if n_envs == 0:
            assert contacts["geom_a"].numel() == 0
        else:
            assert not contacts["valid_mask"].any()

    # Turning the other way drives the arm through the vertical plane
    path_blocked = franka.plan_path([-1.5, *qpos_goal[1:]], qpos_start=qpos_start, max_retry=0)
    assert not path_blocked.is_valid.any()

    path_impossible = franka.plan_path(qpos_goal, qpos_start=qpos_start, max_retry=0, safety_margin=0.15)
    assert not path_impossible.is_valid.any()


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 16])
def test_pregrasp_pose_goal_clutter(n_envs, show_viewer, max_true_penetration):
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, -1.3, 1.5),
            camera_lookat=(0.05, 0.1, 0.45),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    # Four corner groups of four fixed boxes in an L pointing away from the robot, leaving narrow corridors down.
    obstacles = []
    for i_grp, height in enumerate((0.7, 0.6, 0.8, 0.6)):
        azimuth = math.pi / 4 + i_grp * math.pi / 2
        u_rad = (math.cos(azimuth), math.sin(azimuth))
        u_tan = (-math.sin(azimuth), math.cos(azimuth))
        corner = (0.35 * u_rad[0], 0.35 * u_rad[1])
        for xy, z in (
            (corner, height),
            ((corner[0] + 0.15 * u_rad[0], corner[1] + 0.15 * u_rad[1]), height),
            ((corner[0] + 0.15 * u_tan[0], corner[1] + 0.15 * u_tan[1]), height),
            (corner, height - 0.1),
        ):
            obstacles.append(
                scene.add_entity(
                    gs.morphs.Box(
                        pos=(xy[0], xy[1], z),
                        fixed=True,
                        size=(0.1, 0.1, 0.1),
                    ),
                )
            )
    free_box = scene.add_entity(
        gs.morphs.Box(
            pos=(0.35, 0.13, 0.02),
            size=(0.04, 0.04, 0.04),
        ),
    )
    franka = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
        ),
    )
    scene.build(n_envs=n_envs)

    box_xy = [
        (0.40, 0.00),
        (0.00, 0.40),
        (-0.40, 0.00),
        (0.00, -0.40),
        (0.22, 0.22),
        (-0.22, 0.22),
        (-0.22, -0.22),
        (0.05, -0.30),
        (0.52, 0.18),
        (-0.18, 0.52),
        (-0.52, -0.18),
        (0.18, -0.52),
        (0.35, 0.13),
        (-0.13, 0.35),
        (-0.35, -0.13),
        (0.13, -0.35),
    ][: max(n_envs, 1)]
    box_pos = torch.tensor([[x, y, 0.02] for x, y in box_xy], dtype=gs.tc_float, device=gs.device)
    yaw = torch.tensor([[0.0, 0.0, math.atan2(y, x)] for x, y in box_xy], dtype=gs.tc_float, device=gs.device)
    down_quat = gu.xyz_to_quat(torch.tensor([math.pi, 0.0, 0.0], dtype=gs.tc_float, device=gs.device))
    goal_quat = gu.transform_quat_by_quat(down_quat.expand(len(box_xy), 4), gu.xyz_to_quat(yaw))
    goal_pos = box_pos + torch.tensor([0.0, 0.0, 0.11], dtype=gs.tc_float, device=gs.device)
    if n_envs == 0:
        box_pos, goal_pos, goal_quat = box_pos[0], goal_pos[0], goal_quat[0]
    free_box.set_pos(box_pos)
    franka.set_qpos([0.0, -0.3, 0.0, -1.0, 0.0, 1.5, 0.785, 0.04, 0.04])

    hand = franka.get_link("hand")
    for seed in (0, 1, 2):
        path = franka.plan_path(
            max_retry=2,
            goal_link=hand,
            goal_pos=goal_pos,
            goal_quat=goal_quat,
            seed=seed,
        )
        assert path.is_valid.all()

    # A larger retry budget extends the search monotonically without changing plans already solved at a smaller budget.
    path_wider = franka.plan_path(
        max_retry=6,
        goal_link=hand,
        goal_pos=goal_pos,
        goal_quat=goal_quat,
        seed=2,
    )
    assert path_wider.is_valid.all()
    assert_equal(path_wider.qpos, path.qpos)

    max_penetration = max_true_penetration(scene, franka, path.qpos, obstacles, show_viewer)
    assert max_penetration < 5e-3
    franka.set_qpos(path.qpos[-1], zero_velocity=False)
    assert_allclose(hand.get_pos(), goal_pos, tol=6e-3)
    hand_quat_diff = gu.transform_quat_by_quat(gu.inv_quat(goal_quat), hand.get_quat())
    theta = 2.0 * torch.arctan2(torch.linalg.norm(hand_quat_diff[..., 1:], dim=-1), torch.abs(hand_quat_diff[..., 0]))
    assert_allclose(theta, 0.0, atol=5e-2)
