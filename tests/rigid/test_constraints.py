import numpy as np
import pytest
import torch

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.render_context import Lines
from genesis.recorders.trajectory import TRAJECTORY_FORMAT, Trajectory
from genesis.utils.misc import tensor_to_array

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.required
@pytest.mark.parametrize("n_envs, batched", [(0, False), (2, True)])
def test_equality_joint_scaling(show_viewer, scaled_mjcf_joint_equalities, scaled_urdf_mimic, n_envs, batched, tol):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, 0.0),
        ),
        rigid_options=gs.options.RigidOptions(
            batch_joints_info=batched,
            batch_dofs_info=batched,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.15, -0.75, 4.0),
            camera_lookat=(0.15, -0.75, 0.0),
            camera_up=(0.0, 1.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    SCALE = 2.0
    # The solver packs MJCF joint equalities and URDF mimic joints into the same array.
    mjcf_entity = scene.add_entity(
        gs.morphs.MJCF(
            file=scaled_mjcf_joint_equalities,
            scale=SCALE,
        ),
    )
    urdf_entity = scene.add_entity(
        gs.morphs.URDF(
            file=scaled_urdf_mimic,
            scale=SCALE,
            fixed=True,
        ),
    )
    scene.build(n_envs=n_envs)

    MJCF_COEFFICIENTS = (0.2, 0.4, -0.3, 0.2, -0.1)
    URDF_COEFFICIENTS = (0.25, 2.0)
    joint_pairs = [
        (mjcf_entity, f"{name}_driver", f"{name}_follower", MJCF_COEFFICIENTS)
        for name in ("hinge_hinge", "slide_slide", "slide_hinge", "hinge_slide")
    ] + [
        (urdf_entity, f"{name}_driver_joint", f"{name}_follower_joint", URDF_COEFFICIENTS)
        for name in ("revolute_revolute", "prismatic_prismatic", "prismatic_revolute", "revolute_prismatic")
    ]
    DRIVER_POSITION = 0.5
    TARGET_POSITION = 0.25
    UNRELATED_POSITION = 1.0
    for entity, driver_name, follower_name, coefficients in joint_pairs:
        follower_position = sum(c * DRIVER_POSITION**k for k, c in enumerate(coefficients))
        for name, position in ((driver_name, DRIVER_POSITION), (follower_name, follower_position)):
            joint = entity.get_joint(name)
            joint_scale = SCALE if joint.type == gs.JOINT_TYPE.PRISMATIC else 1.0
            entity.set_dofs_position(position * joint_scale, joint.dofs_idx_local)
    target = mjcf_entity.get_joint("target")
    unrelated = mjcf_entity.get_joint("unrelated")
    mjcf_entity.set_dofs_position(TARGET_POSITION * SCALE, target.dofs_idx_local)
    mjcf_entity.set_dofs_position(UNRELATED_POSITION * SCALE, unrelated.dofs_idx_local)
    scene.step()

    for entity, driver_name, follower_name, coefficients in joint_pairs:
        driver = entity.get_joint(driver_name)
        follower = entity.get_joint(follower_name)
        qpos = entity.get_qpos()
        driver_scale = SCALE if driver.type == gs.JOINT_TYPE.PRISMATIC else 1.0
        follower_scale = SCALE if follower.type == gs.JOINT_TYPE.PRISMATIC else 1.0
        driver_position = qpos[..., driver.qs_idx_local[0]] / driver_scale
        expected_follower_position = sum(c * driver_position**k for k, c in enumerate(coefficients))
        assert_allclose(qpos[..., follower.qs_idx_local[0]] / follower_scale, expected_follower_position, tol=tol)

    qpos = mjcf_entity.get_qpos()
    assert_allclose(qpos[..., target.qs_idx_local[0]] / SCALE, TARGET_POSITION, tol=tol)
    assert_allclose(qpos[..., unrelated.qs_idx_local[0]] / SCALE, UNRELATED_POSITION, tol=tol)


@pytest.mark.required
def test_weld_and_connect(connected_boxes, show_viewer, tol):
    CUBE_POS = (0.65, 0.0, 0.02)
    # The hanging box is welded overlapping the fixed box, which only holds because the weld stops their collision
    HANGING_BOX_POS = (0.0, 1.0, 0.48)

    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            vis=gs.options.RigidVisOptions(
                constraints=True,
            ),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.8, 0.0, 0.6),
            camera_lookat=(0.2, 0.0, 0.3),
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    cube = scene.add_entity(
        gs.morphs.Box(
            size=(0.04, 0.04, 0.04),
            pos=CUBE_POS,
        ),
        surface=gs.surfaces.Default(
            color=(1, 0, 0),
        ),
    )
    robot = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/universal_robots_ur5e/ur5e.xml",
        ),
    )
    fixed_box = scene.add_entity(
        gs.morphs.Box(
            size=(0.04, 0.04, 0.04),
            pos=(0.0, 1.0, 0.5),
            fixed=True,
        ),
    )
    hanging_box = scene.add_entity(
        gs.morphs.Box(
            size=(0.04, 0.04, 0.04),
            pos=(0.0, 1.0, 0.02),
        ),
    )
    # The hung box swings on a connect pivot at the top of the gap between the two boxes into the fixed box, which stops
    # it since connected links keep colliding, where it would otherwise swing on to hang under the pivot.
    boxes = scene.add_entity(
        gs.morphs.MJCF(
            file=connected_boxes,
            pos=(0.0, -1.0, 0.0),
        ),
    )
    # The camera watches the cube and the fixed box of the third environment, which a weld added at runtime binds
    cam = scene.add_camera(
        res=(128, 128),
        pos=(0.3, 2.2, 1.2),
        lookat=(0.3, 0.5, 0.3),
        env_idx=2,
        debug=True,
    )
    scene.build(n_envs=4, env_spacing=(3.0, 3.0))

    # At rest, the hung box leans on the fixed one by the inner edge of its bottom face, rotated about the pivot by the
    # angle phi such that gap / 2 * cos(phi) - 2 * h * sin(phi) = -gap / 2, h being the half size of the boxes.
    BOX_HALF_SIZE = 0.02
    box_hung = boxes.get_link("box_hung")
    box_welded = boxes.get_link("box_welded")
    welded_pos, welded_quat = box_welded.get_pos(), box_welded.get_quat()
    connect, _ = boxes.equalities
    gap = 2.0 * (connect.eq_data[0] - BOX_HALF_SIZE)
    rest_angle = np.arctan2(-2.0 * BOX_HALF_SIZE, 0.5 * gap) + np.arccos(
        -0.5 * gap / np.hypot(0.5 * gap, 2.0 * BOX_HALF_SIZE)
    )

    end_effector = robot.get_link("ee_virtual_link")

    # Compute up and down robot configurations
    ee_pos_up = np.array((0.65, 0.0, 0.5), dtype=gs.np_float)
    ee_pos_down = np.array((0.65, 0.0, 0.15), dtype=gs.np_float)
    qpos_up = robot.inverse_kinematics(
        link=end_effector,
        pos=np.tile(ee_pos_up, (4, 1)),
        quat=np.tile(np.array((0.0, 1.0, 0.0, 0.0), dtype=gs.np_float), (4, 1)),
    )
    qpos_down = robot.inverse_kinematics(
        link=end_effector,
        pos=np.tile(ee_pos_down, (4, 1)),
        quat=np.tile(np.array((0.0, 1.0, 0.0, 0.0), dtype=gs.np_float), (4, 1)),
    )

    # move to pre-grasp pose
    robot.control_dofs_position(qpos_up)
    for i in range(120):
        scene.step()

    # reach
    robot.control_dofs_position(qpos_down)
    for i in range(70):
        scene.step()

    # add weld constraint and move back up. The hanging box is welded in the air afterwards, so that deleting the
    # cube weld goes through the swap-remove path and must preserve the full record of the hanging box weld.
    scene.rigid_solver.add_weld_constraint(cube.base_link.idx, end_effector.idx, envs_idx=(0, 1, 2))
    hanging_box.set_pos(HANGING_BOX_POS)
    scene.rigid_solver.add_weld_constraint(hanging_box.base_link.idx, fixed_box.base_link.idx)
    robot.control_dofs_position(qpos_up)
    for _ in range(60):
        scene.step()
    cubes_pos, cubes_quat = cube.get_pos(), tensor_to_array(cube.get_quat())
    assert_allclose(gu.quat_to_rotvec(cubes_quat), 0.0, tol=1e-3)
    assert_allclose(torch.diff(cubes_pos[[0, 1, 2]], dim=0), 0.0, tol=tol)
    assert_allclose(cubes_pos[3], CUBE_POS, tol=1e-3)
    assert_allclose(cubes_pos[-1] - cubes_pos[0], ee_pos_down - ee_pos_up, tol=1e-2)
    assert_allclose(hanging_box.get_pos(), HANGING_BOX_POS, tol=1e-3)

    # drop
    scene.rigid_solver.delete_weld_constraint(cube.base_link.idx, end_effector.idx, envs_idx=(0, 1))
    weld_const_info = scene.rigid_solver.get_weld_constraints(as_tensor=True, to_torch=True)
    links_ab = torch.stack((weld_const_info["link_a"], weld_const_info["link_b"]), dim=-1)
    box_weld = (hanging_box.base_link.idx, fixed_box.base_link.idx)
    cube_weld = (cube.base_link.idx, end_effector.idx)
    mjcf_weld = (box_welded.idx, boxes.get_link("box_fixed").idx)
    no_weld = (-1, -1)
    assert_equal(
        links_ab,
        [
            [mjcf_weld, box_weld, no_weld],
            [mjcf_weld, box_weld, no_weld],
            [mjcf_weld, cube_weld, box_weld],
            [mjcf_weld, box_weld, no_weld],
        ],
    )
    for _ in range(110):
        scene.step()
    cubes_pos, cubes_quat = cube.get_pos(), tensor_to_array(cube.get_quat())
    assert_allclose(gu.quat_to_rotvec(cubes_quat), 0.0, tol=1e-3)
    assert_allclose(torch.diff(cubes_pos[[0, 1, 3]], dim=0), 0.0, tol=1e-2)
    assert_allclose(cubes_pos[2] - cubes_pos[0], ee_pos_up - ee_pos_down, tol=1e-3)
    assert_allclose(hanging_box.get_pos(), HANGING_BOX_POS, tol=1e-3)
    assert_allclose(gu.quat_to_rotvec(tensor_to_array(box_hung.get_quat())), (0.0, rest_angle, 0.0), atol=1e-2)
    assert_allclose(box_welded.get_pos(), welded_pos, tol=1e-3)
    assert_allclose(box_welded.get_quat(), welded_quat, tol=1e-3)

    # The marker of the connect constraint ends at its anchor on the hung box, which the constraint holds at the pivot
    connect_line = next(shape for shape in scene.sim.render_context.get_markers() if isinstance(shape, Lines))
    pivot_pos = tensor_to_array(boxes.get_link("box_fixed").get_pos()) + connect.eq_data[:3]
    assert_allclose(connect_line.end[:, 0], pivot_pos, tol=1e-3)

    # A weld added at runtime is drawn as a line while it exists, the line going away once the weld is removed
    rgb_before, *_ = cam.render(rgb=True)
    scene.rigid_solver.add_weld_constraint(cube.base_link.idx, fixed_box.base_link.idx, envs_idx=[2])
    rgb_added, *_ = cam.render(rgb=True)
    scene.rigid_solver.delete_weld_constraint(cube.base_link.idx, fixed_box.base_link.idx, envs_idx=[2])
    rgb_removed, *_ = cam.render(rgb=True)
    assert np.abs(rgb_added.astype(np.float32) - rgb_before.astype(np.float32)).max() > 100.0
    assert_equal(rgb_removed, rgb_before)


@pytest.mark.required
def test_dynamic_screw(swinging_spindle, show_viewer, tol):
    DT = 0.01
    SUBSTEPS = 2
    GRAVITY = 9.81
    PITCH = 0.06
    LIMIT_LOWER = -0.01
    POST_HEIGHT = 0.5
    NUT_Z = 0.4
    N_STEPS_SCREWED = 30
    HINGE_SPIN_RATE = 2.0
    SWING_RATE = 3.0
    N_STEPS_RELEASED = 10

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            substeps=SUBSTEPS,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            integrator=gs.integrator.Euler,
            max_dynamic_constraints=8,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(3.0, -5.0, 1.85),
            camera_lookat=(3.0, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
    )
    # Every nut is screwed to a post going through it, the two staying overlapped because the screw stops their
    # collision. Each post is a box lying along its y axis, stood up by an orientation offset like an asset authored
    # Y-up, so the upright screw axis given in its frame differs from the axis of the box.
    post_helix, post_free, post_held, post_stopped = (
        scene.add_entity(
            gs.morphs.Box(
                size=(0.02, POST_HEIGHT, 0.02),
                pos=(x, 0.0, 0.5 * POST_HEIGHT),
                offset_euler=(90.0, 0.0, 0.0),
                fixed=True,
            ),
        )
        for x in (0.0, 1.0, 2.0, 3.0)
    )
    nut_helix, nut_free, nut_held, nut_stopped = (
        scene.add_entity(
            gs.morphs.Box(
                size=(0.1, 0.1, 0.02),
                pos=(x, 0.0, NUT_Z),
            ),
        )
        for x in (0.0, 1.0, 2.0, 3.0)
    )
    # The resting nut starts above the tip of its post, onto which it falls and rests until a screw takes it down
    post_resting = scene.add_entity(
        gs.morphs.Box(
            size=(0.02, 0.02, POST_HEIGHT),
            pos=(4.0, 0.0, 0.5 * POST_HEIGHT),
            fixed=True,
        ),
    )
    nut_resting = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.02),
            pos=(4.0, 0.0, POST_HEIGHT + 0.015),
        ),
    )
    # The spindle swings, carrying a free nut and a nut sharing its kinematic tree, which slides and turns on it
    # through two joints.
    spindle = scene.add_entity(
        gs.morphs.MJCF(
            file=swinging_spindle,
            pos=(6.0, 0.0, 0.0),
        ),
    )
    scene.build(n_envs=2, env_spacing=(0.0, 1.5))

    # Every nut but the helix one is screwed differently in each environment.
    rigid = scene.rigid_solver
    rigid.add_screw_constraint(post_helix.base_link.idx, nut_helix.base_link.idx, axis=(0.0, 0.0, 1.0), pitch=PITCH)

    # The free nut slides in the first environment and spins on a hinge in the second.
    rigid.add_screw_constraint(
        post_free.base_link.idx, nut_free.base_link.idx, axis=(0.0, 0.0, 1.0), pitch=np.inf, envs_idx=[0]
    )
    rigid.add_screw_constraint(
        post_free.base_link.idx, nut_free.base_link.idx, axis=(0.0, 0.0, 1.0), pitch=0.0, envs_idx=[1]
    )
    nut_free.set_dofs_velocity(HINGE_SPIN_RATE, dofs_idx_local=5, envs_idx=[1])

    # The held nut is held by friction against its turn in the first environment, and along its travel in the second.
    rigid.add_screw_constraint(
        post_held.base_link.idx,
        nut_held.base_link.idx,
        axis=(0.0, 0.0, 1.0),
        pitch=PITCH,
        frictionloss=1.0,
        envs_idx=[0],
    )
    rigid.add_screw_constraint(
        post_held.base_link.idx,
        nut_held.base_link.idx,
        axis=(0.0, 0.0, 1.0),
        pitch=np.inf,
        frictionloss=10.0,
        envs_idx=[1],
    )

    # The stopped nut is seated by a lower limit on an axis going through the center of its post in the first
    # environment, and stopped by an upper limit on an axis pointing down in the second.
    rigid.add_screw_constraint(
        post_stopped.base_link.idx,
        nut_stopped.base_link.idx,
        axis=(0.0, 0.0, 1.0),
        pitch=PITCH,
        pos=(0.0, 0.0, 0.0),
        limit=(LIMIT_LOWER, np.inf),
        envs_idx=[0],
    )
    rigid.add_screw_constraint(
        post_stopped.base_link.idx,
        nut_stopped.base_link.idx,
        axis=(0.0, 0.0, -1.0),
        pitch=PITCH,
        limit=(-np.inf, -LIMIT_LOWER),
        envs_idx=[1],
    )

    spindle_link = spindle.get_link("spindle")
    free_nut_link = spindle.get_link("free_nut")
    eccentric_nut_link = spindle.get_link("eccentric_nut")
    for nut_link in (spindle.get_link("nut"), free_nut_link, eccentric_nut_link):
        rigid.add_screw_constraint(spindle_link.idx, nut_link.idx, axis=(0.0, 0.0, 1.0), pitch=PITCH)
    spindle.set_dofs_velocity(SWING_RATE, dofs_idx_local=0)

    with pytest.raises(gs.GenesisException, match="already coupled"):
        rigid.add_screw_constraint(nut_helix.base_link.idx, post_helix.base_link.idx, axis=(0.0, 0.0, 1.0), pitch=PITCH)
    with pytest.raises(gs.GenesisException, match="Invalid screw parameters"):
        rigid.add_screw_constraint(
            post_helix.base_link.idx, nut_helix.base_link.idx, axis=(0.0, 0.0, np.inf), pitch=PITCH
        )

    # The nut descends with the acceleration g_eff of a mass m sliding along the axis while spinning with an axial
    # inertia I, the two being coupled by the travel per radian p: g_eff = g * m * p^2 / (m * p^2 + I). The
    # compliance of the coupling row lets the turn lag the travel slightly, hence the relative tolerances.
    mass = nut_helix.get_links_mass()[0]
    inertia = nut_helix.get_links_inertia()[0, 2, 2]
    pitch_rad = PITCH / (2.0 * np.pi)
    g_eff = GRAVITY * mass * pitch_rad**2 / (mass * pitch_rad**2 + inertia)
    # Semi-implicit Euler moves a body under a constant acceleration a by -a * dt^2 * n * (n + 1) / 2 after n substeps.
    n_substeps = N_STEPS_SCREWED * SUBSTEPS
    fall_factor = (DT / SUBSTEPS) ** 2 * n_substeps * (n_substeps + 1) / 2
    for _ in range(N_STEPS_SCREWED):
        scene.step()
    # The post is fixed and the screw axis is the world z axis, so the travel of a nut is its height change.
    travel_helix = nut_helix.get_pos()[..., 2] - NUT_Z
    assert_allclose(travel_helix, -g_eff * fall_factor, rtol=0.01)
    assert_allclose(
        gu.quat_to_rotvec(tensor_to_array(nut_helix.get_quat()))[..., 2], travel_helix / pitch_rad, tol=0.02
    )

    free_travel = nut_free.get_pos()[..., 2] - NUT_Z
    free_turn = gu.quat_to_rotvec(tensor_to_array(nut_free.get_quat()))[..., 2]
    assert_allclose(free_travel[0], -GRAVITY * fall_factor, tol=tol)
    assert_allclose(free_turn[0], 0.0, atol=1e-3)
    assert_allclose(free_travel[1], 0.0, atol=2e-4)
    assert_allclose(free_turn[1], HINGE_SPIN_RATE * N_STEPS_SCREWED * DT, tol=1e-2)

    held_travel = nut_held.get_pos()[..., 2] - NUT_Z
    assert_allclose(held_travel[0], 0.0, atol=5e-4)
    assert_allclose(held_travel[1], 0.0, atol=2e-3)

    # Both nuts follow the axis of the swinging spindle, and the travel of the jointed one follows its turn.
    swing, travel_spindle, turn_spindle = spindle.get_qpos()[..., :3].unbind(-1)
    assert (swing.abs() > 0.1).all()
    assert_allclose(travel_spindle, turn_spindle * pitch_rad, atol=1e-4)
    free_nut_pos = gu.inv_transform_by_trans_quat(
        free_nut_link.get_pos(), spindle_link.get_pos(), spindle_link.get_quat()
    )
    assert_allclose(free_nut_pos[..., :2], 0.0, atol=2e-5)
    # The swing pulls the eccentric nut radially, and the compliance of the screw rows lets it drift slightly off axis.
    eccentric_nut_pos = gu.inv_transform_by_trans_quat(
        eccentric_nut_link.get_pos(), spindle_link.get_pos(), spindle_link.get_quat()
    )
    assert_allclose(eccentric_nut_pos[..., :2], 0.0, atol=1e-3)

    rest_z = POST_HEIGHT + 0.01
    assert_allclose(nut_resting.get_pos()[..., 2], rest_z, atol=1e-3)

    # In the second environment, the helix nut is released, colliding with its post again while it keeps screwing down
    # in the first, and the resting nut is screwed, descending through its post while it keeps resting on it in the
    # first. Each environment then has its own valid collision pairs.
    rigid.delete_screw_constraint(nut_helix.base_link.idx, post_helix.base_link.idx, envs_idx=[1])
    rigid.add_screw_constraint(
        post_resting.base_link.idx, nut_resting.base_link.idx, axis=(0.0, 0.0, 1.0), pitch=PITCH, envs_idx=[1]
    )
    vel_z = nut_helix.get_vel()[..., 2]
    vel_z_resting = nut_resting.get_vel()[..., 2]
    scene.step()
    assert_equal(nut_helix.get_contacts(with_entity=post_helix)["valid_mask"].any(dim=-1), (False, True))
    assert_equal(nut_resting.get_contacts(with_entity=post_resting)["valid_mask"].any(dim=-1), (True, False))
    for _ in range(N_STEPS_RELEASED - 1):
        scene.step()
    assert_allclose(nut_helix.get_vel()[0, 2] - vel_z[0], -g_eff * N_STEPS_RELEASED * DT, rtol=0.01)
    assert_allclose(nut_resting.get_pos()[0, 2], rest_z, atol=1e-3)
    assert_allclose(nut_resting.get_vel()[1, 2] - vel_z_resting[1], -g_eff * N_STEPS_RELEASED * DT, rtol=0.01)

    # Both limits stop the nut at the same height, the travel being counted down along the axis in the second
    # environment.
    assert_allclose(nut_stopped.get_pos()[..., 2] - NUT_Z, LIMIT_LOWER, tol=5e-4)

    # An environment selected twice gets the screw once.
    rigid.add_screw_constraint(
        post_helix.base_link.idx, nut_helix.base_link.idx, axis=(0.0, 0.0, 1.0), pitch=PITCH, envs_idx=[1, 1]
    )
    n_screws = (rigid.get_equality_constraints()["type"] == gs.EQUALITY_TYPE.SCREW).sum(dim=-1)
    assert_equal(n_screws, (7, 8))
    with pytest.raises(gs.GenesisException, match="max_dynamic_constraints"):
        rigid.add_weld_constraint(post_helix.base_link.idx, nut_helix.base_link.idx, envs_idx=[1])


@pytest.mark.required
def test_dynamic_constraints_reset_and_checkpoint(tmp_path, show_viewer, tol):
    DT = 0.01
    GRAVITY = 9.81
    BOX_Z = 0.5
    N_STEPS = 10

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, -1.0, 0.8),
            camera_lookat=(0.1, 0.0, 0.4),
        ),
        show_viewer=show_viewer,
    )
    fixed_box = scene.add_entity(
        gs.morphs.Box(
            pos=(0.0, 0.0, BOX_Z + 0.2),
            fixed=True,
            size=(0.1, 0.1, 0.1),
        ),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            pos=(0.0, 0.0, BOX_Z),
            size=(0.1, 0.1, 0.1),
        ),
    )
    trajectory_path = tmp_path / f"run{TRAJECTORY_FORMAT}"
    scene.start_recording(
        gs.recorders.TrajectoryFile(
            filename=str(trajectory_path),
            mode="exact",
        ),
    )
    scene.build(n_envs=2)
    rigid = scene.rigid_solver

    rigid.add_weld_constraint(fixed_box.base_link.idx, box.base_link.idx)
    for _ in range(N_STEPS):
        scene.step()
    assert_allclose(box.get_pos()[..., 2], BOX_Z, atol=1e-3)

    # The checkpoint and boundary state of a scene holding the weld, and the run that follows them
    checkpoint = scene.__getstate__()
    state_welded = scene.get_state()
    vel_z0 = box.get_vel(envs_idx=[0])[..., 2]
    for _ in range(N_STEPS):
        scene.step()
    links_pos = rigid.get_links_pos()

    # A reset removes the dynamic constraints of the environments it resets alone, even when restoring a saved state
    # captured while the weld held: the box falls in the first environment, and stays held in the second.
    scene.reset(state=state_welded, envs_idx=[0])
    for _ in range(N_STEPS):
        scene.step()
    assert_allclose(box.get_vel(envs_idx=[0])[..., 2] - vel_z0, -GRAVITY * N_STEPS * DT, tol=tol)
    assert_allclose(box.get_pos(envs_idx=[1])[..., 2], BOX_Z, atol=1e-3)
    links_pos_recorded = rigid.get_links_pos()
    scene.stop_recording()

    # A recording replays the reset too: the run from the frame following it lands where the recorded run did
    trajectory = Trajectory(trajectory_path, scene=scene)
    trajectory.seek(2 * N_STEPS)
    for _ in range(N_STEPS):
        scene.step()
    assert_equal(rigid.get_links_pos(), links_pos_recorded)

    # A checkpoint restores the dynamic constraints held when it was saved, whatever was added or removed since: the
    # slider added in the first environment would let the box fall, as would the weld removed in the second.
    rigid.add_screw_constraint(
        fixed_box.base_link.idx, box.base_link.idx, axis=(0.0, 0.0, 1.0), pitch=np.inf, envs_idx=[0]
    )
    rigid.delete_weld_constraint(fixed_box.base_link.idx, box.base_link.idx, envs_idx=[1])
    scene.__setstate__(checkpoint)
    eq = rigid.get_equality_constraints()
    assert_equal((eq["type"] == gs.EQUALITY_TYPE.WELD).sum(dim=-1), (1, 1))
    assert_equal((eq["type"] == gs.EQUALITY_TYPE.SCREW).sum(dim=-1), (0, 0))
    for _ in range(N_STEPS):
        scene.step()
    assert_equal(rigid.get_links_pos(), links_pos)

    # A full reset followed by a checkpoint restore re-arms reset clearing of the restored dynamic constraints.
    scene.reset()
    scene.__setstate__(checkpoint)
    scene.reset(envs_idx=[0])
    eq = rigid.get_equality_constraints()
    assert_equal((eq["type"] == gs.EQUALITY_TYPE.WELD).sum(dim=-1), (0, 1))


@pytest.mark.required
def test_urdf_mimic(show_viewer, tol, scaled_urdf_mimic):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, 0.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, -1.0, 0.5),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    hand = scene.add_entity(
        gs.morphs.URDF(
            file="urdf/panda_bullet/hand.urdf",
            fixed=True,
        ),
    )
    mimic = scene.add_entity(
        gs.morphs.URDF(
            file=scaled_urdf_mimic,
            scale=2.0,
            fixed=True,
        ),
    )
    scene.build()
    assert scene.rigid_solver.n_equalities == 5

    JOINT_NAMES = (
        "revolute_revolute_driver_joint",
        "revolute_revolute_follower_joint",
        "prismatic_prismatic_driver_joint",
        "prismatic_prismatic_follower_joint",
        "prismatic_revolute_driver_joint",
        "prismatic_revolute_follower_joint",
        "revolute_prismatic_driver_joint",
        "revolute_prismatic_follower_joint",
    )
    qs_idx_local = [idx for name in JOINT_NAMES for idx in mimic.get_joint(name).qs_idx_local]
    hand.set_dofs_velocity((0.0, 1.0))
    for _ in range(80):
        scene.step()

    qpos = mimic.get_qpos(qs_idx_local=qs_idx_local)
    assert_allclose(qpos[..., 1] - 2.0 * qpos[..., 0], 0.25, tol=tol)
    assert_allclose(qpos[..., 3] - 2.0 * qpos[..., 2], 0.5, tol=tol)
    assert_allclose(qpos[..., 5] - qpos[..., 4], 0.25, tol=tol)
    assert_allclose(qpos[..., 7] - 4.0 * qpos[..., 6], 0.5, tol=tol)

    hand_qpos = hand.get_qpos()
    assert_allclose(hand_qpos[..., -1], hand_qpos[..., -2], tol=tol)


@pytest.mark.required
def test_get_constraints_api(show_viewer, tol):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    robot = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
        ),
    )
    cube = scene.add_entity(
        gs.morphs.Box(
            size=(0.05, 0.05, 0.05),
            pos=(0.2, 0.0, 0.05),
        )
    )
    scene.build(n_envs=2)

    link_a, link_b = robot.base_link.idx, cube.base_link.idx
    scene.rigid_solver.add_weld_constraint(link_a, link_b, envs_idx=[1])
    with pytest.raises(gs.GenesisException, match="already coupled"):
        scene.rigid_solver.add_weld_constraint(link_a, link_b, envs_idx=[1])

    for as_tensor, to_torch in ((True, True), (True, False), (False, True), (False, False)):
        weld_const_info = scene.rigid_solver.get_weld_constraints(as_tensor, to_torch)
        link_a_, link_b_ = weld_const_info["link_a"], weld_const_info["link_b"]
        if as_tensor:
            assert_allclose((link_a_[0], link_b_[0]), ((-1,), (-1,)), tol=0)
        else:
            assert_allclose((link_a_[0], link_b_[0]), ((), ()), tol=0)
        assert_allclose((link_a_[1], link_b_[1]), ((link_a,), (link_b,)), tol=0)


@pytest.mark.required
@pytest.mark.parametrize("n_envs, batched", [(0, False), (3, True)])
def test_set_sol_params(n_envs, batched, tol):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.01,
            substeps=1,
        ),
        rigid_options=gs.options.RigidOptions(
            batch_joints_info=batched,
        ),
        show_viewer=False,
        show_FPS=False,
    )
    robot = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
            pos=(0.0, 0.4, 0.1),
            euler=(0, 0, 90),
        ),
    )
    robot_b = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
            pos=(0.0, -0.4, 0.1),
        ),
    )
    scene.build(n_envs=2)
    assert scene.sim.substep_dt == 0.01

    for objs, batched in ((robot.joints, batched), (robot.geoms, False), (robot.equalities, True)):
        for obj in objs:
            sol_params = obj.get_sol_params() + 1.0
            obj.set_sol_params(sol_params)
            with pytest.raises(AssertionError):
                assert_allclose(obj.get_sol_params(), sol_params, tol=tol)
            obj.set_sol_params([0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
            assert_allclose(obj.get_sol_params(), [2.0e-02, 0.5, 1e-4, 1e-4, 0.0, 1e-4, 1.0], tol=tol)

    # Each entity reads and writes the parameters of its own equality constraints
    (equality_a,), (equality_b,) = robot.equalities, robot_b.equalities
    equality_a.set_sol_params([0.03, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0])
    equality_b.set_sol_params([0.04, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert_allclose(equality_a.get_sol_params(), [0.03, 0.6, 1e-4, 1e-4, 0.0, 1e-4, 1.0], tol=tol)
    assert_allclose(equality_b.get_sol_params(), [0.04, 0.7, 1e-4, 1e-4, 0.0, 1e-4, 1.0], tol=tol)


@pytest.mark.required
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_contact_solve_overflow(show_viewer):
    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.4, -0.5, 0.3),
            camera_lookat=(0.0, 0.0, 0.09),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    sphere = scene.add_entity(
        gs.morphs.Sphere(
            pos=(0.0, 0.0, 0.09),
            radius=0.1,
        ),
    )
    scene.build(n_envs=2)

    # The impact speed is finite but the quadratic cost of stopping the sphere overflows. A rejected trial can
    # leave a finite acceleration, so the error must be reported by the solve itself.
    SPEED = torch.finfo(gs.tc_float).max ** 0.5
    sphere.set_dofs_velocity(-SPEED, dofs_idx_local=2, envs_idx=1)
    scene.step()
    assert_equal(scene.get_error_envs_mask(), [False, True])
    with pytest.raises(gs.GenesisException, match="constraint line search"):
        scene.sim.check_errno()


@pytest.mark.required
@pytest.mark.parametrize(
    "backend, precision, model_name",
    [
        (gs.gpu, "64", "chains_on_ground"),
        (gs.cpu, "32", "longer_chains_on_ground"),
        (gs.cpu, "64", "longer_chains_on_ground"),
        (gs.gpu, "32", "chains_on_ground"),
    ],
)
@pytest.mark.parametrize(
    "integrator, friction_cone, iterations",
    [
        # An inexact Hessian only slows the solver down, which a limit just above what it needs turns into an error
        (gs.integrator.implicitfast, gs.friction_cone.pyramidal, 7),
        # Rounding takes the elliptic cone past the default limit when every contact lands at once
        (gs.integrator.Euler, gs.friction_cone.elliptic, 200),
    ],
)
def test_long_chain_dynamics(xml_path, precision, integrator, friction_cone, iterations, show_viewer):
    DT = 0.01
    G = 9.81
    LINK_LENGTH = 0.05
    LINK_RADIUS = 0.005
    LINK_WEIGHT = 0.01 * G
    PLATE_WEIGHT = 10.0 * LINK_WEIGHT
    LIMIT = 0.002
    SPEED = 0.5
    JOINT_SPEED = 0.1
    # The velocity gain takes 100 times more momentum from a link over a step than its inertia holds
    KV = 0.1
    SPIN = 1.0
    SPIN_INERTIA = 2e-12

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -G),
        ),
        rigid_options=gs.options.RigidOptions(
            integrator=integrator,
            friction_cone=friction_cone,
            iterations=iterations,
            max_collision_pairs=500,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(7.5, -9.0, 5.0),
            camera_lookat=(7.5, 0.2, 0.0),
        ),
        show_viewer=show_viewer,
    )
    chains = scene.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
        ),
    )
    # A plate lying across two chains, whose contacts couple them
    plate = scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.3, 0.02),
            pos=(0.125, 0.1, 2.0 * LINK_RADIUS + 0.01),
        ),
        material=gs.materials.Rigid(
            rho=PLATE_WEIGHT / G / (0.2 * 0.3 * 0.02),
        ),
    )
    scene.build(n_envs=2)

    # The last joint is pushed against its limit, which holds the one opposite to it at the other limit, and another one
    # with half its dry friction
    limited_dof, opposite_dof, stuck_dof = (chains.get_joint(f"limited_joint_{i}").dofs_idx_local for i in (59, 45, 30))
    chains.control_dofs_force(0.013, limited_dof)
    chains.control_dofs_force(0.0005, stuck_dof)
    for _ in range(60):
        scene.step()

    # Every capsule rests on its two ends, the ground carrying the weight of each chain and of the plate it bears
    n_contacts, n_plate_contacts = (
        chains.get_contacts(with_entity=entity)["valid_mask"].sum(dim=-1) for entity in (None, plate)
    )
    assert (n_plate_contacts > 0).all()
    assert_equal(n_contacts - n_plate_contacts, 2 * (chains.n_links - 1))
    assert_allclose(plate.get_links_net_contact_force()[:, 0], (0.0, 0.0, PLATE_WEIGHT), atol=5e-4)
    links_force = chains.get_links_net_contact_force()
    links_vel = chains.get_links_vel()
    chains_links_idx, bases_dof_start = {}, []
    for name in ("ball", "limited", "ring"):
        links_idx_local = [link.idx_local for link in chains.links if link.name.startswith(name)]
        chains_links_idx[name] = links_idx_local
        bases_dof_start.append(chains.get_link(f"{name}_0").joints[0].dofs_idx_local[0])
        chain_force = links_force[:, links_idx_local].sum(dim=1) / (len(links_idx_local) * LINK_WEIGHT)
        assert_allclose(chain_force, [0.0, 0.0, 1.0], atol=1e-4 if precision == "64" else 5e-4)
        if name != "limited":
            assert_allclose(links_vel[:, links_idx_local], 0.0, atol=5e-5)
    assert_allclose(chains.get_dofs_position(limited_dof), LIMIT, atol=1e-5)
    assert_allclose(chains.get_dofs_position(opposite_dof), -LIMIT, atol=1e-5)
    assert_allclose(chains.get_dofs_position(stuck_dof), 0.0, atol=5e-6)
    ring_end = chains.get_link("ring_59")
    ring_end_offset = gu.transform_by_quat(ring_end.get_quat().new_tensor((LINK_LENGTH, 0.0, 0.0)), ring_end.get_quat())
    assert_allclose(ring_end.get_pos() + ring_end_offset, chains.get_link("ring_0").get_pos(), atol=1e-6)

    # Rid of the plate and settled again, every chain slides as a whole, the ground slowing its center of mass down at
    # mu * g. The edges of the pyramidal cone lift a sliding contact, which then pushes harder than the weight.
    plate.set_pos((0.0, 0.0, 3.0))
    for _ in range(20):
        scene.step()
    chains.set_dofs_velocity(SPEED, dofs_idx_local=bases_dof_start)
    for i in range(3):
        scene.step()
        if friction_cone == gs.friction_cone.elliptic:
            links_vel = chains.get_links_vel(ref=gs.link_ref_frame.link_COM)
            for links_idx_local in chains_links_idx.values():
                assert_allclose(links_vel[:, links_idx_local, 0].mean(dim=1), SPEED - (i + 1) * DT * G, atol=2e-4)
    ring_end_offset = gu.transform_by_quat(ring_end.get_quat().new_tensor((LINK_LENGTH, 0.0, 0.0)), ring_end.get_quat())
    assert_allclose(ring_end.get_pos() + ring_end_offset, chains.get_link("ring_0").get_pos(), atol=5e-5)

    # Lifted at rest, every link of the longest chain falls at g, whatever is left of the shape it rested in
    chains.control_dofs_force(0.0)
    qpos = chains.get_qpos()
    qpos[:, [chains.get_link(f"{name}_0").joints[0].qs_idx_local[2] for name in chains_links_idx]] += 1.0
    chains.set_qpos(qpos)
    chains.set_dofs_velocity(0.0)
    scene.step()
    ball_links_idx = chains_links_idx["ball"]
    assert_allclose(chains.get_links_vel()[:, ball_links_idx], (0.0, 0.0, -DT * G), atol=5e-6)

    # Zigzagging in free flight, the chain is stopped within a step by the damping of its joints, whose internal
    # torques leave its momentum to gravity alone
    joints_dofs_idx = [
        joint.dofs_idx_local for joint in chains.joints if joint.name.startswith("ball") and joint.n_dofs == 3
    ]
    bending_dofs_idx = [dofs_idx_local[2] for dofs_idx_local in joints_dofs_idx]
    joints_dofs_idx = [i_d for dofs_idx_local in joints_dofs_idx for i_d in dofs_idx_local]
    if integrator == gs.integrator.Euler:
        chains.set_dofs_damping(KV, joints_dofs_idx)
    else:
        chains.set_dofs_kv(KV, joints_dofs_idx)
        chains.control_dofs_velocity(0.0, joints_dofs_idx)
    chains.set_dofs_velocity([JOINT_SPEED * (-1) ** i for i in range(len(bending_dofs_idx))], bending_dofs_idx)
    ball_vel = chains.get_links_vel(ball_links_idx, ref=gs.link_ref_frame.link_COM).mean(dim=1)
    scene.step()
    assert_allclose(chains.get_dofs_velocity(joints_dofs_idx), 0.0, atol=5e-4)
    ball_vel_diff = chains.get_links_vel(ball_links_idx, ref=gs.link_ref_frame.link_COM).mean(dim=1) - ball_vel
    assert_allclose(ball_vel_diff[:, 1:], (0.0, -DT * G), atol=1e-3)

    # Whatever its orientation, the last link spins about its own axis under a torque as its smallest moment of inertia
    # alone tells, a million times below the two others. Gravity would round to more than this torque.
    last_joint, last_link_idx = chains.get_joint(f"ball_joint_{len(ball_links_idx) - 1}"), ball_links_idx[-1:]
    # The inertial frame of a capsule has its axis along z
    chains.set_links_inertia(np.diag([1e6 * SPIN_INERTIA, 1e6 * SPIN_INERTIA, SPIN_INERTIA]), last_link_idx)
    chains.set_dofs_damping(0.0, last_joint.dofs_idx_local)
    chains.set_dofs_kv(0.0, last_joint.dofs_idx_local)
    chains.set_qpos(gu.random_quaternion(2), last_joint.qs_idx_local)
    chains.set_dofs_velocity(0.0)
    scene.sim.set_gravity((0.0, 0.0, 0.0))
    chains.control_dofs_force([SPIN_INERTIA * SPIN / DT, 0.0, 0.0], last_joint.dofs_idx_local)
    scene.step()
    last_link_ang = gu.inv_transform_by_quat(chains.get_links_ang(last_link_idx), chains.get_links_quat(last_link_idx))
    assert_allclose(last_link_ang[..., 0], SPIN, atol=5e-5)
