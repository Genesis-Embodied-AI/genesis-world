from itertools import product
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

from quadrants.lang._perf_dispatch import PerformanceDispatcher

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.constraint import solver as constraint_solver
from genesis.engine.solvers.rigid.data import RigidConfig
from genesis.utils.misc import get_gpu_shared_tile_sizes, qd_to_numpy, qd_to_torch, tensor_to_array

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.required
def test_gravity(show_viewer, tol):
    scene = gs.Scene(show_viewer=show_viewer)

    sphere = scene.add_entity(gs.morphs.Sphere())
    ghost = scene.add_entity(
        morph=gs.morphs.Sphere(
            pos=(1.0, 0.0, 0.0),
        ),
        material=gs.materials.Kinematic(),
    )
    scene.build(n_envs=3)

    # Gravity belongs to the solvers that fall under it, and a solver that does not carries no way of setting it at
    # all; the scene-wide call reaches only those that do.
    with pytest.raises(AttributeError):
        ghost.solver.set_gravity((0.0, 0.0, -9.81))

    envs_idx_cases = (
        ([-3, -1], (0, 2)),
        (slice(-2, None), (1, 2)),
        (range(-3, -1), (0, 1)),
        (torch.tensor((True, False, True)), (0, 2)),
        # The last environment, named in each of the forms it can be named in: one index becomes a slice of itself, and
        # the last one is where that has to be said with no stop at all.
        (-1, (2,)),
        ([-1], (2,)),
        ((-1,), (2,)),
        (np.int64(-1), (2,)),
        (np.array((-1,)), (2,)),
        (torch.tensor((-1,)), (2,)),
    )
    # A slice stepping backwards names its environments in reverse, which the kernel resolves and a view cannot.
    if not gs.use_zerocopy:
        envs_idx_cases += ((slice(-1, 0, -1), (2, 1)),)
    gravity_values = torch.tensor(((1.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 3.0)))
    for envs_idx, expected_envs_idx in envs_idx_cases:
        values = gravity_values[: len(expected_envs_idx)]

        scene.rigid_solver.set_gravity(0.0)
        scene.rigid_solver.set_gravity(values, envs_idx=envs_idx)
        actual_gravity = scene.rigid_solver.get_gravity()

        scene.rigid_solver.set_gravity(0.0)
        scene.rigid_solver.set_gravity(values, envs_idx=expected_envs_idx)
        assert_equal(actual_gravity, scene.rigid_solver.get_gravity())

    scene.rigid_solver.set_gravity(0.0)
    scene.rigid_solver.set_gravity([[9.0, 0.0, 0.0], [0.0, 2.0, 0.0]], envs_idx=[0, 1])
    scene.rigid_solver.set_gravity([1.0, 0.0, 0.0], envs_idx=np.int64(-3))
    scene.rigid_solver.set_gravity([0.0, 0.0, 3.0], envs_idx=-1)
    # A vector that is not one, and one vector per environment where a single environment was named: rejected by
    # shape, with the shape said, rather than by whatever the write would have made of it.
    with pytest.raises(gs.GenesisException, match="Invalid input shape"):
        scene.rigid_solver.set_gravity([0.0, -10.0])
    with pytest.raises(gs.GenesisException, match="Invalid input shape"):
        scene.rigid_solver.set_gravity([[0.0, 0.0, -10.0], [0.0, 0.0, -10.0]], envs_idx=1)

    scene.step()

    assert_allclose(
        [
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
        ],
        sphere.get_links_acc()[..., 0, :],
        tol=tol,
    )


@pytest.mark.required
def test_all_fixed(show_viewer):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.01,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(3, 1, 1.5),
            camera_lookat=(0.0, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    cube = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.0),
            fixed=True,
        ),
    )
    scene.build()
    scene.step()

    assert_allclose(cube.get_pos(), 0, tol=gs.EPS)
    assert_allclose(cube.get_quat(), (1.0, 0.0, 0.0, 0.0), tol=gs.EPS)
    assert_allclose(cube.get_vel(), 0, tol=gs.EPS)
    assert_allclose(cube.get_ang(), 0, tol=gs.EPS)
    assert_allclose(cube.get_links_acc(), 0, tol=gs.EPS)


@pytest.mark.required("sparse")
@pytest.mark.parametrize("model_name", ["box_box"])
@pytest.mark.parametrize("gs_solver", [gs.constraint_solver.CG, gs.constraint_solver.Newton])
@pytest.mark.parametrize("gs_integrator", [gs.integrator.implicitfast, gs.integrator.Euler])
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_box_box_dynamics(gs_sim):
    (gs_robot,) = gs_sim.entities
    for _ in range(20):
        cube1_pos = np.array([0.0, 0.0, 0.2])
        cube1_quat = np.array([1.0, 0.0, 0.0, 0.0])
        cube2_pos = np.array([0.0, 0.0, 0.65 + 0.1 * np.random.rand()])
        cube2_quat = gu.xyz_to_quat(
            np.array([*(0.15 * np.random.rand(2)), np.pi * np.random.rand()]),
        )
        gs_robot.set_qpos(np.concatenate((cube1_pos, cube1_quat, cube2_pos, cube2_quat)))
        for i in range(110):
            gs_sim.scene.step()
            if i > 100:
                qvel = gs_robot.get_dofs_velocity()
                assert_allclose(qvel, 0, atol=1e-2)

        qpos = gs_robot.get_dofs_position()
        assert_allclose(qpos[8], 0.6, atol=2e-3)


@pytest.mark.debug(False)  # Disable debug for speedup
@pytest.mark.parametrize(
    "box_box_detection, gjk_collision, dynamics, n_envs",
    [
        (True, False, False, 2),
        (False, False, False, 0),
        (False, False, True, 0),
        (False, True, False, 0),
    ],
)
def test_many_boxes_dynamics(box_box_detection, gjk_collision, dynamics, n_envs, show_viewer):
    N_SIDE = 5

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.01,
        ),
        rigid_options=gs.options.RigidOptions(
            # Count unordered face, edge and corner neighbors, then add the bottom layer and lone box on the floor.
            max_collision_pairs=((3 * N_SIDE - 2) ** 3 - N_SIDE**3) // 2 + N_SIDE**2 + 1,
            box_box_detection=box_box_detection,
            use_gjk_collision=gjk_collision,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(10, 10, 10),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    pile_boxes = [
        scene.add_entity(
            gs.morphs.Box(
                size=(1.0, 1.0, 1.0),
                pos=(i * (1.0 - 1e-3), j * (1.0 - 1e-3), k * (1.0 - 1e-3) + 0.5),
            ),
            surface=gs.surfaces.Default(
                color=(*np.random.rand(3), 0.7),
            ),
        )
        for i, j, k in product(range(N_SIDE), repeat=3)
    ]
    box_alone = scene.add_entity(
        gs.morphs.Box(
            size=(1.0, 1.0, 1.0),
            pos=(N_SIDE + 2.0, 0.0, 0.5),
        ),
    )
    scene.build(n_envs=n_envs)

    if dynamics:
        for entity in pile_boxes:
            entity.set_dofs_velocity(4.0 * np.random.rand(6))
    num_steps_min, num_steps_max = (700, 1500) if dynamics else (100, 200)
    num_steps_rest = 0
    for i in range(num_steps_max):
        scene.step()
        if i == 0:
            # All N_SIDE^3 boxes start overlapping in one large contact island beside the lone box.
            assert_equal(scene.rigid_solver.island_state.n_islands, 2)
        if i >= num_steps_min:
            qvel = scene.rigid_solver.get_dofs_velocity()
            qvel = qvel.reshape((*qvel.shape[:-1], -1, 6))
            # Checking the average velocity because is always one cube moving depending on the machine.
            is_at_rest = (torch.linalg.norm(qvel, dim=-1).mean(dim=-1) < 0.01).all()
            num_steps_rest = num_steps_rest + 1 if is_at_rest else 0
            if num_steps_rest == 50:
                break
    else:
        raise AssertionError

    for (i, j, k), entity in zip(product(range(N_SIDE), repeat=3), pile_boxes):
        qpos = entity.get_dofs_position()
        if dynamics:
            assert (qpos[..., :2].norm(dim=-1) < 20.0).all()
            assert (qpos[..., 2] < 5.0).all()
        else:
            qpos0 = (i * (1.0 - 1e-3), j * (1.0 - 1e-3), k * (1.0 - 1e-3) + 0.5)
            assert_allclose(qpos[..., :3], qpos0, atol=0.05)
            assert_allclose(qpos[..., 3:], 0, atol=0.03)
    if not dynamics:
        assert_allclose(box_alone.get_pos()[..., 2], 0.5, tol=5e-3)
        assert (box_alone.get_dofs_velocity().abs() < 1e-4).all()


@pytest.mark.required
def test_contact_dynamics_batch_invariance(show_viewer):
    SIDE = 0.1
    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.31, -0.07, 0.16),
            camera_lookat=(0.0, 0.0, 0.5 * SIDE),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            pos=(0.0, 0.0, 0.5 * SIDE),
            size=(SIDE,) * 3,
        ),
    )
    scene.build(
        n_envs=2,
        env_spacing=(0.16,) * 2,
    )

    for _ in range(10):
        box.apply_links_external_wrench(force=(1.0, 2.0, -3.0), torque=(0.1, 0.2, 0.3))
        scene.step()

    assert box.get_contacts()["valid_mask"].any(dim=-1).all()
    for values in (box.get_qpos(), box.get_dofs_velocity()):
        assert_equal(values[0], values[1])


@pytest.mark.required
def test_external_wrench_determinism(show_viewer, tol):
    SIDE = 0.1
    OFFSET = 2.0**-20
    N_PAIRS = 1024
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, 0.0),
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
    scene.build(n_envs=3)

    # Opposite forces a distance OFFSET apart make a couple. The second environment receives each pair twice.
    force = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], device=gs.device, dtype=gs.tc_float).repeat(N_PAIRS, 1)
    pos = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0 + OFFSET, 0.0]], device=gs.device, dtype=gs.tc_float).repeat(
        N_PAIRS, 1
    )
    links_idx = torch.zeros(2 * N_PAIRS, device=gs.device, dtype=gs.tc_int)
    inertia = box.material.rho * SIDE**5 / 6
    speed = scene.dt * N_PAIRS * OFFSET / inertia
    # Apply the equivalent torque to the third environment alone through a mask.
    mask = torch.tensor([False, False, True], device=gs.device)
    angular_velocities = []
    for _ in range(2):
        scene.reset()
        box.apply_links_external_wrench(force=force, pos=pos, links_idx_local=links_idx, envs_idx=[1, 0, -2])
        box.apply_links_external_wrench(torque=(0.0, 0.0, N_PAIRS * OFFSET), envs_idx=mask)
        scene.step()
        assert_equal(box.get_vel(), 0.0)
        angular_velocities.append(box.get_ang())
    assert_equal(*angular_velocities)
    # An absolute fp32 tolerance would hide the 2.86e-5 rad/s error from cancellation on Metal.
    assert_allclose(angular_velocities[0][:, 2], [speed, 2 * speed, speed], rtol=tol)


@pytest.mark.required
def test_free_body_rotation_scale_invariance(show_viewer, tol):
    SIDES = (0.001, 0.01, 0.1)
    ANGULAR_ACCELERATION = 0.3
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, 0.0),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.06, -0.21, 0.13),
            camera_lookat=(0.06, 0.0, 0.05),
            camera_fov=36,
        ),
        show_viewer=show_viewer,
    )
    for side in SIDES:
        scene.add_entity(
            gs.morphs.Box(
                pos=(0.7 * side, 0.0, 0.5 * side),
                size=(side,) * 3,
            ),
            material=gs.materials.Rigid(rho=1000.0),
        )
    scene.build()

    # Scaling torque with inertia must preserve angular acceleration even under a force through the center of mass.
    for box, side in zip(scene.entities, SIDES, strict=True):
        inertia = box.material.rho * side**5 / 6
        box.base_link.apply_external_wrench(force=(0.0, 0.0, 2e-4), torque=(0.0, ANGULAR_ACCELERATION * inertia, 0.0))
    scene.step()
    for box in scene.entities:
        assert_allclose(box.get_ang()[1] / scene.dt, ANGULAR_ACCELERATION, tol=tol)


@pytest.mark.required
@pytest.mark.parametrize("model_name", ["double_ball_pendulum"])
def test_apply_external_wrench(xml_path, show_viewer, tol):
    GRAVITY = 2.0
    DT = 0.01

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            substeps=2,
            gravity=(0, 0, -GRAVITY),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0, -3.5, 2.5),
            camera_lookat=(0.0, 0.0, 1.0),
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )

    scene.add_entity(
        gs.morphs.Plane(),
    )
    robot = scene.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
            quat=(1.0, 0, 1.0, 0),
        ),
    )
    duck = scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/duck.obj",
            scale=0.04,
            pos=(1.0, 0.0, 1.0),
            euler=(90, 0, 0),
            collision=False,
        ),
    )
    scene.build(n_envs=2)
    rigid_solver = scene.rigid_solver
    links_state = rigid_solver.dyn_state.links

    end_effector_link = robot.links[-1]
    duck_link_idx = duck.links[0].idx
    duck_mass = duck.get_mass()
    duck_init_link_pos = duck.base_link.get_pos()
    duck_init_link_R = gu.quat_to_R(duck.base_link.get_quat())
    # The duck is held at rest by cancelling gravity, but the cancelling force is applied away from its center of mass
    # so that the moment arm of 'pos' is exercised: the spurious torque it generates is undone by an opposite torque
    # about the very same frame, hence any error in the arm leaves the duck accelerating.
    duck_lever_arm = (0.2, -0.15, 0.1)
    duck_force_local = tensor_to_array(duck_mass * GRAVITY * duck_init_link_R[..., 2, :])
    for step in range(801):
        ee_pos = end_effector_link.get_pos()
        duck_pos = duck.base_link.get_pos(relative=False)
        duck_quat = duck.base_link.get_quat(relative=False)
        if step == 0:
            assert_allclose(ee_pos, (0.8, 0.0, 0.02), tol=1e-4)
        elif step in (500, 600):
            assert_allclose(ee_pos, (0.0, 0.0, 0.82), tol=0.01)
        elif step == 800:
            assert_allclose(ee_pos, (-0.8 / math.sqrt(2), 0.8 / math.sqrt(2), 0.02), tol=0.02)
        assert_allclose(duck_pos, duck_init_link_pos, tol=1e-3)
        assert_allclose(duck_quat, duck.base_link.desc.quat, tol=1e-3)

        if step >= 600:
            force = [-4.0, 4.0, 0.0]
            torque = [0.0, 0.0, 0.0]
        elif step >= 500:
            force = [0.0, 0.0, 0.0]
            torque = [0.0, 0.0, 2.0]
        elif step >= 50:
            force = [0.0, 0.0, 10.0]
            torque = [0.0, 0.0, 0.0]
        else:
            force = [0.0, 0.0, 0.0]
            torque = [0.0, 0.0, 0.0]

        duck.base_link.apply_external_wrench(
            force=duck_force_local,
            torque=-np.cross(duck_lever_arm, duck_force_local),
            pos=duck_lever_arm,
            ref=gs.link_ref_frame.link_COM,
            local=True,
        )
        end_effector_link.apply_external_wrench(force=force, torque=torque)
        scene.step()

    # A step consumes the wrench applied before it, so the duck falls through the next step. A checkpoint holds what
    # the next step reads, and the reset of an environment leaves the others as the last step left them.
    for i, envs_steps_falling in enumerate(((1, 1), (2, 2), (3, 1))):
        duck.base_link.apply_external_force((0.0, 0.0, duck_mass * GRAVITY), ref=gs.link_ref_frame.link_COM)
        scene.step()
        # The wrench stays as the step left it, until the next write of it or the next step
        assert_allclose(
            qd_to_torch(links_state.cfrc_input_vel, transpose=True)[:, duck_link_idx],
            (0.0, 0.0, -duck_mass * GRAVITY),
            tol=gs.EPS,
        )
        if i == 1:
            scene.__setstate__(scene.__getstate__())
        elif i == 2:
            scene.reset(envs_idx=[1])
        scene.step()
        assert_allclose(duck.get_vel()[..., 2], -GRAVITY * DT * np.array(envs_steps_falling), tol=tol)

    duck.base_link.apply_external_torque((0, 1, 0), ref=gs.link_ref_frame.link_COM, local=True)
    assert_allclose(qd_to_torch(links_state.cfrc_input_vel, transpose=True)[:, duck_link_idx], 0, tol=gs.EPS)
    assert_allclose(
        qd_to_torch(links_state.cfrc_input_ang, transpose=True)[:, duck_link_idx],
        # The local torque uses the current orientation, including any drift within the pose bounds above.
        -gu.quat_to_R(duck.base_link.get_quat())[..., :, 1],
        tol=gs.EPS,
    )

    # A local force and a local application point are both expressed in the frame that 'ref' designates, which only
    # shows on a link whose inertial frame is rotated with respect to its own frame. The kernel rotates by quaternion
    # where the reference multiplies by the rotation matrix, two fp32 formulas a few ulps apart.
    base_link = robot.get_link("base")
    with pytest.raises(AssertionError):
        assert_allclose(base_link.desc.inertial_quat, gu.identity_quat(), tol=gs.EPS)
    base_inertial_quat = torch.as_tensor(base_link.desc.inertial_quat, device=gs.device)
    base_link_pos = base_link.get_pos(relative=False)
    base_link_quat = base_link.get_quat(relative=False)
    base_link_COM = robot.get_links_pos(base_link.idx_local, ref=gs.link_ref_frame.link_COM)[..., 0, :]
    base_root_COM = robot.get_links_pos(base_link.idx_local, ref=gs.link_ref_frame.root_COM)[..., 0, :]
    base_link_R = gu.quat_to_R(base_link_quat)
    base_inertial_R = gu.quat_to_R(gu.transform_quat_by_quat(base_inertial_quat, base_link_quat))
    lever_arm = torch.tensor((0.0, 0.0, 0.1), dtype=gs.tc_float, device=gs.device)
    force_local = torch.tensor((0.0, 1.0, 0.0), dtype=gs.tc_float, device=gs.device)

    rigid_solver.clear_external_force()
    base_link.apply_external_wrench(force=force_local, pos=lever_arm, ref=gs.link_ref_frame.link_origin, local=True)
    force_world = base_link_R @ force_local
    point_world = base_link_pos + base_link_R @ lever_arm
    assert_allclose(qd_to_torch(links_state.cfrc_input_vel, transpose=True)[:, base_link.idx], -force_world, tol=5e-7)
    assert_allclose(
        qd_to_torch(links_state.cfrc_input_ang, transpose=True)[:, base_link.idx],
        -torch.linalg.cross(point_world - base_root_COM, force_world),
        tol=5e-7,
    )

    # A world application point locates the point on its own, so it reproduces the local one it is derived from.
    rigid_solver.clear_external_force()
    base_link.apply_external_force(force_world, pos=point_world)
    assert_allclose(qd_to_torch(links_state.cfrc_input_vel, transpose=True)[:, base_link.idx], -force_world, tol=5e-7)
    assert_allclose(
        qd_to_torch(links_state.cfrc_input_ang, transpose=True)[:, base_link.idx],
        -torch.linalg.cross(point_world - base_root_COM, force_world),
        tol=5e-7,
    )

    rigid_solver.clear_external_force()
    base_link.apply_external_wrench(force=force_local, pos=lever_arm, ref=gs.link_ref_frame.link_COM, local=True)
    force_world = base_inertial_R @ force_local
    point_world = base_link_COM + base_inertial_R @ lever_arm
    assert_allclose(qd_to_torch(links_state.cfrc_input_vel, transpose=True)[:, base_link.idx], -force_world, tol=5e-7)
    assert_allclose(
        qd_to_torch(links_state.cfrc_input_ang, transpose=True)[:, base_link.idx],
        -torch.linalg.cross(point_world - base_root_COM, force_world),
        tol=5e-7,
    )

    with pytest.raises(gs.GenesisException, match="'ref' must be one of"):
        duck.base_link.apply_external_wrench(force=(0, 0, 0), ref=gs.link_ref_frame.root_COM)
    with pytest.raises(gs.GenesisException, match="Either 'force' or 'torque'"):
        duck.base_link.apply_external_wrench()
    with pytest.raises(gs.GenesisException, match="'pos' requires 'force'"):
        duck.base_link.apply_external_wrench(torque=(0, 0, 0), pos=lever_arm)

    # Armature on a free joint adds to the inertia the solver turns the body with. A torque from rest spins the body up
    # by that augmented inertia under the implicit integrators too. The torque is given in the inertial frame, which
    # holds the inertia tensor, and the angular velocity is read in the link frame.
    ARMATURE, TORQUE = 0.002, (0.02, -0.01, 0.015)
    duck_inertia = duck.base_link.desc.inertia + ARMATURE * np.eye(3)
    duck_inertial_R = gu.quat_to_R(duck.base_link.desc.inertial_quat)
    duck_ang = duck.get_dofs_velocity()[..., 3:]
    duck.set_dofs_armature(ARMATURE, dofs_idx_local=[3, 4, 5])
    duck.base_link.apply_external_torque(TORQUE, ref=gs.link_ref_frame.link_COM, local=True)
    scene.step()
    duck_spin = duck_inertial_R @ np.linalg.solve(duck_inertia, np.array(TORQUE) * scene.dt)
    assert_allclose(duck.get_dofs_velocity()[..., 3:] - duck_ang, duck_spin, tol=1e-4)


@pytest.mark.required
@pytest.mark.parametrize("integrator", [gs.integrator.Euler, gs.integrator.approximate_implicitfast])
def test_energy_analytical_and_conservation(
    spring_double_pendulum, slide_and_ball_joints, implicit_inertial_origin_chain, show_viewer, tol, integrator
):
    g = 9.81
    dt = 0.001
    h0 = 0.5
    radius = 0.1
    n_steps = 400
    undamped_sol_params = [10.0, 0.001, 0.9, 0.95, 0.001, 0.5, 2.0]

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=dt,
            gravity=(0, 0, -g),
        ),
        rigid_options=gs.options.RigidOptions(
            integrator=integrator,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.25, 1.5, 0.7),
            camera_lookat=(0.25, 0.0, 0.2),
        ),
        show_viewer=show_viewer,
    )
    plane = scene.add_entity(gs.morphs.Plane())
    sphere_a = scene.add_entity(
        gs.morphs.Sphere(
            radius=radius,
            pos=(0, 0, h0),
        ),
    )
    sphere_b = scene.add_entity(
        gs.morphs.Sphere(
            radius=radius,
            pos=(0.5, 0, h0),
        ),
    )
    arm = scene.add_entity(
        gs.morphs.MJCF(
            file=spring_double_pendulum,
        ),
    )
    # A load hung on the elbow link weighs on both joints of the arm and swings with it.
    arm_load = scene.add_entity(
        gs.morphs.URDF(
            file=implicit_inertial_origin_chain,
            pos=(0.45, 0.5, 0.8),
            fixed=True,
            batch_fixed_verts=True,
        ),
    )
    arm_load.attach(arm, parent_link_name="arm_lower", pos=(0.2, 0.0, 0.0))
    # Pendulums whose ball joint has unequal stiffnesses on its three dofs, a slide joint moving the same link
    pendulums = scene.add_entity(
        gs.morphs.MJCF(
            file=ET.tostring(slide_and_ball_joints, encoding="unicode"),
            pos=(0.0, -1.0, 0.0),
        ),
    )
    # Three copies of a tumbling free body, high enough to fall for the whole horizon: one link, a root with a fixed
    # child, and one link with armature on its angular DOFs.
    tumblers = [
        scene.add_entity(
            gs.morphs.URDF(
                file=implicit_inertial_origin_chain,
                pos=(x, 1.0, 2.0),
                merge_fixed_links=merge_fixed_links,
            ),
        )
        for x, merge_fixed_links in ((1.0, True), (1.6, False), (2.2, True))
    ]
    # A fourth copy receives a fixed entity off its center of mass, so the body it tumbles as is the pair.
    tumblers.append(
        scene.add_entity(
            gs.morphs.URDF(
                file=implicit_inertial_origin_chain,
                pos=(2.8, 1.0, 2.0),
            ),
        )
    )
    load = scene.add_entity(
        gs.morphs.URDF(
            file=implicit_inertial_origin_chain,
            pos=(2.8, 1.0, 2.0),
            fixed=True,
            batch_fixed_verts=True,
        ),
    )
    load.attach(tumblers[-1], parent_link_name=tumblers[-1].base_link.name, pos=(0.3, 0.0, 0.0))
    scene.build()
    rigid_solver = scene.rigid_solver
    # The attachment leaves the anchor of the receiving body where the build put it, so its configuration reads exactly
    # as the lone copy's, offset by the morph pose.
    assert_allclose(tumblers[-1].get_qpos() - tumblers[0].get_qpos(), (1.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), tol=gs.EPS)
    arm_links_idx = [link.idx for link in (*arm.links, *arm_load.links)]
    arm_dofs_idx = slice(arm.dof_start, arm.dof_end)
    tumblers_links_idx = [[link.idx for link in tumbler.links] for tumbler in tumblers]
    tumblers_links_idx[-1] += [link.idx for link in load.links]
    tumblers_dofs_idx = [slice(tumbler.dof_start, tumbler.dof_end) for tumbler in tumblers]
    tumblers_links_mass = [rigid_solver.get_links_mass(links_idx) for links_idx in tumblers_links_idx]
    # One row of mass fractions per tumbler turns the links' centers of mass into the tumblers' own.
    tumblers_all_links_idx = [idx for links_idx in tumblers_links_idx for idx in links_idx]
    tumblers_weights = torch.block_diag(*[(links_mass / links_mass.sum())[None] for links_mass in tumblers_links_mass])

    arm.set_dofs_position([0.5, -0.8])
    ARMATURE = 0.05
    for tumbler in tumblers:
        tumbler.set_dofs_velocity([0.0, 0.0, 0.0, 3.0, 1.0, 2.0])
    tumblers[2].set_dofs_armature(ARMATURE, dofs_idx_local=[3, 4, 5])

    # Nearly undamped contact for sphere_a: small dampratio gives very stiff elastic spring with minimal damping.
    # Contact sol_params are averaged: 0.5*(geom_a + geom_b), so both geoms must share the same params.
    plane.geoms[0].set_sol_params(undamped_sol_params)
    sphere_a.geoms[0].set_sol_params(undamped_sol_params)

    mass = sphere_a.get_links_mass()
    te_initial = sphere_a.get_total_energy()

    ke_a, pe_a, ke_b, pe_b, te_arm, ke_tumblers, vel_tumblers, pos_tumblers = [], [], [], [], [], [], [], []
    pos_tumblers.append(
        tumblers_weights @ rigid_solver.get_links_pos(tumblers_all_links_idx, ref=gs.link_ref_frame.link_COM)
    )
    vel_tumblers.append(
        tumblers_weights @ rigid_solver.get_links_vel(tumblers_all_links_idx, ref=gs.link_ref_frame.link_COM)
    )
    impact_step = -1
    for i in range(n_steps):
        scene.step()
        pos_tumblers.append(
            tumblers_weights @ rigid_solver.get_links_pos(tumblers_all_links_idx, ref=gs.link_ref_frame.link_COM)
        )
        vel_tumblers.append(
            tumblers_weights @ rigid_solver.get_links_vel(tumblers_all_links_idx, ref=gs.link_ref_frame.link_COM)
        )
        te_arm.append(
            rigid_solver.get_kinetic_energy(arm_links_idx, arm_dofs_idx)
            + rigid_solver.get_potential_energy(arm_links_idx, arm_dofs_idx)
        )
        ke_tumblers.append(
            torch.stack(
                [
                    rigid_solver.get_kinetic_energy(links_idx, dofs_idx)
                    for links_idx, dofs_idx in zip(tumblers_links_idx, tumblers_dofs_idx)
                ]
            )
        )
        ke_a.append(sphere_a.get_kinetic_energy())
        pe_a.append(sphere_a.get_potential_energy())
        ke_b.append(sphere_b.get_kinetic_energy())
        pe_b.append(sphere_b.get_potential_energy())
        if impact_step < 0 and scene.rigid_solver.collider.collider_state.n_contacts.to_numpy().any():
            impact_step = i
    assert impact_step > 0

    # Free fall: verify analytical KE and PE (semi-implicit Euler)
    # After step n: v_n = n*g*dt, z_n = h0 - g*dt^2*n*(n+1)/2
    for i in range(impact_step):
        n = i + 1
        expected_ke = 0.5 * mass * (n * g * dt) ** 2
        expected_pe = mass * g * (h0 - g * dt**2 * n * (n + 1) / 2)
        assert_allclose(ke_a[i], expected_ke, tol=tol)
        assert_allclose(pe_a[i], expected_pe, tol=tol)
        assert_allclose(ke_b[i], expected_ke, tol=tol)
        assert_allclose(pe_b[i], expected_pe, tol=tol)

    # Undamped sphere_a: energy conserved after bouncing (drift < 1%)
    te_a_final = ke_a[-1] + pe_a[-1]
    assert_allclose(te_a_final, te_initial, tol=0.01)

    # Damped sphere_b: energy strictly decreased
    te_b_final = ke_b[-1] + pe_b[-1]
    assert te_b_final < te_initial

    # Spring-driven arm with its load: nothing dissipates, so its energy holds through the swing to integration error
    te_arm = torch.stack(te_arm)
    assert_allclose(te_arm, te_arm[0], tol=0.01)
    # The springs must carry a real share of the arm's own energy, or the check above would hold with no spring term
    spring_energy = 0.5 * torch.sum(arm.get_dofs_stiffness() * arm.get_dofs_position() ** 2)
    assert spring_energy > 0.1 * arm.get_total_energy()

    # Gravity is the only force on a tumbling body, so its center of mass falls along the parabola the velocity-implicit
    # update traces, whatever the body turns about it. A body anchored on its center of mass integrates that point
    # itself and follows the parabola exactly. The pair is anchored on its first link alone: its center of mass starts
    # moving with the spin, which the parabola carries through the initial velocity, and turns about the integrated
    # origin, which leaves the parabola by the rotation of the offset over one step, a second-order term per step.
    tumblers_mass = torch.stack([links_mass.sum() for links_mass in tumblers_links_mass])
    steps = torch.arange(n_steps + 1, dtype=gs.tc_float, device=gs.device)[:, None, None]
    pos_tumblers, vel_tumblers = torch.stack(pos_tumblers), torch.stack(vel_tumblers)
    gravity = torch.tensor((0.0, 0.0, -g), dtype=gs.tc_float, device=gs.device)
    pos_expected = pos_tumblers[0] + vel_tumblers[0] * steps * dt + gravity * dt**2 * steps * (steps + 1) / 2
    assert_allclose(pos_tumblers[:, :-1], pos_expected[:, :-1], tol=tol)
    pair_offset = np.linalg.norm(tensor_to_array(pos_tumblers[0, -1] - tumblers[-1].get_pos()))
    pair_spin = np.linalg.norm(tensor_to_array(tumblers[-1].get_dofs_velocity()[3:]))
    assert_allclose(pos_tumblers[:, -1], pos_expected[:, -1], atol=n_steps * (dt * pair_spin) ** 2 * pair_offset)
    # Gravity exerts no torque about the center of mass, so the rotational energy of a tumbling body is a constant of
    # its motion. The midpoint rule keeps it, with armature the augmented energy w^T (I + A) w / 2. Each Newton solve
    # leaves a residual at the working precision, and the horizon accumulates them.
    ke_rot = torch.stack(ke_tumblers) - 0.5 * tumblers_mass * vel_tumblers[1:].square().sum(dim=-1)
    if integrator != gs.integrator.Euler:
        assert_allclose(ke_rot, ke_rot[0], tol=10.0 * tol)

    # The stiffness of a free joint gives it neither a spring nor its energy
    pe = tumblers[0].get_potential_energy()
    tumblers[0].set_dofs_stiffness(100.0)
    assert_equal(tumblers[0].get_potential_energy(), pe)

    # The spring of a ball joint derives from its energy whatever the stiffnesses of its dofs: from rest, it exerts the
    # opposite of the gradient of that energy along the angular velocity of the joint, which turns the child frame
    rigid_solver.set_gravity((0.0, 0.0, 0.0))
    pendulums_qpos = tensor_to_array(pendulums.get_qpos())
    balls = [joint for joint in pendulums.joints if joint.type == gs.JOINT_TYPE.SPHERICAL]
    for joint in balls:
        pendulums.set_dofs_stiffness([0.5, 2.0, 5.0], dofs_idx_local=joint.dofs_idx_local)
        pendulums_qpos[joint.qs_idx_local] = gu.rotvec_to_quat(np.array((1.2, -0.7, 0.9)))
    pendulums.set_qpos(pendulums_qpos)
    scene.step()
    torque = tensor_to_array(pendulums.get_dofs_actuator_force())
    eps, fd_tol = (1e-6, 1e-9) if gs.np_float == np.float64 else (1e-2, 5e-5)
    for joint in balls:
        quat = pendulums_qpos[joint.qs_idx_local]
        for i, i_d in enumerate(joint.dofs_idx_local):
            energies = []
            for sign in (1.0, -1.0):
                pendulums_qpos[joint.qs_idx_local] = gu.transform_quat_by_quat(
                    gu.rotvec_to_quat(sign * eps * np.eye(3)[i]), quat
                )
                pendulums.set_qpos(pendulums_qpos)
                energies.append(tensor_to_array(pendulums.get_potential_energy()))
            pendulums_qpos[joint.qs_idx_local] = quat
            assert_allclose(torque[i_d], -(energies[0] - energies[1]) / (2.0 * eps), tol=fd_tol)


@pytest.mark.required
@pytest.mark.parametrize("model_name", ["damped_flap"])
@pytest.mark.parametrize("integrator", [gs.integrator.Euler, gs.integrator.implicitfast])
def test_contact_energy_dissipation(xml_path, integrator, show_viewer):
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            integrator=integrator,
            # A single Newton iteration leaves the impact solve short of its fixed point, so the constraint force
            # disagrees with the solver's acceleration by a residual the flap's inertia would magnify.
            iterations=1,
            friction_cone=gs.friction_cone.elliptic,
            enable_torsional_friction=True,
            enable_rolling_friction=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.35, -0.55, 0.3),
            camera_lookat=(0.05, 0.0, 0.03),
        ),
        show_viewer=show_viewer,
    )
    entity = scene.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
        ),
    )
    scene.build()

    # Swung into the ground at zero restitution, the flap keeps a small fraction of its mechanical energy: the impact
    # and the joint damping only take energy away, and the impact solve stopping short of its fixed point pumps a
    # little back in. Integrating the residual of that solve as an impulse would instead throw the flap back up with
    # half of its energy, or blow it up at a larger step.
    entity.set_dofs_velocity(5.0)
    energy_init = tensor_to_array(entity.get_total_energy())
    for _ in range(20):
        scene.step()
    assert_allclose(entity.get_total_energy(), 0.0, atol=2e-2 * energy_init)


@pytest.mark.required
@pytest.mark.parametrize("model_name", ["resting_light_stick"])
@pytest.mark.parametrize("contact_resolution", [gs.contact_resolution.convex, gs.contact_resolution.signorini])
def test_dofs_force_balance(xml_path, contact_resolution, show_viewer):
    G = 9.81
    DT = 0.002

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0, 0, -G),
        ),
        rigid_options=gs.options.RigidOptions(
            # The velocity update is explicit and no DOF is damped, so the velocity difference over a step is the
            # acceleration the constraint solve returned.
            integrator=gs.integrator.Euler,
            friction_cone=gs.friction_cone.elliptic,
            enable_torsional_friction=True,
            enable_rolling_friction=True,
            contact_resolution=contact_resolution,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.12, -0.16, 0.07),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
        surface=gs.surfaces.Default(
            color=(0.8, 0.8, 0.8),
            smooth=False,
        ),
    )
    entity = scene.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
        ),
        surface=gs.surfaces.Default(
            color=(0.2, 0.4, 0.9),
            smooth=False,
        ),
    )
    scene.build()

    for _ in range(50):
        scene.step()

    # A slow spin of the resting stick puts its rolling friction at its bound, where the solve must still balance.
    entity.set_dofs_velocity([0.0, 0.0, 0.0, 3.5e-3, -1.75e-3, 0.0])

    weight = entity.get_mass() * G
    vel = entity.get_dofs_velocity()

    for _ in range(30):
        scene.step()
        vel_next = entity.get_dofs_velocity()
        acc = (vel_next - vel) / DT
        inertial_force = entity.get_mass_mat() @ acc
        assert_allclose(
            inertial_force / weight, entity.get_dofs_force() / weight, atol=5e-6 if gs.np_float == np.float32 else 1e-9
        )
        vel = vel_next


@pytest.mark.required
@pytest.mark.parametrize("contact_resolution", [gs.contact_resolution.convex, gs.contact_resolution.signorini])
def test_dofs_force_balance_advanced(contact_resolution, show_viewer, tol):
    DT = 0.01
    FORCE_TOL = 2e-4

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
        ),
        rigid_options=gs.options.RigidOptions(
            integrator=gs.integrator.Euler,
            friction_cone=gs.friction_cone.elliptic,
            contact_resolution=contact_resolution,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.5, 0.0, 0.8),
            camera_lookat=(0.0, 0.3, 0.5),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    hand = scene.add_entity(
        gs.morphs.URDF(
            file="urdf/shadow_hand/shadow_hand.urdf",
            pos=(0.0, 0.0, 0.5),
            euler=(-90, 0, 0),
            fixed=True,
        ),
    )
    cube = scene.add_entity(
        gs.morphs.Box(
            size=(0.05, 0.05, 0.05),
            pos=(0.03, 0.33, 0.57),
        ),
        material=gs.materials.Rigid(
            rho=400.0,
        ),
    )
    scene.build()
    hand.set_dofs_kp(5.0)
    hand.set_dofs_kv(0.1)
    hand.set_dofs_force_range(-1.0, 1.0)

    # A grasp caught mid-motion, the cube sliding over the palm under cupped fingers with several friction contacts
    # near their bound, where the friction disc radii and the normal forces converge together.
    # fmt: off
    cube.set_qpos([0.03309, 0.33606, 0.55939, -0.98304, 0.040303, -0.052302, 0.17111])
    cube.set_dofs_velocity([-0.0012282, 0.091947, -0.14901, -1.6697, -1.3792, -1.3602])
    hand.set_qpos([
        8.5606e-05, -0.066072, -0.016745, 0.5127, -0.023948, -0.0022305, 0.91073, -0.036201, 0.79698, 0.56414, 0.82663,
        0.053306, 0.82552, 0.81338, 0.74415, 0.041697, 0.70966, 0.45989, 0.76522, 0.30411, -0.013719, 1.0085, 1.0936,
        0.76916,
    ])
    hand.set_dofs_velocity([
        0.0016572, -0.52164, -0.041012, -0.28545, 0.12339, -1.0535, -0.31426, 0.18571, -0.48743, -2.3359, 0.46389,
        -0.27495, 0.2125, -1.0205, -0.1225, -0.5791, -0.60223, -1.3898, -0.61759, -0.056213, -0.44572, 1.4352, 1.0566,
        -0.58018,
    ])
    hand.control_dofs_position([
        0.0, 0.0, -0.14992, 0.98554, 0.028118, -0.21302, 1.261, 0.069669, 1.1161, 0.45466, 0.95139, 0.16301, 0.79595,
        0.59608, 1.241, 0.13232, 0.99815, 0.97538, 0.87434, 0.56709, -0.010879, 0.58655, 1.0439, 0.98966,
    ])
    # fmt: on

    vel_prev = [entity.get_dofs_velocity() for entity in (cube, hand)]
    scene.step()
    # An unconverged constraint solve leaves the integrated acceleration and the reported forces apart by its residual,
    # so the step integrates an acceleration its own forces do not produce and the friction law is violated by that
    # much. The acceleration stays the integrated quantity: re-solving it from the forces would turn the residual into
    # an impulse, which on a light body injects energy, and correcting the forces instead would break their sum over
    # the contacts, since admissible contact forces producing the acceleration are the solution of the problem itself.
    for entity, vel in zip((cube, hand), vel_prev):
        acc = (entity.get_dofs_velocity() - vel) / DT
        assert_allclose(acc, entity.get_dofs_acc(), tol=tol)
        assert_allclose(entity.get_mass_mat() @ acc, entity.get_dofs_force(), tol=FORCE_TOL)


@pytest.mark.required
@pytest.mark.precision("32")
@pytest.mark.parametrize("model_name", ["damped_pendulum_and_tilted_light_capsule"])
@pytest.mark.parametrize("contact_resolution", [gs.contact_resolution.convex, gs.contact_resolution.signorini])
def test_static_equilibrium(xml_path, contact_resolution, show_viewer, tol):
    N_STEPS = 100
    # A slight tilt and a shallow depth make the narrowphase add contacts of zero depth past the edge of the patch, and
    # a tiny spin gives them a slip velocity whose cube underflows in float32.
    BOX_TILT_DEG = 0.1
    BOX_TILT = math.radians(BOX_TILT_DEG)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.002,
        ),
        rigid_options=gs.options.RigidOptions(
            integrator=gs.integrator.Euler,
            friction_cone=gs.friction_cone.elliptic,
            enable_torsional_friction=True,
            enable_rolling_friction=True,
            contact_resolution=contact_resolution,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.15, -0.16, 0.1),
            camera_lookat=(0.0, 0.03, 0.0),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
        surface=gs.surfaces.Default(
            color=(0.8, 0.8, 0.8),
            smooth=False,
        ),
    )
    entity = scene.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
        ),
        surface=gs.surfaces.Default(
            color=(0.2, 0.4, 0.9),
            smooth=False,
        ),
    )
    scene.add_entity(
        gs.morphs.Box(
            size=(0.06, 0.06, 0.01),
            pos=(0.0, 0.06, 0.005),
        ),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.02, 0.02, 0.02),
            pos=(0.0, 0.06, 0.01 + 0.01 * (math.cos(BOX_TILT) + math.sin(BOX_TILT)) - 1e-5),
            euler=(BOX_TILT_DEG, 0.0, 0.0),
        ),
    )
    scene.build()
    capsule = entity.get_link("capsule")
    capsule_dofs_idx = capsule.joints[0].dofs_idx_local

    entity.set_dofs_velocity(2.0, entity.get_joint("shoulder").dofs_idx_local)
    box.set_dofs_velocity([0.0, 0.0, 0.0, 0.0, 0.0, 1e-15])
    for _ in range(80):
        scene.step()

    # The capsule has rocked onto its length and the box has settled on its base, and a link at rest must stay at rest
    for _ in range(N_STEPS):
        scene.step()
        vel = entity.get_dofs_velocity(capsule_dofs_idx)
        assert_allclose(vel[:3], 0.0, atol=2e-5)
        assert_allclose(vel[3:], 0.0, atol=1e-3)
        assert_allclose(box.get_dofs_velocity(), 0.0, tol=tol)


@pytest.mark.required
@pytest.mark.precision("32")
@pytest.mark.parametrize("model_name", ["stiff_contact_chain"])
@pytest.mark.parametrize("contact_resolution", [gs.contact_resolution.convex, gs.contact_resolution.signorini])
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_stiff_contact_chain_dynamics(xml_path, contact_resolution, show_viewer, tol):
    DT = 0.001
    N_STEPS = 10
    TIP_HALF_Z = 0.032

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
        ),
        rigid_options=gs.options.RigidOptions(
            integrator=gs.integrator.Euler,
            friction_cone=gs.friction_cone.elliptic,
            contact_resolution=contact_resolution,
            enable_torsional_friction=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.3, -4.4, 1.55),
            camera_lookat=(2.3, 0.0, 0.2),
        ),
        show_viewer=show_viewer,
    )
    chain = scene.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
        ),
    )
    scene.build(n_envs=2)

    # Slight 3D bend couples every DOF into the 6D contact twist of the heavy tip box, producing a nearly rank-deficient
    # Hessian whose float32 Cholesky pivots cancel without diagonal regularization.
    qpos = [0.05 * ((-1) ** i) for i in range(chain.n_dofs)]
    chain.set_dofs_position(qpos)
    for _ in range(4):
        tip_z = float(chain.links[-1].get_pos()[0, 2])
        qpos[0] += (tip_z - (TIP_HALF_Z - 1e-3)) / (chain.n_dofs * 0.3)
        chain.set_dofs_position(qpos)

    for _ in range(N_STEPS):
        vel_prev = chain.get_dofs_velocity()
        mass_mat = chain.get_mass_mat()
        scene.step()
        acc = chain.get_dofs_acc()
        force = chain.get_dofs_force()
        force_scale = force.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
        assert_allclose(chain.get_dofs_velocity(), vel_prev + DT * acc, tol=tol)
        # Pinned to ~3.4x the worst measured fp32 Newton residual (2.95e-3 on GPU convex, <5e-4 elsewhere) at default
        # tolerance=1e-5 on this ill-conditioned chain; unregularized pivot cancellation diverges to ~1.0.
        assert_allclose((mass_mat @ acc[..., None])[..., 0] / force_scale, force / force_scale, atol=1e-2)
        assert (chain.links[-1].get_pos()[..., 2] >= TIP_HALF_Z - 1e-3).all()


@pytest.mark.required
@pytest.mark.precision("32")
@pytest.mark.parametrize(
    "model_name, friction_cone, contact_resolution, impratio",
    [
        ("crossed_chains", gs.friction_cone.elliptic, gs.contact_resolution.convex, 1000.0),
        ("crossed_chains", gs.friction_cone.elliptic, gs.contact_resolution.signorini, 1000.0),
        ("forked_chain", gs.friction_cone.elliptic, gs.contact_resolution.convex, 1000.0),
        # Increasing impratio stiffens the normal response of a pyramid. A tiny step can change the support force.
        ("forked_chain", gs.friction_cone.pyramidal, gs.contact_resolution.convex, 1000.0),
        ("long_crossed_chains", gs.friction_cone.pyramidal, gs.contact_resolution.convex, 1.0),
    ],
)
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_chain_impact(xml_path, friction_cone, contact_resolution, impratio, show_viewer):
    DT = 0.005
    N_STEPS = 20
    OFFSETS = (0.0, -1e-6, 1e-6, -1e-5, 1e-5)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
        ),
        rigid_options=gs.options.RigidOptions(
            friction_cone=friction_cone,
            contact_resolution=contact_resolution,
            impratio=impratio,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.04, -0.34, 0.235),
            camera_lookat=(-0.12, -0.105, 0.0),
        ),
        show_viewer=show_viewer,
    )
    chains = scene.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
        ),
    )
    scene.build(n_envs=len(OFFSETS))

    # A small offset changes which capsules carry the impact on step five
    qpos = chains.get_qpos()
    qpos[:, 0] += torch.as_tensor(OFFSETS, dtype=gs.tc_float, device=gs.device)
    chains.set_qpos(qpos)
    energy_init = chains.get_total_energy()
    for _ in range(4):
        scene.step()
    mass_mat = chains.get_mass_mat()
    scene.step()

    # Each free root translates without damping. Its three equations measure the linear momentum balance of its whole
    # tree even when damping forces dominate at the internal joints.
    lower, upper = (joint for joint in chains.joints if joint.type == gs.JOINT_TYPE.FREE)
    translations = lower.dofs_idx_local[:3] + upper.dofs_idx_local[:3]
    inertial_force = (mass_mat[:, translations, :] @ chains.get_dofs_acc()[..., None])[..., 0]
    assert (inertial_force[:, 5] > 0.0).all()
    # Peak imbalance at impact over the FP32 offsets stayed below 0.5 mN for convex and 12 mN for Signorini
    force_tol = 1e-3 if contact_resolution == gs.contact_resolution.convex else 2e-2
    assert_allclose(inertial_force, chains.get_dofs_force(dofs_idx_local=translations), atol=force_tol)

    for _ in range(N_STEPS - 5):
        scene.step()
    assert (chains.get_total_energy() < energy_init).all()
    heights = chains.get_links_pos()[..., 1:, 2]
    # The lowest capsule rests one radius above the floor, within 2% of its radius
    assert_allclose(heights.amin(dim=-1), 0.005, atol=1e-4)


@pytest.mark.required
@pytest.mark.parametrize("model_name", ["branched_arm"])
@pytest.mark.parametrize("noslip_iterations", [0, 1])
def test_cg_joint_friction(xml_path, noslip_iterations, show_viewer, tol):
    # With one sliding joint the constraint force lies on a single axis. Conjugate gradient with the mass matrix as
    # preconditioner must recover its effect on the entire tree in one iteration. One no-slip projection also
    # cancels any torque below the sliding threshold exactly, since the dry-friction problem has only one row.
    FRICTIONLOSS = 0.1
    torques = (0.6, -0.5, 0.0, 0.06, -0.04) if noslip_iterations else (0.6, -0.5, 0.0)
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, 0.0),
        ),
        rigid_options=gs.options.RigidOptions(
            enable_collision=False,
            integrator=gs.integrator.Euler,
            constraint_solver=gs.constraint_solver.CG,
            iterations=1,
            noslip_iterations=noslip_iterations,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
            rendered_envs_idx=(0,),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.5, -2.0, 2.85),
            camera_lookat=(0.075, 0.0, 2.59),
        ),
        show_viewer=show_viewer,
    )
    arm = scene.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
        ),
    )
    scene.build(n_envs=len(torques))

    arm.set_dofs_damping(0.0)
    arm.set_dofs_frictionloss(FRICTIONLOSS, dofs_idx_local=arm.n_dofs - 1)
    torque = torch.zeros_like(arm.get_dofs_velocity())
    torque[:, -1] = torch.as_tensor(torques, dtype=gs.tc_float, device=gs.device)
    arm.control_dofs_force(torque)
    mass_mat = arm.get_mass_mat()
    scene.step()

    inertial_force = (mass_mat @ arm.get_dofs_acc()[..., None])[..., 0]
    assert_allclose(inertial_force, torque - torque.clamp(-FRICTIONLOSS, FRICTIONLOSS), tol=tol)


@pytest.mark.required
@pytest.mark.parametrize("model_name", ["long_branched_chain", "wide_tree"])
def test_mass_mat(xml_path, show_viewer, tol):
    # Create and build the scene
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.01,
            substeps=1,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    plane = scene.add_entity(
        gs.morphs.Plane(),
    )
    franka1 = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
            pos=(0, 0, 0),
        ),
        visualize_contact=True,
    )
    franka2 = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
            pos=(0, 2, 0),
        ),
        visualize_contact=True,
    )
    # High-DOF single tree: its mass submatrix exceeds GPU shared memory, exercising the cooperative >shared-cap
    # assemble (the low-DOF frankas exercise the under-cap shared-memory factor instead). Every tree of a scene holding
    # a long chain is factored along its links.
    tree = scene.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
            pos=(5, 0, 2),
        ),
    )
    scene.build()

    # Two identical entities must yield identical mass matrices, and the LTDL factor must reconstruct it.
    mass_mat_1 = franka1.get_mass_mat(decompose=False)
    mass_mat_2 = franka2.get_mass_mat(decompose=False)
    assert mass_mat_1.shape == (franka1.n_dofs, franka1.n_dofs)
    assert_allclose(mass_mat_1, mass_mat_2, tol=tol)

    mass_mat_L, mass_mat_D_inv = franka1.get_mass_mat(decompose=True)
    mass_mat = mass_mat_L.T @ torch.diag(1.0 / mass_mat_D_inv) @ mass_mat_L
    assert_allclose(mass_mat, mass_mat_1, tol=tol)

    # The cooperative >shared-cap assemble maps a flat lane index to a lower-triangular (row, col) via a float sqrt;
    # on GPUs whose sqrt undershoots perfect squares (Apple Metal: sqrt(15129) -> 122.999 instead of 123) a naive
    # inversion lands one row short on every j=0 boundary and silently drops the long-range coupling entries, leaving
    # the assembled mass matrix indefinite. A real joint-space mass matrix is always symmetric positive-definite.
    mass_mat_tree = tensor_to_array(tree.get_mass_mat(decompose=False))
    assert_allclose(mass_mat_tree, mass_mat_tree.T, tol=tol)
    assert np.linalg.eigvalsh(0.5 * (mass_mat_tree + mass_mat_tree.T)).min() > 0.0

    # On GPU the high-DOF tree factors through the register-tiled path (auto-enabled above the shared-memory cap when
    # RigidOptions.register_tiled_mass is left to its default), and along its links where its chains are long. Its LTDL
    # factor must reconstruct the mass matrix to the same accuracy as the under-cap path.
    mass_mat_tree_L, mass_mat_tree_D_inv = tree.get_mass_mat(decompose=True)
    mass_mat_tree_rec = mass_mat_tree_L.T @ torch.diag(1.0 / mass_mat_tree_D_inv) @ mass_mat_tree_L
    assert_allclose(mass_mat_tree_rec, mass_mat_tree, tol=tol)


@pytest.mark.required
@pytest.mark.parametrize("model_name", ["long_branched_chain"])
def test_branched_chain_acceleration(xml_path, show_viewer, tol):
    # Drive each branch in a separate environment. Only one of the two branches is adjacent to its parent
    # in the dof order. Both must pass the force back to the trunk and receive its acceleration.
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, 0.0),
        ),
        rigid_options=gs.options.RigidOptions(
            enable_collision=False,
            integrator=gs.integrator.Euler,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(3.0, -15.0, 6.85),
            camera_lookat=(0.0, 0.0, 6.85),
        ),
        show_viewer=show_viewer,
    )
    tree = scene.add_entity(
        morph=gs.morphs.MJCF(
            file=xml_path,
        ),
    )
    scene.build(n_envs=2, env_spacing=(1.0, 1.0))
    # Condition the mass matrix so even its dense product resolves the acceleration of a single joint.
    tree.set_dofs_armature(armature=1.0)
    tree.set_dofs_damping(damping=0.0)
    acc = torch.zeros_like(tree.get_dofs_velocity())
    for i in range(2):
        acc[i, tree.get_joint(name=f"j{i}_30").dofs_idx_local] = 1.0
    force = (tree.get_mass_mat() @ acc[..., None])[..., 0]
    tree.control_dofs_force(force)
    scene.step()
    assert_allclose(tree.get_dofs_acc(), acc, tol=tol)


@pytest.mark.required
@pytest.mark.parametrize("model_name", ["two_fixed_branches"])
def test_mass_block_partition(xml_path, show_viewer, tol):
    # Two chains rigidly attached to the fixed world are kinematically independent: the mass matrix is block-diagonal,
    # so it must partition into one kinematic tree per branch (factoring two n/2 trees instead of one dense n tree).
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            enable_collision=False,
        ),
        show_viewer=show_viewer,
    )
    entity = scene.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
        ),
    )
    scene.build(n_envs=0)

    n_dofs = entity.n_dofs
    branch = n_dofs // 2
    block_start = qd_to_numpy(scene.rigid_solver.rigid_info.dofs_mass_block_start)
    block_end = qd_to_numpy(scene.rigid_solver.rigid_info.dofs_mass_block_end)
    assert_allclose(block_start, [0] * branch + [branch] * branch, tol=0)
    assert_allclose(block_end, [branch] * branch + [n_dofs] * branch, tol=0)

    # The two branches do not couple, and the LTDL factor reconstructs the (block-diagonal) mass matrix.
    mass_mat = entity.get_mass_mat(decompose=False)
    assert_allclose(mass_mat[:branch, branch:], 0.0, tol=tol)
    mass_mat_L, mass_mat_D_inv = entity.get_mass_mat(decompose=True)
    assert_allclose(mass_mat_L.T @ torch.diag(1.0 / mass_mat_D_inv) @ mass_mat_L, mass_mat, tol=tol)


@pytest.mark.required
@pytest.mark.parametrize("use_hibernation", [False, True])
@pytest.mark.parametrize("integrator", [gs.integrator.approximate_implicitfast, gs.integrator.Euler])
def test_mass_matrix_getter(integrator, use_hibernation, show_viewer, tol):
    BOX_SIZE = 0.1
    ARMATURE = 0.2
    DAMPING = 5.0
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            integrator=integrator,
            use_hibernation=use_hibernation,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.8, 0.8, 0.5),
            camera_lookat=(0.0, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    box_rest = scene.add_entity(
        gs.morphs.Box(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            pos=(0.0, 0.0, 0.5 * BOX_SIZE),
        ),
    )
    box_drop = scene.add_entity(
        gs.morphs.Box(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            pos=(0.03, 0.0, 0.3),
        ),
    )
    scene.build(n_envs=2)
    for box in (box_rest, box_drop):
        box.set_dofs_armature(ARMATURE)
        box.set_dofs_damping(DAMPING)
    # Both boxes fall freely in the second environment, whose accelerations the factor of the mass matrix alone solves,
    # no constraint solve correcting them.
    box_rest.set_pos([[0.0, 0.0, 1.5]], envs_idx=[1])
    state = scene.get_state()

    # The mass matrix holds the armature, and none of the implicit damping terms a step folds into it
    mass_mat_rest = (tensor_to_array(box_rest.get_mass()) + ARMATURE) * np.eye(3)
    assert_allclose(box_rest.get_mass_mat()[..., :3, :3], mass_mat_rest, tol=tol)

    # The mass matrix of the first environment stays so while the resting box sleeps. Reading it or its factor before a
    # step leaves the trajectory as it is without reading them, the dropped box falling freely, and the resting box
    # falling asleep under hibernation until the dropped one lands.
    qpos_read = []
    for i_step in range(30):
        assert_allclose(box_rest.get_mass_mat(envs_idx=[0])[..., :3, :3], mass_mat_rest, tol=tol)
        if i_step % 2 == 1:
            box_rest.get_mass_mat(envs_idx=[0], decompose=True)
        scene.step()
        qpos_read.append(scene.rigid_solver.get_qpos())
    scene.reset(state)
    for i_step in range(30):
        scene.step()
        assert_equal(scene.rigid_solver.get_qpos(), qpos_read[i_step])


@pytest.mark.required
@pytest.mark.parametrize("model_name", ["spatial_inertia_inv_bodies"])
@pytest.mark.parametrize("n_envs", [0, 2])
def test_links_spatial_inertia_inv(xml_path, n_envs, show_viewer, tol):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, 0.0),
        ),
        rigid_options=gs.options.RigidOptions(
            enable_collision=False,
            integrator=gs.integrator.Euler,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(5.0, -8.0, 3.0),
            camera_lookat=(5.0, 0.0, 1.0),
        ),
        show_viewer=show_viewer,
    )
    bodies = scene.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
        ),
    )
    scene.build(n_envs=n_envs)
    solver = scene.rigid_solver

    # At the neutral configuration and each link's COM, the mean diagonal entries of the translational and rotational
    # blocks equal the solver's constraint inverse weights.
    links_pos = solver.get_links_pos(relative=False)
    links_quat = solver.get_links_quat(relative=False)
    links_com = solver.get_links_COM()
    com_world = links_pos + gu.transform_by_quat(links_com, links_quat)
    spatial_inertia_inv = solver.get_links_spatial_inertia_inv(pos=com_world)
    invweight = solver.get_links_invweight()
    assert_allclose(spatial_inertia_inv, spatial_inertia_inv.mT, tol=tol)
    assert_allclose(
        torch.diagonal(spatial_inertia_inv[..., :3, :3], dim1=-2, dim2=-1).mean(dim=-1), invweight[..., 0], tol=tol
    )
    assert_allclose(
        torch.diagonal(spatial_inertia_inv[..., 3:, 3:], dim1=-2, dim2=-1).mean(dim=-1), invweight[..., 1], tol=tol
    )

    # Default pos=None evaluates at each link's origin, and subset selections match the full query.
    spatial_inertia_inv_origins = solver.get_links_spatial_inertia_inv()
    assert_allclose(spatial_inertia_inv_origins, solver.get_links_spatial_inertia_inv(pos=links_pos), tol=tol)
    subset_links_idx = [bodies.get_link("wheel").idx, bodies.get_link("lid").idx]
    assert_allclose(
        solver.get_links_spatial_inertia_inv(links_idx=subset_links_idx),
        spatial_inertia_inv_origins[..., subset_links_idx, :, :],
        tol=tol,
    )
    assert_allclose(
        solver.get_links_spatial_inertia_inv(links_idx=tuple(subset_links_idx)),
        spatial_inertia_inv_origins[..., subset_links_idx, :, :],
        tol=tol,
    )
    if n_envs > 0:
        assert_allclose(
            solver.get_links_spatial_inertia_inv(links_idx=subset_links_idx[0], envs_idx=1),
            spatial_inertia_inv_origins[1:2, subset_links_idx[0] : subset_links_idx[0] + 1],
            tol=tol,
        )

    # In a non-trivial rotated pose from rest, every column at an off-COM point equals the instantaneous spatial
    # acceleration under a unit force or torque applied at that point.
    qpos = bodies.get_qpos().clone()
    qpos[..., 3:7] = torch.tensor((0.5, 0.5, -0.5, 0.5), dtype=gs.tc_float, device=gs.device)
    wheel_q_idx = bodies.get_link("wheel").joints[0].qs_idx_local[0]
    qpos[..., wheel_q_idx] = 0.6
    ball_qs_idx = bodies.get_link("ball").joints[0].qs_idx_local
    ball_quat = torch.tensor((0.8, 0.3, -0.4, 0.33166248), dtype=gs.tc_float, device=gs.device)
    qpos[..., ball_qs_idx] = ball_quat / torch.linalg.norm(ball_quat)
    bodies.set_qpos(qpos)
    bodies.set_dofs_velocity(0.0)

    offsets = (
        ("rod", (0.1, -0.05, 0.03)),
        ("wheel", (0.12, 0.0, 0.08)),
        ("slider", (0.02, 0.03, 0.04)),
        ("ball", (0.05, -0.02, -0.25)),
        ("base", (0.08, 0.05, 0.04)),
        ("lid", (0.09, -0.04, 0.01)),
        ("fixed", (0.05, 0.0, 0.0)),
    )
    for name, offset_world in offsets:
        link = bodies.get_link(name)
        offset_t = torch.tensor(offset_world, dtype=gs.tc_float, device=gs.device)
        point = link.get_pos(relative=False) + offset_t
        spatial_inertia_inv_expected = solver.get_links_spatial_inertia_inv(link.idx, pos=point)[..., 0, :, :]
        spatial_inertia_inv_acc = torch.zeros_like(spatial_inertia_inv_expected)
        for i in range(6):
            bodies.set_qpos(qpos)
            bodies.set_dofs_velocity(0.0)
            wrench = [0.0, 0.0, 0.0]
            wrench[i % 3] = 1.0
            if i < 3:
                link.apply_external_wrench(force=wrench, pos=point)
            else:
                link.apply_external_wrench(torque=wrench)
            scene.step()
            lin_acc = solver.get_links_acc(link.idx, relative=False)[..., 0, :]
            ang_acc = solver.get_links_acc_ang(link.idx)[..., 0, :]
            point_acc = lin_acc + torch.linalg.cross(ang_acc, offset_t.expand_as(ang_acc), dim=-1)
            spatial_inertia_inv_acc[..., :3, i] = point_acc
            spatial_inertia_inv_acc[..., 3:, i] = ang_acc
        assert_allclose(spatial_inertia_inv_acc, spatial_inertia_inv_expected, tol=tol)

    # Mass matrix factor freshness is tracked across queries and invalidated by inertial updates.
    slider = bodies.get_link("slider")
    slider_dof_idx = slider.joints[0].dofs_idx_local
    slider_armature = bodies.get_dofs_armature(slider_dof_idx)[..., 0]
    assert_allclose(
        solver.get_links_spatial_inertia_inv(slider.idx)[..., 0, 2, 2], 1.0 / (2.0 + slider_armature), tol=tol
    )
    assert solver.changelog.is_fresh(solver.rigid_info.mass_mat_L)
    bodies.set_dofs_armature(2.0, slider_dof_idx)
    assert not solver.changelog.is_fresh(solver.rigid_info.mass_mat_L)
    assert_allclose(solver.get_links_spatial_inertia_inv(slider.idx)[..., 0, 2, 2], 0.25, tol=tol)
    assert solver.changelog.is_fresh(solver.rigid_info.mass_mat_L)


@pytest.mark.required
@pytest.mark.parametrize(
    "box_position, n_envs",
    [
        ("after", 0),
        ("after", 2),
        ("between", 2),
        ("inside", 2),
        ("inside_target", 2),
    ],
)
def test_merged_vs_attached_entities_consistency(merged_arm_hand_models, box_position, n_envs, show_viewer, tol):
    # A tree merged across several entities by attach() - a hand on the arm tip, a second chained onto that hand's
    # palm, a third on another branch - has the same mass matrix, LTDL factor, and one-step dynamics as the single
    # equivalent entity, and a free body stays block-diagonal from it. Layouts interleaving the free body's DOFs
    # inside the merged block ('between', 'inside', 'inside_target') make attach() raise their cause-specific error.
    mono_xml, arm_xml, arm_box_last_xml, arm_box_first_xml, hand_xml = merged_arm_hand_models
    arm_xml_by_box_position = {
        "after": arm_xml,
        "between": arm_xml,
        "inside": arm_box_last_xml,
        "inside_target": arm_box_first_xml,
    }
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            enable_collision=False,
        ),
        show_viewer=show_viewer,
    )
    mono = scene.add_entity(
        gs.morphs.MJCF(
            file=mono_xml,
        ),
    )
    arm = scene.add_entity(
        gs.morphs.MJCF(
            file=arm_xml_by_box_position[box_position],
        ),
    )
    box_morph = gs.morphs.Box(
        size=(0.1, 0.1, 0.1),
        pos=(0.0, 2.0, 1.0),
    )
    if box_position == "between":
        box = scene.add_entity(box_morph)
    hand = scene.add_entity(
        gs.morphs.MJCF(
            file=hand_xml,
        ),
    )
    hand_chained = scene.add_entity(
        gs.morphs.MJCF(
            file=hand_xml,
        ),
    )
    hand_branch = scene.add_entity(
        gs.morphs.MJCF(
            file=hand_xml,
        ),
    )
    if box_position == "after":
        box = scene.add_entity(box_morph)
    # Chained attach runs before its own parent is attached: re-rooting is transitive, so the order is free.
    hand_chained.attach(hand, "palm")
    if box_position == "between":
        with np.testing.assert_raises_regex(gs.GenesisException, "Instantiate attached entities consecutively"):
            hand.attach(arm, "tip")
        return
    if box_position == "inside":
        with np.testing.assert_raises_regex(gs.GenesisException, "Declare the attached-onto tree last"):
            hand.attach(arm, "tip")
        return
    hand.attach(arm, "tip")
    hand_branch.attach(arm, "a2")
    # A free body attached onto a link the world carries is carried by it too
    pedestal = scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, -2.0, 0.1),
            fixed=True,
        )
    )
    mounted = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, -2.0, 0.5),
        )
    )
    mounted.attach(pedestal, pedestal.base_link.name, pos=(0.0, 0.0, 0.15))
    if box_position == "inside_target":
        hand_box = scene.add_entity(
            gs.morphs.MJCF(
                file=hand_xml,
            ),
        )
        with np.testing.assert_raises_regex(gs.GenesisException, "Load the parent's trees as separate entities"):
            hand_box.attach(arm, "freebox")
        return
    scene.build(n_envs=n_envs)

    # attach() re-roots every child link - including previously attached grandchildren - into the parent's tree.
    tip_link = arm.get_link("tip")
    assert hand.base_link.parent_idx == tip_link.idx
    assert hand_chained.base_link.parent_idx == hand.get_link("palm").idx
    assert hand_branch.base_link.parent_idx == arm.get_link("a2").idx
    for child in (hand, hand_chained, hand_branch):
        assert_equal([link.root_idx for link in child.links], tip_link.root_idx)
    assert all(link.is_fixed for link in mounted.links)
    assert mounted.n_dofs == 0
    mounted_verts = mounted.get_verts()
    assert_allclose(mounted_verts.min(dim=-2).values, (-0.05, -2.05, 0.2), tol=tol)
    assert_allclose(mounted_verts.max(dim=-2).values, (0.05, -1.95, 0.3), tol=tol)

    mono_dofs = torch.arange(mono.dof_start, mono.dof_start + mono.n_dofs)
    hands = (hand, hand_chained, hand_branch)
    pair_dofs = torch.cat(
        [
            torch.arange(arm.dof_start, arm.dof_start + arm.n_dofs),
            *(torch.arange(h.dof_start, h.dof_start + h.n_dofs) for h in hands),
        ]
    )
    box_dofs = torch.arange(box.dof_start, box.dof_start + box.n_dofs)

    solver = scene.rigid_solver
    mass_mat = solver.get_mass_mat(decompose=False)
    # The merged tree reproduces the single equivalent entity's full coupled mass matrix.
    assert_allclose(mass_mat[..., pair_dofs[:, None], pair_dofs], mass_mat[..., mono_dofs[:, None], mono_dofs], tol=tol)
    # The free body is a separate kinematic tree, so it stays block-diagonal from the merged tree.
    assert_allclose(mass_mat[..., pair_dofs[:, None], box_dofs], 0.0, tol=tol)
    # The LTDL factor reconstructs the mass matrix.
    mass_mat_L, mass_mat_D_inv = solver.get_mass_mat(decompose=True)
    reconstructed = mass_mat_L.transpose(-2, -1) @ (mass_mat_L * (1.0 / mass_mat_D_inv).unsqueeze(-1))
    assert_allclose(reconstructed, mass_mat, tol=tol)

    # One step from a nontrivial pose at rest: the post-step velocities (accelerations times dt, from zero) match the
    # single equivalent entity's, exercising the solve. Joint damping on every DOF sends the merged tree through the
    # implicit damping pass, whose correction spans the attached entities as it spans the single equivalent entity.
    DAMPING = 0.5
    q = np.linspace(-0.3, 0.3, mono.n_dofs)
    mono.set_dofs_position(q)
    mono.set_dofs_damping(DAMPING)
    arm.set_dofs_position(q[: arm.n_dofs])
    arm.set_dofs_damping(DAMPING)
    i_q = arm.n_dofs
    for h in hands:
        h.set_dofs_position(q[i_q : i_q + h.n_dofs])
        h.set_dofs_damping(DAMPING)
        i_q += h.n_dofs
    scene.step()

    pair_vel = torch.cat([arm.get_dofs_velocity(), *(h.get_dofs_velocity() for h in hands)], dim=-1)
    assert_allclose(pair_vel, mono.get_dofs_velocity(), tol=tol)

    # The mass matrix reassembled at the new configuration matches too: cross-entity couplings are written by the
    # block-root entity, so they cannot lag one recompute behind when the configuration changes.
    mass_mat = solver.get_mass_mat(decompose=False)
    assert_allclose(mass_mat[..., pair_dofs[:, None], pair_dofs], mass_mat[..., mono_dofs[:, None], mono_dofs], tol=tol)


@pytest.mark.slow  # ~500s
@pytest.mark.required
@pytest.mark.parametrize("precision", ["32", "64"])
@pytest.mark.parametrize("backend", [gs.gpu])
def test_cholesky_tiling(monkeypatch, tol):
    rigid_config_init_orig = RigidConfig.__init__

    values = []
    for enable_tiled_cholesky in (True, False):
        # Static configs are immutable, so the flags are forced where the solver constructs its config rather than
        # written on the built solver.
        def rigid_config_init(self, **kwargs):
            kwargs["enable_tiled_cholesky_mass_matrix"] = enable_tiled_cholesky
            if not enable_tiled_cholesky:
                kwargs["enable_fused_smooth_acc_solve"] = False
            rigid_config_init_orig(self, **kwargs)

        monkeypatch.setattr(RigidConfig, "__init__", rigid_config_init)

        scene = gs.Scene(
            rigid_options=gs.options.RigidOptions(
                constraint_solver=gs.constraint_solver.Newton,
                iterations=1,
                sparse_solve=False,
            ),
            show_viewer=False,
            show_FPS=False,
        )
        scene.add_entity(gs.morphs.Plane())
        gs_robot = scene.add_entity(
            gs.morphs.URDF(
                file="urdf/go2/urdf/go2.urdf",
            ),
        )
        scene.build(n_envs=2)
        assert scene.rigid_solver.rigid_config.enable_tiled_cholesky_mass_matrix == enable_tiled_cholesky

        scene.step()
        assert not scene.get_error_envs_mask().any()
        assert (qd_to_numpy(scene.rigid_solver.constraint_solver.constraint_state.n_rows) > 0).all()

        Mgrad = qd_to_numpy(scene.rigid_solver.constraint_solver.constraint_state.Mgrad)
        assert np.linalg.norm(Mgrad) > 5.0
        values.append(Mgrad)

    # analysis for choice tolerance: https://github.com/Genesis-Embodied-AI/Genesis/pull/2659#discussion_r3041684256
    assert_allclose(*values, tol=5e-4)


@pytest.mark.required
@pytest.mark.use_deterministic_algorithms(False)
@pytest.mark.parametrize("backend", [gs.gpu])
@pytest.mark.parametrize(
    "n_stack, n_grid, is_gpu_saturated, n_envs",
    [
        (3, 9, False, 2),
        # In performance mode, two boxes carry too few dofs for the tiled factor seed once the envs saturate the GPU, so
        # both arms seed and factor the solve one env per thread
        pytest.param(1, 0, True, 2, marks=pytest.mark.performance_mode(True)),
        pytest.param(1, 0, False, 2, marks=pytest.mark.performance_mode(True)),
        # Above island_tile_cap_last across multiple waves with heterogeneous island sizes and an interleaved below-cap env
        (3, None, False, 5),
        # Single-island articulated robot with odd n_envs and one non-contacting env, exercising multi-warp blocks
        pytest.param(0, 0, False, 3, marks=pytest.mark.performance_mode(True)),
    ],
)
def test_solve_arm_equivalence(n_stack, n_grid, is_gpu_saturated, n_envs, monkeypatch, show_viewer, tol):
    SIZE = 0.1
    N_STEPS = 12
    is_single_robot = n_stack == 0 and n_grid == 0
    is_above_cap = n_grid is None
    if is_above_cap:
        tile_cap = get_gpu_shared_tile_sizes(8)[-1]
        n_pile_small = tile_cap // 6 + 1
        n_blocks_small = (6 * n_pile_small + 31) // 32
        n_grid = (n_blocks_small * 32) // 6 + 1

    # The choice of arm is left open, so that the dispatcher deems both of them eligible whatever the scene
    init_orig = RigidConfig.__init__

    def init_open_choice(self, *args, **kwargs):
        kwargs["prefer_decomposed_solver"] = -1
        init_orig(self, *args, **kwargs)

    monkeypatch.setattr(RigidConfig, "__init__", init_open_choice)
    if is_gpu_saturated:
        # A small-scale stand-in for more envs than the GPU has cores
        monkeypatch.setattr("genesis.engine.solvers.rigid.rigid_solver.get_gpu_core_count", lambda: 1)
    if is_above_cap:
        monkeypatch.setattr(constraint_solver, "_ABOVE_CAP_WAVE_MAX", 2)

    rigid_options = None
    if is_above_cap:
        rigid_options = gs.options.RigidOptions(
            max_collision_pairs=max(500, 12 * n_grid),
        )
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.01,
            gravity=(0.0, 0.0, -9.81),
        ),
        rigid_options=rigid_options,
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.1, -1.1, 0.7),
            camera_lookat=(1.1, 0.1, 0.05),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    if is_single_robot:
        robot = scene.add_entity(
            gs.morphs.URDF(
                file="urdf/go2/urdf/go2.urdf",
            ),
        )
        scene.build(n_envs=n_envs, env_spacing=(6.0, 6.0))
        # Center all joints inside their limits (go2's qpos0 violates knee limits), rest envs 1..2 gently in contact,
        # and lift env 0 out of contact so warp 0 skips while warp 1 runs in block 0, and warp 1 is idle in block 1.
        lower, upper = robot.get_dofs_limit()
        joint_dofs = slice(6, robot.n_dofs)
        robot.set_dofs_position(0.5 * (lower[joint_dofs] + upper[joint_dofs]), dofs_idx_local=range(6, robot.n_dofs))
        pos = robot.get_pos()
        pos[1:, 2] -= robot.get_AABB()[1:, 0, 2] + 5e-3
        pos[0, 2] = 1.0
        robot.set_pos(pos)
    else:
        # Islands of one body, a stack and a grid at once, each sunk a ten-thousandth of its height so contact has depth
        positions = [(0.0, 0.0, (1 - 1e-4) * SIZE / 2)]
        positions += [(10 * SIZE, 0.0, (1 - 1e-4) * SIZE * (0.5 + i)) for i in range(n_stack)]
        if is_above_cap:
            grid_cols = math.ceil(math.sqrt(n_grid))
            positions += [
                (
                    20 * SIZE + (1 - 1e-4) * SIZE * (i % grid_cols),
                    (1 - 1e-4) * SIZE * (i // grid_cols),
                    (1 - 1e-4) * SIZE / 2,
                )
                for i in range(n_grid)
            ]
        else:
            positions += [(20 * SIZE + SIZE * (i % 3), SIZE * (i // 3), (1 - 1e-4) * SIZE / 2) for i in range(n_grid)]
        boxes = [
            scene.add_entity(
                gs.morphs.Box(
                    size=(SIZE, SIZE, SIZE),
                    pos=pos,
                ),
            )
            for pos in positions
        ]
        scene.build(n_envs=n_envs, env_spacing=(6.0, 6.0))
        if is_above_cap:
            # Envs 0 & 3 keep the full n_grid island (n_blocks_small + 1 tile blocks). Envs 1 & 4 pull out the trailing
            # boxes to leave n_pile_small (n_blocks_small tile blocks), putting heterogeneous island sizes in the same wave.
            # Env 2 spaces all grid boxes apart (0 above-cap islands, skipped between waves 1 and 2).
            grid_boxes = boxes[1 + n_stack :]
            for i_box, box in enumerate(grid_boxes):
                box_pos = (
                    20 * SIZE + 2.5 * SIZE * (i_box % grid_cols),
                    2.5 * SIZE * (i_box // grid_cols),
                    (1 - 1e-4) * SIZE / 2,
                )
                box.set_pos(box_pos, envs_idx=2)
            for i_moved, box in enumerate(grid_boxes[n_pile_small:]):
                box.set_pos((35 * SIZE + 2.5 * SIZE * i_moved, 0.0, (1 - 1e-4) * SIZE / 2), envs_idx=[1, 4])
    solver = scene.rigid_solver
    constraint_state = solver.constraint_solver.constraint_state
    dofs = solver.dyn_state.dofs
    assert solver.rigid_config.enable_tiled_island_seed == (not is_gpu_saturated)
    assert solver.rigid_config.enable_multiblock_island_factor == is_above_cap
    assert solver.rigid_config.is_single_island == is_single_robot

    # Selecting by index into the candidates the dispatcher deems eligible replaces its whole decision, the timing it
    # would do and any QD_PERFDISPATCH_FORCE in the environment alike, and demanding more than one candidate means a
    # selection that stopped working fails here instead of quietly comparing one implementation against itself.
    selected = 0

    def call_selected(self, *args, **kwargs):
        eligible = self._get_compatible_functions(*args, **kwargs)
        # Registration order, so an index means the same implementation on every call and every run.
        candidates = [impl for impl in self._dispatch_impls if impl in eligible]
        assert len(candidates) > 1
        return candidates[selected](*args, **kwargs)

    monkeypatch.setattr(PerformanceDispatcher, "__call__", call_selected)

    # A solve leaves its own inputs changed: the warm start it wrote, the factor and active set the incremental path
    # maintains across calls, and the applied force it folded the constraint force into. The second implementation gets
    # all of them back exactly as the first one received them, or it would be solving a different problem.
    solve_inputs = (
        constraint_state.qacc_ws,
        constraint_state.is_warmstart,
        constraint_state.is_active,
        constraint_state.was_active,
        constraint_state.incr_changed_idx,
        constraint_state.n_incr_changed,
        constraint_state.nt_H,
        constraint_state.nt_jacobi,
        constraint_state.n_solver_iters,
        constraint_state.is_improved,
        dofs.force,
    )

    accelerations = []
    warmstarts = []

    def solve_compared(*args):
        nonlocal selected
        inputs = [qd_to_numpy(tensor, copy=True) for tensor in solve_inputs]
        accelerations.clear()
        warmstarts[:] = inputs[:1]
        # The candidate order is fixed, so solving with index 0 last leaves the trajectory to one implementation.
        for selected in (1, 0):
            for tensor, value in zip(solve_inputs, inputs):
                tensor.from_numpy(value)
            constraint_solver.solve_body(*args)
            accelerations.append(qd_to_numpy(constraint_state.qacc, copy=True))

    monkeypatch.setattr("genesis.engine.solvers.rigid.rigid_solver.solve_body", solve_compared)

    # Every body is pushed and twisted by a new random wrench each step, a fraction of what tips or slides it, so that
    # no solve starts from a warm start that already resolves it: resting bodies would leave both implementations
    # returning that common warm start untouched.
    if is_single_robot:
        dofs_force_scale = np.concatenate(((80.0, 80.0, 20.0, 5.0, 5.0, 5.0), np.full(solver.n_dofs - 6, 3.0)))
    else:
        dofs_force_scale = np.tile((1.0, 1.0, 1.0, 0.02, 0.02, 0.02), len(positions))
    accelerations_gap = np.empty(N_STEPS)
    for i_step in range(N_STEPS):
        forces = np.random.uniform(-1.0, 1.0, size=(n_envs, solver.n_dofs)) * dofs_force_scale
        if is_single_robot:
            forces[0] = 0.0
        solver.control_dofs_force(forces)
        scene.step()
        assert not solver.get_error_envs_mask().any()
        # Neither implementation may be compared on a solve that had nothing to resolve
        n_rows = qd_to_numpy(constraint_state.n_rows)
        if is_single_robot:
            assert n_rows[0] == 0 and (n_rows[1:] > 0).all()
        else:
            assert (n_rows >= 16 * len(positions)).all()

        compared, reference = accelerations
        contact_envs = slice(1, None) if is_single_robot else slice(None)
        assert (np.abs(reference[:, contact_envs] - warmstarts[0][:, contact_envs]).max(axis=0) > tol).all()
        # The two implementations spread every reduction, factor and solve differently, so their accelerations land
        # within rounding of each other. They may share enough of the first iterations to agree bit for bit at a step
        # converging early, never at every step: a gap of zero throughout means that one of them ran twice.
        accelerations_gap[i_step] = np.abs(compared.astype(np.float64) - reference.astype(np.float64)).max()
        assert_allclose(compared, reference, tol=tol, err_msg=f"step {i_step}")
    assert accelerations_gap.max() > 0.0


@pytest.mark.slow  # ~200s
@pytest.mark.precision("32")
@pytest.mark.parametrize("backend", [gs.cuda])
def test_cholesky_tiling_large_shared_memory(show_viewer):
    from cuda.bindings import runtime  # Transitive dependency of torch CUDA

    _, max_shared_mem = runtime.cudaDeviceGetAttribute(
        runtime.cudaDeviceAttr.cudaDevAttrMaxSharedMemoryPerBlockOptin, gs.device.index
    )
    if max_shared_mem <= 49152:
        pytest.skip("GPU does not support opt-in shared memory beyond the default 48kB")

    # Stack 19 free boxes (6 DOFs each = 114 total) to exceed the default 48kB tiling limit of 110 DOFs for f32
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            constraint_solver=gs.constraint_solver.Newton,
            sparse_solve=False,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.5, 1.7, 3.0),
            camera_lookat=(0.0, 0.0, 1.7),
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    scene.add_entity(gs.morphs.Plane())
    for i in range(19):
        scene.add_entity(
            gs.morphs.Box(
                size=(0.1, 0.1, 0.1),
                pos=(0, 0, 0.5 + i * 0.15),
            )
        )
    scene.build(n_envs=2)

    assert scene.rigid_solver.n_dofs == 114
    assert scene.rigid_solver.rigid_config.island_tile_cap_last >= 114

    scene.step()
    assert not scene.get_error_envs_mask().any()
