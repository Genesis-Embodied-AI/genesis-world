import mujoco
import numpy as np
import pytest
import torch

import genesis as gs
import genesis.utils.geom as gu
from genesis.utils.misc import tensor_to_array

from ..utils.assertions import assert_allclose, assert_equal
from ..utils.mujoco_parity import (
    _get_model_mappings,
    check_mujoco_data_consistency,
    check_mujoco_model_consistency,
    init_paired_simulators,
    set_paired_inertial_properties,
    simulate_and_check_mujoco_consistency,
)


@pytest.mark.required
@pytest.mark.parametrize("model_name", ["scaled_mjcf_joint_equalities"])
@pytest.mark.parametrize("gs_solver, gs_integrator", [(gs.constraint_solver.Newton, gs.integrator.implicitfast)])
@pytest.mark.parametrize("backend", [gs.cpu])
def test_equality_joint(gs_sim, mj_sim, tol):
    (entity,) = gs_sim.entities
    qpos = entity.get_qpos()
    (i_unrelated_q,) = entity.get_joint("unrelated").qs_idx_local
    qpos[i_unrelated_q] = 1.0
    simulate_and_check_mujoco_consistency(gs_sim, mj_sim, qpos=qpos, num_steps=50, tol=tol)


@pytest.mark.parametrize("model_name", ["mimic_hinges"])
@pytest.mark.parametrize("gs_solver", [gs.constraint_solver.CG, gs.constraint_solver.Newton])
@pytest.mark.parametrize("gs_integrator", [gs.integrator.implicitfast, gs.integrator.Euler])
@pytest.mark.parametrize("backend", [gs.cpu])
def test_equality_joint_mimic(gs_sim, mj_sim, tol):
    (gs_robot,) = gs_sim.entities
    assert gs_robot.n_equalities == 1

    qpos = np.array((0.0, -1.0))
    qvel = np.array((1.0, -0.3))
    simulate_and_check_mujoco_consistency(gs_sim, mj_sim, qpos, qvel, num_steps=300, tol=tol)

    (entity,) = gs_sim.entities
    qpos = entity.get_qpos()
    assert_allclose(qpos[0], qpos[1], tol=tol)


# Must disable self-collision caused by closing the kinematic chain (adjacent link filtering is not enough)
@pytest.mark.required
@pytest.mark.enable_collision(False)
@pytest.mark.parametrize("xml_path", ["xml/four_bar_linkage_weld.xml", "xml/weld.xml", "xml/connect.xml"])
@pytest.mark.parametrize("gs_solver", [gs.constraint_solver.Newton])
@pytest.mark.parametrize("gs_integrator", [gs.integrator.Euler])
@pytest.mark.parametrize("backend", [gs.cpu])
def test_equality_link(gs_sim, mj_sim):
    mj_sim.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT

    # Set the time constant of the constraints on both engines to improve numerical stability
    TIME_CONSTANT = 0.02
    for entity in gs_sim.entities:
        for equality in entity.equalities:
            equality.set_sol_params((TIME_CONSTANT, *tensor_to_array(equality.desc.sol_params)[1:]))
    mj_sim.model.eq_solref[:, 0] = TIME_CONSTANT

    # Randomize the initial condition for force convergence of the constraints
    np.random.seed(0)
    qpos = np.random.rand(gs_sim.rigid_solver.n_qs) * 0.1

    # Note that the world frame in which weld constraint is computed is different between Mujoco and Genesis for sites.
    # Mujoco is using site 1, whereas Genesis is using parent link frame of site 1 since it has no notion of site.
    ignore_constraints = np.any(
        (mj_sim.model.eq_objtype == mujoco.mjtObj.mjOBJ_SITE) & (mj_sim.model.eq_type == mujoco.mjtEq.mjEQ_WELD)
    )
    simulate_and_check_mujoco_consistency(
        gs_sim, mj_sim, qpos, num_steps=300, tol=1e-7, ignore_constraints=ignore_constraints
    )


@pytest.mark.parametrize("model_name", ["box_plan"])
@pytest.mark.parametrize(
    "gs_solver, gs_integrator",
    [
        (gs.constraint_solver.CG, gs.integrator.implicitfast),
        pytest.param(gs.constraint_solver.CG, gs.integrator.Euler, marks=pytest.mark.required),
        pytest.param(gs.constraint_solver.Newton, gs.integrator.implicitfast, marks=pytest.mark.required),
        (gs.constraint_solver.Newton, gs.integrator.Euler),
        # Elliptic (second-order) friction cone must match MuJoCo's elliptic cone. The box lands and slides with an
        # initial tangential + angular velocity so the tangential cone rows are exercised in both the sliding (cone
        # boundary) and sticking (bottom) regimes.
        pytest.param(
            gs.constraint_solver.CG,
            gs.integrator.implicitfast,
            marks=(pytest.mark.friction_cone(gs.friction_cone.elliptic), pytest.mark.required),
        ),
        pytest.param(
            gs.constraint_solver.Newton,
            gs.integrator.implicitfast,
            marks=pytest.mark.friction_cone(gs.friction_cone.elliptic),
        ),
    ],
)
@pytest.mark.parametrize("backend", [gs.cpu])
def test_box_plane_dynamics(gs_sim, mj_sim, tol):
    cube_pos = np.array([0.0, 0.0, 0.6])
    cube_quat = np.random.rand(4)
    cube_quat /= np.linalg.norm(cube_quat)
    qpos = np.concatenate((cube_pos, cube_quat))
    qvel = np.random.rand(6) * 0.2
    simulate_and_check_mujoco_consistency(gs_sim, mj_sim, qpos, qvel, num_steps=150, tol=tol)


@pytest.mark.required
@pytest.mark.split_entities
@pytest.mark.parametrize("model_name", ["free_boxes_and_slider"])
@pytest.mark.parametrize("gs_solver, gs_integrator", [(gs.constraint_solver.Newton, gs.integrator.implicitfast)])
@pytest.mark.parametrize("backend", [gs.cpu])
def test_mean_inertia_across_entities(gs_sim, mj_sim, tol):
    # Mujoco holds the three boxes in one model while Genesis holds one entity per box. The mean inertia the constraint
    # solver scales its tolerances by is a scene aggregate, so it must come out the same however the same bodies are
    # grouped into entities, which one entity per box is what tells apart. The sliding box carries an armature on a
    # body MuJoCo weighs by a rule of its own, so its constraint weights hold the general rule both engines settle on.
    # Each box resting on the plane is an island of its own on both sides, a thousandfold apart in mass, so each one
    # converges on its own inertia scale and the light box settles to the same rest as MuJoCo's.
    simulate_and_check_mujoco_consistency(gs_sim, mj_sim, num_steps=10, tol=tol)

    # The runtime inertial setters derive the constraint weights and the mean inertia anew, which the model consistency
    # check then holds against the constants MuJoCo recomputes for the same change.
    set_paired_inertial_properties(
        gs_sim, mj_sim, armature_ratio=3.0, mass_ratio=0.5, inertia_ratio=2.0, com_offset=(0.01, -0.02, 0.03)
    )
    simulate_and_check_mujoco_consistency(gs_sim, mj_sim, num_steps=10, tol=tol)


@pytest.mark.required("sparse")
@pytest.mark.parametrize("model_name", ["hinge_slide"])
@pytest.mark.parametrize("gs_solver", [gs.constraint_solver.CG, gs.constraint_solver.Newton])
@pytest.mark.parametrize("gs_integrator", [gs.integrator.implicitfast, gs.integrator.Euler])
@pytest.mark.parametrize("backend", [gs.cpu])
def test_frictionloss(gs_sim, mj_sim, tol):
    qvel = np.array([0.7, -0.9])
    simulate_and_check_mujoco_consistency(gs_sim, mj_sim, qvel=qvel, num_steps=2000, tol=tol)

    (entity,) = gs_sim.entities
    assert_allclose(entity.get_dofs_velocity(), 0.0, tol=1e-2)


@pytest.mark.required
@pytest.mark.friction_torsional(True)
@pytest.mark.parametrize(
    "model_name",
    [
        "sphere_plane_spin",
        pytest.param("sphere_plane_roll", marks=pytest.mark.friction_rolling(True)),
    ],
)
@pytest.mark.parametrize(
    "gs_solver, gs_integrator",
    [
        (gs.constraint_solver.Newton, gs.integrator.Euler),
        pytest.param(
            gs.constraint_solver.Newton, gs.integrator.Euler, marks=pytest.mark.friction_cone(gs.friction_cone.elliptic)
        ),
    ],
)
@pytest.mark.parametrize("backend", [gs.cpu])
def test_torsional_and_rolling_friction(gs_sim, mj_sim, tol):
    # Sliding while spinning and rolling couples every friction axis through slip, stick, and rest. The slight
    # initial penetration makes the contact exist from the first step.
    qpos = np.array([0.0, 0.0, 0.0999, 1.0, 0.0, 0.0, 0.0])
    qvel = np.array([0.5, 0.0, 0.0, 0.0, 4.0, 3.0])
    simulate_and_check_mujoco_consistency(gs_sim, mj_sim, qpos=qpos, qvel=qvel, num_steps=60, tol=tol)


@pytest.mark.required("sparse")
@pytest.mark.adjacent_collision(True)
@pytest.mark.parametrize("model_name", ["chain_capsule_hinge_mesh"])  # FIXME: , "chain_capsule_hinge_capsule"])
@pytest.mark.parametrize("gs_solver", [gs.constraint_solver.CG, gs.constraint_solver.Newton])
@pytest.mark.parametrize("gs_integrator", [gs.integrator.implicitfast, gs.integrator.Euler])
@pytest.mark.parametrize("gjk_collision", [True, False])
@pytest.mark.parametrize("backend", [gs.cpu])
def test_simple_kinematic_chain(gs_sim, mj_sim, tol):
    simulate_and_check_mujoco_consistency(gs_sim, mj_sim, num_steps=200, tol=tol)


@pytest.mark.required("sparse")
@pytest.mark.parametrize("xml_path", ["xml/walker.xml"])
@pytest.mark.parametrize(
    "gs_solver",
    [
        gs.constraint_solver.CG,
        # gs.constraint_solver.Newton,  # FIXME: This test is not passing because collision detection is too sensitive
    ],
)
@pytest.mark.parametrize("gs_integrator", [gs.integrator.implicitfast, gs.integrator.Euler])
@pytest.mark.parametrize("gjk_collision", [True, False])
@pytest.mark.parametrize("backend", [gs.cpu])
def test_walker(gs_sim, mj_sim, gjk_collision, tol):
    # Force numpy seed because this test is very sensitive to the initial condition
    np.random.seed(0)
    (gs_robot,) = gs_sim.entities
    qpos = np.zeros((gs_robot.n_qs,))
    qpos[2] += 0.5
    qvel = np.random.rand(gs_robot.n_dofs) * 0.2

    # Make sure it is possible to set the configuration vector without failure
    qpos = gs_robot.get_dofs_position()
    gs_robot.set_dofs_position(qpos)
    assert_allclose(gs_robot.get_dofs_position(), qpos, tol=gs.EPS)
    qpos = torch.rand(gs_robot.n_dofs, dtype=gs.tc_float).clip(*gs_robot.get_dofs_limit())
    gs_robot.set_dofs_position(qpos)
    assert_allclose(gs_robot.get_dofs_position(), qpos, tol=gs.EPS)

    # Cannot simulate any longer because collision detection is very sensitive
    simulate_and_check_mujoco_consistency(gs_sim, mj_sim, qpos, qvel, num_steps=90, tol=tol)


@pytest.mark.required("sparse")
@pytest.mark.parametrize("model_name", ["xml/one_ball_joint.xml", "slide_and_ball_joints"])
@pytest.mark.parametrize("gs_solver", [gs.constraint_solver.Newton])
@pytest.mark.parametrize("gs_integrator", [gs.integrator.implicitfast, gs.integrator.Euler])
@pytest.mark.parametrize("backend", [gs.cpu])
def test_ball_joint(gs_sim, mj_sim, tol):
    # FIXME: Mujoco is detecting collision for some reason...
    mj_sim.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT

    # The positions of the dofs of a configuration write it back, each joint of a link from its own dofs
    (gs_robot,) = gs_sim.entities
    qpos = tensor_to_array(gs_robot.get_qpos()) + np.random.uniform(-0.5, 0.5, gs_robot.n_qs)
    for joint in gs_robot.joints:
        if joint.type in (gs.JOINT_TYPE.FREE, gs.JOINT_TYPE.SPHERICAL):
            qs_quat = slice(joint.q_end - 4 - gs_robot.q_start, joint.q_end - gs_robot.q_start)
            qpos[qs_quat] /= np.linalg.norm(qpos[qs_quat])
    gs_robot.set_qpos(qpos)
    gs_robot.set_dofs_position(gs_robot.get_dofs_position())
    assert_allclose(gs_robot.get_qpos(), qpos, tol=tol)

    # The energies are compared from their initial value, MuJoCo counting the weight of a body welded to the world.
    # Both describe the state preceding the last step, which the derived quantities of each engine hold.
    mj_sim.model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    init_paired_simulators(gs_sim, mj_sim, qpos)
    gs_energy_init, mj_energy_init = gs_robot.get_total_energy(), mj_sim.data.energy.sum()
    simulate_and_check_mujoco_consistency(gs_sim, mj_sim, qpos, num_steps=60, tol=tol)
    gs_energy_delta = gs_robot.get_total_energy() - gs_energy_init
    assert_allclose(gs_energy_delta, mj_sim.data.energy.sum() - mj_energy_init, tol=tol)

    # Under MuJoCo compatibility, a ball joint pulls each axis of the rotation vector of its orientation by the stiffness
    # of its own dof, whatever the stiffnesses, which is the spring of MuJoCo
    balls = [joint for joint in gs_robot.joints if joint.type == gs.JOINT_TYPE.SPHERICAL]
    for joint in balls:
        gs_robot.set_dofs_stiffness([0.5, 2.0, 5.0], dofs_idx_local=joint.dofs_idx_local)
    gs_robot.set_qpos(qpos)
    gs_sim.scene.step()
    torque = gs_robot.get_dofs_actuator_force()
    for joint in balls:
        rotvec = gu.quat_to_rotvec(qpos[joint.qs_idx_local])
        assert_allclose(torque[joint.dofs_idx_local], -np.array((0.5, 2.0, 5.0)) * rotvec, tol=tol)


@pytest.mark.required("sparse")
@pytest.mark.parametrize("xml_path", ["xml/rope_ball.xml", "xml/rope_hinge.xml"])
@pytest.mark.parametrize("gs_solver", [gs.constraint_solver.CG, gs.constraint_solver.Newton])
@pytest.mark.parametrize("gs_integrator", [gs.integrator.implicitfast, gs.integrator.Euler])
@pytest.mark.parametrize("gjk_collision", [True, False])
@pytest.mark.parametrize("backend", [gs.cpu])
def test_rope_ball(gs_sim, mj_sim, gs_solver, tol):
    # Make sure it is possible to set the configuration vector without failure
    (gs_robot,) = gs_sim.entities
    qpos = gs_robot.get_dofs_position()
    gs_robot.set_dofs_position(qpos)
    assert_allclose(gs_robot.get_dofs_position(), qpos, tol=gs.EPS)
    qpos = torch.rand(gs_robot.n_dofs, dtype=gs.tc_float).clip(*gs_robot.get_dofs_limit())
    gs_robot.set_dofs_position(qpos)
    assert_allclose(gs_robot.get_dofs_position(), qpos, tol=gs.EPS)

    check_mujoco_model_consistency(gs_sim, mj_sim, tol=tol)
    simulate_and_check_mujoco_consistency(gs_sim, mj_sim, num_steps=300, tol=5e-9)


@pytest.mark.parametrize("xml_path", ["urdf/linear_deformable.urdf"])
@pytest.mark.parametrize("gs_solver", [gs.constraint_solver.CG])
@pytest.mark.parametrize("gs_integrator", [gs.integrator.implicitfast])
@pytest.mark.parametrize("gjk_collision", [pytest.param(True, marks=pytest.mark.required), False])
@pytest.mark.parametrize("backend", [gs.cpu])
def test_urdf_rope(gs_sim, mj_sim, gs_solver, xml_path):
    # Must increase sol params to improve numerical stability
    sol_params = gu.default_solver_params()
    sol_params[0] = 0.02
    gs_sim.rigid_solver.set_global_sol_params(sol_params)
    mj_sim.model.jnt_solref[:, 0] = sol_params[0]
    mj_sim.model.geom_solref[:, 0] = sol_params[0]
    mj_sim.model.eq_solref[:, 0] = sol_params[0]

    # The smooth acceleration divides chain-accumulated rounding by link masses of a tenth of a gram, putting its
    # agreement floor four decades above the working precision.
    simulate_and_check_mujoco_consistency(gs_sim, mj_sim, num_steps=300, tol=6e-5)


@pytest.mark.required("sparse")
@pytest.mark.parametrize(
    "model_name, gjk_collision",
    [
        ("xml/tet_tet.xml", True),
        ("xml/tet_ball.xml", True),
        # Multi-vertex contact patches between discrete meshes, recovered by clipping the touching faces. The tet rows
        # settle on single-point vertex-face contacts. Both tet_meshball rows sit at even positions, so that the sparse
        # selection runs them with multi-contact enabled.
        ("tet_meshball", True),
        ("xml/tet_capsule.xml", True),
        # The tet_meshball patches through the MPR pipeline, whose manifold comes from exhaustive mesh supports and
        # perturbed re-detections.
        ("tet_meshball", False),
    ],
)
@pytest.mark.parametrize("gs_solver", [gs.constraint_solver.CG, gs.constraint_solver.Newton])
@pytest.mark.parametrize("gs_integrator", [gs.integrator.implicitfast, gs.integrator.Euler])
@pytest.mark.parametrize("multi_contact", [True, False])
@pytest.mark.parametrize("backend", [gs.cpu])
def test_tet_primitive_shapes(gs_sim, mj_sim, gs_integrator, gs_solver, multi_contact, tol):
    # Make sure it is possible to set the configuration vector without failure
    (gs_robot,) = gs_sim.entities
    gs_robot.set_dofs_position(gs_robot.get_dofs_position())

    check_mujoco_model_consistency(gs_sim, mj_sim, tol=tol)
    simulate_and_check_mujoco_consistency(gs_sim, mj_sim, num_steps=700, tol=5e-6)


@pytest.mark.required
@pytest.mark.parametrize("model_name", ["humanoid_ball_floor"])
@pytest.mark.parametrize("gs_solver", [gs.constraint_solver.Newton])
@pytest.mark.parametrize("gs_integrator", [gs.integrator.Euler])
@pytest.mark.parametrize("gjk_collision", [True])
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_stickman(gs_sim, mj_sim, tol):
    # Make sure that the simulation is deterministic
    (gs_robot,) = gs_sim.entities
    gs_sim.scene.reset()
    gs_sim.scene.step()
    dofs_vel = gs_robot.get_dofs_velocity()
    for _ in range(50):
        gs_sim.scene.reset()
        gs_sim.scene.step()
        assert_equal(gs_robot.get_dofs_velocity(), dofs_vel)

    simulate_and_check_mujoco_consistency(gs_sim, mj_sim, num_steps=500, tol=5e-9 if gs.np_float == np.float64 else tol)


@pytest.mark.required
@pytest.mark.enable_collision(False)
@pytest.mark.disable_constraint(True)
@pytest.mark.parametrize("model_name", ["general_actuator"])
@pytest.mark.parametrize("gs_solver", [gs.constraint_solver.CG])
@pytest.mark.parametrize("gs_integrator", [gs.integrator.Euler, gs.integrator.implicitfast])
@pytest.mark.parametrize("backend", [gs.cpu])
def test_general_actuator(gs_sim, mj_sim, tol):
    (entity,) = gs_sim.entities

    # The force range of a dof composes every bound the file states for it in the order MuJoCo clamps: for the motor
    # its control range through the gear, then its own force range, which lies past the joint-level 'actuatorfrcrange'
    # and so collapses the force onto that joint bound. The PD gains come from the actuator.
    lower, upper = entity.get_dofs_force_range()
    assert_allclose(lower, [-20.0, -3.0, 4.0], tol=tol)
    assert_allclose(upper, [20.0, 3.0, 4.0], tol=tol)
    assert_allclose(entity.get_dofs_kp(dofs_idx_local=[0]), 100.0, tol=tol)
    assert_allclose(entity.get_dofs_kv(dofs_idx_local=[0]), 2.0, tol=tol)

    # get_dofs_kp raises for all DOFs (joint 1 is non-PD-reducible from parser)
    with pytest.raises(gs.GenesisException):
        entity.get_dofs_kp()

    # but succeeds for the PD joint (joint 0)
    entity.get_dofs_kp(dofs_idx_local=[0])

    # Set different control modes per DOF via public API
    entity.control_dofs_force(0.0, dofs_idx_local=[0])
    entity.control_dofs_velocity(0.0, dofs_idx_local=[1])
    entity.control_dofs_position(0.0, dofs_idx_local=[2])
    ctrl_mode = gs_sim.rigid_solver.dyn_state.dofs.ctrl_mode.to_numpy()[:, 0]
    assert ctrl_mode[entity.dof_start + 0] == gs.CTRL_MODE.FORCE
    assert ctrl_mode[entity.dof_start + 1] == gs.CTRL_MODE.VELOCITY
    assert ctrl_mode[entity.dof_start + 2] == gs.CTRL_MODE.POSITION

    # control_dofs_position overrides all to POSITION
    entity.control_dofs_position([0.0, 0.0, 0.0])
    ctrl_mode = gs_sim.rigid_solver.dyn_state.dofs.ctrl_mode.to_numpy()[:, 0]
    assert (ctrl_mode[entity.dof_start : entity.dof_start + 3] == gs.CTRL_MODE.POSITION).all()

    # Disable constraints, keep actuation enabled
    mj_sim.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT

    # Compare all dynamic quantities against MuJoCo with both PD and general actuators active.
    check_mujoco_model_consistency(gs_sim, mj_sim, tol=tol)
    init_paired_simulators(gs_sim, mj_sim, qpos=[0.2, 0.1, 0.0], qvel=[0.1, -0.1, 0.0])

    # Every actuator saturates: the PD one (kp(100) * 0.3 rad = 30 N.m) at 20 N.m, the general one (6 N.m) at 3 N.m, and
    # the motor (ctrl(1) raised to its 6 N.m force floor, 30 N.m through gear(5)) past its 4 N.m joint bound.
    mj_sim.data.ctrl[:] = [0.5, 0.3, 1.0]
    entity.control_dofs_position([0.5, 0.3, 0.0])
    entity.control_dofs_force(5.0, dofs_idx_local=[2])

    # Pre-step so that Genesis computes qf_applied (needed for data consistency checks)
    mj_sim.data.qpos[:] = tensor_to_array(entity.get_qpos())
    mj_sim.data.qvel[:] = tensor_to_array(entity.get_dofs_velocity())
    mujoco.mj_step(mj_sim.model, mj_sim.data)
    gs_sim.scene.step()

    for _ in range(99):
        check_mujoco_data_consistency(gs_sim, mj_sim, tol=tol, ignore_constraints=True)

        mj_sim.data.qpos[:] = tensor_to_array(entity.get_qpos())
        mj_sim.data.qvel[:] = tensor_to_array(entity.get_dofs_velocity())
        mujoco.mj_step(mj_sim.model, mj_sim.data)
        gs_sim.scene.step()

    # Validate setter/getter round-trips for actuator parameters
    entity.set_dofs_act_gain([200.0], dofs_idx_local=[1])
    assert_allclose(entity.get_dofs_act_gain()[1], 200.0, tol=1e-6)
    entity.set_dofs_act_bias([0.5], [-100.0], [-5.0], dofs_idx_local=[1])
    b0, b1, b2 = entity.get_dofs_act_bias()
    assert_allclose(b0[1], 0.5, tol=1e-6)
    assert_allclose(b1[1], -100.0, tol=1e-6)
    assert_allclose(b2[1], -5.0, tol=1e-6)

    # set_dofs_kp restores PD on joint 1: act_gain=kp, act_bias[0]=0, act_bias[1]=-kp
    entity.set_dofs_kp([50.0], dofs_idx_local=[1])
    assert_allclose(entity.get_dofs_kp(dofs_idx_local=[0, 1]), [100.0, 50.0], tol=1e-6)
    b0, b1, _ = entity.get_dofs_act_bias()
    assert_allclose(b0[1], 0.0, tol=1e-6)
    assert_allclose(b1[1], -50.0, tol=1e-6)


@pytest.mark.required
@pytest.mark.enable_collision(False)
@pytest.mark.disable_constraint(True)
@pytest.mark.parametrize("model_name", ["geared_actuator"])
@pytest.mark.parametrize("gs_solver", [gs.constraint_solver.CG])
@pytest.mark.parametrize("gs_integrator", [gs.integrator.Euler])
def test_geared_actuator_force_range(gs_sim, mj_sim, tol):
    (entity,) = gs_sim.entities
    mj_sim.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT

    EXPECTED_LOWER = [
        -100.0,
        -100.0,
        -150.0,
        -40.0,
        -100.0,
        -50.0,
        -40.0,
        -30.0,
        -30.0,
        -50.0,
        -20.0,
        -15.0,
        -12.0,
        -15.0,
        -50.0,
        -40.0,
        -40.0,
        -6.0,
        -120.0,
        -np.inf,
    ]
    EXPECTED_UPPER = [
        100.0,
        150.0,
        100.0,
        20.0,
        200.0,
        100.0,
        80.0,
        40.0,
        -30.0,
        50.0,
        30.0,
        10.0,
        20.0,
        15.0,
        50.0,
        60.0,
        60.0,
        8.0,
        60.0,
        np.inf,
    ]
    DAMPER_IDX = 13
    BIASED_IDXS = [10, 11, 12]
    N_BOUNDED = 19
    UNBOUNDED_IDX = 19

    # Measure MuJoCo's saturated joint torques in both directions at rest (and unit velocity for the damper)
    mujoco.mj_resetData(mj_sim.model, mj_sim.data)
    mj_sim.data.ctrl[:] = 1e6
    mj_sim.data.qvel[DAMPER_IDX] = 1.0
    for i_a in range(mj_sim.model.nu):
        act_adr = mj_sim.model.actuator_actadr[i_a]
        if act_adr >= 0:
            mj_sim.data.act[act_adr] = (
                mj_sim.model.actuator_actrange[i_a, 1] if mj_sim.model.actuator_actlimited[i_a] else 1e6
            )
    mujoco.mj_forward(mj_sim.model, mj_sim.data)
    qfrc_a = mj_sim.data.qfrc_actuator.copy()

    mujoco.mj_resetData(mj_sim.model, mj_sim.data)
    mj_sim.data.ctrl[:] = -1e6
    mj_sim.data.ctrl[DAMPER_IDX] = 2.0
    mj_sim.data.qvel[DAMPER_IDX] = -1.0
    for i_a in range(mj_sim.model.nu):
        act_adr = mj_sim.model.actuator_actadr[i_a]
        if act_adr >= 0:
            mj_sim.data.act[act_adr] = (
                mj_sim.model.actuator_actrange[i_a, 0] if mj_sim.model.actuator_actlimited[i_a] else -1e6
            )
    mujoco.mj_forward(mj_sim.model, mj_sim.data)
    qfrc_b = mj_sim.data.qfrc_actuator.copy()

    mj_lower = np.minimum(qfrc_a, qfrc_b)
    mj_upper = np.maximum(qfrc_a, qfrc_b)
    assert_allclose(mj_lower[:N_BOUNDED], EXPECTED_LOWER[:N_BOUNDED], tol=tol)
    assert_allclose(mj_upper[:N_BOUNDED], EXPECTED_UPPER[:N_BOUNDED], tol=tol)

    lower, upper = entity.get_dofs_force_range()
    assert_allclose(lower[:N_BOUNDED], mj_lower[:N_BOUNDED], tol=tol)
    assert_allclose(upper[:N_BOUNDED], mj_upper[:N_BOUNDED], tol=tol)
    assert_equal(lower[UNBOUNDED_IDX], -np.inf)
    assert_equal(upper[UNBOUNDED_IDX], np.inf)

    # Saturate force control in both directions and verify applied joint torques match MuJoCo
    entity.control_dofs_force(-1e6)
    gs_sim.scene.step()
    ctrl_force_lo = entity.get_dofs_control_force()
    assert_allclose(ctrl_force_lo[:N_BOUNDED], mj_lower[:N_BOUNDED], tol=tol)
    assert_allclose(ctrl_force_lo[UNBOUNDED_IDX], -1e6, tol=tol)

    entity.control_dofs_force(1e6)
    gs_sim.scene.step()
    ctrl_force_hi = entity.get_dofs_control_force()
    assert_allclose(ctrl_force_hi[:N_BOUNDED], mj_upper[:N_BOUNDED], tol=tol)
    assert_allclose(ctrl_force_hi[UNBOUNDED_IDX], 1e6, tol=tol)

    # Verify biased actuators track linear targets below saturation and clamp at geared forcerange above saturation
    for pos_ctrl, vel_ctrl, affine_ctrl in ((0.01, 0.1, 0.2), (0.5, -0.5, -0.5), (-0.5, 0.5, 0.5)):
        gs_sim.scene.reset()
        entity.control_dofs_position(pos_ctrl, dofs_idx_local=[BIASED_IDXS[0]])
        entity.control_dofs_velocity(vel_ctrl, dofs_idx_local=[BIASED_IDXS[1]])
        entity.control_dofs_position(affine_ctrl, dofs_idx_local=[BIASED_IDXS[2]])
        gs_sim.scene.step()

        mujoco.mj_resetData(mj_sim.model, mj_sim.data)
        mj_sim.data.ctrl[BIASED_IDXS[0]] = pos_ctrl
        mj_sim.data.ctrl[BIASED_IDXS[1]] = vel_ctrl
        mj_sim.data.ctrl[BIASED_IDXS[2]] = affine_ctrl
        mujoco.mj_forward(mj_sim.model, mj_sim.data)
        assert_allclose(
            entity.get_dofs_control_force(dofs_idx_local=BIASED_IDXS),
            mj_sim.data.qfrc_actuator[BIASED_IDXS],
            tol=tol,
        )


@pytest.mark.required
@pytest.mark.enable_collision(False)
@pytest.mark.disable_constraint(True)
@pytest.mark.parametrize("xml_path", ["xml/franka_emika_panda/panda.xml"])
@pytest.mark.parametrize("gs_solver", [gs.constraint_solver.CG])
@pytest.mark.parametrize("gs_integrator", [gs.integrator.Euler])
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_robot_kinematics(gs_sim, mj_sim, tol):
    # Disable all constraints and actuation
    mj_sim.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    mj_sim.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    gs_sim.rigid_solver.dyn_state.dofs.ctrl_mode.fill(int(gs.CTRL_MODE.FORCE))

    check_mujoco_model_consistency(gs_sim, mj_sim, tol=tol)

    (gs_robot,) = gs_sim.entities
    dofs_lower, dofs_upper = (tensor_to_array(dofs_limit) for dofs_limit in gs_robot.get_dofs_limit())
    for _ in range(100):
        qpos = dofs_lower + (dofs_upper - dofs_lower) * np.random.rand(gs_robot.n_qs)
        init_paired_simulators(gs_sim, mj_sim, qpos)
        check_mujoco_data_consistency(gs_sim, mj_sim, tol=tol)


@pytest.mark.required
@pytest.mark.parametrize("xml_path", ["xml/rope_hinge.xml"])
@pytest.mark.parametrize("gs_solver", [gs.constraint_solver.CG])
@pytest.mark.parametrize("gs_integrator", [gs.integrator.Euler])
@pytest.mark.parametrize("backend", [gs.cpu])
def test_setters_getters(gs_sim, mj_sim, tol):
    solver = gs_sim.rigid_solver
    (gs_bodies_idx, _, gs_qs_idx, gs_dofs_idx, _, _), (mj_bodies_idx, _, mj_qs_idx, mj_dofs_idx, _, _) = (
        _get_model_mappings(gs_sim, mj_sim)
    )
    init_paired_simulators(gs_sim, mj_sim)
    gs_sim.scene.step()
    mujoco.mj_step(mj_sim.model, mj_sim.data)

    # The getters run forward kinematics on the state the setters wrote after a step, as 'mj_forward' does, then on the
    # state the next step reaches.
    qpos = tensor_to_array(solver.get_qpos()) + 0.1
    solver.set_qpos(qpos)
    solver.set_dofs_velocity(0.1)
    mj_sim.data.qpos[mj_qs_idx] = qpos[gs_qs_idx]
    mj_sim.data.qvel[mj_dofs_idx] = 0.1
    mujoco.mj_forward(mj_sim.model, mj_sim.data)
    for is_stepped in (False, True):
        if is_stepped:
            gs_sim.scene.step()
            mujoco.mj_step(mj_sim.model, mj_sim.data)
        assert_allclose(solver.get_qpos()[gs_qs_idx], mj_sim.data.qpos[mj_qs_idx], tol=tol)
        assert_allclose(solver.get_dofs_velocity()[gs_dofs_idx], mj_sim.data.qvel[mj_dofs_idx], tol=tol)
        assert_allclose(solver.get_links_pos()[gs_bodies_idx], mj_sim.data.xpos[mj_bodies_idx], tol=tol)
        assert_allclose(solver.get_links_quat()[gs_bodies_idx], mj_sim.data.xquat[mj_bodies_idx], tol=tol)


@pytest.mark.required
@pytest.mark.parametrize("model_name", ["compound_joint"])
@pytest.mark.parametrize("gs_solver", [gs.constraint_solver.CG])
@pytest.mark.parametrize("gs_integrator", [gs.integrator.Euler])
def test_jacobian_compound_joints(gs_sim, mj_sim, tol):
    (gs_robot,) = gs_sim.entities
    end_link = gs_robot.get_link("seg2")
    end_body_id = mujoco.mj_name2id(mj_sim.model, mujoco.mjtObj.mjOBJ_BODY, "seg2")
    jacp = np.empty((3, mj_sim.model.nv), dtype=np.float64)
    jacr = np.empty((3, mj_sim.model.nv), dtype=np.float64)

    for qpos in ((0.0, 0.0, 0.0), (0.3, -0.5, 0.7)):
        init_paired_simulators(gs_sim, mj_sim, qpos)
        mujoco.mj_jacBody(mj_sim.model, mj_sim.data, jacp, jacr, end_body_id)

        assert_allclose(gs_robot.get_jacobian(end_link), np.concatenate([jacp, jacr]), tol=tol)
