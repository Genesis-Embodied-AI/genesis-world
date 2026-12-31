import numpy as np
import pytest
import torch
import trimesh
from scipy.optimize import brentq

import genesis as gs
import genesis.utils.geom as gu
from genesis.utils.misc import tensor_to_array

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.required("sparse")
@pytest.mark.parametrize("model_name", ["hinge_slide"])
@pytest.mark.parametrize("gs_solver", [gs.constraint_solver.CG, gs.constraint_solver.Newton])
@pytest.mark.parametrize("gs_integrator", [gs.integrator.implicitfast, gs.integrator.Euler])
def test_set_dofs_frictionloss_physics(gs_sim, tol):
    (robot,) = gs_sim.entities

    initial_velocity = np.array([1.0, 0.0])
    robot.set_dofs_velocity(initial_velocity)

    robot.set_dofs_frictionloss(np.array([0.0, 0.0]))
    frictionloss = robot.get_dofs_frictionloss()
    assert_allclose(frictionloss, np.array([0.0, 0.0]), atol=tol)
    for _ in range(10):
        gs_sim.step()
    velocity_zero = tensor_to_array(robot.get_dofs_velocity())

    robot.set_dofs_velocity(initial_velocity)
    robot.set_dofs_frictionloss(np.array([1.0, 0.0]))
    frictionloss = robot.get_dofs_frictionloss()
    assert_allclose(frictionloss, np.array([1.0, 0.0]), atol=tol)
    for _ in range(10):
        gs_sim.step()
    velocity_high = tensor_to_array(robot.get_dofs_velocity())

    np.testing.assert_array_less(velocity_high[0], velocity_zero[0])
    np.testing.assert_array_less(velocity_high[1], velocity_zero[1])

    robot.set_dofs_velocity(initial_velocity)
    robot.set_dofs_frictionloss(np.array([0.5]), dofs_idx_local=[0])
    frictionloss = robot.get_dofs_frictionloss(dofs_idx_local=[0])
    assert_allclose(frictionloss, np.array([0.5]), atol=tol)
    for _ in range(10):
        gs_sim.step()
    velocity_medium = tensor_to_array(robot.get_dofs_velocity())

    np.testing.assert_array_less(velocity_high[0], velocity_medium[0])
    np.testing.assert_array_less(velocity_medium[0], velocity_zero[0])

    friction_effect = velocity_zero[0] - velocity_high[0]
    np.testing.assert_array_less(tol, friction_effect)

    slide_friction_effect = velocity_zero[1] - velocity_high[1]
    np.testing.assert_array_less(tol, slide_friction_effect)


@pytest.mark.required
def test_frictionloss_advanced(show_viewer, tol):
    scene = gs.Scene(
        # vis_options=gs.options.VisOptions(
        #     debug=True,
        # ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.4, 0.7, 1.4),
            camera_lookat=(0.6, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    scene.add_entity(gs.morphs.Plane())
    robot = scene.add_entity(
        gs.morphs.MJCF(
            file="urdf/SO101/so101_new_calib.xml",
            # The spot where the box lands depends on which of the equally accurate simplifications decimation picks
            decimate=False,
        ),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.025, 0.025, 0.025),
            pos=(0.1, 0.0, 0.62),
        ),
    )
    scene.build()

    scene.reset()
    for _ in range(230):
        scene.step()

    assert_allclose(robot.get_contacts()["position"][:, 2].min(), 0.0, tol=1e-4)
    assert_allclose(robot.get_AABB()[0, 2], 0.0, tol=2e-4)
    box_pos = box.get_pos()
    assert box_pos[0] > 0.4

    # This is to check collision detection is working correctly on Apple Metal.
    # The box should collide with the robot and roll on the ground within a reasonable range without not blow up.
    assert_allclose(box_pos[1:], 0.0, tol=0.05)
    assert_allclose(box.get_dofs_velocity(), 0.0, tol=50 * tol)


@pytest.mark.debug(False)  # Disable debug for speedup
@pytest.mark.parametrize(
    "backend, mode, friction, n_boxes, solver, scale, mesh_boxes",
    [
        # Two floating boxes (the original noslip scenario): a balanced half fraction of the backend x friction x scale
        # x geometry matrix, in which every axis value appears four times and every pair of values twice.
        pytest.param(gs.cpu, "noslip", 0.5, 2, gs.constraint_solver.Newton, 0.04, False, marks=pytest.mark.required),
        (gs.cpu, "noslip", 0.5, 2, gs.constraint_solver.Newton, 1.0, True),
        (gs.cpu, "noslip", 2.0, 2, gs.constraint_solver.Newton, 0.04, True),
        (gs.cpu, "noslip", 2.0, 2, gs.constraint_solver.Newton, 1.0, False),
        (gs.gpu, "noslip", 0.5, 2, gs.constraint_solver.Newton, 0.04, True),
        (gs.gpu, "noslip", 0.5, 2, gs.constraint_solver.Newton, 1.0, False),
        (gs.gpu, "noslip", 2.0, 2, gs.constraint_solver.Newton, 0.04, False),
        pytest.param(gs.gpu, "noslip", 2.0, 2, gs.constraint_solver.Newton, 1.0, True, marks=pytest.mark.required),
        # Constraint solver coverage: the CG configurations document the baseline users can expect from CG. It holds the
        # chain of two boxes; the chain of three at the same pushes is beyond its convergence and stays on Newton.
        (gs.gpu, "elliptic", 2.0, 2, gs.constraint_solver.CG, 1.0, False),
        # At this low friction the push is so strong that every interface satisfies the balance criterion of the test
        # body, and the full contact manifold holds with no orientation control at all.
        (gs.cpu, "elliptic", 0.25, 2, gs.constraint_solver.Newton, 1.0, False),
        pytest.param(gs.cpu, "elliptic", 0.25, 3, gs.constraint_solver.CG, 1.0, False, marks=pytest.mark.required),
        # Three floating boxes: the longer friction chain that both mechanisms must hold. At 18 DOF the chain turns
        # contact islands on; the elliptic configurations without islands are covered by
        # test_elliptic_cone_coulomb_isotropy. CG takes the lightly loaded configurations, and the mesh configurations
        # at small scale cover scale and mesh contacts.
        pytest.param(gs.cpu, "elliptic", 2.0, 3, gs.constraint_solver.Newton, 1.0, False, marks=pytest.mark.required),
        (gs.cpu, "elliptic", 0.5, 3, gs.constraint_solver.Newton, 0.04, True),
        (gs.gpu, "elliptic", 2.0, 3, gs.constraint_solver.Newton, 1.0, False),
        (gs.gpu, "elliptic", 0.5, 3, gs.constraint_solver.Newton, 0.04, True),
        pytest.param(gs.cpu, "noslip", 2.0, 3, gs.constraint_solver.Newton, 0.04, True, marks=pytest.mark.required),
        (gs.cpu, "noslip", 0.5, 3, gs.constraint_solver.CG, 1.0, False),
        pytest.param(gs.gpu, "noslip", 2.0, 3, gs.constraint_solver.Newton, 1.0, False, marks=pytest.mark.required),
    ],
)
def test_static_friction(mode, friction, n_boxes, solver, scale, mesh_boxes, show_viewer):
    # A stack of n_boxes floating boxes is pressed sideways against a fixed wall and must stay static. Both mechanisms
    # that suppress friction creep are exercised: noslip (pyramidal cone with noslip post-iterations) and the elliptic
    # cone (high tangential impedance). Regularized friction alone lets the stack slide slowly under a sustained push.
    GRAVITY = -9.81
    # SAFETY_FACTOR scales the applied push above the theoretical minimum (weight / mu) that keeps the stack from
    # sliding. The pyramidal cone inscribes the true cone and its regularized friction creeps, so noslip needs about 2.5
    # times the minimum. The elliptic cone enforces the exact Coulomb limit and holds down to about 1.08, below which
    # the friction chain no longer transmits the push to the fixed wall. Residual creep shrinks monotonically with
    # impratio and the default value holds with margin.
    SAFETY_FACTOR = 1.1 if mode == "elliptic" else 2.5
    # The noslip pass count is the one where the creep converges on every backend and chain length, rather than the
    # fewest that happens to hold the bound, because anyone reading this test will take the value as a recommendation.
    # Below that count the residual creep varies with the number of passes without shrinking.
    NOSLIP_ITERATIONS = 20
    CG_ITERATIONS = 100
    # Cross-section growth per box toward the wall, so that every interface has its own face height and its own balance
    # criterion (see the tilt analysis below).
    TAPER = 0.3

    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            constraint_solver=solver,
            iterations=CG_ITERATIONS if mode == "elliptic" and solver == gs.constraint_solver.CG else 50,
            noslip_iterations=NOSLIP_ITERATIONS if mode == "noslip" else 0,
            friction_cone=gs.friction_cone.elliptic if mode == "elliptic" else gs.friction_cone.pyramidal,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=((0.5 * n_boxes + 4) * scale, (n_boxes + 1.5) * scale, 3 * scale),
            camera_lookat=(0.5 * n_boxes * scale, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )

    for i in range(n_boxes + 1):
        box_size = (scale, scale * (1 + TAPER * (2 - i)), scale * (1 + TAPER * (2 - i)))
        if mesh_boxes:
            mesh = trimesh.creation.box(extents=box_size)
            morph = gs.morphs.MeshSet(
                files=(mesh,),
                fixed=(i == 0),
            )
            kinematic_morph = gs.morphs.MeshSet(
                files=(mesh,),
                pos=(i * scale, 0, 0),
            )
        else:
            morph = gs.morphs.Box(
                size=box_size,
                fixed=(i == 0),
            )
            kinematic_morph = gs.morphs.Box(
                size=box_size,
                pos=(i * scale, 0, 0),
            )
        scene.add_entity(
            morph,
            material=gs.materials.Rigid(
                rho=200.0,
                friction=friction,
            ),
            visualize_contact=True,
        )
        scene.add_entity(
            kinematic_morph,
            material=gs.materials.Kinematic(),
        )

    boxes = scene.rigid_solver.entities
    floating_boxes = boxes[1:]
    contacts_link_a = torch.arange(n_boxes, device=gs.device).repeat_interleave(4)
    scene.build()

    # On GPU the cooperative decomposed arm engages from two boxes on, as long as the envs do not saturate the GPU.
    # prefer_decomposed_solver is pinned by the test infra (1 on GPU, 0 on CPU).
    rigid_solver = scene.rigid_solver
    if gs.backend != gs.cpu:
        assert rigid_solver.rigid_config.enable_cooperative_constraint_kernels
        assert rigid_solver.rigid_config.prefer_decomposed_solver == 1

    # Force needed to hold the floating boxes static without slipping
    # Native floats: the equilibrium below solves for the rest penetrations with scipy, which needs its residual to
    # come back as a float, and every mass reaches it through the inverse masses and the force targets.
    masses = [float(box.get_mass()) for box in floating_boxes]
    total_mass = sum(masses)
    force_x = (total_mass * GRAVITY) / friction

    # The weights hanging outward of interface i apply a torque 0.5 * scale * (V_i + V_{i+1}) that tilts box i forward.
    # The contact can balance that torque as long as the offset of its pressure resultant, which is the torque divided
    # by the normal force, stays within a quarter of the face height. Beyond that the face starts to open at the top.
    # The stack therefore stands on its own only when every interface satisfies this criterion. Otherwise the torque is
    # cancelled externally: a constant compensating torque suffices when the contact damps the tilt oscillation, and an
    # orientation controller whose pitch target is offset by moment / kp takes over when it does not.
    is_tilt_balanced = all(
        2.0 * (sum(masses[i:]) + sum(masses[i + 1 :])) * friction / (SAFETY_FACTOR * total_mass) <= 1 - TAPER * i
        for i in range(n_boxes)
    )
    # An elliptic stack that satisfies the criterion everywhere stands with no assistance on either solver. When the
    # criterion is violated the elliptic contact still damps the tilt oscillation, so a constant torque is enough.
    is_tilt_damped = mode == "elliptic"
    is_unassisted = is_tilt_balanced and mode == "elliptic"

    # Start every box at its static equilibrium instead of dropping it onto the stack, since the landing transient
    # proves nothing that the holding phase does not. The rest force of a contact is f(d) = k * imp(d)^2 * d / ((1 -
    # imp(d)) * inv_w) with the translation-only inverse weight, and friction still bootstraps at the first step.
    timeconst, dampratio, dmin, dmax, width, mid, power = tensor_to_array(floating_boxes[0].geoms[0].get_sol_params())
    k_stiff = 1.0 / (dmax**2 * timeconst**2 * dampratio**2)
    push = -SAFETY_FACTOR * force_x
    inv_mass = [1.0 / masses[k] + (1.0 / masses[k - 1] if k > 0 else 0.0) for k in range(n_boxes)]
    corner_z = [0.5 * scale * (1 + TAPER * (1 - j)) for j in range(n_boxes)]
    tilt_torques = [
        0.5 * scale * (sum(masses[i:]) + sum(masses[i + 1 :])) * -GRAVITY if is_unassisted else 0.0
        for i in range(n_boxes)
    ]

    # Every interface transmits the whole push. Walking from the outer end, the tilt torques determine how the two
    # contact corners of each interface share it, and inverting the monotone rest force at each corner turns that share
    # into a penetration.
    corner_diff = np.zeros(n_boxes)
    for j in range(n_boxes - 1, -1, -1):
        m_out = corner_z[j + 1] * corner_diff[j + 1] if j < n_boxes - 1 else 0.0
        corner_diff[j] = (m_out - tilt_torques[j]) / corner_z[j]

    def rest_force_error(d, inv_w, target):
        x = min(d / width, 1.0)
        y = x**power / mid ** (power - 1) if x < mid else 1.0 - (1.0 - x) ** power / (1.0 - mid) ** (power - 1)
        imp = dmin + y * (dmax - dmin)
        return 2.0 * k_stiff * imp**2 * d / ((1.0 - imp) * inv_w) - target

    x_off, theta = [0.0], [0.0]
    for j in range(n_boxes):
        hi = width + 0.5 * push * (1.0 - dmax) * inv_mass[j] / (k_stiff * dmax**2)
        pens = [
            brentq(rest_force_error, 0.0, hi, args=(inv_mass[j], target))
            for target in (0.5 * (push - corner_diff[j]), 0.5 * (push + corner_diff[j]))
        ]
        x_off.append(x_off[-1] - 0.5 * (pens[0] + pens[1]))
        theta.append(theta[-1] - 0.5 * (pens[1] - pens[0]) / corner_z[j])
    q_eq = np.zeros(2 * n_boxes)
    q_eq[0::2] = x_off[1:]
    q_eq[1::2] = theta[1:]
    boxes_pos_init = [(0.0, 0.0, 0.0)]
    for k, box in enumerate(floating_boxes, start=1):
        x_eq = k * scale + q_eq[2 * (k - 1)]
        box.set_pos([x_eq, 0.0, 0.0])
        box.set_quat(gu.xyz_to_quat(np.array([0.0, q_eq[2 * k - 1], 0.0]), rpy=True))
        boxes_pos_init.append((x_eq, 0.0, 0.0))

    # Push the furthest floating box toward the fixed wall
    floating_boxes[-1].control_dofs_force(SAFETY_FACTOR * force_x, dofs_idx_local=0)

    if not is_unassisted:
        kp = 1000.0 * total_mass
        for i, box in enumerate(floating_boxes):
            tau_pitch = 0.5 * scale * (sum(masses[i:]) + sum(masses[i + 1 :])) * GRAVITY
            if is_tilt_damped:
                box.control_dofs_force(tau_pitch, dofs_idx_local=4)
            else:
                box.set_dofs_kp(kp, dofs_idx_local=slice(3, 6))
                box.set_dofs_kv(100.0 * total_mass, dofs_idx_local=slice(3, 6))
                box.control_dofs_position([0.0, tau_pitch / kp, 0.0], dofs_idx_local=slice(3, 6))

    # Hold under the sustained push for 20 seconds
    for _ in range(2000):
        scene.step()
        assert_equal(rigid_solver.collider.get_contacts()["link_a"], contacts_link_a)

    # The floating boxes stay where the equilibrium put them. Drift is measured per contact, comparing each box against
    # the one supporting it and the first against the fixed wall, so that a slip is attributed to the contact where it
    # happens instead of accumulating down the chain.
    boxes_pos_ref = torch.as_tensor(boxes_pos_init, dtype=gs.tc_float, device=gs.device)
    drift = torch.stack([box.get_pos() for box in boxes]) - boxes_pos_ref
    drift = torch.diff(drift, dim=0)
    if mode == "noslip":
        atol_x = 1e-2 if solver == gs.constraint_solver.Newton else 5e-3
        atol_y = (5e-4 if solver == gs.constraint_solver.Newton else 5e-5) * scale + 2e-5
        atol_z = 2e-3 if solver == gs.constraint_solver.Newton else 2e-4
    else:
        atol_x = (2e-5 if solver == gs.constraint_solver.Newton else 5e-6) * scale
        atol_y = 5e-5 * scale + 2e-7
        atol_z = 2e-3
    assert_allclose(drift[..., 0], 0.0, atol=atol_x)
    assert_allclose(drift[..., 1], 0.0, atol=atol_y)
    assert_allclose(drift[..., 2], 0.0, atol=atol_z)

    # Drop the force below the theoretical threshold; the stack loses its brace and falls
    floating_boxes[-1].control_dofs_force(0.95 * force_x, dofs_idx_local=0)
    for _ in range(300):
        scene.step()
    for box in floating_boxes:
        _, _, box_z = box.get_pos()
        assert box_z < -scale


@pytest.mark.required
def test_static_hold_vs_remote_load_isolation(show_viewer):
    # The convergence thresholds must stay independent of the forces applied elsewhere in the environment, so a box
    # held against a wall by friction keeps its hold whether or not a body half a metre away is pressed.
    GRAVITY = -9.81
    BOX = 0.06
    WALL = (0.02, 0.4, 0.5)
    FRICTION = 0.25
    SAFETY = 1.25  # push over the Coulomb minimum; tilt-balanced while SAFETY >= 2 * FRICTION
    NOSLIP_ITERATIONS = 20  # leaves the hold resting on a converged solve rather than on regularized creep
    PRESS_SIZE = 0.3
    PRESS_KP = 1.0e5
    PRESS_DEPTH = 0.25  # commanded below the floor, so the press reaches thousands of times the presser's own weight
    N_SETTLE = 30
    N_PRESS = 40

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            noslip_iterations=NOSLIP_ITERATIONS,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.3, -1.4, 0.6),
            camera_lookat=(0.3, 0.0, 0.25),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
        material=gs.materials.Rigid(
            friction=FRICTION,
        ),
    )
    scene.add_entity(
        gs.morphs.Box(
            size=WALL,
            pos=(0.0, 0.0, 0.5 * WALL[2]),
            fixed=True,
        ),
        material=gs.materials.Rigid(
            friction=FRICTION,
        ),
    )
    held_box = scene.add_entity(
        gs.morphs.Box(
            size=(BOX, BOX, BOX),
            pos=(0.5 * (WALL[0] + BOX), 0.0, 0.75 * WALL[2]),
        ),
        material=gs.materials.Rigid(
            friction=FRICTION,
        ),
    )
    presser = scene.add_entity(
        gs.morphs.Box(
            size=(PRESS_SIZE, PRESS_SIZE, PRESS_SIZE),
            pos=(0.5, 0.0, 0.5 * PRESS_SIZE),
        ),
        material=gs.materials.Rigid(
            friction=FRICTION,
        ),
    )
    scene.build(n_envs=2)

    held_box.control_dofs_force(-SAFETY * held_box.get_mass() * -GRAVITY / FRICTION, dofs_idx_local=0)
    for _ in range(N_SETTLE):
        scene.step()
    hold_z = held_box.get_pos()[..., 2]

    press_mass = presser.get_mass()
    presser.set_dofs_kp(PRESS_KP * press_mass, dofs_idx_local=[2])
    presser.set_dofs_kv(0.1 * PRESS_KP * press_mass, dofs_idx_local=[2])
    presser.control_dofs_position([[0.5 * PRESS_SIZE], [0.5 * PRESS_SIZE - PRESS_DEPTH]], dofs_idx_local=[2])
    for _ in range(N_PRESS):
        scene.step()

    # The contact carries the press instead of letting the presser through the floor.
    assert_allclose(presser.get_pos()[..., 2], 0.5 * PRESS_SIZE, atol=0.02 * PRESS_SIZE)
    # A friction solve truncated on the press loses the hold, and the box slides down the wall to the floor.
    slip = held_box.get_pos()[..., 2] - hold_z
    assert_allclose(slip, 0.0, atol=0.05 * BOX)
    assert_allclose(slip[1], slip[0], atol=1e-5)

    # A geom asked for its friction reports what the solver rubs it with, while the property reports what it was built
    # with, which is the value a scene rebuilt from the same material would hold again.
    geom = presser.geoms[0]
    geom.set_friction(0.37)
    geom.set_friction_rolling(0.02)
    assert_allclose(geom.get_friction(), scene.rigid_solver.get_geoms_friction(geom.idx), tol=gs.EPS)
    assert_allclose(geom.get_friction(), 0.37, tol=gs.EPS)
    assert_allclose(geom.get_friction_rolling(), 0.02, tol=gs.EPS)
    assert_allclose(geom.desc.friction, FRICTION, tol=gs.EPS)
    assert_allclose(geom.get_sol_params(), scene.rigid_solver.get_sol_params(geoms_idx=geom.idx)[0], tol=gs.EPS)


@pytest.mark.required
@pytest.mark.parametrize(
    "sparse_solve",
    [
        # Beyond the default arms, the explicit-sparse config pins the elliptic per-island skyline factor on CPU (a lone
        # box is a single island) and the GPU sparse build, which rebuilds with the cone baked in each iteration since
        # the CPU-only incremental cone update is compiled out.
        None,
        True,
    ],
)
def test_elliptic_cone_coulomb_isotropy(sparse_solve, show_viewer):
    # With the box yaw and the tangential center-of-mass force in independent random directions across parallel envs, a
    # box on a plane must slide above the Coulomb threshold |F_t| = mu*N and hold static below it, identically per env.
    GRAVITY = -9.81
    MU = 1.0
    DT = 0.005
    N_ENVS = 16

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            friction_cone=gs.friction_cone.elliptic,
            sparse_solve=sparse_solve,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, 1.0, 0.7),
            camera_lookat=(0.0, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
        material=gs.materials.Rigid(
            friction=MU,
        ),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, 0.0, 0.1),
        ),
        material=gs.materials.Rigid(
            friction=MU,
        ),
    )
    scene.build(n_envs=N_ENVS)
    mass = box.get_mass()
    normal_force = MU * mass * (-GRAVITY)

    yaw = 2.0 * torch.pi * torch.rand(N_ENVS, device=gs.device)
    direction = 2.0 * torch.pi * torch.rand(N_ENVS, device=gs.device)
    zeros = torch.zeros(N_ENVS, device=gs.device)
    quat = torch.stack((torch.cos(0.5 * yaw), zeros, zeros, torch.sin(0.5 * yaw)), dim=1)
    force_dir = torch.stack((torch.cos(direction), torch.sin(direction)), dim=1)

    def settle():
        box.control_dofs_force(0.0, dofs_idx_local=[0, 1])
        box.set_pos((0.0, 0.0, 0.1))
        box.set_quat(quat)
        box.set_dofs_velocity(
            torch.cat(
                (0.02 * torch.randn(N_ENVS, 2, device=gs.device), torch.zeros(N_ENVS, 4, device=gs.device)), dim=1
            )
        )
        # Hold each orientation so the CoM force slides the box instead of tipping it about the contact.
        box.set_dofs_kp(1.0e3 * mass, dofs_idx_local=slice(3, 6))
        box.set_dofs_kv(1.0e2 * mass, dofs_idx_local=slice(3, 6))
        box.control_dofs_position(box.get_dofs_position(dofs_idx_local=slice(3, 6)), dofs_idx_local=slice(3, 6))
        for _ in range(25):
            scene.step()

    # Above the Coulomb threshold: the box slides, and the elliptic cone makes the sliding acceleration identical in
    # every direction. Skip the initial transient, then measure the acceleration over a fixed window.
    settle()
    box.control_dofs_force(1.5 * normal_force * force_dir, dofs_idx_local=[0, 1])
    for _ in range(10):
        scene.step()
    vel_0 = box.get_dofs_velocity(dofs_idx_local=[0, 1])
    for _ in range(20):
        scene.step()
    vel_1 = box.get_dofs_velocity(dofs_idx_local=[0, 1])
    accel = torch.linalg.norm(vel_1 - vel_0, dim=1) / (20 * DT)
    # Coulomb caps the friction opposing the 1.5x push at mu * N, leaving exactly half the weight to accelerate the
    # box. A contact whose normal force answers the tangential demand instead brakes harder than that and lands
    # short, which the spread below cannot see since it scales with its own mean.
    assert_allclose(accel, 0.5 * MU * (-GRAVITY), rtol=0.01)
    # The elliptic spread measures ~1e-5 relative; the pyramidal cone's anisotropy spreads it to ~0.5.
    assert accel.std() < 5e-5 * accel.mean()

    # Below the Coulomb threshold: friction holds the box static in every direction, with no slow tangential creep.
    # The elliptic residual measures ~1e-5; the pyramidal cone's regularized friction creeps at ~1e-3.
    settle()
    box.control_dofs_force(0.4 * normal_force * force_dir, dofs_idx_local=[0, 1])
    for _ in range(40):
        scene.step()
    assert (torch.linalg.norm(box.get_dofs_velocity(dofs_idx_local=[0, 1]), dim=1) < 5e-5).all()


@pytest.mark.required("sparse")
@pytest.mark.parametrize("friction_cone", [gs.friction_cone.pyramidal, gs.friction_cone.elliptic])
@pytest.mark.parametrize("n_envs", [0, 2])
def test_torsional_friction_spin_down_rate(friction_cone, n_envs, show_viewer):
    # I * dw/dt = -friction_torsional * m * g with I = 2/5 m r^2: the saturated spin-down rate is
    # friction_torsional * g / (0.4 r^2), mass-independent. The elliptic cone tracks this exact Coulomb bound once
    # fully slipping; the pyramidal cone's regularized friction decays below it, so only the rate ordering is
    # asserted. The plane's zero coefficient is inert under the pair-by-maximum rule, and a zero-coefficient sphere
    # keeps the weight-only contact force of a torsional-free scene.
    GRAVITY = 9.81
    DT = 0.01
    RADIUS = 0.1
    W0 = 3.0

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            friction_cone=friction_cone,
            enable_torsional_friction=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.75, -1.8, 0.8),
            camera_lookat=(0.75, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
        material=gs.materials.Rigid(
            friction_torsional=0.0,
        ),
    )
    spheres_friction_torsional = (0.0, 0.0001, 0.002, 0.005)
    spheres = []
    for i_s, friction_torsional in enumerate(spheres_friction_torsional):
        spheres.append(
            scene.add_entity(
                gs.morphs.Sphere(
                    radius=RADIUS,
                    pos=(0.5 * i_s, 0.0, RADIUS),
                ),
                material=gs.materials.Rigid(
                    friction_torsional=friction_torsional,
                ),
            )
        )
    scene.build(n_envs=n_envs)

    for _ in range(10):
        scene.step()
    for sphere in spheres:
        sphere.set_dofs_velocity([0.0, 0.0, 0.0, 0.0, 0.0, W0])
    # Let the contact reference dynamics settle into the fully slipping regime before measuring the rate.
    for _ in range(5):
        scene.step()
    w_start = [sphere.get_dofs_velocity()[..., 5] for sphere in spheres]
    for _ in range(10):
        scene.step()
    spin_downs = []
    for sphere, friction_torsional, w_0 in zip(spheres, spheres_friction_torsional, w_start):
        spin_down = w_0 - sphere.get_dofs_velocity()[..., 5]
        spin_downs.append(spin_down)
        if friction_cone == gs.friction_cone.elliptic or friction_torsional == 0.0:
            spin_down_rate = friction_torsional * GRAVITY / (0.4 * RADIUS**2)
            assert_allclose(spin_down, spin_down_rate * 10 * DT, rtol=0.05, atol=1e-3)
        contacts = sphere.get_contacts()
        if n_envs > 0:
            valid = contacts["valid_mask"]
            assert valid.any(dim=1).all()
        else:
            valid = slice(None)
            assert len(contacts["torque_a"]) > 0
        torque_a, torque_b = contacts["torque_a"][valid], contacts["torque_b"][valid]
        assert_equal(torque_a, -torque_b)
        torque_sphere = torch.where((contacts["geom_a"][valid] == sphere.geom_start)[..., None], torque_a, torque_b)
        if friction_torsional == 0.0:
            assert_equal(torque_sphere, 0.0)
        elif friction_cone == gs.friction_cone.elliptic:
            assert_allclose(torque_sphere[..., :2], 0.0, atol=1e-4)
            assert_allclose(torque_sphere[..., 2], -friction_torsional * sphere.get_mass() * GRAVITY, rtol=0.05)
        else:
            assert (torque_sphere[..., 2] < 0.0).all()
    for spin_down_slow, spin_down_fast in zip(spin_downs[1:], spin_downs[2:]):
        assert (spin_down_slow < spin_down_fast).all()
    assert_allclose(
        torch.linalg.norm(spheres[0].get_links_net_contact_force(), dim=-1).sum(dim=-1),
        spheres[0].get_mass() * GRAVITY,
        rtol=0.01,
    )

    # A runtime coefficient update takes effect immediately: the zero-coefficient sphere, still spinning at W0, now
    # decays exactly like the sphere that carried the same coefficient from the start.
    spheres[0].set_friction_torsional(spheres_friction_torsional[-1])
    for _ in range(5):
        scene.step()
    w_runtime_start = spheres[0].get_dofs_velocity()[..., 5]
    for _ in range(10):
        scene.step()
    assert_allclose(w_runtime_start - spheres[0].get_dofs_velocity()[..., 5], spin_downs[-1], rtol=0.05, atol=1e-3)


@pytest.mark.parametrize(
    "n_envs, friction_cone",
    [
        (0, gs.friction_cone.pyramidal),
        (0, gs.friction_cone.elliptic),
        (2, gs.friction_cone.pyramidal),
        pytest.param(2, gs.friction_cone.elliptic, marks=pytest.mark.required),
    ],
)
def test_rolling_friction_deceleration_rate(friction_cone, n_envs, show_viewer, tol):
    # A sphere rolling without slipping decelerates only through the rolling resistance torque friction_rolling *
    # m * g: with the rolling constraint v = w * r and I = 2/5 m r^2, dv/dt = -(5/7) * friction_rolling * g / r,
    # mass-independent. The elliptic cone tracks this exact Coulomb bound; the pyramidal cone decays below it, so
    # only the rate ordering is asserted. The plane's zero coefficient is inert under the pair-by-maximum rule, and
    # a zero-coefficient sphere keeps rolling freely with the weight-only contact force of a rolling-free scene.
    GRAVITY = 9.81
    DT = 0.01
    RADIUS = 0.1
    V0 = 0.5

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            friction_cone=friction_cone,
            enable_torsional_friction=True,
            enable_rolling_friction=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.75, -1.8, 0.8),
            camera_lookat=(0.75, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
        material=gs.materials.Rigid(
            friction_torsional=0.0,
            friction_rolling=0.0,
        ),
    )
    spheres_friction_rolling = (0.0, 0.001, 0.004)
    spheres = []
    for i_s, friction_rolling in enumerate(spheres_friction_rolling):
        spheres.append(
            scene.add_entity(
                gs.morphs.Sphere(
                    radius=RADIUS,
                    pos=(0.5 * i_s, 0.0, RADIUS),
                ),
                material=gs.materials.Rigid(
                    friction_rolling=friction_rolling,
                ),
            )
        )
    scene.build(n_envs=n_envs)

    for _ in range(10):
        scene.step()
    for sphere in spheres:
        sphere.set_dofs_velocity([V0, 0.0, 0.0, 0.0, V0 / RADIUS, 0.0])
    # Let the contact settle into steady rolling before measuring the deceleration.
    for _ in range(5):
        scene.step()
    v_start = [sphere.get_dofs_velocity()[..., 0] for sphere in spheres]
    for _ in range(10):
        scene.step()
    slow_downs = []
    for sphere, friction_rolling, v_0 in zip(spheres, spheres_friction_rolling, v_start):
        slow_down = v_0 - sphere.get_dofs_velocity()[..., 0]
        slow_downs.append(slow_down)
        if friction_cone == gs.friction_cone.elliptic or friction_rolling == 0.0:
            deceleration = (5.0 / 7.0) * friction_rolling * GRAVITY / RADIUS
            assert_allclose(slow_down, deceleration * 10 * DT, rtol=0.05, atol=1e-3)
        contacts = sphere.get_contacts()
        if n_envs > 0:
            valid = contacts["valid_mask"]
            assert valid.any(dim=1).all()
        else:
            valid = slice(None)
            assert len(contacts["torque_a"]) > 0
        torque_a, torque_b = contacts["torque_a"][valid], contacts["torque_b"][valid]
        assert_equal(torque_a, -torque_b)
        torque_sphere = torch.where((contacts["geom_a"][valid] == sphere.geom_start)[..., None], torque_a, torque_b)
        if friction_rolling == 0.0:
            assert_allclose(torque_sphere, 0.0, tol=tol)
        elif friction_cone == gs.friction_cone.elliptic:
            assert_allclose(torque_sphere[..., 1], -friction_rolling * sphere.get_mass() * GRAVITY, rtol=0.05)
        else:
            assert (torque_sphere[..., 1] < 0.0).all()
    for slow_down_slow, slow_down_fast in zip(slow_downs[:-1], slow_downs[1:]):
        assert (slow_down_slow < slow_down_fast).all()
    assert_allclose(
        torch.linalg.norm(spheres[0].get_links_net_contact_force(), dim=-1).sum(dim=-1),
        spheres[0].get_mass() * GRAVITY,
        rtol=0.01,
    )


# The mesh box at the larger scale is the demanding case, so it is the required one: it reaches a face normal's support
# through the support table rather than analytically, and its measured spreads sit closest to their bounds. The two ends
# of the sweep are four orders of magnitude apart, which is what forces every tolerance the step goes through to be
# relative to the quantity it bounds.
@pytest.mark.parametrize(
    "is_box_mesh, scale",
    [
        (False, 1.0),
        (True, 0.01),
        (True, 0.02),
        (True, 0.05),
        (True, 0.1),
        (True, 1.0),
        pytest.param(True, 100.0, marks=pytest.mark.required),
    ],
)
def test_elliptic_cone_push_isotropy(is_box_mesh, scale, precision, show_viewer, tol):
    N_ENVS = 8
    FRICTION = 0.5
    is_fp64 = precision == "64"
    # Every length below is quoted at unit scale and multiplied by it, and gravity with it, leaving the motion
    # geometrically similar at any scale so one scene serves the whole sweep and each bound takes the power of the scale
    # its own quantity carries. What the sweep holds is that the tolerances contact detection compares against are
    # relative to the pair of geoms it is given, over two orders of magnitude of geometry and eight of force.
    GRAVITY = 9.81 * scale
    # Every body starts a ten-thousandth of its height into the ground, so contact 0 carries real depth from the first
    # step instead of grazing at the acceptance boundary, where rounding decides which copy detects it.
    BOX_POS = (0.0, 0.0, (1 - 1e-4) * 0.02 * scale)
    BOX_SIZE = (0.1 * scale, 0.2 * scale, 0.04 * scale)
    # The pillar pushes the box below its centre of mass so the box slides rather than tipping: level with it, the box
    # verges on lifting a leading corner and each env's own rounding decides where it settles.
    PILLAR_HEIGHT = 0.04 * scale
    PILLAR_RADIUS = 0.0316 * scale
    # Pusher path in the box's local frame; the shared +y offset gives the push a lever arm that spins the box, and the
    # height places the pillar rather than driving it: its plane contact carrying its weight holds it there.
    PUSH_START_LOCAL = (-0.15 * scale, 0.03 * scale, (1 - 1e-4) * 0.5 * PILLAR_HEIGHT)
    PUSH_END_LOCAL = (0.02 * scale, 0.03 * scale, (1 - 1e-4) * 0.5 * PILLAR_HEIGHT)
    # Bounds cover the measured spread across backends, array layouts and debug modes, with headroom on a 1-2-5 grid.
    # Each bound scales with its quantity and has the precision tolerance as a floor. Shared bounds cover the largest
    # spread among their quantities. Directions and angular rates are scale-invariant because time is held fixed.
    LENGTH_TOL = max(tol, (2.0 if is_fp64 else 0.1) * tol * scale)
    DIRECTION_TOL = (2.0 if is_fp64 else 1.0) * tol
    # Constraint-solve residuals propagate into velocities and forces, requiring more slack than contact geometry.
    LIN_VEL_TOL = max(tol, 2.0 * tol * scale)
    ANG_VEL_TOL = (50.0 if is_fp64 else 10.0) * tol
    # Force scales as mass * gravity (scale**4), and torque gains another length factor. The force bound also covers
    # stiffness amplification and the nonunique split across coplanar contacts (see the net-wrench checks below).
    FORCE_TOL = max(tol, (500.0 if is_fp64 else 50.0) * tol * scale**4)
    TORQUE_TOL = max(tol, (10.0 if is_fp64 else 5.0) * tol * scale**5)
    GROUND_TOL = max(tol, 2e-4 * scale)
    REST_LIN_VEL_TOL = max(tol, (5e-5 if is_fp64 else 1e-3) * scale)
    REST_ANG_VEL_TOL = 5e-4 if is_fp64 else 2e-3
    REST_LENGTH_TOL = max(tol, 1e-4 * scale)
    REST_TILT_TOL = 5e-4 if is_fp64 else 1e-3

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.005,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            friction_cone=gs.friction_cone.elliptic,
            # Convex resolution generates an artificial upward force during sliding, rocking the box onto its edges.
            contact_resolution=gs.contact_resolution.signorini,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.7 * scale, 0.7 * scale, 0.8 * scale),
            camera_lookat=(0.0, 0.0, 0.05 * scale),
        ),
        show_viewer=show_viewer,
    )
    ground = scene.add_entity(
        gs.morphs.Plane(),
        material=gs.materials.Rigid(
            friction=FRICTION,
        ),
    )
    # The box is swept over both geometries because they reach the support of a face normal, a direction where several
    # vertices tie, by different means: the primitive resolves it analytically and the mesh reads the support table.
    # Either may pick a different tied vertex for a rotated copy, and only sweeping both holds each manifold.
    if is_box_mesh:
        box_morph = gs.morphs.MeshSet(
            files=(trimesh.creation.box(extents=BOX_SIZE),),
            pos=BOX_POS,
        )
    else:
        box_morph = gs.morphs.Box(
            size=BOX_SIZE,
            pos=BOX_POS,
        )
    box = scene.add_entity(
        box_morph,
        material=gs.materials.Rigid(
            friction=FRICTION,
        ),
        visualize_contact=True,
    )
    # The pusher is a pillar with a triangular cross-section, standing on three corners fixed in its own frame; a
    # circular one rests on a degenerate manifold whose sampled points follow the world frame, anisotropic before the
    # box is ever touched.
    pusher = scene.add_entity(
        gs.morphs.MeshSet(
            files=(trimesh.creation.cylinder(radius=PILLAR_RADIUS, height=PILLAR_HEIGHT, sections=3),),
            pos=PUSH_START_LOCAL,
        ),
        material=gs.materials.Rigid(
            friction=FRICTION,
        ),
        surface=gs.surfaces.Default(
            smooth=False,
        ),
        visualize_contact=True,
    )
    scene.build(n_envs=N_ENVS, env_spacing=(0.3 * scale, 0.3 * scale))

    yaw = 2.0 * torch.pi * torch.arange(N_ENVS, dtype=gs.tc_float, device=gs.device) / N_ENVS
    yaw_euler = torch.stack((torch.zeros_like(yaw), torch.zeros_like(yaw), yaw), dim=1)
    box_quat = gu.xyz_to_quat(yaw_euler, rpy=True)
    box.set_quat(box_quat)

    # Rotate the local pusher path into each env's world frame by the box yaw, and PD-control the pusher's full pose.
    push_start = gu.transform_by_quat(
        torch.tensor(PUSH_START_LOCAL, dtype=gs.tc_float, device=gs.device).repeat(N_ENVS, 1), box_quat
    )
    push_end = gu.transform_by_quat(
        torch.tensor(PUSH_END_LOCAL, dtype=gs.tc_float, device=gs.device).repeat(N_ENVS, 1), box_quat
    )
    pusher.set_pos(push_start)
    pusher.set_quat(box_quat)
    # Quoted per unit mass, the linear gains are accelerations per unit error, fixed so the pusher tracks the same
    # path at any scale; the angular ones act on the inertia, two powers of length ahead of the mass, and carry that
    # difference.
    pusher_mass = float(pusher.get_mass())
    pusher.set_dofs_kp(2000.0 * pusher_mass, dofs_idx_local=[0, 1])
    pusher.set_dofs_kv(200.0 * pusher_mass, dofs_idx_local=[0, 1])
    pusher.set_dofs_kp(5000.0 * pusher_mass * scale**2, dofs_idx_local=[5])
    pusher.set_dofs_kv(500.0 * pusher_mass * scale**2, dofs_idx_local=[5])

    # Let the box resolve its initial ground contact before the push starts, so the two transients do not couple.
    scene.step()

    # Only the horizontal path and the yaw are driven: holding the height would carry the plane contact whatever the
    # solve does with it, and holding roll and pitch would keep the stance flat however the contacts load it, which is
    # what the manifold below is there to check.
    pusher.control_dofs_position(push_end[:, :2], dofs_idx_local=[0, 1])
    # The pillar is held at its env's own yaw, so every env simulates one rigidly rotated copy of the same scene. Roll
    # and pitch have no gain: their targets only complete the orientation, which Euler angles do not split alike in
    # every env once the pillar tilts.
    pusher.control_dofs_position(yaw_euler, dofs_idx_local=[3, 4, 5])
    # Every quantity is compared at every step rather than only the settled pose: a difference that appears once is
    # amplified by the steps that follow, so the end state cannot say which quantity broke first.
    box_quat_inv = gu.inv_quat(box_quat)
    expected_manifold = {
        (ground.geoms[0].idx, box.geoms[0].idx): 4,
        (ground.geoms[0].idx, pusher.geoms[0].idx): 3,
        (box.geoms[0].idx, pusher.geoms[0].idx): 2,
    }
    is_manifold_complete = False
    N_STEPS = 160
    for i_step in range(N_STEPS):
        scene.step()

        contacts = scene.rigid_solver.collider.get_contacts(as_tensor=False, to_torch=True)
        counts = [len(positions) for positions in contacts["position"]]
        # Contact 0 may select any tied support vertex. Perturbation and pruning must recover the same complete
        # manifold across rotated scenes regardless of that initial choice.
        is_count_matched = counts == counts[:1] * N_ENVS
        assert is_count_matched, f"contact count differs across envs at step {i_step}: {counts}"
        # Once all geom pairs touch, each pair must retain the contacts supporting its face.
        pair_counts = [
            {
                pair: int(((contacts["geom_a"][i_env] == pair[0]) & (contacts["geom_b"][i_env] == pair[1])).sum())
                for pair in expected_manifold
            }
            for i_env in range(N_ENVS)
        ]
        is_manifold_complete = is_manifold_complete or pair_counts[0] == expected_manifold
        if is_manifold_complete:
            for i_env, pair_count in enumerate(pair_counts):
                assert pair_count == expected_manifold, (
                    f"the manifold lost a contact at step {i_step}, env {i_env}: "
                    f"{pair_count} against {expected_manifold}"
                )
        # The box leaves the ground for a step at the smallest scale, which leaves the whole scene with nothing
        # to compare while the pose and the velocities below still say the envs agree.
        if counts[0]:
            blocks = []
            for i_env in range(N_ENVS):
                quat = box_quat_inv[i_env].expand(counts[i_env], 4)
                columns = (
                    gu.transform_by_quat(contacts["position"][i_env], quat),
                    gu.transform_by_quat(contacts["normal"][i_env], quat),
                    gu.transform_by_quat(contacts["force"][i_env], quat),
                    contacts["penetration"][i_env][:, None],
                    contacts["geom_a"][i_env][:, None],
                    contacts["geom_b"][i_env][:, None],
                )
                blocks.append(torch.cat([column.to(gs.tc_float) for column in columns], dim=1))
            paired = torch.stack(blocks)
            # Compared row by row in the order the collider reports them: every geom pair's contacts are ordered by
            # their position in one of the pair's own frames, so a scene and any rotated copy report the same contacts
            # in the same order. That the rows line up at all is itself part of what is checked.
            assert_equal(
                paired[:, :, 10:], paired[0, :, 10:], err_msg=f"contact pairs or their order differ at step {i_step}"
            )
            for key, columns, atol in (
                ("position", slice(0, 3), LENGTH_TOL),
                ("normal", slice(3, 6), DIRECTION_TOL),
                ("penetration", slice(9, 10), LENGTH_TOL),
                ("force", slice(6, 9), FORCE_TOL),
            ):
                values = paired[:, :, columns]
                assert_allclose(values, values[0], atol=atol, err_msg=f"contact {key} differs at step {i_step}")
            # Net wrench per geom pair about the world origin. Coplanar contacts of one pair share the load with a null
            # space the solve may resolve anywhere inside, so the individual forces are not determined while their
            # resultant is: comparing both says which of the two any difference lives in.
            for pair in ((0, 1), (0, 2), (1, 2)):
                rows = (paired[0, :, 10] == pair[0]) & (paired[0, :, 11] == pair[1])
                if not rows.any():
                    continue
                net_force = paired[:, rows, 6:9].sum(dim=1)
                net_torque = torch.cross(paired[:, rows, 0:3], paired[:, rows, 6:9], dim=-1).sum(dim=1)
                assert_allclose(net_force, net_force[0], atol=FORCE_TOL, err_msg=f"net force differs at step {i_step}")
                assert_allclose(
                    net_torque, net_torque[0], atol=TORQUE_TOL, err_msg=f"net torque differs at step {i_step}"
                )
        # Dropping through the plane, or leaving it altogether, would leave eight envs identically wrong with every
        # comparison above still green.
        for entity in (box, pusher):
            assert_allclose(entity.get_AABB()[:, 0, 2], 0.0, atol=GROUND_TOL, err_msg=f"off the ground, step {i_step}")

        # Every free joint carries a linear half in world axes and an angular half in its own body frame, so only
        # the former is de-rotated; the latter is already invariant under a rotation of the whole scene.
        velocity = scene.rigid_solver.get_dofs_velocity().reshape((N_ENVS, -1, 6))
        quat = box_quat_inv[:, None].expand(N_ENVS, velocity.shape[1], 4)
        linear = gu.transform_by_quat(velocity[:, :, :3], quat)
        assert_allclose(linear, linear[0], atol=LIN_VEL_TOL, err_msg=f"linear velocity differs at step {i_step}")
        angular = velocity[:, :, 3:]
        assert_allclose(angular, angular[0], atol=ANG_VEL_TOL, err_msg=f"angular velocity differs at step {i_step}")

    # The box and pusher come to rest on the plane by the end, the pusher at the height its stance gives it and flat
    # on the yaw it was commanded to: sinking would bury it in the plane, tilting would lift a corner of its stance.
    velocity = scene.rigid_solver.get_dofs_velocity().reshape((N_ENVS, -1, 6))
    assert_allclose(velocity[:, :, :3], 0.0, atol=REST_LIN_VEL_TOL)
    assert_allclose(velocity[:, :, 3:], 0.0, atol=REST_ANG_VEL_TOL)
    assert_allclose(pusher.get_pos()[:, 2], 0.5 * PILLAR_HEIGHT, atol=REST_LENGTH_TOL)
    assert_allclose(
        gu.transform_quat_by_quat(pusher.get_quat(), gu.inv_quat(box_quat)), (1.0, 0.0, 0.0, 0.0), atol=REST_TILT_TOL
    )

    # The final box pose in its own initial frame is identical across every initial yaw.
    rel_pos = gu.transform_by_quat(
        box.get_pos() - torch.tensor(BOX_POS, dtype=gs.tc_float, device=gs.device), gu.inv_quat(box_quat)
    )
    rel_yaw = gu.quat_to_xyz(gu.transform_quat_by_quat(box.get_quat(), gu.inv_quat(box_quat)), rpy=True)[:, 2]
    # A push that moved the box hardly at all would satisfy the comparison below without exercising anything.
    assert (rel_pos[:, 0] > 0.01 * scale).all() and (rel_yaw.abs() > 0.05).all()
    assert_allclose(rel_pos, rel_pos.mean(dim=0), atol=LENGTH_TOL)
    assert_allclose(rel_yaw, rel_yaw.mean(), atol=DIRECTION_TOL)


@pytest.mark.parametrize("n_envs", [0, pytest.param(2, marks=pytest.mark.required)])
def test_kinetic_friction(n_envs, show_viewer):
    GRAVITY = 9.81
    SIZE = 0.1
    # A cube resting flat tips once friction can torque it over its leading edge, from mu = width / (2 * com_height).
    TIP_FRICTION = SIZE / (2.0 * 0.5 * SIZE)
    # Friction coefficient and launch speed per box, spanning both sides of that threshold. The plane wears zero
    # friction so the pairwise max leaves each box its own, including the frictionless box.
    BOXES = (
        (0.0, 6.0),
        (0.01, 6.0),
        (0.25, 6.0),
        (0.5, 2.0),
        (0.5, 6.0),
        (0.5, 20.0),
        (0.9, 6.0),
        (1.2, 6.0),
        (2.0, 6.0),
    )
    N_SETTLE = 40
    N_SLIDE = 40

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.005,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            friction_cone=gs.friction_cone.elliptic,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, -1.5, 0.6),
            camera_lookat=(1.0, 0.3, 0.05),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
        material=gs.materials.Rigid(
            friction=0.0,
        ),
    )
    # Spaced far enough apart never to interact, so each box is its own contact island.
    boxes = [
        scene.add_entity(
            gs.morphs.Box(
                size=(SIZE, SIZE, SIZE),
                pos=(0.0, 4.0 * SIZE * i_box, 0.5 * SIZE),
            ),
            material=gs.materials.Rigid(
                friction=friction,
            ),
        )
        for i_box, (friction, _) in enumerate(BOXES)
    ]
    scene.build(n_envs=n_envs)

    for _ in range(N_SETTLE):
        scene.step()

    height_0 = torch.stack([box.get_pos()[..., 2] for box in boxes])
    for box, (_, speed) in zip(boxes, BOXES):
        velocity = box.get_dofs_velocity()
        velocity[..., 0] = speed
        box.set_dofs_velocity(velocity)
    speed_0 = torch.stack([box.get_dofs_velocity()[..., 0] for box in boxes])

    height_min, height_max, tilt_max = height_0, height_0, torch.zeros_like(height_0)
    for _ in range(N_SLIDE):
        scene.step()
        height = torch.stack([box.get_pos()[..., 2] for box in boxes])
        height_min = torch.minimum(height_min, height)
        height_max = torch.maximum(height_max, height)
        # Angle between the body up-axis and world up, from the quaternion's rotation of e_z.
        quat = torch.stack([box.get_quat() for box in boxes])
        up_z = 1.0 - 2.0 * (quat[..., 1] ** 2 + quat[..., 2] ** 2)
        tilt_max = torch.maximum(tilt_max, torch.rad2deg(torch.arccos(up_z.clamp(-1.0, 1.0))))
    speed_1 = torch.stack([box.get_dofs_velocity()[..., 0] for box in boxes])

    friction = torch.tensor([friction for friction, _ in BOXES], device=gs.device).reshape(-1, *(1,) * (n_envs > 0))
    is_sliding = (friction < TIP_FRICTION).expand_as(height_0)

    # Below the threshold the box slides flat; above it, friction torques it over its leading edge.
    assert_allclose(tilt_max[is_sliding], 0.0, atol=0.1)
    assert (tilt_max[~is_sliding] > 45.0).all()

    # Penetration answers to the load alone, so a sliding box sits exactly as deep as a resting one. Every box here
    # carries the same weight, so holding all of them to their common resting height pins the penetration against
    # both the friction coefficient and the sliding speed at once. The bound is set by the box closest to the
    # tipping threshold, whose contact force genuinely leans toward its leading edge and lifts the centre of mass.
    assert_allclose(height_min[is_sliding], height_0[is_sliding], atol=5e-7)
    assert_allclose(height_max[is_sliding], height_0[is_sliding], atol=5e-7)

    # The height above measures this through the geometry; the contact force states it directly. A sliding contact
    # carries the weight and nothing more, however much tangential force the slide is asking of it.
    normal_force = torch.stack([box.get_links_net_contact_force().sum(dim=-2)[..., 2] for box in boxes])
    assert_allclose(normal_force[is_sliding], boxes[0].get_mass() * GRAVITY, rtol=0.01)

    # Each box decelerates at its own mu * g, independently of how fast it was launched.
    deceleration = (speed_0 - speed_1) / (N_SLIDE * scene.sim.dt)
    assert_allclose(
        deceleration[is_sliding], (friction * GRAVITY).expand_as(height_0)[is_sliding], rtol=0.01, atol=1e-4
    )

    # Runtime setter accepts 0.0 and both setter and material refuse negative values.
    boxes[0].set_friction(0.0)
    with pytest.raises(gs.GenesisException):
        boxes[0].set_friction(-1e-3)
    with pytest.raises(gs.GenesisException):
        gs.materials.Rigid(friction=-1e-3)


@pytest.mark.required
@pytest.mark.parametrize(
    "friction_cone, contact_resolution, noslip_iterations",
    [
        (gs.friction_cone.elliptic, gs.contact_resolution.signorini, 0),
        (gs.friction_cone.elliptic, gs.contact_resolution.convex, 0),
        (gs.friction_cone.pyramidal, gs.contact_resolution.convex, 0),
        (gs.friction_cone.pyramidal, gs.contact_resolution.convex, 5),
    ],
)
def test_frictionless_contact(friction_cone, contact_resolution, noslip_iterations, show_viewer, tol):
    GRAVITY = 9.81
    DT = 0.002
    N_SETTLE = 20
    N_SLIDE = 80
    WIDTH = 0.04
    MASS = 0.05
    WEDGE_X0 = -0.03
    WEDGE_SPEED = 0.1
    SEAM_X0 = -0.009
    SEAM_SPEED = 0.03
    CLIFF_X0 = -0.012
    CLIFF_SPEED = 0.01
    SPHERE_RADIUS = 0.1
    V_ROLL = 0.5
    W_SPIN = 3.0
    FRICTION_TORSIONAL = 0.005
    FRICTION_ROLLING = 0.002

    # Outward-wound triangular prism balanced on its sharp bottom ridge (COM at local origin).
    wedge_verts = np.array(
        [(x, y, z) for y in (-0.02, 0.02) for x, z in ((0.0, -0.08), (-0.02, 0.04), (0.02, 0.04))],
        dtype=np.float64,
    )
    wedge_tmesh = trimesh.Trimesh(vertices=wedge_verts).convex_hull

    # Closed flat slab with a tessellated top surface; kept nonconvex so collision traverses its internal edges.
    coords = np.array((-0.12, -0.02, 0.0, 0.02, 0.12))
    nx, ny = len(coords), len(coords)
    slab_verts = np.array([[x, y, z] for z in (0.0, -0.02) for y in coords for x in coords], dtype=np.float64)
    count = nx * ny
    slab_faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            for tri in ((a, a + 1, a + nx + 1), (a, a + nx + 1, a + nx)):
                slab_faces.append(tri)
                slab_faces.append(tuple(v + count for v in tri[::-1]))
    ring = [
        *range(nx),
        *(j * nx + nx - 1 for j in range(1, ny)),
        *((ny - 1) * nx + i for i in range(nx - 2, -1, -1)),
        *(j * nx for j in range(ny - 2, 0, -1)),
    ]
    for a, b in zip(ring, ring[1:] + ring[:1]):
        slab_faces.extend(((a, a + count, b + count), (a, b + count, b)))
    slab_tmesh = trimesh.Trimesh(slab_verts, np.array(slab_faces, dtype=np.int32), process=False)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            noslip_iterations=noslip_iterations,
            friction_cone=friction_cone,
            contact_resolution=contact_resolution,
            enable_torsional_friction=True,
            enable_rolling_friction=True,
            constraint_timeconst=None,
            box_box_detection=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.75, -0.25, 0.45),
            camera_lookat=(0.0, 0.25, 0.05),
        ),
        show_viewer=show_viewer,
    )

    frictionless = gs.materials.Rigid(
        friction=0.0,
        friction_torsional=0.0,
        friction_rolling=0.0,
    )
    # Lane 0: sharp-ridge wedge sliding on a flat box slab.
    scene.add_entity(
        gs.morphs.Box(
            pos=(0.0, -0.4, -0.01),
            fixed=True,
            size=(0.24, 0.24, 0.02),
        ),
        material=frictionless,
    )
    wedge = scene.add_entity(
        gs.morphs.MeshSet(
            files=(wedge_tmesh,),
            pos=(WEDGE_X0, -0.4, 0.08),
        ),
        material=gs.materials.Rigid(
            rho=MASS / wedge_tmesh.volume,
            friction=0.0,
            friction_torsional=0.0,
            friction_rolling=0.0,
        ),
    )

    # Lane 1: box sliding across internal triangle edges of a nonconvex tessellated flat slab.
    scene.add_entity(
        gs.morphs.MeshSet(
            files=(slab_tmesh,),
            decimate=False,
            watertighten=None,
            convexify=False,
            fixed=True,
        ),
        material=frictionless,
    )
    seam_box = scene.add_entity(
        gs.morphs.Box(
            pos=(SEAM_X0, 0.0, 0.5 * WIDTH),
            size=(WIDTH, WIDTH, WIDTH),
        ),
        material=gs.materials.Rigid(
            rho=MASS / WIDTH**3,
            friction=0.0,
            friction_torsional=0.0,
            friction_rolling=0.0,
        ),
    )

    # Lane 2: box cantilevered near a cliff edge sliding slowly toward it.
    scene.add_entity(
        gs.morphs.Box(
            pos=(-0.15, 0.4, -0.01),
            fixed=True,
            size=(0.30, 0.24, 0.02),
        ),
        material=frictionless,
    )
    cliff_box = scene.add_entity(
        gs.morphs.Box(
            pos=(CLIFF_X0, 0.4, 0.5 * WIDTH),
            size=(WIDTH, WIDTH, WIDTH),
        ),
        material=gs.materials.Rigid(
            rho=MASS / WIDTH**3,
            friction=0.0,
            friction_torsional=0.0,
            friction_rolling=0.0,
        ),
    )

    # Lane 3: zero sliding friction paired with active torsional and rolling friction on a flat support, plus a
    # frictionless reference sphere to verify that active angular pyramid rows preserve normal stiffness at rest.
    scene.add_entity(
        gs.morphs.Box(
            pos=(0.0, 1.0, -0.05),
            fixed=True,
            size=(1.0, 0.8, 0.1),
        ),
        material=frictionless,
    )
    ang_sphere = scene.add_entity(
        gs.morphs.Sphere(
            pos=(-0.2, 0.85, SPHERE_RADIUS),
            radius=SPHERE_RADIUS,
        ),
        material=gs.materials.Rigid(
            friction=0.0,
            friction_torsional=FRICTION_TORSIONAL,
            friction_rolling=FRICTION_ROLLING,
        ),
    )
    ref_sphere = scene.add_entity(
        gs.morphs.Sphere(
            pos=(-0.2, 1.15, SPHERE_RADIUS),
            radius=SPHERE_RADIUS,
        ),
        material=frictionless,
    )
    scene.build(n_envs=2)

    for _ in range(N_SETTLE):
        scene.step()

    # At rest, active torsional + rolling rows with zero sliding friction match the pure-normal contact height and load
    # (residual normal-force settling transient measures ~3.4e-4 relative).
    assert_allclose(ang_sphere.get_pos()[..., 2], ref_sphere.get_pos()[..., 2], tol=tol)
    assert_allclose(
        ang_sphere.get_links_net_contact_force().sum(dim=-2)[..., 2],
        ang_sphere.get_mass() * GRAVITY,
        rtol=1e-3,
    )

    wedge_x0 = wedge.get_pos()[..., 0]
    seam_x0 = seam_box.get_pos()[..., 0]
    cliff_x0 = cliff_box.get_pos()[..., 0]
    wedge.set_dofs_velocity([WEDGE_SPEED, 0.0, 0.0, 0.0, 0.0, 0.0])
    seam_box.set_dofs_velocity([SEAM_SPEED, 0.0, 0.0, 0.0, 0.0, 0.0])
    cliff_box.set_dofs_velocity([CLIFF_SPEED, 0.0, 0.0, 0.0, 0.0, 0.0])
    ang_sphere.set_dofs_velocity([V_ROLL, 0.0, 0.0, 0.0, V_ROLL / SPHERE_RADIUS, W_SPIN])

    for _ in range(N_SLIDE):
        scene.step()

    elapsed = N_SLIDE * DT
    # All three pure-frictionless loads preserve horizontal momentum without halting or toppling. Under noslip, the
    # dual qacc refresh leaves a ~1.3e-8 velocity residual on the sharp-ridge wedge in fp64.
    assert_allclose(wedge.get_vel()[..., 0], WEDGE_SPEED, atol=max(tol, 5e-8))
    assert_allclose(wedge.get_pos()[..., 0], wedge_x0 + WEDGE_SPEED * elapsed, tol=tol)
    wedge_quat = wedge.get_quat()
    wedge_up_z = 1.0 - 2.0 * (wedge_quat[..., 1] ** 2 + wedge_quat[..., 2] ** 2)
    assert_allclose(wedge_up_z, 1.0, tol=tol)

    assert_allclose(seam_box.get_vel()[..., 0], SEAM_SPEED, tol=tol)
    assert_allclose(seam_box.get_pos()[..., 0], seam_x0 + SEAM_SPEED * elapsed, tol=tol)

    # Compliant normal tilt at the cliff edge slightly accelerates the cantilevered box (~1.2% vel, ~1e-5 m pos).
    assert_allclose(cliff_box.get_vel()[..., 0], CLIFF_SPEED, rtol=5e-2)
    assert_allclose(cliff_box.get_pos()[..., 0], cliff_x0 + CLIFF_SPEED * elapsed, atol=5e-5)

    # Zero sliding friction with active torsional and rolling friction keeps linear slide unresisted while braking
    # both spin and roll. Under elliptic Signorini, angular deceleration matches the exact Coulomb rates.
    sphere_ang = ang_sphere.get_ang()
    assert_allclose(ang_sphere.get_vel()[..., 0], V_ROLL, tol=tol)
    roll_rate = FRICTION_ROLLING * GRAVITY / (0.4 * SPHERE_RADIUS**2)
    spin_rate = FRICTION_TORSIONAL * GRAVITY / (0.4 * SPHERE_RADIUS**2)
    if friction_cone == gs.friction_cone.elliptic and contact_resolution == gs.contact_resolution.signorini:
        assert_allclose(sphere_ang[..., 1], V_ROLL / SPHERE_RADIUS - roll_rate * elapsed, rtol=5e-3)
        assert_allclose(sphere_ang[..., 2], W_SPIN - spin_rate * elapsed, rtol=5e-3)
    else:
        assert (sphere_ang[..., 1] < V_ROLL / SPHERE_RADIUS - 0.2 * roll_rate * elapsed).all()
        assert (sphere_ang[..., 2] < W_SPIN - 0.2 * spin_rate * elapsed).all()


@pytest.mark.required
def test_material_pair_friction(show_viewer):
    class Rubber(gs.materials.Rigid):
        pass

    class SoftRubber(Rubber):
        pass

    GRAVITY = 9.81
    DT = 0.005
    SPEED = 4.0
    RADIUS = 0.1
    W_SPIN = 20.0
    V_ROLL = 0.5
    FRICTION_TORSIONAL_PAIR = 0.02
    FRICTION_ROLLING_PAIR = 0.008
    N_SETTLE = 20
    N_SLIDE = 20

    ground = gs.materials.Rigid(
        name="ground",
    )
    wood = gs.materials.Rigid(
        friction=0.8,
    )
    ice = gs.materials.Rigid(
        name="ice",
        friction=0.8,
    )
    steel = gs.materials.Rigid(
        name="steel",
        friction=0.8,
    )
    teflon = gs.materials.Rigid(
        name="teflon",
        friction=0.8,
    )
    roller = gs.materials.Rigid(
        name="roller",
        friction_rolling=0.0,
    )
    # Material, optional geom patch, friction ratio, and expected sliding friction coefficient against the ground
    BOXES = (
        # Pair of two materials, matched across materials differing only in simulation fields
        (
            gs.materials.Rigid(
                friction=0.8,
                sdf_cell_size=0.01,
            ),
            None,
            1.0,
            0.3,
        ),
        (wood, None, 2.0, 0.6),
        # Pair of a material and a class
        (ice, None, 1.0, 0.05),
        # Material-material pair sets torsional friction alone, leaving sliding friction to the material-class pair
        (steel, None, 1.0, 0.15),
        # Same-material self-pair
        (ground, None, 1.0, 0.25),
        # Zero-friction pair overrides high geom friction (guards the >= 0.0 sentinel boundary)
        (teflon, None, 1.0, 0.0),
        # Class-class defaults, nearest class prevailing
        (gs.materials.Rigid(), None, 1.0, 0.4),
        (Rubber(), None, 1.0, 0.5),
        # Explicit material friction rejects class-class defaults, falling back to max(0.8, 1.0)
        (
            gs.materials.Rigid(
                name="oak",
                friction=0.8,
            ),
            None,
            1.0,
            1.0,
        ),
        # Geom selection setting friction=None clears the material coefficient so the class-class default applies
        (
            gs.materials.Rigid(
                name="stripped",
                friction=0.8,
            ),
            gs.options.Geom(
                friction=None,
            ),
            1.0,
            0.4,
        ),
        # Geom selection setting an explicit friction blocks the class-class default, falling back to max(0.6, 1.0)
        (
            gs.materials.Rigid(
                name="coated",
            ),
            gs.options.Geom(
                friction=0.6,
            ),
            1.0,
            1.0,
        ),
    )

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            friction_cone=gs.friction_cone.elliptic,
            enable_torsional_friction=True,
            enable_rolling_friction=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(-2.0, -1.5, 1.8),
            camera_lookat=(0.0, 1.6, 0.0),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
        material=ground,
    )
    boxes = []
    for i_box, (material, patch, *_) in enumerate(BOXES):
        spec = gs.entities.Rigid(
            morph=gs.morphs.Box(
                pos=(0.0, 0.4 * i_box, 0.02),
                size=(0.2, 0.2, 0.04),
            ),
            material=material,
        )
        if patch is not None:
            spec.select(gs.indices.Link.all()).set(patch)
        boxes.append(scene.add_entity(spec=spec))
    spin_sphere = scene.add_entity(
        gs.morphs.Sphere(
            pos=(-1.0, 0.0, RADIUS),
            radius=RADIUS,
        ),
        material=steel,
    )
    roll_sphere = scene.add_entity(
        gs.morphs.Sphere(
            pos=(-1.0, 1.0, RADIUS),
            radius=RADIUS,
        ),
        material=roller,
    )

    scene.set_material_pair(
        gs.materials.Rigid,
        gs.materials.Rigid,
        gs.options.RigidContact(
            friction=0.4,
        ),
    )
    scene.set_material_pair(
        gs.materials.Rigid,
        Rubber,
        gs.options.RigidContact(
            friction=0.5,
        ),
    )
    scene.set_material_pair(
        ice,
        gs.materials.Rigid,
        gs.options.RigidContact(
            friction=0.05,
        ),
    )
    scene.set_material_pair(
        steel,
        gs.materials.Rigid,
        gs.options.RigidContact(
            friction=0.15,
        ),
    )
    # Resolve ambiguity between (ice, Rigid) and (steel, Rigid) for ice-steel contacts
    scene.set_material_pair(
        ice,
        steel,
        gs.options.RigidContact(
            friction=0.1,
        ),
    )
    scene.set_material_pair(
        ground,
        steel,
        gs.options.RigidContact(
            friction_torsional=FRICTION_TORSIONAL_PAIR,
        ),
    )
    scene.set_material_pair(
        ground,
        roller,
        gs.options.RigidContact(
            friction_rolling=FRICTION_ROLLING_PAIR,
        ),
    )
    scene.set_material_pair(
        ground,
        ground,
        gs.options.RigidContact(
            friction=0.25,
        ),
    )
    scene.set_material_pair(
        teflon,
        ground,
        gs.options.RigidContact(
            friction=0.0,
        ),
    )
    # Later pair replaces earlier pair for the same two materials regardless of argument order
    scene.set_material_pair(
        ground,
        wood,
        gs.options.RigidContact(
            friction=0.7,
        ),
    )
    scene.set_material_pair(
        wood,
        ground,
        gs.options.RigidContact(
            friction=0.3,
        ),
    )
    scene.build(n_envs=2)

    # set_friction_ratio scales pair friction while set_friction leaves pair-controlled contacts unchanged
    boxes[0].set_friction(0.95)
    for box, (_, _, friction_ratio, _) in zip(boxes, BOXES):
        if friction_ratio != 1.0:
            box.set_friction_ratio([friction_ratio])
    for _ in range(N_SETTLE):
        scene.step()
    for box in boxes:
        box.set_dofs_velocity(SPEED, dofs_idx_local=0)
    spin_sphere.set_dofs_velocity([0.0, 0.0, 0.0, 0.0, 0.0, W_SPIN])
    roll_sphere.set_dofs_velocity([V_ROLL, 0.0, 0.0, 0.0, V_ROLL / RADIUS, 0.0])
    # Let contact reference dynamics settle into the slipping/rolling regime before measuring angular rates
    for _ in range(5):
        scene.step()
    box_speeds_start = torch.stack([box.get_dofs_velocity()[..., 0] for box in boxes], dim=-1)
    spin_w_start = spin_sphere.get_dofs_velocity()[..., 5]
    roll_v_start = roll_sphere.get_dofs_velocity()[..., 0]
    for _ in range(N_SLIDE):
        scene.step()

    elapsed = N_SLIDE * DT
    box_speeds_end = torch.stack([box.get_dofs_velocity()[..., 0] for box in boxes], dim=-1)
    expected = torch.tensor([friction for *_, friction in BOXES], device=gs.device)
    # Compliant contact normal settling leaves ~2e-5 residual on sliding, ~9e-6 on spin, and ~2e-4 on roll rates
    assert_allclose((box_speeds_start - box_speeds_end) / (elapsed * GRAVITY), expected, tol=1e-4)

    spin_rate = FRICTION_TORSIONAL_PAIR * GRAVITY / (0.4 * RADIUS**2)
    assert_allclose(spin_w_start - spin_sphere.get_dofs_velocity()[..., 5], spin_rate * elapsed, rtol=5e-5)

    roll_rate = (5.0 / 7.0) * FRICTION_ROLLING_PAIR * GRAVITY / RADIUS
    assert_allclose(roll_v_start - roll_sphere.get_dofs_velocity()[..., 0], roll_rate * elapsed, rtol=1e-3)

    # Built scene rejects new material pairs
    with pytest.raises(gs.GenesisException):
        scene.set_material_pair(ground, wood, gs.options.RigidContact(friction=0.2))
    with pytest.raises(gs.GenesisException):
        scene.sim.set_material_pair(scene.desc.material_pairs[0])

    # Invalid inputs and ambiguous pair resolution are rejected
    glass, brass = gs.materials.Rigid(name="glass"), gs.materials.Rigid(name="brass")
    options = gs.options.RigidContact(friction=0.1)

    with pytest.raises(gs.GenesisException):
        gs.options.RigidContact()
    with pytest.raises(gs.GenesisException):
        gs.options.RigidContact(friction=None)

    bad_scene = gs.Scene(show_viewer=False)
    with pytest.raises(gs.GenesisException):
        bad_scene.set_material_pair(glass, gs.materials.MPM.Elastic, options)
    with pytest.raises(gs.GenesisException):
        bad_scene.set_material_pair(glass, gs.materials.MPM.Elastic(), options)
    with pytest.raises(gs.GenesisException):
        bad_scene.set_material_pair(glass, int, options)
    with pytest.raises(gs.GenesisException):
        bad_scene.set_material_pair(glass, brass, gs.options.Geom(friction=0.1))
    bad_scene.add_entity(gs.morphs.Plane(), material=glass)
    bad_scene.set_material_pair(glass, brass, options)
    with pytest.raises(gs.GenesisException, match="brass"):
        bad_scene.build()

    # Neither material-class pair matches more closely than the other
    bad_scene = gs.Scene(show_viewer=False)
    bad_scene.add_entity(gs.morphs.Plane(), material=glass)
    bad_scene.add_entity(gs.morphs.Sphere(), material=brass)
    bad_scene.set_material_pair(glass, gs.materials.Rigid, options)
    bad_scene.set_material_pair(gs.materials.Rigid, brass, options)
    with pytest.raises(gs.GenesisException, match="friction"):
        bad_scene.build()

    # Neither class-class pair matches more closely than the other
    bad_scene = gs.Scene(show_viewer=False)
    bad_scene.add_entity(gs.morphs.Plane(), material=SoftRubber())
    bad_scene.add_entity(gs.morphs.Sphere(), material=SoftRubber())
    bad_scene.set_material_pair(SoftRubber, gs.materials.Rigid, options)
    bad_scene.set_material_pair(Rubber, Rubber, options)
    with pytest.raises(gs.GenesisException, match="friction"):
        bad_scene.build()
