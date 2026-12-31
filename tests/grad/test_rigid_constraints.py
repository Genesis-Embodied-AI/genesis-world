import math

import numpy as np
import pytest
import torch

import genesis as gs
from genesis.utils.misc import qd_to_torch

from ..utils.assertions import assert_allclose, assert_equal
from .utils import assert_grad_matches_fd, make_diff_scene_pair


@pytest.mark.required
def test_unconstrained_force_grad(grad_free_with_revolute, show_viewer, tol):
    # The arm forms a free island in both environments. Only the second environment has a contact to solve.
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-2,
            gravity=(0.0, 0.0, 0.0),
            requires_grad=True,
        ),
        rigid_options=gs.options.RigidOptions(
            constraint_solver=gs.constraint_solver.Newton,
            iterations=1,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.6, -2.2, 1.65),
            camera_lookat=(0.5, 0.0, 0.55),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    arm = scene.add_entity(
        gs.morphs.MJCF(
            file=grad_free_with_revolute,
            pos=(0.0, 0.0, 1.0),
        ),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(1.0, 0.0, 1.0),
        ),
    )
    scene.build(n_envs=2)
    box.set_pos((1.0, 0.0, 0.099), envs_idx=1)

    force = torch.zeros((2, arm.n_dofs), dtype=gs.tc_float, device=gs.device, requires_grad=True)
    arm.control_dofs_force(force)
    scene.step()
    assert_equal(box.get_contacts(is_padded=True)["valid_mask"].any(dim=-1), (False, True))
    arm.get_dofs_velocity().sum().backward()

    # At rest, dv/df = dt M^-1 regardless of the iteration budget of the contact solver.
    assert_allclose(arm.get_mass_mat() @ (force.grad[..., None] / scene.dt), 1.0, tol=tol)


@pytest.mark.required
@pytest.mark.debug(False)
def test_joint_limit_grad(grad_slider_limit, precision, show_viewer):
    # Forward: the slider limit must actually bound the cart (it drifts freely when the constraint is off).
    off = make_diff_scene_pair(
        grad_slider_limit,
        n_envs=2,
        substeps=4,
        dt=1.0 / 60.0,
        gravity=(0.0, 0.0, 0.0),
        enable_joint_limit=False,
        disable_constraint=True,
        modes=(False,),
    )
    off.scene_fd.reset()
    off.entity_fd.set_dofs_velocity(100.0)
    for _ in range(60):
        off.scene_fd.step()
    assert (off.entity_fd.get_qpos()[:, 0].abs() > 50.0).all()

    on = make_diff_scene_pair(
        grad_slider_limit,
        n_envs=2,
        substeps=4,
        dt=1.0 / 60.0,
        gravity=(0.0, 0.0, 0.0),
        enable_joint_limit=True,
        disable_constraint=False,
        show_viewer=show_viewer,
    )
    on.scene_fd.reset()
    on.entity_fd.set_dofs_velocity(100.0)
    for _ in range(60):
        on.scene_fd.step()
    assert (on.entity_fd.get_qpos()[:, 0].abs() <= 1.5).all()

    # Backward, with mixed per-environment activity: env 0 drives past the active |x|=0.5 limit while env 1 stays
    # inside it, so the adjoint solve faces different constraint counts in the same batch. Sanity-check the split.
    on.scene_fd.reset()
    on.entity_fd.set_dofs_velocity([[100.0], [2.0]])
    for _ in range(5):
        on.scene_fd.step()
    qpos_end = on.entity_fd.get_qpos()
    assert abs(qpos_end[0, 0]) > 0.5
    assert abs(qpos_end[1, 0]) < 0.5

    assert_grad_matches_fd(
        on,
        [np.array([[100.0], [2.0]])],
        lambda e, x: e.set_dofs_velocity(x),
        lambda scene, entity: (entity.get_qpos()[:, 0] ** 2).sum(),
        n_steps=5,
        rtol=1e-10 if precision == "64" else 5e-4,
        atol=1e-10 if precision == "64" else 5e-4,
        eps=3e-4 if precision == "64" else 3e-2,
    )

    # Inactive-path parity: with the limit enabled but never hit, the adjoint must equal the no-limit baseline - the
    # inactive constraint branch must inject no spurious gradient.
    off_solver = make_diff_scene_pair(
        grad_slider_limit,
        n_envs=2,
        substeps=4,
        dt=1.0 / 60.0,
        gravity=(0.0, 0.0, 0.0),
        enable_joint_limit=False,
        disable_constraint=False,
        modes=(True,),
    )
    grads = {}
    for pair, key in ((off_solver, "off"), (on, "on")):
        pair.scene_ana.reset()
        v = torch.tensor([[0.5], [0.3]], dtype=gs.tc_float, device=gs.device, requires_grad=True)
        pair.entity_ana.set_dofs_velocity(v)
        pair.scene_ana.step()
        loss = (pair.entity_ana.get_qpos()[:, 0] ** 2).sum()
        loss.backward()
        grads[key] = v.grad
    assert_allclose(
        grads["on"],
        grads["off"],
        rtol=1e-6 if precision == "64" else 1e-4,
        atol=1e-9 if precision == "64" else 1e-6,
    )


@pytest.mark.parametrize(
    "model_name",
    [
        "grad_slider_limit",
        "grad_cartpole",
        pytest.param("grad_hopper", marks=pytest.mark.required),
    ],
)
@pytest.mark.debug(False)
def test_per_step_force_into_limit_grad(model_name, request, precision, show_viewer):
    # Per-step control-force adjoint driving a joint into its limit, across three topologies. A constant force over
    # the horizon pushes the tracked dof into the active band; the setup-sanity assert guards against a vacuous run.
    # (gravity, n_steps, per-step force, loss reads links_pos, sanity dof, sanity threshold, initial dof pose,
    # fp32 tolerance).
    gravity, n_steps, per_step_force, is_links_loss, sanity_dof, sanity_thresh, init_pos, fp32_tol = {
        "grad_slider_limit": ((0.0, 0.0, 0.0), 10, [500.0], False, 0, 0.5, None, 1e-4),
        "grad_cartpole": ((0.0, 0.0, -9.81), 15, [2000.0, 0.0], False, 0, 0.5, [0.0, -math.pi], 2e-4),
        "grad_hopper": ((0.0, 0.0, 0.0), 10, [0.0, 0.0, 0.0, 0.0, 0.0, 200.0], True, 5, 0.7, None, 5e-5),
    }[model_name]

    pair = make_diff_scene_pair(
        request.getfixturevalue(model_name),
        substeps=4,
        dt=1.0 / 60.0,
        gravity=gravity,
        enable_joint_limit=True,
        disable_constraint=False,
        show_viewer=show_viewer,
    )
    forces = [np.array(per_step_force) for _ in range(n_steps)]

    def setup_fn(scene, entity):
        if init_pos is not None:
            entity.set_dofs_position(init_pos)

    def loss_fn(scene, entity):
        return (entity.get_links_pos() ** 2).sum() if is_links_loss else entity.get_qpos()[0] ** 2

    pair.scene_fd.reset()
    setup_fn(pair.scene_fd, pair.entity_fd)
    for force in forces:
        pair.entity_fd.control_dofs_force(force)
        pair.scene_fd.step()
    reached = abs(pair.entity_fd.get_qpos()[sanity_dof])
    assert reached > sanity_thresh, f"setup error: {model_name} did not reach its limit band (q={reached})"

    assert_grad_matches_fd(
        pair,
        forces,
        lambda e, x: e.control_dofs_force(x),
        loss_fn,
        setup_fn=setup_fn,
        rtol=1e-10 if precision == "64" else fp32_tol,
        atol=1e-10 if precision == "64" else fp32_tol,
        eps=3e-2,
    )


@pytest.mark.required
def test_frictionloss_grad(grad_revolute_free_frictionloss, precision, show_viewer):
    pair = make_diff_scene_pair(
        grad_revolute_free_frictionloss,
        n_envs=2,
        substeps=4,
        dt=1.0 / 60.0,
        gravity=(0.0, 0.0, -5.0),
        enable_joint_limit=False,
        disable_constraint=False,
        show_viewer=show_viewer,
    )
    pair.scene_fd.reset()
    pair.scene_fd.step()
    cs = pair.scene_fd.rigid_solver.constraint_solver.constraint_state
    assert (qd_to_torch(cs.n_rows_frictionloss) == 7).all()

    # The hinge slides then sticks under gravity, while the free body keeps both sliding (x, z) and sticking (y,
    # angular) frictionloss rows active. The loss reads their actuator forces between steps, whose frictionloss effort
    # comes out of the constraint solve.
    actuator_forces = []
    qpos_target = torch.tensor([0.0, 0.5, 0.0, 0.0, 1.0, 0.1, -0.1, 0.2], dtype=gs.tc_float, device=gs.device)

    def step_fn(entity, i_step):
        if i_step == 0:
            actuator_forces.clear()
        else:
            actuator_forces.append(entity.get_dofs_actuator_force())

    assert_grad_matches_fd(
        pair,
        [np.array([[2.0, 5.5, 0.01, -5.5, 0.05, -0.04, 0.03], [1.2, -5.2, -0.01, -5.8, -0.03, 0.05, -0.04]])],
        lambda e, x: e.set_dofs_velocity(x),
        lambda scene, entity: (
            ((entity.get_qpos() - qpos_target) ** 2).sum() + sum([force.mean() for force in actuator_forces])
        ),
        n_steps=10,
        step_fn=step_fn,
        rtol=1e-10 if precision == "64" else 5e-5,
        atol=1e-10 if precision == "64" else 5e-5,
        eps=1e-5 if precision == "64" else 3e-2,
    )


@pytest.mark.parametrize(
    "model_name, n_rows",
    [
        ("grad_hinge_pair_joint_eq_linear", 1),
        pytest.param("grad_hinge_pair_joint_eq_quadratic", 1, marks=pytest.mark.required),
        pytest.param("grad_hinge_joint_eq_constant", 1, marks=pytest.mark.required),
        pytest.param("grad_connect_loop", 3, marks=pytest.mark.required),
        pytest.param("grad_weld_pair", 6, marks=pytest.mark.required),
    ],
)
def test_equality_grad(model_name, n_rows, request, precision, show_viewer):
    pair = make_diff_scene_pair(
        request.getfixturevalue(model_name),
        n_envs=2,
        substeps=4,
        dt=1.0 / 60.0,
        gravity=(0.0, 0.0, 0.0),
        enable_joint_limit=False,
        disable_constraint=False,
        show_viewer=show_viewer,
    )
    pair.scene_fd.reset()
    pair.scene_fd.step()
    cs = pair.scene_fd.rigid_solver.constraint_solver.constraint_state
    assert (qd_to_torch(cs.n_rows_equality) == n_rows).all()

    # Large initial velocities: the anchor velocity-product bias entering aref is quadratic in velocity, so its
    # adjoint contribution only clears the fp64 tolerance band when the joints spin fast. The total force depends on the
    # configuration through the Jacobian of the constraint as well as through its force.
    def loss_fn(scene, entity):
        qpos = entity.get_qpos()
        return (qpos[:, 0] ** 2 + 0.7 * qpos[:, 1] ** 2).sum() + 0.1 * (entity.get_dofs_force() ** 2).sum()

    assert_grad_matches_fd(
        pair,
        [np.array([[4.0, -2.5], [-3.0, 2.0]])],
        lambda e, x: e.set_dofs_velocity(x),
        loss_fn,
        n_steps=10,
        rtol=1e-10 if precision == "64" else 5e-5,
        atol=1e-10 if precision == "64" else 5e-5,
        eps=1e-4 if precision == "64" else 3e-2,
    )


@pytest.mark.required
def test_constraint_groups_grad(grad_all_eq_fric, precision, show_viewer):
    # Integration scene: frictionloss + equality joint + connect + weld on disjoint link pairs. Guards row-offset
    # bookkeeping across every differentiated constraint group at once; per-group formulas are pinned elsewhere.
    pair = make_diff_scene_pair(
        grad_all_eq_fric,
        substeps=4,
        dt=1.0 / 60.0,
        gravity=(0.0, 0.0, 0.0),
        enable_joint_limit=False,
        disable_constraint=False,
        show_viewer=show_viewer,
    )
    pair.scene_fd.reset()
    pair.scene_fd.step()
    cs = pair.scene_fd.rigid_solver.constraint_solver.constraint_state
    assert qd_to_torch(cs.n_rows_equality)[0] == 10
    assert qd_to_torch(cs.n_rows_frictionloss)[0] == 1

    weights = np.array([1.0, 0.7, 1.3, 0.5, 0.9, 1.1, 0.6])

    def loss_fn(scene, entity):
        qpos = entity.get_qpos()
        return sum(weights[d] * qpos[d] ** 2 for d in range(7))

    assert_grad_matches_fd(
        pair,
        [np.array([0.8, -0.3, 0.5, -0.2, 0.2, -0.3, 0.4])],
        lambda e, x: e.set_dofs_velocity(x),
        loss_fn,
        n_steps=10,
        rtol=1e-10 if precision == "64" else 5e-5,
        atol=1e-10 if precision == "64" else 5e-5,
        eps=3e-4 if precision == "64" else 3e-3,
    )
