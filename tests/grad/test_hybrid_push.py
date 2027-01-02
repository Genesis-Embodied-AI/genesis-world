import numpy as np
import pytest
import torch

import genesis as gs
from genesis.utils.misc import tensor_to_array

from ..utils.assertions import assert_allclose


@pytest.mark.slow  # ~75s
@pytest.mark.required
@pytest.mark.debug(False)
# Skip adjoint check here (slow 80-substep MPM rollout): rigid-MPM grid collision is piecewise per cell, and the SVD
# backward is approximate near repeated singular values.
@pytest.mark.no_adjoint_check
def test_mpm_rigid_push_grad(show_viewer):
    HORIZON = 8

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=2e-3,
            substeps=10,
            requires_grad=True,
        ),
        mpm_options=gs.options.MPMOptions(
            lower_bound=(0.0, -1.0, 0.0),
            upper_bound=(1.0, 1.0, 0.55),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.5, -0.15, 2.42),
            camera_lookat=(0.5, 0.5, 0.1),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.URDF(
            file="urdf/plane/plane.urdf",
            fixed=True,
        )
    )
    stick = scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/stirrer.obj",
            scale=0.6,
            pos=(0.5, 0.5, 0.05),
            euler=(90.0, 0.0, 0.0),
        ),
        # Heavy enough for the explicit coupling impulse of a high friction to stay small next to its momentum
        material=gs.materials.Rigid(
            rho=1e6,
            coup_friction=8.0,
            gravity_compensation=1.0,
        ),
    )
    obj = scene.add_entity(
        morph=gs.morphs.Box(
            lower=(0.2, 0.1, 0.05),
            upper=(0.4, 0.3, 0.15),
        ),
        material=gs.materials.MPM.Elastic(
            rho=500,
        ),
    )
    # A second stick, far from the object, whose position the loss reads: it moves by its velocity times the step
    stick_far = scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/stirrer.obj",
            scale=0.6,
            pos=(0.8, -0.8, 0.4),
            euler=(90.0, 0.0, 0.0),
        ),
    )
    scene.build(n_envs=2)

    # The stick stands in the way of the object in the first env, and above it in the second
    stick.set_pos(
        torch.tensor([[0.3, 0.19, 0.1], [0.3, 0.19, 0.5]], dtype=gs.tc_float, device=gs.device, requires_grad=True)
    )
    obj.set_position(torch.tensor([0.3, 0.3, 0.1], dtype=gs.tc_float, device=gs.device, requires_grad=True))
    obj.set_velocity(torch.tensor([0.0, -1.0, 0.0], dtype=gs.tc_float, device=gs.device, requires_grad=True))
    goal = torch.tensor([0.5, 0.8, 0.05], dtype=gs.tc_float, device=gs.device)

    loss = 0.0
    v_list, v_far_list = [], []
    for i in range(HORIZON):
        v_i = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=gs.tc_float, device=gs.device, requires_grad=True)
        stick.set_dofs_velocity(v_i, dofs_idx_local=slice(0, 3))
        v_list.append(v_i)
        v_far_i = torch.tensor(
            [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=gs.tc_float, device=gs.device, requires_grad=True
        )
        stick_far.set_dofs_velocity(v_far_i, dofs_idx_local=slice(0, 3))
        v_far_list.append(v_far_i)
        scene.step()
        if i == HORIZON // 2:
            loss += torch.pow(obj.get_particles_pos()[obj.get_particles_active()] - goal, 2).sum()
        if i == HORIZON - 2:
            loss += torch.pow(obj.get_particles_pos() - goal, 2).sum()
            loss += stick_far.get_pos().sum()
    loss.backward()

    # Every step but the last must move the object (non-zero velocity gradient). The last step comes after every state
    # the loss reads, so the loss does not depend on its input, which gets no gradient, as in torch.
    for v_i in v_list[:-1]:
        assert (v_i.grad.abs() > gs.EPS).any()
    assert v_list[-1].grad is None
    for v_far_i in v_far_list[:-1]:
        assert_allclose(v_far_i.grad, scene.dt, tol=gs.EPS)
    assert v_far_list[-1].grad is None


@pytest.mark.required
# Skip adjoint check on kernel_sort_particles (implicit Newton stopping tolerance and multi-threaded atomic reductions
# exceed adjoint_check's 2e-7 4th-order FD stencil floor; end-to-end central FD is checked below).
@pytest.mark.no_adjoint_check("kernel_sort_particles")
@pytest.mark.parametrize("use_implicit_solver", [False, True])
def test_deformable_inputs_grad(use_implicit_solver, precision, show_viewer):
    # The backward pass replays each step from the state it started from, the actuation holding over the steps that give
    # none. An MPM muscle and an FEM muscle, far apart and uncoupled, each get their own inputs. The implicit solver
    # supports the corotated model, whose rotation of each element follows the state at the start of every substep.
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=4e-3,
            substeps=2,
            requires_grad=True,
        ),
        mpm_options=gs.options.MPMOptions(
            grid_density=16 if use_implicit_solver else 32,
            lower_bound=(-0.6 if use_implicit_solver else -0.5, -0.5, -0.1),
            upper_bound=(0.5, 0.5, 0.5),
            use_implicit_solver=use_implicit_solver,
            newton_velocity_tol=1e-9 if precision == "64" else 1e-4,
            pcg_threshold=1e-16 if precision == "64" else 1e-6,
        ),
        # The coupling of FEM and MPM carries no gradient (see 'LegacyCoupler.is_differentiable')
        coupler_options=gs.options.LegacyCouplerOptions(
            fem_mpm=False,
        ),
        fem_options=gs.options.FEMOptions(
            use_implicit_solver=use_implicit_solver,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.6, -0.9, 0.5),
            camera_lookat=(0.0, 0.0, 0.15),
        ),
        show_viewer=show_viewer,
    )
    mpm_box = scene.add_entity(
        morph=gs.morphs.Box(
            lower=(-0.35, -0.1, 0.1),
            upper=(-0.15, 0.1, 0.2),
        ),
        material=gs.materials.MPM.Muscle(
            E=5e4,
            nu=0.3,
            rho=1000.0,
            sampler="regular",
            n_groups=2,
        ),
    )
    fem_box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.3, 0.0, 0.3),
        ),
        material=gs.materials.FEM.Muscle(
            E=5e4,
            nu=0.3,
            model="linear_corotated" if use_implicit_solver else "linear",
            n_groups=2,
        ),
    )
    scene.build(n_envs=2)
    # One muscle group on each side of each box
    mpm_muscle_group = (mpm_box.init_particles[:, 0] > -0.25).astype(gs.np_int)
    mpm_box.set_muscle(muscle_group=mpm_muscle_group)
    elems_centroid = tensor_to_array(fem_box.init_positions)[fem_box.elems].mean(axis=1)
    fem_box.set_muscle(muscle_group=(elems_centroid[:, 0] > 0.3).astype(gs.np_int))
    boxes = (mpm_box, fem_box)

    def rollout(actus, vels):
        scene.reset()
        for box, vel, actu in zip(boxes, vels, actus):
            box.set_velocity(vel)
            box.set_actuation(actu[0])
        scene.step()
        for box, actu in zip(boxes, actus):
            box.set_actuation(actu[1])
        scene.step()
        scene.step()
        for box, actu in zip(boxes, actus):
            box.set_actuation(actu[2])
        scene.step()
        # The loss of each box, which alone depends on its inputs since the boxes are uncoupled. The goal of the FEM box
        # keeps the gradient of each of its inputs clear of the noise of the finite differences under both solvers.
        goals = ((-0.15, -0.05, 0.0), (0.35, -0.05, 0.0))
        boxes_pos = (mpm_box.get_particles_pos(), fem_box.get_verts_pos())
        return tuple(
            ((box_pos - torch.tensor(goal, dtype=gs.tc_float, device=gs.device)) ** 2).sum()
            for box_pos, goal in zip(boxes_pos, goals)
        )

    # Actuations of each box (MPM, FEM) at steps 0, 1 and 3, then their initial velocities
    actus = np.array([[[0.5, 0.2], [0.1, 0.4], [0.3, 0.6]], [[0.4, 0.1], [0.2, 0.5], [0.6, 0.3]]])
    vels = np.array([[0.1, -0.2, 0.3], [-0.2, 0.1, 0.2]])
    # Every substep of a step reads the actuation set last
    with torch.no_grad():
        rollout(actus, vels)
    assert_allclose(mpm_box.get_particles_actu(), actus[0, 2][mpm_muscle_group], tol=gs.EPS)

    # A particle given several times takes the value of its last occurrence, which alone gets a gradient, whether the
    # particles are given once for every environment or row by row, and whether they count from the start or the end
    for particles_idx_local in ([0, 0], [[0, 0], [1, 1]], [mpm_box.n_particles - 1, -1]):
        scene.reset()
        vels_repeated = torch.tensor(
            [[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]] * 2, dtype=gs.tc_float, device=gs.device, requires_grad=True
        )
        mpm_box.set_particles_vel(vels_repeated, particles_idx_local=particles_idx_local)
        # Each environment reads the particle of the last occurrence in its own row
        particles_idx_last = torch.tensor(particles_idx_local).expand(2, 2)[:, 1].tolist()
        # Indexing with tensors has no deterministic backward on Metal
        vel = torch.stack([envs_vel[i] for envs_vel, i in zip(mpm_box.get_particles_vel(), particles_idx_last)])
        assert_allclose(vel, vels_repeated[:, 1], tol=gs.EPS)
        (vels_grad,) = torch.autograd.grad(vel.sum(), vels_repeated)
        assert_allclose(vels_grad[:, 0], 0.0, tol=gs.EPS)
        assert_allclose(vels_grad[:, 1], 1.0, tol=gs.EPS)

    actus_ana = torch.tensor(actus, dtype=gs.tc_float, device=gs.device, requires_grad=True)
    vels_ana = torch.tensor(vels, dtype=gs.tc_float, device=gs.device, requires_grad=True)
    sum(rollout(actus_ana, vels_ana)).backward()
    # The gradients of the FEM box scale with its loss, however small
    actus_scaled_grad, vels_scaled_grad = torch.autograd.grad(
        2.0**-20 * sum(rollout(actus_ana, vels_ana)), (actus_ana, vels_ana)
    )
    assert_allclose(2.0**20 * actus_scaled_grad[1], actus_ana.grad[1], tol=gs.EPS)
    assert_allclose(2.0**20 * vels_scaled_grad[1], vels_ana.grad[1], tol=gs.EPS)

    # fp32 needs a large step to clear the state-noise floor. fp64 needs a small step to bound truncation error. The
    # finite difference of the inputs of a box reads the loss of that box alone, clear of the rounding of the other.
    eps = 1e-5 if precision == "64" else 1e-2
    inputs = (actus, vels)
    inputs_fd_grad = (np.zeros_like(actus), np.zeros_like(vels))
    with torch.no_grad():
        for i_input, (value, fd_grad) in enumerate(zip(inputs, inputs_fd_grad)):
            for idx in np.ndindex(value.shape):
                losses = []
                for sign in (+1, -1):
                    perturbed_inputs = list(inputs)
                    perturbed_inputs[i_input] = value.copy()
                    perturbed_inputs[i_input][idx] += sign * eps
                    losses.append(float(rollout(*perturbed_inputs)[idx[0]]))
                fd_grad[idx] = (losses[0] - losses[1]) / (2.0 * eps)
            assert (np.abs(fd_grad) > 1e-3).all()
    # Implicit MPM fp64 finite differences carry ~1e-6 Newton stopping-tolerance jitter across perturbed rollouts
    tol = 5e-6 if (precision == "64" and use_implicit_solver) else (5e-10 if precision == "64" else 2e-4)
    assert_allclose(actus_ana.grad, inputs_fd_grad[0], tol=tol)
    assert_allclose(vels_ana.grad, inputs_fd_grad[1], tol=tol)


@pytest.mark.required
@pytest.mark.parametrize("use_implicit_solver", [False, True])
# Skip adjoint check on kernel_mpm_grid_update (piecewise per-cell rigid-MPM collision), kernel_svd (approximate
# SVD backward near repeated singular values at F = I), and kernel_sort_particles (implicit Newton stopping tolerance
# and atomic reductions exceed adjoint_check's 2e-7 4th-order FD stencil floor).
@pytest.mark.no_adjoint_check("kernel_mpm_grid_update", "kernel_svd", "kernel_sort_particles")
def test_coupling_wrench_grad(use_implicit_solver, precision, show_viewer):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=4e-3,
            substeps=2 if use_implicit_solver else 4,
            gravity=(0.0, 0.0, 0.0),
            requires_grad=True,
        ),
        mpm_options=gs.options.MPMOptions(
            grid_density=16,
            lower_bound=(-0.5, -0.5, -0.5),
            upper_bound=(0.5, 0.5, 0.5),
            use_implicit_solver=use_implicit_solver,
            newton_velocity_tol=1e-8 if precision == "64" else 1e-4,
            pcg_threshold=1e-16 if precision == "64" else 1e-6,
        ),
        # The collisions of the FEM solver carry no gradient (see 'LegacyCoupler.is_differentiable')
        coupler_options=gs.options.LegacyCouplerOptions(
            rigid_fem=False,
            fem_mpm=False,
        ),
        fem_options=gs.options.FEMOptions(
            use_implicit_solver=use_implicit_solver,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.6, -0.6, 0.4),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    block = scene.add_entity(
        morph=gs.morphs.Box(
            lower=(-0.2, -0.05, -0.05),
            upper=(-0.03 if use_implicit_solver else -0.05, 0.05, 0.05),
        ),
        material=gs.materials.MPM.Elastic(
            E=5e4,
        ),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.08, 0.08, 0.08),
            pos=(0.0, 0.01, 0.0),
        ),
    )
    fem_block = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.05, 0.05),
            pos=(0.15, 0.0, 0.0),
        ),
        material=gs.materials.FEM.Elastic(
            E=5e4,
        ),
    )
    scene.build(n_envs=2)
    # The trailing end of the block follows the box through springs, so the gradient also flows from the box pose to it
    block.set_particle_constraints(
        block.get_particles_in_bbox((-0.2, -0.05, -0.05), (-0.15, 0.05, 0.05)), box.links[0].idx, stiffness=10.0
    )
    # The FEM block follows the box too, its near end held at the box and its far end pulled toward it by springs
    fem_verts_x = tensor_to_array(fem_block.init_positions)[:, 0]
    fem_block.set_vertex_constraints(np.nonzero(fem_verts_x < 0.1 + gs.EPS)[0], link=box.links[0])
    fem_block.set_vertex_constraints(
        np.nonzero(fem_verts_x > 0.2 - gs.EPS)[0], link=box.links[0], is_soft_constraint=True, stiffness=100.0
    )

    def rollout(vel):
        scene.reset()
        block.set_velocity((0.8 if use_implicit_solver else 0.5, 0.0, 0.0))
        box.set_dofs_velocity(vel)
        for _ in range(6 if use_implicit_solver else 20):
            scene.step()
        box_loss = (box.get_pos() ** 2).sum() + (box.get_quat()[..., 1:] ** 2).sum()
        return box_loss, (fem_block.get_verts_pos() ** 2).sum()

    # Implicit MPM fp64 finite differences carry ~1e-9 Newton stopping-tolerance jitter across perturbed rollouts
    tol = 5e-9 if (precision == "64" and use_implicit_solver) else (2e-10 if precision == "64" else 1e-4)
    # In single precision, the implicit solve rounds the displacement of each substep against the positions, which
    # makes its finite differences noisy, while its analytic gradient matches double precision.
    fem_tol = (
        5e-9
        if (precision == "64" and use_implicit_solver)
        else (2e-10 if precision == "64" else (1e-3 if use_implicit_solver else 5e-4))
    )
    vel = np.tile([0.1, 0.2, -0.1, 0.5, -0.3, 0.4], (2, 1))
    vel_ana = torch.tensor(vel, dtype=gs.tc_float, device=gs.device, requires_grad=True)
    box_loss, _ = rollout(vel_ana)
    # The block pushes the box, which would otherwise keep its velocity
    assert (box.get_dofs_velocity()[..., 0] > vel_ana[..., 0] + 5e-3).all()
    box_loss.backward()
    (fem_grad,) = torch.autograd.grad(rollout(vel_ana)[1], vel_ana)
    # The finite differences run on the same scene without gradients, which simulates the same physics. A rollout after
    # a reset starts free of the coupling wrench the previous one left.
    eps = 1e-6 if precision == "64" else 1e-2
    fd_grad = np.zeros((2, *vel.shape))
    with torch.no_grad():
        for i, j in np.ndindex(vel.shape):
            losses = []
            for sign in (+1, -1):
                perturbed = vel.copy()
                perturbed[i, j] += sign * eps
                losses.append([float(loss) for loss in rollout(perturbed)])
            fd_grad[:, i, j] = (np.array(losses[0]) - np.array(losses[1])) / (2.0 * eps)
    (grad_rerun,) = torch.autograd.grad(rollout(vel_ana)[0], vel_ana)
    # Multi-threaded atomic reductions in implicit MPM introduce ~1e-12 (fp64) / ~1e-6 (fp32) rerun rounding
    rerun_tol = 1e-10 if (use_implicit_solver and precision == "64") else (1e-5 if use_implicit_solver else gs.EPS)
    assert_allclose(grad_rerun, vel_ana.grad, tol=rerun_tol)
    assert_allclose(vel_ana.grad, fd_grad[0], tol=tol)
    assert_allclose(fem_grad, fd_grad[1], tol=fem_tol)


@pytest.mark.required
# Skip adjoint check on kernel_sort_particles (implicit Newton stopping tolerance and multi-threaded atomic reductions
# exceed adjoint_check's 2e-7 4th-order FD stencil floor; end-to-end central FD is checked below).
@pytest.mark.no_adjoint_check("kernel_sort_particles")
def test_implicit_mpm_materials_and_contacts_grad(precision, show_viewer):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=4e-3,
            substeps=2,
            requires_grad=True,
        ),
        mpm_options=gs.options.MPMOptions(
            grid_density=16,
            lower_bound=(-0.6, -0.6, -0.25),
            upper_bound=(1.0, 0.8, 0.5),
            use_implicit_solver=True,
            newton_velocity_tol=1e-9 if precision == "64" else 1e-4,
            pcg_threshold=1e-16 if precision == "64" else 1e-6,
            liquid_smoothing_velocity=1e-2,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.9, -1.1, 0.6),
            camera_lookat=(0.1, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    scene.add_force_field(
        gs.force_fields.Constant(
            direction=(1.0, 0.0, 0.0),
            strength=2.0,
        )
    )
    scene.add_entity(gs.morphs.Plane())

    # Space the 6 blocks by > 3 * dx (0.1875) so each block sits on disjoint grid nodes for clean per-entity FD
    materials = (
        (
            gs.materials.MPM.Elastic(
                E=5e4,
                nu=0.3,
                model="neohooken",
            ),
            (-0.38, -0.38, 0.02),
        ),
        (
            gs.materials.MPM.ElastoPlastic(
                E=5e4,
                nu=0.3,
                von_mises_yield_stress=5e2,
            ),
            (-0.02, -0.38, 0.02),
        ),
        (
            gs.materials.MPM.ElastoPlastic(
                E=5e4,
                nu=0.3,
                use_von_mises=False,
                yield_lower=1e-3,
                yield_higher=1e-3,
            ),
            (0.34, -0.38, 0.02),
        ),
        (
            gs.materials.MPM.Snow(
                E=5e4,
                nu=0.3,
                yield_lower=1e-3,
                yield_higher=1e-3,
            ),
            (-0.38, 0.14, 0.02),
        ),
        (
            gs.materials.MPM.Sand(
                E=5e4,
                nu=0.3,
                friction_angle=30.0,
            ),
            (-0.02, 0.14, 0.01),
        ),
        (
            gs.materials.MPM.Liquid(
                E=5e4,
                nu=0.3,
                viscous=True,
            ),
            (0.34, 0.14, 0.02),
        ),
    )
    mpm_entities = [
        scene.add_entity(
            morph=gs.morphs.Box(
                lower=lo,
                upper=tuple(c + 0.12 for c in lo),
            ),
            material=mat,
        )
        for mat, lo in materials
    ]
    # Movable rigid box resting on the plane and pushed by the viscous liquid block
    box = scene.add_entity(
        gs.morphs.Box(
            pos=(0.48, 0.20, 0.04),
            size=(0.08, 0.08, 0.08),
        )
    )
    scene.build(n_envs=2)

    # Initial velocities driving Neo-Hookean into walls/floor, von Mises / clamp / snow / sand into yield, and liquid
    # into the rigid box resting on the floor
    init_vels = np.array(
        [
            [-1.5, -1.5, -0.5],
            [0.6, -0.8, -1.2],
            [-0.5, 0.7, -1.1],
            [0.6, 0.5, -1.1],
            [-0.5, 0.4, -1.0],
            [1.0, 0.0, -0.8],
        ]
    )
    box_vel = np.array([-0.1, 0.2, -0.1, 0.3, -0.2, 0.4])
    goal = torch.tensor([0.2, -0.2, 0.0], dtype=gs.tc_float, device=gs.device)

    def rollout(vels, rvel):
        scene.reset()
        for entity, vel in zip(mpm_entities, vels):
            entity.set_velocity(vel)
        box.set_dofs_velocity(rvel)
        for _ in range(3):
            scene.step()
        mpm_losses = [((entity.get_particles_pos() - goal) ** 2).sum() for entity in mpm_entities]
        box_loss = (box.get_pos() ** 2).sum() + (box.get_quat()[..., 1:] ** 2).sum()
        return mpm_losses, box_loss

    vels_ana = torch.tensor(init_vels, dtype=gs.tc_float, device=gs.device, requires_grad=True)
    rvel_ana = torch.tensor(box_vel, dtype=gs.tc_float, device=gs.device, requires_grad=True)
    mpm_losses, box_loss = rollout(vels_ana, rvel_ana)
    # The viscous liquid pushes the rigid box along +x despite its initial -x velocity
    assert (box.get_dofs_velocity()[..., 0] > rvel_ana[..., 0] + 1e-2).all()
    (sum(mpm_losses) + box_loss).backward()

    eps = 1e-5 if precision == "64" else 1e-2
    fd_vels = np.zeros_like(init_vels)
    fd_rvel = np.zeros_like(box_vel)
    with torch.no_grad():
        for i, j in np.ndindex(init_vels.shape):
            v_p = init_vels.copy()
            v_m = init_vels.copy()
            v_p[i, j] += eps
            v_m[i, j] -= eps
            mpm_p, box_p = rollout(v_p, box_vel)
            mpm_m, box_m = rollout(v_m, box_vel)
            loss_p = float(mpm_p[i] + (box_p if i == 5 else 0.0))
            loss_m = float(mpm_m[i] + (box_m if i == 5 else 0.0))
            fd_vels[i, j] = (loss_p - loss_m) / (2.0 * eps)
        for j in range(box_vel.shape[0]):
            r_p = box_vel.copy()
            r_m = box_vel.copy()
            r_p[j] += eps
            r_m[j] -= eps
            mpm_p, box_p = rollout(init_vels, r_p)
            mpm_m, box_m = rollout(init_vels, r_m)
            fd_rvel[j] = (float(mpm_p[5] + box_p) - float(mpm_m[5] + box_m)) / (2.0 * eps)

    assert (np.abs(fd_vels) > 1e-3).all()
    assert (np.abs(fd_rvel[:3]) > 1e-3).all()
    # Multi-material Newton stopping jitter (~1e-6 fp64) and fp32 eps=1e-2 FD truncation (~1e-3 fp32)
    tol = 1e-5 if precision == "64" else 5e-3
    assert_allclose(vels_ana.grad, fd_vels, tol=tol)
    assert_allclose(rvel_ana.grad, fd_rvel, tol=tol)
