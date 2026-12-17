import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch
import trimesh

import genesis as gs
from genesis.utils import set_random_seed
from genesis.utils.geom import R_to_quat
from genesis.utils.misc import qd_to_numpy, qd_to_torch, qd_zero_grad, tensor_to_array

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.parametrize(
    "shape, backend",
    [
        pytest.param("ground_box", gs.cpu, marks=pytest.mark.required),
        pytest.param("ground_box", gs.gpu, marks=pytest.mark.required),
        pytest.param("box", gs.cpu, marks=pytest.mark.required),
        pytest.param("box", gs.gpu, marks=pytest.mark.required),
        ("sphere", gs.cpu),
        pytest.param("sphere", gs.gpu, marks=pytest.mark.required),
        ("capsule", gs.cpu),
        pytest.param("capsule", gs.gpu, marks=pytest.mark.required),
    ],
)
# Skip adjoint check on kernel_detection alone: broadphase AABB gating on links.pos, contact-slot swapping on flat
# multi-contact, and iterative GJK/EPA vs fixed witness differentiation are non-smooth under per-entry FD.
@pytest.mark.no_adjoint_check("kernel_detection")
def test_contact_per_step_force_grad(shape, precision, show_viewer):
    def _build_contact_scene(shape, *, requires_grad, show_viewer=False):
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                substeps=2,
                requires_grad=requires_grad,
            ),
            rigid_options=gs.options.RigidOptions(
                # A softer constraint keeps the box pressed into the ground box at a depth its rocking cannot undo
                constraint_timeconst=0.02,
                # A non-neutral impratio makes the regularized cone coefficient observable to finite differences
                impratio=2.0,
            ),
            vis_options=gs.options.VisOptions(
                debug=True,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(1.2, -1.2, 0.8),
                camera_lookat=(0.0, 0.0, 0.2),
            ),
            show_viewer=show_viewer,
        )
        # Every entity starts at rest on a support of top z = 0: box / sphere half extent 0.2, upright capsule radius
        # 0.1 + half length 0.2 = 0.3, lying capsule radius 0.1. The box on the ground box is tilted and pressed into it:
        # resting flat, its contact between parallel faces would have no defined position, and the slightest rocking
        # would change the contact set.
        if shape == "ground_box":
            # A box and a sphere on a ground box, and beside it two capsules each lying on a fixed capsule along it,
            # which multi-contact touches at both ends. The fixed capsules point opposite ways.
            ground = scene.add_entity(
                gs.morphs.Box(
                    size=(2.0, 2.0, 0.2),
                    pos=(0.0, 0.0, -0.1),
                    fixed=True,
                ),
            )
            for y, pitch in ((0.0, 90.0), (0.5, -90.0)):
                scene.add_entity(
                    gs.morphs.Capsule(
                        pos=(1.5, y, -0.1),
                        euler=(0.0, pitch, 0.0),
                        height=0.4,
                        radius=0.1,
                        fixed=True,
                    ),
                )
            entities = (
                scene.add_entity(
                    gs.morphs.Box(
                        size=(0.4, 0.4, 0.4),
                        pos=(-0.5, 0.0, 0.198),
                        euler=(1.0, 1.0, 0.0),
                    ),
                ),
                scene.add_entity(
                    gs.morphs.Sphere(
                        radius=0.2,
                        pos=(0.6, 0.0, 0.2),
                    ),
                ),
                *(
                    scene.add_entity(
                        gs.morphs.Capsule(
                            pos=(1.5, y, 0.1),
                            euler=(0.0, 90.0, 0.0),
                            height=0.4,
                            radius=0.1,
                        ),
                    )
                    for y in (0.0, 0.5)
                ),
            )
        else:
            ground = scene.add_entity(gs.morphs.Plane())
            match shape:
                case "box":
                    entity = scene.add_entity(
                        gs.morphs.Box(
                            size=(0.4, 0.4, 0.4),
                            pos=(0.0, 0.0, 0.2),
                        ),
                    )
                case "sphere":
                    entity = scene.add_entity(
                        gs.morphs.Sphere(
                            radius=0.2,
                            pos=(0.0, 0.0, 0.2),
                        ),
                    )
                case "capsule":
                    entity = scene.add_entity(
                        gs.morphs.Capsule(
                            pos=(0.0, 0.0, 0.3),
                            height=0.4,
                            radius=0.1,
                        ),
                    )
                case _:
                    raise ValueError(shape)
            entities = (entity,)
        scene.build(n_envs=0)
        return scene, entities, ground

    def _n_contacts(entities):
        # The entities never touch each other, so that each contact involves a single one of them. Each entity stays in
        # contact with its support, at points on its own surface.
        n_contacts = 0
        for entity in entities:
            contacts = entity.get_contacts()
            aabb = entity.get_AABB()
            assert len(contacts["geom_a"]) > 0
            assert ((aabb[0] - 1e-3 < contacts["position"]) & (contacts["position"] < aabb[1] + 1e-3)).all()
            n_contacts += len(contacts["geom_a"])
        return n_contacts

    def _losses(scene, entities):
        # Each entity measures its position from the vertical axis it starts on, which gives every loss term the
        # magnitude of a single entity at the origin, whose finite differences resolve its small gradient in fp32
        return [
            ((entity.get_qpos()[:3] - entity.get_qpos().new_tensor((*entity.morph.pos[:2], 0.0))) ** 2).sum()
            for entity in entities
        ]

    n_settle = 20
    n_steps = 2
    eps = 1e-2
    # Contact force gradients are tiny (stiff contact barely moves): at fp32 the FD reference is mostly the rounding
    # of the loss, a few steps of ulp(loss) / (2 * eps), so the absolute tolerance carries the check; at fp64 the
    # relative tolerance does and the absolute one only guards the degenerate-FD case.
    fd_rtol = 1e-6 if precision == "64" else 2e-3
    fd_atol = 1e-14 if precision == "64" else 2e-6
    # The small tangential preload keeps the contact manifold away from a gain / loss transition, which the
    # tangential finite-difference perturbation would otherwise cross (the in-test contact-count guard trips).
    base_force = np.array([0.5, 0.0, -8.0, 0.0, 0.0, 0.0])

    @torch.no_grad()
    def settle(scene, entities):
        # Settling under the same base force as the grad window keeps the contact manifold in its loaded
        # configuration throughout, so the in-window contact-count guards hold.
        for _ in range(n_settle):
            for entity in entities:
                entity.control_dofs_force(base_force)
            scene.step()
            _n_contacts(entities)

    scene_ana, entities_ana, ground_ana = _build_contact_scene(shape, requires_grad=True, show_viewer=show_viewer)
    init_force = np.broadcast_to(base_force, (n_steps, len(entities_ana), 6)).copy()
    scene_ana.reset()
    settle(scene_ana, entities_ana)
    # Each entity comes to rest vertically on its support, which a contact dropped for a single substep would set
    # bouncing again
    for entity in entities_ana:
        assert_allclose(entity.get_dofs_velocity()[2], 0.0, atol=5e-4)
    nc = _n_contacts(entities_ana)
    if shape == "ground_box":
        for entity in entities_ana[2:]:
            n_contacts_capsule = _n_contacts((entity,))
            assert n_contacts_capsule > 1, "setup error: multi-contact found no perturbed contact between the capsules"
    # The fixed ground box is set back at its height through a tensor tracking gradients, which reaches the contact
    # through the poses of its fixed geoms
    ground_pos = torch.tensor((0.0, 0.0, -0.1), dtype=gs.tc_float, device=gs.device, requires_grad=True)
    if shape == "ground_box":
        ground_ana.set_pos(ground_pos, relative=False)
    forces = torch.tensor(init_force, dtype=gs.tc_float, device=gs.device, requires_grad=True)
    for t in range(n_steps):
        for i_e, entity in enumerate(entities_ana):
            entity.control_dofs_force(forces[t, i_e])
        scene_ana.step()
        assert _n_contacts(entities_ana) == nc, "contact set changed during grad window - FD invalid"
    scene_ana.backward(sum(_losses(scene_ana, entities_ana)))
    ana = forces.grad
    # A capsule has the same shape whichever way its axis points, so that both capsules lying on the fixed capsules
    # respond to their forces alike. In fp32, their gradients differ by the rounding of the backward pass, which scales
    # with their largest component.
    if shape == "ground_box":
        grad_scale = tensor_to_array(ana[:, 2:].abs().max())
        assert_allclose(ana[:, 2], ana[:, 3], atol=2e-20 if precision == "64" else 1e-4 * grad_scale)

    # The FD reference must also run in diff mode: differentiable scenes route contacts through diff_gjk, whose
    # contact set and forces differ slightly from the production narrowphase, so a production-mode reference would
    # measure that forward gap instead of the gradient.
    scene_fd, entities_fd, ground_fd = _build_contact_scene(shape, requires_grad=True)

    # The finite differences need no autograd graph of the rollout, so it is left unrecorded
    @torch.no_grad()
    def loss_at(perturbed, ground_height=-0.1):
        scene_fd.reset()
        settle(scene_fd, entities_fd)
        if shape == "ground_box":
            ground_fd.set_pos((0.0, 0.0, ground_height), relative=False)
        for t in range(n_steps):
            for i_e, entity in enumerate(entities_fd):
                entity.control_dofs_force(perturbed[t, i_e])
            scene_fd.step()
            assert _n_contacts(entities_fd) == nc, "contact set changed under FD perturbation"
        return np.array([float(loss.detach()) for loss in _losses(scene_fd, entities_fd)])

    # Both the normal (z) and a tangential (x) force component: the tangential adjoint flows through the friction
    # rows and their contact-frame chains, which the normal component alone leaves untested.
    # The second capsule lying on a fixed capsule is checked against the first one above
    n_entities_fd = len(entities_fd) - 1 if shape == "ground_box" else len(entities_fd)
    for t in range(n_steps):
        for i_e in range(n_entities_fd):
            for i_d in (2, 0):
                plus = init_force.copy()
                plus[t, i_e, i_d] += eps
                minus = init_force.copy()
                minus[t, i_e, i_d] -= eps
                # The entities never touch each other, so that the force of an entity moves its own loss alone, whose
                # finite difference leaves out the rounding of the other loss terms
                fd = (loss_at(plus)[i_e] - loss_at(minus)[i_e]) / (2 * eps)
                assert_allclose(
                    ana[t, i_e, i_d],
                    fd,
                    rtol=fd_rtol,
                    atol=fd_atol,
                    err_msg=f"contact force.grad mismatch at t={t} entity={i_e} dof={i_d}",
                )
    # The box-box manifold gains or loses a contact within 1e-5 of ground height, a step fp32 finite differences cannot
    # go below
    if shape == "ground_box" and precision == "64":
        eps_height = 1e-6
        fd = (loss_at(init_force, -0.1 + eps_height).sum() - loss_at(init_force, -0.1 - eps_height).sum()) / (
            2 * eps_height
        )
        assert_allclose(ground_pos.grad[2], fd, rtol=fd_rtol, atol=fd_atol, err_msg="ground height grad mismatch")


@pytest.mark.required
@pytest.mark.precision("32")
def test_contact_no_tunneling_forward(show_viewer, asset_tmp_path):
    # Differentiable contact detection must route convex-convex pairs through the monolithic diff_gjk path so
    # stacked boxes keep colliding under requires_grad. Observable: each top box stays on its support and comes to
    # rest instead of tunneling. The finely tessellated ball yields small faces of the Minkowski difference, which
    # must stay valid contacts in single precision.
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            requires_grad=True,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, -2.0, 1.2),
            camera_lookat=(0.0, 0.0, 0.4),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    tops = []
    for x in (0.8, -0.8):
        scene.add_entity(
            gs.morphs.Box(
                size=(0.6, 0.6, 0.4),
                pos=(x, 0.0, 0.2),
                fixed=True,
            ),
        )
        tops.append(
            scene.add_entity(
                gs.morphs.Box(
                    size=(0.4, 0.4, 0.4),
                    pos=(x, 0.0, 0.6),
                ),
            )
        )
    ball_path = str(asset_tmp_path / "contact_no_tunneling_ball.obj")
    trimesh.creation.icosphere(subdivisions=4, radius=0.04).export(ball_path, file_type="obj")
    scene.add_entity(
        gs.morphs.Mesh(
            file=ball_path,
            pos=(0.0, 0.0, 0.04),
            fixed=True,
        ),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.01, 0.01, 0.01),
            pos=(0.0, 0.0, 0.085),
        ),
    )
    scene.build()

    for _ in range(20):
        scene.step()

    for top, x in zip(tops, (0.8, -0.8)):
        assert_allclose(top.get_pos(), (x, 0.0, 0.6), atol=2e-4)
        assert_allclose(top.get_dofs_velocity(), 0.0, atol=0.05)
    assert_allclose(box.get_pos(), (0.0, 0.0, 0.085), atol=5e-4)
    assert_allclose(box.get_dofs_velocity(), 0.0, atol=0.05)


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.debug(False)
def test_contact_detection_jacobian():
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            requires_grad=True,
        ),
        show_viewer=False,
    )
    box_size = 0.25
    vec_one = np.array([1.0, 1.0, 1.0])
    box_pos_offset = (0.0, 0.0, 0.0) + 0.5 * box_size * vec_one
    box0 = scene.add_entity(
        gs.morphs.Box(
            size=box_size * vec_one,
            pos=box_pos_offset,
        ),
    )
    box1 = scene.add_entity(
        gs.morphs.Box(
            size=box_size * vec_one,
            pos=box_pos_offset + 0.8 * box_size * np.array([0, 0, 1]),
        ),
    )
    # Overlapping pairs of analytic detection, placed apart from each other and from the boxes: sphere-sphere,
    # sphere-box against an edge of the box, sphere-capsule, crossing capsules and side-by-side capsules, which
    # multi-contact touches at both ends, all off-axis.
    sphere0 = scene.add_entity(
        gs.morphs.Sphere(
            radius=0.2,
            pos=(2.0, 0.0, 0.2),
        ),
    )
    sphere1 = scene.add_entity(
        gs.morphs.Sphere(
            radius=0.15,
            pos=(2.02, 0.01, 0.46),
        ),
    )
    box2 = scene.add_entity(
        gs.morphs.Box(
            size=(0.4, 0.4, 0.4),
            pos=(4.0, 0.0, 0.0),
            euler=(5.0, 10.0, 15.0),
        ),
    )
    sphere2 = scene.add_entity(
        gs.morphs.Sphere(
            radius=0.2,
            pos=(4.3, 0.03, 0.3),
        ),
    )
    capsule0 = scene.add_entity(
        gs.morphs.Capsule(
            pos=(6.0, 0.0, 0.0),
            euler=(80.0, 10.0, 0.0),
            height=0.4,
            radius=0.1,
        ),
    )
    sphere3 = scene.add_entity(
        gs.morphs.Sphere(
            radius=0.15,
            pos=(6.03, 0.05, 0.22),
        ),
    )
    capsule1 = scene.add_entity(
        gs.morphs.Capsule(
            pos=(8.0, 0.0, 0.0),
            euler=(90.0, 0.0, 0.0),
            height=0.4,
            radius=0.1,
        ),
    )
    capsule2 = scene.add_entity(
        gs.morphs.Capsule(
            pos=(8.02, 0.03, 0.17),
            euler=(0.0, 80.0, 20.0),
            height=0.4,
            radius=0.1,
        ),
    )
    capsule3 = scene.add_entity(
        gs.morphs.Capsule(
            pos=(10.0, 0.0, 0.0),
            euler=(0.0, 90.0, 0.0),
            height=0.4,
            radius=0.1,
        ),
    )
    capsule4 = scene.add_entity(
        gs.morphs.Capsule(
            pos=(10.01, 0.02, 0.19),
            euler=(0.0, 89.9, 0.1),
            height=0.4,
            radius=0.1,
        ),
    )
    # A capsule lying on a plane below the other entities with one end lifted, where multi-contact adds a contact that
    # it slides to zero depth
    plane = scene.add_entity(
        gs.morphs.Plane(
            pos=(0.0, 0.0, -5.0),
        ),
    )
    capsule5 = scene.add_entity(
        gs.morphs.Capsule(
            pos=(12.0, 0.0, -4.9002),
            euler=(0.0, 89.8, 0.0),
            height=0.4,
            radius=0.1,
        ),
    )
    # A box and a capsule pressed flat into the plane so every multi-contact point keeps positive depth
    box3 = scene.add_entity(
        gs.morphs.Box(
            size=(0.3, 0.3, 0.3),
            pos=(0.0, -2.0, -4.86),
            euler=(0.2, 0.1, 10.0),
        ),
    )
    capsule7 = scene.add_entity(
        gs.morphs.Capsule(
            pos=(2.0, -2.0, -4.902),
            euler=(0.0, 89.8, 0.0),
            height=0.4,
            radius=0.1,
        ),
    )
    # A larger sphere deeply overlapping a capsule's round cap so the contact midpoint projects inside the axis segment
    capsule6 = scene.add_entity(
        gs.morphs.Capsule(
            pos=(0.0, 2.0, 0.0),
            height=0.4,
            radius=0.1,
        ),
    )
    sphere4 = scene.add_entity(
        gs.morphs.Sphere(
            radius=0.3,
            pos=(0.02, 2.01, 0.35),
        ),
    )
    scene.build()
    collider = scene.rigid_solver.collider

    box1.set_quat(R_to_quat(gs.euler_to_R([np.deg2rad(3.0), np.deg2rad(3.0), np.deg2rad(3.0)])))
    entities = (
        box0,
        box1,
        sphere0,
        sphere1,
        box2,
        sphere2,
        capsule0,
        sphere3,
        capsule1,
        capsule2,
        capsule3,
        capsule4,
        plane,
        capsule5,
        box3,
        capsule7,
        capsule6,
        sphere4,
    )
    entities_init_pos = [entity.get_pos().clone() for entity in entities]
    entities_init_quat = [entity.get_quat().clone() for entity in entities]

    collider.detection()
    contacts = collider.get_contacts(as_tensor=True, to_torch=True, keep_batch_dim=True)
    geoms_pair = [frozenset(pair) for pair in zip(contacts["geom_a"][0].tolist(), contacts["geom_b"][0].tolist())]
    for entity_a, entity_b, n_contacts_min in (
        (sphere0, sphere1, 1),
        (box2, sphere2, 1),
        (capsule0, sphere3, 1),
        (capsule1, capsule2, 1),
        (capsule3, capsule4, 2),
        (plane, capsule5, 2),
        (plane, box3, 4),
        (plane, capsule7, 2),
        (capsule6, sphere4, 1),
    ):
        assert geoms_pair.count(frozenset((entity_a.geoms[0].idx, entity_b.geoms[0].idx))) >= n_contacts_min

    # Verify the moved-to-patch-edge contact on capsule5 has zero depth alongside a penetrating one, while box3 and
    # capsule7 keep strictly positive depth on every contact
    for entity_b, has_zero_depth in ((capsule5, True), (box3, False), (capsule7, False)):
        pair_key = frozenset((plane.geoms[0].idx, entity_b.geoms[0].idx))
        pair_penetrations = contacts["penetration"][0, [i_c for i_c, pair in enumerate(geoms_pair) if pair == pair_key]]
        if has_zero_depth:
            assert_equal(pair_penetrations.min(), 0.0)
            assert pair_penetrations.max() > 0.0
        else:
            assert pair_penetrations.min() > 0.0

    # fp64 is required: in fp32 the finite differences of the contacts stay off by more than 1e-2 at every step size,
    # rounding dominating the small steps and contact changes the large ones
    trials = 100

    def directional_error(x_grad, x_type, is_position_loss, fd_eps):
        error_abs = 0.0
        scale = 0.0
        for _ in range(trials):
            rand_dx = torch.nn.functional.normalize(torch.randn_like(x_grad), dim=-1)
            dL = (rand_dx * x_grad).sum()
            losses = []
            for sign in (1, -1):
                for i_e, entity in enumerate(entities):
                    offset = sign * rand_dx[entity.geoms[0].idx, 0] * fd_eps
                    entity.set_pos(entities_init_pos[i_e] + offset if x_type == "pos" else entities_init_pos[i_e])
                    entity.set_quat(entities_init_quat[i_e] + offset if x_type == "quat" else entities_init_quat[i_e])
                scene.rigid_solver.detect_collision()
                c = collider.get_contacts(as_tensor=True, to_torch=True, keep_batch_dim=True)
                losses.append(
                    0.5 * c["position"].square().sum() + (c["normal"] * c["position"]).sum()
                    if is_position_loss
                    else ((c["normal"] * c["position"]).sum(dim=-1) * c["penetration"]).sum()
                )
            dL_fd = (losses[0] - losses[1]) / (2 * fd_eps)
            error_abs += (dL - dL_fd).abs()
            scale += max(dL.abs(), dL_fd.abs(), gs.EPS)
        return error_abs / scale

    # A contact slid to zero depth weighs nothing in the penetration-weighted loss and rotates fast along the edge of
    # the patch as the poses turn, so a second unweighted loss checks its position and normal with a smaller rotation step
    for is_position_loss, pos_fd_eps, quat_fd_eps, pos_atol, quat_atol in (
        (False, 1e-5, 1e-5, 5e-9, 5e-10),
        (True, 1e-5, 5e-7, 5e-10, 5e-7),
    ):
        for entity, init_pos, init_quat in zip(entities, entities_init_pos, entities_init_quat):
            entity.set_pos(init_pos)
            entity.set_quat(init_quat)
        scene.rigid_solver.detect_collision()
        contacts = collider.get_contacts(as_tensor=True, to_torch=True, keep_batch_dim=True)
        normal = contacts["normal"].requires_grad_()
        position = contacts["position"].requires_grad_()
        penetration = contacts["penetration"].requires_grad_()
        loss = (
            0.5 * position.square().sum() + (normal * position).sum()
            if is_position_loss
            else ((normal * position).sum(dim=-1) * penetration).sum()
        )
        normal_grad, position_grad, penetration_grad = torch.autograd.grad(
            loss, (normal, position, penetration), materialize_grads=True
        )

        qd_zero_grad((scene.rigid_solver.dyn_state.geoms.pos, scene.rigid_solver.dyn_state.geoms.quat))
        if gs.use_zerocopy.is_supported and gs.backend == gs.metal:
            torch.mps.synchronize()
        collider.backward(position_grad, normal_grad, penetration_grad)
        geoms_pos_grad = qd_to_torch(scene.rigid_solver.dyn_state.geoms.pos.grad)
        geoms_quat_grad = qd_to_torch(scene.rigid_solver.dyn_state.geoms.quat.grad)
        # Setting a quaternion normalizes it, so that the finite differences only see the gradient along the unit
        # sphere. The capsule detections rotate with a formula that assumes a unit quaternion, whose gradient has a
        # radial part.
        geoms_quat = qd_to_torch(scene.rigid_solver.dyn_state.geoms.quat)
        geoms_quat_grad = geoms_quat_grad - (geoms_quat_grad * geoms_quat).sum(dim=-1, keepdim=True) * geoms_quat

        assert_allclose(directional_error(geoms_pos_grad, "pos", is_position_loss, pos_fd_eps), 0.0, atol=pos_atol)
        assert_allclose(directional_error(geoms_quat_grad, "quat", is_position_loss, quat_fd_eps), 0.0, atol=quat_atol)

    # Coincident sphere centers and coincident parallel capsule segments: the forward falls back to an arbitrary
    # contact direction, and the backward must stay finite without dividing by zero distance.
    for entity, init_pos, init_quat in zip(entities, entities_init_pos, entities_init_quat):
        entity.set_pos(init_pos)
        entity.set_quat(init_quat)
    sphere1.set_pos(sphere0.get_pos())
    capsule4.set_pos(capsule3.get_pos())
    capsule4.set_quat(capsule3.get_quat())
    scene.rigid_solver.detect_collision()
    contacts = collider.get_contacts(as_tensor=True, to_torch=True, keep_batch_dim=True)
    assert torch.isfinite(contacts["normal"]).all()
    assert torch.isfinite(contacts["position"]).all()
    normal = contacts["normal"].requires_grad_()
    position = contacts["position"].requires_grad_()
    penetration = contacts["penetration"].requires_grad_()
    loss = ((normal * position).sum(dim=-1) * penetration).sum()
    normal_grad, position_grad, penetration_grad = torch.autograd.grad(loss, (normal, position, penetration))
    collider.backward(position_grad, normal_grad, penetration_grad)
    assert torch.isfinite(qd_to_torch(scene.rigid_solver.dyn_state.geoms.pos.grad)).all()


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.debug(False)
def test_constraint_solver_backward(monkeypatch):
    # Engine modules resolve gs dtypes at import time, which requires gs.init: import after initialization
    from genesis.engine.solvers.rigid.abd.island import kernel_build_islands
    from genesis.engine.solvers.rigid.abd.misc import FORWARD_STATUS
    from genesis.engine.solvers.rigid.constraint.solver import kernel_solve_init, solve_body
    from genesis.engine.solvers.rigid.rigid_solver import kernel_step_1

    # fp64 is required: the parameter-side inputs (aref, efc_D, jac, mass) move the loss by far less than its own
    # fp32 resolution at any usable step size, so their finite-difference deltas drown at fp32

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            requires_grad=True,
        ),
        rigid_options=gs.options.RigidOptions(
            constraint_solver=gs.constraint_solver.Newton,
        ),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane())
    scene.add_entity(
        gs.morphs.Box(
            size=(1, 1, 1),
            pos=(10, 10, 0.49),
        ),
    )
    # A settled stack of three boxes forms one island whose dof list the solver reorders, and a pair stacked at first
    # then set apart leaves the factor of their former coupling in place.
    for i_box in range(3):
        scene.add_entity(
            gs.morphs.Box(
                size=(1, 1, 1),
                pos=(-10, 10, 0.5 + 1.0 * i_box),
            ),
        )
    scene.add_entity(
        gs.morphs.Box(
            size=(1, 1, 1),
            pos=(10, -10, 0.5),
        ),
    )
    top_box = scene.add_entity(
        gs.morphs.Box(
            size=(1, 1, 1),
            pos=(10, -10, 1.5),
        ),
    )
    franka = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
        ),
    )
    scene.build()
    rigid_solver = scene.rigid_solver
    constraint_solver = rigid_solver.constraint_solver

    for _ in range(25):
        scene.step()
    top_box.set_pos((10, -14, 0.49))
    franka.set_qpos([-1.0124, 1.5559, 1.3662, -1.6878, -1.5799, 1.7757, 1.4602, 0.04, 0.04])

    def constraint_solver_resolve():
        kernel_solve_init(
            rigid_solver.dyn_state,
            rigid_solver.island_state,
            constraint_solver.constraint_state,
            rigid_solver.rigid_info,
            rigid_solver.rigid_config,
            keep_qacc=False,
            write_L=True,
        )
        solve_body(
            rigid_solver.dyn_state,
            rigid_solver.island_state,
            constraint_solver.constraint_state,
            rigid_solver.dyn_info,
            rigid_solver.rigid_info,
            rigid_solver.rigid_config,
            constraint_solver._n_iterations,
        )

    monkeypatch.setattr(constraint_solver, "resolve", constraint_solver_resolve)

    kernel_step_1(
        rigid_solver.dyn_state,
        rigid_solver.island_state,
        rigid_solver.dyn_info,
        rigid_solver.rigid_info,
        rigid_solver.rigid_config,
        substep_status=int(FORWARD_STATUS.FIXED_POSES_UPDATED),
    )
    constraint_solver.add_equality_constraints()
    rigid_solver.collider.detection()
    kernel_build_islands(
        rigid_solver.dyn_state,
        rigid_solver.island_state,
        rigid_solver.collider.collider_state,
        rigid_solver.dyn_info,
        rigid_solver.rigid_info,
        rigid_solver.rigid_config,
    )
    constraint_solver.add_inequality_constraints()
    constraint_solver.resolve()

    def compute_loss(input_mass, input_jac, input_aref, input_efc_D, input_force):
        rigid_solver.rigid_info.mass_mat.from_numpy(input_mass)
        constraint_solver.constraint_state.jac.from_numpy(input_jac)
        constraint_solver.constraint_state.aref.from_numpy(input_aref)
        constraint_solver.constraint_state.efc_D.from_numpy(input_efc_D)
        rigid_solver.dyn_state.dofs.qf_smooth.from_numpy(input_force)
        updated_acc_smooth = np.linalg.solve(input_mass[..., 0], input_force[..., 0])
        rigid_solver.dyn_state.dofs.acc_smooth.from_numpy(updated_acc_smooth[..., None])
        constraint_solver.resolve()
        # Collapse to a Python scalar right away: the reduction reads a zero-copy view of qacc, and a deferred
        # evaluation (MPS is lazy) would otherwise run only after the next call overwrites the buffer in place.
        return float(((qd_to_torch(constraint_solver.qacc) - target_qacc) ** 2).mean())

    init_input_mass = qd_to_numpy(rigid_solver.rigid_info.mass_mat, copy=True)
    init_input_jac = qd_to_numpy(constraint_solver.constraint_state.jac, copy=True)
    init_input_aref = qd_to_numpy(constraint_solver.constraint_state.aref, copy=True)
    init_input_efc_D = qd_to_numpy(constraint_solver.constraint_state.efc_D, copy=True)
    init_input_force = qd_to_numpy(rigid_solver.dyn_state.dofs.qf_smooth, copy=True)

    set_random_seed(0)
    init_output_qacc = qd_to_torch(constraint_solver.qacc)
    target_qacc = torch.from_numpy(np.random.randn(*init_output_qacc.shape)).to(device=gs.device)
    target_qacc = target_qacc * init_output_qacc.abs().mean()

    output_qacc = qd_to_torch(constraint_solver.qacc, copy=True).requires_grad_(True)
    loss = ((output_qacc - target_qacc) ** 2).mean()
    qacc_grad = tensor_to_array(torch.autograd.grad(loss, output_qacc)[0])
    constraint_solver.constraint_state.qacc_grad.from_numpy(qacc_grad)
    constraint_solver.backward()

    M_grad = qd_to_numpy(constraint_solver.constraint_state.M_grad)
    jac_grad = qd_to_numpy(constraint_solver.constraint_state.jac_grad)
    aref_grad = qd_to_numpy(constraint_solver.constraint_state.aref_grad)
    efc_D_grad = qd_to_numpy(constraint_solver.constraint_state.efc_D_grad)
    force_grad = qd_to_numpy(constraint_solver.constraint_state.force_grad)

    # The solver relies on the structural zeros of the Jacobian (outside row supports) and mass matrix (outside blocks):
    # some paths read rows whole rather than through the support lists. The adjoint differentiates the structurally
    # nonzero entries alone, so the perturbations stay on them.
    jac_n_dofs = qd_to_numpy(constraint_solver.constraint_state.jac_n_dofs)
    jac_dofs_idx = qd_to_numpy(constraint_solver.constraint_state.jac_dofs_idx)
    rows_idx, slots_idx, envs_idx = np.nonzero(np.arange(jac_dofs_idx.shape[1])[:, None] < jac_n_dofs[:, None, :])
    jac_mask = np.zeros(init_input_jac.shape, dtype=bool)
    jac_mask[rows_idx, jac_dofs_idx[rows_idx, slots_idx, envs_idx], envs_idx] = True
    dofs_idx = np.arange(init_input_mass.shape[0])
    dofs_mass_block_start = qd_to_numpy(rigid_solver.rigid_info.dofs_mass_block_start)
    dofs_mass_block_end = qd_to_numpy(rigid_solver.rigid_info.dofs_mass_block_end)
    mass_mask = (dofs_idx >= dofs_mass_block_start[:, None]) & (dofs_idx < dofs_mass_block_end[:, None])

    fd_eps = 1e-3
    trials = 200
    for x_grad, x_type in (
        (force_grad, "force"),
        (aref_grad, "aref"),
        (efc_D_grad, "efc_D"),
        (jac_grad, "jac"),
        (M_grad, "mass"),
    ):
        error = 0.0
        for _ in range(trials):
            rand_dx = np.random.randn(*x_grad.shape)
            if x_type == "jac":
                rand_dx = rand_dx * jac_mask
            elif x_type == "mass":
                rand_dx = rand_dx * mass_mask[..., None]
            rand_dx = rand_dx / max(
                np.linalg.norm(rand_dx, axis=0 if x_type in ("force", "aref", "efc_D") else (0, 1)), gs.EPS
            )
            if x_type == "mass":
                rand_dx = (rand_dx + np.moveaxis(rand_dx, 0, 1)) * 0.5
            dL = (rand_dx * x_grad).sum()

            inputs = dict(
                input_mass=init_input_mass,
                input_jac=init_input_jac,
                input_aref=init_input_aref,
                input_efc_D=init_input_efc_D,
                input_force=init_input_force,
            )
            key = {
                "force": "input_force",
                "aref": "input_aref",
                "efc_D": "input_efc_D",
                "jac": "input_jac",
                "mass": "input_mass",
            }[x_type]
            init_x = inputs[key]
            loss_p = compute_loss(**{**inputs, key: init_x + rand_dx * fd_eps})
            loss_m = compute_loss(**{**inputs, key: init_x - rand_dx * fd_eps})
            dL_fd = (loss_p - loss_m) / (2 * fd_eps)
            error += abs(dL - dL_fd) / max(abs(dL), abs(dL_fd), gs.EPS)
        assert_allclose(error / trials, 0.0, atol=1e-4)
