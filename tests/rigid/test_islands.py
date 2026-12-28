import xml.etree.ElementTree as ET
from itertools import product

import numpy as np
import pytest
import torch
import trimesh

import genesis as gs
import genesis.engine.solvers.rigid.rigid_solver as rigid_solver
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import RigidConfig
from genesis.engine.state_change import StateChange, no_read_guard
from genesis.utils.misc import qd_to_numpy, tensor_to_array

from ..utils.assertions import assert_allclose, assert_equal


@pytest.fixture
def multi_free_body_path(tmp_path):
    # A single MJCF entity holding several free bodies (b0, b1, b2) is common. b1 carries a hinge child b1c, so a
    # kinematic edge must keep the child in its parent's island. The ground plane lives in the entity's worldbody: the
    # entity owns a 0-dof static link that every free body contacts, yet each free body must remain its own island -
    # the shared static link must not couple them.
    mjcf = ET.Element("mujoco", model="multi_free_body")
    ET.SubElement(mjcf, "option", timestep="0.01")
    worldbody = ET.SubElement(mjcf, "worldbody")
    ET.SubElement(worldbody, "geom", type="plane", size="5 5 0.01")
    b0 = ET.SubElement(worldbody, "body", name="b0", pos="0.0 0.0 0.3")
    ET.SubElement(b0, "freejoint")
    ET.SubElement(b0, "geom", type="box", size="0.05 0.05 0.05")
    b1 = ET.SubElement(worldbody, "body", name="b1", pos="0.5 0.0 0.3")
    ET.SubElement(b1, "freejoint")
    ET.SubElement(b1, "geom", type="box", size="0.05 0.05 0.05")
    b1c = ET.SubElement(b1, "body", name="b1c", pos="0.0 0.0 0.12")
    ET.SubElement(b1c, "joint", type="hinge", axis="0 0 1")
    ET.SubElement(b1c, "geom", type="box", size="0.05 0.05 0.05")
    b2 = ET.SubElement(worldbody, "body", name="b2", pos="1.0 0.0 0.3")
    ET.SubElement(b2, "freejoint")
    ET.SubElement(b2, "geom", type="box", size="0.05 0.05 0.05")
    file_path = str(tmp_path / "multi_free_body.xml")
    ET.ElementTree(mjcf).write(file_path, encoding="utf-8", xml_declaration=True)
    return file_path


@pytest.mark.parametrize("n_envs", [0, pytest.param(2, marks=pytest.mark.required)])
def test_partition_logics(show_viewer, n_envs, multi_free_body_path):
    # The welded pair never touches, so only the equality edge couples them: without it the partition would split them
    # and the weld would be solved across two islands. A fixed body carries no dofs and joins no island. The
    # multi-free-body MJCF entity (offset clear of the boxes) is a single Genesis entity that must split into one island
    # per free-body subtree, never one dense block - its hinge child stays in its parent's island via a kinematic edge.
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            use_hibernation=False,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, -4.0, 2.5),
            camera_lookat=(1.0, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    # Four-box stack exercises multi-hop contact chaining across hooking rounds.
    box_stack = [
        scene.add_entity(
            gs.morphs.Box(
                size=(0.1, 0.1, 0.1),
                pos=(0.0, 0.0, 0.05 + i * 0.105),
            )
        )
        for i in range(4)
    ]
    box_weld_a = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(1.0, 0.0, 0.05),
        )
    )
    box_weld_b = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(1.3, 0.0, 0.05),
        )
    )
    box_alone = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(2.0, 0.0, 0.05),
        )
    )
    multibody = scene.add_entity(
        gs.morphs.MJCF(
            file=multi_free_body_path,
            pos=(0.0, 5.0, 0.0),
        )
    )
    scene.build(n_envs=n_envs)

    scene.rigid_solver.add_weld_constraint(box_weld_a.base_link_idx, box_weld_b.base_link_idx)

    for _ in range(45):
        scene.step()

    # The partition is rebuilt inside every step; inspect the one the solver actually used this step.
    solver = scene.rigid_solver

    island_idx = qd_to_numpy(solver.island_state.links_island_idx)
    island_of = {
        name: island_idx[entity.base_link_idx]
        for name, entity in (
            ("stack_0", box_stack[0]),
            ("weld_a", box_weld_a),
            ("weld_b", box_weld_b),
            ("alone", box_alone),
        )
    }
    assert all((v >= 0).all() for v in island_of.values())
    for box in box_stack[1:]:
        assert_equal(island_idx[box.base_link_idx], island_of["stack_0"])
    assert_equal(island_of["weld_a"], island_of["weld_b"])
    # The stack, the welded pair and the lone box land in three distinct islands in every env.
    assert (island_of["stack_0"] != island_of["weld_a"]).all()
    assert (island_of["stack_0"] != island_of["alone"]).all()
    assert (island_of["weld_a"] != island_of["alone"]).all()

    # The multi-free-body entity splits into one island per free body (b0, b1, b2), each distinct from the others and
    # from the box islands; the entity's static ground link joins no island. Its hinge child b1c lands in its parent
    # b1's island via the kinematic edge.
    multibody_bases = [link for link in multibody.links if link.parent_idx == -1 and link.n_dofs > 0]
    assert len(multibody_bases) == 3
    base_islands = [island_idx[link.idx] for link in multibody_bases]
    assert all((isl >= 0).all() for isl in base_islands)
    for i, isl_a in enumerate(base_islands):
        for isl_b in base_islands[i + 1 :]:
            assert (isl_a != isl_b).all()
        for box_island in island_of.values():
            assert (isl_a != box_island).all()
    b1c = next(link for link in multibody.links if link.parent_idx != -1)
    assert_equal(island_idx[b1c.idx], island_idx[b1c.parent_idx])

    # Three box islands plus three free-body islands.
    assert_equal(solver.island_state.n_islands, 6)

    # Per env: each free box has 6 dofs (4-box stack holds 24, welded pair 12, lone box 6; the free bodies hold 6, 7
    # with the hinge child, and 6); per-island constraint counts sum back to the env total; and the lone island holds
    # exactly the lone box's dofs.
    n_islands = qd_to_numpy(solver.island_state.n_islands)
    island_dof_n = qd_to_numpy(solver.island_state.dof_slices.n_items)
    island_dof_start = qd_to_numpy(solver.island_state.dof_slices.start)
    dofs_idx = qd_to_numpy(solver.island_state.dofs_idx)
    island_row_n = qd_to_numpy(solver.constraint_solver.constraint_state.island.row_slices.n_items)
    n_rows = qd_to_numpy(solver.constraint_solver.constraint_state.n_rows)
    alone_dofs = list(range(box_alone.dof_start, box_alone.dof_start + box_alone.n_dofs))
    for i_env in range(island_idx.shape[1]):
        n = n_islands[i_env]
        assert sorted(island_dof_n[:n, i_env].tolist()) == [6, 6, 6, 7, 12, 24]
        assert island_row_n[:n, i_env].sum() == n_rows[i_env]
        assert island_row_n[island_of["weld_a"][i_env], i_env] >= 1
        k = island_of["alone"][i_env]
        seg = dofs_idx[island_dof_start[k, i_env] : island_dof_start[k, i_env] + island_dof_n[k, i_env], i_env]
        assert sorted(seg.tolist()) == alone_dofs

    # The per-component solve keeps the free bodies stable: they settle on the plane (half-extent 0.05) rather than
    # exploding or sinking through it.
    free_body_z = torch.stack([link.get_pos()[..., 2] for link in multibody.links if link.n_dofs > 0])
    assert ((free_body_z > 0.0) & (free_body_z < 0.5)).all()


@pytest.mark.required
def test_partition_maximal_and_invariance(show_viewer, fixed_base_dual_arm):
    # The dual arm hanging from a fixed torso against its twin whose free torso is welded to the world at runtime:
    # the twin is one island throughout, the fixed one splits per arm until the arms touch, and both fall alike. The
    # arms of the first env start lower, so its islands merge first. The arms start off mirror images, since their
    # contact would otherwise have two directions of least penetration, and the elliptic friction cone holds them at
    # rest against each other, where the pyramidal one lets them creep at a rate that differs between the twins.
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            friction_cone=gs.friction_cone.elliptic,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, -4.0, 1.5),
            camera_lookat=(1.5, 0.0, 0.8),
        ),
        show_viewer=show_viewer,
    )
    plane = scene.add_entity(gs.morphs.Plane())
    dual_arm = scene.add_entity(
        gs.morphs.URDF(
            file=fixed_base_dual_arm,
            pos=(0.0, 0.0, 1.0),
            fixed=True,
        )
    )
    dual_arm_welded = scene.add_entity(
        gs.morphs.URDF(
            file=fixed_base_dual_arm,
            pos=(3.0, 0.0, 1.0),
        )
    )
    scene.build(n_envs=2)
    scene.rigid_solver.add_weld_constraint(dual_arm_welded.base_link_idx, plane.base_link_idx)
    dual_arm.set_dofs_position([[0.9, -0.8], [0.1, 0.0]])
    dual_arm_welded.set_dofs_position([[0.9, -0.8], [0.1, 0.0]], dofs_idx_local=[6, 7])

    # The welded dual arm is one island, the two arms of the fixed dual arm are two islands until they touch, one from
    # then on. Until the arms touch the twins fall alike, at rest they settle alike up to the compliance of the weld.
    has_envs_differed = False
    for i_step in range(80):
        scene.step()
        # FIXME: pytorch#TBD - 'any' over an empty dimension returns uninitialized memory on MPS, so the contacts are
        # reduced on the host, an environment without any contact leaving that dimension empty
        is_arms_touching = tensor_to_array(dual_arm.get_contacts(with_entity=dual_arm)["valid_mask"]).any(axis=-1)
        assert_equal(scene.rigid_solver.island_state.n_islands, 3 - is_arms_touching)
        has_envs_differed |= is_arms_touching[0] != is_arms_touching[1]
        if i_step == 0:
            assert not is_arms_touching.any()
        if i_step == 39:
            arms_qpos_diff = dual_arm_welded.get_dofs_position()[..., 6:] - dual_arm.get_dofs_position()
            assert_allclose(arms_qpos_diff[~is_arms_touching], 0.0, tol=1e-3)
            assert_allclose(arms_qpos_diff[is_arms_touching], 0.0, tol=5e-3)
    assert has_envs_differed
    assert_allclose(dual_arm_welded.get_dofs_position()[..., 6:], dual_arm.get_dofs_position(), tol=5e-3)


@pytest.mark.parametrize("n_envs", [0, pytest.param(2, marks=pytest.mark.required)])
def test_partition_track_changes(show_viewer, n_envs):
    # The partition is rebuilt every step, so it must track contacts forming (merge) and breaking (split).
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            use_hibernation=False,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -4.0, 2.5),
            camera_lookat=(0.0, 0.0, 0.2),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    box_lower = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.05),
        )
    )
    box_upper = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.40),
        )
    )
    scene.build(n_envs=n_envs)

    # The step rebuilds the partition; read the island count the solver actually used this step.
    scene.step()
    assert_equal(scene.rigid_solver.island_state.n_islands, 2)
    for _ in range(45):
        scene.step()
    assert_equal(scene.rigid_solver.island_state.n_islands, 1)
    box_upper.set_pos([0.0, 0.0, 0.40])
    scene.step()
    assert_equal(scene.rigid_solver.island_state.n_islands, 2)


@pytest.mark.required("sparse")
@pytest.mark.parametrize("noslip_iterations", [0, 5])
@pytest.mark.parametrize("n_envs", [0, 2])
def test_solve_correctness(show_viewer, noslip_iterations, n_envs):
    # Islands of different make-up (a two-box stack, a welded pair, a lone box) are solved side by side, each on its own
    # block of the Hessian, and the noslip pass refines the island-solved accelerations. The ground truth is the rest
    # state statics dictate: the heights of the boxes, the weld offset and a vanishing velocity.
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            noslip_iterations=noslip_iterations,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, -4.0, 2.5),
            camera_lookat=(1.0, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    box_bottom = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.05),
        )
    )
    box_top = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.16),
        )
    )
    box_weld_a = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(1.0, 0.0, 0.05),
        )
    )
    box_weld_b = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(1.3, 0.0, 0.05),
        )
    )
    box_alone = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(2.0, 0.0, 0.05),
        )
    )
    scene.build(n_envs=n_envs)

    scene.rigid_solver.add_weld_constraint(box_weld_a.base_link_idx, box_weld_b.base_link_idx)
    for _ in range(45):
        scene.step()
    boxes = (box_bottom, box_top, box_weld_a, box_weld_b, box_alone)
    heights = torch.stack([torch.atleast_1d(box.get_pos()[..., 2]) for box in boxes])
    assert_allclose(heights, np.array([0.05, 0.15, 0.05, 0.05, 0.05])[:, None], tol=5e-3)
    weld_offset = box_weld_b.get_pos() - box_weld_a.get_pos()
    assert_allclose(weld_offset, [0.3, 0.0, 0.0], tol=5e-3)
    assert (scene.rigid_solver.get_dofs_velocity().abs() < 1e-4).all()


@pytest.mark.parametrize("n_envs", [0, pytest.param(2, marks=pytest.mark.required)])
def test_islands_independent_convergence(show_viewer, n_envs):
    # Each island converges on its own criterion: a 1 g die resting beside a Franka settles to the residual its own
    # inertia allows, whatever the arm beside it tolerates. CG converges gradually, so its exit is where this shows.
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            constraint_solver=gs.constraint_solver.CG,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.5, -1.5, 1.0),
            camera_lookat=(1.0, 0.0, 0.2),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    franka = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
        ),
    )
    die = scene.add_entity(
        gs.morphs.Box(
            size=(0.01, 0.01, 0.01),
            pos=(1.5, 0.0, 0.005),
        ),
        material=gs.materials.Rigid(
            rho=1000.0,
        ),
    )
    scene.build(n_envs=n_envs)

    franka.control_dofs_position(franka.get_dofs_position())
    for _ in range(40):
        scene.step()
    for _ in range(20):
        scene.step()
        assert (die.get_dofs_velocity()[..., 3:].abs() < 1e-4).all()


@pytest.mark.required
# Outside performance mode the decomposed solver is enforced on GPU, which leaves the monolith untestable.
@pytest.mark.performance_mode(True)
@pytest.mark.parametrize("backend", [gs.gpu])
def test_monolith_seed_oversaturated(show_viewer, monkeypatch):
    # enable_cooperative_constraint_kernels is bounded by get_gpu_core_count(), so faking extreme GPU saturation
    # (get_gpu_core_count -> 1) disables the cooperative kernels at 2 envs - a small-scale stand-in for the
    # >get_gpu_core_count() env regime. With the monolith arm pinned, the seed factor + gradient come from the monolith
    # body itself (see has_per_env_solve_seed in rigid/data.py). A stale Mgrad drops the boxes through the floor.
    monkeypatch.setattr(rigid_solver, "get_gpu_core_count", lambda: 1)
    # The gap is in the monolith arm's init path, so pin the arm (otherwise the autotuner might pick the decomposed
    # arm, which always seeds and would hide the regression).
    _orig_config_init = RigidConfig.__init__

    def _force_monolith(self, *args, **kwargs):
        kwargs["prefer_decomposed_solver"] = 0
        _orig_config_init(self, *args, **kwargs)

    monkeypatch.setattr(RigidConfig, "__init__", _force_monolith)

    scene = gs.Scene(
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    # Four spaced free boxes: 24 dofs (cooperative-eligible, but disabled here by the faked saturation)
    # that fit the shared tile, four independent islands - the shared-fitting case where the in-kernel seed gates off.
    boxes = [
        scene.add_entity(
            gs.morphs.Box(
                size=(0.1, 0.1, 0.1),
                pos=(0.4 * i, 0.0, 0.2),
            )
        )
        for i in range(4)
    ]
    scene.build(n_envs=2)

    cfg = scene.rigid_solver.rigid_config
    # Guard against the test silently ceasing to exercise the gap (e.g. if the saturation heuristic changes).
    assert not cfg.enable_cooperative_constraint_kernels

    for _ in range(150):
        scene.step()

    z = torch.stack([box.get_pos()[..., 2] for box in boxes])
    vel = scene.rigid_solver.get_dofs_velocity()
    assert not torch.isnan(z).any()
    # The boxes rest on the floor at half their size; a stale seed would never apply the contact response.
    assert_allclose(z, 0.05, tol=5e-3)
    assert vel.abs().max() < 0.1


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_pruning(show_viewer, n_envs):
    # A convex-decomposed box is a compound body (27 sub-box geoms on one link), so its ground contacts pile up per
    # link-pair and pruning collapses them. The island construction reads contacts through contact_sort_idx, so pruning
    # and islands run together; each box then settles with its bottom face on the plane, center at its half-height.
    half = 0.1
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.5, -4.0, 2.5),
            camera_lookat=(0.5, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    sub_meshes = []
    for sx, sy, sz in product((-1, 0, 1), repeat=3):
        mesh = trimesh.creation.box(extents=(2 / 3 * half,) * 3)
        mesh.apply_translation((2 / 3 * sx * half, 2 / 3 * sy * half, 2 / 3 * sz * half))
        sub_meshes.append(mesh)
    boxes = [
        scene.add_entity(
            gs.morphs.MeshSet(
                files=sub_meshes,
                pos=(i * 0.5, 0.0, 0.3),
            )
        )
        for i in range(3)
    ]
    scene.build(n_envs=n_envs)

    for _ in range(60):
        scene.step()
    for box in boxes:
        assert_allclose(box.get_pos()[..., 2], half, atol=5e-3)


@pytest.mark.parametrize("n_envs", [0, pytest.param(2, marks=pytest.mark.required)])
def test_hibernation_with_pruning(show_viewer, n_envs):
    # A convexified duck is a compound body whose many ground contacts pile into one (duck, plane) link-pair bucket,
    # so link-pair pruning collapses them into a logical permutation in contact_sort_idx. Islands read contacts through
    # that permutation and hibernation advects the resting contacts while the body sleeps, so pruning, islands and
    # hibernation all run together. contact_pruning_tolerance is set explicitly to keep pruning on alongside islands.
    # Two separated ducks give two islands (hibernation does not keep a single-island scene partitioned). Each duck
    # must reach the plane without tunnelling, hibernate, and then stay frozen in place.
    GRAVITY = -9.81
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1.0 / 100.0,
            gravity=(0.0, 0.0, GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            contact_pruning_tolerance=0.02,
            use_hibernation=True,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    ducks = [
        scene.add_entity(
            gs.morphs.Mesh(
                file="meshes/duck.obj",
                scale=0.02,
                pos=(0.4 * i, 0.0, 0.05),
                euler=(90.0, 90.0, 0.0),
            ),
        )
        for i in range(2)
    ]
    scene.build(n_envs=n_envs)
    solver = scene.rigid_solver
    ducks_idx = [duck.idx for duck in ducks]

    for _ in range(120):
        scene.step()
        assert all((duck.get_pos()[..., 2] > -0.05).all() for duck in ducks)
        if qd_to_numpy(solver.dyn_state.entities.is_hibernated, ducks_idx).all():
            break
    assert qd_to_numpy(solver.dyn_state.entities.is_hibernated, ducks_idx).all()
    z_rest = [duck.get_pos()[..., 2] for duck in ducks]

    for _ in range(100):
        scene.step()
    assert qd_to_numpy(solver.dyn_state.entities.is_hibernated, ducks_idx).all()
    for duck, z in zip(ducks, z_rest):
        assert_allclose(duck.get_pos()[..., 2], z, atol=1e-5)
        # A sleeper resting on the ground keeps reporting the support force balancing its weight.
        assert_allclose(duck.get_links_net_contact_force()[..., 0, 2], -GRAVITY * duck.get_mass(), tol=2e-3)

    # Resetting wakes every body: the restored state is a discontinuity, so a body left hibernated would stay frozen
    # and never be resimulated. After reset the ducks are awake again, with their flags cleared and awake counter zeroed.
    scene.reset()
    assert not qd_to_numpy(solver.dyn_state.entities.is_hibernated, ducks_idx).any()
    assert (qd_to_numpy(solver.dyn_state.links.n_settled_steps) == 0).all()


@pytest.mark.required
@pytest.mark.parametrize("mujoco_compatibility", [False, True])
def test_dof_length_scaling_with_link_size(offset_hinge_box, mujoco_compatibility):
    # dof_length puts each rotational dof velocity on a linear (m/s) scale by the body radius (1 for translation), so
    # the same angular velocity reads as a larger surface speed on a larger body. A free sphere gets a rotational
    # dof_length equal to its radius - both with our per-axis swept radius and with MuJoCo's COM bounding sphere
    # (gated behind mujoco_compatibility), since the two coincide for a sphere. dof_length is stored per environment,
    # so a heterogeneous entity gets a different radius per variant (each variant's geoms are active only in its own
    # envs). The two sphere variants map to envs 0-1 and 2-3; the homogeneous spheres make the scene multi-island so
    # hibernation (and thus dof_length) is active. The hinged box variants differ in scale, which moves the hinge of
    # the larger one out as far as it grows the box, so that its swept radius scales along.
    radii = (0.1, 0.3)
    variant_radii = (0.02, 0.06)
    hinge_scales = (1.0, 2.0)
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            use_hibernation=True,
            enable_mujoco_compatibility=mujoco_compatibility,
        ),
        show_viewer=False,
    )
    spheres = [scene.add_entity(gs.morphs.Sphere(radius=r, pos=(2.0 * i, 0.0, 1.0))) for i, r in enumerate(radii)]
    het = scene.add_entity(tuple(gs.morphs.Sphere(radius=r, pos=(0.0, 2.0, 1.0)) for r in variant_radii))
    het_hinge = scene.add_entity(tuple(gs.morphs.MJCF(file=offset_hinge_box, scale=s) for s in hinge_scales))
    scene.build(n_envs=4)

    dof_length = qd_to_numpy(scene.rigid_solver.dyn_info.dofs.dof_length)
    for sphere, radius in zip(spheres, radii):
        dof_length_sphere = dof_length[sphere.dof_start : sphere.dof_start + sphere.n_dofs]
        assert_allclose(dof_length_sphere[:3], 1.0, tol=gs.EPS)
        assert_allclose(dof_length_sphere[3:], radius, tol=gs.EPS)
    rotational = dof_length[het.dof_start + 3 : het.dof_start + 6]  # (3, n_envs)
    assert_allclose(rotational[:, [0, 1]], variant_radii[0], tol=gs.EPS)
    assert_allclose(rotational[:, [2, 3]], variant_radii[1], tol=gs.EPS)
    # The radius reaches the far box corners, about the hinge or about the center of mass with MuJoCo compatibility
    hinge_radius = np.linalg.norm((0.05, 0.02, 0.03)) if mujoco_compatibility else np.hypot(0.1 + 0.05, 0.03)
    assert_allclose(dof_length[het_hinge.dof_start], np.repeat(hinge_scales, 2) * hinge_radius, tol=gs.EPS)


@pytest.mark.parametrize("n_envs", [0, pytest.param(2, marks=pytest.mark.required)])
def test_weld_coupling(show_viewer, n_envs):
    # box2 hangs from a weld onto the anchored box1 at a horizontal offset, never touching it. Without the equality
    # edge in the partition the two land in different islands and the weld is dropped, letting box2 free-fall.
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.15, -4.0, 2.5),
            camera_lookat=(0.15, 0.0, 0.9),
        ),
        show_viewer=show_viewer,
    )
    box1 = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 1.0),
            fixed=True,
        )
    )
    box2 = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.3, 0.0, 1.0),
        )
    )
    scene.build(n_envs=n_envs)

    scene.rigid_solver.add_weld_constraint(box1.base_link_idx, box2.base_link_idx)

    z_start = box2.get_pos()[..., 2]
    for _ in range(50):
        scene.step()
    # A dropped weld would free-fall ~1 m in 1 s; the weld holds box2 near its start height.
    assert_allclose(box2.get_pos()[..., 2], z_start, tol=0.15)


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_sparsity(show_viewer, n_envs, tol):
    # On CPU the sparse Jacobian and the per-island solve exploit the same block-diagonal structure and must compose
    # (islands own the per-block factorization, the sparse jac makes products and the constraint-to-island lookup
    # O(nonzeros)). On GPU the dense tiled path wins, so sparse is dropped and islands stand alone.
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            sparse_solve=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.5, -4.0, 2.5),
            camera_lookat=(0.5, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    box_a = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.3),
        )
    )
    box_b = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(1.0, 0.0, 0.3),
        )
    )
    # Three non-touching movable trees coupled only by welds form an equality-only >2-tree island with zero contact
    # degree, exercising multi-seed BFS re-entry in the CPU reverse Cuthill-McKee reorder.
    weld_anchor = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(2.0, 0.0, 1.5),
            fixed=True,
        )
    )
    weld_chain = [
        scene.add_entity(
            gs.morphs.Box(
                size=(0.1, 0.1, 0.1),
                pos=(2.0, 0.0, 1.2 - 0.3 * i),
            )
        )
        for i in range(3)
    ]
    scene.build(n_envs=n_envs)

    scene.rigid_solver.add_weld_constraint(weld_anchor.base_link_idx, weld_chain[0].base_link_idx)
    scene.rigid_solver.add_weld_constraint(weld_chain[0].base_link_idx, weld_chain[1].base_link_idx)
    scene.rigid_solver.add_weld_constraint(weld_chain[1].base_link_idx, weld_chain[2].base_link_idx)

    for _ in range(50):
        scene.step()

    assert_allclose(box_a.get_pos()[..., 2], 0.05, atol=2e-3)
    assert_allclose(box_b.get_pos()[..., 2], 0.05, atol=2e-3)
    for i, box in enumerate(weld_chain):
        assert_allclose(box.get_pos()[..., :2], (2.0, 0.0), tol=tol)
        assert_allclose(box.get_pos()[..., 2], 1.2 - 0.3 * i, atol=5e-3)
        assert_allclose(box.get_quat(), (1.0, 0.0, 0.0, 0.0), tol=tol)


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_hibernation_wakeup_on_user_input(show_viewer, n_envs, tol, fixed_tower):
    # Every user input that drives a sleeping body must wake it (and only its island) AND take effect: a hibernated
    # body's dofs are skipped by forward dynamics and integration, so the motion checks catch a body that wakes but
    # stays frozen (e.g. gravity cancelled by a neighbour's stale constraint force). Each box is separated from the
    # others, hence an island of its own, so each input wakes exactly one.
    G = 9.8
    DT = 1.0 / 60.0
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -G),
        ),
        rigid_options=gs.options.RigidOptions(
            use_hibernation=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(3.0, -4.0, 2.5),
            camera_lookat=(3.0, 0.0, 0.2),
        ),
        show_viewer=show_viewer,
    )
    plane = scene.add_entity(gs.morphs.Plane())
    box_force = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.1),
        )
    )
    box_pos = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(1.0, 0.0, 0.1),
        )
    )
    box_vel = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(2.0, 0.0, 0.1),
        )
    )
    box_qpos = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(3.0, 0.0, 0.1),
        )
    )
    box_cforce = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(4.0, 0.0, 0.1),
        )
    )
    box_cvel = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(5.0, 0.0, 0.1),
        )
    )
    box_cpos = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(6.0, 0.0, 0.1),
        )
    )
    box_mass = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(7.0, 0.0, 0.1),
        )
    )
    box_armature = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(8.0, 0.0, 0.1),
        )
    )
    box_base_pos = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(9.0, 0.0, 0.1),
        )
    )
    box_quat = scene.add_entity(
        gs.morphs.Box(
            pos=(9.0, 0.3, 0.1),
            size=(0.1, 0.1, 0.1),
        )
    )
    box_weld = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(11.0, 0.0, 0.5),
        )
    )
    box_on_platform = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(10.0, 0.0, 0.35),
        )
    )
    box_held_by_platform = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(10.0, 0.4, 0.6),
        )
    )
    box_on_tower = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(12.0, 0.0, 0.35),
        )
    )
    platform = scene.add_entity(
        gs.morphs.Box(
            size=(0.3, 0.3, 0.1),
            pos=(10.0, 0.0, 0.25),
            fixed=True,
        )
    )
    # The slab the box rests on is a fixed link below the base link of its entity, which a setter moves
    tower = scene.add_entity(
        gs.morphs.URDF(
            file=fixed_tower,
            pos=(12.0, 0.0, 0.15),
            fixed=True,
            merge_fixed_links=False,
        )
    )
    scene.build(n_envs=n_envs)

    solver = scene.rigid_solver
    solver.add_weld_constraint(box_weld.base_link_idx, plane.base_link_idx)
    solver.add_weld_constraint(box_held_by_platform.base_link_idx, platform.base_link_idx)

    # The forced box carries an armature while it sleeps, which its mass matrix must hold once, whatever the time spent
    # asleep, when the force wakes it.
    ARMATURE = 0.5
    box_cforce.set_dofs_armature(ARMATURE)

    # Velocity/position control need PD gains to produce a force; index 2 of each free joint is the world-z dof.
    for box in (box_cvel, box_cpos):
        box.set_dofs_kp([0.0, 0.0, 400.0, 0.0, 0.0, 0.0])
        box.set_dofs_kv([40.0, 40.0, 40.0, 4.0, 4.0, 4.0])

    # Semi-implicit Euler integration drops a box falling from rest by g * dt^2 * n * (n + 1) / 2 over n steps
    n_fall = 8
    free_fall_drop = 0.5 * G * DT**2 * n_fall * (n_fall + 1)

    for _ in range(90):
        scene.step()
    # Every box sleeps, the plane, the platform and the tower aside
    all_boxes_idx = [box.idx for box in scene.entities[1:-2]]
    assert qd_to_numpy(solver.dyn_state.entities.is_hibernated, all_boxes_idx).all()

    # Restoring a sleeping checkpoint drops any pre-restore setter writes and keeps every body asleep.
    checkpoint_asleep = scene.__getstate__()
    box_pos.set_pos((1.0, 0.0, 0.5))
    scene.__setstate__(checkpoint_asleep)
    assert qd_to_numpy(solver.dyn_state.entities.is_hibernated, all_boxes_idx).all()
    scene.step()
    assert qd_to_numpy(solver.dyn_state.entities.is_hibernated, all_boxes_idx).all()

    z0 = box_force.get_pos()[..., 2]
    for _ in range(6):
        box_force.base_link.apply_external_wrench([0.0, 0.0, 40.0])
        scene.step()
    assert (
        not qd_to_numpy(solver.dyn_state.entities.is_hibernated, box_force.idx).all()
        and (box_force.get_pos()[..., 2] > z0 + 0.02).all()
    )
    assert qd_to_numpy(
        solver.dyn_state.entities.is_hibernated,
        [box.idx for box in (box_pos, box_vel, box_qpos, box_cforce, box_cvel, box_cpos)],
    ).all()

    dofs_pos = (1.0, 0.0, 0.5, 0.0, 0.0, 0.0)
    box_pos.set_dofs_position(dofs_pos)
    assert_allclose(box_pos.get_dofs_position(), dofs_pos, tol=tol)
    assert_allclose(box_pos.get_pos(), dofs_pos[:3], tol=tol)
    assert not qd_to_numpy(solver.dyn_state.entities.is_hibernated, box_pos.idx).all()
    assert box_pos.get_contacts() is None and box_pos.get_links_net_contact_force() is None
    z0 = box_pos.get_pos()[..., 2]
    for _ in range(n_fall):
        scene.step()
    assert_allclose(z0 - box_pos.get_pos()[..., 2], free_fall_drop, tol=tol)
    # A body moved by a setter loses the contacts found at its previous pose, with their forces, while a body still
    # asleep keeps those it rests on.
    assert box_vel.get_contacts(is_padded=True)["valid_mask"].any()
    assert (box_vel.get_links_net_contact_force()[..., 2] > 0.5 * box_vel.get_mass() * G).all()
    assert qd_to_numpy(
        solver.dyn_state.entities.is_hibernated,
        [box.idx for box in (box_vel, box_qpos, box_cforce, box_cvel, box_cpos)],
    ).all()

    dofs_vel = (0.0, 0.0, 2.0, 0.0, 0.0, 0.0)
    box_vel.set_dofs_velocity(dofs_vel)
    assert_allclose(box_vel.get_vel(), dofs_vel[:3], tol=tol)
    assert not qd_to_numpy(solver.dyn_state.entities.is_hibernated, box_vel.idx).all()
    assert box_vel.get_contacts(is_padded=True)["valid_mask"].any() and box_vel.get_contacts()["force_a"] is None
    z0 = box_vel.get_pos()[..., 2]
    for _ in range(5):
        scene.step()
    assert (box_vel.get_pos()[..., 2] > z0 + 0.05).all()
    assert qd_to_numpy(
        solver.dyn_state.entities.is_hibernated, [box.idx for box in (box_qpos, box_cforce, box_cvel, box_cpos)]
    ).all()

    qpos = (3.0, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0)
    box_qpos.set_qpos(qpos)
    assert_allclose(box_qpos.get_pos(), qpos[:3], tol=tol)
    assert_allclose(box_qpos.get_dofs_position()[..., :3], qpos[:3], tol=tol)
    assert not qd_to_numpy(solver.dyn_state.entities.is_hibernated, box_qpos.idx).all()
    assert box_qpos.get_contacts() is None and box_qpos.get_links_net_contact_force() is None
    z0 = box_qpos.get_pos()[..., 2]
    for _ in range(n_fall):
        scene.step()
    assert_allclose(z0 - box_qpos.get_pos()[..., 2], free_fall_drop, tol=tol)
    assert (box_base_pos.get_links_net_contact_force()[..., 2] > 0.5 * box_base_pos.get_mass() * G).all()
    assert qd_to_numpy(
        solver.dyn_state.entities.is_hibernated, [box.idx for box in (box_cforce, box_cvel, box_cpos)]
    ).all()

    pos = (9.0, 0.0, 0.6)
    aabb_before = box_base_pos.get_AABB() - box_base_pos.get_pos()[..., None, :]
    box_base_pos.set_pos(pos)
    aabb = box_base_pos.get_AABB()
    base_pos = box_base_pos.get_pos()
    assert_allclose(base_pos, pos, tol=tol)
    assert_allclose(aabb - base_pos[..., None, :], aabb_before, tol=tol)
    assert_allclose(box_base_pos.get_dofs_position()[..., :3], pos, tol=tol)
    assert not qd_to_numpy(solver.dyn_state.entities.is_hibernated, box_base_pos.idx).all()
    assert box_base_pos.get_contacts() is None and box_base_pos.get_links_net_contact_force() is None
    for _ in range(n_fall):
        scene.step()
    assert_allclose(base_pos[..., 2] - box_base_pos.get_pos()[..., 2], free_fall_drop, tol=tol)
    assert qd_to_numpy(
        solver.dyn_state.entities.is_hibernated, [box.idx for box in (box_cforce, box_cvel, box_cpos)]
    ).all()

    assert qd_to_numpy(solver.dyn_state.entities.is_hibernated, box_quat.idx).all()
    if n_envs:
        unselected_quat = box_quat.get_quat(envs_idx=[0])
    envs_idx = [1] if n_envs else None
    xyz = np.array((0.0, 0.0, np.pi / 2.0))
    box_quat.set_quat(gu.xyz_to_quat(xyz), envs_idx=envs_idx)
    assert_allclose(gu.quat_to_xyz(box_quat.get_quat(envs_idx=envs_idx)), xyz, tol=tol)
    # Reading the sleep flags through the guard can wake an island and mask which environments the getter woke.
    with no_read_guard():
        is_hibernated = qd_to_numpy(solver.dyn_state.entities.is_hibernated, box_quat.idx, keepdim=False)
    assert_equal(is_hibernated, False if envs_idx is None else np.arange(n_envs) != envs_idx[0])
    if n_envs:
        assert_equal(box_quat.get_quat(envs_idx=[0]), unselected_quat)

    # A fixed link has no state to wake, but a box resting on it or welded to it wakes when it moves rather than float
    # where it was, and so does a box resting on a link it carries. The weld pulls its box down faster than gravity
    # alone, without overshooting the platform drop.
    z0_platform = platform.get_pos()[..., 2]
    z0_held = box_held_by_platform.get_pos()[..., 2]
    platform.set_pos((10.0, 0.0, -0.15))
    tower.set_pos((12.0, 0.0, -0.25))
    assert not qd_to_numpy(
        solver.dyn_state.entities.is_hibernated,
        [box.idx for box in (box_on_platform, box_held_by_platform, box_on_tower)],
    ).any()
    z0_on_platform = box_on_platform.get_pos()[..., 2]
    z0_on_tower = box_on_tower.get_pos()[..., 2]
    for _ in range(n_fall):
        scene.step()
    assert_allclose(z0_on_platform - box_on_platform.get_pos()[..., 2], free_fall_drop, tol=tol)
    assert_allclose(z0_on_tower - box_on_tower.get_pos()[..., 2], free_fall_drop, tol=tol)
    held_drop = z0_held - box_held_by_platform.get_pos()[..., 2]
    assert ((free_fall_drop < held_drop) & (held_drop < z0_platform - platform.get_pos()[..., 2])).all()
    assert qd_to_numpy(
        solver.dyn_state.entities.is_hibernated, [box.idx for box in (box_cforce, box_cvel, box_cpos)]
    ).all()

    # A box held in the air by a weld falls once the weld is deleted, in the selected environment only
    solver.delete_weld_constraint(box_weld.base_link_idx, plane.base_link_idx, envs_idx=0 if n_envs else None)
    is_weld_selected = np.arange(max(n_envs, 1)) == 0
    assert_equal(qd_to_numpy(solver.dyn_state.entities.is_hibernated, box_weld.idx, keepdim=False), ~is_weld_selected)
    z0 = box_weld.get_pos()[..., 2]
    for _ in range(n_fall):
        scene.step()
    assert_allclose(z0 - box_weld.get_pos()[..., 2], is_weld_selected * free_fall_drop, tol=tol)
    assert qd_to_numpy(
        solver.dyn_state.entities.is_hibernated, [box.idx for box in (box_cforce, box_cvel, box_cpos)]
    ).all()

    z0 = box_cforce.get_pos()[..., 2]
    for _ in range(8):
        box_cforce.control_dofs_force([0.0, 0.0, 30.0, 0.0, 0.0, 0.0])
        scene.step()
    assert (
        not qd_to_numpy(solver.dyn_state.entities.is_hibernated, box_cforce.idx).all()
        and (box_cforce.get_pos()[..., 2] > z0 + 0.02).all()
    )
    mass = float(box_cforce.get_mass())
    assert_allclose(box_cforce.get_dofs_velocity()[..., 2], 8 * DT * (30.0 - mass * G) / (mass + ARMATURE), tol=tol)
    assert qd_to_numpy(solver.dyn_state.entities.is_hibernated, [box.idx for box in (box_cvel, box_cpos)]).all()

    z0 = box_cvel.get_pos()[..., 2]
    for _ in range(8):
        box_cvel.control_dofs_velocity([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        scene.step()
    assert (
        not qd_to_numpy(solver.dyn_state.entities.is_hibernated, box_cvel.idx).all()
        and (box_cvel.get_pos()[..., 2] > z0 + 0.02).all()
    )
    assert qd_to_numpy(solver.dyn_state.entities.is_hibernated, box_cpos.idx).all()

    z0 = box_cpos.get_pos()[..., 2]
    for _ in range(12):
        box_cpos.control_dofs_position([6.0, 0.0, 0.6, 0.0, 0.0, 0.0])
        scene.step()
    assert (
        not qd_to_numpy(solver.dyn_state.entities.is_hibernated, box_cpos.idx).all()
        and (box_cpos.get_pos()[..., 2] > z0 + 0.05).all()
    )

    # A body its controller holds at the target stays awake for as long as the hold lasts, since the actuation pass
    # wakes any sleeping link it actuates. It settles where the controller's stiffness carries its weight.
    for _ in range(40):
        scene.step()
        assert not qd_to_numpy(solver.dyn_state.entities.is_hibernated, box_cpos.idx).all()
    assert_allclose(box_cpos.get_pos()[..., 2], 0.6 - box_cpos.get_mass() * G / 400.0, atol=0.01)

    # A mass or an armature written moves the equilibrium a resting body found, so a body it is written on must wake
    # to settle into the new one. Both writes are made while the body sleeps, and the weight they land on is the
    # analytic one of a free body.
    MASS = 4.0
    invweight_before = box_mass.base_link.get_invweight()
    box_mass.set_mass(MASS)
    assert not qd_to_numpy(solver.dyn_state.entities.is_hibernated, box_mass.idx).all()
    assert_allclose(box_mass.base_link.get_invweight()[..., 0], 1.0 / MASS, tol=gs.EPS)
    assert ((invweight_before - box_mass.base_link.get_invweight()).abs() > 1e-3).all()

    # The mean inertia the constraint solve is quoted on is the mean of the mass-matrix diagonal, so a mass written on
    # a woken tree is in it; a tree left asleep would hold its contribution at whatever it last ran with.
    mass_mat = solver.get_mass_mat()
    diagonal = mass_mat.diagonal(dim1=-2, dim2=-1) if mass_mat.ndim > 2 else mass_mat.diagonal()
    assert_allclose(solver.rigid_info.meaninertia, diagonal.mean(dim=-1), tol=tol)

    invweight_before = box_armature.get_dofs_invweight()
    box_armature.set_dofs_armature([ARMATURE] * 6)
    assert not qd_to_numpy(solver.dyn_state.entities.is_hibernated, box_armature.idx).all()
    # An armature adds to the mass matrix without belonging to any link, so a translational degree of freedom of a
    # free body weighs the mass it carries plus the armature on it.
    mass_armature = float(box_armature.get_mass()) + ARMATURE
    assert_allclose(box_armature.get_dofs_invweight()[..., :3], 1.0 / mass_armature, tol=tol)
    assert ((invweight_before - box_armature.get_dofs_invweight()).abs() > 1e-3).all()


@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("broadphase_traversal", [gs.broadphase_traversal.SAP, gs.broadphase_traversal.ALL_VS_ALL])
def test_hibernation_wakeup_on_collision(show_viewer, n_envs, broadphase_traversal, multi_free_body_path):
    # An awake body striking a sleeping one must wake it so it responds instead of acting as an immovable obstacle.
    # This needs the broad-phase sort-buffer refresh of awake geoms (so the contact is detected) and the wake-on-contact
    # pass. The multi-free-body entity (offset clear of the boxes) checks per-component hibernation: its free bodies
    # sleep independently and disturbing one wakes only its island, which needs the wake/daisy chain to act per link
    # rather than per entity. ALL_VS_ALL exercises hibernation under the non-default traversal: it advects and skips
    # the pairs of a sleeper against a fixed link or another sleeper exactly like SAP.
    GRAVITY = -9.81
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            use_hibernation=True,
            broadphase_traversal=broadphase_traversal,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.1, -4.0, 2.5),
            camera_lookat=(0.1, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    box_rest = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.05),
        )
    )
    box_hit = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.22, 0.0, 0.05),
        )
    )
    multibody = scene.add_entity(
        gs.morphs.MJCF(
            file=multi_free_body_path,
            pos=(0.0, 5.0, 0.0),
        )
    )
    scene.build(n_envs=n_envs)

    solver = scene.rigid_solver
    boxes_idx = (box_rest.idx, box_hit.idx)

    # One free body of the entity is dropped from higher up, so the trees of one entity land, settle and fall asleep
    # at different moments: what sleeps is the tree, not the entity that holds it.
    multibody_bases = [link for link in multibody.links if link.parent_idx == -1 and link.n_dofs > 0]
    multibody_bases_idx = [link.idx for link in multibody_bases]
    late = multibody_bases[-1]
    lifted = solver.get_links_pos(late.idx)
    lifted[..., 2] += 0.6
    solver.set_base_links_pos(lifted, links_idx=late.idx)

    # A sleeper keeps the contacts of the step it fell asleep, listed in the same order, so the getters report them
    # where they stood.
    boxes_contacts_pos = None
    is_boxes_asleep = False
    for _ in range(60):
        scene.step()
        contacts = [box.get_contacts() for box in (box_rest, box_hit)]
        if n_envs > 0:
            contacts_pos = [contact["position"][contact["valid_mask"]] for contact in contacts]
        else:
            contacts_pos = [contact["position"] for contact in contacts]
        if is_boxes_asleep:
            for contact_pos, contact_pos_prev in zip(contacts_pos, boxes_contacts_pos):
                assert_equal(contact_pos, contact_pos_prev)
        boxes_contacts_pos = contacts_pos
        is_boxes_asleep = qd_to_numpy(solver.dyn_state.entities.is_hibernated, boxes_idx).all()
    assert qd_to_numpy(solver.dyn_state.entities.is_hibernated, boxes_idx).all()
    # The bodies that landed first sleep while the one still falling does not.
    assert qd_to_numpy(solver.dyn_state.links.is_hibernated, multibody_bases_idx[:-1]).all()
    assert not qd_to_numpy(solver.dyn_state.links.is_hibernated, late.idx).any()
    # The sleepers stay frozen while the env keeps solving the body still falling: zero velocity, and forces held at
    # their values from the moment they fell asleep, since their island is left out of the solve. A sleeper resting on
    # the ground keeps reporting the support force balancing its weight.
    sleepers_force = [box.get_dofs_force() for box in (box_rest, box_hit)]
    sleepers_contact_force = [box.get_links_net_contact_force() for box in (box_rest, box_hit)]
    for _ in range(40):
        scene.step()
    for box, force, contact_force in zip((box_rest, box_hit), sleepers_force, sleepers_contact_force):
        assert_equal(box.get_dofs_velocity(), 0.0)
        assert_equal(box.get_dofs_force(), force)
        assert_equal(box.get_links_net_contact_force(), contact_force)
        assert_allclose(contact_force[..., 0, 2], -GRAVITY * box.get_mass(), tol=2e-3)
    rest_x0 = box_rest.get_pos()[..., 0]
    rest_z0 = box_rest.get_pos()[..., 2]

    # The contacts of the bodies that stay asleep through the strike are listed as they stood before it.
    is_base_asleep = qd_to_numpy(solver.dyn_state.links.is_hibernated, multibody_bases_idx).all(axis=-1)
    sleepers_links_idx = [idx for idx, is_asleep in zip(multibody_bases_idx, is_base_asleep) if is_asleep]
    contacts_before = multibody.get_contacts()

    box_hit.set_dofs_velocity([-2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    rest_z_at_wake = None
    for _ in range(30):
        scene.step()
        if rest_z_at_wake is None and not qd_to_numpy(solver.dyn_state.entities.is_hibernated, box_rest.idx).any():
            rest_z_at_wake = box_rest.get_pos()[..., 2]
    assert qd_to_numpy(solver.dyn_state.links.is_hibernated, sleepers_links_idx).all()
    sleepers_links_idx = torch.tensor(sleepers_links_idx, dtype=gs.tc_int, device=gs.device)
    sleepers_contacts = []
    for contacts in (contacts_before, multibody.get_contacts()):
        links_a, links_b = contacts["link_a"], contacts["link_b"]
        is_sleeper = (links_a[..., None] == sleepers_links_idx).any(dim=-1) | (
            links_b[..., None] == sleepers_links_idx
        ).any(dim=-1)
        if n_envs > 0:
            is_sleeper &= contacts["valid_mask"]
        sleepers_contacts.append((links_a[is_sleeper], links_b[is_sleeper], contacts["position"][is_sleeper]))
    for contacts_field, contacts_field0 in zip(sleepers_contacts[1], sleepers_contacts[0]):
        assert_equal(contacts_field, contacts_field0)

    # The struck box woke and slid, and the striker stopped against it. The box held its height the step it woke
    # because the ground contacts kept while it slept joined that solve.
    assert not qd_to_numpy(solver.dyn_state.entities.is_hibernated, box_rest.idx).any()
    assert (rest_z_at_wake > rest_z0 - 5e-4).all()
    rest_x1 = box_rest.get_pos()[..., 0]
    hit_x1 = box_hit.get_pos()[..., 0]
    assert (rest_x1 < rest_x0 - 1e-3).all()
    assert (hit_x1 > rest_x1).all()

    # The undisturbed entity's free bodies all settled and slept independently; disturbing one wakes only its island.
    assert qd_to_numpy(solver.dyn_state.links.is_hibernated, multibody_bases_idx).all()
    disturbed = multibody_bases[0]
    multibody.set_dofs_velocity(
        [2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dofs_idx_local=range(disturbed.dof_start - multibody.dof_start, disturbed.dof_end - multibody.dof_start),
    )
    assert not qd_to_numpy(solver.dyn_state.links.is_hibernated, disturbed.idx).any()
    assert qd_to_numpy(solver.dyn_state.links.is_hibernated, multibody_bases_idx[1:]).all()

    # A sleeping tree is left out of the mass solve rather than solved and thrown away, which is what makes the cost
    # follow what is awake. The solve is the only pass writing the smooth accelerations, so a sentinel written into
    # them comes back untouched for a sleeping tree of the entity and rewritten for its woken sibling.
    SENTINEL = -13.0
    sentinels = qd_to_numpy(solver.dyn_state.dofs.acc_smooth, copy=True)
    sentinels[disturbed.dof_start : disturbed.dof_end] = SENTINEL
    for link in multibody_bases[1:]:
        sentinels[link.dof_start : link.dof_end] = SENTINEL
    solver.dyn_state.dofs.acc_smooth.from_numpy(sentinels)
    scene.step()
    solved = qd_to_numpy(solver.dyn_state.dofs.acc_smooth)
    assert (solved[disturbed.dof_start : disturbed.dof_end] != SENTINEL).any()
    for link in multibody_bases[1:]:
        assert_allclose(solved[link.dof_start : link.dof_end], SENTINEL, tol=gs.EPS)


@pytest.mark.parametrize("n_envs", [0, 2])
def test_hibernation_wakeup_on_daisy_chain(show_viewer, n_envs):
    # Two welded bodies sleep as ONE island. Disturbing only box_a must wake the WHOLE island via the daisy chain, else
    # its coupled partner stays frozen and the weld is solved against a sleeping body. A weld is used (not a contact
    # stack, whose micro-settling keeps it awake); a separated third box is its own island and stays asleep.
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            use_hibernation=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, -4.0, 2.5),
            camera_lookat=(1.0, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    box_a = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.05),
        )
    )
    box_b = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.3, 0.0, 0.05),
        )
    )
    box_far = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(2.0, 0.0, 0.05),
        )
    )
    scene.build(n_envs=n_envs)

    solver = scene.rigid_solver

    solver.add_weld_constraint(box_a.base_link_idx, box_b.base_link_idx)

    for _ in range(50):
        scene.step()
    assert qd_to_numpy(solver.dyn_state.entities.is_hibernated, (box_a.idx, box_b.idx, box_far.idx)).all()

    box_a.base_link.apply_external_wrench([20.0, 0.0, 0.0])
    scene.step()
    assert not qd_to_numpy(solver.dyn_state.entities.is_hibernated, (box_a.idx, box_b.idx)).any()
    assert qd_to_numpy(solver.dyn_state.entities.is_hibernated, box_far.idx).all()


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_hibernation_repartitioning(show_viewer, n_envs):
    # Full lifecycle of hibernation and the partition together: two boxes sleep apart (2 islands); moving one onto the
    # other wakes it, it collides, and the stack sleeps as one merged island; moving a box off the hibernated stack
    # must wake the WHOLE merged island (else the stale daisy chain keeps re-connecting both); they then split back.
    GRAVITY = -9.81
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            use_hibernation=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -4.0, 2.5),
            camera_lookat=(0.0, 0.0, 0.15),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    box1 = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(-0.3, 0.0, 0.15),
        )
    )
    box2 = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.3, 0.0, 0.15),
        )
    )
    scene.build(n_envs=n_envs)

    solver = scene.rigid_solver
    boxes_idx = (box1.idx, box2.idx)

    for _ in range(60):
        scene.step()
        if qd_to_numpy(solver.dyn_state.entities.is_hibernated, boxes_idx).all():
            break
    assert qd_to_numpy(solver.dyn_state.entities.is_hibernated, boxes_idx).all()
    assert_equal(solver.island_state.n_islands, 2)

    box1_target = box2.get_pos()
    box1_target[..., :2] += 0.01
    box1_target[..., 2] = 0.3
    box1.set_pos(box1_target)
    assert not qd_to_numpy(solver.dyn_state.entities.is_hibernated, box1.idx).any()
    assert (box1.get_pos()[..., 2] > 0.2).all()

    for _ in range(30):
        scene.step()
    assert not qd_to_numpy(solver.dyn_state.entities.is_hibernated, boxes_idx).any()

    for _ in range(60):
        scene.step()
        if qd_to_numpy(solver.dyn_state.entities.is_hibernated, boxes_idx).all():
            break
    assert qd_to_numpy(solver.dyn_state.entities.is_hibernated, boxes_idx).all()
    assert_equal(solver.island_state.n_islands, 1)

    # The sleeping stack keeps the contact between its boxes, and the upper box keeps reporting the support force
    # balancing its weight.
    for _ in range(5):
        scene.step()
    assert qd_to_numpy(solver.dyn_state.entities.is_hibernated, box1.idx).all()
    assert box1.get_contacts(with_entity=box2, is_padded=True)["valid_mask"].any(dim=-1).all()
    assert_allclose(box1.get_links_net_contact_force()[..., 0, 2], -GRAVITY * box1.get_mass(), tol=2e-3)

    box1.set_pos([1.0, 0.0, 0.15])
    assert not qd_to_numpy(solver.dyn_state.entities.is_hibernated, boxes_idx).any()

    for _ in range(120):
        scene.step()
        if qd_to_numpy(solver.dyn_state.entities.is_hibernated, boxes_idx).all():
            break
    assert qd_to_numpy(solver.dyn_state.entities.is_hibernated, boxes_idx).all()
    assert_equal(solver.island_state.n_islands, 2)


def test_hibernation_moved_links_tracking(show_viewer):
    BOX_SIZE = 0.1
    CAMERA_HEIGHT = 1.0

    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            use_hibernation=True,
        ),
        vis_options=gs.options.VisOptions(
            rendered_envs_idx=[0],
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.5, -3.0, 2.0),
            camera_lookat=(0.5, 0.0, 0.3),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    box = scene.add_entity(
        gs.morphs.Box(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            pos=(0.0, 0.0, 0.5 * BOX_SIZE),
        )
    )
    block = scene.add_entity(
        gs.morphs.Box(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            pos=(-1.0, 0.0, 0.5 * BOX_SIZE),
            fixed=True,
        )
    )
    camera, camera_debug = (
        scene.add_camera(
            res=(9, 9),
            pos=(0.0, 0.0, CAMERA_HEIGHT),
            lookat=(0.0, 0.0, 0.0),
            up=(0.0, 1.0, 0.0),
            fov=2,
            debug=debug,
        )
        for debug in (False, True)
    )
    scene.build(n_envs=2)

    solver = scene.rigid_solver
    box_link_idx = box.base_link.idx
    links_is_box = [link.idx == box_link_idx for link in solver.links]
    tracker = solver.changelog.track(StateChange.GEOMETRY)
    assert tracker.get_moved_items() is None
    tracker.pull()

    scene.step()
    assert_equal(tracker.get_moved_items(), [links_is_box] * 2)
    for _ in range(29):
        scene.step()
    assert qd_to_numpy(solver.dyn_state.links.is_hibernated, box_link_idx).all()
    tracker.pull()

    # Nothing drawn is refreshed while every link sleeps
    camera.render()
    shape, *_ = solver.render_context.get_shapes()
    refreshes_tracker = scene.sim.render_context.track(shape, StateChange.GEOMETRY)
    refreshes_tracker.pull()
    scene.step()
    assert not tracker.get_moved_items().any()
    camera.render()
    assert not refreshes_tracker.is_modified()

    # A link counts as moved up to the step it falls asleep in, in its environment alone. A first image of another view
    # drawing the other environment meanwhile leaves its moves to the next read.
    box.set_dofs_velocity(1.5, dofs_idx_local=0, envs_idx=1)
    step_tracker = solver.changelog.track(StateChange.GEOMETRY)
    for i in range(50):
        step_tracker.pull()
        links_is_awake = qd_to_numpy(solver.dyn_state.links.is_hibernated, transpose=True) == 0
        scene.step()
        assert_equal(step_tracker.get_moved_items(), links_is_awake & links_is_box)
        if i == 1:
            camera_debug.render()
        if i in (0, 1):
            assert_equal(box.vgeoms[0].get_pos(), box.get_pos())
    assert qd_to_numpy(solver.dyn_state.links.is_hibernated, box_link_idx).all()
    links_is_moved = tracker.get_moved_items()
    assert links_is_moved[1, box_link_idx]
    assert_equal(links_is_moved.sum(), 1)

    # A setter moves links the steps leave at rest
    block.set_pos([0.0, 0.0, 1.5 * BOX_SIZE])
    scene.step()
    assert tracker.get_moved_items() is None
    _, depth, _, _ = camera.render(rgb=False, depth=True)
    assert_allclose(depth, CAMERA_HEIGHT - 2.0 * BOX_SIZE, atol=5e-6)
