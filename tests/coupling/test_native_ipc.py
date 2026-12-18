import copy
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

import trimesh

import quadrants as qd

import genesis as gs
from genesis.engine.couplers.native_ipc.contact_model import RCCAdhesiveContactModel, kernel_rehash_adhesion_slots
from genesis.engine.couplers.native_ipc.coupler import _build_auto_contact_tabular
from genesis.engine.ipc.adhesion import (
    func_adhesion_beta_rate,
    func_adhesion_normal_energy,
    func_adhesion_normal_gradient_hessian,
    func_adhesion_tangential_energy,
    func_adhesion_tangential_gradient_hessian,
    func_is_sticky_side,
    func_vertex_normal,
)
from genesis.engine.ipc.distance import (
    func_edge_edge_distance_flag,
    func_edge_edge_flagged_distance_sq,
    func_point_triangle_distance_flag,
    func_point_triangle_flagged_distance_sq,
)
from genesis.engine.ipc.friction import func_edge_edge_friction_frame, func_point_triangle_friction_frame
from genesis.utils.misc import qd_to_numpy

from ..utils.assertions import assert_allclose, assert_equal


def _export_cloth_grid(asset_tmp_path, name: str, n_side: int, span: float):
    xs = np.linspace(-0.5 * span, 0.5 * span, n_side)
    ys = np.linspace(-0.5 * span, 0.5 * span, n_side)
    verts = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=np.float64)
    faces = []
    for j in range(n_side - 1):
        for i in range(n_side - 1):
            v00 = j * n_side + i
            v10 = v00 + 1
            v01 = v00 + n_side
            v11 = v01 + 1
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])
    path = asset_tmp_path / f"{name}.obj"
    trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64)).export(str(path))
    corners = [0, n_side - 1, (n_side - 1) * n_side, n_side * n_side - 1]
    center = [(n_side // 2) * n_side + (n_side // 2)]
    return str(path), corners, center


@pytest.fixture(scope="session")
def cloth_grid_mesh(asset_tmp_path):
    return _export_cloth_grid(asset_tmp_path, "native_ipc_cloth_grid", n_side=9, span=0.4)


@pytest.fixture(scope="session")
def fine_cloth_grid_mesh(asset_tmp_path):
    return _export_cloth_grid(asset_tmp_path, "native_ipc_fine_cloth_grid", n_side=9, span=0.5)


@pytest.fixture(scope="session")
def cloth_strip_mesh(asset_tmp_path):
    xs = np.linspace(-0.05, 0.05, 11)
    ys = np.linspace(-0.01, 0.01, 3)
    verts = np.array([[x, y, 0.0] for y in ys for x in xs])
    faces = []
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            v00 = j * len(xs) + i
            faces.append([v00, v00 + 1, v00 + len(xs) + 1])
            faces.append([v00, v00 + len(xs) + 1, v00 + len(xs)])
    path = asset_tmp_path / "native_ipc_cloth_strip.obj"
    trimesh.Trimesh(vertices=verts, faces=np.array(faces)).export(str(path))
    return str(path)


@pytest.fixture(scope="session")
def parallel_gripper_mjcf():
    mjcf = ET.Element("mujoco", model="parallel_gripper")
    worldbody = ET.SubElement(mjcf, "worldbody")
    base = ET.SubElement(worldbody, "body", name="base", pos="0 0 0.25")
    for name, x_pos in (("left_finger", -0.10), ("right_finger", 0.10)):
        finger = ET.SubElement(base, "body", name=name, pos=f"{x_pos} 0 0")
        ET.SubElement(
            finger,
            "joint",
            name=f"{name}_slide",
            type="slide",
            axis="1 0 0",
            limited="true",
            range="-0.20 0.20",
            damping="1.0",
        )
        ET.SubElement(
            finger,
            "geom",
            type="box",
            size="0.02 0.14 0.04",
            mass="1.0",
        )
    return ET.tostring(mjcf, encoding="unicode")


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_center_pinned_cloth_self_collision(n_envs, show_viewer, fine_cloth_grid_mesh):
    N_STEPS = 45
    CLOTH_Z = 0.60
    ENV1_Z_OFFSET = 0.08

    mesh_path, corners, center = fine_cloth_grid_mesh

    scene = gs.Scene(
        coupler_options=gs.options.NativeIPCCouplerOptions(
            kappa=1e4,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -1.2, 0.55),
            camera_lookat=(0.0, 0.0, 0.35),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, CLOTH_Z),
            file=mesh_path,
        ),
        material=gs.materials.FEM.Cloth(
            bending="hinge",
            bending_E=1e6,
        ),
    )
    scene.build(n_envs=n_envs)

    if n_envs == 2:
        pos_env1 = cloth.get_verts_pos(envs_idx=[1])
        pos_env1[..., 2] += ENV1_Z_OFFSET
        cloth.set_verts_pos(pos_env1, envs_idx=[1])

    center_target = cloth.get_verts_pos()[..., center, :].clone()
    cloth.set_vertex_constraints(
        verts_idx_local=center,
        target_poss=center_target,
    )

    for _ in range(N_STEPS):
        scene.step()

    pos = cloth.get_verts_pos()
    assert torch.isfinite(pos).all()
    assert_allclose(pos[..., center, :], center_target, atol=1e-6)
    assert (pos[..., corners, 2] < pos[..., center, 2] - 0.15).all()
    assert (pos[..., 2] > 0.0).all()
    assert len(scene._sim._coupler.find_intersections()) == 0
    if n_envs == 2:
        assert (pos[1, center, 2] > pos[0, center, 2] + 0.05).all()


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_cloth_ground_contact_and_constraints(n_envs, show_viewer, cloth_grid_mesh):
    N_STEPS = 30
    CLOTH_A_Z = 0.08
    CLOTH_B_Z = 0.16
    CLOTH_C_Z = 0.35
    ENV1_Z_OFFSET = 0.08
    SOFT_TARGET_OFFSET = (0.0, 0.0, 0.08)

    mesh_path, corners, _ = cloth_grid_mesh

    scene = gs.Scene(
        coupler_options=gs.options.NativeIPCCouplerOptions(
            kappa=1e4,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.5, -1.5, 0.6),
            camera_lookat=(0.5, 0.0, 0.2),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    cloth_a = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, CLOTH_A_Z),
            file=mesh_path,
        ),
        material=gs.materials.FEM.Cloth(),
    )
    cloth_b = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, CLOTH_B_Z),
            file=mesh_path,
        ),
        material=gs.materials.FEM.Cloth(),
    )
    cloth_c = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(1.0, 0.0, CLOTH_C_Z),
            file=mesh_path,
        ),
        material=gs.materials.FEM.Cloth(),
    )
    scene.build(n_envs=n_envs)

    if n_envs == 2:
        pos_a1 = cloth_a.get_verts_pos(envs_idx=[1])
        pos_a1[..., 2] += ENV1_Z_OFFSET
        cloth_a.set_verts_pos(pos_a1, envs_idx=[1])
        pos_b1 = cloth_b.get_verts_pos(envs_idx=[1])
        pos_b1[..., 2] += ENV1_Z_OFFSET
        cloth_b.set_verts_pos(pos_b1, envs_idx=[1])

    hard_idx = corners[:2]
    soft_idx = corners[2:3]
    free_idx = corners[3:4]
    init_c = cloth_c.get_verts_pos()
    hard_target = init_c[..., hard_idx, :].clone()
    soft_target = init_c[..., soft_idx, :].clone()
    soft_target[..., 0] += SOFT_TARGET_OFFSET[0]
    soft_target[..., 1] += SOFT_TARGET_OFFSET[1]
    soft_target[..., 2] += SOFT_TARGET_OFFSET[2]
    cloth_c.set_vertex_constraints(
        verts_idx_local=hard_idx,
        target_poss=hard_target,
    )
    cloth_c.set_vertex_constraints(
        verts_idx_local=soft_idx,
        target_poss=soft_target,
        is_soft_constraint=True,
        stiffness=1e4,
    )

    for i_step in range(N_STEPS):
        scene.step()
        if i_step == 9 and n_envs == 2:
            assert (
                cloth_a.get_verts_pos(envs_idx=[1])[..., 2].mean()
                > cloth_a.get_verts_pos(envs_idx=[0])[..., 2].mean() + 0.05
            )

    pos_a = cloth_a.get_verts_pos()
    pos_b = cloth_b.get_verts_pos()
    pos_c = cloth_c.get_verts_pos()

    assert (pos_a[..., 2] > 0.0).all()
    assert (pos_b[..., 2] > pos_a[..., 2]).all()
    assert (pos_a[..., 2] < CLOTH_A_Z - 0.02).all()

    assert_allclose(pos_c[..., hard_idx, :], hard_target, atol=1e-6)
    assert (pos_c[..., free_idx, 2] < CLOTH_C_Z - 0.03).all()
    soft_dist = (pos_c[..., soft_idx, :] - soft_target).norm(dim=-1)
    assert (soft_dist < 0.5 * SOFT_TARGET_OFFSET[2]).all()
    assert len(scene._sim._coupler.find_intersections()) == 0


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_geometry_change_tracking_and_intersection_check(show_viewer, cloth_grid_mesh):
    N_ENVS = 2
    CLOTH_Z = 0.50
    BOX_Z = 0.25
    ENV1_Z_OFFSET = 0.10

    mesh_path, _, _ = cloth_grid_mesh

    scene = gs.Scene(
        coupler_options=gs.options.NativeIPCCouplerOptions(
            kappa=1e4,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.3, -1.2, 0.5),
            camera_lookat=(0.2, 0.0, 0.3),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, BOX_Z),
            fixed=True,
            size=(0.2, 0.2, 0.2),
        ),
    )
    dyn_box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.6, 0.0, BOX_Z),
            size=(0.1, 0.1, 0.1),
        ),
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, CLOTH_Z),
            file=mesh_path,
        ),
        material=gs.materials.FEM.Cloth(),
    )
    scene.build(n_envs=N_ENVS)

    pos_env1 = cloth.get_verts_pos(envs_idx=[1])
    pos_env1[..., 2] += ENV1_Z_OFFSET
    cloth.set_verts_pos(pos_env1, envs_idx=[1])
    dyn_box.set_pos([[0.6, 0.0, BOX_Z], [0.6, 0.0, BOX_Z + ENV1_Z_OFFSET]])
    for _ in range(3):
        scene.step()
    assert_allclose(
        cloth.get_verts_pos(envs_idx=[1])[..., 2] - cloth.get_verts_pos(envs_idx=[0])[..., 2],
        ENV1_Z_OFFSET,
        atol=1e-4,
    )

    cloth.set_verts_pos(cloth.get_verts_pos(envs_idx=[0]), envs_idx=[0])
    with pytest.raises(gs.GenesisException, match="after stepping has started"):
        scene.step()
    with pytest.raises(gs.GenesisException, match="after stepping has started"):
        scene.step()

    scene.reset(envs_idx=[0])
    pos_env0 = cloth.get_verts_pos(envs_idx=[0])
    pos_env0[..., 2] += 0.05
    cloth.set_verts_pos(pos_env0, envs_idx=[0])
    scene.step()
    assert (cloth.get_verts_pos(envs_idx=[0])[..., 2] > CLOTH_Z + 0.04).all()

    dyn_box.set_pos([[0.6, 0.0, BOX_Z + 0.05]], envs_idx=[0])
    with pytest.raises(gs.GenesisException, match="after stepping has started"):
        scene.step()

    scene.reset(envs_idx=[0])
    cloth.set_verts_pos(cloth.get_verts_pos(envs_idx=[1]), envs_idx=[1])
    with pytest.raises(gs.GenesisException, match="after stepping has started"):
        scene.step()

    scene.reset()
    intersecting_pos = cloth.get_verts_pos(envs_idx=[0])
    intersecting_pos[..., 2] = BOX_Z
    cloth.set_verts_pos(intersecting_pos, envs_idx=[0])
    with pytest.raises(gs.GenesisException, match="edge-triangle intersection"):
        scene.step()


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("has_ground", [True, False])
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_static_rigid_proxy_cloth_drape(has_ground, show_viewer, cloth_grid_mesh):
    N_STEPS = 30
    BOX_Z = 0.10
    BOX_HALF = 0.08
    CLOTH_Z = 0.24

    mesh_path, corners, center = cloth_grid_mesh

    scene = gs.Scene(
        coupler_options=gs.options.NativeIPCCouplerOptions(
            kappa=1e4,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -0.9, 0.45),
            camera_lookat=(0.0, 0.0, 0.15),
        ),
        show_viewer=show_viewer,
    )
    if has_ground:
        scene.add_entity(
            morph=gs.morphs.Plane(),
        )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, BOX_Z),
            fixed=True,
            size=(2.0 * BOX_HALF, 2.0 * BOX_HALF, 2.0 * BOX_HALF),
        ),
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, CLOTH_Z),
            file=mesh_path,
        ),
        material=gs.materials.FEM.Cloth(
            bending="hinge",
            bending_E=1e6,
        ),
    )
    scene.build(n_envs=2)

    assert not scene._sim._coupler.has_moving_rigid_coupling
    for _ in range(N_STEPS):
        scene.step()

    pos = cloth.get_verts_pos()
    assert torch.isfinite(pos).all()
    # Center rests on top of the static box while outer corners drape below its top face
    assert (pos[:, center, 2] > BOX_Z + BOX_HALF - 5e-3).all()
    assert (pos[:, corners, 2] < BOX_Z + BOX_HALF - 0.02).all()
    assert len(scene._sim._coupler.find_intersections()) == 0


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_moving_rigid_cloth_two_way_coupling(n_envs, show_viewer, cloth_grid_mesh):
    N_STEPS = 35
    DT = 1e-2
    GRAVITY = -9.81
    CLOTH_Z = 0.40
    BOX_HALF_Z = 0.06
    BOX_Z = 0.54
    ENV1_BOX_Z = 0.60

    mesh_path, corners, _ = cloth_grid_mesh

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, GRAVITY),
        ),
        coupler_options=gs.options.NativeIPCCouplerOptions(
            kappa=1e4,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -1.0, 0.55),
            camera_lookat=(0.0, 0.0, 0.35),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, CLOTH_Z),
            file=mesh_path,
        ),
        material=gs.materials.FEM.Cloth(
            bending="hinge",
            bending_E=1e6,
        ),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, BOX_Z),
            size=(2.0 * BOX_HALF_Z, 2.0 * BOX_HALF_Z, 2.0 * BOX_HALF_Z),
        ),
        material=gs.materials.Rigid(
            rho=500.0,
        ),
    )
    scene.build(n_envs=n_envs)

    corner_pos = cloth.get_verts_pos()[..., corners, :].clone()
    cloth.set_vertex_constraints(
        verts_idx_local=corners,
        target_poss=corner_pos,
    )
    if n_envs == 2:
        box.set_pos([[0.0, 0.0, ENV1_BOX_Z]], envs_idx=[1])

    for _ in range(N_STEPS):
        scene.step()

    box_pos = box.get_pos()
    cloth_pos = cloth.get_verts_pos()
    cloth_min_z = cloth_pos[..., 2].min(dim=-1).values
    box_bottom_z = box_pos[..., 2] - BOX_HALF_Z

    assert_allclose(cloth_pos[..., corners, :], corner_pos, atol=1e-6)
    assert (cloth_min_z < CLOTH_Z - 0.08).all()
    # Unsupported box would have hit the ground plane (z = 0); cloth must stay clear of the ground and hold the box up.
    free_fall_bottom_z = (BOX_Z - BOX_HALF_Z) + 0.5 * GRAVITY * (N_STEPS * DT) ** 2
    assert free_fall_bottom_z < 0.0
    ground_clearance = scene._sim._coupler.options.d_hat
    assert (cloth_min_z > ground_clearance).all()
    assert (box_bottom_z > cloth_min_z).all()
    if n_envs == 2:
        box_pos_0 = box.get_pos(envs_idx=[0])
        box_pos_1 = box.get_pos(envs_idx=[1])
        assert ((box_pos_0[..., 2] - box_pos_1[..., 2]).abs() > 5e-3).all()
    assert len(scene._sim._coupler.find_intersections()) == 0


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_articulated_gripper_cloth_interaction(show_viewer, cloth_grid_mesh, parallel_gripper_mjcf):
    N_ENVS = 2
    N_STEPS = 30

    mesh_path, _, _ = cloth_grid_mesh

    scene = gs.Scene(
        coupler_options=gs.options.NativeIPCCouplerOptions(
            kappa=1e4,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -1.0, 0.45),
            camera_lookat=(0.0, 0.0, 0.28),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    gripper = scene.add_entity(
        morph=gs.morphs.MJCF(
            file=parallel_gripper_mjcf,
        ),
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, 0.35),
            euler=(0.0, 90.0, 0.0),
            file=mesh_path,
        ),
        material=gs.materials.FEM.Cloth(
            bending="hinge",
            bending_E=1e6,
        ),
    )
    scene.build(n_envs=N_ENVS)

    init_cloth = cloth.get_verts_pos(envs_idx=[0])[0]
    top_mask = init_cloth[:, 2] > init_cloth[:, 2].max() - 1e-4
    top_idx = torch.nonzero(top_mask, as_tuple=False)[..., 0].tolist()
    top_target = cloth.get_verts_pos()[:, top_idx, :].clone()
    band_mask = (init_cloth[:, 2] >= 0.20) & (init_cloth[:, 2] <= 0.30) & (init_cloth[:, 1].abs() <= 0.14)
    band_idx = torch.nonzero(band_mask, as_tuple=False)[..., 0].tolist()
    cloth.set_vertex_constraints(
        verts_idx_local=top_idx,
        target_poss=top_target,
    )

    gripper.set_dofs_kp([200.0, 200.0])
    gripper.set_dofs_kv([20.0, 20.0])
    # Env 0 pushes the hanging cloth toward +x with the left finger, and env 1 pushes toward -x with the right finger
    gripper.control_dofs_position([[0.15, 0.08], [-0.08, -0.15]])

    for _ in range(N_STEPS):
        scene.step()

    cloth_pos_0 = cloth.get_verts_pos(envs_idx=[0])
    cloth_pos_1 = cloth.get_verts_pos(envs_idx=[1])
    left_face_x_env0 = gripper.get_link("left_finger").get_pos(envs_idx=[0])[..., 0] + 0.02
    right_face_x_env1 = gripper.get_link("right_finger").get_pos(envs_idx=[1])[..., 0] - 0.02

    assert_allclose(cloth.get_verts_pos()[:, top_idx, :], top_target, atol=1e-6)
    assert cloth_pos_0[:, band_idx, 0].mean() > 0.02
    assert cloth_pos_1[:, band_idx, 0].mean() < -0.02
    assert (cloth_pos_0[:, band_idx, 0] > left_face_x_env0[:, None] - 5e-3).all()
    assert (cloth_pos_1[:, band_idx, 0] < right_face_x_env1[:, None] + 5e-3).all()
    assert len(scene._sim._coupler.find_intersections()) == 0


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("backend", [gs.cpu])
def test_options_validation_and_inactive_without_cloth(show_viewer, tmp_path):
    N_STEPS = 40
    BOX_HALF_Z = 0.05

    for invalid_rigid_options in (
        gs.options.RigidOptions(
            friction_cone=gs.friction_cone.elliptic,
        ),
        gs.options.RigidOptions(
            constraint_solver=gs.constraint_solver.CG,
        ),
        gs.options.RigidOptions(
            use_hibernation=True,
        ),
        gs.options.RigidOptions(
            noslip_iterations=2,
        ),
    ):
        with pytest.raises(gs.GenesisException, match="Incompatible RigidOptions"):
            gs.Scene(
                rigid_options=invalid_rigid_options,
                coupler_options=gs.options.NativeIPCCouplerOptions(),
                show_viewer=show_viewer,
            )

    # A cloth with a degenerate triangle fails the build halfway, which reports it and leaves the scene destroyable
    degenerate_file = str(tmp_path / "degenerate_cloth.obj")
    trimesh.Trimesh(
        [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.2, 0.0, 0.0)], [(0, 1, 2), (0, 1, 3)]
    ).export(degenerate_file)
    scene = gs.Scene(coupler_options=gs.options.NativeIPCCouplerOptions(), show_viewer=show_viewer)
    scene.add_entity(morph=gs.morphs.Mesh(file=degenerate_file), material=gs.materials.FEM.Cloth())
    with pytest.raises(gs.GenesisException, match="positive area"):
        scene.build()
    scene.destroy()

    scene = gs.Scene(
        coupler_options=gs.options.NativeIPCCouplerOptions(),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -0.8, 0.35),
            camera_lookat=(0.0, 0.0, 0.15),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.25),
            size=(2.0 * BOX_HALF_Z, 2.0 * BOX_HALF_Z, 2.0 * BOX_HALF_Z),
        ),
    )
    scene.build(n_envs=2)

    for _ in range(N_STEPS):
        scene.step()

    assert_allclose(box.get_pos()[..., 2], BOX_HALF_Z, atol=2e-3)
    assert_equal(box.get_pos(envs_idx=[0]), box.get_pos(envs_idx=[1]))


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("is_reversed", [False, True])
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_same_process_plane_and_bending_variants(is_reversed, show_viewer, cloth_grid_mesh):
    N_STEPS = 30
    DT = 1e-2
    GRAVITY = -9.81
    BOX_HALF = 0.08
    LOW_BOX_Z = 0.04
    MOVING_CLOTH_Z = 0.40
    MOVING_BOX_HALF = 0.06
    MOVING_BOX_Z = 0.54

    mesh_path, corners, _ = cloth_grid_mesh

    # Scenes built one after the other in one process must each run their own kernels. The two drapes share every
    # handler type and differ in their ground plane alone. The moving box adds quadratic bending and screw-path proxies.
    scenes_kind = ["groundless_drape", "ground_drape", "moving_box"]
    if is_reversed:
        scenes_kind.reverse()
    for scene_kind in scenes_kind:
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=DT,
                gravity=(0.0, 0.0, GRAVITY),
            ),
            coupler_options=gs.options.NativeIPCCouplerOptions(
                kappa=1e4,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(0.0, -1.0, 0.5),
                camera_lookat=(0.0, 0.0, 0.2),
            ),
            show_viewer=show_viewer,
        )
        if scene_kind != "groundless_drape":
            scene.add_entity(
                morph=gs.morphs.Plane(),
            )
        if scene_kind == "moving_box":
            cloth = scene.add_entity(
                morph=gs.morphs.Mesh(
                    pos=(0.0, 0.0, MOVING_CLOTH_Z),
                    file=mesh_path,
                ),
                material=gs.materials.FEM.Cloth(
                    bending="quadratic",
                    bending_E=1e6,
                ),
            )
            box = scene.add_entity(
                morph=gs.morphs.Box(
                    pos=(0.0, 0.0, MOVING_BOX_Z),
                    size=(2.0 * MOVING_BOX_HALF, 2.0 * MOVING_BOX_HALF, 2.0 * MOVING_BOX_HALF),
                ),
                material=gs.materials.Rigid(
                    rho=500.0,
                ),
            )
        else:
            scene.add_entity(
                morph=gs.morphs.Box(
                    pos=(0.0, 0.0, LOW_BOX_Z),
                    fixed=True,
                    size=(2.0 * BOX_HALF, 2.0 * BOX_HALF, 2.0 * BOX_HALF),
                ),
            )
            cloth = scene.add_entity(
                morph=gs.morphs.Mesh(
                    pos=(0.0, 0.0, LOW_BOX_Z + 0.14),
                    file=mesh_path,
                ),
                material=gs.materials.FEM.Cloth(
                    bending="hinge",
                    bending_E=1e6,
                ),
            )
        scene.build(n_envs=2)
        if scene_kind == "moving_box":
            cloth.set_vertex_constraints(
                verts_idx_local=corners,
                target_poss=cloth.get_verts_pos()[..., corners, :].clone(),
            )
        for _ in range(N_STEPS):
            scene.step()

        cloth_pos = cloth.get_verts_pos()
        assert torch.isfinite(cloth_pos).all()
        cloth_min_z = cloth_pos[..., 2].min(dim=-1).values
        assert len(scene._sim._coupler.find_intersections()) == 0
        if scene_kind == "ground_drape":
            # The corners draped over the low box reach the ground, which stops them
            assert (cloth_min_z > 0.0).all()
        elif scene_kind == "groundless_drape":
            assert (cloth_min_z < -0.02).all()
        else:
            # The box falls onto the pinned cloth, which sags under it and holds it well above its free fall, clear of
            # the ground
            box_bottom_z = box.get_pos()[..., 2] - MOVING_BOX_HALF
            free_fall_bottom_z = (MOVING_BOX_Z - MOVING_BOX_HALF) + 0.5 * GRAVITY * (N_STEPS * DT) ** 2
            assert (cloth_min_z < MOVING_CLOTH_Z - 0.2).all()
            assert (box_bottom_z > free_fall_bottom_z + 0.05).all()
            assert (box_bottom_z > cloth_min_z).all()
            assert (cloth_min_z > 0.0).all()
        scene.destroy()


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("has_adhesion", [False, True])
@pytest.mark.parametrize("backend", [gs.cpu])
def test_swept_growth_preserves_friction_snapshot(has_adhesion, show_viewer, cloth_grid_mesh):
    """Verify growing live contact pairs mid-step preserves the substep-frozen friction snapshot."""
    mesh_path, _, _ = cloth_grid_mesh
    # The frozen pairs carry their adhesion intensity along with their friction, bonded from their first contact
    tabular = gs.options.ContactTabular()
    tabular.default_model(
        friction_rate=0.5,
        resistance=1e4,
        adhesion=gs.options.Adhesion(Cn=0.5, beta0=1.0) if has_adhesion else None,
    )
    scene = gs.Scene(
        coupler_options=gs.options.NativeIPCCouplerOptions(contact_tabular=tabular),
        show_viewer=show_viewer,
    )
    scene.add_entity(morph=gs.morphs.Plane())
    cloth_low = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.02), file=mesh_path),
        material=gs.materials.FEM.Cloth(),
    )
    cloth_high = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.0225), file=mesh_path),
        material=gs.materials.FEM.Cloth(),
    )
    scene.build(n_envs=0)
    scene.step()

    cs = scene._sim._coupler._contact_system
    n_pairs_before = qd_to_numpy(cs.lagged_pairs.n_pairs, copy=True)
    n_pt = int(n_pairs_before[0])
    assert n_pt > 0
    pt_idx_before = qd_to_numpy(cs.lagged_pairs.pt_idx, copy=True)[:n_pt]
    pt_force_before = qd_to_numpy(cs.lagged_pairs.pt_normal_force, copy=True)[:n_pt]
    assert (pt_force_before > 0.0).any()
    if has_adhesion:
        pt_beta_before = qd_to_numpy(cs.lagged_pairs.pt_beta, copy=True)[:n_pt]
        assert (pt_beta_before > 0.0).any()

    old_capacity = cs.pairs.pt_idx.shape[0]
    old_lagged_pairs = cs.lagged_pairs
    summary = qd_to_numpy(cs.broad_phase.sub_pairs.summary, copy=True)
    summary[4] = old_capacity + 1
    cs.broad_phase.sub_pairs.summary.from_numpy(summary)
    cs.grow_search()

    assert cs.pairs.pt_idx.shape[0] > old_capacity
    assert cs.lagged_pairs is old_lagged_pairs
    assert_equal(qd_to_numpy(cs.lagged_pairs.n_pairs), n_pairs_before)
    assert_equal(qd_to_numpy(cs.lagged_pairs.pt_idx)[:n_pt], pt_idx_before)
    assert_equal(qd_to_numpy(cs.lagged_pairs.pt_normal_force)[:n_pt], pt_force_before)
    if has_adhesion:
        assert_equal(qd_to_numpy(cs.lagged_pairs.pt_beta)[:n_pt], pt_beta_before)

    cs.ensure_lagged_capacity()
    assert cs.lagged_pairs.pt_idx.shape[0] == cs.pairs.pt_idx.shape[0]

    scene.step()
    assert torch.isfinite(cloth_low.get_verts_pos()).all()
    assert torch.isfinite(cloth_high.get_verts_pos()).all()
    assert len(scene._sim._coupler.find_intersections()) == 0


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("is_edge_edge", [False, True])
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_adhesion_energy_derivatives(is_edge_edge):
    N_SAMPLES = 30
    FD_STEP = 1e-6
    D_HAT = 0.3
    C_N = 0.7
    C_T = 0.4
    DT = 0.5

    @qd.kernel
    def kernel_adhesion_derivatives(
        positions: qd.types.ndarray(),
        positions_lagged: qd.types.ndarray(),
        betas: qd.types.ndarray(),
        rest_gap_ratios: qd.types.ndarray(),
        distances_sq: qd.types.ndarray(),
        distance_sq_gradients: qd.types.ndarray(),
        energies: qd.types.ndarray(),
        gradients: qd.types.ndarray(),
        hessians: qd.types.ndarray(),
        d_hat: float,
        c_n: float,
        c_t: float,
        dt: float,
        is_edge_edge: qd.template(),
    ):
        for i_s, i_e in qd.ndrange(positions.shape[0], positions.shape[1]):
            x = [qd.Vector([positions[i_s, i_e, k, i] for i in qd.static(range(3))]) for k in qd.static(range(4))]
            x0 = [qd.Vector([positions[i_s, 0, k, i] for i in qd.static(range(3))]) for k in qd.static(range(4))]
            x_lagged = [
                qd.Vector([positions_lagged[i_s, k, i] for i in qd.static(range(3))]) for k in qd.static(range(4))
            ]
            # The closest features are those of the unperturbed stencil, so that the distance is smooth around it
            distance_sq0 = gs.qd_float(0.0)
            distance_sq = gs.qd_float(0.0)
            distance_sq_gradient = qd.Vector.zero(gs.qd_float, 12)
            basis = qd.Matrix.zero(gs.qd_float, 3, 2)
            weights = qd.Vector.zero(gs.qd_float, 4)
            if qd.static(is_edge_edge):
                flag = func_edge_edge_distance_flag(x0[0], x0[1], x0[2], x0[3], parallel_tolerance=1e-6)
                distance_sq0, _ = func_edge_edge_flagged_distance_sq(flag, x0[0], x0[1], x0[2], x0[3])
                distance_sq, distance_sq_gradient = func_edge_edge_flagged_distance_sq(flag, x[0], x[1], x[2], x[3])
                basis, weights = func_edge_edge_friction_frame(x_lagged[0], x_lagged[1], x_lagged[2], x_lagged[3])
            else:
                flag = func_point_triangle_distance_flag(x0[0], x0[1], x0[2], x0[3])
                distance_sq0, _ = func_point_triangle_flagged_distance_sq(flag, x0[0], x0[1], x0[2], x0[3])
                distance_sq, distance_sq_gradient = func_point_triangle_flagged_distance_sq(
                    flag, x[0], x[1], x[2], x[3]
                )
                basis, weights = func_point_triangle_friction_frame(x_lagged[0], x_lagged[1], x_lagged[2], x_lagged[3])
            rest_gap = rest_gap_ratios[i_s] * qd.sqrt(distance_sq0)
            displacements = qd.Matrix.rows([x[k] - x_lagged[k] for k in qd.static(range(4))])
            gradient_n, hessian_n = func_adhesion_normal_gradient_hessian(
                distance_sq, distance_sq_gradient, betas[i_s], rest_gap, d_hat, c_n, dt
            )
            gradient_t, hessian_t = func_adhesion_tangential_gradient_hessian(
                basis, weights, displacements, betas[i_s], d_hat, c_t, dt
            )
            distances_sq[i_s, i_e] = distance_sq
            energies[i_s, i_e, 0] = func_adhesion_normal_energy(distance_sq, betas[i_s], rest_gap, d_hat, c_n, dt)
            energies[i_s, i_e, 1] = func_adhesion_tangential_energy(
                basis, weights, displacements, betas[i_s], d_hat, c_t, dt
            )
            for i in qd.static(range(12)):
                distance_sq_gradients[i_s, i_e, i] = distance_sq_gradient[i]
                gradients[i_s, i_e, 0, i] = gradient_n[i]
                gradients[i_s, i_e, 1, i] = gradient_t[i]
                for j in qd.static(range(12)):
                    hessians[i_s, i_e, 0, i, j] = hessian_n[i, j]
                    hessians[i_s, i_e, 1, i, j] = hessian_t[i, j]

    rng = np.random.default_rng(0)
    positions0 = rng.uniform(-0.5, 0.5, (N_SAMPLES, 4, 3))
    positions_lagged = positions0 + rng.uniform(-0.05, 0.05, (N_SAMPLES, 4, 3))
    betas = rng.uniform(0.2, 1.0, N_SAMPLES)
    # Rest gaps below, at and above the distance of the unperturbed stencil
    rest_gap_ratios = np.tile([0.6, 1.0, 1.5], N_SAMPLES // 3)
    # Central differences: the unperturbed stencil, then each coordinate moved forward and backward
    offsets = np.zeros((25, 12))
    offsets[1::2] = FD_STEP * np.eye(12)
    offsets[2::2] = -FD_STEP * np.eye(12)
    positions = positions0[:, None] + offsets.reshape((1, 25, 4, 3))
    distances_sq = np.zeros((N_SAMPLES, 25))
    distance_sq_gradients = np.zeros((N_SAMPLES, 25, 12))
    energies = np.zeros((N_SAMPLES, 25, 2))
    gradients = np.zeros((N_SAMPLES, 25, 2, 12))
    hessians = np.zeros((N_SAMPLES, 25, 2, 12, 12))
    kernel_adhesion_derivatives(
        positions,
        positions_lagged,
        betas,
        rest_gap_ratios,
        distances_sq,
        distance_sq_gradients,
        energies,
        gradients,
        hessians,
        D_HAT,
        C_N,
        C_T,
        DT,
        is_edge_edge,
    )

    gradients_fd = (energies[:, 1::2] - energies[:, 2::2]).swapaxes(1, 2) / (2.0 * FD_STEP)
    hessians_fd = (gradients[:, 1::2] - gradients[:, 2::2]).transpose((0, 2, 3, 1)) / (2.0 * FD_STEP)
    distance_sq_hessians_fd = (distance_sq_gradients[:, 1::2] - distance_sq_gradients[:, 2::2]).swapaxes(1, 2)
    distance_sq_hessians_fd /= 2.0 * FD_STEP
    assert_allclose(gradients[:, 0], gradients_fd, tol=1e-10)
    # The normal Hessian leaves out the curvature of the distance, f'(D) (Hess D - grad D grad D^T / (2 D)) for the
    # normal energy f(D) = k (sqrt(D) - d*)^2, which vanishes at the rest gap
    distance_sq_gradient0 = distance_sq_gradients[:, 0]
    distance_sq_outers = distance_sq_gradient0[:, :, None] * distance_sq_gradient0[:, None, :]
    curvatures = distance_sq_hessians_fd - distance_sq_outers / (2.0 * distances_sq[:, 0, None, None])
    d_energy_n = DT**2 * C_N / (2.0 * D_HAT) * betas**2 * (1.0 - rest_gap_ratios)
    assert_allclose(hessians[:, 0, 0] + d_energy_n[:, None, None] * curvatures, hessians_fd[:, 0], tol=2e-10)
    assert_allclose(hessians[1::3, 0, 0], hessians_fd[1::3, 0], tol=2e-10)
    assert_allclose(hessians[:, 0, 1], hessians_fd[:, 1], tol=1e-10)
    eigenvalues = np.linalg.eigvalsh(hessians[:, 0])
    assert (eigenvalues.min(axis=-1) >= -2e-15 * np.abs(eigenvalues).max(axis=-1)).all()


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_adhesion_beta_rate():
    N_SAMPLES = 64
    N_RESTS = 4
    THICKNESS = 1.8e-4
    D_HAT = 1.8e-4

    @qd.kernel
    def kernel_beta_rate(inputs: qd.types.ndarray(), rates: qd.types.ndarray()):
        for i_s in range(inputs.shape[0]):
            rates[i_s] = func_adhesion_beta_rate(
                inputs[i_s, 0],
                inputs[i_s, 1],
                inputs[i_s, 2],
                inputs[i_s, 3],
                inputs[i_s, 4],
                inputs[i_s, 5],
                inputs[i_s, 6],
                inputs[i_s, 7],
                inputs[i_s, 8],
                inputs[i_s, 9],
                inputs[i_s, 10],
                inputs[i_s, 11],
                inputs[i_s, 12],
                inputs[i_s, 13],
            )

    rng = np.random.default_rng(0)
    rest_gap = THICKNESS + 0.5 * D_HAT
    distance_mid = THICKNESS + 0.5 * D_HAT
    distance = rng.uniform(THICKNESS, THICKNESS + D_HAT, N_SAMPLES)
    slip_sq = rng.uniform(0.0, 0.5 * D_HAT, N_SAMPLES) ** 2
    beta = rng.uniform(0.0, 1.0, N_SAMPLES)
    barrier_d_energy = -(10.0 ** rng.uniform(4.0, 7.5, N_SAMPLES))
    barrier_d_energy_mid = -(10.0 ** rng.uniform(4.0, 7.5, N_SAMPLES))
    c_n = rng.uniform(0.5, 1.0, N_SAMPLES)
    c_t = rng.uniform(0.5, 1.0, N_SAMPLES)
    retention = rng.uniform(0.2, 1.5, N_SAMPLES)
    relaxation = rng.uniform(50.0, 150.0, N_SAMPLES)
    growth = rng.uniform(0.5, 2.0, N_SAMPLES)
    compression_saturation = rng.uniform(0.0, 0.5, N_SAMPLES) * (np.arange(N_SAMPLES) % 2)
    # A barrier of zero compression at the middle of the band disables the growth
    barrier_d_energy_mid[::4] = 0.0
    # Pairs at rest: at the rest gap, without slip, fully engaged and compressed by the barrier
    distance[-N_RESTS:] = rest_gap
    slip_sq[-N_RESTS:] = 0.0
    beta[-N_RESTS:] = 1.0
    inputs = np.stack(
        (
            distance,
            slip_sq,
            beta,
            np.full(N_SAMPLES, rest_gap),
            np.full(N_SAMPLES, distance_mid),
            barrier_d_energy,
            barrier_d_energy_mid,
            np.full(N_SAMPLES, D_HAT),
            c_n,
            c_t,
            retention,
            relaxation,
            growth,
            compression_saturation,
        ),
        axis=-1,
    )
    rates = np.zeros(N_SAMPLES)
    kernel_beta_rate(inputs, rates)

    stretch = distance - rest_gap
    opening = 4.0 * (stretch / D_HAT) ** 2
    sliding = 4.0 * (c_t / c_n) * slip_sq / D_HAT**2
    compression = -2.0 * distance * D_HAT * barrier_d_energy - c_n / D_HAT * beta**2 * stretch
    compression_mid = -2.0 * distance_mid * D_HAT * barrier_d_energy_mid
    has_growth_mask = compression_mid > 0.0
    growth_rates = np.zeros(N_SAMPLES)
    growth_rates[has_growth_mask] = (
        100.0
        * growth[has_growth_mask]
        / compression_mid[has_growth_mask]
        * np.maximum(compression - beta * compression_saturation, 0.0)[has_growth_mask]
    )
    rates_ref = np.where(
        compression < 0.0,
        10.0 / relaxation * np.minimum(retention - beta * (opening + sliding), 0.0),
        growth_rates + 10.0 / relaxation * np.minimum(retention - beta * sliding, 0.0),
    )
    assert_allclose(rates, rates_ref, tol=5e-15)
    # At rest, nothing decays: the rate is the growth alone, zero without a compression of reference
    assert_allclose(rates[-N_RESTS:], growth_rates[-N_RESTS:], tol=1e-15)
    assert_equal(rates[-N_RESTS:][~has_growth_mask[-N_RESTS:]], 0.0)


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_adhesion_sticky_side():
    ALIGNMENT_MIN = 0.1
    NORM_RATIO_MIN = 1e-6

    @qd.kernel
    def kernel_sticky_side(
        masks: qd.types.ndarray(),
        stencils: qd.types.ndarray(),
        normal_sums: qd.types.ndarray(),
        normal_norm_sums: qd.types.ndarray(),
        normals: qd.types.ndarray(),
        is_sticky: qd.types.ndarray(),
        alignment_min: float,
        norm_ratio_min: float,
    ):
        for i_s in range(masks.shape[0]):
            x = [qd.Vector([stencils[i_s, k, i] for i in qd.static(range(3))]) for k in qd.static(range(4))]
            normal_sum = qd.Vector([normal_sums[i_s, i] for i in qd.static(range(3))])
            normal = func_vertex_normal(normal_sum, normal_norm_sums[i_s], norm_ratio_min)
            is_sticky[i_s] = func_is_sticky_side(masks[i_s], x[0], x[1], x[2], x[3], normal, alignment_min)
            for i in qd.static(range(3)):
                normals[i_s, i] = normal[i]

    rng = np.random.default_rng(0)
    triangle = rng.uniform(-1.0, 1.0, (3, 3))
    triangle_normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    triangle_normal /= np.linalg.norm(triangle_normal)
    tangent = np.cross(triangle_normal, rng.normal(size=3))
    tangent /= np.linalg.norm(tangent)
    # Engaged faces (point, triangle) in the order of the bits of the mask: the point lies on the side of the triangle,
    # its unit normal facing the triangle for a positive face, tilted away from the normal of the triangle
    sides = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    points = triangle.mean(axis=0) + 0.3 * sides[:, 1, None] * triangle_normal + 0.1 * tangent
    normals_facing = -np.cos(0.5) * (sides[:, 0] * sides[:, 1])[:, None] * triangle_normal + np.sin(0.5) * tangent
    # The point on either side of the triangle, its normal almost in the plane of the triangle, on either side of it, or
    # zero, the normals of its faces cancelling out
    points_edge_on = np.repeat(points[:2], 3, axis=0)
    alignments = np.tile([0.05, -0.05, 0.0], 2)
    normals_edge_on = alignments[:, None] * triangle_normal + np.sqrt(1.0 - alignments**2)[:, None] * tangent
    normals_edge_on[alignments == 0.0] = 0.0
    # A triangle of zero area, then a point in the plane of the triangle
    stencils_degenerate = np.array(
        [
            [[0.2, 0.3, 0.4], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
            [[0.2, 0.3, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        ]
    )
    stencils_case = np.concatenate(
        (
            np.concatenate((points[:, None], np.broadcast_to(triangle, (4, 3, 3))), axis=1),
            np.concatenate((points_edge_on[:, None], np.broadcast_to(triangle, (6, 3, 3))), axis=1),
            stencils_degenerate,
        )
    )
    normals_case = np.concatenate((normals_facing, normals_edge_on, np.tile([0.0, 0.0, 1.0], (2, 1))))
    # Each vertex sums the normals of three faces, those of the edge-on point with a zero normal cancelling out, and
    # those of the degenerate stencils barely above the cancellation threshold
    normal_norm_sums_case = np.full(len(stencils_case), 3.0)
    normal_sums_case = 3.0 * normals_case
    normal_sums_case[4:10][alignments == 0.0] = 1e-6 * tangent
    normal_sums_case[10:] = 4e-6 * normals_case[10:]

    # Every mask against every stencil
    n_cases = len(stencils_case)
    masks = np.repeat(np.arange(16, dtype=np.int32), n_cases)
    stencils = np.tile(stencils_case, (16, 1, 1))
    normal_sums = np.tile(normal_sums_case, (16, 1))
    normal_norm_sums = np.tile(normal_norm_sums_case, 16)
    normals = np.zeros((len(masks), 3))
    is_sticky = np.zeros(len(masks), dtype=np.int32)
    kernel_sticky_side(
        masks, stencils, normal_sums, normal_norm_sums, normals, is_sticky, ALIGNMENT_MIN, NORM_RATIO_MIN
    )

    # The engaged face of the triangle from the sign of the oriented volume of the stencil, and that of the point from
    # its normal against the direction from the point to the plane of the triangle, opposite to the volume times the
    # normal of the triangle, both faces of the point being required where its normal is edge-on
    normals_ref = np.tile(normals_case, (16, 1))
    edges = stencils[:, 2:] - stencils[:, 1:2]
    plane_normals = np.cross(edges[:, 0], edges[:, 1])
    volumes = np.linalg.det(np.stack((edges[:, 0], edges[:, 1], stencils[:, 0] - stencils[:, 1]), axis=1))
    is_degenerate = np.abs(volumes) < 1e-12
    is_side_t_negative = volumes < 0.0
    is_side_p_negative = (normals_ref * plane_normals).sum(axis=-1) * volumes > 0.0
    plane_normals_norm = np.linalg.norm(plane_normals, axis=-1)
    alignments_ref = (normals_ref * plane_normals).sum(axis=-1) / np.where(is_degenerate, 1.0, plane_normals_norm)
    is_edge_on = np.abs(alignments_ref) <= ALIGNMENT_MIN
    bits = (masks[:, None] >> np.arange(4)) & 1
    rows = np.arange(len(masks))
    is_sticky_ref = np.where(
        is_edge_on,
        bits[rows, is_side_t_negative * 1] & bits[rows, 2 + is_side_t_negative],
        bits[rows, 2 * is_side_p_negative + is_side_t_negative],
    )
    is_sticky_ref[is_degenerate] = 0
    is_sticky_ref[masks == 15] = 1
    assert_equal(is_sticky, is_sticky_ref)
    assert_allclose(normals, normals_ref, tol=2e-16)


@pytest.mark.required
@pytest.mark.parametrize("backend", [gs.cpu])
def test_contact_tabular_resolution(tmp_path):
    tabular = gs.options.ContactTabular()
    tape, table, wall = (tabular.create(name) for name in ("tape", "table", "wall"))
    adhesion_default = gs.options.Adhesion(
        Cn=1.0,
    )
    adhesion_tape = gs.options.Adhesion(
        Cn=0.675,
        Ct=0.5,
        W=1.0,
        eta=100.0,
        bonding_rate=1.0,
        sticky=(0, 0, 1, 1),
    )
    tabular.default_model(friction_rate=0.2, resistance=1e5, adhesion=adhesion_default)
    tabular.insert(table, tape, friction_rate=0.5, resistance=1e7, adhesion=adhesion_tape)
    tabular.insert(tape, wall, friction_rate=0.3, resistance=1e6)
    tabular.insert(table, wall, friction_rate=0.4, resistance=1e6, adhesion=None)

    # The sticky cases follow the order of the pair asked for, whichever order the row was inserted in
    assert tabular.at(table, tape) == (0.5, 1e7, adhesion_tape)
    assert tabular.at(tape, table).adhesion.sticky == (0, 1, 0, 1)
    assert tabular.at(wall, tape) == (0.3, 1e6, adhesion_default)
    assert tabular.at(table, wall).adhesion is None
    assert tabular.at(wall, wall) == (0.2, 1e5, adhesion_default)
    assert tabular.has_adhesion
    # The copies of a tabular resolve as the tabular, inherited adhesions included, and take its handles
    for tabular_copy in (copy.deepcopy(tabular), tabular.model_copy(deep=True)):
        assert tabular_copy.at(wall, tape) == tabular.at(wall, tape)
    # A scene holds the tabular as it was given, whatever later changes its caller makes to it, and a scene exported
    # and loaded back holds the same
    tabular_given = copy.deepcopy(tabular)
    scene = gs.Scene(coupler_options=gs.options.NativeIPCCouplerOptions(contact_tabular=tabular))
    # A row inheriting the adhesion of the default row follows its later changes
    tabular.default_model(friction_rate=0.2, resistance=1e5)
    assert tabular.at(tape, wall).adhesion is None
    assert tabular.at(tape, table).adhesion is not None
    scene.export(tmp_path / "tabular.gscene")
    assert gs.Scene.load(tmp_path / "tabular.gscene").options.coupler.contact_tabular == tabular_given

    with pytest.raises(gs.GenesisException, match="second and third"):
        tabular.insert(
            tape, tape, friction_rate=0.1, resistance=1e5, adhesion=gs.options.Adhesion(Cn=1.0, sticky=(1, 1, 0, 1))
        )
    with pytest.raises(gs.GenesisException, match="default row must stick"):
        tabular.default_model(
            friction_rate=0.1, resistance=1e5, adhesion=gs.options.Adhesion(Cn=1.0, sticky=(0, 0, 1, 1))
        )
    with pytest.raises(gs.GenesisException, match="default_model"):
        tabular.insert(tabular.default_element, tabular.default_element, friction_rate=0.1, resistance=1e5)
    with pytest.raises(gs.GenesisException, match="another tabular"):
        tabular.insert(tape, gs.options.ContactTabular().create("other"), friction_rate=0.1, resistance=1e5)
    with pytest.raises(gs.GenesisException, match="another tabular"):
        tabular.at(tape, gs.options.ContactElement(id=4, name="tape"))
    for friction_rate, resistance in ((-0.1, 1e5), (math.inf, 1e5), (0.1, 0.0), (0.1, math.inf)):
        with pytest.raises(gs.GenesisException, match="friction_rate" if resistance == 1e5 else "resistance"):
            tabular.insert(tape, table, friction_rate=friction_rate, resistance=resistance)
    with pytest.raises(gs.GenesisException, match="default row"):
        gs.options.ContactTabular(rows=())
    # Assigning the elements or the rows checks them as a whole, and a refused value leaves the tabular as it was
    rows_given = tabular.rows
    row_self_mixed = gs.options.ContactRow(
        a_id=tape.id,
        b_id=tape.id,
        friction_rate=0.1,
        resistance=1e5,
        adhesion=gs.options.Adhesion(Cn=1.0, sticky=(1, 1, 0, 1)),
    )
    with pytest.raises(gs.GenesisException, match="second and third"):
        tabular.rows = (*rows_given, row_self_mixed)
    with pytest.raises(gs.GenesisException, match="default row"):
        tabular.rows = tuple(row for row in rows_given if row.b_id > 0)
    with pytest.raises(gs.GenesisException, match="name"):
        tabular.create(4)
    assert tabular.rows == rows_given
    assert tabular.elements_name == ("default", "tape", "table", "wall")
    with pytest.raises(gs.GenesisException, match="sticky"):
        gs.options.Adhesion(Cn=1.0, sticky=(0, 2, 1, 1))
    with pytest.raises(gs.GenesisException, match="rest_gap_ratio"):
        gs.options.Adhesion(Cn=1.0, rest_gap_ratio=1.0)
    with pytest.raises(gs.GenesisException, match="Cn"):
        gs.options.Adhesion(Cn=0.0)

    # Without a tabular, each entity takes an element whose pairs combine the friction and resistance of the materials
    auto_tabular, cloths, rigids, planes = _build_auto_contact_tabular([0.1, 0.3], [2e4, 4e4], [0.6], n_planes=1)
    assert auto_tabular.at(cloths[0], cloths[1]) == (0.5 * (0.1 + 0.3), 0.5 * (2e4 + 4e4), None)
    assert auto_tabular.at(cloths[1], cloths[1]) == (0.5 * (0.3 + 0.3), 0.5 * (4e4 + 4e4), None)
    assert auto_tabular.at(rigids[0], cloths[0]) == (0.5 * (0.1 + 0.6), 2e4, None)
    assert auto_tabular.at(cloths[1], planes[0]) == (0.3, 4e4, None)


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("backend", [gs.cpu])
def test_contact_tabular_vs_materials_consistency(show_viewer, cloth_grid_mesh):
    N_STEPS = 20

    mesh_path, _, _ = cloth_grid_mesh
    tabular = gs.options.ContactTabular()
    cloth_element, box_element, plane_element = (tabular.create(name) for name in ("cloth", "box", "plane"))
    tabular.insert(cloth_element, cloth_element, friction_rate=0.3, resistance=2e4)
    tabular.insert(cloth_element, box_element, friction_rate=0.5 * (0.3 + 0.6), resistance=2e4)
    tabular.insert(cloth_element, plane_element, friction_rate=0.3, resistance=2e4)

    clouds = []
    for contact_tabular, plane_material, box_material, cloth_material in (
        (
            None,
            gs.materials.Rigid(),
            gs.materials.Rigid(coup_friction=0.6),
            gs.materials.FEM.Cloth(friction_mu=0.3, contact_resistance=2e4),
        ),
        (
            tabular,
            gs.materials.Rigid(contact_element=plane_element),
            gs.materials.Rigid(contact_element=box_element),
            gs.materials.FEM.Cloth(contact_element=cloth_element),
        ),
    ):
        scene = gs.Scene(
            coupler_options=gs.options.NativeIPCCouplerOptions(
                contact_tabular=contact_tabular,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(0.0, -0.8, 0.4),
                camera_lookat=(0.0, 0.0, 0.05),
            ),
            show_viewer=show_viewer,
        )
        scene.add_entity(
            morph=gs.morphs.Plane(),
            material=plane_material,
        )
        scene.add_entity(
            morph=gs.morphs.Box(
                pos=(0.1, 0.0, 0.03),
                size=(0.1, 0.1, 0.06),
                fixed=True,
            ),
            material=box_material,
        )
        cloth = scene.add_entity(
            morph=gs.morphs.Mesh(
                pos=(0.0, 0.0, 0.065),
                file=mesh_path,
            ),
            material=cloth_material,
        )
        scene.build(n_envs=2)
        for _ in range(N_STEPS):
            scene.step()
        clouds.append(cloth.get_verts_pos())
    # FIXME: native IPC does not honor requires_deterministic_accumulation yet, so CPU threads reorder its float sums.
    assert_allclose(clouds[0], clouds[1], atol=5e-14)


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_adhesion_hang_and_fall(show_viewer, cloth_strip_mesh):
    N_STEPS = 30
    BOX_BOTTOM = 0.3
    CONTACT_THICKNESS = 1e-3
    D_HAT = 1e-3

    tabular = gs.options.ContactTabular()
    strip_sticky, strip_plain, ceiling = (tabular.create(name) for name in ("strip_sticky", "strip_plain", "ceiling"))
    tabular.insert(
        strip_sticky,
        ceiling,
        friction_rate=0.1,
        resistance=1e4,
        adhesion=gs.options.Adhesion(
            Cn=0.5,
            Ct=0.5,
            W=1.0,
            eta=100.0,
            bonding_rate=1.0,
            beta0=1.0,
        ),
    )
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, -9.81),
        ),
        coupler_options=gs.options.NativeIPCCouplerOptions(
            d_hat=D_HAT,
            contact_tabular=tabular,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.15, -0.8, 0.3),
            camera_lookat=(0.15, 0.0, 0.15),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    strips = []
    for x, element in ((0.0, strip_sticky), (0.3, strip_plain)):
        scene.add_entity(
            morph=gs.morphs.Box(
                pos=(x, 0.0, BOX_BOTTOM + 0.025),
                size=(0.14, 0.04, 0.05),
                fixed=True,
            ),
            material=gs.materials.Rigid(
                contact_element=ceiling,
            ),
        )
        strips.append(
            scene.add_entity(
                morph=gs.morphs.Mesh(
                    pos=(x, 0.0, BOX_BOTTOM - CONTACT_THICKNESS - 0.5 * D_HAT),
                    file=cloth_strip_mesh,
                ),
                material=gs.materials.FEM.Cloth(
                    thickness=CONTACT_THICKNESS,
                    contact_element=element,
                ),
            )
        )
    scene.build(n_envs=2)
    for _ in range(N_STEPS):
        scene.step()

    # The adhesive strip hangs within the contact distance of the box, while the other one falls to the ground
    gaps = BOX_BOTTOM - strips[0].get_verts_pos()[..., 2]
    assert ((gaps > CONTACT_THICKNESS) & (gaps < CONTACT_THICKNESS + D_HAT)).all()
    assert (strips[1].get_verts_pos()[..., 2] < CONTACT_THICKNESS + D_HAT).all()


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_adhesion_single_sided_incline(show_viewer, cloth_strip_mesh):
    N_STEPS = 20
    DT = 1e-2
    SLOPE = math.radians(30.0)
    GRAVITY = 9.81
    BOX_HALF_HEIGHT = 0.025
    GAP = 1.5e-3

    # The incline descends toward +x, its top face of normal (sin, 0, cos)
    center = np.array([0.0, 0.0, 0.2])
    normal = np.array([math.sin(SLOPE), 0.0, math.cos(SLOPE)])
    downhill = np.array([math.cos(SLOPE), 0.0, -math.sin(SLOPE)])
    downhill_t = torch.tensor(downhill, device=gs.device)
    duration = N_STEPS * DT

    # Two strips sticking on every face, then on the face they press against the incline for one strip and on the other
    # face for the other one: the strips face up, away from the incline, so that the face they press is their negative
    # one. The second scene follows the first one in the same process, its sticky faces asking for kernels of their own.
    for sticky_down, sticky_up in (((1, 1, 1, 1), (1, 1, 1, 1)), ((0, 0, 1, 1), (1, 1, 0, 0))):
        tabular = gs.options.ContactTabular()
        strip_down, strip_up, incline = (tabular.create(name) for name in ("strip_down", "strip_up", "incline"))
        for element, sticky in ((strip_down, sticky_down), (strip_up, sticky_up)):
            tabular.insert(
                element,
                incline,
                friction_rate=0.0,
                resistance=1e4,
                adhesion=gs.options.Adhesion(
                    Cn=0.5,
                    Ct=0.5,
                    W=1.0,
                    eta=100.0,
                    bonding_rate=1.0,
                    beta0=1.0,
                    sticky=sticky,
                ),
            )
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=DT,
                gravity=(0.0, 0.0, -GRAVITY),
            ),
            coupler_options=gs.options.NativeIPCCouplerOptions(
                contact_tabular=tabular,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(0.0, -0.8, 0.5),
                camera_lookat=(0.0, 0.0, 0.2),
            ),
            show_viewer=show_viewer,
        )
        scene.add_entity(
            morph=gs.morphs.Plane(),
        )
        scene.add_entity(
            morph=gs.morphs.Box(
                pos=center,
                euler=(0.0, math.degrees(SLOPE), 0.0),
                size=(0.4, 0.2, 2.0 * BOX_HALF_HEIGHT),
                fixed=True,
            ),
            material=gs.materials.Rigid(
                contact_element=incline,
            ),
        )
        strips = [
            scene.add_entity(
                morph=gs.morphs.Mesh(
                    pos=center + (BOX_HALF_HEIGHT + GAP) * normal - 0.1 * downhill + (0.0, y, 0.0),
                    euler=(0.0, math.degrees(SLOPE), 0.0),
                    file=cloth_strip_mesh,
                ),
                material=gs.materials.FEM.Cloth(
                    contact_element=element,
                ),
            )
            for y, element in ((-0.05, strip_down), (0.05, strip_up))
        ]
        scene.build(n_envs=2)
        pos_0 = [strip.get_verts_pos() for strip in strips]
        for _ in range(N_STEPS):
            scene.step()

        # A strip sticking by the face it presses holds still, another one slides down as on a frictionless incline
        for strip, pos, sticky in zip(strips, pos_0, (sticky_down, sticky_up)):
            slide = ((strip.get_verts_pos() - pos) @ downhill_t).mean(dim=-1)
            slide_free = 0.5 * GRAVITY * math.sin(SLOPE) * duration**2
            if sticky[2] == 1:
                assert (slide.abs() < 5e-6).all()
            else:
                assert ((slide - slide_free).abs() < 0.1 * slide_free).all()


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_adhesion_intensity_lifecycle(show_viewer, cloth_strip_mesh, cloth_grid_mesh):
    N_STEPS_PRESSED = 30
    N_STEPS_TTL = 64
    N_RESETS = 6
    BOX_TOP = 0.1
    GAP = 1.5e-3

    tabular = gs.options.ContactTabular()
    strip, table = tabular.create("strip"), tabular.create("table")
    tabular.insert(
        strip,
        table,
        friction_rate=0.1,
        resistance=1e4,
        adhesion=gs.options.Adhesion(
            Cn=0.5,
            Ct=0.5,
            W=1.0,
            eta=1.0,
            bonding_rate=1.0,
        ),
    )
    scene = gs.Scene(
        fem_options=gs.options.FEMOptions(
            max_vertex_constraints=128,
        ),
        coupler_options=gs.options.NativeIPCCouplerOptions(
            contact_tabular=tabular,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -1.2, 0.5),
            camera_lookat=(0.0, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.5 * BOX_TOP),
            size=(1.2, 0.5, BOX_TOP),
            fixed=True,
        ),
        material=gs.materials.Rigid(
            contact_element=table,
        ),
    )
    # A strip resting on the table, and two larger ones landing on it later, whose pairs overflow the table of
    # intensities
    strip_resting = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(-0.5, 0.0, BOX_TOP + GAP),
            file=cloth_strip_mesh,
        ),
        material=gs.materials.FEM.Cloth(
            contact_element=strip,
        ),
    )
    for x in (-0.2, 0.25):
        scene.add_entity(
            morph=gs.morphs.Mesh(
                pos=(x, 0.0, BOX_TOP + 0.02),
                file=cloth_grid_mesh[0],
            ),
            material=gs.materials.FEM.Cloth(
                contact_element=strip,
            ),
        )
    scene.build(n_envs=2)

    # The intensity of the pairs of the resting strip in each environment, read from the table of the coupler
    model = scene.sim.coupler._contact_model
    n_triangles = int(qd_to_numpy(model.adhesion_info.n_triangles))
    n_vertices = int(qd_to_numpy(model.adhesion_info.n_vertices))
    resting_verts_idx = range(strip_resting.v_start, strip_resting.v_start + strip_resting.n_vertices)

    def resting_betas():
        keys = qd_to_numpy(model.adhesion_slots.key)
        betas = qd_to_numpy(model.adhesion_slots.beta)
        is_resting = (keys >= 0) & np.isin((keys // n_triangles) % n_vertices, resting_verts_idx)
        envs_idx = keys // (n_triangles * n_vertices)
        return [
            dict(zip(keys[is_resting & (envs_idx == i_b)], betas[is_resting & (envs_idx == i_b)])) for i_b in range(2)
        ]

    # Pressed against the table, the strips engage, and the table of intensities grows without losing any of them: each
    # pair keeps its intensity, which grows while pressed
    capacity_0 = model.adhesion_slots.key.shape[0]
    betas_prev = resting_betas()
    for _ in range(N_STEPS_PRESSED):
        scene.step()
        betas = resting_betas()
        for betas_env, betas_env_prev in zip(betas, betas_prev):
            assert len(betas_env) > 0
            assert all(key in betas_env and betas_env[key] >= beta for key, beta in betas_env_prev.items())
            assert len(betas_env_prev) == 0 or np.mean([*betas_env.values()]) > np.mean([*betas_env_prev.values()])
        betas_prev = betas
    capacity = model.adhesion_slots.key.shape[0]
    assert capacity > capacity_0

    # Resetting an environment forgets its intensities alone, and resetting it again and again at the same load keeps
    # the capacity of the table
    for _ in range(N_RESETS):
        scene.reset(envs_idx=[1])
        betas = resting_betas()
        assert len(betas[1]) == 0
        assert betas[0] == betas_prev[0]
        scene.step()
        betas_prev = resting_betas()
    assert model.adhesion_slots.key.shape[0] == capacity
    # The slots counted as used are those holding a pair or an expired one, the expired ones claimed again included
    assert int(qd_to_numpy(model.adhesion_status.n_used)) == (qd_to_numpy(model.adhesion_slots.key) != -1).sum()

    # Lifted off the table, the resting strip releases, and its pairs leave the table once out of contact long enough
    target_poss = strip_resting.get_verts_pos()
    target_poss[..., 2] += 5e-3
    strip_resting.set_vertex_constraints(
        verts_idx_local=np.arange(strip_resting.n_vertices),
        target_poss=target_poss,
    )
    scene.step()
    assert_equal([*resting_betas()[0].values()], 0.0)
    for _ in range(N_STEPS_TTL - 2):
        scene.step()
    assert len(resting_betas()[0]) > 0
    for _ in range(2):
        scene.step()
    assert len(resting_betas()[0]) == 0

    # Resetting every environment empties the table
    scene.reset()
    assert (qd_to_numpy(model.adhesion_slots.key) == -1).all()

    # Resetting an environment forgets its intensities alone where the keys of an environment exceed 32 bits: the key
    # 65536 of the first environment is the vertex 1 against the triangle 0
    model_large = RCCAdhesiveContactModel(
        n_envs=2,
        n_vertices=65537,
        n_triangles=65536,
        element_pairs=tabular.resolve(),
    )
    keys = torch.tensor([65536], dtype=torch.int64, device=gs.device)
    betas = torch.tensor([0.5], dtype=gs.tc_float, device=gs.device)
    ttls = torch.tensor([64], dtype=gs.tc_int, device=gs.device)
    kernel_rehash_adhesion_slots(keys, betas, ttls, model_large.adhesion_slots, model_large.adhesion_status)
    model_large.clear_envs(torch.tensor([False, True], device=gs.device))
    assert 65536 in qd_to_numpy(model_large.adhesion_slots.key)
    model_large.clear_envs(torch.tensor([True, False], device=gs.device))
    assert 65536 not in qd_to_numpy(model_large.adhesion_slots.key)
    model_large.destroy()


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("backend", [gs.cpu])
def test_adhesion_non_finite_intensity_error(show_viewer, cloth_strip_mesh):
    N_STEPS = 2
    BOX_TOP = 0.1
    GAP = 1.5e-3

    # An engagement rate too large for the floating-point range makes the evolution of the intensity overflow
    tabular = gs.options.ContactTabular()
    strip, table = tabular.create("strip"), tabular.create("table")
    tabular.insert(
        strip,
        table,
        friction_rate=0.1,
        resistance=1e4,
        adhesion=gs.options.Adhesion(
            Cn=0.5,
            bonding_rate=1e307,
        ),
    )
    scene = gs.Scene(
        coupler_options=gs.options.NativeIPCCouplerOptions(
            contact_tabular=tabular,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -0.5, 0.3),
            camera_lookat=(0.0, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.5 * BOX_TOP),
            size=(0.3, 0.2, BOX_TOP),
            fixed=True,
        ),
        material=gs.materials.Rigid(
            contact_element=table,
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, BOX_TOP + GAP),
            file=cloth_strip_mesh,
        ),
        material=gs.materials.FEM.Cloth(
            contact_element=strip,
        ),
    )
    scene.build()
    with pytest.raises(gs.GenesisException, match="Non-finite adhesion intensity"):
        for _ in range(N_STEPS):
            scene.step()
