import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

import trimesh

import genesis as gs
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
@pytest.mark.parametrize("is_reversed", [False, True])
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_scene_sequence_kernel_isolation(is_reversed, show_viewer, cloth_grid_mesh):
    N_STEPS = 30
    BOX_HALF = 0.08
    LOW_BOX_Z = 0.04
    MOVING_BOX_HALF = 0.06
    MOVING_BOX_Z = 0.54

    mesh_path, corners, _ = cloth_grid_mesh

    # Scenes differing in their ground plane and screw-path proxies, built one after the other in one process, must
    # each run their own kernels
    scenes_kind = ["groundless_drape", "ground_drape", "moving_box"]
    if is_reversed:
        scenes_kind.reverse()
    for scene_kind in scenes_kind:
        scene = gs.Scene(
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
                    pos=(0.0, 0.0, 0.40),
                    file=mesh_path,
                ),
                material=gs.materials.FEM.Cloth(
                    bending="hinge",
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

        cloth_min_z = cloth.get_verts_pos()[..., 2].min(dim=-1).values
        if scene_kind == "ground_drape":
            # The corners draped over the low box reach the ground, which stops them
            assert (cloth_min_z > 0.0).all()
        elif scene_kind == "groundless_drape":
            assert (cloth_min_z < -0.02).all()
        else:
            assert (box.get_pos()[..., 2] - MOVING_BOX_HALF > cloth_min_z).all()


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
def test_options_validation_and_inactive_without_cloth(show_viewer):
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
@pytest.mark.parametrize("backend", [gs.cpu])
def test_same_process_plane_and_bending_variants(show_viewer, cloth_grid_mesh):
    """Verify scenes toggling compile-time handler configs in one process do not reuse stale kernels."""
    N_STEPS = 15
    CLOTH_Z = 0.05
    mesh_path, _, _ = cloth_grid_mesh

    def _run_drop(*, with_plane: bool, bending: str):
        scene = gs.Scene(
            coupler_options=gs.options.NativeIPCCouplerOptions(kappa=1e4),
            show_viewer=show_viewer,
        )
        if with_plane:
            scene.add_entity(morph=gs.morphs.Plane())
        cloth = scene.add_entity(
            morph=gs.morphs.Mesh(pos=(0.0, 0.0, CLOTH_Z), file=mesh_path),
            material=gs.materials.FEM.Cloth(bending=bending, bending_E=1e6),
        )
        scene.build(n_envs=0)
        for _ in range(N_STEPS):
            scene.step()
        pos = cloth.get_verts_pos().clone()
        intersections = len(scene._sim._coupler.find_intersections())
        scene.destroy()
        return pos, intersections

    pos_no_plane, et_no_plane = _run_drop(with_plane=False, bending="hinge")
    assert torch.isfinite(pos_no_plane).all()
    assert (pos_no_plane[..., 2] < -0.02).all()
    assert et_no_plane == 0

    pos_with_plane, et_with_plane = _run_drop(with_plane=True, bending="quadratic")
    assert torch.isfinite(pos_with_plane).all()
    assert (pos_with_plane[..., 2] > 0.0).all()
    assert et_with_plane == 0


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("backend", [gs.cpu])
def test_swept_growth_preserves_friction_snapshot(show_viewer, cloth_grid_mesh):
    """Verify growing live contact pairs mid-step preserves the substep-frozen friction snapshot."""
    mesh_path, _, _ = cloth_grid_mesh
    scene = gs.Scene(
        coupler_options=gs.options.NativeIPCCouplerOptions(kappa=1e4),
        show_viewer=show_viewer,
    )
    scene.add_entity(morph=gs.morphs.Plane())
    cloth_low = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.02), file=mesh_path),
        material=gs.materials.FEM.Cloth(friction_mu=0.5),
    )
    cloth_high = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.0225), file=mesh_path),
        material=gs.materials.FEM.Cloth(friction_mu=0.5),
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

    cs.ensure_lagged_capacity()
    assert cs.lagged_pairs.pt_idx.shape[0] == cs.pairs.pt_idx.shape[0]

    scene.step()
    assert torch.isfinite(cloth_low.get_verts_pos()).all()
    assert torch.isfinite(cloth_high.get_verts_pos()).all()
    assert len(scene._sim._coupler.find_intersections()) == 0
