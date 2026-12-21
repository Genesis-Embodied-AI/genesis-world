import numpy as np
import pytest

import trimesh

import genesis as gs

from ..utils.assertions import assert_allclose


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


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_cloth_ground_contact_and_constraints(show_viewer, cloth_grid_mesh):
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
    scene.build(n_envs=2)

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
        if i_step == 9:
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
    assert len(scene.sim.coupler.find_intersections()) == 0


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_geometry_change_tracking_and_intersection_check(show_viewer, cloth_grid_mesh):
    N_ENVS = 2
    CLOTH_Z = 0.50
    CLOTH_LOW_Z = 0.25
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
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, CLOTH_LOW_Z),
            file=mesh_path,
        ),
        material=gs.materials.FEM.Cloth(),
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
    for _ in range(3):
        scene.step()
    assert_allclose(
        cloth.get_verts_pos(envs_idx=[1])[..., 2] - cloth.get_verts_pos(envs_idx=[0])[..., 2],
        ENV1_Z_OFFSET,
        atol=1e-4,
    )

    scene.reset(envs_idx=[0])
    pos_env0 = cloth.get_verts_pos(envs_idx=[0])
    pos_env0[..., 2] += 0.05
    cloth.set_verts_pos(pos_env0, envs_idx=[0])
    scene.step()
    assert (cloth.get_verts_pos(envs_idx=[0])[..., 2] > CLOTH_Z + 0.04).all()

    scene.reset()
    intersecting_pos = cloth.get_verts_pos(envs_idx=[0])
    intersecting_pos[..., 2] = CLOTH_LOW_Z + 0.2 * intersecting_pos[..., 0]
    cloth.set_verts_pos(intersecting_pos, envs_idx=[0])
    with pytest.raises(gs.GenesisException, match="edge-triangle intersection"):
        scene.step()
