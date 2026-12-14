from importlib.util import find_spec
import types
from typing import NamedTuple

import numpy as np
import pytest
import torch

import trimesh

import genesis as gs
import genesis.utils.geom as gu
from genesis.vis.spatialrt_adapter import SpatialRTBatchRendererAdapter

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.parametrize("n_envs", [0, 2])
def test_pose_and_entity_motion(show_viewer, monkeypatch, asset_tmp_path, n_envs):
    if find_spec("spatialrt") is None:
        spatialrt_mod = types.ModuleType("spatialrt")

        class _MeshRecord(NamedTuple):
            half_extents: list[float]
            color_rgb: tuple[float, ...]

        class _DynamicMeshRegistry:
            def __init__(self):
                self.meshes: list[_MeshRecord] = []

            def add_link_mesh(self, verts_m, tris, color_rgb=(0.8, 0.8, 0.8)):
                del tris
                half_extents = (0.5 * (verts_m.max(axis=0) - verts_m.min(axis=0))).tolist()
                self.meshes.append(_MeshRecord(half_extents=half_extents, color_rgb=color_rgb))
                return len(self.meshes) - 1

        def _bake_capsule_from_mesh_gpu(
            verts_m,
            tris,
            probe_positions_m,
            out_capsule_path,
            tri_colors_rgb=None,
            face_res=160,
            device="cpu",
        ):
            del probe_positions_m, face_res, device
            floor_z = verts_m[:, 2].mean()
            default_rgb = np.array(object=[0.4, 0.5, 0.6])
            floor_rgb = default_rgb if tri_colors_rgb is None else tri_colors_rgb.mean(axis=0)
            np.savez(out_capsule_path, floor_z=floor_z, floor_rgb=floor_rgb, n_tris=len(tris))
            return out_capsule_path

        def _build_demo_arena_capsule(out_capsule_path, device="cpu", face_res=160):
            del device, face_res
            floor_rgb = np.array(object=[0.5, 0.5, 0.5])
            np.savez(out_capsule_path, floor_z=0.0, floor_rgb=floor_rgb, n_tris=0)
            return out_capsule_path

        class _SplitSpaceCameraCfg:
            def __init__(
                self,
                capsule_path,
                width=128,
                height=128,
                offset_pos=(0.15, 0.0, 0.10),
                offset_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            ):
                self.capsule_path = capsule_path
                self.width = width
                self.height = height
                self.offset_pos = offset_pos
                self.offset_quat_wxyz = offset_quat_wxyz

        class _SplitSpaceSensor:
            def __init__(self, cfg, num_envs, device, dynamic_meshes=None):
                self.cfg = cfg
                self.num_envs = num_envs
                self.device = torch.device(device)
                self.dynamic_meshes = dynamic_meshes
                with np.load(cfg.capsule_path) as cap:
                    self.floor_z = cap["floor_z"].item()
                    self.floor_rgb = torch.tensor(data=cap["floor_rgb"].tolist(), device=self.device)
                    self.n_static_tris = cap["n_tris"].item()

            def render_from_isaac_states(self, base_pos_w, base_quat_wxyz, dynamic_link_states_w=None):
                """Raycast a pinhole view along +X against the static floor plane and dynamic rigid boxes."""
                n_cams = base_pos_w.shape[0]
                h, w = self.cfg.height, self.cfg.width
                v_coords = torch.linspace(start=0.25, end=-0.25, steps=h, device=self.device)
                u_coords = torch.linspace(start=0.25, end=-0.25, steps=w, device=self.device)
                grid_v, grid_u = torch.meshgrid(v_coords, u_coords, indexing="ij")
                raw_dirs = torch.stack(tensors=(torch.ones_like(grid_u), grid_u, grid_v), dim=-1)
                local_dirs = torch.nn.functional.normalize(raw_dirs, dim=-1)

                dirs_b = torch.broadcast_to(local_dirs[None], size=(n_cams, h, w, 3))
                quats_b = torch.broadcast_to(base_quat_wxyz[:, None, None, :], size=(n_cams, h, w, 4))
                ray_dirs = gu.transform_by_quat(dirs_b, quats_b)
                ray_orig = torch.broadcast_to(base_pos_w[:, None, None, :], size=(n_cams, h, w, 3))

                depth_m = torch.full(size=(n_cams, h, w), fill_value=20.0, device=self.device)
                sky_rgb = torch.tensor(data=[0.55, 0.70, 0.90], device=self.device)
                rgb_img = torch.broadcast_to(sky_rgb, size=(n_cams, h, w, 3)).clone()

                if self.n_static_tris > 0:
                    ray_z = ray_dirs[..., 2]
                    denom = torch.where(condition=ray_z.abs() > 1e-6, input=ray_z, other=torch.ones_like(ray_z))
                    t_floor = (self.floor_z - ray_orig[..., 2]) / denom
                    hit_floor_mask = (ray_z < -1e-5) & (t_floor > 0.05) & (t_floor < depth_m)
                    depth_m = torch.where(hit_floor_mask, input=t_floor, other=depth_m)
                    rgb_img = torch.where(condition=hit_floor_mask[..., None], input=self.floor_rgb, other=rgb_img)

                if self.dynamic_meshes is not None and dynamic_link_states_w is not None:
                    nonzero_dirs_mask = ray_dirs.abs() > 1e-6
                    safe_dirs = torch.where(nonzero_dirs_mask, input=ray_dirs, other=torch.ones_like(ray_dirs))
                    far_inv = torch.full_like(ray_dirs, fill_value=1e6)
                    inv_dirs = torch.where(nonzero_dirs_mask, input=1.0 / safe_dirs, other=far_inv)
                    for link_idx, mesh_rec in enumerate(self.dynamic_meshes.meshes):
                        box_center = dynamic_link_states_w[:, link_idx, :3][:, None, None, :]
                        half_t = torch.tensor(mesh_rec.half_extents, device=self.device)
                        box_rgb = torch.tensor(mesh_rec.color_rgb, device=self.device)
                        t0 = (box_center - half_t - ray_orig) * inv_dirs
                        t1 = (box_center + half_t - ray_orig) * inv_dirs
                        t_enter = torch.minimum(t0, t1).amax(dim=-1)
                        t_exit = torch.maximum(t0, t1).amin(dim=-1)
                        t_min_pos = torch.maximum(t_enter, other=torch.zeros_like(t_enter))
                        hit_box_mask = (t_exit >= t_min_pos) & (t_enter > 0.02) & (t_enter < depth_m)
                        depth_m = torch.where(hit_box_mask, input=t_enter, other=depth_m)
                        rgb_img = torch.where(condition=hit_box_mask[..., None], input=box_rgb, other=rgb_img)

                return torch.cat(tensors=(rgb_img, depth_m[..., None]), dim=-1)

        spatialrt_mod.DynamicMeshRegistry = _DynamicMeshRegistry
        spatialrt_mod.SplitSpaceCameraCfg = _SplitSpaceCameraCfg
        spatialrt_mod.SplitSpaceSensor = _SplitSpaceSensor
        spatialrt_mod.bake_capsule_from_mesh_gpu = _bake_capsule_from_mesh_gpu
        spatialrt_mod.build_demo_arena_capsule = _build_demo_arena_capsule
        monkeypatch.setattr("genesis.vis.spatialrt_adapter.spatialrt", spatialrt_mod)

    n_views = max(n_envs, 1)
    plane_la = np.empty(shape=(8, 8, 2), dtype=np.uint8)
    plane_la[::2] = (100, 255)
    plane_la[1::2] = (156, 255)
    box_emit_rgb = np.empty(shape=(2, 2, 3), dtype=np.uint8)
    box_emit_rgb[:] = (230, 64, 38)
    vert_alpha = 128 if n_envs == 0 else 255
    vert_box_path = asset_tmp_path / f"spatialrt_vertex_blue_box_a{vert_alpha}.ply"
    if not vert_box_path.exists():
        blue_box = trimesh.creation.box(extents=(0.14, 0.14, 0.14))
        blue_box.visual.vertex_colors = (15, 30, 250, vert_alpha)
        blue_box.export(vert_box_path)
    opaque_mask = np.full(shape=(2, 2), fill_value=255, dtype=np.uint8)
    blue_surface = (
        gs.surfaces.Default(
            opacity="opaque",
        )
        if n_envs == 0
        else gs.surfaces.Default(
            opacity_texture=gs.textures.ImageTexture(
                image_array=opaque_mask,
            ),
        )
    )
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.02,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -1.8, 0.8),
            camera_lookat=(1.0, 0.0, 0.35),
        ),
        renderer=gs.renderers.SpatialRT(),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(
            plane_size=(6.0, 6.0),
        ),
        surface=gs.surfaces.Default(
            color=(0.0, 0.0, 0.0),
            emissive_texture=gs.textures.BatchTexture(
                textures=[
                    gs.textures.ImageTexture(
                        image_array=plane_la,
                    ),
                    gs.textures.ColorTexture(
                        color=(128 / 255, 1.0),
                    ),
                ],
            ),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(1.0, 0.0, 0.50),
            size=(0.30, 0.30, 0.30),
        ),
        surface=gs.surfaces.Default(
            emissive_texture=gs.textures.BatchTexture(
                textures=[
                    gs.textures.ColorTexture(
                        color=(0.10, 0.80, 0.20),
                    ),
                    gs.textures.ImageTexture(
                        image_array=box_emit_rgb,
                    ),
                ],
            ),
            diffuse_texture=gs.textures.BatchTexture.from_colors(
                colors=((230 / 255, 64 / 255, 38 / 255), (0.0, 0.0, 0.0)),
            ),
            opacity_texture=gs.textures.BatchTexture.from_colors(
                colors=((1.0,), (1.0,)),
            ),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(1.0, -0.23, 0.50),
            size=(0.14, 0.14, 0.14),
        ),
        surface=gs.surfaces.Gold(),
    )
    scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(1.0, 0.23, 0.50),
            file=vert_box_path,
        ),
        surface=blue_surface,
    )
    scene.build(n_envs=n_envs)

    adapter = SpatialRTBatchRendererAdapter(n_envs=n_views, width=32, height=32, entities=scene.entities, face_res=48)
    try:
        near_coords = [[0.20 - 0.30 * env_idx, 0.0, 0.50] for env_idx in range(n_views)]
        cam_pos_near = torch.tensor(near_coords, device=adapter.device)
        back_shift = torch.tensor(data=[0.50, 0.0, 0.0], device=adapter.device)
        cam_pos_far = cam_pos_near - back_shift
        zero_euler = torch.zeros(size=(1, 3), device=adapter.device)
        cam_quat = torch.broadcast_to(gu.xyz_to_quat(zero_euler), size=(n_views, 4))

        frame_near = adapter.render(cam_pos_near, cam_quat)
        frame_far = adapter.render(cam_pos_far, cam_quat)

        # Front face of the 0.30 m box centered at x=1.0 lies at x=0.85 -> 0.50 m farther from cam_pos_far
        assert_allclose(frame_far.depth[:, 16, 16] - frame_near.depth[:, 16, 16], 0.50, atol=5e-2)
        if n_views > 1:
            assert_allclose(frame_near.depth[1, 16, 16] - frame_near.depth[0, 16, 16], 0.30, atol=5e-2)
        assert (frame_near.rgb[:, 16, 16, 0] > frame_near.rgb[:, 16, 16, 1] + 2e-1).all()
        assert (frame_near.rgb[:, 16, 16, 0] > frame_near.rgb[:, 16, 16, 2] + 2e-1).all()
        gold_px = frame_near.rgb[:, 16, -1]
        assert (gold_px[:, 0] > gold_px[:, 1] + 5e-2).all()
        assert (gold_px[:, 1] > gold_px[:, 2] + 2e-1).all()
        blue_px = frame_near.rgb[:, 16, 0]
        assert (blue_px[:, 2] > blue_px[:, 1] + 5e-1).all()
        assert (blue_px[:, 1] > blue_px[:, 0] + 2e-2).all()
        floor_px = frame_near.rgb[:, -1, 0]
        assert (floor_px[:, 0] > 2e-1).all()
        assert_allclose(floor_px[:, 0], floor_px[:, 1], atol=2e-2)
        assert_allclose(floor_px[:, 0], floor_px[:, 2], atol=2e-2)

        # Step simulation so the box falls below the z=0.50 optical axis, revealing background behind the center ray
        for _ in range(18):
            scene.step()

        frame_after = adapter.render(cam_pos_near, cam_quat)
        assert (frame_after.depth[:, 16, 16] > frame_near.depth[:, 16, 16] + 1.0).all()
        assert ((frame_after.rgb - frame_near.rgb).abs().mean(dim=(1, 2, 3)) > 1e-2).all()

        rgb_only = adapter.render(cam_pos_near, cam_quat, depth=False)
        assert rgb_only.depth is None
        assert_equal(rgb_only.rgb, frame_after.rgb)
    finally:
        adapter.close()
