import sys
import types
from importlib.util import find_spec

import numpy as np
import torch

import genesis as gs
from genesis.vis.spatialrt_adapter import SpatialRTBatchRendererAdapter

from ..utils.assertions import assert_allclose


def test_pose_and_entity_motion(show_viewer, monkeypatch):
    if find_spec("spatialrt") is None or gs.backend != gs.cuda:
        spatialrt_mod = types.ModuleType("spatialrt")

        class _DynamicMeshRegistry:
            def __init__(self):
                self.meshes = []

            def add_link_mesh(self, verts_m, tris, color_rgb=(0.8, 0.8, 0.8)):
                half_extents = 0.5 * (verts_m.max(axis=0) - verts_m.min(axis=0))
                self.meshes.append((half_extents.astype(np.float32), np.array(color_rgb, dtype=np.float32), len(tris)))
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
            floor_z = float(verts_m[:, 2].mean())
            floor_rgb = (
                np.array([0.4, 0.5, 0.6], dtype=np.float32)
                if tri_colors_rgb is None
                else tri_colors_rgb.mean(axis=0).astype(np.float32)
            )
            np.savez(out_capsule_path, floor_z=np.float32(floor_z), floor_rgb=floor_rgb, n_tris=np.int32(len(tris)))
            return out_capsule_path

        def _build_demo_arena_capsule(out_capsule_path, device="cpu", face_res=160):
            del device, face_res
            np.savez(
                out_capsule_path,
                floor_z=np.float32(0.0),
                floor_rgb=np.array([0.5, 0.5, 0.5], dtype=np.float32),
                n_tris=np.int32(0),
            )
            return out_capsule_path

        class _SplitSpaceCameraCfg:
            def __init__(
                self,
                capsule_path,
                width=128,
                height=128,
                offset_pos=(0.0, 0.0, 0.0),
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
                    self.floor_z = float(cap["floor_z"])
                    self.floor_rgb = torch.tensor(cap["floor_rgb"], dtype=torch.float32, device=self.device)
                    self.n_static_tris = int(cap["n_tris"])

            def render_from_isaac_states(self, base_pos_w, base_quat_wxyz, dynamic_link_states_w=None):
                # Raycast an orthographic-aligned pinhole view along +X (or rotated by base_quat_wxyz) against the
                # exported static floor plane and dynamic rigid boxes so pose and entity motion alter color and depth.
                n_cams = base_pos_w.shape[0]
                h, w = self.cfg.height, self.cfg.width
                v_coords = torch.linspace(0.25, -0.25, h, dtype=torch.float32, device=self.device)
                u_coords = torch.linspace(0.25, -0.25, w, dtype=torch.float32, device=self.device)
                grid_v, grid_u = torch.meshgrid(v_coords, u_coords, indexing="ij")
                local_dirs = torch.nn.functional.normalize(
                    torch.stack((torch.ones_like(grid_u), grid_u, grid_v), dim=-1), dim=-1
                )

                qw = base_quat_wxyz[:, 0].reshape(n_cams, 1, 1, 1)
                qv = base_quat_wxyz[:, 1:4].reshape(n_cams, 1, 1, 3)
                dirs_b = local_dirs[None].expand(n_cams, h, w, 3)
                cross1 = 2.0 * torch.linalg.cross(qv, dirs_b, dim=-1)
                ray_dirs = dirs_b + qw * cross1 + torch.linalg.cross(qv, cross1, dim=-1)
                ray_orig = base_pos_w[:, None, None, :].expand(n_cams, h, w, 3)

                depth_m = torch.full((n_cams, h, w), 20.0, dtype=torch.float32, device=self.device)
                rgb_img = torch.broadcast_to(
                    torch.tensor([0.55, 0.70, 0.90], dtype=torch.float32, device=self.device),
                    (n_cams, h, w, 3),
                ).clone()

                if self.n_static_tris > 0:
                    denom = torch.where(
                        ray_dirs[..., 2].abs() > 1e-6,
                        ray_dirs[..., 2],
                        torch.ones_like(ray_dirs[..., 2]),
                    )
                    t_floor = (self.floor_z - ray_orig[..., 2]) / denom
                    hit_floor = (ray_dirs[..., 2] < -1e-5) & (t_floor > 0.05) & (t_floor < depth_m)
                    depth_m = torch.where(hit_floor, t_floor, depth_m)
                    rgb_img = torch.where(hit_floor[..., None], self.floor_rgb, rgb_img)

                if self.dynamic_meshes is not None and dynamic_link_states_w is not None:
                    inv_dirs = torch.where(
                        ray_dirs.abs() > 1e-6,
                        1.0 / torch.where(ray_dirs.abs() > 1e-6, ray_dirs, torch.ones_like(ray_dirs)),
                        torch.full_like(ray_dirs, 1e6),
                    )
                    for link_idx, (half_ext, box_rgb_np, _) in enumerate(self.dynamic_meshes.meshes):
                        box_center = dynamic_link_states_w[:, link_idx, :3][:, None, None, :]
                        half_t = torch.tensor(half_ext, dtype=torch.float32, device=self.device)
                        box_rgb = torch.tensor(box_rgb_np, dtype=torch.float32, device=self.device)
                        t0 = (box_center - half_t - ray_orig) * inv_dirs
                        t1 = (box_center + half_t - ray_orig) * inv_dirs
                        t_enter = torch.minimum(t0, t1).amax(dim=-1)
                        t_exit = torch.maximum(t0, t1).amin(dim=-1)
                        t_min_pos = torch.maximum(t_enter, torch.zeros_like(t_enter))
                        hit_box = (t_exit >= t_min_pos) & (t_enter > 0.02) & (t_enter < depth_m)
                        depth_m = torch.where(hit_box, t_enter, depth_m)
                        rgb_img = torch.where(hit_box[..., None], box_rgb, rgb_img)

                return torch.cat((rgb_img, depth_m[..., None]), dim=-1)

        spatialrt_mod.DynamicMeshRegistry = _DynamicMeshRegistry
        spatialrt_mod.SplitSpaceCameraCfg = _SplitSpaceCameraCfg
        spatialrt_mod.SplitSpaceSensor = _SplitSpaceSensor
        spatialrt_mod.bake_capsule_from_mesh_gpu = _bake_capsule_from_mesh_gpu
        spatialrt_mod.build_demo_arena_capsule = _build_demo_arena_capsule
        monkeypatch.setitem(sys.modules, "spatialrt", spatialrt_mod)

    n_envs = 2
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.02,
            gravity=(0.0, 0.0, -9.81),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -1.8, 0.8),
            camera_lookat=(1.0, 0.0, 0.35),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(
            plane_size=(6.0, 6.0),
        ),
        surface=gs.surfaces.Default(
            color=(0.20, 0.65, 0.30, 1.0),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(1.0, 0.0, 0.50),
            size=(0.30, 0.30, 0.30),
        ),
        surface=gs.surfaces.Default(
            color=(0.90, 0.25, 0.15, 1.0),
        ),
    )
    scene.build(n_envs=n_envs)

    adapter = SpatialRTBatchRendererAdapter(
        n_envs=n_envs,
        width=32,
        height=32,
        entities=scene.entities,
        face_res=48,
    )
    try:
        # Environment 0 is closer to the box at x=1.0 than environment 1, both aiming along +X at z=0.50.
        cam_pos = torch.tensor([[0.20, 0.0, 0.50], [-0.30, 0.0, 0.50]], dtype=torch.float32, device=adapter.device)
        cam_quat = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=adapter.device
        )

        frame0 = adapter.render(cam_pos, cam_quat, depth=True)
        center_depth_0 = frame0.depth[:, 16, 16]

        # Front face of the 0.30 m box centered at x=1.0 lies at x=0.85 -> 0.65 m from env 0 and 1.15 m from env 1.
        assert_allclose(center_depth_0[1] - center_depth_0[0], 0.50, atol=0.05)
        assert (frame0.rgb[:, 16, 16, 0] > frame0.rgb[:, 16, 16, 2] + 0.20).all()

        # Step simulation so the box falls below the z=0.50 optical axis, revealing background behind the center ray.
        for _ in range(18):
            scene.step()

        frame1 = adapter.render(cam_pos, cam_quat, depth=True)
        assert (frame1.depth[:, 16, 16] > center_depth_0 + 1.0).all()
        assert ((frame1.rgb - frame0.rgb).abs().mean(dim=(1, 2, 3)) > 0.01).all()

        rgb_only = adapter.render(cam_pos, cam_quat, depth=False)
        assert rgb_only.depth is None
        assert_allclose(rgb_only.rgb, frame1.rgb, atol=1e-4)
    finally:
        adapter.close()
