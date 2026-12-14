from collections.abc import Sequence
import pathlib
import tempfile
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

try:
    import spatialrt
except ImportError:
    spatialrt = None

import genesis as gs
from genesis.options.surfaces import _resolve_albedo
import genesis.utils.geom as gu
from genesis.utils.misc import tensor_to_array

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity import RigidEntity, RigidVisGeom
    from genesis.engine.solvers.rigid.rigid_solver import RigidSolver

# Vertical clearance [m] above the upper static z bound for auto-generated light-field probes so cubemap rays
# originate in free space above horizontal floor or tabletop triangles rather than coplanar with their faces.
DEFAULT_PROBE_CLEARANCE_Z = 0.65


class SpatialRTRenderResult(NamedTuple):
    """Batched color and metric depth tensors returned by ``SpatialRTBatchRendererAdapter.render``."""

    rgb: torch.Tensor
    """Color tensor with shape ``(n_envs, height, width, 3)``."""
    depth: torch.Tensor | None
    """Metric depth tensor with shape ``(n_envs, height, width)`` when requested, otherwise ``None``."""


class _FixedVGeomRecord(NamedTuple):
    vgeom: "RigidVisGeom"
    mesh_face_rgbs: np.ndarray | None
    factor: tuple[float, float, float]
    rgb: tuple[float, float, float]


class _DynamicVGeomRecord(NamedTuple):
    vgeom: "RigidVisGeom"
    rgb: tuple[float, float, float]


@gs.assert_initialized
class SpatialRTBatchRendererAdapter:
    """Batched red, green, blue, and depth (RGB-D) renderer adapter backed by the optional ``spatialrt`` package.

    Exports fixed rigid visual geometry into a shared SpatialRT scene capsule and streams live poses of movable rigid
    visual geometries into ``SplitSpaceSensor`` across parallel environments. Image-textured surfaces are shaded by
    combining their mean texel color with ``image_color`` and the surface ``base_color_factor`` tint. Authored vertex
    or face colors on untextured meshes are baked per triangle for fixed visual geometries and averaged into a uniform
    color for movable visual geometries.

    Parameters
    ----------
    n_envs : int
        Number of parallel camera views to render per batch.
    width : int, optional
        Rendered image width in pixels. Defaults to 128.
    height : int, optional
        Rendered image height in pixels. Defaults to 128.
    entities : Sequence[RigidEntity], optional
        Built Genesis rigid entities whose fixed visual geometries populate the static scene capsule when
        ``capsule_path`` is omitted and whose movable visual geometries update dynamically at each ``render`` call.
        Defaults to ``()``.
    capsule_path : str | pathlib.Path | None, optional
        Path to a pre-baked SpatialRT ``.npz`` scene capsule. Defaults to ``None``, which bakes a temporary capsule
        from ``entities`` (or a demo arena when no fixed geometry is supplied).
    probe_positions : torch.Tensor | np.ndarray | None, optional
        World-space light-field probe coordinates in meters with shape ``(n_probes, 3)`` used when auto-baking static
        geometry. Defaults to ``None``, which places a 3x3 horizontal probe grid across the static x-y bounds at
        ``DEFAULT_PROBE_CLEARANCE_Z`` meters above the upper static z bound.
    face_res : int, optional
        Cubemap probe face resolution in pixels when baking a temporary capsule. Defaults to 160.
    device : str | torch.device | None, optional
        Target execution device. Defaults to ``None``, which selects ``gs.device``.
    """

    def __init__(
        self,
        n_envs: int,
        width: int = 128,
        height: int = 128,
        entities: "Sequence[RigidEntity]" = (),
        capsule_path: str | pathlib.Path | None = None,
        probe_positions: torch.Tensor | np.ndarray | None = None,
        face_res: int = 160,
        device: str | torch.device | None = None,
    ) -> None:
        if width <= 0 or height <= 0:
            gs.raise_exception(f"SpatialRT resolution must be positive, got ({width}, {height}).")
        if n_envs <= 0:
            gs.raise_exception(f"n_envs must be positive, got {n_envs}.")
        if face_res <= 0:
            gs.raise_exception(f"face_res must be positive, got {face_res}.")
        if spatialrt is None:
            gs.raise_exception(
                "SpatialRTBatchRendererAdapter requires the optional 'spatialrt' package. "
                "Install via: pip install git+https://github.com/xkqin/SpatialRT.git"
            )

        self.n_envs = n_envs
        self.width = width
        self.height = height
        self.device = gs.device if device is None else torch.device(device)
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._rigid_solver: "RigidSolver | None" = None
        self._dyn_vgeoms_idx: tuple[int, ...] = ()

        static_faces_parts: list[np.ndarray] = []
        static_colors_parts: list[np.ndarray] = []
        vert_offset = 0
        fixed_vgeoms: list[_FixedVGeomRecord] = []
        dyn_vgeoms: list[_DynamicVGeomRecord] = []
        seen_solver: "RigidSolver | None" = None

        for entity in entities:
            for link in entity.links:
                for vgeom in link.vgeoms:
                    if seen_solver is None:
                        seen_solver = vgeom.solver
                    elif vgeom.solver is not seen_solver:
                        gs.raise_exception("SpatialRTBatchRendererAdapter requires entities from a single scene.")
                    if vgeom.is_fixed and capsule_path is not None:
                        continue
                    if vgeom.active_envs_mask is not None and not vgeom.active_envs_mask.all():
                        gs.raise_exception(
                            "SpatialRTBatchRendererAdapter requires homogeneous entities active in all environments."
                        )
                    if vgeom.desc.dynamic_vertices is not None:
                        gs.raise_exception(
                            "SpatialRTBatchRendererAdapter draws rigid visual meshes posed by their geometry frame "
                            "and rejects 'gs.surfaces.DynamicVertices'."
                        )

                    if vgeom.surface.transmission_factor > gs.EPS:
                        gs.raise_exception("SpatialRTBatchRendererAdapter requires opaque surfaces.")
                    opacity_spec = (
                        vgeom.surface.opacity_texture
                        if isinstance(vgeom.surface, (gs.surfaces.BSDF, gs.surfaces.Metal, gs.surfaces.Plastic))
                        else None
                    )
                    opacity_textures = (
                        opacity_spec.textures
                        if isinstance(opacity_spec, gs.textures.BatchTexture)
                        else (opacity_spec,)
                    )
                    for opacity_tex in opacity_textures:
                        if isinstance(opacity_tex, gs.textures.DynamicTexture):
                            gs.raise_exception("SpatialRTBatchRendererAdapter rejects 'gs.textures.DynamicTexture'.")
                        if isinstance(opacity_tex, gs.textures.ImageTexture):
                            op_tint = np.atleast_1d(opacity_tex.image_color)
                            has_op_alpha = (
                                opacity_tex.image_array is not None and opacity_tex.image_array.min() < 255
                            ) or (op_tint.size > 0 and op_tint[0] < 1.0 - gs.EPS)
                            if has_op_alpha:
                                gs.raise_exception("SpatialRTBatchRendererAdapter requires opaque surfaces.")
                        elif isinstance(opacity_tex, gs.textures.ColorTexture) and opacity_tex.color is not None:
                            op_col = np.atleast_1d(opacity_tex.color)
                            if op_col.size > 0 and op_col[0] < 1.0 - gs.EPS:
                                gs.raise_exception("SpatialRTBatchRendererAdapter requires opaque surfaces.")
                    raw_tex_spec = _resolve_albedo(vgeom.surface.texture, vgeom.surface.emission)
                    mesh_face_rgbs: np.ndarray | None = None
                    mesh_mean_rgb: tuple[float, float, float] | None = None
                    if raw_tex_spec is None:
                        visual = vgeom.trimesh.visual
                        if visual.defined and visual.kind in ("vertex", "face"):
                            raw_colors = visual.vertex_colors if visual.kind == "vertex" else visual.face_colors
                            if len(raw_colors) > 0:
                                raw_arr = np.array(raw_colors)
                                is_unit = np.issubdtype(raw_arr.dtype, np.floating) and raw_arr.max() <= 1.0 + gs.EPS
                                colors_f = raw_arr if is_unit else raw_arr / 255.0
                                if colors_f.ndim == 1:
                                    colors_f = colors_f[None]
                                if colors_f.shape[-1] in (2, 4) and (colors_f[..., -1] < 1.0 - gs.EPS).any():
                                    gs.raise_exception("SpatialRTBatchRendererAdapter requires opaque surfaces.")
                                authored_rgb = (
                                    np.broadcast_to(colors_f[..., :1], shape=(len(colors_f), 3))
                                    if colors_f.shape[-1] < 3
                                    else colors_f[..., :3]
                                )
                                faces = vgeom.init_vfaces
                                if visual.kind == "vertex" and len(faces) > 0 and len(authored_rgb) > faces.max():
                                    mesh_face_rgbs = authored_rgb[faces].mean(axis=1)
                                elif visual.kind == "face" and len(authored_rgb) == len(faces):
                                    mesh_face_rgbs = authored_rgb
                                mean_src = mesh_face_rgbs if mesh_face_rgbs is not None else authored_rgb
                                mean_rgb = mean_src.mean(axis=0)
                                mesh_mean_rgb = tuple(mean_rgb.tolist())
                    raw_textures = (
                        raw_tex_spec.textures
                        if isinstance(raw_tex_spec, gs.textures.BatchTexture)
                        else (raw_tex_spec,)
                    )
                    for raw_tex in raw_textures:
                        if isinstance(raw_tex, gs.textures.ImageTexture) and raw_tex.channel == 2:
                            raw_tint = np.atleast_1d(raw_tex.image_color)
                            has_la_alpha = (
                                raw_tex.image_array is not None and raw_tex.image_array[..., 1].min() < 255
                            ) or (raw_tint.size >= 2 and raw_tint[1] < 1.0 - gs.EPS)
                            if has_la_alpha:
                                gs.raise_exception("SpatialRTBatchRendererAdapter requires opaque surfaces.")

                    rgba_spec = vgeom.surface.get_rgba(batch=True)
                    if isinstance(rgba_spec, gs.textures.DynamicTexture):
                        gs.raise_exception("SpatialRTBatchRendererAdapter rejects 'gs.textures.DynamicTexture'.")
                    geom_textures = (
                        rgba_spec.textures if isinstance(rgba_spec, gs.textures.BatchTexture) else (rgba_spec,)
                    )
                    geom_rgbs: list[tuple[float, float, float]] = []
                    for tex_idx, geom_texture in enumerate(geom_textures):
                        raw_cand = raw_textures[tex_idx % len(raw_textures)] if raw_textures else None
                        if isinstance(geom_texture, gs.textures.DynamicTexture):
                            gs.raise_exception("SpatialRTBatchRendererAdapter rejects 'gs.textures.DynamicTexture'.")
                        if isinstance(geom_texture, gs.textures.ImageTexture):
                            tint_1d = np.atleast_1d(geom_texture.image_color)
                            alpha_channels = (
                                (3,)
                                if isinstance(raw_cand, gs.textures.ImageTexture) and raw_cand.channel == 2
                                else (2, 4)
                            )
                            has_tex_alpha = (
                                geom_texture.image_array is not None
                                and geom_texture.image_array.ndim == 3
                                and geom_texture.image_array.shape[2] in alpha_channels
                                and geom_texture.image_array[..., -1].min() < 255
                            )
                            has_tint_alpha = tint_1d.size in alpha_channels and tint_1d[-1] < 1.0 - gs.EPS
                            if has_tex_alpha or has_tint_alpha:
                                gs.raise_exception("SpatialRTBatchRendererAdapter requires opaque surfaces.")
                            if isinstance(raw_cand, gs.textures.ColorTexture) and raw_cand.color is not None:
                                raw_c = np.atleast_1d(raw_cand.color)
                                if raw_c.size in (2, 4) and raw_c[-1] < 1.0 - gs.EPS:
                                    gs.raise_exception("SpatialRTBatchRendererAdapter requires opaque surfaces.")
                                c_ch = raw_c[:1] if raw_c.size < 3 else raw_c[:3]
                                shaded = np.broadcast_to(c_ch, shape=(3,))
                            elif isinstance(raw_cand, gs.textures.ImageTexture) and raw_cand.channel == 2:
                                raw_mean = (
                                    raw_cand.image_array.mean(axis=(0, 1)) / 255.0
                                    if raw_cand.image_array is not None
                                    else np.ones(shape=(2,))
                                )
                                raw_m = np.atleast_1d(raw_mean)
                                raw_t = np.atleast_1d(raw_cand.image_color)
                                base_rgb = np.broadcast_to(raw_m[:1], shape=(3,))
                                tint_rgb = np.broadcast_to(raw_t[:1], shape=(3,))
                                shaded = base_rgb * tint_rgb
                            else:
                                tex_mean = (
                                    geom_texture.image_array.mean(axis=(0, 1)) / 255.0
                                    if geom_texture.image_array is not None
                                    else np.ones(shape=(3,))
                                )
                                mean_1d = np.atleast_1d(tex_mean)
                                base_ch = mean_1d[:1] if mean_1d.size < 3 else mean_1d[:3]
                                tint_ch = tint_1d[:1] if tint_1d.size < 3 else tint_1d[:3]
                                base_rgb = np.broadcast_to(base_ch, shape=(3,))
                                tint_rgb = np.broadcast_to(tint_ch, shape=(3,))
                                shaded = base_rgb * tint_rgb
                            geom_rgbs.append(tuple(shaded.tolist()))
                        elif isinstance(geom_texture, gs.textures.ColorTexture) and geom_texture.color is not None:
                            color_1d = np.atleast_1d(geom_texture.color)
                            if color_1d.size in (2, 4) and color_1d[-1] < 1.0 - gs.EPS:
                                gs.raise_exception("SpatialRTBatchRendererAdapter requires opaque surfaces.")
                            if raw_cand is None and mesh_mean_rgb is not None:
                                geom_rgbs.append(mesh_mean_rgb)
                            else:
                                color_ch = color_1d[:1] if color_1d.size < 3 else color_1d[:3]
                                rgb_arr = np.broadcast_to(color_ch, shape=(3,))
                                geom_rgbs.append(tuple(rgb_arr.tolist()))
                        else:
                            geom_rgbs.append((0.75, 0.77, 0.80))
                    if len(geom_rgbs) > 1 and any(
                        not np.allclose(geom_rgbs[0], other_rgb, rtol=0.0, atol=gs.EPS) for other_rgb in geom_rgbs[1:]
                    ):
                        gs.raise_exception(
                            "SpatialRTBatchRendererAdapter requires uniform surface colors across environments "
                            "and rejects nonuniform 'gs.textures.BatchTexture'."
                        )
                    albedo_rgb = geom_rgbs[0] if geom_rgbs else (0.75, 0.77, 0.80)
                    factor = vgeom.surface.base_color_factor
                    rgb = (albedo_rgb[0] * factor[0], albedo_rgb[1] * factor[1], albedo_rgb[2] * factor[2])

                    if vgeom.is_fixed:
                        fixed_vgeoms.append(
                            _FixedVGeomRecord(vgeom=vgeom, mesh_face_rgbs=mesh_face_rgbs, factor=factor, rgb=rgb)
                        )
                    else:
                        dyn_vgeoms.append(_DynamicVGeomRecord(vgeom=vgeom, rgb=rgb))

        static_verts: np.ndarray | None = None
        static_faces: np.ndarray | None = None
        static_colors: np.ndarray | None = None
        if fixed_vgeoms and seen_solver is not None:
            fixed_indices = [rec.vgeom.idx for rec in fixed_vgeoms]
            fixed_pos = seen_solver.get_vgeoms_pos(fixed_indices, copy=None)
            fixed_quat = seen_solver.get_vgeoms_quat(fixed_indices, copy=None)
            if seen_solver.n_envs > 1:
                flipped_quat_mask = (fixed_quat * fixed_quat[:1]).sum(dim=-1, keepdim=True) < 0.0
                aligned_quat = torch.where(flipped_quat_mask, input=-fixed_quat, other=fixed_quat)
                ref_pos = fixed_pos[:1].expand_as(fixed_pos)
                ref_quat = fixed_quat[:1].expand_as(aligned_quat)
                is_same_pos = (
                    torch.isfinite(fixed_pos).all().item()
                    and torch.allclose(fixed_pos, ref_pos, rtol=0.0, atol=gs.EPS)
                )
                is_same_quat = (
                    torch.isfinite(aligned_quat).all().item()
                    and torch.allclose(aligned_quat, ref_quat, rtol=0.0, atol=gs.EPS)
                )
                if not (is_same_pos and is_same_quat):
                    gs.raise_exception(
                        "SpatialRTBatchRendererAdapter shares one static scene capsule across environments. "
                        "Fixed visual geometry with per-environment pose differences is unsupported."
                    )
            pos_0 = fixed_pos[0] if seen_solver.n_envs > 0 else fixed_pos
            quat_0 = fixed_quat[0] if seen_solver.n_envs > 0 else fixed_quat
            init_verts_parts: list[np.ndarray] = []
            vert_counts_list: list[int] = []
            nonempty_slots: list[int] = []
            for slot, rec in enumerate(fixed_vgeoms):
                init_verts = rec.vgeom.init_vverts
                faces = rec.vgeom.init_vfaces
                if len(init_verts) == 0 or len(faces) == 0:
                    continue
                nonempty_slots.append(slot)
                init_verts_parts.append(init_verts)
                vert_counts_list.append(len(init_verts))
                static_faces_parts.append(faces + vert_offset)
                if rec.mesh_face_rgbs is not None and len(rec.mesh_face_rgbs) == len(faces):
                    static_colors_parts.append(rec.mesh_face_rgbs * rec.factor)
                else:
                    static_colors_parts.append(np.tile(rec.rgb, reps=(len(faces), 1)))
                vert_offset += len(init_verts)
            if nonempty_slots:
                init_verts_cat = np.concatenate(init_verts_parts)
                init_verts_t = torch.as_tensor(init_verts_cat, dtype=gs.tc_float, device=pos_0.device)
                vert_counts = torch.tensor(vert_counts_list, device=pos_0.device)
                verts_pos = pos_0[nonempty_slots].repeat_interleave(vert_counts, dim=0)
                verts_quat = quat_0[nonempty_slots].repeat_interleave(vert_counts, dim=0)
                world_verts_t = gu.transform_by_trans_quat(init_verts_t, verts_pos, verts_quat)
                if not torch.isfinite(world_verts_t).all().item():
                    gs.raise_exception("SpatialRTBatchRendererAdapter requires finite static visual geometry vertices.")
                static_verts = tensor_to_array(world_verts_t)
                static_faces = np.concatenate(static_faces_parts)
                static_colors = np.concatenate(static_colors_parts)

        dyn_registry = None
        if dyn_vgeoms:
            dyn_registry = spatialrt.DynamicMeshRegistry()
            dyn_indices: list[int] = []
            for rec in dyn_vgeoms:
                dyn_registry.add_link_mesh(rec.vgeom.init_vverts, rec.vgeom.init_vfaces, color_rgb=rec.rgb)
                dyn_indices.append(rec.vgeom.idx)
            self._rigid_solver = seen_solver
            self._dyn_vgeoms_idx = tuple(dyn_indices)

        if capsule_path is None:
            self._tmp_dir = tempfile.TemporaryDirectory()
            auto_cap = pathlib.Path(self._tmp_dir.name) / "genesis_spatialrt_capsule.npz"
            if static_verts is not None and static_faces is not None and static_colors is not None:
                if probe_positions is None:
                    bounds_min = static_verts.min(axis=0)
                    bounds_max = static_verts.max(axis=0)
                    xs = np.linspace(start=bounds_min[0], stop=bounds_max[0], num=3)
                    ys = np.linspace(start=bounds_min[1], stop=bounds_max[1], num=3)
                    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
                    clearance_z = bounds_max[2] + DEFAULT_PROBE_CLEARANCE_Z
                    probe_z = np.full(shape=(grid_x.size,), fill_value=clearance_z)
                    resolved_probes = np.stack(arrays=(grid_x.reshape(-1), grid_y.reshape(-1), probe_z), axis=-1)
                else:
                    resolved_probes = tensor_to_array(probe_positions)
                    if (
                        resolved_probes.ndim != 2
                        or resolved_probes.shape[1] != 3
                        or len(resolved_probes) == 0
                        or not np.isfinite(resolved_probes).all()
                    ):
                        gs.raise_exception(
                            f"Expected finite probe_positions with shape (n_probes, 3), got {resolved_probes.shape}."
                        )
                spatialrt.bake_capsule_from_mesh_gpu(
                    static_verts,
                    static_faces,
                    resolved_probes,
                    auto_cap,
                    tri_colors_rgb=static_colors,
                    face_res=face_res,
                    device=self.device,
                )
            else:
                spatialrt.build_demo_arena_capsule(auto_cap, device=self.device, face_res=face_res)
            resolved_cap = str(auto_cap)
        else:
            resolved_cap = str(capsule_path)

        cfg = spatialrt.SplitSpaceCameraCfg(
            capsule_path=resolved_cap,
            width=width,
            height=height,
            offset_pos=(0.0, 0.0, 0.0),
            offset_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        )
        self._sensor = spatialrt.SplitSpaceSensor(
            cfg=cfg, num_envs=n_envs, device=self.device, dynamic_meshes=dyn_registry
        )

    def render(
        self,
        cam_pos: torch.Tensor | np.ndarray,
        cam_quat_wxyz: torch.Tensor | np.ndarray,
        depth: bool = True,
    ) -> SpatialRTRenderResult:
        """Render batched color and optional metric depth tensors for the current scene state.

        Parameters
        ----------
        cam_pos : torch.Tensor | np.ndarray
            Camera positions in per-environment simulation coordinates in meters with shape ``(n_envs, 3)`` (excluding
            ``scene.envs_offset`` display shifts). When importing ``pos_gl = camera.get_pos()`` from a rasterizer,
            raytracer, or debug camera in a scene with ``env_spacing`` and ``split_envs=False``, subtract the bound
            environment's offset via
            ``offset = torch.as_tensor(scene.envs_offset[env_idx], dtype=gs.tc_float, device=pos_gl.device)``
            (where ``env_idx`` defaults to ``rendered_envs_idx[0]``, or ``0``) and broadcast a single-view ``(3,)``
            position to ``(n_envs, 3)``.
        cam_quat_wxyz : torch.Tensor | np.ndarray
            Camera orientations in ``(w, x, y, z)`` order with shape ``(n_envs, 4)``, expressed in SpatialRT's
            ``+X``-forward, ``+Y``-left, ``+Z``-up camera frame. Convert an orientation ``quat_gl`` from Genesis's
            ``-Z``-forward, ``+Y``-up optical frame (such as ``camera.get_quat()`` or
            ``gu.T_to_quat(gu.pos_lookat_up_to_T(pos, lookat, up))``, broadcast to ``(n_envs, 4)`` when single-view)
            via ``gu.transform_quat_by_quat(q_gl_to_srt, quat_gl)``: build ``q_gl_to_srt`` from
            ``euler = torch.tensor(data=[-0.5 * torch.pi, 0.0, 0.5 * torch.pi], device=quat_gl.device)`` with
            ``q_gl_to_srt = gu.xyz_to_quat(euler)`` for Torch tensors, or from
            ``euler = np.array(object=[-0.5 * np.pi, 0.0, 0.5 * np.pi])`` with
            ``q_gl_to_srt = np.broadcast_to(gu.xyz_to_quat(euler), shape=quat_gl.shape)`` for NumPy arrays.
        depth : bool, optional
            Whether to return the metric depth channel alongside color. Defaults to ``True``.

        Returns
        -------
        SpatialRTRenderResult
            Named result containing ``rgb`` ``(n_envs, height, width, 3)`` and ``depth`` ``(n_envs, height, width)``
            (or ``None`` when ``depth=False``).
        """
        pos_t = torch.as_tensor(cam_pos, dtype=torch.float32, device=self.device)
        quat_t = torch.as_tensor(cam_quat_wxyz, dtype=torch.float32, device=self.device)
        if pos_t.shape != (self.n_envs, 3):
            gs.raise_exception(f"Expected cam_pos shape ({self.n_envs}, 3), got {tuple(pos_t.shape)}.")
        if quat_t.shape != (self.n_envs, 4):
            gs.raise_exception(f"Expected cam_quat_wxyz shape ({self.n_envs}, 4), got {tuple(quat_t.shape)}.")

        dyn_states = None
        if self._rigid_solver is not None and self._dyn_vgeoms_idx:
            vgeom_pos = self._rigid_solver.get_vgeoms_pos(self._dyn_vgeoms_idx, copy=None)
            vgeom_quat = self._rigid_solver.get_vgeoms_quat(self._dyn_vgeoms_idx, copy=None)
            if vgeom_pos.ndim == 2:
                vgeom_pos = vgeom_pos[None]
                vgeom_quat = vgeom_quat[None]
            pos_w = torch.as_tensor(vgeom_pos, dtype=torch.float32, device=self.device)
            quat_w = torch.as_tensor(vgeom_quat, dtype=torch.float32, device=self.device)
            dyn_states = torch.cat(tensors=(pos_w, quat_w), dim=-1)

        rgbd = self._sensor.render_from_isaac_states(
            base_pos_w=pos_t, base_quat_wxyz=quat_t, dynamic_link_states_w=dyn_states
        )
        if not isinstance(rgbd, torch.Tensor):
            rgbd = torch.as_tensor(rgbd, device=self.device)
        return SpatialRTRenderResult(rgb=rgbd[..., :3], depth=rgbd[..., 3] if depth else None)

    def close(self) -> None:
        """Remove any temporary auto-baked scene capsule directory."""
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None
