"""
Camera sensors for rendering: Rasterizer, Raytracer, and Batch Renderer.
"""

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
import torch

import trimesh

import genesis as gs
from genesis.engine.light import Light, LightDescription, build_lights
from genesis.engine.render_context import ArrayRef, MeshGeometry, Shape, StaticMeshBatch
from genesis.engine.state_change import StateChange, Subscriber, TrackableMixin, Tracker
from genesis.options.renderers import BatchRenderer as BatchRendererOptions
from genesis.options.sensors import BatchRendererCameraOptions, RasterizerCameraOptions, RaytracerCameraOptions
from genesis.options.vis import FisheyeLens, ThinLens, VisOptions
from genesis.typing import IndexType, LaxFArrayType
from genesis.utils.data import ArrayItem, ConfigItem, DataItem, DataKind, ScalarItem
from genesis.utils.geom import (
    T_to_pos_lookat_up,
    T_to_quat,
    T_to_trans,
    fisheye_pixels_to_rays,
    pos_lookat_up_to_T,
    trans_quat_to_T,
    transform_by_trans_quat,
    transform_quat_by_quat,
)
from genesis.utils.misc import indices_to_mask, qd_from_torch, qd_to_torch, tensor_to_array
from genesis.vis.batch_renderer import BatchRenderer
from genesis.vis.rasterizer import Rasterizer
from genesis.vis.rasterizer_context import RasterizerContext

from .base_sensor import (
    ArrayT,
    KinematicSensorArrayMixin,
    LinkPoseSensorMixin,
    OptionsT,
    Sensor,
    SensorArray,
)

if TYPE_CHECKING:
    from genesis.engine.scene import Scene
    from genesis.engine.simulator import Simulator
    from genesis.engine.states.solvers import SystemCheckpoint

    from .sensor_manager import SensorManager


# ========================== Data Class ==========================


class CameraReturnType(NamedTuple):
    """Camera sensor return data."""

    rgb: torch.Tensor


class CameraView(NamedTuple):
    """The volume a camera sees: its rays between two depths."""

    depths: tuple[float, float]
    """The depths bounding the view, the near one zero for a view reaching the center of projection."""
    lens: FisheyeLens | None
    """The lens of a fisheye camera, None for a pinhole camera."""
    is_disk: bool
    """Whether the image holds its inscribed disk alone, the image as a whole otherwise."""
    is_radial: bool
    """Whether the depths are distances along each ray, planes orthogonal to the line of sight otherwise."""


class MinimalVisualizerWrapper:
    """A stand-in for the visualizer that BatchRenderer reads its cameras and rasterizer context from."""

    def __init__(self, scene: "Scene", cameras: list["BatchRendererCameraWrapper"], vis_options: VisOptions):
        self.scene = scene
        self._cameras = cameras

        # Create a minimal rasterizer context for camera frustum visualization (required by BatchRenderer even though
        # cameras don't render frustums)
        self._context = RasterizerContext(vis_options)
        self._context.build(scene, scene.sim.render_context.get_lights(), scene.env_spacing)
        self._context.reset()

    def destroy(self) -> None:
        self._context.destroy()


class BaseCameraWrapper:
    """
    The record of one camera a renderer backend reads: its intrinsics and its index among the sensors of the scene,
    both fixed at build.
    """

    def __init__(self, sensor: "CameraSensor"):
        self.uid = sensor.idx
        self.res = sensor.options.res
        self.fov = sensor.options.fov
        self.near = sensor.options.near
        self.far = sensor.options.far


class RasterizerCameraWrapper(BaseCameraWrapper):
    """Lightweight wrapper object used by the rasterizer backend."""

    def __init__(self, sensor: "RasterizerCameraSensor"):
        super().__init__(sensor)
        self.aspect_ratio = self.res[0] / self.res[1]
        self.model = sensor.options.model
        self.lens = sensor._lens


class BatchRendererCameraWrapper(BaseCameraWrapper):
    """Wrapper object used by the batch renderer backend."""

    def __init__(self, sensor: "BatchRendererCameraSensor", n_envs: int):
        super().__init__(sensor)
        self.n_envs = n_envs
        self.model = sensor.options.model

        pos = torch.tensor(sensor.options.pos, dtype=gs.tc_float, device=gs.device)
        lookat = torch.tensor(sensor.options.lookat, dtype=gs.tc_float, device=gs.device)
        up = torch.tensor(sensor.options.up, dtype=gs.tc_float, device=gs.device)
        self._pos = pos
        self.transform = pos_lookat_up_to_T(pos, lookat, up)

    def set_transform(self, camera_T: torch.Tensor) -> None:
        """Set the world pose of the camera, which the batch renderer reads at its next render."""
        self.transform = camera_T
        self._pos = T_to_trans(camera_T)

    def get_pos(self) -> torch.Tensor:
        """Return the camera position the batch renderer reads, per environment."""
        if self._pos.ndim > 1 or self.n_envs == 0:
            return self._pos
        return self._pos[None].expand((self.n_envs, -1))

    def get_quat(self) -> torch.Tensor:
        """Return the camera quaternion the batch renderer reads, per environment."""
        quat = T_to_quat(self.transform)
        if quat.ndim > 1 or self.n_envs == 0:
            return quat
        return quat[None].expand((self.n_envs, -1))


# ========================== Base Camera Array and Handle ==========================


class CameraSensorArray(KinematicSensorArrayMixin, SensorArray[OptionsT, CameraReturnType]):
    """
    Array of the cameras of one backend, rendering an RGB frame per environment on read and keeping the frames between
    reads.

    A read renders a camera again once the scene stepped, a solver moved geometry or visual appearance changed since
    its last render, and a reset drops every frame. A backend implements `_apply_camera_transform` and
    `_render_current_state`.
    """

    # Cameras render on read (see read), so the per-step ring pipeline and the options it implements are refused
    has_ring_pipeline: ClassVar[bool] = False
    # Whether the backend renders every camera of the type in one pass (see _render_current_state)
    has_batch_render: ClassVar[bool] = False

    def __init__(self, sim: "Simulator", manager: "SensorManager"):
        super().__init__(sim, manager)
        # The frame of each camera, (B, h, w, 3) uint8, released by destroy
        self.images: list[torch.Tensor] = []
        self._geometry_trackers: list[Tracker] = []
        self._visual_subscriber: Subscriber | None = None

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        n_envs_ = self.n_envs_
        # Populate the inherited pose-offset tables from each camera's offset_T or (pos, lookat, up) so get_pos,
        # get_quat, move_to_attach, and set_pos_offset / set_quat_offset share one source of truth.
        offsets_pos_list: list[torch.Tensor] = []
        offsets_quat_list: list[torch.Tensor] = []
        for sensor in self._sensors:
            options = sensor.options
            if sensor.link is not None and options.offset_T is not None:
                offset_T = torch.as_tensor(options.offset_T, dtype=gs.tc_float, device=gs.device)
                offset_pos = offset_T[:3, 3]
                offset_quat = T_to_quat(offset_T)
            else:
                offset_pos = torch.as_tensor(options.pos, dtype=gs.tc_float, device=gs.device)
                lookat = torch.as_tensor(options.lookat, dtype=gs.tc_float, device=gs.device)
                up = torch.as_tensor(options.up, dtype=gs.tc_float, device=gs.device)
                offset_quat = T_to_quat(pos_lookat_up_to_T(offset_pos, lookat, up))
            offsets_pos_list.append(offset_pos)
            offsets_quat_list.append(offset_quat)
        offsets_pos = torch.stack(offsets_pos_list, dim=0)[:, None].expand(-1, n_envs_, -1).contiguous()
        offsets_quat = torch.stack(offsets_quat_list, dim=0)[:, None].expand(-1, n_envs_, -1).contiguous()
        qd_from_torch(self.attachment_info.offsets_pos, offsets_pos)
        qd_from_torch(self.attachment_info.offsets_quat, offsets_quat)

        # The frames of each camera, written by the renders and served by the reads
        for sensor in self._sensors:
            w, h = sensor.options.res
            self.images.append(torch.zeros((n_envs_, h, w, 3), dtype=torch.uint8, device=gs.device))

        # Bitmask tracking whether each camera's cached frame matches the current scene state
        self._rendered_mask: int = 0
        # Track solver geometry changes lazily (zero per-setter overhead, no back-reference on solvers) and subscribe
        # to visual changes on render_context so setters outside a step invalidate cached frames automatically.
        self._geometry_trackers = [solver.changelog.track(StateChange.GEOMETRY) for solver in self._sim.active_solvers]
        self._visual_subscriber = Subscriber(
            to=frozenset((StateChange.VISUAL,)), callback=lambda *args, **kwargs: self.forget_frames()
        )
        self._sim.render_context.subscribe(self._visual_subscriber)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield camera pose offsets and cached rendered frames (as DERIVED so minimal trajectories omit frames)."""
        yield from super().data
        for i_s, images in enumerate(self.images):
            yield ArrayItem(f"images.{i_s}", DataKind.DERIVED, images, envs_axis=0)
        yield ScalarItem("rendered_mask", DataKind.DERIVED, self, "_rendered_mask")

    def load_checkpoint(
        self,
        checkpoint: "SystemCheckpoint",
        *,
        boundary_only: bool = False,
        envs_idx: IndexType | None = None,
    ) -> list[DataItem]:
        items = super().load_checkpoint(checkpoint, boundary_only=boundary_only, envs_idx=envs_idx)
        if DataKind.INFO in checkpoint.kinds:
            self._sync_static_camera_poses(None)
        if DataKind.DERIVED not in checkpoint.kinds:
            self.forget_frames()
        # The restored frames (or fresh invalidation above) match the restored scene state, so drop pending geometry
        # changes produced by the restore itself.
        for tracker in self._geometry_trackers:
            tracker.pull()
        return items

    def destroy(self) -> None:
        if self._visual_subscriber is not None:
            self._sim.render_context.unsubscribe(self._visual_subscriber)
            self._visual_subscriber = None
        self._geometry_trackers.clear()
        self.images.clear()
        super().destroy()

    def reset(self, envs_idx: IndexType | None = None) -> None:
        """Drop the frames of every camera."""
        # FIXME: the frame cache keys on one flag per camera across the whole batch, so a partial-env reset invalidates
        # every environment. Extend frame freshness tracking to be per-env so envs_idx only refreshes reset envs.
        super().reset(envs_idx)
        self.forget_frames()

    # ========================== Pose & Markers ==========================

    def _get_world_pose(
        self, sensors_idx: IndexType | None = None, envs_idx: IndexType | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._check_envs_idx(envs_idx)
        is_scalar = isinstance(sensors_idx, (int, np.integer))
        resolved = self._resolve_sensors_idx(sensors_idx)
        sensor_sel: Any = resolved[0] if is_scalar else slice(None) if sensors_idx is None else list(resolved)
        offset_pos = qd_to_torch(self.attachment_info.offsets_pos, envs_idx, transpose=True)
        offset_quat = qd_to_torch(self.attachment_info.offsets_quat, envs_idx, transpose=True)
        n_envs_sel = offset_pos.shape[0]

        links_pos = torch.zeros((n_envs_sel, self.n_sensors, 3), dtype=gs.tc_float, device=gs.device)
        links_quat = torch.zeros((n_envs_sel, self.n_sensors, 4), dtype=gs.tc_float, device=gs.device)
        links_quat[..., 0] = 1.0
        for group in self.solver_groups:
            pos = group.solver.get_links_pos(links_idx=group.links_idx, envs_idx=envs_idx, relative=False, copy=None)
            quat = group.solver.get_links_quat(links_idx=group.links_idx, envs_idx=envs_idx, relative=False, copy=None)
            if self.n_envs == 0:
                pos = pos[None]
                quat = quat[None]
            links_pos[:, group.sensor_cols] = pos
            links_quat[:, group.sensor_cols] = quat

        world_pos = transform_by_trans_quat(
            offset_pos[:, sensor_sel], links_pos[:, sensor_sel], links_quat[:, sensor_sel]
        )
        world_quat = transform_quat_by_quat(offset_quat[:, sensor_sel], links_quat[:, sensor_sel])
        if self.n_envs == 0:
            world_pos = world_pos[0]
            world_quat = world_quat[0]
        return world_pos, world_quat

    def get_pos(self, sensors_idx: IndexType | None = None, envs_idx: IndexType | None = None) -> torch.Tensor:
        """
        Return the world position of the selected cameras.

        Parameters
        ----------
        sensors_idx : IndexType | None, optional
            Camera selection in ``[0, n_sensors)`` (all cameras when ``None``). Defaults to ``None``.
        envs_idx : IndexType | None, optional
            Environment selection for parallelized scenes (all environments when ``None``). Defaults to ``None``.
        """
        return self._get_world_pose(sensors_idx, envs_idx)[0]

    def get_quat(self, sensors_idx: IndexType | None = None, envs_idx: IndexType | None = None) -> torch.Tensor:
        """
        Return the world orientation of the selected cameras, looking down their -z axis.

        Parameters
        ----------
        sensors_idx : IndexType | None, optional
            Camera selection in ``[0, n_sensors)`` (all cameras when ``None``). Defaults to ``None``.
        envs_idx : IndexType | None, optional
            Environment selection for parallelized scenes (all environments when ``None``). Defaults to ``None``.
        """
        return self._get_world_pose(sensors_idx, envs_idx)[1]

    def _apply_world_poses(self, indices: list[int]) -> None:
        if not indices:
            return
        world_pos, world_quat = self._get_world_pose(indices)
        for i_local, i_s in enumerate(indices):
            self._apply_camera_transform(i_s, trans_quat_to_T(world_pos[..., i_local, :], world_quat[..., i_local, :]))

    def _sync_static_camera_poses(self, sensors_idx: IndexType | None) -> None:
        self._apply_world_poses(
            [i_s for i_s in self._resolve_sensors_idx(sensors_idx) if self._sensors[i_s].link is None]
        )

    def set_pos_offset(
        self,
        pos_offset: LaxFArrayType,
        sensors_idx: IndexType | None = None,
        envs_idx: IndexType | None = None,
    ) -> None:
        super().set_pos_offset(pos_offset, sensors_idx, envs_idx)
        self._sync_static_camera_poses(sensors_idx)
        self.forget_frames()

    def set_quat_offset(
        self,
        quat_offset: LaxFArrayType,
        sensors_idx: IndexType | None = None,
        envs_idx: IndexType | None = None,
    ) -> None:
        super().set_quat_offset(quat_offset, sensors_idx, envs_idx)
        self._sync_static_camera_poses(sensors_idx)
        self.forget_frames()

    def _get_view(self, i_s: int) -> CameraView | None:
        """Return the volume camera ``i_s`` sees, None for a camera whose view its options do not state."""
        return None

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[StaticMeshBatch]:
        if not markers:
            all_meshes: list[trimesh.Trimesh] = []
            self._debug_geom_slices: list[tuple[int, slice]] = []
            link_solvers: list[TrackableMixin] = []
            for i_s in self._debug_sensors_idx:
                sensor = self._sensors[i_s]
                options = sensor.options
                if sensor.link is not None and sensor.link.entity.solver not in link_solvers:
                    link_solvers.append(sensor.link.entity.solver)
                start = len(all_meshes)
                # A solid sphere at the center of projection
                center_mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.01)
                center_mesh.visual.vertex_colors = (190, 190, 190, 255)
                all_meshes.append(center_mesh)
                # The view, translucent, apart so that it blends over the scene: the rays of the camera between two
                # depths, through a grid of rings of the image, its outer ring sampling the boundary of the image.
                view = self._get_view(i_s)
                if view is not None:
                    N_SIDE, N_RINGS = 16, 8
                    width, height = options.res
                    # The image boundary in pixels from the top-left corner of the image, rows going down, around the
                    # principal point
                    if view.lens is None:
                        center = np.array((0.5 * width, 0.5 * height))
                    else:
                        (fx, _, cx), (_, fy, cy), _ = view.lens.intrinsics
                        center = np.array((cx, cy))
                    if view.is_disk:
                        angles = np.linspace(0.0, 2.0 * np.pi, 4 * N_SIDE, endpoint=False)
                        image_boundary = center + 0.5 * min(width, height) * np.stack(
                            (np.cos(angles), -np.sin(angles)), axis=-1
                        )
                    else:
                        sides_pos = np.linspace(0.0, 1.0, N_SIDE, endpoint=False)
                        sides_end = np.ones_like(sides_pos)
                        image_boundary = np.concatenate(
                            (
                                np.stack((width * sides_pos, height * sides_end), axis=-1),
                                np.stack((width * sides_end, height * (1.0 - sides_pos)), axis=-1),
                                np.stack((width * (1.0 - sides_pos), 0.0 * sides_end), axis=-1),
                                np.stack((0.0 * sides_end, height * sides_pos), axis=-1),
                            )
                        )
                    n_boundary = len(image_boundary)
                    rings_pos = center + np.arange(1, N_RINGS + 1)[:, None, None] / N_RINGS * (image_boundary - center)
                    image_pos = np.concatenate((center[None], rings_pos.reshape((-1, 2))))
                    # The rays in the frame of the camera of OpenCV, then in that of the camera, looking along -z with
                    # y up
                    if view.lens is None:
                        f = 0.5 * height / np.tan(np.deg2rad(options.fov / 2.0))
                        rays_dir = np.concatenate(((image_pos - center) / f, np.ones((len(image_pos), 1))), axis=-1)
                    else:
                        rays_dir, _ = fisheye_pixels_to_rays(image_pos, (fx, fy, cx, cy), view.lens.distortion)
                    rays_dir[:, 1:] *= -1.0
                    rays_dir /= np.linalg.norm(rays_dir, axis=-1, keepdims=True) if view.is_radial else -rays_dir[:, 2:]
                    # A cap at each depth, a fan around the line of sight then a strip between consecutive rings, and
                    # the strip between the outer rings of the caps.
                    i_v = np.arange(n_boundary)
                    i_v_next = (i_v + 1) % n_boundary
                    cap_faces = [np.stack((np.zeros_like(i_v), 1 + i_v, 1 + i_v_next), axis=-1)]
                    for ring_start in range(1, 1 + (N_RINGS - 1) * n_boundary, n_boundary):
                        ring_v, ring_v_next = ring_start + i_v, ring_start + i_v_next
                        cap_faces.append(np.stack((ring_v, ring_v + n_boundary, ring_v_next), axis=-1))
                        cap_faces.append(
                            np.stack((ring_v_next, ring_v + n_boundary, ring_v_next + n_boundary), axis=-1)
                        )
                    cap_faces = np.concatenate(cap_faces)
                    n_cap = len(image_pos)
                    outer_v, outer_v_next = n_cap - n_boundary + i_v, n_cap - n_boundary + i_v_next
                    side_faces = np.concatenate(
                        (
                            np.stack((outer_v, outer_v + n_cap, outer_v_next), axis=-1),
                            np.stack((outer_v_next, outer_v + n_cap, outer_v_next + n_cap), axis=-1),
                        )
                    )
                    # The winding is made outward for the renderers culling back faces once validation has merged the
                    # near cap into the center of projection, for a depth of zero.
                    view_mesh = trimesh.Trimesh(
                        np.concatenate([depth * rays_dir for depth in view.depths]),
                        np.concatenate((cap_faces[:, ::-1], cap_faces + n_cap, side_faces)),
                        validate=True,
                    )
                    view_mesh.fix_normals()
                    view_mesh.visual.vertex_colors = (255, 255, 255, 38)
                    all_meshes.append(view_mesh)
                self._debug_geom_slices.append((i_s, slice(start, len(all_meshes))))
            n_envs_ = self.n_envs_
            invalidated_by = {**dict.fromkeys(link_solvers, (StateChange.GEOMETRY,)), self: (StateChange.MODEL,)}
            markers = (
                StaticMeshBatch(
                    geometries=tuple(
                        MeshGeometry(
                            surface=None,
                            visual=mesh.visual,
                            verts_ref=ArrayRef(mesh.vertices),
                            normals_ref=ArrayRef(mesh.vertex_normals),
                            faces_ref=ArrayRef(mesh.faces),
                        )
                        for mesh in all_meshes
                    ),
                    pos=torch.zeros((n_envs_, len(all_meshes), 3), dtype=gs.tc_float, device=gs.device),
                    quat=torch.zeros((n_envs_, len(all_meshes), 4), dtype=gs.tc_float, device=gs.device),
                    is_active=torch.ones((n_envs_, len(all_meshes)), dtype=gs.tc_bool, device=gs.device),
                    # Each camera follows its link, if any
                    invalidated_by=invalidated_by,
                ),
            )
        world_pos, world_quat = self._get_world_pose(self._debug_sensors_idx, envs_idx)
        pos, quat = markers[0].pos, markers[0].quat
        env_sel = slice(None) if envs_idx is None else envs_idx
        for i_local, (_, geom_slice) in enumerate(self._debug_geom_slices):
            pos[env_sel, geom_slice] = world_pos[..., i_local : i_local + 1, :]
            quat[env_sel, geom_slice] = world_quat[..., i_local : i_local + 1, :]
        return markers

    # ========================== Attachment handling ==========================

    def move_to_attach(self, sensors_idx: IndexType | None = None) -> None:
        """Move the selected attached cameras to their link pose composed with their offset."""
        attached = [i_s for i_s in self._resolve_sensors_idx(sensors_idx) if self._sensors[i_s].link is not None]
        if isinstance(sensors_idx, (int, np.integer)) and not attached:
            gs.raise_exception("Camera not attached to any rigid link.")
        self._apply_world_poses(attached)

    # ========================== Hooks for subclasses ==========================

    def _apply_camera_transform(self, i_s: int, camera_T: torch.Tensor) -> None:
        """Set the world pose of camera ``i_s`` in the backend."""
        raise NotImplementedError(f"{type(self).__name__} has not implemented `_apply_camera_transform()`.")

    def _render_current_state(self, i_s: int) -> None:
        """
        Render the current state of the scene for camera ``i_s`` into ``self.images[i_s]``, in every environment.

        A backend with `has_batch_render` also writes the frames of the other cameras of the type into their images.
        """
        raise NotImplementedError(f"{type(self).__name__} has not implemented `_render_current_state()`.")

    # ========================== Reads ==========================

    def forget_frames(self) -> None:
        """
        Drop the cached frames of every camera.

        The next read renders them again. A reset, a geometry/visual change, or a backend whose camera moved calls it.
        """
        self._rendered_mask = 0

    def _render(self, i_s: int, envs_idx: IndexType | None, *, copy: bool | None = True) -> torch.Tensor:
        """
        Return the frames of camera ``i_s`` in the selected environments (all of them when None), after rendering
        them again if the scene stepped or changed after the last render.
        """
        self._check_envs_idx(envs_idx)
        if any(tracker.is_modified() for tracker in self._geometry_trackers):
            for tracker in self._geometry_trackers:
                tracker.pull()
            self.forget_frames()

        if not (self._rendered_mask & (1 << i_s)):
            cameras_idx = list(range(self.n_sensors)) if self.has_batch_render else [i_s]
            # Only an attached camera moves here. A detached one keeps its last world pose
            self.move_to_attach(cameras_idx)
            self._render_current_state(i_s)
            for j_s in cameras_idx:
                self._rendered_mask |= 1 << j_s
        images = self.images[i_s]
        mask = indices_to_mask(envs_idx, boolean_mask=False, allow_fancy=copy is not False)
        frames = images[mask]
        if copy is True and not any(isinstance(entry, torch.Tensor) for entry in mask):
            frames = frames.clone()
        return frames

    def read(
        self,
        sensors_idx: IndexType | None = None,
        envs_idx: IndexType | None = None,
        *,
        is_ground_truth: bool = False,
        copy: bool | None = True,
    ) -> CameraReturnType:
        """
        Return the RGB frames of the selected cameras in ``envs_idx`` from the current state of the scene.

        When ``sensors_idx`` is an integer, ``rgb`` has shape ``([B,] h, w, 3)``. Otherwise ``rgb`` has shape
        ``([B,] n_cameras, h, w, 3)`` when the selected cameras share one resolution, or ``([B,] total_pixels, 3)``
        when resolutions differ. The ground truth of a camera is its frame.
        """
        self._check_envs_idx(envs_idx)
        is_scalar = isinstance(sensors_idx, (int, np.integer))
        resolved = self._resolve_sensors_idx(sensors_idx)
        if is_scalar:
            frames = self._render(resolved[0], envs_idx, copy=copy)
            if self.n_envs == 0:
                frames = frames[0]
            return CameraReturnType(rgb=frames)

        if copy is False:
            gs.raise_exception("Allocating memory is necessary but 'copy=False'.")
        frames = [self._render(i_s, envs_idx, copy=None) for i_s in resolved]
        if not frames:
            return CameraReturnType(rgb=None)
        if all(f.shape == frames[0].shape for f in frames[1:]):
            rgb = torch.stack(frames, dim=1)
        else:
            rgb = torch.cat([f.reshape((f.shape[0], -1, 3)) for f in frames], dim=1)
        if self.n_envs == 0:
            rgb = rgb[0]
        return CameraReturnType(rgb=rgb)


class CameraSensor(LinkPoseSensorMixin, Sensor[OptionsT, ArrayT]):
    """Handle of one camera: `read` renders its RGB frame from the current state of the scene."""

    @gs.assert_built
    def get_pos(self, envs_idx: IndexType | None = None) -> torch.Tensor:
        """Return the position of the camera in the world."""
        return self._array.get_pos(self._idx_local, envs_idx)

    @gs.assert_built
    def get_quat(self, envs_idx: IndexType | None = None) -> torch.Tensor:
        """Return the orientation of the camera in the world, looking down its -z axis."""
        return self._array.get_quat(self._idx_local, envs_idx)

    @gs.assert_built
    def move_to_attach(self) -> None:
        """Move the camera to the pose of the link it is attached to, composed with its offset."""
        self._array.move_to_attach(self._idx_local)


# ========================== Rasterizer Camera Sensor ==========================


class RasterizerCameraSensorArray(CameraSensorArray[RasterizerCameraOptions]):
    """
    Array of the rasterizer cameras, rendering with OpenGL.

    With a viewer they render through its rasterizer and context. Without one they render through an offscreen
    rasterizer and context of their own.
    """

    is_checkpointable: bool = True

    def __init__(self, sim: "Simulator", manager: "SensorManager"):
        super().__init__(sim, manager)
        self.renderer: Rasterizer | None = None
        self.context: RasterizerContext | None = None
        # Whether the renderer and the context are the array's own, those of the viewer staying with the viewer
        self._is_renderer_owned = False

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        scene = self._sim.scene
        if scene.viewer is not None:
            self.context = scene.visualizer.context
            self.renderer = scene.visualizer.rasterizer
        else:
            if not scene.sim.rigid_only and scene.n_envs > 1:
                gs.raise_exception("Rasterizer with n_envs > 1, does not work when using non rigid simulation")
            if scene.n_envs > 1:
                gs.logger.warning(
                    "Rasterizer with n_envs > 1 is slow as it doesn't do batched rendering consider using "
                    "BatchRenderer instead."
                )
            vis_options = VisOptions(
                show_world_frame=False,
                show_cameras=False,
                rendered_envs_idx=range(max(self.n_envs_, 1)),
            )
            self.context = RasterizerContext(vis_options)
            self.context.build(scene, scene.sim.render_context.get_lights(), scene.env_spacing)
            self.context.reset()
            self.renderer = Rasterizer(viewer=None, context=self.context)
            self.renderer.build()
            self._is_renderer_owned = True

        self._camera_wrappers = [RasterizerCameraWrapper(sensor) for sensor in self._sensors]
        self._is_camera_registered = [False] * self.n_sensors
        # The viewer's rasterizer takes the cameras at the first render, its visualizer being built after the sensors
        if self.renderer.offscreen:
            for i_s in range(self.n_sensors):
                self._ensure_camera_registered(i_s)

    def forget_frames(self) -> None:
        super().forget_frames()
        # The context syncs with the simulation once per step, so a reset or setter change must clear that
        if self.context is not None:
            self.context.reset()

    def destroy(self) -> None:
        if self._is_renderer_owned:
            self.renderer.destroy()
            self.context.destroy()
            self._is_renderer_owned = False
        self.renderer = None
        self.context = None
        super().destroy()

    def _get_view(self, i_s: int) -> CameraView:
        sensor = self._sensors[i_s]
        options = sensor.options
        return CameraView(
            depths=(options.near, options.far),
            lens=sensor._lens,
            is_disk=False,
            is_radial=sensor._lens is not None,
        )

    def _ensure_camera_registered(self, i_s: int) -> None:
        """Register camera ``i_s`` and its lights with the renderer, once."""
        if self._is_camera_registered[i_s]:
            return

        sensor = self._sensors[i_s]
        options = sensor.options
        lights = []
        for light_config in options.lights:
            color = light_config.get("color", (1.0, 1.0, 1.0))
            intensity = light_config.get("intensity", 1.0)
            if light_config.get("type", "directional") == "point":
                pos = light_config.get("pos", (0.0, 0.0, 5.0))
                light = gs.lights.PointLight(intensity=intensity, pos=pos, color=color)
            else:
                direction = light_config.get("dir", (0.0, 0.0, -1.0))
                light = gs.lights.DirectionalLight(intensity=intensity, dir=direction, color=color)
            lights.append(Light(LightDescription(light)))
        self.context.add_lights(build_lights(lights, self.n_envs))

        camera_wrapper = self._camera_wrappers[i_s]
        self.renderer.add_camera(camera_wrapper)

        pos, quat = self._get_world_pose(i_s)
        camera_wrapper.transform = tensor_to_array(trans_quat_to_T(pos, quat))
        self.renderer.update_camera(camera_wrapper)
        self._is_camera_registered[i_s] = True

    def _apply_camera_transform(self, i_s: int, camera_T: torch.Tensor) -> None:
        self._ensure_camera_registered(i_s)
        camera_wrapper = self._camera_wrappers[i_s]
        camera_wrapper.transform = tensor_to_array(camera_T)
        self.renderer.update_camera(camera_wrapper)

    def _render_current_state(self, i_s: int) -> None:
        self._ensure_camera_registered(i_s)

        self.renderer.update_scene()
        rgb_arr, _, _, _ = self.renderer.render_camera(
            self._camera_wrappers[i_s], rgb=True, depth=False, segmentation=False, normal=False, split_envs=True
        )

        # Ensure contiguous layout because the rendered array may have negative strides.
        rgb_tensor = torch.from_numpy(np.ascontiguousarray(rgb_arr)).to(dtype=torch.uint8, device=gs.device)

        if rgb_tensor.ndim == 3:
            # Single environment rendered - add batch dimension.
            rgb_tensor = rgb_tensor.unsqueeze(0)
        self.images[i_s].copy_(rgb_tensor)


class RasterizerCameraSensor(CameraSensor[RasterizerCameraOptions, RasterizerCameraSensorArray]):
    """
    Rasterizer camera sensor using OpenGL-based rendering.

    This sensor renders RGB images using the existing Rasterizer backend, but operates independently from the scene
    visualizer.
    """

    def __init__(self, options: RasterizerCameraOptions):
        super().__init__(options)
        # The lens of a fisheye camera, equidistant without calibration, None for a pinhole camera
        self._lens = options.lens
        if options.model == "fisheye" and options.lens is None:
            self._lens = FisheyeLens.equidistant(options.res, options.fov)


# ========================== Raytracer Camera Sensor ==========================


class RaytracerCameraSensorArray(CameraSensorArray[RaytracerCameraOptions]):
    """Array of the raytracer cameras, each a camera of the visualizer's LuisaRender path tracer."""

    is_checkpointable: bool = True

    def __init__(self, sim: "Simulator", manager: "SensorManager"):
        super().__init__(sim, manager)
        self._camera_objs: list = []

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        scene = self._sim.scene
        visualizer = scene.visualizer
        if visualizer.raytracer is None:
            gs.raise_exception(
                "RaytracerCameraSensor requires the scene to be created with `renderer=gs.renderers.RayTracer(...)`."
            )
        if self.n_envs > 1:
            gs.raise_exception(
                f"Raytracer camera sensors do not support multi-environment rendering (n_envs={self.n_envs}). "
                "Use BatchRenderer camera sensors for batched rendering."
            )

        lights_seen: set[tuple] = set()
        self._camera_objs = []
        for i_s, sensor in enumerate(self._sensors):
            options = sensor.options
            # Add deduplicated lights from options as mesh lights to the scene
            for light_config in options.lights:
                color = tuple(light_config.get("color", (1.0, 1.0, 1.0)))
                intensity = light_config.get("intensity", 1.0)
                radius = light_config.get("radius", 0.5)
                light_pos = tuple(light_config.get("pos", (0.0, 0.0, 5.0)))
                revert_dir = light_config.get("revert_dir", False)
                double_sided = light_config.get("double_sided", False)
                cutoff = light_config.get("cutoff", 180.0)
                light_key = (color, intensity, radius, light_pos, revert_dir, double_sided, cutoff)
                if light_key not in lights_seen:
                    lights_seen.add(light_key)
                    scene.add_mesh_light(
                        morph=gs.morphs.Sphere(pos=light_pos, radius=radius),
                        color=(*color, 1.0),
                        intensity=intensity,
                        revert_dir=revert_dir,
                        double_sided=double_sided,
                        cutoff=cutoff,
                    )

            pos_world, quat_world = self._get_world_pose(i_s)
            camera_T = trans_quat_to_T(pos_world, quat_world)
            pos, lookat, up = T_to_pos_lookat_up(tensor_to_array(camera_T[0] if self.n_envs > 0 else camera_T))
            lens = None
            if options.model == "thinlens":
                lens = ThinLens(
                    aperture=options.aperture,
                    focal_len=options.focal_len,
                    focus_dist=options.focus_dist,
                )
            camera_obj = visualizer.add_camera(
                res=options.res,
                pos=pos,
                lookat=lookat,
                up=up,
                model="pinhole",
                fov=options.fov,
                lens=lens,
                GUI=False,
                spp=options.spp,
                denoise=options.denoise,
                near=0.05,
                far=100.0,
                env_idx=None if self.n_envs == 0 else 0,
                debug=False,
            )
            self._camera_objs.append(camera_obj)

    def destroy(self) -> None:
        self._camera_objs.clear()
        super().destroy()

    def _get_view(self, i_s: int) -> CameraView:
        return CameraView(
            depths=(0.0, self._sensors[i_s].options.focus_dist), lens=None, is_disk=False, is_radial=False
        )

    def _apply_camera_transform(self, i_s: int, camera_T: torch.Tensor) -> None:
        self._camera_objs[i_s].set_pose(transform=camera_T[0] if self.n_envs > 0 else camera_T)

    def _render_current_state(self, i_s: int) -> None:
        rgb_arr, _, _, _ = self._camera_objs[i_s].render(
            rgb=True,
            depth=False,
            segmentation=False,
            colorize_seg=False,
            normal=False,
            antialiasing=False,
        )
        # Ensure contiguous layout because the rendered array may have negative strides.
        self.images[i_s][0] = torch.from_numpy(np.ascontiguousarray(rgb_arr)).to(dtype=torch.uint8, device=gs.device)


class RaytracerCameraSensor(CameraSensor[RaytracerCameraOptions, RaytracerCameraSensorArray]):
    """Raytracer camera sensor using LuisaRender path tracing."""


# ========================== Batch Renderer Camera Sensor ==========================


class BatchRendererCameraSensorArray(CameraSensorArray[BatchRendererCameraOptions]):
    """Array of the batch renderer cameras, all rendered in one pass by one Madrona GPU batch renderer.

    The renderer takes every camera at build with the lights of all of them. The cameras share one resolution.
    """

    is_checkpointable: bool = True
    has_batch_render: ClassVar[bool] = True

    def __init__(self, sim: "Simulator", manager: "SensorManager"):
        super().__init__(sim, manager)
        self.renderer: BatchRenderer | None = None
        self.visualizer_wrapper: MinimalVisualizerWrapper | None = None

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        if gs.backend != gs.cuda:
            gs.raise_exception("BatchRendererCameraSensor requires CUDA backend.")
        resolutions = {sensor.options.res for sensor in self._sensors}
        if len(resolutions) > 1:
            gs.raise_exception(
                f"All BatchRendererCameraSensor instances must have the same resolution. Found: {resolutions}"
            )
        if len({sensor.options.use_rasterizer for sensor in self._sensors}) > 1:
            gs.raise_exception("All BatchRendererCameraSensor instances must have the same 'use_rasterizer'.")

        self._camera_wrappers = [BatchRendererCameraWrapper(sensor, self.n_envs) for sensor in self._sensors]
        br_options = BatchRendererOptions(use_rasterizer=self._sensors[0].options.use_rasterizer)
        vis_options = VisOptions(
            show_world_frame=False,
            show_cameras=False,
            rendered_envs_idx=range(max(self.n_envs_, 1)),
        )
        self.visualizer_wrapper = MinimalVisualizerWrapper(self._sim.scene, self._camera_wrappers, vis_options)
        self.renderer = BatchRenderer(self.visualizer_wrapper, br_options, vis_options)

        for sensor in self._sensors:
            for light_config in sensor.options.lights:
                self.renderer.add_light(
                    pos=light_config.get("pos", (0.0, 0.0, 5.0)),
                    dir=light_config.get("dir", (0.0, 0.0, -1.0)),
                    color=light_config.get("color", (1.0, 1.0, 1.0)),
                    intensity=light_config.get("intensity", 1.0),
                    directional=light_config.get("directional", True),
                    castshadow=light_config.get("castshadow", True),
                    cutoff=light_config.get("cutoff", 45.0),
                    attenuation=light_config.get("attenuation", (1.0, 0.0, 0.0)),
                )

        self.renderer.build()

    def destroy(self) -> None:
        if self.renderer is not None:
            self.renderer.destroy()
            self.renderer = None
        if self.visualizer_wrapper is not None:
            self.visualizer_wrapper.destroy()
            self.visualizer_wrapper = None
        super().destroy()

    def _get_view(self, i_s: int) -> CameraView:
        options = self._sensors[i_s].options
        is_fisheye = options.model == "fisheye"
        return CameraView(
            depths=(options.near, options.far),
            lens=FisheyeLens.equidistant(options.res, options.fov) if is_fisheye else None,
            is_disk=is_fisheye and options.use_rasterizer,
            is_radial=not options.use_rasterizer,
        )

    def _render_current_state(self, i_s: int) -> None:
        # The array renders a frame once it decided a new one is due, while the batch renderer it owns follows neither
        # the setters nor a reset of the scene, so the images that renderer keeps are dropped first.
        self.renderer.reset()
        self.renderer.update_scene()

        rgb_arr, *_ = self.renderer.render(rgb=True, depth=False, segmentation=False, normal=False, antialiasing=False)

        # rgb_arr may be a tuple of arrays (one per camera) or a single array
        if isinstance(rgb_arr, (tuple, list)):
            rgb_arrs = [torch.as_tensor(arr).to(dtype=torch.uint8, device=gs.device) for arr in rgb_arr]
        else:
            rgb_arrs = torch.as_tensor(rgb_arr).to(dtype=torch.uint8, device=gs.device)

        for images, arr in zip(self.images, rgb_arrs):
            if arr.ndim == 3:
                arr = arr[None]
            images.copy_(arr)

    def _apply_camera_transform(self, i_s: int, camera_T: torch.Tensor) -> None:
        self._camera_wrappers[i_s].set_transform(camera_T)


class BatchRendererCameraSensor(CameraSensor[BatchRendererCameraOptions, BatchRendererCameraSensorArray]):
    """
    Batch renderer camera sensor using Madrona GPU batch rendering.

    Note: All batch renderer cameras must have the same resolution.
    """
