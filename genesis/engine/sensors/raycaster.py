import math
from collections.abc import Iterator
from typing import ClassVar, NamedTuple

import numpy as np
import torch

import genesis as gs
from genesis.engine.render_context import Points, Shape
from genesis.engine.state_change import StateChange
from genesis.options.sensors import Raycaster as RaycasterOptions
from genesis.typing import IndexType
from genesis.utils.data import ConfigItem, DataItem, iter_data
from genesis.utils.geom import normalize, transform_by_quat, transform_by_trans_quat
from genesis.utils.misc import qd_to_torch, tensor_to_array
from genesis.utils.raycast_qd import (
    RaycasterInfo,
    RaycasterScratch,
    RaycastTarget,
    RaycastWorldTarget,
    get_raycast_targets,
    kernel_cast_rays,
)

from .base_sensor import (
    KinematicSensorArrayMixin,
    LinkPoseSensorMixin,
    OptionsT,
    Sensor,
    SharedSensorContext,
    SimpleSensor,
    SimpleSensorArray,
)


class RaycastContext(SharedSensorContext):
    """
    Per-simulator raycast targets, shared across sensor types that cast rays.

    Holds the targets of the collision geoms of the rigid solver, and of the visual geoms opted into
    ``use_visual_raycasting`` of their entity spec (see get_raycast_targets).
    """

    def __init__(self, sim):
        super().__init__(sim)
        self._targets: list[RaycastTarget | RaycastWorldTarget] = []

    @property
    def targets(self) -> list[RaycastTarget | RaycastWorldTarget]:
        """The targets of the scene.

        Raises if inactive: only a consumer that activated it may read them.
        """
        if not self._active:
            raise gs.GenesisException("RaycastContext queried before activation: no sensor declared a raycast need.")
        return self._targets

    @property
    def collision_target(self) -> RaycastTarget | None:
        """The target of the collision geoms of the rigid solver, None without collision face."""
        return next(iter([target for target in self.targets if not target.is_visual]), None)

    def activate(self) -> None:
        """Build the targets of the scene at the first activation, and nothing at the next ones."""
        if self._active:
            return
        self._active = True
        rigid_solver = self._sim.rigid_solver
        # The collision geometry is the rigid solver's alone, while visual meshes exist on both solvers
        visual_contexts = (rigid_solver.render_context, self._sim.kinematic_solver.render_context)
        self._targets.extend(get_raycast_targets((rigid_solver.render_context,), is_visual=False))
        self._targets.extend(get_raycast_targets(visual_contexts, is_visual=True))
        self.update()

    def update(self) -> None:
        """Fit the top-level tree of every target to the current poses of its geoms."""
        if not self._active:
            return
        for target in self._targets:
            target.update()

    def reset(self, envs_idx: IndexType | None) -> None:
        self.update()

    def destroy(self) -> None:
        self._targets.clear()


class RaycasterReturnType(NamedTuple):
    points: torch.Tensor | None
    distances: torch.Tensor


class RaycasterSensorArray(KinematicSensorArrayMixin, SimpleSensorArray[OptionsT, RaycasterReturnType]):
    """Array of all raycaster sensors of one type."""

    _is_qd_raw_data: ClassVar[bool] = True

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        # A raycaster always casts, so fetch and activate the shared RaycastContext now: the first consumer builds the
        # targets, and every raycaster validates there is geometry to cast against.
        self._raycast_context: RaycastContext = self._manager.get_context(RaycastContext)
        self._raycast_context.activate()
        if not self._raycast_context.targets:
            gs.raise_exception(
                "Raycaster sensor has no geometry to raycast against: rigid_solver is inactive and no entity "
                "sets use_visual_raycasting=True on its spec."
            )

        ray_starts_list: list[torch.Tensor] = []
        ray_dirs_list: list[torch.Tensor] = []
        points_to_sensor_idx: list[int] = []
        sensor_point_offsets: list[int] = []
        sensor_point_counts: list[int] = []
        total_n_rays = 0
        for i_s, sensor in enumerate(self._sensors):
            options = sensor.options
            offset_pos = self.offsets_pos[0, i_s]
            offset_quat = self.offsets_quat[0, i_s]
            starts = transform_by_trans_quat(options.pattern.ray_starts.reshape(-1, 3), offset_pos, offset_quat)
            dirs = transform_by_quat(options.pattern.ray_dirs.reshape(-1, 3), offset_quat)
            ray_starts_list.append(starts)
            ray_dirs_list.append(dirs)

            num_rays = math.prod(options.pattern.return_shape)
            sensor_point_offsets.append(total_n_rays)
            sensor_point_counts.append(num_rays)
            points_to_sensor_idx.extend([i_s] * num_rays)
            total_n_rays += num_rays

        self._sensors_rays_slices = [
            slice(start, start + count) for start, count in zip(sensor_point_offsets, sensor_point_counts)
        ]
        self.raycaster_info = RaycasterInfo(sizes={"raycaster_rays": total_n_rays, "raycaster_sensors": self.n_sensors})
        self.raycaster_info.rays_sensor_idx.from_numpy(np.array(points_to_sensor_idx, dtype=gs.np_int))
        self.raycaster_info.ray_starts.from_numpy(tensor_to_array(torch.cat(ray_starts_list, dim=0), dtype=gs.np_float))
        self.raycaster_info.ray_dirs.from_numpy(tensor_to_array(torch.cat(ray_dirs_list, dim=0), dtype=gs.np_float))
        self.raycaster_info.max_ranges.from_numpy(
            np.array([sensor.options.max_range for sensor in self._sensors], dtype=gs.np_float)
        )
        self.raycaster_info.no_hit_values.from_numpy(
            np.array([sensor.options.no_hit_value for sensor in self._sensors], dtype=gs.np_float)
        )
        self.raycaster_info.return_world_frame.from_numpy(
            np.array([sensor.options.return_world_frame for sensor in self._sensors], dtype=gs.np_bool)
        )
        self.raycaster_info.sensor_cache_offsets.from_numpy(np.array(self._sensors_cache_offset, dtype=gs.np_int))
        self.raycaster_info.sensor_point_offsets.from_numpy(np.array(sensor_point_offsets, dtype=gs.np_int))
        self.raycaster_info.sensor_point_counts.from_numpy(np.array(sensor_point_counts, dtype=gs.np_int))
        self.raycaster_info.sensor_return_points.from_numpy(
            np.array([sensor.options.return_points for sensor in self._sensors], dtype=gs.np_bool)
        )
        self.ray_starts = qd_to_torch(self.raycaster_info.ray_starts, copy=False)
        self.ray_dirs = qd_to_torch(self.raycaster_info.ray_dirs, copy=False)

        # Link-pose scratch buffers filled per step from solver_groups. Identity quat is baked in so static sensors
        # keep identity poses and the cast kernel applies their pos_offset / euler_offset in world frame.
        self.raycaster_scratch = RaycasterScratch(
            sizes={"raycaster_sensors": self.n_sensors, "envs": self.n_envs_},
        )
        self.links_pos = qd_to_torch(self.raycaster_scratch.links_pos, transpose=True, copy=False)
        self.links_quat = qd_to_torch(self.raycaster_scratch.links_quat, transpose=True, copy=False)
        self.links_quat[:, :, 0] = 1.0
        if gs.backend == gs.metal:
            torch.mps.synchronize()

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "raycaster_info")
        yield from iter_data(self, "raycaster_scratch")

    def _get_return_format(self, sensor: Sensor) -> tuple[tuple[int, ...], ...]:
        shape = sensor.options.pattern.return_shape
        # Distances-only: drop the (*shape, 3) points field so the cache holds just the distances.
        if not sensor.options.return_points:
            return (shape,)
        return ((*shape, 3), shape)

    def _get_cache_dtype(self) -> torch.dtype:
        return gs.tc_float

    def _get_formatted_data(
        self, i_s: int, tensor: torch.Tensor, envs_idx: IndexType | None = None, *, is_fresh: bool = False
    ) -> RaycasterReturnType:
        # With points disabled the base class returns a bare distances tensor; re-wrap it as RaycasterReturnType so
        # the (points, distances) NamedTuple contract holds, with points=None.
        data = super()._get_formatted_data(i_s, tensor, envs_idx, is_fresh=is_fresh)
        if self._sensors[i_s].options.return_points:
            return data
        return RaycasterReturnType(points=None, distances=data)

    def _sensor_rays_slice(self, i_s: int) -> slice:
        return self._sensors_rays_slices[i_s]

    def _update_raw_data(self) -> None:
        # The targets were already refreshed once this step by SensorManager (see RaycastContext.update)
        targets = self._raycast_context.targets

        # Gather link poses per sensor, one bulk read per solver.
        links_pos = self.links_pos
        links_quat = self.links_quat
        for group in self.solver_groups:
            pos = group.solver.get_links_pos(links_idx=group.links_idx)
            quat = group.solver.get_links_quat(links_idx=group.links_idx)
            if group.solver.n_envs == 0:
                pos = pos[None]
                quat = quat[None]
            links_pos[:, group.sensor_cols, :] = pos
            links_quat[:, group.sensor_cols, :] = quat
        # On Metal, the pose writes stay on the torch stream until synced before the cast kernels read them
        if gs.backend == gs.metal:
            torch.mps.synchronize()

        # The targets cast in one launch each, chained into one output buffer (see kernel_cast_rays)
        for i_target, target in enumerate(targets):
            kernel_cast_rays(
                self.sensors_state.ground_truth_cache,
                self.raycaster_scratch,
                self.raycaster_info,
                target,
                eps=gs.EPS,
                is_merge=i_target > 0,
                is_last=i_target == len(targets) - 1,
            )

    def _update_markers(
        self, i_s: int, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None
    ) -> tuple[Points, Points]:
        sensor = self._sensors[i_s]
        options = sensor.options
        ray_slice = self._sensor_rays_slice(i_s)
        ray_starts = self.ray_starts[ray_slice]
        ray_dirs = self.ray_dirs[ray_slice]
        link = sensor.link
        if not markers:
            # The spheres at the start and at the hit point of every ray
            pos = torch.zeros((self.n_envs_, len(ray_starts), 3), dtype=gs.tc_float, device=gs.device)
            radius = options.debug_sphere_radius
            # The hit points follow the configurations of the solvers of the targets and of the link of the sensor, the
            # starts of the rays being drawn where the link stands.
            target_solvers = tuple(target.scoped_context.owner for target in self._raycast_context.targets)
            link_solvers = () if link is None else (link.entity.solver,)
            invalidated_by = {
                **dict.fromkeys((*target_solvers, *link_solvers), (StateChange.GEOMETRY,)),
                sensor: (StateChange.MODEL,),
            }
            starts_invalidated_by = {
                **dict.fromkeys(link_solvers, (StateChange.GEOMETRY,)),
                sensor: (StateChange.MODEL,),
            }
            markers = (
                Points(
                    pos,
                    radius,
                    options.debug_ray_start_color,
                    is_active=torch.ones(pos.shape[:-1], dtype=gs.tc_bool, device=gs.device),
                    invalidated_by=starts_invalidated_by,
                ),
                Points(
                    torch.zeros_like(pos),
                    radius,
                    options.debug_ray_hit_color,
                    is_active=torch.ones(pos.shape[:-1], dtype=gs.tc_bool, device=gs.device),
                    invalidated_by=invalidated_by,
                ),
            )
        data = sensor.read(envs_idx)
        if link is None:
            envs_shape = (len(envs_idx),) if envs_idx is not None else ((self.n_envs,) if self.n_envs > 0 else ())
            link_pos = torch.zeros((*envs_shape, 1, 3), dtype=gs.tc_float, device=gs.device)
            link_quat = torch.zeros((*envs_shape, 1, 4), dtype=gs.tc_float, device=gs.device)
            link_quat[..., 0] = 1.0
        else:
            link_pos = link.get_pos(envs_idx, relative=False)[..., None, :]
            link_quat = link.get_quat(envs_idx, relative=False)[..., None, :]
        if options.return_points:
            points = data.points.reshape((*link_pos.shape[:-2], -1, 3))
            hit_points = (
                points
                if options.return_world_frame
                else transform_by_trans_quat(pos=points + ray_starts, trans=link_pos, quat=link_quat)
            )
        else:
            # Reconstruct the local-frame hit points as distance * unit ray_dir. Missed rays carry exactly
            # no_hit_value as distance (which may lie below max_range, so an ordering test cannot discriminate) and
            # collapse onto the ray start, matching the (0, 0, 0) stored for them when points are enabled.
            distances = data.distances.reshape((*link_pos.shape[:-2], -1, 1))
            hit_points_local = torch.where(distances != options.no_hit_value, distances * normalize(ray_dirs), 0.0)
            hit_points = transform_by_trans_quat(pos=hit_points_local + ray_starts, trans=link_pos, quat=link_quat)
        starts_pos, hits_pos = markers[0].pos, markers[1].pos
        starts_pos[envs_idx] = transform_by_trans_quat(ray_starts, link_pos, link_quat)
        hits_pos[envs_idx] = hit_points
        return markers


class RaycasterSensor(LinkPoseSensorMixin, SimpleSensor[RaycasterOptions, RaycasterSensorArray]):
    """Handle of a raycaster sensor."""

    @gs.assert_built
    @property
    def ray_starts(self) -> torch.Tensor:
        return self._array.ray_starts[self._array._sensor_rays_slice(self._idx)]

    @gs.assert_built
    @property
    def ray_dirs(self) -> torch.Tensor:
        return self._array.ray_dirs[self._array._sensor_rays_slice(self._idx)]
