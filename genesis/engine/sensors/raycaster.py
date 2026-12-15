from typing import NamedTuple

import torch

import genesis as gs
from genesis.engine.render_context import Points, Shape
from genesis.engine.state_change import StateChange
from genesis.options.sensors import Raycaster as RaycasterOptions
from genesis.typing import IndexType
from genesis.utils.geom import normalize, transform_by_trans_quat, transform_quat_by_quat
from genesis.utils.raycast_qd import RaycastTarget, RaycastWorldTarget, get_raycast_targets, kernel_cast_rays

from .base_sensor import (
    FieldSpec,
    KinematicSensorArrayMixin,
    LinkPoseSensorMixin,
    OptionsT,
    Sensor,
    SharedSensorContext,
    SimpleSensor,
    SimpleSensorArray,
    _uniform_or_tensor,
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

        # Keep rays in the sensor's own pattern frame so runtime set_pos_offset / set_quat_offset take effect
        # per environment without rebuilding the ray buffers.
        self.ray_starts = torch.cat([s.options.pattern.ray_starts.reshape(-1, 3) for s in self._sensors], dim=0)
        self.ray_dirs = torch.cat([s.options.pattern.ray_dirs.reshape(-1, 3) for s in self._sensors], dim=0)

        points_layout, dist_layout = self._return_layouts
        self._sensors_rays_slices = dist_layout.sensor_slices
        self.points_to_sensor_idx = dist_layout.elem_sensor_idx.to(dtype=gs.tc_int)
        self.sensor_ray_starts = torch.tensor(
            [sl.start for sl in dist_layout.sensor_slices], dtype=gs.tc_int, device=gs.device
        )
        self.sensor_point_starts = torch.tensor(
            [-1 if sl is None else sl.start for sl in points_layout.sensor_slices], dtype=gs.tc_int, device=gs.device
        )
        self._has_any_points: bool = points_layout.total_count > 0
        # The kernel takes a points buffer even when no sensor returns points
        self._dummy_points = (
            None if self._has_any_points else torch.empty((1, 1, 3), dtype=gs.tc_float, device=gs.device)
        )
        self.return_world_frame = torch.tensor(
            [sensor.options.return_world_frame for sensor in self._sensors], dtype=gs.tc_bool, device=gs.device
        )
        self.max_ranges = torch.tensor(
            [sensor.options.max_range for sensor in self._sensors], dtype=gs.tc_float, device=gs.device
        )
        self.no_hit_values = torch.tensor(
            [sensor.options.no_hit_value for sensor in self._sensors], dtype=gs.tc_float, device=gs.device
        )

        # Link-pose scratch buffers filled per step from solver_groups. Identity quat is baked in so static sensors
        # keep identity poses and the cast kernel applies their pos_offset / euler_offset in world frame.
        self.links_pos = torch.zeros((self.n_envs_, self.n_sensors, 3), dtype=gs.tc_float, device=gs.device)
        self.links_quat = torch.zeros((self.n_envs_, self.n_sensors, 4), dtype=gs.tc_float, device=gs.device)
        self.links_quat[:, :, 0] = 1.0

    def _get_field_specs(self, sensor: Sensor) -> RaycasterReturnType:
        shape = sensor.options.pattern.return_shape
        return RaycasterReturnType(
            points=FieldSpec((*shape, 3), elem_ndim=1) if sensor.options.return_points else None,
            distances=FieldSpec(shape, elem_ndim=0),
        )

    def _update_raw_data(self, raw_data: RaycasterReturnType) -> None:
        # The targets were already refreshed once this step by SensorManager (see RaycastContext.update)
        targets = self._raycast_context.targets

        # Gather link poses per sensor, one bulk read per solver.
        links_pos = self.links_pos
        links_quat = self.links_quat
        for group in self.solver_groups:
            pos = group.solver.get_links_pos(links_idx=group.links_idx, copy=None)
            quat = group.solver.get_links_quat(links_idx=group.links_idx, copy=None)
            if group.solver.n_envs == 0:
                pos = pos[None]
                quat = quat[None]
            links_pos[:, group.sensor_cols, :] = pos
            links_quat[:, group.sensor_cols, :] = quat

        # Compose link poses with per-environment sensor offsets so static and attached raycasters follow runtime
        # offset updates.
        sensors_pos = transform_by_trans_quat(self.offsets_pos, links_pos, links_quat)
        sensors_quat = transform_quat_by_quat(self.offsets_quat, links_quat)

        output_points = self._dummy_points if raw_data.points is None else raw_data.points.transpose(0, 1)
        output_distances = raw_data.distances.transpose(0, 1)

        # The targets cast in one launch each, chained into the typed output buffers (see kernel_cast_rays)
        for i_target, target in enumerate(targets):
            kernel_cast_rays(
                self.points_to_sensor_idx,
                sensors_pos,
                sensors_quat,
                self.ray_starts,
                self.ray_dirs,
                self.max_ranges,
                self.no_hit_values,
                self.return_world_frame,
                self.sensor_ray_starts,
                self.sensor_point_starts,
                output_points,
                output_distances,
                target,
                eps=gs.EPS,
                has_any_points=self._has_any_points,
                is_merge=i_target > 0,
                is_last=i_target == len(targets) - 1,
            )

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Points, ...]:
        debug_idx = self._debug_sensors_idx
        if not markers:
            # Group debug raycasters by sphere radius so each radius emits one (starts, hits) Points pair.
            groups_by_radius: dict[float, list[int]] = {}
            link_solvers: list = []
            for i_s in debug_idx:
                sensor = self._sensors[i_s]
                groups_by_radius.setdefault(sensor.options.debug_sphere_radius, []).append(i_s)
                if sensor.link is not None and sensor.link.entity.solver not in link_solvers:
                    link_solvers.append(sensor.link.entity.solver)
            # The hit points follow the configurations of the solvers of the targets and of the links of the sensors,
            # the starts of the rays being drawn where the links stand.
            target_solvers = tuple(target.scoped_context.owner for target in self._raycast_context.targets)
            invalidated_by = {
                **dict.fromkeys((*target_solvers, *link_solvers), (StateChange.GEOMETRY,)),
                self: (StateChange.MODEL,),
            }
            starts_invalidated_by = {
                **dict.fromkeys(link_solvers, (StateChange.GEOMETRY,)),
                self: (StateChange.MODEL,),
            }
            self._debug_ray_groups: list[list[tuple[int, slice]]] = []
            built: list[Points] = []
            for radius, group_sensors in groups_by_radius.items():
                start_colors: list[tuple[float, float, float, float]] = []
                hit_colors: list[tuple[float, float, float, float]] = []
                group_entries: list[tuple[int, slice]] = []
                offset = 0
                for i_s in group_sensors:
                    ray_slice = self._sensors_rays_slices[i_s]
                    n_rays = ray_slice.stop - ray_slice.start
                    opts = self._sensors[i_s].options
                    start_colors.extend([opts.debug_ray_start_color] * n_rays)
                    hit_colors.extend([opts.debug_ray_hit_color] * n_rays)
                    group_entries.append((i_s, slice(offset, offset + n_rays)))
                    offset += n_rays
                self._debug_ray_groups.append(group_entries)
                start_color = _uniform_or_tensor(start_colors)
                hit_color = _uniform_or_tensor(hit_colors)
                pos = torch.zeros((self.n_envs_, offset, 3), dtype=gs.tc_float, device=gs.device)
                is_active = torch.ones(pos.shape[:-1], dtype=gs.tc_bool, device=gs.device)
                built.append(
                    Points(pos, radius, start_color, is_active=is_active, invalidated_by=starts_invalidated_by)
                )
                built.append(
                    Points(
                        torch.zeros_like(pos),
                        radius,
                        hit_color,
                        is_active=is_active.clone(),
                        invalidated_by=invalidated_by,
                    )
                )
            markers = tuple(built)

        data = self.read(debug_idx, envs_idx, copy=None)
        envs_shape = () if envs_idx is None else (len(envs_idx),)
        points_all = data.points
        distances_all = data.distances
        if distances_all.ndim > len(envs_shape) + 1:
            distances_all = distances_all[..., 0, :]
            if points_all is not None:
                points_all = points_all[..., 0, :, :]

        # Map each debug sensor to its slice within the batched `points_all` / `distances_all` tensors.
        pt_slices: dict[int, slice] = {}
        dist_slices: dict[int, slice] = {}
        pt_off = 0
        dist_off = 0
        for i_s in debug_idx:
            ray_slice = self._sensors_rays_slices[i_s]
            n_rays = ray_slice.stop - ray_slice.start
            dist_slices[i_s] = slice(dist_off, dist_off + n_rays)
            dist_off += n_rays
            if self._sensors[i_s].options.return_points:
                pt_slices[i_s] = slice(pt_off, pt_off + n_rays)
                pt_off += n_rays

        env_sel = slice(None) if envs_idx is None else envs_idx
        for i_g, group_entries in enumerate(self._debug_ray_groups):
            starts_pos, hits_pos = markers[2 * i_g].pos, markers[2 * i_g + 1].pos
            for i_s, local_slice in group_entries:
                sensor = self._sensors[i_s]
                options = sensor.options
                ray_slice = self._sensors_rays_slices[i_s]
                ray_starts = self.ray_starts[ray_slice]
                ray_dirs = self.ray_dirs[ray_slice]
                link = sensor.link
                offset_pos = self.offsets_pos[env_sel, i_s : i_s + 1]
                offset_quat = self.offsets_quat[env_sel, i_s : i_s + 1]
                if self.n_envs == 0:
                    offset_pos = offset_pos[0]
                    offset_quat = offset_quat[0]
                if link is None:
                    sensor_pos, sensor_quat = offset_pos, offset_quat
                else:
                    link_pos = link.get_pos(envs_idx, relative=False)[..., None, :]
                    link_quat = link.get_quat(envs_idx, relative=False)[..., None, :]
                    sensor_pos = transform_by_trans_quat(offset_pos, link_pos, link_quat)
                    sensor_quat = transform_quat_by_quat(offset_quat, link_quat)
                if options.return_points:
                    points = points_all[..., pt_slices[i_s], :]
                    hit_points = (
                        points
                        if options.return_world_frame
                        else transform_by_trans_quat(pos=points + ray_starts, trans=sensor_pos, quat=sensor_quat)
                    )
                else:
                    # Reconstruct the local-frame hit points as distance * unit ray_dir. Missed rays carry exactly
                    # no_hit_value as distance (which may lie below max_range, so an ordering test cannot discriminate)
                    # and collapse onto the ray start, matching the (0, 0, 0) stored for them when points are enabled.
                    distances = distances_all[..., dist_slices[i_s], None]
                    hit_points_local = torch.where(
                        distances != options.no_hit_value, distances * normalize(ray_dirs), 0.0
                    )
                    hit_points = transform_by_trans_quat(
                        pos=hit_points_local + ray_starts, trans=sensor_pos, quat=sensor_quat
                    )
                starts_pos[env_sel, local_slice] = transform_by_trans_quat(ray_starts, sensor_pos, sensor_quat)
                hits_pos[env_sel, local_slice] = hit_points
        return markers


class RaycasterSensor(LinkPoseSensorMixin, SimpleSensor[RaycasterOptions, RaycasterSensorArray]):
    """Handle of a raycaster sensor."""

    @gs.assert_built
    @property
    def ray_starts(self) -> torch.Tensor:
        return self._array.ray_starts[self._array._sensors_rays_slices[self._idx_local]].clone()

    @gs.assert_built
    @property
    def ray_dirs(self) -> torch.Tensor:
        return self._array.ray_dirs[self._array._sensors_rays_slices[self._idx_local]].clone()
