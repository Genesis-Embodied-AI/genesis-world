from collections.abc import Iterator
from typing import NamedTuple

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.entities.rigid_entity import RigidEntity
from genesis.engine.render_context import Points, Shape
from genesis.engine.solvers.rigid.data import DynState
from genesis.engine.state_change import StateChange
from genesis.options.sensors import Raycaster as RaycasterOptions
from genesis.typing import IndexType
from genesis.utils.data import ConfigItem, DataItem, eoa, iter_data
from genesis.utils.geom import normalize, transform_by_trans_quat, transform_quat_by_quat
from genesis.utils.misc import qd_from_torch, qd_to_torch
from genesis.utils.raycast_qd import (
    CandidateGeoms,
    RaycasterInfo,
    RaycasterScratch,
    RaycasterState,
    RayQuery,
    RaycastTarget,
    RaycastWorldTarget,
    func_cast_rays,
    get_raycast_targets,
    kernel_cast_rays,
)

from .base_sensor import (
    FieldSpec,
    KinematicSensorArrayMixin,
    LinkPoseSensorMixin,
    OptionsT,
    ScalarFieldPipelineState,
    ScalarImperfectionData,
    Sensor,
    SensorAttachmentInfo,
    SensorDelayInfo,
    SensorStepCounters,
    SharedSensorContext,
    SimpleSensor,
    SimpleSensorArray,
    _resolve_link_selectors,
    _uniform_or_tensor,
    func_advance_step_counters,
    func_finalize_float_field,
    func_sensor_link_pose,
)


@qd.func
def _func_update_raycaster_rigid_poses(
    raycaster_scratch: RaycasterScratch,
    dyn_state: DynState,
    attachment_info: SensorAttachmentInfo,
    raycaster_info: RaycasterInfo,
):
    """Compose rigid link poses, ray alignments and sensor offsets directly into raycaster_scratch."""
    for i_s, i_b in qd.ndrange(
        attachment_info.links_idx.shape[0],
        raycaster_scratch.sensors_pos.shape[1],
        axes=qd.static(eoa(raycaster_scratch.sensors_pos)),
    ):
        i_l = attachment_info.links_idx[i_s]
        link_pos, link_quat = func_sensor_link_pose(i_l, i_b, dyn_state.links)
        raycaster_scratch.sensors_pos[i_s, i_b] = gu.qd_transform_by_trans_quat(
            attachment_info.offsets_pos[i_s, i_b], link_pos, link_quat
        )
        # The mounting point follows the full pose of the link, while an aligned sensor replaces the orientation of the
        # link by its heading (roll-pitch-yaw yaw angle) for 'yaw', or by the identity for 'world'
        rays_quat = link_quat
        if raycaster_info.sensors_is_ray_aligned[i_s]:
            yaw = gs.qd_float(0.0)
            if raycaster_info.sensors_is_yaw_aligned[i_s]:
                q_w, q_x, q_y, q_z = link_quat
                yaw = qd.atan2(2.0 * (q_w * q_z + q_x * q_y), 1.0 - 2.0 * (q_y * q_y + q_z * q_z))
            rays_quat = qd.Vector([qd.cos(0.5 * yaw), 0.0, 0.0, qd.sin(0.5 * yaw)], dt=gs.qd_float)
        raycaster_scratch.sensors_quat[i_s, i_b] = gu.qd_transform_quat_by_quat(
            attachment_info.offsets_quat[i_s, i_b], rays_quat
        )


@qd.kernel(graph=True)
def _kernel_raycaster_step_graph(
    rng_seed: int,
    tl_depth: int,
    ret_depth: int,
    raycaster_state: RaycasterState,
    raycaster_scratch: RaycasterScratch,
    points_pipe: qd.RuntimeTyped,
    points_imp: qd.RuntimeTyped,
    dist_pipe: ScalarFieldPipelineState,
    dist_imp: ScalarImperfectionData,
    counters: SensorStepCounters,
    dyn_state: qd.RuntimeTyped,
    attachment_info: SensorAttachmentInfo,
    raycaster_info: RaycasterInfo,
    delay_info: SensorDelayInfo,
    rays: qd.template(),
    eps: float,
    update_rigid_poses: qd.template(),
    has_any_points: qd.template(),
    is_merge: qd.template(),
    has_rw: qd.template(),
    has_noise: qd.template(),
    has_bias: qd.template(),
    has_res: qd.template(),
    has_ret_ring: qd.template(),
    is_uniform_points: qd.template(),
    is_uniform_dist: qd.template(),
    has_delay: qd.template(),
    has_jitter: qd.template(),
):
    """Run raycaster pose composition, final ray query, imperfections, rings, and delay as one compute graph."""
    func_advance_step_counters(counters, tl_depth, ret_depth, has_ret_ring=has_ret_ring)
    if qd.static(update_rigid_poses):
        _func_update_raycaster_rigid_poses(raycaster_scratch, dyn_state, attachment_info, raycaster_info)
    func_cast_rays(
        raycaster_state,
        raycaster_scratch,
        raycaster_info,
        rays,
        eps=eps,
        has_any_points=has_any_points,
        is_merge=is_merge,
        is_last=True,
    )
    if qd.static(has_any_points):
        func_finalize_float_field(
            0,
            rng_seed,
            raycaster_state.points,
            points_pipe.gt_tl,
            points_pipe.m_tl,
            points_pipe,
            points_imp,
            counters,
            delay_info,
            eps=eps,
            copy_from_gt=True,
            has_rw=has_rw,
            has_noise=has_noise,
            has_bias=has_bias,
            has_res=has_res,
            has_ret_ring=has_ret_ring,
            is_uniform=is_uniform_points,
            has_delay=has_delay,
            has_jitter=has_jitter,
        )
    func_finalize_float_field(
        1,
        rng_seed,
        raycaster_state.distances,
        dist_pipe.gt_tl,
        dist_pipe.m_tl,
        dist_pipe,
        dist_imp,
        counters,
        delay_info,
        eps=eps,
        copy_from_gt=True,
        has_rw=has_rw,
        has_noise=has_noise,
        has_bias=has_bias,
        has_res=has_res,
        has_ret_ring=has_ret_ring,
        is_uniform=is_uniform_dist,
        has_delay=has_delay,
        has_jitter=has_jitter,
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

    is_checkpointable: bool = True

    def _build_field_storage(self):
        points_layout, dist_layout = self._intermediate_layouts
        self._has_any_points: bool = points_layout.total_count > 0
        self.raycaster_state = RaycasterState(
            sizes={
                "point_rays": points_layout.total_count,
                "rays": dist_layout.total_count,
                "envs": self.n_envs_,
            },
            unused={RaycasterState.points: not self._has_any_points},
        )
        gt_points = self.raycaster_state.points if self._has_any_points else None
        return (gt_points, self.raycaster_state.distances), (None, None), (None, None)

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
        points_layout, dist_layout = self._return_layouts
        self._sensors_rays_slices = dist_layout.sensor_slices
        self.raycaster_info = RaycasterInfo(sizes={"rays": dist_layout.total_count, "raycast_sensors": self.n_sensors})
        rays_sensor_idx = dist_layout.elem_sensor_idx.to(dtype=gs.tc_int)
        rays_start = torch.cat([s.options.pattern.ray_starts.reshape(-1, 3) for s in self._sensors], dim=0)
        rays_dir = torch.cat([s.options.pattern.ray_dirs.reshape(-1, 3) for s in self._sensors], dim=0)
        ray_starts = np.array([sl.start for sl in dist_layout.sensor_slices], dtype=gs.np_int)
        point_starts = np.array([-1 if sl is None else sl.start for sl in points_layout.sensor_slices], dtype=gs.np_int)
        max_ranges = np.array([sensor.options.max_range for sensor in self._sensors], dtype=gs.np_float)
        no_hit_values = np.array([sensor.options.no_hit_value for sensor in self._sensors], dtype=gs.np_float)
        return_world = np.array([sensor.options.return_world_frame for sensor in self._sensors], dtype=gs.np_bool)
        alignments = [sensor.options.ray_alignment for sensor in self._sensors]
        is_ray_aligned = np.array([a != gs.ray_alignment.base for a in alignments], dtype=gs.np_bool)
        is_yaw_aligned = np.array([a == gs.ray_alignment.yaw for a in alignments], dtype=gs.np_bool)
        qd_from_torch(self.raycaster_info.rays_sensor_idx, rays_sensor_idx)
        qd_from_torch(self.raycaster_info.rays_start, rays_start)
        qd_from_torch(self.raycaster_info.rays_dir, rays_dir)
        self.raycaster_info.sensors_ray_start.from_numpy(ray_starts)
        self.raycaster_info.sensors_point_start.from_numpy(point_starts)
        self.raycaster_info.sensors_max_range.from_numpy(max_ranges)
        self.raycaster_info.sensors_no_hit_value.from_numpy(no_hit_values)
        self.raycaster_info.sensors_return_world_frame.from_numpy(return_world)
        self.raycaster_info.sensors_is_ray_aligned.from_numpy(is_ray_aligned)
        self.raycaster_info.sensors_is_yaw_aligned.from_numpy(is_yaw_aligned)
        self.ray_starts = qd_to_torch(self.raycaster_info.rays_start, copy=None)
        self.ray_dirs = qd_to_torch(self.raycaster_info.rays_dir, copy=None)

        # Sensor world-pose scratch buffers filled per step from solver_groups and pose offsets
        self.raycaster_scratch = RaycasterScratch(sizes={"raycast_sensors": self.n_sensors, "envs": self.n_envs_})
        self._sensors_pos_buf: torch.Tensor | None = (
            None
            if gs.use_zerocopy
            else torch.empty((self.n_envs_, self.n_sensors, 3), dtype=gs.tc_float, device=gs.device)
        )
        self._sensors_quat_buf: torch.Tensor | None = (
            None
            if gs.use_zerocopy
            else torch.empty((self.n_envs_, self.n_sensors, 4), dtype=gs.tc_float, device=gs.device)
        )
        # The torch path of the pose composition selects with torch.bool masks (see _update_sensor_poses_torch)
        self._has_any_ray_alignment = bool(is_ray_aligned.any())
        self._sensors_is_ray_aligned = torch.as_tensor(is_ray_aligned, dtype=torch.bool, device=gs.device)
        self._sensors_is_yaw_aligned = torch.as_tensor(is_yaw_aligned, dtype=torch.bool, device=gs.device)

        # The ray casts against each target, among the meshes of the links each sensor does not exclude. Only the meshes
        # of the rigid solver belong to the links that exclude_link_idx selects.
        rigid_solver = self._sim.rigid_solver
        sensors_excluded_links_idx = [
            _resolve_link_selectors(
                rigid_solver,
                sensor.entity if isinstance(sensor.entity, RigidEntity) else None,
                sensor.options.exclude_link_idx,
            )
            for sensor in self._sensors
        ]
        self.ray_queries: list[RayQuery] = []
        for target in self._raycast_context.targets:
            rays = target.rays
            if any(sensors_excluded_links_idx) and target.scoped_context.owner is rigid_solver:
                meshes_link_idx = [-1 if keys is None else keys.link.link for keys in target.meshes_seg_keys]
                is_candidate = np.stack(
                    [~np.isin(meshes_link_idx, links_idx) for links_idx in sensors_excluded_links_idx]
                )
                candidate_geoms = CandidateGeoms(
                    sizes=dict(candidate_sensors=self.n_sensors, candidate_geoms=len(meshes_link_idx), envs=1)
                )
                candidate_geoms.is_candidate.from_numpy(is_candidate[..., None])
                rays = target.build_ray_query(candidate_geoms)
            self.ray_queries.append(rays)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "raycaster_info")
        yield from iter_data(self, "raycaster_scratch")

    def _get_field_specs(self, sensor: Sensor) -> RaycasterReturnType:
        shape = sensor.options.pattern.return_shape
        return RaycasterReturnType(
            points=FieldSpec((*shape, 3), elem_ndim=1) if sensor.options.return_points else None,
            distances=FieldSpec(shape, elem_ndim=0),
        )

    def _update_sensor_poses_torch(self) -> None:
        offsets_pos = qd_to_torch(self.attachment_info.offsets_pos, transpose=True)
        offsets_quat = qd_to_torch(self.attachment_info.offsets_quat, transpose=True)
        if gs.use_zerocopy:
            sensors_pos = qd_to_torch(self.raycaster_scratch.sensors_pos, transpose=True, copy=False)
            sensors_quat = qd_to_torch(self.raycaster_scratch.sensors_quat, transpose=True, copy=False)
        else:
            sensors_pos = self._sensors_pos_buf
            sensors_quat = self._sensors_quat_buf
        sensors_pos.copy_(offsets_pos)
        sensors_quat.copy_(offsets_quat)
        for group in self.solver_groups:
            pos = group.solver.get_links_pos(links_idx=group.links_idx, copy=None)
            quat = group.solver.get_links_quat(links_idx=group.links_idx, copy=None)
            if group.solver.n_envs == 0:
                pos = pos[None]
                quat = quat[None]
            cols = group.sensor_cols
            sensors_pos[:, cols, :] = transform_by_trans_quat(offsets_pos[:, cols, :], pos, quat)
            # The ray alignment follows the same formula as _func_update_raycaster_rigid_poses
            if self._has_any_ray_alignment:
                q_w, q_x, q_y, q_z = quat.unbind(-1)
                yaw = torch.atan2(2.0 * (q_w * q_z + q_x * q_y), 1.0 - 2.0 * (q_y * q_y + q_z * q_z))
                yaw = torch.where(self._sensors_is_yaw_aligned[cols], yaw, 0.0)
                zeros = torch.zeros_like(yaw)
                yaw_quat = torch.stack((torch.cos(0.5 * yaw), zeros, zeros, torch.sin(0.5 * yaw)), dim=-1)
                quat = torch.where(self._sensors_is_ray_aligned[cols, None], yaw_quat, quat)
            sensors_quat[:, cols, :] = transform_quat_by_quat(offsets_quat[:, cols, :], quat)
        if gs.use_zerocopy:
            if gs.backend == gs.metal:
                torch.mps.synchronize()
        else:
            qd_from_torch(self.raycaster_scratch.sensors_pos, sensors_pos.transpose(0, 1).contiguous())
            qd_from_torch(self.raycaster_scratch.sensors_quat, sensors_quat.transpose(0, 1).contiguous())

    def step(self) -> None:
        ray_queries = self.ray_queries
        if type(self) is RaycasterSensorArray and self._can_use_qd_graph and ray_queries:
            rigid_solver = self._sim.rigid_solver
            is_rigid_only = len(self.solver_groups) == 0 or (
                len(self.solver_groups) == 1 and self.solver_groups[0].solver is rigid_solver
            )
            update_poses_in_graph = is_rigid_only and len(ray_queries) == 1
            if not update_poses_in_graph:
                self._update_sensor_poses_torch()
                for i_target in range(len(ray_queries) - 1):
                    kernel_cast_rays(
                        self.raycaster_state,
                        self.raycaster_scratch,
                        self.raycaster_info,
                        ray_queries[i_target],
                        eps=gs.EPS,
                        has_any_points=self._has_any_points,
                        is_merge=i_target > 0,
                        is_last=False,
                    )
            _kernel_raycaster_step_graph(
                self._rng_seed,
                self._tl_depth,
                self._ret_depth,
                self.raycaster_state,
                self.raycaster_scratch,
                self._pipe_states[0],
                self._imp_data[0],
                self._pipe_states[1],
                self._imp_data[1],
                self._step_counters,
                rigid_solver.dyn_state if update_poses_in_graph else None,
                self.attachment_info,
                self.raycaster_info,
                self._delay_info,
                ray_queries[-1],
                eps=gs.EPS,
                update_rigid_poses=update_poses_in_graph,
                has_any_points=self._has_any_points,
                is_merge=len(ray_queries) > 1,
                has_rw=self.has_any_random_walk,
                has_noise=self.has_any_noise,
                has_bias=self.has_any_bias,
                has_res=self.has_any_resolution,
                has_ret_ring=self._m_ret_rings is not None,
                is_uniform_points=self._intermediate_layouts[0].is_uniform,
                is_uniform_dist=self._intermediate_layouts[1].is_uniform,
                has_delay=self.has_any_delay,
                has_jitter=self.has_any_jitter,
            )
            self._finish_graph_step()
            return
        super().step()

    def _update_raw_data(self, raw_data: RaycasterReturnType) -> None:
        # The targets were already refreshed once this step by SensorManager (see RaycastContext.update)
        self._update_sensor_poses_torch()
        for i_target, rays in enumerate(self.ray_queries):
            kernel_cast_rays(
                self.raycaster_state,
                self.raycaster_scratch,
                self.raycaster_info,
                rays,
                eps=gs.EPS,
                has_any_points=self._has_any_points,
                is_merge=i_target > 0,
                is_last=i_target == len(self.ray_queries) - 1,
            )
        if not gs.use_zerocopy:
            for raw, leaf in zip(self._gt_raws, raw_data):
                if raw is not None and leaf is not None:
                    leaf.copy_(qd_to_torch(raw, transpose=True))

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
        # The poses of the last cast, aligned as its rays were
        sensors_pos = qd_to_torch(self.raycaster_scratch.sensors_pos, transpose=True)
        sensors_quat = qd_to_torch(self.raycaster_scratch.sensors_quat, transpose=True)
        for i_g, group_entries in enumerate(self._debug_ray_groups):
            starts_pos, hits_pos = markers[2 * i_g].pos, markers[2 * i_g + 1].pos
            for i_s, local_slice in group_entries:
                sensor = self._sensors[i_s]
                options = sensor.options
                ray_slice = self._sensors_rays_slices[i_s]
                ray_starts = self.ray_starts[ray_slice]
                ray_dirs = self.ray_dirs[ray_slice]
                sensor_pos = sensors_pos[env_sel, i_s : i_s + 1]
                sensor_quat = sensors_quat[env_sel, i_s : i_s + 1]
                if self.n_envs == 0:
                    sensor_pos = sensor_pos[0]
                    sensor_quat = sensor_quat[0]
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
