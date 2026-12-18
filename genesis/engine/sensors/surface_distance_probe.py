import dataclasses
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.bvh import func_bvh_traverse
from genesis.engine.render_context import Lines, Points, Shape
from genesis.engine.solvers.rigid.data import DynState
from genesis.engine.state_change import StateChange
from genesis.options.sensors import SurfaceDistanceProbe as SurfaceDistanceProbeOptions
from genesis.typing import IndexType
from genesis.utils.data import ENVS, ConfigItem, Data, DataItem, DataKind, Size, eoa, field, iter_data
from genesis.utils.misc import qd_to_torch
from genesis.utils.raycast_qd import closest_point_on_triangle, func_sphere_intersects_aabb

from .base_sensor import (
    TIMELINE_DEPTH,
    FieldSpec,
    RigidSensorArrayMixin,
    RigidSensorMixin,
    ScalarFieldPipelineState,
    ScalarImperfectionData,
    Sensor,
    SensorAttachmentInfo,
    SensorDelayInfo,
    SensorStepCounters,
    SimpleSensor,
    SimpleSensorArray,
    _resolve_link_selectors,
    _uniform_or_tensor,
    func_advance_step_counters,
    func_finalize_float_field,
    func_sensor_link_pose,
)
from .probe import PROBES, ProbeSensorArrayMixin, ProbeSensorMixin, ProbesInfo, func_noised_probe_radius
from .tactile_shared import BVHMetadata, SensorTrees, get_geoms_mesh

if TYPE_CHECKING:
    from genesis.engine.solvers.rigid.rigid_solver import RigidSolver


# The triangles of the trees of a surface distance probe class
TREE_TRIANGLES = Size("tree_triangles")


class TreeTriangles(Data, kind=DataKind.CONSTANT, shape=(TREE_TRIANGLES,)):
    """The triangles of the trees of a sensor class, as their three vertices in the frame of their tracked link."""

    verts: qd.Tensor = field((float, 3), shape=(TREE_TRIANGLES, 3))


# The probes of a surface distance probe class
SURFACE_PROBES = Size("surface_probes")


class ClosestPoints(Data, kind=DataKind.SCRATCH, shape=(SURFACE_PROBES, ENVS)):
    """The closest point of the triangles of a tree to each probe, in the frame of the tree."""

    point: qd.Tensor = field((float, 3))


@qd.data_oriented
class ClosestTriangle:
    """The visitor of the triangles of a tree within a radius of a probe, its bound being the squared distance of the
    closest one.

    The query is the probe in the frame of the tree, the query index being the probe. It reads the triangles of the
    trees (see TreeTriangles) and records the closest point of each probe in each environment (see ClosestPoints).
    """

    is_instance_level = False

    def __init__(self, triangles: TreeTriangles, points: ClosestPoints) -> None:
        self.triangles = triangles
        self.points = points
        self.Query = qd.types.struct(probe=qd.types.vector(3, gs.qd_float))

    @qd.func
    def func_is_node_hit(
        self,
        i_b: int,
        i_query: int,
        i_node: int,
        node_min: qd.types.vector(3),
        node_max: qd.types.vector(3),
        query,
        bound: float,
    ) -> bool:
        return func_sphere_intersects_aabb(query.probe, bound, node_min, node_max)

    @qd.func
    def func_visit_leaf(self, i_b: int, i_query: int, i_inst: int, i_elem: int, query, bound: float) -> float:
        closest_point = closest_point_on_triangle(
            query.probe,
            self.triangles.verts[i_elem, 0],
            self.triangles.verts[i_elem, 1],
            self.triangles.verts[i_elem, 2],
        )
        dist_sq = (closest_point - query.probe).norm_sqr()
        if dist_sq < bound:
            bound = dist_sq
            self.points.point[i_query, i_b] = closest_point
        return bound


@dataclass
class TriangleMeshBVH(BVHMetadata):
    """
    BVH over tracked mesh triangles for one sensor class.

    The triangles follow the trees in order, as their link-local vertices (see TreeTriangles). See ``BVHMetadata``
    for the shared scaffolding semantics. Rigid-link assumption: built once at scene init, never rebuilt.
    """

    # The vertices of the triangles of every tree, until the triangles are built
    trees_tri_verts: list[np.ndarray] = dataclasses.field(default_factory=list)
    # The closest-point query of the probes of the class, built with the trees
    closest_query: ClosestTriangle | None = None

    def append_sensor(self, track_link_idx: np.ndarray, solver: "RigidSolver") -> None:
        """Append the trees of one sensor, one per tracked link with triangles, in the frame of that link."""
        links_idx, trees_aabb_min, trees_aabb_max = [], [], []
        for link_idx in track_link_idx.tolist():
            geoms_mesh = get_geoms_mesh(solver.links[link_idx], prefer_visual=False)
            if not geoms_mesh:
                continue
            # The triangles of every geom of the link in one tree, as their three vertices
            tri_verts = np.concatenate([verts_link[faces] for _, verts_link, faces in geoms_mesh])
            links_idx.append(link_idx)
            trees_aabb_min.append(tri_verts.min(axis=1))
            trees_aabb_max.append(tri_verts.max(axis=1))
            self.trees_tri_verts.append(tri_verts)
        self.append_trees(links_idx, trees_aabb_min, trees_aabb_max)

    def build_closest_query(self, n_probes: int, n_envs: int) -> None:
        """Build the trees and their triangles and the closest-point query of the probes of the class."""
        self.build()
        triangles = TreeTriangles(sizes=dict(tree_triangles=sum([len(verts) for verts in self.trees_tri_verts])))
        if self.trees_tri_verts:
            triangles.verts.from_numpy(np.concatenate(self.trees_tri_verts))
        self.trees_tri_verts.clear()
        points = ClosestPoints(sizes=dict(surface_probes=n_probes, envs=n_envs))
        self.closest_query = ClosestTriangle(triangles, points)


class SurfaceDistanceState(Data, kind=DataKind.STATE):
    """Timelines and world-frame nearest surface points of a surface distance probe array."""

    ground_truth_timeline: qd.Tensor = field(float, shape=(TIMELINE_DEPTH, PROBES, ENVS))
    measured_timeline: qd.Tensor = field(float, shape=(TIMELINE_DEPTH, PROBES, ENVS))
    nearest_positions_gt: qd.Tensor = field((float, 3), shape=(PROBES, ENVS), kind=DataKind.DERIVED)
    nearest_positions_measured: qd.Tensor = field((float, 3), shape=(PROBES, ENVS), kind=DataKind.DERIVED)


@qd.func
def _func_surface_distance_probe_bvh(
    i_slot_in: int,
    rng_seed: int,
    rng_step_in: int,
    surface_state: SurfaceDistanceState,
    counters: qd.template(),
    dyn_state: DynState,
    attachment_info: SensorAttachmentInfo,
    probes_info: ProbesInfo,
    bvh: SensorTrees,
    closest_query: qd.template(),
    eps: float,
    use_counters: qd.template(),
):
    """Find the closest point of the tracked triangles to each probe in every environment, within its radius."""
    for i_p, i_b in qd.ndrange(
        probes_info.positions.shape[0],
        surface_state.ground_truth_timeline.shape[2],
        axes=qd.static(eoa(surface_state.ground_truth_timeline)),
    ):
        i_slot = i_slot_in
        rng_step = rng_step_in
        if qd.static(use_counters):
            i_slot = counters.tl_idx[None]
            rng_step = counters.rng_step[None]
        i_s = probes_info.probes_sensor_idx[i_p]
        i_l_sensor = attachment_info.links_idx[i_s]
        link_pos, link_quat = func_sensor_link_pose(i_l_sensor, i_b, dyn_state.links)
        probe_pos = gu.qd_transform_by_trans_quat(probes_info.positions[i_p], link_pos, link_quat)

        radius_gt = probes_info.radii[i_p]
        radius_m = radius_gt
        if probes_info.radii_noise[i_p] > eps:
            radius_m = func_noised_probe_radius(
                i_p, i_b, radius_gt, probes_info.radii_noise[i_p], rng_seed, rng_step, eps
            )
        radius = qd.max(radius_gt, radius_m)

        point = probe_pos
        dist_sq = radius * radius
        for i_tree in range(bvh.sensors_tree_start[i_s], bvh.sensors_tree_start[i_s] + bvh.sensors_n_trees[i_s]):
            i_l_track = bvh.trees_link_idx[i_tree]
            track_pos = dyn_state.links.pos[i_l_track, i_b]
            track_quat = dyn_state.links.quat[i_l_track, i_b]
            # The tree lives in the frame of its tracked link
            probe_pos_track = gu.qd_inv_transform_by_trans_quat(probe_pos, track_pos, track_quat)
            i_node_root = bvh.trees.trees_root_idx[i_tree]
            leaf_offset = bvh.trees.trees_leaf_offset[i_tree]
            dist_sq_tree = func_bvh_traverse(
                i_b,
                i_p,
                i_node_root,
                leaf_offset,
                leaf_base=0,
                query=closest_query.Query(probe=probe_pos_track),
                bound=dist_sq,
                tree=bvh.trees.tree,
                visitor=closest_query,
            )
            # The visits record the closest point in the frame of the tree, a closer one than the trees before
            if dist_sq_tree < dist_sq:
                dist_sq = dist_sq_tree
                point = gu.qd_transform_by_trans_quat(closest_query.points.point[i_p, i_b], track_pos, track_quat)

        point_gt = probe_pos
        if dist_sq < radius_gt * radius_gt:
            point_gt = point
        point_m = probe_pos
        if dist_sq < radius_m * radius_m:
            point_m = point
        surface_state.ground_truth_timeline[i_slot, i_p, i_b] = qd.sqrt(qd.min(dist_sq, radius_gt * radius_gt))
        surface_state.measured_timeline[i_slot, i_p, i_b] = qd.sqrt(qd.min(dist_sq, radius_m * radius_m))
        surface_state.nearest_positions_gt[i_p, i_b] = point_gt
        surface_state.nearest_positions_measured[i_p, i_b] = point_m


# Fastcache stays off for a kernel taking a visitor or a target (see RaycastTarget)
@qd.kernel
def _kernel_surface_distance_probe_bvh(
    i_slot: int,
    rng_seed: int,
    rng_step: int,
    surface_state: SurfaceDistanceState,
    dyn_state: DynState,
    attachment_info: SensorAttachmentInfo,
    probes_info: ProbesInfo,
    bvh: SensorTrees,
    closest_query: qd.template(),
    eps: float,
):
    _func_surface_distance_probe_bvh(
        i_slot,
        rng_seed,
        rng_step,
        surface_state,
        None,
        dyn_state,
        attachment_info,
        probes_info,
        bvh,
        closest_query,
        eps=eps,
        use_counters=False,
    )


@qd.kernel(graph=True)
def _kernel_surface_distance_step_graph(
    rng_seed: int,
    tl_depth: int,
    ret_depth: int,
    surface_state: SurfaceDistanceState,
    pipe_state: ScalarFieldPipelineState,
    imp_data: ScalarImperfectionData,
    counters: SensorStepCounters,
    dyn_state: DynState,
    attachment_info: SensorAttachmentInfo,
    probes_info: ProbesInfo,
    bvh: SensorTrees,
    delay_info: SensorDelayInfo,
    closest_query: qd.template(),
    eps: float,
    has_rw: qd.template(),
    has_noise: qd.template(),
    has_bias: qd.template(),
    has_res: qd.template(),
    has_ret_ring: qd.template(),
    is_uniform: qd.template(),
    has_delay: qd.template(),
    has_jitter: qd.template(),
):
    """Run the full SurfaceDistanceProbe step (BVH query, imperfections, rings, delay) as one compute graph."""
    func_advance_step_counters(counters, tl_depth, ret_depth, has_ret_ring=has_ret_ring)
    _func_surface_distance_probe_bvh(
        0,
        rng_seed,
        0,
        surface_state,
        counters,
        dyn_state,
        attachment_info,
        probes_info,
        bvh,
        closest_query,
        eps=eps,
        use_counters=True,
    )
    func_finalize_float_field(
        0,
        rng_seed,
        pipe_state.ground_truth,
        surface_state.ground_truth_timeline,
        surface_state.measured_timeline,
        pipe_state,
        imp_data,
        counters,
        delay_info,
        eps=eps,
        copy_from_gt=False,
        has_rw=has_rw,
        has_noise=has_noise,
        has_bias=has_bias,
        has_res=has_res,
        has_ret_ring=has_ret_ring,
        is_uniform=is_uniform,
        has_delay=has_delay,
        has_jitter=has_jitter,
    )


class SurfaceDistanceProbeSensorArray(
    ProbeSensorArrayMixin, RigidSensorArrayMixin, SimpleSensorArray[SurfaceDistanceProbeOptions, torch.Tensor]
):
    """Array of all SurfaceDistanceProbe sensors in a scene."""

    is_checkpointable: bool = True

    def _build_field_storage(self):
        self.surface_state = SurfaceDistanceState(
            sizes={
                "timeline_depth": self._tl_depth,
                "probes": self._intermediate_layouts[0].total_count,
                "envs": self.n_envs_,
            }
        )
        return (None,), (self.surface_state.ground_truth_timeline,), (self.surface_state.measured_timeline,)

    def _get_field_specs(self, sensor: Sensor) -> FieldSpec:
        # Mirror the probe layout so a grid ``probe_local_pos`` (M, N, 3) reads back as (..., M, N), consistent with
        # the other grid tactile sensors; a flat layout stays (..., n_probes).
        return FieldSpec(sensor._probe_layout_shape, elem_ndim=0)

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        self.bvh = TriangleMeshBVH()
        for sensor in self._sensors:
            tracked_links_idx = _resolve_link_selectors(self.solver, sensor.entity, sensor.options.track_link_idx)
            # Build the per-(sensor, tracked-link) triangle BVH in link-local frame. Rigid links do not deform,
            # so this is a one-shot scene-build cost; per-step queries traverse the static structure.
            self.bvh.append_sensor(np.asarray(tracked_links_idx, dtype=gs.np_int), self.solver)

        self.bvh.build_closest_query(self.total_n_probes, self.n_envs_)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        # Timeline fields are already yielded via SensorArray.data.
        for item in iter_data(self, "surface_state"):
            if not item.name.endswith("_timeline"):
                yield item

    def reset(self, envs_idx: IndexType | None = None) -> None:
        super().reset(envs_idx)
        # Pre-first-step placeholder. The kernel writes world-frame nearest points on each step; before that, an
        # uninitialized read returns zeros rather than misleading link-local positions.
        self._fill_qd_field(self.surface_state.nearest_positions_gt, envs_idx, 0.0)
        self._fill_qd_field(self.surface_state.nearest_positions_measured, envs_idx, 0.0)
        if gs.use_zerocopy and gs.backend == gs.metal:
            torch.mps.synchronize()

    def step(self) -> None:
        if type(self) is SurfaceDistanceProbeSensorArray and self._can_use_qd_graph and not self.has_any_dead_taxel:
            _kernel_surface_distance_step_graph(
                self._rng_seed,
                self._tl_depth,
                self._ret_depth,
                self.surface_state,
                self._pipe_states[0],
                self._imp_data[0],
                self._step_counters,
                self.solver.dyn_state,
                self.attachment_info,
                self.probes_info,
                self.bvh.sensor_trees,
                self._delay_info,
                self.bvh.closest_query,
                eps=gs.EPS,
                has_rw=self.has_any_random_walk,
                has_noise=self.has_any_noise,
                has_bias=self.has_any_bias,
                has_res=self.has_any_resolution,
                has_ret_ring=self._m_ret_rings is not None,
                is_uniform=self._intermediate_layouts[0].is_uniform,
                has_delay=self.has_any_delay,
                has_jitter=self.has_any_jitter,
            )
            self._finish_graph_step()
            return
        super().step()

    def _update_current_timestep_data(self, ground_truth_slot_0: torch.Tensor, measured_slot_0: torch.Tensor) -> None:
        i_slot = self._tl_cursor.idx
        _kernel_surface_distance_probe_bvh(
            i_slot,
            self._rng_seed,
            self._rng_step,
            self.surface_state,
            self.solver.dyn_state,
            self.attachment_info,
            self.probes_info,
            self.bvh.sensor_trees,
            self.bvh.closest_query,
            eps=gs.EPS,
        )
        if gs.use_zerocopy:
            if gs.backend == gs.metal:
                qd.sync()
        else:
            ground_truth_slot_0.copy_(
                qd_to_torch(self.surface_state.ground_truth_timeline, None, i_slot, keepdim=False, transpose=True)
            )
            measured_slot_0.copy_(
                qd_to_torch(self.surface_state.measured_timeline, None, i_slot, keepdim=False, transpose=True)
            )

    def get_nearest_points(
        self,
        sensors_idx: IndexType | None = None,
        envs_idx: IndexType | None = None,
        *,
        is_ground_truth: bool = False,
        copy: bool | None = True,
    ) -> torch.Tensor:
        """
        Return the world-frame nearest mesh points for the selected sensors.

        Parameters
        ----------
        sensors_idx : IndexType | None, optional
            Sensor selection in ``[0, n_sensors)`` (all sensors when ``None``). An integer returns shape
            ``([B,] *probe_layout_shape, 3)``; any other selection returns ``([B,] total_selected_probes, 3)``.
            Defaults to ``None``.
        envs_idx : IndexType | None, optional
            Environment selection for parallelized scenes (all environments when ``None``). Defaults to ``None``.
        is_ground_truth : bool, optional
            Whether to read the noiseless ground-truth nearest points. Defaults to ``False``.
        copy : bool | None, optional
            ``True`` always returns a fresh tensor, ``None`` returns a view when zero-copy allows it, and ``False``
            raises if allocation is required. Defaults to ``True``.
        """
        self._sync_metal_after_graph()
        self._check_envs_idx(envs_idx)
        qd_arr = (
            self.surface_state.nearest_positions_gt
            if is_ground_truth
            else self.surface_state.nearest_positions_measured
        )
        is_scalar = isinstance(sensors_idx, (int, np.integer))
        resolved = self._resolve_sensors_idx(sensors_idx)
        probe_sel = slice(None) if sensors_idx is None else self._resolve_probes_sel(resolved)[0]
        points = qd_to_torch(qd_arr, envs_idx, probe_sel, transpose=True, copy=copy)
        if is_scalar:
            points = points.reshape((points.shape[0], *self._sensors[resolved[0]]._probe_layout_shape, 3))
        return points[0] if self.n_envs == 0 else points

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        # The probes, their nearest surface points and the lines joining them, which follow the configuration
        invalidated_by = {self.solver: (StateChange.GEOMETRY,), self: (StateChange.MODEL,)}
        if markers:
            n_probe_markers = self._debug_n_probe_markers
            probes_markers = self._update_probes_markers(
                markers[:n_probe_markers], envs_idx, is_contact=None, invalidated_by=invalidated_by
            )
            nearest_markers = markers[n_probe_markers:-1]
            lines_marker = markers[-1]
        else:
            probes_markers = self._update_probes_markers((), envs_idx, is_contact=None, invalidated_by=invalidated_by)
            self._debug_n_probe_markers = len(probes_markers)
            pos = torch.zeros_like(probes_markers[0].pos)
            groups_by_radius: dict[float, list[slice]] = {}
            probe_colors: list[tuple[float, float, float, float]] = []
            probe_line_radii: list[float] = []
            for i_s, local_slice, _, _ in self._debug_sensor_specs:
                opts = self._sensors[i_s].options
                groups_by_radius.setdefault(opts.debug_probe_center_radius, []).append(local_slice)
                n_p = local_slice.stop - local_slice.start
                probe_colors.extend([(*opts.debug_probe_color, 1.0)] * n_p)
                probe_line_radii.extend([opts.debug_probe_center_radius / 4.0] * n_p)

            probe_color = _uniform_or_tensor(probe_colors)
            built_nearest: list[Points] = []
            for radius, group_slices in groups_by_radius.items():
                is_active = torch.zeros(pos.shape[:-1], dtype=gs.tc_bool, device=gs.device)
                for sl in group_slices:
                    is_active[:, sl] = True
                built_nearest.append(
                    Points(pos, radius, probe_color, is_active=is_active, invalidated_by=invalidated_by)
                )
            nearest_markers = tuple(built_nearest)
            line_radius = _uniform_or_tensor(probe_line_radii)
            lines_marker = Lines(
                probes_markers[0].pos,
                pos,
                radius=line_radius,
                color=probe_color,
                is_active=torch.ones(pos.shape[:-1], dtype=gs.tc_bool, device=gs.device),
                invalidated_by=invalidated_by,
            )
        nearest_pos = nearest_markers[0].pos
        env_sel = slice(None) if envs_idx is None else envs_idx
        nearest_pos[env_sel] = self.get_nearest_points(
            self._debug_sensors_idx, envs_idx, is_ground_truth=False, copy=None
        )
        return (*probes_markers, *nearest_markers, lines_marker)


class SurfaceDistanceProbeSensor(
    ProbeSensorMixin, RigidSensorMixin, SimpleSensor[SurfaceDistanceProbeOptions, SurfaceDistanceProbeSensorArray]
):
    """Surface distance probe: distance and nearest point from probe positions to tracked mesh surfaces."""

    @gs.assert_built
    @property
    def nearest_points(self) -> torch.Tensor:
        """Nearest mesh points for the measured (noisy-radius) query, aligned with ``read()`` -- a grid
        ``probe_local_pos`` (M, N, 3) reads back as (..., M, N, 3), a flat layout as (..., n_probes, 3)."""
        return self._array.get_nearest_points(self._idx_local, is_ground_truth=False, copy=True)

    @gs.assert_built
    @property
    def nearest_points_ground_truth(self) -> torch.Tensor:
        """Nearest mesh points for the nominal-radius ground-truth query, aligned with ``read_ground_truth()``."""
        return self._array.get_nearest_points(self._idx_local, is_ground_truth=True, copy=True)
