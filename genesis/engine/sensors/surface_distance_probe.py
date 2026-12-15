import dataclasses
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
from genesis.utils.data import ENVS, Data, DataKind, Size, field
from genesis.utils.misc import indices_to_mask
from genesis.utils.raycast_qd import closest_point_on_triangle, func_sphere_intersects_aabb

from .base_sensor import (
    FieldSpec,
    RigidSensorArrayMixin,
    RigidSensorMixin,
    Sensor,
    SimpleSensor,
    SimpleSensorArray,
    _resolve_link_selectors,
    _uniform_or_tensor,
    func_sensor_link_pose,
)
from .probe import ProbeSensorArrayMixin, ProbeSensorMixin, func_noised_probe_radius
from .tactile_shared import BVHMetadata, SensorTrees, func_vec3_at, get_geoms_mesh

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


# Fastcache stays off for a kernel taking a visitor or a target (see RaycastTarget)
@qd.kernel
def _kernel_surface_distance_probe_bvh(
    probes_sensor_idx: qd.types.ndarray(),
    sensors_link_idx: qd.types.ndarray(),
    probes_pos_local: qd.types.ndarray(),
    probes_radius: qd.types.ndarray(),
    probes_radius_noise: qd.types.ndarray(),
    bvh: SensorTrees,
    closest_query: qd.template(),
    positions_gt: qd.types.ndarray(),
    positions_measured: qd.types.ndarray(),
    output_gt: qd.types.ndarray(),
    output_measured: qd.types.ndarray(),
    dyn_state: DynState,
    eps: float,
):
    """Find the closest point of the tracked triangles to each probe in every environment, within its radius.

    The probe goes into the frame of the tracked link of each tree of its sensor, which the search walks (see
    ClosestTriangle). A single search within the larger of the nominal radius and the noised one serves both: a branch
    whose radius holds no triangle reads its radius as distance and the probe as closest point. The closest points
    in the world are written to `positions_*` and the distances to `output_*`.
    """
    for i_p, i_b in qd.ndrange(probes_pos_local.shape[0], output_gt.shape[1]):
        i_s = probes_sensor_idx[i_p]
        i_l_sensor = sensors_link_idx[i_s]
        link_pos, link_quat = func_sensor_link_pose(i_l_sensor, i_b, dyn_state.links)
        probe_pos = gu.qd_transform_by_trans_quat(func_vec3_at(i_p, probes_pos_local), link_pos, link_quat)

        radius_gt = probes_radius[i_p]
        radius_m = radius_gt
        if probes_radius_noise[i_p] > eps:
            radius_m = func_noised_probe_radius(radius_gt, probes_radius_noise[i_p], eps)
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
        output_gt[i_p, i_b] = qd.sqrt(qd.min(dist_sq, radius_gt * radius_gt))
        output_measured[i_p, i_b] = qd.sqrt(qd.min(dist_sq, radius_m * radius_m))
        for i in qd.static(range(3)):
            positions_gt[i_p, i_b, i] = point_gt[i]
            positions_measured[i_p, i_b, i] = point_m[i]


class SurfaceDistanceProbeSensorArray(
    ProbeSensorArrayMixin, RigidSensorArrayMixin, SimpleSensorArray[SurfaceDistanceProbeOptions, torch.Tensor]
):
    """Array of all SurfaceDistanceProbe sensors in a scene."""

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

        self._nearest_positions_raw = torch.zeros(
            (self.total_n_probes, self.n_envs_, 3), dtype=gs.tc_float, device=gs.device
        )
        self._nearest_positions_measured_raw = torch.zeros(
            (self.total_n_probes, self.n_envs_, 3), dtype=gs.tc_float, device=gs.device
        )
        self.nearest_positions = self._nearest_positions_raw.transpose(0, 1)
        self.nearest_positions_measured = self._nearest_positions_measured_raw.transpose(0, 1)

    def reset(self, envs_idx: IndexType | None = None) -> None:
        super().reset(envs_idx)
        envs_mask = indices_to_mask(envs_idx)
        # Pre-first-step placeholder. The kernel writes world-frame nearest points on each step; before that, an
        # uninitialized read returns zeros rather than misleading link-local positions.
        self.nearest_positions[envs_mask] = 0.0
        self.nearest_positions_measured[envs_mask] = 0.0

    def _update_current_timestep_data(self, ground_truth_slot_0: torch.Tensor, measured_slot_0: torch.Tensor) -> None:
        _kernel_surface_distance_probe_bvh(
            self.probe_sensor_idx,
            self.links_idx,
            self.probe_positions,
            self.probe_radii,
            self.probe_radii_noise,
            self.bvh.sensor_trees,
            self.bvh.closest_query,
            self._nearest_positions_raw,
            self._nearest_positions_measured_raw,
            ground_truth_slot_0.transpose(0, 1),
            measured_slot_0.transpose(0, 1),
            self.solver.dyn_state,
            eps=gs.EPS,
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
        self._check_envs_idx(envs_idx)
        buf = self.nearest_positions if is_ground_truth else self.nearest_positions_measured
        is_scalar = isinstance(sensors_idx, (int, np.integer))
        resolved = self._resolve_sensors_idx(sensors_idx)
        probe_sel = slice(None) if sensors_idx is None else self._resolve_probes_sel(resolved)[0]
        mask = indices_to_mask(envs_idx, probe_sel, boolean_mask=False, allow_fancy=copy is not False)
        points = buf[mask]
        if is_scalar:
            points = points.reshape((points.shape[0], *self._sensors[resolved[0]]._probe_layout_shape, 3))
        if copy is True and not any(isinstance(entry, torch.Tensor) for entry in mask):
            points = points.clone()
        if self.n_envs == 0:
            points = points[0]
        return points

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
