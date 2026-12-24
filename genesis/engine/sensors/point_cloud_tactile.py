import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.sdf as sdf
from genesis.engine.bvh import func_aabb_intersects_aabb, func_bvh_traverse
from genesis.engine.render_context import Points, Shape
from genesis.engine.solvers.rigid.data import DynInfo, DynState
from genesis.engine.state_change import StateChange, TrackableMixin
from genesis.options.sensors import (
    ElastomerTaxel as ElastomerTaxelSensorOptions,
    ProximityTaxel as ProximityTaxelOptions,
)
from genesis.typing import IndexType
from genesis.utils.data import ENVS, ConfigItem, Data, DataItem, DataKind, Size, eoa, field, iter_data
from genesis.utils.misc import indices_to_mask, qd_from_torch, qd_to_torch, rfftn, tensor_to_array
from genesis.utils.point_cloud import sample_mesh_point_cloud
from genesis.utils.raycast_qd import CandidateGeoms, ClosestQuery, func_sphere_intersects_aabb
from genesis.utils.sdf import SDFInfo

from .base_sensor import (
    SENSORS,
    TIMELINE_DEPTH,
    FieldSpec,
    RigidSensorArrayMixin,
    RigidSensorMixin,
    Sensor,
    SensorAttachmentInfo,
    SimpleSensor,
    SimpleSensorArray,
    _resolve_link_selectors,
    _uniform_or_tensor,
    func_sensor_link_pose,
    func_sensor_link_vel,
)
from .probe import (
    PROBES,
    ProbesInfo,
    ProbesWithNormalSensorArrayMixin,
    ProbesWithNormalSensorMixin,
    func_noised_probe_radius,
)
from .tactile_shared import (
    BVHMetadata,
    ContactDepthQueryArrayMixin,
    ContactDepthQuerySensorMixin,
    SensorTrees,
    SpatialCrosstalkSensorMixin,
    TaxelSensorArrayMixin,
    TaxelState,
    ViscoelasticHysteresisArrayMixin,
    get_geoms_mesh,
    get_probe_grid,
)

# Conservative cap for global-BVH closest-point walks in raycast mode. Points farther than this from every candidate
# triangle map to depth = 0 (so the elastomer "out of contact" branch fires). Sized to cover realistic elastomer
# penetrations -- bumping it widens BVH traversal cost but doesn't change correctness for in-contact probes.
_ELASTOMER_RAYCAST_QUERY_DIST_MAX = 0.1

if TYPE_CHECKING:
    from genesis.utils.ring_buffer import TensorRingBuffer


class _DilationGrid(NamedTuple):
    """Probe slice, row-major shape and link-local basis for one HydroShear grid."""

    probes: slice
    shape: tuple[int, int]
    scale: float
    basis: torch.Tensor


def _mesh_area(verts: np.ndarray, faces: np.ndarray) -> float:
    tris = verts[faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    return float(0.5 * np.linalg.norm(cross, axis=1).sum())


def _split_count_by_area(n_total: int, geoms_mesh: list[tuple[object, np.ndarray, np.ndarray]]) -> list[int]:
    n_geoms = len(geoms_mesh)
    if n_geoms <= 0:
        return []
    if n_total <= 0:
        return [0] * n_geoms

    areas = np.asarray([_mesh_area(verts, faces) for _, verts, faces in geoms_mesh], dtype=gs.np_float)
    if float(areas.sum()) <= gs.EPS:
        areas.fill(1.0)

    if n_total < n_geoms:
        counts = np.zeros(n_geoms, dtype=gs.np_int)
        counts[np.argsort(-areas)[:n_total]] = 1
        return counts.tolist()

    raw_extra = (n_total - n_geoms) * areas / float(areas.sum())
    extra = np.floor(raw_extra).astype(gs.np_int)
    remainder = n_total - n_geoms - int(extra.sum())
    if remainder > 0:
        extra[np.argsort(-(raw_extra - extra))[:remainder]] += 1
    return (extra + 1).tolist()


def _active_envs_mask_tensor(geom, batch_size: int) -> torch.Tensor:
    if geom.active_envs_mask is None:
        return torch.ones((batch_size,), dtype=gs.tc_bool, device=gs.device)
    return geom.active_envs_mask.to(device=gs.device, dtype=gs.tc_bool)


def _group_geoms_by_variant(
    geoms_mesh: list[tuple[object, np.ndarray, np.ndarray]], batch_size: int
) -> list[tuple[torch.Tensor, list[tuple[object, np.ndarray, np.ndarray]]]]:
    """
    Partition a link's geoms into heterogeneous-variant groups by ``active_envs_mask``.

    Geoms sharing a mask are one variant; ``None`` masks (homogeneous) collapse into a single all-True group.
    Returns ``[(mask, geoms_mesh_of_variant), ...]`` preserving the original geom order within each group.
    """
    groups: dict[bytes, tuple[torch.Tensor, list[tuple[object, np.ndarray, np.ndarray]]]] = {}
    for geom_mesh in geoms_mesh:
        geom = geom_mesh[0]
        mask = _active_envs_mask_tensor(geom, batch_size)
        key = tensor_to_array(mask).astype(np.bool_).tobytes()
        if key not in groups:
            groups[key] = (mask, [])
        groups[key][1].append(geom_mesh)
    return list(groups.values())


def _sample_track_links_point_cloud_tensors(
    solver, links_idx: tuple[int, ...], n_sample_points: int | tuple[int, ...], prefer_visual: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    FPS-sample meshes on ``links_idx`` into concatenated link-local positions.

    The per-link budget from ``n_sample_points`` is allocated to every heterogeneous variant on a link
    (geoms grouped by ``active_envs_mask``), so each parallel environment sees the full requested point
    count regardless of which variant is active. Within a variant, the budget is split across geoms by
    surface area.

    Returns
    -------
    idx_cat, pos_cat, active_cat
        Global link index per row, positions (N, 3), and active env mask (N, B), all on ``gs.device``.
    """
    if not links_idx:
        gs.raise_exception("A point cloud tactile sensor requires at least one tracked link.")
    if isinstance(n_sample_points, int):
        count, remainder = divmod(n_sample_points, len(links_idx))
        n_per_link = tuple(count + (i < remainder) for i in range(len(links_idx)))
    else:
        n_per_link = n_sample_points
        if len(n_per_link) != len(links_idx):
            gs.raise_exception(
                f"Point cloud tactile n_sample_points length must match track_link_idx ({len(links_idx)}), "
                f"got {len(n_per_link)}."
            )
        if any(count < 0 for count in n_per_link):
            gs.raise_exception("n_sample_points entries must be non-negative.")
    if not any(n_per_link):
        gs.raise_exception("n_sample_points must allocate at least one sample in total.")

    link_idx_chunks: list[torch.Tensor] = []
    pos_chunks: list[torch.Tensor] = []
    active_chunks: list[torch.Tensor] = []

    for link_idx, n_pts in zip(links_idx, n_per_link, strict=True):
        if not n_pts:
            continue
        link = solver.links[link_idx]
        geoms_mesh = get_geoms_mesh(link, prefer_visual)
        if not geoms_mesh:
            gs.raise_exception(f"No mesh geometry on tracked link index {link_idx}.")
        for variant_mask, variant_geoms_mesh in _group_geoms_by_variant(geoms_mesh, solver.n_envs_):
            for n_geom_pts, (_, verts, faces) in zip(
                _split_count_by_area(n_pts, variant_geoms_mesh), variant_geoms_mesh, strict=True
            ):
                if n_geom_pts <= 0:
                    continue
                # Fixed seed: the cache key already discriminates between meshes (vertices+faces hashed), so the same
                # mesh always resolves to the same sample, which keeps tactile readings reproducible across
                # build/reset cycles.
                pts_np = sample_mesh_point_cloud(verts, faces, n_geom_pts, seed=0)

                link_idx_chunks.append(torch.full((len(pts_np),), link_idx, dtype=gs.tc_int, device=gs.device))
                pos_chunks.append(torch.tensor(pts_np, dtype=gs.tc_float, device=gs.device))
                active_chunks.append(variant_mask.expand(pts_np.shape[0], solver.n_envs_))

    if not pos_chunks:
        gs.raise_exception("PointCloudTactile sensor produced an empty object point cloud.")

    return (
        torch.cat(link_idx_chunks, dim=0),
        torch.cat(pos_chunks, dim=0),
        torch.cat(active_chunks, dim=0),
    )


_ELASTOMER_QUERY_AABB_MARGIN = 1e-3


@dataclass
class PointCloudBVH(BVHMetadata):
    """
    BVH over the tracked point clouds of one sensor class.

    A tree spans a run of the points of one tracked link, so that leaf i_leaf holds the row i_leaf of the points (see
    PointCloudPoints). See ``BVHMetadata`` for the shared scaffolding semantics.
    """

    def append_sensor(self, idx_cat: torch.Tensor, pos_cat: torch.Tensor) -> None:
        """
        Append the trees of one sensor, one per tracked link, over its points in the frame of that link.

        Must be called immediately after extending ``pc_pos_link`` by ``pos_cat``.
        """
        if pos_cat.shape[0] == 0:
            gs.raise_exception("PointCloudBVH.append_sensor called with empty point cloud.")
        idx_np = tensor_to_array(idx_cat)
        pos_np = tensor_to_array(pos_cat)
        # The sampler emits the points of each tracked link as one run, a tree per run keeping the rows in order. A
        # point is its own box.
        runs_start = np.flatnonzero(np.diff(idx_np, prepend=-1))
        runs_end = np.append(runs_start[1:], len(idx_np))
        links_idx = idx_np[runs_start].tolist()
        trees_pos = [pos_np[i_start:i_end] for i_start, i_end in zip(runs_start, runs_end)]
        self.append_trees(links_idx, trees_pos, trees_pos)


# The tracked points of a point-cloud tactile sensor class
PC_POINTS = Size("pc_points")


class PointCloudPoints(Data, kind=DataKind.CONSTANT, shape=(PC_POINTS,)):
    """The tracked points of a sensor class in the frame of their tracked link, and whether each environment carries
    each."""

    pos_link: qd.Tensor = field((float, 3))
    is_active: qd.Tensor = field(bool, shape=(PC_POINTS, ENVS))


# Elastomer geoms of an elastomer taxel class, and its sensors
ELASTOMER_GEOMS = Size("elastomer_geoms")
ELASTOMER_SENSORS = Size("elastomer_sensors")


class ElastomerGeoms(Data, kind=DataKind.CONSTANT):
    """The elastomer geoms of each sensor of a class, and the signed distances anchoring and releasing its shear."""

    sensors_geom_start: qd.Tensor = field(int, shape=(ELASTOMER_SENSORS,))
    sensors_n_geoms: qd.Tensor = field(int, shape=(ELASTOMER_SENSORS,))
    # A surface point anchors below -sd_enter and releases above sd_exit
    sensors_sd_enter: qd.Tensor = field(float, shape=(ELASTOMER_SENSORS,))
    sensors_sd_exit: qd.Tensor = field(float, shape=(ELASTOMER_SENSORS,))
    geoms_idx: qd.Tensor = field(int, shape=(ELASTOMER_GEOMS,))
    geoms_is_active: qd.Tensor = field(bool, shape=(ELASTOMER_GEOMS, ENVS))


class SurfaceState(Data, kind=DataKind.STATE, shape=(PC_POINTS, ENVS)):
    """The state of each tracked point at the surface of the elastomer of its sensor in each environment."""

    # Position in the frame of the link of the sensor, recomputed each step
    pos_sensor: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH)
    # Position where the point anchored, zero while released
    anchor_pos_sensor: qd.Tensor = field((float, 3))
    depth: qd.Tensor = field(float, kind=DataKind.SCRATCH)
    is_anchored: qd.Tensor = field(bool)
    # Whether the point lies near the elastomer of its sensor, cleared every step
    is_candidate: qd.Tensor = field(bool, kind=DataKind.SCRATCH)


# The taxels of a proximity taxel class
TAXELS = Size("taxels")


class ProximitySums(Data, kind=DataKind.SCRATCH, shape=(TAXELS, ENVS)):
    """The pressure of the points of a tree within the radius of each taxel, and its first moment about the taxel in
    the frame of the tree, for the ground-truth radius then the measured one."""

    pressure: qd.Tensor = field((float, 2))
    moment: qd.Tensor = field((float, (2, 3)))


class ProximityTaxelInfo(Data, kind=DataKind.CONSTANT):
    """Per-sensor stiffness, shear coupling, twist scalar, and density scaling of a proximity taxel array."""

    stiffness: qd.Tensor = field(float, shape=(SENSORS,))
    shear_coupling: qd.Tensor = field(float, shape=(SENSORS,))
    twist_scalar: qd.Tensor = field(float, shape=(SENSORS,))
    density_scale: qd.Tensor = field(float, shape=(SENSORS, ENVS))


class ElastomerState(Data, kind=DataKind.STATE):
    """Ground-truth 3D marker displacement timeline of an elastomer taxel array."""

    ground_truth_timeline: qd.Tensor = field((float, 3), shape=(TIMELINE_DEPTH, PROBES, ENVS))


TRACK_GEOMS = Size("track_geoms")
PC_TREES = Size("pc_trees")


class ElastomerInfo(Data, kind=DataKind.CONSTANT):
    """Per-sensor elastomer model parameters, tracked-geom tables, and point-cloud ownership slices."""

    sensors_track_geom_start: qd.Tensor = field(int, shape=(SENSORS,))
    sensors_n_track_geoms: qd.Tensor = field(int, shape=(SENSORS,))
    track_geoms_idx: qd.Tensor = field(int, shape=(TRACK_GEOMS,))
    track_geoms_is_active: qd.Tensor = field(bool, shape=(TRACK_GEOMS, ENVS))
    sensors_pc_start: qd.Tensor = field(int, shape=(SENSORS,))
    sensors_n_pc: qd.Tensor = field(int, shape=(SENSORS,))
    trees_sensor_idx: qd.Tensor = field(int, shape=(PC_TREES,))
    sensors_is_grid_fft: qd.Tensor = field(bool, shape=(SENSORS,))
    lambda_d: qd.Tensor = field(float, shape=(SENSORS,))
    lambda_s: qd.Tensor = field(float, shape=(SENSORS,))
    dilate_scale: qd.Tensor = field(float, shape=(SENSORS,))
    shear_scale: qd.Tensor = field(float, shape=(SENSORS,))
    normal_exponent: qd.Tensor = field(float, shape=(SENSORS,))
    compressibility: qd.Tensor = field(float, shape=(SENSORS,))
    dilation_reg: qd.Tensor = field(float, shape=(SENSORS,))


class ElastomerScratch(Data, kind=DataKind.SCRATCH):
    """Per-step elastomer probe contact depths and compact active surface-point indices."""

    probes_depth: qd.Tensor = field(float, shape=(PROBES, ENVS))
    active_pc_idx: qd.Tensor = field(int, shape=(PC_POINTS, ENVS))
    sensors_n_active_pc: qd.Tensor = field(int, shape=(SENSORS, ENVS))


@qd.data_oriented
class ProximityPoints:
    """The visitor of the points of a tree within the radius of a taxel, accumulating its pressure per radius.

    The query is the taxel in the frame of the tree and its radii (see Query), the query index being the taxel. It
    reads the tracked points (see PointCloudPoints), and accumulates the pressure of each taxel in each environment and
    its moment, from which the velocity terms, linear in the offsets of the points, follow per tree (see
    ProximitySums).
    """

    is_instance_level = False

    def __init__(self, points: PointCloudPoints, sums: ProximitySums, EPS: qd.Tensor) -> None:
        self.points = points
        self.sums = sums
        self.EPS = EPS
        # The taxel in the frame of the tree, then its ground-truth and measured radii
        self.Query = qd.types.struct(probe=qd.types.vector(3, gs.qd_float), radii=qd.types.vector(2, gs.qd_float))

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
        if self.points.is_active[i_elem, i_b]:
            radii = query.radii
            offset_link = self.points.pos_link[i_elem] - query.probe
            dist = offset_link.norm()
            if dist < qd.max(radii[0], radii[1]) and dist > self.EPS[None]:
                pressure = self.sums.pressure[i_query, i_b]
                moment = self.sums.moment[i_query, i_b]
                for i_r in qd.static(range(2)):
                    point_pressure = radii[i_r] - dist
                    if point_pressure > 0.0:
                        pressure[i_r] = pressure[i_r] + point_pressure
                        moment[i_r, :] = moment[i_r, :] + point_pressure * offset_link
                self.sums.pressure[i_query, i_b] = pressure
                self.sums.moment[i_query, i_b] = moment
        return bound


# Fastcache stays off for a kernel taking a visitor or a target (see RaycastTarget)
@qd.kernel
def _kernel_point_cloud_proximity_taxel_bvh(
    i_slot: int,
    rng_seed: int,
    rng_step: qd.Tensor,
    taxel_state: TaxelState,
    dyn_state: DynState,
    attachment_info: SensorAttachmentInfo,
    probes_info: ProbesInfo,
    proximity_info: ProximityTaxelInfo,
    bvh: SensorTrees,
    proximity_query: qd.template(),
    eps: float,
):
    total_n_probes = probes_info.positions.shape[0]
    B = taxel_state.ground_truth_timeline.force.shape[2]

    for i_p, i_b in qd.ndrange(total_n_probes, B, axes=qd.static(eoa(taxel_state.ground_truth_timeline.force))):
        i_s = probes_info.probes_sensor_idx[i_p]
        i_l_sensor = attachment_info.links_idx[i_s]
        sensor_pos, sensor_quat = func_sensor_link_pose(i_l_sensor, i_b, dyn_state.links)

        stiffness_i = proximity_info.stiffness[i_s]
        shear_coupling_i = proximity_info.shear_coupling[i_s]
        twist_scalar_i = proximity_info.twist_scalar[i_s]
        dens = proximity_info.density_scale[i_s, i_b]

        probe_pos_local = probes_info.positions[i_p]
        probe_pos = gu.qd_transform_by_trans_quat(probe_pos_local, sensor_pos, sensor_quat)
        v_tax, sensor_ang = func_sensor_link_vel(i_l_sensor, i_b, probe_pos, dyn_state.links)

        normal_local = probes_info.normals[i_p]
        normal_world = gu.qd_transform_by_quat(normal_local, sensor_quat)
        normal_norm = normal_world.norm() + eps
        normal = normal_world / normal_norm

        radius_gt = probes_info.radii[i_p]
        radius_m = func_noised_probe_radius(
            i_p, i_b, radius_gt, probes_info.radii_noise[i_p], rng_seed, rng_step[i_b], eps
        )

        pressure_sum = qd.Vector.zero(gs.qd_float, 2)
        omega_w = qd.Vector.zero(gs.qd_float, 2)
        pressure_vel_sum = qd.Matrix.zero(gs.qd_float, 2, 3)
        for i_tree in range(bvh.sensors_tree_start[i_s], bvh.sensors_tree_start[i_s] + bvh.sensors_n_trees[i_s]):
            i_l_track = bvh.trees_link_idx[i_tree]
            track_pos = dyn_state.links.pos[i_l_track, i_b]
            track_quat = dyn_state.links.quat[i_l_track, i_b]
            track_ang = dyn_state.links.cd_ang[i_l_track, i_b]
            # The tree lives in the frame of its tracked link
            probe_pos_track = gu.qd_inv_transform_by_trans_quat(probe_pos, track_pos, track_quat)
            proximity_query.sums.pressure[i_p, i_b] = qd.Vector.zero(gs.qd_float, 2)
            proximity_query.sums.moment[i_p, i_b] = qd.Matrix.zero(gs.qd_float, 2, 3)
            i_node_root = bvh.trees.trees_root_idx[i_tree]
            leaf_offset = bvh.trees.trees_leaf_offset[i_tree]
            func_bvh_traverse(
                i_b,
                i_p,
                i_node_root,
                leaf_offset,
                leaf_base=0,
                query=proximity_query.Query(probe=probe_pos_track, radii=qd.Vector([radius_gt, radius_m])),
                bound=qd.max(radius_gt, radius_m) ** 2,
                tree=bvh.trees.tree,
                visitor=proximity_query,
            )
            # The relative velocity of a point is affine in its offset d from the taxel in the frame of the tree,
            # v_rel = v_rel0 + track_ang x (R d), so the sums of the pressure P and of P d give the sum of P v_rel. The
            # spin rate of the tracked link about the normal is common to the points of the tree.
            v_rel0 = (
                dyn_state.links.cd_vel[i_l_track, i_b]
                + track_ang.cross(probe_pos - dyn_state.links.root_COM[i_l_track, i_b])
                - v_tax
            )
            omega_c = (track_ang - sensor_ang).dot(normal)
            pressure = proximity_query.sums.pressure[i_p, i_b]
            moment = proximity_query.sums.moment[i_p, i_b]
            for i_r in qd.static(range(2)):
                moment_world = gu.qd_transform_by_quat(moment[i_r, :], track_quat)
                pressure_vel_rel = pressure[i_r] * v_rel0 + track_ang.cross(moment_world)
                pressure_vel_t = pressure_vel_rel - normal * pressure_vel_rel.dot(normal)
                pressure_sum[i_r] = pressure_sum[i_r] + pressure[i_r]
                omega_w[i_r] = omega_w[i_r] + pressure[i_r] * omega_c
                pressure_vel_sum[i_r, :] = pressure_vel_sum[i_r, :] + pressure_vel_t

        # Both radii see the same spring and shear law. Gain scales the measured force, but cancels
        # from the penetration-weighted average spin that gives the twisting moment.
        lever_world = probe_pos - sensor_pos
        probe_gain = probes_info.gains[i_p, i_b]
        is_measured_equal_gt = radius_m == radius_gt and probe_gain == 1.0
        for i_r in range(1 if is_measured_equal_gt else 2):
            omega_n = 0.0
            if pressure_sum[i_r] > eps:
                omega_n = omega_w[i_r] / pressure_sum[i_r]
            gain = 1.0 if i_r == 0 else probe_gain
            force_world = stiffness_i * dens * (pressure_sum[i_r] * gain) * normal
            if shear_coupling_i > eps:
                force_world = force_world + shear_coupling_i * dens * (pressure_vel_sum[i_r, :] * gain)
            torque_world = lever_world.cross(force_world) - normal * (twist_scalar_i * omega_n)
            force = gu.qd_inv_transform_by_quat(force_world, sensor_quat)
            torque = gu.qd_inv_transform_by_quat(torque_world, sensor_quat)
            if i_r == 0:
                taxel_state.ground_truth_timeline.force[i_slot, i_p, i_b] = force
                taxel_state.ground_truth_timeline.torque[i_slot, i_p, i_b] = torque
            if i_r == 1 or is_measured_equal_gt:
                taxel_state.measured_timeline.force[i_slot, i_p, i_b] = force
                taxel_state.measured_timeline.torque[i_slot, i_p, i_b] = torque


class PointCloudTactileArrayMixin:
    """Array mixin for point-cloud-tracked tactile sensors (merged tracked point clouds + BVH)."""

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        idx_list: list[torch.Tensor] = []
        pos_list: list[torch.Tensor] = []
        active_list: list[torch.Tensor] = []
        sensor_pc_start: list[int] = []
        sensor_pc_n: list[int] = []
        self.pc_bvh = PointCloudBVH()
        pc_start_row = 0

        for sensor in self._sensors:
            tracked_links_idx = _resolve_link_selectors(self.solver, sensor.entity, sensor.options.track_link_idx)
            idx_cat, pos_cat, active_cat = _sample_track_links_point_cloud_tensors(
                self.solver,
                tracked_links_idx,
                sensor.options.n_sample_points,
                sensor.options.use_visual_mesh,
            )
            idx_list.append(idx_cat)
            pos_list.append(pos_cat)
            active_list.append(active_cat)
            n_pc = pos_cat.shape[0]
            sensor_pc_start.append(pc_start_row)
            sensor_pc_n.append(n_pc)
            pc_start_row += n_pc
            # BVH leaves follow the concatenated point rows in the same order
            self.pc_bvh.append_sensor(idx_cat, pos_cat)

        self.pc_link_idx = torch.cat(idx_list, dim=0)
        self.pc_pos_link = torch.cat(pos_list, dim=0)
        self.pc_active_envs_mask = torch.cat(active_list, dim=0)
        self._sensor_pc_start_list = sensor_pc_start
        self._sensor_pc_n_list = sensor_pc_n

        self.pc_bvh.build()
        n_points, B = self.pc_active_envs_mask.shape
        self.points = PointCloudPoints(sizes=dict(pc_points=n_points, envs=B))
        self.points.pos_link.from_numpy(tensor_to_array(self.pc_pos_link))
        self.points.is_active.from_numpy(tensor_to_array(self.pc_active_envs_mask))

    def _update_probes_markers(
        self,
        markers: tuple[Shape, ...],
        envs_idx: torch.Tensor | None,
        is_contact: torch.Tensor | None,
        invalidated_by: dict[TrackableMixin, tuple[StateChange, ...]],
    ) -> tuple[Points, ...]:
        # The points of the point cloud of the tracked links follow the markers of the probes
        if markers:
            n_probe_markers = self._debug_n_probe_markers
            probes_markers = super()._update_probes_markers(
                markers[:n_probe_markers], envs_idx, is_contact, invalidated_by
            )
            pc_markers = markers[n_probe_markers:]
        else:
            probes_markers = super()._update_probes_markers((), envs_idx, is_contact, invalidated_by)
            self._debug_n_probe_markers = len(probes_markers)
            pc_links_list: list[torch.Tensor] = []
            pc_pos_list: list[torch.Tensor] = []
            pc_active_list: list[torch.Tensor] = []
            groups_by_radius: dict[float, list[slice]] = {}
            pc_colors: list[tuple[float, float, float, float]] = []
            pc_start_debug = 0
            for i_s in self._debug_sensors_idx:
                pc_start = self._sensor_pc_start_list[i_s]
                n_pc = self._sensor_pc_n_list[i_s]
                pc_slice = slice(pc_start, pc_start + n_pc)
                pc_links_list.append(self.pc_link_idx[pc_slice])
                pc_pos_list.append(self.pc_pos_link[pc_slice])
                pc_active_list.append(self.pc_active_envs_mask[pc_slice].T)
                options = self._sensors[i_s].options
                groups_by_radius.setdefault(options.debug_point_cloud_radius, []).append(
                    slice(pc_start_debug, pc_start_debug + n_pc)
                )
                pc_colors.extend([options.debug_point_cloud_color] * n_pc)
                pc_start_debug += n_pc
            all_pc_links = torch.cat(pc_links_list, dim=0)
            self._debug_pc_links_idx, self._debug_pc_links_rank = torch.unique(all_pc_links, return_inverse=True)
            self._debug_pc_pos_local = torch.cat(pc_pos_list, dim=0)
            pc_is_active = torch.cat(pc_active_list, dim=1).to(dtype=torch.bool)
            pc_color = _uniform_or_tensor(pc_colors)
            pc_invalidated_by = {self.solver: (StateChange.GEOMETRY,), self: (StateChange.MODEL,)}
            pc_pos_buf = torch.zeros((*pc_is_active.shape, 3), dtype=gs.tc_float, device=gs.device)
            built_pc: list[Points] = []
            for radius, group_slices in groups_by_radius.items():
                group_mask = torch.zeros(pc_start_debug, dtype=torch.bool, device=gs.device)
                for sl in group_slices:
                    group_mask[sl] = True
                built_pc.append(
                    Points(
                        pc_pos_buf,
                        radius,
                        pc_color,
                        is_active=(pc_is_active & group_mask).to(dtype=gs.tc_bool),
                        invalidated_by=pc_invalidated_by,
                    )
                )
            pc_markers = tuple(built_pc)

        if self._debug_pc_pos_local.shape[0] > 0:
            env_sel = slice(None) if envs_idx is None else envs_idx
            links_pos = self.solver.get_links_pos(self._debug_pc_links_idx, envs_idx)
            links_quat = self.solver.get_links_quat(self._debug_pc_links_idx, envs_idx)
            pc_pos = pc_markers[0].pos
            pc_pos[env_sel] = gu.transform_by_trans_quat(
                self._debug_pc_pos_local,
                links_pos[..., self._debug_pc_links_rank, :],
                links_quat[..., self._debug_pc_links_rank, :],
            )
        return (*probes_markers, *pc_markers)


class ProximityTaxelReturnType(NamedTuple):
    """Per-taxel estimates in link-local frame."""

    force: torch.Tensor
    torque: torch.Tensor


class ProximityTaxelSensorArray(
    TaxelSensorArrayMixin,
    PointCloudTactileArrayMixin,
    ProbesWithNormalSensorArrayMixin,
    RigidSensorArrayMixin,
    SimpleSensorArray[ProximityTaxelOptions, ProximityTaxelReturnType],
):
    """Array of spherical point-cloud taxels: per-taxel force and torque in link-local frame vs tracked meshes."""

    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        self.proximity_info = ProximityTaxelInfo(sizes={"sensors": self.n_sensors, "envs": self.n_envs_})
        stiffness = np.array([sensor.options.stiffness for sensor in self._sensors], dtype=gs.np_float)
        shear_coupling = np.array([sensor.options.shear_coupling for sensor in self._sensors], dtype=gs.np_float)
        twist_scalar = np.array([sensor.options.twist_scalar for sensor in self._sensors], dtype=gs.np_float)
        self.proximity_info.stiffness.from_numpy(stiffness)
        self.proximity_info.shear_coupling.from_numpy(shear_coupling)
        self.proximity_info.twist_scalar.from_numpy(twist_scalar)
        density_rows: list[torch.Tensor] = []
        for i_s, sensor in enumerate(self._sensors):
            pc_start = self._sensor_pc_start_list[i_s]
            pc_end = pc_start + self._sensor_pc_n_list[i_s]
            active_count = self.pc_active_envs_mask[pc_start:pc_end].sum(dim=0).clamp_min(1).to(dtype=gs.tc_float)
            density_rows.append(sensor.options.density_scalar / active_count)
        qd_from_torch(self.proximity_info.density_scale, torch.stack(density_rows, dim=0))
        sums = ProximitySums(sizes=dict(taxels=self.total_n_probes, envs=self.n_envs_))
        self.proximity_query = ProximityPoints(self.points, sums, self.solver.rigid_info.EPS)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "proximity_info")

    def _get_field_specs(self, sensor: Sensor) -> ProximityTaxelReturnType:
        spec = FieldSpec((*sensor._probe_layout_shape, 3), elem_ndim=1)
        return ProximityTaxelReturnType(force=spec, torque=spec)

    def _update_current_timestep_data(
        self, ground_truth_slot_0: ProximityTaxelReturnType, measured_slot_0: ProximityTaxelReturnType
    ) -> None:
        i_slot = self._tl_cursor.idx
        _kernel_point_cloud_proximity_taxel_bvh(
            i_slot,
            self._rng_seed,
            self._step_counters.rng_step,
            self.taxel_state,
            self.solver.dyn_state,
            self.attachment_info,
            self.probes_info,
            self.proximity_info,
            self.pc_bvh.sensor_trees,
            self.proximity_query,
            eps=gs.EPS,
        )
        self._read_probe_timelines(ground_truth_slot_0, measured_slot_0)


class ProximityTaxelSensor(
    SpatialCrosstalkSensorMixin,
    ProbesWithNormalSensorMixin,
    RigidSensorMixin,
    SimpleSensor[ProximityTaxelOptions, ProximityTaxelSensorArray],
):
    """Spherical point-cloud taxels: per-taxel force and torque in link-local frame vs tracked meshes."""


@qd.func
def _func_elastomer_min_sdf_over_active_geoms(
    i_b: int,
    i_g_start: int,
    n_geoms: int,
    point_world: qd.types.vector(3),
    geoms_idx: qd.Tensor,
    geoms_is_active: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    sdf_info: SDFInfo,
) -> float:
    sd_min = float(1.0e6)
    i_g_end = i_g_start + n_geoms
    for i_g_ in range(i_g_start, i_g_end):
        if geoms_is_active[i_g_, i_b]:
            i_g = geoms_idx[i_g_]
            # AABB pre-cull: the geom is fully contained in its world AABB, so a point strictly outside
            # the AABB has sdf > 0 and can't be the min when any other geom contains the point. If no
            # geom contains the point, sd_min stays at 1.0e6 -- callers map that to depth=0 and the
            # surface-state "exit" branch (sdf > sdf_exit), both correct.
            amin = dyn_state.geoms.aabb_min[i_g, i_b]
            amax = dyn_state.geoms.aabb_max[i_g, i_b]
            if (
                point_world[0] >= amin[0]
                and point_world[0] <= amax[0]
                and point_world[1] >= amin[1]
                and point_world[1] <= amax[1]
                and point_world[2] >= amin[2]
                and point_world[2] <= amax[2]
            ):
                sd = sdf.func_world(i_g, i_b, point_world, dyn_state.geoms, dyn_info.geoms, sdf_info)
                if sd < sd_min:
                    sd_min = sd
    return sd_min


@qd.func
def _func_elastomer_tangent(vec: qd.types.vector(3), normal: qd.types.vector(3)) -> qd.types.vector(3):
    return vec - normal * vec.dot(normal)


@qd.func
def _func_elastomer_update_surface_anchor(
    i_b: int,
    i_o: int,
    sd: float,
    point_sensor: qd.types.vector(3),
    sd_enter: float,
    sd_exit: float,
    surface: SurfaceState,
):
    if sd > sd_exit:
        surface.is_anchored[i_o, i_b] = False
        surface.anchor_pos_sensor[i_o, i_b] = qd.Vector.zero(gs.qd_float, 3)
    elif (not surface.is_anchored[i_o, i_b]) and sd < -sd_enter:
        surface.is_anchored[i_o, i_b] = True
        surface.anchor_pos_sensor[i_o, i_b] = point_sensor


@qd.func
def _func_elastomer_direct_dilate_contribution(
    source_pos: qd.types.vector(3),
    target_pos: qd.types.vector(3),
    target_normal: qd.types.vector(3),
    depth: float,
    lam: float,
    scale: float,
    normal_exponent: float,
    compressibility: float,
    eps: float,
) -> qd.types.vector(3):
    """
    Single tracked-point dilation contribution: tangential spreading is linear in penetration depth, while the
    out-of-plane bulge follows a ``depth ** normal_exponent`` power law (mirrors the FFT path's H / H**normal_exponent
    channel split).

    The normal bulge always keeps the Gaussian falloff; the in-plane term is set by ``compressibility`` (1 = local
    Gaussian first-moment, 0 = incompressible ``r_hat/r``, in-between = peak-normalized blend).
    """
    planar_diff = _func_elastomer_tangent(target_pos - source_pos, target_normal)
    r_sq = planar_diff.dot(planar_diff)
    gaussian = qd.exp(-lam * r_sq)
    normal_bulge = target_normal * qd.pow(depth, normal_exponent) * gaussian
    w = depth * gaussian  # compressibility >= 1: pure local Gaussian
    if compressibility < 1.0:
        r_sq_inv = gs.qd_float(1.0) / (r_sq + eps**2)
        if compressibility <= 0.0:  # pure incompressible r_hat / r
            w = depth * r_sq_inv
        else:  # blend, each kernel peak-normalized (see the FFT builder for the closed-form peaks)
            # math.exp(-0.5) == 1/sqrt(e) is the peak of r*exp(-lambda r^2); read it inline rather than from a
            # module constant so the fastcache purity check stays happy (the math module is an allowed capture).
            norm_gaussian = gs.qd_float(qd.static(math.exp(-0.5))) / qd.sqrt(gs.qd_float(2.0) * lam)
            norm_inv = gs.qd_float(1.0) / (gs.qd_float(2.0) * eps)
            w = depth * (
                compressibility * gaussian / norm_gaussian + (gs.qd_float(1.0) - compressibility) * r_sq_inv / norm_inv
            )
    return (planar_diff * w + normal_bulge) * scale


@qd.func
def _func_elastomer_direct_shear_contribution(
    point_sensor: qd.types.vector(3),
    entry_sensor: qd.types.vector(3),
    probe_pos: qd.types.vector(3),
    probe_normal: qd.types.vector(3),
    depth: float,
    lam: float,
    scale: float,
    eps: float,
) -> qd.types.vector(3):
    shear_disp = point_sensor - entry_sensor
    shear_tangent = _func_elastomer_tangent(shear_disp, probe_normal)
    contribution = qd.Vector.zero(gs.qd_float, 3)
    if shear_tangent.dot(shear_tangent) > eps**2:
        diff = probe_pos - point_sensor
        planar_diff = _func_elastomer_tangent(diff, probe_normal)
        contribution = shear_tangent * (depth * qd.exp(-lam * planar_diff.dot(planar_diff)) * scale)
    return contribution


def _collect_collision_geom_idx(solver, links_idx: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    geom_idx: list[int] = []
    active_masks: list[torch.Tensor] = []
    for link_idx in links_idx:
        if not 0 <= link_idx < len(solver.links):
            gs.raise_exception(f"ElastomerTaxel track_link_idx contains invalid global link index {link_idx}.")
        link = solver.links[link_idx]
        for geom in link.geoms:
            geom_idx.append(geom.idx)
            active_masks.append(_active_envs_mask_tensor(geom, solver.n_envs_))
    if not geom_idx:
        gs.raise_exception("ElastomerTaxel tracked links must have collision geometry for SDF queries.")
    return torch.tensor(geom_idx, dtype=gs.tc_int, device=gs.device), torch.stack(active_masks, dim=0)


# Clamp bounds for q = |k| * h in _bonded_layer_transfer, chosen where S(q) is already flat.
_LAYER_Q_MIN: Final[float] = 1e-3
_LAYER_Q_MAX: Final[float] = 30.0


def _bonded_layer_transfer(q: torch.Tensor, q_min: float = _LAYER_Q_MIN, q_max: float = _LAYER_Q_MAX) -> torch.Tensor:
    """In-plane transfer ``S(q)`` of an incompressible elastic layer of thickness ``h`` bonded to a rigid base,
    with a shear-free top surface of prescribed normal displacement. For dimensionless wavenumber ``q = |k| * h``,
    the tangential surface displacement spectrum is ``-i * k_hat * S(q) * H_hat`` from the height spectrum ``H_hat``.

    ``S(q) = 2 q^2 / (sinh(2q) - 2q)`` is the exact per-mode solution: it grows as ``1.5/q`` for small ``q``
    (thin-layer squeeze flow, the free-space ``1/r``), peaks near ``q ~ 1``, and decays to ``0`` for large ``q``
    (incompressible half-space limit). ``q`` is clamped to where ``S`` is already flat.
    """
    q = q.clamp(min=q_min, max=q_max)
    two_q = 2.0 * q
    two_q_sq = two_q**2
    # sinh(2q) - 2q cancels for small q: sum its Taylor series (2q)^(2n+1)/(2n+1)! by recurrence, direct otherwise.
    term = two_q * two_q_sq / 6.0  # first term, (2q)^3 / 3!
    series = term
    for n in range(2, 6):  # n_terms = 5, float32-accurate at the direct-form crossover
        term = term * two_q_sq / ((2 * n) * (2 * n + 1))
        series = series + term
    denom = torch.where(two_q < 1.0, series, torch.sinh(two_q) - two_q)
    return 2.0 * q**2 / denom


def _precompute_hydroshear_dilate_kernel_fft(
    lambda_d: float,
    grid_spacing: tuple[float, float],
    fft_n: tuple[int, int],
    device: torch.device,
    dtype: torch.dtype,
    eps: float,
    compressibility: float = 1.0,
    dilation_reg: float = 0.0,
    elastomer_thickness: float = 0.0,
) -> torch.Tensor:
    """Real FFT of the 3-plane HydroShear dilation kernel ``(Ku, Kv, Kn)``.

    ``fft_n`` is ``(fft_ny, fft_nx)`` row-major: axis 0 spans the tangent_v direction, axis 1 the tangent_u
    direction. ``grid_spacing`` is ``(spacing_u, spacing_v)``. The output is a complex
    ``(3, fft_ny, fft_nx // 2 + 1)`` half-spectrum ready to multiply against ``rfft2(field)``.

    The in-plane planes ``(Ku, Kv)`` blend a local and a global kernel by ``compressibility`` (1 = local only,
    0 = global only, each peak-normalized in between). Local: the first-moment Gaussian
    ``offset * exp(-lambda_d r^2)``. Global: with ``elastomer_thickness`` set, the exact bonded incompressible
    layer transfer ``-i k_hat S(|k| h)`` (see ``_bonded_layer_transfer``), built directly in k-space; otherwise the
    free-space ``offset / (r^2 + eps^2)`` (gradient of the 2D inverse-Laplacian, ``~1/r``). The normal plane
    ``Kn`` is always the Gaussian bulge.
    """
    iv = torch.arange(fft_n[0], dtype=dtype, device=device)
    iu = torch.arange(fft_n[1], dtype=dtype, device=device)
    vv, uu = torch.meshgrid(
        (iv - fft_n[0] // 2) * grid_spacing[1], (iu - fft_n[1] // 2) * grid_spacing[0], indexing="ij"
    )
    r2 = uu**2 + vv**2
    g = torch.exp(torch.tensor(-lambda_d, dtype=dtype, device=device) * r2)
    if compressibility >= 1.0:
        k = torch.stack((uu * g, vv * g, g), dim=0)
        return rfftn(torch.fft.ifftshift(k, dim=(-2, -1)), ndim=2)

    if elastomer_thickness > 0.0:
        kv1 = 2.0 * math.pi * torch.fft.fftfreq(fft_n[0], d=grid_spacing[1], dtype=dtype, device=device)
        ku1 = 2.0 * math.pi * torch.fft.rfftfreq(fft_n[1], d=grid_spacing[0], dtype=dtype, device=device)
        kvv, kuu = torch.meshgrid(kv1, ku1, indexing="ij")
        kmag = torch.sqrt(kvv**2 + kuu**2)
        s_tf = torch.where(kmag > 0.0, _bonded_layer_transfer(kmag * elastomer_thickness), torch.zeros_like(kmag))
        kmag_safe = kmag.clamp(min=eps)
        gu_hat = (-1j) * (kuu / kmag_safe) * s_tf
        gv_hat = (-1j) * (kvv / kmag_safe) * s_tf
        # Peak of the real-space kernel magnitude, for the blend normalization below.
        norm_i = float(
            torch.sqrt(torch.fft.irfft2(gu_hat, s=fft_n) ** 2 + torch.fft.irfft2(gv_hat, s=fft_n) ** 2).max()
        )
        cdtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        gu_hat = gu_hat.to(cdtype)
        gv_hat = gv_hat.to(cdtype)
    else:
        eps_reg = dilation_reg if dilation_reg > 0.0 else 0.5 * (grid_spacing[0] + grid_spacing[1])
        inv = 1.0 / (r2 + eps_reg**2)
        sp = rfftn(torch.fft.ifftshift(torch.stack((uu * inv, vv * inv), dim=0), dim=(-2, -1)), ndim=2)
        gu_hat, gv_hat = sp[0], sp[1]
        norm_i = 1.0 / (2.0 * eps_reg)  # peak of r/(r^2+eps^2) at r=eps_reg

    kn_hat = rfftn(torch.fft.ifftshift(g, dim=(-2, -1)), ndim=2)
    if compressibility <= 0.0:
        ku_hat, kv_hat = gu_hat, gv_hat
    else:
        loc = rfftn(torch.fft.ifftshift(torch.stack((uu * g, vv * g), dim=0), dim=(-2, -1)), ndim=2)
        norm_g = math.exp(-0.5) / math.sqrt(2.0 * lambda_d)  # 1/sqrt(e) is the peak of r*exp(-lambda_d r^2)
        c = compressibility
        ku_hat = c * loc[0] / norm_g + (1.0 - c) * gu_hat / norm_i
        kv_hat = c * loc[1] / norm_g + (1.0 - c) * gv_hat / norm_i
    return torch.stack((ku_hat, kv_hat, kn_hat), dim=0)


@qd.func
def _func_elastomer_dilate_accumulate(
    i_slot: int,
    i_p: int,
    i_b: int,
    elastomer_state: ElastomerState,
    elastomer_scratch: ElastomerScratch,
    probes_info: ProbesInfo,
    elastomer_info: ElastomerInfo,
):
    """Accumulate direct non-grid elastomer dilation (or zero for grid-FFT probes) into one ring slot."""
    i_s = probes_info.probes_sensor_idx[i_p]
    disp = qd.Vector.zero(gs.qd_float, 3)
    if not elastomer_info.sensors_is_grid_fft[i_s] and probes_info.radii[i_p] > gs.qd_float(0.0):
        n_probes = probes_info.sensors_n_probes[i_s]
        i_p_start = probes_info.sensors_probe_start[i_s]
        lam = elastomer_info.lambda_d[i_s]
        scale = elastomer_info.dilate_scale[i_s]
        normal_exponent_i = elastomer_info.normal_exponent[i_s]
        compressibility_i = elastomer_info.compressibility[i_s]
        dilation_reg_i = elastomer_info.dilation_reg[i_s]
        target_local = probes_info.positions[i_p]
        target_normal = probes_info.normals[i_p]
        for j_p_ in range(n_probes):
            j_p = i_p_start + j_p_
            src_depth = elastomer_scratch.probes_depth[j_p, i_b]
            if src_depth > gs.qd_float(0.0):
                disp = disp + _func_elastomer_direct_dilate_contribution(
                    probes_info.positions[j_p],
                    target_local,
                    target_normal,
                    src_depth,
                    lam,
                    scale,
                    normal_exponent_i,
                    compressibility_i,
                    dilation_reg_i,
                )
    elastomer_state.ground_truth_timeline[i_slot, i_p, i_b] = disp


# Fastcache stays off for a kernel taking a visitor or a target (see RaycastTarget)
@qd.kernel
def _kernel_elastomer_dilate_bvh(
    i_slot: int,
    elastomer_state: ElastomerState,
    elastomer_scratch: ElastomerScratch,
    dyn_state: DynState,
    attachment_info: SensorAttachmentInfo,
    probes_info: ProbesInfo,
    elastomer_info: ElastomerInfo,
    closest_query: qd.template(),
    query_dist_max: float,
):
    """Per-probe BVH contact depth + non-grid dilation accumulation in one launch."""
    total_n_probes = probes_info.positions.shape[0]
    B = elastomer_scratch.probes_depth.shape[1]

    for i_p, i_b in qd.ndrange(total_n_probes, B, axes=qd.static(eoa(elastomer_scratch.probes_depth))):
        depth = gs.qd_float(0.0)
        if probes_info.radii[i_p] > gs.qd_float(0.0):
            i_s = probes_info.probes_sensor_idx[i_p]
            i_l_sensor = attachment_info.links_idx[i_s]
            link_pos = dyn_state.links.pos[i_l_sensor, i_b]
            link_quat = dyn_state.links.quat[i_l_sensor, i_b]
            probe_pos = link_pos + gu.qd_transform_by_quat(probes_info.positions[i_p], link_quat)
            sd, _i_g_closest, _normal_closest = closest_query.func_closest(i_b, i_p, probe_pos, query_dist_max)
            depth = qd.max(gs.qd_float(0.0), -sd)
        elastomer_scratch.probes_depth[i_p, i_b] = depth

    for i_p, i_b in qd.ndrange(total_n_probes, B, axes=qd.static(eoa(elastomer_state.ground_truth_timeline))):
        _func_elastomer_dilate_accumulate(
            i_slot, i_p, i_b, elastomer_state, elastomer_scratch, probes_info, elastomer_info
        )


@qd.kernel(fastcache=True)
def _kernel_elastomer_dilate(
    i_slot: int,
    elastomer_state: ElastomerState,
    elastomer_scratch: ElastomerScratch,
    dyn_state: DynState,
    dyn_info: DynInfo,
    sdf_info: SDFInfo,
    attachment_info: SensorAttachmentInfo,
    probes_info: ProbesInfo,
    elastomer_info: ElastomerInfo,
):
    """Per-probe SDF contact depth + non-grid dilation accumulation in one launch."""
    total_n_probes = probes_info.positions.shape[0]
    B = elastomer_scratch.probes_depth.shape[1]

    for i_p, i_b in qd.ndrange(total_n_probes, B, axes=qd.static(eoa(elastomer_scratch.probes_depth))):
        depth = gs.qd_float(0.0)
        if probes_info.radii[i_p] > gs.qd_float(0.0):
            i_s = probes_info.probes_sensor_idx[i_p]
            i_l_sensor = attachment_info.links_idx[i_s]
            link_pos = dyn_state.links.pos[i_l_sensor, i_b]
            link_quat = dyn_state.links.quat[i_l_sensor, i_b]
            probe_pos = link_pos + gu.qd_transform_by_quat(probes_info.positions[i_p], link_quat)
            sd_min = _func_elastomer_min_sdf_over_active_geoms(
                i_b,
                elastomer_info.sensors_track_geom_start[i_s],
                elastomer_info.sensors_n_track_geoms[i_s],
                probe_pos,
                elastomer_info.track_geoms_idx,
                elastomer_info.track_geoms_is_active,
                dyn_state,
                dyn_info,
                sdf_info,
            )
            depth = qd.max(gs.qd_float(0.0), -sd_min)
        elastomer_scratch.probes_depth[i_p, i_b] = depth

    for i_p, i_b in qd.ndrange(total_n_probes, B, axes=qd.static(eoa(elastomer_state.ground_truth_timeline))):
        _func_elastomer_dilate_accumulate(
            i_slot, i_p, i_b, elastomer_state, elastomer_scratch, probes_info, elastomer_info
        )


@qd.data_oriented
class SurfacePoints:
    """The visitor of the active points of a tree inside a box, writing their surface state from their signed distance
    to the elastomer geoms of their sensor.

    The query is the box of the points in the frame of the tree with the poses and the search radius the visits need
    (see Query), the query index being the sensor. It reads the tracked points (see PointCloudPoints) and the elastomer
    geoms of each sensor (see ElastomerGeoms), and writes the state of the points it visits (see SurfaceState). The
    signed distance comes from the closest triangle of the elastomer geoms with `closest_query`, and from their signed
    distance fields otherwise.
    """

    is_instance_level = False

    def __init__(
        self,
        points: PointCloudPoints,
        elastomer_geoms: ElastomerGeoms,
        surface: SurfaceState,
        dyn_state: DynState,
        dyn_info: DynInfo,
        sdf_info: SDFInfo | None,
        closest_query: ClosestQuery | None,
    ) -> None:
        self.points = points
        self.elastomer_geoms = elastomer_geoms
        self.surface = surface
        self.dyn_state = dyn_state
        self.dyn_info = dyn_info
        self.sdf_info = sdf_info
        self.closest_query = closest_query
        self.is_raycast = closest_query is not None
        # The box in the frame of the tree, the poses in the world of the tracked link of the tree and of the link of
        # the sensor, and the radius of the closest-point search
        self.Query = qd.types.struct(
            aabb_min=qd.types.vector(3, gs.qd_float),
            aabb_max=qd.types.vector(3, gs.qd_float),
            track_pos=qd.types.vector(3, gs.qd_float),
            track_quat=qd.types.vector(4, gs.qd_float),
            sensor_pos=qd.types.vector(3, gs.qd_float),
            sensor_quat=qd.types.vector(4, gs.qd_float),
            radius=gs.qd_float,
        )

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
        return func_aabb_intersects_aabb(node_min, node_max, query.aabb_min, query.aabb_max)

    @qd.func
    def func_visit_leaf(self, i_b: int, i_query: int, i_inst: int, i_elem: int, query, bound: float) -> float:
        if self.points.is_active[i_elem, i_b]:
            self.surface.is_candidate[i_elem, i_b] = True
            point_world = gu.qd_transform_by_trans_quat(self.points.pos_link[i_elem], query.track_pos, query.track_quat)
            point_sensor = gu.qd_inv_transform_by_trans_quat(point_world, query.sensor_pos, query.sensor_quat)
            self.surface.pos_sensor[i_elem, i_b] = point_sensor
            sd_min = gs.qd_float(0.0)
            if qd.static(self.is_raycast):
                sd_min, _i_g_closest, _normal_closest = self.closest_query.func_closest(
                    i_b, i_elem, point_world, radius=query.radius
                )
            else:
                sd_min = _func_elastomer_min_sdf_over_active_geoms(
                    i_b,
                    self.elastomer_geoms.sensors_geom_start[i_query],
                    self.elastomer_geoms.sensors_n_geoms[i_query],
                    point_world,
                    self.elastomer_geoms.geoms_idx,
                    self.elastomer_geoms.geoms_is_active,
                    self.dyn_state,
                    self.dyn_info,
                    self.sdf_info,
                )
            self.surface.depth[i_elem, i_b] = qd.max(0.0, -sd_min)
            _func_elastomer_update_surface_anchor(
                i_b,
                i_elem,
                sd_min,
                point_sensor,
                self.elastomer_geoms.sensors_sd_enter[i_query],
                self.elastomer_geoms.sensors_sd_exit[i_query],
                self.surface,
            )
        return bound


# Fastcache stays off for a kernel taking a visitor or a target (see RaycastTarget)
@qd.kernel
def _kernel_elastomer_shear(
    i_slot: int,
    elastomer_state: ElastomerState,
    elastomer_scratch: ElastomerScratch,
    dyn_state: DynState,
    attachment_info: SensorAttachmentInfo,
    probes_info: ProbesInfo,
    elastomer_info: ElastomerInfo,
    bvh: SensorTrees,
    surface_query: qd.template(),
    aabb_margin: float,
    query_dist_max: float,
    eps: float,
):
    """Update surface anchors, compact active anchored points, and accumulate elastomer shear in one launch.

    For each tree, the query AABB is the union of the sensor's active elastomer geom world boxes grown by the release
    threshold plus ``aabb_margin``, then transformed into the tree's tracked-link frame. Any point outside that box
    cannot remain anchored and has its anchor released.
    """
    B = surface_query.surface.is_candidate.shape[1]
    n_sensors = attachment_info.links_idx.shape[0]
    total_n_probes = probes_info.positions.shape[0]

    for i_o, i_b in qd.ndrange(
        surface_query.surface.is_candidate.shape[0], B, axes=qd.static(eoa(surface_query.surface.is_candidate))
    ):
        surface_query.surface.is_candidate[i_o, i_b] = False

    for i_tree, i_b in qd.ndrange(
        elastomer_info.trees_sensor_idx.shape[0], B, axes=qd.static(eoa(surface_query.surface.is_candidate))
    ):
        i_s = elastomer_info.trees_sensor_idx[i_tree]
        world_min = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
        world_max = -world_min
        is_any_active = False
        i_g_start = surface_query.elastomer_geoms.sensors_geom_start[i_s]
        for i_g_ in range(i_g_start, i_g_start + surface_query.elastomer_geoms.sensors_n_geoms[i_s]):
            if surface_query.elastomer_geoms.geoms_is_active[i_g_, i_b]:
                i_g = surface_query.elastomer_geoms.geoms_idx[i_g_]
                world_min = qd.min(world_min, dyn_state.geoms.aabb_min[i_g, i_b])
                world_max = qd.max(world_max, dyn_state.geoms.aabb_max[i_g, i_b])
                is_any_active = True
        if is_any_active:
            query_margin = surface_query.elastomer_geoms.sensors_sd_exit[i_s] + aabb_margin
            i_l_track = bvh.trees_link_idx[i_tree]
            track_pos = dyn_state.links.pos[i_l_track, i_b]
            track_quat = dyn_state.links.quat[i_l_track, i_b]
            track_quat_inv = gu.qd_inv_quat(track_quat)
            query_min, query_max = gu.qd_transform_aabb(
                world_min - query_margin,
                world_max + query_margin,
                trans=-gu.qd_transform_by_quat(track_pos, track_quat_inv),
                quat=track_quat_inv,
            )
            i_l_sensor = attachment_info.links_idx[i_s]
            i_node_root = bvh.trees.trees_root_idx[i_tree]
            leaf_offset = bvh.trees.trees_leaf_offset[i_tree]
            func_bvh_traverse(
                i_b,
                i_s,
                i_node_root,
                leaf_offset,
                leaf_base=0,
                query=surface_query.Query(
                    aabb_min=query_min,
                    aabb_max=query_max,
                    track_pos=track_pos,
                    track_quat=track_quat,
                    sensor_pos=dyn_state.links.pos[i_l_sensor, i_b],
                    sensor_quat=dyn_state.links.quat[i_l_sensor, i_b],
                    radius=query_dist_max,
                ),
                bound=0.0,
                tree=bvh.trees.tree,
                visitor=surface_query,
            )

    # The anchor of a point left out this step is released
    for i_o, i_b in qd.ndrange(
        surface_query.surface.is_candidate.shape[0], B, axes=qd.static(eoa(surface_query.surface.is_anchored))
    ):
        if not surface_query.surface.is_candidate[i_o, i_b]:
            surface_query.surface.is_anchored[i_o, i_b] = False
            surface_query.surface.anchor_pos_sensor[i_o, i_b] = qd.Vector.zero(gs.qd_float, 3)

    # Compact anchored point indices per (sensor, env) so the target-major loop scales with contact density
    for i_s, i_b in qd.ndrange(n_sensors, B, axes=qd.static(eoa(elastomer_scratch.sensors_n_active_pc))):
        n_active = gs.qd_int(0)
        if elastomer_info.shear_scale[i_s] > gs.qd_float(0.0):
            i_o_start = elastomer_info.sensors_pc_start[i_s]
            i_o_end = i_o_start + elastomer_info.sensors_n_pc[i_s]
            for i_o in range(i_o_start, i_o_end):
                if surface_query.surface.is_anchored[i_o, i_b]:
                    elastomer_scratch.active_pc_idx[i_o_start + n_active, i_b] = i_o
                    n_active = n_active + 1
        elastomer_scratch.sensors_n_active_pc[i_s, i_b] = n_active

    # Target-major shear accumulation into slot i_slot of ground_truth_timeline (after dilation)
    for i_p, i_b in qd.ndrange(total_n_probes, B, axes=qd.static(eoa(elastomer_state.ground_truth_timeline))):
        i_s = probes_info.probes_sensor_idx[i_p]
        scale = elastomer_info.shear_scale[i_s]
        if scale > gs.qd_float(0.0) and probes_info.radii[i_p] > gs.qd_float(0.0):
            lam = elastomer_info.lambda_s[i_s]
            i_o_start = elastomer_info.sensors_pc_start[i_s]
            n_active = elastomer_scratch.sensors_n_active_pc[i_s, i_b]

            probe_pos_local = probes_info.positions[i_p]
            probe_normal = probes_info.normals[i_p]

            disp = qd.Vector.zero(gs.qd_float, 3)
            for i_o_ in range(n_active):
                i_o = elastomer_scratch.active_pc_idx[i_o_start + i_o_, i_b]
                depth = surface_query.surface.depth[i_o, i_b]
                if depth > eps:
                    disp = disp + _func_elastomer_direct_shear_contribution(
                        surface_query.surface.pos_sensor[i_o, i_b],
                        surface_query.surface.anchor_pos_sensor[i_o, i_b],
                        probe_pos_local,
                        probe_normal,
                        depth,
                        lam,
                        scale,
                        eps,
                    )

            elastomer_state.ground_truth_timeline[i_slot, i_p, i_b] = (
                elastomer_state.ground_truth_timeline[i_slot, i_p, i_b] + disp
            )


@qd.kernel(fastcache=True)
def _kernel_elastomer_reset_surface(envs_idx: qd.types.ndarray(), surface: SurfaceState):
    for i_o, i_b_ in qd.ndrange(
        surface.is_anchored.shape[0], envs_idx.shape[0], axes=qd.static(eoa(surface.is_anchored))
    ):
        i_b = envs_idx[i_b_]
        surface.is_anchored[i_o, i_b] = False


def _elastomer_taxel_grid_fft_dilate(
    grids: list[_DilationGrid],
    kernels: torch.Tensor,
    buffer: torch.Tensor,
    exponents: torch.Tensor | None,
    probes_depth: torch.Tensor,
    probe_radii: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Convolve the depths of all sensors in one batch, then accumulate displacement in each link frame.

    Each sensor occupies the top-left (ny, nx) of its own depth plane. The padding stays zero after
    allocation. The three filters per grid have shape (3, fft_ny, fft_nx // 2 + 1) in the half spectrum.
    """
    for i, grid in enumerate(grids):
        ny, nx = grid.shape
        buffer[:, i, :ny, :nx].copy_(probes_depth[:, grid.probes].unflatten(1, grid.shape))

    # Tangential displacements are linear in depth. The normal channel uses depth ** normal_exponent
    # and shares the same transform when all exponents are one.
    depth_fft = rfftn(buffer, ndim=2)
    normal_fft = depth_fft if exponents is None else rfftn(buffer.pow(exponents), ndim=2)
    size = buffer.shape[-2:]
    disp_u = torch.fft.irfft2(depth_fft * kernels[:, 0], s=size)
    disp_v = torch.fft.irfft2(depth_fft * kernels[:, 1], s=size)
    disp_n = torch.fft.irfft2(normal_fft * kernels[:, 2], s=size)

    for i, grid in enumerate(grids):
        ny, nx = grid.shape
        tangent_u, tangent_v, normal = grid.basis.unbind()
        displacement = (
            (disp_u[:, i, :ny, :nx, None] * grid.scale) * tangent_u
            + (disp_v[:, i, :ny, :nx, None] * grid.scale) * tangent_v
            + (disp_n[:, i, :ny, :nx, None] * grid.scale) * normal
        )
        # Filler probes are non-sources, but the convolution can still spread displacement into them.
        active = probe_radii[grid.probes] > 0.0
        output[:, grid.probes].addcmul_(displacement.flatten(1, 2), active[:, None])


class ElastomerTaxelSensorArray(
    ViscoelasticHysteresisArrayMixin,
    ContactDepthQueryArrayMixin,
    PointCloudTactileArrayMixin,
    ProbesWithNormalSensorArrayMixin,
    RigidSensorArrayMixin,
    SimpleSensorArray[ElastomerTaxelSensorOptions, torch.Tensor],
):
    """Array of ElastomerTaxel sensors computing 3D marker displacement fields."""

    is_checkpointable: bool = True

    def _build_field_storage(self):
        self.elastomer_state = ElastomerState(
            sizes={
                "timeline_depth": self._tl_depth,
                "probes": self._intermediate_layouts[0].total_count,
                "envs": self.n_envs_,
            }
        )
        return (None,), (self.elastomer_state.ground_truth_timeline,), (None,)

    def _get_field_specs(self, sensor: Sensor) -> FieldSpec:
        return FieldSpec((*sensor._probe_layout_shape, 3), elem_ndim=1)

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        solver = self.solver
        n_envs_ = self.n_envs_
        n_sensors = self.n_sensors

        elastomer_geom_idx_list: list[torch.Tensor] = []
        elastomer_geom_active_list: list[torch.Tensor] = []
        sensor_elastomer_geom_start: list[int] = []
        sensor_elastomer_geom_n: list[int] = []
        track_geom_idx_list: list[torch.Tensor] = []
        track_geom_active_list: list[torch.Tensor] = []
        sensor_track_geom_start: list[int] = []
        sensor_track_geom_n: list[int] = []

        dilation_reg_list: list[float] = []
        shear_anchor_sd_enter_list: list[float] = []
        shear_anchor_sd_exit_list: list[float] = []
        elastomer_row = 0
        track_row = 0
        self.has_any_shear = any(sensor.options.shear_scale > 0.0 for sensor in self._sensors)

        for i_s, sensor in enumerate(self._sensors):
            opts = sensor.options
            if sensor.link is None:
                gs.raise_exception("ElastomerTaxel must be attached to a rigid link with collision geometry.")

            e_idx, e_active = _collect_collision_geom_idx(solver, (sensor.link_idx,))
            elastomer_geom_idx_list.append(e_idx)
            elastomer_geom_active_list.append(e_active)
            sensor_elastomer_geom_start.append(elastomer_row)
            sensor_elastomer_geom_n.append(e_idx.shape[0])
            elastomer_row += e_idx.shape[0]

            tracked_links_idx = _resolve_link_selectors(solver, sensor.entity, opts.track_link_idx)
            t_idx, t_active = _collect_collision_geom_idx(solver, tracked_links_idx)
            track_geom_idx_list.append(t_idx)
            track_geom_active_list.append(t_active)
            sensor_track_geom_start.append(track_row)
            sensor_track_geom_n.append(t_idx.shape[0])
            track_row += t_idx.shape[0]

            # Without a physical thickness, regularize the free-space kernel at the mean grid
            # spacing or the characteristic length of a probe's share of the bounding rectangle.
            if opts.elastomer_thickness > 0.0:
                dilation_reg = opts.elastomer_thickness
            elif sensor._probe_grid is not None:
                dilation_reg = 0.5 * sum(sensor._probe_grid.spacing)
            else:
                pos = np.array(opts.probe_local_pos, dtype=gs.np_float).reshape(-1, 3)
                ext = np.sort(np.ptp(pos, axis=0))[::-1]
                area = ext[0] * ext[1] if ext[1] > gs.EPS else ext[0] ** 2
                dilation_reg = math.sqrt(max(area, gs.EPS) / max(len(pos), 1))
            dilation_reg_list.append(dilation_reg)

            release_threshold = opts.contact_threshold if opts.release_threshold is None else opts.release_threshold
            shear_anchor_sd_enter_list.append(opts.contact_threshold)
            shear_anchor_sd_exit_list.append(-release_threshold)

        elastomer_geom_idx = torch.cat(elastomer_geom_idx_list, dim=0)
        elastomer_geom_active_envs_mask = torch.cat(elastomer_geom_active_list, dim=0)
        track_geom_idx = torch.cat(track_geom_idx_list, dim=0)
        track_geom_active_envs_mask = torch.cat(track_geom_active_list, dim=0)

        trees_sensor_idx_np = np.repeat(
            np.arange(n_sensors, dtype=gs.np_int), tensor_to_array(self.pc_bvh.sensors_n_trees)
        )
        self.elastomer_info = ElastomerInfo(
            sizes={
                "sensors": n_sensors,
                "track_geoms": track_geom_idx.shape[0],
                "pc_trees": trees_sensor_idx_np.shape[0],
                "envs": n_envs_,
            }
        )
        self.elastomer_info.sensors_track_geom_start.from_numpy(np.array(sensor_track_geom_start, dtype=gs.np_int))
        self.elastomer_info.sensors_n_track_geoms.from_numpy(np.array(sensor_track_geom_n, dtype=gs.np_int))
        qd_from_torch(self.elastomer_info.track_geoms_idx, track_geom_idx.contiguous())
        qd_from_torch(self.elastomer_info.track_geoms_is_active, track_geom_active_envs_mask.contiguous())
        sensor_pc_n_np = np.array(self._sensor_pc_n_list, dtype=gs.np_int)
        self.elastomer_info.sensors_pc_start.from_numpy(np.array(self._sensor_pc_start_list, dtype=gs.np_int))
        self.elastomer_info.sensors_n_pc.from_numpy(sensor_pc_n_np)
        self.elastomer_info.trees_sensor_idx.from_numpy(trees_sensor_idx_np)
        grid_sensors = [sensor._probe_grid is not None for sensor in self._sensors]
        self.elastomer_info.sensors_is_grid_fft.from_numpy(np.array(grid_sensors, dtype=gs.np_bool))
        options = [sensor.options for sensor in self._sensors]
        self.elastomer_info.lambda_d.from_numpy(np.array([o.lambda_d for o in options], dtype=gs.np_float))
        self.elastomer_info.lambda_s.from_numpy(np.array([o.lambda_s for o in options], dtype=gs.np_float))
        self.elastomer_info.dilate_scale.from_numpy(np.array([o.dilate_scale for o in options], dtype=gs.np_float))
        self.elastomer_info.shear_scale.from_numpy(np.array([o.shear_scale for o in options], dtype=gs.np_float))
        self.elastomer_info.normal_exponent.from_numpy(
            np.array([o.normal_exponent for o in options], dtype=gs.np_float)
        )
        self.elastomer_info.compressibility.from_numpy(
            np.array([o.compressibility for o in options], dtype=gs.np_float)
        )
        self.elastomer_info.dilation_reg.from_numpy(np.array(dilation_reg_list, dtype=gs.np_float))

        self._dilation_grids: list[_DilationGrid] = []
        self._dilation_exponents: torch.Tensor | None = None
        self._dilation_kernels: torch.Tensor | None = None
        self._dilation_buffer: torch.Tensor | None = None
        if any(grid_sensors):
            # Pad to the next power of two covering 2*n - 1 so the linear convolution never wraps.
            shapes = [sensor._probe_layout_shape for sensor in self._sensors if sensor._probe_grid is not None]
            size = tuple(1 << (2 * max(axis) - 2).bit_length() for axis in zip(*shapes, strict=True))
            kernels = []
            exponents = []
            for i_s, sensor in enumerate(self._sensors):
                grid = sensor._probe_grid
                if grid is None:
                    continue
                basis = np.stack((grid.tangent_u, grid.tangent_v, grid.normal))
                self._dilation_grids.append(
                    _DilationGrid(
                        probes=self._intermediate_layouts[0].sensor_slices[i_s],
                        shape=sensor._probe_layout_shape,
                        scale=sensor.options.dilate_scale,
                        basis=torch.as_tensor(basis, device=gs.device),
                    )
                )
                exponents.append(sensor.options.normal_exponent)
                kernels.append(
                    _precompute_hydroshear_dilate_kernel_fft(
                        sensor.options.lambda_d,
                        grid.spacing,
                        size,
                        gs.device,
                        gs.tc_float,
                        gs.EPS,
                        sensor.options.compressibility,
                        dilation_reg_list[i_s],
                        sensor.options.elastomer_thickness,
                    )
                )
            if any(exponent != 1.0 for exponent in exponents):
                self._dilation_exponents = torch.tensor(exponents, dtype=gs.tc_float, device=gs.device).view(
                    1, -1, 1, 1
                )
            self._dilation_kernels = torch.stack(kernels)
            self._dilation_buffer = torch.zeros((n_envs_, len(kernels), *size), dtype=gs.tc_float, device=gs.device)

        total_n_surface = self.pc_pos_link.shape[0]
        self.elastomer_scratch = ElastomerScratch(
            sizes={
                "probes": self.total_n_probes,
                "pc_points": total_n_surface,
                "sensors": n_sensors,
                "envs": n_envs_,
            },
            unused={
                ElastomerScratch.active_pc_idx: not self.has_any_shear,
                ElastomerScratch.sensors_n_active_pc: not self.has_any_shear,
            },
        )

        closest_queries = []
        if self.contact_depth_query == "raycast":
            # The probes reach the tracked geoms of their sensor, and the tracked points the elastomer geoms of theirs,
            # the same in every environment
            for queries_sensor_idx, sensors_n_geoms, geoms_idx in (
                (tensor_to_array(self.probe_sensor_idx), sensor_track_geom_n, track_geom_idx),
                (
                    np.repeat(np.arange(n_sensors, dtype=gs.np_int), sensor_pc_n_np),
                    sensor_elastomer_geom_n,
                    elastomer_geom_idx,
                ),
            ):
                is_candidate = np.zeros((n_sensors, solver.n_geoms, 1), dtype=bool)
                sensors_idx = np.repeat(np.arange(n_sensors), np.array(sensors_n_geoms, dtype=gs.np_int))
                is_candidate[sensors_idx, tensor_to_array(geoms_idx)] = True
                candidate_geoms = CandidateGeoms(
                    sizes=dict(candidate_sensors=n_sensors, candidate_geoms=solver.n_geoms, envs=1)
                )
                candidate_geoms.is_candidate.from_numpy(is_candidate)
                closest_queries.append(
                    self._raycast_context.collision_target.build_closest_query(queries_sensor_idx, candidate_geoms)
                )
            self.closest_query = closest_queries[0]

        self.surface_query: SurfacePoints | None = None
        if self.has_any_shear:
            elastomer_geoms = ElastomerGeoms(
                sizes=dict(
                    elastomer_sensors=n_sensors,
                    elastomer_geoms=len(elastomer_geom_idx),
                    envs=n_envs_,
                )
            )
            elastomer_geoms.sensors_geom_start.from_numpy(np.array(sensor_elastomer_geom_start, dtype=gs.np_int))
            elastomer_geoms.sensors_n_geoms.from_numpy(np.array(sensor_elastomer_geom_n, dtype=gs.np_int))
            elastomer_geoms.sensors_sd_enter.from_numpy(np.array(shear_anchor_sd_enter_list, dtype=gs.np_float))
            elastomer_geoms.sensors_sd_exit.from_numpy(np.array(shear_anchor_sd_exit_list, dtype=gs.np_float))
            elastomer_geoms.geoms_idx.from_numpy(tensor_to_array(elastomer_geom_idx))
            elastomer_geoms.geoms_is_active.from_numpy(tensor_to_array(elastomer_geom_active_envs_mask))
            is_raycast = self.contact_depth_query == "raycast"
            self.surface_query = SurfacePoints(
                self.points,
                elastomer_geoms,
                SurfaceState(sizes=dict(pc_points=total_n_surface, envs=n_envs_)),
                solver.dyn_state,
                solver.dyn_info,
                sdf_info=None if is_raycast else solver.collider.sdf.sdf_info,
                closest_query=closest_queries[1] if is_raycast else None,
            )

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "elastomer_info")
        yield from iter_data(self, "elastomer_scratch")
        if self.surface_query is not None:
            yield from iter_data(self.surface_query, "surface")

    def reset(self, envs_idx: IndexType | None = None) -> None:
        super().reset(envs_idx)
        # Only the hysteresis flag needs clearing on env reset. elastomer_scratch.probes_depth is overwritten every step;
        # surface_pos/anchor/depth are only consumed where is_anchored=True so clearing it invalidates them.
        if self.surface_query is not None:
            surface = self.surface_query.surface
            if gs.use_zerocopy:
                surface_is_anchored = qd_to_torch(surface.is_anchored, transpose=True, copy=False)
                surface_is_anchored[indices_to_mask(envs_idx)] = False
                # The next kernel reads the buffer, written on the torch stream
                if gs.backend == gs.metal:
                    torch.mps.synchronize()
            else:
                _kernel_elastomer_reset_surface(self.sanitize_envs_idx(envs_idx), surface)

    def _apply_transform(self, data: torch.Tensor, timeline: "TensorRingBuffer", *, is_measured: bool) -> None:
        super()._apply_transform(data, timeline, is_measured=is_measured)
        if not is_measured or not self.has_any_probe_gain:
            return
        # ElastomerTaxel's kernel writes a single output used for both GT and measured, so per-probe gain is applied
        # here as a post-step multiplication on the measured branch only (exact for linear tangential dilation/shear,
        # approximate for H**normal_exponent normal bulge).
        data.mul_(qd_to_torch(self.probes_info.gains, transpose=True).unsqueeze(-1))

    def _update_current_timestep_data(self, ground_truth_slot_0: torch.Tensor, measured_slot_0: torch.Tensor) -> None:
        # No pre-zeros needed: elastomer_scratch.probes_depth, ground_truth_slot_0, and surface.depth are completely
        # overwritten by their producing kernels every step. Grid-FFT probes get zero from dilate, then shear adds in,
        # then the FFT adds its dilation last so only one Quadrants-to-Torch sync runs per step.
        solver = self.solver
        i_slot = self._tl_cursor.idx
        if self.contact_depth_query == "sdf":
            _kernel_elastomer_dilate(
                i_slot,
                self.elastomer_state,
                self.elastomer_scratch,
                solver.dyn_state,
                solver.dyn_info,
                solver.collider.sdf.sdf_info,
                self.attachment_info,
                self.probes_info,
                self.elastomer_info,
            )
        else:
            _kernel_elastomer_dilate_bvh(
                i_slot,
                self.elastomer_state,
                self.elastomer_scratch,
                solver.dyn_state,
                self.attachment_info,
                self.probes_info,
                self.elastomer_info,
                self.closest_query,
                query_dist_max=_ELASTOMER_RAYCAST_QUERY_DIST_MAX,
            )
        if self.has_any_shear:
            _kernel_elastomer_shear(
                i_slot,
                self.elastomer_state,
                self.elastomer_scratch,
                solver.dyn_state,
                self.attachment_info,
                self.probes_info,
                self.elastomer_info,
                self.pc_bvh.sensor_trees,
                self.surface_query,
                aabb_margin=_ELASTOMER_QUERY_AABB_MARGIN,
                query_dist_max=_ELASTOMER_RAYCAST_QUERY_DIST_MAX,
                eps=gs.EPS,
            )
        if gs.use_zerocopy:
            if gs.backend == gs.metal:
                qd.sync()
        else:
            ground_truth_slot_0.copy_(
                qd_to_torch(self.elastomer_state.ground_truth_timeline, None, i_slot, keepdim=False, transpose=True)
            )
        if self._dilation_grids:
            _elastomer_taxel_grid_fft_dilate(
                self._dilation_grids,
                self._dilation_kernels,
                self._dilation_buffer,
                self._dilation_exponents,
                qd_to_torch(self.elastomer_scratch.probes_depth, transpose=True),
                self.probe_radii,
                ground_truth_slot_0,
            )
        measured_slot_0.copy_(ground_truth_slot_0)

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        disp = self.read(self._debug_sensors_idx, envs_idx, is_ground_truth=True, copy=None)
        # The depths follow the configuration
        invalidated_by = {self.solver: (StateChange.GEOMETRY,), self: (StateChange.MODEL,)}
        return self._update_probes_markers(
            markers, envs_idx, is_contact=torch.linalg.norm(disp, dim=-1) >= gs.EPS, invalidated_by=invalidated_by
        )


class ElastomerTaxelSensor(
    ContactDepthQuerySensorMixin,
    ProbesWithNormalSensorMixin,
    RigidSensorMixin,
    SimpleSensor[ElastomerTaxelSensorOptions, ElastomerTaxelSensorArray],
):
    """Handle of an ElastomerTaxel sensor computing 3D marker displacement fields."""

    def __init__(self, options: ElastomerTaxelSensorOptions):
        super().__init__(options)
        self._probe_grid = get_probe_grid(options)
        if self._probe_grid is not None and not self._probe_grid.is_regular:
            gs.logger.warning(
                "ElastomerTaxel grid is not strictly regular (uniform spacing, uniform normals, orthogonal "
                "tangents); FFT dilation will use averaged spacing and normal as a best-fit approximation."
            )
