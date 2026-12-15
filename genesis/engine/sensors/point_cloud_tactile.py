import dataclasses
import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final, NamedTuple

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
from genesis.utils.data import ENVS, ConfigItem, Data, DataItem, DataKind, Size, field, iter_data
from genesis.utils.misc import indices_to_mask, qd_to_torch, tensor_to_array
from genesis.utils.point_cloud import sample_mesh_point_cloud
from genesis.utils.raycast_qd import CandidateGeoms, ClosestQuery, func_sphere_intersects_aabb
from genesis.utils.sdf import SDFInfo

from .base_sensor import (
    SENSORS,
    RigidSensorArrayMixin,
    RigidSensorMixin,
    Sensor,
    SensorsCacheInfo,
    SensorsLinksInfo,
    SensorsState,
    SimpleSensor,
    SimpleSensorArray,
    func_sensor_link_motion,
    func_sensor_link_pose,
)
from .probe import (
    PROBES,
    ProbesWithNormalInfo,
    ProbesWithNormalSensorArrayMixin,
    ProbesWithNormalSensorMixin,
    func_noised_probe_radius,
)
from .tactile_shared import (
    BVHMetadata,
    ContactDepthQueryArrayMixin,
    ContactDepthQuerySensorMixin,
    SensorTrees,
    SpatialCrosstalkArrayMixin,
    SpatialCrosstalkSensorMixin,
    ViscoelasticHysteresisArrayMixin,
    build_grid_fft_state,
    get_geoms_mesh,
    next_pow2,
    normalize_grid_probe_layout,
)

# Conservative cap for global-BVH closest-point walks in raycast mode. Points farther than this from every candidate
# triangle map to depth = 0 (so the elastomer "out of contact" branch fires). Sized to cover realistic elastomer
# penetrations -- bumping it widens BVH traversal cost but doesn't change correctness for in-contact probes.
_ELASTOMER_RAYCAST_QUERY_DIST_MAX = 0.1

if TYPE_CHECKING:
    from genesis.utils.ring_buffer import TensorRingBuffer


def _n_sample_points_per_link(n_sample_points: int | list | tuple, n_links: int) -> list[int]:
    if n_links <= 0:
        return []
    if isinstance(n_sample_points, (list, tuple)):
        counts = [int(x) for x in n_sample_points]
        if len(counts) != n_links:
            gs.raise_exception(
                f"Point cloud tactile n_sample_points length must match track_link_idx ({n_links}), got {len(counts)}."
            )
        if any(c < 0 for c in counts):
            gs.raise_exception("n_sample_points entries must be non-negative.")
        return counts
    n_total = int(n_sample_points)
    if n_total < 0:
        gs.raise_exception("n_sample_points must be non-negative.")
    base, rem = divmod(n_total, n_links)
    return [base + (1 if i < rem else 0) for i in range(n_links)]


class GridFFTMeta(NamedTuple):
    """
    Per-grid-FFT-sensor record for HydroShear dilation.

    ``sensor_idx``/``g_ny``/``g_nx``/``probe_start``/``cache_start`` are the leading fields every grid-FFT sensor
    shares (the contract ``register_grid_fft_sensor`` relies on); ``lambda_d``/``spacing_u``/``spacing_v`` plus
    ``compressibility``/``dilation_reg`` are the HydroShear kernel params consumed by ``_dilate_kernel_builder``
    (``compressibility``: 1 = local Gaussian, 0 = incompressible 1/r, in-between = blend; ``dilation_reg``: resolved
    epsilon in meters).
    """

    sensor_idx: int
    g_ny: int
    g_nx: int
    probe_start: int
    cache_start: int
    lambda_d: float
    spacing_u: float
    spacing_v: float
    compressibility: float
    dilation_reg: float
    elastomer_thickness: float = 0.0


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
    solver, track_link_idx: np.ndarray, n_sample_points: int | list | tuple, prefer_visual: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    FPS-sample meshes on ``track_link_idx`` into concatenated link-local positions and normals.

    The per-link budget from ``n_sample_points`` is allocated to every heterogeneous variant on a link
    (geoms grouped by ``active_envs_mask``), so each parallel environment sees the full requested point
    count regardless of which variant is active. Within a variant, the budget is split across geoms by
    surface area.

    Returns
    -------
    idx_cat, pos_cat, nrm_cat, active_cat
        Global link index per row, positions (N, 3), normals (N, 3), and active env mask (N, B), all on ``gs.device``.
    """
    n_per_link = _n_sample_points_per_link(n_sample_points, int(track_link_idx.shape[0]))
    if sum(n_per_link) == 0:
        gs.raise_exception("n_sample_points must allocate at least one sample in total.")

    link_idx_chunks: list[torch.Tensor] = []
    pos_chunks: list[torch.Tensor] = []
    nrm_chunks: list[torch.Tensor] = []
    active_chunks: list[torch.Tensor] = []

    for i_l in range(int(track_link_idx.shape[0])):
        n_pts = n_per_link[i_l]
        link_idx = int(track_link_idx[i_l])
        link = solver.links[link_idx]
        geoms_mesh = get_geoms_mesh(link, prefer_visual)
        if not geoms_mesh:
            gs.raise_exception(f"No mesh geometry on tracked link index {link_idx}.")
        for variant_mask, variant_geoms_mesh in _group_geoms_by_variant(geoms_mesh, solver.n_envs_):
            for n_geom_pts, (geom, verts, faces) in zip(
                _split_count_by_area(n_pts, variant_geoms_mesh), variant_geoms_mesh
            ):
                if n_geom_pts <= 0:
                    continue
                # Fixed seed: the cache key already discriminates between meshes (vertices+faces hashed), so the same
                # mesh always resolves to the same sample, which keeps tactile readings reproducible across
                # build/reset cycles.
                pts_np, nrm_np = sample_mesh_point_cloud(verts, faces, n_geom_pts, seed=0, return_normals=True)

                li = torch.full((pts_np.shape[0],), link_idx, dtype=gs.tc_int, device=gs.device)
                link_idx_chunks.append(li)
                pos_chunks.append(torch.tensor(pts_np, dtype=gs.tc_float, device=gs.device))
                nrm_chunks.append(torch.tensor(nrm_np, dtype=gs.tc_float, device=gs.device))
                active_chunks.append(variant_mask.expand(pts_np.shape[0], solver.n_envs_))

    if not pos_chunks:
        gs.raise_exception("PointCloudTactile sensor produced an empty object point cloud.")

    return (
        torch.cat(link_idx_chunks, dim=0),
        torch.cat(pos_chunks, dim=0),
        torch.cat(nrm_chunks, dim=0),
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

    # Inverse of sensors_tree_start/n_trees: trees_sensor_idx[i_tree] is the owning sensor's index. Enables
    # (env, tree)-parallel kernels (e.g. ElastomerTaxel surface state) without rescanning sensors_tree_start
    # in every thread; ProximityTaxel parallelizes per-probe and does not consume this field.
    _trees_sensor_idx_list: list[int] = dataclasses.field(default_factory=list)
    trees_sensor_idx: torch.Tensor | None = None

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
        sensor_idx = len(self._sensors_tree_start_list)
        self._trees_sensor_idx_list.extend([sensor_idx] * len(links_idx))
        self.append_trees(links_idx, trees_pos, trees_pos)

    def build(self) -> None:
        super().build()
        self.trees_sensor_idx = torch.tensor(self._trees_sensor_idx_list, dtype=gs.tc_int, device=gs.device)
        self._trees_sensor_idx_list.clear()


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

    # Position in the frame of the link of the sensor
    pos_sensor: qd.Tensor = field((float, 3))
    # Position where the point anchored, zero while released
    anchor_pos_sensor: qd.Tensor = field((float, 3))
    depth: qd.Tensor = field(float)
    is_anchored: qd.Tensor = field(bool)
    # Whether the point lies near the elastomer of its sensor, cleared every step
    is_candidate: qd.Tensor = field(bool)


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


class ProximityTaxelScratch(Data, kind=DataKind.SCRATCH, shape=(PROBES, ENVS)):
    """Per-step measured taxel signal amplitude used by debug contact markers."""

    taxel_signal: qd.Tensor = field(float)


TRACK_GEOMS = Size("track_geoms")
PC_TREES = Size("pc_trees")


class ElastomerInfo(Data, kind=DataKind.CONSTANT):
    """Per-sensor elastomer model parameters, tracked-geom tables, and point-cloud ownership slices."""

    sensor_track_geom_start: qd.Tensor = field(int, shape=(SENSORS,))
    sensor_track_geom_n: qd.Tensor = field(int, shape=(SENSORS,))
    track_geom_idx: qd.Tensor = field(int, shape=(TRACK_GEOMS,))
    track_geom_is_active: qd.Tensor = field(bool, shape=(TRACK_GEOMS, ENVS))
    sensor_is_grid_fft: qd.Tensor = field(bool, shape=(SENSORS,))
    lambda_d: qd.Tensor = field(float, shape=(SENSORS,))
    dilate_scale: qd.Tensor = field(float, shape=(SENSORS,))
    normal_exponent: qd.Tensor = field(float, shape=(SENSORS,))
    compressibility: qd.Tensor = field(float, shape=(SENSORS,))
    dilation_reg: qd.Tensor = field(float, shape=(SENSORS,))
    lambda_s: qd.Tensor = field(float, shape=(SENSORS,))
    shear_scale: qd.Tensor = field(float, shape=(SENSORS,))
    sensor_pc_start: qd.Tensor = field(int, shape=(SENSORS,))
    sensor_pc_n: qd.Tensor = field(int, shape=(SENSORS,))
    trees_sensor_idx: qd.Tensor = field(int, shape=(PC_TREES,))


class ElastomerScratch(Data, kind=DataKind.SCRATCH):
    """Per-step probe depth scratch and compacted active indices for elastomer taxels."""

    probe_depth: qd.Tensor = field(float, shape=(PROBES, ENVS))
    active_pc_idx: qd.Tensor = field(int, shape=(PC_POINTS, ENVS))
    active_pc_count: qd.Tensor = field(int, shape=(SENSORS, ENVS))
    active_probe_idx: qd.Tensor = field(int, shape=(PROBES, ENVS))
    active_probe_count: qd.Tensor = field(int, shape=(SENSORS, ENVS))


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
                        for i in qd.static(range(3)):
                            moment[i_r, i] = moment[i_r, i] + point_pressure * offset_link[i]
                self.sums.pressure[i_query, i_b] = pressure
                self.sums.moment[i_query, i_b] = moment
        return bound


# Fastcache stays off for a kernel taking a visitor or a target (see RaycastTarget)
@qd.kernel
def _kernel_point_cloud_proximity_taxel_bvh(
    i_slot: int,
    dyn_state: DynState,
    sensors_state: SensorsState,
    proximity_scratch: ProximityTaxelScratch,
    sensors_cache_info: SensorsCacheInfo,
    links_info: SensorsLinksInfo,
    probes_info: ProbesWithNormalInfo,
    proximity_info: ProximityTaxelInfo,
    bvh: SensorTrees,
    proximity_query: qd.template(),
    eps: float,
    has_radius_noise: qd.template(),
):
    total_n_probes = probes_info.positions.shape[0]
    B = sensors_state.ground_truth_timeline.shape[2]

    for i_p, i_b in qd.ndrange(total_n_probes, B):
        i_s = probes_info.sensor_idx[i_p]
        i_l_sensor = links_info.links_idx[i_s]
        sensor_pos, sensor_quat = func_sensor_link_pose(i_l_sensor, i_b, dyn_state.links)

        stiffness_i = proximity_info.stiffness[i_s]
        shear_coupling_i = proximity_info.shear_coupling[i_s]
        twist_scalar_i = proximity_info.twist_scalar[i_s]
        dens = proximity_info.density_scale[i_s, i_b]
        n_probes = probes_info.n_probes[i_s]
        i_cache_start = sensors_cache_info.cache_start[i_s]
        i_p_ = i_p - probes_info.sensor_probe_start[i_s]

        sensor_vel, sensor_ang, _, _, sensor_com = func_sensor_link_motion(i_l_sensor, i_b, dyn_state.links)

        probe_pos_local = probes_info.positions[i_p]
        probe_pos = sensor_pos + gu.qd_transform_by_quat(probe_pos_local, sensor_quat)

        normal_local = probes_info.normals[i_p]
        normal_world = gu.qd_transform_by_quat(normal_local, sensor_quat)
        normal_norm = qd.sqrt(normal_world.dot(normal_world)) + eps
        normal = normal_world / normal_norm

        radius_gt = probes_info.radii[i_p]
        radius_m = radius_gt
        if qd.static(has_radius_noise):
            probe_radius_noise = probes_info.radii_noise[i_p]
            if probe_radius_noise > eps:
                radius_m = func_noised_probe_radius(radius_gt, probe_radius_noise, eps)

        pressure_sum = qd.Vector.zero(gs.qd_float, 2)
        omega_w = qd.Vector.zero(gs.qd_float, 2)
        pressure_vel_sum = qd.Matrix.zero(gs.qd_float, 2, 3)
        v_tax = sensor_vel + sensor_ang.cross(probe_pos - sensor_com)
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
                moment_world = gu.qd_transform_by_quat(
                    qd.Vector([moment[i_r, 0], moment[i_r, 1], moment[i_r, 2]]), track_quat
                )
                pressure_vel_rel = pressure[i_r] * v_rel0 + track_ang.cross(moment_world)
                pressure_vel_t = pressure_vel_rel - normal * pressure_vel_rel.dot(normal)
                pressure_sum[i_r] = pressure_sum[i_r] + pressure[i_r]
                omega_w[i_r] = omega_w[i_r] + pressure[i_r] * omega_c
                for i in qd.static(range(3)):
                    pressure_vel_sum[i_r, i] = pressure_vel_sum[i_r, i] + pressure_vel_t[i]
        pressure_sum_gt, pressure_sum_m = pressure_sum[0], pressure_sum[1]
        omega_w_gt, omega_w_m = omega_w[0], omega_w[1]
        pressure_vel_sum_gt = qd.Vector([pressure_vel_sum[0, 0], pressure_vel_sum[0, 1], pressure_vel_sum[0, 2]])
        pressure_vel_sum_m = qd.Vector([pressure_vel_sum[1, 0], pressure_vel_sum[1, 1], pressure_vel_sum[1, 2]])

        # Penetration-weighted average of the spin rate over contacts; the per-probe gain cancels in the ratio, so
        # this uses the pre-gain accumulators.
        omega_n_gt = gs.qd_float(0.0)
        if pressure_sum_gt > eps:
            omega_n_gt = omega_w_gt / pressure_sum_gt
        omega_n_m = gs.qd_float(0.0)
        if pressure_sum_m > eps:
            omega_n_m = omega_w_m / pressure_sum_m

        # Apply the per-(env, probe) gain to the measured accumulators; force is linear in them, so this scales it.
        gain_m = probes_info.gains[i_p, i_b]
        pressure_sum_m_gained = pressure_sum_m * gain_m
        pressure_vel_sum_m_gained = pressure_vel_sum_m * gain_m

        proximity_scratch.taxel_signal[i_p, i_b] = pressure_sum_m_gained

        # Lever arm from the sensor link origin to the taxel, in world frame.
        lever_world = probe_pos - sensor_pos

        force_world_gt = stiffness_i * dens * pressure_sum_gt * normal
        if shear_coupling_i > eps:
            force_world_gt = force_world_gt + shear_coupling_i * dens * pressure_vel_sum_gt

        # Torque is the moment of the full force about the sensor link origin, minus a spin term along the normal
        # driven by the relative twist rate.
        torque_world_gt = lever_world.cross(force_world_gt) - normal * (twist_scalar_i * omega_n_gt)
        force_link_gt = gu.qd_inv_transform_by_quat(force_world_gt, sensor_quat)
        torque_link_gt = gu.qd_inv_transform_by_quat(torque_world_gt, sensor_quat)

        force_world_measured = stiffness_i * dens * pressure_sum_m_gained * normal
        if shear_coupling_i > eps:
            force_world_measured = force_world_measured + shear_coupling_i * dens * pressure_vel_sum_m_gained

        torque_world_measured = lever_world.cross(force_world_measured) - normal * (twist_scalar_i * omega_n_m)
        force_link_measured = gu.qd_inv_transform_by_quat(force_world_measured, sensor_quat)
        torque_link_measured = gu.qd_inv_transform_by_quat(torque_world_measured, sensor_quat)

        i_cache_force_start = i_cache_start + i_p_ * 3
        i_cache_torque_start = i_cache_start + n_probes * 3 + i_p_ * 3
        for i in qd.static(range(3)):
            sensors_state.ground_truth_timeline[i_slot, i_cache_force_start + i, i_b] = force_link_gt[i]
            sensors_state.ground_truth_timeline[i_slot, i_cache_torque_start + i, i_b] = torque_link_gt[i]
            sensors_state.measured_timeline[i_slot, i_cache_force_start + i, i_b] = force_link_measured[i]
            sensors_state.measured_timeline[i_slot, i_cache_torque_start + i, i_b] = torque_link_measured[i]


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
            with gs.indices.scope(self.solver), gs.indices.scope(sensor.entity):
                tracked_links_idx = tuple(
                    dict.fromkeys(link.idx for selector in sensor.options.track_link_idx for link in selector.resolve())
                )
            idx_cat, pos_cat, _, active_cat = _sample_track_links_point_cloud_tensors(
                self.solver,
                np.asarray(tracked_links_idx, dtype=gs.np_int),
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
        self.sensor_pc_start = torch.tensor(sensor_pc_start, dtype=gs.tc_int, device=gs.device)
        self.sensor_pc_n = torch.tensor(sensor_pc_n, dtype=gs.tc_int, device=gs.device)

        self.pc_bvh.build()
        n_points, B = self.pc_active_envs_mask.shape
        self.points = PointCloudPoints(sizes=dict(pc_points=n_points, envs=B))
        self.points.pos_link.from_numpy(tensor_to_array(self.pc_pos_link))
        self.points.is_active.from_numpy(tensor_to_array(self.pc_active_envs_mask))

        # Per-sensor cached debug point-cloud tables
        self._debug_pc_links_idx: list[torch.Tensor | None] = [None] * self.n_sensors
        self._debug_pc_links_rank: list[torch.Tensor | None] = [None] * self.n_sensors
        self._debug_pc_pos_local: list[torch.Tensor | None] = [None] * self.n_sensors
        self._debug_pc_is_active: list[torch.Tensor | None] = [None] * self.n_sensors

    def _update_probes_markers(
        self,
        i_s: int,
        markers: tuple[Shape, ...],
        envs_idx: torch.Tensor | None,
        is_contact: torch.Tensor | None,
        invalidated_by: dict[TrackableMixin, tuple[StateChange, ...]],
    ) -> tuple[Points, ...]:
        sensor = self._sensors[i_s]
        # The points of the point cloud of the tracked links follow the markers of the probes
        if markers:
            pc_marker = markers[-1]
        else:
            pc_start = self._sensor_pc_start_list[i_s]
            pc_slice = slice(pc_start, pc_start + self._sensor_pc_n_list[i_s])
            links_idx, links_rank = torch.unique(self.pc_link_idx[pc_slice], return_inverse=True)
            self._debug_pc_links_idx[i_s] = links_idx
            self._debug_pc_links_rank[i_s] = links_rank
            self._debug_pc_pos_local[i_s] = self.pc_pos_link[pc_slice].clone()
            self._debug_pc_is_active[i_s] = self.pc_active_envs_mask[pc_slice].T.clone()
            pc_marker = Points(
                torch.zeros((*self._debug_pc_is_active[i_s].shape, 3), dtype=gs.tc_float, device=gs.device),
                sensor.options.debug_point_cloud_radius,
                sensor.options.debug_point_cloud_color,
                is_active=torch.zeros_like(self._debug_pc_is_active[i_s]),
                invalidated_by={self.solver: (StateChange.GEOMETRY,), sensor: (StateChange.MODEL,)},
            )
        links_pos = self.solver.get_links_pos(self._debug_pc_links_idx[i_s], envs_idx)
        links_quat = self.solver.get_links_quat(self._debug_pc_links_idx[i_s], envs_idx)
        pc_pos, pc_is_active = pc_marker.pos, pc_marker.is_active
        pc_pos[envs_idx] = gu.transform_by_trans_quat(
            self._debug_pc_pos_local[i_s],
            links_pos[..., self._debug_pc_links_rank[i_s], :],
            links_quat[..., self._debug_pc_links_rank[i_s], :],
        )
        pc_is_active[envs_idx] = self._debug_pc_is_active[i_s][envs_idx]
        return (*super()._update_probes_markers(i_s, markers[:-1], envs_idx, is_contact, invalidated_by), pc_marker)


class ProximityTaxelReturnType(NamedTuple):
    """Per-taxel estimates in link-local frame."""

    force: torch.Tensor
    torque: torch.Tensor


class ProximityTaxelSensorArray(
    ViscoelasticHysteresisArrayMixin,
    SpatialCrosstalkArrayMixin,
    PointCloudTactileArrayMixin,
    ProbesWithNormalSensorArrayMixin,
    RigidSensorArrayMixin,
    SimpleSensorArray[ProximityTaxelOptions, ProximityTaxelReturnType],
):
    """Array of spherical point-cloud taxels: per-taxel force and torque in link-local frame vs tracked meshes."""

    # Two channel groups: force xyz followed by torque xyz (probe-major within each group).
    _taxel_channel_groups: ClassVar[int] = 2

    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        density_rows: list[torch.Tensor] = []
        for i_s, sensor in enumerate(self._sensors):
            pc_start = self._sensor_pc_start_list[i_s]
            pc_end = pc_start + self._sensor_pc_n_list[i_s]
            active_count = self.pc_active_envs_mask[pc_start:pc_end].sum(dim=0).clamp_min(1).to(dtype=gs.tc_float)
            density_rows.append(sensor.options.density_scalar / active_count)
        self.proximity_info = ProximityTaxelInfo(sizes={"sensors": self.n_sensors, "envs": self.n_envs_})
        self.proximity_info.stiffness.from_numpy(
            np.array([sensor.options.stiffness for sensor in self._sensors], dtype=gs.np_float)
        )
        self.proximity_info.shear_coupling.from_numpy(
            np.array([sensor.options.shear_coupling for sensor in self._sensors], dtype=gs.np_float)
        )
        self.proximity_info.twist_scalar.from_numpy(
            np.array([sensor.options.twist_scalar for sensor in self._sensors], dtype=gs.np_float)
        )
        self.proximity_info.density_scale.from_numpy(
            tensor_to_array(torch.stack(density_rows, dim=0), dtype=gs.np_float)
        )
        self.proximity_scratch = ProximityTaxelScratch(
            sizes={"probes": self.total_n_probes, "envs": self.n_envs_},
        )
        self.taxel_signal_buf = qd_to_torch(self.proximity_scratch.taxel_signal, transpose=True, copy=False)
        sums = ProximitySums(sizes=dict(taxels=self.total_n_probes, envs=self.n_envs_))
        self.proximity_query = ProximityPoints(self.points, sums, self.solver.rigid_info.EPS)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "proximity_info")
        yield from iter_data(self, "proximity_scratch")

    def _get_return_format(self, sensor: Sensor) -> tuple[tuple[int, ...], ...]:
        shape = (*sensor._probe_layout_shape, 3)
        return shape, shape

    def _get_cache_dtype(self) -> torch.dtype:
        return gs.tc_float

    def reset(self, envs_idx: IndexType | None = None) -> None:
        super().reset(envs_idx)
        envs_mask = indices_to_mask(slice(None) if envs_idx is None else envs_idx)
        self.taxel_signal_buf[envs_mask] = 0.0
        if gs.backend == gs.metal:
            torch.mps.synchronize()

    def _update_current_timestep_data(self, ground_truth_slot_0: torch.Tensor, measured_slot_0: torch.Tensor) -> None:
        _kernel_point_cloud_proximity_taxel_bvh(
            int(self._measured_timeline.idx),
            self.solver.dyn_state,
            self.sensors_state,
            self.proximity_scratch,
            self.sensors_cache_info,
            self.links_info,
            self.probes_info,
            self.proximity_info,
            self.pc_bvh.sensor_trees,
            self.proximity_query,
            eps=gs.EPS,
            has_radius_noise=self.has_any_probe_radius_noise,
        )

    def _update_markers(self, i_s: int, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        if gs.backend == gs.metal:
            qd.sync()
        sensor = self._sensors[i_s]
        probe_start = self._sensor_probe_start_list[i_s]
        probes_slice = slice(probe_start, probe_start + sensor._n_probes)
        row_idx = slice(None) if envs_idx is None else envs_idx
        taxel_signal = self.taxel_signal_buf[row_idx, probes_slice]
        # The forces follow the configuration and the relative velocities
        invalidated_by = {
            self.solver: (StateChange.GEOMETRY, StateChange.DYNAMICS),
            sensor: (StateChange.MODEL,),
        }
        return self._update_probes_markers(
            i_s, markers, envs_idx, is_contact=taxel_signal >= gs.EPS, invalidated_by=invalidated_by
        )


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
    geoms_idx: qd.Tensor,
    point_world: qd.types.vector(3),
    n_geoms: int,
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
        r_sq_inv = gs.qd_float(1.0) / (r_sq + eps * eps)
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
    if shear_tangent.dot(shear_tangent) > eps * eps:
        diff = probe_pos - point_sensor
        planar_diff = _func_elastomer_tangent(diff, probe_normal)
        contribution = shear_tangent * (depth * qd.exp(-lam * planar_diff.dot(planar_diff)) * scale)
    return contribution


def _collect_collision_geom_idx(solver, track_link_idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    geom_idx: list[int] = []
    active_masks: list[torch.Tensor] = []
    for link_idx in track_link_idx:
        link_i = int(link_idx)
        if link_i < 0 or link_i >= len(solver.links):
            gs.raise_exception(f"ElastomerTaxel track_link_idx contains invalid global link index {link_i}.")
        link = solver.links[link_i]
        for geom in link.geoms:
            geom_idx.append(int(geom.idx))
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
    two_q_sq = two_q * two_q
    # sinh(2q) - 2q cancels for small q: sum its Taylor series (2q)^(2n+1)/(2n+1)! by recurrence, direct otherwise.
    term = two_q * two_q_sq / 6.0  # first term, (2q)^3 / 3!
    series = term
    for n in range(2, 6):  # n_terms = 5, float32-accurate at the direct-form crossover
        term = term * two_q_sq / ((2 * n) * (2 * n + 1))
        series = series + term
    denom = torch.where(two_q < 1.0, series, torch.sinh(two_q) - two_q)
    return 2.0 * q * q / denom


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
    r2 = uu * uu + vv * vv
    g = torch.exp(torch.tensor(-lambda_d, dtype=dtype, device=device) * r2)
    if compressibility >= 1.0:
        k = torch.stack((uu * g, vv * g, g), dim=0)
        return torch.fft.rfft2(torch.fft.ifftshift(k, dim=(-2, -1)))

    if elastomer_thickness > 0.0:
        kv1 = 2.0 * math.pi * torch.fft.fftfreq(fft_n[0], d=grid_spacing[1], dtype=dtype, device=device)
        ku1 = 2.0 * math.pi * torch.fft.rfftfreq(fft_n[1], d=grid_spacing[0], dtype=dtype, device=device)
        kvv, kuu = torch.meshgrid(kv1, ku1, indexing="ij")
        kmag = torch.sqrt(kvv * kvv + kuu * kuu)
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
        inv = 1.0 / (r2 + eps_reg * eps_reg)
        sp = torch.fft.rfft2(torch.fft.ifftshift(torch.stack((uu * inv, vv * inv), dim=0), dim=(-2, -1)))
        gu_hat, gv_hat = sp[0], sp[1]
        norm_i = 1.0 / (2.0 * eps_reg)  # peak of r/(r^2+eps^2) at r=eps_reg

    kn_hat = torch.fft.rfft2(torch.fft.ifftshift(g, dim=(-2, -1)))
    if compressibility <= 0.0:
        ku_hat, kv_hat = gu_hat, gv_hat
    else:
        loc = torch.fft.rfft2(torch.fft.ifftshift(torch.stack((uu * g, vv * g), dim=0), dim=(-2, -1)))
        norm_g = math.exp(-0.5) / math.sqrt(2.0 * lambda_d)  # 1/sqrt(e) is the peak of r*exp(-lambda_d r^2)
        c = compressibility
        ku_hat = c * loc[0] / norm_g + (1.0 - c) * gu_hat / norm_i
        kv_hat = c * loc[1] / norm_g + (1.0 - c) * gv_hat / norm_i
    return torch.stack((ku_hat, kv_hat, kn_hat), dim=0)


def _dilate_kernel_builder(meta_entry: GridFFTMeta, fft_n: tuple[int, int]) -> torch.Tensor:
    """``register_grid_fft_sensor`` kernel builder for HydroShear dilation: 3 planes ``(Ku, Kv, Kn)``."""
    return _precompute_hydroshear_dilate_kernel_fft(
        meta_entry.lambda_d,
        (meta_entry.spacing_u, meta_entry.spacing_v),
        fft_n,
        gs.device,
        gs.tc_float,
        gs.EPS,
        meta_entry.compressibility,
        meta_entry.dilation_reg,
        meta_entry.elastomer_thickness,
    )


@qd.func
def _func_elastomer_compact_active_probes(
    i_s: int,
    i_b: int,
    elastomer_scratch: ElastomerScratch,
    probes_info: ProbesWithNormalInfo,
    elastomer_info: ElastomerInfo,
):
    """Compact probes with positive depth for one non-grid sensor in one environment."""
    n_active = gs.qd_int(0)
    if not elastomer_info.sensor_is_grid_fft[i_s]:
        i_p_start = probes_info.sensor_probe_start[i_s]
        i_p_end = i_p_start + probes_info.n_probes[i_s]
        for j_p in range(i_p_start, i_p_end):
            if elastomer_scratch.probe_depth[j_p, i_b] > gs.qd_float(0.0):
                elastomer_scratch.active_probe_idx[i_p_start + n_active, i_b] = j_p
                n_active = n_active + 1
    elastomer_scratch.active_probe_count[i_s, i_b] = n_active


@qd.func
def _func_elastomer_dilate_accumulate(
    i_slot: int,
    i_p: int,
    i_b: int,
    sensors_state: SensorsState,
    elastomer_scratch: ElastomerScratch,
    sensors_cache_info: SensorsCacheInfo,
    probes_info: ProbesWithNormalInfo,
    elastomer_info: ElastomerInfo,
):
    """Target-major dilate accumulator over compacted active source probes for one non-grid target probe."""
    i_s = probes_info.sensor_idx[i_p]
    if not elastomer_info.sensor_is_grid_fft[i_s]:
        i_p_start = probes_info.sensor_probe_start[i_s]
        i_cache_start = sensors_cache_info.cache_start[i_s]
        lam = elastomer_info.lambda_d[i_s]
        scale = elastomer_info.dilate_scale[i_s]
        normal_exponent_i = elastomer_info.normal_exponent[i_s]
        compressibility_i = elastomer_info.compressibility[i_s]
        dilation_reg_i = elastomer_info.dilation_reg[i_s]
        i_p_ = i_p - i_p_start

        disp = qd.Vector.zero(gs.qd_float, 3)
        n_active = elastomer_scratch.active_probe_count[i_s, i_b]
        if probes_info.radii[i_p] > gs.qd_float(0.0) and n_active > 0:
            target_local = probes_info.positions[i_p]
            target_normal = probes_info.normals[i_p]
            for j_p_ in range(n_active):
                j_p = elastomer_scratch.active_probe_idx[i_p_start + j_p_, i_b]
                src_depth = elastomer_scratch.probe_depth[j_p, i_b]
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

        for i in qd.static(range(3)):
            sensors_state.ground_truth_timeline[i_slot, i_cache_start + i_p_ * 3 + i, i_b] = disp[i]


# Fastcache stays off for a kernel taking a visitor or a target (see RaycastTarget)
@qd.kernel
def _kernel_elastomer_dilate_bvh(
    i_slot: int,
    dyn_state: DynState,
    sensors_state: SensorsState,
    elastomer_scratch: ElastomerScratch,
    sensors_cache_info: SensorsCacheInfo,
    links_info: SensorsLinksInfo,
    probes_info: ProbesWithNormalInfo,
    elastomer_info: ElastomerInfo,
    closest_query: qd.template(),
    query_dist_max: float,
    has_direct_dilate: qd.template(),
):
    """Compute per-probe contact depths via BVH closest-point query and accumulate non-grid dilation in one launch."""
    n_sensors = links_info.links_idx.shape[0]
    total_n_probes = probes_info.positions.shape[0]
    B = elastomer_scratch.probe_depth.shape[1]

    for i_p, i_b in qd.ndrange(total_n_probes, B):
        depth = gs.qd_float(0.0)
        if probes_info.radii[i_p] > gs.qd_float(0.0):
            i_s = probes_info.sensor_idx[i_p]
            i_l_sensor = links_info.links_idx[i_s]
            link_pos = dyn_state.links.pos[i_l_sensor, i_b]
            link_quat = dyn_state.links.quat[i_l_sensor, i_b]
            probe_pos = link_pos + gu.qd_transform_by_quat(probes_info.positions[i_p], link_quat)
            sd, _i_g_closest, _normal_closest = closest_query.func_closest(i_b, i_p, probe_pos, query_dist_max)
            depth = qd.max(gs.qd_float(0.0), -sd)
        elastomer_scratch.probe_depth[i_p, i_b] = depth

    if qd.static(has_direct_dilate):
        for i_s, i_b in qd.ndrange(n_sensors, B):
            _func_elastomer_compact_active_probes(i_s, i_b, elastomer_scratch, probes_info, elastomer_info)
        for i_p, i_b in qd.ndrange(total_n_probes, B):
            _func_elastomer_dilate_accumulate(
                i_slot, i_p, i_b, sensors_state, elastomer_scratch, sensors_cache_info, probes_info, elastomer_info
            )


@qd.kernel(fastcache=True)
def _kernel_elastomer_dilate(
    i_slot: int,
    dyn_state: DynState,
    sensors_state: SensorsState,
    elastomer_scratch: ElastomerScratch,
    dyn_info: DynInfo,
    sdf_info: SDFInfo,
    sensors_cache_info: SensorsCacheInfo,
    links_info: SensorsLinksInfo,
    probes_info: ProbesWithNormalInfo,
    elastomer_info: ElastomerInfo,
    has_direct_dilate: qd.template(),
):
    """Compute per-probe contact depths from track-geom SDF and accumulate non-grid dilation in one launch."""
    n_sensors = links_info.links_idx.shape[0]
    total_n_probes = probes_info.positions.shape[0]
    B = elastomer_scratch.probe_depth.shape[1]

    for i_p, i_b in qd.ndrange(total_n_probes, B):
        depth = gs.qd_float(0.0)
        if probes_info.radii[i_p] > gs.qd_float(0.0):
            i_s = probes_info.sensor_idx[i_p]
            i_l_sensor = links_info.links_idx[i_s]
            link_pos = dyn_state.links.pos[i_l_sensor, i_b]
            link_quat = dyn_state.links.quat[i_l_sensor, i_b]
            probe_pos = link_pos + gu.qd_transform_by_quat(probes_info.positions[i_p], link_quat)
            sd_min = _func_elastomer_min_sdf_over_active_geoms(
                i_b,
                elastomer_info.sensor_track_geom_start[i_s],
                elastomer_info.track_geom_idx,
                probe_pos,
                elastomer_info.sensor_track_geom_n[i_s],
                elastomer_info.track_geom_is_active,
                dyn_state,
                dyn_info,
                sdf_info,
            )
            depth = qd.max(gs.qd_float(0.0), -sd_min)
        elastomer_scratch.probe_depth[i_p, i_b] = depth

    if qd.static(has_direct_dilate):
        for i_s, i_b in qd.ndrange(n_sensors, B):
            _func_elastomer_compact_active_probes(i_s, i_b, elastomer_scratch, probes_info, elastomer_info)
        for i_p, i_b in qd.ndrange(total_n_probes, B):
            _func_elastomer_dilate_accumulate(
                i_slot, i_p, i_b, sensors_state, elastomer_scratch, sensors_cache_info, probes_info, elastomer_info
            )


@qd.kernel(fastcache=True)
def _kernel_copy_gt_to_measured_slot(i_slot: int, sensors_state: SensorsState):
    """Copy slot ``i_slot`` of the ground-truth timeline into the measured timeline."""
    for i_col, i_b in qd.ndrange(
        sensors_state.ground_truth_timeline.shape[1], sensors_state.ground_truth_timeline.shape[2]
    ):
        sensors_state.measured_timeline[i_slot, i_col, i_b] = sensors_state.ground_truth_timeline[i_slot, i_col, i_b]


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
                    self.elastomer_geoms.geoms_idx,
                    point_world,
                    self.elastomer_geoms.sensors_n_geoms[i_query],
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
    dyn_state: DynState,
    sensors_state: SensorsState,
    elastomer_scratch: ElastomerScratch,
    sensors_cache_info: SensorsCacheInfo,
    links_info: SensorsLinksInfo,
    probes_info: ProbesWithNormalInfo,
    elastomer_info: ElastomerInfo,
    bvh: SensorTrees,
    surface_query: qd.template(),
    aabb_margin: float,
    query_dist_max: float,
    eps: float,
):
    """Update surface anchors, compact active anchored points, and accumulate elastomer shear in one launch."""
    B = surface_query.surface.is_candidate.shape[1]
    n_sensors = links_info.links_idx.shape[0]
    total_n_probes = probes_info.positions.shape[0]

    for i_o, i_b in qd.ndrange(surface_query.surface.is_candidate.shape[0], B):
        surface_query.surface.is_candidate[i_o, i_b] = False

    for i_tree, i_b in qd.ndrange(elastomer_info.trees_sensor_idx.shape[0], B):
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
            i_l_sensor = links_info.links_idx[i_s]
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
    for i_o, i_b in qd.ndrange(surface_query.surface.is_candidate.shape[0], B):
        if not surface_query.surface.is_candidate[i_o, i_b]:
            surface_query.surface.is_anchored[i_o, i_b] = False
            surface_query.surface.anchor_pos_sensor[i_o, i_b] = qd.Vector.zero(gs.qd_float, 3)

    # Compact anchored point indices per (sensor, env) so the target-major loop scales with contact density
    for i_s, i_b in qd.ndrange(n_sensors, B):
        n_active = gs.qd_int(0)
        if elastomer_info.shear_scale[i_s] > gs.qd_float(0.0):
            i_o_start = elastomer_info.sensor_pc_start[i_s]
            i_o_end = i_o_start + elastomer_info.sensor_pc_n[i_s]
            for i_o in range(i_o_start, i_o_end):
                if surface_query.surface.is_anchored[i_o, i_b]:
                    elastomer_scratch.active_pc_idx[i_o_start + n_active, i_b] = i_o
                    n_active = n_active + 1
        elastomer_scratch.active_pc_count[i_s, i_b] = n_active

    # Target-major shear accumulation into slot i_slot of ground_truth_timeline (after dilation)
    for i_p, i_b in qd.ndrange(total_n_probes, B):
        i_s = probes_info.sensor_idx[i_p]
        scale = elastomer_info.shear_scale[i_s]
        if scale > gs.qd_float(0.0) and probes_info.radii[i_p] > gs.qd_float(0.0):
            lam = elastomer_info.lambda_s[i_s]
            i_cache_start = sensors_cache_info.cache_start[i_s]
            i_p_ = i_p - probes_info.sensor_probe_start[i_s]
            i_o_start = elastomer_info.sensor_pc_start[i_s]
            n_active = elastomer_scratch.active_pc_count[i_s, i_b]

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

            for i in qd.static(range(3)):
                i_col = i_cache_start + i_p_ * 3 + i
                sensors_state.ground_truth_timeline[i_slot, i_col, i_b] = (
                    sensors_state.ground_truth_timeline[i_slot, i_col, i_b] + disp[i]
                )


def _elastomer_taxel_grid_fft_dilate(
    grid_fft_meta: list[GridFFTMeta],
    grid_fft_kernels_stacked: torch.Tensor,
    grid_fft_exps: torch.Tensor,
    grid_fft_active_masks: list[torch.Tensor],
    probe_depth_buf: torch.Tensor,
    grid_fft_buffer: torch.Tensor,
    dilate_scale: torch.Tensor,
    grid_normal: torch.Tensor,
    grid_tangent_u: torch.Tensor,
    grid_tangent_v: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """
    Elastomer marker dilation via 2D FFT in the validated probe tangent basis.

    All grid sensors share the global ``grid_fft_max_n`` (= last two dims of ``grid_fft_buffer``); their
    kernels are stacked into ``grid_fft_kernels_stacked`` of shape (n_grid, 3, fft_ny, fft_nx). The four heavy
    FFTs (fft of H, fft of H**normal_exponent, ifft for Ku/Kv/Kn) thus run as batched ops over the grid-sensor
    axis, dropping
    launches from 4*n_grid to 4. The H-fill and write-back stages remain per-sensor (small Python loops over
    view/copy and per-sensor tangent decomposition). Grid axes are ``(ny, nx)`` row-major throughout (matching
    the probe flat index ``iy * nx + ix``), so no transpose is needed on either the fill or write-back side.
    """
    if len(grid_fft_meta) == 0:
        return
    B = probe_depth_buf.shape[0]
    fft_ny, fft_nx = grid_fft_buffer.shape[-2], grid_fft_buffer.shape[-1]

    # 1) Fill the active region of the (B, n_grid, fft_ny, fft_nx) depth buffer. The zero-padding region is never
    # written here and stays zero from allocation, so no per-step ``zero_()`` is needed.
    for grid_pos, meta in enumerate(grid_fft_meta):
        depth_slice = probe_depth_buf[:, meta.probe_start : meta.probe_start + meta.g_ny * meta.g_nx]
        grid_fft_buffer[:, grid_pos, : meta.g_ny, : meta.g_nx].copy_(depth_slice.view(B, meta.g_ny, meta.g_nx))

    # 2) Batched real FFTs across (B, n_grid). Inputs are real so ``rfft2`` (half spectrum) is ~2x cheaper than the
    # full complex ``fft2``. Kernels broadcast over B when multiplying.
    H_fft = torch.fft.rfft2(grid_fft_buffer)
    # The normal channel follows depth ** normal_exponent, so it convolves the per-grid powered depth field;
    # the tangential (u, v) channels stay linear in depth and convolve the raw field H.
    Hp_fft = torch.fft.rfft2(grid_fft_buffer.pow(grid_fft_exps))
    Ku_all = grid_fft_kernels_stacked[:, 0]  # (n_grid, fft_ny, fft_nx // 2 + 1) complex
    Kv_all = grid_fft_kernels_stacked[:, 1]
    Kn_all = grid_fft_kernels_stacked[:, 2]
    disp_u_all = torch.fft.irfft2(H_fft * Ku_all, s=(fft_ny, fft_nx))  # (B, n_grid, fft_ny, fft_nx)
    disp_v_all = torch.fft.irfft2(H_fft * Kv_all, s=(fft_ny, fft_nx))
    disp_n_all = torch.fft.irfft2(Hp_fft * Kn_all, s=(fft_ny, fft_nx))

    # 3) Per-sensor write-back: slice to (g_ny, g_nx), apply scale + tangent decomposition, copy
    # into the sensor's output range. Tangent vectors are per-sensor so can't trivially batch here.
    for grid_pos, meta in enumerate(grid_fft_meta):
        sensor_idx, g_ny, g_nx = meta.sensor_idx, meta.g_ny, meta.g_nx
        cache_start = meta.cache_start
        scale_s = dilate_scale[sensor_idx]
        disp_u = disp_u_all[:, grid_pos, :g_ny, :g_nx] * scale_s
        disp_v = disp_v_all[:, grid_pos, :g_ny, :g_nx] * scale_s
        disp_n = disp_n_all[:, grid_pos, :g_ny, :g_nx] * scale_s
        # (B, g_ny, g_nx) reshapes directly to the probe flat index iy*nx+ix -- no transpose.
        disp_u_flat = disp_u.reshape(B, -1)
        disp_v_flat = disp_v.reshape(B, -1)
        disp_n_flat = disp_n.reshape(B, -1)
        grid_size = g_ny * g_nx * 3
        out_block = output[:, cache_start : cache_start + grid_size]
        tangent_u = grid_tangent_u[sensor_idx]
        tangent_v = grid_tangent_v[sensor_idx]
        normal = grid_normal[sensor_idx]
        # Zero inactive filler probes (probe_radius == 0): they are non-sources, but the FFT still smears
        # neighbour dilation into their cells, so mask the per-probe write-back.
        active = grid_fft_active_masks[grid_pos]
        for i in range(3):
            out_block[:, i:grid_size:3] = (
                disp_u_flat * tangent_u[i] + disp_v_flat * tangent_v[i] + disp_n_flat * normal[i]
            ) * active


class ElastomerTaxelSensorArray(
    ViscoelasticHysteresisArrayMixin,
    ContactDepthQueryArrayMixin,
    PointCloudTactileArrayMixin,
    ProbesWithNormalSensorArrayMixin,
    RigidSensorArrayMixin,
    SimpleSensorArray[ElastomerTaxelSensorOptions, torch.Tensor],
):
    """Array of ElastomerTaxel sensors computing 3D marker displacement fields."""

    _sync_torch_transform: ClassVar[bool] = False

    def _get_return_format(self, sensor: Sensor) -> tuple[int, ...]:
        return (*sensor._probe_layout_shape, 3)

    def _get_cache_dtype(self) -> torch.dtype:
        return gs.tc_float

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

        lambda_d_list: list[float] = []
        lambda_s_list: list[float] = []
        dilate_scale_list: list[float] = []
        shear_scale_list: list[float] = []
        normal_exponent_list: list[float] = []
        compressibility_list: list[float] = []
        dilation_reg_list: list[float] = []
        shear_anchor_sd_enter_list: list[float] = []
        shear_anchor_sd_exit_list: list[float] = []
        use_grid_fft_list: list[bool] = []
        grid_normal_list: list[torch.Tensor] = []
        grid_tangent_u_list: list[torch.Tensor] = []
        grid_tangent_v_list: list[torch.Tensor] = []
        grid_fft_meta: list[GridFFTMeta] = []
        grid_fft_sizes: list[tuple[int, int]] = []

        elastomer_row = 0
        track_row = 0
        self.any_shear = False

        for i_s, sensor in enumerate(self._sensors):
            opts = sensor.options
            if sensor.link is None:
                gs.raise_exception("ElastomerTaxel must be attached to a rigid link with collision geometry.")

            e_idx, e_active = _collect_collision_geom_idx(solver, np.asarray((sensor.link_idx,), dtype=gs.np_int))
            elastomer_geom_idx_list.append(e_idx)
            elastomer_geom_active_list.append(e_active)
            sensor_elastomer_geom_start.append(elastomer_row)
            sensor_elastomer_geom_n.append(e_idx.shape[0])
            elastomer_row += e_idx.shape[0]

            with gs.indices.scope(solver), gs.indices.scope(sensor.entity):
                tracked_links_idx = tuple(
                    dict.fromkeys(link.idx for selector in opts.track_link_idx for link in selector.resolve())
                )
            t_idx, t_active = _collect_collision_geom_idx(solver, np.asarray(tracked_links_idx, dtype=gs.np_int))
            track_geom_idx_list.append(t_idx)
            track_geom_active_list.append(t_active)
            sensor_track_geom_start.append(track_row)
            sensor_track_geom_n.append(t_idx.shape[0])
            track_row += t_idx.shape[0]

            lambda_d_list.append(float(opts.lambda_d))
            lambda_s_list.append(float(opts.lambda_s))
            dilate_scale_list.append(float(opts.dilate_scale))
            shear_scale_list.append(float(opts.shear_scale))
            normal_exponent_list.append(float(opts.normal_exponent))
            if float(opts.shear_scale) > 0.0:
                self.any_shear = True

            compressibility = float(opts.compressibility)
            elastomer_thickness = float(opts.elastomer_thickness)
            if elastomer_thickness > 0.0:
                dilation_reg = elastomer_thickness
            elif sensor._use_grid_fft:
                dilation_reg = 0.5 * (float(sensor._grid_spacing[0].item()) + float(sensor._grid_spacing[1].item()))
            else:
                pos = np.asarray(opts.probe_local_pos, dtype=gs.np_float).reshape(-1, 3)
                ext = np.sort(pos.max(axis=0) - pos.min(axis=0))[::-1]
                area = float(ext[0] * ext[1]) if ext[1] > gs.EPS else float(ext[0] * ext[0])
                dilation_reg = float(np.sqrt(max(area, gs.EPS) / max(pos.shape[0], 1)))
            compressibility_list.append(compressibility)
            dilation_reg_list.append(dilation_reg)

            release_threshold = opts.contact_threshold if opts.release_threshold is None else opts.release_threshold
            shear_anchor_sd_enter_list.append(float(opts.contact_threshold))
            shear_anchor_sd_exit_list.append(-float(release_threshold))

            use_grid_fft_list.append(sensor._use_grid_fft)
            if sensor._use_grid_fft:
                ny, nx = int(sensor._probe_layout_shape[0]), int(sensor._probe_layout_shape[1])
                grid_normal_list.append(sensor._grid_normal)
                grid_tangent_u_list.append(sensor._grid_tangent_u)
                grid_tangent_v_list.append(sensor._grid_tangent_v)
                spacing_u, spacing_v = float(sensor._grid_spacing[0].item()), float(sensor._grid_spacing[1].item())
                grid_fft_meta.append(
                    GridFFTMeta(
                        sensor_idx=i_s,
                        g_ny=ny,
                        g_nx=nx,
                        probe_start=self._sensor_probe_start_list[i_s],
                        cache_start=self._sensors_cache_offset[i_s],
                        lambda_d=float(opts.lambda_d),
                        spacing_u=spacing_u,
                        spacing_v=spacing_v,
                        compressibility=compressibility,
                        dilation_reg=dilation_reg,
                        elastomer_thickness=elastomer_thickness,
                    )
                )
                grid_fft_sizes.append((next_pow2(2 * ny - 1), next_pow2(2 * nx - 1)))
            else:
                zeros3 = torch.zeros(3, dtype=gs.tc_float, device=gs.device)
                grid_normal_list.append(zeros3)
                grid_tangent_u_list.append(zeros3)
                grid_tangent_v_list.append(zeros3)

        elastomer_geom_idx = torch.cat(elastomer_geom_idx_list, dim=0)
        elastomer_geom_active_envs_mask = torch.cat(elastomer_geom_active_list, dim=0)
        track_geom_idx = torch.cat(track_geom_idx_list, dim=0)
        track_geom_active_envs_mask = torch.cat(track_geom_active_list, dim=0)

        is_raycast = self.contact_depth_query == "raycast"
        total_n_surface = self.pc_pos_link.shape[0]
        self.elastomer_info = ElastomerInfo(
            sizes={
                "sensors": n_sensors,
                "track_geoms": len(track_geom_idx),
                "pc_trees": len(self.pc_bvh.trees_sensor_idx),
                "envs": n_envs_,
            },
            unused={
                (
                    ElastomerInfo.sensor_track_geom_start,
                    ElastomerInfo.sensor_track_geom_n,
                    ElastomerInfo.track_geom_idx,
                    ElastomerInfo.track_geom_is_active,
                ): is_raycast,
            },
        )
        if not is_raycast:
            self.elastomer_info.sensor_track_geom_start.from_numpy(np.array(sensor_track_geom_start, dtype=gs.np_int))
            self.elastomer_info.sensor_track_geom_n.from_numpy(np.array(sensor_track_geom_n, dtype=gs.np_int))
            self.elastomer_info.track_geom_idx.from_numpy(tensor_to_array(track_geom_idx, dtype=gs.np_int))
            self.elastomer_info.track_geom_is_active.from_numpy(
                tensor_to_array(track_geom_active_envs_mask, dtype=gs.np_bool)
            )
        self.elastomer_info.sensor_is_grid_fft.from_numpy(np.array(use_grid_fft_list, dtype=gs.np_bool))
        self.elastomer_info.lambda_d.from_numpy(np.array(lambda_d_list, dtype=gs.np_float))
        self.elastomer_info.dilate_scale.from_numpy(np.array(dilate_scale_list, dtype=gs.np_float))
        self.elastomer_info.normal_exponent.from_numpy(np.array(normal_exponent_list, dtype=gs.np_float))
        self.elastomer_info.compressibility.from_numpy(np.array(compressibility_list, dtype=gs.np_float))
        self.elastomer_info.dilation_reg.from_numpy(np.array(dilation_reg_list, dtype=gs.np_float))
        self.elastomer_info.lambda_s.from_numpy(np.array(lambda_s_list, dtype=gs.np_float))
        self.elastomer_info.shear_scale.from_numpy(np.array(shear_scale_list, dtype=gs.np_float))
        self.elastomer_info.sensor_pc_start.from_numpy(tensor_to_array(self.sensor_pc_start, dtype=gs.np_int))
        self.elastomer_info.sensor_pc_n.from_numpy(tensor_to_array(self.sensor_pc_n, dtype=gs.np_int))
        self.elastomer_info.trees_sensor_idx.from_numpy(tensor_to_array(self.pc_bvh.trees_sensor_idx, dtype=gs.np_int))

        self.dilate_scale = qd_to_torch(self.elastomer_info.dilate_scale, copy=False)
        self.normal_exponent = qd_to_torch(self.elastomer_info.normal_exponent, copy=False)

        self.grid_normal = torch.stack(grid_normal_list, dim=0)
        self.grid_tangent_u = torch.stack(grid_tangent_u_list, dim=0)
        self.grid_tangent_v = torch.stack(grid_tangent_v_list, dim=0)
        self.grid_fft_meta = grid_fft_meta
        self.has_any_direct_dilate = len(grid_fft_meta) < n_sensors
        self.grid_fft_kernels_stacked, self.grid_fft_buffer, _ = build_grid_fft_state(
            grid_fft_meta, grid_fft_sizes, _dilate_kernel_builder, n_buffer_channels=0, batch_size=n_envs_
        )
        if grid_fft_meta:
            self.grid_fft_exps = torch.tensor(
                [normal_exponent_list[meta.sensor_idx] for meta in grid_fft_meta],
                dtype=gs.tc_float,
                device=gs.device,
            ).reshape(1, -1, 1, 1)
            self.grid_fft_active_masks = [
                (self.probe_radii[meta.probe_start : meta.probe_start + meta.g_ny * meta.g_nx] > 0.0).to(gs.tc_float)
                for meta in grid_fft_meta
            ]
        else:
            self.grid_fft_exps = torch.empty((1, 0, 1, 1), dtype=gs.tc_float, device=gs.device)
            self.grid_fft_active_masks = []

        self.elastomer_scratch = ElastomerScratch(
            sizes={
                "probes": self.total_n_probes,
                "pc_points": total_n_surface,
                "sensors": n_sensors,
                "envs": n_envs_,
            },
            unused={
                (ElastomerScratch.active_pc_idx, ElastomerScratch.active_pc_count): not self.any_shear,
                (ElastomerScratch.active_probe_idx, ElastomerScratch.active_probe_count): (
                    not self.has_any_direct_dilate
                ),
            },
        )
        self.probe_depth_buf = qd_to_torch(self.elastomer_scratch.probe_depth, transpose=True, copy=False)

        sensor_pc_n_np = tensor_to_array(self.sensor_pc_n)
        closest_queries = []
        if is_raycast:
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
                sensors_idx = np.repeat(np.arange(n_sensors), sensors_n_geoms)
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
        if self.any_shear:
            elastomer_geoms = ElastomerGeoms(
                sizes=dict(
                    elastomer_sensors=n_sensors,
                    elastomer_geoms=len(elastomer_geom_idx),
                    envs=n_envs_,
                )
            )
            for elastomer_field, values in (
                (elastomer_geoms.sensors_geom_start, np.array(sensor_elastomer_geom_start, dtype=gs.np_int)),
                (elastomer_geoms.sensors_n_geoms, np.array(sensor_elastomer_geom_n, dtype=gs.np_int)),
                (elastomer_geoms.sensors_sd_enter, np.array(shear_anchor_sd_enter_list, dtype=gs.np_float)),
                (elastomer_geoms.sensors_sd_exit, np.array(shear_anchor_sd_exit_list, dtype=gs.np_float)),
                (elastomer_geoms.geoms_idx, tensor_to_array(elastomer_geom_idx, dtype=gs.np_int)),
                (elastomer_geoms.geoms_is_active, tensor_to_array(elastomer_geom_active_envs_mask, dtype=gs.np_bool)),
            ):
                elastomer_field.from_numpy(values)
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
        # Only the hysteresis flag needs clearing on env reset. probe_depth is overwritten every step;
        # surface_pos/anchor/depth are only consumed where is_anchored=True so clearing it invalidates them.
        if self.surface_query is not None:
            envs_mask = indices_to_mask(slice(None) if envs_idx is None else envs_idx)
            surface_is_anchored = qd_to_torch(self.surface_query.surface.is_anchored, transpose=True, copy=False)
            surface_is_anchored[envs_mask] = False
            # The next kernel reads the buffer, written on the torch stream
            if gs.backend == gs.metal:
                torch.mps.synchronize()

    def _apply_transform(self, data: torch.Tensor, timeline: "TensorRingBuffer", *, is_measured: bool) -> None:
        super()._apply_transform(data, timeline, is_measured=is_measured)
        if not is_measured or not self.has_any_probe_gain:
            return
        if gs.backend == gs.metal:
            qd.sync()
        # ElastomerTaxel's kernel writes a single output used for both GT and measured, so per-probe gain is applied
        # here as a post-step multiplication on the measured branch only.
        gain_per_col = self.probe_gains[:, self.cache_col_probe_idx]
        data.mul_(gain_per_col)
        if gs.backend == gs.metal:
            torch.mps.synchronize()

    def _update_current_timestep_data(self, ground_truth_slot_0: torch.Tensor, measured_slot_0: torch.Tensor) -> None:
        solver = self.solver
        i_slot = int(self._measured_timeline.idx)
        if self.contact_depth_query == "sdf":
            _kernel_elastomer_dilate(
                i_slot,
                solver.dyn_state,
                self.sensors_state,
                self.elastomer_scratch,
                solver.dyn_info,
                solver.collider.sdf.sdf_info,
                self.sensors_cache_info,
                self.links_info,
                self.probes_info,
                self.elastomer_info,
                has_direct_dilate=self.has_any_direct_dilate,
            )
        else:
            _kernel_elastomer_dilate_bvh(
                i_slot,
                solver.dyn_state,
                self.sensors_state,
                self.elastomer_scratch,
                self.sensors_cache_info,
                self.links_info,
                self.probes_info,
                self.elastomer_info,
                self.closest_query,
                _ELASTOMER_RAYCAST_QUERY_DIST_MAX,
                has_direct_dilate=self.has_any_direct_dilate,
            )
        if self.grid_fft_meta:
            if gs.backend == gs.metal:
                qd.sync()
            # FFT runs after the qd dilate kernel: on Metal, write-only kernel outputs zero unwritten slots on copy-back,
            # which would erase the grid range the FFT just wrote.
            _elastomer_taxel_grid_fft_dilate(
                self.grid_fft_meta,
                self.grid_fft_kernels_stacked,
                self.grid_fft_exps,
                self.grid_fft_active_masks,
                self.probe_depth_buf,
                self.grid_fft_buffer,
                self.dilate_scale,
                self.grid_normal,
                self.grid_tangent_u,
                self.grid_tangent_v,
                ground_truth_slot_0,
            )
            if gs.backend == gs.metal:
                torch.mps.synchronize()
        if self.any_shear:
            _kernel_elastomer_shear(
                i_slot,
                solver.dyn_state,
                self.sensors_state,
                self.elastomer_scratch,
                self.sensors_cache_info,
                self.links_info,
                self.probes_info,
                self.elastomer_info,
                self.pc_bvh.sensor_trees,
                self.surface_query,
                _ELASTOMER_QUERY_AABB_MARGIN,
                _ELASTOMER_RAYCAST_QUERY_DIST_MAX,
                gs.EPS,
            )
        _kernel_copy_gt_to_measured_slot(i_slot, self.sensors_state)

    def _update_markers(self, i_s: int, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        sensor = self._sensors[i_s]
        disp = sensor.read_ground_truth(envs_idx)
        # The depths follow the configuration
        invalidated_by = {self.solver: (StateChange.GEOMETRY,), sensor: (StateChange.MODEL,)}
        return self._update_probes_markers(
            i_s, markers, envs_idx, is_contact=torch.linalg.norm(disp, dim=-1) >= gs.EPS, invalidated_by=invalidated_by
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
        # FFT-grid eligibility check (flat pos/normals are already populated by the base mixins).
        self._is_grid = len(self._probe_layout_shape) == 2
        _, _, self._use_grid_fft, is_grid_regular, grid_normal, grid_tangent_u, grid_tangent_v, grid_spacing = (
            normalize_grid_probe_layout(
                np.asarray(options.probe_local_pos, dtype=gs.np_float),
                np.asarray(options.probe_local_normal, dtype=gs.np_float),
                self._is_grid,
            )
        )
        self._grid_normal = torch.tensor(grid_normal, dtype=gs.tc_float, device=gs.device)
        self._grid_tangent_u = torch.tensor(grid_tangent_u, dtype=gs.tc_float, device=gs.device)
        self._grid_tangent_v = torch.tensor(grid_tangent_v, dtype=gs.tc_float, device=gs.device)
        self._grid_spacing = torch.tensor(grid_spacing, dtype=gs.tc_float, device=gs.device)

        if self._use_grid_fft and not is_grid_regular:
            gs.logger.warning(
                "ElastomerTaxel grid is not strictly regular (uniform spacing, uniform normals, orthogonal "
                "tangents); FFT dilation will use averaged spacing and normal as a best-fit approximation."
            )
