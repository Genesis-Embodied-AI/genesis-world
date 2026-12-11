import dataclasses
import math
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
from genesis.utils.data import ENVS, Data, DataKind, Size, field
from genesis.utils.misc import concat_with_tensor, make_tensor_field, qd_to_torch, tensor_to_array
from genesis.utils.point_cloud import sample_mesh_point_cloud
from genesis.utils.raycast_qd import CandidateGeoms, ClosestQuery, func_sphere_intersects_aabb
from genesis.utils.sdf import SDFInfo

from .base_sensor import (
    RigidSensorMetadataMixin,
    RigidSensorMixin,
    SimpleSensor,
    SimpleSensorMetadata,
    func_sensor_link_motion,
    func_sensor_link_pose,
)
from .probe import (
    ProbeSensorMetadataMixin,
    ProbeSensorMixin,
    ProbesWithNormalSensorMetadataMixin,
    ProbesWithNormalSensorMixin,
    func_noised_probe_radius,
    get_measured_bufs,
)
from .raycaster import RaycastContext
from .tactile_shared import (
    BVHMetadata,
    SensorTrees,
    ContactDepthQueryMetadataMixin,
    ContactDepthQuerySensorMixin,
    GridFFTConvMetadataMixin,
    SpatialCrosstalkMetadataMixin,
    SpatialCrosstalkMixin,
    ViscoelasticHysteresisMetadataMixin,
    ViscoelasticHysteresisMixin,
    func_vec3_at,
    get_geoms_mesh,
    next_pow2,
    normalize_grid_probe_layout,
    register_grid_fft_sensor,
)

# Conservative cap for global-BVH closest-point walks in raycast mode. Points farther than this from every candidate
# triangle map to depth = 0 (so the elastomer "out of contact" branch fires). Sized to cover realistic elastomer
# penetrations -- bumping it widens BVH traversal cost but doesn't change correctness for in-contact probes.
_ELASTOMER_RAYCAST_QUERY_DIST_MAX = 0.1

if TYPE_CHECKING:
    from genesis.options.sensors import SensorOptions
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
    trees_sensor_idx: torch.Tensor = make_tensor_field((0,), dtype_factory=lambda: gs.tc_int)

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
        sensor_idx = torch.full((len(links_idx),), self.sensors_tree_start.shape[0], dtype=gs.tc_int, device=gs.device)
        self.trees_sensor_idx = concat_with_tensor(self.trees_sensor_idx, sensor_idx, expand=(len(links_idx),))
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
    probes_sensor_idx: qd.types.ndarray(),
    sensors_link_idx: qd.types.ndarray(),
    sensors_cache_start: qd.types.ndarray(),
    sensors_probe_start: qd.types.ndarray(),
    probes_pos_local: qd.types.ndarray(),
    probes_normal_local: qd.types.ndarray(),
    sensors_n_probes: qd.types.ndarray(),
    bvh: SensorTrees,
    proximity_query: qd.template(),
    probes_radius: qd.types.ndarray(),
    probes_radius_noise: qd.types.ndarray(),
    probes_gain: qd.types.ndarray(),
    stiffness: qd.types.ndarray(),
    shear_coupling: qd.types.ndarray(),
    twist_scalar: qd.types.ndarray(),
    proximity_density_scale: qd.types.ndarray(),
    output_gt: qd.types.ndarray(),
    output_measured: qd.types.ndarray(),
    taxel_signal_buf: qd.types.ndarray(),
    dyn_state: DynState,
    eps: float,
):
    total_n_probes = probes_pos_local.shape[0]
    B = output_gt.shape[-1]

    for i_p, i_b in qd.ndrange(total_n_probes, B):
        i_s = probes_sensor_idx[i_p]
        i_l_sensor = sensors_link_idx[i_s]
        sensor_pos, sensor_quat = func_sensor_link_pose(i_l_sensor, i_b, dyn_state.links)

        stiffness_i = stiffness[i_s]
        shear_coupling_i = shear_coupling[i_s]
        twist_scalar_i = twist_scalar[i_s]
        dens = proximity_density_scale[i_s, i_b]
        n_probes = sensors_n_probes[i_s]
        i_cache_start = sensors_cache_start[i_s]
        i_p_ = i_p - sensors_probe_start[i_s]

        sensor_vel, sensor_ang, _, _, sensor_com = func_sensor_link_motion(i_l_sensor, i_b, dyn_state.links)

        probe_pos_local = func_vec3_at(i_p, probes_pos_local)
        probe_pos = sensor_pos + gu.qd_transform_by_quat(probe_pos_local, sensor_quat)

        normal_local = func_vec3_at(i_p, probes_normal_local)
        normal_world = gu.qd_transform_by_quat(normal_local, sensor_quat)
        normal_norm = qd.sqrt(normal_world.dot(normal_world)) + eps
        normal = normal_world / normal_norm

        radius_gt = probes_radius[i_p]
        probe_radius_noise = probes_radius_noise[i_p]
        has_noised_radius = probe_radius_noise > eps
        radius_m = radius_gt
        if has_noised_radius:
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
        gain_m = probes_gain[i_b, i_p]
        pressure_sum_m_gained = pressure_sum_m * gain_m
        pressure_vel_sum_m_gained = pressure_vel_sum_m * gain_m

        taxel_signal_buf[i_p, i_b] = pressure_sum_m_gained

        # Lever arm from the sensor link origin to the taxel, in world frame.
        lever_world = probe_pos - sensor_pos

        force_world_gt = qd.Vector.zero(gs.qd_float, 3)
        for i in qd.static(range(3)):
            force_world_gt[i] = stiffness_i * dens * pressure_sum_gt * normal[i]
        if shear_coupling_i > eps:
            for i in qd.static(range(3)):
                force_world_gt[i] = force_world_gt[i] + shear_coupling_i * dens * pressure_vel_sum_gt[i]

        # Torque is the moment of the full force about the sensor link origin, minus a spin term along the normal
        # driven by the relative twist rate.
        torque_world_gt = lever_world.cross(force_world_gt)
        for i in qd.static(range(3)):
            torque_world_gt[i] = torque_world_gt[i] - normal[i] * (twist_scalar_i * omega_n_gt)

        force_link_gt = gu.qd_inv_transform_by_quat(force_world_gt, sensor_quat)
        torque_link_gt = gu.qd_inv_transform_by_quat(torque_world_gt, sensor_quat)

        force_world_measured = qd.Vector.zero(gs.qd_float, 3)
        for i in qd.static(range(3)):
            force_world_measured[i] = stiffness_i * dens * pressure_sum_m_gained * normal[i]
        if shear_coupling_i > eps:
            for i in qd.static(range(3)):
                force_world_measured[i] = (
                    force_world_measured[i] + shear_coupling_i * dens * pressure_vel_sum_m_gained[i]
                )

        torque_world_measured = lever_world.cross(force_world_measured)
        for i in qd.static(range(3)):
            torque_world_measured[i] = torque_world_measured[i] - normal[i] * (twist_scalar_i * omega_n_m)

        force_link_measured = gu.qd_inv_transform_by_quat(force_world_measured, sensor_quat)
        torque_link_measured = gu.qd_inv_transform_by_quat(torque_world_measured, sensor_quat)

        i_cache_force_start = i_cache_start + i_p_ * 3
        i_cache_torque_start = i_cache_start + n_probes * 3 + i_p_ * 3
        for i in qd.static(range(3)):
            output_gt[i_cache_force_start + i, i_b] = force_link_gt[i]
        for i in qd.static(range(3)):
            output_gt[i_cache_torque_start + i, i_b] = torque_link_gt[i]
        for i in qd.static(range(3)):
            output_measured[i_cache_force_start + i, i_b] = force_link_measured[i]
        for i in qd.static(range(3)):
            output_measured[i_cache_torque_start + i, i_b] = torque_link_measured[i]


@dataclass
class PointCloudTactileSharedMetadata(ProbeSensorMetadataMixin, RigidSensorMetadataMixin, SimpleSensorMetadata):
    """Shared sensor-manager state for point-cloud-tracked tactile sensors (probes + merged track PC)."""

    pc_link_idx: torch.Tensor = make_tensor_field((0,), dtype_factory=lambda: gs.tc_int)
    pc_pos_link: torch.Tensor = make_tensor_field((0, 3))
    pc_normal_link: torch.Tensor = make_tensor_field((0, 3))
    pc_active_envs_mask: torch.Tensor = make_tensor_field((0, 0), dtype_factory=lambda: gs.tc_bool)
    sensor_pc_start: torch.Tensor = make_tensor_field((0,), dtype_factory=lambda: gs.tc_int)
    sensor_pc_n: torch.Tensor = make_tensor_field((0,), dtype_factory=lambda: gs.tc_int)
    pc_bvh: PointCloudBVH = dataclasses.field(default_factory=PointCloudBVH)
    # The tracked points of every sensor, built with the trees once the last sensor of the class is built
    points: PointCloudPoints | None = None


class PointCloudTactileSensorMixin[PointCloudTactileSensorMetadataMixinT: PointCloudTactileSharedMetadata](
    ProbeSensorMixin[PointCloudTactileSensorMetadataMixinT]
):
    def __init__(self, options: "SensorOptions"):
        super().__init__(options)
        # The tracked links the points of the sensor are on, the rank of the link of each point among them, the points
        # in the frame of their link, and whether each environment holds each point.
        self._debug_pc_links_idx: torch.Tensor | None = None
        self._debug_pc_links_rank: torch.Tensor | None = None
        self._debug_pc_pos_local: torch.Tensor | None = None
        self._debug_pc_is_active: torch.Tensor | None = None

    @gs.assert_unbuilt
    def build(self):
        super().build()

        pc_start_row = self._shared_metadata.pc_pos_link.shape[0]
        with gs.indices.scope(self._shared_metadata.solver), gs.indices.scope(self.entity):
            tracked_links_idx = tuple(
                dict.fromkeys(link.idx for selector in self._options.track_link_idx for link in selector.resolve())
            )
        idx_cat, pos_cat, nrm_cat, active_cat = _sample_track_links_point_cloud_tensors(
            self._shared_metadata.solver,
            np.asarray(tracked_links_idx, dtype=gs.np_int),
            self._options.n_sample_points,
            self._options.use_visual_mesh,
        )
        self._shared_metadata.pc_link_idx = concat_with_tensor(
            self._shared_metadata.pc_link_idx, idx_cat, expand=(idx_cat.shape[0],)
        )
        self._shared_metadata.pc_pos_link = concat_with_tensor(
            self._shared_metadata.pc_pos_link, pos_cat, expand=(pos_cat.shape[0], 3)
        )
        self._shared_metadata.pc_normal_link = concat_with_tensor(
            self._shared_metadata.pc_normal_link, nrm_cat, expand=(nrm_cat.shape[0], 3)
        )
        self._shared_metadata.pc_active_envs_mask = concat_with_tensor(
            self._shared_metadata.pc_active_envs_mask, active_cat
        )
        self._shared_metadata.sensor_pc_start = concat_with_tensor(
            self._shared_metadata.sensor_pc_start, pc_start_row, expand=(1,)
        )
        self._shared_metadata.sensor_pc_n = concat_with_tensor(
            self._shared_metadata.sensor_pc_n, self._shared_metadata.pc_pos_link.shape[0] - pc_start_row, expand=(1,)
        )

        # BVH growth follows pc_pos_link growth in lockstep: the leaves of the trees follow the rows of the points
        self._shared_metadata.pc_bvh.append_sensor(idx_cat, pos_cat)
        if self._idx == len(self._manager._sensors_by_type[type(self)]) - 1:
            self._shared_metadata.pc_bvh.build()
            n_points, B = self._shared_metadata.pc_active_envs_mask.shape
            points = PointCloudPoints(sizes=dict(pc_points=n_points, envs=B))
            points.pos_link.from_numpy(tensor_to_array(self._shared_metadata.pc_pos_link))
            points.is_active.from_numpy(tensor_to_array(self._shared_metadata.pc_active_envs_mask))
            self._shared_metadata.points = points

    def _update_probes_markers(
        self,
        markers: tuple[Shape, ...],
        envs_idx: torch.Tensor | None,
        is_contact: torch.Tensor | None,
        invalidated_by: dict[TrackableMixin, tuple[StateChange, ...]],
    ) -> tuple[Points, ...]:
        # The points of the point cloud of the tracked links follow the markers of the probes
        if markers:
            pc_marker = markers[-1]
        else:
            pc_start = int(self._shared_metadata.sensor_pc_start[self._idx])
            pc_slice = slice(pc_start, pc_start + int(self._shared_metadata.sensor_pc_n[self._idx]))
            self._debug_pc_links_idx, self._debug_pc_links_rank = torch.unique(
                self._shared_metadata.pc_link_idx[pc_slice], return_inverse=True
            )
            self._debug_pc_pos_local = self._shared_metadata.pc_pos_link[pc_slice].clone()
            self._debug_pc_is_active = self._shared_metadata.pc_active_envs_mask[pc_slice].T.clone()
            pc_marker = Points(
                torch.zeros((*self._debug_pc_is_active.shape, 3), dtype=gs.tc_float, device=gs.device),
                self._options.debug_point_cloud_radius,
                self._options.debug_point_cloud_color,
                is_active=torch.zeros_like(self._debug_pc_is_active),
                invalidated_by={self._shared_metadata.solver: (StateChange.GEOMETRY,), self: (StateChange.MODEL,)},
            )
        solver = self._shared_metadata.solver
        links_pos = solver.get_links_pos(self._debug_pc_links_idx, envs_idx)
        links_quat = solver.get_links_quat(self._debug_pc_links_idx, envs_idx)
        pc_pos, pc_is_active = pc_marker.pos, pc_marker.is_active
        pc_pos[envs_idx] = gu.transform_by_trans_quat(
            self._debug_pc_pos_local,
            links_pos[..., self._debug_pc_links_rank, :],
            links_quat[..., self._debug_pc_links_rank, :],
        )
        pc_is_active[envs_idx] = self._debug_pc_is_active[envs_idx]
        return (*super()._update_probes_markers(markers[:-1], envs_idx, is_contact, invalidated_by), pc_marker)


class ProximityTaxelReturnType(NamedTuple):
    """Per-taxel estimates in link-local frame."""

    force: torch.Tensor
    torque: torch.Tensor


@dataclass
class ProximityTaxelMetadata(
    ViscoelasticHysteresisMetadataMixin,
    SpatialCrosstalkMetadataMixin,
    PointCloudTactileSharedMetadata,
    ProbesWithNormalSensorMetadataMixin,
):
    stiffness: torch.Tensor = make_tensor_field((0,))
    shear_coupling: torch.Tensor = make_tensor_field((0,))
    twist_scalar: torch.Tensor = make_tensor_field((0,))
    proximity_density_scale: torch.Tensor = make_tensor_field((0, 0))
    taxel_signal_buf: torch.Tensor = make_tensor_field((0, 0))
    # The query of the points within the radius of each taxel, built once the last sensor of the class is built
    proximity_query: ProximityPoints | None = None


class ProximityTaxelSensor(
    ViscoelasticHysteresisMixin[ProximityTaxelMetadata],
    SpatialCrosstalkMixin[ProximityTaxelMetadata],
    PointCloudTactileSensorMixin[ProximityTaxelMetadata],
    ProbesWithNormalSensorMixin[ProximityTaxelMetadata],
    RigidSensorMixin[ProximityTaxelMetadata],
    SimpleSensor[ProximityTaxelOptions, None, ProximityTaxelMetadata, ProximityTaxelReturnType],
):
    """Spherical point-cloud taxels: per-taxel force and torque in link-local frame vs tracked meshes."""

    # Two channel groups: force xyz followed by torque xyz (probe-major within each group).
    _taxel_channel_groups: int = 2

    def __init__(self, options: ProximityTaxelOptions):
        super().__init__(options)
        # Resolve the grid frame for spatial crosstalk (flat pos/normals are already populated by the base mixins).
        self._setup_crosstalk_grid(options)

    @gs.assert_unbuilt
    def build(self):
        super().build()
        if self._options.is_crosstalk_enabled and self._use_grid_crosstalk:
            self._register_crosstalk()
        self._shared_metadata.stiffness = concat_with_tensor(
            self._shared_metadata.stiffness, float(self._options.stiffness), expand=(1,)
        )
        self._shared_metadata.shear_coupling = concat_with_tensor(
            self._shared_metadata.shear_coupling, float(self._options.shear_coupling), expand=(1,)
        )
        self._shared_metadata.twist_scalar = concat_with_tensor(
            self._shared_metadata.twist_scalar, float(self._options.twist_scalar), expand=(1,)
        )
        pc_start = self._shared_metadata.sensor_pc_start[-1].item()
        pc_end = pc_start + self._shared_metadata.sensor_pc_n[-1].item()
        active_count = (
            self._shared_metadata.pc_active_envs_mask[pc_start:pc_end].sum(dim=0).clamp_min(1).to(dtype=gs.tc_float)
        )
        self._shared_metadata.proximity_density_scale = concat_with_tensor(
            self._shared_metadata.proximity_density_scale,
            self._options.density_scalar / active_count,
            expand=(1, self._manager.n_envs_),
        )
        self._shared_metadata.taxel_signal_buf = torch.zeros(
            (self._shared_metadata.total_n_probes, self._manager.n_envs_), dtype=gs.tc_float, device=gs.device
        )
        if self._idx == len(self._manager._sensors_by_type[type(self)]) - 1:
            sums = ProximitySums(sizes=dict(taxels=self._shared_metadata.total_n_probes, envs=self._manager.n_envs_))
            self._shared_metadata.proximity_query = ProximityPoints(
                self._shared_metadata.points, sums, self._shared_metadata.solver.rigid_info.EPS
            )

    def _get_return_format(self) -> tuple[tuple[int, ...], ...]:
        shape = (*self._probe_layout_shape, 3)
        return shape, shape

    @classmethod
    def _get_cache_dtype(cls) -> torch.dtype:
        return gs.tc_float

    @classmethod
    def reset(cls, shared_metadata: ProximityTaxelMetadata, shared_ground_truth_cache: torch.Tensor, envs_idx):
        super().reset(shared_metadata, shared_ground_truth_cache, envs_idx)
        shared_metadata.taxel_signal_buf[:, envs_idx] = 0.0

    @classmethod
    def _update_current_timestep_data(
        cls,
        shared_context: None,
        shared_metadata: ProximityTaxelMetadata,
        current_ground_truth_data_T: torch.Tensor,
        ground_truth_data_timeline: "TensorRingBuffer | None",
        measured_data_timeline: "TensorRingBuffer",
    ):
        solver = shared_metadata.solver
        measured, measured_cols_b = get_measured_bufs(
            shared_metadata, current_ground_truth_data_T, measured_data_timeline
        )
        bvh = shared_metadata.pc_bvh
        _kernel_point_cloud_proximity_taxel_bvh(
            shared_metadata.probe_sensor_idx,
            shared_metadata.links_idx,
            shared_metadata.sensor_cache_start,
            shared_metadata.sensor_probe_start,
            shared_metadata.probe_positions,
            shared_metadata.probe_local_normal,
            shared_metadata.n_probes_per_sensor,
            bvh.sensor_trees,
            shared_metadata.proximity_query,
            shared_metadata.probe_radii,
            shared_metadata.probe_radii_noise,
            shared_metadata.probe_gains,
            shared_metadata.stiffness,
            shared_metadata.shear_coupling,
            shared_metadata.twist_scalar,
            shared_metadata.proximity_density_scale,
            current_ground_truth_data_T,
            measured_cols_b,
            shared_metadata.taxel_signal_buf,
            solver.dyn_state,
            gs.EPS,
        )
        if ground_truth_data_timeline is not None:
            ground_truth_data_timeline.at(0, copy=False).copy_(current_ground_truth_data_T.T)
        measured.copy_(measured_cols_b.T)

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        probes_slice = slice(self._probe_start_idx, self._probe_start_idx + self._n_probes)
        taxel_signal = self._shared_metadata.taxel_signal_buf[probes_slice, self._sanitize_envs_idx(envs_idx)]
        # The forces follow the configuration and the relative velocities
        invalidated_by = {
            self._shared_metadata.solver: (StateChange.GEOMETRY, StateChange.DYNAMICS),
            self: (StateChange.MODEL,),
        }
        return self._update_probes_markers(
            markers, envs_idx, is_contact=taxel_signal.T >= gs.EPS, invalidated_by=invalidated_by
        )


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
    signed_dist_min = float(1.0e6)
    i_g_end = i_g_start + n_geoms
    for i_g_ in range(i_g_start, i_g_end):
        if not geoms_is_active[i_g_, i_b]:
            continue
        i_g = geoms_idx[i_g_]
        # AABB pre-cull: the geom is fully contained in its world AABB, so a point strictly outside
        # the AABB has sdf > 0 and can't be the min when any other geom contains the point. If no
        # geom contains the point, signed_dist_min stays at 1.0e6 -- callers map that to depth=0 and the
        # surface-state "exit" branch (sdf > sdf_exit), both correct.
        amin = dyn_state.geoms.aabb_min[i_g, i_b]
        amax = dyn_state.geoms.aabb_max[i_g, i_b]
        if (
            point_world[0] < amin[0]
            or point_world[0] > amax[0]
            or point_world[1] < amin[1]
            or point_world[1] > amax[1]
            or point_world[2] < amin[2]
            or point_world[2] > amax[2]
        ):
            continue
        signed_dist = sdf.sdf_func_world(i_g, i_b, point_world, dyn_state.geoms, dyn_info.geoms, sdf_info)
        if signed_dist < signed_dist_min:
            signed_dist_min = signed_dist
    return signed_dist_min


@qd.func
def _func_elastomer_tangent(vec: qd.types.vector(3), normal: qd.types.vector(3)) -> qd.types.vector(3):
    return vec - normal * vec.dot(normal)


@qd.func
def _func_elastomer_update_surface_anchor(
    i_b: int,
    i_o: int,
    signed_dist: float,
    point_sensor: qd.types.vector(3),
    sd_enter: float,
    sd_exit: float,
    surface: SurfaceState,
):
    if signed_dist > sd_exit:
        surface.is_anchored[i_o, i_b] = False
        surface.anchor_pos_sensor[i_o, i_b] = qd.Vector.zero(gs.qd_float, 3)
    elif (not surface.is_anchored[i_o, i_b]) and signed_dist < -sd_enter:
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


# Fastcache stays off for a kernel taking a visitor or a target (see RaycastTarget)
@qd.kernel
def _kernel_elastomer_probe_depth_bvh(
    probes_sensor_idx: qd.types.ndarray(),
    sensors_link_idx: qd.types.ndarray(),
    probes_pos_local: qd.types.ndarray(),
    probes_radius: qd.types.ndarray(),
    probe_depth_buf: qd.types.ndarray(),
    closest_query: qd.template(),
    dyn_state: DynState,
    query_dist_max: float,
):
    """
    Per-probe contact depth from the closest triangle of the collision geoms of the rigid solver that
    are candidates of the tracked geoms of its sensor (see ClosestTriangles).

    Mirrors ``_kernel_elastomer_probe_depth``'s output contract (write into ``probe_depth_buf``); the dilate
    accumulator consumes the same buffer downstream. A probe farther than ``query_dist_max`` from every candidate
    triangle reads as outside.
    """
    total_n_probes = probes_pos_local.shape[0]
    B = probe_depth_buf.shape[0]

    for i_b, i_p in qd.ndrange(B, total_n_probes):
        if probes_radius[i_p] <= gs.qd_float(0.0):
            probe_depth_buf[i_b, i_p] = gs.qd_float(0.0)
            continue
        i_s = probes_sensor_idx[i_p]
        i_l_sensor = sensors_link_idx[i_s]
        link_pos = dyn_state.links.pos[i_l_sensor, i_b]
        link_quat = dyn_state.links.quat[i_l_sensor, i_b]
        probe_pos = link_pos + gu.qd_transform_by_quat(func_vec3_at(i_p, probes_pos_local), link_quat)
        signed_dist, _i_g_closest, _normal_closest = closest_query.func_closest(i_b, i_p, probe_pos, query_dist_max)
        probe_depth_buf[i_b, i_p] = qd.max(gs.qd_float(0.0), -signed_dist)


@qd.kernel(fastcache=True)
def _kernel_elastomer_probe_depth(
    probes_sensor_idx: qd.types.ndarray(),
    sensors_link_idx: qd.types.ndarray(),
    sensors_track_geom_start: qd.types.ndarray(),
    track_geoms_idx: qd.types.ndarray(),
    probes_pos_local: qd.types.ndarray(),
    probes_radius: qd.types.ndarray(),
    sensors_n_track_geoms: qd.types.ndarray(),
    track_geoms_is_active: qd.types.ndarray(),
    probe_depth_buf: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    sdf_info: SDFInfo,
):
    """Per-probe contact depth from track-geom SDF, parallel over (env, probe).

    Writes only ``probe_depth_buf``; dilate accumulation is split into a separate target-major kernel that runs
    without atomics.
    """
    total_n_probes = probes_pos_local.shape[0]
    B = probe_depth_buf.shape[0]

    for i_b, i_p in qd.ndrange(B, total_n_probes):
        # Inactive filler probe: no SDF query, contributes no dilation.
        if probes_radius[i_p] <= gs.qd_float(0.0):
            probe_depth_buf[i_b, i_p] = gs.qd_float(0.0)
            continue
        i_s = probes_sensor_idx[i_p]
        i_l_sensor = sensors_link_idx[i_s]
        link_pos = dyn_state.links.pos[i_l_sensor, i_b]
        link_quat = dyn_state.links.quat[i_l_sensor, i_b]
        probe_pos_local = func_vec3_at(i_p, probes_pos_local)
        probe_pos = link_pos + gu.qd_transform_by_quat(probe_pos_local, link_quat)

        signed_dist_min = _func_elastomer_min_sdf_over_active_geoms(
            i_b,
            sensors_track_geom_start[i_s],
            track_geoms_idx,
            probe_pos,
            sensors_n_track_geoms[i_s],
            track_geoms_is_active,
            dyn_state,
            dyn_info,
            sdf_info,
        )

        probe_depth_buf[i_b, i_p] = qd.max(gs.qd_float(0.0), -signed_dist_min)


@qd.kernel(fastcache=True)
def _kernel_elastomer_dilate_accumulate(
    probes_sensor_idx: qd.types.ndarray(),
    sensors_cache_start: qd.types.ndarray(),
    sensors_probe_start: qd.types.ndarray(),
    sensors_is_grid_fft: qd.types.ndarray(),
    probes_pos_local: qd.types.ndarray(),
    probes_normal_local: qd.types.ndarray(),
    probes_radius: qd.types.ndarray(),
    sensors_n_probes: qd.types.ndarray(),
    lambda_d: qd.types.ndarray(),
    dilate_scale: qd.types.ndarray(),
    normal_exponent: qd.types.ndarray(),
    compressibility: qd.types.ndarray(),
    dilation_reg: qd.types.ndarray(),
    probe_depth_buf: qd.types.ndarray(),
    output: qd.types.ndarray(),
):
    """Target-major dilate accumulator for non-grid sensors.

    Each (env, target_probe) thread sums Gaussian contributions from every in-contact source probe of its sensor
    into a register and writes once -- no atomic_add. Grid sensors are skipped (FFT path handles them). Output write
    is an OVERWRITE because output was pre-zeroed at step start and no other writer touches a non-grid sensor's range
    before shear-accumulate.
    """
    total_n_probes = probes_pos_local.shape[0]
    B = probe_depth_buf.shape[0]

    for i_b, i_p in qd.ndrange(B, total_n_probes):
        i_s = probes_sensor_idx[i_p]
        if sensors_is_grid_fft[i_s]:
            continue
        n_probes = sensors_n_probes[i_s]
        i_p_start = sensors_probe_start[i_s]
        i_cache_start = sensors_cache_start[i_s]
        lam = lambda_d[i_s]
        scale = dilate_scale[i_s]
        normal_exponent_i = normal_exponent[i_s]
        compressibility_i = compressibility[i_s]
        dilation_reg_i = dilation_reg[i_s]
        i_p_ = i_p - i_p_start

        # Inactive filler probe: reads zero, no dilation accumulated.
        if probes_radius[i_p] <= gs.qd_float(0.0):
            for i in qd.static(range(3)):
                output[i_cache_start + i_p_ * 3 + i, i_b] = gs.qd_float(0.0)
            continue

        target_local = func_vec3_at(i_p, probes_pos_local)
        target_normal = func_vec3_at(i_p, probes_normal_local)

        disp = qd.Vector.zero(gs.qd_float, 3)
        for j_p_ in range(n_probes):
            j_p = i_p_start + j_p_
            src_depth = probe_depth_buf[i_b, j_p]
            if src_depth <= gs.qd_float(0.0):
                continue
            contribution = _func_elastomer_direct_dilate_contribution(
                func_vec3_at(j_p, probes_pos_local),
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
                disp[i] = disp[i] + contribution[i]

        for i in qd.static(range(3)):
            output[i_cache_start + i_p_ * 3 + i, i_b] = disp[i]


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
            signed_dist_min = gs.qd_float(0.0)
            if qd.static(self.is_raycast):
                signed_dist_min, _i_g_closest, _normal_closest = self.closest_query.func_closest(
                    i_b, i_elem, point_world, radius=query.radius
                )
            else:
                signed_dist_min = _func_elastomer_min_sdf_over_active_geoms(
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
            self.surface.depth[i_elem, i_b] = qd.max(0.0, -signed_dist_min)
            _func_elastomer_update_surface_anchor(
                i_b,
                i_elem,
                signed_dist_min,
                point_sensor,
                self.elastomer_geoms.sensors_sd_enter[i_query],
                self.elastomer_geoms.sensors_sd_exit[i_query],
                self.surface,
            )
        return bound


# Fastcache stays off for a kernel taking a visitor or a target (see RaycastTarget)
@qd.kernel
def _kernel_elastomer_surface_state(
    sensors_link_idx: qd.types.ndarray(),
    trees_sensor_idx: qd.types.ndarray(),
    bvh: SensorTrees,
    surface_query: qd.template(),
    dyn_state: DynState,
    aabb_margin: float,
    query_dist_max: float,
):
    """Write the surface state of the active points near the elastomer geoms of their sensor in every environment,
    the state of the other points being released.

    The box of the points of each tree is the union of the boxes of the active elastomer geoms of its sensor, grown by
    its release threshold and a margin so that any point whose signed distance lies below that threshold is inside,
    then taken into the frame of the tracked link of the tree (see SurfacePoints).
    """
    for i_o, i_b in qd.ndrange(
        surface_query.surface.is_candidate.shape[0], surface_query.surface.is_candidate.shape[1]
    ):
        surface_query.surface.is_candidate[i_o, i_b] = False

    for i_b, i_tree in qd.ndrange(surface_query.surface.is_candidate.shape[1], trees_sensor_idx.shape[0]):
        i_s = trees_sensor_idx[i_tree]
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
            i_l_sensor = sensors_link_idx[i_s]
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
        surface_query.surface.is_candidate.shape[0], surface_query.surface.is_candidate.shape[1]
    ):
        if not surface_query.surface.is_candidate[i_o, i_b]:
            surface_query.surface.is_anchored[i_o, i_b] = False
            surface_query.surface.anchor_pos_sensor[i_o, i_b] = qd.Vector.zero(gs.qd_float, 3)


@qd.kernel(fastcache=True)
def _kernel_elastomer_reset_surface(envs_idx: qd.types.ndarray(), surface: SurfaceState):
    for i_o, i_b_ in qd.ndrange(surface.is_anchored.shape[0], envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        surface.is_anchored[i_o, i_b] = False


@qd.kernel(fastcache=True)
def _kernel_elastomer_shear_accumulate(
    probes_sensor_idx: qd.types.ndarray(),
    sensors_cache_start: qd.types.ndarray(),
    sensors_probe_start: qd.types.ndarray(),
    sensors_pc_start: qd.types.ndarray(),
    shear_active_pc_idx: qd.types.ndarray(),
    probes_pos_local: qd.types.ndarray(),
    probes_normal_local: qd.types.ndarray(),
    probes_radius: qd.types.ndarray(),
    lambda_s: qd.types.ndarray(),
    shear_scale: qd.types.ndarray(),
    shear_active_pc_count: qd.types.ndarray(),
    output: qd.types.ndarray(),
    surface: SurfaceState,
    eps: float,
):
    """Target-major shear accumulator: per (env, target_probe), iterate over the sensor's compact active surface-point
    index and sum Gaussian contributions into a register, then += the result into ``output``.

    No atomic_add (each (i_b, i_p) thread owns its output slot). Consumes the compact index produced by
    ``_build_shear_active_pc_index`` (must run after the surface-state kernel). Inner-loop cost is
    O(active_count[i_b, i_s]) rather than O(sensor_pc_n[i_s]), so the kernel scales with contact density rather than
    total point-cloud size.
    """
    total_n_probes = probes_pos_local.shape[0]
    B = surface.depth.shape[1]

    for i_b, i_p in qd.ndrange(B, total_n_probes):
        i_s = probes_sensor_idx[i_p]
        scale = shear_scale[i_s]
        if scale <= gs.qd_float(0.0):
            continue
        # Inactive filler probe: dilate already wrote 0 to this output slot.
        if probes_radius[i_p] <= gs.qd_float(0.0):
            continue
        lam = lambda_s[i_s]
        i_cache_start = sensors_cache_start[i_s]
        i_p_ = i_p - sensors_probe_start[i_s]
        i_o_start = sensors_pc_start[i_s]
        n_active = shear_active_pc_count[i_b, i_s]

        probe_pos_local = func_vec3_at(i_p, probes_pos_local)
        probe_normal = func_vec3_at(i_p, probes_normal_local)

        disp = qd.Vector.zero(gs.qd_float, 3)
        for i_o_ in range(n_active):
            i_o = shear_active_pc_idx[i_b, i_o_start + i_o_]
            depth = surface.depth[i_o, i_b]
            if depth <= eps:
                continue
            contribution = _func_elastomer_direct_shear_contribution(
                surface.pos_sensor[i_o, i_b],
                surface.anchor_pos_sensor[i_o, i_b],
                probe_pos_local,
                probe_normal,
                depth,
                lam,
                scale,
                eps,
            )
            for i in qd.static(range(3)):
                disp[i] = disp[i] + contribution[i]

        for i in qd.static(range(3)):
            output[i_cache_start + i_p_ * 3 + i, i_b] = output[i_cache_start + i_p_ * 3 + i, i_b] + disp[i]


def _build_shear_active_pc_index(
    surface_is_anchored_buf: torch.Tensor,
    sensor_pc_start: torch.Tensor,
    sensor_pc_n: torch.Tensor,
    shear_scale: torch.Tensor,
    active_pc_idx: torch.Tensor,
    active_pc_count: torch.Tensor,
) -> None:
    """Build the compact per-(env, sensor) active surface-point index consumed by
    ``_kernel_elastomer_shear_accumulate``.

    Mutates ``active_pc_idx`` and ``active_pc_count`` in place.

    For each sensor ``s`` with ``shear_scale[s] > 0``, gathers the indices of True entries in
    ``surface_is_anchored_buf[:, pc_start[s] : pc_start[s] + pc_n[s]]`` into the per-sensor compact slice
    ``active_pc_idx[:, pc_start[s] : pc_start[s] + active_count[:, s]]``; the per-(env, sensor) active
    count is written to ``active_pc_count[:, s]``. Sensors with ``shear_scale == 0`` are skipped and
    their count is left at zero so the kernel's outer early-exit handles them with no extra work.

    Uses exclusive cumsum + ``torch.nonzero`` for the per-sensor scatter so per-env Python loops are
    avoided; cost is ~O(B * total_n_surface) torch ops over the whole pass.
    """
    active_pc_count.zero_()
    n_sensors = sensor_pc_start.shape[0]
    if n_sensors == 0:
        return
    # Single host sync up front so the per-sensor loop is metadata-only on the Python side.
    pc_starts = sensor_pc_start.tolist()
    pc_ns = sensor_pc_n.tolist()
    scales = shear_scale.tolist()
    idx_dtype = active_pc_idx.dtype
    for i_s in range(n_sensors):
        if scales[i_s] <= 0.0:
            continue
        pc_start = int(pc_starts[i_s])
        pc_n = int(pc_ns[i_s])
        if pc_n == 0:
            continue
        mask = surface_is_anchored_buf[:, pc_start : pc_start + pc_n]  # (B, pc_n) bool
        int_mask = mask.to(idx_dtype)
        write_pos = torch.cumsum(int_mask, dim=1) - int_mask  # exclusive cumsum
        active_pc_count[:, i_s] = int_mask.sum(dim=1)
        bs, js = torch.nonzero(mask, as_tuple=True)
        if bs.numel() > 0:
            active_pc_idx[bs, pc_start + write_pos[bs, js]] = (pc_start + js).to(idx_dtype)


def _elastomer_taxel_grid_fft_dilate(
    grid_fft_meta: list[GridFFTMeta],
    grid_fft_kernels_stacked: torch.Tensor,
    probe_depth_buf: torch.Tensor,
    probe_radii: torch.Tensor,
    grid_fft_buffer: torch.Tensor,
    dilate_scale: torch.Tensor,
    normal_exponent: torch.Tensor,
    grid_normal: torch.Tensor,
    grid_tangent_u: torch.Tensor,
    grid_tangent_v: torch.Tensor,
    grid_dilate_out_buffer: torch.Tensor,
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
    sensors_idx = torch.tensor([meta.sensor_idx for meta in grid_fft_meta], device=normal_exponent.device)
    exps = normal_exponent[sensors_idx].reshape(1, -1, 1, 1)
    Hp_fft = torch.fft.rfft2(grid_fft_buffer.pow(exps))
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
        probe_start, cache_start = meta.probe_start, meta.cache_start
        scale_s = dilate_scale[sensor_idx]
        disp_u = disp_u_all[:, grid_pos, :g_ny, :g_nx] * scale_s
        disp_v = disp_v_all[:, grid_pos, :g_ny, :g_nx] * scale_s
        disp_n = disp_n_all[:, grid_pos, :g_ny, :g_nx] * scale_s
        # (B, g_ny, g_nx) reshapes directly to the probe flat index iy*nx+ix -- no transpose.
        disp_u_flat = disp_u.reshape(B, -1)
        disp_v_flat = disp_v.reshape(B, -1)
        disp_n_flat = disp_n.reshape(B, -1)
        grid_size = g_ny * g_nx * 3
        out_block = grid_dilate_out_buffer[:, :grid_size]
        tangent_u = grid_tangent_u[sensor_idx]
        tangent_v = grid_tangent_v[sensor_idx]
        normal = grid_normal[sensor_idx]
        # Zero inactive filler probes (probe_radius == 0): they are non-sources, but the FFT still smears
        # neighbour dilation into their cells, so mask the per-probe write-back.
        active = (probe_radii[probe_start : probe_start + g_ny * g_nx] > 0.0).to(disp_u_flat.dtype)
        for i in range(3):
            out_block[:, i:grid_size:3] = (
                disp_u_flat * tangent_u[i] + disp_v_flat * tangent_v[i] + disp_n_flat * normal[i]
            ) * active
        output[cache_start : cache_start + grid_size].copy_(out_block.T)


@dataclass
class ElastomerTaxelSensorMetadata(
    ViscoelasticHysteresisMetadataMixin,
    GridFFTConvMetadataMixin,
    ContactDepthQueryMetadataMixin,
    PointCloudTactileSharedMetadata,
    ProbesWithNormalSensorMetadataMixin,
):
    track_geom_idx: torch.Tensor = make_tensor_field((0,), dtype_factory=lambda: gs.tc_int)
    track_geom_active_envs_mask: torch.Tensor = make_tensor_field((0, 0), dtype_factory=lambda: gs.tc_bool)
    sensor_track_geom_start: torch.Tensor = make_tensor_field((0,), dtype_factory=lambda: gs.tc_int)
    sensor_track_geom_n: torch.Tensor = make_tensor_field((0,), dtype_factory=lambda: gs.tc_int)

    elastomer_geom_idx: torch.Tensor = make_tensor_field((0,), dtype_factory=lambda: gs.tc_int)
    elastomer_geom_active_envs_mask: torch.Tensor = make_tensor_field((0, 0), dtype_factory=lambda: gs.tc_bool)
    sensor_elastomer_geom_start: torch.Tensor = make_tensor_field((0,), dtype_factory=lambda: gs.tc_int)
    sensor_elastomer_geom_n: torch.Tensor = make_tensor_field((0,), dtype_factory=lambda: gs.tc_int)

    lambda_d: torch.Tensor = make_tensor_field((0,))
    lambda_s: torch.Tensor = make_tensor_field((0,))
    dilate_scale: torch.Tensor = make_tensor_field((0,))
    shear_scale: torch.Tensor = make_tensor_field((0,))
    normal_exponent: torch.Tensor = make_tensor_field((0,))
    # In-plane dilation blend weight (1 = local Gaussian, 0 = incompressible 1/r) and the resolved incompressible
    # regularization epsilon (meters); consumed per-sensor by the direct dilate kernel and baked into the FFT kernel.
    compressibility: torch.Tensor = make_tensor_field((0,))
    dilation_reg: torch.Tensor = make_tensor_field((0,))
    # Shear-anchor gate as signed-distance margins, derived at build from contact_threshold/release_threshold: a surface
    # point anchors when its sd < -sd_enter and releases when sd > sd_exit (= -release_threshold).
    shear_anchor_sd_enter: torch.Tensor = make_tensor_field((0,))
    shear_anchor_sd_exit: torch.Tensor = make_tensor_field((0,))

    probe_depth_buf: torch.Tensor = make_tensor_field((0, 0))
    # The query writing the surface state of the points near the elastomer of their sensor, built once the last sensor
    # of the class is built if any sensor shears
    surface_query: SurfacePoints | None = None

    # Compact per-(env, sensor) active surface-point index, rebuilt every step right after the
    # surface-state kernel and consumed by ``_kernel_elastomer_shear_accumulate``.
    # For sensor ``s`` in env ``i_b``, the first ``shear_active_pc_count[i_b, s]`` entries of
    # ``shear_active_pc_idx[i_b, sensor_pc_start[s]:]`` hold the global pc-row indices whose surface state is
    # initialized. Sensors with ``shear_scale == 0`` have count = 0.
    shear_active_pc_idx: torch.Tensor = make_tensor_field((0, 0), dtype_factory=lambda: gs.tc_int)
    shear_active_pc_count: torch.Tensor = make_tensor_field((0, 0), dtype_factory=lambda: gs.tc_int)

    # Per-sensor flag selecting the FFT dilation path vs the direct (non-grid) dilation kernel.
    use_grid_fft: torch.Tensor = make_tensor_field((0,), dtype_factory=lambda: gs.tc_bool)
    # Per-grid-FFT-sensor tangent basis, consumed by the dilation write-back. See ``GridFFTMeta`` for the per-sensor
    # ``grid_fft_meta`` record layout.
    grid_normal: torch.Tensor = make_tensor_field((0, 3))
    grid_tangent_u: torch.Tensor = make_tensor_field((0, 3))
    grid_tangent_v: torch.Tensor = make_tensor_field((0, 3))
    # Scratch for the per-sensor tangent-decomposition write-back, lazily grown to the largest grid.
    grid_dilate_out_buffer: torch.Tensor = make_tensor_field((0, 0))

    # True iff at least one configured ElastomerTaxel has shear_scale > 0. Set during build by OR-ing
    # each sensor's value, so per-step gating avoids an O(n_sensors) reduction + device sync.
    any_shear: bool = False


class ElastomerTaxelSensor(
    ViscoelasticHysteresisMixin[ElastomerTaxelSensorMetadata],
    ContactDepthQuerySensorMixin,
    PointCloudTactileSensorMixin[ElastomerTaxelSensorMetadata],
    ProbesWithNormalSensorMixin[ElastomerTaxelSensorMetadata],
    RigidSensorMixin[ElastomerTaxelSensorMetadata],
    SimpleSensor[ElastomerTaxelSensorOptions, RaycastContext, ElastomerTaxelSensorMetadata],
):
    def __init__(self, options: ElastomerTaxelSensorOptions):
        super().__init__(options)
        # FFT-grid eligibility check (flat pos/normals are already populated by the base mixins). 2D layouts with
        # non-degenerate spacing use the FFT dilation path; strictly irregular grids still take that path with
        # averaged metadata and only emit a warning.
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

    @gs.assert_unbuilt
    def build(self):
        super().build()

        solver = self._shared_metadata.solver
        B = self._manager.n_envs_
        if self.link is None:
            gs.raise_exception("ElastomerTaxel must be attached to a rigid link with collision geometry.")
        # The class-wide contact_depth_query backend is resolved by ContactDepthQuerySensorMixin.build.

        elastomer_geom_start_row = self._shared_metadata.elastomer_geom_idx.shape[0]
        elastomer_geom_idx, elastomer_geom_active_envs_mask = _collect_collision_geom_idx(
            solver, np.asarray((self.link_idx,), dtype=gs.np_int)
        )
        self._shared_metadata.elastomer_geom_idx = concat_with_tensor(
            self._shared_metadata.elastomer_geom_idx, elastomer_geom_idx, expand=(elastomer_geom_idx.shape[0],)
        )
        self._shared_metadata.elastomer_geom_active_envs_mask = concat_with_tensor(
            self._shared_metadata.elastomer_geom_active_envs_mask, elastomer_geom_active_envs_mask
        )
        self._shared_metadata.sensor_elastomer_geom_start = concat_with_tensor(
            self._shared_metadata.sensor_elastomer_geom_start, elastomer_geom_start_row, expand=(1,)
        )
        self._shared_metadata.sensor_elastomer_geom_n = concat_with_tensor(
            self._shared_metadata.sensor_elastomer_geom_n,
            self._shared_metadata.elastomer_geom_idx.shape[0] - elastomer_geom_start_row,
            expand=(1,),
        )

        with gs.indices.scope(self._shared_metadata.solver), gs.indices.scope(self.entity):
            tracked_links_idx = tuple(
                dict.fromkeys(link.idx for selector in self._options.track_link_idx for link in selector.resolve())
            )
        track_link_idx = np.asarray(tracked_links_idx, dtype=gs.np_int)
        geom_start_row = self._shared_metadata.track_geom_idx.shape[0]
        geom_idx, geom_active_envs_mask = _collect_collision_geom_idx(solver, track_link_idx)
        self._shared_metadata.track_geom_idx = concat_with_tensor(
            self._shared_metadata.track_geom_idx, geom_idx, expand=(geom_idx.shape[0],)
        )
        self._shared_metadata.track_geom_active_envs_mask = concat_with_tensor(
            self._shared_metadata.track_geom_active_envs_mask, geom_active_envs_mask
        )
        self._shared_metadata.sensor_track_geom_start = concat_with_tensor(
            self._shared_metadata.sensor_track_geom_start, geom_start_row, expand=(1,)
        )
        self._shared_metadata.sensor_track_geom_n = concat_with_tensor(
            self._shared_metadata.sensor_track_geom_n,
            self._shared_metadata.track_geom_idx.shape[0] - geom_start_row,
            expand=(1,),
        )

        self._shared_metadata.lambda_d = concat_with_tensor(
            self._shared_metadata.lambda_d, float(self._options.lambda_d), expand=(1,)
        )
        self._shared_metadata.lambda_s = concat_with_tensor(
            self._shared_metadata.lambda_s, float(self._options.lambda_s), expand=(1,)
        )
        self._shared_metadata.dilate_scale = concat_with_tensor(
            self._shared_metadata.dilate_scale, float(self._options.dilate_scale), expand=(1,)
        )
        self._shared_metadata.normal_exponent = concat_with_tensor(
            self._shared_metadata.normal_exponent, float(self._options.normal_exponent), expand=(1,)
        )
        # Resolve the in-plane dilation blend weight + the incompressible-kernel regularization epsilon once,
        # shared by the direct kernel (per-sensor tensors below) and the FFT path (baked via GridFFTMeta). The
        # physical scale is elastomer_thickness: grid sensors use it in the exact spectral layer kernel, the
        # direct path approximates the layer by regularizing 1/r at epsilon = h. Without a thickness, epsilon is
        # a numerical guard at the probe spacing (grid step, else sqrt(in-plane area / n_probes)).
        self._compressibility = float(self._options.compressibility)
        self._elastomer_thickness = float(self._options.elastomer_thickness)
        if self._elastomer_thickness > 0.0:
            self._dilation_reg = self._elastomer_thickness
        elif self._use_grid_fft:
            self._dilation_reg = 0.5 * (float(self._grid_spacing[0].item()) + float(self._grid_spacing[1].item()))
        else:
            pos = np.asarray(self._options.probe_local_pos, dtype=gs.np_float).reshape(-1, 3)
            ext = np.sort(pos.max(axis=0) - pos.min(axis=0))[::-1]
            area = float(ext[0] * ext[1]) if ext[1] > gs.EPS else float(ext[0] * ext[0])
            self._dilation_reg = float(np.sqrt(max(area, gs.EPS) / max(pos.shape[0], 1)))
        self._shared_metadata.compressibility = concat_with_tensor(
            self._shared_metadata.compressibility, self._compressibility, expand=(1,)
        )
        self._shared_metadata.dilation_reg = concat_with_tensor(
            self._shared_metadata.dilation_reg, self._dilation_reg, expand=(1,)
        )
        self._shared_metadata.shear_scale = concat_with_tensor(
            self._shared_metadata.shear_scale, float(self._options.shear_scale), expand=(1,)
        )
        # Shear-anchor gate, converted from depth (contact_threshold/release_threshold, latch on at depth >= enter, release
        # at depth <= exit) to the signed-distance margins the surface-state kernels test: sd < -enter anchors,
        # sd > -exit releases.
        release_threshold = (
            self._options.release_threshold
            if self._options.release_threshold is not None
            else (self._options.contact_threshold)
        )
        self._shared_metadata.shear_anchor_sd_enter = concat_with_tensor(
            self._shared_metadata.shear_anchor_sd_enter, float(self._options.contact_threshold), expand=(1,)
        )
        self._shared_metadata.shear_anchor_sd_exit = concat_with_tensor(
            self._shared_metadata.shear_anchor_sd_exit, -float(release_threshold), expand=(1,)
        )
        if float(self._options.shear_scale) > 0.0:
            self._shared_metadata.any_shear = True

        self._shared_metadata.probe_depth_buf = torch.zeros(
            (B, self._shared_metadata.total_n_probes), dtype=gs.tc_float, device=gs.device
        )
        total_n_surface = self._shared_metadata.pc_pos_link.shape[0]

        # Compact active-point index for the shear accumulator. Re-allocated on each ElastomerTaxel build so the
        # ``(B, total_n_surface)`` idx buffer and ``(B, n_sensors)`` count buffer absorb the newly registered sensor.
        # Both are allocated unconditionally (zero-init); the per-step build at ``_build_shear_active_pc_index``
        # leaves entries for non-shear sensors at count == 0, so unread regions remain harmless zeros.
        n_sensors_built = self._shared_metadata.n_probes_per_sensor.shape[0]
        self._shared_metadata.shear_active_pc_idx = torch.zeros((B, total_n_surface), dtype=gs.tc_int, device=gs.device)
        self._shared_metadata.shear_active_pc_count = torch.zeros(
            (B, n_sensors_built), dtype=gs.tc_int, device=gs.device
        )

        self._shared_metadata.use_grid_fft = concat_with_tensor(
            self._shared_metadata.use_grid_fft, self._use_grid_fft, expand=(1,)
        )

        grid_normal = torch.zeros(3, dtype=gs.tc_float, device=gs.device)
        grid_tangent_u = torch.zeros(3, dtype=gs.tc_float, device=gs.device)
        grid_tangent_v = torch.zeros(3, dtype=gs.tc_float, device=gs.device)
        if self._use_grid_fft:
            nx, ny = int(self._probe_layout_shape[1]), int(self._probe_layout_shape[0])
            grid_normal = self._grid_normal
            grid_tangent_u = self._grid_tangent_u
            grid_tangent_v = self._grid_tangent_v
            spacing_u, spacing_v = float(self._grid_spacing[0].item()), float(self._grid_spacing[1].item())
            # FFT size is (ny, nx) row-major. Sizing each axis to ``2n - 1`` (the full linear-convolution support)
            # rounded up to a power of 2 guarantees zero circular wraparound regardless of the dilation kernel's
            # decay -- the ``x*g`` / ``y*g`` first-moment kernels decay slower than the Gaussian itself.
            this_fft_n = (next_pow2(2 * ny - 1), next_pow2(2 * nx - 1))
            cache_start_py = int(self._shared_metadata.sensor_cache_start[self._idx].item())
            register_grid_fft_sensor(
                self._shared_metadata,
                meta_entry=GridFFTMeta(
                    sensor_idx=self._idx,
                    g_ny=ny,
                    g_nx=nx,
                    probe_start=self._probe_start_idx,
                    cache_start=cache_start_py,
                    lambda_d=float(self._options.lambda_d),
                    spacing_u=spacing_u,
                    spacing_v=spacing_v,
                    compressibility=self._compressibility,
                    dilation_reg=self._dilation_reg,
                    elastomer_thickness=self._elastomer_thickness,
                ),
                this_fft_n=this_fft_n,
                conv_kernel_builder=_dilate_kernel_builder,
                n_buffer_channels=0,
                batch_size=B,
            )
            grid_size = nx * ny * 3
            out_buf = self._shared_metadata.grid_dilate_out_buffer
            if out_buf.numel() == 0 or out_buf.shape[1] < grid_size:
                self._shared_metadata.grid_dilate_out_buffer = torch.empty(
                    (B, max(out_buf.shape[1] if out_buf.numel() > 0 else 0, grid_size)),
                    dtype=gs.tc_float,
                    device=gs.device,
                )

        self._shared_metadata.grid_normal = concat_with_tensor(
            self._shared_metadata.grid_normal, grid_normal, expand=(1, 3)
        )
        self._shared_metadata.grid_tangent_u = concat_with_tensor(
            self._shared_metadata.grid_tangent_u, grid_tangent_u, expand=(1, 3)
        )
        self._shared_metadata.grid_tangent_v = concat_with_tensor(
            self._shared_metadata.grid_tangent_v, grid_tangent_v, expand=(1, 3)
        )

        n_sensors = len(self._manager._sensors_by_type[type(self)])
        if self._idx < n_sensors - 1:
            return
        sensor_pc_n = tensor_to_array(self._shared_metadata.sensor_pc_n)
        closest_queries = []
        if self._shared_metadata.contact_depth_query == "raycast":
            # The probes reach the tracked geoms of their sensor, and the tracked points the elastomer geoms of theirs,
            # the same in every environment
            for queries_sensor_idx, sensors_n_geoms, geoms_idx in (
                (
                    tensor_to_array(self._shared_metadata.probe_sensor_idx),
                    self._shared_metadata.sensor_track_geom_n,
                    self._shared_metadata.track_geom_idx,
                ),
                (
                    np.repeat(np.arange(n_sensors, dtype=gs.np_int), sensor_pc_n),
                    self._shared_metadata.sensor_elastomer_geom_n,
                    self._shared_metadata.elastomer_geom_idx,
                ),
            ):
                is_candidate = np.zeros((n_sensors, solver.n_geoms, 1), dtype=bool)
                sensors_idx = np.repeat(np.arange(n_sensors), tensor_to_array(sensors_n_geoms))
                is_candidate[sensors_idx, tensor_to_array(geoms_idx)] = True
                candidate_geoms = CandidateGeoms(
                    sizes=dict(candidate_sensors=n_sensors, candidate_geoms=solver.n_geoms, envs=1)
                )
                candidate_geoms.is_candidate.from_numpy(is_candidate)
                closest_queries.append(
                    self._shared_context.collision_target.build_closest_query(queries_sensor_idx, candidate_geoms)
                )
            self._shared_metadata.closest_query = closest_queries[0]
        if self._shared_metadata.any_shear:
            elastomer_geoms = ElastomerGeoms(
                sizes=dict(
                    elastomer_sensors=n_sensors,
                    elastomer_geoms=len(self._shared_metadata.elastomer_geom_idx),
                    envs=B,
                )
            )
            for elastomer_field, values in (
                (elastomer_geoms.sensors_geom_start, self._shared_metadata.sensor_elastomer_geom_start),
                (elastomer_geoms.sensors_n_geoms, self._shared_metadata.sensor_elastomer_geom_n),
                (elastomer_geoms.sensors_sd_enter, self._shared_metadata.shear_anchor_sd_enter),
                (elastomer_geoms.sensors_sd_exit, self._shared_metadata.shear_anchor_sd_exit),
                (elastomer_geoms.geoms_idx, self._shared_metadata.elastomer_geom_idx),
                (elastomer_geoms.geoms_is_active, self._shared_metadata.elastomer_geom_active_envs_mask),
            ):
                elastomer_field.from_numpy(tensor_to_array(values))
            is_raycast = self._shared_metadata.contact_depth_query == "raycast"
            self._shared_metadata.surface_query = SurfacePoints(
                self._shared_metadata.points,
                elastomer_geoms,
                SurfaceState(sizes=dict(pc_points=total_n_surface, envs=B)),
                solver.dyn_state,
                solver.dyn_info,
                sdf_info=None if is_raycast else solver.collider.sdf.sdf_info,
                closest_query=closest_queries[1] if is_raycast else None,
            )

    def _get_return_format(self) -> tuple[int, ...]:
        return (*self._probe_layout_shape, 3)

    @classmethod
    def _get_cache_dtype(cls) -> torch.dtype:
        return gs.tc_float

    @classmethod
    def reset(cls, shared_metadata: ElastomerTaxelSensorMetadata, shared_ground_truth_cache: torch.Tensor, envs_idx):
        super().reset(shared_metadata, shared_ground_truth_cache, envs_idx)
        # Only the hysteresis flag needs clearing on env reset. probe_depth_buf is overwritten every
        # step; surface_pos/anchor/depth are only consumed where is_anchored=True so they're
        # implicitly invalidated by clearing it; the surface candidates are cleared at step start.
        if shared_metadata.surface_query is not None:
            surface = shared_metadata.surface_query.surface
            if gs.use_zerocopy:
                surface_is_anchored = qd_to_torch(surface.is_anchored, transpose=True, copy=False)
                surface_is_anchored[envs_idx] = False
                # The next kernel reads the buffer, written on the torch stream
                if gs.backend == gs.metal:
                    torch.mps.synchronize()
            else:
                _kernel_elastomer_reset_surface(envs_idx, surface)

    @classmethod
    def _apply_transform(
        cls,
        shared_metadata: ElastomerTaxelSensorMetadata,
        data: torch.Tensor,
        timeline: "TensorRingBuffer",
        *,
        is_measured: bool,
    ):
        super()._apply_transform(shared_metadata, data, timeline, is_measured=is_measured)
        if not is_measured:
            return
        # ElastomerTaxel's kernel writes a single output used for both GT and measured (measured is .copy_'d from
        # GT), so per-probe gain is applied here as a post-step multiplication on the measured branch only.
        # Approximation note: tangential dilation and shear scale linearly with gain (exact), but the H^2
        # normal-dilation term ideally scales as gain^2 -- here we apply gain^1 across all components. For typical
        # gains near 1 this is a small error; for large deviations the normal component will be slightly off.
        cls._maybe_build_cache_col_probe_idx(shared_metadata, data)
        gain_per_col = shared_metadata.probe_gains[:, shared_metadata.cache_col_probe_idx]
        data.mul_(gain_per_col)

    @classmethod
    def _update_current_timestep_data(
        cls,
        shared_context: RaycastContext,
        shared_metadata: ElastomerTaxelSensorMetadata,
        current_ground_truth_data_T: torch.Tensor,
        ground_truth_data_timeline: "TensorRingBuffer | None",
        measured_data_timeline: "TensorRingBuffer",
    ):
        solver = shared_metadata.solver
        # No pre-zeros: probe_depth is fully overwritten by _kernel_elastomer_probe_depth;
        # current_ground_truth_data_T is fully overwritten by FFT-dilate union dilate-accumulate (then
        # shear-accumulate += on top); the surface depth is only read where the surface state is initialized,
        # which is set in lockstep with that same depth write; measured is .copy_'d at the end.
        measured = measured_data_timeline.at(0, copy=False)

        if (shared_metadata.contact_depth_query or "sdf") == "sdf":
            _kernel_elastomer_probe_depth(
                shared_metadata.probe_sensor_idx,
                shared_metadata.links_idx,
                shared_metadata.sensor_track_geom_start,
                shared_metadata.track_geom_idx,
                shared_metadata.probe_positions,
                shared_metadata.probe_radii,
                shared_metadata.sensor_track_geom_n,
                shared_metadata.track_geom_active_envs_mask,
                shared_metadata.probe_depth_buf,
                solver.dyn_state,
                solver.dyn_info,
                solver.collider.sdf.sdf_info,
            )
        else:
            _kernel_elastomer_probe_depth_bvh(
                shared_metadata.probe_sensor_idx,
                shared_metadata.links_idx,
                shared_metadata.probe_positions,
                shared_metadata.probe_radii,
                shared_metadata.probe_depth_buf,
                shared_metadata.closest_query,
                solver.dyn_state,
                _ELASTOMER_RAYCAST_QUERY_DIST_MAX,
            )
        _kernel_elastomer_dilate_accumulate(
            shared_metadata.probe_sensor_idx,
            shared_metadata.sensor_cache_start,
            shared_metadata.sensor_probe_start,
            shared_metadata.use_grid_fft,
            shared_metadata.probe_positions,
            shared_metadata.probe_local_normal,
            shared_metadata.probe_radii,
            shared_metadata.n_probes_per_sensor,
            shared_metadata.lambda_d,
            shared_metadata.dilate_scale,
            shared_metadata.normal_exponent,
            shared_metadata.compressibility,
            shared_metadata.dilation_reg,
            shared_metadata.probe_depth_buf,
            current_ground_truth_data_T,
        )
        # FFT runs after the qd dilate kernel: on Metal, write-only kernel outputs zero unwritten slots on copy-back,
        # which would erase the grid range the FFT just wrote.
        _elastomer_taxel_grid_fft_dilate(
            shared_metadata.grid_fft_meta,
            shared_metadata.grid_fft_kernels_stacked,
            shared_metadata.probe_depth_buf,
            shared_metadata.probe_radii,
            shared_metadata.grid_fft_buffer,
            shared_metadata.dilate_scale,
            shared_metadata.normal_exponent,
            shared_metadata.grid_normal,
            shared_metadata.grid_tangent_u,
            shared_metadata.grid_tangent_v,
            shared_metadata.grid_dilate_out_buffer,
            current_ground_truth_data_T,
        )
        if shared_metadata.any_shear:
            surface = shared_metadata.surface_query.surface
            _kernel_elastomer_surface_state(
                shared_metadata.links_idx,
                shared_metadata.pc_bvh.trees_sensor_idx,
                shared_metadata.pc_bvh.sensor_trees,
                shared_metadata.surface_query,
                solver.dyn_state,
                _ELASTOMER_QUERY_AABB_MARGIN,
                _ELASTOMER_RAYCAST_QUERY_DIST_MAX,
            )
            _build_shear_active_pc_index(
                qd_to_torch(surface.is_anchored, transpose=True),
                shared_metadata.sensor_pc_start,
                shared_metadata.sensor_pc_n,
                shared_metadata.shear_scale,
                shared_metadata.shear_active_pc_idx,
                shared_metadata.shear_active_pc_count,
            )
            _kernel_elastomer_shear_accumulate(
                shared_metadata.probe_sensor_idx,
                shared_metadata.sensor_cache_start,
                shared_metadata.sensor_probe_start,
                shared_metadata.sensor_pc_start,
                shared_metadata.shear_active_pc_idx,
                shared_metadata.probe_positions,
                shared_metadata.probe_local_normal,
                shared_metadata.probe_radii,
                shared_metadata.lambda_s,
                shared_metadata.shear_scale,
                shared_metadata.shear_active_pc_count,
                current_ground_truth_data_T,
                surface,
                gs.EPS,
            )

        if ground_truth_data_timeline is not None:
            ground_truth_data_timeline.at(0, copy=False).copy_(current_ground_truth_data_T.T)
        measured.copy_(current_ground_truth_data_T.T)

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        disp = self.read_ground_truth(envs_idx)
        # The depths follow the configuration
        invalidated_by = {self._shared_metadata.solver: (StateChange.GEOMETRY,), self: (StateChange.MODEL,)}
        return self._update_probes_markers(
            markers, envs_idx, is_contact=torch.linalg.norm(disp, dim=-1) >= gs.EPS, invalidated_by=invalidated_by
        )
