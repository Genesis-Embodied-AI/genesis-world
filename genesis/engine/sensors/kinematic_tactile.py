from collections.abc import Iterator
from typing import TYPE_CHECKING, ClassVar, NamedTuple

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.sdf as sdf
from genesis.engine.render_context import Shape
from genesis.engine.solvers.rigid.collider.data import ColliderState
from genesis.engine.solvers.rigid.collider.utils import func_is_point_in_geom_aabb
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from genesis.engine.state_change import StateChange
from genesis.options.sensors import (
    ContactDepthProbe as ContactDepthProbeOptions,
    ContactProbe as ContactProbeOptions,
    KinematicTaxel as KinematicTaxelOptions,
)
from genesis.utils.data import ENVS, ConfigItem, Data, DataItem, DataKind, Size, field, iter_data
from genesis.utils.misc import qd_to_torch, tensor_to_array
from genesis.utils.raycast_qd import CandidateGeoms
from genesis.utils.sdf import SDFInfo

from .base_sensor import (
    COLS,
    SENSORS,
    RigidSensorArrayMixin,
    RigidSensorMixin,
    Sensor,
    SensorsBoolReturnState,
    SensorsCacheInfo,
    SensorsDelayInfo,
    SensorsJitterInfo,
    SensorsLinksInfo,
    SensorsState,
    SimpleSensor,
    SimpleSensorArray,
    func_draw_jitter_shift,
    func_push_return_and_delay_col,
    func_sensor_link_motion,
    func_sensor_link_pose,
)
from .contact_force import ContactFilterArrayMixin, ContactFilterInfo, _func_is_link_filtered
from .probe import ProbeSensorArrayMixin, ProbeSensorMixin, ProbesInfo, func_noised_probe_radius
from .tactile_shared import (
    ContactDepthQueryArrayMixin,
    ContactDepthQuerySensorMixin,
    SpatialCrosstalkArrayMixin,
    SpatialCrosstalkSensorMixin,
    ViscoelasticHysteresisArrayMixin,
)

if TYPE_CHECKING:
    from genesis.utils.ring_buffer import TensorRingBuffer


# Per-(env, sensor) cap on the prefiltered contact list consumed by the BVH-mask builder. Sensors track a
# single rigid link; even with multicontact and many neighbouring geoms, the count of contacts touching one
# link rarely exceeds a few hundred.
_MAX_CONTACTS_PER_SENSOR = 1024

# Per-(env, sensor) cap on the deduplicated opposing-geom list consumed by ``_func_query_contact_depth`` and
# ``_func_query_contact_depth_penetration`` (the SDF path). Unlike the contact list, this counts *distinct*
# contacting geoms, not contact points: one pressing geom is a single entry regardless of how many contact
# points multicontact emits. A single rigid sensor link touching >64 distinct geoms at once is implausible,
# so 64 is generous; overflow silently truncates, matching ``_MAX_CONTACTS_PER_SENSOR``.
_MAX_GEOMS_PER_SENSOR = 64

MAX_CONTACTS_PER_SENSOR = Size("max_contacts_per_sensor")
MAX_GEOMS_PER_SENSOR = Size("max_geoms_per_sensor")


class ContactPrefilterScratch(Data, kind=DataKind.SCRATCH):
    """Per-step prefiltered contact and opposing-geom lists for kinematic tactile queries."""

    contacts_idx: qd.Tensor = field(int, shape=(SENSORS, MAX_CONTACTS_PER_SENSOR, ENVS))
    n_contacts: qd.Tensor = field(int, shape=(SENSORS, ENVS))
    geoms_idx: qd.Tensor = field(int, shape=(SENSORS, MAX_GEOMS_PER_SENSOR, ENVS))
    n_geoms: qd.Tensor = field(int, shape=(SENSORS, ENVS))


class KinematicTaxelInfo(Data, kind=DataKind.CONSTANT):
    """Per-sensor spring-damper parameters of a kinematic taxel array."""

    normal_stiffness: qd.Tensor = field(float, shape=(SENSORS,))
    normal_damping: qd.Tensor = field(float, shape=(SENSORS,))
    normal_exponent: qd.Tensor = field(float, shape=(SENSORS,))
    shear_scalar: qd.Tensor = field(float, shape=(SENSORS,))
    twist_scalar: qd.Tensor = field(float, shape=(SENSORS,))


class ContactProbeInfo(Data, kind=DataKind.CONSTANT):
    """Per-column Schmitt-trigger enter and release thresholds of a contact probe array."""

    enter_threshold: qd.Tensor = field(float, shape=(COLS,))
    exit_threshold: qd.Tensor = field(float, shape=(COLS,))


@qd.kernel(fastcache=True)
def _kernel_contact_probe_push_return_and_delay(
    i_ret_slot: int,
    i_prev_ret_slot: int,
    sensors_state: SensorsState,
    return_state: SensorsBoolReturnState,
    jitter_info: SensorsJitterInfo,
    delay_info: SensorsDelayInfo,
    probe_thresh_info: ContactProbeInfo,
    has_delay: qd.template(),
    has_jitter: qd.template(),
):
    """Evaluate Schmitt-trigger boolean latch, push to return rings, and sample delayed outputs in one launch."""
    n_cols = sensors_state.ground_truth_cache.shape[0]
    B = sensors_state.ground_truth_cache.shape[1]
    n_sensors = jitter_info.jitter_ts.shape[0]

    if qd.static(has_jitter):
        for i_s, i_b in qd.ndrange(n_sensors, B):
            func_draw_jitter_shift(i_s, i_b, jitter_info)

    for i_c, i_b in qd.ndrange(n_cols, B):
        enter_t = probe_thresh_info.enter_threshold[i_c]
        exit_t = probe_thresh_info.exit_threshold[i_c]
        gt_in = sensors_state.ground_truth_cache[i_c, i_b]
        gt_prev = return_state.ground_truth_return_timeline[i_prev_ret_slot, i_c, i_b]
        gt_val = gs.qd_bool((gt_in > enter_t) or (bool(gt_prev) and (gt_in > exit_t)))
        meas_in = sensors_state.intermediate_cache[i_c, i_b]
        meas_prev = return_state.measured_return_timeline[i_prev_ret_slot, i_c, i_b]
        meas_val = gs.qd_bool((meas_in > enter_t) or (bool(meas_prev) and (meas_in > exit_t)))
        func_push_return_and_delay_col(
            i_ret_slot,
            i_c,
            i_b,
            gt_val,
            meas_val,
            return_state,
            jitter_info,
            delay_info,
            has_delay=has_delay,
            has_jitter=has_jitter,
        )


@qd.func
def _func_build_sensor_geom_idx(
    i_s: int,
    i_b: int,
    collider_state: ColliderState,
    prefilter_scratch: ContactPrefilterScratch,
    links_info: SensorsLinksInfo,
    contact_filter_info: ContactFilterInfo,
):
    """Build the deduplicated list of opposing contacting geoms for sensor ``i_s`` in environment ``i_b``."""
    max_geoms_per_sensor = prefilter_scratch.geoms_idx.shape[1]
    i_l = links_info.links_idx[i_s]
    n_geoms_added = gs.qd_int(0)
    n_contacts = collider_state.n_contacts[i_b]
    for i_c in range(n_contacts):
        i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
        i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
        # A self-contact (sensor link on both sides) is deduped naturally below.
        for i_side in qd.static(range(2)):
            i_l_side = i_la if i_side == 0 else i_lb
            i_l_counterpart = i_lb if i_side == 0 else i_la
            if i_l_side == i_l and not _func_is_link_filtered(i_s, i_l_counterpart, contact_filter_info):
                i_g = (
                    collider_state.contact_data.geom_b_idx[i_c, i_b]
                    if i_side == 0
                    else collider_state.contact_data.geom_a_idx[i_c, i_b]
                )
                is_listed = False
                for j_g_ in range(n_geoms_added):
                    if prefilter_scratch.geoms_idx[i_s, j_g_, i_b] == i_g:
                        is_listed = True
                if not is_listed and n_geoms_added < max_geoms_per_sensor:
                    prefilter_scratch.geoms_idx[i_s, n_geoms_added, i_b] = i_g
                    n_geoms_added = n_geoms_added + 1
    prefilter_scratch.n_geoms[i_s, i_b] = n_geoms_added


@qd.func
def _func_build_sensor_candidate_geoms(
    i_s: int,
    i_b: int,
    collider_state: ColliderState,
    prefilter_scratch: ContactPrefilterScratch,
    candidate_geoms: CandidateGeoms,
    links_info: SensorsLinksInfo,
    contact_filter_info: ContactFilterInfo,
):
    """Prefilter sensor ``i_s``'s contacts in env ``i_b`` and scatter its candidate opposing-geom mask."""
    max_contacts_per_sensor = prefilter_scratch.contacts_idx.shape[1]
    n_geoms = candidate_geoms.is_candidate.shape[1]

    i_l = links_info.links_idx[i_s]
    n_contacts_added = gs.qd_int(0)
    n_contacts = collider_state.n_contacts[i_b]
    for i_c in range(n_contacts):
        if n_contacts_added < max_contacts_per_sensor:
            i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
            i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
            is_on_a = i_la == i_l and not _func_is_link_filtered(i_s, i_lb, contact_filter_info)
            is_on_b = i_lb == i_l and not _func_is_link_filtered(i_s, i_la, contact_filter_info)
            if is_on_a or is_on_b:
                prefilter_scratch.contacts_idx[i_s, n_contacts_added, i_b] = i_c
                n_contacts_added = n_contacts_added + 1
    prefilter_scratch.n_contacts[i_s, i_b] = n_contacts_added

    if n_contacts_added > 0:
        for i_g in range(n_geoms):
            candidate_geoms.is_candidate[i_s, i_g, i_b] = False
        for i_c_ in range(n_contacts_added):
            i_c = prefilter_scratch.contacts_idx[i_s, i_c_, i_b]
            if collider_state.contact_data.link_a_idx[i_c, i_b] == i_l:
                i_g = collider_state.contact_data.geom_b_idx[i_c, i_b]
                candidate_geoms.is_candidate[i_s, i_g, i_b] = True
            if collider_state.contact_data.link_b_idx[i_c, i_b] == i_l:
                i_g = collider_state.contact_data.geom_a_idx[i_c, i_b]
                candidate_geoms.is_candidate[i_s, i_g, i_b] = True


@qd.func
def _func_query_contact_depth_penetration(
    i_s: int,
    i_b: int,
    probe_pos: qd.types.vector(3),
    probe_radius_gt: float,
    probe_radius_m: float,
    dyn_state: DynState,
    prefilter_scratch: ContactPrefilterScratch,
    dyn_info: DynInfo,
    sdf_info: SDFInfo,
):
    """Max probe penetration from SDF over the sensor link's unique opposing geoms, dual-radius."""
    penetration_gt_max = gs.qd_float(0.0)
    penetration_m_max = gs.qd_float(0.0)

    n_geoms = prefilter_scratch.n_geoms[i_s, i_b]
    for i_g_ in range(n_geoms):
        i_g = prefilter_scratch.geoms_idx[i_s, i_g_, i_b]
        g_pos = dyn_state.geoms.pos[i_g, i_b]
        g_quat = dyn_state.geoms.quat[i_g, i_b]
        sd = sdf.func_world_local(i_g, probe_pos, g_pos, g_quat, dyn_info.geoms, sdf_info)
        penetration_gt = probe_radius_gt - sd
        if penetration_gt > penetration_gt_max:
            penetration_gt_max = penetration_gt
        penetration_m = probe_radius_m - sd
        if penetration_m > penetration_m_max:
            penetration_m_max = penetration_m

    return penetration_gt_max, penetration_m_max


@qd.func
def _func_query_contact_depth(
    i_s: int,
    i_b: int,
    probe_pos: qd.types.vector(3),
    probe_radius_gt: float,
    probe_radius_m: float,
    dyn_state: DynState,
    prefilter_scratch: ContactPrefilterScratch,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    collider_config: qd.template(),
    eps: float,
):
    """
    Dual-radius probe query: single SDF + normal pass yielding both GT and noised-radius results.

    Iterates the per-(env, sensor) deduplicated opposing-geom list built by ``_func_build_sensor_geom_idx``; every
    geom in that list contacts the sensor's tracked link, so the reported contact link is recovered as
    ``geoms_info.link_idx[i_g]``. AABB pre-filter expands by ``max(probe_radius_gt, probe_radius_m)`` so neither branch
    is silently skipped. Callers without a noised radius pass ``probe_radius_m == probe_radius_gt``.
    """
    penetration_gt_max = gs.qd_float(0.0)
    i_l_contact_gt = gs.qd_int(-1)
    contact_normal_gt = qd.Vector.zero(gs.qd_float, 3)
    penetration_m_max = gs.qd_float(0.0)
    i_l_contact_m = gs.qd_int(-1)
    contact_normal_m = qd.Vector.zero(gs.qd_float, 3)

    aabb_expansion = qd.max(probe_radius_gt, probe_radius_m)
    n_geoms = prefilter_scratch.n_geoms[i_s, i_b]
    for i_g_ in range(n_geoms):
        i_g = prefilter_scratch.geoms_idx[i_s, i_g_, i_b]
        if func_is_point_in_geom_aabb(i_g, i_b, probe_pos, aabb_expansion, dyn_state):
            g_pos = dyn_state.geoms.pos[i_g, i_b]
            g_quat = dyn_state.geoms.quat[i_g, i_b]
            sd = sdf.func_world_local(i_g, probe_pos, g_pos, g_quat, dyn_info.geoms, sdf_info)
            penetration_gt = probe_radius_gt - sd
            penetration_m = probe_radius_m - sd
            # Compute the SDF normal at most once across both branches.
            is_normal_needed = (penetration_gt > penetration_gt_max and penetration_gt > eps) or (
                penetration_m > penetration_m_max and penetration_m > eps
            )
            if is_normal_needed:
                normal = sdf.func_normal_world_local(
                    i_g, probe_pos, g_pos, g_quat, dyn_info.geoms, rigid_info, sdf_info, collider_config
                )
                i_l_contact = dyn_info.geoms.link_idx[i_g]
                if penetration_gt > penetration_gt_max and penetration_gt > eps:
                    penetration_gt_max = penetration_gt
                    i_l_contact_gt = i_l_contact
                    contact_normal_gt = normal
                if penetration_m > penetration_m_max and penetration_m > eps:
                    penetration_m_max = penetration_m
                    i_l_contact_m = i_l_contact
                    contact_normal_m = normal

    return penetration_gt_max, i_l_contact_gt, contact_normal_gt, penetration_m_max, i_l_contact_m, contact_normal_m


@qd.func
def _func_kinematic_spring_damper(
    i_b: int,
    i_l_sensor: int,
    penetration: float,
    i_l_contact: int,
    contact_normal: qd.types.vector(3),
    probe_pos: qd.types.vector(3),
    probe_pos_local: qd.types.vector(3),
    link_quat: qd.types.vector(4),
    normal_stiffness: float,
    normal_damping: float,
    normal_exponent: float,
    shear_scalar: float,
    twist_scalar: float,
    dyn_state: DynState,
):
    """
    Kinematic spring-damper force / torque in the sensor link frame from a single probe's contact query.

    Shared by the GT and measured branches of ``_kernel_kinematic_taxel`` (they differ only in which dual-radius
    query result is fed in). Returns ``(force_local, torque_local)``; both zero when ``penetration <= 0``.
    """
    force_local = qd.Vector.zero(gs.qd_float, 3)
    torque_local = qd.Vector.zero(gs.qd_float, 3)
    if penetration > 0:
        contact_normal_local = gu.qd_inv_transform_by_quat(contact_normal, link_quat)
        penetration_pow = qd.pow(penetration, normal_exponent)
        force_local = contact_normal_local * (normal_stiffness * penetration_pow)

        if i_l_contact >= 0:
            contact_vel = dyn_state.links.cd_vel[i_l_contact, i_b] + dyn_state.links.cd_ang[i_l_contact, i_b].cross(
                probe_pos - dyn_state.links.root_COM[i_l_contact, i_b]
            )
            sensor_cd_vel, sensor_cd_ang, _, _, sensor_root_com = func_sensor_link_motion(
                i_l_sensor, i_b, dyn_state.links
            )
            sensor_vel = sensor_cd_vel + sensor_cd_ang.cross(probe_pos - sensor_root_com)
            rel_vel_world = contact_vel - sensor_vel
            rel_vel_local = gu.qd_inv_transform_by_quat(rel_vel_world, link_quat)

            rel_vel_n = rel_vel_local.dot(contact_normal_local)
            v_t_local = rel_vel_local - contact_normal_local * rel_vel_n
            force_local = (
                force_local
                + contact_normal_local * (normal_damping * penetration_pow * rel_vel_n)
                - shear_scalar * v_t_local
            )

            rel_ang_world = dyn_state.links.cd_ang[i_l_contact, i_b] - sensor_cd_ang
            omega_n = rel_ang_world.dot(contact_normal)
            torque_local = probe_pos_local.cross(force_local) - contact_normal_local * (twist_scalar * omega_n)
        else:
            torque_local = probe_pos_local.cross(force_local)

    return force_local, torque_local


@qd.kernel(fastcache=True)
def _kernel_kinematic_taxel(
    i_slot: int,
    dyn_state: DynState,
    collider_state: ColliderState,
    sensors_state: SensorsState,
    prefilter_scratch: ContactPrefilterScratch,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    sensors_cache_info: SensorsCacheInfo,
    links_info: SensorsLinksInfo,
    contact_filter_info: ContactFilterInfo,
    probes_info: ProbesInfo,
    taxel_info: KinematicTaxelInfo,
    collider_config: qd.template(),
    eps: float,
    has_radius_noise: qd.template(),
    is_measured_equal_gt: qd.template(),
):
    """Prefilter opposing contacting geoms and evaluate kinematic spring-damper taxels in one launch (SDF path)."""
    n_sensors = links_info.links_idx.shape[0]
    total_n_probes = probes_info.positions.shape[0]
    B = sensors_state.ground_truth_timeline.shape[2]

    for i_s, i_b in qd.ndrange(n_sensors, B):
        _func_build_sensor_geom_idx(i_s, i_b, collider_state, prefilter_scratch, links_info, contact_filter_info)

    for i_p, i_b in qd.ndrange(total_n_probes, B):
        i_s = probes_info.sensor_idx[i_p]
        i_p_ = i_p - probes_info.sensor_probe_start[i_s]
        i_cache_start = sensors_cache_info.cache_start[i_s]
        n_probes = probes_info.n_probes[i_s]
        i_cache_force_start = i_cache_start + i_p_ * 3
        i_cache_torque_start = i_cache_start + n_probes * 3 + i_p_ * 3

        force_local_gt = qd.Vector.zero(gs.qd_float, 3)
        torque_local_gt = qd.Vector.zero(gs.qd_float, 3)
        force_local_m = qd.Vector.zero(gs.qd_float, 3)
        torque_local_m = qd.Vector.zero(gs.qd_float, 3)

        # Inactive filler probe (probe_radius == 0) or sensor with no contacting geoms skips queries entirely.
        probe_radius = probes_info.radii[i_p]
        if probe_radius > gs.qd_float(0.0) and prefilter_scratch.n_geoms[i_s, i_b] > 0:
            probe_pos_local = probes_info.positions[i_p]
            i_l_sensor = links_info.links_idx[i_s]
            link_pos, link_quat = func_sensor_link_pose(i_l_sensor, i_b, dyn_state.links)
            probe_pos = link_pos + gu.qd_transform_by_quat(probe_pos_local, link_quat)

            probe_radius_m = probe_radius
            if qd.static(has_radius_noise):
                probe_radius_noise = probes_info.radii_noise[i_p]
                if probe_radius_noise > eps:
                    probe_radius_m = func_noised_probe_radius(probe_radius, probe_radius_noise, eps)

            (
                penetration_gt_max,
                i_l_contact_gt,
                contact_normal_gt,
                penetration_m_max,
                i_l_contact_m,
                contact_normal_m,
            ) = _func_query_contact_depth(
                i_s,
                i_b,
                probe_pos,
                probe_radius,
                probe_radius_m,
                dyn_state,
                prefilter_scratch,
                dyn_info,
                rigid_info,
                sdf_info,
                collider_config,
                eps,
            )

            force_local_gt, torque_local_gt = _func_kinematic_spring_damper(
                i_b,
                i_l_sensor,
                penetration_gt_max,
                i_l_contact_gt,
                contact_normal_gt,
                probe_pos,
                probe_pos_local,
                link_quat,
                taxel_info.normal_stiffness[i_s],
                taxel_info.normal_damping[i_s],
                taxel_info.normal_exponent[i_s],
                taxel_info.shear_scalar[i_s],
                taxel_info.twist_scalar[i_s],
                dyn_state,
            )

            force_local_m = force_local_gt
            torque_local_m = torque_local_gt
            if qd.static(not is_measured_equal_gt):
                penetration_m_gained = penetration_m_max * probes_info.gains[i_p, i_b]
                force_local_m, torque_local_m = _func_kinematic_spring_damper(
                    i_b,
                    i_l_sensor,
                    penetration_m_gained,
                    i_l_contact_m,
                    contact_normal_m,
                    probe_pos,
                    probe_pos_local,
                    link_quat,
                    taxel_info.normal_stiffness[i_s],
                    taxel_info.normal_damping[i_s],
                    taxel_info.normal_exponent[i_s],
                    taxel_info.shear_scalar[i_s],
                    taxel_info.twist_scalar[i_s],
                    dyn_state,
                )

        for i in qd.static(range(3)):
            sensors_state.ground_truth_timeline[i_slot, i_cache_force_start + i, i_b] = force_local_gt[i]
            sensors_state.ground_truth_timeline[i_slot, i_cache_torque_start + i, i_b] = torque_local_gt[i]
            sensors_state.measured_timeline[i_slot, i_cache_force_start + i, i_b] = force_local_m[i]
            sensors_state.measured_timeline[i_slot, i_cache_torque_start + i, i_b] = torque_local_m[i]


@qd.kernel(fastcache=True)
def _kernel_contact_depth_probe(
    i_slot: int,
    dyn_state: DynState,
    collider_state: ColliderState,
    sensors_state: SensorsState,
    prefilter_scratch: ContactPrefilterScratch,
    dyn_info: DynInfo,
    sdf_info: SDFInfo,
    sensors_cache_info: SensorsCacheInfo,
    links_info: SensorsLinksInfo,
    contact_filter_info: ContactFilterInfo,
    probes_info: ProbesInfo,
    eps: float,
    has_radius_noise: qd.template(),
):
    """Prefilter opposing contacting geoms and evaluate contact depth probes in one launch (SDF path)."""
    n_sensors = links_info.links_idx.shape[0]
    total_n_probes = probes_info.positions.shape[0]
    B = sensors_state.ground_truth_timeline.shape[2]

    for i_s, i_b in qd.ndrange(n_sensors, B):
        _func_build_sensor_geom_idx(i_s, i_b, collider_state, prefilter_scratch, links_info, contact_filter_info)

    for i_p, i_b in qd.ndrange(total_n_probes, B):
        i_s = probes_info.sensor_idx[i_p]
        i_cache = sensors_cache_info.cache_start[i_s] + i_p - probes_info.sensor_probe_start[i_s]
        penetration_gt_max = gs.qd_float(0.0)
        penetration_m_gained = gs.qd_float(0.0)

        probe_radius = probes_info.radii[i_p]
        if probe_radius > gs.qd_float(0.0) and prefilter_scratch.n_geoms[i_s, i_b] > 0:
            probe_pos_local = probes_info.positions[i_p]
            i_l_sensor = links_info.links_idx[i_s]
            link_pos, link_quat = func_sensor_link_pose(i_l_sensor, i_b, dyn_state.links)
            probe_pos = link_pos + gu.qd_transform_by_quat(probe_pos_local, link_quat)

            probe_radius_m = probe_radius
            if qd.static(has_radius_noise):
                probe_radius_noise = probes_info.radii_noise[i_p]
                if probe_radius_noise > eps:
                    probe_radius_m = func_noised_probe_radius(probe_radius, probe_radius_noise, eps)

            penetration_gt_max, penetration_m_max = _func_query_contact_depth_penetration(
                i_s,
                i_b,
                probe_pos,
                probe_radius,
                probe_radius_m,
                dyn_state,
                prefilter_scratch,
                dyn_info,
                sdf_info,
            )
            # The gain applies to the measured branch alone
            penetration_m_gained = penetration_m_max * probes_info.gains[i_p, i_b]

        sensors_state.ground_truth_timeline[i_slot, i_cache, i_b] = penetration_gt_max
        sensors_state.measured_timeline[i_slot, i_cache, i_b] = penetration_m_gained


# ============================ Raycast / BVH contact-depth path ============================


# Fastcache stays off for a kernel taking a visitor or a target (see RaycastTarget)
@qd.kernel
def _kernel_contact_depth_probe_bvh(
    i_slot: int,
    dyn_state: DynState,
    collider_state: ColliderState,
    sensors_state: SensorsState,
    prefilter_scratch: ContactPrefilterScratch,
    candidate_geoms: CandidateGeoms,
    sensors_cache_info: SensorsCacheInfo,
    links_info: SensorsLinksInfo,
    contact_filter_info: ContactFilterInfo,
    probes_info: ProbesInfo,
    closest_query: qd.template(),
    eps: float,
    has_radius_noise: qd.template(),
):
    """Build candidate-geom masks and evaluate contact depth probes via BVH closest-point query in one launch."""
    n_sensors = links_info.links_idx.shape[0]
    total_n_probes = probes_info.positions.shape[0]
    B = sensors_state.ground_truth_timeline.shape[2]

    for i_s, i_b in qd.ndrange(n_sensors, B):
        _func_build_sensor_candidate_geoms(
            i_s, i_b, collider_state, prefilter_scratch, candidate_geoms, links_info, contact_filter_info
        )

    for i_p, i_b in qd.ndrange(total_n_probes, B):
        i_s = probes_info.sensor_idx[i_p]
        i_cache = sensors_cache_info.cache_start[i_s] + i_p - probes_info.sensor_probe_start[i_s]
        penetration_gt = gs.qd_float(0.0)
        penetration_m_gained = gs.qd_float(0.0)

        probe_radius = probes_info.radii[i_p]
        if probe_radius > gs.qd_float(0.0) and prefilter_scratch.n_contacts[i_s, i_b] > 0:
            probe_pos_local = probes_info.positions[i_p]
            i_l_sensor = links_info.links_idx[i_s]
            link_pos, link_quat = func_sensor_link_pose(i_l_sensor, i_b, dyn_state.links)
            probe_pos = link_pos + gu.qd_transform_by_quat(probe_pos_local, link_quat)

            probe_radius_m = probe_radius
            if qd.static(has_radius_noise):
                probe_radius_noise = probes_info.radii_noise[i_p]
                if probe_radius_noise > eps:
                    probe_radius_m = func_noised_probe_radius(probe_radius, probe_radius_noise, eps)

            sd, _i_g_closest, _normal_closest = closest_query.func_closest(
                i_b, i_p, probe_pos, radius=qd.max(probe_radius, probe_radius_m)
            )
            # The penetration keeps growing as the probe goes in, matching the R - sd of the SDF path
            penetration_gt = qd.max(gs.qd_float(0.0), probe_radius - sd)
            penetration_m = qd.max(gs.qd_float(0.0), probe_radius_m - sd)
            penetration_m_gained = penetration_m * probes_info.gains[i_p, i_b]

        sensors_state.ground_truth_timeline[i_slot, i_cache, i_b] = penetration_gt
        sensors_state.measured_timeline[i_slot, i_cache, i_b] = penetration_m_gained


# Fastcache stays off for a kernel taking a visitor or a target (see RaycastTarget)
@qd.kernel
def _kernel_kinematic_taxel_bvh(
    i_slot: int,
    dyn_state: DynState,
    collider_state: ColliderState,
    sensors_state: SensorsState,
    prefilter_scratch: ContactPrefilterScratch,
    candidate_geoms: CandidateGeoms,
    dyn_info: DynInfo,
    sensors_cache_info: SensorsCacheInfo,
    links_info: SensorsLinksInfo,
    contact_filter_info: ContactFilterInfo,
    probes_info: ProbesInfo,
    taxel_info: KinematicTaxelInfo,
    closest_query: qd.template(),
    eps: float,
    has_radius_noise: qd.template(),
    is_measured_equal_gt: qd.template(),
):
    """Build candidate-geom masks and evaluate kinematic spring-damper taxels via BVH closest-point query."""
    n_sensors = links_info.links_idx.shape[0]
    total_n_probes = probes_info.positions.shape[0]
    B = sensors_state.ground_truth_timeline.shape[2]

    for i_s, i_b in qd.ndrange(n_sensors, B):
        _func_build_sensor_candidate_geoms(
            i_s, i_b, collider_state, prefilter_scratch, candidate_geoms, links_info, contact_filter_info
        )

    for i_p, i_b in qd.ndrange(total_n_probes, B):
        i_s = probes_info.sensor_idx[i_p]
        i_p_ = i_p - probes_info.sensor_probe_start[i_s]
        i_cache_start = sensors_cache_info.cache_start[i_s]
        n_probes = probes_info.n_probes[i_s]
        i_cache_force_start = i_cache_start + i_p_ * 3
        i_cache_torque_start = i_cache_start + n_probes * 3 + i_p_ * 3

        force_local_gt = qd.Vector.zero(gs.qd_float, 3)
        torque_local_gt = qd.Vector.zero(gs.qd_float, 3)
        force_local_m = qd.Vector.zero(gs.qd_float, 3)
        torque_local_m = qd.Vector.zero(gs.qd_float, 3)

        probe_radius = probes_info.radii[i_p]
        if probe_radius > gs.qd_float(0.0) and prefilter_scratch.n_contacts[i_s, i_b] > 0:
            probe_pos_local = probes_info.positions[i_p]
            i_l_sensor = links_info.links_idx[i_s]
            link_pos, link_quat = func_sensor_link_pose(i_l_sensor, i_b, dyn_state.links)
            probe_pos = link_pos + gu.qd_transform_by_quat(probe_pos_local, link_quat)

            probe_radius_m = probe_radius
            if qd.static(has_radius_noise):
                probe_radius_noise = probes_info.radii_noise[i_p]
                if probe_radius_noise > eps:
                    probe_radius_m = func_noised_probe_radius(probe_radius, probe_radius_noise, eps)

            sd, i_g_closest, normal_closest = closest_query.func_closest(
                i_b, i_p, probe_pos, radius=qd.max(probe_radius, probe_radius_m)
            )
            # The penetration keeps growing as the probe goes in, matching the R - sd of the SDF path
            penetration_gt = qd.max(gs.qd_float(0.0), probe_radius - sd)
            penetration_m = qd.max(gs.qd_float(0.0), probe_radius_m - sd)
            # The link and the normal are meaningful only for a branch reporting contact
            i_l_closest = dyn_info.geoms.link_idx[qd.max(i_g_closest, 0)]
            i_l_contact_gt = i_l_closest if penetration_gt > 0.0 else -1
            i_l_contact_m = i_l_closest if penetration_m > 0.0 else -1
            contact_normal_gt = normal_closest if penetration_gt > 0.0 else qd.Vector.zero(gs.qd_float, 3)
            contact_normal_m = normal_closest if penetration_m > 0.0 else qd.Vector.zero(gs.qd_float, 3)

            force_local_gt, torque_local_gt = _func_kinematic_spring_damper(
                i_b,
                i_l_sensor,
                penetration_gt,
                i_l_contact_gt,
                contact_normal_gt,
                probe_pos,
                probe_pos_local,
                link_quat,
                taxel_info.normal_stiffness[i_s],
                taxel_info.normal_damping[i_s],
                taxel_info.normal_exponent[i_s],
                taxel_info.shear_scalar[i_s],
                taxel_info.twist_scalar[i_s],
                dyn_state,
            )

            force_local_m = force_local_gt
            torque_local_m = torque_local_gt
            if qd.static(not is_measured_equal_gt):
                penetration_m_gained = penetration_m * probes_info.gains[i_p, i_b]
                force_local_m, torque_local_m = _func_kinematic_spring_damper(
                    i_b,
                    i_l_sensor,
                    penetration_m_gained,
                    i_l_contact_m,
                    contact_normal_m,
                    probe_pos,
                    probe_pos_local,
                    link_quat,
                    taxel_info.normal_stiffness[i_s],
                    taxel_info.normal_damping[i_s],
                    taxel_info.normal_exponent[i_s],
                    taxel_info.shear_scalar[i_s],
                    taxel_info.twist_scalar[i_s],
                    dyn_state,
                )

        for i in qd.static(range(3)):
            sensors_state.ground_truth_timeline[i_slot, i_cache_force_start + i, i_b] = force_local_gt[i]
            sensors_state.ground_truth_timeline[i_slot, i_cache_torque_start + i, i_b] = torque_local_gt[i]
            sensors_state.measured_timeline[i_slot, i_cache_force_start + i, i_b] = force_local_m[i]
            sensors_state.measured_timeline[i_slot, i_cache_torque_start + i, i_b] = torque_local_m[i]


class KinematicTactileArrayMixin(ContactDepthQueryArrayMixin, ProbeSensorArrayMixin, ContactFilterArrayMixin):
    """Array mixin for the contact-depth probe family (ContactDepthProbe, ContactProbe, KinematicTaxel)."""

    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        n_envs_ = self.n_envs_
        is_raycast = self.contact_depth_query == "raycast"
        self.prefilter_scratch = ContactPrefilterScratch(
            sizes={
                "sensors": self.n_sensors,
                "max_contacts_per_sensor": _MAX_CONTACTS_PER_SENSOR,
                "max_geoms_per_sensor": _MAX_GEOMS_PER_SENSOR,
                "envs": n_envs_,
            },
            unused={
                (ContactPrefilterScratch.contacts_idx, ContactPrefilterScratch.n_contacts): not is_raycast,
                (ContactPrefilterScratch.geoms_idx, ContactPrefilterScratch.n_geoms): is_raycast,
            },
        )
        # The candidate geoms of each sensor are its contacts, scattered every step
        if is_raycast:
            self.candidate_geoms = CandidateGeoms(
                sizes=dict(candidate_sensors=self.n_sensors, candidate_geoms=self.solver.n_geoms, envs=n_envs_)
            )
            self.closest_query = self._raycast_context.collision_target.build_closest_query(
                tensor_to_array(self.probe_sensor_idx), self.candidate_geoms
            )

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "prefilter_scratch")


class ContactDepthProbeSensorArray(
    ViscoelasticHysteresisArrayMixin,
    KinematicTactileArrayMixin,
    RigidSensorArrayMixin,
    SimpleSensorArray[ContactDepthProbeOptions, torch.Tensor],
):
    """Array of ContactDepthProbe sensors returning contact depth in meters per probe."""

    def _get_return_format(self, sensor: Sensor) -> tuple[int, ...]:
        return sensor._probe_layout_shape

    def _get_cache_dtype(self) -> torch.dtype:
        return gs.tc_float

    def _update_current_timestep_data(self, ground_truth_slot_0: torch.Tensor, measured_slot_0: torch.Tensor) -> None:
        solver = self.solver
        i_slot = int(self._measured_timeline.idx)
        if self.contact_depth_query == "sdf":
            _kernel_contact_depth_probe(
                i_slot,
                solver.dyn_state,
                solver.collider.collider_state,
                self.sensors_state,
                self.prefilter_scratch,
                solver.dyn_info,
                solver.collider.sdf.sdf_info,
                self.sensors_cache_info,
                self.links_info,
                self.contact_filter_info,
                self.probes_info,
                eps=gs.EPS,
                has_radius_noise=self.has_any_probe_radius_noise,
            )
        else:
            _kernel_contact_depth_probe_bvh(
                i_slot,
                solver.dyn_state,
                solver.collider.collider_state,
                self.sensors_state,
                self.prefilter_scratch,
                self.candidate_geoms,
                self.sensors_cache_info,
                self.links_info,
                self.contact_filter_info,
                self.probes_info,
                self.closest_query,
                eps=gs.EPS,
                has_radius_noise=self.has_any_probe_radius_noise,
            )

    def _update_markers(self, i_s: int, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        sensor = self._sensors[i_s]
        # The depths follow the contacts and the poses of the configuration
        invalidated_by = {self.solver: (StateChange.GEOMETRY,), sensor: (StateChange.MODEL,)}
        return self._update_probes_markers(
            i_s,
            markers,
            envs_idx,
            is_contact=sensor.read_ground_truth(envs_idx) >= gs.EPS,
            invalidated_by=invalidated_by,
        )


class ContactDepthProbeSensor(
    ContactDepthQuerySensorMixin,
    ProbeSensorMixin,
    RigidSensorMixin,
    SimpleSensor[ContactDepthProbeOptions, ContactDepthProbeSensorArray],
):
    """Returns contact depth in meters per probe."""


class ContactProbeSensorArray(ContactDepthProbeSensorArray):
    """Array of ContactProbe sensors returning boolean contact per probe with optional Schmitt-trigger hysteresis."""

    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        contact_threshold = torch.tensor(
            [sensor.options.contact_threshold for sensor in self._sensors], dtype=gs.tc_float, device=gs.device
        )
        release_threshold = torch.tensor(
            [
                sensor.options.contact_threshold
                if sensor.options.release_threshold is None
                else sensor.options.release_threshold
                for sensor in self._sensors
            ],
            dtype=gs.tc_float,
            device=gs.device,
        )
        n_cols = sum(self.cache_sizes)
        i_p = torch.arange(self.total_n_probes, device=gs.device, dtype=gs.tc_int)
        i_s = self.probe_sensor_idx
        cache_idx = (self.sensor_cache_start[i_s] + i_p - self.sensor_probe_start[i_s]).to(dtype=torch.int64)
        self.contact_probe_info = ContactProbeInfo(sizes={"cols": n_cols})
        self.enter_row = qd_to_torch(self.contact_probe_info.enter_threshold, copy=False)
        self.exit_row = qd_to_torch(self.contact_probe_info.exit_threshold, copy=False)
        self.enter_row.zero_()
        self.enter_row.scatter_(0, cache_idx, contact_threshold[i_s])
        self.exit_row.zero_()
        self.exit_row.scatter_(0, cache_idx, release_threshold[i_s])
        if gs.backend == gs.metal:
            torch.mps.synchronize()

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "contact_probe_info")

    def _get_cache_dtype(self) -> torch.dtype:
        return gs.tc_bool

    def _get_intermediate_dtype(self) -> torch.dtype:
        return gs.tc_float

    def _post_process(self, tensor: torch.Tensor, timeline: "TensorRingBuffer", *, is_measured: bool) -> torch.Tensor:
        above_enter = tensor > self.enter_row.unsqueeze(0)
        above_exit = tensor > self.exit_row.unsqueeze(0)
        prev_state = timeline.at(0, copy=False)
        return above_enter | (prev_state & above_exit)

    def _step_return_pipeline(self) -> None:
        self._ground_truth_return_timeline.rotate()
        i_ret_slot = int(self._ground_truth_return_timeline.idx)
        i_prev_ret_slot = (i_ret_slot - 1) % self._ground_truth_return_timeline.N
        _kernel_contact_probe_push_return_and_delay(
            i_ret_slot,
            i_prev_ret_slot,
            self.sensors_state,
            self.sensors_return_state,
            self.sensors_jitter_info,
            self.sensors_delay_info,
            self.contact_probe_info,
            has_delay=self.has_any_delay,
            has_jitter=self.has_any_jitter,
        )

    def _update_markers(self, i_s: int, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        sensor = self._sensors[i_s]
        # The latched contacts follow the contacts and the poses of the configuration
        invalidated_by = {self.solver: (StateChange.GEOMETRY,), sensor: (StateChange.MODEL,)}
        return self._update_probes_markers(
            i_s, markers, envs_idx, is_contact=sensor.read_ground_truth(envs_idx), invalidated_by=invalidated_by
        )


class ContactProbeSensor(ContactDepthProbeSensor, SimpleSensor[ContactProbeOptions, ContactProbeSensorArray]):
    """Returns boolean contact per probe with optional Schmitt-trigger hysteresis."""


class KinematicTaxelReturnType(NamedTuple):
    """
    Parameters
    ----------
    force: torch.Tensor, shape ([n_envs,] n_probes, 3)
        Estimated contact force in the link frame from the kinematic spring-damper model.
    torque: torch.Tensor, shape ([n_envs,] n_probes, 3)
    """

    force: torch.Tensor
    torque: torch.Tensor


class KinematicTaxelSensorArray(
    ViscoelasticHysteresisArrayMixin,
    SpatialCrosstalkArrayMixin,
    KinematicTactileArrayMixin,
    RigidSensorArrayMixin,
    SimpleSensorArray[KinematicTaxelOptions, KinematicTaxelReturnType],
):
    """Array of kinematic taxels: spring-damper force and torque per probe from contact geometry and relative motion."""

    # Two channel groups: force xyz followed by torque xyz (probe-major within each group).
    _taxel_channel_groups: ClassVar[int] = 2

    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        self.taxel_info = KinematicTaxelInfo(sizes={"sensors": self.n_sensors})
        self.taxel_info.normal_stiffness.from_numpy(
            np.array([sensor.options.normal_stiffness for sensor in self._sensors], dtype=gs.np_float)
        )
        self.taxel_info.normal_damping.from_numpy(
            np.array([sensor.options.normal_damping for sensor in self._sensors], dtype=gs.np_float)
        )
        self.taxel_info.normal_exponent.from_numpy(
            np.array([sensor.options.normal_exponent for sensor in self._sensors], dtype=gs.np_float)
        )
        self.taxel_info.shear_scalar.from_numpy(
            np.array([sensor.options.shear_scalar for sensor in self._sensors], dtype=gs.np_float)
        )
        self.taxel_info.twist_scalar.from_numpy(
            np.array([sensor.options.twist_scalar for sensor in self._sensors], dtype=gs.np_float)
        )

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "taxel_info")

    def _get_return_format(self, sensor: Sensor) -> tuple[tuple[int, ...], ...]:
        shape = (*sensor._probe_layout_shape, 3)
        return shape, shape

    def _get_cache_dtype(self) -> torch.dtype:
        return gs.tc_float

    def _update_current_timestep_data(self, ground_truth_slot_0: torch.Tensor, measured_slot_0: torch.Tensor) -> None:
        solver = self.solver
        i_slot = int(self._measured_timeline.idx)
        # The measured branch is provably identical to GT (and the kernel can skip recomputing it) when no probe
        # has a noised sensing radius and no probe has a non-unit measured-branch gain.
        is_measured_equal_gt = not self.has_any_probe_radius_noise and not self.has_any_probe_gain
        if self.contact_depth_query == "sdf":
            _kernel_kinematic_taxel(
                i_slot,
                solver.dyn_state,
                solver.collider.collider_state,
                self.sensors_state,
                self.prefilter_scratch,
                solver.dyn_info,
                solver.rigid_info,
                solver.collider.sdf.sdf_info,
                self.sensors_cache_info,
                self.links_info,
                self.contact_filter_info,
                self.probes_info,
                self.taxel_info,
                solver.collider.collider_config,
                eps=gs.EPS,
                has_radius_noise=self.has_any_probe_radius_noise,
                is_measured_equal_gt=is_measured_equal_gt,
            )
        else:
            _kernel_kinematic_taxel_bvh(
                i_slot,
                solver.dyn_state,
                solver.collider.collider_state,
                self.sensors_state,
                self.prefilter_scratch,
                self.candidate_geoms,
                solver.dyn_info,
                self.sensors_cache_info,
                self.links_info,
                self.contact_filter_info,
                self.probes_info,
                self.taxel_info,
                self.closest_query,
                eps=gs.EPS,
                has_radius_noise=self.has_any_probe_radius_noise,
                is_measured_equal_gt=is_measured_equal_gt,
            )

    def _update_markers(self, i_s: int, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        sensor = self._sensors[i_s]
        force = sensor.read_ground_truth(envs_idx).force
        # The forces follow the contacts and the poses of the configuration, and the relative velocities
        invalidated_by = {
            self.solver: (StateChange.GEOMETRY, StateChange.DYNAMICS),
            sensor: (StateChange.MODEL,),
        }
        return self._update_probes_markers(
            i_s, markers, envs_idx, is_contact=torch.linalg.norm(force, dim=-1) >= gs.EPS, invalidated_by=invalidated_by
        )


class KinematicTaxelSensor(
    SpatialCrosstalkSensorMixin,
    ContactDepthQuerySensorMixin,
    ProbeSensorMixin,
    RigidSensorMixin,
    SimpleSensor[KinematicTaxelOptions, KinematicTaxelSensorArray],
):
    """Kinematic taxels: spring-damper force and torque per probe from contact geometry and relative motion."""
