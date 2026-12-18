from collections.abc import Iterator
from typing import TYPE_CHECKING, NamedTuple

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
from genesis.utils.data import ENVS, ConfigItem, Data, DataItem, DataKind, Size, eoa, field, iter_data
from genesis.utils.misc import qd_to_torch, tensor_to_array
from genesis.utils.raycast_qd import CandidateGeoms
from genesis.utils.sdf import SDFInfo

from .base_sensor import (
    SENSORS,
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
    func_advance_step_counters,
    func_finalize_float_field,
    func_sensor_link_motion,
    func_sensor_link_pose,
)
from .contact_force import ContactFilterArrayMixin, ContactFilterInfo, _func_is_link_filtered
from .probe import PROBES, ProbeSensorArrayMixin, ProbeSensorMixin, ProbesInfo, func_noised_probe_radius
from .tactile_shared import (
    ContactDepthQueryArrayMixin,
    ContactDepthQuerySensorMixin,
    SpatialCrosstalkArrayMixin,
    SpatialCrosstalkSensorMixin,
    ViscoelasticHysteresisArrayMixin,
)

if TYPE_CHECKING:
    from genesis.utils.ring_buffer import TensorRingBuffer


# Per-(env, sensor) cap on the deduplicated opposing-geom list consumed by ``_func_query_contact_depth`` and
# ``_func_query_contact_depth_penetration`` (the SDF path). Counts distinct contacting geoms, not contact points: one
# pressing geom is a single entry regardless of how many contact points multicontact emits. A single rigid sensor link
# touching >64 distinct geoms at once is implausible, so 64 is generous and overflow silently truncates.
_MAX_GEOMS_PER_SENSOR = 64

GEOMS_PER_SENSOR = Size("geoms_per_sensor")


class ContactDepthState(Data, kind=DataKind.STATE):
    """Ground-truth and measured contact-depth timelines of a contact-depth probe array."""

    ground_truth_timeline: qd.Tensor = field(float, shape=(TIMELINE_DEPTH, PROBES, ENVS))
    measured_timeline: qd.Tensor = field(float, shape=(TIMELINE_DEPTH, PROBES, ENVS))


class TaxelSample(Data):
    """Force and torque 3-vectors of a taxel array."""

    force: qd.Tensor = field((float, 3))
    torque: qd.Tensor = field((float, 3))


class TaxelState(Data, kind=DataKind.STATE):
    """Ground-truth and measured force/torque timelines of a kinematic taxel array."""

    ground_truth_timeline: TaxelSample = field(shape=(TIMELINE_DEPTH, PROBES, ENVS))
    measured_timeline: TaxelSample = field(shape=(TIMELINE_DEPTH, PROBES, ENVS))


class ContactPrefilterScratch(Data, kind=DataKind.SCRATCH):
    """Per-step prefiltered contact counts and opposing-geom lists for kinematic tactile queries."""

    n_contacts: qd.Tensor = field(int, shape=(SENSORS, ENVS))
    geoms_idx: qd.Tensor = field(int, shape=(SENSORS, GEOMS_PER_SENSOR, ENVS))
    n_geoms: qd.Tensor = field(int, shape=(SENSORS, ENVS))


class KinematicTaxelInfo(Data, kind=DataKind.CONSTANT):
    """Per-sensor spring-damper parameters of a kinematic taxel array."""

    normal_stiffness: qd.Tensor = field(float, shape=(SENSORS,))
    normal_damping: qd.Tensor = field(float, shape=(SENSORS,))
    normal_exponent: qd.Tensor = field(float, shape=(SENSORS,))
    shear_scalar: qd.Tensor = field(float, shape=(SENSORS,))
    twist_scalar: qd.Tensor = field(float, shape=(SENSORS,))


@qd.func
def _func_prefilter_sensor_contacts(
    i_s: int,
    i_b: int,
    collider_state: ColliderState,
    prefilter_scratch: ContactPrefilterScratch,
    attachment_info: SensorAttachmentInfo,
    contact_filter_info: ContactFilterInfo,
    closest_query: qd.template(),
    is_bvh: qd.template(),
):
    """Prefilter one sensor's contacts into either a deduplicated geom list (SDF) or a candidate-geom mask (BVH).

    Filtering runs before the per-sensor cap so filtered counterpart links cannot consume slots ahead of valid
    contacts. Only the opposing geom of each contact is marked, never the sensor's own geom: otherwise the BVH
    closest-point search would latch onto the sensor's own surface and pin every probe's depth to its radius.
    """
    if qd.static(is_bvh):
        closest_query.func_clear_candidates(i_s, i_b)

    i_l = attachment_info.links_idx[i_s]
    n_added = gs.qd_int(0)
    n_contacts = collider_state.n_contacts[i_b]
    for i_c_ in range(n_contacts):
        i_c = collider_state.contact_sort_idx[i_c_, i_b]
        i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
        i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
        # A self-contact (sensor link on both sides) is handled symmetrically across both sides
        is_matched = False
        for i_side in qd.static(range(2)):
            i_l_side = i_la if i_side == 0 else i_lb
            i_l_counterpart = i_lb if i_side == 0 else i_la
            if i_l_side == i_l and not _func_is_link_filtered(i_s, i_l_counterpart, contact_filter_info):
                is_matched = True
                i_g = (
                    collider_state.contact_data.geom_b_idx[i_c, i_b]
                    if i_side == 0
                    else collider_state.contact_data.geom_a_idx[i_c, i_b]
                )
                if qd.static(is_bvh):
                    closest_query.func_mark_candidate(i_s, i_g, i_b)
                else:
                    is_listed = False
                    for j_g_ in range(n_added):
                        if prefilter_scratch.geoms_idx[i_s, j_g_, i_b] == i_g:
                            is_listed = True
                    if not is_listed and n_added < prefilter_scratch.geoms_idx.shape[1]:
                        prefilter_scratch.geoms_idx[i_s, n_added, i_b] = i_g
                        n_added = n_added + 1
        if qd.static(is_bvh):
            if is_matched:
                n_added = n_added + 1
    if qd.static(is_bvh):
        prefilter_scratch.n_contacts[i_s, i_b] = n_added
    else:
        prefilter_scratch.n_geoms[i_s, i_b] = n_added


@qd.func
def _func_query_contact_depth_penetration(
    i_b: int,
    i_s: int,
    probe_pos: qd.types.vector(3),
    probe_radius_gt: float,
    probe_radius_m: float,
    prefilter_scratch: ContactPrefilterScratch,
    dyn_state: DynState,
    dyn_info: DynInfo,
    sdf_info: SDFInfo,
):
    """
    Max probe penetration from SDF over the sensor link's unique opposing geoms, dual-radius.
    """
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
    i_b: int,
    i_s: int,
    probe_pos: qd.types.vector(3),
    probe_radius_gt: float,
    probe_radius_m: float,
    prefilter_scratch: ContactPrefilterScratch,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    collider_config: qd.template(),
    eps: float,
):
    """Dual-radius probe query yielding both ground-truth and noised-radius depth and contact normals.

    The geom AABB is expanded by ``max(probe_radius_gt, probe_radius_m)`` so a single pass serves both branches, and
    the contacting link index is recovered from ``dyn_info.geoms.link_idx[i_g]``.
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
            force_local += (
                contact_normal_local * (normal_damping * penetration_pow * rel_vel_n) - shear_scalar * v_t_local
            )

            rel_ang_world = dyn_state.links.cd_ang[i_l_contact, i_b] - sensor_cd_ang
            omega_n = rel_ang_world.dot(contact_normal)
            torque_local = probe_pos_local.cross(force_local) - contact_normal_local * (twist_scalar * omega_n)
        else:
            torque_local = probe_pos_local.cross(force_local)

    return force_local, torque_local


@qd.func
def _func_eval_kinematic_taxel_branches(
    i_b: int,
    i_s: int,
    i_p: int,
    i_l_sensor: int,
    i_l_contact_gt: int,
    i_l_contact_m: int,
    penetration_gt: float,
    contact_normal_gt: qd.types.vector(3),
    penetration_m: float,
    contact_normal_m: qd.types.vector(3),
    probe_pos: qd.types.vector(3),
    probe_pos_local: qd.types.vector(3),
    link_quat: qd.types.vector(4),
    dyn_state: DynState,
    probes_info: ProbesInfo,
    taxel_info: KinematicTaxelInfo,
    is_measured_equal_gt: bool,
):
    """Evaluate the ground-truth branch, then the measured one when it differs, through one instance of the model."""
    # Gain scales measured penetration only; force/torque then scale as ``gain ** normal_exponent``.
    penetration_m_gained = penetration_m * probes_info.gains[i_p, i_b]
    force_gt = qd.Vector.zero(gs.qd_float, 3)
    torque_gt = qd.Vector.zero(gs.qd_float, 3)
    force_m = qd.Vector.zero(gs.qd_float, 3)
    torque_m = qd.Vector.zero(gs.qd_float, 3)
    for i_branch in range(1 if is_measured_equal_gt else 2):
        is_gt = i_branch == 0
        penetration, i_l_contact, contact_normal = penetration_m_gained, i_l_contact_m, contact_normal_m
        if is_gt:
            penetration, i_l_contact, contact_normal = penetration_gt, i_l_contact_gt, contact_normal_gt
        force, torque = _func_kinematic_spring_damper(
            i_b,
            i_l_sensor,
            penetration,
            i_l_contact,
            contact_normal,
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
        if is_gt:
            force_gt = force
            torque_gt = torque
        if not is_gt or is_measured_equal_gt:
            force_m = force
            torque_m = torque
    return force_gt, torque_gt, force_m, torque_m


@qd.kernel(fastcache=True)
def _kernel_kinematic_taxel(
    i_slot: int,
    rng_seed: int,
    rng_step: int,
    taxel_state: TaxelState,
    prefilter_scratch: ContactPrefilterScratch,
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    attachment_info: SensorAttachmentInfo,
    contact_filter_info: ContactFilterInfo,
    probes_info: ProbesInfo,
    taxel_info: KinematicTaxelInfo,
    collider_config: qd.template(),
    eps: float,
    is_measured_equal_gt: bool,
):
    B = taxel_state.ground_truth_timeline.force.shape[2]
    for i_s, i_b in qd.ndrange(attachment_info.links_idx.shape[0], B, axes=qd.static(eoa(prefilter_scratch.n_geoms))):
        _func_prefilter_sensor_contacts(
            i_s,
            i_b,
            collider_state,
            prefilter_scratch,
            attachment_info,
            contact_filter_info,
            closest_query=None,
            is_bvh=False,
        )

    for i_p, i_b in qd.ndrange(
        probes_info.positions.shape[0], B, axes=qd.static(eoa(taxel_state.ground_truth_timeline.force))
    ):
        i_s = probes_info.probes_sensor_idx[i_p]
        probe_radius = probes_info.radii[i_p]
        force_local_gt = qd.Vector.zero(gs.qd_float, 3)
        torque_local_gt = qd.Vector.zero(gs.qd_float, 3)
        force_local_m = qd.Vector.zero(gs.qd_float, 3)
        torque_local_m = qd.Vector.zero(gs.qd_float, 3)

        # Zero-radius filler probes (grid padding) emit zero force/torque and skip all geometry queries
        if probe_radius > gs.qd_float(0.0) and prefilter_scratch.n_geoms[i_s, i_b] > 0:
            probe_pos_local = probes_info.positions[i_p]
            i_l_sensor = attachment_info.links_idx[i_s]
            link_pos, link_quat = func_sensor_link_pose(i_l_sensor, i_b, dyn_state.links)
            probe_pos = link_pos + gu.qd_transform_by_quat(probe_pos_local, link_quat)

            probe_radius_noise = probes_info.radii_noise[i_p]
            probe_radius_m = (
                func_noised_probe_radius(i_p, i_b, probe_radius, probe_radius_noise, rng_seed, rng_step, eps)
                if probe_radius_noise > eps
                else probe_radius
            )

            (
                penetration_gt_max,
                i_l_contact_gt,
                contact_normal_gt,
                penetration_m_max,
                i_l_contact_m,
                contact_normal_m,
            ) = _func_query_contact_depth(
                i_b,
                i_s,
                probe_pos,
                probe_radius,
                probe_radius_m,
                prefilter_scratch,
                dyn_state,
                dyn_info,
                rigid_info,
                sdf_info,
                collider_config,
                eps,
            )

            force_local_gt, torque_local_gt, force_local_m, torque_local_m = _func_eval_kinematic_taxel_branches(
                i_b,
                i_s,
                i_p,
                i_l_sensor,
                i_l_contact_gt,
                i_l_contact_m,
                penetration_gt_max,
                contact_normal_gt,
                penetration_m_max,
                contact_normal_m,
                probe_pos,
                probe_pos_local,
                link_quat,
                dyn_state,
                probes_info,
                taxel_info,
                is_measured_equal_gt,
            )

        taxel_state.ground_truth_timeline.force[i_slot, i_p, i_b] = force_local_gt
        taxel_state.ground_truth_timeline.torque[i_slot, i_p, i_b] = torque_local_gt
        taxel_state.measured_timeline.force[i_slot, i_p, i_b] = force_local_m
        taxel_state.measured_timeline.torque[i_slot, i_p, i_b] = torque_local_m


@qd.func
def _func_contact_depth_probe(
    i_slot_in: int,
    rng_seed: int,
    rng_step_in: int,
    depth_state: ContactDepthState,
    prefilter_scratch: ContactPrefilterScratch,
    counters: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    sdf_info: SDFInfo,
    attachment_info: SensorAttachmentInfo,
    contact_filter_info: ContactFilterInfo,
    probes_info: ProbesInfo,
    eps: float,
    use_counters: qd.template(),
):
    B = depth_state.ground_truth_timeline.shape[2]
    for i_s, i_b in qd.ndrange(attachment_info.links_idx.shape[0], B, axes=qd.static(eoa(prefilter_scratch.n_geoms))):
        _func_prefilter_sensor_contacts(
            i_s,
            i_b,
            collider_state,
            prefilter_scratch,
            attachment_info,
            contact_filter_info,
            closest_query=None,
            is_bvh=False,
        )

    for i_p, i_b in qd.ndrange(
        probes_info.positions.shape[0], B, axes=qd.static(eoa(depth_state.ground_truth_timeline))
    ):
        i_slot = i_slot_in
        rng_step = rng_step_in
        if qd.static(use_counters):
            i_slot = counters.tl_idx[None]
            rng_step = counters.rng_step[None]
        i_s = probes_info.probes_sensor_idx[i_p]
        probe_radius = probes_info.radii[i_p]
        penetration_gt_max = gs.qd_float(0.0)
        penetration_m_gained = gs.qd_float(0.0)

        # Zero-radius filler probes (grid padding) emit zero depth and skip all geometry queries
        if probe_radius > gs.qd_float(0.0) and prefilter_scratch.n_geoms[i_s, i_b] > 0:
            i_l_sensor = attachment_info.links_idx[i_s]
            link_pos, link_quat = func_sensor_link_pose(i_l_sensor, i_b, dyn_state.links)
            probe_pos = link_pos + gu.qd_transform_by_quat(probes_info.positions[i_p], link_quat)

            probe_radius_noise = probes_info.radii_noise[i_p]
            probe_radius_m = (
                func_noised_probe_radius(i_p, i_b, probe_radius, probe_radius_noise, rng_seed, rng_step, eps)
                if probe_radius_noise > eps
                else probe_radius
            )

            penetration_gt_max, penetration_m_max = _func_query_contact_depth_penetration(
                i_b,
                i_s,
                probe_pos,
                probe_radius,
                probe_radius_m,
                prefilter_scratch,
                dyn_state,
                dyn_info,
                sdf_info,
            )
            penetration_m_gained = penetration_m_max * probes_info.gains[i_p, i_b]

        depth_state.ground_truth_timeline[i_slot, i_p, i_b] = penetration_gt_max
        depth_state.measured_timeline[i_slot, i_p, i_b] = penetration_m_gained


@qd.kernel(fastcache=True)
def _kernel_contact_depth_probe(
    i_slot: int,
    rng_seed: int,
    rng_step: int,
    depth_state: ContactDepthState,
    prefilter_scratch: ContactPrefilterScratch,
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    sdf_info: SDFInfo,
    attachment_info: SensorAttachmentInfo,
    contact_filter_info: ContactFilterInfo,
    probes_info: ProbesInfo,
    eps: float,
):
    _func_contact_depth_probe(
        i_slot,
        rng_seed,
        rng_step,
        depth_state,
        prefilter_scratch,
        None,
        dyn_state,
        collider_state,
        dyn_info,
        sdf_info,
        attachment_info,
        contact_filter_info,
        probes_info,
        eps=eps,
        use_counters=False,
    )


@qd.kernel(graph=True, fastcache=True)
def _kernel_contact_depth_step_graph(
    rng_seed: int,
    tl_depth: int,
    ret_depth: int,
    depth_state: ContactDepthState,
    prefilter_scratch: ContactPrefilterScratch,
    pipe_state: ScalarFieldPipelineState,
    imp_data: ScalarImperfectionData,
    counters: SensorStepCounters,
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    sdf_info: SDFInfo,
    attachment_info: SensorAttachmentInfo,
    contact_filter_info: ContactFilterInfo,
    probes_info: ProbesInfo,
    delay_info: SensorDelayInfo,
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
    """Run the full SDF ContactDepthProbe step (prefilter, SDF query, imperfections, rings, delay) as one graph."""
    func_advance_step_counters(counters, tl_depth, ret_depth, has_ret_ring=has_ret_ring)
    _func_contact_depth_probe(
        0,
        rng_seed,
        0,
        depth_state,
        prefilter_scratch,
        counters,
        dyn_state,
        collider_state,
        dyn_info,
        sdf_info,
        attachment_info,
        contact_filter_info,
        probes_info,
        eps=eps,
        use_counters=True,
    )
    func_finalize_float_field(
        0,
        rng_seed,
        pipe_state.ground_truth,
        depth_state.ground_truth_timeline,
        depth_state.measured_timeline,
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


# ============================ Raycast / BVH contact-depth path ============================


@qd.func
def _func_contact_depth_probe_bvh(
    i_slot_in: int,
    rng_seed: int,
    rng_step_in: int,
    depth_state: ContactDepthState,
    prefilter_scratch: ContactPrefilterScratch,
    counters: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    attachment_info: SensorAttachmentInfo,
    contact_filter_info: ContactFilterInfo,
    probes_info: ProbesInfo,
    closest_query: qd.template(),
    eps: float,
    use_counters: qd.template(),
):
    B = depth_state.ground_truth_timeline.shape[2]
    for i_s, i_b in qd.ndrange(
        attachment_info.links_idx.shape[0], B, axes=qd.static(eoa(prefilter_scratch.n_contacts))
    ):
        _func_prefilter_sensor_contacts(
            i_s,
            i_b,
            collider_state,
            prefilter_scratch,
            attachment_info,
            contact_filter_info,
            closest_query=closest_query,
            is_bvh=True,
        )

    for i_p, i_b in qd.ndrange(
        probes_info.positions.shape[0], B, axes=qd.static(eoa(depth_state.ground_truth_timeline))
    ):
        i_slot = i_slot_in
        rng_step = rng_step_in
        if qd.static(use_counters):
            i_slot = counters.tl_idx[None]
            rng_step = counters.rng_step[None]
        i_s = probes_info.probes_sensor_idx[i_p]
        probe_radius = probes_info.radii[i_p]
        penetration_gt = gs.qd_float(0.0)
        penetration_m_gained = gs.qd_float(0.0)

        # Zero-radius filler probes (grid padding) emit zero depth and skip all geometry queries
        if probe_radius > gs.qd_float(0.0) and prefilter_scratch.n_contacts[i_s, i_b] > 0:
            i_l_sensor = attachment_info.links_idx[i_s]
            link_pos, link_quat = func_sensor_link_pose(i_l_sensor, i_b, dyn_state.links)
            probe_pos = link_pos + gu.qd_transform_by_quat(probes_info.positions[i_p], link_quat)

            probe_radius_noise = probes_info.radii_noise[i_p]
            probe_radius_m = (
                func_noised_probe_radius(i_p, i_b, probe_radius, probe_radius_noise, rng_seed, rng_step, eps)
                if probe_radius_noise > eps
                else probe_radius
            )

            # Penetration grows as R - sd (positive inside a sphere of radius R around the probe)
            sd, _i_g_closest, _normal_closest = closest_query.func_closest(
                i_b, i_p, probe_pos, radius=qd.max(probe_radius, probe_radius_m)
            )
            penetration_gt = qd.max(0.0, probe_radius - sd)
            penetration_m = qd.max(0.0, probe_radius_m - sd)
            penetration_m_gained = penetration_m * probes_info.gains[i_p, i_b]

        depth_state.ground_truth_timeline[i_slot, i_p, i_b] = penetration_gt
        depth_state.measured_timeline[i_slot, i_p, i_b] = penetration_m_gained


# Fastcache stays off for a kernel taking a visitor or a target (see RaycastTarget)
@qd.kernel
def _kernel_contact_depth_probe_bvh(
    i_slot: int,
    rng_seed: int,
    rng_step: int,
    depth_state: ContactDepthState,
    prefilter_scratch: ContactPrefilterScratch,
    dyn_state: DynState,
    collider_state: ColliderState,
    attachment_info: SensorAttachmentInfo,
    contact_filter_info: ContactFilterInfo,
    probes_info: ProbesInfo,
    closest_query: qd.template(),
    eps: float,
):
    _func_contact_depth_probe_bvh(
        i_slot,
        rng_seed,
        rng_step,
        depth_state,
        prefilter_scratch,
        None,
        dyn_state,
        collider_state,
        attachment_info,
        contact_filter_info,
        probes_info,
        closest_query,
        eps=eps,
        use_counters=False,
    )


@qd.kernel(graph=True)
def _kernel_contact_depth_bvh_step_graph(
    rng_seed: int,
    tl_depth: int,
    ret_depth: int,
    depth_state: ContactDepthState,
    prefilter_scratch: ContactPrefilterScratch,
    pipe_state: ScalarFieldPipelineState,
    imp_data: ScalarImperfectionData,
    counters: SensorStepCounters,
    dyn_state: DynState,
    collider_state: ColliderState,
    attachment_info: SensorAttachmentInfo,
    contact_filter_info: ContactFilterInfo,
    probes_info: ProbesInfo,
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
    """Run the full BVH ContactDepthProbe step (prefilter, BVH query, imperfections, rings, delay) as one graph."""
    func_advance_step_counters(counters, tl_depth, ret_depth, has_ret_ring=has_ret_ring)
    _func_contact_depth_probe_bvh(
        0,
        rng_seed,
        0,
        depth_state,
        prefilter_scratch,
        counters,
        dyn_state,
        collider_state,
        attachment_info,
        contact_filter_info,
        probes_info,
        closest_query,
        eps=eps,
        use_counters=True,
    )
    func_finalize_float_field(
        0,
        rng_seed,
        pipe_state.ground_truth,
        depth_state.ground_truth_timeline,
        depth_state.measured_timeline,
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


# Fastcache stays off for a kernel taking a visitor or a target (see RaycastTarget)
@qd.kernel
def _kernel_kinematic_taxel_bvh(
    i_slot: int,
    rng_seed: int,
    rng_step: int,
    taxel_state: TaxelState,
    prefilter_scratch: ContactPrefilterScratch,
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    attachment_info: SensorAttachmentInfo,
    contact_filter_info: ContactFilterInfo,
    probes_info: ProbesInfo,
    taxel_info: KinematicTaxelInfo,
    closest_query: qd.template(),
    eps: float,
    is_measured_equal_gt: bool,
):
    B = taxel_state.ground_truth_timeline.force.shape[2]
    for i_s, i_b in qd.ndrange(
        attachment_info.links_idx.shape[0], B, axes=qd.static(eoa(prefilter_scratch.n_contacts))
    ):
        _func_prefilter_sensor_contacts(
            i_s,
            i_b,
            collider_state,
            prefilter_scratch,
            attachment_info,
            contact_filter_info,
            closest_query=closest_query,
            is_bvh=True,
        )

    for i_p, i_b in qd.ndrange(
        probes_info.positions.shape[0], B, axes=qd.static(eoa(taxel_state.ground_truth_timeline.force))
    ):
        i_s = probes_info.probes_sensor_idx[i_p]
        probe_radius = probes_info.radii[i_p]
        force_gt = qd.Vector.zero(gs.qd_float, 3)
        torque_gt = qd.Vector.zero(gs.qd_float, 3)
        force_m = qd.Vector.zero(gs.qd_float, 3)
        torque_m = qd.Vector.zero(gs.qd_float, 3)

        # Zero-radius filler probes (grid padding) emit zero force/torque and skip all geometry queries
        if probe_radius > gs.qd_float(0.0) and prefilter_scratch.n_contacts[i_s, i_b] > 0:
            probe_pos_local = probes_info.positions[i_p]
            i_l_sensor = attachment_info.links_idx[i_s]
            link_pos, link_quat = func_sensor_link_pose(i_l_sensor, i_b, dyn_state.links)
            probe_pos = link_pos + gu.qd_transform_by_quat(probe_pos_local, link_quat)

            probe_radius_noise = probes_info.radii_noise[i_p]
            probe_radius_m = (
                func_noised_probe_radius(i_p, i_b, probe_radius, probe_radius_noise, rng_seed, rng_step, eps)
                if probe_radius_noise > eps
                else probe_radius
            )

            # Penetration grows as R - sd (positive inside a sphere of radius R around the probe)
            sd, i_g_closest, normal_closest = closest_query.func_closest(
                i_b, i_p, probe_pos, radius=qd.max(probe_radius, probe_radius_m)
            )
            penetration_gt = qd.max(0.0, probe_radius - sd)
            penetration_m = qd.max(0.0, probe_radius_m - sd)
            i_g_safe = qd.max(i_g_closest, 0)
            i_l_closest = dyn_info.geoms.link_idx[i_g_safe]
            i_l_contact_gt = i_l_closest if penetration_gt > 0.0 else -1
            i_l_contact_m = i_l_closest if penetration_m > 0.0 else -1
            contact_normal_gt = normal_closest if penetration_gt > 0.0 else qd.Vector.zero(gs.qd_float, 3)
            contact_normal_m = normal_closest if penetration_m > 0.0 else qd.Vector.zero(gs.qd_float, 3)
            force_gt, torque_gt, force_m, torque_m = _func_eval_kinematic_taxel_branches(
                i_b,
                i_s,
                i_p,
                i_l_sensor,
                i_l_contact_gt,
                i_l_contact_m,
                penetration_gt,
                contact_normal_gt,
                penetration_m,
                contact_normal_m,
                probe_pos,
                probe_pos_local,
                link_quat,
                dyn_state,
                probes_info,
                taxel_info,
                is_measured_equal_gt,
            )

        taxel_state.ground_truth_timeline.force[i_slot, i_p, i_b] = force_gt
        taxel_state.ground_truth_timeline.torque[i_slot, i_p, i_b] = torque_gt
        taxel_state.measured_timeline.force[i_slot, i_p, i_b] = force_m
        taxel_state.measured_timeline.torque[i_slot, i_p, i_b] = torque_m


class KinematicTactileArrayMixin(ContactDepthQueryArrayMixin, ProbeSensorArrayMixin, ContactFilterArrayMixin):
    """Array mixin for the contact-depth probe family (ContactDepthProbe, ContactProbe, KinematicTaxel)."""

    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        n_envs_ = self.n_envs_
        if self.contact_depth_query == "sdf":
            self.prefilter_scratch = ContactPrefilterScratch(
                sizes={"sensors": self.n_sensors, "geoms_per_sensor": _MAX_GEOMS_PER_SENSOR, "envs": n_envs_},
                unused={ContactPrefilterScratch.n_contacts: True},
            )
        else:
            self.prefilter_scratch = ContactPrefilterScratch(
                sizes={"sensors": self.n_sensors, "envs": n_envs_},
                unused={ContactPrefilterScratch.geoms_idx: True, ContactPrefilterScratch.n_geoms: True},
            )
            # The candidate geoms of each sensor are its contacts, scattered every step
            candidate_geoms = CandidateGeoms(
                sizes=dict(candidate_sensors=self.n_sensors, candidate_geoms=self.solver.n_geoms, envs=n_envs_)
            )
            self.closest_query = self._raycast_context.collision_target.build_closest_query(
                tensor_to_array(self.probe_sensor_idx), candidate_geoms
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

    is_checkpointable: bool = True

    def _build_field_storage(self):
        self.depth_state = ContactDepthState(
            sizes={
                "timeline_depth": self._tl_depth,
                "probes": self._intermediate_layouts[0].total_count,
                "envs": self.n_envs_,
            }
        )
        return (None,), (self.depth_state.ground_truth_timeline,), (self.depth_state.measured_timeline,)

    def _get_field_specs(self, sensor: Sensor) -> FieldSpec:
        return FieldSpec(sensor._probe_layout_shape, elem_ndim=0)

    def step(self) -> None:
        if (
            type(self) is ContactDepthProbeSensorArray
            and self._can_use_qd_graph
            and not self.has_any_hysteresis
            and not self.has_any_dead_taxel
        ):
            solver = self.solver
            if self.contact_depth_query == "sdf":
                _kernel_contact_depth_step_graph(
                    self._rng_seed,
                    self._tl_depth,
                    self._ret_depth,
                    self.depth_state,
                    self.prefilter_scratch,
                    self._pipe_states[0],
                    self._imp_data[0],
                    self._step_counters,
                    solver.dyn_state,
                    solver.collider.collider_state,
                    solver.dyn_info,
                    solver.collider.sdf.sdf_info,
                    self.attachment_info,
                    self.filter_info,
                    self.probes_info,
                    self._delay_info,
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
            else:
                _kernel_contact_depth_bvh_step_graph(
                    self._rng_seed,
                    self._tl_depth,
                    self._ret_depth,
                    self.depth_state,
                    self.prefilter_scratch,
                    self._pipe_states[0],
                    self._imp_data[0],
                    self._step_counters,
                    solver.dyn_state,
                    solver.collider.collider_state,
                    self.attachment_info,
                    self.filter_info,
                    self.probes_info,
                    self._delay_info,
                    self.closest_query,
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
        solver = self.solver
        i_slot = self._tl_cursor.idx
        if self.contact_depth_query == "sdf":
            _kernel_contact_depth_probe(
                i_slot,
                self._rng_seed,
                self._rng_step,
                self.depth_state,
                self.prefilter_scratch,
                solver.dyn_state,
                solver.collider.collider_state,
                solver.dyn_info,
                solver.collider.sdf.sdf_info,
                self.attachment_info,
                self.filter_info,
                self.probes_info,
                eps=gs.EPS,
            )
        else:
            _kernel_contact_depth_probe_bvh(
                i_slot,
                self._rng_seed,
                self._rng_step,
                self.depth_state,
                self.prefilter_scratch,
                solver.dyn_state,
                solver.collider.collider_state,
                self.attachment_info,
                self.filter_info,
                self.probes_info,
                self.closest_query,
                eps=gs.EPS,
            )
        if gs.use_zerocopy:
            if gs.backend == gs.metal:
                qd.sync()
        else:
            ground_truth_slot_0.copy_(
                qd_to_torch(self.depth_state.ground_truth_timeline, None, i_slot, keepdim=False, transpose=True)
            )
            measured_slot_0.copy_(
                qd_to_torch(self.depth_state.measured_timeline, None, i_slot, keepdim=False, transpose=True)
            )

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        # The depths follow the contacts and the poses of the configuration
        invalidated_by = {self.solver: (StateChange.GEOMETRY,), self: (StateChange.MODEL,)}
        return self._update_probes_markers(
            markers,
            envs_idx,
            is_contact=self.read(self._debug_sensors_idx, envs_idx, is_ground_truth=True, copy=None) >= gs.EPS,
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
        self.enter_row = contact_threshold[self.probe_sensor_idx]
        self.exit_row = release_threshold[self.probe_sensor_idx]

    def _get_field_specs(self, sensor: Sensor) -> FieldSpec:
        return FieldSpec(sensor._probe_layout_shape, gs.tc_bool, elem_ndim=0)

    def _get_intermediate_specs(self, sensor: Sensor) -> FieldSpec:
        return FieldSpec(sensor._probe_layout_shape, gs.tc_float, elem_ndim=0)

    def _post_process(self, tensor: torch.Tensor, timeline: "TensorRingBuffer", *, is_measured: bool) -> torch.Tensor:
        above_enter = tensor > self.enter_row.unsqueeze(0)
        above_exit = tensor > self.exit_row.unsqueeze(0)
        prev_state = timeline.at(0, copy=False)
        return above_enter | (prev_state & above_exit)

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        # The latched contacts follow the contacts and the poses of the configuration
        invalidated_by = {self.solver: (StateChange.GEOMETRY,), self: (StateChange.MODEL,)}
        return self._update_probes_markers(
            markers,
            envs_idx,
            is_contact=self.read(self._debug_sensors_idx, envs_idx, is_ground_truth=True, copy=None),
            invalidated_by=invalidated_by,
        )


class ContactProbeSensor(ContactDepthProbeSensor, SimpleSensor[ContactProbeOptions, ContactProbeSensorArray]):
    """
    Returns boolean contact per probe with optional Schmitt-trigger hysteresis.

    A probe latches on when its depth exceeds ``contact_threshold`` and releases when its depth falls to or below
    ``release_threshold`` (``None`` degenerates to a stateless threshold). Ground-truth and measured branches latch
    independently via their own return-space rings.
    """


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

    is_checkpointable: bool = True

    def _build_field_storage(self):
        self.taxel_state = TaxelState(
            sizes={
                "timeline_depth": self._tl_depth,
                "probes": self._intermediate_layouts[0].total_count,
                "envs": self.n_envs_,
            }
        )
        gt = self.taxel_state.ground_truth_timeline
        m = self.taxel_state.measured_timeline
        return (None, None), (gt.force, gt.torque), (m.force, m.torque)

    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        self.taxel_info = KinematicTaxelInfo(sizes={"sensors": self.n_sensors})
        normal_stiffness = np.array([s.options.normal_stiffness for s in self._sensors], dtype=gs.np_float)
        normal_damping = np.array([s.options.normal_damping for s in self._sensors], dtype=gs.np_float)
        normal_exponent = np.array([s.options.normal_exponent for s in self._sensors], dtype=gs.np_float)
        shear_scalar = np.array([s.options.shear_scalar for s in self._sensors], dtype=gs.np_float)
        twist_scalar = np.array([s.options.twist_scalar for s in self._sensors], dtype=gs.np_float)
        self.taxel_info.normal_stiffness.from_numpy(normal_stiffness)
        self.taxel_info.normal_damping.from_numpy(normal_damping)
        self.taxel_info.normal_exponent.from_numpy(normal_exponent)
        self.taxel_info.shear_scalar.from_numpy(shear_scalar)
        self.taxel_info.twist_scalar.from_numpy(twist_scalar)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "taxel_info")

    def _get_field_specs(self, sensor: Sensor) -> KinematicTaxelReturnType:
        spec = FieldSpec((*sensor._probe_layout_shape, 3), elem_ndim=1)
        return KinematicTaxelReturnType(force=spec, torque=spec)

    def _update_current_timestep_data(
        self, ground_truth_slot_0: KinematicTaxelReturnType, measured_slot_0: KinematicTaxelReturnType
    ) -> None:
        solver = self.solver
        i_slot = self._tl_cursor.idx
        # The measured branch is provably identical to GT (and the kernel can skip recomputing it) when no probe
        # has a noised sensing radius and no probe has a non-unit measured-branch gain.
        is_measured_equal_gt = not self.has_any_probe_radius_noise and not self.has_any_probe_gain
        if self.contact_depth_query == "sdf":
            _kernel_kinematic_taxel(
                i_slot,
                self._rng_seed,
                self._rng_step,
                self.taxel_state,
                self.prefilter_scratch,
                solver.dyn_state,
                solver.collider.collider_state,
                solver.dyn_info,
                solver.rigid_info,
                solver.collider.sdf.sdf_info,
                self.attachment_info,
                self.filter_info,
                self.probes_info,
                self.taxel_info,
                solver.collider.collider_config,
                eps=gs.EPS,
                is_measured_equal_gt=is_measured_equal_gt,
            )
        else:
            _kernel_kinematic_taxel_bvh(
                i_slot,
                self._rng_seed,
                self._rng_step,
                self.taxel_state,
                self.prefilter_scratch,
                solver.dyn_state,
                solver.collider.collider_state,
                solver.dyn_info,
                self.attachment_info,
                self.filter_info,
                self.probes_info,
                self.taxel_info,
                self.closest_query,
                eps=gs.EPS,
                is_measured_equal_gt=is_measured_equal_gt,
            )
        if gs.use_zerocopy:
            if gs.backend == gs.metal:
                qd.sync()
        else:
            for raw, leaf in zip(self._gt_tl_raws, ground_truth_slot_0):
                leaf.copy_(qd_to_torch(raw, None, i_slot, keepdim=False, transpose=True))
            for raw, leaf in zip(self._m_tl_raws, measured_slot_0):
                leaf.copy_(qd_to_torch(raw, None, i_slot, keepdim=False, transpose=True))

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        force = self.read(self._debug_sensors_idx, envs_idx, is_ground_truth=True, copy=None).force
        # The forces follow the contacts and the poses of the configuration, and the relative velocities
        invalidated_by = {
            self.solver: (StateChange.GEOMETRY, StateChange.DYNAMICS),
            self: (StateChange.MODEL,),
        }
        return self._update_probes_markers(
            markers, envs_idx, is_contact=torch.linalg.norm(force, dim=-1) >= gs.EPS, invalidated_by=invalidated_by
        )


class KinematicTaxelSensor(
    SpatialCrosstalkSensorMixin,
    ContactDepthQuerySensorMixin,
    ProbeSensorMixin,
    RigidSensorMixin,
    SimpleSensor[KinematicTaxelOptions, KinematicTaxelSensorArray],
):
    """Kinematic taxels: spring-damper force and torque per probe from contact geometry and relative motion."""
