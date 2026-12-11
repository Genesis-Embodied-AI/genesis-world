from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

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
from genesis.utils.misc import concat_with_tensor, make_tensor_field, tensor_to_array
from genesis.utils.raycast_qd import CandidateGeoms
from genesis.utils.sdf import SDFInfo

from .base_sensor import (
    RigidSensorMetadataMixin,
    RigidSensorMixin,
    SimpleSensor,
    SimpleSensorMetadata,
    func_sensor_link_motion,
    func_sensor_link_pose,
)
from .contact_force import ContactFilterMetadataMixin, _func_is_link_filtered
from .probe import ProbeSensorMetadataMixin, ProbeSensorMixin, func_noised_probe_radius, get_measured_bufs
from .raycaster import RaycastContext
from .tactile_shared import (
    ContactDepthQueryMetadataMixin,
    ContactDepthQuerySensorMixin,
    ContactPrefilterMetadataMixin,
    SpatialCrosstalkMetadataMixin,
    SpatialCrosstalkMixin,
    ViscoelasticHysteresisMetadataMixin,
    ViscoelasticHysteresisMixin,
)

if TYPE_CHECKING:
    from genesis.utils.ring_buffer import TensorRingBuffer


@qd.func
def _func_query_contact_depth_penetration(
    i_b: int,
    i_s: int,
    sensors_geoms_idx: qd.types.ndarray(),
    probe_pos: qd.types.vector(3),
    probe_radius_gt: float,
    probe_radius_m: float,
    sensors_n_geoms: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    sdf_info: SDFInfo,
):
    """
    Max probe penetration from SDF over the sensor link's unique opposing geoms, dual-radius.
    """
    penetration_gt_max = gs.qd_float(0.0)
    penetration_m_max = gs.qd_float(0.0)

    n_geoms = sensors_n_geoms[i_b, i_s]
    for i_g_ in range(n_geoms):
        i_g = sensors_geoms_idx[i_b, i_s, i_g_]
        g_pos = dyn_state.geoms.pos[i_g, i_b]
        g_quat = dyn_state.geoms.quat[i_g, i_b]
        signed_dist = sdf.sdf_func_world_local(i_g, probe_pos, g_pos, g_quat, dyn_info.geoms, sdf_info)
        penetration_gt = probe_radius_gt - signed_dist
        if penetration_gt > penetration_gt_max:
            penetration_gt_max = penetration_gt
        penetration_m = probe_radius_m - signed_dist
        if penetration_m > penetration_m_max:
            penetration_m_max = penetration_m

    return penetration_gt_max, penetration_m_max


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


@qd.kernel(fastcache=True)
def _kernel_build_sensor_contact_idx(
    sensors_link_idx: qd.types.ndarray(),
    filter_links_idx: qd.types.ndarray(),
    sensors_contacts_idx: qd.types.ndarray(),
    sensors_n_contacts: qd.types.ndarray(),
    collider_state: ColliderState,
):
    """
    Per-(env, sensor) compact contact index for the KinematicTaxel pre-pass.

    Parallelizes over ``(B, n_sensors)`` so the main kernel's per-probe contact-list scan drops from
    O(n_probes * n_contacts) to O(n_probes * sensors_n_contacts). The counterpart filter is applied here, before the
    per-sensor cap: a contact whose only tie to the sensor link is through a filtered counterpart is dropped and
    never consumes a cap slot, so a large filtered manifold (e.g. the ground) cannot starve an allowed contact.
    Cap-overflows (count >= last dim of ``sensors_contacts_idx``) silently truncate; see the module-level
    ``_MAX_CONTACTS_PER_SENSOR`` comment.
    """
    n_sensors = sensors_link_idx.shape[0]
    B = sensors_n_contacts.shape[0]
    max_contacts_per_sensor = sensors_contacts_idx.shape[2]
    for i_b, i_s in qd.ndrange(B, n_sensors):
        i_l = sensors_link_idx[i_s]
        n_contacts_added = gs.qd_int(0)
        n_contacts = collider_state.n_contacts[i_b]
        for i_c in range(n_contacts):
            if n_contacts_added >= max_contacts_per_sensor:
                break
            i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
            i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
            is_on_a = i_la == i_l and not _func_is_link_filtered(i_s, i_lb, filter_links_idx)
            is_on_b = i_lb == i_l and not _func_is_link_filtered(i_s, i_la, filter_links_idx)
            if is_on_a or is_on_b:
                sensors_contacts_idx[i_b, i_s, n_contacts_added] = i_c
                n_contacts_added = n_contacts_added + 1
        sensors_n_contacts[i_b, i_s] = n_contacts_added


@qd.kernel(fastcache=True)
def _kernel_build_sensor_geom_idx(
    sensors_link_idx: qd.types.ndarray(),
    filter_links_idx: qd.types.ndarray(),
    sensors_geoms_idx: qd.types.ndarray(),
    sensors_n_geoms: qd.types.ndarray(),
    collider_state: ColliderState,
):
    """
    Per-(env, sensor) compact, deduplicated list of opposing contacting geoms for the SDF query path.

    Parallelizes over ``(B, n_sensors)``, recording each contact's opposing geom (the side not on the
    sensor link). Deduping collapses the multicontact fan-out (tens of contacts on one pressing geom -> one
    geom) so the SDF path's per-probe loop runs once per distinct contacting geom, not once per contact point.
    A contact whose counterpart link is in sensor ``i_s``'s ``filter_links_idx`` row is skipped here, so the SDF
    query loop never sees the filtered geom (the raycast path filters symmetrically in
    ``_kernel_build_sensor_candidate_geom_mask``), keeping the filter out of the per-probe hot loops.
    Cap-overflows (count >= last dim of ``sensors_geoms_idx``) silently truncate; see the module-level
    ``_MAX_GEOMS_PER_SENSOR`` comment.
    """
    n_sensors = sensors_link_idx.shape[0]
    B = sensors_n_geoms.shape[0]
    max_geoms_per_sensor = sensors_geoms_idx.shape[2]
    for i_b, i_s in qd.ndrange(B, n_sensors):
        i_l = sensors_link_idx[i_s]
        n_geoms_added = gs.qd_int(0)
        n_contacts = collider_state.n_contacts[i_b]
        for i_c in range(n_contacts):
            i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
            i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
            # A self-contact (sensor link on both sides) is deduped naturally below.
            for i_side in qd.static(range(2)):
                i_l_side = i_la if i_side == 0 else i_lb
                i_l_counterpart = i_lb if i_side == 0 else i_la
                if i_l_side == i_l and not _func_is_link_filtered(i_s, i_l_counterpart, filter_links_idx):
                    i_g = (
                        collider_state.contact_data.geom_b_idx[i_c, i_b]
                        if i_side == 0
                        else collider_state.contact_data.geom_a_idx[i_c, i_b]
                    )
                    is_listed = False
                    for j_g_ in range(n_geoms_added):
                        if sensors_geoms_idx[i_b, i_s, j_g_] == i_g:
                            is_listed = True
                    if not is_listed and n_geoms_added < max_geoms_per_sensor:
                        sensors_geoms_idx[i_b, i_s, n_geoms_added] = i_g
                        n_geoms_added = n_geoms_added + 1
        sensors_n_geoms[i_b, i_s] = n_geoms_added


@qd.func
def _func_query_contact_depth(
    i_b: int,
    i_s: int,
    sensors_geoms_idx: qd.types.ndarray(),
    probe_pos: qd.types.vector(3),
    probe_radius_gt: float,
    probe_radius_m: float,
    sensors_n_geoms: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    collider_config: qd.template(),
    eps: float,
):
    """
    Dual-radius probe query: single SDF + normal pass yielding both GT and noised-radius results.

    Iterates the per-(env, sensor) deduplicated opposing-geom list built by ``_kernel_build_sensor_geom_idx``;
    every geom in that list contacts the sensor's tracked link, so the reported contact link is recovered as
    ``geoms_info.link_idx[i_g]`` (the link owning the opposing geom). AABB pre-filter expands by
    ``max(probe_radius_gt, probe_radius_m)`` so neither branch is
    silently skipped. Callers without a noised radius pass ``probe_radius_m == probe_radius_gt``.
    """
    penetration_gt_max = gs.qd_float(0.0)
    i_l_contact_gt = gs.qd_int(-1)
    contact_normal_gt = qd.Vector.zero(gs.qd_float, 3)
    penetration_m_max = gs.qd_float(0.0)
    i_l_contact_m = gs.qd_int(-1)
    contact_normal_m = qd.Vector.zero(gs.qd_float, 3)

    aabb_expansion = qd.max(probe_radius_gt, probe_radius_m)
    n_geoms = sensors_n_geoms[i_b, i_s]
    for i_g_ in range(n_geoms):
        i_g = sensors_geoms_idx[i_b, i_s, i_g_]
        if func_is_point_in_geom_aabb(i_g, i_b, probe_pos, aabb_expansion, dyn_state):
            g_pos = dyn_state.geoms.pos[i_g, i_b]
            g_quat = dyn_state.geoms.quat[i_g, i_b]
            signed_dist = sdf.sdf_func_world_local(i_g, probe_pos, g_pos, g_quat, dyn_info.geoms, sdf_info)
            penetration_gt = probe_radius_gt - signed_dist
            penetration_m = probe_radius_m - signed_dist
            # Compute the SDF normal at most once across both branches.
            is_normal_needed = (penetration_gt > penetration_gt_max and penetration_gt > eps) or (
                penetration_m > penetration_m_max and penetration_m > eps
            )
            if is_normal_needed:
                normal = sdf.sdf_func_normal_world_local(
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


@qd.kernel(fastcache=True)
def _kernel_kinematic_taxel(
    probes_sensor_idx: qd.types.ndarray(),
    sensors_link_idx: qd.types.ndarray(),
    sensors_cache_start: qd.types.ndarray(),
    sensors_probe_start: qd.types.ndarray(),
    sensors_geoms_idx: qd.types.ndarray(),
    probes_pos_local: qd.types.ndarray(),
    probes_radius: qd.types.ndarray(),
    probes_radius_noise: qd.types.ndarray(),
    probes_gain: qd.types.ndarray(),
    normal_stiffness: qd.types.ndarray(),
    normal_damping: qd.types.ndarray(),
    normal_exponent: qd.types.ndarray(),
    shear_scalar: qd.types.ndarray(),
    twist_scalar: qd.types.ndarray(),
    sensors_n_probes: qd.types.ndarray(),
    sensors_n_geoms: qd.types.ndarray(),
    output_gt: qd.types.ndarray(),
    output_measured: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    collider_config: qd.template(),
    eps: float,
    is_measured_equal_gt: int,
):
    total_n_probes = probes_pos_local.shape[0]
    B = output_gt.shape[-1]

    for i_p, i_b in qd.ndrange(total_n_probes, B):
        i_s = probes_sensor_idx[i_p]
        i_p_ = i_p - sensors_probe_start[i_s]
        i_cache_start = sensors_cache_start[i_s]
        n_probes = sensors_n_probes[i_s]
        i_cache_force_start = i_cache_start + i_p_ * 3
        i_cache_torque_start = i_cache_start + n_probes * 3 + i_p_ * 3

        # Inactive filler probe (probe_radius == 0): reads zero force/torque, no contact query.
        if probes_radius[i_p] <= gs.qd_float(0.0):
            for i in qd.static(range(3)):
                output_gt[i_cache_force_start + i, i_b] = gs.qd_float(0.0)
                output_gt[i_cache_torque_start + i, i_b] = gs.qd_float(0.0)
                output_measured[i_cache_force_start + i, i_b] = gs.qd_float(0.0)
                output_measured[i_cache_torque_start + i, i_b] = gs.qd_float(0.0)
            continue

        probe_pos_local = qd.Vector([probes_pos_local[i_p, 0], probes_pos_local[i_p, 1], probes_pos_local[i_p, 2]])

        i_l_sensor = sensors_link_idx[i_s]
        link_pos, link_quat = func_sensor_link_pose(i_l_sensor, i_b, dyn_state.links)

        probe_pos = link_pos + gu.qd_transform_by_quat(probe_pos_local, link_quat)

        probe_radius = probes_radius[i_p]
        probe_radius_noise = probes_radius_noise[i_p]
        has_noised_radius = probe_radius_noise > eps
        probe_radius_m = (
            func_noised_probe_radius(probe_radius, probe_radius_noise, eps) if has_noised_radius else probe_radius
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
            sensors_geoms_idx,
            probe_pos,
            probe_radius,
            probe_radius_m,
            sensors_n_geoms,
            dyn_state,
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
            normal_stiffness[i_s],
            normal_damping[i_s],
            normal_exponent[i_s],
            shear_scalar[i_s],
            twist_scalar[i_s],
            dyn_state,
        )

        force_local_m = force_local_gt
        torque_local_m = torque_local_gt
        if is_measured_equal_gt == 0:
            # The measured branch differs from GT: either some probe has a noised sensing radius or a non-unit
            # per-(env, probe) gain. Gain scales the measured penetration only; force / torque then scale as
            # ``gain ** normal_exponent`` since they derive from ``penetration_m_gained ** normal_exponent``.
            penetration_m_gained = penetration_m_max * probes_gain[i_b, i_p]
            force_local_m, torque_local_m = _func_kinematic_spring_damper(
                i_b,
                i_l_sensor,
                penetration_m_gained,
                i_l_contact_m,
                contact_normal_m,
                probe_pos,
                probe_pos_local,
                link_quat,
                normal_stiffness[i_s],
                normal_damping[i_s],
                normal_exponent[i_s],
                shear_scalar[i_s],
                twist_scalar[i_s],
                dyn_state,
            )

        for i in qd.static(range(3)):
            output_gt[i_cache_force_start + i, i_b] = force_local_gt[i]
            output_gt[i_cache_torque_start + i, i_b] = torque_local_gt[i]
            output_measured[i_cache_force_start + i, i_b] = force_local_m[i]
            output_measured[i_cache_torque_start + i, i_b] = torque_local_m[i]


@qd.kernel(fastcache=True)
def _kernel_contact_depth_probe(
    probes_sensor_idx: qd.types.ndarray(),
    sensors_link_idx: qd.types.ndarray(),
    sensors_cache_start: qd.types.ndarray(),
    sensors_probe_start: qd.types.ndarray(),
    sensors_geoms_idx: qd.types.ndarray(),
    probes_pos_local: qd.types.ndarray(),
    probes_radius: qd.types.ndarray(),
    probes_radius_noise: qd.types.ndarray(),
    probes_gain: qd.types.ndarray(),
    sensors_n_geoms: qd.types.ndarray(),
    output_gt: qd.types.ndarray(),
    output_measured: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    sdf_info: SDFInfo,
    eps: float,
):
    total_n_probes = probes_pos_local.shape[0]
    B = output_gt.shape[-1]

    for i_p, i_b in qd.ndrange(total_n_probes, B):
        i_s = probes_sensor_idx[i_p]

        # Inactive filler probe (probe_radius == 0): reads zero depth (which contact-probe interprets as no contact).
        if probes_radius[i_p] <= gs.qd_float(0.0):
            i_cache = sensors_cache_start[i_s] + i_p - sensors_probe_start[i_s]
            output_gt[i_cache, i_b] = gs.qd_float(0.0)
            output_measured[i_cache, i_b] = gs.qd_float(0.0)
            continue

        probe_pos_local = qd.Vector([probes_pos_local[i_p, 0], probes_pos_local[i_p, 1], probes_pos_local[i_p, 2]])

        i_l_sensor = sensors_link_idx[i_s]
        link_pos, link_quat = func_sensor_link_pose(i_l_sensor, i_b, dyn_state.links)

        probe_pos = link_pos + gu.qd_transform_by_quat(probe_pos_local, link_quat)

        probe_radius = probes_radius[i_p]
        probe_radius_noise = probes_radius_noise[i_p]
        probe_radius_m = (
            func_noised_probe_radius(probe_radius, probe_radius_noise, eps)
            if probe_radius_noise > eps
            else probe_radius
        )

        penetration_gt_max, penetration_m_max = _func_query_contact_depth_penetration(
            i_b,
            i_s,
            sensors_geoms_idx,
            probe_pos,
            probe_radius,
            probe_radius_m,
            sensors_n_geoms,
            dyn_state,
            dyn_info,
            sdf_info,
        )
        # The gain applies to the measured branch alone
        penetration_m_gained = penetration_m_max * probes_gain[i_b, i_p]
        i_cache = sensors_cache_start[i_s] + i_p - sensors_probe_start[i_s]
        output_gt[i_cache, i_b] = penetration_gt_max
        output_measured[i_cache, i_b] = penetration_m_gained


# ============================ Raycast / BVH contact-depth path ============================


@qd.kernel(fastcache=True)
def _kernel_build_sensor_candidate_geom_mask(
    sensors_link_idx: qd.types.ndarray(),
    sensors_contacts_idx: qd.types.ndarray(),
    sensors_n_contacts: qd.types.ndarray(),
    candidate_geoms: CandidateGeoms,
    collider_state: ColliderState,
):
    """
    Scatter the per-(env, sensor) candidate-geom bitmask from the prefiltered contact list.

    Run only when the sensor class is in ``contact_depth_query="raycast"`` mode; the closest-point query consults this
    mask to skip the geoms outside the sensor's current contact list. Only the geom on the side opposite
    the sensor link is marked (mirroring the SDF path's ``i_g = <other geom>`` selection); marking the sensor's own
    geom would let the BVH closest-point test latch onto the sensor's own surface, pinning the reported depth to
    ``probe_radius`` regardless of the pressing geom. The counterpart filter is already applied while building
    ``sensors_contacts_idx``, so every listed contact is an allowed one.
    """
    B = sensors_n_contacts.shape[0]
    n_sensors = sensors_n_contacts.shape[1]
    n_geoms = candidate_geoms.is_candidate.shape[1]
    for i_b, i_s in qd.ndrange(B, n_sensors):
        for i_g in range(n_geoms):
            candidate_geoms.is_candidate[i_s, i_g, i_b] = False
        i_l = sensors_link_idx[i_s]
        n_contacts = sensors_n_contacts[i_b, i_s]
        for i_c_ in range(n_contacts):
            i_c = sensors_contacts_idx[i_b, i_s, i_c_]
            if collider_state.contact_data.link_a_idx[i_c, i_b] == i_l:
                i_g = collider_state.contact_data.geom_b_idx[i_c, i_b]
                candidate_geoms.is_candidate[i_s, i_g, i_b] = True
            if collider_state.contact_data.link_b_idx[i_c, i_b] == i_l:
                i_g = collider_state.contact_data.geom_a_idx[i_c, i_b]
                candidate_geoms.is_candidate[i_s, i_g, i_b] = True


# Fastcache stays off for a kernel taking a visitor or a target (see RaycastTarget)
@qd.kernel
def _kernel_contact_depth_probe_bvh(
    probes_sensor_idx: qd.types.ndarray(),
    sensors_link_idx: qd.types.ndarray(),
    sensors_cache_start: qd.types.ndarray(),
    sensors_probe_start: qd.types.ndarray(),
    probes_pos_local: qd.types.ndarray(),
    probes_radius: qd.types.ndarray(),
    probes_radius_noise: qd.types.ndarray(),
    probes_gain: qd.types.ndarray(),
    output_gt: qd.types.ndarray(),
    output_measured: qd.types.ndarray(),
    closest_query: qd.template(),
    dyn_state: DynState,
    eps: float,
):
    total_n_probes = probes_pos_local.shape[0]
    B = output_gt.shape[-1]

    for i_p, i_b in qd.ndrange(total_n_probes, B):
        i_s = probes_sensor_idx[i_p]

        if probes_radius[i_p] <= gs.qd_float(0.0):
            i_cache = sensors_cache_start[i_s] + i_p - sensors_probe_start[i_s]
            output_gt[i_cache, i_b] = gs.qd_float(0.0)
            output_measured[i_cache, i_b] = gs.qd_float(0.0)
            continue

        probe_pos_local = qd.Vector([probes_pos_local[i_p, 0], probes_pos_local[i_p, 1], probes_pos_local[i_p, 2]])

        i_l_sensor = sensors_link_idx[i_s]
        link_pos, link_quat = func_sensor_link_pose(i_l_sensor, i_b, dyn_state.links)

        probe_pos = link_pos + gu.qd_transform_by_quat(probe_pos_local, link_quat)

        probe_radius = probes_radius[i_p]
        probe_radius_noise = probes_radius_noise[i_p]
        probe_radius_m = (
            func_noised_probe_radius(probe_radius, probe_radius_noise, eps)
            if probe_radius_noise > eps
            else probe_radius
        )

        signed_dist, _i_g_closest, _normal_closest = closest_query.func_closest(
            i_b, i_p, probe_pos, radius=qd.max(probe_radius, probe_radius_m)
        )
        # The penetration keeps growing as the probe goes in, matching the R - signed_dist of the SDF path
        penetration_gt = qd.max(0.0, probe_radius - signed_dist)
        penetration_m = qd.max(0.0, probe_radius_m - signed_dist)
        penetration_m_gained = penetration_m * probes_gain[i_b, i_p]
        i_cache = sensors_cache_start[i_s] + i_p - sensors_probe_start[i_s]
        output_gt[i_cache, i_b] = penetration_gt
        output_measured[i_cache, i_b] = penetration_m_gained


# Fastcache stays off for a kernel taking a visitor or a target (see RaycastTarget)
@qd.kernel
def _kernel_kinematic_taxel_bvh(
    probes_sensor_idx: qd.types.ndarray(),
    sensors_link_idx: qd.types.ndarray(),
    sensors_cache_start: qd.types.ndarray(),
    sensors_probe_start: qd.types.ndarray(),
    probes_pos_local: qd.types.ndarray(),
    probes_radius: qd.types.ndarray(),
    probes_radius_noise: qd.types.ndarray(),
    probes_gain: qd.types.ndarray(),
    normal_stiffness: qd.types.ndarray(),
    normal_damping: qd.types.ndarray(),
    normal_exponent: qd.types.ndarray(),
    shear_scalar: qd.types.ndarray(),
    twist_scalar: qd.types.ndarray(),
    sensors_n_probes: qd.types.ndarray(),
    output_gt: qd.types.ndarray(),
    output_measured: qd.types.ndarray(),
    closest_query: qd.template(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    is_measured_equal_gt: int,
    eps: float,
):
    total_n_probes = probes_pos_local.shape[0]
    B = output_gt.shape[-1]

    for i_p, i_b in qd.ndrange(total_n_probes, B):
        i_s = probes_sensor_idx[i_p]
        i_p_ = i_p - sensors_probe_start[i_s]
        i_cache_start = sensors_cache_start[i_s]
        n_probes = sensors_n_probes[i_s]
        i_cache_force_start = i_cache_start + i_p_ * 3
        i_cache_torque_start = i_cache_start + n_probes * 3 + i_p_ * 3

        if probes_radius[i_p] <= gs.qd_float(0.0):
            for i in qd.static(range(3)):
                output_gt[i_cache_force_start + i, i_b] = gs.qd_float(0.0)
                output_gt[i_cache_torque_start + i, i_b] = gs.qd_float(0.0)
                output_measured[i_cache_force_start + i, i_b] = gs.qd_float(0.0)
                output_measured[i_cache_torque_start + i, i_b] = gs.qd_float(0.0)
            continue

        probe_pos_local = qd.Vector([probes_pos_local[i_p, 0], probes_pos_local[i_p, 1], probes_pos_local[i_p, 2]])

        i_l_sensor = sensors_link_idx[i_s]
        link_pos, link_quat = func_sensor_link_pose(i_l_sensor, i_b, dyn_state.links)

        probe_pos = link_pos + gu.qd_transform_by_quat(probe_pos_local, link_quat)

        probe_radius = probes_radius[i_p]
        probe_radius_noise = probes_radius_noise[i_p]
        has_noised_radius = probe_radius_noise > eps
        probe_radius_m = (
            func_noised_probe_radius(probe_radius, probe_radius_noise, eps) if has_noised_radius else probe_radius
        )

        signed_dist, i_g_closest, normal_closest = closest_query.func_closest(
            i_b, i_p, probe_pos, radius=qd.max(probe_radius, probe_radius_m)
        )
        # The penetration keeps growing as the probe goes in, matching the R - signed_dist of the SDF path
        penetration_gt = qd.max(0.0, probe_radius - signed_dist)
        penetration_m = qd.max(0.0, probe_radius_m - signed_dist)
        # The link and the normal are meaningful only for a branch reporting contact
        i_l_closest = dyn_info.geoms.link_idx[qd.max(i_g_closest, 0)]
        i_l_contact_gt = i_l_closest if penetration_gt > 0.0 else -1
        i_l_contact_m = i_l_closest if penetration_m > 0.0 else -1
        contact_normal_gt = normal_closest if penetration_gt > 0.0 else qd.Vector.zero(gs.qd_float, 3)
        contact_normal_m = normal_closest if penetration_m > 0.0 else qd.Vector.zero(gs.qd_float, 3)

        penetration_m_gained = penetration_m * probes_gain[i_b, i_p]

        # The ground-truth branch, then the measured one when it differs, through a single instance of the model
        for i_r in range(2 - is_measured_equal_gt):
            is_gt = i_r == 0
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
                normal_stiffness[i_s],
                normal_damping[i_s],
                normal_exponent[i_s],
                shear_scalar[i_s],
                twist_scalar[i_s],
                dyn_state,
            )
            for i in qd.static(range(3)):
                if is_gt:
                    output_gt[i_cache_force_start + i, i_b] = force[i]
                    output_gt[i_cache_torque_start + i, i_b] = torque[i]
                if not is_gt or is_measured_equal_gt == 1:
                    output_measured[i_cache_force_start + i, i_b] = force[i]
                    output_measured[i_cache_torque_start + i, i_b] = torque[i]


class KinematicTactileSensorMixin[ProbeSensorSharedMetadataT: ProbeSensorMetadataMixin](
    ContactDepthQuerySensorMixin, ProbeSensorMixin[ProbeSensorSharedMetadataT]
):
    """Contact-depth probe family (ContactDepthProbe, ContactProbe, KinematicTaxel).

    The class-wide SDF/raycast backend is resolved by ``ContactDepthQuerySensorMixin.build``, and subclasses add their
    own metadata.
    """

    @gs.assert_unbuilt
    def build(self):
        super().build()
        with gs.indices.scope(self._shared_metadata.solver), gs.indices.scope(self.entity):
            filtered_links_idx = tuple(
                dict.fromkeys(link.idx for selector in self._options.filter_link_idx for link in selector.resolve())
            )
        self._shared_metadata.append_filter(filtered_links_idx)
        # The candidate geoms of each sensor are its contacts, scattered every step (see
        # _kernel_build_sensor_candidate_geom_mask)
        n_sensors = len(self._manager._sensors_by_type[type(self)])
        if self._idx == n_sensors - 1 and self._shared_metadata.contact_depth_query == "raycast":
            solver = self._shared_metadata.solver
            self._shared_metadata.candidate_geoms = CandidateGeoms(
                sizes=dict(candidate_sensors=n_sensors, candidate_geoms=solver.n_geoms, envs=self._manager.n_envs_)
            )
            self._shared_metadata.closest_query = self._shared_context.collision_target.build_closest_query(
                tensor_to_array(self._shared_metadata.probe_sensor_idx), self._shared_metadata.candidate_geoms
            )


@dataclass
class ContactDepthProbeMetadata(
    ViscoelasticHysteresisMetadataMixin,
    ProbeSensorMetadataMixin,
    ContactFilterMetadataMixin,
    ContactPrefilterMetadataMixin,
    ContactDepthQueryMetadataMixin,
    RigidSensorMetadataMixin,
    SimpleSensorMetadata,
):
    pass


class ContactDepthProbeSensor(
    ViscoelasticHysteresisMixin[ContactDepthProbeMetadata],
    KinematicTactileSensorMixin[ContactDepthProbeMetadata],
    RigidSensorMixin[ContactDepthProbeMetadata],
    SimpleSensor[ContactDepthProbeOptions, RaycastContext, ContactDepthProbeMetadata, tuple],
):
    """
    Returns contact depth in meters per probe.
    """

    @gs.assert_unbuilt
    def build(self):
        super().build()
        # Re-allocate the per-(env, sensor) contact prefilter buffers to absorb the newly-registered sensor.
        B = self._manager.n_envs_
        n_sensors_built = self._shared_metadata.n_probes_per_sensor.shape[0]
        self._shared_metadata.sensor_contacts_idx = torch.zeros(
            (B, n_sensors_built, _MAX_CONTACTS_PER_SENSOR), dtype=gs.tc_int, device=gs.device
        )
        self._shared_metadata.sensor_n_contacts = torch.zeros((B, n_sensors_built), dtype=gs.tc_int, device=gs.device)
        self._shared_metadata.sensor_geoms_idx = torch.zeros(
            (B, n_sensors_built, _MAX_GEOMS_PER_SENSOR), dtype=gs.tc_int, device=gs.device
        )
        self._shared_metadata.sensor_n_geoms = torch.zeros((B, n_sensors_built), dtype=gs.tc_int, device=gs.device)

    def _get_return_format(self) -> tuple[int, ...]:
        return self._probe_layout_shape

    @classmethod
    def _get_cache_dtype(cls) -> torch.dtype:
        return gs.tc_float

    @classmethod
    def _update_current_timestep_data(
        cls,
        shared_context: RaycastContext,
        shared_metadata: ContactDepthProbeMetadata,
        current_ground_truth_data_T: torch.Tensor,
        ground_truth_data_timeline: "TensorRingBuffer | None",
        measured_data_timeline: "TensorRingBuffer",
    ):
        solver = shared_metadata.solver
        measured, measured_cols_b = get_measured_bufs(
            shared_metadata, current_ground_truth_data_T, measured_data_timeline
        )
        if (shared_metadata.contact_depth_query or "sdf") == "sdf":
            _kernel_build_sensor_geom_idx(
                shared_metadata.links_idx,
                shared_metadata.filter_links_idx,
                shared_metadata.sensor_geoms_idx,
                shared_metadata.sensor_n_geoms,
                solver.collider.collider_state,
            )
            _kernel_contact_depth_probe(
                shared_metadata.probe_sensor_idx,
                shared_metadata.links_idx,
                shared_metadata.sensor_cache_start,
                shared_metadata.sensor_probe_start,
                shared_metadata.sensor_geoms_idx,
                shared_metadata.probe_positions,
                shared_metadata.probe_radii,
                shared_metadata.probe_radii_noise,
                shared_metadata.probe_gains,
                shared_metadata.sensor_n_geoms,
                current_ground_truth_data_T,
                measured_cols_b,
                solver.dyn_state,
                solver.dyn_info,
                solver.collider.sdf.sdf_info,
                eps=gs.EPS,
            )
        else:
            _kernel_build_sensor_contact_idx(
                shared_metadata.links_idx,
                shared_metadata.filter_links_idx,
                shared_metadata.sensor_contacts_idx,
                shared_metadata.sensor_n_contacts,
                solver.collider.collider_state,
            )
            _kernel_build_sensor_candidate_geom_mask(
                shared_metadata.links_idx,
                shared_metadata.sensor_contacts_idx,
                shared_metadata.sensor_n_contacts,
                shared_metadata.candidate_geoms,
                solver.collider.collider_state,
            )
            _kernel_contact_depth_probe_bvh(
                shared_metadata.probe_sensor_idx,
                shared_metadata.links_idx,
                shared_metadata.sensor_cache_start,
                shared_metadata.sensor_probe_start,
                shared_metadata.probe_positions,
                shared_metadata.probe_radii,
                shared_metadata.probe_radii_noise,
                shared_metadata.probe_gains,
                current_ground_truth_data_T,
                measured_cols_b,
                shared_metadata.closest_query,
                solver.dyn_state,
                eps=gs.EPS,
            )
        if ground_truth_data_timeline is not None:
            ground_truth_data_timeline.at(0, copy=False).copy_(current_ground_truth_data_T.T)
        measured.copy_(measured_cols_b.T)

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        # The depths follow the contacts and the poses of the configuration
        invalidated_by = {self._shared_metadata.solver: (StateChange.GEOMETRY,), self: (StateChange.MODEL,)}
        return self._update_probes_markers(
            markers, envs_idx, is_contact=self.read_ground_truth(envs_idx) >= gs.EPS, invalidated_by=invalidated_by
        )


@dataclass
class ContactProbeMetadata(ContactDepthProbeMetadata):
    contact_threshold: torch.Tensor = make_tensor_field((0,))
    release_threshold: torch.Tensor = make_tensor_field((0,))
    # Per-probe gate levels scattered into intermediate-cache layout, computed lazily on first `_post_process`.
    enter_row: torch.Tensor = make_tensor_field((0,))
    exit_row: torch.Tensor = make_tensor_field((0,))


class ContactProbeSensor(
    ContactDepthProbeSensor, SimpleSensor[ContactProbeOptions, RaycastContext, ContactProbeMetadata, tuple]
):
    """
    Returns boolean contact per probe with optional Schmitt-trigger hysteresis.

    Shares the depth-probe kernel. The contact bit latches on when depth exceeds ``contact_threshold`` and releases
    when depth drops to or below ``release_threshold``. When ``release_threshold`` is left unset (the default; it then
    falls back to ``contact_threshold``), the latch is degenerate and behavior matches a stateless threshold. Latch
    state is read from the per-branch return-space ring, so GT and measured branches latch independently and reset
    cleanly with the env (the manager zeros the ring on reset).
    """

    @gs.assert_unbuilt
    def build(self):
        super().build()
        self._shared_metadata.contact_threshold = concat_with_tensor(
            self._shared_metadata.contact_threshold, self._options.contact_threshold, expand=(1,)
        )
        exit_level = (
            self._options.contact_threshold
            if self._options.release_threshold is None
            else self._options.release_threshold
        )
        self._shared_metadata.release_threshold = concat_with_tensor(
            self._shared_metadata.release_threshold, exit_level, expand=(1,)
        )

    @classmethod
    def _get_cache_dtype(cls) -> torch.dtype:
        return gs.tc_bool

    @classmethod
    def _get_intermediate_dtype(cls) -> torch.dtype:
        return gs.tc_float

    @classmethod
    def _post_process(
        cls,
        shared_metadata: ContactProbeMetadata,
        tensor: torch.Tensor,
        timeline: "TensorRingBuffer",
        *,
        is_measured: bool,
    ) -> torch.Tensor:
        if shared_metadata.enter_row.shape != (tensor.shape[1],) or shared_metadata.enter_row.dtype != tensor.dtype:
            i_p = torch.arange(shared_metadata.total_n_probes, device=gs.device, dtype=gs.tc_int)
            i_s = shared_metadata.probe_sensor_idx
            cache_idx = shared_metadata.sensor_cache_start[i_s] + i_p - shared_metadata.sensor_probe_start[i_s]
            cache_idx_64 = cache_idx.to(dtype=torch.int64)
            enter_row = torch.zeros((tensor.shape[1],), dtype=tensor.dtype, device=gs.device)
            enter_row.scatter_(0, cache_idx_64, shared_metadata.contact_threshold[i_s].to(dtype=tensor.dtype))
            exit_row = torch.zeros((tensor.shape[1],), dtype=tensor.dtype, device=gs.device)
            exit_row.scatter_(0, cache_idx_64, shared_metadata.release_threshold[i_s].to(dtype=tensor.dtype))
            shared_metadata.enter_row = enter_row
            shared_metadata.exit_row = exit_row
        above_enter = tensor > shared_metadata.enter_row.unsqueeze(0)
        above_exit = tensor > shared_metadata.exit_row.unsqueeze(0)
        prev_state = timeline.at(0, copy=False)
        return above_enter | (prev_state & above_exit)

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        # The latched contacts follow the contacts and the poses of the configuration
        invalidated_by = {self._shared_metadata.solver: (StateChange.GEOMETRY,), self: (StateChange.MODEL,)}
        return self._update_probes_markers(
            markers, envs_idx, is_contact=self.read_ground_truth(envs_idx), invalidated_by=invalidated_by
        )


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


@dataclass
class KinematicTaxelMetadata(
    ViscoelasticHysteresisMetadataMixin,
    SpatialCrosstalkMetadataMixin,
    ProbeSensorMetadataMixin,
    ContactFilterMetadataMixin,
    ContactPrefilterMetadataMixin,
    ContactDepthQueryMetadataMixin,
    RigidSensorMetadataMixin,
    SimpleSensorMetadata,
):
    normal_stiffness: torch.Tensor = make_tensor_field((0,))
    normal_damping: torch.Tensor = make_tensor_field((0,))
    normal_exponent: torch.Tensor = make_tensor_field((0,))
    shear_scalar: torch.Tensor = make_tensor_field((0,))
    twist_scalar: torch.Tensor = make_tensor_field((0,))


class KinematicTaxelSensor(
    ViscoelasticHysteresisMixin[KinematicTaxelMetadata],
    SpatialCrosstalkMixin[KinematicTaxelMetadata],
    KinematicTactileSensorMixin[KinematicTaxelMetadata],
    RigidSensorMixin[KinematicTaxelMetadata],
    SimpleSensor[KinematicTaxelOptions, RaycastContext, KinematicTaxelMetadata, KinematicTaxelReturnType],
):
    """Kinematic taxels: spring-damper force and torque per probe from contact geometry and relative motion."""

    # Two channel groups: force xyz followed by torque xyz (probe-major within each group). See
    # ``ProbeSensorMixin._taxel_channel_groups`` for how this drives dead-taxel cache-col -> probe mapping.
    _taxel_channel_groups: int = 2

    def __init__(self, options: KinematicTaxelOptions):
        super().__init__(options)
        # Resolve the grid frame for spatial crosstalk (flat pos/normals are already populated by the base mixins).
        self._setup_crosstalk_grid(options)

    @gs.assert_unbuilt
    def build(self):
        super().build()

        self._shared_metadata.normal_stiffness = concat_with_tensor(
            self._shared_metadata.normal_stiffness, float(self._options.normal_stiffness), expand=(1,)
        )
        self._shared_metadata.normal_damping = concat_with_tensor(
            self._shared_metadata.normal_damping, float(self._options.normal_damping), expand=(1,)
        )
        self._shared_metadata.normal_exponent = concat_with_tensor(
            self._shared_metadata.normal_exponent, float(self._options.normal_exponent), expand=(1,)
        )
        self._shared_metadata.shear_scalar = concat_with_tensor(
            self._shared_metadata.shear_scalar, float(self._options.shear_scalar), expand=(1,)
        )
        self._shared_metadata.twist_scalar = concat_with_tensor(
            self._shared_metadata.twist_scalar, float(self._options.twist_scalar), expand=(1,)
        )

        if self._options.is_crosstalk_enabled and self._use_grid_crosstalk:
            self._register_crosstalk()

        # Re-allocate the per-(env, sensor) contact prefilter buffers to absorb the newly-registered sensor.
        # Sized at build time; the per-step kernel writes into the same buffers without further allocation.
        B = self._manager.n_envs_
        n_sensors_built = self._shared_metadata.n_probes_per_sensor.shape[0]
        self._shared_metadata.sensor_contacts_idx = torch.zeros(
            (B, n_sensors_built, _MAX_CONTACTS_PER_SENSOR), dtype=gs.tc_int, device=gs.device
        )
        self._shared_metadata.sensor_n_contacts = torch.zeros((B, n_sensors_built), dtype=gs.tc_int, device=gs.device)
        self._shared_metadata.sensor_geoms_idx = torch.zeros(
            (B, n_sensors_built, _MAX_GEOMS_PER_SENSOR), dtype=gs.tc_int, device=gs.device
        )
        self._shared_metadata.sensor_n_geoms = torch.zeros((B, n_sensors_built), dtype=gs.tc_int, device=gs.device)

    def _get_return_format(self) -> tuple[tuple[int, ...], ...]:
        shape = (*self._probe_layout_shape, 3)
        return shape, shape

    @classmethod
    def _get_cache_dtype(cls) -> torch.dtype:
        return gs.tc_float

    @classmethod
    def _update_current_timestep_data(
        cls,
        shared_context: RaycastContext,
        shared_metadata: KinematicTaxelMetadata,
        current_ground_truth_data_T: torch.Tensor,
        ground_truth_data_timeline: "TensorRingBuffer | None",
        measured_data_timeline: "TensorRingBuffer",
    ):
        solver = shared_metadata.solver
        measured, measured_cols_b = get_measured_bufs(
            shared_metadata, current_ground_truth_data_T, measured_data_timeline
        )
        # The measured branch is provably identical to GT (and the kernel can skip recomputing it) when no probe
        # has a noised sensing radius and no probe has a non-unit measured-branch gain.
        measured_equals_gt = int(
            not shared_metadata.has_any_probe_radius_noise and not shared_metadata.has_any_probe_gain
        )
        if (shared_metadata.contact_depth_query or "sdf") == "sdf":
            _kernel_build_sensor_geom_idx(
                shared_metadata.links_idx,
                shared_metadata.filter_links_idx,
                shared_metadata.sensor_geoms_idx,
                shared_metadata.sensor_n_geoms,
                solver.collider.collider_state,
            )
            _kernel_kinematic_taxel(
                shared_metadata.probe_sensor_idx,
                shared_metadata.links_idx,
                shared_metadata.sensor_cache_start,
                shared_metadata.sensor_probe_start,
                shared_metadata.sensor_geoms_idx,
                shared_metadata.probe_positions,
                shared_metadata.probe_radii,
                shared_metadata.probe_radii_noise,
                shared_metadata.probe_gains,
                shared_metadata.normal_stiffness,
                shared_metadata.normal_damping,
                shared_metadata.normal_exponent,
                shared_metadata.shear_scalar,
                shared_metadata.twist_scalar,
                shared_metadata.n_probes_per_sensor,
                shared_metadata.sensor_n_geoms,
                current_ground_truth_data_T,
                measured_cols_b,
                solver.dyn_state,
                solver.dyn_info,
                solver.rigid_info,
                solver.collider.sdf.sdf_info,
                solver.collider.collider_config,
                gs.EPS,
                measured_equals_gt,
            )
        else:
            _kernel_build_sensor_contact_idx(
                shared_metadata.links_idx,
                shared_metadata.filter_links_idx,
                shared_metadata.sensor_contacts_idx,
                shared_metadata.sensor_n_contacts,
                solver.collider.collider_state,
            )
            _kernel_build_sensor_candidate_geom_mask(
                shared_metadata.links_idx,
                shared_metadata.sensor_contacts_idx,
                shared_metadata.sensor_n_contacts,
                shared_metadata.candidate_geoms,
                solver.collider.collider_state,
            )
            _kernel_kinematic_taxel_bvh(
                shared_metadata.probe_sensor_idx,
                shared_metadata.links_idx,
                shared_metadata.sensor_cache_start,
                shared_metadata.sensor_probe_start,
                shared_metadata.probe_positions,
                shared_metadata.probe_radii,
                shared_metadata.probe_radii_noise,
                shared_metadata.probe_gains,
                shared_metadata.normal_stiffness,
                shared_metadata.normal_damping,
                shared_metadata.normal_exponent,
                shared_metadata.shear_scalar,
                shared_metadata.twist_scalar,
                shared_metadata.n_probes_per_sensor,
                current_ground_truth_data_T,
                measured_cols_b,
                shared_metadata.closest_query,
                solver.dyn_state,
                solver.dyn_info,
                measured_equals_gt,
                eps=gs.EPS,
            )
        if ground_truth_data_timeline is not None:
            ground_truth_data_timeline.at(0, copy=False).copy_(current_ground_truth_data_T.T)
        measured.copy_(measured_cols_b.T)

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        force = self.read_ground_truth(envs_idx).force
        # The forces follow the contacts and the poses of the configuration, and the relative velocities
        invalidated_by = {
            self._shared_metadata.solver: (StateChange.GEOMETRY, StateChange.DYNAMICS),
            self: (StateChange.MODEL,),
        }
        return self._update_probes_markers(
            markers, envs_idx, is_contact=torch.linalg.norm(force, dim=-1) >= gs.EPS, invalidated_by=invalidated_by
        )
