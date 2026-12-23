from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import torch

import quadrants as qd

import genesis as gs
from genesis.engine.entities.rigid_entity import RigidEntity
from genesis.engine.render_context import Arrows, Points, Shape
from genesis.engine.solvers.rigid.collider.data import ColliderState
from genesis.engine.solvers.rigid.data import DynState
from genesis.engine.state_change import StateChange
from genesis.options.sensors import Contact as ContactSensorOptions, ContactForce as ContactForceSensorOptions
from genesis.utils.data import ENVS, ConfigItem, Data, DataItem, DataKind, Size, eoa, field, iter_data
from genesis.utils.geom import qd_inv_transform_by_quat, transform_by_quat
from genesis.utils.misc import qd_to_torch

from .base_sensor import (
    SENSORS,
    BoolFieldPipelineState,
    FieldSpec,
    LinkAttachedSensorMixin,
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
    Vec3FieldPipelineState,
    Vec3ImperfectionData,
    _resolve_link_selectors,
    _uniform_or_tensor,
    func_advance_step_counters,
    func_apply_field_imperfections,
    func_sample_delay_slot,
)

if TYPE_CHECKING:
    from genesis.engine.solvers import RigidSolver
    from genesis.utils.ring_buffer import TensorRingBuffer


FILTER_LINKS = Size("filter_links")


class ContactFilterInfo(Data, kind=DataKind.CONSTANT):
    """Per-sensor counterpart-link filter table, padded with -1 so kernels scan unconditionally."""

    filter_links_idx: qd.Tensor = field(int, shape=(SENSORS, FILTER_LINKS))


@qd.func
def _func_is_link_filtered(i_s: int, i_l: int, filter_info: ContactFilterInfo) -> bool:
    """Whether link ``i_l`` is in the filter row of sensor ``i_s``.

    The -1 padding never matches a real (non-negative) link, so every column can be scanned unconditionally.
    """
    is_filtered = False
    for j_l_ in range(filter_info.filter_links_idx.shape[-1]):
        if filter_info.filter_links_idx[i_s, j_l_] == i_l:
            is_filtered = True
    return is_filtered


class ContactInfo(Data, kind=DataKind.CONSTANT):
    """Attached rigid link indices and contact-count thresholds of a boolean contact sensor array."""

    links_idx: qd.Tensor = field(int, shape=(SENSORS,))
    thresholds: qd.Tensor = field(float, shape=(SENSORS,))


class ContactState(Data, kind=DataKind.DERIVED):
    """Per-step unfiltered contact counts of a contact sensor array."""

    count: qd.Tensor = field(float, shape=(SENSORS, ENVS))


class ContactForceInfo(Data, kind=DataKind.CONSTANT):
    """Per-sensor saturation and dead-band limits of a contact force sensor array."""

    min_force: qd.Tensor = field((float, 3), shape=(SENSORS,))
    max_force: qd.Tensor = field((float, 3), shape=(SENSORS,))


class ContactForceState(Data, kind=DataKind.DERIVED):
    """Per-step raw ground-truth local contact forces of a contact force sensor array."""

    force: qd.Tensor = field((float, 3), shape=(SENSORS, ENVS))


@qd.func
def _func_update_contact_raw_data(
    contact_state: ContactState,
    collider_state: ColliderState,
    contact_info: ContactInfo,
    filter_info: ContactFilterInfo,
    has_any_filter: qd.template(),
):
    """Count active (unfiltered) contacts per sensor directly from collider_state."""
    B = contact_state.count.shape[1]
    for i_s, i_b in qd.ndrange(contact_info.links_idx.shape[0], B, axes=qd.static(eoa(contact_state.count))):
        i_l = contact_info.links_idx[i_s]
        count = gs.qd_int(0)
        n_contacts = collider_state.n_contacts[i_b]
        for i_c_ in range(n_contacts):
            i_c = collider_state.contact_sort_idx[i_c_, i_b]
            i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
            i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
            is_match = False
            if i_la == i_l:
                is_match = not _func_is_link_filtered(i_s, i_lb, filter_info) if qd.static(has_any_filter) else True
            if i_lb == i_l and not is_match:
                is_match = not _func_is_link_filtered(i_s, i_la, filter_info) if qd.static(has_any_filter) else True
            if is_match:
                count = count + 1
        contact_state.count[i_s, i_b] = gs.qd_float(count)


@qd.kernel(fastcache=True)
def _kernel_update_contact_raw_data(
    contact_state: ContactState,
    collider_state: ColliderState,
    contact_info: ContactInfo,
    filter_info: ContactFilterInfo,
    has_any_filter: qd.template(),
):
    """Count active (unfiltered) contacts per sensor directly from collider_state."""
    _func_update_contact_raw_data(contact_state, collider_state, contact_info, filter_info, has_any_filter)


@qd.func
def _func_finalize_contact_field(
    rng_seed: int,
    contact_state: ContactState,
    pipe_state: ScalarFieldPipelineState,
    bool_state: BoolFieldPipelineState,
    imp_data: ScalarImperfectionData,
    counters: SensorStepCounters,
    contact_info: ContactInfo,
    delay_info: SensorDelayInfo,
    eps: float,
    has_rw: qd.template(),
    has_noise: qd.template(),
    has_bias: qd.template(),
    has_res: qd.template(),
    has_delay: qd.template(),
    has_jitter: qd.template(),
):
    """Apply optional float readout imperfections, threshold to bool, push rings, and sample delay."""
    for i_s, i_b in qd.ndrange(
        contact_state.count.shape[0], contact_state.count.shape[1], axes=qd.static(eoa(contact_state.count))
    ):
        rng_step = counters.rng_step[i_b]
        i_slot_timeline = counters.timeline_slot_idx[None]
        i_slot_return = counters.return_slot_idx[None]
        return_depth = bool_state.m_ring.shape[0]
        v_gt = contact_state.count[i_s, i_b]
        pipe_state.gt_tl[i_slot_timeline, i_s, i_b] = v_gt
        pipe_state.m_tl[i_slot_timeline, i_s, i_b] = v_gt
        v_m = func_apply_field_imperfections(
            0,
            i_s,
            i_b,
            rng_seed,
            rng_step,
            v_gt,
            imp_data,
            eps=eps,
            has_rw=has_rw,
            has_noise=has_noise,
            has_bias=has_bias,
            has_res=has_res,
        )
        pipe_state.intermediate[i_s, i_b] = v_m
        thresh = contact_info.thresholds[i_s]
        b_gt = v_gt > thresh
        b_m = v_m > thresh
        bool_state.gt_ring[i_slot_return, i_s, i_b] = b_gt
        bool_state.m_ring[i_slot_return, i_s, i_b] = b_m
        if qd.static(has_delay or has_jitter):
            i_slot_delayed = func_sample_delay_slot(
                i_s, i_b, i_slot_return, return_depth, rng_seed, rng_step, delay_info, has_jitter=has_jitter
            )
            bool_state.output[i_s, i_b] = bool_state.m_ring[i_slot_delayed, i_s, i_b]
        else:
            bool_state.output[i_s, i_b] = b_m


@qd.kernel(graph=True, fastcache=True)
def _kernel_contact_step_graph(
    rng_seed: int,
    timeline_depth: int,
    return_depth: int,
    contact_state: ContactState,
    pipe_state: ScalarFieldPipelineState,
    bool_state: BoolFieldPipelineState,
    imp_data: ScalarImperfectionData,
    counters: SensorStepCounters,
    collider_state: ColliderState,
    contact_info: ContactInfo,
    filter_info: ContactFilterInfo,
    delay_info: SensorDelayInfo,
    eps: float,
    has_any_filter: qd.template(),
    has_rw: qd.template(),
    has_noise: qd.template(),
    has_bias: qd.template(),
    has_res: qd.template(),
    has_delay: qd.template(),
    has_jitter: qd.template(),
):
    """Run the full Contact sensor step (counting, imperfections, thresholding, rings, delay) as one compute graph."""
    func_advance_step_counters(counters, timeline_depth, return_depth, has_ret_ring=True)
    _func_update_contact_raw_data(contact_state, collider_state, contact_info, filter_info, has_any_filter)
    _func_finalize_contact_field(
        rng_seed,
        contact_state,
        pipe_state,
        bool_state,
        imp_data,
        counters,
        contact_info,
        delay_info,
        eps=eps,
        has_rw=has_rw,
        has_noise=has_noise,
        has_bias=has_bias,
        has_res=has_res,
        has_delay=has_delay,
        has_jitter=has_jitter,
    )


@qd.func
def _func_update_contact_force_raw_data(
    contact_force_state: ContactForceState,
    dyn_state: DynState,
    collider_state: ColliderState,
    attachment_info: SensorAttachmentInfo,
    filter_info: ContactFilterInfo,
    has_any_filter: qd.template(),
):
    """Aggregate per-sensor contact forces directly from collider_state in each sensor link's local frame."""
    B = contact_force_state.force.shape[1]
    for i_s, i_b in qd.ndrange(attachment_info.links_idx.shape[0], B, axes=qd.static(eoa(contact_force_state.force))):
        i_l = attachment_info.links_idx[i_s]
        force_world = qd.Vector.zero(gs.qd_float, 3)
        n_contacts = collider_state.n_contacts[i_b]
        for i_c_ in range(n_contacts):
            i_c = collider_state.contact_sort_idx[i_c_, i_b]
            i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
            i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
            if i_la == i_l or i_lb == i_l:
                force_c = collider_state.contact_data.force[i_c, i_b]
                if i_la == i_l:
                    if qd.static(not has_any_filter) or not _func_is_link_filtered(i_s, i_lb, filter_info):
                        force_world = force_world - force_c
                if i_lb == i_l:
                    if qd.static(not has_any_filter) or not _func_is_link_filtered(i_s, i_la, filter_info):
                        force_world = force_world + force_c
        contact_force_state.force[i_s, i_b] = qd_inv_transform_by_quat(force_world, dyn_state.links.quat[i_l, i_b])


@qd.kernel(fastcache=True)
def _kernel_update_contact_force_raw_data(
    contact_force_state: ContactForceState,
    dyn_state: DynState,
    collider_state: ColliderState,
    attachment_info: SensorAttachmentInfo,
    filter_info: ContactFilterInfo,
    has_any_filter: qd.template(),
):
    """Aggregate per-sensor contact forces directly from collider_state in each sensor link's local frame."""
    _func_update_contact_force_raw_data(
        contact_force_state, dyn_state, collider_state, attachment_info, filter_info, has_any_filter
    )


@qd.func
def _func_clamp_deadband(v: qd.types.vector(3), min_f: qd.types.vector(3), max_f: qd.types.vector(3)):
    out = qd.min(qd.max(v, -max_f), max_f)
    for i_c in qd.static(range(3)):
        if qd.abs(out[i_c]) < min_f[i_c]:
            out[i_c] = gs.qd_float(0.0)
    return out


@qd.func
def _func_finalize_contact_force_field(
    rng_seed: int,
    contact_force_state: ContactForceState,
    pipe_state: Vec3FieldPipelineState,
    imp_data: Vec3ImperfectionData,
    counters: SensorStepCounters,
    force_info: ContactForceInfo,
    delay_info: SensorDelayInfo,
    eps: float,
    has_rw: qd.template(),
    has_noise: qd.template(),
    has_bias: qd.template(),
    has_res: qd.template(),
    has_delay: qd.template(),
    has_jitter: qd.template(),
):
    """Apply readout imperfections, saturate/deadband force vectors, push rings, and sample delay."""
    for i_s, i_b in qd.ndrange(
        contact_force_state.force.shape[0],
        contact_force_state.force.shape[1],
        axes=qd.static(eoa(contact_force_state.force)),
    ):
        rng_step = counters.rng_step[i_b]
        i_slot_timeline = counters.timeline_slot_idx[None]
        i_slot_return = counters.return_slot_idx[None]
        return_depth = pipe_state.m_ring.shape[0]
        v_gt = contact_force_state.force[i_s, i_b]
        pipe_state.gt_tl[i_slot_timeline, i_s, i_b] = v_gt
        pipe_state.m_tl[i_slot_timeline, i_s, i_b] = v_gt
        v_m = func_apply_field_imperfections(
            0,
            i_s,
            i_b,
            rng_seed,
            rng_step,
            v_gt,
            imp_data,
            eps=eps,
            has_rw=has_rw,
            has_noise=has_noise,
            has_bias=has_bias,
            has_res=has_res,
        )
        pipe_state.intermediate[i_s, i_b] = v_m
        min_f = force_info.min_force[i_s]
        max_f = force_info.max_force[i_s]
        v_gt_p = _func_clamp_deadband(v_gt, min_f, max_f)
        v_m_p = _func_clamp_deadband(v_m, min_f, max_f)
        pipe_state.gt_ring[i_slot_return, i_s, i_b] = v_gt_p
        pipe_state.m_ring[i_slot_return, i_s, i_b] = v_m_p
        if qd.static(has_delay or has_jitter):
            i_slot_delayed = func_sample_delay_slot(
                i_s, i_b, i_slot_return, return_depth, rng_seed, rng_step, delay_info, has_jitter=has_jitter
            )
            pipe_state.output[i_s, i_b] = pipe_state.m_ring[i_slot_delayed, i_s, i_b]
        else:
            pipe_state.output[i_s, i_b] = v_m_p


@qd.kernel(graph=True, fastcache=True)
def _kernel_contact_force_step_graph(
    rng_seed: int,
    timeline_depth: int,
    return_depth: int,
    contact_force_state: ContactForceState,
    pipe_state: Vec3FieldPipelineState,
    imp_data: Vec3ImperfectionData,
    counters: SensorStepCounters,
    dyn_state: DynState,
    collider_state: ColliderState,
    attachment_info: SensorAttachmentInfo,
    filter_info: ContactFilterInfo,
    force_info: ContactForceInfo,
    delay_info: SensorDelayInfo,
    eps: float,
    has_any_filter: qd.template(),
    has_rw: qd.template(),
    has_noise: qd.template(),
    has_bias: qd.template(),
    has_res: qd.template(),
    has_delay: qd.template(),
    has_jitter: qd.template(),
):
    """Run the full ContactForce step (force sum, imperfections, clamp/deadband, rings, delay) as one compute graph."""
    func_advance_step_counters(counters, timeline_depth, return_depth, has_ret_ring=True)
    _func_update_contact_force_raw_data(
        contact_force_state, dyn_state, collider_state, attachment_info, filter_info, has_any_filter
    )
    _func_finalize_contact_force_field(
        rng_seed,
        contact_force_state,
        pipe_state,
        imp_data,
        counters,
        force_info,
        delay_info,
        eps=eps,
        has_rw=has_rw,
        has_noise=has_noise,
        has_bias=has_bias,
        has_res=has_res,
        has_delay=has_delay,
        has_jitter=has_jitter,
    )


class ContactFilterArrayMixin:
    """
    Array mixin for sensors that scope contacts by counterpart link (see ``ContactFilterOptionsMixin``).

    ``filter_links_idx`` is a ``(n_sensors, max_num_filter_links)`` table; each sensor's row lists its filter links,
    unused slots (and rows for sensors with no filter) are ``-1`` so a kernel can scan every column unconditionally.
    ``filtered_sensor_idx`` lists the rows that declared a filter, letting the aggregation-path sensors (Contact,
    ContactForce) skip the per-contact comparison for the unfiltered majority.
    """

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        solver = self._sim.rigid_solver
        rows: list[tuple[int, ...]] = []
        filtered_sensors: list[int] = []
        for i_s, sensor in enumerate(self._sensors):
            filtered_links_idx = _resolve_link_selectors(solver, sensor.entity, sensor.options.filter_link_idx)
            rows.append(filtered_links_idx)
            if filtered_links_idx:
                filtered_sensors.append(i_s)

        max_cols = max((len(row) for row in rows), default=0)
        max_cols = max(max_cols, 1)
        table_np = np.full((self.n_sensors, max_cols), -1, dtype=gs.np_int)
        for i_s, row in enumerate(rows):
            if row:
                table_np[i_s, : len(row)] = row
        self.filter_info = ContactFilterInfo(sizes={"sensors": self.n_sensors, "filter_links": max_cols})
        self.filter_info.filter_links_idx.from_numpy(table_np)
        self.has_any_filter: bool = bool(filtered_sensors)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "filter_info")


class ContactSensorArray(ContactFilterArrayMixin, SimpleSensorArray[ContactSensorOptions, torch.Tensor]):
    """Array of all rigid contact sensors."""

    is_checkpointable: bool = True

    def _build_field_storage(self):
        self.contact_state = ContactState(sizes={"sensors": self.n_sensors, "envs": self.n_envs_})
        return (self.contact_state.count,), (None,), (None,)

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        self.solver: "RigidSolver" = self._sim.rigid_solver
        self.contact_info = ContactInfo(sizes={"sensors": self.n_sensors})
        self.contact_info.links_idx.from_numpy(np.array([sensor.link_idx for sensor in self._sensors], dtype=gs.np_int))
        self.contact_info.thresholds.from_numpy(
            np.array([sensor.options.threshold for sensor in self._sensors], dtype=gs.np_float)
        )
        self.links_idx = qd_to_torch(self.contact_info.links_idx, copy=None)
        # Per-sensor bool threshold (broadcast over B); _post_process returns `tensor > thresholds`.
        self.thresholds = qd_to_torch(self.contact_info.thresholds, copy=None)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "contact_info")

    def _get_field_specs(self, sensor: Sensor) -> FieldSpec:
        return FieldSpec((1,), gs.tc_bool)

    def _get_intermediate_specs(self, sensor: Sensor) -> FieldSpec:
        # Float contact counts flow through the pipeline; bool thresholding happens in `_post_process`.
        return FieldSpec((1,), gs.tc_float)

    def step(self) -> None:
        if (
            type(self) is ContactSensorArray
            and self._can_use_qd_graph
            and self._ret_bool_states
            and self._ret_bool_states[0] is not None
        ):
            _kernel_contact_step_graph(
                self._rng_seed,
                self._tl_depth,
                self._ret_depth,
                self.contact_state,
                self._pipe_states[0],
                self._ret_bool_states[0],
                self._imp_data[0],
                self._step_counters,
                self.solver.collider.collider_state,
                self.contact_info,
                self.filter_info,
                self._delay_info,
                eps=gs.EPS,
                has_any_filter=self.has_any_filter,
                has_rw=self.has_any_random_walk,
                has_noise=self.has_any_noise,
                has_bias=self.has_any_bias,
                has_res=self.has_any_resolution,
                has_delay=self.has_any_delay,
                has_jitter=self.has_any_jitter,
            )
            self._finish_graph_step()
            return
        super().step()

    def _update_raw_data(self, raw_data: torch.Tensor) -> None:
        _kernel_update_contact_raw_data(
            self.contact_state,
            self.solver.collider.collider_state,
            self.contact_info,
            self.filter_info,
            has_any_filter=self.has_any_filter,
        )
        if not gs.use_zerocopy:
            raw_data.copy_(qd_to_torch(self.contact_state.count, transpose=True).unsqueeze(-1))

    def _post_process(self, tensor: torch.Tensor, timeline: "TensorRingBuffer", *, is_measured: bool) -> torch.Tensor:
        return tensor > self.thresholds[:, None]

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Points, ...]:
        debug_idx = self._debug_sensors_idx
        # The sphere at the link of each debug sensor is drawn while it detects a contact
        if not markers:
            self._debug_links_idx = torch.tensor(
                [self._sensors[i_s].link_idx for i_s in debug_idx], dtype=gs.tc_int, device=gs.device
            )
            groups_by_radius: dict[float, list[int]] = {}
            for local_i, i_s in enumerate(debug_idx):
                groups_by_radius.setdefault(self._sensors[i_s].options.debug_sphere_radius, []).append(local_i)
            self._debug_groups = list(groups_by_radius.values())
            # The contacts follow the configuration and the model of the solver (see 'ContactData')
            invalidated_by = {
                self.solver: (StateChange.GEOMETRY, StateChange.MODEL),
                self: (StateChange.MODEL,),
            }
            built: list[Points] = []
            for radius, group in groups_by_radius.items():
                color = _uniform_or_tensor([self._sensors[debug_idx[j]].options.debug_color for j in group])
                pos = torch.zeros((self.n_envs_, len(group), 3), dtype=gs.tc_float, device=gs.device)
                is_active = torch.zeros(pos.shape[:-1], dtype=gs.tc_bool, device=gs.device)
                built.append(Points(pos, radius, color, is_active=is_active, invalidated_by=invalidated_by))
            markers = tuple(built)
        links_pos = self.solver.get_links_pos(self._debug_links_idx, envs_idx, relative=False)
        contacts = self.read(debug_idx, envs_idx, copy=None)
        if any(self.history_lengths[i] > 0 for i in debug_idx):
            contacts = contacts[..., 0, :, :] if contacts.ndim == links_pos.ndim + 1 else contacts[..., 0, :]
        contacts = contacts.reshape((*links_pos.shape[:-2], len(debug_idx)))
        env_sel = slice(None) if envs_idx is None else envs_idx
        for marker, group in zip(markers, self._debug_groups):
            pos, is_active = marker.pos, marker.is_active
            if len(self._debug_groups) == 1:
                pos[env_sel] = links_pos
                is_active[env_sel] = contacts
            else:
                pos[env_sel] = links_pos[..., group, :]
                is_active[env_sel] = contacts[..., group]
        return markers


class ContactSensor(LinkAttachedSensorMixin, SimpleSensor[ContactSensorOptions, ContactSensorArray]):
    """Sensor that returns bool based on whether associated RigidLink is in contact."""

    _anchor_entity_cls = frozenset({RigidEntity})


# ==========================================================================================================


class ContactForceSensorArray(
    ContactFilterArrayMixin, RigidSensorArrayMixin, SimpleSensorArray[ContactForceSensorOptions, torch.Tensor]
):
    """Array of all rigid contact force sensors."""

    is_checkpointable: bool = True

    def _build_field_storage(self):
        self.contact_force_state = ContactForceState(sizes={"sensors": self.n_sensors, "envs": self.n_envs_})
        return (self.contact_force_state.force,), (None,), (None,)

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        self.force_info = ContactForceInfo(sizes={"sensors": self.n_sensors})
        self.force_info.min_force.from_numpy(
            np.array([sensor.options.min_force for sensor in self._sensors], dtype=gs.np_float)
        )
        self.force_info.max_force.from_numpy(
            np.array([sensor.options.max_force for sensor in self._sensors], dtype=gs.np_float)
        )
        self.min_force = qd_to_torch(self.force_info.min_force, copy=None)
        self.max_force = qd_to_torch(self.force_info.max_force, copy=None)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "force_info")

    def step(self) -> None:
        if type(self) is ContactForceSensorArray and self._can_use_qd_graph:
            _kernel_contact_force_step_graph(
                self._rng_seed,
                self._tl_depth,
                self._ret_depth,
                self.contact_force_state,
                self._pipe_states[0],
                self._imp_data[0],
                self._step_counters,
                self.solver.dyn_state,
                self.solver.collider.collider_state,
                self.attachment_info,
                self.filter_info,
                self.force_info,
                self._delay_info,
                eps=gs.EPS,
                has_any_filter=self.has_any_filter,
                has_rw=self.has_any_random_walk,
                has_noise=self.has_any_noise,
                has_bias=self.has_any_bias,
                has_res=self.has_any_resolution,
                has_delay=self.has_any_delay,
                has_jitter=self.has_any_jitter,
            )
            self._finish_graph_step()
            return
        super().step()

    def _get_field_specs(self, sensor: Sensor) -> FieldSpec:
        return FieldSpec((3,))

    def _update_raw_data(self, raw_data: torch.Tensor) -> None:
        _kernel_update_contact_force_raw_data(
            self.contact_force_state,
            self.solver.dyn_state,
            self.solver.collider.collider_state,
            self.attachment_info,
            self.filter_info,
            has_any_filter=self.has_any_filter,
        )
        if not gs.use_zerocopy:
            raw_data.copy_(qd_to_torch(self.contact_force_state.force, transpose=True))

    def _post_process(self, tensor: torch.Tensor, timeline: "TensorRingBuffer", *, is_measured: bool) -> torch.Tensor:
        # Saturate at max_force and zero out values below the min_force dead band. Applied after quantization (which
        # happens upstream in `_apply_hardware_imperfections`); for max_force values that are not multiples of
        # resolution this produces a non-quantized saturation value, accepted as minor drift in that edge case.
        out = tensor.clamp(min=-self.max_force, max=self.max_force)
        return out.masked_fill(out.abs() < self.min_force, 0.0)

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Arrows]:
        debug_idx = self._debug_sensors_idx
        if not markers:
            self._debug_links_idx = torch.tensor(
                [self._sensors[i_s].link_idx for i_s in debug_idx], dtype=gs.tc_int, device=gs.device
            )
            self._debug_scales = torch.tensor(
                [self._sensors[i_s].options.debug_scale for i_s in debug_idx], dtype=gs.tc_float, device=gs.device
            )[:, None]
            color = _uniform_or_tensor([self._sensors[i_s].options.debug_color for i_s in debug_idx])
            pos = torch.zeros((self.n_envs_, len(debug_idx), 3), dtype=gs.tc_float, device=gs.device)
            # The contact forces follow the configuration, the velocities and the model
            invalidated_by = {
                self.solver: (StateChange.GEOMETRY, StateChange.DYNAMICS, StateChange.MODEL),
                self: (StateChange.MODEL,),
            }
            markers = (
                Arrows(
                    pos,
                    torch.zeros_like(pos),
                    radius=0.006,
                    color=color,
                    is_active=torch.ones(pos.shape[:-1], dtype=gs.tc_bool, device=gs.device),
                    invalidated_by=invalidated_by,
                ),
            )
        # The force is measured in the frame of each link
        links_pos = self.solver.get_links_pos(self._debug_links_idx, envs_idx, relative=False)
        links_quat = self.solver.get_links_quat(self._debug_links_idx, envs_idx, relative=False)
        forces = self.read(debug_idx, envs_idx, copy=None)
        if forces.ndim > links_pos.ndim:
            forces = forces[..., 0, :, :]
        env_sel = slice(None) if envs_idx is None else envs_idx
        pos, vec = markers[0].pos, markers[0].vec
        pos[env_sel] = links_pos
        vec[env_sel] = transform_by_quat(v=forces * self._debug_scales, quat=links_quat)
        return markers


class ContactForceSensor(RigidSensorMixin, SimpleSensor[ContactForceSensorOptions, ContactForceSensorArray]):
    """Sensor that returns the total contact force being applied to the associated RigidLink in its local frame."""

    _anchor_entity_cls = frozenset({RigidEntity})
