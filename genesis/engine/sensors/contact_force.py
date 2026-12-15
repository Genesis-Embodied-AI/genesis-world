from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.entities.rigid_entity import RigidEntity
from genesis.engine.render_context import Arrows, Points, Shape
from genesis.engine.solvers.rigid.collider.data import ColliderState
from genesis.engine.solvers.rigid.data import DynState
from genesis.engine.state_change import StateChange
from genesis.options.sensors import Contact as ContactSensorOptions
from genesis.options.sensors import ContactForce as ContactForceSensorOptions
from genesis.utils.data import ConfigItem, Data, DataItem, DataKind, Size, field, iter_data
from genesis.utils.geom import transform_by_quat
from genesis.utils.misc import qd_to_torch

from .base_sensor import (
    SENSORS,
    LinkAttachedSensorMixin,
    RigidSensorArrayMixin,
    RigidSensorMixin,
    Sensor,
    SensorsBoolReturnState,
    SensorsDelayInfo,
    SensorsJitterInfo,
    SensorsLinksInfo,
    SensorsReturnState,
    SensorsState,
    SimpleSensor,
    SimpleSensorArray,
    func_draw_jitter_shift,
    func_push_return_and_delay_col,
)

if TYPE_CHECKING:
    from genesis.utils.ring_buffer import TensorRingBuffer


MAX_FILTER_LINKS = Size("max_filter_links")


class ContactFilterInfo(Data, kind=DataKind.CONSTANT):
    """Per-sensor counterpart link filter table, padded with -1."""

    filter_links_idx: qd.Tensor = field(int, shape=(SENSORS, MAX_FILTER_LINKS))


class ContactInfo(Data, kind=DataKind.CONSTANT):
    """Per-sensor contact count threshold for boolean projection."""

    thresholds: qd.Tensor = field(float, shape=(SENSORS,))


class ContactForceInfo(Data, kind=DataKind.CONSTANT):
    """Per-sensor dead-band and saturation bounds for contact force projection."""

    min_force: qd.Tensor = field((float, 3), shape=(SENSORS,))
    max_force: qd.Tensor = field((float, 3), shape=(SENSORS,))


@qd.func
def _func_is_link_filtered(i_s: int, i_l: int, contact_filter_info: ContactFilterInfo) -> bool:
    """Whether link ``i_l`` is in the filter row of sensor ``i_s``.

    The -1 padding never matches a real (non-negative) link, so every column is scanned unconditionally.
    """
    is_filtered = False
    for j_l_ in range(contact_filter_info.filter_links_idx.shape[1]):
        if contact_filter_info.filter_links_idx[i_s, j_l_] == i_l:
            is_filtered = True
    return is_filtered


@qd.kernel(fastcache=True)
def _kernel_update_contact_raw_data(
    i_slot: int,
    collider_state: ColliderState,
    sensors_state: SensorsState,
    links_info: SensorsLinksInfo,
    contact_filter_info: ContactFilterInfo,
    has_any_filter: qd.template(),
):
    """Count active (unfiltered) contacts per sensor directly from collider_state into both timeline rings."""
    n_sensors = links_info.links_idx.shape[0]
    B = sensors_state.ground_truth_timeline.shape[2]
    for i_s, i_b in qd.ndrange(n_sensors, B):
        i_l = links_info.links_idx[i_s]
        count = gs.qd_int(0)
        n_contacts = collider_state.n_contacts[i_b]
        for i_c_ in range(n_contacts):
            i_c = collider_state.contact_sort_idx[i_c_, i_b]
            i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
            i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
            is_match = False
            if i_la == i_l:
                is_match = True
                if qd.static(has_any_filter):
                    if _func_is_link_filtered(i_s, i_lb, contact_filter_info):
                        is_match = False
            if i_lb == i_l:
                is_match_b = True
                if qd.static(has_any_filter):
                    if _func_is_link_filtered(i_s, i_la, contact_filter_info):
                        is_match_b = False
                if is_match_b:
                    is_match = True
            if is_match:
                count = count + 1
        val = qd.cast(count, gs.qd_float)
        sensors_state.ground_truth_timeline[i_slot, i_s, i_b] = val
        sensors_state.measured_timeline[i_slot, i_s, i_b] = val


@qd.kernel(fastcache=True)
def _kernel_update_contact_force_raw_data(
    i_slot: int,
    dyn_state: DynState,
    collider_state: ColliderState,
    sensors_state: SensorsState,
    links_info: SensorsLinksInfo,
    contact_filter_info: ContactFilterInfo,
    has_any_filter: qd.template(),
):
    """Aggregate world contact forces per sensor, transform to link-local frame, and write both timeline rings."""
    n_sensors = links_info.links_idx.shape[0]
    B = sensors_state.ground_truth_timeline.shape[2]
    for i_s, i_b in qd.ndrange(n_sensors, B):
        i_l = links_info.links_idx[i_s]
        force_world = qd.Vector.zero(gs.qd_float, 3)
        has_contact = False
        n_contacts = collider_state.n_contacts[i_b]
        for i_c_ in range(n_contacts):
            i_c = collider_state.contact_sort_idx[i_c_, i_b]
            i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
            i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
            if i_la == i_l:
                keep_a = True
                if qd.static(has_any_filter):
                    if _func_is_link_filtered(i_s, i_lb, contact_filter_info):
                        keep_a = False
                if keep_a:
                    force_world = force_world - collider_state.contact_data.force[i_c, i_b]
                    has_contact = True
            if i_lb == i_l:
                keep_b = True
                if qd.static(has_any_filter):
                    if _func_is_link_filtered(i_s, i_la, contact_filter_info):
                        keep_b = False
                if keep_b:
                    force_world = force_world + collider_state.contact_data.force[i_c, i_b]
                    has_contact = True
        force_local = qd.Vector.zero(gs.qd_float, 3)
        if has_contact:
            force_local = gu.qd_inv_transform_by_quat(force_world, dyn_state.links.quat[i_l, i_b])
        i_cache_start = i_s * 3
        for i in qd.static(range(3)):
            sensors_state.ground_truth_timeline[i_slot, i_cache_start + i, i_b] = force_local[i]
            sensors_state.measured_timeline[i_slot, i_cache_start + i, i_b] = force_local[i]


@qd.kernel(fastcache=True)
def _kernel_contact_push_return_and_delay(
    i_ret_slot: int,
    sensors_state: SensorsState,
    return_state: SensorsBoolReturnState,
    jitter_info: SensorsJitterInfo,
    delay_info: SensorsDelayInfo,
    contact_info: ContactInfo,
    has_delay: qd.template(),
    has_jitter: qd.template(),
):
    """Threshold contact counts into boolean return rings and sample delayed outputs in one launch."""
    n_sensors = contact_info.thresholds.shape[0]
    B = sensors_state.ground_truth_cache.shape[1]

    if qd.static(has_jitter):
        for i_s, i_b in qd.ndrange(n_sensors, B):
            func_draw_jitter_shift(i_s, i_b, jitter_info)

    for i_s, i_b in qd.ndrange(n_sensors, B):
        thresh = contact_info.thresholds[i_s]
        gt_val = gs.qd_bool(sensors_state.ground_truth_cache[i_s, i_b] > thresh)
        meas_val = gs.qd_bool(sensors_state.intermediate_cache[i_s, i_b] > thresh)
        func_push_return_and_delay_col(
            i_ret_slot,
            i_s,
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
def _func_clamp_contact_force(val: float, min_f: float, max_f: float) -> float:
    out = qd.max(-max_f, qd.min(max_f, val))
    if qd.abs(out) < min_f:
        out = gs.qd_float(0.0)
    return out


@qd.kernel(fastcache=True)
def _kernel_contact_force_push_return_and_delay(
    i_ret_slot: int,
    sensors_state: SensorsState,
    return_state: SensorsReturnState,
    jitter_info: SensorsJitterInfo,
    delay_info: SensorsDelayInfo,
    force_info: ContactForceInfo,
    has_delay: qd.template(),
    has_jitter: qd.template(),
):
    """Apply dead-band and saturation bounds, push to return rings, and sample delayed outputs in one launch."""
    n_cols = sensors_state.ground_truth_cache.shape[0]
    B = sensors_state.ground_truth_cache.shape[1]
    n_sensors = jitter_info.jitter_ts.shape[0]

    if qd.static(has_jitter):
        for i_s, i_b in qd.ndrange(n_sensors, B):
            func_draw_jitter_shift(i_s, i_b, jitter_info)

    for i_c, i_b in qd.ndrange(n_cols, B):
        i_s = i_c // 3
        i_axis = i_c % 3
        min_f = force_info.min_force[i_s][i_axis]
        max_f = force_info.max_force[i_s][i_axis]
        gt_val = _func_clamp_contact_force(sensors_state.ground_truth_cache[i_c, i_b], min_f, max_f)
        meas_val = _func_clamp_contact_force(sensors_state.intermediate_cache[i_c, i_b], min_f, max_f)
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


class ContactFilterArrayMixin:
    """
    Array mixin for sensors that scope contacts by counterpart link (see ``ContactFilterOptionsMixin``).

    ``filter_links_idx`` is a ``(n_sensors, max_num_filter_links)`` table; each sensor's row lists its filter links,
    unused slots (and rows for sensors with no filter) are ``-1`` so a kernel can scan every column unconditionally.
    """

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        solver = self._sim.rigid_solver
        rows: list[tuple[int, ...]] = []
        has_any_filter = False
        for sensor in self._sensors:
            with gs.indices.scope(solver), gs.indices.scope(sensor.entity):
                filtered_links_idx = tuple(
                    dict.fromkeys(
                        link.idx for selector in sensor.options.filter_link_idx for link in selector.resolve()
                    )
                )
            rows.append(filtered_links_idx)
            if filtered_links_idx:
                has_any_filter = True

        max_cols = max((len(row) for row in rows), default=0)
        max_cols = max(max_cols, 1)
        table_np = np.full((self.n_sensors, max_cols), -1, dtype=gs.np_int)
        for i_s, row in enumerate(rows):
            if row:
                table_np[i_s, : len(row)] = row
        self.contact_filter_info = ContactFilterInfo(sizes={"sensors": self.n_sensors, "max_filter_links": max_cols})
        self.contact_filter_info.filter_links_idx.from_numpy(table_np)
        self.filter_links_idx = qd_to_torch(self.contact_filter_info.filter_links_idx, copy=False)
        self.has_any_filter = has_any_filter

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "contact_filter_info")


class ContactSensorArray(ContactFilterArrayMixin, SimpleSensorArray[ContactSensorOptions, torch.Tensor]):
    """Array of all rigid contact sensors."""

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        self.solver = self._sim.rigid_solver
        self.links_info = SensorsLinksInfo(
            sizes={"sensors": self.n_sensors, "envs": self.n_envs_},
            unused={(SensorsLinksInfo.offsets_pos, SensorsLinksInfo.offsets_quat): True},
        )
        self.links_info.links_idx.from_numpy(np.array([sensor.link_idx for sensor in self._sensors], dtype=gs.np_int))
        self.links_idx = qd_to_torch(self.links_info.links_idx, copy=False)
        self.contact_info = ContactInfo(sizes={"sensors": self.n_sensors})
        self.contact_info.thresholds.from_numpy(
            np.array([sensor.options.threshold for sensor in self._sensors], dtype=gs.np_float)
        )
        self.thresholds = qd_to_torch(self.contact_info.thresholds, copy=False)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "links_info")
        yield from iter_data(self, "contact_info")

    def _get_return_format(self, sensor: Sensor) -> tuple[int, ...]:
        return (1,)

    def _get_cache_dtype(self) -> torch.dtype:
        return gs.tc_bool

    def _get_intermediate_dtype(self) -> torch.dtype:
        # Float kernel output; bool projection happens in `_post_process`. Shape matches `_get_return_format`.
        return gs.tc_float

    def _update_current_timestep_data(self, ground_truth_slot_0: torch.Tensor, measured_slot_0: torch.Tensor) -> None:
        _kernel_update_contact_raw_data(
            int(self._measured_timeline.idx),
            self.solver.collider.collider_state,
            self.sensors_state,
            self.links_info,
            self.contact_filter_info,
            has_any_filter=self.has_any_filter,
        )

    def _post_process(self, tensor: torch.Tensor, timeline: "TensorRingBuffer", *, is_measured: bool) -> torch.Tensor:
        return tensor > self.thresholds

    def _step_return_pipeline(self) -> None:
        self._ground_truth_return_timeline.rotate()
        _kernel_contact_push_return_and_delay(
            int(self._ground_truth_return_timeline.idx),
            self.sensors_state,
            self.sensors_return_state,
            self.sensors_jitter_info,
            self.sensors_delay_info,
            self.contact_info,
            has_delay=self.has_any_delay,
            has_jitter=self.has_any_jitter,
        )

    def _update_markers(self, i_s: int, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Points]:
        sensor = self._sensors[i_s]
        # The sphere at the link of the sensor is drawn while it detects a contact
        if not markers:
            pos = torch.zeros((self.n_envs_, 1, 3), dtype=gs.tc_float, device=gs.device)
            is_active = torch.zeros(pos.shape[:-1], dtype=gs.tc_bool, device=gs.device)
            # The contacts follow the configuration and the model of the solver (see 'ContactData')
            invalidated_by = {
                self.solver: (StateChange.GEOMETRY, StateChange.MODEL),
                sensor: (StateChange.MODEL,),
            }
            markers = (
                Points(
                    pos,
                    sensor.options.debug_sphere_radius,
                    sensor.options.debug_color,
                    is_active=is_active,
                    invalidated_by=invalidated_by,
                ),
            )
        pos, is_active = markers[0].pos, markers[0].is_active
        pos[envs_idx] = sensor.link.get_pos(envs_idx, relative=False)[..., None, :]
        is_active[envs_idx] = sensor.read(envs_idx)
        return markers


class ContactSensor(LinkAttachedSensorMixin, SimpleSensor[ContactSensorOptions, ContactSensorArray]):
    """Sensor that returns bool based on whether associated RigidLink is in contact."""

    _anchor_entity_cls = frozenset({RigidEntity})


# ==========================================================================================================


class ContactForceSensorArray(
    ContactFilterArrayMixin, RigidSensorArrayMixin, SimpleSensorArray[ContactForceSensorOptions, torch.Tensor]
):
    """Array of all rigid contact force sensors."""

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        self.contact_force_info = ContactForceInfo(sizes={"sensors": self.n_sensors})
        self.contact_force_info.min_force.from_numpy(
            np.array([sensor.options.min_force for sensor in self._sensors], dtype=gs.np_float)
        )
        self.contact_force_info.max_force.from_numpy(
            np.array([sensor.options.max_force for sensor in self._sensors], dtype=gs.np_float)
        )
        self.min_force = qd_to_torch(self.contact_force_info.min_force, copy=False)
        self.max_force = qd_to_torch(self.contact_force_info.max_force, copy=False)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "contact_force_info")

    def _get_return_format(self, sensor: Sensor) -> tuple[int, ...]:
        return (3,)

    def _get_cache_dtype(self) -> torch.dtype:
        return gs.tc_float

    def _get_intermediate_dtype(self) -> torch.dtype:
        # Required override because `_post_process` is overridden, even though shape and dtype coincide with return. The
        # intermediate buffer must be a distinct buffer (the timeline ring is in intermediate space).
        return self._get_cache_dtype()

    def _update_current_timestep_data(self, ground_truth_slot_0: torch.Tensor, measured_slot_0: torch.Tensor) -> None:
        _kernel_update_contact_force_raw_data(
            int(self._measured_timeline.idx),
            self.solver.dyn_state,
            self.solver.collider.collider_state,
            self.sensors_state,
            self.links_info,
            self.contact_filter_info,
            has_any_filter=self.has_any_filter,
        )

    def _post_process(self, tensor: torch.Tensor, timeline: "TensorRingBuffer", *, is_measured: bool) -> torch.Tensor:
        # Saturate at max_force and zero out values below the min_force dead band. Applied after quantization (which
        # happens upstream in `_apply_hardware_imperfections`); for max_force values that are not multiples of
        # resolution this produces a non-quantized saturation value, accepted as minor drift in that edge case.
        per_sensor = tensor.reshape((tensor.shape[0], -1, 3))
        out = per_sensor.clamp(min=-self.max_force, max=self.max_force)
        out = out.masked_fill(out.abs() < self.min_force, 0.0)
        return out.reshape(tensor.shape)

    def _step_return_pipeline(self) -> None:
        self._ground_truth_return_timeline.rotate()
        _kernel_contact_force_push_return_and_delay(
            int(self._ground_truth_return_timeline.idx),
            self.sensors_state,
            self.sensors_return_state,
            self.sensors_jitter_info,
            self.sensors_delay_info,
            self.contact_force_info,
            has_delay=self.has_any_delay,
            has_jitter=self.has_any_jitter,
        )

    def _update_markers(self, i_s: int, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Arrows]:
        sensor = self._sensors[i_s]
        if not markers:
            pos = torch.zeros((self.n_envs_, 1, 3), dtype=gs.tc_float, device=gs.device)
            # The contact forces follow the configuration, the velocities and the model
            invalidated_by = {
                self.solver: (StateChange.GEOMETRY, StateChange.DYNAMICS, StateChange.MODEL),
                sensor: (StateChange.MODEL,),
            }
            markers = (
                Arrows(
                    pos,
                    torch.zeros_like(pos),
                    radius=0.006,
                    color=sensor.options.debug_color,
                    is_active=torch.ones(pos.shape[:-1], dtype=gs.tc_bool, device=gs.device),
                    invalidated_by=invalidated_by,
                ),
            )
        # The force is measured in the frame of the link
        link_quat = sensor.link.get_quat(envs_idx, relative=False)
        pos, vec = markers[0].pos, markers[0].vec
        pos[envs_idx] = sensor.link.get_pos(envs_idx, relative=False)[..., None, :]
        vec[envs_idx] = transform_by_quat(v=sensor.read(envs_idx) * sensor.options.debug_scale, quat=link_quat)[
            ..., None, :
        ]
        return markers


class ContactForceSensor(RigidSensorMixin, SimpleSensor[ContactForceSensorOptions, ContactForceSensorArray]):
    """Sensor that returns the total contact force being applied to the associated RigidLink in its local frame."""

    _anchor_entity_cls = frozenset({RigidEntity})
