from typing import TYPE_CHECKING

import torch

import quadrants as qd

import genesis as gs
from genesis.engine.entities.rigid_entity import RigidEntity
from genesis.engine.render_context import Arrows, Points, Shape
from genesis.engine.state_change import StateChange
from genesis.options.sensors import Contact as ContactSensorOptions
from genesis.options.sensors import ContactForce as ContactForceSensorOptions
from genesis.utils.geom import inv_transform_by_quat, qd_inv_transform_by_quat, transform_by_quat

from .base_sensor import (
    LinkAttachedSensorMixin,
    RigidSensorArrayMixin,
    RigidSensorMixin,
    Sensor,
    SimpleSensor,
    SimpleSensorArray,
)

if TYPE_CHECKING:
    from genesis.engine.solvers import RigidSolver
    from genesis.utils.ring_buffer import TensorRingBuffer


@qd.func
def _func_is_link_filtered(i_s: int, i_l: int, filter_links_idx: qd.types.ndarray()):
    """Whether link ``i_l`` is in the filter row of sensor ``i_s``.

    The -1 padding never matches a real (non-negative) link, so every column can be scanned unconditionally.
    """
    is_filtered = False
    for j_l_ in range(filter_links_idx.shape[-1]):
        if filter_links_idx[i_s, j_l_] == i_l:
            is_filtered = True
            break
    return is_filtered


def _drop_filtered_counterpart_contacts(
    is_a: torch.Tensor,
    is_b: torch.Tensor,
    link_a: torch.Tensor,
    link_b: torch.Tensor,
    filter_links_idx: torch.Tensor,
    filtered_sensor_idx: torch.Tensor,
) -> None:
    """Clear (in place) each per-side contact mask wherever the counterpart link is in the sensor's filter row.

    Only the sensors listed in ``filtered_sensor_idx`` are touched, so the unfiltered majority keeps the untouched
    masks. ``is_a`` / ``is_b`` are ``(B, n_sensors, n_contacts)`` bool masks; ``link_a`` / ``link_b`` are the
    ``(B, n_contacts)`` contact-participant links.
    """
    if filtered_sensor_idx.numel() == 0:
        return
    filter_rows = filter_links_idx[filtered_sensor_idx][None, :, None, :]
    is_a[:, filtered_sensor_idx, :] &= ~(link_b[:, None, :, None] == filter_rows).any(dim=-1)
    is_b[:, filtered_sensor_idx, :] &= ~(link_a[:, None, :, None] == filter_rows).any(dim=-1)


@qd.kernel(fastcache=True)
def _kernel_get_contacts_forces(
    sensors_link_idx: qd.types.ndarray(),
    filter_links_idx: qd.types.ndarray(),
    contact_forces: qd.types.ndarray(),
    contacts_link_a_idx: qd.types.ndarray(),
    contacts_link_b_idx: qd.types.ndarray(),
    links_quat: qd.types.ndarray(),
    output: qd.types.ndarray(),
):
    for i_c, i_s, i_b in qd.ndrange(contacts_link_a_idx.shape[-1], sensors_link_idx.shape[-1], output.shape[0]):
        i_la = contacts_link_a_idx[i_b, i_c]
        i_lb = contacts_link_b_idx[i_b, i_c]
        if i_la == sensors_link_idx[i_s] or i_lb == sensors_link_idx[i_s]:
            i_cache_start = i_s * 3

            quat_a = qd.Vector.zero(gs.qd_float, 4)
            quat_b = qd.Vector.zero(gs.qd_float, 4)
            for i in qd.static(range(4)):
                quat_a[i] = links_quat[i_b, i_la, i]
                quat_b[i] = links_quat[i_b, i_lb, i]

            force_vec = qd.Vector.zero(gs.qd_float, 3)
            for i in qd.static(range(3)):
                force_vec[i] = contact_forces[i_b, i_c, i]

            force_a = qd_inv_transform_by_quat(-force_vec, quat_a)
            force_b = qd_inv_transform_by_quat(force_vec, quat_b)

            # Accumulate the force on whichever side is the sensor link, dropping it when the counterpart is filtered.
            if i_la == sensors_link_idx[i_s] and not _func_is_link_filtered(i_s, i_lb, filter_links_idx):
                for i in qd.static(range(3)):
                    qd.atomic_add(output[i_b, i_cache_start + i], force_a[i])
            if i_lb == sensors_link_idx[i_s] and not _func_is_link_filtered(i_s, i_la, filter_links_idx):
                for i in qd.static(range(3)):
                    qd.atomic_add(output[i_b, i_cache_start + i], force_b[i])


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
            with gs.indices.scope(solver), gs.indices.scope(sensor.entity):
                filtered_links_idx = tuple(
                    dict.fromkeys(
                        link.idx for selector in sensor.options.filter_link_idx for link in selector.resolve()
                    )
                )
            rows.append(filtered_links_idx)
            if filtered_links_idx:
                filtered_sensors.append(i_s)

        max_cols = max((len(row) for row in rows), default=0)
        max_cols = max(max_cols, 1)
        table = torch.full((self.n_sensors, max_cols), -1, dtype=gs.tc_int, device=gs.device)
        for i_s, row in enumerate(rows):
            if row:
                table[i_s, : len(row)] = torch.tensor(row, dtype=gs.tc_int, device=gs.device)
        self.filter_links_idx = table
        self.filtered_sensor_idx = torch.tensor(filtered_sensors, dtype=gs.tc_int, device=gs.device)


class ContactSensorArray(ContactFilterArrayMixin, SimpleSensorArray[ContactSensorOptions, torch.Tensor]):
    """Array of all rigid contact sensors."""

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        self.solver: "RigidSolver" = self._sim.rigid_solver
        self.links_idx = torch.tensor([sensor.link_idx for sensor in self._sensors], dtype=gs.tc_int, device=gs.device)
        # Per-sensor bool threshold (broadcast over B); _post_process returns `tensor > thresholds`.
        self.thresholds = torch.tensor(
            [sensor.options.threshold for sensor in self._sensors], dtype=gs.tc_float, device=gs.device
        )

    def _get_return_format(self, sensor: Sensor) -> tuple[int, ...]:
        return (1,)

    def _get_cache_dtype(self) -> torch.dtype:
        return gs.tc_bool

    def _get_intermediate_dtype(self) -> torch.dtype:
        # Float kernel output; bool projection happens in `_post_process`. Shape matches `_get_return_format`.
        return gs.tc_float

    def _update_raw_data(self, raw_data: torch.Tensor) -> None:
        all_contacts = self.solver.collider.get_contacts(as_tensor=True, to_torch=True, copy=None)
        link_a, link_b = all_contacts["link_a"], all_contacts["link_b"]
        if link_a.shape[-1] == 0:
            raw_data.zero_()
            return
        if self.solver.n_envs == 0:
            link_a, link_b = link_a[None], link_b[None]

        is_contact_a = link_a[..., None, :] == self.links_idx[..., None]
        is_contact_b = link_b[..., None, :] == self.links_idx[..., None]
        _drop_filtered_counterpart_contacts(
            is_contact_a, is_contact_b, link_a, link_b, self.filter_links_idx, self.filtered_sensor_idx
        )
        # Float-valued contact count per sensor (intermediate cache is float; bool projection in `_post_process`).
        raw_data.copy_((is_contact_a | is_contact_b).sum(dim=-1).to(dtype=gs.tc_float))

    def _post_process(self, tensor: torch.Tensor, timeline: "TensorRingBuffer", *, is_measured: bool) -> torch.Tensor:
        return tensor > self.thresholds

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

        self.min_force = torch.tensor(
            [sensor.options.min_force for sensor in self._sensors], dtype=gs.tc_float, device=gs.device
        )
        self.max_force = torch.tensor(
            [sensor.options.max_force for sensor in self._sensors], dtype=gs.tc_float, device=gs.device
        )

    def _get_return_format(self, sensor: Sensor) -> tuple[int, ...]:
        return (3,)

    def _get_cache_dtype(self) -> torch.dtype:
        return gs.tc_float

    def _get_intermediate_dtype(self) -> torch.dtype:
        # Required override because `_post_process` is overridden, even though shape and dtype coincide with return. The
        # intermediate buffer must be a distinct buffer (the timeline ring is in intermediate space).
        return self._get_cache_dtype()

    def _update_raw_data(self, raw_data: torch.Tensor) -> None:
        # Note that forcing GPU sync to operate on `slice(0, max(n_contacts))` is usually faster overall.
        all_contacts = self.solver.collider.get_contacts(as_tensor=True, to_torch=True, copy=None)
        force, link_a, link_b = all_contacts["force"], all_contacts["link_a"], all_contacts["link_b"]
        if self.solver.n_envs == 0:
            force, link_a, link_b = force[None], link_a[None], link_b[None]

        # Short-circuit if no contacts
        if link_a.shape[-1] == 0:
            raw_data.zero_()
            return

        links_quat = self.solver.get_links_quat()
        if self.solver.n_envs == 0:
            links_quat = links_quat[None]

        if gs.use_zerocopy:
            # Forces are aggregated BEFORE moving them in local frame for efficiency.
            force_mask_a = link_a[:, None] == self.links_idx[None, :, None]
            force_mask_b = link_b[:, None] == self.links_idx[None, :, None]
            _drop_filtered_counterpart_contacts(
                force_mask_a, force_mask_b, link_a, link_b, self.filter_links_idx, self.filtered_sensor_idx
            )
            force_mask = force_mask_b.to(dtype=gs.tc_float) - force_mask_a.to(dtype=gs.tc_float)
            sensors_force = (force_mask[..., None] * force[:, None]).sum(dim=2)
            sensors_quat = links_quat[:, self.links_idx]
            result = inv_transform_by_quat(sensors_force, sensors_quat)  # (B, n_sensors, 3)
            raw_data.copy_(result.reshape((self.n_envs_, -1)))
        else:
            raw_data.zero_()
            _kernel_get_contacts_forces(
                self.links_idx,
                self.filter_links_idx,
                force.contiguous(),
                link_a.contiguous(),
                link_b.contiguous(),
                links_quat.contiguous(),
                raw_data,
            )

    def _post_process(self, tensor: torch.Tensor, timeline: "TensorRingBuffer", *, is_measured: bool) -> torch.Tensor:
        # Saturate at max_force and zero out values below the min_force dead band. Applied after quantization (which
        # happens upstream in `_apply_hardware_imperfections`); for max_force values that are not multiples of
        # resolution this produces a non-quantized saturation value, accepted as minor drift in that edge case.
        per_sensor = tensor.reshape((tensor.shape[0], -1, 3))
        out = per_sensor.clamp(min=-self.max_force, max=self.max_force)
        out = out.masked_fill(out.abs() < self.min_force, 0.0)
        return out.reshape(tensor.shape)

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
