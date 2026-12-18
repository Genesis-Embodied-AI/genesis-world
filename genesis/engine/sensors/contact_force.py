from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import torch

import quadrants as qd

import genesis as gs
from genesis.engine.entities.rigid_entity import RigidEntity
from genesis.engine.render_context import Arrows, Points, Shape
from genesis.engine.state_change import StateChange
from genesis.options.sensors import Contact as ContactSensorOptions, ContactForce as ContactForceSensorOptions
from genesis.utils.data import ENVS, ConfigItem, Data, DataItem, DataKind, Size, eoa, field, iter_data
from genesis.utils.geom import inv_transform_by_quat, qd_inv_transform_by_quat, transform_by_quat
from genesis.utils.misc import qd_to_torch

from .base_sensor import (
    SENSORS,
    FieldSpec,
    LinkAttachedSensorMixin,
    RigidSensorArrayMixin,
    RigidSensorMixin,
    Sensor,
    SensorAttachmentInfo,
    SimpleSensor,
    SimpleSensorArray,
    _resolve_link_selectors,
    _uniform_or_tensor,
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


class ContactForceState(Data, kind=DataKind.DERIVED):
    """Per-step raw ground-truth local contact forces of a contact force sensor array."""

    force: qd.Tensor = field((float, 3), shape=(SENSORS, ENVS))


@qd.kernel(fastcache=True)
def _kernel_get_contacts_forces(
    contacts_link_a_idx: qd.types.ndarray(),
    contacts_link_b_idx: qd.types.ndarray(),
    contact_forces: qd.types.ndarray(),
    links_quat: qd.types.ndarray(),
    contact_force_state: ContactForceState,
    attachment_info: SensorAttachmentInfo,
    filter_info: ContactFilterInfo,
):
    B = contact_force_state.force.shape[1]
    for i_s, i_b in qd.ndrange(attachment_info.links_idx.shape[0], B, axes=qd.static(eoa(contact_force_state.force))):
        contact_force_state.force[i_s, i_b] = qd.Vector.zero(gs.qd_float, 3)

    for i_c, i_s, i_b in qd.ndrange(contacts_link_a_idx.shape[-1], attachment_info.links_idx.shape[0], B):
        i_la = contacts_link_a_idx[i_b, i_c]
        i_lb = contacts_link_b_idx[i_b, i_c]
        i_l = attachment_info.links_idx[i_s]
        if i_la == i_l or i_lb == i_l:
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
            if i_la == i_l and not _func_is_link_filtered(i_s, i_lb, filter_info):
                qd.atomic_add(contact_force_state.force[i_s, i_b], force_a)
            if i_lb == i_l and not _func_is_link_filtered(i_s, i_la, filter_info):
                qd.atomic_add(contact_force_state.force[i_s, i_b], force_b)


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
        self.filter_links_idx = qd_to_torch(self.filter_info.filter_links_idx, copy=None)
        self.filtered_sensor_idx = torch.tensor(filtered_sensors, dtype=gs.tc_int, device=gs.device)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "filter_info")


class ContactSensorArray(ContactFilterArrayMixin, SimpleSensorArray[ContactSensorOptions, torch.Tensor]):
    """Array of all rigid contact sensors."""

    is_checkpointable: bool = True

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        self.solver: "RigidSolver" = self._sim.rigid_solver
        self.links_idx = torch.tensor([sensor.link_idx for sensor in self._sensors], dtype=gs.tc_int, device=gs.device)
        # Per-sensor bool threshold (broadcast over B); _post_process returns `tensor > thresholds`.
        self.thresholds = torch.tensor(
            [sensor.options.threshold for sensor in self._sensors], dtype=gs.tc_float, device=gs.device
        )

    def _get_field_specs(self, sensor: Sensor) -> FieldSpec:
        return FieldSpec((1,), gs.tc_bool)

    def _get_intermediate_specs(self, sensor: Sensor) -> FieldSpec:
        # Float contact counts flow through the pipeline; bool thresholding happens in `_post_process`.
        return FieldSpec((1,), gs.tc_float)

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
        raw_data.copy_((is_contact_a | is_contact_b).sum(dim=-1, keepdim=True).to(dtype=gs.tc_float))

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
        if gs.use_zerocopy:
            self.contact_force_state = None
            return None
        self.contact_force_state = ContactForceState(sizes={"sensors": self.n_sensors, "envs": self.n_envs_})
        return (self.contact_force_state.force,), (None,), (None,)

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        self.min_force = torch.tensor(
            [sensor.options.min_force for sensor in self._sensors], dtype=gs.tc_float, device=gs.device
        )
        self.max_force = torch.tensor(
            [sensor.options.max_force for sensor in self._sensors], dtype=gs.tc_float, device=gs.device
        )

    def _get_field_specs(self, sensor: Sensor) -> FieldSpec:
        return FieldSpec((3,))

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

        links_quat = self.solver.get_links_quat(copy=None)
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
            raw_data.copy_(inv_transform_by_quat(sensors_force, sensors_quat))
        else:
            _kernel_get_contacts_forces(
                link_a.contiguous(),
                link_b.contiguous(),
                force.contiguous(),
                links_quat.contiguous(),
                self.contact_force_state,
                self.attachment_info,
                self.filter_info,
            )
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
