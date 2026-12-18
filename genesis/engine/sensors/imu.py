from collections.abc import Iterator
from enum import IntEnum
from typing import NamedTuple

import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.render_context import Arrows, CircularArrows, Shape
from genesis.engine.solvers.rigid.data import DynState, RigidInfo
from genesis.engine.state_change import StateChange
from genesis.options.sensors import CrossCouplingAxisType, IMU as IMUOptions
from genesis.typing import IndexType
from genesis.utils.data import ENVS, ConfigItem, Data, DataItem, DataKind, ScalarItem, eoa, field, iter_data
from genesis.utils.misc import qd_from_torch, qd_to_torch

from .base_sensor import (
    SENSORS,
    FieldSpec,
    RigidSensorArrayMixin,
    RigidSensorMixin,
    Sensor,
    SensorAttachmentInfo,
    SimpleSensor,
    SimpleSensorArray,
    _StructuredTimeline,
    _uniform_or_tensor,
    func_sensor_link_motion,
    func_sensor_link_pose,
)


# The instruments of an IMU, in the order their triplets take in its measurement
class _INSTRUMENT(IntEnum):
    ACCELEROMETER = 0
    GYROSCOPE = 1
    MAGNETOMETER = 2


class IMUSample(Data):
    """Triplet of 3-vector readings of an IMU array."""

    lin_acc: qd.Tensor = field((float, 3))
    ang_vel: qd.Tensor = field((float, 3))
    mag: qd.Tensor = field((float, 3))


class IMUState(Data, kind=DataKind.DERIVED):
    """Per-step raw ground-truth readings of an IMU array."""

    ground_truth: IMUSample = field(shape=(SENSORS, ENVS))


class IMUInfo(Data, kind=DataKind.INFO):
    """Per-environment magnetic field and 3x3 cross-axis alignment matrices of an IMU array."""

    magnetic_field: qd.Tensor = field((float, 3), shape=(SENSORS, ENVS), kind=DataKind.CONSTANT)
    alignment_acc: qd.Tensor = field((float, (3, 3)), shape=(SENSORS, ENVS))
    alignment_gyro: qd.Tensor = field((float, (3, 3)), shape=(SENSORS, ENVS))
    alignment_mag: qd.Tensor = field((float, (3, 3)), shape=(SENSORS, ENVS))


@qd.kernel(fastcache=True)
def _kernel_update_imu_raw_data(
    imu_state: IMUState,
    dyn_state: DynState,
    rigid_info: RigidInfo,
    attachment_info: SensorAttachmentInfo,
    imu_info: IMUInfo,
):
    """
    Compute the raw (linear acceleration, angular velocity, magnetic field) triplet of every IMU in its own frame.

    Reading the link state directly keeps the whole per-step update to a single launch, which is what the cost of the
    sensor is made of: the arithmetic itself is negligible next to a simulation step.
    """
    for i_s, i_b in qd.ndrange(
        attachment_info.links_idx.shape[0],
        imu_state.ground_truth.lin_acc.shape[1],
        axes=qd.static(eoa(imu_state.ground_truth.lin_acc)),
    ):
        i_l = attachment_info.links_idx[i_s]
        offset_pos = attachment_info.offsets_pos[i_s, i_b]
        offset_quat = attachment_info.offsets_quat[i_s, i_b]
        mag = imu_info.magnetic_field[i_s, i_b]

        # Spatial velocity and acceleration are expressed at the root of the kinematic tree, hence the transport to the
        # link origin before converting the spatial acceleration to the classical one.
        pos, quat = func_sensor_link_pose(i_l, i_b, dyn_state.links)
        cd_vel, ang, cacc_vel, acc_ang, root_com = func_sensor_link_motion(i_l, i_b, dyn_state.links)
        cpos = pos - root_com
        vel = cd_vel + ang.cross(cpos)
        acc = cacc_vel + acc_ang.cross(cpos) + ang.cross(vel)

        # Rigid-body transport from the link origin to the measurement point: a_imu = a + alpha x r + w x (w x r). A
        # zero mounting offset contributes nothing, so this stays unconditional.
        offset_pos_world = gu.qd_transform_by_quat(offset_pos, quat)
        acc_imu = acc + acc_ang.cross(offset_pos_world) + ang.cross(ang.cross(offset_pos_world))

        # An accelerometer measures proper acceleration, so gravity is subtracted before rotating into the sensor frame
        sensor_quat = gu.qd_transform_quat_by_quat(quat, offset_quat)
        imu_state.ground_truth.lin_acc[i_s, i_b] = gu.qd_inv_transform_by_quat(
            acc_imu - rigid_info.gravity[i_b], sensor_quat
        )
        imu_state.ground_truth.ang_vel[i_s, i_b] = gu.qd_inv_transform_by_quat(ang, sensor_quat)
        imu_state.ground_truth.mag[i_s, i_b] = gu.qd_inv_transform_by_quat(mag, sensor_quat)


def _get_cross_axis_coupling_to_alignment_matrix(
    input: CrossCouplingAxisType, out: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Convert the alignment input to a matrix. Modifies in place if provided, else allocate a new matrix.
    """
    if out is None:
        out = torch.eye(3, dtype=gs.tc_float, device=gs.device)

    coupling = torch.as_tensor(input, dtype=gs.tc_float, device=gs.device)
    if coupling.shape in ((), (3,)):
        # set off-diagonal elements to the scalar value, or those of column j to the vector element j
        out.copy_(coupling.expand(3, 3))
        out.fill_diagonal_(1.0)
    elif coupling.shape == (3, 3):
        out.copy_(coupling)
    else:
        gs.raise_exception(
            f"Cross-axis coupling must be a scalar, a 3-vector or a 3x3 matrix. Got shape {tuple(coupling.shape)}."
        )
    return out


class IMUReturnType(NamedTuple):
    lin_acc: torch.Tensor
    ang_vel: torch.Tensor
    mag: torch.Tensor  # added magnetometer to complete 9-axis IMU


class IMUSensorArray(RigidSensorArrayMixin, SimpleSensorArray[IMUOptions, IMUReturnType]):
    """Array of all IMU sensors in the scene."""

    is_checkpointable: bool = True

    def _build_field_storage(self):
        self.imu_state = IMUState(sizes={"sensors": self.n_sensors, "envs": self.n_envs_})
        gt = self.imu_state.ground_truth
        return (gt.lin_acc, gt.ang_vel, gt.mag), (None, None, None), (None, None, None)

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        n_envs_ = self.n_envs_
        self.imu_info = IMUInfo(sizes={"sensors": self.n_sensors, "envs": n_envs_})
        alignment_fields = (self.imu_info.alignment_acc, self.imu_info.alignment_gyro, self.imu_info.alignment_mag)
        inst_matrices = [
            torch.stack([_get_cross_axis_coupling_to_alignment_matrix(coupling) for coupling in couplings])
            for couplings in (
                (sensor.options.acc_cross_axis_coupling for sensor in self._sensors),
                (sensor.options.gyro_cross_axis_coupling for sensor in self._sensors),
                (sensor.options.mag_cross_axis_coupling for sensor in self._sensors),
            )
        ]
        for target_field, mat in zip(alignment_fields, inst_matrices):
            mat_env = mat[:, None].expand(-1, n_envs_, -1, -1).contiguous()
            qd_from_torch(target_field, mat_env)
        eye = torch.eye(3, dtype=gs.tc_float, device=gs.device)
        self.has_any_alignment: bool = any(((mat - eye).abs() > gs.EPS).any().item() for mat in inst_matrices)

        magnetic_fields = [sensor.options.magnetic_field for sensor in self._sensors]
        magnetic_field = torch.as_tensor(magnetic_fields, dtype=gs.tc_float, device=gs.device)
        magnetic_field_env = magnetic_field[:, None].expand(-1, n_envs_, -1).contiguous()
        qd_from_torch(self.imu_info.magnetic_field, magnetic_field_env)
        if gs.use_zerocopy and gs.backend == gs.metal:
            torch.mps.synchronize()

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "imu_info")
        yield ScalarItem("has_any_alignment", DataKind.INFO, self, "has_any_alignment")

    def _get_field_specs(self, sensor: Sensor) -> IMUReturnType:
        return IMUReturnType(FieldSpec((3,)), FieldSpec((3,)), FieldSpec((3,)))

    def set_cross_axis_coupling(
        self,
        cross_axis_coupling: CrossCouplingAxisType,
        sensors_idx: IndexType | None = None,
        envs_idx: IndexType | None = None,
        *,
        instrument: _INSTRUMENT,
    ) -> None:
        rot_matrix = _get_cross_axis_coupling_to_alignment_matrix(cross_axis_coupling)
        alignment_fields = (self.imu_info.alignment_acc, self.imu_info.alignment_gyro, self.imu_info.alignment_mag)
        self._set_field(rot_matrix, alignment_fields[instrument], sensors_idx, envs_idx)
        self.has_any_alignment = True

    def _update_raw_data(self, raw_data: IMUReturnType) -> None:
        if gs.use_zerocopy and gs.backend == gs.metal:
            # Flush any prior step's Torch reads/writes on the shared zero-copy buffer before the kernel overwrites it
            torch.mps.synchronize()
        _kernel_update_imu_raw_data(
            self.imu_state,
            self.solver.dyn_state,
            self.solver.rigid_info,
            self.attachment_info,
            self.imu_info,
        )
        if not gs.use_zerocopy:
            for raw, leaf in zip(self._gt_raws, raw_data):
                leaf.copy_(qd_to_torch(raw, transpose=True))

    def _apply_transform(self, data: IMUReturnType, timeline: _StructuredTimeline, *, is_measured: bool) -> None:
        # Apply alignment rotation to each (lin_acc, ang_vel, mag) field in place. Branch-symmetric stateless transform:
        # `timeline` and `is_measured` are received for API uniformity but not read.
        if not self.has_any_alignment:
            return
        alignment_fields = (self.imu_info.alignment_acc, self.imu_info.alignment_gyro, self.imu_info.alignment_mag)
        for target_field, leaf in zip(alignment_fields, data):
            alignment_rot = qd_to_torch(target_field, transpose=True)
            leaf.copy_(torch.matmul(alignment_rot, leaf.unsqueeze(-1)).squeeze(-1))

    def _update_markers(
        self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None
    ) -> tuple[Arrows | CircularArrows, ...]:
        debug_idx = self._debug_sensors_idx
        n_debug = len(debug_idx)
        if not markers:
            # One arrow per reading (circular for angular velocity), each following what the reading depends on: the
            # acceleration the configuration, the velocities and the model, the angular velocity the configuration and
            # the velocities, and the magnetic field the configuration alone.
            solver = self.solver
            attached = [
                (local_i, self._sensors[i_s].link_idx)
                for local_i, i_s in enumerate(debug_idx)
                if self._sensors[i_s].link is not None
            ]
            self._debug_attached_local_idx = [local_i for local_i, _ in attached]
            self._debug_attached_links_idx = (
                torch.tensor([link_idx for _, link_idx in attached], dtype=gs.tc_int, device=gs.device)
                if attached
                else None
            )
            self._debug_scales = torch.tensor(
                [
                    [self._sensors[i_s].options.debug_acc_scale for i_s in debug_idx],
                    [self._sensors[i_s].options.debug_gyro_scale for i_s in debug_idx],
                    [self._sensors[i_s].options.debug_mag_scale for i_s in debug_idx],
                ],
                dtype=gs.tc_float,
                device=gs.device,
            )[..., None]
            acc_color = _uniform_or_tensor([self._sensors[i_s].options.debug_acc_color for i_s in debug_idx])
            gyro_color = _uniform_or_tensor([self._sensors[i_s].options.debug_gyro_color for i_s in debug_idx])
            mag_color = _uniform_or_tensor([self._sensors[i_s].options.debug_mag_color for i_s in debug_idx])

            pos_init = torch.zeros((self.n_envs_, n_debug, 3), dtype=gs.tc_float, device=gs.device)
            is_active_init = torch.ones((self.n_envs_, n_debug), dtype=gs.tc_bool, device=gs.device)
            markers = (
                Arrows(
                    pos_init,
                    pos_init.clone(),
                    0.006,
                    acc_color,
                    is_active_init,
                    invalidated_by={
                        solver: (StateChange.GEOMETRY, StateChange.DYNAMICS, StateChange.MODEL),
                        self: (StateChange.MODEL,),
                    },
                ),
                CircularArrows(
                    pos_init.clone(),
                    pos_init.clone(),
                    0.006,
                    gyro_color,
                    is_active_init.clone(),
                    invalidated_by={
                        solver: (StateChange.GEOMETRY, StateChange.DYNAMICS),
                        self: (StateChange.MODEL,),
                    },
                ),
                Arrows(
                    pos_init.clone(),
                    pos_init.clone(),
                    0.005,
                    mag_color,
                    is_active_init.clone(),
                    invalidated_by={solver: (StateChange.GEOMETRY,), self: (StateChange.MODEL,)},
                ),
            )

        envs_shape = () if envs_idx is None else (len(envs_idx),)
        links_pos = torch.zeros((*envs_shape, n_debug, 3), dtype=gs.tc_float, device=gs.device)
        links_quat = torch.zeros((*envs_shape, n_debug, 4), dtype=gs.tc_float, device=gs.device)
        links_quat[..., 0] = 1.0
        if self._debug_attached_links_idx is not None:
            attached_pos = self.solver.get_links_pos(self._debug_attached_links_idx, envs_idx, relative=False)
            attached_quat = self.solver.get_links_quat(self._debug_attached_links_idx, envs_idx, relative=False)
            if len(self._debug_attached_local_idx) == n_debug:
                links_pos, links_quat = attached_pos, attached_quat
            else:
                links_pos[..., self._debug_attached_local_idx, :] = attached_pos
                links_quat[..., self._debug_attached_local_idx, :] = attached_quat

        row_idx = 0 if self.n_envs == 0 else (slice(None) if envs_idx is None else envs_idx)
        offset_pos = qd_to_torch(self.attachment_info.offsets_pos, transpose=True)[row_idx][..., debug_idx, :]
        offset_quat = qd_to_torch(self.attachment_info.offsets_quat, transpose=True)[row_idx][..., debug_idx, :]
        pos = links_pos + gu.transform_by_quat(offset_pos, links_quat)
        sensor_quat = gu.transform_quat_by_quat(offset_quat, links_quat)

        data = self.read(debug_idx, envs_idx, copy=None)
        fields = (data.lin_acc, data.ang_vel, data.mag)
        if fields[0].ndim > pos.ndim:
            fields = tuple(f[..., 0, :, :] for f in fields)
        env_sel = slice(None) if envs_idx is None else envs_idx
        for i_m, (marker, reading) in enumerate(zip(markers, fields)):
            arrows_pos, arrows_vec = marker.pos, marker.vec
            arrows_pos[env_sel] = pos
            arrows_vec[env_sel] = gu.transform_by_quat(reading * self._debug_scales[i_m], sensor_quat)
        return markers


class IMUSensor(RigidSensorMixin, SimpleSensor[IMUOptions, IMUSensorArray]):
    """Handle of an IMU sensor."""

    @gs.assert_built
    def set_acc_cross_axis_coupling(
        self, cross_axis_coupling: CrossCouplingAxisType, envs_idx: IndexType | None = None
    ) -> None:
        self._array.set_cross_axis_coupling(
            cross_axis_coupling, self._idx_local, envs_idx, instrument=_INSTRUMENT.ACCELEROMETER
        )

    @gs.assert_built
    def set_gyro_cross_axis_coupling(
        self, cross_axis_coupling: CrossCouplingAxisType, envs_idx: IndexType | None = None
    ) -> None:
        self._array.set_cross_axis_coupling(
            cross_axis_coupling, self._idx_local, envs_idx, instrument=_INSTRUMENT.GYROSCOPE
        )

    @gs.assert_built
    def set_mag_cross_axis_coupling(
        self, cross_axis_coupling: CrossCouplingAxisType, envs_idx: IndexType | None = None
    ) -> None:
        self._array.set_cross_axis_coupling(
            cross_axis_coupling, self._idx_local, envs_idx, instrument=_INSTRUMENT.MAGNETOMETER
        )
