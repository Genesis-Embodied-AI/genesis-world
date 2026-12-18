from enum import IntEnum
from typing import NamedTuple

import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.render_context import Arrows, CircularArrows, Shape
from genesis.engine.solvers.rigid.data import DynState, RigidInfo
from genesis.engine.state_change import StateChange
from genesis.options.sensors import IMU as IMUOptions, CrossCouplingAxisType
from genesis.typing import IndexType

from .base_sensor import (
    FieldSpec,
    RigidSensorArrayMixin,
    RigidSensorMixin,
    Sensor,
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


@qd.kernel(fastcache=True)
def _kernel_update_imu_raw_data(
    sensors_link_idx: qd.types.ndarray(),
    offsets_pos: qd.types.ndarray(),
    offsets_quat: qd.types.ndarray(),
    magnetic_field_vector: qd.types.ndarray(),
    out_acc: qd.types.ndarray(),
    out_gyro: qd.types.ndarray(),
    out_mag: qd.types.ndarray(),
    dyn_state: DynState,
    rigid_info: RigidInfo,
):
    """
    Compute the raw (linear acceleration, angular velocity, magnetic field) triplet of every IMU in its own frame.

    Reading the link state directly keeps the whole per-step update to a single launch, which is what the cost of the
    sensor is made of: the arithmetic itself is negligible next to a simulation step.
    """
    for i_s, i_b in qd.ndrange(sensors_link_idx.shape[0], out_acc.shape[1]):
        i_l = sensors_link_idx[i_s]

        offset_pos = qd.Vector.zero(gs.qd_float, 3)
        mag = qd.Vector.zero(gs.qd_float, 3)
        for i in qd.static(range(3)):
            offset_pos[i] = offsets_pos[i_b, i_s, i]
            mag[i] = magnetic_field_vector[i_b, i_s, i]
        offset_quat = qd.Vector.zero(gs.qd_float, 4)
        for i in qd.static(range(4)):
            offset_quat[i] = offsets_quat[i_b, i_s, i]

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
        local_acc = gu.qd_inv_transform_by_quat(acc_imu - rigid_info.gravity[i_b], sensor_quat)
        local_ang = gu.qd_inv_transform_by_quat(ang, sensor_quat)
        local_mag = gu.qd_inv_transform_by_quat(mag, sensor_quat)

        for i in qd.static(range(3)):
            out_acc[i_s, i_b, i] = local_acc[i]
            out_gyro[i_s, i_b, i] = local_ang[i]
            out_mag[i_s, i_b, i] = local_mag[i]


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

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        n_envs_ = self.n_envs_
        inst_matrices = [
            torch.stack([_get_cross_axis_coupling_to_alignment_matrix(coupling) for coupling in couplings])
            for couplings in (
                (sensor.options.acc_cross_axis_coupling for sensor in self._sensors),
                (sensor.options.gyro_cross_axis_coupling for sensor in self._sensors),
                (sensor.options.mag_cross_axis_coupling for sensor in self._sensors),
            )
        ]
        # Shape: (n_envs_, 3, n_sensors, 3, 3), indexed by (env, instrument, sensor)
        self.alignment_rot_matrix = torch.stack([torch.stack(inst_matrices)] * n_envs_)
        eye = torch.eye(3, dtype=gs.tc_float, device=gs.device)
        self.has_any_alignment: bool = any(not torch.allclose(mat, eye, atol=gs.EPS) for mat in inst_matrices)

        magnetic_fields = [sensor.options.magnetic_field for sensor in self._sensors]
        self.magnetic_field_vector = torch.stack(
            [torch.as_tensor(magnetic_fields, dtype=gs.tc_float, device=gs.device)] * n_envs_
        )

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
        self._set_field(rot_matrix, self.alignment_rot_matrix[:, instrument], sensors_idx, envs_idx)
        self.has_any_alignment = True

    def _update_raw_data(self, raw_data: IMUReturnType) -> None:
        _kernel_update_imu_raw_data(
            self.links_idx,
            self.offsets_pos,
            self.offsets_quat,
            self.magnetic_field_vector,
            raw_data.lin_acc.transpose(0, 1),
            raw_data.ang_vel.transpose(0, 1),
            raw_data.mag.transpose(0, 1),
            self.solver.dyn_state,
            self.solver.rigid_info,
        )

    def _apply_transform(self, data: IMUReturnType, timeline: _StructuredTimeline, *, is_measured: bool) -> None:
        # Apply alignment rotation to each (lin_acc, ang_vel, mag) field in place. Branch-symmetric stateless transform:
        # `timeline` and `is_measured` are received for API uniformity but not read.
        if not self.has_any_alignment:
            return
        for i_inst, leaf in enumerate(data):
            leaf.copy_(torch.matmul(self.alignment_rot_matrix[:, i_inst], leaf.unsqueeze(-1)).squeeze(-1))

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
        offset_pos = self.offsets_pos[row_idx][..., debug_idx, :]
        offset_quat = self.offsets_quat[row_idx][..., debug_idx, :]
        pos = links_pos + gu.transform_by_quat(offset_pos, links_quat)
        sensor_quat = gu.transform_quat_by_quat(offset_quat, links_quat)

        data = self.read(debug_idx, envs_idx, copy=None)
        fields = (data.lin_acc, data.ang_vel, data.mag)
        if fields[0].ndim > pos.ndim:
            fields = tuple(f[..., 0, :, :] for f in fields)
        env_sel = slice(None) if envs_idx is None else envs_idx
        for i_m, (marker, field) in enumerate(zip(markers, fields)):
            arrows_pos, arrows_vec = marker.pos, marker.vec
            arrows_pos[env_sel] = pos
            arrows_vec[env_sel] = gu.transform_by_quat(field * self._debug_scales[i_m], sensor_quat)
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
