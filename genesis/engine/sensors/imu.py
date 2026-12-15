from collections.abc import Iterator
from enum import IntEnum
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.render_context import Arrows, CircularArrows, Shape
from genesis.engine.solvers.rigid.data import DynState, RigidInfo
from genesis.engine.state_change import StateChange
from genesis.options.sensors import IMU as IMUOptions, CrossCouplingAxisType
from genesis.typing import IndexType
from genesis.utils.data import ENVS, ConfigItem, Data, DataItem, DataKind, Size, field, iter_data
from genesis.utils.misc import qd_to_torch

from .base_sensor import (
    SENSORS,
    RigidSensorArrayMixin,
    RigidSensorMixin,
    Sensor,
    SensorsLinksInfo,
    SensorsState,
    SimpleSensor,
    SimpleSensorArray,
    func_sensor_link_motion,
    func_sensor_link_pose,
)

if TYPE_CHECKING:
    from genesis.engine.states import SolverCheckpoint
    from genesis.utils.ring_buffer import TensorRingBuffer


# The instruments of an IMU, in the order their triplets take in its measurement
class _Instrument(IntEnum):
    ACCELEROMETER = 0
    GYROSCOPE = 1
    MAGNETOMETER = 2


IMU_INSTRUMENTS = Size("imu_instruments")


class IMUInfo(Data, kind=DataKind.INFO):
    """Per-sensor ambient magnetic field and per-instrument alignment rotation matrices."""

    magnetic_field: qd.Tensor = field((float, 3), shape=(SENSORS,), kind=DataKind.CONSTANT)
    alignment_rot_matrix: qd.Tensor = field((float, (3, 3)), shape=(IMU_INSTRUMENTS, ENVS))


@qd.kernel(fastcache=True)
def _kernel_update_imu_raw_data(
    i_slot: int,
    dyn_state: DynState,
    sensors_state: SensorsState,
    rigid_info: RigidInfo,
    links_info: SensorsLinksInfo,
    imu_info: IMUInfo,
    has_alignment: qd.template(),
):
    """
    Compute the (linear acceleration, angular velocity, magnetic field) triplet of every IMU in its own frame, apply
    optional cross-axis alignment rotation, and write both intermediate timeline slots in one coalesced launch.
    """
    n_sensors = links_info.links_idx.shape[0]
    B = sensors_state.ground_truth_timeline.shape[2]
    for i_s, i_b in qd.ndrange(n_sensors, B):
        i_l = links_info.links_idx[i_s]
        offset_pos = links_info.offsets_pos[i_s, i_b]
        offset_quat = links_info.offsets_quat[i_s, i_b]
        mag = imu_info.magnetic_field[i_s]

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

        if qd.static(has_alignment):
            i_inst = i_s * 3
            local_acc = imu_info.alignment_rot_matrix[i_inst, i_b] @ local_acc
            local_ang = imu_info.alignment_rot_matrix[i_inst + 1, i_b] @ local_ang
            local_mag = imu_info.alignment_rot_matrix[i_inst + 2, i_b] @ local_mag

        # Timeline layout: (depth, n_imus * 9, B), one contiguous (acc, ang, mag) triplet per sensor
        i_cache_start = i_s * 9
        for i in qd.static(range(3)):
            sensors_state.ground_truth_timeline[i_slot, i_cache_start + i, i_b] = local_acc[i]
            sensors_state.ground_truth_timeline[i_slot, i_cache_start + 3 + i, i_b] = local_ang[i]
            sensors_state.ground_truth_timeline[i_slot, i_cache_start + 6 + i, i_b] = local_mag[i]
            sensors_state.measured_timeline[i_slot, i_cache_start + i, i_b] = local_acc[i]
            sensors_state.measured_timeline[i_slot, i_cache_start + 3 + i, i_b] = local_ang[i]
            sensors_state.measured_timeline[i_slot, i_cache_start + 6 + i, i_b] = local_mag[i]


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
        matrices = [
            _get_cross_axis_coupling_to_alignment_matrix(coupling)
            for sensor in self._sensors
            for coupling in (
                sensor.options.acc_cross_axis_coupling,
                sensor.options.gyro_cross_axis_coupling,
                sensor.options.mag_cross_axis_coupling,
            )
        ]
        alignment_rot_matrix = torch.stack(matrices)
        # Python flag gating the alignment without a GPU sync, latched True by set_cross_axis_coupling
        identity = torch.eye(3, dtype=gs.tc_float, device=gs.device)
        self.has_any_alignment = bool(((alignment_rot_matrix - identity).abs() > gs.EPS).any().item())

        magnetic_fields = [sensor.options.magnetic_field for sensor in self._sensors]
        self.imu_info = IMUInfo(
            sizes={"sensors": self.n_sensors, "imu_instruments": 3 * self.n_sensors, "envs": n_envs_}
        )
        self.imu_info.magnetic_field.from_numpy(np.array(magnetic_fields, dtype=gs.np_float))
        self.alignment_rot_matrix = qd_to_torch(self.imu_info.alignment_rot_matrix, transpose=True, copy=False)
        self.alignment_rot_matrix[:] = alignment_rot_matrix
        if gs.backend == gs.metal:
            torch.mps.synchronize()

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "imu_info")

    def load_checkpoint(
        self,
        checkpoint: "SolverCheckpoint",
        *,
        boundary_only: bool = False,
        envs_idx: IndexType | None = None,
    ) -> list[DataItem]:
        items = super().load_checkpoint(checkpoint, boundary_only=boundary_only, envs_idx=envs_idx)
        if DataKind.INFO in checkpoint.kinds:
            identity = torch.eye(3, dtype=gs.tc_float, device=gs.device)
            self.has_any_alignment = bool(((self.alignment_rot_matrix - identity).abs() > gs.EPS).any().item())
        return items

    def _get_return_format(self, sensor: Sensor) -> tuple[tuple[int, ...], ...]:
        return ((3,), (3,), (3,))

    def _get_cache_dtype(self) -> torch.dtype:
        return gs.tc_float

    def set_cross_axis_coupling(
        self,
        i_s: int,
        instrument: _Instrument,
        cross_axis_coupling: CrossCouplingAxisType,
        envs_idx: IndexType | None = None,
    ) -> None:
        rot_matrix = _get_cross_axis_coupling_to_alignment_matrix(cross_axis_coupling)
        self._set_field(i_s, rot_matrix, self.alignment_rot_matrix, i_s * 3 + instrument, envs_idx)
        self.has_any_alignment = True

    def _update_current_timestep_data(self, ground_truth_slot_0: torch.Tensor, measured_slot_0: torch.Tensor) -> None:
        _kernel_update_imu_raw_data(
            int(self._measured_timeline.idx),
            self.solver.dyn_state,
            self.sensors_state,
            self.solver.rigid_info,
            self.links_info,
            self.imu_info,
            has_alignment=self.has_any_alignment,
        )

    def _update_markers(
        self, i_s: int, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None
    ) -> tuple[Arrows | CircularArrows, ...]:
        sensor = self._sensors[i_s]
        options = sensor.options
        if not markers:
            # One arrow per reading (circular for angular velocity), each following what the reading depends on: the
            # acceleration the configuration, the velocities and the model, the angular velocity the configuration and
            # the velocities, and the magnetic field the configuration alone.
            solver = self.solver
            pos_init = torch.zeros((self.n_envs_, 1, 3), dtype=gs.tc_float, device=gs.device)
            is_active_init = torch.ones((self.n_envs_, 1), dtype=gs.tc_bool, device=gs.device)
            markers = (
                Arrows(
                    pos_init,
                    pos_init.clone(),
                    0.006,
                    options.debug_acc_color,
                    is_active_init,
                    invalidated_by={
                        solver: (StateChange.GEOMETRY, StateChange.DYNAMICS, StateChange.MODEL),
                        sensor: (StateChange.MODEL,),
                    },
                ),
                CircularArrows(
                    pos_init.clone(),
                    pos_init.clone(),
                    0.006,
                    options.debug_gyro_color,
                    is_active_init.clone(),
                    invalidated_by={
                        solver: (StateChange.GEOMETRY, StateChange.DYNAMICS),
                        sensor: (StateChange.MODEL,),
                    },
                ),
                Arrows(
                    pos_init.clone(),
                    pos_init.clone(),
                    0.005,
                    options.debug_mag_color,
                    is_active_init.clone(),
                    invalidated_by={solver: (StateChange.GEOMETRY,), sensor: (StateChange.MODEL,)},
                ),
            )
        link = sensor.link
        if link is None:
            envs_shape = (len(envs_idx),) if envs_idx is not None else ((self.n_envs,) if self.n_envs > 0 else ())
            link_pos = torch.zeros((*envs_shape, 3), dtype=gs.tc_float, device=gs.device)
            link_quat = torch.zeros((*envs_shape, 4), dtype=gs.tc_float, device=gs.device)
            link_quat[..., 0] = 1.0
        else:
            link_pos = link.get_pos(envs_idx, relative=False)
            link_quat = link.get_quat(envs_idx, relative=False)
        row_idx = 0 if self.n_envs == 0 else envs_idx
        offset_pos = self.offsets_pos[row_idx, i_s]
        offset_quat = self.offsets_quat[row_idx, i_s]
        pos = link_pos + gu.transform_by_quat(offset_pos, link_quat)

        data = sensor.read(envs_idx)
        vecs = torch.stack(
            (
                data.lin_acc * options.debug_acc_scale,
                data.ang_vel * options.debug_gyro_scale,
                data.mag * options.debug_mag_scale,
            ),
            dim=-2,
        )
        # The readings are stated in the frame of the sensor
        sensor_quat = gu.transform_quat_by_quat(offset_quat, link_quat)
        vecs_world = gu.transform_by_quat(vecs, sensor_quat[..., None, :])
        for i_m, marker in enumerate(markers):
            arrows_pos, arrows_vec = marker.pos, marker.vec
            arrows_pos[envs_idx] = pos[..., None, :]
            arrows_vec[envs_idx] = vecs_world[..., i_m : i_m + 1, :]
        return markers


class IMUSensor(RigidSensorMixin, SimpleSensor[IMUOptions, IMUSensorArray]):
    """Handle of an IMU sensor."""

    @gs.assert_built
    def set_acc_cross_axis_coupling(
        self, cross_axis_coupling: CrossCouplingAxisType, envs_idx: IndexType | None = None
    ) -> None:
        self._array.set_cross_axis_coupling(self._idx, _Instrument.ACCELEROMETER, cross_axis_coupling, envs_idx)

    @gs.assert_built
    def set_gyro_cross_axis_coupling(
        self, cross_axis_coupling: CrossCouplingAxisType, envs_idx: IndexType | None = None
    ) -> None:
        self._array.set_cross_axis_coupling(self._idx, _Instrument.GYROSCOPE, cross_axis_coupling, envs_idx)

    @gs.assert_built
    def set_mag_cross_axis_coupling(
        self, cross_axis_coupling: CrossCouplingAxisType, envs_idx: IndexType | None = None
    ) -> None:
        self._array.set_cross_axis_coupling(self._idx, _Instrument.MAGNETOMETER, cross_axis_coupling, envs_idx)
