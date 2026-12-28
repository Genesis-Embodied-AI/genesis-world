from collections.abc import Iterator
from enum import IntEnum
from typing import NamedTuple

import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.render_context import Arrows, CircularArrows, Shape
from genesis.engine.solvers.rigid.data import DynState, RigidData, RigidInfo
from genesis.engine.state_change import StateChange
from genesis.options.sensors import CrossCouplingAxisType, IMU as IMUOptions
from genesis.typing import IndexType
from genesis.utils.data import ENVS, ConfigItem, Data, DataItem, DataKind, ScalarItem, eoa, field, iter_data, opt_in
from genesis.utils.misc import qd_from_torch, qd_to_torch

from .base_sensor import (
    SENSORS,
    FieldSpec,
    OffsettableSensorArrayMixin,
    OffsettableSensorMixin,
    RigidSensorArrayMixin,
    RigidSensorMixin,
    Sensor,
    SensorAttachmentInfo,
    SensorDelayInfo,
    SensorStepCounters,
    SimpleSensor,
    SimpleSensorArray,
    Vec3FieldPipelineState,
    Vec3ImperfectionData,
    sanitize_sensor_value,
    _StructuredTimeline,
    _uniform_or_tensor,
    _view_3d_contiguous,
    func_advance_step_counters,
    func_finalize_float_field,
    func_sensor_link_pose,
    func_sensor_link_vel,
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


@qd.func
def _func_update_imu_raw_data(
    imu_state: IMUState,
    dyn_state: DynState,
    rigid_info: RigidInfo,
    attachment_info: SensorAttachmentInfo,
    imu_info: IMUInfo,
    has_align: qd.template(),
):
    """Compute the raw (and optionally alignment-rotated) IMU triplet of every sensor in its own frame."""
    for i_s, i_b in qd.ndrange(
        attachment_info.links_idx.shape[0],
        imu_state.ground_truth.lin_acc.shape[1],
        axes=qd.static(eoa(imu_state.ground_truth.lin_acc)),
    ):
        i_l = attachment_info.links_idx[i_s]
        offset_pos = attachment_info.offsets_pos[i_s, i_b]
        offset_quat = attachment_info.offsets_quat[i_s, i_b]
        mag = imu_info.magnetic_field[i_s, i_b]

        pos, quat = func_sensor_link_pose(i_l, i_b, dyn_state.links)
        _, ang = func_sensor_link_vel(i_l, i_b, pos, dyn_state.links)

        # The accelerometer works in the link frame at the instant of the acceleration, the start of the last substep.
        # Rotating it by the orientation the substep ends with would tilt the measured acceleration by the rotation of
        # the link over the substep (see acc_lin in rigid/data.py).
        acc = qd.Vector.zero(gs.qd_float, 3)
        acc_ang = qd.Vector.zero(gs.qd_float, 3)
        acc_quat = qd.Vector([1.0, 0.0, 0.0, 0.0], dt=gs.qd_float)
        acc_ang_vel = qd.Vector.zero(gs.qd_float, 3)
        if i_l >= 0:
            acc = dyn_state.links.acc_lin[i_l, i_b]
            acc_ang = dyn_state.links.cacc_ang[i_l, i_b]
            acc_quat = dyn_state.links.acc_quat[i_l, i_b]
            acc_ang_vel = dyn_state.links.acc_cd_ang[i_l, i_b]

        # Rigid-body transport from the link origin to the measurement point: a_imu = a + alpha x r + w x (w x r). A
        # zero mounting offset contributes nothing, so this stays unconditional.
        offset_pos_world = gu.qd_transform_by_quat(offset_pos, acc_quat)
        acc_imu = acc + acc_ang.cross(offset_pos_world) + acc_ang_vel.cross(acc_ang_vel.cross(offset_pos_world))

        # An accelerometer measures proper acceleration, so gravity is subtracted before rotating into the sensor frame
        acc_sensor_quat = gu.qd_transform_quat_by_quat(offset_quat, acc_quat)
        lin_acc_s = gu.qd_inv_transform_by_quat(acc_imu - rigid_info.gravity[i_b], acc_sensor_quat)
        sensor_quat = gu.qd_transform_quat_by_quat(offset_quat, quat)
        ang_vel_s = gu.qd_inv_transform_by_quat(ang, sensor_quat)
        mag_s = gu.qd_inv_transform_by_quat(mag, sensor_quat)
        if qd.static(has_align):
            lin_acc_s = imu_info.alignment_acc[i_s, i_b] @ lin_acc_s
            ang_vel_s = imu_info.alignment_gyro[i_s, i_b] @ ang_vel_s
            mag_s = imu_info.alignment_mag[i_s, i_b] @ mag_s
        imu_state.ground_truth.lin_acc[i_s, i_b] = lin_acc_s
        imu_state.ground_truth.ang_vel[i_s, i_b] = ang_vel_s
        imu_state.ground_truth.mag[i_s, i_b] = mag_s


@qd.kernel(fastcache=True)
def _kernel_update_imu_raw_data(
    imu_state: IMUState,
    dyn_state: DynState,
    rigid_info: RigidInfo,
    attachment_info: SensorAttachmentInfo,
    imu_info: IMUInfo,
):
    """Compute the raw (linear acceleration, angular velocity, magnetic field) triplet of every IMU in its own frame."""
    _func_update_imu_raw_data(imu_state, dyn_state, rigid_info, attachment_info, imu_info, has_align=False)


@qd.kernel(graph=True, fastcache=True)
def _kernel_imu_step_graph(
    rng_seed: int,
    tl_depth: int,
    ret_depth: int,
    imu_state: IMUState,
    acc_pipe: Vec3FieldPipelineState,
    gyro_pipe: Vec3FieldPipelineState,
    mag_pipe: Vec3FieldPipelineState,
    acc_imp: Vec3ImperfectionData,
    gyro_imp: Vec3ImperfectionData,
    mag_imp: Vec3ImperfectionData,
    counters: SensorStepCounters,
    dyn_state: DynState,
    rigid_info: RigidInfo,
    attachment_info: SensorAttachmentInfo,
    imu_info: IMUInfo,
    delay_info: SensorDelayInfo,
    eps: float,
    has_align: qd.template(),
    has_rw: qd.template(),
    has_noise: qd.template(),
    has_bias: qd.template(),
    has_res: qd.template(),
    has_ret_ring: qd.template(),
    has_delay: qd.template(),
    has_jitter: qd.template(),
):
    """Run the full IMU step (kinematics, alignment, readout imperfections, rings, and delay) as one compute graph."""
    func_advance_step_counters(counters, tl_depth, ret_depth, has_ret_ring=has_ret_ring)
    _func_update_imu_raw_data(imu_state, dyn_state, rigid_info, attachment_info, imu_info, has_align=has_align)
    func_finalize_float_field(
        0,
        rng_seed,
        imu_state.ground_truth.lin_acc,
        acc_pipe.gt_tl,
        acc_pipe.m_tl,
        acc_pipe,
        acc_imp,
        counters,
        delay_info,
        eps=eps,
        copy_from_gt=True,
        has_rw=has_rw,
        has_noise=has_noise,
        has_bias=has_bias,
        has_res=has_res,
        has_ret_ring=has_ret_ring,
        is_uniform=True,
        has_delay=has_delay,
        has_jitter=has_jitter,
    )
    func_finalize_float_field(
        1,
        rng_seed,
        imu_state.ground_truth.ang_vel,
        gyro_pipe.gt_tl,
        gyro_pipe.m_tl,
        gyro_pipe,
        gyro_imp,
        counters,
        delay_info,
        eps=eps,
        copy_from_gt=True,
        has_rw=has_rw,
        has_noise=has_noise,
        has_bias=has_bias,
        has_res=has_res,
        has_ret_ring=has_ret_ring,
        is_uniform=True,
        has_delay=has_delay,
        has_jitter=has_jitter,
    )
    func_finalize_float_field(
        2,
        rng_seed,
        imu_state.ground_truth.mag,
        mag_pipe.gt_tl,
        mag_pipe.m_tl,
        mag_pipe,
        mag_imp,
        counters,
        delay_info,
        eps=eps,
        copy_from_gt=True,
        has_rw=has_rw,
        has_noise=has_noise,
        has_bias=has_bias,
        has_res=has_res,
        has_ret_ring=has_ret_ring,
        is_uniform=True,
        has_delay=has_delay,
        has_jitter=has_jitter,
    )


@qd.kernel(fastcache=True)
def _kernel_imu_apply_alignment(
    lin_acc: qd.types.ndarray(ndim=3),
    ang_vel: qd.types.ndarray(ndim=3),
    mag: qd.types.ndarray(ndim=3),
    imu_info: IMUInfo,
    is_env_first: qd.template(),
):
    """Apply per-instrument 3x3 alignment rotations in place across all IMU sensors and environments."""
    for i_0, i_1 in qd.ndrange(lin_acc.shape[0], lin_acc.shape[1]):
        i_b = i_0 if qd.static(is_env_first) else i_1
        i_s = i_1 if qd.static(is_env_first) else i_0
        acc_v = qd.Vector([lin_acc[i_0, i_1, 0], lin_acc[i_0, i_1, 1], lin_acc[i_0, i_1, 2]])
        gyro_v = qd.Vector([ang_vel[i_0, i_1, 0], ang_vel[i_0, i_1, 1], ang_vel[i_0, i_1, 2]])
        mag_v = qd.Vector([mag[i_0, i_1, 0], mag[i_0, i_1, 1], mag[i_0, i_1, 2]])
        acc_out = imu_info.alignment_acc[i_s, i_b] @ acc_v
        gyro_out = imu_info.alignment_gyro[i_s, i_b] @ gyro_v
        mag_out = imu_info.alignment_mag[i_s, i_b] @ mag_v
        for i in qd.static(range(3)):
            lin_acc[i_0, i_1, i] = acc_out[i]
            ang_vel[i_0, i_1, i] = gyro_out[i]
            mag[i_0, i_1, i] = mag_out[i]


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


class IMUSensorArray(OffsettableSensorArrayMixin, RigidSensorArrayMixin, SimpleSensorArray[IMUOptions, IMUReturnType]):
    """Array of all IMU sensors in the scene."""

    is_checkpointable: bool = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # IMU accelerometers need the link's start-of-substep orientation and angular velocity to transport and rotate
        # acc_lin after integration overwrites links.quat and links.cd_ang (see func_step_2).
        opt_in(RigidData.dyn_state.links.acc_quat)
        opt_in(RigidData.dyn_state.links.acc_cd_ang)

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
        cross_axis_coupling = sanitize_sensor_value(cross_axis_coupling, "cross-axis coupling")
        rot_matrix = _get_cross_axis_coupling_to_alignment_matrix(cross_axis_coupling)
        alignment_fields = (self.imu_info.alignment_acc, self.imu_info.alignment_gyro, self.imu_info.alignment_mag)
        self._set_field(rot_matrix, alignment_fields[instrument], sensors_idx, envs_idx)
        self.has_any_alignment = True

    def step(self) -> None:
        if type(self) is IMUSensorArray and self._can_use_qd_graph:
            _kernel_imu_step_graph(
                self._rng_seed,
                self._tl_depth,
                self._ret_depth,
                self.imu_state,
                self._pipe_states[0],
                self._pipe_states[1],
                self._pipe_states[2],
                self._imp_data[0],
                self._imp_data[1],
                self._imp_data[2],
                self._step_counters,
                self.solver.dyn_state,
                self.solver.rigid_info,
                self.attachment_info,
                self.imu_info,
                self._delay_info,
                eps=gs.EPS,
                has_align=self.has_any_alignment,
                has_rw=self.has_any_random_walk,
                has_noise=self.has_any_noise,
                has_bias=self.has_any_bias,
                has_res=self.has_any_resolution,
                has_ret_ring=self._m_ret_rings is not None,
                has_delay=self.has_any_delay,
                has_jitter=self.has_any_jitter,
            )
            self._finish_graph_step()
            return
        super().step()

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
        is_env_first = gs.backend == gs.cpu
        if gs.use_zerocopy and gs.backend == gs.metal:
            torch.mps.synchronize()
        acc_v = _view_3d_contiguous(data.lin_acc, is_env_first)
        gyro_v = _view_3d_contiguous(data.ang_vel, is_env_first)
        mag_v = _view_3d_contiguous(data.mag, is_env_first)
        _kernel_imu_apply_alignment(acc_v, gyro_v, mag_v, self.imu_info, is_env_first=is_env_first)
        for leaf, view in zip(data, (acc_v, gyro_v, mag_v)):
            if view.data_ptr() != leaf.data_ptr():
                src = view if is_env_first else view.transpose(0, 1)
                leaf.copy_(src.reshape(leaf.shape))
        if gs.use_zerocopy and gs.backend == gs.metal:
            qd.sync()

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


class IMUSensor(OffsettableSensorMixin, RigidSensorMixin, SimpleSensor[IMUOptions, IMUSensorArray]):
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
