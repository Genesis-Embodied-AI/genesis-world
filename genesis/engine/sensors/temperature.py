from collections.abc import Iterator

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.entities.rigid_entity import RigidEntity
from genesis.engine.render_context import DynamicMesh, Shape
from genesis.engine.solvers.rigid.collider.data import RAW_CONTACTS, ColliderState
from genesis.engine.solvers.rigid.data import LINKS, DynState
from genesis.engine.state_change import StateChange
from genesis.options.sensors import TemperatureGrid as TemperatureGridOptions, TemperatureProperties
from genesis.typing import IndexType
from genesis.utils.data import ENVS, ConfigItem, Data, DataItem, DataKind, Size, eoa, field, iter_data
from genesis.utils.misc import qd_from_torch, qd_to_torch, rfftn, tensor_to_array
from genesis.utils.ring_buffer import TensorRingBuffer

from .base_sensor import (
    SENSORS,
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
)

STEFAN_BOLTZMANN = 5.670374419e-8  # W / (m^2 * K^4)
KELVIN_OFFSET = 273.15
MAX_TEMP = 1000.0  # deg C

MATERIALS = Size("materials")
VOXELS = Size("voxels")


class TemperatureGridInfo(Data, kind=DataKind.CONSTANT):
    """Thermal material properties, physical constants, and voxel-grid geometry of a temperature grid sensor array."""

    stefan_boltzmann: qd.Tensor = field(float, shape=())
    kelvin_offset: qd.Tensor = field(float, shape=())
    max_temp: qd.Tensor = field(float, shape=())
    sensors_voxel_start: qd.Tensor = field(int, shape=(SENSORS,))
    voxels_sensor_idx: qd.Tensor = field(int, shape=(VOXELS,))
    voxels_surface_area: qd.Tensor = field(float, shape=(VOXELS,))
    links_material_idx: qd.Tensor = field(int, shape=(LINKS,))
    materials_base_temp: qd.Tensor = field(float, shape=(MATERIALS,))
    materials_conductivity: qd.Tensor = field(float, shape=(MATERIALS,))
    materials_emissivity: qd.Tensor = field(float, shape=(MATERIALS,))
    materials_rho_cp: qd.Tensor = field(float, shape=(MATERIALS,))
    # The size of a link has an environment axis only where the info of the links is batched (see 'batch_links_info' in
    # RigidOptions), which always holds for heterogeneous entities
    links_volume: qd.Tensor = field(float, shape=(LINKS, ENVS))
    links_surface_area: qd.Tensor = field(float, shape=(LINKS, ENVS))
    aabb_min: qd.Tensor = field((float, 3), shape=(SENSORS,))
    grid_size: qd.Tensor = field((int, 3), shape=(SENSORS,))
    voxel_size: qd.Tensor = field((float, 3), shape=(SENSORS,))
    voxel_volume: qd.Tensor = field(float, shape=(SENSORS,))
    contact_depth_weight: qd.Tensor = field(float, shape=(SENSORS,))
    voxels_alpha: qd.Tensor = field(float, shape=(VOXELS,))


class TemperatureGridState(Data, kind=DataKind.STATE):
    """Voxel temperatures, optional per-link temperatures, and contact-area scratch of a temperature grid array."""

    grid_temp: qd.Tensor = field(float, shape=(VOXELS, ENVS))
    links_temp: qd.Tensor = field(float, shape=(LINKS, ENVS))
    contact_area: qd.Tensor = field(float, shape=(RAW_CONTACTS, ENVS), kind=DataKind.SCRATCH)
    contacts_idx: qd.Tensor = field(int, shape=(RAW_CONTACTS, ENVS), kind=DataKind.SCRATCH)
    contacts_depth: qd.Tensor = field(float, shape=(RAW_CONTACTS, ENVS), kind=DataKind.SCRATCH)
    contacts_pos_local: qd.Tensor = field((float, 3), shape=(RAW_CONTACTS, ENVS), kind=DataKind.SCRATCH)
    contacts_normal: qd.Tensor = field((float, 3), shape=(RAW_CONTACTS, ENVS), kind=DataKind.SCRATCH)
    group_contacts_idx: qd.Tensor = field(int, shape=(RAW_CONTACTS, ENVS), kind=DataKind.SCRATCH)
    group_depth: qd.Tensor = field(float, shape=(RAW_CONTACTS, ENVS), kind=DataKind.SCRATCH)
    group_pos_local: qd.Tensor = field((float, 3), shape=(RAW_CONTACTS, ENVS), kind=DataKind.SCRATCH)
    group_normal: qd.Tensor = field((float, 3), shape=(RAW_CONTACTS, ENVS), kind=DataKind.SCRATCH)
    group_pos2d: qd.Tensor = field((float, 2), shape=(RAW_CONTACTS, ENVS), kind=DataKind.SCRATCH)


def _compute_K2_rfft3(
    nx: int, ny: int, nz: int, dx: float, dy: float, dz: float, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Squared wave numbers for 3D real FFT: K2[i,j,k] = (2*pi*kx)^2 + (2*pi*ky)^2 + (2*pi*kz)^2 with rfft layout."""
    kx = torch.fft.fftfreq(nx, d=dx, dtype=dtype, device=device)
    ky = torch.fft.fftfreq(ny, d=dy, dtype=dtype, device=device)
    kz = torch.fft.rfftfreq(nz, d=dz, dtype=dtype, device=device)
    K2 = (2 * torch.pi * kx).reshape(-1, 1, 1) ** 2
    K2 = K2 + (2 * torch.pi * ky).reshape(1, -1, 1) ** 2
    K2 = K2 + (2 * torch.pi * kz).reshape(1, 1, -1) ** 2
    # MPS silently ignores the device arg on fftfreq/rfftfreq and creates on CPU, so move explicitly.
    return K2.to(device=device)


def _apply_diffusion_and_heat_generation(
    cache_sizes: list[int],
    grid_shapes: list[tuple[int, int, int]],
    diffusion_inv_denom: list[torch.Tensor],
    heat_gen_delta_T: list[torch.Tensor | None],
    output: torch.Tensor,
) -> None:
    """Batched FFT semi-implicit diffusion with mirror padding (Neumann BC, no wrap-around) using precomputed spectra."""
    B = output.shape[0]
    cache_start = 0
    for size, (nx, ny, nz), inv_denom, delta_T in zip(cache_sizes, grid_shapes, diffusion_inv_denom, heat_gen_delta_T):
        grid = output[:, cache_start : cache_start + size]
        if size > 1:
            T = grid.view(B, nx, ny, nz)
            # Mirror the grid at each face to enforce zero heat flux across the boundary.
            T_x = torch.cat(tensors=(T, T.flip(dims=(1,))), dim=1)
            T_xy = torch.cat(tensors=(T_x, T_x.flip(dims=(2,))), dim=2)
            T_pad = torch.cat(tensors=(T_xy, T_xy.flip(dims=(3,))), dim=3)
            T_hat = rfftn(T_pad, ndim=3)
            T_hat *= inv_denom
            if T_hat.is_cpu:
                # FIXME: pytorch/pytorch#204586 - oneMKL can overrun its workspace when the z frequencies are
                # interleaved. One contiguous copy batches the inverse xy transforms by z frequency.
                T_z_hat = torch.fft.ifftn(input=T_hat.movedim(source=3, destination=1).contiguous(), dim=(2, 3))
                T_pad = torch.fft.irfft(input=T_z_hat.movedim(source=1, destination=3), n=2 * nz, dim=3)
            else:
                T_pad = torch.fft.irfftn(T_hat, dim=(1, 2, 3))
            T.copy_(T_pad[:, :nx, :ny, :nz])
        if delta_T is not None:
            grid += delta_T
        cache_start += size


@qd.func
def _func_polygon_area_from_points_3d(i_b: int, n: int, temperature_state: TemperatureGridState, eps: float) -> float:
    """Compute the projected 2D polygon area of a contact group's 3D points."""
    area = gs.qd_float(0.0)
    if n >= 3:
        center = qd.Vector.zero(gs.qd_float, 3)
        normal = qd.Vector.zero(gs.qd_float, 3)
        for i_v in range(n):
            center = center + temperature_state.group_pos_local[i_v, i_b]
            normal = normal + temperature_state.group_normal[i_v, i_b]
        n_inv = gs.qd_float(1.0) / gs.qd_float(n)
        center = center * n_inv
        normal = normal * n_inv
        normal = normal / (normal.norm() + eps)

        axis = qd.Vector([0.0, 1.0, 0.0], dt=gs.qd_float)
        if qd.abs(normal[0]) < gs.qd_float(0.9):
            axis = qd.Vector([1.0, 0.0, 0.0], dt=gs.qd_float)
        u = axis - axis.dot(normal) * normal
        u = u / (u.norm() + eps)
        v = normal.cross(u)
        v = v / (v.norm() + eps)

        for i_v in range(n):
            offset = temperature_state.group_pos_local[i_v, i_b] - center
            temperature_state.group_pos2d[i_v, i_b] = qd.Vector([offset.dot(u), offset.dot(v)])

        for i_v in range(n - 1):
            for j_v in range(n - 1 - i_v):
                p0 = temperature_state.group_pos2d[j_v, i_b]
                p1 = temperature_state.group_pos2d[j_v + 1, i_b]
                if qd.atan2(p0[1], p0[0]) > qd.atan2(p1[1], p1[0]):
                    temperature_state.group_pos2d[j_v, i_b] = p1
                    temperature_state.group_pos2d[j_v + 1, i_b] = p0

        for i_v in range(n):
            i_v_next = (i_v + 1) % n
            p0 = temperature_state.group_pos2d[i_v, i_b]
            p1 = temperature_state.group_pos2d[i_v_next, i_b]
            area = area + p0[0] * p1[1] - p1[0] * p0[1]
        area = qd.abs(area) * gs.qd_float(0.5)

    return area


@qd.func
def _func_conductivity_eff(conductivity_a: float, conductivity_b: float, eps: float) -> float:
    """Return the effective conductivity of two conductors in series, their harmonic mean regularized by eps."""
    return gs.qd_float(2.0) * conductivity_a * conductivity_b / (conductivity_a + conductivity_b + eps)


@qd.func
def _func_contact_heat(
    dt: float,
    temperature_state: TemperatureGridState,
    dyn_state: DynState,
    collider_state: ColliderState,
    attachment_info: SensorAttachmentInfo,
    temperature_info: TemperatureGridInfo,
    rigid_config: qd.template(),
    eps: float,
    has_links_temp: qd.template(),
):
    """Compute per-contact patch areas and apply contact heat conduction to grids and links."""
    B = temperature_state.grid_temp.shape[1]
    n_sensors = attachment_info.links_idx.shape[0]

    for i_b in range(B):
        n_contacts = collider_state.n_contacts[i_b]
        for i_c_ in range(n_contacts):
            temperature_state.contact_area[i_c_, i_b] = gs.qd_float(0.0)
            i_c = collider_state.contact_sort_idx[i_c_, i_b]
            i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
            temperature_state.contacts_idx[i_c_, i_b] = i_c_
            temperature_state.contacts_depth[i_c_, i_b] = collider_state.contact_data.penetration[i_c, i_b]
            contact_pos = collider_state.contact_data.pos[i_c, i_b]
            link_pos = dyn_state.links.pos[i_la, i_b]
            link_quat = dyn_state.links.quat[i_la, i_b]
            temperature_state.contacts_pos_local[i_c_, i_b] = gu.qd_inv_transform_by_trans_quat(
                contact_pos, link_pos, link_quat
            )
            temperature_state.contacts_normal[i_c_, i_b] = collider_state.contact_data.normal[i_c, i_b]

        for i_c_ in range(n_contacts):
            i_c = collider_state.contact_sort_idx[i_c_, i_b]
            i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
            i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
            is_first = True
            for j_c_ in range(i_c_):
                j_c = collider_state.contact_sort_idx[j_c_, i_b]
                j_la = collider_state.contact_data.link_a_idx[j_c, i_b]
                j_lb = collider_state.contact_data.link_b_idx[j_c, i_b]
                if j_la == i_la and j_lb == i_lb:
                    is_first = False
            if is_first:
                n_contacts_group = 0
                for j_c_ in range(n_contacts):
                    j_c = collider_state.contact_sort_idx[j_c_, i_b]
                    j_la = collider_state.contact_data.link_a_idx[j_c, i_b]
                    j_lb = collider_state.contact_data.link_b_idx[j_c, i_b]
                    if j_la == i_la and j_lb == i_lb:
                        temperature_state.group_contacts_idx[n_contacts_group, i_b] = temperature_state.contacts_idx[
                            j_c_, i_b
                        ]
                        temperature_state.group_pos_local[n_contacts_group, i_b] = temperature_state.contacts_pos_local[
                            j_c_, i_b
                        ]
                        temperature_state.group_normal[n_contacts_group, i_b] = temperature_state.contacts_normal[
                            j_c_, i_b
                        ]
                        temperature_state.group_depth[n_contacts_group, i_b] = temperature_state.contacts_depth[
                            j_c_, i_b
                        ]
                        n_contacts_group = n_contacts_group + 1

                group_area = eps
                if n_contacts_group >= 3:
                    group_area = _func_polygon_area_from_points_3d(i_b, n_contacts_group, temperature_state, eps)
                else:
                    for i_v in range(n_contacts_group):
                        depth = temperature_state.group_depth[i_v, i_b]
                        group_area = group_area + depth * qd.cast(qd.math.pi, gs.qd_float)

                area_per_contact = group_area / (gs.qd_float(n_contacts_group) + eps)
                for i_v in range(n_contacts_group):
                    j_c_ = temperature_state.group_contacts_idx[i_v, i_b]
                    temperature_state.contact_area[j_c_, i_b] = area_per_contact

    # Grid update: only for contacts that involve a sensorized link
    for i_s, i_b in qd.ndrange(n_sensors, B, axes=qd.static(eoa(temperature_state.grid_temp))):
        i_l_sensor = attachment_info.links_idx[i_s]
        depth_weight_i = temperature_info.contact_depth_weight[i_s]
        i_voxel_start = temperature_info.sensors_voxel_start[i_s]
        grid_size_i = temperature_info.grid_size[i_s]
        n_cells_x, n_cells_y, n_cells_z = grid_size_i[0], grid_size_i[1], grid_size_i[2]
        vol = temperature_info.voxel_volume[i_s] + eps
        i_mat_sensor = temperature_info.links_material_idx[i_l_sensor]
        if i_mat_sensor >= 0:
            rho_cp = temperature_info.materials_rho_cp[i_mat_sensor] + eps
            conductivity_sensor = temperature_info.materials_conductivity[i_mat_sensor]
            aabb_min_i = temperature_info.aabb_min[i_s]
            voxel_size_i = temperature_info.voxel_size[i_s] + eps
            n_contacts = collider_state.n_contacts[i_b]
            for i_c_ in range(n_contacts):
                i_c = collider_state.contact_sort_idx[i_c_, i_b]
                i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
                i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
                if i_la == i_l_sensor or i_lb == i_l_sensor:
                    i_l_other = i_lb if i_la == i_l_sensor else i_la
                    i_mat_other = temperature_info.links_material_idx[i_l_other]
                    if i_mat_other >= 0:
                        T_other = temperature_info.materials_base_temp[i_mat_other]
                        if qd.static(has_links_temp):
                            T_other = temperature_state.links_temp[i_l_other, i_b]
                        conductivity_other = temperature_info.materials_conductivity[i_mat_other]
                        conductivity_eff = _func_conductivity_eff(conductivity_sensor, conductivity_other, eps)
                        contact_pos = collider_state.contact_data.pos[i_c, i_b]
                        link_pos = dyn_state.links.pos[i_l_sensor, i_b]
                        link_quat = dyn_state.links.quat[i_l_sensor, i_b]
                        contact_pos_local = gu.qd_inv_transform_by_trans_quat(contact_pos, link_pos, link_quat)
                        cell_coords = (contact_pos_local - aabb_min_i) / voxel_size_i
                        i_x = min(max(0, int(cell_coords.x)), n_cells_x - 1)
                        i_y = min(max(0, int(cell_coords.y)), n_cells_y - 1)
                        i_z = min(max(0, int(cell_coords.z)), n_cells_z - 1)
                        i_cell_ = i_x * (n_cells_y * n_cells_z) + i_y * n_cells_z + i_z
                        T_cell = temperature_state.grid_temp[i_voxel_start + i_cell_, i_b]
                        area_base = temperature_state.contact_area[i_c_, i_b] + eps
                        area = qd.max(
                            area_base,
                            qd.cast(qd.math.pi, gs.qd_float)
                            * depth_weight_i
                            * collider_state.contact_data.penetration[i_c, i_b],
                        )
                        flux = conductivity_eff * (T_other - T_cell) / (vol / area + eps)
                        Q_vol = flux * area / vol
                        delta_T = dt * Q_vol / rho_cp
                        temperature_state.grid_temp[i_voxel_start + i_cell_, i_b] = T_cell + delta_T

    # Link temps update for all contacts (both links) when has_links_temp
    if qd.static(has_links_temp):
        for i_b in range(B):
            n_contacts = collider_state.n_contacts[i_b]
            for i_c_ in range(n_contacts):
                i_c = collider_state.contact_sort_idx[i_c_, i_b]
                i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
                i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
                i_mat_a = temperature_info.links_material_idx[i_la]
                i_mat_b = temperature_info.links_material_idx[i_lb]
                if i_mat_a >= 0 and i_mat_b >= 0:
                    T_a = temperature_state.links_temp[i_la, i_b]
                    T_b = temperature_state.links_temp[i_lb, i_b]
                    conductivity_a = temperature_info.materials_conductivity[i_mat_a] + eps
                    conductivity_b = temperature_info.materials_conductivity[i_mat_b] + eps
                    conductivity_eff = _func_conductivity_eff(conductivity_a, conductivity_b, eps)
                    area = temperature_state.contact_area[i_c_, i_b] + eps
                    I_la = [i_la, i_b] if qd.static(rigid_config.batch_links_info) else i_la
                    I_lb = [i_lb, i_b] if qd.static(rigid_config.batch_links_info) else i_lb
                    vol_a = temperature_info.links_volume[I_la] + eps
                    vol_b = temperature_info.links_volume[I_lb] + eps
                    length_scale = (vol_a + vol_b) / (gs.qd_float(2.0) * area)
                    flux = conductivity_eff * (T_a - T_b) / length_scale
                    power = flux * area
                    rho_cp_vol_a = temperature_info.materials_rho_cp[i_mat_a] * vol_a + eps
                    rho_cp_vol_b = temperature_info.materials_rho_cp[i_mat_b] * vol_b + eps
                    delta_T_a = gs.qd_float(-1.0) * dt * power / rho_cp_vol_a
                    delta_T_b = dt * power / rho_cp_vol_b
                    temperature_state.links_temp[i_la, i_b] = T_a + delta_T_a
                    temperature_state.links_temp[i_lb, i_b] = T_b + delta_T_b


@qd.kernel(fastcache=True)
def _kernel_contact_heat(
    dt: float,
    temperature_state: TemperatureGridState,
    dyn_state: DynState,
    collider_state: ColliderState,
    attachment_info: SensorAttachmentInfo,
    temperature_info: TemperatureGridInfo,
    rigid_config: qd.template(),
    eps: float,
    has_links_temp: qd.template(),
):
    """Compute per-contact patch areas and apply contact heat conduction to grids and links in one launch."""
    _func_contact_heat(
        dt,
        temperature_state,
        dyn_state,
        collider_state,
        attachment_info,
        temperature_info,
        rigid_config,
        eps,
        has_links_temp,
    )


@qd.func
def _func_radiation_convection_delta_T(
    T: float,
    emissivity: float,
    convection_coeff: float,
    ambient_temp: float,
    surface_area: float,
    rho_cp_vol: float,
    dt: float,
    stefan_boltzmann: float,
    kelvin_offset: float,
    eps: float,
) -> float:
    T_K = T + kelvin_offset
    T_amb_K = ambient_temp + kelvin_offset
    q_rad = emissivity * stefan_boltzmann * (T_K**4 - T_amb_K**4)
    q_conv = convection_coeff * (T - ambient_temp)
    return dt * surface_area * (q_rad + q_conv) / (rho_cp_vol + eps)


@qd.func
def _func_radiation_convection(
    dt: float,
    ambient_temp: float,
    convection_coeff: float,
    temperature_state: TemperatureGridState,
    attachment_info: SensorAttachmentInfo,
    temperature_info: TemperatureGridInfo,
    rigid_config: qd.template(),
    eps: float,
    has_links_temp: qd.template(),
):
    """Clamp voxel temperatures and apply surface-voxel and optional link radiation/convection."""
    B = temperature_state.grid_temp.shape[1]

    for i_v, i_b in qd.ndrange(
        temperature_state.grid_temp.shape[0], B, axes=qd.static(eoa(temperature_state.grid_temp))
    ):
        max_temp = temperature_info.max_temp[None]
        T = qd.min(qd.max(temperature_state.grid_temp[i_v, i_b], -max_temp), max_temp)
        surface_area = temperature_info.voxels_surface_area[i_v]
        if surface_area > 0.0:
            i_s = temperature_info.voxels_sensor_idx[i_v]
            i_l = attachment_info.links_idx[i_s]
            i_mat = temperature_info.links_material_idx[i_l]
            if i_mat >= 0:
                emissivity = temperature_info.materials_emissivity[i_mat]
                rho_cp_vol = temperature_info.materials_rho_cp[i_mat] * qd.max(temperature_info.voxel_volume[i_s], eps)
                T = T - _func_radiation_convection_delta_T(
                    T,
                    emissivity,
                    convection_coeff,
                    ambient_temp,
                    surface_area,
                    rho_cp_vol,
                    dt,
                    temperature_info.stefan_boltzmann[None],
                    temperature_info.kelvin_offset[None],
                    eps,
                )
        temperature_state.grid_temp[i_v, i_b] = T

    if qd.static(has_links_temp):
        for i_l, i_b in qd.ndrange(
            temperature_state.links_temp.shape[0], B, axes=qd.static(eoa(temperature_state.links_temp))
        ):
            i_mat = temperature_info.links_material_idx[i_l]
            if i_mat >= 0:
                T_l = temperature_state.links_temp[i_l, i_b]
                emissivity = temperature_info.materials_emissivity[i_mat]
                I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                surface_area = temperature_info.links_surface_area[I_l]
                rho_cp_vol = temperature_info.materials_rho_cp[i_mat] * temperature_info.links_volume[I_l]
                temperature_state.links_temp[i_l, i_b] = T_l - _func_radiation_convection_delta_T(
                    T_l,
                    emissivity,
                    convection_coeff,
                    ambient_temp,
                    surface_area,
                    rho_cp_vol,
                    dt,
                    temperature_info.stefan_boltzmann[None],
                    temperature_info.kelvin_offset[None],
                    eps,
                )


@qd.kernel(fastcache=True)
def _kernel_radiation_convection(
    dt: float,
    ambient_temp: float,
    convection_coeff: float,
    temperature_state: TemperatureGridState,
    attachment_info: SensorAttachmentInfo,
    temperature_info: TemperatureGridInfo,
    rigid_config: qd.template(),
    eps: float,
    has_links_temp: qd.template(),
):
    """Clamp voxel temperatures and apply surface-voxel and optional link radiation/convection in one launch."""
    _func_radiation_convection(
        dt,
        ambient_temp,
        convection_coeff,
        temperature_state,
        attachment_info,
        temperature_info,
        rigid_config,
        eps,
        has_links_temp,
    )


@qd.func
def _func_temperature_rc_filter(
    temperature_state: TemperatureGridState,
    pipe_state: ScalarFieldPipelineState,
    counters: SensorStepCounters,
    temperature_info: TemperatureGridInfo,
):
    """Write raw ground-truth slot and apply first-order measured-branch RC thermal filter into timeline rings."""
    tl_depth = pipe_state.m_tl.shape[0]
    for i_v, i_b in qd.ndrange(
        temperature_state.grid_temp.shape[0],
        temperature_state.grid_temp.shape[1],
        axes=qd.static(eoa(temperature_state.grid_temp)),
    ):
        tl_idx = counters.tl_idx[None]
        prev_idx = (tl_idx - 1 + tl_depth) % tl_depth
        T_gt = temperature_state.grid_temp[i_v, i_b]
        pipe_state.gt_tl[tl_idx, i_v, i_b] = T_gt
        T_prev = pipe_state.m_tl[prev_idx, i_v, i_b]
        alpha = temperature_info.voxels_alpha[i_v]
        pipe_state.m_tl[tl_idx, i_v, i_b] = T_prev + alpha * (T_gt - T_prev)


@qd.kernel(graph=True, fastcache=True)
def _kernel_temperature_post_fft_graph(
    rng_seed: int,
    tl_depth: int,
    ret_depth: int,
    dt: float,
    ambient_temp: float,
    convection_coeff: float,
    temperature_state: TemperatureGridState,
    pipe_state: ScalarFieldPipelineState,
    imp_data: ScalarImperfectionData,
    counters: SensorStepCounters,
    dyn_state: DynState,
    collider_state: ColliderState,
    attachment_info: SensorAttachmentInfo,
    temperature_info: TemperatureGridInfo,
    delay_info: SensorDelayInfo,
    rigid_config: qd.template(),
    eps: float,
    has_links_temp: qd.template(),
    has_rc: qd.template(),
    has_rw: qd.template(),
    has_noise: qd.template(),
    has_bias: qd.template(),
    has_res: qd.template(),
    has_ret_ring: qd.template(),
    is_uniform: qd.template(),
    has_delay: qd.template(),
    has_jitter: qd.template(),
):
    """Run contact heat, radiation/convection, optional RC filter, imperfections, rings, and delay as one graph."""
    func_advance_step_counters(counters, tl_depth, ret_depth, has_ret_ring=has_ret_ring)
    _func_contact_heat(
        dt,
        temperature_state,
        dyn_state,
        collider_state,
        attachment_info,
        temperature_info,
        rigid_config,
        eps,
        has_links_temp,
    )
    _func_radiation_convection(
        dt,
        ambient_temp,
        convection_coeff,
        temperature_state,
        attachment_info,
        temperature_info,
        rigid_config,
        eps,
        has_links_temp,
    )
    if qd.static(has_rc):
        _func_temperature_rc_filter(temperature_state, pipe_state, counters, temperature_info)
    func_finalize_float_field(
        0,
        rng_seed,
        temperature_state.grid_temp,
        pipe_state.gt_tl,
        pipe_state.m_tl,
        pipe_state,
        imp_data,
        counters,
        delay_info,
        eps=eps,
        copy_from_gt=not has_rc,
        has_rw=has_rw,
        has_noise=has_noise,
        has_bias=has_bias,
        has_res=has_res,
        has_ret_ring=has_ret_ring,
        is_uniform=is_uniform,
        has_delay=has_delay,
        has_jitter=has_jitter,
    )


class TemperatureGridSensorArray(RigidSensorArrayMixin, SimpleSensorArray[TemperatureGridOptions, torch.Tensor]):
    """Array of all temperature grid sensors in a scene.

    Its change log records the changes of the temperatures, the state of the sensors that each measurement advances.
    """

    is_checkpointable: bool = True

    def _build_field_storage(self):
        self.simulate_all_link_temps = any(sensor.options.simulate_all_link_temperatures for sensor in self._sensors)
        max_raw_contacts = int(self.solver.collider.collider_info.max_raw_contacts[None])
        self.temperature_state = TemperatureGridState(
            sizes={
                "voxels": self._intermediate_layouts[0].total_count,
                "links": self.solver.n_links,
                "raw_contacts": max_raw_contacts,
                "envs": self.n_envs_,
            },
            unused={TemperatureGridState.links_temp: not self.simulate_all_link_temps},
        )
        return (self.temperature_state.grid_temp,), (None,), (None,)

    def _get_field_specs(self, sensor: Sensor) -> FieldSpec:
        return FieldSpec(sensor.options.grid_size, elem_ndim=0)

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        solver = self.solver
        self.ambient_temperature = 21.0
        self.convection_coeff = 1.0
        properties_dict: dict[int, TemperatureProperties] = {}

        for sensor in self._sensors:
            opts = sensor.options
            if opts.ambient_temperature is not None:
                self.ambient_temperature = opts.ambient_temperature
            if opts.convection_coefficient is not None:
                self.convection_coeff = opts.convection_coefficient

            # Merge material properties by global link index, default properties under key -1
            sensor_props = {} if opts.default_properties is None else {-1: opts.default_properties}
            with gs.indices.scope(solver), gs.indices.scope(sensor.entity):
                for selector, props in opts.properties_dict.items():
                    # The deprecated key -1 holds the default properties
                    for link_idx in (-1,) if selector == -1 else [link.idx for link in selector.resolve()]:
                        if link_idx in sensor_props:
                            gs.raise_exception(
                                f"Several keys of 'properties_dict' select the link of index {link_idx}."
                            )
                        sensor_props[link_idx] = props
            properties_dict.update(sensor_props)

        for sensor in self._sensors:
            if sensor.link_idx not in properties_dict and -1 not in properties_dict:
                gs.raise_exception(
                    f"TemperatureGrid takes the properties of the link '{sensor.link.name}' it is attached to, in "
                    "'properties_dict' or 'default_properties'."
                )

        # -1 in link_to_material_idx means invalid, 0 uses the default properties
        n_materials = len(properties_dict)
        link_to_mat_np = np.full((solver.n_links,), 0 if -1 in properties_dict else -1, dtype=gs.np_int)
        base_temp_np = np.empty((n_materials,), dtype=gs.np_float)
        conductivity_np = np.empty((n_materials,), dtype=gs.np_float)
        emissivity_np = np.empty((n_materials,), dtype=gs.np_float)
        rho_cp_np = np.empty((n_materials,), dtype=gs.np_float)
        # Sort by link index so default properties (-1) sit at column 0
        for i, (prop_idx, props) in enumerate(sorted(properties_dict.items(), key=lambda x: x[0])):
            base_temp_np[i] = props.base_temperature
            conductivity_np[i] = props.conductivity
            emissivity_np[i] = props.emissivity
            rho_cp_np[i] = props.density * props.specific_heat
            if prop_idx >= 0:
                link_to_mat_np[prop_idx] = i

        # The bounding box of each link is computed in its own frame, so that it does not depend on its orientation
        links_shape = (solver.n_links, self.n_envs_) if solver.is_links_info_batched else (solver.n_links,)
        links_aabb_min = np.full((*links_shape, 3), np.inf, dtype=gs.np_float)
        links_aabb_max = np.full((*links_shape, 3), -np.inf, dtype=gs.np_float)
        for geom in solver.geoms:
            verts = gu.transform_by_trans_quat(geom.init_verts, geom.init_pos, geom.init_quat)
            geom_slice = geom.link.idx
            if geom.active_envs_mask is not None:
                geom_slice = (geom.link.idx, tensor_to_array(geom.active_envs_mask))
            links_aabb_min[geom_slice] = np.minimum(links_aabb_min[geom_slice], verts.min(axis=0))
            links_aabb_max[geom_slice] = np.maximum(links_aabb_max[geom_slice], verts.max(axis=0))
        # The bounds of a link without geometry are infinite and reversed, which gives it a zero extent
        links_extent = np.maximum(links_aabb_max - links_aabb_min, 0.0)

        # Per-sensor geometry and spectral tables
        aabb_min_list: list[torch.Tensor] = []
        grid_size_list: list[torch.Tensor] = []
        voxel_size_list: list[torch.Tensor] = []
        voxel_volume_list: list[torch.Tensor] = []
        self.K2_spectral: list[torch.Tensor] = []
        sensors_surface_area: list[torch.Tensor] = []
        self.heat_generation: list[torch.Tensor | None] = []
        for sensor in self._sensors:
            opts = sensor.options
            link = sensor.link
            aabb_min, extent = np.atleast_2d(links_aabb_min[link.idx], links_extent[link.idx])
            if not np.isfinite(aabb_min).all():
                gs.raise_exception(f"TemperatureGrid requires link '{link.name}' to have collision geometries.")
            if not (np.allclose(aabb_min, aabb_min[0], atol=gs.EPS) and np.allclose(extent, extent[0], atol=gs.EPS)):
                gs.raise_exception(
                    f"TemperatureGrid requires link '{link.name}' to have the same bounding box in every environment."
                )
            aabb_min_local = torch.tensor(aabb_min[0], dtype=gs.tc_float, device=gs.device)
            aabb_extent = torch.tensor(extent[0], dtype=gs.tc_float, device=gs.device)
            grid_size = torch.tensor(opts.grid_size, dtype=gs.tc_int, device=gs.device)
            voxel_size = aabb_extent / grid_size

            aabb_min_list.append(aabb_min_local)
            grid_size_list.append(grid_size)
            voxel_size_list.append(voxel_size)
            voxel_volume_list.append(voxel_size.prod())

            dx, dy, dz = voxel_size.tolist()
            nx, ny, nz = opts.grid_size
            self.K2_spectral.append(
                _compute_K2_rfft3(
                    nx=2 * nx, ny=2 * ny, nz=2 * nz, dx=dx, dy=dy, dz=dz, device=gs.device, dtype=gs.tc_float
                )
            )
            surface_area = torch.zeros(opts.grid_size, dtype=gs.tc_float, device=gs.device)
            for axis, face_area in enumerate((dy * dz, dx * dz, dx * dy)):
                # Accumulate both sides, since they are the same layer of voxels along an axis of size 1
                layers_area = surface_area.movedim(axis, 0)
                layers_area[0] += face_area
                layers_area[-1] += face_area
            sensors_surface_area.append(surface_area)
            if opts.heat_generation is not None:
                q = torch.tensor(opts.heat_generation, dtype=gs.tc_float, device=gs.device)
                if q.shape != (nx, ny, nz):
                    raise ValueError(
                        f"heat_generation shape {tuple(q.shape)} does not match grid_size ({nx}, {ny}, {nz})"
                    )
                self.heat_generation.append(q)
            else:
                self.heat_generation.append(None)

        voxel_layout = self._return_layouts[0]
        self._voxel_counts = voxel_layout.sensor_counts
        voxel_starts_np = np.array([sl.start for sl in voxel_layout.sensor_slices], dtype=gs.np_int)
        voxels_surface_area = torch.cat([area.reshape(-1) for area in sensors_surface_area])
        self.temperature_info = TemperatureGridInfo(
            sizes={
                "sensors": self.n_sensors,
                "voxels": voxel_layout.total_count,
                "links": solver.n_links,
                "materials": n_materials,
                "envs": self.n_envs_ if solver.is_links_info_batched else (),
            },
            values={
                "stefan_boltzmann": STEFAN_BOLTZMANN,
                "kelvin_offset": KELVIN_OFFSET,
                "max_temp": MAX_TEMP,
            },
            unused={
                TemperatureGridInfo.links_volume: not self.simulate_all_link_temps,
                TemperatureGridInfo.links_surface_area: not self.simulate_all_link_temps,
            },
        )
        self.temperature_info.sensors_voxel_start.from_numpy(voxel_starts_np)
        qd_from_torch(self.temperature_info.voxels_sensor_idx, voxel_layout.elem_sensor_idx)
        qd_from_torch(self.temperature_info.voxels_surface_area, voxels_surface_area)
        self.temperature_info.links_material_idx.from_numpy(link_to_mat_np)
        self.temperature_info.materials_base_temp.from_numpy(base_temp_np)
        self.temperature_info.materials_conductivity.from_numpy(conductivity_np)
        self.temperature_info.materials_emissivity.from_numpy(emissivity_np)
        self.temperature_info.materials_rho_cp.from_numpy(rho_cp_np)
        if self.simulate_all_link_temps:
            self.temperature_info.links_volume.from_numpy(np.maximum(links_extent.prod(axis=-1), gs.EPS))
            links_surface_area = 2.0 * (links_extent * np.roll(links_extent, shift=1, axis=-1)).sum(axis=-1)
            self.temperature_info.links_surface_area.from_numpy(links_surface_area)
        qd_from_torch(self.temperature_info.aabb_min, torch.stack(aabb_min_list))
        qd_from_torch(self.temperature_info.grid_size, torch.stack(grid_size_list))
        qd_from_torch(self.temperature_info.voxel_size, torch.stack(voxel_size_list))
        qd_from_torch(self.temperature_info.voxel_volume, torch.stack(voxel_volume_list))
        contact_depth_weight = np.array([s.options.contact_depth_weight for s in self._sensors], dtype=gs.np_float)
        self.temperature_info.contact_depth_weight.from_numpy(contact_depth_weight)
        self.has_any_time_constant: bool = any(sensor.options.sensor_time_constant > 0.0 for sensor in self._sensors)
        voxel_alphas = [
            self._dt / tau if tau > 0.0 else 1.0
            for sensor, count in zip(self._sensors, self._voxel_counts)
            for tau in (sensor.options.sensor_time_constant,)
            for _ in range(count)
        ]
        self.temperature_info.voxels_alpha.from_numpy(np.array(voxel_alphas, dtype=gs.np_float))

        self.link_to_material_idx = qd_to_torch(self.temperature_info.links_material_idx, copy=None)
        self.materials_base_temp = qd_to_torch(self.temperature_info.materials_base_temp, copy=None)
        self.materials_conductivity = qd_to_torch(self.temperature_info.materials_conductivity, copy=None)
        self.materials_emissivity = qd_to_torch(self.temperature_info.materials_emissivity, copy=None)
        self.materials_rho_cp = qd_to_torch(self.temperature_info.materials_rho_cp, copy=None)
        self.aabb_min = qd_to_torch(self.temperature_info.aabb_min, copy=None)
        self.voxel_size = qd_to_torch(self.temperature_info.voxel_size, copy=None)
        self.voxel_volume = qd_to_torch(self.temperature_info.voxel_volume, copy=None)

        # Precompute per-sensor spectral diffusion multipliers and volumetric heat-generation increments once at build
        self._diffusion_grid_shapes: list[tuple[int, int, int]] = []
        self._diffusion_inv_denom: list[torch.Tensor] = []
        self._heat_gen_delta_T: list[torch.Tensor | None] = []
        for i_s, sensor in enumerate(self._sensors):
            mat_idx = int(link_to_mat_np[sensor.link_idx])
            rho_cp = float(rho_cp_np[mat_idx])
            alpha = float(conductivity_np[mat_idx]) / rho_cp
            self._diffusion_grid_shapes.append(tuple(sensor.options.grid_size))
            self._diffusion_inv_denom.append(1.0 / (1.0 + self._dt * alpha * self.K2_spectral[i_s]))
            q = self.heat_generation[i_s]
            if q is not None:
                dz = self.voxel_size[i_s, 2].clamp(min=gs.EPS)
                self._heat_gen_delta_T.append((self._dt * (q.reshape(-1) / dz) / rho_cp).unsqueeze(0))
            else:
                self._heat_gen_delta_T.append(None)

        self._voxel_alphas = qd_to_torch(self.temperature_info.voxels_alpha, copy=None).unsqueeze(0)
        sensors_mat_idx = self.link_to_material_idx[self.links_idx]
        voxel_sensor_idx = voxel_layout.elem_sensor_idx
        self._voxels_base_T = self.materials_base_temp[sensors_mat_idx][voxel_sensor_idx]
        self._reset_value = self._voxels_base_T

        if self.simulate_all_link_temps:
            self._base_T_per_link = torch.where(
                self.link_to_material_idx >= 0,
                self.materials_base_temp[self.link_to_material_idx.clamp(min=0)],
                torch.tensor(self.ambient_temperature, dtype=gs.tc_float, device=gs.device),
            )
            self._fill_qd_field(self.temperature_state.links_temp, None, self._base_T_per_link)
            if gs.use_zerocopy and gs.backend == gs.metal:
                torch.mps.synchronize()
        # Cached cell vertices for debug markers, built lazily on first marker update
        self._debug_cells_verts: list[torch.Tensor | None] = [None] * self.n_sensors

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "temperature_info")
        # `grid_temp` is already yielded via `ground_truth_cache` by SensorArray.data.
        for item in iter_data(self, "temperature_state"):
            if item.name != "temperature_state.grid_temp":
                yield item

    def reset(self, envs_idx: IndexType | None = None) -> None:
        self._sync_metal_after_graph()
        if self.simulate_all_link_temps:
            self._fill_qd_field(self.temperature_state.links_temp, envs_idx, self._base_T_per_link)
        super().reset(envs_idx)
        self.changelog.add(StateChange.DYNAMICS, envs_idx=envs_idx)

    def step(self) -> None:
        if type(self) is TemperatureGridSensorArray and self._can_use_qd_graph:
            self._sync_metal_after_graph()
            _apply_diffusion_and_heat_generation(
                self._voxel_counts,
                self._diffusion_grid_shapes,
                self._diffusion_inv_denom,
                self._heat_gen_delta_T,
                self._ground_truth_cache,
            )
            if gs.backend == gs.metal:
                torch.mps.synchronize()
            _kernel_temperature_post_fft_graph(
                self._rng_seed,
                self._tl_depth,
                self._ret_depth,
                self._dt,
                self.ambient_temperature,
                self.convection_coeff,
                self.temperature_state,
                self._pipe_states[0],
                self._imp_data[0],
                self._step_counters,
                self.solver.dyn_state,
                self.solver.collider.collider_state,
                self.attachment_info,
                self.temperature_info,
                self._delay_info,
                self.solver.rigid_config,
                eps=gs.EPS,
                has_links_temp=self.simulate_all_link_temps,
                has_rc=self.has_any_time_constant,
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

    def _update_raw_data(self, raw_data: torch.Tensor) -> None:
        solver = self.solver
        dt = self._dt

        # 1) Batched FFT semi-implicit diffusion + 2) Heat generation
        _apply_diffusion_and_heat_generation(
            self._voxel_counts,
            self._diffusion_grid_shapes,
            self._diffusion_inv_denom,
            self._heat_gen_delta_T,
            raw_data,
        )
        if gs.use_zerocopy:
            # Flush Torch writes to raw_data before Quadrants kernels read it on Metal
            if gs.backend == gs.metal:
                torch.mps.synchronize()
        else:
            qd_from_torch(self.temperature_state.grid_temp, raw_data.T.contiguous())
        # 3) Contact heat transfer (contact patch areas and conduction packed in one launch)
        _kernel_contact_heat(
            dt,
            self.temperature_state,
            solver.dyn_state,
            solver.collider.collider_state,
            self.attachment_info,
            self.temperature_info,
            solver.rigid_config,
            eps=gs.EPS,
            has_links_temp=self.simulate_all_link_temps,
        )
        # 4) Clamp + radiation and convection on surface voxels and optional simulated link temperatures
        _kernel_radiation_convection(
            dt,
            self.ambient_temperature,
            self.convection_coeff,
            self.temperature_state,
            self.attachment_info,
            self.temperature_info,
            solver.rigid_config,
            eps=gs.EPS,
            has_links_temp=self.simulate_all_link_temps,
        )
        if not gs.use_zerocopy:
            raw_data.copy_(qd_to_torch(self.temperature_state.grid_temp, transpose=True))

    def _apply_transform(self, data: torch.Tensor, timeline: TensorRingBuffer, *, is_measured: bool) -> None:
        # First-order RC filter modelling the sensor element's thermal response time. Measured-only so ground truth
        # exposes the raw simulated temperature unchanged.
        if not is_measured or not self.has_any_time_constant:
            return
        previous = timeline.at(1)
        torch.lerp(previous, data, self._voxel_alphas, out=data)

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[DynamicMesh]:
        debug_idx = self._debug_sensors_idx
        if not markers:
            corners = torch.tensor(
                ((-1.0, -1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0)),
                dtype=gs.tc_float,
                device=gs.device,
            )
            quad_verts_idx = torch.tensor(((0, 1, 2), (0, 2, 3)), dtype=gs.tc_int, device=gs.device)
            self._debug_links_idx = torch.tensor(
                [self._sensors[i_s].link_idx for i_s in debug_idx], dtype=gs.tc_int, device=gs.device
            )
            self._debug_cell_spans: list[tuple[slice, slice, float, float]] = []
            vert_off = 0
            cell_off = 0
            for i_s in debug_idx:
                options = self._sensors[i_s].options
                voxel_size = self.voxel_size[i_s]
                cells_idx = torch.meshgrid(
                    *(torch.arange(n, dtype=gs.tc_float, device=gs.device) for n in options.grid_size), indexing="ij"
                )
                cells_pos = self.aabb_min[i_s] + (torch.stack(cells_idx, dim=-1) + 0.5) * voxel_size
                cells_verts = (cells_pos.reshape((-1, 1, 3)) + 0.5 * voxel_size * corners).reshape((-1, 3))
                self._debug_cells_verts[i_s] = cells_verts
                n_cells = len(cells_verts) // 4
                t_min = options.debug_temperature_range[0]
                t_range = options.debug_temperature_range[1] - t_min
                self._debug_cell_spans.append(
                    (
                        slice(cell_off, cell_off + n_cells),
                        slice(vert_off, vert_off + len(cells_verts)),
                        t_min,
                        t_range if t_range > 0.0 else 1.0,
                    )
                )
                cell_off += n_cells
                vert_off += len(cells_verts)
            cells_verts_start = 4 * torch.arange(cell_off, dtype=gs.tc_int, device=gs.device)
            faces = (cells_verts_start[:, None, None] + quad_verts_idx).reshape((-1, 3))
            verts_shape = (self.n_envs_, vert_off)
            verts = torch.zeros((*verts_shape, 3), dtype=gs.tc_float, device=gs.device)
            colors = torch.zeros((*verts_shape, 4), dtype=gs.tc_float, device=gs.device)
            # The cells follow the links, and their colors the temperatures
            invalidated_by = {
                self.solver: (StateChange.GEOMETRY,),
                self: (StateChange.MODEL, StateChange.DYNAMICS),
            }
            is_active = torch.ones(verts_shape[:1], dtype=gs.tc_bool, device=gs.device)
            markers = (
                DynamicMesh(
                    faces, surface=None, verts=verts, colors=colors, is_active=is_active, invalidated_by=invalidated_by
                ),
            )

        links_pos = self.solver.get_links_pos(self._debug_links_idx, envs_idx, relative=False)
        links_quat = self.solver.get_links_quat(self._debug_links_idx, envs_idx, relative=False)
        temps_all = self.read(debug_idx, envs_idx, is_ground_truth=True, copy=None)
        if temps_all.ndim > links_pos.ndim - 1:
            temps_all = temps_all[..., 0, :]
        verts, colors = markers[0].verts, markers[0].colors
        env_sel = slice(None) if envs_idx is None else envs_idx
        for local_i, (i_s, (cell_slice, vert_slice, t_min, t_range)) in enumerate(
            zip(debug_idx, self._debug_cell_spans)
        ):
            temps = temps_all[..., cell_slice]
            temps_rel = ((temps - t_min) / t_range).clamp(0.0, 1.0)
            # The cells are translucent, blue when cool and red when hot
            cells_color = torch.stack(
                (temps_rel, torch.zeros_like(temps_rel), 1.0 - temps_rel, torch.full_like(temps_rel, 0.5)), dim=-1
            )
            verts[env_sel, vert_slice] = gu.transform_by_trans_quat(
                self._debug_cells_verts[i_s],
                links_pos[..., local_i : local_i + 1, :],
                links_quat[..., local_i : local_i + 1, :],
            )
            colors[env_sel, vert_slice] = cells_color.repeat_interleave(4, dim=-2)
        return markers


class TemperatureGridSensor(RigidSensorMixin, SimpleSensor[TemperatureGridOptions, TemperatureGridSensorArray]):
    """Handle of a 3D temperature grid sensor attached to a rigid link."""

    _anchor_entity_cls = frozenset({RigidEntity})

    @gs.assert_built
    @property
    def link_temperatures(self) -> torch.Tensor:
        if not self._array.simulate_all_link_temps:
            return torch.empty((0, 0), dtype=gs.tc_float, device=gs.device)
        self._array._sync_metal_after_graph()
        return qd_to_torch(self._array.temperature_state.links_temp, transpose=True, copy=True)
