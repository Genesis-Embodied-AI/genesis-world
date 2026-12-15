from collections.abc import Iterator
from enum import IntEnum
from typing import ClassVar

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.entities.rigid_entity import RigidEntity
from genesis.engine.render_context import DynamicMesh, Shape
from genesis.engine.solvers.rigid.collider.data import ColliderState
from genesis.engine.solvers.rigid.data import DynState
from genesis.engine.state_change import StateChange
from genesis.options.sensors import TemperatureGrid as TemperatureGridOptions, TemperatureProperties
from genesis.typing import IndexType
from genesis.utils.data import ENVS, ConfigItem, Data, DataItem, DataKind, Size, field, iter_data
from genesis.utils.misc import indices_to_mask, qd_to_torch, tensor_to_array
from genesis.utils.ring_buffer import TensorRingBuffer

from .base_sensor import (
    COLS,
    SENSORS,
    RigidSensorArrayMixin,
    RigidSensorMixin,
    Sensor,
    SensorsCacheInfo,
    SensorsLinksInfo,
    SensorsState,
    SimpleSensor,
    SimpleSensorArray,
)

STEFAN_BOLTZMANN = 5.670374419e-8  # W / (m^2 * K^4)
KELVIN_OFFSET = 273.15
MAX_TEMP = 1000.0  # deg C


class _PROP_IDX(IntEnum):
    BASE_TEMP = 0
    CONDUCTIVITY = 1
    EMISSIVITY = 2
    RHO_CP = 3


class _SCRATCH_IDX(IntEnum):
    OTHER_LINK = 0
    CONTACT_IDX = 1
    DEPTH = 2
    POS_X = 3
    POS_Y = 4
    POS_Z = 5
    NORMAL_X = 6
    NORMAL_Y = 7
    NORMAL_Z = 8
    GROUP_CONTACT_IDX = 9
    GROUP_POS_X = 10
    GROUP_POS_Y = 11
    GROUP_POS_Z = 12
    GROUP_NORMAL_X = 13
    GROUP_NORMAL_Y = 14
    GROUP_NORMAL_Z = 15
    GROUP_DEPTH = 16
    GROUP_POS2_X = 17
    GROUP_POS2_Y = 18


LINKS = Size("links")
MATERIALS = Size("materials")
MAX_CONTACTS = Size("max_contacts")


class TemperatureGridInfo(Data, kind=DataKind.CONSTANT):
    """Thermal material properties and voxel-grid geometry of a temperature grid sensor array."""

    link_to_material_idx: qd.Tensor = field(int, shape=(LINKS,))
    material_properties: qd.Tensor = field(float, shape=(len(_PROP_IDX), MATERIALS))
    link_volume: qd.Tensor = field(float, shape=(LINKS,))
    aabb_min: qd.Tensor = field((float, 3), shape=(SENSORS,))
    grid_size: qd.Tensor = field((int, 3), shape=(SENSORS,))
    voxel_size: qd.Tensor = field((float, 3), shape=(SENSORS,))
    voxel_volume: qd.Tensor = field(float, shape=(SENSORS,))
    contact_depth_weight: qd.Tensor = field(float, shape=(SENSORS,))
    sensor_time_const: qd.Tensor = field(float, shape=(SENSORS,))
    col_sensor_idx: qd.Tensor = field(int, shape=(COLS,))
    col_is_surface: qd.Tensor = field(bool, shape=(COLS,))


class TemperatureGridState(Data, kind=DataKind.STATE):
    """Per-link temperatures (when simulated) and contact-area scratch of a temperature grid sensor array."""

    link_temps: qd.Tensor = field(float, shape=(LINKS, ENVS))
    contact_area: qd.Tensor = field(float, shape=(MAX_CONTACTS, ENVS), kind=DataKind.SCRATCH)
    contact_area_scratch: qd.Tensor = field(float, shape=(MAX_CONTACTS, len(_SCRATCH_IDX), ENVS), kind=DataKind.SCRATCH)


def _compute_K2_rfft3(
    nx: int, ny: int, nz: int, dx: float, dy: float, dz: float, device: torch.device, dtype: torch.dtype, eps: float
) -> torch.Tensor:
    """Squared wave numbers for 3D real FFT: K2[i,j,k] = (2*pi*kx)^2 + (2*pi*ky)^2 + (2*pi*kz)^2 with rfft layout."""
    kx = torch.fft.fftfreq(nx, d=dx, device=device).to(dtype)
    ky = torch.fft.fftfreq(ny, d=dy, device=device).to(dtype)
    kz = torch.fft.rfftfreq(nz, d=dz, device=device).to(dtype)
    K2 = (2 * torch.pi * kx).reshape(-1, 1, 1) ** 2
    K2 = K2 + (2 * torch.pi * ky).reshape(1, -1, 1) ** 2
    K2 = K2 + (2 * torch.pi * kz).reshape(1, 1, -1) ** 2
    K2[0, 0, 0] = max(K2[0, 0, 0], eps)
    # MPS silently ignores the device arg on fftfreq/rfftfreq and creates on CPU, so move explicitly.
    return K2.to(device=device)


def _compute_surface_mask(nx: int, ny: int, nz: int, device: torch.device) -> torch.Tensor:
    """Boolean mask of boundary voxels (at least one face on grid boundary). Shape (nx, ny, nz)."""
    ix, iy, iz = torch.meshgrid(
        torch.arange(nx, device=device), torch.arange(ny, device=device), torch.arange(nz, device=device), indexing="ij"
    )
    return (ix == 0) | (ix == nx - 1) | (iy == 0) | (iy == ny - 1) | (iz == 0) | (iz == nz - 1)


def _apply_diffusion_and_heat_generation(
    cache_sizes: list[int],
    grid_shapes: list[tuple[int, int, int]],
    diffusion_inv_denom: list[torch.Tensor],
    heat_gen_delta_T: list[torch.Tensor | None],
    output: torch.Tensor,
) -> None:
    """Batched FFT semi-implicit diffusion with mirror padding (Neumann BC, no wrap-around)."""
    B = output.shape[0]
    cache_start = 0
    for i_s, size in enumerate(cache_sizes):
        nx, ny, nz = grid_shapes[i_s]
        T = output[:, cache_start : cache_start + size].reshape((B, nx, ny, nz))
        # Mirror-pad to (2*nx, 2*ny, 2*nz) for zero-flux (Neumann) boundaries; avoids FFT wrap-around.
        T_x = torch.cat([T, torch.flip(T, dims=(1,))], dim=1)
        T_xy = torch.cat([T_x, torch.flip(T_x, dims=(2,))], dim=2)
        T_pad = torch.cat([T_xy, torch.flip(T_xy, dims=(3,))], dim=3)
        T_hat = torch.fft.rfftn(T_pad, dim=(1, 2, 3))
        T_hat = T_hat * diffusion_inv_denom[i_s]
        T_pad = torch.fft.irfftn(T_hat, s=(2 * nx, 2 * ny, 2 * nz), dim=(1, 2, 3))
        T = T_pad[:, :nx, :ny, :nz]
        output[:, cache_start : cache_start + size] = T.reshape((B, -1))

        # Add precomputed internal heat generation delta_T = dt * (Q_surface / dz) / rho_cp.
        delta_T = heat_gen_delta_T[i_s]
        if delta_T is not None:
            output[:, cache_start : cache_start + size] += delta_T
        cache_start += size


@qd.func
def _func_polygon_area_from_points_3d(i_b: int, n: int, scratch: qd.Tensor, eps: float) -> float:
    """Area of polygon from scratch buffer."""
    area = gs.qd_float(0.0)
    if n >= 3:
        cx = gs.qd_float(0.0)
        cy = gs.qd_float(0.0)
        cz = gs.qd_float(0.0)
        nx = gs.qd_float(0.0)
        ny = gs.qd_float(0.0)
        nz = gs.qd_float(0.0)
        for i_v in range(n):
            cx = cx + qd.cast(scratch[i_v, _SCRATCH_IDX.GROUP_POS_X, i_b], gs.qd_float)
            cy = cy + qd.cast(scratch[i_v, _SCRATCH_IDX.GROUP_POS_Y, i_b], gs.qd_float)
            cz = cz + qd.cast(scratch[i_v, _SCRATCH_IDX.GROUP_POS_Z, i_b], gs.qd_float)
            nx = nx + qd.cast(scratch[i_v, _SCRATCH_IDX.GROUP_NORMAL_X, i_b], gs.qd_float)
            ny = ny + qd.cast(scratch[i_v, _SCRATCH_IDX.GROUP_NORMAL_Y, i_b], gs.qd_float)
            nz = nz + qd.cast(scratch[i_v, _SCRATCH_IDX.GROUP_NORMAL_Z, i_b], gs.qd_float)
        n_inv = gs.qd_float(1.0) / gs.qd_float(n)
        cx, cy, cz = cx * n_inv, cy * n_inv, cz * n_inv
        nx, ny, nz = nx * n_inv, ny * n_inv, nz * n_inv
        n_norm = qd.sqrt(nx * nx + ny * ny + nz * nz) + eps
        nx, ny, nz = nx / n_norm, ny / n_norm, nz / n_norm
        i_axis = 0 if qd.abs(nx) < gs.qd_float(0.9) else 1
        ux = gs.qd_float(0.0)
        uy = gs.qd_float(0.0)
        uz = gs.qd_float(0.0)
        if i_axis == 0:
            ux = gs.qd_float(1.0)
        else:
            uy = gs.qd_float(1.0)
        dot = ux * nx + uy * ny + uz * nz
        ux, uy, uz = ux - dot * nx, uy - dot * ny, uz - dot * nz
        u_norm = qd.sqrt(ux * ux + uy * uy + uz * uz) + eps
        ux, uy, uz = ux / u_norm, uy / u_norm, uz / u_norm
        vx = ny * uz - nz * uy
        vy = nz * ux - nx * uz
        vz = nx * uy - ny * ux
        v_norm = qd.sqrt(vx * vx + vy * vy + vz * vz) + eps
        vx, vy, vz = vx / v_norm, vy / v_norm, vz / v_norm
        for i_v in range(n):
            rx = scratch[i_v, _SCRATCH_IDX.GROUP_POS_X, i_b] - cx
            ry = scratch[i_v, _SCRATCH_IDX.GROUP_POS_Y, i_b] - cy
            rz = scratch[i_v, _SCRATCH_IDX.GROUP_POS_Z, i_b] - cz
            scratch[i_v, _SCRATCH_IDX.GROUP_POS2_X, i_b] = rx * ux + ry * uy + rz * uz
            scratch[i_v, _SCRATCH_IDX.GROUP_POS2_Y, i_b] = rx * vx + ry * vy + rz * vz
        for i_v in range(1, n):
            key_x = scratch[i_v, _SCRATCH_IDX.GROUP_POS2_X, i_b]
            key_y = scratch[i_v, _SCRATCH_IDX.GROUP_POS2_Y, i_b]
            j_v = i_v - 1
            key_angle = qd.atan2(key_y, key_x)
            while (
                j_v >= 0
                and qd.atan2(scratch[j_v, _SCRATCH_IDX.GROUP_POS2_Y, i_b], scratch[j_v, _SCRATCH_IDX.GROUP_POS2_X, i_b])
                > key_angle
            ):
                scratch[j_v + 1, _SCRATCH_IDX.GROUP_POS2_X, i_b] = scratch[j_v, _SCRATCH_IDX.GROUP_POS2_X, i_b]
                scratch[j_v + 1, _SCRATCH_IDX.GROUP_POS2_Y, i_b] = scratch[j_v, _SCRATCH_IDX.GROUP_POS2_Y, i_b]
                j_v = j_v - 1
            scratch[j_v + 1, _SCRATCH_IDX.GROUP_POS2_X, i_b] = key_x
            scratch[j_v + 1, _SCRATCH_IDX.GROUP_POS2_Y, i_b] = key_y
        for i_v in range(n):
            i_v_next = (i_v + 1) % n
            area = (
                area
                + scratch[i_v, _SCRATCH_IDX.GROUP_POS2_X, i_b] * scratch[i_v_next, _SCRATCH_IDX.GROUP_POS2_Y, i_b]
                - scratch[i_v_next, _SCRATCH_IDX.GROUP_POS2_X, i_b] * scratch[i_v, _SCRATCH_IDX.GROUP_POS2_Y, i_b]
            )
        area = qd.abs(area) * gs.qd_float(0.5)

    return area


@qd.func
def _func_conductivity_eff(conductivity_a: float, conductivity_b: float, eps: float) -> float:
    """Return the effective conductivity of two conductors in series, their harmonic mean regularized by eps."""
    return gs.qd_float(2.0) * conductivity_a * conductivity_b / (conductivity_a + conductivity_b + eps)


@qd.kernel(fastcache=True)
def _kernel_contact_heat(
    dt: float,
    output: qd.Tensor,
    dyn_state: DynState,
    collider_state: ColliderState,
    temperature_state: TemperatureGridState,
    sensors_cache_info: SensorsCacheInfo,
    links_info: SensorsLinksInfo,
    temperature_info: TemperatureGridInfo,
    eps: float,
    has_links_temp: qd.template(),
):
    """Compute per-contact areas and apply conductive contact heat transfer to sensor grids and links in one launch."""
    B = output.shape[1]
    n_sensors = links_info.links_idx.shape[0]

    # Contact patch area per active contact, shared equally among contacts of the same link pair
    for i_b in range(B):
        for i_c in range(temperature_state.contact_area.shape[0]):
            temperature_state.contact_area[i_c, i_b] = gs.qd_float(0.0)
        n_contacts = collider_state.n_contacts[i_b]
        for i_c_ in range(n_contacts):
            i_c = collider_state.contact_sort_idx[i_c_, i_b]
            i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
            i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
            temperature_state.contact_area_scratch[i_c_, _SCRATCH_IDX.OTHER_LINK, i_b] = gs.qd_float(i_lb)
            temperature_state.contact_area_scratch[i_c_, _SCRATCH_IDX.CONTACT_IDX, i_b] = gs.qd_float(i_c_)
            temperature_state.contact_area_scratch[i_c_, _SCRATCH_IDX.DEPTH, i_b] = (
                collider_state.contact_data.penetration[i_c, i_b]
            )
            contact_pos = collider_state.contact_data.pos[i_c, i_b]
            link_pos = dyn_state.links.pos[i_la, i_b]
            link_quat = dyn_state.links.quat[i_la, i_b]
            contact_pos_local = gu.qd_inv_transform_by_trans_quat(contact_pos, link_pos, link_quat)
            temperature_state.contact_area_scratch[i_c_, _SCRATCH_IDX.POS_X, i_b] = contact_pos_local.x
            temperature_state.contact_area_scratch[i_c_, _SCRATCH_IDX.POS_Y, i_b] = contact_pos_local.y
            temperature_state.contact_area_scratch[i_c_, _SCRATCH_IDX.POS_Z, i_b] = contact_pos_local.z
            normal = collider_state.contact_data.normal[i_c, i_b]
            temperature_state.contact_area_scratch[i_c_, _SCRATCH_IDX.NORMAL_X, i_b] = normal.x
            temperature_state.contact_area_scratch[i_c_, _SCRATCH_IDX.NORMAL_Y, i_b] = normal.y
            temperature_state.contact_area_scratch[i_c_, _SCRATCH_IDX.NORMAL_Z, i_b] = normal.z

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
                        temperature_state.contact_area_scratch[
                            n_contacts_group, _SCRATCH_IDX.GROUP_CONTACT_IDX, i_b
                        ] = temperature_state.contact_area_scratch[j_c_, _SCRATCH_IDX.CONTACT_IDX, i_b]
                        temperature_state.contact_area_scratch[n_contacts_group, _SCRATCH_IDX.GROUP_POS_X, i_b] = (
                            temperature_state.contact_area_scratch[j_c_, _SCRATCH_IDX.POS_X, i_b]
                        )
                        temperature_state.contact_area_scratch[n_contacts_group, _SCRATCH_IDX.GROUP_POS_Y, i_b] = (
                            temperature_state.contact_area_scratch[j_c_, _SCRATCH_IDX.POS_Y, i_b]
                        )
                        temperature_state.contact_area_scratch[n_contacts_group, _SCRATCH_IDX.GROUP_POS_Z, i_b] = (
                            temperature_state.contact_area_scratch[j_c_, _SCRATCH_IDX.POS_Z, i_b]
                        )
                        temperature_state.contact_area_scratch[n_contacts_group, _SCRATCH_IDX.GROUP_NORMAL_X, i_b] = (
                            temperature_state.contact_area_scratch[j_c_, _SCRATCH_IDX.NORMAL_X, i_b]
                        )
                        temperature_state.contact_area_scratch[n_contacts_group, _SCRATCH_IDX.GROUP_NORMAL_Y, i_b] = (
                            temperature_state.contact_area_scratch[j_c_, _SCRATCH_IDX.NORMAL_Y, i_b]
                        )
                        temperature_state.contact_area_scratch[n_contacts_group, _SCRATCH_IDX.GROUP_NORMAL_Z, i_b] = (
                            temperature_state.contact_area_scratch[j_c_, _SCRATCH_IDX.NORMAL_Z, i_b]
                        )
                        temperature_state.contact_area_scratch[n_contacts_group, _SCRATCH_IDX.GROUP_DEPTH, i_b] = (
                            temperature_state.contact_area_scratch[j_c_, _SCRATCH_IDX.DEPTH, i_b]
                        )
                        n_contacts_group = n_contacts_group + 1

                group_area = eps
                if n_contacts_group >= 3:
                    group_area = _func_polygon_area_from_points_3d(
                        i_b, n_contacts_group, temperature_state.contact_area_scratch, eps
                    )
                else:
                    for i_v in range(n_contacts_group):
                        depth = temperature_state.contact_area_scratch[i_v, _SCRATCH_IDX.GROUP_DEPTH, i_b]
                        group_area = group_area + depth * qd.cast(qd.math.pi, gs.qd_float)

                area_per_contact = group_area / (gs.qd_float(n_contacts_group) + eps)
                for i_v in range(n_contacts_group):
                    j_c_ = gs.qd_int(temperature_state.contact_area_scratch[i_v, _SCRATCH_IDX.GROUP_CONTACT_IDX, i_b])
                    temperature_state.contact_area[j_c_, i_b] = area_per_contact

    # Grid update: only for contacts that involve a sensorized link
    for i_s, i_b in qd.ndrange(n_sensors, B):
        i_l_sensor = links_info.links_idx[i_s]
        depth_weight_i = temperature_info.contact_depth_weight[i_s]
        i_cache_start = sensors_cache_info.cache_start[i_s]
        grid_size_i = temperature_info.grid_size[i_s]
        n_cells_x, n_cells_y, n_cells_z = grid_size_i[0], grid_size_i[1], grid_size_i[2]
        vol = temperature_info.voxel_volume[i_s] + eps
        i_mat_sensor = temperature_info.link_to_material_idx[i_l_sensor]
        if i_mat_sensor >= 0:
            rho_cp = temperature_info.material_properties[_PROP_IDX.RHO_CP, i_mat_sensor] + eps
            conductivity_sensor = temperature_info.material_properties[_PROP_IDX.CONDUCTIVITY, i_mat_sensor]
            aabb_min_i = temperature_info.aabb_min[i_s]
            voxel_size_i = temperature_info.voxel_size[i_s] + eps
            n_contacts = collider_state.n_contacts[i_b]
            for i_c_ in range(n_contacts):
                i_c = collider_state.contact_sort_idx[i_c_, i_b]
                i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
                i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
                if i_la == i_l_sensor or i_lb == i_l_sensor:
                    i_l_other = i_lb if i_la == i_l_sensor else i_la
                    i_mat_other = temperature_info.link_to_material_idx[i_l_other]
                    if i_mat_other >= 0:
                        T_other = temperature_info.material_properties[_PROP_IDX.BASE_TEMP, i_mat_other]
                        if qd.static(has_links_temp):
                            T_other = temperature_state.link_temps[i_l_other, i_b]
                        conductivity_other = temperature_info.material_properties[_PROP_IDX.CONDUCTIVITY, i_mat_other]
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
                        T_cell = output[i_cache_start + i_cell_, i_b]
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
                        output[i_cache_start + i_cell_, i_b] = T_cell + delta_T

    # Link temps update for all contacts (both links) when has_links_temp
    if qd.static(has_links_temp):
        for i_b in range(B):
            n_contacts = collider_state.n_contacts[i_b]
            for i_c_ in range(n_contacts):
                i_c = collider_state.contact_sort_idx[i_c_, i_b]
                i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
                i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
                i_mat_a = temperature_info.link_to_material_idx[i_la]
                i_mat_b = temperature_info.link_to_material_idx[i_lb]
                if i_mat_a >= 0 and i_mat_b >= 0:
                    T_a = temperature_state.link_temps[i_la, i_b]
                    T_b = temperature_state.link_temps[i_lb, i_b]
                    conductivity_a = temperature_info.material_properties[_PROP_IDX.CONDUCTIVITY, i_mat_a] + eps
                    conductivity_b = temperature_info.material_properties[_PROP_IDX.CONDUCTIVITY, i_mat_b] + eps
                    conductivity_eff = _func_conductivity_eff(conductivity_a, conductivity_b, eps)
                    area = temperature_state.contact_area[i_c_, i_b] + eps
                    vol_a = temperature_info.link_volume[i_la] + eps
                    vol_b = temperature_info.link_volume[i_lb] + eps
                    length_scale = (vol_a + vol_b) / (gs.qd_float(2.0) * area)
                    flux = conductivity_eff * (T_a - T_b) / length_scale
                    power = flux * area
                    rho_cp_vol_a = temperature_info.material_properties[_PROP_IDX.RHO_CP, i_mat_a] * vol_a + eps
                    rho_cp_vol_b = temperature_info.material_properties[_PROP_IDX.RHO_CP, i_mat_b] * vol_b + eps
                    delta_T_a = gs.qd_float(-1.0) * dt * power / rho_cp_vol_a
                    delta_T_b = dt * power / rho_cp_vol_b
                    temperature_state.link_temps[i_la, i_b] = temperature_state.link_temps[i_la, i_b] + delta_T_a
                    temperature_state.link_temps[i_lb, i_b] = temperature_state.link_temps[i_lb, i_b] + delta_T_b


@qd.func
def _func_radiation_convection_delta_T(
    T: float,
    emissivity: float,
    convection_coeff: float,
    ambient_temp: float,
    rho_cp_vol: float,
    dt: float,
    stefan_boltzmann: float,
    kelvin_offset: float,
    eps: float,
) -> float:
    """Temperature change (to subtract) from radiation + convection: dt * (q_rad + q_conv) / (rho_cp * vol)."""
    T_K = T + kelvin_offset
    T_amb_K = ambient_temp + kelvin_offset
    T_K2 = T_K * T_K
    T_amb_K2 = T_amb_K * T_amb_K
    q_rad = emissivity * stefan_boltzmann * (T_K2 * T_K2 - T_amb_K2 * T_amb_K2)
    q_conv = convection_coeff * (T - ambient_temp)
    return dt * (q_rad + q_conv) / (rho_cp_vol + eps)


@qd.kernel(fastcache=True)
def _kernel_radiation_convection(
    dt: float,
    ambient_temp: float,
    convection_coeff: float,
    stefan_boltzmann: float,
    kelvin_offset: float,
    max_temp: float,
    sensors_state: SensorsState,
    temperature_state: TemperatureGridState,
    links_info: SensorsLinksInfo,
    temperature_info: TemperatureGridInfo,
    eps: float,
    has_links_temp: qd.template(),
):
    """Clamp grid temperatures and apply radiation + convection to surface voxels and (when simulated) link temps."""
    n_cols = sensors_state.ground_truth_cache.shape[0]
    B = sensors_state.ground_truth_cache.shape[1]

    for i_col, i_b in qd.ndrange(n_cols, B):
        T = qd.max(-max_temp, qd.min(max_temp, sensors_state.ground_truth_cache[i_col, i_b]))
        if temperature_info.col_is_surface[i_col]:
            i_s = temperature_info.col_sensor_idx[i_col]
            i_l = links_info.links_idx[i_s]
            i_mat = temperature_info.link_to_material_idx[i_l]
            vol = qd.max(temperature_info.voxel_volume[i_s], eps)
            emissivity = temperature_info.material_properties[_PROP_IDX.EMISSIVITY, i_mat]
            rho_cp = temperature_info.material_properties[_PROP_IDX.RHO_CP, i_mat]
            T = T - _func_radiation_convection_delta_T(
                T, emissivity, convection_coeff, ambient_temp, rho_cp * vol, dt, stefan_boltzmann, kelvin_offset, eps
            )
        sensors_state.ground_truth_cache[i_col, i_b] = T

    if qd.static(has_links_temp):
        n_links = temperature_state.link_temps.shape[0]
        for i_l, i_b in qd.ndrange(n_links, B):
            i_mat = temperature_info.link_to_material_idx[i_l]
            if i_mat >= 0:
                T = temperature_state.link_temps[i_l, i_b]
                emissivity = temperature_info.material_properties[_PROP_IDX.EMISSIVITY, i_mat]
                rho_cp = temperature_info.material_properties[_PROP_IDX.RHO_CP, i_mat]
                vol = temperature_info.link_volume[i_l]
                temperature_state.link_temps[i_l, i_b] = T - _func_radiation_convection_delta_T(
                    T,
                    emissivity,
                    convection_coeff,
                    ambient_temp,
                    rho_cp * vol,
                    dt,
                    stefan_boltzmann,
                    kelvin_offset,
                    eps,
                )


@qd.kernel(fastcache=True)
def _kernel_temperature_rc_filter(
    i_slot: int,
    i_prev_slot: int,
    dt: float,
    sensors_state: SensorsState,
    temperature_info: TemperatureGridInfo,
):
    """Apply the first-order RC filter in place on slot ``i_slot`` of ``measured_timeline``."""
    n_cols = sensors_state.measured_timeline.shape[1]
    B = sensors_state.measured_timeline.shape[2]
    for i_col, i_b in qd.ndrange(n_cols, B):
        i_s = temperature_info.col_sensor_idx[i_col]
        tau = temperature_info.sensor_time_const[i_s]
        if tau > gs.qd_float(0.0):
            T_raw = sensors_state.measured_timeline[i_slot, i_col, i_b]
            T_prev = sensors_state.measured_timeline[i_prev_slot, i_col, i_b]
            sensors_state.measured_timeline[i_slot, i_col, i_b] = T_prev + (dt / tau) * (T_raw - T_prev)


class TemperatureGridSensorArray(RigidSensorArrayMixin, SimpleSensorArray[TemperatureGridOptions, torch.Tensor]):
    """Array of all temperature grid sensors in a scene.

    Its change log records the changes of the temperatures, the state of the sensors that each measurement advances.
    """

    _is_qd_raw_data: ClassVar[bool] = True
    _sync_torch_transform: ClassVar[bool] = False

    def _get_return_format(self, sensor: Sensor) -> tuple[tuple[int, int, int], ...]:
        return (sensor.options.grid_size,)

    def _get_cache_dtype(self) -> torch.dtype:
        return gs.tc_float

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        solver = self.solver
        self.ambient_temperature = 21.0
        self.convection_coeff = 1.0
        self.simulate_all_link_temps = False
        properties_dict: dict[int, TemperatureProperties] = {}

        for sensor in self._sensors:
            opts = sensor.options
            if opts.ambient_temperature is not None:
                self.ambient_temperature = opts.ambient_temperature
            if opts.convection_coefficient is not None:
                self.convection_coeff = opts.convection_coefficient
            if opts.simulate_all_link_temperatures:
                self.simulate_all_link_temps = True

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
        link_to_material_idx_np = np.full((solver.n_links,), 0 if -1 in properties_dict else -1, dtype=gs.np_int)
        material_props_np = np.empty((len(_PROP_IDX), len(properties_dict)), dtype=gs.np_float)
        # Sort by link index so default properties (-1) sit at column 0
        for i, (prop_idx, props) in enumerate(sorted(properties_dict.items(), key=lambda x: x[0])):
            material_props_np[:, i] = (
                props.base_temperature,
                props.conductivity,
                props.emissivity,
                props.density * props.specific_heat,
            )
            if prop_idx >= 0:
                link_to_material_idx_np[prop_idx] = i

        max_raw_contacts = int(solver.collider.collider_info.max_raw_contacts[None])
        self.temperature_info = TemperatureGridInfo(
            sizes={
                "links": solver.n_links,
                "materials": len(properties_dict),
                "sensors": self.n_sensors,
                "cols": self.n_cols,
            },
            unused={TemperatureGridInfo.link_volume: not self.simulate_all_link_temps},
        )
        self.temperature_state = TemperatureGridState(
            sizes={"links": solver.n_links, "max_contacts": max_raw_contacts, "envs": solver.n_envs_},
            unused={TemperatureGridState.link_temps: not self.simulate_all_link_temps},
        )
        self.temperature_info.link_to_material_idx.from_numpy(link_to_material_idx_np)
        self.temperature_info.material_properties.from_numpy(material_props_np)
        self.link_to_material_idx = qd_to_torch(self.temperature_info.link_to_material_idx, copy=False)
        self.link_material_properties = qd_to_torch(self.temperature_info.material_properties, copy=False)

        if self.simulate_all_link_temps:
            self.link_temps = qd_to_torch(self.temperature_state.link_temps, transpose=True, copy=False)
            link_volume_np = np.zeros((solver.n_links,), dtype=gs.np_float)
            for entity in solver._entities:
                for link in entity.links:
                    if link.n_geoms > 0:
                        aabb = link.get_AABB()
                        if aabb.ndim == 3:
                            aabb = aabb[0]
                        link_volume_np[link.idx] = float((aabb[1] - aabb[0]).prod().clamp(min=gs.EPS).item())
            self.temperature_info.link_volume.from_numpy(link_volume_np)
            self.link_volume = qd_to_torch(self.temperature_info.link_volume, copy=False)
            link_base_T = self.link_material_properties[_PROP_IDX.BASE_TEMP]
            base_T_per_link = torch.where(
                self.link_to_material_idx >= 0,
                link_base_T[self.link_to_material_idx.clamp(min=0)],
                torch.tensor(self.ambient_temperature, dtype=gs.tc_float, device=gs.device),
            )
            self.link_temps.copy_(base_T_per_link.unsqueeze(0).expand(solver.n_envs_, -1))
        else:
            self.link_temps = torch.empty((0, 0), dtype=gs.tc_float, device=gs.device)
            self.link_volume = torch.empty((0,), dtype=gs.tc_float, device=gs.device)

        # Per-sensor geometry and precomputed spectral diffusion / heat-generation tables
        aabb_min_list: list[torch.Tensor] = []
        aabb_extent_list: list[torch.Tensor] = []
        grid_size_list: list[torch.Tensor] = []
        voxel_size_list: list[torch.Tensor] = []
        voxel_volume_list: list[torch.Tensor] = []
        surface_mask_list: list[np.ndarray] = []
        self.diffusion_grid_shapes: list[tuple[int, int, int]] = []
        self.diffusion_inv_denom: list[torch.Tensor] = []
        self.heat_gen_delta_T: list[torch.Tensor | None] = []
        for sensor in self._sensors:
            opts = sensor.options
            link = sensor.link
            aabb_world = link.get_AABB()
            if aabb_world.ndim == 2:
                aabb_world = aabb_world.unsqueeze(0)
            aabb_min_w, aabb_max_w = aabb_world[0, 0], aabb_world[0, 1]
            link_pos, link_quat = link.get_pos(relative=False), link.get_quat(relative=False)
            if link_pos.ndim == 2:
                link_pos, link_quat = link_pos[0], link_quat[0]
            aabb_min_local = gu.inv_transform_by_trans_quat(aabb_min_w, link_pos, link_quat)
            aabb_max_local = gu.inv_transform_by_trans_quat(aabb_max_w, link_pos, link_quat)
            aabb_extent = (aabb_max_local - aabb_min_local).reshape(3)
            grid_size_t = torch.tensor(opts.grid_size, dtype=gs.tc_int, device=gs.device)
            voxel_size = aabb_extent / grid_size_t

            aabb_min_list.append(aabb_min_local)
            aabb_extent_list.append(aabb_extent)
            grid_size_list.append(grid_size_t)
            voxel_size_list.append(voxel_size)
            voxel_volume_list.append(voxel_size.prod())

            dx, dy, dz = voxel_size.tolist()
            nx, ny, nz = opts.grid_size
            mat_idx = int(link_to_material_idx_np[sensor.link_idx])
            conductivity = float(material_props_np[_PROP_IDX.CONDUCTIVITY, mat_idx])
            rho_cp = float(material_props_np[_PROP_IDX.RHO_CP, mat_idx])
            alpha = conductivity / rho_cp
            K2 = _compute_K2_rfft3(nx * 2, ny * 2, nz * 2, dx, dy, dz, gs.device, gs.tc_float, gs.EPS)
            self.diffusion_grid_shapes.append((nx, ny, nz))
            self.diffusion_inv_denom.append(1.0 / (1.0 + self._dt * alpha * K2))
            surface_mask_list.append(
                tensor_to_array(_compute_surface_mask(nx, ny, nz, gs.device), dtype=gs.np_bool).reshape(-1)
            )
            if opts.heat_generation is not None:
                q = torch.tensor(opts.heat_generation, dtype=gs.tc_float, device=gs.device)
                if q.shape != (nx, ny, nz):
                    raise ValueError(
                        f"heat_generation shape {tuple(q.shape)} does not match grid_size ({nx}, {ny}, {nz})"
                    )
                self.heat_gen_delta_T.append(self._dt * (q.reshape(-1) / max(dz, gs.EPS)) / rho_cp)
            else:
                self.heat_gen_delta_T.append(None)

        time_consts = [sensor.options.sensor_time_constant for sensor in self._sensors]
        self.has_any_time_const = any(tau > 0.0 for tau in time_consts)
        self.temperature_info.aabb_min.from_numpy(tensor_to_array(torch.stack(aabb_min_list), dtype=gs.np_float))
        self.temperature_info.grid_size.from_numpy(tensor_to_array(torch.stack(grid_size_list), dtype=gs.np_int))
        self.temperature_info.voxel_size.from_numpy(tensor_to_array(torch.stack(voxel_size_list), dtype=gs.np_float))
        self.temperature_info.voxel_volume.from_numpy(
            tensor_to_array(torch.stack(voxel_volume_list), dtype=gs.np_float)
        )
        self.temperature_info.contact_depth_weight.from_numpy(
            np.array([sensor.options.contact_depth_weight for sensor in self._sensors], dtype=gs.np_float)
        )
        self.temperature_info.sensor_time_const.from_numpy(np.array(time_consts, dtype=gs.np_float))
        self.temperature_info.col_sensor_idx.from_numpy(
            np.concatenate([np.full(size, i_s, dtype=gs.np_int) for i_s, size in enumerate(self.cache_sizes)])
        )
        self.temperature_info.col_is_surface.from_numpy(np.concatenate(surface_mask_list))
        self.aabb_min = qd_to_torch(self.temperature_info.aabb_min, copy=False)
        self.aabb_extent = torch.stack(aabb_extent_list)
        self.grid_size = qd_to_torch(self.temperature_info.grid_size, copy=False)
        self.voxel_size = qd_to_torch(self.temperature_info.voxel_size, copy=False)
        self.voxel_volume = qd_to_torch(self.temperature_info.voxel_volume, copy=False)
        # Cached cell vertices for debug markers, built lazily on first marker update
        self._debug_cells_verts: list[torch.Tensor | None] = [None] * self.n_sensors
        if gs.backend == gs.metal:
            torch.mps.synchronize()

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "temperature_info")
        yield from iter_data(self, "temperature_state")

    def reset(self, envs_idx: IndexType | None = None) -> None:
        super().reset(envs_idx)
        envs_mask = indices_to_mask(slice(None) if envs_idx is None else envs_idx)
        sensors_mat_idx = self.link_to_material_idx[self.links_idx]
        sensors_base_T = self.link_material_properties[_PROP_IDX.BASE_TEMP][sensors_mat_idx]
        start = 0
        for i_s, size in enumerate(self.cache_sizes):
            self._ground_truth_cache[(*envs_mask, slice(start, start + size))] = sensors_base_T[i_s]
            start += size
        if self.link_temps.numel() > 0:
            link_base_T = self.link_material_properties[_PROP_IDX.BASE_TEMP]
            base_T_per_link = torch.where(
                self.link_to_material_idx >= 0,
                link_base_T[self.link_to_material_idx.clamp(min=0)],
                torch.tensor(self.ambient_temperature, dtype=gs.tc_float, device=self.link_temps.device),
            )
            self.link_temps[envs_mask] = base_T_per_link
        if gs.backend == gs.metal:
            torch.mps.synchronize()
        self.changelog.add(StateChange.DYNAMICS, envs_idx=envs_idx)

    def _update_raw_data(self) -> None:
        solver = self.solver
        dt = self._dt
        raw_data = self._ground_truth_cache
        # The measurement advances the temperatures, which the readings it makes sample as they stand
        self.changelog.commit()

        # 1) Batched FFT semi-implicit diffusion + 2) Heat generation (on torch stream)
        if gs.backend == gs.metal:
            qd.sync()
        _apply_diffusion_and_heat_generation(
            self.cache_sizes,
            self.diffusion_grid_shapes,
            self.diffusion_inv_denom,
            self.heat_gen_delta_T,
            raw_data,
        )
        # Flush torch writes to raw_data before Quadrants kernels read it on Metal
        if gs.backend == gs.metal:
            torch.mps.synchronize()
        # 3) Contact heat transfer (contact patch areas and conduction packed in one launch)
        collider_state = solver.collider.collider_state
        _kernel_contact_heat(
            dt,
            self.sensors_state.ground_truth_cache,
            solver.dyn_state,
            collider_state,
            self.temperature_state,
            self.sensors_cache_info,
            self.links_info,
            self.temperature_info,
            gs.EPS,
            has_links_temp=self.simulate_all_link_temps,
        )
        # 4) Clamp + radiation and convection on surface voxels and simulated link temperatures
        _kernel_radiation_convection(
            dt,
            self.ambient_temperature,
            self.convection_coeff,
            STEFAN_BOLTZMANN,
            KELVIN_OFFSET,
            MAX_TEMP,
            self.sensors_state,
            self.temperature_state,
            self.links_info,
            self.temperature_info,
            eps=gs.EPS,
            has_links_temp=self.simulate_all_link_temps,
        )

    def _apply_transform(self, data: torch.Tensor, timeline: TensorRingBuffer, *, is_measured: bool) -> None:
        # First-order RC filter modelling the sensor element's thermal response time. Measured-only so ground truth
        # exposes the raw simulated temperature unchanged.
        if not is_measured or not self.has_any_time_const:
            return
        i_slot = int(timeline.idx)
        i_prev_slot = (i_slot - 1) % timeline.N
        _kernel_temperature_rc_filter(i_slot, i_prev_slot, self._dt, self.sensors_state, self.temperature_info)

    def _update_markers(
        self, i_s: int, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None
    ) -> tuple[DynamicMesh]:
        sensor = self._sensors[i_s]
        options = sensor.options
        if not markers:
            voxel_size = self.voxel_size[i_s]
            cells_idx = torch.meshgrid(
                *(torch.arange(n, dtype=gs.tc_float, device=gs.device) for n in options.grid_size), indexing="ij"
            )
            cells_pos = self.aabb_min[i_s] + (torch.stack(cells_idx, dim=-1) + 0.5) * voxel_size
            corners = torch.tensor(
                (
                    (-1.0, -1.0, 1.0),
                    (1.0, -1.0, 1.0),
                    (1.0, 1.0, 1.0),
                    (-1.0, 1.0, 1.0),
                ),
                dtype=gs.tc_float,
                device=gs.device,
            )
            cells_verts = (cells_pos.reshape((-1, 1, 3)) + 0.5 * voxel_size * corners).reshape((-1, 3))
            self._debug_cells_verts[i_s] = cells_verts
            quad_verts_idx = torch.tensor(((0, 1, 2), (0, 2, 3)), dtype=gs.tc_int, device=gs.device)
            cells_verts_start = 4 * torch.arange(len(cells_verts) // 4, dtype=gs.tc_int, device=gs.device)
            faces = (cells_verts_start[:, None, None] + quad_verts_idx).reshape((-1, 3))
            verts_shape = (self.n_envs_, len(cells_verts))
            verts = torch.zeros((*verts_shape, 3), dtype=gs.tc_float, device=gs.device)
            colors = torch.zeros((*verts_shape, 4), dtype=gs.tc_float, device=gs.device)
            # The cells follow the link, and their colors the temperatures
            invalidated_by = {
                sensor.link.entity.solver: (StateChange.GEOMETRY,),
                sensor: (StateChange.MODEL,),
                self: (StateChange.DYNAMICS,),
            }
            is_active = torch.ones(verts_shape[:1], dtype=gs.tc_bool, device=gs.device)
            markers = (
                DynamicMesh(
                    faces, surface=None, verts=verts, colors=colors, is_active=is_active, invalidated_by=invalidated_by
                ),
            )
        link_pos = sensor.link.get_pos(envs_idx, relative=False)[..., None, :]
        link_quat = sensor.link.get_quat(envs_idx, relative=False)[..., None, :]
        temps = sensor.read_ground_truth(envs_idx).reshape((*link_pos.shape[:-2], -1))
        t_min = options.debug_temperature_range[0]
        t_range = options.debug_temperature_range[1] - t_min
        temps_rel = ((temps - t_min) / (t_range if t_range > 0.0 else 1.0)).clamp(0.0, 1.0)
        # The cells are translucent, blue when cool and red when hot
        cells_color = torch.stack(
            (temps_rel, torch.zeros_like(temps_rel), 1.0 - temps_rel, torch.full_like(temps_rel, 0.5)), dim=-1
        )
        verts, colors = markers[0].verts, markers[0].colors
        verts[envs_idx] = gu.transform_by_trans_quat(self._debug_cells_verts[i_s], link_pos, link_quat)
        colors[envs_idx] = cells_color.repeat_interleave(4, dim=-2)
        return markers


class TemperatureGridSensor(RigidSensorMixin, SimpleSensor[TemperatureGridOptions, TemperatureGridSensorArray]):
    """Handle of a 3D temperature grid sensor attached to a rigid link."""

    _anchor_entity_cls = frozenset({RigidEntity})

    @gs.assert_built
    @property
    def link_temperatures(self) -> torch.Tensor:
        if gs.backend == gs.metal:
            qd.sync()
        return self._array.link_temps
