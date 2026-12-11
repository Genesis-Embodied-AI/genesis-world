from dataclasses import dataclass, field
from enum import IntEnum
from typing import ClassVar

import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.entities.rigid_entity import RigidEntity
from genesis.engine.render_context import DynamicMesh, Shape
from genesis.engine.solvers.rigid.collider.data import ColliderState
from genesis.engine.solvers.rigid.data import DynState
from genesis.engine.state_change import ChangeLog, StateChange, TrackableMixin
from genesis.options.sensors import TemperatureGrid as TemperatureGridOptions, TemperatureProperties
from genesis.utils.misc import concat_with_tensor, make_tensor_field
from genesis.utils.ring_buffer import TensorRingBuffer

from .base_sensor import (
    RigidSensorMetadataMixin,
    RigidSensorMixin,
    SimpleSensor,
    SimpleSensorMetadata,
)

STEFAN_BOLTZMANN = 5.670374419e-8  # W / (m²·K⁴)
KELVIN_OFFSET = 273.15
MAX_TEMP = 1000.0  # °C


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
    heat_generation: list[torch.Tensor | None],
    voxel_size: torch.Tensor,
    sensors_link_idx: torch.Tensor,
    links_material_idx: torch.Tensor,
    materials_rho_cp: torch.Tensor,
    materials_conductivity: torch.Tensor,
    K2_spectral: list[torch.Tensor],
    dt: float,
    eps: float,
    output: torch.Tensor,
) -> None:
    """Batched FFT semi-implicit diffusion with mirror padding (Neumann BC, no wrap-around)."""
    B = output.shape[-1]
    cache_start = 0
    for i_s in range(len(cache_sizes)):
        size = cache_sizes[i_s]
        # The spectrum spans the mirror-padded grid (2 * nx, 2 * ny, 2 * nz), halved along z by the real FFT
        nx, ny, nz = K2_spectral[i_s].shape[0] // 2, K2_spectral[i_s].shape[1] // 2, K2_spectral[i_s].shape[2] - 1
        mat_idx = links_material_idx[sensors_link_idx[i_s]]
        rho_cp = materials_rho_cp[mat_idx]
        conductivity = materials_conductivity[mat_idx]
        alpha = conductivity / rho_cp
        T = output[cache_start : cache_start + size].view(nx, ny, nz, B)
        # Mirror-pad to (2*nx, 2*ny, 2*nz) for zero-flux (Neumann) boundaries; avoids FFT wrap-around.
        T_x = torch.cat([T, torch.flip(T, dims=(0,))], dim=0)
        T_xy = torch.cat([T_x, torch.flip(T_x, dims=(1,))], dim=1)
        T_pad = torch.cat([T_xy, torch.flip(T_xy, dims=(2,))], dim=2)
        T_hat = torch.fft.rfftn(T_pad, dim=(0, 1, 2))
        T_hat = T_hat / (1.0 + dt * alpha * K2_spectral[i_s].unsqueeze(-1))
        T_pad = torch.fft.irfftn(T_hat, s=(2 * nx, 2 * ny, 2 * nz), dim=(0, 1, 2))
        T = T_pad[:nx, :ny, :nz]
        output[cache_start : cache_start + size] = T.reshape(-1, B)

        # Add internal heat generation (W/m² -> Q_vol = Q_surface / dz).
        q = heat_generation[i_s]
        if q is not None:
            dz = voxel_size[i_s, 2].clamp(min=eps)
            Q_vol = q.reshape(-1) / dz
            delta_T = dt * Q_vol / rho_cp
            output[cache_start : cache_start + size] += delta_T.unsqueeze(-1).expand(-1, B)
        cache_start += size


@qd.func
def _func_polygon_area_from_points_3d(i_b: int, n: int, scratch: qd.types.ndarray(), eps: float) -> float:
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
            cx = cx + qd.cast(scratch[i_b, i_v, _SCRATCH_IDX.GROUP_POS_X], gs.qd_float)
            cy = cy + qd.cast(scratch[i_b, i_v, _SCRATCH_IDX.GROUP_POS_Y], gs.qd_float)
            cz = cz + qd.cast(scratch[i_b, i_v, _SCRATCH_IDX.GROUP_POS_Z], gs.qd_float)
            nx = nx + qd.cast(scratch[i_b, i_v, _SCRATCH_IDX.GROUP_NORMAL_X], gs.qd_float)
            ny = ny + qd.cast(scratch[i_b, i_v, _SCRATCH_IDX.GROUP_NORMAL_Y], gs.qd_float)
            nz = nz + qd.cast(scratch[i_b, i_v, _SCRATCH_IDX.GROUP_NORMAL_Z], gs.qd_float)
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
            rx = scratch[i_b, i_v, _SCRATCH_IDX.GROUP_POS_X] - cx
            ry = scratch[i_b, i_v, _SCRATCH_IDX.GROUP_POS_Y] - cy
            rz = scratch[i_b, i_v, _SCRATCH_IDX.GROUP_POS_Z] - cz
            scratch[i_b, i_v, _SCRATCH_IDX.GROUP_POS2_X] = rx * ux + ry * uy + rz * uz
            scratch[i_b, i_v, _SCRATCH_IDX.GROUP_POS2_Y] = rx * vx + ry * vy + rz * vz
        for i_v in range(1, n):
            key_x = scratch[i_b, i_v, _SCRATCH_IDX.GROUP_POS2_X]
            key_y = scratch[i_b, i_v, _SCRATCH_IDX.GROUP_POS2_Y]
            j_v = i_v - 1
            key_angle = qd.atan2(key_y, key_x)
            while (
                j_v >= 0
                and qd.atan2(scratch[i_b, j_v, _SCRATCH_IDX.GROUP_POS2_Y], scratch[i_b, j_v, _SCRATCH_IDX.GROUP_POS2_X])
                > key_angle
            ):
                scratch[i_b, j_v + 1, _SCRATCH_IDX.GROUP_POS2_X] = scratch[i_b, j_v, _SCRATCH_IDX.GROUP_POS2_X]
                scratch[i_b, j_v + 1, _SCRATCH_IDX.GROUP_POS2_Y] = scratch[i_b, j_v, _SCRATCH_IDX.GROUP_POS2_Y]
                j_v = j_v - 1
            scratch[i_b, j_v + 1, _SCRATCH_IDX.GROUP_POS2_X] = key_x
            scratch[i_b, j_v + 1, _SCRATCH_IDX.GROUP_POS2_Y] = key_y
        for i_v in range(n):
            i_v_next = (i_v + 1) % n
            area = (
                area
                + scratch[i_b, i_v, _SCRATCH_IDX.GROUP_POS2_X] * scratch[i_b, i_v_next, _SCRATCH_IDX.GROUP_POS2_Y]
                - scratch[i_b, i_v_next, _SCRATCH_IDX.GROUP_POS2_X] * scratch[i_b, i_v, _SCRATCH_IDX.GROUP_POS2_Y]
            )
        area = qd.abs(area) * gs.qd_float(0.5)

    return area


@qd.kernel(fastcache=True)
def _kernel_compute_contact_areas(
    contact_area: qd.types.ndarray(),
    scratch: qd.types.ndarray(),
    dyn_state: DynState,
    collider_state: ColliderState,
    eps: float,
):
    # contact_area shape (max_raw_contacts, B). scratch (B, max_raw_contacts, len(_SCRATCH_IDX)).
    B = contact_area.shape[1]
    for i_b in range(B):
        n_contacts = collider_state.n_contacts[i_b]
        for i_c_ in range(n_contacts):
            i_c = collider_state.contact_sort_idx[i_c_, i_b]
            i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
            i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
            scratch[i_b, i_c_, _SCRATCH_IDX.OTHER_LINK] = gs.qd_float(i_lb)
            scratch[i_b, i_c_, _SCRATCH_IDX.CONTACT_IDX] = gs.qd_float(i_c_)
            scratch[i_b, i_c_, _SCRATCH_IDX.DEPTH] = collider_state.contact_data.penetration[i_c, i_b]
            contact_pos = collider_state.contact_data.pos[i_c, i_b]
            link_pos = dyn_state.links.pos[i_la, i_b]
            link_quat = dyn_state.links.quat[i_la, i_b]
            contact_pos_local = gu.qd_inv_transform_by_trans_quat(contact_pos, link_pos, link_quat)
            scratch[i_b, i_c_, _SCRATCH_IDX.POS_X] = contact_pos_local.x
            scratch[i_b, i_c_, _SCRATCH_IDX.POS_Y] = contact_pos_local.y
            scratch[i_b, i_c_, _SCRATCH_IDX.POS_Z] = contact_pos_local.z
            normal = collider_state.contact_data.normal[i_c, i_b]
            scratch[i_b, i_c_, _SCRATCH_IDX.NORMAL_X] = normal.x
            scratch[i_b, i_c_, _SCRATCH_IDX.NORMAL_Y] = normal.y
            scratch[i_b, i_c_, _SCRATCH_IDX.NORMAL_Z] = normal.z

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
            if not is_first:
                continue

            n_contacts_group = 0
            for j_c_ in range(n_contacts):
                j_c = collider_state.contact_sort_idx[j_c_, i_b]
                j_la = collider_state.contact_data.link_a_idx[j_c, i_b]
                j_lb = collider_state.contact_data.link_b_idx[j_c, i_b]
                if j_la == i_la and j_lb == i_lb:
                    scratch[i_b, n_contacts_group, _SCRATCH_IDX.GROUP_CONTACT_IDX] = scratch[
                        i_b, j_c_, _SCRATCH_IDX.CONTACT_IDX
                    ]
                    scratch[i_b, n_contacts_group, _SCRATCH_IDX.GROUP_POS_X] = scratch[i_b, j_c_, _SCRATCH_IDX.POS_X]
                    scratch[i_b, n_contacts_group, _SCRATCH_IDX.GROUP_POS_Y] = scratch[i_b, j_c_, _SCRATCH_IDX.POS_Y]
                    scratch[i_b, n_contacts_group, _SCRATCH_IDX.GROUP_POS_Z] = scratch[i_b, j_c_, _SCRATCH_IDX.POS_Z]
                    scratch[i_b, n_contacts_group, _SCRATCH_IDX.GROUP_NORMAL_X] = scratch[
                        i_b, j_c_, _SCRATCH_IDX.NORMAL_X
                    ]
                    scratch[i_b, n_contacts_group, _SCRATCH_IDX.GROUP_NORMAL_Y] = scratch[
                        i_b, j_c_, _SCRATCH_IDX.NORMAL_Y
                    ]
                    scratch[i_b, n_contacts_group, _SCRATCH_IDX.GROUP_NORMAL_Z] = scratch[
                        i_b, j_c_, _SCRATCH_IDX.NORMAL_Z
                    ]
                    scratch[i_b, n_contacts_group, _SCRATCH_IDX.GROUP_DEPTH] = scratch[i_b, j_c_, _SCRATCH_IDX.DEPTH]
                    n_contacts_group = n_contacts_group + 1

            group_area = eps
            if n_contacts_group >= 3:
                group_area = _func_polygon_area_from_points_3d(i_b, n_contacts_group, scratch, eps)
            else:
                for i_v in range(n_contacts_group):
                    depth = scratch[i_b, i_v, _SCRATCH_IDX.GROUP_DEPTH]
                    group_area = group_area + depth * qd.cast(qd.math.pi, gs.qd_float)

            area_per_contact = group_area / (gs.qd_float(n_contacts_group) + eps)
            for i_v in range(n_contacts_group):
                j_c_ = gs.qd_int(scratch[i_b, i_v, _SCRATCH_IDX.GROUP_CONTACT_IDX])
                contact_area[j_c_, i_b] = area_per_contact


@qd.func
def _func_conductivity_eff(conductivity_a: float, conductivity_b: float, eps: float) -> float:
    """Return the effective conductivity of two conductors in series, their harmonic mean regularized by eps."""
    return gs.qd_float(2.0) * conductivity_a * conductivity_b / (conductivity_a + conductivity_b + eps)


@qd.kernel(fastcache=True)
def _kernel_contact_heat(
    sensors_link_idx: qd.types.ndarray(),
    sensors_cache_start: qd.types.ndarray(),
    links_material_idx: qd.types.ndarray(),
    aabb_min: qd.types.ndarray(),
    grid_size: qd.types.ndarray(),
    voxel_size: qd.types.ndarray(),
    voxel_volume: qd.types.ndarray(),
    depth_weight: qd.types.ndarray(),
    links_temp: qd.types.ndarray(),
    links_volume: qd.types.ndarray(),
    materials_base_temp: qd.types.ndarray(),
    materials_conductivity: qd.types.ndarray(),
    materials_rho_cp: qd.types.ndarray(),
    contact_area: qd.types.ndarray(),
    output: qd.types.ndarray(),
    dyn_state: DynState,
    collider_state: ColliderState,
    dt: float,
    eps: float,
):
    # contact_area shape (max_raw_contacts, B)
    B = output.shape[-1]
    n_sensors = sensors_link_idx.shape[0]
    has_links_temp = links_temp.shape[0] > 0

    # Grid update: only for contacts that involve a sensorized link; use contact_area[i_c_, i_b]
    for i_s, i_b in qd.ndrange(n_sensors, B):
        i_l_sensor = sensors_link_idx[i_s]
        depth_weight_i = depth_weight[i_s]
        i_cache_start = sensors_cache_start[i_s]
        n_cells_x = grid_size[i_s, 0]
        n_cells_y = grid_size[i_s, 1]
        n_cells_z = grid_size[i_s, 2]
        vol = voxel_volume[i_s] + eps
        i_mat_sensor = links_material_idx[i_l_sensor]
        if i_mat_sensor < 0:
            continue
        rho_cp = materials_rho_cp[i_mat_sensor] + eps

        conductivity_sensor = materials_conductivity[i_mat_sensor]
        aabb_min_i = qd.math.vec3(aabb_min[i_s, 0], aabb_min[i_s, 1], aabb_min[i_s, 2])
        voxel_size_i = qd.math.vec3(voxel_size[i_s, 0] + eps, voxel_size[i_s, 1] + eps, voxel_size[i_s, 2] + eps)
        n_contacts = collider_state.n_contacts[i_b]
        for i_c_ in range(n_contacts):
            i_c = collider_state.contact_sort_idx[i_c_, i_b]
            i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
            i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
            if i_la != i_l_sensor and i_lb != i_l_sensor:
                continue
            i_l_other = i_lb if i_la == i_l_sensor else i_la
            i_mat_other = links_material_idx[i_l_other]
            if i_mat_other >= 0:
                T_other = materials_base_temp[i_mat_other]
                if has_links_temp:
                    T_other = links_temp[i_b, i_l_other]
                conductivity_other = materials_conductivity[i_mat_other]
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
                area_base = contact_area[i_c_, i_b] + eps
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
    if has_links_temp:
        for i_b in range(B):
            n_contacts = collider_state.n_contacts[i_b]
            for i_c_ in range(n_contacts):
                i_c = collider_state.contact_sort_idx[i_c_, i_b]
                i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
                i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
                i_mat_a = links_material_idx[i_la]
                i_mat_b = links_material_idx[i_lb]
                if i_mat_a < 0 or i_mat_b < 0:
                    continue
                T_a = links_temp[i_b, i_la]
                T_b = links_temp[i_b, i_lb]
                conductivity_a = materials_conductivity[i_mat_a] + eps
                conductivity_b = materials_conductivity[i_mat_b] + eps
                conductivity_eff = _func_conductivity_eff(conductivity_a, conductivity_b, eps)
                area = contact_area[i_c_, i_b] + eps
                vol_a = links_volume[i_la] + eps
                vol_b = links_volume[i_lb] + eps
                length_scale = (vol_a + vol_b) / (gs.qd_float(2.0) * area)
                flux = conductivity_eff * (T_a - T_b) / length_scale
                power = flux * area
                rho_cp_vol_a = materials_rho_cp[i_mat_a] * vol_a + eps
                rho_cp_vol_b = materials_rho_cp[i_mat_b] * vol_b + eps
                delta_T_a = gs.qd_float(-1.0) * dt * power / rho_cp_vol_a
                delta_T_b = dt * power / rho_cp_vol_b
                links_temp[i_b, i_la] = links_temp[i_b, i_la] + delta_T_a
                links_temp[i_b, i_lb] = links_temp[i_b, i_lb] + delta_T_b


def _radiation_convection_delta_T(
    T: torch.Tensor,
    emissivity: torch.Tensor | float,
    convection_coeff: float,
    ambient_temp: float,
    rho_cp_vol: torch.Tensor | float,
    dt: float,
) -> torch.Tensor:
    """Temperature change (to subtract) from radiation + convection: -dt * (q_rad + q_conv) / (rho_cp * vol)."""
    T_K = T + KELVIN_OFFSET
    T_amb_K = ambient_temp + KELVIN_OFFSET
    q_rad = emissivity * STEFAN_BOLTZMANN * (T_K**4 - T_amb_K**4)
    q_conv = convection_coeff * (T - ambient_temp)
    return dt * (q_rad + q_conv) / (rho_cp_vol + gs.EPS)


def _apply_radiation_convection(
    cache_sizes: list[int],
    sensor_surface_mask: list[torch.Tensor],
    voxel_volume: torch.Tensor,
    sensors_link_idx: torch.Tensor,
    links_temp: torch.Tensor,
    links_volume: torch.Tensor,
    links_material_idx: torch.Tensor,
    materials_emissivity: torch.Tensor,
    materials_rho_cp: torch.Tensor,
    ambient_temp: float,
    convection_coeff: float,
    dt: float,
    output: torch.Tensor,
) -> None:
    """Radiation + convection on surface voxels and (when allocated) on link temperatures.
    For links_temp, links with links_material_idx == -1 are treated as material index 0 (default properties) for
    emissivity/rho_cp; only links with valid material are updated.
    """
    cache_start = 0
    for i_s in range(len(cache_sizes)):
        size = cache_sizes[i_s]
        mask = sensor_surface_mask[i_s].reshape(-1)
        vol = max(voxel_volume[i_s].item(), gs.EPS)
        mat_idx = links_material_idx[sensors_link_idx[i_s]]
        emissivity = materials_emissivity[mat_idx].item()
        rho_cp = materials_rho_cp[mat_idx].item()
        denom = rho_cp * vol
        T_flat = output[cache_start : cache_start + size]
        delta = _radiation_convection_delta_T(T_flat, emissivity, convection_coeff, ambient_temp, denom, dt)
        output[cache_start : cache_start + size] -= delta * mask.unsqueeze(-1)
        cache_start += size

    if links_temp.numel() > 0:
        valid = links_material_idx >= 0  # (n_links,)
        mat_idx = links_material_idx.clamp(min=0)  # -1 -> 0 (default material) for indexing
        rho_cp_vol = materials_rho_cp[mat_idx] * links_volume  # (n_links,)
        delta = _radiation_convection_delta_T(
            links_temp, materials_emissivity[mat_idx], convection_coeff, ambient_temp, rho_cp_vol.unsqueeze(0), dt
        )
        links_temp.sub_(delta * valid.unsqueeze(0).to(gs.tc_float))


def _apply_T_measured_filter(
    cache_sizes: list[int],
    sensor_time_const: torch.Tensor,
    dt: float,
    T_actual: torch.Tensor,
    T_measured: torch.Tensor,
) -> None:
    """T_measured += (dt/tau)*(T - T_measured); if tau<=0 then T_measured = T. Batched over envs."""
    cache_start = 0
    for i_s in range(len(cache_sizes)):
        size = cache_sizes[i_s]
        tau = sensor_time_const[i_s].item()
        T_slice = T_actual[:, cache_start : cache_start + size]
        T_meas_slice = T_measured[:, cache_start : cache_start + size]
        if tau > 0:
            alpha = dt / tau
            T_measured[:, cache_start : cache_start + size] = T_meas_slice + alpha * (T_slice - T_meas_slice)
        else:
            T_measured[:, cache_start : cache_start + size] = T_slice
        cache_start += size


@dataclass(eq=False)
class TemperatureGridSensorMetadata(TrackableMixin, RigidSensorMetadataMixin, SimpleSensorMetadata):
    """Shared metadata for all temperature grid sensors.

    Its change log records the changes of the temperatures, the state of the sensors that each measurement advances.
    """

    ambient_temperature: float = 21.0
    convection_coeff: float = 1.0
    link_to_material_idx: torch.Tensor = make_tensor_field((0,), dtype_factory=lambda: gs.tc_int)
    link_material_properties: torch.Tensor = make_tensor_field((0, len(_PROP_IDX)), dtype_factory=lambda: gs.tc_float)
    properties_dict: dict[int, TemperatureProperties] = field(default_factory=dict)
    simulate_all_link_temps: bool = False
    link_temps: torch.Tensor = make_tensor_field((0, 0))
    link_volume: torch.Tensor = make_tensor_field((0,))

    aabb_min: torch.Tensor = make_tensor_field((0, 3))
    aabb_extent: torch.Tensor = make_tensor_field((0, 3))
    grid_size: torch.Tensor = make_tensor_field((0, 3), dtype_factory=lambda: gs.tc_int)
    voxel_size: torch.Tensor = make_tensor_field((0, 3))
    voxel_volume: torch.Tensor = make_tensor_field((0,))
    sensor_time_const: torch.Tensor = make_tensor_field((0,))
    contact_depth_weight: torch.Tensor = make_tensor_field((0,))
    K2_spectral: list[torch.Tensor] = field(default_factory=list)
    sensor_surface_mask: list[torch.Tensor] = field(default_factory=list)
    heat_generation: list[torch.Tensor | None] = field(default_factory=list)
    contact_area_scratch: torch.Tensor = make_tensor_field((0, len(_SCRATCH_IDX)))
    contact_area_buffer: torch.Tensor = make_tensor_field((0, 0))

    sensor_cache_start: torch.Tensor = make_tensor_field((0,), dtype_factory=lambda: gs.tc_int)


class TemperatureGridSensor(
    RigidSensorMixin[TemperatureGridSensorMetadata],
    SimpleSensor[TemperatureGridOptions, None, TemperatureGridSensorMetadata, TemperatureGridSensorMetadata],
):
    _anchor_entity_cls = frozenset({RigidEntity})

    def __init__(self, options: TemperatureGridOptions):
        super().__init__(options)

        self._debug_t_min: float = self._options.debug_temperature_range[0]
        self._debug_t_range: float = self._options.debug_temperature_range[1] - self._debug_t_min
        # The vertices of the top face of each cell of the grid in the frame of the link, in the order of the cells
        self._debug_cells_verts: torch.Tensor | None = None

    @gs.assert_unbuilt
    def build(self):
        super().build()
        if self._shared_metadata.changelog is None:
            self._shared_metadata.changelog = ChangeLog(self._manager.n_envs_)

        solver = self._shared_metadata.solver

        # Same for all sensors
        if self._options.ambient_temperature is not None:
            self._shared_metadata.ambient_temperature = self._options.ambient_temperature
        if self._options.convection_coefficient is not None:
            self._shared_metadata.convection_coeff = self._options.convection_coefficient

        if self._shared_metadata.link_to_material_idx.shape[0] == 0:
            self._shared_metadata.link_to_material_idx = torch.full(
                (solver.n_links,), -1, dtype=gs.tc_int, device=gs.device
            )
        # Rebuild the merged material properties dict, by global link index, the default properties under key -1
        properties_dict = {} if self._options.default_properties is None else {-1: self._options.default_properties}
        with gs.indices.scope(solver), gs.indices.scope(self.entity):
            for selector, props in self._options.properties_dict.items():
                # The deprecated key -1 holds the default properties
                for link_idx in (-1,) if selector == -1 else [link.idx for link in selector.resolve()]:
                    if link_idx in properties_dict:
                        gs.raise_exception(f"Several keys of 'properties_dict' select the link of index {link_idx}.")
                    properties_dict[link_idx] = props
        self._shared_metadata.properties_dict.update(properties_dict)
        self._shared_metadata.link_material_properties = torch.empty(
            (len(_PROP_IDX), len(self._shared_metadata.properties_dict)), dtype=gs.tc_float, device=gs.device
        )
        # -1 in link_to_material_idx means invalid, 0 uses the default properties
        self._shared_metadata.link_to_material_idx[:] = 0 if -1 in self._shared_metadata.properties_dict else -1
        # sort properties_dict by link index to ensure default properties are at index 0
        for i, (prop_idx, props) in enumerate(
            sorted(self._shared_metadata.properties_dict.items(), key=lambda x: x[0])
        ):
            self._shared_metadata.link_material_properties[:, i] = torch.tensor(
                # order should match _PROP_IDX
                [props.base_temperature, props.conductivity, props.emissivity, props.density * props.specific_heat],
                dtype=gs.tc_float,
                device=gs.device,
            )
            if prop_idx >= 0:
                self._shared_metadata.link_to_material_idx[prop_idx] = i
        if (
            self.link_idx not in self._shared_metadata.properties_dict
            and -1 not in self._shared_metadata.properties_dict
        ):
            gs.raise_exception(
                f"TemperatureGrid takes the properties of the link '{self.link.name}' it is attached to, in "
                "'properties_dict' or 'default_properties'."
            )
        if self._options.simulate_all_link_temperatures:
            self._shared_metadata.simulate_all_link_temps = True
            if len(self._shared_metadata.link_temps) == 0:
                self._shared_metadata.link_temps = torch.empty(
                    (solver.n_envs_, solver.n_links), dtype=gs.tc_float, device=gs.device
                )
                self._shared_metadata.link_volume = torch.empty(solver.n_links, dtype=gs.tc_float, device=gs.device)

                link_volume = self._shared_metadata.link_volume
                for entity in solver._entities:
                    for link in entity.links:
                        li = link.idx
                        if link.n_geoms > 0:
                            aabb = link.get_AABB()
                            if aabb.ndim == 3:
                                aabb = aabb[0]
                            vol = (aabb[1] - aabb[0]).prod().clamp(min=gs.EPS)
                            link_volume[li] = vol
                ambient_T = self._shared_metadata.ambient_temperature
                link_base_T = self._shared_metadata.link_material_properties[_PROP_IDX.BASE_TEMP]
                link_to_mat = self._shared_metadata.link_to_material_idx
                base_T_per_link = torch.where(
                    link_to_mat >= 0,
                    link_base_T[link_to_mat],
                    torch.tensor(ambient_T, dtype=gs.tc_float, device=gs.device),
                )
                self._shared_metadata.link_temps.copy_(base_T_per_link.unsqueeze(0).expand(solver.n_envs_, -1))

        # Per-sensor properties
        aabb_world = self.link.get_AABB()
        if aabb_world.ndim == 2:
            aabb_world = aabb_world.unsqueeze(0)  # (1, 2, 3)
        aabb_min_w = aabb_world[0, 0]  # (3,)
        aabb_max_w = aabb_world[0, 1]  # (3,)
        link_pos, link_quat = self.link.get_pos(relative=False), self.link.get_quat(relative=False)
        if link_pos.ndim == 2:
            link_pos, link_quat = link_pos[0], link_quat[0]
        aabb_min_local = gu.inv_transform_by_trans_quat(aabb_min_w, link_pos, link_quat)
        aabb_max_local = gu.inv_transform_by_trans_quat(aabb_max_w, link_pos, link_quat)
        aabb_extent = (aabb_max_local - aabb_min_local).reshape(3)
        self._shared_metadata.aabb_min = concat_with_tensor(
            self._shared_metadata.aabb_min, aabb_min_local, expand=(1, 3), dim=0
        )
        self._shared_metadata.aabb_extent = concat_with_tensor(
            self._shared_metadata.aabb_extent, aabb_extent, expand=(1, 3), dim=0
        )
        grid_size_tensor = torch.tensor(self._options.grid_size, dtype=gs.tc_int, device=gs.device)
        self._shared_metadata.grid_size = concat_with_tensor(
            self._shared_metadata.grid_size, grid_size_tensor, expand=(1, 3), dim=0
        )
        voxel_size = aabb_extent / grid_size_tensor
        self._shared_metadata.voxel_size = concat_with_tensor(
            self._shared_metadata.voxel_size, voxel_size, expand=(1, 3), dim=0
        )
        self._shared_metadata.voxel_volume = concat_with_tensor(
            self._shared_metadata.voxel_volume, voxel_size.prod(), expand=(1,), dim=0
        )
        self._shared_metadata.sensor_time_const = concat_with_tensor(
            self._shared_metadata.sensor_time_const, self._options.sensor_time_constant, expand=(1,), dim=0
        )
        self._shared_metadata.contact_depth_weight = concat_with_tensor(
            self._shared_metadata.contact_depth_weight, self._options.contact_depth_weight, expand=(1,), dim=0
        )

        dx, dy, dz = voxel_size.tolist()
        nx, ny, nz = grid_size_tensor.tolist()

        K2_padded = _compute_K2_rfft3(nx * 2, ny * 2, nz * 2, dx, dy, dz, gs.device, gs.tc_float, gs.EPS)
        self._shared_metadata.K2_spectral.append(K2_padded)

        surface_mask = _compute_surface_mask(nx, ny, nz, gs.device).to(gs.tc_float)
        self._shared_metadata.sensor_surface_mask.append(surface_mask)

        if self._options.heat_generation is not None:
            q = torch.tensor(self._options.heat_generation, dtype=gs.tc_float, device=gs.device)
            if q.shape != (nx, ny, nz):
                raise ValueError(f"heat_generation shape {tuple(q.shape)} does not match grid_size ({nx}, {ny}, {nz})")
            self._shared_metadata.heat_generation.append(q)
        else:
            self._shared_metadata.heat_generation.append(None)

        current_cache_start = sum(self._shared_metadata.cache_sizes[:-1]) if self._shared_metadata.cache_sizes else 0
        self._shared_metadata.sensor_cache_start = concat_with_tensor(
            self._shared_metadata.sensor_cache_start, current_cache_start, expand=(1,), dim=0
        )

        # Contact area buffers
        max_raw_contacts = int(solver.collider.collider_info.max_raw_contacts[None])
        self._shared_metadata.contact_area_buffer = torch.zeros(
            (max_raw_contacts, solver.n_envs_), device=gs.device, dtype=gs.tc_float
        )
        self._shared_metadata.contact_area_scratch = torch.empty(
            (solver.n_envs_, max_raw_contacts, len(_SCRATCH_IDX)), device=gs.device, dtype=gs.tc_float
        )

    def _get_return_format(self) -> tuple[int, ...]:
        return (self._options.grid_size,)

    @classmethod
    def _get_cache_dtype(cls) -> torch.dtype:
        return gs.tc_float

    @classmethod
    def reset(cls, shared_metadata: TemperatureGridSensorMetadata, current_ground_truth_data_T: torch.Tensor, envs_idx):
        super().reset(shared_metadata, current_ground_truth_data_T, envs_idx)
        sensors_mat_idx = shared_metadata.link_to_material_idx[shared_metadata.links_idx]
        sensors_base_T = shared_metadata.link_material_properties[_PROP_IDX.BASE_TEMP][sensors_mat_idx]
        start = 0
        for i_s, size in enumerate(shared_metadata.cache_sizes):
            current_ground_truth_data_T[start : start + size, envs_idx] = sensors_base_T[i_s]
            start += size
        if shared_metadata.link_temps.numel() > 0:
            ambient_T = shared_metadata.ambient_temperature
            link_base_T = shared_metadata.link_material_properties[_PROP_IDX.BASE_TEMP]
            link_to_mat = shared_metadata.link_to_material_idx
            base_T_per_link = torch.where(
                link_to_mat >= 0,
                link_base_T[link_to_mat],
                torch.tensor(ambient_T, dtype=gs.tc_float, device=shared_metadata.link_temps.device),
            )
            n_envs = envs_idx.shape[0]
            shared_metadata.link_temps[envs_idx, :] = base_T_per_link.unsqueeze(0).expand(n_envs, -1)
        shared_metadata.changelog.add(StateChange.DYNAMICS, envs_idx=envs_idx)

    @classmethod
    def _update_raw_data(
        cls, shared_context: None, shared_metadata: TemperatureGridSensorMetadata, raw_data_T: torch.Tensor
    ):
        solver = shared_metadata.solver
        dt = solver.sim.dt
        # The measurement advances the temperatures, which the readings it makes sample as they stand
        shared_metadata.changelog.commit()
        props = shared_metadata.link_material_properties
        materials_conductivity = props[_PROP_IDX.CONDUCTIVITY]
        materials_base_temp = props[_PROP_IDX.BASE_TEMP]
        materials_emissivity = props[_PROP_IDX.EMISSIVITY]
        materials_rho_cp = props[_PROP_IDX.RHO_CP]

        # 1) Batched FFT semi-implicit diffusion + 2) Heat generation
        _apply_diffusion_and_heat_generation(
            shared_metadata.cache_sizes,
            shared_metadata.heat_generation,
            shared_metadata.voxel_size,
            shared_metadata.links_idx,
            shared_metadata.link_to_material_idx,
            materials_rho_cp,
            materials_conductivity,
            shared_metadata.K2_spectral,
            dt,
            gs.EPS,
            raw_data_T,
        )
        # 3) Contact heat transfer
        collider_state = solver.collider.collider_state
        shared_metadata.contact_area_buffer.zero_()
        _kernel_compute_contact_areas(
            shared_metadata.contact_area_buffer,
            shared_metadata.contact_area_scratch,
            solver.dyn_state,
            collider_state,
            gs.EPS,
        )
        _kernel_contact_heat(
            shared_metadata.links_idx,
            shared_metadata.sensor_cache_start,
            shared_metadata.link_to_material_idx,
            shared_metadata.aabb_min,
            shared_metadata.grid_size,
            shared_metadata.voxel_size,
            shared_metadata.voxel_volume,
            shared_metadata.contact_depth_weight,
            shared_metadata.link_temps,
            shared_metadata.link_volume,
            materials_base_temp,
            materials_conductivity,
            materials_rho_cp,
            shared_metadata.contact_area_buffer,
            raw_data_T,
            solver.dyn_state,
            collider_state,
            dt,
            gs.EPS,
        )
        raw_data_T.clamp_(-MAX_TEMP, MAX_TEMP)
        # 4) Radiation and convection
        _apply_radiation_convection(
            shared_metadata.cache_sizes,
            shared_metadata.sensor_surface_mask,
            shared_metadata.voxel_volume,
            shared_metadata.links_idx,
            shared_metadata.link_temps,
            shared_metadata.link_volume,
            shared_metadata.link_to_material_idx,
            materials_emissivity,
            materials_rho_cp,
            shared_metadata.ambient_temperature,
            shared_metadata.convection_coeff,
            dt,
            raw_data_T,
        )

    @classmethod
    def _apply_transform(
        cls,
        shared_metadata: TemperatureGridSensorMetadata,
        data: torch.Tensor,
        timeline: "TensorRingBuffer",
        *,
        is_measured: bool,
    ):
        # First-order RC filter modelling the sensor element's thermal response time. The thermal mass is a property of
        # the sensor element only, so the filter is measured-only - ground truth exposes the raw simulated temperature
        # unchanged so that `read_ground_truth()` returns the underlying physical phenomenon. `data IS timeline.at(0)`
        # (the measured ring slot 0), pre-populated with the current raw temperature by `_update_current_timestep_data`;
        # the previous filtered value lives in `timeline.at(1)`.
        if not is_measured:
            return
        raw = data.clone()
        previous = timeline.at(1).clone()
        _apply_T_measured_filter(
            shared_metadata.cache_sizes,
            shared_metadata.sensor_time_const,
            shared_metadata.solver.sim.dt,
            raw,
            previous,
        )
        data.copy_(previous)

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[DynamicMesh]:
        if not markers:
            voxel_size = self._shared_metadata.voxel_size[self._idx]
            cells_idx = torch.meshgrid(
                *(torch.arange(n, dtype=gs.tc_float, device=gs.device) for n in self._options.grid_size), indexing="ij"
            )
            cells_pos = self._shared_metadata.aabb_min[self._idx] + (torch.stack(cells_idx, dim=-1) + 0.5) * voxel_size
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
            self._debug_cells_verts = (cells_pos.reshape((-1, 1, 3)) + 0.5 * voxel_size * corners).reshape((-1, 3))
            quad_verts_idx = torch.tensor(((0, 1, 2), (0, 2, 3)), dtype=gs.tc_int, device=gs.device)
            cells_verts_start = 4 * torch.arange(len(self._debug_cells_verts) // 4, dtype=gs.tc_int, device=gs.device)
            faces = (cells_verts_start[:, None, None] + quad_verts_idx).reshape((-1, 3))
            verts_shape = (self._manager.n_envs_, len(self._debug_cells_verts))
            verts = torch.zeros((*verts_shape, 3), dtype=gs.tc_float, device=gs.device)
            colors = torch.zeros((*verts_shape, 4), dtype=gs.tc_float, device=gs.device)
            # The cells follow the link, and their colors the temperatures
            invalidated_by = {
                self.link.entity.solver: (StateChange.GEOMETRY,),
                self: (StateChange.MODEL,),
                self._shared_metadata: (StateChange.DYNAMICS,),
            }
            is_active = torch.ones(verts_shape[:1], dtype=gs.tc_bool, device=gs.device)
            markers = (
                DynamicMesh(
                    faces, surface=None, verts=verts, colors=colors, is_active=is_active, invalidated_by=invalidated_by
                ),
            )
        link_pos = self.link.get_pos(envs_idx, relative=False)[..., None, :]
        link_quat = self.link.get_quat(envs_idx, relative=False)[..., None, :]
        temps = self.read_ground_truth(envs_idx).reshape((*link_pos.shape[:-2], -1))
        t_range = self._debug_t_range if self._debug_t_range > 0.0 else 1.0
        temps_rel = ((temps - self._debug_t_min) / t_range).clamp(0.0, 1.0)
        # The cells are translucent, blue when cool and red when hot
        cells_color = torch.stack(
            (temps_rel, torch.zeros_like(temps_rel), 1.0 - temps_rel, torch.full_like(temps_rel, 0.5)), dim=-1
        )
        verts, colors = markers[0].verts, markers[0].colors
        verts[envs_idx] = gu.transform_by_trans_quat(self._debug_cells_verts, link_pos, link_quat)
        colors[envs_idx] = cells_color.repeat_interleave(4, dim=-2)
        return markers

    @property
    def link_temperatures(self) -> torch.Tensor:
        return self._shared_metadata.link_temps
