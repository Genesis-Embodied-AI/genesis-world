"""Quadrants sparse-block surface nets reconstruction for particle fluids."""

from functools import lru_cache
import math

import numpy as np
import torch

import quadrants as qd

import genesis as gs

from . import contour
from .misc import tensor_to_array
from .simt import qd_block_ballot, qd_block_mask_rank, qd_block_scan


# Cube edge numbers in the four cells around each outgoing x, y or z edge, in positive winding order
_AXES = np.array(
    [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ],
    dtype=np.int32,
)
_INCIDENT_EDGES = np.array(
    [
        [0, 2, 6, 4],
        [3, 7, 5, 1],
        [8, 9, 10, 11],
    ],
    dtype=np.int32,
)

# Offsets (dx, dy, dz) and weights 1 / (1 + dx**2 + dy**2 + dz**2) for the 26-connected cell neighborhood
_NBR26_OFFSETS = np.array(
    [
        (dx, dy, dz)
        for dx in range(-1, 2)
        for dy in range(-1, 2)
        for dz in range(-1, 2)
        if dx != 0 or dy != 0 or dz != 0
    ],
    dtype=np.int32,
)
_NBR26_WEIGHTS = 1.0 / (1.0 + (_NBR26_OFFSETS**2).sum(axis=1))

# Packed flat int lookup table layout (14428 entries):
#   CORNERS(8x3=24)@0, EDGE_ENDPOINTS(12x2=24)@24, EDGE_COMPONENT(656x12=7872)@48,
#   N_COMPONENTS(656)@7920, SPLIT_CONFIG(656x6=3936)@8576, CONFIG_START(257)@12512,
#   SADDLE_BIT(256x6=1536)@12769, FACE_CORNERS(6x4=24)@14305, AXES(3x3=9)@14329,
#   INCIDENT_EDGES(3x4=12)@14338, NBR26_OFFSETS(26x3=78)@14350
_LUT_NP = np.concatenate(
    [
        contour.CORNERS.astype(np.int32).reshape(-1),
        contour.EDGE_ENDPOINTS.astype(np.int32).reshape(-1),
        contour.EDGE_COMPONENT.astype(np.int32).reshape(-1),
        contour.N_COMPONENTS.astype(np.int32).reshape(-1),
        contour.SPLIT_CONFIG.astype(np.int32).reshape(-1),
        contour._CONFIG_START.astype(np.int32).reshape(-1),
        contour._SADDLE_BIT.astype(np.int32).reshape(-1),
        contour._FACE_CORNERS.astype(np.int32).reshape(-1),
        _AXES.reshape(-1),
        _INCIDENT_EDGES.reshape(-1),
        _NBR26_OFFSETS.reshape(-1),
    ]
)


@lru_cache(maxsize=4)
def _get_tables(
    device: torch.device, int_dtype: torch.dtype, float_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.as_tensor(_LUT_NP, dtype=int_dtype, device=device),
        torch.as_tensor(_NBR26_WEIGHTS, dtype=float_dtype, device=device),
    )


@qd.func
def func_read_vol_voxel(
    i_blk: int,
    gx: int,
    gy: int,
    gz: int,
    vol: qd.types.ndarray(),
    nbr_blk: qd.types.ndarray(),
    n_density: int,
    default_val: float,
    ch: qd.template(),
) -> float:
    bx = qd.select(gx < 0, 0, qd.select(gx >= 16, 2, 1))
    by = qd.select(gy < 0, 0, qd.select(gy >= 16, 2, 1))
    bz = qd.select(gz < 0, 0, qd.select(gz >= 16, 2, 1))
    i_blk_nbr = nbr_blk[i_blk, bx * 9 + by * 3 + bz]
    val = default_val
    if 0 <= i_blk_nbr < n_density:
        val = vol[ch, i_blk_nbr, gx & 15, gy & 15, gz & 15]
    return val


@qd.func
def func_neighbor_cell_id(
    i_blk: int,
    lx: int,
    ly: int,
    lz: int,
    dx: int,
    dy: int,
    dz: int,
    blk_cells: qd.types.ndarray(),
    nbr_blk: qd.types.ndarray(),
) -> int:
    BLK_CELL_ID = qd.static(1)
    nx = lx + dx
    ny = ly + dy
    nz = lz + dz
    bx = qd.select(nx < 0, 0, qd.select(nx >= 16, 2, 1))
    by = qd.select(ny < 0, 0, qd.select(ny >= 16, 2, 1))
    bz = qd.select(nz < 0, 0, qd.select(nz >= 16, 2, 1))
    i_blk_nbr = nbr_blk[i_blk, bx * 9 + by * 3 + bz]
    i_cell_nbr = -1
    if i_blk_nbr != -1:
        i_cell_nbr = blk_cells[BLK_CELL_ID, i_blk_nbr, nx & 15, ny & 15, nz & 15]
    return i_cell_nbr


@qd.kernel(fastcache=True)
def kernel_isolated_particles(
    points: qd.types.ndarray(),
    order: qd.types.ndarray(),
    cell_start: qd.types.ndarray(),
    is_isolated: qd.types.ndarray(),
    sx: int,
    sy: int,
    sz: int,
    min_x: int,
    min_y: int,
    min_z: int,
    inv_d: float,
    d_sq: float,
):
    n_pts = points.shape[0]
    for i_p in range(n_pts):
        px = points[i_p, 0]
        py = points[i_p, 1]
        pz = points[i_p, 2]
        cx = qd.floor(px * inv_d, gs.qd_int) - min_x
        cy = qd.floor(py * inv_d, gs.qd_int) - min_y
        cz = qd.floor(pz * inv_d, gs.qd_int) - min_z
        isolated_flag = 1
        # Test the home cell first so interior fluid particles exit without visiting outer stencil cells.
        i_slot_home = (cx * sy + cy) * sz + cz
        for j_p_ in range(cell_start[i_slot_home], cell_start[i_slot_home + 1]):
            if isolated_flag != 0:
                j_p = order[j_p_]
                if i_p != j_p:
                    ddx = px - points[j_p, 0]
                    ddy = py - points[j_p, 1]
                    ddz = pz - points[j_p, 2]
                    if ddx**2 + ddy**2 + ddz**2 <= d_sq:
                        isolated_flag = 0
        for dx in range(-1, 2):
            nx = cx + dx
            if 0 <= nx < sx and isolated_flag != 0:
                for dy in range(-1, 2):
                    ny = cy + dy
                    if 0 <= ny < sy and isolated_flag != 0:
                        for dz in range(-1, 2):
                            nz = cz + dz
                            if (dx != 0 or dy != 0 or dz != 0) and 0 <= nz < sz and isolated_flag != 0:
                                i_slot = (nx * sy + ny) * sz + nz
                                i_p_start = cell_start[i_slot]
                                i_p_end = cell_start[i_slot + 1]
                                for j_p_ in range(i_p_start, i_p_end):
                                    if isolated_flag != 0:
                                        j_p = order[j_p_]
                                        if i_p != j_p:
                                            ddx = px - points[j_p, 0]
                                            ddy = py - points[j_p, 1]
                                            ddz = pz - points[j_p, 2]
                                            if ddx**2 + ddy**2 + ddz**2 <= d_sq:
                                                isolated_flag = 0
        is_isolated[i_p] = isolated_flag


@qd.kernel(fastcache=True)
def kernel_isolated_particles_sparse(
    points: qd.types.ndarray(),
    cell_id: qd.types.ndarray(),
    order: qd.types.ndarray(),
    cell_start: qd.types.ndarray(),
    nbr_cells: qd.types.ndarray(),
    is_isolated: qd.types.ndarray(),
    d_sq: float,
):
    n_pts = points.shape[0]
    for i_p in range(n_pts):
        px = points[i_p, 0]
        py = points[i_p, 1]
        pz = points[i_p, 2]
        i_cell = cell_id[i_p]
        isolated_flag = 1
        for j_p_ in range(cell_start[i_cell], cell_start[i_cell + 1]):
            if isolated_flag != 0:
                j_p = order[j_p_]
                if i_p != j_p:
                    ddx = px - points[j_p, 0]
                    ddy = py - points[j_p, 1]
                    ddz = pz - points[j_p, 2]
                    if ddx**2 + ddy**2 + ddz**2 <= d_sq:
                        isolated_flag = 0
        for i_nbr in range(27):
            if i_nbr != 13 and isolated_flag != 0:
                j_cell = nbr_cells[i_cell, i_nbr]
                if j_cell >= 0:
                    i_p_start = cell_start[j_cell]
                    i_p_end = cell_start[j_cell + 1]
                    for j_p_ in range(i_p_start, i_p_end):
                        if isolated_flag != 0:
                            j_p = order[j_p_]
                            if i_p != j_p:
                                ddx = px - points[j_p, 0]
                                ddy = py - points[j_p, 1]
                                ddz = pz - points[j_p, 2]
                                if ddx**2 + ddy**2 + ddz**2 <= d_sq:
                                    isolated_flag = 0
        is_isolated[i_p] = isolated_flag


@qd.kernel(fastcache=True)
def kernel_mark_density_and_halo_blocks(
    points: qd.types.ndarray(),
    dense_map: qd.types.ndarray(),
    blk_coords: qd.types.ndarray(),
    blk_slots: qd.types.ndarray(),
    n_blks_buf: qd.types.ndarray(),
    p_bcount: qd.types.ndarray(),
    sy: int,
    sz: int,
    min_x: int,
    min_y: int,
    min_z: int,
):
    n_pts = points.shape[0]
    n_grid_slots = dense_map.shape[0]
    for i_p in range(n_pts):
        fx = qd.floor(points[i_p, 0], gs.qd_int)
        fy = qd.floor(points[i_p, 1], gs.qd_int)
        fz = qd.floor(points[i_p, 2], gs.qd_int)
        bx0 = (fx - 3) >> 4
        bx1 = (fx + 4) >> 4
        by0 = (fy - 3) >> 4
        by1 = (fy + 4) >> 4
        bz0 = (fz - 3) >> 4
        bz1 = (fz + 4) >> 4
        p_bcount[i_p] = (bx1 - bx0 + 1) * (by1 - by0 + 1) * (bz1 - bz0 + 1)
        for bx in range(bx0, bx1 + 1):
            for by in range(by0, by1 + 1):
                for bz in range(bz0, bz1 + 1):
                    i_slot = ((bx - min_x) * sy + (by - min_y)) * sz + (bz - min_z)
                    if dense_map[i_slot] == -2:
                        if qd.atomic_max(dense_map[i_slot], -1) == -2:
                            i_blk = qd.atomic_add(n_blks_buf[1], 1)
                            blk_coords[i_blk, 0] = bx
                            blk_coords[i_blk, 1] = by
                            blk_coords[i_blk, 2] = bz
                            blk_slots[i_blk] = i_slot

    for _ in range(1):
        n_blks_buf[0] = n_blks_buf[1]

    for i_blk in range(n_grid_slots):
        if i_blk < n_blks_buf[0]:
            bx0 = blk_coords[i_blk, 0]
            by0 = blk_coords[i_blk, 1]
            bz0 = blk_coords[i_blk, 2]
            for dx in range(2):
                for dy in range(2):
                    for dz in range(2):
                        if dx != 0 or dy != 0 or dz != 0:
                            hx = bx0 - dx
                            hy = by0 - dy
                            hz = bz0 - dz
                            i_slot = ((hx - min_x) * sy + (hy - min_y)) * sz + (hz - min_z)
                            if dense_map[i_slot] == -2:
                                if qd.atomic_max(dense_map[i_slot], -1) == -2:
                                    i_blk_halo = qd.atomic_add(n_blks_buf[1], 1)
                                    blk_coords[i_blk_halo, 0] = hx
                                    blk_coords[i_blk_halo, 1] = hy
                                    blk_coords[i_blk_halo, 2] = hz
                                    blk_slots[i_blk_halo] = i_slot


@qd.kernel(fastcache=True)
def kernel_build_field_and_mark_cells(
    points: qd.types.ndarray(),
    blk_coords: qd.types.ndarray(),
    blk_slots: qd.types.ndarray(),
    dense_map: qd.types.ndarray(),
    p_offset: qd.types.ndarray(),
    pair_bp: qd.types.ndarray(),
    blk_pend: qd.types.ndarray(),
    blk_pidx: qd.types.ndarray(),
    nbr_blk: qd.types.ndarray(),
    lut: qd.types.ndarray(),
    vol: qd.types.ndarray(),
    density_fixed: qd.types.ndarray(),
    blk_cells: qd.types.ndarray(),
    n_density: int,
    n_blks: int,
    sx: int,
    sy: int,
    sz: int,
    min_x: int,
    min_y: int,
    min_z: int,
    poly6: float,
    threshold: float,
    line_peak: float,
    inv_one_minus_sheet: float,
    inv_sheet_minus_line: float,
    is_gpu: qd.template(),
    use_shared_splat: qd.template(),
    is_dense: bool,
):
    N_LANES = qd.static(32 if is_gpu else 1)
    SPLAT_BLOCK_DIM = qd.static(512)
    SPLAT_N_WARPS = qd.static(SPLAT_BLOCK_DIM // 32)
    SPLAT_VOX_PER_THREAD = qd.static(4096 // SPLAT_BLOCK_DIM)
    CH_DENSITY = qd.static(0)
    CH_NEAREST = qd.static(1)
    CH_RAW = qd.static(2)
    CH_BLEND = qd.static(3)
    CH_FIELD = qd.static(4)
    BLK_SIGNS = qd.static(0)
    CORNER_OFFS = qd.static(((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)))
    # The threads add the particles in any order, which a sum of floats depends on, whereas integers add exactly. The
    # scale leaves room for thousands of particles at the same position.
    DENSITY_SCALE = qd.static(2.0**20)

    for i_blk in range(n_blks):
        if is_dense:
            i_slot = blk_slots[i_blk]
            dense_map[i_slot] = i_blk

    if qd.static(use_shared_splat):
        for i_blk in range(n_density + 1):
            blk_pend[i_blk] = 0

    n_pts = points.shape[0]
    for i_p in range(n_pts):
        if is_dense:
            fx = qd.floor(points[i_p, 0], gs.qd_int)
            fy = qd.floor(points[i_p, 1], gs.qd_int)
            fz = qd.floor(points[i_p, 2], gs.qd_int)
            bx0 = (fx - 3) >> 4
            bx1 = (fx + 4) >> 4
            by0 = (fy - 3) >> 4
            by1 = (fy + 4) >> 4
            bz0 = (fz - 3) >> 4
            bz1 = (fz + 4) >> 4
            i_pair = p_offset[i_p]
            for bx in range(bx0, bx1 + 1):
                for by in range(by0, by1 + 1):
                    for bz in range(bz0, bz1 + 1):
                        i_slot = ((bx - min_x) * sy + (by - min_y)) * sz + (bz - min_z)
                        i_blk = dense_map[i_slot]
                        pair_bp[i_pair, 0] = i_blk
                        pair_bp[i_pair, 1] = i_p
                        if qd.static(use_shared_splat):
                            qd.atomic_add(blk_pend[i_blk + 1], 1)
                        i_pair = i_pair + 1

    for i_blk in range(n_blks):
        if is_dense:
            bx0 = blk_coords[i_blk, 0] - min_x
            by0 = blk_coords[i_blk, 1] - min_y
            bz0 = blk_coords[i_blk, 2] - min_z
            i_nbr = 0
            for dx in range(-1, 2):
                nx = bx0 + dx
                for dy in range(-1, 2):
                    ny = by0 + dy
                    for dz in range(-1, 2):
                        nz = bz0 + dz
                        i_blk_nbr = -1
                        if 0 <= nx < sx and 0 <= ny < sy and 0 <= nz < sz:
                            val = dense_map[(nx * sy + ny) * sz + nz]
                            if val >= 0:
                                i_blk_nbr = val
                        nbr_blk[i_blk, i_nbr] = i_blk_nbr
                        i_nbr = i_nbr + 1

    n_pairs = pair_bp.shape[0]
    if qd.static(use_shared_splat):
        # Group particle-block pairs by block and splat each block's particles into 32 KB shared memory
        # (16 KB fixed-point density + 16 KB bitcast positive float32 nearest) to eliminate global atomic contention.
        for i_pair in range(n_pairs):
            if not is_dense:
                i_blk = pair_bp[i_pair, 0]
                qd.atomic_add(blk_pend[i_blk + 1], 1)

        for _, i_lane in qd.ndrange(1, 32):
            running = 0
            for i_chunk_ in range((n_density + 31) // 32):
                i_b_ = i_chunk_ * 32 + i_lane
                val = 0
                if i_b_ < n_density:
                    val = blk_pend[i_b_]
                incl, chunk_total = qd_block_scan(val)
                if i_b_ < n_density:
                    blk_pend[i_b_] = running + incl
                running = running + chunk_total

        for i_pair in range(n_pairs):
            i_blk = pair_bp[i_pair, 0]
            i_p_out = qd.atomic_add(blk_pend[i_blk], 1)
            blk_pidx[i_p_out] = pair_bp[i_pair, 1]

        qd.loop_config(block_dim=SPLAT_BLOCK_DIM)
        for i_blk, tid in qd.ndrange(n_density, SPLAT_BLOCK_DIM):
            sh_density = qd.simt.block.SharedArray((4096,), gs.qd_int)
            sh_nearest = qd.simt.block.SharedArray((4096,), gs.qd_int)
            for i_chunk_ in range(SPLAT_VOX_PER_THREAD):
                i_v_ = i_chunk_ * SPLAT_BLOCK_DIM + tid
                sh_density[i_v_] = 0
                sh_nearest[i_v_] = 0
            qd.simt.block.sync()
            bx_f = qd.cast(blk_coords[i_blk, 0] * 16, gs.qd_float)
            by_f = qd.cast(blk_coords[i_blk, 1] * 16, gs.qd_float)
            bz_f = qd.cast(blk_coords[i_blk, 2] * 16, gs.qd_float)
            i_p_start = 0
            if i_blk > 0:
                i_p_start = blk_pend[i_blk - 1]
            n_blk_p = blk_pend[i_blk] - i_p_start
            i_warp = tid >> 5
            i_lane = tid & 31
            for i_chunk_ in range((n_blk_p + SPLAT_N_WARPS - 1) // SPLAT_N_WARPS):
                i_rel = i_chunk_ * SPLAT_N_WARPS + i_warp
                if i_rel < n_blk_p:
                    i_p = blk_pidx[i_p_start + i_rel]
                    x = points[i_p, 0] - bx_f
                    y = points[i_p, 1] - by_f
                    z = points[i_p, 2] - bz_f
                    fx = qd.floor(x, gs.qd_int)
                    fy = qd.floor(y, gs.qd_int)
                    fz = qd.floor(z, gs.qd_int)
                    ix_lo = qd.max(0, fx - 3)
                    ix_hi = qd.min(16, fx + 5)
                    iy_lo = qd.max(0, fy - 3)
                    iy_hi = qd.min(16, fy + 5)
                    iz_lo = qd.max(0, fz - 3)
                    iz_hi = qd.min(16, fz + 5)
                    nx = qd.max(0, ix_hi - ix_lo)
                    ny = qd.max(0, iy_hi - iy_lo)
                    nz = qd.max(0, iz_hi - iz_lo)
                    n_vox = nx * ny * nz
                    nyz = ny * nz
                    for i_vox_chunk_ in range((n_vox + 31) // 32):
                        i_vox_ = i_vox_chunk_ * 32 + i_lane
                        if i_vox_ < n_vox:
                            ix = ix_lo + i_vox_ // nyz
                            rem = i_vox_ % nyz
                            iy = iy_lo + rem // nz
                            iz = iz_lo + rem % nz
                            dx = qd.cast(ix, gs.qd_float) - x
                            dy = qd.cast(iy, gs.qd_float) - y
                            dz = qd.cast(iz, gs.qd_float) - z
                            u = 1.0 - (dx**2 + dy**2 + dz**2) * 0.0625
                            if u > 0.0:
                                w = poly6 * u**3
                                i_v_ = (ix << 8) | (iy << 4) | iz
                                qd.atomic_add(sh_density[i_v_], qd.round(w * DENSITY_SCALE, gs.qd_int))
                                qd.atomic_max(sh_nearest[i_v_], qd.bit_cast(w, gs.qd_int))
            qd.simt.block.sync()
            for i_chunk_ in range(SPLAT_VOX_PER_THREAD):
                i_v_ = i_chunk_ * SPLAT_BLOCK_DIM + tid
                ix = i_v_ >> 8
                iy = (i_v_ >> 4) & 15
                iz = i_v_ & 15
                vol[CH_DENSITY, i_blk, ix, iy, iz] = qd.cast(sh_density[i_v_], gs.qd_float) / DENSITY_SCALE
                vol[CH_NEAREST, i_blk, ix, iy, iz] = qd.bit_cast(sh_nearest[i_v_], gs.qd_float)
    else:
        for i_vox in range(n_density * 4096):
            i_blk = i_vox >> 12
            rem = i_vox & 4095
            ix = rem >> 8
            iy = (rem >> 4) & 15
            iz = rem & 15
            density_fixed[i_blk, ix, iy, iz] = 0
            vol[CH_NEAREST, i_blk, ix, iy, iz] = 0.0

        for i_pair, i_lane in qd.ndrange(n_pairs, N_LANES):
            i_blk = pair_bp[i_pair, 0]
            i_p = pair_bp[i_pair, 1]
            x = points[i_p, 0] - qd.cast(blk_coords[i_blk, 0] * 16, gs.qd_float)
            y = points[i_p, 1] - qd.cast(blk_coords[i_blk, 1] * 16, gs.qd_float)
            z = points[i_p, 2] - qd.cast(blk_coords[i_blk, 2] * 16, gs.qd_float)
            fx = qd.floor(x, gs.qd_int)
            fy = qd.floor(y, gs.qd_int)
            fz = qd.floor(z, gs.qd_int)
            ix_lo = qd.max(0, fx - 3)
            ix_hi = qd.min(16, fx + 5)
            iy_lo = qd.max(0, fy - 3)
            iy_hi = qd.min(16, fy + 5)
            iz_lo = qd.max(0, fz - 3)
            iz_hi = qd.min(16, fz + 5)
            nx = qd.max(0, ix_hi - ix_lo)
            ny = qd.max(0, iy_hi - iy_lo)
            nz = qd.max(0, iz_hi - iz_lo)
            n_vox = nx * ny * nz
            nyz = ny * nz
            for i_chunk_ in range((n_vox + N_LANES - 1) // N_LANES):
                i_vox_ = i_chunk_ * N_LANES + i_lane
                if i_vox_ < n_vox:
                    ix = ix_lo + i_vox_ // nyz
                    rem = i_vox_ % nyz
                    iy = iy_lo + rem // nz
                    iz = iz_lo + rem % nz
                    dx = qd.cast(ix, gs.qd_float) - x
                    dy = qd.cast(iy, gs.qd_float) - y
                    dz = qd.cast(iz, gs.qd_float) - z
                    u = 1.0 - (dx**2 + dy**2 + dz**2) * 0.0625
                    if u > 0.0:
                        w = poly6 * u**3
                        qd.atomic_add(density_fixed[i_blk, ix, iy, iz], qd.round(w * DENSITY_SCALE, gs.qd_int))
                        qd.atomic_max(vol[CH_NEAREST, i_blk, ix, iy, iz], w)

        for i_vox in range(n_density * 4096):
            i_blk = i_vox >> 12
            rem = i_vox & 4095
            ix = rem >> 8
            iy = (rem >> 4) & 15
            iz = rem & 15
            vol[CH_DENSITY, i_blk, ix, iy, iz] = qd.cast(density_fixed[i_blk, ix, iy, iz], gs.qd_float) / DENSITY_SCALE

    for i_vox in range(n_density * 4096):
        i_blk = i_vox >> 12
        rem = i_vox & 4095
        ix = rem >> 8
        iy = (rem >> 4) & 15
        iz = rem & 15
        center = vol[CH_DENSITY, i_blk, ix, iy, iz]
        val = gs.qd_float(-0.5)
        blend = gs.qd_float(0.0)
        if center > 0.0:
            val = center - 0.5
            lo_x = func_read_vol_voxel(i_blk, ix - 2, iy, iz, vol, nbr_blk, n_density, default_val=0.0, ch=CH_DENSITY)
            hi_x = func_read_vol_voxel(i_blk, ix + 2, iy, iz, vol, nbr_blk, n_density, default_val=0.0, ch=CH_DENSITY)
            lo_y = func_read_vol_voxel(i_blk, ix, iy - 2, iz, vol, nbr_blk, n_density, default_val=0.0, ch=CH_DENSITY)
            hi_y = func_read_vol_voxel(i_blk, ix, iy + 2, iz, vol, nbr_blk, n_density, default_val=0.0, ch=CH_DENSITY)
            lo_z = func_read_vol_voxel(i_blk, ix, iy, iz - 2, vol, nbr_blk, n_density, default_val=0.0, ch=CH_DENSITY)
            hi_z = func_read_vol_voxel(i_blk, ix, iy, iz + 2, vol, nbr_blk, n_density, default_val=0.0, ch=CH_DENSITY)
            peak = qd.max(center, qd.max(qd.max(lo_x, hi_x), qd.max(qd.max(lo_y, hi_y), qd.max(lo_z, hi_z))))
            gx = 0.25 * (hi_x - lo_x)
            gy = 0.25 * (hi_y - lo_y)
            gz = 0.25 * (hi_z - lo_z)
            norm_sq = gx**2 + gy**2 + gz**2
            if norm_sq > 0.0:
                dxx = 0.25 * (lo_x + hi_x - 2.0 * center)
                dyy = 0.25 * (lo_y + hi_y - 2.0 * center)
                dzz = 0.25 * (lo_z + hi_z - 2.0 * center)
                dxy = 0.0625 * (
                    (
                        func_read_vol_voxel(
                            i_blk, ix + 2, iy + 2, iz, vol, nbr_blk, n_density, default_val=0.0, ch=CH_DENSITY
                        )
                        - func_read_vol_voxel(
                            i_blk, ix + 2, iy - 2, iz, vol, nbr_blk, n_density, default_val=0.0, ch=CH_DENSITY
                        )
                    )
                    - (
                        func_read_vol_voxel(
                            i_blk, ix - 2, iy + 2, iz, vol, nbr_blk, n_density, default_val=0.0, ch=CH_DENSITY
                        )
                        - func_read_vol_voxel(
                            i_blk, ix - 2, iy - 2, iz, vol, nbr_blk, n_density, default_val=0.0, ch=CH_DENSITY
                        )
                    )
                )
                dyz = 0.0625 * (
                    (
                        func_read_vol_voxel(
                            i_blk, ix, iy + 2, iz + 2, vol, nbr_blk, n_density, default_val=0.0, ch=CH_DENSITY
                        )
                        - func_read_vol_voxel(
                            i_blk, ix, iy + 2, iz - 2, vol, nbr_blk, n_density, default_val=0.0, ch=CH_DENSITY
                        )
                    )
                    - (
                        func_read_vol_voxel(
                            i_blk, ix, iy - 2, iz + 2, vol, nbr_blk, n_density, default_val=0.0, ch=CH_DENSITY
                        )
                        - func_read_vol_voxel(
                            i_blk, ix, iy - 2, iz - 2, vol, nbr_blk, n_density, default_val=0.0, ch=CH_DENSITY
                        )
                    )
                )
                dzx = 0.0625 * (
                    (
                        func_read_vol_voxel(
                            i_blk, ix + 2, iy, iz + 2, vol, nbr_blk, n_density, default_val=0.0, ch=CH_DENSITY
                        )
                        - func_read_vol_voxel(
                            i_blk, ix - 2, iy, iz + 2, vol, nbr_blk, n_density, default_val=0.0, ch=CH_DENSITY
                        )
                    )
                    - (
                        func_read_vol_voxel(
                            i_blk, ix + 2, iy, iz - 2, vol, nbr_blk, n_density, default_val=0.0, ch=CH_DENSITY
                        )
                        - func_read_vol_voxel(
                            i_blk, ix - 2, iy, iz - 2, vol, nbr_blk, n_density, default_val=0.0, ch=CH_DENSITY
                        )
                    )
                )
                trace_scaled = (
                    dxx * (norm_sq - gx**2)
                    + dyy * (norm_sq - gy**2)
                    + dzz * (norm_sq - gz**2)
                    - 2.0 * (dxy * gx * gy + dyz * gy * gz + dzx * gz * gx)
                )
                val = val - 0.8 * trace_scaled / norm_sq
            sparse = qd.math.clamp((1.0 - peak) * inv_one_minus_sheet, 0.0, 1.0)
            if sparse > 0.0:
                diff = 3.0 * (vol[CH_NEAREST, i_blk, ix, iy, iz] - threshold) - val
                if diff > 0.0:
                    val = val + sparse * diff
            support = qd.math.clamp((peak - line_peak) * inv_sheet_minus_line, 0.0, 1.0)
            blend = support**2 * (3.0 - 2.0 * support)
        vol[CH_RAW, i_blk, ix, iy, iz] = val
        vol[CH_BLEND, i_blk, ix, iy, iz] = blend

    for i_vox in range(n_density * 4096):
        i_blk = i_vox >> 12
        rem = i_vox & 4095
        ix = rem >> 8
        iy = (rem >> 4) & 15
        iz = rem & 15
        t_blend = vol[CH_BLEND, i_blk, ix, iy, iz]
        center = vol[CH_RAW, i_blk, ix, iy, iz]
        val = center
        if t_blend > 0.0:
            acc = gs.qd_float(0.0)
            for dx in qd.static(range(-1, 2)):
                wx = qd.static(2.0 if dx == 0 else 1.0)
                for dy in qd.static(range(-1, 2)):
                    wxy = qd.static(wx * (2.0 if dy == 0 else 1.0))
                    for dz in qd.static(range(-1, 2)):
                        w = qd.static(wxy * (2.0 if dz == 0 else 1.0))
                        acc = acc + w * func_read_vol_voxel(
                            i_blk, ix + dx, iy + dy, iz + dz, vol, nbr_blk, n_density, default_val=-0.5, ch=CH_RAW
                        )
            val = center * (1.0 - t_blend) + t_blend * (acc * 0.015625)
        vol[CH_FIELD, i_blk, ix, iy, iz] = -val

    for i_vox in range(n_blks * 4096):
        i_blk = i_vox >> 12
        rem = i_vox & 4095
        ix = rem >> 8
        iy = (rem >> 4) & 15
        iz = rem & 15
        signs = 0
        for i_corner in qd.static(range(8)):
            dx, dy, dz = qd.static(CORNER_OFFS[i_corner])
            val = func_read_vol_voxel(
                i_blk, ix + dx, iy + dy, iz + dz, vol, nbr_blk, n_density, default_val=0.5, ch=CH_FIELD
            )
            if val < 0.0:
                signs = signs | (1 << i_corner)
        blk_cells[BLK_SIGNS, i_blk, ix, iy, iz] = qd.select(signs == 255, 0, signs)


@qd.kernel(fastcache=True)
def kernel_fill_split_and_count(
    vol: qd.types.ndarray(),
    nbr_blk: qd.types.ndarray(),
    blk_cells: qd.types.ndarray(),
    lut: qd.types.ndarray(),
    cell_meta: qd.types.ndarray(),
    cell_samples: qd.types.ndarray(),
    cell_counts: qd.types.ndarray(),
    n_blks: int,
    n_density: int,
    n_cells: int,
):
    CH_BLEND = qd.static(3)
    CH_FIELD = qd.static(4)
    BLK_SIGNS = qd.static(0)
    BLK_CELL_ID = qd.static(1)
    OFF_EDGE_COMPONENT = qd.static(48)
    OFF_N_COMPONENTS = qd.static(7920)
    OFF_SPLIT_CONFIG = qd.static(8576)
    OFF_CONFIG_START = qd.static(12512)
    OFF_SADDLE_BIT = qd.static(12769)
    OFF_FACE_CORNERS = qd.static(14305)
    OFF_AXES = qd.static(14329)
    CORNER_OFFS = qd.static(((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)))

    for i_vox in range(n_blks * 4096):
        i_blk = i_vox >> 12
        rem = i_vox & 4095
        ix = rem >> 8
        iy = (rem >> 4) & 15
        iz = rem & 15
        signs = blk_cells[BLK_SIGNS, i_blk, ix, iy, iz]
        if signs != 0:
            i_cell = blk_cells[BLK_CELL_ID, i_blk, ix, iy, iz]
            cell_meta[i_cell, 0] = i_blk
            cell_meta[i_cell, 1] = ix
            cell_meta[i_cell, 2] = iy
            cell_meta[i_cell, 3] = iz
            w_max = gs.qd_float(0.0)
            samples = qd.Vector.zero(gs.qd_float, 8)
            for i_corner in qd.static(range(8)):
                dx, dy, dz = qd.static(CORNER_OFFS[i_corner])
                sv = func_read_vol_voxel(
                    i_blk, ix + dx, iy + dy, iz + dz, vol, nbr_blk, n_density, default_val=0.5, ch=CH_FIELD
                )
                wv = func_read_vol_voxel(
                    i_blk, ix + dx, iy + dy, iz + dz, vol, nbr_blk, n_density, default_val=0.0, ch=CH_BLEND
                )
                samples[i_corner] = sv
                cell_samples[i_cell, i_corner] = sv
                w_max = qd.max(w_max, wv)
            cell_samples[i_cell, 8] = w_max
            cfg = lut[OFF_CONFIG_START + signs]
            if lut[OFF_CONFIG_START + signs + 1] > cfg + 1:
                for i_face in qd.static(range(6)):
                    bit = lut[OFF_SADDLE_BIT + signs * 6 + i_face]
                    if bit != 0:
                        fc0 = lut[OFF_FACE_CORNERS + i_face * 4]
                        fc1 = lut[OFF_FACE_CORNERS + i_face * 4 + 1]
                        fc2 = lut[OFF_FACE_CORNERS + i_face * 4 + 2]
                        fc3 = lut[OFF_FACE_CORNERS + i_face * 4 + 3]
                        a = samples[fc0]
                        bv = samples[fc1]
                        cv = samples[fc2]
                        dv = samples[fc3]
                        det = a * cv - bv * dv
                        if (a < 0.0 and det > 0.0) or (a >= 0.0 and det < 0.0):
                            cfg = cfg + bit
            cell_meta[i_cell, 4] = cfg

    for i_axis in qd.static(range(3)):
        # Checkerboard by axis coordinate parity so each pair (i_cell, i_cell - e_axis) is owned by at most one thread.
        for parity in qd.static(range(2)):
            for i_cell in range(n_cells):
                if (cell_meta[i_cell, 1 + i_axis] & 1) == parity:
                    cfg = cell_meta[i_cell, 4]
                    split = lut[OFF_SPLIT_CONFIG + cfg * 6 + 2 * i_axis]
                    if split >= 0:
                        i_blk = cell_meta[i_cell, 0]
                        lx = cell_meta[i_cell, 1]
                        ly = cell_meta[i_cell, 2]
                        lz = cell_meta[i_cell, 3]
                        ux = lut[OFF_AXES + i_axis * 3]
                        uy = lut[OFF_AXES + i_axis * 3 + 1]
                        uz = lut[OFF_AXES + i_axis * 3 + 2]
                        j_cell = func_neighbor_cell_id(i_blk, lx, ly, lz, -ux, -uy, -uz, blk_cells, nbr_blk)
                        if j_cell >= 0:
                            other_cfg = cell_meta[j_cell, 4]
                            other_split = lut[OFF_SPLIT_CONFIG + other_cfg * 6 + 2 * i_axis + 1]
                            if other_split >= 0:
                                cell_meta[i_cell, 4] = split
                                cell_meta[j_cell, 4] = other_split

    for i_cell in range(n_cells):
        cfg = cell_meta[i_cell, 4]
        cell_counts[0, i_cell] = lut[OFF_N_COMPONENTS + cfg]
        q0 = qd.select(lut[OFF_EDGE_COMPONENT + cfg * 12 + 0] >= 0, 1, 0)
        q1 = qd.select(lut[OFF_EDGE_COMPONENT + cfg * 12 + 3] >= 0, 1, 0)
        q2 = qd.select(lut[OFF_EDGE_COMPONENT + cfg * 12 + 8] >= 0, 1, 0)
        cell_counts[1, i_cell] = q0 + q1 + q2


@qd.func
def func_taubin_pass(
    i_v: int,
    vert_cell: qd.types.ndarray(),
    cell_nbrs: qd.types.ndarray(),
    cq_start: qd.types.ndarray(),
    v_aux: qd.types.ndarray(),
    nbr26_weights: qd.types.ndarray(),
    v_buf: qd.types.ndarray(),
    rate: float,
    src_ch: qd.template(),
    dst_ch: qd.template(),
):
    i_cell = vert_cell[i_v]
    vx = v_buf[src_ch, i_v, 0]
    vy = v_buf[src_ch, i_v, 1]
    vz = v_buf[src_ch, i_v, 2]
    sx = gs.qd_float(0.0)
    sy = gs.qd_float(0.0)
    sz = gs.qd_float(0.0)
    w_sum = gs.qd_float(0.0)
    n_nbrs = cell_nbrs[i_cell, 26]
    for i_nbr_ in range(n_nbrs):
        packed = cell_nbrs[i_cell, i_nbr_]
        j_cell = packed >> 5
        dw = nbr26_weights[packed & 31]
        j_v_start = cq_start[0, j_cell]
        j_v_end = cq_start[0, j_cell + 1]
        for j_v in range(j_v_start, j_v_end):
            wj = v_aux[0, j_v] * dw
            w_sum = w_sum + wj
            sx = sx + wj * (v_buf[src_ch, j_v, 0] - vx)
            sy = sy + wj * (v_buf[src_ch, j_v, 1] - vy)
            sz = sz + wj * (v_buf[src_ch, j_v, 2] - vz)
    scale = rate * v_aux[1, i_v] / (1.0 + w_sum)
    v_buf[dst_ch, i_v, 0] = vx + scale * sx
    v_buf[dst_ch, i_v, 1] = vy + scale * sy
    v_buf[dst_ch, i_v, 2] = vz + scale * sz


@qd.kernel(fastcache=True)
def kernel_extract_smooth_triangulate(
    blk_coords: qd.types.ndarray(),
    cell_meta: qd.types.ndarray(),
    cell_samples: qd.types.ndarray(),
    cq_start: qd.types.ndarray(),
    blk_cells: qd.types.ndarray(),
    nbr_blk: qd.types.ndarray(),
    lut: qd.types.ndarray(),
    nbr26_weights: qd.types.ndarray(),
    v_buf: qd.types.ndarray(),
    normals_fixed: qd.types.ndarray(),
    v_aux: qd.types.ndarray(),
    vert_cell: qd.types.ndarray(),
    quads: qd.types.ndarray(),
    cell_nbrs: qd.types.ndarray(),
    faces: qd.types.ndarray(),
    n_cells: int,
    n_verts: int,
    n_quads: int,
    radius: float,
    is_gpu: qd.template(),
):
    V_POS = qd.static(0)
    V_NRM = qd.static(1)
    V_TMP = qd.static(2)
    N_NBR_LANES = qd.static(32 if is_gpu else 1)
    OFF_CORNERS = qd.static(0)
    OFF_EDGE_ENDPOINTS = qd.static(24)
    OFF_EDGE_COMPONENT = qd.static(48)
    OFF_N_COMPONENTS = qd.static(7920)
    OFF_AXES = qd.static(14329)
    OFF_INCIDENT_EDGES = qd.static(14338)
    OFF_NBR26_OFFSETS = qd.static(14350)
    # The normals add as integers, for the same reason as the density in kernel_build_field_and_mark_cells
    NORMAL_SCALE = qd.static(2.0**20)
    # Both diagonals of a flat or symmetric quad are equivalent. Without a margin, the rounding of the vertices would
    # pick one, and the shading of a liquid would flicker with the slightest motion of its particles. Diagonals whose
    # cosines are this close bend the surface alike, while rounding changes the cosines by far less.
    DIAGONAL_MARGIN = qd.static(1e-3)

    for i_cell in range(n_cells):
        i_blk = cell_meta[i_cell, 0]
        lx = cell_meta[i_cell, 1]
        ly = cell_meta[i_cell, 2]
        lz = cell_meta[i_cell, 3]
        cx_i = qd.cast(blk_coords[i_blk, 0] * 16 + lx, gs.qd_float)
        cy_i = qd.cast(blk_coords[i_blk, 1] * 16 + ly, gs.qd_float)
        cz_i = qd.cast(blk_coords[i_blk, 2] * 16 + lz, gs.qd_float)
        cfg = cell_meta[i_cell, 4]
        i_v_start = cq_start[0, i_cell]
        n_comp = lut[OFF_N_COMPONENTS + cfg]
        strength_i = cell_samples[i_cell, 8]
        for i_comp in range(n_comp):
            px = gs.qd_float(0.0)
            py = gs.qd_float(0.0)
            pz = gs.qd_float(0.0)
            n_crossings = 0
            for i_edge in qd.static(range(12)):
                if lut[OFF_EDGE_COMPONENT + cfg * 12 + i_edge] == i_comp:
                    ea = lut[OFF_EDGE_ENDPOINTS + i_edge * 2]
                    eb = lut[OFF_EDGE_ENDPOINTS + i_edge * 2 + 1]
                    lo = cell_samples[i_cell, ea]
                    hi = cell_samples[i_cell, eb]
                    t_e = lo / (lo - hi)
                    om_t = 1.0 - t_e
                    px = (
                        px
                        + om_t * qd.cast(lut[OFF_CORNERS + ea * 3], gs.qd_float)
                        + t_e * qd.cast(lut[OFF_CORNERS + eb * 3], gs.qd_float)
                    )
                    py = (
                        py
                        + om_t * qd.cast(lut[OFF_CORNERS + ea * 3 + 1], gs.qd_float)
                        + t_e * qd.cast(lut[OFF_CORNERS + eb * 3 + 1], gs.qd_float)
                    )
                    pz = (
                        pz
                        + om_t * qd.cast(lut[OFF_CORNERS + ea * 3 + 2], gs.qd_float)
                        + t_e * qd.cast(lut[OFF_CORNERS + eb * 3 + 2], gs.qd_float)
                    )
                    n_crossings = n_crossings + 1
            inv_n = 1.0 / qd.cast(n_crossings, gs.qd_float)
            px = px * inv_n
            py = py * inv_n
            pz = pz * inv_n
            dx = px - 0.5
            dy = py - 0.5
            dz = pz - 0.5
            i_v = i_v_start + i_comp
            v_aux[0, i_v] = 1.0 - (4.0 / 3.0) * (dx**2 + dy**2 + dz**2)
            v_buf[V_POS, i_v, 0] = cx_i + px
            v_buf[V_POS, i_v, 1] = cy_i + py
            v_buf[V_POS, i_v, 2] = cz_i + pz
            v_aux[1, i_v] = strength_i
            vert_cell[i_v] = i_cell

        i_q = cq_start[1, i_cell]
        i_q_end = cq_start[1, i_cell + 1]
        if i_q < i_q_end:
            is_inside = qd.select(cell_samples[i_cell, 0] < 0.0, 1, 0)
            for i_axis in qd.static(range(3)):
                ie0 = lut[OFF_INCIDENT_EDGES + i_axis * 4]
                ec0 = lut[OFF_EDGE_COMPONENT + cfg * 12 + ie0]
                if ec0 >= 0:
                    ua = (i_axis + 1) % 3
                    va = (i_axis + 2) % 3
                    ux = lut[OFF_AXES + ua * 3]
                    uy = lut[OFF_AXES + ua * 3 + 1]
                    uz = lut[OFF_AXES + ua * 3 + 2]
                    vx = lut[OFF_AXES + va * 3]
                    vy = lut[OFF_AXES + va * 3 + 1]
                    vz = lut[OFF_AXES + va * 3 + 2]
                    i_cell_1 = func_neighbor_cell_id(i_blk, lx, ly, lz, -ux, -uy, -uz, blk_cells, nbr_blk)
                    i_cell_2 = func_neighbor_cell_id(
                        i_blk, lx, ly, lz, -ux - vx, -uy - vy, -uz - vz, blk_cells, nbr_blk
                    )
                    i_cell_3 = func_neighbor_cell_id(i_blk, lx, ly, lz, -vx, -vy, -vz, blk_cells, nbr_blk)
                    cfg1 = cell_meta[i_cell_1, 4]
                    cfg2 = cell_meta[i_cell_2, 4]
                    cfg3 = cell_meta[i_cell_3, 4]
                    ie1 = lut[OFF_INCIDENT_EDGES + i_axis * 4 + 1]
                    ie2 = lut[OFF_INCIDENT_EDGES + i_axis * 4 + 2]
                    ie3 = lut[OFF_INCIDENT_EDGES + i_axis * 4 + 3]
                    quads[i_q, 0] = i_v_start + ec0
                    quads[i_q, 1] = cq_start[0, i_cell_1] + lut[OFF_EDGE_COMPONENT + cfg1 * 12 + ie1]
                    quads[i_q, 2] = cq_start[0, i_cell_2] + lut[OFF_EDGE_COMPONENT + cfg2 * 12 + ie2]
                    quads[i_q, 3] = cq_start[0, i_cell_3] + lut[OFF_EDGE_COMPONENT + cfg3 * 12 + ie3]
                    quads[i_q, 4] = is_inside
                    i_q = i_q + 1

    # Compact occupied 26-neighbors as (j_cell << 5) | i_nbr so Taubin passes skip empty cells and coalesce reads.
    for i_cell, i_lane in qd.ndrange(n_cells, N_NBR_LANES):
        i_blk = cell_meta[i_cell, 0]
        lx = cell_meta[i_cell, 1]
        ly = cell_meta[i_cell, 2]
        lz = cell_meta[i_cell, 3]
        if qd.static(is_gpu):
            j_cell = -1
            if i_lane < 26:
                ox = lut[OFF_NBR26_OFFSETS + i_lane * 3]
                oy = lut[OFF_NBR26_OFFSETS + i_lane * 3 + 1]
                oz = lut[OFF_NBR26_OFFSETS + i_lane * 3 + 2]
                j_cell = func_neighbor_cell_id(i_blk, lx, ly, lz, ox, oy, oz, blk_cells, nbr_blk)
            mask = qd_block_ballot(j_cell != -1)
            rank, total = qd_block_mask_rank(mask)
            if j_cell != -1:
                cell_nbrs[i_cell, rank] = (j_cell << 5) | i_lane
            if i_lane == 0:
                cell_nbrs[i_cell, 26] = total
        else:
            n_nbrs = 0
            for i_nbr in qd.static(range(26)):
                ox = lut[OFF_NBR26_OFFSETS + i_nbr * 3]
                oy = lut[OFF_NBR26_OFFSETS + i_nbr * 3 + 1]
                oz = lut[OFF_NBR26_OFFSETS + i_nbr * 3 + 2]
                j_cell = func_neighbor_cell_id(i_blk, lx, ly, lz, ox, oy, oz, blk_cells, nbr_blk)
                if j_cell != -1:
                    cell_nbrs[i_cell, n_nbrs] = (j_cell << 5) | i_nbr
                    n_nbrs = n_nbrs + 1
            cell_nbrs[i_cell, 26] = n_nbrs

    # 10 alternating Taubin passes: even writes V_POS -> V_TMP, odd writes V_TMP -> V_POS
    for i_pass in qd.static(range(10)):
        if qd.static((i_pass & 1) == 0):
            for i_v in range(n_verts):
                func_taubin_pass(
                    i_v,
                    vert_cell,
                    cell_nbrs,
                    cq_start,
                    v_aux,
                    nbr26_weights,
                    v_buf,
                    rate=0.63,
                    src_ch=V_POS,
                    dst_ch=V_TMP,
                )
        else:
            for i_v in range(n_verts):
                func_taubin_pass(
                    i_v,
                    vert_cell,
                    cell_nbrs,
                    cq_start,
                    v_aux,
                    nbr26_weights,
                    v_buf,
                    rate=-0.65,
                    src_ch=V_TMP,
                    dst_ch=V_POS,
                )

    for i_q in range(n_quads):
        v0 = quads[i_q, 0]
        v2 = quads[i_q, 2]
        va = quads[i_q, 1]
        vb = quads[i_q, 3]
        if quads[i_q, 4] == 0:
            va = quads[i_q, 3]
            vb = quads[i_q, 1]

        p0x, p0y, p0z = v_buf[V_POS, v0, 0], v_buf[V_POS, v0, 1], v_buf[V_POS, v0, 2]
        pax, pay, paz = v_buf[V_POS, va, 0], v_buf[V_POS, va, 1], v_buf[V_POS, va, 2]
        p2x, p2y, p2z = v_buf[V_POS, v2, 0], v_buf[V_POS, v2, 1], v_buf[V_POS, v2, 2]
        pbx, pby, pbz = v_buf[V_POS, vb, 0], v_buf[V_POS, vb, 1], v_buf[V_POS, vb, 2]

        e1x, e1y, e1z = pax - p0x, pay - p0y, paz - p0z
        e2x, e2y, e2z = p2x - p0x, p2y - p0y, p2z - p0z
        e3x, e3y, e3z = pbx - p0x, pby - p0y, pbz - p0z

        n0x, n0y, n0z = e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z, e1x * e2y - e1y * e2x
        n1x, n1y, n1z = e2y * e3z - e2z * e3y, e2z * e3x - e2x * e3z, e2x * e3y - e2y * e3x
        norm0 = qd.max(qd.sqrt(n0x**2 + n0y**2 + n0z**2) * qd.sqrt(n1x**2 + n1y**2 + n1z**2), 1e-30)
        agree0 = (n0x * n1x + n0y * n1y + n0z * n1z) / norm0

        m0x, m0y, m0z = e1y * e3z - e1z * e3y, e1z * e3x - e1x * e3z, e1x * e3y - e1y * e3x
        f1x, f1y, f1z = p2x - pax, p2y - pay, p2z - paz
        f2x, f2y, f2z = pbx - pax, pby - pay, pbz - paz
        m1x, m1y, m1z = f1y * f2z - f1z * f2y, f1z * f2x - f1x * f2z, f1x * f2y - f1y * f2x
        norm1 = qd.max(qd.sqrt(m0x**2 + m0y**2 + m0z**2) * qd.sqrt(m1x**2 + m1y**2 + m1z**2), 1e-30)
        agree1 = (m0x * m1x + m0y * m1y + m0z * m1z) / norm1

        i_f = 2 * i_q
        if agree1 > agree0 + DIAGONAL_MARGIN:
            faces[i_f, 0], faces[i_f, 1], faces[i_f, 2] = v0, va, vb
            faces[i_f + 1, 0], faces[i_f + 1, 1], faces[i_f + 1, 2] = va, v2, vb
            m0x_i = qd.round(m0x * NORMAL_SCALE, gs.qd_int)
            m0y_i = qd.round(m0y * NORMAL_SCALE, gs.qd_int)
            m0z_i = qd.round(m0z * NORMAL_SCALE, gs.qd_int)
            m1x_i = qd.round(m1x * NORMAL_SCALE, gs.qd_int)
            m1y_i = qd.round(m1y * NORMAL_SCALE, gs.qd_int)
            m1z_i = qd.round(m1z * NORMAL_SCALE, gs.qd_int)
            # Combine the two triangle normals on the shared diagonal vertices before issuing atomics
            msx_i, msy_i, msz_i = m0x_i + m1x_i, m0y_i + m1y_i, m0z_i + m1z_i
            qd.atomic_add(normals_fixed[v0, 0], m0x_i)
            qd.atomic_add(normals_fixed[v0, 1], m0y_i)
            qd.atomic_add(normals_fixed[v0, 2], m0z_i)
            qd.atomic_add(normals_fixed[va, 0], msx_i)
            qd.atomic_add(normals_fixed[va, 1], msy_i)
            qd.atomic_add(normals_fixed[va, 2], msz_i)
            qd.atomic_add(normals_fixed[vb, 0], msx_i)
            qd.atomic_add(normals_fixed[vb, 1], msy_i)
            qd.atomic_add(normals_fixed[vb, 2], msz_i)
            qd.atomic_add(normals_fixed[v2, 0], m1x_i)
            qd.atomic_add(normals_fixed[v2, 1], m1y_i)
            qd.atomic_add(normals_fixed[v2, 2], m1z_i)
        else:
            faces[i_f, 0], faces[i_f, 1], faces[i_f, 2] = v0, va, v2
            faces[i_f + 1, 0], faces[i_f + 1, 1], faces[i_f + 1, 2] = v0, v2, vb
            n0x_i = qd.round(n0x * NORMAL_SCALE, gs.qd_int)
            n0y_i = qd.round(n0y * NORMAL_SCALE, gs.qd_int)
            n0z_i = qd.round(n0z * NORMAL_SCALE, gs.qd_int)
            n1x_i = qd.round(n1x * NORMAL_SCALE, gs.qd_int)
            n1y_i = qd.round(n1y * NORMAL_SCALE, gs.qd_int)
            n1z_i = qd.round(n1z * NORMAL_SCALE, gs.qd_int)
            nsx_i, nsy_i, nsz_i = n0x_i + n1x_i, n0y_i + n1y_i, n0z_i + n1z_i
            qd.atomic_add(normals_fixed[v0, 0], nsx_i)
            qd.atomic_add(normals_fixed[v0, 1], nsy_i)
            qd.atomic_add(normals_fixed[v0, 2], nsz_i)
            qd.atomic_add(normals_fixed[va, 0], n0x_i)
            qd.atomic_add(normals_fixed[va, 1], n0y_i)
            qd.atomic_add(normals_fixed[va, 2], n0z_i)
            qd.atomic_add(normals_fixed[v2, 0], nsx_i)
            qd.atomic_add(normals_fixed[v2, 1], nsy_i)
            qd.atomic_add(normals_fixed[v2, 2], nsz_i)
            qd.atomic_add(normals_fixed[vb, 0], n1x_i)
            qd.atomic_add(normals_fixed[vb, 1], n1y_i)
            qd.atomic_add(normals_fixed[vb, 2], n1z_i)

    for i_v in range(n_verts):
        v_buf[V_POS, i_v, 0] = v_buf[V_POS, i_v, 0] * radius
        v_buf[V_POS, i_v, 1] = v_buf[V_POS, i_v, 1] * radius
        v_buf[V_POS, i_v, 2] = v_buf[V_POS, i_v, 2] * radius
        nx = qd.cast(normals_fixed[i_v, 0], gs.qd_float)
        ny = qd.cast(normals_fixed[i_v, 1], gs.qd_float)
        nz = qd.cast(normals_fixed[i_v, 2], gs.qd_float)
        inv_len = 1.0 / qd.max(qd.sqrt(nx**2 + ny**2 + nz**2), 1e-10)
        v_buf[V_NRM, i_v, 0] = nx * inv_len
        v_buf[V_NRM, i_v, 1] = ny * inv_len
        v_buf[V_NRM, i_v, 2] = nz * inv_len


def _sync_mps(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def _sync_qd_mps(device: torch.device) -> None:
    if device.type == "mps":
        qd.sync()


def _build_sparse_cell_neighbors(
    coords_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    uniq, cell_id = np.unique(coords_np, axis=0, return_inverse=True)
    cell_id = cell_id.astype(gs.np_int)
    n_cells = len(uniq)
    order = np.argsort(cell_id, kind="stable").astype(gs.np_int)
    counts = np.bincount(cell_id, minlength=n_cells)
    cell_start = np.empty(n_cells + 1, dtype=gs.np_int)
    cell_start[0] = 0
    np.cumsum(counts, out=cell_start[1:])
    # A cell is found by its key among the sorted keys of all cells. A key packs the rank of the (x, y) column of the cell
    # with the rank of its z coordinate, each below the number of cells, so that it fits in 64 bits however far apart the
    # particles are. Packing the three coordinates at once would not.
    axes_coords = [np.unique(uniq[:, i]) for i in range(3)]
    axes_rank = np.empty((3, 3, n_cells), dtype=np.int64)
    axes_is_present = np.empty((3, 3, n_cells), dtype=np.bool_)
    for i in range(3):
        for i_offset, offset in enumerate((-1, 0, 1)):
            coords_nbr = uniq[:, i] + offset
            rank = np.minimum(np.searchsorted(axes_coords[i], coords_nbr), len(axes_coords[i]) - 1)
            axes_rank[i, i_offset] = rank
            axes_is_present[i, i_offset] = axes_coords[i][rank] == coords_nbr
    n_y, n_z = len(axes_coords[1]), len(axes_coords[2])
    columns_key, columns_rank = np.unique(axes_rank[0, 1] * n_y + axes_rank[1, 1], return_inverse=True)
    keys = columns_rank * n_z + axes_rank[2, 1]
    nbr_cells = np.full((n_cells, 27), -1, dtype=gs.np_int)
    for i_column, (i_x, i_y) in enumerate(np.ndindex(3, 3)):
        columns_key_nbr = axes_rank[0, i_x] * n_y + axes_rank[1, i_y]
        columns_nbr = np.minimum(np.searchsorted(columns_key, columns_key_nbr), len(columns_key) - 1)
        is_column_present = axes_is_present[0, i_x] & axes_is_present[1, i_y]
        is_column_present &= columns_key[columns_nbr] == columns_key_nbr
        for i_z in range(3):
            keys_nbr = columns_nbr * n_z + axes_rank[2, i_z]
            cells_nbr = np.minimum(np.searchsorted(keys, keys_nbr), n_cells - 1)
            is_present = is_column_present & axes_is_present[2, i_z] & (keys[cells_nbr] == keys_nbr)
            nbr_cells[is_present, 3 * i_column + i_z] = cells_nbr[is_present]
    return cell_id, order, cell_start, nbr_cells


def _build_sparse_blocks(
    pts_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    fpts = np.floor(pts_np).astype(np.int64)
    b0 = (fpts - 3) >> 4
    b1 = (fpts + 4) >> 4
    blk_map: dict[tuple[int, int, int], int] = {}
    blk_coords_list: list[tuple[int, int, int]] = []
    pair_b: list[int] = []
    pair_p: list[int] = []
    for p_idx in range(len(pts_np)):
        x0, y0, z0 = int(b0[p_idx, 0]), int(b0[p_idx, 1]), int(b0[p_idx, 2])
        x1, y1, z1 = int(b1[p_idx, 0]), int(b1[p_idx, 1]), int(b1[p_idx, 2])
        for bx in range(x0, x1 + 1):
            for by in range(y0, y1 + 1):
                for bz in range(z0, z1 + 1):
                    key = (bx, by, bz)
                    bid = blk_map.get(key)
                    if bid is None:
                        bid = len(blk_coords_list)
                        blk_map[key] = bid
                        blk_coords_list.append(key)
                    pair_b.append(bid)
                    pair_p.append(p_idx)
    n_density = len(blk_coords_list)
    for blk_idx in range(n_density):
        bx0, by0, bz0 = blk_coords_list[blk_idx]
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    if dx or dy or dz:
                        key = (bx0 - dx, by0 - dy, bz0 - dz)
                        if key not in blk_map:
                            blk_map[key] = len(blk_coords_list)
                            blk_coords_list.append(key)
    n_blks = len(blk_coords_list)
    blk_coords = np.array(blk_coords_list, dtype=gs.np_int)
    nbr_blk = np.full((n_blks, 27), -1, dtype=gs.np_int)
    for blk_idx, (bx0, by0, bz0) in enumerate(blk_coords_list):
        nbr_idx = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    nb = blk_map.get((bx0 + dx, by0 + dy, bz0 + dz))
                    if nb is not None:
                        nbr_blk[blk_idx, nbr_idx] = nb
                    nbr_idx += 1
    pair_bp = np.column_stack((pair_b, pair_p)).astype(gs.np_int) if pair_b else np.empty((0, 2), dtype=gs.np_int)
    return blk_coords, pair_bp, nbr_blk, n_density


def isolated_particles(points: torch.Tensor, diameter: float, bounds: np.ndarray | None = None) -> torch.Tensor:
    """Identify particles whose sphere of given diameter overlaps no other particle sphere.

    Parameters
    ----------
    points : torch.Tensor
        Particle positions on the active simulation device.
    diameter : float
        Sphere diameter used to test overlap between particles.
    bounds : np.ndarray | None
        Optional precomputed shape-(2, 3) (lower, upper) coordinate bounds of the points. Defaults to None.

    Returns
    -------
    torch.Tensor
        Boolean mask selecting isolated particles.
    """
    n_pts = len(points)
    device = points.device
    if n_pts <= 1:
        return torch.ones(n_pts, dtype=torch.bool, device=device)
    pts = points.to(dtype=gs.tc_float, copy=False).contiguous()
    inv_d = 1.0 / diameter
    if bounds is not None:
        p_lo, p_hi = bounds
    else:
        p_lo, p_hi = tensor_to_array(torch.stack((pts.amin(dim=0), pts.amax(dim=0))))
    min_x, min_y, min_z = (math.floor(v * inv_d) - 1 for v in p_lo)
    max_x, max_y, max_z = (math.floor(v * inv_d) + 1 for v in p_hi)
    sx, sy, sz = max_x - min_x + 1, max_y - min_y + 1, max_z - min_z + 1
    is_isolated = torch.empty(n_pts, dtype=gs.tc_int, device=device)
    if sx <= 256 and sy <= 256 and sz <= 256 and sx * sy * sz <= 262144:
        coords = torch.floor(pts * inv_d).to(dtype=gs.tc_int)
        n_slots = sx * sy * sz
        keys = ((coords[:, 0] - min_x) * sy + (coords[:, 1] - min_y)) * sz + (coords[:, 2] - min_z)
        order = torch.argsort(keys).to(dtype=gs.tc_int)
        counts = torch.bincount(keys, minlength=n_slots)
        cell_start = torch.empty(n_slots + 1, dtype=gs.tc_int, device=device)
        cell_start[0] = 0
        torch.cumsum(counts, dim=0, dtype=gs.tc_int, out=cell_start[1:])
        _sync_mps(device)
        kernel_isolated_particles(
            pts,
            order,
            cell_start,
            is_isolated,
            sx,
            sy,
            sz,
            min_x,
            min_y,
            min_z,
            float(inv_d),
            float(diameter**2),
        )
    else:
        coords_np = np.floor(tensor_to_array(pts) * inv_d).astype(np.int64)
        cell_id_np, order_np, cell_start_np, nbr_cells_np = _build_sparse_cell_neighbors(coords_np)
        cell_id = torch.as_tensor(cell_id_np, dtype=gs.tc_int, device=device)
        order = torch.as_tensor(order_np, dtype=gs.tc_int, device=device)
        cell_start = torch.as_tensor(cell_start_np, dtype=gs.tc_int, device=device)
        nbr_cells = torch.as_tensor(nbr_cells_np, dtype=gs.tc_int, device=device)
        _sync_mps(device)
        kernel_isolated_particles_sparse(pts, cell_id, order, cell_start, nbr_cells, is_isolated, float(diameter**2))
    _sync_qd_mps(device)
    return is_isolated != 0


def surface_nets(
    points: torch.Tensor, radius: float, bounds: np.ndarray | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reconstruct triangulated surface-net vertices, faces, and smooth vertex normals.

    Parameters
    ----------
    points : torch.Tensor
        Liquid particle positions on the active simulation device.
    radius : float
        Particle radius setting the lattice spacing of the surface net.
    bounds : np.ndarray | None
        Optional precomputed shape-(2, 3) (lower, upper) coordinate bounds of the points. Defaults to None.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        Reconstructed (vertices, faces, normals) tensors on the active device.
    """
    n_pts = len(points)
    device = points.device
    if n_pts == 0:
        return (
            torch.empty((0, 3), dtype=gs.tc_float, device=device),
            torch.empty((0, 3), dtype=gs.tc_int, device=device),
            torch.empty((0, 3), dtype=gs.tc_float, device=device),
        )

    is_gpu = device.type != "cpu"
    inv_r = float(1.0 / radius)
    pts = (points.to(dtype=gs.tc_float, copy=False) * inv_r).contiguous()
    if bounds is not None:
        p_lo, p_hi = bounds
        min_x, min_y, min_z = (((math.floor(v * inv_r) - 4) >> 4) - 1 for v in p_lo)
        max_x, max_y, max_z = ((math.floor(v * inv_r) + 5) >> 4 for v in p_hi)
        sx, sy, sz = max_x - min_x + 1, max_y - min_y + 1, max_z - min_z + 1
        if sx > 64 or sy > 64 or sz > 64 or sx * sy * sz > 65536:
            bounds = None
    if bounds is None:
        p_lo, p_hi = tensor_to_array(torch.stack((pts.amin(dim=0), pts.amax(dim=0))))
        min_x, min_y, min_z = (((math.floor(v) - 3) >> 4) - 1 for v in p_lo)
        max_x, max_y, max_z = ((math.floor(v) + 4) >> 4 for v in p_hi)
        sx, sy, sz = max_x - min_x + 1, max_y - min_y + 1, max_z - min_z + 1
    n_grid_slots = sx * sy * sz
    is_dense = sx <= 64 and sy <= 64 and sz <= 64 and n_grid_slots <= 65536

    lut, nbr26_weights = _get_tables(device, gs.tc_int, gs.tc_float)

    if is_dense:
        dense_map = torch.full((n_grid_slots,), -2, dtype=gs.tc_int, device=device)
        blk_coords = torch.empty((n_grid_slots, 3), dtype=gs.tc_int, device=device)
        blk_slots = torch.empty(n_grid_slots, dtype=gs.tc_int, device=device)
        n_blks_buf = torch.zeros(2, dtype=gs.tc_int, device=device)
        p_bcount = torch.empty(n_pts, dtype=gs.tc_int, device=device)
        _sync_mps(device)
        kernel_mark_density_and_halo_blocks(
            pts, dense_map, blk_coords, blk_slots, n_blks_buf, p_bcount, sy, sz, min_x, min_y, min_z
        )
        _sync_qd_mps(device)

        p_offset = torch.empty(n_pts + 1, dtype=gs.tc_int, device=device)
        p_offset[0] = 0
        torch.cumsum(p_bcount, dim=0, dtype=gs.tc_int, out=p_offset[1:])
        n_density, n_blks, total_pairs = torch.stack((n_blks_buf[0], n_blks_buf[1], p_offset[n_pts])).tolist()
        if n_density == 0:
            return (
                torch.empty((0, 3), dtype=gs.tc_float, device=device),
                torch.empty((0, 3), dtype=gs.tc_int, device=device),
                torch.empty((0, 3), dtype=gs.tc_float, device=device),
            )
        # The threads register the blocks in any order. Numbering them by slot gives the vertices and faces of the mesh
        # the same order at every call.
        blk_order = torch.cat(
            (torch.argsort(blk_slots[:n_density]), n_density + torch.argsort(blk_slots[n_density:n_blks]))
        )
        blk_slots, blk_coords = blk_slots[blk_order], blk_coords[blk_order]
        pair_bp = torch.empty((total_pairs, 2), dtype=gs.tc_int, device=device)
        nbr_blk = torch.empty((n_blks, 27), dtype=gs.tc_int, device=device)
    else:
        blk_coords_np, pair_bp_np, nbr_blk_np, n_density = _build_sparse_blocks(tensor_to_array(pts))
        n_blks = len(blk_coords_np)
        if n_density == 0:
            return (
                torch.empty((0, 3), dtype=gs.tc_float, device=device),
                torch.empty((0, 3), dtype=gs.tc_int, device=device),
                torch.empty((0, 3), dtype=gs.tc_float, device=device),
            )
        blk_coords = torch.as_tensor(blk_coords_np, dtype=gs.tc_int, device=device)
        pair_bp = torch.as_tensor(pair_bp_np, dtype=gs.tc_int, device=device)
        nbr_blk = torch.as_tensor(nbr_blk_np, dtype=gs.tc_int, device=device)
        blk_slots = torch.empty(1, dtype=gs.tc_int, device=device)
        dense_map = torch.empty(1, dtype=gs.tc_int, device=device)
        p_offset = torch.empty(1, dtype=gs.tc_int, device=device)

    use_shared_splat = (
        device.type == "cuda" and gs.qd_float == qd.f32 and n_density >= 64 and len(pair_bp) >= 3072 * n_density
    )
    vol = torch.empty((5, n_density, 16, 16, 16), dtype=gs.tc_float, device=device)
    if use_shared_splat:
        density_fixed = torch.empty((1, 1, 1, 1), dtype=gs.tc_int, device=device)
        blk_pend = torch.empty(n_density + 1, dtype=gs.tc_int, device=device)
        blk_pidx = torch.empty(len(pair_bp), dtype=gs.tc_int, device=device)
    else:
        density_fixed = torch.empty((n_density, 16, 16, 16), dtype=gs.tc_int, device=device)
        blk_pend = torch.empty(1, dtype=gs.tc_int, device=device)
        blk_pidx = torch.empty(1, dtype=gs.tc_int, device=device)
    blk_cells = torch.empty((2, n_blks, 16, 16, 16), dtype=gs.tc_int, device=device)

    poly6 = float(315.0 / (512.0 * math.pi))
    radius_sq = (3.0 / (32.0 * math.pi)) ** (2.0 / 3.0)
    radius_sq += (0.5 - (2.0 / 3.0) * radius_sq / (1.0 - radius_sq)) / 16.0
    threshold = float(315.0 / (512.0 * math.pi) * (1.0 - radius_sq) ** 3)
    line_peak = float(9.0 / (8.0 * math.pi))
    sheet_peak = 315.0 / 512.0
    inv_one_minus_sheet = float(1.0 / (1.0 - sheet_peak))
    inv_sheet_minus_line = float(1.0 / (sheet_peak - line_peak))

    _sync_mps(device)
    kernel_build_field_and_mark_cells(
        pts,
        blk_coords,
        blk_slots,
        dense_map,
        p_offset,
        pair_bp,
        blk_pend,
        blk_pidx,
        nbr_blk,
        lut,
        vol,
        density_fixed,
        blk_cells,
        n_density,
        n_blks,
        sx,
        sy,
        sz,
        min_x,
        min_y,
        min_z,
        poly6,
        threshold,
        line_peak,
        inv_one_minus_sheet,
        inv_sheet_minus_line,
        is_gpu=is_gpu,
        use_shared_splat=use_shared_splat,
        is_dense=is_dense,
    )
    _sync_qd_mps(device)

    # The cells are numbered by voxel, for the same reason as the blocks
    is_active = blk_cells[0].flatten() != 0
    cells_end = torch.cumsum(is_active, dim=0, dtype=gs.tc_int)
    n_cells = int(cells_end[-1].item())
    if n_cells == 0:
        return (
            torch.empty((0, 3), dtype=gs.tc_float, device=device),
            torch.empty((0, 3), dtype=gs.tc_int, device=device),
            torch.empty((0, 3), dtype=gs.tc_float, device=device),
        )

    blk_cells[1] = torch.where(is_active, cells_end - 1, -1).reshape(blk_cells[1].shape)
    cell_meta = torch.empty((n_cells, 5), dtype=gs.tc_int, device=device)
    cell_samples = torch.empty((n_cells, 9), dtype=gs.tc_float, device=device)
    cell_counts = torch.empty((2, n_cells), dtype=gs.tc_int, device=device)
    _sync_mps(device)
    kernel_fill_split_and_count(
        vol,
        nbr_blk,
        blk_cells,
        lut,
        cell_meta,
        cell_samples,
        cell_counts,
        n_blks,
        n_density,
        n_cells,
    )
    _sync_qd_mps(device)

    cq_start = torch.empty((2, n_cells + 1), dtype=gs.tc_int, device=device)
    cq_start[:, 0] = 0
    torch.cumsum(cell_counts, dim=1, dtype=gs.tc_int, out=cq_start[:, 1:])
    n_verts, n_quads = cq_start[:, n_cells].tolist()

    v_buf = torch.empty((3, n_verts, 3), dtype=gs.tc_float, device=device)
    normals_fixed = torch.zeros((n_verts, 3), dtype=gs.tc_int, device=device)
    v_aux = torch.empty((2, n_verts), dtype=gs.tc_float, device=device)
    vert_cell = torch.empty(n_verts, dtype=gs.tc_int, device=device)
    quads = torch.empty((n_quads, 5), dtype=gs.tc_int, device=device)
    cell_nbrs = torch.empty((n_cells, 27), dtype=gs.tc_int, device=device)
    faces = torch.empty((2 * n_quads, 3), dtype=gs.tc_int, device=device)
    _sync_mps(device)
    kernel_extract_smooth_triangulate(
        blk_coords,
        cell_meta,
        cell_samples,
        cq_start,
        blk_cells,
        nbr_blk,
        lut,
        nbr26_weights,
        v_buf,
        normals_fixed,
        v_aux,
        vert_cell,
        quads,
        cell_nbrs,
        faces,
        n_cells,
        n_verts,
        n_quads,
        float(radius),
        is_gpu=is_gpu,
    )
    _sync_qd_mps(device)
    return v_buf[0], faces, v_buf[1]
