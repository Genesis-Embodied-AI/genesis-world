from typing import TYPE_CHECKING

import numpy as np

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import GEOMS, GeomsInfo, GeomsState, RigidInfo
from genesis.utils.data import Data, DataKind, Size, field, is_opted_in

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity.description import SignedDistanceFieldDescription


# Geom types whose signed distance and gradient are evaluated analytically without an SDF grid
_ANALYTIC_SDF_GEOM_TYPES = (
    gs.GEOM_TYPE.SPHERE,
    gs.GEOM_TYPE.PLANE,
    gs.GEOM_TYPE.BOX,
    gs.GEOM_TYPE.CAPSULE,
    gs.GEOM_TYPE.CYLINDER,
)

# Sparse tile lookup table entries, active tiles, active tile B-spline cells, and coarse fallback cells
SDF_TILE_IDX = Size("sdf_tile_idx")
SDF_TILES = Size("sdf_tiles")
SDF_TILE_CELLS = Size("sdf_tile_cells")
SDF_COARSE_CELLS = Size("sdf_coarse_cells")


class SDFGeomInfo(Data, kind=DataKind.CONSTANT, shape=(GEOMS,)):
    """Per-geom signed distance field (SDF) metadata: frame, grid resolution, cell size, and storage offsets."""

    T_mesh_to_sdf: qd.Tensor = field((float, (4, 4)))
    sdf_res: qd.Tensor = field((int, 3))
    sdf_max: qd.Tensor = field(float)
    sdf_cell_size: qd.Tensor = field((float, 3))
    sdf_tile_idx_start: qd.Tensor = field(int)
    sdf_coarse_cell_start: qd.Tensor = field(int)


class SDFInfo(Data, kind=DataKind.CONSTANT):
    """Sparse narrow-band quadratic B-spline signed distance field (SDF) grids with a coarse far-field fallback."""

    geoms_info: SDFGeomInfo
    # Flat offset into tiles_coeff (in elements, a multiple of SDF_TILE_VOL) for each active tile, -1 outside the band
    tile_idx: qd.Tensor = field(int, shape=(SDF_TILE_IDX,))
    tiles_coeff: qd.Tensor = field(
        float,
        shape=(SDF_TILE_CELLS,),
        oversize_hint="Consider setting a larger 'sdf_cell_size', or a smaller 'sdf_max_res', in 'gs.materials.Rigid' "
        "options.",
    )
    tiles_min_coeff: qd.Tensor = field(float, shape=(SDF_TILES,))
    coarse_cells_val: qd.Tensor = field(float, shape=(SDF_COARSE_CELLS,))


class SDF:
    """Build sparse narrow-band B-spline signed distance field (SDF) grids of the rigid geoms once, at exact size.

    Geoms with analytic SDFs (sphere, plane, box, capsule, cylinder) allocate no grid storage. Mesh, ellipsoid, and
    terrain geoms of identical trimesh and SDF description share one grid (see 'Mesh.tmesh_hash').
    """

    def __init__(self, rigid_solver):
        # The grids are costly to load, so they are only built when a consumer opts SDFInfo in
        if not is_opted_in(SDFInfo):
            self.sdf_info = SDFInfo(unused=True)
            return

        geoms = rigid_solver.geoms
        n_geoms = len(geoms)
        geoms_grid_idx = np.full((n_geoms,), -1, dtype=gs.np_int)
        grids_idx_by_key: dict[tuple[str, "SignedDistanceFieldDescription"], int] = {}
        grids_desc = []
        for i_g, geom in enumerate(geoms):
            if geom.type in _ANALYTIC_SDF_GEOM_TYPES:
                continue
            sdf_desc = geom.desc.sdf
            key = (geom.mesh.tmesh_hash, sdf_desc)
            i_grid = grids_idx_by_key.setdefault(key, len(grids_desc))
            if i_grid == len(grids_desc):
                grids_desc.append(geom.desc)
            geoms_grid_idx[i_g] = i_grid

        grids_sdf = [desc.mesh.get_sdf_grid(desc.sdf) for desc in grids_desc]
        n_grids = len(grids_sdf)

        grids_n_tile_idx = np.array([len(g.tile_idx) for g in grids_sdf], dtype=gs.np_int)
        grids_n_tile_cells = np.array([len(g.tiles_coeff) for g in grids_sdf], dtype=gs.np_int)
        grids_n_tiles = np.array([len(g.tiles_min_coeff) for g in grids_sdf], dtype=gs.np_int)
        grids_n_coarse_cells = np.array([len(g.coarse_val) for g in grids_sdf], dtype=gs.np_int)
        grids_tile_idx_start = np.cumsum(grids_n_tile_idx, dtype=gs.np_int) - grids_n_tile_idx
        grids_coarse_cell_start = np.cumsum(grids_n_coarse_cells, dtype=gs.np_int) - grids_n_coarse_cells

        # Pack sparse tile grids before dense grids in tiles_coeff so every sparse tile offset i_tile_base maps
        # directly to i_tile_base // SDF_TILE_VOL in tiles_min_coeff without shifting past preceding dense grids.
        is_sparse_grid = grids_n_tile_idx > 0
        sparse_grid_indices = np.flatnonzero(is_sparse_grid)
        dense_grid_indices = np.flatnonzero(~is_sparse_grid)
        grids_tile_cell_start = np.zeros((n_grids,), dtype=gs.np_int)
        n_sparse_cells = 0
        if len(sparse_grid_indices) > 0:
            sparse_counts = grids_n_tile_cells[sparse_grid_indices]
            grids_tile_cell_start[sparse_grid_indices] = np.cumsum(sparse_counts, dtype=gs.np_int) - sparse_counts
            n_sparse_cells = int(sparse_counts.sum())
        if len(dense_grid_indices) > 0:
            dense_counts = grids_n_tile_cells[dense_grid_indices]
            grids_tile_cell_start[dense_grid_indices] = (
                n_sparse_cells + np.cumsum(dense_counts, dtype=gs.np_int) - dense_counts
            )

        n_tile_idx_total = int(grids_n_tile_idx.sum())
        n_tile_cells_total = int(grids_n_tile_cells.sum())
        n_tiles_total = int(grids_n_tiles.sum())
        n_coarse_cells_total = int(grids_n_coarse_cells.sum())

        self.sdf_info = SDFInfo(
            sizes=dict(
                geoms=n_geoms,
                sdf_tile_idx=n_tile_idx_total,
                sdf_tiles=n_tiles_total,
                sdf_tile_cells=n_tile_cells_total,
                sdf_coarse_cells=n_coarse_cells_total,
            )
        )
        if n_geoms > 0:
            geoms_T = np.broadcast_to(np.eye(4, dtype=gs.np_float), (n_geoms, 4, 4)).copy()
            geoms_res = np.zeros((n_geoms, 3), dtype=gs.np_int)
            geoms_max = np.zeros((n_geoms,), dtype=gs.np_float)
            geoms_cell_size = np.zeros((n_geoms, 3), dtype=gs.np_float)
            geoms_tile_idx_start = np.zeros((n_geoms,), dtype=gs.np_int)
            geoms_coarse_cell_start = np.zeros((n_geoms,), dtype=gs.np_int)

            has_grid_mask = geoms_grid_idx >= 0
            if has_grid_mask.any():
                grids_idx_active = geoms_grid_idx[has_grid_mask]
                grids_T = np.stack([g.T_mesh_to_sdf for g in grids_sdf], axis=0)
                grids_res = np.array([d.sdf.n_nodes for d in grids_desc], dtype=gs.np_int)
                grids_max = np.array([g.max_value for g in grids_sdf], dtype=gs.np_float)
                grids_cell_size = np.array([d.sdf.cell_size for d in grids_desc], dtype=gs.np_float)

                geoms_T[has_grid_mask] = grids_T[grids_idx_active]
                geoms_res[has_grid_mask] = grids_res[grids_idx_active]
                geoms_max[has_grid_mask] = grids_max[grids_idx_active]
                geoms_cell_size[has_grid_mask] = grids_cell_size[grids_idx_active]
                grids_tile_idx_start_encoded = np.where(
                    grids_n_tile_idx > 0, grids_tile_idx_start, -(grids_tile_cell_start + 1)
                )
                geoms_tile_idx_start[has_grid_mask] = grids_tile_idx_start_encoded[grids_idx_active]
                geoms_coarse_cell_start[has_grid_mask] = grids_coarse_cell_start[grids_idx_active]

            geoms_info = self.sdf_info.geoms_info
            geoms_info.T_mesh_to_sdf.from_numpy(geoms_T)
            geoms_info.sdf_res.from_numpy(geoms_res)
            geoms_info.sdf_max.from_numpy(geoms_max)
            geoms_info.sdf_cell_size.from_numpy(geoms_cell_size)
            geoms_info.sdf_tile_idx_start.from_numpy(geoms_tile_idx_start)
            geoms_info.sdf_coarse_cell_start.from_numpy(geoms_coarse_cell_start)

            if n_tile_idx_total > 0:
                tile_idx_all = np.concatenate(
                    [
                        np.where(g.tile_idx >= 0, g.tile_idx + offset, g.tile_idx)
                        for g, offset in zip(grids_sdf, grids_tile_cell_start)
                    ]
                ).astype(gs.np_int, copy=False)
                self.sdf_info.tile_idx.from_numpy(tile_idx_all)
            if n_tile_cells_total > 0:
                coeff_order = np.concatenate((sparse_grid_indices, dense_grid_indices))
                self.sdf_info.tiles_coeff.from_numpy(
                    np.concatenate([grids_sdf[i].tiles_coeff for i in coeff_order]).astype(gs.np_float, copy=False)
                )
            if n_tiles_total > 0:
                self.sdf_info.tiles_min_coeff.from_numpy(
                    np.concatenate([g.tiles_min_coeff for g in grids_sdf]).astype(gs.np_float, copy=False)
                )
            if n_coarse_cells_total > 0:
                self.sdf_info.coarse_cells_val.from_numpy(
                    np.concatenate([g.coarse_val for g in grids_sdf]).astype(gs.np_float, copy=False)
                )


@qd.func
def func_is_outside_sdf_grid(i_g: int, pos_sdf: qd.types.vector(3), sdf_info: SDFInfo) -> bool:
    sdf_res = sdf_info.geoms_info.sdf_res[i_g]
    # A non-finite position fails every comparison of the inside test, so it counts as outside and indexes no cell
    return not ((pos_sdf > 0).all() and (pos_sdf < sdf_res - 1).all())


@qd.func
def _func_proxy_sdf(
    i_g: int,
    pos_sdf: qd.types.vector(3),
    sdf_info: SDFInfo,
    eps: float,
    need_grad: qd.template(),
    eval_grad: bool = True,
):
    # Smooth radial proxy strictly larger than every in-grid value outside the grid bounding cube.
    # Not 1-Lipschitz across the boundary discontinuity, so callers must not use it for sphere culling.
    center = (sdf_info.geoms_info.sdf_res[i_g] - 1) * 0.5
    delta_mesh = (pos_sdf - center) * sdf_info.geoms_info.sdf_cell_size[i_g]
    sd = delta_mesh.norm() + sdf_info.geoms_info.sdf_max[i_g]
    grad_mesh = qd.Vector.zero(gs.qd_float, 3)
    if qd.static(need_grad):
        if eval_grad:
            grad_mesh = gu.qd_normalize(delta_mesh, eps)
    return sd, grad_mesh


@qd.func
def func_tile_lookup(
    i_g: int,
    pos_sdf: qd.types.vector(3),
    sdf_res: qd.types.vector(3, dtype=qd.i32),
    sdf_info: SDFInfo,
):
    """Look up the active narrow-band tile covering a grid-space position, or dense offset when stored densely."""
    # Tile layout constants match SDF_TILE_INNER=6 in genesis/utils/mesh.py
    TILE_INNER = qd.static(6)
    i_tile_base = -1
    cell = qd.Vector.zero(gs.qd_int, 3)
    tile = qd.Vector.zero(gs.qd_int, 3)
    if (sdf_res >= 3).all():
        cell = qd.math.clamp(qd.cast(qd.floor(pos_sdf + 0.5), gs.qd_int), 1, sdf_res - 2)
        i_tile_idx_start = sdf_info.geoms_info.sdf_tile_idx_start[i_g]
        if i_tile_idx_start >= 0:
            tile = cell // TILE_INNER
            tile_res = (sdf_res + TILE_INNER - 1) // TILE_INNER
            tile_strides = qd.Vector([tile_res[1] * tile_res[2], tile_res[2], 1], dt=gs.qd_int)
            i_tile_slot = i_tile_idx_start + tile.dot(tile_strides)
            i_tile_base = sdf_info.tile_idx[i_tile_slot]
    return i_tile_base, cell, tile


@qd.func
def _func_eval_bspline_patch(
    i_cell_base: int,
    stride_x: int,
    stride_y: int,
    cell: qd.types.vector(3, dtype=qd.i32),
    pos_sdf: qd.types.vector(3),
    sdf_info: SDFInfo,
    need_grad: qd.template(),
    eval_grad: bool = True,
):
    ox = pos_sdf[0] - qd.cast(cell[0], gs.qd_float)
    oy = pos_sdf[1] - qd.cast(cell[1], gs.qd_float)
    oz = pos_sdf[2] - qd.cast(cell[2], gs.qd_float)
    w0_x, w1_x, w2_x = 0.5 * (0.5 - ox) ** 2, 0.75 - ox**2, 0.5 * (0.5 + ox) ** 2
    w0_y, w1_y, w2_y = 0.5 * (0.5 - oy) ** 2, 0.75 - oy**2, 0.5 * (0.5 + oy) ** 2
    w0_z, w1_z, w2_z = 0.5 * (0.5 - oz) ** 2, 0.75 - oz**2, 0.5 * (0.5 + oz) ** 2
    dw0_z, dw1_z, dw2_z = oz - 0.5, -2.0 * oz, oz + 0.5

    sd = 0.0
    gx = 0.0
    gy = 0.0
    gz = 0.0
    for i in range(3):
        wx = w0_x if i == 0 else (w1_x if i == 1 else w2_x)
        i_x = i_cell_base + i * stride_x
        val_yz = 0.0
        gy_yz = 0.0
        gz_yz = 0.0
        for j in range(3):
            wy = w0_y if j == 0 else (w1_y if j == 1 else w2_y)
            i_xy = i_x + j * stride_y
            c0 = sdf_info.tiles_coeff[i_xy]
            c1 = sdf_info.tiles_coeff[i_xy + 1]
            c2 = sdf_info.tiles_coeff[i_xy + 2]
            val_z = w0_z * c0 + w1_z * c1 + w2_z * c2
            val_yz = val_yz + wy * val_z
            if qd.static(need_grad):
                if eval_grad:
                    dwy = (oy - 0.5) if j == 0 else (-2.0 * oy if j == 1 else (oy + 0.5))
                    gy_yz = gy_yz + dwy * val_z
                    gz_yz = gz_yz + wy * (dw0_z * c0 + dw1_z * c1 + dw2_z * c2)
        sd = sd + wx * val_yz
        if qd.static(need_grad):
            if eval_grad:
                dwx = (ox - 0.5) if i == 0 else (-2.0 * ox if i == 1 else (ox + 0.5))
                gx = gx + dwx * val_yz
                gy = gy + wx * gy_yz
                gz = gz + wx * gz_yz

    grad_sdf = qd.Vector.zero(gs.qd_float, 3)
    if qd.static(need_grad):
        if eval_grad:
            grad_sdf = qd.Vector([gx, gy, gz], dt=gs.qd_float)
    return sd, grad_sdf


@qd.func
def _func_eval_true_sdf_impl(
    i_g: int,
    pos_sdf: qd.types.vector(3),
    sdf_info: SDFInfo,
    need_grad: qd.template(),
    eval_grad: bool = True,
):
    TILE_INNER = qd.static(6)
    TILE_SIZE = qd.static(8)
    TILE_STRIDE_X = qd.static(TILE_SIZE**2)
    sdf_res = sdf_info.geoms_info.sdf_res[i_g]
    cell_size = sdf_info.geoms_info.sdf_cell_size[i_g]
    i_tile_idx_start = sdf_info.geoms_info.sdf_tile_idx_start[i_g]
    is_bspline = False
    i_cell_base = 0
    stride_x = TILE_STRIDE_X
    stride_y = TILE_SIZE
    cell = qd.Vector.zero(gs.qd_int, 3)

    if i_tile_idx_start < 0:
        cell = qd.math.clamp(qd.cast(qd.floor(pos_sdf + 0.5), gs.qd_int), 1, sdf_res - 2)
        stride_y = sdf_res[2]
        stride_x = sdf_res[1] * stride_y
        i_cell_base = (-i_tile_idx_start - 1) + (cell[0] - 1) * stride_x + (cell[1] - 1) * stride_y + (cell[2] - 1)
        is_bspline = True
    else:
        i_tile_base, cell, tile = func_tile_lookup(i_g, pos_sdf, sdf_res, sdf_info)
        if i_tile_base >= 0:
            i_cell_base = (
                i_tile_base
                + (cell[0] - TILE_INNER * tile[0]) * TILE_STRIDE_X
                + (cell[1] - TILE_INNER * tile[1]) * TILE_SIZE
                + (cell[2] - TILE_INNER * tile[2])
            )
            is_bspline = True

    sd = 0.0
    grad_mesh = qd.Vector.zero(gs.qd_float, 3)
    if is_bspline:
        sd, grad_sdf = _func_eval_bspline_patch(
            i_cell_base,
            stride_x,
            stride_y,
            cell,
            pos_sdf,
            sdf_info,
            need_grad=need_grad,
            eval_grad=eval_grad,
        )
        if qd.static(need_grad):
            if eval_grad:
                grad_mesh = grad_sdf / cell_size
    else:
        sd, grad_mesh = _func_eval_coarse_grid(
            i_g, pos_sdf, sdf_res, cell_size, sdf_info, need_grad=need_grad, eval_grad=eval_grad
        )
    return sd, grad_mesh


@qd.func
def _func_eval_coarse_grid(
    i_g: int,
    pos_sdf: qd.types.vector(3),
    sdf_res: qd.types.vector(3, dtype=qd.i32),
    cell_size: qd.types.vector(3),
    sdf_info: SDFInfo,
    need_grad: qd.template(),
    eval_grad: bool = True,
):
    # Matches SDF_COARSE_STRIDE=4 in genesis/utils/mesh.py
    COARSE_STRIDE = qd.static(4)
    coarse_res = qd.max(2, (sdf_res - 1) // COARSE_STRIDE + 1)
    scale_coarse = qd.cast(coarse_res - 1, gs.qd_float) / qd.cast(sdf_res - 1, gs.qd_float)
    pos_coarse = pos_sdf * scale_coarse
    base = qd.math.clamp(qd.floor(pos_coarse, gs.qd_int), 0, coarse_res - 2)
    i_coarse_start = sdf_info.geoms_info.sdf_coarse_cell_start[i_g]
    strides = qd.Vector([coarse_res[1] * coarse_res[2], coarse_res[2], 1], dt=gs.qd_int)
    inv_step = scale_coarse / cell_size

    sd = 0.0
    grad_mesh = qd.Vector.zero(gs.qd_float, 3)
    for i_corner in range(8):
        offset = qd.Vector([i_corner // 4, (i_corner // 2) % 2, i_corner % 2], dt=gs.qd_int)
        pos_cell = base + offset
        w_xyz = 1.0 - qd.abs(pos_coarse - pos_cell)
        i_cell = i_coarse_start + pos_cell.dot(strides)
        val = sdf_info.coarse_cells_val[i_cell]
        sd = sd + w_xyz[0] * w_xyz[1] * w_xyz[2] * val
        if qd.static(need_grad):
            if eval_grad:
                grad_mesh = grad_mesh + (2 * offset - 1) * qd.Vector(
                    [w_xyz[1] * w_xyz[2], w_xyz[0] * w_xyz[2], w_xyz[0] * w_xyz[1]], dt=gs.qd_float
                ) * (val * inv_step)
    return sd, grad_mesh


@qd.func
def func_sdf_coarse_cull(i_g: int, pos_sdf: qd.types.vector(3), sdf_info: SDFInfo) -> float:
    """Return a conservative lower bound on the Euclidean signed distance from the coarse grid."""
    # Matches SDF_COARSE_STRIDE=4 in genesis/utils/mesh.py
    COARSE_STRIDE = qd.static(4)
    sdf_res = sdf_info.geoms_info.sdf_res[i_g]
    coarse_res = qd.max(2, (sdf_res - 1) // COARSE_STRIDE + 1)
    cell_size = sdf_info.geoms_info.sdf_cell_size[i_g]
    scale_coarse = qd.cast(coarse_res - 1, gs.qd_float) / qd.cast(sdf_res - 1, gs.qd_float)
    pos_coarse = qd.math.clamp(qd.cast(qd.floor(pos_sdf * scale_coarse + 0.5), gs.qd_int), 0, coarse_res - 1)
    strides = qd.Vector([coarse_res[1] * coarse_res[2], coarse_res[2], 1], dt=gs.qd_int)
    i_cell = sdf_info.geoms_info.sdf_coarse_cell_start[i_g] + pos_coarse.dot(strides)
    sd_coarse = sdf_info.coarse_cells_val[i_cell]
    # Each coarse node is a trilinear sample within one fine voxel (Jensen bound <= 0.5 * ||cell_size||), and pos_sdf
    # lies within half a coarse diagonal of the nearest coarse node; 1-Lipschitzness of the Euclidean SDF guarantees
    # sd(pos_sdf) >= sd_coarse - 0.5 * ||coarse_step|| - 0.5 * ||cell_size||.
    return sd_coarse - 0.5 * (cell_size / scale_coarse).norm() - 0.5 * cell_size.norm()


@qd.func
def func_sdf_fast_lower_bound(i_g: int, pos_sdf: qd.types.vector(3), sdf_info: SDFInfo) -> float:
    """Return a conservative lower bound on the signed distance inside the grid."""
    TILE_VOL = qd.static(512)
    sdf_res = sdf_info.geoms_info.sdf_res[i_g]
    i_tile_base, _, _ = func_tile_lookup(i_g, pos_sdf, sdf_res, sdf_info)
    lower_bound = 0.0
    if i_tile_base >= 0:
        # Non-negative B-spline basis weights summing to 1 guarantee every evaluation in the tile >= min tile coeff
        i_tile = i_tile_base // TILE_VOL
        lower_bound = sdf_info.tiles_min_coeff[i_tile]
    else:
        lower_bound = func_sdf_coarse_cull(i_g, pos_sdf, sdf_info)
    return lower_bound


@qd.func
def func_true_sdf(i_g: int, pos_sdf: qd.types.vector(3), sdf_info: SDFInfo) -> float:
    """Evaluate signed distance inside the grid from the B-spline grid or coarse fallback grid."""
    sd, _ = _func_eval_true_sdf_impl(i_g, pos_sdf, sdf_info, need_grad=False)
    return sd


@qd.func
def func_true_sdf_and_grad(i_g: int, pos_sdf: qd.types.vector(3), sdf_info: SDFInfo):
    """Evaluate signed distance and its conservative mesh-frame gradient inside the SDF grid."""
    return _func_eval_true_sdf_impl(i_g, pos_sdf, sdf_info, need_grad=True)


@qd.func
def func_true_sdf_if_negative_precomp(
    i_g: int,
    i_tile_idx_start: int,
    pos_sdf: qd.types.vector(3),
    sdf_info: SDFInfo,
    need_grad: qd.template(),
):
    """Evaluate signed distance (and optional gradient) when strictly negative using pre-hoisted tile start."""
    TILE_INNER = qd.static(6)
    TILE_SIZE = qd.static(8)
    TILE_STRIDE_X = qd.static(TILE_SIZE**2)
    TILE_VOL = qd.static(512)
    sdf_res = sdf_info.geoms_info.sdf_res[i_g]
    is_hit = False
    sd = 0.0
    grad_mesh = qd.Vector.zero(gs.qd_float, 3)

    is_bspline = False
    i_cell_base = 0
    stride_x = TILE_STRIDE_X
    stride_y = TILE_SIZE
    cell = qd.Vector.zero(gs.qd_int, 3)
    i_tile_base = -1

    if i_tile_idx_start < 0:
        cell = qd.math.clamp(qd.cast(qd.floor(pos_sdf + 0.5), gs.qd_int), 1, sdf_res - 2)
        stride_y = sdf_res[2]
        stride_x = sdf_res[1] * stride_y
        i_cell_base = (-i_tile_idx_start - 1) + (cell[0] - 1) * stride_x + (cell[1] - 1) * stride_y + (cell[2] - 1)
        is_bspline = True
    elif (sdf_res >= 3).all():
        cell = qd.math.clamp(qd.cast(qd.floor(pos_sdf + 0.5), gs.qd_int), 1, sdf_res - 2)
        tile = cell // TILE_INNER
        tile_res = (sdf_res + TILE_INNER - 1) // TILE_INNER
        tile_strides = qd.Vector([tile_res[1] * tile_res[2], tile_res[2], 1], dt=gs.qd_int)
        i_tile_base = sdf_info.tile_idx[i_tile_idx_start + tile.dot(tile_strides)]
        if i_tile_base >= 0:
            i_tile = i_tile_base // TILE_VOL
            if sdf_info.tiles_min_coeff[i_tile] < 0.0:
                i_cell_base = (
                    i_tile_base
                    + (cell[0] - TILE_INNER * tile[0]) * TILE_STRIDE_X
                    + (cell[1] - TILE_INNER * tile[1]) * TILE_SIZE
                    + (cell[2] - TILE_INNER * tile[2])
                )
                is_bspline = True

    if is_bspline:
        sd, grad_sdf = _func_eval_bspline_patch(
            i_cell_base,
            stride_x,
            stride_y,
            cell,
            pos_sdf,
            sdf_info,
            need_grad=need_grad,
        )
        if sd < 0.0:
            is_hit = True
            if qd.static(need_grad):
                grad_mesh = grad_sdf / sdf_info.geoms_info.sdf_cell_size[i_g]
    elif i_tile_idx_start >= 0 and i_tile_base == -2:
        sd, grad_mesh = _func_eval_coarse_grid(
            i_g, pos_sdf, sdf_res, sdf_info.geoms_info.sdf_cell_size[i_g], sdf_info, need_grad=need_grad
        )
        is_hit = sd < 0.0

    return is_hit, sd, grad_mesh


@qd.func
def func_box_sdf_and_grad(
    pos_mesh: qd.types.vector(3),
    box_half_ext: qd.types.vector(3),
    eps: float,
    need_grad: qd.template(),
    eval_grad: bool = True,
):
    """Evaluate signed distance and outward gradient of an axis-aligned box in its local frame."""
    box_dist = qd.abs(pos_mesh) - box_half_ext
    box_pos = qd.max(box_dist, 0.0)
    # Guard sqrt(0) so autodiff never differentiates through an interior zero norm while preserving NaN
    out_len_sq = box_pos.norm_sqr()
    out_len = gs.qd_float(0.0) if out_len_sq == 0.0 else qd.sqrt(out_len_sq)
    sd = out_len + qd.min(box_dist.max(), 0.0)
    grad_mesh = qd.Vector.zero(gs.qd_float, 3)
    if qd.static(need_grad):
        if eval_grad:
            sign_xyz = qd.select(pos_mesh >= 0.0, 1.0, -1.0)
            if out_len > eps:
                grad_mesh = sign_xyz * (box_pos / out_len)
            elif box_dist[0] >= box_dist[1] and box_dist[0] >= box_dist[2]:
                grad_mesh = qd.Vector([sign_xyz[0], 0.0, 0.0], dt=gs.qd_float)
            elif box_dist[1] >= box_dist[2]:
                grad_mesh = qd.Vector([0.0, sign_xyz[1], 0.0], dt=gs.qd_float)
            else:
                grad_mesh = qd.Vector([0.0, 0.0, sign_xyz[2]], dt=gs.qd_float)
    return sd, grad_mesh


@qd.func
def func_mesh_to_sdf(i_g: int, pos_mesh: qd.types.vector(3), sdf_info: SDFInfo) -> qd.types.vector(3):
    """Transform a mesh-frame point to SDF grid coordinates using the diagonal T_mesh_to_sdf matrix."""
    T_sdf = sdf_info.geoms_info.T_mesh_to_sdf[i_g]
    return qd.Vector(
        [
            pos_mesh[0] * T_sdf[0, 0] + T_sdf[0, 3],
            pos_mesh[1] * T_sdf[1, 1] + T_sdf[1, 3],
            pos_mesh[2] * T_sdf[2, 2] + T_sdf[2, 3],
        ],
        dt=gs.qd_float,
    )


@qd.func
def func_sdf_box_or_mesh_local(
    i_g: int,
    pos_mesh: qd.types.vector(3),
    geoms_info: GeomsInfo,
    sdf_info: SDFInfo,
    eps: float,
    need_grad: qd.template(),
    eval_grad: bool = True,
):
    """Evaluate signed distance (and optional gradient) for a box or grid-backed mesh geometry."""
    sd = 0.0
    grad_mesh = qd.Vector.zero(gs.qd_float, 3)
    if geoms_info.type[i_g] == gs.GEOM_TYPE.BOX:
        sd, grad_mesh = func_box_sdf_and_grad(
            pos_mesh, 0.5 * geoms_info.data[i_g][:3], eps, need_grad=need_grad, eval_grad=eval_grad
        )
    else:
        pos_sdf = func_mesh_to_sdf(i_g, pos_mesh, sdf_info)
        if func_is_outside_sdf_grid(i_g, pos_sdf, sdf_info):
            sd, grad_mesh = _func_proxy_sdf(i_g, pos_sdf, sdf_info, eps, need_grad=need_grad, eval_grad=eval_grad)
        else:
            sd, grad_mesh = _func_eval_true_sdf_impl(i_g, pos_sdf, sdf_info, need_grad=need_grad, eval_grad=eval_grad)
    return sd, grad_mesh


@qd.func
def _func_sdf_local(
    i_g: int,
    pos_mesh: qd.types.vector(3),
    geoms_info: GeomsInfo,
    sdf_info: SDFInfo,
    eps: float,
    need_grad: qd.template(),
    eval_grad: bool = True,
):
    sd = 0.0
    grad_mesh = qd.Vector.zero(gs.qd_float, 3)
    geom_type = geoms_info.type[i_g]

    if geom_type == gs.GEOM_TYPE.SPHERE:
        sd = pos_mesh.norm() - geoms_info.data[i_g][0]
        if qd.static(need_grad):
            if eval_grad:
                grad_mesh = gu.qd_normalize(pos_mesh, eps)
    elif geom_type == gs.GEOM_TYPE.PLANE:
        plane_normal = geoms_info.data[i_g][:3]
        sd = pos_mesh.dot(plane_normal)
        if qd.static(need_grad):
            if eval_grad:
                grad_mesh = plane_normal
    elif geom_type == gs.GEOM_TYPE.CAPSULE:
        geom_data = geoms_info.data[i_g]
        half_len = 0.5 * geom_data[1]
        offset = pos_mesh - qd.Vector([0.0, 0.0, qd.math.clamp(pos_mesh[2], -half_len, half_len)], dt=gs.qd_float)
        sd = offset.norm() - geom_data[0]
        if qd.static(need_grad):
            if eval_grad:
                grad_mesh = gu.qd_normalize(offset, eps)
    elif geom_type == gs.GEOM_TYPE.CYLINDER:
        geom_data = geoms_info.data[i_g]
        # Guard sqrt(0) on the cylinder axis and interior so autodiff never emits NaN while preserving NaN inputs
        r_xy_sq = pos_mesh[:2].norm_sqr()
        r_xy = gs.qd_float(0.0) if r_xy_sq == 0.0 else qd.sqrt(r_xy_sq)
        d_rc = qd.Vector([r_xy - geom_data[0], qd.abs(pos_mesh[2]) - 0.5 * geom_data[1]], dt=gs.qd_float)
        d_pos = qd.max(d_rc, 0.0)
        out_len_sq = d_pos.norm_sqr()
        out_len = gs.qd_float(0.0) if out_len_sq == 0.0 else qd.sqrt(out_len_sq)
        sd = out_len + qd.min(d_rc.max(), 0.0)
        if qd.static(need_grad):
            if eval_grad:
                sign_z = 1.0 if pos_mesh[2] >= 0.0 else -1.0
                r_hat = pos_mesh[:2] / r_xy if r_xy > eps else qd.Vector([1.0, 0.0], dt=gs.qd_float)
                if out_len > eps:
                    grad_mesh = (
                        qd.Vector([r_hat[0] * d_pos[0], r_hat[1] * d_pos[0], sign_z * d_pos[1]], dt=gs.qd_float)
                        / out_len
                    )
                elif d_rc[0] >= d_rc[1]:
                    grad_mesh = qd.Vector([r_hat[0], r_hat[1], 0.0], dt=gs.qd_float)
                else:
                    grad_mesh = qd.Vector([0.0, 0.0, sign_z], dt=gs.qd_float)
    else:
        sd, grad_mesh = func_sdf_box_or_mesh_local(
            i_g, pos_mesh, geoms_info, sdf_info, eps, need_grad=need_grad, eval_grad=eval_grad
        )

    return sd, grad_mesh


@qd.func
def func_sdf_val_local(
    i_g: int,
    pos_mesh: qd.types.vector(3),
    geoms_info: GeomsInfo,
    sdf_info: SDFInfo,
) -> float:
    """Evaluate signed distance at a point in the local frame of a geometry."""
    sd, _ = _func_sdf_local(i_g, pos_mesh, geoms_info, sdf_info, eps=0.0, need_grad=False)
    return sd


@qd.func
def func_sdf_and_grad_local(
    i_g: int,
    pos_mesh: qd.types.vector(3),
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    eval_grad: bool = True,
):
    """Evaluate signed distance and its conservative mesh-frame gradient in the local frame of a geometry."""
    return _func_sdf_local(
        i_g, pos_mesh, geoms_info, sdf_info, rigid_info.EPS[None], need_grad=True, eval_grad=eval_grad
    )


@qd.func
def func_world(
    i_g: int,
    i_b: int,
    pos_world: qd.types.vector(3),
    geoms_state: GeomsState,
    geoms_info: GeomsInfo,
    sdf_info: SDFInfo,
) -> float:
    """Evaluate signed distance at a world-frame position against a geometry."""
    return func_world_local(i_g, pos_world, geoms_state.pos[i_g, i_b], geoms_state.quat[i_g, i_b], geoms_info, sdf_info)


@qd.func
def func_world_local(
    i_g: int,
    pos_world: qd.types.vector(3),
    geom_pos: qd.types.vector(3),
    geom_quat: qd.types.vector(4),
    geoms_info: GeomsInfo,
    sdf_info: SDFInfo,
) -> float:
    """Evaluate signed distance at a world-frame position using an explicit geometry pose."""
    pos_mesh = gu.qd_inv_transform_by_trans_quat(pos_world, geom_pos, geom_quat)
    return func_sdf_val_local(i_g, pos_mesh, geoms_info, sdf_info)


@qd.func
def func_normal_world(
    i_g: int,
    i_b: int,
    pos_world: qd.types.vector(3),
    geoms_state: GeomsState,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
):
    """Evaluate the unit outward normal of the signed distance field of a geometry at a world-frame position."""
    return func_normal_world_local(
        i_g,
        pos_world,
        geoms_state.pos[i_g, i_b],
        geoms_state.quat[i_g, i_b],
        geoms_info,
        rigid_info,
        sdf_info,
    )


@qd.func
def func_normal_world_local(
    i_g: int,
    pos_world: qd.types.vector(3),
    geom_pos: qd.types.vector(3),
    geom_quat: qd.types.vector(4),
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
):
    """Evaluate the unit outward normal of geom i_g's signed distance field using an explicit geometry pose."""
    pos_mesh = gu.qd_inv_transform_by_trans_quat(pos_world, geom_pos, geom_quat)
    _, grad_mesh = func_sdf_and_grad_local(i_g, pos_mesh, geoms_info, rigid_info, sdf_info)
    return gu.qd_normalize(gu.qd_transform_by_quat(grad_mesh, geom_quat), rigid_info.EPS[None])
