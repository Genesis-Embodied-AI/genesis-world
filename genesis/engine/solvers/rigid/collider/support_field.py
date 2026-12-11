import math
from typing import TYPE_CHECKING

import numpy as np

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import GEOMS, DynInfo
from genesis.utils.data import Data, DataKind, Size, field, is_opted_in
from .data import ColliderState


if TYPE_CHECKING:
    from genesis.engine.solvers.rigid.rigid_solver import RigidSolver


# The cells of the support tables and their candidate vertices (see SupportFieldInfo)
SUPPORT_CELLS = Size("support_cells")
SUPPORT_CANDIDATES = Size("support_candidates")


class SupportFieldInfo(Data, kind=DataKind.CONSTANT):
    """
    The support tables of the geoms, listing the vertices supporting the directions of each cell (see SupportField).
    """

    # First cell of the table of each geom, the geoms of one trimesh sharing one table
    support_cell_start: qd.Tensor = field(int, shape=(GEOMS,))
    # First extra candidate of each cell, past those of its record, its extras ending where those of the next start
    support_list_start: qd.Tensor = field(int, shape=(SUPPORT_CELLS + 1,))
    # Mesh-frame position and index of each candidate vertex, among the vertices of its geom: the record of every cell
    # at twice the index of the cell, holding the first two candidates of the cell (a single candidate twice), then the
    # extra candidates of all cells
    support_v: qd.Tensor = field((float, 3), shape=(SUPPORT_CANDIDATES,))
    support_verts_idx: qd.Tensor = field(int, shape=(SUPPORT_CANDIDATES,))
    support_res: qd.Tensor = field(int, shape=())


class SupportField:
    """
    Support table of the geoms: for every cell of a grid of directions, the vertices supporting a direction of the cell.

    A lookup scans the list of the cell its direction falls in, which makes it exact up to the angle error of the
    binning in single precision (see _func_direction_cell). The normal cone of a vertex (the directions it supports)
    meets a cell only by holding one of its corners, by holding the normal of one of its faces inside the cell, or by
    crossing the cell with one of its edges, which are the arcs between the normals of two adjacent hull faces. A cell
    therefore lists the supports of its four corners, the vertices of the hull faces whose normal it holds, and the two
    vertices of every hull edge whose arc crosses it.

    The grid is made of two spherical charts, each one answering for the band of directions 45 to 135 degrees off its
    own poles (see _func_direction_cell), so only the cells of that band are stored.

    The first two candidates of every cell are stored in a record at the index of the cell, and the others in a list
    apart. Most cells have at most two candidates, whose reads then issue at once, ahead of the read of the start of
    their list. A lookup runs on the critical path of collision detection, where that wait costs more than the reads.
    """

    def __init__(self, rigid_solver: "RigidSolver") -> None:
        """Build the support tables of the geoms into the support field info, for a scene opting it in."""
        self.solver = rigid_solver
        # The table is exact at any resolution, which only trades its memory against the length of the lists of its
        # cells. A multiple of four makes the band of rows of each chart span 45 to 135 degrees off its poles exactly.
        self._support_res = 120
        # A scene no consumer opts the support field in for holds placeholders the kernels never read
        if not is_opted_in(SupportFieldInfo):
            self.support_field_info = SupportFieldInfo(unused=True)
            return

        band_rows = self._support_res // 2
        n_geom_cells = 2 * self._support_res * band_rows

        # The table of a geom depends on its trimesh alone, so the geoms of one trimesh share one table (see
        # 'Mesh.tmesh_hash'), as the instances of an asset do.
        geoms_table_idx = np.zeros((self.solver.n_geoms,), dtype=gs.np_int)
        tables_idx_by_hash: dict[str, int] = {}
        tables_geom = []
        for geom in self.solver.geoms:
            # The support of a terrain is read off the prism built from its height field, so its table would never be
            # read. Its vertex count (one per height field sample) would make it the costliest table to build.
            if geom.type == gs.GEOM_TYPE.TERRAIN:
                continue
            table_idx = tables_idx_by_hash.setdefault(geom.mesh.tmesh_hash, len(tables_geom))
            if table_idx == len(tables_geom):
                tables_geom.append(geom)
            geoms_table_idx[geom.idx] = table_idx
        n_support_cells = n_geom_cells * len(tables_geom)
        tables = [table_geom.mesh.get_support_table(self._support_res) for table_geom in tables_geom]
        n_extras = sum([len(table_extras_verts_idx) for _, table_extras_verts_idx, _ in tables])
        self.support_field_info = SupportFieldInfo(
            sizes=dict(
                geoms=self.solver.n_geoms,
                support_cells=n_support_cells,
                support_candidates=2 * n_support_cells + n_extras,
            ),
            values=dict(support_res=self._support_res),
        )

        # The records of the cells and the extra candidate counts are written in place, and the extra candidates
        # of every cell start past the records of all cells, in cell order
        records_verts_idx = np.empty((n_support_cells, 2), dtype=gs.np_int)
        support_list_start = np.empty((n_support_cells + 1,), dtype=gs.np_int)
        for table_idx, (slots_verts_idx, _, cells_n_extras) in enumerate(tables):
            cell_start = table_idx * n_geom_cells
            records_verts_idx[cell_start : cell_start + n_geom_cells] = slots_verts_idx
            support_list_start[cell_start + 1 : cell_start + n_geom_cells + 1] = cells_n_extras
        support_list_start[0] = 2 * n_support_cells
        np.cumsum(support_list_start, out=support_list_start)
        _kernel_init_support(
            n_geom_cells * geoms_table_idx,
            support_list_start,
            np.array([table_geom.vert_start for table_geom in tables_geom], dtype=gs.np_int),
            records_verts_idx,
            np.concatenate(
                [np.zeros((0,), dtype=gs.np_int), *[table_extras_verts_idx for _, table_extras_verts_idx, _ in tables]],
                dtype=gs.np_int,
            ),
            self.solver.dyn_info,
            self.support_field_info,
            self.solver.rigid_config,
            n_geom_cells,
        )


@qd.kernel(fastcache=True)
def _kernel_init_support(
    support_cell_start: qd.types.ndarray(),
    support_list_start: qd.types.ndarray(),
    tables_vert_start: qd.types.ndarray(),
    records_verts_idx: qd.types.ndarray(),
    extras_verts_idx: qd.types.ndarray(),
    dyn_info: DynInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    n_geom_cells: int,
):
    """Fill the support table from the vertex indices of its records and extra candidates, along with their positions.

    The records of the cells come first, two per cell, then the extra candidates of all cells (see SupportFieldInfo).
    Every table spans 'n_geom_cells' cells. Its vertex indices are local to its geoms, which all have the same
    vertices, so their positions are read from the first of them, which starts at 'tables_vert_start'.
    """
    n_records = records_verts_idx.shape[0]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_g in range(support_cell_start.shape[0]):
        support_field_info.support_cell_start[i_g] = support_cell_start[i_g]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_cell in range(support_list_start.shape[0]):
        support_field_info.support_list_start[i_cell] = support_list_start[i_cell]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_cell in range(n_records):
        i_v_start = tables_vert_start[i_cell // n_geom_cells]
        for i in qd.static(range(2)):
            i_v_ = records_verts_idx[i_cell, i]
            support_field_info.support_verts_idx[2 * i_cell + i] = i_v_
            support_field_info.support_v[2 * i_cell + i] = dyn_info.verts.init_pos[i_v_start + i_v_]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_table in range(tables_vert_start.shape[0]):
        i_v_start = tables_vert_start[i_table]
        i_cand_start = support_list_start[i_table * n_geom_cells]
        i_cand_end = support_list_start[(i_table + 1) * n_geom_cells]
        for i_cand in range(i_cand_start, i_cand_end):
            i_v_ = extras_verts_idx[i_cand - 2 * n_records]
            support_field_info.support_verts_idx[i_cand] = i_v_
            support_field_info.support_v[i_cand] = dyn_info.verts.init_pos[i_v_start + i_v_]


@qd.func
def _func_support_world(
    i_g: int,
    d: qd.types.vector(3),
    pos: qd.types.vector(3),
    quat: qd.types.vector(4),
    dyn_info: DynInfo,
    support_field_info: SupportFieldInfo,
    scan_all: qd.template() = False,
):
    """Support position for a world direction.

    The vertex comes from the precomputed support table, or from an exhaustive scan of the mesh vertices when
    'scan_all' is set. The scan is exact and returns the first of tied vertices at a cost linear in the vertex count,
    while the table is exact up to the angle error of its binning in single precision (see _func_direction_cell) and
    returns any of them.
    """
    v = qd.Vector.zero(gs.qd_float, 3)
    v_local = qd.Vector.zero(gs.qd_float, 3)
    i_v = 0
    if qd.static(scan_all):
        d_mesh = gu.qd_transform_by_quat(d, gu.qd_inv_quat(quat))
        v_local, i_v = _func_support_mesh_exhaustive(i_g, d_mesh, dyn_info)
        v = gu.qd_transform_by_trans_quat(v_local, pos, quat)
    else:
        d_mesh = gu.qd_transform_by_quat_fast(d, gu.qd_inv_quat(quat))
        v_local, i_v = _func_support_mesh(i_g, d_mesh, dyn_info, support_field_info)
        v = gu.qd_transform_by_trans_quat_fast(v_local, pos, quat)
    return v, v_local, i_v


@qd.func
def _func_direction_cell(i_g: int, d_mesh: qd.types.vector(3), support_field_info: SupportFieldInfo):
    """
    Cell of the support table of a geom that a mesh-frame direction falls in.

    The chart whose polar axis the direction is least aligned with answers, which leaves it at least 45 degrees off
    that chart's poles since the smaller of the two alignments never exceeds one over root two. The azimuth is then
    always well conditioned, so a direction along one of the geom's own axes - the normal of a face resting flat,
    whose support vertices tie - is resolved by a chart that has no degeneracy there, and a geom and any rotated copy
    of it pick the same vertex.
    """
    # Band of cells of each chart: see SupportField
    support_res = support_field_info.support_res[None]
    band_start, band_rows = support_res // 4, support_res // 2

    i_chart = gs.qd_int(0)
    d_chart = d_mesh
    if qd.abs(d_mesh[2]) > qd.abs(d_mesh[1]):
        # The first chart's poles sit on +/- z, so a direction closer to them is handed to the second chart, whose
        # own coordinates see it a quarter turn away (see CHARTS_ROT in genesis/engine/mesh.py).
        i_chart = 1
        d_chart = qd.Vector([d_mesh[0], -d_mesh[2], d_mesh[1]], dt=gs.qd_float)

    # Azimuth theta in [-pi, pi] and polar angle phi in [0, pi]. In single precision, polynomials spare the libm calls.
    # A direction within their error of a cell boundary may then fall in the neighbouring cell, whose best candidate
    # falls short of the support by that error times the extent of the geom, which stays near the rounding of the dtype
    # in single precision alone.
    theta = 0.0
    phi = 0.0
    if qd.static(qd.lang.impl.get_runtime().default_fp == qd.f32):
        theta = gu.qd_atan2_fast(d_chart[1], d_chart[0])
        phi = gu.qd_acos_fast(d_chart[2])
    else:
        theta = qd.atan2(d_chart[1], d_chart[0])
        phi = qd.acos(d_chart[2])
    # The azimuth wraps around once at most, past either end of [-pi, pi]: the arctangent of a direction along -x whose
    # second component is a vanishing negative rounds below -pi on some backends
    i_theta = gs.qd_int(qd.math.floor((theta + math.pi) / math.pi / 2 * support_res))
    if i_theta >= support_res:
        i_theta = i_theta - support_res
    elif i_theta < 0:
        i_theta = i_theta + support_res
    i_phi = gs.qd_int(qd.math.clamp(qd.math.floor(phi / math.pi * support_res) - band_start, 0, band_rows - 1))
    return support_field_info.support_cell_start[i_g] + (i_chart * support_res + i_theta) * band_rows + i_phi


@qd.func
def _func_support_mesh(i_g: int, d_mesh: qd.types.vector(3), dyn_info: DynInfo, support_field_info: SupportFieldInfo):
    """Support vertex of a mesh-frame direction, the best of the candidates listed by the cell it falls in."""
    i_v_start = dyn_info.geoms.vert_start[i_g]
    i_cell = _func_direction_cell(i_g, d_mesh, support_field_info)
    # Record of the cell (see SupportField)
    v = support_field_info.support_v[2 * i_cell]
    i_v_ = support_field_info.support_verts_idx[2 * i_cell]
    pos = support_field_info.support_v[2 * i_cell + 1]
    dot_max = v.dot(d_mesh)
    dot = pos.dot(d_mesh)
    if dot > dot_max:
        v = pos
        dot_max = dot
        i_v_ = support_field_info.support_verts_idx[2 * i_cell + 1]
    # The other candidates are read four at a time, so that the reads of a chunk issue together. The index is clamped to
    # the end of the list, which repeats its last candidate, unable to win twice.
    i_cand_start = support_field_info.support_list_start[i_cell]
    i_cand_end = support_field_info.support_list_start[i_cell + 1]
    for i_chunk_ in range((i_cand_end - i_cand_start + 3) // 4):
        for i in qd.static(range(4)):
            i_cand = qd.min(i_cand_start + 4 * i_chunk_ + i, i_cand_end - 1)
            pos = support_field_info.support_v[i_cand]
            dot = pos.dot(d_mesh)
            if dot > dot_max:
                v = pos
                dot_max = dot
                i_v_ = support_field_info.support_verts_idx[i_cand]

    # The table numbers the vertices of its geom from zero (see SupportFieldInfo)
    return v, i_v_start + i_v_


@qd.func
def _func_support_mesh_exhaustive(i_g: int, d_mesh: qd.types.vector(3), dyn_info: DynInfo):
    """Support vertex by exhaustive scan in the mesh frame, the first maximum winning, like the scan the reference
    engine's fallback collision pipeline runs below its hill-climb threshold."""
    dot_max = gs.qd_float(-1e20)
    i_v_max = dyn_info.geoms.vert_start[i_g]
    for i_v in range(dyn_info.geoms.vert_start[i_g], dyn_info.geoms.vert_end[i_g]):
        dot = d_mesh.dot(dyn_info.verts.init_pos[i_v])
        if dot > dot_max:
            dot_max = dot
            i_v_max = i_v
    return dyn_info.verts.init_pos[i_v_max], i_v_max


@qd.func
def _func_support_sphere(
    i_g: int, d: qd.types.vector(3), pos: qd.types.vector(3), quat: qd.types.vector(4), dyn_info: DynInfo, shrink: bool
):
    sphere_center = pos
    sphere_radius = dyn_info.geoms.data[i_g][0]

    # Shrink the sphere to a point
    v = sphere_center
    v_local = qd.Vector.zero(gs.qd_float, 3)
    i_v = -1
    if not shrink:
        v += d * sphere_radius

        # Local position of the support point
        d_local = gu.qd_inv_transform_by_quat(d, quat)
        v_local = d_local * sphere_radius

    return v, v_local, i_v


@qd.func
def _func_support_ellipsoid(
    i_g: int, d: qd.types.vector(3), pos: qd.types.vector(3), quat: qd.types.vector(4), dyn_info: DynInfo
):
    radius_x = dyn_info.geoms.data[i_g][0]
    radius_y = dyn_info.geoms.data[i_g][1]
    radius_z = dyn_info.geoms.data[i_g][2]

    # Transform direction to ellipsoid local frame
    d_local = gu.qd_inv_transform_by_quat(d, quat)

    # Support point in local frame: diag(radius^2) * d_local / |diag(radius) * d_local|
    x = radius_x * radius_x * d_local[0]
    y = radius_y * radius_y * d_local[1]
    z = radius_z * radius_z * d_local[2]
    norm = qd.sqrt(
        radius_x * radius_x * d_local[0] ** 2
        + radius_y * radius_y * d_local[1] ** 2
        + radius_z * radius_z * d_local[2] ** 2
    )
    v_local = qd.Vector([x / norm, y / norm, z / norm], dt=gs.qd_float)

    return pos + gu.qd_transform_by_quat(v_local, quat)


@qd.func
def _func_support_capsule(
    i_g: int, d: qd.types.vector(3), pos: qd.types.vector(3), quat: qd.types.vector(4), dyn_info: DynInfo, shrink: bool
):
    """
    Support function for capsule geometry.

    Thread-safety note: Fully migrated to use explicit pos/quat parameters.
    The i_g parameter is only used for read-only metadata access (radius, half_length)
    from dyn_info.geoms, which is thread-safe. Does not access dyn_state.geoms.
    """
    v = gs.qd_vec3(0, 0, 0)
    capsule_center = pos
    capsule_radius = dyn_info.geoms.data[i_g][0]
    capsule_half_length = 0.5 * dyn_info.geoms.data[i_g][1]

    if shrink:
        d_local = gu.qd_transform_by_quat(d, gu.qd_inv_quat(quat))
        v[2] = capsule_half_length if d_local[2] >= 0.0 else -capsule_half_length
        v = gu.qd_transform_by_trans_quat(v, capsule_center, quat)
    else:
        capsule_axis = gu.qd_transform_by_quat(qd.Vector([0.0, 0.0, 1.0], dt=gs.qd_float), quat)
        capsule_endpoint_side = -1.0 if d.dot(capsule_axis) < 0.0 else 1.0
        capsule_endpoint = capsule_center + capsule_half_length * capsule_endpoint_side * capsule_axis
        v = capsule_endpoint + d * capsule_radius
    return v


@qd.func
def _func_support_cylinder(
    i_g: int, d: qd.types.vector(3), pos: qd.types.vector(3), quat: qd.types.vector(4), dyn_info: DynInfo, shrink: bool
):
    """
    Support function for cylinder geometry.

    Like the capsule, but with flat caps: the support point is on the rim of the cap selected by the sign of d along
    the axis, displaced radially by the radius along d projected onto the cap plane (a sphere/hemisphere cap would
    instead displace along d itself). When d is axial the radial part vanishes and the support is the cap centre.
    With 'shrink', the support is the cap centre for any d.
    """
    radius = dyn_info.geoms.data[i_g][0]
    half_length = 0.5 * dyn_info.geoms.data[i_g][1]
    # The point is built in the frame of the cylinder, where the radial part of d has no axial component. Removing the
    # axial component in world frame leaves its rounding, which the division by the radial norm amplifies as d aligns
    # with the axis, lifting the point off the cap by the radius times the ratio of that rounding to the radial part.
    d_local = gu.qd_inv_transform_by_quat(d, quat)
    v_local = qd.Vector([0.0, 0.0, -half_length if d_local[2] < 0.0 else half_length], dt=gs.qd_float)
    if not shrink:
        d_radial_norm = qd.sqrt(d_local[0] ** 2 + d_local[1] ** 2)
        if d_radial_norm > 0.0:
            v_local[0] = radius * d_local[0] / d_radial_norm
            v_local[1] = radius * d_local[1] / d_radial_norm
    return gu.qd_transform_by_trans_quat_fast(v_local, pos, quat)


@qd.func
def _func_support_prism(i_wk: int, d: qd.types.vector(3), collider_state: ColliderState):
    i_v_start = 3
    if d[2] < 0:
        i_v_start = 0

    i_v_best = i_v_start
    dot_max = collider_state.prism[i_v_start, i_wk].dot(d)
    for i_v in range(i_v_start + 1, i_v_start + 3):
        dot = collider_state.prism[i_v, i_wk].dot(d)
        if dot > dot_max:
            i_v_best = i_v
            dot_max = dot

    return collider_state.prism[i_v_best, i_wk], i_v_best


@qd.func
def _func_support_box(
    i_g: int, d: qd.types.vector(3), pos: qd.types.vector(3), quat: qd.types.vector(4), dyn_info: DynInfo
):
    d_box = gu.qd_inv_transform_by_quat(d, quat)

    v_local = qd.Vector(
        [
            (-1.0 if d_box[0] < 0.0 else 1.0) * dyn_info.geoms.data[i_g][0] * 0.5,
            (-1.0 if d_box[1] < 0.0 else 1.0) * dyn_info.geoms.data[i_g][1] * 0.5,
            (-1.0 if d_box[2] < 0.0 else 1.0) * dyn_info.geoms.data[i_g][2] * 0.5,
        ],
        dt=gs.qd_float,
    )
    i_v = (v_local[0] > 0.0) * 1 + (v_local[1] > 0.0) * 2 + (v_local[2] > 0.0) * 4
    i_v += dyn_info.geoms.vert_start[i_g]
    v = gu.qd_transform_by_trans_quat_fast(v_local, pos, quat)
    return v, v_local, i_v


@qd.func
def _func_count_supports_world(
    i_g: int, d: qd.types.vector(3), quat: qd.types.vector(4), support_field_info: SupportFieldInfo
):
    """
    Count the number of valid support points for the given world direction.
    Only needs quat since counting doesn't depend on position.
    """
    d_mesh = gu.qd_transform_by_quat_fast(d, gu.qd_inv_quat(quat))
    return _func_count_supports_mesh(i_g, d_mesh, support_field_info)


@qd.func
def _func_count_supports_mesh(i_g: int, d_mesh: qd.types.vector(3), support_field_info: SupportFieldInfo):
    """Count the vertices tied for the support of a mesh-frame direction, all of them listed by the cell holding it."""
    i_cell = _func_direction_cell(i_g, d_mesh, support_field_info)
    dot_max = support_field_info.support_v[2 * i_cell].dot(d_mesh)
    n_supports = gs.qd_int(1)
    # A cell with a single candidate holds it twice in its record (see SupportFieldInfo)
    if support_field_info.support_verts_idx[2 * i_cell + 1] != support_field_info.support_verts_idx[2 * i_cell]:
        dot = support_field_info.support_v[2 * i_cell + 1].dot(d_mesh)
        if dot > dot_max:
            dot_max = dot
        elif dot == dot_max:
            n_supports += 1
    i_cand_start = support_field_info.support_list_start[i_cell]
    i_cand_end = support_field_info.support_list_start[i_cell + 1]
    for i_cand in range(i_cand_start, i_cand_end):
        dot = support_field_info.support_v[i_cand].dot(d_mesh)
        if dot > dot_max:
            n_supports = 1
            dot_max = dot
        elif dot == dot_max:
            n_supports += 1

    return n_supports


@qd.func
def _func_count_supports_box(d: qd.types.vector(3), quat: qd.types.vector(4)):
    """
    Count the number of valid support points for a box in the given direction.

    Only needs quat since counting doesn't depend on position or geometry-specific data.

    If the direction has 1 zero component, there are 2 possible support points. If the direction has 2 zero
    components, there are 4 possible support points.
    """
    d_box = gu.qd_inv_transform_by_quat(d, quat)

    return 2 ** (d_box == 0.0).cast(gs.qd_int).sum()
