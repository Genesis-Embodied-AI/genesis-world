"""Incremental potential contact (IPC) system: contact surface, broad phase, pair lists, and vertex-space assembly."""

import math
from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.ipc.adhesion import func_vertex_normal
from genesis.engine.ipc.barrier import func_barrier_normal_force
from genesis.engine.ipc.broad_phase import (
    EFBroadPhase,
    func_ef_bounds_build,
    func_ef_query,
    func_vertex_bulge,
)
from genesis.engine.ipc.ccd import (
    func_candidate_reach,
    func_directional_ccd,
    func_is_point_halfplane_in_reach,
    func_point_halfplane_ccd,
    func_screw_ccd,
)
from genesis.engine.ipc.distance import (
    func_edge_edge_distance_flag,
    func_edge_edge_flagged_distance_sq,
    func_point_triangle_distance_flag,
    func_point_triangle_flagged_distance_sq,
)
from genesis.engine.ipc.dop_bvh import DOPBVHHits
from genesis.engine.ipc.intersection import func_is_edge_triangle_intersecting
from genesis.engine.numerics.bcoo import (
    BCOOMatrixScratch,
    bcoo_matrix_sizes,
    func_add_by_key,
    func_read_entry,
    func_reduce_triplets,
    func_set_n_triplets,
    func_sort_triplets,
    func_write_triplet,
)
from genesis.engine.numerics.newton import NEWTON_ERROR_CODE, NEWTON_STATUS, NewtonEnvsState, NewtonStages
from genesis.engine.numerics.newton_rows import NewtonRowsState
from genesis.engine.solvers.rigid.data import DynInfo, DynState
from genesis.options.solvers import NativeIPCCouplerOptions
from genesis.utils.data import (
    ENVS,
    Config,
    ConfigItem,
    Data,
    DataItem,
    DataKind,
    HandlerGroup,
    Size,
    field,
    iter_data,
    iter_state_arrays,
)
from genesis.utils.misc import qd_destroy_data, qd_isfinite, qd_to_numpy

# Sizes of the shared contact surface, fixed halfplanes, and candidate pairs
CONTACT_VERTICES = Size("contact_vertices")
CONTACT_EDGES = Size("contact_edges")
CONTACT_TRIANGLES = Size("contact_triangles")
CONTACT_ELEMENTS = Size("contact_elements")
HALFPLANE_VERTICES = Size("halfplane_vertices")
HALFPLANES = Size("halfplanes")
PT_PAIRS = Size("pt_pairs")
EE_PAIRS = Size("ee_pairs")
PARTITIONS = Size("partitions")

HALFPLANES_LABEL = "halfplanes"
ADHESION_LABEL = "adhesion"
STICKY_NORMALS_LABEL = "sticky_normals"

# Internal defaults hidden from NativeIPCCouplerOptions
INIT_PAIR_CAPACITY_PER_ENV = 1024
PAIR_GROW_FACTOR = 1.5


class SurfacePrimitives(NamedTuple):
    """Contact primitives published into the shared contact surface at build time."""

    vertices_thickness: np.ndarray
    vertices_d_hat: np.ndarray
    vertices_area_weight: np.ndarray
    vertices_element_idx: np.ndarray
    vertices_body_idx: np.ndarray
    vertices_tag: np.ndarray
    edges_verts_idx: np.ndarray
    edges_area_weight: np.ndarray
    edges_rest_length_sq: np.ndarray
    triangles_verts_idx: np.ndarray
    triangles_area_weight: np.ndarray
    triangles_is_shell: np.ndarray


def surface_area_weights(pos: np.ndarray, tris: np.ndarray):
    """Compute area weights of triangles, unique sorted edges, and vertices of a triangle mesh."""
    areas = 0.5 * np.linalg.norm(
        np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]]), axis=-1
    )
    vertices_area_weight = np.zeros(len(pos), dtype=gs.np_float)
    np.add.at(vertices_area_weight, tris, (areas / 3.0)[:, None])
    edges = np.sort(tris[:, ((0, 1), (1, 2), (2, 0))].reshape((-1, 2)), axis=-1)
    edges_verts_idx, edges_inverse = np.unique(edges, axis=0, return_inverse=True)
    edges_area_weight = np.bincount(edges_inverse, weights=np.repeat(areas / 3.0, 3), minlength=len(edges_verts_idx))
    edges_rest_length_sq = ((pos[edges_verts_idx[:, 1]] - pos[edges_verts_idx[:, 0]]) ** 2).sum(axis=-1)
    return areas, edges_verts_idx, edges_area_weight, edges_rest_length_sq, vertices_area_weight


class ContactConfig(Config):
    """Compile-time flags for contact assembly, energy, and CCD."""

    has_halfplanes: bool
    has_screw_paths: bool
    has_adhesion: bool
    has_sticky_normals: bool


class VerticesInfo(Data, kind=DataKind.CONSTANT, shape=(CONTACT_VERTICES,)):
    """Constant parameters of the shared contact vertices."""

    thickness: qd.Tensor = field(float)
    d_hat: qd.Tensor = field(float)
    area_weight: qd.Tensor = field(float)
    element_idx: qd.Tensor = field(int)
    body_idx: qd.Tensor = field(int)
    tag: qd.Tensor = field(int)
    partition_idx: qd.Tensor = field(int)


class EdgesInfo(Data, kind=DataKind.CONSTANT, shape=(CONTACT_EDGES,)):
    """Constant parameters of the shared contact edges."""

    verts_idx: qd.Tensor = field((int, 2))
    area_weight: qd.Tensor = field(float)
    rest_length_sq: qd.Tensor = field(float)


class TrianglesInfo(Data, kind=DataKind.CONSTANT, shape=(CONTACT_TRIANGLES,)):
    """Constant parameters of the shared contact triangles."""

    verts_idx: qd.Tensor = field((int, 3))
    area_weight: qd.Tensor = field(float)
    is_shell: qd.Tensor = field(bool)


class ElementPairsInfo(Data, kind=DataKind.CONSTANT, shape=(CONTACT_ELEMENTS, CONTACT_ELEMENTS)):
    """Friction and barrier stiffness of every ordered pair of contact elements, from the contact tabular."""

    friction_mu: qd.Tensor = field(float)
    resistance: qd.Tensor = field(float)


class ContactVertices(Data, kind=DataKind.SCRATCH, shape=(CONTACT_VERTICES, ENVS)):
    """Per-environment contact vertex positions, sweeps, fixed flags, and Newton scalar DOF indices."""

    pos: qd.Tensor = field((float, 3))
    pos_lagged: qd.Tensor = field((float, 3))
    displacement: qd.Tensor = field((float, 3))
    is_fixed: qd.Tensor = field(bool)
    dof_idx: qd.Tensor = field(int)
    gradient: qd.Tensor = field((float, 3))


class ScrewPaths(Data, kind=DataKind.SCRATCH, shape=(CONTACT_VERTICES, ENVS)):
    """Screw motion of the contact vertices over a Newton step, written by the owners of screw-path partitions.

    A vertex rotates by `rotation` about `pivot`, which moves by `pivot_displacement`. The rows of the other partitions
    keep a zero rotation, which makes their paths straight.
    """

    pivot: qd.Tensor = field((float, 3))
    pivot_displacement: qd.Tensor = field((float, 3))
    rotation: qd.Tensor = field((float, 3))


class Halfplanes(Data, kind=DataKind.SCRATCH, shape=(HALFPLANES, ENVS)):
    """Fixed scene planes and their lagged normal forces for friction against the halfplane vertices."""

    pos: qd.Tensor = field((float, 3))
    normal: qd.Tensor = field((float, 3))
    friction_force: qd.Tensor = field(float, shape=(HALFPLANE_VERTICES, HALFPLANES, ENVS))


class VerticesKappa(Data, kind=DataKind.STATE, shape=(CONTACT_VERTICES, ENVS)):
    """Per-vertex adaptive contact stiffness state."""

    scale: qd.Tensor = field(float)
    calm: qd.Tensor = field(int)
    frame_min_gap: qd.Tensor = field(float)
    iter_min_gap: qd.Tensor = field(float)


class VerticesNormal(Data, kind=DataKind.SCRATCH, shape=(CONTACT_VERTICES, ENVS)):
    """Area-weighted unit normals of the contact vertices at the lagged positions, zero off the cloth shells."""

    normal_sum: qd.Tensor = field((float, 3))
    normal_norm_sum: qd.Tensor = field(float)
    normal: qd.Tensor = field((float, 3))


class ContactState(Data, kind=DataKind.STATE):
    """Runtime state and scratch of IPC contact."""

    halfplanes: Halfplanes = field(labels=HALFPLANES_LABEL)
    vertices_kappa: VerticesKappa
    vertices: ContactVertices
    vertices_normal: VerticesNormal = field(labels=STICKY_NORMALS_LABEL)


class ContactInfo(Data, kind=DataKind.CONSTANT):
    """Scalar model parameters and shared topology of IPC contact."""

    halfplanes_geom_idx: qd.Tensor = field(int, shape=(HALFPLANES,), labels=HALFPLANES_LABEL)
    halfplanes_element_idx: qd.Tensor = field(int, shape=(HALFPLANES,), labels=HALFPLANES_LABEL)
    substep_dt: qd.Tensor = field(float, shape=())
    friction_eps_v: qd.Tensor = field(float, shape=())
    ccd_eta: qd.Tensor = field(float, shape=())
    ccd_max_iterations: qd.Tensor = field(int, shape=())
    hessian_clamp_ratio: qd.Tensor = field(float, shape=())
    mollifier_ratio: qd.Tensor = field(float, shape=())
    projection_rank_tolerance: qd.Tensor = field(float, shape=())
    projection_eigen_tolerance: qd.Tensor = field(float, shape=())
    projection_max_sweeps: qd.Tensor = field(int, shape=())
    ee_parallel_tolerance: qd.Tensor = field(float, shape=())
    friction_parallel_ratio: qd.Tensor = field(float, shape=())
    intersection_tolerance: qd.Tensor = field(float, shape=())
    kappa_gap_ratio: qd.Tensor = field(float, shape=())
    kappa_grow: qd.Tensor = field(float, shape=())
    kappa_max_scale: qd.Tensor = field(float, shape=())
    kappa_calm_time: qd.Tensor = field(float, shape=())
    kappa_relax_time: qd.Tensor = field(float, shape=())
    kappa_hysteresis: qd.Tensor = field(float, shape=())
    min_gap_unrecorded: qd.Tensor = field(float, shape=())
    normal_norm_ratio_min: qd.Tensor = field(float, shape=())
    vertices: VerticesInfo
    edges: EdgesInfo
    triangles: TrianglesInfo
    element_pairs: ElementPairsInfo


class PartitionsInfo(Data, kind=DataKind.CONSTANT, shape=(PARTITIONS,)):
    """Contact vertex range of each partition and its motion path over a Newton step, a screw path or a straight one."""

    vertex_start: qd.Tensor = field(int)
    vertex_end: qd.Tensor = field(int)
    is_screw_path: qd.Tensor = field(bool)


class GradientRouteConfig(Config):
    """Partition whose contact vertices a gradient route serves."""

    partition_idx: int


class BlockRouteConfig(Config):
    """Partitions `partition_a_idx <= partition_b_idx` whose contact Hessian blocks a block route serves."""

    partition_a_idx: int
    partition_b_idx: int


class ContactPairs(Data, kind=DataKind.SCRATCH):
    """Candidate point-triangle (PT) and edge-edge (EE) pairs of the broad phase.

    `n_blocks[p, q]` counts the vertex-space Hessian blocks the stored pairs contribute between partitions `p <= q`.
    """

    pt_idx: qd.Tensor = field((int, 3), shape=(PT_PAIRS,), ndarray=True)
    pt_flag: qd.Tensor = field(int, shape=(PT_PAIRS,), ndarray=True)
    ee_idx: qd.Tensor = field((int, 3), shape=(EE_PAIRS,), ndarray=True)
    ee_flag: qd.Tensor = field(int, shape=(EE_PAIRS,), ndarray=True)
    n_pairs: qd.Tensor = field(int, shape=(2,), ndarray=True)
    n_blocks: qd.Tensor = field(int, shape=(PARTITIONS, PARTITIONS), ndarray=True)


class LaggedPairs(Data, kind=DataKind.SCRATCH):
    """Pairs frozen when the substep opens, with their lagged closest-feature flags and barrier normal forces.

    `pt_beta` is the adhesion intensity of each PT pair over the substep, zero where the pair has no adhesion or its
    sticky faces are not engaged.
    """

    pt_idx: qd.Tensor = field((int, 3), shape=(PT_PAIRS,), ndarray=True)
    pt_flag: qd.Tensor = field(int, shape=(PT_PAIRS,), ndarray=True)
    pt_normal_force: qd.Tensor = field(float, shape=(PT_PAIRS,), ndarray=True)
    pt_beta: qd.Tensor = field(float, shape=(PT_PAIRS,), ndarray=True, labels=ADHESION_LABEL)
    ee_idx: qd.Tensor = field((int, 3), shape=(EE_PAIRS,), ndarray=True)
    ee_flag: qd.Tensor = field(int, shape=(EE_PAIRS,), ndarray=True)
    ee_normal_force: qd.Tensor = field(float, shape=(EE_PAIRS,), ndarray=True)
    n_pairs: qd.Tensor = field(int, shape=(2,), ndarray=True)
    n_blocks: qd.Tensor = field(int, shape=(PARTITIONS, PARTITIONS), ndarray=True)


class ContactBlocks(Data, kind=DataKind.SCRATCH):
    """Vertex-space 3x3 Hessian blocks of the contact stencils, summed per category, environment, and vertex pair.

    A block between contact vertices `i_v <= j_v` of partitions `p <= q` in environment `i_b` takes the row
    `((p * n_partitions + q) * n_envs + i_b) * n_vertices + i_v` and the column `j_v` of `matrix`, so that its reduced
    entries are sorted by category `(p, q)`, environment, row vertex, then column vertex. The reduced entries of
    category `(p, q)` span `categories_start[p, q]` to `categories_end[p, q]`. `n_needed` holds the blocks the
    next assembly writes, counted from the current pairs before it, which the capacity of `matrix` grows to.
    """

    matrix: BCOOMatrixScratch
    n_needed: qd.Tensor = field(int, shape=(), ndarray=True)
    categories_start: qd.Tensor = field(int, shape=(PARTITIONS, PARTITIONS), ndarray=True)
    categories_end: qd.Tensor = field(int, shape=(PARTITIONS, PARTITIONS), ndarray=True)


@qd.data_oriented
class GradientRoutes(HandlerGroup):
    """Routes adding the vertex-space contact gradient of a partition to the rows of its DOF owner."""


@qd.data_oriented
class BlockRoutes(HandlerGroup):
    """Routes adding the vertex-space contact Hessian blocks of a category to the rows of their DOF owners."""


# ------------------------------------------------------------------------------------
# ---------------------------------- stencil helpers ---------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def func_pair_parameters(i_prim_a: int, i_prim_b: int, contact_info: ContactInfo, is_edge_edge: bool):
    """Return the 4-vertex stencil and barrier/friction parameters of a PT or EE pair.

    The friction and the barrier stiffness are those of the element pair of the two sides in the contact tabular.
    """
    verts_idx = qd.Vector.zero(gs.qd_int, 4)
    d_hat_a = gs.qd_float(0.0)
    d_hat_b = gs.qd_float(0.0)
    thickness_a = gs.qd_float(0.0)
    thickness_b = gs.qd_float(0.0)
    area_a = gs.qd_float(0.0)
    area_b = gs.qd_float(0.0)
    if is_edge_edge:
        edge_a = contact_info.edges.verts_idx[i_prim_a]
        edge_b = contact_info.edges.verts_idx[i_prim_b]
        i_v1_a, i_v2_a = edge_a[0], edge_a[1]
        i_v1_b, i_v2_b = edge_b[0], edge_b[1]
        verts_idx = qd.Vector([i_v1_a, i_v2_a, i_v1_b, i_v2_b], dt=gs.qd_int)
        d_hat_a = contact_info.vertices.d_hat[i_v1_a]
        d_hat_b = contact_info.vertices.d_hat[i_v1_b]
        thickness_a = qd.max(contact_info.vertices.thickness[i_v1_a], contact_info.vertices.thickness[i_v2_a])
        thickness_b = qd.max(contact_info.vertices.thickness[i_v1_b], contact_info.vertices.thickness[i_v2_b])
        area_a = contact_info.edges.area_weight[i_prim_a]
        area_b = contact_info.edges.area_weight[i_prim_b]
    else:
        tri = contact_info.triangles.verts_idx[i_prim_b]
        i_t1, i_t2, i_t3 = tri[0], tri[1], tri[2]
        verts_idx = qd.Vector([i_prim_a, i_t1, i_t2, i_t3], dt=gs.qd_int)
        d_hat_a = contact_info.vertices.d_hat[i_prim_a]
        d_hat_b = contact_info.vertices.d_hat[i_t1]
        thickness_a = contact_info.vertices.thickness[i_prim_a]
        thickness_b = qd.max(
            qd.max(contact_info.vertices.thickness[i_t1], contact_info.vertices.thickness[i_t2]),
            contact_info.vertices.thickness[i_t3],
        )
        area_a = contact_info.vertices.area_weight[i_prim_a]
        area_b = contact_info.triangles.area_weight[i_prim_b]
    d_hat = 0.5 * (d_hat_a + d_hat_b)
    thickness = thickness_a + thickness_b
    area_weight = qd.min(area_a, area_b) * d_hat / 4.0
    # The element pair of the stencil is that of the first vertex of each side
    i_v_a = verts_idx[0]
    i_v_b = qd.select(is_edge_edge, verts_idx[2], verts_idx[1])
    i_e_a = contact_info.vertices.element_idx[i_v_a]
    i_e_b = contact_info.vertices.element_idx[i_v_b]
    resistance = contact_info.element_pairs.resistance[i_e_a, i_e_b]
    friction_mu = contact_info.element_pairs.friction_mu[i_e_a, i_e_b]
    return verts_idx, d_hat, thickness, area_weight, resistance, friction_mu


@qd.func
def func_stencil_positions(i_b: int, verts_idx: qd.types.vector(4, qd.i32), positions: qd.Tensor):
    """Gather the 4 vertex positions of a stencil in environment `i_b` as rows of a 4x3 matrix."""
    x = qd.Matrix.zero(gs.qd_float, 4, 3)
    for k in qd.static(range(4)):
        i_v = verts_idx[k]
        x[k, :] = positions[i_v, i_b]
    return x


@qd.func
def func_split_stencil(x: qd.types.matrix(4, 3), is_edge_edge: qd.template()):
    """Split a 4x3 stencil matrix into side A (1 or 2 rows) and side B (3 or 2 rows)."""
    N_A = qd.static(2 if is_edge_edge else 1)
    points_a = qd.Matrix.zero(gs.qd_float, N_A, 3)
    points_b = qd.Matrix.zero(gs.qd_float, 4 - N_A, 3)
    for k in qd.static(range(N_A)):
        points_a[k, :] = x[k, :]
    for k in qd.static(range(4 - N_A)):
        points_b[k, :] = x[N_A + k, :]
    return points_a, points_b


@qd.func
def func_kappa_scale(i_b: int, verts_idx: qd.types.vector(4, qd.i32), contact_state: ContactState) -> float:
    """Return the adaptive stiffness multiplier of a 4-vertex stencil."""
    i_v1 = verts_idx[0]
    scale = contact_state.vertices_kappa.scale[i_v1, i_b]
    for k in qd.static(range(1, 4)):
        i_v = verts_idx[k]
        scale = qd.max(scale, contact_state.vertices_kappa.scale[i_v, i_b])
    return scale


@qd.func
def func_record_gap(i_b: int, verts_idx: qd.types.vector(4, qd.i32), gap: float, contact_state: ContactState):
    """Record the smallest active contact gap on every vertex of a 4-vertex stencil."""
    for k in qd.static(range(4)):
        i_v = verts_idx[k]
        qd.atomic_min(contact_state.vertices_kappa.frame_min_gap[i_v, i_b], gap)
        qd.atomic_min(contact_state.vertices_kappa.iter_min_gap[i_v, i_b], gap)


@qd.func
def func_flagged_distance_sq(x: qd.types.matrix(4, 3), contact_info: ContactInfo, is_edge_edge: bool):
    """Classify the closest features of a 4-vertex stencil and return `(flag, distance_sq, gradient)`."""
    flag = gs.qd_int(0)
    distance_sq = gs.qd_float(0.0)
    distance_sq_gradient = qd.Vector.zero(gs.qd_float, 12)
    if is_edge_edge:
        flag = func_edge_edge_distance_flag(
            x[0, :], x[1, :], x[2, :], x[3, :], contact_info.ee_parallel_tolerance[None]
        )
        distance_sq, distance_sq_gradient = func_edge_edge_flagged_distance_sq(flag, x[0, :], x[1, :], x[2, :], x[3, :])
    else:
        flag = func_point_triangle_distance_flag(x[0, :], x[1, :], x[2, :], x[3, :])
        distance_sq, distance_sq_gradient = func_point_triangle_flagged_distance_sq(
            flag, x[0, :], x[1, :], x[2, :], x[3, :]
        )
    return flag, distance_sq, distance_sq_gradient


@qd.func
def func_count_stencil_blocks(
    verts_idx: qd.types.vector(4, qd.i32), n_blocks: qd.Tensor, contact_info: ContactInfo, is_edge_edge: bool
):
    """Count the vertex-space Hessian blocks of a PT or EE stencil per category of its two sides."""
    i_v_a = verts_idx[0]
    i_v_b = verts_idx[qd.select(is_edge_edge, 2, 1)]
    i_p_a = contact_info.vertices.partition_idx[i_v_a]
    i_p_b = contact_info.vertices.partition_idx[i_v_b]
    qd.atomic_add(n_blocks[i_p_a, i_p_a], qd.select(is_edge_edge, 3, 1))
    qd.atomic_add(n_blocks[qd.min(i_p_a, i_p_b), qd.max(i_p_a, i_p_b)], qd.select(is_edge_edge, 4, 3))
    qd.atomic_add(n_blocks[i_p_b, i_p_b], qd.select(is_edge_edge, 3, 6))


@qd.func
def func_write_block(
    i_slot: int,
    i_b: int,
    i_v: int,
    j_v: int,
    block: qd.types.matrix(3, 3),
    contact_blocks: ContactBlocks,
    contact_state: ContactState,
    contact_info: ContactInfo,
):
    """Write the Hessian block between two contact vertices into a slot, transposed so its row vertex comes first."""
    n_vertices = contact_state.vertices.pos.shape[0]
    n_envs = contact_state.vertices.pos.shape[1]
    n_partitions = contact_blocks.categories_start.shape[0]
    i_v_row = qd.min(i_v, j_v)
    j_v_col = qd.max(i_v, j_v)
    block_stored = block
    if i_v > j_v:
        block_stored = block.transpose()
    i_p = contact_info.vertices.partition_idx[i_v_row]
    j_p = contact_info.vertices.partition_idx[j_v_col]
    i_row = ((i_p * n_partitions + j_p) * n_envs + i_b) * n_vertices + i_v_row
    func_write_triplet(i_slot, i_row, j_v_col, block_stored, contact_blocks.matrix, is_symmetric=False)


@qd.func
def func_read_block(i_entry: int, contact_blocks: ContactBlocks, contact_state: ContactState):
    """Return the environment, the row and column contact vertices, and the summed Hessian block of a reduced entry."""
    n_vertices = contact_state.vertices.pos.shape[0]
    n_envs = contact_state.vertices.pos.shape[1]
    i_row, j_v, block = func_read_entry(i_entry, contact_blocks.matrix, block_rows=3, block_cols=3)
    return (i_row // n_vertices) % n_envs, i_row % n_vertices, j_v, block


@qd.func
def func_add_stencil_terms(
    i_slot: int,
    i_b: int,
    verts_idx: qd.types.vector(4, qd.i32),
    gradient: qd.types.vector(12),
    hessian: qd.types.matrix(12, 12),
    contact_blocks: ContactBlocks,
    contact_state: ContactState,
    contact_info: ContactInfo,
):
    """Add the gradient and write the upper-triangular 3x3 Hessian blocks of a 4-vertex stencil in vertex space."""
    for k in qd.static(range(4)):
        i_v = verts_idx[k]
        qd.atomic_add(contact_state.vertices.gradient[i_v, i_b], gradient[3 * k : 3 * k + 3])
    i_pair = 0
    for i in qd.static(range(4)):
        for j in qd.static(range(i, 4)):
            i_v = verts_idx[i]
            j_v = verts_idx[j]
            block = hessian[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
            func_write_block(i_slot + i_pair, i_b, i_v, j_v, block, contact_blocks, contact_state, contact_info)
            i_pair += 1


@qd.func
def func_stencil_inflations(
    i_b: int,
    verts_idx: qd.types.vector(4, qd.i32),
    contact_state: ContactState,
    screw_paths: ScrewPaths,
    is_edge_edge: qd.template(),
):
    """Compute screw-path sagitta inflations of the two sides of a stencil."""
    N_A = qd.static(2 if is_edge_edge else 1)
    inflations_a = qd.Vector.zero(gs.qd_float, N_A)
    inflations_b = qd.Vector.zero(gs.qd_float, 4 - N_A)
    for k in qd.static(range(N_A)):
        i_v = verts_idx[k]
        inflations_a[k] = func_vertex_bulge(
            i_v,
            i_b,
            contact_state.vertices.pos,
            screw_paths.pivot,
            screw_paths.rotation,
            is_screw=True,
        )
    for k in qd.static(range(4 - N_A)):
        i_v = verts_idx[N_A + k]
        inflations_b[k] = func_vertex_bulge(
            i_v,
            i_b,
            contact_state.vertices.pos,
            screw_paths.pivot,
            screw_paths.rotation,
            is_screw=True,
        )
    return inflations_a, inflations_b


@qd.func(requires_top_level=True)
def _func_assemble_halfplanes(
    contact_blocks: ContactBlocks,
    contact_state: ContactState,
    contact_info: ContactInfo,
    model: qd.template(),
):
    """Assemble fixed-halfplane barrier and friction gradients and diagonal Hessian blocks in vertex space."""
    n_envs = contact_state.vertices.pos.shape[1]
    n_halfplane_vertices = contact_state.halfplanes.friction_force.shape[0]
    for i_v, i_b in qd.ndrange(n_halfplane_vertices, n_envs):
        hessian = qd.Matrix.zero(gs.qd_float, 3, 3)
        if not contact_state.vertices.is_fixed[i_v, i_b]:
            _energy, gradient, hessian_contact = model.func_halfplanes_terms(
                i_v, i_b, contact_state, contact_info, is_assembly=True
            )
            hessian = hessian_contact
            qd.atomic_add(contact_state.vertices.gradient[i_v, i_b], gradient)
        i_slot = i_b * n_halfplane_vertices + i_v
        func_write_block(i_slot, i_b, i_v, i_v, hessian, contact_blocks, contact_state, contact_info)


@qd.func(requires_top_level=True)
def _func_assemble_pairs(
    slot_start: int,
    pairs: ContactPairs,
    lagged_pairs: LaggedPairs,
    contact_blocks: ContactBlocks,
    contact_state: ContactState,
    contact_info: ContactInfo,
    contact_config: qd.template(),
    model: qd.template(),
):
    """Assemble PT/EE barrier and friction gradients and PSD Hessian blocks in vertex space (one `func_pair_terms`)."""
    PAIR_SLOTS = qd.static(10)
    n_pt = qd.min(pairs.n_pairs[0], pairs.pt_idx.shape[0])
    n_ee = qd.min(pairs.n_pairs[1], pairs.ee_idx.shape[0])
    n_fpt = qd.min(lagged_pairs.n_pairs[0], lagged_pairs.pt_idx.shape[0])
    n_fee = qd.min(lagged_pairs.n_pairs[1], lagged_pairs.ee_idx.shape[0])
    for i_pair in range(n_pt + n_ee + n_fpt + n_fee):
        pair = qd.Vector.zero(gs.qd_int, 3)
        flag_lagged = gs.qd_int(0)
        normal_force = gs.qd_float(0.0)
        beta = gs.qd_float(0.0)
        is_edge_edge = False
        is_friction = False
        i_loc = gs.qd_int(0)
        if i_pair < n_pt:
            i_loc = i_pair
            pair = pairs.pt_idx[i_loc]
        elif i_pair < n_pt + n_ee:
            is_edge_edge = True
            i_loc = i_pair - n_pt
            pair = pairs.ee_idx[i_loc]
        elif i_pair < n_pt + n_ee + n_fpt:
            is_friction = True
            i_loc = i_pair - n_pt - n_ee
            pair = lagged_pairs.pt_idx[i_loc]
            flag_lagged = lagged_pairs.pt_flag[i_loc]
            normal_force = lagged_pairs.pt_normal_force[i_loc]
            if qd.static(contact_config.has_adhesion):
                beta = lagged_pairs.pt_beta[i_loc]
        else:
            is_edge_edge = True
            is_friction = True
            i_loc = i_pair - n_pt - n_ee - n_fpt
            pair = lagged_pairs.ee_idx[i_loc]
            flag_lagged = lagged_pairs.ee_flag[i_loc]
            normal_force = lagged_pairs.ee_normal_force[i_loc]
        i_b = pair[0]
        verts_idx, flag, is_active, gap, _energy, gradient, hessian = model.func_pair_terms(
            i_b,
            pair[1],
            pair[2],
            flag_lagged,
            normal_force,
            beta,
            contact_state,
            contact_info,
            is_assembly=True,
            is_edge_edge=is_edge_edge,
            is_friction=is_friction,
        )
        if not is_friction:
            if is_edge_edge:
                pairs.ee_flag[i_loc] = qd.select(is_active, flag, 0)
            else:
                pairs.pt_flag[i_loc] = qd.select(is_active, flag, 0)
            if is_active:
                func_record_gap(i_b, verts_idx, gap, contact_state)
        i_slot = slot_start + PAIR_SLOTS * i_pair
        func_add_stencil_terms(i_slot, i_b, verts_idx, gradient, hessian, contact_blocks, contact_state, contact_info)


# ------------------------------------------------------------------------------------
# ------------------------------ search & intersection helpers -----------------------
# ------------------------------------------------------------------------------------


@qd.func(requires_top_level=True)
def _func_contact_intersections(
    hits: DOPBVHHits, intersections: DOPBVHHits, contact_state: ContactState, contact_info: ContactInfo
):
    """Collect `(env, edge, triangle)` triplets where a contact edge intersects a non-adjacent triangle."""
    for _ in range(1):
        intersections.n_hits[()] = 0
    for i_h in range(qd.min(hits.n_hits[()], hits.hits_idx.shape[0])):
        hit = hits.hits_idx[i_h]
        i_b, i_edge, i_t = hit[0], hit[1], hit[2]
        edge = contact_info.edges.verts_idx[i_edge]
        tri = contact_info.triangles.verts_idx[i_t]
        is_kept = True
        for i, j in qd.static(qd.ndrange(2, 3)):
            if edge[i] == tri[j]:
                is_kept = False
        i_v_edge = edge[0]
        i_v_tri = tri[0]
        tag_edge = contact_info.vertices.tag[i_v_edge]
        if tag_edge > 0 and tag_edge == contact_info.vertices.tag[i_v_tri]:
            is_kept = False
        if is_kept:
            i_t1, i_t2, i_t3 = tri[0], tri[1], tri[2]
            i_e1, i_e2 = edge[0], edge[1]
            is_kept = func_is_edge_triangle_intersecting(
                contact_state.vertices.pos[i_t1, i_b],
                contact_state.vertices.pos[i_t2, i_b],
                contact_state.vertices.pos[i_t3, i_b],
                contact_state.vertices.pos[i_e1, i_b],
                contact_state.vertices.pos[i_e2, i_b],
                contact_info.intersection_tolerance[None],
            )
        if is_kept:
            i_x = qd.atomic_add(intersections.n_hits[()], 1)
            if i_x < intersections.hits_idx.shape[0]:
                intersections.hits_idx[i_x] = hit


@qd.func(requires_top_level=True)
def func_filter_sub_pairs(
    sub_pairs_idx: qd.Tensor,
    n_sub_pairs: int,
    contact_pairs: ContactPairs,
    contact_state: ContactState,
    screw_paths: ScrewPaths,
    contact_info: ContactInfo,
    contact_config: qd.template(),
    is_edge_edge: qd.template(),
    is_swept: qd.template(),
):
    """Filter broad-phase sub-pairs by candidate reach over the sweep."""
    i_kind = qd.static(1 if is_edge_edge else 0)
    N_A = qd.static(2 if is_edge_edge else 1)
    max_pairs = contact_pairs.ee_idx.shape[0] if qd.static(is_edge_edge) else contact_pairs.pt_idx.shape[0]
    for i_r in range(qd.min(n_sub_pairs, sub_pairs_idx.shape[0])):
        pair = sub_pairs_idx[i_r]
        i_b, i_q, i_a = pair[0], pair[1], pair[2]
        verts_idx, d_hat, thickness, _, _, _ = func_pair_parameters(i_q, i_a, contact_info, is_edge_edge)
        x = func_stencil_positions(i_b, verts_idx, contact_state.vertices.pos)
        end = x
        if qd.static(is_swept):
            end = x + func_stencil_positions(i_b, verts_idx, contact_state.vertices.displacement)
        points_a, points_b = func_split_stencil(x, is_edge_edge)
        ends_a, ends_b = func_split_stencil(end, is_edge_edge)
        inflations_a = qd.Vector.zero(gs.qd_float, N_A)
        inflations_b = qd.Vector.zero(gs.qd_float, 4 - N_A)
        if qd.static(is_swept and contact_config.has_screw_paths):
            inflations_a, inflations_b = func_stencil_inflations(
                i_b, verts_idx, contact_state, screw_paths, is_edge_edge
            )
        verdict = func_candidate_reach(
            points_a,
            points_b,
            ends_a,
            ends_b,
            inflations_a,
            inflations_b,
            speeds_a=qd.Vector.zero(gs.qd_float, N_A),
            speeds_b=qd.Vector.zero(gs.qd_float, 4 - N_A),
            band=d_hat + thickness,
            parallel_tolerance=contact_info.ee_parallel_tolerance[None],
            is_directional=True,
        )
        if verdict == 1:
            i_pair = qd.atomic_add(contact_pairs.n_pairs[i_kind], 1)
            if i_pair < max_pairs:
                func_count_stencil_blocks(verts_idx, contact_pairs.n_blocks, contact_info, is_edge_edge)
                if qd.static(is_edge_edge):
                    contact_pairs.ee_idx[i_pair] = pair
                else:
                    contact_pairs.pt_idx[i_pair] = pair


@qd.func(requires_top_level=True)
def _func_freeze_lagged_pairs(
    contact_pairs: ContactPairs,
    lagged_pairs: LaggedPairs,
    contact_state: ContactState,
    contact_info: ContactInfo,
    contact_config: qd.template(),
    model: qd.template(),
    penetration_errno: int,
    errno: qd.Tensor,
):
    """Freeze friction pairs, their barrier normal forces and adhesion intensities at the start of the substep."""
    for _ in range(1):
        lagged_pairs.n_pairs[0] = 0
        lagged_pairs.n_pairs[1] = 0
    for i_p, j_p in qd.ndrange(*lagged_pairs.n_blocks.shape):
        lagged_pairs.n_blocks[i_p, j_p] = 0
    for i_pair in range(
        qd.min(contact_pairs.n_pairs[0], contact_pairs.pt_idx.shape[0])
        + qd.min(contact_pairs.n_pairs[1], contact_pairs.ee_idx.shape[0])
    ):
        n_pt = qd.min(contact_pairs.n_pairs[0], contact_pairs.pt_idx.shape[0])
        is_edge_edge = i_pair >= n_pt
        i_kind = qd.select(is_edge_edge, 1, 0)
        pair = qd.Vector.zero(gs.qd_int, 3)
        if is_edge_edge:
            pair = contact_pairs.ee_idx[i_pair - n_pt]
        else:
            pair = contact_pairs.pt_idx[i_pair]
        i_b = pair[0]
        verts_idx, d_hat, thickness, _, resistance, _ = func_pair_parameters(
            pair[1], pair[2], contact_info, is_edge_edge
        )
        x = func_stencil_positions(i_b, verts_idx, contact_state.vertices.pos_lagged)
        flag, distance_sq, _ = func_flagged_distance_sq(x, contact_info, is_edge_edge)
        if not (distance_sq > thickness * thickness):
            qd.atomic_or(errno[i_b], penetration_errno)
        is_friction = distance_sq > thickness * thickness and distance_sq < (d_hat + thickness) * (d_hat + thickness)
        if is_edge_edge and qd.math.popcnt(flag) == 4:
            edge_a = x[1, :] - x[0, :]
            edge_b = x[3, :] - x[2, :]
            if edge_a.cross(edge_b).norm_sqr() < (
                contact_info.friction_parallel_ratio[None] * edge_a.norm_sqr() * edge_b.norm_sqr()
            ):
                is_friction = False
        if is_friction:
            normal_force = func_barrier_normal_force(distance_sq, d_hat, thickness, resistance)
            i_f = qd.atomic_add(lagged_pairs.n_pairs[i_kind], 1)
            func_count_stencil_blocks(verts_idx, lagged_pairs.n_blocks, contact_info, is_edge_edge)
            if is_edge_edge:
                lagged_pairs.ee_idx[i_f] = pair
                lagged_pairs.ee_flag[i_f] = flag
                lagged_pairs.ee_normal_force[i_f] = normal_force
            else:
                lagged_pairs.pt_idx[i_f] = pair
                lagged_pairs.pt_flag[i_f] = flag
                lagged_pairs.pt_normal_force[i_f] = normal_force
                if qd.static(contact_config.has_adhesion):
                    lagged_pairs.pt_beta[i_f] = model.func_lagged_beta(
                        i_b, pair[2], verts_idx, x, contact_state, contact_info
                    )


# ------------------------------------------------------------------------------------
# -------------------------------- polymorphic system --------------------------------
# ------------------------------------------------------------------------------------


@qd.data_oriented
class ContactSystem:
    """Polymorphic IPC contact term system owning the contact surface, broad phase, and pair lists."""

    def __init__(
        self,
        n_envs: int,
        substep_dt: float,
        n_halfplane_vertices: int,
        surface: SurfacePrimitives,
        element_pairs_friction_mu: np.ndarray,
        element_pairs_resistance: np.ndarray,
        halfplanes_geom_idx: list[int],
        halfplanes_element_idx: list[int],
        dyn_state: DynState | None,
        dyn_info: DynInfo | None,
        options: NativeIPCCouplerOptions,
        *,
        has_sticky_normals: bool,
    ) -> None:
        self._n_envs = n_envs
        self._dyn_state = dyn_state
        self._dyn_info = dyn_info
        self._model = None
        self._partitions_n_vertices: list[int] = []
        self._partitions_is_screw_path: list[bool] = []
        self.gradient_routes = GradientRoutes()
        self.block_routes = BlockRoutes()
        self.partitions_info: PartitionsInfo | None = None
        self.pairs: ContactPairs | None = None
        self.lagged_pairs: LaggedPairs | None = None
        self.blocks: ContactBlocks | None = None
        # FIXME: quadrants#1074 - keep retired Data structs alive with freed arrays until destroy()
        self._retired: list[Data] = []

        has_halfplanes = len(halfplanes_geom_idx) > 0
        self._has_halfplanes = has_halfplanes
        self._n_halfplane_vertices = n_halfplane_vertices if has_halfplanes else 0
        self._has_sticky_normals = has_sticky_normals
        self.contact_config: ContactConfig | None = None
        self.screw_paths: ScrewPaths | None = None
        n_vertices = len(surface.vertices_body_idx)
        n_edges = len(surface.edges_verts_idx)
        n_triangles = len(surface.triangles_verts_idx)
        self.contact_info = ContactInfo(
            sizes={
                HALFPLANES: len(halfplanes_geom_idx),
                CONTACT_VERTICES: n_vertices,
                CONTACT_EDGES: n_edges,
                CONTACT_TRIANGLES: n_triangles,
                CONTACT_ELEMENTS: len(element_pairs_resistance),
            },
            values={
                "substep_dt": substep_dt,
                "friction_eps_v": 1e-2,
                "ccd_eta": 0.2,
                "ccd_max_iterations": 50000,
                "hessian_clamp_ratio": 1e-6,
                "mollifier_ratio": 1e-3,
                "projection_rank_tolerance": 1e-12,
                "projection_eigen_tolerance": 1e-15,
                "projection_max_sweeps": 12,
                "ee_parallel_tolerance": 1e-6,
                "friction_parallel_ratio": 1e-3,
                "intersection_tolerance": 1e-12,
                "kappa_gap_ratio": 0.01,
                "kappa_grow": 2.0,
                "kappa_max_scale": 128.0,
                "kappa_calm_time": 0.3,
                "kappa_relax_time": 0.4,
                "kappa_hysteresis": 2.0,
                "min_gap_unrecorded": float(np.finfo(gs.np_float).max),
                "normal_norm_ratio_min": 1e-6,
            },
            unused={
                HALFPLANES_LABEL: not has_halfplanes,
            },
        )
        self.contact_state = ContactState(
            sizes={
                ENVS: n_envs,
                HALFPLANES: len(halfplanes_geom_idx),
                HALFPLANE_VERTICES: n_halfplane_vertices,
                CONTACT_VERTICES: n_vertices,
            },
            unused={HALFPLANES_LABEL: not has_halfplanes, STICKY_NORMALS_LABEL: not has_sticky_normals},
        )

        # Upload shared constant surface parameters
        self.contact_info.vertices.thickness.from_numpy(surface.vertices_thickness.astype(gs.np_float, copy=False))
        self.contact_info.vertices.d_hat.from_numpy(surface.vertices_d_hat.astype(gs.np_float, copy=False))
        self.contact_info.vertices.area_weight.from_numpy(surface.vertices_area_weight.astype(gs.np_float, copy=False))
        self.contact_info.vertices.element_idx.from_numpy(surface.vertices_element_idx.astype(gs.np_int, copy=False))
        self.contact_info.element_pairs.friction_mu.from_numpy(
            element_pairs_friction_mu.astype(gs.np_float, copy=False)
        )
        self.contact_info.element_pairs.resistance.from_numpy(element_pairs_resistance.astype(gs.np_float, copy=False))
        self.contact_info.vertices.body_idx.from_numpy(surface.vertices_body_idx.astype(gs.np_int, copy=False))
        self.contact_info.vertices.tag.from_numpy(surface.vertices_tag.astype(gs.np_int, copy=False))
        self.contact_info.edges.verts_idx.from_numpy(surface.edges_verts_idx.astype(gs.np_int, copy=False))
        self.contact_info.edges.area_weight.from_numpy(surface.edges_area_weight.astype(gs.np_float, copy=False))
        self.contact_info.edges.rest_length_sq.from_numpy(surface.edges_rest_length_sq.astype(gs.np_float, copy=False))
        self.contact_info.triangles.verts_idx.from_numpy(surface.triangles_verts_idx.astype(gs.np_int, copy=False))
        self.contact_info.triangles.area_weight.from_numpy(
            surface.triangles_area_weight.astype(gs.np_float, copy=False)
        )
        self.contact_info.triangles.is_shell.from_numpy(surface.triangles_is_shell)
        if has_halfplanes:
            self.contact_info.halfplanes_geom_idx.from_numpy(np.array(halfplanes_geom_idx, dtype=gs.np_int))
            self.contact_info.halfplanes_element_idx.from_numpy(np.array(halfplanes_element_idx, dtype=gs.np_int))

        unrecorded = float(np.finfo(gs.np_float).max)
        self.contact_state.vertices_kappa.scale.from_numpy(np.ones((n_vertices, n_envs), dtype=gs.np_float))
        self.contact_state.vertices_kappa.calm.from_numpy(np.zeros((n_vertices, n_envs), dtype=gs.np_int))
        self.contact_state.vertices_kappa.frame_min_gap.from_numpy(
            np.full((n_vertices, n_envs), unrecorded, dtype=gs.np_float)
        )
        self.contact_state.vertices_kappa.iter_min_gap.from_numpy(
            np.full((n_vertices, n_envs), unrecorded, dtype=gs.np_float)
        )

        self._init_pair_capacity = INIT_PAIR_CAPACITY_PER_ENV * n_envs
        body_idx = surface.vertices_body_idx
        groups_idx = np.where(body_idx >= 0, body_idx, int(body_idx.max(initial=-1)) + 1)
        self.broad_phase = EFBroadPhase(
            n_envs,
            self.contact_info.edges.verts_idx,
            self.contact_info.triangles.verts_idx,
            groups_idx,
            surface.vertices_tag,
            self._init_pair_capacity,
            self.retire,
        )

    def set_model(self, model) -> None:
        """Register the contact model computing the energy, gradient, and Hessian of every contact stencil."""
        assert self._model is None, "ContactSystem accepts a single contact model."
        self._model = model

    def add_vertex_partition(self, n_vertices: int, *, is_screw_path: bool) -> int:
        """Register the next contiguous range of contact vertices, owned by one body system, and return its index.

        The vertices of a partition move along screw paths over a Newton step if `is_screw_path`, straight otherwise,
        the owner of a screw-path partition writing its rows of `screw_paths`.
        """
        if is_screw_path and self.screw_paths is None:
            n_contact_vertices = self.contact_info.vertices.partition_idx.shape[0]
            self.screw_paths = ScrewPaths(sizes={CONTACT_VERTICES: n_contact_vertices, ENVS: self._n_envs})
        self._partitions_n_vertices.append(n_vertices)
        self._partitions_is_screw_path.append(is_screw_path)
        return len(self._partitions_n_vertices) - 1

    def add_gradient_route(self, route) -> None:
        """Register a route adding the contact gradient of the vertices of its partition to their DOF rows.

        The route declares its partition in `route.route_config` and the triplets it writes per contact vertex in
        `route.TRIPLETS_PER_VERTEX`, and implements `func_distribute`.
        """
        self.gradient_routes.add(route)

    def add_block_route(self, route) -> None:
        """Register a route adding the contact Hessian blocks between its two partitions to their DOF rows.

        The route declares its partitions in `route.route_config` and the triplets it writes per summed block in
        `route.TRIPLETS_PER_BLOCK`, and implements `func_distribute`.
        """
        assert route.route_config.partition_a_idx <= route.route_config.partition_b_idx
        self.block_routes.add(route)

    def _alloc_pairs(self, capacity: int) -> None:
        n_partitions = len(self._partitions_n_vertices)
        self.pairs = ContactPairs(sizes={PT_PAIRS: capacity, EE_PAIRS: capacity, PARTITIONS: n_partitions})

    def build(self, stages: NewtonStages) -> None:
        """Register contact term adaptation, assembly, energy, and step filtering into the Newton stages."""
        assert self._model is not None
        n_vertices = self.contact_info.vertices.partition_idx.shape[0]
        assert sum(self._partitions_n_vertices) == n_vertices
        # Halfplanes act on the vertices of the first partition alone
        assert not self._has_halfplanes or self._n_halfplane_vertices == self._partitions_n_vertices[0]
        partitions_idx = np.repeat(np.arange(len(self._partitions_n_vertices)), self._partitions_n_vertices)
        self.contact_info.vertices.partition_idx.from_numpy(partitions_idx.astype(gs.np_int, copy=False))
        has_screw_paths = self.screw_paths is not None
        if not has_screw_paths:
            self.screw_paths = ScrewPaths(sizes={CONTACT_VERTICES: n_vertices, ENVS: self._n_envs}, unused=True)
        self.contact_config = ContactConfig(
            has_halfplanes=self._has_halfplanes,
            has_screw_paths=has_screw_paths,
            has_adhesion=self._model.has_adhesion,
            has_sticky_normals=self._has_sticky_normals,
        )
        self.partitions_info = PartitionsInfo(sizes={PARTITIONS: len(self._partitions_n_vertices)})
        partitions_end = np.cumsum(self._partitions_n_vertices)
        self.partitions_info.vertex_start.from_numpy((partitions_end - self._partitions_n_vertices).astype(gs.np_int))
        self.partitions_info.vertex_end.from_numpy(partitions_end.astype(gs.np_int))
        self.partitions_info.is_screw_path.from_numpy(np.array(self._partitions_is_screw_path, dtype=bool))
        self._alloc_pairs(self._init_pair_capacity)
        self.ensure_lagged_capacity()
        # The pair blocks grow with the pairs found (see 'grow_blocks'), the halfplane blocks being known upfront
        self._alloc_blocks(max(self._n_halfplane_vertices * self._n_envs, 1))
        stages.terms.add(self)
        stages.sorted_assembles.add(self)
        stages.energies.add(self)
        stages.step_filters.add(self)
        if self._model.has_adhesion:
            stages.state_evolutions.add(self)

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield fixed-size Data structs owned by the system (freed by Simulator.destroy)."""
        yield from iter_data(self, "contact_info")
        yield from iter_data(self, "contact_state")
        # A build interrupted before 'build' leaves the structs sized by the partitions unallocated
        if self.partitions_info is not None:
            yield from iter_data(self, "partitions_info")
        if self.screw_paths is not None:
            yield from iter_data(self, "screw_paths")
        yield from self.broad_phase.iter_fixed_data()
        yield from self._model.iter_fixed_data()

    def retire(self, struct: Data) -> None:
        """Free all state arrays of a dynamically grown struct and keep its Python shell alive until destroy()."""
        for _, array in iter_state_arrays(struct):
            qd_destroy_data(array)
        self._retired.append(struct)

    def grown_capacity(self, count: int, capacity: int) -> int:
        """Return the grown capacity for a dynamic pair or hit buffer."""
        return max(math.ceil(count * PAIR_GROW_FACTOR), capacity)

    def grow_search(self) -> None:
        """Grow broad-phase and live pair lists after a SEARCH_OVERFLOW or TRUNCATED status."""
        n_groups_hits, n_hits, n_sub_pt, n_sub_ee, n_pt, n_ee, n_truncated = (
            int(count) for count in qd_to_numpy(self.broad_phase.sub_pairs.summary)
        )
        self.broad_phase.grow(n_groups_hits, n_hits, n_sub_pt, n_sub_ee, n_truncated)
        capacity = self.pairs.pt_idx.shape[0]
        if max(n_pt, n_ee) > capacity:
            self.retire(self.pairs)
            self._alloc_pairs(self.grown_capacity(max(n_pt, n_ee), capacity))

    def ensure_lagged_capacity(self) -> None:
        """Ensure `lagged_pairs` can hold all candidate pairs from the start-of-substep unswept search."""
        capacity = self.pairs.pt_idx.shape[0]
        if self.lagged_pairs is None or self.lagged_pairs.pt_idx.shape[0] < capacity:
            if self.lagged_pairs is not None:
                self.retire(self.lagged_pairs)
            n_partitions = len(self._partitions_n_vertices)
            self.lagged_pairs = LaggedPairs(
                sizes={PT_PAIRS: capacity, EE_PAIRS: capacity, PARTITIONS: n_partitions},
                unused={ADHESION_LABEL: not self._model.has_adhesion},
            )

    def _alloc_blocks(self, capacity: int) -> None:
        if self.blocks is not None:
            self.retire(self.blocks)
        self.blocks = ContactBlocks(
            sizes={
                PARTITIONS: len(self._partitions_n_vertices),
                ContactBlocks.matrix: bcoo_matrix_sizes(capacity, block_shape=(3, 3)),
            }
        )

    def grow_blocks(self) -> None:
        """Grow the vertex-space blocks to the demand the last capacity check counted, if they fall short of it."""
        n_needed = int(qd_to_numpy(self.blocks.n_needed))
        capacity = self.blocks.matrix.triplets_row_idx.shape[0]
        if n_needed > capacity:
            self._alloc_blocks(self.grown_capacity(n_needed, capacity))

    def destroy(self) -> None:
        """Free dynamically grown buffers and clear retired struct references."""
        self.broad_phase.destroy_dynamic()
        for struct in (self.pairs, self.lagged_pairs, self.blocks):
            if struct is not None:
                self.retire(struct)
        self._retired.clear()
        if self._model is not None:
            self._model.destroy()

    # ---------------------- Coupler search & intersection stages (@qd.func) --------------

    @qd.func(requires_top_level=True)
    def func_search(
        self,
        status: qd.Tensor,
        query_tree_config: qd.template(),
        query_groups_tree_config: qd.template(),
        is_swept: qd.template(),
    ):
        """Run the 14-DOP broad phase and filter PT and EE candidate pairs."""
        func_ef_bounds_build(
            self.contact_state.vertices.pos,
            self.contact_state.vertices.displacement,
            self.screw_paths.pivot,
            self.screw_paths.rotation,
            self.contact_info.vertices.thickness,
            self.contact_info.vertices.d_hat,
            self.contact_info.edges.verts_idx,
            self.contact_info.triangles.verts_idx,
            self.broad_phase.bounds,
            self.broad_phase.groups,
            self.broad_phase.queries,
            self.broad_phase.tree,
            self.broad_phase.groups_queries,
            self.broad_phase.groups_tree,
            self.broad_phase.topology,
            self.broad_phase.tree_config,
            self.broad_phase.groups_tree_config,
            is_screw=qd.static(self.contact_config.has_screw_paths and is_swept),
            is_swept=is_swept,
        )
        func_ef_query(
            self.contact_info.vertices.d_hat,
            self.contact_info.edges.verts_idx,
            self.contact_info.triangles.verts_idx,
            self.broad_phase.bounds,
            self.broad_phase.groups,
            self.broad_phase.query_list,
            self.broad_phase.queries,
            self.broad_phase.tree,
            self.broad_phase.hits,
            self.broad_phase.groups_queries,
            self.broad_phase.groups_tree,
            self.broad_phase.groups_hits,
            self.broad_phase.sub_pairs,
            self.broad_phase.topology,
            query_tree_config,
            query_groups_tree_config,
            is_expanded=True,
        )
        for _ in range(1):
            self.pairs.n_pairs[0] = 0
            self.pairs.n_pairs[1] = 0
        for i_p, j_p in qd.ndrange(*self.pairs.n_blocks.shape):
            self.pairs.n_blocks[i_p, j_p] = 0
        func_filter_sub_pairs(
            self.broad_phase.sub_pairs.pt_idx,
            self.broad_phase.sub_pairs.n_pairs[0],
            self.pairs,
            self.contact_state,
            self.screw_paths,
            self.contact_info,
            self.contact_config,
            is_edge_edge=False,
            is_swept=is_swept,
        )
        func_filter_sub_pairs(
            self.broad_phase.sub_pairs.ee_idx,
            self.broad_phase.sub_pairs.n_pairs[1],
            self.pairs,
            self.contact_state,
            self.screw_paths,
            self.contact_info,
            self.contact_config,
            is_edge_edge=True,
            is_swept=is_swept,
        )
        for _ in range(1):
            self.broad_phase.sub_pairs.summary[0] = self.broad_phase.groups_hits.n_hits[()]
            self.broad_phase.sub_pairs.summary[1] = self.broad_phase.hits.n_hits[()]
            self.broad_phase.sub_pairs.summary[2] = self.broad_phase.sub_pairs.n_pairs[0]
            self.broad_phase.sub_pairs.summary[3] = self.broad_phase.sub_pairs.n_pairs[1]
            self.broad_phase.sub_pairs.summary[4] = self.pairs.n_pairs[0]
            self.broad_phase.sub_pairs.summary[5] = self.pairs.n_pairs[1]
            self.broad_phase.sub_pairs.summary[6] = (
                self.broad_phase.groups_hits.n_truncated[()] + self.broad_phase.hits.n_truncated[()]
            )
            is_overflow = (
                self.broad_phase.groups_hits.n_hits[()] > self.broad_phase.groups_hits.hits_idx.shape[0]
                or self.broad_phase.hits.n_hits[()] > self.broad_phase.hits.hits_idx.shape[0]
                or self.broad_phase.sub_pairs.n_pairs[0] > self.broad_phase.sub_pairs.pt_idx.shape[0]
                or self.broad_phase.sub_pairs.n_pairs[1] > self.broad_phase.sub_pairs.ee_idx.shape[0]
                or self.pairs.n_pairs[0] > self.pairs.pt_idx.shape[0]
                or self.pairs.n_pairs[1] > self.pairs.ee_idx.shape[0]
            )
            if is_overflow:
                status[()] = status[()] | int(NEWTON_STATUS.SEARCH_OVERFLOW)
            if self.broad_phase.sub_pairs.summary[6] > 0:
                status[()] = status[()] | int(NEWTON_STATUS.TRUNCATED)

    @qd.func(requires_top_level=True)
    def func_find_intersections(
        self,
        intersections: DOPBVHHits,
        query_tree_config: qd.template(),
        query_groups_tree_config: qd.template(),
    ):
        """Run unswept broad-phase queries and collect edge-triangle intersection triplets."""
        func_ef_bounds_build(
            self.contact_state.vertices.pos,
            self.contact_state.vertices.displacement,
            self.screw_paths.pivot,
            self.screw_paths.rotation,
            self.contact_info.vertices.thickness,
            self.contact_info.vertices.d_hat,
            self.contact_info.edges.verts_idx,
            self.contact_info.triangles.verts_idx,
            self.broad_phase.bounds,
            self.broad_phase.groups,
            self.broad_phase.queries,
            self.broad_phase.tree,
            self.broad_phase.groups_queries,
            self.broad_phase.groups_tree,
            self.broad_phase.topology,
            self.broad_phase.tree_config,
            self.broad_phase.groups_tree_config,
            is_screw=False,
            is_swept=False,
        )
        func_ef_query(
            self.contact_info.vertices.d_hat,
            self.contact_info.edges.verts_idx,
            self.contact_info.triangles.verts_idx,
            self.broad_phase.bounds,
            self.broad_phase.groups,
            self.broad_phase.query_list,
            self.broad_phase.queries,
            self.broad_phase.tree,
            self.broad_phase.hits,
            self.broad_phase.groups_queries,
            self.broad_phase.groups_tree,
            self.broad_phase.groups_hits,
            self.broad_phase.sub_pairs,
            self.broad_phase.topology,
            query_tree_config,
            query_groups_tree_config,
            is_expanded=False,
        )
        _func_contact_intersections(self.broad_phase.hits, intersections, self.contact_state, self.contact_info)

    # ---------------------- Newton term system protocol (@qd.func) -----------------------

    @qd.func
    def func_is_staging_short(self) -> bool:
        """Count the vertex-space blocks the next assembly writes and tell whether they outgrow their capacity."""
        PAIR_SLOTS = qd.static(10)
        n_pt = qd.min(self.pairs.n_pairs[0], self.pairs.pt_idx.shape[0])
        n_ee = qd.min(self.pairs.n_pairs[1], self.pairs.ee_idx.shape[0])
        n_fpt = qd.min(self.lagged_pairs.n_pairs[0], self.lagged_pairs.pt_idx.shape[0])
        n_fee = qd.min(self.lagged_pairs.n_pairs[1], self.lagged_pairs.ee_idx.shape[0])
        n_needed = PAIR_SLOTS * (n_pt + n_ee + n_fpt + n_fee)
        if qd.static(self.contact_config.has_halfplanes):
            n_envs = self.contact_state.vertices.pos.shape[1]
            n_needed = n_needed + n_envs * self.contact_state.halfplanes.friction_force.shape[0]
        self.blocks.n_needed[()] = n_needed
        return n_needed > self.blocks.matrix.triplets_row_idx.shape[0]

    @qd.func(requires_top_level=True)
    def func_init_solve(self, errno: qd.Tensor):
        """Compute the sticky normals, freeze substep friction pairs, sync halfplanes, and update adaptive kappa."""
        if qd.static(self.contact_config.has_sticky_normals):
            for i_v, i_b in qd.ndrange(*self.contact_state.vertices_normal.normal_norm_sum.shape):
                self.contact_state.vertices_normal.normal_sum[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)
                self.contact_state.vertices_normal.normal_norm_sum[i_v, i_b] = 0.0
            # The unnormalized normal of a face weights it by its area
            for i_t, i_b in qd.ndrange(
                self.contact_info.triangles.is_shell.shape[0], self.contact_state.vertices_normal.normal.shape[1]
            ):
                if self.contact_info.triangles.is_shell[i_t]:
                    tri = self.contact_info.triangles.verts_idx[i_t]
                    i_v1, i_v2, i_v3 = tri[0], tri[1], tri[2]
                    x1 = self.contact_state.vertices.pos_lagged[i_v1, i_b]
                    normal = (self.contact_state.vertices.pos_lagged[i_v2, i_b] - x1).cross(
                        self.contact_state.vertices.pos_lagged[i_v3, i_b] - x1
                    )
                    normal_norm = normal.norm()
                    for k in qd.static(range(3)):
                        i_v = tri[k]
                        qd.atomic_add(self.contact_state.vertices_normal.normal_sum[i_v, i_b], normal)
                        qd.atomic_add(self.contact_state.vertices_normal.normal_norm_sum[i_v, i_b], normal_norm)
            for i_v, i_b in qd.ndrange(*self.contact_state.vertices_normal.normal_norm_sum.shape):
                self.contact_state.vertices_normal.normal[i_v, i_b] = func_vertex_normal(
                    self.contact_state.vertices_normal.normal_sum[i_v, i_b],
                    self.contact_state.vertices_normal.normal_norm_sum[i_v, i_b],
                    self.contact_info.normal_norm_ratio_min[None],
                )
        _func_freeze_lagged_pairs(
            self.pairs,
            self.lagged_pairs,
            self.contact_state,
            self.contact_info,
            self.contact_config,
            self._model,
            int(NEWTON_ERROR_CODE.INVALID_INITIAL_STATE),
            errno,
        )
        if qd.static(self.contact_config.has_halfplanes):
            for i_h, i_b in qd.ndrange(*self.contact_state.halfplanes.pos.shape):
                i_g = self.contact_info.halfplanes_geom_idx[i_h]
                geom_quat = self._dyn_state.geoms.quat[i_g, i_b]
                normal = gu.qd_transform_by_quat(self._dyn_info.geoms.data[i_g][0:3], geom_quat)
                self.contact_state.halfplanes.pos[i_h, i_b] = self._dyn_state.geoms.pos[i_g, i_b]
                self.contact_state.halfplanes.normal[i_h, i_b] = normal.normalized()
            for i_v, i_h, i_b in qd.ndrange(*self.contact_state.halfplanes.friction_force.shape):
                thickness = self.contact_info.vertices.thickness[i_v]
                d_hat = self.contact_info.vertices.d_hat[i_v]
                normal = self.contact_state.halfplanes.normal[i_h, i_b]
                distance = normal.dot(
                    self.contact_state.vertices.pos_lagged[i_v, i_b] - self.contact_state.halfplanes.pos[i_h, i_b]
                )
                if not (distance > thickness):
                    qd.atomic_or(errno[i_b], int(NEWTON_ERROR_CODE.INVALID_INITIAL_STATE))
                friction_force = gs.qd_float(0.0)
                if distance < thickness + d_hat and distance > thickness:
                    i_e_v = self.contact_info.vertices.element_idx[i_v]
                    i_e_h = self.contact_info.halfplanes_element_idx[i_h]
                    resistance = self.contact_info.element_pairs.resistance[i_e_v, i_e_h]
                    friction_force = func_barrier_normal_force(distance * distance, d_hat, thickness, resistance)
                self.contact_state.halfplanes.friction_force[i_v, i_h, i_b] = friction_force
        for i_v, i_b in qd.ndrange(*self.contact_state.vertices_kappa.scale.shape):
            dt = self.contact_info.substep_dt[None]
            gap_ratio = self.contact_info.kappa_gap_ratio[None]
            n_hold = qd.max(qd.cast(qd.ceil(self.contact_info.kappa_calm_time[None] / dt), gs.qd_int), 1)
            gap = self.contact_state.vertices_kappa.frame_min_gap[i_v, i_b]
            scale = self.contact_state.vertices_kappa.scale[i_v, i_b]
            calm = self.contact_state.vertices_kappa.calm[i_v, i_b]
            if gap < gap_ratio:
                calm = 0
            elif not (gap <= self.contact_info.kappa_hysteresis[None] * gap_ratio):
                if calm < n_hold:
                    calm = calm + 1
                else:
                    scale = qd.max(scale * qd.exp(-dt / self.contact_info.kappa_relax_time[None]), 1.0)
            self.contact_state.vertices_kappa.scale[i_v, i_b] = scale
            self.contact_state.vertices_kappa.calm[i_v, i_b] = calm
            self.contact_state.vertices_kappa.frame_min_gap[i_v, i_b] = self.contact_info.min_gap_unrecorded[None]

    @qd.func(requires_top_level=True)
    def func_adapt_parameters(self, envs: NewtonEnvsState):
        """Grow per-vertex adaptive kappa inside Newton iterations and mark `envs.is_energy_dirty` if grown."""
        for i_v, i_b in qd.ndrange(*self.contact_state.vertices_kappa.scale.shape):
            if (
                envs.is_active[i_b]
                and self.contact_state.vertices_kappa.iter_min_gap[i_v, i_b] < self.contact_info.kappa_gap_ratio[None]
            ):
                scale = self.contact_state.vertices_kappa.scale[i_v, i_b]
                scale_grown = qd.min(
                    scale * self.contact_info.kappa_grow[None], self.contact_info.kappa_max_scale[None]
                )
                if scale_grown > scale:
                    self.contact_state.vertices_kappa.scale[i_v, i_b] = scale_grown
                    envs.is_energy_dirty[i_b] = True
            self.contact_state.vertices_kappa.iter_min_gap[i_v, i_b] = self.contact_info.min_gap_unrecorded[None]

    @qd.func(requires_top_level=True)
    def func_assemble(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        """Assemble halfplane, barrier, and friction terms in vertex space and sum their blocks per vertex pair."""
        PAIR_SLOTS = qd.static(10)
        n_vertices = self.contact_state.vertices.pos.shape[0]
        n_envs = self.contact_state.vertices.pos.shape[1]
        for i_v, i_b in qd.ndrange(n_vertices, n_envs):
            self.contact_state.vertices.gradient[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)
        slot_start = gs.qd_int(0)
        if qd.static(self.contact_config.has_halfplanes):
            slot_start = n_envs * self.contact_state.halfplanes.friction_force.shape[0]
        n_pt = qd.min(self.pairs.n_pairs[0], self.pairs.pt_idx.shape[0])
        n_ee = qd.min(self.pairs.n_pairs[1], self.pairs.ee_idx.shape[0])
        n_fpt = qd.min(self.lagged_pairs.n_pairs[0], self.lagged_pairs.pt_idx.shape[0])
        n_fee = qd.min(self.lagged_pairs.n_pairs[1], self.lagged_pairs.ee_idx.shape[0])
        for _ in range(1):
            func_set_n_triplets(slot_start + PAIR_SLOTS * (n_pt + n_ee + n_fpt + n_fee), self.blocks.matrix)
        if qd.static(self.contact_config.has_halfplanes):
            _func_assemble_halfplanes(self.blocks, self.contact_state, self.contact_info, self._model)
        _func_assemble_pairs(
            slot_start,
            self.pairs,
            self.lagged_pairs,
            self.blocks,
            self.contact_state,
            self.contact_info,
            self.contact_config,
            self._model,
        )
        func_sort_triplets(self.blocks.matrix)
        func_reduce_triplets(0, self.blocks.matrix, block_scalars=9)

        for i_p, j_p in qd.ndrange(*self.blocks.categories_start.shape):
            self.blocks.categories_start[i_p, j_p] = 0
            self.blocks.categories_end[i_p, j_p] = 0
        for i_entry in range(self.blocks.matrix.n_entries[()]):
            n_partitions = self.blocks.categories_start.shape[0]
            n_entries = self.blocks.matrix.n_entries[()]
            category = self.blocks.matrix.entries_row_idx[i_entry] // (n_envs * n_vertices)
            i_p = category // n_partitions
            j_p = category % n_partitions
            if i_entry == 0:
                self.blocks.categories_start[i_p, j_p] = i_entry
            elif self.blocks.matrix.entries_row_idx[i_entry - 1] // (n_envs * n_vertices) != category:
                self.blocks.categories_start[i_p, j_p] = i_entry
            if i_entry == n_entries - 1:
                self.blocks.categories_end[i_p, j_p] = i_entry + 1
            elif self.blocks.matrix.entries_row_idx[i_entry + 1] // (n_envs * n_vertices) != category:
                self.blocks.categories_end[i_p, j_p] = i_entry + 1

    @qd.func
    def func_count_blocks(self, is_bound: qd.template()) -> int:
        """Count the triplets the routes write, before the assembly as a bound or after it exactly.

        The bound (`is_bound`) counts the blocks of the current pairs before their summation, which sizes the capacity.
        The exact count reads the blocks summed by the last assembly.
        """
        n_envs = self.contact_state.vertices.pos.shape[1]
        n_triplets = gs.qd_int(0)
        for route in qd.static(self.gradient_routes.items):
            i_p = qd.static(route.route_config.partition_idx)
            n_vertices = self.partitions_info.vertex_end[i_p] - self.partitions_info.vertex_start[i_p]
            n_triplets = n_triplets + route.TRIPLETS_PER_VERTEX * n_envs * n_vertices
        for route in qd.static(self.block_routes.items):
            i_p = qd.static(route.route_config.partition_a_idx)
            j_p = qd.static(route.route_config.partition_b_idx)
            n_blocks = gs.qd_int(0)
            if qd.static(is_bound):
                n_blocks = self.pairs.n_blocks[i_p, j_p] + self.lagged_pairs.n_blocks[i_p, j_p]
                if qd.static(self.contact_config.has_halfplanes and i_p == 0 and j_p == 0):
                    n_halfplane_vertices = self.contact_state.halfplanes.friction_force.shape[0]
                    n_blocks = n_blocks + n_envs * n_halfplane_vertices
            else:
                n_blocks = self.blocks.categories_end[i_p, j_p] - self.blocks.categories_start[i_p, j_p]
            n_triplets = n_triplets + route.TRIPLETS_PER_BLOCK * n_blocks
        return n_triplets

    @qd.func(requires_top_level=True)
    def func_write_blocks(self, triplet_start: int, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        """Route the contact gradient and the summed vertex-space blocks of the last assembly to the DOF rows."""
        n_envs = self.contact_state.vertices.pos.shape[1]
        i_triplet = triplet_start
        for route in qd.static(self.gradient_routes.items):
            i_part = qd.static(route.route_config.partition_idx)
            vertex_start = self.partitions_info.vertex_start[i_part]
            vertex_end = self.partitions_info.vertex_end[i_part]
            route.func_distribute(
                vertex_start, vertex_end, i_triplet, newton_rows, self.contact_state, self.contact_info
            )
            i_triplet = i_triplet + route.TRIPLETS_PER_VERTEX * n_envs * (vertex_end - vertex_start)
        for route in qd.static(self.block_routes.items):
            i_p = qd.static(route.route_config.partition_a_idx)
            j_p = qd.static(route.route_config.partition_b_idx)
            entry_start = self.blocks.categories_start[i_p, j_p]
            entry_end = self.blocks.categories_end[i_p, j_p]
            route.func_distribute(
                entry_start, entry_end, i_triplet, newton_rows, self.blocks, self.contact_state, self.contact_info
            )
            i_triplet = i_triplet + route.TRIPLETS_PER_BLOCK * (entry_end - entry_start)

    @qd.func(requires_top_level=True)
    def func_eval_energy(self, energies: qd.Tensor, envs_mask: qd.Tensor):
        """Accumulate per-environment contact barrier and friction energies into `energies`."""
        BLOCK_DIM = qd.static(256)
        n_envs = self.contact_state.vertices.pos.shape[1]
        if qd.static(self.contact_config.has_halfplanes):
            n_hp = self.contact_state.halfplanes.friction_force.shape[0]
            n_total_hp = n_envs * n_hp
            qd.loop_config(block_dim=BLOCK_DIM)
            for i_blk, tid in qd.ndrange((n_total_hp + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
                i_th = i_blk * BLOCK_DIM + tid
                i_b_key = gs.qd_int(-1)
                energy = gs.qd_float(0.0)
                if i_th < n_total_hp:
                    i_b = i_th // n_hp
                    i_v = i_th % n_hp
                    if envs_mask[i_b] and not self.contact_state.vertices.is_fixed[i_v, i_b]:
                        i_b_key = i_b
                        energy, _gradient, _hessian = self._model.func_halfplanes_terms(
                            i_v, i_b, self.contact_state, self.contact_info, is_assembly=False
                        )
                func_add_by_key(i_b_key, energy, energies)

        n_pt = qd.min(self.pairs.n_pairs[0], self.pairs.pt_idx.shape[0])
        n_ee = qd.min(self.pairs.n_pairs[1], self.pairs.ee_idx.shape[0])
        n_fpt = qd.min(self.lagged_pairs.n_pairs[0], self.lagged_pairs.pt_idx.shape[0])
        n_fee = qd.min(self.lagged_pairs.n_pairs[1], self.lagged_pairs.ee_idx.shape[0])
        n_total = n_pt + n_ee + n_fpt + n_fee
        qd.loop_config(block_dim=BLOCK_DIM)
        for i_blk, tid in qd.ndrange((n_total + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
            i_pair = i_blk * BLOCK_DIM + tid
            i_b_key = gs.qd_int(-1)
            energy = gs.qd_float(0.0)
            if i_pair < n_total:
                pair = qd.Vector.zero(gs.qd_int, 3)
                flag = gs.qd_int(0)
                normal_force = gs.qd_float(0.0)
                beta = gs.qd_float(0.0)
                is_edge_edge = False
                is_friction = False
                if i_pair < n_pt:
                    pair = self.pairs.pt_idx[i_pair]
                elif i_pair < n_pt + n_ee:
                    is_edge_edge = True
                    pair = self.pairs.ee_idx[i_pair - n_pt]
                elif i_pair < n_pt + n_ee + n_fpt:
                    is_friction = True
                    i_loc = i_pair - n_pt - n_ee
                    pair = self.lagged_pairs.pt_idx[i_loc]
                    flag = self.lagged_pairs.pt_flag[i_loc]
                    normal_force = self.lagged_pairs.pt_normal_force[i_loc]
                    if qd.static(self.contact_config.has_adhesion):
                        beta = self.lagged_pairs.pt_beta[i_loc]
                else:
                    is_edge_edge = True
                    is_friction = True
                    i_loc = i_pair - n_pt - n_ee - n_fpt
                    pair = self.lagged_pairs.ee_idx[i_loc]
                    flag = self.lagged_pairs.ee_flag[i_loc]
                    normal_force = self.lagged_pairs.ee_normal_force[i_loc]
                i_b = pair[0]
                if envs_mask[i_b]:
                    i_b_key = i_b
                    _verts_idx, _flag, _is_active, _gap, energy, _gradient, _hessian = self._model.func_pair_terms(
                        i_b,
                        pair[1],
                        pair[2],
                        flag,
                        normal_force,
                        beta,
                        self.contact_state,
                        self.contact_info,
                        is_assembly=False,
                        is_edge_edge=is_edge_edge,
                        is_friction=is_friction,
                    )
            func_add_by_key(i_b_key, energy, energies)

    @qd.func(requires_top_level=True)
    def func_evolve(self, envs: NewtonEnvsState, errno: qd.Tensor):
        """Evolve the history of the contact model with the state of the substep once it is committed."""
        self._model.func_evolve(self.lagged_pairs, self.contact_state, self.contact_info, errno)

    @qd.func(requires_top_level=True)
    def func_filter_step(self, envs_mask: qd.Tensor, alpha_max: qd.Tensor):
        """Bound per-environment `alpha_max` by conservative CCD of halfplanes, PT, and EE pairs."""
        if qd.static(self.contact_config.has_halfplanes):
            for i_v, i_h, i_b in qd.ndrange(*self.contact_state.halfplanes.friction_force.shape):
                if envs_mask[i_b]:
                    eta = self.contact_info.ccd_eta[None]
                    x = self.contact_state.vertices.pos[i_v, i_b]
                    displacement = self.contact_state.vertices.displacement[i_v, i_b]
                    thickness = self.contact_info.vertices.thickness[i_v]
                    normal = self.contact_state.halfplanes.normal[i_h, i_b]
                    plane_pos = self.contact_state.halfplanes.pos[i_h, i_b]
                    band = self.contact_info.vertices.d_hat[i_v] + thickness
                    if func_is_point_halfplane_in_reach(
                        x, x + displacement, plane_pos, normal, inflation=0.0, band=band
                    ):
                        toi, is_bounding = func_point_halfplane_ccd(x, displacement, plane_pos, normal, eta, thickness)
                        if is_bounding and qd_isfinite(toi) and toi < 1.0:
                            qd.atomic_min(alpha_max[i_b], toi)
        for i_kind in qd.static(range(2)):
            is_edge_edge = qd.static(i_kind == 1)
            N_A = qd.static(2 if is_edge_edge else 1)
            n_pairs = qd.min(
                self.pairs.n_pairs[i_kind],
                self.pairs.ee_idx.shape[0] if qd.static(is_edge_edge) else self.pairs.pt_idx.shape[0],
            )
            for i_pair in range(n_pairs):
                pair = qd.Vector.zero(gs.qd_int, 3)
                if qd.static(is_edge_edge):
                    pair = self.pairs.ee_idx[i_pair]
                else:
                    pair = self.pairs.pt_idx[i_pair]
                i_b = pair[0]
                if envs_mask[i_b]:
                    verts_idx, _d_hat, thickness, _, _, _ = func_pair_parameters(
                        pair[1], pair[2], self.contact_info, is_edge_edge
                    )
                    x = func_stencil_positions(i_b, verts_idx, self.contact_state.vertices.pos)
                    displacement = func_stencil_positions(i_b, verts_idx, self.contact_state.vertices.displacement)
                    points_a, points_b = func_split_stencil(x, is_edge_edge)
                    displacements_a, displacements_b = func_split_stencil(displacement, is_edge_edge)
                    eta = self.contact_info.ccd_eta[None]
                    toc = gs.qd_float(1.0)
                    is_screw = False
                    if qd.static(self.contact_config.has_screw_paths):
                        i_v_a = verts_idx[0]
                        i_v_b = verts_idx[N_A]
                        i_p_a = self.contact_info.vertices.partition_idx[i_v_a]
                        i_p_b = self.contact_info.vertices.partition_idx[i_v_b]
                        is_screw_a = self.partitions_info.is_screw_path[i_p_a]
                        is_screw_b = self.partitions_info.is_screw_path[i_p_b]
                        is_screw = is_screw_a or is_screw_b
                        if is_screw:
                            # A side moving straight turns about its own first vertex by a zero rotation
                            rotation_a = qd.Vector.zero(gs.qd_float, 3)
                            pivot_a = self.contact_state.vertices.pos[i_v_a, i_b]
                            pivot_displacement_a = self.contact_state.vertices.displacement[i_v_a, i_b]
                            if is_screw_a:
                                rotation_a = self.screw_paths.rotation[i_v_a, i_b]
                                pivot_a = self.screw_paths.pivot[i_v_a, i_b]
                                pivot_displacement_a = self.screw_paths.pivot_displacement[i_v_a, i_b]
                            rotation_b = qd.Vector.zero(gs.qd_float, 3)
                            pivot_b = self.contact_state.vertices.pos[i_v_b, i_b]
                            pivot_displacement_b = self.contact_state.vertices.displacement[i_v_b, i_b]
                            if is_screw_b:
                                rotation_b = self.screw_paths.rotation[i_v_b, i_b]
                                pivot_b = self.screw_paths.pivot[i_v_b, i_b]
                                pivot_displacement_b = self.screw_paths.pivot_displacement[i_v_b, i_b]
                            _flag, distance_sq, _ = func_flagged_distance_sq(x, self.contact_info, is_edge_edge)
                            toc_screw, _n_iters, _status = func_screw_ccd(
                                points_a,
                                displacements_a,
                                rotation_a,
                                pivot_a,
                                pivot_displacement_a,
                                points_b,
                                displacements_b,
                                rotation_b,
                                pivot_b,
                                pivot_displacement_b,
                                t_start=0.0,
                                t_end=1.0,
                                distance_start=qd.sqrt(distance_sq),
                                eta=eta,
                                thickness=thickness,
                                max_iters=self.contact_info.ccd_max_iterations[None],
                                is_same_rigid_motion=False,
                            )
                            toc = toc_screw
                    if not is_screw:
                        toc = func_directional_ccd(
                            points_a,
                            points_b,
                            displacements_a,
                            displacements_b,
                            eta,
                            thickness,
                            self.contact_info.ccd_max_iterations[None],
                        )
                    qd.atomic_min(alpha_max[i_b], toc)
