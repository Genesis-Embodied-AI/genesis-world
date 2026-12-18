"""Incremental potential contact (IPC) term system for cloth and rigid contact surfaces."""

import math
from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.ipc.barrier import (
    func_barrier,
    func_barrier_gradient_hessian,
    func_barrier_normal_force,
    func_mollified_barrier,
    func_mollified_barrier_gradient_hessian,
    func_point_halfplane_barrier_gradient_hessian,
)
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
from genesis.engine.ipc.friction import (
    func_edge_edge_friction_frame,
    func_friction_energy,
    func_friction_gradient_hessian,
    func_point_edge_friction_frame,
    func_point_halfplane_friction_frame,
    func_point_point_friction_frame,
    func_point_triangle_friction_frame,
)
from genesis.engine.ipc.intersection import func_is_edge_triangle_intersecting
from genesis.engine.numerics.bcoo import func_add_by_key, func_write_triplet
from genesis.engine.numerics.newton import NEWTON_ERROR_CODE, NEWTON_STATUS, NewtonEnvsState, NewtonStages
from genesis.engine.numerics.newton_rows import NewtonRowsState, func_add_vec3
from genesis.engine.solvers.rigid.data import DynInfo, DynState
from genesis.options.solvers import NativeIPCCouplerOptions
from genesis.utils.data import (
    ENVS,
    Config,
    ConfigItem,
    Data,
    DataItem,
    DataKind,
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
HALFPLANE_VERTICES = Size("halfplane_vertices")
HALFPLANES = Size("halfplanes")
PT_PAIRS = Size("pt_pairs")
EE_PAIRS = Size("ee_pairs")

HALFPLANES_LABEL = "halfplanes"
RIGID_VERTICES_LABEL = "rigid_vertices"

# Internal defaults hidden from NativeIPCCouplerOptions
INIT_PAIR_CAPACITY_PER_ENV = 1024
PAIR_GROW_FACTOR = 1.5
PAIR_TRIPLETS = 10
RIGID_POINT_PAIR_TRIPLETS = 15


class SurfacePrimitives(NamedTuple):
    """Contact primitives published into the shared contact surface at build time."""

    vertices_thickness: np.ndarray
    vertices_d_hat: np.ndarray
    vertices_area_weight: np.ndarray
    vertices_resistance: np.ndarray
    vertices_friction_mu: np.ndarray
    vertices_body_idx: np.ndarray
    vertices_tag: np.ndarray
    vertices_is_rigid: np.ndarray
    edges_verts_idx: np.ndarray
    edges_area_weight: np.ndarray
    edges_rest_length_sq: np.ndarray
    triangles_verts_idx: np.ndarray
    triangles_area_weight: np.ndarray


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
    has_moving_rigid_vertices: bool


class VerticesInfo(Data, kind=DataKind.CONSTANT, shape=(CONTACT_VERTICES,)):
    """Constant parameters of the shared contact vertices."""

    thickness: qd.Tensor = field(float)
    d_hat: qd.Tensor = field(float)
    area_weight: qd.Tensor = field(float)
    resistance: qd.Tensor = field(float)
    friction_mu: qd.Tensor = field(float)
    body_idx: qd.Tensor = field(int)
    tag: qd.Tensor = field(int)
    is_rigid: qd.Tensor = field(bool)


class EdgesInfo(Data, kind=DataKind.CONSTANT, shape=(CONTACT_EDGES,)):
    """Constant parameters of the shared contact edges."""

    verts_idx: qd.Tensor = field((int, 2))
    area_weight: qd.Tensor = field(float)
    rest_length_sq: qd.Tensor = field(float)


class TrianglesInfo(Data, kind=DataKind.CONSTANT, shape=(CONTACT_TRIANGLES,)):
    """Constant parameters of the shared contact triangles."""

    verts_idx: qd.Tensor = field((int, 3))
    area_weight: qd.Tensor = field(float)


class ContactVertices(Data, kind=DataKind.SCRATCH, shape=(CONTACT_VERTICES, ENVS)):
    """Per-environment contact vertex positions, sweeps, fixed flags, and Newton scalar DOF indices."""

    pos: qd.Tensor = field((float, 3))
    pos_lagged: qd.Tensor = field((float, 3))
    displacement: qd.Tensor = field((float, 3))
    is_fixed: qd.Tensor = field(bool)
    dof_idx: qd.Tensor = field(int)
    pivot: qd.Tensor = field((float, 3), labels=RIGID_VERTICES_LABEL)
    pivot_displacement: qd.Tensor = field((float, 3), labels=RIGID_VERTICES_LABEL)
    rotation: qd.Tensor = field((float, 3), labels=RIGID_VERTICES_LABEL)
    gradient: qd.Tensor = field((float, 3), labels=RIGID_VERTICES_LABEL)


class Halfplanes(Data, kind=DataKind.SCRATCH, shape=(HALFPLANES, ENVS)):
    """Fixed scene planes and their lagged normal forces for friction against cloth vertices."""

    pos: qd.Tensor = field((float, 3))
    normal: qd.Tensor = field((float, 3))
    friction_force: qd.Tensor = field(float, shape=(HALFPLANE_VERTICES, HALFPLANES, ENVS))


class VerticesKappa(Data, kind=DataKind.STATE, shape=(CONTACT_VERTICES, ENVS)):
    """Per-vertex adaptive contact stiffness state."""

    scale: qd.Tensor = field(float)
    calm: qd.Tensor = field(int)
    frame_min_gap: qd.Tensor = field(float)
    iter_min_gap: qd.Tensor = field(float)


class ContactState(Data, kind=DataKind.STATE):
    """Runtime state and scratch of IPC contact."""

    halfplanes: Halfplanes = field(labels=HALFPLANES_LABEL)
    vertices_kappa: VerticesKappa
    vertices: ContactVertices


class ContactInfo(Data, kind=DataKind.CONSTANT):
    """Scalar model parameters and shared topology of IPC contact."""

    halfplanes_geom_idx: qd.Tensor = field(int, shape=(HALFPLANES,), labels=HALFPLANES_LABEL)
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
    vertices: VerticesInfo
    edges: EdgesInfo
    triangles: TrianglesInfo


class ContactPairs(Data, kind=DataKind.SCRATCH):
    """Candidate point-triangle (PT) and edge-edge (EE) pairs of the broad phase."""

    pt_idx: qd.Tensor = field((int, 3), shape=(PT_PAIRS,), ndarray=True)
    pt_flag: qd.Tensor = field(int, shape=(PT_PAIRS,), ndarray=True)
    ee_idx: qd.Tensor = field((int, 3), shape=(EE_PAIRS,), ndarray=True)
    ee_flag: qd.Tensor = field(int, shape=(EE_PAIRS,), ndarray=True)
    n_pairs: qd.Tensor = field(int, shape=(2,), ndarray=True)


class FrictionPairs(Data, kind=DataKind.SCRATCH):
    """Substep-lagged friction pairs and their barrier normal forces."""

    pt_idx: qd.Tensor = field((int, 3), shape=(PT_PAIRS,), ndarray=True)
    pt_flag: qd.Tensor = field(int, shape=(PT_PAIRS,), ndarray=True)
    pt_normal_force: qd.Tensor = field(float, shape=(PT_PAIRS,), ndarray=True)
    ee_idx: qd.Tensor = field((int, 3), shape=(EE_PAIRS,), ndarray=True)
    ee_flag: qd.Tensor = field(int, shape=(EE_PAIRS,), ndarray=True)
    ee_normal_force: qd.Tensor = field(float, shape=(EE_PAIRS,), ndarray=True)
    n_pairs: qd.Tensor = field(int, shape=(2,), ndarray=True)


# ------------------------------------------------------------------------------------
# ---------------------------------- stencil helpers ---------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def func_pair_parameters(i_prim_a: int, i_prim_b: int, contact_info: ContactInfo, is_edge_edge: bool):
    """Return the 4-vertex stencil and barrier/friction parameters of a PT or EE pair."""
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
    i_v_a = verts_idx[0]
    i_v_b = qd.select(is_edge_edge, verts_idx[2], verts_idx[1])
    resistance_a = contact_info.vertices.resistance[i_v_a]
    resistance_b = contact_info.vertices.resistance[i_v_b]
    resistance = qd.max(resistance_a, resistance_b)
    if resistance_a > 0.0 and resistance_b > 0.0:
        resistance = 0.5 * (resistance_a + resistance_b)
    friction_mu = 0.5 * (contact_info.vertices.friction_mu[i_v_a] + contact_info.vertices.friction_mu[i_v_b])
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
def func_pair_barrier(
    x: qd.types.matrix(4, 3),
    mollifier_threshold: float,
    d_hat: float,
    thickness: float,
    kappa: float,
    contact_info: ContactInfo,
    is_edge_edge: bool,
    is_assembly: qd.template(),
):
    """Compute the barrier energy (and gradient/PSD Hessian when `is_assembly`) of a PT or EE stencil."""
    flag, distance_sq, distance_sq_gradient = func_flagged_distance_sq(x, contact_info, is_edge_edge)
    is_active = distance_sq > thickness * thickness and distance_sq < (d_hat + thickness) * (d_hat + thickness)
    energy = gs.qd_float(0.0)
    gradient = qd.Vector.zero(gs.qd_float, 12)
    hessian = qd.Matrix.zero(gs.qd_float, 12, 12)
    gap = gs.qd_float(0.0)
    if is_active:
        is_mollified = False
        cross_norm_sq = gs.qd_float(0.0)
        if is_edge_edge:
            cross_norm_sq = (x[1, :] - x[0, :]).cross(x[3, :] - x[2, :]).norm_sqr()
            is_mollified = cross_norm_sq < mollifier_threshold
        if is_mollified:
            energy = func_mollified_barrier(distance_sq, cross_norm_sq, mollifier_threshold, d_hat, thickness, kappa)
            if qd.static(is_assembly):
                gradient, hessian = func_mollified_barrier_gradient_hessian(
                    flag,
                    x[0, :],
                    x[1, :],
                    x[2, :],
                    x[3, :],
                    distance_sq,
                    distance_sq_gradient,
                    mollifier_threshold,
                    d_hat,
                    thickness,
                    kappa,
                    contact_info.projection_rank_tolerance[None],
                    contact_info.projection_eigen_tolerance[None],
                    contact_info.projection_max_sweeps[None],
                )
        else:
            energy, _, _ = func_barrier(distance_sq, d_hat, thickness, kappa)
            if qd.static(is_assembly):
                gradient, hessian = func_barrier_gradient_hessian(
                    distance_sq, distance_sq_gradient, d_hat, thickness, kappa, contact_info.hessian_clamp_ratio[None]
                )
        gap = (qd.sqrt(distance_sq) - thickness) / d_hat
    return flag, is_active, gap, energy, gradient, hessian


@qd.func
def func_flagged_friction_frame(flag: int, x_lagged: qd.types.matrix(4, 3), is_edge_edge: bool):
    """Compute the tangent basis and 4 vertex weights of a lagged friction stencil."""
    x1, x2, x3, x4 = x_lagged[0, :], x_lagged[1, :], x_lagged[2, :], x_lagged[3, :]
    n_active = qd.math.popcnt(flag)
    basis = qd.Matrix.zero(gs.qd_float, 3, 2)
    weights = qd.Vector.zero(gs.qd_float, 4)
    if n_active == 4:
        if is_edge_edge:
            basis, weights = func_edge_edge_friction_frame(x1, x2, x3, x4)
        else:
            basis, weights = func_point_triangle_friction_frame(x1, x2, x3, x4)
    else:
        i_v_point, i_v_lo, i_v_hi = 0, 1, 1
        if is_edge_edge:
            i_va = 0 if flag & 0x1 else 1
            i_vb = 2 if flag & 0x4 else 3
            is_point_on_a = (flag & 0x3) != 0x3
            i_v_point = i_va if is_point_on_a else i_vb
            i_v_lo = 2 if is_point_on_a else 0
            i_v_hi = i_v_lo + 1
            if n_active == 2:
                i_v_point = i_va
                i_v_lo = i_vb
        else:
            i_v_lo = 1 if flag & 0x2 else (2 if flag & 0x4 else 3)
            i_v_hi = 3 if flag & 0x8 else (2 if flag & 0x4 else 1)
        point = qd.select(i_v_point == 0, x1, qd.select(i_v_point == 1, x2, qd.select(i_v_point == 2, x3, x4)))
        v_lo = qd.select(i_v_lo == 0, x1, qd.select(i_v_lo == 1, x2, qd.select(i_v_lo == 2, x3, x4)))
        v_hi = qd.select(i_v_hi == 0, x1, qd.select(i_v_hi == 1, x2, qd.select(i_v_hi == 2, x3, x4)))
        if n_active == 3:
            basis_pe, weights_pe = func_point_edge_friction_frame(point, v_lo, v_hi)
            basis = basis_pe
            for k in qd.static(range(4)):
                weights[k] = qd.select(
                    k == i_v_point,
                    weights_pe[0],
                    qd.select(k == i_v_lo, weights_pe[1], qd.select(k == i_v_hi, weights_pe[2], 0.0)),
                )
        else:
            basis_pp, weights_pp = func_point_point_friction_frame(point, v_lo)
            basis = basis_pp
            for k in qd.static(range(4)):
                weights[k] = qd.select(k == i_v_point, weights_pp[0], qd.select(k == i_v_lo, weights_pp[1], 0.0))
    return basis, weights


@qd.func
def func_pair_terms(
    i_b: int,
    i_a_prim: int,
    i_b_prim: int,
    flag_lagged: int,
    normal_force: float,
    contact_state: ContactState,
    contact_info: ContactInfo,
    is_assembly: qd.template(),
    is_edge_edge: bool,
    is_friction: bool,
):
    """Compute barrier or friction energy, gradient, and PSD Hessian of a single PT or EE pair."""
    verts_idx, d_hat, thickness, area_weight, resistance, friction_mu = func_pair_parameters(
        i_a_prim, i_b_prim, contact_info, is_edge_edge
    )
    kappa_scale = func_kappa_scale(i_b, verts_idx, contact_state)
    x = func_stencil_positions(i_b, verts_idx, contact_state.vertices.pos)
    flag, is_active, gap = gs.qd_int(0), False, gs.qd_float(0.0)
    energy = gs.qd_float(0.0)
    gradient = qd.Vector.zero(gs.qd_float, 12)
    hessian = qd.Matrix.zero(gs.qd_float, 12, 12)
    if is_friction:
        x_lagged = func_stencil_positions(i_b, verts_idx, contact_state.vertices.pos_lagged)
        basis, weights = func_flagged_friction_frame(flag_lagged, x_lagged, is_edge_edge)
        eps_vh = contact_info.friction_eps_v[None] * contact_info.substep_dt[None]
        force = kappa_scale * normal_force
        energy = func_friction_energy(basis, weights, x - x_lagged, force, friction_mu, eps_vh)
        if qd.static(is_assembly):
            gradient, hessian = func_friction_gradient_hessian(basis, weights, x - x_lagged, force, friction_mu, eps_vh)
    else:
        mollifier_threshold = gs.qd_float(0.0)
        if is_edge_edge:
            mollifier_threshold = (
                contact_info.mollifier_ratio[None]
                * contact_info.edges.rest_length_sq[i_a_prim]
                * contact_info.edges.rest_length_sq[i_b_prim]
            )
        flag, is_active, gap, energy, gradient, hessian = func_pair_barrier(
            x,
            mollifier_threshold,
            d_hat,
            thickness,
            resistance * kappa_scale,
            contact_info,
            is_edge_edge,
            is_assembly,
        )
    dt = contact_info.substep_dt[None]
    scale = dt * dt * area_weight
    return verts_idx, flag, is_active, gap, scale * energy, scale * gradient, scale * hessian


@qd.func
def func_halfplanes_terms(
    i_v: int,
    i_b: int,
    contact_state: ContactState,
    contact_info: ContactInfo,
    is_assembly: qd.template(),
):
    """Compute barrier and friction terms of a vertex against all fixed scene halfplanes."""
    x = contact_state.vertices.pos[i_v, i_b]
    x_lagged = contact_state.vertices.pos_lagged[i_v, i_b]
    thickness = contact_info.vertices.thickness[i_v]
    d_hat = contact_info.vertices.d_hat[i_v]
    kappa_scale = contact_state.vertices_kappa.scale[i_v, i_b]
    kappa = kappa_scale * contact_info.vertices.resistance[i_v]
    friction_mu = contact_info.vertices.friction_mu[i_v]
    eps_vh = contact_info.friction_eps_v[None] * contact_info.substep_dt[None]
    energy = gs.qd_float(0.0)
    gradient = qd.Vector.zero(gs.qd_float, 3)
    hessian = qd.Matrix.zero(gs.qd_float, 3, 3)
    for i_h in range(contact_state.halfplanes.pos.shape[0]):
        normal = contact_state.halfplanes.normal[i_h, i_b]
        distance = normal.dot(x - contact_state.halfplanes.pos[i_h, i_b])
        if distance > thickness and distance < thickness + d_hat:
            barrier, _, _ = func_barrier(distance * distance, d_hat, thickness, kappa)
            energy = energy + barrier
            if qd.static(is_assembly):
                gradient_pair, hessian_pair = func_point_halfplane_barrier_gradient_hessian(
                    distance, normal, d_hat, thickness, kappa
                )
                gradient = gradient + gradient_pair
                hessian = hessian + hessian_pair
                gap = (distance - thickness) / d_hat
                qd.atomic_min(contact_state.vertices_kappa.frame_min_gap[i_v, i_b], gap)
                qd.atomic_min(contact_state.vertices_kappa.iter_min_gap[i_v, i_b], gap)
        friction_force = contact_state.halfplanes.friction_force[i_v, i_h, i_b]
        if friction_force > 0.0:
            basis, weights = func_point_halfplane_friction_frame(normal)
            displacements = qd.Matrix.rows([x - x_lagged])
            force = kappa_scale * friction_force
            energy = energy + func_friction_energy(basis, weights, displacements, force, friction_mu, eps_vh)
            if qd.static(is_assembly):
                gradient_pair, hessian_pair = func_friction_gradient_hessian(
                    basis, weights, displacements, force, friction_mu, eps_vh
                )
                gradient = gradient + gradient_pair
                hessian = hessian + hessian_pair
    dt = contact_info.substep_dt[None]
    scale = dt * dt * contact_info.vertices.area_weight[i_v] * d_hat
    return scale * energy, scale * gradient, scale * hessian


@qd.func
def func_add_point_terms(
    i_b: int,
    triplet_start: int,
    verts_idx: qd.types.vector(4, qd.i32),
    gradient: qd.types.vector(12),
    hessian: qd.types.matrix(12, 12),
    newton_rows: NewtonRowsState,
    contact_state: ContactState,
):
    """Scatter gradient and upper-triangular 3x3 Hessian blocks of a 4-vertex stencil to Newton DOFs."""
    is_fixed = qd.Vector.zero(gs.qd_int, 4)
    dofs = qd.Vector.zero(gs.qd_int, 4)
    for k in qd.static(range(4)):
        i_v = verts_idx[k]
        is_fixed[k] = gs.qd_int(contact_state.vertices.is_fixed[i_v, i_b])
        dofs[k] = contact_state.vertices.dof_idx[i_v, i_b]
    for k in qd.static(range(4)):
        if is_fixed[k] == 0:
            i_dof = dofs[k]
            func_add_vec3(newton_rows.gradient, i_dof, gradient[3 * k : 3 * k + 3])
    i_pair = 0
    for i in qd.static(range(4)):
        for j in qd.static(range(i, 4)):
            block = hessian[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
            if is_fixed[i] != 0 or is_fixed[j] != 0:
                block = qd.Matrix.zero(gs.qd_float, 3, 3)
            func_write_triplet(triplet_start + i_pair, dofs[i], dofs[j], block, newton_rows.matrix, is_symmetric=True)
            i_pair += 1


@qd.func
def func_add_rigid_side_terms(
    i_b: int,
    triplet_start: int,
    rigid_start: int,
    rigid_end: int,
    verts_idx: qd.types.vector(4, qd.i32),
    gradient: qd.types.vector(12),
    hessian: qd.types.matrix(12, 12),
    newton_rows: NewtonRowsState,
    contact_state: ContactState,
):
    """Scatter stencil terms when vertices `[rigid_start, rigid_end)` belong to a moving rigid proxy."""
    is_fixed = qd.Vector.zero(gs.qd_int, 4)
    dofs = qd.Vector.zero(gs.qd_int, 4)
    for k in qd.static(range(4)):
        i_v = verts_idx[k]
        is_fixed[k] = gs.qd_int(contact_state.vertices.is_fixed[i_v, i_b])
        dofs[k] = contact_state.vertices.dof_idx[i_v, i_b]
    i_v_owner = verts_idx[0]
    is_owner_fixed = is_fixed[0] != 0
    i_dof_owner = dofs[0]
    for k in qd.static(range(4)):
        if k == rigid_start:
            i_v_owner = verts_idx[k]
            is_owner_fixed = is_fixed[k] != 0
            i_dof_owner = dofs[k]
    pivot = contact_state.vertices.pivot[i_v_owner, i_b]
    levers = qd.Matrix.zero(gs.qd_float, 4, 3)
    for k in qd.static(range(4)):
        i_v = verts_idx[k]
        levers[k, :] = contact_state.vertices.pos[i_v, i_b] - pivot
    for k in qd.static(range(4)):
        if is_fixed[k] == 0:
            gradient_k = gradient[3 * k : 3 * k + 3]
            if k >= rigid_start and k < rigid_end:
                i_v = verts_idx[k]
                qd.atomic_add(contact_state.vertices.gradient[i_v, i_b], gradient_k)
            else:
                i_dof = dofs[k]
                func_add_vec3(newton_rows.gradient, i_dof, gradient_k)
    i_triplet = triplet_start
    for i in qd.static(range(4)):
        is_point_i = i < rigid_start or i >= rigid_end
        for j in qd.static(range(i, 4)):
            if is_point_i and (j < rigid_start or j >= rigid_end):
                block = hessian[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
                if is_fixed[i] != 0 or is_fixed[j] != 0:
                    block = qd.Matrix.zero(gs.qd_float, 3, 3)
                func_write_triplet(i_triplet, dofs[i], dofs[j], block, newton_rows.matrix, is_symmetric=True)
                i_triplet += 1
    for i in qd.static(range(4)):
        if i < rigid_start or i >= rigid_end:
            block_t = qd.Matrix.zero(gs.qd_float, 3, 3)
            block_r = qd.Matrix.zero(gs.qd_float, 3, 3)
            for j in qd.static(range(4)):
                if j >= rigid_start and j < rigid_end:
                    block = hessian[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
                    block_t = block_t + block
                    block_r = block_r - block @ gu.qd_vec_to_skew(levers[j, :])
            if is_fixed[i] != 0 or is_owner_fixed:
                block_t = qd.Matrix.zero(gs.qd_float, 3, 3)
                block_r = qd.Matrix.zero(gs.qd_float, 3, 3)
            func_write_triplet(i_triplet, dofs[i], i_dof_owner, block_t, newton_rows.matrix, is_symmetric=True)
            func_write_triplet(i_triplet + 1, dofs[i], i_dof_owner + 3, block_r, newton_rows.matrix, is_symmetric=True)
            i_triplet += 2
    owner_tt = qd.Matrix.zero(gs.qd_float, 3, 3)
    owner_tr = qd.Matrix.zero(gs.qd_float, 3, 3)
    owner_rr = qd.Matrix.zero(gs.qd_float, 3, 3)
    for i in qd.static(range(4)):
        if i >= rigid_start and i < rigid_end:
            skew_i = gu.qd_vec_to_skew(levers[i, :])
            for j in qd.static(range(4)):
                if j >= rigid_start and j < rigid_end:
                    skew_j = gu.qd_vec_to_skew(levers[j, :])
                    block = hessian[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
                    owner_tt = owner_tt + block
                    owner_tr = owner_tr - block @ skew_j
                    owner_rr = owner_rr - skew_i @ block @ skew_j
    if is_owner_fixed:
        owner_tt = qd.Matrix.zero(gs.qd_float, 3, 3)
        owner_tr = qd.Matrix.zero(gs.qd_float, 3, 3)
        owner_rr = qd.Matrix.zero(gs.qd_float, 3, 3)
    func_write_triplet(i_triplet, i_dof_owner, i_dof_owner, owner_tt, newton_rows.matrix, is_symmetric=True)
    func_write_triplet(i_triplet + 1, i_dof_owner, i_dof_owner + 3, owner_tr, newton_rows.matrix, is_symmetric=True)
    func_write_triplet(i_triplet + 2, i_dof_owner + 3, i_dof_owner + 3, owner_rr, newton_rows.matrix, is_symmetric=True)


@qd.func
def func_add_pair_terms(
    i_b: int,
    triplet_start: int,
    verts_idx: qd.types.vector(4, qd.i32),
    gradient: qd.types.vector(12),
    hessian: qd.types.matrix(12, 12),
    newton_rows: NewtonRowsState,
    contact_state: ContactState,
    contact_info: ContactInfo,
    has_moving_rigid: qd.template(),
    is_edge_edge: bool,
):
    """Scatter barrier or friction terms of a PT or EE pair into Newton DOFs."""
    PAIR_SLOTS = qd.static(10)
    RIGID_POINT_SLOTS = qd.static(15)
    if qd.static(not has_moving_rigid):
        func_add_point_terms(i_b, triplet_start, verts_idx, gradient, hessian, newton_rows, contact_state)
    else:
        n_slots = qd.select(is_edge_edge, PAIR_SLOTS, RIGID_POINT_SLOTS)
        i_v_a = verts_idx[0]
        i_v_b = qd.select(is_edge_edge, verts_idx[2], verts_idx[1])
        is_rigid_a = contact_info.vertices.is_rigid[i_v_a]
        is_rigid_b = contact_info.vertices.is_rigid[i_v_b]
        rigid_start = gs.qd_int(0)
        rigid_end = gs.qd_int(0)
        n_written = gs.qd_int(PAIR_SLOTS)
        if is_rigid_b:
            if is_edge_edge:
                rigid_start, rigid_end, n_written = 2, 4, 10
            else:
                rigid_start, rigid_end, n_written = 1, 4, 6
        elif not is_edge_edge and is_rigid_a:
            rigid_start, rigid_end, n_written = 0, 1, RIGID_POINT_SLOTS
        if rigid_end > rigid_start:
            func_add_rigid_side_terms(
                i_b, triplet_start, rigid_start, rigid_end, verts_idx, gradient, hessian, newton_rows, contact_state
            )
        else:
            func_add_point_terms(i_b, triplet_start, verts_idx, gradient, hessian, newton_rows, contact_state)
        i_dof = contact_state.vertices.dof_idx[i_v_a, i_b]
        for i_slot in range(n_written, n_slots):
            func_write_triplet(
                triplet_start + i_slot,
                i_dof,
                i_dof,
                qd.Matrix.zero(gs.qd_float, 3, 3),
                newton_rows.matrix,
                is_symmetric=True,
            )


@qd.func(requires_top_level=True)
def func_contact_rigid_vertices(
    triplet_start: int, newton_rows: NewtonRowsState, contact_state: ContactState, contact_info: ContactInfo
):
    """Lift summed contact gradients of moving rigid vertices and add PSD rotational curvature blocks."""
    n_vertices = contact_state.vertices.pos.shape[0]
    for i_v, i_b in qd.ndrange(n_vertices, contact_state.vertices.pos.shape[1]):
        i_dof = contact_state.vertices.dof_idx[i_v, i_b]
        block = qd.Matrix.zero(gs.qd_float, 3, 3)
        i_dof_block = i_dof
        if contact_info.vertices.is_rigid[i_v] and not contact_state.vertices.is_fixed[i_v, i_b]:
            gradient = contact_state.vertices.gradient[i_v, i_b]
            lever = contact_state.vertices.pos[i_v, i_b] - contact_state.vertices.pivot[i_v, i_b]
            func_add_vec3(newton_rows.gradient, i_dof, gradient)
            func_add_vec3(newton_rows.gradient, i_dof + 3, lever.cross(gradient))
            curvature = 0.5 * (gradient.outer_product(lever) + lever.outer_product(gradient)) - gradient.dot(
                lever
            ) * qd.Matrix.identity(gs.qd_float, 3)
            block = gu.qd_project_psd(
                curvature,
                3,
                contact_info.projection_rank_tolerance[None],
                contact_info.projection_eigen_tolerance[None],
                contact_info.projection_max_sweeps[None],
            )
            i_dof_block = i_dof + 3
        func_write_triplet(
            triplet_start + i_b * n_vertices + i_v,
            i_dof_block,
            i_dof_block,
            block,
            newton_rows.matrix,
            is_symmetric=True,
        )


@qd.func
def func_stencil_inflations(
    i_b: int,
    verts_idx: qd.types.vector(4, qd.i32),
    contact_state: ContactState,
    has_moving_rigid: qd.template(),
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
            contact_state.vertices.pivot,
            contact_state.vertices.rotation,
            is_screw=has_moving_rigid,
        )
    for k in qd.static(range(4 - N_A)):
        i_v = verts_idx[N_A + k]
        inflations_b[k] = func_vertex_bulge(
            i_v,
            i_b,
            contact_state.vertices.pos,
            contact_state.vertices.pivot,
            contact_state.vertices.rotation,
            is_screw=has_moving_rigid,
        )
    return inflations_a, inflations_b


@qd.func(requires_top_level=True)
def _func_assemble_halfplanes(
    triplet_start: int,
    newton_rows: NewtonRowsState,
    contact_state: ContactState,
    contact_info: ContactInfo,
):
    """Assemble fixed-halfplane barrier and friction gradients and diagonal Hessians."""
    n_envs = contact_state.vertices.pos.shape[1]
    n_halfplane_vertices = contact_state.halfplanes.friction_force.shape[0]
    for i_v, i_b in qd.ndrange(n_halfplane_vertices, n_envs):
        i_dof = contact_state.vertices.dof_idx[i_v, i_b]
        hessian = qd.Matrix.zero(gs.qd_float, 3, 3)
        if not contact_state.vertices.is_fixed[i_v, i_b]:
            _energy, gradient, hessian_contact = func_halfplanes_terms(
                i_v, i_b, contact_state, contact_info, is_assembly=True
            )
            hessian = hessian_contact
            func_add_vec3(newton_rows.gradient, i_dof, gradient)
        func_write_triplet(
            triplet_start + i_b * n_halfplane_vertices + i_v,
            i_dof,
            i_dof,
            hessian,
            newton_rows.matrix,
            is_symmetric=True,
        )


@qd.func(requires_top_level=True)
def _func_assemble_pairs(
    triplet_start: int,
    newton_rows: NewtonRowsState,
    pairs: ContactPairs,
    friction_pairs: FrictionPairs,
    contact_state: ContactState,
    contact_info: ContactInfo,
    has_moving_rigid: qd.template(),
):
    """Assemble PT/EE barrier and friction gradients and PSD Hessians (single-inlined `func_pair_terms`)."""
    PAIR_SLOTS = qd.static(10)
    RIGID_POINT_SLOTS = qd.static(15)
    pt_slots = qd.static(RIGID_POINT_SLOTS if has_moving_rigid else PAIR_SLOTS)
    n_pt = qd.min(pairs.n_pairs[0], pairs.pt_idx.shape[0])
    n_ee = qd.min(pairs.n_pairs[1], pairs.ee_idx.shape[0])
    n_fpt = qd.min(friction_pairs.n_pairs[0], friction_pairs.pt_idx.shape[0])
    n_fee = qd.min(friction_pairs.n_pairs[1], friction_pairs.ee_idx.shape[0])
    for i_pair in range(n_pt + n_ee + n_fpt + n_fee):
        pair = qd.Vector.zero(gs.qd_int, 3)
        flag_lagged = gs.qd_int(0)
        normal_force = gs.qd_float(0.0)
        is_edge_edge = False
        is_friction = False
        i_loc = gs.qd_int(0)
        triplet_offset = gs.qd_int(0)
        if i_pair < n_pt:
            i_loc = i_pair
            pair = pairs.pt_idx[i_loc]
            triplet_offset = pt_slots * i_loc
        elif i_pair < n_pt + n_ee:
            is_edge_edge = True
            i_loc = i_pair - n_pt
            pair = pairs.ee_idx[i_loc]
            triplet_offset = pt_slots * n_pt + PAIR_SLOTS * i_loc
        elif i_pair < n_pt + n_ee + n_fpt:
            is_friction = True
            i_loc = i_pair - n_pt - n_ee
            pair = friction_pairs.pt_idx[i_loc]
            flag_lagged = friction_pairs.pt_flag[i_loc]
            normal_force = friction_pairs.pt_normal_force[i_loc]
            triplet_offset = pt_slots * n_pt + PAIR_SLOTS * n_ee + pt_slots * i_loc
        else:
            is_edge_edge = True
            is_friction = True
            i_loc = i_pair - n_pt - n_ee - n_fpt
            pair = friction_pairs.ee_idx[i_loc]
            flag_lagged = friction_pairs.ee_flag[i_loc]
            normal_force = friction_pairs.ee_normal_force[i_loc]
            triplet_offset = pt_slots * n_pt + PAIR_SLOTS * n_ee + pt_slots * n_fpt + PAIR_SLOTS * i_loc
        i_b = pair[0]
        verts_idx, flag, is_active, gap, _energy, gradient, hessian = func_pair_terms(
            i_b,
            pair[1],
            pair[2],
            flag_lagged,
            normal_force,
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
        func_add_pair_terms(
            i_b,
            triplet_start + triplet_offset,
            verts_idx,
            gradient,
            hessian,
            newton_rows,
            contact_state,
            contact_info,
            has_moving_rigid=has_moving_rigid,
            is_edge_edge=is_edge_edge,
        )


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
        if qd.static(is_swept and contact_config.has_moving_rigid_vertices):
            inflations_a, inflations_b = func_stencil_inflations(
                i_b, verts_idx, contact_state, contact_config.has_moving_rigid_vertices, is_edge_edge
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
                if qd.static(is_edge_edge):
                    contact_pairs.ee_idx[i_pair] = pair
                else:
                    contact_pairs.pt_idx[i_pair] = pair


@qd.func(requires_top_level=True)
def _func_freeze_friction_pairs(
    contact_pairs: ContactPairs,
    friction_pairs: FrictionPairs,
    contact_state: ContactState,
    contact_info: ContactInfo,
    penetration_errno: int,
    errno: qd.Tensor,
):
    """Freeze friction pairs and their barrier normal forces at the start of the substep."""
    for _ in range(1):
        friction_pairs.n_pairs[0] = 0
        friction_pairs.n_pairs[1] = 0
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
            i_f = qd.atomic_add(friction_pairs.n_pairs[i_kind], 1)
            if is_edge_edge:
                friction_pairs.ee_idx[i_f] = pair
                friction_pairs.ee_flag[i_f] = flag
                friction_pairs.ee_normal_force[i_f] = normal_force
            else:
                friction_pairs.pt_idx[i_f] = pair
                friction_pairs.pt_flag[i_f] = flag
                friction_pairs.pt_normal_force[i_f] = normal_force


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
        n_cloth_vertices: int,
        surface: SurfacePrimitives,
        halfplanes_geom_idx: list[int],
        has_moving_rigid_vertices: bool,
        dyn_state: DynState | None,
        dyn_info: DynInfo | None,
        options: NativeIPCCouplerOptions,
    ) -> None:
        self._n_envs = n_envs
        self._n_cloth_vertices = n_cloth_vertices
        self._dyn_state = dyn_state
        self._dyn_info = dyn_info
        # FIXME: quadrants#1074 - keep retired Data structs alive with freed arrays until destroy()
        self._retired: list[Data] = []

        has_halfplanes = len(halfplanes_geom_idx) > 0
        self.contact_config = ContactConfig(
            has_halfplanes=has_halfplanes,
            has_moving_rigid_vertices=has_moving_rigid_vertices,
        )
        n_vertices = len(surface.vertices_body_idx)
        n_edges = len(surface.edges_verts_idx)
        n_triangles = len(surface.triangles_verts_idx)
        self.contact_info = ContactInfo(
            sizes={
                HALFPLANES: len(halfplanes_geom_idx),
                CONTACT_VERTICES: n_vertices,
                CONTACT_EDGES: n_edges,
                CONTACT_TRIANGLES: n_triangles,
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
            },
            unused={
                HALFPLANES_LABEL: not has_halfplanes,
            },
        )
        self.contact_state = ContactState(
            sizes={
                ENVS: n_envs,
                HALFPLANES: len(halfplanes_geom_idx),
                HALFPLANE_VERTICES: n_cloth_vertices,
                CONTACT_VERTICES: n_vertices,
            },
            unused={
                HALFPLANES_LABEL: not has_halfplanes,
                RIGID_VERTICES_LABEL: not has_moving_rigid_vertices,
            },
        )

        # Upload shared constant surface parameters
        self.contact_info.vertices.thickness.from_numpy(surface.vertices_thickness.astype(gs.np_float, copy=False))
        self.contact_info.vertices.d_hat.from_numpy(surface.vertices_d_hat.astype(gs.np_float, copy=False))
        self.contact_info.vertices.area_weight.from_numpy(surface.vertices_area_weight.astype(gs.np_float, copy=False))
        self.contact_info.vertices.resistance.from_numpy(surface.vertices_resistance.astype(gs.np_float, copy=False))
        self.contact_info.vertices.friction_mu.from_numpy(surface.vertices_friction_mu.astype(gs.np_float, copy=False))
        self.contact_info.vertices.body_idx.from_numpy(surface.vertices_body_idx.astype(gs.np_int, copy=False))
        self.contact_info.vertices.tag.from_numpy(surface.vertices_tag.astype(gs.np_int, copy=False))
        self.contact_info.vertices.is_rigid.from_numpy(surface.vertices_is_rigid.astype(bool, copy=False))
        self.contact_info.edges.verts_idx.from_numpy(surface.edges_verts_idx.astype(gs.np_int, copy=False))
        self.contact_info.edges.area_weight.from_numpy(surface.edges_area_weight.astype(gs.np_float, copy=False))
        self.contact_info.edges.rest_length_sq.from_numpy(surface.edges_rest_length_sq.astype(gs.np_float, copy=False))
        self.contact_info.triangles.verts_idx.from_numpy(surface.triangles_verts_idx.astype(gs.np_int, copy=False))
        self.contact_info.triangles.area_weight.from_numpy(
            surface.triangles_area_weight.astype(gs.np_float, copy=False)
        )
        if has_halfplanes:
            self.contact_info.halfplanes_geom_idx.from_numpy(np.array(halfplanes_geom_idx, dtype=gs.np_int))

        unrecorded = float(np.finfo(gs.np_float).max)
        self.contact_state.vertices_kappa.scale.from_numpy(np.ones((n_vertices, n_envs), dtype=gs.np_float))
        self.contact_state.vertices_kappa.calm.from_numpy(np.zeros((n_vertices, n_envs), dtype=gs.np_int))
        self.contact_state.vertices_kappa.frame_min_gap.from_numpy(
            np.full((n_vertices, n_envs), unrecorded, dtype=gs.np_float)
        )
        self.contact_state.vertices_kappa.iter_min_gap.from_numpy(
            np.full((n_vertices, n_envs), unrecorded, dtype=gs.np_float)
        )

        capacity = INIT_PAIR_CAPACITY_PER_ENV * n_envs
        body_idx = surface.vertices_body_idx
        groups_idx = np.where(body_idx >= 0, body_idx, int(body_idx.max(initial=-1)) + 1)
        self.broad_phase = EFBroadPhase(
            n_envs,
            self.contact_info.edges.verts_idx,
            self.contact_info.triangles.verts_idx,
            groups_idx,
            surface.vertices_tag,
            capacity,
            self.retire,
        )
        self.pairs = ContactPairs(sizes={PT_PAIRS: capacity, EE_PAIRS: capacity})
        self.friction_pairs = FrictionPairs(sizes={PT_PAIRS: capacity, EE_PAIRS: capacity})

    def build(self, stages: NewtonStages) -> None:
        """Register contact term adaptation, assembly, energy, and step filtering into the Newton stages."""
        stages.terms.add(self)
        stages.assembles.add(self)
        stages.energies.add(self)
        stages.step_filters.add(self)

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield fixed-size Data structs owned by the system (freed by Simulator.destroy)."""
        yield from iter_data(self, "contact_info")
        yield from iter_data(self, "contact_state")
        yield from self.broad_phase.iter_fixed_data()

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
            capacity = self.grown_capacity(max(n_pt, n_ee), capacity)
            self.pairs = ContactPairs(sizes={PT_PAIRS: capacity, EE_PAIRS: capacity})

    def ensure_friction_capacity(self) -> None:
        """Ensure `friction_pairs` can hold all candidate pairs from the start-of-substep unswept search."""
        capacity = self.pairs.pt_idx.shape[0]
        if self.friction_pairs.pt_idx.shape[0] < capacity:
            self.retire(self.friction_pairs)
            self.friction_pairs = FrictionPairs(sizes={PT_PAIRS: capacity, EE_PAIRS: capacity})

    def destroy(self) -> None:
        """Free dynamically grown buffers and clear retired struct references."""
        self.broad_phase.destroy_dynamic()
        self.retire(self.pairs)
        self.retire(self.friction_pairs)
        self._retired.clear()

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
            self.contact_state.vertices.pivot,
            self.contact_state.vertices.rotation,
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
            is_screw=qd.static(self.contact_config.has_moving_rigid_vertices and is_swept),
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
        func_filter_sub_pairs(
            self.broad_phase.sub_pairs.pt_idx,
            self.broad_phase.sub_pairs.n_pairs[0],
            self.pairs,
            self.contact_state,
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
            self.contact_state.vertices.pivot,
            self.contact_state.vertices.rotation,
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
    def func_count_triplets(self):
        """Return the number of BCOO triplets required by all active contact and friction pairs."""
        PAIR_SLOTS = qd.static(10)
        RIGID_POINT_SLOTS = qd.static(15)
        n_envs = self.contact_state.vertices.pos.shape[1]
        n_triplets = gs.qd_int(0)
        if qd.static(self.contact_config.has_halfplanes):
            n_triplets = n_triplets + n_envs * self.contact_state.halfplanes.friction_force.shape[0]
        n_pt = qd.min(self.pairs.n_pairs[0], self.pairs.pt_idx.shape[0])
        n_ee = qd.min(self.pairs.n_pairs[1], self.pairs.ee_idx.shape[0])
        n_fpt = qd.min(self.friction_pairs.n_pairs[0], self.friction_pairs.pt_idx.shape[0])
        n_fee = qd.min(self.friction_pairs.n_pairs[1], self.friction_pairs.ee_idx.shape[0])
        pt_slots = qd.static(RIGID_POINT_SLOTS if self.contact_config.has_moving_rigid_vertices else PAIR_SLOTS)
        n_triplets = n_triplets + pt_slots * (n_pt + n_fpt) + PAIR_SLOTS * (n_ee + n_fee)
        if qd.static(self.contact_config.has_moving_rigid_vertices):
            n_triplets = n_triplets + n_envs * self.contact_state.vertices.pos.shape[0]
        return n_triplets

    @qd.func(requires_top_level=True)
    def func_init_solve(self, errno: qd.Tensor):
        """Freeze substep friction pairs, sync halfplanes, and update per-solve adaptive kappa."""
        _func_freeze_friction_pairs(
            self.pairs,
            self.friction_pairs,
            self.contact_state,
            self.contact_info,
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
                    friction_force = func_barrier_normal_force(
                        distance * distance, d_hat, thickness, self.contact_info.vertices.resistance[i_v]
                    )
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
    def func_assemble(self, triplet_start: int, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        """Assemble halfplane, barrier, and friction gradients and PSD Hessians."""
        PAIR_SLOTS = qd.static(10)
        RIGID_POINT_SLOTS = qd.static(15)
        pt_slots = qd.static(RIGID_POINT_SLOTS if self.contact_config.has_moving_rigid_vertices else PAIR_SLOTS)
        n_vertices = self.contact_state.vertices.pos.shape[0]
        n_envs = self.contact_state.vertices.pos.shape[1]
        i_triplet = triplet_start
        if qd.static(self.contact_config.has_moving_rigid_vertices):
            for i_v, i_b in qd.ndrange(n_vertices, n_envs):
                self.contact_state.vertices.gradient[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)
        if qd.static(self.contact_config.has_halfplanes):
            _func_assemble_halfplanes(i_triplet, newton_rows, self.contact_state, self.contact_info)
            i_triplet = i_triplet + n_envs * self.contact_state.halfplanes.friction_force.shape[0]
        _func_assemble_pairs(
            i_triplet,
            newton_rows,
            self.pairs,
            self.friction_pairs,
            self.contact_state,
            self.contact_info,
            has_moving_rigid=self.contact_config.has_moving_rigid_vertices,
        )
        if qd.static(self.contact_config.has_moving_rigid_vertices):
            n_pt = qd.min(self.pairs.n_pairs[0], self.pairs.pt_idx.shape[0])
            n_ee = qd.min(self.pairs.n_pairs[1], self.pairs.ee_idx.shape[0])
            n_fpt = qd.min(self.friction_pairs.n_pairs[0], self.friction_pairs.pt_idx.shape[0])
            n_fee = qd.min(self.friction_pairs.n_pairs[1], self.friction_pairs.ee_idx.shape[0])
            rigid_start = i_triplet + pt_slots * (n_pt + n_fpt) + PAIR_SLOTS * (n_ee + n_fee)
            func_contact_rigid_vertices(rigid_start, newton_rows, self.contact_state, self.contact_info)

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
                        energy, _gradient, _hessian = func_halfplanes_terms(
                            i_v, i_b, self.contact_state, self.contact_info, is_assembly=False
                        )
                func_add_by_key(i_b_key, energy, energies)

        n_pt = qd.min(self.pairs.n_pairs[0], self.pairs.pt_idx.shape[0])
        n_ee = qd.min(self.pairs.n_pairs[1], self.pairs.ee_idx.shape[0])
        n_fpt = qd.min(self.friction_pairs.n_pairs[0], self.friction_pairs.pt_idx.shape[0])
        n_fee = qd.min(self.friction_pairs.n_pairs[1], self.friction_pairs.ee_idx.shape[0])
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
                    pair = self.friction_pairs.pt_idx[i_loc]
                    flag = self.friction_pairs.pt_flag[i_loc]
                    normal_force = self.friction_pairs.pt_normal_force[i_loc]
                else:
                    is_edge_edge = True
                    is_friction = True
                    i_loc = i_pair - n_pt - n_ee - n_fpt
                    pair = self.friction_pairs.ee_idx[i_loc]
                    flag = self.friction_pairs.ee_flag[i_loc]
                    normal_force = self.friction_pairs.ee_normal_force[i_loc]
                i_b = pair[0]
                if envs_mask[i_b]:
                    i_b_key = i_b
                    _verts_idx, _flag, _is_active, _gap, energy, _gradient, _hessian = func_pair_terms(
                        i_b,
                        pair[1],
                        pair[2],
                        flag,
                        normal_force,
                        self.contact_state,
                        self.contact_info,
                        is_assembly=False,
                        is_edge_edge=is_edge_edge,
                        is_friction=is_friction,
                    )
            func_add_by_key(i_b_key, energy, energies)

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
                    if qd.static(self.contact_config.has_moving_rigid_vertices):
                        i_v_a = verts_idx[0]
                        i_v_b = verts_idx[N_A]
                        is_screw = (
                            self.contact_info.vertices.is_rigid[i_v_a] or self.contact_info.vertices.is_rigid[i_v_b]
                        )
                        if is_screw:
                            _flag, distance_sq, _ = func_flagged_distance_sq(x, self.contact_info, is_edge_edge)
                            toc_screw, _n_iters, _status = func_screw_ccd(
                                points_a,
                                displacements_a,
                                self.contact_state.vertices.rotation[i_v_a, i_b],
                                self.contact_state.vertices.pivot[i_v_a, i_b],
                                self.contact_state.vertices.pivot_displacement[i_v_a, i_b],
                                points_b,
                                displacements_b,
                                self.contact_state.vertices.rotation[i_v_b, i_b],
                                self.contact_state.vertices.pivot[i_v_b, i_b],
                                self.contact_state.vertices.pivot_displacement[i_v_b, i_b],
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
