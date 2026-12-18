"""Rigid contact proxy system for Karush-Kuhn-Tucker (KKT) coupling with IPC surfaces.

A moving rigid link holding coupled collision geoms enters the unified Newton solve through a massless SE(3) contact
proxy tied to the link's next-step pose q1(x) by the right-trivialized constraint c = (t_p - t*, Log(R_p R*^T)) = 0
(see genesis/engine/ipc/se3.py). Linearizing dc + c = 0 eliminates the proxy increments into the rigid DOFs x = dt^2 a
owned by `RigidSolverAdapter`, keeping the BCOO contact assembly, KKT reduction, and forward-kinematics (FK) defect
globalization inside the same coupled Newton-PCG-line-search loop.
"""

from collections.abc import Iterator
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.ipc.se3 import (
    func_fk_defect_prefix_cap,
    func_proxy_constraint,
    func_proxy_maps,
)
from genesis.engine.numerics.bcoo import func_read_entry, func_write_triplet
from genesis.engine.numerics.newton import (
    LINE_SEARCH_STATE,
    NEWTON_ERROR_CODE,
    NEWTON_FAILURE,
    DofSegmentConfig,
    NewtonEnvsState,
    NewtonInfo,
    NewtonLoopsState,
    NewtonStages,
)
from genesis.engine.numerics.newton_rows import NewtonRowsState, func_add_vec3, func_read_vec3, func_write_vec3
from genesis.engine.solvers.rigid.data import LinksInfo, LinksState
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
)

from .contact_system import (
    BlockRouteConfig,
    ContactBlocks,
    ContactInfo,
    ContactState,
    ContactSystem,
    GradientRouteConfig,
    ScrewPaths,
    SurfacePrimitives,
    func_read_block,
    surface_area_weights,
)
from .rigid_solver_adapter import NewtonRigidLinks, RigidSolverAdapter

if TYPE_CHECKING:
    from genesis.engine.solvers.rigid.rigid_solver import RigidSolver


PROXIES = Size("proxies")
PROXY_VERTICES = Size("proxy_vertices")
PROXY_FILTER = Size("proxy_filter")


class ContactProxies(NamedTuple):
    """Host-side proxy geometry and coupling metadata built from rigid links."""

    links_idx: np.ndarray
    is_fixed: np.ndarray
    body_idx: np.ndarray
    vertices_proxy_idx: np.ndarray
    vertices_local_pos: np.ndarray
    dofs_body_idx: np.ndarray
    dofs_is_measured: np.ndarray
    surface: SurfacePrimitives


class ProxiesConfig(Config):
    """Compile-time flags of the rigid contact proxies."""

    has_moving_proxies: bool


class ProxiesInfo(Data, kind=DataKind.CONSTANT, shape=(PROXIES,)):
    """Constant metadata of each rigid contact proxy, and the first contact vertex of the proxies."""

    link_idx: qd.Tensor = field(int)
    is_fixed: qd.Tensor = field(bool)
    body_idx: qd.Tensor = field(int)
    vertex_start: qd.Tensor = field(int, shape=())


class ProxyVerticesInfo(Data, kind=DataKind.CONSTANT, shape=(PROXY_VERTICES,)):
    """Proxy index and link-frame position of every proxy collision mesh vertex."""

    proxy_idx: qd.Tensor = field(int)
    local_pos: qd.Tensor = field((float, 3))


class ProxiesState(Data, kind=DataKind.STATE, shape=(PROXIES, ENVS)):
    """Committed SE(3) poses and inertial-frame caches of the rigid contact proxies."""

    pos: qd.Tensor = field((float, 3))
    quat: qd.Tensor = field((float, 4))
    pos_start: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH)
    quat_start: qd.Tensor = field((float, 4), kind=DataKind.SCRATCH)
    inertial_pos: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH)
    inertial_quat: qd.Tensor = field((float, 4), kind=DataKind.SCRATCH)
    surface_radius: qd.Tensor = field(float, kind=DataKind.SCRATCH)


class Proxies(Data, kind=DataKind.SCRATCH, shape=(PROXIES, ENVS)):
    """Per-iteration proxy linearization maps, search directions, and restoration dual/slack state."""

    target_pos: qd.Tensor = field((float, 3))
    constraint: qd.Tensor = field((float, 6))
    tangent_rotation: qd.Tensor = field((float, (3, 3)))
    normal_rotation: qd.Tensor = field((float, (3, 3)))
    particular: qd.Tensor = field((float, 6))
    hessian: qd.Tensor = field((float, (6, 6)))
    gradient: qd.Tensor = field((float, 6))
    hessian_particular_pos: qd.Tensor = field((float, 3))
    hessian_particular_rot: qd.Tensor = field((float, 3))
    direction_pos: qd.Tensor = field((float, 3))
    direction_rot: qd.Tensor = field((float, 3))
    pos_iter: qd.Tensor = field((float, 3))
    quat_iter: qd.Tensor = field((float, 4))
    path_limit: qd.Tensor = field(float)
    metric: qd.Tensor = field((float, (6, 6)))
    dual: qd.Tensor = field((float, 6))
    slack: qd.Tensor = field((float, 6))
    slack_search: qd.Tensor = field((float, 6))


class ProxiesEnvs(Data, kind=DataKind.SCRATCH, shape=(ENVS,)):
    """Per-environment proxy globalization scalars and filter/restoration state."""

    max_residual: qd.Tensor = field(float)
    trial_max_residual: qd.Tensor = field(float)
    fk_alpha: qd.Tensor = field(float)
    merit_rho: qd.Tensor = field(float)
    merit_slope: qd.Tensor = field(float)
    is_merit_active: qd.Tensor = field(bool)
    is_merit_probe: qd.Tensor = field(bool)
    is_merit_evaluated: qd.Tensor = field(bool)
    n_filter: qd.Tensor = field(int)
    is_filter_retry: qd.Tensor = field(bool)
    is_restoration: qd.Tensor = field(bool)
    is_restoration_entered: qd.Tensor = field(bool)
    is_hard_probe: qd.Tensor = field(bool)
    is_dual_update: qd.Tensor = field(bool)
    penalty: qd.Tensor = field(float)
    penalty_trial: qd.Tensor = field(float)
    is_displacement_converged: qd.Tensor = field(bool)


class ProxiesFilter(Data, kind=DataKind.SCRATCH, shape=(PROXY_FILTER, ENVS)):
    """Per-environment feasibility filter of (surface mismatch, energy) pairs."""

    residual: qd.Tensor = field(float)
    energy: qd.Tensor = field(float)


class ProxyLineSearchInfo(Data, kind=DataKind.CONSTANT):
    """Scalar proxy path, convergence, merit, filter, and restoration parameters read inside kernels."""

    eps: qd.Tensor = field(float, shape=())
    path_tolerance: qd.Tensor = field(float, shape=())
    solve_tolerance: qd.Tensor = field(float, shape=())
    residual_floor: qd.Tensor = field(float, shape=())
    guard_tolerance: qd.Tensor = field(float, shape=())
    energy_roundoff: qd.Tensor = field(float, shape=())
    merit_roundoff: qd.Tensor = field(float, shape=())
    armijo: qd.Tensor = field(float, shape=())
    filter_margin: qd.Tensor = field(float, shape=())
    stagnation_tolerance: qd.Tensor = field(float, shape=())
    penalty_ratio: qd.Tensor = field(float, shape=())


def build_contact_proxies(
    rigid_solver: "RigidSolver",
    entities_element_idx: dict[int, int],
    options: NativeIPCCouplerOptions,
    n_bodies_start: int,
) -> ContactProxies | None:
    """Build contact proxies for all coupled non-plane rigid collision mesh geoms.

    Static (`fixed=True`) rigid links become `is_fixed=True`, `body_idx=-1` proxies; moving rigid links carry
    positive contact body indices for Karush-Kuhn-Tucker (KKT) coupling. The vertices of a proxy take the contact
    element of its entity in `entities_element_idx`, keyed by the index of the entity. Returns None when no non-plane
    coupled rigid collision mesh geom exists.
    """
    links_geoms: list[tuple] = []
    entity_body_rank: dict[int, int] = {}

    for link in rigid_solver.links:
        geoms = [
            geom
            for geom in link.geoms
            if geom.needs_coup and geom.type != gs.GEOM_TYPE.PLANE and len(geom.init_verts) > 0
        ]
        if not geoms:
            continue
        i_body = -1 if link.is_fixed else entity_body_rank.setdefault(link.entity.idx, len(entity_body_rank))
        links_geoms.append((link, i_body, geoms))

    if not links_geoms:
        return None

    links_idx: list[int] = []
    is_fixed: list[bool] = []
    body_idx: list[int] = []
    vertices_proxy_idx: list[np.ndarray] = []
    vertices_local_pos: list[np.ndarray] = []
    vertices_body_idx: list[np.ndarray] = []
    vertices_element_idx: list[np.ndarray] = []
    tris_all: list[np.ndarray] = []
    n_verts = 0

    for i_proxy, (link, i_body, geoms) in enumerate(links_geoms):
        proxy_verts = []
        for geom in geoms:
            verts = gu.transform_by_trans_quat(geom.init_verts, geom.init_pos, geom.init_quat)
            tris_all.append(geom.init_faces + n_verts)
            proxy_verts.append(verts)
            vertices_element_idx.append(np.full(len(verts), entities_element_idx[link.entity.idx], dtype=gs.np_int))
            n_verts += len(verts)
        proxy_verts_cat = np.concatenate(proxy_verts)
        i_body_proxy = -1 if link.is_fixed else n_bodies_start + i_body
        links_idx.append(link.idx)
        is_fixed.append(bool(link.is_fixed))
        body_idx.append(i_body_proxy)
        vertices_proxy_idx.append(np.full(len(proxy_verts_cat), i_proxy, dtype=gs.np_int))
        vertices_local_pos.append(proxy_verts_cat)
        vertices_body_idx.append(np.full(len(proxy_verts_cat), i_body_proxy, dtype=gs.np_int))

    pos = np.concatenate(vertices_local_pos).astype(gs.np_float, copy=False)
    tris = np.concatenate(tris_all).astype(gs.np_int, copy=False)
    areas, edges_verts_idx, edges_area_weight, edges_rest_length_sq, vertices_area_weight = surface_area_weights(
        pos, tris
    )
    surface = SurfacePrimitives(
        vertices_thickness=np.zeros(n_verts, dtype=gs.np_float),
        vertices_d_hat=np.full(n_verts, options.d_hat, dtype=gs.np_float),
        vertices_area_weight=vertices_area_weight,
        vertices_element_idx=np.concatenate(vertices_element_idx),
        vertices_body_idx=np.concatenate(vertices_body_idx),
        # Tag 1 marks rigid surfaces so rigid-rigid pairs are excluded from IPC (RigidSolver resolves them)
        vertices_tag=np.ones(n_verts, dtype=gs.np_int),
        edges_verts_idx=edges_verts_idx,
        edges_area_weight=edges_area_weight,
        edges_rest_length_sq=edges_rest_length_sq,
        triangles_verts_idx=tris,
        triangles_area_weight=areas,
        triangles_is_shell=np.zeros(len(tris), dtype=bool),
    )

    n_dofs = rigid_solver.n_dofs_
    dofs_body_idx = np.full(n_dofs, -1, dtype=gs.np_int)
    dofs_is_measured = np.ones(n_dofs, dtype=bool)
    for entity in rigid_solver.entities:
        if entity.idx in entity_body_rank and entity.n_dofs > 0:
            i_body_entity = n_bodies_start + entity_body_rank[entity.idx]
            dofs_body_idx[entity.dof_start : entity.dof_end] = i_body_entity
            dofs_is_measured[entity.dof_start : entity.dof_end] = False

    return ContactProxies(
        links_idx=np.array(links_idx, dtype=gs.np_int),
        is_fixed=np.array(is_fixed, dtype=bool),
        body_idx=np.array(body_idx, dtype=gs.np_int),
        vertices_proxy_idx=np.concatenate(vertices_proxy_idx),
        vertices_local_pos=pos,
        dofs_body_idx=dofs_body_idx,
        dofs_is_measured=dofs_is_measured,
        surface=surface,
    )


# ------------------------------------------------------------------------------------
# ------------------------------- kinematics helpers ---------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def func_proxy_dof(i_p: int, i_b: int, n_proxies: int, dof_start: int) -> int:
    """Return the translation scalar DOF index of proxy `i_p` in env `i_b` (its rotation DOF starts at +3)."""
    return dof_start + 6 * (i_b * n_proxies + i_p)


@qd.func
def func_surface_residual(constraint: qd.types.vector(6), radius: float) -> float:
    """Compute the surface mismatch |c_t| + r |c_w| of a proxy with its link."""
    return constraint[0:3].norm() + radius * constraint[3:6].norm()


@qd.func
def func_proxy_vertex_pos(
    i_pv: int,
    i_b: int,
    pos: qd.types.vector(3),
    quat: qd.types.vector(4),
    proxies_state: ProxiesState,
    proxy_vertices_info: ProxyVerticesInfo,
):
    """Compute the world position of proxy vertex `i_pv` from its proxy pose `(pos, quat)`."""
    i_p = proxy_vertices_info.proxy_idx[i_pv]
    local_pos = gu.qd_inv_transform_by_trans_quat(
        proxy_vertices_info.local_pos[i_pv], proxies_state.inertial_pos[i_p, i_b], proxies_state.inertial_quat[i_p, i_b]
    )
    return pos + gu.qd_transform_by_quat(local_pos, quat)


@qd.func
def func_proxy_inertial_frame(
    i_p: int, i_b: int, proxies_info: ProxiesInfo, links_info: LinksInfo, rigid_config: qd.template()
):
    """Compute the link-local inertial frame (center of mass and right-handed principal axes) of a proxy."""
    i_l = proxies_info.link_idx[i_p]
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    _, axes = qd.sym_eig(links_info.inertial_i[I_l], gs.qd_float)
    if axes.determinant() < 0.0:
        axes[:, 2] = -axes[:, 2]
    quat = gu.qd_transform_quat_by_quat(gu.qd_R_to_quat(axes), links_info.inertial_quat[I_l])
    return links_info.inertial_pos[I_l], quat


# ------------------------------------------------------------------------------------
# --------------------------- KKT & line-search helpers ------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def _func_accumulate_proxy_bcoo_entry(
    i_entry: int,
    n_proxies: int,
    dof_start: int,
    dof_end: int,
    newton_rows: NewtonRowsState,
    envs: NewtonEnvsState,
    rigid_links: NewtonRigidLinks,
    proxies: Proxies,
    proxies_info: ProxiesInfo,
):
    """Extract proxy diagonal stiffness H_pp and accumulate H d_p from one BCOO entry."""
    i_dof, j_dof, block = func_read_entry(i_entry, newton_rows.matrix, block_rows=3, block_cols=3)
    if j_dof >= dof_start and j_dof < dof_end:
        rel_j = j_dof - dof_start
        i_pb_j = rel_j // 6
        i_p_j = i_pb_j % n_proxies
        i_b_j = i_pb_j // n_proxies
        is_rot_j = (rel_j % 6) // 3
        if i_dof < dof_start:
            if envs.is_active[i_b_j] and not proxies_info.is_fixed[i_p_j]:
                part_j = proxies.particular[i_p_j, i_b_j]
                d_p_j = part_j[3:6] if is_rot_j == 1 else part_j[0:3]
                func_add_vec3(newton_rows.gradient, i_dof, block @ d_p_j)
        else:
            rel_i = i_dof - dof_start
            i_pb_i = rel_i // 6
            i_p_i = i_pb_i % n_proxies
            i_b_i = i_pb_i // n_proxies
            is_rot_i = (rel_i % 6) // 3
            if i_pb_i == i_pb_j and not proxies_info.is_fixed[i_p_i]:
                i_l = proxies_info.link_idx[i_p_i]
                # Element-wise writes keep concurrent (0,0), (0,1), and (1,1) BCOO entries race-free
                if is_rot_i == 0 and is_rot_j == 0:
                    for k, j in qd.static(qd.ndrange(3, 3)):
                        rigid_links.stiffness[i_l, i_b_i][k, j] = block[k, j]
                elif is_rot_i == 0 and is_rot_j == 1:
                    for k, j in qd.static(qd.ndrange(3, 3)):
                        rigid_links.stiffness[i_l, i_b_i][k, 3 + j] = block[k, j]
                        rigid_links.stiffness[i_l, i_b_i][3 + j, k] = block[k, j]
                else:
                    for k, j in qd.static(qd.ndrange(3, 3)):
                        rigid_links.stiffness[i_l, i_b_i][3 + k, 3 + j] = block[k, j]
            if envs.is_active[i_b_i]:
                if not proxies_info.is_fixed[i_p_j]:
                    part_j = proxies.particular[i_p_j, i_b_j]
                    d_p_j = part_j[3:6] if is_rot_j == 1 else part_j[0:3]
                    prod_i = block @ d_p_j
                    if is_rot_i == 0:
                        qd.atomic_add(proxies.hessian_particular_pos[i_p_i, i_b_i], prod_i)
                    else:
                        qd.atomic_add(proxies.hessian_particular_rot[i_p_i, i_b_i], prod_i)
                if i_dof != j_dof and not proxies_info.is_fixed[i_p_i]:
                    part_i = proxies.particular[i_p_i, i_b_i]
                    d_p_i = part_i[3:6] if is_rot_i == 1 else part_i[0:3]
                    prod_j = block.transpose() @ d_p_i
                    if is_rot_j == 0:
                        qd.atomic_add(proxies.hessian_particular_pos[i_p_j, i_b_j], prod_j)
                    else:
                        qd.atomic_add(proxies.hessian_particular_rot[i_p_j, i_b_j], prod_j)
    elif i_dof >= dof_start and i_dof < dof_end and j_dof >= dof_end:
        rel_i = i_dof - dof_start
        i_pb_i = rel_i // 6
        i_p_i = i_pb_i % n_proxies
        i_b_i = i_pb_i // n_proxies
        is_rot_i = (rel_i % 6) // 3
        if envs.is_active[i_b_i] and not proxies_info.is_fixed[i_p_i]:
            part_i = proxies.particular[i_p_i, i_b_i]
            d_p_i = part_i[3:6] if is_rot_i == 1 else part_i[0:3]
            func_add_vec3(newton_rows.gradient, j_dof, block.transpose() @ d_p_i)


@qd.func
def _func_is_filter_accepted(
    i_b: int,
    residual: float,
    energy: float,
    residual_start: float,
    energy_start: float,
    filter_margin: float,
    proxies_envs: ProxiesEnvs,
    proxies_filter: ProxiesFilter,
) -> bool:
    """Return whether `(residual, energy)` is acceptable to the current point and feasibility filter."""
    is_accepted = (
        residual <= (1.0 - filter_margin) * residual_start or energy <= energy_start - filter_margin * residual_start
    )
    for i_f in range(proxies_envs.n_filter[i_b]):
        filter_residual = proxies_filter.residual[i_f, i_b]
        is_accepted = is_accepted and (
            residual <= (1.0 - filter_margin) * filter_residual
            or energy <= proxies_filter.energy[i_f, i_b] - filter_margin * filter_residual
        )
    return is_accepted


@qd.func
def _func_update_feasibility_filter(
    i_b: int,
    residual: float,
    energy: float,
    proxies_envs: ProxiesEnvs,
    proxies_filter: ProxiesFilter,
):
    """Insert `(residual, energy)` into env `i_b`'s filter, pruning dominated entries."""
    n_filter_max = proxies_filter.residual.shape[0]
    n_kept = 0
    for i_f in range(proxies_envs.n_filter[i_b]):
        filter_residual = proxies_filter.residual[i_f, i_b]
        filter_energy = proxies_filter.energy[i_f, i_b]
        if not (residual <= filter_residual and energy <= filter_energy):
            proxies_filter.residual[n_kept, i_b] = filter_residual
            proxies_filter.energy[n_kept, i_b] = filter_energy
            n_kept = n_kept + 1
    if n_kept < n_filter_max:
        proxies_filter.residual[n_kept, i_b] = residual
        proxies_filter.energy[n_kept, i_b] = energy
        n_kept = n_kept + 1
    proxies_envs.n_filter[i_b] = n_kept
    proxies_envs.is_filter_retry[i_b] = False


# ------------------------------------------------------------------------------------
# ------------------------------ surface publishing helpers --------------------------
# ------------------------------------------------------------------------------------


@qd.func(requires_top_level=True)
def _func_proxies_init_pose(
    envs_mask: qd.Tensor,
    proxies_state: ProxiesState,
    links_state: LinksState,
    proxies_info: ProxiesInfo,
    links_info: LinksInfo,
    rigid_config: qd.template(),
):
    """Snap proxy poses to the inertial frames of their rigid links in the selected environments."""
    for i_p, i_b in qd.ndrange(*proxies_state.pos.shape):
        if envs_mask[i_b]:
            i_l = proxies_info.link_idx[i_p]
            inertial_pos, inertial_quat = func_proxy_inertial_frame(i_p, i_b, proxies_info, links_info, rigid_config)
            proxies_state.pos[i_p, i_b], proxies_state.quat[i_p, i_b] = gu.qd_transform_pos_quat_by_trans_quat(
                inertial_pos, inertial_quat, links_state.pos[i_l, i_b], links_state.quat[i_l, i_b]
            )


@qd.func(requires_top_level=True)
def _func_proxies_publish_contact(
    contact_state: ContactState,
    proxies_state: ProxiesState,
    links_state: LinksState,
    proxies_info: ProxiesInfo,
    proxy_vertices_info: ProxyVerticesInfo,
    links_info: LinksInfo,
    rigid_config: qd.template(),
):
    """Publish current proxy poses and vertex positions into `contact_state.vertices`."""
    for i_p, i_b in qd.ndrange(*proxies_state.pos.shape):
        inertial_pos, inertial_quat = func_proxy_inertial_frame(i_p, i_b, proxies_info, links_info, rigid_config)
        proxies_state.inertial_pos[i_p, i_b] = inertial_pos
        proxies_state.inertial_quat[i_p, i_b] = inertial_quat
        proxies_state.surface_radius[i_p, i_b] = 0.0
        pos = proxies_state.pos[i_p, i_b]
        quat = proxies_state.quat[i_p, i_b]
        if proxies_info.is_fixed[i_p]:
            i_l = proxies_info.link_idx[i_p]
            pos, quat = gu.qd_transform_pos_quat_by_trans_quat(
                inertial_pos, inertial_quat, links_state.pos[i_l, i_b], links_state.quat[i_l, i_b]
            )
            proxies_state.pos[i_p, i_b] = pos
            proxies_state.quat[i_p, i_b] = quat
        proxies_state.pos_start[i_p, i_b] = pos
        proxies_state.quat_start[i_p, i_b] = quat
    for i_pv, i_b in qd.ndrange(proxy_vertices_info.proxy_idx.shape[0], proxies_state.pos.shape[1]):
        i_p = proxy_vertices_info.proxy_idx[i_pv]
        pos = proxies_state.pos_start[i_p, i_b]
        x = func_proxy_vertex_pos(
            i_pv, i_b, pos, proxies_state.quat_start[i_p, i_b], proxies_state, proxy_vertices_info
        )
        qd.atomic_max(proxies_state.surface_radius[i_p, i_b], (x - pos).norm())
        i_v = proxies_info.vertex_start[None] + i_pv
        contact_state.vertices.pos[i_v, i_b] = x
        contact_state.vertices.pos_lagged[i_v, i_b] = x
        contact_state.vertices.displacement[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)
        contact_state.vertices.is_fixed[i_v, i_b] = proxies_info.is_fixed[i_p]
        contact_state.vertices.dof_idx[i_v, i_b] = 0


# ------------------------------------------------------------------------------------
# ---------------------------------- contact routes ----------------------------------
# ------------------------------------------------------------------------------------


@qd.data_oriented
class RigidGradientRoute:
    """Route lifting the contact gradient of every proxy vertex onto the SE(3) rows of its proxy.

    A vertex at lever r from the proxy origin adds its gradient g to the translation rows and r x g to the rotation
    rows, along with the positive semi-definite (PSD) projection of the rotational curvature of g as one triplet.
    """

    TRIPLETS_PER_VERTEX = 1

    def __init__(self, route_config: GradientRouteConfig, screw_paths: ScrewPaths) -> None:
        self.route_config = route_config
        self._screw_paths = screw_paths

    @qd.func(requires_top_level=True)
    def func_distribute(
        self,
        vertex_start: int,
        vertex_end: int,
        triplet_start: int,
        newton_rows: NewtonRowsState,
        contact_state: ContactState,
        contact_info: ContactInfo,
    ):
        n_vertices = vertex_end - vertex_start
        for i_v_, i_b in qd.ndrange(n_vertices, contact_state.vertices.pos.shape[1]):
            i_v = vertex_start + i_v_
            i_dof = contact_state.vertices.dof_idx[i_v, i_b]
            block = qd.Matrix.zero(gs.qd_float, 3, 3)
            i_dof_block = i_dof
            if not contact_state.vertices.is_fixed[i_v, i_b]:
                gradient = contact_state.vertices.gradient[i_v, i_b]
                lever = contact_state.vertices.pos[i_v, i_b] - self._screw_paths.pivot[i_v, i_b]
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
            i_t = triplet_start + i_b * n_vertices + i_v_
            func_write_triplet(i_t, i_dof_block, i_dof_block, block, newton_rows.matrix, is_symmetric=True)


@qd.data_oriented
class RigidBlockRoute:
    """Route projecting every contact Hessian block between two vertices of one proxy onto its SE(3) rows.

    The block H between vertices at levers r_i and r_j adds H, -H [r_j]x, and -[r_i]x H [r_j]x to the translation,
    translation-rotation, and rotation blocks of the proxy, H^T contributing alike for the mirrored pair.
    """

    TRIPLETS_PER_BLOCK = 3

    def __init__(self, route_config: BlockRouteConfig, screw_paths: ScrewPaths) -> None:
        self.route_config = route_config
        self._screw_paths = screw_paths

    @qd.func(requires_top_level=True)
    def func_distribute(
        self,
        entry_start: int,
        entry_end: int,
        triplet_start: int,
        newton_rows: NewtonRowsState,
        contact_blocks: ContactBlocks,
        contact_state: ContactState,
        contact_info: ContactInfo,
    ):
        for i_entry in range(entry_start, entry_end):
            i_b, i_v, j_v, block = func_read_block(i_entry, contact_blocks, contact_state)
            i_dof = contact_state.vertices.dof_idx[i_v, i_b]
            skew_i = gu.qd_vec_to_skew(contact_state.vertices.pos[i_v, i_b] - self._screw_paths.pivot[i_v, i_b])
            skew_j = gu.qd_vec_to_skew(contact_state.vertices.pos[j_v, i_b] - self._screw_paths.pivot[j_v, i_b])
            block_tt = block
            block_tr = -block @ skew_j
            block_rr = -skew_i @ block @ skew_j
            if i_v != j_v:
                block_tt = block_tt + block.transpose()
                block_tr = block_tr - block.transpose() @ skew_i
                block_rr = block_rr - skew_j @ block.transpose() @ skew_i
            if contact_state.vertices.is_fixed[i_v, i_b]:
                block_tt = qd.Matrix.zero(gs.qd_float, 3, 3)
                block_tr = qd.Matrix.zero(gs.qd_float, 3, 3)
                block_rr = qd.Matrix.zero(gs.qd_float, 3, 3)
            i_t = triplet_start + 3 * (i_entry - entry_start)
            func_write_triplet(i_t, i_dof, i_dof, block_tt, newton_rows.matrix, is_symmetric=True)
            func_write_triplet(i_t + 1, i_dof, i_dof + 3, block_tr, newton_rows.matrix, is_symmetric=True)
            func_write_triplet(i_t + 2, i_dof + 3, i_dof + 3, block_rr, newton_rows.matrix, is_symmetric=True)


@qd.data_oriented
class FEMRigidBlockRoute:
    """Route writing every contact Hessian block between an FEM vertex and a proxy vertex on their rows.

    The block H between an FEM node and a proxy vertex at lever r maps onto the proxy translation and rotation rows as
    H and -H [r]x.
    """

    TRIPLETS_PER_BLOCK = 2

    def __init__(self, route_config: BlockRouteConfig, screw_paths: ScrewPaths) -> None:
        self.route_config = route_config
        self._screw_paths = screw_paths

    @qd.func(requires_top_level=True)
    def func_distribute(
        self,
        entry_start: int,
        entry_end: int,
        triplet_start: int,
        newton_rows: NewtonRowsState,
        contact_blocks: ContactBlocks,
        contact_state: ContactState,
        contact_info: ContactInfo,
    ):
        for i_entry in range(entry_start, entry_end):
            i_b, i_v, j_v, block = func_read_block(i_entry, contact_blocks, contact_state)
            i_dof = contact_state.vertices.dof_idx[i_v, i_b]
            j_dof = contact_state.vertices.dof_idx[j_v, i_b]
            lever = contact_state.vertices.pos[j_v, i_b] - self._screw_paths.pivot[j_v, i_b]
            block_t = block
            block_r = -block @ gu.qd_vec_to_skew(lever)
            if contact_state.vertices.is_fixed[i_v, i_b] or contact_state.vertices.is_fixed[j_v, i_b]:
                block_t = qd.Matrix.zero(gs.qd_float, 3, 3)
                block_r = qd.Matrix.zero(gs.qd_float, 3, 3)
            i_t = triplet_start + 2 * (i_entry - entry_start)
            func_write_triplet(i_t, i_dof, j_dof, block_t, newton_rows.matrix, is_symmetric=True)
            func_write_triplet(i_t + 1, i_dof, j_dof + 3, block_r, newton_rows.matrix, is_symmetric=True)


# ------------------------------------------------------------------------------------
# -------------------------------- polymorphic system --------------------------------
# ------------------------------------------------------------------------------------


@qd.data_oriented
class RigidContactProxySystem:
    """SE(3) collision proxy, KKT constraint elimination, and filter/merit line-search system."""

    def __init__(
        self,
        n_envs: int,
        vertex_start: int,
        contact_proxies: ContactProxies,
        links_state: LinksState,
        links_info: LinksInfo,
        rigid_config,
        contact_state: ContactState,
        rigid_adapter: RigidSolverAdapter | None,
        options: NativeIPCCouplerOptions,
    ) -> None:
        self._n_envs = n_envs
        self._links_state = links_state
        self._links_info = links_info
        self._rigid_config = rigid_config
        self._contact_state = contact_state
        self._rigid_adapter = rigid_adapter
        self._rigid_dofs = rigid_adapter.rigid_dofs if rigid_adapter is not None else None
        self._rigid_links = rigid_adapter.rigid_links if rigid_adapter is not None else None
        self._segment_config: DofSegmentConfig | None = None
        self.proxies_config = ProxiesConfig(has_moving_proxies=bool(not contact_proxies.is_fixed.all()))
        self._screw_paths: ScrewPaths | None = None

        n_proxies = len(contact_proxies.links_idx)
        n_proxy_verts = len(contact_proxies.vertices_proxy_idx)

        self.proxies_info = ProxiesInfo(sizes={PROXIES: n_proxies}, values={"vertex_start": vertex_start})
        self.proxy_vertices_info = ProxyVerticesInfo(sizes={PROXY_VERTICES: n_proxy_verts})
        self.proxies_state = ProxiesState(sizes={PROXIES: n_proxies, ENVS: n_envs})
        self.proxies_info.link_idx.from_numpy(contact_proxies.links_idx.astype(gs.np_int, copy=False))
        self.proxies_info.is_fixed.from_numpy(contact_proxies.is_fixed.astype(bool, copy=False))
        self.proxies_info.body_idx.from_numpy(contact_proxies.body_idx.astype(gs.np_int, copy=False))
        self.proxy_vertices_info.proxy_idx.from_numpy(contact_proxies.vertices_proxy_idx.astype(gs.np_int, copy=False))
        self.proxy_vertices_info.local_pos.from_numpy(
            contact_proxies.vertices_local_pos.astype(gs.np_float, copy=False)
        )

        self.proxies: Proxies | None = None
        self.proxies_envs: ProxiesEnvs | None = None
        self.proxies_filter: ProxiesFilter | None = None
        self.proxy_ls_info: ProxyLineSearchInfo | None = None

        if self.has_moving_proxies:
            assert rigid_adapter is not None
            self.proxies = Proxies(sizes={PROXIES: n_proxies, ENVS: n_envs})
            self.proxies_envs = ProxiesEnvs(sizes={ENVS: n_envs})
            self.proxies_filter = ProxiesFilter(sizes={PROXY_FILTER: max(options.max_iterations, 1), ENVS: n_envs})
            self.proxy_ls_info = ProxyLineSearchInfo(
                values={
                    "eps": gs.EPS,
                    "path_tolerance": 1e-2 * options.d_hat,
                    "solve_tolerance": 1e-4 * options.d_hat,
                    "residual_floor": 1e-12,
                    "guard_tolerance": 1e-6,
                    "energy_roundoff": 1e-12,
                    "merit_roundoff": 1e-12,
                    "armijo": 1e-4,
                    "filter_margin": 1e-5,
                    "stagnation_tolerance": 1e-11,
                    "penalty_ratio": 1.0,
                }
            )

    def build(
        self,
        stages: NewtonStages,
        *,
        kinematic_map_handlers: HandlerGroup,
        contact_system: ContactSystem,
        fem_partition_idx: int,
    ) -> None:
        """Register surface publishing and the contact vertex partition (always), then the moving proxy DOF, contact
        route, KKT, and line-search stages."""
        kinematic_map_handlers.add(self)
        n_vertices = self.proxy_vertices_info.proxy_idx.shape[0]
        partition_idx = contact_system.add_vertex_partition(n_vertices, is_screw_path=self.has_moving_proxies)
        if not self.has_moving_proxies:
            return
        self._screw_paths = contact_system.screw_paths
        gradient_route_config = GradientRouteConfig(partition_idx=partition_idx)
        contact_system.add_gradient_route(RigidGradientRoute(gradient_route_config, self._screw_paths))
        self_route_config = BlockRouteConfig(partition_a_idx=partition_idx, partition_b_idx=partition_idx)
        contact_system.add_block_route(RigidBlockRoute(self_route_config, self._screw_paths))
        fem_route_config = BlockRouteConfig(partition_a_idx=fem_partition_idx, partition_b_idx=partition_idx)
        contact_system.add_block_route(FEMRigidBlockRoute(fem_route_config, self._screw_paths))
        self._segment_config = DofSegmentConfig(segment_idx=stages.dofs.add(self))
        stages.kkt.add(self)
        stages.line_search.add(self)

    @property
    def has_moving_proxies(self) -> bool:
        """Whether a proxy follows a moving rigid link, which makes the proxies join the Newton solve."""
        return self.proxies_config.has_moving_proxies

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield fixed-size Data structs owned by the system (freed by Simulator.destroy)."""
        yield from iter_data(self, "proxies_config")
        for attr in ("proxies_info", "proxy_vertices_info", "proxies_state"):
            yield from iter_data(self, attr)
        if self.has_moving_proxies:
            for attr in (
                "proxies",
                "proxies_envs",
                "proxies_filter",
                "proxy_ls_info",
            ):
                yield from iter_data(self, attr)

    # ---------------------- Coupler stage handlers (@qd.func) ----------------------------

    @qd.func(requires_top_level=True)
    def func_forward_vertices(self):
        """Publish proxy poses and vertices into `contact_state.vertices`."""
        _func_proxies_publish_contact(
            self._contact_state,
            self.proxies_state,
            self._links_state,
            self.proxies_info,
            self.proxy_vertices_info,
            self._links_info,
            self._rigid_config,
        )
        if qd.static(self.proxies_config.has_moving_proxies):
            for i_pv, i_b in qd.ndrange(self.proxy_vertices_info.proxy_idx.shape[0], self.proxies_state.pos.shape[1]):
                i_p = self.proxy_vertices_info.proxy_idx[i_pv]
                i_v = self.proxies_info.vertex_start[None] + i_pv
                self._screw_paths.pivot[i_v, i_b] = self.proxies_state.pos_start[i_p, i_b]
                self._screw_paths.pivot_displacement[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)
                self._screw_paths.rotation[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)

    @qd.func(requires_top_level=True)
    def func_reset_and_forward_vertices(self, envs_mask: qd.Tensor):
        """Snap proxy poses to rigid links in `envs_mask`, then publish vertices to `contact_state.vertices`."""
        _func_proxies_init_pose(
            envs_mask,
            self.proxies_state,
            self._links_state,
            self.proxies_info,
            self._links_info,
            self._rigid_config,
        )
        self.func_forward_vertices()

    @qd.func
    def _func_expand_one(self, i_p: int, i_b: int, dof_vec: qd.Tensor):
        """Map rigid DOF vector `dof_vec` to proxy twist S B dof_vec."""
        twist_pos, twist_rot = self._rigid_adapter.func_link_twist(
            self.proxies_info.link_idx[i_p],
            i_b,
            self.proxies.target_pos[i_p, i_b],
            dof_vec,
        )
        return twist_pos, self.proxies.tangent_rotation[i_p, i_b] @ twist_rot

    @qd.func
    def _func_restrict_one(
        self, i_p: int, i_b: int, force: qd.types.vector(3), torque: qd.types.vector(3), dof_out: qd.Tensor
    ):
        """Add B^T S^T (force, torque) of proxy `i_p` to rigid DOF vector `dof_out`."""
        self._rigid_adapter.func_add_link_wrench(
            self.proxies_info.link_idx[i_p],
            i_b,
            self.proxies.target_pos[i_p, i_b],
            force,
            self.proxies.tangent_rotation[i_p, i_b].transpose() @ torque,
            dof_out,
        )

    # ---------------------- DofHandlers protocol (@qd.func) ------------------------------

    @qd.func
    def func_count_rows(self) -> int:
        """Return the number of scalar DOFs owned by the proxy segment (6 per proxy per env)."""
        return 6 * self.proxies_state.pos.shape[1] * self.proxies_info.link_idx.shape[0]

    @qd.func(requires_top_level=True)
    def func_init_solve(self, envs: NewtonEnvsState):
        """Mark moving proxy links constrained and reset proxy globalization metrics and flags."""
        n_envs = self.proxies_state.pos.shape[1]
        for i_p, i_b in qd.ndrange(self.proxies_info.link_idx.shape[0], n_envs):
            if not self.proxies_info.is_fixed[i_p]:
                EPS = self.proxy_ls_info.eps[None]
                penalty_ratio = self.proxy_ls_info.penalty_ratio[None]
                i_l = self.proxies_info.link_idx[i_p]
                I_l = [i_l, i_b] if qd.static(self._rigid_config.batch_links_info) else i_l
                self._links_state.is_constrained[i_l, i_b] = True
                rotation = gu.qd_quat_to_R(self._links_state.inertial_quat[i_l, i_b], EPS)
                inertia = rotation @ self._links_info.inertial_i[I_l] @ rotation.transpose()
                metric = qd.Matrix.zero(gs.qd_float, 6, 6)
                metric[0:3, 0:3] = (penalty_ratio * self._links_info.inertial_mass[I_l]) * qd.Matrix.identity(
                    gs.qd_float, 3
                )
                metric[3:6, 3:6] = penalty_ratio * inertia
                self.proxies.metric[i_p, i_b] = metric
                self.proxies.dual[i_p, i_b] = qd.Vector.zero(gs.qd_float, 6)
                self.proxies.slack[i_p, i_b] = qd.Vector.zero(gs.qd_float, 6)

        for i_b in range(n_envs):
            self.proxies_envs.is_merit_active[i_b] = False
            self.proxies_envs.is_merit_probe[i_b] = False
            self.proxies_envs.is_merit_evaluated[i_b] = False
            self.proxies_envs.n_filter[i_b] = 0
            self.proxies_envs.is_filter_retry[i_b] = False
            self.proxies_envs.is_restoration[i_b] = False
            self.proxies_envs.is_restoration_entered[i_b] = False
            self.proxies_envs.is_hard_probe[i_b] = False
            self.proxies_envs.is_dual_update[i_b] = False
            self.proxies_envs.penalty[i_b] = 0.0
            self.proxies_envs.penalty_trial[i_b] = 0.0

    @qd.func(requires_top_level=True)
    def func_derive_solve_scope(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        """Publish the rows of every proxy and of every proxy contact vertex."""
        n_proxies = self.proxies_info.link_idx.shape[0]
        n_envs = self.proxies_state.pos.shape[1]
        for i_p, i_b in qd.ndrange(n_proxies, n_envs):
            dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
            i_dof = func_proxy_dof(i_p, i_b, n_proxies, dof_start)
            for k in qd.static(range(6)):
                newton_rows.dofs_env_idx[i_dof + k] = i_b
        for i_pv, i_b in qd.ndrange(self.proxy_vertices_info.proxy_idx.shape[0], n_envs):
            dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
            vertex_start = self.proxies_info.vertex_start[None]
            i_p = self.proxy_vertices_info.proxy_idx[i_pv]
            self._contact_state.vertices.dof_idx[vertex_start + i_pv, i_b] = func_proxy_dof(
                i_p, i_b, n_proxies, dof_start
            )

    @qd.func(requires_top_level=True)
    def func_retrieve_solution(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        """Expand rigid DOF Newton directions into proxy SE(3) directions and update `max_displacement`."""
        n_envs = self.proxies_state.pos.shape[1]
        n_proxies = self.proxies_info.link_idx.shape[0]
        for i_b in range(n_envs):
            self.proxies_envs.is_merit_active[i_b] = False
            self.proxies_envs.is_merit_probe[i_b] = False
            self.proxies_envs.is_merit_evaluated[i_b] = False
        for i_p, i_b in qd.ndrange(n_proxies, n_envs):
            if envs.is_active[i_b] and not self.proxies_info.is_fixed[i_p]:
                dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
                twist_pos, twist_rot = self._func_expand_one(i_p, i_b, self._rigid_dofs.dx)
                particular = self.proxies.particular[i_p, i_b]
                direction_pos = twist_pos + particular[0:3]
                direction_rot = twist_rot + particular[3:6]
                slack = qd.Vector.zero(gs.qd_float, 6)
                if self.proxies_envs.is_restoration[i_b]:
                    i_dof = func_proxy_dof(i_p, i_b, n_proxies, dof_start)
                    slack_pos = -func_read_vec3(newton_rows.solution, i_dof)
                    slack_rot = -func_read_vec3(newton_rows.solution, i_dof + 3)
                    slack[0:3] = slack_pos
                    slack[3:6] = slack_rot
                    direction_pos = direction_pos + slack_pos
                    direction_rot = direction_rot + self.proxies.normal_rotation[i_p, i_b] @ slack_rot
                self.proxies.slack[i_p, i_b] = slack
                self.proxies.direction_pos[i_p, i_b] = direction_pos
                self.proxies.direction_rot[i_p, i_b] = direction_rot
                self.proxies.pos_iter[i_p, i_b] = self.proxies_state.pos[i_p, i_b]
                self.proxies.quat_iter[i_p, i_b] = self.proxies_state.quat[i_p, i_b]
                qd.atomic_max(
                    envs.max_displacement[i_b],
                    direction_pos.norm() + self.proxies_state.surface_radius[i_p, i_b] * direction_rot.norm(),
                )

    @qd.func(requires_top_level=True)
    def func_scale_direction(self, envs_mask: qd.Tensor, scale: qd.Tensor):
        """Scale proxy SE(3) search directions by per-env `scale`."""
        for i_p, i_b in qd.ndrange(self.proxies_info.link_idx.shape[0], self.proxies.constraint.shape[1]):
            if envs_mask[i_b] and not self.proxies_info.is_fixed[i_p]:
                self.proxies.direction_pos[i_p, i_b] = scale[i_b] * self.proxies.direction_pos[i_p, i_b]
                self.proxies.direction_rot[i_p, i_b] = scale[i_b] * self.proxies.direction_rot[i_p, i_b]

    @qd.func(requires_top_level=True)
    def func_step_forward(self, envs_mask: qd.Tensor, alpha: qd.Tensor, errno: qd.Tensor):
        """Advance proxies to trial step `alpha[i_b]` and evaluate exact trial pose defect against `rigid_dofs.x`."""
        n_envs = self.proxies_state.pos.shape[1]
        for i_p, i_b in qd.ndrange(self.proxies_info.link_idx.shape[0], n_envs):
            if envs_mask[i_b] and not self.proxies_info.is_fixed[i_p]:
                step = alpha[i_b]
                self.proxies_state.pos[i_p, i_b] = (
                    self.proxies.pos_iter[i_p, i_b] + step * self.proxies.direction_pos[i_p, i_b]
                )
                self.proxies_state.quat[i_p, i_b] = gu.qd_transform_quat_by_quat(
                    self.proxies.quat_iter[i_p, i_b], gu.qd_rotvec_to_quat(step * self.proxies.direction_rot[i_p, i_b])
                )
        for i_pv, i_b in qd.ndrange(self.proxy_vertices_info.proxy_idx.shape[0], n_envs):
            vertex_start = self.proxies_info.vertex_start[None]
            i_p = self.proxy_vertices_info.proxy_idx[i_pv]
            if envs_mask[i_b] and not self.proxies_info.is_fixed[i_p]:
                i_v = vertex_start + i_pv
                pos = self.proxies_state.pos[i_p, i_b]
                self._contact_state.vertices.pos[i_v, i_b] = func_proxy_vertex_pos(
                    i_pv, i_b, pos, self.proxies_state.quat[i_p, i_b], self.proxies_state, self.proxy_vertices_info
                )
                self._screw_paths.pivot[i_v, i_b] = pos

        self._rigid_adapter.func_compute_kinematics(has_motions=False)
        for i_b in range(n_envs):
            if envs_mask[i_b]:
                self.proxies_envs.trial_max_residual[i_b] = 0.0
                self.proxies_envs.penalty_trial[i_b] = 0.0
        for i_p, i_b in qd.ndrange(self.proxies_info.link_idx.shape[0], n_envs):
            if envs_mask[i_b] and not self.proxies_info.is_fixed[i_p]:
                guard_tolerance = self.proxy_ls_info.guard_tolerance[None]
                i_l = self.proxies_info.link_idx[i_p]
                target_pos, target_quat = gu.qd_transform_pos_quat_by_trans_quat(
                    self.proxies_state.inertial_pos[i_p, i_b],
                    self.proxies_state.inertial_quat[i_p, i_b],
                    self._rigid_adapter.kinematics.links_pos[i_l, i_b],
                    self._rigid_adapter.kinematics.links_quat[i_l, i_b],
                )
                constraint = func_proxy_constraint(
                    self.proxies_state.pos[i_p, i_b], self.proxies_state.quat[i_p, i_b], target_pos, target_quat
                )
                residual = func_surface_residual(constraint, self.proxies_state.surface_radius[i_p, i_b])
                qd.atomic_max(self.proxies_envs.trial_max_residual[i_b], residual)
                path_limit = self.proxies.path_limit[i_p, i_b]
                if residual > path_limit + guard_tolerance * (1.0 + path_limit):
                    qd.atomic_or(errno[i_b], int(NEWTON_ERROR_CODE.INVALID_FEASIBILITY_PATH))
                if self.proxies_envs.is_restoration[i_b]:
                    metric = self.proxies.metric[i_p, i_b]
                    penalty = self.proxies.dual[i_p, i_b].dot(constraint) + 0.5 * constraint.dot(metric @ constraint)
                    qd.atomic_add(self.proxies_envs.penalty_trial[i_b], penalty)

    @qd.func(requires_top_level=True)
    def func_commit_solve(self, envs: NewtonEnvsState, errno: qd.Tensor):
        """Restore proxy poses to start-of-solve values in any failed environment."""
        for i_p, i_b in qd.ndrange(*self.proxies_state.pos.shape):
            if errno[i_b] != 0:
                self.proxies_state.pos[i_p, i_b] = self.proxies_state.pos_start[i_p, i_b]
                self.proxies_state.quat[i_p, i_b] = self.proxies_state.quat_start[i_p, i_b]

    # ---------------------- KKTHandlers protocol (@qd.func) ------------------------------

    @qd.func(requires_top_level=True)
    def func_kkt_linearize(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        """Evaluate scratch FK at x and build proxy pose defect maps."""
        self._rigid_adapter.func_compute_kinematics(has_motions=True)
        n_proxies = self.proxies_info.link_idx.shape[0]
        n_envs = self.proxies_state.pos.shape[1]
        for i_b in range(n_envs):
            self.proxies_envs.max_residual[i_b] = 0.0
            if envs.is_active[i_b]:
                envs.energy_start[i_b] = envs.energy_start[i_b] - self.proxies_envs.penalty[i_b]
                self.proxies_envs.penalty[i_b] = 0.0
        for i_p, i_b in qd.ndrange(n_proxies, n_envs):
            if not self.proxies_info.is_fixed[i_p]:
                i_l = self.proxies_info.link_idx[i_p]
                target_pos, target_quat = gu.qd_transform_pos_quat_by_trans_quat(
                    self.proxies_state.inertial_pos[i_p, i_b],
                    self.proxies_state.inertial_quat[i_p, i_b],
                    self._rigid_adapter.kinematics.links_pos[i_l, i_b],
                    self._rigid_adapter.kinematics.links_quat[i_l, i_b],
                )
                constraint = func_proxy_constraint(
                    self.proxies_state.pos[i_p, i_b], self.proxies_state.quat[i_p, i_b], target_pos, target_quat
                )
                tangent_rotation, normal_rotation, particular = func_proxy_maps(constraint)
                self.proxies.target_pos[i_p, i_b] = target_pos
                self.proxies.constraint[i_p, i_b] = constraint
                self.proxies.tangent_rotation[i_p, i_b] = tangent_rotation
                self.proxies.normal_rotation[i_p, i_b] = normal_rotation
                self.proxies.particular[i_p, i_b] = particular
                residual = func_surface_residual(constraint, self.proxies_state.surface_radius[i_p, i_b])
                qd.atomic_max(self.proxies_envs.max_residual[i_b], residual)
                if envs.is_active[i_b]:
                    metric = self.proxies.metric[i_p, i_b]
                    if self.proxies_envs.is_dual_update[i_b]:
                        self.proxies.dual[i_p, i_b] = self.proxies.dual[i_p, i_b] + metric @ constraint
                    if self.proxies_envs.is_restoration[i_b]:
                        penalty = self.proxies.dual[i_p, i_b].dot(constraint) + 0.5 * constraint.dot(
                            metric @ constraint
                        )
                        qd.atomic_add(self.proxies_envs.penalty[i_b], penalty)
                        qd.atomic_add(envs.energy_start[i_b], penalty)
        for i_b in range(n_envs):
            if envs.is_active[i_b]:
                self.proxies_envs.is_dual_update[i_b] = False
                self.proxies_envs.is_restoration_entered[i_b] = False

    @qd.func(requires_top_level=True)
    def func_kkt_reduce(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        """Extract link contact stiffness and reduce proxy RHS into `rigid_dofs.gradient` without touching p/Ap."""
        n_proxies = self.proxies_info.link_idx.shape[0]
        n_envs = self.proxies.constraint.shape[1]
        for i_d, i_b in qd.ndrange(*self._rigid_dofs.gradient.shape):
            self._rigid_dofs.gradient[i_d, i_b] = 0.0
        for i_l, i_b in qd.ndrange(*self._rigid_links.stiffness.shape):
            self._rigid_links.stiffness[i_l, i_b] = qd.Matrix.zero(gs.qd_float, 6, 6)
        for i_p, i_b in qd.ndrange(n_proxies, n_envs):
            self.proxies.hessian_particular_pos[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)
            self.proxies.hessian_particular_rot[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)

        for i_entry in range(newton_rows.matrix.n_entries[None]):
            dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
            dof_end = newton_rows.segments_start[qd.static(self._segment_config.segment_idx + 1)]
            _func_accumulate_proxy_bcoo_entry(
                i_entry,
                n_proxies,
                dof_start,
                dof_end,
                newton_rows,
                envs,
                self._rigid_links,
                self.proxies,
                self.proxies_info,
            )

        for i_p, i_b in qd.ndrange(n_proxies, n_envs):
            if not self.proxies_info.is_fixed[i_p]:
                i_l = self.proxies_info.link_idx[i_p]
                self.proxies.hessian[i_p, i_b] = self._rigid_links.stiffness[i_l, i_b]
                lever_skew = gu.qd_vec_to_skew(self._links_state.inertial_pos[i_l, i_b])
                lift = qd.Matrix.identity(gs.qd_float, 6)
                lift[0:3, 3:6] = -lever_skew
                lift[3:6, 3:6] = self.proxies.tangent_rotation[i_p, i_b]
                self._rigid_links.stiffness[i_l, i_b] = lift.transpose() @ self._rigid_links.stiffness[i_l, i_b] @ lift

        for i_p, i_b in qd.ndrange(n_proxies, n_envs):
            dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
            i_dof = func_proxy_dof(i_p, i_b, n_proxies, dof_start)
            slack_force = qd.Vector.zero(gs.qd_float, 3)
            slack_torque = qd.Vector.zero(gs.qd_float, 3)
            if envs.is_active[i_b] and not self.proxies_info.is_fixed[i_p]:
                gradient_pos = func_read_vec3(newton_rows.gradient, i_dof)
                gradient_rot = func_read_vec3(newton_rows.gradient, i_dof + 3)
                product_pos = self.proxies.hessian_particular_pos[i_p, i_b]
                product_rot = self.proxies.hessian_particular_rot[i_p, i_b]
                grad_vec = qd.Vector.zero(gs.qd_float, 6)
                grad_vec[0:3] = gradient_pos
                grad_vec[3:6] = gradient_rot
                self.proxies.gradient[i_p, i_b] = grad_vec
                force = gradient_pos + product_pos
                torque = gradient_rot + product_rot
                self._func_restrict_one(i_p, i_b, force, torque, self._rigid_dofs.gradient)
                if self.proxies_envs.is_restoration[i_b]:
                    dual = self.proxies.dual[i_p, i_b]
                    slack_force = force + dual[0:3]
                    slack_torque = self.proxies.normal_rotation[i_p, i_b].transpose() @ torque + dual[3:6]
            func_write_vec3(newton_rows.gradient, i_dof, slack_force)
            func_write_vec3(newton_rows.gradient, i_dof + 3, slack_torque)

    @qd.func(requires_top_level=True)
    def func_kkt_precondition_slack(self, newton_rows: NewtonRowsState):
        """Set proxy block-Jacobi preconditioner (nonzero only during restoration)."""
        n_proxies = self.proxies_info.link_idx.shape[0]
        for i_p, i_b in qd.ndrange(n_proxies, self.proxies.constraint.shape[1]):
            dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
            i_dof = func_proxy_dof(i_p, i_b, n_proxies, dof_start)
            jacobi_pos = qd.Matrix.zero(gs.qd_float, 3, 3)
            jacobi_rot = qd.Matrix.zero(gs.qd_float, 3, 3)
            if self.proxies_envs.is_restoration[i_b] and not self.proxies_info.is_fixed[i_p]:
                hessian = self.proxies.hessian[i_p, i_b]
                metric = self.proxies.metric[i_p, i_b]
                normal_rotation = self.proxies.normal_rotation[i_p, i_b]
                block_pos = hessian[0:3, 0:3] + metric[0:3, 0:3]
                block_rot = normal_rotation.transpose() @ hessian[3:6, 3:6] @ normal_rotation + metric[3:6, 3:6]
                jacobi_pos = block_pos.inverse()
                jacobi_rot = block_rot.inverse()
            i_block = i_dof // 3
            newton_rows.jacobi[i_block] = jacobi_pos
            newton_rows.jacobi[i_block + 1] = jacobi_rot

    @qd.func(requires_top_level=True)
    def func_kkt_expand(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        """Expand rigid DOF PCG search direction `p` into proxy DOFs before the BCOO matvec."""
        n_proxies = self.proxies_info.link_idx.shape[0]
        for i_p, i_b in qd.ndrange(n_proxies, self.proxies.constraint.shape[1]):
            if envs.is_pcg_active[i_b] and not self.proxies_info.is_fixed[i_p]:
                dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
                i_dof = func_proxy_dof(i_p, i_b, n_proxies, dof_start)
                twist_pos, twist_rot = self._func_expand_one(i_p, i_b, self._rigid_dofs.p)
                if self.proxies_envs.is_restoration[i_b]:
                    slack_pos = func_read_vec3(newton_rows.p, i_dof)
                    slack_rot = func_read_vec3(newton_rows.p, i_dof + 3)
                    slack_vec = qd.Vector.zero(gs.qd_float, 6)
                    slack_vec[0:3] = slack_pos
                    slack_vec[3:6] = slack_rot
                    self.proxies.slack_search[i_p, i_b] = slack_vec
                    twist_pos = twist_pos + slack_pos
                    twist_rot = twist_rot + self.proxies.normal_rotation[i_p, i_b] @ slack_rot
                func_write_vec3(newton_rows.p, i_dof, twist_pos)
                func_write_vec3(newton_rows.p, i_dof + 3, twist_rot)

    @qd.func(requires_top_level=True)
    def func_kkt_restrict(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        """Restrict proxy BCOO products back into `rigid_dofs.Ap` and restore slack DOF vectors."""
        n_proxies = self.proxies_info.link_idx.shape[0]
        for i_p, i_b in qd.ndrange(n_proxies, self.proxies.constraint.shape[1]):
            if envs.is_pcg_active[i_b]:
                dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
                i_dof = func_proxy_dof(i_p, i_b, n_proxies, dof_start)
                product_pos = qd.Vector.zero(gs.qd_float, 3)
                product_rot = qd.Vector.zero(gs.qd_float, 3)
                slack_pos = qd.Vector.zero(gs.qd_float, 3)
                slack_rot = qd.Vector.zero(gs.qd_float, 3)
                if not self.proxies_info.is_fixed[i_p]:
                    force = func_read_vec3(newton_rows.Ap, i_dof)
                    torque = func_read_vec3(newton_rows.Ap, i_dof + 3)
                    self._func_restrict_one(i_p, i_b, force, torque, self._rigid_dofs.Ap)
                    if self.proxies_envs.is_restoration[i_b]:
                        slack = self.proxies.slack_search[i_p, i_b]
                        product = self.proxies.metric[i_p, i_b] @ slack
                        slack_pos = slack[0:3]
                        slack_rot = slack[3:6]
                        product_pos = force + product[0:3]
                        product_rot = self.proxies.normal_rotation[i_p, i_b].transpose() @ torque + product[3:6]
                func_write_vec3(newton_rows.Ap, i_dof, product_pos)
                func_write_vec3(newton_rows.Ap, i_dof + 3, product_rot)
                func_write_vec3(newton_rows.p, i_dof, slack_pos)
                func_write_vec3(newton_rows.p, i_dof + 3, slack_rot)

    # ---------------------- LineSearchHandlers protocol (@qd.func) -----------------------

    @qd.func(requires_top_level=True)
    def func_reset_energy_penalty(self, envs_mask: qd.Tensor):
        """Clear accumulated slack penalty when adaptive parameters refresh `energy_start`."""
        for i_b in range(self.proxies_envs.penalty.shape[0]):
            if envs_mask[i_b]:
                self.proxies_envs.penalty[i_b] = 0.0

    @qd.func(requires_top_level=True)
    def func_limit_direction(self, envs: NewtonEnvsState, dof_handlers: qd.template()):
        """Apply FK-defect prefix cap across all DOF handlers and publish proxy vertex sweeps."""
        n_envs = self.proxies_envs.fk_alpha.shape[0]
        for i_b in range(n_envs):
            self.proxies_envs.fk_alpha[i_b] = 1.0
        for i_p, i_b in qd.ndrange(self.proxies_info.link_idx.shape[0], n_envs):
            if envs.is_active[i_b] and not self.proxies_info.is_fixed[i_p]:
                path_tolerance = self.proxy_ls_info.path_tolerance[None]
                radius = self.proxies_state.surface_radius[i_p, i_b]
                h0 = func_surface_residual(self.proxies.constraint[i_p, i_b], radius)
                limit = qd.max(path_tolerance, h0)
                self.proxies.path_limit[i_p, i_b] = limit
                rate_proxy = self.proxies.direction_rot[i_p, i_b].norm()
                curvature = rate_proxy * rate_proxy * radius + self._rigid_adapter.func_link_chain_curvature(
                    self.proxies_info.link_idx[i_p], i_b, radius
                )
                h_slack = func_surface_residual(self.proxies.slack[i_p, i_b], radius)
                alpha = func_fk_defect_prefix_cap(h0, h_slack, curvature, limit)
                qd.atomic_min(self.proxies_envs.fk_alpha[i_b], alpha)

        for i_b in range(n_envs):
            if envs.is_active[i_b]:
                self.proxies_envs.is_displacement_converged[i_b] = envs.is_converged[i_b]
                if self.proxies_envs.fk_alpha[i_b] < 1.0:
                    envs.is_converged[i_b] = False

        dof_handlers.func_scale_direction(envs.is_active, self.proxies_envs.fk_alpha)

        for i_pv, i_b in qd.ndrange(self.proxy_vertices_info.proxy_idx.shape[0], n_envs):
            vertex_start = self.proxies_info.vertex_start[None]
            i_p = self.proxy_vertices_info.proxy_idx[i_pv]
            if envs.is_active[i_b] and not self.proxies_info.is_fixed[i_p]:
                i_v = vertex_start + i_pv
                pivot = self.proxies.pos_iter[i_p, i_b]
                direction_pos = self.proxies.direction_pos[i_p, i_b]
                direction_rot = self.proxies.direction_rot[i_p, i_b]
                lever = self._contact_state.vertices.pos[i_v, i_b] - pivot
                self._screw_paths.pivot[i_v, i_b] = pivot
                self._screw_paths.pivot_displacement[i_v, i_b] = direction_pos
                self._screw_paths.rotation[i_v, i_b] = direction_rot
                self._contact_state.vertices.displacement[i_v, i_b] = (
                    direction_pos + gu.qd_transform_by_quat(lever, gu.qd_rotvec_to_quat(direction_rot)) - lever
                )

    @qd.func(requires_top_level=True)
    def func_probe_merit(
        self,
        newton_rows: NewtonRowsState,
        envs: NewtonEnvsState,
        loops: NewtonLoopsState,
    ):
        """Compute directional derivative g . d for merit E + rho h without touching `newton_rows.p` / `Ap`."""
        n_envs = envs.is_active.shape[0]
        n_proxies = self.proxies_info.link_idx.shape[0]
        n_total_dofs = newton_rows.segments_start[newton_rows.segments_start.shape[0] - 1]
        for i_b in range(n_envs):
            if self.proxies_envs.is_merit_probe[i_b]:
                self.proxies_envs.merit_slope[i_b] = 0.0
        for i_dof in range(n_total_dofs):
            proxy_dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
            proxy_dof_end = newton_rows.segments_start[qd.static(self._segment_config.segment_idx + 1)]
            if i_dof < proxy_dof_start or i_dof >= proxy_dof_end:
                i_b = newton_rows.dofs_env_idx[i_dof]
                if self.proxies_envs.is_merit_probe[i_b]:
                    d_dof = -self.proxies_envs.fk_alpha[i_b] * newton_rows.solution[i_dof]
                    qd.atomic_add(self.proxies_envs.merit_slope[i_b], newton_rows.gradient[i_dof] * d_dof)
        for i_d, i_b in qd.ndrange(*self._rigid_dofs.dx.shape):
            if self.proxies_envs.is_merit_probe[i_b]:
                qd.atomic_add(
                    self.proxies_envs.merit_slope[i_b],
                    self._rigid_dofs.gradient[i_d, i_b] * self._rigid_dofs.dx[i_d, i_b],
                )
        # Subtract d_p . (H_{p,non-proxy} d_{non-proxy}) directly from BCOO cross entries
        for i_entry in range(newton_rows.matrix.n_entries[None]):
            if loops.is_line_search_running[()] == int(LINE_SEARCH_STATE.MERIT_PROBE):
                proxy_dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
                proxy_dof_end = newton_rows.segments_start[qd.static(self._segment_config.segment_idx + 1)]
                i_dof, j_dof, block = func_read_entry(i_entry, newton_rows.matrix, block_rows=3, block_cols=3)
                if i_dof < proxy_dof_start and j_dof >= proxy_dof_start and j_dof < proxy_dof_end:
                    rel_j = j_dof - proxy_dof_start
                    i_pb = rel_j // 6
                    i_p = i_pb % n_proxies
                    i_b = i_pb // n_proxies
                    if self.proxies_envs.is_merit_probe[i_b] and not self.proxies_info.is_fixed[i_p]:
                        is_rot = (rel_j % 6) // 3
                        part = self.proxies.particular[i_p, i_b]
                        d_p = part[3:6] if is_rot == 1 else part[0:3]
                        d_other = -self.proxies_envs.fk_alpha[i_b] * func_read_vec3(newton_rows.solution, i_dof)
                        qd.atomic_add(self.proxies_envs.merit_slope[i_b], -d_other.dot(block @ d_p))
                elif i_dof >= proxy_dof_start and i_dof < proxy_dof_end and j_dof >= proxy_dof_end:
                    rel_i = i_dof - proxy_dof_start
                    i_pb = rel_i // 6
                    i_p = i_pb % n_proxies
                    i_b = i_pb // n_proxies
                    if self.proxies_envs.is_merit_probe[i_b] and not self.proxies_info.is_fixed[i_p]:
                        is_rot = (rel_i % 6) // 3
                        part = self.proxies.particular[i_p, i_b]
                        d_p = part[3:6] if is_rot == 1 else part[0:3]
                        d_other = -self.proxies_envs.fk_alpha[i_b] * func_read_vec3(newton_rows.solution, j_dof)
                        qd.atomic_add(self.proxies_envs.merit_slope[i_b], -d_p.dot(block @ d_other))
        for i_p, i_b in qd.ndrange(n_proxies, n_envs):
            if self.proxies_envs.is_merit_probe[i_b] and not self.proxies_info.is_fixed[i_p]:
                twist_pos, twist_rot = self._func_expand_one(i_p, i_b, self._rigid_dofs.dx)
                gradient = self.proxies.gradient[i_p, i_b]
                wrench_pos = gradient[0:3] + self.proxies.hessian_particular_pos[i_p, i_b]
                wrench_rot = gradient[3:6] + self.proxies.hessian_particular_rot[i_p, i_b]
                slope = (
                    gradient[0:3].dot(self.proxies.direction_pos[i_p, i_b])
                    + gradient[3:6].dot(self.proxies.direction_rot[i_p, i_b])
                    - wrench_pos.dot(twist_pos)
                    - wrench_rot.dot(twist_rot)
                )
                qd.atomic_add(self.proxies_envs.merit_slope[i_b], slope)
        for i_b in range(n_envs):
            if self.proxies_envs.is_merit_probe[i_b]:
                solve_tolerance = self.proxy_ls_info.solve_tolerance[None]
                residual_floor = self.proxy_ls_info.residual_floor[None]
                energy_roundoff = self.proxy_ls_info.energy_roundoff[None]
                scale = self.proxies_envs.fk_alpha[i_b]
                h0 = self.proxies_envs.max_residual[i_b]
                h_rate = scale * h0
                slope = self.proxies_envs.merit_slope[i_b]
                slope_floor = energy_roundoff * (1.0 + qd.abs(envs.energy_start[i_b]))
                rho = gs.qd_float(0.0)
                is_merit_active = (
                    h0 > residual_floor and h0 <= solve_tolerance and h_rate > residual_floor and slope > slope_floor
                )
                if is_merit_active:
                    rho = (slope + qd.max(slope_floor, qd.abs(slope))) / h_rate
                    self.proxies_envs.merit_slope[i_b] = slope - rho * h_rate
                self.proxies_envs.merit_rho[i_b] = rho
                self.proxies_envs.is_merit_active[i_b] = is_merit_active
                self.proxies_envs.is_merit_probe[i_b] = False

    @qd.func(requires_top_level=True)
    def func_evaluate_trial(self, envs: NewtonEnvsState, loops: NewtonLoopsState, info: NewtonInfo):
        """Accept or backtrack each env's trial step using energy, merit, filter, and restoration rules."""
        for i_b in range(envs.is_active.shape[0]):
            if envs.is_line_search_active[i_b]:
                max_trials = info.line_search_max_iterations[None]
                solve_tolerance = self.proxy_ls_info.solve_tolerance[None]
                residual_floor = self.proxy_ls_info.residual_floor[None]
                filter_margin = self.proxy_ls_info.filter_margin[None]
                energy = envs.energy_trial[i_b] + self.proxies_envs.penalty_trial[i_b]
                energy_start = envs.energy_start[i_b]
                residual = self.proxies_envs.trial_max_residual[i_b]
                residual_start = self.proxies_envs.max_residual[i_b]
                is_restoration = self.proxies_envs.is_restoration[i_b]
                is_forced = envs.is_converged[i_b] or envs.failure[i_b] != NEWTON_FAILURE.NONE
                is_energy_ok = energy <= energy_start + self.proxy_ls_info.energy_roundoff[None] * (
                    1.0 + qd.abs(energy_start)
                )
                is_accepted = is_energy_ok
                is_merit_ok = False
                is_feasibility = False
                is_probe = (
                    not is_forced
                    and not is_restoration
                    and not is_energy_ok
                    and not self.proxies_envs.is_merit_active[i_b]
                    and not self.proxies_envs.is_merit_evaluated[i_b]
                    and not self.proxies_envs.is_filter_retry[i_b]
                    and not self.proxies_envs.is_hard_probe[i_b]
                    and residual_start > residual_floor
                    and residual_start <= solve_tolerance
                    and residual < residual_start
                )
                if not is_forced and not is_restoration and not is_probe:
                    if self.proxies_envs.is_merit_active[i_b] and not is_energy_ok:
                        rho = self.proxies_envs.merit_rho[i_b]
                        merit_start = energy_start + rho * residual_start
                        merit_bound = (
                            merit_start
                            + self.proxy_ls_info.armijo[None] * envs.alpha_ls[i_b] * self.proxies_envs.merit_slope[i_b]
                        )
                        is_merit_ok = energy + rho * residual <= merit_bound + self.proxy_ls_info.merit_roundoff[
                            None
                        ] * (1.0 + qd.abs(merit_start))
                        is_accepted = is_merit_ok
                    is_feasibility = residual_start > solve_tolerance or self.proxies_envs.is_filter_retry[i_b]
                    if is_feasibility:
                        is_accepted = _func_is_filter_accepted(
                            i_b,
                            residual,
                            energy,
                            residual_start,
                            energy_start,
                            filter_margin,
                            self.proxies_envs,
                            self.proxies_filter,
                        )
                if is_probe:
                    self.proxies_envs.is_merit_probe[i_b] = True
                    self.proxies_envs.is_merit_evaluated[i_b] = True
                    qd.atomic_max(loops.is_line_search_running[()], int(LINE_SEARCH_STATE.MERIT_PROBE))
                else:
                    i_trial = envs.n_line_search_iterations[i_b]
                    if not is_forced:
                        envs.n_line_search_iterations[i_b] = i_trial + 1
                    is_exhausted = not is_forced and not is_accepted and i_trial + 1 >= max_trials
                    is_entering_restoration = is_exhausted and not is_restoration and residual > solve_tolerance
                    is_deep = (
                        is_accepted
                        and not is_feasibility
                        and not is_merit_ok
                        and i_trial >= 3
                        and i_trial + 3 >= max_trials
                    )
                    is_filter_retry = (
                        not is_forced
                        and not is_restoration
                        and not is_feasibility
                        and residual_start > residual_floor
                        and residual < residual_start
                        and (is_exhausted or is_deep)
                    )
                    if is_entering_restoration:
                        self.proxies_envs.is_restoration[i_b] = True
                        self.proxies_envs.is_restoration_entered[i_b] = True
                        self.proxies_envs.is_hard_probe[i_b] = False
                    if is_accepted or is_exhausted or is_forced:
                        if not is_forced and not is_restoration and not is_entering_restoration:
                            if is_filter_retry:
                                self.proxies_envs.is_filter_retry[i_b] = True
                            if is_feasibility:
                                _func_update_feasibility_filter(
                                    i_b, residual, energy, self.proxies_envs, self.proxies_filter
                                )
                            if is_exhausted:
                                stagnation = self.proxy_ls_info.stagnation_tolerance[None] * (
                                    1.0 + qd.abs(energy_start)
                                )
                                if (
                                    self.proxies_envs.is_displacement_converged[i_b]
                                    and residual <= solve_tolerance
                                    and qd.abs(energy - energy_start) <= stagnation
                                ):
                                    envs.is_converged[i_b] = True
                        envs.is_line_search_active[i_b] = False
                        envs.energy_start[i_b] = energy
                        self.proxies_envs.penalty[i_b] = self.proxies_envs.penalty_trial[i_b]
                    else:
                        envs.alpha_ls[i_b] = info.line_search_shrink[None] * envs.alpha_ls[i_b]
                        qd.atomic_max(loops.is_line_search_running[()], int(LINE_SEARCH_STATE.RUNNING))

    @qd.func
    def func_check_feasibility(self, i_b: int, is_converged: bool, is_failed: bool, errno: qd.Tensor):
        """Enforce proxy pose feasibility and restoration state transitions at the end of a Newton iteration."""
        is_feasible = self.proxies_envs.trial_max_residual[i_b] <= self.proxy_ls_info.solve_tolerance[None]
        if self.proxies_envs.is_restoration[i_b]:
            if not self.proxies_envs.is_restoration_entered[i_b]:
                self.proxies_envs.is_dual_update[i_b] = not is_feasible
                self.proxies_envs.is_restoration[i_b] = False
                self.proxies_envs.is_hard_probe[i_b] = True
            is_converged = False
        elif self.proxies_envs.is_hard_probe[i_b]:
            if is_converged and is_feasible:
                self.proxies_envs.is_hard_probe[i_b] = False
            else:
                is_converged = False
        else:
            is_converged = is_converged and is_feasible
        is_failed = is_failed or (errno[i_b] & int(NEWTON_ERROR_CODE.INVALID_FEASIBILITY_PATH)) != 0
        return is_converged, is_failed
