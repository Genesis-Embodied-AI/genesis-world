"""The rigid solver in the global Newton solve of the implicit material point method (MPM) solver.

The unknowns of the dofs of the rigid solver join the Newton solve of the substep, which evaluates the cost of its
constraint solve, its gradient, its Hessian and the factor of the Hessian through the functions of its own constraint
solver. The links of the rigid solver take the forces and the stiffness of the contacts of the particles, which the
kinematic maps of the chains of the links carry to the dofs.
"""

import quadrants as qd

import genesis as gs
from genesis.engine.solvers.rigid.abd.forward_dynamics import (
    func_dofs_to_links_spatial_motion_per_root,
    func_fold_links_spatial_force_to_dofs_per_root,
    func_solve_mass_per_env,
)
from genesis.engine.solvers.rigid.constraint.data import ConstraintState
from genesis.engine.solvers.rigid.constraint.solver import (
    func_apply_constraint_hessian_per_env,
    func_cholesky_solve_per_island,
    func_clear_links_constrained,
    func_compute_envelope_per_island,
    func_group_rows_by_island,
    func_initialize_Ma,
    func_update_constraint,
)
from genesis.engine.solvers.rigid.data import (
    DOFS,
    LINKS,
    RIGID_ERROR_CODE,
    DofsState,
    DynState,
    IslandState,
    LinksInfo,
    RigidInfo,
)
from genesis.utils.data import ENVS, Data, DataKind, field
from genesis.utils.misc import qd_isfinite
from genesis.utils.simt import ExactSums, func_exact_sum_add, qd_block_sum


class NewtonRigidDofs(Data, kind=DataKind.SCRATCH, shape=(DOFS, ENVS)):
    """Unknowns of the rigid dofs in the global Newton solve, x = dt**2 * qacc, with their linear-solve vectors."""

    x: qd.Tensor = field(float)
    x_start: qd.Tensor = field(float)
    dx: qd.Tensor = field(float)
    qacc: qd.Tensor = field(float)
    Ma: qd.Tensor = field(float)
    gradient: qd.Tensor = field(float)
    solution: qd.Tensor = field(float)
    r: qd.Tensor = field(float)
    z: qd.Tensor = field(float)
    p: qd.Tensor = field(float)
    Ap: qd.Tensor = field(float)


class NewtonRigidLinks(Data, kind=DataKind.SCRATCH, shape=(LINKS, ENVS)):
    """Per-link spatial displacements, particle-contact forces and 6 x 6 subtree contact stiffnesses."""

    motion_vel: qd.Tensor = field((float, 3))
    motion_ang: qd.Tensor = field((float, 3))
    force_vel: qd.Tensor = field((float, 3))
    force_ang: qd.Tensor = field((float, 3))
    stiffness: qd.Tensor = field((float, (6, 6)))
    link_sums: ExactSums


@qd.func
def _func_add_island_hessian_pair(
    i_b: int,
    i_d1: int,
    i_d2: int,
    i_slot1: int,
    f1_vel: qd.types.vector(3),
    f1_ang: qd.types.vector(3),
    dofs_state: DofsState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    value = f1_vel.dot(dofs_state.cdof_vel[i_d2, i_b]) + f1_ang.dot(dofs_state.cdof_ang[i_d2, i_b])
    if qd.static(rigid_config.enable_jacobi_equilibration):
        value = value * constraint_state.nt_jacobi[i_d1, i_b] * constraint_state.nt_jacobi[i_d2, i_b]
    i_row = i_d1
    i_col = i_d2
    if i_slot1 < island_state.dofs_slot_idx[i_d2, i_b]:
        i_row = i_d2
        i_col = i_d1
    constraint_state.nt_H[i_b, i_row, i_col] = constraint_state.nt_H[i_b, i_row, i_col] + value


@qd.data_oriented
class RigidContactStiffness:
    """Extra Hessian hook adding pre-folded subtree link contact stiffnesses J^T K J to each island Cholesky factor."""

    has_extra_hessian = True

    def __init__(self, rigid_links: NewtonRigidLinks, dofs_state: DofsState, links_info: LinksInfo) -> None:
        self.rigid_links = rigid_links
        self.dofs_state = dofs_state
        self.links_info = links_info

    @qd.func
    def func_add_island_hessian_per_island(
        self,
        i_b: int,
        i_island: int,
        island_state: IslandState,
        constraint_state: ConstraintState,
        rigid_config: qd.template(),
    ):
        for i_l1 in range(self.rigid_links.stiffness.shape[0]):
            is_in_island = True
            if qd.static(not rigid_config.is_single_island):
                is_in_island = island_state.links_island_idx[i_l1, i_b] == i_island
            if is_in_island:
                K_sub = self.rigid_links.stiffness[i_l1, i_b]
                if K_sub.norm_sqr() > 0.0:
                    I_l1 = [i_l1, i_b] if qd.static(rigid_config.batch_links_info) else i_l1
                    dof_start1 = self.links_info.dof_start[I_l1]
                    for i_d1 in range(dof_start1, self.links_info.dof_end[I_l1]):
                        if island_state.dofs_island_idx[i_d1, i_b] == i_island:
                            v1 = self.dofs_state.cdof_vel[i_d1, i_b]
                            w1 = self.dofs_state.cdof_ang[i_d1, i_b]
                            f1_vel = K_sub[:3, :3] @ v1 + K_sub[:3, 3:] @ w1
                            f1_ang = K_sub[3:, :3] @ v1 + K_sub[3:, 3:] @ w1
                            i_slot1 = island_state.dofs_slot_idx[i_d1, i_b]
                            for i_d2 in range(dof_start1, i_d1 + 1):
                                _func_add_island_hessian_pair(
                                    i_b,
                                    i_d1,
                                    i_d2,
                                    i_slot1,
                                    f1_vel,
                                    f1_ang,
                                    self.dofs_state,
                                    island_state,
                                    constraint_state,
                                    rigid_config,
                                )
                            i_l2 = self.links_info.parent_idx[I_l1]
                            for _ in range(i_l1):
                                if i_l2 < 0:
                                    break
                                I_l2 = [i_l2, i_b] if qd.static(rigid_config.batch_links_info) else i_l2
                                for i_d2 in range(self.links_info.dof_start[I_l2], self.links_info.dof_end[I_l2]):
                                    _func_add_island_hessian_pair(
                                        i_b,
                                        i_d1,
                                        i_d2,
                                        i_slot1,
                                        f1_vel,
                                        f1_ang,
                                        self.dofs_state,
                                        island_state,
                                        constraint_state,
                                        rigid_config,
                                    )
                                i_l2 = self.links_info.parent_idx[I_l2]


# ------------------------------------------------------------------------------------
# ------------------------------------ kinematics ------------------------------------
# ------------------------------------------------------------------------------------


@qd.func(requires_top_level=True)
def func_link_spatial_disp(
    src: qd.Tensor,
    rigid_links: NewtonRigidLinks,
    dofs_state: DofsState,
    links_info: LinksInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Set the spatial displacement of every movable link top-down from a dof vector."""
    qd.loop_config(name="newton_link_spatial_disp")
    for i_r, i_b in qd.ndrange(rigid_info.roots_link_idx.shape[0], rigid_links.motion_vel.shape[1]):
        func_dofs_to_links_spatial_motion_per_root(
            i_r,
            i_b,
            src,
            rigid_links.motion_vel,
            rigid_links.motion_ang,
            dofs_state,
            links_info,
            rigid_info,
            rigid_config,
        )


@qd.func(requires_top_level=True)
def func_link_force_to_dofs(
    out: qd.Tensor,
    rigid_links: NewtonRigidLinks,
    dofs_state: DofsState,
    links_info: LinksInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Fold spatial link forces bottom-up per root and accumulate generalized forces `J^T f` into `out`."""
    qd.loop_config(name="newton_link_force_to_dofs")
    for i_r, i_b in qd.ndrange(rigid_info.roots_link_idx.shape[0], rigid_links.force_vel.shape[1]):
        func_fold_links_spatial_force_to_dofs_per_root(
            i_r,
            i_b,
            rigid_links.force_vel,
            rigid_links.force_ang,
            out,
            dofs_state,
            links_info,
            rigid_info,
            rigid_config,
        )


# ------------------------------------------------------------------------------------
# --------------------------------- constraint solve ---------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def _func_rigid_precondition_and_dot_per_env(
    i_b: int,
    tid: int,
    rigid_dofs: NewtonRigidDofs,
    exact_sums: ExactSums,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    n_lanes: qd.template(),
    has_rigid_rows: qd.template(),
):
    """Apply the rigid preconditioner (`z = P^-1 r`) and add `r . z` into `exact_sums` for environment `i_b`."""
    n_dofs = rigid_dofs.r.shape[0]
    if qd.static(has_rigid_rows):
        n_islands = island_state.n_islands[i_b]
        for i_chunk_ in range((n_islands + n_lanes - 1) // n_lanes):
            i_island = i_chunk_ * n_lanes + tid
            if i_island < n_islands:
                func_cholesky_solve_per_island(
                    i_b, i_island, rigid_dofs.r, rigid_dofs.z, island_state, constraint_state, rigid_config
                )
    elif tid == 0:
        func_solve_mass_per_env(i_b, rigid_dofs.r, rigid_dofs.z, dyn_state, rigid_info, rigid_config)
    if qd.static(n_lanes > 1):
        qd.simt.block.sync()
    rz_lane = gs.qd_float(0.0)
    for i_chunk_ in range((n_dofs + n_lanes - 1) // n_lanes):
        i_d = i_chunk_ * n_lanes + tid
        if i_d < n_dofs:
            rz_lane += rigid_dofs.r[i_d, i_b] * rigid_dofs.z[i_d, i_b]
    if qd.static(n_lanes > 1):
        rz_lane = qd_block_sum(rz_lane)
    if tid == 0:
        func_exact_sum_add(0, i_b, rz_lane, exact_sums)


@qd.func(requires_top_level=True)
def func_rigid_init_substep(
    rigid_dofs: NewtonRigidDofs,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    has_rigid_rows: qd.template(),
):
    """Initialize rigid dof unknowns, group constraint rows by island, and precompute island skyline envelopes."""
    for i_d, i_b in qd.ndrange(rigid_dofs.x.shape[0], rigid_dofs.x.shape[1]):
        dt = rigid_info.substep_dt[None]
        qacc = dyn_state.dofs.acc_smooth[i_d, i_b]
        if qd.static(has_rigid_rows):
            if constraint_state.n_rows[i_b] > 0 and constraint_state.is_warmstart[i_b]:
                qacc = constraint_state.qacc_ws[i_d, i_b]
        rigid_dofs.x[i_d, i_b] = dt**2 * qacc
    if qd.static(has_rigid_rows):
        if qd.static(rigid_config.use_signorini_latch):
            for i_cone, i_b in qd.ndrange(*constraint_state.cone_latch.shape):
                constraint_state.cone_latch[i_cone, i_b] = -1.0
        func_group_rows_by_island(island_state, constraint_state, rigid_info, rigid_config)
        max_islands = island_state.dof_slices.start.shape[0]
        n_envs = rigid_dofs.x.shape[1]
        for i_b, i_island in qd.ndrange(n_envs, max_islands):
            if i_island < island_state.n_islands[i_b]:
                constraint_state.island.is_improved[i_island, i_b] = True
                if qd.static(
                    rigid_config.is_single_island or not (rigid_config.backend != gs.cpu and rigid_config.sparse_solve)
                ):
                    func_compute_envelope_per_island(
                        i_b, i_island, island_state, constraint_state, rigid_info, rigid_config
                    )
    else:
        func_clear_links_constrained(dyn_state.links, rigid_config)


@qd.func(requires_top_level=True)
def func_rigid_update_constraint(
    rigid_cost: qd.Tensor,
    rigid_dofs: NewtonRigidDofs,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    has_rigid_rows: qd.template(),
):
    """Update the rigid constraint state at qacc = x / dt**2 and its cost, or its Gauss cost without constraint rows."""
    n_envs = rigid_dofs.x.shape[1]
    qd.loop_config(name="newton_rigid_qacc")
    for i_d, i_b in qd.ndrange(rigid_dofs.x.shape[0], n_envs):
        dt = rigid_info.substep_dt[None]
        rigid_dofs.qacc[i_d, i_b] = rigid_dofs.x[i_d, i_b] / dt**2
    if qd.static(has_rigid_rows):
        func_update_constraint(
            rigid_dofs.qacc,
            rigid_dofs.Ma,
            rigid_cost,
            dyn_state,
            island_state,
            constraint_state,
            rigid_info,
            rigid_config,
            n_envs,
        )
    else:
        func_initialize_Ma(rigid_dofs.Ma, rigid_dofs.qacc, rigid_info, rigid_config)
        qd.loop_config(name="newton_rigid_gauss_cost")
        for i_b in range(n_envs):
            cost = gs.qd_float(0.0)
            for i_d in range(rigid_dofs.x.shape[0]):
                cost += (
                    0.5
                    * (rigid_dofs.Ma[i_d, i_b] - dyn_state.dofs.qf_smooth[i_d, i_b])
                    * (rigid_dofs.qacc[i_d, i_b] - dyn_state.dofs.acc_smooth[i_d, i_b])
                )
            rigid_cost[i_b] = cost


@qd.func(requires_top_level=True)
def func_rigid_assemble_gradient(
    rigid_dofs: NewtonRigidDofs,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    has_rigid_rows: qd.template(),
):
    """Set the rigid cost gradient in the dofs at the constraint state of the current iterate."""
    for i_d, i_b in qd.ndrange(rigid_dofs.x.shape[0], rigid_dofs.x.shape[1]):
        dt = rigid_info.substep_dt[None]
        qfrc_constraint = gs.qd_float(0.0)
        if qd.static(has_rigid_rows):
            qfrc_constraint = constraint_state.qfrc_constraint[i_d, i_b]
        rigid_dofs.gradient[i_d, i_b] = dt**2 * (
            rigid_dofs.Ma[i_d, i_b] - dyn_state.dofs.qf_smooth[i_d, i_b] - qfrc_constraint
        )


@qd.func(requires_top_level=True)
def func_rigid_pcg_start(
    envs_mask: qd.Tensor,
    rigid_dofs: NewtonRigidDofs,
    exact_sums: ExactSums,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    has_rigid_rows: qd.template(),
):
    """Initialize rigid preconditioned conjugate gradient (PCG) vectors and accumulate r . z into `exact_sums`."""
    N_LANES = qd.static(1 if rigid_config.backend == gs.cpu else 32)
    n_dofs, n_envs = rigid_dofs.x.shape
    qd.loop_config(name="newton_rigid_pcg_start", block_dim=N_LANES)
    for i_b, tid in qd.ndrange(n_envs, N_LANES):
        if envs_mask[i_b]:
            for i_chunk_ in range((n_dofs + N_LANES - 1) // N_LANES):
                i_d = i_chunk_ * N_LANES + tid
                if i_d < n_dofs:
                    rigid_dofs.r[i_d, i_b] = rigid_dofs.gradient[i_d, i_b]
                    rigid_dofs.solution[i_d, i_b] = 0.0
                    rigid_dofs.p[i_d, i_b] = 0.0
                    rigid_dofs.Ap[i_d, i_b] = 0.0
            if qd.static(N_LANES > 1):
                qd.simt.block.sync()
            _func_rigid_precondition_and_dot_per_env(
                i_b,
                tid,
                rigid_dofs,
                exact_sums,
                dyn_state,
                island_state,
                constraint_state,
                rigid_info,
                rigid_config,
                n_lanes=N_LANES,
                has_rigid_rows=has_rigid_rows,
            )


@qd.func(requires_top_level=True)
def func_rigid_pcg_matvec_and_disp(
    envs_mask: qd.Tensor,
    pcg_beta: qd.Tensor,
    rigid_dofs: NewtonRigidDofs,
    rigid_links: NewtonRigidLinks,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    links_info: LinksInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    has_rigid_rows: qd.template(),
):
    """Update rigid search direction p, evaluate (M + J^T D J) p, and propagate link spatial displacements."""
    N_LANES = qd.static(1 if rigid_config.backend == gs.cpu else 32)
    n_dofs, n_envs = rigid_dofs.p.shape
    n_roots = rigid_info.roots_link_idx.shape[0]
    qd.loop_config(name="newton_rigid_pcg_matvec", block_dim=N_LANES)
    for i_b, tid in qd.ndrange(n_envs, N_LANES):
        if envs_mask[i_b]:
            beta = pcg_beta[i_b]
            for i_chunk_ in range((n_dofs + N_LANES - 1) // N_LANES):
                i_d = i_chunk_ * N_LANES + tid
                if i_d < n_dofs:
                    rigid_dofs.p[i_d, i_b] = rigid_dofs.z[i_d, i_b] + beta * rigid_dofs.p[i_d, i_b]
            if qd.static(N_LANES > 1):
                qd.simt.block.sync()
            func_apply_constraint_hessian_per_env(
                i_b,
                tid,
                rigid_dofs.p,
                rigid_dofs.Ap,
                constraint_state,
                rigid_info,
                n_lanes=N_LANES,
                has_rows=has_rigid_rows,
            )
            for i_chunk_ in range((n_roots + N_LANES - 1) // N_LANES):
                i_r = i_chunk_ * N_LANES + tid
                if i_r < n_roots:
                    func_dofs_to_links_spatial_motion_per_root(
                        i_r,
                        i_b,
                        rigid_dofs.p,
                        rigid_links.motion_vel,
                        rigid_links.motion_ang,
                        dyn_state.dofs,
                        links_info,
                        rigid_info,
                        rigid_config,
                    )


@qd.func(requires_top_level=True)
def func_rigid_pcg_finish_matvec(
    envs_mask: qd.Tensor,
    rigid_dofs: NewtonRigidDofs,
    rigid_links: NewtonRigidLinks,
    exact_sums: ExactSums,
    dofs_state: DofsState,
    links_info: LinksInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Fold staged contact link forces into rigid Ap and accumulate p . Ap over rigid dofs into `exact_sums`."""
    N_LANES = qd.static(1 if rigid_config.backend == gs.cpu else 32)
    n_dofs, n_envs = rigid_dofs.p.shape
    n_roots = rigid_info.roots_link_idx.shape[0]
    qd.loop_config(name="newton_rigid_pcg_finish_matvec", block_dim=N_LANES)
    for i_b, tid in qd.ndrange(n_envs, N_LANES):
        if envs_mask[i_b]:
            for i_chunk_ in range((n_roots + N_LANES - 1) // N_LANES):
                i_r = i_chunk_ * N_LANES + tid
                if i_r < n_roots:
                    func_fold_links_spatial_force_to_dofs_per_root(
                        i_r,
                        i_b,
                        rigid_links.force_vel,
                        rigid_links.force_ang,
                        rigid_dofs.Ap,
                        dofs_state,
                        links_info,
                        rigid_info,
                        rigid_config,
                    )
            if qd.static(N_LANES > 1):
                qd.simt.block.sync()
            dot_lane = gs.qd_float(0.0)
            for i_chunk_ in range((n_dofs + N_LANES - 1) // N_LANES):
                i_d = i_chunk_ * N_LANES + tid
                if i_d < n_dofs:
                    dot_lane += rigid_dofs.p[i_d, i_b] * rigid_dofs.Ap[i_d, i_b]
            if qd.static(N_LANES > 1):
                dot_lane = qd_block_sum(dot_lane)
            if tid == 0:
                func_exact_sum_add(0, i_b, dot_lane, exact_sums)


@qd.func(requires_top_level=True)
def func_rigid_pcg_update(
    envs_mask: qd.Tensor,
    rz: qd.Tensor,
    p_dot_ap: qd.Tensor,
    rigid_dofs: NewtonRigidDofs,
    exact_sums: ExactSums,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    has_rigid_rows: qd.template(),
):
    """Advance rigid preconditioned conjugate gradient (PCG) iterates, apply preconditioner and accumulate r . z."""
    N_LANES = qd.static(1 if rigid_config.backend == gs.cpu else 32)
    n_dofs, n_envs = rigid_dofs.p.shape
    qd.loop_config(name="newton_rigid_pcg_update", block_dim=N_LANES)
    for i_b, tid in qd.ndrange(n_envs, N_LANES):
        if envs_mask[i_b]:
            denom = p_dot_ap[i_b]
            pcg_alpha = gs.qd_float(0.0)
            if qd_isfinite(denom) and denom > 0.0:
                pcg_alpha = rz[i_b] / denom
            for i_chunk_ in range((n_dofs + N_LANES - 1) // N_LANES):
                i_d = i_chunk_ * N_LANES + tid
                if i_d < n_dofs:
                    rigid_dofs.solution[i_d, i_b] = rigid_dofs.solution[i_d, i_b] + pcg_alpha * rigid_dofs.p[i_d, i_b]
                    rigid_dofs.r[i_d, i_b] = rigid_dofs.r[i_d, i_b] - pcg_alpha * rigid_dofs.Ap[i_d, i_b]
            if qd.static(N_LANES > 1):
                qd.simt.block.sync()
            _func_rigid_precondition_and_dot_per_env(
                i_b,
                tid,
                rigid_dofs,
                exact_sums,
                dyn_state,
                island_state,
                constraint_state,
                rigid_info,
                rigid_config,
                n_lanes=N_LANES,
                has_rigid_rows=has_rigid_rows,
            )


# ------------------------------------------------------------------------------------
# ------------------------------------ line search -----------------------------------
# ------------------------------------------------------------------------------------


@qd.func(requires_top_level=True)
def func_rigid_init_line_search(envs_mask: qd.Tensor, max_displacement: qd.Tensor, rigid_dofs: NewtonRigidDofs):
    """Set the Newton direction of rigid dofs for selected environments and accumulate max displacement."""
    for i_d, i_b in qd.ndrange(rigid_dofs.x.shape[0], rigid_dofs.x.shape[1]):
        if envs_mask[i_b]:
            dx = -rigid_dofs.solution[i_d, i_b]
            rigid_dofs.dx[i_d, i_b] = dx
            rigid_dofs.x_start[i_d, i_b] = rigid_dofs.x[i_d, i_b]
            disp_max = qd.select(qd_isfinite(dx), qd.abs(dx), qd.math.inf)
            qd.atomic_max(max_displacement[i_b], disp_max)


@qd.func(requires_top_level=True)
def func_rigid_step_forward(envs_mask: qd.Tensor, alpha: qd.Tensor, rigid_dofs: NewtonRigidDofs):
    """Move rigid dofs of selected environments to the trial point along the Newton direction."""
    for i_d, i_b in qd.ndrange(rigid_dofs.x.shape[0], rigid_dofs.x.shape[1]):
        if envs_mask[i_b]:
            rigid_dofs.x[i_d, i_b] = rigid_dofs.x_start[i_d, i_b] + alpha[i_b] * rigid_dofs.dx[i_d, i_b]


@qd.func(requires_top_level=True)
def func_rigid_finish(
    rigid_cost: qd.Tensor,
    is_rigid_frozen: qd.Tensor,
    rigid_dofs: NewtonRigidDofs,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    has_rigid_rows: qd.template(),
    mpm_errno: qd.Tensor,
    rigid_errno: qd.Tensor,
):
    """Hand solved rigid accelerations to the rigid solver for post-coupling integration.

    For environments flagged with any material point method (MPM) error, fall back to finite smooth accelerations and
    temporarily flag `RIGID_ERROR_CODE.INVALID_ACC_NAN` on `rigid_errno` when not already set so
    `func_copy_next_to_state` leaves their state untouched (cleared right after in `LegacyCoupler.postprocess`).
    """
    for i_b in range(is_rigid_frozen.shape[0]):
        if is_rigid_frozen[i_b]:
            rigid_errno[i_b] = rigid_errno[i_b] | RIGID_ERROR_CODE.INVALID_ACC_NAN
    for i_d, i_b in qd.ndrange(rigid_dofs.x.shape[0], rigid_dofs.x.shape[1]):
        if mpm_errno[i_b] != 0:
            dt = rigid_info.substep_dt[None]
            rigid_dofs.x[i_d, i_b] = dt**2 * dyn_state.dofs.acc_smooth[i_d, i_b]
    func_rigid_update_constraint(
        rigid_cost, rigid_dofs, dyn_state, island_state, constraint_state, rigid_info, rigid_config, has_rigid_rows
    )
    for i_d, i_b in qd.ndrange(rigid_dofs.x.shape[0], rigid_dofs.x.shape[1]):
        if qd.static(has_rigid_rows):
            constraint_state.qacc[i_d, i_b] = rigid_dofs.qacc[i_d, i_b]
            constraint_state.qfrc_constraint[i_d, i_b] = rigid_dofs.Ma[i_d, i_b] - dyn_state.dofs.qf_smooth[i_d, i_b]
        else:
            dyn_state.dofs.acc[i_d, i_b] = rigid_dofs.qacc[i_d, i_b]
            dyn_state.dofs.force[i_d, i_b] = rigid_dofs.Ma[i_d, i_b]
