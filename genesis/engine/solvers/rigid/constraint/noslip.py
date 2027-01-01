import quadrants as qd

import genesis as gs
import genesis.utils.simt as su
from genesis.engine.solvers.rigid.abd.forward_dynamics import func_solve_mass_block_in_place, func_stage_mass_factor
from genesis.engine.solvers.rigid.collider.data import ColliderState
from genesis.engine.solvers.rigid.data import DynState, IslandState, RigidInfo
from .data import ConstraintState


@qd.func
def func_apply_Minv_row(
    i_row: int,
    i_b: int,
    i_slot: int,
    jac_dofs_idx: qd.Tensor,
    vec: qd.Tensor,
    jac: qd.Tensor,
    jac_n_dofs: qd.Tensor,
    rigid_info: RigidInfo,
):
    """Compute M^-1 J^T of one row over the mass blocks the row touches.

    The support lists consecutive dofs of one mass block together, so each pass visits every block just once.
    """
    i_d_start_prev = gs.qd_int(-1)
    for i_d_ in range(jac_n_dofs[i_row, i_b]):
        i_d = jac_dofs_idx[i_row, i_d_, i_b]
        i_d_start = rigid_info.dofs_mass_block_start[i_d]
        if i_d_start != i_d_start_prev:
            for j_d in range(i_d_start, rigid_info.dofs_mass_block_end[i_d]):
                vec[j_d, i_slot] = gs.qd_float(0.0)
            i_d_start_prev = i_d_start
        vec[i_d, i_slot] = jac[i_row, i_d, i_b]

    i_d_start_prev = gs.qd_int(-1)
    for i_d_ in range(jac_n_dofs[i_row, i_b]):
        i_d = jac_dofs_idx[i_row, i_d_, i_b]
        i_d_start = rigid_info.dofs_mass_block_start[i_d]
        if i_d_start != i_d_start_prev:
            i_d_end = rigid_info.dofs_mass_block_end[i_d]
            func_solve_mass_block_in_place(i_b, i_d_start, i_d_end, i_slot, vec, rigid_info)
            i_d_start_prev = i_d_start


@qd.func
def func_accumulate_row_blocks(
    i_row: int,
    i_b: int,
    i_slot1: int,
    i_slot2: int,
    delta: qd.types.vector(2),
    jac_dofs_idx: qd.Tensor,
    vec_src: qd.Tensor,
    vec_dst: qd.Tensor,
    jac_n_dofs: qd.Tensor,
    rigid_info: RigidInfo,
):
    """Apply the acceleration change to every mass block touched by the row."""
    i_d_start_prev = gs.qd_int(-1)
    for i_d_ in range(jac_n_dofs[i_row, i_b]):
        i_d = jac_dofs_idx[i_row, i_d_, i_b]
        i_d_start = rigid_info.dofs_mass_block_start[i_d]
        if i_d_start != i_d_start_prev:
            for j_d in range(i_d_start, rigid_info.dofs_mass_block_end[i_d]):
                vec_dst[j_d, i_b] = (
                    vec_dst[j_d, i_b] + delta[0] * vec_src[j_d, i_slot1] + delta[1] * vec_src[j_d, i_slot2]
                )
            i_d_start_prev = i_d_start


@qd.func
def func_dot_row(
    i_row: int, i_b: int, i_slot: int, jac_dofs_idx: qd.Tensor, vec: qd.Tensor, jac: qd.Tensor, jac_n_dofs: qd.Tensor
):
    """Compute a sparse dot product over the support of a row."""
    dot = gs.qd_float(0.0)
    for i_d_ in range(jac_n_dofs[i_row, i_b]):
        i_d = jac_dofs_idx[i_row, i_d_, i_b]
        dot += jac[i_row, i_d, i_b] * vec[i_d, i_slot]
    return dot


@qd.func
def _func_refresh_qacc(
    i_b: int,
    i_d_start: int,
    i_row_start: int,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    n_dofs: int,
    n_rows: int,
):
    """Recompute the acceleration from the smooth acceleration and the current constraint forces of one island."""
    for i_d_ in range(n_dofs):
        i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
        constraint_state.qfrc_constraint[i_d, i_b] = 0.0
    for i_row_ in range(n_rows):
        i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
        force = constraint_state.efc_force[i_row, i_b]
        for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
            i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
            constraint_state.qfrc_constraint[i_d, i_b] = (
                constraint_state.qfrc_constraint[i_d, i_b] + constraint_state.jac[i_row, i_d, i_b] * force
            )

    # Every mass block is wholly within an island, regardless of the ordering of its dofs
    for i_d_ in range(n_dofs):
        i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
        if i_d == rigid_info.dofs_mass_block_start[i_d]:
            i_d_end = rigid_info.dofs_mass_block_end[i_d]
            for j_d in range(i_d, i_d_end):
                constraint_state.qacc[j_d, i_b] = constraint_state.qfrc_constraint[j_d, i_b]
            func_solve_mass_block_in_place(i_b, i_d, i_d_end, i_b, constraint_state.qacc, rigid_info)
            for j_d in range(i_d, i_d_end):
                constraint_state.qacc[j_d, i_b] = constraint_state.qacc[j_d, i_b] + dyn_state.dofs.acc_smooth[j_d, i_b]


@qd.func
def _func_dual_block(
    i_row: int,
    i_b: int,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    n_edges: int,
):
    """Assemble the one- or two-row dual block J M^-1 J^T and residual using the rows' sparse support.

    Save the columns of M^-1 J^T for the acceleration update. Two columns suffice for the whole environment because
    concurrent sweeps of its islands write disjoint mass blocks.
    """
    A = qd.Matrix.zero(gs.qd_float, 2, 2)
    res = qd.Vector.zero(gs.qd_float, 2)
    for i in range(n_edges):
        i_slot = 2 * i_b + i
        func_apply_Minv_row(
            i_row + i,
            i_b,
            i_slot,
            constraint_state.jac_dofs_idx,
            constraint_state.noslip_MinvJT,
            constraint_state.jac,
            constraint_state.jac_n_dofs,
            rigid_info,
        )
        for j in range(i, n_edges):
            A[i, j] = func_dot_row(
                i_row + j,
                i_b,
                i_slot,
                constraint_state.jac_dofs_idx,
                constraint_state.noslip_MinvJT,
                constraint_state.jac,
                constraint_state.jac_n_dofs,
            )
        res[i] = (
            func_dot_row(
                i_row + i,
                i_b,
                i_b,
                constraint_state.jac_dofs_idx,
                constraint_state.qacc,
                constraint_state.jac,
                constraint_state.jac_n_dofs,
            )
            - constraint_state.aref[i_row + i, i_b]
        )
    A[1, 0] = A[0, 1]
    return A, res


@qd.func
def _func_project_dual(
    A: qd.types.matrix(2, 2),
    force: qd.types.vector(2),
    res: qd.types.vector(2),
    frictionloss: float,
    EPS: float,
    is_pair: bool,
):
    """Minimize the local quadratic at fixed normal force for a contact or within the dry-friction bounds."""
    updated = force
    change = gs.qd_float(0.0)
    if not is_pair:
        updated[0] = qd.min(frictionloss, qd.max(-frictionloss, force[0] - res[0] / A[0, 0]))
        delta = updated[0] - force[0]
        change = 0.5 * delta**2 * A[0, 0] + delta * res[0]
    elif A[0, 0] >= EPS and A[1, 1] >= EPS:
        # The two opposing pyramid edges share their normal force, so their sum stays fixed
        bias = res
        for j in qd.static(range(2)):
            bias = bias - A[:, j] * force[j]
        mid = 0.5 * (force[0] + force[1])
        curvature = A[0, 0] + A[1, 1] - A[0, 1] - A[1, 0]
        slope = mid * (A[0, 0] - A[1, 1]) + bias[0] - bias[1]
        half_diff = gs.qd_float(0.0)
        if curvature >= EPS:
            half_diff = qd.max(-mid, qd.min(mid, -slope / curvature))
        updated = qd.Vector([mid + half_diff, mid - half_diff])
        delta_pair = updated - force
        for i in qd.static(range(2)):
            for j in qd.static(range(2)):
                change = change + 0.5 * A[i, j] * delta_pair[i] * delta_pair[j]
            change = change + delta_pair[i] * res[i]
        if change > EPS:
            updated = force
            change = 0.0
    return updated, change


@qd.func
def func_noslip_per_island(
    i_b: int,
    i_island: int,
    tid: int,
    sh_L: qd.template(),
    dyn_state: DynState,
    island_state: IslandState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    n_chunks: qd.template(),
):
    """Sweep the dual variables of an island in row order, updating the acceleration after each projection.

    One warp holds the accelerations of a small island in registers. Its lanes compute the rows of each inverse-mass
    product together, so even a stack where every pair acts on the same body uses the whole warp. A large island or a
    scalar backend walks the sparse support of the same rows. Both recompute the accelerations at the start of every
    sweep and at the end so that roundoff accumulates over at most one sweep.
    """
    N_LANES = qd.static(32 if n_chunks > 0 else 1)
    is_cooperative = qd.static(n_chunks > 0)
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    i_d_start = island_state.dof_slices.start[i_island, i_b]
    i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
    n_rows = constraint_state.island.row_slices.n_items[i_island, i_b]
    N_SLOTS = qd.static(max(1, n_chunks))
    dofs_idx = qd.Vector.zero(gs.qd_int, N_SLOTS)
    D_inv = qd.Vector.zero(gs.qd_float, N_SLOTS)
    acc_smooth = qd.Vector.zero(gs.qd_float, N_SLOTS)
    is_diagonal = True
    if qd.static(is_cooperative):
        for k in qd.static(range(n_chunks)):
            i_d_ = k * N_LANES + tid
            if i_d_ < n_dofs:
                i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
                dofs_idx[k] = i_d
                D_inv[k] = rigid_info.mass_mat_D_inv[i_d, i_b]
                acc_smooth[k] = dyn_state.dofs.acc_smooth[i_d, i_b]
                i_d_block = rigid_info.dofs_mass_block_start[i_d]
                is_diagonal = is_diagonal and i_d_block + 1 == rigid_info.dofs_mass_block_end[i_d]
        is_diagonal = su.qd_block_all(is_diagonal)
        if not is_diagonal:
            func_stage_mass_factor(
                i_b, i_d_start, tid, sh_L, island_state, rigid_info, rigid_config, n_dofs, is_contiguous=False
            )

    EPS = rigid_info.EPS[None]
    ne = constraint_state.n_rows_equality[i_b]
    nef = ne + constraint_state.n_rows_frictionloss[i_b]
    i_row_end = nef + qd.static(rigid_config.rows_per_contact) * (
        collider_state.n_contacts[i_b] - collider_state.n_contacts_hibernated[i_b]
    )
    scale = 1.0 / (rigid_info.meaninertia[i_b] * qd.max(1.0, n_dofs))
    # No-slip removes the regularization cost of the initial forces. Read both edges of every friction pair before
    # either can change, since updating the first row also updates its partner.
    improvement = gs.qd_float(0.0)
    for i_chunk_ in range((n_rows + N_LANES - 1) // N_LANES):
        i_row_ = i_chunk_ * N_LANES + tid
        if i_row_ < n_rows:
            i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
            force_init = constraint_state.efc_force[i_row, i_b]
            improvement = improvement + 0.5 * force_init**2 * constraint_state.diag[i_row, i_b]
    if qd.static(is_cooperative):
        improvement = su.qd_block_sum(improvement)

    is_done = False
    n_iters = rigid_info.noslip_iterations[None]
    for i_iter in range(n_iters + 1):
        is_done = is_done or i_iter == n_iters
        acc = acc_smooth
        if qd.static(not is_cooperative):
            _func_refresh_qacc(
                i_b, i_d_start, i_row_start, dyn_state, island_state, constraint_state, rigid_info, n_dofs, n_rows
            )
        # The first solve of each sweep takes the full constraint force as its right-hand side
        for i_step in range(n_rows + 1):
            is_refresh = i_step == 0
            is_frictionloss = False
            is_pair = False
            i_row = 0
            force = qd.Vector.zero(gs.qd_float, 2)
            if not is_refresh:
                i_row = constraint_state.island.rows_idx[i_row_start + i_step - 1, i_b]
                is_frictionloss = ne <= i_row and i_row < nef
                is_pair = nef <= i_row and i_row < i_row_end and (i_row - nef) % 2 == 0
                if is_frictionloss or is_pair:
                    force[0] = constraint_state.efc_force[i_row, i_b]
                if is_pair:
                    force[1] = constraint_state.efc_force[i_row + 1, i_b]
                    # Two nonnegative edge forces with zero sum cannot move
                    is_pair = force[0] != 0.0 or force[1] != 0.0

            if is_refresh or is_frictionloss or is_pair:
                A = qd.Matrix.zero(gs.qd_float, 2, 2)
                res = qd.Vector.zero(gs.qd_float, 2)
                cols = qd.Matrix.zero(gs.qd_float, N_SLOTS, 2)
                if qd.static(is_cooperative):
                    J = qd.Matrix.zero(gs.qd_float, n_chunks, 2)
                    if is_refresh:
                        for j_row_ in range(n_rows):
                            j_row = constraint_state.island.rows_idx[i_row_start + j_row_, i_b]
                            f = constraint_state.efc_force[j_row, i_b]
                            for k in qd.static(range(n_chunks)):
                                if k * N_LANES + tid < n_dofs:
                                    i_d = dofs_idx[k]
                                    J[k, 0] = J[k, 0] + constraint_state.jac[j_row, i_d, i_b] * f
                    else:
                        for k in qd.static(range(n_chunks)):
                            if k * N_LANES + tid < n_dofs:
                                i_d = dofs_idx[k]
                                J[k, 0] = constraint_state.jac[i_row, i_d, i_b]
                                if is_pair:
                                    J[k, 1] = constraint_state.jac[i_row + 1, i_d, i_b]
                    cols = J
                    if is_diagonal:
                        for k in qd.static(range(n_chunks)):
                            cols[k, :] = D_inv[k] * J[k, :]
                    else:
                        cols = su.qd_block_solve_ltdl(tid, J, D_inv, sh_L, n_dofs)
                    if is_refresh:
                        acc = acc_smooth + cols[:, 0]
                        if is_done:
                            for k in qd.static(range(n_chunks)):
                                if k * N_LANES + tid < n_dofs:
                                    i_d = dofs_idx[k]
                                    constraint_state.qfrc_constraint[i_d, i_b] = J[k, 0]
                                    constraint_state.qacc[i_d, i_b] = acc[k]
                                    dyn_state.dofs.acc[i_d, i_b] = acc[k]
                                    dyn_state.dofs.force[i_d, i_b] = dyn_state.dofs.qf_smooth[i_d, i_b] + J[k, 0]
                    else:
                        A[0, 0] = su.qd_block_sum(J[:, 0].dot(cols[:, 0]))
                        res[0] = su.qd_block_sum(J[:, 0].dot(acc)) - constraint_state.aref[i_row, i_b]
                        if is_pair:
                            A[1, 1] = su.qd_block_sum(J[:, 1].dot(cols[:, 1]))
                            A[0, 1] = su.qd_block_sum(J[:, 1].dot(cols[:, 0]))
                            A[1, 0] = A[0, 1]
                            res[1] = su.qd_block_sum(J[:, 1].dot(acc)) - constraint_state.aref[i_row + 1, i_b]
                elif not is_refresh:
                    A, res = _func_dual_block(i_row, i_b, constraint_state, rigid_info, n_edges=2 if is_pair else 1)
                if is_done:
                    break
                if not is_refresh:
                    frictionloss = gs.qd_float(0.0)
                    if is_frictionloss:
                        frictionloss = constraint_state.efc_frictionloss[i_row, i_b]
                    updated, change = _func_project_dual(A, force, res, frictionloss, EPS, is_pair)
                    if tid == 0:
                        constraint_state.efc_force[i_row, i_b] = updated[0]
                        if is_pair:
                            constraint_state.efc_force[i_row + 1, i_b] = updated[1]
                    delta = updated - force
                    if qd.static(is_cooperative):
                        acc = acc + cols @ delta
                    elif delta[0] != 0.0 or delta[1] != 0.0:
                        i_slot = 2 * i_b
                        i_slot_next = i_slot + 1 if is_pair else i_slot
                        func_accumulate_row_blocks(
                            i_row,
                            i_b,
                            i_slot,
                            i_slot_next,
                            delta,
                            constraint_state.jac_dofs_idx,
                            constraint_state.noslip_MinvJT,
                            constraint_state.qacc,
                            constraint_state.jac_n_dofs,
                            rigid_info,
                        )
                    improvement = improvement - change
        if is_done:
            break
        if qd.static(is_cooperative):
            # The next refresh reads on every lane the forces written by the first
            su.qd_warp_sync(rigid_config.backend)
            improvement = su.qd_block_shuffle(improvement, 0)
        is_done = improvement * scale < rigid_info.noslip_tolerance[None]
        improvement = gs.qd_float(0.0)
    if qd.static(not is_cooperative):
        for i_d_ in range(n_dofs):
            i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
            dyn_state.dofs.acc[i_d, i_b] = constraint_state.qacc[i_d, i_b]
            dyn_state.dofs.force[i_d, i_b] = (
                dyn_state.dofs.qf_smooth[i_d, i_b] + constraint_state.qfrc_constraint[i_d, i_b]
            )


@qd.func
def func_noslip(
    dyn_state: DynState,
    island_state: IslandState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Run the no-slip sweep with one warp per small island and one thread per remaining island."""
    B = constraint_state.jac.shape[2]
    N_LANES = qd.static(32)
    MAX_DOFS = qd.static(rigid_config.noslip_tile_cap)
    N_CHUNKS = qd.static((MAX_DOFS + N_LANES - 1) // N_LANES)
    max_islands = island_state.dof_slices.start.shape[0]
    if qd.static(N_CHUNKS > 0):
        qd.loop_config(name="noslip_warp", block_dim=N_LANES)
        for i_ib, tid in qd.ndrange(max_islands * B, N_LANES):
            i_island, i_b = i_ib // B, i_ib % B
            sh_L = qd.simt.block.SharedArray((MAX_DOFS * (MAX_DOFS - 1) // 2,), gs.qd_float)
            if i_island < island_state.n_islands[i_b]:
                is_awake = True
                if qd.static(rigid_config.use_hibernation):
                    is_awake = not island_state.is_hibernated[i_island, i_b]
                if is_awake and island_state.dof_slices.n_items[i_island, i_b] <= MAX_DOFS:
                    func_noslip_per_island(
                        i_b,
                        i_island,
                        tid,
                        sh_L,
                        dyn_state,
                        island_state,
                        collider_state,
                        constraint_state,
                        rigid_info,
                        rigid_config,
                        N_CHUNKS,
                    )
    if qd.static(rigid_config.has_scalar_noslip):
        qd.loop_config(name="noslip", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_island, i_b in qd.ndrange(max_islands, B):
            if i_island < island_state.n_islands[i_b]:
                is_awake = True
                if qd.static(rigid_config.use_hibernation):
                    is_awake = not island_state.is_hibernated[i_island, i_b]
                if is_awake and island_state.dof_slices.n_items[i_island, i_b] > MAX_DOFS:
                    func_noslip_per_island(
                        i_b,
                        i_island,
                        tid=0,
                        sh_L=None,
                        dyn_state=dyn_state,
                        island_state=island_state,
                        collider_state=collider_state,
                        constraint_state=constraint_state,
                        rigid_info=rigid_info,
                        rigid_config=rigid_config,
                        n_chunks=0,
                    )
