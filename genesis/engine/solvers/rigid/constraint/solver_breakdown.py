import quadrants as qd

import genesis as gs
import genesis.utils.simt as su
from genesis.engine.solvers.rigid.abd.misc import func_linear_to_lower_tri, func_list_item
from genesis.engine.solvers.rigid.data import DynInfo, DynState, IslandState, RigidInfo
from genesis.utils.data import eoa
from genesis.utils.misc import get_gpu_block_shared_memory_bytes

from . import linesearch, solver
from .data import ConstraintState
from .island import func_is_tree_island

# Shared-memory reduction block size for the _jv path.
_JV_BLOCK = 32

# Maximum allowed alpha (prevents divergence from degenerate steps).
LS_ALPHA_MAX = 1e4


# ============================================== Shared iteration funcs ================================================


@qd.func
def _func_update_constraint_forces_per_row(
    i_row: int, i_b: int, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Update the active flag and the force of one row (see _func_update_moving_constraint_forces_per_row)."""
    ne = constraint_state.n_rows_equality[i_b]
    nef = ne + constraint_state.n_rows_frictionloss[i_b]
    ncone = nef
    if qd.static(rigid_config.enable_elliptic_friction):
        ncone = ncone + constraint_state.n_rows_cone[i_b]

    if qd.static(rigid_config.enable_elliptic_friction) and (nef <= i_row and i_row < ncone):
        # Elliptic cone (one-thread-per-row): only the head thread resolves the coupled rows and writes all of
        # them; the friction-row threads are no-ops (race-free). The coupled middle-zone cost is discarded here; the
        # linesearch evaluates the cone cost delta directly.
        if (i_row - nef) % qd.static(rigid_config.rows_per_contact) == 0:
            solver.func_cone_update_rows(i_row, i_b, constraint_state, rigid_config)
    else:
        if qd.static(
            rigid_config.solver_type == gs.constraint_solver.Newton and not rigid_config.enable_elliptic_friction
        ):
            constraint_state.was_active[i_row, i_b] = constraint_state.is_active[i_row, i_b]
        constraint_state.is_active[i_row, i_b] = True
        floss_force = gs.qd_float(0.0)

        if ne <= i_row and i_row < nef:
            floss = constraint_state.efc_frictionloss[i_row, i_b]
            diag = constraint_state.diag[i_row, i_b]
            bound = diag * floss
            is_neg = constraint_state.Jaref[i_row, i_b] <= -bound
            is_pos = constraint_state.Jaref[i_row, i_b] >= bound
            constraint_state.is_active[i_row, i_b] = not (is_neg or is_pos)
            floss_force = is_neg * floss + is_pos * -floss
        elif nef <= i_row:
            constraint_state.is_active[i_row, i_b] = constraint_state.Jaref[i_row, i_b] < 0

        constraint_state.efc_force[i_row, i_b] = floss_force + (
            -constraint_state.Jaref[i_row, i_b]
            * constraint_state.efc_D[i_row, i_b]
            * constraint_state.is_active[i_row, i_b]
        )


@qd.func
def _func_update_moving_constraint_forces_per_row(
    i_row: int, i_b: int, island_state: IslandState, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Update the active flag and the force of one row of an iterating env, a row standing still keeping both."""
    if solver.func_is_row_moving(i_row, i_b, island_state, constraint_state, skip_settled_islands=True):
        _func_update_constraint_forces_per_row(i_row, i_b, constraint_state, rigid_config)
    elif qd.static(
        rigid_config.solver_type == gs.constraint_solver.Newton and not rigid_config.enable_elliptic_friction
    ):
        constraint_state.was_active[i_row, i_b] = constraint_state.is_active[i_row, i_b]


@qd.func
def _func_update_constraint_forces(
    island_state: IslandState, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Compute active flags and efc_force, parallelized over (row, env).

    The cooperative kernels update the rows in the line search instead, see _func_update_constraint_forces_per_env.
    """
    max_rows = constraint_state.is_active.shape[0]
    B = constraint_state.grad.shape[1]

    # Snapshot was_active in its own pass before any is_active recompute, see _func_update_efc_force in solver.py
    if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton and rigid_config.enable_elliptic_friction):
        qd.loop_config(name="snapshot_was_active", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_row, i_b in qd.ndrange(max_rows, B, axes=qd.static(eoa(constraint_state.was_active))):
            if i_row < constraint_state.n_rows[i_b] and constraint_state.is_improved[i_b]:
                constraint_state.was_active[i_row, i_b] = constraint_state.is_active[i_row, i_b]

    # A row of an island standing still keeps its values and shows no flip to the incremental factor, see
    # func_update_constraint_per_env.
    qd.loop_config(name="update_constraint_forces", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_row, i_b in qd.ndrange(max_rows, B, axes=qd.static(eoa(constraint_state.is_active))):
        if i_row < constraint_state.n_rows[i_b] and constraint_state.is_improved[i_b]:
            _func_update_moving_constraint_forces_per_row(i_row, i_b, island_state, constraint_state, rigid_config)


@qd.func
def _func_update_constraint_forces_per_env(
    i_b: int, tid: int, island_state: IslandState, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Compute the active flags and efc_force of the rows of one env that moved, by the BLOCK_DIM lanes of its block.

    The lanes stride over the rows of the env, which fills a small share of the row capacity. The block waits
    for the step applied to every row first, and under the elliptic cone the previous active flags are all captured
    before any is recomputed, see _func_update_constraint_forces.
    """
    BLOCK_DIM = qd.static(32)
    n_rows = constraint_state.n_rows[i_b]
    qd.simt.block.sync()
    if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton and rigid_config.enable_elliptic_friction):
        for i_chunk_ in range((n_rows + BLOCK_DIM - 1) // BLOCK_DIM):
            i_row = i_chunk_ * BLOCK_DIM + tid
            if i_row < n_rows:
                constraint_state.was_active[i_row, i_b] = constraint_state.is_active[i_row, i_b]
        qd.simt.block.sync()
    for i_chunk_ in range((n_rows + BLOCK_DIM - 1) // BLOCK_DIM):
        i_row = i_chunk_ * BLOCK_DIM + tid
        if i_row < n_rows:
            _func_update_moving_constraint_forces_per_row(i_row, i_b, island_state, constraint_state, rigid_config)


@qd.func
def _func_update_qfrc_constraint_per_dof(
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    update_gradient: qd.template(),
):
    """Compute qfrc_constraint = J^T @ efc_force with one thread per (dof, env).

    Under update_gradient the thread also forms the gradient of its dof from it, see func_update_gradient_no_solve.

    A DOF only couples to rows in its own island (a row touching the DOF is always in its island), so the sum runs over
    that island's rows (rows_idx) rather than all n_rows - identical result, but O(nnz) instead of O(n_dofs * n_rows).
    The per-step row order is fixed, so the sum stays deterministic.

    Under ``enable_cooperative_constraint_kernels`` the outer ndrange is swapped so adjacent lanes vary i_d: the
    qfrc_constraint write coalesces under the flipped DOF-vec layout.
    """
    n_dofs = constraint_state.qfrc_constraint.shape[0]

    qd.loop_config(name="update_constraint_qfrc", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_d, i_b in qd.ndrange(
        *constraint_state.qfrc_constraint.shape,
        axes=qd.static((1, 0) if rigid_config.enable_cooperative_constraint_kernels else None),
    ):
        if constraint_state.n_rows[i_b] > 0 and constraint_state.is_improved[i_b]:
            # A dof of an island standing still keeps its value, see func_update_constraint_per_env. A single-island
            # scene sums the env's rows by index, its one island holding every row in order.
            is_island_moving = True
            i_row_start = 0
            n_rows = constraint_state.n_rows[i_b]
            if qd.static(not rigid_config.is_single_island):
                i_island = island_state.dofs_island_idx[i_d, i_b]
                is_island_moving = qd.cast(constraint_state.island.is_improved[i_island, i_b], qd.u1)
                i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
                n_rows = constraint_state.island.row_slices.n_items[i_island, i_b]
            if is_island_moving:
                qfrc = gs.qd_float(0.0)
                for i_row_ in range(n_rows):
                    i_row = i_row_start + i_row_
                    if qd.static(not rigid_config.is_single_island):
                        i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
                    qfrc += constraint_state.jac[i_row, i_d, i_b] * constraint_state.efc_force[i_row, i_b]
                constraint_state.qfrc_constraint[i_d, i_b] = qfrc
                if qd.static(update_gradient):
                    constraint_state.grad[i_d, i_b] = (
                        constraint_state.Ma[i_d, i_b] - dyn_state.dofs.qf_smooth[i_d, i_b] - qfrc
                    )


@qd.func
def _func_update_gradient(
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Step 5: update the gradient of every env still iterating, one env per thread.

    Where the solve is seeded one env per thread (see has_per_env_solve_seed in rigid/data.py), the Hessian of the env
    is assembled and factored first.
    """
    B = constraint_state.grad.shape[1]
    qd.loop_config(name="update_gradient", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL, block_dim=32)
    for i_b in range(B):
        if constraint_state.n_rows[i_b] > 0 and constraint_state.is_improved[i_b]:
            if qd.static(rigid_config.has_per_env_solve_seed):
                solver.func_hessian_and_cholesky_factor_direct_per_env(
                    i_b, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config
                )
            solver.func_update_gradient_per_env(
                i_b, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config
            )


@qd.func
def _func_islands_linesearch_and_apply(
    n_iters_left: qd.types.ndarray(qd.i32, ndim=0),
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Steps 1 to 4: the lockstep line search of every island of an env and the step applied, by the lanes of the env's
    block (see linesearch.py).

    A single-island scene runs the search of its one island by the lanes with the state in registers
    (func_search_single_island_per_env). Without the cooperative kernels (a GPU where they are disabled, the arm pinned
    regardless) lane 0 runs the serial sweeps.

    Under the cooperative kernels the lanes of an env that moved then update the active flag and the force of its rows
    (_func_update_constraint_forces_per_env), while its rows are still in cache.

    The first lane opens the iteration of the graph loop: it counts the iteration and ends the loop, which the search
    direction of any env that iterates on resumes (see _func_islands_update_search_direction).
    """
    BLOCK_DIM = qd.static(32)
    B = constraint_state.grad.shape[1]
    qd.loop_config(name="islands_linesearch", block_dim=BLOCK_DIM)
    for i_b, tid in qd.ndrange(B, BLOCK_DIM):
        if i_b == 0 and tid == 0:
            constraint_state.n_solver_iters[()] = constraint_state.n_solver_iters[()] + 1
            constraint_state.n_iters_left_next[()] = n_iters_left[()] - 1
            n_iters_left[()] = 0
        if constraint_state.n_rows[i_b] > 0 and constraint_state.is_improved[i_b]:
            if qd.static(rigid_config.enable_cooperative_constraint_kernels and rigid_config.is_single_island):
                linesearch.func_mv_jv_coop_per_env(
                    i_b, tid, dyn_state, island_state, constraint_state, rigid_info, rigid_config
                )
                is_moved = linesearch.func_search_single_island_per_env(
                    i_b,
                    tid,
                    BLOCK_DIM,
                    dyn_state,
                    island_state,
                    constraint_state,
                    dyn_info,
                    rigid_info,
                    rigid_config,
                    is_coop=True,
                )
                if tid == 0:
                    constraint_state.is_improved[i_b] = is_moved
                if is_moved:
                    _func_update_constraint_forces_per_env(i_b, tid, island_state, constraint_state, rigid_config)
            elif qd.static(rigid_config.enable_cooperative_constraint_kernels):
                is_moved = linesearch.func_linesearch_islands_coop_per_env(
                    i_b, tid, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config
                )
                if tid == 0:
                    constraint_state.is_improved[i_b] = is_moved
                if is_moved:
                    _func_update_constraint_forces_per_env(i_b, tid, island_state, constraint_state, rigid_config)
            else:
                if tid == 0:
                    constraint_state.is_improved[i_b] = linesearch.func_linesearch_islands_serial_per_env(
                        i_b, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config
                    )


@qd.func
def _func_islands_update_search_direction(
    n_iters_left: qd.types.ndarray(qd.i32, ndim=0),
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Step 6: every island's exit test and next direction, see _func_islands_linesearch_and_apply for the lane
    arrangement.

    An env that iterates on resumes the graph loop with the iterations left, every such env writing the same count.
    """
    BLOCK_DIM = qd.static(32)
    B = constraint_state.grad.shape[1]
    qd.loop_config(name="islands_update_search_direction", block_dim=BLOCK_DIM)
    for i_b, tid in qd.ndrange(B, BLOCK_DIM):
        if constraint_state.n_rows[i_b] > 0 and constraint_state.is_improved[i_b]:
            if qd.static(rigid_config.enable_cooperative_constraint_kernels and rigid_config.is_single_island):
                is_improved = linesearch.func_exit_single_island_per_env(
                    i_b,
                    tid,
                    BLOCK_DIM,
                    island_state,
                    constraint_state,
                    rigid_info,
                    rigid_config,
                    is_coop=True,
                    certify=False,
                )
                if tid == 0:
                    constraint_state.is_improved[i_b] = is_improved
                    if is_improved:
                        n_iters_left[()] = constraint_state.n_iters_left_next[()]
            elif qd.static(rigid_config.enable_cooperative_constraint_kernels):
                is_improved = linesearch.func_exit_islands_coop_per_env(
                    i_b, tid, island_state, constraint_state, rigid_info, rigid_config, certify=False
                )
                if tid == 0:
                    constraint_state.is_improved[i_b] = is_improved
                    if is_improved:
                        n_iters_left[()] = constraint_state.n_iters_left_next[()]
            else:
                if tid == 0:
                    is_improved = linesearch.func_exit_islands_serial_per_env(
                        i_b, island_state, constraint_state, rigid_info, rigid_config, certify=False
                    )
                    constraint_state.is_improved[i_b] = is_improved
                    if is_improved:
                        n_iters_left[()] = constraint_state.n_iters_left_next[()]


# ======================================== Multi-block above-cap Cholesky ============================================


@qd.func
def _func_above_cap_lookup_island(
    work_idx: int, island_state: IslandState, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Resolve an above-cap worklist index into (i_b, i_island, n_dofs)."""
    i_b = work_idx
    i_island = 0
    n_dofs = constraint_state.nt_H.shape[1]
    if qd.static(not rigid_config.is_single_island):
        n_classes = qd.static(
            len(solver.island_tile_caps(rigid_config.island_tile_cap_first, rigid_config.island_tile_cap_last))
        )
        max_per_class = constraint_state.island.factor_worklist_env_idx.shape[0] // n_classes
        i_slot = (n_classes - 1) * max_per_class + work_idx
        i_b = constraint_state.island.factor_worklist_env_idx[i_slot]
        i_island = constraint_state.island.factor_worklist_island_idx[i_slot]
        n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    return i_b, i_island, n_dofs


@qd.func
def _func_above_cap_select_next_wave(
    start_work_idx: int,
    above_cap_step_left: qd.types.ndarray(qd.i32, ndim=0),
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    TILE_DIM = qd.static(32)
    LAST_CAP = qd.static(rigid_config.island_tile_cap_last)
    wave_cap = constraint_state.above_cap_wave_work_idx.shape[0]
    n_work = constraint_state.n_rows.shape[0]
    if qd.static(not rigid_config.is_single_island):
        n_classes = qd.static(
            len(solver.island_tile_caps(rigid_config.island_tile_cap_first, rigid_config.island_tile_cap_last))
        )
        n_work = constraint_state.island.factor_worklist_n_islands[n_classes - 1]
    n_wave = 0
    n_wave_blocks = 0
    i_work_next = n_work
    for i_work in range(start_work_idx, n_work):
        if n_wave < wave_cap:
            i_b, i_island, n_dofs = _func_above_cap_lookup_island(i_work, island_state, constraint_state, rigid_config)
            if (
                n_dofs > LAST_CAP
                and not func_is_tree_island(i_island, i_b, constraint_state, rigid_config)
                and constraint_state.n_rows[i_b] > 0
                and constraint_state.is_improved[i_b]
                and constraint_state.island.is_improved[i_island, i_b]
            ):
                constraint_state.above_cap_wave_work_idx[n_wave] = i_work
                n_wave += 1
                n_wave_blocks = qd.max(n_wave_blocks, (n_dofs + TILE_DIM - 1) // TILE_DIM)
                if n_wave == wave_cap:
                    i_work_next = i_work + 1
    constraint_state.above_cap_work_idx[None] = i_work_next
    constraint_state.above_cap_wave_n_islands[None] = n_wave
    constraint_state.above_cap_wave_n_blocks[None] = n_wave_blocks
    constraint_state.above_cap_k_blk[None] = 0
    above_cap_step_left[()] = 1 if n_wave > 0 else 0


@qd.func
def _func_above_cap_init_cursor(
    above_cap_step_left: qd.types.ndarray(qd.i32, ndim=0),
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    qd.loop_config(name="above_cap_init_cursor", block_dim=1)
    for _ in range(1):
        _func_above_cap_select_next_wave(0, above_cap_step_left, island_state, constraint_state, rigid_config)


@qd.func
def _func_above_cap_potrf(
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Factor the current diagonal tile of every oversized island in the active wave."""
    TILE_DIM = qd.static(32)
    LOG2_TILE_DIM = qd.static(5)
    qd.loop_config(name="above_cap_potrf", block_dim=TILE_DIM)
    for i_wave, tid in qd.ndrange(constraint_state.above_cap_wave_work_idx.shape[0], TILE_DIM):
        EPS = rigid_info.EPS[None]
        if i_wave < constraint_state.above_cap_wave_n_islands[None]:
            work_idx = constraint_state.above_cap_wave_work_idx[i_wave]
            k_blk = constraint_state.above_cap_k_blk[None]
            i_b, i_island, n_dofs = _func_above_cap_lookup_island(
                work_idx, island_state, constraint_state, rigid_config
            )
            if k_blk < (n_dofs + TILE_DIM - 1) // TILE_DIM:
                if k_blk == 0 and tid == 0:
                    constraint_state.island.is_factor_shifted[i_island, i_b] = False
                qd.simt.block.sync()
                if not constraint_state.island.is_factor_shifted[i_island, i_b]:
                    i_d_start = island_state.dof_slices.start[i_island, i_b]
                    i_d_range_start = island_state.dof_range_start[i_island, i_b]
                    k_blk_lo = k_blk * TILE_DIM
                    n_k = qd.min(TILE_DIM, n_dofs - k_blk_lo)
                    k_d = func_list_item(
                        island_state.dofs_idx,
                        qd.min(k_blk_lo + tid, n_dofs - 1),
                        i_d_start,
                        i_d_range_start,
                        i_b,
                    )
                    L_kk = qd.simt.Tile32x32.eye(dtype=gs.qd_float)
                    if tid < n_k:
                        for c in qd.static(range(TILE_DIM)):
                            if c <= tid:
                                j_d = func_list_item(
                                    island_state.dofs_idx, k_blk_lo + c, i_d_start, i_d_range_start, i_b
                                )
                                L_kk.r[c] = constraint_state.nt_H[i_b, k_d, j_d]
                    # Recover the pre-factorization Hessian diagonal H_ii = H_schur_ii + sum_{c < k_blk_lo} L_{i,c}^2
                    # so the pivot threshold EPS * max(H_ii, EPS) matches the left-looking tiled Cholesky path.
                    H_ii = gs.qd_float(1.0)
                    if qd.static(not rigid_config.enable_jacobi_equilibration):
                        if tid < n_k:
                            H_ii = constraint_state.nt_H[i_b, k_d, k_d]
                            for c in range(k_blk_lo):
                                j_d = func_list_item(island_state.dofs_idx, c, i_d_start, i_d_range_start, i_b)
                                L_kc = constraint_state.nt_H[i_b, k_d, j_d]
                                H_ii += L_kc**2
                    pivot_tol = EPS * qd.max(H_ii, EPS)
                    L_kk.cholesky_(gs.qd_float(0.0))
                    is_lane_indefinite = False
                    if tid < n_k:
                        for c in qd.static(range(TILE_DIM)):
                            if c <= tid:
                                j_d = func_list_item(
                                    island_state.dofs_idx, k_blk_lo + c, i_d_start, i_d_range_start, i_b
                                )
                                constraint_state.nt_H[i_b, k_d, j_d] = L_kk.r[c]
                        L_diag = constraint_state.nt_H[i_b, k_d, k_d]
                        if not (L_diag > 0.0 and L_diag**2 > pivot_tol):
                            is_lane_indefinite = True
                    if qd.simt.subgroup.any_true_tiled(is_lane_indefinite, LOG2_TILE_DIM) != 0:
                        if tid == 0:
                            constraint_state.island.is_factor_shifted[i_island, i_b] = True


@qd.func
def _func_above_cap_trsm(
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    """Solve all trailing panel tiles in parallel across the active wave, skipping zero tiles."""
    TILE_DIM = qd.static(32)
    LOG2_TILE_DIM = qd.static(5)
    max_rem = (constraint_state.nt_H.shape[1] + TILE_DIM - 1) // TILE_DIM - 1
    n_wave_slots = constraint_state.above_cap_wave_work_idx.shape[0]
    qd.loop_config(name="above_cap_trsm", block_dim=TILE_DIM)
    for i_flat, tid in qd.ndrange(n_wave_slots * max_rem, TILE_DIM):
        i_wave, i_off = i_flat // max_rem, i_flat % max_rem
        if i_wave < constraint_state.above_cap_wave_n_islands[None]:
            work_idx = constraint_state.above_cap_wave_work_idx[i_wave]
            k_blk = constraint_state.above_cap_k_blk[None]
            i_b, i_island, n_dofs = _func_above_cap_lookup_island(
                work_idx, island_state, constraint_state, rigid_config
            )
            n_rem = (n_dofs + TILE_DIM - 1) // TILE_DIM - k_blk - 1
            if i_off < n_rem and not constraint_state.island.is_factor_shifted[i_island, i_b]:
                i_d_start = island_state.dof_slices.start[i_island, i_b]
                i_d_range_start = island_state.dof_range_start[i_island, i_b]
                k_blk_lo = k_blk * TILE_DIM
                i_blk_lo = (k_blk + 1 + i_off) * TILE_DIM
                n_i = qd.min(TILE_DIM, n_dofs - i_blk_lo)
                i_d = func_list_item(
                    island_state.dofs_idx,
                    qd.min(i_blk_lo + tid, n_dofs - 1),
                    i_d_start,
                    i_d_range_start,
                    i_b,
                )
                L_ik = qd.simt.Tile32x32.zeros(dtype=gs.qd_float)
                has_nz = False
                if tid < n_i:
                    for c in qd.static(range(TILE_DIM)):
                        j_d = func_list_item(island_state.dofs_idx, k_blk_lo + c, i_d_start, i_d_range_start, i_b)
                        val = constraint_state.nt_H[i_b, i_d, j_d]
                        L_ik.r[c] = val
                        if val != 0.0:
                            has_nz = True
                if qd.simt.subgroup.any_true_tiled(has_nz, LOG2_TILE_DIM) != 0:
                    k_d = func_list_item(island_state.dofs_idx, k_blk_lo + tid, i_d_start, i_d_range_start, i_b)
                    L_kk = qd.simt.Tile32x32.eye(dtype=gs.qd_float)
                    for c in qd.static(range(TILE_DIM)):
                        if c <= tid:
                            j_d = func_list_item(island_state.dofs_idx, k_blk_lo + c, i_d_start, i_d_range_start, i_b)
                            L_kk.r[c] = constraint_state.nt_H[i_b, k_d, j_d]
                    L_kk.solve_triangular_(L_ik)
                    if tid < n_i:
                        for c in qd.static(range(TILE_DIM)):
                            j_d = func_list_item(island_state.dofs_idx, k_blk_lo + c, i_d_start, i_d_range_start, i_b)
                            constraint_state.nt_H[i_b, i_d, j_d] = L_ik.r[c]


@qd.func
def _func_above_cap_syrk(
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    """Update trailing lower-triangle Schur tiles in parallel across the active wave, skipping zero tiles."""
    TILE_DIM = qd.static(32)
    LOG2_TILE_DIM = qd.static(5)
    max_blocks = (constraint_state.nt_H.shape[1] + TILE_DIM - 1) // TILE_DIM
    max_pairs = (max_blocks - 1) * max_blocks // 2
    n_wave_slots = constraint_state.above_cap_wave_work_idx.shape[0]
    qd.loop_config(name="above_cap_syrk", block_dim=TILE_DIM)
    for i_flat, tid in qd.ndrange(n_wave_slots * max_pairs, TILE_DIM):
        sh_Lik = qd.simt.block.SharedArray((TILE_DIM, TILE_DIM), gs.qd_float)
        sh_Ljk = qd.simt.block.SharedArray((TILE_DIM, TILE_DIM), gs.qd_float)
        i_wave, i_pair = i_flat // max_pairs, i_flat % max_pairs
        if i_wave < constraint_state.above_cap_wave_n_islands[None]:
            work_idx = constraint_state.above_cap_wave_work_idx[i_wave]
            k_blk = constraint_state.above_cap_k_blk[None]
            i_b, i_island, n_dofs = _func_above_cap_lookup_island(
                work_idx, island_state, constraint_state, rigid_config
            )
            n_rem = (n_dofs + TILE_DIM - 1) // TILE_DIM - k_blk - 1
            n_pairs = n_rem * (n_rem + 1) // 2
            if n_rem > 0 and i_pair < n_pairs and not constraint_state.island.is_factor_shifted[i_island, i_b]:
                i_d_start = island_state.dof_slices.start[i_island, i_b]
                i_d_range_start = island_state.dof_range_start[i_island, i_b]
                i_off, j_off = func_linear_to_lower_tri(i_pair)
                k_blk_lo = k_blk * TILE_DIM
                i_blk_lo = (k_blk + 1 + i_off) * TILE_DIM
                j_blk_lo = (k_blk + 1 + j_off) * TILE_DIM
                n_i = qd.min(TILE_DIM, n_dofs - i_blk_lo)
                n_j = qd.min(TILE_DIM, n_dofs - j_blk_lo)
                i_d = func_list_item(
                    island_state.dofs_idx,
                    qd.min(i_blk_lo + tid, n_dofs - 1),
                    i_d_start,
                    i_d_range_start,
                    i_b,
                )
                has_i_nz = False
                for c in qd.static(range(TILE_DIM)):
                    val = gs.qd_float(0.0)
                    if tid < n_i:
                        k_d = func_list_item(island_state.dofs_idx, k_blk_lo + c, i_d_start, i_d_range_start, i_b)
                        val = constraint_state.nt_H[i_b, i_d, k_d]
                        if val != 0.0:
                            has_i_nz = True
                    sh_Lik[tid, c] = val
                if qd.simt.subgroup.any_true_tiled(has_i_nz, LOG2_TILE_DIM) != 0:
                    has_j_nz = False
                    if i_off == j_off:
                        has_j_nz = True
                        for c in qd.static(range(TILE_DIM)):
                            sh_Ljk[tid, c] = sh_Lik[tid, c]
                    else:
                        j_row_d = func_list_item(
                            island_state.dofs_idx,
                            qd.min(j_blk_lo + tid, n_dofs - 1),
                            i_d_start,
                            i_d_range_start,
                            i_b,
                        )
                        for c in qd.static(range(TILE_DIM)):
                            val = gs.qd_float(0.0)
                            if tid < n_j:
                                k_d = func_list_item(
                                    island_state.dofs_idx, k_blk_lo + c, i_d_start, i_d_range_start, i_b
                                )
                                val = constraint_state.nt_H[i_b, j_row_d, k_d]
                                if val != 0.0:
                                    has_j_nz = True
                            sh_Ljk[tid, c] = val
                    if qd.simt.subgroup.any_true_tiled(has_j_nz, LOG2_TILE_DIM) != 0:
                        H_ij = qd.simt.Tile32x32.zeros(dtype=gs.qd_float)
                        for c in range(TILE_DIM):
                            H_ij -= qd.outer(sh_Lik[tid, c], sh_Ljk[tid, c])
                        if tid < n_i:
                            for c in qd.static(range(TILE_DIM)):
                                if c < n_j and (i_off != j_off or c <= tid):
                                    j_d = func_list_item(
                                        island_state.dofs_idx,
                                        j_blk_lo + c,
                                        i_d_start,
                                        i_d_range_start,
                                        i_b,
                                    )
                                    constraint_state.nt_H[i_b, i_d, j_d] = (
                                        constraint_state.nt_H[i_b, i_d, j_d] + H_ij.r[c]
                                    )


@qd.func
def _func_above_cap_trsv(
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Solve the triangular Newton system for every completed island in the active wave."""
    TILE_DIM = qd.static(32)
    LOG2_TILE_DIM = qd.static(5)
    N_WARPS = qd.static(8)
    BLOCK_DIM = qd.static(N_WARPS * TILE_DIM)
    qd.loop_config(name="above_cap_trsv", block_dim=BLOCK_DIM)
    for i_wave, tid in qd.ndrange(constraint_state.above_cap_wave_work_idx.shape[0], BLOCK_DIM):
        sh_L = qd.simt.block.SharedArray((TILE_DIM, TILE_DIM), gs.qd_float)
        sh_v = qd.simt.block.SharedArray((TILE_DIM,), gs.qd_float)
        sh_d = qd.simt.block.SharedArray((TILE_DIM,), gs.qd_int)
        i_warp = tid // TILE_DIM
        i_lane = tid % TILE_DIM
        if (
            constraint_state.above_cap_k_blk[None] + 1 >= constraint_state.above_cap_wave_n_blocks[None]
            and i_wave < constraint_state.above_cap_wave_n_islands[None]
        ):
            work_idx = constraint_state.above_cap_wave_work_idx[i_wave]
            i_b, i_island, n_dofs = _func_above_cap_lookup_island(
                work_idx, island_state, constraint_state, rigid_config
            )
            n_blocks = (n_dofs + TILE_DIM - 1) // TILE_DIM
            if constraint_state.island.is_factor_shifted[i_island, i_b]:
                if tid == 0:
                    solver.func_hessian_and_cholesky_factor_direct_per_island(
                        i_b,
                        i_island,
                        dyn_state,
                        island_state,
                        constraint_state,
                        dyn_info,
                        rigid_info,
                        rigid_config,
                        start_shifted=True,
                    )
                    solver.func_cholesky_solve_per_island(
                        i_b,
                        i_island,
                        constraint_state.grad,
                        constraint_state.Mgrad,
                        island_state,
                        constraint_state,
                        rigid_config,
                    )
                    constraint_state.island.is_factor_shifted[i_island, i_b] = False
            else:
                i_d_start = island_state.dof_slices.start[i_island, i_b]
                i_d_range_start = island_state.dof_range_start[i_island, i_b]

                for i_chunk_ in range((n_dofs + BLOCK_DIM - 1) // BLOCK_DIM):
                    j_d_ = i_chunk_ * BLOCK_DIM + tid
                    if j_d_ < n_dofs:
                        j_d = func_list_item(island_state.dofs_idx, j_d_, i_d_start, i_d_range_start, i_b)
                        val = constraint_state.grad[j_d, i_b]
                        if qd.static(rigid_config.enable_jacobi_equilibration):
                            val *= constraint_state.nt_jacobi[j_d, i_b]
                        constraint_state.Mgrad[j_d, i_b] = val
                qd.simt.block.sync()

                # Forward solve L y = b in 32x32 right-looking blocks with coalesced row reads.
                for k_blk_fwd in range(n_blocks):
                    k_blk_lo = k_blk_fwd * TILE_DIM
                    n_k = qd.min(TILE_DIM, n_dofs - k_blk_lo)
                    if i_warp == 0 and i_lane < n_k:
                        k_d = func_list_item(island_state.dofs_idx, k_blk_lo + i_lane, i_d_start, i_d_range_start, i_b)
                        sh_d[i_lane] = k_d
                        sh_v[i_lane] = constraint_state.Mgrad[k_d, i_b]
                    qd.simt.block.sync()
                    for r_chunk in range(TILE_DIM // N_WARPS):
                        r = r_chunk * N_WARPS + i_warp
                        if r < n_k and i_lane <= r:
                            r_d = sh_d[r]
                            c_d = sh_d[i_lane]
                            sh_L[r, i_lane] = constraint_state.nt_H[i_b, r_d, c_d]
                    qd.simt.block.sync()
                    if i_warp == 0:
                        y_lane = sh_v[i_lane] if i_lane < n_k else gs.qd_float(0.0)
                        for r in range(n_k):
                            val = sh_L[r, i_lane] * y_lane if i_lane < r else gs.qd_float(0.0)
                            dot = su.qd_block_sum(val, LOG2_TILE_DIM)
                            if i_lane == r:
                                y_lane = (sh_v[r] - dot) / sh_L[r, r]
                                sh_v[r] = y_lane
                        if i_lane < n_k:
                            r_d = sh_d[i_lane]
                            constraint_state.Mgrad[r_d, i_b] = y_lane
                    qd.simt.block.sync()
                    rem_start = k_blk_lo + TILE_DIM
                    if rem_start < n_dofs:
                        k_d = sh_d[i_lane]
                        y_k = sh_v[i_lane]
                        n_rem_rows = n_dofs - rem_start
                        for r_chunk in range((n_rem_rows + N_WARPS - 1) // N_WARPS):
                            i_d_ = rem_start + r_chunk * N_WARPS + i_warp
                            if i_d_ < n_dofs:
                                i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                                dot = su.qd_block_sum(constraint_state.nt_H[i_b, i_d, k_d] * y_k, LOG2_TILE_DIM)
                                if i_lane == 0 and dot != 0.0:
                                    constraint_state.Mgrad[i_d, i_b] = constraint_state.Mgrad[i_d, i_b] - dot
                        qd.simt.block.sync()

                # Backward solve L^T x = y in 32x32 right-looking blocks with coalesced row reads.
                for k_blk_rev in range(n_blocks):
                    k_blk_bwd = n_blocks - 1 - k_blk_rev
                    k_blk_lo = k_blk_bwd * TILE_DIM
                    n_k = qd.min(TILE_DIM, n_dofs - k_blk_lo)
                    if i_warp == 0 and i_lane < n_k:
                        k_d = func_list_item(island_state.dofs_idx, k_blk_lo + i_lane, i_d_start, i_d_range_start, i_b)
                        sh_d[i_lane] = k_d
                        sh_v[i_lane] = constraint_state.Mgrad[k_d, i_b]
                    qd.simt.block.sync()
                    for r_chunk in range(TILE_DIM // N_WARPS):
                        r = r_chunk * N_WARPS + i_warp
                        if r < n_k and i_lane <= r:
                            r_d = sh_d[r]
                            c_d = sh_d[i_lane]
                            sh_L[r, i_lane] = constraint_state.nt_H[i_b, r_d, c_d]
                    qd.simt.block.sync()
                    if i_warp == 0:
                        x_lane = sh_v[i_lane] if i_lane < n_k else gs.qd_float(0.0)
                        for r_rev in range(n_k):
                            r = n_k - 1 - r_rev
                            val = sh_L[i_lane, r] * x_lane if i_lane > r and i_lane < n_k else gs.qd_float(0.0)
                            dot = su.qd_block_sum(val, LOG2_TILE_DIM)
                            if i_lane == r:
                                x_lane = (sh_v[r] - dot) / sh_L[r, r]
                                sh_v[r] = x_lane
                        if i_lane < n_k:
                            r_d = sh_d[i_lane]
                            constraint_state.Mgrad[r_d, i_b] = x_lane
                    qd.simt.block.sync()
                    if k_blk_lo > 0:
                        for i_chunk_ in range((k_blk_lo + BLOCK_DIM - 1) // BLOCK_DIM):
                            j_d_ = i_chunk_ * BLOCK_DIM + tid
                            if j_d_ < k_blk_lo:
                                j_d = func_list_item(island_state.dofs_idx, j_d_, i_d_start, i_d_range_start, i_b)
                                acc = gs.qd_float(0.0)
                                for r in range(n_k):
                                    r_d = sh_d[r]
                                    acc += constraint_state.nt_H[i_b, r_d, j_d] * sh_v[r]
                                if acc != 0.0:
                                    constraint_state.Mgrad[j_d, i_b] = constraint_state.Mgrad[j_d, i_b] - acc
                        qd.simt.block.sync()

                if qd.static(rigid_config.enable_jacobi_equilibration):
                    for i_chunk_ in range((n_dofs + BLOCK_DIM - 1) // BLOCK_DIM):
                        j_d_ = i_chunk_ * BLOCK_DIM + tid
                        if j_d_ < n_dofs:
                            j_d = func_list_item(island_state.dofs_idx, j_d_, i_d_start, i_d_range_start, i_b)
                            constraint_state.Mgrad[j_d, i_b] = (
                                constraint_state.Mgrad[j_d, i_b] * constraint_state.nt_jacobi[j_d, i_b]
                            )


@qd.func
def _func_above_cap_advance(
    above_cap_step_left: qd.types.ndarray(qd.i32, ndim=0),
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    qd.loop_config(name="above_cap_advance", block_dim=1)
    for _ in range(1):
        k_blk = constraint_state.above_cap_k_blk[None]
        if k_blk + 1 >= constraint_state.above_cap_wave_n_blocks[None]:
            _func_above_cap_select_next_wave(
                constraint_state.above_cap_work_idx[None],
                above_cap_step_left,
                island_state,
                constraint_state,
                rigid_config,
            )
        else:
            constraint_state.above_cap_k_blk[None] = k_blk + 1
            above_cap_step_left[()] = 1


@qd.func
def _func_solve_iter_pre(
    n_iters_left: qd.types.ndarray(qd.i32, ndim=0),
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_tiled_newton: qd.template(),
    skip_above_cap: qd.template(),
):
    # Every island's line search in lockstep, the step applied and the CG gradients saved per island
    _func_islands_linesearch_and_apply(
        n_iters_left, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config
    )
    if qd.static(not rigid_config.enable_cooperative_constraint_kernels):
        _func_update_constraint_forces(island_state, constraint_state, rigid_config)
    # The tiled Newton factor below reads the gradient alone, so the thread of a dof forms it with its force
    if qd.static(not rigid_config.enable_tree_hessian):
        _func_update_qfrc_constraint_per_dof(
            dyn_state, island_state, constraint_state, rigid_config, update_gradient=is_tiled_newton
        )
    elif qd.static(is_tiled_newton):
        solver.func_update_gradient_no_solve(
            dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config
        )
    if qd.static(is_tiled_newton):
        # Every island's Hessian block maintained in nt_H, patched with the rows whose active state flipped, then a
        # tiled factor + solve of every island in its own shared tile, which reads the block without consuming it,
        # the coupled elliptic-cone block bracketed around the factor (see func_wrap_cone_hessian).
        solver.func_island_hessian_assemble_all(island_state, constraint_state, rigid_info, rigid_config, patch=True)
        solver.func_wrap_cone_hessian(constraint_state, rigid_config, is_removal=False, is_enabled=True)
        solver.func_island_tiled_factor_solve_all(
            constraint_state.grad,
            constraint_state.Mgrad,
            dyn_state,
            island_state,
            constraint_state,
            dyn_info,
            rigid_info,
            rigid_config,
            skip_above_cap,
            write_L=False,
        )


@qd.func
def _func_solve_iter_post(
    n_iters_left: qd.types.ndarray(qd.i32, ndim=0),
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_tiled_newton: qd.template(),
):
    if qd.static(is_tiled_newton):
        solver.func_wrap_cone_hessian(constraint_state, rigid_config, is_removal=True, is_enabled=True)
    else:
        _func_update_gradient(dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config)
    _func_islands_update_search_direction(n_iters_left, island_state, constraint_state, rigid_info, rigid_config)


@qd.kernel(graph=True, fastcache=True)
def _kernel_solve_init_above_cap_graph(
    above_cap_step_left: qd.types.ndarray(qd.i32, ndim=0),
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    solver.func_solve_init_pre(
        dyn_state,
        island_state,
        constraint_state,
        dyn_info,
        rigid_info,
        rigid_config,
        skip_above_cap=True,
        write_L=False,
    )
    _func_above_cap_init_cursor(above_cap_step_left, island_state, constraint_state, rigid_config)
    while qd.graph.do_while(above_cap_step_left):
        _func_above_cap_potrf(island_state, constraint_state, rigid_info, rigid_config)
        _func_above_cap_trsm(island_state, constraint_state, rigid_config)
        _func_above_cap_syrk(island_state, constraint_state, rigid_config)
        _func_above_cap_trsv(dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config)
        _func_above_cap_advance(above_cap_step_left, island_state, constraint_state, rigid_config)
    solver.func_solve_init_post(
        dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config, write_L=False
    )


@qd.kernel(graph=True, fastcache=True)
def _kernel_solve_above_cap_graph(
    n_iters_left: qd.types.ndarray(qd.i32, ndim=0),
    above_cap_step_left: qd.types.ndarray(qd.i32, ndim=0),
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    while qd.graph.do_while(n_iters_left):
        _func_solve_iter_pre(
            n_iters_left,
            dyn_state,
            island_state,
            constraint_state,
            dyn_info,
            rigid_info,
            rigid_config,
            is_tiled_newton=True,
            skip_above_cap=True,
        )
        _func_above_cap_init_cursor(above_cap_step_left, island_state, constraint_state, rigid_config)
        while qd.graph.do_while(above_cap_step_left):
            _func_above_cap_potrf(island_state, constraint_state, rigid_info, rigid_config)
            _func_above_cap_trsm(island_state, constraint_state, rigid_config)
            _func_above_cap_syrk(island_state, constraint_state, rigid_config)
            _func_above_cap_trsv(dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config)
            _func_above_cap_advance(above_cap_step_left, island_state, constraint_state, rigid_config)
        _func_solve_iter_post(
            n_iters_left,
            dyn_state,
            island_state,
            constraint_state,
            dyn_info,
            rigid_info,
            rigid_config,
            is_tiled_newton=True,
        )


# ======================================== Fused SMEM-resident Newton ================================================

# Static ladder of DOF capacities served by the single-block SMEM-resident forward Newton kernel (see
# _smem_fused_dofs_cap). Capping the per-block shared memory footprint at 32 KiB (or the active GPU's block limit,
# whichever is smaller) keeps >= 3 resident warps/SM on 100 KiB SMs and fits 32 KiB Metal blocks uniformly across
# precisions: up to 112 DOFs in fp32 (~28.6 KiB) and 80 DOFs in fp64 (~30.7 KiB). Above 32 KiB (128 DOFs fp32 /
# 96 DOFs fp64), residency drops to 2 warps/SM and solve_decomposed overtakes the single-warp kernel.
_SMEM_FUSED_DOFS_CAPS = (16, 32, 40, 48, 64, 80, 96, 112)
_SMEM_FUSED_MAX_DOFS = _SMEM_FUSED_DOFS_CAPS[-1]
_SMEM_FUSED_MAX_BYTES = 32 * 1024


def _smem_fused_bytes(cap: int, enable_jacobi_equilibration: bool) -> int:
    """Shared memory footprint (bytes) of kernel_solve_smem_fused for a given static DOF capacity."""
    itemsize = 4 if gs.qd_float == qd.f32 else 8
    n_vec = 8 if enable_jacobi_equilibration else 7
    n_floats = cap * (cap + 1) // 2 + n_vec * cap + (0 if enable_jacobi_equilibration else 1)
    # 6 flip indices + 32 active-row compaction slots (int32), plus 256 B alignment/driver margin.
    return n_floats * itemsize + 38 * 4 + 256


def _smem_fused_dofs_cap(constraint_state: ConstraintState, rigid_config) -> int | None:
    """Return the static DOF capacity for kernel_solve_smem_fused if the scene qualifies, or None."""
    if not (
        rigid_config.backend != gs.cpu
        and not rigid_config.requires_grad
        and rigid_config.enable_cooperative_constraint_kernels
        and rigid_config.solver_type == gs.constraint_solver.Newton
        and rigid_config.is_single_island
        and not rigid_config.enable_elliptic_friction
        and not rigid_config.use_hibernation
        and not rigid_config.sparse_solve
        and not rigid_config.enable_tree_factor
        and not rigid_config.has_per_env_solve_seed
        and not rigid_config.enable_multiblock_island_factor
    ):
        return None
    n_dofs = constraint_state.qacc.shape[0]
    if not (0 < n_dofs <= _SMEM_FUSED_MAX_DOFS):
        return None
    smem_limit = min(get_gpu_block_shared_memory_bytes(), _SMEM_FUSED_MAX_BYTES)
    for cap in _SMEM_FUSED_DOFS_CAPS:
        if n_dofs <= cap:
            if _smem_fused_bytes(cap, rigid_config.enable_jacobi_equilibration) <= smem_limit:
                return cap
            return None
    return None


@qd.func
def _func_smem_col_base(j: int, n_dofs: int):
    """Starting offset of column j in a column-major packed lower triangle of an n_dofs x n_dofs matrix."""
    return j * n_dofs - (j * (j - 1)) // 2


@qd.func
def _func_smem_matvec_M(
    i_b: int,
    tid: int,
    n_dofs: int,
    vec_in: qd.template(),
    vec_out: qd.template(),
    rigid_info: RigidInfo,
):
    """Compute vec_out = M @ vec_in in shared memory with coalesced mass_mat loads across the 32 lanes."""
    BLOCK_DIM = qd.static(32)
    i_d = tid
    while i_d < n_dofs:
        acc = gs.qd_float(0.0)
        for j_d in range(rigid_info.dofs_mass_block_start[i_d], rigid_info.dofs_mass_block_end[i_d]):
            acc = acc + rigid_info.mass_mat[i_d, j_d, i_b] * vec_in[j_d]
        vec_out[i_d] = acc
        i_d = i_d + BLOCK_DIM
    qd.simt.block.sync()


@qd.func
def _func_smem_jaref_and_init_forces(
    i_b: int,
    tid: int,
    n_dofs: int,
    ne: int,
    nef: int,
    n_rows: int,
    vec: qd.template(),
    constraint_state: ConstraintState,
    compute_cost: qd.template(),
):
    """Compute Jaref = J @ vec - aref (1-lane-per-row sparse), update is_active and efc_force, and optionally cost."""
    BLOCK_DIM = qd.static(32)
    cost_rows = gs.qd_float(0.0)
    for i_chunk_ in range((n_rows + BLOCK_DIM - 1) // BLOCK_DIM):
        i_row = i_chunk_ * BLOCK_DIM + tid
        if i_row < n_rows:
            dot = gs.qd_float(0.0)
            for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                dot = dot + constraint_state.jac[i_row, i_d, i_b] * vec[i_d]
            Jaref = dot - constraint_state.aref[i_row, i_b]
            constraint_state.Jaref[i_row, i_b] = Jaref
            is_active = gs.qd_bool(True)
            floss_force = gs.qd_float(0.0)
            if ne <= i_row and i_row < nef:
                floss = constraint_state.efc_frictionloss[i_row, i_b]
                bound = constraint_state.diag[i_row, i_b] * floss
                is_neg = Jaref <= -bound
                is_pos = Jaref >= bound
                is_active = not (is_neg or is_pos)
                floss_force = is_neg * floss + is_pos * -floss
                if qd.static(compute_cost):
                    cost_rows = (
                        cost_rows
                        + is_neg * floss * (-gs.qd_float(0.5) * bound - Jaref)
                        + is_pos * floss * (-gs.qd_float(0.5) * bound + Jaref)
                    )
            elif nef <= i_row:
                is_active = Jaref < 0.0
            constraint_state.is_active[i_row, i_b] = is_active
            constraint_state.efc_force[i_row, i_b] = floss_force + qd.select(
                is_active, -Jaref * constraint_state.efc_D[i_row, i_b], gs.qd_float(0.0)
            )
            if qd.static(compute_cost):
                cost_rows = cost_rows + qd.select(
                    is_active,
                    gs.qd_float(0.5) * Jaref * Jaref * constraint_state.efc_D[i_row, i_b],
                    gs.qd_float(0.0),
                )
    qd.simt.block.sync()
    if qd.static(compute_cost):
        cost_rows = su.qd_block_sum(cost_rows)
    return cost_rows


@qd.func
def _func_smem_qfrc_and_grad(
    i_b: int,
    tid: int,
    n_dofs: int,
    n_rows: int,
    sh: qd.template(),
    constraint_state: ConstraintState,
):
    """Compute sh.qfrc = J^T @ efc_force (compacting non-zero rows) and sh.grad = sh.Ma - sh.qf_smooth - sh.qfrc."""
    BLOCK_DIM = qd.static(32)
    i_d = tid
    while i_d < n_dofs:
        sh.qfrc[i_d] = gs.qd_float(0.0)
        i_d = i_d + BLOCK_DIM
    qd.simt.block.sync()

    for i_chunk_ in range((n_rows + BLOCK_DIM - 1) // BLOCK_DIM):
        i_row_cand = i_chunk_ * BLOCK_DIM + tid
        has_f = gs.qd_int(0)
        if i_row_cand < n_rows and constraint_state.efc_force[i_row_cand, i_b] != 0.0:
            has_f = gs.qd_int(1)
        n_incl, n_nz = su.qd_block_scan(has_f)
        if has_f != 0:
            sh.act_rows[n_incl - 1] = i_row_cand
        qd.simt.block.sync()
        for i_nz in range(n_nz):
            i_row = sh.act_rows[i_nz]
            f = constraint_state.efc_force[i_row, i_b]
            i_d = tid
            while i_d < n_dofs:
                sh.qfrc[i_d] = sh.qfrc[i_d] + constraint_state.jac[i_row, i_d, i_b] * f
                i_d = i_d + BLOCK_DIM
        qd.simt.block.sync()

    i_d = tid
    while i_d < n_dofs:
        sh.grad[i_d] = sh.Ma[i_d] - sh.qf_smooth[i_d] - sh.qfrc[i_d]
        i_d = i_d + BLOCK_DIM
    qd.simt.block.sync()


@qd.func
def _func_smem_assemble_hessian(
    i_b: int,
    tid: int,
    n_dofs: int,
    n_rows: int,
    sh: qd.template(),
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Assemble H = M + J_act^T D J_act into column-major packed sh.L, compacting active rows via qd_block_scan."""
    BLOCK_DIM = qd.static(32)
    for j in range(n_dofs):
        col_base = _func_smem_col_base(j, n_dofs)
        i = j + tid
        while i < n_dofs:
            sh.L[col_base + (i - j)] = rigid_info.mass_mat[i, j, i_b]
            i = i + BLOCK_DIM
    qd.simt.block.sync()

    for i_chunk_ in range((n_rows + BLOCK_DIM - 1) // BLOCK_DIM):
        i_row_cand = i_chunk_ * BLOCK_DIM + tid
        is_act = gs.qd_int(0)
        if i_row_cand < n_rows and constraint_state.is_active[i_row_cand, i_b] != 0:
            is_act = gs.qd_int(1)
        n_incl, n_act = su.qd_block_scan(is_act)
        if is_act != 0:
            sh.act_rows[n_incl - 1] = i_row_cand
        qd.simt.block.sync()

        for i_act in range(n_act):
            i_row = sh.act_rows[i_act]
            efc_D = constraint_state.efc_D[i_row, i_b]
            i_d = tid
            while i_d < n_dofs:
                sh.tmp[i_d] = constraint_state.jac[i_row, i_d, i_b]
                i_d = i_d + BLOCK_DIM
            qd.simt.block.sync()
            for j in range(n_dofs):
                vj = sh.tmp[j] * efc_D
                if vj != 0.0:
                    col_base = _func_smem_col_base(j, n_dofs)
                    i = j + tid
                    while i < n_dofs:
                        sh.L[col_base + (i - j)] = sh.L[col_base + (i - j)] + sh.tmp[i] * vj
                        i = i + BLOCK_DIM
            qd.simt.block.sync()

    if qd.static(rigid_config.enable_jacobi_equilibration):
        i_d = tid
        while i_d < n_dofs:
            col_base = _func_smem_col_base(i_d, n_dofs)
            hess_diag = sh.L[col_base]
            scale = gs.qd_float(1.0)
            if hess_diag > 0.0:
                scale = gs.qd_float(1.0) / qd.sqrt(hess_diag)
            sh.jacobi[i_d] = scale
            i_d = i_d + BLOCK_DIM
        qd.simt.block.sync()
        for j in range(n_dofs):
            col_base = _func_smem_col_base(j, n_dofs)
            scale_j = sh.jacobi[j]
            i = j + tid
            while i < n_dofs:
                sh.L[col_base + (i - j)] = sh.L[col_base + (i - j)] * sh.jacobi[i] * scale_j
                i = i + BLOCK_DIM
        qd.simt.block.sync()


@qd.func
def _func_smem_cholesky_factor(
    tid: int,
    n_dofs: int,
    diag_shift: float,
    EPS: float,
    sh: qd.template(),
):
    """Warp-parallel right-looking in-place Cholesky in column-major packed sh.L.

    Returns whether any pivot cancelled below EPS * max(H_ii, EPS).
    """
    BLOCK_DIM = qd.static(32)
    i_d = tid
    while i_d < n_dofs:
        col_base = _func_smem_col_base(i_d, n_dofs)
        h_ii = sh.L[col_base]
        if diag_shift > 0.0:
            h_ii = h_ii * (gs.qd_float(1.0) + diag_shift)
            sh.L[col_base] = h_ii
        sh.tmp[i_d] = h_ii
        i_d = i_d + BLOCK_DIM
    qd.simt.block.sync()

    is_indefinite = False
    for k in range(n_dofs):
        col_k = _func_smem_col_base(k, n_dofs)
        pivot_sq = sh.L[col_k]
        pivot_tol = EPS * qd.max(sh.tmp[k], EPS)
        if not (pivot_sq > pivot_tol):
            is_indefinite = True
            if tid == 0:
                sh.L[col_k] = gs.qd_float(0.0)
            break
        L_kk = qd.sqrt(pivot_sq)
        inv_L_kk = gs.qd_float(1.0) / L_kk
        if tid == 0:
            sh.L[col_k] = L_kk
        i = k + 1 + tid
        while i < n_dofs:
            sh.L[col_k + (i - k)] = sh.L[col_k + (i - k)] * inv_L_kk
            i = i + BLOCK_DIM
        qd.simt.block.sync()

        for c in range(k + 1, n_dofs):
            L_ck = sh.L[col_k + (c - k)]
            if L_ck != 0.0:
                col_c = _func_smem_col_base(c, n_dofs)
                i = c + tid
                while i < n_dofs:
                    sh.L[col_c + (i - c)] = sh.L[col_c + (i - c)] - sh.L[col_k + (i - k)] * L_ck
                    i = i + BLOCK_DIM
        qd.simt.block.sync()
    qd.simt.block.sync()
    return is_indefinite


@qd.func
def _func_smem_assemble_and_factor(
    i_b: int,
    tid: int,
    n_dofs: int,
    n_rows: int,
    EPS: float,
    sh: qd.template(),
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Assemble and factor H in sh.L, retrying with a growing relative diagonal shift on pivot cancellation."""
    MAX_RETRIES = qd.static(12)
    diag_shift = gs.qd_float(0.0)
    for _ in range(MAX_RETRIES):
        _func_smem_assemble_hessian(i_b, tid, n_dofs, n_rows, sh, constraint_state, rigid_info, rigid_config)
        if not _func_smem_cholesky_factor(tid, n_dofs, diag_shift, EPS, sh):
            break
        diag_shift = solver.func_next_cholesky_shift(diag_shift, n_dofs, EPS)
    return diag_shift > 0.0


@qd.func
def _func_smem_rank1_update(
    i_b: int,
    tid: int,
    n_dofs: int,
    i_row: int,
    sign: float,
    EPS: float,
    sh: qd.template(),
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    """Apply one warp-parallel rank-1 Cholesky update (sign=+1) or downdate (sign=-1) for row i_row in sh.L."""
    BLOCK_DIM = qd.static(32)
    efc_D_sqrt = qd.sqrt(constraint_state.efc_D[i_row, i_b])
    i_d = tid
    while i_d < n_dofs:
        v = constraint_state.jac[i_row, i_d, i_b] * efc_D_sqrt
        if qd.static(rigid_config.enable_jacobi_equilibration):
            v = v * sh.jacobi[i_d]
        sh.tmp[i_d] = v
        i_d = i_d + BLOCK_DIM
    qd.simt.block.sync()

    is_degenerated = False
    for k in range(n_dofs):
        col_k = _func_smem_col_base(k, n_dofs)
        L_kk = sh.L[col_k]
        v_k = sh.tmp[k]
        if qd.abs(v_k) > EPS * L_kk:
            L_kk_sq = L_kk * L_kk
            L_kk_new_sq = L_kk_sq + sign * v_k * v_k
            if L_kk_new_sq < EPS * L_kk_sq:
                is_degenerated = True
                break
            L_kk_new = qd.sqrt(L_kk_new_sq)
            cos = L_kk_new / L_kk
            cos_inv = gs.qd_float(1.0) / cos
            sin = v_k / L_kk
            if tid == 0:
                sh.L[col_k] = L_kk_new
            j = k + 1 + tid
            while j < n_dofs:
                idx = col_k + (j - k)
                v_j = sh.tmp[j]
                L_jk = (sh.L[idx] + sign * sin * v_j) * cos_inv
                sh.L[idx] = L_jk
                sh.tmp[j] = v_j * cos - sin * L_jk
                j = j + BLOCK_DIM
            qd.simt.block.sync()
    qd.simt.block.sync()
    return is_degenerated


@qd.func
def _func_smem_cholesky_solve(
    tid: int,
    n_dofs: int,
    sh: qd.template(),
    rigid_config: qd.template(),
    n_dofs_per_lane: qd.template(),
):
    """Solve L @ L^T @ x = sh.grad in registers from column-major packed sh.L, writing Mgrad into sh.tmp."""
    BLOCK_DIM = qd.static(32)
    N_DOFS_PER_LANE = qd.static(n_dofs_per_lane)
    x = qd.Vector.zero(gs.qd_float, N_DOFS_PER_LANE)
    for c in qd.static(range(N_DOFS_PER_LANE)):
        j = c * BLOCK_DIM + tid
        if j < n_dofs:
            val = sh.grad[j]
            if qd.static(rigid_config.enable_jacobi_equilibration):
                val = val * sh.jacobi[j]
            x[c] = val

    # Forward substitution L y = b (column-oriented, stride-1 along column k of sh.L)
    for k in range(n_dofs):
        col_k = _func_smem_col_base(k, n_dofs)
        k_owner = k // BLOCK_DIM
        x_owner = x[0]
        for c in qd.static(range(1, N_DOFS_PER_LANE)):
            if c == k_owner:
                x_owner = x[c]
        y_k = su.qd_block_shuffle(x_owner, k - k_owner * BLOCK_DIM) / sh.L[col_k]
        for c in qd.static(range(N_DOFS_PER_LANE)):
            j = c * BLOCK_DIM + tid
            if j == k:
                x[c] = y_k
            elif j > k and j < n_dofs:
                x[c] = x[c] - sh.L[col_k + (j - k)] * y_k

    # Backward substitution L^T x = y (row-oriented along column k of sh.L)
    for k_rev in range(n_dofs):
        k = n_dofs - 1 - k_rev
        col_k = _func_smem_col_base(k, n_dofs)
        dot = gs.qd_float(0.0)
        for c in qd.static(range(N_DOFS_PER_LANE)):
            j = c * BLOCK_DIM + tid
            if j > k and j < n_dofs:
                dot = dot + sh.L[col_k + (j - k)] * x[c]
        dot = su.qd_block_sum(dot)
        k_owner = k // BLOCK_DIM
        y_owner = x[0]
        for c in qd.static(range(1, N_DOFS_PER_LANE)):
            if c == k_owner:
                y_owner = x[c]
        x_k = (su.qd_block_shuffle(y_owner, k - k_owner * BLOCK_DIM) - dot) / sh.L[col_k]
        for c in qd.static(range(N_DOFS_PER_LANE)):
            if c * BLOCK_DIM + tid == k:
                x[c] = x_k

    for c in qd.static(range(N_DOFS_PER_LANE)):
        j = c * BLOCK_DIM + tid
        if j < n_dofs:
            val = x[c]
            if qd.static(rigid_config.enable_jacobi_equilibration):
                val = val * sh.jacobi[j]
            sh.tmp[j] = val
    qd.simt.block.sync()


@qd.func
def _func_smem_mv_jv(
    i_b: int,
    tid: int,
    n_dofs: int,
    n_rows: int,
    sh: qd.template(),
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
):
    """Compute sh.tmp = M @ sh.search and constraint_state.jv = J @ sh.search."""
    BLOCK_DIM = qd.static(32)
    i_d = tid
    while i_d < n_dofs:
        mv = gs.qd_float(0.0)
        for j_d in range(rigid_info.dofs_mass_block_start[i_d], rigid_info.dofs_mass_block_end[i_d]):
            mv = mv + rigid_info.mass_mat[i_d, j_d, i_b] * sh.search[j_d]
        sh.tmp[i_d] = mv
        i_d = i_d + BLOCK_DIM

    for i_chunk_ in range((n_rows + BLOCK_DIM - 1) // BLOCK_DIM):
        i_row = i_chunk_ * BLOCK_DIM + tid
        if i_row < n_rows:
            dot = gs.qd_float(0.0)
            for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                dot = dot + constraint_state.jac[i_row, i_d, i_b] * sh.search[i_d]
            constraint_state.jv[i_row, i_b] = dot
    qd.simt.block.sync()


@qd.func
def _func_smem_linesearch(
    i_b: int,
    tid: int,
    n_dofs: int,
    ne: int,
    nef: int,
    n_rows: int,
    inertia: float,
    sh: qd.template(),
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Single-island cooperative linesearch reading DOF vectors from SMEM (sh.tmp holds mv = M @ search)."""
    BLOCK_DIM = qd.static(32)
    sums_dofs = linesearch.func_dof_pt0_terms_zero()
    i_d = tid
    while i_d < n_dofs:
        p = sh.search[i_d]
        sums_dofs.search_sq = sums_dofs.search_sq + p * p
        sums_dofs.grad_sq = sums_dofs.grad_sq + sh.grad[i_d] * sh.grad[i_d]
        sums_dofs.linear = sums_dofs.linear + p * sh.Ma[i_d] - p * sh.qf_smooth[i_d]
        sums_dofs.quad = sums_dofs.quad + gs.qd_float(0.5) * p * sh.tmp[i_d]
        i_d = i_d + BLOCK_DIM
    sums_rows, kink0 = linesearch.func_row_pt0_sums_by_class_per_env(
        i_b, tid, BLOCK_DIM, ne, nef, nef, n_rows, constraint_state, rigid_config
    )
    for k in qd.static(("search_sq", "grad_sq", "linear", "quad")):
        sums_dofs[k] = su.qd_block_sum(sums_dofs[k])
    for k in qd.static(("eq_linear", "eq_quad", "linear", "quad")):
        sums_rows[k] = su.qd_block_sum(sums_rows[k])

    ls = linesearch.func_ls_state_empty()
    linesearch.func_ls_state_init(ls, sums_dofs, sums_rows, inertia, kink0, rigid_info, rigid_config)
    while ls.phase < 3:
        sums_alphas, kinks = linesearch.func_row_alpha_sums_by_class_per_env(
            i_b, tid, BLOCK_DIM, ls.n_alphas, ne, nef, nef, n_rows, ls.alphas, constraint_state, rigid_config
        )
        for k in qd.static(sums_alphas.keys):
            for i in qd.static(range(3)):
                if i < ls.n_alphas:
                    sums_alphas[k][i] = su.qd_block_sum(sums_alphas[k][i])
        linesearch.func_ls_state_advance(ls, sums_alphas, kinks, rigid_info)
    return ls.alpha_accepted, ls.improvement


@qd.func
def _func_smem_update_forces_and_flips(
    i_b: int,
    tid: int,
    ne: int,
    nef: int,
    n_rows: int,
    sh: qd.template(),
    constraint_state: ConstraintState,
    max_rank1: qd.template(),
):
    """Update is_active and efc_force across all rows, compacting flipped row indices into sh.flips."""
    BLOCK_DIM = qd.static(32)
    n_flipped = 0
    for i_chunk_ in range((n_rows + BLOCK_DIM - 1) // BLOCK_DIM):
        i_row = i_chunk_ * BLOCK_DIM + tid
        is_flipped = 0
        if i_row < n_rows:
            was_active = constraint_state.is_active[i_row, i_b] != 0
            Jaref = constraint_state.Jaref[i_row, i_b]
            new_active = gs.qd_bool(True)
            floss_force = gs.qd_float(0.0)
            if ne <= i_row and i_row < nef:
                floss = constraint_state.efc_frictionloss[i_row, i_b]
                bound = constraint_state.diag[i_row, i_b] * floss
                is_neg = Jaref <= -bound
                is_pos = Jaref >= bound
                new_active = not (is_neg or is_pos)
                floss_force = is_neg * floss + is_pos * -floss
            elif nef <= i_row:
                new_active = Jaref < 0.0
            constraint_state.is_active[i_row, i_b] = new_active
            constraint_state.efc_force[i_row, i_b] = floss_force + qd.select(
                new_active, -Jaref * constraint_state.efc_D[i_row, i_b], gs.qd_float(0.0)
            )
            if qd.cast(new_active, gs.qd_int) != qd.cast(was_active, gs.qd_int):
                is_flipped = 1
        n_incl, n_chunk = su.qd_block_scan(is_flipped)
        if is_flipped != 0:
            slot = n_flipped + n_incl - 1
            if slot < qd.static(max_rank1):
                sh.flips[slot] = i_row
        n_flipped = n_flipped + n_chunk
    qd.simt.block.sync()
    return n_flipped


@qd.kernel(fastcache=True)
def kernel_solve_smem_fused(
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    max_dofs: qd.template(),
):
    """Single-launch SMEM-resident forward Newton solver for single-island scenes with n_dofs <= 112.

    One 32-lane warp block owns one environment end-to-end (init, linesearch, active-set update, incremental rank-1 or
    direct Cholesky factorization, triangular solve, and per-environment early exit), keeping the packed lower triangle
    of L and all DOF vectors resident in shared memory and eliminating global nt_H round-trips and cross-iteration
    kernel launch synchronization.
    """
    BLOCK_DIM = qd.static(32)
    N_CAP = qd.static(int(max_dofs))
    N_TRI = qd.static(int(max_dofs * (max_dofs + 1) // 2))
    N_DOFS_PER_LANE = qd.static((N_CAP + BLOCK_DIM - 1) // BLOCK_DIM)
    MAX_RANK1 = qd.static(6)

    B = constraint_state.grad.shape[1]
    n_dofs = constraint_state.qacc.shape[0]

    qd.loop_config(name="solve_smem_fused", block_dim=BLOCK_DIM)
    for i_b, tid in qd.ndrange(B, BLOCK_DIM):
        sh = qd.Struct(
            L=qd.simt.block.SharedArray((N_TRI,), gs.qd_float),
            qacc=qd.simt.block.SharedArray((N_CAP,), gs.qd_float),
            Ma=qd.simt.block.SharedArray((N_CAP,), gs.qd_float),
            grad=qd.simt.block.SharedArray((N_CAP,), gs.qd_float),
            search=qd.simt.block.SharedArray((N_CAP,), gs.qd_float),
            qf_smooth=qd.simt.block.SharedArray((N_CAP,), gs.qd_float),
            qfrc=qd.simt.block.SharedArray((N_CAP,), gs.qd_float),
            tmp=qd.simt.block.SharedArray((N_CAP,), gs.qd_float),
            jacobi=qd.simt.block.SharedArray(
                (qd.static(N_CAP if rigid_config.enable_jacobi_equilibration else 1),), gs.qd_float
            ),
            flips=qd.simt.block.SharedArray((MAX_RANK1,), gs.qd_int),
            act_rows=qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_int),
        )

        n_rows = constraint_state.n_rows[i_b]
        if n_rows == 0:
            if tid == 0:
                constraint_state.is_improved[i_b] = False
                constraint_state.island.is_improved[0, i_b] = False
                constraint_state.island.row_slices.start[0, i_b] = 0
                constraint_state.island.row_slices.n_items[0, i_b] = 0
                constraint_state.island.row_slices.next_idx[0, i_b] = 0
                constraint_state.island.is_factor_shifted[0, i_b] = False
                if i_b == 0:
                    constraint_state.n_solver_iters[()] = 0
            i_d = tid
            while i_d < n_dofs:
                constraint_state.qacc[i_d, i_b] = dyn_state.dofs.acc_smooth[i_d, i_b]
                constraint_state.qfrc_constraint[i_d, i_b] = gs.qd_float(0.0)
                i_d = i_d + BLOCK_DIM
        else:
            EPS = rigid_info.EPS[None]
            ne = constraint_state.n_rows_equality[i_b]
            nef = ne + constraint_state.n_rows_frictionloss[i_b]
            inertia = island_state.inertia[0, i_b]

            # --- Phase 1: Init (replaces kernel_solve_init) ---
            if tid == 0:
                constraint_state.island.row_slices.start[0, i_b] = 0
                constraint_state.island.row_slices.n_items[0, i_b] = n_rows
                constraint_state.island.row_slices.next_idx[0, i_b] = n_rows
            i_row = tid
            while i_row < n_rows:
                constraint_state.island.rows_idx[i_row, i_b] = i_row
                constraint_state.island.rows_island_idx[i_row, i_b] = 0
                i_row = i_row + BLOCK_DIM

            i_d = tid
            while i_d < n_dofs:
                sh.qf_smooth[i_d] = dyn_state.dofs.qf_smooth[i_d, i_b]
                i_d = i_d + BLOCK_DIM

            if qd.static(rigid_config.enable_mujoco_compatibility):
                # Evaluate acc_smooth, then qacc_ws, keeping whichever has lower initial cost.
                i_d = tid
                while i_d < n_dofs:
                    sh.qacc[i_d] = dyn_state.dofs.acc_smooth[i_d, i_b]
                    i_d = i_d + BLOCK_DIM
                qd.simt.block.sync()
                _func_smem_matvec_M(i_b, tid, n_dofs, sh.qacc, sh.Ma, rigid_info)
                cost_smooth = _func_smem_jaref_and_init_forces(
                    i_b, tid, n_dofs, ne, nef, n_rows, sh.qacc, constraint_state, compute_cost=True
                )

                i_d = tid
                while i_d < n_dofs:
                    sh.search[i_d] = constraint_state.qacc_ws[i_d, i_b]
                    i_d = i_d + BLOCK_DIM
                qd.simt.block.sync()
                _func_smem_matvec_M(i_b, tid, n_dofs, sh.search, sh.tmp, rigid_info)
                cost_ws_rows = _func_smem_jaref_and_init_forces(
                    i_b, tid, n_dofs, ne, nef, n_rows, sh.search, constraint_state, compute_cost=True
                )
                cost_ws_gauss = gs.qd_float(0.0)
                i_d = tid
                while i_d < n_dofs:
                    cost_ws_gauss = cost_ws_gauss + gs.qd_float(0.5) * (sh.tmp[i_d] - sh.qf_smooth[i_d]) * (
                        sh.search[i_d] - sh.qacc[i_d]
                    )
                    i_d = i_d + BLOCK_DIM
                cost_ws = su.qd_block_sum(cost_ws_gauss) + cost_ws_rows
                if tid == 0:
                    constraint_state.cost[i_b] = cost_smooth
                    constraint_state.cost_ws[i_b] = cost_ws
                if cost_ws < cost_smooth:
                    i_d = tid
                    while i_d < n_dofs:
                        sh.qacc[i_d] = sh.search[i_d]
                        sh.Ma[i_d] = sh.tmp[i_d]
                        i_d = i_d + BLOCK_DIM
                    qd.simt.block.sync()
                else:
                    _ = _func_smem_jaref_and_init_forces(
                        i_b, tid, n_dofs, ne, nef, n_rows, sh.qacc, constraint_state, compute_cost=False
                    )
            else:
                use_ws = constraint_state.is_warmstart[i_b] != 0
                i_d = tid
                while i_d < n_dofs:
                    sh.qacc[i_d] = constraint_state.qacc_ws[i_d, i_b] if use_ws else dyn_state.dofs.acc_smooth[i_d, i_b]
                    i_d = i_d + BLOCK_DIM
                qd.simt.block.sync()
                _func_smem_matvec_M(i_b, tid, n_dofs, sh.qacc, sh.Ma, rigid_info)
                _ = _func_smem_jaref_and_init_forces(
                    i_b, tid, n_dofs, ne, nef, n_rows, sh.qacc, constraint_state, compute_cost=False
                )

            _func_smem_qfrc_and_grad(i_b, tid, n_dofs, n_rows, sh, constraint_state)
            is_factor_shifted = _func_smem_assemble_and_factor(
                i_b, tid, n_dofs, n_rows, EPS, sh, constraint_state, rigid_info, rigid_config
            )
            _func_smem_cholesky_solve(tid, n_dofs, sh, rigid_config, N_DOFS_PER_LANE)

            i_d = tid
            while i_d < n_dofs:
                sh.search[i_d] = -sh.tmp[i_d]
                i_d = i_d + BLOCK_DIM
            qd.simt.block.sync()

            is_improved = True
            if qd.static(not rigid_config.enable_mujoco_compatibility):
                cert_terms = linesearch.func_dof_exit_terms_zero()
                i_d = tid
                while i_d < n_dofs:
                    g_i = sh.grad[i_d]
                    cert_terms.grad_sq = cert_terms.grad_sq + g_i * g_i
                    cert_terms.descent = cert_terms.descent + g_i * sh.tmp[i_d]
                    i_d = i_d + BLOCK_DIM
                cert_terms.grad_sq = su.qd_block_sum(cert_terms.grad_sq)
                cert_terms.descent = su.qd_block_sum(cert_terms.descent)
                is_improved = not linesearch.func_certify_decision(cert_terms, inertia, rigid_info, rigid_config)

            # --- Phase 2: Newton Iteration Loop (per-environment early exit) ---
            iters_run = 0
            ls_improvement_last = gs.qd_float(0.0)
            has_ls_improvement = False
            for i_iter in range(rigid_info.iterations[None]):
                if not is_improved:
                    break
                iters_run = i_iter + 1

                _func_smem_mv_jv(i_b, tid, n_dofs, n_rows, sh, constraint_state, rigid_info)
                alpha, improvement = _func_smem_linesearch(
                    i_b, tid, n_dofs, ne, nef, n_rows, inertia, sh, constraint_state, rigid_info, rigid_config
                )
                ls_improvement_last = improvement
                has_ls_improvement = True

                if qd.abs(alpha) < EPS:
                    # Restore Mgrad = -search in sh.tmp before exiting (sh.tmp currently holds mv).
                    i_d = tid
                    while i_d < n_dofs:
                        sh.tmp[i_d] = -sh.search[i_d]
                        i_d = i_d + BLOCK_DIM
                    qd.simt.block.sync()
                    is_improved = False
                    break

                i_d = tid
                while i_d < n_dofs:
                    sh.qacc[i_d] = sh.qacc[i_d] + sh.search[i_d] * alpha
                    sh.Ma[i_d] = sh.Ma[i_d] + sh.tmp[i_d] * alpha
                    i_d = i_d + BLOCK_DIM
                i_row = tid
                while i_row < n_rows:
                    constraint_state.Jaref[i_row, i_b] = (
                        constraint_state.Jaref[i_row, i_b] + constraint_state.jv[i_row, i_b] * alpha
                    )
                    i_row = i_row + BLOCK_DIM
                qd.simt.block.sync()

                n_flipped = _func_smem_update_forces_and_flips(
                    i_b, tid, ne, nef, n_rows, sh, constraint_state, MAX_RANK1
                )
                _func_smem_qfrc_and_grad(i_b, tid, n_dofs, n_rows, sh, constraint_state)

                if n_flipped > 0:
                    need_rebuild = (n_flipped > MAX_RANK1) or is_factor_shifted
                    if not need_rebuild:
                        for i_f in range(n_flipped):
                            i_row_f = sh.flips[i_f]
                            sign_f = (
                                gs.qd_float(1.0) if constraint_state.is_active[i_row_f, i_b] != 0 else gs.qd_float(-1.0)
                            )
                            if _func_smem_rank1_update(
                                i_b, tid, n_dofs, i_row_f, sign_f, EPS, sh, constraint_state, rigid_config
                            ):
                                need_rebuild = True
                                break
                    if need_rebuild:
                        is_factor_shifted = _func_smem_assemble_and_factor(
                            i_b, tid, n_dofs, n_rows, EPS, sh, constraint_state, rigid_info, rigid_config
                        )

                _func_smem_cholesky_solve(tid, n_dofs, sh, rigid_config, N_DOFS_PER_LANE)

                exit_terms = linesearch.func_dof_exit_terms_zero()
                i_d = tid
                while i_d < n_dofs:
                    g_i = sh.grad[i_d]
                    exit_terms.grad_sq = exit_terms.grad_sq + g_i * g_i
                    exit_terms.descent = exit_terms.descent + g_i * sh.tmp[i_d]
                    i_d = i_d + BLOCK_DIM
                exit_terms.grad_sq = su.qd_block_sum(exit_terms.grad_sq)
                exit_terms.descent = su.qd_block_sum(exit_terms.descent)
                is_improved, _cg_beta = linesearch.func_exit_decision(
                    exit_terms, improvement, inertia, rigid_info, rigid_config
                )
                if is_improved:
                    i_d = tid
                    while i_d < n_dofs:
                        sh.search[i_d] = -sh.tmp[i_d]
                        i_d = i_d + BLOCK_DIM
                    qd.simt.block.sync()

            # --- Phase 3: Writeback (once at convergence) ---
            i_d = tid
            while i_d < n_dofs:
                constraint_state.qacc[i_d, i_b] = sh.qacc[i_d]
                constraint_state.Ma[i_d, i_b] = sh.Ma[i_d]
                constraint_state.grad[i_d, i_b] = sh.grad[i_d]
                constraint_state.Mgrad[i_d, i_b] = sh.tmp[i_d]
                constraint_state.search[i_d, i_b] = sh.search[i_d]
                constraint_state.qfrc_constraint[i_d, i_b] = sh.qfrc[i_d]
                if qd.static(rigid_config.enable_jacobi_equilibration):
                    constraint_state.nt_jacobi[i_d, i_b] = sh.jacobi[i_d]
                i_d = i_d + BLOCK_DIM
            if tid == 0:
                constraint_state.is_improved[i_b] = is_improved
                constraint_state.island.is_improved[0, i_b] = is_improved
                constraint_state.island.is_factor_shifted[0, i_b] = is_factor_shifted
                if has_ls_improvement:
                    constraint_state.island.ls_improvement[0, i_b] = ls_improvement_last
                if i_b == 0:
                    constraint_state.n_solver_iters[()] = iters_run


# ============================================== Solve body dispatch ================================================


@qd.kernel(graph=True, fastcache=True)
def _kernel_solve_graph(
    n_iters_left: qd.types.ndarray(qd.i32, ndim=0),
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    is_tiled_newton = qd.static(
        rigid_config.solver_type == gs.constraint_solver.Newton and not rigid_config.has_per_env_solve_seed
    )
    while qd.graph.do_while(n_iters_left):
        _func_solve_iter_pre(
            n_iters_left,
            dyn_state,
            island_state,
            constraint_state,
            dyn_info,
            rigid_info,
            rigid_config,
            is_tiled_newton=is_tiled_newton,
            skip_above_cap=False,
        )
        _func_solve_iter_post(
            n_iters_left,
            dyn_state,
            island_state,
            constraint_state,
            dyn_info,
            rigid_info,
            rigid_config,
            is_tiled_newton=is_tiled_newton,
        )


@solver.solve_body.register(
    is_compatible=lambda *args, **kwargs: solver._get_config(*args, **kwargs).prefer_decomposed_solver != 0
)
def solve_decomposed(dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config, _n_iterations):
    """
    GPU graph accelerated solver loop with parallel grid-search linesearch and GPU-side iteration via graph.do_while.

    On CUDA SM 9.0+ (Hopper), the entire iteration loop runs on the GPU with no host involvement. On older CUDA GPUs,
    falls back to a host-side do-while loop that still benefits from CUDA graph kernel launch batching. On other GPUs,
    falls back to a host-side C++-side loop, that still reduces python launch overhead.

    Early exits when every environment has converged (no is_improved[i_b] is True).

    The per-iteration factor/solve runs per island over the (env, island) work-list, an unpartitioned env being a
    single island spanning every dof, except where the solve is seeded one env per thread (see has_per_env_solve_seed
    in rigid/data.py): the seed and every factor then run one env per thread.
    """
    smem_cap = _smem_fused_dofs_cap(constraint_state, rigid_config)
    if smem_cap is not None:
        kernel_solve_smem_fused(
            dyn_state,
            island_state,
            constraint_state,
            rigid_info,
            rigid_config,
            smem_cap,
        )
        return

    if rigid_config.enable_multiblock_island_factor:
        _kernel_solve_init_above_cap_graph(
            constraint_state.above_cap_step_left,
            dyn_state,
            island_state,
            constraint_state,
            dyn_info,
            rigid_info,
            rigid_config,
        )
        if _n_iterations <= 0:
            return
        _kernel_solve_above_cap_graph(
            constraint_state.n_iters_left,
            constraint_state.above_cap_step_left,
            dyn_state,
            island_state,
            constraint_state,
            dyn_info,
            rigid_info,
            rigid_config,
        )
        return

    # The graph maintains the assembled Hessian in nt_H, so the seed leaves it there (write_L=False).
    solver.kernel_solve_init(
        dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config, write_L=False
    )
    if _n_iterations <= 0:
        return
    _kernel_solve_graph(
        constraint_state.n_iters_left, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config
    )
