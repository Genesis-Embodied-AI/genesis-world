import quadrants as qd

import genesis as gs
import genesis.utils.simt as su
from genesis.engine.solvers.rigid.abd.misc import func_linear_to_lower_tri, func_list_item, func_list_range_start
from genesis.engine.solvers.rigid.data import DynInfo, DynState, IslandState, RigidInfo
from genesis.utils.data import eoa

from . import linesearch, solver
from .data import ConstraintState
from .island import func_is_tree_island, func_read_factor_worklist, island_tile_caps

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

    The cooperative kernels update the rows in the line search instead, see _func_update_constraint_forces_coop.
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
def _func_update_constraint_forces_coop(
    i_b: int,
    tid: int,
    i_row_start: int,
    n_rows: int,
    i_row_range_start: int,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    """Compute the active flags and efc_force of the rows of one env or one island that moved, by the lanes of its warp.

    The lanes stride over a slice of the row list (see func_list_item). They wait for the step applied to every row
    first, and under the elliptic cone the previous active flags are all captured before any is recomputed (see
    'was_active' in _func_update_constraint_forces).
    """
    BLOCK_DIM = qd.static(32)
    su.qd_warp_sync(rigid_config.backend)
    if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton and rigid_config.enable_elliptic_friction):
        for i_chunk_ in range((n_rows + BLOCK_DIM - 1) // BLOCK_DIM):
            i_row_ = i_chunk_ * BLOCK_DIM + tid
            if i_row_ < n_rows:
                i_row = func_list_item(constraint_state.island.rows_idx, i_row_, i_row_start, i_row_range_start, i_b)
                constraint_state.was_active[i_row, i_b] = constraint_state.is_active[i_row, i_b]
        su.qd_warp_sync(rigid_config.backend)
    for i_chunk_ in range((n_rows + BLOCK_DIM - 1) // BLOCK_DIM):
        i_row_ = i_chunk_ * BLOCK_DIM + tid
        if i_row_ < n_rows:
            i_row = func_list_item(constraint_state.island.rows_idx, i_row_, i_row_start, i_row_range_start, i_b)
            _func_update_moving_constraint_forces_per_row(i_row, i_b, island_state, constraint_state, rigid_config)


@qd.func
def _func_update_qfrc_constraint_per_dof(
    i_d: int,
    i_island: int,
    i_b: int,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    update_gradient: qd.template(),
):
    """Compute qfrc_constraint = J^T @ efc_force of one dof, and under update_gradient its gradient from it.

    A dof only couples to rows of its own island, so the sum runs over those (rows_idx) rather than every row of the
    env. The row order is fixed within a step, so the sum stays deterministic.
    """
    # The one island of a single-island scene holds every row of the env in order, read by index
    i_row_start = 0
    n_rows = constraint_state.n_rows[i_b]
    if qd.static(not rigid_config.is_single_island):
        i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
        n_rows = constraint_state.island.row_slices.n_items[i_island, i_b]
    qfrc = gs.qd_float(0.0)
    for i_row_ in range(n_rows):
        i_row = i_row_start + i_row_
        if qd.static(not rigid_config.is_single_island):
            i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
        qfrc = qfrc + constraint_state.jac[i_row, i_d, i_b] * constraint_state.efc_force[i_row, i_b]
    constraint_state.qfrc_constraint[i_d, i_b] = qfrc
    if qd.static(update_gradient):
        constraint_state.grad[i_d, i_b] = constraint_state.Ma[i_d, i_b] - dyn_state.dofs.qf_smooth[i_d, i_b] - qfrc


@qd.func
def _func_update_qfrc_constraint(
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    update_gradient: qd.template(),
):
    """Compute the constraint force of every dof that moved with one thread per (dof, env).

    See _func_update_qfrc_constraint_per_dof. A dof of an island standing still keeps its value, see
    func_update_constraint_per_env. Under ``enable_cooperative_constraint_kernels`` the outer ndrange is swapped so
    adjacent lanes vary i_d: the qfrc_constraint write coalesces under the flipped DOF-vec layout.
    """
    qd.loop_config(name="update_constraint_qfrc", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_d, i_b in qd.ndrange(
        *constraint_state.qfrc_constraint.shape,
        axes=qd.static((1, 0) if rigid_config.enable_cooperative_constraint_kernels else None),
    ):
        if constraint_state.n_rows[i_b] > 0 and constraint_state.is_improved[i_b]:
            i_island = 0
            if qd.static(not rigid_config.is_single_island):
                i_island = island_state.dofs_island_idx[i_d, i_b]
            if constraint_state.island.is_improved[i_island, i_b]:
                _func_update_qfrc_constraint_per_dof(
                    i_d, i_island, i_b, dyn_state, constraint_state, rigid_config, update_gradient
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
                    i_b, island_state, constraint_state, rigid_info, rigid_config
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
    errno: qd.Tensor,
):
    """Steps 1 to 4: the lockstep line search of every island of an env and the step applied, by the lanes of the env's
    warp (see linesearch.py).

    A single-island scene runs the search of its one island by the lanes with the state in registers
    (func_search_island). Without the cooperative kernels (a GPU where they are disabled, the arm pinned
    regardless) lane 0 runs the serial sweeps.

    Under the cooperative kernels the lanes of an env that moved then update the active flag and the force of its rows
    (_func_update_constraint_forces_coop), while its rows are still in cache.

    The first lane opens the iteration of the graph loop: it counts the iteration and ends the loop, which the search
    direction of any env that iterates on resumes (see _func_islands_update_search_direction).
    """
    N_LANES = qd.static(32)
    B = constraint_state.grad.shape[1]
    # The warps of a block take an env each when the lanes of an env share registers and global memory alone, which lets
    # more envs run at once than the few blocks a core holds.
    N_WARPS = qd.static(
        2 if rigid_config.enable_cooperative_constraint_kernels and rigid_config.is_single_island else 1
    )
    if qd.static(rigid_config.enable_cooperative_constraint_kernels and rigid_config.enable_tree_hessian):
        # The acceleration sweep is serial within an island. Group the same island across environments in
        # one warp before the lanes of each environment share the line search.
        qd.loop_config(name="search_link_acc", block_dim=32)
        for i_island, i_b in qd.ndrange(*constraint_state.island.is_improved.shape):
            if i_island < island_state.n_islands[i_b] and constraint_state.is_improved[i_b]:
                if constraint_state.n_rows[i_b] > 0 and constraint_state.island.is_improved[i_island, i_b]:
                    solver.func_update_island_acc(
                        i_island, i_b, constraint_state.search, dyn_state, island_state, rigid_info
                    )
    qd.loop_config(name="islands_linesearch", block_dim=N_LANES * N_WARPS)
    for i_env_block, tid in qd.ndrange((B + N_WARPS - 1) // N_WARPS, N_LANES * N_WARPS):
        i_b = i_env_block * N_WARPS + tid // N_LANES
        i_lane = tid % N_LANES
        if i_b == 0 and i_lane == 0:
            # The blocks of the dense islands may have counted further (see _func_solve_dense_island)
            n_iters_left_next = n_iters_left[()] - 1
            n_iters = rigid_info.iterations[None] - n_iters_left_next
            constraint_state.n_solver_iters[()] = qd.max(constraint_state.n_solver_iters[()], n_iters)
            constraint_state.n_iters_left_next[()] = n_iters_left_next
            n_iters_left[()] = 0
        is_iterating = False
        if i_b < B:
            is_iterating = constraint_state.n_rows[i_b] > 0 and constraint_state.is_improved[i_b]
        if qd.static(rigid_config.enable_cooperative_constraint_kernels):
            if is_iterating:
                # The islands of the env may all have converged in their blocks since its last line search
                n_islands = island_state.n_islands[i_b]
                has_moving_island = False
                for i_chunk_ in range((n_islands + N_LANES - 1) // N_LANES):
                    i_island = i_chunk_ * N_LANES + i_lane
                    if i_island < n_islands:
                        if constraint_state.island.is_improved[i_island, i_b]:
                            has_moving_island = True
                is_iterating = su.qd_block_any(has_moving_island)
                if not is_iterating and i_lane == 0:
                    constraint_state.is_improved[i_b] = False
        if is_iterating:
            if qd.static(rigid_config.enable_cooperative_constraint_kernels and rigid_config.is_single_island):
                linesearch.func_mv_jv_coop(i_b, i_lane, 0, 1, island_state, constraint_state, rigid_info, rigid_config)
                is_moved = linesearch.func_search_island(
                    0,
                    i_b,
                    i_lane,
                    N_LANES,
                    dyn_state,
                    island_state,
                    constraint_state,
                    dyn_info,
                    rigid_info,
                    rigid_config,
                    is_coop=True,
                    errno=errno,
                )
                if i_lane == 0:
                    constraint_state.is_improved[i_b] = is_moved
                if is_moved:
                    _func_update_constraint_forces_coop(
                        i_b,
                        i_lane,
                        0,
                        constraint_state.n_rows[i_b],
                        0,
                        island_state,
                        constraint_state,
                        rigid_config,
                    )
            elif qd.static(rigid_config.enable_cooperative_constraint_kernels):
                is_moved = linesearch.func_linesearch_islands_coop_per_env(
                    i_b, i_lane, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config, errno
                )
                if i_lane == 0:
                    constraint_state.is_improved[i_b] = is_moved
                if is_moved:
                    _func_update_constraint_forces_coop(
                        i_b,
                        i_lane,
                        0,
                        constraint_state.n_rows[i_b],
                        0,
                        island_state,
                        constraint_state,
                        rigid_config,
                    )
            else:
                if i_lane == 0:
                    constraint_state.is_improved[i_b] = linesearch.func_linesearch_islands_serial_per_env(
                        i_b, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config, errno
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
    N_LANES = qd.static(32)
    B = constraint_state.grad.shape[1]
    # Several envs per block, see _func_islands_linesearch_and_apply
    N_WARPS = qd.static(
        2 if rigid_config.enable_cooperative_constraint_kernels and rigid_config.is_single_island else 1
    )
    qd.loop_config(name="islands_update_search_direction", block_dim=N_LANES * N_WARPS)
    for i_env_block, tid in qd.ndrange((B + N_WARPS - 1) // N_WARPS, N_LANES * N_WARPS):
        i_b = i_env_block * N_WARPS + tid // N_LANES
        i_lane = tid % N_LANES
        if i_b < B and constraint_state.n_rows[i_b] > 0 and constraint_state.is_improved[i_b]:
            if qd.static(rigid_config.enable_cooperative_constraint_kernels and rigid_config.is_single_island):
                is_improved = linesearch.func_exit_island(
                    0,
                    i_b,
                    i_lane,
                    island_state,
                    constraint_state,
                    rigid_info,
                    rigid_config,
                    n_lanes=N_LANES,
                    certify=False,
                )
                if i_lane == 0:
                    constraint_state.is_improved[i_b] = is_improved
                    if is_improved:
                        n_iters_left[()] = constraint_state.n_iters_left_next[()]
            elif qd.static(rigid_config.enable_cooperative_constraint_kernels):
                is_improved = linesearch.func_exit_islands_coop_per_env(
                    i_b, i_lane, island_state, constraint_state, rigid_info, rigid_config, certify=False
                )
                if i_lane == 0:
                    constraint_state.is_improved[i_b] = is_improved
                    if is_improved:
                        n_iters_left[()] = constraint_state.n_iters_left_next[()]
            else:
                if i_lane == 0:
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
                    su.qd_tile_cholesky(L_kk, n_k, eps=0.0, tile_dim=TILE_DIM)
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
    island_state: IslandState,
    constraint_state: ConstraintState,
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
                        i_b, i_island, island_state, constraint_state, rigid_info, rigid_config, start_shifted=True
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
def _func_factor_dense_island(
    i_island: int,
    i_b: int,
    tid: int,
    diag_shift: float,
    sh_L: qd.template(),
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    tile_size: qd.template(),
    max_dofs: qd.template(),
) -> bool:
    """Factor the Hessian of one island and solve its Newton direction, by the lanes of its block.

    See func_factor_solve_tiled_per_island for diag_shift and the return value. The lanes enter and leave in sync.
    """
    TILE_DIM = qd.static(tile_size)
    CONE_DIM = qd.static(rigid_config.rows_per_contact)
    solver.func_stage_hessian_per_island(
        i_b,
        i_island,
        tid,
        sh_L,
        island_state,
        constraint_state,
        rigid_config,
        qd.simt.Tile32x32 if qd.static(TILE_DIM == 32) else qd.simt.Tile16x16,
        TILE_DIM,
        max_dofs,
    )
    # The shared tile alone takes the coupled blocks of the cones, which change with every step
    if qd.static(rigid_config.enable_elliptic_friction):
        nef = constraint_state.n_rows_equality[i_b] + constraint_state.n_rows_frictionloss[i_b]
        i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
        for i_row_ in range(constraint_state.island.row_slices.n_items[i_island, i_b]):
            i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
            i_row_cone = i_row - nef
            if 0 <= i_row_cone and i_row_cone < constraint_state.n_rows_cone[i_b] and i_row_cone % CONE_DIM == 0:
                solver.func_add_cone_hessian_block_coop_per_cone(
                    i_row,
                    i_b,
                    tid,
                    island_state,
                    constraint_state,
                    rigid_config,
                    block_dim=TILE_DIM,
                    is_removal=False,
                    scale_by_jacobi=rigid_config.enable_jacobi_equilibration,
                    sh_H=sh_L,
                    max_dofs=max_dofs,
                )
                qd.simt.block.sync()
    is_factored = solver.func_factor_solve_tiled_per_island(
        i_b,
        i_island,
        tid,
        diag_shift,
        sh_L,
        constraint_state.grad,
        constraint_state.Mgrad,
        island_state,
        constraint_state,
        rigid_info,
        rigid_config,
        qd.simt.Tile32x32 if qd.static(TILE_DIM == 32) else qd.simt.Tile16x16,
        TILE_DIM,
        max_dofs,
        write_L=False,
    )
    qd.simt.block.sync()
    return is_factored


@qd.func
def _func_solve_dense_island(
    i_island: int,
    i_b: int,
    tid: int,
    n_iters_left: qd.types.ndarray(qd.i32, ndim=0),
    sh_L: qd.template(),
    sh_hess: qd.template(),
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    max_dofs: qd.template(),
    row_tile: qd.template(),
    is_shared: bool,
    errno: qd.Tensor,
):
    """Run the Newton iterations of one island until it converges, by the lanes of its block.

    An island whose factor broke down in the current iteration (see _func_factor_dense_islands) finishes this iteration
    first, with a shifted factor, and stops there under is_shared, the loop of the graph running the next one. An island
    cut by the iteration limit stands still like a converged one.
    """
    BLOCK_DIM = qd.static(32)
    # See func_next_cholesky_shift
    MAX_SHIFTS = qd.static(11)
    EPS = rigid_info.EPS[None]
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    i_d_start = island_state.dof_slices.start[i_island, i_b]
    i_d_range_start = island_state.dof_range_start[i_island, i_b]
    n_rows = constraint_state.island.row_slices.n_items[i_island, i_b]
    i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
    i_row_range_start = func_list_range_start(constraint_state.island.rows_idx, i_row_start, i_row_start + n_rows, i_b)
    n_left = constraint_state.n_iters_left_next[()]
    is_factored = not constraint_state.island.is_factor_shifted[i_island, i_b]
    qd.simt.block.sync()
    is_iterating = True
    while is_iterating:
        if is_factored:
            n_left = n_left - 1
            if qd.static(rigid_config.enable_tree_hessian):
                if tid == 0:
                    solver.func_update_island_acc(
                        i_island, i_b, constraint_state.search, dyn_state, island_state, rigid_info
                    )
                qd.simt.block.sync()
            linesearch.func_mv_jv_coop(i_b, tid, i_island, 1, island_state, constraint_state, rigid_info, rigid_config)
            is_iterating = linesearch.func_search_island(
                i_island,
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
                errno=errno,
            )
            if is_iterating:
                _func_update_constraint_forces_coop(
                    i_b, tid, i_row_start, n_rows, i_row_range_start, island_state, constraint_state, rigid_config
                )
                qd.simt.block.sync()
                if qd.static(rigid_config.enable_tree_hessian):
                    if tid == 0:
                        solver.func_update_gradient_per_island(
                            i_island, i_b, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config
                        )
                else:
                    for i_chunk_ in range((n_dofs + BLOCK_DIM - 1) // BLOCK_DIM):
                        i_d_ = i_chunk_ * BLOCK_DIM + tid
                        if i_d_ < n_dofs:
                            i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                            _func_update_qfrc_constraint_per_dof(
                                i_d, i_island, i_b, dyn_state, constraint_state, rigid_config, update_gradient=True
                            )
                qd.simt.block.sync()
                is_iterating = linesearch.func_exit_island_before_factor(
                    i_island,
                    i_b,
                    tid,
                    island_state,
                    constraint_state,
                    rigid_info,
                    rigid_config,
                    n_lanes=BLOCK_DIM,
                )
            if is_iterating:
                solver.func_hessian_patch_block_per_island(
                    i_b, i_island, tid, sh_hess, island_state, constraint_state, rigid_config, BLOCK_DIM, row_tile
                )
                qd.simt.block.sync()
        if is_iterating:
            diag_shift = gs.qd_float(0.0)
            i_shift = 0
            if not is_factored:
                diag_shift = solver.func_next_cholesky_shift(diag_shift, n_dofs, EPS)
                i_shift = 1
            is_factored = False
            while not is_factored and i_shift <= MAX_SHIFTS:
                is_factored = _func_factor_dense_island(
                    i_island,
                    i_b,
                    tid,
                    diag_shift,
                    sh_L,
                    island_state,
                    constraint_state,
                    rigid_info,
                    rigid_config,
                    BLOCK_DIM,
                    max_dofs,
                )
                diag_shift = solver.func_next_cholesky_shift(diag_shift, n_dofs, EPS)
                i_shift = i_shift + 1
            is_iterating = is_factored
            if is_factored:
                is_iterating = linesearch.func_exit_island(
                    i_island,
                    i_b,
                    tid,
                    island_state,
                    constraint_state,
                    rigid_info,
                    rigid_config,
                    n_lanes=BLOCK_DIM,
                    certify=False,
                )
            qd.simt.block.sync()
            if is_shared and is_iterating:
                is_iterating = False
                if tid == 0:
                    n_iters_left[()] = n_left
            elif not is_iterating or n_left == 0:
                is_iterating = False
                if tid == 0:
                    constraint_state.island.is_improved[i_island, i_b] = False
    if tid == 0:
        qd.atomic_max(constraint_state.n_solver_iters[()], rigid_info.iterations[None] - n_left)


@qd.func
def _func_patch_dense_islands(
    island_state: IslandState, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Patch the Hessian of every dense island that iterates on with its flipped rows, one block each."""
    LAST_CAP = qd.static(rigid_config.island_tile_cap_last)
    # A patch has too little work per lane to pay for a wide block, and narrow ones let more islands run at once
    BLOCK_DIM = qd.static(64)
    ROW_TILE = qd.static(32)
    n_slots = (
        constraint_state.nt_H
        if qd.static(rigid_config.is_single_island)
        else constraint_state.island.factor_worklist_env_idx
    ).shape[0]
    qd.loop_config(name="patch_dense_islands", block_dim=BLOCK_DIM)
    for i_slot, tid in qd.ndrange(n_slots, BLOCK_DIM):
        sh_hess = qd.Struct(
            jac=qd.simt.block.SharedArray((ROW_TILE, LAST_CAP), gs.qd_float),
            rows_idx=qd.simt.block.SharedArray((ROW_TILE,), gs.qd_int),
            weights=qd.simt.block.SharedArray((ROW_TILE,), gs.qd_float),
            scan=qd.simt.block.SharedArray((BLOCK_DIM // 32,), gs.qd_int),
        )
        i_b, i_island, is_iterating = func_read_factor_worklist(
            i_slot, island_state, constraint_state, rigid_config, is_above_cap=False
        )
        if is_iterating:
            is_iterating = linesearch.func_exit_island_before_factor(
                i_island, i_b, tid, island_state, constraint_state, rigid_info, rigid_config, n_lanes=32
            )
        if is_iterating:
            solver.func_hessian_patch_block_per_island(
                i_b, i_island, tid, sh_hess, island_state, constraint_state, rigid_config, BLOCK_DIM, ROW_TILE
            )


@qd.func
def _func_factor_dense_islands(
    n_iters_left: qd.types.ndarray(qd.i32, ndim=0),
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    n_shared_iters: qd.template(),
):
    """Factor every dense island, solve its Newton direction and test its convergence, one launch per size class.

    An island whose factor breaks down goes on to its block with is_factor_shifted set, see _func_solve_dense_island.
    """
    TILE_CAPS = qd.static(island_tile_caps(rigid_config.island_tile_cap_first, rigid_config.island_tile_cap_last))
    N_CLASSES = qd.static(1 if rigid_config.is_single_island else len(TILE_CAPS))
    for i_class in qd.static(range(N_CLASSES)):
        MAX_DOFS = qd.static(TILE_CAPS[i_class - N_CLASSES])
        TILE_DIM = qd.static(solver.cholesky_tile_size_for(MAX_DOFS))
        max_islands_per_class = (
            constraint_state.nt_H
            if qd.static(rigid_config.is_single_island)
            else constraint_state.island.factor_worklist_env_idx
        ).shape[0] // N_CLASSES
        qd.loop_config(name="factor_dense_islands", block_dim=TILE_DIM)
        for i_work_, tid in qd.ndrange(max_islands_per_class, TILE_DIM):
            sh_L = qd.simt.block.SharedArray(
                qd.static(solver.cholesky_packed_tile_shape(MAX_DOFS, TILE_DIM)), gs.qd_float
            )
            i_slot = i_class * max_islands_per_class + i_work_
            i_b, i_island, is_iterating = func_read_factor_worklist(
                i_slot, island_state, constraint_state, rigid_config, is_above_cap=False
            )
            if is_iterating:
                if _func_factor_dense_island(
                    i_island,
                    i_b,
                    tid,
                    0.0,
                    sh_L,
                    island_state,
                    constraint_state,
                    rigid_info,
                    rigid_config,
                    TILE_DIM,
                    MAX_DOFS,
                ):
                    if linesearch.func_exit_island(
                        i_island,
                        i_b,
                        tid,
                        island_state,
                        constraint_state,
                        rigid_info,
                        rigid_config,
                        n_lanes=TILE_DIM,
                        certify=False,
                    ):
                        n_left = constraint_state.n_iters_left_next[()]
                        qd.simt.block.sync()
                        if tid == 0:
                            if n_left == 0:
                                constraint_state.island.is_improved[i_island, i_b] = False
                            elif rigid_info.iterations[None] - n_left < n_shared_iters:
                                n_iters_left[()] = n_left


@qd.func
def _func_solve_dense_islands(
    n_iters_left: qd.types.ndarray(qd.i32, ndim=0),
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    n_shared_iters: qd.template(),
    errno: qd.Tensor,
):
    """Run the rest of the Newton iterations of every dense island within the last tile cap, one block each.

    The first n_shared_iters iterations run in launches of a few steps each over every island instead. These hold less
    memory per island, so more islands run at once, and only the islands whose factor broke down take a block. Few
    islands iterate past them. An island leaves its block once it converges, so its cost follows its own size and
    iteration count instead of those of the slowest island of the batch.
    """
    MAX_DOFS = qd.static(rigid_config.island_tile_cap_last)
    BLOCK_DIM = qd.static(32)
    # The rows staged at once share the memory of a block with the factor, which nearly fills it on some GPUs
    ROW_TILE = qd.static(8)
    n_slots = (
        constraint_state.nt_H
        if qd.static(rigid_config.is_single_island)
        else constraint_state.island.factor_worklist_env_idx
    ).shape[0]
    # One launch takes every size class, since a body this large would be compiled again for each other launch
    qd.loop_config(name="solve_dense_islands", block_dim=BLOCK_DIM)
    for i_slot, tid in qd.ndrange(n_slots, BLOCK_DIM):
        sh_L = qd.simt.block.SharedArray(qd.static(solver.cholesky_packed_tile_shape(MAX_DOFS, 32)), gs.qd_float)
        sh_hess = qd.Struct(
            jac=qd.simt.block.SharedArray((ROW_TILE, MAX_DOFS), gs.qd_float),
            rows_idx=qd.simt.block.SharedArray((ROW_TILE,), gs.qd_int),
            weights=qd.simt.block.SharedArray((ROW_TILE,), gs.qd_float),
            scan=qd.simt.block.SharedArray((1,), gs.qd_int),
        )
        i_b, i_island, is_iterating = func_read_factor_worklist(
            i_slot, island_state, constraint_state, rigid_config, is_above_cap=False
        )
        is_shared = rigid_info.iterations[None] - constraint_state.n_iters_left_next[()] < n_shared_iters
        if is_iterating and is_shared:
            is_iterating = qd.cast(constraint_state.island.is_factor_shifted[i_island, i_b], qd.u1)
        if is_iterating:
            _func_solve_dense_island(
                i_island,
                i_b,
                tid,
                n_iters_left,
                sh_L,
                sh_hess,
                dyn_state,
                island_state,
                constraint_state,
                dyn_info,
                rigid_info,
                rigid_config,
                MAX_DOFS,
                ROW_TILE,
                is_shared,
                errno,
            )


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
    errno: qd.Tensor,
):
    # Every island's line search in lockstep, the step applied and the CG gradients saved per island
    _func_islands_linesearch_and_apply(
        n_iters_left, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config, errno
    )
    if qd.static(not rigid_config.enable_cooperative_constraint_kernels):
        _func_update_constraint_forces(island_state, constraint_state, rigid_config)
    # The tiled Newton factor below reads the gradient alone, so the thread of a dof forms it with its force
    if qd.static(not rigid_config.enable_tree_hessian):
        _func_update_qfrc_constraint(
            dyn_state, island_state, constraint_state, rigid_config, update_gradient=is_tiled_newton
        )
    elif qd.static(is_tiled_newton):
        solver.func_update_gradient_no_solve(
            dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config
        )
    if qd.static(is_tiled_newton and rigid_config.enable_tree_hessian):
        solver.func_solve_islands_trees(dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config)
    if qd.static(is_tiled_newton and rigid_config.has_island_above_tile_cap):
        # The factor of an island above the last cap consumes its block, cones included
        solver.func_island_hessian_assemble_above_cap(island_state, constraint_state, rigid_info, rigid_config)
        solver.func_wrap_cone_hessian(
            island_state, constraint_state, rigid_config, is_removal=False, above_cap_only=True, is_enabled=True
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
    errno: qd.Tensor,
):
    # Most islands iterate at first and few past that, see _func_solve_dense_islands
    N_SHARED_ITERS = qd.static(2)
    if qd.static(is_tiled_newton):
        if qd.static(
            not (rigid_config.enable_tree_hessian and rigid_config.coupled_dense_dofs_max == 0)
            and not (rigid_config.is_single_island and rigid_config.has_island_above_tile_cap)
        ):
            _func_patch_dense_islands(island_state, constraint_state, rigid_info, rigid_config)
            _func_factor_dense_islands(
                n_iters_left, island_state, constraint_state, rigid_info, rigid_config, N_SHARED_ITERS
            )
            _func_solve_dense_islands(
                n_iters_left,
                dyn_state,
                island_state,
                constraint_state,
                dyn_info,
                rigid_info,
                rigid_config,
                N_SHARED_ITERS,
                errno,
            )
    else:
        _func_update_gradient(dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config)
    # The dense islands test their convergence in their block, and testing it again leaves them unchanged
    if qd.static(not is_tiled_newton or rigid_config.enable_tree_hessian or rigid_config.has_island_above_tile_cap):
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
        _func_above_cap_trsv(island_state, constraint_state, rigid_info, rigid_config)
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
    errno: qd.Tensor,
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
            errno=errno,
        )
        _func_above_cap_init_cursor(above_cap_step_left, island_state, constraint_state, rigid_config)
        while qd.graph.do_while(above_cap_step_left):
            _func_above_cap_potrf(island_state, constraint_state, rigid_info, rigid_config)
            _func_above_cap_trsm(island_state, constraint_state, rigid_config)
            _func_above_cap_syrk(island_state, constraint_state, rigid_config)
            _func_above_cap_trsv(island_state, constraint_state, rigid_info, rigid_config)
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
            errno=errno,
        )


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
    errno: qd.Tensor,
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
            errno=errno,
        )
        if qd.static(is_tiled_newton and rigid_config.has_island_above_tile_cap):
            solver.func_factor_solve_above_cap_all(
                constraint_state.grad, constraint_state.Mgrad, island_state, constraint_state, rigid_info, rigid_config
            )
            solver.func_factor_solve_retry_all(
                constraint_state.grad,
                constraint_state.Mgrad,
                island_state,
                constraint_state,
                rigid_info,
                rigid_config,
                write_L=False,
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
            errno=errno,
        )


@solver.solve_body.register(
    is_compatible=lambda *args, **kwargs: solver._get_config(*args, **kwargs).prefer_decomposed_solver != 0
)
def solve_decomposed(
    dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config, _n_iterations, errno
):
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
    if (
        rigid_config.enable_multiblock_island_factor
        and constraint_state.nt_H.shape[1] > rigid_config.island_tile_cap_last
    ):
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
            errno,
        )
        return

    # The graph maintains the assembled Hessian in nt_H, so the seed leaves it there (write_L=False).
    solver.kernel_solve_init(
        dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config, write_L=False
    )
    if _n_iterations <= 0:
        return
    _kernel_solve_graph(
        constraint_state.n_iters_left,
        dyn_state,
        island_state,
        constraint_state,
        dyn_info,
        rigid_info,
        rigid_config,
        errno,
    )
