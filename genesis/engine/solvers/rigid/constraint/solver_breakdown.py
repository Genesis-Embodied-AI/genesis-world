import quadrants as qd

import genesis as gs
from genesis.engine.solvers.rigid.data import DynState, RigidInfo
from genesis.utils.data import eoa

from . import linesearch, solver
from .data import ConstraintState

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
    i_row: int, i_b: int, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Update the active flag and the force of one row of an iterating env, a row standing still keeping both."""
    if solver.func_is_row_moving(i_row, i_b, constraint_state, skip_settled_islands=True):
        _func_update_constraint_forces_per_row(i_row, i_b, constraint_state, rigid_config)
    elif qd.static(
        rigid_config.solver_type == gs.constraint_solver.Newton and not rigid_config.enable_elliptic_friction
    ):
        constraint_state.was_active[i_row, i_b] = constraint_state.is_active[i_row, i_b]


@qd.func
def _func_update_constraint_forces(constraint_state: ConstraintState, rigid_config: qd.template()):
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
            _func_update_moving_constraint_forces_per_row(i_row, i_b, constraint_state, rigid_config)


@qd.func
def _func_update_constraint_forces_per_env(
    i_b: int, tid: int, constraint_state: ConstraintState, rigid_config: qd.template()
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
            _func_update_moving_constraint_forces_per_row(i_row, i_b, constraint_state, rigid_config)


@qd.func
def _func_update_qfrc_constraint_per_dof(
    dyn_state: DynState, constraint_state: ConstraintState, rigid_config: qd.template(), update_gradient: qd.template()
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
                i_island = constraint_state.island.dofs_island_idx[i_d, i_b]
                is_island_moving = constraint_state.island.is_improved[i_island, i_b]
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
    dyn_state: DynState, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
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
                solver.func_hessian_and_cholesky_factor_direct_per_env(i_b, constraint_state, rigid_info, rigid_config)
            solver.func_update_gradient_per_env(i_b, dyn_state, constraint_state, rigid_info, rigid_config)


@qd.func
def _func_islands_linesearch_and_apply(
    n_iters_left: qd.types.ndarray(qd.i32, ndim=0),
    dyn_state: DynState,
    constraint_state: ConstraintState,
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
                linesearch.func_mv_jv_coop_per_env(i_b, tid, constraint_state, rigid_info)
                is_moved = linesearch.func_search_single_island_per_env(
                    i_b, tid, BLOCK_DIM, dyn_state, constraint_state, rigid_info, rigid_config, is_coop=True
                )
                if tid == 0:
                    constraint_state.is_improved[i_b] = is_moved
                if is_moved:
                    _func_update_constraint_forces_per_env(i_b, tid, constraint_state, rigid_config)
            elif qd.static(rigid_config.enable_cooperative_constraint_kernels):
                sh_sums = qd.simt.block.SharedArray((10 * BLOCK_DIM,), gs.qd_float)
                # The regime changes of the 'signorini' cost alone, a single slot otherwise (see func_cone_head_kinks in
                # linesearch.py)
                sh_kinks = qd.simt.block.SharedArray(
                    (qd.static(3 * BLOCK_DIM if rigid_config.enable_signorini_contact else 1),), gs.qd_float
                )
                sh_alphas = qd.simt.block.SharedArray((3 * BLOCK_DIM,), gs.qd_float)
                sh_n_alphas = qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_int)
                sh_is_pending = qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_int)
                sh_alpha_accepted = qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_float)
                is_moved = linesearch.func_linesearch_islands_coop_per_env(
                    i_b,
                    tid,
                    sh_sums,
                    sh_kinks,
                    sh_alphas,
                    sh_n_alphas,
                    sh_is_pending,
                    sh_alpha_accepted,
                    dyn_state,
                    constraint_state,
                    rigid_info,
                    rigid_config,
                )
                if tid == 0:
                    constraint_state.is_improved[i_b] = is_moved
                if is_moved:
                    _func_update_constraint_forces_per_env(i_b, tid, constraint_state, rigid_config)
            else:
                if tid == 0:
                    constraint_state.is_improved[i_b] = linesearch.func_linesearch_islands_serial_per_env(
                        i_b, dyn_state, constraint_state, rigid_info, rigid_config
                    )


@qd.func
def _func_islands_update_search_direction(
    n_iters_left: qd.types.ndarray(qd.i32, ndim=0),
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
                    i_b, tid, BLOCK_DIM, constraint_state, rigid_info, rigid_config, is_coop=True, certify=False
                )
                if tid == 0:
                    constraint_state.is_improved[i_b] = is_improved
                    if is_improved:
                        n_iters_left[()] = constraint_state.n_iters_left_next[()]
            elif qd.static(rigid_config.enable_cooperative_constraint_kernels):
                sh_sums = qd.simt.block.SharedArray((7 * BLOCK_DIM,), gs.qd_float)
                sh_is_improved = qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_int)
                sh_cg_beta = qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_float)
                is_improved = linesearch.func_exit_islands_coop_per_env(
                    i_b,
                    tid,
                    sh_sums,
                    sh_is_improved,
                    sh_cg_beta,
                    constraint_state,
                    rigid_info,
                    rigid_config,
                    certify=False,
                )
                if tid == 0:
                    constraint_state.is_improved[i_b] = is_improved
                    if is_improved:
                        n_iters_left[()] = constraint_state.n_iters_left_next[()]
            else:
                if tid == 0:
                    is_improved = linesearch.func_exit_islands_serial_per_env(
                        i_b, constraint_state, rigid_info, rigid_config, certify=False
                    )
                    constraint_state.is_improved[i_b] = is_improved
                    if is_improved:
                        n_iters_left[()] = constraint_state.n_iters_left_next[()]


# ============================================== Solve body dispatch ================================================


@qd.kernel(graph=True, fastcache=True)
def _kernel_solve_graph(
    n_iters_left: qd.types.ndarray(qd.i32, ndim=0),
    dyn_state: DynState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    while qd.graph.do_while(n_iters_left):
        # Every island's line search in lockstep, the step applied and the CG gradients saved per island
        _func_islands_linesearch_and_apply(n_iters_left, dyn_state, constraint_state, rigid_info, rigid_config)
        if qd.static(not rigid_config.enable_cooperative_constraint_kernels):
            _func_update_constraint_forces(constraint_state, rigid_config)
        # The tiled Newton factor below reads the gradient alone, so the thread of a dof forms it with its force
        is_tiled_newton = qd.static(
            rigid_config.solver_type == gs.constraint_solver.Newton and not rigid_config.has_per_env_solve_seed
        )
        _func_update_qfrc_constraint_per_dof(dyn_state, constraint_state, rigid_config, update_gradient=is_tiled_newton)
        if qd.static(is_tiled_newton):
            # Every island's Hessian block maintained in nt_H, patched with the rows whose active state flipped, then a
            # tiled factor + solve of every island in its own shared tile, which reads the block without consuming it,
            # the coupled elliptic-cone block bracketed around the factor (see func_wrap_cone_hessian).
            solver.func_island_hessian_assemble_all(constraint_state, rigid_info, rigid_config, patch=True)
            solver.func_wrap_cone_hessian(constraint_state, rigid_config, is_removal=False, is_enabled=True)
            solver.func_island_tiled_factor_solve_all(constraint_state, rigid_info, rigid_config, write_L=False)
            solver.func_wrap_cone_hessian(constraint_state, rigid_config, is_removal=True, is_enabled=True)
        else:
            _func_update_gradient(dyn_state, constraint_state, rigid_info, rigid_config)
        _func_islands_update_search_direction(n_iters_left, constraint_state, rigid_info, rigid_config)


@solver.solve_body.register(
    is_compatible=lambda *args, **kwargs: (
        not (rigid_config := solver._get_config(*args, **kwargs)).requires_grad
        and rigid_config.prefer_decomposed_solver != 0
    )
)
def solve_decomposed(dyn_state, constraint_state, dyn_info, rigid_info, rigid_config, _n_iterations):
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
    # The graph maintains the assembled Hessian in nt_H, so the seed leaves it there (write_L=False).
    solver.kernel_solve_init(dyn_state, constraint_state, rigid_info, rigid_config, keep_qacc=False, write_L=False)
    if _n_iterations <= 0:
        return
    _kernel_solve_graph(constraint_state.n_iters_left, dyn_state, constraint_state, rigid_info, rigid_config)
