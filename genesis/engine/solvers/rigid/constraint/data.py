"""The state of the constraint solve of the rigid solver and of its islands."""

import quadrants as qd

import genesis as gs
from genesis.engine.solvers.rigid.data import BACKWARD, CONTACTS, COOPERATIVE, DOFS, TREE_FACTOR, TREES, IslandSlices
from genesis.engine.state_change import StateChange
from genesis.utils.data import ENVS, Data, DataKind, Size, field


# Sizes of the constraint solve
ROWS = Size("rows")
# The rows of each elliptic cone, and of all of them
ROWS_PER_CONTACT = Size("rows_per_contact")
CONE_ROWS = CONTACTS * ROWS_PER_CONTACT
# Fused updates of the per-island factor, one slot each (see nt_vec)
NT_VEC_SLOTS = Size("nt_vec_slots")
# Dofs a Jacobian row reaches at most (see jac_dofs_idx)
JAC_DOFS = Size("jac_dofs")
# Lanes of the cooperative noslip sweep, one without it (see noslip_MinvJT)
NOSLIP_LANES = Size("noslip_lanes")
# Size classes of the work-lists of the tiled island seed (see factor_worklist_env_idx)
TILE_CLASSES = Size("tile_classes")
# Islands factored concurrently in one wave of the multi-block above-cap Cholesky (see above_cap_wave_work_idx)
ABOVE_CAP_WAVE = Size("above_cap_wave")

# The Jacobian rows, read whole for one env by the cooperative kernels, CPU threads and serialized execution (see jac)
JACOBIAN = "jacobian"
# The arrays CPU threads and serialized execution read env by env, in the outermost loop of every constraint kernel
SERIAL = "serial"
# The arrays that the tree solve sweeps one island per thread
DIRECTION = "direction"
NEWTON = "newton"
CONE_INCREMENTAL = "cone_incremental"
SIGNORINI = "signorini"
CONE_FREE_REUSE = "cone_free_reuse"
NOSLIP = "noslip"
NOSLIP_COOPERATIVE = "noslip_cooperative"
# The work-lists of the tiled island seed (see factor_worklist_env_idx)
TILED_ISLAND_SEED = "tiled_island_seed"
# The graph-mode cursor of the multi-block above-cap Cholesky factor (see _kernel_solve_above_cap_graph)
MULTIBLOCK_ABOVE_CAP = "multiblock_above_cap"


class IslandSolve(Data, kind=DataKind.SCRATCH):
    """The rows of the islands of each environment and the state of their solve (see IslandState in rigid/data.py)."""

    # Skyline envelope of the CPU per-island path, in island-local dofs: dofs_envelope_col_start[dof_slices.start[
    # i_island] + i_d_] is the smallest column structurally nonzero in local row i_d_ of the Hessian block of island
    # i_island, 0 (dense) when uncomputed. dofs_envelope_row_last is its transpose, the largest row whose envelope
    # reaches column i_d_ (inclusive), which bounds the column-oriented factor and solve sweeps to the band: a tall
    # island of a few hundred dofs otherwise tests every row below the diagonal against its envelope, an O(n^2) scan per
    # sweep. It has no safe uncomputed default (0 truncates), so only the CPU per-island path reads it.
    dofs_envelope_col_start: qd.Tensor = field(int, shape=(DOFS, ENVS), labels=COOPERATIVE)
    dofs_envelope_row_last: qd.Tensor = field(int, shape=(DOFS, ENVS), labels=COOPERATIVE)
    row_slices: IslandSlices
    rows_idx: qd.Tensor = field(int, shape=(ROWS, ENVS), labels=COOPERATIVE)
    # Island of each row, -1 for one touching no island
    rows_island_idx: qd.Tensor = field(int, shape=(ROWS, ENVS), labels=COOPERATIVE)
    # (env, island) work-lists of the cooperative per-island factor+solve, one per island size class (see
    # island_tile_caps): class c holds its factor_worklist_n_islands[c] awake islands in its own region of the two index
    # lists, of n_trees * B slots each, in the order of the atomic reservation of their append. Read where an env can
    # hold several islands (see func_island_tiled_factor_solve_all in solver.py).
    factor_worklist_env_idx: qd.Tensor = field(int, shape=(TILE_CLASSES * TREES * ENVS,), labels=TILED_ISLAND_SEED)
    factor_worklist_island_idx: qd.Tensor = field(int, shape=(TILE_CLASSES * TREES * ENVS,), labels=TILED_ISLAND_SEED)
    factor_worklist_n_islands: qd.Tensor = field(int, shape=(TILE_CLASSES,), labels=TILED_ISLAND_SEED)
    # Per-island Newton / CG iteration state (see linesearch.py), indexed [i_island, i_b]: is_improved says whether the
    # island still iterates, every pass of an iteration being confined to the islands that do. ls_improvement carries
    # the decrease in cost, evaluated as a difference from the start to stay resolvable in float32 near convergence.
    is_improved: qd.Tensor = field(bool, shape=(TREES, ENVS), labels=COOPERATIVE)
    ls_improvement: qd.Tensor = field(float, shape=(TREES, ENVS), labels=COOPERATIVE)
    # Whether the island's Cholesky factor in nt_H carries a nonzero diagonal shift, so the next incremental iteration
    # rebuilds from the unshifted Hessian instead of downdating a shifted factor (solver.py) and the adjoint solve
    # refines out the shift (backward.py).
    is_factor_shifted: qd.Tensor = field(bool, shape=(TREES, ENVS), labels=(COOPERATIVE, NEWTON))
    # The island uses the tree solve for the whole step. A dense factor persists across changes of the active set.
    is_tree: qd.Tensor = field(bool, shape=(TREES, ENVS), labels=(COOPERATIVE, TREE_FACTOR))


class ConstraintState(Data, kind=DataKind.SCRATCH):
    """The constraint solve of each environment: rows, Jacobian, Hessian factor, iterates and gradients."""

    # /!\ The declaration order is the allocation order, which changing may reduce runtime speed by >10% /!\
    n_rows: qd.Tensor = field(int, shape=(ENVS,), kind=DataKind.DERIVED)
    n_rows_equality: qd.Tensor = field(int, shape=(ENVS,), kind=DataKind.DERIVED)
    n_rows_frictionloss: qd.Tensor = field(int, shape=(ENVS,), kind=DataKind.DERIVED)
    # Equality and frictionloss rows come first. Contacts follow, then joint limits, except with
    # has_trailing_contact_rows, where the limits precede the contacts. Only elliptic contacts count as cone rows.
    n_rows_cone: qd.Tensor = field(int, shape=(ENVS,), kind=DataKind.DERIVED)
    # The warm start of the solve, the accelerations it found at the previous step, which a write of the configuration
    # leaves stale (see 'ChangeLog.register_refresh')
    is_warmstart: qd.Tensor = field(
        bool, shape=(ENVS,), kind=DataKind.WARM_START, invalidated_by=(StateChange.GEOMETRY,)
    )
    is_improved: qd.Tensor = field(bool, shape=(ENVS,))
    cost_ws: qd.Tensor = field(float, shape=(ENVS,))
    cost: qd.Tensor = field(float, shape=(ENVS,))
    Ma: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=COOPERATIVE)
    Ma_ws: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=COOPERATIVE)
    grad: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=DIRECTION)
    Mgrad: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=DIRECTION)
    # Cone-row residuals of the previous iteration, for the CPU elliptic cone: the incremental factor downdates the
    # previous coupled cone block by a rank-3 update, after the linesearch overwrote Jaref.
    cone_Jaref_prev: qd.Tensor = field(float, shape=(CONE_ROWS, ENVS), labels=(SERIAL, CONE_INCREMENTAL))
    # Outside the tree solver the Signorini friction discs use a latched normal force per contact (negative until
    # seeded, see func_relatch_cone in solver.py) and the last gap between the normal force and the latch.
    cone_latch: qd.Tensor = field(float, shape=(CONTACTS, ENVS), labels=SIGNORINI)
    cone_latch_gap: qd.Tensor = field(float, shape=(CONTACTS, ENVS), labels=SIGNORINI)
    search: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=DIRECTION)
    qfrc_constraint: qd.Tensor = field(float, shape=(DOFS, ENVS), kind=DataKind.DERIVED, labels=COOPERATIVE)
    qacc: qd.Tensor = field(float, shape=(DOFS, ENVS), kind=DataKind.DERIVED, labels=COOPERATIVE)
    qacc_ws: qd.Tensor = field(
        float, shape=(DOFS, ENVS), kind=DataKind.WARM_START, labels=COOPERATIVE, invalidated_by=(StateChange.GEOMETRY,)
    )
    mv: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=DIRECTION)
    # Previous gradient and preconditioned gradient for the CG solver. For the inner CG of a Newton tree solve these
    # hold the preconditioned residual and conjugate direction in reduced coordinates. search holds the physical
    # direction and mv its Hessian product, initially the direct joint terms, then the reduced product after folding the
    # link forces.
    cg_grad_prev: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=DIRECTION)
    cg_Mgrad_prev: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=DIRECTION)
    # Rank-1 vectors of the incremental Cholesky update, slot-minor at [i_d * n_slots + i_u]: one slot per fused update
    # of the per-island factor (see func_rank_k_update_per_island), one for the factor of a single-island scene. The
    # flat index keeps the rank and the layout of the other dof vectors.
    nt_vec: qd.Tensor = field(float, shape=(DOFS * NT_VEC_SLOTS, ENVS), labels=(COOPERATIVE, NEWTON))
    # Cholesky factor L of the Hessian H = L @ L.T, in its lower triangle. The strictly upper triangle is undefined,
    # except under enable_cone_free_hessian_reuse: the mirror of each used slot holds the Hessian without its cone
    # blocks (M + J^T D J of the active rows), kept across the Newton iterations of a step by signed flip scatters,
    # its diagonal in nt_H_cone_free_diag. A rebuild restores the mirror into the lower triangle and adds the current
    # cone blocks, skipping the full J^T D J assembly. It aliases the scratch of the register-tiled mass factor when
    # there is one (see the constraint solver).
    # TODO: Allocate the lower triangle alone.
    nt_H: qd.Tensor = field(float, shape=(ENVS, DOFS, DOFS), labels=NEWTON)
    # Jacobi scale of each dof under enable_jacobi_equilibration, s_i = 1 / sqrt(diag(M + J^T D J)_i), 1 on an empty
    # diagonal, refreshed before every rebuild (see func_hessian_direct_per_island). The assembly writes H scaled, nt_H
    # holds the factor of S H S, the update vectors are scaled when built, and the batch solve scales grad and Mgrad, so
    # Mgrad = H^-1 grad exactly. The unit diagonal keeps the mixed units of the Hessian within float32 conditioning at
    # any geometry scale and makes the EPS pivot floor relative.
    nt_jacobi: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=(COOPERATIVE, NEWTON))
    # The rows whose active state changed, which the incremental Cholesky update iterates over
    incr_changed_idx: qd.Tensor = field(int, shape=(ROWS, ENVS), labels=(COOPERATIVE, NEWTON))
    n_incr_changed: qd.Tensor = field(int, shape=(ENVS,))
    is_active: qd.Tensor = field(bool, shape=(ROWS, ENVS), kind=DataKind.DERIVED, labels=COOPERATIVE)
    was_active: qd.Tensor = field(bool, shape=(ROWS, ENVS), labels=(COOPERATIVE, NEWTON))
    diag: qd.Tensor = field(float, shape=(ROWS, ENVS), labels=COOPERATIVE)
    aref: qd.Tensor = field(float, shape=(ROWS, ENVS), labels=COOPERATIVE)
    Jaref: qd.Tensor = field(float, shape=(ROWS, ENVS), labels=COOPERATIVE)
    # The friction loss of a frictionloss row. The normal row of an elliptic cone holds the sliding friction coefficient
    # of its contact and its spin row the torsional one, its tangent rows 0.
    efc_frictionloss: qd.Tensor = field(float, shape=(ROWS, ENVS), labels=COOPERATIVE)
    efc_force: qd.Tensor = field(float, shape=(ROWS, ENVS), kind=DataKind.DERIVED, labels=COOPERATIVE, grad=True)
    efc_D: qd.Tensor = field(float, shape=(ROWS, ENVS), labels=COOPERATIVE)
    # J times the direction. After the search a convex tree cone keeps the accepted J step here, until the next search
    # overwrites it (see _func_cone_slip_metric).
    jv: qd.Tensor = field(float, shape=(ROWS, ENVS), labels=COOPERATIVE)
    # Stored environment-first for the cooperative kernels and serialized execution (see JACOBIAN). The lanes of the
    # cooperative J^T @ efc_force and Hessian staging then read consecutive dofs of a row, whose support spans a cache
    # line or two. With has_trailing_contact_rows, jac and jac_dofs_idx end after the last possible explicit row.
    # The support count jac_n_dofs covers every row and stays zero beyond that bound.
    jac: qd.Tensor = field(float, shape=(ROWS, DOFS, ENVS), labels=JACOBIAN)
    # The support of each row: the dofs of the kinematic chains of the two links it couples, or the two dofs of a joint
    # equality
    jac_dofs_idx: qd.Tensor = field(int, shape=(ROWS, JAC_DOFS, ENVS), labels=JACOBIAN)
    jac_n_dofs: qd.Tensor = field(int, shape=(ROWS, ENVS), labels=COOPERATIVE)
    # Backward gradients
    jac_grad: qd.Tensor = field(float, shape=(ROWS, DOFS, ENVS), labels=BACKWARD)
    aref_grad: qd.Tensor = field(float, shape=(ROWS, ENVS), labels=BACKWARD)
    efc_D_grad: qd.Tensor = field(float, shape=(ROWS, ENVS), labels=BACKWARD)
    # Scratch of the linear solve of the backward pass
    bw_u: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=BACKWARD)
    bw_r: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=BACKWARD)
    bw_p: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=BACKWARD)
    bw_Ap: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=BACKWARD)
    # Profiling timers, 64-bit where the backend supports it
    timers: qd.Tensor = field(lambda: qd.i32 if gs.backend == gs.metal else qd.i64, shape=(10, ENVS))
    # Iterations of the solver loop run so far
    n_solver_iters: qd.Tensor = field(qd.i32, shape=())
    # An ndarray on every backend, since graph.do_while takes the same ndarray on every call
    n_iters_left: qd.Tensor = field(qd.i32, shape=(), ndarray=True)
    # Iterations left to the graph loop past the current one, resumed once an env iterates on
    n_iters_left_next: qd.Tensor = field(qd.i32, shape=())
    # Diagonal of the Hessian without its cone blocks (see nt_H)
    nt_H_cone_free_diag: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=CONE_FREE_REUSE)
    # M^-1 J^T of the two rows of the pair the noslip sweep updates, in the two columns of the env, or of the lane of
    # the cooperative sweep at [i_d, 2 * (i_b * 32 + tid) + i_row_] (see func_noslip_update_row in noslip.py)
    noslip_MinvJT: qd.Tensor = field(float, shape=(DOFS, 2 * NOSLIP_LANES * ENVS), labels=NOSLIP)
    # Row coloring of the cooperative noslip sweep (see func_color_rows_per_island in noslip.py): the color of each row,
    # the color count of each island and the next free color of the mass block starting at each dof
    noslip_rows_color: qd.Tensor = field(int, shape=(ROWS, ENVS), labels=(COOPERATIVE, NOSLIP_COOPERATIVE))
    noslip_islands_n_colors: qd.Tensor = field(int, shape=(TREES, ENVS), labels=(COOPERATIVE, NOSLIP_COOPERATIVE))
    noslip_blocks_n_colors: qd.Tensor = field(int, shape=(DOFS, ENVS), labels=(COOPERATIVE, NOSLIP_COOPERATIVE))
    # Whether any island hit pivot breakdown in the fast tiled Cholesky pass and needs the shifted retry pass
    has_indefinite_island: qd.Tensor = field(qd.i32, shape=(), labels=NEWTON)
    island: IslandSolve
    # Multi-block above-cap Cholesky graph cursor (see _kernel_solve_above_cap_graph in solver_breakdown.py): whether
    # another (wave, tile column) step remains (ndarray for graph.do_while), next unscanned worklist index, current
    # tile column, active wave island count, wave tile-column count, and wave worklist indices.
    above_cap_step_left: qd.Tensor = field(qd.i32, shape=(), ndarray=True, labels=MULTIBLOCK_ABOVE_CAP)
    above_cap_work_idx: qd.Tensor = field(qd.i32, shape=(), labels=MULTIBLOCK_ABOVE_CAP)
    above_cap_k_blk: qd.Tensor = field(qd.i32, shape=(), labels=MULTIBLOCK_ABOVE_CAP)
    above_cap_wave_n_islands: qd.Tensor = field(qd.i32, shape=(), labels=MULTIBLOCK_ABOVE_CAP)
    above_cap_wave_n_blocks: qd.Tensor = field(qd.i32, shape=(), labels=MULTIBLOCK_ABOVE_CAP)
    above_cap_wave_work_idx: qd.Tensor = field(qd.i32, shape=(ABOVE_CAP_WAVE,), labels=MULTIBLOCK_ABOVE_CAP)
    # The two links that each row acts on, under enable_tree_hessian: rows_dof_idx holds the last dof on the chain of
    # each of them, -1 for none, and rows_force the force of the row on it about the origin of the link of that dof,
    # linear part first. A row acting on dofs instead, such as a joint limit, holds neither. The solve then uses the
    # forces and accelerations of the links instead of qfrc_constraint and Ma (see RigidInfo.dofs_link_acc).
    rows_dof_idx: qd.Tensor = field((int, 2), shape=(ROWS, ENVS), labels=(DIRECTION, TREE_FACTOR))
    rows_force: qd.Tensor = field((float, 6), shape=(ROWS, 2, ENVS), labels=(DIRECTION, TREE_FACTOR))
