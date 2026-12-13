"""The state of the constraint solve of the rigid solver and of its islands."""

import quadrants as qd

import genesis as gs
from genesis.engine.solvers.rigid.data import BACKWARD, DOFS, LINKS, TREES
from genesis.engine.state_change import StateChange
from genesis.utils.data import ENVS, Data, DataKind, Size, field


# Sizes of the constraint solve
ROWS = Size("rows")
CONTACTS = Size("contacts")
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

# The arrays of the constraint state and of the islands the cooperative kernels read, one env per block, which they
# read from consecutive addresses once stored environment-first
COOPERATIVE = "cooperative"
# The Jacobian rows, read whole for one env by the cooperative kernels, CPU threads and serialized execution (see jac)
JACOBIAN = "jacobian"
# The arrays CPU threads and serialized execution read env by env, in the outermost loop of every constraint kernel
SERIAL = "serial"
NEWTON = "newton"
CONE_INCREMENTAL = "cone_incremental"
SIGNORINI = "signorini"
CONE_FREE_REUSE = "cone_free_reuse"
NOSLIP = "noslip"
NOSLIP_COOPERATIVE = "noslip_cooperative"
HIBERNATION = "hibernation"
# The reverse Cuthill-McKee tree reorder of the CPU per-island skyline path (see rcm_trees_slot_idx)
RCM = "rcm"
# The grouping of the contacts by island, for the skyline reorder or the cooperative contact sort (see contacts_idx)
CONTACT_GROUPING = "contact_grouping"
# The work-lists of the tiled island seed (see factor_worklist_env_idx)
TILED_ISLAND_SEED = "tiled_island_seed"
# The graph-mode cursor of the multi-block above-cap Cholesky factor (see _kernel_solve_above_cap_graph)
MULTIBLOCK_ABOVE_CAP = "multiblock_above_cap"


class IslandSlices(Data, kind=DataKind.SCRATCH, shape=(TREES, ENVS)):
    """The slice of a packed index array that each island of each environment owns."""

    # Slices of a packed index array per (island, env): the items of island i_island are idx[start[i_island, i_b] :
    # start[i_island, i_b] + n_items[i_island, i_b]]. next_idx is the write cursor of the partition build, start +
    # n_items once built. An island holds at least one tree, hence one slice per tree.
    next_idx: qd.Tensor = field(int, labels=COOPERATIVE)
    n_items: qd.Tensor = field(int, labels=COOPERATIVE)
    start: qd.Tensor = field(int, labels=COOPERATIVE)


class IslandState(Data, kind=DataKind.SCRATCH):
    """The islands of the kinematic trees of each environment, with their members and per-island solver state."""

    # Partition of the dof-carrying kinematic trees (see trees_root_idx in RigidInfo) into islands, the connected
    # components of the trees under the contact, equality and hibernation couplings, rebuilt every step by island.py.
    # trees_parent_idx is the union-find forest over the trees, trees_island_idx the island of each tree and
    # links_island_idx that of each link, -1 for a static link and for a dof-less tree and its links. link_slices maps
    # an island to its slice of links_idx, dof_slices to its slice of dofs_idx (island-local dof -> global dof,
    # ascending unless the CPU skyline path reorders it by contact adjacency).
    trees_parent_idx: qd.Tensor = field(int, shape=(TREES, ENVS), labels=COOPERATIVE)
    trees_island_idx: qd.Tensor = field(int, shape=(TREES, ENVS), labels=COOPERATIVE)
    links_island_idx: qd.Tensor = field(int, shape=(LINKS, ENVS), labels=COOPERATIVE)
    n_islands: qd.Tensor = field(int, shape=(ENVS,))
    link_slices: IslandSlices = field(labels=HIBERNATION)
    links_idx: qd.Tensor = field(int, shape=(LINKS, ENVS), labels=(COOPERATIVE, HIBERNATION))
    dof_slices: IslandSlices
    dofs_idx: qd.Tensor = field(int, shape=(DOFS, ENVS), labels=COOPERATIVE)
    # Inverse of dofs_idx: dofs_slot_idx[d] is the island-local position of global dof d
    dofs_slot_idx: qd.Tensor = field(int, shape=(DOFS, ENVS), labels=COOPERATIVE)
    dofs_island_idx: qd.Tensor = field(int, shape=(DOFS, ENVS), labels=COOPERATIVE)
    # First dof of an island whose dof list holds consecutive dofs in ascending order, -1 otherwise (see func_list_item
    # in abd/misc.py).
    dof_range_start: qd.Tensor = field(int, shape=(TREES, ENVS), labels=COOPERATIVE)
    # Skyline envelope of the CPU per-island path, in island-local dofs: dofs_envelope_col_start[dof_slices.start[
    # i_island] + i_d_] is the smallest column structurally nonzero in local row i_d_ of the Hessian block of island
    # i_island, 0 (dense) when uncomputed. dofs_envelope_row_last is its transpose, the largest row whose envelope
    # reaches column i_d_ (inclusive), which bounds the column-oriented factor and solve sweeps to the band: a tall
    # island of a few hundred dofs otherwise tests every row below the diagonal against its envelope, an O(n^2) scan per
    # sweep. It has no safe uncomputed default (0 truncates), so only the CPU per-island path reads it.
    dofs_envelope_col_start: qd.Tensor = field(int, shape=(DOFS, ENVS), labels=COOPERATIVE)
    dofs_envelope_row_last: qd.Tensor = field(int, shape=(DOFS, ENVS), labels=COOPERATIVE)
    # Contact lists of the islands, for the CPU skyline reorder (see rcm_trees_slot_idx). contacts_idx also carries the
    # input order of the cooperative contact sort (see func_sort_contacts_coop_per_env in island.py).
    contact_slices: IslandSlices = field(labels=RCM)
    contacts_idx: qd.Tensor = field(int, shape=(CONTACTS, ENVS), labels=(COOPERATIVE, CONTACT_GROUPING))
    row_slices: IslandSlices
    rows_idx: qd.Tensor = field(int, shape=(ROWS, ENVS), labels=COOPERATIVE)
    # Island of each row, -1 for one touching no island
    rows_island_idx: qd.Tensor = field(int, shape=(ROWS, ENVS), labels=COOPERATIVE)
    # is_hibernated marks an island whose every link is asleep. hibernated_next_link_idx chains the links of a sleeping
    # component, which the partition build re-unions before labeling, so the component stays one island across steps
    # although its links generate no live contacts.
    is_hibernated: qd.Tensor = field(int, shape=(TREES, ENVS), kind=DataKind.STATE, labels=HIBERNATION)
    hibernated_next_link_idx: qd.Tensor = field(int, shape=(LINKS, ENVS), kind=DataKind.STATE, labels=HIBERNATION)
    # (env, island) work-lists of the cooperative per-island factor+solve, one per island size class (see
    # island_tile_caps): class c holds its factor_worklist_n_islands[c] awake islands in its own region of the two index
    # lists, of n_trees * B slots each, in the order of the atomic reservation of the partition pass. Read where an env
    # can hold several islands (see func_island_tiled_factor_solve_all in solver.py).
    factor_worklist_env_idx: qd.Tensor = field(int, shape=(TILE_CLASSES * TREES * ENVS,), labels=TILED_ISLAND_SEED)
    factor_worklist_island_idx: qd.Tensor = field(int, shape=(TILE_CLASSES * TREES * ENVS,), labels=TILED_ISLAND_SEED)
    factor_worklist_n_islands: qd.Tensor = field(int, shape=(TILE_CLASSES,), labels=TILED_ISLAND_SEED)
    # Scratch of the reverse Cuthill-McKee tree reorder of the CPU per-island skyline path: the island-local slot, the
    # contact degree and the ordered flag of each tree, and the resulting visit order.
    rcm_trees_slot_idx: qd.Tensor = field(int, shape=(TREES, ENVS), labels=(COOPERATIVE, RCM))
    rcm_trees_degree: qd.Tensor = field(int, shape=(TREES, ENVS), labels=(COOPERATIVE, RCM))
    rcm_trees_is_ordered: qd.Tensor = field(bool, shape=(TREES, ENVS), labels=(COOPERATIVE, RCM))
    rcm_trees_sort_idx: qd.Tensor = field(int, shape=(TREES, ENVS), labels=(COOPERATIVE, RCM))
    # Per-island Newton / CG iteration state (see linesearch.py), indexed [i_island, i_b]: inertia is the trace of the
    # mass matrix over the island's dofs, the scale of its convergence tests, and is_improved says whether the island
    # still iterates, every pass of an iteration being confined to the islands that do. ls_improvement carries
    # -cost(alpha_accepted) in shifted form, cost(alpha) - cost(0), which stays resolvable in float32 near convergence.
    inertia: qd.Tensor = field(float, shape=(TREES, ENVS), labels=COOPERATIVE)
    is_improved: qd.Tensor = field(bool, shape=(TREES, ENVS), labels=COOPERATIVE)
    ls_improvement: qd.Tensor = field(float, shape=(TREES, ENVS), labels=COOPERATIVE)
    # Whether the island's Cholesky factor in nt_H carries a nonzero diagonal shift, so the next incremental iteration
    # rebuilds from the unshifted Hessian instead of downdating a shifted factor (solver.py) and the adjoint solve
    # refines out the shift (backward.py).
    is_factor_shifted: qd.Tensor = field(bool, shape=(TREES, ENVS), labels=(COOPERATIVE, NEWTON))


class ConstraintState(Data, kind=DataKind.SCRATCH):
    """The constraint solve of each environment: rows, Jacobian, Hessian factor, iterates and gradients."""

    # /!\ The declaration order is the allocation order, which changing may reduce runtime speed by >10% /!\
    n_rows: qd.Tensor = field(int, shape=(ENVS,), kind=DataKind.DERIVED)
    n_equalities: qd.Tensor = field(int, shape=(ENVS,), kind=DataKind.STATE)
    n_rows_equality: qd.Tensor = field(int, shape=(ENVS,), kind=DataKind.DERIVED)
    n_rows_frictionloss: qd.Tensor = field(int, shape=(ENVS,), kind=DataKind.DERIVED)
    # Elliptic-cone contact rows, rows_per_contact per contact, zero for the pyramidal cone. The rows hold the equality,
    # frictionloss, contact and joint-limit segments in order, ne = n_rows_equality ending the equality rows, nef = ne +
    # n_rows_frictionloss the first contact row and ncone = nef + n_rows_cone ending the cone rows.
    n_rows_cone: qd.Tensor = field(int, shape=(ENVS,), kind=DataKind.DERIVED)
    # The warm start of the solve, the accelerations it found at the previous step, which a write of the configuration
    # leaves stale (see 'ChangeLog.register_cleaner')
    is_warmstart: qd.Tensor = field(bool, shape=(ENVS,), kind=DataKind.STATE, invalidated_by=(StateChange.GEOMETRY,))
    is_improved: qd.Tensor = field(bool, shape=(ENVS,))
    cost_ws: qd.Tensor = field(float, shape=(ENVS,))
    cost: qd.Tensor = field(float, shape=(ENVS,))
    Ma: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=COOPERATIVE)
    Ma_ws: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=COOPERATIVE)
    grad: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=COOPERATIVE)
    Mgrad: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=COOPERATIVE)
    # Cone-row residuals of the previous iteration, for the CPU elliptic cone: the incremental factor downdates the
    # previous coupled cone block by a rank-3 update, after the linesearch overwrote Jaref.
    cone_Jaref_prev: qd.Tensor = field(float, shape=(CONE_ROWS, ENVS), labels=(SERIAL, CONE_INCREMENTAL))
    # Per contact under 'signorini': the latched normal force scaling its friction discs (negative until seeded, see
    # func_relatch_cone in solver.py), and the gap between the iterate's normal force and the latch at the last update.
    cone_latch: qd.Tensor = field(float, shape=(CONTACTS, ENVS), labels=SIGNORINI)
    cone_latch_gap: qd.Tensor = field(float, shape=(CONTACTS, ENVS), labels=SIGNORINI)
    search: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=COOPERATIVE)
    qfrc_constraint: qd.Tensor = field(float, shape=(DOFS, ENVS), kind=DataKind.DERIVED, labels=COOPERATIVE)
    qacc: qd.Tensor = field(float, shape=(DOFS, ENVS), kind=DataKind.DERIVED, labels=COOPERATIVE)
    qacc_ws: qd.Tensor = field(
        float, shape=(DOFS, ENVS), kind=DataKind.STATE, labels=COOPERATIVE, invalidated_by=(StateChange.GEOMETRY,)
    )
    mv: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=COOPERATIVE)
    cg_grad_prev: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=COOPERATIVE)
    cg_Mgrad_prev: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=COOPERATIVE)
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
    jv: qd.Tensor = field(float, shape=(ROWS, ENVS), labels=COOPERATIVE)
    # Stored environment-first for the cooperative kernels and serialized execution (see JACOBIAN). The lanes of the
    # cooperative J^T @ efc_force and Hessian staging then read consecutive dofs of a row, whose support spans a cache
    # line or two.
    jac: qd.Tensor = field(float, shape=(ROWS, DOFS, ENVS), labels=JACOBIAN)
    # The support of each row: the dofs of the kinematic chains of the two links it couples, or the two dofs of a joint
    # equality
    jac_dofs_idx: qd.Tensor = field(int, shape=(ROWS, JAC_DOFS, ENVS), labels=JACOBIAN)
    jac_n_dofs: qd.Tensor = field(int, shape=(ROWS, ENVS), labels=COOPERATIVE)
    # Backward gradients
    qacc_grad: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=BACKWARD)
    M_grad: qd.Tensor = field(float, shape=(DOFS, DOFS, ENVS), labels=BACKWARD)
    jac_grad: qd.Tensor = field(float, shape=(ROWS, DOFS, ENVS), labels=BACKWARD)
    aref_grad: qd.Tensor = field(float, shape=(ROWS, ENVS), labels=BACKWARD)
    efc_D_grad: qd.Tensor = field(float, shape=(ROWS, ENVS), labels=BACKWARD)
    force_grad: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=BACKWARD)
    # Scratch of the linear solve of the backward pass
    bw_u: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=BACKWARD)
    bw_r: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=BACKWARD)
    bw_p: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=BACKWARD)
    bw_Ap: qd.Tensor = field(float, shape=(DOFS, ENVS), labels=BACKWARD)
    bw_Ju: qd.Tensor = field(float, shape=(ROWS, ENVS), labels=BACKWARD)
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
    island: IslandState
    # Multi-block above-cap Cholesky graph cursor (see _kernel_solve_above_cap_graph in solver_breakdown.py): whether
    # another (wave, tile column) step remains (ndarray for graph.do_while), next unscanned worklist index, current
    # tile column, active wave island count, wave tile-column count, and wave worklist indices.
    above_cap_step_left: qd.Tensor = field(qd.i32, shape=(), ndarray=True, labels=MULTIBLOCK_ABOVE_CAP)
    above_cap_work_idx: qd.Tensor = field(qd.i32, shape=(), labels=MULTIBLOCK_ABOVE_CAP)
    above_cap_k_blk: qd.Tensor = field(qd.i32, shape=(), labels=MULTIBLOCK_ABOVE_CAP)
    above_cap_wave_n_islands: qd.Tensor = field(qd.i32, shape=(), labels=MULTIBLOCK_ABOVE_CAP)
    above_cap_wave_n_blocks: qd.Tensor = field(qd.i32, shape=(), labels=MULTIBLOCK_ABOVE_CAP)
    above_cap_wave_work_idx: qd.Tensor = field(qd.i32, shape=(ABOVE_CAP_WAVE,), labels=MULTIBLOCK_ABOVE_CAP)
