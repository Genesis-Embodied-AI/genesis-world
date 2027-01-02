import quadrants as qd

import genesis as gs
import genesis.utils.simt as su
from genesis.engine.solvers.rigid.data import IslandState, RigidInfo

from .data import ConstraintState


def island_tile_caps(cap_first, cap_last):
    """Return the ascending dof caps of the shared tiles of the per-island factor (see island_tile_cap_first)."""
    caps = []
    cap = cap_first
    while cap < cap_last:
        caps.append(cap)
        cap *= 2
    caps.append(cap_last)
    return tuple(caps)


@qd.func
def func_read_factor_worklist(
    i_slot: int,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    is_above_cap: qd.template(),
):
    """Return the environment and the island in one slot of the factor work-lists, and whether the caller factors it.

    The caller factors the islands that iterate, are not solved along their trees, and stand above the last tile cap
    under is_above_cap or within it otherwise. The slots of a class follow those of the previous one. A single-island
    scene has no work-list, its slots being the environments.
    """
    i_b, i_island = i_slot, 0
    is_iterating = True
    if qd.static(not rigid_config.is_single_island):
        N_CLASSES = qd.static(
            len(island_tile_caps(rigid_config.island_tile_cap_first, rigid_config.island_tile_cap_last))
        )
        max_islands_per_class = constraint_state.island.factor_worklist_env_idx.shape[0] // N_CLASSES
        i_class = i_slot // max_islands_per_class
        n_islands_class = constraint_state.island.factor_worklist_n_islands[i_class]
        is_iterating = i_slot - i_class * max_islands_per_class < n_islands_class
        if is_iterating:
            i_b = constraint_state.island.factor_worklist_env_idx[i_slot]
            i_island = constraint_state.island.factor_worklist_island_idx[i_slot]
    if is_iterating:
        if (
            constraint_state.n_rows[i_b] <= 0
            or not constraint_state.is_improved[i_b]
            or not constraint_state.island.is_improved[i_island, i_b]
            or func_is_tree_island(i_island, i_b, constraint_state, rigid_config)
        ):
            is_iterating = False
    if qd.static(rigid_config.has_island_above_tile_cap):
        if is_iterating:
            n_dofs = island_state.dof_slices.n_items[i_island, i_b]
            if qd.static(is_above_cap):
                is_iterating = n_dofs > rigid_config.island_tile_cap_last
            else:
                is_iterating = n_dofs <= rigid_config.island_tile_cap_last
    return i_b, i_island, is_iterating


@qd.func
def func_append_factor_worklist_per_island(
    i_b: int, i_island: int, island_state: IslandState, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Append awake island i_island of env i_b to the factor work-list of its size class, the smallest tile cap holding
    the island's dofs and the last class for the islands above every cap (see island_tile_caps).
    """
    CAPS = qd.static(island_tile_caps(rigid_config.island_tile_cap_first, rigid_config.island_tile_cap_last))
    N_CLASSES = qd.static(len(CAPS))
    max_islands_per_class = constraint_state.island.factor_worklist_env_idx.shape[0] // N_CLASSES
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    i_class = N_CLASSES - 1
    for i in qd.static(range(N_CLASSES - 2, -1, -1)):
        if n_dofs <= CAPS[i]:
            i_class = i
    i_work_ = qd.atomic_add(constraint_state.island.factor_worklist_n_islands[i_class], 1)
    i_work = i_class * max_islands_per_class + i_work_
    constraint_state.island.factor_worklist_env_idx[i_work] = i_b
    constraint_state.island.factor_worklist_island_idx[i_work] = i_island


@qd.func
def func_is_coupled_row(
    i_row: int, i_b: int, links_dof_idx: qd.types.vector(2, dtype=qd.i32), constraint_state: ConstraintState
) -> bool:
    """Whether a constraint row couples two moving links or several dofs, which no tree factor holds."""
    is_coupled = links_dof_idx[0] >= 0 and links_dof_idx[1] >= 0
    if links_dof_idx[0] < 0 and links_dof_idx[1] < 0:
        is_coupled = constraint_state.jac_n_dofs[i_row, i_b] > 1
    return is_coupled


@qd.func
def func_is_tree_island(
    i_island: int, i_b: int, constraint_state: ConstraintState, rigid_config: qd.template()
) -> bool:
    """Whether the island solves each Newton system along its kinematic trees."""
    is_tree = False
    if qd.static(rigid_config.enable_tree_hessian):
        if i_island >= 0 and constraint_state.island.is_tree[i_island, i_b]:
            is_tree = True
    return is_tree


@qd.func
def func_row_island(
    i_row: int, i_b: int, island_state: IslandState, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Return the island of any dof of a constraint row, or -1 if it acts on none.

    A row kept in link space has no entries in the dof list. Either moving link identifies its island.
    """
    i_d = -1
    if constraint_state.jac_n_dofs[i_row, i_b] > 0:
        i_d = constraint_state.jac_dofs_idx[i_row, 0, i_b]
    elif qd.static(rigid_config.use_link_contact_rows):
        links_dof_idx = constraint_state.rows_dof_idx[i_row, i_b]
        i_d = qd.max(links_dof_idx[0], links_dof_idx[1])
    i_island = -1
    if i_d >= 0:
        i_island = island_state.dofs_island_idx[i_d, i_b]
    return i_island


@qd.func
def func_group_rows_by_island_per_env(
    i_b: int,
    tid: int,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Group the rows of one env by island with the lanes of its block, and start every island iterating.

    The island of each row is resolved and the rows are listed in contiguous per-island ranges of rows_idx, in row
    index order, so the per-island solve iterates its own rows, the same way whatever the lane count. Every island's
    is_improved flag is then raised (see func_exit_decision in linesearch.py). The pass is folded into the per-env init
    loop of kernel_solve_init so the partition adds no kernel launch of its own.
    """
    LOG2_N_LANES = qd.static(5 if rigid_config.enable_cooperative_constraint_kernels else 0)
    N_LANES = qd.static(1 << LOG2_N_LANES)
    n_islands = island_state.n_islands[i_b]
    n_rows = constraint_state.n_rows[i_b]
    if n_islands == 1:
        # A single island spans the whole env, so every row belongs to island 0 in index order and the grouping
        # is the identity. A row touching no dof carries jac == 0, so listing it in island 0 is harmless.
        if tid == 0:
            constraint_state.island.row_slices.start[0, i_b] = 0
            constraint_state.island.row_slices.n_items[0, i_b] = n_rows
            constraint_state.island.row_slices.next_idx[0, i_b] = n_rows
        for i_chunk_ in range((n_rows + N_LANES - 1) // N_LANES):
            i_row = i_chunk_ * N_LANES + tid
            if i_row < n_rows:
                constraint_state.island.rows_idx[i_row, i_b] = i_row
                constraint_state.island.rows_island_idx[i_row, i_b] = 0
    else:
        for i_chunk_ in range((n_islands + N_LANES - 1) // N_LANES):
            i_island = i_chunk_ * N_LANES + tid
            if i_island < n_islands:
                constraint_state.island.row_slices.n_items[i_island, i_b] = 0
        if qd.static(N_LANES > 1):
            qd.simt.block.sync()
        for i_chunk_ in range((n_rows + N_LANES - 1) // N_LANES):
            i_row = i_chunk_ * N_LANES + tid
            if i_row < n_rows:
                i_island = func_row_island(i_row, i_b, island_state, constraint_state, rigid_config)
                constraint_state.island.rows_island_idx[i_row, i_b] = i_island
                if i_island >= 0:
                    if qd.static(N_LANES > 1):
                        qd.atomic_add(constraint_state.island.row_slices.n_items[i_island, i_b], 1)
                    else:
                        n_rows_island = constraint_state.island.row_slices.n_items[i_island, i_b]
                        constraint_state.island.row_slices.n_items[i_island, i_b] = n_rows_island + 1
        if qd.static(N_LANES > 1):
            qd.simt.block.sync()
        i_row_start = 0
        for i_chunk_ in range((n_islands + N_LANES - 1) // N_LANES):
            i_island = i_chunk_ * N_LANES + tid
            n_rows_island = 0
            if i_island < n_islands:
                n_rows_island = constraint_state.island.row_slices.n_items[i_island, i_b]
            n_rows_incl, n_rows_chunk = su.qd_block_scan(n_rows_island, LOG2_N_LANES)
            if i_island < n_islands:
                constraint_state.island.row_slices.start[i_island, i_b] = i_row_start + n_rows_incl - n_rows_island
                constraint_state.island.row_slices.next_idx[i_island, i_b] = i_row_start + n_rows_incl - n_rows_island
            i_row_start = i_row_start + n_rows_chunk
        if qd.static(N_LANES > 1):
            qd.simt.block.sync()
        # The fill, per chunk of rows: each row is ranked among the rows of its island in the chunk and placed at its
        # island's cursor, so the lists stay in row index order.
        for i_chunk_ in range((n_rows + N_LANES - 1) // N_LANES):
            i_row = i_chunk_ * N_LANES + tid
            i_island = -1
            if i_row < n_rows:
                i_island = constraint_state.island.rows_island_idx[i_row, i_b]
            i_rank = 0
            if qd.static(N_LANES > 1):
                for j_lane in range(N_LANES):
                    i_island_j = su.qd_block_shuffle(i_island, j_lane)
                    if j_lane < tid and i_island_j == i_island:
                        i_rank = i_rank + 1
            if i_island >= 0:
                i_row_next = constraint_state.island.row_slices.next_idx[i_island, i_b] + i_rank
                constraint_state.island.rows_idx[i_row_next, i_b] = i_row
                # A single lane moves the cursor past its row at once, the lanes of a block once the chunk is placed
                if qd.static(N_LANES == 1):
                    constraint_state.island.row_slices.next_idx[i_island, i_b] = i_row_next + 1
            if qd.static(N_LANES > 1):
                qd.simt.block.sync()
                if i_island >= 0:
                    qd.atomic_add(constraint_state.island.row_slices.next_idx[i_island, i_b], 1)
                qd.simt.block.sync()

    # In a constrained environment every awake island needs a factor, even a free island whose forward solve
    # stops at the seed, since its adjoint still needs the mass block. Group them by size for the tiled factor.
    # Hibernated islands and environments without rows stay off the lists. In the latter the adjoint reuses the mass
    # factor directly (see kernel_solve_adjoint_u). The lanes finish listing the rows before an island reads them.
    if qd.static(rigid_config.enable_tree_hessian and N_LANES > 1):
        qd.simt.block.sync()
    for i_chunk_ in range((n_islands + N_LANES - 1) // N_LANES):
        i_island = i_chunk_ * N_LANES + tid
        if i_island < n_islands:
            is_awake = n_rows > 0
            if qd.static(rigid_config.use_hibernation):
                is_awake = is_awake and island_state.is_hibernated[i_island, i_b] == 0
            constraint_state.island.is_improved[i_island, i_b] = is_awake
            if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
                constraint_state.island.is_factor_shifted[i_island, i_b] = False
            if qd.static(rigid_config.enable_tree_hessian):
                if qd.static(not rigid_config.enable_signorini_contact):
                    constraint_state.island.ls_improvement[i_island, i_b] = 0.0
                # The active set changes within the step, so any row that can couple the trees or two links of a tree
                # calls for the dense factor, in an island small enough (see coupled_dense_dofs_max in RigidConfig).
                is_tree = True
                n_dofs = island_state.dof_slices.n_items[i_island, i_b]
                if is_awake and n_dofs <= rigid_info.coupled_dense_dofs_max[None]:
                    i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
                    for i_row_ in range(constraint_state.island.row_slices.n_items[i_island, i_b]):
                        i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
                        links_dof_idx = constraint_state.rows_dof_idx[i_row, i_b]
                        if func_is_coupled_row(i_row, i_b, links_dof_idx, constraint_state):
                            is_tree = False
                            break
                constraint_state.island.is_tree[i_island, i_b] = is_tree
            if qd.static(rigid_config.enable_tiled_island_seed and not rigid_config.is_single_island):
                if is_awake and not func_is_tree_island(i_island, i_b, constraint_state, rigid_config):
                    func_append_factor_worklist_per_island(i_b, i_island, island_state, constraint_state, rigid_config)
