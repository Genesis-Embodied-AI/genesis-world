import quadrants as qd

import genesis as gs
import genesis.utils.simt as su
from genesis.engine.solvers.rigid.data import IslandState

from .data import ConstraintState


@qd.func
def func_row_island(i_row: int, i_b: int, island_state: IslandState, constraint_state: ConstraintState):
    """Return the island of a constraint row, -1 for a row whose support holds no dof.

    A row couples the dofs of a single island, so its island is that of any dof of its support, read from the sparse
    dof list that every assembly site fills (jac_dofs_idx, see _func_append_relevant_dof in solver.py).
    """
    i_island = -1
    if constraint_state.jac_n_dofs[i_row, i_b] > 0:
        i_d = constraint_state.jac_dofs_idx[i_row, 0, i_b]
        i_island = island_state.dofs_island_idx[i_d, i_b]
    return i_island


@qd.func
def func_group_rows_by_island_per_env(
    i_b: int, tid: int, island_state: IslandState, constraint_state: ConstraintState, rigid_config: qd.template()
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
                i_island = func_row_island(i_row, i_b, island_state, constraint_state)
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

    # Every awake island starts iterating, a constraint-free one included, so that the seed factors its block, which
    # the backward pass reads. It stands still from the seed on (see kernel_solve_init in solver.py).
    for i_chunk_ in range((n_islands + N_LANES - 1) // N_LANES):
        i_island = i_chunk_ * N_LANES + tid
        if i_island < n_islands:
            is_awake = n_rows > 0
            if qd.static(rigid_config.use_hibernation):
                is_awake = is_awake and island_state.is_hibernated[i_island, i_b] == 0
            constraint_state.island.is_improved[i_island, i_b] = is_awake
            if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
                constraint_state.island.is_factor_shifted[i_island, i_b] = False
