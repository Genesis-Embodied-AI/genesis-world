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
    i_b: int, island_state: IslandState, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Group the rows of one env by island and start every island iterating.

    The island of each row is resolved and the rows are listed in contiguous per-island ranges of rows_idx, so the
    per-island solve iterates its own rows. Every island's is_improved flag is then raised (see func_exit_decision in
    linesearch.py). The fill walks rows in index order, so each island's row list stays order-deterministic. The whole
    pass is serial per env, folded into the per-env init loop of kernel_solve_init so the partition adds no kernel
    launch of its own: its work is a few integer operations per row.
    """
    n_islands = island_state.n_islands[i_b]
    n_rows = constraint_state.n_rows[i_b]
    if n_islands == 1:
        # A single island spans the whole env, so every row belongs to island 0 in index order and the grouping
        # is the identity. A row touching no dof carries jac == 0, so listing it in island 0 is harmless.
        constraint_state.island.row_slices.start[0, i_b] = 0
        constraint_state.island.row_slices.n_items[0, i_b] = n_rows
        constraint_state.island.row_slices.next_idx[0, i_b] = n_rows
        for i_row in range(n_rows):
            constraint_state.island.rows_idx[i_row, i_b] = i_row
            constraint_state.island.rows_island_idx[i_row, i_b] = 0
    else:
        for i_island in range(n_islands):
            constraint_state.island.row_slices.n_items[i_island, i_b] = 0

        for i_row in range(n_rows):
            i_island = func_row_island(i_row, i_b, island_state, constraint_state)
            constraint_state.island.rows_island_idx[i_row, i_b] = i_island
            if i_island >= 0:
                constraint_state.island.row_slices.n_items[i_island, i_b] = (
                    constraint_state.island.row_slices.n_items[i_island, i_b] + 1
                )

        i_row_start = 0
        for i_island in range(n_islands):
            constraint_state.island.row_slices.start[i_island, i_b] = i_row_start
            constraint_state.island.row_slices.next_idx[i_island, i_b] = i_row_start
            i_row_start = i_row_start + constraint_state.island.row_slices.n_items[i_island, i_b]

        for i_row in range(n_rows):
            i_island = constraint_state.island.rows_island_idx[i_row, i_b]
            if i_island >= 0:
                constraint_state.island.rows_idx[constraint_state.island.row_slices.next_idx[i_island, i_b], i_b] = (
                    i_row
                )
                constraint_state.island.row_slices.next_idx[i_island, i_b] = (
                    constraint_state.island.row_slices.next_idx[i_island, i_b] + 1
                )

    # Every awake island starts iterating, a constraint-free one included, so that the seed factors its block, which
    # the backward pass reads. It stands still from the seed on (see kernel_solve_init in solver.py).
    for i_island in range(n_islands):
        is_awake = n_rows > 0
        if qd.static(rigid_config.use_hibernation):
            is_awake = is_awake and island_state.is_hibernated[i_island, i_b] == 0
        constraint_state.island.is_improved[i_island, i_b] = is_awake
        if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
            constraint_state.island.is_factor_shifted[i_island, i_b] = False


@qd.func
def func_chunk_island_rank(tid: int, i_island: int, sh_lanes_island_idx):
    """Rank of a lane among the lanes of the chunk that hold the same island: the position of this lane's item within
    the island, once added to the island's running total."""
    rank = 0
    for j_lane in range(tid):
        if sh_lanes_island_idx[j_lane] == i_island:
            rank = rank + 1
    return rank


@qd.func
def func_group_rows_by_island_coop_per_env(
    i_b: int,
    tid: int,
    sh_lanes_island_idx,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    """Group the rows of one env by island with the BLOCK_DIM lanes of its block, in row index order.

    The grouping of func_group_rows_by_island_per_env: the labels resolved lane by lane, the counts by atomics, the
    starts by a subgroup scan, and the fill per chunk of BLOCK_DIM rows, each ranked among the chunk's rows of its
    island through sh_lanes_island_idx (one slot per lane) and placed at its island's cursor, so the lists stay in row
    index order.
    """
    BLOCK_DIM = qd.static(32)
    n_islands = island_state.n_islands[i_b]
    n_rows = constraint_state.n_rows[i_b]
    if n_islands == 1:
        if tid == 0:
            constraint_state.island.row_slices.start[0, i_b] = 0
            constraint_state.island.row_slices.n_items[0, i_b] = n_rows
            constraint_state.island.row_slices.next_idx[0, i_b] = n_rows
        i_row = tid
        while i_row < n_rows:
            constraint_state.island.rows_idx[i_row, i_b] = i_row
            constraint_state.island.rows_island_idx[i_row, i_b] = 0
            i_row = i_row + BLOCK_DIM
    else:
        i_island = tid
        while i_island < n_islands:
            constraint_state.island.row_slices.n_items[i_island, i_b] = 0
            i_island = i_island + BLOCK_DIM
        qd.simt.block.sync()
        i_row = tid
        while i_row < n_rows:
            i_island = func_row_island(i_row, i_b, island_state, constraint_state)
            constraint_state.island.rows_island_idx[i_row, i_b] = i_island
            if i_island >= 0:
                qd.atomic_add(constraint_state.island.row_slices.n_items[i_island, i_b], 1)
            i_row = i_row + BLOCK_DIM
        qd.simt.block.sync()
        i_row_start = 0
        for i_chunk_ in range((n_islands + BLOCK_DIM - 1) // BLOCK_DIM):
            i_island = i_chunk_ * BLOCK_DIM + tid
            n_rows_island = 0
            if i_island < n_islands:
                n_rows_island = constraint_state.island.row_slices.n_items[i_island, i_b]
            n_rows_incl, n_rows_chunk = su.qd_block_scan(n_rows_island)
            if i_island < n_islands:
                constraint_state.island.row_slices.start[i_island, i_b] = i_row_start + n_rows_incl - n_rows_island
                constraint_state.island.row_slices.next_idx[i_island, i_b] = i_row_start + n_rows_incl - n_rows_island
            i_row_start = i_row_start + n_rows_chunk
        qd.simt.block.sync()
        for i_chunk_ in range((n_rows + BLOCK_DIM - 1) // BLOCK_DIM):
            i_row = i_chunk_ * BLOCK_DIM + tid
            i_island = -1
            if i_row < n_rows:
                i_island = constraint_state.island.rows_island_idx[i_row, i_b]
            sh_lanes_island_idx[tid] = i_island
            qd.simt.block.sync()
            if i_island >= 0:
                i_row_next = constraint_state.island.row_slices.next_idx[i_island, i_b]
                i_row_next = i_row_next + func_chunk_island_rank(tid, i_island, sh_lanes_island_idx)
                constraint_state.island.rows_idx[i_row_next, i_b] = i_row
            qd.simt.block.sync()
            if i_island >= 0:
                qd.atomic_add(constraint_state.island.row_slices.next_idx[i_island, i_b], 1)
            qd.simt.block.sync()

    # Every awake island starts iterating, a constraint-free one included, see func_group_rows_by_island_per_env
    i_island = tid
    while i_island < n_islands:
        is_awake = n_rows > 0
        if qd.static(rigid_config.use_hibernation):
            is_awake = is_awake and island_state.is_hibernated[i_island, i_b] == 0
        constraint_state.island.is_improved[i_island, i_b] = is_awake
        if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
            constraint_state.island.is_factor_shifted[i_island, i_b] = False
        i_island = i_island + BLOCK_DIM
