import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.simt as su
from genesis.engine.solvers.rigid.collider.data import ColliderState
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo

from ..abd.misc import func_equality_links, func_wake_up_link
from ..collider.contact import func_contact_order_key, func_promote_woken_contacts_per_env
from .data import ConstraintState


# Partition the dof-carrying kinematic trees (see trees_root_idx in rigid/data.py) into islands: the connected
# components of the trees under the edges of (1) the contacts, (2) the equality constraints (CONNECT/WELD on links,
# JOINT on joints) and (3) the hibernation chains. A single Genesis entity holding several free kinematic trees (common
# in MJCF) thus splits into one island per tree, while the links of one tree stay one island. Each island is an exactly
# decoupled (block-diagonal) sub-problem of the constraint solve. A component is labeled by its smallest tree, whatever
# the order its edges are met in, which keeps the partition, hence the per-island solve, deterministic.


@qd.func
def func_find_tree_root(i_t: int, i_b: int, constraint_state: ConstraintState):
    # Path-halving find over the trees
    i_rt = i_t
    while constraint_state.island.trees_parent_idx[i_rt, i_b] != i_rt:
        constraint_state.island.trees_parent_idx[i_rt, i_b] = constraint_state.island.trees_parent_idx[
            constraint_state.island.trees_parent_idx[i_rt, i_b], i_b
        ]
        i_rt = constraint_state.island.trees_parent_idx[i_rt, i_b]
    return i_rt


@qd.func
def func_union_trees(i_t1: int, i_t2: int, i_b: int, constraint_state: ConstraintState):
    # Union by minimum index: the root of a component is its smallest tree, regardless of the order edges are processed
    i_rt1 = func_find_tree_root(i_t1, i_b, constraint_state)
    i_rt2 = func_find_tree_root(i_t2, i_b, constraint_state)
    if i_rt1 < i_rt2:
        constraint_state.island.trees_parent_idx[i_rt2, i_b] = i_rt1
    elif i_rt2 < i_rt1:
        constraint_state.island.trees_parent_idx[i_rt1, i_b] = i_rt2


@qd.func
def func_edge_trees(
    i_edge: int,
    i_b: int,
    i_c_live_start: int,
    n_contacts_live: int,
    n_equalities: int,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Trees coupled by edge i_edge of one env: the live contacts first, in contact_sort_idx order from i_c_live_start,
    then the equality constraints, then (under hibernation) the chain successor of every link.

    Either tree is -1 when the edge couples no two dof-carrying trees: a contact against a fixed link, a link with no
    chain successor.
    """
    n_links = rigid_info.links_tree_idx.shape[0]
    i_l1 = -1
    i_l2 = -1
    if i_edge < n_contacts_live:
        i_c = collider_state.contact_sort_idx[i_c_live_start + i_edge, i_b]
        i_l1 = collider_state.contact_data.link_a_idx[i_c, i_b]
        i_l2 = collider_state.contact_data.link_b_idx[i_c, i_b]
    elif i_edge < n_contacts_live + n_equalities:
        i_l1, i_l2 = func_equality_links(i_edge - n_contacts_live, i_b, n_links, dyn_info, rigid_config)
    else:
        if qd.static(rigid_config.use_hibernation):
            i_l1 = i_edge - n_contacts_live - n_equalities
            i_l2 = constraint_state.island.hibernated_next_link_idx[i_l1, i_b]
            if i_l2 >= n_links or i_l2 == i_l1:
                i_l2 = -1
    i_t1 = -1
    i_t2 = -1
    if i_l1 >= 0 and i_l2 >= 0:
        # A static link belongs to no tree (links_tree_idx -1) and joins no island
        i_t1 = rigid_info.links_tree_idx[i_l1]
        i_t2 = rigid_info.links_tree_idx[i_l2]
    return i_t1, i_t2


@qd.func
def func_row_island(i_row: int, i_b: int, constraint_state: ConstraintState):
    # A row couples dofs of a single island, so its island is that of any dof of its support, read from the sparse dof
    # list every assembly site fills (jac_dofs_idx, see _func_append_relevant_dof in solver.py); a row with an empty
    # support belongs to no island.
    i_island = -1
    if constraint_state.jac_n_dofs[i_row, i_b] > 0:
        i_d = constraint_state.jac_dofs_idx[i_row, 0, i_b]
        i_island = constraint_state.island.dofs_island_idx[i_d, i_b]
    return i_island


@qd.func
def func_group_rows_by_island_per_env(i_b: int, constraint_state: ConstraintState, rigid_config: qd.template()):
    """Group the rows of one env by island and start every island iterating.

    The island of each row is resolved and the rows are listed in contiguous per-island ranges of rows_idx, so the
    per-island solve iterates its own rows. Every island's is_improved flag is then raised (see func_exit_decision in
    linesearch.py). The fill walks rows in index order, so each island's row list stays order-deterministic. The whole
    pass is serial per env, folded into the per-env init loop of kernel_solve_init so the partition adds no kernel
    launch of its own: its work is a few integer operations per row.
    """
    n_islands = constraint_state.island.n_islands[i_b]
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
            i_island = func_row_island(i_row, i_b, constraint_state)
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
            is_awake = is_awake and constraint_state.island.is_hibernated[i_island, i_b] == 0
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
    i_b: int, tid: int, sh_lanes_island_idx, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Group the rows of one env by island with the BLOCK_DIM lanes of its block, in row index order.

    The grouping of func_group_rows_by_island_per_env: the labels resolved lane by lane, the counts by atomics, the
    starts by a subgroup scan, and the fill per chunk of BLOCK_DIM rows, each ranked among the chunk's rows of its
    island through sh_lanes_island_idx (one slot per lane) and placed at its island's cursor, so the lists stay in row
    index order.
    """
    BLOCK_DIM = qd.static(32)
    n_islands = constraint_state.island.n_islands[i_b]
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
            i_island = func_row_island(i_row, i_b, constraint_state)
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
            is_awake = is_awake and constraint_state.island.is_hibernated[i_island, i_b] == 0
        constraint_state.island.is_improved[i_island, i_b] = is_awake
        if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
            constraint_state.island.is_factor_shifted[i_island, i_b] = False
        i_island = i_island + BLOCK_DIM


@qd.func
def func_dof_range_start_per_island(i_island: int, i_b: int, constraint_state: ConstraintState):
    """First dof of an island whose ascending dof list holds consecutive dofs, -1 otherwise (see dof_range_start in
    constraint/data.py).

    The lists of the build ascend, so the first and last entries decide.
    """
    i_d_start = constraint_state.island.dof_slices.start[i_island, i_b]
    n_dofs_island = constraint_state.island.dof_slices.n_items[i_island, i_b]
    i_d_range_start = constraint_state.island.dofs_idx[i_d_start, i_b]
    if constraint_state.island.dofs_idx[i_d_start + n_dofs_island - 1, i_b] - i_d_range_start + 1 != n_dofs_island:
        i_d_range_start = -1
    return i_d_range_start


@qd.func
def func_build_islands_per_env(
    i_b: int,
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Build one env's island partition serially.

    The components of the trees come from a union-find over the edges, labeled in ascending order of their smallest
    tree. Each island then lists its dofs (the trees in ascending order, the dofs of each in ascending order, so an
    island's dofs ascend) and, under hibernation, which alone reads them, its links, and holds its inertia (the trace of
    the mass matrix over its dofs, the scale of its convergence tests) and, under hibernation, its sleeping flag. The
    sleepers of an island an awake link reaches wake here, with their kept contacts
    (func_promote_woken_contacts_per_env). A settled island falls asleep after the solve
    (func_hibernate_island_if_settled). The caller sorts the live contacts and, on the CPU skyline path, reorders each
    island's dofs by contact adjacency (func_reorder_island_dofs_per_env).
    """
    n_trees = rigid_info.trees_root_idx.shape[0]
    n_links = rigid_info.links_tree_idx.shape[0]
    # The live contacts follow the kept ones of the sleepers (see n_contacts_hibernated in collider/data.py)
    i_c_live_start = collider_state.n_contacts_hibernated[i_b]
    n_contacts_live = collider_state.n_contacts[i_b] - i_c_live_start
    n_equalities = constraint_state.n_equalities[i_b]
    n_edges = n_contacts_live + n_equalities
    # An env with no sleeper (see n_awake_dofs in rigid/data.py) has no chain edge to union, no island flag to derive
    # and no sleeper to wake
    has_sleepers = False
    if qd.static(rigid_config.use_hibernation):
        has_sleepers = rigid_info.n_awake_dofs[i_b] < dyn_state.dofs.is_hibernated.shape[0]
        if has_sleepers:
            n_edges = n_edges + n_links

    for i_t in range(n_trees):
        constraint_state.island.trees_parent_idx[i_t, i_b] = i_t
    for i_edge in range(n_edges):
        i_t1, i_t2 = func_edge_trees(
            i_edge,
            i_b,
            i_c_live_start,
            n_contacts_live,
            n_equalities,
            collider_state,
            constraint_state,
            dyn_info,
            rigid_info,
            rigid_config,
        )
        if i_t1 >= 0 and i_t2 >= 0:
            func_union_trees(i_t1, i_t2, i_b, constraint_state)

    # The tree arrays hold one padding slot in a scene without a tree (see n_trees_), which carries no dof and labels
    # no island
    n_islands = 0
    for i_t in range(n_trees):
        constraint_state.island.trees_island_idx[i_t, i_b] = -1
        if constraint_state.island.trees_parent_idx[i_t, i_b] == i_t and rigid_info.trees_n_dofs[i_t] > 0:
            constraint_state.island.trees_island_idx[i_t, i_b] = n_islands
            n_islands = n_islands + 1
    for i_t in range(n_trees):
        constraint_state.island.trees_island_idx[i_t, i_b] = constraint_state.island.trees_island_idx[
            func_find_tree_root(i_t, i_b, constraint_state), i_b
        ]
    constraint_state.island.n_islands[i_b] = n_islands

    for i_island in range(n_islands):
        constraint_state.island.dof_slices.n_items[i_island, i_b] = 0
        if qd.static(rigid_config.use_hibernation):
            constraint_state.island.link_slices.n_items[i_island, i_b] = 0
        constraint_state.island.inertia[i_island, i_b] = 0.0
        if qd.static(rigid_config.use_hibernation):
            constraint_state.island.is_hibernated[i_island, i_b] = 1
    for i_t in range(n_trees):
        i_island = constraint_state.island.trees_island_idx[i_t, i_b]
        if i_island >= 0:
            if qd.static(rigid_config.use_hibernation):
                constraint_state.island.link_slices.n_items[i_island, i_b] = (
                    constraint_state.island.link_slices.n_items[i_island, i_b] + rigid_info.trees_n_links[i_t]
                )
            constraint_state.island.dof_slices.n_items[i_island, i_b] = (
                constraint_state.island.dof_slices.n_items[i_island, i_b] + rigid_info.trees_n_dofs[i_t]
            )
    i_l_start = 0
    i_d_start = 0
    for i_island in range(n_islands):
        if qd.static(rigid_config.use_hibernation):
            constraint_state.island.link_slices.start[i_island, i_b] = i_l_start
            constraint_state.island.link_slices.next_idx[i_island, i_b] = i_l_start
            i_l_start = i_l_start + constraint_state.island.link_slices.n_items[i_island, i_b]
        constraint_state.island.dof_slices.start[i_island, i_b] = i_d_start
        constraint_state.island.dof_slices.next_idx[i_island, i_b] = i_d_start
        i_d_start = i_d_start + constraint_state.island.dof_slices.n_items[i_island, i_b]

    for i_t in range(n_trees):
        i_island = constraint_state.island.trees_island_idx[i_t, i_b]
        for i_l in range(rigid_info.trees_root_idx[i_t], rigid_info.trees_link_end[i_t]):
            if rigid_info.links_tree_idx[i_l] == i_t:
                constraint_state.island.links_island_idx[i_l, i_b] = i_island
                if qd.static(rigid_config.use_hibernation):
                    if i_island >= 0:
                        i_l_next = constraint_state.island.link_slices.next_idx[i_island, i_b]
                        constraint_state.island.links_idx[i_l_next, i_b] = i_l
                        constraint_state.island.link_slices.next_idx[i_island, i_b] = i_l_next + 1
        # FIXME: quadrants debug builds check a loop-invariant access before the loop runs, so the empty dof loop of a
        # dof-less tree trips on its island of -1. The guard skips that loop, which iterates over no dof anyway.
        if i_island >= 0:
            i_d_tree_start = rigid_info.trees_dof_start[i_t]
            for i_d_ in range(rigid_info.trees_n_dofs[i_t]):
                i_d = i_d_tree_start + i_d_
                if qd.static(rigid_config.sparse_solve):
                    i_d = rigid_info.dofs_postorder_idx[i_d]
                i_d_next = constraint_state.island.dof_slices.next_idx[i_island, i_b]
                constraint_state.island.dofs_idx[i_d_next, i_b] = i_d
                constraint_state.island.dofs_slot_idx[i_d, i_b] = (
                    i_d_next - constraint_state.island.dof_slices.start[i_island, i_b]
                )
                constraint_state.island.dofs_island_idx[i_d, i_b] = i_island
                constraint_state.island.dof_slices.next_idx[i_island, i_b] = i_d_next + 1
                constraint_state.island.inertia[i_island, i_b] = (
                    constraint_state.island.inertia[i_island, i_b] + rigid_info.mass_mat[i_d, i_d, i_b]
                )
    for i_island in range(n_islands):
        if qd.static(rigid_config.sparse_solve):
            constraint_state.island.dof_range_start[i_island, i_b] = -1
        else:
            constraint_state.island.dof_range_start[i_island, i_b] = func_dof_range_start_per_island(
                i_island, i_b, constraint_state
            )

    # An island is hibernated unless one of its links is awake. The sleeping links of an awake island then wake, so an
    # island is solved whole or sleeps whole: a sleeper an awake dynamic link reaches, by a contact or an equality
    # constraint, joins that link's island through the edge together with the rest of its chain, and waking it here
    # solves it this step, so it responds to the blow in place of standing as an immovable obstacle. A sleeper resting
    # on fixed links or on other sleepers alone has no awake link in its island and sleeps on.
    if qd.static(rigid_config.use_hibernation):
        if has_sleepers:
            for i_l in range(n_links):
                i_island = constraint_state.island.links_island_idx[i_l, i_b]
                if i_island >= 0 and not dyn_state.links.is_hibernated[i_l, i_b]:
                    constraint_state.island.is_hibernated[i_island, i_b] = 0
            n_awake_dofs_prev = rigid_info.n_awake_dofs[i_b]
            for i_l in range(n_links):
                i_island = constraint_state.island.links_island_idx[i_l, i_b]
                if i_island >= 0 and constraint_state.island.is_hibernated[i_island, i_b] == 0:
                    func_wake_up_link(i_l, i_b, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config)
            if rigid_info.n_awake_dofs[i_b] != n_awake_dofs_prev:
                func_promote_woken_contacts_per_env(i_b, dyn_state, collider_state, dyn_info, rigid_config)
        else:
            for i_island in range(n_islands):
                constraint_state.island.is_hibernated[i_island, i_b] = 0


@qd.func
def func_build_single_island_per_env(
    i_b: int, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Write the partition of one env of a single-island scene serially: one island holding every dof in order.

    The lists are the identity and the island's inertia the trace of the mass matrix. Reserved for scenes off the CPU
    skyline path, which alone reads the tree labels the full build resolves (see _func_sort_contacts_and_build_islands
    in solver.py). The link labels, and under hibernation the link list of the awake island, are written once at build
    (see ConstraintSolver.__init__). An env holding a sleeper takes the full build.
    """
    n_dofs = constraint_state.island.dofs_idx.shape[0]
    constraint_state.island.n_islands[i_b] = 1
    constraint_state.island.dof_slices.start[0, i_b] = 0
    constraint_state.island.dof_slices.n_items[0, i_b] = n_dofs
    constraint_state.island.dof_slices.next_idx[0, i_b] = n_dofs
    constraint_state.island.dof_range_start[0, i_b] = 0
    inertia = gs.qd_float(0.0)
    for i_d in range(n_dofs):
        constraint_state.island.dofs_idx[i_d, i_b] = i_d
        constraint_state.island.dofs_slot_idx[i_d, i_b] = i_d
        constraint_state.island.dofs_island_idx[i_d, i_b] = 0
        inertia = inertia + rigid_info.mass_mat[i_d, i_d, i_b]
    constraint_state.island.inertia[0, i_b] = inertia
    if qd.static(rigid_config.use_hibernation):
        constraint_state.island.is_hibernated[0, i_b] = 0


@qd.func
def func_build_single_island_coop_per_env(
    i_b: int, tid: int, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Write the partition of one env of a single-island scene with the BLOCK_DIM lanes of its block, see
    func_build_single_island_per_env."""
    BLOCK_DIM = qd.static(32)
    n_dofs = constraint_state.island.dofs_idx.shape[0]
    if tid == 0:
        constraint_state.island.n_islands[i_b] = 1
        constraint_state.island.dof_slices.start[0, i_b] = 0
        constraint_state.island.dof_slices.n_items[0, i_b] = n_dofs
        constraint_state.island.dof_slices.next_idx[0, i_b] = n_dofs
        constraint_state.island.dof_range_start[0, i_b] = 0
        if qd.static(rigid_config.use_hibernation):
            constraint_state.island.is_hibernated[0, i_b] = 0
    inertia = gs.qd_float(0.0)
    i_d = tid
    while i_d < n_dofs:
        constraint_state.island.dofs_idx[i_d, i_b] = i_d
        constraint_state.island.dofs_slot_idx[i_d, i_b] = i_d
        constraint_state.island.dofs_island_idx[i_d, i_b] = 0
        inertia = inertia + rigid_info.mass_mat[i_d, i_d, i_b]
        i_d = i_d + BLOCK_DIM
    inertia = su.qd_block_sum(inertia)
    if tid == 0:
        constraint_state.island.inertia[0, i_b] = inertia


@qd.func
def func_tree_component(i_t: int, i_b: int, constraint_state: ConstraintState):
    # Root of a tree's component in the union-find forest, reading only
    i_rt = i_t
    while constraint_state.island.trees_parent_idx[i_rt, i_b] != i_rt:
        i_rt = constraint_state.island.trees_parent_idx[i_rt, i_b]
    return i_rt


@qd.func
def func_build_islands_coop_per_env(
    i_b: int,
    tid: int,
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Build one env's island partition with the BLOCK_DIM lanes of its block.

    The partition is the very one func_build_islands_per_env builds serially: the same labels and the same lists in the
    same order, so a per-island result depends on the partition alone.

    Every pass is lane-strided over the trees, the edges or the islands and fenced from the next by a block barrier,
    and n_islands holds the change flag of the hooking rounds until the label count takes its place. The components
    are found by min-label hooking: an edge between two components points the larger label at the smaller, every tree
    then jumps to its root, until a pass meets no edge across two components. The roots are then ranked in tree order
    by a subgroup scan, the counts summed by atomics, the starts scanned, and each tree writes its own links and dofs
    after those of the earlier trees of its island, so an item's position depends only on the earlier items.
    """
    BLOCK_DIM = qd.static(32)
    n_trees = rigid_info.trees_root_idx.shape[0]
    n_links = rigid_info.links_tree_idx.shape[0]
    n_dofs = constraint_state.island.dofs_idx.shape[0]
    # The live contacts follow the kept ones of the sleepers (see n_contacts_hibernated in collider/data.py)
    i_c_live_start = collider_state.n_contacts_hibernated[i_b]
    n_contacts_live = collider_state.n_contacts[i_b] - i_c_live_start
    n_equalities = constraint_state.n_equalities[i_b]
    n_edges = n_contacts_live + n_equalities
    # Every lane reads the env's sleeper gate, see func_build_islands_per_env
    has_sleepers = False
    if qd.static(rigid_config.use_hibernation):
        has_sleepers = rigid_info.n_awake_dofs[i_b] < dyn_state.dofs.is_hibernated.shape[0]
        if has_sleepers:
            n_edges = n_edges + n_links

    i_t = tid
    while i_t < n_trees:
        constraint_state.island.trees_parent_idx[i_t, i_b] = i_t
        constraint_state.island.dof_slices.n_items[i_t, i_b] = 0
        if qd.static(rigid_config.use_hibernation):
            constraint_state.island.link_slices.n_items[i_t, i_b] = 0
        i_t = i_t + BLOCK_DIM
    qd.simt.block.sync()

    # Hooking rounds over the edges, until none crosses two components. A hook may overwrite one made concurrently on
    # the same root: the edge behind the lost hook stays, and the next round meets it again.
    while True:
        if tid == 0:
            constraint_state.island.n_islands[i_b] = 0
        qd.simt.block.sync()
        i_edge = tid
        while i_edge < n_edges:
            i_t1, i_t2 = func_edge_trees(
                i_edge,
                i_b,
                i_c_live_start,
                n_contacts_live,
                n_equalities,
                collider_state,
                constraint_state,
                dyn_info,
                rigid_info,
                rigid_config,
            )
            if i_t1 >= 0 and i_t2 >= 0:
                i_rt1 = func_tree_component(i_t1, i_b, constraint_state)
                i_rt2 = func_tree_component(i_t2, i_b, constraint_state)
                if i_rt1 != i_rt2:
                    qd.atomic_min(
                        constraint_state.island.trees_parent_idx[qd.max(i_rt1, i_rt2), i_b], qd.min(i_rt1, i_rt2)
                    )
                    constraint_state.island.n_islands[i_b] = 1
            i_edge = i_edge + BLOCK_DIM
        qd.simt.block.sync()
        is_changed = constraint_state.island.n_islands[i_b]
        qd.simt.block.sync()
        if is_changed == 0:
            break
        # Every tree jumps to its root. A parent only ever moves to a smaller label, so a walk that meets another
        # lane's write still lands on an ancestor.
        i_t = tid
        while i_t < n_trees:
            constraint_state.island.trees_parent_idx[i_t, i_b] = func_tree_component(i_t, i_b, constraint_state)
            i_t = i_t + BLOCK_DIM
        qd.simt.block.sync()

    # Label the components in ascending order of their root, a subgroup scan over the roots per chunk of BLOCK_DIM
    # trees. A dof-less tree stays its own root, no edge reaching it, and labels no island.
    n_islands = 0
    for i_chunk_ in range((n_trees + BLOCK_DIM - 1) // BLOCK_DIM):
        i_t = i_chunk_ * BLOCK_DIM + tid
        is_root = 0
        if i_t < n_trees:
            # The padding slot of a tree-less scene labels no island, see func_build_islands_per_env
            if constraint_state.island.trees_parent_idx[i_t, i_b] == i_t and rigid_info.trees_n_dofs[i_t] > 0:
                is_root = 1
        n_roots_incl, n_roots_chunk = su.qd_block_scan(is_root)
        if is_root == 1:
            constraint_state.island.trees_island_idx[i_t, i_b] = n_islands + n_roots_incl - 1
        n_islands = n_islands + n_roots_chunk
    qd.simt.block.sync()
    i_t = tid
    while i_t < n_trees:
        constraint_state.island.trees_island_idx[i_t, i_b] = constraint_state.island.trees_island_idx[
            constraint_state.island.trees_parent_idx[i_t, i_b], i_b
        ]
        i_t = i_t + BLOCK_DIM
    if tid == 0:
        constraint_state.island.n_islands[i_b] = n_islands
    qd.simt.block.sync()

    # Per-island link and dof counts
    i_t = tid
    while i_t < n_trees:
        i_island = constraint_state.island.trees_island_idx[i_t, i_b]
        if i_island >= 0:
            qd.atomic_add(constraint_state.island.dof_slices.n_items[i_island, i_b], rigid_info.trees_n_dofs[i_t])
            if qd.static(rigid_config.use_hibernation):
                qd.atomic_add(constraint_state.island.link_slices.n_items[i_island, i_b], rigid_info.trees_n_links[i_t])
        i_t = i_t + BLOCK_DIM
    qd.simt.block.sync()

    # The list starts by a scan over the islands, the cursors of the fill starting there, the inertia and the sleeping
    # flag of every island from their neutral values.
    i_l_start = 0
    i_d_start = 0
    for i_chunk_ in range((n_islands + BLOCK_DIM - 1) // BLOCK_DIM):
        i_island = i_chunk_ * BLOCK_DIM + tid
        n_links_island = 0
        n_dofs_island = 0
        if i_island < n_islands:
            n_dofs_island = constraint_state.island.dof_slices.n_items[i_island, i_b]
            if qd.static(rigid_config.use_hibernation):
                n_links_island = constraint_state.island.link_slices.n_items[i_island, i_b]
        n_links_incl, n_links_chunk = su.qd_block_scan(n_links_island)
        n_dofs_incl, n_dofs_chunk = su.qd_block_scan(n_dofs_island)
        if i_island < n_islands:
            i_l_island_start = i_l_start + n_links_incl - n_links_island
            i_d_island_start = i_d_start + n_dofs_incl - n_dofs_island
            if qd.static(rigid_config.use_hibernation):
                constraint_state.island.link_slices.start[i_island, i_b] = i_l_island_start
                constraint_state.island.link_slices.next_idx[i_island, i_b] = i_l_island_start
            constraint_state.island.dof_slices.start[i_island, i_b] = i_d_island_start
            constraint_state.island.dof_slices.next_idx[i_island, i_b] = i_d_island_start
            constraint_state.island.inertia[i_island, i_b] = 0.0
            if qd.static(rigid_config.use_hibernation):
                constraint_state.island.is_hibernated[i_island, i_b] = 1
        i_l_start = i_l_start + n_links_chunk
        i_d_start = i_d_start + n_dofs_chunk
    qd.simt.block.sync()

    # The fill, per chunk of BLOCK_DIM trees: a tree's items follow those of the earlier trees of its island, the ones
    # of this chunk counted over the chunk's trees, the ones of the earlier chunks held by the cursors. The links of a
    # dof-less tree take the label of no island.
    for i_chunk_ in range((n_trees + BLOCK_DIM - 1) // BLOCK_DIM):
        i_t = i_chunk_ * BLOCK_DIM + tid
        i_island = -1
        if i_t < n_trees:
            i_island = constraint_state.island.trees_island_idx[i_t, i_b]
            i_rl = rigid_info.trees_root_idx[i_t]
            i_l_next = 0
            i_d_next = 0
            if i_island >= 0:
                i_d_next = constraint_state.island.dof_slices.next_idx[i_island, i_b]
                if qd.static(rigid_config.use_hibernation):
                    i_l_next = constraint_state.island.link_slices.next_idx[i_island, i_b]
                for j_t in range(i_chunk_ * BLOCK_DIM, i_t):
                    if constraint_state.island.trees_island_idx[j_t, i_b] == i_island:
                        i_l_next = i_l_next + rigid_info.trees_n_links[j_t]
                        i_d_next = i_d_next + rigid_info.trees_n_dofs[j_t]
            for i_l in range(i_rl, rigid_info.trees_link_end[i_t]):
                if rigid_info.links_tree_idx[i_l] == i_t:
                    constraint_state.island.links_island_idx[i_l, i_b] = i_island
                    if qd.static(rigid_config.use_hibernation):
                        if i_island >= 0:
                            constraint_state.island.links_idx[i_l_next, i_b] = i_l
                            i_l_next = i_l_next + 1
            if i_island >= 0:
                i_d_tree_start = rigid_info.trees_dof_start[i_t]
                i_d_island_start = constraint_state.island.dof_slices.start[i_island, i_b]
                for i_d in range(i_d_tree_start, i_d_tree_start + rigid_info.trees_n_dofs[i_t]):
                    constraint_state.island.dofs_idx[i_d_next, i_b] = i_d
                    constraint_state.island.dofs_slot_idx[i_d, i_b] = i_d_next - i_d_island_start
                    constraint_state.island.dofs_island_idx[i_d, i_b] = i_island
                    i_d_next = i_d_next + 1
        qd.simt.block.sync()
        if i_island >= 0:
            qd.atomic_add(constraint_state.island.dof_slices.next_idx[i_island, i_b], rigid_info.trees_n_dofs[i_t])
            if qd.static(rigid_config.use_hibernation):
                qd.atomic_add(
                    constraint_state.island.link_slices.next_idx[i_island, i_b], rigid_info.trees_n_links[i_t]
                )
        qd.simt.block.sync()
    i_island = tid
    while i_island < n_islands:
        constraint_state.island.dof_range_start[i_island, i_b] = func_dof_range_start_per_island(
            i_island, i_b, constraint_state
        )
        i_island = i_island + BLOCK_DIM

    # An island is hibernated unless one of its links is awake, the sleeping links of an awake island then waking, see
    # func_build_islands_per_env
    if qd.static(rigid_config.use_hibernation):
        if has_sleepers:
            i_l = tid
            while i_l < n_links:
                i_island = constraint_state.island.links_island_idx[i_l, i_b]
                if i_island >= 0 and not dyn_state.links.is_hibernated[i_l, i_b]:
                    constraint_state.island.is_hibernated[i_island, i_b] = 0
                i_l = i_l + BLOCK_DIM
            qd.simt.block.sync()
            n_awake_dofs_prev = rigid_info.n_awake_dofs[i_b]
            i_l = tid
            while i_l < n_links:
                i_island = constraint_state.island.links_island_idx[i_l, i_b]
                if i_island >= 0 and constraint_state.island.is_hibernated[i_island, i_b] == 0:
                    func_wake_up_link(i_l, i_b, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config)
                i_l = i_l + BLOCK_DIM
            qd.simt.block.sync()
            if tid == 0 and rigid_info.n_awake_dofs[i_b] != n_awake_dofs_prev:
                func_promote_woken_contacts_per_env(i_b, dyn_state, collider_state, dyn_info, rigid_config)
        else:
            i_island = tid
            while i_island < n_islands:
                constraint_state.island.is_hibernated[i_island, i_b] = 0
                i_island = i_island + BLOCK_DIM

    # The inertia of every island, the mass diagonal summed over the dof list per chunk of BLOCK_DIM dofs: the lanes of
    # one island reduce as one segment, whose last lane adds it into the island's total. The segments of an island come
    # one chunk after the other, so its total adds up in list order.
    for i_chunk_ in range((n_dofs + BLOCK_DIM - 1) // BLOCK_DIM):
        i_d_ = i_chunk_ * BLOCK_DIM + tid
        i_island = -1
        mass_mat_diag = gs.qd_float(0.0)
        if i_d_ < n_dofs:
            i_d = constraint_state.island.dofs_idx[i_d_, i_b]
            i_island = constraint_state.island.dofs_island_idx[i_d, i_b]
            mass_mat_diag = rigid_info.mass_mat[i_d, i_d, i_b]
        i_island_prev, i_island_next = su.qd_slot_neighbors(tid, i_island)
        inertia_sum, is_tail = su.qd_segmented_sum(tid, i_island, i_island_prev, i_island_next, mass_mat_diag)
        if is_tail:
            constraint_state.island.inertia[i_island, i_b] = (
                constraint_state.island.inertia[i_island, i_b] + inertia_sum
            )
        qd.simt.block.sync()


@qd.func
def func_contact_island(i_c: int, i_b: int, collider_state: ColliderState, constraint_state: ConstraintState):
    # A contact belongs to the island of its dof-carrying endpoint: both endpoints share an island when both carry dofs,
    # since the contact unioned them, otherwise one side is a fixed link.
    i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
    i_island = constraint_state.island.links_island_idx[i_la, i_b]
    if i_island < 0:
        i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
        i_island = constraint_state.island.links_island_idx[i_lb, i_b]
    return i_island


@qd.func
def func_contact_tree_slots(
    i_c: int, i_b: int, collider_state: ColliderState, constraint_state: ConstraintState, rigid_info: RigidInfo
):
    """Island-local tree slots (rcm_trees_slot_idx) of a contact's two endpoints, -1 for a fixed / dof-less side."""
    i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
    i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
    i_ta = rigid_info.links_tree_idx[i_la]
    i_tb = rigid_info.links_tree_idx[i_lb]
    i_ta_ = -1
    if i_ta >= 0 and constraint_state.island.trees_island_idx[i_ta, i_b] >= 0:
        i_ta_ = constraint_state.island.rcm_trees_slot_idx[i_ta, i_b]
    i_tb_ = -1
    if i_tb >= 0 and constraint_state.island.trees_island_idx[i_tb, i_b] >= 0:
        i_tb_ = constraint_state.island.rcm_trees_slot_idx[i_tb, i_b]
    return i_ta_, i_tb_


@qd.func
def func_reorder_island_dofs_per_env(
    i_b: int, collider_state: ColliderState, constraint_state: ConstraintState, rigid_info: RigidInfo
):
    """Fill-reducing DOF reordering for the CPU per-island skyline path: rebuild each island's dofs_idx in reverse
    Cuthill-McKee order of its kinematic trees over the contact adjacency, instead of ascending tree order.

    The build-time DOF order says nothing about which trees end up in contact, so a settled pile otherwise produces a
    near-dense skyline; ordering trees by contact adjacency shrinks the envelope the factor, rank-1 updates and
    triangular solves sweep. Trees stay contiguous with each tree's DOFs in leaves-to-root (post-order) sequence (see
    dofs_postorder_idx in rigid/data.py), eliminating branches before their ancestors. Every per-island consumer
    addresses nt_H through (dofs_idx, dofs_slot_idx) pairs with island-local triangle orientation, so a non-monotonic
    dofs_idx only changes where blocks are stored.
    """
    n_trees = rigid_info.trees_root_idx.shape[0]
    n_islands = constraint_state.island.n_islands[i_b]
    i_c_live_start = collider_state.n_contacts_hibernated[i_b]
    n_contacts = collider_state.n_contacts[i_b]

    # Per-island contact lists (island -> contact ranges in contacts_idx) over the live contacts, in contact_sort_idx
    # order
    for i_island in range(n_islands):
        constraint_state.island.contact_slices.n_items[i_island, i_b] = 0
    for i_c_ in range(n_contacts - i_c_live_start):
        i_island = func_contact_island(
            collider_state.contact_sort_idx[i_c_live_start + i_c_, i_b], i_b, collider_state, constraint_state
        )
        if i_island >= 0:
            constraint_state.island.contact_slices.n_items[i_island, i_b] = (
                constraint_state.island.contact_slices.n_items[i_island, i_b] + 1
            )
    i_c_start = 0
    for i_island in range(n_islands):
        constraint_state.island.contact_slices.start[i_island, i_b] = i_c_start
        constraint_state.island.contact_slices.next_idx[i_island, i_b] = i_c_start
        i_c_start = i_c_start + constraint_state.island.contact_slices.n_items[i_island, i_b]
    for i_c_ in range(n_contacts - i_c_live_start):
        i_c = collider_state.contact_sort_idx[i_c_live_start + i_c_, i_b]
        i_island = func_contact_island(i_c, i_b, collider_state, constraint_state)
        if i_island >= 0:
            constraint_state.island.contacts_idx[
                constraint_state.island.contact_slices.next_idx[i_island, i_b], i_b
            ] = i_c
            constraint_state.island.contact_slices.next_idx[i_island, i_b] = (
                constraint_state.island.contact_slices.next_idx[i_island, i_b] + 1
            )

    # The per-island scratch rows live side by side: island i_island's slots start where the earlier islands' end
    i_t_start = 0
    for i_island in range(n_islands):
        i_c_start = constraint_state.island.contact_slices.start[i_island, i_b]
        n_contacts_island = constraint_state.island.contact_slices.n_items[i_island, i_b]

        # Island-local tree slots, in ascending tree order
        n_trees_island = 0
        for i_t in range(n_trees):
            if constraint_state.island.trees_island_idx[i_t, i_b] == i_island:
                constraint_state.island.rcm_trees_slot_idx[i_t, i_b] = n_trees_island
                n_trees_island = n_trees_island + 1

        # Reordering cannot shrink the envelope of at most two trees; keep the ascending build order there so small
        # islands stay bit-identical to the unordered path (and the common tiny-island case costs nothing).
        if n_trees_island <= 2:
            i_t_start = i_t_start + n_trees_island
            continue

        # Contact degree per tree (duplicate contacts inflate degrees, which only biases the tie-break)
        for i_t_ in range(n_trees_island):
            constraint_state.island.rcm_trees_degree[i_t_start + i_t_, i_b] = 0
            constraint_state.island.rcm_trees_is_ordered[i_t_start + i_t_, i_b] = False
        for i_c_ in range(n_contacts_island):
            i_c = constraint_state.island.contacts_idx[i_c_start + i_c_, i_b]
            i_ta_, i_tb_ = func_contact_tree_slots(i_c, i_b, collider_state, constraint_state, rigid_info)
            if i_ta_ >= 0 and i_tb_ >= 0 and i_ta_ != i_tb_:
                constraint_state.island.rcm_trees_degree[i_t_start + i_ta_, i_b] = (
                    constraint_state.island.rcm_trees_degree[i_t_start + i_ta_, i_b] + 1
                )
                constraint_state.island.rcm_trees_degree[i_t_start + i_tb_, i_b] = (
                    constraint_state.island.rcm_trees_degree[i_t_start + i_tb_, i_b] + 1
                )

        # Cuthill-McKee: BFS from the lowest-degree unordered tree, appending each frontier sorted by degree
        n_trees_ordered = 0
        n_trees_expanded = 0
        while n_trees_ordered < n_trees_island:
            i_t_seed_ = -1
            for i_t_ in range(n_trees_island):
                if not constraint_state.island.rcm_trees_is_ordered[i_t_start + i_t_, i_b] and (
                    i_t_seed_ == -1
                    or constraint_state.island.rcm_trees_degree[i_t_start + i_t_, i_b]
                    < constraint_state.island.rcm_trees_degree[i_t_start + i_t_seed_, i_b]
                ):
                    i_t_seed_ = i_t_
            constraint_state.island.rcm_trees_sort_idx[i_t_start + n_trees_ordered, i_b] = i_t_seed_
            constraint_state.island.rcm_trees_is_ordered[i_t_start + i_t_seed_, i_b] = True
            n_trees_ordered = n_trees_ordered + 1
            while n_trees_expanded < n_trees_ordered:
                i_t_ = constraint_state.island.rcm_trees_sort_idx[i_t_start + n_trees_expanded, i_b]
                k_t_start = n_trees_ordered
                for i_c_ in range(n_contacts_island):
                    i_c = constraint_state.island.contacts_idx[i_c_start + i_c_, i_b]
                    i_ta_, i_tb_ = func_contact_tree_slots(i_c, i_b, collider_state, constraint_state, rigid_info)
                    j_t_ = -1
                    if i_ta_ == i_t_ and i_tb_ >= 0:
                        j_t_ = i_tb_
                    elif i_tb_ == i_t_ and i_ta_ >= 0:
                        j_t_ = i_ta_
                    if j_t_ >= 0 and not constraint_state.island.rcm_trees_is_ordered[i_t_start + j_t_, i_b]:
                        # Insert into the current frontier keeping it sorted by ascending degree
                        k_t_ = n_trees_ordered
                        while k_t_ > k_t_start and (
                            constraint_state.island.rcm_trees_degree[
                                i_t_start + constraint_state.island.rcm_trees_sort_idx[i_t_start + k_t_ - 1, i_b], i_b
                            ]
                            > constraint_state.island.rcm_trees_degree[i_t_start + j_t_, i_b]
                        ):
                            constraint_state.island.rcm_trees_sort_idx[i_t_start + k_t_, i_b] = (
                                constraint_state.island.rcm_trees_sort_idx[i_t_start + k_t_ - 1, i_b]
                            )
                            k_t_ = k_t_ - 1
                        constraint_state.island.rcm_trees_sort_idx[i_t_start + k_t_, i_b] = j_t_
                        constraint_state.island.rcm_trees_is_ordered[i_t_start + j_t_, i_b] = True
                        n_trees_ordered = n_trees_ordered + 1
                n_trees_expanded = n_trees_expanded + 1

        # Rebuild dofs_idx with trees in REVERSE Cuthill-McKee order and each tree's dofs in leaves-to-root
        # (post-order) sequence (see dofs_postorder_idx in rigid/data.py). The per-slot tree scan is O(n_trees_island *
        # n_trees), dominated by the BFS neighbor sweep above (O(n_trees_island * n_contacts_island)), so it is not
        # worth a per-slot tree buffer. The list leaves build order, so the sweeps read it.
        constraint_state.island.dof_range_start[i_island, i_b] = -1
        i_d_next = constraint_state.island.dof_slices.start[i_island, i_b]
        for i_t_ in range(n_trees_island):
            j_t_ = constraint_state.island.rcm_trees_sort_idx[i_t_start + (n_trees_island - 1 - i_t_), i_b]
            for i_t in range(n_trees):
                if (
                    constraint_state.island.trees_island_idx[i_t, i_b] == i_island
                    and constraint_state.island.rcm_trees_slot_idx[i_t, i_b] == j_t_
                ):
                    i_d_tree_start = rigid_info.trees_dof_start[i_t]
                    for i_d_ in range(rigid_info.trees_n_dofs[i_t]):
                        i_d = rigid_info.dofs_postorder_idx[i_d_tree_start + i_d_]
                        constraint_state.island.dofs_idx[i_d_next, i_b] = i_d
                        constraint_state.island.dofs_slot_idx[i_d, i_b] = (
                            i_d_next - constraint_state.island.dof_slices.start[i_island, i_b]
                        )
                        i_d_next = i_d_next + 1
        i_t_start = i_t_start + n_trees_island


@qd.func
def func_sort_contacts_coop_per_env(
    i_b: int, tid: int, dyn_state: DynState, collider_state: ColliderState, constraint_state: ConstraintState
):
    """Sort the contacts of one env in the order of func_sort_contacts_per_env with the BLOCK_DIM lanes of its block.

    Every contact takes the rank of its key among all of them, equal keys ranking by input position, which is the
    stable order the serial insertion sort yields.

    The input order moves to contacts_idx and the position keys to contact_sort_key first, so the ranks scatter straight
    into contact_sort_idx.
    """
    BLOCK_DIM = qd.static(32)
    RANK_SORT_MAX_CONTACTS = qd.static(64)
    i_c_start = collider_state.n_contacts_hibernated[i_b]
    i_c_end = collider_state.n_contacts[i_b]
    n_live = i_c_end - i_c_start
    for i_chunk_ in range((n_live + BLOCK_DIM - 1) // BLOCK_DIM):
        i_c_ = i_chunk_ * BLOCK_DIM + tid
        if i_c_ < n_live:
            i_c = collider_state.contact_sort_idx[i_c_start + i_c_, i_b]
            i_gb = collider_state.contact_data.geom_b_idx[i_c, i_b]
            pos = gu.qd_inv_transform_by_quat(
                collider_state.contact_data.pos[i_c, i_b] - dyn_state.geoms.pos[i_gb, i_b],
                dyn_state.geoms.quat[i_gb, i_b],
            )
            constraint_state.island.contacts_idx[i_c_start + i_c_, i_b] = i_c
            collider_state.contact_sort_key[i_c_start + i_c_, i_b] = func_contact_order_key(pos)
    qd.simt.block.sync()
    if n_live <= RANK_SORT_MAX_CONTACTS:
        for i_chunk_ in range((n_live + BLOCK_DIM - 1) // BLOCK_DIM):
            i_c_ = i_chunk_ * BLOCK_DIM + tid
            if i_c_ < n_live:
                i_c = constraint_state.island.contacts_idx[i_c_start + i_c_, i_b]
                i_ga = collider_state.contact_data.geom_a_idx[i_c, i_b]
                i_gb = collider_state.contact_data.geom_b_idx[i_c, i_b]
                key_i = collider_state.contact_sort_key[i_c_start + i_c_, i_b]
                rank = 0
                for j_c_ in range(n_live):
                    j_c = constraint_state.island.contacts_idx[i_c_start + j_c_, i_b]
                    j_ga = collider_state.contact_data.geom_a_idx[j_c, i_b]
                    is_before = j_ga < i_ga
                    if not is_before and j_ga == i_ga:
                        j_gb = collider_state.contact_data.geom_b_idx[j_c, i_b]
                        if j_gb < i_gb:
                            is_before = True
                        elif j_gb == i_gb:
                            key_j = collider_state.contact_sort_key[i_c_start + j_c_, i_b]
                            is_before = key_j < key_i or (key_j == key_i and j_c_ < i_c_)
                    if is_before:
                        rank = rank + 1
                collider_state.contact_sort_idx[i_c_start + rank, i_b] = i_c
    else:
        # O(C log^2 C) bitonic sort over original slot indices 0..n_live-1 in contact_sort_idx, breaking ties by
        # original slot index so the order matches the stable serial insertion sort bit-for-bit.
        for i_chunk_ in range((n_live + BLOCK_DIM - 1) // BLOCK_DIM):
            k_c_ = i_chunk_ * BLOCK_DIM + tid
            if k_c_ < n_live:
                collider_state.contact_sort_idx[i_c_start + k_c_, i_b] = k_c_
        qd.simt.block.sync()
        n_levels = qd.i32(32 - qd.math.clz(qd.u32(n_live - 1)))
        n_half = 1 << (n_levels - 1)
        for i_level in range(n_levels):
            for i_step in range(i_level + 1):
                slot_mask = 1 << (i_level - i_step)
                if i_step == 0:
                    slot_mask = (2 << i_level) - 1
                i_bit_pair = i_level - i_step
                for i_chunk_ in range((n_half + BLOCK_DIM - 1) // BLOCK_DIM):
                    i_cmp = i_chunk_ * BLOCK_DIM + tid
                    p_i = ((i_cmp >> i_bit_pair) << (i_bit_pair + 1)) | (i_cmp & ((1 << i_bit_pair) - 1))
                    p_j = p_i ^ slot_mask
                    if p_j < n_live:
                        s_i = collider_state.contact_sort_idx[i_c_start + p_i, i_b]
                        s_j = collider_state.contact_sort_idx[i_c_start + p_j, i_b]
                        i_c = constraint_state.island.contacts_idx[i_c_start + s_i, i_b]
                        j_c = constraint_state.island.contacts_idx[i_c_start + s_j, i_b]
                        i_ga = collider_state.contact_data.geom_a_idx[i_c, i_b]
                        j_ga = collider_state.contact_data.geom_a_idx[j_c, i_b]
                        is_j_before = j_ga < i_ga
                        if not is_j_before and j_ga == i_ga:
                            i_gb = collider_state.contact_data.geom_b_idx[i_c, i_b]
                            j_gb = collider_state.contact_data.geom_b_idx[j_c, i_b]
                            if j_gb < i_gb:
                                is_j_before = True
                            elif j_gb == i_gb:
                                key_i = collider_state.contact_sort_key[i_c_start + s_i, i_b]
                                key_j = collider_state.contact_sort_key[i_c_start + s_j, i_b]
                                is_j_before = key_j < key_i or (key_j == key_i and s_j < s_i)
                        if is_j_before:
                            collider_state.contact_sort_idx[i_c_start + p_i, i_b] = s_j
                            collider_state.contact_sort_idx[i_c_start + p_j, i_b] = s_i
                qd.simt.block.sync()
        for i_chunk_ in range((n_live + BLOCK_DIM - 1) // BLOCK_DIM):
            k_c_ = i_chunk_ * BLOCK_DIM + tid
            if k_c_ < n_live:
                s_k = collider_state.contact_sort_idx[i_c_start + k_c_, i_b]
                collider_state.contact_sort_idx[i_c_start + k_c_, i_b] = constraint_state.island.contacts_idx[
                    i_c_start + s_k, i_b
                ]


@qd.func
def func_sort_contacts_per_env(
    i_b: int, i_c_start: int, i_c_end: int, dyn_state: DynState, collider_state: ColliderState
):
    """Insertion-sort contact_sort_idx[i_c_start : i_c_end] of one env by a deterministic total order.

    The order is (geom_a_idx, geom_b_idx, then the contact position along one direction in the frame of geom i_gb), a
    pure function of contact data, so it is independent of the racy atomic_add narrowphase layout. The position is taken
    in that frame because a world coordinate carries the orientation of the whole scene, which makes the order of a
    scene and of a rigidly rotated copy of it differ. Geom i_gb carries the frame since the pair is canonically ordered
    by geom type and a plane, whose frame stays put while the scene turns, sorts first. Leading with the geom pair keeps
    each pair's contacts contiguous, so the frame is fixed across every position comparison the sort reaches; the
    position reduces to one scalar there, see func_contact_order_key.
    """
    for i_c_ in range(1, i_c_end - i_c_start):
        i_c = collider_state.contact_sort_idx[i_c_start + i_c_, i_b]
        i_ga = collider_state.contact_data.geom_a_idx[i_c, i_b]
        i_gb = collider_state.contact_data.geom_b_idx[i_c, i_b]
        pos_rel_i = collider_state.contact_data.pos[i_c, i_b] - dyn_state.geoms.pos[i_gb, i_b]
        pos_i = gu.qd_inv_transform_by_quat(pos_rel_i, dyn_state.geoms.quat[i_gb, i_b])
        j_c_ = i_c_ - 1
        while j_c_ >= 0:
            j_c = collider_state.contact_sort_idx[i_c_start + j_c_, i_b]
            j_ga = collider_state.contact_data.geom_a_idx[j_c, i_b]
            j_gb = collider_state.contact_data.geom_b_idx[j_c, i_b]
            is_before = j_ga < i_ga
            if not is_before and j_ga == i_ga:
                if j_gb < i_gb:
                    is_before = True
                elif j_gb == i_gb:
                    pos_rel_j = collider_state.contact_data.pos[j_c, i_b] - dyn_state.geoms.pos[j_gb, i_b]
                    pos_j = gu.qd_inv_transform_by_quat(pos_rel_j, dyn_state.geoms.quat[j_gb, i_b])
                    is_before = func_contact_order_key(pos_j) <= func_contact_order_key(pos_i)
            if is_before:
                break
            collider_state.contact_sort_idx[i_c_start + j_c_ + 1, i_b] = j_c
            j_c_ = j_c_ - 1
        collider_state.contact_sort_idx[i_c_start + j_c_ + 1, i_b] = i_c
