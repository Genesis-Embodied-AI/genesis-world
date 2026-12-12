import quadrants as qd

import genesis as gs
import genesis.utils.simt as su
from genesis.engine.solvers.rigid.collider.data import ColliderState
from genesis.engine.solvers.rigid.constraint.data import ConstraintState
from genesis.engine.solvers.rigid.data import DynInfo, DynState, IslandState, RigidInfo

from ..collider.contact import func_promote_woken_contacts_per_env
from ..constraint.solver import func_append_factor_worklist_per_island, island_tile_caps
from .misc import func_equality_links, func_wake_up_link


# Partition the dof-carrying kinematic trees (see trees_root_idx in rigid/data.py) into islands: the connected
# components of the trees under the edges of (1) the contacts, (2) the equality constraints (CONNECT/WELD on links,
# JOINT on joints) and (3) the hibernation chains. A single Genesis entity holding several free kinematic trees (common
# in MJCF) thus splits into one island per tree, while the links of one tree stay one island. Each island is an exactly
# decoupled (block-diagonal) sub-problem of the constraint solve. A component is labeled by its smallest tree, whatever
# the order its edges are met in, which keeps the partition, hence the per-island solve, deterministic.


@qd.func
def func_edge_trees(
    i_edge: int,
    i_b: int,
    i_c_live_start: int,
    n_contacts_live: int,
    n_equalities: int,
    island_state: IslandState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Return the kinematic trees that one edge of the island graph of an env couples, -1 where it couples no two trees.

    The edges are the live contacts in contact_sort_idx order, then the equality constraints, then under hibernation
    the chain successor of every link. A contact against a fixed link and a link without chain successor couple no two
    trees.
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
            i_l2 = island_state.hibernated_next_link_idx[i_l1, i_b]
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
def func_dof_range_start_per_island(i_island: int, i_b: int, island_state: IslandState):
    """First dof of an island whose ascending dof list holds consecutive dofs, -1 otherwise (see dof_range_start in
    rigid/data.py).

    The lists of the build ascend, so the first and last entries decide.
    """
    i_d_start = island_state.dof_slices.start[i_island, i_b]
    n_dofs_island = island_state.dof_slices.n_items[i_island, i_b]
    i_d_range_start = island_state.dofs_idx[i_d_start, i_b]
    if island_state.dofs_idx[i_d_start + n_dofs_island - 1, i_b] - i_d_range_start + 1 != n_dofs_island:
        i_d_range_start = -1
    return i_d_range_start


@qd.func
def func_build_islands_per_env(
    i_b: int,
    tid: int,
    dyn_state: DynState,
    island_state: IslandState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Build the island partition of one env with the lanes of its block, a single lane off the cooperative kernels.

    The components of the trees are labeled in ascending order of their smallest tree. Each island then lists its dofs
    (the trees in ascending order, the dofs of each in ascending order, or in leaves-to-root sequence on the CPU skyline
    path, see dofs_postorder_idx in rigid/data.py) and, under hibernation, which alone reads them, its links, and holds
    its inertia (the trace of the mass matrix over its dofs, the scale of its convergence tests) and, under
    hibernation, its sleeping flag. The sleepers of an island an awake link reaches wake here, with their kept contacts
    (func_promote_woken_contacts_per_env). A settled island falls asleep after the solve
    (func_hibernate_island_if_settled). The live contacts come sorted from the collision detection (see
    func_clamp_prune_contacts). On the CPU skyline path, the caller reorders the dofs of each island by contact
    adjacency (func_reorder_island_dofs_per_env). The labels and the lists are the same whatever the lane count.
    """
    LOG2_N_LANES = qd.static(5 if rigid_config.enable_cooperative_constraint_kernels else 0)
    N_LANES = qd.static(1 << LOG2_N_LANES)
    n_trees = rigid_info.trees_root_idx.shape[0]
    n_links = rigid_info.links_tree_idx.shape[0]
    n_dofs = island_state.dofs_idx.shape[0]
    # The live contacts follow the kept ones of the sleepers (see n_contacts_hibernated in collider/data.py)
    i_c_live_start = collider_state.n_contacts_hibernated[i_b]
    n_contacts_live = collider_state.n_contacts[i_b] - i_c_live_start
    n_equalities = rigid_info.n_equalities[None] + dyn_info.equalities.n_dynamic_constraints[i_b]
    n_edges = n_contacts_live + n_equalities
    # An env with no sleeper (see n_awake_dofs in rigid/data.py) has no chain edge to hook, no island flag to derive
    # and no sleeper to wake
    has_sleepers = False
    if qd.static(rigid_config.use_hibernation):
        has_sleepers = rigid_info.n_awake_dofs[i_b] < dyn_state.dofs.is_hibernated.shape[0]
        if has_sleepers:
            n_edges = n_edges + n_links

    for i_chunk_ in range((n_trees + N_LANES - 1) // N_LANES):
        i_t = i_chunk_ * N_LANES + tid
        if i_t < n_trees:
            island_state.trees_parent_idx[i_t, i_b] = i_t
            island_state.dof_slices.n_items[i_t, i_b] = 0
            if qd.static(rigid_config.use_hibernation):
                island_state.link_slices.n_items[i_t, i_b] = 0
    if qd.static(N_LANES > 1):
        qd.simt.block.sync()

    # Min-label hooking: every edge across two components points the larger root at the smaller, then every tree jumps
    # to its root. A round starts with every tree pointing at its root, so one read finds the root of an endpoint. A
    # hook lands on a tree an earlier hook of the round already moved, or races a concurrent hook, exactly when the old
    # parent it reads back differs from its target: the link it replaces or the edge behind it may then be lost, and
    # another round meets every edge again. Parents only move to smaller labels, so the first hook of a round turns a
    # root into a non-root for good, and the rounds end within one per tree. Every jump pass lifts every tree below a
    # child of its root, so the passes end within one per tree too. A single lane jumps the trees in ascending order,
    # each to the root its parent, a smaller tree, already points at, so that one pass flattens the forest.
    n_passes_max = n_trees
    if qd.static(N_LANES == 1):
        n_passes_max = 1
    is_hooking = True
    for i_round in range(n_trees):
        if is_hooking:
            is_hooked = False
            is_lossy = False
            for i_chunk_ in range((n_edges + N_LANES - 1) // N_LANES):
                i_edge = i_chunk_ * N_LANES + tid
                if i_edge < n_edges:
                    i_t1, i_t2 = func_edge_trees(
                        i_edge,
                        i_b,
                        i_c_live_start,
                        n_contacts_live,
                        n_equalities,
                        island_state,
                        collider_state,
                        dyn_info,
                        rigid_info,
                        rigid_config,
                    )
                    if i_t1 >= 0 and i_t2 >= 0:
                        i_rt1 = island_state.trees_parent_idx[i_t1, i_b]
                        i_rt2 = island_state.trees_parent_idx[i_t2, i_b]
                        if i_rt1 != i_rt2:
                            i_rt_max = qd.max(i_rt1, i_rt2)
                            i_rt_min = qd.min(i_rt1, i_rt2)
                            i_rt_parent = i_rt_max
                            if qd.static(N_LANES > 1):
                                i_rt_parent = qd.atomic_min(island_state.trees_parent_idx[i_rt_max, i_b], i_rt_min)
                            else:
                                i_rt_parent = island_state.trees_parent_idx[i_rt_max, i_b]
                                island_state.trees_parent_idx[i_rt_max, i_b] = qd.min(i_rt_parent, i_rt_min)
                            is_hooked = True
                            if i_rt_parent != i_rt_max:
                                is_lossy = True
            if qd.static(N_LANES > 1):
                qd.simt.block.sync()
            is_hooking = su.qd_block_any(is_lossy, LOG2_N_LANES)
            is_jumping = su.qd_block_any(is_hooked, LOG2_N_LANES)
            for i_pass in range(n_passes_max):
                if is_jumping:
                    is_jumped = False
                    for i_chunk_ in range((n_trees + N_LANES - 1) // N_LANES):
                        i_t = i_chunk_ * N_LANES + tid
                        if i_t < n_trees:
                            i_t_parent = island_state.trees_parent_idx[i_t, i_b]
                            i_t_grandparent = island_state.trees_parent_idx[i_t_parent, i_b]
                            if i_t_grandparent != i_t_parent:
                                island_state.trees_parent_idx[i_t, i_b] = i_t_grandparent
                                is_jumped = True
                    if qd.static(N_LANES > 1):
                        qd.simt.block.sync()
                    is_jumping = su.qd_block_any(is_jumped, LOG2_N_LANES)

    # Label the components in ascending order of their root, by a scan over the roots per chunk of trees. The tree
    # arrays hold one padding slot in a scene without a tree (see n_trees_), which carries no dof and labels no island.
    n_islands = 0
    for i_chunk_ in range((n_trees + N_LANES - 1) // N_LANES):
        i_t = i_chunk_ * N_LANES + tid
        is_root = 0
        if i_t < n_trees:
            if island_state.trees_parent_idx[i_t, i_b] == i_t and rigid_info.trees_n_dofs[i_t] > 0:
                is_root = 1
        n_roots_incl, n_roots_chunk = su.qd_block_scan(is_root, LOG2_N_LANES)
        if i_t < n_trees:
            island_state.trees_island_idx[i_t, i_b] = -1
            if is_root == 1:
                island_state.trees_island_idx[i_t, i_b] = n_islands + n_roots_incl - 1
        n_islands = n_islands + n_roots_chunk
    if qd.static(N_LANES > 1):
        qd.simt.block.sync()
    for i_chunk_ in range((n_trees + N_LANES - 1) // N_LANES):
        i_t = i_chunk_ * N_LANES + tid
        if i_t < n_trees:
            i_rt = island_state.trees_parent_idx[i_t, i_b]
            island_state.trees_island_idx[i_t, i_b] = island_state.trees_island_idx[i_rt, i_b]
    if tid == 0:
        island_state.n_islands[i_b] = n_islands
    if qd.static(N_LANES > 1):
        qd.simt.block.sync()

    # Per-island link and dof counts
    for i_chunk_ in range((n_trees + N_LANES - 1) // N_LANES):
        i_t = i_chunk_ * N_LANES + tid
        if i_t < n_trees:
            i_island = island_state.trees_island_idx[i_t, i_b]
            if i_island >= 0:
                n_dofs_tree = rigid_info.trees_n_dofs[i_t]
                n_links_tree = rigid_info.trees_n_links[i_t]
                if qd.static(N_LANES > 1):
                    qd.atomic_add(island_state.dof_slices.n_items[i_island, i_b], n_dofs_tree)
                    if qd.static(rigid_config.use_hibernation):
                        qd.atomic_add(island_state.link_slices.n_items[i_island, i_b], n_links_tree)
                else:
                    n_dofs_island = island_state.dof_slices.n_items[i_island, i_b]
                    island_state.dof_slices.n_items[i_island, i_b] = n_dofs_island + n_dofs_tree
                    if qd.static(rigid_config.use_hibernation):
                        n_links_island = island_state.link_slices.n_items[i_island, i_b]
                        island_state.link_slices.n_items[i_island, i_b] = n_links_island + n_links_tree
    if qd.static(N_LANES > 1):
        qd.simt.block.sync()

    # The list starts by a scan over the islands, the cursors of the fill starting there, the inertia and the sleeping
    # flag of every island from their neutral values.
    i_l_start = 0
    i_d_start = 0
    for i_chunk_ in range((n_islands + N_LANES - 1) // N_LANES):
        i_island = i_chunk_ * N_LANES + tid
        n_links_island = 0
        n_dofs_island = 0
        if i_island < n_islands:
            n_dofs_island = island_state.dof_slices.n_items[i_island, i_b]
            if qd.static(rigid_config.use_hibernation):
                n_links_island = island_state.link_slices.n_items[i_island, i_b]
        n_links_incl, n_links_chunk = su.qd_block_scan(n_links_island, LOG2_N_LANES)
        n_dofs_incl, n_dofs_chunk = su.qd_block_scan(n_dofs_island, LOG2_N_LANES)
        if i_island < n_islands:
            i_l_island_start = i_l_start + n_links_incl - n_links_island
            i_d_island_start = i_d_start + n_dofs_incl - n_dofs_island
            if qd.static(rigid_config.use_hibernation):
                island_state.link_slices.start[i_island, i_b] = i_l_island_start
                island_state.link_slices.next_idx[i_island, i_b] = i_l_island_start
            island_state.dof_slices.start[i_island, i_b] = i_d_island_start
            island_state.dof_slices.next_idx[i_island, i_b] = i_d_island_start
            island_state.inertia[i_island, i_b] = 0.0
            if qd.static(rigid_config.use_hibernation):
                island_state.is_hibernated[i_island, i_b] = 1
        i_l_start = i_l_start + n_links_chunk
        i_d_start = i_d_start + n_dofs_chunk
    if qd.static(N_LANES > 1):
        qd.simt.block.sync()

    # The fill, per chunk of trees: a tree's items follow those of the earlier trees of its island, the ones of this
    # chunk counted over the chunk's trees, the ones of the earlier chunks held by the cursors. The links of a dof-less
    # tree take the label of no island.
    for i_chunk_ in range((n_trees + N_LANES - 1) // N_LANES):
        i_t = i_chunk_ * N_LANES + tid
        i_island = -1
        if i_t < n_trees:
            i_island = island_state.trees_island_idx[i_t, i_b]
            i_rl = rigid_info.trees_root_idx[i_t]
            i_l_next = 0
            i_d_next = 0
            if i_island >= 0:
                i_d_next = island_state.dof_slices.next_idx[i_island, i_b]
                if qd.static(rigid_config.use_hibernation):
                    i_l_next = island_state.link_slices.next_idx[i_island, i_b]
                for j_t in range(i_chunk_ * N_LANES, i_t):
                    if island_state.trees_island_idx[j_t, i_b] == i_island:
                        i_l_next = i_l_next + rigid_info.trees_n_links[j_t]
                        i_d_next = i_d_next + rigid_info.trees_n_dofs[j_t]
            for i_l in range(i_rl, rigid_info.trees_link_end[i_t]):
                if rigid_info.links_tree_idx[i_l] == i_t:
                    island_state.links_island_idx[i_l, i_b] = i_island
                    if qd.static(rigid_config.use_hibernation):
                        if i_island >= 0:
                            island_state.links_idx[i_l_next, i_b] = i_l
                            i_l_next = i_l_next + 1
            # FIXME: quadrants debug builds check a loop-invariant access before the loop runs, so the empty dof loop
            # of a dof-less tree trips on its island of -1. The guard skips that loop, which iterates over no dof.
            if i_island >= 0:
                i_d_tree_start = rigid_info.trees_dof_start[i_t]
                i_d_island_start = island_state.dof_slices.start[i_island, i_b]
                for i_d_ in range(rigid_info.trees_n_dofs[i_t]):
                    i_d = i_d_tree_start + i_d_
                    if qd.static(rigid_config.sparse_solve):
                        i_d = rigid_info.dofs_postorder_idx[i_d]
                    island_state.dofs_idx[i_d_next, i_b] = i_d
                    island_state.dofs_slot_idx[i_d, i_b] = i_d_next - i_d_island_start
                    island_state.dofs_island_idx[i_d, i_b] = i_island
                    i_d_next = i_d_next + 1
                    # A single lane adds up the inertia as it lists the dofs, in list order, which spares the pass over
                    # the lists the lanes of a block take (see below)
                    if qd.static(N_LANES == 1):
                        island_state.inertia[i_island, i_b] = (
                            island_state.inertia[i_island, i_b] + rigid_info.mass_mat[i_d, i_d, i_b]
                        )
                # A single lane moves the cursors past its tree at once, the lanes of a block once the chunk is placed
                if qd.static(N_LANES == 1):
                    island_state.dof_slices.next_idx[i_island, i_b] = i_d_next
                    if qd.static(rigid_config.use_hibernation):
                        island_state.link_slices.next_idx[i_island, i_b] = i_l_next
        if qd.static(N_LANES > 1):
            qd.simt.block.sync()
            if i_island >= 0:
                qd.atomic_add(island_state.dof_slices.next_idx[i_island, i_b], rigid_info.trees_n_dofs[i_t])
                if qd.static(rigid_config.use_hibernation):
                    qd.atomic_add(island_state.link_slices.next_idx[i_island, i_b], rigid_info.trees_n_links[i_t])
            qd.simt.block.sync()
    for i_chunk_ in range((n_islands + N_LANES - 1) // N_LANES):
        i_island = i_chunk_ * N_LANES + tid
        if i_island < n_islands:
            if qd.static(rigid_config.sparse_solve):
                island_state.dof_range_start[i_island, i_b] = -1
            else:
                island_state.dof_range_start[i_island, i_b] = func_dof_range_start_per_island(
                    i_island, i_b, island_state
                )

    # An island is hibernated unless one of its links is awake. The sleeping links of an awake island then wake, so an
    # island is solved whole or sleeps whole: a sleeper an awake dynamic link reaches, by a contact or an equality
    # constraint, joins that link's island through the edge together with the rest of its chain, and waking it here
    # solves it this step, so it responds to the blow in place of standing as an immovable obstacle. A sleeper resting
    # on fixed links or on other sleepers alone has no awake link in its island and sleeps on.
    if qd.static(rigid_config.use_hibernation):
        if has_sleepers:
            for i_chunk_ in range((n_links + N_LANES - 1) // N_LANES):
                i_l = i_chunk_ * N_LANES + tid
                if i_l < n_links:
                    i_island = island_state.links_island_idx[i_l, i_b]
                    if i_island >= 0 and not dyn_state.links.is_hibernated[i_l, i_b]:
                        island_state.is_hibernated[i_island, i_b] = 0
            if qd.static(N_LANES > 1):
                qd.simt.block.sync()
            n_awake_dofs_prev = rigid_info.n_awake_dofs[i_b]
            for i_chunk_ in range((n_links + N_LANES - 1) // N_LANES):
                i_l = i_chunk_ * N_LANES + tid
                if i_l < n_links:
                    i_island = island_state.links_island_idx[i_l, i_b]
                    if i_island >= 0 and island_state.is_hibernated[i_island, i_b] == 0:
                        func_wake_up_link(i_l, i_b, dyn_state, island_state, dyn_info, rigid_info, rigid_config)
            if qd.static(N_LANES > 1):
                qd.simt.block.sync()
            if tid == 0 and rigid_info.n_awake_dofs[i_b] != n_awake_dofs_prev:
                func_promote_woken_contacts_per_env(i_b, dyn_state, collider_state, dyn_info, rigid_config)
        else:
            for i_chunk_ in range((n_islands + N_LANES - 1) // N_LANES):
                i_island = i_chunk_ * N_LANES + tid
                if i_island < n_islands:
                    island_state.is_hibernated[i_island, i_b] = 0

    # The inertia of every island over the lanes of a block, the mass diagonal summed over the dof list per chunk of
    # dofs: the lanes of one island reduce as one segment, whose last lane adds it into the island's total. The segments
    # of an island come one chunk after the other, so its total adds up in list order.
    if qd.static(N_LANES > 1):
        for i_chunk_ in range((n_dofs + N_LANES - 1) // N_LANES):
            i_d_ = i_chunk_ * N_LANES + tid
            i_island = -1
            mass_mat_diag = gs.qd_float(0.0)
            if i_d_ < n_dofs:
                i_d = island_state.dofs_idx[i_d_, i_b]
                i_island = island_state.dofs_island_idx[i_d, i_b]
                mass_mat_diag = rigid_info.mass_mat[i_d, i_d, i_b]
            i_island_prev, i_island_next = su.qd_slot_neighbors(tid, i_island)
            inertia_sum, is_tail = su.qd_segmented_sum(tid, i_island, i_island_prev, i_island_next, mass_mat_diag)
            if is_tail:
                island_state.inertia[i_island, i_b] = island_state.inertia[i_island, i_b] + inertia_sum
            qd.simt.block.sync()


@qd.func
def func_build_single_island_per_env(
    i_b: int, tid: int, island_state: IslandState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Write the partition of one env of a single-island scene with the lanes of its block: one island holding every
    dof in order.

    The lists are the identity and the island's inertia the trace of the mass matrix. Reserved for scenes off the CPU
    skyline path, which alone reads the tree labels the full build resolves (see func_build_islands). The link labels,
    and under hibernation the link list of the awake island, are written once at build (see 'RigidSolver.build'). An
    env holding a sleeper takes the full build.
    """
    LOG2_N_LANES = qd.static(5 if rigid_config.enable_cooperative_constraint_kernels else 0)
    N_LANES = qd.static(1 << LOG2_N_LANES)
    n_dofs = island_state.dofs_idx.shape[0]
    if tid == 0:
        island_state.n_islands[i_b] = 1
        island_state.dof_slices.start[0, i_b] = 0
        island_state.dof_slices.n_items[0, i_b] = n_dofs
        island_state.dof_slices.next_idx[0, i_b] = n_dofs
        island_state.dof_range_start[0, i_b] = 0
        if qd.static(rigid_config.use_hibernation):
            island_state.is_hibernated[0, i_b] = 0
    inertia = gs.qd_float(0.0)
    for i_chunk_ in range((n_dofs + N_LANES - 1) // N_LANES):
        i_d = i_chunk_ * N_LANES + tid
        if i_d < n_dofs:
            island_state.dofs_idx[i_d, i_b] = i_d
            island_state.dofs_slot_idx[i_d, i_b] = i_d
            island_state.dofs_island_idx[i_d, i_b] = 0
            inertia = inertia + rigid_info.mass_mat[i_d, i_d, i_b]
    inertia = su.qd_block_sum(inertia, LOG2_N_LANES)
    if tid == 0:
        island_state.inertia[0, i_b] = inertia


@qd.func
def func_contact_island(i_c: int, i_b: int, island_state: IslandState, collider_state: ColliderState):
    # A contact belongs to the island of its dof-carrying endpoint: both endpoints share an island when both carry dofs,
    # since the contact unioned them, otherwise one side is a fixed link.
    i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
    i_island = island_state.links_island_idx[i_la, i_b]
    if i_island < 0:
        i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
        i_island = island_state.links_island_idx[i_lb, i_b]
    return i_island


@qd.func
def func_contact_tree_slots(
    i_c: int, i_b: int, island_state: IslandState, collider_state: ColliderState, rigid_info: RigidInfo
):
    """Island-local tree slots (rcm_trees_slot_idx) of a contact's two endpoints, -1 for a fixed / dof-less side."""
    i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
    i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
    i_ta = rigid_info.links_tree_idx[i_la]
    i_tb = rigid_info.links_tree_idx[i_lb]
    i_ta_ = -1
    if i_ta >= 0 and island_state.trees_island_idx[i_ta, i_b] >= 0:
        i_ta_ = island_state.rcm_trees_slot_idx[i_ta, i_b]
    i_tb_ = -1
    if i_tb >= 0 and island_state.trees_island_idx[i_tb, i_b] >= 0:
        i_tb_ = island_state.rcm_trees_slot_idx[i_tb, i_b]
    return i_ta_, i_tb_


@qd.func
def func_reorder_island_dofs_per_env(
    i_b: int, island_state: IslandState, collider_state: ColliderState, rigid_info: RigidInfo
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
    n_islands = island_state.n_islands[i_b]
    i_c_live_start = collider_state.n_contacts_hibernated[i_b]
    n_contacts = collider_state.n_contacts[i_b]

    # Per-island contact lists (island -> contact ranges in contacts_idx) over the live contacts, in contact_sort_idx
    # order
    for i_island in range(n_islands):
        island_state.contact_slices.n_items[i_island, i_b] = 0
    for i_c_ in range(n_contacts - i_c_live_start):
        i_c = collider_state.contact_sort_idx[i_c_live_start + i_c_, i_b]
        i_island = func_contact_island(i_c, i_b, island_state, collider_state)
        if i_island >= 0:
            island_state.contact_slices.n_items[i_island, i_b] = island_state.contact_slices.n_items[i_island, i_b] + 1
    i_c_start = 0
    for i_island in range(n_islands):
        island_state.contact_slices.start[i_island, i_b] = i_c_start
        island_state.contact_slices.next_idx[i_island, i_b] = i_c_start
        i_c_start = i_c_start + island_state.contact_slices.n_items[i_island, i_b]
    for i_c_ in range(n_contacts - i_c_live_start):
        i_c = collider_state.contact_sort_idx[i_c_live_start + i_c_, i_b]
        i_island = func_contact_island(i_c, i_b, island_state, collider_state)
        if i_island >= 0:
            i_c_next = island_state.contact_slices.next_idx[i_island, i_b]
            island_state.contacts_idx[i_c_next, i_b] = i_c
            island_state.contact_slices.next_idx[i_island, i_b] = i_c_next + 1

    # The per-island scratch rows live side by side: island i_island's slots start where the earlier islands' end
    i_t_start = 0
    for i_island in range(n_islands):
        i_c_start = island_state.contact_slices.start[i_island, i_b]
        n_contacts_island = island_state.contact_slices.n_items[i_island, i_b]

        # Island-local tree slots, in ascending tree order
        n_trees_island = 0
        for i_t in range(n_trees):
            if island_state.trees_island_idx[i_t, i_b] == i_island:
                island_state.rcm_trees_slot_idx[i_t, i_b] = n_trees_island
                n_trees_island = n_trees_island + 1

        # Reordering cannot shrink the envelope of at most two trees; keep the ascending build order there so small
        # islands stay bit-identical to the unordered path (and the common tiny-island case costs nothing).
        if n_trees_island > 2:
            # Contact degree per tree (duplicate contacts inflate degrees, which only biases the tie-break)
            for i_t_ in range(n_trees_island):
                island_state.rcm_trees_degree[i_t_start + i_t_, i_b] = 0
                island_state.rcm_trees_is_ordered[i_t_start + i_t_, i_b] = False
            for i_c_ in range(n_contacts_island):
                i_c = island_state.contacts_idx[i_c_start + i_c_, i_b]
                i_ta_, i_tb_ = func_contact_tree_slots(i_c, i_b, island_state, collider_state, rigid_info)
                if i_ta_ >= 0 and i_tb_ >= 0 and i_ta_ != i_tb_:
                    island_state.rcm_trees_degree[i_t_start + i_ta_, i_b] = (
                        island_state.rcm_trees_degree[i_t_start + i_ta_, i_b] + 1
                    )
                    island_state.rcm_trees_degree[i_t_start + i_tb_, i_b] = (
                        island_state.rcm_trees_degree[i_t_start + i_tb_, i_b] + 1
                    )

            # Cuthill-McKee: BFS from the lowest-degree unordered tree, appending each frontier sorted by degree. Every
            # tree is expanded once, in visit order, a new BFS seeding whenever the expansion catches up with the trees
            # ordered so far.
            n_trees_ordered = 0
            for i_t_rank_ in range(n_trees_island):
                if i_t_rank_ == n_trees_ordered:
                    i_t_seed_ = -1
                    for i_t_ in range(n_trees_island):
                        if not island_state.rcm_trees_is_ordered[i_t_start + i_t_, i_b] and (
                            i_t_seed_ == -1
                            or island_state.rcm_trees_degree[i_t_start + i_t_, i_b]
                            < island_state.rcm_trees_degree[i_t_start + i_t_seed_, i_b]
                        ):
                            i_t_seed_ = i_t_
                    island_state.rcm_trees_sort_idx[i_t_start + n_trees_ordered, i_b] = i_t_seed_
                    island_state.rcm_trees_is_ordered[i_t_start + i_t_seed_, i_b] = True
                    n_trees_ordered = n_trees_ordered + 1
                i_t_ = island_state.rcm_trees_sort_idx[i_t_start + i_t_rank_, i_b]
                k_t_start = n_trees_ordered
                for i_c_ in range(n_contacts_island):
                    i_c = island_state.contacts_idx[i_c_start + i_c_, i_b]
                    i_ta_, i_tb_ = func_contact_tree_slots(i_c, i_b, island_state, collider_state, rigid_info)
                    j_t_ = -1
                    if i_ta_ == i_t_ and i_tb_ >= 0:
                        j_t_ = i_tb_
                    elif i_tb_ == i_t_ and i_ta_ >= 0:
                        j_t_ = i_ta_
                    if j_t_ >= 0 and not island_state.rcm_trees_is_ordered[i_t_start + j_t_, i_b]:
                        # Insert into the current frontier keeping it sorted by ascending degree, the trees of higher
                        # degree moving one slot up
                        degree_j = island_state.rcm_trees_degree[i_t_start + j_t_, i_b]
                        k_t_ = n_trees_ordered
                        is_shifting = True
                        for _ in range(n_trees_ordered - k_t_start):
                            if is_shifting:
                                k_t_prev_ = island_state.rcm_trees_sort_idx[i_t_start + k_t_ - 1, i_b]
                                if island_state.rcm_trees_degree[i_t_start + k_t_prev_, i_b] > degree_j:
                                    island_state.rcm_trees_sort_idx[i_t_start + k_t_, i_b] = k_t_prev_
                                    k_t_ = k_t_ - 1
                                else:
                                    is_shifting = False
                        island_state.rcm_trees_sort_idx[i_t_start + k_t_, i_b] = j_t_
                        island_state.rcm_trees_is_ordered[i_t_start + j_t_, i_b] = True
                        n_trees_ordered = n_trees_ordered + 1

            # Rebuild dofs_idx with trees in REVERSE Cuthill-McKee order and each tree's dofs in leaves-to-root
            # (post-order) sequence (see dofs_postorder_idx in rigid/data.py). The per-slot tree scan is
            # O(n_trees_island * n_trees), dominated by the BFS neighbor sweep above (O(n_trees_island *
            # n_contacts_island)), so it is not worth a per-slot tree buffer. The list leaves build order, so the sweeps
            # read it.
            island_state.dof_range_start[i_island, i_b] = -1
            i_d_island_start = island_state.dof_slices.start[i_island, i_b]
            i_d_next = i_d_island_start
            for i_t_ in range(n_trees_island):
                j_t_ = island_state.rcm_trees_sort_idx[i_t_start + (n_trees_island - 1 - i_t_), i_b]
                for i_t in range(n_trees):
                    if (
                        island_state.trees_island_idx[i_t, i_b] == i_island
                        and island_state.rcm_trees_slot_idx[i_t, i_b] == j_t_
                    ):
                        i_d_tree_start = rigid_info.trees_dof_start[i_t]
                        for i_d_ in range(rigid_info.trees_n_dofs[i_t]):
                            i_d = rigid_info.dofs_postorder_idx[i_d_tree_start + i_d_]
                            island_state.dofs_idx[i_d_next, i_b] = i_d
                            island_state.dofs_slot_idx[i_d, i_b] = i_d_next - i_d_island_start
                            i_d_next = i_d_next + 1
        i_t_start = i_t_start + n_trees_island


@qd.func
def func_build_islands(
    dyn_state: DynState,
    island_state: IslandState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Build the island partition of every env.

    Where the cooperative kernels run, a block serves each env and its lanes build the partition together, elsewhere one
    thread per env builds it (see func_build_islands_per_env). Waking a struck sleeper promotes its kept contacts among
    the live ones (see func_promote_woken_contacts_per_env). A single-island scene writes its partition outright
    (func_build_single_island_per_env), off the CPU skyline path and in every env where nothing sleeps. Where the solve
    factors its islands by size class, each env then lists its islands in the factor work-lists of the constraint
    solver (see func_append_factor_worklist_per_island).
    """
    B = island_state.n_islands.shape[0]
    N_LANES = qd.static(32 if rigid_config.enable_cooperative_constraint_kernels else 1)
    # Under hibernation the trivial partition serves the envs where nothing sleeps, the full build the others
    has_trivial_partition = qd.static(rigid_config.is_single_island and not rigid_config.sparse_solve)
    has_factor_worklists = qd.static(rigid_config.enable_tiled_island_seed and not rigid_config.is_single_island)
    if qd.static(has_factor_worklists):
        # The per-env appends below count from zero
        N_CLASSES = qd.static(
            len(island_tile_caps(rigid_config.island_tile_cap_first, rigid_config.island_tile_cap_last))
        )
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_class in range(N_CLASSES):
            constraint_state.island.factor_worklist_n_islands[i_class] = 0
    if qd.static(rigid_config.enable_cooperative_constraint_kernels):
        qd.loop_config(name="build_islands", block_dim=N_LANES)
    else:
        qd.loop_config(name="build_islands", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_b, tid in qd.ndrange(B, N_LANES):
        if qd.static(has_trivial_partition):
            is_partition_trivial = True
            if qd.static(rigid_config.use_hibernation):
                is_partition_trivial = rigid_info.n_awake_dofs[i_b] >= dyn_state.dofs.is_hibernated.shape[0]
            if is_partition_trivial:
                func_build_single_island_per_env(i_b, tid, island_state, rigid_info, rigid_config)
            else:
                if qd.static(rigid_config.use_hibernation):
                    func_build_islands_per_env(
                        i_b, tid, dyn_state, island_state, collider_state, dyn_info, rigid_info, rigid_config
                    )
        else:
            func_build_islands_per_env(
                i_b, tid, dyn_state, island_state, collider_state, dyn_info, rigid_info, rigid_config
            )
        if qd.static(rigid_config.sparse_solve and not has_trivial_partition):
            func_reorder_island_dofs_per_env(i_b, island_state, collider_state, rigid_info)
        if qd.static(has_factor_worklists):
            n_islands = island_state.n_islands[i_b]
            for i_chunk_ in range((n_islands + N_LANES - 1) // N_LANES):
                i_island = i_chunk_ * N_LANES + tid
                if i_island < n_islands:
                    func_append_factor_worklist_per_island(i_b, i_island, island_state, constraint_state, rigid_config)


@qd.kernel(fastcache=True)
def kernel_build_islands(
    dyn_state: DynState,
    island_state: IslandState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Run func_build_islands on its own, outside the substep graph that captures it."""
    func_build_islands(dyn_state, island_state, collider_state, constraint_state, dyn_info, rigid_info, rigid_config)
