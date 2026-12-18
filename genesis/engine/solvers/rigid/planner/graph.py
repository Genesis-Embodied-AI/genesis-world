import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.simt as su
from genesis.engine.solvers.rigid.collider.data import ColliderState, GJKInfo
from genesis.engine.solvers.rigid.collider.mpr import MPRInfo
from genesis.engine.solvers.rigid.collider.support_field import SupportFieldInfo
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from genesis.utils.sdf import SDFInfo

from .collision import func_compute_link_travel, func_eval_exact_clearance, func_sample_dof_in_limit
from .data import PlannerEntityInfo, PlannerState, PlannerWorldState


@qd.func
def func_rrt_nearest(
    i_tree: int,
    i_slot: int,
    tid: int,
    i_node_base: int,
    i_wk_target: int,
    n_nodes: int,
    planner_state: PlannerState,
    planner_info: PlannerEntityInfo,
    planner_config: qd.template(),
):
    """Run a cooperative nearest-neighbor scan over a tree half with deterministic lowest-index tie-break.

    All lanes in the block stride across nodes in lockstep, reading coalesced addresses from rrt.qpos (nodes last), and
    reduce to the exact global minimum distance and lowest matching node index.
    """
    BLOCK_DIM = qd.static(planner_config.block_dim)
    n_qs = planner_info.n_qs[None]
    n_chunks = (n_nodes + BLOCK_DIM - 1) // BLOCK_DIM

    d_best = gs.qd_float(qd.math.inf)
    i_best = gs.qd_int(n_nodes)
    for i_chunk_ in range(n_chunks):
        i_n = i_chunk_ * BLOCK_DIM + tid
        if i_n < n_nodes:
            d_sq = gs.qd_float(0.0)
            i_node = i_node_base + i_n
            for i_q in range(n_qs):
                diff = (
                    planner_state.fk.eval_qpos[i_q, i_wk_target] - planner_state.rrt.qpos[i_q, i_tree, i_slot, i_node]
                )
                d_sq = d_sq + diff * diff
            if d_sq < d_best:
                d_best = d_sq
                i_best = i_n

    if qd.static(BLOCK_DIM > 1):
        d_global = su.qd_block_min(d_best)
        i_cand = i_best if d_best <= d_global else n_nodes
        i_best = su.qd_block_min(i_cand)
    return i_best


@qd.func
def func_is_rrt_edge_free(
    i_t: int,
    i_tree: int,
    i_slot: int,
    tid: int,
    i_b: int,
    i_node_from: int,
    i_node_to: int,
    margin: float,
    dyn_state: DynState,
    collider_state: ColliderState,
    planner_world: PlannerWorldState,
    planner_state: PlannerState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    gjk_info: GJKInfo,
    mpr_info: MPRInfo,
    support_field_info: SupportFieldInfo,
    sdf_info: SDFInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    planner_config: qd.template(),
):
    """Return whether a Rapidly-exploring Random Tree (RRT) edge is certified collision-free across the block.

    Partitions [0, 1] into one sub-interval per lane and advances each sub-interval with Lipschitz conservative
    advancement in lockstep rounds. Any lane detecting a collision terminates all lanes on that round.
    """
    BLOCK_DIM = qd.static(planner_config.block_dim)
    LOG2_BLOCK_DIM = qd.static(planner_config.log2_block_dim)
    n_qs = planner_info.n_qs[None]
    min_step = planner_info.sweep_min_step[None]
    i_wk = i_t * BLOCK_DIM + tid

    reach = gs.qd_float(0.0)
    for i_q in range(n_qs):
        dq = qd.abs(
            planner_state.rrt.qpos[i_q, i_tree, i_slot, i_node_to]
            - planner_state.rrt.qpos[i_q, i_tree, i_slot, i_node_from]
        )
        planner_state.fk.eval_qpos[i_q, i_wk] = dq
        reach = reach + planner_info.dofs_reach[i_q] * dq
    func_compute_link_travel(i_wk, i_b, planner_state, dyn_info, planner_info, rigid_config)

    inv_lanes = gs.qd_float(1.0 / float(BLOCK_DIM))
    t_lo = qd.cast(tid, gs.qd_float) * inv_lanes
    t_hi = qd.cast(tid + 1, gs.qd_float) * inv_lanes
    if tid == BLOCK_DIM - 1:
        t_hi = gs.qd_float(1.0)

    is_free_lane = True
    is_done_lane = False
    # Round 0 probes the sub-interval midpoint on GPU (all 32 lanes across the edge) or far endpoint on CPU
    is_first_round = True
    if reach <= 1e-9:
        if tid == 0:
            for i_q in range(n_qs):
                planner_state.fk.eval_qpos[i_q, i_wk] = planner_state.rrt.qpos[i_q, i_tree, i_slot, i_node_to]
            _, sd = func_eval_exact_clearance(
                i_wk,
                i_b,
                margin,
                0.0,
                dyn_state,
                collider_state,
                planner_world,
                planner_state,
                dyn_info,
                rigid_info,
                gjk_info,
                mpr_info,
                support_field_info,
                sdf_info,
                planner_info,
                rigid_config,
                collider_config,
                planner_config,
                check_static=True,
                need_depth=False,
            )
            is_free_lane = sd >= 0.0
        is_done_lane = True
    else:
        dt_floor = min_step / reach
        t_covered = t_lo
        is_free_all = True
        has_work = True
        while is_free_all and has_work:
            if not is_done_lane:
                t_probe = t_covered
                dt_cap = t_hi - t_covered
                if is_first_round:
                    if qd.static(BLOCK_DIM > 1):
                        t_probe = 0.5 * (t_lo + t_hi)
                        dt_cap = 0.5 * (t_hi - t_lo)
                    else:
                        t_probe = gs.qd_float(1.0)
                        dt_cap = gs.qd_float(1.0)
                for i_q in range(n_qs):
                    q_from = planner_state.rrt.qpos[i_q, i_tree, i_slot, i_node_from]
                    q_to = planner_state.rrt.qpos[i_q, i_tree, i_slot, i_node_to]
                    planner_state.fk.eval_qpos[i_q, i_wk] = q_from + t_probe * (q_to - q_from)
                dt_adv, sd = func_eval_exact_clearance(
                    i_wk,
                    i_b,
                    margin,
                    dt_cap,
                    dyn_state,
                    collider_state,
                    planner_world,
                    planner_state,
                    dyn_info,
                    rigid_info,
                    gjk_info,
                    mpr_info,
                    support_field_info,
                    sdf_info,
                    planner_info,
                    rigid_config,
                    collider_config,
                    planner_config,
                    is_first_round,
                    need_depth=False,
                )
                if sd < 0.0:
                    is_free_lane = False
                    is_done_lane = True
                elif is_first_round:
                    is_first_round = False
                    if qd.static(BLOCK_DIM > 1):
                        if dt_adv >= 0.5 * (t_hi - t_lo):
                            is_done_lane = True
                        else:
                            t_covered = t_lo
                    else:
                        t_hi = qd.max(0.0, 1.0 - dt_adv)
                        if t_hi <= 1e-7:
                            is_done_lane = True
                        else:
                            t_covered = gs.qd_float(0.0)
                elif dt_adv >= dt_cap:
                    is_done_lane = True
                else:
                    t_covered = t_covered + qd.max(dt_adv, dt_floor)
                    if t_covered >= t_hi - 1e-7:
                        is_done_lane = True

            if qd.static(BLOCK_DIM > 1):
                is_free_all = su.qd_block_all(is_free_lane)
                has_work = su.qd_block_any(not is_done_lane, LOG2_BLOCK_DIM)
            else:
                is_free_all = is_free_lane
                has_work = not is_done_lane

    is_free_agreed = is_free_lane
    if qd.static(BLOCK_DIM > 1):
        is_free_agreed = su.qd_block_all(is_free_lane)
    return is_free_agreed


@qd.func
def func_rrt_connect(
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    collider_state: ColliderState,
    planner_world: PlannerWorldState,
    planner_state: PlannerState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    gjk_info: GJKInfo,
    mpr_info: MPRInfo,
    support_field_info: SupportFieldInfo,
    sdf_info: SDFInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    planner_config: qd.template(),
):
    """Run cooperative batched bidirectional Rapidly-exploring Random Tree (RRT)-Connect with certified edges and shortcutting.

    Each tree pair runs on one thread block. Nearest-neighbor searches and continuous-time edge checks run cooperatively
    across all lanes of the block, while lane 0 commits tree mutations synchronized by block barriers.
    """
    BLOCK_DIM = qd.static(planner_config.block_dim)
    n_qs = planner_state.traj.qpos.shape[0]
    n_trees = planner_state.rrt.is_done.shape[0]
    n_pool = planner_state.rrt.is_done.shape[1]
    n_nodes_cap = planner_state.rrt.qpos.shape[3]
    n_path_max = planner_state.rrt.path.shape[3]
    n_pool_trees = planner_state.rrt.trees_is_active.shape[0]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_t in range(n_pool_trees):
        i_env_offset = planner_state.rrt_wave_offset[None]
        i_slot = i_t // n_trees
        i_b_ = i_env_offset + i_slot
        is_active = False
        if planner_state.pass_idx[None] >= 1 and i_b_ < envs_idx.shape[0]:
            i_b = envs_idx[i_b_]
            is_active = not planner_state.envs_is_solved[i_b] and planner_state.envs_is_seeded[i_b]
        planner_state.rrt.trees_is_active[i_t] = is_active

    qd.loop_config(serialize=qd.static(planner_config.serialize), block_dim=BLOCK_DIM)
    for i_t, tid in qd.ndrange(n_pool_trees, BLOCK_DIM):
        if planner_state.rrt.trees_is_active[i_t]:
            n_half = n_nodes_cap // 2
            n_grow_max = n_half - 2
            i_scratch = n_half - 2
            i_env_offset = planner_state.rrt_wave_offset[None]
            seed_key = planner_info.seed_key[None] + planner_state.pass_idx[None] * 7919
            margin = planner_info.safety_margin[None]
            n_iters = planner_info.rrt_n_iters[None]
            n_stall_max = planner_info.rrt_n_stall_iters[None]
            n_shortcut = planner_info.rrt_n_shortcut[None]
            steer_step = planner_info.rrt_steer_step[None]
            goal_bias = planner_info.rrt_goal_bias[None]
            i_slot = i_t // n_trees
            i_tree = i_t % n_trees
            i_b = envs_idx[i_env_offset + i_slot]
            i_draw_key = (i_env_offset + i_slot) * n_trees + i_tree
            # Lane 0's eval column stages the target sample for cooperative nearest-neighbor search
            i_wk_target = i_t * BLOCK_DIM

            # Continue existing trees unless empty, multi-wave pooled, or the Cartesian goal changed on this pass
            if tid == 0:
                EPS = rigid_info.EPS[None]
                is_fresh = planner_state.rrt.n_nodes[0, i_tree, i_slot] == 0 or envs_idx.shape[0] > n_pool
                for i_q in range(n_qs):
                    if (
                        qd.abs(planner_state.rrt.qpos[i_q, i_tree, i_slot, n_half] - planner_info.qpos_goal[i_q, i_b])
                        > EPS
                    ):
                        is_fresh = True
                if is_fresh:
                    for i_q in range(n_qs):
                        planner_state.rrt.qpos[i_q, i_tree, i_slot, 0] = planner_info.qpos_start[i_q, i_b]
                        planner_state.rrt.qpos[i_q, i_tree, i_slot, n_half] = planner_info.qpos_goal[i_q, i_b]
                    planner_state.rrt.parent_idx[i_tree, i_slot, 0] = -1
                    planner_state.rrt.parent_idx[i_tree, i_slot, n_half] = -1
                    planner_state.rrt.n_nodes[0, i_tree, i_slot] = 1
                    planner_state.rrt.n_nodes[1, i_tree, i_slot] = 1
                planner_state.rrt.is_done[i_tree, i_slot] = False
                planner_state.rrt.n_path_nodes[i_tree, i_slot] = 0
            if qd.static(BLOCK_DIM > 1):
                qd.simt.block.sync()

            i_side = gs.qd_int(0)
            i_iter = gs.qd_int(0)
            n_stall = gs.qd_int(0)
            n_path = gs.qd_int(0)
            i_cut = gs.qd_int(0)
            i_near = gs.qd_int(0)
            i_new = gs.qd_int(0)
            i_from = gs.qd_int(0)
            i_to = gs.qd_int(0)
            i_node_base = gs.qd_int(0)
            i_node_other = gs.qd_int(0)
            i_node_new = gs.qd_int(0)
            i_conn = gs.qd_int(0)
            i_cand = gs.qd_int(0)
            i_node_from = gs.qd_int(0)
            i_node_to = gs.qd_int(0)
            is_wanted = False
            is_growing = True
            is_shortcutting = False
            is_reaching = False
            is_both_full = False

            while is_growing or is_shortcutting:
                if is_growing and (
                    i_iter >= n_iters
                    or n_stall >= n_stall_max
                    or planner_state.rrt.is_done[i_tree, i_slot]
                    or is_both_full
                ):
                    is_growing = False
                    if planner_state.rrt.is_done[i_tree, i_slot]:
                        if tid == 0:
                            n_path_0 = gs.qd_int(0)
                            i_node = planner_state.rrt.bridge_idx[i_tree, i_slot][0]
                            while i_node != -1 and n_path_0 < n_path_max:
                                for i_q in range(n_qs):
                                    planner_state.rrt.path[i_q, i_tree, i_slot, n_path_0] = planner_state.rrt.qpos[
                                        i_q, i_tree, i_slot, i_node
                                    ]
                                n_path_0 = n_path_0 + 1
                                i_node = planner_state.rrt.parent_idx[i_tree, i_slot, i_node]
                            if i_node == -1:
                                for i_swap in range(n_path_0 // 2):
                                    for i_q in range(n_qs):
                                        tmp = planner_state.rrt.path[i_q, i_tree, i_slot, i_swap]
                                        planner_state.rrt.path[i_q, i_tree, i_slot, i_swap] = planner_state.rrt.path[
                                            i_q, i_tree, i_slot, n_path_0 - 1 - i_swap
                                        ]
                                        planner_state.rrt.path[i_q, i_tree, i_slot, n_path_0 - 1 - i_swap] = tmp
                                i_node = planner_state.rrt.bridge_idx[i_tree, i_slot][1]
                                while i_node != -1 and n_path_0 < n_path_max:
                                    for i_q in range(n_qs):
                                        planner_state.rrt.path[i_q, i_tree, i_slot, n_path_0] = planner_state.rrt.qpos[
                                            i_q, i_tree, i_slot, i_node
                                        ]
                                    n_path_0 = n_path_0 + 1
                                    i_node = planner_state.rrt.parent_idx[i_tree, i_slot, i_node]
                            if i_node != -1:
                                planner_state.rrt.is_done[i_tree, i_slot] = False
                                n_path_0 = 0
                            planner_state.rrt.n_path_nodes[i_tree, i_slot] = n_path_0
                        if qd.static(BLOCK_DIM > 1):
                            qd.simt.block.sync()
                        n_path = planner_state.rrt.n_path_nodes[i_tree, i_slot]
                        is_shortcutting = (
                            (planner_state.rrt.is_done[i_tree, i_slot] != 0) and i_cut < n_shortcut and n_path > 3
                        )

                is_wanted = False
                if is_growing:
                    i_node_base = i_side * n_half
                    i_node_other = (1 - i_side) * n_half

                    # Stage target sample in lane 0's eval column
                    if tid == 0:
                        if gu.qd_hash01(seed_key, i_draw_key, i_iter, 777) < goal_bias:
                            i_newest = i_node_other + planner_state.rrt.n_nodes[1 - i_side, i_tree, i_slot] - 1
                            for i_q in range(n_qs):
                                planner_state.fk.eval_qpos[i_q, i_wk_target] = planner_state.rrt.qpos[
                                    i_q, i_tree, i_slot, i_newest
                                ]
                        else:
                            for i_q in range(n_qs):
                                sample = gu.qd_hash01(seed_key, i_draw_key, i_iter, i_q)
                                q = func_sample_dof_in_limit(i_q, i_b, sample, dyn_info, planner_info, rigid_config)
                                if planner_info.dofs_is_locked[i_q, i_b]:
                                    q = planner_info.qpos_start[i_q, i_b]
                                planner_state.fk.eval_qpos[i_q, i_wk_target] = q
                    if qd.static(BLOCK_DIM > 1):
                        qd.simt.block.sync()

                    # Cooperative nearest-neighbor scan
                    n_side = planner_state.rrt.n_nodes[i_side, i_tree, i_slot]
                    i_near = func_rrt_nearest(
                        i_tree,
                        i_slot,
                        tid,
                        i_node_base,
                        i_wk_target,
                        n_side,
                        planner_state,
                        planner_info,
                        planner_config,
                    )

                    i_new = n_side
                    if i_new < n_grow_max:
                        i_node_new = i_node_base + i_new
                        if tid == 0:
                            d_inf = gs.qd_float(0.0)
                            for i_q in range(n_qs):
                                d_inf = qd.max(
                                    d_inf,
                                    qd.abs(
                                        planner_state.fk.eval_qpos[i_q, i_wk_target]
                                        - planner_state.rrt.qpos[i_q, i_tree, i_slot, i_node_base + i_near]
                                    ),
                                )
                            scale = qd.min(1.0, steer_step / qd.max(d_inf, 1e-9))
                            for i_q in range(n_qs):
                                q_near = planner_state.rrt.qpos[i_q, i_tree, i_slot, i_node_base + i_near]
                                planner_state.rrt.qpos[i_q, i_tree, i_slot, i_node_new] = q_near + scale * (
                                    planner_state.fk.eval_qpos[i_q, i_wk_target] - q_near
                                )
                        if qd.static(BLOCK_DIM > 1):
                            qd.simt.block.sync()
                        is_wanted = True
                elif is_shortcutting:
                    sample_0 = gu.qd_hash01(seed_key, i_draw_key, i_cut, 555)
                    sample_1 = gu.qd_hash01(seed_key, i_draw_key, i_cut, 556)
                    i_from = gs.qd_int(sample_0 * qd.cast(n_path - 3, gs.qd_float))
                    i_to = i_from + 2 + gs.qd_int(sample_1 * qd.cast(n_path - i_from - 3, gs.qd_float))
                    if tid == 0:
                        for i_q in range(n_qs):
                            planner_state.rrt.qpos[i_q, i_tree, i_slot, i_scratch] = planner_state.rrt.path[
                                i_q, i_tree, i_slot, i_from
                            ]
                            planner_state.rrt.qpos[i_q, i_tree, i_slot, i_scratch + 1] = planner_state.rrt.path[
                                i_q, i_tree, i_slot, i_to
                            ]
                    if qd.static(BLOCK_DIM > 1):
                        qd.simt.block.sync()
                    is_wanted = True

                is_connecting = False
                while is_wanted:
                    i_node_from = i_scratch
                    i_node_to = i_scratch + 1
                    if is_growing:
                        i_node_from = i_node_base + i_near
                        i_node_to = i_node_new
                        if is_connecting:
                            d_conn = gs.qd_float(0.0)
                            for i_q in range(n_qs):
                                d_conn = qd.max(
                                    d_conn,
                                    qd.abs(
                                        planner_state.rrt.qpos[i_q, i_tree, i_slot, i_node_new]
                                        - planner_state.rrt.qpos[i_q, i_tree, i_slot, i_conn]
                                    ),
                                )
                            is_reaching = d_conn <= steer_step
                            i_node_from = i_conn
                            if is_reaching:
                                i_node_to = i_node_new
                            else:
                                i_cand = planner_state.rrt.n_nodes[1 - i_side, i_tree, i_slot]
                                is_wanted = i_cand < n_grow_max
                                if is_wanted:
                                    i_node_to = i_node_other + i_cand
                                    if tid == 0:
                                        scale_conn = steer_step / d_conn
                                        for i_q in range(n_qs):
                                            q_conn = planner_state.rrt.qpos[i_q, i_tree, i_slot, i_conn]
                                            planner_state.rrt.qpos[i_q, i_tree, i_slot, i_node_to] = (
                                                q_conn
                                                + scale_conn
                                                * (planner_state.rrt.qpos[i_q, i_tree, i_slot, i_node_new] - q_conn)
                                            )
                                    if qd.static(BLOCK_DIM > 1):
                                        qd.simt.block.sync()

                    is_free = False
                    if is_wanted:
                        is_free = func_is_rrt_edge_free(
                            i_t,
                            i_tree,
                            i_slot,
                            tid,
                            i_b,
                            i_node_from,
                            i_node_to,
                            margin,
                            dyn_state,
                            collider_state,
                            planner_world,
                            planner_state,
                            dyn_info,
                            rigid_info,
                            gjk_info,
                            mpr_info,
                            support_field_info,
                            sdf_info,
                            planner_info,
                            rigid_config,
                            collider_config,
                            planner_config,
                        )
                    if is_free:
                        if not is_growing:
                            n_cut = i_to - i_from - 1
                            if tid == 0:
                                for i_n in range(i_from + 1, n_path - n_cut):
                                    for i_q in range(n_qs):
                                        planner_state.rrt.path[i_q, i_tree, i_slot, i_n] = planner_state.rrt.path[
                                            i_q, i_tree, i_slot, i_n + n_cut
                                        ]
                            if qd.static(BLOCK_DIM > 1):
                                qd.simt.block.sync()
                            n_path = n_path - n_cut
                        elif not is_connecting:
                            if tid == 0:
                                planner_state.rrt.parent_idx[i_tree, i_slot, i_node_new] = i_node_base + i_near
                                planner_state.rrt.n_nodes[i_side, i_tree, i_slot] = i_new + 1
                            if qd.static(BLOCK_DIM > 1):
                                qd.simt.block.sync()
                            n_stall = -1
                        elif is_reaching:
                            if tid == 0:
                                if i_side == 0:
                                    planner_state.rrt.bridge_idx[i_tree, i_slot] = qd.Vector(
                                        [i_node_new, i_conn], dt=gs.qd_int
                                    )
                                else:
                                    planner_state.rrt.bridge_idx[i_tree, i_slot] = qd.Vector(
                                        [i_conn, i_node_new], dt=gs.qd_int
                                    )
                                planner_state.rrt.is_done[i_tree, i_slot] = True
                            if qd.static(BLOCK_DIM > 1):
                                qd.simt.block.sync()
                        else:
                            if tid == 0:
                                planner_state.rrt.parent_idx[i_tree, i_slot, i_node_to] = i_conn
                                planner_state.rrt.n_nodes[1 - i_side, i_tree, i_slot] = i_cand + 1
                            if qd.static(BLOCK_DIM > 1):
                                qd.simt.block.sync()
                            i_conn = i_node_to
                            n_stall = -1

                    if not is_growing:
                        is_wanted = False
                    elif not is_connecting:
                        is_wanted = is_free
                        if is_wanted:
                            # Stage i_node_new in eval_qpos[:, i_wk_target] for cooperative nearest scan on other tree
                            if tid == 0:
                                for i_q in range(n_qs):
                                    planner_state.fk.eval_qpos[i_q, i_wk_target] = planner_state.rrt.qpos[
                                        i_q, i_tree, i_slot, i_node_new
                                    ]
                            if qd.static(BLOCK_DIM > 1):
                                qd.simt.block.sync()
                            n_other = planner_state.rrt.n_nodes[1 - i_side, i_tree, i_slot]
                            i_join = func_rrt_nearest(
                                i_tree,
                                i_slot,
                                tid,
                                i_node_other,
                                i_wk_target,
                                n_other,
                                planner_state,
                                planner_info,
                                planner_config,
                            )
                            i_conn = i_node_other + i_join
                            is_connecting = True
                    else:
                        is_wanted = is_free and not is_reaching

                if is_growing:
                    i_side = 1 - i_side
                    if planner_state.rrt.n_nodes[i_side, i_tree, i_slot] >= n_grow_max:
                        i_side = 1 - i_side
                        is_both_full = planner_state.rrt.n_nodes[i_side, i_tree, i_slot] >= n_grow_max
                    i_iter = i_iter + 1
                    n_stall = n_stall + 1
                elif is_shortcutting:
                    i_cut = i_cut + 1
                    is_shortcutting = i_cut < n_shortcut and n_path > 3

            if tid == 0:
                planner_state.rrt.n_path_nodes[i_tree, i_slot] = n_path
