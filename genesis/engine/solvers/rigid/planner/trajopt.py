import numpy as np

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.simt as su
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from genesis.utils.sdf import SDFInfo

from .collision import (
    func_dof_limit,
    func_knot_cost_gradient,
    func_place_spheres,
    func_planner_fk,
    func_pose_cost,
    func_proxy_collision_cost_or_grad,
)
from .data import (
    N_NOISE_KNOTS,
    PlannerEntityInfo,
    PlannerState,
    PlannerWorldState,
)


def build_noise_basis(n_knots):
    """Build smooth Gaussian bump basis over the knot axis with clamped boundary rows zeroed."""
    t = np.linspace(0.0, 1.0, n_knots)
    centers = np.linspace(0.0, 1.0, N_NOISE_KNOTS + 2)[1:-1]
    width = 1.0 / (N_NOISE_KNOTS + 1)
    basis = np.exp(-0.5 * ((t[:, None] - centers[None, :]) / width) ** 2)
    basis[0] = 0.0
    basis[-1] = 0.0
    scale = basis.sum(axis=1).max()
    return (basis / scale).astype(gs.np_float)


def build_smooth_precond(n_knots, w_vel, w_acc, w_jerk, w_posture):
    """Build exact inverse of the interior-knot smoothness Hessian for preconditioned L-BFGS."""
    eye = np.eye(n_knots)
    d1 = np.diff(eye, n=1, axis=0)
    d2 = np.diff(eye, n=2, axis=0)
    d3 = np.diff(eye, n=3, axis=0)
    hess = 2.0 * (w_vel * (d1.T @ d1) + w_acc * (d2.T @ d2) + w_jerk * (d3.T @ d3) + w_posture * eye)
    precond = np.zeros((n_knots, n_knots))
    precond[1:-1, 1:-1] = np.linalg.inv(hess[1:-1, 1:-1])
    return precond.astype(gs.np_float)


@qd.func
def func_is_knot_clamped(i_w: int, n_knots: int):
    """Return whether a knot is a fixed boundary endpoint."""
    return i_w == 0 or i_w == n_knots - 1


@qd.func
def func_trajectory_cost(
    i_c: int,
    i_b: int,
    tid: int,
    i_wk: int,
    qpos_cols: qd.Tensor,
    dyn_state: DynState,
    planner_world: PlannerWorldState,
    planner_state: PlannerState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    planner_config: qd.template(),
):
    """Evaluate one trial trajectory cost cooperatively across the lanes of a thread block.

    Each lane evaluates its stride of knots on its own scratch column and sums partial costs across the block so every
    lane receives the bit-identical total cost.
    """
    BLOCK_DIM = qd.static(planner_config.block_dim)
    LOG2_BLOCK_DIM = qd.static(planner_config.log2_block_dim)
    n_knots = planner_info.n_knots[None]
    n_qs = planner_info.n_qs[None]
    n_knot_chunks = (n_knots + BLOCK_DIM - 1) // BLOCK_DIM
    w_vel = planner_info.w_vel[None]
    w_acc = planner_info.w_acc[None]
    w_jerk = planner_info.w_jerk[None]
    w_lim = planner_info.w_lim[None]
    w_posture = planner_info.w_posture[None]
    eps_act = planner_info.eps_act[None]
    cost = gs.qd_float(0.0)

    for i_chunk_ in range(n_knot_chunks):
        i_w = i_chunk_ * BLOCK_DIM + tid
        if i_w < n_knots:
            swp = gs.qd_float(0.0)
            dq_inf = gs.qd_float(0.0)
            for i_q in range(n_qs):
                q = qpos_cols[i_q, i_c, i_w]
                planner_state.fk.eval_qpos[i_q, i_wk] = q
                if i_w > 0:
                    dq_prev = qd.abs(q - qpos_cols[i_q, i_c, i_w - 1])
                    swp = qd.max(swp, 0.5 * planner_info.dofs_reach[i_q] * dq_prev)
                    dq_inf = qd.max(dq_inf, dq_prev)
                if i_w < n_knots - 1:
                    dq_next = qd.abs(qpos_cols[i_q, i_c, i_w + 1] - q)
                    swp = qd.max(swp, 0.5 * planner_info.dofs_reach[i_q] * dq_next)
                    dq_inf = qd.max(dq_inf, dq_next)
            swp = qd.min(swp, eps_act)

            func_planner_fk(
                i_wk,
                i_wk,
                i_b,
                planner_state.fk.eval_qpos,
                planner_state.fk.eval_links_pos,
                planner_state.fk.eval_links_quat,
                planner_state.fk.eval_joints_xanchor,
                planner_state.fk.eval_joints_xaxis,
                dyn_state,
                dyn_info,
                rigid_info,
                planner_info,
                rigid_config,
            )
            func_place_spheres(
                i_wk,
                i_b,
                planner_state.fk.eval_links_pos,
                planner_state.fk.eval_links_quat,
                planner_state.fk.eval_spheres_pos,
                planner_info,
            )
            cost = cost + func_proxy_collision_cost_or_grad(
                i_wk,
                i_c,
                i_w,
                i_b,
                swp,
                dq_inf,
                planner_state.fk.eval_links_pos,
                planner_state.fk.eval_links_quat,
                planner_state.fk.eval_joints_xanchor,
                planner_state.fk.eval_joints_xaxis,
                planner_state.fk.eval_spheres_pos,
                planner_state.traj.grad,
                planner_world,
                dyn_info,
                rigid_info,
                sdf_info,
                planner_info,
                rigid_config,
                collider_config,
                planner_config,
                compute_grad=False,
            )

            frac = qd.cast(i_w, gs.qd_float) / qd.cast(n_knots - 1, gs.qd_float)
            for i_q in range(n_qs):
                if not planner_info.dofs_is_locked[i_q, i_b]:
                    q = qpos_cols[i_q, i_c, i_w]
                    if i_w < n_knots - 1:
                        vel = qpos_cols[i_q, i_c, i_w + 1] - q
                        cost = cost + w_vel * vel**2
                    if 1 <= i_w < n_knots - 1:
                        acc = qpos_cols[i_q, i_c, i_w - 1] - 2.0 * q + qpos_cols[i_q, i_c, i_w + 1]
                        cost = cost + w_acc * acc**2
                    if 1 <= i_w < n_knots - 2:
                        jerk = (
                            qpos_cols[i_q, i_c, i_w + 2]
                            - 3.0 * qpos_cols[i_q, i_c, i_w + 1]
                            + 3.0 * q
                            - qpos_cols[i_q, i_c, i_w - 1]
                        )
                        cost = cost + w_jerk * jerk**2
                    lim = func_dof_limit(i_q, i_b, dyn_info, planner_info, rigid_config)
                    over = q - lim[1]
                    under = lim[0] - q
                    if over > 0.0:
                        cost = cost + w_lim * over**2
                    if under > 0.0:
                        cost = cost + w_lim * under**2
                    ref = (
                        planner_info.qpos_start[i_q, i_b]
                        + (planner_info.qpos_goal[i_q, i_b] - planner_info.qpos_start[i_q, i_b]) * frac
                    )
                    cost = cost + w_posture * (q - ref) ** 2

            if planner_info.has_pose_goal[None] and i_w == n_knots - 1:
                cost = cost + func_pose_cost(
                    i_wk,
                    i_b,
                    planner_state.fk.eval_links_pos,
                    planner_state.fk.eval_links_quat,
                    planner_info,
                )

    if qd.static(BLOCK_DIM > 1):
        cost = su.qd_block_sum(cost, LOG2_BLOCK_DIM)
    return cost


@qd.func
def func_candidate_cost_gradient(
    i_c: int,
    i_b: int,
    tid: int,
    i_wk: int,
    dyn_state: DynState,
    planner_world: PlannerWorldState,
    planner_state: PlannerState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    planner_config: qd.template(),
):
    """Compute forward kinematics (FK), total cost, and analytic gradient for one candidate across the block.

    Returns the total trajectory cost on every lane with the full gradient visible across the block and boundary knots
    zeroed.
    """
    BLOCK_DIM = qd.static(planner_config.block_dim)
    LOG2_BLOCK_DIM = qd.static(planner_config.log2_block_dim)
    n_knots = planner_info.n_knots[None]
    n_qs = planner_info.n_qs[None]
    n_knot_chunks = (n_knots + BLOCK_DIM - 1) // BLOCK_DIM

    for i_chunk_ in range(n_knot_chunks):
        i_w = i_chunk_ * BLOCK_DIM + tid
        if i_w < n_knots:
            i_col = i_c * n_knots + i_w
            for i_q in range(n_qs):
                planner_state.fk.eval_qpos[i_q, i_wk] = planner_state.traj.qpos[i_q, i_c, i_w]
            func_planner_fk(
                i_col,
                i_wk,
                i_b,
                planner_state.fk.eval_qpos,
                planner_state.fk.links_pos,
                planner_state.fk.links_quat,
                planner_state.fk.joints_xanchor,
                planner_state.fk.joints_xaxis,
                dyn_state,
                dyn_info,
                rigid_info,
                planner_info,
                rigid_config,
            )
            func_place_spheres(
                i_col,
                i_b,
                planner_state.fk.links_pos,
                planner_state.fk.links_quat,
                planner_state.fk.spheres_pos,
                planner_info,
            )
    if qd.static(BLOCK_DIM > 1):
        qd.simt.block.sync()

    cost = gs.qd_float(0.0)
    for i_chunk_ in range(n_knot_chunks):
        i_w = i_chunk_ * BLOCK_DIM + tid
        if i_w < n_knots:
            i_col = i_c * n_knots + i_w
            func_knot_cost_gradient(
                i_c,
                i_w,
                i_col,
                i_b,
                planner_world,
                planner_state,
                dyn_info,
                rigid_info,
                sdf_info,
                planner_info,
                rigid_config,
                collider_config,
                planner_config,
            )
            if func_is_knot_clamped(i_w, n_knots):
                for i_q in range(n_qs):
                    planner_state.traj.grad[i_q, i_c, i_w] = 0.0
            cost = cost + planner_state.traj.cost_wp[i_c, i_w]

    if qd.static(BLOCK_DIM > 1):
        cost = su.qd_block_sum(cost, LOG2_BLOCK_DIM)
        qd.simt.block.sync()
    return cost


@qd.func
def func_seed_trajectories(
    envs_idx: qd.types.ndarray(),
    planner_state: PlannerState,
    dyn_info: DynInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
):
    """Seed unseeded unsolved environments with straight-line and smooth-noise candidate trajectories."""
    n_noise = planner_info.mppi_noise_basis.shape[1]
    n_knots = planner_state.traj.qpos.shape[2]
    n_qs = planner_state.traj.qpos.shape[0]
    n_seeds = planner_state.traj.cost.shape[0] // planner_state.envs_is_solved.shape[0]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_c in range(envs_idx.shape[0] * n_seeds):
        i_b = envs_idx[i_c // n_seeds]
        if not planner_state.envs_is_solved[i_b] and not planner_state.envs_is_seeded[i_b]:
            seed_key = planner_info.seed_key[None]
            i_pass = planner_state.pass_idx[None]
            i_s = i_c % n_seeds
            for i_w in range(n_knots):
                alpha = qd.cast(i_w, gs.qd_float) / qd.cast(n_knots - 1, gs.qd_float)
                for i_q in range(n_qs):
                    q_start = planner_info.qpos_start[i_q, i_b]
                    q_goal = planner_info.qpos_goal[i_q, i_b]
                    q = q_start
                    if i_w == n_knots - 1:
                        q = q_goal
                    elif i_w > 0:
                        q = q_start * (1.0 - alpha) + q_goal * alpha
                        if i_s > 0 and not planner_info.dofs_is_locked[i_q, i_b]:
                            delta = gs.qd_float(0.0)
                            for i_k in range(n_noise):
                                key = i_k * n_qs + i_q
                                delta = delta + (
                                    planner_info.mppi_noise_basis[i_w, i_k]
                                    * gu.qd_hash_randn(seed_key, i_c, key, i_pass)
                                )
                            q = q + 0.5 * delta
                        lim = func_dof_limit(i_q, i_b, dyn_info, planner_info, rigid_config)
                        q = qd.math.clamp(q, lim[0], lim[1])
                    planner_state.traj.qpos[i_q, i_c, i_w] = q
            planner_state.cands_is_active[i_c] = True

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        if not planner_state.envs_is_solved[i_b]:
            planner_state.envs_is_seeded[i_b] = True


@qd.func
def func_seed_trajectories_from_rrt(
    envs_idx: qd.types.ndarray(),
    n_waves_left: qd.types.ndarray(qd.i32, ndim=0),
    planner_state: PlannerState,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
):
    """Transplant connected Rapidly-exploring Random Tree (RRT) polylines into candidate trajectories and advance waves."""
    n_knots = planner_state.traj.qpos.shape[2]
    n_qs = planner_state.traj.qpos.shape[0]
    n_total_cands = planner_state.traj.cost.shape[0]
    n_total_envs = planner_state.envs_is_solved.shape[0]
    n_trees = planner_state.rrt.is_done.shape[0]
    n_pool = planner_state.rrt.is_done.shape[1]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_slot in range(n_pool):
        n_seeds = n_total_cands // n_total_envs
        i_env_offset = planner_state.rrt_wave_offset[None]
        i_b_ = i_env_offset + i_slot
        if planner_state.pass_idx[None] >= 1 and i_b_ < envs_idx.shape[0]:
            i_b = envs_idx[i_b_]
            if not planner_state.envs_is_solved[i_b] and planner_state.envs_is_seeded[i_b]:
                n_conn = gs.qd_int(0)
                for i_tree in range(n_trees):
                    if (
                        planner_state.rrt.is_done[i_tree, i_slot]
                        and planner_state.rrt.n_path_nodes[i_tree, i_slot] >= 2
                    ):
                        n_conn = n_conn + 1
                if n_conn > 0:
                    for i_s in range(n_seeds):
                        target = i_s % n_conn
                        i_tree_sel = gs.qd_int(0)
                        n_seen = gs.qd_int(0)
                        for i_tree in range(n_trees):
                            if (
                                planner_state.rrt.is_done[i_tree, i_slot]
                                and planner_state.rrt.n_path_nodes[i_tree, i_slot] >= 2
                            ):
                                if n_seen == target:
                                    i_tree_sel = i_tree
                                n_seen = n_seen + 1
                        n_path = planner_state.rrt.n_path_nodes[i_tree_sel, i_slot]
                        i_c = i_b_ * n_seeds + i_s

                        total = gs.qd_float(0.0)
                        for i_seg in range(n_path - 1):
                            d_sq = gs.qd_float(0.0)
                            for i_q in range(n_qs):
                                diff = (
                                    planner_state.rrt.path[i_q, i_tree_sel, i_slot, i_seg + 1]
                                    - planner_state.rrt.path[i_q, i_tree_sel, i_slot, i_seg]
                                )
                                d_sq = d_sq + diff**2
                            total = total + qd.sqrt(d_sq)

                        for i_q in range(n_qs):
                            q_start = planner_state.rrt.path[i_q, i_tree_sel, i_slot, 0]
                            q_goal = planner_state.rrt.path[i_q, i_tree_sel, i_slot, n_path - 1]
                            planner_state.traj.qpos[i_q, i_c, 0] = q_start
                            planner_state.traj.qpos[i_q, i_c, n_knots - 1] = q_goal

                        if n_path <= n_knots:
                            n_extra = n_knots - n_path
                            i_w = 1
                            n_placed = 0
                            acc = gs.qd_float(0.0)
                            for i_seg in range(n_path - 1):
                                d_sq = gs.qd_float(0.0)
                                for i_q in range(n_qs):
                                    diff = (
                                        planner_state.rrt.path[i_q, i_tree_sel, i_slot, i_seg + 1]
                                        - planner_state.rrt.path[i_q, i_tree_sel, i_slot, i_seg]
                                    )
                                    d_sq = d_sq + diff**2
                                acc = acc + qd.sqrt(d_sq) * qd.cast(n_extra, gs.qd_float) / qd.max(total, 1e-9)
                                n_sub = gs.qd_int(qd.floor(acc)) - n_placed
                                if i_seg == n_path - 2:
                                    n_sub = n_extra - n_placed
                                n_placed = n_placed + n_sub
                                for i_sub in range(n_sub):
                                    t = qd.cast(i_sub + 1, gs.qd_float) / qd.cast(n_sub + 1, gs.qd_float)
                                    for i_q in range(n_qs):
                                        q_a = planner_state.rrt.path[i_q, i_tree_sel, i_slot, i_seg]
                                        q_b = planner_state.rrt.path[i_q, i_tree_sel, i_slot, i_seg + 1]
                                        planner_state.traj.qpos[i_q, i_c, i_w] = q_a * (1.0 - t) + q_b * t
                                    i_w = i_w + 1
                                if i_seg < n_path - 2:
                                    for i_q in range(n_qs):
                                        planner_state.traj.qpos[i_q, i_c, i_w] = planner_state.rrt.path[
                                            i_q, i_tree_sel, i_slot, i_seg + 1
                                        ]
                                    i_w = i_w + 1
                        else:
                            i_seg = 0
                            s_cum = gs.qd_float(0.0)
                            seg_len = gs.qd_float(0.0)
                            for i_w in range(1, n_knots - 1):
                                s_tgt = total * qd.cast(i_w, gs.qd_float) / qd.cast(n_knots - 1, gs.qd_float)
                                is_advancing = True
                                while is_advancing:
                                    seg_len = gs.qd_float(0.0)
                                    for i_q in range(n_qs):
                                        diff = (
                                            planner_state.rrt.path[i_q, i_tree_sel, i_slot, i_seg + 1]
                                            - planner_state.rrt.path[i_q, i_tree_sel, i_slot, i_seg]
                                        )
                                        seg_len = seg_len + diff**2
                                    seg_len = qd.sqrt(seg_len)
                                    if i_seg < n_path - 2 and s_cum + seg_len < s_tgt:
                                        s_cum = s_cum + seg_len
                                        i_seg = i_seg + 1
                                    else:
                                        is_advancing = False
                                t = (s_tgt - s_cum) / qd.max(seg_len, 1e-9)
                                for i_q in range(n_qs):
                                    q_a = planner_state.rrt.path[i_q, i_tree_sel, i_slot, i_seg]
                                    q_b = planner_state.rrt.path[i_q, i_tree_sel, i_slot, i_seg + 1]
                                    planner_state.traj.qpos[i_q, i_c, i_w] = q_a * (1.0 - t) + q_b * t
                        planner_state.cands_is_active[i_c] = True

                    # Keep seed 0 as the unrefined certified polyline
                    i_c_base = i_b_ * n_seeds
                    planner_state.cands_is_active[i_c_base] = False
                    planner_state.traj.cost[i_c_base] = 1e30

    for _ in range(1):
        if planner_state.pass_idx[None] >= 1:
            next_offset = planner_state.rrt_wave_offset[None] + n_pool
            planner_state.rrt_wave_offset[None] = next_offset
            n_waves_left[()] = 1 if next_offset < envs_idx.shape[0] else 0
        else:
            n_waves_left[()] = 0


@qd.func
def func_optimize(
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    planner_world: PlannerWorldState,
    planner_state: PlannerState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    planner_config: qd.template(),
):
    """Run lane-parallel Model Predictive Path Integral (MPPI) warm start and limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) refinement.

    Each candidate runs on one thread block with each lane owning a strided subset of knots. All MPPI rollouts, L-BFGS
    two-loop recursions, dot products, trial line-search steps, and history updates are sharded across lanes with
    subgroup reductions.
    """
    BLOCK_DIM = qd.static(planner_config.block_dim)
    LOG2_BLOCK_DIM = qd.static(planner_config.log2_block_dim)
    MAX_KNOTS = qd.static(32)
    MAX_KNOT_CHUNKS = qd.static((MAX_KNOTS + BLOCK_DIM - 1) // BLOCK_DIM)
    MAX_NOISE = qd.static(6)
    MAX_PARTICLES = qd.static(8)
    M_HIST = qd.static(5)

    n_knots = planner_state.traj.qpos.shape[2]
    n_qs = planner_state.traj.qpos.shape[0]
    n_seeds = planner_state.traj.cost.shape[0] // planner_state.envs_is_solved.shape[0]
    n_cand = envs_idx.shape[0] * n_seeds
    n_knot_chunks = (n_knots + BLOCK_DIM - 1) // BLOCK_DIM

    qd.loop_config(serialize=qd.static(planner_config.serialize), block_dim=BLOCK_DIM)
    for i_c, tid in qd.ndrange(n_cand, BLOCK_DIM):
        if planner_state.cands_is_active[i_c]:
            seed_key = planner_info.seed_key[None]
            n_particles = qd.min(planner_info.mppi_n_particles[None], MAX_PARTICLES)
            n_ls_trials = planner_info.ls_n_trials[None]
            i_phase_start = 1 if (planner_state.pass_idx[None] >= 1 or (i_c % n_seeds) == 0) else 0
            i_b = envs_idx[i_c // n_seeds]
            i_wk = i_c * BLOCK_DIM + tid
            costs = qd.Vector.zero(gs.qd_float, MAX_PARTICLES)
            cost = gs.qd_float(0.0)
            n_hist = gs.qd_int(0)
            i_hist_next = gs.qd_int(0)
            n_stall = gs.qd_int(0)

            for i_phase in range(i_phase_start, 2):
                if i_phase == 1:
                    cost = func_candidate_cost_gradient(
                        i_c,
                        i_b,
                        tid,
                        i_wk,
                        dyn_state,
                        planner_world,
                        planner_state,
                        dyn_info,
                        rigid_info,
                        sdf_info,
                        planner_info,
                        rigid_config,
                        collider_config,
                        planner_config,
                    )
                    n_hist = 0
                    i_hist_next = 0
                    n_stall = 0

                n_iters = planner_info.mppi_n_iters[None]
                if i_phase == 1:
                    n_iters = planner_info.lbfgs_n_iters[None]

                for i_iter in range(n_iters):
                    if i_phase == 1 and n_stall >= 4:
                        break

                    anneal = gs.qd_float(0.0)
                    jitter = gs.qd_float(0.0)
                    dot_gd = gs.qd_float(0.0)
                    cost_best = cost
                    alpha_best = gs.qd_float(0.0)
                    n_trials = n_particles
                    alphas = qd.Vector.zero(gs.qd_float, M_HIST)

                    if i_phase == 0:
                        anneal = planner_info.mppi_anneal[None] ** i_iter
                    else:
                        if n_hist > 0:
                            # Lane-sharded L-BFGS two-loop recursion: each lane owns its knots i_w
                            for i_chunk_ in range(n_knot_chunks):
                                i_w = i_chunk_ * BLOCK_DIM + tid
                                if i_w < n_knots:
                                    for i_q in range(n_qs):
                                        planner_state.traj.dir_traj[i_q, i_c, i_w] = planner_state.traj.grad[
                                            i_q, i_c, i_w
                                        ]

                            for i_h_ in range(n_hist):
                                i_h = (i_hist_next - 1 - i_h_) % M_HIST
                                dot_sd = gs.qd_float(0.0)
                                for i_chunk_ in range(n_knot_chunks):
                                    i_w = i_chunk_ * BLOCK_DIM + tid
                                    if i_w < n_knots:
                                        for i_q in range(n_qs):
                                            dot_sd = dot_sd + (
                                                planner_state.traj.dqpos_hist[i_h, i_q, i_c, i_w]
                                                * planner_state.traj.dir_traj[i_q, i_c, i_w]
                                            )
                                if qd.static(BLOCK_DIM > 1):
                                    dot_sd = su.qd_block_sum(dot_sd, LOG2_BLOCK_DIM)
                                alpha_h = planner_state.traj.rho_hist[i_h, i_c] * dot_sd
                                alphas[i_h] = alpha_h
                                for i_chunk_ in range(n_knot_chunks):
                                    i_w = i_chunk_ * BLOCK_DIM + tid
                                    if i_w < n_knots:
                                        for i_q in range(n_qs):
                                            planner_state.traj.dir_traj[i_q, i_c, i_w] = (
                                                planner_state.traj.dir_traj[i_q, i_c, i_w]
                                                - alpha_h * planner_state.traj.dgrad_hist[i_h, i_q, i_c, i_w]
                                            )

                            if qd.static(BLOCK_DIM > 1):
                                qd.simt.block.sync()
                            i_h = (i_hist_next - 1) % M_HIST
                            dot_sy = gs.qd_float(0.0)
                            dot_ypy = gs.qd_float(0.0)
                            for i_chunk_ in range(n_knot_chunks):
                                i_w = i_chunk_ * BLOCK_DIM + tid
                                if i_w < n_knots:
                                    for i_q in range(n_qs):
                                        y_val = planner_state.traj.dgrad_hist[i_h, i_q, i_c, i_w]
                                        py_val = gs.qd_float(0.0)
                                        for j_w in range(n_knots):
                                            py_val = py_val + (
                                                planner_info.smooth_precond[i_w, j_w]
                                                * planner_state.traj.dgrad_hist[i_h, i_q, i_c, j_w]
                                            )
                                        dot_sy = dot_sy + planner_state.traj.dqpos_hist[i_h, i_q, i_c, i_w] * y_val
                                        dot_ypy = dot_ypy + y_val * py_val
                            if qd.static(BLOCK_DIM > 1):
                                dot_sy = su.qd_block_sum(dot_sy, LOG2_BLOCK_DIM)
                                dot_ypy = su.qd_block_sum(dot_ypy, LOG2_BLOCK_DIM)
                            gamma = qd.math.clamp(dot_sy / qd.max(dot_ypy, 1e-12), 1e-4, 1e2)
                            for i_q in range(n_qs):
                                if qd.static(BLOCK_DIM >= MAX_KNOTS):
                                    p_val = gs.qd_float(0.0)
                                    if tid < n_knots:
                                        for j_w in range(n_knots):
                                            p_val = p_val + (
                                                planner_info.smooth_precond[tid, j_w]
                                                * planner_state.traj.dir_traj[i_q, i_c, j_w]
                                            )
                                    qd.simt.block.sync()
                                    if tid < n_knots:
                                        planner_state.traj.dir_traj[i_q, i_c, tid] = p_val * gamma
                                else:
                                    p_dir = qd.Vector.zero(gs.qd_float, MAX_KNOT_CHUNKS)
                                    for i_chunk_ in range(n_knot_chunks):
                                        i_w = i_chunk_ * BLOCK_DIM + tid
                                        if i_w < n_knots:
                                            p_val = gs.qd_float(0.0)
                                            for j_w in range(n_knots):
                                                p_val = p_val + (
                                                    planner_info.smooth_precond[i_w, j_w]
                                                    * planner_state.traj.dir_traj[i_q, i_c, j_w]
                                                )
                                            p_dir[i_chunk_] = p_val * gamma
                                    if qd.static(BLOCK_DIM > 1):
                                        qd.simt.block.sync()
                                    for i_chunk_ in range(n_knot_chunks):
                                        i_w = i_chunk_ * BLOCK_DIM + tid
                                        if i_w < n_knots:
                                            planner_state.traj.dir_traj[i_q, i_c, i_w] = p_dir[i_chunk_]

                            for i_h_ in range(n_hist):
                                i_h = (i_hist_next - n_hist + i_h_) % M_HIST
                                dot_yd = gs.qd_float(0.0)
                                for i_chunk_ in range(n_knot_chunks):
                                    i_w = i_chunk_ * BLOCK_DIM + tid
                                    if i_w < n_knots:
                                        for i_q in range(n_qs):
                                            dot_yd = dot_yd + (
                                                planner_state.traj.dgrad_hist[i_h, i_q, i_c, i_w]
                                                * planner_state.traj.dir_traj[i_q, i_c, i_w]
                                            )
                                if qd.static(BLOCK_DIM > 1):
                                    dot_yd = su.qd_block_sum(dot_yd, LOG2_BLOCK_DIM)
                                beta_h = planner_state.traj.rho_hist[i_h, i_c] * dot_yd
                                for i_chunk_ in range(n_knot_chunks):
                                    i_w = i_chunk_ * BLOCK_DIM + tid
                                    if i_w < n_knots:
                                        for i_q in range(n_qs):
                                            planner_state.traj.dir_traj[i_q, i_c, i_w] = (
                                                planner_state.traj.dir_traj[i_q, i_c, i_w]
                                                + (alphas[i_h] - beta_h)
                                                * planner_state.traj.dqpos_hist[i_h, i_q, i_c, i_w]
                                            )

                            for i_chunk_ in range(n_knot_chunks):
                                i_w = i_chunk_ * BLOCK_DIM + tid
                                if i_w < n_knots:
                                    for i_q in range(n_qs):
                                        dot_gd = dot_gd + (
                                            planner_state.traj.grad[i_q, i_c, i_w]
                                            * planner_state.traj.dir_traj[i_q, i_c, i_w]
                                        )
                            if qd.static(BLOCK_DIM > 1):
                                dot_gd = su.qd_block_sum(dot_gd, LOG2_BLOCK_DIM)
                            if dot_gd <= 0.0:
                                n_hist = 0
                                i_hist_next = 0

                        if n_hist == 0:
                            # Smoothness-Hessian preconditioned step capped at 0.5 rad max knot step
                            dir_inf = gs.qd_float(0.0)
                            dot_gp = gs.qd_float(0.0)
                            for i_chunk_ in range(n_knot_chunks):
                                i_w = i_chunk_ * BLOCK_DIM + tid
                                if i_w < n_knots:
                                    for i_q in range(n_qs):
                                        p_val = gs.qd_float(0.0)
                                        for j_w in range(n_knots):
                                            p_val = p_val + (
                                                planner_info.smooth_precond[i_w, j_w]
                                                * planner_state.traj.grad[i_q, i_c, j_w]
                                            )
                                        planner_state.traj.dir_traj[i_q, i_c, i_w] = p_val
                                        dir_inf = qd.max(dir_inf, qd.abs(p_val))
                                        dot_gp = dot_gp + planner_state.traj.grad[i_q, i_c, i_w] * p_val
                            if qd.static(BLOCK_DIM > 1):
                                dir_inf = su.qd_block_max(dir_inf)
                                dot_gp = su.qd_block_sum(dot_gp, LOG2_BLOCK_DIM)
                            scale_sd = 1.0 / qd.max(1.0, 2.0 * dir_inf)
                            dot_gd = scale_sd * dot_gp
                            if scale_sd < 1.0:
                                for i_chunk_ in range(n_knot_chunks):
                                    i_w = i_chunk_ * BLOCK_DIM + tid
                                    if i_w < n_knots:
                                        for i_q in range(n_qs):
                                            planner_state.traj.dir_traj[i_q, i_c, i_w] = (
                                                planner_state.traj.dir_traj[i_q, i_c, i_w] * scale_sd
                                            )

                        jitter = 0.8 + 0.4 * gu.qd_hash01(seed_key, i_c, i_iter, 12345)
                        n_trials = n_ls_trials

                    # Shared trial scoring loop for both MPPI particles and L-BFGS line-search trials
                    for i_trial in range(n_trials):
                        alpha = gs.qd_float(0.0)
                        if i_phase == 0:
                            for i_q in range(n_qs):
                                coeffs = qd.Vector.zero(gs.qd_float, MAX_NOISE)
                                if i_trial > 0 and not planner_info.dofs_is_locked[i_q, i_b]:
                                    for i_k in qd.static(range(MAX_NOISE)):
                                        key = ((i_iter * MAX_PARTICLES + i_trial) * MAX_NOISE + i_k) * n_qs + i_q
                                        coeffs[i_k] = gu.qd_hash_randn(seed_key, i_c, key, 0)
                                lim = func_dof_limit(i_q, i_b, dyn_info, planner_info, rigid_config)
                                sigma_step = anneal * qd.min(0.15 * (lim[1] - lim[0]), 0.5)
                                lo = lim[0]
                                hi = lim[1]
                                for i_chunk_ in range(n_knot_chunks):
                                    i_w = i_chunk_ * BLOCK_DIM + tid
                                    if i_w < n_knots:
                                        q = planner_state.traj.qpos[i_q, i_c, i_w]
                                        if not func_is_knot_clamped(i_w, n_knots):
                                            delta = gs.qd_float(0.0)
                                            for i_k in qd.static(range(MAX_NOISE)):
                                                delta = delta + planner_info.mppi_noise_basis[i_w, i_k] * coeffs[i_k]
                                            q = qd.math.clamp(q + delta * sigma_step, lo, hi)
                                        planner_state.traj.trial_qpos[i_q, i_c, i_w] = q
                        else:
                            alpha = planner_info.ls_ladder[i_trial] * jitter
                            for i_chunk_ in range(n_knot_chunks):
                                i_w = i_chunk_ * BLOCK_DIM + tid
                                if i_w < n_knots:
                                    is_clamped = func_is_knot_clamped(i_w, n_knots)
                                    for i_q in range(n_qs):
                                        q = planner_state.traj.qpos[i_q, i_c, i_w]
                                        if not is_clamped:
                                            lim = func_dof_limit(i_q, i_b, dyn_info, planner_info, rigid_config)
                                            q = qd.math.clamp(
                                                q - alpha * planner_state.traj.dir_traj[i_q, i_c, i_w],
                                                lim[0],
                                                lim[1],
                                            )
                                        planner_state.traj.trial_qpos[i_q, i_c, i_w] = q

                        if qd.static(BLOCK_DIM > 1):
                            qd.simt.block.sync()
                        cost_trial = func_trajectory_cost(
                            i_c,
                            i_b,
                            tid,
                            i_wk,
                            planner_state.traj.trial_qpos,
                            dyn_state,
                            planner_world,
                            planner_state,
                            dyn_info,
                            rigid_info,
                            sdf_info,
                            planner_info,
                            rigid_config,
                            collider_config,
                            planner_config,
                        )
                        if i_phase == 0:
                            costs[i_trial] = cost_trial
                        else:
                            if cost_trial < cost_best:
                                cost_best = cost_trial
                                alpha_best = alpha
                            if cost_trial <= cost - 1e-4 * alpha * dot_gd:
                                break

                    if i_phase == 0:
                        cost_min = costs[0]
                        cost_mean = gs.qd_float(0.0)
                        for i_p in range(n_particles):
                            cost_min = qd.min(cost_min, costs[i_p])
                            cost_mean = cost_mean + costs[i_p]
                        cost_mean = cost_mean / qd.cast(n_particles, gs.qd_float)
                        beta = 0.5 * (cost_mean - cost_min) + 1e-6
                        weight_sum = gs.qd_float(0.0)
                        exps = qd.Vector.zero(gs.qd_float, MAX_PARTICLES)
                        for i_p in range(n_particles):
                            exps[i_p] = qd.exp(-(costs[i_p] - cost_min) / beta)
                            weight_sum = weight_sum + exps[i_p]

                        # Accumulate the weighted perturbation only for the knots this lane owns
                        for i_q in range(n_qs):
                            if not planner_info.dofs_is_locked[i_q, i_b]:
                                coeffs_mean = qd.Vector.zero(gs.qd_float, MAX_NOISE)
                                for i_p in range(1, n_particles):
                                    weight = exps[i_p] / weight_sum
                                    for i_k in qd.static(range(MAX_NOISE)):
                                        key = ((i_iter * MAX_PARTICLES + i_p) * MAX_NOISE + i_k) * n_qs + i_q
                                        coeffs_mean[i_k] = coeffs_mean[i_k] + weight * gu.qd_hash_randn(
                                            seed_key, i_c, key, 0
                                        )
                                lim = func_dof_limit(i_q, i_b, dyn_info, planner_info, rigid_config)
                                sigma_step = anneal * qd.min(0.15 * (lim[1] - lim[0]), 0.5)
                                lo = lim[0]
                                hi = lim[1]
                                for i_chunk_ in range(n_knot_chunks):
                                    i_w = i_chunk_ * BLOCK_DIM + tid
                                    if i_w < n_knots and not func_is_knot_clamped(i_w, n_knots):
                                        delta = gs.qd_float(0.0)
                                        for i_k in qd.static(range(MAX_NOISE)):
                                            delta = delta + planner_info.mppi_noise_basis[i_w, i_k] * coeffs_mean[i_k]
                                        planner_state.traj.qpos[i_q, i_c, i_w] = qd.math.clamp(
                                            planner_state.traj.qpos[i_q, i_c, i_w] + delta * sigma_step, lo, hi
                                        )
                        if qd.static(BLOCK_DIM > 1):
                            qd.simt.block.sync()
                    else:
                        if alpha_best <= 0.0:
                            n_hist = 0
                            i_hist_next = 0
                            n_stall = n_stall + 1
                        else:
                            if cost - cost_best < 1e-4 * qd.max(cost, 1.0):
                                n_stall = n_stall + 1
                            else:
                                n_stall = 0
                            for i_chunk_ in range(n_knot_chunks):
                                i_w = i_chunk_ * BLOCK_DIM + tid
                                if i_w < n_knots:
                                    is_clamped = func_is_knot_clamped(i_w, n_knots)
                                    for i_q in range(n_qs):
                                        q_prev = planner_state.traj.qpos[i_q, i_c, i_w]
                                        planner_state.traj.qpos_prev[i_q, i_c, i_w] = q_prev
                                        planner_state.traj.grad_prev[i_q, i_c, i_w] = planner_state.traj.grad[
                                            i_q, i_c, i_w
                                        ]
                                        if not is_clamped:
                                            lim = func_dof_limit(i_q, i_b, dyn_info, planner_info, rigid_config)
                                            planner_state.traj.qpos[i_q, i_c, i_w] = qd.math.clamp(
                                                q_prev - alpha_best * planner_state.traj.dir_traj[i_q, i_c, i_w],
                                                lim[0],
                                                lim[1],
                                            )
                            if qd.static(BLOCK_DIM > 1):
                                qd.simt.block.sync()

                            cost = func_candidate_cost_gradient(
                                i_c,
                                i_b,
                                tid,
                                i_wk,
                                dyn_state,
                                planner_world,
                                planner_state,
                                dyn_info,
                                rigid_info,
                                sdf_info,
                                planner_info,
                                rigid_config,
                                collider_config,
                                planner_config,
                            )

                            i_slot = i_hist_next % M_HIST
                            dot_sy = gs.qd_float(0.0)
                            for i_chunk_ in range(n_knot_chunks):
                                i_w = i_chunk_ * BLOCK_DIM + tid
                                if i_w < n_knots:
                                    for i_q in range(n_qs):
                                        dq = (
                                            planner_state.traj.qpos[i_q, i_c, i_w]
                                            - planner_state.traj.qpos_prev[i_q, i_c, i_w]
                                        )
                                        dgrad = (
                                            planner_state.traj.grad[i_q, i_c, i_w]
                                            - planner_state.traj.grad_prev[i_q, i_c, i_w]
                                        )
                                        planner_state.traj.dqpos_hist[i_slot, i_q, i_c, i_w] = dq
                                        planner_state.traj.dgrad_hist[i_slot, i_q, i_c, i_w] = dgrad
                                        dot_sy = dot_sy + dq * dgrad
                            if qd.static(BLOCK_DIM > 1):
                                dot_sy = su.qd_block_sum(dot_sy, LOG2_BLOCK_DIM)
                            if dot_sy > 1e-10:
                                if tid == 0:
                                    planner_state.traj.rho_hist[i_slot, i_c] = 1.0 / dot_sy
                                if qd.static(BLOCK_DIM > 1):
                                    qd.simt.block.sync()
                                i_hist_next = i_hist_next + 1
                                n_hist = qd.min(n_hist + 1, M_HIST)

            if tid == 0:
                planner_state.traj.cost[i_c] = cost
