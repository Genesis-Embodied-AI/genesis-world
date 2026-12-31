"""The model, state, and compile-time configuration of the rigid motion planner."""

from enum import IntFlag

import quadrants as qd

from genesis.engine.solvers.rigid.collider.data import GJKState
from genesis.engine.solvers.rigid.collider.mpr import MPRState
from genesis.utils.data import ENVS, Config, Data, DataKind, Size, field


class PLANNER_FLAG(IntFlag):
    """Per-candidate certification failure bits (0 marks a certified feasible trajectory)."""

    COLLISION = 1
    JOINT_LIMIT = 2
    GOAL_TOL = 4
    GOAL_IN_COLLISION = 8


# Fixed algorithmic dimensions shared by host setup and kernels
N_KNOTS = 32
N_SEEDS = 8
N_NOISE_KNOTS = 6
N_MPPI_PARTICLES = 8
N_LBFGS_HIST = 5
N_LS_TRIALS = 8
N_RRT_TREES = 2
N_RRT_NODES = 2048
N_RRT_PATH = 64
N_RRT_POOL_MAX = 256
N_GOAL_RESTARTS = 128

# Named sizes of the planner arrays
WORLD_GEOMS = Size("world_geoms")
PLANNER_QS = Size("planner_qs")
PLANNER_LINKS = Size("planner_links")
PLANNER_JOINTS = Size("planner_joints")
PLANNER_GEOMS = Size("planner_geoms")
PLANNER_SPHERES = Size("planner_spheres")
ATTACH_SPHERES = Size("attach_spheres")
ATTACH_GEOMS = Size("attach_geoms")
ALL_SPHERES = PLANNER_SPHERES + ATTACH_SPHERES
ALL_GEOMS = PLANNER_GEOMS + ATTACH_GEOMS
SELF_LINK_PAIRS = Size("self_link_pairs")
SELF_SPHERE_PAIRS = Size("self_sphere_pairs")
SELF_GEOM_PAIRS = Size("self_geom_pairs")
EXCLUSIONS = Size("exclusions")
EXACT_EXCLUSIONS = Size("exact_exclusions")
KNOTS = Size("knots")
SEEDS = Size("seeds")
CANDIDATES = ENVS * SEEDS
EVAL_COLS = Size("eval_cols")
GOAL_COLS = Size("goal_cols")
NOISE_KNOTS = Size("noise_knots")
LBFGS_HIST = Size("lbfgs_hist")
LS_TRIALS = Size("ls_trials")
RRT_TREES = Size("rrt_trees")
RRT_NODES = Size("rrt_nodes")
RRT_PATH = Size("rrt_path")
RRT_POOL = Size("rrt_pool")


class PlannerConfig(Config):
    """Compile-time switches of the motion planner kernels."""

    # Lanes cooperating per candidate, edge, or tree (1 on CPU, 32 on GPU)
    block_dim: int
    # Whether to serialize outer planner loops (only when GS_PARA_LEVEL=0 is requested)
    serialize: bool
    # Whether collision checks and collision costs are disabled
    ignore_collision: bool
    # Whether any scene obstacle requires a grid SDF query
    has_sdf_obstacles: bool

    @property
    def log2_block_dim(self) -> int:
        return self.block_dim.bit_length() - 1


class PlannerWorldInfo(Data, kind=DataKind.CONSTANT, shape=(WORLD_GEOMS,)):
    """Static per-geom classification of solver geoms for fast world snapshots."""

    # Maximum metric distance of each geom's signed distance field (inf for analytic primitives)
    geoms_max_band: qd.Tensor = field(float)
    geoms_is_convex: qd.Tensor = field(bool)
    geoms_is_plane: qd.Tensor = field(bool)


class PlannerWorldState(Data, kind=DataKind.SCRATCH):
    """Frozen obstacle snapshot of one plan call, isolated from live solver state."""

    n_geoms: qd.Tensor = field(int, shape=())
    geoms_idx: qd.Tensor = field(int, shape=(WORLD_GEOMS,))
    geoms_pos: qd.Tensor = field((float, 3), shape=(WORLD_GEOMS, ENVS))
    geoms_quat: qd.Tensor = field((float, 4), shape=(WORLD_GEOMS, ENVS))
    geoms_aabb_min: qd.Tensor = field((float, 3), shape=(WORLD_GEOMS, ENVS))
    geoms_aabb_max: qd.Tensor = field((float, 3), shape=(WORLD_GEOMS, ENVS))
    geoms_max_band: qd.Tensor = field(float, shape=(WORLD_GEOMS,))
    geoms_is_convex: qd.Tensor = field(bool, shape=(WORLD_GEOMS,))
    geoms_is_plane: qd.Tensor = field(bool, shape=(WORLD_GEOMS,))
    geoms_is_active: qd.Tensor = field(bool, shape=(WORLD_GEOMS, ENVS))


class PlannerSpheres(Data, kind=DataKind.CONSTANT):
    """Conservative proxy spheres of the planned entity and its per-link bounding spheres."""

    link_idx: qd.Tensor = field(int, shape=(PLANNER_SPHERES,))
    pos_local: qd.Tensor = field((float, 3), shape=(PLANNER_SPHERES,))
    radius: qd.Tensor = field(float, shape=(PLANNER_SPHERES,))
    links_start: qd.Tensor = field(int, shape=(PLANNER_LINKS + 1,))
    links_bound_center_local: qd.Tensor = field((float, 3), shape=(PLANNER_LINKS,))
    links_bound_radius: qd.Tensor = field(float, shape=(PLANNER_LINKS,))


class PlannerGeoms(Data, kind=DataKind.CONSTANT):
    """Collision geoms of the planned entity for exact geometry certification."""

    geoms_idx: qd.Tensor = field(int, shape=(PLANNER_GEOMS,))
    link_idx: qd.Tensor = field(int, shape=(PLANNER_GEOMS,))
    offset_pos: qd.Tensor = field((float, 3), shape=(PLANNER_GEOMS,))
    offset_quat: qd.Tensor = field((float, 4), shape=(PLANNER_GEOMS,))
    bound_center_local: qd.Tensor = field((float, 3), shape=(PLANNER_GEOMS,))
    bound_radius: qd.Tensor = field(float, shape=(PLANNER_GEOMS,))
    links_start: qd.Tensor = field(int, shape=(PLANNER_LINKS + 1,))


class PlannerAttach(Data, kind=DataKind.INFO):
    """Rigidly attached held entities, both proxy spheres for optimization and exact geoms for certification."""

    n_spheres: qd.Tensor = field(int, shape=())
    spheres_link_idx: qd.Tensor = field(int, shape=(ATTACH_SPHERES, ENVS))
    spheres_pos_local: qd.Tensor = field((float, 3), shape=(ATTACH_SPHERES, ENVS))
    spheres_radius: qd.Tensor = field(float, shape=(ATTACH_SPHERES,))
    spheres_is_active: qd.Tensor = field(bool, shape=(ATTACH_SPHERES, ENVS))

    n_geoms: qd.Tensor = field(int, shape=())
    geoms_idx: qd.Tensor = field(int, shape=(ATTACH_GEOMS,))
    geoms_link_idx: qd.Tensor = field(int, shape=(ATTACH_GEOMS, ENVS))
    geoms_offset_pos: qd.Tensor = field((float, 3), shape=(ATTACH_GEOMS, ENVS))
    geoms_offset_quat: qd.Tensor = field((float, 4), shape=(ATTACH_GEOMS, ENVS))
    geoms_bound_center_local: qd.Tensor = field((float, 3), shape=(ATTACH_GEOMS, ENVS))
    geoms_bound_radius: qd.Tensor = field(float, shape=(ATTACH_GEOMS,))
    geoms_is_active: qd.Tensor = field(bool, shape=(ATTACH_GEOMS, ENVS))


class PlannerSelfPairs(Data, kind=DataKind.CONSTANT):
    """Valid self-collision pairs grouped by link pair, both sphere pairs and exact geom pairs."""

    n_link_pairs: qd.Tensor = field(int, shape=())
    n_sphere_pairs: qd.Tensor = field(int, shape=())
    n_geom_pairs: qd.Tensor = field(int, shape=())
    link_pairs_idx: qd.Tensor = field((int, 2), shape=(SELF_LINK_PAIRS,))
    link_pairs_sphere_start: qd.Tensor = field(int, shape=(SELF_LINK_PAIRS + 1,))
    sphere_pairs_idx: qd.Tensor = field((int, 2), shape=(SELF_SPHERE_PAIRS,))
    sphere_pairs_reach: qd.Tensor = field(float, shape=(SELF_SPHERE_PAIRS,))
    link_pairs_geom_start: qd.Tensor = field(int, shape=(SELF_LINK_PAIRS + 1,))
    geom_pairs_idx: qd.Tensor = field((int, 2), shape=(SELF_GEOM_PAIRS,))
    link_pairs_lca_idx: qd.Tensor = field(int, shape=(SELF_LINK_PAIRS,))


class PlannerExclusions(Data, kind=DataKind.SCRATCH):
    """Start and goal contact allowances, anchored to the boundary pose and ramped away at unit Lipschitz rate."""

    # Proxy-sphere world exclusions (indexed by [i_s, i_bound, i_b] bracket into packed list)
    n_world: qd.Tensor = field(int, shape=(ENVS,))
    world_range: qd.Tensor = field((int, 2), shape=(ALL_SPHERES, 2, ENVS))
    world_geom_idx: qd.Tensor = field(int, shape=(EXCLUSIONS, ENVS))
    world_sd: qd.Tensor = field(float, shape=(EXCLUSIONS, ENVS))
    world_anchor: qd.Tensor = field((float, 3), shape=(EXCLUSIONS, ENVS))

    # Proxy-sphere self exclusions (direct O(1) lookup by pair and boundary)
    self_offset: qd.Tensor = field(float, shape=(SELF_SPHERE_PAIRS, 2, ENVS))
    self_anchor: qd.Tensor = field((float, 3), shape=(SELF_SPHERE_PAIRS, 2, ENVS))

    # Exact-geom world exclusions (indexed by [i_gr, i_bound, i_b] bracket into packed list)
    n_exact_world: qd.Tensor = field(int, shape=(ENVS,))
    exact_world_range: qd.Tensor = field((int, 2), shape=(ALL_GEOMS, 2, ENVS))
    exact_world_geom_idx: qd.Tensor = field(int, shape=(EXACT_EXCLUSIONS, ENVS))
    exact_world_sd: qd.Tensor = field(float, shape=(EXACT_EXCLUSIONS, ENVS))
    exact_world_anchor_pos: qd.Tensor = field((float, 3), shape=(EXACT_EXCLUSIONS, ENVS))
    exact_world_anchor_quat: qd.Tensor = field((float, 4), shape=(EXACT_EXCLUSIONS, ENVS))

    # Exact-geom self exclusions (direct O(1) lookup by pair and boundary)
    exact_self_offset: qd.Tensor = field(float, shape=(SELF_GEOM_PAIRS, 2, ENVS))
    exact_self_anchor_pos: qd.Tensor = field((float, 3), shape=(SELF_GEOM_PAIRS, 2, ENVS))
    exact_self_anchor_quat: qd.Tensor = field((float, 4), shape=(SELF_GEOM_PAIRS, 2, ENVS))


class PlannerEntityInfo(Data, kind=DataKind.INFO):
    """Static geometry and per-plan configuration of one planned rigid entity."""

    # Entity offsets and dimensions
    entity_idx: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    link_start: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    joint_start: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    q_start: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    n_qs: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    n_links: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    n_spheres: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    n_geoms: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    n_knots: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    n_seeds: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)

    # Geometry and self-collision tables
    spheres: PlannerSpheres
    geoms: PlannerGeoms
    attach: PlannerAttach
    self_pairs: PlannerSelfPairs
    excl: PlannerExclusions

    # Reach bounds, link inertia weights, lock mask, and optimizer basis
    dofs_reach: qd.Tensor = field(float, shape=(PLANNER_QS,), kind=DataKind.CONSTANT)
    links_mass: qd.Tensor = field(float, shape=(PLANNER_LINKS,), kind=DataKind.CONSTANT)
    links_gyration_sq: qd.Tensor = field(float, shape=(PLANNER_LINKS,), kind=DataKind.CONSTANT)
    dofs_is_locked: qd.Tensor = field(bool, shape=(PLANNER_QS, ENVS))
    mppi_noise_basis: qd.Tensor = field(float, shape=(KNOTS, NOISE_KNOTS), kind=DataKind.CONSTANT)
    smooth_precond: qd.Tensor = field(float, shape=(KNOTS, KNOTS), kind=DataKind.CONSTANT)
    ls_ladder: qd.Tensor = field(float, shape=(LS_TRIALS,), kind=DataKind.CONSTANT)

    # Per-plan boundary conditions
    qpos_start: qd.Tensor = field(float, shape=(PLANNER_QS, ENVS))
    qpos_goal: qd.Tensor = field(float, shape=(PLANNER_QS, ENVS))
    goal_pos: qd.Tensor = field((float, 3), shape=(ENVS,))
    goal_quat: qd.Tensor = field((float, 4), shape=(ENVS,))
    goal_link_idx: qd.Tensor = field(int, shape=())
    has_pose_goal: qd.Tensor = field(bool, shape=())
    seed_key: qd.Tensor = field(int, shape=())

    # Cost weights, clearances, and algorithm constants
    w_obs: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    w_self: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    w_lim: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    w_vel: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    w_acc: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    w_jerk: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    w_posture: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    w_pose_pos: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    w_pose_rot: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    eps_act: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    eps_self: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    safety_margin: qd.Tensor = field(float, shape=())
    opt_margin: qd.Tensor = field(float, shape=())

    mppi_n_iters: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    mppi_n_particles: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    mppi_anneal: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    lbfgs_n_iters: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    ls_n_trials: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    rrt_n_iters: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    rrt_n_shortcut: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    rrt_n_stall_iters: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    rrt_steer_step: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    rrt_goal_bias: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    excl_depth_max: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    excl_contact_band: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    excl_anchor_slack: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    goal_real_pen_max: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    sweep_min_step: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    goal_ik_iters: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    goal_ik_damping: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    goal_ik_pos_tol: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    goal_ik_rot_tol: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    goal_ik_max_step: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    goal_tol_pos: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    goal_tol_rot: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)


class PlannerFK(Data, kind=DataKind.SCRATCH):
    """Per-column forward kinematics scratch isolated from the live rigid solver state."""

    # Trajectory-knot columns (indexed by i_c * n_knots + i_w) for gradient stencils
    links_pos: qd.Tensor = field((float, 3), shape=(PLANNER_LINKS, CANDIDATES * KNOTS))
    links_quat: qd.Tensor = field((float, 4), shape=(PLANNER_LINKS, CANDIDATES * KNOTS))
    joints_xanchor: qd.Tensor = field((float, 3), shape=(PLANNER_JOINTS, CANDIDATES * KNOTS))
    joints_xaxis: qd.Tensor = field((float, 3), shape=(PLANNER_JOINTS, CANDIDATES * KNOTS))
    spheres_pos: qd.Tensor = field((float, 3), shape=(ALL_SPHERES, CANDIDATES * KNOTS))

    # Per-worker evaluation columns (indexed by i_wk) for rollouts, validation, RRT, and goal IK
    eval_qpos: qd.Tensor = field(float, shape=(PLANNER_QS, EVAL_COLS))
    eval_links_pos: qd.Tensor = field((float, 3), shape=(PLANNER_LINKS, EVAL_COLS))
    eval_links_quat: qd.Tensor = field((float, 4), shape=(PLANNER_LINKS, EVAL_COLS))
    eval_joints_xanchor: qd.Tensor = field((float, 3), shape=(PLANNER_JOINTS, EVAL_COLS))
    eval_joints_xaxis: qd.Tensor = field((float, 3), shape=(PLANNER_JOINTS, EVAL_COLS))
    eval_spheres_pos: qd.Tensor = field((float, 3), shape=(ALL_SPHERES, EVAL_COLS))
    eval_link_travel: qd.Tensor = field(float, shape=(PLANNER_LINKS, EVAL_COLS))


class PlannerTraj(Data, kind=DataKind.SCRATCH):
    """Trajectory candidates, gradients, and limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) history."""

    qpos: qd.Tensor = field(float, shape=(PLANNER_QS, CANDIDATES, KNOTS))
    grad: qd.Tensor = field(float, shape=(PLANNER_QS, CANDIDATES, KNOTS))
    cost_wp: qd.Tensor = field(float, shape=(CANDIDATES, KNOTS))
    cost: qd.Tensor = field(float, shape=(CANDIDATES,))
    trial_qpos: qd.Tensor = field(float, shape=(PLANNER_QS, CANDIDATES, KNOTS))
    dir_traj: qd.Tensor = field(float, shape=(PLANNER_QS, CANDIDATES, KNOTS))
    qpos_prev: qd.Tensor = field(float, shape=(PLANNER_QS, CANDIDATES, KNOTS))
    grad_prev: qd.Tensor = field(float, shape=(PLANNER_QS, CANDIDATES, KNOTS))
    dqpos_hist: qd.Tensor = field(float, shape=(LBFGS_HIST, PLANNER_QS, CANDIDATES, KNOTS))
    dgrad_hist: qd.Tensor = field(float, shape=(LBFGS_HIST, PLANNER_QS, CANDIDATES, KNOTS))
    rho_hist: qd.Tensor = field(float, shape=(LBFGS_HIST, CANDIDATES))


class PlannerRRT(Data, kind=DataKind.SCRATCH):
    """Pooled bidirectional Rapidly-exploring Random Tree (RRT) scratch with nodes last for coalesced scans."""

    qpos: qd.Tensor = field(float, shape=(PLANNER_QS, RRT_TREES, RRT_POOL, RRT_NODES))
    parent_idx: qd.Tensor = field(int, shape=(RRT_TREES, RRT_POOL, RRT_NODES))
    n_nodes: qd.Tensor = field(int, shape=(2, RRT_TREES, RRT_POOL))
    is_done: qd.Tensor = field(bool, shape=(RRT_TREES, RRT_POOL))
    bridge_idx: qd.Tensor = field((int, 2), shape=(RRT_TREES, RRT_POOL))
    path: qd.Tensor = field(float, shape=(PLANNER_QS, RRT_TREES, RRT_POOL, RRT_PATH))
    n_path_nodes: qd.Tensor = field(int, shape=(RRT_TREES, RRT_POOL))
    trees_is_active: qd.Tensor = field(bool, shape=(RRT_POOL * RRT_TREES,))


class PlannerState(Data, kind=DataKind.SCRATCH):
    """All scratch buffers owned by one planned rigid entity."""

    fk: PlannerFK
    traj: PlannerTraj
    rrt: PlannerRRT
    gjk_state: GJKState
    mpr_state: MPRState

    # Candidate and environment certification state
    cands_is_active: qd.Tensor = field(bool, shape=(CANDIDATES,))
    cands_valid_flags: qd.Tensor = field(int, shape=(CANDIDATES,))
    cands_min_clearance: qd.Tensor = field(float, shape=(CANDIDATES,))
    envs_is_solved: qd.Tensor = field(bool, shape=(ENVS,))
    envs_is_seeded: qd.Tensor = field(bool, shape=(ENVS,))
    envs_is_goal_free: qd.Tensor = field(bool, shape=(ENVS,))
    envs_goal_resolve_score: qd.Tensor = field(float, shape=(ENVS,))
    pass_idx: qd.Tensor = field(int, shape=())

    # Cartesian goal IK restart outputs
    goal_qpos: qd.Tensor = field(float, shape=(PLANNER_QS, GOAL_COLS))
    goal_flags: qd.Tensor = field(int, shape=(GOAL_COLS,))
    goal_clearance: qd.Tensor = field(float, shape=(GOAL_COLS,))

    # Per-environment overflow error flags
    errno: qd.Tensor = field(int, shape=(ENVS,))

    # Compute-graph loop counters (0-D int32 ndarrays for qd.graph.do_while)
    n_attempts_left: qd.Tensor = field(qd.i32, shape=(), ndarray=True)
    n_attempts_left_next: qd.Tensor = field(int, shape=())
    n_waves_left: qd.Tensor = field(qd.i32, shape=(), ndarray=True)
    rrt_wave_offset: qd.Tensor = field(int, shape=())
