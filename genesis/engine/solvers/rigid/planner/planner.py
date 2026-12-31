import dataclasses
import os
from typing import NamedTuple

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.collider.data import ColliderState, GJKInfo
from genesis.engine.solvers.rigid.collider.mpr import MPRInfo
from genesis.engine.solvers.rigid.collider.support_field import SupportFieldInfo
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from genesis.utils.data import namespace, opt_in
from genesis.utils.misc import qd_to_torch, tensor_to_array
from genesis.utils.sdf import SDF, SDFInfo

from .collision import (
    func_boundary_exclusions,
    func_resolve_goal,
    func_validate,
    kernel_detect_held_contacts,
    kernel_eval_em_arc,
)
from .data import (
    N_GOAL_RESTARTS,
    N_KNOTS,
    N_LBFGS_HIST,
    N_LS_TRIALS,
    N_MPPI_PARTICLES,
    N_NOISE_KNOTS,
    N_RRT_NODES,
    N_RRT_PATH,
    N_RRT_POOL_MAX,
    N_RRT_TREES,
    N_SEEDS,
    PLANNER_FLAG,
    PlannerConfig,
    PlannerEntityInfo,
    PlannerState,
    PlannerWorldInfo,
    PlannerWorldState,
)
from .graph import func_rrt_connect
from .retime import retime_trajectory
from .sphere_proxy import build_geom_sphere_proxy
from .trajopt import (
    build_noise_basis,
    build_smooth_precond,
    func_optimize,
    func_seed_trajectories,
    func_seed_trajectories_from_rrt,
)
from .world import kernel_snapshot_world

# Sphere proxy and default derivative limits
_N_MAX_SPHERES_PER_GEOM = 8
_SPHERE_PAD = 0.005
_DEFAULT_VEL_LIMIT = np.pi
_DEFAULT_ACC_LIMIT = 13.0

# Auto-grasp antipodal squeeze detection thresholds: 5 mm exact surface clearance covers PD finger tracking and
# contact compliance while rejecting adjacent non-grasped objects, and cos <= -0.5 requires >= 120 deg opposition.
_GRASP_CONTACT_TOL = 0.005
_GRASP_NORMAL_COS = -0.5

# Optimizer, RRT-Connect, and certification algorithm constants
_LS_LADDER = (1.0, 0.5, 0.2, 0.08, 0.03, 0.01, 0.003, 0.001)
_MPPI_N_ITERS = 10
_MPPI_ANNEAL = 0.7
_LBFGS_N_ITERS = 48
_LS_N_TRIALS = N_LS_TRIALS
_RRT_N_ITERS = 2400
_RRT_N_SHORTCUT = 24
_RRT_N_STALL_ITERS = 200
_RRT_STEER_STEP = 0.4
_RRT_GOAL_BIAS = 0.2
_EXCL_DEPTH_MAX = 0.05
_EXCL_CONTACT_BAND = 0.02
_EXCL_ANCHOR_SLACK = 0.02
_GOAL_REAL_PEN_MAX = 0.002
_SWEEP_MIN_STEP = 0.003
_GOAL_IK_ITERS = 20
_GOAL_IK_DAMPING = 0.01
_GOAL_IK_POS_TOL = 5e-4
_GOAL_IK_ROT_TOL = 5e-3
_GOAL_IK_MAX_STEP = 0.5
_GOAL_TOL_POS = 5e-3
_GOAL_TOL_ROT = 5e-2
_OPT_MARGIN_HEADROOM = 0.005
_ANALYTIC_GEOM_TYPES = (
    gs.GEOM_TYPE.SPHERE,
    gs.GEOM_TYPE.PLANE,
    gs.GEOM_TYPE.BOX,
    gs.GEOM_TYPE.CAPSULE,
    gs.GEOM_TYPE.CYLINDER,
)


@dataclasses.dataclass(frozen=True)
class PlannerPath:
    """Time-parametrized planned trajectory returned by RigidEntity.plan_path."""

    qpos: torch.Tensor
    """Waypoint joint configurations of shape [N, B, n_qs] or [N, n_qs]."""
    dofs_vel: torch.Tensor
    """Waypoint joint velocities of shape [N, B, n_qs] or [N, n_qs]."""
    dofs_acc: torch.Tensor
    """Waypoint joint accelerations of shape [N, B, n_qs] or [N, n_qs]."""
    dt: torch.Tensor
    """Per-environment waypoint spacing in seconds."""
    is_valid: torch.Tensor
    """Per-environment boolean mask marking trajectories certified collision-free at the requested margin."""


class _Attachment(NamedTuple):
    entity: object
    links_idx_local: torch.Tensor
    pos_offset: torch.Tensor
    quat_offset: torch.Tensor
    is_active: torch.Tensor
    is_all_active: bool


class _EntityContext(NamedTuple):
    planner_info: PlannerEntityInfo
    planner_state: PlannerState
    dofs_reach: torch.Tensor
    n_rrt_pool: int


@qd.func
def func_init_ladder(
    envs_idx: qd.types.ndarray(),
    n_attempts: int,
    n_attempts_left: qd.types.ndarray(qd.i32, ndim=0),
    planner_state: PlannerState,
    rigid_config: qd.template(),
):
    """Reset per-plan attempt ladder flags, graph loop counter, and pooled Rapidly-exploring Random Tree (RRT) scratch."""
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        planner_state.envs_is_solved[i_b] = False
        planner_state.envs_is_seeded[i_b] = False
        planner_state.envs_is_goal_free[i_b] = False
        planner_state.errno[i_b] = 0

    n_trees = planner_state.rrt.n_nodes.shape[1]
    n_pool = planner_state.rrt.n_nodes.shape[2]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_tree, i_slot in qd.ndrange(n_trees, n_pool):
        planner_state.rrt.n_nodes[0, i_tree, i_slot] = 0
        planner_state.rrt.n_nodes[1, i_tree, i_slot] = 0

    for _ in range(1):
        planner_state.pass_idx[None] = 0
        planner_state.n_attempts_left_next[None] = n_attempts
        n_attempts_left[()] = n_attempts


@qd.func
def func_init_rrt_waves(
    n_waves_left: qd.types.ndarray(qd.i32, ndim=0),
    planner_state: PlannerState,
):
    """Reset the Rapidly-exploring Random Tree (RRT)-Connect wave cursor before the inner graph wave loop."""
    for _ in range(1):
        planner_state.rrt_wave_offset[None] = 0
        n_waves_left[()] = 1 if planner_state.pass_idx[None] >= 1 else 0


@qd.func
def func_fold(
    envs_idx: qd.types.ndarray(),
    n_attempts_left: qd.types.ndarray(qd.i32, ndim=0),
    planner_state: PlannerState,
    rigid_config: qd.template(),
):
    """Mark solved environments, advance the attempt counter, and update the graph loop counter for early exit."""
    n_total_cands = planner_state.traj.cost.shape[0]
    n_total_envs = planner_state.envs_is_solved.shape[0]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_b_ in range(envs_idx.shape[0]):
        n_seeds = n_total_cands // n_total_envs
        i_b = envs_idx[i_b_]
        if not planner_state.envs_is_solved[i_b]:
            is_solved = False
            for i_s in range(n_seeds):
                if planner_state.cands_valid_flags[i_b_ * n_seeds + i_s] == 0:
                    is_solved = True
            if is_solved:
                planner_state.envs_is_solved[i_b] = True
                for i_s in range(n_seeds):
                    planner_state.cands_is_active[i_b_ * n_seeds + i_s] = False

    for _ in range(1):
        planner_state.pass_idx[None] = planner_state.pass_idx[None] + 1
        rem = planner_state.n_attempts_left_next[None] - 1
        planner_state.n_attempts_left_next[None] = rem
        has_work = False
        has_errno = False
        for i_b_ in range(envs_idx.shape[0]):
            i_b = envs_idx[i_b_]
            if not planner_state.envs_is_solved[i_b]:
                has_work = True
            if planner_state.errno[i_b] != 0:
                has_errno = True
        n_attempts_left[()] = rem if (has_work and not has_errno and rem > 0) else 0


@qd.kernel(fastcache=True)
def kernel_plan_direct(
    envs_idx: qd.types.ndarray(),
    n_attempts_left: qd.types.ndarray(qd.i32, ndim=0),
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
    has_pose_goal: qd.template(),
):
    """Run single-pass straight-line interpolation and joint-limit certification without collision checking."""
    func_init_ladder(envs_idx, 1, n_attempts_left, planner_state, rigid_config)
    if qd.static(has_pose_goal):
        func_resolve_goal(
            envs_idx,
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
    func_seed_trajectories(envs_idx, planner_state, dyn_info, planner_info, rigid_config)
    func_validate(
        envs_idx,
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


@qd.kernel(graph=True, fastcache=True)
def kernel_plan_graph(
    envs_idx: qd.types.ndarray(),
    n_attempts: int,
    n_attempts_left: qd.types.ndarray(qd.i32, ndim=0),
    n_waves_left: qd.types.ndarray(qd.i32, ndim=0),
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
    has_pose_goal: qd.template(),
):
    """Execute the full motion-planning attempt ladder as a single device-driven compute graph.

    Runs straight-line trajectory optimization on attempt 0 and escalates unsolved environments to pooled bidirectional
    Rapidly-exploring Random Tree (RRT)-Connect with limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS)
    refinement on subsequent attempts, exiting on device as soon as every environment certifies.
    """
    func_init_ladder(envs_idx, n_attempts, n_attempts_left, planner_state, rigid_config)
    if qd.static(not has_pose_goal):
        func_boundary_exclusions(
            envs_idx,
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
            include_goal=True,
        )
    while qd.graph.do_while(n_attempts_left):
        if qd.static(has_pose_goal):
            func_boundary_exclusions(
                envs_idx,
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
                include_goal=False,
            )
            func_resolve_goal(
                envs_idx,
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
            func_boundary_exclusions(
                envs_idx,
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
                include_goal=True,
            )
        func_seed_trajectories(envs_idx, planner_state, dyn_info, planner_info, rigid_config)
        func_init_rrt_waves(n_waves_left, planner_state)
        while qd.graph.do_while(n_waves_left):
            func_rrt_connect(
                envs_idx,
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
            func_seed_trajectories_from_rrt(envs_idx, n_waves_left, planner_state, planner_info, rigid_config)
        func_optimize(
            envs_idx,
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
        func_validate(
            envs_idx,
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
        func_fold(envs_idx, n_attempts_left, planner_state, rigid_config)


@qd.kernel(fastcache=True)
def kernel_set_plan_inputs(
    envs_idx: qd.types.ndarray(),
    goal_link_idx: int,
    seed_key: int,
    safety_margin: float,
    opt_margin: float,
    qpos_start: qd.types.ndarray(),
    qpos_goal: qd.types.ndarray(),
    goal_pos: qd.types.ndarray(),
    goal_quat: qd.types.ndarray(),
    dofs_is_locked: qd.types.ndarray(),
    planner_info: PlannerEntityInfo,
    has_pose_goal: bool,
    has_goal_pos: bool,
    has_goal_quat: bool,
):
    """Write per-plan scalars, boundary endpoints, pose goal, and degree of freedom (DOF) locks into planner info."""
    for _ in range(1):
        planner_info.goal_link_idx[None] = goal_link_idx
        planner_info.seed_key[None] = seed_key
        planner_info.has_pose_goal[None] = has_pose_goal
        planner_info.safety_margin[None] = safety_margin
        planner_info.opt_margin[None] = opt_margin
        planner_info.attach.n_spheres[None] = 0
        planner_info.attach.n_geoms[None] = 0
    for i_q, i_b in qd.ndrange(planner_info.dofs_is_locked.shape[0], planner_info.dofs_is_locked.shape[1]):
        planner_info.dofs_is_locked[i_q, i_b] = False
    for i_s, i_b in qd.ndrange(
        planner_info.attach.spheres_is_active.shape[0], planner_info.attach.spheres_is_active.shape[1]
    ):
        planner_info.attach.spheres_is_active[i_s, i_b] = False
    for i_g, i_b in qd.ndrange(
        planner_info.attach.geoms_is_active.shape[0], planner_info.attach.geoms_is_active.shape[1]
    ):
        planner_info.attach.geoms_is_active[i_g, i_b] = False
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        for i_q in range(qpos_start.shape[1]):
            planner_info.qpos_start[i_q, i_b] = qpos_start[i_b_, i_q]
            planner_info.qpos_goal[i_q, i_b] = qpos_goal[i_b_, i_q]
            planner_info.dofs_is_locked[i_q, i_b] = dofs_is_locked[i_b_, i_q] != 0
        if has_goal_pos:
            planner_info.goal_pos[i_b] = qd.Vector(
                [goal_pos[i_b_, 0], goal_pos[i_b_, 1], goal_pos[i_b_, 2]], dt=gs.qd_float
            )
        if has_goal_quat:
            planner_info.goal_quat[i_b] = qd.Vector(
                [goal_quat[i_b_, 0], goal_quat[i_b_, 1], goal_quat[i_b_, 2], goal_quat[i_b_, 3]], dt=gs.qd_float
            )


@qd.kernel(fastcache=True)
def kernel_set_plan_attachments(
    envs_idx: qd.types.ndarray(),
    n_as: int,
    n_ag: int,
    as_links: qd.types.ndarray(),
    as_pos: qd.types.ndarray(),
    as_rad: qd.types.ndarray(),
    as_active: qd.types.ndarray(),
    ag_idx: qd.types.ndarray(),
    ag_links: qd.types.ndarray(),
    ag_pos: qd.types.ndarray(),
    ag_quat: qd.types.ndarray(),
    ag_bcenter: qd.types.ndarray(),
    ag_brad: qd.types.ndarray(),
    ag_active: qd.types.ndarray(),
    planner_info: PlannerEntityInfo,
):
    """Write attached held-entity proxy spheres and exact geoms into planner info for the planned environments."""
    for _ in range(1):
        planner_info.attach.n_spheres[None] = n_as
        planner_info.attach.n_geoms[None] = n_ag
    for i_s in range(n_as):
        planner_info.attach.spheres_radius[i_s] = as_rad[i_s]
        for i_b_ in range(envs_idx.shape[0]):
            i_b = envs_idx[i_b_]
            planner_info.attach.spheres_link_idx[i_s, i_b] = as_links[i_s, i_b_]
            planner_info.attach.spheres_pos_local[i_s, i_b] = qd.Vector(
                [as_pos[i_s, i_b_, 0], as_pos[i_s, i_b_, 1], as_pos[i_s, i_b_, 2]], dt=gs.qd_float
            )
            planner_info.attach.spheres_is_active[i_s, i_b] = as_active[i_s, i_b_] != 0
    for i_g in range(n_ag):
        planner_info.attach.geoms_idx[i_g] = ag_idx[i_g]
        planner_info.attach.geoms_bound_radius[i_g] = ag_brad[i_g]
        for i_b_ in range(envs_idx.shape[0]):
            i_b = envs_idx[i_b_]
            planner_info.attach.geoms_link_idx[i_g, i_b] = ag_links[i_g, i_b_]
            planner_info.attach.geoms_offset_pos[i_g, i_b] = qd.Vector(
                [ag_pos[i_g, i_b_, 0], ag_pos[i_g, i_b_, 1], ag_pos[i_g, i_b_, 2]], dt=gs.qd_float
            )
            planner_info.attach.geoms_offset_quat[i_g, i_b] = qd.Vector(
                [ag_quat[i_g, i_b_, 0], ag_quat[i_g, i_b_, 1], ag_quat[i_g, i_b_, 2], ag_quat[i_g, i_b_, 3]],
                dt=gs.qd_float,
            )
            planner_info.attach.geoms_bound_center_local[i_g, i_b] = qd.Vector(
                [ag_bcenter[i_g, i_b_, 0], ag_bcenter[i_g, i_b_, 1], ag_bcenter[i_g, i_b_, 2]], dt=gs.qd_float
            )
            planner_info.attach.geoms_is_active[i_g, i_b] = ag_active[i_g, i_b_] != 0


class Planner:
    """Batched motion planner of the rigid solver operating strictly on planner-owned scratch buffers."""

    def __init__(self, solver):
        self._solver = solver
        self._entity_contexts: dict[int, _EntityContext] = {}
        self._geom_proxies = {}
        self._plan_counter = 0

        # Static per-geom classification filled once, copied in-kernel by snapshot with zero per-geom host writes
        geoms = solver.geoms
        n_geoms = len(geoms)
        geoms_max_band = np.full(max(n_geoms, 1), np.inf, dtype=gs.np_float)
        geoms_is_convex = np.zeros(max(n_geoms, 1), dtype=gs.np_bool)
        geoms_is_plane = np.zeros(max(n_geoms, 1), dtype=gs.np_bool)
        for i_g, geom in enumerate(geoms):
            if geom.type not in _ANALYTIC_GEOM_TYPES:
                verts = geom.init_verts
                geoms_max_band[i_g] = 0.1 * (verts.max(axis=0) - verts.min(axis=0)).max()
            geoms_is_convex[i_g] = (geom.type in _ANALYTIC_GEOM_TYPES and geom.type != gs.GEOM_TYPE.PLANE) or (
                geom.type == gs.GEOM_TYPE.MESH and geom.is_convex
            )
            geoms_is_plane[i_g] = geom.type == gs.GEOM_TYPE.PLANE

        self._world_info = PlannerWorldInfo(sizes=dict(world_geoms=max(n_geoms, 1)))
        self._world_info.geoms_max_band.from_numpy(geoms_max_band)
        self._world_info.geoms_is_convex.from_numpy(geoms_is_convex)
        self._world_info.geoms_is_plane.from_numpy(geoms_is_plane)

        self._world_state = PlannerWorldState(sizes=dict(world_geoms=max(n_geoms, 1), envs=solver.n_envs_))
        self._owned_sdf = None
        self._sdf_info = solver.collider.sdf.sdf_info
        self._block_dim = 1 if gs.backend == gs.cpu else 32
        self._serialize = os.environ.get("GS_PARA_LEVEL") == "0"
        self._configs: dict[tuple[bool, bool], PlannerConfig] = {}

    def _get_config(self, ignore_collision: bool, has_sdf_obstacles: bool) -> PlannerConfig:
        key = (ignore_collision, has_sdf_obstacles)
        config = self._configs.get(key)
        if config is None:
            config = PlannerConfig(
                block_dim=self._block_dim,
                serialize=self._serialize,
                ignore_collision=ignore_collision,
                has_sdf_obstacles=has_sdf_obstacles,
            )
            self._configs[key] = config
        return config

    def _get_geom_proxy(self, geom):
        proxy = self._geom_proxies.get(geom.idx)
        if proxy is None:
            proxy = build_geom_sphere_proxy(geom, _N_MAX_SPHERES_PER_GEOM, _SPHERE_PAD)
            self._geom_proxies[geom.idx] = proxy
        return proxy

    def _get_entity_context(self, entity):
        context = self._entity_contexts.get(entity.idx)
        if context is not None:
            return context

        solver = self._solver
        B = solver.n_envs_
        for joint in entity.joints:
            if joint.type in (gs.JOINT_TYPE.FREE, gs.JOINT_TYPE.SPHERICAL):
                gs.raise_exception(f"Planning does not support {joint.type} joints.")

        spheres_link_idx, spheres_geom_idx, spheres_pos_local, spheres_radius = [], [], [], []
        rgeoms_idx, rgeoms_link_idx, rgeoms_offset_pos, rgeoms_offset_quat = [], [], [], []
        rgeoms_bound_center, rgeoms_bound_radius, rgeoms_links_start = [], [], [0]
        links_verts_extent = np.zeros(entity.n_links, dtype=gs.np_float)

        for i_l, link in enumerate(entity.links):
            for geom in link.geoms:
                proxy = self._get_geom_proxy(geom)
                spheres_link_idx.extend([i_l] * len(proxy.radius))
                spheres_geom_idx.extend([len(rgeoms_idx)] * len(proxy.radius))
                spheres_pos_local.append(proxy.pos)
                spheres_radius.append(proxy.radius)

                verts = gu.transform_by_trans_quat(geom.init_verts, geom.init_pos, geom.init_quat)
                bound_center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
                rgeoms_idx.append(geom.idx)
                rgeoms_link_idx.append(i_l)
                rgeoms_offset_pos.append(geom.init_pos)
                rgeoms_offset_quat.append(geom.init_quat)
                rgeoms_bound_center.append(bound_center)
                rgeoms_bound_radius.append(np.linalg.norm(verts - bound_center, axis=-1).max())
                links_verts_extent[i_l] = max(links_verts_extent[i_l], np.linalg.norm(verts, axis=-1).max())
            rgeoms_links_start.append(len(rgeoms_idx))

        spheres_link_idx_np = np.array(spheres_link_idx, dtype=gs.np_int)
        spheres_geom_idx_np = np.array(spheres_geom_idx, dtype=gs.np_int)
        spheres_pos_np = (
            np.concatenate(spheres_pos_local, dtype=gs.np_float)
            if spheres_pos_local
            else np.zeros((0, 3), dtype=gs.np_float)
        )
        spheres_radius_np = (
            np.concatenate(spheres_radius, dtype=gs.np_float) if spheres_radius else np.zeros((0,), dtype=gs.np_float)
        )
        spheres_links_start = np.zeros(entity.n_links + 1, dtype=gs.np_int)
        if len(spheres_link_idx_np) > 0:
            np.cumsum(np.bincount(spheres_link_idx_np, minlength=entity.n_links), out=spheres_links_start[1:])

        links_bound_center = np.zeros((entity.n_links, 3), dtype=gs.np_float)
        links_bound_radius = np.zeros(entity.n_links, dtype=gs.np_float)
        for i_l in range(entity.n_links):
            pos_l = spheres_pos_np[spheres_links_start[i_l] : spheres_links_start[i_l + 1]]
            rad_l = spheres_radius_np[spheres_links_start[i_l] : spheres_links_start[i_l + 1]]
            if len(rad_l):
                center = 0.5 * ((pos_l - rad_l[:, None]).min(axis=0) + (pos_l + rad_l[:, None]).max(axis=0))
                links_bound_center[i_l] = center
                links_bound_radius[i_l] = (np.linalg.norm(pos_l - center, axis=-1) + rad_l).max()

        # Valid self-collision geom pairs and induced sphere pairs directly from the collider's build-time filter
        pair_mask = tensor_to_array(qd_to_torch(solver.collider.collider_info.geom_pair_idx, transpose=True) != -1)
        rgeoms_idx_np = np.array(rgeoms_idx, dtype=gs.np_int)
        rgeoms_link_idx_np = np.array(rgeoms_link_idx, dtype=gs.np_int)
        if len(rgeoms_idx_np) > 0:
            is_geom_pair_checked = pair_mask[np.ix_(rgeoms_idx_np, rgeoms_idx_np)]
            is_geom_pair_checked |= is_geom_pair_checked.T
        else:
            is_geom_pair_checked = np.zeros((0, 0), dtype=bool)

        link_pairs = sorted(
            {
                (int(rgeoms_link_idx_np[i_ga]), int(rgeoms_link_idx_np[i_gb]))
                for i_ga, i_gb in zip(*np.nonzero(is_geom_pair_checked))
                if rgeoms_link_idx_np[i_ga] < rgeoms_link_idx_np[i_gb]
            }
        )
        # Prune coarse proxy sphere pairs within 5 cm at context creation (exact GJK certification checks all pairs)
        envs_idx_0 = [0] if solver.n_envs > 0 else None
        links_idx_all = [link.idx for link in entity.links]
        links_pos_0 = tensor_to_array(solver.get_links_pos(links_idx_all, envs_idx_0))
        links_quat_0 = tensor_to_array(solver.get_links_quat(links_idx_all, envs_idx_0))
        if links_pos_0.ndim == 3:
            links_pos_0, links_quat_0 = links_pos_0[0], links_quat_0[0]
        spheres_now = (
            links_pos_0[spheres_link_idx_np] + gu.transform_by_quat(spheres_pos_np, links_quat_0[spheres_link_idx_np])
            if len(spheres_link_idx_np) > 0
            else np.zeros((0, 3), dtype=gs.np_float)
        )

        self_geom_pairs, self_link_geom_counts = [], []
        self_sphere_pairs, self_link_sphere_counts = [], []
        for i_la, i_lb in link_pairs:
            g_pairs_l = [
                (i_ga, i_gb)
                for i_ga in range(rgeoms_links_start[i_la], rgeoms_links_start[i_la + 1])
                for i_gb in range(rgeoms_links_start[i_lb], rgeoms_links_start[i_lb + 1])
                if is_geom_pair_checked[i_ga, i_gb]
            ]
            s_pairs_l = [
                (i_sa, i_sb)
                for i_sa in range(spheres_links_start[i_la], spheres_links_start[i_la + 1])
                for i_sb in range(spheres_links_start[i_lb], spheres_links_start[i_lb + 1])
                if is_geom_pair_checked[spheres_geom_idx_np[i_sa], spheres_geom_idx_np[i_sb]]
                and np.linalg.norm(spheres_now[i_sa] - spheres_now[i_sb])
                - spheres_radius_np[i_sa]
                - spheres_radius_np[i_sb]
                > 0.05
            ]
            self_geom_pairs.extend(g_pairs_l)
            self_link_geom_counts.append(len(g_pairs_l))
            self_sphere_pairs.extend(s_pairs_l)
            self_link_sphere_counts.append(len(s_pairs_l))

        self_link_geom_start = np.zeros(len(link_pairs) + 1, dtype=gs.np_int)
        self_link_sphere_start = np.zeros(len(link_pairs) + 1, dtype=gs.np_int)
        if link_pairs:
            np.cumsum(self_link_geom_counts, out=self_link_geom_start[1:])
            np.cumsum(self_link_sphere_counts, out=self_link_sphere_start[1:])

        # Attached-entity capacities: every single-link free entity in the scene
        attach_candidates = [
            geom
            for other in solver.entities
            if other is not entity and len(other.links) == 1 and not other.links[0].is_fixed
            for geom in other.links[0].geoms
        ]
        n_attach_spheres_max = sum(len(self._get_geom_proxy(geom).radius) for geom in attach_candidates)
        n_attach_geoms_max = len(attach_candidates)

        dof_reach_np = self._compute_dof_reach(
            entity, spheres_link_idx_np, spheres_pos_np, spheres_radius_np, links_verts_extent
        )
        block_dim = self._block_dim
        n_rrt_pool = min(B, N_RRT_POOL_MAX)
        n_eval_cols = max(
            B * N_SEEDS * block_dim,
            n_rrt_pool * N_RRT_TREES * block_dim,
            B * N_GOAL_RESTARTS,
        )
        n_spheres = len(spheres_radius_np)
        n_geoms = len(rgeoms_idx_np)
        n_excl_cap = max(256, 8 * (n_spheres + n_attach_spheres_max))
        n_exact_excl_cap = max(128, 4 * (n_geoms + n_attach_geoms_max))

        info_sizes = dict(
            envs=B,
            planner_qs=entity.n_qs,
            planner_links=entity.n_links,
            planner_geoms=max(n_geoms, 1),
            planner_spheres=max(n_spheres, 1),
            attach_spheres=max(n_attach_spheres_max, 1),
            attach_geoms=max(n_attach_geoms_max, 1),
            self_link_pairs=max(len(link_pairs), 1),
            self_sphere_pairs=max(len(self_sphere_pairs), 1),
            self_geom_pairs=max(len(self_geom_pairs), 1),
            exclusions=n_excl_cap,
            exact_exclusions=n_exact_excl_cap,
            knots=N_KNOTS,
            noise_knots=N_NOISE_KNOTS,
            ls_trials=N_LS_TRIALS,
        )
        info_values = dict(
            entity_idx=entity.idx_local,
            link_start=entity.link_start,
            joint_start=entity.joint_start,
            q_start=entity.q_start,
            n_qs=entity.n_qs,
            n_links=entity.n_links,
            n_spheres=n_spheres,
            n_geoms=n_geoms,
            n_knots=N_KNOTS,
            n_seeds=N_SEEDS,
            goal_link_idx=0,
            has_pose_goal=False,
            seed_key=0,
            w_obs=100.0,
            w_self=100.0,
            w_lim=500.0,
            w_vel=15.0,
            w_acc=200.0,
            w_jerk=100.0,
            w_posture=1e-3,
            w_pose_pos=2e3,
            w_pose_rot=5e2,
            eps_act=0.025,
            eps_self=0.02,
            safety_margin=0.0,
            opt_margin=_OPT_MARGIN_HEADROOM,
            mppi_n_iters=_MPPI_N_ITERS,
            mppi_n_particles=N_MPPI_PARTICLES,
            mppi_anneal=_MPPI_ANNEAL,
            lbfgs_n_iters=_LBFGS_N_ITERS,
            ls_n_trials=_LS_N_TRIALS,
            rrt_n_iters=_RRT_N_ITERS,
            rrt_n_shortcut=_RRT_N_SHORTCUT,
            rrt_n_stall_iters=_RRT_N_STALL_ITERS,
            rrt_steer_step=_RRT_STEER_STEP,
            rrt_goal_bias=_RRT_GOAL_BIAS,
            excl_depth_max=_EXCL_DEPTH_MAX,
            excl_contact_band=_EXCL_CONTACT_BAND,
            excl_anchor_slack=_EXCL_ANCHOR_SLACK,
            goal_real_pen_max=_GOAL_REAL_PEN_MAX,
            sweep_min_step=_SWEEP_MIN_STEP,
            goal_ik_iters=_GOAL_IK_ITERS,
            goal_ik_damping=_GOAL_IK_DAMPING,
            goal_ik_pos_tol=_GOAL_IK_POS_TOL,
            goal_ik_rot_tol=_GOAL_IK_ROT_TOL,
            goal_ik_max_step=_GOAL_IK_MAX_STEP,
            goal_tol_pos=_GOAL_TOL_POS,
            goal_tol_rot=_GOAL_TOL_ROT,
            attach=dict(n_spheres=0, n_geoms=0),
            self_pairs=dict(
                n_link_pairs=len(link_pairs),
                n_sphere_pairs=len(self_sphere_pairs),
                n_geom_pairs=len(self_geom_pairs),
            ),
        )
        planner_info = PlannerEntityInfo(sizes=info_sizes, values=info_values)

        if n_spheres > 0:
            planner_info.spheres.link_idx.from_numpy(spheres_link_idx_np)
            planner_info.spheres.pos_local.from_numpy(spheres_pos_np)
            planner_info.spheres.radius.from_numpy(spheres_radius_np)
        planner_info.spheres.links_start.from_numpy(spheres_links_start)
        planner_info.spheres.links_bound_center_local.from_numpy(links_bound_center)
        planner_info.spheres.links_bound_radius.from_numpy(links_bound_radius)

        if n_geoms > 0:
            planner_info.geoms.geoms_idx.from_numpy(rgeoms_idx_np)
            planner_info.geoms.link_idx.from_numpy(rgeoms_link_idx_np)
            planner_info.geoms.offset_pos.from_numpy(np.array(rgeoms_offset_pos, dtype=gs.np_float))
            planner_info.geoms.offset_quat.from_numpy(np.array(rgeoms_offset_quat, dtype=gs.np_float))
            planner_info.geoms.bound_center_local.from_numpy(np.array(rgeoms_bound_center, dtype=gs.np_float))
            planner_info.geoms.bound_radius.from_numpy(np.array(rgeoms_bound_radius, dtype=gs.np_float))
        planner_info.geoms.links_start.from_numpy(np.array(rgeoms_links_start, dtype=gs.np_int))

        if link_pairs:
            planner_info.self_pairs.link_pairs_idx.from_numpy(np.array(link_pairs, dtype=gs.np_int))
            planner_info.self_pairs.link_pairs_sphere_start.from_numpy(self_link_sphere_start)
            planner_info.self_pairs.link_pairs_geom_start.from_numpy(self_link_geom_start)
            planner_info.self_pairs.link_pairs_lca_idx.from_numpy(self._compute_link_pair_lca(entity, link_pairs))
        if self_sphere_pairs:
            planner_info.self_pairs.sphere_pairs_idx.from_numpy(np.array(self_sphere_pairs, dtype=gs.np_int))
            planner_info.self_pairs.sphere_pairs_reach.from_numpy(
                self._compute_pair_reach(entity, spheres_link_idx_np, self_sphere_pairs, dof_reach_np)
            )
        if self_geom_pairs:
            planner_info.self_pairs.geom_pairs_idx.from_numpy(np.array(self_geom_pairs, dtype=gs.np_int))
        raw_mass = tensor_to_array(
            solver.get_links_mass(links_idx_all, envs_idx_0 if solver.rigid_config.batch_links_info else None),
            dtype=gs.np_float,
        )
        if raw_mass.ndim == 2:
            raw_mass = raw_mass[0]
        is_fixed = np.array([link.is_fixed for link in entity.links], dtype=bool)
        links_mass = np.where(is_fixed, 0.0, np.maximum(raw_mass, 0.0))
        if links_mass.sum() <= gs.EPS:
            links_mass = np.where(is_fixed, 0.0, 1.0)
        inertia_trace = np.array([np.trace(link.desc.inertia) for link in entity.links], dtype=gs.np_float)
        links_gyration_sq = np.where(
            is_fixed,
            0.0,
            np.maximum(np.where(raw_mass > gs.EPS, inertia_trace / (3.0 * np.maximum(raw_mass, gs.EPS)), 1e-4), 1e-4),
        )

        planner_info.dofs_reach.from_numpy(dof_reach_np)
        planner_info.links_mass.from_numpy(links_mass)
        planner_info.links_gyration_sq.from_numpy(links_gyration_sq)
        planner_info.mppi_noise_basis.from_numpy(build_noise_basis(N_KNOTS))
        planner_info.smooth_precond.from_numpy(
            build_smooth_precond(
                N_KNOTS,
                info_values["w_vel"],
                info_values["w_acc"],
                info_values["w_jerk"],
                info_values["w_posture"],
            )
        )
        planner_info.ls_ladder.from_numpy(np.array(_LS_LADDER, dtype=gs.np_float))

        state_sizes = dict(
            envs=B,
            planner_qs=entity.n_qs,
            planner_links=entity.n_links,
            planner_joints=max(entity.n_joints, 1),
            planner_spheres=max(n_spheres, 1),
            attach_spheres=max(n_attach_spheres_max, 1),
            knots=N_KNOTS,
            seeds=N_SEEDS,
            eval_cols=n_eval_cols,
            goal_cols=B * N_GOAL_RESTARTS,
            lbfgs_hist=N_LBFGS_HIST,
            rrt_trees=N_RRT_TREES,
            rrt_nodes=N_RRT_NODES,
            rrt_path=N_RRT_PATH,
            rrt_pool=n_rrt_pool,
            workers=n_eval_cols,
            polytope_verts=3,
            polytope_faces=1,
            contacts_per_pair=1,
            contact_polygon_verts=1,
        )
        planner_state = PlannerState(
            sizes=state_sizes,
            unused={
                PlannerState.gjk_state: dict(epa=True, contact_patch=True, intersect=True),
            },
        )

        context = _EntityContext(
            planner_info=planner_info,
            planner_state=planner_state,
            dofs_reach=torch.as_tensor(dof_reach_np, dtype=gs.tc_float, device=gs.device),
            n_rrt_pool=n_rrt_pool,
        )
        self._entity_contexts[entity.idx] = context
        return context

    def _compute_dof_reach(self, entity, spheres_link_idx, spheres_pos_local, spheres_radius, links_verts_extent):
        children = {i_l: [] for i_l in range(entity.n_links)}
        for link in entity.links:
            if link.parent_idx >= entity.link_start:
                children[link.parent_idx - entity.link_start].append(link.idx - entity.link_start)
        links = list(entity.links)
        link_extent = links_verts_extent.copy()
        if len(spheres_link_idx):
            sphere_reach = np.linalg.norm(spheres_pos_local, axis=-1) + spheres_radius
            np.maximum.at(link_extent, spheres_link_idx, sphere_reach)
        prismatic_travel = np.zeros(entity.n_links, dtype=gs.np_float)
        for joint in entity.joints:
            if joint.type == gs.JOINT_TYPE.PRISMATIC and joint.n_dofs == 1:
                limit = joint.desc.dofs_limit[0]
                if np.isfinite(limit).all():
                    prismatic_travel[joint.link.idx - entity.link_start] += limit[1] - limit[0]

        dof_reach = np.zeros(entity.n_qs, dtype=gs.np_float)
        for joint in entity.joints:
            if joint.n_dofs != 1:
                continue
            i_q = joint.q_start - entity.q_start
            if joint.type == gs.JOINT_TYPE.PRISMATIC:
                dof_reach[i_q] = 1.0
                continue
            best = 0.0
            stack = [(joint.link.idx - entity.link_start, 0.0)]
            while stack:
                i_l, dist = stack.pop()
                best = max(best, dist + link_extent[i_l])
                for i_c in children[i_l]:
                    step = np.linalg.norm(links[i_c].desc.pos) + prismatic_travel[i_c]
                    stack.append((i_c, dist + step))
            dof_reach[i_q] = best
        return dof_reach

    def _compute_pair_reach(self, entity, item_link_idx, pairs, dof_reach):
        links = list(entity.links)
        root_chains = {}
        dofs_of_link = {}
        for i_l in range(entity.n_links):
            chain = []
            i_cur = i_l
            while i_cur >= 0:
                chain.append(i_cur)
                parent = links[i_cur].parent_idx
                i_cur = parent - entity.link_start if parent >= entity.link_start else -1
            root_chains[i_l] = chain
            dofs_of_link[i_l] = [joint.q_start - entity.q_start for joint in links[i_l].joints if joint.n_dofs == 1]
        pairs_reach = np.zeros(len(pairs), dtype=gs.np_float)
        for i_p, (i_a, i_b) in enumerate(pairs):
            chain_a = root_chains[int(item_link_idx[i_a])]
            chain_b = root_chains[int(item_link_idx[i_b])]
            path_links = set(chain_a) ^ set(chain_b)
            pairs_reach[i_p] = sum(dof_reach[i_q] for i_l in path_links for i_q in dofs_of_link[i_l])
        return pairs_reach

    def _compute_link_pair_lca(self, entity, link_pairs):
        links = list(entity.links)
        root_chains = {}
        for i_l in range(entity.n_links):
            chain = []
            i_cur = i_l
            while i_cur >= 0:
                chain.append(i_cur)
                parent = links[i_cur].parent_idx
                i_cur = parent - entity.link_start if parent >= entity.link_start else -1
            root_chains[i_l] = chain
        lca = np.full(len(link_pairs), -1, dtype=gs.np_int)
        for i_lp, (i_la, i_lb) in enumerate(link_pairs):
            anc_b = set(root_chains[i_lb])
            for i_anc in root_chains[i_la]:
                if i_anc in anc_b:
                    lca[i_lp] = i_anc
                    break
        return lca

    def _capture_attachment(self, entity, held, links_idx_local_np, envs_idx, is_active, is_all_active):
        solver = self._solver
        envs_idx_arg = envs_idx if solver.n_envs > 0 else None
        obj_pos = solver.get_links_pos(held.links[0].idx, envs_idx_arg)[..., 0, :]
        obj_quat = solver.get_links_quat(held.links[0].idx, envs_idx_arg)[..., 0, :]
        unique_links = sorted({int(i_l) for i_l in links_idx_local_np})
        if len(unique_links) == 1:
            link_pos = solver.get_links_pos(entity.link_start + unique_links[0], envs_idx_arg)[..., 0, :]
            link_quat = solver.get_links_quat(entity.link_start + unique_links[0], envs_idx_arg)[..., 0, :]
        else:
            all_pos = solver.get_links_pos([entity.link_start + i_l for i_l in unique_links], envs_idx_arg)
            all_quat = solver.get_links_quat([entity.link_start + i_l for i_l in unique_links], envs_idx_arg)
            slot_by_link = {i_l: i_slot for i_slot, i_l in enumerate(unique_links)}
            slots = [slot_by_link[int(i_l)] for i_l in links_idx_local_np]
            env_rows = torch.arange(len(links_idx_local_np), device=gs.device)
            slot_t = torch.tensor(slots, dtype=gs.tc_int, device=gs.device)
            link_pos = all_pos[env_rows, slot_t]
            link_quat = all_quat[env_rows, slot_t]
        pos_offset, quat_offset = gu.inv_transform_pos_quat_by_trans_quat(obj_pos, obj_quat, link_pos, link_quat)
        if pos_offset.ndim == 1:
            pos_offset, quat_offset = pos_offset[None], quat_offset[None]
        links_idx_local_t = torch.as_tensor(links_idx_local_np, dtype=gs.tc_int, device=gs.device)
        return _Attachment(
            entity=held,
            links_idx_local=links_idx_local_t,
            pos_offset=pos_offset,
            quat_offset=quat_offset,
            is_active=is_active,
            is_all_active=is_all_active,
        )

    def _detect_held_attachments(self, entity, context, envs_idx, envs_idx_dev, excluded_entities, dofs_locked):
        """Detect convex entities squeezed between at least two distinct robot links with opposing contact normals."""
        solver = self._solver
        candidates = [
            held
            for held in solver.entities
            if held is not entity
            and held not in excluded_entities
            and len(held.links) == 1
            and not held.links[0].is_fixed
            and len(held.links[0].geoms) > 0
        ]
        if not candidates:
            return []

        held_geoms_idx, held_entity_idx = [], []
        for i_h, held in enumerate(candidates):
            for geom in held.links[0].geoms:
                is_convex = (geom.type in _ANALYTIC_GEOM_TYPES and geom.type != gs.GEOM_TYPE.PLANE) or (
                    geom.type == gs.GEOM_TYPE.MESH and geom.is_convex
                )
                if is_convex:
                    held_geoms_idx.append(geom.idx)
                    held_entity_idx.append(i_h)
        if not held_geoms_idx:
            return []

        B_plan = len(envs_idx_dev)
        n_held = len(candidates)
        link_min_sd = torch.full((B_plan, n_held, entity.n_links), torch.inf, dtype=gs.tc_float, device=gs.device)
        link_normal = torch.zeros((B_plan, n_held, entity.n_links, 3), dtype=gs.tc_float, device=gs.device)
        held_geoms_idx_t = torch.tensor(held_geoms_idx, dtype=gs.tc_int, device=gs.device)
        held_entity_idx_t = torch.tensor(held_entity_idx, dtype=gs.tc_int, device=gs.device)

        collider = solver.collider
        kernel_detect_held_contacts(
            envs_idx_dev,
            held_geoms_idx_t,
            held_entity_idx_t,
            _GRASP_CONTACT_TOL,
            link_min_sd,
            link_normal,
            solver.dyn_state,
            collider.collider_state,
            context.planner_state,
            solver.dyn_info,
            solver.rigid_info,
            collider.gjk.gjk_info,
            collider.mpr.mpr_info,
            collider.support_field.support_field_info,
            self._world_info,
            context.planner_info,
            solver.rigid_config,
            collider.collider_config,
        )

        link_min_sd_np = tensor_to_array(link_min_sd)
        link_normal_np = tensor_to_array(link_normal)
        links = list(entity.links)
        attachments = []

        for i_h, held in enumerate(candidates):
            env_active = np.zeros(B_plan, dtype=gs.np_int)
            env_lca = np.full(B_plan, -1, dtype=gs.np_int)
            for i_b_ in range(B_plan):
                contact_links = np.flatnonzero(link_min_sd_np[i_b_, i_h] < _GRASP_CONTACT_TOL)
                if len(contact_links) < 2:
                    continue
                dirs = link_normal_np[i_b_, i_h, contact_links]
                if float((dirs @ dirs.T).min()) >= _GRASP_NORMAL_COS:
                    continue
                ancestors = []
                for i_l in contact_links:
                    chain = []
                    i_cur = int(i_l)
                    while i_cur >= 0:
                        chain.append(i_cur)
                        parent = links[i_cur].parent_idx
                        i_cur = parent - entity.link_start if parent >= entity.link_start else -1
                    ancestors.append(chain)
                lca = next(i_l for i_l in ancestors[0] if all(i_l in chain for chain in ancestors))
                env_active[i_b_] = 1
                env_lca[i_b_] = lca
                for chain in ancestors:
                    for i_l in chain[: chain.index(lca)]:
                        for joint in links[i_l].joints:
                            if joint.n_dofs == 1:
                                dofs_locked[i_b_, joint.q_start - entity.q_start] = 1
            if env_active.any():
                first_lca = int(env_lca[np.flatnonzero(env_active)[0]])
                env_lca[env_active == 0] = first_lca
                is_active_t = torch.as_tensor(env_active, dtype=gs.tc_int, device=gs.device)
                attachments.append(
                    self._capture_attachment(entity, held, env_lca, envs_idx, is_active_t, bool(env_active.all()))
                )
        return attachments

    def plan(
        self,
        entity,
        qpos_goal,
        qpos_start,
        num_waypoints,
        max_retry,
        safety_margin,
        ignore_collision,
        envs_idx,
        goal_link,
        goal_pos,
        goal_quat,
        explicit_attachments,
        attach_held_entities,
        seed,
    ):
        """Plan a certified collision-free trajectory for one rigid entity across the selected environments."""
        solver = self._solver
        context = self._get_entity_context(entity)
        planner_info, planner_state = context.planner_info, context.planner_state
        B = solver.n_envs_
        n_qs = entity.n_qs

        if solver.n_envs > 0:
            envs_idx_dev = solver.sim.sanitize_envs_idx(envs_idx)
        else:
            envs_idx_dev = torch.zeros(1, dtype=gs.tc_int, device=gs.device)
        B_plan = len(envs_idx_dev)

        self._plan_counter += 1
        seed_key = (
            int(seed if seed is not None else (gs.SEED if gs.SEED is not None else 0) + self._plan_counter) & 0x7FFFFFFF
        )

        # Boundary start and goal configurations
        qpos_start_t = (
            entity.get_qpos(envs_idx=envs_idx)
            if qpos_start is None
            else torch.as_tensor(qpos_start, dtype=gs.tc_float, device=gs.device)
        )
        if qpos_start_t.ndim == 1:
            qpos_start_t = qpos_start_t[None].expand(B_plan, n_qs)
        has_pose_goal = goal_pos is not None or goal_quat is not None
        if goal_pos is not None:
            goal_pos_t = torch.as_tensor(goal_pos, dtype=gs.tc_float, device=gs.device)
            if goal_pos_t.ndim == 1:
                goal_pos_t = goal_pos_t[None].expand(B_plan, 3)
            goal_pos_t = goal_pos_t.contiguous()
        else:
            goal_pos_t = torch.zeros((B_plan, 3), dtype=gs.tc_float, device=gs.device)
        if goal_quat is not None:
            goal_quat_t = torch.as_tensor(goal_quat, dtype=gs.tc_float, device=gs.device)
            if goal_quat_t.ndim == 1:
                goal_quat_t = goal_quat_t[None].expand(B_plan, 4)
            goal_quat_t = goal_quat_t.contiguous()
        else:
            goal_quat_t = torch.zeros((B_plan, 4), dtype=gs.tc_float, device=gs.device)

        qpos_start_c = qpos_start_t.contiguous()
        if has_pose_goal:
            qpos_goal_t = qpos_start_c
        else:
            qpos_goal_t = torch.as_tensor(qpos_goal, dtype=gs.tc_float, device=gs.device)
            if qpos_goal_t.ndim == 1:
                qpos_goal_t = qpos_goal_t[None].expand(B_plan, n_qs)
            qpos_goal_t = qpos_goal_t.contiguous()

        # Explicit and auto-detected attachments, plus DOFs locked for held objects or outside Cartesian goal's chain
        all_active = torch.ones(B_plan, dtype=gs.tc_int, device=gs.device)
        attachments = [
            self._capture_attachment(
                entity,
                held,
                np.full(B_plan, attach_link.idx - entity.link_start, dtype=gs.np_int),
                envs_idx,
                all_active,
                True,
            )
            for held, attach_link in explicit_attachments
        ]
        dofs_locked = np.zeros((B_plan, n_qs), dtype=gs.np_int)
        for _, attach_link in explicit_attachments:
            for link in entity.links:
                i_cur = link.parent_idx
                while i_cur >= entity.link_start:
                    if i_cur == attach_link.idx:
                        for joint in link.joints:
                            if joint.n_dofs == 1:
                                dofs_locked[:, joint.q_start - entity.q_start] = 1
                        break
                    i_cur = entity.links[i_cur - entity.link_start].parent_idx
        if attach_held_entities:
            excluded = [att.entity for att in attachments]
            attachments += self._detect_held_attachments(entity, context, envs_idx, envs_idx_dev, excluded, dofs_locked)
        if has_pose_goal:
            chain_links = set()
            i_cur = goal_link.idx - entity.link_start
            while i_cur >= 0:
                chain_links.add(i_cur)
                parent = entity.links[i_cur].parent_idx
                i_cur = parent - entity.link_start if parent >= entity.link_start else -1
            for i_l, link in enumerate(entity.links):
                if i_l not in chain_links:
                    for joint in link.joints:
                        if joint.n_dofs == 1:
                            dofs_locked[:, joint.q_start - entity.q_start] = 1

        dofs_locked_t = torch.as_tensor(dofs_locked, dtype=gs.tc_int, device=gs.device)

        goal_link_idx = goal_link.idx if has_pose_goal else 0
        safety_margin_val = float(safety_margin)
        opt_margin_val = safety_margin_val + _OPT_MARGIN_HEADROOM
        kernel_set_plan_inputs(
            envs_idx_dev,
            goal_link_idx,
            seed_key,
            safety_margin_val,
            opt_margin_val,
            qpos_start_c,
            qpos_goal_t,
            goal_pos_t,
            goal_quat_t,
            dofs_locked_t,
            planner_info,
            has_pose_goal=has_pose_goal,
            has_goal_pos=goal_pos is not None,
            has_goal_quat=goal_quat is not None,
        )

        attached_geom_active: dict[int, torch.Tensor] = {}
        fully_attached_geoms: set[int] = set()
        if attachments:
            as_links_list, as_pos_list, as_rad_list, as_active_list = [], [], [], []
            ag_idx, ag_links_list, ag_pos_list, ag_quat_list, ag_bcenter_list, ag_brad_list, ag_active_list = (
                [],
                [],
                [],
                [],
                [],
                [],
                [],
            )
            for att in attachments:
                for geom in att.entity.links[0].geoms:
                    attached_geom_active[geom.idx] = att.is_active
                    if att.is_all_active:
                        fully_attached_geoms.add(geom.idx)
                    proxy = self._get_geom_proxy(geom)
                    n_s = len(proxy.radius)
                    s_obj = torch.as_tensor(proxy.pos, dtype=gs.tc_float, device=gs.device)
                    s_env = att.pos_offset[None, :, :] + gu.transform_by_quat(
                        s_obj[:, None, :].expand(n_s, B_plan, 3), att.quat_offset[None, :, :].expand(n_s, B_plan, 4)
                    )
                    as_links_list.append(att.links_idx_local[None, :].expand(n_s, B_plan))
                    as_pos_list.append(s_env)
                    as_rad_list.append(proxy.radius)
                    as_active_list.append(att.is_active[None, :].expand(n_s, B_plan))

                    verts = gu.transform_by_trans_quat(geom.init_verts, geom.init_pos, geom.init_quat)
                    bcenter = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
                    brad = float(np.linalg.norm(verts - bcenter, axis=-1).max())
                    g_off_pos_t = torch.as_tensor(geom.init_pos, dtype=gs.tc_float, device=gs.device)
                    g_off_quat_t = torch.as_tensor(geom.init_quat, dtype=gs.tc_float, device=gs.device)
                    g_pos_env, g_quat_env = gu.transform_pos_quat_by_trans_quat(
                        g_off_pos_t[None].expand(B_plan, 3),
                        g_off_quat_t[None].expand(B_plan, 4),
                        att.pos_offset,
                        att.quat_offset,
                    )
                    bc_t = torch.as_tensor(bcenter, dtype=gs.tc_float, device=gs.device)
                    bc_env = att.pos_offset + gu.transform_by_quat(bc_t[None].expand(B_plan, 3), att.quat_offset)
                    ag_idx.append(geom.idx)
                    ag_links_list.append(att.links_idx_local)
                    ag_pos_list.append(g_pos_env)
                    ag_quat_list.append(g_quat_env)
                    ag_bcenter_list.append(bc_env)
                    ag_brad_list.append(brad)
                    ag_active_list.append(att.is_active)

            n_as = sum(len(rad) for rad in as_rad_list)
            n_ag = len(ag_idx)
            if n_as > 0 or n_ag > 0:
                as_links_t = (
                    torch.cat(as_links_list, dim=0).contiguous()
                    if n_as > 0
                    else torch.zeros((1, B_plan), dtype=gs.tc_int, device=gs.device)
                )
                as_pos_t = (
                    torch.cat(as_pos_list, dim=0).contiguous()
                    if n_as > 0
                    else torch.zeros((1, B_plan, 3), dtype=gs.tc_float, device=gs.device)
                )
                as_rad_t = (
                    torch.as_tensor(np.concatenate(as_rad_list), dtype=gs.tc_float, device=gs.device)
                    if n_as > 0
                    else torch.zeros(1, dtype=gs.tc_float, device=gs.device)
                )
                as_active_t = (
                    torch.cat(as_active_list, dim=0).contiguous()
                    if n_as > 0
                    else torch.zeros((1, B_plan), dtype=gs.tc_int, device=gs.device)
                )
                ag_idx_t = torch.tensor(ag_idx or [0], dtype=gs.tc_int, device=gs.device)
                ag_links_t = (
                    torch.stack(ag_links_list, dim=0).contiguous()
                    if n_ag > 0
                    else torch.zeros((1, B_plan), dtype=gs.tc_int, device=gs.device)
                )
                ag_pos_t = (
                    torch.stack(ag_pos_list, dim=0).contiguous()
                    if n_ag > 0
                    else torch.zeros((1, B_plan, 3), dtype=gs.tc_float, device=gs.device)
                )
                ag_quat_t = (
                    torch.stack(ag_quat_list, dim=0).contiguous()
                    if n_ag > 0
                    else torch.zeros((1, B_plan, 4), dtype=gs.tc_float, device=gs.device)
                )
                ag_bcenter_t = (
                    torch.stack(ag_bcenter_list, dim=0).contiguous()
                    if n_ag > 0
                    else torch.zeros((1, B_plan, 3), dtype=gs.tc_float, device=gs.device)
                )
                ag_brad_t = torch.tensor(ag_brad_list or [0.0], dtype=gs.tc_float, device=gs.device)
                ag_active_t = (
                    torch.stack(ag_active_list, dim=0).contiguous()
                    if n_ag > 0
                    else torch.zeros((1, B_plan), dtype=gs.tc_int, device=gs.device)
                )
                kernel_set_plan_attachments(
                    envs_idx_dev,
                    n_as,
                    n_ag,
                    as_links_t,
                    as_pos_t,
                    as_rad_t,
                    as_active_t,
                    ag_idx_t,
                    ag_links_t,
                    ag_pos_t,
                    ag_quat_t,
                    ag_bcenter_t,
                    ag_brad_t,
                    ag_active_t,
                    planner_info,
                )

        # Freeze obstacle poses and AABBs (exclude geoms attached in all planned envs; deactivate per-env when partial)
        obstacle_geoms = [
            geom
            for other in solver.entities
            if other is not entity
            for link in other.links
            for geom in link.geoms
            if geom.idx not in fully_attached_geoms
        ]
        has_sdf_obstacles = any(geom.type not in _ANALYTIC_GEOM_TYPES for geom in obstacle_geoms)
        if has_sdf_obstacles and self._sdf_info.tile_idx is None:
            with namespace("planner_sdf", root=True):
                opt_in(SDFInfo)
                self._owned_sdf = SDF(solver)
            self._sdf_info = self._owned_sdf.sdf_info
        planner_config = self._get_config(ignore_collision, has_sdf_obstacles)

        obstacle_geoms_idx = torch.tensor(
            [geom.idx for geom in obstacle_geoms],
            dtype=gs.tc_int,
            device=gs.device,
        )
        obstacle_geoms_is_active = torch.ones((len(obstacle_geoms), B_plan), dtype=gs.tc_int, device=gs.device)
        for i_gw, geom in enumerate(obstacle_geoms):
            att_mask = attached_geom_active.get(geom.idx)
            if att_mask is not None:
                obstacle_geoms_is_active[i_gw] = torch.where(att_mask != 0, 0, 1)
        kernel_snapshot_world(
            envs_idx_dev,
            obstacle_geoms_idx,
            obstacle_geoms_is_active,
            solver.dyn_state,
            self._world_state,
            solver.rigid_info,
            self._world_info,
            solver.rigid_config,
        )

        collider = solver.collider
        if ignore_collision:
            kernel_plan_direct(
                envs_idx_dev,
                planner_state.n_attempts_left,
                solver.dyn_state,
                collider.collider_state,
                self._world_state,
                planner_state,
                solver.dyn_info,
                solver.rigid_info,
                collider.gjk.gjk_info,
                collider.mpr.mpr_info,
                collider.support_field.support_field_info,
                self._sdf_info,
                planner_info,
                solver.rigid_config,
                collider.collider_config,
                planner_config,
                has_pose_goal=has_pose_goal,
            )
        else:
            n_attempts = 2 + max_retry
            kernel_plan_graph(
                envs_idx_dev,
                n_attempts,
                planner_state.n_attempts_left,
                planner_state.n_waves_left,
                solver.dyn_state,
                collider.collider_state,
                self._world_state,
                planner_state,
                solver.dyn_info,
                solver.rigid_info,
                collider.gjk.gjk_info,
                collider.mpr.mpr_info,
                collider.support_field.support_field_info,
                self._sdf_info,
                planner_info,
                solver.rigid_config,
                collider.collider_config,
                planner_config,
                has_pose_goal=has_pose_goal,
            )
        self._check_errno(planner_state, envs_idx_dev)

        # Select lowest-cost certified candidate per planned environment
        flags = qd_to_torch(planner_state.cands_valid_flags, transpose=True)[: B_plan * N_SEEDS].reshape(
            B_plan, N_SEEDS
        )
        if ignore_collision:
            is_seed_valid = (flags & ~(int(PLANNER_FLAG.COLLISION) | int(PLANNER_FLAG.GOAL_TOL))) == 0
        else:
            is_seed_valid = flags == 0

        costs_raw = qd_to_torch(planner_state.traj.cost, transpose=True)[: B_plan * N_SEEDS].reshape(B_plan, N_SEEDS)
        costs = costs_raw.nan_to_num(nan=1e30, posinf=1e30)
        costs_gated = torch.where(is_seed_valid, costs, torch.full_like(costs, torch.inf))
        best_seed = costs_gated.argmin(dim=-1)
        is_env_valid = is_seed_valid.gather(-1, best_seed[:, None])[:, 0]

        if has_pose_goal:
            is_solved_t = qd_to_torch(planner_state.envs_is_solved, transpose=True)[envs_idx_dev] != 0
            is_goal_free_t = qd_to_torch(planner_state.envs_is_goal_free, transpose=True)[envs_idx_dev] != 0
            n_bad_goals = int((~(is_solved_t | is_goal_free_t)).sum())
            if n_bad_goals > 0:
                gs.logger.info(f"Cartesian goal unreachable or in collision in {n_bad_goals} environment(s).")

        knots_t = qd_to_torch(planner_state.traj.qpos, transpose=True)[:, :, : B_plan * N_SEEDS].permute(2, 0, 1)
        knots = knots_t.reshape(B_plan, N_SEEDS, N_KNOTS, n_qs)
        knots_best = knots.gather(1, best_seed[:, None, None, None].expand(B_plan, 1, N_KNOTS, n_qs))[:, 0]
        start_hold = qpos_start_t[:, None, :].expand(B_plan, N_KNOTS, n_qs)
        knots_plan = torch.where(is_env_valid[:, None, None], knots_best, start_hold).contiguous()

        seg_arc = torch.zeros((B_plan, N_KNOTS - 1), dtype=gs.tc_float, device=gs.device)
        kernel_eval_em_arc(
            envs_idx_dev,
            knots_plan,
            seg_arc,
            solver.dyn_state,
            planner_state,
            solver.dyn_info,
            solver.rigid_info,
            planner_info,
            solver.rigid_config,
        )

        # Read velocity limits live so post-first-plan set_dofs_vel_limit calls and batched limits are respected
        vel_limit = entity.get_dofs_vel_limit(envs_idx=envs_idx if solver.rigid_config.batch_dofs_info else None)
        dofs_vel_limit = torch.where(vel_limit.isfinite(), vel_limit, torch.full_like(vel_limit, _DEFAULT_VEL_LIMIT))
        dofs_acc_limit = torch.full_like(dofs_vel_limit, _DEFAULT_ACC_LIMIT)

        qpos_out, vel_out, acc_out, dt_out = retime_trajectory(
            knots_plan,
            dofs_vel_limit,
            dofs_acc_limit,
            context.dofs_reach,
            num_waypoints,
            scene_dt=solver.substep_dt * solver.substeps,
            seg_arc=seg_arc,
        )

        n_failed = int((~is_env_valid).sum())
        if n_failed > 0:
            gs.logger.info(f"Motion planning failed in {n_failed} environments.")

        if solver.n_envs == 0:
            return PlannerPath(
                qpos=qpos_out[0], dofs_vel=vel_out[0], dofs_acc=acc_out[0], dt=dt_out[0], is_valid=is_env_valid[0]
            )
        return PlannerPath(qpos=qpos_out, dofs_vel=vel_out, dofs_acc=acc_out, dt=dt_out, is_valid=is_env_valid)

    def _check_errno(self, planner_state, envs_idx_dev):
        errno_t = qd_to_torch(planner_state.errno, transpose=True)[envs_idx_dev]
        if (errno_t != 0).any():
            gs.raise_exception(
                "Too many boundary-configuration contacts for the planner exclusion lists. The start or goal "
                "configuration is deeply entangled with the world."
            )
