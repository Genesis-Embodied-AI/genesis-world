"""Rigid-solver adapter for coupling RigidSolver DOFs into the unified Newton-PCG solve.

Owns all direct RigidSolver state, constraint-island, and Cholesky preconditioner interaction so
`RigidContactProxySystem` stays decoupled from RigidSolver internals. Communicates with
`RigidContactProxySystem` through the shared `NewtonRigidDofs` and `NewtonRigidLinks` scratch structs.
"""

from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.ipc.se3 import func_so3_left_jacobian
from genesis.engine.numerics.newton import NewtonEnvsState, NewtonStages
from genesis.engine.numerics.newton_rows import NewtonRowsState
from genesis.engine.solvers.rigid.abd.forward_dynamics import func_solve_mass_per_env
from genesis.engine.solvers.rigid.abd.inverse_kinematics import func_forward_kinematics_scratch
from genesis.engine.solvers.rigid.constraint.data import ConstraintState
from genesis.engine.solvers.rigid.constraint.island import func_group_rows_by_island_per_env
from genesis.engine.solvers.rigid.constraint.solver import (
    func_cholesky_solve_per_island,
    func_hessian_and_cholesky_factor_direct,
    func_initialize_Jaref,
    func_initialize_Ma,
    func_update_constraint,
)
from genesis.engine.solvers.rigid.data import (
    DOFS,
    JOINTS,
    LINKS,
    QS,
    DofsState,
    DynInfo,
    DynState,
    IslandState,
    LinksInfo,
    RigidInfo,
)
from genesis.utils.data import ENVS, Config, ConfigItem, Data, DataItem, DataKind, field, iter_data

if TYPE_CHECKING:
    from genesis.engine.solvers.rigid.rigid_solver import RigidSolver


def validate_rigid_options(rigid_solver: "RigidSolver") -> None:
    """Validate RigidSolver settings required when moving rigid entities join the KKT Newton solve."""
    if rigid_solver._integrator == gs.integrator.implicitfast:
        gs.raise_exception(
            "NativeIPCCoupler moving rigid coupling does not support `gs.integrator.implicitfast`; "
            "use `gs.integrator.approximate_implicitfast` or `gs.integrator.Euler`."
        )


class RigidAdapterConfig(Config):
    """Compile-time flags for `RigidSolverAdapter`."""

    has_rigid_rows: bool


class NewtonRigidDofs(Data, kind=DataKind.SCRATCH, shape=(DOFS, ENVS)):
    """Unknowns x = dt^2 qacc of the rigid solver in the unified Newton solve and their PCG/line-search vectors."""

    x: qd.Tensor = field(float)
    x_start: qd.Tensor = field(float)
    dx: qd.Tensor = field(float)
    qacc: qd.Tensor = field(float)
    Ma: qd.Tensor = field(float)
    gradient: qd.Tensor = field(float)
    solution: qd.Tensor = field(float)
    r: qd.Tensor = field(float)
    z: qd.Tensor = field(float)
    p: qd.Tensor = field(float)
    Ap: qd.Tensor = field(float)


class NewtonRigidLinks(Data, kind=DataKind.SCRATCH, shape=(LINKS, ENVS)):
    """Per-link 6x6 spatial contact stiffness added to RigidSolver's Cholesky preconditioner."""

    stiffness: qd.Tensor = field((float, (6, 6)))


class RigidDofsInfo(Data, kind=DataKind.CONSTANT, shape=(DOFS,)):
    """Per-DOF proxy coupling metadata: contact body index (-1 if uncoupled) and convergence measurement mask."""

    body_idx: qd.Tensor = field(int)
    is_measured: qd.Tensor = field(bool)


class RigidAdapterEnvs(Data, kind=DataKind.SCRATCH, shape=(ENVS,)):
    """Per-environment rigid constraint cost and frozen-env flags."""

    rigid_cost: qd.Tensor = field(float)
    is_env_frozen: qd.Tensor = field(bool)


class RigidKinematics(Data, kind=DataKind.SCRATCH):
    """Scratch forward kinematics of q1(x) and its link motion derivatives, separate from live solver state."""

    qpos: qd.Tensor = field(float, shape=(QS, ENVS))
    links_pos: qd.Tensor = field((float, 3), shape=(LINKS, ENVS))
    links_quat: qd.Tensor = field((float, 4), shape=(LINKS, ENVS))
    joints_xanchor: qd.Tensor = field((float, 3), shape=(JOINTS, ENVS))
    joints_xaxis: qd.Tensor = field((float, 3), shape=(JOINTS, ENVS))
    dofs_motion_vel: qd.Tensor = field((float, 3), shape=(DOFS, ENVS))
    dofs_motion_ang: qd.Tensor = field((float, 3), shape=(DOFS, ENVS))


# ------------------------------------------------------------------------------------
# ------------------------------ extra Hessian hook ----------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def func_spatial_vector(lin: qd.types.vector(3), ang: qd.types.vector(3)):
    """Pack linear and angular 3-vectors into a 6-vector, linear part first."""
    spatial = qd.Vector.zero(gs.qd_float, 6)
    spatial[0:3] = lin
    spatial[3:6] = ang
    return spatial


@qd.func
def func_add_dof_ancestor_hessian(
    i_b: int,
    i_l1: int,
    i_d1: int,
    i_slot1: int,
    stiffness_cdof1: qd.types.vector(6),
    dofs_state: DofsState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    links_info: LinksInfo,
    rigid_config: qd.template(),
):
    """Accumulate J_l^T K_l J_l entries between `i_d1` and its same-link/ancestor DOFs into `nt_H`."""
    i_l2 = i_l1
    while i_l2 >= 0:
        I_l2 = [i_l2, i_b] if qd.static(rigid_config.batch_links_info) else i_l2
        d2_end = qd.select(i_l2 == i_l1, i_d1 + 1, links_info.dof_end[I_l2])
        for i_d2 in range(links_info.dof_start[I_l2], d2_end):
            value = stiffness_cdof1.dot(
                func_spatial_vector(dofs_state.cdof_vel[i_d2, i_b], dofs_state.cdof_ang[i_d2, i_b])
            )
            if qd.static(rigid_config.enable_jacobi_equilibration):
                value = value * constraint_state.nt_jacobi[i_d1, i_b] * constraint_state.nt_jacobi[i_d2, i_b]
            i_slot2 = island_state.dofs_slot_idx[i_d2, i_b]
            i_row = qd.select(i_slot1 >= i_slot2, i_d1, i_d2)
            i_col = qd.select(i_slot1 >= i_slot2, i_d2, i_d1)
            constraint_state.nt_H[i_b, i_row, i_col] = constraint_state.nt_H[i_b, i_row, i_col] + value
        i_l2 = links_info.parent_idx[I_l2]


@qd.func
def func_add_link_island_hessian(
    i_b: int,
    i_l: int,
    i_island: int,
    stiffness: qd.types.matrix(6, 6),
    dofs_state: DofsState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    links_info: LinksInfo,
    rigid_config: qd.template(),
):
    """Accumulate symmetric J_l^T K_l J_l for link `i_l` into island `i_island`'s lower-triangular `nt_H`."""
    i_l1 = i_l
    while i_l1 >= 0:
        I_l1 = [i_l1, i_b] if qd.static(rigid_config.batch_links_info) else i_l1
        for i_d1 in range(links_info.dof_start[I_l1], links_info.dof_end[I_l1]):
            if island_state.dofs_island_idx[i_d1, i_b] == i_island:
                stiffness_cdof1 = stiffness @ func_spatial_vector(
                    dofs_state.cdof_vel[i_d1, i_b], dofs_state.cdof_ang[i_d1, i_b]
                )
                i_slot1 = island_state.dofs_slot_idx[i_d1, i_b]
                func_add_dof_ancestor_hessian(
                    i_b,
                    i_l1,
                    i_d1,
                    i_slot1,
                    stiffness_cdof1,
                    dofs_state,
                    island_state,
                    constraint_state,
                    links_info,
                    rigid_config,
                )
        i_l1 = links_info.parent_idx[I_l1]


@qd.data_oriented
class RigidContactStiffness:
    """Extra Hessian J_l^T K_l J_l injected into RigidSolver's per-island Cholesky preconditioner."""

    has_extra_hessian = True

    def __init__(self, rigid_links: NewtonRigidLinks, dofs_state: DofsState, links_info: LinksInfo) -> None:
        self.rigid_links = rigid_links
        self.dofs_state = dofs_state
        self.links_info = links_info

    # FIXME: Pre-flattening proxy ancestor DOF pairs at build time (or pre-assembling J_l^T K_l J_l in a separate flat
    # parallel pass) would avoid per-(i_b, i_island) serial link scanning and Cholesky-retry recomputation.
    @qd.func
    def func_add_island_hessian_per_island(
        self,
        i_b: int,
        i_island: int,
        island_state: IslandState,
        constraint_state: ConstraintState,
        rigid_config: qd.template(),
    ):
        for i_l in range(self.rigid_links.stiffness.shape[0]):
            stiffness = self.rigid_links.stiffness[i_l, i_b]
            if stiffness.norm_sqr() > 0.0:
                func_add_link_island_hessian(
                    i_b,
                    i_l,
                    i_island,
                    stiffness,
                    self.dofs_state,
                    island_state,
                    constraint_state,
                    self.links_info,
                    rigid_config,
                )


# ------------------------------------------------------------------------------------
# ------------------------------ rigid solver helpers --------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def func_gauss_cost_term(Ma: float, qf_smooth: float, qacc: float, acc_smooth: float) -> float:
    """Return one DOF's contribution to the Gauss cost 0.5 (a - a_smooth)^T M (a - a_smooth)."""
    return 0.5 * (Ma - qf_smooth) * (qacc - acc_smooth)


@qd.func
def func_rigid_gradient(Ma: float, qf_smooth: float, qfrc_constraint: float, dt: float) -> float:
    """Return the rigid cost gradient scaled by dt^4 to the displacement unknown x = dt^2 qacc."""
    return dt * dt * (Ma - qf_smooth - qfrc_constraint)


@qd.func(requires_top_level=True)
def func_rigid_update_constraint(
    rigid_cost: qd.Tensor,
    rigid_dofs: NewtonRigidDofs,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    has_rigid_rows: qd.template(),
):
    """Update RigidSolver's constraint state and cost at qacc = x / dt^2."""
    for i_d, i_b in qd.ndrange(rigid_dofs.x.shape[0], rigid_dofs.x.shape[1]):
        dt = rigid_info.substep_dt[None]
        rigid_dofs.qacc[i_d, i_b] = rigid_dofs.x[i_d, i_b] / (dt * dt)
    func_initialize_Ma(rigid_dofs.Ma, rigid_dofs.qacc, rigid_info, rigid_config)
    if qd.static(has_rigid_rows):
        func_initialize_Jaref(rigid_dofs.qacc, constraint_state, rigid_config)
        func_update_constraint(
            rigid_dofs.qacc,
            rigid_dofs.Ma,
            rigid_cost,
            dyn_state,
            island_state,
            constraint_state,
            rigid_config,
        )
    else:
        for i_b in range(rigid_dofs.x.shape[1]):
            cost = gs.qd_float(0.0)
            for i_d in range(rigid_dofs.x.shape[0]):
                cost = cost + func_gauss_cost_term(
                    rigid_dofs.Ma[i_d, i_b],
                    dyn_state.dofs.qf_smooth[i_d, i_b],
                    rigid_dofs.qacc[i_d, i_b],
                    dyn_state.dofs.acc_smooth[i_d, i_b],
                )
            rigid_cost[i_b] = cost


@qd.func
def func_rigid_solve_per_env(
    i_b: int,
    rhs: qd.Tensor,
    out: qd.Tensor,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    has_rigid_rows: qd.template(),
):
    """Solve the rigid DOF preconditioner block for environment `i_b`."""
    if qd.static(has_rigid_rows):
        for i_island in range(island_state.n_islands[i_b]):
            func_cholesky_solve_per_island(i_b, i_island, rhs, out, island_state, constraint_state, rigid_config)
    else:
        func_solve_mass_per_env(i_b, rhs, out, dyn_state, rigid_info, rigid_config)


# ------------------------------------------------------------------------------------
# ------------------------------ kinematics & tree helpers ---------------------------
# ------------------------------------------------------------------------------------


@qd.func
def func_rotation_increment(i_d: int, i_b: int, x: qd.Tensor, dyn_state: DynState, rigid_info: RigidInfo):
    """Return the link-frame rotation vector phi = dt w0 + x of a free or spherical joint starting at `i_d`."""
    dt = rigid_info.substep_dt[None]
    phi = qd.Vector.zero(gs.qd_float, 3)
    for k in qd.static(range(3)):
        phi[k] = dt * dyn_state.dofs.vel[i_d + k, i_b] + x[i_d + k, i_b]
    return phi


@qd.func
def _func_integrate_link_qpos(
    i_l: int,
    i_b: int,
    x: qd.Tensor,
    kinematics: RigidKinematics,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Integrate one link's generalized coordinates `q1(x)` into scratch `kinematics.qpos`."""
    dt = rigid_info.substep_dt[None]
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    q_start = dyn_info.links.q_start[I_l]
    q_end = dyn_info.links.q_end[I_l]
    dof_start = dyn_info.links.dof_start[I_l]
    if dyn_info.links.n_dofs[I_l] == 0:
        for i_q_ in range(q_end - q_start):
            kinematics.qpos[q_start + i_q_, i_b] = rigid_info.qpos[q_start + i_q_, i_b]
    else:
        i_j = dyn_info.links.joint_start[I_l]
        I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
        joint_type = dyn_info.joints.type[I_j]
        if joint_type == gs.JOINT_TYPE.FREE:
            for k in qd.static(range(3)):
                kinematics.qpos[q_start + k, i_b] = (
                    rigid_info.qpos[q_start + k, i_b]
                    + dt * dyn_state.dofs.vel[dof_start + k, i_b]
                    + x[dof_start + k, i_b]
                )
        if joint_type == gs.JOINT_TYPE.SPHERICAL or joint_type == gs.JOINT_TYPE.FREE:
            rot_offset = 3 if joint_type == gs.JOINT_TYPE.FREE else 0
            rot0 = qd.Vector.zero(gs.qd_float, 4)
            for k in qd.static(range(4)):
                rot0[k] = rigid_info.qpos[q_start + rot_offset + k, i_b]
            phi = func_rotation_increment(dof_start + rot_offset, i_b, x, dyn_state, rigid_info)
            rot = gu.qd_transform_quat_by_quat(gu.qd_rotvec_to_quat(phi), rot0)
            for k in qd.static(range(4)):
                kinematics.qpos[q_start + rot_offset + k, i_b] = rot[k]
        else:
            for i_q_ in range(q_end - q_start):
                kinematics.qpos[q_start + i_q_, i_b] = (
                    rigid_info.qpos[q_start + i_q_, i_b]
                    + dt * dyn_state.dofs.vel[dof_start + i_q_, i_b]
                    + x[dof_start + i_q_, i_b]
                )


@qd.func
def _func_compute_link_motions(
    i_l: int,
    i_b: int,
    x: qd.Tensor,
    kinematics: RigidKinematics,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Compute world-origin spatial motion axes for all joints of link `i_l` at `q1(x)`."""
    EPS = rigid_info.EPS[None]
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    for i_j in range(dyn_info.links.joint_start[I_l], dyn_info.links.joint_end[I_l]):
        I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
        joint_type = dyn_info.joints.type[I_j]
        i_d = dyn_info.joints.dof_start[I_j]
        anchor = kinematics.joints_xanchor[i_j, i_b]
        axis = kinematics.joints_xaxis[i_j, i_b]
        if joint_type == gs.JOINT_TYPE.REVOLUTE:
            kinematics.dofs_motion_ang[i_d, i_b] = axis
            kinematics.dofs_motion_vel[i_d, i_b] = anchor.cross(axis)
        elif joint_type == gs.JOINT_TYPE.PRISMATIC:
            kinematics.dofs_motion_ang[i_d, i_b] = qd.Vector.zero(gs.qd_float, 3)
            kinematics.dofs_motion_vel[i_d, i_b] = axis
        elif joint_type == gs.JOINT_TYPE.FREE or joint_type == gs.JOINT_TYPE.SPHERICAL:
            rot_offset = 0
            if joint_type == gs.JOINT_TYPE.FREE:
                rot_offset = 3
                eye3 = qd.Matrix.identity(gs.qd_float, 3)
                for k in qd.static(range(3)):
                    kinematics.dofs_motion_ang[i_d + k, i_b] = qd.Vector.zero(gs.qd_float, 3)
                    kinematics.dofs_motion_vel[i_d + k, i_b] = eye3[:, k]
            phi = func_rotation_increment(i_d + rot_offset, i_b, x, dyn_state, rigid_info)
            rotation = gu.qd_quat_to_R(kinematics.links_quat[i_l, i_b], EPS) @ func_so3_left_jacobian(-phi)
            for k in qd.static(range(3)):
                ang = rotation[:, k]
                kinematics.dofs_motion_ang[i_d + rot_offset + k, i_b] = ang
                kinematics.dofs_motion_vel[i_d + rot_offset + k, i_b] = anchor.cross(ang)


@qd.func(requires_top_level=True)
def func_compute_kinematics(
    x: qd.Tensor,
    kinematics: RigidKinematics,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    has_motions: qd.template(),
):
    """Evaluate q1(x), forward kinematics on scratch buffers, and optionally link motion derivatives."""
    n_envs = kinematics.qpos.shape[1]
    for i_l, i_b in qd.ndrange(kinematics.links_pos.shape[0], n_envs):
        _func_integrate_link_qpos(i_l, i_b, x, kinematics, dyn_state, dyn_info, rigid_info, rigid_config)

    for i_e, i_b in qd.ndrange(dyn_info.entities.link_start.shape[0], n_envs):
        func_forward_kinematics_scratch(
            i_b,
            i_e,
            0,
            0,
            0,
            kinematics.qpos,
            kinematics.links_pos,
            kinematics.links_quat,
            kinematics.joints_xanchor,
            kinematics.joints_xaxis,
            dyn_state,
            dyn_info,
            rigid_info,
            rigid_config,
        )

    if qd.static(has_motions):
        for i_l, i_b in qd.ndrange(kinematics.links_pos.shape[0], n_envs):
            _func_compute_link_motions(i_l, i_b, x, kinematics, dyn_state, dyn_info, rigid_info, rigid_config)


@qd.func
def func_link_twist(
    i_l: int,
    i_b: int,
    point: qd.types.vector(3),
    src: qd.Tensor,
    kinematics: RigidKinematics,
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    """Compute the world twist (displacement of `point`, angular velocity) along DOF vector `src`."""
    motion_vel = qd.Vector.zero(gs.qd_float, 3)
    motion_ang = qd.Vector.zero(gs.qd_float, 3)
    j_l = i_l
    while j_l >= 0:
        J_l = [j_l, i_b] if qd.static(rigid_config.batch_links_info) else j_l
        for i_d in range(dyn_info.links.dof_start[J_l], dyn_info.links.dof_end[J_l]):
            motion_vel = motion_vel + kinematics.dofs_motion_vel[i_d, i_b] * src[i_d, i_b]
            motion_ang = motion_ang + kinematics.dofs_motion_ang[i_d, i_b] * src[i_d, i_b]
        j_l = dyn_info.links.parent_idx[J_l]
    return motion_vel + motion_ang.cross(point), motion_ang


@qd.func
def func_link_wrench_to_dofs(
    i_l: int,
    i_b: int,
    point: qd.types.vector(3),
    force: qd.types.vector(3),
    torque: qd.types.vector(3),
    out: qd.Tensor,
    kinematics: RigidKinematics,
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    """Add the generalized force of wrench `(force, torque)` at `point` to DOF vector `out`."""
    torque_origin = torque + point.cross(force)
    j_l = i_l
    while j_l >= 0:
        J_l = [j_l, i_b] if qd.static(rigid_config.batch_links_info) else j_l
        for i_d in range(dyn_info.links.dof_start[J_l], dyn_info.links.dof_end[J_l]):
            qd.atomic_add(
                out[i_d, i_b],
                kinematics.dofs_motion_vel[i_d, i_b].dot(force)
                + kinematics.dofs_motion_ang[i_d, i_b].dot(torque_origin),
            )
        j_l = dyn_info.links.parent_idx[J_l]


@qd.func
def _func_link_chain_curvature(
    i_l: int,
    i_b: int,
    surface_radius: float,
    rigid_dofs: NewtonRigidDofs,
    kinematics: RigidKinematics,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
) -> float:
    """Bound the second-order FK surface curvature along link `i_l`'s kinematic chain."""
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    reach = surface_radius + dyn_info.links.inertial_pos[I_l].norm()
    speed = gs.qd_float(0.0)
    omega = gs.qd_float(0.0)
    extra = gs.qd_float(0.0)
    j_l = i_l
    while j_l >= 0:
        J_l = [j_l, i_b] if qd.static(rigid_config.batch_links_info) else j_l
        travel = gs.qd_float(0.0)
        for i_j in range(dyn_info.links.joint_start[J_l], dyn_info.links.joint_end[J_l]):
            I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
            joint_type = dyn_info.joints.type[I_j]
            i_d = dyn_info.joints.dof_start[I_j]
            reach_joint = reach + dyn_info.joints.pos[I_j].norm()
            if joint_type == gs.JOINT_TYPE.REVOLUTE:
                speed = speed + qd.abs(rigid_dofs.dx[i_d, i_b]) * reach_joint
                omega = omega + qd.abs(rigid_dofs.dx[i_d, i_b])
            elif joint_type == gs.JOINT_TYPE.PRISMATIC:
                q_start = dyn_info.joints.q_start[I_j]
                q_rel = kinematics.qpos[q_start, i_b] - rigid_info.qpos0[q_start, i_b]
                travel = travel + qd.max(qd.abs(q_rel), qd.abs(q_rel + rigid_dofs.dx[i_d, i_b]))
                speed = speed + qd.abs(rigid_dofs.dx[i_d, i_b])
            elif joint_type == gs.JOINT_TYPE.FREE or joint_type == gs.JOINT_TYPE.SPHERICAL:
                rot_offset = 3 if joint_type == gs.JOINT_TYPE.FREE else 0
                rate_vec = qd.Vector.zero(gs.qd_float, 3)
                for k in qd.static(range(3)):
                    rate_vec[k] = rigid_dofs.dx[i_d + rot_offset + k, i_b]
                rate = rate_vec.norm()
                speed = speed + rate * reach_joint
                omega = omega + rate
                extra = extra + 0.5 * rate * rate * reach_joint
            reach = reach_joint
        reach = reach + travel + dyn_info.links.pos[J_l].norm()
        j_l = dyn_info.links.parent_idx[J_l]
    return 2.0 * omega * speed + extra


# ------------------------------------------------------------------------------------
# -------------------------------- polymorphic system --------------------------------
# ------------------------------------------------------------------------------------


@qd.data_oriented
class RigidSolverAdapter:
    """Matrix-free Newton DOF and Krylov block adapter wrapping RigidSolver's constraint solve."""

    def __init__(
        self,
        n_envs: int,
        rigid_solver: "RigidSolver",
        dofs_body_idx: np.ndarray,
        dofs_is_measured: np.ndarray,
    ) -> None:
        self._dyn_state: DynState = rigid_solver.dyn_state
        self._dyn_info: DynInfo = rigid_solver.dyn_info
        self._rigid_info: RigidInfo = rigid_solver.rigid_info
        self._rigid_config = rigid_solver.rigid_config
        self._island_state: IslandState = rigid_solver.island_state
        self._constraint_state: ConstraintState = rigid_solver.constraint_solver.constraint_state

        has_rigid_rows = not rigid_solver._disable_constraint and rigid_solver.constraint_solver is not None
        self.adapter_config = RigidAdapterConfig(has_rigid_rows=has_rigid_rows)
        n_dofs = rigid_solver.n_dofs_
        n_links = rigid_solver.n_links_
        n_qs = rigid_solver.n_qs_
        n_joints = rigid_solver.n_joints_
        self.rigid_dofs = NewtonRigidDofs(sizes={DOFS: n_dofs, ENVS: n_envs})
        self.rigid_links = NewtonRigidLinks(sizes={LINKS: n_links, ENVS: n_envs})
        self.rigid_dofs_info = RigidDofsInfo(sizes={DOFS: n_dofs})
        self.rigid_envs = RigidAdapterEnvs(sizes={ENVS: n_envs})
        self.kinematics = RigidKinematics(
            sizes={QS: n_qs, LINKS: n_links, JOINTS: n_joints, DOFS: n_dofs, ENVS: n_envs}
        )
        self.rigid_dofs_info.body_idx.from_numpy(dofs_body_idx.astype(gs.np_int, copy=False))
        self.rigid_dofs_info.is_measured.from_numpy(dofs_is_measured.astype(bool, copy=False))
        self.rigid_contact_stiffness = RigidContactStiffness(
            self.rigid_links, self._dyn_state.dofs, self._dyn_info.links
        )

    def build(self, stages: NewtonStages) -> None:
        """Register rigid DOFs, energy, and matrix-free Krylov block into the Newton solver stages."""
        stages.dofs.add(self)
        stages.energies.add(self)
        stages.krylov_blocks.add(self)

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield fixed-size Data structs owned by the adapter (freed by Simulator.destroy)."""
        for attr in ("rigid_dofs", "rigid_links", "rigid_dofs_info", "rigid_envs", "kinematics"):
            yield from iter_data(self, attr)

    # ---------------------- Kinematics & Jacobian API (@qd.func) -------------------------

    @qd.func(requires_top_level=True)
    def func_compute_kinematics(self, has_motions: qd.template()):
        """Evaluate scratch forward kinematics at `rigid_dofs.x`, optionally computing motion axes."""
        func_compute_kinematics(
            self.rigid_dofs.x,
            self.kinematics,
            self._dyn_state,
            self._dyn_info,
            self._rigid_info,
            self._rigid_config,
            has_motions=has_motions,
        )

    @qd.func
    def func_link_twist(self, i_l: int, i_b: int, point: qd.types.vector(3), dof_vec: qd.Tensor):
        """Return world twist (displacement at `point`, angular increment) of link `i_l` along `dof_vec`."""
        return func_link_twist(i_l, i_b, point, dof_vec, self.kinematics, self._dyn_info, self._rigid_config)

    @qd.func
    def func_add_link_wrench(
        self,
        i_l: int,
        i_b: int,
        point: qd.types.vector(3),
        force: qd.types.vector(3),
        torque: qd.types.vector(3),
        dof_out: qd.Tensor,
    ):
        """Accumulate J_l^T (force, torque) applied at `point` on link `i_l` into `dof_out`."""
        func_link_wrench_to_dofs(
            i_l, i_b, point, force, torque, dof_out, self.kinematics, self._dyn_info, self._rigid_config
        )

    @qd.func
    def func_link_chain_curvature(self, i_l: int, i_b: int, surface_radius: float) -> float:
        """Bound the second-order FK surface curvature along link `i_l`'s kinematic chain."""
        return _func_link_chain_curvature(
            i_l,
            i_b,
            surface_radius,
            self.rigid_dofs,
            self.kinematics,
            self._dyn_info,
            self._rigid_info,
            self._rigid_config,
        )

    # ---------------------- DofHandlers protocol (@qd.func) ------------------------------

    @qd.func
    def func_count_rows(self) -> int:
        """Rigid DOFs are matrix-free and own zero BCOO rows."""
        return gs.qd_int(0)

    @qd.func(requires_top_level=True)
    def func_derive_solve_scope(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        """Rigid DOFs own no rows, so their solve scope publishes nothing."""
        pass

    @qd.func(requires_top_level=True)
    def func_init_solve(self, envs: NewtonEnvsState):
        """Initialize rigid DOF unknowns and group RigidSolver constraint rows by island."""
        n_envs = self.rigid_dofs.x.shape[1]
        for i_d, i_b in qd.ndrange(self.rigid_dofs.x.shape[0], n_envs):
            dt = self._rigid_info.substep_dt[None]
            qacc = self._dyn_state.dofs.acc_smooth[i_d, i_b]
            if qd.static(self.adapter_config.has_rigid_rows):
                if self._constraint_state.n_rows[i_b] > 0 and self._constraint_state.is_warmstart[i_b]:
                    qacc = self._constraint_state.qacc_ws[i_d, i_b]
            x_val = dt * dt * qacc
            if self.rigid_dofs_info.body_idx[i_d] >= 0:
                x_val = -dt * self._dyn_state.dofs.vel[i_d, i_b]
            self.rigid_dofs.x[i_d, i_b] = x_val
            self.rigid_dofs.gradient[i_d, i_b] = 0.0
        for i_l, i_b in qd.ndrange(*self.rigid_links.stiffness.shape):
            self.rigid_links.stiffness[i_l, i_b] = qd.Matrix.zero(gs.qd_float, 6, 6)
        for i_b in range(n_envs):
            self.rigid_envs.is_env_frozen[i_b] = False

        if qd.static(not self.adapter_config.has_rigid_rows):
            for i_l, i_b in qd.ndrange(*self._dyn_state.links.is_constrained.shape):
                self._dyn_state.links.is_constrained[i_l, i_b] = False
        else:
            if qd.static(self._rigid_config.enable_signorini_contact):
                for i_cone, i_b in qd.ndrange(*self._constraint_state.cone_latch.shape):
                    self._constraint_state.cone_latch[i_cone, i_b] = -1.0
            N_LANES = qd.static(32 if self._rigid_config.enable_cooperative_constraint_kernels else 1)
            if qd.static(self._rigid_config.enable_cooperative_constraint_kernels):
                qd.loop_config(name="ipc_rigid_group_rows", block_dim=N_LANES)
            for i_b, tid in qd.ndrange(n_envs, N_LANES):
                func_group_rows_by_island_per_env(
                    i_b, tid, self._island_state, self._constraint_state, self._rigid_config
                )
            for i_b in range(n_envs):
                for i_island in range(self._island_state.n_islands[i_b]):
                    self._constraint_state.island.is_improved[i_island, i_b] = True

    @qd.func(requires_top_level=True)
    def func_retrieve_solution(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        """Record rigid DOF Newton direction `dx = -solution` and update `max_displacement`."""
        for i_d, i_b in qd.ndrange(*self.rigid_dofs.x.shape):
            if envs.is_active[i_b]:
                dx = -self.rigid_dofs.solution[i_d, i_b]
                self.rigid_dofs.dx[i_d, i_b] = dx
                self.rigid_dofs.x_start[i_d, i_b] = self.rigid_dofs.x[i_d, i_b]
                if self.rigid_dofs_info.is_measured[i_d]:
                    qd.atomic_max(envs.max_displacement[i_b], qd.abs(dx))

    @qd.func(requires_top_level=True)
    def func_scale_direction(self, envs_mask: qd.Tensor, scale: qd.Tensor):
        """Scale rigid DOF search direction by per-env `scale`."""
        for i_d, i_b in qd.ndrange(*self.rigid_dofs.dx.shape):
            if envs_mask[i_b]:
                self.rigid_dofs.dx[i_d, i_b] = scale[i_b] * self.rigid_dofs.dx[i_d, i_b]

    @qd.func(requires_top_level=True)
    def func_step_forward(self, envs_mask: qd.Tensor, alpha: qd.Tensor, errno: qd.Tensor):
        """Advance rigid DOF unknowns to trial step `alpha[i_b]`."""
        for i_d, i_b in qd.ndrange(*self.rigid_dofs.x.shape):
            if envs_mask[i_b]:
                self.rigid_dofs.x[i_d, i_b] = (
                    self.rigid_dofs.x_start[i_d, i_b] + alpha[i_b] * self.rigid_dofs.dx[i_d, i_b]
                )

    @qd.func(requires_top_level=True)
    def func_commit_solve(self, envs: NewtonEnvsState, errno: qd.Tensor):
        """Write solved accelerations and constraint forces back to RigidSolver, freezing failed envs."""
        n_envs = self.rigid_dofs.x.shape[1]
        for i_b in range(n_envs):
            self.rigid_envs.is_env_frozen[i_b] = errno[i_b] != 0
        for i_d, i_b in qd.ndrange(self.rigid_dofs.x.shape[0], n_envs):
            dt = self._rigid_info.substep_dt[None]
            if self.rigid_envs.is_env_frozen[i_b]:
                self.rigid_dofs.x[i_d, i_b] = dt * dt * self._dyn_state.dofs.acc_smooth[i_d, i_b]
        func_rigid_update_constraint(
            self.rigid_envs.rigid_cost,
            self.rigid_dofs,
            self._dyn_state,
            self._island_state,
            self._constraint_state,
            self._rigid_info,
            self._rigid_config,
            self.adapter_config.has_rigid_rows,
        )
        for i_d, i_b in qd.ndrange(self.rigid_dofs.x.shape[0], n_envs):
            if qd.static(self.adapter_config.has_rigid_rows):
                self._constraint_state.qacc[i_d, i_b] = self.rigid_dofs.qacc[i_d, i_b]
                self._constraint_state.qfrc_constraint[i_d, i_b] = (
                    self.rigid_dofs.Ma[i_d, i_b] - self._dyn_state.dofs.qf_smooth[i_d, i_b]
                )
            else:
                self._dyn_state.dofs.acc[i_d, i_b] = self.rigid_dofs.qacc[i_d, i_b]
                self._dyn_state.dofs.force[i_d, i_b] = self.rigid_dofs.Ma[i_d, i_b]

    # ---------------------- EnergyHandlers protocol (@qd.func) ---------------------------

    @qd.func(requires_top_level=True)
    def func_eval_energy(self, energies: qd.Tensor, envs_mask: qd.Tensor):
        """Accumulate dt^4-scaled rigid constraint cost into per-environment `energies`."""
        func_rigid_update_constraint(
            self.rigid_envs.rigid_cost,
            self.rigid_dofs,
            self._dyn_state,
            self._island_state,
            self._constraint_state,
            self._rigid_info,
            self._rigid_config,
            self.adapter_config.has_rigid_rows,
        )
        for i_b in range(energies.shape[0]):
            if envs_mask[i_b]:
                dt = self._rigid_info.substep_dt[None]
                dt_sq = dt * dt
                energies[i_b] = energies[i_b] + (dt_sq * dt_sq) * self.rigid_envs.rigid_cost[i_b]

    # ---------------------- KrylovBlockHandlers protocol (@qd.func) ----------------------

    @qd.func(requires_top_level=True)
    def func_krylov_factorize(self, envs: NewtonEnvsState):
        """Add rigid constraint gradient to `rigid_dofs.gradient` and factorize the Cholesky preconditioner."""
        func_rigid_update_constraint(
            self.rigid_envs.rigid_cost,
            self.rigid_dofs,
            self._dyn_state,
            self._island_state,
            self._constraint_state,
            self._rigid_info,
            self._rigid_config,
            self.adapter_config.has_rigid_rows,
        )
        for i_d, i_b in qd.ndrange(*self.rigid_dofs.x.shape):
            dt = self._rigid_info.substep_dt[None]
            qfrc_constraint = gs.qd_float(0.0)
            if qd.static(self.adapter_config.has_rigid_rows):
                qfrc_constraint = self._constraint_state.qfrc_constraint[i_d, i_b]
            self.rigid_dofs.gradient[i_d, i_b] = self.rigid_dofs.gradient[i_d, i_b] + func_rigid_gradient(
                self.rigid_dofs.Ma[i_d, i_b], self._dyn_state.dofs.qf_smooth[i_d, i_b], qfrc_constraint, dt
            )
        if qd.static(self.adapter_config.has_rigid_rows):
            func_hessian_and_cholesky_factor_direct(
                self._island_state,
                self._constraint_state,
                self._rigid_info,
                self._rigid_config,
                compute_envelope=True,
                extra_hessian=self.rigid_contact_stiffness,
            )

    @qd.func(requires_top_level=True)
    def func_krylov_init(self, envs: NewtonEnvsState):
        """Initialize rigid DOF PCG vectors and accumulate initial r . z per active env."""
        n_dofs = self.rigid_dofs.x.shape[0]
        n_envs = self.rigid_dofs.x.shape[1]
        for i_d, i_b in qd.ndrange(n_dofs, n_envs):
            self.rigid_dofs.r[i_d, i_b] = self.rigid_dofs.gradient[i_d, i_b]
            self.rigid_dofs.solution[i_d, i_b] = 0.0
            self.rigid_dofs.Ap[i_d, i_b] = 0.0
            self.rigid_dofs.z[i_d, i_b] = 0.0
        for i_b in range(n_envs):
            if envs.is_pcg_active[i_b]:
                func_rigid_solve_per_env(
                    i_b,
                    self.rigid_dofs.r,
                    self.rigid_dofs.z,
                    self._dyn_state,
                    self._island_state,
                    self._constraint_state,
                    self._rigid_info,
                    self._rigid_config,
                    self.adapter_config.has_rigid_rows,
                )
        for i_d, i_b in qd.ndrange(n_dofs, n_envs):
            self.rigid_dofs.p[i_d, i_b] = self.rigid_dofs.z[i_d, i_b]
            if envs.is_pcg_active[i_b]:
                qd.atomic_add(envs.rz[i_b], self.rigid_dofs.r[i_d, i_b] * self.rigid_dofs.z[i_d, i_b])

    @qd.func(requires_top_level=True)
    def func_krylov_matvec(self, envs: NewtonEnvsState):
        """Add rigid block matvec (M + J^T D J) p to `rigid_dofs.Ap` and accumulate p . Ap."""
        n_dofs = self.rigid_dofs.p.shape[0]
        n_envs = self.rigid_dofs.p.shape[1]
        for i_d, i_b in qd.ndrange(n_dofs, n_envs):
            if envs.is_pcg_active[i_b]:
                Ma_entry = gs.qd_float(0.0)
                for j_d in range(
                    self._rigid_info.dofs_mass_block_start[i_d], self._rigid_info.dofs_mass_block_end[i_d]
                ):
                    Ma_entry = Ma_entry + self._rigid_info.mass_mat[i_d, j_d, i_b] * self.rigid_dofs.p[j_d, i_b]
                self.rigid_dofs.Ap[i_d, i_b] = self.rigid_dofs.Ap[i_d, i_b] + Ma_entry
        if qd.static(self.adapter_config.has_rigid_rows):
            for i_b in range(n_envs):
                if envs.is_pcg_active[i_b]:
                    for i_c in range(self._constraint_state.n_rows[i_b]):
                        if self._constraint_state.is_active[i_c, i_b]:
                            jac_p = gs.qd_float(0.0)
                            for i_d_ in range(self._constraint_state.jac_n_dofs[i_c, i_b]):
                                i_d = self._constraint_state.jac_dofs_idx[i_c, i_d_, i_b]
                                jac_p = jac_p + self._constraint_state.jac[i_c, i_d, i_b] * self.rigid_dofs.p[i_d, i_b]
                            efc_D_jac_p = self._constraint_state.efc_D[i_c, i_b] * jac_p
                            for i_d_ in range(self._constraint_state.jac_n_dofs[i_c, i_b]):
                                i_d = self._constraint_state.jac_dofs_idx[i_c, i_d_, i_b]
                                self.rigid_dofs.Ap[i_d, i_b] = (
                                    self.rigid_dofs.Ap[i_d, i_b]
                                    + self._constraint_state.jac[i_c, i_d, i_b] * efc_D_jac_p
                                )
        for i_d, i_b in qd.ndrange(n_dofs, n_envs):
            if envs.is_pcg_active[i_b]:
                qd.atomic_add(envs.p_dot_ap[i_b], self.rigid_dofs.p[i_d, i_b] * self.rigid_dofs.Ap[i_d, i_b])

    @qd.func(requires_top_level=True)
    def func_krylov_step(self, envs: NewtonEnvsState):
        """Update rigid DOF PCG solution and residual, precondition `r -> z`, and accumulate `rz_next`."""
        n_dofs = self.rigid_dofs.p.shape[0]
        n_envs = self.rigid_dofs.p.shape[1]
        for i_d, i_b in qd.ndrange(n_dofs, n_envs):
            if envs.is_pcg_active[i_b]:
                pcg_alpha = envs.pcg_alpha[i_b]
                self.rigid_dofs.solution[i_d, i_b] = (
                    self.rigid_dofs.solution[i_d, i_b] + pcg_alpha * self.rigid_dofs.p[i_d, i_b]
                )
                self.rigid_dofs.r[i_d, i_b] = self.rigid_dofs.r[i_d, i_b] - pcg_alpha * self.rigid_dofs.Ap[i_d, i_b]
        for i_b in range(n_envs):
            if envs.is_pcg_active[i_b]:
                func_rigid_solve_per_env(
                    i_b,
                    self.rigid_dofs.r,
                    self.rigid_dofs.z,
                    self._dyn_state,
                    self._island_state,
                    self._constraint_state,
                    self._rigid_info,
                    self._rigid_config,
                    self.adapter_config.has_rigid_rows,
                )
        for i_d, i_b in qd.ndrange(n_dofs, n_envs):
            if envs.is_pcg_active[i_b]:
                qd.atomic_add(envs.rz_next[i_b], self.rigid_dofs.r[i_d, i_b] * self.rigid_dofs.z[i_d, i_b])

    @qd.func(requires_top_level=True)
    def func_krylov_update_direction(self, envs: NewtonEnvsState):
        """Reset `Ap` and update rigid DOF PCG search direction `p`."""
        for i_d, i_b in qd.ndrange(*self.rigid_dofs.p.shape):
            self.rigid_dofs.Ap[i_d, i_b] = 0.0
            if envs.is_pcg_active[i_b]:
                self.rigid_dofs.p[i_d, i_b] = (
                    self.rigid_dofs.z[i_d, i_b] + envs.pcg_beta[i_b] * self.rigid_dofs.p[i_d, i_b]
                )
