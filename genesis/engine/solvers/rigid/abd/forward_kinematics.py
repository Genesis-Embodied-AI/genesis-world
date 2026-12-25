"""
Forward kinematics, velocity propagation, and geometry updates for rigid body simulation.

This module contains Quadrants kernels and functions for:
- Forward kinematics computation (link and joint pose updates)
- Velocity propagation through kinematic chains
- Link acceleration propagation
- Composite inertia and link force folds
- Geometry pose and vertex updates
- Center of mass calculations
- AABB updates for collision detection
- Hibernation management for inactive entities
"""

from enum import IntEnum

import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from genesis.grad.bridge import register_custom_backward
from genesis.utils.data import eoa

from .manual_bw import kernel_manual_forward_kinematics_bw, kernel_manual_forward_velocity_bw
from .misc import (
    func_add_safe_backward,
    func_atomic_add_if,
    func_is_awake_link,
    func_is_awake_tree,
    func_is_mass_mat_assembled,
    func_read_field_if,
    func_write_and_read_field_if,
    func_write_field_if,
)


class LINK_SWEEP_PASS(IntEnum):
    """Select the per-link pass that func_sweep_links_by_level runs."""

    FORWARD_KINEMATICS = 0
    FORWARD_VELOCITY = 1
    ACCELERATION = 2
    INERTIA_FORCE_FOLD = 3


def reverse_cartesian_space(dyn_state, dyn_info, rigid_info, rigid_config):
    """
    Reverse an update of the cartesian space and of the velocities of the links, from the values it left.

    Every environment is reversed alike, whichever the update covered: the reversal consumes the adjoint of the poses
    and velocities it reverses, which an environment the update left unchanged holds at the state they derive from. The
    update is replayed first, stage by stage, to rebuild the intermediates that kernel_manual_forward_kinematics_bw and
    the other manual reverses read.
    """
    envs_idx = torch.arange(dyn_state.links.pos.shape[1], dtype=gs.tc_int, device=gs.device)
    kernel_forward_kinematics_replay(envs_idx, dyn_state, dyn_info, rigid_info, rigid_config, is_backward=True)
    kernel_COM_links_replay(dyn_state, dyn_info, rigid_info, rigid_config)
    kernel_update_geoms_replay(dyn_state, dyn_info, rigid_info, rigid_config)
    kernel_forward_velocity(envs_idx, dyn_state, dyn_info, rigid_info, rigid_config, is_backward=True)
    # The center of mass (COM) and the geoms both read the forward kinematics alone, so they reverse in either order
    kernel_manual_forward_velocity_bw(dyn_state, dyn_info, rigid_info, rigid_config)
    kernel_COM_links_replay.grad(dyn_state, dyn_info, rigid_info, rigid_config)
    kernel_update_geoms_replay.grad(dyn_state, dyn_info, rigid_info, rigid_config)
    kernel_manual_forward_kinematics_bw(dyn_state, dyn_info, rigid_info, rigid_config)


def reverse_forward_velocity(dyn_state, dyn_info, rigid_info, rigid_config):
    """Reverse an update of the velocities of the links, from the values it left (see reverse_cartesian_space)."""
    envs_idx = torch.arange(dyn_state.links.pos.shape[1], dtype=gs.tc_int, device=gs.device)
    kernel_forward_velocity(envs_idx, dyn_state, dyn_info, rigid_info, rigid_config, is_backward=True)
    kernel_manual_forward_velocity_bw(dyn_state, dyn_info, rigid_info, rigid_config)


@register_custom_backward(reverse_cartesian_space)
@qd.kernel(fastcache=True)
def kernel_forward_kinematics_links_geoms(
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_r, i_b_ in qd.ndrange(
        rigid_info.roots_link_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.pos))
    ):
        i_b = qd.cast(envs_idx[i_b_], qd.i32)
        i_rl = rigid_info.roots_link_idx[i_r]
        func_update_cartesian_space_root(
            i_rl,
            i_b,
            rigid_info.qpos,
            dyn_state,
            dyn_info,
            rigid_info,
            rigid_config,
            force_update_all_geoms=True,
            is_backward=False,
        )
        func_forward_velocity_root(i_rl, i_b, dyn_state, dyn_info, rigid_info, rigid_config, is_backward=False)


@register_custom_backward(reverse_cartesian_space)
@qd.kernel(fastcache=True)
def kernel_masked_forward_kinematics_links_geoms(
    envs_mask: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_r, i_b in qd.ndrange(
        rigid_info.roots_link_idx.shape[0], envs_mask.shape[0], axes=qd.static(eoa(dyn_state.links.pos))
    ):
        if envs_mask[i_b]:
            i_rl = rigid_info.roots_link_idx[i_r]
            func_update_cartesian_space_root(
                i_rl,
                i_b,
                rigid_info.qpos,
                dyn_state,
                dyn_info,
                rigid_info,
                rigid_config,
                force_update_all_geoms=True,
                is_backward=False,
            )
            func_forward_velocity_root(i_rl, i_b, dyn_state, dyn_info, rigid_info, rigid_config, is_backward=False)


@qd.kernel(fastcache=True)
def kernel_forward_kinematics(
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_r, i_b_ in qd.ndrange(
        rigid_info.roots_link_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.pos))
    ):
        i_b = qd.cast(envs_idx[i_b_], qd.i32)
        i_rl = rigid_info.roots_link_idx[i_r]
        func_update_kinematics_root(i_rl, i_b, dyn_state, dyn_info, rigid_info, rigid_config)


@qd.kernel(fastcache=True)
def kernel_masked_forward_kinematics(
    envs_mask: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_r, i_b in qd.ndrange(
        rigid_info.roots_link_idx.shape[0], envs_mask.shape[0], axes=qd.static(eoa(dyn_state.links.pos))
    ):
        if envs_mask[i_b]:
            i_rl = rigid_info.roots_link_idx[i_r]
            func_update_kinematics_root(i_rl, i_b, dyn_state, dyn_info, rigid_info, rigid_config)


@register_custom_backward(reverse_forward_velocity)
@qd.kernel(fastcache=True)
def kernel_forward_velocity(
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_backward: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_r, i_b_ in qd.ndrange(
        rigid_info.roots_link_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.pos))
    ):
        i_b = qd.cast(envs_idx[i_b_], qd.i32)
        i_rl = rigid_info.roots_link_idx[i_r]
        func_forward_velocity_root(i_rl, i_b, dyn_state, dyn_info, rigid_info, rigid_config, is_backward)


@register_custom_backward(reverse_forward_velocity)
@qd.kernel(fastcache=True)
def kernel_masked_forward_velocity(
    envs_mask: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_backward: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_r, i_b in qd.ndrange(
        rigid_info.roots_link_idx.shape[0], envs_mask.shape[0], axes=qd.static(eoa(dyn_state.links.pos))
    ):
        if envs_mask[i_b]:
            i_rl = rigid_info.roots_link_idx[i_r]
            func_forward_velocity_root(i_rl, i_b, dyn_state, dyn_info, rigid_info, rigid_config, is_backward)


@qd.func
def func_update_kinematics_root(
    i_rl: int, i_b: int, dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Compute the poses of the links of kinematic root i_rl of env i_b, its center of mass and its link velocities.

    One thread walks the whole span of the root (see roots_link_idx in rigid/data.py), parents first, both its static
    links and those of its trees, so a tree reads the pose of the static link it hangs from after the walk wrote it.
    The velocities read the center of mass, so they follow in a second walk. Runs for a scene simulated without
    dynamics, where no link sleeps.
    """
    func_forward_kinematics_root(
        i_rl, i_b, rigid_info.qpos, dyn_state, dyn_info, rigid_info, rigid_config, is_backward=False
    )
    func_COM_root(i_rl, i_b, dyn_state, dyn_info, rigid_info, rigid_config)
    func_forward_velocity_root(i_rl, i_b, dyn_state, dyn_info, rigid_info, rigid_config, is_backward=False)


@qd.func
def func_COM_root_sum(
    i_rl, i_b, dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Compute the mass and the center of mass of a kinematic root.

    Sums the links of kinematic root i_rl of env i_b, reading the world pose of the inertial frame of each, which must
    be current.
    """
    EPS = rigid_info.EPS[None]
    i_l_end = rigid_info.links_root_end[i_rl]

    dyn_state.links.root_COM_bw[i_rl, i_b] = qd.Vector.zero(gs.qd_float, 3)
    dyn_state.links.mass_sum[i_rl, i_b] = 0.0
    # The walk covers the link span of the root and gates each link on its root (see roots_link_idx in rigid/data.py),
    # so a root spanning several entities, one attached beneath another, sums every link of its own before it divides
    for i_l in range(i_rl, i_l_end):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        if dyn_info.links.root_idx[I_l] == i_rl:
            mass = dyn_info.links.inertial_mass[I_l]
            dyn_state.links.mass_sum[i_rl, i_b] = dyn_state.links.mass_sum[i_rl, i_b] + mass
            dyn_state.links.root_COM_bw[i_rl, i_b] = (
                dyn_state.links.root_COM_bw[i_rl, i_b] + mass * dyn_state.links.inertial_pos_bw[i_l, i_b]
            )

    mass_sum = dyn_state.links.mass_sum[i_rl, i_b]
    if mass_sum > EPS:
        dyn_state.links.root_COM[i_rl, i_b] = dyn_state.links.root_COM_bw[i_rl, i_b] / mass_sum
    else:
        dyn_state.links.root_COM[i_rl, i_b] = dyn_state.links.inertial_pos_bw[i_rl, i_b]


@qd.func
def func_COM_link(i_l, i_b, dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()):
    """Compute the quantities of a link that follow from the center of mass of its kinematic root.

    Writes, for link i_l of env i_b, the center of mass of its root, its inertia about it and the motion subspace of its
    dofs about the center of mass. The center of mass of the root must be current (see func_COM_root_sum).
    """
    EPS = rigid_info.EPS[None]
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    i_rl = dyn_info.links.root_idx[I_l]
    root_COM = dyn_state.links.root_COM[i_rl, i_b]
    # The root link holds the center of mass of its root already (see func_COM_root_sum). Copying it onto itself would
    # make its reverse clear the adjoint that the other links of the root add to it, concurrently when one thread takes
    # each link (see func_COM_links).
    if i_l != i_rl:
        dyn_state.links.root_COM[i_l, i_b] = root_COM
    dyn_state.links.inertial_pos[i_l, i_b] = dyn_state.links.inertial_pos_bw[i_l, i_b] - root_COM
    (
        dyn_state.links.cinr_inertial[i_l, i_b],
        dyn_state.links.cinr_pos[i_l, i_b],
        dyn_state.links.cinr_quat[i_l, i_b],
        dyn_state.links.cinr_mass[i_l, i_b],
    ) = gu.qd_transform_inertia_by_trans_quat(
        dyn_info.links.inertial_i[I_l],
        dyn_info.links.inertial_mass[I_l],
        dyn_state.links.inertial_pos[i_l, i_b],
        dyn_state.links.inertial_quat[i_l, i_b],
        EPS,
    )

    for i_j in range(dyn_info.links.joint_start[I_l], dyn_info.links.joint_end[I_l]):
        offset_pos = root_COM - dyn_state.joints.xanchor[i_j, i_b]
        I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
        joint_type = dyn_info.joints.type[I_j]

        i_d_start = dyn_info.joints.dof_start[I_j]

        if joint_type == gs.JOINT_TYPE.REVOLUTE:
            dyn_state.dofs.cdof_ang[i_d_start, i_b] = dyn_state.joints.xaxis[i_j, i_b]
            dyn_state.dofs.cdof_vel[i_d_start, i_b] = dyn_state.joints.xaxis[i_j, i_b].cross(offset_pos)
        elif joint_type == gs.JOINT_TYPE.PRISMATIC:
            dyn_state.dofs.cdof_ang[i_d_start, i_b] = qd.Vector.zero(gs.qd_float, 3)
            dyn_state.dofs.cdof_vel[i_d_start, i_b] = dyn_state.joints.xaxis[i_j, i_b]
        elif joint_type == gs.JOINT_TYPE.SPHERICAL:
            xmat_T = gu.qd_quat_to_R(dyn_state.links.quat[i_l, i_b], EPS).transpose()
            for i in qd.static(range(3)):
                dyn_state.dofs.cdof_ang[i + i_d_start, i_b] = xmat_T[i, :]
                dyn_state.dofs.cdof_vel[i + i_d_start, i_b] = xmat_T[i, :].cross(offset_pos)
        elif joint_type == gs.JOINT_TYPE.FREE:
            for i in qd.static(range(3)):
                dyn_state.dofs.cdof_ang[i + i_d_start, i_b] = qd.Vector.zero(gs.qd_float, 3)
                dyn_state.dofs.cdof_vel[i + i_d_start, i_b] = qd.Vector.zero(gs.qd_float, 3)
                dyn_state.dofs.cdof_vel[i + i_d_start, i_b][i] = 1.0

            xmat_T = gu.qd_quat_to_R(dyn_state.links.quat[i_l, i_b], EPS).transpose()
            for i in qd.static(range(3)):
                dyn_state.dofs.cdof_ang[i + i_d_start + 3, i_b] = xmat_T[i, :]
                dyn_state.dofs.cdof_vel[i + i_d_start + 3, i_b] = xmat_T[i, :].cross(offset_pos)


@qd.func
def func_COM_root(
    i_rl: int, i_b: int, dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Compute the center of mass of a kinematic root and the inertia of each of its links about it.

    One call handles kinematic root i_rl of env i_b in a single thread: the inertial frames of its links, their
    mass-weighted mean position, then the quantities of each link that follow from it (see func_COM_link). A sleeping
    link keeps a valid pose, so the walk reads every link of the root whatever its sleep state. A root that is itself a
    tree root sleeps with its tree and keeps the values of its last awake step. A fixed root never sleeps, so its center
    of mass follows its trees whatever their sleep state.
    """
    i_b = qd.cast(i_b, qd.i32)
    if func_is_awake_link(i_rl, i_b, dyn_state, rigid_config):
        i_l_end = rigid_info.links_root_end[i_rl]
        for i_l in range(i_rl, i_l_end):
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            if dyn_info.links.root_idx[I_l] == i_rl:
                (dyn_state.links.inertial_pos_bw[i_l, i_b], dyn_state.links.inertial_quat[i_l, i_b]) = (
                    gu.qd_transform_pos_quat_by_trans_quat(
                        dyn_info.links.inertial_pos[I_l],
                        dyn_info.links.inertial_quat[I_l],
                        dyn_state.links.pos[i_l, i_b],
                        dyn_state.links.quat[i_l, i_b],
                    )
                )
        func_COM_root_sum(i_rl, i_b, dyn_state, dyn_info, rigid_info, rigid_config)
        for i_l in range(i_rl, i_l_end):
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            if dyn_info.links.root_idx[I_l] == i_rl:
                func_COM_link(i_l, i_b, dyn_state, dyn_info, rigid_info, rigid_config)


@qd.func
def func_COM_links(dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()):
    """Compute the center of mass of every kinematic root and the inertia of each of its links about it.

    The computation runs in three sweeps so that only the mass-weighted sum walks the links of a root serially: one
    thread per link for the inertial frames, one per root for the sum, one per link for what follows from it. A link
    follows the sleep state of its root (see func_COM_root). Autodiff takes a kernel made of loops alone, so the sweeps
    are the outermost loops of their kernel.
    """
    qd.loop_config(
        name="update_cartesian_space_com_inertial", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    )
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.links.pos))):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        i_rl = dyn_info.links.root_idx[I_l]
        if func_is_awake_link(i_rl, i_b, dyn_state, rigid_config):
            (dyn_state.links.inertial_pos_bw[i_l, i_b], dyn_state.links.inertial_quat[i_l, i_b]) = (
                gu.qd_transform_pos_quat_by_trans_quat(
                    dyn_info.links.inertial_pos[I_l],
                    dyn_info.links.inertial_quat[I_l],
                    dyn_state.links.pos[i_l, i_b],
                    dyn_state.links.quat[i_l, i_b],
                )
            )
    qd.loop_config(
        name="update_cartesian_space_com_sum", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    )
    for i_r, i_b in qd.ndrange(
        rigid_info.roots_link_idx.shape[0], dyn_state.links.pos.shape[1], axes=qd.static(eoa(dyn_state.links.pos))
    ):
        i_rl = rigid_info.roots_link_idx[i_r]
        if func_is_awake_link(i_rl, i_b, dyn_state, rigid_config):
            func_COM_root_sum(i_rl, i_b, dyn_state, dyn_info, rigid_info, rigid_config)
    qd.loop_config(
        name="update_cartesian_space_com", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    )
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.links.pos))):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        i_rl = dyn_info.links.root_idx[I_l]
        if func_is_awake_link(i_rl, i_b, dyn_state, rigid_config):
            func_COM_link(i_l, i_b, dyn_state, dyn_info, rigid_info, rigid_config)


@qd.func
def func_forward_kinematics_link(
    i_l: int,
    i_b: int,
    qpos: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_backward: qd.template(),
):
    """Compute the pose of link i_l of env i_b from its parent's pose and its joint coordinates.

    Also writes the anchor and axis of each of its joints and the dof positions its coordinates map to. The parent's
    pose must be current.
    """
    BW = qd.static(is_backward)
    func_write_if = qd.static(func_write_field_if)
    func_read_if = qd.static(func_read_field_if)
    func_write_read_if = qd.static(func_write_and_read_field_if)
    i_b = qd.cast(i_b, qd.i32)

    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    I_j_start = (i_l, 0, i_b)

    pos = func_write_if(I_j_start, dyn_info.links.pos[I_l], dyn_state.links.pos_bw, BW)
    quat = func_write_if(I_j_start, dyn_info.links.quat[I_l], dyn_state.links.quat_bw, BW)
    i_pl = dyn_info.links.parent_idx[I_l]
    if i_pl != -1:
        # A root hangs from the fixed root link of another root, whose pose it reads as the setters wrote it while the
        # thread of that root copies it to the link (see root_idx in rigid/data.py)
        parent_pos = dyn_state.links.pos[i_pl, i_b]
        parent_quat = dyn_state.links.quat[i_pl, i_b]
        if dyn_info.links.root_idx[I_l] == i_l:
            I_pl = [i_pl, i_b] if qd.static(rigid_config.batch_links_info) else i_pl
            i_fr_parent = dyn_info.links.fixed_root_idx[I_pl]
            parent_pos = dyn_state.fixed_roots.pos[i_fr_parent, i_b]
            parent_quat = gu.qd_normalize(dyn_state.fixed_roots.quat[i_fr_parent, i_b], rigid_info.EPS[None])
        pos_slot = parent_pos + gu.qd_transform_by_quat(dyn_info.links.pos[I_l], parent_quat)
        quat_slot = gu.qd_transform_quat_by_quat(dyn_info.links.quat[I_l], parent_quat)

        pos = func_write_if(I_j_start, pos_slot, dyn_state.links.pos_bw, BW)
        quat = func_write_if(I_j_start, quat_slot, dyn_state.links.quat_bw, BW)

    n_joints = dyn_info.links.joint_end[I_l] - dyn_info.links.joint_start[I_l]

    for i_j_ in range(n_joints):
        i_j = i_j_ + dyn_info.links.joint_start[I_l]

        I_j_slot = (i_l, 0 if qd.static(not BW) else i_j_, i_b)
        I_j_next = (i_l, 0 if qd.static(not BW) else i_j_ + 1, i_b)

        I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
        joint_type = dyn_info.joints.type[I_j]
        i_q_start = dyn_info.joints.q_start[I_j]
        i_d_start = dyn_info.joints.dof_start[I_j]
        I_d = [i_d_start, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d_start

        if joint_type == gs.JOINT_TYPE.FREE:
            dyn_state.joints.xanchor[i_j, i_b] = qd.Vector(
                [qpos[i_q_start, i_b], qpos[i_q_start + 1, i_b], qpos[i_q_start + 2, i_b]]
            )
            dyn_state.joints.xaxis[i_j, i_b] = qd.Vector([0.0, 0.0, 1.0])
        elif joint_type == gs.JOINT_TYPE.FIXED:
            pass
        else:
            axis = qd.Vector([0.0, 0.0, 1.0], dt=gs.qd_float)
            if joint_type == gs.JOINT_TYPE.REVOLUTE:
                axis = dyn_info.dofs.motion_ang[I_d]
            elif joint_type == gs.JOINT_TYPE.PRISMATIC:
                axis = dyn_info.dofs.motion_vel[I_d]

            pos_slot = func_read_if(I_j_slot, pos, dyn_state.links.pos_bw, BW)
            quat_slot = func_read_if(I_j_slot, quat, dyn_state.links.quat_bw, BW)

            dyn_state.joints.xanchor[i_j, i_b] = gu.qd_transform_by_quat(dyn_info.joints.pos[I_j], quat_slot) + pos_slot
            dyn_state.joints.xaxis[i_j, i_b] = gu.qd_transform_by_quat(axis, quat_slot)

        if joint_type == gs.JOINT_TYPE.FREE:
            pos_slot = qd.Vector(
                [qpos[i_q_start, i_b], qpos[i_q_start + 1, i_b], qpos[i_q_start + 2, i_b]], dt=gs.qd_float
            )
            quat_slot = qd.Vector(
                [
                    qpos[i_q_start + 3, i_b],
                    qpos[i_q_start + 4, i_b],
                    qpos[i_q_start + 5, i_b],
                    qpos[i_q_start + 6, i_b],
                ],
                dt=gs.qd_float,
            )
            quat_slot = quat_slot / quat_slot.norm()
            pos = func_write_read_if(I_j_next, pos_slot, dyn_state.links.pos_bw, BW)
            quat = func_write_read_if(I_j_next, quat_slot, dyn_state.links.quat_bw, BW)

            xyz = gu.qd_quat_to_xyz(quat, rigid_info.EPS[None])
            for i in qd.static(range(3)):
                dyn_state.dofs.pos[i_d_start + i, i_b] = pos[i]
                dyn_state.dofs.pos[i_d_start + 3 + i, i_b] = xyz[i]
        elif joint_type == gs.JOINT_TYPE.FIXED:
            pass
        elif joint_type == gs.JOINT_TYPE.SPHERICAL:
            qloc = qd.Vector(
                [qpos[i_q_start, i_b], qpos[i_q_start + 1, i_b], qpos[i_q_start + 2, i_b], qpos[i_q_start + 3, i_b]],
                dt=gs.qd_float,
            )
            xyz = gu.qd_quat_to_xyz(qloc, rigid_info.EPS[None])
            for i in qd.static(range(3)):
                dyn_state.dofs.pos[i_d_start + i, i_b] = xyz[i]
            quat_slot = gu.qd_transform_quat_by_quat(qloc, func_read_if(I_j_slot, quat, dyn_state.links.quat_bw, BW))
            quat = func_write_read_if(I_j_next, quat_slot, dyn_state.links.quat_bw, BW)
            pos_slot = dyn_state.joints.xanchor[i_j, i_b] - gu.qd_transform_by_quat(dyn_info.joints.pos[I_j], quat)
            pos = func_write_if(I_j_next, pos_slot, dyn_state.links.pos_bw, BW)
        elif joint_type == gs.JOINT_TYPE.REVOLUTE:
            axis = dyn_info.dofs.motion_ang[I_d]
            dyn_state.dofs.pos[i_d_start, i_b] = qpos[i_q_start, i_b] - rigid_info.qpos0[i_q_start, i_b]
            qloc = gu.qd_rotvec_to_quat(axis * dyn_state.dofs.pos[i_d_start, i_b])
            quat_slot = gu.qd_transform_quat_by_quat(qloc, func_read_if(I_j_slot, quat, dyn_state.links.quat_bw, BW))
            quat = func_write_read_if(I_j_next, quat_slot, dyn_state.links.quat_bw, BW)
            pos_slot = dyn_state.joints.xanchor[i_j, i_b] - gu.qd_transform_by_quat(dyn_info.joints.pos[I_j], quat)
            pos = func_write_if(I_j_next, pos_slot, dyn_state.links.pos_bw, BW)
        else:
            dyn_state.dofs.pos[i_d_start, i_b] = qpos[i_q_start, i_b] - rigid_info.qpos0[i_q_start, i_b]
            pos_slot = (
                func_read_if(I_j_slot, pos, dyn_state.links.pos_bw, BW)
                + dyn_state.joints.xaxis[i_j, i_b] * dyn_state.dofs.pos[i_d_start, i_b]
            )
            pos = func_write_if(I_j_next, pos_slot, dyn_state.links.pos_bw, BW)
            # A prismatic joint leaves the link orientation unchanged, but the backward per-joint cache still needs the
            # next slot populated: the final func_read_if(I_j_last, ...) below reads it in backward mode and would get
            # uninitialized memory (NaN gradients on qpos) otherwise.
            quat = func_write_if(I_j_next, quat, dyn_state.links.quat_bw, BW)

    # The pose of a fixed root link is state, which the setters write (see FixedRootsState in rigid/data.py)
    I_j_last = (i_l, 0 if qd.static(not BW) else n_joints, i_b)
    i_fr = dyn_info.links.fixed_root_idx[I_l]
    if i_fr == -1:
        dyn_state.links.pos[i_l, i_b] = func_read_if(I_j_last, pos, dyn_state.links.pos_bw, BW)
        dyn_state.links.quat[i_l, i_b] = func_read_if(I_j_last, quat, dyn_state.links.quat_bw, BW)
    else:
        dyn_state.links.pos[i_l, i_b] = dyn_state.fixed_roots.pos[i_fr, i_b]
        dyn_state.links.quat[i_l, i_b] = gu.qd_normalize(dyn_state.fixed_roots.quat[i_fr, i_b], rigid_info.EPS[None])


@qd.func
def func_forward_kinematics_root(
    i_rl: int,
    i_b: int,
    qpos: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_backward: qd.template(),
):
    """Compute the pose of every link of kinematic root i_rl of env i_b, parents first, its sleeping links included.

    The callers write the joint coordinates of an entity and read poses back (inverse kinematics, path planning). An
    entity attached to another shares its root (see roots_link_idx in rigid/data.py), so the walk over the whole root
    carries the attached entities along with the joints written.
    """
    i_l_end = rigid_info.links_root_end[i_rl]
    for i_l in range(i_rl, i_l_end):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        if dyn_info.links.root_idx[I_l] == i_rl:
            func_forward_kinematics_link(i_l, i_b, qpos, dyn_state, dyn_info, rigid_info, rigid_config, is_backward)


@qd.func
def func_update_geom_aabb(
    i_g: int,
    i_b: int,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    force_update_all_geoms: qd.template(),
):
    """Fit the world-frame axis-aligned bounding box (AABB) of geom i_g in env i_b on its pose.

    A geom of a heterogeneous variant that the environment does not carry, which only force_update_all_geoms places,
    gets an empty box, which overlaps nothing and drops out of any union of boxes.
    """
    is_carried = True
    if qd.static(force_update_all_geoms):
        i_l = dyn_info.geoms.link_idx[i_g]
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        # See func_update_geoms
        is_carried = dyn_info.links.geom_start[I_l] <= i_g < dyn_info.links.geom_end[I_l]

    aabb_min = gu.qd_vec3(qd.math.inf)
    aabb_max = gu.qd_vec3(-qd.math.inf)
    if is_carried:
        g_pos = dyn_state.geoms.pos[i_g, i_b]
        g_quat = dyn_state.geoms.quat[i_g, i_b]
        # The first and last corners are the lower and upper ones (see kernel_init_geom_fields)
        aabb_min, aabb_max = gu.qd_transform_aabb(
            rigid_info.geoms_AABB0[i_g, 0], rigid_info.geoms_AABB0[i_g, 7], g_pos, g_quat
        )

    dyn_state.geoms.aabb_min[i_g, i_b] = aabb_min
    dyn_state.geoms.aabb_max[i_g, i_b] = aabb_max


@qd.func
def func_update_geoms_link(
    i_l: int,
    i_b: int,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    force_update_all_geoms: qd.template(),
):
    """Place the movable geoms of the variant of link i_l active in env i_b on the link, and fit their bounding box.

    Under force_update_all_geoms every geom of the link is placed instead, the fixed ones and those of the variants the
    env holds inactive included, for the link poses imposed from outside the step (build, setters). The verts follow
    lazily (see is_verts_updated).
    """
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    i_g_start = dyn_info.links.geom_start[I_l]
    i_g_end = dyn_info.links.geom_end[I_l]
    if qd.static(force_update_all_geoms):
        # The variants of a link are spread over the geoms of its entity
        i_e = dyn_info.links.entity_idx[I_l]
        i_g_start = dyn_info.entities.geom_start[i_e]
        i_g_end = dyn_info.entities.geom_end[i_e]

    for i_g in range(i_g_start, i_g_end):
        is_link_geom = True
        if qd.static(force_update_all_geoms):
            is_link_geom = dyn_info.geoms.link_idx[i_g] == i_l
        if is_link_geom:
            if force_update_all_geoms or not dyn_info.geoms.is_fixed[i_g]:
                dyn_state.geoms.pos[i_g, i_b], dyn_state.geoms.quat[i_g, i_b] = gu.qd_transform_pos_quat_by_trans_quat(
                    dyn_info.geoms.pos[i_g],
                    dyn_info.geoms.quat[i_g],
                    dyn_state.links.pos[i_l, i_b],
                    dyn_state.links.quat[i_l, i_b],
                )
                dyn_state.geoms.is_verts_updated[i_g, i_b] = False
                func_update_geom_aabb(i_g, i_b, dyn_state, dyn_info, rigid_info, rigid_config, force_update_all_geoms)


@qd.func
def func_update_geoms_root(
    i_rl: int,
    i_b: int,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    force_update_all_geoms: qd.template(),
):
    """Place the geoms of every awake link of kinematic root i_rl of env i_b on their link and fit their box.

    Every geom is placed under force_update_all_geoms alone (see func_update_geoms_link, func_update_kinematics_root).
    """
    i_l_end = rigid_info.links_root_end[i_rl]
    for i_l in range(i_rl, i_l_end):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        if dyn_info.links.root_idx[I_l] == i_rl and func_is_awake_link(i_l, i_b, dyn_state, rigid_config):
            func_update_geoms_link(i_l, i_b, dyn_state, dyn_info, rigid_info, rigid_config, force_update_all_geoms)


@qd.func
def func_update_geoms(
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    force_update_all_geoms: qd.template(),
    is_backward: qd.template(),
):
    """Place the movable geoms of every awake link of every env on their link and fit their bounding box.

    Under force_update_all_geoms every geom of an awake link is placed instead, the fixed ones and those of the variants
    the env holds inactive included, as func_update_geoms_link does. The replay of the reversal (`is_backward`) leaves
    the boxes, which nothing reverses, as they are. The geoms take one thread each rather than following their link, so
    that a link carrying many geoms does not serialize their placement, and so that the reverse of the sweep runs as
    wide. The loop is the outermost one of its kernel (see func_update_cartesian_space).
    """
    qd.loop_config(
        name="update_cartesian_space_geoms", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    )
    for i_g, i_b in qd.ndrange(*dyn_state.geoms.pos.shape, axes=qd.static(eoa(dyn_state.geoms.is_verts_updated))):
        i_l = dyn_info.geoms.link_idx[i_g]
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        # A geom outside the range of its link, or of its entity once forced, is of a variant the env holds inactive, or
        # the padding slot of a scene without geoms (see n_geoms_), whose null frame holds no rotation
        is_placed = False
        if qd.static(force_update_all_geoms):
            i_e = dyn_info.links.entity_idx[I_l]
            is_placed = dyn_info.entities.geom_start[i_e] <= i_g < dyn_info.entities.geom_end[i_e]
        else:
            is_placed = not dyn_info.geoms.is_fixed[i_g]
            is_placed = is_placed and dyn_info.links.geom_start[I_l] <= i_g < dyn_info.links.geom_end[I_l]
        if is_placed and func_is_awake_link(i_l, i_b, dyn_state, rigid_config):
            dyn_state.geoms.pos[i_g, i_b], dyn_state.geoms.quat[i_g, i_b] = gu.qd_transform_pos_quat_by_trans_quat(
                dyn_info.geoms.pos[i_g],
                dyn_info.geoms.quat[i_g],
                dyn_state.links.pos[i_l, i_b],
                dyn_state.links.quat[i_l, i_b],
            )
            dyn_state.geoms.is_verts_updated[i_g, i_b] = False
            if qd.static(not is_backward):
                func_update_geom_aabb(i_g, i_b, dyn_state, dyn_info, rigid_info, rigid_config, force_update_all_geoms)


@qd.func
def func_forward_velocity_link(
    i_l: int, i_b: int, dyn_state: DynState, dyn_info: DynInfo, rigid_config: qd.template(), is_backward: qd.template()
):
    """Compute the Cartesian velocity of link i_l of env i_b from its parent's velocity and its dof velocities.

    Also writes the velocity derivative of the motion subspace of each of its dofs. The parent's velocity must be
    current.
    """
    BW = qd.static(is_backward)
    func_write_if = qd.static(func_write_field_if)
    func_read_if = qd.static(func_read_field_if)
    i_b = qd.cast(i_b, qd.i32)

    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    n_joints = dyn_info.links.joint_end[I_l] - dyn_info.links.joint_start[I_l]

    I_j_start = (i_l, 0, i_b)
    cd_vel = func_write_if(I_j_start, qd.Vector.zero(gs.qd_float, 3), dyn_state.links.cd_vel_bw, BW)
    cd_ang = func_write_if(I_j_start, qd.Vector.zero(gs.qd_float, 3), dyn_state.links.cd_ang_bw, BW)

    # A root starts at rest, its parent never moving (see root_idx in rigid/data.py)
    i_pl = dyn_info.links.parent_idx[I_l]
    if i_pl != -1 and dyn_info.links.root_idx[I_l] != i_l:
        cd_vel = func_write_if(I_j_start, dyn_state.links.cd_vel[i_pl, i_b], dyn_state.links.cd_vel_bw, BW)
        cd_ang = func_write_if(I_j_start, dyn_state.links.cd_ang[i_pl, i_b], dyn_state.links.cd_ang_bw, BW)

    for i_j_ in range(n_joints):
        i_j = i_j_ + dyn_info.links.joint_start[I_l]

        I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
        joint_type = dyn_info.joints.type[I_j]
        i_d_start = dyn_info.joints.dof_start[I_j]

        I_j_slot = (i_l, 0 if qd.static(not BW) else i_j_, i_b)
        I_j_next = (i_l, 0 if qd.static(not BW) else i_j_ + 1, i_b)

        if joint_type == gs.JOINT_TYPE.FREE:
            for i_d_ in qd.static(range(3)):
                cd_vel_dof = dyn_state.dofs.cdof_vel[i_d_start + i_d_, i_b] * dyn_state.dofs.vel[i_d_start + i_d_, i_b]
                cd_ang_dof = dyn_state.dofs.cdof_ang[i_d_start + i_d_, i_b] * dyn_state.dofs.vel[i_d_start + i_d_, i_b]

                cd_vel = cd_vel + func_atomic_add_if(I_j_slot, cd_vel_dof, dyn_state.links.cd_vel_bw, BW)
                cd_ang = cd_ang + func_atomic_add_if(I_j_slot, cd_ang_dof, dyn_state.links.cd_ang_bw, BW)

            for i_d_ in qd.static(range(3)):
                dyn_state.dofs.cdofd_ang[i_d_start + i_d_, i_b], dyn_state.dofs.cdofd_vel[i_d_start + i_d_, i_b] = (
                    qd.Vector.zero(gs.qd_float, 3),
                    qd.Vector.zero(gs.qd_float, 3),
                )

                (
                    dyn_state.dofs.cdofd_ang[i_d_start + i_d_ + 3, i_b],
                    dyn_state.dofs.cdofd_vel[i_d_start + i_d_ + 3, i_b],
                ) = gu.motion_cross_motion(
                    func_read_if(I_j_slot, cd_ang, dyn_state.links.cd_ang_bw, BW),
                    func_read_if(I_j_slot, cd_vel, dyn_state.links.cd_vel_bw, BW),
                    dyn_state.dofs.cdof_ang[i_d_start + i_d_ + 3, i_b],
                    dyn_state.dofs.cdof_vel[i_d_start + i_d_ + 3, i_b],
                )

            if qd.static(BW):
                dyn_state.links.cd_vel_bw[I_j_next] = dyn_state.links.cd_vel_bw[I_j_slot]
                dyn_state.links.cd_ang_bw[I_j_next] = dyn_state.links.cd_ang_bw[I_j_slot]

            for i_d_ in qd.static(range(3)):
                cd_vel_dof = (
                    dyn_state.dofs.cdof_vel[i_d_start + i_d_ + 3, i_b] * dyn_state.dofs.vel[i_d_start + i_d_ + 3, i_b]
                )
                cd_ang_dof = (
                    dyn_state.dofs.cdof_ang[i_d_start + i_d_ + 3, i_b] * dyn_state.dofs.vel[i_d_start + i_d_ + 3, i_b]
                )
                cd_vel = cd_vel + func_atomic_add_if(I_j_next, cd_vel_dof, dyn_state.links.cd_vel_bw, BW)
                cd_ang = cd_ang + func_atomic_add_if(I_j_next, cd_ang_dof, dyn_state.links.cd_ang_bw, BW)

        else:
            for i_d in range(i_d_start, dyn_info.joints.dof_end[I_j]):
                dyn_state.dofs.cdofd_ang[i_d, i_b], dyn_state.dofs.cdofd_vel[i_d, i_b] = gu.motion_cross_motion(
                    func_read_if(I_j_slot, cd_ang, dyn_state.links.cd_ang_bw, BW),
                    func_read_if(I_j_slot, cd_vel, dyn_state.links.cd_vel_bw, BW),
                    dyn_state.dofs.cdof_ang[i_d, i_b],
                    dyn_state.dofs.cdof_vel[i_d, i_b],
                )

            if qd.static(BW):
                dyn_state.links.cd_vel_bw[I_j_next] = dyn_state.links.cd_vel_bw[I_j_slot]
                dyn_state.links.cd_ang_bw[I_j_next] = dyn_state.links.cd_ang_bw[I_j_slot]

            for i_d in range(i_d_start, dyn_info.joints.dof_end[I_j]):
                cd_vel_dof = dyn_state.dofs.cdof_vel[i_d, i_b] * dyn_state.dofs.vel[i_d, i_b]
                cd_ang_dof = dyn_state.dofs.cdof_ang[i_d, i_b] * dyn_state.dofs.vel[i_d, i_b]
                cd_vel = cd_vel + func_atomic_add_if(I_j_next, cd_vel_dof, dyn_state.links.cd_vel_bw, BW)
                cd_ang = cd_ang + func_atomic_add_if(I_j_next, cd_ang_dof, dyn_state.links.cd_ang_bw, BW)

    I_j_last = (i_l, 0 if qd.static(not BW) else n_joints, i_b)
    dyn_state.links.cd_vel[i_l, i_b] = func_read_if(I_j_last, cd_vel, dyn_state.links.cd_vel_bw, BW)
    dyn_state.links.cd_ang[i_l, i_b] = func_read_if(I_j_last, cd_ang, dyn_state.links.cd_ang_bw, BW)


@qd.func
def func_update_acc_link(
    i_l: int,
    i_b: int,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    update_cacc: qd.template(),
    is_backward: qd.template(),
):
    """Compute the Cartesian acceleration of a link.

    The acceleration of link i_l of env i_b follows from the acceleration of its parent and the velocities and
    accelerations of its dofs.

    The parent's acceleration must be current. A root link starts from the gravity left uncompensated by its entity.
    """
    BW = qd.static(is_backward)
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    i_pl = dyn_info.links.parent_idx[I_l]

    cacc_vel = qd.Vector.zero(gs.qd_float, 3)
    cacc_ang = qd.Vector.zero(gs.qd_float, 3)
    # A root accelerates as a link without parent, its parent never moving (see root_idx in rigid/data.py)
    if i_pl == -1 or dyn_info.links.root_idx[I_l] == i_l:
        i_e = dyn_info.links.entity_idx[I_l]
        dyn_state.links.cdd_vel[i_l, i_b] = -rigid_info.gravity[i_b] * (1 - dyn_info.entities.gravity_compensation[i_e])
        dyn_state.links.cdd_ang[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
    else:
        dyn_state.links.cdd_vel[i_l, i_b] = dyn_state.links.cdd_vel[i_pl, i_b]
        dyn_state.links.cdd_ang[i_l, i_b] = dyn_state.links.cdd_ang[i_pl, i_b]
        if qd.static(update_cacc):
            # Recover the parent's spatial linear acceleration at root_COM from its stored classical acc_lin
            cpos_p = dyn_state.links.pos[i_pl, i_b] - dyn_state.links.root_COM[i_pl, i_b]
            cacc_ang = dyn_state.links.cacc_ang[i_pl, i_b]
            ang_p = dyn_state.links.cd_ang[i_pl, i_b]
            vel_p = dyn_state.links.cd_vel[i_pl, i_b] + ang_p.cross(cpos_p)
            cacc_vel = dyn_state.links.acc_lin[i_pl, i_b] - cacc_ang.cross(cpos_p) - ang_p.cross(vel_p)

    for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
        # cacc = cacc_parent + cdofdot * qvel + cdof * qacc
        cdd_vel_dof = dyn_state.dofs.cdofd_vel[i_d, i_b] * dyn_state.dofs.vel[i_d, i_b]
        cdd_ang_dof = dyn_state.dofs.cdofd_ang[i_d, i_b] * dyn_state.dofs.vel[i_d, i_b]

        func_add_safe_backward([i_l, i_b], cdd_vel_dof, dyn_state.links.cdd_vel, BW)
        func_add_safe_backward([i_l, i_b], cdd_ang_dof, dyn_state.links.cdd_ang, BW)
        if qd.static(update_cacc):
            cacc_vel = cacc_vel + cdd_vel_dof + dyn_state.dofs.cdof_vel[i_d, i_b] * dyn_state.dofs.acc[i_d, i_b]
            cacc_ang = cacc_ang + cdd_ang_dof + dyn_state.dofs.cdof_ang[i_d, i_b] * dyn_state.dofs.acc[i_d, i_b]

    if qd.static(update_cacc):
        cpos = dyn_state.links.pos[i_l, i_b] - dyn_state.links.root_COM[i_l, i_b]
        ang = dyn_state.links.cd_ang[i_l, i_b]
        vel = dyn_state.links.cd_vel[i_l, i_b] + ang.cross(cpos)
        dyn_state.links.acc_lin[i_l, i_b] = cacc_vel + cacc_ang.cross(cpos) + ang.cross(vel)
        dyn_state.links.cacc_ang[i_l, i_b] = cacc_ang
        if qd.static(dyn_state.links.acc_quat is not None):
            dyn_state.links.acc_quat[i_l, i_b] = dyn_state.links.quat[i_l, i_b]
            dyn_state.links.acc_cd_ang[i_l, i_b] = ang


@qd.func
def func_forward_velocity_root(
    i_rl: int,
    i_b: int,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_backward: qd.template(),
):
    """Compute the Cartesian velocities of every awake link of kinematic root i_rl of env i_b.

    See func_update_kinematics_root for the root walk. A static link comes out with zero velocity, which the backward
    mode computes all the same to fill the per-joint caches its reverse reads for every link.
    """
    i_l_end = rigid_info.links_root_end[i_rl]
    for i_l in range(i_rl, i_l_end):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        if dyn_info.links.root_idx[I_l] == i_rl and func_is_awake_link(i_l, i_b, dyn_state, rigid_config):
            func_forward_velocity_link(i_l, i_b, dyn_state, dyn_info, rigid_config, is_backward)


@qd.func
def func_forward_velocity(
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_backward: qd.template(),
):
    """Compute the Cartesian velocities of every env, per awake kinematic tree, or per root in backward mode.

    A tree takes one thread, or a few lanes of a block of the level sweep under enable_level_sweep (see
    func_sweep_links_by_level).

    The manual reverse of this pass walks each root leaf to root and reads the per-joint cache of every link of the
    root, static ones included, so backward mode fills that cache with a root walk (see func_forward_velocity_root),
    where the step's forward mode skips the static links, whose velocity is constant. See func_update_cartesian_space
    for why the loops are the outermost ones of their kernel.
    """
    if qd.static(is_backward):
        qd.loop_config(
            name="forward_velocity_roots", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        )
        for i_r, i_b in qd.ndrange(
            rigid_info.roots_link_idx.shape[0], dyn_state.links.pos.shape[1], axes=qd.static(eoa(dyn_state.links.pos))
        ):
            i_rl = rigid_info.roots_link_idx[i_r]
            func_forward_velocity_root(i_rl, i_b, dyn_state, dyn_info, rigid_info, rigid_config, is_backward)
    elif qd.static(rigid_config.enable_level_sweep):
        func_sweep_links_by_level(
            dyn_state,
            dyn_info,
            rigid_info,
            rigid_config,
            sweep_pass=LINK_SWEEP_PASS.FORWARD_VELOCITY,
            update_cacc=False,
        )
    else:
        qd.loop_config(name="forward_velocity", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_t, i_b in qd.ndrange(
            rigid_info.trees_root_idx.shape[0], dyn_state.links.pos.shape[1], axes=qd.static(eoa(dyn_state.links.pos))
        ):
            # A hibernated tree keeps the zero velocities it was put to sleep with (see func_hibernate_link in misc.py)
            if func_is_awake_tree(i_t, i_b, dyn_state, rigid_info, rigid_config):
                i_l_start = rigid_info.trees_root_idx[i_t]
                i_l_end = rigid_info.trees_link_end[i_t]
                for i_l in range(i_l_start, i_l_end):
                    if rigid_info.links_tree_idx[i_l] == i_t:
                        func_forward_velocity_link(i_l, i_b, dyn_state, dyn_info, rigid_config, is_backward)


@qd.kernel(fastcache=True)
def kernel_update_verts_for_geoms(
    geoms_idx: qd.types.ndarray(), dyn_state: DynState, dyn_info: DynInfo, rigid_config: qd.template()
):
    n_geoms = geoms_idx.shape[0]
    B = dyn_state.geoms.is_verts_updated.shape[1]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_g_, i_b in qd.ndrange(n_geoms, B, axes=qd.static(eoa(dyn_state.geoms.is_verts_updated))):
        i_g = geoms_idx[i_g_]
        func_update_verts_for_geom(i_g, i_b, dyn_state, dyn_info, rigid_config)


@qd.func
def func_update_verts_for_geom(i_g: int, i_b: int, dyn_state: DynState, dyn_info: DynInfo, rigid_config: qd.template()):
    B = dyn_state.geoms.is_verts_updated.shape[1]

    if not dyn_state.geoms.is_verts_updated[i_g, i_b]:
        i_v_start = dyn_info.geoms.vert_start[i_g]
        if dyn_info.verts.is_fixed[i_v_start]:
            # The single copy of the vertices of a fixed geom comes from an env carrying its heterogeneous variant, the
            # only ones where its pose is meaningful (see func_update_geom_aabb)
            is_carried = True
            if qd.static(rigid_config.batch_links_info):
                i_l = dyn_info.geoms.link_idx[i_g]
                is_carried = dyn_info.links.geom_start[i_l, i_b] <= i_g < dyn_info.links.geom_end[i_l, i_b]
            if is_carried:
                for i_v in range(i_v_start, dyn_info.geoms.vert_end[i_g]):
                    i_v_state = dyn_info.verts.verts_state_idx[i_v]
                    dyn_state.fixed_verts.pos[i_v_state] = gu.qd_transform_by_trans_quat(
                        dyn_info.verts.init_pos[i_v], dyn_state.geoms.pos[i_g, i_b], dyn_state.geoms.quat[i_g, i_b]
                    )
                for j_b in range(B):
                    dyn_state.geoms.is_verts_updated[i_g, j_b] = True
        else:
            for i_v in range(i_v_start, dyn_info.geoms.vert_end[i_g]):
                i_v_state = dyn_info.verts.verts_state_idx[i_v]
                dyn_state.free_verts.pos[i_v_state, i_b] = gu.qd_transform_by_trans_quat(
                    dyn_info.verts.init_pos[i_v], dyn_state.geoms.pos[i_g, i_b], dyn_state.geoms.quat[i_g, i_b]
                )
            dyn_state.geoms.is_verts_updated[i_g, i_b] = True


@qd.func
def func_update_all_verts(dyn_state: DynState, dyn_info: DynInfo, rigid_config: qd.template()):
    n_geoms, B = dyn_state.geoms.pos.shape

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_g, i_b in qd.ndrange(n_geoms, B, axes=qd.static(eoa(dyn_state.geoms.is_verts_updated))):
        func_update_verts_for_geom(i_g, i_b, dyn_state, dyn_info, rigid_config)


@qd.kernel(fastcache=True)
def kernel_update_all_verts(dyn_state: DynState, dyn_info: DynInfo, rigid_config: qd.template()):
    func_update_all_verts(dyn_state, dyn_info, rigid_config)


@qd.func
def func_update_cartesian_space_root(
    i_rl: int,
    i_b: int,
    qpos: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    force_update_all_geoms: qd.template(),
    is_backward: qd.template(),
):
    """Update the Cartesian space of kinematic root i_rl of env i_b: link poses and geoms, then center of mass.

    See func_update_kinematics_root for the root walk.
    """
    i_l_end = rigid_info.links_root_end[i_rl]
    for i_l in range(i_rl, i_l_end):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        if dyn_info.links.root_idx[I_l] == i_rl and func_is_awake_link(i_l, i_b, dyn_state, rigid_config):
            func_forward_kinematics_link(i_l, i_b, qpos, dyn_state, dyn_info, rigid_info, rigid_config, is_backward)
            func_update_geoms_link(i_l, i_b, dyn_state, dyn_info, rigid_info, rigid_config, force_update_all_geoms)
    func_COM_root(i_rl, i_b, dyn_state, dyn_info, rigid_info, rigid_config)


@qd.func
def func_sweep_links_by_level(
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    sweep_pass: qd.template(),
    update_cacc: qd.template(),
):
    """Run a per-link pass over every env, sweeping each kinematic tree or root level by level.

    The pass sweep_pass (see LINK_SWEEP_PASS) runs from the root down for the forward kinematics and velocities, on the
    links of the awake trees, and for the accelerations, on the awake links of every root. It runs from the leaves up
    for the fold of the composite inertia and of the link forces together, on the links of the roots whose mass matrix
    is assembled (see func_is_mass_mat_assembled), each link adding its children (see links_child_start in
    rigid/data.py). update_cacc applies to the accelerations alone.

    A block of 32 lanes holds 4 envs of one tree or root, 8 lanes per env. The lanes of an env split the links of a
    level among them, and the block syncs before the next level, whose links read their parent, or their children,
    from it (see trees_levels_links_idx in rigid/data.py for the level tables).
    """
    BLOCK_DIM = qd.static(32)
    N_LANES = qd.static(rigid_config.level_sweep_n_lanes)
    N_ENVS_PER_BLOCK = qd.static(BLOCK_DIM // N_LANES)
    is_per_root = qd.static(sweep_pass not in (LINK_SWEEP_PASS.FORWARD_KINEMATICS, LINK_SWEEP_PASS.FORWARD_VELOCITY))
    is_leaf_to_root = qd.static(sweep_pass == LINK_SWEEP_PASS.INERTIA_FORCE_FOLD)
    # A static tuple index picks the tree or root tables, which a conditional expression cannot do on fields
    groups_level_start = qd.static((rigid_info.trees_level_start, rigid_info.roots_level_start)[is_per_root])
    groups_n_levels = qd.static((rigid_info.trees_n_levels, rigid_info.roots_n_levels)[is_per_root])
    groups_levels_links_idx = qd.static(
        (rigid_info.trees_levels_links_idx, rigid_info.roots_levels_links_idx)[is_per_root]
    )
    groups_levels_links_end = qd.static(
        (rigid_info.trees_levels_links_end, rigid_info.roots_levels_links_end)[is_per_root]
    )
    B = dyn_state.links.pos.shape[1]
    n_env_blocks = (B + N_ENVS_PER_BLOCK - 1) // N_ENVS_PER_BLOCK
    qd.loop_config(name="sweep_links_by_level", block_dim=BLOCK_DIM)
    # FIXME: quadrants#1223 - 3D ndrange unpacks outer-to-inner with signed floor-div, inflating register usage.
    for i_ge, tid in qd.ndrange(groups_n_levels.shape[0] * n_env_blocks, BLOCK_DIM):
        i_group, i_env_block = i_ge // n_env_blocks, i_ge % n_env_blocks
        i_b = i_env_block * N_ENVS_PER_BLOCK + tid // N_LANES
        i_lane = tid % N_LANES
        is_awake = i_b < B
        if qd.static(not is_per_root):
            # A hibernated tree keeps its state (see func_update_cartesian_space)
            if is_awake:
                is_awake = func_is_awake_tree(i_group, i_b, dyn_state, rigid_info, rigid_config)
        elif qd.static(is_leaf_to_root):
            # The links of a root sleep as a unit (see func_crb_fold in forward_dynamics.py). The accelerations gate
            # their links one by one below.
            if is_awake:
                i_rl = rigid_info.roots_link_idx[i_group]
                is_awake = func_is_awake_link(i_rl, i_b, dyn_state, rigid_config)
                is_awake = func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config)
        # From the leaves up, the walk starts past the deepest level, where the entries of the next group begin, and
        # steps back through the level starts
        i_l_start = groups_level_start[i_group]
        i_l_end = i_l_start
        if qd.static(is_leaf_to_root):
            i_l_end = groups_levels_links_idx.shape[0]
            if i_group + 1 < groups_n_levels.shape[0]:
                i_l_end = groups_level_start[i_group + 1]
        n_levels = groups_n_levels[i_group]
        if n_levels > 0:
            if qd.static(is_leaf_to_root):
                i_l_start = rigid_info.roots_levels_links_start[i_l_end - 1]
            else:
                i_l_end = groups_levels_links_end[i_l_start]
        # The envs of a block hold the same group, so every lane of the block walks the same levels and meets every sync
        for i_level_ in range(n_levels):
            # The bound of the next level is read ahead, so its latency overlaps the work on this one
            i_l_next = i_l_start
            if i_level_ + 1 < n_levels:
                if qd.static(is_leaf_to_root):
                    i_l_next = rigid_info.roots_levels_links_start[i_l_start - 1]
                else:
                    i_l_next = groups_levels_links_end[i_l_end]
            if is_awake:
                for i_chunk_ in range((i_l_end - i_l_start + N_LANES - 1) // N_LANES):
                    i_l_ = i_l_start + i_chunk_ * N_LANES + i_lane
                    if i_l_ < i_l_end:
                        i_l = groups_levels_links_idx[i_l_]
                        if qd.static(sweep_pass == LINK_SWEEP_PASS.FORWARD_KINEMATICS):
                            func_forward_kinematics_link(
                                i_l,
                                i_b,
                                rigid_info.qpos,
                                dyn_state,
                                dyn_info,
                                rigid_info,
                                rigid_config,
                                is_backward=False,
                            )
                        elif qd.static(sweep_pass == LINK_SWEEP_PASS.FORWARD_VELOCITY):
                            func_forward_velocity_link(i_l, i_b, dyn_state, dyn_info, rigid_config, is_backward=False)
                        elif qd.static(sweep_pass == LINK_SWEEP_PASS.ACCELERATION):
                            if func_is_awake_link(i_l, i_b, dyn_state, rigid_config):
                                func_update_acc_link(
                                    i_l,
                                    i_b,
                                    dyn_state,
                                    dyn_info,
                                    rigid_info,
                                    rigid_config,
                                    update_cacc,
                                    is_backward=False,
                                )
                        else:
                            j_l_start = rigid_info.links_child_start[i_l]
                            for j_l_ in range(rigid_info.links_child_start[i_l + 1] - j_l_start):
                                j_l = rigid_info.links_child_idx[j_l_start + j_l_]
                                dyn_state.links.crb_inertial[i_l, i_b] = (
                                    dyn_state.links.crb_inertial[i_l, i_b] + dyn_state.links.crb_inertial[j_l, i_b]
                                )
                                dyn_state.links.crb_mass[i_l, i_b] = (
                                    dyn_state.links.crb_mass[i_l, i_b] + dyn_state.links.crb_mass[j_l, i_b]
                                )
                                dyn_state.links.crb_pos[i_l, i_b] = (
                                    dyn_state.links.crb_pos[i_l, i_b] + dyn_state.links.crb_pos[j_l, i_b]
                                )
                                dyn_state.links.crb_quat[i_l, i_b] = (
                                    dyn_state.links.crb_quat[i_l, i_b] + dyn_state.links.crb_quat[j_l, i_b]
                                )
                                dyn_state.links.cfrc_vel[i_l, i_b] = (
                                    dyn_state.links.cfrc_vel[i_l, i_b] + dyn_state.links.cfrc_vel[j_l, i_b]
                                )
                                dyn_state.links.cfrc_ang[i_l, i_b] = (
                                    dyn_state.links.cfrc_ang[i_l, i_b] + dyn_state.links.cfrc_ang[j_l, i_b]
                                )
            if qd.static(is_leaf_to_root):
                i_l_end = i_l_start
                i_l_start = i_l_next
            else:
                i_l_start = i_l_end
                i_l_end = i_l_next
            qd.simt.block.sync()


@qd.func
def func_update_cartesian_space(
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    force_update_all_geoms: qd.template(),
    is_backward: qd.template(),
):
    """Update the Cartesian space of every env: the link poses and geoms, then the centers of mass.

    The link poses run per awake kinematic tree, or per root under force_update_all_geoms and in backward mode, where
    the geoms are placed along with their link. A tree takes one thread, or a few lanes of a block of the level sweep
    under enable_level_sweep (see func_sweep_links_by_level). The geoms of the step take one thread each, and the
    centers of mass one thread per link and one per root.

    A static link moves only when a setter writes the pose of its fixed root, so the sweep ending a substep walks the
    awake trees alone (see trees_root_idx in rigid/data.py), whose static parents hold still, and a tree sleeps as a
    unit, so a hibernated tree keeps the poses of its last awake step. The refresh after setters, the initial placement
    and the backward replay cover the static links too and walk each root whole (see func_update_kinematics_root): the
    manual reverse reads the per-joint pose cache of every link of a root. Autodiff takes a kernel made of loops alone,
    so the loops are the outermost ones of their kernel.
    """
    if qd.static(force_update_all_geoms or is_backward):
        qd.loop_config(
            name="update_cartesian_space_roots", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        )
        for i_r, i_b in qd.ndrange(
            rigid_info.roots_link_idx.shape[0], dyn_state.links.pos.shape[1], axes=qd.static(eoa(dyn_state.links.pos))
        ):
            i_rl = rigid_info.roots_link_idx[i_r]
            i_l_end = rigid_info.links_root_end[i_rl]
            for i_l in range(i_rl, i_l_end):
                I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                if dyn_info.links.root_idx[I_l] == i_rl and func_is_awake_link(i_l, i_b, dyn_state, rigid_config):
                    func_forward_kinematics_link(
                        i_l, i_b, rigid_info.qpos, dyn_state, dyn_info, rigid_info, rigid_config, is_backward
                    )
                    func_update_geoms_link(
                        i_l, i_b, dyn_state, dyn_info, rigid_info, rigid_config, force_update_all_geoms
                    )
    elif qd.static(rigid_config.enable_level_sweep):
        func_sweep_links_by_level(
            dyn_state,
            dyn_info,
            rigid_info,
            rigid_config,
            sweep_pass=LINK_SWEEP_PASS.FORWARD_KINEMATICS,
            update_cacc=False,
        )
    else:
        qd.loop_config(
            name="update_cartesian_space", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        )
        for i_t, i_b in qd.ndrange(
            rigid_info.trees_root_idx.shape[0], dyn_state.links.pos.shape[1], axes=qd.static(eoa(dyn_state.links.pos))
        ):
            if func_is_awake_tree(i_t, i_b, dyn_state, rigid_info, rigid_config):
                i_l_start = rigid_info.trees_root_idx[i_t]
                i_l_end = rigid_info.trees_link_end[i_t]
                for i_l in range(i_l_start, i_l_end):
                    if rigid_info.links_tree_idx[i_l] == i_t:
                        func_forward_kinematics_link(
                            i_l, i_b, rigid_info.qpos, dyn_state, dyn_info, rigid_info, rigid_config, is_backward
                        )

    if qd.static(not (force_update_all_geoms or is_backward)):
        func_update_geoms(
            dyn_state, dyn_info, rigid_info, rigid_config, force_update_all_geoms=False, is_backward=False
        )

    func_COM_links(dyn_state, dyn_info, rigid_info, rigid_config)


@qd.kernel(fastcache=True)
def kernel_update_cartesian_space(
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    force_update_all_geoms: qd.template(),
    is_backward: qd.template(),
):
    func_update_cartesian_space(dyn_state, dyn_info, rigid_info, rigid_config, force_update_all_geoms, is_backward)


# Standalone kernels for the update_cartesian_space sub-stages, which the reversal of an update launches one by one with
# is_backward=True (static loops) so that each is reversed on its own (see reverse_cartesian_space): COM-links and
# geom-pose updates reverse through Quadrants autodiff, while forward kinematics and forward velocity are reversed
# manually (see kernel_manual_forward_kinematics_bw / kernel_manual_forward_velocity_bw in manual_bw.py) because
# autodiff silently drops their gradient. TODO: once every sub-stage reverses correctly under autodiff, drop these
# kernels and the manual reverses, and differentiate kernel_update_cartesian_space as a whole.
@qd.kernel(fastcache=True)
def kernel_forward_kinematics_replay(
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_backward: qd.template(),
):
    # No link sleeps under gradients, so the walk of every root covers every link
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_r, i_b_ in qd.ndrange(
        rigid_info.roots_link_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.pos))
    ):
        i_b = qd.cast(envs_idx[i_b_], qd.i32)
        i_rl = rigid_info.roots_link_idx[i_r]
        func_forward_kinematics_root(
            i_rl, i_b, rigid_info.qpos, dyn_state, dyn_info, rigid_info, rigid_config, is_backward
        )


@qd.kernel(fastcache=True)
def kernel_update_geoms_replay(
    dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    # The reversed kernels place every geom (see reverse_cartesian_space)
    func_update_geoms(dyn_state, dyn_info, rigid_info, rigid_config, force_update_all_geoms=True, is_backward=True)


@qd.kernel(fastcache=True)
def kernel_COM_links_replay(dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()):
    func_COM_links(dyn_state, dyn_info, rigid_info, rigid_config)
