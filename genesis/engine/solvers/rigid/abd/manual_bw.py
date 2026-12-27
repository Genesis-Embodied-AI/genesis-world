"""Manual reverse-mode kernels for the rigid backward pass.

They hand-compute the Jacobian-transpose products of forward stages whose reverse Quadrants automatic differentiation
silently drops (forward kinematics, forward velocity) or cannot express (the mass solve, reversed via the implicit
function theorem). The same pose derivatives propagate geom and inertial frame gradients to the links. The center
of mass uses one reduction per root instead of an atomic add per link and a reverse-mode stack for every joint.
The chain-rule building blocks live next to their forwards in genesis/utils/geom.py as the *_grad_* adjoint funcs.
"""

import math

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import RIGID_ERROR_CODE, DynInfo, DynState, RigidInfo
from genesis.utils.data import eoa

from .misc import func_is_awake_link, func_is_mass_mat_assembled


@qd.func
def func_forward_kinematics_link_bw(
    i_l: int, i_b: int, dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Reverse the forward kinematics of link i_l of env i_b.

    Its pose grads flow back to its joint coordinates and to its parent's pose grads (see
    kernel_manual_forward_kinematics_bw).
    """
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    i_pl = dyn_info.links.parent_idx[I_l]
    n_joints = dyn_info.links.joint_end[I_l] - dyn_info.links.joint_start[I_l]

    # Grad seeded on the final link pose (= slot n_joints), carried backward through the joint chain: after the loop it
    # holds the grad on slot 0 (arm base)
    pos_grad = dyn_state.links.pos.grad[i_l, i_b]
    quat_grad = dyn_state.links.quat.grad[i_l, i_b]

    for i_j_rev_ in range(n_joints):
        i_j_ = n_joints - 1 - i_j_rev_
        i_j = dyn_info.links.joint_start[I_l] + i_j_
        I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
        joint_type = dyn_info.joints.type[I_j]
        i_q_start = dyn_info.joints.q_start[I_j]
        i_d_start = dyn_info.joints.dof_start[I_j]
        I_d = [i_d_start, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d_start

        # Input pose to the joint at slot i_j_, cached by the forward replay.
        quat_in = dyn_state.links.quat_bw[i_l, i_j_, i_b]
        joint_pos = dyn_info.joints.pos[I_j]
        xanchor_grad_in = dyn_state.joints.xanchor.grad[i_j, i_b]
        xaxis_grad_in = dyn_state.joints.xaxis.grad[i_j, i_b]

        if joint_type == gs.JOINT_TYPE.FREE:
            # Final pose is set absolutely from qpos (slot in unused), xanchor = qpos[0:3]. The forward also publishes
            # the pose as dofs.pos = (pos, quat_to_xyz(quat)), whose grad (accumulated by the force-stage reverses
            # through position control / joint stiffness) folds back here.
            for i in qd.static(range(3)):
                rigid_info.qpos.grad[i_q_start + i, i_b] = (
                    rigid_info.qpos.grad[i_q_start + i, i_b]
                    + pos_grad[i]
                    + xanchor_grad_in[i]
                    + dyn_state.dofs.pos.grad[i_d_start + i, i_b]
                )
            # The forward normalizes the raw qpos quaternion before writing the link quaternion, so the gradient passes
            # through the Jacobian of the normalization, which has no component along the quaternion.
            quat_raw = qd.Vector(
                [
                    rigid_info.qpos[i_q_start + 3, i_b],
                    rigid_info.qpos[i_q_start + 4, i_b],
                    rigid_info.qpos[i_q_start + 5, i_b],
                    rigid_info.qpos[i_q_start + 6, i_b],
                ],
                dt=gs.qd_float,
            )
            quat_hat = gu.qd_normalize(quat_raw, rigid_info.EPS[None])
            xyz_grad = qd.Vector(
                [
                    dyn_state.dofs.pos.grad[i_d_start + 3, i_b],
                    dyn_state.dofs.pos.grad[i_d_start + 4, i_b],
                    dyn_state.dofs.pos.grad[i_d_start + 5, i_b],
                ],
                dt=gs.qd_float,
            )
            quat_hat_grad = quat_grad + gu.qd_quat_to_xyz_grad_quat(quat_hat, rigid_info.EPS[None], xyz_grad)
            quat_raw_grad = gu.qd_normalize_grad(quat_raw, quat_hat_grad, rigid_info.EPS[None])
            for i in qd.static(range(4)):
                rigid_info.qpos.grad[i_q_start + 3 + i, i_b] = (
                    rigid_info.qpos.grad[i_q_start + 3 + i, i_b] + quat_raw_grad[i]
                )
            for i_d_ in qd.static(range(6)):
                dyn_state.dofs.pos.grad[i_d_start + i_d_, i_b] = 0.0
            pos_grad = qd.Vector([0.0, 0.0, 0.0], dt=gs.qd_float)
            quat_grad = qd.Vector([0.0, 0.0, 0.0, 0.0], dt=gs.qd_float)

        elif joint_type == gs.JOINT_TYPE.REVOLUTE:
            axis = dyn_info.dofs.motion_ang[I_d]
            angle = rigid_info.qpos[i_q_start, i_b] - rigid_info.qpos0[i_q_start, i_b]
            rotvec = axis * angle
            qloc = gu.qd_rotvec_to_quat(rotvec)
            # quat_out = transform_quat_by_quat(qloc, quat_in) = normalize(quat_mul(quat_in, qloc))
            quat_out_raw = gu.qd_quat_mul(quat_in, qloc)
            quat_out = gu.qd_normalize(quat_out_raw, rigid_info.EPS[None])

            # pos_out = xanchor - transform(joint_pos, quat_out)
            # xanchor = transform(joint_pos, quat_in) + pos_in
            quat_out_grad = quat_grad - gu.qd_transform_by_quat_grad_quat(joint_pos, quat_out, pos_grad)
            quat_out_raw_grad = gu.qd_normalize_grad(quat_out_raw, quat_out_grad, rigid_info.EPS[None])
            qloc_grad = gu.qd_quat_mul_grad_rhs(quat_in, qloc, quat_out_raw_grad)
            quat_in_grad_apply = gu.qd_quat_mul_grad_lhs(quat_in, qloc, quat_out_raw_grad)
            rotvec_grad = gu.qd_rotvec_to_quat_grad_rotvec(rotvec, qloc_grad)
            angle_grad = axis.dot(rotvec_grad)
            # The forward also publishes the angle as dofs.pos[i_d_start] = qpos - qpos0, whose grad (accumulated by the
            # force-stage reverses) folds back linearly.
            rigid_info.qpos.grad[i_q_start, i_b] = (
                rigid_info.qpos.grad[i_q_start, i_b] + angle_grad + dyn_state.dofs.pos.grad[i_d_start, i_b]
            )
            dyn_state.dofs.pos.grad[i_d_start, i_b] = 0.0

            # grad into xanchor = pos_grad (from pos_out) + downstream xanchor_grad_in
            xanchor_grad = pos_grad + xanchor_grad_in
            quat_in_grad = (
                quat_in_grad_apply
                + gu.qd_transform_by_quat_grad_quat(joint_pos, quat_in, xanchor_grad)
                + gu.qd_transform_by_quat_grad_quat(axis, quat_in, xaxis_grad_in)
            )
            pos_grad = xanchor_grad
            quat_grad = quat_in_grad

        elif joint_type == gs.JOINT_TYPE.PRISMATIC:
            axis = dyn_info.dofs.motion_vel[I_d]
            displacement = rigid_info.qpos[i_q_start, i_b] - rigid_info.qpos0[i_q_start, i_b]
            xaxis = gu.qd_transform_by_quat(axis, quat_in)
            # pos_out = pos_in + xaxis * displacement, quat_out = quat_in
            displacement_grad = xaxis.dot(pos_grad)
            # The forward also publishes the displacement as dofs.pos[i_d_start] = qpos - qpos0, whose grad (accumulated
            # by the force-stage reverses) folds back linearly.
            rigid_info.qpos.grad[i_q_start, i_b] = (
                rigid_info.qpos.grad[i_q_start, i_b] + displacement_grad + dyn_state.dofs.pos.grad[i_d_start, i_b]
            )
            dyn_state.dofs.pos.grad[i_d_start, i_b] = 0.0
            xaxis_grad = pos_grad * displacement + xaxis_grad_in
            # pos_out never reads xanchor here (pos_out = pos_in + xaxis * displacement), so only the downstream xanchor
            # consumer's grad flows through xanchor = T(joint_pos, quat_in) + pos_in into quat_in, and pos_grad itself
            # reaches pos_in directly.
            quat_in_grad = (
                quat_grad
                + gu.qd_transform_by_quat_grad_quat(axis, quat_in, xaxis_grad)
                + gu.qd_transform_by_quat_grad_quat(joint_pos, quat_in, xanchor_grad_in)
            )
            pos_grad = pos_grad + xanchor_grad_in
            quat_grad = quat_in_grad

        elif joint_type == gs.JOINT_TYPE.SPHERICAL:
            # qloc = qpos[i_q_start:i_q_start+4] (direct), quat_out = normalize(quat_mul(quat_in, qloc)).
            # axis defaults to [0,0,1] (xaxis = transform(axis, quat_in)).
            axis = qd.Vector([0.0, 0.0, 1.0], dt=gs.qd_float)
            qloc = qd.Vector(
                [
                    rigid_info.qpos[i_q_start, i_b],
                    rigid_info.qpos[i_q_start + 1, i_b],
                    rigid_info.qpos[i_q_start + 2, i_b],
                    rigid_info.qpos[i_q_start + 3, i_b],
                ],
                dt=gs.qd_float,
            )
            quat_out_raw = gu.qd_quat_mul(quat_in, qloc)
            quat_out = gu.qd_normalize(quat_out_raw, rigid_info.EPS[None])
            quat_out_grad = quat_grad - gu.qd_transform_by_quat_grad_quat(joint_pos, quat_out, pos_grad)
            quat_out_raw_grad = gu.qd_normalize_grad(quat_out_raw, quat_out_grad, rigid_info.EPS[None])
            qloc_grad = gu.qd_quat_mul_grad_rhs(quat_in, qloc, quat_out_raw_grad)
            quat_in_grad_apply = gu.qd_quat_mul_grad_lhs(quat_in, qloc, quat_out_raw_grad)
            # The forward also publishes the joint coordinate as dofs.pos = quat_to_xyz(qloc), whose grad (accumulated
            # by the force-stage reverses) folds back through the Euler extraction.
            xyz_grad = qd.Vector(
                [
                    dyn_state.dofs.pos.grad[i_d_start, i_b],
                    dyn_state.dofs.pos.grad[i_d_start + 1, i_b],
                    dyn_state.dofs.pos.grad[i_d_start + 2, i_b],
                ],
                dt=gs.qd_float,
            )
            qloc_grad = qloc_grad + gu.qd_quat_to_xyz_grad_quat(qloc, rigid_info.EPS[None], xyz_grad)
            for i in qd.static(range(4)):
                rigid_info.qpos.grad[i_q_start + i, i_b] = rigid_info.qpos.grad[i_q_start + i, i_b] + qloc_grad[i]
            for i_d_ in qd.static(range(3)):
                dyn_state.dofs.pos.grad[i_d_start + i_d_, i_b] = 0.0
            xanchor_grad = pos_grad + xanchor_grad_in
            quat_in_grad = (
                quat_in_grad_apply
                + gu.qd_transform_by_quat_grad_quat(joint_pos, quat_in, xanchor_grad)
                + gu.qd_transform_by_quat_grad_quat(axis, quat_in, xaxis_grad_in)
            )
            pos_grad = xanchor_grad
            quat_grad = quat_in_grad

        else:
            # A fixed joint passes the pose through unchanged
            pass

        for i in qd.static(range(3)):
            dyn_state.joints.xanchor.grad[i_j, i_b][i] = 0.0
            dyn_state.joints.xaxis.grad[i_j, i_b][i] = 0.0

    # Reverse the arm-base composition (slot 0):
    #   arm_base_pos  = parent_pos + transform(link_offset_pos, parent_quat)
    #   arm_base_quat = normalize(quat_mul(parent_quat, link_offset_quat))
    # propagating slot-0 grad (pos_grad, quat_grad) into the parent's pose grad. A root hanging from the fixed root link
    # of another root reads the pose of that link from its state (see func_forward_kinematics_link), so its grad goes
    # there, along with that of the other roots hanging from it and of the link itself, whose threads add concurrently.
    if i_pl != -1:
        link_offset_pos = dyn_info.links.pos[I_l]
        link_offset_quat = dyn_info.links.quat[I_l]
        I_pl = [i_pl, i_b] if qd.static(rigid_config.batch_links_info) else i_pl
        i_fr_parent = -1
        parent_quat = dyn_state.links.quat[i_pl, i_b]
        if dyn_info.links.root_idx[I_l] == i_l:
            i_fr_parent = dyn_info.links.fixed_root_idx[I_pl]
            parent_quat = gu.qd_normalize(dyn_state.fixed_roots.quat[i_fr_parent, i_b], rigid_info.EPS[None])
        parent_quat_grad = gu.qd_transform_pos_quat_by_trans_quat_grad_t_quat(
            link_offset_pos, link_offset_quat, parent_quat, pos_grad, quat_grad, rigid_info.EPS[None]
        )
        if i_fr_parent == -1:
            dyn_state.links.pos.grad[i_pl, i_b] = dyn_state.links.pos.grad[i_pl, i_b] + pos_grad
            dyn_state.links.quat.grad[i_pl, i_b] = dyn_state.links.quat.grad[i_pl, i_b] + parent_quat_grad
        else:
            qd.atomic_add(dyn_state.fixed_roots.pos.grad[i_fr_parent, i_b], pos_grad)
            qd.atomic_add(
                dyn_state.fixed_roots.quat.grad[i_fr_parent, i_b],
                gu.qd_normalize_grad(
                    dyn_state.fixed_roots.quat[i_fr_parent, i_b], parent_quat_grad, rigid_info.EPS[None]
                ),
            )

    # The forward copies the pose of a fixed root link from its state, normalizing its quaternion as the one of a free
    # joint (see func_forward_kinematics_link). The state persists across substeps, so its grad keeps accumulating.
    i_fr = dyn_info.links.fixed_root_idx[I_l]
    if i_fr != -1:
        qd.atomic_add(dyn_state.fixed_roots.pos.grad[i_fr, i_b], dyn_state.links.pos.grad[i_l, i_b])
        qd.atomic_add(
            dyn_state.fixed_roots.quat.grad[i_fr, i_b],
            gu.qd_normalize_grad(
                dyn_state.fixed_roots.quat[i_fr, i_b], dyn_state.links.quat.grad[i_l, i_b], rigid_info.EPS[None]
            ),
        )
    for i in qd.static(range(3)):
        dyn_state.links.pos.grad[i_l, i_b][i] = 0.0
    for i in qd.static(range(4)):
        dyn_state.links.quat.grad[i_l, i_b][i] = 0.0


@qd.kernel(fastcache=True)
def kernel_manual_forward_kinematics_bw(
    dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Propagate geom and link pose gradients back to qpos and the poses of the fixed roots.

    Each geom first contributes to the pose of its link. The sweep walks from leaves to root, so each link
    receives its children's gradients before reversing its own joint chain. A link may carry several
    joints (e.g. a planar floating base = slide-x + slide-z + hinge-y on one link). The forward composes them in
    sequence and caches the per-joint intermediate pose in dyn_state.links.{pos,quat}_bw[i_l, k]: slot 0 is the parent
    pose composed with the link's fixed offset, slot k+1 the pose after joint k, slot n_joints the final link pose. The
    reverse seeds the grad on the final pose, reverses joint k for k = n_joints-1 .. 0 (each step consumes the grad on
    slot k+1 and emits qpos.grad for that joint plus the grad on slot k), then reverses the base composition into the
    parent's pose grad. Each joint also feeds dyn_state.joints.{xanchor,xaxis} downstream (forward velocity), so their
    accumulated grads are folded back through slot k as well.
    """
    # A geom is attached by the same fixed transform as a child link. Multiple geoms can share one link.
    # Reverse all variants, including fixed geoms, but skip the padding slot of a scene without geoms.
    qd.loop_config(name="geoms_bw", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_g, i_b in qd.ndrange(*dyn_state.geoms.pos.shape, axes=qd.static(eoa(dyn_state.geoms.is_verts_updated))):
        i_l = dyn_info.geoms.link_idx[i_g]
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        i_e = dyn_info.links.entity_idx[I_l]
        is_placed = dyn_info.entities.geom_start[i_e] <= i_g < dyn_info.entities.geom_end[i_e]
        if is_placed:
            pos_grad = dyn_state.geoms.pos.grad[i_g, i_b]
            quat_grad = gu.qd_transform_pos_quat_by_trans_quat_grad_t_quat(
                dyn_info.geoms.pos[i_g],
                dyn_info.geoms.quat[i_g],
                dyn_state.links.quat[i_l, i_b],
                pos_grad,
                dyn_state.geoms.quat.grad[i_g, i_b],
                rigid_info.EPS[None],
            )
            qd.atomic_add(dyn_state.links.pos.grad[i_l, i_b], pos_grad)
            qd.atomic_add(dyn_state.links.quat.grad[i_l, i_b], quat_grad)
            dyn_state.geoms.pos.grad[i_g, i_b] = qd.Vector.zero(gs.qd_float, 3)
            dyn_state.geoms.quat.grad[i_g, i_b] = qd.Vector.zero(gs.qd_float, 4)

    # Leaf to root: a child's grad on its parent lands before the parent's own iteration consumes it, so each root walks
    # its span descending, static links and trees together (see func_update_kinematics_root in forward_kinematics.py)
    qd.loop_config(name="manual_fk_only_bw", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_r, i_b in qd.ndrange(
        rigid_info.roots_link_idx.shape[0], dyn_state.links.pos.shape[1], axes=qd.static(eoa(dyn_state.links.pos))
    ):
        i_rl = rigid_info.roots_link_idx[i_r]
        i_l_end = rigid_info.links_root_end[i_rl]
        for i_l_ in range(i_l_end - i_rl):
            i_l = i_l_end - 1 - i_l_
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            if dyn_info.links.root_idx[I_l] == i_rl:
                func_forward_kinematics_link_bw(i_l, i_b, dyn_state, dyn_info, rigid_info, rigid_config)


@qd.func
def func_cd_contraction_bw(i_b: int, i_l: int, i_j_: int, i_d_start: int, i_d_end: int, dyn_state: DynState):
    """Reverse of the forward-velocity contraction atomic_add(cd_*_bw[i_l, i_j_], cdof_*[i_d] * vel[i_d]) over
    dofs [i_d_start, i_d_end): accumulates cd_*_bw[i_j_].grad into cdof_{ang,vel}.grad and vel.grad."""
    cd_vel_grad = dyn_state.links.cd_vel_bw.grad[i_l, i_j_, i_b]
    cd_ang_grad = dyn_state.links.cd_ang_bw.grad[i_l, i_j_, i_b]
    for i_d in range(i_d_start, i_d_end):
        dof_vel = dyn_state.dofs.vel[i_d, i_b]
        cdof_vel = dyn_state.dofs.cdof_vel[i_d, i_b]
        cdof_ang = dyn_state.dofs.cdof_ang[i_d, i_b]
        for i in qd.static(range(3)):
            dyn_state.dofs.cdof_vel.grad[i_d, i_b][i] = (
                dyn_state.dofs.cdof_vel.grad[i_d, i_b][i] + cd_vel_grad[i] * dof_vel
            )
            dyn_state.dofs.cdof_ang.grad[i_d, i_b][i] = (
                dyn_state.dofs.cdof_ang.grad[i_d, i_b][i] + cd_ang_grad[i] * dof_vel
            )
        dyn_state.dofs.vel.grad[i_d, i_b] = (
            dyn_state.dofs.vel.grad[i_d, i_b] + cdof_vel.dot(cd_vel_grad) + cdof_ang.dot(cd_ang_grad)
        )


@qd.func
def func_forward_velocity_link_bw(
    i_l: int, i_b: int, dyn_state: DynState, dyn_info: DynInfo, rigid_config: qd.template()
):
    """Reverse the forward velocity of link i_l of env i_b.

    Its velocity grads flow back to its dof velocities, its motion subspace and its parent's velocity grads (see
    kernel_manual_forward_velocity_bw).
    """
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    n_joints = dyn_info.links.joint_end[I_l] - dyn_info.links.joint_start[I_l]
    i_pl = dyn_info.links.parent_idx[I_l]

    # --- Step 1 reverse: cd_*[i_l].grad -> cd_*_bw[i_l, n_joints].grad
    for i in qd.static(range(3)):
        dyn_state.links.cd_vel_bw.grad[i_l, n_joints, i_b][i] = (
            dyn_state.links.cd_vel_bw.grad[i_l, n_joints, i_b][i] + dyn_state.links.cd_vel.grad[i_l, i_b][i]
        )
        dyn_state.links.cd_ang_bw.grad[i_l, n_joints, i_b][i] = (
            dyn_state.links.cd_ang_bw.grad[i_l, n_joints, i_b][i] + dyn_state.links.cd_ang.grad[i_l, i_b][i]
        )
    # consume cd_vel/cd_ang.grad[i_l]
    for i in qd.static(range(3)):
        dyn_state.links.cd_vel.grad[i_l, i_b][i] = 0.0
        dyn_state.links.cd_ang.grad[i_l, i_b][i] = 0.0

    # --- Step 2: iterate joints in reverse
    for i_j_rev_ in range(n_joints):
        i_j_ = n_joints - 1 - i_j_rev_
        i_j = i_j_ + dyn_info.links.joint_start[I_l]
        I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
        joint_type = dyn_info.joints.type[I_j]
        i_d_joint_start = dyn_info.joints.dof_start[I_j]
        i_d_end = dyn_info.joints.dof_end[I_j]
        i_j_next_ = i_j_ + 1

        # --- Reverse the joint-space contraction into cd_*_bw[i_j_next_].
        # Forward (FREE contracts only its angular dofs here, the linear ones go through slot i_j_):
        #   cd_vel_dof = cdof_vel[i_d] * vel[i_d], atomic_add(cd_vel_bw[i_j_next_], cd_vel_dof)
        #   cd_ang_dof = cdof_ang[i_d] * vel[i_d], atomic_add(cd_ang_bw[i_j_next_], cd_ang_dof)
        i_d_start = i_d_joint_start + 3 if joint_type == gs.JOINT_TYPE.FREE else i_d_joint_start
        func_cd_contraction_bw(i_b, i_l, i_j_next_, i_d_start, i_d_end, dyn_state)
        cd_vel_next_grad = dyn_state.links.cd_vel_bw.grad[i_l, i_j_next_, i_b]
        cd_ang_next_grad = dyn_state.links.cd_ang_bw.grad[i_l, i_j_next_, i_b]

        # --- Reverse the slot copy cd_*_bw[i_j_next_] = cd_*_bw[i_j_]
        for i in qd.static(range(3)):
            dyn_state.links.cd_vel_bw.grad[i_l, i_j_, i_b][i] = (
                dyn_state.links.cd_vel_bw.grad[i_l, i_j_, i_b][i] + cd_vel_next_grad[i]
            )
            dyn_state.links.cd_ang_bw.grad[i_l, i_j_, i_b][i] = (
                dyn_state.links.cd_ang_bw.grad[i_l, i_j_, i_b][i] + cd_ang_next_grad[i]
            )
        # consume slot i_j_next_
        for i in qd.static(range(3)):
            dyn_state.links.cd_vel_bw.grad[i_l, i_j_next_, i_b][i] = 0.0
            dyn_state.links.cd_ang_bw.grad[i_l, i_j_next_, i_b][i] = 0.0

        # --- Reverse motion_cross_motion:
        # Forward: (cdofd_ang[i_d], cdofd_vel[i_d]) =
        #     motion_cross_motion(cd_ang_bw[i_j_], cd_vel_bw[i_j_], cdof_ang[i_d], cdof_vel[i_d])
        # over the same dof range as the contraction above (FREE applies it to its angular dofs only).
        cd_ang = dyn_state.links.cd_ang_bw[i_l, i_j_, i_b]
        cd_vel = dyn_state.links.cd_vel_bw[i_l, i_j_, i_b]
        for i_d in range(i_d_start, i_d_end):
            cdofd_ang_grad = dyn_state.dofs.cdofd_ang.grad[i_d, i_b]
            cdofd_vel_grad = dyn_state.dofs.cdofd_vel.grad[i_d, i_b]
            cdof_ang = dyn_state.dofs.cdof_ang[i_d, i_b]
            cdof_vel = dyn_state.dofs.cdof_vel[i_d, i_b]
            cd_ang_grad, cd_vel_grad, cdof_ang_grad, cdof_vel_grad = gu.motion_cross_motion_grad(
                cd_ang, cd_vel, cdof_ang, cdof_vel, cdofd_ang_grad, cdofd_vel_grad
            )
            for i in qd.static(range(3)):
                dyn_state.links.cd_ang_bw.grad[i_l, i_j_, i_b][i] = (
                    dyn_state.links.cd_ang_bw.grad[i_l, i_j_, i_b][i] + cd_ang_grad[i]
                )
                dyn_state.links.cd_vel_bw.grad[i_l, i_j_, i_b][i] = (
                    dyn_state.links.cd_vel_bw.grad[i_l, i_j_, i_b][i] + cd_vel_grad[i]
                )
                dyn_state.dofs.cdof_ang.grad[i_d, i_b][i] = dyn_state.dofs.cdof_ang.grad[i_d, i_b][i] + cdof_ang_grad[i]
                dyn_state.dofs.cdof_vel.grad[i_d, i_b][i] = dyn_state.dofs.cdof_vel.grad[i_d, i_b][i] + cdof_vel_grad[i]
            # consume cdofd_*.grad[i_d]
            for i in qd.static(range(3)):
                dyn_state.dofs.cdofd_ang.grad[i_d, i_b][i] = 0.0
                dyn_state.dofs.cdofd_vel.grad[i_d, i_b][i] = 0.0
        if joint_type == gs.JOINT_TYPE.FREE:
            # Linear dofs: the forward writes constant-zero cdofd, so the reverse is a no-op, and the grads are consumed
            # so they do not leak into the next substep
            for i_d_ in qd.static(range(3)):
                i_d = i_d_joint_start + i_d_
                for i in qd.static(range(3)):
                    dyn_state.dofs.cdofd_ang.grad[i_d, i_b][i] = 0.0
                    dyn_state.dofs.cdofd_vel.grad[i_d, i_b][i] = 0.0

        # --- Reverse the FREE linear contraction into cd_*_bw[i_j_].
        # Forward (FREE linear pre-motion_cross_motion): for i_d_=0..2 at i_d = i_d_joint_start + i_d_,
        #   cd_vel_dof = cdof_vel[i_d] * vel[i_d], atomic_add(cd_vel_bw[i_j_], cd_vel_dof)
        #   cd_ang_dof = cdof_ang[i_d] * vel[i_d], atomic_add(cd_ang_bw[i_j_], cd_ang_dof)
        if joint_type == gs.JOINT_TYPE.FREE:
            func_cd_contraction_bw(i_b, i_l, i_j_, i_d_joint_start, i_d_joint_start + 3, dyn_state)

    # --- Step 1 (initial cd_* setup) reverse:
    # Forward: cd_*_bw[i_l, 0, i_b] = parent.cd_*[i_pl, i_b] (if i_pl != -1 and i_l is no root) else 0
    # Reverse: parent.cd_*.grad[i_pl] += cd_*_bw[i_l, 0].grad, then slot 0 is consumed
    cd_vel_pl_grad = dyn_state.links.cd_vel_bw.grad[i_l, 0, i_b]
    cd_ang_pl_grad = dyn_state.links.cd_ang_bw.grad[i_l, 0, i_b]
    if i_pl != -1 and dyn_info.links.root_idx[I_l] != i_l:
        for i in qd.static(range(3)):
            dyn_state.links.cd_vel.grad[i_pl, i_b][i] = dyn_state.links.cd_vel.grad[i_pl, i_b][i] + cd_vel_pl_grad[i]
            dyn_state.links.cd_ang.grad[i_pl, i_b][i] = dyn_state.links.cd_ang.grad[i_pl, i_b][i] + cd_ang_pl_grad[i]
    # consume slot 0
    for i in qd.static(range(3)):
        dyn_state.links.cd_vel_bw.grad[i_l, 0, i_b][i] = 0.0
        dyn_state.links.cd_ang_bw.grad[i_l, 0, i_b][i] = 0.0


@qd.kernel(fastcache=True)
def kernel_manual_forward_velocity_bw(
    dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Manual reverse of kernel_forward_velocity: link velocity grads back to dof velocity and cdof grads.

    Consumes the grad seeds on cd_vel / cd_ang, their per-joint caches cd_{vel,ang}_bw and cdofd_{ang,vel}, and
    accumulates into dyn_state.dofs.{vel,cdof_ang,cdof_vel}.grad plus the parent links' cd_{vel,ang}.grad (the
    cross-link chain matching the forward replay's cd_*_bw[i_l, 0] = parent cd_*).
    """
    # Leaf to root, one thread per root (see kernel_manual_forward_kinematics_bw)
    qd.loop_config(
        name="manual_forward_velocity_bw", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    )
    for i_r, i_b in qd.ndrange(
        rigid_info.roots_link_idx.shape[0], dyn_state.links.pos.shape[1], axes=qd.static(eoa(dyn_state.links.pos))
    ):
        i_rl = rigid_info.roots_link_idx[i_r]
        i_l_end = rigid_info.links_root_end[i_rl]
        for i_l_ in range(i_l_end - i_rl):
            i_l = i_l_end - 1 - i_l_
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            if dyn_info.links.root_idx[I_l] == i_rl:
                func_forward_velocity_link_bw(i_l, i_b, dyn_state, dyn_info, rigid_config)


@qd.kernel(fastcache=True)
def kernel_manual_COM_links_bw(
    dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Propagate gradients of the motion axes and spatial inertias to the link poses (see func_COM_links).

    Each link first keeps the gradient on its own copy of the center of mass. Only the mass-weighted mean needs
    the whole root. A root sums those contributions in link order before the pose gradients can run in parallel.
    No link sleeps in a differentiable scene.
    """
    qd.loop_config(name="com_links_bw", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.links.pos))):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        # A small world rotation dtheta changes each column of R by dtheta x R[:, i].
        # The inertia and the angular axes of free and spherical joints follow the same rotation of the link.
        inertia = dyn_info.links.inertial_i[I_l]
        inertia_grad = dyn_state.links.cinr_inertial.grad[i_l, i_b]
        R = gu.qd_quat_to_R(dyn_state.links.inertial_quat[i_l, i_b], rigid_info.EPS[None])
        R_grad = inertia_grad @ R @ inertia.transpose() + inertia_grad.transpose() @ R @ inertia
        rot_grad = qd.Vector.zero(gs.qd_float, 3)
        for i in qd.static(range(3)):
            rot_grad = rot_grad + R[:, i].cross(R_grad[:, i])

        # The parallel-axis term and the first moment both depend on the displacement from the root COM
        inertial_pos = dyn_state.links.inertial_pos[i_l, i_b]
        inertial_pos_grad = dyn_state.links.inertial_pos.grad[i_l, i_b] + dyn_info.links.inertial_mass[I_l] * (
            dyn_state.links.cinr_pos.grad[i_l, i_b]
            + 2.0 * inertia_grad.trace() * inertial_pos
            - (inertia_grad + inertia_grad.transpose()) @ inertial_pos
        )
        dyn_state.links.inertial_pos.grad[i_l, i_b] = inertial_pos_grad
        com_grad = dyn_state.links.root_COM.grad[i_l, i_b] - inertial_pos_grad
        dyn_state.links.cinr_inertial.grad[i_l, i_b] = qd.Matrix.zero(gs.qd_float, 3, 3)
        dyn_state.links.cinr_pos.grad[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
        dyn_state.links.cinr_mass.grad[i_l, i_b] = 0.0

        for i_j in range(dyn_info.links.joint_start[I_l], dyn_info.links.joint_end[I_l]):
            I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
            joint_type = dyn_info.joints.type[I_j]
            offset_pos = dyn_state.links.root_COM[i_l, i_b] - dyn_state.joints.xanchor[i_j, i_b]
            offset_pos_grad = qd.Vector.zero(gs.qd_float, 3)
            for i_d in range(dyn_info.joints.dof_start[I_j], dyn_info.joints.dof_end[I_j]):
                vel_grad = dyn_state.dofs.cdof_vel.grad[i_d, i_b]
                ang_grad = dyn_state.dofs.cdof_ang.grad[i_d, i_b]
                dyn_state.dofs.cdof_vel.grad[i_d, i_b] = qd.Vector.zero(gs.qd_float, 3)
                dyn_state.dofs.cdof_ang.grad[i_d, i_b] = qd.Vector.zero(gs.qd_float, 3)
                if joint_type == gs.JOINT_TYPE.PRISMATIC:
                    dyn_state.joints.xaxis.grad[i_j, i_b] = dyn_state.joints.xaxis.grad[i_j, i_b] + vel_grad
                else:
                    # cdof_vel = axis x offset_pos. A free translation has a constant velocity axis and zero cdof_ang
                    axis = dyn_state.dofs.cdof_ang[i_d, i_b]
                    offset_pos_grad = offset_pos_grad + vel_grad.cross(axis)
                    axis_grad = ang_grad + offset_pos.cross(vel_grad)
                    if joint_type == gs.JOINT_TYPE.REVOLUTE:
                        dyn_state.joints.xaxis.grad[i_j, i_b] = dyn_state.joints.xaxis.grad[i_j, i_b] + axis_grad
                    else:
                        rot_grad = rot_grad + axis.cross(axis_grad)
            dyn_state.joints.xanchor.grad[i_j, i_b] = dyn_state.joints.xanchor.grad[i_j, i_b] - offset_pos_grad
            com_grad = com_grad + offset_pos_grad

        dyn_state.links.root_COM.grad[i_l, i_b] = com_grad
        # Convert the world rotation gradient to quaternion coordinates using dtheta = 2 Im(dq q*) / |q|^2
        quat = dyn_state.links.quat[i_l, i_b]
        rot_quat = qd.Vector.zero(gs.qd_float, 4)
        rot_quat[1:] = rot_grad
        quat_grad = (2.0 / quat.norm_sqr()) * gu.qd_quat_mul(rot_quat, quat)
        dyn_state.links.quat.grad[i_l, i_b] = dyn_state.links.quat.grad[i_l, i_b] + quat_grad

    qd.loop_config(name="com_sum_bw", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_r, i_b in qd.ndrange(
        rigid_info.roots_link_idx.shape[0], dyn_state.links.pos.shape[1], axes=qd.static(eoa(dyn_state.links.pos))
    ):
        i_rl = rigid_info.roots_link_idx[i_r]
        com_grad = qd.Vector.zero(gs.qd_float, 3)
        mass_sum = 0.0
        for i_l in range(i_rl, rigid_info.links_root_end[i_rl]):
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            if dyn_info.links.root_idx[I_l] == i_rl:
                mass_sum = mass_sum + dyn_info.links.inertial_mass[I_l]
                com_grad = com_grad + dyn_state.links.root_COM.grad[i_l, i_b]
                dyn_state.links.root_COM.grad[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
        if mass_sum > rigid_info.EPS[None]:
            for i_l in range(i_rl, rigid_info.links_root_end[i_rl]):
                I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                if dyn_info.links.root_idx[I_l] == i_rl:
                    weight = dyn_info.links.inertial_mass[I_l] / mass_sum
                    dyn_state.links.inertial_pos.grad[i_l, i_b] = (
                        dyn_state.links.inertial_pos.grad[i_l, i_b] + weight * com_grad
                    )
        else:
            dyn_state.links.inertial_pos.grad[i_rl, i_b] = dyn_state.links.inertial_pos.grad[i_rl, i_b] + com_grad

    qd.loop_config(name="com_inertial_bw", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.links.pos))):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        pos_grad = dyn_state.links.inertial_pos.grad[i_l, i_b]
        quat_grad = dyn_state.links.inertial_quat.grad[i_l, i_b] + dyn_state.links.cinr_quat.grad[i_l, i_b]
        dyn_state.links.inertial_pos.grad[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
        dyn_state.links.inertial_quat.grad[i_l, i_b] = qd.Vector.zero(gs.qd_float, 4)
        dyn_state.links.cinr_quat.grad[i_l, i_b] = qd.Vector.zero(gs.qd_float, 4)

        quat = dyn_state.links.quat[i_l, i_b]
        quat_local = dyn_info.links.inertial_quat[I_l]
        pos_local = dyn_info.links.inertial_pos[I_l]
        link_quat_grad = gu.qd_transform_pos_quat_by_trans_quat_grad_t_quat(
            pos_local, quat_local, quat, pos_grad, quat_grad, rigid_info.EPS[None]
        )
        dyn_state.links.pos.grad[i_l, i_b] = dyn_state.links.pos.grad[i_l, i_b] + pos_grad
        dyn_state.links.quat.grad[i_l, i_b] = dyn_state.links.quat.grad[i_l, i_b] + link_quat_grad


@qd.kernel(fastcache=True)
def kernel_manual_compute_qacc_bw(dyn_state: DynState, rigid_info: RigidInfo, rigid_config: qd.template()):
    """Manual backward for func_compute_qacc via the implicit function theorem (IFT).

    Forward chain (func_compute_qacc):
        acc_smooth = M^{-1} . qf_smooth   (per-block LDL^T solve in func_solve_mass_block)
        acc[i]     = acc_smooth[i]        (identity copy)

    Reverse chain (manual, by IFT and symmetry of M = L^T D L):
        acc_smooth.grad += acc.grad   (reverse of the identity copy; acc.grad is then consumed since the forward
                                       copy overwrites acc)
        force_contrib    = M^{-1} . acc_smooth.grad   (M is symmetric, so M^{-T} = M^{-1})
        qf_smooth.grad  += force_contrib
        mass_mat[i, i].grad += -force_contrib[i] * acc_smooth[i]
        mass_mat[i, j].grad += -(force_contrib[i] * acc_smooth[j] + force_contrib[j] * acc_smooth[i])    (i > j)
    mass_mat is stored lower-triangular with the upper half implicit by symmetry, so each off-diagonal parameter
    combines the chain terms of both its (i, j) and (j, i) occurrences. The forward factored the dense mass_mat into
    mass_mat_L / mass_mat_D_inv already, so only mass_mat.grad is touched here; this kernel is the single place the
    backward path populates it, and kernel_forward_dynamics_without_qacc.grad then reverses it into link poses.

    Like func_solve_mass_block, the triangular solves and the IFT outer product are restricted to the mass blocks of
    each kinematic tree (see dofs_mass_block_start in rigid/data.py): elimination never crosses a block, and
    cross-block mass entries are structural zeros whose grads must stay zero.
    """
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_t, i_b in qd.ndrange(
        rigid_info.trees_root_idx.shape[0],
        dyn_state.dofs.force.shape[1],
        axes=qd.static(eoa(dyn_state.dofs.acc_smooth_bw)),
    ):
        i_d_tree_start = rigid_info.trees_dof_start[i_t]
        i_d_tree_end = i_d_tree_start + rigid_info.trees_n_dofs[i_t]

        # Reverse of acc[i] = acc_smooth[i]: drain acc.grad into the acc_smooth.grad seed, stashed in
        # acc_smooth_bw[0] as the input of the LDL^T reverse solve. acc.grad is consumed since the forward copy
        # overwrites acc.
        for i_d in range(i_d_tree_start, i_d_tree_end):
            dyn_state.dofs.acc_smooth_bw[0, i_d, i_b] = (
                dyn_state.dofs.acc_smooth.grad[i_d, i_b] + dyn_state.dofs.acc.grad[i_d, i_b]
            )
            dyn_state.dofs.acc.grad[i_d, i_b] = 0.0
            dyn_state.dofs.acc_smooth.grad[i_d, i_b] = 0.0

        # Step 1: solve L^T . u = seed (input from [0], output to [1])
        #   u[i] = seed[i] - sum_{j>i} L[j,i] * u[j]
        for i_d_ in range(i_d_tree_end - i_d_tree_start):
            i_d = i_d_tree_end - i_d_ - 1
            i_d_block_end = rigid_info.dofs_mass_block_end[i_d]
            x = dyn_state.dofs.acc_smooth_bw[0, i_d, i_b]
            for j_d in range(i_d + 1, i_d_block_end):
                x = x - rigid_info.mass_mat_L[j_d, i_d, i_b] * dyn_state.dofs.acc_smooth_bw[1, j_d, i_b]
            dyn_state.dofs.acc_smooth_bw[1, i_d, i_b] = x

        # Step 2: v = D^{-1} . u (output to [0], overwriting input)
        for i_d in range(i_d_tree_start, i_d_tree_end):
            dyn_state.dofs.acc_smooth_bw[0, i_d, i_b] = (
                dyn_state.dofs.acc_smooth_bw[1, i_d, i_b] * rigid_info.mass_mat_D_inv[i_d, i_b]
            )

        # Step 3: solve L . delta = v (input from [0], output to [1])
        #   delta[i] = v[i] - sum_{j<i} L[i,j] * delta[j]
        for i_d in range(i_d_tree_start, i_d_tree_end):
            i_d_block_start = rigid_info.dofs_mass_block_start[i_d]
            x = dyn_state.dofs.acc_smooth_bw[0, i_d, i_b]
            for j_d in range(i_d_block_start, i_d):
                x = x - rigid_info.mass_mat_L[i_d, j_d, i_b] * dyn_state.dofs.acc_smooth_bw[1, j_d, i_b]
            dyn_state.dofs.acc_smooth_bw[1, i_d, i_b] = x

        # Accumulate into qf_smooth.grad.
        for i_d in range(i_d_tree_start, i_d_tree_end):
            dyn_state.dofs.qf_smooth.grad[i_d, i_b] = (
                dyn_state.dofs.qf_smooth.grad[i_d, i_b] + dyn_state.dofs.acc_smooth_bw[1, i_d, i_b]
            )

        # IFT seed for mass_mat.grad, restricted to each lower-triangular in-block pair (see the docstring).
        for i_d in range(i_d_tree_start, i_d_tree_end):
            i_d_block_start = rigid_info.dofs_mass_block_start[i_d]
            force_contrib_i = dyn_state.dofs.acc_smooth_bw[1, i_d, i_b]
            acc_smooth_i = dyn_state.dofs.acc_smooth[i_d, i_b]
            rigid_info.mass_mat.grad[i_d, i_d, i_b] = (
                rigid_info.mass_mat.grad[i_d, i_d, i_b] - force_contrib_i * acc_smooth_i
            )
            for j_d in range(i_d_block_start, i_d):
                force_contrib_j = dyn_state.dofs.acc_smooth_bw[1, j_d, i_b]
                acc_smooth_j = dyn_state.dofs.acc_smooth[j_d, i_b]
                rigid_info.mass_mat.grad[i_d, j_d, i_b] = rigid_info.mass_mat.grad[i_d, j_d, i_b] - (
                    force_contrib_i * acc_smooth_j + force_contrib_j * acc_smooth_i
                )


@qd.func
def _inertial_mul_grad(pos, inertia, mass, vel, ang, g_f_ang, g_f_vel):
    """Exact adjoint of gu.inertial_mul(pos, inertia, mass, vel, ang) -> (f_ang, f_vel).

    Forward:
        f_ang = inertia @ ang + pos x vel
        f_vel = mass * vel - pos x ang
    """
    g_pos = vel.cross(g_f_ang) + g_f_vel.cross(ang)
    g_inertia = g_f_ang.outer_product(ang)
    g_mass = g_f_vel.dot(vel)
    g_vel = mass * g_f_vel + g_f_ang.cross(pos)
    g_ang = inertia.transpose() @ g_f_ang + pos.cross(g_f_vel)
    return g_pos, g_inertia, g_mass, g_vel, g_ang


@qd.func
def _motion_cross_force_grad(m_ang, m_vel, f_ang, f_vel, g_ang, g_vel):
    """Exact adjoint of gu.motion_cross_force(m_ang, m_vel, f_ang, f_vel) -> (ang, vel).

    Forward:
        vel = m_ang x f_vel
        ang = m_ang x f_ang + m_vel x f_vel
    """
    g_m_ang = f_vel.cross(g_vel) + f_ang.cross(g_ang)
    g_m_vel = f_vel.cross(g_ang)
    g_f_ang = g_ang.cross(m_ang)
    g_f_vel = g_vel.cross(m_ang) + g_ang.cross(m_vel)
    return g_m_ang, g_m_vel, g_f_ang, g_f_vel


@qd.func
def _xyz_to_quat_grad(xyz, g_q):
    """Exact adjoint of gu.qd_xyz_to_quat(xyz) -> q."""
    ai, aj, ak = 0.5 * xyz[2], -0.5 * xyz[1], 0.5 * xyz[0]
    si, sj, sk = qd.sin(ai), qd.sin(aj), qd.sin(ak)
    ci, cj, ck = qd.cos(ai), qd.cos(aj), qd.cos(ak)
    cc, cs = ci * ck, ci * sk
    sc, ss = si * ck, si * sk
    q0 = cj * cc + sj * ss
    q1 = cj * cs - sj * sc
    q2 = -cj * ss - sj * cc
    q3 = cj * sc - sj * cs

    g_ai = -g_q[0] * q3 + g_q[1] * q2 - g_q[2] * q1 + g_q[3] * q0
    g_aj = (
        g_q[0] * (-sj * cc + cj * ss)
        + g_q[1] * (-sj * cs - cj * sc)
        + g_q[2] * (sj * ss - cj * cc)
        + g_q[3] * (-sj * sc - cj * cs)
    )
    g_ak = -g_q[0] * q1 + g_q[1] * q0 - g_q[2] * q3 + g_q[3] * q2
    return qd.Vector([0.5 * g_ak, -0.5 * g_aj, 0.5 * g_ai], dt=gs.qd_float)


@qd.func
def _quat_to_rotvec_grad(quat, g_rv):
    """Exact adjoint of gu.qd_quat_to_rotvec(quat) -> rotvec."""
    q_w = quat[0]
    q_vec = qd.Vector([quat[1], quat[2], quat[3]], dt=gs.qd_float)
    s_sq = q_vec.norm_sqr()
    w_sq = q_w * q_w
    dot_vg = q_vec.dot(g_rv)

    f = gs.qd_float(0.0)
    df_ds2 = gs.qd_float(0.0)
    df_dw = gs.qd_float(0.0)
    if s_sq < 1e-2 * w_sq:
        r = s_sq / w_sq
        p = gs.qd_float(0.0)
        dp = gs.qd_float(0.0)
        for n in qd.static(range(7, -1, -1)):
            c = (-1) ** n / (2 * n + 1)
            p = p * r + c
            if qd.static(n >= 1):
                dp = dp * r + c * n
        f = (2.0 / q_w) * p
        df_ds2 = (2.0 / (q_w * w_sq)) * dp
        df_dw = (-2.0 / w_sq) * (p + 2.0 * r * dp)
    else:
        s = qd.sqrt(s_sq)
        sgn = gs.qd_float(-1.0) if q_w < 0.0 else gs.qd_float(1.0)
        inv_sinc = 2.0 * qd.atan2(s, qd.abs(q_w)) / s
        f = sgn * inv_sinc
        denom = s_sq + w_sq
        df_ds2 = sgn * (2.0 * qd.abs(q_w) / denom - inv_sinc) / (2.0 * s_sq)
        df_dw = -2.0 / denom

    g_q_w = df_dw * dot_vg
    g_q_vec = f * g_rv + (2.0 * df_ds2 * dot_vg) * q_vec
    return qd.Vector([g_q_w, g_q_vec[0], g_q_vec[1], g_q_vec[2]], dt=gs.qd_float)


@qd.func
def _func_apply_drive_bw(
    i_d: int,
    i_b: int,
    n_dofs_group: int,
    force: float,
    kv: float,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Reverse `func_apply_drive`: consume `qf_applied.grad` and `damping_implicit.grad`, returning `g_force`."""
    g_app = dyn_state.dofs.qf_applied.grad[i_d, i_b]
    g_damp = dyn_state.dofs.damping_implicit.grad[i_d, i_b]
    dyn_state.dofs.qf_applied.grad[i_d, i_b] = 0.0
    dyn_state.dofs.damping_implicit.grad[i_d, i_b] = 0.0
    g_force = gs.qd_float(0.0)
    if g_app != 0.0 or g_damp != 0.0:
        I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
        lo = dyn_info.dofs.force_range[I_d][0]
        hi = dyn_info.dofs.force_range[I_d][1]
        if force > lo and force < hi:
            g_force = g_app
        elif qd.static(rigid_config.integrator != gs.integrator.Euler and not rigid_config.enable_mujoco_compatibility):
            if (force < lo or force > hi) and g_damp != 0.0:
                force_clamped = qd.math.clamp(force, lo, hi)
                dt_invweight = rigid_info.substep_dt[None] * n_dofs_group * dyn_info.dofs.invweight[I_d]
                denom = 1.0 + dt_invweight * qd.max(kv, 0.0)
                force_end_raw = force / denom
                force_end = qd.math.clamp(force_end_raw, lo, hi)
                if qd.abs(force_end) < qd.abs(force_clamped):
                    if force_end_raw > lo and force_end_raw < hi:
                        g_force = g_damp * (-force_clamped / (force_end * force_end * dt_invweight * denom))
    return g_force


@qd.func
def _spherical_spring_c_and_deriv(thetasq):
    """Return `c = sinc_half_deriv / sinc_half` and `dc / d(thetasq)` smoothly down to `thetasq = 0`."""
    cos_half, sinc_half, sinc_half_deriv = gu.qd_half_angle_terms(thetasq)
    u = 0.25 * thetasq
    d_sinc_half_deriv = gs.qd_float(0.0)
    if u < 1.0:
        for coef in qd.static(tuple([(-1) ** n * n * (n - 1) / math.factorial(2 * n + 1) for n in range(9, 1, -1)])):
            d_sinc_half_deriv = d_sinc_half_deriv * u + coef
        d_sinc_half_deriv = 0.0625 * d_sinc_half_deriv
    else:
        d_sinc_half_deriv = (-0.125 * sinc_half - 1.5 * sinc_half_deriv) / thetasq
    c = sinc_half_deriv / sinc_half
    dc_dx = (d_sinc_half_deriv * sinc_half - 0.5 * sinc_half_deriv * sinc_half_deriv) / (sinc_half * sinc_half)
    return c, dc_dx


@qd.kernel(fastcache=True)
def kernel_manual_forward_dynamics_without_qacc_bw(
    dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Atomic-free manual reverse of kernel_forward_dynamics_without_qacc.

    Reverses the four forward dynamics stages strictly in reverse order:
      1. func_bias_force (per link)
      2. func_mass_mat_add_diag + func_mass_mat_assemble_dof (two atomic-free per-dof sweeps + zero mass_mat.grad)
      3. func_mass_mat_force (per link)
      4. func_crb_fold (root-to-leaf per root)
      5. func_crb_initialize + func_link_force_initialize (per link)
      6. func_update_acc(update_cacc=False) (leaf-to-root per root)
      7. func_torque_and_passive_force (per link actuation + stiffness, then per dof damping)
    Every output written by the forward kernel has its .grad consumed and zeroed; zero atomic operations are used.
    """
    # 1. Reverse func_bias_force
    qd.loop_config(name="manual_fd_bw_bias", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.dofs.qf_bias))):
        if func_is_awake_link(i_l, i_b, dyn_state, rigid_config):
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            cfrc_ang = dyn_state.links.cfrc_ang[i_l, i_b]
            cfrc_vel = dyn_state.links.cfrc_vel[i_l, i_b]
            g_cfrc_ang = qd.Vector.zero(gs.qd_float, 3)
            g_cfrc_vel = qd.Vector.zero(gs.qd_float, 3)
            for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
                g_force = dyn_state.dofs.force.grad[i_d, i_b] + dyn_state.dofs.qf_smooth.grad[i_d, i_b]
                dyn_state.dofs.qf_smooth.grad[i_d, i_b] = 0.0
                dyn_state.dofs.force.grad[i_d, i_b] = 0.0
                dyn_state.dofs.qf_passive.grad[i_d, i_b] = dyn_state.dofs.qf_passive.grad[i_d, i_b] + g_force
                dyn_state.dofs.qf_applied.grad[i_d, i_b] = dyn_state.dofs.qf_applied.grad[i_d, i_b] + g_force
                g_bias = dyn_state.dofs.qf_bias.grad[i_d, i_b] - g_force
                dyn_state.dofs.qf_bias.grad[i_d, i_b] = 0.0
                dyn_state.dofs.cdof_ang.grad[i_d, i_b] = dyn_state.dofs.cdof_ang.grad[i_d, i_b] + g_bias * cfrc_ang
                dyn_state.dofs.cdof_vel.grad[i_d, i_b] = dyn_state.dofs.cdof_vel.grad[i_d, i_b] + g_bias * cfrc_vel
                g_cfrc_ang = g_cfrc_ang + g_bias * dyn_state.dofs.cdof_ang[i_d, i_b]
                g_cfrc_vel = g_cfrc_vel + g_bias * dyn_state.dofs.cdof_vel[i_d, i_b]
            dyn_state.links.cfrc_ang.grad[i_l, i_b] = dyn_state.links.cfrc_ang.grad[i_l, i_b] + g_cfrc_ang
            dyn_state.links.cfrc_vel.grad[i_l, i_b] = dyn_state.links.cfrc_vel.grad[i_l, i_b] + g_cfrc_vel

    # 2a. Reverse func_mass_mat_assemble_dof into f_{ang,vel}.grad[i_d] (atomic-free)
    qd.loop_config(name="manual_fd_bw_mm_f", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_d, i_b in qd.ndrange(*dyn_state.dofs.f_ang.shape, axes=qd.static(eoa(dyn_state.dofs.f_ang))):
        is_awake = True
        if qd.static(rigid_config.use_hibernation):
            is_awake = not dyn_state.dofs.is_hibernated[i_d, i_b]
        if func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config):
            g_fa = qd.Vector.zero(gs.qd_float, 3)
            g_fv = qd.Vector.zero(gs.qd_float, 3)
            j_start = rigid_info.dofs_mass_block_start[i_d]
            j_end = qd.min(i_d + 1, rigid_info.dofs_mass_block_end[i_d])
            for j_d in range(j_start, j_end):
                mask = rigid_info.mass_parent_mask[i_d, j_d]
                if mask != 0.0:
                    g_m = rigid_info.mass_mat.grad[i_d, j_d, i_b]
                    if j_d != i_d:
                        g_m = g_m + rigid_info.mass_mat.grad[j_d, i_d, i_b]
                    g_m = g_m * mask
                    g_fa = g_fa + g_m * dyn_state.dofs.cdof_ang[j_d, i_b]
                    g_fv = g_fv + g_m * dyn_state.dofs.cdof_vel[j_d, i_b]
            dyn_state.dofs.f_ang.grad[i_d, i_b] = dyn_state.dofs.f_ang.grad[i_d, i_b] + g_fa
            dyn_state.dofs.f_vel.grad[i_d, i_b] = dyn_state.dofs.f_vel.grad[i_d, i_b] + g_fv

    # 2b. Reverse func_mass_mat_assemble_dof into cdof_{ang,vel}.grad[j_d] and consume mass_mat.grad (atomic-free)
    qd.loop_config(name="manual_fd_bw_mm_cdof", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for j_d, i_b in qd.ndrange(*dyn_state.dofs.f_ang.shape, axes=qd.static(eoa(dyn_state.dofs.f_ang))):
        is_awake = True
        if qd.static(rigid_config.use_hibernation):
            is_awake = not dyn_state.dofs.is_hibernated[j_d, i_b]
        if func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config):
            if qd.static(rigid_config.integrator == gs.integrator.approximate_implicitfast):
                dyn_state.dofs.damping_implicit.grad[j_d, i_b] = (
                    dyn_state.dofs.damping_implicit.grad[j_d, i_b]
                    + rigid_info.mass_mat.grad[j_d, j_d, i_b] * rigid_info.substep_dt[None]
                )
            g_ca = qd.Vector.zero(gs.qd_float, 3)
            g_cv = qd.Vector.zero(gs.qd_float, 3)
            i_end = rigid_info.dofs_mass_block_end[j_d]
            for i_d in range(j_d, i_end):
                mask = rigid_info.mass_parent_mask[i_d, j_d]
                if mask != 0.0:
                    g_m = rigid_info.mass_mat.grad[i_d, j_d, i_b]
                    if i_d != j_d:
                        g_m = g_m + rigid_info.mass_mat.grad[j_d, i_d, i_b]
                    g_m = g_m * mask
                    g_ca = g_ca + g_m * dyn_state.dofs.f_ang[i_d, i_b]
                    g_cv = g_cv + g_m * dyn_state.dofs.f_vel[i_d, i_b]
                rigid_info.mass_mat.grad[i_d, j_d, i_b] = 0.0
                if i_d != j_d:
                    rigid_info.mass_mat.grad[j_d, i_d, i_b] = 0.0
            dyn_state.dofs.cdof_ang.grad[j_d, i_b] = dyn_state.dofs.cdof_ang.grad[j_d, i_b] + g_ca
            dyn_state.dofs.cdof_vel.grad[j_d, i_b] = dyn_state.dofs.cdof_vel.grad[j_d, i_b] + g_cv

    # 3. Reverse func_mass_mat_force
    qd.loop_config(name="manual_fd_bw_mm_force", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.links.pos))):
        is_awake = func_is_awake_link(i_l, i_b, dyn_state, rigid_config)
        if func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config):
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            crb_pos = dyn_state.links.crb_pos[i_l, i_b]
            crb_I = dyn_state.links.crb_inertial[i_l, i_b]
            crb_m = dyn_state.links.crb_mass[i_l, i_b]
            g_pos = qd.Vector.zero(gs.qd_float, 3)
            g_I = qd.Matrix.zero(gs.qd_float, 3, 3)
            g_m = gs.qd_float(0.0)
            for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
                g_fa = dyn_state.dofs.f_ang.grad[i_d, i_b]
                g_fv = dyn_state.dofs.f_vel.grad[i_d, i_b]
                for k in qd.static(range(3)):
                    dyn_state.dofs.f_ang.grad[i_d, i_b][k] = 0.0
                    dyn_state.dofs.f_vel.grad[i_d, i_b][k] = 0.0
                dp, dI, dm, dv, da = _inertial_mul_grad(
                    crb_pos,
                    crb_I,
                    crb_m,
                    dyn_state.dofs.cdof_vel[i_d, i_b],
                    dyn_state.dofs.cdof_ang[i_d, i_b],
                    g_fa,
                    g_fv,
                )
                g_pos = g_pos + dp
                g_I = g_I + dI
                g_m = g_m + dm
                dyn_state.dofs.cdof_vel.grad[i_d, i_b] = dyn_state.dofs.cdof_vel.grad[i_d, i_b] + dv
                dyn_state.dofs.cdof_ang.grad[i_d, i_b] = dyn_state.dofs.cdof_ang.grad[i_d, i_b] + da
            dyn_state.links.crb_pos.grad[i_l, i_b] = dyn_state.links.crb_pos.grad[i_l, i_b] + g_pos
            dyn_state.links.crb_inertial.grad[i_l, i_b] = dyn_state.links.crb_inertial.grad[i_l, i_b] + g_I
            dyn_state.links.crb_mass.grad[i_l, i_b] = dyn_state.links.crb_mass.grad[i_l, i_b] + g_m

    # 4. Reverse func_crb_fold (root-to-leaf per root, atomic-free)
    qd.loop_config(name="manual_fd_bw_crb_fold", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_r, i_b in qd.ndrange(
        rigid_info.roots_link_idx.shape[0], dyn_state.links.pos.shape[1], axes=qd.static(eoa(dyn_state.links.pos))
    ):
        i_rl = rigid_info.roots_link_idx[i_r]
        is_awake = func_is_awake_link(i_rl, i_b, dyn_state, rigid_config)
        if func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config):
            i_l_end = rigid_info.links_root_end[i_rl]
            for i_l in range(i_rl, i_l_end):
                I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                i_pl = dyn_info.links.parent_idx[I_l]
                if dyn_info.links.root_idx[I_l] == i_rl and i_pl != -1:
                    dyn_state.links.crb_inertial.grad[i_l, i_b] = (
                        dyn_state.links.crb_inertial.grad[i_l, i_b] + dyn_state.links.crb_inertial.grad[i_pl, i_b]
                    )
                    dyn_state.links.crb_mass.grad[i_l, i_b] = (
                        dyn_state.links.crb_mass.grad[i_l, i_b] + dyn_state.links.crb_mass.grad[i_pl, i_b]
                    )
                    dyn_state.links.crb_pos.grad[i_l, i_b] = (
                        dyn_state.links.crb_pos.grad[i_l, i_b] + dyn_state.links.crb_pos.grad[i_pl, i_b]
                    )
                    dyn_state.links.crb_quat.grad[i_l, i_b] = (
                        dyn_state.links.crb_quat.grad[i_l, i_b] + dyn_state.links.crb_quat.grad[i_pl, i_b]
                    )
                    dyn_state.links.cfrc_vel.grad[i_l, i_b] = (
                        dyn_state.links.cfrc_vel.grad[i_l, i_b] + dyn_state.links.cfrc_vel.grad[i_pl, i_b]
                    )
                    dyn_state.links.cfrc_ang.grad[i_l, i_b] = (
                        dyn_state.links.cfrc_ang.grad[i_l, i_b] + dyn_state.links.cfrc_ang.grad[i_pl, i_b]
                    )

    # 5. Reverse func_crb_initialize + func_link_force_initialize (per link, atomic-free)
    qd.loop_config(name="manual_fd_bw_crb_init", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.links.pos))):
        is_awake = func_is_awake_link(i_l, i_b, dyn_state, rigid_config)
        if func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config):
            # Reverse crb_* = cinr_*
            g_cinr_I = dyn_state.links.crb_inertial.grad[i_l, i_b]
            g_cinr_p = dyn_state.links.crb_pos.grad[i_l, i_b]
            g_cinr_q = dyn_state.links.crb_quat.grad[i_l, i_b]
            g_cinr_m = dyn_state.links.crb_mass.grad[i_l, i_b]
            for r in qd.static(range(3)):
                for c in qd.static(range(3)):
                    dyn_state.links.crb_inertial.grad[i_l, i_b][r, c] = 0.0
                dyn_state.links.crb_pos.grad[i_l, i_b][r] = 0.0
            for k in qd.static(range(4)):
                dyn_state.links.crb_quat.grad[i_l, i_b][k] = 0.0
            dyn_state.links.crb_mass.grad[i_l, i_b] = 0.0

            # Reverse link_force_initialize
            g_cv = dyn_state.links.cfrc_vel.grad[i_l, i_b]
            g_ca = dyn_state.links.cfrc_ang.grad[i_l, i_b]
            for k in qd.static(range(3)):
                dyn_state.links.cfrc_vel.grad[i_l, i_b][k] = 0.0
                dyn_state.links.cfrc_ang.grad[i_l, i_b][k] = 0.0
            dyn_state.links.cfrc_input_vel.grad[i_l, i_b] = dyn_state.links.cfrc_input_vel.grad[i_l, i_b] + g_cv
            dyn_state.links.cfrc_input_ang.grad[i_l, i_b] = dyn_state.links.cfrc_input_ang.grad[i_l, i_b] + g_ca
            dyn_state.links.cfrc_external_vel.grad[i_l, i_b] = dyn_state.links.cfrc_external_vel.grad[i_l, i_b] + g_cv
            dyn_state.links.cfrc_external_ang.grad[i_l, i_b] = dyn_state.links.cfrc_external_ang.grad[i_l, i_b] + g_ca

            cinr_p = dyn_state.links.cinr_pos[i_l, i_b]
            cinr_I = dyn_state.links.cinr_inertial[i_l, i_b]
            cinr_m = dyn_state.links.cinr_mass[i_l, i_b]
            cd_vel = dyn_state.links.cd_vel[i_l, i_b]
            cd_ang = dyn_state.links.cd_ang[i_l, i_b]
            cdd_vel = dyn_state.links.cdd_vel[i_l, i_b]
            cdd_ang = dyn_state.links.cdd_ang[i_l, i_b]

            f2_ang, f2_vel = gu.inertial_mul(cinr_p, cinr_I, cinr_m, cd_vel, cd_ang)
            g_cd_ang, g_cd_vel, g_f2_ang, g_f2_vel = _motion_cross_force_grad(
                cd_ang, cd_vel, f2_ang, f2_vel, g_ca, g_cv
            )

            dp2, dI2, dm2, dv2, da2 = _inertial_mul_grad(cinr_p, cinr_I, cinr_m, cd_vel, cd_ang, g_f2_ang, g_f2_vel)
            dp1, dI1, dm1, dv1, da1 = _inertial_mul_grad(cinr_p, cinr_I, cinr_m, cdd_vel, cdd_ang, g_ca, g_cv)

            dyn_state.links.cinr_inertial.grad[i_l, i_b] = (
                dyn_state.links.cinr_inertial.grad[i_l, i_b] + g_cinr_I + dI1 + dI2
            )
            dyn_state.links.cinr_pos.grad[i_l, i_b] = dyn_state.links.cinr_pos.grad[i_l, i_b] + g_cinr_p + dp1 + dp2
            dyn_state.links.cinr_quat.grad[i_l, i_b] = dyn_state.links.cinr_quat.grad[i_l, i_b] + g_cinr_q
            dyn_state.links.cinr_mass.grad[i_l, i_b] = dyn_state.links.cinr_mass.grad[i_l, i_b] + g_cinr_m + dm1 + dm2
            dyn_state.links.cd_vel.grad[i_l, i_b] = dyn_state.links.cd_vel.grad[i_l, i_b] + g_cd_vel + dv2
            dyn_state.links.cd_ang.grad[i_l, i_b] = dyn_state.links.cd_ang.grad[i_l, i_b] + g_cd_ang + da2
            dyn_state.links.cdd_vel.grad[i_l, i_b] = dyn_state.links.cdd_vel.grad[i_l, i_b] + dv1
            dyn_state.links.cdd_ang.grad[i_l, i_b] = dyn_state.links.cdd_ang.grad[i_l, i_b] + da1

    # 6. Reverse func_update_acc(update_cacc=False) (leaf-to-root per root, atomic-free)
    qd.loop_config(name="manual_fd_bw_acc", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_r, i_b in qd.ndrange(
        rigid_info.roots_link_idx.shape[0],
        dyn_state.dofs.ctrl_mode.shape[1],
        axes=qd.static(eoa(dyn_state.dofs.ctrl_mode)),
    ):
        i_rl = rigid_info.roots_link_idx[i_r]
        i_l_end = rigid_info.links_root_end[i_rl]
        for i_l_ in range(i_l_end - i_rl):
            i_l = i_l_end - 1 - i_l_
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            if dyn_info.links.root_idx[I_l] == i_rl and func_is_awake_link(i_l, i_b, dyn_state, rigid_config):
                g_v = dyn_state.links.cdd_vel.grad[i_l, i_b]
                g_a = dyn_state.links.cdd_ang.grad[i_l, i_b]
                for k in qd.static(range(3)):
                    dyn_state.links.cdd_vel.grad[i_l, i_b][k] = 0.0
                    dyn_state.links.cdd_ang.grad[i_l, i_b][k] = 0.0
                for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
                    dof_vel = dyn_state.dofs.vel[i_d, i_b]
                    dyn_state.dofs.cdofd_vel.grad[i_d, i_b] = dyn_state.dofs.cdofd_vel.grad[i_d, i_b] + g_v * dof_vel
                    dyn_state.dofs.cdofd_ang.grad[i_d, i_b] = dyn_state.dofs.cdofd_ang.grad[i_d, i_b] + g_a * dof_vel
                    dyn_state.dofs.vel.grad[i_d, i_b] = (
                        dyn_state.dofs.vel.grad[i_d, i_b]
                        + dyn_state.dofs.cdofd_vel[i_d, i_b].dot(g_v)
                        + dyn_state.dofs.cdofd_ang[i_d, i_b].dot(g_a)
                    )
                i_pl = dyn_info.links.parent_idx[I_l]
                if i_pl != -1 and dyn_info.links.root_idx[I_l] != i_l:
                    dyn_state.links.cdd_vel.grad[i_pl, i_b] = dyn_state.links.cdd_vel.grad[i_pl, i_b] + g_v
                    dyn_state.links.cdd_ang.grad[i_pl, i_b] = dyn_state.links.cdd_ang.grad[i_pl, i_b] + g_a

    # 7a. Reverse stiffness (reads qf_passive.grad) and actuation (consumes qf_applied.grad & damping_implicit.grad),
    # per link, atomic-free.
    qd.loop_config(name="manual_fd_bw_torque", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.dofs.qf_applied))):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        if dyn_info.links.n_dofs[I_l] > 0:
            EPS = rigid_info.EPS[None]
            is_awake = func_is_awake_link(i_l, i_b, dyn_state, rigid_config)
            for i_j in range(dyn_info.links.joint_start[I_l], dyn_info.links.joint_end[I_l]):
                I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
                joint_type = dyn_info.joints.type[I_j]
                i_d_start = dyn_info.joints.dof_start[I_j]
                i_d_end = dyn_info.joints.dof_end[I_j]
                has_rotation = joint_type == gs.JOINT_TYPE.FREE or joint_type == gs.JOINT_TYPE.SPHERICAL
                i_d_rot_start = i_d_end - 3
                n_dofs_group = 3 if has_rotation else 1

                # Reverse stiffness contribution to qf_passive (awake links only)
                if is_awake:
                    if joint_type == gs.JOINT_TYPE.SPHERICAL:
                        g_torque = qd.Vector(
                            [dyn_state.dofs.qf_passive.grad[i_d_start + i, i_b] for i in range(3)], dt=gs.qd_float
                        )
                        if g_torque.norm_sqr() > 0.0:
                            i_q_start = dyn_info.joints.q_start[I_j]
                            quat = qd.Vector([rigid_info.qpos[i_q_start + i, i_b] for i in range(4)], dt=gs.qd_float)
                            quat0 = qd.Vector([rigid_info.qpos0[i_q_start + i, i_b] for i in range(4)], dt=gs.qd_float)
                            inv_quat0 = gu.qd_inv_quat(quat0)
                            q_rel = gu.qd_quat_mul(inv_quat0, quat)
                            rotvec = gu.qd_quat_to_rotvec(q_rel)
                            stiff = qd.Vector.zero(gs.qd_float, 3)
                            sr = qd.Vector.zero(gs.qd_float, 3)
                            for i in qd.static(range(3)):
                                I_d = [i_d_start + i, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d_start + i
                                stiff[i] = dyn_info.dofs.stiffness[I_d]
                                sr[i] = stiff[i] * rotvec[i]

                            g_sr = -g_torque
                            g_rotvec = qd.Vector.zero(gs.qd_float, 3)
                            if qd.static(not rigid_config.enable_mujoco_compatibility):
                                c, dc_dx = _spherical_spring_c_and_deriv(rotvec.norm_sqr())
                                r_x_sr = rotvec.cross(sr)
                                r_x_r_x_sr = rotvec.cross(r_x_sr)
                                g_c = g_torque.dot(r_x_r_x_sr)
                                g_rotvec = g_rotvec + (2.0 * g_c * dc_dx) * rotvec
                                g_b = c * g_torque
                                g_rotvec = g_rotvec + r_x_sr.cross(g_b)
                                g_a = 0.5 * g_torque + g_b.cross(rotvec)
                                g_rotvec = g_rotvec + sr.cross(g_a)
                                g_sr = g_sr + g_a.cross(rotvec)

                            for i in qd.static(range(3)):
                                g_rotvec[i] = g_rotvec[i] + stiff[i] * g_sr[i]
                            g_q_rel = _quat_to_rotvec_grad(q_rel, g_rotvec)
                            g_quat = gu.qd_quat_mul_grad_rhs(inv_quat0, quat, g_q_rel)
                            for i in qd.static(range(4)):
                                rigid_info.qpos.grad[i_q_start + i, i_b] = (
                                    rigid_info.qpos.grad[i_q_start + i, i_b] + g_quat[i]
                                )
                    elif joint_type == gs.JOINT_TYPE.REVOLUTE or joint_type == gs.JOINT_TYPE.PRISMATIC:
                        g_pass = dyn_state.dofs.qf_passive.grad[i_d_start, i_b]
                        if g_pass != 0.0:
                            I_d = [i_d_start, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d_start
                            dyn_state.dofs.pos.grad[i_d_start, i_b] = (
                                dyn_state.dofs.pos.grad[i_d_start, i_b] - dyn_info.dofs.stiffness[I_d] * g_pass
                            )

                # Reverse FREE / SPHERICAL angular POSITION control (overwrites qf_applied & damping_implicit
                # on position-controlled rotation dofs in forward)
                has_rot_pos = has_rotation and (
                    dyn_state.dofs.ctrl_mode[i_d_rot_start, i_b] == gs.CTRL_MODE.POSITION
                    or dyn_state.dofs.ctrl_mode[i_d_rot_start + 1, i_b] == gs.CTRL_MODE.POSITION
                    or dyn_state.dofs.ctrl_mode[i_d_rot_start + 2, i_b] == gs.CTRL_MODE.POSITION
                )
                if has_rot_pos:
                    xyz = qd.Vector([dyn_state.dofs.pos[i_d_rot_start + i, i_b] for i in range(3)], dt=gs.qd_float)
                    ctrl_xyz = xyz
                    for i in qd.static(range(3)):
                        if dyn_state.dofs.ctrl_mode[i_d_rot_start + i, i_b] == gs.CTRL_MODE.POSITION:
                            ctrl_xyz[i] = dyn_state.dofs.ctrl_pos[i_d_rot_start + i, i_b]
                    quat = gu.qd_xyz_to_quat(xyz)
                    ctrl_quat = gu.qd_xyz_to_quat(ctrl_xyz)
                    inv_quat = gu.qd_inv_quat(quat)
                    q_raw = gu.qd_quat_mul(inv_quat, ctrl_quat)
                    quat_delta = q_raw.normalized()
                    rotvec = gu.qd_quat_to_rotvec(quat_delta)

                    g_rotvec = qd.Vector.zero(gs.qd_float, 3)
                    for i in qd.static(range(3)):
                        i_d = i_d_rot_start + i
                        if dyn_state.dofs.ctrl_mode[i_d, i_b] == gs.CTRL_MODE.POSITION:
                            I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
                            gain = dyn_info.dofs.act_gain[I_d]
                            b0 = dyn_info.dofs.act_bias[I_d][0]
                            b1 = dyn_info.dofs.act_bias[I_d][1]
                            b2 = dyn_info.dofs.act_bias[I_d][2]
                            kv = -b2
                            force = (
                                gain * rotvec[i]
                                + b0
                                + (gain + b1) * dyn_state.dofs.pos[i_d, i_b]
                                + kv * (dyn_state.dofs.ctrl_vel[i_d, i_b] - dyn_state.dofs.vel[i_d, i_b])
                            )
                            g_force = _func_apply_drive_bw(
                                i_d, i_b, n_dofs_group, force, kv, dyn_state, dyn_info, rigid_info, rigid_config
                            )
                            if g_force != 0.0:
                                g_rotvec[i] = gain * g_force
                                dyn_state.dofs.pos.grad[i_d, i_b] = (
                                    dyn_state.dofs.pos.grad[i_d, i_b] + (gain + b1) * g_force
                                )
                                dyn_state.dofs.vel.grad[i_d, i_b] = dyn_state.dofs.vel.grad[i_d, i_b] - kv * g_force
                                dyn_state.dofs.ctrl_vel.grad[i_d, i_b] = (
                                    dyn_state.dofs.ctrl_vel.grad[i_d, i_b] + kv * g_force
                                )
                    if g_rotvec.norm_sqr() > 0.0:
                        g_qd = _quat_to_rotvec_grad(quat_delta, g_rotvec)
                        g_q_raw = gu.qd_normalize_grad(q_raw, g_qd, EPS)
                        g_inv_q = gu.qd_quat_mul_grad_lhs(inv_quat, ctrl_quat, g_q_raw)
                        g_ctrl_q = gu.qd_quat_mul_grad_rhs(inv_quat, ctrl_quat, g_q_raw)
                        g_q = qd.Vector([g_inv_q[0], -g_inv_q[1], -g_inv_q[2], -g_inv_q[3]], dt=gs.qd_float)
                        g_xyz = _xyz_to_quat_grad(xyz, g_q)
                        g_ctrl_xyz = _xyz_to_quat_grad(ctrl_xyz, g_ctrl_q)
                        for i in qd.static(range(3)):
                            i_d = i_d_rot_start + i
                            dyn_state.dofs.pos.grad[i_d, i_b] = dyn_state.dofs.pos.grad[i_d, i_b] + g_xyz[i]
                            if dyn_state.dofs.ctrl_mode[i_d, i_b] == gs.CTRL_MODE.POSITION:
                                dyn_state.dofs.ctrl_pos.grad[i_d, i_b] = (
                                    dyn_state.dofs.ctrl_pos.grad[i_d, i_b] + g_ctrl_xyz[i]
                                )
                            else:
                                dyn_state.dofs.pos.grad[i_d, i_b] = dyn_state.dofs.pos.grad[i_d, i_b] + g_ctrl_xyz[i]

                for i_d in range(i_d_start, i_d_end):
                    mode = dyn_state.dofs.ctrl_mode[i_d, i_b]
                    if not (has_rotation and i_d >= i_d_rot_start and mode == gs.CTRL_MODE.POSITION):
                        I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
                        kv = -dyn_info.dofs.act_bias[I_d][2]
                        force = gs.qd_float(0.0)
                        if mode == gs.CTRL_MODE.FORCE:
                            force = dyn_state.dofs.ctrl_force[i_d, i_b]
                            kv = 0.0
                        elif mode == gs.CTRL_MODE.VELOCITY:
                            force = kv * (dyn_state.dofs.ctrl_vel[i_d, i_b] - dyn_state.dofs.vel[i_d, i_b])
                        elif mode == gs.CTRL_MODE.POSITION:
                            gain = dyn_info.dofs.act_gain[I_d]
                            b0 = dyn_info.dofs.act_bias[I_d][0]
                            b1 = dyn_info.dofs.act_bias[I_d][1]
                            force = (
                                gain * (dyn_state.dofs.ctrl_pos[i_d, i_b] - dyn_state.dofs.pos[i_d, i_b])
                                + b0
                                + (gain + b1) * dyn_state.dofs.pos[i_d, i_b]
                                + kv * (dyn_state.dofs.ctrl_vel[i_d, i_b] - dyn_state.dofs.vel[i_d, i_b])
                            )
                        g_force = _func_apply_drive_bw(
                            i_d, i_b, n_dofs_group, force, kv, dyn_state, dyn_info, rigid_info, rigid_config
                        )
                        if g_force != 0.0:
                            if mode == gs.CTRL_MODE.FORCE:
                                dyn_state.dofs.ctrl_force.grad[i_d, i_b] = (
                                    dyn_state.dofs.ctrl_force.grad[i_d, i_b] + g_force
                                )
                            elif mode == gs.CTRL_MODE.VELOCITY:
                                dyn_state.dofs.ctrl_vel.grad[i_d, i_b] = (
                                    dyn_state.dofs.ctrl_vel.grad[i_d, i_b] + kv * g_force
                                )
                                dyn_state.dofs.vel.grad[i_d, i_b] = dyn_state.dofs.vel.grad[i_d, i_b] - kv * g_force
                            elif mode == gs.CTRL_MODE.POSITION:
                                gain = dyn_info.dofs.act_gain[I_d]
                                b1 = dyn_info.dofs.act_bias[I_d][1]
                                dyn_state.dofs.ctrl_pos.grad[i_d, i_b] = (
                                    dyn_state.dofs.ctrl_pos.grad[i_d, i_b] + gain * g_force
                                )
                                dyn_state.dofs.pos.grad[i_d, i_b] = dyn_state.dofs.pos.grad[i_d, i_b] + b1 * g_force
                                dyn_state.dofs.vel.grad[i_d, i_b] = dyn_state.dofs.vel.grad[i_d, i_b] - kv * g_force
                                dyn_state.dofs.ctrl_vel.grad[i_d, i_b] = (
                                    dyn_state.dofs.ctrl_vel.grad[i_d, i_b] + kv * g_force
                                )

    # 7b. Reverse passive damping and consume qf_passive.grad (per dof, atomic-free)
    qd.loop_config(
        name="manual_fd_bw_passive_damping", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    )
    for i_d, i_b in qd.ndrange(*dyn_state.dofs.ctrl_mode.shape, axes=qd.static(eoa(dyn_state.dofs.qf_passive))):
        is_awake = True
        if qd.static(rigid_config.use_hibernation):
            is_awake = not dyn_state.dofs.is_hibernated[i_d, i_b]
        if is_awake:
            g_pass = dyn_state.dofs.qf_passive.grad[i_d, i_b]
            dyn_state.dofs.qf_passive.grad[i_d, i_b] = 0.0
            if g_pass != 0.0:
                I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
                dyn_state.dofs.vel.grad[i_d, i_b] = (
                    dyn_state.dofs.vel.grad[i_d, i_b] - dyn_info.dofs.damping[I_d] * g_pass
                )


@qd.kernel(fastcache=True)
def kernel_manual_copy_next_to_state_clear_coupling_bw(
    dyn_state: DynState, rigid_info: RigidInfo, rigid_config: qd.template(), errno: qd.Tensor
):
    """Atomic-free manual reverse of kernel_copy_next_to_state_clear_coupling.

    Reverses func_clear_external_wrench (zeroing cfrc_external_{ang,vel}.grad) and func_copy_next_to_state
    (propagating vel.grad -> vel_next.grad and qpos.grad -> qpos_next.grad when INVALID_ACC_NAN is unset, then zeroing
    vel.grad and qpos.grad).
    """
    qd.loop_config(
        name="manual_clear_coupling_bw", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    )
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.links.cfrc_external_ang))):
        for k in qd.static(range(3)):
            dyn_state.links.cfrc_external_ang.grad[i_l, i_b][k] = 0.0
            dyn_state.links.cfrc_external_vel.grad[i_l, i_b][k] = 0.0

    qd.loop_config(name="manual_copy_next_bw", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_dq, i_b in qd.ndrange(
        qd.max(dyn_state.dofs.vel.shape[0], rigid_info.qpos.shape[0]),
        errno.shape[0],
        axes=qd.static(eoa(dyn_state.dofs.vel)),
    ):
        if (errno[i_b] & RIGID_ERROR_CODE.INVALID_ACC_NAN) == 0:
            if i_dq < dyn_state.dofs.vel.shape[0]:
                dyn_state.dofs.vel_next.grad[i_dq, i_b] = (
                    dyn_state.dofs.vel_next.grad[i_dq, i_b] + dyn_state.dofs.vel.grad[i_dq, i_b]
                )
                dyn_state.dofs.vel.grad[i_dq, i_b] = 0.0
            if i_dq < rigid_info.qpos.shape[0]:
                rigid_info.qpos_next.grad[i_dq, i_b] = (
                    rigid_info.qpos_next.grad[i_dq, i_b] + rigid_info.qpos.grad[i_dq, i_b]
                )
                rigid_info.qpos.grad[i_dq, i_b] = 0.0


@qd.kernel(fastcache=True)
def kernel_manual_integrate_bw(
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_midpoint_eligible_fn: qd.template(),
    is_midpoint_aligned_fn: qd.template(),
):
    """Atomic-free manual reverse of the velocity and position integration stages of func_integrate.

    Reverses qpos_next per joint (accumulating into qpos.grad, vel_next.grad, and vel.grad for midpoint-integrated
    free links, then consuming qpos_next.grad) and then reverses vel_next = vel + acc * dt (accumulating into vel.grad
    and acc.grad, then consuming vel_next.grad). Each joint owns disjoint qpos and dof slices, so zero atomics are
    needed.
    """
    dt = rigid_info.substep_dt[None]
    EPS = rigid_info.EPS[None]

    qd.loop_config(
        name="manual_integrate_qpos_bw", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    )
    for i_j, i_b in qd.ndrange(
        dyn_info.joints.type.shape[0], dyn_state.links.pos.shape[1], axes=qd.static(eoa(rigid_info.qpos_next))
    ):
        I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
        i_l = dyn_info.joints.link_idx[I_j]
        joint_type = dyn_info.joints.type[I_j]
        is_awake = joint_type != gs.JOINT_TYPE.FIXED
        if qd.static(rigid_config.use_hibernation):
            is_awake = is_awake and not dyn_state.links.is_hibernated[i_l, i_b]
        if is_awake:
            i_q_start = dyn_info.joints.q_start[I_j]
            i_d_start = dyn_info.joints.dof_start[I_j]

            is_midpoint_ang = False
            is_midpoint_vel = False
            if qd.static(rigid_config.has_midpoint_free_links):
                if joint_type == gs.JOINT_TYPE.FREE:
                    if is_midpoint_eligible_fn(i_l, i_b, dyn_state, dyn_info, rigid_info, rigid_config):
                        is_midpoint_ang = True
                        is_midpoint_vel = not is_midpoint_aligned_fn(i_l, i_b, dyn_info, rigid_info, rigid_config)

            if joint_type == gs.JOINT_TYPE.FREE:
                for i in qd.static(range(3)):
                    g_p = rigid_info.qpos_next.grad[i_q_start + i, i_b]
                    rigid_info.qpos_next.grad[i_q_start + i, i_b] = 0.0
                    rigid_info.qpos.grad[i_q_start + i, i_b] = rigid_info.qpos.grad[i_q_start + i, i_b] + g_p
                    if is_midpoint_vel:
                        half_g_dt = 0.5 * g_p * dt
                        dyn_state.dofs.vel_next.grad[i_d_start + i, i_b] = (
                            dyn_state.dofs.vel_next.grad[i_d_start + i, i_b] + half_g_dt
                        )
                        dyn_state.dofs.vel.grad[i_d_start + i, i_b] = (
                            dyn_state.dofs.vel.grad[i_d_start + i, i_b] + half_g_dt
                        )
                    else:
                        dyn_state.dofs.vel_next.grad[i_d_start + i, i_b] = (
                            dyn_state.dofs.vel_next.grad[i_d_start + i, i_b] + g_p * dt
                        )

            if joint_type == gs.JOINT_TYPE.SPHERICAL or joint_type == gs.JOINT_TYPE.FREE:
                rot_offset = 3 if joint_type == gs.JOINT_TYPE.FREE else 0
                quat_next_grad = qd.Vector(
                    [
                        rigid_info.qpos_next.grad[i_q_start + rot_offset + 0, i_b],
                        rigid_info.qpos_next.grad[i_q_start + rot_offset + 1, i_b],
                        rigid_info.qpos_next.grad[i_q_start + rot_offset + 2, i_b],
                        rigid_info.qpos_next.grad[i_q_start + rot_offset + 3, i_b],
                    ],
                    dt=gs.qd_float,
                )
                for i in qd.static(range(4)):
                    rigid_info.qpos_next.grad[i_q_start + rot_offset + i, i_b] = 0.0
                if quat_next_grad.norm_sqr() > 0.0:
                    quat = qd.Vector(
                        [
                            rigid_info.qpos[i_q_start + rot_offset + 0, i_b],
                            rigid_info.qpos[i_q_start + rot_offset + 1, i_b],
                            rigid_info.qpos[i_q_start + rot_offset + 2, i_b],
                            rigid_info.qpos[i_q_start + rot_offset + 3, i_b],
                        ],
                        dt=gs.qd_float,
                    )
                    ang = qd.Vector(
                        [
                            dyn_state.dofs.vel_next[i_d_start + rot_offset + 0, i_b],
                            dyn_state.dofs.vel_next[i_d_start + rot_offset + 1, i_b],
                            dyn_state.dofs.vel_next[i_d_start + rot_offset + 2, i_b],
                        ],
                        dt=gs.qd_float,
                    )
                    if is_midpoint_ang:
                        for i in qd.static(range(3)):
                            ang[i] = 0.5 * (ang[i] + dyn_state.dofs.vel[i_d_start + rot_offset + i, i_b])
                    rotvec = ang * dt
                    dquat = gu.qd_rotvec_to_quat(rotvec)
                    q_raw = gu.qd_quat_mul(quat, dquat)
                    q_raw_grad = gu.qd_normalize_grad(q_raw, quat_next_grad, EPS)
                    quat_grad = gu.qd_quat_mul_grad_lhs(quat, dquat, q_raw_grad)
                    dquat_grad = gu.qd_quat_mul_grad_rhs(quat, dquat, q_raw_grad)
                    ang_grad = gu.qd_rotvec_to_quat_grad_rotvec(rotvec, dquat_grad) * dt
                    for i in qd.static(range(4)):
                        rigid_info.qpos.grad[i_q_start + rot_offset + i, i_b] = (
                            rigid_info.qpos.grad[i_q_start + rot_offset + i, i_b] + quat_grad[i]
                        )
                    if is_midpoint_ang:
                        for i in qd.static(range(3)):
                            half_g = 0.5 * ang_grad[i]
                            dyn_state.dofs.vel_next.grad[i_d_start + rot_offset + i, i_b] = (
                                dyn_state.dofs.vel_next.grad[i_d_start + rot_offset + i, i_b] + half_g
                            )
                            dyn_state.dofs.vel.grad[i_d_start + rot_offset + i, i_b] = (
                                dyn_state.dofs.vel.grad[i_d_start + rot_offset + i, i_b] + half_g
                            )
                    else:
                        for i in qd.static(range(3)):
                            dyn_state.dofs.vel_next.grad[i_d_start + rot_offset + i, i_b] = (
                                dyn_state.dofs.vel_next.grad[i_d_start + rot_offset + i, i_b] + ang_grad[i]
                            )
            else:
                g_q = rigid_info.qpos_next.grad[i_q_start, i_b]
                rigid_info.qpos_next.grad[i_q_start, i_b] = 0.0
                rigid_info.qpos.grad[i_q_start, i_b] = rigid_info.qpos.grad[i_q_start, i_b] + g_q
                dyn_state.dofs.vel_next.grad[i_d_start, i_b] = dyn_state.dofs.vel_next.grad[i_d_start, i_b] + g_q * dt

    qd.loop_config(name="manual_integrate_vel_bw", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_d, i_b in qd.ndrange(*dyn_state.dofs.ctrl_mode.shape, axes=qd.static(eoa(dyn_state.dofs.vel_next))):
        is_awake = True
        if qd.static(rigid_config.use_hibernation):
            is_awake = not dyn_state.dofs.is_hibernated[i_d, i_b]
        if is_awake:
            g_vn = dyn_state.dofs.vel_next.grad[i_d, i_b]
            dyn_state.dofs.vel_next.grad[i_d, i_b] = 0.0
            dyn_state.dofs.vel.grad[i_d, i_b] = dyn_state.dofs.vel.grad[i_d, i_b] + g_vn
            dyn_state.dofs.acc.grad[i_d, i_b] = dyn_state.dofs.acc.grad[i_d, i_b] + g_vn * dt


@qd.kernel(fastcache=True)
def kernel_manual_update_acc_bw(
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Atomic-free manual reverse of `kernel_update_acc` (`func_update_acc_by_root(..., update_cacc=True)`).

    Walks each kinematic tree leaf-to-root (one thread per `(i_r, i_b)`) so parent accumulations require zero atomics.
    Skips per-link adjoint work immediately when `acc_lin.grad` and `cacc_ang.grad` are both zero.
    """
    qd.loop_config(name="manual_update_acc_bw", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_r, i_b in qd.ndrange(
        rigid_info.roots_link_idx.shape[0],
        dyn_state.dofs.ctrl_mode.shape[1],
        axes=qd.static(eoa(dyn_state.dofs.ctrl_mode)),
    ):
        i_rl = rigid_info.roots_link_idx[i_r]
        i_l_end = rigid_info.links_root_end[i_rl]
        for i_l_ in range(i_l_end - i_rl):
            i_l = i_l_end - 1 - i_l_
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            if dyn_info.links.root_idx[I_l] == i_rl and func_is_awake_link(i_l, i_b, dyn_state, rigid_config):
                if qd.static(dyn_state.links.acc_quat is not None):
                    g_aq = dyn_state.links.acc_quat.grad[i_l, i_b]
                    g_aca = dyn_state.links.acc_cd_ang.grad[i_l, i_b]
                    for k in qd.static(range(4)):
                        dyn_state.links.acc_quat.grad[i_l, i_b][k] = 0.0
                    for k in qd.static(range(3)):
                        dyn_state.links.acc_cd_ang.grad[i_l, i_b][k] = 0.0
                    dyn_state.links.quat.grad[i_l, i_b] = dyn_state.links.quat.grad[i_l, i_b] + g_aq
                    dyn_state.links.cd_ang.grad[i_l, i_b] = dyn_state.links.cd_ang.grad[i_l, i_b] + g_aca

                g_acc_lin = dyn_state.links.acc_lin.grad[i_l, i_b]
                g_cacc_ang = dyn_state.links.cacc_ang.grad[i_l, i_b]
                has_grad = (
                    g_acc_lin[0] != 0.0
                    or g_acc_lin[1] != 0.0
                    or g_acc_lin[2] != 0.0
                    or g_cacc_ang[0] != 0.0
                    or g_cacc_ang[1] != 0.0
                    or g_cacc_ang[2] != 0.0
                )
                if has_grad:
                    for k in qd.static(range(3)):
                        dyn_state.links.acc_lin.grad[i_l, i_b][k] = 0.0
                        dyn_state.links.cacc_ang.grad[i_l, i_b][k] = 0.0

                    cpos = dyn_state.links.pos[i_l, i_b] - dyn_state.links.root_COM[i_l, i_b]
                    ang = dyn_state.links.cd_ang[i_l, i_b]
                    vel = dyn_state.links.cd_vel[i_l, i_b] + ang.cross(cpos)
                    cacc_ang_val = dyn_state.links.cacc_ang[i_l, i_b]

                    g_cacc_vel = g_acc_lin
                    g_cacc_ang_tot = g_cacc_ang + cpos.cross(g_acc_lin)
                    g_cpos = g_acc_lin.cross(cacc_ang_val)
                    g_ang = vel.cross(g_acc_lin)
                    g_vel = g_acc_lin.cross(ang)

                    dyn_state.links.cd_vel.grad[i_l, i_b] = dyn_state.links.cd_vel.grad[i_l, i_b] + g_vel
                    g_ang = g_ang + cpos.cross(g_vel)
                    g_cpos = g_cpos + g_vel.cross(ang)
                    dyn_state.links.cd_ang.grad[i_l, i_b] = dyn_state.links.cd_ang.grad[i_l, i_b] + g_ang
                    dyn_state.links.pos.grad[i_l, i_b] = dyn_state.links.pos.grad[i_l, i_b] + g_cpos
                    dyn_state.links.root_COM.grad[i_l, i_b] = dyn_state.links.root_COM.grad[i_l, i_b] - g_cpos

                    for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
                        vel_d = dyn_state.dofs.vel[i_d, i_b]
                        acc_d = dyn_state.dofs.acc[i_d, i_b]
                        dyn_state.dofs.cdofd_vel.grad[i_d, i_b] = (
                            dyn_state.dofs.cdofd_vel.grad[i_d, i_b] + g_cacc_vel * vel_d
                        )
                        dyn_state.dofs.cdofd_ang.grad[i_d, i_b] = (
                            dyn_state.dofs.cdofd_ang.grad[i_d, i_b] + g_cacc_ang_tot * vel_d
                        )
                        dyn_state.dofs.vel.grad[i_d, i_b] = (
                            dyn_state.dofs.vel.grad[i_d, i_b]
                            + dyn_state.dofs.cdofd_vel[i_d, i_b].dot(g_cacc_vel)
                            + dyn_state.dofs.cdofd_ang[i_d, i_b].dot(g_cacc_ang_tot)
                        )
                        dyn_state.dofs.cdof_vel.grad[i_d, i_b] = (
                            dyn_state.dofs.cdof_vel.grad[i_d, i_b] + g_cacc_vel * acc_d
                        )
                        dyn_state.dofs.cdof_ang.grad[i_d, i_b] = (
                            dyn_state.dofs.cdof_ang.grad[i_d, i_b] + g_cacc_ang_tot * acc_d
                        )
                        dyn_state.dofs.acc.grad[i_d, i_b] = (
                            dyn_state.dofs.acc.grad[i_d, i_b]
                            + dyn_state.dofs.cdof_vel[i_d, i_b].dot(g_cacc_vel)
                            + dyn_state.dofs.cdof_ang[i_d, i_b].dot(g_cacc_ang_tot)
                        )

                    i_pl = dyn_info.links.parent_idx[I_l]
                    if i_pl != -1 and dyn_info.links.root_idx[I_l] != i_l:
                        cpos_p = dyn_state.links.pos[i_pl, i_b] - dyn_state.links.root_COM[i_pl, i_b]
                        cacc_ang_p = dyn_state.links.cacc_ang[i_pl, i_b]
                        ang_p = dyn_state.links.cd_ang[i_pl, i_b]
                        vel_p = dyn_state.links.cd_vel[i_pl, i_b] + ang_p.cross(cpos_p)

                        dyn_state.links.acc_lin.grad[i_pl, i_b] = dyn_state.links.acc_lin.grad[i_pl, i_b] + g_cacc_vel
                        dyn_state.links.cacc_ang.grad[i_pl, i_b] = (
                            dyn_state.links.cacc_ang.grad[i_pl, i_b] + g_cacc_ang_tot - cpos_p.cross(g_cacc_vel)
                        )
                        g_cpos_p = -g_cacc_vel.cross(cacc_ang_p)
                        g_ang_p = -vel_p.cross(g_cacc_vel)
                        g_vel_p = -g_cacc_vel.cross(ang_p)

                        dyn_state.links.cd_vel.grad[i_pl, i_b] = dyn_state.links.cd_vel.grad[i_pl, i_b] + g_vel_p
                        g_ang_p = g_ang_p + cpos_p.cross(g_vel_p)
                        g_cpos_p = g_cpos_p + g_vel_p.cross(ang_p)
                        dyn_state.links.cd_ang.grad[i_pl, i_b] = dyn_state.links.cd_ang.grad[i_pl, i_b] + g_ang_p
                        dyn_state.links.pos.grad[i_pl, i_b] = dyn_state.links.pos.grad[i_pl, i_b] + g_cpos_p
                        dyn_state.links.root_COM.grad[i_pl, i_b] = dyn_state.links.root_COM.grad[i_pl, i_b] - g_cpos_p
