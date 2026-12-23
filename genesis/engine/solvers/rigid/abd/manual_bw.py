"""Manual reverse-mode kernels for the rigid backward pass.

They hand-compute the Jacobian-transpose products of forward stages whose reverse Quadrants automatic differentiation
silently drops (forward kinematics, forward velocity) or cannot express (the mass solve, reversed via the implicit
function theorem). The chain-rule building blocks (quaternion product, quaternion transform, rotation-vector
conversion, motion cross product) live next to their forwards in genesis/utils/geom.py as the *_grad_* adjoint funcs.
"""

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from genesis.utils.data import eoa

from .misc import func_is_awake_link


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
        parent_quat_grad_from_pos = gu.qd_transform_by_quat_grad_quat(link_offset_pos, parent_quat, pos_grad)
        arm_base_quat_raw = gu.qd_quat_mul(parent_quat, link_offset_quat)
        arm_base_quat_raw_grad = gu.qd_normalize_grad(arm_base_quat_raw, quat_grad, rigid_info.EPS[None])
        parent_quat_grad_from_quat = gu.qd_quat_mul_grad_lhs(parent_quat, link_offset_quat, arm_base_quat_raw_grad)
        parent_quat_grad = parent_quat_grad_from_pos + parent_quat_grad_from_quat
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
    """Manual reverse of kernel_forward_kinematics_replay: link pos / quat grads back to qpos and parent-pose grads.

    Iterates the links of each kinematic root leaf to root, so a child's parent pos / quat grad write lands before the
    parent's own iteration consumes it, and within each link reverses the full joint chain. A link may carry several
    joints (e.g. a planar floating base = slide-x + slide-z + hinge-y on one link). The forward composes them in
    sequence and caches the per-joint intermediate pose in dyn_state.links.{pos,quat}_bw[i_l, k]: slot 0 is the parent
    pose composed with the link's fixed offset, slot k+1 the pose after joint k, slot n_joints the final link pose. The
    reverse seeds the grad on the final pose, reverses joint k for k = n_joints-1 .. 0 (each step consumes the grad on
    slot k+1 and emits qpos.grad for that joint plus the grad on slot k), then reverses the base composition into the
    parent's pose grad. Each joint also feeds dyn_state.joints.{xanchor,xaxis} downstream (forward velocity), so their
    accumulated grads are folded back through slot k as well.
    """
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


@qd.kernel(fastcache=True)
def kernel_manual_integrate_bw(
    dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Manual reverse of kernel_integrate for the standard (approximate_implicitfast, no standalone midpoint) path.

    Forward:
        vel_next[d] = vel[d] + acc[d] * dt
        qpos_next[q] = qpos[q] + vel_next[d] * dt                          (linear / 1-DOF joints)
        qpos_next[quat] = normalize(quat_mul(qpos[quat], rotvec_to_quat(ang * dt)))  (FREE / SPHERICAL)

    Reverses the qpos_next loop first (accumulating into qpos.grad and vel_next.grad and consuming qpos_next.grad),
    then reverses the vel_next loop (accumulating into vel.grad and acc.grad and consuming vel_next.grad).
    Zero atomics: each link owns disjoint qpos and dof ranges.
    """
    dt = rigid_info.substep_dt[None]
    EPS = rigid_info.EPS[None]

    qd.loop_config(
        name="manual_integrate_qpos_bw", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    )
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(rigid_info.qpos_next))):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        if dyn_info.links.n_dofs[I_l] > 0:
            i_d_start = dyn_info.links.dof_start[I_l]
            i_q_start = dyn_info.links.q_start[I_l]
            i_q_end = dyn_info.links.q_end[I_l]
            i_j = dyn_info.links.joint_start[I_l]
            I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
            joint_type = dyn_info.joints.type[I_j]

            if joint_type == gs.JOINT_TYPE.FREE:
                for i in qd.static(range(3)):
                    g_p = rigid_info.qpos_next.grad[i_q_start + i, i_b]
                    rigid_info.qpos.grad[i_q_start + i, i_b] = rigid_info.qpos.grad[i_q_start + i, i_b] + g_p
                    dyn_state.dofs.vel_next.grad[i_d_start + i, i_b] = (
                        dyn_state.dofs.vel_next.grad[i_d_start + i, i_b] + g_p * dt
                    )
                    rigid_info.qpos_next.grad[i_q_start + i, i_b] = 0.0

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
                if quat_next_grad.norm_sqr() != 0.0:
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
                    for i in qd.static(range(3)):
                        dyn_state.dofs.vel_next.grad[i_d_start + rot_offset + i, i_b] = (
                            dyn_state.dofs.vel_next.grad[i_d_start + rot_offset + i, i_b] + ang_grad[i]
                        )
                for i in qd.static(range(4)):
                    rigid_info.qpos_next.grad[i_q_start + rot_offset + i, i_b] = 0.0
            else:
                for i_q_ in range(i_q_end - i_q_start):
                    i_q = i_q_start + i_q_
                    if i_q < i_q_end:
                        g_q = rigid_info.qpos_next.grad[i_q, i_b]
                        rigid_info.qpos.grad[i_q, i_b] = rigid_info.qpos.grad[i_q, i_b] + g_q
                        dyn_state.dofs.vel_next.grad[i_d_start + i_q_, i_b] = (
                            dyn_state.dofs.vel_next.grad[i_d_start + i_q_, i_b] + g_q * dt
                        )
                        rigid_info.qpos_next.grad[i_q, i_b] = 0.0

    qd.loop_config(name="manual_integrate_vel_bw", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_d, i_b in qd.ndrange(*dyn_state.dofs.ctrl_mode.shape, axes=qd.static(eoa(dyn_state.dofs.vel_next))):
        g_vn = dyn_state.dofs.vel_next.grad[i_d, i_b]
        dyn_state.dofs.vel.grad[i_d, i_b] = dyn_state.dofs.vel.grad[i_d, i_b] + g_vn
        dyn_state.dofs.acc.grad[i_d, i_b] = dyn_state.dofs.acc.grad[i_d, i_b] + g_vn * dt
        dyn_state.dofs.vel_next.grad[i_d, i_b] = 0.0


@qd.kernel(fastcache=True)
def kernel_manual_update_geoms_bw(
    dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Manual reverse of func_update_geoms(..., force_update_all_geoms=True): geom pose grads back to link pose grads.

    Skips geoms carrying zero upstream gradient (typically all non-contacting geoms) and consumes geoms.{pos,quat}.grad
    for every placed geom, removing both the forward replay and Quadrants autodiff of kernel_update_geoms_replay.
    """
    EPS = rigid_info.EPS[None]
    qd.loop_config(name="manual_update_geoms_bw", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_g, i_b in qd.ndrange(*dyn_state.geoms.pos.shape, axes=qd.static(eoa(dyn_state.geoms.is_verts_updated))):
        i_l = dyn_info.geoms.link_idx[i_g]
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        i_e = dyn_info.links.entity_idx[I_l]
        is_placed = dyn_info.entities.geom_start[i_e] <= i_g < dyn_info.entities.geom_end[i_e]
        if is_placed and func_is_awake_link(i_l, i_b, dyn_state, rigid_config):
            g_pos_grad = dyn_state.geoms.pos.grad[i_g, i_b]
            g_quat_grad = dyn_state.geoms.quat.grad[i_g, i_b]
            if g_pos_grad.norm_sqr() != 0.0 or g_quat_grad.norm_sqr() != 0.0:
                l_quat = dyn_state.links.quat[i_l, i_b]
                l_quat_grad = gu.qd_transform_by_quat_grad_quat(dyn_info.geoms.pos[i_g], l_quat, g_pos_grad)
                if g_quat_grad.norm_sqr() != 0.0:
                    q_raw = gu.qd_quat_mul(l_quat, dyn_info.geoms.quat[i_g])
                    q_raw_grad = gu.qd_normalize_grad(q_raw, g_quat_grad, EPS)
                    l_quat_grad = l_quat_grad + gu.qd_quat_mul_grad_lhs(l_quat, dyn_info.geoms.quat[i_g], q_raw_grad)
                qd.atomic_add(dyn_state.links.pos.grad[i_l, i_b], g_pos_grad)
                qd.atomic_add(dyn_state.links.quat.grad[i_l, i_b], l_quat_grad)
                for i in qd.static(range(3)):
                    dyn_state.geoms.pos.grad[i_g, i_b][i] = 0.0
                for i in qd.static(range(4)):
                    dyn_state.geoms.quat.grad[i_g, i_b][i] = 0.0


@qd.kernel(fastcache=True)
def kernel_manual_COM_links_bw(
    dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Manual reverse of func_COM_links in three atomic-free sweeps.

    Sweep 1 (per link): reverses func_COM_link (cdof_{ang,vel}, cinr_*, inertial_pos, root_COM copy) and folds
    inertial_quat.grad directly into links.quat.grad, staging per-link root_COM.grad in root_COM_bw.grad[i_l] and
    inertial_pos_bw.grad in inertial_pos_bw.grad[i_l].
    Sweep 2 (per root): reduces root_COM_bw.grad across the root and distributes the root-COM gradient into each
    link's inertial_pos_bw.grad (zeroing root_COM_bw.grad).
    Sweep 3 (per link): folds inertial_pos_bw.grad back into links.{pos,quat}.grad and zeroes inertial_pos_bw.grad.
    """
    EPS = rigid_info.EPS[None]

    # Sweep 1: reverse func_COM_link and inertial_quat transform, one thread per (link, env), zero atomics
    qd.loop_config(name="manual_COM_links_bw_s1", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.links.pos))):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        i_rl = dyn_info.links.root_idx[I_l]
        if func_is_awake_link(i_rl, i_b, dyn_state, rigid_config):
            root_COM = dyn_state.links.root_COM[i_rl, i_b]
            g_root_COM = dyn_state.links.root_COM.grad[i_l, i_b]
            for i in qd.static(range(3)):
                dyn_state.links.root_COM.grad[i_l, i_b][i] = 0.0

            # Reverse per-joint cdof_{ang,vel}
            for i_j in range(dyn_info.links.joint_start[I_l], dyn_info.links.joint_end[I_l]):
                offset_pos = root_COM - dyn_state.joints.xanchor[i_j, i_b]
                I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
                joint_type = dyn_info.joints.type[I_j]
                i_d_start = dyn_info.joints.dof_start[I_j]

                if joint_type == gs.JOINT_TYPE.REVOLUTE:
                    g_ang = dyn_state.dofs.cdof_ang.grad[i_d_start, i_b]
                    g_vel = dyn_state.dofs.cdof_vel.grad[i_d_start, i_b]
                    xaxis = dyn_state.joints.xaxis[i_j, i_b]
                    g_xaxis = g_ang + offset_pos.cross(g_vel)
                    g_offset = g_vel.cross(xaxis)
                    dyn_state.joints.xaxis.grad[i_j, i_b] = dyn_state.joints.xaxis.grad[i_j, i_b] + g_xaxis
                    dyn_state.joints.xanchor.grad[i_j, i_b] = dyn_state.joints.xanchor.grad[i_j, i_b] - g_offset
                    g_root_COM = g_root_COM + g_offset
                    for i in qd.static(range(3)):
                        dyn_state.dofs.cdof_ang.grad[i_d_start, i_b][i] = 0.0
                        dyn_state.dofs.cdof_vel.grad[i_d_start, i_b][i] = 0.0
                elif joint_type == gs.JOINT_TYPE.PRISMATIC:
                    g_vel = dyn_state.dofs.cdof_vel.grad[i_d_start, i_b]
                    dyn_state.joints.xaxis.grad[i_j, i_b] = dyn_state.joints.xaxis.grad[i_j, i_b] + g_vel
                    for i in qd.static(range(3)):
                        dyn_state.dofs.cdof_ang.grad[i_d_start, i_b][i] = 0.0
                        dyn_state.dofs.cdof_vel.grad[i_d_start, i_b][i] = 0.0
                elif joint_type == gs.JOINT_TYPE.SPHERICAL or joint_type == gs.JOINT_TYPE.FREE:
                    rot_off = 3 if joint_type == gs.JOINT_TYPE.FREE else 0
                    if joint_type == gs.JOINT_TYPE.FREE:
                        for i_d_ in qd.static(range(3)):
                            for k in qd.static(range(3)):
                                dyn_state.dofs.cdof_ang.grad[i_d_start + i_d_, i_b][k] = 0.0
                                dyn_state.dofs.cdof_vel.grad[i_d_start + i_d_, i_b][k] = 0.0
                    l_quat = dyn_state.links.quat[i_l, i_b]
                    R = gu.qd_quat_to_R(l_quat, EPS)
                    R_grad = qd.Matrix.zero(gs.qd_float, 3, 3)
                    g_offset_sum = qd.Vector.zero(gs.qd_float, 3)
                    for i in qd.static(range(3)):
                        i_d = i_d_start + rot_off + i
                        g_ang = dyn_state.dofs.cdof_ang.grad[i_d, i_b]
                        g_vel = dyn_state.dofs.cdof_vel.grad[i_d, i_b]
                        col = qd.Vector([R[0, i], R[1, i], R[2, i]], dt=gs.qd_float)
                        g_col = g_ang + offset_pos.cross(g_vel)
                        g_offset_sum = g_offset_sum + g_vel.cross(col)
                        for r in qd.static(range(3)):
                            R_grad[r, i] = g_col[r]
                        for k in qd.static(range(3)):
                            dyn_state.dofs.cdof_ang.grad[i_d, i_b][k] = 0.0
                            dyn_state.dofs.cdof_vel.grad[i_d, i_b][k] = 0.0
                    dyn_state.joints.xanchor.grad[i_j, i_b] = dyn_state.joints.xanchor.grad[i_j, i_b] - g_offset_sum
                    g_root_COM = g_root_COM + g_offset_sum
                    dyn_state.links.quat.grad[i_l, i_b] = dyn_state.links.quat.grad[
                        i_l, i_b
                    ] + gu.qd_quat_to_R_grad_quat(l_quat, EPS, R_grad)

            # Reverse qd_transform_inertia_by_trans_quat
            g_I = dyn_state.links.cinr_inertial.grad[i_l, i_b]
            g_p = dyn_state.links.cinr_pos.grad[i_l, i_b]
            g_iq = dyn_state.links.cinr_quat.grad[i_l, i_b] + dyn_state.links.inertial_quat.grad[i_l, i_b]
            g_t = dyn_state.links.inertial_pos.grad[i_l, i_b]

            m0 = dyn_info.links.inertial_mass[I_l]
            t = dyn_state.links.inertial_pos[i_l, i_b]
            iq = dyn_state.links.inertial_quat[i_l, i_b]

            # I_tr = R @ I0 @ R^T + m0 * hhT(t), cinr_pos = t * m0
            I0 = dyn_info.links.inertial_i[I_l]
            R_iq = gu.qd_quat_to_R(iq, EPS)
            g_R_iq = g_I @ R_iq @ I0.transpose() + g_I.transpose() @ R_iq @ I0
            g_iq = g_iq + gu.qd_quat_to_R_grad_quat(iq, EPS, g_R_iq)

            g00, g11, g22 = g_I[0, 0], g_I[1, 1], g_I[2, 2]
            g01s = g_I[0, 1] + g_I[1, 0]
            g02s = g_I[0, 2] + g_I[2, 0]
            g12s = g_I[1, 2] + g_I[2, 1]
            g_t = g_t + m0 * qd.Vector(
                [
                    2.0 * (g11 + g22) * t[0] - g01s * t[1] - g02s * t[2] + g_p[0],
                    2.0 * (g00 + g22) * t[1] - g01s * t[0] - g12s * t[2] + g_p[1],
                    2.0 * (g00 + g11) * t[2] - g02s * t[0] - g12s * t[1] + g_p[2],
                ],
                dt=gs.qd_float,
            )

            # Consume cinr_* and inertial_{pos,quat}.grad
            for r in qd.static(range(3)):
                for c in qd.static(range(3)):
                    dyn_state.links.cinr_inertial.grad[i_l, i_b][r, c] = 0.0
                dyn_state.links.cinr_pos.grad[i_l, i_b][r] = 0.0
                dyn_state.links.inertial_pos.grad[i_l, i_b][r] = 0.0
            for k in qd.static(range(4)):
                dyn_state.links.cinr_quat.grad[i_l, i_b][k] = 0.0
                dyn_state.links.inertial_quat.grad[i_l, i_b][k] = 0.0
            dyn_state.links.cinr_mass.grad[i_l, i_b] = 0.0

            # Reverse inertial_quat = normalize(quat_mul(links.quat, inertial_quat0)) directly into links.quat.grad
            if g_iq.norm_sqr() != 0.0:
                l_quat = dyn_state.links.quat[i_l, i_b]
                q0 = dyn_info.links.inertial_quat[I_l]
                q_raw = gu.qd_quat_mul(l_quat, q0)
                q_raw_grad = gu.qd_normalize_grad(q_raw, g_iq, EPS)
                dyn_state.links.quat.grad[i_l, i_b] = dyn_state.links.quat.grad[i_l, i_b] + gu.qd_quat_mul_grad_lhs(
                    l_quat, q0, q_raw_grad
                )

            # Reverse inertial_pos = inertial_pos_bw - root_COM; stage per-link root_COM grad in root_COM_bw.grad[i_l]
            g_root_COM = g_root_COM - g_t
            dyn_state.links.root_COM_bw.grad[i_l, i_b] = g_root_COM
            dyn_state.links.inertial_pos_bw.grad[i_l, i_b] = dyn_state.links.inertial_pos_bw.grad[i_l, i_b] + g_t

    # Sweep 2: reduce root_COM_bw.grad per root and reverse func_COM_root_sum into inertial_pos_bw.grad
    qd.loop_config(name="manual_COM_links_bw_s2", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_r, i_b in qd.ndrange(
        rigid_info.roots_link_idx.shape[0], dyn_state.links.pos.shape[1], axes=qd.static(eoa(dyn_state.links.pos))
    ):
        i_rl = rigid_info.roots_link_idx[i_r]
        if func_is_awake_link(i_rl, i_b, dyn_state, rigid_config):
            i_l_end = rigid_info.links_root_end[i_rl]
            g_root_COM = qd.Vector.zero(gs.qd_float, 3)
            for i_l in range(i_rl, i_l_end):
                I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                if dyn_info.links.root_idx[I_l] == i_rl:
                    g_root_COM = g_root_COM + dyn_state.links.root_COM_bw.grad[i_l, i_b]
                    for k in qd.static(range(3)):
                        dyn_state.links.root_COM_bw.grad[i_l, i_b][k] = 0.0
            mass_sum = dyn_state.links.mass_sum[i_rl, i_b]
            dyn_state.links.mass_sum.grad[i_rl, i_b] = 0.0
            if mass_sum > EPS:
                g_com_over_m = g_root_COM / mass_sum
                for i_l in range(i_rl, i_l_end):
                    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                    if dyn_info.links.root_idx[I_l] == i_rl:
                        m = dyn_info.links.inertial_mass[I_l]
                        dyn_state.links.inertial_pos_bw.grad[i_l, i_b] = (
                            dyn_state.links.inertial_pos_bw.grad[i_l, i_b] + m * g_com_over_m
                        )
            else:
                dyn_state.links.inertial_pos_bw.grad[i_rl, i_b] = (
                    dyn_state.links.inertial_pos_bw.grad[i_rl, i_b] + g_root_COM
                )

    # Sweep 3: reverse inertial_pos_bw = links.pos + transform_by_quat(inertial_pos0, links.quat)
    qd.loop_config(name="manual_COM_links_bw_s3", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.links.pos))):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        i_rl = dyn_info.links.root_idx[I_l]
        if func_is_awake_link(i_rl, i_b, dyn_state, rigid_config):
            g_ipos = dyn_state.links.inertial_pos_bw.grad[i_l, i_b]
            if g_ipos.norm_sqr() != 0.0:
                l_quat = dyn_state.links.quat[i_l, i_b]
                dyn_state.links.pos.grad[i_l, i_b] = dyn_state.links.pos.grad[i_l, i_b] + g_ipos
                dyn_state.links.quat.grad[i_l, i_b] = dyn_state.links.quat.grad[
                    i_l, i_b
                ] + gu.qd_transform_by_quat_grad_quat(dyn_info.links.inertial_pos[I_l], l_quat, g_ipos)
                for k in qd.static(range(3)):
                    dyn_state.links.inertial_pos_bw.grad[i_l, i_b][k] = 0.0


@qd.kernel(fastcache=True)
def kernel_manual_update_acc_bw(
    dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Manual leaf-to-root reverse of kernel_update_acc (func_update_acc with update_cacc=True).

    When no link of a root carries upstream acceleration gradients (the common case for pose/velocity losses), returns
    after the quick check without touching cross products or DOF loops. Otherwise walks leaf-to-root per root to reverse
    the exact parent-to-child acceleration recursion with zero atomics.
    """
    qd.loop_config(name="manual_update_acc_bw", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_r, i_b in qd.ndrange(
        rigid_info.roots_link_idx.shape[0],
        dyn_state.dofs.ctrl_mode.shape[1],
        axes=qd.static(eoa(dyn_state.dofs.ctrl_mode)),
    ):
        i_rl = rigid_info.roots_link_idx[i_r]
        i_l_end = rigid_info.links_root_end[i_rl]

        has_grad = False
        for i_l in range(i_rl, i_l_end):
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            if dyn_info.links.root_idx[I_l] == i_rl and func_is_awake_link(i_l, i_b, dyn_state, rigid_config):
                if (
                    dyn_state.links.acc_lin.grad[i_l, i_b].norm_sqr() != 0.0
                    or dyn_state.links.cacc_ang.grad[i_l, i_b].norm_sqr() != 0.0
                    or dyn_state.links.cdd_vel.grad[i_l, i_b].norm_sqr() != 0.0
                    or dyn_state.links.cdd_ang.grad[i_l, i_b].norm_sqr() != 0.0
                ):
                    has_grad = True
                if qd.static(dyn_state.links.acc_quat is not None):
                    if (
                        dyn_state.links.acc_quat.grad[i_l, i_b].norm_sqr() != 0.0
                        or dyn_state.links.acc_cd_ang.grad[i_l, i_b].norm_sqr() != 0.0
                    ):
                        has_grad = True

        if has_grad:
            for i_l_ in range(i_l_end - i_rl):
                i_l = i_l_end - 1 - i_l_
                I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                if dyn_info.links.root_idx[I_l] == i_rl and func_is_awake_link(i_l, i_b, dyn_state, rigid_config):
                    g_acc_lin = dyn_state.links.acc_lin.grad[i_l, i_b]
                    g_cacc_ang = dyn_state.links.cacc_ang.grad[i_l, i_b]
                    g_cdd_vel = dyn_state.links.cdd_vel.grad[i_l, i_b]
                    g_cdd_ang = dyn_state.links.cdd_ang.grad[i_l, i_b]
                    for k in qd.static(range(3)):
                        dyn_state.links.acc_lin.grad[i_l, i_b][k] = 0.0
                        dyn_state.links.cacc_ang.grad[i_l, i_b][k] = 0.0
                        dyn_state.links.cdd_vel.grad[i_l, i_b][k] = 0.0
                        dyn_state.links.cdd_ang.grad[i_l, i_b][k] = 0.0

                    if qd.static(dyn_state.links.acc_quat is not None):
                        dyn_state.links.quat.grad[i_l, i_b] = (
                            dyn_state.links.quat.grad[i_l, i_b] + dyn_state.links.acc_quat.grad[i_l, i_b]
                        )
                        dyn_state.links.cd_ang.grad[i_l, i_b] = (
                            dyn_state.links.cd_ang.grad[i_l, i_b] + dyn_state.links.acc_cd_ang.grad[i_l, i_b]
                        )
                        for k in qd.static(range(4)):
                            dyn_state.links.acc_quat.grad[i_l, i_b][k] = 0.0
                        for k in qd.static(range(3)):
                            dyn_state.links.acc_cd_ang.grad[i_l, i_b][k] = 0.0

                    # Reverse acc_lin = cacc_vel + cacc_ang x cpos + ang x (cd_vel + ang x cpos)
                    g_cacc_vel = g_acc_lin
                    if g_acc_lin.norm_sqr() != 0.0:
                        cpos = dyn_state.links.pos[i_l, i_b] - dyn_state.links.root_COM[i_l, i_b]
                        ang = dyn_state.links.cd_ang[i_l, i_b]
                        vel = dyn_state.links.cd_vel[i_l, i_b] + ang.cross(cpos)
                        cacc_ang_val = dyn_state.links.cacc_ang[i_l, i_b]

                        g_cacc_ang = g_cacc_ang + cpos.cross(g_acc_lin)
                        g_cpos = g_acc_lin.cross(cacc_ang_val)
                        g_ang = vel.cross(g_acc_lin)
                        g_vel = g_acc_lin.cross(ang)
                        dyn_state.links.cd_vel.grad[i_l, i_b] = dyn_state.links.cd_vel.grad[i_l, i_b] + g_vel
                        g_ang = g_ang + cpos.cross(g_vel)
                        g_cpos = g_cpos + g_vel.cross(ang)
                        dyn_state.links.cd_ang.grad[i_l, i_b] = dyn_state.links.cd_ang.grad[i_l, i_b] + g_ang
                        dyn_state.links.pos.grad[i_l, i_b] = dyn_state.links.pos.grad[i_l, i_b] + g_cpos
                        dyn_state.links.root_COM.grad[i_l, i_b] = dyn_state.links.root_COM.grad[i_l, i_b] - g_cpos

                    # Reverse DOF loop
                    g_v_tot = g_cdd_vel + g_cacc_vel
                    g_a_tot = g_cdd_ang + g_cacc_ang
                    for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
                        dof_vel = dyn_state.dofs.vel[i_d, i_b]
                        dof_acc = dyn_state.dofs.acc[i_d, i_b]
                        dyn_state.dofs.cdofd_vel.grad[i_d, i_b] = (
                            dyn_state.dofs.cdofd_vel.grad[i_d, i_b] + g_v_tot * dof_vel
                        )
                        dyn_state.dofs.cdofd_ang.grad[i_d, i_b] = (
                            dyn_state.dofs.cdofd_ang.grad[i_d, i_b] + g_a_tot * dof_vel
                        )
                        dyn_state.dofs.vel.grad[i_d, i_b] = (
                            dyn_state.dofs.vel.grad[i_d, i_b]
                            + dyn_state.dofs.cdofd_vel[i_d, i_b].dot(g_v_tot)
                            + dyn_state.dofs.cdofd_ang[i_d, i_b].dot(g_a_tot)
                        )
                        dyn_state.dofs.cdof_vel.grad[i_d, i_b] = (
                            dyn_state.dofs.cdof_vel.grad[i_d, i_b] + g_cacc_vel * dof_acc
                        )
                        dyn_state.dofs.cdof_ang.grad[i_d, i_b] = (
                            dyn_state.dofs.cdof_ang.grad[i_d, i_b] + g_cacc_ang * dof_acc
                        )
                        dyn_state.dofs.acc.grad[i_d, i_b] = (
                            dyn_state.dofs.acc.grad[i_d, i_b]
                            + dyn_state.dofs.cdof_vel[i_d, i_b].dot(g_cacc_vel)
                            + dyn_state.dofs.cdof_ang[i_d, i_b].dot(g_cacc_ang)
                        )

                    # Reverse parent propagation
                    i_pl = dyn_info.links.parent_idx[I_l]
                    if i_pl != -1 and dyn_info.links.root_idx[I_l] != i_l:
                        dyn_state.links.cdd_vel.grad[i_pl, i_b] = dyn_state.links.cdd_vel.grad[i_pl, i_b] + g_cdd_vel
                        dyn_state.links.cdd_ang.grad[i_pl, i_b] = dyn_state.links.cdd_ang.grad[i_pl, i_b] + g_cdd_ang
                        g_cacc_ang_p = g_cacc_ang
                        if g_cacc_vel.norm_sqr() != 0.0:
                            cpos_p = dyn_state.links.pos[i_pl, i_b] - dyn_state.links.root_COM[i_pl, i_b]
                            cacc_ang_p = dyn_state.links.cacc_ang[i_pl, i_b]
                            ang_p = dyn_state.links.cd_ang[i_pl, i_b]
                            vel_p = dyn_state.links.cd_vel[i_pl, i_b] + ang_p.cross(cpos_p)

                            dyn_state.links.acc_lin.grad[i_pl, i_b] = (
                                dyn_state.links.acc_lin.grad[i_pl, i_b] + g_cacc_vel
                            )
                            g_cacc_ang_p = g_cacc_ang_p - cpos_p.cross(g_cacc_vel)
                            g_cpos_p = -g_cacc_vel.cross(cacc_ang_p)
                            g_ang_p = -vel_p.cross(g_cacc_vel)
                            g_vel_p = -g_cacc_vel.cross(ang_p)
                            dyn_state.links.cd_vel.grad[i_pl, i_b] = dyn_state.links.cd_vel.grad[i_pl, i_b] + g_vel_p
                            g_ang_p = g_ang_p + cpos_p.cross(g_vel_p)
                            g_cpos_p = g_cpos_p + g_vel_p.cross(ang_p)
                            dyn_state.links.cd_ang.grad[i_pl, i_b] = dyn_state.links.cd_ang.grad[i_pl, i_b] + g_ang_p
                            dyn_state.links.pos.grad[i_pl, i_b] = dyn_state.links.pos.grad[i_pl, i_b] + g_cpos_p
                            dyn_state.links.root_COM.grad[i_pl, i_b] = (
                                dyn_state.links.root_COM.grad[i_pl, i_b] - g_cpos_p
                            )
                        dyn_state.links.cacc_ang.grad[i_pl, i_b] = (
                            dyn_state.links.cacc_ang.grad[i_pl, i_b] + g_cacc_ang_p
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
    return gs.qd_vec3(0.5 * g_ak, -0.5 * g_aj, 0.5 * g_ai)


@qd.func
def _quat_to_rotvec_grad(quat, g_rv):
    """Exact adjoint of gu.qd_quat_to_rotvec(quat) -> rotvec."""
    q_w = quat[0]
    q_vec = gs.qd_vec3(quat[1], quat[2], quat[3])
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


@qd.kernel(fastcache=True)
def kernel_manual_forward_dynamics_without_qacc_bw(
    dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Atomic-free manual reverse of kernel_forward_dynamics_without_qacc.

    Reverses in order:
      1. func_bias_force (per link)
      2. func_mass_mat_assemble_dof (two atomic-free per-dof sweeps + zero mass_mat.grad)
      3. func_mass_mat_force (per link)
      4. func_crb_fold (root-to-leaf per root)
      5. func_crb_initialize + func_link_force_initialize (per link)
      6. func_update_acc(update_cacc=False) (leaf-to-root per root)
      7. func_torque_and_passive_force (per link / per dof)
    """
    # 1. Reverse func_bias_force
    qd.loop_config(name="manual_fd_bw_bias", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.dofs.qf_bias))):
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
                crb_pos, crb_I, crb_m, dyn_state.dofs.cdof_vel[i_d, i_b], dyn_state.dofs.cdof_ang[i_d, i_b], g_fa, g_fv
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
        g_cd_ang, g_cd_vel, g_f2_ang, g_f2_vel = _motion_cross_force_grad(cd_ang, cd_vel, f2_ang, f2_vel, g_ca, g_cv)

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
            if dyn_info.links.root_idx[I_l] == i_rl:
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

    # 7. Reverse func_torque_and_passive_force (per link, atomic-free)
    qd.loop_config(name="manual_fd_bw_torque", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.dofs.qf_applied))):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        if dyn_info.links.n_dofs[I_l] > 0:
            i_j = dyn_info.links.joint_start[I_l]
            I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
            joint_type = dyn_info.joints.type[I_j]
            i_d_start = dyn_info.links.dof_start[I_l]
            i_d_end = dyn_info.links.dof_end[I_l]
            has_stiffness = joint_type != gs.JOINT_TYPE.FREE and joint_type != gs.JOINT_TYPE.FIXED

            for i_d in range(i_d_start, i_d_end):
                I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
                # Reverse qf_passive = -damping * vel (- stiffness * pos)
                g_pass = dyn_state.dofs.qf_passive.grad[i_d, i_b]
                dyn_state.dofs.qf_passive.grad[i_d, i_b] = 0.0
                if g_pass != 0.0:
                    dyn_state.dofs.vel.grad[i_d, i_b] = (
                        dyn_state.dofs.vel.grad[i_d, i_b] - dyn_info.dofs.damping[I_d] * g_pass
                    )
                    if has_stiffness:
                        dyn_state.dofs.pos.grad[i_d, i_b] = (
                            dyn_state.dofs.pos.grad[i_d, i_b] - dyn_info.dofs.stiffness[I_d] * g_pass
                        )

            # Reverse FREE joint angular POSITION control (overwrites qf_applied[i_d_start + 3..5] in forward)
            has_free_ang_pos = joint_type == gs.JOINT_TYPE.FREE and (
                dyn_state.dofs.ctrl_mode[i_d_start + 3, i_b] == gs.CTRL_MODE.POSITION
                or dyn_state.dofs.ctrl_mode[i_d_start + 4, i_b] == gs.CTRL_MODE.POSITION
                or dyn_state.dofs.ctrl_mode[i_d_start + 5, i_b] == gs.CTRL_MODE.POSITION
            )
            if has_free_ang_pos:
                EPS = rigid_info.EPS[None]
                xyz = gs.qd_vec3(
                    dyn_state.dofs.pos[i_d_start + 3, i_b],
                    dyn_state.dofs.pos[i_d_start + 4, i_b],
                    dyn_state.dofs.pos[i_d_start + 5, i_b],
                )
                ctrl_xyz = gs.qd_vec3(
                    dyn_state.dofs.ctrl_pos[i_d_start + 3, i_b],
                    dyn_state.dofs.ctrl_pos[i_d_start + 4, i_b],
                    dyn_state.dofs.ctrl_pos[i_d_start + 5, i_b],
                )
                quat = gu.qd_xyz_to_quat(xyz)
                ctrl_quat = gu.qd_xyz_to_quat(ctrl_xyz)
                inv_quat = gu.qd_inv_quat(quat)
                q_raw = gu.qd_quat_mul(inv_quat, ctrl_quat)
                quat_delta = q_raw.normalized()
                rotvec = gu.qd_quat_to_rotvec(quat_delta)

                g_rotvec = gs.qd_vec3(0.0, 0.0, 0.0)
                for i in qd.static(range(3)):
                    i_d = i_d_start + 3 + i
                    I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
                    g_app = dyn_state.dofs.qf_applied.grad[i_d, i_b]
                    dyn_state.dofs.qf_applied.grad[i_d, i_b] = 0.0
                    if g_app != 0.0:
                        gain = dyn_info.dofs.act_gain[I_d]
                        b0 = dyn_info.dofs.act_bias[I_d][0]
                        b1 = dyn_info.dofs.act_bias[I_d][1]
                        b2 = dyn_info.dofs.act_bias[I_d][2]
                        lo = dyn_info.dofs.force_range[I_d][0]
                        hi = dyn_info.dofs.force_range[I_d][1]
                        force = (
                            gain * rotvec[i]
                            + b0
                            + (gain + b1) * dyn_state.dofs.pos[i_d, i_b]
                            + b2 * (dyn_state.dofs.vel[i_d, i_b] - dyn_state.dofs.ctrl_vel[i_d, i_b])
                        )
                        if force > lo and force < hi:
                            g_rotvec[i] = gain * g_app
                            dyn_state.dofs.pos.grad[i_d, i_b] = dyn_state.dofs.pos.grad[i_d, i_b] + (gain + b1) * g_app
                            dyn_state.dofs.vel.grad[i_d, i_b] = dyn_state.dofs.vel.grad[i_d, i_b] + b2 * g_app
                            dyn_state.dofs.ctrl_vel.grad[i_d, i_b] = dyn_state.dofs.ctrl_vel.grad[i_d, i_b] - b2 * g_app
                if g_rotvec.norm_sqr() != 0.0:
                    g_qd = _quat_to_rotvec_grad(quat_delta, g_rotvec)
                    g_q_raw = gu.qd_normalize_grad(q_raw, g_qd, EPS)
                    g_inv_q = gu.qd_quat_mul_grad_lhs(inv_quat, ctrl_quat, g_q_raw)
                    g_ctrl_q = gu.qd_quat_mul_grad_rhs(inv_quat, ctrl_quat, g_q_raw)
                    g_q = qd.Vector([g_inv_q[0], -g_inv_q[1], -g_inv_q[2], -g_inv_q[3]], dt=gs.qd_float)
                    g_xyz = _xyz_to_quat_grad(xyz, g_q)
                    g_ctrl_xyz = _xyz_to_quat_grad(ctrl_xyz, g_ctrl_q)
                    for i in qd.static(range(3)):
                        dyn_state.dofs.pos.grad[i_d_start + 3 + i, i_b] = (
                            dyn_state.dofs.pos.grad[i_d_start + 3 + i, i_b] + g_xyz[i]
                        )
                        dyn_state.dofs.ctrl_pos.grad[i_d_start + 3 + i, i_b] = (
                            dyn_state.dofs.ctrl_pos.grad[i_d_start + 3 + i, i_b] + g_ctrl_xyz[i]
                        )

            for i_d in range(i_d_start, i_d_end):
                I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
                # Reverse qf_applied = clamp(force, force_range[0], force_range[1])
                g_app = dyn_state.dofs.qf_applied.grad[i_d, i_b]
                dyn_state.dofs.qf_applied.grad[i_d, i_b] = 0.0
                if g_app != 0.0:
                    mode = dyn_state.dofs.ctrl_mode[i_d, i_b]
                    lo = dyn_info.dofs.force_range[I_d][0]
                    hi = dyn_info.dofs.force_range[I_d][1]
                    if mode == gs.CTRL_MODE.FORCE:
                        force = dyn_state.dofs.ctrl_force[i_d, i_b]
                        if force > lo and force < hi:
                            dyn_state.dofs.ctrl_force.grad[i_d, i_b] = dyn_state.dofs.ctrl_force.grad[i_d, i_b] + g_app
                    elif mode == gs.CTRL_MODE.VELOCITY:
                        b2 = dyn_info.dofs.act_bias[I_d][2]
                        force = -b2 * (dyn_state.dofs.ctrl_vel[i_d, i_b] - dyn_state.dofs.vel[i_d, i_b])
                        if force > lo and force < hi:
                            dyn_state.dofs.ctrl_vel.grad[i_d, i_b] = dyn_state.dofs.ctrl_vel.grad[i_d, i_b] - b2 * g_app
                            dyn_state.dofs.vel.grad[i_d, i_b] = dyn_state.dofs.vel.grad[i_d, i_b] + b2 * g_app
                    elif mode == gs.CTRL_MODE.POSITION and not (
                        joint_type == gs.JOINT_TYPE.FREE and i_d >= i_d_start + 3
                    ):
                        gain = dyn_info.dofs.act_gain[I_d]
                        b0 = dyn_info.dofs.act_bias[I_d][0]
                        b1 = dyn_info.dofs.act_bias[I_d][1]
                        b2 = dyn_info.dofs.act_bias[I_d][2]
                        force = (
                            gain * (dyn_state.dofs.ctrl_pos[i_d, i_b] - dyn_state.dofs.pos[i_d, i_b])
                            + b0
                            + (gain + b1) * dyn_state.dofs.pos[i_d, i_b]
                            + b2 * (dyn_state.dofs.vel[i_d, i_b] - dyn_state.dofs.ctrl_vel[i_d, i_b])
                        )
                        if force > lo and force < hi:
                            dyn_state.dofs.ctrl_pos.grad[i_d, i_b] = (
                                dyn_state.dofs.ctrl_pos.grad[i_d, i_b] + gain * g_app
                            )
                            dyn_state.dofs.pos.grad[i_d, i_b] = dyn_state.dofs.pos.grad[i_d, i_b] + b1 * g_app
                            dyn_state.dofs.vel.grad[i_d, i_b] = dyn_state.dofs.vel.grad[i_d, i_b] + b2 * g_app
                            dyn_state.dofs.ctrl_vel.grad[i_d, i_b] = dyn_state.dofs.ctrl_vel.grad[i_d, i_b] - b2 * g_app
