"""Manual reverse-mode kernels for the rigid backward pass.

They hand-compute the Jacobian-transpose products of forward stages whose reverse Quadrants automatic differentiation
silently drops (forward kinematics, forward velocity) or cannot express (the mass solve, reversed via the implicit
function theorem). The same pose derivatives propagate geom and inertial frame gradients to the links. The center
of mass uses one reduction per root instead of an atomic add per link and a reverse-mode stack for every joint.
The chain-rule building blocks live next to their forwards in genesis/utils/geom.py as the *_grad_* adjoint funcs.
"""

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from genesis.utils.data import eoa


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
    backward path populates it, and kernel_manual_forward_dynamics_without_qacc_bw then reverses it into link poses.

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
def kernel_manual_forward_dynamics_without_qacc_bw(
    dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Reverse the mass-matrix assembly and Newton-Euler force sweeps without atomics.

    Reverses func_bias_force, func_mass_mat_add_diag, func_mass_mat_assemble_dof, func_mass_mat_force, func_crb_fold,
    func_crb_initialize, func_link_force_initialize, and func_update_acc(update_cacc=False) in reverse order, consuming
    and zeroing the gradients of each forward stage's outputs. No link sleeps in a differentiable scene.
    """
    # 1. Reverse func_bias_force
    qd.loop_config(name="manual_fd_bw_bias", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.dofs.qf_bias))):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        cfrc_ang = dyn_state.links.cfrc_ang[i_l, i_b]
        cfrc_vel = dyn_state.links.cfrc_vel[i_l, i_b]
        cfrc_ang_grad = qd.Vector.zero(gs.qd_float, 3)
        cfrc_vel_grad = qd.Vector.zero(gs.qd_float, 3)
        for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
            force_grad = dyn_state.dofs.force.grad[i_d, i_b] + dyn_state.dofs.qf_smooth.grad[i_d, i_b]
            dyn_state.dofs.qf_smooth.grad[i_d, i_b] = 0.0
            dyn_state.dofs.force.grad[i_d, i_b] = 0.0
            dyn_state.dofs.qf_passive.grad[i_d, i_b] = dyn_state.dofs.qf_passive.grad[i_d, i_b] + force_grad
            dyn_state.dofs.qf_applied.grad[i_d, i_b] = dyn_state.dofs.qf_applied.grad[i_d, i_b] + force_grad
            bias_grad = dyn_state.dofs.qf_bias.grad[i_d, i_b] - force_grad
            dyn_state.dofs.qf_bias.grad[i_d, i_b] = 0.0
            dyn_state.dofs.cdof_ang.grad[i_d, i_b] = dyn_state.dofs.cdof_ang.grad[i_d, i_b] + bias_grad * cfrc_ang
            dyn_state.dofs.cdof_vel.grad[i_d, i_b] = dyn_state.dofs.cdof_vel.grad[i_d, i_b] + bias_grad * cfrc_vel
            cfrc_ang_grad = cfrc_ang_grad + bias_grad * dyn_state.dofs.cdof_ang[i_d, i_b]
            cfrc_vel_grad = cfrc_vel_grad + bias_grad * dyn_state.dofs.cdof_vel[i_d, i_b]
        dyn_state.links.cfrc_ang.grad[i_l, i_b] = dyn_state.links.cfrc_ang.grad[i_l, i_b] + cfrc_ang_grad
        dyn_state.links.cfrc_vel.grad[i_l, i_b] = dyn_state.links.cfrc_vel.grad[i_l, i_b] + cfrc_vel_grad

    # 2a. Reverse func_mass_mat_assemble_dof into f_{ang,vel}.grad[i_d]
    qd.loop_config(name="manual_fd_bw_mm_f", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_d, i_b in qd.ndrange(*dyn_state.dofs.f_ang.shape, axes=qd.static(eoa(dyn_state.dofs.f_ang))):
        f_ang_grad = qd.Vector.zero(gs.qd_float, 3)
        f_vel_grad = qd.Vector.zero(gs.qd_float, 3)
        j_d_start = rigid_info.dofs_mass_block_start[i_d]
        j_d_end = qd.min(i_d + 1, rigid_info.dofs_mass_block_end[i_d])
        for j_d in range(j_d_start, j_d_end):
            mask = rigid_info.mass_parent_mask[i_d, j_d]
            if mask > 0.5:
                mass_mat_grad = rigid_info.mass_mat.grad[i_d, j_d, i_b]
                if j_d != i_d:
                    mass_mat_grad = mass_mat_grad + rigid_info.mass_mat.grad[j_d, i_d, i_b]
                mass_mat_grad = mass_mat_grad * mask
                f_ang_grad = f_ang_grad + mass_mat_grad * dyn_state.dofs.cdof_ang[j_d, i_b]
                f_vel_grad = f_vel_grad + mass_mat_grad * dyn_state.dofs.cdof_vel[j_d, i_b]
        dyn_state.dofs.f_ang.grad[i_d, i_b] = dyn_state.dofs.f_ang.grad[i_d, i_b] + f_ang_grad
        dyn_state.dofs.f_vel.grad[i_d, i_b] = dyn_state.dofs.f_vel.grad[i_d, i_b] + f_vel_grad

    # 2b. Reverse mass_mat diagonal and assembly into cdof_{ang,vel}.grad[j_d] and clear mass_mat.grad
    qd.loop_config(name="manual_fd_bw_mm_cdof", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for j_d, i_b in qd.ndrange(*dyn_state.dofs.f_ang.shape, axes=qd.static(eoa(dyn_state.dofs.f_ang))):
        if qd.static(rigid_config.integrator == gs.integrator.approximate_implicitfast):
            dyn_state.dofs.damping_implicit.grad[j_d, i_b] = (
                dyn_state.dofs.damping_implicit.grad[j_d, i_b]
                + rigid_info.mass_mat.grad[j_d, j_d, i_b] * rigid_info.substep_dt[None]
            )
        cdof_ang_grad = qd.Vector.zero(gs.qd_float, 3)
        cdof_vel_grad = qd.Vector.zero(gs.qd_float, 3)
        i_d_end = rigid_info.dofs_mass_block_end[j_d]
        for i_d in range(j_d, i_d_end):
            mask = rigid_info.mass_parent_mask[i_d, j_d]
            if mask > 0.5:
                mass_mat_grad = rigid_info.mass_mat.grad[i_d, j_d, i_b]
                if i_d != j_d:
                    mass_mat_grad = mass_mat_grad + rigid_info.mass_mat.grad[j_d, i_d, i_b]
                mass_mat_grad = mass_mat_grad * mask
                cdof_ang_grad = cdof_ang_grad + mass_mat_grad * dyn_state.dofs.f_ang[i_d, i_b]
                cdof_vel_grad = cdof_vel_grad + mass_mat_grad * dyn_state.dofs.f_vel[i_d, i_b]
            rigid_info.mass_mat.grad[i_d, j_d, i_b] = 0.0
            if i_d != j_d:
                rigid_info.mass_mat.grad[j_d, i_d, i_b] = 0.0
        dyn_state.dofs.cdof_ang.grad[j_d, i_b] = dyn_state.dofs.cdof_ang.grad[j_d, i_b] + cdof_ang_grad
        dyn_state.dofs.cdof_vel.grad[j_d, i_b] = dyn_state.dofs.cdof_vel.grad[j_d, i_b] + cdof_vel_grad

    # 3. Reverse func_mass_mat_force
    qd.loop_config(name="manual_fd_bw_mm_force", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.links.pos))):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        crb_pos = dyn_state.links.crb_pos[i_l, i_b]
        crb_inertial = dyn_state.links.crb_inertial[i_l, i_b]
        crb_mass = dyn_state.links.crb_mass[i_l, i_b]
        crb_pos_grad = qd.Vector.zero(gs.qd_float, 3)
        crb_inertial_grad = qd.Matrix.zero(gs.qd_float, 3, 3)
        crb_mass_grad = gs.qd_float(0.0)
        for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
            f_ang_grad = dyn_state.dofs.f_ang.grad[i_d, i_b]
            f_vel_grad = dyn_state.dofs.f_vel.grad[i_d, i_b]
            dyn_state.dofs.f_ang.grad[i_d, i_b] = qd.Vector.zero(gs.qd_float, 3)
            dyn_state.dofs.f_vel.grad[i_d, i_b] = qd.Vector.zero(gs.qd_float, 3)
            pos_grad, inertial_grad, mass_grad, cdof_vel_grad, cdof_ang_grad = gu.inertial_mul_grad(
                crb_pos,
                crb_inertial,
                crb_mass,
                dyn_state.dofs.cdof_vel[i_d, i_b],
                dyn_state.dofs.cdof_ang[i_d, i_b],
                f_ang_grad,
                f_vel_grad,
            )
            crb_pos_grad = crb_pos_grad + pos_grad
            crb_inertial_grad = crb_inertial_grad + inertial_grad
            crb_mass_grad = crb_mass_grad + mass_grad
            dyn_state.dofs.cdof_vel.grad[i_d, i_b] = dyn_state.dofs.cdof_vel.grad[i_d, i_b] + cdof_vel_grad
            dyn_state.dofs.cdof_ang.grad[i_d, i_b] = dyn_state.dofs.cdof_ang.grad[i_d, i_b] + cdof_ang_grad
        dyn_state.links.crb_pos.grad[i_l, i_b] = dyn_state.links.crb_pos.grad[i_l, i_b] + crb_pos_grad
        dyn_state.links.crb_inertial.grad[i_l, i_b] = dyn_state.links.crb_inertial.grad[i_l, i_b] + crb_inertial_grad
        dyn_state.links.crb_mass.grad[i_l, i_b] = dyn_state.links.crb_mass.grad[i_l, i_b] + crb_mass_grad

    # 4. Reverse func_crb_fold root-to-leaf per root. A root attached to a fixed link of another root skips the
    # cross-root parent whose static link carries no dofs, avoiding concurrent reads across roots.
    qd.loop_config(name="manual_fd_bw_crb_fold", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_r, i_b in qd.ndrange(
        rigid_info.roots_link_idx.shape[0], dyn_state.links.pos.shape[1], axes=qd.static(eoa(dyn_state.links.pos))
    ):
        i_rl = rigid_info.roots_link_idx[i_r]
        i_l_end = rigid_info.links_root_end[i_rl]
        for i_l in range(i_rl, i_l_end):
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            i_pl = dyn_info.links.parent_idx[I_l]
            if dyn_info.links.root_idx[I_l] == i_rl and i_pl != -1 and i_l != i_rl:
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

    # 5. Reverse func_crb_initialize and func_link_force_initialize
    qd.loop_config(name="manual_fd_bw_crb_init", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.links.pos))):
        cinr_inertial_grad = dyn_state.links.crb_inertial.grad[i_l, i_b]
        cinr_pos_grad = dyn_state.links.crb_pos.grad[i_l, i_b]
        cinr_quat_grad = dyn_state.links.crb_quat.grad[i_l, i_b]
        cinr_mass_grad = dyn_state.links.crb_mass.grad[i_l, i_b]
        dyn_state.links.crb_inertial.grad[i_l, i_b] = qd.Matrix.zero(gs.qd_float, 3, 3)
        dyn_state.links.crb_pos.grad[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
        dyn_state.links.crb_quat.grad[i_l, i_b] = qd.Vector.zero(gs.qd_float, 4)
        dyn_state.links.crb_mass.grad[i_l, i_b] = 0.0

        cfrc_vel_grad = dyn_state.links.cfrc_vel.grad[i_l, i_b]
        cfrc_ang_grad = dyn_state.links.cfrc_ang.grad[i_l, i_b]
        dyn_state.links.cfrc_vel.grad[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
        dyn_state.links.cfrc_ang.grad[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
        dyn_state.links.cfrc_input_vel.grad[i_l, i_b] = dyn_state.links.cfrc_input_vel.grad[i_l, i_b] + cfrc_vel_grad
        dyn_state.links.cfrc_input_ang.grad[i_l, i_b] = dyn_state.links.cfrc_input_ang.grad[i_l, i_b] + cfrc_ang_grad
        dyn_state.links.cfrc_external_vel.grad[i_l, i_b] = (
            dyn_state.links.cfrc_external_vel.grad[i_l, i_b] + cfrc_vel_grad
        )
        dyn_state.links.cfrc_external_ang.grad[i_l, i_b] = (
            dyn_state.links.cfrc_external_ang.grad[i_l, i_b] + cfrc_ang_grad
        )

        cinr_pos = dyn_state.links.cinr_pos[i_l, i_b]
        cinr_inertial = dyn_state.links.cinr_inertial[i_l, i_b]
        cinr_mass = dyn_state.links.cinr_mass[i_l, i_b]
        cd_vel = dyn_state.links.cd_vel[i_l, i_b]
        cd_ang = dyn_state.links.cd_ang[i_l, i_b]
        cdd_vel = dyn_state.links.cdd_vel[i_l, i_b]
        cdd_ang = dyn_state.links.cdd_ang[i_l, i_b]

        f2_ang, f2_vel = gu.inertial_mul(cinr_pos, cinr_inertial, cinr_mass, cd_vel, cd_ang)
        cd_ang_grad, cd_vel_grad, f2_ang_grad, f2_vel_grad = gu.motion_cross_force_grad(
            cd_ang, cd_vel, f2_ang, f2_vel, cfrc_ang_grad, cfrc_vel_grad
        )

        pos_grad2, inertial_grad2, mass_grad2, vel_grad2, ang_grad2 = gu.inertial_mul_grad(
            cinr_pos, cinr_inertial, cinr_mass, cd_vel, cd_ang, f2_ang_grad, f2_vel_grad
        )
        pos_grad1, inertial_grad1, mass_grad1, cdd_vel_grad, cdd_ang_grad = gu.inertial_mul_grad(
            cinr_pos, cinr_inertial, cinr_mass, cdd_vel, cdd_ang, cfrc_ang_grad, cfrc_vel_grad
        )

        dyn_state.links.cinr_inertial.grad[i_l, i_b] = (
            dyn_state.links.cinr_inertial.grad[i_l, i_b] + cinr_inertial_grad + inertial_grad1 + inertial_grad2
        )
        dyn_state.links.cinr_pos.grad[i_l, i_b] = (
            dyn_state.links.cinr_pos.grad[i_l, i_b] + cinr_pos_grad + pos_grad1 + pos_grad2
        )
        dyn_state.links.cinr_quat.grad[i_l, i_b] = dyn_state.links.cinr_quat.grad[i_l, i_b] + cinr_quat_grad
        dyn_state.links.cinr_mass.grad[i_l, i_b] = (
            dyn_state.links.cinr_mass.grad[i_l, i_b] + cinr_mass_grad + mass_grad1 + mass_grad2
        )
        dyn_state.links.cd_vel.grad[i_l, i_b] = dyn_state.links.cd_vel.grad[i_l, i_b] + cd_vel_grad + vel_grad2
        dyn_state.links.cd_ang.grad[i_l, i_b] = dyn_state.links.cd_ang.grad[i_l, i_b] + cd_ang_grad + ang_grad2
        dyn_state.links.cdd_vel.grad[i_l, i_b] = dyn_state.links.cdd_vel.grad[i_l, i_b] + cdd_vel_grad
        dyn_state.links.cdd_ang.grad[i_l, i_b] = dyn_state.links.cdd_ang.grad[i_l, i_b] + cdd_ang_grad

    # 6. Reverse func_update_acc(update_cacc=False) leaf-to-root per root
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
                cdd_vel_grad = dyn_state.links.cdd_vel.grad[i_l, i_b]
                cdd_ang_grad = dyn_state.links.cdd_ang.grad[i_l, i_b]
                dyn_state.links.cdd_vel.grad[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
                dyn_state.links.cdd_ang.grad[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
                for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
                    dof_vel = dyn_state.dofs.vel[i_d, i_b]
                    dyn_state.dofs.cdofd_vel.grad[i_d, i_b] = (
                        dyn_state.dofs.cdofd_vel.grad[i_d, i_b] + cdd_vel_grad * dof_vel
                    )
                    dyn_state.dofs.cdofd_ang.grad[i_d, i_b] = (
                        dyn_state.dofs.cdofd_ang.grad[i_d, i_b] + cdd_ang_grad * dof_vel
                    )
                    dyn_state.dofs.vel.grad[i_d, i_b] = (
                        dyn_state.dofs.vel.grad[i_d, i_b]
                        + dyn_state.dofs.cdofd_vel[i_d, i_b].dot(cdd_vel_grad)
                        + dyn_state.dofs.cdofd_ang[i_d, i_b].dot(cdd_ang_grad)
                    )
                i_pl = dyn_info.links.parent_idx[I_l]
                if i_pl != -1 and dyn_info.links.root_idx[I_l] != i_l:
                    dyn_state.links.cdd_vel.grad[i_pl, i_b] = dyn_state.links.cdd_vel.grad[i_pl, i_b] + cdd_vel_grad
                    dyn_state.links.cdd_ang.grad[i_pl, i_b] = dyn_state.links.cdd_ang.grad[i_pl, i_b] + cdd_ang_grad
