"""
Rigid solver dynamics kernel and function definitions.

This module contains Quadrants kernel and function definitions for rigid body dynamics
simulation, including:
- Mass matrix computation and factorization
- Force calculations (torque, passive, bias, actuation)
- Forward dynamics computation
- Velocity and acceleration updates
- Integration schemes (Euler, implicit damping)
- Cartesian space updates

These functions are used by the RigidSolver class to perform physics simulation
of articulated rigid body systems.
"""

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.simt as su
from genesis.engine.solvers.rigid.constraint.data import ConstraintState
from genesis.engine.solvers.rigid.data import (
    DofsState,
    DynInfo,
    DynState,
    IslandState,
    LinksInfo,
    LinksState,
    RigidInfo,
)
from genesis.grad.bridge import register_custom_backward, reversed_with
from genesis.utils.data import eoa

from .forward_kinematics import (
    LINK_SWEEP_PASS,
    func_forward_velocity_root,
    func_link_force,
    func_sweep_links_by_level,
    func_update_acc_link,
    func_update_cartesian_space_root,
)
from .manual_bw import kernel_manual_compute_qacc_bw, kernel_manual_forward_dynamics_without_qacc_bw
from .misc import (
    MASS_MAT_ASSEMBLY,
    func_add_safe_backward,
    func_is_awake_link,
    func_is_awake_tree,
    func_is_mass_mat_assembled,
    func_linear_to_lower_tri,
    func_wake_up_island,
)


@qd.kernel(fastcache=True)
def kernel_update_qacc_from_qvel_delta(dyn_state: DynState, rigid_info: RigidInfo, rigid_config: qd.template()):
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_d, i_b in qd.ndrange(*dyn_state.dofs.ctrl_mode.shape, axes=qd.static(eoa(dyn_state.dofs.acc))):
        is_awake = True
        if qd.static(rigid_config.use_hibernation):
            is_awake = not dyn_state.dofs.is_hibernated[i_d, i_b]
        if is_awake:
            dyn_state.dofs.acc[i_d, i_b] = (
                dyn_state.dofs.vel[i_d, i_b] - dyn_state.dofs.vel_prev[i_d, i_b]
            ) / rigid_info.substep_dt[None]
            dyn_state.dofs.vel[i_d, i_b] = dyn_state.dofs.vel_prev[i_d, i_b]


@qd.kernel(fastcache=True)
def kernel_update_qvel(dyn_state: DynState, rigid_info: RigidInfo, rigid_config: qd.template()):
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_d, i_b in qd.ndrange(*dyn_state.dofs.vel.shape, axes=qd.static(eoa(dyn_state.dofs.vel_prev))):
        is_awake = True
        if qd.static(rigid_config.use_hibernation):
            is_awake = not dyn_state.dofs.is_hibernated[i_d, i_b]
        if is_awake:
            dyn_state.dofs.vel_prev[i_d, i_b] = dyn_state.dofs.vel[i_d, i_b]
            dyn_state.dofs.vel[i_d, i_b] = (
                dyn_state.dofs.vel[i_d, i_b] + dyn_state.dofs.acc[i_d, i_b] * rigid_info.substep_dt[None]
            )


# @@@@@@@@@ Composer starts here
# decomposed kernels should happen in the block below. This block will be handled by composer and composed into a single kernel
@qd.func
def func_forward_dynamics(
    dyn_state: DynState,
    island_state: IslandState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    assembly: qd.template(),
    is_backward: qd.template(),
):
    """Compute the smooth acceleration of every environment, assembling and factoring the mass matrix as selected.

    assembly selects what is computed of the mass matrix and of its factor (see MASS_MAT_ASSEMBLY).
    """
    has_implicit_damping = qd.static(rigid_config.integrator == gs.integrator.approximate_implicitfast)
    func_torque_and_passive_force(dyn_state, island_state, dyn_info, rigid_info, rigid_config, is_backward)
    func_update_acc(dyn_state, dyn_info, rigid_info, rigid_config, update_cacc=False, is_backward=is_backward)
    func_compute_mass_matrix_and_link_force(
        dyn_state, dyn_info, rigid_info, rigid_config, assembly, has_implicit_damping, is_backward
    )
    # The fused solve needs the forces, and the force passes never read the factor, so it runs after them. It runs in
    # the factor pass, which every assembly but NONE computes (see get_mass_mat_assembly).
    if qd.static(not rigid_config.enable_fused_smooth_acc_solve and assembly != MASS_MAT_ASSEMBLY.NONE):
        func_factor_mass(dyn_state, dyn_info, rigid_info, rigid_config, assembly, implicit_damping=False)
    func_bias_force(dyn_state, dyn_info, rigid_config)
    if qd.static(rigid_config.enable_fused_smooth_acc_solve):
        func_factor_mass(dyn_state, dyn_info, rigid_info, rigid_config, assembly, implicit_damping=False)
    func_compute_qacc(dyn_state, dyn_info, rigid_info, rigid_config)


@qd.kernel(fastcache=True)
def kernel_update_acc(
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    # The recorder sees the writes of every branch of the level sweep, including forward kinematics. Walking
    # the roots here lets it skip this reverse pass when the loss reads link poses but no accelerations.
    func_update_acc_by_root(dyn_state, dyn_info, rigid_info, rigid_config, update_cacc=True)


@qd.func
def func_spatial_twist_at_point(
    i_l: int,
    i_b: int,
    pos_world: qd.types.vector(3),
    vel: qd.Tensor,
    ang: qd.Tensor,
    links_state: LinksState,
):
    """Evaluate spatial linear+angular twist `(vel, ang)` of link `i_l` at world point `pos_world`."""
    return vel[i_l, i_b] + ang[i_l, i_b].cross(pos_world - links_state.root_COM[i_l, i_b])


@qd.func
def func_vel_at_point(i_l: int, i_b: int, pos_world: qd.types.vector(3), links_state: LinksState):
    """
    Velocity of a certain point on a rigid link.
    """
    return func_spatial_twist_at_point(i_l, i_b, pos_world, links_state.cd_vel, links_state.cd_ang, links_state)


@qd.func
def func_dofs_to_links_spatial_motion_per_root(
    i_r: int,
    i_b: int,
    src_dofs: qd.Tensor,
    out_vel: qd.Tensor,
    out_ang: qd.Tensor,
    dofs_state: DofsState,
    links_info: LinksInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Propagate generalized DOF motion `src_dofs` top-down into link spatial motion `(out_vel, out_ang)` over root `i_r`."""
    i_rl = rigid_info.roots_link_idx[i_r]
    i_l_end = rigid_info.links_root_end[i_rl]
    for i_l in range(i_rl, i_l_end):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        if links_info.root_idx[I_l] == i_rl:
            i_pl = links_info.parent_idx[I_l]
            motion_vel = qd.Vector.zero(gs.qd_float, 3)
            motion_ang = qd.Vector.zero(gs.qd_float, 3)
            if i_pl >= 0:
                motion_vel = out_vel[i_pl, i_b]
                motion_ang = out_ang[i_pl, i_b]
            for i_d in range(links_info.dof_start[I_l], links_info.dof_end[I_l]):
                val = src_dofs[i_d, i_b]
                motion_vel = motion_vel + dofs_state.cdof_vel[i_d, i_b] * val
                motion_ang = motion_ang + dofs_state.cdof_ang[i_d, i_b] * val
            out_vel[i_l, i_b] = motion_vel
            out_ang[i_l, i_b] = motion_ang


@qd.func
def func_fold_links_spatial_force_to_dofs_per_root(
    i_r: int,
    i_b: int,
    force_vel_field: qd.Tensor,
    force_ang_field: qd.Tensor,
    out_dofs: qd.Tensor,
    dofs_state: DofsState,
    links_info: LinksInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Fold spatial link forces bottom-up over root `i_r` and accumulate generalized forces `J^T f` into `out_dofs`."""
    i_rl = rigid_info.roots_link_idx[i_r]
    i_l_end = rigid_info.links_root_end[i_rl]
    for i_l_ in range(i_l_end - i_rl):
        i_l = i_l_end - 1 - i_l_
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        if links_info.root_idx[I_l] == i_rl:
            force_vel = force_vel_field[i_l, i_b]
            force_ang = force_ang_field[i_l, i_b]
            for i_d in range(links_info.dof_start[I_l], links_info.dof_end[I_l]):
                out_dofs[i_d, i_b] = (
                    out_dofs[i_d, i_b]
                    + dofs_state.cdof_vel[i_d, i_b].dot(force_vel)
                    + dofs_state.cdof_ang[i_d, i_b].dot(force_ang)
                )
            i_pl = links_info.parent_idx[I_l]
            if i_pl >= 0:
                force_vel_field[i_pl, i_b] = force_vel_field[i_pl, i_b] + force_vel
                force_ang_field[i_pl, i_b] = force_ang_field[i_pl, i_b] + force_ang


@qd.func
def func_fold_links_spatial_stiffness_per_root(
    i_r: int,
    i_b: int,
    stiffness_field: qd.Tensor,
    links_info: LinksInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Fold 6 x 6 spatial link stiffnesses bottom-up over root `i_r` into subtree stiffnesses."""
    i_rl = rigid_info.roots_link_idx[i_r]
    i_l_end = rigid_info.links_root_end[i_rl]
    for i_l_ in range(i_l_end - i_rl):
        i_l = i_l_end - 1 - i_l_
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        if links_info.root_idx[I_l] == i_rl:
            i_pl = links_info.parent_idx[I_l]
            if i_pl >= 0:
                stiffness_field[i_pl, i_b] = stiffness_field[i_pl, i_b] + stiffness_field[i_l, i_b]


@qd.func
def func_crb_initialize(i_l: int, i_b: int, dyn_state: DynState, rigid_info: RigidInfo, rigid_config: qd.template()):
    is_awake = True
    if qd.static(rigid_config.use_hibernation):
        is_awake = not dyn_state.links.is_hibernated[i_l, i_b]
    if func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config):
        dyn_state.links.crb_inertial[i_l, i_b] = dyn_state.links.cinr_inertial[i_l, i_b]
        dyn_state.links.crb_pos[i_l, i_b] = dyn_state.links.cinr_pos[i_l, i_b]
        dyn_state.links.crb_mass[i_l, i_b] = dyn_state.links.cinr_mass[i_l, i_b]


@qd.func
def func_link_force_initialize(
    i_l: int, i_b: int, dyn_state: DynState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Compute the force of one link alone (see func_link_force)."""
    is_awake = True
    if qd.static(rigid_config.use_hibernation):
        is_awake = not dyn_state.links.is_hibernated[i_l, i_b]
    if func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config):
        f_ang, f_vel = func_link_force(i_l, i_b, dyn_state)
        dyn_state.links.cfrc_vel[i_l, i_b] = f_vel
        dyn_state.links.cfrc_ang[i_l, i_b] = f_ang


@qd.func
def func_crb_fold(
    i_r: int,
    i_b: int,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    fold_link_force: qd.template(),
    is_backward: qd.template(),
):
    """Fold the composite-rigid-body inertia of one kinematic root, from its leaves up to its root link.

    One thread handles the whole root, walking its link span in descending order so that children fold before their
    parent propagates, and gating each link on its root (see roots_link_idx in rigid/data.py). Mirrors the root walk of
    func_COM_root. The links of a root sleep as a unit, so the root link tells whether they are awake (see
    func_is_mass_mat_assembled). fold_link_force folds the link forces in the same walk.
    """
    i_rl = rigid_info.roots_link_idx[i_r]
    is_awake = func_is_awake_link(i_rl, i_b, dyn_state, rigid_config)
    if func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config):
        i_l_end = rigid_info.links_root_end[i_rl]
        for i_l_ in range(i_l_end - i_rl):
            i_l = i_l_end - 1 - i_l_
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            i_pl = dyn_info.links.parent_idx[I_l]
            I_pl = [i_pl, i_b]

            if dyn_info.links.root_idx[I_l] == i_rl and i_pl != -1:
                func_add_safe_backward(
                    I_pl, dyn_state.links.crb_inertial[i_l, i_b], dyn_state.links.crb_inertial, is_backward
                )
                func_add_safe_backward(I_pl, dyn_state.links.crb_mass[i_l, i_b], dyn_state.links.crb_mass, is_backward)
                func_add_safe_backward(I_pl, dyn_state.links.crb_pos[i_l, i_b], dyn_state.links.crb_pos, is_backward)
                if qd.static(fold_link_force):
                    func_add_safe_backward(
                        I_pl, dyn_state.links.cfrc_vel[i_l, i_b], dyn_state.links.cfrc_vel, is_backward
                    )
                    func_add_safe_backward(
                        I_pl, dyn_state.links.cfrc_ang[i_l, i_b], dyn_state.links.cfrc_ang, is_backward
                    )


@qd.func
def func_mass_mat_force(
    i_l: int, i_b: int, dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Apply the composite inertia of one link to each of its own degrees of freedom."""
    is_awake = True
    if qd.static(rigid_config.use_hibernation):
        is_awake = not dyn_state.links.is_hibernated[i_l, i_b]
    if func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l

        for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
            dyn_state.dofs.f_ang[i_d, i_b], dyn_state.dofs.f_vel[i_d, i_b] = gu.inertial_mul(
                dyn_state.links.crb_pos[i_l, i_b],
                dyn_state.links.crb_inertial[i_l, i_b],
                dyn_state.links.crb_mass[i_l, i_b],
                dyn_state.dofs.cdof_vel[i_d, i_b],
                dyn_state.dofs.cdof_ang[i_d, i_b],
            )


@qd.func
def func_dof_diag(
    i_d: int,
    i_b: int,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    implicit_damping: qd.template(),
) -> float:
    """Return the armature of one dof, plus its implicit damping term if requested, for the mass matrix diagonal."""
    I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
    diag = dyn_info.dofs.armature[I_d]
    if qd.static(implicit_damping):
        diag = diag + dyn_state.dofs.damping_implicit[i_d, i_b] * rigid_info.substep_dt[None]
    return diag


@qd.func
def func_mass_mat_add_diag(
    i_d: int,
    i_b: int,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    implicit_damping: qd.template(),
    is_backward: qd.template(),
):
    """Add the armature of one dof to its diagonal entry of the mass matrix, and its implicit damping term if requested.

    A dof whose mass matrix is left unassembled is skipped (see func_is_mass_mat_assembled): the mass blocks of its tree
    stay as they were, so adding to them again would accumulate one more armature per substep spent asleep.
    """
    is_awake = True
    if qd.static(rigid_config.use_hibernation):
        is_awake = not dyn_state.dofs.is_hibernated[i_d, i_b]
    if func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config):
        I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
        func_add_safe_backward((i_d, i_d, i_b), dyn_info.dofs.armature[I_d], rigid_info.mass_mat, is_backward)
        if qd.static(implicit_damping):
            rigid_info.mass_mat[i_d, i_d, i_b] = (
                rigid_info.mass_mat[i_d, i_d, i_b]
                + dyn_state.dofs.damping_implicit[i_d, i_b] * rigid_info.substep_dt[None]
            )


@qd.func
def func_mass_mat_assemble_block_shared(
    tid: int,
    i_d_start: int,
    i_b: int,
    n_dofs_block: int,
    sh_mass_mat: qd.template(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    implicit_damping: qd.template(),
    stage_mass_mat: qd.template(),
    block_dim: qd.template(),
):
    """Assemble one mass block from the composite inertias in global memory, and optionally in a shared tile.

    Every cell of the lower triangle is computed once through the compressed pair index, written to both
    [i_d, j_d, i_b] and [j_d, i_d, i_b], and staged in sh_mass_mat under stage_mass_mat. The diagonal takes the
    armature, and the implicit damping term if requested (see func_mass_mat_add_diag). The spatial vectors are staged in
    shared memory first: they are laid out env-innermost in global memory, so every lane would read its own memory
    sector, once per pair the vector enters.
    """
    MAX_DOFS_PER_BLOCK = qd.static(rigid_config.max_dofs_per_block)
    BLOCK_DIM = qd.static(block_dim)
    sh_f_ang = qd.simt.block.SharedArray((MAX_DOFS_PER_BLOCK, 3), gs.qd_float)
    sh_f_vel = qd.simt.block.SharedArray((MAX_DOFS_PER_BLOCK, 3), gs.qd_float)
    sh_cdof_ang = qd.simt.block.SharedArray((MAX_DOFS_PER_BLOCK, 3), gs.qd_float)
    sh_cdof_vel = qd.simt.block.SharedArray((MAX_DOFS_PER_BLOCK, 3), gs.qd_float)

    for i_chunk_ in range((n_dofs_block + BLOCK_DIM - 1) // BLOCK_DIM):
        i_d_ = i_chunk_ * BLOCK_DIM + tid
        if i_d_ < n_dofs_block:
            i_d = i_d_start + i_d_
            i_l = rigid_info.dofs_link_idx[i_d]
            cdof_ang = dyn_state.dofs.cdof_ang[i_d, i_b]
            cdof_vel = dyn_state.dofs.cdof_vel[i_d, i_b]
            f_ang, f_vel = gu.inertial_mul(
                dyn_state.links.crb_pos[i_l, i_b],
                dyn_state.links.crb_inertial[i_l, i_b],
                dyn_state.links.crb_mass[i_l, i_b],
                cdof_vel,
                cdof_ang,
            )
            for i in qd.static(range(3)):
                sh_f_ang[i_d_, i] = f_ang[i]
                sh_f_vel[i_d_, i] = f_vel[i]
                sh_cdof_ang[i_d_, i] = cdof_ang[i]
                sh_cdof_vel[i_d_, i] = cdof_vel[i]
    qd.simt.block.sync()

    n_lower_tri = n_dofs_block * (n_dofs_block + 1) // 2
    for i_chunk_ in range((n_lower_tri + BLOCK_DIM - 1) // BLOCK_DIM):
        i_flat = i_chunk_ * BLOCK_DIM + tid
        if i_flat < n_lower_tri:
            # Compressed lower-tri-inclusive index: i_flat = i_d_ * (i_d_ + 1) / 2 + j_d_, with j_d_ in [0, i_d_]. The
            # fast-math-robust inversion is required: a raw sqrt drops the j=0 entry of every perfect-square row on
            # GPU, leaving M indefinite.
            i_d_, j_d_ = func_linear_to_lower_tri(i_flat)
            i_d = i_d_start + i_d_
            j_d = i_d_start + j_d_
            M_ij = gs.qd_float(0.0)
            for i in qd.static(range(3)):
                M_ij = M_ij + sh_f_ang[i_d_, i] * sh_cdof_ang[j_d_, i]
                M_ij = M_ij + sh_f_vel[i_d_, i] * sh_cdof_vel[j_d_, i]
            parent_mask = rigid_info.mass_parent_mask[i_d, j_d]
            M_ij = M_ij * parent_mask
            if i_d_ == j_d_:
                I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
                M_ij = M_ij + dyn_info.dofs.armature[I_d]
                if qd.static(implicit_damping):
                    M_ij = M_ij + dyn_state.dofs.damping_implicit[i_d, i_b] * rigid_info.substep_dt[None]
            # The pairs that the matrix never couples keep the zero they are allocated with
            if parent_mask > 0.5:
                rigid_info.mass_mat[i_d, j_d, i_b] = M_ij
                if i_d_ != j_d_:
                    rigid_info.mass_mat[j_d, i_d, i_b] = M_ij
            if qd.static(stage_mass_mat):
                sh_mass_mat[i_flat] = M_ij
    qd.simt.block.sync()


@qd.func
def func_mass_mat_assemble_tree_cooperative(
    tid: int,
    i_t: int,
    i_b: int,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    implicit_damping: qd.template(),
    BLOCK_DIM: qd.template(),
):
    """Write the share that one warp lane owns of the mass blocks of one kinematic tree.

    A block that fits the shared tile is assembled whole, diagonal terms included (see
    func_mass_mat_assemble_block_shared). A larger one takes the forces of func_mass_mat_force, and lacks the terms of
    func_mass_mat_add_diag.
    """
    # Assemble each mass block of the tree over its full lower triangle (see dofs_mass_block_start in rigid/data.py).
    # mass_parent_mask zeroes the within-block ancestor gaps.
    i_d_tree_start = rigid_info.trees_dof_start[i_t]
    i_d_tree_end = i_d_tree_start + rigid_info.trees_n_dofs[i_t]
    for i_d_start in range(i_d_tree_start, i_d_tree_end):
        if rigid_info.dofs_mass_block_start[i_d_start] == i_d_start:
            n_dofs_block = rigid_info.dofs_mass_block_end[i_d_start] - i_d_start
            if qd.static(rigid_config.is_mass_matrix_in_shared):
                func_mass_mat_assemble_block_shared(
                    tid,
                    i_d_start,
                    i_b,
                    n_dofs_block,
                    sh_mass_mat=None,
                    dyn_state=dyn_state,
                    dyn_info=dyn_info,
                    rigid_info=rigid_info,
                    rigid_config=rigid_config,
                    implicit_damping=implicit_damping,
                    stage_mass_mat=False,
                    block_dim=BLOCK_DIM,
                )
            else:
                n_lower_tri = n_dofs_block * (n_dofs_block + 1) // 2
                for i_chunk_ in range((n_lower_tri + BLOCK_DIM - 1) // BLOCK_DIM):
                    i_flat = i_chunk_ * BLOCK_DIM + tid
                    if i_flat < n_lower_tri:
                        # See func_mass_mat_assemble_block_shared
                        i_d_, j_d_ = func_linear_to_lower_tri(i_flat)
                        i_d = i_d_start + i_d_
                        j_d = i_d_start + j_d_
                        M_ij = dyn_state.dofs.f_ang[i_d, i_b].dot(dyn_state.dofs.cdof_ang[j_d, i_b])
                        M_ij = M_ij + dyn_state.dofs.f_vel[i_d, i_b].dot(dyn_state.dofs.cdof_vel[j_d, i_b])
                        M_ij = M_ij * rigid_info.mass_parent_mask[i_d, j_d]
                        rigid_info.mass_mat[i_d, j_d, i_b] = M_ij
                        if i_d_ != j_d_:
                            rigid_info.mass_mat[j_d, i_d, i_b] = M_ij


@qd.func
def func_mass_mat_assemble_dof(
    i_d: int,
    i_b: int,
    dyn_state: DynState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_diagonal_only: qd.template() = False,
):
    """Write the row of one dof in its mass block up to the diagonal, mirroring each entry onto its column.

    Each entry is written by one thread alone, the row of its lower triangle, and none is read back, so the rows of a
    tree run in parallel and so does their reverse. The blocks partition the dof range of the trees (see
    dofs_mass_block_start in rigid/data.py), so the padding slot of a scene without dofs gets an empty row. A dof whose
    mass matrix is left unassembled is skipped (see func_mass_mat_add_diag).
    """
    is_awake = True
    if qd.static(rigid_config.use_hibernation):
        is_awake = not dyn_state.dofs.is_hibernated[i_d, i_b]
    if func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config):
        j_d_start = i_d
        if qd.static(not is_diagonal_only):
            j_d_start = rigid_info.dofs_mass_block_start[i_d]
        for j_d in range(j_d_start, qd.min(i_d + 1, rigid_info.dofs_mass_block_end[i_d])):
            M_ij = (
                dyn_state.dofs.f_ang[i_d, i_b].dot(dyn_state.dofs.cdof_ang[j_d, i_b])
                + dyn_state.dofs.f_vel[i_d, i_b].dot(dyn_state.dofs.cdof_vel[j_d, i_b])
            ) * rigid_info.mass_parent_mask[i_d, j_d]
            rigid_info.mass_mat[i_d, j_d, i_b] = M_ij
            if j_d != i_d:
                rigid_info.mass_mat[j_d, i_d, i_b] = M_ij


@qd.func
def func_compute_mass_matrix_and_link_force(
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    assembly: qd.template(),
    implicit_damping: qd.template(),
    is_backward: qd.template(),
):
    """Assemble the mass matrix of every environment, and the force of every link summed over the subtree it carries.

    Both quantities fold from the leaves up to the root, so they share one walk. The link forces take the bias
    accelerations of the links, which must be up to date (see func_update_acc). The mass matrix is assembled where
    assembly selects it (see MASS_MAT_ASSEMBLY).

    func_compute_mass_matrix_masked assembles the mass matrix alone, of a subset of the environments, out of the same
    per-index functions. The step advances every environment and takes this one: a selection reaches a kernel as an
    array argument, which has to be wrapped on every launch, and the step is launched twice per substep.
    """
    # The level sweep starts each link from its own inertia and force itself
    if qd.static(is_backward or not rigid_config.enable_level_sweep):
        qd.loop_config(name="crb_initialize", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.links.pos))):
            func_crb_initialize(i_l, i_b, dyn_state, rigid_info, rigid_config)
            func_link_force_initialize(i_l, i_b, dyn_state, rigid_info, rigid_config)

    if qd.static(rigid_config.enable_tree_factor):
        qd.loop_config(name="tree_inertia", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_t, i_b in qd.ndrange(
            rigid_info.trees_root_idx.shape[0], dyn_state.links.pos.shape[1], axes=qd.static(eoa(dyn_state.links.pos))
        ):
            is_awake = func_is_awake_tree(i_t, i_b, dyn_state, rigid_info, rigid_config)
            if func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config):
                func_update_tree_inertia(i_t, i_b, dyn_state, dyn_info, rigid_info, rigid_config)

    # The level sweep syncs the lanes of a block, which autodiff cannot reverse, so its reverse goes through the walk of
    # one thread per root (see kernel_forward_dynamics_without_qacc)
    if qd.static(rigid_config.enable_level_sweep and not is_backward):
        func_sweep_links_by_level(
            dyn_state,
            dyn_info,
            rigid_info,
            rigid_config,
            sweep_pass=LINK_SWEEP_PASS.INERTIA_FORCE_FOLD,
            update_cacc=False,
        )
    else:
        qd.loop_config(name="crb", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_r, i_b in qd.ndrange(
            rigid_info.roots_link_idx.shape[0], dyn_state.links.pos.shape[1], axes=qd.static(eoa(dyn_state.links.pos))
        ):
            func_crb_fold(
                i_r, i_b, dyn_state, dyn_info, rigid_info, rigid_config, fold_link_force=True, is_backward=is_backward
            )

    # The fused mass factor assembles the matrix itself (see func_factor_mass)
    is_diagonal_only = qd.static(assembly == MASS_MAT_ASSEMBLY.DIAGONAL)
    if qd.static(
        is_diagonal_only or (assembly == MASS_MAT_ASSEMBLY.ASSEMBLE and not rigid_config.enable_fused_smooth_acc_solve)
    ):
        # The assembly in shared memory computes the forces and the diagonal terms along. The reverse of a
        # differentiable scene reads the forces though.
        if qd.static(rigid_config.requires_grad or is_diagonal_only or not rigid_config.enable_shared_mass_assembly):
            qd.loop_config(name="mass_mat", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
            for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.links.pos))):
                func_mass_mat_force(i_l, i_b, dyn_state, dyn_info, rigid_info, rigid_config)

        # The cooperative assembly syncs the lanes of a block, which autodiff cannot reverse, so its reverse goes
        # through the rows of one thread each (see kernel_forward_dynamics_without_qacc)
        if qd.static(rigid_config.enable_cooperative_constraint_kernels and not (is_backward or is_diagonal_only)):
            BLOCK_DIM = qd.static(32)
            n_trees = rigid_info.trees_root_idx.shape[0]
            qd.loop_config(name="mass_mat_assemble", block_dim=BLOCK_DIM)
            # FIXME: quadrants#1223 - 3D ndrange unpacks outer-to-inner with signed floor-div, inflating register usage.
            for i_bt, tid in qd.ndrange(dyn_state.links.pos.shape[1] * n_trees, BLOCK_DIM):
                i_b, i_t = i_bt // n_trees, i_bt % n_trees
                is_awake = func_is_awake_tree(i_t, i_b, dyn_state, rigid_info, rigid_config)
                if func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config):
                    func_mass_mat_assemble_tree_cooperative(
                        tid, i_t, i_b, dyn_state, dyn_info, rigid_info, rigid_config, implicit_damping, BLOCK_DIM
                    )
        else:
            qd.loop_config(
                name="mass_mat_assemble", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
            )
            for i_d, i_b in qd.ndrange(*dyn_state.dofs.f_ang.shape, axes=qd.static(eoa(dyn_state.dofs.f_ang))):
                func_mass_mat_assemble_dof(i_d, i_b, dyn_state, rigid_info, rigid_config, is_diagonal_only)

        if qd.static(is_backward or is_diagonal_only or not rigid_config.enable_shared_mass_assembly):
            qd.loop_config(name="armature", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
            for i_d, i_b in qd.ndrange(*dyn_state.dofs.f_ang.shape, axes=qd.static(eoa(dyn_state.dofs.f_ang))):
                func_mass_mat_add_diag(
                    i_d, i_b, dyn_state, dyn_info, rigid_info, rigid_config, implicit_damping, is_backward
                )


@qd.func
def func_compute_mass_matrix_masked(
    envs_idx: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    implicit_damping: qd.template(),
    is_backward: qd.template(),
):
    """Assemble the mass matrix of the given environments, of every kinematic tree.

    The matrix lacks the terms the integrator adds, and the sleeping trees of these environments are assembled anew by
    the next substep (see is_hibernated_mass_mat_updated in rigid/data.py). See func_compute_mass_matrix_and_link_force.
    """
    # Unsetting the flag first makes this pass assemble the sleeping trees too
    if qd.static(rigid_config.use_hibernation):
        for i_b_ in range(envs_idx.shape[0]):
            i_b = envs_idx[i_b_]
            rigid_info.is_hibernated_mass_mat_updated[i_b] = False

    qd.loop_config(name="crb_initialize", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_l, i_b_ in qd.ndrange(
        dyn_state.links.pos.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.pos))
    ):
        func_crb_initialize(i_l, envs_idx[i_b_], dyn_state, rigid_info, rigid_config)

    if qd.static(rigid_config.enable_tree_factor):
        qd.loop_config(name="tree_inertia", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_t, i_b_ in qd.ndrange(
            rigid_info.trees_root_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.pos))
        ):
            i_b = envs_idx[i_b_]
            is_awake = func_is_awake_tree(i_t, i_b, dyn_state, rigid_info, rigid_config)
            if func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config):
                func_update_tree_inertia(i_t, i_b, dyn_state, dyn_info, rigid_info, rigid_config)

    qd.loop_config(name="crb", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_r, i_b_ in qd.ndrange(
        rigid_info.roots_link_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.pos))
    ):
        func_crb_fold(
            i_r,
            envs_idx[i_b_],
            dyn_state,
            dyn_info,
            rigid_info,
            rigid_config,
            fold_link_force=False,
            is_backward=is_backward,
        )

    if qd.static(rigid_config.requires_grad or not rigid_config.enable_shared_mass_assembly):
        qd.loop_config(name="mass_mat", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_l, i_b_ in qd.ndrange(
            dyn_state.links.pos.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.pos))
        ):
            func_mass_mat_force(i_l, envs_idx[i_b_], dyn_state, dyn_info, rigid_info, rigid_config)

    # See func_compute_mass_matrix_and_link_force
    if qd.static(rigid_config.enable_cooperative_constraint_kernels and not is_backward):
        BLOCK_DIM = qd.static(32)
        n_trees = rigid_info.trees_root_idx.shape[0]
        qd.loop_config(name="mass_mat_assemble", block_dim=BLOCK_DIM)
        for i_bt, tid in qd.ndrange(envs_idx.shape[0] * n_trees, BLOCK_DIM):
            i_b, i_t = envs_idx[i_bt // n_trees], i_bt % n_trees
            is_awake = func_is_awake_tree(i_t, i_b, dyn_state, rigid_info, rigid_config)
            if func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config):
                func_mass_mat_assemble_tree_cooperative(
                    tid, i_t, i_b, dyn_state, dyn_info, rigid_info, rigid_config, implicit_damping, BLOCK_DIM
                )
    else:
        qd.loop_config(name="mass_mat_assemble", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_d, i_b_ in qd.ndrange(
            dyn_state.dofs.f_ang.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.dofs.f_ang))
        ):
            func_mass_mat_assemble_dof(i_d, envs_idx[i_b_], dyn_state, rigid_info, rigid_config)

    if qd.static(is_backward or not rigid_config.enable_shared_mass_assembly):
        qd.loop_config(name="armature", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_d, i_b_ in qd.ndrange(
            dyn_state.dofs.f_ang.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.dofs.f_ang))
        ):
            i_b = envs_idx[i_b_]
            func_mass_mat_add_diag(
                i_d, i_b, dyn_state, dyn_info, rigid_info, rigid_config, implicit_damping, is_backward
            )


@qd.func
def func_has_implicit_damping_tree(i_t: int, i_b: int, dyn_state: DynState, rigid_info: RigidInfo):
    """Whether the mass factor of kinematic tree i_t of env i_b takes an implicit damping term.

    A dof with a nonzero implicit damping coefficient adds one (see damping_implicit in rigid/data.py). The tree factors
    as a whole (its blocks partition its dofs), so a damped dof anywhere in it, in an attached child entity included,
    gives the whole tree its damped factor. A tree without any keeps its smooth factor in the implicit damping pass.
    """
    EPS = rigid_info.EPS[None]
    has_damping = False
    i_d_start = rigid_info.trees_dof_start[i_t]
    for i_d in range(i_d_start, i_d_start + rigid_info.trees_n_dofs[i_t]):
        if qd.abs(dyn_state.dofs.damping_implicit[i_d, i_b]) > EPS:
            has_damping = True
    return has_damping


@qd.func
def func_link_last_dof(i_l: int, i_b: int, dyn_info: DynInfo, rigid_config: qd.template()) -> int:
    """Return the last dof on the chain of one link, -1 if the link is static.

    It belongs to the nearest link holding a dof, the link itself included.
    """
    i_d = -1
    j_l = i_l
    for _ in range(i_l + 1):
        J_l = [j_l, i_b] if qd.static(rigid_config.batch_links_info) else j_l
        if dyn_info.links.dof_end[J_l] > dyn_info.links.dof_start[J_l]:
            i_d = dyn_info.links.dof_end[J_l] - 1
            break
        j_l = dyn_info.links.parent_idx[J_l]
        if j_l < 0:
            break
    return i_d


@qd.func
def func_dof_motion(i_d: int, i_b: int, dyn_state: DynState, rigid_info: RigidInfo):
    """Return the angular and linear velocity that a unit velocity of one dof gives its link, about the origin of the
    link."""
    i_l = rigid_info.dofs_link_idx[i_d]
    dof_ang = dyn_state.dofs.cdof_ang[i_d, i_b]
    offset = dyn_state.links.pos[i_l, i_b] - dyn_state.links.root_COM[i_l, i_b]
    return dof_ang, dyn_state.dofs.cdof_vel[i_d, i_b] + dof_ang.cross(offset)


@qd.func
def func_has_link_inertia(i_d: int, rigid_info: RigidInfo) -> bool:
    """Only the last dof on a link carries its inertia and the forces applied to it."""
    is_last = i_d + 1 == rigid_info.dofs_link_idx.shape[0]
    if not is_last:
        is_last = rigid_info.dofs_link_idx[i_d] != rigid_info.dofs_link_idx[i_d + 1]
    return is_last


@qd.func
def func_parent_offset(i_d: int, i_d_parent: int, i_b: int, dyn_state: DynState, rigid_info: RigidInfo):
    """Shift between the two dof origins, skipping any intervening fixed links."""
    i_l = rigid_info.dofs_link_idx[i_d]
    i_l_parent = rigid_info.dofs_link_idx[i_d_parent]
    return dyn_state.links.pos[i_l, i_b] - dyn_state.links.pos[i_l_parent, i_b]


@qd.func
def func_load_link_inertia_sqrt(i_d: int, i_b: int, rigid_info: RigidInfo):
    """Expand the ten entries of the upper Cholesky factor of a rigid body into its spatial form."""
    inertia_sqrt = rigid_info.dofs_inertia_sqrt[i_d, i_b]
    tri = qd.Matrix.zero(gs.qd_float, 6, 6)
    tri[0:3, 0:3] = inertia_sqrt[0] * qd.Matrix.identity(gs.qd_float, 3)
    tri[0:3, 3:6] = gu.qd_vec_to_skew(inertia_sqrt[1:4])
    for i in qd.static(range(3)):
        for j in qd.static(range(i, 3)):
            tri[i + 3, j + 3] = inertia_sqrt[qd.static(4 + 3 * i - i * (i + 1) // 2 + j)]
    return tri


@qd.func
def func_load_inertia_sqrt(i_d: int, i_b: int, factors: qd.Tensor):
    """Read the upper triangle of a spatial inertia factor."""
    tri = qd.Matrix.zero(gs.qd_float, 6, 6)
    for i in qd.static(range(6)):
        for j in qd.static(range(i, 6)):
            i_upper = qd.static(i * 6 - i * (i + 1) // 2 + j)
            tri[i, j] = factors[i_d, i_b][i_upper]
    return tri


@qd.func
def func_store_inertia_sqrt(i_d: int, i_b: int, tri: qd.types.matrix(6, 6), factors: qd.Tensor):
    """Write the upper triangle of a spatial inertia factor."""
    for i in qd.static(range(6)):
        for j in qd.static(range(i, 6)):
            i_upper = qd.static(i * 6 - i * (i + 1) // 2 + j)
            factors[i_d, i_b][i_upper] = tri[i, j]


@qd.func
def func_eliminate_tree(
    i_t: int,
    i_b: int,
    i_d_cut: int,
    dyn_state: DynState,
    constraint_state: qd.template(),
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_mass: qd.template(),
    implicit_damping: qd.template(),
    fold: bool = False,
):
    """Eliminate a tree from its leaves up, keeping the factor in registers along consecutive edges.

    Each dof adds R^T R - force force^T / pivot to its parent's articulated-body inertia. Here force is R^T R s for the
    motion axis s, and pivot is the inertia s^T R^T R s plus the diagonal term of that dof.

    For a Hessian factor the same sweep reduces the gradient and returns its squared preconditioned norm. On a serial
    chain the full gradient equals the reduced one plus the projection of all reactions removed by the eliminations
    below this joint. Accumulate just these reactions so the two gradients agree even when large local forces balance to
    a small residual.
    """
    i_d_start = rigid_info.trees_dof_start[i_t]
    n_dofs = rigid_info.trees_n_dofs[i_t]
    aba_sqrt = qd.Matrix.zero(gs.qd_float, 6, 6)
    rz = gs.qd_float(0.0)
    balance_sq = gs.qd_float(0.0)
    carry = qd.Vector.zero(gs.qd_float, 6)
    reaction_sum = qd.Vector.zero(gs.qd_float, 6)
    i_d_parent = -1
    for i_d_ in range(n_dofs):
        i_d = i_d_start + n_dofs - 1 - i_d_
        if i_d_parent != i_d:
            aba_sqrt = func_load_inertia_sqrt(i_d, i_b, rigid_info.dofs_aba_inertia_sqrt)
        diag = gs.qd_float(0.0)
        if qd.static(is_mass):
            diag = func_dof_diag(i_d, i_b, dyn_state, dyn_info, rigid_info, rigid_config, implicit_damping)
        else:
            diag = rigid_info.dofs_aba_pivot[i_d, i_b]
            if i_d == i_d_cut:
                func_store_inertia_sqrt(i_d, i_b, aba_sqrt, rigid_info.dofs_aba_inertia_sqrt)
        dof_ang, dof_vel = func_dof_motion(i_d, i_b, dyn_state, rigid_info)
        momentum = aba_sqrt[:, 0:3] @ dof_vel + aba_sqrt[:, 3:6] @ dof_ang
        pivot = momentum.norm_sqr() + diag
        force = aba_sqrt.transpose() @ momentum
        rigid_info.dofs_aba_force[i_d, i_b] = force
        rigid_info.dofs_aba_pivot[i_d, i_b] = pivot
        if qd.static(is_mass):
            rigid_info.mass_mat_D_inv[i_d, i_b] = 1.0 / pivot
        else:
            link_force = carry
            if func_has_link_inertia(i_d, rigid_info):
                link_force = rigid_info.dofs_link_force[i_d, i_b] + carry
                rigid_info.dofs_link_force[i_d, i_b] = qd.Vector.zero(gs.qd_float, 6)
            # Apply the articulated reduction to each local force before it is summed into the full gradient.
            # Subtracting two subtree sums loses the residual on a light link.
            joint_force = constraint_state.grad[i_d, i_b] + dof_vel.dot(link_force[0:3]) + dof_ang.dot(link_force[3:6])
            x = joint_force / pivot
            reaction = force * x
            if fold:
                constraint_state.grad[i_d, i_b] = (
                    joint_force + dof_vel.dot(reaction_sum[0:3]) + dof_ang.dot(reaction_sum[3:6])
                )
                reaction_sum = reaction_sum + reaction
            link_force = link_force - reaction
            carry = func_pass_link_force(i_d, i_b, link_force, dyn_state, rigid_info)
            constraint_state.cg_grad_prev[i_d, i_b] = x
            if qd.static(rigid_config.enable_elliptic_friction and not rigid_config.enable_mujoco_compatibility):
                # Squared size of the two forces in the balance g = M a - J^T f - qf_smooth, in units of energy using
                # each joint pivot as its inertia.
                load = dyn_state.dofs.qf_smooth[i_d, i_b]
                g = constraint_state.grad[i_d, i_b]
                balance_sq = balance_sq + (load**2 + (load + g) ** 2) / pivot
            rz = rz + pivot * x * x
        i_d_parent = rigid_info.dofs_parent_idx[i_d]
        if i_d_parent >= 0:
            # At the root of a long chain fp32 loses the remaining inertia as a difference of inertias. Reflect the rows
            # of the factor instead (Householder) and merge them with the parent by the same construction.
            aba_sqrt = aba_sqrt - momentum.outer_product(force) / (pivot + qd.sqrt(pivot * diag))
            if func_has_link_inertia(i_d_parent, rigid_info):
                offset = func_parent_offset(i_d, i_d_parent, i_b, dyn_state, rigid_info)
                if qd.static(not is_mass):
                    if fold:
                        reaction_sum[3:6] = reaction_sum[3:6] + offset.cross(reaction_sum[0:3])
                aba_sqrt[:, 3:6] = aba_sqrt[:, 3:6] - aba_sqrt[:, 0:3] @ gu.qd_vec_to_skew(offset)
                parent_sqrt = func_load_inertia_sqrt(i_d_parent, i_b, rigid_info.dofs_aba_inertia_sqrt)
                aba_sqrt = gu.qd_append_rows_to_triangular(parent_sqrt, aba_sqrt)
                if i_d_parent != i_d - 1:
                    func_store_inertia_sqrt(i_d_parent, i_b, aba_sqrt, rigid_info.dofs_aba_inertia_sqrt)
    return rz, balance_sq


@qd.func
def func_update_tree_inertia(
    i_t: int, i_b: int, dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Compute the inertia of the links of one kinematic tree (see dofs_inertia_sqrt in rigid/data.py)."""
    i_l_root = rigid_info.trees_root_idx[i_t]
    for i_l in range(i_l_root, rigid_info.trees_link_end[i_t]):
        if rigid_info.links_tree_idx[i_l] == i_t:
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            i_d = func_link_last_dof(i_l, i_b, dyn_info, rigid_config)
            i_l_dof = rigid_info.dofs_link_idx[i_d]
            quat = dyn_state.links.quat[i_l, i_b]
            offset = (
                dyn_state.links.pos[i_l, i_b]
                - dyn_state.links.pos[i_l_dof, i_b]
                + gu.qd_transform_by_quat(dyn_info.links.inertial_pos[I_l], quat)
            )
            rot = gu.qd_quat_to_R(
                gu.qd_transform_quat_by_quat(dyn_info.links.inertial_quat[I_l], quat), rigid_info.EPS[None]
            )
            # Rotating the Cholesky factor of the rotational inertia keeps the relative accuracy of its smallest moment,
            # which rotating the inertia itself loses to the largest one. The inertia is stored rounded and may be
            # singular, hence the lower bound on the pivots.
            inertia = dyn_info.links.inertial_i[I_l]
            rot_sqrt = qd.Matrix.zero(gs.qd_float, 3, 3)
            for i in qd.static(range(3)):
                for j in qd.static(range(i, 3)):
                    entry = inertia[i, j]
                    for k in qd.static(range(i)):
                        entry = entry - rot_sqrt[k, i] * rot_sqrt[k, j]
                    if qd.static(j == i):
                        rot_sqrt[i, i] = qd.sqrt(qd.max(entry, 0.0))
                    elif rot_sqrt[i, i] > 0.0:
                        rot_sqrt[i, j] = entry / rot_sqrt[i, i]
            rot_sqrt = rot_sqrt @ rot.transpose()

            # The rows of the link: its mass moving at the velocity of its center of mass, then its rotational inertia.
            # A link fixed to the one holding the dof, which comes first, adds the rows found so far for that dof.
            mass_sqrt = qd.sqrt(dyn_info.links.inertial_mass[I_l])
            tri_sqrt = qd.Matrix.zero(gs.qd_float, 6, 6)
            tri_sqrt[0:3, 0:3] = mass_sqrt * qd.Matrix.identity(gs.qd_float, 3)
            tri_sqrt[0:3, 3:6] = -mass_sqrt * gu.qd_vec_to_skew(offset)
            rows = qd.Matrix.zero(gs.qd_float, 6, 6)
            rows[3:6, 3:6] = rot_sqrt
            if i_l_dof != i_l:
                rows[0:3, :] = tri_sqrt[0:3, :]
                tri_sqrt = func_load_link_inertia_sqrt(i_d, i_b, rigid_info)
            tri_sqrt = gu.qd_append_rows_to_triangular(tri_sqrt, rows)
            rigid_info.dofs_inertia_sqrt[i_d, i_b][0] = tri_sqrt[0, 0]
            for i in qd.static(range(3)):
                rigid_info.dofs_inertia_sqrt[i_d, i_b][1 + i] = tri_sqrt[
                    qd.static((i + 2) % 3), qd.static(3 + (i + 1) % 3)
                ]
                for j in qd.static(range(i, 3)):
                    rigid_info.dofs_inertia_sqrt[i_d, i_b][qd.static(4 + 3 * i - i * (i + 1) // 2 + j)] = tri_sqrt[
                        i + 3, j + 3
                    ]


@qd.func
def func_is_tree_factored(
    i_t: int,
    i_b: int,
    dyn_state: DynState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    implicit_damping: qd.template(),
):
    """Whether a pass over the mass matrix factors one kinematic tree.

    The pass adding the implicit damping takes the trees that carry some alone.
    """
    is_awake = func_is_awake_tree(i_t, i_b, dyn_state, rigid_info, rigid_config)
    is_factored = func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config)
    if qd.static(implicit_damping):
        if is_factored:
            is_factored = func_has_implicit_damping_tree(i_t, i_b, dyn_state, rigid_info)
    return is_factored


@qd.func
def func_factor_mass_tree_aba(
    i_t: int,
    i_b: int,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    implicit_damping: qd.template(),
    is_damping_assembled: qd.template(),
):
    """Eliminate the dofs of one kinematic tree of the mass matrix, on a single thread.

    With the rows of func_factor_mass_row_aba, it gives the factor func_factor_mass_tree does, in O(n_dofs *
    depth) instead of O(n_dofs * depth^2), from the inertia of the links instead of the assembled matrix (see
    dofs_aba_inertia_sqrt in rigid/data.py). is_damping_assembled tells whether that matrix holds the implicit damping.
    """
    if func_is_tree_factored(i_t, i_b, dyn_state, rigid_info, rigid_config, implicit_damping):
        i_d_tree_start = rigid_info.trees_dof_start[i_t]
        i_d_tree_end = i_d_tree_start + rigid_info.trees_n_dofs[i_t]
        for i_d in range(i_d_tree_start, i_d_tree_end):
            if func_has_link_inertia(i_d, rigid_info):
                tri_sqrt = func_load_link_inertia_sqrt(i_d, i_b, rigid_info)
                func_store_inertia_sqrt(i_d, i_b, tri_sqrt, rigid_info.dofs_aba_inertia_sqrt)
        func_eliminate_tree(
            i_t,
            i_b,
            i_d_cut=-1,
            dyn_state=dyn_state,
            constraint_state=None,
            dyn_info=dyn_info,
            rigid_info=rigid_info,
            rigid_config=rigid_config,
            is_mass=True,
            implicit_damping=qd.static(implicit_damping or is_damping_assembled),
        )


@qd.func
def func_factor_mass_row_aba(
    i_d: int,
    i_b: int,
    dyn_state: DynState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    implicit_damping: qd.template(),
):
    """Write the row of one dof in the factor of the mass matrix, from the elimination of its kinematic tree."""
    i_l = rigid_info.dofs_link_idx[i_d]
    i_t = rigid_info.links_tree_idx[i_l]
    is_factored = False
    if i_t >= 0:
        is_factored = func_is_tree_factored(i_t, i_b, dyn_state, rigid_info, rigid_config, implicit_damping)
    if is_factored:
        i_d_block_start = rigid_info.dofs_mass_block_start[i_d]
        for j_d in range(i_d_block_start, i_d):
            rigid_info.mass_mat_L[i_d, j_d, i_b] = 0.0
        rigid_info.mass_mat_L[i_d, i_d, i_b] = 1.0
        # The motions of the dofs are all known about the center of mass of the root, where one force serves the chain
        offset = dyn_state.links.pos[i_l, i_b] - dyn_state.links.root_COM[i_l, i_b]
        force = rigid_info.dofs_aba_force[i_d, i_b] * rigid_info.mass_mat_D_inv[i_d, i_b]
        force_vel = force[0:3]
        force_ang = force[3:6] + offset.cross(force_vel)
        j_d = rigid_info.dofs_parent_idx[i_d]
        for _ in range(i_d):
            if j_d < i_d_block_start:
                break
            cdof_ang = dyn_state.dofs.cdof_ang[j_d, i_b]
            cdof_vel = dyn_state.dofs.cdof_vel[j_d, i_b]
            rigid_info.mass_mat_L[i_d, j_d, i_b] = cdof_ang.dot(force_ang) + cdof_vel.dot(force_vel)
            j_d = rigid_info.dofs_parent_idx[j_d]


@qd.func
def func_pass_link_force(i_d: int, i_b: int, force: qd.types.vector(6), dyn_state: DynState, rigid_info: RigidInfo):
    """Shift a child's force to its parent on the reverse sweep.

    The next iteration consumes the force directly on a chain. A branch ending elsewhere adds its contribution to
    the parent's field, in the same descending order as the sweep.
    """
    carry = qd.Vector.zero(gs.qd_float, 6)
    i_d_parent = rigid_info.dofs_parent_idx[i_d]
    if i_d_parent >= 0:
        offset = func_parent_offset(i_d, i_d_parent, i_b, dyn_state, rigid_info)
        force[3:6] = force[3:6] + offset.cross(force[0:3])
        if i_d_parent == i_d - 1:
            carry = force
        else:
            rigid_info.dofs_link_force[i_d_parent, i_b] = rigid_info.dofs_link_force[i_d_parent, i_b] + force
    return carry


@qd.func
def func_solve_tree(
    i_t: int,
    i_b: int,
    rhs: qd.Tensor,
    out: qd.Tensor,
    dyn_state: DynState,
    rigid_info: RigidInfo,
    has_link_force: qd.template(),
) -> float:
    """Solve for the acceleration of the dofs of one kinematic tree under given forces, once its dofs are eliminated.

    It solves for out under the forces rhs, which may be the same array (see func_eliminate_tree). has_link_force selects
    whether the links push back with the forces in dofs_link_force. The reverse sweep adds the forces at a
    branch through that field and passes the force on consecutive edges directly to the next iteration.

    Returns the dot product of out with the net force of the dofs, that is rhs less what the links push back with.
    """
    i_d_start = rigid_info.trees_dof_start[i_t]
    n_dofs = rigid_info.trees_n_dofs[i_t]
    if qd.static(not has_link_force):
        for i_d in range(i_d_start, i_d_start + n_dofs):
            if func_has_link_inertia(i_d, rigid_info):
                rigid_info.dofs_link_force[i_d, i_b] = qd.Vector.zero(gs.qd_float, 6)
    force_dot_acc = func_reduce_tree(i_t, i_b, rhs, out, dyn_state, constraint_state=None, rigid_info=rigid_info)
    func_expand_tree(
        i_t, i_b, out, out, dyn_state, constraint_state=None, dyn_info=None, rigid_info=rigid_info, rigid_config=None
    )
    return force_dot_acc


@qd.func
def func_reduce_tree(
    i_t: int,
    i_b: int,
    rhs: qd.Tensor,
    out: qd.Tensor,
    dyn_state: DynState,
    constraint_state: qd.template(),
    rigid_info: RigidInfo,
    sweep: qd.template() = None,
) -> float:
    """Apply D^-1 L^-T for the tree factor L^T D L and return the squared D-norm of the result.

    For preconditioned conjugate gradients (PCG), the initial pass reduces the gradient. Later passes subtract alpha
    times the reduced Hessian product from the residual in out. The product holds applied forces, whereas the direct
    mass solve subtracts the bias forces of the links. The sign of the reverse sweep follows that convention.
    """
    is_pcg = qd.static(isinstance(sweep, qd.Struct))
    is_lift = False
    i_d_explicit_start = -1
    i_d_start = rigid_info.trees_dof_start[i_t]
    n_dofs = rigid_info.trees_n_dofs[i_t]
    if qd.static(is_pcg):
        # The lift has no source beyond the last cross-tree row. A backward sweep of those descendants would propagate
        # zero, including through their fixed contacts.
        is_lift = sweep.is_on_long and sweep.is_coupled
        i_d_explicit_start = sweep.i_d_explicit_start
        if is_lift:
            n_dofs = sweep.i_d_explicit_end - i_d_start
    force_dot_acc = gs.qd_float(0.0)
    carry = qd.Vector.zero(gs.qd_float, 6)
    for i_d_ in range(n_dofs):
        i_d = i_d_start + n_dofs - 1 - i_d_
        dof_ang, dof_vel = func_dof_motion(i_d, i_b, dyn_state, rigid_info)
        force = carry
        if (not is_lift or i_d >= i_d_explicit_start) and func_has_link_inertia(i_d, rigid_info):
            force = rigid_info.dofs_link_force[i_d, i_b] + carry
        joint_force = gs.qd_float(0.0)
        if qd.static(is_pcg):
            if not is_lift:
                if sweep.is_recomputing:
                    # During residual replacement the link loads hold H x. Reduce H x - g with the same sign as a
                    # product, then negate its reduced coordinates.
                    joint_force = constraint_state.mv[i_d, i_b] - rhs[i_d, i_b]
                elif not sweep.has_direction:
                    joint_force = rhs[i_d, i_b]
                else:
                    joint_force = constraint_state.mv[i_d, i_b]
            joint_force = joint_force + dof_vel.dot(force[0:3]) + dof_ang.dot(force[3:6])
        else:
            joint_force = rhs[i_d, i_b] - dof_vel.dot(force[0:3]) - dof_ang.dot(force[3:6])
        pivot = rigid_info.dofs_aba_pivot[i_d, i_b]
        x = joint_force / pivot
        if qd.static(is_pcg):
            force = force - rigid_info.dofs_aba_force[i_d, i_b] * x
        else:
            force = force + rigid_info.dofs_aba_force[i_d, i_b] * x
        carry = func_pass_link_force(i_d, i_b, force, dyn_state, rigid_info)
        if qd.static(is_pcg):
            if sweep.is_recomputing:
                x = -x
            elif sweep.has_direction and not is_lift:
                product = x
                x = out[i_d, i_b] - sweep.alpha * product
                if sweep.is_condensed:
                    p_prev = constraint_state.cg_Mgrad_prev[i_d, i_b]
                    constraint_state.mv[i_d, i_b] = product
                    sweep.p_dot_p = sweep.p_dot_p + pivot * p_prev * p_prev
                    sweep.r_dot_p = sweep.r_dot_p + pivot * p_prev * x
            joint_force = pivot * x
        out[i_d, i_b] = x
        if not is_lift:
            force_dot_acc = force_dot_acc + joint_force * x
    return force_dot_acc


@qd.func
def func_expand_dof(
    i_d: int,
    i_b: int,
    p: float,
    acc: qd.types.vector(6),
    dyn_state: DynState,
    rigid_info: RigidInfo,
    sweep: qd.template() = None,
    is_reduced: bool = True,
):
    """Propagate spatial acceleration and recover joint acceleration from a reduced coordinate when needed."""
    is_pcg = qd.static(isinstance(sweep, qd.Struct))
    dof_ang, dof_vel = func_dof_motion(i_d, i_b, dyn_state, rigid_info)
    i_d_parent = rigid_info.dofs_parent_idx[i_d]
    if i_d_parent < 0:
        acc = qd.Vector.zero(gs.qd_float, 6)
    elif i_d_parent != i_d - 1:
        acc = rigid_info.dofs_link_acc[i_d_parent, i_b]
        if qd.static(is_pcg):
            sweep.acc_error = qd.Vector.zero(gs.qd_float, 6)
    is_compensated = False
    if qd.static(is_pcg):
        is_compensated = not is_reduced
    shift = qd.Vector.zero(gs.qd_float, 3)
    if i_d_parent >= 0:
        offset = func_parent_offset(i_d, i_d_parent, i_b, dyn_state, rigid_info)
        omega = acc[3:6]
        if qd.static(is_pcg):
            if is_compensated:
                # The linear error carries over unchanged. Only the angular error acts on the offset
                omega = omega + sweep.acc_error[3:6]
        shift = omega.cross(offset)

    x = p
    if not is_compensated:
        acc[0:3] = acc[0:3] + shift
        shift = qd.Vector.zero(gs.qd_float, 3)
    if is_reduced:
        force = rigid_info.dofs_aba_force[i_d, i_b]
        x = p - force.dot(acc) / rigid_info.dofs_aba_pivot[i_d, i_b]
    motion = qd.Vector.zero(gs.qd_float, 6)
    motion[0:3] = dof_vel * x + shift
    motion[3:6] = dof_ang * x
    updated = acc + motion
    if qd.static(is_pcg):
        if is_compensated:
            # Compensate the explicit residual. A small relative motion between links magnifies the effect of rounding
            # along a chain. In FastTwoSum, updated has the sign of high and updated - high that of low (or either is
            # zero). Using magnitudes keeps fast math from cancelling (high - updated) + low.
            is_acc_larger = qd.abs(acc) >= qd.abs(motion)
            high = qd.select(is_acc_larger, acc, motion)
            low = qd.select(is_acc_larger, motion, acc)
            lost = qd.abs(low) - qd.abs(qd.abs(updated) - qd.abs(high))
            sweep.acc_error = sweep.acc_error + qd.select(low < 0.0, -lost, lost)
    return x, updated


@qd.func
def func_expand_tree(
    i_t: int,
    i_b: int,
    residual: qd.Tensor,
    out: qd.Tensor,
    dyn_state: DynState,
    constraint_state: qd.template(),
    dyn_info: qd.template(),
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    sweep: qd.template() = None,
) -> float:
    """Apply L^-1 to recover joint and link accelerations from the reduced coordinates.

    A coupled solve forms the conjugate direction and starts its Hessian product with the mass terms. An uncoupled solve
    writes the solution directly.
    """
    is_pcg = qd.static(isinstance(sweep, qd.Struct))
    is_expanding_solution = False
    is_coupled = False
    is_on_long = False
    i_d_explicit_start = -1
    curvature = gs.qd_float(0.0)
    i_d_start = rigid_info.trees_dof_start[i_t]
    n_dofs = rigid_info.trees_n_dofs[i_t]
    if qd.static(is_pcg):
        is_on_long = sweep.is_on_long
        is_coupled = sweep.is_coupled
        is_expanding_solution = sweep.is_expanding_solution
        i_d_explicit_start = sweep.i_d_explicit_start
        if is_on_long:
            n_dofs = qd.min(n_dofs, sweep.i_d_cut + 1 - i_d_start)
        sweep.acc_error = qd.Vector.zero(gs.qd_float, 6)
    acc = qd.Vector.zero(gs.qd_float, 6)
    for i_d in range(i_d_start, i_d_start + n_dofs):
        p = residual[i_d, i_b]
        if qd.static(is_pcg):
            if is_expanding_solution:
                p = out[i_d, i_b]
            elif is_coupled:
                if is_on_long:
                    if i_d >= sweep.i_d_explicit_end:
                        p = 0.0
                else:
                    if sweep.has_direction:
                        p = p + sweep.beta * constraint_state.cg_Mgrad_prev[i_d, i_b]
                    constraint_state.cg_Mgrad_prev[i_d, i_b] = p
        x, acc = func_expand_dof(i_d, i_b, p, acc, dyn_state, rigid_info, sweep, is_reduced=not is_expanding_solution)
        link_acc = acc
        if qd.static(is_pcg):
            if is_expanding_solution:
                link_acc = link_acc + sweep.acc_error
        if not is_coupled:
            out[i_d, i_b] = x
        if func_has_link_inertia(i_d, rigid_info):
            # A serial prefix without cross-tree loads never needs a stored acceleration or force
            if not is_on_long or i_d >= i_d_explicit_start:
                rigid_info.dofs_link_acc[i_d, i_b] = link_acc
                if qd.static(is_pcg):
                    if is_on_long:
                        rigid_info.dofs_link_force[i_d, i_b] = qd.Vector.zero(gs.qd_float, 6)
        if qd.static(is_pcg):
            if is_coupled:
                constraint_state.search[i_d, i_b] = x
                link_momentum = qd.Vector.zero(gs.qd_float, 6)
                if func_has_link_inertia(i_d, rigid_info):
                    # Outside the explicit interval a consecutive child left the local factor of mass and fixed contacts
                    # untouched. At the cut it includes the whole tail.
                    tri_sqrt = qd.Matrix.zero(gs.qd_float, 6, 6)
                    if is_on_long and (i_d < i_d_explicit_start or i_d >= sweep.i_d_explicit_end):
                        tri_sqrt = func_load_inertia_sqrt(i_d, i_b, rigid_info.dofs_aba_inertia_sqrt)
                    else:
                        tri_sqrt = func_load_link_inertia_sqrt(i_d, i_b, rigid_info)
                    link_momentum = tri_sqrt @ link_acc
                    if not is_on_long:
                        rigid_info.dofs_link_force[i_d, i_b] = tri_sqrt.transpose() @ link_momentum
                has_implicit_damping = qd.static(rigid_config.integrator == gs.integrator.approximate_implicitfast)
                diag = func_dof_diag(i_d, i_b, dyn_state, dyn_info, rigid_info, rigid_config, has_implicit_damping)
                constraint_state.mv[i_d, i_b] = diag * x
                curvature = curvature + link_momentum.norm_sqr() + diag * x**2
    return curvature


@qd.func
def func_add_tree_bias_force(
    i_t: int, i_b: int, dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Add the force that the links of one kinematic tree take at zero joint acceleration to dofs_link_force."""
    for i_l in range(rigid_info.trees_root_idx[i_t], rigid_info.trees_link_end[i_t]):
        if rigid_info.links_tree_idx[i_l] == i_t:
            i_d = func_link_last_dof(i_l, i_b, dyn_info, rigid_config)
            i_l_dof = rigid_info.dofs_link_idx[i_d]
            offset = dyn_state.links.pos[i_l_dof, i_b] - dyn_state.links.root_COM[i_l, i_b]
            force_ang, force_vel = func_link_force(i_l, i_b, dyn_state)
            force = rigid_info.dofs_link_force[i_d, i_b]
            force[0:3] = force[0:3] + force_vel
            force[3:6] = force[3:6] + force_ang - offset.cross(force_vel)
            rigid_info.dofs_link_force[i_d, i_b] = force


@qd.func
def func_factor_mass_tree_tiled(
    tid: int,
    i_t: int,
    i_b: int,
    dyn_state: DynState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    implicit_damping: qd.template(),
    TileCls: qd.template(),
):
    """Factor the mass blocks of one kinematic tree by streaming tiles through registers, one warp lane's share of it.

    See func_factor_mass_tiled for how the factor the tile primitive produces maps to the one the mass solve
    consumes.
    """
    TILE_DIM = qd.static(rigid_config.cholesky_tile_size)
    EPS = rigid_info.EPS[None]

    # Under implicit damping only the trees carrying a damping term take a new factor, the others keep the smooth one.
    # One lane reads the dofs of the tree, the whole block takes its answer.
    is_awake = func_is_awake_tree(i_t, i_b, dyn_state, rigid_info, rigid_config)
    is_factored = func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config)
    if qd.static(implicit_damping):
        has_damping = 0
        if tid == 0 and is_factored:
            if func_has_implicit_damping_tree(i_t, i_b, dyn_state, rigid_info):
                has_damping = 1
        is_factored = qd.simt.subgroup.broadcast(has_damping, qd.u32(0)) != 0
    if is_factored:
        # Each block owns its own scratch region [i_d_start, i_d_end), disjoint across trees too, so the scatter
        # stays race-free.
        i_d_tree_start = rigid_info.trees_dof_start[i_t]
        i_d_tree_end = i_d_tree_start + rigid_info.trees_n_dofs[i_t]
        for i_d_start in range(i_d_tree_start, i_d_tree_end):
            if rigid_info.dofs_mass_block_start[i_d_start] == i_d_start:
                i_d_end = rigid_info.dofs_mass_block_end[i_d_start]
                n_dofs_block = i_d_end - i_d_start
                n_blocks = (n_dofs_block + TILE_DIM - 1) // TILE_DIM

                # Phase 1: copy the reverse-indexed symmetric M block (+ implicit damping) into the scratch workspace.
                # mass_mat stores the lower triangle of M, so M[i_d_rev_, j_d_rev_] with i_d_rev_ <= j_d_rev_ is read
                # from M[j_d_rev_, i_d_rev_].
                for i_chunk_ in range((n_dofs_block + TILE_DIM - 1) // TILE_DIM):
                    i_d_ = i_chunk_ * TILE_DIM + tid
                    if i_d_ < n_dofs_block:
                        i_d_rev_ = n_dofs_block - 1 - i_d_
                        for j_d_ in range(i_d_ + 1):
                            # i_d_ >= j_d_  =>  i_d_rev_ <= j_d_rev_
                            j_d_rev_ = n_dofs_block - 1 - j_d_
                            M_ij = rigid_info.mass_mat[i_d_start + j_d_rev_, i_d_start + i_d_rev_, i_b]
                            rigid_info.mass_mat_tiled_scratch[i_b, i_d_start + i_d_, i_d_start + j_d_] = M_ij
                            rigid_info.mass_mat_tiled_scratch[i_b, i_d_start + j_d_, i_d_start + i_d_] = M_ij
                        if qd.static(implicit_damping):
                            # Reverse-diagonal slot i_d_ holds M[i_d_rev_, i_d_rev_], damped as the original DOF i_d
                            i_d = i_d_start + i_d_rev_
                            rigid_info.mass_mat_tiled_scratch[i_b, i_d_start + i_d_, i_d_start + i_d_] = (
                                rigid_info.mass_mat_tiled_scratch[i_b, i_d_start + i_d_, i_d_start + i_d_]
                                + dyn_state.dofs.damping_implicit[i_d, i_b] * rigid_info.substep_dt[None]
                            )
                qd.simt.block.sync()

                # Phase 2: blocked Cholesky G_rev G_rev^T = M_rev in the scratch workspace, as the constraint Hessian
                # factor does (see func_assemble_factor_solve_tiled_per_island). The tile ops are warp-synchronous, so
                # the loop needs no sync.
                for k_blk in range(n_blocks):
                    k_blk_lo = i_d_start + k_blk * TILE_DIM
                    k_blk_hi = qd.min(k_blk_lo + TILE_DIM, i_d_end)

                    L_kk = TileCls.eye(dtype=gs.qd_float)  # rows past n_dofs_block stay identity
                    L_kk[:] = rigid_info.mass_mat_tiled_scratch[i_b, k_blk_lo:k_blk_hi, k_blk_lo:k_blk_hi]
                    for j_blk in range(k_blk):
                        j_blk_lo = i_d_start + j_blk * TILE_DIM
                        for j_d_ in range(TILE_DIM):
                            col_kj = rigid_info.mass_mat_tiled_scratch[i_b, k_blk_lo:k_blk_hi, j_blk_lo + j_d_]
                            L_kk -= qd.outer(col_kj, col_kj)
                    # Floor each pivot relative to the row's original diagonal: a pivot carries the inertia of its DOF,
                    # which falls with the fifth power of the link size, so an absolute floor takes over the
                    # factorization below unit scale. The diagonal read here is still the original one - the
                    # left-looking factor writes this block only after the call - and 'eps' is read per lane, so a
                    # per-lane value costs nothing.
                    i_d = k_blk_lo + tid
                    M_ii = gs.qd_float(1.0)
                    if i_d < k_blk_hi:
                        M_ii = rigid_info.mass_mat_tiled_scratch[i_b, i_d, i_d]
                    su.qd_tile_cholesky(
                        L_kk, n_cols=k_blk_hi - k_blk_lo, eps=EPS * qd.max(M_ii, EPS), tile_dim=TILE_DIM
                    )

                    for i_blk in range(k_blk + 1, n_blocks):
                        i_blk_lo = i_d_start + i_blk * TILE_DIM
                        i_blk_hi = qd.min(i_blk_lo + TILE_DIM, i_d_end)

                        L_ik = TileCls.zeros(dtype=gs.qd_float)
                        L_ik[:] = rigid_info.mass_mat_tiled_scratch[i_b, i_blk_lo:i_blk_hi, k_blk_lo:k_blk_hi]
                        for j_blk in range(k_blk):
                            j_blk_lo = i_d_start + j_blk * TILE_DIM
                            for j_d_ in range(TILE_DIM):
                                col_ij = rigid_info.mass_mat_tiled_scratch[i_b, i_blk_lo:i_blk_hi, j_blk_lo + j_d_]
                                col_kj = rigid_info.mass_mat_tiled_scratch[i_b, k_blk_lo:k_blk_hi, j_blk_lo + j_d_]
                                L_ik -= qd.outer(col_ij, col_kj)
                        L_kk.solve_triangular_(L_ik)
                        rigid_info.mass_mat_tiled_scratch[i_b, i_blk_lo:i_blk_hi, k_blk_lo:k_blk_hi] = L_ik

                    rigid_info.mass_mat_tiled_scratch[i_b, k_blk_lo:k_blk_hi, k_blk_lo:k_blk_hi] = L_kk
                qd.simt.block.sync()

                # Phase 3: scatter the LTDL factor of M from G_rev (scratch) into canonical mass_mat_L / mass_mat_D_inv.
                # Reads the scratch, writes the distinct mass_mat_L (no in-place hazard). Only the strict-lower triangle
                # and unit diagonal are meaningful to the solve, the upper triangle is left untouched.
                n_strict_lower_tri = n_dofs_block * (n_dofs_block - 1) // 2
                for i_chunk_ in range((n_strict_lower_tri + TILE_DIM - 1) // TILE_DIM):
                    i_flat = i_chunk_ * TILE_DIM + tid
                    if i_flat < n_strict_lower_tri:
                        i_d_, j_d_ = func_linear_to_lower_tri(i_flat, is_strict=True)
                        i_d_rev_ = n_dofs_block - 1 - i_d_
                        # i_d_ > j_d_  =>  j_d_rev_ > i_d_rev_  (a lower G_rev entry)
                        j_d_rev_ = n_dofs_block - 1 - j_d_
                        numer = rigid_info.mass_mat_tiled_scratch[i_b, i_d_start + j_d_rev_, i_d_start + i_d_rev_]
                        denom = rigid_info.mass_mat_tiled_scratch[i_b, i_d_start + i_d_rev_, i_d_start + i_d_rev_]
                        rigid_info.mass_mat_L[i_d_start + i_d_, i_d_start + j_d_, i_b] = numer / denom

                for i_chunk_ in range((n_dofs_block + TILE_DIM - 1) // TILE_DIM):
                    i_d_ = i_chunk_ * TILE_DIM + tid
                    if i_d_ < n_dofs_block:
                        i_d_rev_ = n_dofs_block - 1 - i_d_
                        denom = rigid_info.mass_mat_tiled_scratch[i_b, i_d_start + i_d_rev_, i_d_start + i_d_rev_]
                        rigid_info.mass_mat_D_inv[i_d_start + i_d_, i_b] = 1.0 / denom**2
                        rigid_info.mass_mat_L[i_d_start + i_d_, i_d_start + i_d_, i_b] = 1.0
                qd.simt.block.sync()


@qd.func
def func_factor_mass_tiled(
    dyn_state: DynState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    implicit_damping: qd.template(),
    TileCls: qd.template(),
):
    """Factor the mass matrix of every environment by streaming tiles through registers (GPU forward only).

    Runs when the mass submatrix of a tree is too large for the shared memory the cooperative factor needs. M is
    block-diagonal per mass block (see dofs_mass_block_start in rigid/data.py), so one warp of TILE_DIM lanes factors
    each block of the tree independently through the same qd.simt.TileNxN blocked Cholesky as the constraint Hessian.

    func_solve_mass_block consumes the LTDL form M = L^T D L (L unit-lower), which comes of eliminating DOFs
    last-to-first, whereas the tile primitive produces the forward Cholesky M = G G^T. So what gets factored is the
    reverse-indexed matrix of each block, M_rev[a, b] = M[n-1-a, n-1-b] with n the block's DOF count, and its factor
    maps back to the LTDL factor of the block as:
      L[i,j] = G_rev[n-1-j, n-1-i] / G_rev[n-1-i, n-1-i]  (i > j),  D_inv[i] = 1 / G_rev[n-1-i, n-1-i]^2,  diag(L) = 1.

    The qd.simt tile ops are env-first while mass_mat_L is canonical env-last (n_dofs, n_dofs, B), so the
    factorization runs in each block's region of the env-first scratch rigid_info.mass_mat_tiled_scratch and is
    scattered into mass_mat_L / mass_mat_D_inv. To avoid a dedicated allocation, that scratch aliases the constraint
    Hessian buffer nt_H (same shape, and free at mass-factor time since the constraint solve only populates it later in
    the step, see nt_H in constraint/data.py). The scratch and mass_mat_L are distinct, so the scatter is race-free.

    func_factor_mass_tiled_masked does the same for a subset of the environments.
    """
    # Reuse the Hessian's tile width; TileCls is dispatched to match it at the call site, so TILE_DIM and the tile
    # class stay consistent for either value. In practice this path only runs for mass blocks exceeding shared memory
    # (total n_dofs > 48), where the rule lands on 32.
    TILE_DIM = qd.static(rigid_config.cholesky_tile_size)

    n_trees = rigid_info.trees_root_idx.shape[0]
    B = rigid_info.mass_mat.shape[2]

    qd.loop_config(name="factor_mass", block_dim=TILE_DIM)
    # FIXME: quadrants#1223 - 3D ndrange unpacks outer-to-inner with signed floor-div, inflating register usage.
    for i_bt, tid in qd.ndrange(B * n_trees, TILE_DIM):
        i_b, i_t = i_bt // n_trees, i_bt % n_trees
        func_factor_mass_tree_tiled(tid, i_t, i_b, dyn_state, rigid_info, rigid_config, implicit_damping, TileCls)


@qd.func
def func_factor_mass_tiled_masked(
    envs_idx: qd.Tensor,
    dyn_state: DynState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    implicit_damping: qd.template(),
    TileCls: qd.template(),
):
    """Factor the mass matrix of the given environments by streaming tiles. See func_factor_mass_tiled."""
    TILE_DIM = qd.static(rigid_config.cholesky_tile_size)

    n_trees = rigid_info.trees_root_idx.shape[0]

    qd.loop_config(name="factor_mass", block_dim=TILE_DIM)
    for i_bt, tid in qd.ndrange(envs_idx.shape[0] * n_trees, TILE_DIM):
        i_b, i_t = envs_idx[i_bt // n_trees], i_bt % n_trees
        func_factor_mass_tree_tiled(tid, i_t, i_b, dyn_state, rigid_info, rigid_config, implicit_damping, TileCls)


@qd.func
def func_factor_mass_tree_global(
    tid: int,
    i_t: int,
    i_b: int,
    dyn_state: DynState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    implicit_damping: qd.template(),
    BLOCK_DIM: qd.template(),
):
    """Factor the mass blocks of one kinematic tree in place in global memory, one thread's share of it.

    Each elimination step updates the trailing submatrix from the pivot row, then scales the pivot row once every lane
    is done reading it, so the parallel per-row updates only ever read it and the result holds whatever the scheduling.
    Gives the same numbers as func_factor_mass_tree, which runs the same elimination on a single thread.
    """
    # Under implicit damping only the trees carrying a damping term take a new factor, the others keep the smooth one.
    # One lane reads the dofs of the tree, the whole block takes its answer.
    is_awake = func_is_awake_tree(i_t, i_b, dyn_state, rigid_info, rigid_config)
    is_factored = func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config)
    if qd.static(implicit_damping):
        has_damping = 0
        if tid == 0 and is_factored:
            if func_has_implicit_damping_tree(i_t, i_b, dyn_state, rigid_info):
                has_damping = 1
        is_factored = qd.simt.subgroup.broadcast(has_damping, qd.u32(0)) != 0
    if is_factored:
        # Factor each mass block of the tree in place in global memory, block-relative so shared indices stay >= 0
        i_d_tree_start = rigid_info.trees_dof_start[i_t]
        i_d_tree_end = i_d_tree_start + rigid_info.trees_n_dofs[i_t]
        for i_d_start in range(i_d_tree_start, i_d_tree_end):
            if rigid_info.dofs_mass_block_start[i_d_start] == i_d_start:
                i_d_end = rigid_info.dofs_mass_block_end[i_d_start]
                n_dofs_block = i_d_end - i_d_start

                # Copy the block's lower triangle into mass_mat_L (+ implicit damping on the diagonal), cooperatively.
                # Restricting to the block makes the factorization cost the sum of per-block cubes instead of the cube
                # of the whole tree.
                for i_chunk_ in range((n_dofs_block + BLOCK_DIM - 1) // BLOCK_DIM):
                    i_d_ = i_chunk_ * BLOCK_DIM + tid
                    if i_d_ < n_dofs_block:
                        i_d = i_d_start + i_d_
                        for j_d in range(i_d_start, i_d + 1):
                            rigid_info.mass_mat_L[i_d, j_d, i_b] = rigid_info.mass_mat[i_d, j_d, i_b]
                        if qd.static(implicit_damping):
                            rigid_info.mass_mat_L[i_d, i_d, i_b] = (
                                rigid_info.mass_mat_L[i_d, i_d, i_b]
                                + dyn_state.dofs.damping_implicit[i_d, i_b] * rigid_info.substep_dt[None]
                            )
                qd.simt.block.sync()

                # In-place LDL^T, eliminating dofs from last to first (matches func_factor_mass_tree).
                for i_d_rev_ in range(n_dofs_block):
                    i_d = i_d_end - i_d_rev_ - 1
                    i_d_ = i_d - i_d_start
                    D_inv = 1.0 / rigid_info.mass_mat_L[i_d, i_d, i_b]
                    if tid == 0:
                        rigid_info.mass_mat_D_inv[i_d, i_b] = D_inv

                    # Phase A: each lane eliminates one column j_d, updating its own row j_d of the trailing submatrix
                    # from the (Schur-updated) pivot row. Distinct rows per lane => no write conflicts, and the pivot
                    # row is only read in this phase => no read/write race on row i_d.
                    for i_chunk_ in range((i_d_ + BLOCK_DIM - 1) // BLOCK_DIM):
                        j_d_ = i_chunk_ * BLOCK_DIM + tid
                        if j_d_ < i_d_:
                            L_ij = rigid_info.mass_mat_L[i_d, i_d_start + j_d_, i_b] * D_inv
                            j_d = i_d_start + j_d_
                            for k_d_ in range(j_d_ + 1):
                                rigid_info.mass_mat_L[j_d, i_d_start + k_d_, i_b] = (
                                    rigid_info.mass_mat_L[j_d, i_d_start + k_d_, i_b]
                                    - L_ij * rigid_info.mass_mat_L[i_d, i_d_start + k_d_, i_b]
                                )
                    qd.simt.block.sync()

                    # Phase B: scale the pivot row into the row of L, once every lane is done reading it.
                    for i_chunk_ in range((i_d_ + BLOCK_DIM - 1) // BLOCK_DIM):
                        j_d_ = i_chunk_ * BLOCK_DIM + tid
                        if j_d_ < i_d_:
                            rigid_info.mass_mat_L[i_d, i_d_start + j_d_, i_b] = (
                                rigid_info.mass_mat_L[i_d, i_d_start + j_d_, i_b] * D_inv
                            )
                    qd.simt.block.sync()

                    # Diagonal coeffs of L are ignored downstream, and set to 1.0 to match the other paths.
                    if tid == 0:
                        rigid_info.mass_mat_L[i_d, i_d, i_b] = 1.0


@qd.func
def func_factor_mass_tree(
    i_t: int,
    i_b: int,
    dyn_state: DynState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    implicit_damping: qd.template(),
):
    """Factor the mass blocks of one kinematic tree on a single thread."""
    # Under implicit damping only the trees carrying a damping term take a new factor, the others keep the smooth one
    if func_is_tree_factored(i_t, i_b, dyn_state, rigid_info, rigid_config, implicit_damping):
        # The blocks partition the dof range of the tree (see dofs_mass_block_start in rigid/data.py), iterated flat
        # with per-DOF block bounds: elimination never leaves a block, so one descending scan over the independent
        # blocks stays exact.
        i_d_tree_start = rigid_info.trees_dof_start[i_t]
        i_d_tree_end = i_d_tree_start + rigid_info.trees_n_dofs[i_t]
        for i_d in range(i_d_tree_start, i_d_tree_end):
            for j_d in range(rigid_info.dofs_mass_block_start[i_d], i_d + 1):
                rigid_info.mass_mat_L[i_d, j_d, i_b] = rigid_info.mass_mat[i_d, j_d, i_b]

            if qd.static(implicit_damping):
                rigid_info.mass_mat_L[i_d, i_d, i_b] = (
                    rigid_info.mass_mat_L[i_d, i_d, i_b]
                    + dyn_state.dofs.damping_implicit[i_d, i_b] * rigid_info.substep_dt[None]
                )

        # FIXME: quadrants#1289 - on CPU, ndarrays reload their pointer after every store of the innermost loop, which
        # blocks its vectorization: this factorization runs about 4x slower without performance mode.
        for i_d_ in range(i_d_tree_end - i_d_tree_start):
            i_d = i_d_tree_end - i_d_ - 1
            i_d_start = rigid_info.dofs_mass_block_start[i_d]
            D_inv = 1.0 / rigid_info.mass_mat_L[i_d, i_d, i_b]
            rigid_info.mass_mat_D_inv[i_d, i_b] = D_inv

            for j_d_ in range(i_d - i_d_start):
                j_d = i_d - j_d_ - 1
                L_ij = rigid_info.mass_mat_L[i_d, j_d, i_b] * D_inv
                for k_d in range(i_d_start, j_d + 1):
                    rigid_info.mass_mat_L[j_d, k_d, i_b] -= L_ij * rigid_info.mass_mat_L[i_d, k_d, i_b]
                rigid_info.mass_mat_L[i_d, j_d, i_b] = L_ij

            # FIXME: Diagonal coeffs of L are ignored in computations, so no need to update them.
            rigid_info.mass_mat_L[i_d, i_d, i_b] = 1.0


@qd.func
def func_factor_mass_block_shared(
    tid: int,
    i_d_start: int,
    i_b: int,
    n_dofs_block: int,
    sh_mass_mat: qd.template(),
    dyn_state: DynState,
    rigid_info: RigidInfo,
    solve_acc: qd.template(),
    max_dofs_per_block: qd.template(),
    block_dim: qd.template(),
    is_awake: bool,
):
    """Factor one mass block staged in a shared tile, one thread's share of it.

    solve_acc also solves the smooth acceleration of the block from its forces, against the factor still in shared
    memory, unless the tree sleeps.
    """
    MAX_DOFS_PER_BLOCK = qd.static(max_dofs_per_block)
    BLOCK_DIM = qd.static(block_dim)
    sh_parent = qd.simt.block.SharedArray((MAX_DOFS_PER_BLOCK,), gs.qd_int)
    sh_chain = qd.simt.block.SharedArray((MAX_DOFS_PER_BLOCK,), gs.qd_int)
    sh_acc = qd.simt.block.SharedArray(qd.static((MAX_DOFS_PER_BLOCK,) if solve_acc else (1,)), gs.qd_float)

    # A sleeping tree factored along keeps the acceleration it was put to sleep with (see func_compute_qacc).
    is_acc_solved = False
    if qd.static(solve_acc):
        is_acc_solved = is_awake
    for i_chunk_ in range((n_dofs_block + BLOCK_DIM - 1) // BLOCK_DIM):
        i_d_ = i_chunk_ * BLOCK_DIM + tid
        if i_d_ < n_dofs_block:
            sh_parent[i_d_] = rigid_info.dofs_parent_idx[i_d_start + i_d_] - i_d_start
            if qd.static(solve_acc):
                if is_acc_solved:
                    sh_acc[i_d_] = dyn_state.dofs.qf_smooth[i_d_start + i_d_, i_b]
    qd.simt.block.sync()

    # Eliminating a dof only updates the pairs of its ancestors, whose entries are the only ones the factor holds, so
    # the lanes share these pairs alone. The ancestors of a dof are the end of the chain of the dof eliminated right
    # before, unless that one belongs to another branch, which walks the new chain.
    i_chain_start = 0
    n_chain = 0
    for i_d_rev_ in range(n_dofs_block):
        i_d_ = n_dofs_block - i_d_rev_ - 1
        i_d = i_d_start + i_d_
        if n_chain == 0 or sh_chain[i_chain_start] != i_d_:
            qd.simt.block.sync()
            i_chain_start = 0
            n_chain = 0
            j_d_ = i_d_
            for _ in range(n_dofs_block):
                if j_d_ < 0:
                    break
                if tid == 0:
                    sh_chain[n_chain] = j_d_
                n_chain = n_chain + 1
                j_d_ = sh_parent[j_d_]
            qd.simt.block.sync()
        i_chain_start = i_chain_start + 1
        n_chain = n_chain - 1

        i_row_start = i_d_ * (i_d_ + 1) // 2
        D_inv = 1.0 / sh_mass_mat[i_row_start + i_d_]
        if tid == 0:
            rigid_info.mass_mat_D_inv[i_d, i_b] = D_inv
            # FIXME: Diagonal coeffs of L are ignored in computations, so no need to update them.
            rigid_info.mass_mat_L[i_d, i_d, i_b] = 1.0

        n_pairs = n_chain * (n_chain + 1) // 2
        for i_chunk_ in range((n_pairs + BLOCK_DIM - 1) // BLOCK_DIM):
            i_flat = i_chunk_ * BLOCK_DIM + tid
            if i_flat < n_pairs:
                k_chain_, j_chain_ = func_linear_to_lower_tri(i_flat)
                j_d_ = sh_chain[i_chain_start + j_chain_]
                k_d_ = sh_chain[i_chain_start + k_chain_]
                L_ij = sh_mass_mat[i_row_start + j_d_] * D_inv
                i_pair = j_d_ * (j_d_ + 1) // 2 + k_d_
                sh_mass_mat[i_pair] = sh_mass_mat[i_pair] - L_ij * sh_mass_mat[i_row_start + k_d_]
        for i_chunk_ in range((n_chain + BLOCK_DIM - 1) // BLOCK_DIM):
            j_chain_ = i_chunk_ * BLOCK_DIM + tid
            if j_chain_ < n_chain:
                j_d_ = sh_chain[i_chain_start + j_chain_]
                L_ij = sh_mass_mat[i_row_start + j_d_] * D_inv
                rigid_info.mass_mat_L[i_d, i_d_start + j_d_, i_b] = L_ij
                # Same substitution as func_solve_mass_block: L^T w = force
                if qd.static(solve_acc):
                    if is_acc_solved:
                        sh_acc[j_d_] = sh_acc[j_d_] - L_ij * sh_acc[i_d_]
        qd.simt.block.sync()

    if qd.static(solve_acc):
        if is_acc_solved:
            # The rows in shared memory hold L D. With z = D^-1 w and L acc = z, each final acceleration is subtracted
            # from the rows of the descendants of its dof, still scaled by D.
            for i_d_ in range(n_dofs_block):
                acc = sh_acc[i_d_] / sh_mass_mat[i_d_ * (i_d_ + 3) // 2]
                if tid == 0:
                    dyn_state.dofs.acc_smooth[i_d_start + i_d_, i_b] = acc
                for i_chunk_ in range((n_dofs_block - 1 - i_d_ + BLOCK_DIM - 1) // BLOCK_DIM):
                    j_d_ = i_d_ + 1 + i_chunk_ * BLOCK_DIM + tid
                    if j_d_ < n_dofs_block:
                        sh_acc[j_d_] = sh_acc[j_d_] - sh_mass_mat[j_d_ * (j_d_ + 1) // 2 + i_d_] * acc
                qd.simt.block.sync()


@qd.func
def func_factor_mass_tree_shared(
    tid: int,
    i_t: int,
    i_b: int,
    dyn_state: DynState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    implicit_damping: qd.template(),
    solve_acc: qd.template(),
    BLOCK_DIM: qd.template(),
):
    """Factor the mass blocks of one kinematic tree in shared memory, one thread's share of it.

    solve_acc also solves the smooth acceleration of the tree from its forces, against the factor still in shared
    memory, the lanes of the block sharing each row of the substitutions.
    """
    MAX_DOFS_PER_BLOCK = qd.static(rigid_config.max_dofs_per_block)

    # Under implicit damping only the trees carrying a damping term take a new factor, the others keep the smooth one.
    # One lane reads the dofs of the tree, the whole block takes its answer.
    is_awake = func_is_awake_tree(i_t, i_b, dyn_state, rigid_info, rigid_config)
    is_factored = func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config)
    if qd.static(implicit_damping):
        has_damping = 0
        if tid == 0 and is_factored:
            if func_has_implicit_damping_tree(i_t, i_b, dyn_state, rigid_info):
                has_damping = 1
        is_factored = qd.simt.subgroup.broadcast(has_damping, qd.u32(0)) != 0
    if is_factored:
        sh_mass_mat = qd.simt.block.SharedArray((MAX_DOFS_PER_BLOCK * (MAX_DOFS_PER_BLOCK + 1) // 2,), gs.qd_float)

        # Factor each mass block of the tree in shared memory, indexed block-relative so shared indices stay >= 0
        i_d_tree_start = rigid_info.trees_dof_start[i_t]
        i_d_tree_end = i_d_tree_start + rigid_info.trees_n_dofs[i_t]
        for i_d_start in range(i_d_tree_start, i_d_tree_end):
            if rigid_info.dofs_mass_block_start[i_d_start] == i_d_start:
                n_dofs_block = rigid_info.dofs_mass_block_end[i_d_start] - i_d_start
                n_lower_tri = n_dofs_block * (n_dofs_block + 1) // 2

                for i_chunk_ in range((n_lower_tri + BLOCK_DIM - 1) // BLOCK_DIM):
                    i_flat = i_chunk_ * BLOCK_DIM + tid
                    if i_flat < n_lower_tri:
                        i_d_, j_d_ = func_linear_to_lower_tri(i_flat)
                        sh_mass_mat[i_flat] = rigid_info.mass_mat[i_d_start + i_d_, i_d_start + j_d_, i_b]
                qd.simt.block.sync()

                if qd.static(implicit_damping):
                    for i_chunk_ in range((n_dofs_block + BLOCK_DIM - 1) // BLOCK_DIM):
                        i_d_ = i_chunk_ * BLOCK_DIM + tid
                        if i_d_ < n_dofs_block:
                            i_d = i_d_start + i_d_
                            i_diag = i_d_ * (i_d_ + 3) // 2
                            sh_mass_mat[i_diag] = (
                                sh_mass_mat[i_diag]
                                + dyn_state.dofs.damping_implicit[i_d, i_b] * rigid_info.substep_dt[None]
                            )
                    qd.simt.block.sync()

                func_factor_mass_block_shared(
                    tid,
                    i_d_start,
                    i_b,
                    n_dofs_block,
                    sh_mass_mat,
                    dyn_state,
                    rigid_info,
                    solve_acc,
                    MAX_DOFS_PER_BLOCK,
                    BLOCK_DIM,
                    is_awake,
                )


@qd.func
def func_assemble_factor_mass_tree_shared(
    tid: int,
    i_t: int,
    i_b: int,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    BLOCK_DIM: qd.template(),
):
    """Assemble, factor and solve for the smooth acceleration the mass blocks of one kinematic tree in shared memory.

    One thread's share of the work of func_mass_mat_assemble_block_shared then func_factor_mass_block_shared, the
    factor taking the assembled block from shared memory. The matrix takes the implicit damping term of the integrator.
    """
    MAX_DOFS_PER_BLOCK = qd.static(rigid_config.max_dofs_per_block)
    is_awake = func_is_awake_tree(i_t, i_b, dyn_state, rigid_info, rigid_config)
    if func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config):
        sh_mass_mat = qd.simt.block.SharedArray((MAX_DOFS_PER_BLOCK * (MAX_DOFS_PER_BLOCK + 1) // 2,), gs.qd_float)
        i_d_tree_start = rigid_info.trees_dof_start[i_t]
        for i_d_start in range(i_d_tree_start, i_d_tree_start + rigid_info.trees_n_dofs[i_t]):
            if rigid_info.dofs_mass_block_start[i_d_start] == i_d_start:
                n_dofs_block = rigid_info.dofs_mass_block_end[i_d_start] - i_d_start
                func_mass_mat_assemble_block_shared(
                    tid,
                    i_d_start,
                    i_b,
                    n_dofs_block,
                    sh_mass_mat,
                    dyn_state,
                    dyn_info,
                    rigid_info,
                    rigid_config,
                    implicit_damping=qd.static(rigid_config.integrator == gs.integrator.approximate_implicitfast),
                    stage_mass_mat=True,
                    block_dim=BLOCK_DIM,
                )
                func_factor_mass_block_shared(
                    tid,
                    i_d_start,
                    i_b,
                    n_dofs_block,
                    sh_mass_mat,
                    dyn_state,
                    rigid_info,
                    solve_acc=True,
                    max_dofs_per_block=MAX_DOFS_PER_BLOCK,
                    block_dim=BLOCK_DIM,
                    is_awake=is_awake,
                )


@qd.func
def func_factor_mass(
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    assembly: qd.template(),
    implicit_damping: qd.template(),
):
    """Factor the mass matrix of every environment.

    func_factor_mass_masked factors a subset of them instead, out of the same per-tree functions. See
    func_compute_mass_matrix_and_link_force for why both passes come in two implementations. The smooth factor also
    solves the smooth acceleration from the forces where enable_fused_smooth_acc_solve holds (see rigid/data.py).
    """
    n_trees = rigid_info.trees_root_idx.shape[0]
    B = rigid_info.mass_mat.shape[2]

    if qd.static(rigid_config.enable_tree_factor):
        qd.loop_config(name="factor_mass", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_t, i_b in qd.ndrange(n_trees, B, axes=qd.static(eoa(rigid_info.mass_mat_L))):
            func_factor_mass_tree_aba(
                i_t,
                i_b,
                dyn_state,
                dyn_info,
                rigid_info,
                rigid_config,
                implicit_damping,
                is_damping_assembled=qd.static(rigid_config.integrator == gs.integrator.approximate_implicitfast),
            )
        if qd.static(assembly != MASS_MAT_ASSEMBLY.DIAGONAL):
            qd.loop_config(name="factor_mass_rows", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
            for i_d, i_b in qd.ndrange(rigid_info.mass_mat.shape[0], B, axes=qd.static(eoa(rigid_info.mass_mat_L))):
                func_factor_mass_row_aba(i_d, i_b, dyn_state, rigid_info, rigid_config, implicit_damping)
    elif qd.static(rigid_config.enable_register_tiled_mass):
        # Register-streaming tiled per-tree factor for the >shared-cap path (same primitive as the constraint Hessian).
        # Implies enable_tiled_cholesky_mass_matrix and not is_mass_matrix_in_shared; see func_factor_mass_tiled.
        # Replaces the cooperative LDL^T in the elif below.
        func_factor_mass_tiled(
            dyn_state,
            rigid_info,
            rigid_config,
            implicit_damping,
            TileCls=qd.simt.Tile32x32 if qd.static(rigid_config.cholesky_tile_size == 32) else qd.simt.Tile16x16,
        )
    elif qd.static(rigid_config.enable_tiled_cholesky_mass_matrix and not rigid_config.is_mass_matrix_in_shared):
        # Uncapped cooperative per-tree LDL^T, for a tree submatrix that does not fit in shared memory.
        BLOCK_DIM = qd.static(32)
        qd.loop_config(name="factor_mass", block_dim=BLOCK_DIM)
        for i_bt, tid in qd.ndrange(B * n_trees, BLOCK_DIM):
            i_b, i_t = i_bt // n_trees, i_bt % n_trees
            func_factor_mass_tree_global(
                tid, i_t, i_b, dyn_state, rigid_info, rigid_config, implicit_damping, BLOCK_DIM
            )
    elif qd.static(not rigid_config.enable_tiled_cholesky_mass_matrix or rigid_config.backend == gs.cpu):
        qd.loop_config(name="factor_mass", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_t, i_b in qd.ndrange(n_trees, B, axes=qd.static(eoa(rigid_info.mass_mat_L))):
            func_factor_mass_tree(i_t, i_b, dyn_state, rigid_info, rigid_config, implicit_damping)
    else:
        BLOCK_DIM = qd.static(32)
        qd.loop_config(name="factor_mass", block_dim=BLOCK_DIM)
        for i_bt, tid in qd.ndrange(B * n_trees, BLOCK_DIM):
            i_b, i_t = i_bt // n_trees, i_bt % n_trees
            if qd.static(
                rigid_config.enable_fused_smooth_acc_solve
                and assembly == MASS_MAT_ASSEMBLY.ASSEMBLE
                and not implicit_damping
            ):
                func_assemble_factor_mass_tree_shared(
                    tid, i_t, i_b, dyn_state, dyn_info, rigid_info, rigid_config, BLOCK_DIM
                )
            else:
                func_factor_mass_tree_shared(
                    tid,
                    i_t,
                    i_b,
                    dyn_state,
                    rigid_info,
                    rigid_config,
                    implicit_damping,
                    solve_acc=qd.static(rigid_config.enable_fused_smooth_acc_solve and not implicit_damping),
                    BLOCK_DIM=BLOCK_DIM,
                )


@qd.func
def func_factor_mass_masked(
    envs_idx: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    implicit_damping: qd.template(),
):
    """Factor the mass matrix of the given environments. See func_factor_mass."""
    n_trees = rigid_info.trees_root_idx.shape[0]

    if qd.static(rigid_config.enable_tree_factor):
        qd.loop_config(name="factor_mass", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_t, i_b_ in qd.ndrange(n_trees, envs_idx.shape[0], axes=qd.static(eoa(rigid_info.mass_mat_L))):
            i_b = envs_idx[i_b_]
            func_factor_mass_tree_aba(
                i_t,
                i_b,
                dyn_state,
                dyn_info,
                rigid_info,
                rigid_config,
                implicit_damping,
                is_damping_assembled=False,
            )
        qd.loop_config(name="factor_mass_rows", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_d, i_b_ in qd.ndrange(
            rigid_info.mass_mat.shape[0], envs_idx.shape[0], axes=qd.static(eoa(rigid_info.mass_mat_L))
        ):
            i_b = envs_idx[i_b_]
            func_factor_mass_row_aba(i_d, i_b, dyn_state, rigid_info, rigid_config, implicit_damping)
    elif qd.static(rigid_config.enable_register_tiled_mass):
        func_factor_mass_tiled_masked(
            envs_idx,
            dyn_state,
            rigid_info,
            rigid_config,
            implicit_damping,
            TileCls=qd.simt.Tile32x32 if qd.static(rigid_config.cholesky_tile_size == 32) else qd.simt.Tile16x16,
        )
    elif qd.static(rigid_config.enable_tiled_cholesky_mass_matrix and not rigid_config.is_mass_matrix_in_shared):
        BLOCK_DIM = qd.static(32)
        qd.loop_config(name="factor_mass", block_dim=BLOCK_DIM)
        for i_bt, tid in qd.ndrange(envs_idx.shape[0] * n_trees, BLOCK_DIM):
            i_b, i_t = envs_idx[i_bt // n_trees], i_bt % n_trees
            func_factor_mass_tree_global(
                tid, i_t, i_b, dyn_state, rigid_info, rigid_config, implicit_damping, BLOCK_DIM
            )
    elif qd.static(not rigid_config.enable_tiled_cholesky_mass_matrix or rigid_config.backend == gs.cpu):
        qd.loop_config(name="factor_mass", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_t, i_b_ in qd.ndrange(n_trees, envs_idx.shape[0], axes=qd.static(eoa(rigid_info.mass_mat_L))):
            func_factor_mass_tree(i_t, envs_idx[i_b_], dyn_state, rigid_info, rigid_config, implicit_damping)
    else:
        BLOCK_DIM = qd.static(32)
        qd.loop_config(name="factor_mass", block_dim=BLOCK_DIM)
        for i_bt, tid in qd.ndrange(envs_idx.shape[0] * n_trees, BLOCK_DIM):
            i_b, i_t = envs_idx[i_bt // n_trees], i_bt % n_trees
            func_factor_mass_tree_shared(
                tid,
                i_t,
                i_b,
                dyn_state,
                rigid_info,
                rigid_config,
                implicit_damping,
                solve_acc=False,
                BLOCK_DIM=BLOCK_DIM,
            )


@qd.func
def func_stage_mass_factor(
    i_b: int,
    i_d_start: int,
    tid: int,
    sh_L: qd.template(),
    island_state: IslandState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    n_dofs: int,
    is_contiguous: qd.template(),
):
    """Pack the strict lower triangle of the mass factor for a warp solving one block or one island.

    A mass block holds consecutive dofs. An island lists its dofs in order within each tree. The factor writes only
    the ancestors of each dof, so an entry between branches or trees is zero even if the scratch holds a previous
    value there. The warp leaves in sync.
    """
    N_LANES = qd.static(32)
    n_entries = n_dofs * (n_dofs - 1) // 2
    for i_chunk_ in range((n_entries + N_LANES - 1) // N_LANES):
        i_flat = i_chunk_ * N_LANES + tid
        if i_flat < n_entries:
            i_d_, j_d_ = func_linear_to_lower_tri(i_flat, is_strict=True)
            i_d, j_d = i_d_start + i_d_, i_d_start + j_d_
            if qd.static(not is_contiguous):
                i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
                j_d = island_state.dofs_idx[i_d_start + j_d_, i_b]
            L_ij = gs.qd_float(0.0)
            if rigid_info.mass_parent_mask[i_d, j_d] > 0.0:
                L_ij = rigid_info.mass_mat_L[i_d, j_d, i_b]
            sh_L[i_flat] = L_ij
    su.qd_warp_sync(rigid_config.backend)


@qd.func
def func_solve_mass_block(
    i_b: qd.int32,
    i_d_start: qd.int32,
    i_d_end: qd.int32,
    y: qd.Tensor,
    x: qd.Tensor,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Solve M x = y for the degrees of freedom in [i_d_start, i_d_end), leaving the other rows as is.

    Both bounds must fall on a mass-block boundary (see dofs_mass_block_start in rigid/data.py), which holds for the
    degrees of freedom of a kinematic chain, so the substitutions never read a row outside the range. Restricting the
    range is what lets several chains share one pair of buffers: writing a row outside it would race with the chain
    that owns it.
    """
    for i_d in range(i_d_start, i_d_end):
        x[i_d, i_b] = y[i_d, i_b]
    func_solve_mass_block_in_place(i_b, i_d_start, i_d_end, i_b, x, rigid_info)


@qd.func
def func_solve_mass_block_in_place(
    i_b: int, i_d_start: int, i_d_end: int, i_slot: int, x: qd.Tensor, rigid_info: RigidInfo
):
    """Apply the inverse of L^T D L in place to one column over complete mass blocks.

    Each substitution walks only the ancestors in the same mass block. A right-hand side occupies its environment's
    column, or one of its two columns in the no-slip sweep. The mass factors always come from the environment.
    """
    n_dofs = i_d_end - i_d_start
    # Solve L^T w = y
    for i_d_ in range(n_dofs):
        i_d = i_d_end - i_d_ - 1
        x_i = x[i_d, i_slot]
        i_d_block_start = rigid_info.dofs_mass_block_start[i_d]
        j_d = i_d
        for _ in range(n_dofs - 1):
            j_d = rigid_info.dofs_parent_idx[j_d]
            if j_d < i_d_block_start:
                break
            x[j_d, i_slot] = x[j_d, i_slot] - rigid_info.mass_mat_L[i_d, j_d, i_b] * x_i

    # Scale by the inverse diagonal
    for i_d in range(i_d_start, i_d_end):
        x[i_d, i_slot] = x[i_d, i_slot] * rigid_info.mass_mat_D_inv[i_d, i_b]

    # Solve L x = D^-1 w
    for i_d in range(i_d_start, i_d_end):
        x_i = x[i_d, i_slot]
        i_d_block_start = rigid_info.dofs_mass_block_start[i_d]
        j_d = i_d
        for _ in range(n_dofs - 1):
            j_d = rigid_info.dofs_parent_idx[j_d]
            if j_d < i_d_block_start:
                break
            x_i = x_i - rigid_info.mass_mat_L[i_d, j_d, i_b] * x[j_d, i_slot]
        x[i_d, i_slot] = x_i


@qd.func
def func_solve_mass_per_env(
    i_b: qd.int32,
    y: qd.Tensor,
    x: qd.Tensor,
    dyn_state: DynState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    # A block is the smallest set of coupled degrees of freedom, and one worker's whole share of the work. The degree of
    # freedom starting a block is its root, and tells whether the block's kinematic tree is hibernated, in which case
    # there is nothing to solve.
    for i_d in range(rigid_info.mass_mat.shape[0]):
        is_hibernated = dyn_state.dofs.is_hibernated[i_d, i_b] if qd.static(rigid_config.use_hibernation) else False
        if rigid_info.dofs_mass_block_start[i_d] == i_d and not is_hibernated:
            i_d_end = rigid_info.dofs_mass_block_end[i_d]
            func_solve_mass_block(i_b, i_d, i_d_end, y, x, rigid_info, rigid_config)


@qd.func
def func_enter_neutral_configuration(
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Evaluate forward kinematics at the neutral configuration `qpos0`, and factorize the mass matrix there.

    The inverse weights are defined at the neutral configuration, and computed from the mass matrix without its
    implicit damping term, which has to be factorized (LDL^T) before it can be solved against.

    Only the environments in `envs_idx` are assembled and factorized, hence the masked implementation of those passes.
    """
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_r, i_b_ in qd.ndrange(
        rigid_info.roots_link_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.pos))
    ):
        i_b = envs_idx[i_b_]
        i_rl = rigid_info.roots_link_idx[i_r]
        func_update_cartesian_space_root(
            i_rl,
            i_b,
            rigid_info.qpos0,
            dyn_state,
            dyn_info,
            rigid_info,
            rigid_config,
            force_update_all_geoms=False,
            is_backward=False,
        )

    func_compute_mass_matrix_masked(
        envs_idx, dyn_state, dyn_info, rigid_info, rigid_config, implicit_damping=False, is_backward=False
    )
    func_factor_mass_masked(envs_idx, dyn_state, dyn_info, rigid_info, rigid_config, implicit_damping=False)


@qd.func
def func_exit_neutral_configuration(
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Evaluate forward kinematics again at the configuration the scene is in, which the neutral pass overwrote."""
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_r, i_b_ in qd.ndrange(
        rigid_info.roots_link_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.pos))
    ):
        i_b = envs_idx[i_b_]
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


@qd.func
def func_init_meaninertia(envs_idx: qd.types.ndarray(), rigid_info: RigidInfo, rigid_config: qd.template()):
    """Compute the mean diagonal entry of the joint-space mass matrix, which scales the solver tolerances."""
    n_dofs = rigid_info.mass_mat.shape[0]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        if n_dofs > 0:
            # Accumulated through the field rather than a local: a register would carry more precision than the
            # working one, and every consumer of the mean inertia is quoted on the value the field holds.
            rigid_info.meaninertia[i_b] = 0.0
            for i_d in range(n_dofs):
                rigid_info.meaninertia[i_b] = rigid_info.meaninertia[i_b] + rigid_info.mass_mat[i_d, i_d, i_b]
            rigid_info.meaninertia[i_b] = rigid_info.meaninertia[i_b] / n_dofs
        else:
            rigid_info.meaninertia[i_b] = 1.0


@qd.func
def func_init_link_invweight(
    i_l: int,
    i_b: int,
    jac_row: qd.Tensor,
    solve_out: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    force_update: qd.template(),
):
    """Compute the two constraint inverse weights of one link, from the mass matrix at the neutral configuration.

    The weights scale the regularization of each constraint row to its inverse effective mass, so that the impedance has
    the same relative effect on light and heavy links. Each is the mean diagonal entry of `J M^-1 J^T` over three rows
    of the Jacobian of the link's center of mass (translational for the first weight, rotational for the second), taken
    at the neutral configuration, the most reasonable constant baseline without further information.

    Those rows are built from the motion subspace of every DOF between the link and the root of its tree. One row is
    computed at a time, and every operation is restricted to the mass blocks that chain spans, so the cost is that of
    one tree, where forming M^-1 explicitly would cost n_dofs^2 per environment.
    """
    EPS = rigid_info.EPS[None]
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    n_dofs = rigid_info.mass_mat.shape[0]
    i_d_min = n_dofs
    i_d_max = -1
    j_l = i_l
    while j_l != -1:
        J_l = [j_l, i_b] if qd.static(rigid_config.batch_links_info) else j_l
        if dyn_info.links.dof_end[J_l] > dyn_info.links.dof_start[J_l]:
            i_d_min = qd.min(i_d_min, dyn_info.links.dof_start[J_l])
            i_d_max = qd.max(i_d_max, dyn_info.links.dof_end[J_l] - 1)
        j_l = dyn_info.links.parent_idx[J_l]

    # A link no DOF can move keeps a zero weight, its Jacobian being zero everywhere. The solve along a kinematic tree
    # reads the row of all its DOFs, while a mass block of an aligned free link holds one of them.
    i_t = rigid_info.links_tree_idx[i_l]
    i_d_start = gs.qd_int(0)
    i_d_end = gs.qd_int(0)
    if i_d_max >= 0:
        if qd.static(rigid_config.enable_tree_factor):
            i_d_start = rigid_info.trees_dof_start[i_t]
            i_d_end = i_d_start + rigid_info.trees_n_dofs[i_t]
        else:
            i_d_start = rigid_info.dofs_mass_block_start[i_d_min]
            i_d_end = rigid_info.dofs_mass_block_end[i_d_max]

    for i in range(2):
        if force_update or dyn_info.links.invweight[I_l][i] < EPS:
            offset = dyn_state.links.inertial_pos[i_l, i_b]
            invweight_sum = 0.0
            for j in range(3):
                for i_d in range(i_d_start, i_d_end):
                    jac_row[i_d, i_b] = 0.0
                j_l = i_l
                while j_l != -1:
                    J_l = [j_l, i_b] if qd.static(rigid_config.batch_links_info) else j_l
                    for i_d in range(dyn_info.links.dof_start[J_l], dyn_info.links.dof_end[J_l]):
                        if i == 0:
                            cdof_lin = dyn_state.dofs.cdof_vel[i_d, i_b] + dyn_state.dofs.cdof_ang[i_d, i_b].cross(
                                offset
                            )
                            jac_row[i_d, i_b] = cdof_lin[j]
                        else:
                            jac_row[i_d, i_b] = dyn_state.dofs.cdof_ang[i_d, i_b][j]
                    j_l = dyn_info.links.parent_idx[J_l]
                if qd.static(rigid_config.enable_tree_factor):
                    if i_t >= 0:
                        func_solve_tree(i_t, i_b, jac_row, solve_out, dyn_state, rigid_info, has_link_force=False)
                else:
                    func_solve_mass_block(i_b, i_d_start, i_d_end, jac_row, solve_out, rigid_info, rigid_config)
                for i_d in range(i_d_start, i_d_end):
                    invweight_sum = invweight_sum + jac_row[i_d, i_b] * solve_out[i_d, i_b]

            # A zero component is kept as is: substituting the other component to avoid degenerate constraint
            # weights over-stiffens the impedance of constraints on such links (e.g. connect constraints on a link
            # whose frame origin cannot translate) and destabilizes them.
            dyn_info.links.invweight[I_l][i] = invweight_sum / 3.0


@qd.func
def func_init_dofs_invweight(
    i_l: int,
    i_b: int,
    jac_row: qd.Tensor,
    solve_out: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    force_update: qd.template(),
):
    """Compute the constraint inverse weight of every DOF of the joints of one link, at the neutral configuration.

    The Jacobian row of a DOF is the unit row, so `J M^-1 J^T` reduces to one diagonal entry of the inverse mass
    matrix. The entries are averaged over each group of DOFs a joint moves together: the translation and the rotation
    of a free joint are two such groups, a spherical joint is one, and every other movable joint has one DOF per group.
    The neutral configuration is the baseline of every weight (see 'func_init_link_invweight').
    """
    EPS = rigid_info.EPS[None]
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    i_t = rigid_info.links_tree_idx[i_l]
    for i_j in range(dyn_info.links.joint_start[I_l], dyn_info.links.joint_end[I_l]):
        I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
        joint_type = dyn_info.joints.type[I_j]
        if joint_type != gs.JOINT_TYPE.FIXED:
            i_d_joint_start = dyn_info.joints.dof_start[I_j]
            n_groups = gs.qd_int(1)
            n_dofs_group = gs.qd_int(1)
            if joint_type == gs.JOINT_TYPE.FREE:
                n_groups = 2
                n_dofs_group = 3
            elif joint_type == gs.JOINT_TYPE.SPHERICAL:
                n_dofs_group = 3

            for i_group in range(n_groups):
                i_d_group_start = i_d_joint_start + i_group * n_dofs_group
                is_update_required = False
                for i_d_ in range(n_dofs_group):
                    i_d = i_d_group_start + i_d_
                    I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
                    if force_update or dyn_info.dofs.invweight[I_d] < EPS:
                        is_update_required = True

                if is_update_required:
                    invweight_sum = 0.0
                    for i_d_ in range(n_dofs_group):
                        i_d = i_d_group_start + i_d_
                        i_d_start = gs.qd_int(0)
                        i_d_end = gs.qd_int(0)
                        if qd.static(rigid_config.enable_tree_factor):
                            i_d_start = rigid_info.trees_dof_start[i_t]
                            i_d_end = i_d_start + rigid_info.trees_n_dofs[i_t]
                        else:
                            i_d_start = rigid_info.dofs_mass_block_start[i_d]
                            i_d_end = rigid_info.dofs_mass_block_end[i_d]
                        for j_d in range(i_d_start, i_d_end):
                            jac_row[j_d, i_b] = 0.0
                        jac_row[i_d, i_b] = 1.0
                        if qd.static(rigid_config.enable_tree_factor):
                            func_solve_tree(i_t, i_b, jac_row, solve_out, dyn_state, rigid_info, has_link_force=False)
                        else:
                            func_solve_mass_block(i_b, i_d_start, i_d_end, jac_row, solve_out, rigid_info, rigid_config)
                        invweight_sum = invweight_sum + solve_out[i_d, i_b]
                    invweight = invweight_sum / n_dofs_group

                    for i_d_ in range(n_dofs_group):
                        i_d = i_d_group_start + i_d_
                        I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
                        if force_update or dyn_info.dofs.invweight[I_d] < EPS:
                            dyn_info.dofs.invweight[I_d] = invweight


@qd.func
def func_refresh_links_invweight_and_meaninertia(
    links_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    jac_row: qd.Tensor,
    solve_out: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    refresh_velocity: qd.template(),
):
    """Recompute the inverse weights of the kinematic roots the given links belong to, and the mean inertia.

    A weight is computed against the mass matrix of the whole tree, so the links of a root are recomputed together, and
    each root is recomputed once however many of its links are listed.
    """
    func_enter_neutral_configuration(envs_idx, dyn_state, dyn_info, rigid_info, rigid_config)

    # Unbatched weights hold one value for the whole batch, so the first environment alone has anything to do. The
    # weights of several roots are computed side by side: a weight is solved over the blocks or the tree of its own
    # chain (see func_solve_mass_block and func_solve_tree), so the rows one root writes are no other root's.
    n_envs_pending = (
        envs_idx.shape[0] if qd.static(rigid_config.batch_links_info or rigid_config.batch_dofs_info) else 1
    )
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_b_, i_l_ in qd.ndrange(n_envs_pending, links_idx.shape[0]):
        i_b = envs_idx[i_b_]
        # An unbatched weight holds one value for the whole batch, so it is written from the first environment alone.
        is_link_pending = True if qd.static(rigid_config.batch_links_info) else i_b_ == 0
        is_dofs_pending = True if qd.static(rigid_config.batch_dofs_info) else i_b_ == 0
        J_l = [links_idx[i_l_], i_b] if qd.static(rigid_config.batch_links_info) else links_idx[i_l_]
        i_rl = dyn_info.links.root_idx[J_l]

        # Roots are refreshed as a whole, hence only from the first of their links to be listed.
        is_root_pending = True
        for j_l_ in range(i_l_):
            K_l = [links_idx[j_l_], i_b] if qd.static(rigid_config.batch_links_info) else links_idx[j_l_]
            if dyn_info.links.root_idx[K_l] == i_rl:
                is_root_pending = False

        if is_root_pending:
            # The span of a root may interleave links of other roots, which the root test excludes here.
            for i_l in range(i_rl, rigid_info.links_root_end[i_rl]):
                I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                if dyn_info.links.root_idx[I_l] == i_rl:
                    if is_link_pending:
                        func_init_link_invweight(
                            i_l,
                            i_b,
                            jac_row,
                            solve_out,
                            dyn_state,
                            dyn_info,
                            rigid_info,
                            rigid_config,
                            force_update=True,
                        )
                    if is_dofs_pending:
                        func_init_dofs_invweight(
                            i_l,
                            i_b,
                            jac_row,
                            solve_out,
                            dyn_state,
                            dyn_info,
                            rigid_info,
                            rigid_config,
                            force_update=True,
                        )

    func_init_meaninertia(envs_idx, rigid_info, rigid_config)

    # Computing the weights moved the poses to the neutral configuration, so they are brought back to the live one,
    # which the callers hold up to date and a velocity recomputed below reads. The factored mass matrix is left at the
    # neutral configuration, the next step assembling it again for the one the scene is in.
    func_exit_neutral_configuration(envs_idx, dyn_state, dyn_info, rigid_info, rigid_config)

    # A velocity is quoted about the center of mass this pass moves, so the same motion reads as a different velocity
    # from here. Both readings are brought back where the caller held them current, since this is what moved them.
    if qd.static(refresh_velocity):
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_r, i_b_ in qd.ndrange(
            rigid_info.roots_link_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.pos))
        ):
            i_rl = rigid_info.roots_link_idx[i_r]
            func_forward_velocity_root(
                i_rl, envs_idx[i_b_], dyn_state, dyn_info, rigid_info, rigid_config, is_backward=False
            )


@qd.kernel(fastcache=True)
def kernel_update_mass_mat(
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Assemble the mass matrix of some environments at their configuration, of every kinematic tree.

    The matrix holds the armature of the dofs, and no implicit damping term. The poses of the links have to hold the
    configuration.
    """
    func_compute_mass_matrix_masked(
        envs_idx, dyn_state, dyn_info, rigid_info, rigid_config, implicit_damping=False, is_backward=False
    )


@qd.kernel(fastcache=True)
def kernel_factor_mass_mat(
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Factor the mass matrix of some environments, of every kinematic tree (see kernel_update_mass_mat)."""
    func_factor_mass_masked(envs_idx, dyn_state, dyn_info, rigid_info, rigid_config, implicit_damping=False)


@qd.kernel(fastcache=True)
def kernel_refresh_invweight_and_meaninertia(
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    force_update: qd.template(),
    refresh_position: qd.template(),
    refresh_velocity: qd.template(),
):
    """Recompute the inverse weights of every link and DOF of the solver, and the mean inertia.

    Hibernated trees are woken up first: writing an inertial property moves the equilibrium a resting link had settled
    into, and a hibernated link cannot settle into the new one.
    """
    if qd.static(rigid_config.use_hibernation):
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_l, i_b_ in qd.ndrange(
            dyn_info.links.parent_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.is_hibernated))
        ):
            func_wake_up_island(i_l, envs_idx[i_b_], dyn_state, island_state, dyn_info, rigid_info, rigid_config)

    func_enter_neutral_configuration(envs_idx, dyn_state, dyn_info, rigid_info, rigid_config)

    # Computed as in func_refresh_links_invweight_and_meaninertia, over every root instead of the listed ones.
    # A Jacobian row and its mass-matrix solve are held in the 'grad' and 'Mgrad' of the constraint state, since the row
    # is the cost gradient of its one-row constraint and its weight is grad . Mgrad. Every constraint solve writes both
    # before reading them, so they carry nothing from one step to the next.
    n_envs_pending = (
        envs_idx.shape[0] if qd.static(rigid_config.batch_links_info or rigid_config.batch_dofs_info) else 1
    )
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_b_, i_r in qd.ndrange(n_envs_pending, rigid_info.roots_link_idx.shape[0]):
        i_b = envs_idx[i_b_]
        is_link_pending = True if qd.static(rigid_config.batch_links_info) else i_b_ == 0
        is_dofs_pending = True if qd.static(rigid_config.batch_dofs_info) else i_b_ == 0
        # One worker per root, whose span may interleave links of other roots, which the root test excludes here
        i_rl = rigid_info.roots_link_idx[i_r]
        for i_l in range(i_rl, rigid_info.links_root_end[i_rl]):
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            if dyn_info.links.root_idx[I_l] != i_rl:
                continue
            if is_link_pending:
                func_init_link_invweight(
                    i_l,
                    i_b,
                    constraint_state.grad,
                    constraint_state.Mgrad,
                    dyn_state,
                    dyn_info,
                    rigid_info,
                    rigid_config,
                    force_update,
                )
            if is_dofs_pending:
                func_init_dofs_invweight(
                    i_l,
                    i_b,
                    constraint_state.grad,
                    constraint_state.Mgrad,
                    dyn_state,
                    dyn_info,
                    rigid_info,
                    rigid_config,
                    force_update,
                )

    func_init_meaninertia(envs_idx, rigid_info, rigid_config)

    # Both passes are the ones func_refresh_links_invweight_and_meaninertia ends on (see there), run only where the
    # caller holds the poses or the velocities up to date.
    if qd.static(refresh_position or refresh_velocity):
        func_exit_neutral_configuration(envs_idx, dyn_state, dyn_info, rigid_info, rigid_config)

    if qd.static(refresh_velocity):
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_r, i_b_ in qd.ndrange(
            rigid_info.roots_link_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.pos))
        ):
            i_rl = rigid_info.roots_link_idx[i_r]
            func_forward_velocity_root(
                i_rl, envs_idx[i_b_], dyn_state, dyn_info, rigid_info, rigid_config, is_backward=False
            )


@qd.func
def func_apply_drive(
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
    """Clamp the force of the drive of one dof to its force range, and store it along with the implicit damping.

    The velocity gain `kv` of the drive is made implicit under the velocity-implicit integrators. Once the force is
    clamped, the gain is reduced: full at the limit, and zero for a drive staying clamped over the whole substep. For a
    dof carrying no other load, the velocity step is then the backward Euler step of the clamped drive on the apparent
    inertia of the dof. In the MuJoCo compatibility mode, the gain is zero as soon as the force of the drive reaches a
    limit at the start of the substep.

    The apparent inertia is the one of the neutral configuration. A stiff drive whose inertia falls below half of it can
    therefore oscillate between its limits, which armature prevents by bounding the inertia from below.

    `n_dofs_group` is the number of dofs sharing one inverse weight, 3 for a free or spherical joint and 1 otherwise.
    """
    I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
    force_min = dyn_info.dofs.force_range[I_d][0]
    force_max = dyn_info.dofs.force_range[I_d][1]
    force_clamped = qd.math.clamp(force, force_min, force_max)
    dyn_state.dofs.qf_applied[i_d, i_b] = force_clamped

    damping = dyn_info.dofs.damping[I_d]
    if qd.static(rigid_config.integrator != gs.integrator.Euler):
        kv_implicit = kv
        if qd.static(rigid_config.enable_mujoco_compatibility):
            if force <= force_min or force >= force_max:
                kv_implicit = 0.0
        else:
            if force < force_min or force > force_max:
                # The step has to give the acceleration force_end / I, force_end being the clamped force the drive ends
                # the substep with, hence (I + dt * kv_implicit) * force_end = I * force_clamped. Dropping the gain as
                # soon as the force is clamped instead makes a stiff drive jump from one limit to the other forever, and
                # so does overestimating I. The inverse weight stands for 1 / I: unlike the diagonal of the mass matrix,
                # it accounts for the motion of the other dofs of the tree. It is averaged over the dofs a joint moves
                # together (see func_init_dofs_invweight), and their count bounds the ratio of any of them to the mean.
                kv_implicit = 0.0
                dt_invweight = rigid_info.substep_dt[None] * n_dofs_group * dyn_info.dofs.invweight[I_d]
                force_end = qd.math.clamp(force / (1.0 + dt_invweight * qd.max(kv, 0.0)), force_min, force_max)
                if qd.abs(force_end) < qd.abs(force_clamped):
                    kv_implicit = (force_clamped / force_end - 1.0) / dt_invweight
        damping = damping + kv_implicit
    dyn_state.dofs.damping_implicit[i_d, i_b] = damping


@qd.func
def func_apply_dof_drive(
    i_d: int,
    i_b: int,
    dyn_state: DynState,
    island_state: IslandState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    i_j = rigid_info.dofs_joint_idx[i_d]
    I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
    joint_type = dyn_info.joints.type[I_j]
    if joint_type != gs.JOINT_TYPE.FIXED:
        has_rotation = joint_type == gs.JOINT_TYPE.FREE or joint_type == gs.JOINT_TYPE.SPHERICAL
        mode = dyn_state.dofs.ctrl_mode[i_d, i_b]
        if not (has_rotation and i_d >= dyn_info.joints.dof_end[I_j] - 3 and mode == gs.CTRL_MODE.POSITION):
            I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
            n_dofs_group = 3 if has_rotation else 1
            force = gs.qd_float(0.0)
            kv = -dyn_info.dofs.act_bias[I_d][2]
            if mode == gs.CTRL_MODE.FORCE:
                force = dyn_state.dofs.ctrl_force[i_d, i_b]
                kv = 0.0
            elif mode == gs.CTRL_MODE.VELOCITY:
                force = kv * (dyn_state.dofs.ctrl_vel[i_d, i_b] - dyn_state.dofs.vel[i_d, i_b])
            elif mode == gs.CTRL_MODE.POSITION:
                # Unified formula for GENERAL and POSITION modes, factored for float32 stability.
                # For PD (act_gain == -act_bias[1], act_bias[0] == 0), the residual terms vanish.
                force = (
                    dyn_info.dofs.act_gain[I_d] * (dyn_state.dofs.ctrl_pos[i_d, i_b] - dyn_state.dofs.pos[i_d, i_b])
                    + dyn_info.dofs.act_bias[I_d][0]
                    + (dyn_info.dofs.act_gain[I_d] + dyn_info.dofs.act_bias[I_d][1]) * dyn_state.dofs.pos[i_d, i_b]
                    + kv * (dyn_state.dofs.ctrl_vel[i_d, i_b] - dyn_state.dofs.vel[i_d, i_b])
                )

            func_apply_drive(i_d, i_b, n_dofs_group, force, kv, dyn_state, dyn_info, rigid_info, rigid_config)

            if qd.static(rigid_config.use_hibernation):
                # Actuation on a sleeping link wakes its island, the unit that sleeps and wakes together (see
                # func_wake_up_island, whose atomic claim serves the links of one island waking it at once)
                if qd.abs(force) > rigid_info.EPS[None]:
                    i_l = rigid_info.dofs_link_idx[i_d]
                    func_wake_up_island(i_l, i_b, dyn_state, island_state, dyn_info, rigid_info, rigid_config)


@qd.func
def func_dof_passive_force(
    i_d: int,
    i_b: int,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    is_awake = True
    if qd.static(rigid_config.use_hibernation):
        is_awake = not dyn_state.dofs.is_hibernated[i_d, i_b]
    if is_awake:
        I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
        qf = -dyn_info.dofs.damping[I_d] * dyn_state.dofs.vel[i_d, i_b]
        i_j = rigid_info.dofs_joint_idx[i_d]
        I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
        joint_type = dyn_info.joints.type[I_j]
        if joint_type == gs.JOINT_TYPE.REVOLUTE or joint_type == gs.JOINT_TYPE.PRISMATIC:
            # dofs.pos = qpos - qpos0 pulls the joint toward qpos0, where qpos would pull it toward 0
            qf = qf - dyn_state.dofs.pos[i_d, i_b] * dyn_info.dofs.stiffness[I_d]
        dyn_state.dofs.qf_passive[i_d, i_b] = qf


@qd.func
def func_torque_and_passive_force(
    dyn_state: DynState,
    island_state: IslandState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_backward: qd.template(),
):
    BW = qd.static(is_backward)

    # Actuation forces per dof from its ctrl mode, one thread per dof. Every moving dof is visited, asleep or awake:
    # an actuated sleeping link wakes below. The last three dofs of a free or ball joint in position mode take a
    # rotation to the target instead of an Euler angle difference, handled in the per-joint pass below.
    # FIXME: quadrants#1292 - 2D struct-for demotes reverse-mode atomic_add, but ignores serialize=True on CPU; gate on
    # parallel autodiff (same below and in func_integrate, func_copy_next_to_state).
    if qd.static(rigid_config.requires_grad and rigid_config.para_level >= gs.PARA_LEVEL.PARTIAL):
        for i_d, i_b in dyn_state.dofs.qf_applied:
            func_apply_dof_drive(i_d, i_b, dyn_state, island_state, dyn_info, rigid_info, rigid_config)
    else:
        qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_d, i_b in qd.ndrange(*dyn_state.dofs.qf_applied.shape, axes=qd.static(eoa(dyn_state.dofs.qf_applied))):
            func_apply_dof_drive(i_d, i_b, dyn_state, island_state, dyn_info, rigid_info, rigid_config)

    # Rotational position control of free and spherical joints, split into its own flat per-joint sweep so quaternion
    # math stays out of the scalar drive loop above.
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_j, i_b in qd.ndrange(
        dyn_info.joints.type.shape[0], dyn_state.links.pos.shape[1], axes=qd.static(eoa(dyn_state.dofs.qf_applied))
    ):
        I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
        joint_type = dyn_info.joints.type[I_j]
        if joint_type == gs.JOINT_TYPE.FREE or joint_type == gs.JOINT_TYPE.SPHERICAL:
            EPS = rigid_info.EPS[None]
            i_d_rot_start = dyn_info.joints.dof_end[I_j] - 3
            if (
                dyn_state.dofs.ctrl_mode[i_d_rot_start, i_b] == gs.CTRL_MODE.POSITION
                or dyn_state.dofs.ctrl_mode[i_d_rot_start + 1, i_b] == gs.CTRL_MODE.POSITION
                or dyn_state.dofs.ctrl_mode[i_d_rot_start + 2, i_b] == gs.CTRL_MODE.POSITION
            ):
                xyz = qd.Vector([dyn_state.dofs.pos[i_d_rot_start + i, i_b] for i in range(3)], dt=gs.qd_float)
                ctrl_xyz = xyz
                for i in qd.static(range(3)):
                    if dyn_state.dofs.ctrl_mode[i_d_rot_start + i, i_b] == gs.CTRL_MODE.POSITION:
                        ctrl_xyz[i] = dyn_state.dofs.ctrl_pos[i_d_rot_start + i, i_b]
                quat = gu.qd_xyz_to_quat(xyz)
                ctrl_quat = gu.qd_xyz_to_quat(ctrl_xyz)
                quat_delta = gu.qd_transform_quat_by_quat(ctrl_quat, gu.qd_inv_quat(quat))
                rotvec = gu.qd_quat_to_rotvec(quat_delta)

                is_actuated = False
                for i in qd.static(range(3)):
                    i_d = i_d_rot_start + i
                    if dyn_state.dofs.ctrl_mode[i_d, i_b] == gs.CTRL_MODE.POSITION:
                        I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
                        kv = -dyn_info.dofs.act_bias[I_d][2]
                        force = (
                            dyn_info.dofs.act_gain[I_d] * rotvec[i]
                            + dyn_info.dofs.act_bias[I_d][0]
                            + (dyn_info.dofs.act_gain[I_d] + dyn_info.dofs.act_bias[I_d][1])
                            * dyn_state.dofs.pos[i_d, i_b]
                            + kv * (dyn_state.dofs.ctrl_vel[i_d, i_b] - dyn_state.dofs.vel[i_d, i_b])
                        )

                        func_apply_drive(i_d, i_b, 3, force, kv, dyn_state, dyn_info, rigid_info, rigid_config)

                        if qd.abs(force) > EPS:
                            is_actuated = True

                if qd.static(rigid_config.use_hibernation):
                    if is_actuated:
                        i_l = dyn_info.joints.link_idx[I_j]
                        func_wake_up_island(i_l, i_b, dyn_state, island_state, dyn_info, rigid_info, rigid_config)

    # See func_torque_and_passive_force on gating 2D struct-for (quadrants#1292).
    if qd.static(rigid_config.requires_grad and rigid_config.para_level >= gs.PARA_LEVEL.PARTIAL):
        for i_d, i_b in dyn_state.dofs.qf_passive:
            func_dof_passive_force(i_d, i_b, dyn_state, dyn_info, rigid_info, rigid_config)
    else:
        qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_d, i_b in qd.ndrange(*dyn_state.dofs.qf_passive.shape, axes=qd.static(eoa(dyn_state.dofs.qf_passive))):
            func_dof_passive_force(i_d, i_b, dyn_state, dyn_info, rigid_info, rigid_config)

    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_j, i_b in qd.ndrange(
        dyn_info.joints.type.shape[0], dyn_state.links.pos.shape[1], axes=qd.static(eoa(dyn_state.links.is_hibernated))
    ):
        I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
        if dyn_info.joints.type[I_j] == gs.JOINT_TYPE.SPHERICAL:
            is_awake = True
            if qd.static(rigid_config.use_hibernation):
                i_l = dyn_info.joints.link_idx[I_j]
                is_awake = not dyn_state.links.is_hibernated[i_l, i_b]
            if is_awake:
                i_d_start = dyn_info.joints.dof_start[I_j]
                # The spring stores 0.5 * r^T K r, with r the rotation vector of the joint orientation relative to its
                # neutral one and K the diagonal of the stiffnesses of its dofs (see get_potential_energy). The Euler
                # angles of 'dofs.pos' derive from no potential.
                i_q_start = dyn_info.joints.q_start[I_j]
                quat = qd.Vector([rigid_info.qpos[i_q_start + i, i_b] for i in range(4)], dt=gs.qd_float)
                quat0 = qd.Vector([rigid_info.qpos0[i_q_start + i, i_b] for i in range(4)], dt=gs.qd_float)
                rotvec = gu.qd_quat_to_rotvec(gu.qd_quat_mul(gu.qd_inv_quat(quat0), quat))
                stiffness_rotvec = qd.Vector.zero(gs.qd_float, 3)
                for i in qd.static(range(3)):
                    I_d = [i_d_start + i, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d_start + i
                    stiffness_rotvec[i] = dyn_info.dofs.stiffness[I_d] * rotvec[i]
                # MuJoCo pulls each component of r by its own stiffness, which is the gradient of the energy for equal
                # stiffnesses alone, K r being along r then. The dofs are the angular velocity w in the child frame,
                # which moves r at dr/dt = Jr^-1(r) w, so the gradient is the torque -Jr^-T(r) K r, with
                # Jr^-T(r) = I - 0.5 [r]x + c [r]x^2 and c = 1 / theta^2 - cot(theta / 2) / (2 theta).
                torque = -stiffness_rotvec
                if qd.static(not rigid_config.enable_mujoco_compatibility):
                    # c = -(d(sinc) / d(theta) / theta) / sinc with sinc = sin(theta / 2) / theta, accurate down to
                    # theta = 0, where c tends to 1 / 12
                    _, sinc_half, sinc_half_deriv = gu.qd_half_angle_terms(rotvec.norm_sqr())
                    rotvec_cross = rotvec.cross(stiffness_rotvec)
                    torque = torque + 0.5 * rotvec_cross + (sinc_half_deriv / sinc_half) * rotvec.cross(rotvec_cross)
                for i in qd.static(range(3)):
                    func_add_safe_backward([i_d_start + i, i_b], torque[i], dyn_state.dofs.qf_passive, BW)


@qd.func
def func_update_acc(
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    update_cacc: qd.template(),
    is_backward: qd.template(),
):
    """Compute the Cartesian accelerations of every awake link of every env, per kinematic root.

    A root takes one thread, or a few lanes of a block of the level sweep under enable_level_sweep (see
    func_sweep_links_by_level in forward_kinematics.py).

    A tree root reads the acceleration of its static parent, the gravity term alone, so the walk covers the static
    links of the root ahead of its trees: one walk keeps the link body inlined once in the kernel, where a static pass
    and a tree pass would inline it twice. Differentiability wants the loop outermost in its kernel, which it is.
    """
    # See func_compute_mass_matrix_and_link_force
    if qd.static(rigid_config.enable_level_sweep and not is_backward):
        func_sweep_links_by_level(
            dyn_state,
            dyn_info,
            rigid_info,
            rigid_config,
            sweep_pass=LINK_SWEEP_PASS.ACCELERATION,
            update_cacc=update_cacc,
        )
    else:
        func_update_acc_by_root(dyn_state, dyn_info, rigid_info, rigid_config, update_cacc)


@qd.func
def func_update_acc_by_root(
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    update_cacc: qd.template(),
):
    """Propagate bias or solved accelerations from the root to each link, parents before children."""
    qd.loop_config(name="update_acc", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_r, i_b in qd.ndrange(
        rigid_info.roots_link_idx.shape[0],
        dyn_state.dofs.ctrl_mode.shape[1],
        axes=qd.static(eoa(dyn_state.dofs.ctrl_mode)),
    ):
        i_rl = rigid_info.roots_link_idx[i_r]
        i_l_end = rigid_info.links_root_end[i_rl]
        for i_l in range(i_rl, i_l_end):
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            if dyn_info.links.root_idx[I_l] == i_rl and func_is_awake_link(i_l, i_b, dyn_state, rigid_config):
                func_update_acc_link(i_l, i_b, dyn_state, dyn_info, rigid_info, rigid_config, update_cacc)


@qd.func
def func_bias_force(dyn_state: DynState, dyn_info: DynInfo, rigid_config: qd.template()):
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.dofs.qf_bias))):
        is_awake = True
        if qd.static(rigid_config.use_hibernation):
            is_awake = not dyn_state.links.is_hibernated[i_l, i_b]
        if is_awake:
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l

            for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
                dyn_state.dofs.qf_bias[i_d, i_b] = dyn_state.dofs.cdof_ang[i_d, i_b].dot(
                    dyn_state.links.cfrc_ang[i_l, i_b]
                ) + dyn_state.dofs.cdof_vel[i_d, i_b].dot(dyn_state.links.cfrc_vel[i_l, i_b])

                dyn_state.dofs.force[i_d, i_b] = (
                    dyn_state.dofs.qf_passive[i_d, i_b]
                    - dyn_state.dofs.qf_bias[i_d, i_b]
                    + dyn_state.dofs.qf_applied[i_d, i_b]
                )

                dyn_state.dofs.qf_smooth[i_d, i_b] = dyn_state.dofs.force[i_d, i_b]


@qd.func
def func_compute_qacc(dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()):
    # The smooth acceleration, one block of the mass matrix at a time over every environment (see
    # func_solve_mass_per_env for what a block is), the blocks of the sleeping dofs left as they are. The fused mass
    # factor solves it already where enable_fused_smooth_acc_solve holds (see rigid/data.py). It reads the smooth force
    # from qf_smooth, as the constraint solve does, so that the backward pass reverses both through one array.
    if qd.static(rigid_config.enable_tree_factor):
        # The smooth force of a dof sums forces over its whole subtree, whose rounding error dwarfs the inertia of a
        # link in fp32, so the bias forces enter the solve through the links they act on
        qd.loop_config(name="solve_smooth_acc", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_t, i_b in qd.ndrange(
            rigid_info.trees_root_idx.shape[0],
            dyn_state.dofs.acc_smooth.shape[1],
            axes=qd.static(eoa(dyn_state.dofs.acc_smooth)),
        ):
            if func_is_awake_tree(i_t, i_b, dyn_state, rigid_info, rigid_config):
                i_d_start = rigid_info.trees_dof_start[i_t]
                for i_d in range(i_d_start, i_d_start + rigid_info.trees_n_dofs[i_t]):
                    if func_has_link_inertia(i_d, rigid_info):
                        rigid_info.dofs_link_force[i_d, i_b] = qd.Vector.zero(gs.qd_float, 6)
                    dyn_state.dofs.acc_smooth[i_d, i_b] = (
                        dyn_state.dofs.qf_passive[i_d, i_b] + dyn_state.dofs.qf_applied[i_d, i_b]
                    )
                func_add_tree_bias_force(i_t, i_b, dyn_state, dyn_info, rigid_info, rigid_config)
                func_solve_tree(
                    i_t,
                    i_b,
                    dyn_state.dofs.acc_smooth,
                    dyn_state.dofs.acc_smooth,
                    dyn_state,
                    rigid_info,
                    has_link_force=True,
                )
    elif qd.static(not rigid_config.enable_fused_smooth_acc_solve):
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_d, i_b in qd.ndrange(*dyn_state.dofs.acc_smooth.shape, axes=qd.static(eoa(dyn_state.dofs.is_hibernated))):
            is_hibernated = dyn_state.dofs.is_hibernated[i_d, i_b] if qd.static(rigid_config.use_hibernation) else False
            if rigid_info.dofs_mass_block_start[i_d] == i_d and not is_hibernated:
                i_d_end = rigid_info.dofs_mass_block_end[i_d]
                func_solve_mass_block(
                    i_b, i_d, i_d_end, dyn_state.dofs.qf_smooth, dyn_state.dofs.acc_smooth, rigid_info, rigid_config
                )

    # A hibernated tree keeps the acceleration it was put to sleep with
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_t, i_b in qd.ndrange(
        rigid_info.trees_root_idx.shape[0], dyn_state.dofs.ctrl_mode.shape[1], axes=qd.static(eoa(dyn_state.dofs.acc))
    ):
        if func_is_awake_tree(i_t, i_b, dyn_state, rigid_info, rigid_config):
            i_d_start = rigid_info.trees_dof_start[i_t]
            for i_d in range(i_d_start, i_d_start + rigid_info.trees_n_dofs[i_t]):
                dyn_state.dofs.acc[i_d, i_b] = dyn_state.dofs.acc_smooth[i_d, i_b]


@qd.func
def func_is_midpoint_eligible(
    i_l: int, i_b: int, dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Whether the link is a free link eligible for midpoint integration this step.

    Eligible: a 6-DOF free-joint link that is its own whole kinematic tree (no parent, and no DOF-bearing descendant, so
    its mass block holds its own DOFs alone, see dofs_mass_block_start in rigid/data.py), and unconstrained this step
    (no contact on the link, fixed children included, and no connect/weld/screw equality, per the involvement flag the
    assembly writes, see is_constrained in rigid/data.py). The flag covers dynamically registered constraints, and
    entities merged at build time via attach fail the tree tests. A constrained link keeps the standard update: the
    solver resolves the constraint impulse at the current configuration, and the discrete free rigid-body equation would
    count it again. In the MuJoCo compatibility mode, a link with fixed children keeps the standard update.
    """
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    is_eligible = False
    if dyn_info.links.n_dofs[I_l] == 6 and dyn_info.links.parent_idx[I_l] == -1:
        i_j = dyn_info.links.joint_start[I_l]
        I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
        i_d_start = dyn_info.links.dof_start[I_l]
        is_eligible = (
            dyn_info.joints.type[I_j] == gs.JOINT_TYPE.FREE
            and rigid_info.dofs_mass_block_end[i_d_start] <= dyn_info.links.dof_end[I_l]
        )
        if is_eligible:
            # The assembly marks the link a constraint acts on, a fixed child included, so the whole root is scanned.
            for j_l in range(i_l, rigid_info.links_root_end[i_l]):
                J_l = [j_l, i_b] if qd.static(rigid_config.batch_links_info) else j_l
                if dyn_info.links.root_idx[J_l] == i_l and dyn_state.links.is_constrained[j_l, i_b]:
                    is_eligible = False
        # MuJoCo integrates a lone link only, so its compatibility mode leaves a composite on the standard update.
        if qd.static(rigid_config.enable_mujoco_compatibility):
            if is_eligible and func_has_fixed_children(i_l, i_b, dyn_info, rigid_info, rigid_config):
                is_eligible = False
    return is_eligible


@qd.func
def func_has_fixed_children(i_l: int, i_b: int, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()):
    """Whether the kinematic root of the free root link holds links other than the root link itself."""
    has_fixed_children = False
    for j_l in range(i_l + 1, rigid_info.links_root_end[i_l]):
        J_l = [j_l, i_b] if qd.static(rigid_config.batch_links_info) else j_l
        if dyn_info.links.root_idx[J_l] == i_l:
            has_fixed_children = True
    return has_fixed_children


@qd.func
def func_is_midpoint_aligned(i_l: int, i_b: int, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()):
    """Whether the center of mass of the free link, fixed children included, sits at its joint origin.

    Alignment moves the frame of an aligned free link onto its center of mass at load, and the build shrinks the mass
    block of such a link to single DOFs, which no other link gets. A link without fixed children reads its own inertial
    position. Such a link keeps the standard translation update, so the position update and the velocity recovery
    both read this (see func_midpoint_free_link).
    """
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    i_d_start = dyn_info.links.dof_start[I_l]
    is_aligned = False
    if rigid_info.dofs_mass_block_end[i_d_start] == i_d_start + 1:
        is_aligned = True
    elif not func_has_fixed_children(i_l, i_b, dyn_info, rigid_info, rigid_config):
        inertial_pos = dyn_info.links.inertial_pos[I_l]
        is_aligned = inertial_pos[0] == 0.0 and inertial_pos[1] == 0.0 and inertial_pos[2] == 0.0
    return is_aligned


@qd.func
def func_midpoint_free_link(
    i_l: int,
    i_b: int,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_backward: qd.template(),
):
    """Integrate the velocities of a free link over one substep with the implicit midpoint rule, so that a
    tumbling link keeps its kinetic energy and angular momentum.

    Solves the free rigid-body equation I * (w_next - w) / dt = tau - w_mid x (I * w_mid) for the midpoint angular
    velocity w_mid = (w + w_next) / 2 by Newton iteration with backtracking, in a frame of the link where I is constant:
    the inertial frame of a lone link, or the link frame of a composite. Outside the MuJoCo compatibility mode,
    armature, damping and servo gains add to the derivative terms only, along the link axes for the angular DOFs and the
    world axes for the linear ones. The midpoint rule preserves the quadratic invariants of torque-free tumbling
    (kinetic energy, squared angular momentum). A center of mass at the joint origin keeps the standard translation
    update. Otherwise the coupled midpoint center-of-mass velocity has a closed form, with gravity applied in the
    accelerating frame, and a linear augmentation couples the rotation to it through the origin.

    Autodiff cannot reverse the Newton iteration, so the solve stores the converged velocity and its residual (see
    midpoint_ang in rigid/data.py), from which the variant selected by `is_backward` resumes. Both variants write the
    same values.

    Writes acc[dofs] = (new - old) / dt, from which the integration advances the velocity, and the position with the
    midpoint velocity (see func_integrate).
    """
    EPS = rigid_info.EPS[None]
    # Newton tolerance on the residual, relative to the momentum scale (matching MuJoCo's midpoint integration)
    tol = gs.qd_float(1e-6) if qd.static(qd.lang.impl.get_runtime().default_fp == qd.f32) else gs.qd_float(1e-13)
    dt = rigid_info.substep_dt[None]
    half_dt_inv = 2.0 / dt

    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    i_d_start = dyn_info.links.dof_start[I_l]

    inertial_quat = dyn_info.links.inertial_quat[I_l]
    inertial_pos = dyn_info.links.inertial_pos[I_l]
    inertia = dyn_info.links.inertial_i[I_l]
    mass = dyn_info.links.inertial_mass[I_l]
    xquat = dyn_state.links.quat[i_l, i_b]

    # Fixed children make the link a composite. The composite inertia is constant in the link frame, so it replaces the
    # own inertial for the integration.
    if func_has_fixed_children(i_l, i_b, dyn_info, rigid_info, rigid_config):
        xmat = gu.qd_quat_to_R(xquat, EPS)
        inertial_quat = gu.qd_identity_quat()
        inertial_pos = xmat.transpose() @ (dyn_state.links.root_COM[i_l, i_b] - dyn_state.links.pos[i_l, i_b])
        inertia = xmat.transpose() @ dyn_state.links.crb_inertial[i_l, i_b] @ xmat
        mass = dyn_state.links.crb_mass[i_l, i_b]
    inertial_quat_inv = gu.qd_inv_quat(inertial_quat)
    quat_x2i = gu.qd_quat_mul(inertial_quat_inv, gu.qd_inv_quat(xquat))

    # Each DOF adds to the joint-space mass its armature and the first-order damping and servo terms of the implicit
    # update (see func_mass_mat_add_diag). The angular ones sit along the link axes and add to the inertia in the
    # inertial frame, where both are constant. The linear ones sit along the world axes. MuJoCo integrates the inertia
    # of the links alone here, so its compatibility mode leaves them out.
    aug_ang = qd.Matrix.zero(gs.qd_float, 3, 3)
    aug_vel = qd.Vector.zero(gs.qd_float, 3)
    if qd.static(not rigid_config.enable_mujoco_compatibility):
        for i in qd.static(range(6)):
            i_d = i_d_start + i
            I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
            augmentation = dyn_info.dofs.armature[I_d] + dyn_state.dofs.damping_implicit[i_d, i_b] * dt
            if qd.static(i < 3):
                aug_vel[i] = augmentation
            else:
                aug_ang[i - 3, i - 3] = augmentation
    R_inertial = gu.qd_quat_to_R(inertial_quat, EPS)
    inertia_aug = inertia + R_inertial.transpose() @ aug_ang @ R_inertial

    # Angular velocity and total torque (applied + passive + constraint + external link loads) in the inertial frame.
    # The free joint's angular DOFs are in the link frame. The stored bias force is re-added to make the gyroscopic and
    # gravity terms explicit. It also carries the external link and coupling loads of every link of the tree (see
    # func_bias_force), which are stripped back out so they keep their standard-path sign: the midpoint equation and its
    # accelerating-frame gravity term regenerate only the velocity products and gravity.
    ext_ang = qd.Vector.zero(gs.qd_float, 3)
    ext_vel = qd.Vector.zero(gs.qd_float, 3)
    for j_l in range(i_l, rigid_info.links_root_end[i_l]):
        J_l = [j_l, i_b] if qd.static(rigid_config.batch_links_info) else j_l
        if dyn_info.links.root_idx[J_l] == i_l:
            ext_ang += dyn_state.links.cfrc_input_ang[j_l, i_b] + dyn_state.links.cfrc_external_ang[j_l, i_b]
            ext_vel += dyn_state.links.cfrc_input_vel[j_l, i_b] + dyn_state.links.cfrc_external_vel[j_l, i_b]
    w_local = gs.qd_vec3(
        [
            dyn_state.dofs.vel[i_d_start + 3, i_b],
            dyn_state.dofs.vel[i_d_start + 4, i_b],
            dyn_state.dofs.vel[i_d_start + 5, i_b],
        ]
    )
    tau_local = qd.Vector.zero(gs.qd_float, 3)
    for i in qd.static(range(3)):
        i_d = i_d_start + 3 + i
        qf_ext = dyn_state.dofs.cdof_ang[i_d, i_b].dot(ext_ang) + dyn_state.dofs.cdof_vel[i_d, i_b].dot(ext_vel)
        tau_local[i] = dyn_state.dofs.force[i_d, i_b] + dyn_state.dofs.qf_bias[i_d, i_b] - qf_ext
    w = gu.qd_transform_by_quat(w_local, inertial_quat_inv)
    tau_origin = gu.qd_transform_by_quat(tau_local, inertial_quat_inv)

    # A center of mass at the joint origin decouples rotation from translation
    is_aligned = func_is_midpoint_aligned(i_l, i_b, dyn_info, rigid_info, rigid_config)

    force = qd.Vector.zero(gs.qd_float, 3)
    com = qd.Vector.zero(gs.qd_float, 3)
    tau_com = tau_origin
    if not is_aligned:
        force_world = qd.Vector.zero(gs.qd_float, 3)
        for i in qd.static(range(3)):
            i_d = i_d_start + i
            qf_ext = dyn_state.dofs.cdof_ang[i_d, i_b].dot(ext_ang) + dyn_state.dofs.cdof_vel[i_d, i_b].dot(ext_vel)
            force_world[i] = dyn_state.dofs.force[i_d, i_b] + dyn_state.dofs.qf_bias[i_d, i_b] - qf_ext
        force = gu.qd_transform_by_quat(force_world, quat_x2i)
        com = gu.qd_transform_by_quat(inertial_pos, inertial_quat_inv)
        tau_com = tau_origin - com.cross(force)

    # A linear augmentation on a link whose center of mass is off the joint origin couples the rotation to the
    # translation (see the residual below). Diagonal along the world axes, it is expressed in the inertial frame.
    gravity = qd.Vector.zero(gs.qd_float, 3)
    aug_vel_mat = qd.Matrix.zero(gs.qd_float, 3, 3)
    mass_inv_mat = qd.Matrix.zero(gs.qd_float, 3, 3)
    is_coupled = False
    if not is_aligned:
        i_e = dyn_info.links.entity_idx[I_l]
        gravity_world = rigid_info.gravity[i_b] * (1.0 - dyn_info.entities.gravity_compensation[i_e])
        gravity = gu.qd_transform_by_quat(gravity_world, quat_x2i)
        is_coupled = aug_vel[0] > 0.0 or aug_vel[1] > 0.0 or aug_vel[2] > 0.0
        if is_coupled:
            R_x2i = gu.qd_quat_to_R(quat_x2i, EPS)
            aug_vel_mat_world = qd.Matrix.zero(gs.qd_float, 3, 3)
            mass_inv_mat_world = qd.Matrix.zero(gs.qd_float, 3, 3)
            for i in qd.static(range(3)):
                aug_vel_mat_world[i, i] = aug_vel[i]
                mass_inv_mat_world[i, i] = 1.0 / (mass + aug_vel[i])
            aug_vel_mat = R_x2i @ aug_vel_mat_world @ R_x2i.transpose()
            mass_inv_mat = R_x2i @ mass_inv_mat_world @ R_x2i.transpose()
    skew_com = gu.qd_vec_to_skew(com)
    identity = qd.Matrix.identity(gs.qd_float, 3)
    # Newton iteration with backtracking line search on the residual of the rotational midpoint equation. The residual
    # is r(w_mid) = 2/dt * (I + E) * (w_mid - w) + w_mid x (I * w_mid) - tau - com x (E_lin * a_origin). The last term
    # is the moment of the linear augmentation E_lin. The translation midpoint gives a_origin = a_com - a_rel, with
    # (m * Id + E_lin) @ a_com = f + m * g + E_lin @ a_rel and a_rel = alpha x com + w_mid x (w_mid x com). Each
    # candidate is evaluated once. An accepted one takes a Newton step, a rejected one halves the step.
    # The integration the backward pass reverses resumes from the velocity the solve converged to and takes one Newton
    # step on the residual shifted by the one stored there. The step is zero in value, and its derivative with respect
    # to the data of the equation is the one the implicit function theorem gives at the solution. The residual of the
    # step being zero, the derivative of the inverse Jacobian drops out. The inverse is read back from the solve, as
    # reversing its computation would only slow down the compilation.
    w_mid = w
    w_try = w
    r_conv = qd.Vector.zero(gs.qd_float, 3)
    if qd.static(is_backward):
        w_try = dyn_state.links.midpoint_ang[i_l, i_b]
        r_conv = dyn_state.links.midpoint_res[i_l, i_b]
    r_mid = qd.Vector.zero(gs.qd_float, 3)
    delta = qd.Vector.zero(gs.qd_float, 3)
    step = gs.qd_float(1.0)
    r_norm_sq = gs.qd_float(-1.0)
    tau_com_norm = gs.qd_float(0.0)
    if qd.static(not is_backward):
        tau_com_norm = tau_com.norm()
    n_newton_iters = 0
    n_backtracks = 0
    for _ in range(1 if qd.static(is_backward) else 100 * 21):
        momentum = inertia @ w_try
        r = half_dt_inv * (inertia_aug @ (w_try - w)) + w_try.cross(momentum) - tau_com - r_conv
        if is_coupled:
            alpha = half_dt_inv * (w_try - w)
            a_rel = alpha.cross(com) + w_try.cross(w_try.cross(com))
            a_origin = mass_inv_mat @ (force + mass * gravity + aug_vel_mat @ a_rel) - a_rel
            r = r - com.cross(aug_vel_mat @ a_origin)
        is_accepted = True
        is_converged = False
        r_try_norm_sq = gs.qd_float(0.0)
        if qd.static(not is_backward):
            r_try_norm_sq = r.norm_sqr()
            is_accepted = r_norm_sq < 0.0 or r_try_norm_sq < r_norm_sq
        if is_accepted:
            w_mid = w_try
            r_mid = r
            if qd.static(not is_backward):
                r_norm_sq = r_try_norm_sq
                threshold = tol * (tau_com_norm + half_dt_inv * momentum.norm())
                is_converged = r_norm_sq <= threshold**2
            # The backward pass needs the Jacobian at the solution, where the solve itself takes no step
            has_newton_step = not is_converged
            if qd.static(rigid_config.requires_grad):
                has_newton_step = True
            if has_newton_step:
                if qd.static(is_backward):
                    delta = dyn_state.links.midpoint_jac_inv[i_l, i_b] @ (-r)
                else:
                    # J = 2/dt * (I + E) + d(w x Iw)/dw, with d(w x Iw)/dw = skew(w_mid) @ I - skew(I @ w_mid)
                    J = half_dt_inv * inertia_aug + gu.qd_vec_to_skew(w_mid) @ inertia - gu.qd_vec_to_skew(momentum)
                    if is_coupled:
                        # d(a_origin)/dw = (M^-1 @ E - Id) @ da_rel/dw, with
                        # da_rel/dw = -2/dt * skew(com) + d(w x (w x com))/dw
                        d_a_rel_d_w = -half_dt_inv * skew_com + w_mid.outer_product(com) + w_mid.dot(com) * identity
                        d_a_rel_d_w = d_a_rel_d_w - 2.0 * com.outer_product(w_mid)
                        J = J - skew_com @ aug_vel_mat @ ((mass_inv_mat @ aug_vel_mat - identity) @ d_a_rel_d_w)
                    delta = J.inverse() @ (-r)
                    if qd.static(rigid_config.requires_grad):
                        dyn_state.links.midpoint_jac_inv[i_l, i_b] = J.inverse()
                step = gs.qd_float(1.0)
                n_newton_iters += 1
                n_backtracks = 0
        else:
            step = 0.5 * step
            n_backtracks += 1
        w_try = w_mid + step * delta
        if qd.static(not is_backward):
            if is_converged or n_newton_iters == 100 or n_backtracks == 20:
                break
    if qd.static(is_backward):
        w_mid = w_try
    else:
        dyn_state.links.midpoint_ang[i_l, i_b] = w_mid
        dyn_state.links.midpoint_res[i_l, i_b] = r_mid

    # Next angular velocity in the link frame
    w_next = 2.0 * w_mid - w
    w_next_local = gu.qd_transform_by_quat(w_next, inertial_quat)
    for i in qd.static(range(3)):
        dyn_state.dofs.acc[i_d_start + 3 + i, i_b] = (w_next_local[i] - w_local[i]) / dt

    if not is_aligned:
        # Closed-form midpoint solve of the coupled translation, (2/dt * Id + skew(w_mid)) @ v_com_mid = rhs
        v_world = gs.qd_vec3(
            [
                dyn_state.dofs.vel[i_d_start, i_b],
                dyn_state.dofs.vel[i_d_start + 1, i_b],
                dyn_state.dofs.vel[i_d_start + 2, i_b],
            ]
        )
        v = gu.qd_transform_by_quat(v_world, quat_x2i)
        v_com = v + w.cross(com)
        a_com = force / mass + gravity
        if is_coupled:
            alpha = half_dt_inv * (w_mid - w)
            a_rel = alpha.cross(com) + w_mid.cross(w_mid.cross(com))
            a_com = mass_inv_mat @ (force + mass * gravity + aug_vel_mat @ a_rel)
        rhs = a_com + half_dt_inv * v_com
        denom = half_dt_inv**2 + w_mid.dot(w_mid)
        v_com_mid = (half_dt_inv * rhs + (w_mid.dot(rhs) / half_dt_inv) * w_mid - w_mid.cross(rhs)) / denom
        v_mid = v_com_mid - w_mid.cross(com)
        v_next = 2.0 * v_mid - v
        # The world-frame linear velocity goes through the estimated next orientation
        w_mid_local = gu.qd_transform_by_quat(w_mid, inertial_quat)
        dquat = gu.qd_rotvec_to_quat(w_mid_local * dt)
        xquat_next = gu.qd_transform_quat_by_quat(dquat, xquat)
        v_next_world = gu.qd_transform_by_quat(gu.qd_transform_by_quat(v_next, inertial_quat), xquat_next)
        for i in qd.static(range(3)):
            dyn_state.dofs.acc[i_d_start + i, i_b] = (v_next_world[i] - v_world[i]) / dt


@qd.func
def func_midpoint_free_links(
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_backward: qd.template(),
):
    """Run the midpoint integration of every awake free link eligible for it (see func_midpoint_free_link)."""
    # Only the root of a moving tree can be a standalone free link
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_t, i_b in qd.ndrange(
        rigid_info.trees_root_idx.shape[0],
        dyn_state.links.pos.shape[1],
        axes=qd.static(eoa(dyn_state.links.is_hibernated)),
    ):
        if func_is_awake_tree(i_t, i_b, dyn_state, rigid_info, rigid_config):
            i_l = rigid_info.trees_root_idx[i_t]
            if func_is_midpoint_eligible(i_l, i_b, dyn_state, dyn_info, rigid_info, rigid_config):
                func_midpoint_free_link(i_l, i_b, dyn_state, dyn_info, rigid_info, rigid_config, is_backward)


@qd.func
def func_integrate_dof_vel(i_d: int, i_b: int, dyn_state: DynState, rigid_info: RigidInfo, rigid_config: qd.template()):
    is_awake = True
    if qd.static(rigid_config.use_hibernation):
        is_awake = not dyn_state.dofs.is_hibernated[i_d, i_b]
    if is_awake:
        dyn_state.dofs.vel_next[i_d, i_b] = (
            dyn_state.dofs.vel[i_d, i_b] + dyn_state.dofs.acc[i_d, i_b] * rigid_info.substep_dt[None]
        )


@qd.func
def func_integrate(
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_backward: qd.template(),
):
    """Integrate the velocities and positions of the awake degrees of freedom over one substep, from dofs.acc.

    The damping is made implicit first (see func_implicit_damping), and the integrated state lands in vel_next and
    qpos_next (see func_copy_next_to_state). It is the last pass of the substep reading the mass matrix of the sleeping
    trees, so it marks it updated (see is_hibernated_mass_mat_updated in rigid/data.py). `is_backward` selects the
    variant of the midpoint integration that autodiff reverses (see func_midpoint_free_link).
    """
    if qd.static(rigid_config.integrator != gs.integrator.approximate_implicitfast):
        func_implicit_damping(dyn_state, dyn_info, rigid_info, rigid_config)

    if qd.static(rigid_config.use_hibernation):
        for i_b in range(rigid_info.is_hibernated_mass_mat_updated.shape[0]):
            rigid_info.is_hibernated_mass_mat_updated[i_b] = True

    # Standalone free links advance with the implicit midpoint rule under the velocity-implicit integrators. It gives
    # their acceleration, from which the velocity advances as for any other DOF, while their position advances with the
    # midpoint velocity.
    if qd.static(rigid_config.integrator != gs.integrator.Euler):
        func_midpoint_free_links(dyn_state, dyn_info, rigid_info, rigid_config, is_backward)

    # See func_torque_and_passive_force on gating 2D struct-for (quadrants#1292).
    if qd.static(rigid_config.requires_grad and rigid_config.para_level >= gs.PARA_LEVEL.PARTIAL):
        for i_d, i_b in dyn_state.dofs.vel_next:
            func_integrate_dof_vel(i_d, i_b, dyn_state, rigid_info, rigid_config)
    else:
        qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_d, i_b in qd.ndrange(*dyn_state.dofs.vel_next.shape, axes=qd.static(eoa(dyn_state.dofs.vel_next))):
            func_integrate_dof_vel(i_d, i_b, dyn_state, rigid_info, rigid_config)

    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    # A link may carry several joints, each integrated by its own type from its own coordinates.
    # FIXME: quadrants#1290 - reversing a loop over the joints of each link fails to compile or gives a wrong gradient,
    # so one loop runs over all the joints, looking up the link of each.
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

            # A free link integrated with the midpoint rule moves with its midpoint velocity, its translation too unless its
            # center of mass sits at its joint origin (see func_midpoint_free_link)
            is_midpoint_ang = False
            is_midpoint_vel = False
            if qd.static(rigid_config.integrator != gs.integrator.Euler):
                if joint_type == gs.JOINT_TYPE.FREE:
                    if func_is_midpoint_eligible(i_l, i_b, dyn_state, dyn_info, rigid_info, rigid_config):
                        is_midpoint_ang = True
                        is_midpoint_vel = not func_is_midpoint_aligned(i_l, i_b, dyn_info, rigid_info, rigid_config)

            if joint_type == gs.JOINT_TYPE.FREE:
                pos = qd.Vector(
                    [
                        rigid_info.qpos[i_q_start, i_b],
                        rigid_info.qpos[i_q_start + 1, i_b],
                        rigid_info.qpos[i_q_start + 2, i_b],
                    ]
                )
                vel = qd.Vector(
                    [
                        dyn_state.dofs.vel_next[i_d_start, i_b],
                        dyn_state.dofs.vel_next[i_d_start + 1, i_b],
                        dyn_state.dofs.vel_next[i_d_start + 2, i_b],
                    ]
                )
                if is_midpoint_vel:
                    for i in qd.static(range(3)):
                        vel[i] = 0.5 * (vel[i] + dyn_state.dofs.vel[i_d_start + i, i_b])
                pos_next = pos + vel * rigid_info.substep_dt[None]
                for i in qd.static(range(3)):
                    rigid_info.qpos_next[i_q_start + i, i_b] = pos_next[i]
            if joint_type == gs.JOINT_TYPE.SPHERICAL or joint_type == gs.JOINT_TYPE.FREE:
                rot_offset = 3 if joint_type == gs.JOINT_TYPE.FREE else 0
                quat = qd.Vector(
                    [
                        rigid_info.qpos[i_q_start + rot_offset + 0, i_b],
                        rigid_info.qpos[i_q_start + rot_offset + 1, i_b],
                        rigid_info.qpos[i_q_start + rot_offset + 2, i_b],
                        rigid_info.qpos[i_q_start + rot_offset + 3, i_b],
                    ]
                )
                ang = qd.Vector(
                    [
                        dyn_state.dofs.vel_next[i_d_start + rot_offset + 0, i_b],
                        dyn_state.dofs.vel_next[i_d_start + rot_offset + 1, i_b],
                        dyn_state.dofs.vel_next[i_d_start + rot_offset + 2, i_b],
                    ]
                )
                if is_midpoint_ang:
                    for i in qd.static(range(3)):
                        ang[i] = 0.5 * (ang[i] + dyn_state.dofs.vel[i_d_start + rot_offset + i, i_b])
                dquat = gu.qd_rotvec_to_quat(ang * rigid_info.substep_dt[None])
                quat_next = gu.qd_transform_quat_by_quat(dquat, quat)
                for i in qd.static(range(4)):
                    rigid_info.qpos_next[i_q_start + i + rot_offset, i_b] = quat_next[i]
            else:
                # A revolute or prismatic joint holds one coordinate, moved by its one dof
                rigid_info.qpos_next[i_q_start, i_b] = (
                    rigid_info.qpos[i_q_start, i_b]
                    + dyn_state.dofs.vel_next[i_d_start, i_b] * rigid_info.substep_dt[None]
                )


@qd.func
def func_clear_external_wrench(
    dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Clear the external wrench of every link, and count the substep in the settled-step counter of every awake link.

    The external wrench of a substep is consumed once integrated: the bias force and the midpoint integration read it,
    and the coupler accumulates the next one after the substep. It is cleared after the integration and apart from it,
    since the reversal of the integration reads it.
    """
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_l, i_b in qd.ndrange(*dyn_state.links.pos.shape, axes=qd.static(eoa(dyn_state.links.cfrc_external_ang))):
        dyn_state.links.cfrc_external_ang[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
        dyn_state.links.cfrc_external_vel[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
        if qd.static(rigid_config.use_hibernation):
            if not dyn_state.links.is_hibernated[i_l, i_b]:
                func_count_settled_step(i_l, i_b, dyn_state, dyn_info, rigid_info, rigid_config)


@qd.func
def func_count_settled_step(
    i_l: int, i_b: int, dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Count this substep in the settled-step counter of awake link i_l of env i_b.

    The counter (see n_settled_steps in rigid/data.py) grows, up to hibernation_min_steps, while the largest dof speed
    of the link stays below the hibernation tolerance, and drops to zero the step it exceeds it. The speed of a dof is
    its next velocity scaled by dof_length (1 for translation, the swept radius for rotation), so the tolerance is one
    linear speed for every kind of dof: the rotational jitter of a small link is a tiny surface speed and counts as
    rest. An actuated link stays awake, since the actuation pass wakes any sleeping link it actuates (see
    func_torque_and_passive_force).
    """
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    EPS = rigid_info.EPS[None]
    speed_max = gs.qd_float(0.0)
    is_driven = False
    for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
        I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
        speed_max = qd.max(speed_max, dyn_info.dofs.dof_length[I_d] * qd.abs(dyn_state.dofs.vel_next[i_d, i_b]))
        if qd.abs(dyn_state.dofs.qf_applied[i_d, i_b]) > EPS:
            is_driven = True
    if speed_max < rigid_info.hibernation_thresh_vel[None] and not is_driven:
        if dyn_state.links.n_settled_steps[i_l, i_b] < rigid_config.hibernation_min_steps:
            dyn_state.links.n_settled_steps[i_l, i_b] = dyn_state.links.n_settled_steps[i_l, i_b] + 1
    else:
        dyn_state.links.n_settled_steps[i_l, i_b] = 0


@register_custom_backward(kernel_manual_compute_qacc_bw)
@qd.kernel(fastcache=True)
def kernel_compute_smooth_qacc(
    dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """
    Factor the mass matrix and solve the smooth acceleration.

    A differentiable scene launches this part of the forward dynamics on its own, to reverse it together with the
    constraint solve (see kernel_forward_dynamics_without_qacc).
    """
    func_factor_mass(
        dyn_state, dyn_info, rigid_info, rigid_config, assembly=MASS_MAT_ASSEMBLY.FACTOR, implicit_damping=False
    )
    func_compute_qacc(dyn_state, dyn_info, rigid_info, rigid_config)


@reversed_with(is_backward=True)
@qd.kernel(fastcache=True)
def kernel_integrate(
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_backward: qd.template(),
):
    """Run the integration of a substep on its own (see func_integrate)."""
    func_integrate(dyn_state, dyn_info, rigid_info, rigid_config, is_backward)


@reversed_with(is_backward=True)
@qd.kernel(fastcache=True)
def kernel_torque_and_passive_force(
    dyn_state: DynState,
    island_state: IslandState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_backward: qd.template(),
):
    """Compute applied actuator forces, implicit drive damping, and passive spring-damper forces of a substep."""
    func_torque_and_passive_force(dyn_state, island_state, dyn_info, rigid_info, rigid_config, is_backward)


@register_custom_backward(kernel_manual_forward_dynamics_without_qacc_bw)
@qd.kernel(fastcache=True)
def kernel_forward_dynamics_without_qacc(
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_backward: qd.template(),
):
    """
    Assemble the mass matrix and bias forces of a substep, without factoring the mass matrix or solving qacc.

    A differentiable scene launches actuation and passive forces ahead of this pass (see kernel_torque_and_passive_force)
    and factors the mass matrix apart (see kernel_compute_smooth_qacc), since the backward pass seeds mass_mat.grad via
    the implicit function theorem (see kernel_manual_compute_qacc_bw in manual_bw.py) and reverses the mass-matrix and
    Newton-Euler sweeps here without atomics (see kernel_manual_forward_dynamics_without_qacc_bw).
    """
    func_update_acc(dyn_state, dyn_info, rigid_info, rigid_config, update_cacc=False, is_backward=is_backward)
    has_implicit_damping = qd.static(rigid_config.integrator == gs.integrator.approximate_implicitfast)
    func_compute_mass_matrix_and_link_force(
        dyn_state, dyn_info, rigid_info, rigid_config, MASS_MAT_ASSEMBLY.ASSEMBLE, has_implicit_damping, is_backward
    )
    func_bias_force(dyn_state, dyn_info, rigid_config)


@qd.func
def func_implicit_damping(dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()):
    """Make the damping of the integration implicit, from the acceleration the constraint solver left in dofs.acc.

    The damped acceleration solves (M + hD) a' = M a, applied as the correction a' = a - (M + hD)^-1 (hD a) on the
    trees carrying a damping term, whose factor takes hD (see func_has_implicit_damping_tree). In MuJoCo compatibility
    mode those trees re-solve their acceleration from the forces instead, (M + hD) a' = f, and under the implicitfast
    integrator every awake tree does, as MuJoCo does.
    """
    B = rigid_info.mass_mat.shape[2]

    # Only the block solve needs the rows of the joint-space factor
    is_tree_solve = qd.static(rigid_config.enable_tree_factor and not rigid_config.enable_mujoco_compatibility)
    assembly = qd.static(MASS_MAT_ASSEMBLY.DIAGONAL if is_tree_solve else MASS_MAT_ASSEMBLY.FACTOR)
    func_factor_mass(dyn_state, dyn_info, rigid_info, rigid_config, assembly, implicit_damping=True)

    # The correction moves the damped DOFs alone, and a constraint solve short of its fixed point integrates as the
    # bounded step it took. Re-solving from the force balance integrates its residual as M^-1 r, a spurious impulse on
    # a light link, which the compatibility mode reproduces.
    if qd.static(not rigid_config.enable_mujoco_compatibility):
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_d, i_b in qd.ndrange(*dyn_state.dofs.acc.shape, axes=qd.static(eoa(dyn_state.dofs.qf_damping_implicit))):
            dyn_state.dofs.qf_damping_implicit[i_d, i_b] = (
                dyn_state.dofs.damping_implicit[i_d, i_b] * rigid_info.substep_dt[None] * dyn_state.dofs.acc[i_d, i_b]
            )

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_t, i_b in qd.ndrange(rigid_info.trees_root_idx.shape[0], B, axes=qd.static(eoa(dyn_state.dofs.acc))):
        # A tree without a damping term has a zero correction and keeps its smooth factor, so the pass takes the awake
        # trees whose factor carries hD alone: re-solving such a tree would only reproduce the acceleration the
        # constraint solver holds, up to rounding
        is_solved = func_is_awake_tree(i_t, i_b, dyn_state, rigid_info, rigid_config)
        if qd.static(not rigid_config.enable_mujoco_compatibility or rigid_config.integrator == gs.integrator.Euler):
            if is_solved:
                is_solved = func_has_implicit_damping_tree(i_t, i_b, dyn_state, rigid_info)
        if is_solved:
            i_d_tree_start = rigid_info.trees_dof_start[i_t]
            i_d_tree_end = i_d_tree_start + rigid_info.trees_n_dofs[i_t]
            # The compatibility mode also solves the trees carrying no damping term, whose smooth factor is left in
            # mass_mat_L alone, the Hessian having taken over the scratch of the trees
            if qd.static(is_tree_solve):
                func_solve_tree(
                    i_t,
                    i_b,
                    dyn_state.dofs.qf_damping_implicit,
                    dyn_state.dofs.qacc_damping_implicit,
                    dyn_state,
                    rigid_info,
                    has_link_force=False,
                )
            else:
                # One solve per mass block of the tree (see func_solve_mass_per_env), in a form autodiff accepts
                for i_d in range(i_d_tree_start, i_d_tree_end):
                    if rigid_info.dofs_mass_block_start[i_d] == i_d:
                        i_d_end = rigid_info.dofs_mass_block_end[i_d]
                        if qd.static(not rigid_config.enable_mujoco_compatibility):
                            func_solve_mass_block(
                                i_b,
                                i_d,
                                i_d_end,
                                dyn_state.dofs.qf_damping_implicit,
                                dyn_state.dofs.qacc_damping_implicit,
                                rigid_info,
                                rigid_config,
                            )
                        else:
                            func_solve_mass_block(
                                i_b, i_d, i_d_end, dyn_state.dofs.force, dyn_state.dofs.acc, rigid_info, rigid_config
                            )
            if qd.static(not rigid_config.enable_mujoco_compatibility):
                for i_d in range(i_d_tree_start, i_d_tree_end):
                    dyn_state.dofs.acc[i_d, i_b] = (
                        dyn_state.dofs.acc[i_d, i_b] - dyn_state.dofs.qacc_damping_implicit[i_d, i_b]
                    )
