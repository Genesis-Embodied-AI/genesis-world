import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.collider.data import ColliderState
from genesis.engine.solvers.rigid.data import DynInfo, DynState, IslandState, RigidInfo
from genesis.utils.data import eoa

from . import solver
from .data import ConstraintState


@qd.kernel(fastcache=True)
def kernel_solve_adjoint_u(
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    r"""
    Solve for the adjoint vector [u] from Au = g, where A = dF/dqacc (primal Hessian on the active set) and g = dL/dqacc.
    Intuitively, [u] is a sensitivity vector that translates the upstream gradient dL/dqacc into the primal space.
    This adjoint vector [u] can be used an intermediate variable to compute the downstream gradients. Since A is a
    Semi-Positive Definite (SPD) matrix, we can solve A * u = g using either Cholesky decomposition or CG solver.
    When Newton solver was used, we reuse the Cholesky decomposition of A (= L * L^T) to solve A * u = g. Otherwise,
    we use CG solver.

    Specifically, A = M + J^T * diag(D) * J, where M = mass matrix, J = Jacobian, diag(D) = diagonal matrix of efc_D.
    The gradient g sums the one of the acceleration and the direct one of the constraint forces: efc_force is
    -D * (J qacc - aref) on an active row and a constant otherwise, so g += J^T * (-D * dL/defc_force). The total force
    the solve writes sums J^T * efc_force (see kernel_resolve_post), so dL/defc_force first takes J * dL/dforce.
    """
    B = constraint_state.bw_u.shape[1]
    n_dofs = constraint_state.bw_u.shape[0]
    n_entities = dyn_info.entities.link_start.shape[0]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_row, i_b in qd.ndrange(*constraint_state.bw_Ju.shape, axes=qd.static(eoa(constraint_state.qacc_grad))):
        if i_row < constraint_state.n_rows[i_b] and constraint_state.is_active[i_row, i_b] != 0:
            # The total force depends on the Jacobian too, which is left out: the midpoint integration reads it on free
            # links of frictionloss rows at most, of constant Jacobian (see 'RigidSolver._constraint_force_grad')
            efc_force_grad = constraint_state.efc_force.grad[i_row, i_b]
            for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                efc_force_grad = (
                    efc_force_grad + constraint_state.jac[i_row, i_d, i_b] * dyn_state.dofs.force.grad[i_d, i_b]
                )
            constraint_state.efc_force.grad[i_row, i_b] = efc_force_grad
            Jaref_grad = -constraint_state.efc_D[i_row, i_b] * efc_force_grad
            for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                qd.atomic_add(constraint_state.qacc_grad[i_d, i_b], constraint_state.jac[i_row, i_d, i_b] * Jaref_grad)

    # Initialize u
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_d, i_b in qd.ndrange(*constraint_state.bw_u.shape, axes=qd.static(eoa(constraint_state.bw_u))):
        constraint_state.bw_u[i_d, i_b] = 0.0

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_b in range(B):
        # An unconstrained Newton env (n_rows == 0) has no reliable nt_H factor (the GPU tiled pass skips it), so it
        # solves M u = g via CG alongside CG-solver envs.
        is_cholesky = False
        has_shifted_factor = False
        if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
            if constraint_state.n_rows[i_b] > 0:
                is_cholesky = True
                for i_island in range(island_state.n_islands[i_b]):
                    if constraint_state.island.is_factor_shifted[i_island, i_b]:
                        has_shifted_factor = True

        # r = g - A * 0 = g ; p = r ; u = 0
        r_sq = gs.qd_float(0.0)
        for i_d in range(n_dofs):
            g_i = constraint_state.qacc_grad[i_d, i_b]
            constraint_state.bw_r[i_d, i_b] = g_i
            constraint_state.bw_p[i_d, i_b] = g_i
            r_sq = r_sq + g_i * g_i

        # Relative stopping target |g|^2 * EPS^2 prevents early exit on tiny upstream gradients and avoids clamped
        # denominators once CG or proximal-point refinement reaches roundoff.
        r_sq_target = r_sq * rigid_info.EPS[None] * rigid_info.EPS[None]
        max_iters = rigid_info.iterations[None]
        if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
            if is_cholesky:
                max_iters = qd.max(max_iters, 2) if has_shifted_factor else 1

        for i_iter in range(max_iters):
            if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
                if is_cholesky:
                    # Reuse the forward's per-island Cholesky factor L L^T. Unshifted solves finish in one pass;
                    # shifted factors run proximal-point refinement u <- u + (L L^T)^-1 (g - A u) against the exact
                    # unregularized active-set Hessian A = M + J^T D J below to remove shift bias on resolved modes.
                    for i_island in range(island_state.n_islands[i_b]):
                        solver.func_cholesky_solve_per_island(
                            i_b,
                            i_island,
                            constraint_state.bw_r,
                            constraint_state.bw_p,
                            island_state,
                            constraint_state,
                            rigid_config,
                        )
                    for i_d in range(n_dofs):
                        constraint_state.bw_u[i_d, i_b] = (
                            constraint_state.bw_u[i_d, i_b] + constraint_state.bw_p[i_d, i_b]
                        )
                    if not has_shifted_factor or i_iter + 1 >= max_iters:
                        break
                    for i_d in range(n_dofs):
                        constraint_state.bw_p[i_d, i_b] = constraint_state.bw_u[i_d, i_b]
            if not is_cholesky and r_sq <= r_sq_target:
                break

            # Ap = (M + J^T diag(D * active) J) * p on the current active set (shared by CG and shifted refinement).
            for i_d in range(n_dofs):
                constraint_state.bw_Ap[i_d, i_b] = 0.0
            for i_e in range(n_entities):
                for i_d in range(dyn_info.entities.dof_start[i_e], dyn_info.entities.dof_end[i_e]):
                    Mp = gs.qd_float(0.0)
                    for j_d in range(dyn_info.entities.dof_start[i_e], dyn_info.entities.dof_end[i_e]):
                        Mp = Mp + rigid_info.mass_mat[i_d, j_d, i_b] * constraint_state.bw_p[j_d, i_b]
                    constraint_state.bw_Ap[i_d, i_b] = constraint_state.bw_Ap[i_d, i_b] + Mp
            for i_row in range(constraint_state.n_rows[i_b]):
                if constraint_state.is_active[i_row, i_b] != 0:
                    Jp = gs.qd_float(0.0)
                    for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                        i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                        Jp = Jp + constraint_state.jac[i_row, i_d, i_b] * constraint_state.bw_p[i_d, i_b]
                    DJp = Jp * constraint_state.efc_D[i_row, i_b]
                    for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                        i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                        constraint_state.bw_Ap[i_d, i_b] = (
                            constraint_state.bw_Ap[i_d, i_b] + constraint_state.jac[i_row, i_d, i_b] * DJp
                        )

            if is_cholesky:
                r_sq_next = gs.qd_float(0.0)
                for i_d in range(n_dofs):
                    r_i = constraint_state.qacc_grad[i_d, i_b] - constraint_state.bw_Ap[i_d, i_b]
                    constraint_state.bw_r[i_d, i_b] = r_i
                    r_sq_next = r_sq_next + r_i * r_i
                if r_sq_next <= r_sq_target:
                    break
            else:
                # alpha = (r, r) / (p, Ap); exit once p collapses to roundoff where p^T A p underflows for PSD A.
                pAp = gs.qd_float(0.0)
                for i_d in range(n_dofs):
                    pAp = pAp + constraint_state.bw_p[i_d, i_b] * constraint_state.bw_Ap[i_d, i_b]
                if pAp <= 0.0:
                    break
                alpha = r_sq / pAp
                r_sq_next = gs.qd_float(0.0)
                for i_d in range(n_dofs):
                    constraint_state.bw_u[i_d, i_b] = (
                        constraint_state.bw_u[i_d, i_b] + alpha * constraint_state.bw_p[i_d, i_b]
                    )
                    r_i = constraint_state.bw_r[i_d, i_b] - alpha * constraint_state.bw_Ap[i_d, i_b]
                    constraint_state.bw_r[i_d, i_b] = r_i
                    r_sq_next = r_sq_next + r_i * r_i
                beta = r_sq_next / r_sq
                r_sq = r_sq_next
                for i_d in range(n_dofs):
                    constraint_state.bw_p[i_d, i_b] = (
                        constraint_state.bw_r[i_d, i_b] + beta * constraint_state.bw_p[i_d, i_b]
                    )


@qd.kernel(fastcache=True)
def kernel_compute_gradients(constraint_state: ConstraintState, rigid_info: RigidInfo):
    r"""
    Compute gradients of the loss with respect to the input variables to this solver. Note that we use the intermediate
    adjoint vector [u] computed in [kernel_solve_adjoint_u] to compute these gradients.

    Specifically, the gradients are computed as follows:
    - M_grad = -u * qacc^T
    - jac_grad = -[u * y^T + qacc * (D \odot (Ju))^T] (y = D \odot Jaref, Jaref = Jqacc - aref)
    - aref_grad = Ju \odot D
    - efc_D_grad = -Ju \odot (Jqacc - aref)
    - force_grad = u
    The gradient of the constraint forces efc_force adds to Ju in the terms of aref, efc_D and J (see
    kernel_solve_adjoint_u), and is cleared once consumed, since every substep overwrites efc_force.
    """
    B = constraint_state.bw_u.shape[1]
    n_dofs = constraint_state.bw_u.shape[0]

    # The adjoint of the mass matrix is read whole (see kernel_accumulate_constraint_solver_grads), so it is cleared
    # whole before the mass blocks are written
    for i_d, j_d, i_b in qd.ndrange(n_dofs, n_dofs, B):
        constraint_state.M_grad[i_d, j_d, i_b] = gs.qd_float(0.0)

    # force: u
    for i_d, i_b in qd.ndrange(n_dofs, B, axes=qd.static(eoa(constraint_state.force_grad))):
        constraint_state.force_grad[i_d, i_b] = constraint_state.bw_u[i_d, i_b]

    # One thread per row of every env. The reverses of the row assembly read the rows of the env alone, each over its
    # support (jac_dofs_idx), so the adjoints of a row are written there alone, zero for an inactive row: an entry
    # outside the support is structurally zero and moves nothing.
    for i_row, i_b in qd.ndrange(*constraint_state.bw_Ju.shape, axes=qd.static(eoa(constraint_state.bw_Ju))):
        if i_row < constraint_state.n_rows[i_b]:
            # Ju, and Jaref = J qacc - aref
            bw_Ju = gs.qd_float(0.0)
            Jqacc = gs.qd_float(0.0)
            for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                bw_Ju += constraint_state.jac[i_row, i_d, i_b] * constraint_state.bw_u[i_d, i_b]
                Jqacc += constraint_state.jac[i_row, i_d, i_b] * constraint_state.qacc[i_d, i_b]
            Jaref = Jqacc - constraint_state.aref[i_row, i_b]
            # y = D \odot Jaref
            y = constraint_state.efc_D[i_row, i_b] * Jaref
            constraint_state.bw_Ju[i_row, i_b] = bw_Ju

            is_active = constraint_state.is_active[i_row, i_b] != 0
            # aref: Ju \odot D, D: -Ju \odot Jaref, the gradient of efc_force adding to Ju
            bw_Ju_force = bw_Ju + constraint_state.efc_force.grad[i_row, i_b]
            aref_grad = constraint_state.efc_D[i_row, i_b] * bw_Ju_force
            constraint_state.aref_grad[i_row, i_b] = aref_grad if is_active else gs.qd_float(0.0)
            constraint_state.efc_D_grad[i_row, i_b] = -bw_Ju_force * Jaref if is_active else gs.qd_float(0.0)
            # J: -[u * y^T + qacc * (D \odot (Ju))^T]
            for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                jac_grad = -(constraint_state.bw_u[i_d, i_b] * y + constraint_state.qacc[i_d, i_b] * aref_grad)
                constraint_state.jac_grad[i_row, i_d, i_b] = jac_grad if is_active else gs.qd_float(0.0)
        constraint_state.efc_force.grad[i_row, i_b] = gs.qd_float(0.0)

    # M: -u * qacc^T, over the mass blocks the forward reads (see dofs_mass_block_start in rigid/data.py): an entry
    # outside them is structurally zero and moves nothing, so its gradient is zero.
    for i_d, i_b in qd.ndrange(n_dofs, B, axes=qd.static(eoa(constraint_state.M_grad))):
        for j_d in range(rigid_info.dofs_mass_block_start[i_d], rigid_info.dofs_mass_block_end[i_d]):
            M_grad_ij = -constraint_state.bw_u[i_d, i_b] * constraint_state.qacc[j_d, i_b]
            M_grad_ji = -constraint_state.bw_u[j_d, i_b] * constraint_state.qacc[i_d, i_b]
            constraint_state.M_grad[i_d, j_d, i_b] = (M_grad_ij + M_grad_ji) * 0.5  # symmetrize


@qd.kernel(fastcache=True)
def kernel_load_qacc_grad_from_acc_grad(
    dyn_state: DynState, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Copy the acc grad into constraint_state.qacc_grad (the input buffer consumed by kernel_solve_adjoint_u) and
    zero the source grad so the downstream implicit-function-theorem path does not re-consume it.
    """
    qd.loop_config(
        name="kernel_load_qacc_grad_from_acc_grad", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    )
    for i_d, i_b in qd.ndrange(*dyn_state.dofs.acc.shape, axes=qd.static(eoa(constraint_state.qacc_grad))):
        constraint_state.qacc_grad[i_d, i_b] = dyn_state.dofs.acc.grad[i_d, i_b]
        dyn_state.dofs.acc.grad[i_d, i_b] = gs.qd_float(0.0)


@qd.kernel(fastcache=True)
def kernel_accumulate_constraint_solver_grads(
    dyn_state: DynState, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """
    Fold the adjoint outputs of the constraint solve into the adjoints of the smooth force and the mass matrix.

    The smooth acceleration and the solve read the smooth force from qf_smooth (see func_compute_qacc), so its adjoint
    lands there, along with that of the total force the solve writes (see 'RigidSolver._constraint_force_grad'), which
    is consumed.
    """
    B = dyn_state.dofs.qf_smooth.shape[1]
    n_dofs = dyn_state.dofs.qf_smooth.shape[0]
    qd.loop_config(
        name="kernel_accumulate_constraint_solver_grads",
        serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL),
    )
    for i_d, i_b in qd.ndrange(n_dofs, B, axes=qd.static(eoa(dyn_state.dofs.qf_smooth))):
        dyn_state.dofs.qf_smooth.grad[i_d, i_b] = (
            dyn_state.dofs.qf_smooth.grad[i_d, i_b]
            + constraint_state.force_grad[i_d, i_b]
            + dyn_state.dofs.force.grad[i_d, i_b]
        )
        dyn_state.dofs.force.grad[i_d, i_b] = gs.qd_float(0.0)
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_d, j_d, i_b in qd.ndrange(n_dofs, n_dofs, B):
        rigid_info.mass_mat.grad[i_d, j_d, i_b] = (
            rigid_info.mass_mat.grad[i_d, j_d, i_b] + constraint_state.M_grad[i_d, j_d, i_b]
        )


# ---------------------------------------------------------------------------
# Manual reverses of the constraint-row assembly (equality, frictionloss, contact, joint-limit). Shared
# conventions for the kernels below.
#
# These reverses are manual because the forward assigns the row index i_row by atomic_add as it discovers the active
# rows, a data-dependent count and order outside what autograd can tape.
#
# Upstream grads: kernel_compute_gradients populates, per constraint row i_row, constraint_state.aref_grad[i_row],
# efc_D_grad[i_row] and jac_grad[i_row, i_d]. The contact and equality reverses use jac_grad, the frictionloss and
# joint-limit reverses ignore it (their jac entries are the constants 1.0 and piecewise +-1 respectively, so the
# sub-gradient w.r.t. jac is 0). Each kernel consumes these and accumulates into its own differentiable inputs.
#
# i_row row layout: the forward adds rows in the order equality -> frictionloss -> contact -> joint-limit (see
# add_equality_constraints / add_inequality_constraints in solver.py), and the manual reverses re-walk the same forward
# loops deterministically to recover their own i_row:
#   ne  = constraint_state.n_rows_equality[i_b]
#   nef = ne + constraint_state.n_rows_frictionloss[i_b]
#   equality     : seed counter at 0
#   frictionloss : seed counter at ne
#   contact      : i_row = nef + i_c_ * rows_per_contact + i_row_, with i_c_ the logical (sorted) contact index
#   joint-limit  : seed counter at nef (+ rows_per_contact * n_contacts when collision is on)
# ---------------------------------------------------------------------------
@qd.kernel(fastcache=True)
def kernel_manual_add_joint_limit_constraints_bw(
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    enable_collision: qd.template(),
):
    """Manual reverse of the joint rows of `func_add_limit_constraints`. See the section header
    above for the shared `i_row` layout and upstream-grad conventions.

    Accumulates into rigid_info.qpos.grad[i_q] and dyn_state.dofs.vel.grad[i_d].

    Chain rule (per active joint, `pos_delta < 0`):

        Forward:
            pos_delta_min = qpos[i_q] - limit_lo
            pos_delta_max = limit_hi - qpos[i_q]
            pos_delta     = min(pos_delta_min, pos_delta_max)
            sign          = +1 if pos_delta_min < pos_delta_max else -1
            jac_qvel      = sign * dofs_vel[i_d]
            imp, aref     = gu.func_imp_aref(sol_params, pos_delta, jac_qvel, pos_delta)
            diag_raw      = invweight * (1 - imp) / imp
            diag          = max(diag_raw, EPS)
            efc_D         = 1 / diag

        d(pos_delta) / d(qpos) = sign      (chosen branch of `min`)
        d(jac_qvel) / d(vel)   = sign

        dL/d(imp) = aref_grad * d(aref)/d(imp) + efc_D_grad * d(efc_D)/d(imp)

        dL/d(pos_delta) = aref_grad * d(aref)/d(pos_delta)|_direct
                        + dL/d(imp) * d(imp)/d(imp_x) * d(imp_x)/d(pos_delta)

        dL/d(jac_qvel)  = aref_grad * d(aref)/d(jac_qvel) = -aref_grad * damping

        dL/d(qpos)      += sign * dL/d(pos_delta)
        dL/d(vel)       += sign * dL/d(jac_qvel)
    """
    EPS = rigid_info.EPS[None]
    B = constraint_state.jac.shape[2]
    n_links = dyn_info.links.root_idx.shape[0]

    qd.loop_config(
        name="kernel_manual_add_joint_limit_constraints_bw",
        serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL),
    )
    for i_b in range(B):
        # Forward row layout: equality -> frictionloss -> contact -> joint-limit.
        # Seed the joint-limit counter past equality + frictionloss (always)
        # and the contact rows (when collision is on).
        i_row_next = gs.qd_int(constraint_state.n_rows_equality[i_b] + constraint_state.n_rows_frictionloss[i_b])
        if qd.static(enable_collision):
            i_row_next = i_row_next + gs.qd_int(
                (collider_state.n_contacts[i_b] - collider_state.n_contacts_hibernated[i_b])
                * qd.static(rigid_config.rows_per_contact)
            )

        for i_l in range(n_links):
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            for i_j in range(dyn_info.links.joint_start[I_l], dyn_info.links.joint_end[I_l]):
                I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j

                if (
                    dyn_info.joints.type[I_j] == gs.JOINT_TYPE.REVOLUTE
                    or dyn_info.joints.type[I_j] == gs.JOINT_TYPE.PRISMATIC
                ):
                    i_q = dyn_info.joints.q_start[I_j]
                    i_d = dyn_info.joints.dof_start[I_j]
                    I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d

                    pos_delta_min = rigid_info.qpos[i_q, i_b] - dyn_info.dofs.limit[I_d][0]
                    pos_delta_max = dyn_info.dofs.limit[I_d][1] - rigid_info.qpos[i_q, i_b]
                    pos_delta = qd.min(pos_delta_min, pos_delta_max)

                    if pos_delta < 0:
                        i_row = i_row_next
                        i_row_next = i_row_next + 1

                        # Replay forward intermediates (cheap, avoids stashing).
                        sign_pos = (pos_delta_min < pos_delta_max) * 2 - 1
                        sign = gs.qd_float(sign_pos)

                        sol_params = dyn_info.joints.sol_params[I_j]
                        imp, damping, stiffness, d_imp_d_imp_x = gu.func_imp_aref_grad(sol_params, pos_delta)
                        width = sol_params[4]

                        invweight = dyn_info.dofs.invweight[I_d]
                        diag_raw = invweight * (1.0 - imp) / imp
                        diag = qd.max(diag_raw, EPS)

                        # Upstream grads.
                        aref_grad = constraint_state.aref_grad[i_row, i_b]
                        efc_D_grad = constraint_state.efc_D_grad[i_row, i_b]

                        # --- Partials of forward outputs w.r.t. intermediates ---
                        # aref = -damping * jac_qvel - stiffness * imp * pos_delta
                        d_aref_d_imp = -stiffness * pos_delta
                        d_aref_d_jac_qvel = -damping
                        d_aref_d_pos_delta_direct = -stiffness * imp

                        # diag_raw = invweight * (1-imp)/imp gives d(diag_raw)/d(imp) = -invweight/imp^2;
                        # diag = max(diag_raw, EPS) and efc_D = 1/diag, with zero derivative when clamped at EPS.
                        d_diag_d_imp = gs.qd_float(0.0)
                        if diag_raw > EPS:
                            d_diag_d_imp = -invweight / (imp * imp)
                        d_efc_D_d_imp = -d_diag_d_imp / (diag * diag)

                        # d(imp_x)/d(pos_delta) = sign(pos_delta)/width, and pos_delta < 0 here
                        d_imp_d_pos_delta = d_imp_d_imp_x * (-1.0 / width)

                        # --- Combine ---
                        imp_grad = aref_grad * d_aref_d_imp + efc_D_grad * d_efc_D_d_imp
                        pos_delta_grad = aref_grad * d_aref_d_pos_delta_direct + imp_grad * d_imp_d_pos_delta
                        jac_qvel_grad = aref_grad * d_aref_d_jac_qvel

                        # --- Propagate ---
                        rigid_info.qpos.grad[i_q, i_b] += sign * pos_delta_grad
                        dyn_state.dofs.vel.grad[i_d, i_b] += sign * jac_qvel_grad


@qd.kernel(fastcache=True)
def kernel_manual_add_contact_constraints_bw(
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Manual reverse of `func_add_contact_constraints`. See the section header
    above for the shared `i_row` layout and upstream-grad conventions.

    Produces the gradients w.r.t. the contact constraint's differentiable inputs:
        collider_state.contact_data.{pos, normal, penetration}.grad   (-> collider.backward)
        dyn_state.dofs.{cdof_ang, cdof_vel, vel}.grad
        dyn_state.links.root_COM.grad
    (cdof / root_COM / vel grads feed the COM / forward-dynamics reverse chain.)

    Forward recap (per contact `i_c`, per friction-pyramid row `i_row_` in 0..3):
        d1, d2 = qd_orthogonals(normal);  d = sign_d * (d1 if i_row_<2 else d2),  sign_d = 2*(i_row_%2)-1
        lin_dir = d * friction - normal
        jac[i_row, i_d] = sum_chain (sign * vel_motion(i_d)) . lin_dir
            vel_motion = cdof_vel - offset x cdof_ang,  offset = contact_pos - root_COM[i_l]
        jac_qvel = sum_chain jac[i_row, i_d] * dofs_vel[i_d]
        imp, aref = func_imp_aref(sol_params, -penetration, jac_qvel, -penetration)
        friction_sq_reg = friction^2 / impratio
        diag = (invweight + friction_sq_reg invweight) * 2 friction_sq_reg (1-imp)/imp ; efc_D = 1/diag
    """
    EPS = rigid_info.EPS[None]
    B = dyn_state.dofs.ctrl_mode.shape[1]
    max_raw_contacts = collider_state.contact_data.link_a_idx.shape[0]

    qd.loop_config(
        name="kernel_manual_add_contact_constraints_bw",
        # Per-contact reverses are independent (grad writes accumulate atomically); same gate as the forward
        # per-contact assembly in solver.py.
        serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL),
    )
    for i_c_, i_b in qd.ndrange(max_raw_contacts, B):
        i_c_start = collider_state.n_contacts_hibernated[i_b]
        if i_c_ < collider_state.n_contacts[i_b] - i_c_start:
            # The forward assembles the contact rows in logical (sorted) order of the live contacts: row group i_c_
            # maps to physical contact contact_sort_idx[i_c_start + i_c_] (see add_inequality_constraints).
            i_c = collider_state.contact_sort_idx[i_c_start + i_c_, i_b]
            i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
            i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
            contact_pos = collider_state.contact_data.pos[i_c, i_b]
            normal = collider_state.contact_data.normal[i_c, i_b]
            friction = collider_state.contact_data.friction[i_c, i_b]
            sol_params = collider_state.contact_data.sol_params[i_c, i_b]
            penetration = collider_state.contact_data.penetration[i_c, i_b]

            I_la = [i_la, i_b] if qd.static(rigid_config.batch_links_info) else i_la
            invweight = dyn_info.links.invweight[I_la][0]
            if i_lb > -1:
                I_lb = [i_lb, i_b] if qd.static(rigid_config.batch_links_info) else i_lb
                invweight = invweight + dyn_info.links.invweight[I_lb][0]

            # --- forward intermediates of qd_orthogonals(normal) ---
            #   d2_raw branches on |normal_y| < 0.5; d2 = normalize(d2_raw)
            #   d1 = d2 x normal
            normal_x, normal_y, normal_z = normal[0], normal[1], normal[2]
            is_normal_y_small = qd.abs(normal_y) < 0.5
            d2_raw = gs.qd_vec3(0.0, 0.0, 0.0)
            if is_normal_y_small:
                d2_raw = gs.qd_vec3(-normal_x * normal_y, 1.0 - normal_y * normal_y, -normal_z * normal_y)
            else:
                d2_raw = gs.qd_vec3(-normal_x * normal_z, -normal_y * normal_z, 1.0 - normal_z * normal_z)
            d2_raw_norm = d2_raw.norm()
            d2 = d2_raw / d2_raw_norm
            d1 = d2.cross(normal)

            neg_penetration = -penetration
            imp, damping, stiffness, d_imp_d_imp_x = gu.func_imp_aref_grad(sol_params, neg_penetration)
            # d(imp_x)/d(penetration) = -sign(neg_penetration)/width
            sign_neg = gs.qd_float(1.0) if neg_penetration >= 0 else gs.qd_float(-1.0)
            d_imp_x_d_penetration = -sign_neg / sol_params[4]

            # diag = diag_scale * (1-imp)/imp with the impratio-regularized cone coefficient of the forward:
            # friction_sq_reg = friction^2 / impratio (see func_add_contact_constraints in solver.py).
            diag_scale = invweight
            if friction > 0.0:
                friction_sq_reg = friction * friction / rigid_info.impratio[None]
                diag_scale = (invweight + friction_sq_reg * invweight) * 2.0 * friction_sq_reg
            diag_raw = diag_scale * (1.0 - imp) / imp
            diag = qd.max(diag_raw, EPS)

            d_diag_d_imp = gs.qd_float(0.0)
            if diag_raw > EPS:
                d_diag_d_imp = -diag_scale / (imp * imp)
            d_efc_D_d_imp = -d_diag_d_imp / (diag * diag)

            # Accumulators for this contact's differentiable inputs.
            pos_grad = gs.qd_vec3(0.0, 0.0, 0.0)
            normal_grad = gs.qd_vec3(0.0, 0.0, 0.0)
            penetration_grad = gs.qd_float(0.0)
            d1_grad = gs.qd_vec3(0.0, 0.0, 0.0)
            d2_grad = gs.qd_vec3(0.0, 0.0, 0.0)

            # Forward row layout: equality -> frictionloss -> contact -> joint-limit.
            # Offset past equality + frictionloss.
            nef = constraint_state.n_rows_equality[i_b] + constraint_state.n_rows_frictionloss[i_b]
            for i_row_ in range(qd.static(rigid_config.rows_per_contact)):
                if friction > 0.0 or i_row_ == 0:
                    sign_d = gs.qd_float(2 * (i_row_ % 2) - 1)
                    d = sign_d * d1 if i_row_ < 2 else sign_d * d2
                    lin_dir = d * friction - normal
                    i_row = nef + i_c_ * qd.static(rigid_config.rows_per_contact) + i_row_

                    aref_grad = constraint_state.aref_grad[i_row, i_b]
                    efc_D_grad = constraint_state.efc_D_grad[i_row, i_b]

                    # aref = -damping*jac_qvel + stiffness*imp*penetration  (pos arg = -penetration)
                    d_aref_d_imp = stiffness * penetration
                    d_aref_d_penetration_direct = stiffness * imp
                    d_aref_d_jac_qvel = -damping

                    imp_grad = aref_grad * d_aref_d_imp + efc_D_grad * d_efc_D_d_imp
                    penetration_grad_row = (
                        aref_grad * d_aref_d_penetration_direct + imp_grad * d_imp_d_imp_x * d_imp_x_d_penetration
                    )
                    penetration_grad += penetration_grad_row
                    jac_qvel_grad = aref_grad * d_aref_d_jac_qvel

                    # d(jac_qvel)/d(vel[i_d]) = jac[i_row, i_d]: accumulate once per relevant dof recorded by the
                    # forward row assembly - the chain walk below visits shared ancestor dofs of same-root pairs
                    # twice (see _func_append_relevant_dof in solver.py).
                    for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                        i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                        qd.atomic_add(
                            dyn_state.dofs.vel.grad[i_d, i_b], jac_qvel_grad * constraint_state.jac[i_row, i_d, i_b]
                        )

                    # Reverse jac[i_row, i_d] over the kinematic chain.
                    lin_dir_grad = gs.qd_vec3(0.0, 0.0, 0.0)
                    for i_side in range(2):
                        sign = gs.qd_float(-1.0)
                        i_l = i_la
                        if i_side == 1:
                            sign = gs.qd_float(1.0)
                            i_l = i_lb
                        while i_l > -1:
                            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                            for i_d_ in range(dyn_info.links.n_dofs[I_l]):
                                i_d = dyn_info.links.dof_end[I_l] - 1 - i_d_

                                cdof_ang = dyn_state.dofs.cdof_ang[i_d, i_b]
                                cdof_vel = dyn_state.dofs.cdof_vel[i_d, i_b]
                                offset = contact_pos - dyn_state.links.root_COM[i_l, i_b]
                                vel_motion = cdof_vel - offset.cross(cdof_ang)

                                jac_grad = (
                                    constraint_state.jac_grad[i_row, i_d, i_b]
                                    + jac_qvel_grad * dyn_state.dofs.vel[i_d, i_b]
                                )

                                # jac_contrib = (sign * vel_motion) . lin_dir
                                lin_dir_grad += jac_grad * sign * vel_motion
                                # dL/d(vel_motion)
                                vel_motion_grad = jac_grad * sign * lin_dir

                                # vel_motion = cdof_vel - offset x cdof_ang
                                qd.atomic_add(dyn_state.dofs.cdof_vel.grad[i_d, i_b], vel_motion_grad)
                                qd.atomic_add(dyn_state.dofs.cdof_ang.grad[i_d, i_b], offset.cross(vel_motion_grad))
                                # dL/d(offset)
                                offset_grad = -cdof_ang.cross(vel_motion_grad)
                                pos_grad += offset_grad
                                qd.atomic_sub(dyn_state.links.root_COM.grad[i_l, i_b], offset_grad)

                            i_l = dyn_info.links.parent_idx[I_l]

                    # lin_dir = d*friction - normal
                    normal_grad += -lin_dir_grad
                    d_grad = lin_dir_grad * friction
                    if i_row_ < 2:
                        d1_grad += sign_d * d_grad
                    else:
                        d2_grad += sign_d * d_grad

            # Reverse qd_orthogonals: d1 = d2 x normal, d2 = normalize(d2_raw(normal)).
            d2_grad_total = d2_grad + normal.cross(d1_grad)
            normal_grad += d1_grad.cross(d2)
            # d2 = d2_raw / |d2_raw|
            d2_raw_grad = (d2_grad_total - d2_grad_total.dot(d2) * d2) / d2_raw_norm
            # d2_raw(normal) branch Jacobian
            if is_normal_y_small:
                # d2_raw = (-normal_x normal_y, 1 - normal_y^2, -normal_z normal_y)
                normal_grad[0] += d2_raw_grad[0] * (-normal_y)
                normal_grad[1] += (
                    d2_raw_grad[0] * (-normal_x) + d2_raw_grad[1] * (-2.0 * normal_y) + d2_raw_grad[2] * (-normal_z)
                )
                normal_grad[2] += d2_raw_grad[2] * (-normal_y)
            else:
                # d2_raw = (-normal_x normal_z, -normal_y normal_z, 1 - normal_z^2)
                normal_grad[0] += d2_raw_grad[0] * (-normal_z)
                normal_grad[1] += d2_raw_grad[1] * (-normal_z)
                normal_grad[2] += (
                    d2_raw_grad[0] * (-normal_x) + d2_raw_grad[1] * (-normal_y) + d2_raw_grad[2] * (-2.0 * normal_z)
                )

            for i in qd.static(range(3)):
                collider_state.contact_data.pos.grad[i_c, i_b][i] = pos_grad[i]
                collider_state.contact_data.normal.grad[i_c, i_b][i] = normal_grad[i]
            collider_state.contact_data.penetration.grad[i_c, i_b] = penetration_grad


@qd.kernel(fastcache=True)
def kernel_manual_add_frictionloss_constraints_bw(
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Manual reverse of `func_add_frictionloss_constraints`. See the section header
    above for the shared `i_row` layout and upstream-grad conventions.

    Accumulates into dyn_state.dofs.vel.grad[i_d] only (the conservative, kinematic-
    state-only target). Model parameters (frictionloss, sol_params, invweight)
    are not differentiated.

    Forward recap (per dof with `frictionloss[I_d] > EPS`, `pos_delta = 0`):
        jac[i_row, i_d] = 1.0
        jac_qvel = jac * vel[i_d] = vel[i_d]
        imp, aref = func_imp_aref(sol_params, 0, jac_qvel, 0)
        diag = max(invweight * (1 - imp) / imp, EPS); efc_D = 1/diag

    Reverse: pos_delta = 0 kills both the `imp  *  pos_delta` term in `aref`
    and the entire `imp` sensitivity to anything (imp_x = 0 => imp_raw = dmin
    is clamped => d_imp / d_anything = 0). What survives is the direct
    `aref = -damping  *  jac_qvel` term, so

        dL/d_vel[i_d] += aref_grad[i_row] * (-damping)
    """
    EPS = rigid_info.EPS[None]
    B = constraint_state.jac.shape[2]
    n_links = dyn_info.links.root_idx.shape[0]

    qd.loop_config(
        name="kernel_manual_add_frictionloss_constraints_bw",
        # Same serialize condition as the forward; see func_add_frictionloss_constraints in solver.py for the Metal gate
        serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL and rigid_config.backend != gs.metal),
    )
    for i_b in range(B):
        # Forward row layout: equality -> frictionloss -> contact -> joint-limit.
        # Frictionloss row counter starts past the equality block (which may be
        # nonzero when JOINT-type equalities are present).
        i_row_next = gs.qd_int(constraint_state.n_rows_equality[i_b])

        for i_l in range(n_links):
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            for i_j in range(dyn_info.links.joint_start[I_l], dyn_info.links.joint_end[I_l]):
                I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
                for i_d in range(dyn_info.joints.dof_start[I_j], dyn_info.joints.dof_end[I_j]):
                    I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d

                    if dyn_info.dofs.frictionloss[I_d] > EPS:
                        i_row = i_row_next
                        i_row_next = i_row_next + 1

                        sol_params = dyn_info.joints.sol_params[I_j]
                        timeconst = sol_params[0]
                        dmax = sol_params[3]
                        damping = 2.0 / (dmax * timeconst)

                        aref_grad = constraint_state.aref_grad[i_row, i_b]
                        # jac = 1.0 constant => dL/d_vel = dL/d_jac_qvel.
                        dyn_state.dofs.vel.grad[i_d, i_b] += aref_grad * (-damping)


@qd.func
def func_cddb_ang_bw(
    i_b: int,
    i_l: int,
    cddb_ang_grad: qd.types.vector(3),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    """Reverse of the chain contraction cddb_ang = sum_d cdofd_ang[d] * vel[d] (see func_equality_jdotv in
    solver.py), accumulating into cdofd_ang.grad and vel.grad over the link's ancestor dofs."""
    while i_l > -1:
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
            dyn_state.dofs.cdofd_ang.grad[i_d, i_b] += cddb_ang_grad * dyn_state.dofs.vel[i_d, i_b]
            dyn_state.dofs.vel.grad[i_d, i_b] += cddb_ang_grad.dot(dyn_state.dofs.cdofd_ang[i_d, i_b])
        i_l = dyn_info.links.parent_idx[I_l]


@qd.func
def func_equality_jdotv_bw(
    i_b: int,
    i_l: int,
    point: qd.types.vector(3),
    jdotv_grad: qd.types.vector(3),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    """Reverse of func_equality_jdotv (see solver.py) for one chain, given the upstream gradient jdotv_grad of its
    linear Jdot @ qvel.

    Accumulates into the chain dofs' cdofd_ang / cdofd_vel / vel grads and the link's cd_ang / cd_vel / root_COM
    grads, and returns the gradient w.r.t. the world point (the caller owns the point -> link pos / quat
    chain). Returns zero for the world (i_l == -1)."""
    point_grad = gs.qd_vec3(0.0, 0.0, 0.0)
    if i_l > -1:
        # Replay the chain contraction; only cddb_ang is consumed by the adjoint below
        _jdotv, cddb_ang = solver.func_equality_jdotv(i_b, i_l, point, dyn_state, dyn_info, rigid_config)
        offset = point - dyn_state.links.root_COM[i_l, i_b]
        point_vel = dyn_state.links.cd_vel[i_l, i_b] + dyn_state.links.cd_ang[i_l, i_b].cross(offset)

        # jdotv = cddb_vel + cddb_ang x offset + cd_ang x point_vel, where c = u x w gives u_grad = w x c_grad and
        # w_grad = c_grad x u
        cddb_vel_grad = jdotv_grad
        cddb_ang_grad = offset.cross(jdotv_grad)
        offset_grad = jdotv_grad.cross(cddb_ang)
        cd_ang_grad = point_vel.cross(jdotv_grad)
        point_vel_grad = jdotv_grad.cross(dyn_state.links.cd_ang[i_l, i_b])

        # point_vel = cd_vel + cd_ang x offset
        cd_vel_grad = point_vel_grad
        cd_ang_grad = cd_ang_grad + offset.cross(point_vel_grad)
        offset_grad = offset_grad + point_vel_grad.cross(dyn_state.links.cd_ang[i_l, i_b])

        # offset = point - root_COM[i_l]
        point_grad = offset_grad
        dyn_state.links.root_COM.grad[i_l, i_b] += -offset_grad
        dyn_state.links.cd_ang.grad[i_l, i_b] += cd_ang_grad
        dyn_state.links.cd_vel.grad[i_l, i_b] += cd_vel_grad

        # cddb_{ang,vel} = sum_d cdofd_{ang,vel}[d] * vel[d] over the ancestor chain
        while i_l > -1:
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
                dyn_state.dofs.cdofd_ang.grad[i_d, i_b] += cddb_ang_grad * dyn_state.dofs.vel[i_d, i_b]
                dyn_state.dofs.cdofd_vel.grad[i_d, i_b] += cddb_vel_grad * dyn_state.dofs.vel[i_d, i_b]
                dyn_state.dofs.vel.grad[i_d, i_b] += cddb_ang_grad.dot(dyn_state.dofs.cdofd_ang[i_d, i_b])
                dyn_state.dofs.vel.grad[i_d, i_b] += cddb_vel_grad.dot(dyn_state.dofs.cdofd_vel[i_d, i_b])
            i_l = dyn_info.links.parent_idx[I_l]
    return point_grad


@qd.kernel(fastcache=True)
def kernel_manual_add_equality_constraints_bw(
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Manual reverse of `func_add_equality_constraints` (JOINT + CONNECT + WELD).

    * JOINT   - constrains one scalar dof, optionally against another via a quartic polynomial (1 row).
    * CONNECT - 3 rows pinning `point1` to `point2` in world.
    * WELD    - 6 rows: 3 position + 3 orientation, all sharing a single
                combined `error_norm = ||errors||` (6D).

    Accumulates into kinematic-state grads only (conservative):
        JOINT:
            rigid_info.qpos.grad[i_q1], and qpos.grad[i_q2] when joint2 exists
            dyn_state.dofs.vel.grad[i_d1], and vel.grad[i_d2] when joint2 exists
        CONNECT / WELD:
            dyn_state.links.{pos, quat, root_COM, cd_ang, cd_vel}.grad[link1 / link2]
            dyn_state.dofs.{cdof_ang, cdof_vel, cdofd_ang, cdofd_vel, vel}.grad over each link chain
    Model parameters (`sol_params`, `eq_data`, `dyn_info.dofs.invweight`,
    `dyn_info.links.invweight`) are not differentiated.

    Forward recap (per equality of type JOINT):
        pos2_delta = qpos[i_q2] - qpos0[i_q2], or 0 when joint2 is omitted
        poly = coef_0 + coef_1 * pos2_delta + coef_2 * pos2_delta^2 + coef_3 * pos2_delta^3 + coef_4 * pos2_delta^4
        error = qpos[i_q1] - qpos0[i_q1] - poly
        d_poly_d_pos2_delta = coef_1 + 2 * coef_2 * pos2_delta + 3 * coef_3 * pos2_delta^2 + 4 * coef_4 * pos2_delta^3
        jac[i_row, i_d1] = 1.0
        jac[i_row, i_d2] = -d_poly_d_pos2_delta, when joint2 exists
        jac_qvel = vel[i_d1] - d_poly_d_pos2_delta * vel[i_d2], the second term only when joint2 exists
        imp, aref = func_imp_aref(sol_params, -|error|, jac_qvel, error)
            aref = -damping * jac_qvel - stiffness * imp * error
        diag = max(invweight * (1 - imp) / imp, EPS); efc_D = 1/diag
    """
    EPS = rigid_info.EPS[None]
    B = constraint_state.jac.shape[2]

    qd.loop_config(
        name="kernel_manual_add_equality_constraints_bw",
        serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL),
    )
    for i_b in range(B):
        # Equality is the first constraint group; row counter starts at 0.
        i_row_next = gs.qd_int(0)

        n_equalities = rigid_info.n_equalities[None] + dyn_info.equalities.n_dynamic_constraints[i_b]
        for i_eq in range(n_equalities):
            if dyn_info.equalities.eq_type[i_eq, i_b] == gs.EQUALITY_TYPE.JOINT:
                i_row = i_row_next
                i_row_next = i_row_next + 1

                # ---- Replay forward intermediates ----
                i_j1 = dyn_info.equalities.eq_obj1id[i_eq, i_b]
                I_j1 = [i_j1, i_b] if qd.static(rigid_config.batch_joints_info) else i_j1
                i_q1 = dyn_info.joints.q_start[I_j1]
                i_d1 = dyn_info.joints.dof_start[I_j1]
                I_d1 = [i_d1, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d1

                pos1 = rigid_info.qpos[i_q1, i_b]
                ref1 = rigid_info.qpos0[i_q1, i_b]
                i_j2 = dyn_info.equalities.eq_obj2id[i_eq, i_b]
                i_q2 = -1
                i_d2 = -1
                pos2_delta = gs.qd_float(0.0)
                if i_j2 >= 0:
                    I_j2 = [i_j2, i_b] if qd.static(rigid_config.batch_joints_info) else i_j2
                    i_q2 = dyn_info.joints.q_start[I_j2]
                    i_d2 = dyn_info.joints.dof_start[I_j2]
                    pos2_delta = rigid_info.qpos[i_q2, i_b] - rigid_info.qpos0[i_q2, i_b]

                coef_0 = dyn_info.equalities.eq_data[i_eq, i_b][0]
                coef_1 = dyn_info.equalities.eq_data[i_eq, i_b][1]
                coef_2 = dyn_info.equalities.eq_data[i_eq, i_b][2]
                coef_3 = dyn_info.equalities.eq_data[i_eq, i_b][3]
                coef_4 = dyn_info.equalities.eq_data[i_eq, i_b][4]

                pos2_delta_sq = pos2_delta * pos2_delta
                pos2_delta_cube = pos2_delta_sq * pos2_delta
                pos2_delta_quart = pos2_delta_cube * pos2_delta
                error = (
                    pos1
                    - ref1
                    - coef_0
                    - coef_1 * pos2_delta
                    - coef_2 * pos2_delta_sq
                    - coef_3 * pos2_delta_cube
                    - coef_4 * pos2_delta_quart
                )
                d_poly_d_pos2_delta = (
                    coef_1 + 2.0 * coef_2 * pos2_delta + 3.0 * coef_3 * pos2_delta_sq + 4.0 * coef_4 * pos2_delta_cube
                )
                d2_poly_d_pos2_delta2 = 2.0 * coef_2 + 6.0 * coef_3 * pos2_delta + 12.0 * coef_4 * pos2_delta_sq

                jac1 = gs.qd_float(1.0)
                jac2 = gs.qd_float(0.0)
                vel1 = dyn_state.dofs.vel[i_d1, i_b]
                vel2 = gs.qd_float(0.0)
                jac_qvel = jac1 * vel1
                invweight = dyn_info.dofs.invweight[I_d1]
                if i_j2 >= 0:
                    I_d2 = [i_d2, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d2
                    jac2 = -d_poly_d_pos2_delta
                    vel2 = dyn_state.dofs.vel[i_d2, i_b]
                    jac_qvel = jac_qvel + jac2 * vel2
                    invweight = invweight + dyn_info.dofs.invweight[I_d2]

                sol_params = dyn_info.equalities.sol_params[i_eq, i_b]
                imp, damping, stiffness, d_imp_d_imp_x = gu.func_imp_aref_grad(sol_params, error)
                width = sol_params[4]

                diag_raw = invweight * (1.0 - imp) / imp
                diag = qd.max(diag_raw, EPS)

                # ---- Upstream grads ----
                aref_grad = constraint_state.aref_grad[i_row, i_b]
                efc_D_grad = constraint_state.efc_D_grad[i_row, i_b]
                # jac[dof1] = 1.0 (constant) => no chain through jac_grad[i_row, i_d1].
                jac2_grad = gs.qd_float(0.0)
                if i_j2 >= 0:
                    jac2_grad = constraint_state.jac_grad[i_row, i_d2, i_b]

                # ---- Partials ----
                # aref = -damping * jac_qvel - stiffness * imp * error
                d_aref_d_jac_qvel = -damping
                d_aref_d_error_direct = -stiffness * imp
                d_aref_d_imp = -stiffness * error

                # diag = max(diag_raw, EPS); efc_D = 1/diag
                d_diag_d_imp = gs.qd_float(0.0)
                if diag_raw > EPS:
                    d_diag_d_imp = -invweight / (imp * imp)
                d_efc_D_d_imp = -d_diag_d_imp / (diag * diag)

                # imp_x = |error|/width  =>  d_imp_x/d_error = sign(error) / width
                sign_error = gs.qd_float(1.0)
                if error < 0.0:
                    sign_error = gs.qd_float(-1.0)
                d_imp_d_error = d_imp_d_imp_x * sign_error / width

                # ---- Combine ----
                imp_grad = aref_grad * d_aref_d_imp + efc_D_grad * d_efc_D_d_imp
                jac_qvel_grad = aref_grad * d_aref_d_jac_qvel
                error_grad = aref_grad * d_aref_d_error_direct + imp_grad * d_imp_d_error
                # d_poly_d_pos2_delta enters jac_qvel and jac[dof2], both through jac2 = -d_poly_d_pos2_delta.
                d_poly_d_pos2_delta_grad = jac_qvel_grad * (-vel2) + jac2_grad * (-1.0)

                # ---- Propagate ----
                dyn_state.dofs.vel.grad[i_d1, i_b] += jac_qvel_grad * jac1
                # qpos1 enters only via error (d_error/d_pos1 = 1).
                rigid_info.qpos.grad[i_q1, i_b] += error_grad
                if i_j2 >= 0:
                    dyn_state.dofs.vel.grad[i_d2, i_b] += jac_qvel_grad * jac2
                    # qpos2 enters via error, d_error/d_pos2 = -d_poly_d_pos2_delta, and via d_poly_d_pos2_delta.
                    rigid_info.qpos.grad[i_q2, i_b] += (
                        error_grad * (-d_poly_d_pos2_delta) + d_poly_d_pos2_delta_grad * d2_poly_d_pos2_delta2
                    )
            elif dyn_info.equalities.eq_type[i_eq, i_b] == gs.EQUALITY_TYPE.CONNECT:
                # ----------------------------------------------------------
                # CONNECT: 3 rows pin point1 == point2.
                #
                # Forward recap (per row, along axis i_axis in {0,1,2}):
                #   point1 = trans(dyn_state.links.pos[link1], dyn_state.links.quat[link1]) * eq_data[0:3]
                #   point2 = trans(dyn_state.links.pos[link2], dyn_state.links.quat[link2]) * eq_data[3:6]
                #   For each link in (link1, link2) chain, for each dof on that link:
                #       offset = point - root_COM[i_l]
                #       vel_motion = cdof_vel - offset x cdof_ang
                #       jac_axis = sign * vel_motion[i_axis]   (sign = +1 for link1, -1 for link2)
                #       jac[i_row, i_d] += jac_axis
                #       jac_qvel       += jac_axis * vel[i_d]
                #   pos_error  = point1 - point2
                #   error_norm = ||pos_error||
                #   imp, aref = func_imp_aref(sol_params, -error_norm, jac_qvel, pos_error[i_axis])
                #       aref = -damping * jac_qvel - stiffness * imp * pos_error[i_axis]
                #   stored aref[i_row] = aref - jdotv[i_axis], jdotv = jdotv1 - jdotv2 (func_equality_jdotv)
                #   diag = max(invweight * (1 - imp) / imp, EPS); efc_D = 1/diag
                # ----------------------------------------------------------
                i_l1 = dyn_info.equalities.eq_obj1id[i_eq, i_b]
                i_l2 = dyn_info.equalities.eq_obj2id[i_eq, i_b]
                I_l1 = [i_l1, i_b] if qd.static(rigid_config.batch_links_info) else i_l1
                I_l2 = [i_l2, i_b] if qd.static(rigid_config.batch_links_info) else i_l2

                anchor1_pos = gs.qd_vec3(
                    dyn_info.equalities.eq_data[i_eq, i_b][0],
                    dyn_info.equalities.eq_data[i_eq, i_b][1],
                    dyn_info.equalities.eq_data[i_eq, i_b][2],
                )
                anchor2_pos = gs.qd_vec3(
                    dyn_info.equalities.eq_data[i_eq, i_b][3],
                    dyn_info.equalities.eq_data[i_eq, i_b][4],
                    dyn_info.equalities.eq_data[i_eq, i_b][5],
                )

                quat1 = dyn_state.links.quat[i_l1, i_b]
                quat2 = dyn_state.links.quat[i_l2, i_b]
                trans1 = dyn_state.links.pos[i_l1, i_b]
                trans2 = dyn_state.links.pos[i_l2, i_b]
                point1 = gu.qd_transform_by_trans_quat(pos=anchor1_pos, trans=trans1, quat=quat1)
                point2 = gu.qd_transform_by_trans_quat(pos=anchor2_pos, trans=trans2, quat=quat2)
                pos_error = point1 - point2
                error_norm = pos_error.norm()

                invweight = dyn_info.links.invweight[I_l1][0] + dyn_info.links.invweight[I_l2][0]

                sol_params = dyn_info.equalities.sol_params[i_eq, i_b]
                imp, damping, stiffness, d_imp_d_imp_x = gu.func_imp_aref_grad(sol_params, -error_norm)
                width = sol_params[4]

                diag_raw = invweight * (1.0 - imp) / imp
                diag = qd.max(diag_raw, EPS)

                # All 3 rows share imp / error_norm / pos_error. Per-row partials
                # only differ in which axis pos_error[i_axis] is used as ref_arg.
                d_diag_d_imp = gs.qd_float(0.0)
                if diag_raw > EPS:
                    d_diag_d_imp = -invweight / (imp * imp)
                d_efc_D_d_imp = -d_diag_d_imp / (diag * diag)

                # The point gradients accumulate over the 3 rows, propagated to dyn_state.links once per point
                point1_grad = gs.qd_vec3(0.0, 0.0, 0.0)
                point2_grad = gs.qd_vec3(0.0, 0.0, 0.0)
                # The stored rows are aref - jdotv[i_axis] (see func_add_link_equality in solver.py); collect the bias
                # gradient per row and reverse it through both chains after the row loop.
                jdotv_grad = gs.qd_vec3(0.0, 0.0, 0.0)

                for i_axis in range(3):
                    i_row = i_row_next
                    i_row_next = i_row_next + 1

                    aref_grad = constraint_state.aref_grad[i_row, i_b]
                    efc_D_grad = constraint_state.efc_D_grad[i_row, i_b]

                    d_aref_d_jac_qvel = -damping
                    d_aref_d_pos_error_axis_direct = -stiffness * imp
                    d_aref_d_imp = -stiffness * pos_error[i_axis]
                    jdotv_grad[i_axis] = -aref_grad

                    imp_grad = aref_grad * d_aref_d_imp + efc_D_grad * d_efc_D_d_imp
                    jac_qvel_grad = aref_grad * d_aref_d_jac_qvel

                    # d(jac_qvel)/d(vel[i_d]) over the forward-recorded dof support (see the contact reverse
                    # above for why the chain walk cannot accumulate this).
                    for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                        i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                        dyn_state.dofs.vel.grad[i_d, i_b] += jac_qvel_grad * constraint_state.jac[i_row, i_d, i_b]

                    # dL/d_pos_error: (a) direct term along i_axis, (b) via error_norm / imp.
                    pos_error_grad = gs.qd_vec3(0.0, 0.0, 0.0)
                    pos_error_grad[i_axis] = aref_grad * d_aref_d_pos_error_axis_direct
                    if error_norm > EPS:
                        coef_error_norm = imp_grad * d_imp_d_imp_x / (width * error_norm)
                        pos_error_grad = pos_error_grad + coef_error_norm * pos_error

                    # Walk both chains, accumulating cdof / vel / root_COM grads
                    # and the point portion that flows back through offset.
                    point1_grad_row = gs.qd_vec3(0.0, 0.0, 0.0)
                    point2_grad_row = gs.qd_vec3(0.0, 0.0, 0.0)
                    for i_side in range(2):
                        sign = gs.qd_float(1.0)
                        i_l = i_l1
                        point = point1
                        if i_side == 1:
                            sign = gs.qd_float(-1.0)
                            i_l = i_l2
                            point = point2

                        while i_l > -1:
                            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                            for i_d_ in range(dyn_info.links.n_dofs[I_l]):
                                i_d = dyn_info.links.dof_end[I_l] - 1 - i_d_

                                cdof_ang = dyn_state.dofs.cdof_ang[i_d, i_b]
                                offset = point - dyn_state.links.root_COM[i_l, i_b]

                                # jac_axis = sign * vel_motion[i_axis]
                                # upstream: jac_grad[i_row, i_d] + jac_qvel_grad * vel[i_d]
                                jac_axis_grad = (
                                    constraint_state.jac_grad[i_row, i_d, i_b]
                                    + jac_qvel_grad * dyn_state.dofs.vel[i_d, i_b]
                                )

                                # dL/d_vel_motion (only component i_axis)
                                vel_motion_grad = gs.qd_vec3(0.0, 0.0, 0.0)
                                vel_motion_grad[i_axis] = jac_axis_grad * sign

                                # vel_motion = cdof_vel - offset x cdof_ang
                                dyn_state.dofs.cdof_vel.grad[i_d, i_b] += vel_motion_grad
                                dyn_state.dofs.cdof_ang.grad[i_d, i_b] += offset.cross(vel_motion_grad)
                                offset_grad = -cdof_ang.cross(vel_motion_grad)
                                # offset = point - root_COM[i_l]
                                if i_side == 0:
                                    point1_grad_row = point1_grad_row + offset_grad
                                else:
                                    point2_grad_row = point2_grad_row + offset_grad
                                dyn_state.links.root_COM.grad[i_l, i_b] += -offset_grad

                            i_l = dyn_info.links.parent_idx[I_l]

                    # pos_error = point1 - point2 => point1_grad += pos_error_grad, point2_grad += -pos_error_grad.
                    point1_grad = point1_grad + pos_error_grad + point1_grad_row
                    point2_grad = point2_grad - pos_error_grad + point2_grad_row

                # Reverse the velocity-product bias jdotv = jdotv1 - jdotv2 through both chains
                point1_grad += func_equality_jdotv_bw(i_b, i_l1, point1, jdotv_grad, dyn_state, dyn_info, rigid_config)
                point2_grad += func_equality_jdotv_bw(i_b, i_l2, point2, -jdotv_grad, dyn_state, dyn_info, rigid_config)

                # Propagate the point gradients back to dyn_state.links.{pos, quat}.
                # point = trans + R(quat) * anchor_pos; anchor_pos is a model param.
                quat1_grad = gu.qd_transform_by_quat_grad_quat(anchor1_pos, quat1, point1_grad)
                quat2_grad = gu.qd_transform_by_quat_grad_quat(anchor2_pos, quat2, point2_grad)
                dyn_state.links.pos.grad[i_l1, i_b] += point1_grad
                dyn_state.links.pos.grad[i_l2, i_b] += point2_grad
                dyn_state.links.quat.grad[i_l1, i_b] += quat1_grad
                dyn_state.links.quat.grad[i_l2, i_b] += quat2_grad
            else:
                # ----------------------------------------------------------
                # WELD: 6 rows - 3 position + 3 orientation, all sharing
                # a single combined error_norm = ||errors|| (6D).
                #
                # Forward recap:
                #   point1 = trans(dyn_state.links.pos[link1], dyn_state.links.quat[link1]) * eq_data[3:6]
                #   point2 = trans(dyn_state.links.pos[link2], dyn_state.links.quat[link2]) * eq_data[0:3]
                #   pos_error = point1 - point2
                #   inv_quat2 = inv_quat(dyn_state.links.quat[link2])
                #   quat_ref = quat_mul(dyn_state.links.quat[link1], relpose)
                #   error_quat = quat_mul(inv_quat2, quat_ref)
                #   rot_error  = error_quat.xyz * torquescale
                #   errors     = (pos_error, rot_error);  error_norm = ||errors||
                #
                # Position rows (i_axis = 0..2): same chain structure as CONNECT
                # with invweight[0]; ref_arg = pos_error[i_axis].
                # Orientation rows (i_axis = 0..2): jac_ang = sign * cdof_ang[i_d]
                # then quat post-process
                #   column_lhs = qd_quat_mul_axis(inv_quat2, jac_ang[i_d])
                #   column = qd_quat_mul(column_lhs, quat_ref)
                #   jac[i_row+3+i_axis, i_d] = 0.5 * torquescale * column[i_axis+1]
                # ----------------------------------------------------------
                i_l1 = dyn_info.equalities.eq_obj1id[i_eq, i_b]
                i_l2 = dyn_info.equalities.eq_obj2id[i_eq, i_b]
                I_l1 = [i_l1, i_b] if qd.static(rigid_config.batch_links_info) else i_l1
                I_l2 = [i_l2, i_b] if qd.static(rigid_config.batch_links_info) else i_l2

                # WELD eq_data layout (per forward comment):
                # [0:3] anchor2_pos (local), [3:6] anchor1_pos (local), [6:10] relpose, [10] torquescale
                anchor1_pos = gs.qd_vec3(
                    dyn_info.equalities.eq_data[i_eq, i_b][3],
                    dyn_info.equalities.eq_data[i_eq, i_b][4],
                    dyn_info.equalities.eq_data[i_eq, i_b][5],
                )
                anchor2_pos = gs.qd_vec3(
                    dyn_info.equalities.eq_data[i_eq, i_b][0],
                    dyn_info.equalities.eq_data[i_eq, i_b][1],
                    dyn_info.equalities.eq_data[i_eq, i_b][2],
                )
                relpose = qd.Vector(
                    [
                        dyn_info.equalities.eq_data[i_eq, i_b][6],
                        dyn_info.equalities.eq_data[i_eq, i_b][7],
                        dyn_info.equalities.eq_data[i_eq, i_b][8],
                        dyn_info.equalities.eq_data[i_eq, i_b][9],
                    ],
                    dt=gs.qd_float,
                )
                torquescale = dyn_info.equalities.eq_data[i_eq, i_b][10]

                quat1 = dyn_state.links.quat[i_l1, i_b]
                quat2 = dyn_state.links.quat[i_l2, i_b]
                trans1 = dyn_state.links.pos[i_l1, i_b]
                trans2 = dyn_state.links.pos[i_l2, i_b]
                point1 = gu.qd_transform_by_trans_quat(pos=anchor1_pos, trans=trans1, quat=quat1)
                point2 = gu.qd_transform_by_trans_quat(pos=anchor2_pos, trans=trans2, quat=quat2)
                pos_error = point1 - point2

                inv_quat2 = gu.qd_inv_quat(quat2)
                quat_ref = gu.qd_quat_mul(quat1, relpose)
                error_quat = gu.qd_quat_mul(inv_quat2, quat_ref)
                rot_error = gs.qd_vec3(error_quat[1], error_quat[2], error_quat[3]) * torquescale

                # errors = (pos_error, rot_error) ; error_norm = ||errors||
                error_norm = qd.sqrt(
                    pos_error[0] * pos_error[0]
                    + pos_error[1] * pos_error[1]
                    + pos_error[2] * pos_error[2]
                    + rot_error[0] * rot_error[0]
                    + rot_error[1] * rot_error[1]
                    + rot_error[2] * rot_error[2]
                )

                invweight_pos = dyn_info.links.invweight[I_l1][0] + dyn_info.links.invweight[I_l2][0]
                invweight_rot = dyn_info.links.invweight[I_l1][1] + dyn_info.links.invweight[I_l2][1]

                sol_params = dyn_info.equalities.sol_params[i_eq, i_b]
                imp, damping, stiffness, d_imp_d_imp_x = gu.func_imp_aref_grad(sol_params, -error_norm)
                width = sol_params[4]

                # Per-group diag/efc_D depend on invweight; same imp.
                diag_raw_pos = invweight_pos * (1.0 - imp) / imp
                diag_pos = qd.max(diag_raw_pos, EPS)
                d_diag_d_imp_pos = gs.qd_float(0.0)
                if diag_raw_pos > EPS:
                    d_diag_d_imp_pos = -invweight_pos / (imp * imp)
                d_efc_D_d_imp_pos = -d_diag_d_imp_pos / (diag_pos * diag_pos)

                diag_raw_rot = invweight_rot * (1.0 - imp) / imp
                diag_rot = qd.max(diag_raw_rot, EPS)
                d_diag_d_imp_rot = gs.qd_float(0.0)
                if diag_raw_rot > EPS:
                    d_diag_d_imp_rot = -invweight_rot / (imp * imp)
                d_efc_D_d_imp_rot = -d_diag_d_imp_rot / (diag_rot * diag_rot)

                # Accumulators across all 6 rows.
                point1_grad = gs.qd_vec3(0.0, 0.0, 0.0)
                point2_grad = gs.qd_vec3(0.0, 0.0, 0.0)
                rot_error_grad = gs.qd_vec3(0.0, 0.0, 0.0)
                imp_grad_total = gs.qd_float(0.0)
                # Per-row jac_qvel grad (for the orientation chain walk below).
                jac_qvel_grad_rot = gs.qd_vec3(0.0, 0.0, 0.0)
                # The stored position rows are aref - jdotv[i_axis] and the rotation rows carry the rotational bias
                # 0.5 * (t1 + t2 + t3)[i_axis + 1] * torquescale (see func_add_link_equality in solver.py); collect both
                # bias gradients per row and reverse them after the row loops.
                jdotv_grad = gs.qd_vec3(0.0, 0.0, 0.0)
                bias_quat_grad = qd.Vector([0.0, 0.0, 0.0, 0.0], dt=gs.qd_float)

                # ---- Position rows (3) -- mirrors CONNECT structure ----
                i_row_rot_start = i_row_next + 3  # rotation rows start here
                for i_axis in range(3):
                    i_row = i_row_next
                    i_row_next = i_row_next + 1

                    aref_grad = constraint_state.aref_grad[i_row, i_b]
                    efc_D_grad = constraint_state.efc_D_grad[i_row, i_b]

                    d_aref_d_jac_qvel = -damping
                    d_aref_d_ref_direct = -stiffness * imp
                    d_aref_d_imp = -stiffness * pos_error[i_axis]
                    jdotv_grad[i_axis] = -aref_grad

                    imp_grad_total = imp_grad_total + aref_grad * d_aref_d_imp + efc_D_grad * d_efc_D_d_imp_pos
                    jac_qvel_grad = aref_grad * d_aref_d_jac_qvel
                    # Direct ref-axis contribution (pos_error[i_axis]):
                    pos_error_grad_direct = aref_grad * d_aref_d_ref_direct

                    # d(jac_qvel)/d(vel[i_d]) over the forward-recorded dof support (see the contact reverse
                    # above for why the chain walk cannot accumulate this).
                    for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                        i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                        dyn_state.dofs.vel.grad[i_d, i_b] += jac_qvel_grad * constraint_state.jac[i_row, i_d, i_b]

                    # Chain walk (same shape as CONNECT pos chain):
                    point1_grad_row = gs.qd_vec3(0.0, 0.0, 0.0)
                    point2_grad_row = gs.qd_vec3(0.0, 0.0, 0.0)
                    for i_side in range(2):
                        sign = gs.qd_float(1.0)
                        i_l = i_l1
                        point = point1
                        if i_side == 1:
                            sign = gs.qd_float(-1.0)
                            i_l = i_l2
                            point = point2

                        while i_l > -1:
                            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                            for i_d_ in range(dyn_info.links.n_dofs[I_l]):
                                i_d = dyn_info.links.dof_end[I_l] - 1 - i_d_

                                cdof_ang = dyn_state.dofs.cdof_ang[i_d, i_b]
                                offset = point - dyn_state.links.root_COM[i_l, i_b]

                                jac_axis_grad = (
                                    constraint_state.jac_grad[i_row, i_d, i_b]
                                    + jac_qvel_grad * dyn_state.dofs.vel[i_d, i_b]
                                )

                                vel_motion_grad = gs.qd_vec3(0.0, 0.0, 0.0)
                                vel_motion_grad[i_axis] = jac_axis_grad * sign

                                dyn_state.dofs.cdof_vel.grad[i_d, i_b] += vel_motion_grad
                                dyn_state.dofs.cdof_ang.grad[i_d, i_b] += offset.cross(vel_motion_grad)
                                offset_grad = -cdof_ang.cross(vel_motion_grad)
                                if i_side == 0:
                                    point1_grad_row = point1_grad_row + offset_grad
                                else:
                                    point2_grad_row = point2_grad_row + offset_grad
                                dyn_state.links.root_COM.grad[i_l, i_b] += -offset_grad

                            i_l = dyn_info.links.parent_idx[I_l]

                    # pos_error = point1 - point2: point1_grad gains its direct gradient, point2_grad loses it.
                    point1_grad[i_axis] = point1_grad[i_axis] + pos_error_grad_direct
                    point2_grad[i_axis] = point2_grad[i_axis] - pos_error_grad_direct
                    point1_grad = point1_grad + point1_grad_row
                    point2_grad = point2_grad + point2_grad_row

                # Reverse the velocity-product bias jdotv = jdotv1 - jdotv2 through both chains
                point1_grad += func_equality_jdotv_bw(i_b, i_l1, point1, jdotv_grad, dyn_state, dyn_info, rigid_config)
                point2_grad += func_equality_jdotv_bw(i_b, i_l2, point2, -jdotv_grad, dyn_state, dyn_info, rigid_config)

                # ---- Orientation rows (3) ----
                # Direct contributions: rot_error[i_axis] via ref, imp_grad via imp.
                for i_axis in range(3):
                    i_row = i_row_next
                    i_row_next = i_row_next + 1
                    aref_grad = constraint_state.aref_grad[i_row, i_b]
                    efc_D_grad = constraint_state.efc_D_grad[i_row, i_b]

                    d_aref_d_jac_qvel = -damping
                    d_aref_d_ref_direct = -stiffness * imp
                    d_aref_d_imp = -stiffness * rot_error[i_axis]
                    # Rotational bias: stored aref = aref - 0.5 * (t1 + t2 + t3)[i_axis + 1] * torquescale, the same
                    # upstream gradient reaching each of t1 / t2 / t3.
                    bias_quat_grad[i_axis + 1] = -0.5 * torquescale * aref_grad

                    imp_grad_total = imp_grad_total + aref_grad * d_aref_d_imp + efc_D_grad * d_efc_D_d_imp_rot
                    jac_qvel_grad_rot[i_axis] = aref_grad * d_aref_d_jac_qvel
                    rot_error_grad[i_axis] = rot_error_grad[i_axis] + aref_grad * d_aref_d_ref_direct

                    # d(jac_qvel)/d(vel[i_d]) over the forward-recorded dof support (see the contact reverse
                    # above for why the chain walk cannot accumulate this).
                    for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                        i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                        dyn_state.dofs.vel.grad[i_d, i_b] += (
                            jac_qvel_grad_rot[i_axis] * constraint_state.jac[i_row, i_d, i_b]
                        )

                # Orientation chain walk: per i_d on chain, build column_grad from
                # the 3 orient rows, then back-prop through quat_mul/quat_mul_axis.
                inv_quat2_grad = qd.Vector([0.0, 0.0, 0.0, 0.0], dt=gs.qd_float)
                quat_ref_grad = qd.Vector([0.0, 0.0, 0.0, 0.0], dt=gs.qd_float)
                for i_side in range(2):
                    sign = gs.qd_float(1.0)
                    i_l = i_l1
                    if i_side == 1:
                        sign = gs.qd_float(-1.0)
                        i_l = i_l2

                    while i_l > -1:
                        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                        for i_d_ in range(dyn_info.links.n_dofs[I_l]):
                            i_d = dyn_info.links.dof_end[I_l] - 1 - i_d_

                            # Build column_grad (only xyz components feed jac).
                            column_grad = qd.Vector([0.0, 0.0, 0.0, 0.0], dt=gs.qd_float)
                            for i_row_ in qd.static(range(3)):
                                i_row = i_row_rot_start + i_row_
                                jac_grad = (
                                    constraint_state.jac_grad[i_row, i_d, i_b]
                                    + jac_qvel_grad_rot[i_row_] * dyn_state.dofs.vel[i_d, i_b]
                                )
                                # jac[i_row, i_d] = 0.5 * torquescale * column[i_row_+1]
                                column_grad[i_row_ + 1] = column_grad[i_row_ + 1] + jac_grad * 0.5 * torquescale

                            # Replay column, column_lhs, jac_ang
                            cdof_ang = dyn_state.dofs.cdof_ang[i_d, i_b]
                            jac_ang = sign * cdof_ang
                            column_lhs = gu.qd_quat_mul_axis(inv_quat2, jac_ang)

                            # column = quat_mul(column_lhs, quat_ref)
                            column_lhs_grad = gu.qd_quat_mul_grad_lhs(column_lhs, quat_ref, column_grad)
                            quat_ref_grad_contrib = gu.qd_quat_mul_grad_rhs(column_lhs, quat_ref, column_grad)
                            quat_ref_grad = quat_ref_grad + quat_ref_grad_contrib

                            # column_lhs = quat_mul_axis(inv_quat2, jac_ang)
                            #            = quat_mul(inv_quat2, [0, jac_ang])
                            quat_jac_ang = qd.Vector([0.0, jac_ang[0], jac_ang[1], jac_ang[2]], dt=gs.qd_float)
                            inv_quat2_grad_contrib = gu.qd_quat_mul_grad_lhs(inv_quat2, quat_jac_ang, column_lhs_grad)
                            quat_jac_ang_grad = gu.qd_quat_mul_grad_rhs(inv_quat2, quat_jac_ang, column_lhs_grad)
                            inv_quat2_grad = inv_quat2_grad + inv_quat2_grad_contrib
                            jac_ang_grad = gs.qd_vec3(quat_jac_ang_grad[1], quat_jac_ang_grad[2], quat_jac_ang_grad[3])

                            # jac_ang = sign  *  cdof_ang[i_d]
                            dyn_state.dofs.cdof_ang.grad[i_d, i_b] += sign * jac_ang_grad

                        i_l = dyn_info.links.parent_idx[I_l]

                # Contribution through error_norm (shared across all 6 rows).
                if error_norm > EPS:
                    coef_error_norm = imp_grad_total * d_imp_d_imp_x / (width * error_norm)
                    # pos_error part
                    pos_error_grad_via_error_norm = coef_error_norm * pos_error
                    point1_grad = point1_grad + pos_error_grad_via_error_norm
                    point2_grad = point2_grad - pos_error_grad_via_error_norm
                    # rot_error part
                    rot_error_grad = rot_error_grad + coef_error_norm * rot_error

                # rot_error = error_quat.xyz  *  torquescale
                # => error_quat_grad = (0, rot_error_grad * torquescale)
                error_quat_grad = qd.Vector(
                    [
                        0.0,
                        rot_error_grad[0] * torquescale,
                        rot_error_grad[1] * torquescale,
                        rot_error_grad[2] * torquescale,
                    ],
                    dt=gs.qd_float,
                )
                inv_quat2_grad_eq = gu.qd_quat_mul_grad_lhs(inv_quat2, quat_ref, error_quat_grad)
                quat_ref_grad_eq = gu.qd_quat_mul_grad_rhs(inv_quat2, quat_ref, error_quat_grad)
                inv_quat2_grad = inv_quat2_grad + inv_quat2_grad_eq
                quat_ref_grad = quat_ref_grad + quat_ref_grad_eq

                # ---- Rotational bias t1 + t2 + t3 (see func_add_link_equality in solver.py) ----
                # Replay the bias intermediates from the same state the forward read.
                omega1 = dyn_state.links.cd_ang[i_l1, i_b]
                omega2 = dyn_state.links.cd_ang[i_l2, i_b]
                omega_rel = omega1 - omega2
                quat_omega1 = qd.Vector([0.0, omega1[0], omega1[1], omega1[2]], dt=gs.qd_float)
                quat_omega2 = qd.Vector([0.0, omega2[0], omega2[1], omega2[2]], dt=gs.qd_float)
                quat_omega_rel = qd.Vector([0.0, omega_rel[0], omega_rel[1], omega_rel[2]], dt=gs.qd_float)
                quat_dot1 = 0.5 * gu.qd_quat_mul(quat_omega1, quat1)
                quat_dot_ref = gu.qd_quat_mul(quat_dot1, relpose)
                quat_dot2 = 0.5 * gu.qd_quat_mul(quat_omega2, quat2)
                inv_quat_dot2 = gu.qd_inv_quat(quat_dot2)
                prod_1 = gu.qd_quat_mul_axis(inv_quat_dot2, omega_rel)
                prod_3 = gu.qd_quat_mul_axis(inv_quat2, omega_rel)

                omega1_grad = gs.qd_vec3(0.0, 0.0, 0.0)
                omega2_grad = gs.qd_vec3(0.0, 0.0, 0.0)
                omega_rel_grad = gs.qd_vec3(0.0, 0.0, 0.0)

                # t2 = quat_mul(quat_mul_axis(inv_quat2, cddb_ang), quat_ref), with cddb_ang = cddb1_ang - cddb2_ang the
                # difference of the chains' angular Jdot @ qvel and quat_mul_axis(u, a) = quat_mul(u, [0, a]).
                _jdotv1, cddb1_ang = solver.func_equality_jdotv(i_b, i_l1, point1, dyn_state, dyn_info, rigid_config)
                _jdotv2, cddb2_ang = solver.func_equality_jdotv(i_b, i_l2, point2, dyn_state, dyn_info, rigid_config)
                cddb_ang = cddb1_ang - cddb2_ang
                quat_cddb_ang = qd.Vector([0.0, cddb_ang[0], cddb_ang[1], cddb_ang[2]], dt=gs.qd_float)
                prod_2 = gu.qd_quat_mul_axis(inv_quat2, cddb_ang)
                prod_2_grad = gu.qd_quat_mul_grad_lhs(prod_2, quat_ref, bias_quat_grad)
                quat_ref_grad = quat_ref_grad + gu.qd_quat_mul_grad_rhs(prod_2, quat_ref, bias_quat_grad)
                inv_quat2_grad = inv_quat2_grad + gu.qd_quat_mul_grad_lhs(inv_quat2, quat_cddb_ang, prod_2_grad)
                quat_cddb_ang_grad = gu.qd_quat_mul_grad_rhs(inv_quat2, quat_cddb_ang, prod_2_grad)
                cddb_ang_grad = gs.qd_vec3(quat_cddb_ang_grad[1], quat_cddb_ang_grad[2], quat_cddb_ang_grad[3])
                func_cddb_ang_bw(i_b, i_l1, cddb_ang_grad, dyn_state, dyn_info, rigid_config)
                func_cddb_ang_bw(i_b, i_l2, -cddb_ang_grad, dyn_state, dyn_info, rigid_config)

                # t3 = quat_mul(quat_mul_axis(inv_quat2, omega_rel), quat_dot_ref)
                prod_3_grad = gu.qd_quat_mul_grad_lhs(prod_3, quat_dot_ref, bias_quat_grad)
                quat_dot_ref_grad = gu.qd_quat_mul_grad_rhs(prod_3, quat_dot_ref, bias_quat_grad)
                inv_quat2_grad = inv_quat2_grad + gu.qd_quat_mul_grad_lhs(inv_quat2, quat_omega_rel, prod_3_grad)
                quat_omega_rel_grad_t3 = gu.qd_quat_mul_grad_rhs(inv_quat2, quat_omega_rel, prod_3_grad)
                for i in qd.static(range(3)):
                    omega_rel_grad[i] = omega_rel_grad[i] + quat_omega_rel_grad_t3[i + 1]
                # quat_dot_ref = quat_mul(quat_dot1, relpose); relpose is a model param
                quat_dot1_grad = gu.qd_quat_mul_grad_lhs(quat_dot1, relpose, quat_dot_ref_grad)
                # quat_dot1 = 0.5 * quat_mul([0, omega1], quat1)
                quat_omega1_grad = gu.qd_quat_mul_grad_lhs(quat_omega1, quat1, 0.5 * quat_dot1_grad)
                quat1_grad_bias = gu.qd_quat_mul_grad_rhs(quat_omega1, quat1, 0.5 * quat_dot1_grad)
                for i in qd.static(range(3)):
                    omega1_grad[i] = omega1_grad[i] + quat_omega1_grad[i + 1]

                # t1 = quat_mul(quat_mul_axis(inv_quat(quat_dot2), omega_rel), quat_ref)
                prod_1_grad = gu.qd_quat_mul_grad_lhs(prod_1, quat_ref, bias_quat_grad)
                quat_ref_grad = quat_ref_grad + gu.qd_quat_mul_grad_rhs(prod_1, quat_ref, bias_quat_grad)
                inv_quat_dot2_grad = gu.qd_quat_mul_grad_lhs(inv_quat_dot2, quat_omega_rel, prod_1_grad)
                quat_omega_rel_grad_t1 = gu.qd_quat_mul_grad_rhs(inv_quat_dot2, quat_omega_rel, prod_1_grad)
                for i in qd.static(range(3)):
                    omega_rel_grad[i] = omega_rel_grad[i] + quat_omega_rel_grad_t1[i + 1]
                # inv_quat flips the xyz signs of the incoming gradient
                quat_dot2_grad = qd.Vector(
                    [inv_quat_dot2_grad[0], -inv_quat_dot2_grad[1], -inv_quat_dot2_grad[2], -inv_quat_dot2_grad[3]],
                    dt=gs.qd_float,
                )
                # quat_dot2 = 0.5 * quat_mul([0, omega2], quat2)
                quat_omega2_grad = gu.qd_quat_mul_grad_lhs(quat_omega2, quat2, 0.5 * quat_dot2_grad)
                quat2_grad_bias = gu.qd_quat_mul_grad_rhs(quat_omega2, quat2, 0.5 * quat_dot2_grad)
                for i in qd.static(range(3)):
                    omega2_grad[i] = omega2_grad[i] + quat_omega2_grad[i + 1]

                # omega_rel = omega1 - omega2; omega_c = links.cd_ang[link_c]
                omega1_grad = omega1_grad + omega_rel_grad
                omega2_grad = omega2_grad - omega_rel_grad
                dyn_state.links.cd_ang.grad[i_l1, i_b] += omega1_grad
                dyn_state.links.cd_ang.grad[i_l2, i_b] += omega2_grad

                # inv_quat2 = inv_quat(quat2): (w, x, y, z) -> (w, -x, -y, -z)
                # => quat2_grad += (inv_quat2_grad[0], -inv_quat2_grad[1], -inv_quat2_grad[2], -inv_quat2_grad[3])
                quat2_grad_from_inv = qd.Vector(
                    [inv_quat2_grad[0], -inv_quat2_grad[1], -inv_quat2_grad[2], -inv_quat2_grad[3]], dt=gs.qd_float
                )

                # quat_ref = quat_mul(quat1, relpose), relpose a model param
                quat1_grad_from_ref = gu.qd_quat_mul_grad_lhs(quat1, relpose, quat_ref_grad)

                # point1, point2 -> dyn_state.links.{pos, quat}.
                quat1_grad_anchor = gu.qd_transform_by_quat_grad_quat(anchor1_pos, quat1, point1_grad)
                quat2_grad_anchor = gu.qd_transform_by_quat_grad_quat(anchor2_pos, quat2, point2_grad)

                dyn_state.links.pos.grad[i_l1, i_b] += point1_grad
                dyn_state.links.pos.grad[i_l2, i_b] += point2_grad
                dyn_state.links.quat.grad[i_l1, i_b] += quat1_grad_anchor + quat1_grad_from_ref + quat1_grad_bias
                dyn_state.links.quat.grad[i_l2, i_b] += quat2_grad_anchor + quat2_grad_from_inv + quat2_grad_bias
