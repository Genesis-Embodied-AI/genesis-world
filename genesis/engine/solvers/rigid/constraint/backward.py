import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.collider.data import ColliderState
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from genesis.utils.data import eoa

from . import solver
from .data import ConstraintState


@qd.func
def func_matvec_Ap_per_env(i_b: int, constraint_state: ConstraintState, dyn_info: DynInfo, rigid_info: RigidInfo):
    """
    Compute Ap = (M + J^T * diag(D) * J) * p on the current active set, which is used for solving the adjoint u.

    Specifically, M = mass matrix, J = Jacobian, diag(D) = diagonal matrix of efc_D, and p = search direction.
    """
    n_dofs = constraint_state.bw_p.shape[0]
    for i_d in range(n_dofs):
        constraint_state.bw_Ap[i_d, i_b] = 0.0

    # Mp: Block multiplication
    n_entities = dyn_info.entities.link_start.shape[0]
    for i_e in range(n_entities):
        for i_d in range(dyn_info.entities.dof_start[i_e], dyn_info.entities.dof_end[i_e]):
            acc = gs.qd_float(0.0)
            for j_d in range(dyn_info.entities.dof_start[i_e], dyn_info.entities.dof_end[i_e]):
                acc += rigid_info.mass_mat[i_d, j_d, i_b] * constraint_state.bw_p[j_d, i_b]
            constraint_state.bw_Ap[i_d, i_b] += acc

    # tmp = J v
    for i_row in range(constraint_state.n_rows[i_b]):
        jv = gs.qd_float(0.0)
        for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
            i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
            jv += constraint_state.jac[i_row, i_d, i_b] * constraint_state.bw_p[i_d, i_b]
        # only active rows contribute
        jv *= constraint_state.efc_D[i_row, i_b] * constraint_state.is_active[i_row, i_b]
        # out += J^T (D * J v)
        for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
            i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
            constraint_state.bw_Ap[i_d, i_b] += constraint_state.jac[i_row, i_d, i_b] * jv


@qd.func
def func_solve_adjoint_u_cg_per_env(
    i_b: int, constraint_state: ConstraintState, dyn_info: DynInfo, rigid_info: RigidInfo
):
    """Conjugate-gradient (CG) solve of A u = g for a single environment [i_b].

    A = M + J^T diag(D) J is applied implicitly by func_matvec_Ap_per_env, which reads rigid_info.mass_mat directly and
    loops only over the active rows, so this also solves the unconstrained case A = M (empty J term).
    """
    n_dofs = constraint_state.bw_u.shape[0]

    # r = g - A*0 = g ; p = r ; u = 0
    r_sq = gs.qd_float(0.0)
    for i_d in range(n_dofs):
        constraint_state.bw_u[i_d, i_b] = 0.0
        constraint_state.bw_r[i_d, i_b] = constraint_state.dL_dqacc[i_d, i_b]
        constraint_state.bw_p[i_d, i_b] = constraint_state.bw_r[i_d, i_b]
        r_sq += constraint_state.bw_r[i_d, i_b] * constraint_state.bw_r[i_d, i_b]

    # The stopping target is relative to the seed |g|^2: an absolute threshold either exits at a huge relative
    # residual when g is small (each backward substep shrinks the upstream gradient by roughly the loss scale) or,
    # past convergence, lets the clamped alpha / beta denominators inject garbage steps that corrupt u. The
    # denominator break exits once p collapses to the round-off floor, where p^T A p underflows for a positive
    # semi-definite (PSD) A; alpha and beta then never need clamping.
    r_sq_target = r_sq * rigid_info.EPS[None] * rigid_info.EPS[None]
    for _ in range(rigid_info.iterations[None]):
        if r_sq <= r_sq_target:
            break
        func_matvec_Ap_per_env(i_b, constraint_state, dyn_info, rigid_info)

        # alpha = (r,r)/(p,Ap)
        pAp = gs.qd_float(0.0)
        for i_d in range(n_dofs):
            pAp += constraint_state.bw_p[i_d, i_b] * constraint_state.bw_Ap[i_d, i_b]
        if pAp <= 0.0:
            break
        alpha = r_sq / pAp

        # u += alpha p ; r -= alpha Ap
        for i_d in range(n_dofs):
            constraint_state.bw_u[i_d, i_b] += alpha * constraint_state.bw_p[i_d, i_b]
            constraint_state.bw_r[i_d, i_b] -= alpha * constraint_state.bw_Ap[i_d, i_b]

        # beta = (r_new,r_new)/(r_old,r_old) ; p = r + beta p
        r_sq_new = gs.qd_float(0.0)
        for i_d in range(n_dofs):
            r_sq_new += constraint_state.bw_r[i_d, i_b] * constraint_state.bw_r[i_d, i_b]
        beta = r_sq_new / r_sq
        r_sq = r_sq_new
        for i_d in range(n_dofs):
            constraint_state.bw_p[i_d, i_b] = constraint_state.bw_r[i_d, i_b] + beta * constraint_state.bw_p[i_d, i_b]


@qd.kernel(fastcache=True)
def kernel_solve_adjoint_u(
    constraint_state: ConstraintState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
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
    -D * (J qacc - aref) on an active row and a constant otherwise, so g += J^T * (-D * dL/defc_force).
    """
    _B = constraint_state.bw_u.shape[1]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_row, i_b in qd.ndrange(*constraint_state.bw_Ju.shape, axes=qd.static(eoa(constraint_state.dL_dqacc))):
        if i_row < constraint_state.n_rows[i_b] and constraint_state.is_active[i_row, i_b] != 0:
            dL_dJaref = -constraint_state.efc_D[i_row, i_b] * constraint_state.efc_force.grad[i_row, i_b]
            for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                qd.atomic_add(constraint_state.dL_dqacc[i_d, i_b], constraint_state.jac[i_row, i_d, i_b] * dL_dJaref)

    # Initialize u
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_d, i_b in qd.ndrange(*constraint_state.bw_u.shape, axes=qd.static(eoa(constraint_state.bw_u))):
        constraint_state.bw_u[i_d, i_b] = 0.0

    if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
        for i_b in range(_B):
            if constraint_state.n_rows[i_b] == 0:
                # No active constraint: A = M. The forward's constrained-Hessian Cholesky nt_H is unreliable for
                # these envs (the GPU tiled factorization skips them), so solve M u = g via CG, which reads mass_mat
                # directly and never touches nt_H.
                func_solve_adjoint_u_cg_per_env(i_b, constraint_state, dyn_info, rigid_info)
            else:
                # Reuse the forward's Cholesky factor A = L L^T through the forward's own solve, which reads L per
                # island where the per-island factor wrote it (see func_cholesky_solve_per_island).
                for i_island in range(constraint_state.island.n_islands[i_b]):
                    solver.func_cholesky_solve_per_island(
                        i_b, i_island, constraint_state.dL_dqacc, constraint_state.bw_u, constraint_state, rigid_config
                    )
    else:
        # CG solver for A * u = g (parallelized over the batch dimension).
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
        for i_b in range(_B):
            func_solve_adjoint_u_cg_per_env(i_b, constraint_state, dyn_info, rigid_info)


@qd.kernel(fastcache=True)
def kernel_compute_gradients(constraint_state: ConstraintState, rigid_info: RigidInfo):
    r"""
    Compute gradients of the loss with respect to the input variables to this solver. Note that we use the intermediate
    adjoint vector [u] computed in [kernel_solve_adjoint_u] to compute these gradients.

    Specifically, the gradients are computed as follows:
    - dL_dM = -u * qacc^T
    - dL_djac = -[u * y^T + qacc * (D \odot (Ju))^T] (y = D \odot Jaref, Jaref = Jqacc - aref)
    - dL_daref = Ju \odot D
    - dL_defc_D = -Ju \odot (Jqacc - aref)
    - dL_dforce = u
    The gradient of the constraint forces efc_force adds to Ju in the terms of aref, efc_D and J (see
    kernel_solve_adjoint_u), and is cleared once consumed, since every substep overwrites efc_force.
    """
    _B = constraint_state.bw_u.shape[1]
    n_dofs = constraint_state.bw_u.shape[0]

    # The adjoint of the mass matrix is read whole (see kernel_accumulate_constraint_solver_grads), so it is cleared
    # whole before the mass blocks are written
    for i_d, j_d, i_b in qd.ndrange(n_dofs, n_dofs, _B):
        constraint_state.dL_dM[i_d, j_d, i_b] = gs.qd_float(0.0)

    # force: u
    for i_d, i_b in qd.ndrange(n_dofs, _B, axes=qd.static(eoa(constraint_state.dL_dforce))):
        constraint_state.dL_dforce[i_d, i_b] = constraint_state.bw_u[i_d, i_b]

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
            dL_daref = constraint_state.efc_D[i_row, i_b] * bw_Ju_force
            constraint_state.dL_daref[i_row, i_b] = dL_daref if is_active else gs.qd_float(0.0)
            constraint_state.dL_defc_D[i_row, i_b] = -bw_Ju_force * Jaref if is_active else gs.qd_float(0.0)
            # J: -[u * y^T + qacc * (D \odot (Ju))^T]
            for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                dL_djac = -(constraint_state.bw_u[i_d, i_b] * y + constraint_state.qacc[i_d, i_b] * dL_daref)
                constraint_state.dL_djac[i_row, i_d, i_b] = dL_djac if is_active else gs.qd_float(0.0)
        constraint_state.efc_force.grad[i_row, i_b] = gs.qd_float(0.0)

    # M: -u * qacc^T, over the mass blocks the forward reads (see dofs_mass_block_start in rigid/data.py): an entry
    # outside them is structurally zero and moves nothing, so its gradient is zero.
    for i_d, i_b in qd.ndrange(n_dofs, _B, axes=qd.static(eoa(constraint_state.dL_dM))):
        for j_d in range(rigid_info.dofs_mass_block_start[i_d], rigid_info.dofs_mass_block_end[i_d]):
            val1 = -constraint_state.bw_u[i_d, i_b] * constraint_state.qacc[j_d, i_b]
            val2 = -constraint_state.bw_u[j_d, i_b] * constraint_state.qacc[i_d, i_b]
            constraint_state.dL_dM[i_d, j_d, i_b] = (val1 + val2) * 0.5  # symmetrize


@qd.kernel(fastcache=True)
def kernel_load_dL_dqacc_from_acc_grad(
    dyn_state: DynState, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Copy the acc grad into constraint_state.dL_dqacc (the input buffer consumed by kernel_solve_adjoint_u) and
    zero the source grad so the downstream implicit-function-theorem path does not re-consume it.
    """
    qd.loop_config(
        name="kernel_load_dL_dqacc_from_acc_grad", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    )
    for i_d, i_b in qd.ndrange(*dyn_state.dofs.acc.shape, axes=qd.static(eoa(constraint_state.dL_dqacc))):
        constraint_state.dL_dqacc[i_d, i_b] = dyn_state.dofs.acc.grad[i_d, i_b]
        dyn_state.dofs.acc.grad[i_d, i_b] = gs.qd_float(0.0)


@qd.kernel(fastcache=True)
def kernel_accumulate_constraint_solver_grads(
    dyn_state: DynState, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Fold the constraint-solver adjoint outputs into the autodiff grad fields:
    dyn_state.dofs.qf_smooth.grad += constraint_state.dL_dforce
    rigid_info.mass_mat.grad      += constraint_state.dL_dM
    The solve reads its smooth force from qf_smooth (see kernel_solve_init), so its gradient lands there.
    """
    _B = dyn_state.dofs.qf_smooth.shape[1]
    n_dofs = dyn_state.dofs.qf_smooth.shape[0]
    qd.loop_config(
        name="kernel_accumulate_constraint_solver_grads",
        serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL),
    )
    for i_d, i_b in qd.ndrange(n_dofs, _B, axes=qd.static(eoa(dyn_state.dofs.qf_smooth))):
        dyn_state.dofs.qf_smooth.grad[i_d, i_b] += constraint_state.dL_dforce[i_d, i_b]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_d, j_d, i_b in qd.ndrange(n_dofs, n_dofs, _B):
        rigid_info.mass_mat.grad[i_d, j_d, i_b] += constraint_state.dL_dM[i_d, j_d, i_b]


# ---------------------------------------------------------------------------
# Manual reverses of the constraint-row assembly (equality, frictionloss, contact, joint-limit). Shared
# conventions for the kernels below.
#
# These reverses are manual because the constraint rows are built inside the forward solver with a data-dependent
# count and ordering - i_row is assigned by atomic_add as active rows are discovered - and the row index is
# a runtime quantity outside what autograd can tape.
#
# Upstream grads: kernel_compute_gradients populates, per constraint row i_row, constraint_state.dL_daref[i_row]
# (dL/d aref), dL_defc_D[i_row] (dL/d efc_D), and dL_djac[i_row, i_d] (dL/d jac). The contact and equality
# reverses use dL_djac; the frictionloss and joint-limit reverses ignore it (their jac entries are the constants
# 1.0 and piecewise +-1 respectively, so the sub-gradient w.r.t. jac is 0). Each kernel consumes these and
# accumulates into its own differentiable inputs.
#
# i_row row layout: the forward adds rows in the order equality -> frictionloss -> contact -> joint-limit
# (see add_equality_constraints / add_inequality_constraints in solver.py). All three equality sub-types (JOINT,
# CONNECT, WELD) are differentiated by kernel_manual_add_equality_constraints_bw. The manual reverses re-walk the
# same forward loops deterministically to recover their own i_row:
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
            imp, aref     = gu.imp_aref(sol_params, pos_delta, jac_qvel, pos_delta)
            diag_raw      = invweight * (1 - imp) / imp
            diag          = max(diag_raw, EPS)
            efc_D         = 1 / diag

        d(pos_delta) / d(qpos) = sign      (chosen branch of `min`)
        d(jac_qvel) / d(vel)   = sign

        dL/d(imp) = g_aref * d(aref)/d(imp) + g_efc_D * d(efc_D)/d(imp)
                  g_aref = dL_daref[i_row],  g_efc_D = dL_defc_D[i_row]

        dL/d(pos_delta) = g_aref * d(aref)/d(pos_delta)|_direct
                        + dL/d(imp) * d(imp)/d(imp_x) * d(imp_x)/d(pos_delta)

        dL/d(jac_qvel)  = g_aref * d(aref)/d(jac_qvel) = -g_aref * damping

        dL/d(qpos)      += sign * dL/d(pos_delta)
        dL/d(vel)       += sign * dL/d(jac_qvel)
    """
    EPS = rigid_info.EPS[None]
    _B = constraint_state.jac.shape[2]
    n_links = dyn_info.links.root_idx.shape[0]

    qd.loop_config(
        name="kernel_manual_add_joint_limit_constraints_bw",
        serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL),
    )
    for i_b in range(_B):
        # Forward row layout: equality -> frictionloss -> contact -> joint-limit.
        # Seed the joint-limit counter past equality + frictionloss (always)
        # and collision (when on).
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
                        imp, damping, stiffness, d_imp_d_imp_x = gu.imp_aref_grad(sol_params, pos_delta)
                        width = sol_params[4]

                        invweight = dyn_info.dofs.invweight[I_d]
                        diag_raw = invweight * (1.0 - imp) / imp
                        diag = qd.max(diag_raw, EPS)

                        # Upstream grads.
                        g_aref = constraint_state.dL_daref[i_row, i_b]
                        g_efc_D = constraint_state.dL_defc_D[i_row, i_b]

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
                        dL_d_imp = g_aref * d_aref_d_imp + g_efc_D * d_efc_D_d_imp
                        dL_d_pos_delta = g_aref * d_aref_d_pos_delta_direct + dL_d_imp * d_imp_d_pos_delta
                        dL_d_jac_qvel = g_aref * d_aref_d_jac_qvel

                        # --- Propagate ---
                        rigid_info.qpos.grad[i_q, i_b] += sign * dL_d_pos_delta
                        dyn_state.dofs.vel.grad[i_d, i_b] += sign * dL_d_jac_qvel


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
    (cdof / root_COM / vel grads feed the COM / forward-dynamics reverse chain;
    contact_data grads feed `collider.backward`.)

    Forward recap (per contact `i_c`, per friction-pyramid row `i_row_` in 0..3):
        d1, d2 = qd_orthogonals(normal);  d = sign_d * (d1 if i_row_<2 else d2),  sign_d = 2*(i_row_%2)-1
        lin_dir = d * friction - normal
        jac[i_row, i_d] = sum_chain (sign * vel_motion(i_d)) . lin_dir
            vel_motion = cdof_vel - offset x cdof_ang,  offset = contact_pos - root_COM[i_l]
        jac_qvel = sum_chain jac[i_row, i_d] * dofs_vel[i_d]
        imp, aref = imp_aref(sol_params, -penetration, jac_qvel, -penetration)
        diag = (invweight + mu2 invweight) * 2 mu2 (1-imp)/imp, mu2 = friction^2/impratio ; efc_D = 1/diag
    """
    EPS = rigid_info.EPS[None]
    _B = dyn_state.dofs.ctrl_mode.shape[1]
    max_raw_contacts = collider_state.contact_data.link_a.shape[0]

    qd.loop_config(
        name="kernel_manual_add_contact_constraints_bw",
        # Per-contact reverses are independent (grad writes accumulate atomically); same gate as the forward
        # per-contact assembly in solver.py.
        serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL),
    )
    for i_c_, i_b in qd.ndrange(max_raw_contacts, _B):
        i_c_start = collider_state.n_contacts_hibernated[i_b]
        if i_c_ < collider_state.n_contacts[i_b] - i_c_start:
            # The forward assembles the contact rows in logical (sorted) order of the live contacts: row group i_c_
            # maps to physical contact contact_sort_idx[i_c_start + i_c_] (see add_inequality_constraints).
            i_c = collider_state.contact_sort_idx[i_c_start + i_c_, i_b]
            i_la = collider_state.contact_data.link_a[i_c, i_b]
            i_lb = collider_state.contact_data.link_b[i_c, i_b]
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
            is_branch_a = qd.abs(normal_y) < 0.5
            d2_raw = gs.qd_vec3(0.0, 0.0, 0.0)
            if is_branch_a:
                d2_raw = gs.qd_vec3(-normal_x * normal_y, 1.0 - normal_y * normal_y, -normal_z * normal_y)
            else:
                d2_raw = gs.qd_vec3(-normal_x * normal_z, -normal_y * normal_z, 1.0 - normal_z * normal_z)
            d2_raw_norm = d2_raw.norm()
            d2 = d2_raw / d2_raw_norm
            d1 = d2.cross(normal)

            neg_pen = -penetration
            imp, damping, stiffness, d_imp_d_imp_x = gu.imp_aref_grad(sol_params, neg_pen)
            # d(imp_x)/d(penetration) = -sign(neg_pen)/width
            sign_neg = gs.qd_float(1.0) if neg_pen >= 0 else gs.qd_float(-1.0)
            d_imp_x_d_pen = -sign_neg / sol_params[4]

            # diag = diag_scale * (1-imp)/imp with the impratio-regularized cone coefficient of the forward:
            # friction_sq_reg = friction^2 / impratio (see func_add_contact_constraints in solver.py).
            friction_sq_reg = friction * friction / rigid_info.impratio[None]
            diag_scale = (invweight + friction_sq_reg * invweight) * 2.0 * friction_sq_reg
            diag_raw = diag_scale * (1.0 - imp) / imp
            diag = qd.max(diag_raw, EPS)

            d_diag_d_imp = gs.qd_float(0.0)
            if diag_raw > EPS:
                d_diag_d_imp = -diag_scale / (imp * imp)
            d_efc_D_d_imp = -d_diag_d_imp / (diag * diag)

            # Accumulators for this contact's differentiable inputs.
            g_pos = gs.qd_vec3(0.0, 0.0, 0.0)
            g_normal = gs.qd_vec3(0.0, 0.0, 0.0)
            g_pen = gs.qd_float(0.0)
            g_d1 = gs.qd_vec3(0.0, 0.0, 0.0)
            g_d2 = gs.qd_vec3(0.0, 0.0, 0.0)

            # Forward row layout: equality -> frictionloss -> contact -> joint-limit.
            # Offset past equality + frictionloss.
            nef = constraint_state.n_rows_equality[i_b] + constraint_state.n_rows_frictionloss[i_b]
            for i_row_ in range(qd.static(rigid_config.rows_per_contact)):
                sign_d = gs.qd_float(2 * (i_row_ % 2) - 1)
                d = sign_d * d1 if i_row_ < 2 else sign_d * d2
                lin_dir = d * friction - normal
                i_row = nef + i_c_ * qd.static(rigid_config.rows_per_contact) + i_row_

                g_aref = constraint_state.dL_daref[i_row, i_b]
                g_efc_D = constraint_state.dL_defc_D[i_row, i_b]

                # aref = -damping*jac_qvel + stiffness*imp*penetration  (pos arg = -penetration)
                d_aref_d_imp = stiffness * penetration
                d_aref_d_pen_direct = stiffness * imp
                d_aref_d_jac_qvel = -damping

                dL_d_imp = g_aref * d_aref_d_imp + g_efc_D * d_efc_D_d_imp
                dL_d_pen = g_aref * d_aref_d_pen_direct + dL_d_imp * d_imp_d_imp_x * d_imp_x_d_pen
                g_pen += dL_d_pen
                dL_d_jac_qvel = g_aref * d_aref_d_jac_qvel

                # d(jac_qvel)/d(vel[i_d]) = jac[i_row, i_d]: accumulate once per relevant dof recorded by the
                # forward row assembly - the chain walk below visits shared ancestor dofs of same-root pairs
                # twice (see _func_append_relevant_dof in solver.py).
                for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                    i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                    qd.atomic_add(
                        dyn_state.dofs.vel.grad[i_d, i_b], dL_d_jac_qvel * constraint_state.jac[i_row, i_d, i_b]
                    )

                # Reverse jac[i_row, i_d] over the kinematic chain.
                g_lin_dir = gs.qd_vec3(0.0, 0.0, 0.0)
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

                            g_jac = (
                                constraint_state.dL_djac[i_row, i_d, i_b] + dL_d_jac_qvel * dyn_state.dofs.vel[i_d, i_b]
                            )

                            # jac_contrib = (sign * vel_motion) . lin_dir
                            g_lin_dir += g_jac * sign * vel_motion
                            # dL/d(vel_motion)
                            g_vel_motion = g_jac * sign * lin_dir

                            # vel_motion = cdof_vel - offset x cdof_ang
                            qd.atomic_add(dyn_state.dofs.cdof_vel.grad[i_d, i_b], g_vel_motion)
                            qd.atomic_add(dyn_state.dofs.cdof_ang.grad[i_d, i_b], offset.cross(g_vel_motion))
                            # dL/d(offset)
                            g_offset = -cdof_ang.cross(g_vel_motion)
                            g_pos += g_offset
                            qd.atomic_sub(dyn_state.links.root_COM.grad[i_l, i_b], g_offset)

                        i_l = dyn_info.links.parent_idx[I_l]

                # lin_dir = d*friction - normal
                g_normal += -g_lin_dir
                g_d = g_lin_dir * friction
                if i_row_ < 2:
                    g_d1 += sign_d * g_d
                else:
                    g_d2 += sign_d * g_d

            # Reverse qd_orthogonals: d1 = d2 x normal, d2 = normalize(d2_raw(normal)).
            g_d2_total = g_d2 + normal.cross(g_d1)
            g_normal += g_d1.cross(d2)
            # d2 = d2_raw / |d2_raw|
            g_d2_raw = (g_d2_total - g_d2_total.dot(d2) * d2) / d2_raw_norm
            # d2_raw(normal) branch Jacobian
            if is_branch_a:
                # d2_raw = (-normal_x normal_y, 1 - normal_y^2, -normal_z normal_y)
                g_normal[0] += g_d2_raw[0] * (-normal_y)
                g_normal[1] += g_d2_raw[0] * (-normal_x) + g_d2_raw[1] * (-2.0 * normal_y) + g_d2_raw[2] * (-normal_z)
                g_normal[2] += g_d2_raw[2] * (-normal_y)
            else:
                # d2_raw = (-normal_x normal_z, -normal_y normal_z, 1 - normal_z^2)
                g_normal[0] += g_d2_raw[0] * (-normal_z)
                g_normal[1] += g_d2_raw[1] * (-normal_z)
                g_normal[2] += g_d2_raw[0] * (-normal_x) + g_d2_raw[1] * (-normal_y) + g_d2_raw[2] * (-2.0 * normal_z)

            for j in qd.static(range(3)):
                collider_state.contact_data.pos.grad[i_c, i_b][j] = g_pos[j]
                collider_state.contact_data.normal.grad[i_c, i_b][j] = g_normal[j]
            collider_state.contact_data.penetration.grad[i_c, i_b] = g_pen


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
        imp, aref = imp_aref(sol_params, 0, jac_qvel, 0)
        diag = max(invweight * (1 - imp) / imp, EPS); efc_D = 1/diag

    Reverse: pos_delta = 0 kills both the `imp  *  pos_delta` term in `aref`
    and the entire `imp` sensitivity to anything (imp_x = 0 => within_clamp
    is False => d_imp / d_anything = 0). What survives is the direct
    `aref = -damping  *  jac_qvel` term, so

        dL/d_vel[i_d] += dL_daref[i_row] * (-damping)
    """
    EPS = rigid_info.EPS[None]
    _B = constraint_state.jac.shape[2]
    n_links = dyn_info.links.root_idx.shape[0]

    qd.loop_config(
        name="kernel_manual_add_frictionloss_constraints_bw",
        # Same serialize condition as the forward; see func_add_frictionloss_constraints in solver.py for the Metal gate
        serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL and rigid_config.backend != gs.metal),
    )
    for i_b in range(_B):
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

                        g_aref = constraint_state.dL_daref[i_row, i_b]
                        # jac = 1.0 constant => dL/d_vel = dL/d_jac_qvel.
                        dyn_state.dofs.vel.grad[i_d, i_b] += g_aref * (-damping)


@qd.func
def func_cddb_ang_bw(
    i_b: int,
    i_l: int,
    g_cddb_ang: qd.types.vector(3),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    """Reverse of the chain contraction cddb_ang = sum_d cdofd_ang[d] * vel[d] (see func_equality_jdotv in
    solver.py), accumulating into cdofd_ang.grad and vel.grad over the link's ancestor dofs."""
    while i_l > -1:
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
            dyn_state.dofs.cdofd_ang.grad[i_d, i_b] += g_cddb_ang * dyn_state.dofs.vel[i_d, i_b]
            dyn_state.dofs.vel.grad[i_d, i_b] += g_cddb_ang.dot(dyn_state.dofs.cdofd_ang[i_d, i_b])
        i_l = dyn_info.links.parent_idx[I_l]


@qd.func
def func_equality_jdotv_bw(
    i_b: int,
    i_l: int,
    anchor_pos: qd.types.vector(3),
    g_jdotv: qd.types.vector(3),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    """Reverse of func_equality_jdotv (see solver.py) for one chain, given the upstream gradient g_jdotv of its
    linear Jdot @ qvel.

    Accumulates into the chain dofs' cdofd_ang / cdofd_vel / vel grads and the link's cd_ang / cd_vel / root_COM
    grads, and returns the gradient w.r.t. the world anchor position (the caller owns the anchor -> link pos / quat
    chain). Returns zero for the world (i_l == -1)."""
    g_anchor = gs.qd_vec3(0.0, 0.0, 0.0)
    if i_l > -1:
        # Replay the chain contraction; only cddb_ang is consumed by the adjoint below
        _jdotv, cddb_ang = solver.func_equality_jdotv(i_b, i_l, anchor_pos, dyn_state, dyn_info, rigid_config)
        offset = anchor_pos - dyn_state.links.root_COM[i_l, i_b]
        pvel = dyn_state.links.cd_vel[i_l, i_b] + dyn_state.links.cd_ang[i_l, i_b].cross(offset)

        # jdotv = cddb_vel + cddb_ang x offset + cd_ang x pvel, using g_u = w x g and g_w = g x u for c = u x w
        g_cddb_vel = g_jdotv
        g_cddb_ang = offset.cross(g_jdotv)
        g_offset = g_jdotv.cross(cddb_ang)
        g_cd_ang = pvel.cross(g_jdotv)
        g_pvel = g_jdotv.cross(dyn_state.links.cd_ang[i_l, i_b])

        # pvel = cd_vel + cd_ang x offset
        g_cd_vel = g_pvel
        g_cd_ang = g_cd_ang + offset.cross(g_pvel)
        g_offset = g_offset + g_pvel.cross(dyn_state.links.cd_ang[i_l, i_b])

        # offset = anchor_pos - root_COM[i_l]
        g_anchor = g_offset
        dyn_state.links.root_COM.grad[i_l, i_b] += -g_offset
        dyn_state.links.cd_ang.grad[i_l, i_b] += g_cd_ang
        dyn_state.links.cd_vel.grad[i_l, i_b] += g_cd_vel

        # cddb_{ang,vel} = sum_d cdofd_{ang,vel}[d] * vel[d] over the ancestor chain
        while i_l > -1:
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
                dyn_state.dofs.cdofd_ang.grad[i_d, i_b] += g_cddb_ang * dyn_state.dofs.vel[i_d, i_b]
                dyn_state.dofs.cdofd_vel.grad[i_d, i_b] += g_cddb_vel * dyn_state.dofs.vel[i_d, i_b]
                dyn_state.dofs.vel.grad[i_d, i_b] += g_cddb_ang.dot(dyn_state.dofs.cdofd_ang[i_d, i_b])
                dyn_state.dofs.vel.grad[i_d, i_b] += g_cddb_vel.dot(dyn_state.dofs.cdofd_vel[i_d, i_b])
            i_l = dyn_info.links.parent_idx[I_l]
    return g_anchor


@qd.kernel(fastcache=True)
def kernel_manual_add_equality_constraints_bw(
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Manual reverse of `add_equality_constraints` (JOINT + CONNECT + WELD).

    * JOINT   - constrains one scalar dof, optionally against another via a quartic polynomial (1 row).
    * CONNECT - 3 rows pinning `global_anchor1` to `global_anchor2` in world.
    * WELD    - 6 rows: 3 position + 3 orientation, all sharing a single
                combined `pos_imp = ||all_error||` (6D).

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
        diff = qpos[i_q2] - qpos0[i_q2], or 0 when joint2 is omitted
        pos_poly = coef_0 + coef_1 * diff + coef_2 * diff^2 + coef_3 * diff^3 + coef_4 * diff^4
        pos = qpos[i_q1] - qpos0[i_q1] - pos_poly
        deriv = d(pos_poly)/d(diff) = coef_1 + 2 * coef_2 * diff + 3 * coef_3 * diff^2 + 4 * coef_4 * diff^3
        jac[i_row, i_d1] = 1.0
        jac[i_row, i_d2] = -deriv, when joint2 exists
        jac_qvel = vel[i_d1] - deriv * vel[i_d2], the second term only when joint2 exists
        imp, aref = imp_aref(sol_params, -|pos|, jac_qvel, pos)
            aref = -damping * jac_qvel - stiffness * imp * pos
        diag = max(invweight * (1 - imp) / imp, EPS); efc_D = 1/diag
    """
    EPS = rigid_info.EPS[None]
    _B = constraint_state.jac.shape[2]

    qd.loop_config(
        name="kernel_manual_add_equality_constraints_bw",
        serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL),
    )
    for i_b in range(_B):
        # Equality is the first constraint group; row counter starts at 0.
        i_row_next = gs.qd_int(0)

        for i_eq in range(constraint_state.qd_n_equalities[i_b]):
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
                diff = gs.qd_float(0.0)
                if i_j2 >= 0:
                    I_j2 = [i_j2, i_b] if qd.static(rigid_config.batch_joints_info) else i_j2
                    i_q2 = dyn_info.joints.q_start[I_j2]
                    i_d2 = dyn_info.joints.dof_start[I_j2]
                    diff = rigid_info.qpos[i_q2, i_b] - rigid_info.qpos0[i_q2, i_b]

                coef_0 = dyn_info.equalities.eq_data[i_eq, i_b][0]
                coef_1 = dyn_info.equalities.eq_data[i_eq, i_b][1]
                coef_2 = dyn_info.equalities.eq_data[i_eq, i_b][2]
                coef_3 = dyn_info.equalities.eq_data[i_eq, i_b][3]
                coef_4 = dyn_info.equalities.eq_data[i_eq, i_b][4]

                diff2 = diff * diff
                diff3 = diff2 * diff
                diff4 = diff3 * diff
                pos = pos1 - ref1 - coef_0 - coef_1 * diff - coef_2 * diff2 - coef_3 * diff3 - coef_4 * diff4
                deriv = coef_1 + 2.0 * coef_2 * diff + 3.0 * coef_3 * diff2 + 4.0 * coef_4 * diff3
                d_deriv_d_diff = 2.0 * coef_2 + 6.0 * coef_3 * diff + 12.0 * coef_4 * diff2

                jac1 = gs.qd_float(1.0)
                jac2 = gs.qd_float(0.0)
                vel1 = dyn_state.dofs.vel[i_d1, i_b]
                vel2 = gs.qd_float(0.0)
                jac_qvel = jac1 * vel1
                invweight = dyn_info.dofs.invweight[I_d1]
                if i_j2 >= 0:
                    I_d2 = [i_d2, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d2
                    jac2 = -deriv
                    vel2 = dyn_state.dofs.vel[i_d2, i_b]
                    jac_qvel = jac_qvel + jac2 * vel2
                    invweight = invweight + dyn_info.dofs.invweight[I_d2]

                sol_params = dyn_info.equalities.sol_params[i_eq, i_b]
                imp, damping, stiffness, d_imp_d_imp_x = gu.imp_aref_grad(sol_params, pos)
                width = sol_params[4]

                diag_raw = invweight * (1.0 - imp) / imp
                diag = qd.max(diag_raw, EPS)

                # ---- Upstream grads ----
                g_aref = constraint_state.dL_daref[i_row, i_b]
                g_efc_D = constraint_state.dL_defc_D[i_row, i_b]
                # jac[dof1] = 1.0 (constant) => no chain through dL_djac[i_row, i_d1].
                g_jac2 = gs.qd_float(0.0)
                if i_j2 >= 0:
                    g_jac2 = constraint_state.dL_djac[i_row, i_d2, i_b]

                # ---- Partials ----
                # aref = -damping * jac_qvel - stiffness * imp * pos
                d_aref_d_jac_qvel = -damping
                d_aref_d_pos_direct = -stiffness * imp
                d_aref_d_imp = -stiffness * pos

                # diag = max(diag_raw, EPS); efc_D = 1/diag
                d_diag_d_imp = gs.qd_float(0.0)
                if diag_raw > EPS:
                    d_diag_d_imp = -invweight / (imp * imp)
                d_efc_D_d_imp = -d_diag_d_imp / (diag * diag)

                # imp_x = |pos|/width  =>  d_imp_x/d_pos = sign(pos) / width
                sign_pos = gs.qd_float(1.0)
                if pos < 0.0:
                    sign_pos = gs.qd_float(-1.0)
                d_imp_d_pos = d_imp_d_imp_x * sign_pos / width

                # ---- Combine ----
                dL_d_imp = g_aref * d_aref_d_imp + g_efc_D * d_efc_D_d_imp
                dL_d_jac_qvel = g_aref * d_aref_d_jac_qvel
                dL_d_pos = g_aref * d_aref_d_pos_direct + dL_d_imp * d_imp_d_pos
                # deriv enters via (jac_qvel through jac2 = -deriv) and (jac[dof2] = -deriv).
                dL_d_deriv = dL_d_jac_qvel * (-vel2) + g_jac2 * (-1.0)

                # ---- Propagate ----
                dyn_state.dofs.vel.grad[i_d1, i_b] += dL_d_jac_qvel * jac1
                # qpos1 enters only via pos (d_pos/d_pos1 = 1).
                rigid_info.qpos.grad[i_q1, i_b] += dL_d_pos
                if i_j2 >= 0:
                    dyn_state.dofs.vel.grad[i_d2, i_b] += dL_d_jac_qvel * jac2
                    # qpos2 enters via pos (d_pos/d_pos2 = -deriv) and deriv (d_deriv/d_diff).
                    rigid_info.qpos.grad[i_q2, i_b] += dL_d_pos * (-deriv) + dL_d_deriv * d_deriv_d_diff
            elif dyn_info.equalities.eq_type[i_eq, i_b] == gs.EQUALITY_TYPE.CONNECT:
                # ----------------------------------------------------------
                # CONNECT: 3 rows pin global_anchor1 == global_anchor2.
                #
                # Forward recap (per row, along axis i_axis in {0,1,2}):
                #   anchor1 = trans(dyn_state.links.pos[link1], dyn_state.links.quat[link1]) * eq_data[0:3]
                #   anchor2 = trans(dyn_state.links.pos[link2], dyn_state.links.quat[link2]) * eq_data[3:6]
                #   For each link in (link1, link2) chain, for each dof on that link:
                #       offset = anchor - root_COM[i_l]
                #       vel_motion = cdof_vel - offset x cdof_ang
                #       jac_axis = sign * vel_motion[i_axis]   (sign = +1 for link1, -1 for link2)
                #       jac[i_row, i_d] += jac_axis
                #       jac_qvel       += jac_axis * vel[i_d]
                #   pos_diff   = anchor1 - anchor2
                #   penetration = ||pos_diff||
                #   imp, aref = imp_aref(sol_params, -penetration, jac_qvel, pos_diff[i_axis])
                #       aref = -damping * jac_qvel - stiffness * imp * pos_diff[i_axis]
                #   stored aref[i_row] = aref - jdotv[i_axis], jdotv = jdotv1 - jdotv2 (func_equality_jdotv)
                #   diag = max(invweight * (1 - imp) / imp, EPS); efc_D = 1/diag
                # ----------------------------------------------------------
                i_l1 = dyn_info.equalities.eq_obj1id[i_eq, i_b]
                i_l2 = dyn_info.equalities.eq_obj2id[i_eq, i_b]
                I_l1 = [i_l1, i_b] if qd.static(rigid_config.batch_links_info) else i_l1
                I_l2 = [i_l2, i_b] if qd.static(rigid_config.batch_links_info) else i_l2

                anchor1_local = gs.qd_vec3(
                    dyn_info.equalities.eq_data[i_eq, i_b][0],
                    dyn_info.equalities.eq_data[i_eq, i_b][1],
                    dyn_info.equalities.eq_data[i_eq, i_b][2],
                )
                anchor2_local = gs.qd_vec3(
                    dyn_info.equalities.eq_data[i_eq, i_b][3],
                    dyn_info.equalities.eq_data[i_eq, i_b][4],
                    dyn_info.equalities.eq_data[i_eq, i_b][5],
                )

                quat1 = dyn_state.links.quat[i_l1, i_b]
                quat2 = dyn_state.links.quat[i_l2, i_b]
                trans1 = dyn_state.links.pos[i_l1, i_b]
                trans2 = dyn_state.links.pos[i_l2, i_b]
                anchor1 = gu.qd_transform_by_trans_quat(pos=anchor1_local, trans=trans1, quat=quat1)
                anchor2 = gu.qd_transform_by_trans_quat(pos=anchor2_local, trans=trans2, quat=quat2)
                pos_diff = anchor1 - anchor2
                penetration = pos_diff.norm()

                invweight = dyn_info.links.invweight[I_l1][0] + dyn_info.links.invweight[I_l2][0]

                sol_params = dyn_info.equalities.sol_params[i_eq, i_b]
                imp, damping, stiffness, d_imp_d_imp_x = gu.imp_aref_grad(sol_params, -penetration)
                width = sol_params[4]

                diag_raw = invweight * (1.0 - imp) / imp
                diag = qd.max(diag_raw, EPS)

                # All 3 rows share imp / penetration / pos_diff. Per-row partials
                # only differ in which axis pos_diff[i_axis] is used as ref_arg.
                d_diag_d_imp = gs.qd_float(0.0)
                if diag_raw > EPS:
                    d_diag_d_imp = -invweight / (imp * imp)
                d_efc_D_d_imp = -d_diag_d_imp / (diag * diag)

                # Accumulate dL/d_ga over the 3 rows so we propagate to
                # dyn_state.links.{pos,quat} only once per anchor.
                g_anchor1 = gs.qd_vec3(0.0, 0.0, 0.0)
                g_anchor2 = gs.qd_vec3(0.0, 0.0, 0.0)
                # The stored rows are aref - jdotv[i_axis] (see func_add_link_equality in solver.py); collect the bias
                # gradient per row and reverse it through both chains after the row loop.
                g_jdotv = gs.qd_vec3(0.0, 0.0, 0.0)

                for i_axis in range(3):
                    i_row = i_row_next
                    i_row_next = i_row_next + 1

                    g_aref = constraint_state.dL_daref[i_row, i_b]
                    g_efc_D = constraint_state.dL_defc_D[i_row, i_b]

                    d_aref_d_jac_qvel = -damping
                    d_aref_d_pos_diff_axis_direct = -stiffness * imp
                    d_aref_d_imp = -stiffness * pos_diff[i_axis]
                    g_jdotv[i_axis] = -g_aref

                    dL_d_imp = g_aref * d_aref_d_imp + g_efc_D * d_efc_D_d_imp
                    dL_d_jac_qvel = g_aref * d_aref_d_jac_qvel

                    # d(jac_qvel)/d(vel[i_d]) over the forward-recorded dof support (see the contact reverse
                    # above for why the chain walk cannot accumulate this).
                    for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                        i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                        dyn_state.dofs.vel.grad[i_d, i_b] += dL_d_jac_qvel * constraint_state.jac[i_row, i_d, i_b]

                    # dL/d_pos_diff: (a) direct term along i_axis, (b) via penetration / imp.
                    g_pos_diff = gs.qd_vec3(0.0, 0.0, 0.0)
                    g_pos_diff[i_axis] = g_aref * d_aref_d_pos_diff_axis_direct
                    if penetration > EPS:
                        coef_pen = dL_d_imp * d_imp_d_imp_x / (width * penetration)
                        for j in qd.static(range(3)):
                            g_pos_diff[j] = g_pos_diff[j] + coef_pen * pos_diff[j]

                    # Walk both chains, accumulating cdof / vel / root_COM grads
                    # and the anchor portion that flows back through offset.
                    g_anchor1_row = gs.qd_vec3(0.0, 0.0, 0.0)
                    g_anchor2_row = gs.qd_vec3(0.0, 0.0, 0.0)
                    for i_side in range(2):
                        sign = gs.qd_float(1.0)
                        i_l = i_l1
                        anchor_pos = anchor1
                        if i_side == 1:
                            sign = gs.qd_float(-1.0)
                            i_l = i_l2
                            anchor_pos = anchor2

                        while i_l > -1:
                            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                            for i_d_ in range(dyn_info.links.n_dofs[I_l]):
                                i_d = dyn_info.links.dof_end[I_l] - 1 - i_d_

                                cdof_ang = dyn_state.dofs.cdof_ang[i_d, i_b]
                                offset = anchor_pos - dyn_state.links.root_COM[i_l, i_b]

                                # jac_axis = sign * vel_motion[i_axis]
                                # upstream: dL_djac[i_row, i_d] + dL_d_jac_qvel * vel[i_d]
                                g_jac_axis = (
                                    constraint_state.dL_djac[i_row, i_d, i_b]
                                    + dL_d_jac_qvel * dyn_state.dofs.vel[i_d, i_b]
                                )

                                # dL/d_vel_motion (only component i_axis)
                                g_vel_motion = gs.qd_vec3(0.0, 0.0, 0.0)
                                g_vel_motion[i_axis] = g_jac_axis * sign

                                # vel_motion = cdof_vel - offset x cdof_ang
                                dyn_state.dofs.cdof_vel.grad[i_d, i_b] += g_vel_motion
                                dyn_state.dofs.cdof_ang.grad[i_d, i_b] += offset.cross(g_vel_motion)
                                g_offset = -cdof_ang.cross(g_vel_motion)
                                # offset = anchor_pos - root_COM[i_l]
                                if i_side == 0:
                                    g_anchor1_row = g_anchor1_row + g_offset
                                else:
                                    g_anchor2_row = g_anchor2_row + g_offset
                                dyn_state.links.root_COM.grad[i_l, i_b] += -g_offset

                            i_l = dyn_info.links.parent_idx[I_l]

                    # pos_diff = anchor1 - anchor2 => g_anchor1 += g_pos_diff, g_anchor2 += -g_pos_diff.
                    g_anchor1 = g_anchor1 + g_pos_diff + g_anchor1_row
                    g_anchor2 = g_anchor2 - g_pos_diff + g_anchor2_row

                # Reverse the velocity-product bias jdotv = jdotv1 - jdotv2 through both chains
                g_anchor1 += func_equality_jdotv_bw(i_b, i_l1, anchor1, g_jdotv, dyn_state, dyn_info, rigid_config)
                g_anchor2 += func_equality_jdotv_bw(i_b, i_l2, anchor2, -g_jdotv, dyn_state, dyn_info, rigid_config)

                # Propagate accumulated g_anchor grads back to dyn_state.links.{pos, quat}.
                # ga = trans + R(quat) * anchor_local; anchor_local is model param.
                g_quat1 = gu.qd_transform_by_quat_grad_quat(anchor1_local, quat1, g_anchor1)
                g_quat2 = gu.qd_transform_by_quat_grad_quat(anchor2_local, quat2, g_anchor2)
                dyn_state.links.pos.grad[i_l1, i_b] += g_anchor1
                dyn_state.links.pos.grad[i_l2, i_b] += g_anchor2
                dyn_state.links.quat.grad[i_l1, i_b] += g_quat1
                dyn_state.links.quat.grad[i_l2, i_b] += g_quat2
            else:
                # ----------------------------------------------------------
                # WELD: 6 rows - 3 position + 3 orientation, all sharing
                # a single combined pos_imp = ||all_error|| (6D).
                #
                # Forward recap:
                #   anchor1 = trans(dyn_state.links.pos[link1], dyn_state.links.quat[link1]) * eq_data[3:6]
                #   anchor2 = trans(dyn_state.links.pos[link2], dyn_state.links.quat[link2]) * eq_data[0:3]
                #   pos_error = anchor1 - anchor2
                #   inv_quat2 = inv_quat(dyn_state.links.quat[link2])
                #   quat_ref = quat_mul(dyn_state.links.quat[link1], relpose)
                #   error_quat = quat_mul(inv_quat2, quat_ref)
                #   rot_error  = error_quat.xyz * torquescale
                #   all_error  = (pos_error, rot_error);  pos_imp = ||all_error||
                #
                # Position rows (i_axis = 0..2): same chain structure as CONNECT
                # with invweight[0]; ref_arg = pos_error[i_axis].
                # Orientation rows (i_axis = 0..2): jac_phase1 = sign * cdof_ang[i_d]
                # then quat post-process
                #   quat2_d = qd_quat_mul_axis(inv_quat2, jac_phase1[i_d])
                #   quat3_d = qd_quat_mul(quat2_d, quat_ref)
                #   jac[i_row+3+i_axis, i_d] = 0.5 * torquescale * quat3_d[i_axis+1]
                # ----------------------------------------------------------
                i_l1 = dyn_info.equalities.eq_obj1id[i_eq, i_b]
                i_l2 = dyn_info.equalities.eq_obj2id[i_eq, i_b]
                I_l1 = [i_l1, i_b] if qd.static(rigid_config.batch_links_info) else i_l1
                I_l2 = [i_l2, i_b] if qd.static(rigid_config.batch_links_info) else i_l2

                # WELD eq_data layout (per forward comment):
                # [0:3] anchor2 (local), [3:6] anchor1 (local), [6:10] relpose, [10] torquescale
                anchor1_local = gs.qd_vec3(
                    dyn_info.equalities.eq_data[i_eq, i_b][3],
                    dyn_info.equalities.eq_data[i_eq, i_b][4],
                    dyn_info.equalities.eq_data[i_eq, i_b][5],
                )
                anchor2_local = gs.qd_vec3(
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
                anchor1 = gu.qd_transform_by_trans_quat(pos=anchor1_local, trans=trans1, quat=quat1)
                anchor2 = gu.qd_transform_by_trans_quat(pos=anchor2_local, trans=trans2, quat=quat2)
                pos_error = anchor1 - anchor2

                inv_quat2 = gu.qd_inv_quat(quat2)
                quat_ref = gu.qd_quat_mul(quat1, relpose)
                error_quat = gu.qd_quat_mul(inv_quat2, quat_ref)
                rot_error = gs.qd_vec3(error_quat[1], error_quat[2], error_quat[3]) * torquescale

                # all_error = (pos_error, rot_error) ; pos_imp = ||all_error||
                pos_imp = qd.sqrt(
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
                imp, damping, stiffness, d_imp_d_imp_x = gu.imp_aref_grad(sol_params, -pos_imp)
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
                g_anchor1 = gs.qd_vec3(0.0, 0.0, 0.0)
                g_anchor2 = gs.qd_vec3(0.0, 0.0, 0.0)
                g_rot_error = gs.qd_vec3(0.0, 0.0, 0.0)
                dL_d_imp_total = gs.qd_float(0.0)
                # Per-row jac_qvel grad (for the orientation chain walk below).
                dL_d_jac_qvel_orient = gs.qd_vec3(0.0, 0.0, 0.0)
                # The stored position rows are aref - jdotv[i_axis] and the rotation rows carry the rotational bias
                # 0.5 * (t1 + t2 + t3)[i_axis + 1] * torquescale (see func_add_link_equality in solver.py); collect both
                # bias gradients per row and reverse them after the row loops.
                g_jdotv = gs.qd_vec3(0.0, 0.0, 0.0)
                g_bias_quat = qd.Vector([0.0, 0.0, 0.0, 0.0], dt=gs.qd_float)

                # ---- Position rows (3) -- mirrors CONNECT structure ----
                i_row_rotation_start = i_row_next + 3  # rotation rows start here
                for i_axis in range(3):
                    i_row = i_row_next
                    i_row_next = i_row_next + 1

                    g_aref = constraint_state.dL_daref[i_row, i_b]
                    g_efc_D = constraint_state.dL_defc_D[i_row, i_b]

                    d_aref_d_jac_qvel = -damping
                    d_aref_d_ref_direct = -stiffness * imp
                    d_aref_d_imp = -stiffness * pos_error[i_axis]
                    g_jdotv[i_axis] = -g_aref

                    dL_d_imp_total = dL_d_imp_total + g_aref * d_aref_d_imp + g_efc_D * d_efc_D_d_imp_pos
                    dL_d_jac_qvel = g_aref * d_aref_d_jac_qvel
                    # Direct ref-axis contribution (pos_error[i_axis]):
                    g_pos_error_direct = g_aref * d_aref_d_ref_direct

                    # d(jac_qvel)/d(vel[i_d]) over the forward-recorded dof support (see the contact reverse
                    # above for why the chain walk cannot accumulate this).
                    for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                        i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                        dyn_state.dofs.vel.grad[i_d, i_b] += dL_d_jac_qvel * constraint_state.jac[i_row, i_d, i_b]

                    # Chain walk (same shape as CONNECT pos chain):
                    g_anchor1_row = gs.qd_vec3(0.0, 0.0, 0.0)
                    g_anchor2_row = gs.qd_vec3(0.0, 0.0, 0.0)
                    for i_side in range(2):
                        sign = gs.qd_float(1.0)
                        i_l = i_l1
                        anchor_pos = anchor1
                        if i_side == 1:
                            sign = gs.qd_float(-1.0)
                            i_l = i_l2
                            anchor_pos = anchor2

                        while i_l > -1:
                            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                            for i_d_ in range(dyn_info.links.n_dofs[I_l]):
                                i_d = dyn_info.links.dof_end[I_l] - 1 - i_d_

                                cdof_ang = dyn_state.dofs.cdof_ang[i_d, i_b]
                                offset = anchor_pos - dyn_state.links.root_COM[i_l, i_b]

                                g_jac_axis = (
                                    constraint_state.dL_djac[i_row, i_d, i_b]
                                    + dL_d_jac_qvel * dyn_state.dofs.vel[i_d, i_b]
                                )

                                g_vel_motion = gs.qd_vec3(0.0, 0.0, 0.0)
                                g_vel_motion[i_axis] = g_jac_axis * sign

                                dyn_state.dofs.cdof_vel.grad[i_d, i_b] += g_vel_motion
                                dyn_state.dofs.cdof_ang.grad[i_d, i_b] += offset.cross(g_vel_motion)
                                g_offset = -cdof_ang.cross(g_vel_motion)
                                if i_side == 0:
                                    g_anchor1_row = g_anchor1_row + g_offset
                                else:
                                    g_anchor2_row = g_anchor2_row + g_offset
                                dyn_state.links.root_COM.grad[i_l, i_b] += -g_offset

                            i_l = dyn_info.links.parent_idx[I_l]

                    # pos_error = anchor1 - anchor2 => direct g splits to g_anchor1, g_anchor2 oppositely.
                    g_anchor1[i_axis] = g_anchor1[i_axis] + g_pos_error_direct
                    g_anchor2[i_axis] = g_anchor2[i_axis] - g_pos_error_direct
                    g_anchor1 = g_anchor1 + g_anchor1_row
                    g_anchor2 = g_anchor2 + g_anchor2_row

                # Reverse the velocity-product bias jdotv = jdotv1 - jdotv2 through both chains
                g_anchor1 += func_equality_jdotv_bw(i_b, i_l1, anchor1, g_jdotv, dyn_state, dyn_info, rigid_config)
                g_anchor2 += func_equality_jdotv_bw(i_b, i_l2, anchor2, -g_jdotv, dyn_state, dyn_info, rigid_config)

                # ---- Orientation rows (3) ----
                # Direct contributions: rot_error[i_axis] via ref, dL_d_imp via imp.
                for i_axis in range(3):
                    i_row = i_row_next
                    i_row_next = i_row_next + 1
                    g_aref = constraint_state.dL_daref[i_row, i_b]
                    g_efc_D = constraint_state.dL_defc_D[i_row, i_b]

                    d_aref_d_jac_qvel = -damping
                    d_aref_d_ref_direct = -stiffness * imp
                    d_aref_d_imp = -stiffness * rot_error[i_axis]
                    # Rotational bias: stored aref = aref - 0.5 * (t1 + t2 + t3)[i_axis + 1] * torquescale, the same
                    # upstream gradient reaching each of t1 / t2 / t3.
                    g_bias_quat[i_axis + 1] = -0.5 * torquescale * g_aref

                    dL_d_imp_total = dL_d_imp_total + g_aref * d_aref_d_imp + g_efc_D * d_efc_D_d_imp_rot
                    dL_d_jac_qvel_orient[i_axis] = g_aref * d_aref_d_jac_qvel
                    g_rot_error[i_axis] = g_rot_error[i_axis] + g_aref * d_aref_d_ref_direct

                    # d(jac_qvel)/d(vel[i_d]) over the forward-recorded dof support (see the contact reverse
                    # above for why the chain walk cannot accumulate this).
                    for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                        i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                        dyn_state.dofs.vel.grad[i_d, i_b] += (
                            dL_d_jac_qvel_orient[i_axis] * constraint_state.jac[i_row, i_d, i_b]
                        )

                # Orientation chain walk: per i_d on chain, build g_quat3_d from
                # the 3 orient rows, then back-prop through quat_mul/quat_mul_axis.
                g_inv_quat2 = qd.Vector([0.0, 0.0, 0.0, 0.0], dt=gs.qd_float)
                g_quat_ref = qd.Vector([0.0, 0.0, 0.0, 0.0], dt=gs.qd_float)
                for i_side in range(2):
                    sign_chain = gs.qd_float(1.0)
                    i_l = i_l1
                    if i_side == 1:
                        sign_chain = gs.qd_float(-1.0)
                        i_l = i_l2

                    while i_l > -1:
                        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                        for i_d_ in range(dyn_info.links.n_dofs[I_l]):
                            i_d = dyn_info.links.dof_end[I_l] - 1 - i_d_

                            # Build g_quat3_d (only xyz components feed jac).
                            g_quat3_d = qd.Vector([0.0, 0.0, 0.0, 0.0], dt=gs.qd_float)
                            for i_row_ in qd.static(range(3)):
                                i_row = i_row_rotation_start + i_row_
                                g_jac = (
                                    constraint_state.dL_djac[i_row, i_d, i_b]
                                    + dL_d_jac_qvel_orient[i_row_] * dyn_state.dofs.vel[i_d, i_b]
                                )
                                # jac[i_row, i_d] = 0.5 * torquescale * quat3_d[i_row_+1]
                                g_quat3_d[i_row_ + 1] = g_quat3_d[i_row_ + 1] + g_jac * 0.5 * torquescale

                            # Replay quat3_d, quat2_d, jac_diff_r_d
                            cdof_ang = dyn_state.dofs.cdof_ang[i_d, i_b]
                            jac_diff_r_d = sign_chain * cdof_ang
                            quat2_d = gu.qd_quat_mul_axis(inv_quat2, jac_diff_r_d)

                            # quat3_d = quat_mul(quat2_d, quat_ref)
                            g_quat2_d = gu.qd_quat_mul_grad_lhs(quat2_d, quat_ref, g_quat3_d)
                            g_quat_ref_contrib = gu.qd_quat_mul_grad_rhs(quat2_d, quat_ref, g_quat3_d)
                            g_quat_ref = g_quat_ref + g_quat_ref_contrib

                            # quat2_d = quat_mul_axis(inv_quat2, jac_diff_r_d)
                            #        = quat_mul(inv_quat2, [0, jac_diff_r_d])
                            quat_jac = qd.Vector(
                                [0.0, jac_diff_r_d[0], jac_diff_r_d[1], jac_diff_r_d[2]], dt=gs.qd_float
                            )
                            g_inv_quat2_contrib = gu.qd_quat_mul_grad_lhs(inv_quat2, quat_jac, g_quat2_d)
                            g_quat_jac = gu.qd_quat_mul_grad_rhs(inv_quat2, quat_jac, g_quat2_d)
                            g_inv_quat2 = g_inv_quat2 + g_inv_quat2_contrib
                            g_jac_diff_r_d = gs.qd_vec3(g_quat_jac[1], g_quat_jac[2], g_quat_jac[3])

                            # jac_diff_r_d = sign_chain  *  cdof_ang[i_d]
                            dyn_state.dofs.cdof_ang.grad[i_d, i_b] += sign_chain * g_jac_diff_r_d

                        i_l = dyn_info.links.parent_idx[I_l]

                # Via-penetration contribution (shared across all 6 rows).
                if pos_imp > EPS:
                    coef_pen = dL_d_imp_total * d_imp_d_imp_x / (width * pos_imp)
                    # pos_error part
                    for j in qd.static(range(3)):
                        g_pos_error_via_pen = coef_pen * pos_error[j]
                        g_anchor1[j] = g_anchor1[j] + g_pos_error_via_pen
                        g_anchor2[j] = g_anchor2[j] - g_pos_error_via_pen
                    # rot_error part
                    g_rot_error = g_rot_error + coef_pen * rot_error

                # rot_error = error_quat.xyz  *  torquescale
                # => g_error_quat = (0, g_rot_error * torquescale)
                g_error_quat = qd.Vector(
                    [0.0, g_rot_error[0] * torquescale, g_rot_error[1] * torquescale, g_rot_error[2] * torquescale],
                    dt=gs.qd_float,
                )
                g_inv_quat2_eq = gu.qd_quat_mul_grad_lhs(inv_quat2, quat_ref, g_error_quat)
                g_quat_ref_eq = gu.qd_quat_mul_grad_rhs(inv_quat2, quat_ref, g_error_quat)
                g_inv_quat2 = g_inv_quat2 + g_inv_quat2_eq
                g_quat_ref = g_quat_ref + g_quat_ref_eq

                # ---- Rotational bias t1 + t2 + t3 (see func_add_link_equality in solver.py) ----
                # Replay the bias intermediates from the same state the forward read.
                omega1 = dyn_state.links.cd_ang[i_l1, i_b]
                omega2 = dyn_state.links.cd_ang[i_l2, i_b]
                omega_rel = omega1 - omega2
                quat_omega1 = qd.Vector([0.0, omega1[0], omega1[1], omega1[2]], dt=gs.qd_float)
                quat_omega2 = qd.Vector([0.0, omega2[0], omega2[1], omega2[2]], dt=gs.qd_float)
                quat_omega_rel = qd.Vector([0.0, omega_rel[0], omega_rel[1], omega_rel[2]], dt=gs.qd_float)
                qdot1 = 0.5 * gu.qd_quat_mul(quat_omega1, quat1)
                qdot_ref = gu.qd_quat_mul(qdot1, relpose)
                qdot2 = 0.5 * gu.qd_quat_mul(quat_omega2, quat2)
                inv_qdot2 = gu.qd_inv_quat(qdot2)
                prod1 = gu.qd_quat_mul_axis(inv_qdot2, omega_rel)
                prod3 = gu.qd_quat_mul_axis(inv_quat2, omega_rel)

                g_omega1 = gs.qd_vec3(0.0, 0.0, 0.0)
                g_omega2 = gs.qd_vec3(0.0, 0.0, 0.0)
                g_omega_rel = gs.qd_vec3(0.0, 0.0, 0.0)

                # t2 = quat_mul(quat_mul_axis(inv_quat2, cddb_ang), quat_ref), with cddb_ang = cddb1_ang - cddb2_ang the
                # difference of the chains' angular Jdot @ qvel and quat_mul_axis(u, a) = quat_mul(u, [0, a]).
                _jdotv1, cddb1_ang = solver.func_equality_jdotv(i_b, i_l1, anchor1, dyn_state, dyn_info, rigid_config)
                _jdotv2, cddb2_ang = solver.func_equality_jdotv(i_b, i_l2, anchor2, dyn_state, dyn_info, rigid_config)
                cddb_ang = cddb1_ang - cddb2_ang
                quat_cddb_ang = qd.Vector([0.0, cddb_ang[0], cddb_ang[1], cddb_ang[2]], dt=gs.qd_float)
                prod2 = gu.qd_quat_mul_axis(inv_quat2, cddb_ang)
                g_prod2 = gu.qd_quat_mul_grad_lhs(prod2, quat_ref, g_bias_quat)
                g_quat_ref = g_quat_ref + gu.qd_quat_mul_grad_rhs(prod2, quat_ref, g_bias_quat)
                g_inv_quat2 = g_inv_quat2 + gu.qd_quat_mul_grad_lhs(inv_quat2, quat_cddb_ang, g_prod2)
                g_quat_cddb_ang = gu.qd_quat_mul_grad_rhs(inv_quat2, quat_cddb_ang, g_prod2)
                g_cddb_ang = gs.qd_vec3(g_quat_cddb_ang[1], g_quat_cddb_ang[2], g_quat_cddb_ang[3])
                func_cddb_ang_bw(i_b, i_l1, g_cddb_ang, dyn_state, dyn_info, rigid_config)
                func_cddb_ang_bw(i_b, i_l2, -g_cddb_ang, dyn_state, dyn_info, rigid_config)

                # t3 = quat_mul(quat_mul_axis(inv_quat2, omega_rel), qdot_ref)
                g_prod3 = gu.qd_quat_mul_grad_lhs(prod3, qdot_ref, g_bias_quat)
                g_qdot_ref = gu.qd_quat_mul_grad_rhs(prod3, qdot_ref, g_bias_quat)
                g_inv_quat2 = g_inv_quat2 + gu.qd_quat_mul_grad_lhs(inv_quat2, quat_omega_rel, g_prod3)
                g_quat_omega_rel3 = gu.qd_quat_mul_grad_rhs(inv_quat2, quat_omega_rel, g_prod3)
                for j in qd.static(range(3)):
                    g_omega_rel[j] = g_omega_rel[j] + g_quat_omega_rel3[j + 1]
                # qdot_ref = quat_mul(qdot1, relpose); relpose is a model param
                g_qdot1 = gu.qd_quat_mul_grad_lhs(qdot1, relpose, g_qdot_ref)
                # qdot1 = 0.5 * quat_mul([0, omega1], quat1)
                g_quat_omega1 = gu.qd_quat_mul_grad_lhs(quat_omega1, quat1, 0.5 * g_qdot1)
                g_quat1_bias = gu.qd_quat_mul_grad_rhs(quat_omega1, quat1, 0.5 * g_qdot1)
                for j in qd.static(range(3)):
                    g_omega1[j] = g_omega1[j] + g_quat_omega1[j + 1]

                # t1 = quat_mul(quat_mul_axis(inv_quat(qdot2), omega_rel), quat_ref)
                g_prod1 = gu.qd_quat_mul_grad_lhs(prod1, quat_ref, g_bias_quat)
                g_quat_ref = g_quat_ref + gu.qd_quat_mul_grad_rhs(prod1, quat_ref, g_bias_quat)
                g_inv_qdot2 = gu.qd_quat_mul_grad_lhs(inv_qdot2, quat_omega_rel, g_prod1)
                g_quat_omega_rel1 = gu.qd_quat_mul_grad_rhs(inv_qdot2, quat_omega_rel, g_prod1)
                for j in qd.static(range(3)):
                    g_omega_rel[j] = g_omega_rel[j] + g_quat_omega_rel1[j + 1]
                # inv_quat flips the xyz signs of the incoming gradient
                g_qdot2 = qd.Vector([g_inv_qdot2[0], -g_inv_qdot2[1], -g_inv_qdot2[2], -g_inv_qdot2[3]], dt=gs.qd_float)
                # qdot2 = 0.5 * quat_mul([0, omega2], quat2)
                g_quat_omega2 = gu.qd_quat_mul_grad_lhs(quat_omega2, quat2, 0.5 * g_qdot2)
                g_quat2_bias = gu.qd_quat_mul_grad_rhs(quat_omega2, quat2, 0.5 * g_qdot2)
                for j in qd.static(range(3)):
                    g_omega2[j] = g_omega2[j] + g_quat_omega2[j + 1]

                # omega_rel = omega1 - omega2; omega_c = links.cd_ang[link_c]
                g_omega1 = g_omega1 + g_omega_rel
                g_omega2 = g_omega2 - g_omega_rel
                dyn_state.links.cd_ang.grad[i_l1, i_b] += g_omega1
                dyn_state.links.cd_ang.grad[i_l2, i_b] += g_omega2

                # inv_quat2 = inv_quat(quat2): (w, x, y, z) -> (w, -x, -y, -z)
                # => g_quat2 += (g_inv_quat2[0], -g_inv_quat2[1], -g_inv_quat2[2], -g_inv_quat2[3])
                g_quat2_from_inv = qd.Vector(
                    [g_inv_quat2[0], -g_inv_quat2[1], -g_inv_quat2[2], -g_inv_quat2[3]], dt=gs.qd_float
                )

                # quat_ref = quat_mul(quat1, relpose); relpose const => drop g_v.
                g_quat1_from_ref = gu.qd_quat_mul_grad_lhs(quat1, relpose, g_quat_ref)

                # Anchor chain anchor1, anchor2 -> dyn_state.links.{pos, quat}.
                g_quat1_anchor = gu.qd_transform_by_quat_grad_quat(anchor1_local, quat1, g_anchor1)
                g_quat2_anchor = gu.qd_transform_by_quat_grad_quat(anchor2_local, quat2, g_anchor2)

                dyn_state.links.pos.grad[i_l1, i_b] += g_anchor1
                dyn_state.links.pos.grad[i_l2, i_b] += g_anchor2
                dyn_state.links.quat.grad[i_l1, i_b] += g_quat1_anchor + g_quat1_from_ref + g_quat1_bias
                dyn_state.links.quat.grad[i_l2, i_b] += g_quat2_anchor + g_quat2_from_inv + g_quat2_bias
