"""Per-island Newton / CG iteration of the rigid constraint solver, every island of an env advancing in lockstep.

The island partition (see island.py) makes the mass matrix, the Jacobian and hence the cost block-diagonal, so each
island owns a line search, a convergence test and a search direction of its own, measured against the trace of its own
mass block (IslandState.inertia in constraint/data.py), and a converged island stands still while the others iterate.
The monolith arm (one thread per env) takes the islands one after the other, each search sweeping its own dofs and rows
through the island-ordered dof_id / row_id lists with its state in registers. The decomposed arm runs all the
islands of a group of _K in lockstep with the lanes of the env's block, sweeping the group's range of those lists in
chunks of _K items and reducing each chunk by island with a segmented subgroup sum whose segment tail is the single
writer of its island's slot, so the accumulation order is that of the chunks whatever the lanes do. A range of either
list holding consecutive indices (every island of a single-island env, a group of whole trees in tree order) is swept by
offset without reading the list, see func_list_range_start in abd/misc.py.

The line search of one island is MuJoCo's bracketing line search (a Newton walk along the search direction until the
directional derivative changes sign, then a three-candidate refinement between the bracket points), written as a state
machine (phase, literal in the code): 0 evaluates the first trial step, 1 walks the bracket one Newton step at a time, 2
refines with three candidates at once, 3 is done, -1 marks an island that stands still this iteration (converged or
asleep), its statistics of the iteration that converged it left untouched. A round evaluates the pending candidates and
advances the island by one transition, until it is done. The scalar functions below are shared by both arms.
"""

import quadrants as qd

import genesis as gs
import genesis.utils.simt as su
from genesis.engine.solvers.rigid.abd.misc import func_list_item, func_list_range_start
from genesis.engine.solvers.rigid.data import DynState, RigidInfo

from . import solver as constraint_solver
from .data import ConstraintState

# ======================================================================================================================
# ================================================== Island item lists ================================================
# ======================================================================================================================


@qd.func
def func_group_dof_range_start(
    i_b: int,
    tid: int,
    i_island_start: int,
    n_group: int,
    i_d_start: int,
    i_d_end: int,
    constraint_state: ConstraintState,
):
    """First dof of a group of _K islands whose dof lists, laid end to end, hold consecutive dofs, -1 otherwise.

    Every island of the group is in build order (dof_range_start) and the whole range consecutive, decided by all the
    lanes.
    """
    is_in_order = True
    if tid < n_group:
        is_in_order = constraint_state.island.dof_range_start[i_island_start + tid, i_b] >= 0
    i_d_range_start = -1
    if su.qd_block_all(is_in_order):
        i_d_range_start = func_list_range_start(constraint_state.island.dof_id, i_d_start, i_d_end, i_b)
    return i_d_range_start


# ======================================================================================================================
# ================================================== Per-item terms ===================================================
# ======================================================================================================================


@qd.func
def func_row_p0_terms(
    i_row: int,
    i_b: int,
    n_rows_equality: int,
    i_row_contact: int,
    i_row_cone_end: int,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    row_kind: qd.template(),
):
    """Linear and quadratic coefficients along the search direction, at alpha = 0, of one constraint row.

    An equality row, which never deactivates, counts apart. Every other row contributes its candidate terms at alpha = 0
    (see func_row_alpha_terms). row_kind names the row's class when the caller knows it (1 equality, 2 friction loss,
    3 elliptic cone head, 4 contact or limit), 0 when the row's class is tested at runtime.

    Returns the vector [linear, quadratic] of an equality row followed by [linear, quadratic] of a row of any kind and
    the magnitude of the row's linear coefficient, then the next regime change of the row beyond alpha = 0 (see
    func_row_alpha_terms).
    """
    terms = qd.Vector.zero(gs.qd_float, 5)
    kink_0 = gs.qd_float(qd.math.inf)
    if qd.static(row_kind in (0, 1)):
        is_equality_row = True
        if qd.static(row_kind == 0):
            is_equality_row = i_row < n_rows_equality
        if is_equality_row:
            Jaref_c = constraint_state.Jaref[i_row, i_b]
            jv_c = constraint_state.jv[i_row, i_b]
            D = constraint_state.efc_D[i_row, i_b]
            terms[0] = D * (jv_c * Jaref_c)
            terms[1] = D * (0.5 * jv_c * jv_c)
            terms[2] = terms[0]
            terms[3] = terms[1]
    if qd.static(row_kind != 1):
        terms_alpha, kinks_alpha = func_row_alpha_terms(
            i_row,
            i_b,
            1,
            n_rows_equality,
            i_row_contact,
            i_row_cone_end,
            qd.Vector.zero(gs.qd_float, 3),
            constraint_state,
            rigid_config,
            row_kind,
        )
        terms[2] = terms[2] + terms_alpha[1]
        terms[3] = terms[3] + terms_alpha[2]
        kink_0 = kinks_alpha[0]
    if qd.static(rigid_config.enable_signorini_contact):
        terms[4] = qd.abs(terms[2])
    return terms, kink_0


@qd.func
def func_row_alpha_terms(
    i_row: int,
    i_b: int,
    n_alphas: int,
    n_rows_equality: int,
    i_row_contact: int,
    i_row_cone_end: int,
    alphas: qd.types.vector(3),
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    row_kind: qd.template(),
):
    """The (const, linear, quad) coefficient triple of one constraint row at each pending candidate step.

    The triples are taken at the first n_alphas candidates of alphas, in the shifted convention cost(alpha) - cost(0)
    (see ls_improvement in IslandState, constraint/data.py): an equality row contributes nothing (its terms sit in the
    initialization sums), an elliptic cone contributes through its head row only. row_kind names the row's class when
    the caller knows it (2 friction loss, 3 elliptic cone head, 4 contact or limit), 0 when the row's class is tested
    at runtime.

    Returns the triples as one vector, candidate k at [3 * k, 3 * k + 3), zero past n_alphas, and the next regime change
    of the row beyond each candidate (see func_cone_head_kinks), infinite for every row that is no elliptic cone head
    under 'signorini', whose cost alone has kinks.
    """
    terms = qd.Vector.zero(gs.qd_float, 9)
    kinks = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
    if qd.static(row_kind in (0, 2)):
        is_friction_row = True
        if qd.static(row_kind == 0):
            is_friction_row = n_rows_equality <= i_row and i_row < i_row_contact
        if is_friction_row:
            Jaref_c = constraint_state.Jaref[i_row, i_b]
            jv_c = constraint_state.jv[i_row, i_b]
            D = constraint_state.efc_D[i_row, i_b]
            f = constraint_state.efc_frictionloss[i_row, i_b]
            r = constraint_state.diag[i_row, i_b]
            qf_0 = D * (0.5 * Jaref_c * Jaref_c)
            qf_1 = D * (jv_c * Jaref_c)
            qf_2 = D * (0.5 * jv_c * jv_c)
            rf = r * f
            ln0 = Jaref_c <= -rf
            lp0 = Jaref_c >= rf
            cost0 = qf_0
            if ln0 or lp0:
                cost0 = ln0 * f * (-0.5 * rf - Jaref_c) + lp0 * f * (-0.5 * rf + Jaref_c)
            for k in qd.static(range(3)):
                if k < n_alphas:
                    x = Jaref_c + alphas[k] * jv_c
                    ln = x <= -rf
                    lp = x >= rf
                    ak_qf_0, ak_qf_1, ak_qf_2 = qf_0, qf_1, qf_2
                    if ln or lp:
                        ak_qf_0 = ln * f * (-0.5 * rf - Jaref_c) + lp * f * (-0.5 * rf + Jaref_c)
                        ak_qf_1 = ln * (-f * jv_c) + lp * (f * jv_c)
                        ak_qf_2 = 0.0
                    terms[3 * k] = ak_qf_0 - cost0
                    terms[3 * k + 1] = ak_qf_1
                    terms[3 * k + 2] = ak_qf_2
    if qd.static(rigid_config.enable_elliptic_friction and row_kind in (0, 3)):
        rows_per_cone = qd.static(rigid_config.rows_per_contact)
        is_cone_head = True
        if qd.static(row_kind == 0):
            is_cone_head = (
                i_row_contact <= i_row and i_row < i_row_cone_end and (i_row - i_row_contact) % rows_per_cone == 0
            )
        if is_cone_head:
            rows_efc_D, rows_friction, contact_mu, rows_jaref, latch = constraint_solver._func_cone_head_load(
                i_row, i_b, constraint_state, rigid_config
            )
            rows_jv = qd.Vector.zero(gs.qd_float, rows_per_cone)
            for k in qd.static(range(rows_per_cone)):
                rows_jv[k] = constraint_state.jv[i_row + k, i_b]
            for k in qd.static(range(3)):
                if k < n_alphas:
                    alpha_k = alphas[k]
                    cost_diff_c, grad_c, hess_c = constraint_solver._func_cone_cost_diff_along_alpha(
                        rows_jaref, rows_jv, alpha_k, rows_efc_D, contact_mu, rows_friction, latch, rigid_config
                    )
                    terms[3 * k] = cost_diff_c - grad_c * alpha_k + 0.5 * hess_c * alpha_k * alpha_k
                    terms[3 * k + 1] = grad_c - hess_c * alpha_k
                    terms[3 * k + 2] = 0.5 * hess_c
            if qd.static(rigid_config.enable_signorini_contact):
                kinks = func_cone_head_kinks(
                    n_alphas, rows_jaref, rows_jv, rows_efc_D, rows_friction, latch, alphas, rigid_config
                )
    if qd.static(row_kind in (0, 4)):
        is_contact_row = True
        if qd.static(row_kind == 0):
            is_contact_row = i_row >= i_row_cone_end
        if is_contact_row:
            Jaref_c = constraint_state.Jaref[i_row, i_b]
            jv_c = constraint_state.jv[i_row, i_b]
            D = constraint_state.efc_D[i_row, i_b]
            qf_0 = D * (0.5 * Jaref_c * Jaref_c)
            qf_1 = D * (jv_c * Jaref_c)
            qf_2 = D * (0.5 * jv_c * jv_c)
            act0 = gs.qd_bool(Jaref_c < 0)
            for k in qd.static(range(3)):
                if k < n_alphas:
                    act = gs.qd_bool(Jaref_c + alphas[k] * jv_c < 0)
                    terms[3 * k] = qf_0 * act - qf_0 * act0
                    terms[3 * k + 1] = qf_1 * act
                    terms[3 * k + 2] = qf_2 * act
    return terms, kinks


@qd.func
def func_cone_head_kinks(
    n_alphas: int,
    rows_jaref,
    rows_jv,
    rows_efc_D,
    rows_friction,
    latch: float,
    alphas: qd.types.vector(3),
    rigid_config: qd.template(),
):
    """Smallest step beyond each of the first n_alphas candidate steps at which one elliptic contact changes regime
    under 'signorini'.

    A regime change is the normal row activating or releasing, or a friction block crossing the disc of radius set by
    latch, the latched normal force (see _func_disc_middle in solver.py). The cost along the direction is quadratic
    between such crossings and its curvature jumps across them, so a trial step past one lands on a piece whose Newton
    model has no bearing on the current one. Returns the three steps, infinite where no change lies ahead.
    """
    friction_blocks = qd.static(constraint_solver._friction_blocks(rigid_config))
    # The steps of every regime change along the direction: the root of the normal row, then the two roots of each
    # friction block, infinite where the row or block never crosses
    roots = qd.Vector([qd.math.inf] * qd.static(1 + 2 * len(friction_blocks)), dt=gs.qd_float)
    if qd.abs(rows_jv[0]) > 0.0:
        roots[0] = -rows_jaref[0] / rows_jv[0]
    for i_row_start, width in qd.static(friction_blocks):
        # D^2 T(alpha)^2 = radius^2 with T(alpha)^2 = a alpha^2 + 2 b alpha + c
        a = gs.qd_float(0.0)
        b = gs.qd_float(0.0)
        c = gs.qd_float(0.0)
        for k in qd.static(range(i_row_start, i_row_start + width)):
            a = a + rows_jv[k] ** 2
            b = b + rows_jaref[k] * rows_jv[k]
            c = c + rows_jaref[k] ** 2
        c = c - (rows_friction[i_row_start] * latch / rows_efc_D[i_row_start]) ** 2
        discriminant = b * b - a * c
        if a > 0.0 and discriminant >= 0.0:
            # Roots as q / a and c / q with q = -(b + sign(b) sqrt(disc)): a tangential direction so small that a
            # vanishes to rounding keeps its crossing near -c / (2 b) as the second root instead of losing both
            q = -(b + qd.sqrt(discriminant)) if b >= 0.0 else -(b - qd.sqrt(discriminant))
            if qd.abs(q) > 0.0:
                i_root = qd.static(1 + 2 * friction_blocks.index((i_row_start, width)))
                roots[i_root] = q / a
                roots[i_root + 1] = c / q
    kinks = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
    for i_root in qd.static(range(roots.n)):
        for k in qd.static(range(3)):
            if k < n_alphas and roots[i_root] > alphas[k] and roots[i_root] < kinks[k]:
                kinks[k] = roots[i_root]
    return kinks


@qd.func
def func_dof_p0_terms(
    i_d: int, i_b: int, dyn_state: DynState, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Per-dof terms of the line search initialization along the search direction.

    The vector holds the squared search direction, the squared gradient, the Gauss (unconstrained) linear and quadratic
    coefficients, and under 'signorini' the magnitude of the linear terms, which sets the rounding scale of the
    derivative along the direction (see func_ls_state_init).
    """
    s = constraint_state.search[i_d, i_b]
    s_Ma = s * constraint_state.Ma[i_d, i_b]
    s_qf_smooth = s * dyn_state.dofs.qf_smooth[i_d, i_b]
    terms = qd.Vector(
        [s * s, constraint_state.grad[i_d, i_b] ** 2, s_Ma - s_qf_smooth, 0.5 * s * constraint_state.mv[i_d, i_b], 0.0]
    )
    if qd.static(rigid_config.enable_signorini_contact):
        terms[4] = qd.abs(s_Ma) + qd.abs(s_qf_smooth)
    return terms


@qd.func
def func_dof_exit_terms(i_d: int, i_b: int, constraint_state: ConstraintState, rigid_config: qd.template()):
    """Per-dof terms of the convergence test: squared gradient, the descent grad .

    Mgrad, and for CG the Hager-Zhang products (d . y, y . My, y . Mgrad, d . grad, |d|^2), see func_exit_decision.
    """
    grad = constraint_state.grad[i_d, i_b]
    Mgrad = constraint_state.Mgrad[i_d, i_b]
    terms = qd.Vector.zero(gs.qd_float, 7)
    terms[0] = grad * grad
    terms[1] = grad * Mgrad
    if qd.static(rigid_config.solver_type == gs.constraint_solver.CG):
        search = constraint_state.search[i_d, i_b]
        y = grad - constraint_state.cg_prev_grad[i_d, i_b]
        My = Mgrad - constraint_state.cg_prev_Mgrad[i_d, i_b]
        terms[2] = search * y
        terms[3] = y * My
        terms[4] = y * Mgrad
        terms[5] = search * grad
        terms[6] = search * search
    return terms


# ======================================================================================================================
# ============================================ Register-resident island state ==========================================
# ======================================================================================================================


@qd.func
def func_ls_state_init(
    sums_dofs: qd.types.vector(5),
    sums_rows: qd.types.vector(5),
    inertia: float,
    kink_0: float,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Initialize one island's line search from its initialization sums over its dofs (see func_dof_p0_terms) and over
    its rows (see func_row_p0_terms), on the island's own inertia scale.

    The first trial step is the Newton step of the quadratic model at alpha = 0, capped at kink_0, the nearest step at
    which a cone row changes regime (see func_row_alpha_terms): past it the model no longer describes the cost, and a
    trial far beyond it costs the search a bisection back to the kink.

    Returns the phase (3 with status 1 for a vanishing search direction), the gradient tolerance, the constant
    coefficients of every evaluation, the derivatives at alpha = 0 and the first trial step.
    """
    EPS = rigid_info.EPS[None]
    snorm = qd.sqrt(sums_dofs[0])
    # The mass scale of the convergence tests, see func_exit_decision
    scale = inertia
    ls_ratio = rigid_info.tolerance[None] * rigid_info.ls_tolerance[None]
    LS_NOISE_RATIO = qd.static(10.0)
    if qd.static(not rigid_config.enable_mujoco_compatibility):
        # The gradient norm carries the scale: the line search tolerance then follows the residual left to reduce
        # rather than the inertia, which a solve far from convergence would let dominate.
        scale = qd.sqrt(sums_dofs[1])
        ls_ratio = qd.max(ls_ratio, LS_NOISE_RATIO * EPS)
    gtol = ls_ratio * snorm * scale
    if qd.static(rigid_config.enable_signorini_contact):
        # The derivative is a sum of terms that cancel near convergence: below their rounding noise it reads as zero, so
        # a tolerance under that noise is never met and the search only stops at its budget.
        gtol = qd.max(gtol, LS_NOISE_RATIO * EPS * (sums_dofs[4] + sums_rows[4]))
    base_1 = sums_dofs[2] + sums_rows[0]
    base_2 = sums_dofs[3] + sums_rows[1]
    p0_deriv_0 = sums_dofs[2] + sums_rows[2]
    p0_deriv_1 = 2.0 * (sums_dofs[3] + sums_rows[3])
    if p0_deriv_1 <= 0.0:
        p0_deriv_1 = EPS
    phase = 0
    ls_result = 0
    alpha_0 = qd.min(-p0_deriv_0 / p0_deriv_1, kink_0)
    if snorm < EPS:
        phase = 3
        ls_result = 1
        alpha_0 = 0.0
    return phase, ls_result, gtol, base_1, base_2, p0_deriv_0, p0_deriv_1, alpha_0


@qd.func
def func_bracket_third_candidate(p1_alpha: float, p1_kink: float, p2_alpha: float, p2_kink: float):
    """Third candidate of a refinement round between the bracket points: the first regime change inside the bracket,
    read off its lower point, else the midpoint."""
    alpha_lo = qd.min(p1_alpha, p2_alpha)
    alpha_hi = qd.max(p1_alpha, p2_alpha)
    kink = p1_kink
    if p2_alpha < p1_alpha:
        kink = p2_kink
    candidate = 0.5 * (alpha_lo + alpha_hi)
    if kink > alpha_lo and kink < alpha_hi:
        candidate = kink
    return candidate


@qd.func
def func_ls_state_advance(
    n_alphas: int,
    acc: qd.types.vector(9),
    kinks: qd.types.vector(3),
    alphas: qd.types.vector(3),
    phase: int,
    p1: qd.types.vector(5),
    p2: qd.types.vector(5),
    p2update: int,
    direction: int,
    ls_it: int,
    gtol: float,
    base_1: float,
    base_2: float,
    p0_deriv_0: float,
    p0_deriv_1: float,
    kink_0: float,
    rigid_info: RigidInfo,
):
    """Advance one island's line search by one transition from the accumulated terms of its pending candidates.

    acc holds the terms of the n_alphas pending candidates alphas, p1 and p2 the bracket points carried between rounds
    as (alpha, cost, first and second derivative, next regime change beyond alpha), kinks the next regime change beyond
    each candidate and kink_0 the one beyond alpha = 0 (see func_row_alpha_terms). A walk step stops at the regime
    change ahead of its point and the refinement's third candidate is the first regime change inside the bracket, else
    its midpoint, so every round crosses one piece of the cost.

    Returns the new phase, candidate count and candidates, bracket points, flags and evaluation count, and once done
    the accepted step, its improvement and the status code.
    """
    EPS = rigid_info.EPS[None]
    ls_iter_limit = rigid_info.ls_iterations[None]
    costs = qd.Vector.zero(gs.qd_float, 3)
    grads = qd.Vector.zero(gs.qd_float, 3)
    hess = qd.Vector.zero(gs.qd_float, 3)
    for k in qd.static(range(3)):
        alpha_k = alphas[k]
        t1 = base_1 + acc[3 * k + 1]
        t2 = base_2 + acc[3 * k + 2]
        costs[k] = alpha_k * alpha_k * t2 + alpha_k * t1 + acc[3 * k]
        grads[k] = 2.0 * alpha_k * t2 + t1
        hess[k] = 2.0 * t2
        if hess[k] <= 0.0:
            hess[k] = EPS
    ls_it = ls_it + n_alphas

    p1_alpha, p1_cost, p1_deriv_0, p1_deriv_1, p1_kink = p1[0], p1[1], p1[2], p1[3], p1[4]
    p2_alpha, p2_cost, p2_deriv_0, p2_deriv_1, p2_kink = p2[0], p2[1], p2[2], p2[3], p2[4]
    alphas_next = qd.Vector.zero(gs.qd_float, 3)
    res_alpha = gs.qd_float(0.0)
    res_cost = gs.qd_float(0.0)
    ls_result = 0
    is_done = False
    is_walking = False

    if phase == 0:
        p1_alpha, p1_cost, p1_deriv_0, p1_deriv_1, p1_kink = alphas[0], costs[0], grads[0], hess[0], kinks[0]
        # Costs are shifted deltas from alpha = 0 (see ls_improvement in constraint/data.py): a positive one means no
        # improvement over alpha = 0, which takes its place.
        if p1_cost > 0.0:
            p1_alpha = 0.0
            p1_cost = 0.0
            p1_deriv_0 = p0_deriv_0
            p1_deriv_1 = p0_deriv_1
            p1_kink = kink_0
        if qd.abs(p1_deriv_0) < gtol:
            if qd.abs(p1_alpha) < EPS:
                ls_result = 2
            res_alpha = p1_alpha
            res_cost = p1_cost
            is_done = True
        else:
            direction = (p1_deriv_0 < 0) * 2 - 1
            p2update = 0
            p2_alpha, p2_cost, p2_deriv_0, p2_deriv_1, p2_kink = p1_alpha, p1_cost, p1_deriv_0, p1_deriv_1, p1_kink
            is_walking = True
    elif phase == 1:
        p1_alpha, p1_cost, p1_deriv_0, p1_deriv_1, p1_kink = alphas[0], costs[0], grads[0], hess[0], kinks[0]
        if qd.abs(p1_deriv_0) < gtol:
            res_alpha = p1_alpha
            res_cost = p1_cost
            is_done = True
        else:
            is_walking = True
    else:
        best_a = gs.qd_float(0.0)
        best_c = gs.qd_float(0.0)
        has_best = False
        for k in qd.static(range(3)):
            if qd.abs(grads[k]) < gtol and (not has_best or costs[k] < best_c):
                best_a = alphas[k]
                best_c = costs[k]
                has_best = True
        if has_best:
            res_alpha = best_a
            res_cost = best_c
            is_done = True
        else:
            b1, p1_alpha, p1_cost, p1_deriv_0, p1_deriv_1, p1_kink, p1_next = (
                constraint_solver.func_update_bracket_no_eval_local(
                    p1_alpha, p1_cost, p1_deriv_0, p1_deriv_1, p1_kink, alphas, costs, grads, hess, kinks
                )
            )
            b2, p2_alpha, p2_cost, p2_deriv_0, p2_deriv_1, p2_kink, p2_next = (
                constraint_solver.func_update_bracket_no_eval_local(
                    p2_alpha, p2_cost, p2_deriv_0, p2_deriv_1, p2_kink, alphas, costs, grads, hess, kinks
                )
            )
            if b1 == 0 and b2 == 0:
                if costs[2] >= 0.0:
                    ls_result = 7
                res_alpha = alphas[2]
                res_cost = costs[2]
                is_done = True
            elif ls_it < ls_iter_limit:
                alphas_next[0] = p1_next
                alphas_next[1] = p2_next
                alphas_next[2] = func_bracket_third_candidate(p1_alpha, p1_kink, p2_alpha, p2_kink)
            else:
                if p1_cost <= p2_cost and p1_cost < 0.0:
                    ls_result = 4
                    res_alpha = p1_alpha
                    res_cost = p1_cost
                elif p2_cost <= p1_cost and p2_cost < 0.0:
                    ls_result = 4
                    res_alpha = p2_alpha
                    res_cost = p2_cost
                else:
                    ls_result = 5
                is_done = True

    if is_walking:
        # One Newton step along the bracket while the derivative keeps its sign and the budget lasts, then the
        # three-candidate refinement between the two bracket points.
        if p1_deriv_0 * direction <= -gtol and ls_it < ls_iter_limit:
            p2_alpha, p2_cost, p2_deriv_0, p2_deriv_1, p2_kink = p1_alpha, p1_cost, p1_deriv_0, p1_deriv_1, p1_kink
            p2update = 1
            alphas_next[0] = p1_alpha - p1_deriv_0 / p1_deriv_1
            if direction > 0:
                alphas_next[0] = qd.min(alphas_next[0], p1_kink)
            n_alphas = 1
            phase = 1
        elif ls_it >= ls_iter_limit:
            ls_result = 3
            res_alpha = p1_alpha
            res_cost = p1_cost
            is_done = True
        elif p2update == 0:
            ls_result = 6
            res_alpha = p1_alpha
            res_cost = p1_cost
            is_done = True
        else:
            alphas_next[0] = p1_alpha - p1_deriv_0 / p1_deriv_1
            alphas_next[1] = p1_alpha
            alphas_next[2] = func_bracket_third_candidate(p1_alpha, p1_kink, p2_alpha, p2_kink)
            n_alphas = 3
            phase = 2

    improvement = -res_cost
    if is_done:
        # Status 7: both brackets stalled and the midpoint does not improve on alpha = 0. Reject the step
        if ls_result == 7:
            res_alpha = 0.0
            improvement = 0.0
        phase = 3
    p1_next_pt = qd.Vector([p1_alpha, p1_cost, p1_deriv_0, p1_deriv_1, p1_kink])
    p2_next_pt = qd.Vector([p2_alpha, p2_cost, p2_deriv_0, p2_deriv_1, p2_kink])
    return (
        phase,
        n_alphas,
        alphas_next,
        p1_next_pt,
        p2_next_pt,
        p2update,
        direction,
        ls_it,
        res_alpha,
        improvement,
        ls_result,
    )


@qd.func
def func_exit_decision(
    terms: qd.types.vector(7), improvement: float, inertia: float, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Convergence test of one island from its exit terms (see func_dof_exit_terms) and the improvement of its last line
    search, on the island's own inertia scale: a flat gradient or a stalled improvement stops the iteration, and for
    Newton the descent grad .

    Mgrad must stay above the tolerance; for CG also the Hager-Zhang conjugate coefficient the direction update reads.
    """
    tol_scaled = inertia * rigid_info.tolerance[None]
    grad_norm = qd.sqrt(terms[0])
    descent = terms[1]
    is_flat = grad_norm <= tol_scaled
    is_stalled = improvement > 0.0 and improvement < tol_scaled
    improved = not (is_flat or is_stalled)
    if qd.static(rigid_config.enable_signorini_contact):
        improved = not (is_flat and 0.5 * descent <= tol_scaled)
    elif qd.static(
        rigid_config.solver_type == gs.constraint_solver.Newton and not rigid_config.enable_mujoco_compatibility
    ):
        # TODO: Remove the MuJoCo compatibility gate once on MuJoCo 3.11, which carries this criterion natively
        improved = improved and qd.max(0.5 * descent, 0.0) >= tol_scaled
    cg_beta = gs.qd_float(0.0)
    if qd.static(rigid_config.solver_type == gs.constraint_solver.CG):
        d_dot_y = terms[2]
        if improved and d_dot_y >= rigid_info.EPS[None]:
            beta_hz = (terms[4] - 2.0 * (terms[3] / d_dot_y) * terms[5]) / d_dot_y
            eta_k = -1.0 / qd.max(rigid_info.EPS[None], qd.sqrt(terms[6]) * qd.min(gs.qd_float(0.01), grad_norm))
            cg_beta = qd.max(eta_k, beta_hz)
    return improved, cg_beta


@qd.func
def func_certify_decision(
    terms: qd.types.vector(7), inertia: float, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Warm-start certificate of one island from its exit terms.

    The warm-started acceleration is kept as the solution when its Newton decrement and, for Newton or the Signorini
    contact, its gradient norm sit below the tolerance.
    """
    tolerance_scaled = inertia * rigid_info.tolerance[None]
    is_converged = qd.max(0.5 * terms[1], 0.0) < tolerance_scaled
    if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton or rigid_config.enable_signorini_contact):
        is_converged = is_converged and qd.sqrt(terms[0]) <= tolerance_scaled
    return is_converged


# ======================================================================================================================
# ================================================ Monolith arm (serial) ==============================================
# ======================================================================================================================


@qd.func
def func_mv_jv_dense(i_b: int, constraint_state: ConstraintState, rigid_info: RigidInfo):
    """mv = M @ search over the mass blocks and jv = J @ search over every row and dof of one env, the dense read of an
    env whose single island spans it (see is_single_island), whose loads carry no dependent index."""
    n_dofs = constraint_state.search.shape[0]
    for i_d1 in range(n_dofs):
        mv = gs.qd_float(0.0)
        for i_d2 in range(rigid_info.dofs_mass_block_start[i_d1], rigid_info.dofs_mass_block_end[i_d1]):
            mv = mv + rigid_info.mass_mat[i_d1, i_d2, i_b] * constraint_state.search[i_d2, i_b]
        constraint_state.mv[i_d1, i_b] = mv
    for i_row in range(constraint_state.n_rows[i_b]):
        jv = gs.qd_float(0.0)
        for i_d in range(n_dofs):
            jv = jv + constraint_state.jac[i_row, i_d, i_b] * constraint_state.search[i_d, i_b]
        constraint_state.jv[i_row, i_b] = jv


@qd.func
def func_mv_jv_islands(i_b: int, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()):
    """mv = M @ search and jv = J @ search of the islands of one env still iterating, so the cost follows the islands'
    sizes."""
    for i_island in range(constraint_state.island.n_islands[i_b]):
        if constraint_state.island.improved[i_island, i_b]:
            n_island_dofs = constraint_state.island.dof_slices.n[i_island, i_b]
            i_d_start = constraint_state.island.dof_slices.start[i_island, i_b]
            i_d_end = i_d_start + n_island_dofs
            i_d_range_start = constraint_state.island.dof_range_start[i_island, i_b]
            # Without the sparse solve, a row of an island whose dofs are consecutive is read densely over the island's
            # dof range (zero outside its support), whose loads carry no dependent index. The sparse solve reads every
            # row over its support, which is short against the island it belongs to.
            is_dense_read = False
            if qd.static(not rigid_config.sparse_solve):
                is_dense_read = i_d_range_start >= 0
            for i_d1_ in range(i_d_end - i_d_start):
                i_d1 = func_list_item(
                    constraint_state.island.dof_id, i_d_start + i_d1_, i_d_start, i_d_range_start, i_b
                )
                mv = gs.qd_float(0.0)
                for i_d2 in range(rigid_info.dofs_mass_block_start[i_d1], rigid_info.dofs_mass_block_end[i_d1]):
                    mv = mv + rigid_info.mass_mat[i_d1, i_d2, i_b] * constraint_state.search[i_d2, i_b]
                constraint_state.mv[i_d1, i_b] = mv
            i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
            i_row_end = i_row_start + constraint_state.island.row_slices.n[i_island, i_b]
            i_row_range_start = func_list_range_start(constraint_state.island.row_id, i_row_start, i_row_end, i_b)
            for i_row_ in range(i_row_end - i_row_start):
                i_row = func_list_item(
                    constraint_state.island.row_id, i_row_start + i_row_, i_row_start, i_row_range_start, i_b
                )
                jv = gs.qd_float(0.0)
                if is_dense_read:
                    for i_d in range(i_d_range_start, i_d_range_start + n_island_dofs):
                        jv = jv + constraint_state.jac[i_row, i_d, i_b] * constraint_state.search[i_d, i_b]
                else:
                    for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                        i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                        jv = jv + constraint_state.jac[i_row, i_d, i_b] * constraint_state.search[i_d, i_b]
                constraint_state.jv[i_row, i_b] = jv


@qd.func
def func_row_p0_sums_by_class(
    i_b: int,
    i_first: int,
    stride: int,
    n_rows_equality: int,
    i_row_contact: int,
    i_row_cone_end: int,
    n_rows: int,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    """Sum the initialization terms of every stride-th row of each row class of one env, from row i_first.

    The terms are those of func_row_p0_terms, summed class by class over the rows read by index, with the nearest of
    their regime changes beyond alpha = 0. The env's one island holds every row in row order.
    """
    sums_rows = qd.Vector.zero(gs.qd_float, 5)
    kink_0 = gs.qd_float(qd.math.inf)
    i_row = i_first
    while i_row < n_rows_equality:
        terms, _kink = func_row_p0_terms(
            i_row, i_b, n_rows_equality, i_row_contact, i_row_cone_end, constraint_state, rigid_config, row_kind=1
        )
        sums_rows = sums_rows + terms
        i_row = i_row + stride
    i_row = n_rows_equality + i_first
    while i_row < i_row_contact:
        terms, _kink = func_row_p0_terms(
            i_row, i_b, n_rows_equality, i_row_contact, i_row_cone_end, constraint_state, rigid_config, row_kind=2
        )
        sums_rows = sums_rows + terms
        i_row = i_row + stride
    if qd.static(rigid_config.enable_elliptic_friction):
        rows_per_cone = qd.static(rigid_config.rows_per_contact)
        i_cone = i_first
        while i_cone < (i_row_cone_end - i_row_contact) // rows_per_cone:
            terms, kink = func_row_p0_terms(
                i_row_contact + i_cone * rows_per_cone,
                i_b,
                n_rows_equality,
                i_row_contact,
                i_row_cone_end,
                constraint_state,
                rigid_config,
                row_kind=3,
            )
            sums_rows = sums_rows + terms
            kink_0 = qd.min(kink_0, kink)
            i_cone = i_cone + stride
    i_row = i_row_cone_end + i_first
    while i_row < n_rows:
        terms, _kink = func_row_p0_terms(
            i_row, i_b, n_rows_equality, i_row_contact, i_row_cone_end, constraint_state, rigid_config, row_kind=4
        )
        sums_rows = sums_rows + terms
        i_row = i_row + stride
    return sums_rows, kink_0


@qd.func
def func_row_alpha_sums_by_class(
    i_b: int,
    i_first: int,
    stride: int,
    n_alphas: int,
    n_rows_equality: int,
    i_row_contact: int,
    i_row_cone_end: int,
    n_rows: int,
    alphas: qd.types.vector(3),
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    """Sum the candidate terms of every stride-th row of each row class of one env, from row i_first.

    The terms are those of func_row_alpha_terms, summed class by class over the rows read by index as in
    func_row_p0_sums_by_class, with the nearest of their regime changes beyond each candidate.
    """
    acc = qd.Vector.zero(gs.qd_float, 9)
    kinks = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
    i_row = n_rows_equality + i_first
    while i_row < i_row_contact:
        terms, _kinks = func_row_alpha_terms(
            i_row,
            i_b,
            n_alphas,
            n_rows_equality,
            i_row_contact,
            i_row_cone_end,
            alphas,
            constraint_state,
            rigid_config,
            row_kind=2,
        )
        acc = acc + terms
        i_row = i_row + stride
    if qd.static(rigid_config.enable_elliptic_friction):
        rows_per_cone = qd.static(rigid_config.rows_per_contact)
        i_cone = i_first
        while i_cone < (i_row_cone_end - i_row_contact) // rows_per_cone:
            terms, kinks_row = func_row_alpha_terms(
                i_row_contact + i_cone * rows_per_cone,
                i_b,
                n_alphas,
                n_rows_equality,
                i_row_contact,
                i_row_cone_end,
                alphas,
                constraint_state,
                rigid_config,
                row_kind=3,
            )
            acc = acc + terms
            kinks = qd.min(kinks, kinks_row)
            i_cone = i_cone + stride
    i_row = i_row_cone_end + i_first
    while i_row < n_rows:
        terms, _kinks = func_row_alpha_terms(
            i_row,
            i_b,
            n_alphas,
            n_rows_equality,
            i_row_contact,
            i_row_cone_end,
            alphas,
            constraint_state,
            rigid_config,
            row_kind=4,
        )
        acc = acc + terms
        i_row = i_row + stride
    return acc, kinks


@qd.func
def func_search_single_island_per_env(
    i_b: int,
    tid: int,
    stride: int,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_coop: qd.template(),
):
    """Search the step of the one island of an env of a single-island scene and apply it.

    Lane tid sweeps the dofs and rows tid, tid + stride, ... of the env. Serially one lane holds the env (tid 0, stride
    1). Under is_coop the _K lanes of the env's block share the sweeps, their sums reduced across the block, and every
    lane holds the island's search state. The dofs and rows are read by index, the island holding every one of them in
    order, the CPU skyline path reading the dofs through its reordered list. mv and jv hold M @ search and J @ search
    on entry.

    Returns whether the island moved.
    """
    n_dofs = constraint_state.search.shape[0]
    n_rows_equality = constraint_state.n_rows_equality[i_b]
    i_row_contact = n_rows_equality + constraint_state.n_rows_frictionloss[i_b]
    i_row_cone_end = i_row_contact
    if qd.static(rigid_config.enable_elliptic_friction):
        i_row_cone_end = i_row_cone_end + constraint_state.n_rows_cone[i_b]
    n_rows = constraint_state.n_rows[i_b]

    is_moved = False
    if constraint_state.island.improved[0, i_b]:
        sums_dofs = qd.Vector.zero(gs.qd_float, 5)
        i_d_ = tid
        while i_d_ < n_dofs:
            i_d = i_d_
            if qd.static(rigid_config.sparse_solve):
                i_d = constraint_state.island.dof_id[i_d_, i_b]
            sums_dofs = sums_dofs + func_dof_p0_terms(i_d, i_b, dyn_state, constraint_state, rigid_config)
            i_d_ = i_d_ + stride
        sums_rows, kink_0 = func_row_p0_sums_by_class(
            i_b, tid, stride, n_rows_equality, i_row_contact, i_row_cone_end, n_rows, constraint_state, rigid_config
        )
        if qd.static(is_coop):
            for k in qd.static(range(5)):
                sums_dofs[k] = su.qd_block_sum(sums_dofs[k])
                sums_rows[k] = su.qd_block_sum(sums_rows[k])
            if qd.static(rigid_config.enable_signorini_contact):
                kink_0 = su.qd_block_min(kink_0)
        phase, ls_result, gtol, base_1, base_2, p0_deriv_0, p0_deriv_1, alpha_0 = func_ls_state_init(
            sums_dofs, sums_rows, constraint_state.island.inertia[0, i_b], kink_0, rigid_info, rigid_config
        )
        n_alphas = 1
        alphas = qd.Vector.zero(gs.qd_float, 3)
        alphas[0] = alpha_0
        p1 = qd.Vector.zero(gs.qd_float, 5)
        p2 = qd.Vector.zero(gs.qd_float, 5)
        p2update = 0
        direction = 0
        ls_it = 1
        res_alpha = gs.qd_float(0.0)
        improvement = gs.qd_float(0.0)
        # Under is_coop the lanes hold identical state, the block sums handing every lane the same bits, so the
        # rounds are uniform across the block
        while phase < 3:
            acc, kinks = func_row_alpha_sums_by_class(
                i_b,
                tid,
                stride,
                n_alphas,
                n_rows_equality,
                i_row_contact,
                i_row_cone_end,
                n_rows,
                alphas,
                constraint_state,
                rigid_config,
            )
            if qd.static(is_coop):
                for k in qd.static(range(9)):
                    if k < 3 * n_alphas:
                        acc[k] = su.qd_block_sum(acc[k])
                if qd.static(rigid_config.enable_signorini_contact):
                    for k in qd.static(range(3)):
                        if k < n_alphas:
                            kinks[k] = su.qd_block_min(kinks[k])
            (
                phase,
                n_alphas,
                alphas,
                p1,
                p2,
                p2update,
                direction,
                ls_it,
                res_alpha,
                improvement,
                ls_result,
            ) = func_ls_state_advance(
                n_alphas,
                acc,
                kinks,
                alphas,
                phase,
                p1,
                p2,
                p2update,
                direction,
                ls_it,
                gtol,
                base_1,
                base_2,
                p0_deriv_0,
                p0_deriv_1,
                kink_0,
                rigid_info,
            )
        # A null step converges the island; otherwise its dofs and rows take the step
        if qd.abs(res_alpha) < rigid_info.EPS[None]:
            if tid == 0:
                constraint_state.island.improved[0, i_b] = False
        else:
            is_moved = True
            i_d_ = tid
            while i_d_ < n_dofs:
                i_d = i_d_
                if qd.static(rigid_config.sparse_solve):
                    i_d = constraint_state.island.dof_id[i_d_, i_b]
                constraint_state.qacc[i_d, i_b] = (
                    constraint_state.qacc[i_d, i_b] + constraint_state.search[i_d, i_b] * res_alpha
                )
                constraint_state.Ma[i_d, i_b] = (
                    constraint_state.Ma[i_d, i_b] + constraint_state.mv[i_d, i_b] * res_alpha
                )
                if qd.static(rigid_config.solver_type == gs.constraint_solver.CG):
                    constraint_state.cg_prev_grad[i_d, i_b] = constraint_state.grad[i_d, i_b]
                    constraint_state.cg_prev_Mgrad[i_d, i_b] = constraint_state.Mgrad[i_d, i_b]
                i_d_ = i_d_ + stride
            i_row = tid
            while i_row < n_rows:
                constraint_state.Jaref[i_row, i_b] = (
                    constraint_state.Jaref[i_row, i_b] + constraint_state.jv[i_row, i_b] * res_alpha
                )
                i_row = i_row + stride
        if tid == 0:
            constraint_state.island.ls_improvement[0, i_b] = improvement
    return is_moved


@qd.func
def func_exit_single_island_per_env(
    i_b: int,
    tid: int,
    stride: int,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_coop: qd.template(),
    certify: qd.template(),
):
    """Test the convergence of the one island of an env of a single-island scene, or under certify its warm-start
    certificate, and set the search direction of its dofs.

    The lanes sweep the dofs as in func_search_single_island_per_env, the exit terms reduced across the block under
    is_coop, every lane deciding alike.

    Returns whether the island iterates on.
    """
    n_dofs = constraint_state.search.shape[0]
    improved = False
    if constraint_state.island.improved[0, i_b]:
        terms = qd.Vector.zero(gs.qd_float, 7)
        i_d_ = tid
        while i_d_ < n_dofs:
            i_d = i_d_
            if qd.static(rigid_config.sparse_solve):
                i_d = constraint_state.island.dof_id[i_d_, i_b]
            terms = terms + func_dof_exit_terms(i_d, i_b, constraint_state, rigid_config)
            i_d_ = i_d_ + stride
        if qd.static(is_coop):
            # The Hager-Zhang terms stay zero under Newton, see func_dof_exit_terms
            for k in qd.static(range(7 if rigid_config.solver_type == gs.constraint_solver.CG else 2)):
                terms[k] = su.qd_block_sum(terms[k])
        inertia = constraint_state.island.inertia[0, i_b]
        cg_beta = gs.qd_float(0.0)
        if qd.static(certify):
            improved = not func_certify_decision(terms, inertia, rigid_info, rigid_config)
        else:
            improved, cg_beta = func_exit_decision(
                terms, constraint_state.island.ls_improvement[0, i_b], inertia, rigid_info, rigid_config
            )
        if tid == 0:
            constraint_state.island.improved[0, i_b] = improved
        if improved:
            if qd.static(not certify):
                i_d_ = tid
                while i_d_ < n_dofs:
                    i_d = i_d_
                    if qd.static(rigid_config.sparse_solve):
                        i_d = constraint_state.island.dof_id[i_d_, i_b]
                    if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
                        constraint_state.search[i_d, i_b] = -constraint_state.Mgrad[i_d, i_b]
                    else:
                        constraint_state.search[i_d, i_b] = (
                            -constraint_state.Mgrad[i_d, i_b] + cg_beta * constraint_state.search[i_d, i_b]
                        )
                    i_d_ = i_d_ + stride
    return improved


@qd.func
def func_linesearch_islands_serial_per_env(
    i_b: int, dyn_state: DynState, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Line search of every island of one env by a single thread, then the step applied.

    mv and jv are formed over the islands still moving, then each of them is searched in turn, its state in registers,
    its sums and evaluations sweeping its own dofs and rows through the island-ordered dof_id / row_id lists. A
    single-island scene forms them over the env, and func_search_single_island_per_env searches its one island by index.

    Returns whether any island moved.
    """
    n_islands = constraint_state.island.n_islands[i_b]
    n_rows_equality = constraint_state.n_rows_equality[i_b]
    i_row_contact = n_rows_equality + constraint_state.n_rows_frictionloss[i_b]
    i_row_cone_end = i_row_contact
    if qd.static(rigid_config.enable_elliptic_friction):
        i_row_cone_end = i_row_cone_end + constraint_state.n_rows_cone[i_b]

    is_moved = False
    if qd.static(rigid_config.is_single_island):
        func_mv_jv_dense(i_b, constraint_state, rigid_info)
        is_moved = func_search_single_island_per_env(
            i_b, 0, 1, dyn_state, constraint_state, rigid_info, rigid_config, is_coop=False
        )
    else:
        func_mv_jv_islands(i_b, constraint_state, rigid_info, rigid_config)
        for i_island in range(n_islands):
            if constraint_state.island.improved[i_island, i_b]:
                i_d_start = constraint_state.island.dof_slices.start[i_island, i_b]
                i_d_end = i_d_start + constraint_state.island.dof_slices.n[i_island, i_b]
                i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
                i_row_end = i_row_start + constraint_state.island.row_slices.n[i_island, i_b]
                i_d_range_start = constraint_state.island.dof_range_start[i_island, i_b]
                i_row_range_start = func_list_range_start(constraint_state.island.row_id, i_row_start, i_row_end, i_b)
                sums_dofs = qd.Vector.zero(gs.qd_float, 5)
                for i_d_ in range(i_d_end - i_d_start):
                    i_d = func_list_item(
                        constraint_state.island.dof_id, i_d_start + i_d_, i_d_start, i_d_range_start, i_b
                    )
                    sums_dofs = sums_dofs + func_dof_p0_terms(i_d, i_b, dyn_state, constraint_state, rigid_config)
                sums_rows = qd.Vector.zero(gs.qd_float, 5)
                kink_0 = gs.qd_float(qd.math.inf)
                for i_row_ in range(i_row_end - i_row_start):
                    i_row = func_list_item(
                        constraint_state.island.row_id, i_row_start + i_row_, i_row_start, i_row_range_start, i_b
                    )
                    terms, kink = func_row_p0_terms(
                        i_row,
                        i_b,
                        n_rows_equality,
                        i_row_contact,
                        i_row_cone_end,
                        constraint_state,
                        rigid_config,
                        row_kind=0,
                    )
                    sums_rows = sums_rows + terms
                    kink_0 = qd.min(kink_0, kink)
                phase, ls_result, gtol, base_1, base_2, p0_deriv_0, p0_deriv_1, alpha_0 = func_ls_state_init(
                    sums_dofs,
                    sums_rows,
                    constraint_state.island.inertia[i_island, i_b],
                    kink_0,
                    rigid_info,
                    rigid_config,
                )
                n_alphas = 1
                alphas = qd.Vector.zero(gs.qd_float, 3)
                alphas[0] = alpha_0
                p1 = qd.Vector.zero(gs.qd_float, 5)
                p2 = qd.Vector.zero(gs.qd_float, 5)
                p2update = 0
                direction = 0
                ls_it = 1
                res_alpha = gs.qd_float(0.0)
                improvement = gs.qd_float(0.0)
                while phase < 3:
                    acc = qd.Vector.zero(gs.qd_float, 9)
                    kinks = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
                    for i_row_ in range(i_row_end - i_row_start):
                        i_row = func_list_item(
                            constraint_state.island.row_id, i_row_start + i_row_, i_row_start, i_row_range_start, i_b
                        )
                        terms, kinks_row = func_row_alpha_terms(
                            i_row,
                            i_b,
                            n_alphas,
                            n_rows_equality,
                            i_row_contact,
                            i_row_cone_end,
                            alphas,
                            constraint_state,
                            rigid_config,
                            row_kind=0,
                        )
                        acc = acc + terms
                        kinks = qd.min(kinks, kinks_row)
                    (
                        phase,
                        n_alphas,
                        alphas,
                        p1,
                        p2,
                        p2update,
                        direction,
                        ls_it,
                        res_alpha,
                        improvement,
                        ls_result,
                    ) = func_ls_state_advance(
                        n_alphas,
                        acc,
                        kinks,
                        alphas,
                        phase,
                        p1,
                        p2,
                        p2update,
                        direction,
                        ls_it,
                        gtol,
                        base_1,
                        base_2,
                        p0_deriv_0,
                        p0_deriv_1,
                        kink_0,
                        rigid_info,
                    )
                # A null step converges the island; otherwise its dofs and rows take the step
                if qd.abs(res_alpha) < rigid_info.EPS[None]:
                    res_alpha = 0.0
                    constraint_state.island.improved[i_island, i_b] = False
                else:
                    is_moved = True
                    for i_d_ in range(i_d_end - i_d_start):
                        i_d = func_list_item(
                            constraint_state.island.dof_id, i_d_start + i_d_, i_d_start, i_d_range_start, i_b
                        )
                        constraint_state.qacc[i_d, i_b] = (
                            constraint_state.qacc[i_d, i_b] + constraint_state.search[i_d, i_b] * res_alpha
                        )
                        constraint_state.Ma[i_d, i_b] = (
                            constraint_state.Ma[i_d, i_b] + constraint_state.mv[i_d, i_b] * res_alpha
                        )
                        if qd.static(rigid_config.solver_type == gs.constraint_solver.CG):
                            constraint_state.cg_prev_grad[i_d, i_b] = constraint_state.grad[i_d, i_b]
                            constraint_state.cg_prev_Mgrad[i_d, i_b] = constraint_state.Mgrad[i_d, i_b]
                    for i_row_ in range(i_row_end - i_row_start):
                        i_row = func_list_item(
                            constraint_state.island.row_id, i_row_start + i_row_, i_row_start, i_row_range_start, i_b
                        )
                        constraint_state.Jaref[i_row, i_b] = (
                            constraint_state.Jaref[i_row, i_b] + constraint_state.jv[i_row, i_b] * res_alpha
                        )
                constraint_state.island.ls_improvement[i_island, i_b] = improvement
    return is_moved


@qd.func
def func_exit_islands_serial_per_env(
    i_b: int,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    certify: qd.template(),
):
    """Convergence test, or under certify the warm-start certificate, of every awake island of one env, serially.

    Each island's exit terms are summed over its own dofs, then the search direction of the dofs of every island that
    iterates on is set. A single-island scene tests its one island by index (func_exit_single_island_per_env).

    Returns whether any island does.
    """
    n_islands = constraint_state.island.n_islands[i_b]
    improved_any = False
    if qd.static(rigid_config.is_single_island):
        improved_any = func_exit_single_island_per_env(
            i_b, 0, 1, constraint_state, rigid_info, rigid_config, is_coop=False, certify=certify
        )
    else:
        for i_island in range(n_islands):
            if constraint_state.island.improved[i_island, i_b]:
                i_d_start = constraint_state.island.dof_slices.start[i_island, i_b]
                i_d_end = i_d_start + constraint_state.island.dof_slices.n[i_island, i_b]
                i_d_range_start = constraint_state.island.dof_range_start[i_island, i_b]
                terms = qd.Vector.zero(gs.qd_float, 7)
                for i_d_ in range(i_d_end - i_d_start):
                    i_d = func_list_item(
                        constraint_state.island.dof_id, i_d_start + i_d_, i_d_start, i_d_range_start, i_b
                    )
                    terms = terms + func_dof_exit_terms(i_d, i_b, constraint_state, rigid_config)
                inertia = constraint_state.island.inertia[i_island, i_b]
                improved = False
                cg_beta = gs.qd_float(0.0)
                if qd.static(certify):
                    improved = not func_certify_decision(terms, inertia, rigid_info, rigid_config)
                else:
                    improved, cg_beta = func_exit_decision(
                        terms, constraint_state.island.ls_improvement[i_island, i_b], inertia, rigid_info, rigid_config
                    )
                constraint_state.island.improved[i_island, i_b] = improved
                if improved:
                    improved_any = True
                    if qd.static(not certify):
                        for i_d_ in range(i_d_end - i_d_start):
                            i_d = func_list_item(
                                constraint_state.island.dof_id, i_d_start + i_d_, i_d_start, i_d_range_start, i_b
                            )
                            if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
                                constraint_state.search[i_d, i_b] = -constraint_state.Mgrad[i_d, i_b]
                            else:
                                constraint_state.search[i_d, i_b] = (
                                    -constraint_state.Mgrad[i_d, i_b] + cg_beta * constraint_state.search[i_d, i_b]
                                )
    return improved_any


# ======================================================================================================================
# ============================================ Decomposed arm (cooperative) ===========================================
# ======================================================================================================================


@qd.func
def func_mv_jv_coop(i_b: int, tid: int, constraint_state: ConstraintState, rigid_info: RigidInfo):
    """Form mv = M @ search over the dofs and jv = J @ search over the rows of one env, by the _K lanes of its block."""
    _K = qd.static(32)
    n_dofs = constraint_state.search.shape[0]
    n_rows = constraint_state.n_rows[i_b]
    i_d1 = tid
    while i_d1 < n_dofs:
        mv = gs.qd_float(0.0)
        for i_d2 in range(rigid_info.dofs_mass_block_start[i_d1], rigid_info.dofs_mass_block_end[i_d1]):
            mv = mv + rigid_info.mass_mat[i_d1, i_d2, i_b] * constraint_state.search[i_d2, i_b]
        constraint_state.mv[i_d1, i_b] = mv
        i_d1 = i_d1 + _K
    i_row = tid
    while i_row < n_rows:
        jv = gs.qd_float(0.0)
        for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
            i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
            jv = jv + constraint_state.jac[i_row, i_d, i_b] * constraint_state.search[i_d, i_b]
        constraint_state.jv[i_row, i_b] = jv
        i_row = i_row + _K
    qd.simt.block.sync()


@qd.func
def func_linesearch_islands_coop_per_env(
    i_b: int,
    tid: int,
    sh_acc,
    sh_kinks,
    sh_alphas,
    sh_n_alphas,
    sh_pending,
    sh_alpha,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Lockstep line search of every island of one env by the _K lanes of its block, then the step applied.

    Islands are taken in groups of _K, lane tid owning island i_island_start + tid and holding its search state in
    registers between rounds, and a group's dofs and rows are contiguous ranges of the island-ordered dof_id / row_id
    lists. A group of few islands sums each island in turn, every lane striding over the island's own items and one
    plain subgroup reduction closing each sum. A group of many islands sweeps the group's range in chunks of _K items,
    every chunk reduced by island with a segmented subgroup sum whose segment tail is the single writer of the island's
    slot in the shared accumulator (qd_segment_add in utils/simt.py), so the accumulation order is the chunk order. The
    rows read each island's pending flag and candidates from shared memory, the owner lane reads its sums back from it.
    Under 'signorini' the nearest regime change beyond each candidate is min-reduced the same way into sh_kinks.

    Returns whether any island moved.
    """
    _K = qd.static(32)
    n_islands = constraint_state.island.n_islands[i_b]
    n_rows_equality = constraint_state.n_rows_equality[i_b]
    i_row_contact = n_rows_equality + constraint_state.n_rows_frictionloss[i_b]
    i_row_cone_end = i_row_contact
    if qd.static(rigid_config.enable_elliptic_friction):
        i_row_cone_end = i_row_cone_end + constraint_state.n_rows_cone[i_b]
    func_mv_jv_coop(i_b, tid, constraint_state, rigid_info)

    is_moved = False
    for i_chunk_ in range((n_islands + _K - 1) // _K):
        i_island_start = i_chunk_ * _K
        n_group = qd.min(n_islands - i_island_start, _K)
        i_island_end = i_island_start + n_group
        i_d_start = constraint_state.island.dof_slices.start[i_island_start, i_b]
        i_d_end = (
            constraint_state.island.dof_slices.start[i_island_end - 1, i_b]
            + constraint_state.island.dof_slices.n[i_island_end - 1, i_b]
        )
        i_row_start = constraint_state.island.row_slices.start[i_island_start, i_b]
        i_row_end = (
            constraint_state.island.row_slices.start[i_island_end - 1, i_b]
            + constraint_state.island.row_slices.n[i_island_end - 1, i_b]
        )
        i_d_range_start = func_group_dof_range_start(
            i_b, tid, i_island_start, n_group, i_d_start, i_d_end, constraint_state
        )
        # The rows of several islands interleave in row order, so a sweep in that order would spread one island's
        # rows over several segments of a chunk, whose tails would all add into its slot at once (see qd_segment_add in
        # utils/simt.py). A group of several islands sweeps its rows in list order, one segment per island per chunk.
        i_row_range_start = -1
        if n_group == 1:
            i_row_range_start = func_list_range_start(constraint_state.island.row_id, i_row_start, i_row_end, i_b)
        # A group of few islands sums each island by every lane over the island's own items and one plain subgroup
        # reduction per sum, whose count follows the islands; a group of many small islands takes the segmented sums
        # per chunk of the group's lists (qd_segment_add in utils/simt.py), whose count follows the rows swept.
        is_per_island = n_group <= 2 * ((i_row_end - i_row_start + _K - 1) // _K)
        i_island = i_island_start + tid
        is_owner = tid < n_group
        is_active = False
        if is_owner:
            is_active = constraint_state.island.improved[i_island, i_b]
        for k in qd.static(range(10)):
            sh_acc[k * _K + tid] = 0.0
        if qd.static(rigid_config.enable_signorini_contact):
            for k in qd.static(range(3)):
                sh_kinks[k * _K + tid] = qd.math.inf
        sh_pending[tid] = 0
        sh_alpha[tid] = 0.0
        qd.simt.block.sync()

        # Initialization sums over each island's dofs then rows (an island standing still contributes nothing)
        if is_per_island:
            for j_island_ in range(n_group):
                j_island = i_island_start + j_island_
                if constraint_state.island.improved[j_island, i_b]:
                    sums_dofs_i = qd.Vector.zero(gs.qd_float, 5)
                    j_d_start = constraint_state.island.dof_slices.start[j_island, i_b]
                    j_d_end = j_d_start + constraint_state.island.dof_slices.n[j_island, i_b]
                    j_d_range_start = constraint_state.island.dof_range_start[j_island, i_b]
                    i_d_ = tid
                    while i_d_ < j_d_end - j_d_start:
                        i_d = func_list_item(
                            constraint_state.island.dof_id, j_d_start + i_d_, j_d_start, j_d_range_start, i_b
                        )
                        sums_dofs_i = sums_dofs_i + func_dof_p0_terms(
                            i_d, i_b, dyn_state, constraint_state, rigid_config
                        )
                        i_d_ = i_d_ + _K
                    sums_rows_i = qd.Vector.zero(gs.qd_float, 5)
                    kink_0_i = gs.qd_float(qd.math.inf)
                    j_row_start = constraint_state.island.row_slices.start[j_island, i_b]
                    j_row_end = j_row_start + constraint_state.island.row_slices.n[j_island, i_b]
                    j_row_range_start = func_list_range_start(
                        constraint_state.island.row_id, j_row_start, j_row_end, i_b
                    )
                    i_row_ = tid
                    while i_row_ < j_row_end - j_row_start:
                        i_row = func_list_item(
                            constraint_state.island.row_id, j_row_start + i_row_, j_row_start, j_row_range_start, i_b
                        )
                        terms, kink = func_row_p0_terms(
                            i_row,
                            i_b,
                            n_rows_equality,
                            i_row_contact,
                            i_row_cone_end,
                            constraint_state,
                            rigid_config,
                            row_kind=0,
                        )
                        sums_rows_i = sums_rows_i + terms
                        kink_0_i = qd.min(kink_0_i, kink)
                        i_row_ = i_row_ + _K
                    for k in qd.static(range(5)):
                        total_dofs = su.qd_block_sum(sums_dofs_i[k])
                        total_rows = su.qd_block_sum(sums_rows_i[k])
                        if tid == j_island_:
                            sh_acc[k * _K + tid] = total_dofs
                            sh_acc[(5 + k) * _K + tid] = total_rows
                    if qd.static(rigid_config.enable_signorini_contact):
                        total_kink = su.qd_block_min(kink_0_i)
                        if tid == j_island_:
                            sh_kinks[tid] = total_kink
            qd.simt.block.sync()
        else:
            for j_chunk_ in range((i_d_end - i_d_start + _K - 1) // _K):
                i_d_ = j_chunk_ * _K + tid
                j_island_ = -1
                terms_dofs = qd.Vector.zero(gs.qd_float, 5)
                if i_d_ < i_d_end - i_d_start:
                    i_d = func_list_item(
                        constraint_state.island.dof_id, i_d_start + i_d_, i_d_start, i_d_range_start, i_b
                    )
                    j_island_ = 0
                    if n_group > 1:
                        j_island_ = constraint_state.island.dofs_island_idx[i_d, i_b] - i_island_start
                    if constraint_state.island.improved[i_island_start + j_island_, i_b]:
                        terms_dofs = func_dof_p0_terms(i_d, i_b, dyn_state, constraint_state, rigid_config)
                j_island_prev_, j_island_next_ = su.qd_slot_neighbors(tid, j_island_)
                for k in qd.static(range(5)):
                    su.qd_segment_add(tid, j_island_, j_island_prev_, j_island_next_, k * _K, terms_dofs[k], sh_acc)
                qd.simt.block.sync()
            for j_chunk_ in range((i_row_end - i_row_start + _K - 1) // _K):
                i_row_ = j_chunk_ * _K + tid
                j_island_ = -1
                terms_rows = qd.Vector.zero(gs.qd_float, 5)
                kink_0_row = gs.qd_float(qd.math.inf)
                if i_row_ < i_row_end - i_row_start:
                    i_row = func_list_item(
                        constraint_state.island.row_id, i_row_start + i_row_, i_row_start, i_row_range_start, i_b
                    )
                    j_island_ = 0
                    if n_group > 1:
                        j_island_ = constraint_state.island.rows_island_idx[i_row, i_b] - i_island_start
                    if constraint_state.island.improved[i_island_start + j_island_, i_b]:
                        terms_rows, kink_0_row = func_row_p0_terms(
                            i_row,
                            i_b,
                            n_rows_equality,
                            i_row_contact,
                            i_row_cone_end,
                            constraint_state,
                            rigid_config,
                            row_kind=0,
                        )
                j_island_prev_, j_island_next_ = su.qd_slot_neighbors(tid, j_island_)
                for k in qd.static(range(5)):
                    su.qd_segment_add(
                        tid, j_island_, j_island_prev_, j_island_next_, (5 + k) * _K, terms_rows[k], sh_acc
                    )
                if qd.static(rigid_config.enable_signorini_contact):
                    su.qd_segment_min(tid, j_island_, j_island_prev_, j_island_next_, 0, kink_0_row, sh_kinks)
                qd.simt.block.sync()

        # The owner lane closes the initialization of its island and keeps the search state in registers
        phase = -1
        ls_result = 0
        gtol = gs.qd_float(0.0)
        base_1 = gs.qd_float(0.0)
        base_2 = gs.qd_float(0.0)
        p0_deriv_0 = gs.qd_float(0.0)
        p0_deriv_1 = gs.qd_float(0.0)
        n_alphas = 0
        alphas = qd.Vector.zero(gs.qd_float, 3)
        p1 = qd.Vector.zero(gs.qd_float, 5)
        p2 = qd.Vector.zero(gs.qd_float, 5)
        p2update = 0
        direction = 0
        ls_it = 1
        res_alpha = gs.qd_float(0.0)
        improvement = gs.qd_float(0.0)
        kink_0 = gs.qd_float(qd.math.inf)
        if is_active:
            sums_dofs = qd.Vector.zero(gs.qd_float, 5)
            sums_rows = qd.Vector.zero(gs.qd_float, 5)
            for k in qd.static(range(5)):
                sums_dofs[k] = sh_acc[k * _K + tid]
                sums_rows[k] = sh_acc[(5 + k) * _K + tid]
            if qd.static(rigid_config.enable_signorini_contact):
                kink_0 = sh_kinks[tid]
            phase, ls_result, gtol, base_1, base_2, p0_deriv_0, p0_deriv_1, alpha_0 = func_ls_state_init(
                sums_dofs, sums_rows, constraint_state.island.inertia[i_island, i_b], kink_0, rigid_info, rigid_config
            )
            alphas[0] = alpha_0
            n_alphas = 1
        qd.simt.block.sync()
        is_pending = phase >= 0 and phase < 3
        sh_pending[tid] = is_pending
        sh_n_alphas[tid] = n_alphas
        for k in qd.static(range(3)):
            sh_alphas[k * _K + tid] = alphas[k]
        for k in qd.static(range(10)):
            sh_acc[k * _K + tid] = 0.0
        if qd.static(rigid_config.enable_signorini_contact):
            for k in qd.static(range(3)):
                sh_kinks[k * _K + tid] = qd.math.inf
        qd.simt.block.sync()

        # Lockstep rounds: one sweep of the group's rows evaluates every pending island's candidates
        while su.qd_block_any(is_pending):
            if is_per_island:
                for j_island_ in range(n_group):
                    if sh_pending[j_island_] != 0:
                        j_island = i_island_start + j_island_
                        acc_i = qd.Vector.zero(gs.qd_float, 9)
                        kinks_i = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
                        row_alphas = qd.Vector(
                            [sh_alphas[j_island_], sh_alphas[_K + j_island_], sh_alphas[2 * _K + j_island_]]
                        )
                        n_alphas_i = sh_n_alphas[j_island_]
                        j_row_start = constraint_state.island.row_slices.start[j_island, i_b]
                        j_row_end = j_row_start + constraint_state.island.row_slices.n[j_island, i_b]
                        j_row_range_start = func_list_range_start(
                            constraint_state.island.row_id, j_row_start, j_row_end, i_b
                        )
                        i_row_ = tid
                        while i_row_ < j_row_end - j_row_start:
                            i_row = func_list_item(
                                constraint_state.island.row_id,
                                j_row_start + i_row_,
                                j_row_start,
                                j_row_range_start,
                                i_b,
                            )
                            terms, kinks_row = func_row_alpha_terms(
                                i_row,
                                i_b,
                                n_alphas_i,
                                n_rows_equality,
                                i_row_contact,
                                i_row_cone_end,
                                row_alphas,
                                constraint_state,
                                rigid_config,
                                row_kind=0,
                            )
                            acc_i = acc_i + terms
                            kinks_i = qd.min(kinks_i, kinks_row)
                            i_row_ = i_row_ + _K
                        for k in qd.static(range(9)):
                            total = su.qd_block_sum(acc_i[k])
                            if tid == j_island_:
                                sh_acc[k * _K + tid] = total
                        if qd.static(rigid_config.enable_signorini_contact):
                            for k in qd.static(range(3)):
                                total_kink = su.qd_block_min(kinks_i[k])
                                if tid == j_island_:
                                    sh_kinks[k * _K + tid] = total_kink
                qd.simt.block.sync()
            else:
                for j_chunk_ in range((i_row_end - i_row_start + _K - 1) // _K):
                    i_row_ = j_chunk_ * _K + tid
                    j_island_ = -1
                    terms = qd.Vector.zero(gs.qd_float, 9)
                    kinks_row = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
                    if i_row_ < i_row_end - i_row_start:
                        i_row = func_list_item(
                            constraint_state.island.row_id, i_row_start + i_row_, i_row_start, i_row_range_start, i_b
                        )
                        j_island_ = 0
                        if n_group > 1:
                            j_island_ = constraint_state.island.rows_island_idx[i_row, i_b] - i_island_start
                        if sh_pending[j_island_] != 0:
                            row_alphas = qd.Vector(
                                [sh_alphas[j_island_], sh_alphas[_K + j_island_], sh_alphas[2 * _K + j_island_]]
                            )
                            terms, kinks_row = func_row_alpha_terms(
                                i_row,
                                i_b,
                                sh_n_alphas[j_island_],
                                n_rows_equality,
                                i_row_contact,
                                i_row_cone_end,
                                row_alphas,
                                constraint_state,
                                rigid_config,
                                row_kind=0,
                            )
                    j_island_prev_, j_island_next_ = su.qd_slot_neighbors(tid, j_island_)
                    for k in qd.static(range(9)):
                        su.qd_segment_add(tid, j_island_, j_island_prev_, j_island_next_, k * _K, terms[k], sh_acc)
                    if qd.static(rigid_config.enable_signorini_contact):
                        for k in qd.static(range(3)):
                            su.qd_segment_min(
                                tid, j_island_, j_island_prev_, j_island_next_, k * _K, kinks_row[k], sh_kinks
                            )
                    qd.simt.block.sync()
            if is_pending:
                acc = qd.Vector.zero(gs.qd_float, 9)
                kinks = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
                for k in qd.static(range(9)):
                    acc[k] = sh_acc[k * _K + tid]
                if qd.static(rigid_config.enable_signorini_contact):
                    for k in qd.static(range(3)):
                        kinks[k] = sh_kinks[k * _K + tid]
                (
                    phase,
                    n_alphas,
                    alphas,
                    p1,
                    p2,
                    p2update,
                    direction,
                    ls_it,
                    res_alpha,
                    improvement,
                    ls_result,
                ) = func_ls_state_advance(
                    n_alphas,
                    acc,
                    kinks,
                    alphas,
                    phase,
                    p1,
                    p2,
                    p2update,
                    direction,
                    ls_it,
                    gtol,
                    base_1,
                    base_2,
                    p0_deriv_0,
                    p0_deriv_1,
                    kink_0,
                    rigid_info,
                )
            qd.simt.block.sync()
            is_pending = phase >= 0 and phase < 3
            sh_pending[tid] = is_pending
            sh_n_alphas[tid] = n_alphas
            for k in qd.static(range(3)):
                sh_alphas[k * _K + tid] = alphas[k]
            for k in qd.static(range(9)):
                sh_acc[k * _K + tid] = 0.0
            if qd.static(rigid_config.enable_signorini_contact):
                for k in qd.static(range(3)):
                    sh_kinks[k * _K + tid] = qd.math.inf
            qd.simt.block.sync()

        # The owner records its island's search, a null step converging the island; then the group's step is applied
        if phase == 3:
            if qd.abs(res_alpha) < rigid_info.EPS[None]:
                res_alpha = 0.0
                constraint_state.island.improved[i_island, i_b] = False
            constraint_state.island.ls_improvement[i_island, i_b] = improvement
        sh_alpha[tid] = res_alpha
        qd.simt.block.sync()
        if su.qd_block_any(res_alpha != 0.0):
            is_moved = True
            i_d_ = tid
            while i_d_ < i_d_end - i_d_start:
                i_d = func_list_item(constraint_state.island.dof_id, i_d_start + i_d_, i_d_start, i_d_range_start, i_b)
                j_island_ = 0
                if n_group > 1:
                    j_island_ = constraint_state.island.dofs_island_idx[i_d, i_b] - i_island_start
                alpha = sh_alpha[j_island_]
                constraint_state.qacc[i_d, i_b] = (
                    constraint_state.qacc[i_d, i_b] + constraint_state.search[i_d, i_b] * alpha
                )
                constraint_state.Ma[i_d, i_b] = constraint_state.Ma[i_d, i_b] + constraint_state.mv[i_d, i_b] * alpha
                if qd.static(rigid_config.solver_type == gs.constraint_solver.CG):
                    constraint_state.cg_prev_grad[i_d, i_b] = constraint_state.grad[i_d, i_b]
                    constraint_state.cg_prev_Mgrad[i_d, i_b] = constraint_state.Mgrad[i_d, i_b]
                i_d_ = i_d_ + _K
            i_row_ = tid
            while i_row_ < i_row_end - i_row_start:
                i_row = func_list_item(
                    constraint_state.island.row_id, i_row_start + i_row_, i_row_start, i_row_range_start, i_b
                )
                j_island_ = 0
                if n_group > 1:
                    j_island_ = constraint_state.island.rows_island_idx[i_row, i_b] - i_island_start
                alpha = sh_alpha[j_island_]
                constraint_state.Jaref[i_row, i_b] = (
                    constraint_state.Jaref[i_row, i_b] + constraint_state.jv[i_row, i_b] * alpha
                )
                i_row_ = i_row_ + _K
        qd.simt.block.sync()
    return is_moved


@qd.func
def func_exit_islands_coop_per_env(
    i_b: int,
    tid: int,
    sh_acc,
    sh_pending,
    sh_alpha,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    certify: qd.template(),
):
    """Convergence test, or under certify the warm-start certificate, of every island of one env by its block.

    Islands come in groups of _K as in func_linesearch_islands_coop_per_env: the exit terms are reduced per island over
    the group's dofs into sh_acc, the owner lane decides, then the search direction of every dof follows its island,
    whose decision and conjugate coefficient it reads from sh_pending and sh_alpha.

    Returns whether any island iterates on.
    """
    _K = qd.static(32)
    n_islands = constraint_state.island.n_islands[i_b]
    improved_any = False
    for i_chunk_ in range((n_islands + _K - 1) // _K):
        i_island_start = i_chunk_ * _K
        n_group = qd.min(n_islands - i_island_start, _K)
        i_island_end = i_island_start + n_group
        i_d_start = constraint_state.island.dof_slices.start[i_island_start, i_b]
        i_d_end = (
            constraint_state.island.dof_slices.start[i_island_end - 1, i_b]
            + constraint_state.island.dof_slices.n[i_island_end - 1, i_b]
        )
        i_d_range_start = func_group_dof_range_start(
            i_b, tid, i_island_start, n_group, i_d_start, i_d_end, constraint_state
        )
        i_island = i_island_start + tid
        is_active = False
        if tid < n_group:
            is_active = constraint_state.island.improved[i_island, i_b]
        for k in qd.static(range(7)):
            sh_acc[k * _K + tid] = 0.0
        qd.simt.block.sync()
        for j_chunk_ in range((i_d_end - i_d_start + _K - 1) // _K):
            i_d_ = j_chunk_ * _K + tid
            j_island_ = -1
            terms = qd.Vector.zero(gs.qd_float, 7)
            if i_d_ < i_d_end - i_d_start:
                i_d = func_list_item(constraint_state.island.dof_id, i_d_start + i_d_, i_d_start, i_d_range_start, i_b)
                j_island_ = 0
                if n_group > 1:
                    j_island_ = constraint_state.island.dofs_island_idx[i_d, i_b] - i_island_start
                if constraint_state.island.improved[i_island_start + j_island_, i_b]:
                    terms = func_dof_exit_terms(i_d, i_b, constraint_state, rigid_config)
            j_island_prev_, j_island_next_ = su.qd_slot_neighbors(tid, j_island_)
            for k in qd.static(range(7)):
                su.qd_segment_add(tid, j_island_, j_island_prev_, j_island_next_, k * _K, terms[k], sh_acc)
            qd.simt.block.sync()
        improved = False
        cg_beta = gs.qd_float(0.0)
        if is_active:
            terms = qd.Vector.zero(gs.qd_float, 7)
            for k in qd.static(range(7)):
                terms[k] = sh_acc[k * _K + tid]
            inertia = constraint_state.island.inertia[i_island, i_b]
            if qd.static(certify):
                improved = not func_certify_decision(terms, inertia, rigid_info, rigid_config)
            else:
                improved, cg_beta = func_exit_decision(
                    terms, constraint_state.island.ls_improvement[i_island, i_b], inertia, rigid_info, rigid_config
                )
            constraint_state.island.improved[i_island, i_b] = improved
        qd.simt.block.sync()
        sh_pending[tid] = improved
        sh_alpha[tid] = cg_beta
        qd.simt.block.sync()
        if su.qd_block_any(improved):
            improved_any = True
            if qd.static(not certify):
                i_d_ = tid
                while i_d_ < i_d_end - i_d_start:
                    i_d = func_list_item(
                        constraint_state.island.dof_id, i_d_start + i_d_, i_d_start, i_d_range_start, i_b
                    )
                    j_island_ = 0
                    if n_group > 1:
                        j_island_ = constraint_state.island.dofs_island_idx[i_d, i_b] - i_island_start
                    if sh_pending[j_island_] != 0:
                        if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
                            constraint_state.search[i_d, i_b] = -constraint_state.Mgrad[i_d, i_b]
                        else:
                            constraint_state.search[i_d, i_b] = (
                                -constraint_state.Mgrad[i_d, i_b]
                                + sh_alpha[j_island_] * constraint_state.search[i_d, i_b]
                            )
                    i_d_ = i_d_ + _K
        qd.simt.block.sync()
    return improved_any
