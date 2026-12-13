"""Per-island Newton / CG iteration of the rigid constraint solver, every island of an env advancing in lockstep.

The island partition (see island.py) makes the mass matrix, the Jacobian and hence the cost block-diagonal, so each
island owns a line search, a convergence test and a search direction of its own, measured against the trace of its own
mass block (IslandState.inertia in constraint/data.py), and a converged island stands still while the others iterate.
The monolith arm (one thread per env) takes the islands one after the other, each search sweeping its own dofs and rows
through the island-ordered dofs_idx / rows_idx lists with its state in registers. The decomposed arm runs the islands
of a chunk of BLOCK_DIM in lockstep with the lanes of the env's block, sweeping the range of those lists that the chunk
spans BLOCK_DIM items at a time and reducing each chunk of items by island with a segmented subgroup sum whose segment
tail is the single writer of its island's slot, so the accumulation order is that of the chunks whatever the lanes do.
A range of either list holding consecutive indices (every island of a single-island env, a chunk of whole trees in tree
order) is swept by offset without reading the list, see func_list_range_start in abd/misc.py.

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
def func_chunk_dof_range_start(
    i_b: int,
    tid: int,
    i_island_start: int,
    n_islands_chunk: int,
    i_d_start: int,
    i_d_end: int,
    constraint_state: ConstraintState,
):
    """First dof of a chunk of islands whose dof lists, laid end to end, hold consecutive dofs, -1 otherwise.

    Every island of the chunk is in build order (dof_range_start) and the whole range consecutive, decided by all the
    lanes.
    """
    is_in_order = True
    if tid < n_islands_chunk:
        is_in_order = constraint_state.island.dof_range_start[i_island_start + tid, i_b] >= 0
    i_d_range_start = -1
    if su.qd_block_all(is_in_order):
        i_d_range_start = func_list_range_start(constraint_state.island.dofs_idx, i_d_start, i_d_end, i_b)
    return i_d_range_start


# ======================================================================================================================
# ================================================== Per-item terms ===================================================
# ======================================================================================================================


@qd.func
def func_row_pt0_terms(
    i_row: int,
    i_b: int,
    ne: int,
    nef: int,
    ncone: int,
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
    kink0 = gs.qd_float(qd.math.inf)
    if qd.static(row_kind in (0, 1)):
        is_equality_row = True
        if qd.static(row_kind == 0):
            is_equality_row = i_row < ne
        if is_equality_row:
            Jaref = constraint_state.Jaref[i_row, i_b]
            jv = constraint_state.jv[i_row, i_b]
            efc_D = constraint_state.efc_D[i_row, i_b]
            terms[0] = efc_D * (jv * Jaref)
            terms[1] = efc_D * (0.5 * jv * jv)
            terms[2] = terms[0]
            terms[3] = terms[1]
    if qd.static(row_kind != 1):
        terms_alpha, kinks_alpha = func_row_alpha_terms(
            i_row, i_b, 1, ne, nef, ncone, qd.Vector.zero(gs.qd_float, 3), constraint_state, rigid_config, row_kind
        )
        terms[2] = terms[2] + terms_alpha[1]
        terms[3] = terms[3] + terms_alpha[2]
        kink0 = kinks_alpha[0]
    if qd.static(rigid_config.enable_signorini_contact):
        terms[4] = qd.abs(terms[2])
    return terms, kink0


@qd.func
def func_row_alpha_terms(
    i_row: int,
    i_b: int,
    n_alphas: int,
    ne: int,
    nef: int,
    ncone: int,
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

    Returns the triples as one vector, candidate i at [3 * i, 3 * i + 3), zero past n_alphas, and the next regime change
    of the row beyond each candidate (see func_cone_head_kinks), infinite for every row that is no elliptic cone head
    under 'signorini', whose cost alone has kinks.
    """
    CONE_DIM = qd.static(rigid_config.rows_per_contact)
    terms = qd.Vector.zero(gs.qd_float, 9)
    kinks = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
    if qd.static(row_kind in (0, 2)):
        is_friction_row = True
        if qd.static(row_kind == 0):
            is_friction_row = ne <= i_row and i_row < nef
        if is_friction_row:
            Jaref = constraint_state.Jaref[i_row, i_b]
            jv = constraint_state.jv[i_row, i_b]
            efc_D = constraint_state.efc_D[i_row, i_b]
            floss = constraint_state.efc_frictionloss[i_row, i_b]
            diag = constraint_state.diag[i_row, i_b]
            coef_0 = efc_D * (0.5 * Jaref * Jaref)
            coef_1 = efc_D * (jv * Jaref)
            coef_2 = efc_D * (0.5 * jv * jv)
            bound = diag * floss
            is_neg0 = Jaref <= -bound
            is_pos0 = Jaref >= bound
            cost0 = coef_0
            if is_neg0 or is_pos0:
                cost0 = is_neg0 * floss * (-0.5 * bound - Jaref) + is_pos0 * floss * (-0.5 * bound + Jaref)
            for i in qd.static(range(3)):
                if i < n_alphas:
                    Jaref_i = Jaref + alphas[i] * jv
                    is_neg = Jaref_i <= -bound
                    is_pos = Jaref_i >= bound
                    coef_0_i, coef_1_i, coef_2_i = coef_0, coef_1, coef_2
                    if is_neg or is_pos:
                        coef_0_i = is_neg * floss * (-0.5 * bound - Jaref) + is_pos * floss * (-0.5 * bound + Jaref)
                        coef_1_i = is_neg * (-floss * jv) + is_pos * (floss * jv)
                        coef_2_i = 0.0
                    terms[3 * i] = coef_0_i - cost0
                    terms[3 * i + 1] = coef_1_i
                    terms[3 * i + 2] = coef_2_i
    if qd.static(rigid_config.enable_elliptic_friction and row_kind in (0, 3)):
        is_cone_head = True
        if qd.static(row_kind == 0):
            is_cone_head = nef <= i_row and i_row < ncone and (i_row - nef) % CONE_DIM == 0
        if is_cone_head:
            rows_efc_D, rows_friction, mu, rows_jaref, latch = constraint_solver._func_cone_head_load(
                i_row, i_b, constraint_state, rigid_config
            )
            rows_jv = qd.Vector.zero(gs.qd_float, CONE_DIM)
            for i in qd.static(range(CONE_DIM)):
                rows_jv[i] = constraint_state.jv[i_row + i, i_b]
            for i in qd.static(range(3)):
                if i < n_alphas:
                    alpha_i = alphas[i]
                    cost_diff, dcost, d2cost = constraint_solver._func_cone_cost_diff_along_alpha(
                        rows_jaref, rows_jv, alpha_i, rows_efc_D, mu, rows_friction, latch, rigid_config
                    )
                    terms[3 * i] = cost_diff - dcost * alpha_i + 0.5 * d2cost * alpha_i * alpha_i
                    terms[3 * i + 1] = dcost - d2cost * alpha_i
                    terms[3 * i + 2] = 0.5 * d2cost
            if qd.static(rigid_config.enable_signorini_contact):
                kinks = func_cone_head_kinks(
                    n_alphas, rows_jaref, rows_jv, rows_efc_D, rows_friction, latch, alphas, rigid_config
                )
    if qd.static(row_kind in (0, 4)):
        is_contact_row = True
        if qd.static(row_kind == 0):
            is_contact_row = i_row >= ncone
        if is_contact_row:
            Jaref = constraint_state.Jaref[i_row, i_b]
            jv = constraint_state.jv[i_row, i_b]
            efc_D = constraint_state.efc_D[i_row, i_b]
            coef_0 = efc_D * (0.5 * Jaref * Jaref)
            coef_1 = efc_D * (jv * Jaref)
            coef_2 = efc_D * (0.5 * jv * jv)
            is_active0 = gs.qd_bool(Jaref < 0)
            for i in qd.static(range(3)):
                if i < n_alphas:
                    is_active = gs.qd_bool(Jaref + alphas[i] * jv < 0)
                    terms[3 * i] = coef_0 * is_active - coef_0 * is_active0
                    terms[3 * i + 1] = coef_1 * is_active
                    terms[3 * i + 2] = coef_2 * is_active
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
    FRICTION_BLOCKS = qd.static(constraint_solver._friction_blocks(rigid_config))
    # The steps of every regime change along the direction: the root of the normal row, then the two roots of each
    # friction block, infinite where the row or block never crosses
    roots = qd.Vector([qd.math.inf] * qd.static(1 + 2 * len(FRICTION_BLOCKS)), dt=gs.qd_float)
    if qd.abs(rows_jv[0]) > 0.0:
        roots[0] = -rows_jaref[0] / rows_jv[0]
    for i_row_start, width in qd.static(FRICTION_BLOCKS):
        # D^2 T(alpha)^2 = radius^2 with T(alpha)^2 = coef_2 alpha^2 + 2 coef_1 alpha + coef_0
        coef_2 = gs.qd_float(0.0)
        coef_1 = gs.qd_float(0.0)
        coef_0 = gs.qd_float(0.0)
        for i in qd.static(range(i_row_start, i_row_start + width)):
            coef_2 = coef_2 + rows_jv[i] ** 2
            coef_1 = coef_1 + rows_jaref[i] * rows_jv[i]
            coef_0 = coef_0 + rows_jaref[i] ** 2
        coef_0 = coef_0 - (rows_friction[i_row_start] * latch / rows_efc_D[i_row_start]) ** 2
        discriminant = coef_1 * coef_1 - coef_2 * coef_0
        if coef_2 > 0.0 and discriminant >= 0.0:
            # Roots root_factor / coef_2 and coef_0 / root_factor, root_factor = -(coef_1 + sign(coef_1) sqrt(disc)): a
            # tangential direction so small that coef_2 vanishes to rounding keeps its crossing near -coef_0 /
            # (2 coef_1) as the second root instead of losing both
            root_factor = -(coef_1 + qd.sqrt(discriminant)) if coef_1 >= 0.0 else -(coef_1 - qd.sqrt(discriminant))
            if qd.abs(root_factor) > 0.0:
                i = qd.static(1 + 2 * FRICTION_BLOCKS.index((i_row_start, width)))
                roots[i] = root_factor / coef_2
                roots[i + 1] = coef_0 / root_factor
    kinks = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
    for i in qd.static(range(roots.n)):
        for j in qd.static(range(3)):
            if j < n_alphas and roots[i] > alphas[j] and roots[i] < kinks[j]:
                kinks[j] = roots[i]
    return kinks


@qd.func
def func_dof_pt0_terms(
    i_d: int, i_b: int, dyn_state: DynState, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Per-dof terms of the line search initialization along the search direction.

    The vector holds the squared search direction, the squared gradient, the Gauss (unconstrained) linear and quadratic
    coefficients, and under 'signorini' the magnitude of the linear terms, which sets the rounding scale of the
    derivative along the direction (see func_ls_state_init).
    """
    p = constraint_state.search[i_d, i_b]
    p_Ma = p * constraint_state.Ma[i_d, i_b]
    p_qf_smooth = p * dyn_state.dofs.qf_smooth[i_d, i_b]
    terms = qd.Vector(
        [p * p, constraint_state.grad[i_d, i_b] ** 2, p_Ma - p_qf_smooth, 0.5 * p * constraint_state.mv[i_d, i_b], 0.0]
    )
    if qd.static(rigid_config.enable_signorini_contact):
        terms[4] = qd.abs(p_Ma) + qd.abs(p_qf_smooth)
    return terms


@qd.func
def func_dof_exit_terms(i_d: int, i_b: int, constraint_state: ConstraintState, rigid_config: qd.template()):
    """Per-dof terms of the convergence test (see func_exit_decision).

    The squared gradient, the descent grad . Mgrad, and for CG the Hager-Zhang products (d . dgrad, dgrad . dMgrad,
    dgrad . Mgrad, d . grad, |d|^2) of the search direction d and the changes dgrad, dMgrad since the last iteration.
    """
    grad = constraint_state.grad[i_d, i_b]
    Mgrad = constraint_state.Mgrad[i_d, i_b]
    terms = qd.Vector.zero(gs.qd_float, 7)
    terms[0] = grad * grad
    terms[1] = grad * Mgrad
    if qd.static(rigid_config.solver_type == gs.constraint_solver.CG):
        search = constraint_state.search[i_d, i_b]
        dgrad = grad - constraint_state.cg_grad_prev[i_d, i_b]
        dMgrad = Mgrad - constraint_state.cg_Mgrad_prev[i_d, i_b]
        terms[2] = search * dgrad
        terms[3] = dgrad * dMgrad
        terms[4] = dgrad * Mgrad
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
    kink0: float,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Initialize one island's line search from its initialization sums over its dofs (see func_dof_pt0_terms) and over
    its rows (see func_row_pt0_terms), on the island's own inertia scale.

    The first trial step is the Newton step of the quadratic model at alpha = 0, capped at kink0, the nearest step at
    which a cone row changes regime (see func_row_alpha_terms): past it the model no longer describes the cost, and a
    trial far beyond it costs the search a bisection back to the kink.

    Returns the phase (3 with status 1 for a vanishing search direction), the gradient tolerance, the constant
    coefficients of every evaluation, the derivatives at alpha = 0 and the first trial step.
    """
    EPS = rigid_info.EPS[None]
    search_norm = qd.sqrt(sums_dofs[0])
    # The mass scale of the convergence tests, see func_exit_decision
    scale = inertia
    ls_ratio = rigid_info.tolerance[None] * rigid_info.ls_tolerance[None]
    LS_NOISE_RATIO = qd.static(10.0)
    if qd.static(not rigid_config.enable_mujoco_compatibility):
        # The gradient norm carries the scale: the line search tolerance then follows the residual left to reduce
        # rather than the inertia, which a solve far from convergence would let dominate.
        scale = qd.sqrt(sums_dofs[1])
        ls_ratio = qd.max(ls_ratio, LS_NOISE_RATIO * EPS)
    gtol = ls_ratio * search_norm * scale
    if qd.static(rigid_config.enable_signorini_contact):
        # The derivative is a sum of terms that cancel near convergence: below their rounding noise it reads as zero, so
        # a tolerance under that noise is never met and the search only stops at its budget.
        gtol = qd.max(gtol, LS_NOISE_RATIO * EPS * (sums_dofs[4] + sums_rows[4]))
    base_1 = sums_dofs[2] + sums_rows[0]
    base_2 = sums_dofs[3] + sums_rows[1]
    pt0_dcost = sums_dofs[2] + sums_rows[2]
    pt0_d2cost = 2.0 * (sums_dofs[3] + sums_rows[3])
    if pt0_d2cost <= 0.0:
        pt0_d2cost = EPS
    phase = 0
    ls_result = 0
    alpha_0 = qd.min(-pt0_dcost / pt0_d2cost, kink0)
    if search_norm < EPS:
        phase = 3
        ls_result = 1
        alpha_0 = 0.0
    return phase, ls_result, gtol, base_1, base_2, pt0_dcost, pt0_d2cost, alpha_0


@qd.func
def func_bracket_third_candidate(pt1_alpha: float, pt1_kink: float, pt2_alpha: float, pt2_kink: float):
    """Third candidate of a refinement round between the bracket points: the first regime change inside the bracket,
    read off its lower point, else the midpoint."""
    alpha_lo = qd.min(pt1_alpha, pt2_alpha)
    alpha_hi = qd.max(pt1_alpha, pt2_alpha)
    kink = pt1_kink
    if pt2_alpha < pt1_alpha:
        kink = pt2_kink
    candidate = 0.5 * (alpha_lo + alpha_hi)
    if kink > alpha_lo and kink < alpha_hi:
        candidate = kink
    return candidate


@qd.func
def func_ls_state_advance(
    n_alphas: int,
    sums_alphas: qd.types.vector(9),
    kinks: qd.types.vector(3),
    alphas: qd.types.vector(3),
    phase: int,
    pt1: qd.types.vector(5),
    pt2: qd.types.vector(5),
    is_pt2_updated: int,
    direction: int,
    n_ls_iters: int,
    gtol: float,
    base_1: float,
    base_2: float,
    pt0_dcost: float,
    pt0_d2cost: float,
    kink0: float,
    rigid_info: RigidInfo,
):
    """Advance one island's line search by one transition from the accumulated terms of its pending candidates.

    sums_alphas holds the terms of the n_alphas pending candidates alphas, pt1 and pt2 the bracket points carried
    between rounds as (alpha, cost, first and second derivative, next regime change beyond alpha), kinks the next regime
    change beyond each candidate and kink0 the one beyond alpha = 0 (see func_row_alpha_terms). A walk step stops at
    the regime change ahead of its point and the refinement's third candidate is the first regime change inside the
    bracket, else its midpoint, so every round crosses one piece of the cost.

    Returns the new phase, candidate count and candidates, bracket points, flags and evaluation count, and once done
    the accepted step, its improvement and the status code.
    """
    EPS = rigid_info.EPS[None]
    max_ls_iters = rigid_info.ls_iterations[None]
    costs = qd.Vector.zero(gs.qd_float, 3)
    dcosts = qd.Vector.zero(gs.qd_float, 3)
    d2costs = qd.Vector.zero(gs.qd_float, 3)
    for i in qd.static(range(3)):
        alpha_i = alphas[i]
        coef_1 = base_1 + sums_alphas[3 * i + 1]
        coef_2 = base_2 + sums_alphas[3 * i + 2]
        costs[i] = alpha_i * alpha_i * coef_2 + alpha_i * coef_1 + sums_alphas[3 * i]
        dcosts[i] = 2.0 * alpha_i * coef_2 + coef_1
        d2costs[i] = 2.0 * coef_2
        if d2costs[i] <= 0.0:
            d2costs[i] = EPS
    n_ls_iters = n_ls_iters + n_alphas

    pt1_alpha, pt1_cost, pt1_dcost, pt1_d2cost, pt1_kink = pt1[0], pt1[1], pt1[2], pt1[3], pt1[4]
    pt2_alpha, pt2_cost, pt2_dcost, pt2_d2cost, pt2_kink = pt2[0], pt2[1], pt2[2], pt2[3], pt2[4]
    alphas_next = qd.Vector.zero(gs.qd_float, 3)
    alpha_accepted = gs.qd_float(0.0)
    cost_accepted = gs.qd_float(0.0)
    ls_result = 0
    is_done = False
    is_walking = False

    if phase == 0:
        pt1_alpha, pt1_cost, pt1_dcost, pt1_d2cost, pt1_kink = alphas[0], costs[0], dcosts[0], d2costs[0], kinks[0]
        # Costs are shifted deltas from alpha = 0 (see ls_improvement in constraint/data.py): a positive one means no
        # improvement over alpha = 0, which takes its place.
        if pt1_cost > 0.0:
            pt1_alpha = 0.0
            pt1_cost = 0.0
            pt1_dcost = pt0_dcost
            pt1_d2cost = pt0_d2cost
            pt1_kink = kink0
        if qd.abs(pt1_dcost) < gtol:
            if qd.abs(pt1_alpha) < EPS:
                ls_result = 2
            alpha_accepted = pt1_alpha
            cost_accepted = pt1_cost
            is_done = True
        else:
            direction = (pt1_dcost < 0) * 2 - 1
            is_pt2_updated = 0
            pt2_alpha, pt2_cost, pt2_dcost, pt2_d2cost, pt2_kink = pt1_alpha, pt1_cost, pt1_dcost, pt1_d2cost, pt1_kink
            is_walking = True
    elif phase == 1:
        pt1_alpha, pt1_cost, pt1_dcost, pt1_d2cost, pt1_kink = alphas[0], costs[0], dcosts[0], d2costs[0], kinks[0]
        if qd.abs(pt1_dcost) < gtol:
            alpha_accepted = pt1_alpha
            cost_accepted = pt1_cost
            is_done = True
        else:
            is_walking = True
    else:
        alpha_best = gs.qd_float(0.0)
        cost_best = gs.qd_float(0.0)
        has_best = False
        for i in qd.static(range(3)):
            if qd.abs(dcosts[i]) < gtol and (not has_best or costs[i] < cost_best):
                alpha_best = alphas[i]
                cost_best = costs[i]
                has_best = True
        if has_best:
            alpha_accepted = alpha_best
            cost_accepted = cost_best
            is_done = True
        else:
            pt1_status, pt1_alpha, pt1_cost, pt1_dcost, pt1_d2cost, pt1_kink, pt1_alpha_next = (
                constraint_solver.func_update_bracket_no_eval_local(
                    pt1_alpha, pt1_cost, pt1_dcost, pt1_d2cost, pt1_kink, alphas, costs, dcosts, d2costs, kinks
                )
            )
            pt2_status, pt2_alpha, pt2_cost, pt2_dcost, pt2_d2cost, pt2_kink, pt2_alpha_next = (
                constraint_solver.func_update_bracket_no_eval_local(
                    pt2_alpha, pt2_cost, pt2_dcost, pt2_d2cost, pt2_kink, alphas, costs, dcosts, d2costs, kinks
                )
            )
            if pt1_status == 0 and pt2_status == 0:
                if costs[2] >= 0.0:
                    ls_result = 7
                alpha_accepted = alphas[2]
                cost_accepted = costs[2]
                is_done = True
            elif n_ls_iters < max_ls_iters:
                alphas_next[0] = pt1_alpha_next
                alphas_next[1] = pt2_alpha_next
                alphas_next[2] = func_bracket_third_candidate(pt1_alpha, pt1_kink, pt2_alpha, pt2_kink)
            else:
                if pt1_cost <= pt2_cost and pt1_cost < 0.0:
                    ls_result = 4
                    alpha_accepted = pt1_alpha
                    cost_accepted = pt1_cost
                elif pt2_cost <= pt1_cost and pt2_cost < 0.0:
                    ls_result = 4
                    alpha_accepted = pt2_alpha
                    cost_accepted = pt2_cost
                else:
                    ls_result = 5
                is_done = True

    if is_walking:
        # One Newton step along the bracket while the derivative keeps its sign and the budget lasts, then the
        # three-candidate refinement between the two bracket points.
        if pt1_dcost * direction <= -gtol and n_ls_iters < max_ls_iters:
            pt2_alpha, pt2_cost, pt2_dcost, pt2_d2cost, pt2_kink = pt1_alpha, pt1_cost, pt1_dcost, pt1_d2cost, pt1_kink
            is_pt2_updated = 1
            alphas_next[0] = pt1_alpha - pt1_dcost / pt1_d2cost
            if direction > 0:
                alphas_next[0] = qd.min(alphas_next[0], pt1_kink)
            n_alphas = 1
            phase = 1
        elif n_ls_iters >= max_ls_iters:
            ls_result = 3
            alpha_accepted = pt1_alpha
            cost_accepted = pt1_cost
            is_done = True
        elif is_pt2_updated == 0:
            ls_result = 6
            alpha_accepted = pt1_alpha
            cost_accepted = pt1_cost
            is_done = True
        else:
            alphas_next[0] = pt1_alpha - pt1_dcost / pt1_d2cost
            alphas_next[1] = pt1_alpha
            alphas_next[2] = func_bracket_third_candidate(pt1_alpha, pt1_kink, pt2_alpha, pt2_kink)
            n_alphas = 3
            phase = 2

    improvement = -cost_accepted
    if is_done:
        # Status 7: both brackets stalled and the midpoint does not improve on alpha = 0. Reject the step
        if ls_result == 7:
            alpha_accepted = 0.0
            improvement = 0.0
        phase = 3
    pt1_advanced = qd.Vector([pt1_alpha, pt1_cost, pt1_dcost, pt1_d2cost, pt1_kink])
    pt2_advanced = qd.Vector([pt2_alpha, pt2_cost, pt2_dcost, pt2_d2cost, pt2_kink])
    return (
        phase,
        n_alphas,
        alphas_next,
        pt1_advanced,
        pt2_advanced,
        is_pt2_updated,
        direction,
        n_ls_iters,
        alpha_accepted,
        improvement,
        ls_result,
    )


@qd.func
def func_exit_decision(
    terms: qd.types.vector(7), improvement: float, inertia: float, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Convergence test of one island from its exit terms (see func_dof_exit_terms) and its last line search.

    On the island's own inertia scale, a flat gradient or a stalled improvement stops the iteration, and for Newton the
    descent grad . Mgrad must stay above the tolerance. For CG it also returns the Hager-Zhang conjugate coefficient.
    """
    tol_scaled = inertia * rigid_info.tolerance[None]
    grad_norm = qd.sqrt(terms[0])
    descent = terms[1]
    is_flat = grad_norm <= tol_scaled
    is_stalled = improvement > 0.0 and improvement < tol_scaled
    is_improved = not (is_flat or is_stalled)
    if qd.static(rigid_config.enable_signorini_contact):
        is_improved = not (is_flat and 0.5 * descent <= tol_scaled)
    elif qd.static(
        rigid_config.solver_type == gs.constraint_solver.Newton and not rigid_config.enable_mujoco_compatibility
    ):
        # TODO: Remove the MuJoCo compatibility gate once on MuJoCo 3.11, which carries this criterion natively
        is_improved = is_improved and qd.max(0.5 * descent, 0.0) >= tol_scaled
    cg_beta = gs.qd_float(0.0)
    if qd.static(rigid_config.solver_type == gs.constraint_solver.CG):
        d_dot_dgrad = terms[2]
        if is_improved and d_dot_dgrad >= rigid_info.EPS[None]:
            beta_hz = (terms[4] - 2.0 * (terms[3] / d_dot_dgrad) * terms[5]) / d_dot_dgrad
            eta_k = -1.0 / qd.max(rigid_info.EPS[None], qd.sqrt(terms[6]) * qd.min(gs.qd_float(0.01), grad_norm))
            cg_beta = qd.max(eta_k, beta_hz)
    return is_improved, cg_beta


@qd.func
def func_certify_decision(
    terms: qd.types.vector(7), inertia: float, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Warm-start certificate of one island from its exit terms.

    The warm-started acceleration is kept as the solution when its Newton decrement and, for Newton or the Signorini
    contact, its gradient norm sit below the tolerance.
    """
    tol_scaled = inertia * rigid_info.tolerance[None]
    is_converged = qd.max(0.5 * terms[1], 0.0) < tol_scaled
    if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton or rigid_config.enable_signorini_contact):
        is_converged = is_converged and qd.sqrt(terms[0]) <= tol_scaled
    return is_converged


# ======================================================================================================================
# ================================================ Monolith arm (serial) ==============================================
# ======================================================================================================================


@qd.func
def func_mv_jv_dense_per_env(i_b: int, constraint_state: ConstraintState, rigid_info: RigidInfo):
    """mv = M @ search over the mass blocks and jv = J @ search over every row and dof of one env, the dense read of an
    env whose single island spans it (see is_single_island), whose loads carry no dependent index."""
    n_dofs = constraint_state.search.shape[0]
    for i_d in range(n_dofs):
        mv = gs.qd_float(0.0)
        for j_d in range(rigid_info.dofs_mass_block_start[i_d], rigid_info.dofs_mass_block_end[i_d]):
            mv = mv + rigid_info.mass_mat[i_d, j_d, i_b] * constraint_state.search[j_d, i_b]
        constraint_state.mv[i_d, i_b] = mv
    for i_row in range(constraint_state.n_rows[i_b]):
        jv = gs.qd_float(0.0)
        for i_d in range(n_dofs):
            jv = jv + constraint_state.jac[i_row, i_d, i_b] * constraint_state.search[i_d, i_b]
        constraint_state.jv[i_row, i_b] = jv


@qd.func
def func_mv_jv_islands_per_env(
    i_b: int, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """mv = M @ search and jv = J @ search of the islands of one env still iterating, so the cost follows the islands'
    sizes."""
    for i_island in range(constraint_state.island.n_islands[i_b]):
        if constraint_state.island.is_improved[i_island, i_b]:
            n_dofs_island = constraint_state.island.dof_slices.n_items[i_island, i_b]
            i_d_start = constraint_state.island.dof_slices.start[i_island, i_b]
            i_d_end = i_d_start + n_dofs_island
            i_d_range_start = constraint_state.island.dof_range_start[i_island, i_b]
            # Without the sparse solve, a row of an island whose dofs are consecutive is read densely over the island's
            # dof range (zero outside its support), whose loads carry no dependent index. The sparse solve reads every
            # row over its support, which is short against the island it belongs to.
            is_dense_read = False
            if qd.static(not rigid_config.sparse_solve):
                is_dense_read = i_d_range_start >= 0
            for i_d_ in range(i_d_end - i_d_start):
                i_d = func_list_item(constraint_state.island.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                mv = gs.qd_float(0.0)
                for j_d in range(rigid_info.dofs_mass_block_start[i_d], rigid_info.dofs_mass_block_end[i_d]):
                    mv = mv + rigid_info.mass_mat[i_d, j_d, i_b] * constraint_state.search[j_d, i_b]
                constraint_state.mv[i_d, i_b] = mv
            i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
            i_row_end = i_row_start + constraint_state.island.row_slices.n_items[i_island, i_b]
            i_row_range_start = func_list_range_start(constraint_state.island.rows_idx, i_row_start, i_row_end, i_b)
            for i_row_ in range(i_row_end - i_row_start):
                i_row = func_list_item(constraint_state.island.rows_idx, i_row_, i_row_start, i_row_range_start, i_b)
                jv = gs.qd_float(0.0)
                if is_dense_read:
                    for i_d in range(i_d_range_start, i_d_range_start + n_dofs_island):
                        jv = jv + constraint_state.jac[i_row, i_d, i_b] * constraint_state.search[i_d, i_b]
                else:
                    for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                        i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                        jv = jv + constraint_state.jac[i_row, i_d, i_b] * constraint_state.search[i_d, i_b]
                constraint_state.jv[i_row, i_b] = jv


@qd.func
def func_row_pt0_sums_by_class_per_env(
    i_b: int,
    tid: int,
    stride: int,
    ne: int,
    nef: int,
    ncone: int,
    n_rows: int,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    """Sum the initialization terms of every stride-th row of each row class of one env, from row tid.

    The terms are those of func_row_pt0_terms, summed class by class over the rows read by index, with the nearest of
    their regime changes beyond alpha = 0. The env's one island holds every row in row order.
    """
    CONE_DIM = qd.static(rigid_config.rows_per_contact)
    sums_rows = qd.Vector.zero(gs.qd_float, 5)
    kink0 = gs.qd_float(qd.math.inf)
    i_row = tid
    while i_row < ne:
        terms, _kink = func_row_pt0_terms(i_row, i_b, ne, nef, ncone, constraint_state, rigid_config, row_kind=1)
        sums_rows = sums_rows + terms
        i_row = i_row + stride
    i_row = ne + tid
    while i_row < nef:
        terms, _kink = func_row_pt0_terms(i_row, i_b, ne, nef, ncone, constraint_state, rigid_config, row_kind=2)
        sums_rows = sums_rows + terms
        i_row = i_row + stride
    if qd.static(rigid_config.enable_elliptic_friction):
        i_cone = tid
        while i_cone < (ncone - nef) // CONE_DIM:
            terms, kink = func_row_pt0_terms(
                nef + i_cone * CONE_DIM, i_b, ne, nef, ncone, constraint_state, rigid_config, row_kind=3
            )
            sums_rows = sums_rows + terms
            kink0 = qd.min(kink0, kink)
            i_cone = i_cone + stride
    i_row = ncone + tid
    while i_row < n_rows:
        terms, _kink = func_row_pt0_terms(i_row, i_b, ne, nef, ncone, constraint_state, rigid_config, row_kind=4)
        sums_rows = sums_rows + terms
        i_row = i_row + stride
    return sums_rows, kink0


@qd.func
def func_row_alpha_sums_by_class_per_env(
    i_b: int,
    tid: int,
    stride: int,
    n_alphas: int,
    ne: int,
    nef: int,
    ncone: int,
    n_rows: int,
    alphas: qd.types.vector(3),
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    """Sum the candidate terms of every stride-th row of each row class of one env, from row tid.

    The terms are those of func_row_alpha_terms, summed class by class over the rows read by index as in
    func_row_pt0_sums_by_class_per_env, with the nearest of their regime changes beyond each candidate.
    """
    CONE_DIM = qd.static(rigid_config.rows_per_contact)
    sums_alphas = qd.Vector.zero(gs.qd_float, 9)
    kinks = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
    i_row = ne + tid
    while i_row < nef:
        terms, _kinks = func_row_alpha_terms(
            i_row, i_b, n_alphas, ne, nef, ncone, alphas, constraint_state, rigid_config, row_kind=2
        )
        sums_alphas = sums_alphas + terms
        i_row = i_row + stride
    if qd.static(rigid_config.enable_elliptic_friction):
        i_cone = tid
        while i_cone < (ncone - nef) // CONE_DIM:
            terms, kinks_row = func_row_alpha_terms(
                nef + i_cone * CONE_DIM,
                i_b,
                n_alphas,
                ne,
                nef,
                ncone,
                alphas,
                constraint_state,
                rigid_config,
                row_kind=3,
            )
            sums_alphas = sums_alphas + terms
            kinks = qd.min(kinks, kinks_row)
            i_cone = i_cone + stride
    i_row = ncone + tid
    while i_row < n_rows:
        terms, _kinks = func_row_alpha_terms(
            i_row, i_b, n_alphas, ne, nef, ncone, alphas, constraint_state, rigid_config, row_kind=4
        )
        sums_alphas = sums_alphas + terms
        i_row = i_row + stride
    return sums_alphas, kinks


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
    1). Under is_coop the lanes of the env's block share the sweeps, their sums reduced across the block, and every
    lane holds the island's search state. The dofs and rows are read by index, the island holding every one of them in
    order, the CPU skyline path reading the dofs through its reordered list. mv and jv hold M @ search and J @ search
    on entry.

    Returns whether the island moved.
    """
    n_dofs = constraint_state.search.shape[0]
    ne = constraint_state.n_rows_equality[i_b]
    nef = ne + constraint_state.n_rows_frictionloss[i_b]
    ncone = nef
    if qd.static(rigid_config.enable_elliptic_friction):
        ncone = ncone + constraint_state.n_rows_cone[i_b]
    n_rows = constraint_state.n_rows[i_b]

    is_moved = False
    if constraint_state.island.is_improved[0, i_b]:
        sums_dofs = qd.Vector.zero(gs.qd_float, 5)
        i_d_ = tid
        while i_d_ < n_dofs:
            i_d = i_d_
            if qd.static(rigid_config.sparse_solve):
                i_d = constraint_state.island.dofs_idx[i_d_, i_b]
            sums_dofs = sums_dofs + func_dof_pt0_terms(i_d, i_b, dyn_state, constraint_state, rigid_config)
            i_d_ = i_d_ + stride
        sums_rows, kink0 = func_row_pt0_sums_by_class_per_env(
            i_b, tid, stride, ne, nef, ncone, n_rows, constraint_state, rigid_config
        )
        if qd.static(is_coop):
            for i in qd.static(range(5)):
                sums_dofs[i] = su.qd_block_sum(sums_dofs[i])
                sums_rows[i] = su.qd_block_sum(sums_rows[i])
            if qd.static(rigid_config.enable_signorini_contact):
                kink0 = su.qd_block_min(kink0)
        phase, ls_result, gtol, base_1, base_2, pt0_dcost, pt0_d2cost, alpha_0 = func_ls_state_init(
            sums_dofs, sums_rows, constraint_state.island.inertia[0, i_b], kink0, rigid_info, rigid_config
        )
        n_alphas = 1
        alphas = qd.Vector.zero(gs.qd_float, 3)
        alphas[0] = alpha_0
        pt1 = qd.Vector.zero(gs.qd_float, 5)
        pt2 = qd.Vector.zero(gs.qd_float, 5)
        is_pt2_updated = 0
        direction = 0
        n_ls_iters = 1
        alpha_accepted = gs.qd_float(0.0)
        improvement = gs.qd_float(0.0)
        # Under is_coop the lanes hold identical state, the block sums handing every lane the same bits, so the
        # rounds are uniform across the block
        while phase < 3:
            sums_alphas, kinks = func_row_alpha_sums_by_class_per_env(
                i_b, tid, stride, n_alphas, ne, nef, ncone, n_rows, alphas, constraint_state, rigid_config
            )
            if qd.static(is_coop):
                for i in qd.static(range(9)):
                    if i < 3 * n_alphas:
                        sums_alphas[i] = su.qd_block_sum(sums_alphas[i])
                if qd.static(rigid_config.enable_signorini_contact):
                    for i in qd.static(range(3)):
                        if i < n_alphas:
                            kinks[i] = su.qd_block_min(kinks[i])
            (
                phase,
                n_alphas,
                alphas,
                pt1,
                pt2,
                is_pt2_updated,
                direction,
                n_ls_iters,
                alpha_accepted,
                improvement,
                ls_result,
            ) = func_ls_state_advance(
                n_alphas,
                sums_alphas,
                kinks,
                alphas,
                phase,
                pt1,
                pt2,
                is_pt2_updated,
                direction,
                n_ls_iters,
                gtol,
                base_1,
                base_2,
                pt0_dcost,
                pt0_d2cost,
                kink0,
                rigid_info,
            )
        # A null step converges the island; otherwise its dofs and rows take the step
        if qd.abs(alpha_accepted) < rigid_info.EPS[None]:
            if tid == 0:
                constraint_state.island.is_improved[0, i_b] = False
        else:
            is_moved = True
            i_d_ = tid
            while i_d_ < n_dofs:
                i_d = i_d_
                if qd.static(rigid_config.sparse_solve):
                    i_d = constraint_state.island.dofs_idx[i_d_, i_b]
                constraint_state.qacc[i_d, i_b] = (
                    constraint_state.qacc[i_d, i_b] + constraint_state.search[i_d, i_b] * alpha_accepted
                )
                constraint_state.Ma[i_d, i_b] = (
                    constraint_state.Ma[i_d, i_b] + constraint_state.mv[i_d, i_b] * alpha_accepted
                )
                if qd.static(rigid_config.solver_type == gs.constraint_solver.CG):
                    constraint_state.cg_grad_prev[i_d, i_b] = constraint_state.grad[i_d, i_b]
                    constraint_state.cg_Mgrad_prev[i_d, i_b] = constraint_state.Mgrad[i_d, i_b]
                i_d_ = i_d_ + stride
            i_row = tid
            while i_row < n_rows:
                constraint_state.Jaref[i_row, i_b] = (
                    constraint_state.Jaref[i_row, i_b] + constraint_state.jv[i_row, i_b] * alpha_accepted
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
    is_improved = False
    if constraint_state.island.is_improved[0, i_b]:
        terms = qd.Vector.zero(gs.qd_float, 7)
        i_d_ = tid
        while i_d_ < n_dofs:
            i_d = i_d_
            if qd.static(rigid_config.sparse_solve):
                i_d = constraint_state.island.dofs_idx[i_d_, i_b]
            terms = terms + func_dof_exit_terms(i_d, i_b, constraint_state, rigid_config)
            i_d_ = i_d_ + stride
        if qd.static(is_coop):
            # The Hager-Zhang terms stay zero under Newton, see func_dof_exit_terms
            for i in qd.static(range(7 if rigid_config.solver_type == gs.constraint_solver.CG else 2)):
                terms[i] = su.qd_block_sum(terms[i])
        inertia = constraint_state.island.inertia[0, i_b]
        cg_beta = gs.qd_float(0.0)
        if qd.static(certify):
            is_improved = not func_certify_decision(terms, inertia, rigid_info, rigid_config)
        else:
            is_improved, cg_beta = func_exit_decision(
                terms, constraint_state.island.ls_improvement[0, i_b], inertia, rigid_info, rigid_config
            )
        if tid == 0:
            constraint_state.island.is_improved[0, i_b] = is_improved
        if is_improved:
            if qd.static(not certify):
                i_d_ = tid
                while i_d_ < n_dofs:
                    i_d = i_d_
                    if qd.static(rigid_config.sparse_solve):
                        i_d = constraint_state.island.dofs_idx[i_d_, i_b]
                    if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
                        constraint_state.search[i_d, i_b] = -constraint_state.Mgrad[i_d, i_b]
                    else:
                        constraint_state.search[i_d, i_b] = (
                            -constraint_state.Mgrad[i_d, i_b] + cg_beta * constraint_state.search[i_d, i_b]
                        )
                    i_d_ = i_d_ + stride
    return is_improved


@qd.func
def func_linesearch_islands_serial_per_env(
    i_b: int, dyn_state: DynState, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Line search of every island of one env by a single thread, then the step applied.

    mv and jv are formed over the islands still moving, then each of them is searched in turn, its state in registers,
    its sums and evaluations sweeping its own dofs and rows through the island-ordered dofs_idx / rows_idx lists. A
    single-island scene forms them over the env, and func_search_single_island_per_env searches its one island by index.

    Returns whether any island moved.
    """
    n_islands = constraint_state.island.n_islands[i_b]
    ne = constraint_state.n_rows_equality[i_b]
    nef = ne + constraint_state.n_rows_frictionloss[i_b]
    ncone = nef
    if qd.static(rigid_config.enable_elliptic_friction):
        ncone = ncone + constraint_state.n_rows_cone[i_b]

    is_moved = False
    if qd.static(rigid_config.is_single_island):
        if qd.static(rigid_config.sparse_solve):
            func_mv_jv_islands_per_env(i_b, constraint_state, rigid_info, rigid_config)
        else:
            func_mv_jv_dense_per_env(i_b, constraint_state, rigid_info)
        is_moved = func_search_single_island_per_env(
            i_b, 0, 1, dyn_state, constraint_state, rigid_info, rigid_config, is_coop=False
        )
    else:
        func_mv_jv_islands_per_env(i_b, constraint_state, rigid_info, rigid_config)
        for i_island in range(n_islands):
            if constraint_state.island.is_improved[i_island, i_b]:
                i_d_start = constraint_state.island.dof_slices.start[i_island, i_b]
                i_d_end = i_d_start + constraint_state.island.dof_slices.n_items[i_island, i_b]
                i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
                i_row_end = i_row_start + constraint_state.island.row_slices.n_items[i_island, i_b]
                i_d_range_start = constraint_state.island.dof_range_start[i_island, i_b]
                i_row_range_start = func_list_range_start(constraint_state.island.rows_idx, i_row_start, i_row_end, i_b)
                sums_dofs = qd.Vector.zero(gs.qd_float, 5)
                for i_d_ in range(i_d_end - i_d_start):
                    i_d = func_list_item(constraint_state.island.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                    sums_dofs = sums_dofs + func_dof_pt0_terms(i_d, i_b, dyn_state, constraint_state, rigid_config)
                sums_rows = qd.Vector.zero(gs.qd_float, 5)
                kink0 = gs.qd_float(qd.math.inf)
                for i_row_ in range(i_row_end - i_row_start):
                    i_row = func_list_item(
                        constraint_state.island.rows_idx, i_row_, i_row_start, i_row_range_start, i_b
                    )
                    terms, kink = func_row_pt0_terms(
                        i_row, i_b, ne, nef, ncone, constraint_state, rigid_config, row_kind=0
                    )
                    sums_rows = sums_rows + terms
                    kink0 = qd.min(kink0, kink)
                phase, ls_result, gtol, base_1, base_2, pt0_dcost, pt0_d2cost, alpha_0 = func_ls_state_init(
                    sums_dofs,
                    sums_rows,
                    constraint_state.island.inertia[i_island, i_b],
                    kink0,
                    rigid_info,
                    rigid_config,
                )
                n_alphas = 1
                alphas = qd.Vector.zero(gs.qd_float, 3)
                alphas[0] = alpha_0
                pt1 = qd.Vector.zero(gs.qd_float, 5)
                pt2 = qd.Vector.zero(gs.qd_float, 5)
                is_pt2_updated = 0
                direction = 0
                n_ls_iters = 1
                alpha_accepted = gs.qd_float(0.0)
                improvement = gs.qd_float(0.0)
                while phase < 3:
                    sums_alphas = qd.Vector.zero(gs.qd_float, 9)
                    kinks = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
                    for i_row_ in range(i_row_end - i_row_start):
                        i_row = func_list_item(
                            constraint_state.island.rows_idx, i_row_, i_row_start, i_row_range_start, i_b
                        )
                        terms, kinks_row = func_row_alpha_terms(
                            i_row, i_b, n_alphas, ne, nef, ncone, alphas, constraint_state, rigid_config, row_kind=0
                        )
                        sums_alphas = sums_alphas + terms
                        kinks = qd.min(kinks, kinks_row)
                    (
                        phase,
                        n_alphas,
                        alphas,
                        pt1,
                        pt2,
                        is_pt2_updated,
                        direction,
                        n_ls_iters,
                        alpha_accepted,
                        improvement,
                        ls_result,
                    ) = func_ls_state_advance(
                        n_alphas,
                        sums_alphas,
                        kinks,
                        alphas,
                        phase,
                        pt1,
                        pt2,
                        is_pt2_updated,
                        direction,
                        n_ls_iters,
                        gtol,
                        base_1,
                        base_2,
                        pt0_dcost,
                        pt0_d2cost,
                        kink0,
                        rigid_info,
                    )
                # A null step converges the island; otherwise its dofs and rows take the step
                if qd.abs(alpha_accepted) < rigid_info.EPS[None]:
                    alpha_accepted = 0.0
                    constraint_state.island.is_improved[i_island, i_b] = False
                else:
                    is_moved = True
                    for i_d_ in range(i_d_end - i_d_start):
                        i_d = func_list_item(constraint_state.island.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                        constraint_state.qacc[i_d, i_b] = (
                            constraint_state.qacc[i_d, i_b] + constraint_state.search[i_d, i_b] * alpha_accepted
                        )
                        constraint_state.Ma[i_d, i_b] = (
                            constraint_state.Ma[i_d, i_b] + constraint_state.mv[i_d, i_b] * alpha_accepted
                        )
                        if qd.static(rigid_config.solver_type == gs.constraint_solver.CG):
                            constraint_state.cg_grad_prev[i_d, i_b] = constraint_state.grad[i_d, i_b]
                            constraint_state.cg_Mgrad_prev[i_d, i_b] = constraint_state.Mgrad[i_d, i_b]
                    for i_row_ in range(i_row_end - i_row_start):
                        i_row = func_list_item(
                            constraint_state.island.rows_idx, i_row_, i_row_start, i_row_range_start, i_b
                        )
                        constraint_state.Jaref[i_row, i_b] = (
                            constraint_state.Jaref[i_row, i_b] + constraint_state.jv[i_row, i_b] * alpha_accepted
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
    is_improved_any = False
    if qd.static(rigid_config.is_single_island):
        is_improved_any = func_exit_single_island_per_env(
            i_b, 0, 1, constraint_state, rigid_info, rigid_config, is_coop=False, certify=certify
        )
    else:
        for i_island in range(n_islands):
            if constraint_state.island.is_improved[i_island, i_b]:
                i_d_start = constraint_state.island.dof_slices.start[i_island, i_b]
                i_d_end = i_d_start + constraint_state.island.dof_slices.n_items[i_island, i_b]
                i_d_range_start = constraint_state.island.dof_range_start[i_island, i_b]
                terms = qd.Vector.zero(gs.qd_float, 7)
                for i_d_ in range(i_d_end - i_d_start):
                    i_d = func_list_item(constraint_state.island.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                    terms = terms + func_dof_exit_terms(i_d, i_b, constraint_state, rigid_config)
                inertia = constraint_state.island.inertia[i_island, i_b]
                is_improved = False
                cg_beta = gs.qd_float(0.0)
                if qd.static(certify):
                    is_improved = not func_certify_decision(terms, inertia, rigid_info, rigid_config)
                else:
                    is_improved, cg_beta = func_exit_decision(
                        terms, constraint_state.island.ls_improvement[i_island, i_b], inertia, rigid_info, rigid_config
                    )
                constraint_state.island.is_improved[i_island, i_b] = is_improved
                if is_improved:
                    is_improved_any = True
                    if qd.static(not certify):
                        for i_d_ in range(i_d_end - i_d_start):
                            i_d = func_list_item(
                                constraint_state.island.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b
                            )
                            if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
                                constraint_state.search[i_d, i_b] = -constraint_state.Mgrad[i_d, i_b]
                            else:
                                constraint_state.search[i_d, i_b] = (
                                    -constraint_state.Mgrad[i_d, i_b] + cg_beta * constraint_state.search[i_d, i_b]
                                )
    return is_improved_any


# ======================================================================================================================
# ============================================ Decomposed arm (cooperative) ===========================================
# ======================================================================================================================


@qd.func
def func_mv_jv_coop_per_env(i_b: int, tid: int, constraint_state: ConstraintState, rigid_info: RigidInfo):
    """Form mv = M @ search over the dofs and jv = J @ search over the rows of one env, by the lanes of its block."""
    BLOCK_DIM = qd.static(32)
    n_dofs = constraint_state.search.shape[0]
    n_rows = constraint_state.n_rows[i_b]
    i_d = tid
    while i_d < n_dofs:
        mv = gs.qd_float(0.0)
        for j_d in range(rigid_info.dofs_mass_block_start[i_d], rigid_info.dofs_mass_block_end[i_d]):
            mv = mv + rigid_info.mass_mat[i_d, j_d, i_b] * constraint_state.search[j_d, i_b]
        constraint_state.mv[i_d, i_b] = mv
        i_d = i_d + BLOCK_DIM
    i_row = tid
    while i_row < n_rows:
        jv = gs.qd_float(0.0)
        for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
            i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
            jv = jv + constraint_state.jac[i_row, i_d, i_b] * constraint_state.search[i_d, i_b]
        constraint_state.jv[i_row, i_b] = jv
        i_row = i_row + BLOCK_DIM
    qd.simt.block.sync()


@qd.func
def func_linesearch_islands_coop_per_env(
    i_b: int,
    tid: int,
    sh_sums,
    sh_kinks,
    sh_alphas,
    sh_n_alphas,
    sh_is_pending,
    sh_alpha_accepted,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Lockstep line search of every island of one env by the BLOCK_DIM lanes of its block, then the step applied.

    Islands are taken in chunks of BLOCK_DIM, lane tid owning island i_island_start + tid and holding its search state
    in registers between rounds, and a chunk's dofs and rows are contiguous ranges of the island-ordered lists dofs_idx
    and rows_idx. A chunk of few islands sums each island in turn, every lane striding over the island's items and one
    plain subgroup reduction closing each sum. A chunk of many islands sweeps its range BLOCK_DIM items at a time, every
    chunk of items reduced by island with a segmented subgroup sum whose segment tail is the single writer of the
    island's slot in the shared accumulator (qd_segment_add in utils/simt.py), so the accumulation order is the chunk
    order. The rows read each island's pending flag and candidates from shared memory, and the owner lane its sums.
    Under 'signorini' the nearest regime change beyond each candidate is min-reduced the same way into sh_kinks.

    Returns whether any island moved.
    """
    BLOCK_DIM = qd.static(32)
    n_islands = constraint_state.island.n_islands[i_b]
    ne = constraint_state.n_rows_equality[i_b]
    nef = ne + constraint_state.n_rows_frictionloss[i_b]
    ncone = nef
    if qd.static(rigid_config.enable_elliptic_friction):
        ncone = ncone + constraint_state.n_rows_cone[i_b]
    func_mv_jv_coop_per_env(i_b, tid, constraint_state, rigid_info)

    is_moved = False
    for i_chunk_ in range((n_islands + BLOCK_DIM - 1) // BLOCK_DIM):
        i_island_start = i_chunk_ * BLOCK_DIM
        n_islands_chunk = qd.min(n_islands - i_island_start, BLOCK_DIM)
        i_island_last = i_island_start + n_islands_chunk - 1
        i_d_start = constraint_state.island.dof_slices.start[i_island_start, i_b]
        i_d_end = (
            constraint_state.island.dof_slices.start[i_island_last, i_b]
            + constraint_state.island.dof_slices.n_items[i_island_last, i_b]
        )
        i_row_start = constraint_state.island.row_slices.start[i_island_start, i_b]
        i_row_end = (
            constraint_state.island.row_slices.start[i_island_last, i_b]
            + constraint_state.island.row_slices.n_items[i_island_last, i_b]
        )
        i_d_range_start = func_chunk_dof_range_start(
            i_b, tid, i_island_start, n_islands_chunk, i_d_start, i_d_end, constraint_state
        )
        # The rows of several islands interleave in row order, so a sweep in that order would spread one island's
        # rows over several segments of a chunk, whose tails would all add into its slot at once (see qd_segment_add in
        # utils/simt.py). A chunk of several islands sweeps its rows in list order, one segment per island per chunk.
        i_row_range_start = -1
        if n_islands_chunk == 1:
            i_row_range_start = func_list_range_start(constraint_state.island.rows_idx, i_row_start, i_row_end, i_b)
        # A chunk of few islands sums each island by every lane over the island's own items and one plain subgroup
        # reduction per sum, whose count follows the islands; a chunk of many small islands takes the segmented sums
        # per chunk of the items of its lists (qd_segment_add in utils/simt.py), whose count follows the rows swept.
        is_per_island = n_islands_chunk <= 2 * ((i_row_end - i_row_start + BLOCK_DIM - 1) // BLOCK_DIM)
        i_island = i_island_start + tid
        is_owner = tid < n_islands_chunk
        is_improved = False
        if is_owner:
            is_improved = constraint_state.island.is_improved[i_island, i_b]
        for i in qd.static(range(10)):
            sh_sums[i * BLOCK_DIM + tid] = 0.0
        if qd.static(rigid_config.enable_signorini_contact):
            for i in qd.static(range(3)):
                sh_kinks[i * BLOCK_DIM + tid] = qd.math.inf
        sh_is_pending[tid] = 0
        sh_alpha_accepted[tid] = 0.0
        qd.simt.block.sync()

        # Initialization sums over each island's dofs then rows (an island standing still contributes nothing)
        if is_per_island:
            for j_island_ in range(n_islands_chunk):
                j_island = i_island_start + j_island_
                if constraint_state.island.is_improved[j_island, i_b]:
                    sums_dofs_island = qd.Vector.zero(gs.qd_float, 5)
                    j_d_start = constraint_state.island.dof_slices.start[j_island, i_b]
                    j_d_end = j_d_start + constraint_state.island.dof_slices.n_items[j_island, i_b]
                    j_d_range_start = constraint_state.island.dof_range_start[j_island, i_b]
                    j_d_ = tid
                    while j_d_ < j_d_end - j_d_start:
                        j_d = func_list_item(constraint_state.island.dofs_idx, j_d_, j_d_start, j_d_range_start, i_b)
                        sums_dofs_island = sums_dofs_island + func_dof_pt0_terms(
                            j_d, i_b, dyn_state, constraint_state, rigid_config
                        )
                        j_d_ = j_d_ + BLOCK_DIM
                    sums_rows_island = qd.Vector.zero(gs.qd_float, 5)
                    kink0_island = gs.qd_float(qd.math.inf)
                    j_row_start = constraint_state.island.row_slices.start[j_island, i_b]
                    j_row_end = j_row_start + constraint_state.island.row_slices.n_items[j_island, i_b]
                    j_row_range_start = func_list_range_start(
                        constraint_state.island.rows_idx, j_row_start, j_row_end, i_b
                    )
                    j_row_ = tid
                    while j_row_ < j_row_end - j_row_start:
                        j_row = func_list_item(
                            constraint_state.island.rows_idx, j_row_, j_row_start, j_row_range_start, i_b
                        )
                        terms, kink = func_row_pt0_terms(
                            j_row, i_b, ne, nef, ncone, constraint_state, rigid_config, row_kind=0
                        )
                        sums_rows_island = sums_rows_island + terms
                        kink0_island = qd.min(kink0_island, kink)
                        j_row_ = j_row_ + BLOCK_DIM
                    for i in qd.static(range(5)):
                        sum_dofs_block = su.qd_block_sum(sums_dofs_island[i])
                        sum_rows_block = su.qd_block_sum(sums_rows_island[i])
                        if tid == j_island_:
                            sh_sums[i * BLOCK_DIM + tid] = sum_dofs_block
                            sh_sums[(5 + i) * BLOCK_DIM + tid] = sum_rows_block
                    if qd.static(rigid_config.enable_signorini_contact):
                        kink_min_block = su.qd_block_min(kink0_island)
                        if tid == j_island_:
                            sh_kinks[tid] = kink_min_block
            qd.simt.block.sync()
        else:
            for j_chunk_ in range((i_d_end - i_d_start + BLOCK_DIM - 1) // BLOCK_DIM):
                i_d_ = j_chunk_ * BLOCK_DIM + tid
                j_island_ = -1
                terms_dofs = qd.Vector.zero(gs.qd_float, 5)
                if i_d_ < i_d_end - i_d_start:
                    i_d = func_list_item(constraint_state.island.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                    j_island_ = 0
                    if n_islands_chunk > 1:
                        j_island_ = constraint_state.island.dofs_island_idx[i_d, i_b] - i_island_start
                    if constraint_state.island.is_improved[i_island_start + j_island_, i_b]:
                        terms_dofs = func_dof_pt0_terms(i_d, i_b, dyn_state, constraint_state, rigid_config)
                j_island_prev_, j_island_next_ = su.qd_slot_neighbors(tid, j_island_)
                for i in qd.static(range(5)):
                    su.qd_segment_add(
                        tid, j_island_, j_island_prev_, j_island_next_, i * BLOCK_DIM, terms_dofs[i], sh_sums
                    )
                qd.simt.block.sync()
            for j_chunk_ in range((i_row_end - i_row_start + BLOCK_DIM - 1) // BLOCK_DIM):
                i_row_ = j_chunk_ * BLOCK_DIM + tid
                j_island_ = -1
                terms_rows = qd.Vector.zero(gs.qd_float, 5)
                kink0_row = gs.qd_float(qd.math.inf)
                if i_row_ < i_row_end - i_row_start:
                    i_row = func_list_item(
                        constraint_state.island.rows_idx, i_row_, i_row_start, i_row_range_start, i_b
                    )
                    j_island_ = 0
                    if n_islands_chunk > 1:
                        j_island_ = constraint_state.island.rows_island_idx[i_row, i_b] - i_island_start
                    if constraint_state.island.is_improved[i_island_start + j_island_, i_b]:
                        terms_rows, kink0_row = func_row_pt0_terms(
                            i_row, i_b, ne, nef, ncone, constraint_state, rigid_config, row_kind=0
                        )
                j_island_prev_, j_island_next_ = su.qd_slot_neighbors(tid, j_island_)
                for i in qd.static(range(5)):
                    su.qd_segment_add(
                        tid, j_island_, j_island_prev_, j_island_next_, (5 + i) * BLOCK_DIM, terms_rows[i], sh_sums
                    )
                if qd.static(rigid_config.enable_signorini_contact):
                    su.qd_segment_min(tid, j_island_, j_island_prev_, j_island_next_, 0, kink0_row, sh_kinks)
                qd.simt.block.sync()

        # The owner lane closes the initialization of its island and keeps the search state in registers
        phase = -1
        ls_result = 0
        gtol = gs.qd_float(0.0)
        base_1 = gs.qd_float(0.0)
        base_2 = gs.qd_float(0.0)
        pt0_dcost = gs.qd_float(0.0)
        pt0_d2cost = gs.qd_float(0.0)
        n_alphas = 0
        alphas = qd.Vector.zero(gs.qd_float, 3)
        pt1 = qd.Vector.zero(gs.qd_float, 5)
        pt2 = qd.Vector.zero(gs.qd_float, 5)
        is_pt2_updated = 0
        direction = 0
        n_ls_iters = 1
        alpha_accepted = gs.qd_float(0.0)
        improvement = gs.qd_float(0.0)
        kink0 = gs.qd_float(qd.math.inf)
        if is_improved:
            sums_dofs = qd.Vector.zero(gs.qd_float, 5)
            sums_rows = qd.Vector.zero(gs.qd_float, 5)
            for i in qd.static(range(5)):
                sums_dofs[i] = sh_sums[i * BLOCK_DIM + tid]
                sums_rows[i] = sh_sums[(5 + i) * BLOCK_DIM + tid]
            if qd.static(rigid_config.enable_signorini_contact):
                kink0 = sh_kinks[tid]
            phase, ls_result, gtol, base_1, base_2, pt0_dcost, pt0_d2cost, alpha_0 = func_ls_state_init(
                sums_dofs, sums_rows, constraint_state.island.inertia[i_island, i_b], kink0, rigid_info, rigid_config
            )
            alphas[0] = alpha_0
            n_alphas = 1
        qd.simt.block.sync()
        is_pending = phase >= 0 and phase < 3
        sh_is_pending[tid] = is_pending
        sh_n_alphas[tid] = n_alphas
        for i in qd.static(range(3)):
            sh_alphas[i * BLOCK_DIM + tid] = alphas[i]
        for i in qd.static(range(10)):
            sh_sums[i * BLOCK_DIM + tid] = 0.0
        if qd.static(rigid_config.enable_signorini_contact):
            for i in qd.static(range(3)):
                sh_kinks[i * BLOCK_DIM + tid] = qd.math.inf
        qd.simt.block.sync()

        # Lockstep rounds: one sweep of the chunk's rows evaluates every pending island's candidates
        while su.qd_block_any(is_pending):
            if is_per_island:
                for j_island_ in range(n_islands_chunk):
                    if sh_is_pending[j_island_] != 0:
                        j_island = i_island_start + j_island_
                        sums_alphas_island = qd.Vector.zero(gs.qd_float, 9)
                        kinks_island = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
                        alphas_island = qd.Vector(
                            [
                                sh_alphas[j_island_],
                                sh_alphas[BLOCK_DIM + j_island_],
                                sh_alphas[2 * BLOCK_DIM + j_island_],
                            ]
                        )
                        n_alphas_island = sh_n_alphas[j_island_]
                        j_row_start = constraint_state.island.row_slices.start[j_island, i_b]
                        j_row_end = j_row_start + constraint_state.island.row_slices.n_items[j_island, i_b]
                        j_row_range_start = func_list_range_start(
                            constraint_state.island.rows_idx, j_row_start, j_row_end, i_b
                        )
                        j_row_ = tid
                        while j_row_ < j_row_end - j_row_start:
                            j_row = func_list_item(
                                constraint_state.island.rows_idx, j_row_, j_row_start, j_row_range_start, i_b
                            )
                            terms, kinks_row = func_row_alpha_terms(
                                j_row,
                                i_b,
                                n_alphas_island,
                                ne,
                                nef,
                                ncone,
                                alphas_island,
                                constraint_state,
                                rigid_config,
                                row_kind=0,
                            )
                            sums_alphas_island = sums_alphas_island + terms
                            kinks_island = qd.min(kinks_island, kinks_row)
                            j_row_ = j_row_ + BLOCK_DIM
                        for i in qd.static(range(9)):
                            sum_alphas_block = su.qd_block_sum(sums_alphas_island[i])
                            if tid == j_island_:
                                sh_sums[i * BLOCK_DIM + tid] = sum_alphas_block
                        if qd.static(rigid_config.enable_signorini_contact):
                            for i in qd.static(range(3)):
                                kink_min_block = su.qd_block_min(kinks_island[i])
                                if tid == j_island_:
                                    sh_kinks[i * BLOCK_DIM + tid] = kink_min_block
                qd.simt.block.sync()
            else:
                for j_chunk_ in range((i_row_end - i_row_start + BLOCK_DIM - 1) // BLOCK_DIM):
                    i_row_ = j_chunk_ * BLOCK_DIM + tid
                    j_island_ = -1
                    terms = qd.Vector.zero(gs.qd_float, 9)
                    kinks_row = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
                    if i_row_ < i_row_end - i_row_start:
                        i_row = func_list_item(
                            constraint_state.island.rows_idx, i_row_, i_row_start, i_row_range_start, i_b
                        )
                        j_island_ = 0
                        if n_islands_chunk > 1:
                            j_island_ = constraint_state.island.rows_island_idx[i_row, i_b] - i_island_start
                        if sh_is_pending[j_island_] != 0:
                            alphas_island = qd.Vector(
                                [
                                    sh_alphas[j_island_],
                                    sh_alphas[BLOCK_DIM + j_island_],
                                    sh_alphas[2 * BLOCK_DIM + j_island_],
                                ]
                            )
                            terms, kinks_row = func_row_alpha_terms(
                                i_row,
                                i_b,
                                sh_n_alphas[j_island_],
                                ne,
                                nef,
                                ncone,
                                alphas_island,
                                constraint_state,
                                rigid_config,
                                row_kind=0,
                            )
                    j_island_prev_, j_island_next_ = su.qd_slot_neighbors(tid, j_island_)
                    for i in qd.static(range(9)):
                        su.qd_segment_add(
                            tid, j_island_, j_island_prev_, j_island_next_, i * BLOCK_DIM, terms[i], sh_sums
                        )
                    if qd.static(rigid_config.enable_signorini_contact):
                        for i in qd.static(range(3)):
                            su.qd_segment_min(
                                tid, j_island_, j_island_prev_, j_island_next_, i * BLOCK_DIM, kinks_row[i], sh_kinks
                            )
                    qd.simt.block.sync()
            if is_pending:
                sums_alphas = qd.Vector.zero(gs.qd_float, 9)
                kinks = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
                for i in qd.static(range(9)):
                    sums_alphas[i] = sh_sums[i * BLOCK_DIM + tid]
                if qd.static(rigid_config.enable_signorini_contact):
                    for i in qd.static(range(3)):
                        kinks[i] = sh_kinks[i * BLOCK_DIM + tid]
                (
                    phase,
                    n_alphas,
                    alphas,
                    pt1,
                    pt2,
                    is_pt2_updated,
                    direction,
                    n_ls_iters,
                    alpha_accepted,
                    improvement,
                    ls_result,
                ) = func_ls_state_advance(
                    n_alphas,
                    sums_alphas,
                    kinks,
                    alphas,
                    phase,
                    pt1,
                    pt2,
                    is_pt2_updated,
                    direction,
                    n_ls_iters,
                    gtol,
                    base_1,
                    base_2,
                    pt0_dcost,
                    pt0_d2cost,
                    kink0,
                    rigid_info,
                )
            qd.simt.block.sync()
            is_pending = phase >= 0 and phase < 3
            sh_is_pending[tid] = is_pending
            sh_n_alphas[tid] = n_alphas
            for i in qd.static(range(3)):
                sh_alphas[i * BLOCK_DIM + tid] = alphas[i]
            for i in qd.static(range(9)):
                sh_sums[i * BLOCK_DIM + tid] = 0.0
            if qd.static(rigid_config.enable_signorini_contact):
                for i in qd.static(range(3)):
                    sh_kinks[i * BLOCK_DIM + tid] = qd.math.inf
            qd.simt.block.sync()

        # The owner records its island's search, a null step converging the island; then the chunk's step is applied
        if phase == 3:
            if qd.abs(alpha_accepted) < rigid_info.EPS[None]:
                alpha_accepted = 0.0
                constraint_state.island.is_improved[i_island, i_b] = False
            constraint_state.island.ls_improvement[i_island, i_b] = improvement
        sh_alpha_accepted[tid] = alpha_accepted
        qd.simt.block.sync()
        if su.qd_block_any(alpha_accepted != 0.0):
            is_moved = True
            i_d_ = tid
            while i_d_ < i_d_end - i_d_start:
                i_d = func_list_item(constraint_state.island.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                j_island_ = 0
                if n_islands_chunk > 1:
                    j_island_ = constraint_state.island.dofs_island_idx[i_d, i_b] - i_island_start
                alpha = sh_alpha_accepted[j_island_]
                constraint_state.qacc[i_d, i_b] = (
                    constraint_state.qacc[i_d, i_b] + constraint_state.search[i_d, i_b] * alpha
                )
                constraint_state.Ma[i_d, i_b] = constraint_state.Ma[i_d, i_b] + constraint_state.mv[i_d, i_b] * alpha
                if qd.static(rigid_config.solver_type == gs.constraint_solver.CG):
                    constraint_state.cg_grad_prev[i_d, i_b] = constraint_state.grad[i_d, i_b]
                    constraint_state.cg_Mgrad_prev[i_d, i_b] = constraint_state.Mgrad[i_d, i_b]
                i_d_ = i_d_ + BLOCK_DIM
            i_row_ = tid
            while i_row_ < i_row_end - i_row_start:
                i_row = func_list_item(constraint_state.island.rows_idx, i_row_, i_row_start, i_row_range_start, i_b)
                j_island_ = 0
                if n_islands_chunk > 1:
                    j_island_ = constraint_state.island.rows_island_idx[i_row, i_b] - i_island_start
                alpha = sh_alpha_accepted[j_island_]
                constraint_state.Jaref[i_row, i_b] = (
                    constraint_state.Jaref[i_row, i_b] + constraint_state.jv[i_row, i_b] * alpha
                )
                i_row_ = i_row_ + BLOCK_DIM
        qd.simt.block.sync()
    return is_moved


@qd.func
def func_exit_islands_coop_per_env(
    i_b: int,
    tid: int,
    sh_sums,
    sh_is_improved,
    sh_cg_beta,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    certify: qd.template(),
):
    """Convergence test, or under certify the warm-start certificate, of every island of one env by its block.

    Islands come in chunks of BLOCK_DIM as in func_linesearch_islands_coop_per_env: the exit terms are reduced per
    island over the chunk's dofs into sh_sums, the owner lane decides, then the search direction of every dof follows
    its island, whose decision and conjugate coefficient it reads from sh_is_improved and sh_cg_beta.

    Returns whether any island iterates on.
    """
    BLOCK_DIM = qd.static(32)
    n_islands = constraint_state.island.n_islands[i_b]
    is_improved_any = False
    for i_chunk_ in range((n_islands + BLOCK_DIM - 1) // BLOCK_DIM):
        i_island_start = i_chunk_ * BLOCK_DIM
        n_islands_chunk = qd.min(n_islands - i_island_start, BLOCK_DIM)
        i_island_last = i_island_start + n_islands_chunk - 1
        i_d_start = constraint_state.island.dof_slices.start[i_island_start, i_b]
        i_d_end = (
            constraint_state.island.dof_slices.start[i_island_last, i_b]
            + constraint_state.island.dof_slices.n_items[i_island_last, i_b]
        )
        i_d_range_start = func_chunk_dof_range_start(
            i_b, tid, i_island_start, n_islands_chunk, i_d_start, i_d_end, constraint_state
        )
        i_island = i_island_start + tid
        is_improved_prev = False
        if tid < n_islands_chunk:
            is_improved_prev = constraint_state.island.is_improved[i_island, i_b]
        for i in qd.static(range(7)):
            sh_sums[i * BLOCK_DIM + tid] = 0.0
        qd.simt.block.sync()
        for j_chunk_ in range((i_d_end - i_d_start + BLOCK_DIM - 1) // BLOCK_DIM):
            i_d_ = j_chunk_ * BLOCK_DIM + tid
            j_island_ = -1
            terms = qd.Vector.zero(gs.qd_float, 7)
            if i_d_ < i_d_end - i_d_start:
                i_d = func_list_item(constraint_state.island.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                j_island_ = 0
                if n_islands_chunk > 1:
                    j_island_ = constraint_state.island.dofs_island_idx[i_d, i_b] - i_island_start
                if constraint_state.island.is_improved[i_island_start + j_island_, i_b]:
                    terms = func_dof_exit_terms(i_d, i_b, constraint_state, rigid_config)
            j_island_prev_, j_island_next_ = su.qd_slot_neighbors(tid, j_island_)
            for i in qd.static(range(7)):
                su.qd_segment_add(tid, j_island_, j_island_prev_, j_island_next_, i * BLOCK_DIM, terms[i], sh_sums)
            qd.simt.block.sync()
        is_improved = False
        cg_beta = gs.qd_float(0.0)
        if is_improved_prev:
            terms = qd.Vector.zero(gs.qd_float, 7)
            for i in qd.static(range(7)):
                terms[i] = sh_sums[i * BLOCK_DIM + tid]
            inertia = constraint_state.island.inertia[i_island, i_b]
            if qd.static(certify):
                is_improved = not func_certify_decision(terms, inertia, rigid_info, rigid_config)
            else:
                is_improved, cg_beta = func_exit_decision(
                    terms, constraint_state.island.ls_improvement[i_island, i_b], inertia, rigid_info, rigid_config
                )
            constraint_state.island.is_improved[i_island, i_b] = is_improved
        qd.simt.block.sync()
        sh_is_improved[tid] = is_improved
        sh_cg_beta[tid] = cg_beta
        qd.simt.block.sync()
        if su.qd_block_any(is_improved):
            is_improved_any = True
            if qd.static(not certify):
                i_d_ = tid
                while i_d_ < i_d_end - i_d_start:
                    i_d = func_list_item(constraint_state.island.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                    j_island_ = 0
                    if n_islands_chunk > 1:
                        j_island_ = constraint_state.island.dofs_island_idx[i_d, i_b] - i_island_start
                    if sh_is_improved[j_island_] != 0:
                        if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
                            constraint_state.search[i_d, i_b] = -constraint_state.Mgrad[i_d, i_b]
                        else:
                            constraint_state.search[i_d, i_b] = (
                                -constraint_state.Mgrad[i_d, i_b]
                                + sh_cg_beta[j_island_] * constraint_state.search[i_d, i_b]
                            )
                    i_d_ = i_d_ + BLOCK_DIM
        qd.simt.block.sync()
    return is_improved_any
