"""Per-island Newton / CG iteration of the rigid constraint solver, every island of an env advancing in lockstep.

The island partition (see abd/island.py) makes the mass matrix, the Jacobian and hence the cost block-diagonal, so each
island owns a line search, a convergence test and a search direction of its own, measured against the trace of its own
mass block (IslandState.inertia in rigid/data.py), and a converged island stands still while the others iterate.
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
from genesis.engine.solvers.rigid.data import DynInfo, DynState, IslandState, RigidInfo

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
    island_state: IslandState,
):
    """First dof of a chunk of islands whose dof lists, laid end to end, hold consecutive dofs, -1 otherwise.

    Every island of the chunk is in build order (dof_range_start) and the whole range consecutive, decided by all the
    lanes.
    """
    is_in_order = True
    if tid < n_islands_chunk:
        is_in_order = island_state.dof_range_start[i_island_start + tid, i_b] >= 0
    i_d_range_start = -1
    if su.qd_block_all(is_in_order):
        i_d_range_start = func_list_range_start(island_state.dofs_idx, i_d_start, i_d_end, i_b)
    return i_d_range_start


# ======================================================================================================================
# ================================================== Per-item terms ===================================================
# ======================================================================================================================


@qd.func
def _func_struct_add(dst: qd.template(), src: qd.template()):
    """Accumulate every field of src into dst in place."""
    for k in qd.static(dst.keys):
        dst[k] = dst[k] + src[k]


@qd.func
def func_row_pt0_terms_zero():
    """Zero-initialized struct of per-row alpha = 0 initialization terms (see func_row_pt0_terms)."""
    return qd.Struct(
        eq_linear=gs.qd_float(0.0),
        eq_quad=gs.qd_float(0.0),
        linear=gs.qd_float(0.0),
        quad=gs.qd_float(0.0),
        linear_abs=gs.qd_float(0.0),
    )


@qd.func
def func_row_alpha_terms_zero():
    """Zero-initialized struct of per-row candidate (const, linear, quad) triples (see func_row_alpha_terms)."""
    return qd.Struct(
        c0=qd.Vector.zero(gs.qd_float, 3),
        c1=qd.Vector.zero(gs.qd_float, 3),
        c2=qd.Vector.zero(gs.qd_float, 3),
    )


@qd.func
def func_dof_pt0_terms_zero():
    """Zero-initialized struct of per-dof initialization terms (see func_dof_pt0_terms)."""
    return qd.Struct(
        search_sq=gs.qd_float(0.0),
        grad_sq=gs.qd_float(0.0),
        linear=gs.qd_float(0.0),
        quad=gs.qd_float(0.0),
        linear_abs=gs.qd_float(0.0),
    )


@qd.func
def func_dof_exit_terms_zero():
    """Zero-initialized struct of per-dof exit terms (see func_dof_exit_terms)."""
    return qd.Struct(
        grad_sq=gs.qd_float(0.0),
        descent=gs.qd_float(0.0),
        d_dot_dgrad=gs.qd_float(0.0),
        dgrad_dot_dMgrad=gs.qd_float(0.0),
        dgrad_dot_Mgrad=gs.qd_float(0.0),
        d_dot_grad=gs.qd_float(0.0),
        d_sq=gs.qd_float(0.0),
    )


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

    Returns the struct (eq_linear, eq_quad, linear, quad, linear_abs) and the next regime change of the row beyond
    alpha = 0 (see func_row_alpha_terms).
    """
    terms = func_row_pt0_terms_zero()
    kink0 = gs.qd_float(qd.math.inf)
    if qd.static(row_kind in (0, 1)):
        is_equality_row = True
        if qd.static(row_kind == 0):
            is_equality_row = i_row < ne
        if is_equality_row:
            Jaref = constraint_state.Jaref[i_row, i_b]
            jv = constraint_state.jv[i_row, i_b]
            efc_D = constraint_state.efc_D[i_row, i_b]
            terms.eq_linear = efc_D * (jv * Jaref)
            terms.eq_quad = efc_D * (0.5 * jv**2)
            if qd.static(rigid_config.enable_tree_hessian):
                # See func_row_alpha_terms
                terms.eq_linear = terms.eq_linear + jv * constraint_state.efc_force[i_row, i_b]
            terms.linear = terms.eq_linear
            terms.quad = terms.eq_quad
    if qd.static(row_kind != 1):
        terms_alpha, kinks_alpha = func_row_alpha_terms(
            i_row, i_b, 1, ne, nef, ncone, qd.Vector.zero(gs.qd_float, 3), constraint_state, rigid_config, row_kind
        )
        terms.linear = terms.linear + terms_alpha.c1[0]
        terms.quad = terms.quad + terms_alpha.c2[0]
        kink0 = kinks_alpha[0]
    if qd.static(rigid_config.enable_signorini_contact):
        terms.linear_abs = qd.abs(terms.linear)
        if qd.static(rigid_config.enable_tree_hessian):
            # The slope of a row is a difference that vanishes here, whose rounding scales with the slope at the start
            for i in qd.static(range(rigid_config.rows_per_contact if row_kind == 3 else 1)):
                jv_force = constraint_state.jv[i_row + i, i_b] * constraint_state.efc_force[i_row + i, i_b]
                terms.linear_abs = terms.linear_abs + qd.abs(jv_force)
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
    (see ls_improvement in IslandSolve, constraint/data.py): an equality row contributes nothing (its terms sit in the
    initialization sums), an elliptic cone contributes through its head row only. row_kind names the row's class when
    the caller knows it (2 friction loss, 3 elliptic cone head, 4 contact or limit), 0 when the row's class is tested
    at runtime.

    Returns the struct (c0, c1, c2) of 3-vectors, zero past n_alphas, and the next regime change of the row beyond each
    candidate (see func_cone_head_kinks), infinite for every row that is no elliptic cone head under 'signorini', whose
    cost alone has kinks.
    """
    CONE_DIM = qd.static(rigid_config.rows_per_contact)
    terms = func_row_alpha_terms_zero()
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
            coef_0 = efc_D * (0.5 * Jaref**2)
            coef_1 = efc_D * (jv * Jaref)
            coef_2 = efc_D * (0.5 * jv**2)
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
                    terms.c0[i] = coef_0_i - cost0
                    terms.c1[i] = coef_1_i
                    terms.c2[i] = coef_2_i
    if qd.static(rigid_config.enable_elliptic_friction and row_kind in (0, 3)):
        is_cone_head = True
        if qd.static(row_kind == 0):
            is_cone_head = nef <= i_row and i_row < ncone and (i_row - nef) % CONE_DIM == 0
        if is_cone_head:
            cone = constraint_solver._func_cone_head_load(i_row, i_b, constraint_state, rigid_config)
            rows_jv = qd.Vector.zero(gs.qd_float, CONE_DIM)
            for i in qd.static(range(CONE_DIM)):
                rows_jv[i] = constraint_state.jv[i_row + i, i_b]
            for i in qd.static(range(3)):
                if i < n_alphas:
                    alpha_i = alphas[i]
                    cost_diff, dcost, d2cost = constraint_solver._func_cone_cost_diff_along_alpha(
                        rows_jv, alpha_i, cone, rigid_config
                    )
                    terms.c0[i] = cost_diff - dcost * alpha_i + 0.5 * d2cost * alpha_i**2
                    terms.c1[i] = dcost - d2cost * alpha_i
                    terms.c2[i] = 0.5 * d2cost
            if qd.static(rigid_config.enable_signorini_contact):
                kinks = func_cone_head_kinks(n_alphas, rows_jv, alphas, cone, rigid_config)
    if qd.static(row_kind in (0, 4)):
        is_contact_row = True
        if qd.static(row_kind == 0):
            is_contact_row = i_row >= ncone
        if is_contact_row:
            Jaref = constraint_state.Jaref[i_row, i_b]
            jv = constraint_state.jv[i_row, i_b]
            efc_D = constraint_state.efc_D[i_row, i_b]
            coef_0 = efc_D * (0.5 * Jaref**2)
            coef_1 = efc_D * (jv * Jaref)
            coef_2 = efc_D * (0.5 * jv**2)
            is_active0 = gs.qd_bool(Jaref < 0)
            for i in qd.static(range(3)):
                if i < n_alphas:
                    is_active = gs.qd_bool(Jaref + alphas[i] * jv < 0)
                    terms.c0[i] = coef_0 * is_active - coef_0 * is_active0
                    terms.c1[i] = coef_1 * is_active
                    terms.c2[i] = coef_2 * is_active
    if qd.static(rigid_config.enable_tree_hessian):
        # The slope of the row relative to its value at the start of the search, which the gradient holds (see
        # func_dof_pt0_terms). It vanishes for every row whose regime does not change along the way, where the sum of
        # the slopes themselves would bury that of the cost under its rounding error in fp32.
        jv_force = gs.qd_float(0.0)
        for i in qd.static(range(CONE_DIM if row_kind == 3 else 1)):
            jv_force = jv_force + constraint_state.jv[i_row + i, i_b] * constraint_state.efc_force[i_row + i, i_b]
        is_shifted = True
        if qd.static(row_kind == 0):
            is_shifted = i_row >= ne
        for i in qd.static(range(3)):
            if i < n_alphas and is_shifted:
                terms.c1[i] = terms.c1[i] + jv_force
    return terms, kinks


@qd.func
def func_cone_head_kinks(
    n_alphas: int, rows_jv, alphas: qd.types.vector(3), cone: qd.template(), rigid_config: qd.template()
):
    """Smallest step beyond each of the first n_alphas candidate steps at which one elliptic contact changes regime
    under 'signorini'.

    A regime change is the normal row activating or releasing, or a friction block crossing the disc of radius set by
    cone.latch, the latched normal force (see _func_disc_middle in solver.py). The cost along the direction is
    quadratic between such crossings and its curvature jumps across them, so a trial step past one lands on a piece
    whose Newton model has no bearing on the current one. Returns the three steps, infinite where no change lies ahead.
    """
    FRICTION_BLOCKS = qd.static(constraint_solver._friction_blocks(rigid_config))
    # The steps of every regime change along the direction: the root of the normal row, then the two roots of each
    # friction block, infinite where the row or block never crosses
    roots = qd.Vector([qd.math.inf] * qd.static(1 + 2 * len(FRICTION_BLOCKS)), dt=gs.qd_float)
    if qd.abs(rows_jv[0]) > 0.0:
        roots[0] = -cone.jaref[0] / rows_jv[0]
    for i_row_start, width in qd.static(FRICTION_BLOCKS):
        # D^2 T(alpha)^2 = radius^2 with T(alpha)^2 = coef_2 alpha^2 + 2 coef_1 alpha + coef_0
        coef_2 = gs.qd_float(0.0)
        coef_1 = gs.qd_float(0.0)
        coef_0 = gs.qd_float(0.0)
        for i in qd.static(range(i_row_start, i_row_start + width)):
            coef_2 = coef_2 + rows_jv[i] ** 2
            coef_1 = coef_1 + cone.jaref[i] * rows_jv[i]
            coef_0 = coef_0 + cone.jaref[i] ** 2
        coef_0 = coef_0 - (cone.friction[i_row_start] * cone.latch / cone.efc_D[i_row_start]) ** 2
        discriminant = coef_1**2 - coef_2 * coef_0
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
    i_d: int,
    i_b: int,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Per-dof terms of the line search initialization along the search direction.

    The struct holds the squared search direction, the squared gradient, the Gauss (unconstrained) linear and quadratic
    coefficients, and under 'signorini' the magnitude of the linear terms, which sets the rounding scale of the
    derivative along the direction (see func_ls_state_init).
    """
    p = constraint_state.search[i_d, i_b]
    linear = gs.qd_float(0.0)
    quad = gs.qd_float(0.0)
    linear_abs = gs.qd_float(0.0)
    if qd.static(rigid_config.enable_tree_hessian):
        # The gradient holds the slope of the rows too, which leave theirs out (see func_row_alpha_terms), and the
        # energy is the one of the links whose chain the dof ends
        link_momentum = rigid_info.dofs_inertia_sqrt[i_d, i_b] @ rigid_info.dofs_link_acc[i_d, i_b]
        linear = p * constraint_state.grad[i_d, i_b]
        I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
        diag = dyn_info.dofs.armature[I_d]
        if qd.static(rigid_config.integrator == gs.integrator.approximate_implicitfast):
            diag = diag + dyn_state.dofs.damping_implicit[i_d, i_b] * rigid_info.substep_dt[None]
        quad = 0.5 * (link_momentum.norm_sqr() + diag * p**2)
        if qd.static(rigid_config.enable_signorini_contact):
            linear_abs = qd.abs(linear)
    else:
        p_Ma = p * constraint_state.Ma[i_d, i_b]
        p_qf_smooth = p * dyn_state.dofs.qf_smooth[i_d, i_b]
        linear = p_Ma - p_qf_smooth
        quad = 0.5 * p * constraint_state.mv[i_d, i_b]
        if qd.static(rigid_config.enable_signorini_contact):
            linear_abs = qd.abs(p_Ma) + qd.abs(p_qf_smooth)
    return qd.Struct(
        search_sq=p**2,
        grad_sq=constraint_state.grad[i_d, i_b] ** 2,
        linear=linear,
        quad=quad,
        linear_abs=linear_abs,
    )


@qd.func
def func_dof_exit_terms(i_d: int, i_b: int, constraint_state: ConstraintState, rigid_config: qd.template()):
    """Per-dof terms of the convergence test (see func_exit_decision).

    The squared gradient, the descent grad . Mgrad, and for CG the Hager-Zhang products (d . dgrad, dgrad . dMgrad,
    dgrad . Mgrad, d . grad, |d|^2) of the search direction d and the changes dgrad, dMgrad since the last iteration.
    """
    grad = constraint_state.grad[i_d, i_b]
    Mgrad = constraint_state.Mgrad[i_d, i_b]
    terms = func_dof_exit_terms_zero()
    terms.grad_sq = grad**2
    terms.descent = grad * Mgrad
    if qd.static(rigid_config.solver_type == gs.constraint_solver.CG):
        search = constraint_state.search[i_d, i_b]
        dgrad = grad - constraint_state.cg_grad_prev[i_d, i_b]
        dMgrad = Mgrad - constraint_state.cg_Mgrad_prev[i_d, i_b]
        terms.d_dot_dgrad = search * dgrad
        terms.dgrad_dot_dMgrad = dgrad * dMgrad
        terms.dgrad_dot_Mgrad = dgrad * Mgrad
        terms.d_dot_grad = search * grad
        terms.d_sq = search**2
    return terms


# ======================================================================================================================
# ============================================ Register-resident island state ==========================================
# ======================================================================================================================


@qd.func
def func_ls_point_zero():
    """Zero-initialized bracket point (alpha, cost, dcost, d2cost, kink)."""
    return qd.Struct(
        alpha=gs.qd_float(0.0),
        cost=gs.qd_float(0.0),
        dcost=gs.qd_float(0.0),
        d2cost=gs.qd_float(0.0),
        kink=gs.qd_float(0.0),
    )


@qd.func
def func_ls_state_empty():
    """Return an idle per-island line-search register state (phase -1, before func_ls_state_init)."""
    return qd.Struct(
        phase=-1,
        ls_result=0,
        n_alphas=0,
        alphas=qd.Vector.zero(gs.qd_float, 3),
        pt1=func_ls_point_zero(),
        pt2=func_ls_point_zero(),
        is_pt2_updated=0,
        direction=0,
        n_ls_iters=1,
        gtol=gs.qd_float(0.0),
        base_1=gs.qd_float(0.0),
        base_2=gs.qd_float(0.0),
        pt0_dcost=gs.qd_float(0.0),
        pt0_d2cost=gs.qd_float(0.0),
        kink0=gs.qd_float(qd.math.inf),
        alpha_accepted=gs.qd_float(0.0),
        improvement=gs.qd_float(0.0),
    )


@qd.func
def func_ls_state_init(
    ls: qd.template(),
    sums_dofs: qd.template(),
    sums_rows: qd.template(),
    inertia: float,
    kink0: float,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Initialize one island's line search in place from its initialization sums over its dofs (see func_dof_pt0_terms)
    and over its rows (see func_row_pt0_terms), on the island's own inertia scale.

    The first trial step is the Newton step of the quadratic model at alpha = 0, capped at kink0, the nearest step at
    which a cone row changes regime (see func_row_alpha_terms): past it the model no longer describes the cost, and a
    trial far beyond it costs the search a bisection back to the kink.

    Sets ls.phase (3 with ls.ls_result = 1 for a vanishing search direction), ls.gtol, ls.base_1, ls.base_2,
    ls.pt0_dcost, ls.pt0_d2cost, ls.kink0, ls.n_alphas and ls.alphas[0].
    """
    EPS = rigid_info.EPS[None]
    search_norm = qd.sqrt(sums_dofs.search_sq)
    # The mass scale of the convergence tests, see func_exit_decision
    scale = inertia
    ls_ratio = rigid_info.tolerance[None] * rigid_info.ls_tolerance[None]
    LS_NOISE_RATIO = qd.static(10.0)
    if qd.static(not rigid_config.enable_mujoco_compatibility):
        # The gradient norm carries the scale: the line search tolerance then follows the residual left to reduce
        # rather than the inertia, which a solve far from convergence would let dominate.
        scale = qd.sqrt(sums_dofs.grad_sq)
        ls_ratio = qd.max(ls_ratio, LS_NOISE_RATIO * EPS)
    gtol = ls_ratio * search_norm * scale
    if qd.static(rigid_config.enable_signorini_contact):
        # The derivative is a sum of terms that cancel near convergence: below their rounding noise it reads as zero, so
        # a tolerance under that noise is never met and the search only stops at its budget.
        gtol = qd.max(gtol, LS_NOISE_RATIO * EPS * (sums_dofs.linear_abs + sums_rows.linear_abs))
    ls.gtol = gtol
    ls.base_1 = sums_dofs.linear + sums_rows.eq_linear
    ls.base_2 = sums_dofs.quad + sums_rows.eq_quad
    ls.pt0_dcost = sums_dofs.linear + sums_rows.linear
    pt0_d2cost = 2.0 * (sums_dofs.quad + sums_rows.quad)
    if pt0_d2cost <= 0.0:
        pt0_d2cost = EPS
    ls.pt0_d2cost = pt0_d2cost
    ls.kink0 = kink0
    ls.phase = 0
    ls.ls_result = 0
    ls.n_alphas = 1
    alpha_0 = qd.min(-ls.pt0_dcost / pt0_d2cost, kink0)
    if search_norm < EPS:
        ls.phase = 3
        ls.ls_result = 1
        alpha_0 = 0.0
    ls.alphas[0] = alpha_0


@qd.func
def func_bracket_third_candidate(pt1: qd.template(), pt2: qd.template()):
    """Third candidate of a refinement round between the bracket points: the first regime change inside the bracket,
    read off its lower point, else the midpoint."""
    alpha_lo = qd.min(pt1.alpha, pt2.alpha)
    alpha_hi = qd.max(pt1.alpha, pt2.alpha)
    kink = pt1.kink
    if pt2.alpha < pt1.alpha:
        kink = pt2.kink
    candidate = 0.5 * (alpha_lo + alpha_hi)
    if kink > alpha_lo and kink < alpha_hi:
        candidate = kink
    return candidate


@qd.func
def func_ls_state_advance(
    ls: qd.template(), sums_alphas: qd.template(), kinks: qd.types.vector(3), rigid_info: RigidInfo
):
    """Advance one island's line search in place by one transition from the accumulated terms of its pending candidates.

    sums_alphas holds the terms of the ls.n_alphas pending candidates ls.alphas, ls.pt1 and ls.pt2 the bracket points
    carried between rounds as (alpha, cost, dcost, d2cost, kink), kinks the next regime change beyond each candidate
    and ls.kink0 the one beyond alpha = 0 (see func_row_alpha_terms). A walk step stops at the regime change ahead of
    its point and the refinement's third candidate is the first regime change inside the bracket, else its midpoint, so
    every round crosses one piece of the cost.
    """
    EPS = rigid_info.EPS[None]
    max_ls_iters = rigid_info.ls_iterations[None]
    costs = qd.Vector.zero(gs.qd_float, 3)
    dcosts = qd.Vector.zero(gs.qd_float, 3)
    d2costs = qd.Vector.zero(gs.qd_float, 3)
    for i in qd.static(range(3)):
        alpha_i = ls.alphas[i]
        coef_1 = ls.base_1 + sums_alphas.c1[i]
        coef_2 = ls.base_2 + sums_alphas.c2[i]
        costs[i] = alpha_i**2 * coef_2 + alpha_i * coef_1 + sums_alphas.c0[i]
        dcosts[i] = 2.0 * alpha_i * coef_2 + coef_1
        d2costs[i] = 2.0 * coef_2
        if d2costs[i] <= 0.0:
            d2costs[i] = EPS
    ls.n_ls_iters = ls.n_ls_iters + ls.n_alphas

    alphas_next = qd.Vector.zero(gs.qd_float, 3)
    alpha_accepted = gs.qd_float(0.0)
    cost_accepted = gs.qd_float(0.0)
    ls_result = 0
    is_done = False
    is_walking = False

    if ls.phase == 0:
        ls.pt1.alpha = ls.alphas[0]
        ls.pt1.cost = costs[0]
        ls.pt1.dcost = dcosts[0]
        ls.pt1.d2cost = d2costs[0]
        ls.pt1.kink = kinks[0]
        # Costs are shifted deltas from alpha = 0 (see ls_improvement in constraint/data.py): a positive one means no
        # improvement over alpha = 0, which takes its place.
        if ls.pt1.cost > 0.0:
            ls.pt1.alpha = 0.0
            ls.pt1.cost = 0.0
            ls.pt1.dcost = ls.pt0_dcost
            ls.pt1.d2cost = ls.pt0_d2cost
            ls.pt1.kink = ls.kink0
        if qd.abs(ls.pt1.dcost) < ls.gtol:
            if qd.abs(ls.pt1.alpha) < EPS:
                ls_result = 2
            alpha_accepted = ls.pt1.alpha
            cost_accepted = ls.pt1.cost
            is_done = True
        else:
            ls.direction = (ls.pt1.dcost < 0) * 2 - 1
            ls.is_pt2_updated = 0
            ls.pt2 = ls.pt1
            is_walking = True
    elif ls.phase == 1:
        ls.pt1.alpha = ls.alphas[0]
        ls.pt1.cost = costs[0]
        ls.pt1.dcost = dcosts[0]
        ls.pt1.d2cost = d2costs[0]
        ls.pt1.kink = kinks[0]
        if qd.abs(ls.pt1.dcost) < ls.gtol:
            alpha_accepted = ls.pt1.alpha
            cost_accepted = ls.pt1.cost
            is_done = True
        else:
            is_walking = True
    else:
        alpha_best = gs.qd_float(0.0)
        cost_best = gs.qd_float(0.0)
        has_best = False
        for i in qd.static(range(3)):
            if qd.abs(dcosts[i]) < ls.gtol and (not has_best or costs[i] < cost_best):
                alpha_best = ls.alphas[i]
                cost_best = costs[i]
                has_best = True
        if has_best:
            alpha_accepted = alpha_best
            cost_accepted = cost_best
            is_done = True
        else:
            candidates = qd.Struct(alphas=ls.alphas, costs=costs, dcosts=dcosts, d2costs=d2costs, kinks=kinks)
            pt1_status, pt1_alpha_next = constraint_solver.func_update_bracket_no_eval_local(ls.pt1, candidates)
            pt2_status, pt2_alpha_next = constraint_solver.func_update_bracket_no_eval_local(ls.pt2, candidates)
            if pt1_status == 0 and pt2_status == 0:
                if costs[2] >= 0.0:
                    ls_result = 7
                alpha_accepted = ls.alphas[2]
                cost_accepted = costs[2]
                is_done = True
            elif ls.n_ls_iters < max_ls_iters:
                alphas_next[0] = pt1_alpha_next
                alphas_next[1] = pt2_alpha_next
                alphas_next[2] = func_bracket_third_candidate(ls.pt1, ls.pt2)
            else:
                if ls.pt1.cost <= ls.pt2.cost and ls.pt1.cost < 0.0:
                    ls_result = 4
                    alpha_accepted = ls.pt1.alpha
                    cost_accepted = ls.pt1.cost
                elif ls.pt2.cost <= ls.pt1.cost and ls.pt2.cost < 0.0:
                    ls_result = 4
                    alpha_accepted = ls.pt2.alpha
                    cost_accepted = ls.pt2.cost
                else:
                    ls_result = 5
                is_done = True

    if is_walking:
        # One Newton step along the bracket while the derivative keeps its sign and the budget lasts, then the
        # three-candidate refinement between the two bracket points.
        if ls.pt1.dcost * ls.direction <= -ls.gtol and ls.n_ls_iters < max_ls_iters:
            ls.pt2 = ls.pt1
            ls.is_pt2_updated = 1
            alphas_next[0] = ls.pt1.alpha - ls.pt1.dcost / ls.pt1.d2cost
            if ls.direction > 0:
                alphas_next[0] = qd.min(alphas_next[0], ls.pt1.kink)
            ls.n_alphas = 1
            ls.phase = 1
        elif ls.n_ls_iters >= max_ls_iters:
            ls_result = 3
            alpha_accepted = ls.pt1.alpha
            cost_accepted = ls.pt1.cost
            is_done = True
        elif ls.is_pt2_updated == 0:
            ls_result = 6
            alpha_accepted = ls.pt1.alpha
            cost_accepted = ls.pt1.cost
            is_done = True
        else:
            alphas_next[0] = ls.pt1.alpha - ls.pt1.dcost / ls.pt1.d2cost
            alphas_next[1] = ls.pt1.alpha
            alphas_next[2] = func_bracket_third_candidate(ls.pt1, ls.pt2)
            ls.n_alphas = 3
            ls.phase = 2

    improvement = -cost_accepted
    if is_done:
        # Status 7: both brackets stalled and the midpoint does not improve on alpha = 0. Reject the step
        if ls_result == 7:
            alpha_accepted = 0.0
            improvement = 0.0
        ls.phase = 3
    ls.alphas = alphas_next
    ls.alpha_accepted = alpha_accepted
    ls.improvement = improvement
    ls.ls_result = ls_result


@qd.func
def func_exit_decision(
    terms: qd.template(), improvement: float, inertia: float, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Convergence test of one island from its exit terms (see func_dof_exit_terms) and its last line search.

    On the island's own inertia scale, a flat gradient or a stalled improvement stops the iteration, and for Newton the
    descent grad . Mgrad must stay above the tolerance. For CG it also returns the Hager-Zhang conjugate coefficient.
    """
    tol_scaled = inertia * rigid_info.tolerance[None]
    grad_norm = qd.sqrt(terms.grad_sq)
    descent = terms.descent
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
        d_dot_dgrad = terms.d_dot_dgrad
        if is_improved and d_dot_dgrad >= rigid_info.EPS[None]:
            beta_hz = (
                terms.dgrad_dot_Mgrad - 2.0 * (terms.dgrad_dot_dMgrad / d_dot_dgrad) * terms.d_dot_grad
            ) / d_dot_dgrad
            eta_k = -1.0 / qd.max(rigid_info.EPS[None], qd.sqrt(terms.d_sq) * qd.min(gs.qd_float(0.01), grad_norm))
            cg_beta = qd.max(eta_k, beta_hz)
    return is_improved, cg_beta


@qd.func
def func_certify_decision(terms: qd.template(), inertia: float, rigid_info: RigidInfo, rigid_config: qd.template()):
    """Warm-start certificate of one island from its exit terms.

    The warm-started acceleration is kept as the solution when its Newton decrement and, for Newton or the Signorini
    contact, its gradient norm sit below the tolerance.
    """
    tol_scaled = inertia * rigid_info.tolerance[None]
    is_converged = qd.max(0.5 * terms.descent, 0.0) < tol_scaled
    if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton or rigid_config.enable_signorini_contact):
        is_converged = is_converged and qd.sqrt(terms.grad_sq) <= tol_scaled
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
    i_b: int,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """mv = M @ search and jv = J @ search of the islands of one env still iterating, so the cost follows the islands'
    sizes."""
    for i_island in range(island_state.n_islands[i_b]):
        if constraint_state.island.is_improved[i_island, i_b]:
            n_dofs_island = island_state.dof_slices.n_items[i_island, i_b]
            i_d_start = island_state.dof_slices.start[i_island, i_b]
            i_d_end = i_d_start + n_dofs_island
            i_d_range_start = island_state.dof_range_start[i_island, i_b]
            # Without the sparse solve, a row of an island whose dofs are consecutive is read densely over the island's
            # dof range (zero outside its support), whose loads carry no dependent index. The sparse solve reads every
            # row over its support, which is short against the island it belongs to.
            is_dense_read = False
            if qd.static(not rigid_config.sparse_solve and not rigid_config.enable_tree_hessian):
                is_dense_read = i_d_range_start >= 0
            if qd.static(rigid_config.enable_tree_hessian):
                constraint_solver.func_update_island_acc(
                    i_island, i_b, constraint_state.search, dyn_state, island_state, rigid_info
                )
            else:
                for i_d_ in range(i_d_end - i_d_start):
                    i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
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
                    jv = constraint_solver.func_row_dot(
                        i_row, i_b, 0.0, constraint_state.search, constraint_state, rigid_info, rigid_config
                    )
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
    sums_rows = func_row_pt0_terms_zero()
    kink0 = gs.qd_float(qd.math.inf)
    i_row = tid
    while i_row < ne:
        terms, _kink = func_row_pt0_terms(i_row, i_b, ne, nef, ncone, constraint_state, rigid_config, row_kind=1)
        _func_struct_add(sums_rows, terms)
        i_row = i_row + stride
    i_row = ne + tid
    while i_row < nef:
        terms, _kink = func_row_pt0_terms(i_row, i_b, ne, nef, ncone, constraint_state, rigid_config, row_kind=2)
        _func_struct_add(sums_rows, terms)
        i_row = i_row + stride
    if qd.static(rigid_config.enable_elliptic_friction):
        i_cone = tid
        while i_cone < (ncone - nef) // CONE_DIM:
            terms, kink = func_row_pt0_terms(
                nef + i_cone * CONE_DIM, i_b, ne, nef, ncone, constraint_state, rigid_config, row_kind=3
            )
            _func_struct_add(sums_rows, terms)
            kink0 = qd.min(kink0, kink)
            i_cone = i_cone + stride
    i_row = ncone + tid
    while i_row < n_rows:
        terms, _kink = func_row_pt0_terms(i_row, i_b, ne, nef, ncone, constraint_state, rigid_config, row_kind=4)
        _func_struct_add(sums_rows, terms)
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
    sums_alphas = func_row_alpha_terms_zero()
    kinks = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
    i_row = ne + tid
    while i_row < nef:
        terms, _kinks = func_row_alpha_terms(
            i_row, i_b, n_alphas, ne, nef, ncone, alphas, constraint_state, rigid_config, row_kind=2
        )
        _func_struct_add(sums_alphas, terms)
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
            _func_struct_add(sums_alphas, terms)
            kinks = qd.min(kinks, kinks_row)
            i_cone = i_cone + stride
    i_row = ncone + tid
    while i_row < n_rows:
        terms, _kinks = func_row_alpha_terms(
            i_row, i_b, n_alphas, ne, nef, ncone, alphas, constraint_state, rigid_config, row_kind=4
        )
        _func_struct_add(sums_alphas, terms)
        i_row = i_row + stride
    return sums_alphas, kinks


@qd.func
def func_search_single_island_per_env(
    i_b: int,
    tid: int,
    stride: int,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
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
        sums_dofs = func_dof_pt0_terms_zero()
        i_d_ = tid
        while i_d_ < n_dofs:
            i_d = i_d_
            if qd.static(rigid_config.sparse_solve):
                i_d = island_state.dofs_idx[i_d_, i_b]
            _func_struct_add(
                sums_dofs, func_dof_pt0_terms(i_d, i_b, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config)
            )
            i_d_ = i_d_ + stride
        sums_rows, kink0 = func_row_pt0_sums_by_class_per_env(
            i_b, tid, stride, ne, nef, ncone, n_rows, constraint_state, rigid_config
        )
        if qd.static(is_coop):
            for k in qd.static(sums_dofs.keys):
                sums_dofs[k] = su.qd_block_sum(sums_dofs[k])
            for k in qd.static(sums_rows.keys):
                sums_rows[k] = su.qd_block_sum(sums_rows[k])
            if qd.static(rigid_config.enable_signorini_contact):
                kink0 = su.qd_block_min(kink0)
        ls = func_ls_state_empty()
        func_ls_state_init(ls, sums_dofs, sums_rows, island_state.inertia[0, i_b], kink0, rigid_info, rigid_config)
        # Under is_coop the lanes hold identical state, the block sums handing every lane the same bits, so the
        # rounds are uniform across the block
        while ls.phase < 3:
            sums_alphas, kinks = func_row_alpha_sums_by_class_per_env(
                i_b, tid, stride, ls.n_alphas, ne, nef, ncone, n_rows, ls.alphas, constraint_state, rigid_config
            )
            if qd.static(is_coop):
                for k in qd.static(sums_alphas.keys):
                    for i in qd.static(range(3)):
                        if i < ls.n_alphas:
                            sums_alphas[k][i] = su.qd_block_sum(sums_alphas[k][i])
                if qd.static(rigid_config.enable_signorini_contact):
                    for i in qd.static(range(3)):
                        if i < ls.n_alphas:
                            kinks[i] = su.qd_block_min(kinks[i])
            func_ls_state_advance(ls, sums_alphas, kinks, rigid_info)
        # A null step converges the island; otherwise its dofs and rows take the step
        if qd.abs(ls.alpha_accepted) < rigid_info.EPS[None]:
            if tid == 0:
                constraint_state.island.is_improved[0, i_b] = False
        else:
            is_moved = True
            i_d_ = tid
            while i_d_ < n_dofs:
                i_d = i_d_
                if qd.static(rigid_config.sparse_solve):
                    i_d = island_state.dofs_idx[i_d_, i_b]
                constraint_state.qacc[i_d, i_b] = (
                    constraint_state.qacc[i_d, i_b] + constraint_state.search[i_d, i_b] * ls.alpha_accepted
                )
                if qd.static(not rigid_config.enable_tree_hessian):
                    constraint_state.Ma[i_d, i_b] = (
                        constraint_state.Ma[i_d, i_b] + constraint_state.mv[i_d, i_b] * ls.alpha_accepted
                    )
                if qd.static(rigid_config.solver_type == gs.constraint_solver.CG):
                    constraint_state.cg_grad_prev[i_d, i_b] = constraint_state.grad[i_d, i_b]
                    constraint_state.cg_Mgrad_prev[i_d, i_b] = constraint_state.Mgrad[i_d, i_b]
                i_d_ = i_d_ + stride
            i_row = tid
            while i_row < n_rows:
                constraint_state.Jaref[i_row, i_b] = (
                    constraint_state.Jaref[i_row, i_b] + constraint_state.jv[i_row, i_b] * ls.alpha_accepted
                )
                i_row = i_row + stride
        if tid == 0:
            constraint_state.island.ls_improvement[0, i_b] = ls.improvement
    return is_moved


@qd.func
def func_exit_single_island_per_env(
    i_b: int,
    tid: int,
    stride: int,
    island_state: IslandState,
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
        terms = func_dof_exit_terms_zero()
        i_d_ = tid
        while i_d_ < n_dofs:
            i_d = i_d_
            if qd.static(rigid_config.sparse_solve):
                i_d = island_state.dofs_idx[i_d_, i_b]
            _func_struct_add(terms, func_dof_exit_terms(i_d, i_b, constraint_state, rigid_config))
            i_d_ = i_d_ + stride
        if qd.static(is_coop):
            # The Hager-Zhang terms are unused under Newton or certify, see func_dof_exit_terms
            EXIT_KEYS = qd.static(
                ("grad_sq", "descent", "d_dot_dgrad", "dgrad_dot_dMgrad", "dgrad_dot_Mgrad", "d_dot_grad", "d_sq")
                if rigid_config.solver_type == gs.constraint_solver.CG and not certify
                else ("grad_sq", "descent")
            )
            for k in qd.static(EXIT_KEYS):
                terms[k] = su.qd_block_sum(terms[k])
        inertia = island_state.inertia[0, i_b]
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
                        i_d = island_state.dofs_idx[i_d_, i_b]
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
    i_b: int,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Line search of every island of one env by a single thread, then the step applied.

    mv and jv are formed over the islands still moving, then each of them is searched in turn, its state in registers,
    its sums and evaluations sweeping its own dofs and rows through the island-ordered dofs_idx / rows_idx lists. A
    single-island scene forms them over the env, and func_search_single_island_per_env searches its one island by index.

    Returns whether any island moved.
    """
    n_islands = island_state.n_islands[i_b]
    ne = constraint_state.n_rows_equality[i_b]
    nef = ne + constraint_state.n_rows_frictionloss[i_b]
    ncone = nef
    if qd.static(rigid_config.enable_elliptic_friction):
        ncone = ncone + constraint_state.n_rows_cone[i_b]

    is_moved = False
    if qd.static(rigid_config.is_single_island):
        if qd.static(rigid_config.sparse_solve or rigid_config.enable_tree_hessian):
            func_mv_jv_islands_per_env(i_b, dyn_state, island_state, constraint_state, rigid_info, rigid_config)
        else:
            func_mv_jv_dense_per_env(i_b, constraint_state, rigid_info)
        is_moved = func_search_single_island_per_env(
            i_b, 0, 1, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config, is_coop=False
        )
    else:
        func_mv_jv_islands_per_env(i_b, dyn_state, island_state, constraint_state, rigid_info, rigid_config)
        for i_island in range(n_islands):
            if constraint_state.island.is_improved[i_island, i_b]:
                i_d_start = island_state.dof_slices.start[i_island, i_b]
                i_d_end = i_d_start + island_state.dof_slices.n_items[i_island, i_b]
                i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
                i_row_end = i_row_start + constraint_state.island.row_slices.n_items[i_island, i_b]
                i_d_range_start = island_state.dof_range_start[i_island, i_b]
                i_row_range_start = func_list_range_start(constraint_state.island.rows_idx, i_row_start, i_row_end, i_b)
                sums_dofs = func_dof_pt0_terms_zero()
                for i_d_ in range(i_d_end - i_d_start):
                    i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                    _func_struct_add(
                        sums_dofs,
                        func_dof_pt0_terms(i_d, i_b, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config),
                    )
                sums_rows = func_row_pt0_terms_zero()
                kink0 = gs.qd_float(qd.math.inf)
                for i_row_ in range(i_row_end - i_row_start):
                    i_row = func_list_item(
                        constraint_state.island.rows_idx, i_row_, i_row_start, i_row_range_start, i_b
                    )
                    terms, kink = func_row_pt0_terms(
                        i_row, i_b, ne, nef, ncone, constraint_state, rigid_config, row_kind=0
                    )
                    _func_struct_add(sums_rows, terms)
                    kink0 = qd.min(kink0, kink)
                ls = func_ls_state_empty()
                func_ls_state_init(
                    ls, sums_dofs, sums_rows, island_state.inertia[i_island, i_b], kink0, rigid_info, rigid_config
                )
                while ls.phase < 3:
                    sums_alphas = func_row_alpha_terms_zero()
                    kinks = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
                    for i_row_ in range(i_row_end - i_row_start):
                        i_row = func_list_item(
                            constraint_state.island.rows_idx, i_row_, i_row_start, i_row_range_start, i_b
                        )
                        terms, kinks_row = func_row_alpha_terms(
                            i_row,
                            i_b,
                            ls.n_alphas,
                            ne,
                            nef,
                            ncone,
                            ls.alphas,
                            constraint_state,
                            rigid_config,
                            row_kind=0,
                        )
                        _func_struct_add(sums_alphas, terms)
                        kinks = qd.min(kinks, kinks_row)
                    func_ls_state_advance(ls, sums_alphas, kinks, rigid_info)
                # A null step converges the island; otherwise its dofs and rows take the step
                if qd.abs(ls.alpha_accepted) < rigid_info.EPS[None]:
                    ls.alpha_accepted = 0.0
                    constraint_state.island.is_improved[i_island, i_b] = False
                else:
                    is_moved = True
                    for i_d_ in range(i_d_end - i_d_start):
                        i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                        constraint_state.qacc[i_d, i_b] = (
                            constraint_state.qacc[i_d, i_b] + constraint_state.search[i_d, i_b] * ls.alpha_accepted
                        )
                        if qd.static(not rigid_config.enable_tree_hessian):
                            constraint_state.Ma[i_d, i_b] = (
                                constraint_state.Ma[i_d, i_b] + constraint_state.mv[i_d, i_b] * ls.alpha_accepted
                            )
                        if qd.static(rigid_config.solver_type == gs.constraint_solver.CG):
                            constraint_state.cg_grad_prev[i_d, i_b] = constraint_state.grad[i_d, i_b]
                            constraint_state.cg_Mgrad_prev[i_d, i_b] = constraint_state.Mgrad[i_d, i_b]
                    for i_row_ in range(i_row_end - i_row_start):
                        i_row = func_list_item(
                            constraint_state.island.rows_idx, i_row_, i_row_start, i_row_range_start, i_b
                        )
                        constraint_state.Jaref[i_row, i_b] = (
                            constraint_state.Jaref[i_row, i_b] + constraint_state.jv[i_row, i_b] * ls.alpha_accepted
                        )
                constraint_state.island.ls_improvement[i_island, i_b] = ls.improvement
    return is_moved


@qd.func
def func_exit_islands_serial_per_env(
    i_b: int,
    island_state: IslandState,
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
    n_islands = island_state.n_islands[i_b]
    is_improved_any = False
    if qd.static(rigid_config.is_single_island):
        is_improved_any = func_exit_single_island_per_env(
            i_b, 0, 1, island_state, constraint_state, rigid_info, rigid_config, is_coop=False, certify=certify
        )
    else:
        for i_island in range(n_islands):
            if constraint_state.island.is_improved[i_island, i_b]:
                i_d_start = island_state.dof_slices.start[i_island, i_b]
                i_d_end = i_d_start + island_state.dof_slices.n_items[i_island, i_b]
                i_d_range_start = island_state.dof_range_start[i_island, i_b]
                terms = func_dof_exit_terms_zero()
                for i_d_ in range(i_d_end - i_d_start):
                    i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                    _func_struct_add(terms, func_dof_exit_terms(i_d, i_b, constraint_state, rigid_config))
                inertia = island_state.inertia[i_island, i_b]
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
                            i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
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
def func_mv_jv_coop_per_env(
    i_b: int,
    tid: int,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Form mv = M @ search over the dofs and jv = J @ search over the rows of one env, by the lanes of its warp.

    Under enable_tree_hessian the lanes update the acceleration of the links instead of mv, one island each.
    """
    BLOCK_DIM = qd.static(32)
    n_dofs = constraint_state.search.shape[0]
    n_rows = constraint_state.n_rows[i_b]
    if qd.static(rigid_config.enable_tree_hessian):
        n_islands = island_state.n_islands[i_b]
        for i_chunk_ in range((n_islands + BLOCK_DIM - 1) // BLOCK_DIM):
            i_island = i_chunk_ * BLOCK_DIM + tid
            if i_island < n_islands:
                if constraint_state.island.is_improved[i_island, i_b]:
                    constraint_solver.func_update_island_acc(
                        i_island, i_b, constraint_state.search, dyn_state, island_state, rigid_info
                    )
        su.qd_warp_sync(rigid_config.backend)
    else:
        i_d = tid
        while i_d < n_dofs:
            mv = gs.qd_float(0.0)
            for j_d in range(rigid_info.dofs_mass_block_start[i_d], rigid_info.dofs_mass_block_end[i_d]):
                mv = mv + rigid_info.mass_mat[i_d, j_d, i_b] * constraint_state.search[j_d, i_b]
            constraint_state.mv[i_d, i_b] = mv
            i_d = i_d + BLOCK_DIM
    i_row = tid
    while i_row < n_rows:
        constraint_state.jv[i_row, i_b] = constraint_solver.func_row_dot(
            i_row, i_b, 0.0, constraint_state.search, constraint_state, rigid_info, rigid_config
        )
        i_row = i_row + BLOCK_DIM
    su.qd_warp_sync(rigid_config.backend)


@qd.func
def func_linesearch_islands_coop_per_env(
    i_b: int,
    tid: int,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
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
    Under 'signorini' the nearest regime change beyond each candidate is min-reduced the same way into sh_ls.kinks.

    Returns whether any island moved.
    """
    BLOCK_DIM = qd.static(32)
    # The regime changes of the 'signorini' cost alone, a single slot otherwise (see func_cone_head_kinks)
    sh_ls = qd.Struct(
        sums=qd.simt.block.SharedArray((10, BLOCK_DIM), gs.qd_float),
        kinks=qd.simt.block.SharedArray(
            qd.static((3, BLOCK_DIM) if rigid_config.enable_signorini_contact else (1, 1)), gs.qd_float
        ),
        alphas=qd.simt.block.SharedArray((3, BLOCK_DIM), gs.qd_float),
        n_alphas=qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_int),
        is_pending=qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_int),
        alpha_accepted=qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_float),
    )
    n_islands = island_state.n_islands[i_b]
    ne = constraint_state.n_rows_equality[i_b]
    nef = ne + constraint_state.n_rows_frictionloss[i_b]
    ncone = nef
    if qd.static(rigid_config.enable_elliptic_friction):
        ncone = ncone + constraint_state.n_rows_cone[i_b]
    func_mv_jv_coop_per_env(i_b, tid, dyn_state, island_state, constraint_state, rigid_info, rigid_config)

    is_moved = False
    for i_chunk_ in range((n_islands + BLOCK_DIM - 1) // BLOCK_DIM):
        i_island_start = i_chunk_ * BLOCK_DIM
        n_islands_chunk = qd.min(n_islands - i_island_start, BLOCK_DIM)
        i_island_last = i_island_start + n_islands_chunk - 1
        i_d_start = island_state.dof_slices.start[i_island_start, i_b]
        i_d_end = (
            island_state.dof_slices.start[i_island_last, i_b] + island_state.dof_slices.n_items[i_island_last, i_b]
        )
        i_row_start = constraint_state.island.row_slices.start[i_island_start, i_b]
        i_row_end = (
            constraint_state.island.row_slices.start[i_island_last, i_b]
            + constraint_state.island.row_slices.n_items[i_island_last, i_b]
        )
        i_d_range_start = func_chunk_dof_range_start(
            i_b, tid, i_island_start, n_islands_chunk, i_d_start, i_d_end, island_state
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
            is_improved = qd.cast(constraint_state.island.is_improved[i_island, i_b], qd.u1)
        for i in qd.static(range(10)):
            sh_ls.sums[i, tid] = 0.0
        if qd.static(rigid_config.enable_signorini_contact):
            for i in qd.static(range(3)):
                sh_ls.kinks[i, tid] = qd.math.inf
        sh_ls.is_pending[tid] = 0
        sh_ls.alpha_accepted[tid] = 0.0
        qd.simt.block.sync()

        # Initialization sums over each island's dofs then rows (an island standing still contributes nothing)
        if is_per_island:
            for j_island_ in range(n_islands_chunk):
                j_island = i_island_start + j_island_
                if constraint_state.island.is_improved[j_island, i_b]:
                    sums_dofs_island = func_dof_pt0_terms_zero()
                    j_d_start = island_state.dof_slices.start[j_island, i_b]
                    j_d_end = j_d_start + island_state.dof_slices.n_items[j_island, i_b]
                    j_d_range_start = island_state.dof_range_start[j_island, i_b]
                    j_d_ = tid
                    while j_d_ < j_d_end - j_d_start:
                        j_d = func_list_item(island_state.dofs_idx, j_d_, j_d_start, j_d_range_start, i_b)
                        _func_struct_add(
                            sums_dofs_island,
                            func_dof_pt0_terms(
                                j_d, i_b, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config
                            ),
                        )
                        j_d_ = j_d_ + BLOCK_DIM
                    sums_rows_island = func_row_pt0_terms_zero()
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
                        _func_struct_add(sums_rows_island, terms)
                        kink0_island = qd.min(kink0_island, kink)
                        j_row_ = j_row_ + BLOCK_DIM
                    for i, k in qd.static(enumerate(sums_dofs_island.keys)):
                        sum_dofs_block = su.qd_block_sum(sums_dofs_island[k])
                        if tid == j_island_:
                            sh_ls.sums[i, tid] = sum_dofs_block
                    for i, k in qd.static(enumerate(sums_rows_island.keys)):
                        sum_rows_block = su.qd_block_sum(sums_rows_island[k])
                        if tid == j_island_:
                            sh_ls.sums[5 + i, tid] = sum_rows_block
                    if qd.static(rigid_config.enable_signorini_contact):
                        kink_min_block = su.qd_block_min(kink0_island)
                        if tid == j_island_:
                            sh_ls.kinks[0, tid] = kink_min_block
            qd.simt.block.sync()
        else:
            for j_chunk_ in range((i_d_end - i_d_start + BLOCK_DIM - 1) // BLOCK_DIM):
                i_d_ = j_chunk_ * BLOCK_DIM + tid
                j_island_ = -1
                terms_dofs = func_dof_pt0_terms_zero()
                if i_d_ < i_d_end - i_d_start:
                    i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                    j_island_ = 0
                    if n_islands_chunk > 1:
                        j_island_ = island_state.dofs_island_idx[i_d, i_b] - i_island_start
                    if constraint_state.island.is_improved[i_island_start + j_island_, i_b]:
                        terms_dofs = func_dof_pt0_terms(
                            i_d, i_b, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config
                        )
                j_island_prev_, j_island_next_ = su.qd_slot_neighbors(tid, j_island_)
                for i, k in qd.static(enumerate(terms_dofs.keys)):
                    su.qd_segment_add(tid, j_island_, j_island_prev_, j_island_next_, i, terms_dofs[k], sh_ls.sums)
                qd.simt.block.sync()
            for j_chunk_ in range((i_row_end - i_row_start + BLOCK_DIM - 1) // BLOCK_DIM):
                i_row_ = j_chunk_ * BLOCK_DIM + tid
                j_island_ = -1
                terms_rows = func_row_pt0_terms_zero()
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
                for i, k in qd.static(enumerate(terms_rows.keys)):
                    su.qd_segment_add(tid, j_island_, j_island_prev_, j_island_next_, 5 + i, terms_rows[k], sh_ls.sums)
                if qd.static(rigid_config.enable_signorini_contact):
                    su.qd_segment_min(tid, j_island_, j_island_prev_, j_island_next_, 0, kink0_row, sh_ls.kinks)
                qd.simt.block.sync()

        # The owner lane closes the initialization of its island and keeps the search state in registers
        ls = func_ls_state_empty()
        if is_improved:
            sums_dofs = func_dof_pt0_terms_zero()
            sums_rows = func_row_pt0_terms_zero()
            for i, k in qd.static(enumerate(sums_dofs.keys)):
                sums_dofs[k] = sh_ls.sums[i, tid]
            for i, k in qd.static(enumerate(sums_rows.keys)):
                sums_rows[k] = sh_ls.sums[5 + i, tid]
            kink0 = gs.qd_float(qd.math.inf)
            if qd.static(rigid_config.enable_signorini_contact):
                kink0 = sh_ls.kinks[0, tid]
            func_ls_state_init(
                ls, sums_dofs, sums_rows, island_state.inertia[i_island, i_b], kink0, rigid_info, rigid_config
            )
        qd.simt.block.sync()
        is_pending = ls.phase >= 0 and ls.phase < 3
        sh_ls.is_pending[tid] = is_pending
        sh_ls.n_alphas[tid] = ls.n_alphas
        for i in qd.static(range(3)):
            sh_ls.alphas[i, tid] = ls.alphas[i]
        for i in qd.static(range(10)):
            sh_ls.sums[i, tid] = 0.0
        if qd.static(rigid_config.enable_signorini_contact):
            for i in qd.static(range(3)):
                sh_ls.kinks[i, tid] = qd.math.inf
        qd.simt.block.sync()

        # Lockstep rounds: one sweep of the chunk's rows evaluates every pending island's candidates
        while su.qd_block_any(is_pending):
            if is_per_island:
                for j_island_ in range(n_islands_chunk):
                    if sh_ls.is_pending[j_island_] != 0:
                        j_island = i_island_start + j_island_
                        sums_alphas_island = func_row_alpha_terms_zero()
                        kinks_island = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
                        alphas_island = qd.Vector(
                            [sh_ls.alphas[0, j_island_], sh_ls.alphas[1, j_island_], sh_ls.alphas[2, j_island_]]
                        )
                        n_alphas_island = sh_ls.n_alphas[j_island_]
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
                            _func_struct_add(sums_alphas_island, terms)
                            kinks_island = qd.min(kinks_island, kinks_row)
                            j_row_ = j_row_ + BLOCK_DIM
                        for j, k in qd.static(enumerate(sums_alphas_island.keys)):
                            for i in qd.static(range(3)):
                                sum_alphas_block = su.qd_block_sum(sums_alphas_island[k][i])
                                if tid == j_island_:
                                    sh_ls.sums[3 * j + i, tid] = sum_alphas_block
                        if qd.static(rigid_config.enable_signorini_contact):
                            for i in qd.static(range(3)):
                                kink_min_block = su.qd_block_min(kinks_island[i])
                                if tid == j_island_:
                                    sh_ls.kinks[i, tid] = kink_min_block
                qd.simt.block.sync()
            else:
                for j_chunk_ in range((i_row_end - i_row_start + BLOCK_DIM - 1) // BLOCK_DIM):
                    i_row_ = j_chunk_ * BLOCK_DIM + tid
                    j_island_ = -1
                    terms = func_row_alpha_terms_zero()
                    kinks_row = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
                    if i_row_ < i_row_end - i_row_start:
                        i_row = func_list_item(
                            constraint_state.island.rows_idx, i_row_, i_row_start, i_row_range_start, i_b
                        )
                        j_island_ = 0
                        if n_islands_chunk > 1:
                            j_island_ = constraint_state.island.rows_island_idx[i_row, i_b] - i_island_start
                        if sh_ls.is_pending[j_island_] != 0:
                            alphas_island = qd.Vector(
                                [sh_ls.alphas[0, j_island_], sh_ls.alphas[1, j_island_], sh_ls.alphas[2, j_island_]]
                            )
                            terms, kinks_row = func_row_alpha_terms(
                                i_row,
                                i_b,
                                sh_ls.n_alphas[j_island_],
                                ne,
                                nef,
                                ncone,
                                alphas_island,
                                constraint_state,
                                rigid_config,
                                row_kind=0,
                            )
                    j_island_prev_, j_island_next_ = su.qd_slot_neighbors(tid, j_island_)
                    for j, k in qd.static(enumerate(terms.keys)):
                        for i in qd.static(range(3)):
                            su.qd_segment_add(
                                tid, j_island_, j_island_prev_, j_island_next_, 3 * j + i, terms[k][i], sh_ls.sums
                            )
                    if qd.static(rigid_config.enable_signorini_contact):
                        for i in qd.static(range(3)):
                            su.qd_segment_min(
                                tid, j_island_, j_island_prev_, j_island_next_, i, kinks_row[i], sh_ls.kinks
                            )
                    qd.simt.block.sync()
            if is_pending:
                sums_alphas = func_row_alpha_terms_zero()
                kinks = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
                for j, k in qd.static(enumerate(sums_alphas.keys)):
                    for i in qd.static(range(3)):
                        sums_alphas[k][i] = sh_ls.sums[3 * j + i, tid]
                if qd.static(rigid_config.enable_signorini_contact):
                    for i in qd.static(range(3)):
                        kinks[i] = sh_ls.kinks[i, tid]
                func_ls_state_advance(ls, sums_alphas, kinks, rigid_info)
            qd.simt.block.sync()
            is_pending = ls.phase >= 0 and ls.phase < 3
            sh_ls.is_pending[tid] = is_pending
            sh_ls.n_alphas[tid] = ls.n_alphas
            for i in qd.static(range(3)):
                sh_ls.alphas[i, tid] = ls.alphas[i]
            for i in qd.static(range(9)):
                sh_ls.sums[i, tid] = 0.0
            if qd.static(rigid_config.enable_signorini_contact):
                for i in qd.static(range(3)):
                    sh_ls.kinks[i, tid] = qd.math.inf
            qd.simt.block.sync()

        # The owner records its island's search, a null step converging the island; then the chunk's step is applied
        if ls.phase == 3:
            if qd.abs(ls.alpha_accepted) < rigid_info.EPS[None]:
                ls.alpha_accepted = 0.0
                constraint_state.island.is_improved[i_island, i_b] = False
            constraint_state.island.ls_improvement[i_island, i_b] = ls.improvement
        sh_ls.alpha_accepted[tid] = ls.alpha_accepted
        qd.simt.block.sync()
        if su.qd_block_any(ls.alpha_accepted != 0.0):
            is_moved = True
            i_d_ = tid
            while i_d_ < i_d_end - i_d_start:
                i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                j_island_ = 0
                if n_islands_chunk > 1:
                    j_island_ = island_state.dofs_island_idx[i_d, i_b] - i_island_start
                alpha = sh_ls.alpha_accepted[j_island_]
                constraint_state.qacc[i_d, i_b] = (
                    constraint_state.qacc[i_d, i_b] + constraint_state.search[i_d, i_b] * alpha
                )
                if qd.static(not rigid_config.enable_tree_hessian):
                    constraint_state.Ma[i_d, i_b] = (
                        constraint_state.Ma[i_d, i_b] + constraint_state.mv[i_d, i_b] * alpha
                    )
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
                alpha = sh_ls.alpha_accepted[j_island_]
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
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    certify: qd.template(),
):
    """Convergence test, or under certify the warm-start certificate, of every island of one env by its block.

    Islands come in chunks of BLOCK_DIM as in func_linesearch_islands_coop_per_env: the exit terms are reduced per
    island over the chunk's dofs into sh_exit.sums, the owner lane decides, then the search direction of every dof
    follows its island, whose decision and conjugate coefficient it reads from sh_exit.is_improved and sh_exit.cg_beta.

    Returns whether any island iterates on.
    """
    BLOCK_DIM = qd.static(32)
    is_cg_exit = qd.static(rigid_config.solver_type == gs.constraint_solver.CG and not certify)
    EXIT_KEYS = qd.static(
        ("grad_sq", "descent", "d_dot_dgrad", "dgrad_dot_dMgrad", "dgrad_dot_Mgrad", "d_dot_grad", "d_sq")
        if is_cg_exit
        else ("grad_sq", "descent")
    )
    N_TERMS = qd.static(len(EXIT_KEYS))
    sh_exit = qd.Struct(
        sums=qd.simt.block.SharedArray((N_TERMS, BLOCK_DIM), gs.qd_float),
        is_improved=qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_int),
        cg_beta=qd.simt.block.SharedArray((qd.static(BLOCK_DIM if is_cg_exit else 1),), gs.qd_float),
    )
    n_islands = island_state.n_islands[i_b]
    is_improved_any = False
    for i_chunk_ in range((n_islands + BLOCK_DIM - 1) // BLOCK_DIM):
        i_island_start = i_chunk_ * BLOCK_DIM
        n_islands_chunk = qd.min(n_islands - i_island_start, BLOCK_DIM)
        i_island_last = i_island_start + n_islands_chunk - 1
        i_d_start = island_state.dof_slices.start[i_island_start, i_b]
        i_d_end = (
            island_state.dof_slices.start[i_island_last, i_b] + island_state.dof_slices.n_items[i_island_last, i_b]
        )
        i_d_range_start = func_chunk_dof_range_start(
            i_b, tid, i_island_start, n_islands_chunk, i_d_start, i_d_end, island_state
        )
        i_island = i_island_start + tid
        is_improved_prev = False
        if tid < n_islands_chunk:
            is_improved_prev = qd.cast(constraint_state.island.is_improved[i_island, i_b], qd.u1)
        for i in qd.static(range(N_TERMS)):
            sh_exit.sums[i, tid] = 0.0
        qd.simt.block.sync()
        for j_chunk_ in range((i_d_end - i_d_start + BLOCK_DIM - 1) // BLOCK_DIM):
            i_d_ = j_chunk_ * BLOCK_DIM + tid
            j_island_ = -1
            terms = func_dof_exit_terms_zero()
            if i_d_ < i_d_end - i_d_start:
                i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                j_island_ = 0
                if n_islands_chunk > 1:
                    j_island_ = island_state.dofs_island_idx[i_d, i_b] - i_island_start
                if constraint_state.island.is_improved[i_island_start + j_island_, i_b]:
                    terms = func_dof_exit_terms(i_d, i_b, constraint_state, rigid_config)
            j_island_prev_, j_island_next_ = su.qd_slot_neighbors(tid, j_island_)
            for i, k in qd.static(enumerate(EXIT_KEYS)):
                su.qd_segment_add(tid, j_island_, j_island_prev_, j_island_next_, i, terms[k], sh_exit.sums)
            qd.simt.block.sync()
        is_improved = False
        cg_beta = gs.qd_float(0.0)
        if is_improved_prev:
            terms = func_dof_exit_terms_zero()
            for i, k in qd.static(enumerate(EXIT_KEYS)):
                terms[k] = sh_exit.sums[i, tid]
            inertia = island_state.inertia[i_island, i_b]
            if qd.static(certify):
                is_improved = not func_certify_decision(terms, inertia, rigid_info, rigid_config)
            else:
                is_improved, cg_beta = func_exit_decision(
                    terms, constraint_state.island.ls_improvement[i_island, i_b], inertia, rigid_info, rigid_config
                )
            constraint_state.island.is_improved[i_island, i_b] = is_improved
        qd.simt.block.sync()
        sh_exit.is_improved[tid] = is_improved
        if qd.static(is_cg_exit):
            sh_exit.cg_beta[tid] = cg_beta
        qd.simt.block.sync()
        if su.qd_block_any(is_improved):
            is_improved_any = True
            if qd.static(not certify):
                i_d_ = tid
                while i_d_ < i_d_end - i_d_start:
                    i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                    j_island_ = 0
                    if n_islands_chunk > 1:
                        j_island_ = island_state.dofs_island_idx[i_d, i_b] - i_island_start
                    if sh_exit.is_improved[j_island_] != 0:
                        if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
                            constraint_state.search[i_d, i_b] = -constraint_state.Mgrad[i_d, i_b]
                        else:
                            constraint_state.search[i_d, i_b] = (
                                -constraint_state.Mgrad[i_d, i_b]
                                + sh_exit.cg_beta[j_island_] * constraint_state.search[i_d, i_b]
                            )
                    i_d_ = i_d_ + BLOCK_DIM
        qd.simt.block.sync()
    return is_improved_any
