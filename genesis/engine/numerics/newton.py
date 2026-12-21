"""Batched per-environment Newton solver with preconditioned conjugate gradient (PCG) and line search.

The solver dispatches statically over per-stage `@qd.data_oriented` `HandlerGroup` containers, keeping per-environment
PCG convergence, step bounds, and line-search energies independent across parallel environments.
"""

from enum import IntEnum, IntFlag, auto

import numpy as np

import quadrants as qd

import genesis as gs
from genesis.engine.solvers.base_solver import ERROR_CODE
from genesis.utils.data import ENVS, Config, Data, DataKind, HandlerGroup, Size, field
from genesis.utils.misc import qd_isfinite

from .bcoo import func_add_by_key, func_reduce_triplets, func_set_n_triplets, func_sort_triplets
from .newton_rows import (
    NewtonRowsState,
    NewtonStaticBin,
    func_reduce_static_bin,
    func_read_vec3,
    func_rows_matvec,
    func_rows_precond_invert,
    func_set_row_segments,
    func_write_vec3,
)

NEWTON_SEGMENTS = Size("newton_segments")


class NEWTON_ERROR_CODE(ERROR_CODE):
    """Error flags the Newton solver records in its per-environment errno."""

    INVALID_SOLVE_NAN = auto()
    INVALID_INITIAL_STATE = auto()
    INVALID_FEASIBILITY_PATH = auto()
    SOLVE_EXHAUSTED = auto()
    NON_FINITE_ADHESION_INTENSITY = auto()


class NEWTON_FAILURE(IntEnum):
    """Reason the Newton solve of an environment stopped short of convergence."""

    NONE = 0
    ITERATIONS = 1
    NON_FINITE = 2


class LINE_SEARCH_STATE(IntEnum):
    """Loop state of the line search across all environments."""

    STOPPED = 0
    RUNNING = 1
    MERIT_PROBE = 2


class NEWTON_STATUS(IntFlag):
    """Bitmask summarizing the host-visible status of a Newton solve."""

    RUNNING = 1
    ROWS_OVERFLOW = 2
    SEARCH_OVERFLOW = 4
    TRUNCATED = 8
    FAILED_ITERATIONS = 16


class DofSegmentConfig(Config):
    """Index of the DOF segment of a handler in the Newton rows, keying the kernels that read its rows."""

    segment_idx: int


class NewtonEnvsState(Data, kind=DataKind.SCRATCH, shape=(ENVS,)):
    """Per-environment progress and scalars of the Newton, PCG, and line-search loops."""

    is_active: qd.Tensor = field(bool)
    is_converged: qd.Tensor = field(bool)
    failure: qd.Tensor = field(int)
    n_iterations: qd.Tensor = field(int)
    energy_start: qd.Tensor = field(float)
    energy_trial: qd.Tensor = field(float)
    max_displacement: qd.Tensor = field(float)
    alpha_max: qd.Tensor = field(float)
    alpha_ls: qd.Tensor = field(float)
    is_line_search_active: qd.Tensor = field(bool)
    n_line_search_iterations: qd.Tensor = field(int)
    is_pcg_active: qd.Tensor = field(bool)
    rz: qd.Tensor = field(float)
    rz_next: qd.Tensor = field(float)
    rz_tol: qd.Tensor = field(float)
    p_dot_ap: qd.Tensor = field(float)
    pcg_alpha: qd.Tensor = field(float)
    pcg_beta: qd.Tensor = field(float)
    is_energy_dirty: qd.Tensor = field(bool)


class NewtonLoopsState(Data, kind=DataKind.SCRATCH, shape=()):
    """Device-side loop flags, status word, and required row/triplet capacities."""

    is_newton_running: qd.Tensor = field(qd.i32, ndarray=True)
    is_line_search_running: qd.Tensor = field(qd.i32, ndarray=True)
    is_pcg_running: qd.Tensor = field(qd.i32, ndarray=True)
    n_pcg_iterations_left: qd.Tensor = field(int, ndarray=True)
    status: qd.Tensor = field(qd.i32, ndarray=True)
    n_rows_needed: qd.Tensor = field(int, ndarray=True)
    n_triplets_needed: qd.Tensor = field(int, ndarray=True)
    segments_n_rows: qd.Tensor = field(int, shape=(NEWTON_SEGMENTS,), ndarray=True)


class NewtonInfo(Data, kind=DataKind.CONSTANT, shape=()):
    """Constant tolerances and iteration limits of the Newton solve."""

    max_iterations: qd.Tensor = field(int)
    line_search_max_iterations: qd.Tensor = field(int)
    line_search_shrink: qd.Tensor = field(float)
    displacement_tol: qd.Tensor = field(float)
    pcg_max_iterations: qd.Tensor = field(int)
    pcg_tol: qd.Tensor = field(float)


class NewtonState(Data, kind=DataKind.STATE):
    """Fixed-size data container of the batched Newton solver."""

    envs: NewtonEnvsState
    loops: NewtonLoopsState
    info: NewtonInfo
    static_bin: NewtonStaticBin


# ------------------------------------------------------------------------------------
# ----------------------------- per-stage handler groups -----------------------------
# ------------------------------------------------------------------------------------


@qd.data_oriented
class DofHandlers(HandlerGroup):
    """Handlers owning degrees of freedom (row-based or matrix-free) in the Newton solve."""

    @qd.func
    def func_accumulate_rows(self, loops: NewtonLoopsState) -> int:
        n_rows_total = gs.qd_int(0)
        for i_seg, handler in qd.static(enumerate(self.items)):
            n_rows = handler.func_count_rows()
            loops.segments_n_rows[i_seg] = n_rows
            n_rows_total = n_rows_total + n_rows
        return n_rows_total

    @qd.func(requires_top_level=True)
    def func_init_solve(self, envs: NewtonEnvsState):
        for handler in qd.static(self.items):
            handler.func_init_solve(envs)

    @qd.func(requires_top_level=True)
    def func_derive_solve_scope(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        for handler in qd.static(self.items):
            handler.func_derive_solve_scope(newton_rows, envs)

    @qd.func(requires_top_level=True)
    def func_retrieve_solution(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        for handler in qd.static(self.items):
            handler.func_retrieve_solution(newton_rows, envs)

    @qd.func(requires_top_level=True)
    def func_scale_direction(self, envs_mask: qd.Tensor, scale: qd.Tensor):
        for handler in qd.static(self.items):
            handler.func_scale_direction(envs_mask, scale)

    @qd.func(requires_top_level=True)
    def func_step_forward(self, envs_mask: qd.Tensor, alpha: qd.Tensor, errno: qd.Tensor):
        for handler in qd.static(self.items):
            handler.func_step_forward(envs_mask, alpha, errno)

    @qd.func(requires_top_level=True)
    def func_commit_solve(self, envs: NewtonEnvsState, errno: qd.Tensor):
        for handler in qd.static(self.items):
            handler.func_commit_solve(envs, errno)


@qd.data_oriented
class AssembleHandlers(HandlerGroup):
    """Handlers adding gradient entries and writing the values of their fixed-sparsity Hessian blocks.

    A handler declares its blocks once as it registers (its DOF segment index and the local 3x3 block pairs of its
    positions, held in `static_patterns` until the static bin plan is built) and writes the value of every position of
    every environment each Newton iteration, its positions following those of the handlers registered before it
    (`func_count_positions`).
    """

    def __init__(self) -> None:
        super().__init__()
        self.static_patterns: list[tuple[int, np.ndarray]] = []

    def add(self, item, segment_idx: int, block_pairs: np.ndarray) -> int:
        """Register a handler with the DOF segment index and the local block pairs of its positions."""
        self.static_patterns.append((segment_idx, block_pairs))
        return super().add(item)

    @qd.func(requires_top_level=True)
    def func_assemble(self, newton_rows: NewtonRowsState, static_bin: NewtonStaticBin, envs: NewtonEnvsState):
        i_position = gs.qd_int(0)
        for handler in qd.static(self.items):
            handler.func_assemble(i_position, newton_rows, static_bin, envs)
            i_position = i_position + handler.func_count_positions()


@qd.data_oriented
class SortedAssembleHandlers(HandlerGroup):
    """Handlers adding gradient entries and Hessian triplets whose positions change between Newton iterations.

    A handler bounds its triplets before the assembly (`func_count_blocks` with `is_bound`, which sizes the capacity)
    and tells whether the staging it assembles into falls short (`func_is_staging_short`), assembles
    (`func_assemble`), then counts its triplets exactly (`func_count_blocks`) and writes them after those of the
    handlers registered before it (`func_write_blocks`).
    """

    @qd.func
    def func_is_staging_short(self) -> bool:
        is_short = False
        for handler in qd.static(self.items):
            is_short = handler.func_is_staging_short() or is_short
        return is_short

    @qd.func(requires_top_level=True)
    def func_assemble(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        for handler in qd.static(self.items):
            handler.func_assemble(newton_rows, envs)

    @qd.func
    def func_count(self, is_bound: qd.template()) -> int:
        n_triplets = gs.qd_int(0)
        for handler in qd.static(self.items):
            n_triplets = n_triplets + handler.func_count_blocks(is_bound)
        return n_triplets

    @qd.func(requires_top_level=True)
    def func_write(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        i_triplet = gs.qd_int(0)
        for i_handler, handler in qd.static(enumerate(self.items)):
            handler.func_write_blocks(i_triplet, newton_rows, envs)
            # No handler follows the last one, so its count would advance a cursor never read
            if qd.static(i_handler < len(self.items) - 1):
                i_triplet = i_triplet + handler.func_count_blocks(is_bound=False)


@qd.data_oriented
class EnergyHandlers(HandlerGroup):
    """Handlers accumulating scalar potential energies into per-environment totals."""

    @qd.func(requires_top_level=True)
    def func_eval_energy(self, energies: qd.Tensor, envs_mask: qd.Tensor):
        for handler in qd.static(self.items):
            handler.func_eval_energy(energies, envs_mask)


@qd.data_oriented
class TermHandlers(HandlerGroup):
    """Handlers maintaining adaptive model parameters across Newton iterations."""

    @qd.func(requires_top_level=True)
    def func_init_solve(self, errno: qd.Tensor):
        for handler in qd.static(self.items):
            handler.func_init_solve(errno)

    @qd.func(requires_top_level=True)
    def func_adapt_parameters(self, envs: NewtonEnvsState):
        for handler in qd.static(self.items):
            handler.func_adapt_parameters(envs)


@qd.data_oriented
class StepFilterHandlers(HandlerGroup):
    """Handlers capping the initial line-search step size `alpha_max` per environment."""

    @qd.func(requires_top_level=True)
    def func_filter_step(self, envs_mask: qd.Tensor, alpha_max: qd.Tensor):
        for handler in qd.static(self.items):
            handler.func_filter_step(envs_mask, alpha_max)


@qd.data_oriented
class KKTHandlers(HandlerGroup):
    """Handlers linearizing and eliminating equality constraints between row and matrix-free DOFs."""

    @qd.func(requires_top_level=True)
    def func_kkt_linearize(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        for handler in qd.static(self.items):
            handler.func_kkt_linearize(newton_rows, envs)

    @qd.func(requires_top_level=True)
    def func_kkt_reduce(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        for handler in qd.static(self.items):
            handler.func_kkt_reduce(newton_rows, envs)

    @qd.func(requires_top_level=True)
    def func_kkt_precondition_slack(self, newton_rows: NewtonRowsState):
        for handler in qd.static(self.items):
            handler.func_kkt_precondition_slack(newton_rows)

    @qd.func(requires_top_level=True)
    def func_kkt_expand(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        for handler in qd.static(self.items):
            handler.func_kkt_expand(newton_rows, envs)

    @qd.func(requires_top_level=True)
    def func_kkt_restrict(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        for handler in qd.static(self.items):
            handler.func_kkt_restrict(newton_rows, envs)


@qd.data_oriented
class KrylovBlockHandlers(HandlerGroup):
    """Handlers owning matrix-free Krylov blocks coupled to `newton_rows` inside PCG."""

    @qd.func(requires_top_level=True)
    def func_krylov_factorize(self, envs: NewtonEnvsState):
        for handler in qd.static(self.items):
            handler.func_krylov_factorize(envs)

    @qd.func(requires_top_level=True)
    def func_krylov_init(self, envs: NewtonEnvsState):
        for handler in qd.static(self.items):
            handler.func_krylov_init(envs)

    @qd.func(requires_top_level=True)
    def func_krylov_matvec(self, envs: NewtonEnvsState):
        for handler in qd.static(self.items):
            handler.func_krylov_matvec(envs)

    @qd.func(requires_top_level=True)
    def func_krylov_step(self, envs: NewtonEnvsState):
        for handler in qd.static(self.items):
            handler.func_krylov_step(envs)

    @qd.func(requires_top_level=True)
    def func_krylov_update_direction(self, envs: NewtonEnvsState):
        for handler in qd.static(self.items):
            handler.func_krylov_update_direction(envs)


@qd.data_oriented
class LineSearchHandlers(HandlerGroup):
    """Handlers customizing direction caps, merit/filter trial acceptance, and feasibility checks."""

    @qd.func(requires_top_level=True)
    def func_reset_energy_penalty(self, envs_mask: qd.Tensor):
        for handler in qd.static(self.items):
            handler.func_reset_energy_penalty(envs_mask)

    @qd.func(requires_top_level=True)
    def func_limit_direction(self, envs: NewtonEnvsState, dof_handlers: qd.template()):
        for handler in qd.static(self.items):
            handler.func_limit_direction(envs, dof_handlers)

    @qd.func(requires_top_level=True)
    def func_probe_merit(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState, loops: NewtonLoopsState):
        for handler in qd.static(self.items):
            handler.func_probe_merit(newton_rows, envs, loops)

    @qd.func(requires_top_level=True)
    def func_evaluate_trial(self, envs: NewtonEnvsState, loops: NewtonLoopsState, info: NewtonInfo):
        for handler in qd.static(self.items):
            handler.func_evaluate_trial(envs, loops, info)

    @qd.func
    def func_check_feasibility(self, i_b: int, is_converged: bool, is_failed: bool, errno: qd.Tensor):
        for handler in qd.static(self.items):
            is_converged, is_failed = handler.func_check_feasibility(i_b, is_converged, is_failed, errno)
        return is_converged, is_failed


@qd.data_oriented
class StateEvolutionHandlers(HandlerGroup):
    """Handlers updating their own history after a Newton solve is accepted."""

    @qd.func(requires_top_level=True)
    def func_evolve(self, envs: NewtonEnvsState, errno: qd.Tensor):
        for handler in qd.static(self.items):
            handler.func_evolve(envs, errno)


class NewtonStages:
    """Build-time registry of per-stage `HandlerGroup`s wired into the Newton solver kernels."""

    def __init__(self) -> None:
        self.dofs = DofHandlers()
        self.assembles = AssembleHandlers()
        self.sorted_assembles = SortedAssembleHandlers()
        self.energies = EnergyHandlers()
        self.terms = TermHandlers()
        self.step_filters = StepFilterHandlers()
        self.kkt = KKTHandlers()
        self.krylov_blocks = KrylovBlockHandlers()
        self.line_search = LineSearchHandlers()
        self.state_evolutions = StateEvolutionHandlers()


# ------------------------------------------------------------------------------------
# ------------------------------- internal solver funcs ------------------------------
# ------------------------------------------------------------------------------------


@qd.func(requires_top_level=True)
def func_check_newton_rows(
    newton_rows: NewtonRowsState,
    newton_state: NewtonState,
    dof_handlers: qd.template(),
    sorted_assemble_handlers: qd.template(),
):
    """Bound the scalar DOFs and sorted-bin triplets of the next assembly and flag ROWS_OVERFLOW past any capacity.

    The bound sizes the capacity alone, so that no assembly overflows: the assembly sorts its exact triplet count.
    """
    for _ in range(1):
        for i_seg in range(newton_state.loops.segments_n_rows.shape[0]):
            newton_state.loops.segments_n_rows[i_seg] = 0
        n_dofs_total = dof_handlers.func_accumulate_rows(newton_state.loops)
        n_triplets_total = sorted_assemble_handlers.func_count(is_bound=True)
        newton_state.loops.n_rows_needed[()] = n_dofs_total
        newton_state.loops.n_triplets_needed[()] = n_triplets_total
        is_staging_short = sorted_assemble_handlers.func_is_staging_short()
        if (
            n_dofs_total > newton_rows.dofs_env_idx.shape[0]
            or n_triplets_total > newton_rows.matrix.triplets_row_idx.shape[0]
            or is_staging_short
        ):
            newton_state.loops.status[()] = newton_state.loops.status[()] | NEWTON_STATUS.ROWS_OVERFLOW


@qd.func(requires_top_level=True)
def func_init_pcg(
    newton_rows: NewtonRowsState,
    newton_state: NewtonState,
    kkt_handlers: qd.template(),
    krylov_handlers: qd.template(),
    errno: qd.Tensor,
):
    """Initialize per-environment PCG from a zero solution with equilibrated block Jacobi preconditioning."""
    BLOCK_DIM = qd.static(256)
    func_rows_precond_invert(newton_rows)
    kkt_handlers.func_kkt_precondition_slack(newton_rows)
    for i_b in range(newton_state.envs.is_active.shape[0]):
        newton_state.envs.is_pcg_active[i_b] = newton_state.envs.is_active[i_b]
        newton_state.envs.rz[i_b] = 0.0
        newton_state.envs.p_dot_ap[i_b] = 0.0
    n_dofs = newton_rows.segments_start[newton_rows.segments_start.shape[0] - 1]
    n_blocks = n_dofs // 3
    qd.loop_config(name="newton_pcg_start_rows", block_dim=BLOCK_DIM)
    for i_blk, tid in qd.ndrange((n_blocks + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
        i_block = i_blk * BLOCK_DIM + tid
        i_b_key = gs.qd_int(-1)
        rz = gs.qd_float(0.0)
        if i_block < n_blocks:
            i_dof = 3 * i_block
            i_b = newton_rows.dofs_env_idx[i_dof]
            r = func_read_vec3(newton_rows.gradient, i_dof)
            z = newton_rows.jacobi[i_block] @ r
            func_write_vec3(newton_rows.solution, i_dof, qd.Vector.zero(gs.qd_float, 3))
            func_write_vec3(newton_rows.r, i_dof, r)
            func_write_vec3(newton_rows.z, i_dof, z)
            func_write_vec3(newton_rows.p, i_dof, z)
            func_write_vec3(newton_rows.Ap, i_dof, qd.Vector.zero(gs.qd_float, 3))
            if newton_state.envs.is_pcg_active[i_b]:
                i_b_key = i_b
                rz = r.dot(z)
        func_add_by_key(i_b_key, rz, newton_state.envs.rz)
    krylov_handlers.func_krylov_init(newton_state.envs)
    for _ in range(1):
        newton_state.loops.is_pcg_running[()] = 0
        newton_state.loops.n_pcg_iterations_left[()] = newton_state.info.pcg_max_iterations[()]
    for i_b in range(newton_state.envs.is_active.shape[0]):
        pcg_tol = newton_state.info.pcg_tol[()]
        rz_init = newton_state.envs.rz[i_b]
        newton_state.envs.rz_tol[i_b] = (pcg_tol * pcg_tol) * qd.abs(rz_init)
        if newton_state.envs.is_pcg_active[i_b]:
            if not qd_isfinite(rz_init) or rz_init < 0.0:
                newton_state.envs.is_pcg_active[i_b] = False
                newton_state.envs.failure[i_b] = NEWTON_FAILURE.NON_FINITE
                qd.atomic_or(errno[i_b], int(NEWTON_ERROR_CODE.INVALID_SOLVE_NAN))
            elif rz_init > 0.0:
                qd.atomic_max(newton_state.loops.is_pcg_running[()], 1)
            else:
                newton_state.envs.is_pcg_active[i_b] = False


@qd.func(requires_top_level=True)
def func_step_pcg(
    newton_rows: NewtonRowsState,
    newton_state: NewtonState,
    kkt_handlers: qd.template(),
    krylov_handlers: qd.template(),
    errno: qd.Tensor,
):
    """Run one per-environment PCG iteration, gating every matvec and preconditioner solve on `is_pcg_active`."""
    BLOCK_DIM = qd.static(256)
    has_extra_dofs = qd.static(krylov_handlers.is_active)
    kkt_handlers.func_kkt_expand(newton_rows, newton_state.envs)
    func_rows_matvec(
        newton_state.envs.is_pcg_active,
        newton_state.envs.p_dot_ap,
        newton_rows,
        has_p_dot_ap=qd.static(not has_extra_dofs),
    )
    n_dofs = newton_rows.segments_start[newton_rows.segments_start.shape[0] - 1]
    n_blocks = n_dofs // 3
    if qd.static(has_extra_dofs):
        kkt_handlers.func_kkt_restrict(newton_rows, newton_state.envs)
        krylov_handlers.func_krylov_matvec(newton_state.envs)
        qd.loop_config(name="newton_pcg_p_dot_ap_rows", block_dim=BLOCK_DIM)
        for i_blk, tid in qd.ndrange((n_dofs + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
            i_dof = i_blk * BLOCK_DIM + tid
            i_b_key = gs.qd_int(-1)
            energy = gs.qd_float(0.0)
            if i_dof < n_dofs:
                i_b = newton_rows.dofs_env_idx[i_dof]
                if newton_state.envs.is_pcg_active[i_b]:
                    i_b_key = i_b
                    energy = newton_rows.p[i_dof] * newton_rows.Ap[i_dof]
            func_add_by_key(i_b_key, energy, newton_state.envs.p_dot_ap)
    for i_b in range(newton_state.envs.is_active.shape[0]):
        if newton_state.envs.is_pcg_active[i_b]:
            p_dot_ap = newton_state.envs.p_dot_ap[i_b]
            pcg_alpha = gs.qd_float(0.0)
            if not qd_isfinite(p_dot_ap) or p_dot_ap <= 0.0:
                newton_state.envs.is_pcg_active[i_b] = False
                newton_state.envs.failure[i_b] = NEWTON_FAILURE.NON_FINITE
                qd.atomic_or(errno[i_b], int(NEWTON_ERROR_CODE.INVALID_SOLVE_NAN))
            else:
                pcg_alpha = newton_state.envs.rz[i_b] / p_dot_ap
            newton_state.envs.pcg_alpha[i_b] = pcg_alpha
        newton_state.envs.rz_next[i_b] = 0.0
        newton_state.envs.p_dot_ap[i_b] = 0.0
    qd.loop_config(name="newton_pcg_step_rows", block_dim=BLOCK_DIM)
    for i_blk, tid in qd.ndrange((n_blocks + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
        i_block = i_blk * BLOCK_DIM + tid
        i_b_key = gs.qd_int(-1)
        rz = gs.qd_float(0.0)
        if i_block < n_blocks:
            i_dof = 3 * i_block
            i_b = newton_rows.dofs_env_idx[i_dof]
            if newton_state.envs.is_pcg_active[i_b]:
                pcg_alpha = newton_state.envs.pcg_alpha[i_b]
                r = func_read_vec3(newton_rows.r, i_dof) - pcg_alpha * func_read_vec3(newton_rows.Ap, i_dof)
                z = newton_rows.jacobi[i_block] @ r
                func_write_vec3(
                    newton_rows.solution,
                    i_dof,
                    func_read_vec3(newton_rows.solution, i_dof) + pcg_alpha * func_read_vec3(newton_rows.p, i_dof),
                )
                func_write_vec3(newton_rows.r, i_dof, r)
                func_write_vec3(newton_rows.z, i_dof, z)
                i_b_key = i_b
                rz = r.dot(z)
        func_add_by_key(i_b_key, rz, newton_state.envs.rz_next)
    krylov_handlers.func_krylov_step(newton_state.envs)
    for _ in range(1):
        newton_state.loops.n_pcg_iterations_left[()] = newton_state.loops.n_pcg_iterations_left[()] - 1
        newton_state.loops.is_pcg_running[()] = 0
    for i_b in range(newton_state.envs.is_active.shape[0]):
        if newton_state.envs.is_pcg_active[i_b]:
            rz = newton_state.envs.rz[i_b]
            rz_next = newton_state.envs.rz_next[i_b]
            if not qd_isfinite(rz_next) or rz_next < 0.0:
                newton_state.envs.is_pcg_active[i_b] = False
                newton_state.envs.failure[i_b] = NEWTON_FAILURE.NON_FINITE
                qd.atomic_or(errno[i_b], int(NEWTON_ERROR_CODE.INVALID_SOLVE_NAN))
            elif rz_next <= newton_state.envs.rz_tol[i_b]:
                newton_state.envs.rz[i_b] = rz_next
                newton_state.envs.is_pcg_active[i_b] = False
            else:
                newton_state.envs.pcg_beta[i_b] = rz_next / rz
                newton_state.envs.rz[i_b] = rz_next
                if newton_state.loops.n_pcg_iterations_left[()] > 0:
                    qd.atomic_max(newton_state.loops.is_pcg_running[()], 1)
    for i_dof in range(n_dofs):
        newton_rows.Ap[i_dof] = 0.0
        i_b = newton_rows.dofs_env_idx[i_dof]
        if newton_state.envs.is_pcg_active[i_b]:
            newton_rows.p[i_dof] = newton_rows.z[i_dof] + newton_state.envs.pcg_beta[i_b] * newton_rows.p[i_dof]
    krylov_handlers.func_krylov_update_direction(newton_state.envs)


# ------------------------------------------------------------------------------------
# ------------------------------- top-level kernels ----------------------------------
# ------------------------------------------------------------------------------------


# FIXME: quadrants#1039 - the fastcache key misses the fields a data_oriented handler reads through its methods,
# so kernels taking handler groups go without fastcache until the issue is fixed.
@qd.kernel(graph=True)
def kernel_init_newton_solve(
    newton_rows: NewtonRowsState,
    newton_state: NewtonState,
    dof_handlers: qd.template(),
    sorted_assemble_handlers: qd.template(),
    energy_handlers: qd.template(),
    term_handlers: qd.template(),
    errno: qd.Tensor,
):
    """Initialize a Newton solve for all environments and evaluate the starting energy."""
    for _ in range(1):
        newton_state.loops.is_newton_running[()] = 0
    term_handlers.func_init_solve(errno)
    for i_b in range(newton_state.envs.is_active.shape[0]):
        is_active = errno[i_b] == 0
        newton_state.envs.is_active[i_b] = is_active
        newton_state.envs.is_converged[i_b] = False
        newton_state.envs.failure[i_b] = NEWTON_FAILURE.NONE
        newton_state.envs.n_iterations[i_b] = 0
        newton_state.envs.energy_start[i_b] = 0.0
        newton_state.envs.alpha_max[i_b] = 1.0
        newton_state.envs.alpha_ls[i_b] = 1.0
        newton_state.envs.is_energy_dirty[i_b] = False
        if is_active:
            qd.atomic_max(newton_state.loops.is_newton_running[()], 1)
    dof_handlers.func_init_solve(newton_state.envs)
    energy_handlers.func_eval_energy(newton_state.envs.energy_start, newton_state.envs.is_active)
    for _ in range(1):
        newton_state.loops.status[()] = qd.select(
            newton_state.loops.is_newton_running[()] != 0, NEWTON_STATUS.RUNNING, 0
        )
    func_check_newton_rows(newton_rows, newton_state, dof_handlers, sorted_assemble_handlers)


@qd.kernel(graph=True)
def kernel_compute_newton_direction(
    newton_rows: NewtonRowsState,
    newton_state: NewtonState,
    dof_handlers: qd.template(),
    assemble_handlers: qd.template(),
    sorted_assemble_handlers: qd.template(),
    energy_handlers: qd.template(),
    term_handlers: qd.template(),
    kkt_handlers: qd.template(),
    krylov_handlers: qd.template(),
    line_search_handlers: qd.template(),
    errno: qd.Tensor,
):
    """Assemble the Hessian and gradient, solve the linear system with PCG, and prepare the line-search direction.

    The DOF owners derive the scope of the solve (their fixed DOFs and their row layout) before any assembly. The
    static bin is summed along its plan without sorting, and the sorted bin sorts the exact triplet count its handlers
    report once assembled.
    """
    for i_b in range(newton_state.envs.is_active.shape[0]):
        newton_state.envs.is_energy_dirty[i_b] = False
    term_handlers.func_adapt_parameters(newton_state.envs)
    for i_b in range(newton_state.envs.is_active.shape[0]):
        if newton_state.envs.is_energy_dirty[i_b]:
            newton_state.envs.energy_start[i_b] = 0.0
    line_search_handlers.func_reset_energy_penalty(newton_state.envs.is_energy_dirty)
    energy_handlers.func_eval_energy(newton_state.envs.energy_start, newton_state.envs.is_energy_dirty)

    for _ in range(1):
        func_set_row_segments(newton_state.loops.segments_n_rows, newton_rows)
    # Every term adds into the gradient, which no assembly order then depends on
    n_dofs = newton_rows.segments_start[newton_rows.segments_start.shape[0] - 1]
    for i_dof in range(n_dofs):
        newton_rows.gradient[i_dof] = 0.0
    dof_handlers.func_derive_solve_scope(newton_rows, newton_state.envs)

    kkt_handlers.func_kkt_linearize(newton_rows, newton_state.envs)
    assemble_handlers.func_assemble(newton_rows, newton_state.static_bin, newton_state.envs)
    func_reduce_static_bin(newton_rows, newton_state.static_bin)
    sorted_assemble_handlers.func_assemble(newton_rows, newton_state.envs)
    for _ in range(1):
        func_set_n_triplets(sorted_assemble_handlers.func_count(is_bound=False), newton_rows.matrix)
    sorted_assemble_handlers.func_write(newton_rows, newton_state.envs)
    func_sort_triplets(newton_rows.matrix)
    n_static_entries = newton_state.static_bin.values.shape[1] * newton_state.static_bin.blocks_idx.shape[0]
    func_reduce_triplets(n_static_entries, newton_rows.matrix, block_scalars=9)

    kkt_handlers.func_kkt_reduce(newton_rows, newton_state.envs)
    krylov_handlers.func_krylov_factorize(newton_state.envs)

    func_init_pcg(newton_rows, newton_state, kkt_handlers, krylov_handlers, errno)
    while qd.graph.do_while(newton_state.loops.is_pcg_running):
        func_step_pcg(newton_rows, newton_state, kkt_handlers, krylov_handlers, errno)

    for i_b in range(newton_state.envs.is_active.shape[0]):
        newton_state.envs.max_displacement[i_b] = 0.0
        newton_state.envs.alpha_max[i_b] = 1.0
        newton_state.envs.alpha_ls[i_b] = 1.0
        newton_state.envs.n_line_search_iterations[i_b] = 0
    dof_handlers.func_retrieve_solution(newton_rows, newton_state.envs)
    for _ in range(1):
        newton_state.loops.is_line_search_running[()] = int(LINE_SEARCH_STATE.STOPPED)
    for i_b in range(newton_state.envs.is_active.shape[0]):
        is_active = newton_state.envs.is_active[i_b]
        if is_active:
            max_disp = newton_state.envs.max_displacement[i_b]
            newton_state.envs.is_converged[i_b] = max_disp < newton_state.info.displacement_tol[()]
            if not (qd_isfinite(max_disp) and qd_isfinite(newton_state.envs.energy_start[i_b])):
                newton_state.envs.failure[i_b] = NEWTON_FAILURE.NON_FINITE
            qd.atomic_max(newton_state.loops.is_line_search_running[()], int(LINE_SEARCH_STATE.RUNNING))
        newton_state.envs.is_line_search_active[i_b] = is_active
    line_search_handlers.func_limit_direction(newton_state.envs, dof_handlers)


@qd.kernel(graph=True)
def kernel_line_search(
    newton_rows: NewtonRowsState,
    newton_state: NewtonState,
    dof_handlers: qd.template(),
    sorted_assemble_handlers: qd.template(),
    energy_handlers: qd.template(),
    step_filter_handlers: qd.template(),
    line_search_handlers: qd.template(),
    errno: qd.Tensor,
):
    """Bound the step, run per-environment backtracking line search, and finish the Newton iteration."""
    has_custom_ls = qd.static(line_search_handlers.is_active)
    func_check_newton_rows(newton_rows, newton_state, dof_handlers, sorted_assemble_handlers)
    step_filter_handlers.func_filter_step(newton_state.envs.is_active, newton_state.envs.alpha_max)
    for i_b in range(newton_state.envs.is_active.shape[0]):
        if newton_state.envs.is_line_search_active[i_b]:
            newton_state.envs.alpha_ls[i_b] = newton_state.envs.alpha_max[i_b]
    while qd.graph.do_while(newton_state.loops.is_line_search_running):
        if qd.static(has_custom_ls):
            line_search_handlers.func_probe_merit(newton_rows, newton_state.envs, newton_state.loops)
        dof_handlers.func_step_forward(newton_state.envs.is_line_search_active, newton_state.envs.alpha_ls, errno)
        for i_b in range(newton_state.envs.is_active.shape[0]):
            newton_state.envs.energy_trial[i_b] = 0.0
        energy_handlers.func_eval_energy(newton_state.envs.energy_trial, newton_state.envs.is_line_search_active)
        for _ in range(1):
            newton_state.loops.is_line_search_running[()] = int(LINE_SEARCH_STATE.STOPPED)
        if qd.static(not has_custom_ls):
            for i_b in range(newton_state.envs.is_active.shape[0]):
                if newton_state.envs.is_line_search_active[i_b]:
                    is_accepted = (
                        newton_state.envs.is_converged[i_b] or newton_state.envs.failure[i_b] != NEWTON_FAILURE.NONE
                    )
                    if not is_accepted:
                        newton_state.envs.n_line_search_iterations[i_b] = (
                            newton_state.envs.n_line_search_iterations[i_b] + 1
                        )
                    if newton_state.envs.energy_trial[i_b] <= newton_state.envs.energy_start[i_b]:
                        is_accepted = True
                    if (
                        newton_state.envs.n_line_search_iterations[i_b]
                        >= newton_state.info.line_search_max_iterations[()]
                    ):
                        is_accepted = True
                    if is_accepted:
                        newton_state.envs.is_line_search_active[i_b] = False
                        newton_state.envs.energy_start[i_b] = newton_state.envs.energy_trial[i_b]
                    else:
                        newton_state.envs.alpha_ls[i_b] = (
                            newton_state.info.line_search_shrink[()] * newton_state.envs.alpha_ls[i_b]
                        )
                        qd.atomic_max(newton_state.loops.is_line_search_running[()], int(LINE_SEARCH_STATE.RUNNING))
        else:
            line_search_handlers.func_evaluate_trial(newton_state.envs, newton_state.loops, newton_state.info)

    for _ in range(1):
        newton_state.loops.is_newton_running[()] = 0
    for i_b in range(newton_state.envs.is_active.shape[0]):
        if newton_state.envs.is_active[i_b]:
            newton_state.envs.n_iterations[i_b] = newton_state.envs.n_iterations[i_b] + 1
            is_converged = newton_state.envs.is_converged[i_b]
            is_failed = newton_state.envs.failure[i_b] != NEWTON_FAILURE.NONE
            if qd.static(has_custom_ls):
                is_converged, is_failed = line_search_handlers.func_check_feasibility(
                    i_b, is_converged, is_failed, errno
                )
            is_converged = is_converged and newton_state.envs.n_iterations[i_b] > 1
            if is_converged or is_failed:
                newton_state.envs.is_active[i_b] = False
            elif newton_state.envs.n_iterations[i_b] >= newton_state.info.max_iterations[()]:
                newton_state.envs.is_active[i_b] = False
                newton_state.envs.failure[i_b] = NEWTON_FAILURE.ITERATIONS
                qd.atomic_or(newton_state.loops.status[()], int(NEWTON_STATUS.FAILED_ITERATIONS))
                if qd.static(has_custom_ls):
                    qd.atomic_or(errno[i_b], int(NEWTON_ERROR_CODE.SOLVE_EXHAUSTED))
            else:
                qd.atomic_max(newton_state.loops.is_newton_running[()], 1)

    for _ in range(1):
        status = (newton_state.loops.status[()] | NEWTON_STATUS.RUNNING) ^ NEWTON_STATUS.RUNNING
        if newton_state.loops.is_newton_running[()] != 0:
            status = status | NEWTON_STATUS.RUNNING
        newton_state.loops.status[()] = status


@qd.kernel(graph=True)
def kernel_commit_newton_solve(
    newton_state: NewtonState, dof_handlers: qd.template(), state_evolution_handlers: qd.template(), errno: qd.Tensor
):
    """Flag non-finite failures in errno, commit the solved state of every DOF handler, then evolve histories."""
    for i_b in range(newton_state.envs.is_active.shape[0]):
        if newton_state.envs.failure[i_b] == NEWTON_FAILURE.NON_FINITE:
            qd.atomic_or(errno[i_b], int(NEWTON_ERROR_CODE.INVALID_SOLVE_NAN))
    dof_handlers.func_commit_solve(newton_state.envs, errno)
    state_evolution_handlers.func_evolve(newton_state.envs, errno)


@qd.kernel(graph=True, fastcache=True)
def kernel_clear_newton_status(bits: int, newton_loops: NewtonLoopsState):
    """Clear the given status bits after the host grows overflowed buffers."""
    for _ in range(1):
        newton_loops.status[()] = newton_loops.status[()] & (~bits)
