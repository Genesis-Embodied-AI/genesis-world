"""Newton solver of the substeps of the implicit material point method (MPM) solver.

The solver builds the sparse-grid warp-sliced ELLPACK (SELL-32) sparsity pattern once per substep, then executes the
entire Newton solve (assembly, preconditioned conjugate gradient (PCG), and backtracking line search) inside a single
captured graph kernel with zero per-iteration host synchronization and bitwise-deterministic accumulation.
"""

from collections.abc import Iterator
from enum import IntEnum
from typing import TYPE_CHECKING

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.constants import backend as gs_backend
from genesis.engine.materials import MPM
from genesis.engine.solvers.mpm_implicit import (
    BLOCK_COORD_BIAS,
    BLOCK_DIM,
    GRAD,
    MAX_KEY_ENVS,
    RIGID_CONTACT,
    MPMImplicitInfo,
    MPMImplicitState,
    MPMSparseGridState,
    NewtonRowsState,
    build_grid,
    func_block_of_key,
    func_gather_shared_stencil,
    func_gather_stencil,
    func_local_cell,
    func_mpm_assemble,
    func_mpm_init_line_search,
    func_mpm_kinetic_energy,
    func_mpm_matvec,
    func_mpm_step_forward,
    func_particle_energy_from_stencil,
    func_q1_stencil,
    func_shared_node_slot,
    func_sorted_particle,
    func_stencil_slots,
    grow_linear_system,
    kernel_build_bcoo_pattern,
    kernel_contact_invweight,
    kernel_mpm_elastic_and_kinetic_adjoint,
    kernel_mpm_finish_polar_R_grad,
    kernel_mpm_g2p,
    kernel_mpm_g2p_grad,
    kernel_mpm_p2g,
    kernel_mpm_p2g_scatter_autodiff,
    kernel_mpm_p2g_velocity_autodiff,
    kernel_mpm_predict,
    kernel_mpm_stage_polar_R,
    kernel_mpm_wall_spring_residual,
    retire_dynamic_data,
)
from genesis.engine.solvers.mpm_solver import MPM_ERROR_CODE, MPMInfo, MPMState
from genesis.engine.solvers.rigid.constraint.backward import kernel_compute_gradients
from genesis.engine.solvers.rigid.constraint.data import ConstraintState
from genesis.engine.solvers.rigid.constraint.solver import func_hessian_and_cholesky_factor_direct
from genesis.engine.solvers.rigid.data import RIGID_ERROR_CODE, DynInfo, DynState, IslandState, RigidInfo
from genesis.grad.bridge import is_recording_launches, no_grad, register_custom_backward
from genesis.utils.bcoo import func_read_sell_block, func_reduce_triplets_values, func_sell_diag_slot
from genesis.utils.data import ENVS, Config, Data, DataItem, DataKind, field, iter_data
from genesis.utils.misc import qd_isfinite, qd_to_numpy
from genesis.utils.simt import (
    ExactSums,
    exclusive_sum_sizes,
    exclusive_sum_unused,
    func_exact_sum_add,
    func_exact_sum_take_block,
    init_exact_sums_bins,
    qd_block_any,
    qd_block_sum,
    radix_sort_sizes,
    radix_sort_unused,
)

from .mpm_rigid_global_newton import (
    LINK_SUM_STRIDE,
    func_add_contact_link_terms,
    func_assemble_mpm_rigid_coupling,
    func_contact_energy_from_disp,
    func_contact_matvec,
    func_mark_constrained_links,
    kernel_mpm_rigid_contact_residual,
)
from .rigid_global_newton import (
    RIGID,
    RIGID_GRAD,
    NewtonRigidDofs,
    NewtonRigidLinks,
    RigidContactStiffness,
    func_link_force_to_dofs,
    func_link_spatial_disp,
    func_rigid_assemble_gradient,
    func_rigid_finish,
    func_rigid_init_line_search,
    func_rigid_init_substep,
    func_rigid_pcg_finish_matvec,
    func_rigid_pcg_matvec_and_disp,
    func_rigid_pcg_start,
    func_rigid_pcg_update,
    func_rigid_step_forward,
    func_rigid_update_constraint,
    kernel_rigid_adjoint_finish,
    kernel_rigid_adjoint_rhs,
    kernel_rigid_adjoint_stage_links,
)

if TYPE_CHECKING:
    from genesis.engine.solvers.base_solver import SimulatorInfo, SimulatorState
    from genesis.engine.solvers.mpm_solver import MPMSolver
    from genesis.engine.solvers.rigid.rigid_solver import RigidSolver


class NEWTON_FAILURE(IntEnum):
    """Reason the Newton solve of an environment stopped short of convergence."""

    NONE = 0
    ITERATIONS = 1
    NON_FINITE = 2


class NewtonEnvs(Data, kind=DataKind.SCRATCH, shape=(ENVS,)):
    """Per-environment progress flags and scalar reductions of the Newton solve, PCG, and line search."""

    is_active: qd.Tensor = field(bool)
    is_converged: qd.Tensor = field(bool)
    failure: qd.Tensor = field(int)
    n_iterations: qd.Tensor = field(int)
    energy_start: qd.Tensor = field(float)
    energy_trial: qd.Tensor = field(float)
    max_displacement: qd.Tensor = field(float)
    alpha: qd.Tensor = field(float)
    is_line_search_active: qd.Tensor = field(bool)
    n_line_search_iterations: qd.Tensor = field(int)
    is_pcg_active: qd.Tensor = field(bool)
    rz: qd.Tensor = field(float)
    rz_next: qd.Tensor = field(float)
    rz_tol: qd.Tensor = field(float)
    p_dot_ap: qd.Tensor = field(float)
    pcg_beta: qd.Tensor = field(float)
    rigid_cost: qd.Tensor = field(float, labels=RIGID)
    # Whether this substep temporarily flagged rigid errno to freeze a failed env (cleared in postprocess)
    is_rigid_frozen: qd.Tensor = field(bool, labels=RIGID)
    # Scalar contact-residual loss differentiated by autodiff in the backward pass, and adjoint PCG breakdown flag
    adjoint_loss: qd.Tensor = field(float, grad=True, labels=GRAD)
    has_adjoint_breakdown: qd.Tensor = field(bool, labels=GRAD)


class NewtonLoops(Data, kind=DataKind.SCRATCH, shape=()):
    """Graph loop flags and non-convergence latch of the Newton solve."""

    is_newton_running: qd.Tensor = field(qd.i32, ndarray=True)
    is_line_search_running: qd.Tensor = field(qd.i32, ndarray=True)
    is_pcg_running: qd.Tensor = field(qd.i32, ndarray=True)
    n_pcg_iterations_left: qd.Tensor = field(int, ndarray=True)
    has_failed_iterations: qd.Tensor = field(int, ndarray=True)
    has_adjoint_breakdown: qd.Tensor = field(qd.i32, ndarray=True, labels=GRAD)


class NewtonState(Data, kind=DataKind.SCRATCH):
    """Per-substep scratch state of the global Newton solve."""

    envs: NewtonEnvs
    loops: NewtonLoops
    rigid_dofs: NewtonRigidDofs = field(labels=RIGID)
    rigid_links: NewtonRigidLinks
    exact_sums: ExactSums


class NewtonInfo(Data, kind=DataKind.CONSTANT, shape=()):
    """Constants of the Newton solve from `MPMOptions`."""

    max_iterations: qd.Tensor = field(int)
    line_search_max_iterations: qd.Tensor = field(int)
    line_search_shrink: qd.Tensor = field(float)
    displacement_tol: qd.Tensor = field(float)
    pcg_max_iterations: qd.Tensor = field(int)
    pcg_tol: qd.Tensor = field(float)
    adjoint_pcg_tol: qd.Tensor = field(float)


class NewtonConfig(Config):
    """Compile-time configuration of the implicit material point method (MPM) and global Newton kernels."""

    # Execution backend (gs.cpu, gs.cuda, gs.metal, etc.)
    backend: gs_backend
    # Whether particles interact with coupled rigid geoms
    has_rigid_contact: bool
    # Whether rigid links store info per environment (RigidOptions.batch_links_info)
    batch_links_info: bool
    # Whether movable rigid dofs join the global Newton unknowns (RIGID_STAGE.CONSTRAINT_SOLVE)
    has_rigid_dofs: bool
    # Whether the rigid solver assembles constraint rows (not RigidOptions.disable_constraint)
    has_rigid_rows: bool


class NewtonData(Data):
    """Fixed-size arrays of the implicit material point method (MPM) and global Newton solve, allocated at build."""

    newton_state: NewtonState
    newton_info: NewtonInfo
    implicit_state: MPMImplicitState
    implicit_info: MPMImplicitInfo


class NewtonSolver:
    """Orchestrator of the implicit material point method (MPM) substep and coupled rigid-MPM global Newton solve.

    Owned and invoked by `LegacyCoupler` during `couple`, `postprocess`, and `reset`.
    """

    def __init__(
        self,
        mpm_solver: "MPMSolver",
        rigid_solver: "RigidSolver",
        sim_state: "SimulatorState",
        sim_info: "SimulatorInfo",
        has_rigid_contact: bool,
        has_rigid_dofs: bool,
        requires_grad: bool = False,
    ) -> None:
        self._mpm_solver = mpm_solver
        self._rigid_solver = rigid_solver
        self._sim_state = sim_state
        self._sim_info = sim_info
        self._has_rigid_contact = has_rigid_contact
        self._has_rigid_dofs = has_rigid_dofs
        self._requires_grad = requires_grad

        self.data_manager: NewtonData | None = None
        self.newton_state: NewtonState | None = None
        self.newton_info: NewtonInfo | None = None
        self.newton_config: NewtonConfig | None = None
        self.implicit_state: MPMImplicitState | None = None
        self.implicit_info: MPMImplicitInfo | None = None
        self._rigid_contact_stiffness: RigidContactStiffness | None = None
        # Dynamically grown sparse grid and linear system, keeping replaced structs alive with freed arrays
        self.sparse_grid: MPMSparseGridState | None = None
        self._sparse_grids_replaced: list[MPMSparseGridState] = []
        self._sparse_grids_deferred: list[MPMSparseGridState] = []
        self.newton_rows: NewtonRowsState | None = None
        self._newton_rows_replaced: list[NewtonRowsState] = []
        self._newton_rows_deferred: list[NewtonRowsState] = []
        self._recorded_substep_buffers: list[tuple[MPMSparseGridState, NewtonRowsState]] = []

    def build(self, n_envs: int) -> None:
        mpm_solver = self._mpm_solver
        mpm_options = mpm_solver.options
        rigid_solver = self._rigid_solver
        rigid_options = rigid_solver._options
        n_envs_ = max(n_envs, 1)

        if n_envs_ > MAX_KEY_ENVS:
            gs.raise_exception(f"The implicit MPM solver supports {MAX_KEY_ENVS} environments at most.")
        cells = np.concatenate((mpm_solver._lower_bound, mpm_solver._upper_bound)) * mpm_solver._grid_density
        if cells.min() < -4 * BLOCK_COORD_BIAS or cells.max() >= 4 * (BLOCK_COORD_BIAS - 1):
            gs.raise_exception(
                f"The MPM domain spans the cells [{cells.min():.0f}, {cells.max():.0f}], beyond the range "
                f"[{-4 * BLOCK_COORD_BIAS}, {4 * (BLOCK_COORD_BIAS - 1)}) of the sparse grid of the implicit solver."
            )

        materials = tuple(mpm_solver._materials_idx)
        liquid_smoothing_velocity = mpm_options.liquid_smoothing_velocity
        if liquid_smoothing_velocity is None:
            liquid_smoothing_velocity = mpm_options.newton_velocity_tol
        liquid_band = liquid_smoothing_velocity * mpm_solver.substep_dt / mpm_solver._dx
        if any(type(material) is MPM.Liquid for material in materials) and liquid_band >= 0.5:
            gs.raise_exception(
                f"The smoothing band of the liquid energy, {liquid_band:.3g} in volume ratio, would soften the liquid "
                "down to half its volume: lower MPMOptions(liquid_smoothing_velocity), "
                "MPMOptions(newton_velocity_tol) or the substep."
            )

        if self._has_rigid_dofs:
            for is_supported, requirement in (
                (rigid_options.friction_cone == gs.friction_cone.pyramidal, "friction_cone=gs.friction_cone.pyramidal"),
                (
                    rigid_options.constraint_solver == gs.constraint_solver.Newton,
                    "constraint_solver=gs.constraint_solver.Newton",
                ),
                (not rigid_options.use_hibernation, "use_hibernation=False"),
                (rigid_options.noslip_iterations == 0, "noslip_iterations=0"),
            ):
                if not is_supported:
                    gs.raise_exception(
                        f"Coupling the rigid solver with the implicit MPM solver requires RigidOptions({requirement}), "
                        "or else LegacyCouplerOptions(rigid_mpm=False)."
                    )

        supported_materials = (MPM.Elastic, MPM.ElastoPlastic, MPM.Liquid, MPM.Muscle, MPM.Sand, MPM.Snow)
        for material in materials:
            if type(material) not in supported_materials:
                gs.raise_exception(
                    "The implicit MPM solver supports the Elastic, ElastoPlastic, Liquid, Muscle, Sand and Snow "
                    f"materials alone, got {type(material).__name__}: set MPMOptions(use_implicit_solver=False)."
                )

        self.newton_config = NewtonConfig(
            backend=gs.backend,
            has_rigid_contact=self._has_rigid_contact,
            batch_links_info=rigid_solver.rigid_config.batch_links_info,
            has_rigid_dofs=self._has_rigid_dofs,
            has_rigid_rows=not rigid_options.disable_constraint,
        )

        wall_sol_params = gu.default_solver_params()
        wall_sol_params[0] = max(mpm_options.wall_timeconst, 2.0 * mpm_solver.substep_dt)
        n_sorted_particles = max((n_envs_ * mpm_solver.n_particles + 255) // 256 * 256, 256)
        n_links = max(rigid_solver.n_links, 1)
        unused: dict[object, bool] = {**radix_sort_unused(), **exclusive_sum_unused()}
        if not self._has_rigid_dofs:
            unused[RIGID] = True
        if not (self._has_rigid_dofs and self._requires_grad):
            unused[RIGID_GRAD] = True
        if not self._has_rigid_contact:
            unused[RIGID_CONTACT] = True
        elif not self._has_rigid_dofs:
            unused[NewtonData.implicit_state.rigid_contacts.product_partner] = True
        if not self._requires_grad:
            unused[GRAD] = True
        # PCG inner products (r . z, p . Ap) scale quadratically with the residual, so fp64 needs bins down to 2^-248
        is_fp64 = gs.np_float == np.float64
        n_exact_bins = 12 if is_fp64 else 8
        exact_exp_min = -248 if is_fp64 else -120
        self.data_manager = NewtonData(
            sizes={
                "envs": n_envs_,
                "dofs": max(rigid_solver.n_dofs, 1),
                "links": n_links,
                "particles": max(mpm_solver.n_particles, 1),
                "sorted_particles": n_sorted_particles,
                NewtonData.newton_state.exact_sums: dict(exact_sum_slots=32, exact_sum_bins=n_exact_bins),
                NewtonData.newton_state.rigid_links.link_sums: dict(
                    exact_sum_slots=LINK_SUM_STRIDE * n_links, exact_sum_bins=8
                ),
                NewtonData.implicit_state.sorted_particles.sorter: radix_sort_sizes(n_sorted_particles),
                NewtonData.implicit_state.sorted_particles.scanner: exclusive_sum_sizes(n_sorted_particles),
            },
            values=dict(
                newton_info=dict(
                    max_iterations=mpm_options.n_newton_iterations,
                    line_search_max_iterations=mpm_options.n_linesearch_iterations,
                    line_search_shrink=mpm_options.linesearch_tau,
                    displacement_tol=mpm_options.newton_velocity_tol * mpm_solver.substep_dt,
                    pcg_max_iterations=mpm_options.n_pcg_iterations,
                    pcg_tol=mpm_options.pcg_threshold,
                    adjoint_pcg_tol=min(mpm_options.pcg_threshold, 1e-24 if gs.np_float == np.float64 else 1e-12),
                ),
                implicit_info=dict(
                    liquid_band=liquid_band,
                    liquid_J_min=0.2,
                    hencky_sigma_min=0.05,
                    extension_sigma_min=0.4,
                    extension_stiffness=20.0,
                    pair_sigma_eps=1e-6,
                    inversion_step_slack=0.9,
                    wall_sol_params=tuple(wall_sol_params.tolist()),
                    contact_min_friction=1e-2,
                ),
            ),
            unused=unused,
            requires_grad=self._requires_grad,
        )
        self.newton_state = self.data_manager.newton_state
        self.newton_info = self.data_manager.newton_info
        self.implicit_state = self.data_manager.implicit_state
        self.implicit_info = self.data_manager.implicit_info
        init_exact_sums_bins(self.newton_state.exact_sums, exp_min=exact_exp_min)
        if self._has_rigid_dofs:
            init_exact_sums_bins(self.newton_state.rigid_links.link_sums)
            self._rigid_contact_stiffness = RigidContactStiffness(
                self.newton_state.rigid_links, rigid_solver.dyn_state.dofs, rigid_solver.dyn_info.links
            )

        # Size the initial grid from the starting particle blocks with slack, then compute rest-state contact weights
        particles_pos = qd_to_numpy(mpm_solver.mpm_state.particles.pos, transpose=True)
        cells_init = np.floor(particles_pos * mpm_solver._inv_dx).astype(gs.np_int)
        envs = np.broadcast_to(np.arange(n_envs_)[:, None, None], (*cells_init.shape[:2], 1))
        particle_blocks = np.unique(np.concatenate((envs, cells_init // BLOCK_DIM), axis=-1).reshape(-1, 4), axis=0)
        octant = np.array([[0, (i >> 2) & 1, (i >> 1) & 1, i & 1] for i in range(8)])
        n_blocks = len(np.unique((particle_blocks[:, None] + octant).reshape(-1, 4), axis=0))
        self.sparse_grid = build_grid(
            mpm_state=mpm_solver.mpm_state,
            implicit_state=self.implicit_state,
            sparse_grid=None,
            mpm_info=mpm_solver.mpm_info,
            errno=mpm_solver._errno,
            sparse_grids_replaced=self._sparse_grids_replaced,
            has_rigid_dofs=self._has_rigid_dofs,
            n_blocks_min=max(2 * n_blocks, 64),
            n_particle_blocks_min=max(2 * len(particle_blocks), 64),
            requires_grad=self._requires_grad,
        )
        kernel_mpm_p2g(
            0,
            self._sim_state,
            mpm_solver.mpm_state,
            self.implicit_state,
            self.sparse_grid,
            self._sim_info,
            mpm_solver.mpm_info,
            mpm_solver.force_fields,
            self._requires_grad,
        )
        n_nodes_init = max(int(qd_to_numpy(self.sparse_grid.n_blocks)) * 64, 1)
        nodes_diagonal = torch.empty((n_nodes_init, 3, 3), dtype=gs.tc_float, device=gs.device)
        kernel_contact_invweight(
            nodes_diagonal,
            mpm_solver.mpm_state,
            self.implicit_state,
            self.sparse_grid,
            mpm_solver.mpm_info,
            self.implicit_info,
        )

    @property
    def data(self) -> Iterator[DataItem]:
        # Fixed-size constants and scratch only: sparse_grid and newton_rows are dynamically resized per-substep scratch
        # carrying no cross-step state and must not break fixed-shape checkpoints.
        if self.data_manager is not None:
            yield from iter_data(self.data_manager, "newton_info")
            yield from iter_data(self.data_manager, "implicit_info")

    def reset(self) -> None:
        """Clear the deferred non-convergence warning latch on scene reset."""
        if self.newton_state is not None:
            kernel_clear_failed_iterations(self.newton_state)

    def _flush_deferred_buffers(self) -> None:
        """Free replaced sparse grids and linear systems once recorded substeps no longer reference them."""
        for grid in self._sparse_grids_deferred:
            retire_dynamic_data(grid, self._sparse_grids_replaced)
        self._sparse_grids_deferred.clear()
        for rows in self._newton_rows_deferred:
            retire_dynamic_data(rows, self._newton_rows_replaced)
        self._newton_rows_deferred.clear()

    def _reverse_solve_substep(self, i_substep: int) -> None:
        """Differentiate the implicit material point method (MPM) and coupled rigid Newton solve."""
        mpm_solver = self._mpm_solver
        rigid_solver = self._rigid_solver
        mpm_state, mpm_info = mpm_solver.mpm_state, mpm_solver.mpm_info
        dyn_state, dyn_info, rigid_info = rigid_solver.dyn_state, rigid_solver.dyn_info, rigid_solver.rigid_info
        island_state = rigid_solver.island_state
        constraint_state = rigid_solver.constraint_solver.constraint_state
        errno = mpm_solver._errno
        sparse_grid, newton_rows = self._recorded_substep_buffers.pop()

        kernel_mpm_g2p_grad(
            mpm_state, self.implicit_state, sparse_grid, newton_rows, mpm_info, self.implicit_info, errno
        )
        if self._has_rigid_dofs:
            kernel_rigid_adjoint_rhs(
                self.newton_state.rigid_dofs,
                dyn_state,
                constraint_state,
                rigid_info,
                self.newton_config.has_rigid_rows,
            )
        for project_psd in (False, True):
            kernel_newton_adjoint_solve(
                self.newton_state,
                mpm_state,
                self.implicit_state,
                sparse_grid,
                newton_rows,
                dyn_state,
                island_state,
                constraint_state,
                self.newton_info,
                mpm_info,
                self.implicit_info,
                dyn_info,
                rigid_info,
                self.newton_config,
                rigid_solver.rigid_config,
                self._rigid_contact_stiffness,
                project_psd,
                errno,
            )
            if project_psd or not qd_to_numpy(self.newton_state.loops.has_adjoint_breakdown):
                break
        kernel_mpm_elastic_and_kinetic_adjoint(
            mpm_state, self.implicit_state, sparse_grid, newton_rows, mpm_info, self.implicit_info
        )
        kernel_mpm_p2g_velocity_autodiff.grad(
            i_substep,
            self._sim_state,
            sparse_grid,
            self._sim_info,
            mpm_info,
            mpm_solver.force_fields,
        )
        kernel_mpm_p2g_scatter_autodiff.grad(mpm_state, self.implicit_state, sparse_grid, mpm_info)
        kernel_mpm_stage_polar_R(
            self.newton_state.envs.adjoint_loss, mpm_state, self.implicit_state, self.newton_config
        )
        if self._has_rigid_dofs:
            kernel_rigid_adjoint_stage_links(
                self.newton_state.rigid_dofs,
                self.newton_state.rigid_links,
                dyn_state.dofs,
                dyn_info.links,
                rigid_info,
                rigid_solver.rigid_config,
            )
        kernel_mpm_wall_spring_residual.grad(
            self.newton_state.envs.adjoint_loss,
            mpm_state,
            self.implicit_state,
            sparse_grid,
            newton_rows,
            dyn_state.links,
            mpm_solver.particle_constraints,
            mpm_info,
            self.implicit_info,
            self.newton_config,
            mpm_solver._is_constrained,
        )
        if self._has_rigid_contact:
            kernel_mpm_rigid_contact_residual.grad(
                self.newton_state.envs.adjoint_loss,
                mpm_state,
                self.implicit_state,
                sparse_grid,
                newton_rows,
                self.newton_state.rigid_links,
                dyn_state.links,
                dyn_state.geoms,
                mpm_info,
                self.implicit_info,
                dyn_info.links,
                dyn_info.geoms,
                rigid_info,
                rigid_solver.collider.sdf.sdf_info,
                self.newton_config,
            )
        kernel_mpm_finish_polar_R_grad(
            self.newton_state.envs.adjoint_loss,
            mpm_state,
            self.implicit_state,
            sparse_grid,
            mpm_info,
            self.newton_config,
        )
        if self._has_rigid_dofs:
            kernel_rigid_adjoint_finish(
                self.newton_state.rigid_dofs,
                self.newton_state.rigid_links,
                dyn_state,
                constraint_state,
                dyn_info.links,
                rigid_info,
                rigid_solver.rigid_config,
                self.newton_config.has_rigid_rows,
            )
            if self.newton_config.has_rigid_rows:
                kernel_compute_gradients(dyn_state, constraint_state, rigid_info, rigid_solver.rigid_config)
        if not self._recorded_substep_buffers:
            self._flush_deferred_buffers()

    @register_custom_backward(_reverse_solve_substep)
    def _solve_substep(self, i_substep: int) -> None:
        mpm_solver = self._mpm_solver
        rigid_solver = self._rigid_solver
        mpm_state, mpm_info = mpm_solver.mpm_state, mpm_solver.mpm_info
        dyn_state, dyn_info, rigid_info = rigid_solver.dyn_state, rigid_solver.dyn_info, rigid_solver.rigid_info
        island_state = rigid_solver.island_state
        constraint_state = rigid_solver.constraint_solver.constraint_state
        errno = mpm_solver._errno
        is_recording = is_recording_launches()

        self.sparse_grid = build_grid(
            mpm_state,
            self.implicit_state,
            self.sparse_grid,
            mpm_info,
            errno,
            self._sparse_grids_deferred if is_recording else self._sparse_grids_replaced,
            self._has_rigid_dofs,
            requires_grad=self._requires_grad,
            defer_retire=is_recording,
        )
        kernel_mpm_p2g(
            i_substep,
            self._sim_state,
            mpm_state,
            self.implicit_state,
            self.sparse_grid,
            self._sim_info,
            mpm_info,
            mpm_solver.force_fields,
            self._requires_grad,
        )
        kernel_mpm_predict(
            mpm_state,
            self.implicit_state,
            self.sparse_grid,
            dyn_state.links,
            dyn_state.geoms,
            mpm_solver.particle_constraints,
            mpm_info,
            self.implicit_info,
            dyn_info.links,
            dyn_info.geoms,
            rigid_info,
            rigid_solver.collider.sdf.sdf_info,
            self.newton_config,
            mpm_solver._is_constrained,
        )
        self.newton_rows = grow_linear_system(
            int(qd_to_numpy(self.sparse_grid.n_blocks)) * 64,
            int(qd_to_numpy(self.implicit_state.sorted_particles.n_tasks)),
            self.newton_rows,
            self._newton_rows_deferred if is_recording else self._newton_rows_replaced,
            defer_retire=is_recording,
        )
        if is_recording:
            self._recorded_substep_buffers.append((self.sparse_grid, self.newton_rows))
        # Build the BCOO/SELL-32 sparsity pattern once per substep. Newton iterations update block values alone.
        kernel_build_bcoo_pattern(self.implicit_state, self.sparse_grid, self.newton_rows)

        kernel_newton_solve(
            self.newton_state,
            mpm_state,
            self.implicit_state,
            self.sparse_grid,
            self.newton_rows,
            dyn_state,
            island_state,
            constraint_state,
            self.newton_info,
            mpm_info,
            self.implicit_info,
            dyn_info,
            rigid_info,
            self.newton_config,
            rigid_solver.rigid_config,
            self._rigid_contact_stiffness,
            errno,
            rigid_solver._errno,
        )
        kernel_mpm_g2p(mpm_state, self.implicit_state, self.sparse_grid, mpm_info, self.implicit_info, errno)

    def solve(self, i_substep: int, cur_substep_global: int) -> None:
        """Run the implicit material point method (MPM) substep (particle-to-grid, prediction, Newton, grid-to-particle)."""
        self._solve_substep(i_substep)
        mpm_options = self._mpm_solver.options
        if not is_recording_launches() and (cur_substep_global + 1) % mpm_options.newton_failure_check_interval == 0:
            if qd_to_numpy(self.newton_state.loops.has_failed_iterations):
                kernel_clear_failed_iterations(self.newton_state)
                gs.logger.warning(
                    "The Newton solve of the implicit MPM solver stopped before converging: raise "
                    "MPMOptions(n_newton_iterations) or loosen MPMOptions(newton_velocity_tol)."
                )

    def unfreeze_rigid(self) -> None:
        """Clear the temporary rigid errno flags set to freeze Newton-failed environments during rigid post-step."""
        kernel_unfreeze_rigid(self.newton_state, self._rigid_solver._errno)


# ------------------------------------------------------------------------------------
# ------------------------------------- energy ---------------------------------------
# ------------------------------------------------------------------------------------


@qd.func(requires_top_level=True)
def func_take_env_exact_sum(
    out: qd.Tensor,
    envs_mask: qd.Tensor,
    exact_sums: ExactSums,
    newton_config: qd.template(),
):
    """Finalize and clear the 32-stripe exact sum for every selected environment."""
    N_LANES = qd.static(1 if newton_config.backend == gs.cpu else 32)
    qd.loop_config(name="newton_take_exact_sum", block_dim=N_LANES)
    for i_b, tid in qd.ndrange(out.shape[0], N_LANES):
        if envs_mask[i_b]:
            total = func_exact_sum_take_block(i_s=0, i_b=i_b, i_lane=tid, exact_sums=exact_sums, n_lanes=N_LANES)
            if tid == 0:
                out[i_b] = total


@qd.func
def _func_particle_total_energy(
    i_p_: int,
    i_p: int,
    i_b: int,
    x_p: qd.types.vector(3),
    w: qd.types.vector(8),
    grad_w: qd.types.matrix(8, 3),
    u_nodes: qd.types.matrix(8, 3),
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    rigid_links: NewtonRigidLinks,
    dyn_state: DynState,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
    dyn_info: DynInfo,
    newton_config: qd.template(),
):
    """Return the combined elastic, wall/spring, and rigid-contact energy of one sorted particle."""
    energy_contact = gs.qd_float(0.0)
    if qd.static(newton_config.has_rigid_contact):
        energy_contact = func_contact_energy_from_disp(
            i_p_,
            i_b,
            x_p,
            u_nodes.transpose() @ w,
            implicit_state,
            rigid_links,
            dyn_state,
            dyn_info,
            newton_config.has_rigid_dofs,
        )
    return func_particle_energy_from_stencil(
        i_p_,
        i_p,
        i_b,
        x_p,
        w,
        grad_w,
        u_nodes,
        energy_contact,
        mpm_state,
        implicit_state,
        mpm_info,
        implicit_info,
    )


@qd.func(requires_top_level=True)
def func_add_energies(
    energies: qd.Tensor,
    envs_mask: qd.Tensor,
    rigid_cost: qd.Tensor,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    rigid_dofs: NewtonRigidDofs,
    rigid_links: NewtonRigidLinks,
    exact_sums: ExactSums,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    newton_config: qd.template(),
    rigid_config: qd.template(),
):
    """Add incremental potential energies of material point method (MPM), rigid contacts and coupled rigid dofs."""
    ENERGY_BLOCK_DIM = qd.static(128)
    n_particles = mpm_state.particles.pos.shape[0]
    if qd.static(newton_config.has_rigid_dofs):
        func_link_spatial_disp(rigid_dofs.x, rigid_links, dyn_state.dofs, dyn_info.links, rigid_info, rigid_config)
    if qd.static(newton_config.backend == gs.cpu):
        for i_p_ in range(implicit_state.sorted_particles.n_valid[None]):
            inv_dx = mpm_info.inv_dx[None]
            i_p, i_b, cell = func_sorted_particle(i_p_, implicit_state.sorted_particles, n_particles)
            if envs_mask[i_b]:
                x_p = mpm_state.particles.pos[i_p, i_b]
                fx = x_p * inv_dx - cell.cast(gs.qd_float)
                w, grad_w = func_q1_stencil(fx, inv_dx)
                slots = func_stencil_slots(i_p_, cell, implicit_state.sorted_particles, sparse_grid)
                u_nodes = func_gather_stencil(slots, sparse_grid.nodes_u)
                energy_particle = _func_particle_total_energy(
                    i_p_,
                    i_p,
                    i_b,
                    x_p,
                    w,
                    grad_w,
                    u_nodes,
                    mpm_state,
                    implicit_state,
                    rigid_links,
                    dyn_state,
                    mpm_info,
                    implicit_info,
                    dyn_info,
                    newton_config,
                )
                func_exact_sum_add(i_p_ & 31, i_b, energy_particle, exact_sums)
    else:
        qd.loop_config(name="mpm_energy_shared", block_dim=ENERGY_BLOCK_DIM)
        for i_pblk, tid in qd.ndrange(sparse_grid.n_particle_blocks[None], ENERGY_BLOCK_DIM):
            sh_u = qd.simt.block.SharedArray((125, 3), gs.qd_float)
            i_b, block = func_block_of_key(sparse_grid.particle_blocks_key[i_pblk])
            if envs_mask[i_b]:
                if tid < 125:
                    i_n = func_shared_node_slot(i_pblk, tid, sparse_grid)
                    u_n = sparse_grid.nodes_u[i_n]
                    for i in qd.static(range(3)):
                        sh_u[tid, i] = u_n[i]
                qd.simt.block.sync()
                inv_dx = mpm_info.inv_dx[None]
                block_origin = block * 4
                i_p_start = sparse_grid.particle_blocks_start[i_pblk]
                i_p_end = sparse_grid.particle_blocks_start[i_pblk + 1]
                energy_lane = gs.qd_float(0.0)
                for i_chunk_ in range((i_p_end - i_p_start + ENERGY_BLOCK_DIM - 1) // ENERGY_BLOCK_DIM):
                    i_p_ = i_p_start + i_chunk_ * ENERGY_BLOCK_DIM + tid
                    if i_p_ < i_p_end:
                        i_p = implicit_state.sorted_particles.particles_idx[i_p_] - i_b * n_particles
                        i_local = gs.qd_int(implicit_state.sorted_particles.keys[i_p_] & qd.u64(63))
                        local_cell = func_local_cell(i_local)
                        cell = block_origin + local_cell
                        x_p = mpm_state.particles.pos[i_p, i_b]
                        fx = x_p * inv_dx - cell.cast(gs.qd_float)
                        w, grad_w = func_q1_stencil(fx, inv_dx)
                        u_nodes = func_gather_shared_stencil(local_cell, sh_u)
                        energy_lane += _func_particle_total_energy(
                            i_p_,
                            i_p,
                            i_b,
                            x_p,
                            w,
                            grad_w,
                            u_nodes,
                            mpm_state,
                            implicit_state,
                            rigid_links,
                            dyn_state,
                            mpm_info,
                            implicit_info,
                            dyn_info,
                            newton_config,
                        )
                warp_energy = qd_block_sum(energy_lane)
                if (tid & 31) == 0:
                    func_exact_sum_add(i_pblk & 31, i_b, warp_energy, exact_sums)
            qd.simt.block.sync()
    func_mpm_kinetic_energy(envs_mask, sparse_grid, exact_sums, mpm_info, newton_config)
    func_take_env_exact_sum(energies, envs_mask, exact_sums, newton_config)
    if qd.static(newton_config.has_rigid_dofs):
        func_rigid_update_constraint(
            rigid_cost,
            rigid_dofs,
            dyn_state,
            island_state,
            constraint_state,
            rigid_info,
            rigid_config,
            newton_config.has_rigid_rows,
        )
        for i_b in range(energies.shape[0]):
            if envs_mask[i_b]:
                energies[i_b] = energies[i_b] + rigid_info.substep_dt[None] ** 4 * rigid_cost[i_b]


@qd.func(requires_top_level=True)
def func_init_substep(
    newton_state: NewtonState,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    newton_config: qd.template(),
    rigid_config: qd.template(),
    errno: qd.Tensor,
):
    """Initialize the Newton solve of every active environment and evaluate its starting energy."""
    for _ in range(1):
        newton_state.loops.is_newton_running[None] = 0
    for i_b in range(newton_state.envs.is_active.shape[0]):
        is_active = errno[i_b] == 0
        newton_state.envs.is_active[i_b] = is_active
        newton_state.envs.is_converged[i_b] = False
        newton_state.envs.failure[i_b] = NEWTON_FAILURE.NONE
        newton_state.envs.n_iterations[i_b] = 0
        newton_state.envs.energy_start[i_b] = 0.0
        if is_active:
            qd.atomic_max(newton_state.loops.is_newton_running[None], 1)
    if qd.static(newton_config.has_rigid_dofs):
        func_rigid_init_substep(
            newton_state.rigid_dofs,
            dyn_state,
            island_state,
            constraint_state,
            rigid_info,
            rigid_config,
            newton_config.has_rigid_rows,
        )
        func_mark_constrained_links(mpm_state, implicit_state, dyn_state, dyn_info)
    func_add_energies(
        newton_state.envs.energy_start,
        newton_state.envs.is_active,
        newton_state.envs.rigid_cost,
        mpm_state,
        implicit_state,
        sparse_grid,
        newton_state.rigid_dofs,
        newton_state.rigid_links,
        newton_state.exact_sums,
        dyn_state,
        island_state,
        constraint_state,
        mpm_info,
        implicit_info,
        dyn_info,
        rigid_info,
        newton_config,
        rigid_config,
    )


# ------------------------------------------------------------------------------------
# -------------------------- preconditioned conjugate gradient -----------------------
# ------------------------------------------------------------------------------------


@qd.func
def _func_pcg_start_row(i_row: int, newton_rows: NewtonRowsState, eps: float):
    """Initialize one MPM row's block-Jacobi inverse and PCG vectors, returning its r . z contribution."""
    i_slot_diag = func_sell_diag_slot(i_row, newton_rows.matrix)
    diag_block = func_read_sell_block(i_slot_diag, newton_rows.matrix, block_dim=3)
    jacobi = gu.qd_invert_equilibrated_block(diag_block, eps)
    r = newton_rows.gradient[i_row]
    z = jacobi @ r
    newton_rows.jacobi[i_row] = jacobi
    newton_rows.solution[i_row] = qd.Vector.zero(gs.qd_float, 3)
    newton_rows.r[i_row] = r
    newton_rows.z[i_row] = z
    newton_rows.p[i_row] = z
    return r.dot(z)


@qd.func
def _func_pcg_update_row(i_row: int, i_b: int, newton_state: NewtonState, newton_rows: NewtonRowsState):
    """Advance one MPM row's PCG solution, residual and preconditioned residual, returning r . z."""
    denom = newton_state.envs.p_dot_ap[i_b]
    pcg_alpha = gs.qd_float(0.0)
    if qd_isfinite(denom) and denom > 0.0:
        pcg_alpha = newton_state.envs.rz[i_b] / denom
    r = newton_rows.r[i_row] - pcg_alpha * newton_rows.Ap[i_row]
    z = newton_rows.jacobi[i_row] @ r
    newton_rows.solution[i_row] = newton_rows.solution[i_row] + pcg_alpha * newton_rows.p[i_row]
    newton_rows.r[i_row] = r
    newton_rows.z[i_row] = z
    return r.dot(z)


@qd.func(requires_top_level=True)
def _func_mpm_pcg_row_sweep(
    eps: float,
    newton_state: NewtonState,
    sparse_grid: MPMSparseGridState,
    newton_rows: NewtonRowsState,
    newton_config: qd.template(),
    is_start: qd.template(),
):
    """Run the MPM PCG row start (`is_start=True`) or update (`is_start=False`) sweep and accumulate `r . z`."""
    if qd.static(newton_config.backend == gs.cpu):
        for i_row in range(newton_rows.n_rows[None]):
            i_b = newton_rows.rows_env_idx[i_row]
            if newton_state.envs.is_pcg_active[i_b]:
                rz_row = gs.qd_float(0.0)
                # FIXME: quadrants#1181 - a static conditional expression compiles both branches, so the start/update
                # dispatch uses a static if statement instead of an inline ternary.
                if qd.static(is_start):
                    rz_row = _func_pcg_start_row(i_row, newton_rows, eps)
                else:
                    rz_row = _func_pcg_update_row(i_row, i_b, newton_state, newton_rows)
                func_exact_sum_add(i_row & 31, i_b, rz_row, newton_state.exact_sums)
    else:
        qd.loop_config(name="mpm_pcg_start" if is_start else "mpm_pcg_update", block_dim=64)
        for i_blk, tid in qd.ndrange(sparse_grid.n_blocks[None], 64):
            i_row = i_blk * 64 + tid
            i_b = newton_rows.rows_env_idx[i_row]
            rz_lane = gs.qd_float(0.0)
            if newton_state.envs.is_pcg_active[i_b]:
                # FIXME: quadrants#1181 - see the CPU branch above.
                if qd.static(is_start):
                    rz_lane = _func_pcg_start_row(i_row, newton_rows, eps)
                else:
                    rz_lane = _func_pcg_update_row(i_row, i_b, newton_state, newton_rows)
            warp_rz = qd_block_sum(rz_lane)
            if (tid & 31) == 0 and newton_state.envs.is_pcg_active[i_b]:
                func_exact_sum_add(i_blk & 31, i_b, warp_rz, newton_state.exact_sums)


@qd.func(requires_top_level=True)
def func_pcg_start(
    newton_state: NewtonState,
    sparse_grid: MPMSparseGridState,
    newton_rows: NewtonRowsState,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    newton_info: NewtonInfo,
    mpm_info: MPMInfo,
    rigid_info: RigidInfo,
    newton_config: qd.template(),
    rigid_config: qd.template(),
    is_adjoint: qd.template(),
    detect_breakdown: qd.template(),
    errno: qd.Tensor,
):
    """Initialize preconditioned conjugate gradient (PCG) with fused block-Jacobi and rigid preconditioners."""
    for i_b in range(newton_state.envs.is_active.shape[0]):
        newton_state.envs.is_pcg_active[i_b] = newton_state.envs.is_active[i_b]
        newton_state.envs.rz[i_b] = 0.0
        newton_state.envs.rz_next[i_b] = 0.0
        newton_state.envs.p_dot_ap[i_b] = 0.0
        newton_state.envs.pcg_beta[i_b] = 0.0
    _func_mpm_pcg_row_sweep(mpm_info.EPS[None], newton_state, sparse_grid, newton_rows, newton_config, is_start=True)
    if qd.static(newton_config.has_rigid_dofs):
        func_rigid_pcg_start(
            newton_state.envs.is_pcg_active,
            newton_state.rigid_dofs,
            newton_state.exact_sums,
            dyn_state,
            island_state,
            constraint_state,
            rigid_info,
            rigid_config,
            newton_config.has_rigid_rows,
        )
    func_take_env_exact_sum(
        newton_state.envs.rz, newton_state.envs.is_pcg_active, newton_state.exact_sums, newton_config
    )
    N_CHECK_LANES = qd.static(1 if newton_config.backend == gs.cpu else 32)
    n_envs = newton_state.envs.is_active.shape[0]
    qd.loop_config(name="pcg_start_check", block_dim=N_CHECK_LANES)
    for _, tid in qd.ndrange(1, N_CHECK_LANES):
        is_any_running = False
        for i_chunk_ in range((n_envs + N_CHECK_LANES - 1) // N_CHECK_LANES):
            i_b = i_chunk_ * N_CHECK_LANES + tid
            if i_b < n_envs:
                rz = newton_state.envs.rz[i_b]
                pcg_tol = newton_info.pcg_tol[None]
                if qd.static(is_adjoint):
                    pcg_tol = newton_info.adjoint_pcg_tol[None]
                newton_state.envs.rz_tol[i_b] = pcg_tol * qd.abs(rz)
                if newton_state.envs.is_pcg_active[i_b]:
                    is_neg = False
                    if qd.static(detect_breakdown):
                        is_neg = rz < 0.0
                    if not qd_isfinite(rz) or is_neg:
                        newton_state.envs.is_pcg_active[i_b] = False
                        if qd.static(detect_breakdown):
                            newton_state.envs.has_adjoint_breakdown[i_b] = True
                            qd.atomic_max(newton_state.loops.has_adjoint_breakdown[None], 1)
                        elif qd.static(is_adjoint):
                            qd.atomic_or(errno[i_b], MPM_ERROR_CODE.INVALID_SOLVE_NAN)
                        else:
                            newton_state.envs.failure[i_b] = NEWTON_FAILURE.NON_FINITE
                    elif rz > 0.0:
                        is_any_running = True
                    else:
                        newton_state.envs.is_pcg_active[i_b] = False
        if qd.static(N_CHECK_LANES > 1):
            is_any_running = qd_block_any(is_any_running)
        if tid == 0:
            newton_state.loops.is_pcg_running[None] = gs.qd_int(is_any_running)
            newton_state.loops.n_pcg_iterations_left[None] = newton_info.pcg_max_iterations[None]


@qd.func(requires_top_level=True)
def func_pcg_iteration(
    newton_state: NewtonState,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    newton_rows: NewtonRowsState,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    mpm_info: MPMInfo,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    newton_config: qd.template(),
    rigid_config: qd.template(),
    is_adjoint: qd.template(),
    detect_breakdown: qd.template(),
    errno: qd.Tensor,
):
    """Run one fused preconditioned conjugate gradient (PCG) iteration across all active environments."""
    func_mpm_matvec(
        newton_state.envs.is_pcg_active,
        sparse_grid,
        newton_rows,
        newton_state.exact_sums,
        newton_config,
    )
    if qd.static(newton_config.has_rigid_dofs):
        func_rigid_pcg_matvec_and_disp(
            newton_state.envs.is_pcg_active,
            newton_state.envs.pcg_beta,
            newton_state.rigid_dofs,
            newton_state.rigid_links,
            dyn_state,
            constraint_state,
            dyn_info.links,
            rigid_info,
            rigid_config,
            newton_config.has_rigid_rows,
        )
        func_contact_matvec(
            newton_state.envs.is_pcg_active,
            mpm_state,
            implicit_state,
            sparse_grid,
            newton_rows,
            newton_state.rigid_links,
            newton_state.exact_sums,
            dyn_state,
            mpm_info,
            dyn_info,
            newton_config,
        )
        func_rigid_pcg_finish_matvec(
            newton_state.envs.is_pcg_active,
            newton_state.rigid_dofs,
            newton_state.rigid_links,
            newton_state.exact_sums,
            dyn_state.dofs,
            dyn_info.links,
            rigid_info,
            rigid_config,
        )
    func_take_env_exact_sum(
        newton_state.envs.p_dot_ap, newton_state.envs.is_pcg_active, newton_state.exact_sums, newton_config
    )

    _func_mpm_pcg_row_sweep(0.0, newton_state, sparse_grid, newton_rows, newton_config, is_start=False)
    if qd.static(newton_config.has_rigid_dofs):
        func_rigid_pcg_update(
            newton_state.envs.is_pcg_active,
            newton_state.envs.rz,
            newton_state.envs.p_dot_ap,
            newton_state.rigid_dofs,
            newton_state.exact_sums,
            dyn_state,
            island_state,
            constraint_state,
            rigid_info,
            rigid_config,
            newton_config.has_rigid_rows,
        )
    func_take_env_exact_sum(
        newton_state.envs.rz_next, newton_state.envs.is_pcg_active, newton_state.exact_sums, newton_config
    )

    N_CHECK_LANES = qd.static(1 if newton_config.backend == gs.cpu else 32)
    n_envs = newton_state.envs.is_active.shape[0]
    qd.loop_config(name="pcg_beta_check", block_dim=N_CHECK_LANES)
    for _, tid in qd.ndrange(1, N_CHECK_LANES):
        n_left = newton_state.loops.n_pcg_iterations_left[None] - 1
        is_any_running = False
        for i_chunk_ in range((n_envs + N_CHECK_LANES - 1) // N_CHECK_LANES):
            i_b = i_chunk_ * N_CHECK_LANES + tid
            if i_b < n_envs:
                if newton_state.envs.is_pcg_active[i_b]:
                    p_dot_ap = newton_state.envs.p_dot_ap[i_b]
                    rz = newton_state.envs.rz[i_b]
                    rz_next = newton_state.envs.rz_next[i_b]
                    is_neg = False
                    if qd.static(detect_breakdown):
                        is_neg = rz_next < 0.0
                    if not (qd_isfinite(p_dot_ap) and qd_isfinite(rz_next)):
                        newton_state.envs.is_pcg_active[i_b] = False
                        if qd.static(detect_breakdown):
                            newton_state.envs.has_adjoint_breakdown[i_b] = True
                            qd.atomic_max(newton_state.loops.has_adjoint_breakdown[None], 1)
                        elif qd.static(is_adjoint):
                            qd.atomic_or(errno[i_b], MPM_ERROR_CODE.INVALID_SOLVE_NAN)
                        else:
                            newton_state.envs.failure[i_b] = NEWTON_FAILURE.NON_FINITE
                    elif p_dot_ap <= 0.0 or is_neg:
                        newton_state.envs.is_pcg_active[i_b] = False
                        if qd.static(detect_breakdown):
                            newton_state.envs.has_adjoint_breakdown[i_b] = True
                            qd.atomic_max(newton_state.loops.has_adjoint_breakdown[None], 1)
                    elif rz_next <= newton_state.envs.rz_tol[i_b] or n_left <= 0:
                        newton_state.envs.is_pcg_active[i_b] = False
                    else:
                        newton_state.envs.pcg_beta[i_b] = rz_next / rz
                        newton_state.envs.rz[i_b] = rz_next
                        is_any_running = True
                newton_state.envs.rz_next[i_b] = 0.0
                newton_state.envs.p_dot_ap[i_b] = 0.0
        if qd.static(N_CHECK_LANES > 1):
            is_any_running = qd_block_any(is_any_running)
        if tid == 0 and newton_state.loops.is_pcg_running[None] != 0:
            newton_state.loops.n_pcg_iterations_left[None] = n_left
            newton_state.loops.is_pcg_running[None] = gs.qd_int(is_any_running)

    for i_row in range(newton_rows.n_rows[None]):
        i_b = newton_rows.rows_env_idx[i_row]
        if newton_state.envs.is_pcg_active[i_b]:
            newton_rows.p[i_row] = newton_rows.z[i_row] + newton_state.envs.pcg_beta[i_b] * newton_rows.p[i_row]


# ------------------------------------------------------------------------------------
# ----------------------------------- line search ------------------------------------
# ------------------------------------------------------------------------------------


@qd.func(requires_top_level=True)
def func_start_line_search(
    newton_state: NewtonState,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    newton_rows: NewtonRowsState,
    newton_info: NewtonInfo,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
    newton_config: qd.template(),
):
    """Set the Newton direction, check displacement convergence, cap liquid inversion steps and begin line search."""
    for i_b in range(newton_state.envs.is_active.shape[0]):
        newton_state.envs.max_displacement[i_b] = 0.0
        newton_state.envs.alpha[i_b] = 1.0
        newton_state.envs.n_line_search_iterations[i_b] = 0
    func_mpm_init_line_search(
        newton_state.envs.is_active,
        newton_state.envs.max_displacement,
        newton_state.envs.alpha,
        mpm_state,
        implicit_state,
        sparse_grid,
        newton_rows,
        mpm_info,
        implicit_info,
        newton_config,
    )
    if qd.static(newton_config.has_rigid_dofs):
        func_rigid_init_line_search(
            newton_state.envs.is_active, newton_state.envs.max_displacement, newton_state.rigid_dofs
        )
    for _ in range(1):
        newton_state.loops.is_line_search_running[None] = 0
    for i_b in range(newton_state.envs.is_active.shape[0]):
        is_line_search = False
        is_converged = False
        if newton_state.envs.is_active[i_b]:
            max_displacement = newton_state.envs.max_displacement[i_b]
            if not (qd_isfinite(max_displacement) and qd_isfinite(newton_state.envs.energy_start[i_b])):
                newton_state.envs.failure[i_b] = NEWTON_FAILURE.NON_FINITE
            if newton_state.envs.failure[i_b] == NEWTON_FAILURE.NONE:
                is_converged = max_displacement < newton_info.displacement_tol[None]
                if not is_converged:
                    is_line_search = True
                    qd.atomic_max(newton_state.loops.is_line_search_running[None], 1)
        newton_state.envs.is_converged[i_b] = is_converged
        newton_state.envs.is_line_search_active[i_b] = is_line_search
    # Converged environments accept their final step directly without another full-scene energy evaluation
    func_mpm_step_forward(newton_state.envs.is_converged, newton_state.envs.alpha, sparse_grid)
    if qd.static(newton_config.has_rigid_dofs):
        func_rigid_step_forward(newton_state.envs.is_converged, newton_state.envs.alpha, newton_state.rigid_dofs)


@qd.func(requires_top_level=True)
def func_line_search_trial(
    newton_state: NewtonState,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    newton_info: NewtonInfo,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    newton_config: qd.template(),
    rigid_config: qd.template(),
):
    """Evaluate one backtracking trial step for every searching environment and accept or shrink its step size."""
    func_mpm_step_forward(newton_state.envs.is_line_search_active, newton_state.envs.alpha, sparse_grid)
    if qd.static(newton_config.has_rigid_dofs):
        func_rigid_step_forward(
            newton_state.envs.is_line_search_active, newton_state.envs.alpha, newton_state.rigid_dofs
        )
    for i_b in range(newton_state.envs.is_active.shape[0]):
        newton_state.envs.energy_trial[i_b] = 0.0
    func_add_energies(
        newton_state.envs.energy_trial,
        newton_state.envs.is_line_search_active,
        newton_state.envs.rigid_cost,
        mpm_state,
        implicit_state,
        sparse_grid,
        newton_state.rigid_dofs,
        newton_state.rigid_links,
        newton_state.exact_sums,
        dyn_state,
        island_state,
        constraint_state,
        mpm_info,
        implicit_info,
        dyn_info,
        rigid_info,
        newton_config,
        rigid_config,
    )
    for _ in range(1):
        newton_state.loops.is_line_search_running[None] = 0
    for i_b in range(newton_state.envs.is_active.shape[0]):
        if newton_state.envs.is_line_search_active[i_b]:
            newton_state.envs.n_line_search_iterations[i_b] = newton_state.envs.n_line_search_iterations[i_b] + 1
            energy_trial = newton_state.envs.energy_trial[i_b]
            is_accepted = newton_state.envs.failure[i_b] != NEWTON_FAILURE.NONE
            if energy_trial <= newton_state.envs.energy_start[i_b]:
                is_accepted = True
            if newton_state.envs.n_line_search_iterations[i_b] >= newton_info.line_search_max_iterations[None]:
                is_accepted = True
            if is_accepted:
                newton_state.envs.is_line_search_active[i_b] = False
                newton_state.envs.energy_start[i_b] = energy_trial
                if not qd_isfinite(energy_trial):
                    newton_state.envs.failure[i_b] = NEWTON_FAILURE.NON_FINITE
            else:
                newton_state.envs.alpha[i_b] = newton_info.line_search_shrink[None] * newton_state.envs.alpha[i_b]
                qd.atomic_max(newton_state.loops.is_line_search_running[None], 1)


@qd.func(requires_top_level=True)
def func_end_iteration(newton_state: NewtonState, newton_info: NewtonInfo):
    """Stop environments that converged, failed or hit the iteration cap, latching iteration failures."""
    for _ in range(1):
        newton_state.loops.is_newton_running[None] = 0
    for i_b in range(newton_state.envs.is_active.shape[0]):
        if newton_state.envs.is_active[i_b]:
            newton_state.envs.n_iterations[i_b] = newton_state.envs.n_iterations[i_b] + 1
            if newton_state.envs.is_converged[i_b] or newton_state.envs.failure[i_b] != NEWTON_FAILURE.NONE:
                newton_state.envs.is_active[i_b] = False
            elif newton_state.envs.n_iterations[i_b] >= newton_info.max_iterations[None]:
                newton_state.envs.is_active[i_b] = False
                newton_state.envs.failure[i_b] = NEWTON_FAILURE.ITERATIONS
                qd.atomic_max(newton_state.loops.has_failed_iterations[None], 1)
            else:
                qd.atomic_max(newton_state.loops.is_newton_running[None], 1)


@qd.kernel(graph=True, fastcache=True)
def kernel_newton_solve(
    newton_state: NewtonState,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    newton_rows: NewtonRowsState,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    newton_info: NewtonInfo,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    newton_config: qd.template(),
    rigid_config: qd.template(),
    rigid_contact_stiffness: qd.template(),
    errno: qd.Tensor,
    rigid_errno: qd.Tensor,
):
    """Execute the full Newton solve, inner preconditioned conjugate gradient (PCG) and line search in one graph."""
    func_init_substep(
        newton_state,
        mpm_state,
        implicit_state,
        sparse_grid,
        dyn_state,
        island_state,
        constraint_state,
        mpm_info,
        implicit_info,
        dyn_info,
        rigid_info,
        newton_config,
        rigid_config,
        errno,
    )
    while qd.graph.do_while(newton_state.loops.is_newton_running):
        if qd.static(newton_config.has_rigid_contact):
            func_assemble_mpm_rigid_coupling(
                mpm_state,
                implicit_state,
                sparse_grid,
                newton_state.rigid_dofs,
                newton_state.rigid_links,
                dyn_state,
                mpm_info,
                dyn_info,
                rigid_info,
                rigid_config,
                newton_config.has_rigid_dofs,
            )
        func_mpm_assemble(
            mpm_state,
            implicit_state,
            sparse_grid,
            newton_rows,
            mpm_info,
            implicit_info,
            newton_config,
        )
        func_reduce_triplets_values(newton_rows.matrix, block_dim=3)
        if qd.static(newton_config.has_rigid_dofs):
            func_rigid_assemble_gradient(
                newton_state.rigid_dofs, dyn_state, constraint_state, rigid_info, newton_config.has_rigid_rows
            )
            func_add_contact_link_terms(
                mpm_state,
                implicit_state,
                newton_state.rigid_links,
                dyn_state,
                dyn_info,
                rigid_info,
                rigid_config,
            )
            func_link_force_to_dofs(
                newton_state.rigid_dofs.gradient,
                newton_state.rigid_links,
                dyn_state.dofs,
                dyn_info.links,
                rigid_info,
                rigid_config,
            )
            if qd.static(newton_config.has_rigid_rows):
                func_hessian_and_cholesky_factor_direct(
                    island_state,
                    constraint_state,
                    rigid_info,
                    rigid_config,
                    compute_envelope=False,
                    extra_hessian=rigid_contact_stiffness,
                )
        func_pcg_start(
            newton_state,
            sparse_grid,
            newton_rows,
            dyn_state,
            island_state,
            constraint_state,
            newton_info,
            mpm_info,
            rigid_info,
            newton_config,
            rigid_config,
            is_adjoint=False,
            detect_breakdown=False,
            errno=errno,
        )
        # Unroll 4 PCG passes per GPU graph do_while iteration to amortize conditional-node loopback latency while
        # preserving exact convergence (converged or capped environments skip work via is_pcg_active).
        N_PCG_UNROLL = qd.static(1 if newton_config.backend == gs.cpu else 4)
        while qd.graph.do_while(newton_state.loops.is_pcg_running):
            for _ in qd.static(range(N_PCG_UNROLL)):
                func_pcg_iteration(
                    newton_state,
                    mpm_state,
                    implicit_state,
                    sparse_grid,
                    newton_rows,
                    dyn_state,
                    island_state,
                    constraint_state,
                    mpm_info,
                    dyn_info,
                    rigid_info,
                    newton_config,
                    rigid_config,
                    is_adjoint=False,
                    detect_breakdown=False,
                    errno=errno,
                )
        func_start_line_search(
            newton_state,
            mpm_state,
            implicit_state,
            sparse_grid,
            newton_rows,
            newton_info,
            mpm_info,
            implicit_info,
            newton_config,
        )
        while qd.graph.do_while(newton_state.loops.is_line_search_running):
            func_line_search_trial(
                newton_state,
                mpm_state,
                implicit_state,
                sparse_grid,
                dyn_state,
                island_state,
                constraint_state,
                newton_info,
                mpm_info,
                implicit_info,
                dyn_info,
                rigid_info,
                newton_config,
                rigid_config,
            )
        func_end_iteration(newton_state, newton_info)
    for i_b in range(newton_state.envs.is_active.shape[0]):
        if newton_state.envs.failure[i_b] == NEWTON_FAILURE.NON_FINITE:
            qd.atomic_or(errno[i_b], MPM_ERROR_CODE.INVALID_SOLVE_NAN)
    if qd.static(newton_config.has_rigid_dofs):
        for i_b in range(newton_state.envs.is_rigid_frozen.shape[0]):
            is_mpm_failed = errno[i_b] != 0
            is_rigid_clean = (rigid_errno[i_b] & RIGID_ERROR_CODE.INVALID_ACC_NAN) == 0
            newton_state.envs.is_rigid_frozen[i_b] = is_mpm_failed and is_rigid_clean
        func_rigid_finish(
            newton_state.envs.rigid_cost,
            newton_state.envs.is_rigid_frozen,
            newton_state.rigid_dofs,
            dyn_state,
            island_state,
            constraint_state,
            rigid_info,
            rigid_config,
            newton_config.has_rigid_rows,
            errno,
            rigid_errno,
        )


@qd.kernel(graph=True, fastcache=True)
def kernel_newton_adjoint_solve(
    newton_state: NewtonState,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    newton_rows: NewtonRowsState,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    newton_info: NewtonInfo,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    newton_config: qd.template(),
    rigid_config: qd.template(),
    rigid_contact_stiffness: qd.template(),
    project_psd: qd.template(),
    errno: qd.Tensor,
):
    """Assemble the Hessian at the converged substep state and solve the coupled adjoint system via preconditioned
    conjugate gradient (PCG).

    Called first with `project_psd=False` to solve against the exact Hessian, latching `has_adjoint_breakdown` on any
    environment that hits an indefinite direction. Only if latched, called again with `project_psd=True` for those
    environments alone.
    """
    N_PCG_UNROLL = qd.static(1 if newton_config.backend == gs.cpu else 4)
    for _ in range(1):
        newton_state.loops.has_adjoint_breakdown[None] = 0
    for i_b in range(newton_state.envs.is_active.shape[0]):
        if qd.static(project_psd):
            newton_state.envs.is_active[i_b] = newton_state.envs.has_adjoint_breakdown[i_b]
        else:
            newton_state.envs.is_active[i_b] = errno[i_b] == 0
        newton_state.envs.has_adjoint_breakdown[i_b] = False
    if qd.static(not project_psd):
        for i_row in range(newton_rows.n_rows[None]):
            newton_rows.solution[i_row] = qd.Vector.zero(gs.qd_float, 3)
        if qd.static(newton_config.has_rigid_dofs):
            for i_d, i_b in qd.ndrange(*newton_state.rigid_dofs.solution.shape):
                newton_state.rigid_dofs.solution[i_d, i_b] = 0.0
        if qd.static(newton_config.has_rigid_contact):
            func_assemble_mpm_rigid_coupling(
                mpm_state,
                implicit_state,
                sparse_grid,
                newton_state.rigid_dofs,
                newton_state.rigid_links,
                dyn_state,
                mpm_info,
                dyn_info,
                rigid_info,
                rigid_config,
                newton_config.has_rigid_dofs,
            )
    func_mpm_assemble(
        mpm_state,
        implicit_state,
        sparse_grid,
        newton_rows,
        mpm_info,
        implicit_info,
        newton_config,
        project_psd=project_psd,
        assemble_gradient=False,
    )
    func_reduce_triplets_values(newton_rows.matrix, block_dim=3)
    if qd.static(not project_psd and newton_config.has_rigid_dofs):
        func_add_contact_link_terms(
            mpm_state,
            implicit_state,
            newton_state.rigid_links,
            dyn_state,
            dyn_info,
            rigid_info,
            rigid_config,
        )
        if qd.static(newton_config.has_rigid_rows):
            func_hessian_and_cholesky_factor_direct(
                island_state,
                constraint_state,
                rigid_info,
                rigid_config,
                compute_envelope=False,
                extra_hessian=rigid_contact_stiffness,
            )
    func_pcg_start(
        newton_state,
        sparse_grid,
        newton_rows,
        dyn_state,
        island_state,
        constraint_state,
        newton_info,
        mpm_info,
        rigid_info,
        newton_config,
        rigid_config,
        is_adjoint=True,
        detect_breakdown=not project_psd,
        errno=errno,
    )
    while qd.graph.do_while(newton_state.loops.is_pcg_running):
        for _ in qd.static(range(N_PCG_UNROLL)):
            func_pcg_iteration(
                newton_state,
                mpm_state,
                implicit_state,
                sparse_grid,
                newton_rows,
                dyn_state,
                island_state,
                constraint_state,
                mpm_info,
                dyn_info,
                rigid_info,
                newton_config,
                rigid_config,
                is_adjoint=True,
                detect_breakdown=not project_psd,
                errno=errno,
            )
    if qd.static(project_psd):
        # Prevent any partial solution from an environment whose fallback adjoint solve hit non-finite values
        for i_row in range(newton_rows.n_rows[None]):
            i_b = newton_rows.rows_env_idx[i_row]
            if errno[i_b] != 0:
                newton_rows.solution[i_row] = qd.Vector.zero(gs.qd_float, 3)
        if qd.static(newton_config.has_rigid_dofs):
            for i_d, i_b in qd.ndrange(*newton_state.rigid_dofs.solution.shape):
                if errno[i_b] != 0:
                    newton_state.rigid_dofs.solution[i_d, i_b] = 0.0


@no_grad
@qd.kernel(fastcache=True)
def kernel_unfreeze_rigid(newton_state: NewtonState, rigid_errno: qd.Tensor):
    """Clear the temporary `RIGID_ERROR_CODE.INVALID_ACC_NAN` bit set to freeze Newton-failed environments."""
    for i_b in range(newton_state.envs.is_rigid_frozen.shape[0]):
        if newton_state.envs.is_rigid_frozen[i_b]:
            rigid_errno[i_b] = rigid_errno[i_b] & (~RIGID_ERROR_CODE.INVALID_ACC_NAN)
            newton_state.envs.is_rigid_frozen[i_b] = False


@no_grad
@qd.kernel(fastcache=True)
def kernel_clear_failed_iterations(newton_state: NewtonState):
    """Reset the deferred Newton non-convergence warning latch."""
    for _ in range(1):
        newton_state.loops.has_failed_iterations[None] = 0
