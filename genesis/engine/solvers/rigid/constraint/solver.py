from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.simt as su
from genesis.engine.solvers.rigid.abd.forward_dynamics import (
    func_add_tree_bias_force,
    func_dof_diag,
    func_dof_motion,
    func_eliminate_tree,
    func_expand_dof,
    func_expand_tree,
    func_has_link_inertia,
    func_link_last_dof,
    func_load_inertia_sqrt,
    func_load_link_inertia_sqrt,
    func_parent_offset,
    func_pass_link_force,
    func_reduce_tree,
    func_solve_mass_per_env,
    func_stage_mass_factor,
    func_store_inertia_sqrt,
    func_vel_at_point,
)
from genesis.engine.solvers.rigid.abd.misc import (
    func_linear_to_lower_tri,
    func_list_item,
    func_list_range_start,
    func_wake_up_island,
)
from genesis.engine.solvers.rigid.collider.data import ColliderState
from genesis.engine.solvers.rigid.data import RIGID_ERROR_CODE, DynInfo, DynState, IslandState, LinksState, RigidInfo
from genesis.engine.state_change import untracked_launches
from genesis.grad.bridge import no_grad, replayed_by
from genesis.utils.data import DataItem, eoa, iter_data
from genesis.utils.misc import assign_indexed_tensor, broadcast_tensor, indices_to_mask, qd_to_numpy, qd_to_torch

from . import backward as backward_constraint_solver, linesearch, noslip as constraint_noslip
from .data import ConstraintState
from .island import (
    func_group_rows_by_island_per_env,
    func_is_coupled_row,
    func_is_tree_island,
    func_read_factor_worklist,
    island_tile_caps,
)


def cholesky_tile_size_for(n_dofs):
    """Return the tile size of the register Cholesky kernels for a system of dofs.

    It is 16 where one tile of 16 lanes holds the system, or where tiles of 32 lanes would leave most lanes idle (33 to
    48 dofs), and 32 otherwise.
    """
    return 16 if (n_dofs <= 16 or 32 < n_dofs <= 48) else 32


def cholesky_packed_tile_shape(max_dofs, tile_size):
    """Return the shape of the shared tile of the tiled factor of a block of dofs.

    The tile stacks the blocks of the lower triangle, each a square of the tile size (see cholesky_tile_size_for)
    padded by one column against bank conflicts (see func_packed_tile_pos). The sizes are native integers, as the
    shared array takes them.
    """
    n_blocks = (max_dofs + tile_size - 1) // tile_size
    n_rows = min(tile_size, max_dofs)
    return int(n_blocks * (n_blocks + 1) // 2 * n_rows), int(n_rows + 1)


@qd.func
def _func_clear_jac_row(i_row: int, i_b: int, constraint_state: ConstraintState, rigid_config: qd.template()):
    """Zero one row of the constraint Jacobian, and clear the links it acts on (see rows_dof_idx in constraint/data.py).

    Only the dofs of the support last recorded for row i_row are cleared, the row being zero elsewhere: every writer of
    a row records its support, and a cleared env records empty supports over zero rows (see
    kernel_constraint_solver_clear).
    """
    # A contact outside the explicit rows has no previous support, even on the first step after a reset
    has_explicit_row = True
    if qd.static(rigid_config.has_trailing_contact_rows):
        has_explicit_row = i_row < constraint_state.jac.shape[0]
    if has_explicit_row:
        for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
            i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
            constraint_state.jac[i_row, i_d, i_b] = gs.qd_float(0.0)
    if qd.static(rigid_config.enable_tree_hessian):
        constraint_state.rows_dof_idx[i_row, i_b] = qd.Vector([-1, -1])


@qd.func
def _func_append_relevant_dof(
    i_row: qd.int32, i_d: qd.int32, i_b: qd.int32, n: qd.int32, dedup: qd.int32, constraint_state: ConstraintState
):
    """Append dof i_d to jac_dofs_idx[i_row, :n, i_b] unless already present, returning the new count.

    A row coupling two links of the same kinematic tree walks both ancestor chains, so shared ancestor DOFs come up
    twice: every sparse consumer (J.v / J^T.v products, Hessian assembly, noslip residuals) treats the list as a set,
    and appending duplicates blindly can push the count past the row capacity (see jac_dofs_idx in constraint/data.py),
    spilling into the next row. The serialized CPU assembly rebuilds rows in index order and self-heals the spill, but
    the parallel GPU assembly does not, leaving clobbered supports. Duplicates only ever arise while walking the second
    chain of a row whose links share a kinematic root, so callers pass dedup=False everywhere else and the O(n) scan
    (which costs >10% on contact-heavy scenes of free links) is skipped.
    """
    is_absent = True
    if dedup:
        for i_d_ in range(n):
            if constraint_state.jac_dofs_idx[i_row, i_d_, i_b] == i_d:
                is_absent = False
    if is_absent:
        constraint_state.jac_dofs_idx[i_row, n, i_b] = i_d
        n = n + 1
    return n


@qd.func
def _func_sort_relevant_dofs_descending(
    i_row: qd.int32, i_b: qd.int32, n: qd.int32, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Insertion sort jac_dofs_idx[i_row, :n, i_b] in descending order.

    Only the sparse skyline / incremental Cholesky relies on globally descending DOF order; the J.v / J^T.v products
    and the per-island solves are order-independent. So the sort is skipped unless sparse_solve is set - it is a
    serial (data-dependent) loop that would otherwise serialize the parallel contact-assembly kernel on GPU. The
    array is typically <= 14 elements, so O(n^2) is fine.
    """
    if qd.static(rigid_config.sparse_solve):
        for i_d_ in range(1, n):
            i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
            j_d_ = i_d_ - 1
            while j_d_ >= 0 and constraint_state.jac_dofs_idx[i_row, j_d_, i_b] < i_d:
                constraint_state.jac_dofs_idx[i_row, j_d_ + 1, i_b] = constraint_state.jac_dofs_idx[i_row, j_d_, i_b]
                j_d_ -= 1
            constraint_state.jac_dofs_idx[i_row, j_d_ + 1, i_b] = i_d


if TYPE_CHECKING:
    from genesis.engine.solvers.rigid.rigid_solver import RigidSolver


# Cap each multi-block Cholesky wave so active lower-triangle nt_H blocks stay L2-resident and launch grids stay
# bounded at high env counts, clamped to the scene's upper bound on concurrent above-cap islands.
_ABOVE_CAP_WAVE_MAX = 32


class ConstraintSolver:
    def __init__(self, rigid_solver: "RigidSolver"):
        self._solver = rigid_solver
        self._collider = rigid_solver.collider
        self._island_state = rigid_solver.island_state

        self._solver_type = rigid_solver._options.constraint_solver
        self._n_iterations = int(rigid_solver._options.iterations)
        self.tolerance = rigid_solver._options.tolerance
        self.ls_iterations = rigid_solver._options.ls_iterations
        self.ls_tolerance = rigid_solver._options.ls_tolerance
        # Effective (CPU-gated) sparsity flag, resolved in the static config; the raw option may differ on GPU.
        self.sparse_solve = rigid_solver.rigid_config.sparse_solve

        # Note that it must be over-estimated because friction parameters and joint limits may be updated dynamically.
        # * rows_per_contact rows per contact, bounded by the post-pruning contact budget enforced by the
        #   collider
        # * 1 row per 1DoF joint limit (upper and lower, if not inf)
        # * 1 row per dof frictionloss
        # * up to 6 rows per equality (weld)
        # * 1 more row per dynamic constraint (a screw adds a friction row and a limit row to its 5 equality rows)
        # The collider resolves the option 'max_contacts' (see 'max_contacts' in 'Collider._init_collision_fields')
        rows_per_contact = rigid_solver.rigid_config.rows_per_contact
        n_rows_explicit = (
            sum(joint.type in (gs.JOINT_TYPE.REVOLUTE, gs.JOINT_TYPE.PRISMATIC) for joint in self._solver.joints)
            + self._solver.n_dofs
            + self._solver.max_equalities_ * 6
            + self._solver._options.max_dynamic_constraints
        )
        self.max_constraint_rows = n_rows_explicit + rows_per_contact * rigid_solver._options.max_contacts
        self.max_constraint_rows_ = max(1, self.max_constraint_rows)

        solver, config = self._solver, rigid_solver.rigid_config
        # One update slot per fused update of the per-island factor, one for the whole-env factor of a single island
        nt_vec_n_slots = config.hessian_rank_update_k if self.sparse_solve or not config.is_single_island else 1
        n_tile_classes = len(island_tile_caps(config.island_tile_cap_first, config.island_tile_cap_last))
        # A CPU thread, like serialized execution, runs its environments one after the other
        is_env_by_env = config.backend == gs.cpu or config.para_level < gs.PARA_LEVEL.ALL
        above_cap_wave = 1
        if config.enable_multiblock_island_factor:
            n_above_cap_per_env = 1 if config.is_single_island else solver.n_dofs // (config.island_tile_cap_last + 1)
            above_cap_wave = min(solver.n_envs_ * n_above_cap_per_env, _ABOVE_CAP_WAVE_MAX)
        sizes = dict(
            envs=solver.n_envs_,
            dofs=solver.n_dofs_,
            trees=solver.n_trees_,
            rows=self.max_constraint_rows_,
            contacts=rigid_solver._options.max_contacts,
            rows_per_contact=rows_per_contact,
            nt_vec_slots=nt_vec_n_slots,
            jac_dofs=min(solver.n_dofs_, max(2, 2 * solver._links_chain_n_dofs.max(initial=0))),
            tile_classes=n_tile_classes,
            above_cap_wave=above_cap_wave,
        )
        if config.has_trailing_contact_rows:
            sizes[ConstraintState.jac] = dict(rows=n_rows_explicit)
            sizes[ConstraintState.jac_dofs_idx] = dict(rows=n_rows_explicit)
        # Every island contains at least one whole tree. If even the smallest exceeds the dense cutoff, keep
        # only the ranks of the dense arrays so the same kernels compile for every scene size.
        is_tree_only = config.enable_tree_hessian and solver._min_tree_dofs > config.coupled_dense_dofs_max
        if is_tree_only or not config.enable_jacobi_equilibration:
            sizes[ConstraintState.nt_jacobi] = dict(dofs=0, envs=0)
        if is_tree_only:
            sizes[ConstraintState.island.factor_worklist_env_idx] = dict(trees=0, envs=0)
            sizes[ConstraintState.island.factor_worklist_island_idx] = dict(trees=0, envs=0)
            sizes[ConstraintState.nt_H] = dict(dofs=0, envs=0)
            sizes[ConstraintState.nt_vec] = dict(dofs=0, nt_vec_slots=0, envs=0)
            sizes[ConstraintState.incr_changed_idx] = dict(rows=0, envs=0)
        self.constraint_state = ConstraintState(
            sizes=sizes,
            env_first={
                "cooperative": config.enable_constraint_env_first,
                "jacobian": config.enable_cooperative_constraint_kernels or is_env_by_env,
                "serial": is_env_by_env,
                "direction": is_env_by_env if is_tree_only else config.enable_constraint_env_first,
                ConstraintState.nt_H_cone_free_diag: True,
            },
            # The noslip columns hold the environments (see noslip_MinvJT), stored first along with the rows
            layout={ConstraintState.noslip_MinvJT: (1, 0) if config.enable_constraint_env_first else None},
            unused=dict(
                newton=config.solver_type != gs.constraint_solver.Newton,
                cone_incremental=not (config.enable_elliptic_friction and config.backend == gs.cpu),
                signorini=not config.use_signorini_latch,
                cone_free_reuse=not config.enable_cone_free_hessian_reuse,
                noslip=not config.has_scalar_noslip,
                tiled_island_seed=not (config.enable_tiled_island_seed and not config.is_single_island),
                multiblock_above_cap=not config.enable_multiblock_island_factor,
                tree_factor=not config.enable_tree_hessian,
                backward=not solver._requires_grad,
            ),
            requires_grad=solver._requires_grad,
            # The Hessian is the largest array of the simulation, so it reuses the scratch of the register-tiled mass
            # factor when there is one, allocated with its exact shape: the factor only writes it before the constraint
            # solve repopulates it in the same step. Quadrants assumes distinct kernel arguments never alias, so no
            # kernel may access both, the factor living in forward_dynamics.py alone.
            _binds={ConstraintState.nt_H: solver.rigid_info.mass_mat_tiled_scratch}
            if config.enable_register_tiled_mass
            else None,
        )
        rigid_solver.changelog.register_arrays(self.data)
        rigid_solver.changelog.register_refresh(self.reset)

        cs = self.constraint_state
        self.jac = cs.jac
        self.diag = cs.diag
        self.aref = cs.aref
        self.jac_n_dofs = cs.jac_n_dofs
        self.jac_dofs_idx = cs.jac_dofs_idx
        self.n_rows = cs.n_rows
        self.n_rows_equality = cs.n_rows_equality
        self.n_rows_frictionloss = cs.n_rows_frictionloss
        self.n_rows_cone = cs.n_rows_cone
        self.is_improved = cs.is_improved
        self.Jaref = cs.Jaref
        self.Ma = cs.Ma
        self.Ma_ws = cs.Ma_ws
        self.grad = cs.grad
        self.Mgrad = cs.Mgrad
        self.search = cs.search
        self.efc_D = cs.efc_D
        self.efc_force = cs.efc_force
        self.is_active = cs.is_active
        self.was_active = cs.was_active
        self.qfrc_constraint = cs.qfrc_constraint
        self.qacc = cs.qacc
        self.qacc_ws = cs.qacc_ws
        self.cost_ws = cs.cost_ws
        self.cost = cs.cost
        self.mv = cs.mv
        self.jv = cs.jv
        if self._solver_type == gs.constraint_solver.CG:
            self.cg_grad_prev = cs.cg_grad_prev
            self.cg_Mgrad_prev = cs.cg_Mgrad_prev
        if self._solver_type == gs.constraint_solver.Newton:
            self.nt_H = cs.nt_H
            self.nt_vec = cs.nt_vec

        self.reset()

    @property
    def data(self) -> Iterator[DataItem]:
        """Yield every array of the constraint solver, tagged by kind (see 'Solver.data')."""
        yield from iter_data(self, "constraint_state")

    def reset(self, envs_idx=None):
        """Cold-start the constraint solve in the environments of a mask or of indices, all of them for None.

        The warm start is reset where it is stale before the next step reads it (see 'ChangeLog.register_refresh').
        """
        if gs.use_zerocopy:
            envs_mask = indices_to_mask(envs_idx)
            dofs_mask = (slice(None), *envs_mask)
            is_warmstart = qd_to_torch(self.constraint_state.is_warmstart, copy=False)
            qacc_ws = qd_to_torch(self.constraint_state.qacc_ws, copy=False)
            assign_indexed_tensor(is_warmstart, envs_mask, False)
            assign_indexed_tensor(qacc_ws, dofs_mask, 0.0)
            if gs.backend == gs.metal:
                torch.mps.synchronize()
            return

        if isinstance(envs_idx, torch.Tensor) and envs_idx.dtype == torch.bool:
            reset_fn = kernel_masked_constraint_solver_reset
        else:
            envs_idx, reset_fn = self._solver.sim.sanitize_envs_idx(envs_idx), kernel_constraint_solver_reset
        reset_fn(envs_idx, self.constraint_state, self._solver.rigid_config)

    def clear(self, envs_idx=None):
        """Remove the constraint rows of the environments 'envs_idx' (None for all of them), their warm start aside."""

        if gs.use_zerocopy:
            envs_mask = indices_to_mask(envs_idx)
            cs = self.constraint_state
            for array in (cs.n_rows, cs.n_rows_equality, cs.n_rows_frictionloss, cs.n_rows_cone):
                view = qd_to_torch(array, transpose=True, copy=False)
                assign_indexed_tensor(view, envs_mask, 0)
            if gs.backend == gs.metal:
                torch.mps.synchronize()
            return

        if not isinstance(envs_idx, torch.Tensor):
            envs_idx = self._solver.sim.sanitize_envs_idx(envs_idx)
        if envs_idx.dtype == torch.bool:
            fn = kernel_masked_constraint_solver_clear
        else:
            fn = kernel_constraint_solver_clear
        fn(envs_idx, self.constraint_state, self._solver.rigid_config)

    def add_equality_constraints(self):
        kernel_add_equality_constraints(
            self._solver.dyn_state,
            self.constraint_state,
            self._solver.dyn_info,
            self._solver.rigid_info,
            self._solver.rigid_config,
        )

    def add_inequality_constraints(self):
        kernel_add_inequality_constraints(
            self._solver.dyn_state,
            self._collider.collider_state,
            self.constraint_state,
            self._solver.dyn_info,
            self._solver.rigid_info,
            self._solver.rigid_config,
        )

    def resolve(self):
        """Solve the constraint forces, then update the accelerations and the contact forces from them."""
        # kernel_solve_init is launched by each dispatch arm (solve_body_monolith, solve_decomposed) rather than here,
        # as the arms ask it differently (see write_L in kernel_solve_init).
        solve_body(
            self._solver.dyn_state,
            self._island_state,
            self.constraint_state,
            self._solver.dyn_info,
            self._solver.rigid_info,
            self._solver.rigid_config,
            self._n_iterations,
            self._solver._errno,
        )
        kernel_resolve_post(
            self._solver.dyn_state,
            self._island_state,
            self._collider.collider_state,
            self.constraint_state,
            self._solver.rigid_info,
            self._solver.rigid_config,
            self._solver._options.noslip_iterations > 0,
            self._solver._errno,
        )

    def get_equality_constraints(self, as_tensor: bool = True, to_torch: bool = True):
        n_dynamic_constraints = qd_to_numpy(self._solver.dyn_info.equalities.n_dynamic_constraints, transpose=True)
        n_eqs = tuple(self._solver.n_equalities + n_dynamic_constraints)
        n_envs = len(n_eqs)
        n_eqs_max = max(n_eqs)

        # The equalities of each env fill a slice of the outputs, padded to the largest count for a tensor
        *n_eqs_starts, out_size = np.cumsum((n_eqs_max,) * n_envs if as_tensor else n_eqs)

        if to_torch:
            equalities_type_obj = torch.full((out_size, 3), -1, dtype=gs.tc_int, device=gs.device)
            equalities_force = torch.zeros((out_size, 6), dtype=gs.tc_float, device=gs.device)
        else:
            equalities_type_obj = np.full((out_size, 3), -1, dtype=gs.np_int)
            equalities_force = np.zeros((out_size, 6), dtype=gs.np_float)

        if n_eqs_max > 0:
            envs_eq_out_start = torch.tensor((0, *n_eqs_starts), dtype=gs.tc_int, device=gs.device)
            with untracked_launches():
                kernel_get_equality_constraints(
                    envs_eq_out_start,
                    equalities_type_obj,
                    equalities_force,
                    self.constraint_state,
                    self._solver.dyn_info,
                    self._solver.rigid_info,
                    self._solver.rigid_config,
                )

        if as_tensor:
            equalities_type_obj = equalities_type_obj.reshape((n_envs, n_eqs_max, 3))
            eq_type, obj_a, obj_b = (equalities_type_obj[..., i] for i in range(3))
            efc_force = equalities_force.reshape((n_envs, n_eqs_max, 6))
        else:
            if to_torch:
                envs_equalities_type_obj = torch.split(equalities_type_obj, n_eqs)
                efc_force = torch.split(equalities_force, n_eqs)
            else:
                envs_equalities_type_obj = np.split(equalities_type_obj, n_eqs_starts)
                efc_force = np.split(equalities_force, n_eqs_starts)
            eq_type, obj_a, obj_b = tuple(zip(*([data[..., i] for i in range(3)] for data in envs_equalities_type_obj)))

        values = (eq_type, obj_a, obj_b, efc_force)
        return dict(zip(("type", "obj_a", "obj_b", "force"), values))

    def get_weld_constraints(self, as_tensor: bool = True, to_torch: bool = True):
        eq_const_info = self.get_equality_constraints(as_tensor, to_torch)
        eq_type = eq_const_info.pop("type")

        weld_const_info = {}
        if as_tensor:
            weld_mask = eq_type == gs.EQUALITY_TYPE.WELD
            n_envs = len(weld_mask)
            n_welds = weld_mask.sum(dim=-1) if to_torch else np.sum(weld_mask, axis=-1)
            n_welds_max = max(n_welds)
            for key, value in eq_const_info.items():
                shape = (n_envs, n_welds_max, *value.shape[2:])
                if to_torch:
                    if torch.is_floating_point(value):
                        weld_const_info[key] = torch.zeros(shape, dtype=value.dtype, device=value.device)
                    else:
                        weld_const_info[key] = torch.full(shape, -1, dtype=value.dtype, device=value.device)
                else:
                    if np.issubdtype(value.dtype, np.floating):
                        weld_const_info[key] = np.zeros(shape, dtype=value.dtype)
                    else:
                        weld_const_info[key] = np.full(shape, -1, dtype=value.dtype)
            for i_b, (n_welds_i, weld_mask_i) in enumerate(zip(n_welds, weld_mask)):
                for eq_value, weld_value in zip(eq_const_info.values(), weld_const_info.values()):
                    weld_value[i_b, :n_welds_i] = eq_value[i_b, weld_mask_i]
        else:
            weld_mask_chunks = tuple(eq_type_i == gs.EQUALITY_TYPE.WELD for eq_type_i in eq_type)
            for key, value in eq_const_info.items():
                weld_const_info[key] = tuple(data[weld_mask] for weld_mask, data in zip(weld_mask_chunks, value))

        weld_const_info["link_a"] = weld_const_info.pop("obj_a")
        weld_const_info["link_b"] = weld_const_info.pop("obj_b")

        return weld_const_info

    def add_dynamic_constraint(
        self, eq_type, link1_idx, link2_idx, anchor_link_idx, anchor_pos, eq_data_tail, envs_idx=None
    ):
        """Register a dynamic constraint between two links in the selected envs (see kernel_add_dynamic_constraint)."""
        # An env selected twice would pass the checks below twice against the same count, then be written twice.
        envs_idx = torch.unique(self._solver.sim.sanitize_envs_idx(envs_idx))
        link1_idx, link2_idx = int(link1_idx), int(link2_idx)
        if link1_idx < 0 or link2_idx < 0 or link1_idx == link2_idx:
            gs.raise_exception("Dynamic constraints require two distinct links, the world is not a valid link.")

        eq_const_info = self.get_equality_constraints(as_tensor=True, to_torch=True)
        link_a, link_b = eq_const_info["obj_a"], eq_const_info["obj_b"]
        is_pair = ((link_a == link1_idx) & (link_b == link2_idx)) | ((link_a == link2_idx) & (link_b == link1_idx))
        if (is_pair & (eq_const_info["type"] == eq_type))[envs_idx].any():
            gs.raise_exception(
                f"Links {link1_idx} and {link2_idx} are already coupled by a {eq_type.name.lower()} constraint."
            )
        # Checked before any env is written, so a constraint is either added to every selected env or to none.
        n_dynamic_constraints = qd_to_torch(self._solver.dyn_info.equalities.n_dynamic_constraints, transpose=True)
        if (n_dynamic_constraints[envs_idx] >= self._solver._options.max_dynamic_constraints).any():
            gs.raise_exception(
                "No room left for another dynamic constraint. Please increase the value of "
                f"{type(self._solver).__name__}'s option 'max_dynamic_constraints' "
                f"({self._solver._options.max_dynamic_constraints})."
            )

        # The anchor and the type-specific data, padded to its 8 entries, are given per selected env (see
        # kernel_add_dynamic_constraint).
        anchor_pos = broadcast_tensor(anchor_pos, gs.tc_float, (len(envs_idx), 3)).contiguous()
        eq_data_tail_padded = torch.zeros((len(envs_idx), 8), dtype=gs.tc_float, device=gs.device)
        eq_data_tail_padded[:, : eq_data_tail.shape[-1]] = eq_data_tail
        kernel_add_dynamic_constraint(
            link1_idx,
            link2_idx,
            int(anchor_link_idx),
            envs_idx,
            int(eq_type),
            anchor_pos,
            eq_data_tail_padded,
            self._solver.dyn_state,
            self._solver.dyn_info,
            self._solver.rigid_info,
            self._solver.rigid_config,
        )

    def delete_dynamic_constraint(self, eq_type, link1_idx, link2_idx, envs_idx=None):
        envs_idx = torch.unique(self._solver.sim.sanitize_envs_idx(envs_idx))
        kernel_delete_dynamic_constraint(
            int(link1_idx),
            int(link2_idx),
            envs_idx,
            int(eq_type),
            self._solver.dyn_state,
            self._island_state,
            self._solver.dyn_info,
            self._solver.rigid_info,
            self._solver.rigid_config,
        )

    def backward(self):
        """Adjoint solve of the constraint force computation.

        Consume the gradients of acceleration and force, accumulate those of the smooth force and mass matrix,
        and leave the row gradients for the reverse of the constraint assembly.
        """
        if not self._solver._requires_grad:
            gs.raise_exception("Please set `requires_grad` to True in SimOptions to enable differentiable mode.")

        backward_constraint_solver.kernel_solve_adjoint_u(
            self._solver.dyn_state,
            self._island_state,
            self.constraint_state,
            self._solver.rigid_info,
            self._solver.rigid_config,
        )
        backward_constraint_solver.kernel_compute_gradients(
            self._solver.dyn_state, self.constraint_state, self._solver.rigid_info, self._solver.rigid_config
        )


# =====================================================================================================================
# ================================================= Getters / Setters =================================================
# =====================================================================================================================


@no_grad
@qd.kernel(fastcache=True)
def kernel_get_equality_constraints(
    envs_eq_out_start: qd.types.ndarray(),
    equalities_type_obj: qd.types.ndarray(),
    equalities_force: qd.types.ndarray(),
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(envs_eq_out_start.shape[0]):
        i_eq_out_start = envs_eq_out_start[i_b]
        i_row_start = gs.qd_int(0)
        n_equalities = rigid_info.n_equalities[None] + dyn_info.equalities.n_dynamic_constraints[i_b]
        for i_eq in range(n_equalities):
            i_eq_out = i_eq_out_start + i_eq

            equalities_type_obj[i_eq_out, 0] = dyn_info.equalities.eq_type[i_eq, i_b]
            equalities_type_obj[i_eq_out, 1] = dyn_info.equalities.eq_obj1id[i_eq, i_b]
            equalities_type_obj[i_eq_out, 2] = dyn_info.equalities.eq_obj2id[i_eq, i_b]

            eq_type = dyn_info.equalities.eq_type[i_eq, i_b]
            n_rows = 1
            if eq_type == gs.EQUALITY_TYPE.CONNECT:
                n_rows = 3
            elif eq_type == gs.EQUALITY_TYPE.WELD:
                n_rows = 6
            elif eq_type == gs.EQUALITY_TYPE.SCREW:
                n_rows = 5
            for i_row_ in range(n_rows):
                equalities_force[i_eq_out, i_row_] = constraint_state.efc_force[i_row_start + i_row_, i_b]
            i_row_start = i_row_start + n_rows


# =====================================================================================================================
# =================================================== Problem Setup ===================================================
# =====================================================================================================================

# ====================================== Reset and Clear Constraint Solver State ======================================


@qd.func
def func_reset_warm_start_per_env(i_b: int, constraint_state: ConstraintState):
    constraint_state.is_warmstart[i_b] = False
    for i_d in range(constraint_state.qacc_ws.shape[0]):
        constraint_state.qacc_ws[i_d, i_b] = 0.0


@no_grad
@qd.kernel(fastcache=True)
def kernel_constraint_solver_reset(
    envs_idx: qd.types.ndarray(), constraint_state: ConstraintState, rigid_config: qd.template()
):
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        func_reset_warm_start_per_env(i_b, constraint_state)


@no_grad
@qd.kernel(fastcache=True)
def kernel_masked_constraint_solver_reset(
    envs_mask: qd.types.ndarray(), constraint_state: ConstraintState, rigid_config: qd.template()
):
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(envs_mask.shape[0]):
        if envs_mask[i_b]:
            func_reset_warm_start_per_env(i_b, constraint_state)


@qd.func
def func_clear_row_counts_per_env(i_b: int, constraint_state: ConstraintState):
    """Reset the row counts of env i_b (see kernel_constraint_solver_clear)."""
    constraint_state.n_rows[i_b] = 0
    constraint_state.n_rows_equality[i_b] = 0
    constraint_state.n_rows_frictionloss[i_b] = 0
    constraint_state.n_rows_cone[i_b] = 0


@qd.kernel(fastcache=True)
def kernel_constraint_solver_clear(
    envs_idx: qd.types.ndarray(), constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Clear the constraints of the given envs, every row of their Jacobian included (see _func_clear_jac_row)."""
    n_dofs = constraint_state.qacc_ws.shape[0]
    max_rows = constraint_state.jac.shape[0]

    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        func_clear_row_counts_per_env(i_b, constraint_state)

    # One thread per row of an env, consecutive threads following the memory order of the layout so that their writes
    # coalesce (see enable_constraint_env_first)
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_row, i_b_ in qd.ndrange(
        max_rows, envs_idx.shape[0], axes=qd.static((1, 0) if rigid_config.enable_constraint_env_first else None)
    ):
        i_b = envs_idx[i_b_]
        for i_d in range(n_dofs):
            constraint_state.jac[i_row, i_d, i_b] = gs.qd_float(0.0)
        constraint_state.jac_n_dofs[i_row, i_b] = 0


@qd.kernel(fastcache=True)
def kernel_masked_constraint_solver_clear(
    envs_mask: qd.types.ndarray(), constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Clear the constraints of the envs the mask selects (see kernel_constraint_solver_clear)."""
    n_dofs = constraint_state.qacc_ws.shape[0]
    max_rows = constraint_state.jac.shape[0]

    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(envs_mask.shape[0]):
        if envs_mask[i_b]:
            func_clear_row_counts_per_env(i_b, constraint_state)

    # See kernel_constraint_solver_clear
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_row, i_b in qd.ndrange(
        max_rows, envs_mask.shape[0], axes=qd.static((1, 0) if rigid_config.enable_constraint_env_first else None)
    ):
        if envs_mask[i_b]:
            for i_d in range(n_dofs):
                constraint_state.jac[i_row, i_d, i_b] = gs.qd_float(0.0)
            constraint_state.jac_n_dofs[i_row, i_b] = 0


# ========================================= Register Pre-Defined Constraints ==========================================


@qd.func
def _func_contact_load(
    i_c: int,
    i_b: int,
    collider_state: ColliderState,
    rigid_config: qd.template(),
):
    """Load the per-contact geometry and solver parameters into a register struct."""
    friction_torsional = gs.qd_float(0.0)
    if qd.static(rigid_config.enable_torsional_friction):
        friction_torsional = collider_state.contact_data.friction_torsional[i_c, i_b]
    friction_rolling = gs.qd_float(0.0)
    if qd.static(rigid_config.enable_rolling_friction):
        friction_rolling = collider_state.contact_data.friction_rolling[i_c, i_b]
    return qd.Struct(
        pos=collider_state.contact_data.pos[i_c, i_b],
        normal=collider_state.contact_data.normal[i_c, i_b],
        friction=collider_state.contact_data.friction[i_c, i_b],
        sol_params=collider_state.contact_data.sol_params[i_c, i_b],
        penetration=collider_state.contact_data.penetration[i_c, i_b],
        friction_torsional=friction_torsional,
        friction_rolling=friction_rolling,
    )


@qd.func
def _func_contact_row_direction(
    i_row_: int,
    d1: qd.types.vector(3),
    d2: qd.types.vector(3),
    contact: qd.template(),
    rigid_config: qd.template(),
):
    """Direction of the row i_row_ of a contact, as a translational part lin_dir and an angular part ang_dir.

    Elliptic rows [normal, t1, t2(, spin)(, roll1, roll2)] follow the contact frame unmixed (the cone couples them in
    the solver; the spin and rolling rows' friction strength lives in their regularization, see the diag computation
    in _func_add_contact_row). Pyramidal rows are 2 opposing friction-mixed edges per tangent axis, then the
    torsional and rolling pairs mixing the spin and tangent axes through the angular jacobian.
    """
    lin_dir = -contact.normal
    ang_dir = qd.Vector.zero(gs.qd_float, 3)
    if qd.static(rigid_config.enable_elliptic_friction):
        # A zero sliding coefficient zeroes both tangent rows like the torsional and rolling rows below, so a
        # frictionless contact carries a pure normal row without leaking viscous tangential drag.
        if i_row_ == 1:
            lin_dir = d1 if contact.friction > 0.0 else qd.Vector.zero(gs.qd_float, 3)
        elif i_row_ == 2:
            lin_dir = d2 if contact.friction > 0.0 else qd.Vector.zero(gs.qd_float, 3)
        if qd.static(rigid_config.enable_torsional_friction):
            # The spin axis opposes the contact normal like the normal row. A zero coefficient must zero the whole
            # row: the cone never bounds a zero-weighted axis, so its regularization alone would leak a spurious
            # viscous torque.
            if i_row_ == 3:
                lin_dir = qd.Vector.zero(gs.qd_float, 3)
                if contact.friction_torsional > 0.0:
                    ang_dir = -contact.normal
        if qd.static(rigid_config.enable_rolling_friction):
            # The rolling axes follow the tangent rows' frame; a zero coefficient zeroes them like the spin row.
            if i_row_ >= 4:
                lin_dir = qd.Vector.zero(gs.qd_float, 3)
                if contact.friction_rolling > 0.0:
                    ang_dir = d1 if i_row_ == 4 else d2
    else:
        if i_row_ < 4:
            if contact.friction > 0.0:
                d = (2 * (i_row_ % 2) - 1) * (d1 if i_row_ < 2 else d2)
                lin_dir = d * contact.friction - contact.normal
            elif i_row_ > 0 or contact.friction_torsional > 0.0 or contact.friction_rolling > 0.0:
                # Without sliding friction, keep row 0 as a single pure-normal row when no angular pyramid rows
                # carry the normal; otherwise zero rows 0..3 so active angular pairs alone bear the normal load.
                lin_dir = qd.Vector.zero(gs.qd_float, 3)
        if qd.static(rigid_config.enable_torsional_friction):
            # A zero coefficient zeroes the pair (aref alongside, see _func_add_contact_row): the rows would
            # otherwise degenerate to two extra pure-normal rows that stiffen the normal response and report phantom
            # contact force.
            if i_row_ >= 4 and i_row_ < 6:
                lin_dir = qd.Vector.zero(gs.qd_float, 3)
                if contact.friction_torsional > 0.0:
                    lin_dir = -contact.normal
                    ang_dir = ((2 * (i_row_ % 2) - 1) * contact.friction_torsional) * contact.normal
        if qd.static(rigid_config.enable_rolling_friction):
            # The rolling pairs mix the tangent axes; a zero coefficient zeroes them like the torsional pair.
            if i_row_ >= 6:
                lin_dir = qd.Vector.zero(gs.qd_float, 3)
                if contact.friction_rolling > 0.0:
                    lin_dir = -contact.normal
                    ang_dir = ((2 * (i_row_ % 2) - 1) * contact.friction_rolling) * (d1 if i_row_ < 8 else d2)
    return lin_dir, ang_dir


@qd.func
def func_pyramid_diag_coef(invweight: float, friction: float, impratio: float):
    """Return MuJoCo's regularized pyramid impedance factor before `(1 - imp) / imp`."""
    friction_sq_reg = friction**2 / impratio
    return invweight * (1.0 + friction_sq_reg) * 2.0 * friction_sq_reg


@qd.func
def _func_write_contact_row_params(
    i_row: int,
    i_row_: int,
    i_b: int,
    invweight: float,
    jac_qvel: float,
    contact: qd.template(),
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Write diag, aref, efc_D (and efc_frictionloss under elliptic cone) for one contact constraint row."""
    EPS = rigid_info.EPS[None]
    diag = gs.qd_float(0.0)
    aref = gs.qd_float(0.0)
    if qd.static(rigid_config.enable_elliptic_friction):
        # Friction rows carry no positional error (pure damping reference); the normal row references the penetration
        # depth. The impedance is shared (it depends only on penetration), and the friction rows are impratio times
        # stiffer than the normal row (R_t = R_n / impratio), matching MuJoCo's elliptic cone.
        pos_ref = -contact.penetration if i_row_ == 0 else gs.qd_float(0.0)
        imp, aref = gu.func_imp_aref(contact.sol_params, -contact.penetration, jac_qvel, pos_ref)
        diag = invweight * (1 - imp) / imp
        if i_row_ > 0:
            diag = diag / rigid_info.impratio[None]
        # Under convex resolution, the head row stores the cone's master coefficient so a zero sliding coefficient
        # paired with torsional or rolling friction still scales the active ellipsoid axes without dividing by zero.
        friction_ref = contact.friction
        if qd.static(not rigid_config.enable_signorini_contact):
            if friction_ref <= 0.0:
                if qd.static(rigid_config.enable_torsional_friction):
                    friction_ref = qd.max(friction_ref, contact.friction_torsional)
                if qd.static(rigid_config.enable_rolling_friction):
                    friction_ref = qd.max(friction_ref, contact.friction_rolling)
        efc_frictionloss = friction_ref if i_row_ == 0 else gs.qd_float(0.0)
        if qd.static(rigid_config.enable_torsional_friction):
            # The mu ratio lives in the spin row's regularization (jacobian unscaled), matching MuJoCo's elliptic
            # cone: it is what bounds the torsional torque at friction_torsional times the normal force once every
            # axis shares one ellipsoid. The 'signorini' resolution bounds each block by its own coefficient
            # explicitly, so rescaling there would only distort the row's stick stiffness. A zero coefficient keeps
            # the shared regularization: the row is zeroed at the source, so the value just has to stay finite.
            if i_row_ == 3:
                if qd.static(not rigid_config.enable_signorini_contact):
                    if contact.friction_torsional > 0.0:
                        diag = diag * friction_ref**2 / contact.friction_torsional**2
                efc_frictionloss = contact.friction_torsional
        if qd.static(rigid_config.enable_rolling_friction):
            # The rolling rows carry the mu ratio in their regularization like the spin row.
            if i_row_ >= 4:
                if qd.static(not rigid_config.enable_signorini_contact):
                    if contact.friction_rolling > 0.0:
                        diag = diag * friction_ref**2 / contact.friction_rolling**2
                efc_frictionloss = contact.friction_rolling
        constraint_state.efc_frictionloss[i_row, i_b] = efc_frictionloss
    else:
        imp, aref = gu.func_imp_aref(contact.sol_params, -contact.penetration, jac_qvel, -contact.penetration)
        if contact.friction > 0.0:
            # MuJoCo's regularized pyramid impedance: impratio shrinks the effective cone coefficient
            # (mu_reg^2 = mu^2 / impratio), stiffening the friction-mixed rows. Because every pyramid row mixes the
            # normal direction, a high ratio also stiffens the normal response - the reason to raise impratio with
            # the elliptic cone instead.
            diag = func_pyramid_diag_coef(invweight, contact.friction, rigid_info.impratio[None]) * (1 - imp) / imp
        else:
            n_normal_rows = 0
            if qd.static(rigid_config.enable_torsional_friction):
                if contact.friction_torsional > 0.0:
                    n_normal_rows = n_normal_rows + 2
            if qd.static(rigid_config.enable_rolling_friction):
                if contact.friction_rolling > 0.0:
                    n_normal_rows = n_normal_rows + 4
            has_ang_friction = n_normal_rows > 0
            diag = invweight * (1 - imp) / imp
            if has_ang_friction:
                # Every active angular pyramid row carries lin_dir = -normal, so scaling diag by their count keeps the
                # combined normal impedance equal to a single pure-normal row.
                diag = n_normal_rows * diag
            if i_row_ < 4 and (i_row_ > 0 or has_ang_friction):
                aref = gs.qd_float(0.0)
        if qd.static(rigid_config.enable_torsional_friction):
            # A zeroed torsional pair (see _func_contact_row_direction) must also drop the positional reference:
            # with it, the zero-jacobian rows would carry a phantom force that pollutes the reported contact force.
            if i_row_ >= 4 and i_row_ < 6 and contact.friction_torsional <= 0.0:
                aref = gs.qd_float(0.0)
        if qd.static(rigid_config.enable_rolling_friction):
            # A zeroed rolling pair drops its positional reference like the torsional pair.
            if i_row_ >= 6 and contact.friction_rolling <= 0.0:
                aref = gs.qd_float(0.0)
    diag = qd.max(diag, EPS)
    constraint_state.diag[i_row, i_b] = diag
    constraint_state.aref[i_row, i_b] = aref
    constraint_state.efc_D[i_row, i_b] = 1 / diag


@qd.func
def _func_write_row_links_force(
    i_row: int,
    i_l1: int,
    i_l2: int,
    i_b: int,
    point1: qd.types.vector(3),
    point2: qd.types.vector(3),
    lin_dir: qd.types.vector(3),
    ang_dir: qd.types.vector(3),
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Write the force of one row on the two links it acts on (see rows_dof_idx in constraint/data.py).

    The row measures the motion of link1 relative to link2 (the world if -1), as func_add_relative_motion_rows does.
    """
    for i_side in range(2):
        i_l = i_l1 if i_side == 0 else i_l2
        if i_l >= 0:
            i_d = func_link_last_dof(i_l, i_b, dyn_info, rigid_config)
            constraint_state.rows_dof_idx[i_row, i_b][i_side] = i_d
            if i_d >= 0:
                point = point1 if i_side == 0 else point2
                i_l_dof = rigid_info.dofs_link_idx[i_d]
                arm = point - dyn_state.links.pos[i_l_dof, i_b]
                sign = 1.0 - 2.0 * i_side
                constraint_state.rows_force[i_row, i_side, i_b][0:3] = sign * lin_dir
                constraint_state.rows_force[i_row, i_side, i_b][3:6] = sign * (arm.cross(lin_dir) + ang_dir)


@qd.func
def _func_add_contact_row(
    i_b: int,
    i_c_: int,
    i_row_: int,
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Add one contact row to the constraint Jacobian and write its matching diag/aref/efc_D scalars.

    Pyramidal: one of the rows_per_contact friction-basis rows. Elliptic: one cone row (normal at i_row_ 0),
    coupled by the Newton solver into a single second-order friction cone. Torsional friction appends the spin axis
    to either basis.
    """
    EPS = rigid_info.EPS[None]

    i_row_start = constraint_state.n_rows[i_b]

    i_c_start = collider_state.n_contacts_hibernated[i_b]
    i_c = collider_state.contact_sort_idx[i_c_start + i_c_, i_b]
    i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
    i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]

    contact = _func_contact_load(i_c, i_b, collider_state, rigid_config)

    I_la = [i_la, i_b] if qd.static(rigid_config.batch_links_info) else i_la
    I_lb = [i_lb, i_b] if qd.static(rigid_config.batch_links_info) else i_lb

    # One mark per contact: the driver launches one thread per friction row
    if i_row_ == 0:
        dyn_state.links.is_constrained[i_la, i_b] = True
        if i_lb > -1:
            dyn_state.links.is_constrained[i_lb, i_b] = True

    d1, d2 = gu.qd_orthogonals(contact.normal)

    invweight = dyn_info.links.invweight[I_la][0]
    if i_lb > -1:
        invweight = invweight + dyn_info.links.invweight[I_lb][0]

    lin_dir, ang_dir = _func_contact_row_direction(i_row_, d1, d2, contact, rigid_config)

    ROWS_PER_CONTACT = qd.static(rigid_config.rows_per_contact)
    i_row = i_row_start + i_c_ * ROWS_PER_CONTACT + i_row_
    _func_clear_jac_row(i_row, i_b, constraint_state, rigid_config)
    if qd.static(rigid_config.enable_tree_hessian):
        _func_write_row_links_force(
            i_row,
            i_lb,
            i_la,
            i_b,
            contact.pos,
            contact.pos,
            lin_dir,
            ang_dir,
            dyn_state,
            constraint_state,
            dyn_info,
            rigid_info,
            rigid_config,
        )

    n_dofs_row = 0
    jac_qvel = gs.qd_float(0.0)

    if qd.static(rigid_config.use_link_contact_rows):
        vel = -func_vel_at_point(i_la, i_b, contact.pos, dyn_state.links)
        if i_lb >= 0:
            vel = vel + func_vel_at_point(i_lb, i_b, contact.pos, dyn_state.links)
        jac_qvel = vel.dot(lin_dir)
        if qd.static(rigid_config.enable_torsional_friction):
            omega = -dyn_state.links.cd_ang[i_la, i_b]
            if i_lb >= 0:
                omega = omega + dyn_state.links.cd_ang[i_lb, i_b]
            jac_qvel = jac_qvel + omega.dot(ang_dir)
    else:
        # Ancestors share a root center of mass. Factor the angular projection using (w x r) . n = w . (r x n)
        offset_a = contact.pos - dyn_state.links.root_COM[i_la, i_b]
        offset_b = gs.qd_vec3(0.0, 0.0, 0.0)
        if i_lb >= 0:
            offset_b = contact.pos - dyn_state.links.root_COM[i_lb, i_b]
        direction_ang_a = offset_a.cross(lin_dir) + ang_dir
        direction_ang_b = offset_b.cross(lin_dir) + ang_dir

        # Shared ancestors contribute equal contact velocities. Walk in descending link order until the two paths meet,
        # visiting each dof of the row once.
        for _ in range(dyn_state.links.pos.shape[0]):
            if i_la == i_lb:
                break
            i_l = qd.max(i_la, i_lb)
            sign = gs.qd_float(-1.0) if i_la > i_lb else gs.qd_float(1.0)
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l

            # reverse order to make sure dofs in each row of self.jac_dofs_idx are strictly descending
            for i_d_ in range(dyn_info.links.n_dofs[I_l]):
                i_d = dyn_info.links.dof_end[I_l] - 1 - i_d_

                cdof_ang = dyn_state.dofs.cdof_ang[i_d, i_b]
                cdof_vel = dyn_state.dofs.cdof_vel[i_d, i_b]

                direction_ang = direction_ang_a if i_la > i_lb else direction_ang_b
                jac = sign * (cdof_vel.dot(lin_dir) + cdof_ang.dot(direction_ang))
                jac_qvel = jac_qvel + jac * dyn_state.dofs.vel[i_d, i_b]
                constraint_state.jac[i_row, i_d, i_b] = jac
                n_dofs_row = _func_append_relevant_dof(
                    i_row, i_d, i_b, n_dofs_row, dedup=False, constraint_state=constraint_state
                )
            i_pl = dyn_info.links.parent_idx[I_l]
            if i_la > i_lb:
                i_la = i_pl
            else:
                i_lb = i_pl

    constraint_state.jac_n_dofs[i_row, i_b] = n_dofs_row
    if qd.static(not rigid_config.use_link_contact_rows):
        _func_sort_relevant_dofs_descending(i_row, i_b, n_dofs_row, constraint_state, rigid_config)

    _func_write_contact_row_params(
        i_row, i_row_, i_b, invweight, jac_qvel, contact, constraint_state, rigid_info, rigid_config
    )


@qd.func
def _func_add_contact_constraints_per_row(
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Build the rows of the live contacts, with one warp or one thread per environment.

    In a cooperative solve, consecutive lanes write consecutive rows of one environment. Otherwise each thread visits
    all rows of one environment, so a warp writes consecutive environments.
    """
    B = dyn_state.dofs.ctrl_mode.shape[1]
    ROWS_PER_CONTACT = qd.static(rigid_config.rows_per_contact)
    is_cooperative = qd.static(rigid_config.enable_cooperative_constraint_kernels)
    BLOCK_DIM = qd.static(32 if is_cooperative else 1)

    qd.loop_config(
        name="add_contact_constraints",
        block_dim=qd.static(BLOCK_DIM if is_cooperative else None),
        serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL,
    )
    for i_b, tid in qd.ndrange(B, BLOCK_DIM):
        # The live contacts are the ones after the kept contacts of the sleepers (see n_contacts_hibernated in
        # collider/data.py), i_c_ counting them and numbering the row group
        n_rows_contact = (collider_state.n_contacts[i_b] - collider_state.n_contacts_hibernated[i_b]) * ROWS_PER_CONTACT
        for i_chunk_ in range((n_rows_contact + BLOCK_DIM - 1) // BLOCK_DIM):
            i_flat = i_chunk_ * BLOCK_DIM + tid
            if i_flat < n_rows_contact:
                i_c_ = i_flat // ROWS_PER_CONTACT
                i_row_ = i_flat % ROWS_PER_CONTACT
                _func_add_contact_row(
                    i_b, i_c_, i_row_, dyn_state, collider_state, constraint_state, dyn_info, rigid_info, rigid_config
                )


@qd.func
def _func_add_contact_constraints_per_contact(
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Build all contact constraints with one GPU thread per contact."""
    EPS = rigid_info.EPS[None]
    ROWS_PER_CONTACT = qd.static(rigid_config.rows_per_contact)

    # Iteration order follows the jac layout: env-outer keeps every write within one env's env-first block, while the
    # env-inner order keeps consecutive GPU threads on consecutive envs (coalesced env-last).
    qd.loop_config(name="add_contact_constraints", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_c_, i_b in qd.ndrange(
        *collider_state.contact_data.link_a_idx.shape,
        axes=qd.static((1, 0) if rigid_config.enable_constraint_env_first else None),
    ):
        # i_c_ counts the live contacts, the ones after the kept contacts of the sleepers (see n_contacts_hibernated
        # in collider/data.py), and numbers the row group
        i_c_start = collider_state.n_contacts_hibernated[i_b]
        if i_c_ < collider_state.n_contacts[i_b] - i_c_start:
            nef = constraint_state.n_rows[i_b]

            i_c = collider_state.contact_sort_idx[i_c_start + i_c_, i_b]
            i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
            i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]

            contact = _func_contact_load(i_c, i_b, collider_state, rigid_config)

            I_la = [i_la, i_b] if qd.static(rigid_config.batch_links_info) else i_la
            I_lb = [i_lb, i_b] if qd.static(rigid_config.batch_links_info) else i_lb

            dyn_state.links.is_constrained[i_la, i_b] = True
            if i_lb > -1:
                dyn_state.links.is_constrained[i_lb, i_b] = True

            # FIXME: The reference engine anchors the tangent frame of a plane-capsule contact to the capsule axis,
            # while this frame comes from the normal alone, so the friction rows of plane-capsule pairs do not match
            # it. Anchoring the frame would make the rows depend on the capsule quaternion, whose adjoint the manual
            # backward pass (kernel_manual_add_contact_constraints_bw) must then derive by hand.
            d1, d2 = gu.qd_orthogonals(contact.normal)

            invweight = dyn_info.links.invweight[I_la][0]
            if i_lb > -1:
                invweight = invweight + dyn_info.links.invweight[I_lb][0]

            i_row_start = nef + i_c_ * ROWS_PER_CONTACT
            for i_row_ in range(ROWS_PER_CONTACT):
                i_row = i_row_start + i_row_
                _func_clear_jac_row(i_row, i_b, constraint_state, rigid_config)
                if qd.static(rigid_config.enable_tree_hessian):
                    lin_dir, ang_dir = _func_contact_row_direction(i_row_, d1, d2, contact, rigid_config)
                    _func_write_row_links_force(
                        i_row,
                        i_lb,
                        i_la,
                        i_b,
                        contact.pos,
                        contact.pos,
                        lin_dir,
                        ang_dir,
                        dyn_state,
                        constraint_state,
                        dyn_info,
                        rigid_info,
                        rigid_config,
                    )
            # The rows of a contact share the point whose velocity each dof moves, so both kinematic chains are walked
            # once: every dof's contribution to the point velocity is projected on each row's direction in turn, and
            # the support built on the head row is copied to the others.
            is_same_root = i_lb > -1 and dyn_info.links.root_idx[I_la] == dyn_info.links.root_idx[I_lb]
            n_dofs_row = 0
            for i_side in range(2):
                sign = gs.qd_float(-1.0)
                i_l = i_la
                if i_side == 1:
                    sign = gs.qd_float(1.0)
                    i_l = i_lb
                while i_l > -1:
                    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                    # reverse order to make sure dofs in each row of self.jac_dofs_idx are strictly descending
                    for i_d_ in range(dyn_info.links.n_dofs[I_l]):
                        i_d = dyn_info.links.dof_end[I_l] - 1 - i_d_
                        cdof_ang = dyn_state.dofs.cdof_ang[i_d, i_b]
                        cdof_vel = dyn_state.dofs.cdof_vel[i_d, i_b]
                        quat_identity = gu.qd_identity_quat()
                        offset = contact.pos - dyn_state.links.root_COM[i_l, i_b]
                        _, point_vel = gu.qd_transform_motion_by_trans_quat(cdof_ang, cdof_vel, offset, quat_identity)
                        for i_row_ in range(ROWS_PER_CONTACT):
                            lin_dir, ang_dir = _func_contact_row_direction(i_row_, d1, d2, contact, rigid_config)
                            i_row = i_row_start + i_row_
                            jac = (sign * point_vel) @ lin_dir
                            if qd.static(rigid_config.enable_torsional_friction):
                                # Unconditional fma on zero ang_dir rows: see _func_add_contact_row.
                                jac = jac + (sign * cdof_ang) @ ang_dir
                            constraint_state.jac[i_row, i_d, i_b] = constraint_state.jac[i_row, i_d, i_b] + jac
                        n_dofs_row = _func_append_relevant_dof(
                            i_row_start, i_d, i_b, n_dofs_row, i_side == 1 and is_same_root, constraint_state
                        )
                    i_l = dyn_info.links.parent_idx[I_l]
            _func_sort_relevant_dofs_descending(i_row_start, i_b, n_dofs_row, constraint_state, rigid_config)
            for i_row_ in range(ROWS_PER_CONTACT):
                i_row = i_row_start + i_row_
                constraint_state.jac_n_dofs[i_row, i_b] = n_dofs_row
                if i_row_ > 0:
                    for i_d_ in range(n_dofs_row):
                        constraint_state.jac_dofs_idx[i_row, i_d_, i_b] = constraint_state.jac_dofs_idx[
                            i_row_start, i_d_, i_b
                        ]
            for i_row_ in range(ROWS_PER_CONTACT):
                i_row = i_row_start + i_row_
                jac_qvel = gs.qd_float(0.0)
                for i_d_ in range(n_dofs_row):
                    i_d = constraint_state.jac_dofs_idx[i_row_start, i_d_, i_b]
                    jac_qvel = jac_qvel + constraint_state.jac[i_row, i_d, i_b] * dyn_state.dofs.vel[i_d, i_b]
                _func_write_contact_row_params(
                    i_row, i_row_, i_b, invweight, jac_qvel, contact, constraint_state, rigid_info, rigid_config
                )


@qd.func
def func_add_contact_constraints(
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    B = dyn_state.dofs.ctrl_mode.shape[1]

    if qd.static(rigid_config.enable_cooperative_constraint_kernels or rigid_config.use_link_contact_rows):
        _func_add_contact_constraints_per_row(
            dyn_state, collider_state, constraint_state, dyn_info, rigid_info, rigid_config
        )
    else:
        _func_add_contact_constraints_per_contact(
            dyn_state, collider_state, constraint_state, dyn_info, rigid_info, rigid_config
        )

    ROWS_PER_CONTACT = qd.static(rigid_config.rows_per_contact)
    qd.loop_config(name="add_contact_count", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(B):
        n_rows_contact = (collider_state.n_contacts[i_b] - collider_state.n_contacts_hibernated[i_b]) * ROWS_PER_CONTACT
        constraint_state.n_rows[i_b] = constraint_state.n_rows[i_b] + n_rows_contact
        # The elliptic cone rows are the whole contact segment (rows_per_contact contiguous per contact); joint
        # limits follow.
        if qd.static(rigid_config.enable_elliptic_friction):
            constraint_state.n_rows_cone[i_b] = n_rows_contact
        else:
            constraint_state.n_rows_cone[i_b] = 0


@qd.func
def func_equality_jdotv(
    i_b: int,
    i_l: int,
    point: qd.types.vector(3),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    """Jacobian-derivative bias Jdot @ qvel of a link-attached anchor point.

    Contracting the per-dof columns of the anchor Jacobian time derivative with qvel collapses to link-level
    quantities: the ancestor-chain sum of vel * cdofd is the link's velocity-product spatial acceleration, and the
    link's angular velocity cd_ang contracts the per-column cdof correction terms. The per-column quaternion-dof
    correction (the link's full velocity in place of the accumulated prefix) contracts with qvel to a self-cross that
    vanishes, so the stored cdofd is exact here. Returns (jdotv, cddb_ang): the linear Jdot @ qvel at the anchor and
    the angular Jdot @ qvel of the chain (the weld rotation rows need the latter). Both are zero for the world
    (i_l == -1).
    """
    jdotv = qd.Vector.zero(gs.qd_float, 3)
    cddb_ang = qd.Vector.zero(gs.qd_float, 3)
    if i_l > -1:
        cd_ang = dyn_state.links.cd_ang[i_l, i_b]
        offset = point - dyn_state.links.root_COM[i_l, i_b]
        point_vel = dyn_state.links.cd_vel[i_l, i_b] + cd_ang.cross(offset)
        cddb_vel = qd.Vector.zero(gs.qd_float, 3)
        while i_l > -1:
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
                cddb_ang = cddb_ang + dyn_state.dofs.cdofd_ang[i_d, i_b] * dyn_state.dofs.vel[i_d, i_b]
                cddb_vel = cddb_vel + dyn_state.dofs.cdofd_vel[i_d, i_b] * dyn_state.dofs.vel[i_d, i_b]
            i_l = dyn_info.links.parent_idx[I_l]
        jdotv = cddb_vel + cddb_ang.cross(offset) + cd_ang.cross(point_vel)
    return jdotv, cddb_ang


@qd.func
def func_equality_link_rows(
    i_b: int, i_eq: int, dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Return the rows of an equality constraint coupling two links: a connect, a weld or a screw.

    The equality is the one i_eq of env i_b. Row r constrains lin_dirs[r] . (v1 - v2) + ang_dirs[r] . (w1 - w2) to bring
    errors[r] to zero, v1 being the velocity of point1 attached to link1, v2 of point2 attached to link2, and w1, w2
    their angular velocities. A connect keeps an anchor of each link together with 3 rows, a weld also keeps their
    orientations with 3 more, and a screw leaves link2 a single dof relative to link1 with 5 rows. The data of the
    equality holds:
    connect [0:3] the anchor in the frame of link1, [3:6] in the frame of link2
    weld    [0:3] the anchor in the frame of link2, [3:6] in the frame of link1, [6:10] the orientation of link2 relative
            to link1, [10] the torque scale of the rotation rows
    screw   see func_screw_frame
    Returns a struct (n_rows, point1, point2, lin_dirs, ang_dirs, errors, invweight) holding the row count, anchors,
    row directions, errors and per-row inverse weights, the unused rows being zero.
    """
    EPS = rigid_info.EPS[None]

    eq_type = dyn_info.equalities.eq_type[i_eq, i_b]
    i_l1 = dyn_info.equalities.eq_obj1id[i_eq, i_b]
    i_l2 = dyn_info.equalities.eq_obj2id[i_eq, i_b]
    I_l1 = [i_l1, i_b] if qd.static(rigid_config.batch_links_info) else i_l1
    I_l2 = [i_l2, i_b] if qd.static(rigid_config.batch_links_info) else i_l2
    eq_data = dyn_info.equalities.eq_data[i_eq, i_b]
    invweight = dyn_info.links.invweight[I_l1] + dyn_info.links.invweight[I_l2]

    # The rows of a weld, the largest equality, size the directions (see func_add_relative_motion_rows)
    n_rows = 3
    lin_dirs = qd.Matrix.zero(gs.qd_float, 6, 3)
    ang_dirs = qd.Matrix.zero(gs.qd_float, 6, 3)
    errors = qd.Vector.zero(gs.qd_float, 6)
    rows_invweight = qd.Vector.zero(gs.qd_float, 6)
    point1 = qd.Vector.zero(gs.qd_float, 3)
    point2 = qd.Vector.zero(gs.qd_float, 3)
    if eq_type == gs.EQUALITY_TYPE.CONNECT:
        anchor1_pos, anchor2_pos = eq_data[:3], eq_data[3:6]
        point1 = gu.qd_transform_by_trans_quat(
            anchor1_pos, dyn_state.links.pos[i_l1, i_b], dyn_state.links.quat[i_l1, i_b]
        )
        point2 = gu.qd_transform_by_trans_quat(
            anchor2_pos, dyn_state.links.pos[i_l2, i_b], dyn_state.links.quat[i_l2, i_b]
        )
        errors[:3] = point1 - point2
        for i_axis in qd.static(range(3)):
            lin_dirs[i_axis, i_axis] = 1.0
            rows_invweight[i_axis] = invweight[0]
    elif eq_type == gs.EQUALITY_TYPE.WELD:
        anchor2_pos, anchor1_pos = eq_data[:3], eq_data[3:6]
        relpose = eq_data[6:10]
        torquescale = eq_data[10]
        quat1 = dyn_state.links.quat[i_l1, i_b]
        quat2 = dyn_state.links.quat[i_l2, i_b]
        point1 = gu.qd_transform_by_trans_quat(anchor1_pos, dyn_state.links.pos[i_l1, i_b], quat1)
        point2 = gu.qd_transform_by_trans_quat(anchor2_pos, dyn_state.links.pos[i_l2, i_b], quat2)
        # The orientation error is the vector part of inv(quat2) * quat1 * relpose, scaled by the torque scale. Its rate
        # is linear in the relative angular velocity omega: half the vector part of inv(quat2) * (0, omega) * quat1 *
        # relpose, so each basis vector of omega gives one column of the rotation rows.
        quat_ref = gu.qd_quat_mul(quat1, relpose)
        inv_quat2 = gu.qd_inv_quat(quat2)
        error_quat = gu.qd_quat_mul(inv_quat2, quat_ref)
        n_rows = 6
        errors[:3] = point1 - point2
        errors[3:] = error_quat[1:] * torquescale
        for i_axis in qd.static(range(3)):
            lin_dirs[i_axis, i_axis] = 1.0
            rows_invweight[i_axis] = invweight[0]
            rows_invweight[i_axis + 3] = invweight[1]
            basis = qd.Vector.zero(gs.qd_float, 3)
            basis[i_axis] = 1.0
            column = gu.qd_quat_mul(gu.qd_quat_mul_axis(inv_quat2, basis), quat_ref)
            ang_dirs[3:, i_axis] = 0.5 * torquescale * column[1:]
    else:
        relpose = eq_data[6:10]
        axis_local = eq_data[10:13]
        pitch_cos = eq_data[13]
        pitch_sin = eq_data[14]

        # point1 faces the anchor of link2 across the axis, so the two differ by the radial error alone.
        point1, point2, axis, travel = func_screw_frame(i_b, i_eq, dyn_state, dyn_info)
        # Orientation link1 would have if rigidly attached to link2 at the reference pose.
        quat2_ref = gu.qd_quat_mul(dyn_state.links.quat[i_l2, i_b], gu.qd_inv_quat(relpose))

        # Rotation of link2 since the reference pose in link1's frame, real part non-negative for a turn in [-pi, pi].
        quat_delta = gu.qd_quat_mul(gu.qd_inv_quat(dyn_state.links.quat[i_l1, i_b]), quat2_ref)
        if quat_delta[0] < 0.0:
            quat_delta = -quat_delta
        turn_wrapped = 2.0 * qd.atan2(axis_local.dot(quat_delta[1:]), quat_delta[0])
        turn = turn_wrapped
        if qd.abs(pitch_sin) > EPS:
            turn_travel = travel * pitch_cos / pitch_sin
            turn = turn_wrapped + 2.0 * qd.math.pi * qd.floor((turn_travel - turn_wrapped) / (2.0 * qd.math.pi) + 0.5)
        # The swing is that rotation once its twist about the axis is removed, as twice the vector part of its
        # quaternion, which keeps growing with the swing angle up to a half turn.
        half_turn_wrapped = 0.5 * turn_wrapped
        quat_twist = qd.Vector.zero(gs.qd_float, 4)
        quat_twist[0] = qd.cos(half_turn_wrapped)
        quat_twist[1:] = qd.sin(half_turn_wrapped) * axis_local
        quat_swing = gu.qd_quat_mul(quat_delta, gu.qd_inv_quat(quat_twist))
        if quat_swing[0] < 0.0:
            quat_swing = -quat_swing
        swing = gu.qd_transform_by_quat(2.0 * quat_swing[1:], dyn_state.links.quat[i_l1, i_b])
        dir_u, dir_v = gu.qd_orthogonals(axis)

        # Two rows keep link2 on the axis, two keep it from swinging off it, and the last one couples its travel and turn
        n_rows = 5
        transverse = qd.Matrix.rows([dir_u, dir_v])
        lin_dirs[:2, :] = transverse
        ang_dirs[2:4, :] = transverse
        lin_dirs[4, :] = pitch_cos * axis
        ang_dirs[4, :] = -pitch_sin * axis
        errors[:2] = transverse @ (point1 - point2)
        errors[2:4] = -(transverse @ swing)
        errors[4] = pitch_sin * turn - pitch_cos * travel
        rows_invweight[0] = invweight[0]
        rows_invweight[1] = invweight[0]
        rows_invweight[2] = invweight[1]
        rows_invweight[3] = invweight[1]
        rows_invweight[4] = pitch_cos**2 * invweight[0] + pitch_sin**2 * invweight[1]
    return qd.Struct(
        n_rows=n_rows,
        point1=point1,
        point2=point2,
        lin_dirs=lin_dirs,
        ang_dirs=ang_dirs,
        errors=errors,
        invweight=rows_invweight,
    )


@qd.func
def func_add_link_equality(
    i_b: int,
    i_eq: int,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Add the rows of an equality constraint coupling two links: a connect, a weld or a screw.

    The equality is the one i_eq of env i_b, its rows those of func_equality_link_rows. All types share one walk of the
    kinematic chains for the Jacobian of their rows and one for its bias.
    """
    EPS = rigid_info.EPS[None]

    eq_type = dyn_info.equalities.eq_type[i_eq, i_b]
    i_l1 = dyn_info.equalities.eq_obj1id[i_eq, i_b]
    i_l2 = dyn_info.equalities.eq_obj2id[i_eq, i_b]
    eq_data = dyn_info.equalities.eq_data[i_eq, i_b]
    eq_rows = func_equality_link_rows(i_b, i_eq, dyn_state, dyn_info, rigid_info, rigid_config)

    dyn_state.links.is_constrained[i_l1, i_b] = True
    if i_l2 > -1:
        dyn_state.links.is_constrained[i_l2, i_b] = True

    i_row_start = qd.atomic_add(constraint_state.n_rows[i_b], eq_rows.n_rows)
    qd.atomic_add(constraint_state.n_rows_equality[i_b], eq_rows.n_rows)
    jac_qvel = func_add_relative_motion_rows(
        i_row_start,
        i_b,
        i_l1,
        i_l2,
        eq_rows.n_rows,
        eq_rows.point1,
        eq_rows.point2,
        eq_rows.lin_dirs,
        eq_rows.ang_dirs,
        dyn_state,
        constraint_state,
        dyn_info,
        rigid_info,
        rigid_config,
    )

    # The reference acceleration of each row tracks the true relative acceleration, so the centripetal/Coriolis bias
    # Jdot @ qvel is subtracted from it, without which closed chains (e.g. four-bar linkages) accumulate constraint
    # violation. Contracting the Jacobian derivative of a row with qvel gives its directions applied to the linear and
    # angular bias of the anchor pair (see func_equality_jdotv), plus what moves the directions themselves.
    omega1 = dyn_state.links.cd_ang[i_l1, i_b]
    jdotv = qd.Vector.zero(gs.qd_float, 3)
    cddb_ang = qd.Vector.zero(gs.qd_float, 3)
    vel_rel = qd.Vector.zero(gs.qd_float, 3)
    omega_rel = qd.Vector.zero(gs.qd_float, 3)
    for i_side in range(2):
        sign = gs.qd_float(1.0)
        i_l = i_l1
        point = eq_rows.point1
        if i_side == 1:
            sign = gs.qd_float(-1.0)
            i_l = i_l2
            point = eq_rows.point2
        jdotv_link, cddb_ang_link = func_equality_jdotv(i_b, i_l, point, dyn_state, dyn_info, rigid_config)
        jdotv = jdotv + sign * jdotv_link
        cddb_ang = cddb_ang + sign * cddb_ang_link
        if i_l > -1:
            vel_rel = vel_rel + sign * func_vel_at_point(i_l, i_b, point, dyn_state.links)
            omega_rel = omega_rel + sign * dyn_state.links.cd_ang[i_l, i_b]
    rows_aref_bias = eq_rows.lin_dirs @ jdotv + eq_rows.ang_dirs @ cddb_ang
    if eq_type == gs.EQUALITY_TYPE.WELD:
        # The rotation rows also follow the orientations of both links: differentiating them in time with the product
        # rule, quaternion derivatives being quat_dot = 0.5 * (0, omega) * quat, adds the two terms below.
        relpose = eq_data[6:10]
        torquescale = eq_data[10]
        quat1 = dyn_state.links.quat[i_l1, i_b]
        quat2 = dyn_state.links.quat[i_l2, i_b]
        omega2 = dyn_state.links.cd_ang[i_l2, i_b]
        quat_ref = gu.qd_quat_mul(quat1, relpose)
        quat_dot1 = 0.5 * gu.qd_quat_mul(gs.qd_vec4([0.0, omega1[0], omega1[1], omega1[2]]), quat1)
        quat_dot2 = 0.5 * gu.qd_quat_mul(gs.qd_vec4([0.0, omega2[0], omega2[1], omega2[2]]), quat2)
        bias_quat2 = gu.qd_quat_mul(gu.qd_quat_mul_axis(gu.qd_inv_quat(quat_dot2), omega_rel), quat_ref)
        bias_quat1 = gu.qd_quat_mul(
            gu.qd_quat_mul_axis(gu.qd_inv_quat(quat2), omega_rel), gu.qd_quat_mul(quat_dot1, relpose)
        )
        rows_aref_bias[3:] = rows_aref_bias[3:] + 0.5 * (bias_quat2[1:] + bias_quat1[1:]) * torquescale
    elif eq_type == gs.EQUALITY_TYPE.SCREW:
        # The screw rows are attached to link1, so their rotation adds a term (omega1 x dir) . x = dir . (x x omega1)
        # for each relative velocity x.
        rows_aref_bias = (
            rows_aref_bias + eq_rows.lin_dirs @ vel_rel.cross(omega1) + eq_rows.ang_dirs @ omega_rel.cross(omega1)
        )

    sol_params = dyn_info.equalities.sol_params[i_eq, i_b]
    error_norm = eq_rows.errors.norm()
    for i_row_ in range(eq_rows.n_rows):
        imp, aref = gu.func_imp_aref(sol_params, -error_norm, jac_qvel[i_row_], eq_rows.errors[i_row_])
        diag = qd.max(eq_rows.invweight[i_row_] * (1.0 - imp) / imp, EPS)

        constraint_state.diag[i_row_start + i_row_, i_b] = diag
        constraint_state.aref[i_row_start + i_row_, i_b] = aref - rows_aref_bias[i_row_]
        constraint_state.efc_D[i_row_start + i_row_, i_b] = 1.0 / diag


@qd.func
def func_add_joint_equality(
    i_b: int,
    i_eq: int,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    EPS = rigid_info.EPS[None]

    sol_params = dyn_info.equalities.sol_params[i_eq, i_b]

    i_j1 = dyn_info.equalities.eq_obj1id[i_eq, i_b]
    I_j1 = [i_j1, i_b] if qd.static(rigid_config.batch_joints_info) else i_j1
    i_q1 = dyn_info.joints.q_start[I_j1]
    i_d1 = dyn_info.joints.dof_start[I_j1]
    I_d1 = [i_d1, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d1

    i_j2 = dyn_info.equalities.eq_obj2id[i_eq, i_b]
    i_d2 = -1
    pos2_delta = gs.qd_float(0.0)
    if i_j2 >= 0:
        I_j2 = [i_j2, i_b] if qd.static(rigid_config.batch_joints_info) else i_j2
        i_q2 = dyn_info.joints.q_start[I_j2]
        i_d2 = dyn_info.joints.dof_start[I_j2]
        pos2_delta = rigid_info.qpos[i_q2, i_b] - rigid_info.qpos0[i_q2, i_b]

    i_row = qd.atomic_add(constraint_state.n_rows[i_b], 1)
    qd.atomic_add(constraint_state.n_rows_equality[i_b], 1)

    _func_clear_jac_row(i_row, i_b, constraint_state, rigid_config)

    pos1_delta = rigid_info.qpos[i_q1, i_b] - rigid_info.qpos0[i_q1, i_b]
    eq_data = dyn_info.equalities.eq_data[i_eq, i_b]
    error, d_poly_d_pos2_delta = gu.func_joint_equality_residual(pos1_delta, pos2_delta, eq_data)

    constraint_state.jac[i_row, i_d1, i_b] = gs.qd_float(1.0)
    jac_qvel = dyn_state.dofs.vel[i_d1, i_b]
    invweight = dyn_info.dofs.invweight[I_d1]
    if i_j2 >= 0:
        I_d2 = [i_d2, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d2
        constraint_state.jac[i_row, i_d2, i_b] = -d_poly_d_pos2_delta
        jac_qvel = jac_qvel - d_poly_d_pos2_delta * dyn_state.dofs.vel[i_d2, i_b]
        invweight = invweight + dyn_info.dofs.invweight[I_d2]

    imp, aref = gu.func_imp_aref(sol_params, -qd.abs(error), jac_qvel, error)

    diag = qd.max(invweight * (1.0 - imp) / imp, EPS)

    constraint_state.diag[i_row, i_b] = diag
    constraint_state.aref[i_row, i_b] = aref
    constraint_state.efc_D[i_row, i_b] = 1.0 / diag

    # Populate jac_dofs_idx for this joint-equality constraint, so the sparse-Jacobian iterations see its relevant
    # DOFs (otherwise they would see 0 and produce zero forces, leading to NaN in the solver).
    n_dofs_row = 0
    constraint_state.jac_dofs_idx[i_row, n_dofs_row, i_b] = i_d1
    n_dofs_row += 1
    if i_j2 >= 0 and i_d2 != i_d1:
        constraint_state.jac_dofs_idx[i_row, n_dofs_row, i_b] = i_d2
        n_dofs_row += 1
    constraint_state.jac_n_dofs[i_row, i_b] = n_dofs_row
    _func_sort_relevant_dofs_descending(i_row, i_b, n_dofs_row, constraint_state, rigid_config)


@qd.func
def func_clear_links_constrained(links_state: LinksState, rigid_config: qd.template()):
    """Reset the constraint involvement of every link (see is_constrained in rigid/data.py), which the constraint
    assembly or a coupler solving instead of it marks back for the substep."""
    qd.loop_config(name="clear_links_constrained", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(*links_state.pos.shape, axes=qd.static(eoa(links_state.is_constrained))):
        links_state.is_constrained[i_l, i_b] = False


@qd.func
def func_mark_link_constrained(i_l: int, i_b: int, links_state: LinksState):
    """Mark a link involved in a constraint for the substep, which keeps a free link on the standard update (see
    func_is_midpoint_eligible)."""
    links_state.is_constrained[i_l, i_b] = True


@qd.func
def func_add_equality_constraints(
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    B = dyn_state.dofs.ctrl_mode.shape[1]

    # The equality funcs below and the contact assembly mark the constrained links back
    func_clear_links_constrained(dyn_state.links, rigid_config)

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_b in range(B):
        constraint_state.n_rows[i_b] = 0
        constraint_state.n_rows_equality[i_b] = 0

        n_equalities = rigid_info.n_equalities[None] + dyn_info.equalities.n_dynamic_constraints[i_b]
        for i_eq in range(n_equalities):
            if dyn_info.equalities.eq_type[i_eq, i_b] == gs.EQUALITY_TYPE.JOINT:
                func_add_joint_equality(i_b, i_eq, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config)
            else:
                func_add_link_equality(i_b, i_eq, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config)


@qd.kernel(fastcache=True)
def kernel_add_equality_constraints(
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Run func_add_equality_constraints on its own, outside the substep graph that captures it."""
    func_add_equality_constraints(dyn_state, constraint_state, dyn_info, rigid_info, rigid_config)


@qd.func
def func_add_inequality_constraints(
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    # The rows of a contact follow its position i_c_ in contact_sort_idx, which the detection fixed (see
    # func_clamp_prune_contacts), so the solve order is deterministic despite the racy atomic_add narrowphase layout.
    # The island partition precedes the assembly (see func_build_islands in abd/island.py), since its wake-ups promote
    # the kept contacts of the sleepers among the live ones. The row grouping it feeds waits for the rows, in
    # kernel_solve_init.
    func_add_frictionloss_constraints(dyn_state, constraint_state, dyn_info, rigid_info, rigid_config)
    # Keep the explicit Jacobian contiguous. Elliptic contacts keep their place just after frictionloss, where the
    # cone solve expects them.
    if qd.static(rigid_config.has_trailing_contact_rows):
        func_add_limit_constraints(dyn_state, constraint_state, dyn_info, rigid_info, rigid_config)
    if qd.static(rigid_config.enable_collision):
        func_add_contact_constraints(dyn_state, collider_state, constraint_state, dyn_info, rigid_info, rigid_config)
    if qd.static(not rigid_config.has_trailing_contact_rows):
        func_add_limit_constraints(dyn_state, constraint_state, dyn_info, rigid_info, rigid_config)


@qd.kernel(fastcache=True)
def kernel_add_inequality_constraints(
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Run func_add_inequality_constraints on its own, outside the substep graph that captures it."""
    func_add_inequality_constraints(dyn_state, collider_state, constraint_state, dyn_info, rigid_info, rigid_config)


@qd.func
def _func_joint_limit_gap(i_j: int, i_b: int, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()):
    """Return the dof of a joint and its distances to the lower and upper limits, positive within them.

    A joint other than revolute or prismatic is reported within its limits.
    """
    I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
    i_d = dyn_info.joints.dof_start[I_j]
    pos_delta_min = gs.qd_float(1.0)
    pos_delta_max = gs.qd_float(1.0)
    if dyn_info.joints.type[I_j] == gs.JOINT_TYPE.REVOLUTE or dyn_info.joints.type[I_j] == gs.JOINT_TYPE.PRISMATIC:
        i_q = dyn_info.joints.q_start[I_j]
        I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
        pos_delta_min = rigid_info.qpos[i_q, i_b] - dyn_info.dofs.limit[I_d][0]
        pos_delta_max = dyn_info.dofs.limit[I_d][1] - rigid_info.qpos[i_q, i_b]
    return i_d, pos_delta_min, pos_delta_max


@qd.func
def _func_add_joint_limit_row(
    i_row: int,
    i_j: int,
    i_d: int,
    i_b: int,
    pos_delta_min: float,
    pos_delta_max: float,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Write row i_row of the constraint system for the joint i_j past one of its limits."""
    EPS = rigid_info.EPS[None]
    I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
    I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d

    pos_delta = qd.min(pos_delta_min, pos_delta_max)
    jac = (pos_delta_min < pos_delta_max) * 2 - 1
    jac_qvel = jac * dyn_state.dofs.vel[i_d, i_b]
    imp, aref = gu.func_imp_aref(dyn_info.joints.sol_params[I_j], pos_delta, jac_qvel, pos_delta)
    diag = qd.max(dyn_info.dofs.invweight[I_d] * (1 - imp) / imp, EPS)

    constraint_state.diag[i_row, i_b] = diag
    constraint_state.aref[i_row, i_b] = aref
    constraint_state.efc_D[i_row, i_b] = 1 / diag

    _func_clear_jac_row(i_row, i_b, constraint_state, rigid_config)
    constraint_state.jac[i_row, i_d, i_b] = jac

    constraint_state.jac_n_dofs[i_row, i_b] = 1
    constraint_state.jac_dofs_idx[i_row, 0, i_b] = i_d


@qd.func
def func_screw_frame(i_b: int, i_eq: int, dyn_state: DynState, dyn_info: DynInfo):
    """Locate a screw constraint in the world frame and measure its travel.

    The screw constraint is the equality i_eq of env i_b. Its data follows the layout of kernel_add_dynamic_constraint,
    with the type-specific entries:
    [10:13] the unit screw axis, in the frame of link1
    [13:15] (cos, sin) of the direction of (1, p), p being the travel per radian of turn, so that the coupling row
            holds sin * turn - cos * travel at zero
    [15:17] the lower and upper travel limits
    [17]    the dry friction
    Returns the point of the axis facing the anchor of link2, that anchor, the axis and the travel of link2 along it,
    all in the world frame.
    """
    i_l1 = dyn_info.equalities.eq_obj1id[i_eq, i_b]
    i_l2 = dyn_info.equalities.eq_obj2id[i_eq, i_b]
    eq_data = dyn_info.equalities.eq_data[i_eq, i_b]
    anchor2_pos, anchor1_pos = eq_data[:3], eq_data[3:6]
    axis_local = eq_data[10:13]

    quat1 = dyn_state.links.quat[i_l1, i_b]
    anchor1 = gu.qd_transform_by_trans_quat(anchor1_pos, dyn_state.links.pos[i_l1, i_b], quat1)
    anchor2 = gu.qd_transform_by_trans_quat(
        anchor2_pos, dyn_state.links.pos[i_l2, i_b], dyn_state.links.quat[i_l2, i_b]
    )
    axis = gu.qd_transform_by_quat(axis_local, quat1)
    travel = axis.dot(anchor2 - anchor1)
    return anchor1 + travel * axis, anchor2, axis, travel


@qd.func
def func_add_relative_motion_rows(
    i_row_start: int,
    i_b: int,
    i_l1: int,
    i_l2: int,
    n_rows: int,
    point1: qd.types.vector(3),
    point2: qd.types.vector(3),
    lin_dirs,
    ang_dirs,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Write the Jacobian of consecutive constraint rows measuring the motion of a link relative to another.

    The rate of row i_row_start + i_row_ is lin_dirs[i_row_] . (vel1 - vel2) + ang_dirs[i_row_] . (omega1 - omega2),
    with vel1 the velocity of point1 attached to link i_l1 and vel2 that of point2 attached to link i_l2 (the world if
    -1), in env i_b. The first n_rows rows of the directions are written. One walk of both kinematic chains fills every
    row, and all the rows record the support of the walk. Returns the rate of each row.
    """
    for i_row_ in range(n_rows):
        _func_clear_jac_row(i_row_start + i_row_, i_b, constraint_state, rigid_config)
    if qd.static(rigid_config.enable_tree_hessian):
        for i_row_ in range(n_rows):
            _func_write_row_links_force(
                i_row_start + i_row_,
                i_l1,
                i_l2,
                i_b,
                point1,
                point2,
                lin_dirs[i_row_, :],
                ang_dirs[i_row_, :],
                dyn_state,
                constraint_state,
                dyn_info,
                rigid_info,
                rigid_config,
            )

    I_l1 = [i_l1, i_b] if qd.static(rigid_config.batch_links_info) else i_l1
    I_l2 = [i_l2, i_b] if qd.static(rigid_config.batch_links_info) else i_l2
    is_same_root = i_l2 > -1 and dyn_info.links.root_idx[I_l1] == dyn_info.links.root_idx[I_l2]

    n_dofs_row = 0
    jac_qvel = qd.Vector.zero(gs.qd_float, qd.static(lin_dirs.n))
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
                arm = point - dyn_state.links.root_COM[i_l, i_b]
                point_vel = dyn_state.dofs.cdof_vel[i_d, i_b] - arm.cross(cdof_ang)
                jac = sign * (lin_dirs @ point_vel + ang_dirs @ cdof_ang)
                jac_qvel = jac_qvel + jac * dyn_state.dofs.vel[i_d, i_b]
                for i_row_ in qd.static(range(lin_dirs.n)):
                    if i_row_ < n_rows:
                        constraint_state.jac[i_row_start + i_row_, i_d, i_b] = (
                            constraint_state.jac[i_row_start + i_row_, i_d, i_b] + jac[i_row_]
                        )
                n_dofs_row = _func_append_relevant_dof(
                    i_row_start, i_d, i_b, n_dofs_row, i_side == 1 and is_same_root, constraint_state
                )
            i_l = dyn_info.links.parent_idx[I_l]

    # DOFs from two entities are only descending within each entity, while incremental Cholesky requires globally
    # descending order. All the rows share the support of the first one.
    _func_sort_relevant_dofs_descending(i_row_start, i_b, n_dofs_row, constraint_state, rigid_config)
    for i_row_ in range(n_rows):
        constraint_state.jac_n_dofs[i_row_start + i_row_, i_b] = n_dofs_row
        if i_row_ > 0:
            for i_d_ in range(n_dofs_row):
                constraint_state.jac_dofs_idx[i_row_start + i_row_, i_d_, i_b] = constraint_state.jac_dofs_idx[
                    i_row_start, i_d_, i_b
                ]
    return jac_qvel


@qd.func
def func_add_dynamic_constraint_rows_per_env(
    tid: int,
    i_b: int,
    i_row_limit_next: int,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Add the rows along the free motion of the dynamic constraints of an env: their dry friction and violated limits.

    The rows belong to env i_b, whose dynamic constraints are spread over the lanes of its block on the cooperative path
    of func_add_limit_constraints, lane tid taking one constraint at a time, and are all taken by a single thread
    otherwise. A screw constraint has a friction row resisting the turn about its axis, or the travel along it for an
    infinite pitch, and a limit row resisting the travel past a limit. The friction rows fill the end of the
    frictionloss block, which func_add_frictionloss_constraints reserves for them, and the limit rows start at row
    i_row_limit_next, both in the order of the constraints. One walk of the kinematic chains serves every row (see
    func_add_relative_motion_rows). Returns the row following the last limit row.
    """
    BLOCK_DIM = qd.static(
        32 if rigid_config.enable_cooperative_constraint_kernels and rigid_config.enable_joint_limit else 1
    )
    EPS = rigid_info.EPS[None]
    i_eq_start = rigid_info.n_equalities[None]
    i_eq_end = i_eq_start + dyn_info.equalities.n_dynamic_constraints[i_b]
    n_chunks = (i_eq_end - i_eq_start + BLOCK_DIM - 1) // BLOCK_DIM

    # The number of reserved friction rows sets where they start
    n_rows_friction = 0
    for i_chunk_ in range(n_chunks):
        i_eq = i_eq_start + i_chunk_ * BLOCK_DIM + tid
        has_friction = False
        if i_eq < i_eq_end:
            has_friction = (
                dyn_info.equalities.eq_type[i_eq, i_b] == gs.EQUALITY_TYPE.SCREW
                and dyn_info.equalities.eq_data[i_eq, i_b][17] > EPS
            )
        n_rows_friction_chunk = qd.cast(has_friction, gs.qd_int)
        if qd.static(BLOCK_DIM > 1):
            _, n_rows_friction_chunk = su.qd_block_scan(qd.cast(has_friction, gs.qd_int))
        n_rows_friction = n_rows_friction + n_rows_friction_chunk

    i_row_friction_next = (
        constraint_state.n_rows_equality[i_b] + constraint_state.n_rows_frictionloss[i_b] - n_rows_friction
    )
    for i_chunk_ in range(n_chunks):
        i_eq = i_eq_start + i_chunk_ * BLOCK_DIM + tid
        has_friction = False
        has_limit = False
        point1 = qd.Vector.zero(gs.qd_float, 3)
        point2 = qd.Vector.zero(gs.qd_float, 3)
        axis = qd.Vector.zero(gs.qd_float, 3)
        travel = gs.qd_float(0.0)
        eq_data = qd.Vector.zero(gs.qd_float, 18)
        if i_eq < i_eq_end:
            if dyn_info.equalities.eq_type[i_eq, i_b] == gs.EQUALITY_TYPE.SCREW:
                eq_data = dyn_info.equalities.eq_data[i_eq, i_b]
                point1, point2, axis, travel = func_screw_frame(i_b, i_eq, dyn_state, dyn_info)
                has_friction = eq_data[17] > EPS
                has_limit = travel < eq_data[15] or travel > eq_data[16]
        n_rows_friction_incl = qd.cast(has_friction, gs.qd_int)
        n_rows_friction_chunk = n_rows_friction_incl
        n_rows_limit_incl = qd.cast(has_limit, gs.qd_int)
        n_rows_limit_chunk = n_rows_limit_incl
        if qd.static(BLOCK_DIM > 1):
            n_rows_friction_incl, n_rows_friction_chunk = su.qd_block_scan(qd.cast(has_friction, gs.qd_int))
            n_rows_limit_incl, n_rows_limit_chunk = su.qd_block_scan(qd.cast(has_limit, gs.qd_int))

        if has_friction or has_limit:
            i_l1 = dyn_info.equalities.eq_obj1id[i_eq, i_b]
            i_l2 = dyn_info.equalities.eq_obj2id[i_eq, i_b]
            I_l1 = [i_l1, i_b] if qd.static(rigid_config.batch_links_info) else i_l1
            I_l2 = [i_l2, i_b] if qd.static(rigid_config.batch_links_info) else i_l2
            invweight = dyn_info.links.invweight[I_l1] + dyn_info.links.invweight[I_l2]
            pos_delta_min = travel - eq_data[15]
            pos_delta_max = eq_data[16] - travel

            for i_kind in range(2):
                # The row measures the turn or the travel of link1 relative to link2, in the direction that the limit
                # row pushes link2 back inside the limits.
                is_friction = i_kind == 0
                is_turn = is_friction and eq_data[13] > EPS
                lin_dir = axis
                ang_dir = qd.Vector.zero(gs.qd_float, 3)
                if is_turn:
                    lin_dir, ang_dir = ang_dir, lin_dir
                pos_delta = gs.qd_float(0.0)
                i_row = i_row_friction_next + n_rows_friction_incl - 1
                is_active = has_friction
                if not is_friction:
                    pos_delta = qd.min(pos_delta_min, pos_delta_max)
                    if pos_delta_min < pos_delta_max:
                        lin_dir = -axis
                    i_row = i_row_limit_next + n_rows_limit_incl - 1
                    is_active = has_limit

                if is_active:
                    jac_qvel = func_add_relative_motion_rows(
                        i_row,
                        i_b,
                        i_l1,
                        i_l2,
                        1,
                        point1,
                        point2,
                        qd.Matrix.rows([lin_dir]),
                        qd.Matrix.rows([ang_dir]),
                        dyn_state,
                        constraint_state,
                        dyn_info,
                        rigid_info,
                        rigid_config,
                    )

                    row_invweight = invweight[1] if is_turn else invweight[0]
                    sol_params = dyn_info.equalities.sol_params[i_eq, i_b]
                    imp, aref = gu.func_imp_aref(sol_params, pos_delta, jac_qvel[0], pos_delta)
                    diag = qd.max(row_invweight * (1.0 - imp) / imp, EPS)

                    constraint_state.diag[i_row, i_b] = diag
                    constraint_state.aref[i_row, i_b] = aref
                    constraint_state.efc_D[i_row, i_b] = 1.0 / diag
                    if is_friction:
                        constraint_state.efc_frictionloss[i_row, i_b] = eq_data[17]

        i_row_friction_next = i_row_friction_next + n_rows_friction_chunk
        i_row_limit_next = i_row_limit_next + n_rows_limit_chunk
    return i_row_limit_next


@qd.func
def func_add_limit_constraints(
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Add the rows of the joints past their limits, then the rows along the free motion of the dynamic constraints.

    The dynamic constraints are handled in the same loop over the envs as the joints, sparing a launch of their own, and
    share its cooperative path (see func_add_dynamic_constraint_rows_per_env).
    """
    B = constraint_state.jac.shape[2]
    n_links = dyn_info.links.root_idx.shape[0]

    # On the cooperative path, one block per env takes 32 joints at a time, and a prefix sum over the lanes numbers the
    # rows of the joints at their limit in joint order, the order of the serial walk over links below.
    if qd.static(rigid_config.enable_cooperative_constraint_kernels and rigid_config.enable_joint_limit):
        BLOCK_DIM = qd.static(32)
        n_joints = dyn_info.joints.type.shape[0]
        qd.loop_config(name="add_limit_constraints", block_dim=BLOCK_DIM)
        for i_b, tid in qd.ndrange(B, BLOCK_DIM):
            i_row_limit_next = constraint_state.n_rows[i_b]
            for i_chunk_ in range((n_joints + BLOCK_DIM - 1) // BLOCK_DIM):
                i_j = i_chunk_ * BLOCK_DIM + tid
                i_d = 0
                pos_delta_min = gs.qd_float(1.0)
                pos_delta_max = gs.qd_float(1.0)
                if i_j < n_joints:
                    i_d, pos_delta_min, pos_delta_max = _func_joint_limit_gap(
                        i_j, i_b, dyn_info, rigid_info, rigid_config
                    )
                is_at_limit = qd.min(pos_delta_min, pos_delta_max) < 0
                n_rows_incl, n_rows_chunk = su.qd_block_scan(qd.cast(is_at_limit, gs.qd_int))
                if is_at_limit:
                    _func_add_joint_limit_row(
                        i_row_limit_next + n_rows_incl - 1,
                        i_j,
                        i_d,
                        i_b,
                        pos_delta_min,
                        pos_delta_max,
                        dyn_state,
                        constraint_state,
                        dyn_info,
                        rigid_info,
                        rigid_config,
                    )
                i_row_limit_next = i_row_limit_next + n_rows_chunk
            i_row_limit_next = func_add_dynamic_constraint_rows_per_env(
                tid, i_b, i_row_limit_next, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config
            )
            if tid == 0:
                constraint_state.n_rows[i_b] = i_row_limit_next
    else:
        # TODO: sparse mode
        qd.loop_config(name="add_limit_constraints", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
        for i_b in range(B):
            if qd.static(rigid_config.enable_joint_limit):
                for i_l in range(n_links):
                    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                    for i_j in range(dyn_info.links.joint_start[I_l], dyn_info.links.joint_end[I_l]):
                        i_d, pos_delta_min, pos_delta_max = _func_joint_limit_gap(
                            i_j, i_b, dyn_info, rigid_info, rigid_config
                        )
                        if qd.min(pos_delta_min, pos_delta_max) < 0:
                            i_row = qd.atomic_add(constraint_state.n_rows[i_b], 1)
                            _func_add_joint_limit_row(
                                i_row,
                                i_j,
                                i_d,
                                i_b,
                                pos_delta_min,
                                pos_delta_max,
                                dyn_state,
                                constraint_state,
                                dyn_info,
                                rigid_info,
                                rigid_config,
                            )
            constraint_state.n_rows[i_b] = func_add_dynamic_constraint_rows_per_env(
                0, i_b, constraint_state.n_rows[i_b], dyn_state, constraint_state, dyn_info, rigid_info, rigid_config
            )


@qd.func
def func_add_frictionloss_constraints(
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    EPS = rigid_info.EPS[None]

    B = constraint_state.jac.shape[2]
    n_links = dyn_info.links.root_idx.shape[0]

    # TODO: sparse mode
    # FIXME: The condition `if dyn_info.dofs.frictionloss[I_d] > EPS:` is not correctly evaluated on Apple Metal
    # if `serialize=True`...
    qd.loop_config(
        name="add_frictionloss_constraints",
        serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL and rigid_config.backend != gs.metal),
    )
    for i_b in range(B):
        constraint_state.n_rows_frictionloss[i_b] = 0

        for i_l in range(n_links):
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l

            for i_j in range(dyn_info.links.joint_start[I_l], dyn_info.links.joint_end[I_l]):
                I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j

                for i_d in range(dyn_info.joints.dof_start[I_j], dyn_info.joints.dof_end[I_j]):
                    I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d

                    if dyn_info.dofs.frictionloss[I_d] > EPS:
                        jac = 1.0
                        jac_qvel = jac * dyn_state.dofs.vel[i_d, i_b]
                        imp, aref = gu.func_imp_aref(dyn_info.joints.sol_params[I_j], 0.0, jac_qvel, 0.0)
                        diag = qd.max(dyn_info.dofs.invweight[I_d] * (1.0 - imp) / imp, EPS)

                        i_row = qd.atomic_add(constraint_state.n_rows[i_b], 1)
                        qd.atomic_add(constraint_state.n_rows_frictionloss[i_b], 1)

                        constraint_state.diag[i_row, i_b] = diag
                        constraint_state.aref[i_row, i_b] = aref
                        constraint_state.efc_D[i_row, i_b] = 1.0 / diag
                        constraint_state.efc_frictionloss[i_row, i_b] = dyn_info.dofs.frictionloss[I_d]
                        _func_clear_jac_row(i_row, i_b, constraint_state, rigid_config)
                        constraint_state.jac[i_row, i_d, i_b] = jac

                        constraint_state.jac_dofs_idx[i_row, 0, i_b] = i_d
                        constraint_state.jac_n_dofs[i_row, i_b] = 1

        # The dry friction rows of the screw constraints close the block, written by
        # func_add_dynamic_constraint_rows_per_env.
        i_eq_start = rigid_info.n_equalities[None]
        for i_eq in range(i_eq_start, i_eq_start + dyn_info.equalities.n_dynamic_constraints[i_b]):
            if dyn_info.equalities.eq_type[i_eq, i_b] == gs.EQUALITY_TYPE.SCREW:
                if dyn_info.equalities.eq_data[i_eq, i_b][17] > EPS:
                    qd.atomic_add(constraint_state.n_rows[i_b], 1)
                    qd.atomic_add(constraint_state.n_rows_frictionloss[i_b], 1)


# ==================================== Runtime User-Specified Dynamic Constraints =====================================


@qd.kernel(fastcache=True)
def kernel_add_dynamic_constraint(
    i_l1: int,
    i_l2: int,
    i_l_anchor: int,
    envs_idx: qd.types.ndarray(),
    eq_type: int,
    anchor_pos: qd.types.ndarray(element_dim=1),
    eq_data_tail: qd.types.ndarray(element_dim=1),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Register a constraint between two links, taking their current relative pose as its reference.

    The anchor of each selected env is its row of anchor_pos, a point given in the frame of link i_l_anchor, and
    its type-specific entries are its row of eq_data_tail. The constraint data holds:
    [0:3]   the anchor, in the frame of link2
    [3:6]   the anchor, in the frame of link1
    [6:10]  the orientation of link2 relative to link1
    [10:18] the type-specific entries (see func_equality_link_rows and func_screw_frame)
    Every selected env has an equality slot left (see ConstraintSolver.add_dynamic_constraint).
    """
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        i_eq = rigid_info.n_equalities[None] + dyn_info.equalities.n_dynamic_constraints[i_b]
        anchor = gu.qd_transform_by_trans_quat(
            anchor_pos[i_b_],
            dyn_state.links.pos[i_l_anchor, i_b],
            dyn_state.links.quat[i_l_anchor, i_b],
        )
        anchor1_pos = gu.qd_inv_transform_by_trans_quat(
            anchor, dyn_state.links.pos[i_l1, i_b], dyn_state.links.quat[i_l1, i_b]
        )
        anchor2_pos = gu.qd_inv_transform_by_trans_quat(
            anchor, dyn_state.links.pos[i_l2, i_b], dyn_state.links.quat[i_l2, i_b]
        )
        relpose = gu.qd_quat_mul(gu.qd_inv_quat(dyn_state.links.quat[i_l1, i_b]), dyn_state.links.quat[i_l2, i_b])

        dyn_info.equalities.eq_type[i_eq, i_b] = eq_type
        dyn_info.equalities.eq_obj1id[i_eq, i_b] = i_l1
        dyn_info.equalities.eq_obj2id[i_eq, i_b] = i_l2
        eq_data = qd.Vector.zero(gs.qd_float, 18)
        eq_data[:3] = anchor2_pos
        eq_data[3:6] = anchor1_pos
        eq_data[6:10] = relpose
        eq_data[10:] = eq_data_tail[i_b_]
        dyn_info.equalities.eq_data[i_eq, i_b] = eq_data

        dyn_info.equalities.sol_params[i_eq, i_b] = qd.Vector(
            [2 * rigid_info.substep_dt[None], 1.0, 0.9, 0.95, 0.001, 0.5, 2.0]
        )

        dyn_info.equalities.n_dynamic_constraints[i_b] = dyn_info.equalities.n_dynamic_constraints[i_b] + 1


@qd.kernel(fastcache=True)
def kernel_delete_dynamic_constraint(
    i_l1: int,
    i_l2: int,
    envs_idx: qd.types.ndarray(),
    eq_type: int,
    dyn_state: DynState,
    island_state: IslandState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        i_eq_start = rigid_info.n_equalities[None]
        for i_eq in range(i_eq_start, i_eq_start + dyn_info.equalities.n_dynamic_constraints[i_b]):
            i_l1_eq = dyn_info.equalities.eq_obj1id[i_eq, i_b]
            i_l2_eq = dyn_info.equalities.eq_obj2id[i_eq, i_b]
            if dyn_info.equalities.eq_type[i_eq, i_b] == eq_type and (
                (i_l1_eq == i_l1 and i_l2_eq == i_l2) or (i_l1_eq == i_l2 and i_l2_eq == i_l1)
            ):
                # Nothing else wakes a link held asleep by the deleted constraint (see the hibernation pass of
                # func_build_islands_per_env)
                if qd.static(rigid_config.use_hibernation):
                    for i_side in range(2):
                        i_l = i_l1_eq
                        if i_side == 1:
                            i_l = i_l2_eq
                        func_wake_up_island(i_l, i_b, dyn_state, island_state, dyn_info, rigid_info, rigid_config)
                i_eq_last = i_eq_start + dyn_info.equalities.n_dynamic_constraints[i_b] - 1
                if i_eq < i_eq_last:
                    # Swap-remove must move the whole constraint record, not just its type,
                    # otherwise the surviving slot keeps the deleted constraint's links/data.
                    dyn_info.equalities.eq_type[i_eq, i_b] = dyn_info.equalities.eq_type[i_eq_last, i_b]
                    dyn_info.equalities.eq_obj1id[i_eq, i_b] = dyn_info.equalities.eq_obj1id[i_eq_last, i_b]
                    dyn_info.equalities.eq_obj2id[i_eq, i_b] = dyn_info.equalities.eq_obj2id[i_eq_last, i_b]
                    dyn_info.equalities.eq_data[i_eq, i_b] = dyn_info.equalities.eq_data[i_eq_last, i_b]
                    dyn_info.equalities.sol_params[i_eq, i_b] = dyn_info.equalities.sol_params[i_eq_last, i_b]
                dyn_info.equalities.n_dynamic_constraints[i_b] = dyn_info.equalities.n_dynamic_constraints[i_b] - 1


# =====================================================================================================================
# ================================================= Solving Iteration =================================================
# =====================================================================================================================

# ====================================== Hessian Matrix & Cholesky Factorization ======================================


@qd.func
def func_compute_envelope_per_island(
    i_b: int,
    i_island: int,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Compute the skyline envelope of the Hessian block of one island, once per step for every Newton iteration.

    The envelope of a local row of H = M + J.T @ D @ J is the smallest island-local column that can be structurally
    nonzero in it. A constraint couples every dof of its support, and the mass matrix couples a dof with its ancestors
    and the dofs of its link (mass_parent_mask). The local order is that of dofs_idx, which keeps the dofs of each tree
    contiguous, ascending or in leaves-to-root sequence on the CPU skyline path (see dofs_postorder_idx in
    rigid/data.py), whatever the order of the trees (see func_reorder_island_dofs_per_env).
    """
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n_dofs = constraint_state.nt_H.shape[1]
    i_d_start = island_state.dof_slices.start[i_island, i_b]
    i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
    n_rows = constraint_state.island.row_slices.n_items[i_island, i_b]

    for i_d_ in range(n_dofs):
        constraint_state.island.dofs_envelope_col_start[i_d_start + i_d_, i_b] = i_d_

    # Row coupling: a row's smallest local dof bounds the envelope of every other dof of its support, read from
    # jac_dofs_idx through dofs_slot_idx in O(support) rather than over the whole island.
    for i_row_ in range(n_rows):
        i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
        i_d_min_ = n_dofs
        for i_d_row_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
            i_d = constraint_state.jac_dofs_idx[i_row, i_d_row_, i_b]
            i_d_ = island_state.dofs_slot_idx[i_d, i_b]
            if i_d_ < i_d_min_:
                i_d_min_ = i_d_
        for i_d_row_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
            i_d = constraint_state.jac_dofs_idx[i_row, i_d_row_, i_b]
            i_d_ = island_state.dofs_slot_idx[i_d, i_b]
            if i_d_min_ < constraint_state.island.dofs_envelope_col_start[i_d_start + i_d_, i_b]:
                constraint_state.island.dofs_envelope_col_start[i_d_start + i_d_, i_b] = i_d_min_

    # Mass coupling: the earliest dof the mass matrix couples to each dof in the active tree ordering is a property of
    # the kinematic tree (dofs_mass_envelope_start), and it lies in the same island, so its local position bounds the
    # envelope directly.
    for i_d_ in range(n_dofs):
        i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
        j_d = rigid_info.dofs_mass_envelope_start[i_d]
        j_d_ = island_state.dofs_slot_idx[j_d, i_b]
        if j_d_ < constraint_state.island.dofs_envelope_col_start[i_d_start + i_d_, i_b]:
            constraint_state.island.dofs_envelope_col_start[i_d_start + i_d_, i_b] = j_d_

    # Transpose the envelope into per-column heights: dofs_envelope_row_last holds the last row whose envelope reaches
    # column i_d_. The column-oriented sweeps (rank-1 update, direct factor, backward substitution) iterate the rows
    # after i_d_ up to it instead of testing every row below i_d_ against its envelope. O(sum_span), like the envelope.
    for i_d_ in range(n_dofs):
        constraint_state.island.dofs_envelope_row_last[i_d_start + i_d_, i_b] = i_d_
    for i_d_ in range(n_dofs):
        j_d_start = constraint_state.island.dofs_envelope_col_start[i_d_start + i_d_, i_b]
        for j_d_ in range(j_d_start, i_d_):
            if i_d_ > constraint_state.island.dofs_envelope_row_last[i_d_start + j_d_, i_b]:
                constraint_state.island.dofs_envelope_row_last[i_d_start + j_d_, i_b] = i_d_


@qd.func
def _func_cone_slip_metric(rows_jaref, T: float, tangent, cone: qd.template()):
    """Bound the joint change of pressure and slip angle in the quadratic model of sliding contact.

    In friction-scaled coordinates write x for the normal residual, y for the tangent, T = |y|, gamma = -x/T and u =
    y/T. With d = dx + gamma u.dy and b the component of dy perpendicular to u, add normal_sq d^2 + (a_sq - 1 - gamma)
    |b|^2 to the exact curvature. At the polar boundary this gives the sticking Hessian. Return delta = a_sq - slope^2
    normal_sq directly so the square root needs no subtraction of nearly equal terms.

    Without a preceding step use the global diagonal bound with least trace. Otherwise model the next change in mu^2
    gamma and slip direction over the range of the last step. The line search still evaluates the original objective,
    including trials outside this range.
    """
    CONE_DIM = qd.static(rows_jaref.n)
    gamma = -rows_jaref[0] / T
    mu_sq = cone.mu**2
    ratio = mu_sq * gamma
    # Of the global bounds, take the one with least trace in the scaled contact coordinates
    slope = qd.max(gamma, 1.0 / qd.max(mu_sq, qd.sqrt(CONE_DIM - 1.0)))
    a_sq = 1.0 + slope
    normal_sq = 1.0 / slope
    delta = gs.qd_float(1.0)
    dy = cone.friction[1:CONE_DIM] * cone.step[1:CONE_DIM]
    dx = cone.step[0]
    y_prev = cone.friction[1:CONE_DIM] * (rows_jaref[1:CONE_DIM] - cone.step[1:CONE_DIM])
    S = y_prev.norm()
    if (qd.abs(dx) > 0.0 or dy.norm_sqr() > 0.0) and S > 0.0 and ratio < 1.0:
        # The norm remainder |y + dy| - T - u.dy is bounded by kappa |b| over the observed chord, where kappa = across /
        # along. Split the product with d by Young's inequality, minimizing the trace added to the normal and tangent
        # blocks.
        along = (y_prev + S * tangent).norm()
        across = qd.sqrt(S / T) * dy.norm()
        tilt = qd.sqrt((CONE_DIM - 2.0) / (1.0 + gamma**2)) * across
        if gamma * tilt < along:
            share = tilt / along
            angle = gamma * share
            # The positive part of the change past the polar boundary (ratio = 1) is at most fraction times the full
            # change over this interval.
            width = qd.max(ratio * S, qd.abs(mu_sq * (rows_jaref[0] - dx) + ratio * S))
            fraction = gs.qd_float(0.0)
            if width > (1.0 - ratio) * S:
                fraction = 1.0 - (1.0 - ratio) * S / width
            eta = ratio * fraction**2
            normal_sq = mu_sq * fraction**2 + (1.0 - eta) * share
            extra = (1.0 - eta) * (1.0 - angle) * share * (1.0 + gamma**2) / (CONE_DIM - 2.0)
            slope = gamma
            a_sq = 1.0 + gamma + extra
            delta = 1.0 + gamma * (1.0 - eta) * (1.0 - angle) + extra
    return a_sq, normal_sq, slope, delta


@qd.func
def _func_tree_row_sqrt(
    i_row: int,
    i_b: int,
    nef: int,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    row_stride: int,
    max_rows: qd.template(),
):
    """Return the number of contributing rows, whether the block has curvature and its square-root factor.

    Each block contributes J^T W^T W J. A saturated frictionloss row exerts force but contributes no curvature.
    The edges of a friction pyramid share a support. Their diagonal weights vanish independently on inactive rows.

    At a sliding convex contact the cost is D_n (T - x)^2 / (2 (1 + mu^2)), with normal residual x and norm T of the
    friction-scaled tangent. Factor the outer product of the gap Jacobian and the tangential curvature separately. See
    _func_cone_slip_metric for the bound used under compression. MuJoCo compatibility keeps the exact Hessian. Neither
    model changes the force or the cost.
    """
    n_rows = 0
    has_curvature = False
    W = qd.Matrix.zero(gs.qd_float, max_rows, max_rows)
    is_diagonal = True
    if qd.static(rigid_config.enable_elliptic_friction):
        is_diagonal = row_stride == 1
    if is_diagonal:
        if i_row < nef:
            n_rows = 1
        for j in qd.static(range(1 if rigid_config.enable_elliptic_friction else max_rows)):
            if j < row_stride:
                if constraint_state.is_active[i_row + j, i_b]:
                    n_rows = row_stride
                    has_curvature = True
                    W[j, j] = qd.sqrt(constraint_state.efc_D[i_row + j, i_b])
    elif qd.static(rigid_config.enable_elliptic_friction):
        CONE_DIM = qd.static(rigid_config.rows_per_contact)
        cone = _func_cone_head_load(i_row, i_b, constraint_state, rigid_config)
        zone, _, T = _func_cone_zone(cone.jaref, cone, rigid_config)
        if zone != 0:
            n_rows = CONE_DIM
            has_curvature = True
            if qd.static(rigid_config.enable_signorini_contact):
                _rows_force, _cost, cone_H = _func_disc_middle(cone.jaref, cone, rigid_config)
                for i in qd.static(range(CONE_DIM)):
                    W[i, i] = qd.sqrt(cone_H[qd.static(_tri_idx(i, i, CONE_DIM))])
            else:
                if zone == 1:
                    for i in qd.static(range(CONE_DIM)):
                        W[i, i] = qd.sqrt(cone.efc_D[i])
                else:
                    friction = cone.friction[1:CONE_DIM]
                    tangent = friction * cone.jaref[1:CONE_DIM] / T
                    weight_n = qd.sqrt(cone.efc_D[0] / (1.0 + cone.mu**2))
                    # The first row differentiates the gap. In the tangent space the remaining factor has eigenvalue
                    # a perpendicular to the slip u and b along it.
                    W[0, 0] = weight_n
                    W[0, 1:CONE_DIM] = -weight_n * friction * tangent
                    a = qd.sqrt((T - cone.jaref[0]) / T)
                    diff = a
                    if qd.static(not rigid_config.enable_mujoco_compatibility):
                        if cone.jaref[0] < 0.0:
                            a_sq, normal_sq, gamma, delta = _func_cone_slip_metric(cone.jaref, T, tangent, cone)
                            a = qd.sqrt(a_sq)
                            normal_sqrt = qd.sqrt(normal_sq)
                            W[1:CONE_DIM, 0] = weight_n * normal_sqrt * tangent
                            diff = delta / (a + gamma * normal_sqrt)
                    factor = -diff * tangent.outer_product(tangent)
                    for i in qd.static(range(CONE_DIM - 1)):
                        factor[i, i] = factor[i, i] + a
                        W[i + 1, 1:CONE_DIM] = weight_n * friction * factor[i, :]
    return n_rows, has_curvature, W


@qd.func
def _func_append_tree_block(
    i_row: int,
    i_b: int,
    i_side_free: int,
    links_dof_idx: qd.types.vector(2, dtype=qd.i32),
    weight: qd.template(),
    W: qd.template(),
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    n_rows_block: int,
    has_curvature: bool,
):
    """Add the forces and diagonal blocks of one constraint to the tree factors.

    On each side the other link stands still. A joint-only row acts directly on the joint diagonal. W has one column per
    row of the block, padded to the largest block in the scene.
    """
    CONE_DIM = qd.static(W.n)
    if links_dof_idx[0] >= 0 or links_dof_idx[1] >= 0:
        for i_side in range(2):
            i_d = links_dof_idx[i_side]
            if i_d >= 0:
                forces = qd.Matrix.zero(gs.qd_float, CONE_DIM, 6)
                link_force = rigid_info.dofs_link_force[i_d, i_b]
                for j in qd.static(range(CONE_DIM)):
                    if j < n_rows_block:
                        forces[j, :] = constraint_state.rows_force[i_row + j, i_side, i_b]
                        link_force = link_force - constraint_state.efc_force[i_row + j, i_b] * forces[j, :]
                rigid_info.dofs_link_force[i_d, i_b] = link_force
                if has_curvature:
                    block = W @ forces
                    if i_side == i_side_free:
                        for j in qd.static(range(CONE_DIM)):
                            block[j, :] = weight[j] * block[j, :]
                    tri_sqrt = func_load_inertia_sqrt(i_d, i_b, rigid_info.dofs_aba_inertia_sqrt)
                    tri_sqrt = gu.qd_append_rows_to_triangular(tri_sqrt, block)
                    func_store_inertia_sqrt(i_d, i_b, tri_sqrt, rigid_info.dofs_aba_inertia_sqrt)
    else:
        efc_D = constraint_state.efc_D[i_row, i_b] if has_curvature else 0.0
        n_dofs_row = constraint_state.jac_n_dofs[i_row, i_b]
        for i_d_ in range(n_dofs_row):
            i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
            jac = constraint_state.jac[i_row, i_d, i_b]
            constraint_state.grad[i_d, i_b] = (
                constraint_state.grad[i_d, i_b] - jac * constraint_state.efc_force[i_row, i_b]
            )
            rigid_info.dofs_aba_pivot[i_d, i_b] = rigid_info.dofs_aba_pivot[i_d, i_b] + efc_D * jac**2


@qd.func
def _func_apply_tree_block(
    i_row: int,
    i_b: int,
    i_side_long: int,
    links_dof_idx: qd.types.vector(2, dtype=qd.i32),
    W: qd.template(),
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    n_rows_block: int,
    is_condensed: bool,
    is_on_long: bool,
    is_cross_only: bool,
) -> float:
    """Apply one block of the Hessian to the search direction and return its energy.

    An off-diagonal product reads the motion on one side and subtracts the reaction on the other. The full product
    measures relative motion and sends forces only to the dofs still in the iterative solve.
    """
    CONE_DIM = qd.static(W.n)
    curvature = gs.qd_float(0.0)
    rows_jv = qd.Vector.zero(gs.qd_float, CONE_DIM)
    if not is_cross_only and links_dof_idx[0] < 0 and links_dof_idx[1] < 0:
        for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
            i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
            rows_jv[0] = rows_jv[0] + constraint_state.jac[i_row, i_d, i_b] * constraint_state.search[i_d, i_b]
    first_linear_acc = qd.Vector.zero(gs.qd_float, 3)
    for i_side in qd.static(range(2)):
        i_d = links_dof_idx[i_side]
        if i_d >= 0 and (not is_cross_only or is_on_long == (i_side == i_side_long)):
            acc = rigid_info.dofs_link_acc[i_d, i_b]
            # The linear parts of the two wrenches are opposites. Form their relative acceleration before projecting
            # onto the row direction.
            if qd.static(i_side == 0):
                if not is_cross_only and links_dof_idx[1] >= 0:
                    first_linear_acc = acc[0:3]
                    acc[0:3] = qd.Vector.zero(gs.qd_float, 3)
            else:
                acc[0:3] = acc[0:3] - first_linear_acc
            for j in qd.static(range(CONE_DIM)):
                if j < n_rows_block:
                    row_force = constraint_state.rows_force[i_row + j, i_side, i_b]
                    rows_jv[j] = rows_jv[j] + row_force.dot(acc)
    weighted = W @ rows_jv
    block_force = W.transpose() @ weighted
    if is_cross_only:
        block_force = -block_force
    else:
        curvature = weighted.norm_sqr()
        if links_dof_idx[0] < 0 and links_dof_idx[1] < 0:
            for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                constraint_state.mv[i_d, i_b] = (
                    constraint_state.mv[i_d, i_b] + constraint_state.jac[i_row, i_d, i_b] * block_force[0]
                )
    for i_side in qd.static(range(2)):
        i_d = links_dof_idx[i_side]
        if i_d >= 0 and (not is_condensed or is_on_long != (i_side == i_side_long)):
            force = rigid_info.dofs_link_force[i_d, i_b]
            for j in qd.static(range(CONE_DIM)):
                if j < n_rows_block:
                    row_force = constraint_state.rows_force[i_row + j, i_side, i_b]
                    force = force + block_force[j] * row_force
            rigid_info.dofs_link_force[i_d, i_b] = force
    return curvature


@qd.func
def _func_add_translation_modes(
    i_d_start: int,
    i_b: int,
    invweight: float,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    n_dofs: int,
):
    """Correct the first reduced conjugate gradient (CG) direction for a common translation of the supports.

    The small tree's preconditioner P holds each contact fixed on the other side. This overestimates the stiffness when
    both sides move together. Let Z be its response to a translation of all supports, and G = I / invweight + Z^T
    diag(M) Z the mass of these three modes, approximating the other side's mass by the reciprocal mean inverse weight
    of the contacting links. Add Z G^-1 Z^T to P^-1. This positive correction changes the first direction alone, leaving
    both H and the residual test intact.

    With P = L^T D L, the linear part of the articulated force already gives the reduced response to translating the
    contacts and the links. Subtract the link momentum in the reverse sweep to obtain L Z in basis, then solve for Z in
    motion. Accumulate the square root of invweight G as the rows become available. One spatial block bounds the number
    of dofs kept in registers.
    """
    basis = qd.Matrix.zero(gs.qd_float, 6, 3)
    support_metric = qd.Matrix.identity(gs.qd_float, 3)
    moment_r = qd.Vector.zero(gs.qd_float, 3)
    motion = qd.Matrix.zero(gs.qd_float, 6, 3)
    for i_sweep in range(2):
        for i_ in range(n_dofs):
            i = n_dofs - 1 - i_ if i_sweep == 0 else i_
            i_d = i_d_start + i
            i_l = rigid_info.dofs_link_idx[i_d]
            force = rigid_info.dofs_aba_force[i_d, i_b]
            pivot = rigid_info.dofs_aba_pivot[i_d, i_b]
            arm = dyn_state.links.pos[i_l, i_b] - dyn_state.links.root_COM[i_l, i_b]
            torque = force[3:6] + arm.cross(force[:3])
            response = qd.Vector.zero(gs.qd_float, 3)
            if i_sweep == 0:
                mass_vel = dyn_state.links.crb_mass[i_l, i_b] * dyn_state.dofs.cdof_vel[
                    i_d, i_b
                ] - dyn_state.links.crb_pos[i_l, i_b].cross(dyn_state.dofs.cdof_ang[i_d, i_b])
                response = (mass_vel - basis[i, :]) / pivot
            j_d = rigid_info.dofs_parent_idx[i_d]
            for j_ in range(i):
                if j_d < 0:
                    break
                projection = force[:3].dot(dyn_state.dofs.cdof_vel[j_d, i_b]) + torque.dot(
                    dyn_state.dofs.cdof_ang[j_d, i_b]
                )
                j = j_d - i_d_start
                if i_sweep == 0:
                    basis[j, :] = basis[j, :] + projection * response
                else:
                    response = response + projection * motion[j, :]
                j_d = rigid_info.dofs_parent_idx[j_d]
            if i_sweep == 0:
                direction = force[:3] / pivot - response
                basis[i, :] = direction
                moment_r = moment_r + (pivot * constraint_state.cg_grad_prev[i_d, i_b]) * direction
            else:
                row_z = basis[i, :] - response / pivot
                motion[i, :] = row_z
                scaling = qd.sqrt(invweight * rigid_info.mass_mat[i_d, i_d, i_b])
                support_metric = gu.qd_append_rows_to_triangular(support_metric, qd.Matrix.rows([scaling * row_z]))
    y = moment_r * invweight
    for k in qd.static(range(3)):
        for j in qd.static(range(k)):
            y[k] = y[k] - support_metric[j, k] * y[j]
        y[k] = y[k] / support_metric[k, k]
    for k_ in qd.static(range(3)):
        k = qd.static(2 - k_)
        for j in qd.static(range(k + 1, 3)):
            y[k] = y[k] - support_metric[k, j] * y[j]
        y[k] = y[k] / support_metric[k, k]
    for i_d_ in range(n_dofs):
        i_d = i_d_start + i_d_
        constraint_state.cg_Mgrad_prev[i_d, i_b] = basis[i_d_, :].dot(y)
    return y.dot(moment_r)


@qd.func
def _func_tree_coupling_rows(
    i_b: int,
    i_row_start: int,
    i_lane: int,
    i_warp: int,
    sh: qd.template(),
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    n_rows: int,
    n_dofs: int,
    panel_words: qd.template(),
):
    """Count active rows between moving links, recording their indices on the cooperative pass.

    A row expressed on several joints has no pair of link wrenches. Leave the entire island to conjugate gradient in
    that case or when the rows do not fit. Both passes read the same active set and need no per-island workspace.
    """
    MAX_DOFS = qd.static(rigid_config.tree_projection_dofs)
    MAX_COUPLED = qd.static(MAX_DOFS // 2)
    N_LANES = qd.static(32 if isinstance(sh, qd.Struct) else 1)
    n_coupled = 0
    is_supported = True
    for i_chunk_ in range((n_rows + N_LANES - 1) // N_LANES):
        i_row_ = i_chunk_ * N_LANES + i_lane
        i_row = -1
        is_coupled = False
        if i_row_ < n_rows:
            i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
            if constraint_state.is_active[i_row, i_b]:
                links_dof_idx = constraint_state.rows_dof_idx[i_row, i_b]
                is_coupled = qd.min(links_dof_idx[0], links_dof_idx[1]) >= 0
                if qd.max(links_dof_idx[0], links_dof_idx[1]) < 0 and constraint_state.jac_n_dofs[i_row, i_b] > 1:
                    is_supported = False
        if qd.static(N_LANES == 1):
            if is_coupled:
                n_coupled = n_coupled + 1
        else:
            mask = su.qd_block_ballot(is_coupled)
            i_rank, n_chunk = su.qd_block_mask_rank(mask)
            if is_coupled and n_coupled + i_rank < MAX_COUPLED:
                sh.rows_idx[i_warp, n_coupled + i_rank] = i_row
            n_coupled = n_coupled + n_chunk
    if qd.static(N_LANES > 1):
        is_supported = su.qd_block_all(is_supported)

    width = -(-n_dofs // 32) * 32
    is_supported = is_supported and n_coupled <= MAX_COUPLED
    if qd.static((MAX_COUPLED + 1) * (MAX_DOFS + 1) > panel_words):
        # Only ancestors of the moving links occur in the reduced rows. If the panel overflows, pack those dofs
        # first. Once a path meets a marked dof its remaining ancestors are already marked too.
        if is_supported and (n_coupled + 1) * (width + 1) > panel_words:
            used = qd.Vector.zero(qd.u32, MAX_DOFS // 32)
            n_used = 0
            for i_row_ in range(n_rows):
                i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
                links_dof_idx = constraint_state.rows_dof_idx[i_row, i_b]
                if constraint_state.is_active[i_row, i_b] and qd.min(links_dof_idx[0], links_dof_idx[1]) >= 0:
                    for i_side in range(2):
                        i_d = links_dof_idx[i_side]
                        for _ in range(n_dofs):
                            if i_d < 0:
                                break
                            i_slot = island_state.dofs_slot_idx[i_d, i_b]
                            i_word = i_slot // 32
                            mask = qd.u32(1) << qd.u32(i_slot % 32)
                            if (used[i_word] & mask) != 0:
                                break
                            used[i_word] = used[i_word] | mask
                            n_used = n_used + 1
                            i_d = rigid_info.dofs_parent_idx[i_d]
            width = -(-n_used // 32) * 32
            is_supported = (n_coupled + 1) * (width + 1) <= panel_words
            if qd.static(N_LANES > 1):
                n_before = 0
                for i_word in range(MAX_DOFS // 32):
                    is_used = (used[i_word] & (qd.u32(1) << qd.u32(i_lane))) != 0
                    i_rank, n_word = su.qd_block_mask_rank(used[i_word])
                    sh.dofs_idx[i_warp, i_word * 32 + i_lane] = n_before + i_rank if is_used else -1
                    n_before = n_before + n_word
    return n_coupled if is_supported else -1, width


@qd.func
def _func_project_tree_rows(
    i_island: int,
    i_b: int,
    i_lane: int,
    i_warp: int,
    i_base: int,
    sh: qd.template(),
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    n_rows: int,
    width: int,
):
    """Apply the remaining contact curvature to a factored Newton system with a Householder projection.

    Let P = L^T D L be the tree factor without the coupled rows U. The Hessian is P + U^T U. In coordinates scaled by
    sqrt(D) L the system becomes (I + Z Z^T) x = b, with Z = D^-1/2 L^-T U^T and b = D^-1/2 L^-T grad. The tree sweep
    left D^-1/2 b in cg_grad_prev. One lane applies the same reduction to each row of U, walking only its ancestors.

    Project the vector [0, b] onto the orthogonal complement of the columns of I stacked above Z. Its lower part is
    x. Orthogonal reflections avoid both normal equations and a subtraction of nearly equal inverse products.
    """
    N_LANES = qd.static(32)
    N_TILES = qd.static(rigid_config.tree_projection_dofs // N_LANES)
    stride = width + 1
    i_d_start = island_state.dof_slices.start[i_island, i_b]
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    for i_chunk_ in range(((n_rows + 1) * stride + N_LANES - 1) // N_LANES):
        i_entry = i_chunk_ * N_LANES + i_lane
        if i_entry < (n_rows + 1) * stride:
            sh.Z[i_base + i_entry] = 0.0
    su.qd_warp_sync(rigid_config.backend)
    for i_chunk_ in range((n_dofs + N_LANES - 1) // N_LANES):
        i_d_ = i_chunk_ * N_LANES + i_lane
        if i_d_ < n_dofs:
            i_slot = i_d_
            if width < n_dofs:
                i_slot = sh.dofs_idx[i_warp, i_d_]
            if i_slot >= 0:
                i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
                pivot = rigid_info.dofs_aba_pivot[i_d, i_b]
                sh.Z[i_base + n_rows * stride + i_slot] = qd.sqrt(pivot) * constraint_state.cg_grad_prev[i_d, i_b]

    for i_chunk_ in range((n_rows + N_LANES - 1) // N_LANES):
        i_row_ = i_chunk_ * N_LANES + i_lane
        if i_row_ < n_rows:
            i_row = sh.rows_idx[i_warp, i_row_]
            links_dof_idx = constraint_state.rows_dof_idx[i_row, i_b]
            i_d_a, i_d_b = links_dof_idx[0], links_dof_idx[1]
            weight = qd.sqrt(constraint_state.efc_D[i_row, i_b])
            force_a = weight * constraint_state.rows_force[i_row, 0, i_b]
            force_b = weight * constraint_state.rows_force[i_row, 1, i_b]
            for _ in range(n_dofs):
                # Visit each dof once, summing the two reactions where the ancestor paths meet
                i_d = qd.max(i_d_a, i_d_b)
                if i_d < 0:
                    break
                force = force_a
                if i_d_b > i_d_a:
                    force = force_b
                elif i_d_b == i_d_a:
                    force = force_a + force_b
                    i_d_b = -1
                dof_ang, dof_vel = func_dof_motion(i_d, i_b, dyn_state, rigid_info)
                joint_force = dof_vel.dot(force[:3]) + dof_ang.dot(force[3:6])
                pivot = rigid_info.dofs_aba_pivot[i_d, i_b]
                i_slot = island_state.dofs_slot_idx[i_d, i_b]
                if width < n_dofs:
                    i_slot = sh.dofs_idx[i_warp, i_slot]
                sh.Z[i_base + i_row_ * stride + i_slot] = joint_force * qd.rsqrt(pivot)
                force = force - rigid_info.dofs_aba_force[i_d, i_b] * (joint_force / pivot)
                i_d_parent = rigid_info.dofs_parent_idx[i_d]
                if i_d_parent >= 0:
                    offset = func_parent_offset(i_d, i_d_parent, i_b, dyn_state, rigid_info)
                    force[3:6] = force[3:6] + offset.cross(force[:3])
                if i_d == i_d_a:
                    i_d_a, force_a = i_d_parent, force
                else:
                    i_d_b, force_b = i_d_parent, force
    su.qd_warp_sync(rigid_config.backend)

    # Each reflector acts on a unit diagonal and the remaining column z below it. The unprocessed columns and the
    # right-hand side have a zero at that diagonal. Apply the reflectors, drop the upper part of the transformed
    # right-hand side, then apply them in reverse. Both passes therefore need only the lower block of each reflector.
    for i_pass in range(2 * n_rows):
        is_forward = i_pass < n_rows
        i_row_ = i_pass if is_forward else 2 * n_rows - 1 - i_pass
        z = qd.Vector.zero(gs.qd_float, N_TILES)
        for j in qd.static(range(N_TILES)):
            if j * N_LANES < width:
                z[j] = sh.Z[i_base + i_row_ * stride + j * N_LANES + i_lane]
        scale = gs.qd_float(0.0)
        if is_forward:
            norm_sq = 1.0 + su.qd_block_sum(z.norm_sqr())
            scale = 1.0 / (norm_sq + qd.sqrt(norm_sq))
            if i_lane == 0:
                sh.scale[i_warp, i_row_] = scale
        else:
            scale = sh.scale[i_warp, i_row_]
        j_row_start = i_row_ + 1 if is_forward else n_rows
        for j_row_ in range(j_row_start, n_rows + 1):
            v = qd.Vector.zero(gs.qd_float, N_TILES)
            for j in qd.static(range(N_TILES)):
                if j * N_LANES < width:
                    v[j] = sh.Z[i_base + j_row_ * stride + j * N_LANES + i_lane]
            v = v - z * (scale * su.qd_block_sum(z.dot(v)))
            for j in qd.static(range(N_TILES)):
                if j * N_LANES < width:
                    sh.Z[i_base + j_row_ * stride + j * N_LANES + i_lane] = v[j]
        su.qd_warp_sync(rigid_config.backend)

    for i_chunk_ in range((n_dofs + N_LANES - 1) // N_LANES):
        i_d_ = i_chunk_ * N_LANES + i_lane
        if i_d_ < n_dofs:
            i_slot = i_d_
            if width < n_dofs:
                i_slot = sh.dofs_idx[i_warp, i_d_]
            if i_slot >= 0:
                i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
                pivot = rigid_info.dofs_aba_pivot[i_d, i_b]
                constraint_state.cg_grad_prev[i_d, i_b] = sh.Z[i_base + n_rows * stride + i_slot] * qd.rsqrt(pivot)
    su.qd_warp_sync(rigid_config.backend)

    # The trees are independent again
    i_t_start = island_state.tree_slices.start[i_island, i_b]
    n_trees = island_state.tree_slices.n_items[i_island, i_b]
    for i_chunk_ in range((n_trees + N_LANES - 1) // N_LANES):
        i_t_ = i_chunk_ * N_LANES + i_lane
        if i_t_ < n_trees:
            i_t = island_state.trees_idx[i_t_start + i_t_, i_b]
            func_expand_tree(
                i_t,
                i_b,
                constraint_state.cg_grad_prev,
                constraint_state.Mgrad,
                dyn_state,
                constraint_state=None,
                dyn_info=None,
                rigid_info=rigid_info,
                rigid_config=None,
            )


@qd.func
def func_solve_island_trees(
    i_island: int,
    i_b: int,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    panel_words: qd.template() = 0,
):
    """Compute one island's Newton direction, factoring the system along its kinematic trees.

    Solve H @ Mgrad = grad for the search direction. The curvature H includes tangent upper bounds of the friction terms
    (see _func_tree_row_sqrt and _func_disc_middle).

    Without the coupling of the links that a row acts on, this Hessian has the structure of the mass matrix, so the
    articulated-body algorithm (ABA) factors it as well. This factor solves the system by itself where no active row
    couples anything. A small set of coupled rows can be restored by a direct projection (see _func_project_tree_rows).
    Otherwise the factor preconditions conjugate gradient on H, which stops when the preconditioned residual norm falls
    to pcg_tolerance times its initial value or after n_dofs iterations.
    """
    # Factor the four edges of a friction pyramid together. With extra friction axes, keep the scalar updates to
    # bound the size of the register block by that of the largest elliptic cone.
    is_grouped = qd.static(rigid_config.use_link_contact_rows and rigid_config.rows_per_contact == 4)
    MAX_ROWS = qd.static(rigid_config.rows_per_contact if rigid_config.enable_elliptic_friction or is_grouped else 1)
    is_scaled = qd.static(not rigid_config.enable_signorini_contact and not rigid_config.enable_mujoco_compatibility)
    i_t_start = island_state.tree_slices.start[i_island, i_b]
    n_trees = island_state.tree_slices.n_items[i_island, i_b]
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    nef = constraint_state.n_rows_equality[i_b] + constraint_state.n_rows_frictionloss[i_b]
    ncone = nef + constraint_state.n_rows_cone[i_b]
    i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
    n_rows = constraint_state.island.row_slices.n_items[i_island, i_b]
    i_row_end = i_row_start + n_rows
    i_row_range_start = func_list_range_start(constraint_state.island.rows_idx, i_row_start, i_row_end, i_b)

    # Try eliminating the largest tree from the iterative solve. A chain can also fold the physical gradient during
    # elimination, as a second force carried in registers along consecutive edges.
    i_t_long = -1
    i_d_long_start = -1
    i_d_long_end = -1
    for i_t_ in range(n_trees):
        i_t = island_state.trees_idx[i_t_start + i_t_, i_b]
        n_dofs_tree = rigid_info.trees_n_dofs[i_t]
        if n_dofs_tree > i_d_long_end - i_d_long_start:
            i_t_long = i_t
            i_d_long_start = rigid_info.trees_dof_start[i_t]
            i_d_long_end = i_d_long_start + n_dofs_tree
    i_t_chain = i_t_long
    i_d_explicit_start = i_d_long_end
    i_d_explicit_end = i_d_long_start
    if i_t_long >= 0:
        for i_d in range(i_d_long_start + 1, i_d_long_end):
            # A nonconsecutive child writes its articulated contribution into the parent factor
            i_d_parent = rigid_info.dofs_parent_idx[i_d]
            if i_d_parent != i_d - 1:
                i_t_chain = -1
                i_d_explicit_start = qd.min(i_d_explicit_start, i_d_parent)
                i_d_explicit_end = qd.max(i_d_explicit_end, i_d + 1)

    max_ratio = gs.qd_float(1.0)
    rz_first = gs.qd_float(0.0)
    i_row_cross_start = n_rows
    i_row_cross_end = 0
    is_coupled = False
    has_joint_rows = False
    i_pass_start = -1
    if n_trees == 1:
        i_t_long = -1
    elif qd.static(is_scaled):
        # The reduced preconditioner scales cross-tree rows during assembly. Check first whether an active row prevents
        # exact elimination of the largest tree, even if it comes after the rows that would be scaled.
        i_pass_start = -2
    is_projected = False
    if qd.static(panel_words > 0):
        MAX_DOFS = qd.static(rigid_config.tree_projection_dofs)
        if n_dofs <= MAX_DOFS:
            n_coupled, _width = _func_tree_coupling_rows(
                i_b,
                i_row_start,
                i_lane=0,
                i_warp=0,
                sh=None,
                island_state=island_state,
                constraint_state=constraint_state,
                rigid_info=rigid_info,
                rigid_config=rigid_config,
                n_rows=n_rows,
                n_dofs=n_dofs,
                panel_words=panel_words,
            )
            if n_coupled >= 0:
                i_t_long = -1
                i_pass_start = -1
                is_projected = n_coupled > 0
    i_d_cut = i_d_long_end
    acc_cut = qd.Vector.zero(gs.qd_float, 6)
    rz_init = gs.qd_float(0.0)

    # Let A be the block of the largest tree, B the rest, and C the coupling from B to A. Eliminate A once for its
    # gradient and pass the reaction to B. Each subsequent direction p on B lifts to (-A^-1 C p, p). Its full energy
    # equals p^T (B - C^T A^-1 C) p. Evaluate it as a sum of squares since the two terms can nearly cancel. The residual
    # on A vanishes, but the relative tolerance still uses the norm of the original gradient on both blocks.
    relative_tol_sq = rigid_info.pcg_tolerance[None] ** 2
    is_condensed = False
    is_recomputing = False
    is_refining = False
    step_norm = gs.qd_float(0.0)
    drift = gs.qd_float(0.0)
    n_iters = 0
    n_dofs_solve = n_dofs
    rz_prev = gs.qd_float(0.0)
    p_dot_Hp = gs.qd_float(0.0)
    alpha = gs.qd_float(0.0)
    # A reduced tree fitting one spatial block can keep the three translation modes in registers
    is_compact = False
    if qd.static(rigid_config.use_convex_tree_cone):
        is_compact = n_trees == 2 and n_dofs - (i_d_long_end - i_d_long_start) <= 6
    i_d_small_start = -1
    support_w = gs.qd_float(0.0)
    n_supports = 0
    # Pass -1 assembles the factors. Subsequent passes apply them, alternating the two blocks of a reduced solve or
    # visiting all trees together for a full solve.
    for i_pass in range(i_pass_start, 2 * n_dofs + 2):
        if not is_condensed and n_iters >= n_dofs:
            break
        is_on_long = is_condensed and i_pass % 2 == 0
        is_initial = is_condensed and i_pass == 0
        is_lift = is_on_long and not is_initial
        if i_pass >= 0:
            sweep = qd.Struct(
                i_d_explicit_start=i_d_explicit_start,
                i_d_explicit_end=i_d_explicit_end,
                i_d_cut=i_d_cut,
                alpha=alpha,
                beta=gs.qd_float(0.0),
                is_condensed=is_condensed,
                is_recomputing=is_recomputing,
                is_expanding_solution=False,
                acc_error=qd.Vector.zero(gs.qd_float, 6),
                p_dot_p=gs.qd_float(0.0),
                r_dot_p=gs.qd_float(0.0),
                is_coupled=is_coupled and not is_initial,
                is_on_long=is_on_long,
                has_direction=n_iters > 0 and not is_recomputing,
            )
            is_recomputing = False
            rz = rz_first
            if i_pass > 0:
                rz = gs.qd_float(0.0)
                for i_t_ in range(n_trees):
                    i_t = island_state.trees_idx[i_t_start + i_t_, i_b]
                    if not is_condensed or is_on_long == (i_t == i_t_long):
                        rz = rz + func_reduce_tree(
                            i_t,
                            i_b,
                            constraint_state.grad,
                            constraint_state.cg_grad_prev,
                            dyn_state,
                            constraint_state,
                            rigid_info,
                            sweep,
                        )
            if not is_on_long:
                r_dot_Hp = gs.qd_float(0.0)
                if sweep.has_direction and is_condensed:
                    # In exact arithmetic a line minimization leaves r orthogonal to p. A stiff contact can spoil this
                    # identity in the lift. Project in the pivot metric and use Hestenes-Stiefel to make the next
                    # direction conjugate to p.
                    shift = sweep.r_dot_p / sweep.p_dot_p
                    p_norm = qd.sqrt(sweep.p_dot_p)
                    step_norm = step_norm + alpha * p_norm
                    drift = drift + qd.abs(shift) * p_norm
                    rz = gs.qd_float(0.0)
                    for i_t_ in range(n_trees):
                        i_t = island_state.trees_idx[i_t_start + i_t_, i_b]
                        if i_t != i_t_long:
                            i_d_tree_start = rigid_info.trees_dof_start[i_t]
                            for i_d in range(i_d_tree_start, i_d_tree_start + rigid_info.trees_n_dofs[i_t]):
                                r = (
                                    constraint_state.cg_grad_prev[i_d, i_b]
                                    - shift * constraint_state.cg_Mgrad_prev[i_d, i_b]
                                )
                                constraint_state.cg_grad_prev[i_d, i_b] = r
                                dr = rigid_info.dofs_aba_pivot[i_d, i_b] * r
                                rz = rz + dr * r
                                r_dot_Hp = r_dot_Hp + dr * constraint_state.mv[i_d, i_b]
                if is_coupled and (rz <= relative_tol_sq * rz_init or n_iters >= n_dofs_solve):
                    if is_condensed and i_d_cut < i_d_long_end:
                        # The reverse sweeps of the lifts left the original reduced gradient past the cut intact
                        acc = acc_cut
                        for i_d in range(i_d_cut + 1, i_d_long_end):
                            p = constraint_state.cg_grad_prev[i_d, i_b]
                            x, acc = func_expand_dof(i_d, i_b, p, acc, dyn_state, rigid_info)
                            constraint_state.Mgrad[i_d, i_b] = x
                    # Undo the projections in the stopping test by adding the norms of the removed components. Check the
                    # full residual if the remaining margin squared cannot be resolved at the scale of ||g - H x||^2. In
                    # the original block norm P, H <= 2 P and ||A^-1 C p||_A <= ||p||_P by Cauchy-Schwarz on the
                    # coupling rows. Each lift thus has length at most sqrt(2) ||p||_P. Allow sqrt(max_ratio) for each
                    # change of metric, both for the step lengths and for the Hessian product.
                    motion = qd.sqrt(rz_init) + qd.sqrt(2.0 * max_ratio) * step_norm
                    scale = qd.sqrt(rz_first) + 2.0 * qd.sqrt(max_ratio) * motion
                    margin = qd.sqrt(relative_tol_sq * rz_init) - qd.sqrt(rz) - drift
                    defect = scale * qd.sqrt(rigid_info.EPS[None])
                    is_verification_needed = is_condensed and (margin <= defect or n_iters >= n_dofs_solve)
                    # Verify by applying H to the accumulated solution. If a correction is needed, restart full PCG on
                    # that residual and check each apparent convergence again. All passes share the original iteration
                    # budget.
                    if is_verification_needed or (is_refining and not sweep.is_recomputing):
                        is_refining = True
                        n_dofs_solve = n_dofs
                        is_condensed = False
                        is_recomputing = True
                        sweep.is_expanding_solution = True
                    else:
                        break
                # A restart discards the previous direction. The first condensed direction can instead start from the
                # common translation of both supports.
                if sweep.has_direction and not sweep.is_expanding_solution:
                    sweep.beta = -r_dot_Hp / p_dot_Hp if is_condensed else rz / rz_prev
                if qd.static(rigid_config.use_convex_tree_cone):
                    if is_compact and is_condensed and i_pass == 1 and n_supports > 0:
                        rz = rz + _func_add_translation_modes(
                            i_d_small_start,
                            i_b,
                            invweight=support_w / n_supports,
                            dyn_state=dyn_state,
                            constraint_state=constraint_state,
                            rigid_info=rigid_info,
                            n_dofs=n_dofs_solve,
                        )
                        sweep.beta = 1.0
                        sweep.has_direction = True
                rz_prev = rz
                p_dot_Hp = 0.0
            for i_t_ in range(n_trees):
                i_t = island_state.trees_idx[i_t_start + i_t_, i_b]
                if not is_condensed or is_on_long == (i_t == i_t_long):
                    p_dot_Hp = p_dot_Hp + func_expand_tree(
                        i_t,
                        i_b,
                        constraint_state.cg_grad_prev,
                        constraint_state.Mgrad,
                        dyn_state,
                        constraint_state,
                        dyn_info,
                        rigid_info,
                        rigid_config,
                        sweep,
                    )
            if is_initial and i_d_cut < i_d_long_end:
                acc_cut = rigid_info.dofs_link_acc[i_d_cut, i_b]
            if not is_coupled:
                break

        is_cross_only = is_condensed and not is_lift
        i_row_lo = i_row_cross_start if is_cross_only else 0
        i_row_hi = i_row_cross_end if is_cross_only else n_rows
        # Island lists preserve row order. Every edge of a contact acts on the same pair of links, so the entire
        # block belongs to this island. In link space only contacts leave the dof list empty. A travel limit of a
        # screw has two link forces too, but its explicit Jacobian keeps it separate.
        i_row_next = i_row_lo
        for _ in range(i_row_hi - i_row_lo):
            i_row_ = i_row_next
            if i_row_ >= i_row_hi:
                break
            i_row = func_list_item(constraint_state.island.rows_idx, i_row_, i_row_start, i_row_range_start, i_b)
            row_stride = 1
            if qd.static(rigid_config.enable_elliptic_friction):
                if nef <= i_row and i_row < ncone:
                    row_stride = MAX_ROWS
            elif qd.static(is_grouped):
                if i_row >= nef and constraint_state.jac_n_dofs[i_row, i_b] == 0:
                    row_stride = MAX_ROWS
            i_row_next = i_row_ + row_stride
            links_dof_idx = constraint_state.rows_dof_idx[i_row, i_b]
            is_first_long = i_d_long_start <= links_dof_idx[0] and links_dof_idx[0] < i_d_long_end
            is_second_long = i_d_long_start <= links_dof_idx[1] and links_dof_idx[1] < i_d_long_end
            i_side_long = 0 if is_first_long else (1 if is_second_long else -1)
            is_fixed = qd.min(links_dof_idx[0], links_dof_idx[1]) < 0
            # Only a self-contact in the largest tree or a joint-only coupling can rule out condensation
            is_internal = (is_first_long and is_second_long) or qd.max(links_dof_idx[0], links_dof_idx[1]) < 0
            is_skipped = (i_pass == -2 and not is_internal) or (is_cross_only and (is_fixed or i_side_long < 0))
            if is_lift and is_fixed and i_side_long >= 0:
                # The local factor already includes fixed contacts outside the explicit interval
                i_d = qd.max(links_dof_idx[0], links_dof_idx[1])
                is_skipped = i_d < i_d_explicit_start or i_d >= i_d_explicit_end
            if not is_skipped:
                n_rows_block, has_curvature, W = _func_tree_row_sqrt(
                    i_row, i_b, nef, constraint_state, rigid_config, row_stride, MAX_ROWS
                )
                if i_pass < 0 and has_curvature and func_is_coupled_row(i_row, i_b, links_dof_idx, constraint_state):
                    is_coupled = True
                    if is_internal:
                        i_t_long = -1
                        if i_pass == -2:
                            break
                    elif i_t_long >= 0 and i_side_long >= 0:
                        i_d = links_dof_idx[i_side_long]
                        i_d_explicit_start = qd.min(i_d_explicit_start, i_d)
                        i_d_explicit_end = qd.max(i_d_explicit_end, i_d + 1)
                        i_row_cross_start = qd.min(i_row_cross_start, i_row_)
                        i_row_cross_end = i_row_next
                if i_pass == -1 and n_rows_block > 0:
                    if has_curvature and qd.max(links_dof_idx[0], links_dof_idx[1]) < 0:
                        has_joint_rows = True
                    i_side_free = -1
                    weight = qd.Vector([1.0 for _ in qd.static(range(MAX_ROWS))])
                    if qd.static(is_scaled):
                        is_scaled_row = i_row >= nef
                        if qd.static(rigid_config.enable_elliptic_friction):
                            is_scaled_row = row_stride > 1
                        if i_t_long >= 0 and not is_fixed and i_side_long >= 0 and is_scaled_row and has_curvature:
                            i_side_free = 1 - i_side_long
                            i_d = links_dof_idx[i_side_long]
                            i_l = rigid_info.dofs_link_idx[i_d]
                            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                            # In the preconditioner on B, let the support translate with inverse mass w. Eliminating
                            # that translation gives stiffness D / (1 + w D ||f||^2) for a row of force f. The geometric
                            # mean with the fixed-support stiffness D minimizes the larger multiplicative error. A cone
                            # uses its unit normal for the block, a pyramid the force of each active row.
                            invweight = dyn_info.links.invweight[I_l][0]
                            if qd.static(rigid_config.enable_elliptic_friction):
                                if is_compact:
                                    support_w = support_w + invweight
                                    n_supports = n_supports + 1
                                ratio = qd.sqrt(1.0 + invweight * constraint_state.efc_D[i_row, i_b])
                                weight = weight * qd.rsqrt(ratio)
                                max_ratio = qd.max(max_ratio, ratio)
                            else:
                                for j in qd.static(range(MAX_ROWS)):
                                    if W[j, j] > 0.0:
                                        lin_dir = constraint_state.rows_force[i_row + j, i_side_long, i_b][:3]
                                        invweight_row = invweight * lin_dir.norm_sqr()
                                        ratio = qd.sqrt(1.0 + invweight_row * constraint_state.efc_D[i_row + j, i_b])
                                        weight[j] = qd.rsqrt(ratio)
                                        max_ratio = qd.max(max_ratio, ratio)
                    _func_append_tree_block(
                        i_row,
                        i_b,
                        i_side_free,
                        links_dof_idx,
                        weight,
                        W,
                        constraint_state,
                        rigid_info,
                        n_rows_block,
                        has_curvature=has_curvature and (not is_projected or is_fixed),
                    )
                elif i_pass >= 0 and has_curvature:
                    p_dot_Hp = p_dot_Hp + _func_apply_tree_block(
                        i_row,
                        i_b,
                        i_side_long,
                        links_dof_idx,
                        W,
                        constraint_state,
                        rigid_info,
                        n_rows_block,
                        is_condensed,
                        is_on_long,
                        is_cross_only,
                    )
        if i_pass == -1:
            func_fold_island_force(i_island, i_b, constraint_state.grad, dyn_state, island_state, rigid_info, i_t_chain)

            # With only link loads, the last cross-tree contact and branch bound the dofs needed for the lift.
            # Save the articulated inertia at the next link to account for the whole tail. Its dofs need only one
            # forward sweep after convergence.
            is_condensed = i_t_long >= 0 and i_row_cross_end > 0
            if is_condensed and not has_joint_rows:
                for i_d in range(i_d_explicit_end, i_d_long_end):
                    if func_has_link_inertia(i_d, rigid_info):
                        i_d_cut = i_d
                        break
            balance_sq = gs.qd_float(0.0)
            for i_t_ in range(n_trees):
                i_t = island_state.trees_idx[i_t_start + i_t_, i_b]
                i_d_save = i_d_cut if i_t == i_t_long and i_d_cut < i_d_long_end else -1
                rz_tree, balance_sq_tree = func_eliminate_tree(
                    i_t,
                    i_b,
                    i_d_save,
                    dyn_state,
                    constraint_state,
                    dyn_info,
                    rigid_info,
                    rigid_config,
                    is_mass=False,
                    implicit_damping=False,
                    fold=i_t == i_t_chain,
                )
                balance_sq = balance_sq + balance_sq_tree
                rz_first = rz_first + rz_tree
                if is_condensed and i_t != i_t_long:
                    # P / max_ratio <= P_scaled <= P. Use a lower bound for the initial squared norm in P^-1 and the
                    # P_scaled^-1 norm for the remaining residual.
                    i_d_small_start = rigid_info.trees_dof_start[i_t]
                    rz_tree = rz_tree / max_ratio
                rz_init = rz_init + rz_tree
            if is_projected:
                # Leave the reduced gradient for the cooperative solve
                break
            if is_condensed:
                # The reduced system has at most this many conjugate directions. If they are exhausted, spend the
                # remaining iterations on the full residual.
                n_dofs_solve = n_dofs - (i_d_long_end - i_d_long_start)
            if qd.static(rigid_config.enable_elliptic_friction and not rigid_config.enable_mujoco_compatibility):
                is_forcing_enabled = not is_condensed
                if qd.static(rigid_config.enable_signorini_contact):
                    is_forcing_enabled = True
                if is_forcing_enabled and is_coupled and balance_sq > 0.0:
                    # Inexact Newton forcing for full PCG and the Signorini fixed point. As the force balance closes,
                    # eta = sqrt(||g|| / scale) makes the linear solve error of order ||g||^(3/2), without a dimensional
                    # cutoff.
                    fraction = rz_init / balance_sq
                    relative_tol_sq = qd.min(relative_tol_sq, qd.sqrt(fraction))
        elif i_pass >= 0 and not is_cross_only and not is_recomputing:
            n_iters = n_iters + 1
            alpha = rz_prev / p_dot_Hp
            for i_t_ in range(n_trees):
                i_t = island_state.trees_idx[i_t_start + i_t_, i_b]
                i_d_tree = rigid_info.trees_dof_start[i_t]
                i_d_end = i_d_tree + rigid_info.trees_n_dofs[i_t]
                if is_lift and i_t == i_t_long:
                    i_d_end = qd.min(i_d_end, i_d_cut + 1)
                for i_d in range(i_d_tree, i_d_end):
                    step = alpha * constraint_state.search[i_d, i_b]
                    constraint_state.Mgrad[i_d, i_b] = constraint_state.Mgrad[i_d, i_b] + step
            if is_lift and i_d_cut < i_d_long_end:
                acc_cut = acc_cut + alpha * rigid_info.dofs_link_acc[i_d_cut, i_b]


@qd.func
def func_solve_islands_trees(
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Compute the Newton direction along the trees of each island assigned to the tree solve.

    See func_solve_island_trees.
    """
    MAX_DOFS = qd.static(rigid_config.tree_projection_dofs)
    MAX_COUPLED = qd.static(MAX_DOFS // 2)
    N_WARPS = qd.static(4)
    # Reserve one dof map, a row index and a scale per coupled row, and a size per warp. The remaining words hold
    # the panels, each padded to an odd stride so lanes reaching the same dof in different rows use different banks.
    N_RESERVED = qd.static(N_WARPS * (MAX_DOFS + 2 * MAX_COUPLED + 1))
    N_AVAILABLE = qd.static(rigid_config.tree_shared_words - N_RESERVED if MAX_DOFS > 0 else 0)
    # One full panel leaves room for several smaller ones
    N_REQUIRED = qd.static((MAX_COUPLED + 1) * (MAX_DOFS + 1))
    PANEL_WORDS = qd.static(N_AVAILABLE if N_AVAILABLE < N_REQUIRED else N_REQUIRED)
    # Each lane factors one island
    qd.loop_config(name="solve_islands_trees", block_dim=32)
    for i_island, i_b in qd.ndrange(*constraint_state.island.is_improved.shape):
        if i_island < island_state.n_islands[i_b] and constraint_state.is_improved[i_b]:
            if constraint_state.island.is_improved[i_island, i_b] and constraint_state.island.is_tree[i_island, i_b]:
                func_solve_island_trees(
                    i_island,
                    i_b,
                    dyn_state,
                    island_state,
                    constraint_state,
                    dyn_info,
                    rigid_info,
                    rigid_config,
                    PANEL_WORDS,
                )

    if qd.static(PANEL_WORDS > 0):
        N_LANES = qd.static(32)
        B = constraint_state.grad.shape[1]
        n_slots = constraint_state.island.is_improved.shape[0]
        BLOCK_DIM = qd.static(N_WARPS * N_LANES)
        qd.loop_config(name="project_tree_rows", block_dim=BLOCK_DIM)
        for i_chunk_, tid in qd.ndrange((B * n_slots + N_WARPS - 1) // N_WARPS, BLOCK_DIM):
            i_warp, i_lane = tid // N_LANES, tid % N_LANES
            i_ib = i_chunk_ * N_WARPS + i_warp
            i_b, i_island = i_ib % B, i_ib // B
            sh = qd.Struct(
                sizes=qd.simt.block.SharedArray((N_WARPS,), gs.qd_int),
                Z=qd.simt.block.SharedArray((PANEL_WORDS,), gs.qd_float),
                dofs_idx=qd.simt.block.SharedArray((N_WARPS, MAX_DOFS), gs.qd_int),
                rows_idx=qd.simt.block.SharedArray((N_WARPS, MAX_COUPLED), gs.qd_int),
                scale=qd.simt.block.SharedArray((N_WARPS, MAX_COUPLED), gs.qd_float),
            )
            n_coupled, width = 0, 0
            if i_island < island_state.n_islands[i_b] and constraint_state.is_improved[i_b]:
                if (
                    constraint_state.island.is_improved[i_island, i_b]
                    and constraint_state.island.is_tree[i_island, i_b]
                ):
                    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
                    if n_dofs <= MAX_DOFS:
                        i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
                        n_rows = constraint_state.island.row_slices.n_items[i_island, i_b]
                        n_coupled, width = _func_tree_coupling_rows(
                            i_b,
                            i_row_start,
                            i_lane,
                            i_warp,
                            sh,
                            island_state,
                            constraint_state,
                            rigid_info,
                            rigid_config,
                            n_rows,
                            n_dofs,
                            PANEL_WORDS,
                        )
            if i_lane == 0:
                sh.sizes[i_warp] = (n_coupled + 1) * (width + 1) if n_coupled > 0 else 0
            qd.simt.block.sync()
            # Most islands need only a few rows. Pack their panels side by side, starting a new round only
            # when the next one would overflow. This leaves the whole block available to a single wide panel.
            i_round = 0
            i_start = 0
            i_round_solve = 0
            i_base = 0
            for j_warp in qd.static(range(N_WARPS)):
                size = sh.sizes[j_warp]
                if i_start + size > PANEL_WORDS:
                    i_round = i_round + 1
                    i_start = 0
                if i_warp == j_warp:
                    i_round_solve = i_round
                    i_base = i_start
                i_start = i_start + size
            for i_round_ in range(i_round + 1):
                if i_round_ == i_round_solve and n_coupled > 0:
                    _func_project_tree_rows(
                        i_island,
                        i_b,
                        i_lane,
                        i_warp,
                        i_base,
                        sh,
                        dyn_state,
                        island_state,
                        constraint_state,
                        rigid_info,
                        rigid_config,
                        n_coupled,
                        width,
                    )
                qd.simt.block.sync()


@qd.func
def func_row_dot(
    i_row: int,
    i_b: int,
    offset: float,
    x: qd.Tensor,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
) -> float:
    """Return the product of one row of the constraint Jacobian with a vector over the dofs, plus an offset.

    A row acting on links reads the acceleration that this vector gives them (see rows_dof_idx in constraint/data.py),
    which func_update_island_acc computes first. Any other row sums over its support.
    """
    value = offset
    has_link = False
    if qd.static(rigid_config.enable_tree_hessian):
        for i_side in range(2):
            i_d = constraint_state.rows_dof_idx[i_row, i_b][i_side]
            if i_d >= 0:
                has_link = True
                row_force = constraint_state.rows_force[i_row, i_side, i_b]
                value = value + row_force.dot(rigid_info.dofs_link_acc[i_d, i_b])
    if not has_link:
        for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
            i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
            value = value + constraint_state.jac[i_row, i_d, i_b] * x[i_d, i_b]
    return value


@qd.func
def func_add_island_rows_force(
    i_island: int, i_b: int, scale: float, out: qd.Tensor, constraint_state: ConstraintState, rigid_info: RigidInfo
):
    """Add the scaled constraint forces of one island to the links that its rows act on.

    A row acting on no link adds to the dofs in out instead (see rows_dof_idx in constraint/data.py).
    """
    i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
    for i_row_ in range(constraint_state.island.row_slices.n_items[i_island, i_b]):
        i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
        efc_force = scale * constraint_state.efc_force[i_row, i_b]
        has_link = False
        for i_side in range(2):
            i_d = constraint_state.rows_dof_idx[i_row, i_b][i_side]
            if i_d >= 0:
                has_link = True
                row_force = constraint_state.rows_force[i_row, i_side, i_b]
                rigid_info.dofs_link_force[i_d, i_b] = rigid_info.dofs_link_force[i_d, i_b] + efc_force * row_force
        if not has_link:
            for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                out[i_d, i_b] = out[i_d, i_b] + constraint_state.jac[i_row, i_d, i_b] * efc_force


@qd.func
def func_update_island_acc(
    i_island: int, i_b: int, x: qd.Tensor, dyn_state: DynState, island_state: IslandState, rigid_info: RigidInfo
):
    """Compute the acceleration of the links of one island from that of its dofs, from the roots of its trees down.

    See dofs_link_acc in rigid/data.py.
    """
    i_t_start = island_state.tree_slices.start[i_island, i_b]
    n_trees = island_state.tree_slices.n_items[i_island, i_b]
    for i_t_ in range(n_trees):
        i_t = island_state.trees_idx[i_t_start + i_t_, i_b]
        i_d_tree = rigid_info.trees_dof_start[i_t]
        n_dofs_tree = rigid_info.trees_n_dofs[i_t]
        acc = qd.Vector.zero(gs.qd_float, 6)
        for i_d in range(i_d_tree, i_d_tree + n_dofs_tree):
            _, acc = func_expand_dof(i_d, i_b, x[i_d, i_b], acc, dyn_state, rigid_info, is_reduced=False)
            if func_has_link_inertia(i_d, rigid_info):
                rigid_info.dofs_link_acc[i_d, i_b] = acc


@qd.func
def func_fold_island_force(
    i_island: int,
    i_b: int,
    out: qd.Tensor,
    dyn_state: DynState,
    island_state: IslandState,
    rigid_info: RigidInfo,
    i_t_skip: int = -1,
):
    """Add the force that the links of one island apply on each of its dofs, from the leaves of its trees up.

    See dofs_link_force in rigid/data.py.
    """
    i_t_start = island_state.tree_slices.start[i_island, i_b]
    n_trees = island_state.tree_slices.n_items[i_island, i_b]
    for i_t_ in range(n_trees):
        i_t = island_state.trees_idx[i_t_start + i_t_, i_b]
        if i_t != i_t_skip:
            i_d_tree = rigid_info.trees_dof_start[i_t]
            n_dofs_tree = rigid_info.trees_n_dofs[i_t]
            carry = qd.Vector.zero(gs.qd_float, 6)
            for j_d_ in range(n_dofs_tree):
                i_d = i_d_tree + n_dofs_tree - 1 - j_d_
                dof_ang, dof_vel = func_dof_motion(i_d, i_b, dyn_state, rigid_info)
                force = carry
                if func_has_link_inertia(i_d, rigid_info):
                    force = rigid_info.dofs_link_force[i_d, i_b] + carry
                    rigid_info.dofs_link_force[i_d, i_b] = qd.Vector.zero(gs.qd_float, 6)
                out[i_d, i_b] = out[i_d, i_b] + dof_vel.dot(force[0:3]) + dof_ang.dot(force[3:6])
                carry = func_pass_link_force(i_d, i_b, force, dyn_state, rigid_info)


@qd.func
def func_update_gradient_per_island(
    i_island: int,
    i_b: int,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Compute the gradient M @ qacc - qf_smooth - J^T @ efc_force of one island along its kinematic trees.

    On a tree island this starts the Hessian factor with the link inertias and joint diagonals. The row assembly and
    reverse pass of func_solve_island_trees finish the gradient. A dense island needs the whole gradient here.
    """
    # Only the MuJoCo compatibility path stops on a small decrease alone, before computing the new gradient
    is_stalled = False
    is_tree = True
    if qd.static(rigid_config.coupled_dense_dofs_max > 0):
        is_tree = func_is_tree_island(i_island, i_b, constraint_state, rigid_config)
    if qd.static(rigid_config.enable_mujoco_compatibility and not rigid_config.enable_signorini_contact):
        if is_tree:
            tol_scaled = island_state.inertia[i_island, i_b] * rigid_info.tolerance[None]
            improvement = constraint_state.island.ls_improvement[i_island, i_b]
            _, is_stalled = linesearch.func_exit_criteria(grad_sq=0.0, improvement=improvement, tol_scaled=tol_scaled)
    if is_stalled:
        constraint_state.island.is_improved[i_island, i_b] = False
    else:
        # A sum over a subtree can lose the contribution of its lightest links in fp32. Form the products with M and J
        # from the motion and force of each link.
        func_update_island_acc(i_island, i_b, constraint_state.qacc, dyn_state, island_state, rigid_info)
        has_implicit_damping = qd.static(rigid_config.integrator == gs.integrator.approximate_implicitfast)
        i_t_start = island_state.tree_slices.start[i_island, i_b]
        n_trees = island_state.tree_slices.n_items[i_island, i_b]
        for i_t_ in range(n_trees):
            i_t = island_state.trees_idx[i_t_start + i_t_, i_b]
            i_d_tree = rigid_info.trees_dof_start[i_t]
            n_dofs_tree = rigid_info.trees_n_dofs[i_t]
            for i_d in range(i_d_tree, i_d_tree + n_dofs_tree):
                if func_has_link_inertia(i_d, rigid_info):
                    tri_sqrt = func_load_link_inertia_sqrt(i_d, i_b, rigid_info)
                    link_momentum = tri_sqrt @ rigid_info.dofs_link_acc[i_d, i_b]
                    rigid_info.dofs_link_force[i_d, i_b] = tri_sqrt.transpose() @ link_momentum
                    if is_tree:
                        func_store_inertia_sqrt(i_d, i_b, tri_sqrt, rigid_info.dofs_aba_inertia_sqrt)
                diag = func_dof_diag(i_d, i_b, dyn_state, dyn_info, rigid_info, rigid_config, has_implicit_damping)
                if is_tree:
                    constraint_state.Mgrad[i_d, i_b] = 0.0
                    rigid_info.dofs_aba_pivot[i_d, i_b] = diag
                constraint_state.grad[i_d, i_b] = (
                    diag * constraint_state.qacc[i_d, i_b]
                    - dyn_state.dofs.qf_passive[i_d, i_b]
                    - dyn_state.dofs.qf_applied[i_d, i_b]
                )
            func_add_tree_bias_force(i_t, i_b, dyn_state, dyn_info, rigid_info, rigid_config)
        if qd.static(rigid_config.coupled_dense_dofs_max > 0):
            if not is_tree:
                func_add_island_rows_force(i_island, i_b, -1.0, constraint_state.grad, constraint_state, rigid_info)
                func_fold_island_force(i_island, i_b, constraint_state.grad, dyn_state, island_state, rigid_info)


@qd.func
def func_add_cone_hessian_block_per_env(
    i_b: int,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    is_removal: qd.template() = False,
    scale_by_jacobi: qd.template() = False,
):
    """Accumulate J_c^T H_c J_c (the coupled elliptic-cone contribution) into the Hessian nt_H[i_b].

    A middle-zone contact adds the packed symmetric local block H_c over the cone rows' shared DOF support (top
    zone adds nothing, bottom zone is the plain per-row J^T D J the caller already accumulated with is_active=True).
    H_c is positive semi-definite (PSD), so nt_H stays symmetric positive definite (SPD) and the factor kernels are
    unchanged. is_removal negates the block, so a caller bracketing a non-destructive factor can carry the cone through
    an incrementally-maintained nt_H without a rebuild: add before the factor, remove after.

    On the CPU backend every cone's cone_Jaref_prev is seeded from its current residuals, so the incremental factor's
    downdate targets exactly the block baked here (an adding caller always precedes the factor there).
    """
    CONE_DIM = qd.static(rigid_config.rows_per_contact)
    ne = constraint_state.n_rows_equality[i_b]
    nef = ne + constraint_state.n_rows_frictionloss[i_b]
    n_rows_cone = constraint_state.n_rows_cone[i_b]
    for i_cone in range(n_rows_cone // CONE_DIM):
        i_row_start = nef + i_cone * CONE_DIM
        cone = _func_cone_head_load(i_row_start, i_b, constraint_state, rigid_config)
        if qd.static(rigid_config.backend == gs.cpu):
            for i in qd.static(range(CONE_DIM)):
                constraint_state.cone_Jaref_prev[i_cone * CONE_DIM + i, i_b] = cone.jaref[i]
        zone, N, T = _func_cone_zone(cone.jaref, cone, rigid_config)
        i_island = constraint_state.island.rows_island_idx[i_row_start, i_b]
        if zone == 2 and not func_is_tree_island(i_island, i_b, constraint_state, rigid_config):
            _rows_force, _cost, cone_H = _func_cone_middle(cone.jaref, N, T, cone, rigid_config)
            n_dofs_row = constraint_state.jac_n_dofs[i_row_start, i_b]
            for i_d1_ in range(n_dofs_row):
                i_d1 = constraint_state.jac_dofs_idx[i_row_start, i_d1_, i_b]
                # H_c applied to the entries of the cone rows at the first dof, the block being symmetric. A caller
                # bracketing a non-destructive factor maintains nt_H in scaled coordinates, which the block rides (see
                # nt_jacobi in constraint/data.py).
                rows_jac = qd.Vector.zero(gs.qd_float, CONE_DIM)
                for i in qd.static(range(CONE_DIM)):
                    rows_jac[i] = constraint_state.jac[i_row_start + i, i_d1, i_b]
                cone_H_jac = qd.Vector.zero(gs.qd_float, CONE_DIM)
                for i in qd.static(range(CONE_DIM)):
                    for j in qd.static(range(CONE_DIM)):
                        cone_H_jac[i] = (
                            cone_H_jac[i] + cone_H[qd.static(_tri_idx(min(i, j), max(i, j), CONE_DIM))] * rows_jac[j]
                        )
                if qd.static(scale_by_jacobi):
                    cone_H_jac = cone_H_jac * constraint_state.nt_jacobi[i_d1, i_b]
                if qd.static(is_removal):
                    cone_H_jac = -cone_H_jac
                for i_d2_ in range(i_d1_ + 1):
                    i_d2 = constraint_state.jac_dofs_idx[i_row_start, i_d2_, i_b]
                    block = gs.qd_float(0.0)
                    for i in qd.static(range(CONE_DIM)):
                        block = block + cone_H_jac[i] * constraint_state.jac[i_row_start + i, i_d2, i_b]
                    if qd.static(scale_by_jacobi):
                        block = block * constraint_state.nt_jacobi[i_d2, i_b]
                    i_d = qd.max(i_d1, i_d2)
                    j_d = qd.min(i_d1, i_d2)
                    constraint_state.nt_H[i_b, i_d, j_d] = constraint_state.nt_H[i_b, i_d, j_d] + block


@qd.func
def func_add_cone_hessian_block_coop_per_cone(
    i_row_start: int,
    i_b: int,
    tid: int,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    block_dim: qd.template(),
    is_removal: qd.template(),
    scale_by_jacobi: qd.template(),
    sh_H: qd.template() = None,
    max_dofs: qd.template() = 0,
):
    """Accumulate J_c^T H_c J_c of the cone at row i_row_start by the lanes of a block, into nt_H or a shared tile."""
    BLOCK_DIM = qd.static(block_dim)
    CONE_DIM = qd.static(rigid_config.rows_per_contact)
    cone = _func_cone_head_load(i_row_start, i_b, constraint_state, rigid_config)
    zone, N, T = _func_cone_zone(cone.jaref, cone, rigid_config)
    if zone == 2:
        _rows_force, _cost, cone_H = _func_cone_middle(cone.jaref, N, T, cone, rigid_config)
        n_dofs_row = constraint_state.jac_n_dofs[i_row_start, i_b]
        n_pairs = n_dofs_row**2
        for i_chunk_ in range((n_pairs + BLOCK_DIM - 1) // BLOCK_DIM):
            i_flat = i_chunk_ * BLOCK_DIM + tid
            i_d1_ = i_flat // n_dofs_row
            i_d2_ = i_flat - i_d1_ * n_dofs_row
            if i_flat < n_pairs and i_d2_ <= i_d1_:
                i_d1 = constraint_state.jac_dofs_idx[i_row_start, i_d1_, i_b]
                i_d2 = constraint_state.jac_dofs_idx[i_row_start, i_d2_, i_b]
                i_d = qd.max(i_d1, i_d2)
                j_d = qd.min(i_d1, i_d2)
                rows_jac_i = qd.Vector.zero(gs.qd_float, CONE_DIM)
                rows_jac_j = qd.Vector.zero(gs.qd_float, CONE_DIM)
                for i in qd.static(range(CONE_DIM)):
                    rows_jac_i[i] = constraint_state.jac[i_row_start + i, i_d, i_b]
                    rows_jac_j[i] = constraint_state.jac[i_row_start + i, j_d, i_b]
                block = _func_cone_block_product(cone_H, rows_jac_i, rows_jac_j)
                # The block rides the stored Jacobi scale of nt_H, see nt_jacobi in constraint/data.py
                if qd.static(scale_by_jacobi):
                    block = block * constraint_state.nt_jacobi[i_d, i_b] * constraint_state.nt_jacobi[j_d, i_b]
                if qd.static(is_removal):
                    block = -block
                if qd.static(max_dofs > 0):
                    i_slot, j_slot = i_d, j_d
                    if qd.static(not rigid_config.is_single_island):
                        i_slot = island_state.dofs_slot_idx[i_d, i_b]
                        j_slot = island_state.dofs_slot_idx[j_d, i_b]
                    i_tile_row, i_tile_col = func_packed_tile_pos(i_slot, j_slot, BLOCK_DIM, max_dofs)
                    sh_H[i_tile_row, i_tile_col] = sh_H[i_tile_row, i_tile_col] + block
                else:
                    constraint_state.nt_H[i_b, i_d, j_d] = constraint_state.nt_H[i_b, i_d, j_d] + block


@qd.func
def func_add_cone_hessian_block_coop_per_env(
    i_b: int,
    tid: int,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    is_removal: qd.template(),
    scale_by_jacobi: qd.template(),
    above_cap_only: qd.template(),
):
    """Accumulate J_c^T H_c J_c into nt_H[i_b] by the lanes of a block (see func_add_cone_hessian_block_per_env).

    The cones are taken in turn, every lane forming the cone's local block and the lanes striping the square of its
    dof support, the lower triangle written and the upper one skipped, one entry of nt_H per pair. Two cones on the
    same links share entries, so the lanes sync between cones. The lanes leave in sync. Under above_cap_only the
    cones of the islands within the last tile cap are left out.
    """
    BLOCK_DIM = qd.static(32)
    CONE_DIM = qd.static(rigid_config.rows_per_contact)
    ne = constraint_state.n_rows_equality[i_b]
    nef = ne + constraint_state.n_rows_frictionloss[i_b]
    n_rows_cone = constraint_state.n_rows_cone[i_b]
    for i_cone in range(n_rows_cone // CONE_DIM):
        i_row_start = nef + i_cone * CONE_DIM
        i_island = constraint_state.island.rows_island_idx[i_row_start, i_b]
        is_in_global = not func_is_tree_island(i_island, i_b, constraint_state, rigid_config)
        if qd.static(above_cap_only):
            LAST_CAP = qd.static(rigid_config.island_tile_cap_last)
            is_in_global = is_in_global and island_state.dof_slices.n_items[i_island, i_b] > LAST_CAP
        if is_in_global:
            func_add_cone_hessian_block_coop_per_cone(
                i_row_start,
                i_b,
                tid,
                island_state,
                constraint_state,
                rigid_config,
                BLOCK_DIM,
                is_removal,
                scale_by_jacobi,
            )
            qd.simt.block.sync()


@qd.func
def func_wrap_cone_hessian(
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    is_removal: qd.template(),
    above_cap_only: qd.template(),
    is_enabled: bool,
):
    """Add (is_removal=False) or remove (is_removal=True) the coupled elliptic-cone Hessian block of every improved
    env, a no-op unless the elliptic cone is active and is_enabled holds. is_enabled is a runtime value: the seed
    passes it the arm flag write_L it takes at runtime (see kernel_solve_init).

    Bracketing the per-island tiled factor+solve, which reads nt_H without consuming it, with add then remove lets the
    cone ride the incrementally maintained nt_H: the current cone block is present while the factor reads nt_H, then
    removed so the next patch lands on a cone-free Hessian.
    """
    if qd.static(rigid_config.enable_elliptic_friction):
        B = constraint_state.nt_H.shape[0]
        if qd.static(rigid_config.enable_cooperative_constraint_kernels):
            # The cones of an env by the lanes of its block, see func_add_cone_hessian_block_coop_per_env.
            BLOCK_DIM = qd.static(32)
            qd.loop_config(name="wrap_cone_hessian", block_dim=BLOCK_DIM)
            for i_b, tid in qd.ndrange(B, BLOCK_DIM):
                if is_enabled and constraint_state.n_rows[i_b] > 0 and constraint_state.is_improved[i_b]:
                    func_add_cone_hessian_block_coop_per_env(
                        i_b,
                        tid,
                        island_state,
                        constraint_state,
                        rigid_config,
                        is_removal=is_removal,
                        scale_by_jacobi=rigid_config.enable_jacobi_equilibration,
                        above_cap_only=above_cap_only,
                    )
        else:
            qd.loop_config(
                name="wrap_cone_hessian", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL, block_dim=32
            )
            for i_b in range(B):
                if is_enabled and constraint_state.n_rows[i_b] > 0 and constraint_state.is_improved[i_b]:
                    func_add_cone_hessian_block_per_env(
                        i_b,
                        constraint_state,
                        rigid_config,
                        is_removal=is_removal,
                        scale_by_jacobi=rigid_config.enable_jacobi_equilibration,
                    )


@qd.func
def func_add_cone_hessian_block_per_island(
    i_b: int,
    i_island: int,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    scale_by_jacobi: qd.template() = False,
):
    """Accumulate the coupled elliptic-cone contribution J_c^T H_c J_c of one island's middle-zone cones into nt_H.

    Island analogue of func_add_cone_hessian_block_per_env: a cone's rows share one DOF support and land in one island,
    so its middle-zone coupling is scattered over that support in the same island-local orientation as the
    assembly's J^T D J loop; the per-row J^T D J of the active rows is the caller's job. On the CPU backend every
    cone's cone_Jaref_prev is seeded from its current residuals, so the incremental factor's downdate targets
    exactly the block baked here.
    """
    CONE_DIM = qd.static(rigid_config.rows_per_contact)
    ne = constraint_state.n_rows_equality[i_b]
    nef = ne + constraint_state.n_rows_frictionloss[i_b]
    n_rows_cone = constraint_state.n_rows_cone[i_b]
    i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
    n_rows = constraint_state.island.row_slices.n_items[i_island, i_b]
    for i_row_ in range(n_rows):
        i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
        if i_row >= nef and i_row < nef + n_rows_cone and (i_row - nef) % CONE_DIM == 0:
            cone = _func_cone_head_load(i_row, i_b, constraint_state, rigid_config)
            # cone_Jaref_prev backs the CPU incremental downdate, so seed it on the CPU backend.
            if qd.static(rigid_config.backend == gs.cpu):
                i_cone_row = i_row - nef
                for i in qd.static(range(CONE_DIM)):
                    constraint_state.cone_Jaref_prev[i_cone_row + i, i_b] = cone.jaref[i]
            zone, N, T = _func_cone_zone(cone.jaref, cone, rigid_config)
            if zone == 2:
                _rows_force, _cost, cone_H = _func_cone_middle(cone.jaref, N, T, cone, rigid_config)
                n_dofs_row = constraint_state.jac_n_dofs[i_row, i_b]
                for i_d1_ in range(n_dofs_row):
                    i_d1 = constraint_state.jac_dofs_idx[i_row, i_d1_, i_b]
                    # H_c applied to the entries of the cone rows at the first dof, the block being symmetric. H is
                    # maintained in scaled coordinates; see nt_jacobi in constraint/data.py.
                    rows_jac = qd.Vector.zero(gs.qd_float, CONE_DIM)
                    for i in qd.static(range(CONE_DIM)):
                        rows_jac[i] = constraint_state.jac[i_row + i, i_d1, i_b]
                    cone_H_jac = qd.Vector.zero(gs.qd_float, CONE_DIM)
                    for i in qd.static(range(CONE_DIM)):
                        for j in qd.static(range(CONE_DIM)):
                            cone_H_jac[i] = (
                                cone_H_jac[i]
                                + cone_H[qd.static(_tri_idx(min(i, j), max(i, j), CONE_DIM))] * rows_jac[j]
                            )
                    if qd.static(scale_by_jacobi):
                        cone_H_jac = cone_H_jac * constraint_state.nt_jacobi[i_d1, i_b]
                    for i_d2_ in range(i_d1_, n_dofs_row):
                        i_d2 = constraint_state.jac_dofs_idx[i_row, i_d2_, i_b]
                        i_d = qd.max(i_d1, i_d2)
                        j_d = qd.min(i_d1, i_d2)
                        if qd.static(rigid_config.sparse_solve):
                            if (island_state.dofs_slot_idx[i_d1, i_b] >= island_state.dofs_slot_idx[i_d2, i_b]) != (
                                i_d1 >= i_d2
                            ):
                                i_d, j_d = j_d, i_d
                        block = gs.qd_float(0.0)
                        for i in qd.static(range(CONE_DIM)):
                            block = block + cone_H_jac[i] * constraint_state.jac[i_row + i, i_d2, i_b]
                        if qd.static(scale_by_jacobi):
                            block = block * constraint_state.nt_jacobi[i_d2, i_b]
                        constraint_state.nt_H[i_b, i_d, j_d] = constraint_state.nt_H[i_b, i_d, j_d] + block


@qd.func
def func_copy_cone_free_hessian_per_island(
    i_b: int, i_island: int, island_state: IslandState, constraint_state: ConstraintState, save: qd.template()
):
    """Copy one island's skyline-envelope block between nt_H's factor slots and its packed cone-free mirror.

    save=True snapshots the freshly assembled cone-free block (before the cone blocks land) into each slot's mirror
    (diagonal into nt_H_cone_free_diag, whose lower slot belongs to the factor); save=False restores it for a
    rebuild. The islands partition the DOFs, so a block's mirror slots are never touched by another island or by any
    factor-side consumer. The envelope footprint covers every entry the assembly, cone bake and factor touch, so the
    copy is a complete block transfer.
    """
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    i_d_start = island_state.dof_slices.start[i_island, i_b]
    for i_d_ in range(n_dofs):
        i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
        j_d_start = constraint_state.island.dofs_envelope_col_start[i_d_start + i_d_, i_b]
        if qd.static(save):
            constraint_state.nt_H_cone_free_diag[i_d, i_b] = constraint_state.nt_H[i_b, i_d, i_d]
        else:
            constraint_state.nt_H[i_b, i_d, i_d] = constraint_state.nt_H_cone_free_diag[i_d, i_b]
        for j_d_ in range(j_d_start, i_d_):
            j_d = island_state.dofs_idx[i_d_start + j_d_, i_b]
            if qd.static(save):
                constraint_state.nt_H[i_b, j_d, i_d] = constraint_state.nt_H[i_b, i_d, j_d]
            else:
                constraint_state.nt_H[i_b, i_d, j_d] = constraint_state.nt_H[i_b, j_d, i_d]


@qd.func
def func_update_cone_free_hessian_flip(
    i_b: int, i_row: int, island_state: IslandState, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Accumulate a flipped row's signed J^T D J rank-1 block into the packed cone-free Hessian.

    The sign follows the row's current active state (+D turned active, -D turned inactive), keeping the
    cone-free mirror of nt_H equal to the assembly of the current active set. The scatter mirrors the assembly's
    island-local storage orientation, transposed into each slot's mirror, with the diagonal in nt_H_cone_free_diag.
    """
    efc_D = constraint_state.efc_D[i_row, i_b]
    if not constraint_state.is_active[i_row, i_b]:
        efc_D = -efc_D
    n_dofs_row = constraint_state.jac_n_dofs[i_row, i_b]
    for i_d1_ in range(n_dofs_row):
        i_d1 = constraint_state.jac_dofs_idx[i_row, i_d1_, i_b]
        for i_d2_ in range(i_d1_, n_dofs_row):
            i_d2 = constraint_state.jac_dofs_idx[i_row, i_d2_, i_b]
            dH = constraint_state.jac[i_row, i_d1, i_b] * constraint_state.jac[i_row, i_d2, i_b] * efc_D
            # The mirror is maintained in scaled coordinates; see nt_jacobi in constraint/data.py
            if qd.static(rigid_config.enable_jacobi_equilibration):
                dH = dH * constraint_state.nt_jacobi[i_d1, i_b] * constraint_state.nt_jacobi[i_d2, i_b]
            if i_d1 == i_d2:
                constraint_state.nt_H_cone_free_diag[i_d1, i_b] = constraint_state.nt_H_cone_free_diag[i_d1, i_b] + dH
            else:
                i_d = qd.max(i_d1, i_d2)
                j_d = qd.min(i_d1, i_d2)
                if qd.static(rigid_config.sparse_solve):
                    if (island_state.dofs_slot_idx[i_d1, i_b] >= island_state.dofs_slot_idx[i_d2, i_b]) != (
                        i_d1 >= i_d2
                    ):
                        i_d, j_d = j_d, i_d
                constraint_state.nt_H[i_b, j_d, i_d] = constraint_state.nt_H[i_b, j_d, i_d] + dH


@qd.func
def func_hessian_direct_per_island(
    i_b: int,
    i_island: int,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Compute the Hessian block H = M + J.T @ D @ J of island i_island.

    Only the lower triangle is written (H is symmetric); the solver always reads from the lower triangle.

    The island's square block is assembled in place into the lower triangle of nt_H[i_b] at the island's global DOF
    rows/cols (dofs_idx maps the island's local index to its global dof, in ascending order). The global Hessian is
    block-diagonal by island, so the off-block entries are left untouched. The island's rows are listed in
    rows_idx[row_slices.start : +row_slices.n_items].
    """
    CONE_DIM = qd.static(rigid_config.rows_per_contact)
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n_dofs = constraint_state.nt_H.shape[1]
    i_d_start = island_state.dof_slices.start[i_island, i_b]
    i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
    # Self-contained scale refresh over the island's own DOFs and rows: assembly consumes it below, and a
    # lone island's rebuild must not depend on any other island assembling (see nt_jacobi in constraint/data.py).
    if qd.static(rigid_config.enable_jacobi_equilibration):
        n_rows = constraint_state.island.row_slices.n_items[i_island, i_b]
        for i_d_ in range(n_dofs):
            i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
            constraint_state.nt_jacobi[i_d, i_b] = rigid_info.mass_mat[i_d, i_d, i_b]
        # Each active row adds D * jac^2 to the diagonal of every dof of its support, the rows in list order so every
        # dof sums its rows in that order. Walking the rows' supports costs their total size, where a sweep of every dof
        # of the island over every row would read n_dofs * n_rows Jacobian entries, most of them structural zeros.
        for i_row_ in range(n_rows):
            i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
            if constraint_state.is_active[i_row, i_b]:
                efc_D = constraint_state.efc_D[i_row, i_b]
                for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                    i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                    constraint_state.nt_jacobi[i_d, i_b] = (
                        constraint_state.nt_jacobi[i_d, i_b] + efc_D * constraint_state.jac[i_row, i_d, i_b] ** 2
                    )
        if qd.static(rigid_config.enable_elliptic_friction):
            nef = constraint_state.n_rows_equality[i_b] + constraint_state.n_rows_frictionloss[i_b]
            n_rows_cone = constraint_state.n_rows_cone[i_b]
            for i_row_ in range(n_rows):
                i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
                if i_row >= nef and i_row < nef + n_rows_cone and (i_row - nef) % CONE_DIM == 0:
                    cone = _func_cone_head_load(i_row, i_b, constraint_state, rigid_config)
                    zone, N, T = _func_cone_zone(cone.jaref, cone, rigid_config)
                    if zone == 2:
                        _rows_force, _cost, cone_H = _func_cone_middle(cone.jaref, N, T, cone, rigid_config)
                        n_dofs_row = constraint_state.jac_n_dofs[i_row, i_b]
                        for i_d1_ in range(n_dofs_row):
                            i_d1 = constraint_state.jac_dofs_idx[i_row, i_d1_, i_b]
                            rows_jac = qd.Vector.zero(gs.qd_float, CONE_DIM)
                            for i in qd.static(range(CONE_DIM)):
                                rows_jac[i] = constraint_state.jac[i_row + i, i_d1, i_b]
                            constraint_state.nt_jacobi[i_d1, i_b] = constraint_state.nt_jacobi[
                                i_d1, i_b
                            ] + _func_cone_block_product(cone_H, rows_jac, rows_jac)
        for i_d_ in range(n_dofs):
            i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
            hess_diag = constraint_state.nt_jacobi[i_d, i_b]
            scale = gs.qd_float(1.0)
            if hess_diag > 0.0:
                scale = 1.0 / qd.sqrt(hess_diag)
            constraint_state.nt_jacobi[i_d, i_b] = scale
    n_rows = constraint_state.island.row_slices.n_items[i_island, i_b]
    # The assembly and the factor visit only the row's skyline envelope, from dofs_envelope_col_start to the diagonal:
    # the entries below it are structurally zero (no constraint or mass coupling reaches them). The skyline solve reads
    # within the same band. The dense block solve (see func_cholesky_solve_per_island) reads the whole lower triangle,
    # so off the skyline path the entries below the envelope are zeroed here rather than left as an earlier step's
    # factor wrote them. The extra stores run once per seed, which the per-iteration dense reads of the solve amortize.
    for i_d_ in range(n_dofs):
        i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
        j_d_start = 0
        if qd.static(rigid_config.sparse_solve):
            j_d_start = constraint_state.island.dofs_envelope_col_start[i_d_start + i_d_, i_b]
        for j_d_ in range(j_d_start, i_d_ + 1):
            j_d = island_state.dofs_idx[i_d_start + j_d_, i_b]
            constraint_state.nt_H[i_b, i_d, j_d] = gs.qd_float(0.0)
    # H += J.T @ D @ J by blocks: the rows_per_contact consecutive rows sharing one support (a contact) scatter
    # together, each pair of the support read and written once, oriented by island-local position like every
    # per-island factor and solve read of the block (dofs_idx permutes the trees on the CPU skyline path).
    i_row_ = 0
    while i_row_ < n_rows:
        i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
        n_dofs_row = constraint_state.jac_n_dofs[i_row, i_b]
        n_rows_block = 1
        if i_row_ + CONE_DIM <= n_rows:
            is_block = True
            for i in qd.static(range(1, CONE_DIM)):
                j_row = constraint_state.island.rows_idx[i_row_start + i_row_ + i, i_b]
                if j_row != i_row + i or constraint_state.jac_n_dofs[j_row, i_b] != n_dofs_row:
                    is_block = False
                else:
                    for i_d_ in range(n_dofs_row):
                        if (
                            constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                            != constraint_state.jac_dofs_idx[j_row, i_d_, i_b]
                        ):
                            is_block = False
            if is_block:
                n_rows_block = CONE_DIM
        is_any_active = False
        for i in range(n_rows_block):
            if constraint_state.is_active[i_row + i, i_b]:
                is_any_active = True
        if is_any_active:
            for i_d1_ in range(n_dofs_row):
                i_d1 = constraint_state.jac_dofs_idx[i_row, i_d1_, i_b]
                # The entries of the block's rows at the first dof, weighted by D, the inactive rows left at zero. They
                # carry the rows' scales so H assembles equilibrated; see nt_jacobi in constraint/data.py.
                rows_coef = qd.Vector.zero(gs.qd_float, CONE_DIM)
                for i in qd.static(range(CONE_DIM)):
                    if i < n_rows_block:
                        if constraint_state.is_active[i_row + i, i_b]:
                            rows_coef[i] = (
                                constraint_state.jac[i_row + i, i_d1, i_b] * constraint_state.efc_D[i_row + i, i_b]
                            )
                if qd.static(rigid_config.enable_jacobi_equilibration):
                    rows_coef = rows_coef * constraint_state.nt_jacobi[i_d1, i_b]
                for i_d2_ in range(i_d1_, n_dofs_row):
                    i_d2 = constraint_state.jac_dofs_idx[i_row, i_d2_, i_b]
                    i_d = qd.max(i_d1, i_d2)
                    j_d = qd.min(i_d1, i_d2)
                    if qd.static(rigid_config.sparse_solve):
                        if (island_state.dofs_slot_idx[i_d1, i_b] >= island_state.dofs_slot_idx[i_d2, i_b]) != (
                            i_d1 >= i_d2
                        ):
                            i_d, j_d = j_d, i_d
                    contrib = gs.qd_float(0.0)
                    for i in qd.static(range(CONE_DIM)):
                        if i < n_rows_block:
                            contrib = contrib + rows_coef[i] * constraint_state.jac[i_row + i, i_d2, i_b]
                    if qd.static(rigid_config.enable_jacobi_equilibration):
                        contrib = contrib * constraint_state.nt_jacobi[i_d2, i_b]
                    constraint_state.nt_H[i_b, i_d, j_d] = constraint_state.nt_H[i_b, i_d, j_d] + contrib
        i_row_ = i_row_ + n_rows_block
    # H += M over the island's dofs, bounded by each dof's mass envelope (dofs_mass_envelope_start, mapped to local
    # through dofs_slot_idx): the mass couples no dofs across blocks, and in leaves-to-root (post-order) sequence on
    # the CPU skyline path every slot in [j_d_start, i_d_] is a structural nonzero of M.
    for i_d_ in range(n_dofs):
        i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
        j_d_mass = rigid_info.dofs_mass_envelope_start[i_d]
        j_d_start = island_state.dofs_slot_idx[j_d_mass, i_b]
        for j_d_ in range(j_d_start, i_d_ + 1):
            j_d = island_state.dofs_idx[i_d_start + j_d_, i_b]
            mass = rigid_info.mass_mat[i_d, j_d, i_b]
            # Scaled like the island scatter above
            if qd.static(rigid_config.enable_jacobi_equilibration):
                mass = mass * constraint_state.nt_jacobi[i_d, i_b] * constraint_state.nt_jacobi[j_d, i_b]
            constraint_state.nt_H[i_b, i_d, j_d] = constraint_state.nt_H[i_b, i_d, j_d] + mass
    # Persist the cone-free block before the cone blocks land, so a rebuild restores it by an envelope copy and bakes
    # the current cone blocks on top instead of reassembling J^T D J (func_factor_incremental_or_direct_per_island).
    if qd.static(rigid_config.enable_cone_free_hessian_reuse):
        func_copy_cone_free_hessian_per_island(i_b, i_island, island_state, constraint_state, save=True)
    # Coupled elliptic-cone Hessian block for this island's middle-zone cones; the per-row J^T D J of the active
    # rows was already added above.
    if qd.static(rigid_config.enable_elliptic_friction):
        func_add_cone_hessian_block_per_island(
            i_b,
            i_island,
            island_state,
            constraint_state,
            rigid_config,
            scale_by_jacobi=rigid_config.enable_jacobi_equilibration,
        )


@qd.func
def func_packed_tile_pos(i: int, j: int, tile_size: qd.template(), max_dofs: qd.template()):
    """Return the row and column of entry (i, j), i >= j, of the lower triangle in the packed tile of the tiled factor.

    The tile holds the blocks of tile_size x tile_size of the lower triangle of a block of up to max_dofs dofs, one
    below the other in row-major block order ((0, 0), (1, 0), (1, 1), (2, 0), ...), the blocks above the diagonal being
    left out. A block of a single tile is the tile itself.
    """
    i_tile_row, i_tile_col = i, j
    if qd.static(max_dofs > tile_size):
        i_blk = i // tile_size
        j_blk = j // tile_size
        i_tile_row = (i_blk * (i_blk + 1) // 2 + j_blk) * tile_size + i - i_blk * tile_size
        i_tile_col = j - j_blk * tile_size
    return i_tile_row, i_tile_col


@qd.func
def func_next_cholesky_shift(diag_shift: float, n_dofs: int, eps: float) -> float:
    """Next relative diagonal shift after a Cholesky pivot breakdown (0 -> 4 * n_dofs * eps, then x32 per retry).

    With MAX_RETRIES = 12 (attempt 0 unshifted, attempts 1..11 shifted), even n_dofs = 1 in fp64 reaches
    4 * EPS_64 * 32^10 = 1.0, where any finite PSD Hessian H + diag_shift * diag(H) is guaranteed SPD with
    equilibrated min eigenvalue >= 0.5.
    """
    SHIFT_BASE = qd.static(4.0)
    SHIFT_GROWTH = qd.static(32.0)
    return SHIFT_BASE * gs.qd_float(n_dofs) * eps if diag_shift == 0.0 else diag_shift * SHIFT_GROWTH


@qd.func
def func_stage_hessian_per_island(
    i_b: int,
    i_island: int,
    tid: int,
    sh_H,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    TileCls: qd.template(),
    tile_size: qd.template(),
    max_dofs: qd.template(),
):
    """Copy the lower triangle of the Hessian block of one island from nt_H into a packed shared tile.

    A block whose dofs are one ascending run is copied tile by tile, a scattered one gathered through dofs_idx. The
    lanes leave in sync.
    """
    TILE_DIM = qd.static(tile_size)
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n_dofs = constraint_state.nt_H.shape[1]
    i_d_start = island_state.dof_slices.start[i_island, i_b]
    # The dof list of a single-island scene is the identity (its one island holds every dof in order), so its block
    # is the whole of nt_H and its dofs read by index; another scene reads them through the list.
    i_d_range_start = 0
    is_contiguous = True
    if qd.static(not rigid_config.is_single_island):
        i_d_range_start = island_state.dofs_idx[i_d_start, i_b]
        is_contiguous = island_state.dofs_idx[i_d_start + n_dofs - 1, i_b] == i_d_range_start + n_dofs - 1

    # The island's gathered DOFs are ascending, so the block is contiguous iff first and last span n_dofs indices
    n_blocks = (n_dofs + TILE_DIM - 1) // TILE_DIM
    if is_contiguous:
        for k_blk in range(n_blocks):
            k_blk_lo = k_blk * TILE_DIM
            k_blk_hi = qd.min(k_blk_lo + TILE_DIM, n_dofs)
            for i_blk in range(k_blk, n_blocks):
                i_blk_lo = i_blk * TILE_DIM
                i_blk_hi = qd.min(i_blk_lo + TILE_DIM, n_dofs)
                H_ik = TileCls.zeros(dtype=gs.qd_float)
                H_ik[:] = constraint_state.nt_H[
                    i_b,
                    i_d_range_start + i_blk_lo : i_d_range_start + i_blk_hi,
                    i_d_range_start + k_blk_lo : i_d_range_start + k_blk_hi,
                ]
                i_tile_row, _ = func_packed_tile_pos(i_blk_lo, k_blk_lo, TILE_DIM, max_dofs)
                sh_H[i_tile_row : i_tile_row + i_blk_hi - i_blk_lo, 0 : k_blk_hi - k_blk_lo] = H_ik
    else:
        n_entries = n_dofs * (n_dofs + 1) // 2
        i_flat = tid
        while i_flat < n_entries:
            i_d_, j_d_ = func_linear_to_lower_tri(i_flat)
            i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
            j_d = island_state.dofs_idx[i_d_start + j_d_, i_b]
            i_tile_row, i_tile_col = func_packed_tile_pos(i_d_, j_d_, TILE_DIM, max_dofs)
            sh_H[i_tile_row, i_tile_col] = constraint_state.nt_H[i_b, i_d, j_d]
            i_flat = i_flat + TILE_DIM
    qd.simt.block.sync()


@qd.func
def func_factor_solve_tiled_per_island(
    i_b: int,
    i_island: int,
    tid: int,
    diag_shift: float,
    sh_L,
    rhs: qd.Tensor,
    out: qd.Tensor,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    TileCls: qd.template(),
    tile_size: qd.template(),
    max_dofs: qd.template(),
    write_L: bool,
) -> bool:
    """Barrier-free tiled Cholesky factor + triangular solve of one island's Newton system.

    Factors the island's Hessian block in the shared tile sh_L, where func_stage_hessian_per_island put it, with
    register-streaming TileCls primitives, each diagonal entry scaled by (1 + diag_shift) first. sh_L holds the blocks
    of the lower triangle alone, packed one below the other (see func_packed_tile_pos), which spares the shared memory
    of the blocks above the diagonal.

    The call serves one size class of islands (see island_tile_caps), its tile of TileCls with tile_size lanes: an
    island of up to max_dofs dofs factors in the shared tile sh_L of max_dofs rows. Islands wider than the last cap
    factor in global memory in func_factor_solve_above_cap_per_island instead so they do not reserve sh_L.

    L stays in the shared tile sh_L (local island indices). rhs/out are global, reached through dofs_idx. The lanes
    enter and leave in sync.

    write_L persists L from sh_L in the island's nt_H block for the monolith's incremental rank-1 updates and
    for adjoint refinement. The decomposed graph keeps the raw Hessian there and factors it in each iteration.

    Returns whether every pivot held. A breakdown writes no solution and sets is_factor_shifted.
    """
    TILE_DIM = qd.static(tile_size)
    LOG2_TILE_DIM = qd.static(TILE_DIM.bit_length() - 1)
    EPS = rigid_info.EPS[None]

    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n_dofs = constraint_state.nt_H.shape[1]
    i_d_start = island_state.dof_slices.start[i_island, i_b]
    # The dof list of a single-island scene is the identity (its one island holds every dof in order), so its block
    # is the whole of nt_H and its dofs read by index; another scene reads them through the list.
    i_d_range_start = 0
    if qd.static(not rigid_config.is_single_island):
        i_d_range_start = island_state.dofs_idx[i_d_start, i_b]

    n_blocks = (n_dofs + TILE_DIM - 1) // TILE_DIM

    # Save unfactored diagonals in shared memory before in-place Cholesky overwrites them so nt_H stays dead
    # across the register-tiled factorization.
    sh_diag = qd.simt.block.SharedArray((max_dofs,), gs.qd_float)
    N_DOFS_PER_LANE = qd.static((max_dofs + TILE_DIM - 1) // TILE_DIM)
    for i in qd.static(range(N_DOFS_PER_LANE)):
        i_d_ = i * TILE_DIM + tid
        if i_d_ < n_dofs:
            i_tile_row, i_tile_col = func_packed_tile_pos(i_d_, i_d_, TILE_DIM, max_dofs)
            sh_diag[i_d_] = sh_L[i_tile_row, i_tile_col] * (1.0 + diag_shift)
            sh_L[i_tile_row, i_tile_col] = sh_diag[i_d_]
    qd.simt.block.sync()

    # --- Blocked left-looking Cholesky in place in sh_L (register tiles, no block sync) ---
    # Column block k_blk reads its own blocks of H once, before it overwrites them with L, and the prior
    # columns it subtracts already hold L, so the factor needs no second buffer.
    for k_blk in range(n_blocks):
        k_blk_lo = k_blk * TILE_DIM
        k_blk_hi = qd.min(k_blk_lo + TILE_DIM, n_dofs)
        n_dofs_k_blk = k_blk_hi - k_blk_lo
        i_tile_row_kk, _ = func_packed_tile_pos(k_blk_lo, k_blk_lo, TILE_DIM, max_dofs)
        L_kk = TileCls.eye(dtype=gs.qd_float)
        L_kk[:] = sh_L[i_tile_row_kk : i_tile_row_kk + n_dofs_k_blk, 0:n_dofs_k_blk]
        for j_blk in range(k_blk):
            i_tile_row_kj, _ = func_packed_tile_pos(k_blk_lo, j_blk * TILE_DIM, TILE_DIM, max_dofs)
            for j_d_ in range(TILE_DIM):
                col_k = sh_L[i_tile_row_kj : i_tile_row_kj + n_dofs_k_blk, j_d_]
                L_kk -= qd.outer(col_k, col_k)
        su.qd_tile_cholesky(L_kk, n_dofs_k_blk, eps=0.0, tile_dim=TILE_DIM)
        for i_blk in range(k_blk + 1, n_blocks):
            i_blk_lo = i_blk * TILE_DIM
            n_dofs_i_blk = qd.min(i_blk_lo + TILE_DIM, n_dofs) - i_blk_lo
            i_tile_row_ik, _ = func_packed_tile_pos(i_blk_lo, k_blk_lo, TILE_DIM, max_dofs)
            L_ik = TileCls.zeros(dtype=gs.qd_float)
            L_ik[:] = sh_L[i_tile_row_ik : i_tile_row_ik + n_dofs_i_blk, 0:n_dofs_k_blk]
            for j_blk in range(k_blk):
                i_tile_row_ij, _ = func_packed_tile_pos(i_blk_lo, j_blk * TILE_DIM, TILE_DIM, max_dofs)
                i_tile_row_kj, _ = func_packed_tile_pos(k_blk_lo, j_blk * TILE_DIM, TILE_DIM, max_dofs)
                for j_d_ in range(TILE_DIM):
                    col_i = sh_L[i_tile_row_ij : i_tile_row_ij + n_dofs_i_blk, j_d_]
                    col_k = sh_L[i_tile_row_kj : i_tile_row_kj + n_dofs_k_blk, j_d_]
                    L_ik -= qd.outer(col_i, col_k)
            L_kk.solve_triangular_(L_ik)
            sh_L[i_tile_row_ik : i_tile_row_ik + n_dofs_i_blk, 0:n_dofs_k_blk] = L_ik
        sh_L[i_tile_row_kk : i_tile_row_kk + n_dofs_k_blk, 0:n_dofs_k_blk] = L_kk

    # Check all diagonal pivots once after Cholesky (when L_kk/L_ik are dead) while staging rhs into x.
    # Any pivot <= EPS * max(H_ii, EPS) (including 0 or NaN from upstream breakdown) defers to the cold retry pass.
    qd.simt.block.sync()
    x = qd.Vector.zero(gs.qd_float, N_DOFS_PER_LANE)
    is_lane_indefinite = False
    for i in qd.static(range(N_DOFS_PER_LANE)):
        i_d_ = i * TILE_DIM + tid
        if i_d_ < n_dofs:
            i_d = i_d_
            if qd.static(not rigid_config.is_single_island):
                i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
            H_ii = sh_diag[i_d_]
            i_tile_row, i_tile_col = func_packed_tile_pos(i_d_, i_d_, TILE_DIM, max_dofs)
            L_diag = sh_L[i_tile_row, i_tile_col]
            if not (L_diag > 0.0 and L_diag**2 > EPS * qd.max(H_ii, EPS)):
                is_lane_indefinite = True
            x[i] = rhs[i_d, i_b]
            # L factors the scaled block, so the solve wraps with nt_jacobi (see constraint/data.py).
            if qd.static(rigid_config.enable_jacobi_equilibration):
                x[i] = x[i] * constraint_state.nt_jacobi[i_d, i_b]
    is_indefinite = qd.simt.subgroup.any_true_tiled(is_lane_indefinite, LOG2_TILE_DIM) != 0
    if is_indefinite:
        if tid == 0:
            constraint_state.island.is_factor_shifted[i_island, i_b] = True
            constraint_state.has_indefinite_island[None] = 1
    else:
        # --- Triangular solve rhs -> out from sh_L (local indices; rhs/out global through dofs_idx) ---
        # Column-oriented substitutions on registers: lane tid holds rows tid + i * TILE_DIM of the vector, the lane
        # owning row j solves it and broadcasts it, and every lane removes its contribution from the rows it holds. A
        # step costs one broadcast and one multiply-add per row held, the substitutions being latency-bound here.
        # Forward substitution L y = rhs, then backward substitution L^T x = y, the direction resolved at compile time
        # so that each step carries a single update.
        for i_pass in qd.static(range(2)):
            for i_step in range(n_dofs):
                j_d_ = i_step
                if qd.static(i_pass == 1):
                    j_d_ = n_dofs - 1 - i_step
                i_tile_row, i_tile_col = func_packed_tile_pos(j_d_, j_d_, TILE_DIM, max_dofs)
                x_j = su.qd_lane_vector_get(x, j_d_, TILE_DIM) / sh_L[i_tile_row, i_tile_col]
                for i in qd.static(range(N_DOFS_PER_LANE)):
                    i_d_ = i * TILE_DIM + tid
                    if i_d_ == j_d_:
                        x[i] = x_j
                    else:
                        if qd.static(i_pass == 0):
                            if j_d_ < i_d_ and i_d_ < n_dofs:
                                i_tile_row, i_tile_col = func_packed_tile_pos(i_d_, j_d_, TILE_DIM, max_dofs)
                                x[i] = x[i] - sh_L[i_tile_row, i_tile_col] * x_j
                        else:
                            if i_d_ < j_d_:
                                i_tile_row, i_tile_col = func_packed_tile_pos(j_d_, i_d_, TILE_DIM, max_dofs)
                                x[i] = x[i] - sh_L[i_tile_row, i_tile_col] * x_j

        # Write back to global memory (local registers -> global through dofs_idx)
        for i in qd.static(range(N_DOFS_PER_LANE)):
            i_d_ = i * TILE_DIM + tid
            if i_d_ < n_dofs:
                i_d = i_d_
                if qd.static(not rigid_config.is_single_island):
                    i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
                out[i_d, i_b] = x[i]
                if qd.static(rigid_config.enable_jacobi_equilibration):
                    out[i_d, i_b] = x[i] * constraint_state.nt_jacobi[i_d, i_b]
        qd.simt.block.sync()

        # Persist the factor: store L's lower triangle (local sh_L) at the island's global dof rows and columns of
        # nt_H so a caller that reads L from nt_H instead of re-factoring (the monolith's incremental rank-1
        # iterations, see func_cholesky_solve_per_island) finds it there.
        if tid == 0:
            constraint_state.island.is_factor_shifted[i_island, i_b] = False
        if write_L:
            i_d_ = tid
            while i_d_ < n_dofs:
                i_d = i_d_
                if qd.static(not rigid_config.is_single_island):
                    i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
                for j_d_ in range(i_d_ + 1):
                    j_d = j_d_
                    if qd.static(not rigid_config.is_single_island):
                        j_d = island_state.dofs_idx[i_d_start + j_d_, i_b]
                    i_tile_row, i_tile_col = func_packed_tile_pos(i_d_, j_d_, TILE_DIM, max_dofs)
                    constraint_state.nt_H[i_b, i_d, j_d] = sh_L[i_tile_row, i_tile_col]
                i_d_ = i_d_ + TILE_DIM
            qd.simt.block.sync()
    return not is_indefinite


@qd.func
def func_factor_solve_above_cap_per_island(
    i_b: int,
    i_island: int,
    tid: int,
    rhs: qd.Tensor,
    out: qd.Tensor,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    TileCls: qd.template(),
    tile_size: qd.template(),
):
    """Factor and solve one oversized island's Newton system in place in global memory.

    Uses register-tiled Cholesky without shared-memory staging so blocks running above-cap islands keep high
    streaming multiprocessor (SM) occupancy.
    """
    TILE_DIM = qd.static(tile_size)
    LOG2_TILE_DIM = qd.static(TILE_DIM.bit_length() - 1)
    EPS = rigid_info.EPS[None]
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        n_dofs = constraint_state.nt_H.shape[1]
    i_d_start = island_state.dof_slices.start[i_island, i_b]
    i_d_range_start = island_state.dof_range_start[i_island, i_b]
    n_blocks = (n_dofs + TILE_DIM - 1) // TILE_DIM
    is_indefinite = False
    for k_blk in range(n_blocks):
        k_blk_lo = k_blk * TILE_DIM
        n_dofs_k_blk = qd.min(TILE_DIM, n_dofs - k_blk_lo)
        k_d = func_list_item(
            island_state.dofs_idx,
            qd.min(k_blk_lo + tid, n_dofs - 1),
            i_d_start,
            i_d_range_start,
            i_b,
        )
        L_kk = TileCls.eye(dtype=gs.qd_float)
        if tid < n_dofs_k_blk:
            for i in qd.static(range(TILE_DIM)):
                if i < n_dofs_k_blk:
                    j_d = func_list_item(island_state.dofs_idx, k_blk_lo + i, i_d_start, i_d_range_start, i_b)
                    L_kk.r[i] = constraint_state.nt_H[i_b, k_d, j_d]
        for j_blk in range(k_blk):
            j_blk_lo = j_blk * TILE_DIM
            for j_d_ in range(TILE_DIM):
                j_d = func_list_item(island_state.dofs_idx, j_blk_lo + j_d_, i_d_start, i_d_range_start, i_b)
                col_k = gs.qd_float(0.0)
                if tid < n_dofs_k_blk:
                    col_k = constraint_state.nt_H[i_b, k_d, j_d]
                L_kk -= qd.outer(col_k, col_k)
        # Reject any pivot below EPS * max(H_ii, EPS) and abort before panel updates (no flooring).
        H_ii = gs.qd_float(1.0)
        if tid < n_dofs_k_blk:
            H_ii = constraint_state.nt_H[i_b, k_d, k_d]
        pivot_tol = EPS * qd.max(H_ii, EPS)
        su.qd_tile_cholesky(L_kk, n_dofs_k_blk, eps=0.0, tile_dim=TILE_DIM)
        is_lane_indefinite = False
        if tid < n_dofs_k_blk:
            for i in qd.static(range(TILE_DIM)):
                if i < n_dofs_k_blk:
                    j_d = func_list_item(island_state.dofs_idx, k_blk_lo + i, i_d_start, i_d_range_start, i_b)
                    constraint_state.nt_H[i_b, k_d, j_d] = L_kk.r[i]
            L_diag = constraint_state.nt_H[i_b, k_d, k_d]
            if not (L_diag > 0.0 and L_diag**2 > pivot_tol):
                is_lane_indefinite = True
        is_indefinite = qd.simt.subgroup.any_true_tiled(is_lane_indefinite, LOG2_TILE_DIM) != 0
        if is_indefinite:
            break
        # Every column of block k_blk lies inside the island, k_blk coming before i_blk.
        for i_blk in range(k_blk + 1, n_blocks):
            i_blk_lo = i_blk * TILE_DIM
            n_dofs_i_blk = qd.min(TILE_DIM, n_dofs - i_blk_lo)
            i_d = func_list_item(
                island_state.dofs_idx,
                qd.min(i_blk_lo + tid, n_dofs - 1),
                i_d_start,
                i_d_range_start,
                i_b,
            )
            L_ik = TileCls.zeros(dtype=gs.qd_float)
            if tid < n_dofs_i_blk:
                for i in qd.static(range(TILE_DIM)):
                    j_d = func_list_item(island_state.dofs_idx, k_blk_lo + i, i_d_start, i_d_range_start, i_b)
                    L_ik.r[i] = constraint_state.nt_H[i_b, i_d, j_d]
            for j_blk in range(k_blk):
                j_blk_lo = j_blk * TILE_DIM
                for j_d_ in range(TILE_DIM):
                    j_d = func_list_item(island_state.dofs_idx, j_blk_lo + j_d_, i_d_start, i_d_range_start, i_b)
                    col_i = gs.qd_float(0.0)
                    if tid < n_dofs_i_blk:
                        col_i = constraint_state.nt_H[i_b, i_d, j_d]
                    col_k = constraint_state.nt_H[i_b, k_d, j_d]
                    L_ik -= qd.outer(col_i, col_k)
            L_kk.solve_triangular_(L_ik)
            if tid < n_dofs_i_blk:
                for i in qd.static(range(TILE_DIM)):
                    j_d = func_list_item(island_state.dofs_idx, k_blk_lo + i, i_d_start, i_d_range_start, i_b)
                    constraint_state.nt_H[i_b, i_d, j_d] = L_ik.r[i]
    if is_indefinite:
        if tid == 0:
            constraint_state.island.is_factor_shifted[i_island, i_b] = True
            constraint_state.has_indefinite_island[None] = 1
    else:
        if tid == 0:
            constraint_state.island.is_factor_shifted[i_island, i_b] = False
        qd.simt.block.sync()

        # Triangular solve L L^T x = rhs -> out, reading L from nt_H with out as the working vector. The TILE_DIM
        # threads stripe each row's dot product and lane 0 writes the solved entry.
        for i_chunk_ in range((n_dofs + TILE_DIM - 1) // TILE_DIM):
            j_d_ = i_chunk_ * TILE_DIM + tid
            if j_d_ < n_dofs:
                j_d = func_list_item(island_state.dofs_idx, j_d_, i_d_start, i_d_range_start, i_b)
                val = rhs[j_d, i_b]
                if qd.static(rigid_config.enable_jacobi_equilibration):
                    val *= constraint_state.nt_jacobi[j_d, i_b]
                out[j_d, i_b] = val
        qd.simt.block.sync()
        for i_d_ in range(n_dofs):
            i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
            dot = gs.qd_float(0.0)
            for j_chunk_ in range((i_d_ + TILE_DIM - 1) // TILE_DIM):
                j_d_ = j_chunk_ * TILE_DIM + tid
                if j_d_ < i_d_:
                    j_d = func_list_item(island_state.dofs_idx, j_d_, i_d_start, i_d_range_start, i_b)
                    dot += constraint_state.nt_H[i_b, i_d, j_d] * out[j_d, i_b]
            dot = su.qd_block_sum(dot, LOG2_TILE_DIM)
            if tid == 0:
                out[i_d, i_b] = (out[i_d, i_b] - dot) / constraint_state.nt_H[i_b, i_d, i_d]
            qd.simt.block.sync()
        for i_d_rev_ in range(n_dofs):
            i_d_ = n_dofs - 1 - i_d_rev_
            i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
            dot = gs.qd_float(0.0)
            for j_chunk_ in range((n_dofs - i_d_ - 1 + TILE_DIM - 1) // TILE_DIM):
                j_d_ = i_d_ + 1 + j_chunk_ * TILE_DIM + tid
                if j_d_ < n_dofs:
                    j_d = func_list_item(island_state.dofs_idx, j_d_, i_d_start, i_d_range_start, i_b)
                    dot += constraint_state.nt_H[i_b, j_d, i_d] * out[j_d, i_b]
            dot = su.qd_block_sum(dot, LOG2_TILE_DIM)
            if tid == 0:
                out[i_d, i_b] = (out[i_d, i_b] - dot) / constraint_state.nt_H[i_b, i_d, i_d]
            qd.simt.block.sync()
        if qd.static(rigid_config.enable_jacobi_equilibration):
            for i_chunk_ in range((n_dofs + TILE_DIM - 1) // TILE_DIM):
                j_d_ = i_chunk_ * TILE_DIM + tid
                if j_d_ < n_dofs:
                    j_d = func_list_item(island_state.dofs_idx, j_d_, i_d_start, i_d_range_start, i_b)
                    out[j_d, i_b] = out[j_d, i_b] * constraint_state.nt_jacobi[j_d, i_b]
            qd.simt.block.sync()


@qd.func
def func_hessian_assemble_block_per_island(
    i_b: int,
    i_island: int,
    tid: int,
    sh_hess: qd.template(),
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    block_dim: qd.template(),
    row_tile: qd.template(),
):
    """Assemble the Hessian block M + J.T @ D @ J of island i_island into nt_H by the block_dim lanes of a block.

    Every lane owns entries of the block's lower triangle at the island's global dof rows and columns, the dofs and rows
    indexed directly in a single-island scene (whose lists are the identity), by offset where the island's list holds
    consecutive dofs (see dof_range_start in IslandState) and read from the list otherwise. The mass block is written
    first, then active rows are compacted in row order within each tile. Each staged Jacobian row is scaled by the
    square root of its weight.

    Under Jacobi equilibration the block is scaled to unit diagonal afterwards, see nt_jacobi in constraint/data.py.
    """
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n_dofs = constraint_state.nt_H.shape[1]
    i_d_start = island_state.dof_slices.start[i_island, i_b]
    i_d_range_start = island_state.dof_range_start[i_island, i_b]
    i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
    n_rows = constraint_state.island.row_slices.n_items[i_island, i_b]
    n_entries = n_dofs * (n_dofs + 1) // 2
    for i_chunk_ in range((n_entries + block_dim - 1) // block_dim):
        i_flat = i_chunk_ * block_dim + tid
        if i_flat < n_entries:
            i_d_, j_d_ = func_linear_to_lower_tri(i_flat)
            i_d, j_d = i_d_, j_d_
            if qd.static(not rigid_config.is_single_island):
                i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                j_d = func_list_item(island_state.dofs_idx, j_d_, i_d_start, i_d_range_start, i_b)
            constraint_state.nt_H[i_b, i_d, j_d] = rigid_info.mass_mat[i_d, j_d, i_b]
    for i_chunk_ in range((n_rows + row_tile - 1) // row_tile):
        i_row_chunk_start = i_chunk_ * row_tile
        n_rows_chunk = qd.min(row_tile, n_rows - i_row_chunk_start)
        qd.simt.block.sync()
        i_row = 0
        is_active = 0
        if tid < n_rows_chunk:
            i_row_ = i_row_chunk_start + tid
            i_row = i_row_start + i_row_
            if qd.static(not rigid_config.is_single_island):
                i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
            is_active = constraint_state.is_active[i_row, i_b]
        n_active_incl, n_active_chunk = su.qd_block_scan(is_active)
        if is_active:
            sh_hess.rows_idx[n_active_incl - 1] = i_row
            sh_hess.weights[n_active_incl - 1] = qd.sqrt(constraint_state.efc_D[i_row, i_b])
        if tid == row_tile - 1:
            sh_hess.scan[0] = n_active_chunk
        qd.simt.block.sync()
        n_rows_staged = sh_hess.scan[0]
        if n_rows_staged > 0:
            for j_chunk_ in range((n_rows_staged * n_dofs + block_dim - 1) // block_dim):
                i_flat = j_chunk_ * block_dim + tid
                if i_flat < n_rows_staged * n_dofs:
                    i_row_ = i_flat // n_dofs
                    i_d_ = i_flat % n_dofs
                    i_row = sh_hess.rows_idx[i_row_]
                    i_d = i_d_
                    if qd.static(not rigid_config.is_single_island):
                        i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                    weight = sh_hess.weights[i_row_]
                    sh_hess.jac[i_row_, i_d_] = constraint_state.jac[i_row, i_d, i_b] * weight
            qd.simt.block.sync()
            for j_chunk_ in range((n_entries + block_dim - 1) // block_dim):
                i_flat = j_chunk_ * block_dim + tid
                if i_flat < n_entries:
                    i_d_, j_d_ = func_linear_to_lower_tri(i_flat)
                    contrib = gs.qd_float(0.0)
                    for i_row_ in range(n_rows_staged):
                        contrib = contrib + sh_hess.jac[i_row_, i_d_] * sh_hess.jac[i_row_, j_d_]
                    i_d, j_d = i_d_, j_d_
                    if qd.static(not rigid_config.is_single_island):
                        i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                        j_d = func_list_item(island_state.dofs_idx, j_d_, i_d_start, i_d_range_start, i_b)
                    constraint_state.nt_H[i_b, i_d, j_d] = constraint_state.nt_H[i_b, i_d, j_d] + contrib
    if qd.static(rigid_config.enable_jacobi_equilibration):
        qd.simt.block.sync()
        for i_chunk_ in range((n_dofs + block_dim - 1) // block_dim):
            i_d_ = i_chunk_ * block_dim + tid
            if i_d_ < n_dofs:
                i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                hess_diag = constraint_state.nt_H[i_b, i_d, i_d]
                scale = gs.qd_float(1.0)
                if hess_diag > 0.0:
                    scale = 1.0 / qd.sqrt(hess_diag)
                constraint_state.nt_jacobi[i_d, i_b] = scale
        qd.simt.block.sync()
        for i_chunk_ in range((n_entries + block_dim - 1) // block_dim):
            i_flat = i_chunk_ * block_dim + tid
            if i_flat < n_entries:
                i_d_, j_d_ = func_linear_to_lower_tri(i_flat)
                i_d, j_d = i_d_, j_d_
                if qd.static(not rigid_config.is_single_island):
                    i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                    j_d = func_list_item(island_state.dofs_idx, j_d_, i_d_start, i_d_range_start, i_b)
                constraint_state.nt_H[i_b, i_d, j_d] = (
                    constraint_state.nt_H[i_b, i_d, j_d]
                    * constraint_state.nt_jacobi[i_d, i_b]
                    * constraint_state.nt_jacobi[j_d, i_b]
                )


@qd.func
def func_hessian_patch_block_per_island(
    i_b: int,
    i_island: int,
    tid: int,
    sh_hess: qd.template(),
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    block_dim: qd.template(),
    row_tile: qd.template(),
):
    """Patch the maintained Hessian block of island i_island with its flipped rows, by the block_dim lanes of a block.

    The J^T D J of a row whose active state flipped since the previous iteration is added where the row turned active
    and subtracted where it turned inactive. The flipped rows are listed first, in row order, in the island's own
    slice of incr_changed_idx: the lanes stride over the island's rows in chunks, each chunk ranked by a prefix sum over
    the flip flags, per subgroup then across the subgroups through sh_hess.scan (one slot per subgroup). The list is
    then taken row_tile rows at a time: the rows are staged dense over the island's dofs in sh_hess.jac and their D,
    signed by their flip, in sh_hess.weights, once for every lower-triangle entry, and every lane accumulates the deltas
    of one entry over the rows of the tile and adds the sum once. The deltas ride the scale the block was assembled with
    under Jacobi equilibration, see nt_jacobi in constraint/data.py.
    """
    SUBGROUP_DIM = qd.static(32)
    N_SUBGROUPS = qd.static(block_dim // SUBGROUP_DIM)
    i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
    n_rows = constraint_state.island.row_slices.n_items[i_island, i_b]
    n_changed = 0
    for i_chunk_ in range((n_rows + block_dim - 1) // block_dim):
        i_row_ = i_chunk_ * block_dim + tid
        i_row = -1
        is_flipped = 0
        if i_row_ < n_rows:
            i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
            if constraint_state.is_active[i_row, i_b] ^ constraint_state.was_active[i_row, i_b]:
                is_flipped = 1
        n_flipped_incl, _ = su.qd_block_scan(is_flipped)
        if tid % SUBGROUP_DIM == SUBGROUP_DIM - 1:
            sh_hess.scan[tid // SUBGROUP_DIM] = n_flipped_incl
        qd.simt.block.sync()
        i_row_changed_ = n_changed + n_flipped_incl - 1
        n_flipped_chunk = 0
        for i_sub in qd.static(range(N_SUBGROUPS)):
            if i_sub < tid // SUBGROUP_DIM:
                i_row_changed_ = i_row_changed_ + sh_hess.scan[i_sub]
            n_flipped_chunk = n_flipped_chunk + sh_hess.scan[i_sub]
        if is_flipped == 1:
            constraint_state.incr_changed_idx[i_row_start + i_row_changed_, i_b] = i_row
        n_changed = n_changed + n_flipped_chunk
        qd.simt.block.sync()
    if n_changed > 0:
        n_dofs = island_state.dof_slices.n_items[i_island, i_b]
        i_d_start = island_state.dof_slices.start[i_island, i_b]
        i_d_range_start = island_state.dof_range_start[i_island, i_b]
        # One entry per lane, its delta summed over the rows of a tile and added once: a row-by-row accumulation into
        # nt_H would round each entry differently. The dofs are read through the island's list, by offset where they
        # are one run (see func_list_item).
        n_entries = n_dofs * (n_dofs + 1) // 2
        for i_chunk_ in range((n_changed + row_tile - 1) // row_tile):
            n_rows_staged = qd.min(row_tile, n_changed - i_chunk_ * row_tile)
            qd.simt.block.sync()
            if tid < n_rows_staged:
                i_row = constraint_state.incr_changed_idx[i_row_start + i_chunk_ * row_tile + tid, i_b]
                sh_hess.rows_idx[tid] = i_row
                weight = constraint_state.efc_D[i_row, i_b]
                if not constraint_state.is_active[i_row, i_b]:
                    weight = -weight
                sh_hess.weights[tid] = weight
            qd.simt.block.sync()
            for j_chunk_ in range((n_rows_staged * n_dofs + block_dim - 1) // block_dim):
                i_flat = j_chunk_ * block_dim + tid
                if i_flat < n_rows_staged * n_dofs:
                    i_row_ = i_flat // n_dofs
                    i_d_ = i_flat % n_dofs
                    i_row = sh_hess.rows_idx[i_row_]
                    i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                    sh_hess.jac[i_row_, i_d_] = constraint_state.jac[i_row, i_d, i_b]
            qd.simt.block.sync()
            for j_chunk_ in range((n_entries + block_dim - 1) // block_dim):
                i_flat = j_chunk_ * block_dim + tid
                if i_flat < n_entries:
                    i_d_, j_d_ = func_linear_to_lower_tri(i_flat)
                    i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                    j_d = func_list_item(island_state.dofs_idx, j_d_, i_d_start, i_d_range_start, i_b)
                    delta = gs.qd_float(0.0)
                    for i_row_ in range(n_rows_staged):
                        delta = delta + sh_hess.weights[i_row_] * sh_hess.jac[i_row_, i_d_] * sh_hess.jac[i_row_, j_d_]
                    # Most entries of an island of several bodies couple dofs that no staged row holds together
                    if delta != 0.0:
                        if qd.static(rigid_config.enable_jacobi_equilibration):
                            delta = delta * constraint_state.nt_jacobi[i_d, i_b] * constraint_state.nt_jacobi[j_d, i_b]
                        constraint_state.nt_H[i_b, i_d, j_d] = constraint_state.nt_H[i_b, i_d, j_d] + delta


@qd.func
def func_island_hessian_assemble_above_cap(
    island_state: IslandState, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Assemble the Hessian block of every island above the last tile cap into nt_H.

    Its factor runs in place (see func_factor_solve_above_cap_per_island), so it consumes the block, which the graph
    assembles anew in every iteration.
    """
    N_CLASSES = qd.static(len(island_tile_caps(rigid_config.island_tile_cap_first, rigid_config.island_tile_cap_last)))
    LAST_CAP = qd.static(rigid_config.island_tile_cap_last)
    # These islands are sparse in row supports (jac_n_dofs << n_dofs). Each thread owns one row i_d of nt_H and walks
    # its island's active rows in ascending order: coalesced jac reads, zero atomics, and deterministic accumulation
    # independent of GPU thread scheduling.
    B = constraint_state.nt_H.shape[0]
    n_dofs_total = constraint_state.nt_H.shape[1]

    qd.loop_config(name="island_hessian_above_cap_assemble")
    for i_d, i_b in qd.ndrange(
        n_dofs_total,
        B,
        axes=qd.static((1, 0) if rigid_config.enable_cooperative_constraint_kernels else None),
    ):
        if i_d == 0 and i_b == 0:
            constraint_state.has_indefinite_island[None] = 0
        has_last_class = True
        if qd.static(not rigid_config.is_single_island):
            has_last_class = constraint_state.island.factor_worklist_n_islands[N_CLASSES - 1] > 0
        if has_last_class and constraint_state.n_rows[i_b] > 0 and constraint_state.is_improved[i_b]:
            i_island = 0
            if qd.static(not rigid_config.is_single_island):
                i_island = island_state.dofs_island_idx[i_d, i_b]
            if i_island >= 0 and constraint_state.island.is_improved[i_island, i_b]:
                n_dofs_island = n_dofs_total
                if qd.static(not rigid_config.is_single_island):
                    n_dofs_island = island_state.dof_slices.n_items[i_island, i_b]
                is_tree = func_is_tree_island(i_island, i_b, constraint_state, rigid_config)
                if n_dofs_island > LAST_CAP and not is_tree:
                    i_d_slot = i_d
                    i_d_start = 0
                    i_d_range_start = 0
                    i_row_start = 0
                    n_rows_island = constraint_state.n_rows[i_b]
                    if qd.static(not rigid_config.is_single_island):
                        i_d_slot = island_state.dofs_slot_idx[i_d, i_b]
                        i_d_start = island_state.dof_slices.start[i_island, i_b]
                        i_d_range_start = island_state.dof_range_start[i_island, i_b]
                        i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
                        n_rows_island = constraint_state.island.row_slices.n_items[i_island, i_b]
                    for j_d_ in range(i_d_slot + 1):
                        j_d = j_d_
                        if qd.static(not rigid_config.is_single_island):
                            j_d = func_list_item(island_state.dofs_idx, j_d_, i_d_start, i_d_range_start, i_b)
                        constraint_state.nt_H[i_b, i_d, j_d] = rigid_info.mass_mat[i_d, j_d, i_b]
                    for i_row_ in range(n_rows_island):
                        i_row = i_row_start + i_row_
                        if qd.static(not rigid_config.is_single_island):
                            i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
                        if constraint_state.is_active[i_row, i_b]:
                            j_i = constraint_state.jac[i_row, i_d, i_b]
                            if j_i != 0.0:
                                w = j_i * constraint_state.efc_D[i_row, i_b]
                                n_dofs_row = constraint_state.jac_n_dofs[i_row, i_b]
                                for k_d_ in range(n_dofs_row):
                                    j_d = constraint_state.jac_dofs_idx[i_row, k_d_, i_b]
                                    j_slot = j_d
                                    if qd.static(not rigid_config.is_single_island):
                                        j_slot = island_state.dofs_slot_idx[j_d, i_b]
                                    if j_slot <= i_d_slot:
                                        constraint_state.nt_H[i_b, i_d, j_d] = (
                                            constraint_state.nt_H[i_b, i_d, j_d]
                                            + w * constraint_state.jac[i_row, j_d, i_b]
                                        )
                    if qd.static(rigid_config.enable_jacobi_equilibration):
                        hess_diag = constraint_state.nt_H[i_b, i_d, i_d]
                        scale = gs.qd_float(1.0)
                        if hess_diag > 0.0:
                            scale = 1.0 / qd.sqrt(hess_diag)
                        constraint_state.nt_jacobi[i_d, i_b] = scale

    if qd.static(rigid_config.enable_jacobi_equilibration):
        qd.loop_config(name="island_hessian_above_cap_jacobi_scale")
        for i_d, i_b in qd.ndrange(n_dofs_total, B, axes=qd.static(eoa(constraint_state.nt_jacobi))):
            has_last_class = True
            if qd.static(not rigid_config.is_single_island):
                has_last_class = constraint_state.island.factor_worklist_n_islands[N_CLASSES - 1] > 0
            if has_last_class and constraint_state.n_rows[i_b] > 0 and constraint_state.is_improved[i_b]:
                i_island = 0
                if qd.static(not rigid_config.is_single_island):
                    i_island = island_state.dofs_island_idx[i_d, i_b]
                if i_island >= 0 and constraint_state.island.is_improved[i_island, i_b]:
                    n_dofs_island = n_dofs_total
                    if qd.static(not rigid_config.is_single_island):
                        n_dofs_island = island_state.dof_slices.n_items[i_island, i_b]
                    is_tree = func_is_tree_island(i_island, i_b, constraint_state, rigid_config)
                    if n_dofs_island > LAST_CAP and not is_tree:
                        scale_i = constraint_state.nt_jacobi[i_d, i_b]
                        i_d_slot = i_d
                        i_d_start = 0
                        i_d_range_start = 0
                        if qd.static(not rigid_config.is_single_island):
                            i_d_slot = island_state.dofs_slot_idx[i_d, i_b]
                            i_d_start = island_state.dof_slices.start[i_island, i_b]
                            i_d_range_start = island_state.dof_range_start[i_island, i_b]
                        for j_d_ in range(i_d_slot + 1):
                            j_d = j_d_
                            if qd.static(not rigid_config.is_single_island):
                                j_d = func_list_item(island_state.dofs_idx, j_d_, i_d_start, i_d_range_start, i_b)
                            constraint_state.nt_H[i_b, i_d, j_d] = (
                                constraint_state.nt_H[i_b, i_d, j_d] * scale_i * constraint_state.nt_jacobi[j_d, i_b]
                            )


@qd.func
def func_island_hessian_assemble_all(
    island_state: IslandState, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Assemble the Hessian block of every dense island into nt_H ahead of the tiled factor.

    One block of BLOCK_DIM lanes per slot of the work-list the factor reads (func_hessian_assemble_block_per_island).
    The slot count is the static bound on the island count, so the launch shape is fixed for CUDA-graph capture and a
    block whose slot is past its class's current list exits at once.
    """
    N_CLASSES = qd.static(len(island_tile_caps(rigid_config.island_tile_cap_first, rigid_config.island_tile_cap_last)))
    LAST_CAP = qd.static(rigid_config.island_tile_cap_last)
    BLOCK_DIM = qd.static(128)
    ROW_TILE = qd.static(32)
    # A single-island scene launches one block per env, for its island 0 (see func_island_tiled_factor_solve_all). The
    # tensor is picked at compile time, a kernel-scope variable assigned twice costing a serial launch.
    if qd.static(not (rigid_config.is_single_island and rigid_config.has_island_above_tile_cap)):
        n_slots = (
            constraint_state.nt_H
            if qd.static(rigid_config.is_single_island)
            else constraint_state.island.factor_worklist_env_idx
        ).shape[0]
        qd.loop_config(name="island_hessian_assemble", block_dim=BLOCK_DIM)
        for i_slot, tid in qd.ndrange(n_slots, BLOCK_DIM):
            if i_slot == 0 and tid == 0:
                constraint_state.has_indefinite_island[None] = 0
            sh_hess = qd.Struct(
                jac=qd.simt.block.SharedArray((ROW_TILE, LAST_CAP), gs.qd_float),
                rows_idx=qd.simt.block.SharedArray((ROW_TILE,), gs.qd_int),
                weights=qd.simt.block.SharedArray((ROW_TILE,), gs.qd_float),
                scan=qd.simt.block.SharedArray((BLOCK_DIM // 32,), gs.qd_int),
            )
            i_b, i_island, is_iterating = func_read_factor_worklist(
                i_slot, island_state, constraint_state, rigid_config, is_above_cap=False
            )
            if is_iterating:
                func_hessian_assemble_block_per_island(
                    i_b,
                    i_island,
                    tid,
                    sh_hess,
                    island_state,
                    constraint_state,
                    rigid_info,
                    rigid_config,
                    BLOCK_DIM,
                    ROW_TILE,
                )
    if qd.static(rigid_config.has_island_above_tile_cap):
        func_island_hessian_assemble_above_cap(island_state, constraint_state, rigid_info, rigid_config)


@qd.func
def func_factor_solve_above_cap_all(
    rhs: qd.Tensor,
    out: qd.Tensor,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Factor and solve every island above the last tile cap, one block each.

    They factor in nt_H in a launch of their own, which holds no shared memory, so that they reserve no tile of the last
    class and maintain a high occupancy.
    """
    N_CLASSES = qd.static(len(island_tile_caps(rigid_config.island_tile_cap_first, rigid_config.island_tile_cap_last)))
    LAST_CAP = qd.static(rigid_config.island_tile_cap_last)
    TILE_DIM = qd.static(cholesky_tile_size_for(LAST_CAP))
    # See func_island_tiled_factor_solve_all
    max_islands_per_class = (
        constraint_state.nt_H
        if qd.static(rigid_config.is_single_island)
        else constraint_state.island.factor_worklist_env_idx
    ).shape[0] // qd.static(1 if rigid_config.is_single_island else N_CLASSES)
    qd.loop_config(name="island_above_cap_factor_solve", block_dim=TILE_DIM)
    for i_work_, tid in qd.ndrange(max_islands_per_class, TILE_DIM):
        i_slot = i_work_
        if qd.static(not rigid_config.is_single_island):
            i_slot = (N_CLASSES - 1) * max_islands_per_class + i_work_
        i_b, i_island, is_iterating = func_read_factor_worklist(
            i_slot, island_state, constraint_state, rigid_config, is_above_cap=True
        )
        if is_iterating:
            func_factor_solve_above_cap_per_island(
                i_b,
                i_island,
                tid,
                rhs,
                out,
                island_state,
                constraint_state,
                rigid_info,
                rigid_config,
                qd.simt.Tile32x32 if qd.static(TILE_DIM == 32) else qd.simt.Tile16x16,
                TILE_DIM,
            )


@qd.func
def func_factor_solve_retry_all(
    rhs: qd.Tensor,
    out: qd.Tensor,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    write_L: bool,
):
    """Factor and solve again, with a diagonal shift, every island whose unshifted Cholesky hit a pivot breakdown.

    Keeping the shifted retry in a launch of its own isolates its register footprint from the hot factor kernels.
    """
    B = constraint_state.nt_H.shape[0]
    qd.loop_config(name="island_tiled_factor_solve_retry")
    for i_b in range(B):
        if constraint_state.has_indefinite_island[None] != 0:
            if constraint_state.n_rows[i_b] > 0 and constraint_state.is_improved[i_b]:
                n_islands = 1
                if qd.static(not rigid_config.is_single_island):
                    n_islands = island_state.n_islands[i_b]
                for i_island in range(n_islands):
                    if (
                        constraint_state.island.is_improved[i_island, i_b]
                        and constraint_state.island.is_factor_shifted[i_island, i_b]
                    ):
                        func_hessian_and_cholesky_factor_direct_per_island(
                            i_b, i_island, island_state, constraint_state, rigid_info, rigid_config, start_shifted=True
                        )
                        func_cholesky_solve_per_island(
                            i_b,
                            i_island,
                            rhs,
                            out,
                            island_state,
                            constraint_state,
                            rigid_config,
                        )
                        if not write_L:
                            func_hessian_direct_per_island(
                                i_b, i_island, island_state, constraint_state, rigid_info, rigid_config
                            )
                            constraint_state.island.is_factor_shifted[i_island, i_b] = False


@qd.func
def func_island_tiled_factor_solve_all(
    rhs: qd.Tensor,
    out: qd.Tensor,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    skip_above_cap: qd.template(),
    write_L: bool,
):
    """Factor and solve every island of the compact (env, island) work-list, one launch per island size class.

    Drives func_factor_solve_tiled_per_island over the Hessian blocks held in nt_H. The right-hand side is
    Ma - qf_smooth - qfrc_constraint for a Newton direction and the upstream acceleration gradient for the adjoint.
    write_L persists L in nt_H for incremental updates or iterative refinement. The graph factors anew on each pass.

    Every launch is a grid of one block of the class's tile size per slot of the class's work-list region, the static
    bound on its island count, so CUDA-graph capture sees a fixed launch and the hardware scheduler spreads the islands
    over the streaming multiprocessors. A block whose slot is past the list the partition build materialized exits at
    once. Each launch reserves the shared tile of its own class and sweeps the islands of that class alone, so the
    reservation of a launch follows the islands it factors instead of the largest island that could ever form. All the
    lanes of a block read the same work item, so n_rows/is_improved and the hibernation and contiguity branches are
    uniform and the per-island block.sync is well-formed."""
    TILE_CAPS = qd.static(island_tile_caps(rigid_config.island_tile_cap_first, rigid_config.island_tile_cap_last))
    N_CLASSES = qd.static(len(TILE_CAPS))
    # A single-island scene launches the last class alone, one block per env for its island 0, and skips the
    # work-list: the last cap is the env's dof count rounded up to the tile, or the shared-memory bound below it, and
    # the lower caps are its halvings, so the env's island is a last-class island. Every other scene launches every
    # class over its work-list region.
    # The tensor is picked at compile time and the list size read by the lanes, see func_island_hessian_assemble_all
    max_islands_per_class = (
        constraint_state.nt_H
        if qd.static(rigid_config.is_single_island)
        else constraint_state.island.factor_worklist_env_idx
    ).shape[0] // qd.static(1 if rigid_config.is_single_island else N_CLASSES)
    for i_class in qd.static(range(N_CLASSES)):
        if qd.static(
            (not rigid_config.is_single_island or i_class == N_CLASSES - 1)
            and not (rigid_config.is_single_island and rigid_config.has_island_above_tile_cap)
        ):
            MAX_DOFS = qd.static(TILE_CAPS[i_class])
            TILE_DIM = qd.static(cholesky_tile_size_for(MAX_DOFS))
            qd.loop_config(name="island_tiled_factor_solve", block_dim=TILE_DIM)
            for i_work_, tid in qd.ndrange(max_islands_per_class, TILE_DIM):
                sh_L = qd.simt.block.SharedArray(qd.static(cholesky_packed_tile_shape(MAX_DOFS, TILE_DIM)), gs.qd_float)
                # An island converged in the iterations keeps its factor and solve; a hibernated one is off the lists
                # (see func_append_factor_worklist_per_island in constraint/island.py)
                i_slot = i_class * max_islands_per_class + i_work_
                i_b, i_island, is_iterating = func_read_factor_worklist(
                    i_slot, island_state, constraint_state, rigid_config, is_above_cap=False
                )
                if is_iterating:
                    func_stage_hessian_per_island(
                        i_b,
                        i_island,
                        tid,
                        sh_L,
                        island_state,
                        constraint_state,
                        rigid_config,
                        qd.simt.Tile32x32 if qd.static(TILE_DIM == 32) else qd.simt.Tile16x16,
                        TILE_DIM,
                        MAX_DOFS,
                    )
                    func_factor_solve_tiled_per_island(
                        i_b,
                        i_island,
                        tid,
                        gs.qd_float(0.0),
                        sh_L,
                        rhs,
                        out,
                        island_state,
                        constraint_state,
                        rigid_info,
                        rigid_config,
                        qd.simt.Tile32x32 if qd.static(TILE_DIM == 32) else qd.simt.Tile16x16,
                        TILE_DIM,
                        MAX_DOFS,
                        write_L,
                    )

    if qd.static(not skip_above_cap and rigid_config.has_island_above_tile_cap):
        func_factor_solve_above_cap_all(rhs, out, island_state, constraint_state, rigid_info, rigid_config)
    func_factor_solve_retry_all(rhs, out, island_state, constraint_state, rigid_info, rigid_config, write_L)


@qd.func
def func_cholesky_factor_direct_per_island(
    i_b: int,
    i_island: int,
    diag_shift: float,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
) -> bool:
    """Compute the Cholesky factorization L of the Hessian block H = L @ L.T of island i_island in place, at its
    global DOF rows/cols of nt_H[i_b], returning whether any pivot cancelled below the breakdown threshold.

    Beware the Hessian matrix is re-purposed to store its Cholesky factorization to spare memory resources. Only
    the lower triangular part is updated, because the Hessian matrix is symmetric. A single-island scene indexes its
    dofs directly, its island holding every dof in order, except on the skyline path, which reorders them. A positive
    diag_shift scales each diagonal entry by (1 + diag_shift) before factoring.
    """
    EPS = rigid_info.EPS[None]

    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n_dofs = constraint_state.nt_H.shape[1]
    i_d_start = island_state.dof_slices.start[i_island, i_b]
    # Factor the island's block in place at its global DOF rows/cols (dofs_idx is ascending, so all accesses below
    # stay in the lower triangle). The factorization is confined to each row's skyline envelope
    # (dofs_envelope_col_start): a row's columns below its envelope start are structurally zero and fill-in stays
    # within the envelope, so a large island factors as a band instead of densely.
    is_indefinite = False
    for i_d_ in range(n_dofs):
        i_d = i_d_
        if qd.static(not rigid_config.is_single_island or rigid_config.sparse_solve):
            i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
        j_d_start = constraint_state.island.dofs_envelope_col_start[i_d_start + i_d_, i_b]
        hess_diag = constraint_state.nt_H[i_b, i_d, i_d]
        if diag_shift > 0.0:
            hess_diag = hess_diag * (1.0 + diag_shift)
        pivot_sq = hess_diag
        for j_d_ in range(j_d_start, i_d_):
            j_d = j_d_
            if qd.static(not rigid_config.is_single_island or rigid_config.sparse_solve):
                j_d = island_state.dofs_idx[i_d_start + j_d_, i_b]
            pivot_sq = pivot_sq - constraint_state.nt_H[i_b, i_d, j_d] ** 2
        # Abort without flooring when a pivot cancels below EPS * max(H_ii, EPS); the caller retries with a shift.
        # Writing 0.0 on the failed diagonal matches GPU's cholesky_(0.0) if all retries ever fail on corrupt input.
        pivot_tol = EPS * qd.max(hess_diag, EPS)
        if not (pivot_sq > pivot_tol):
            is_indefinite = True
            constraint_state.nt_H[i_b, i_d, i_d] = gs.qd_float(0.0)
            break
        diag_val = qd.sqrt(pivot_sq)
        constraint_state.nt_H[i_b, i_d, i_d] = diag_val
        pivot_inv = 1.0 / diag_val
        # Only rows whose envelope reaches column i_d can be nonzero there
        j_d_end = n_dofs
        if qd.static(rigid_config.sparse_solve):
            j_d_end = constraint_state.island.dofs_envelope_row_last[i_d_start + i_d_, i_b] + 1
        for j_d_ in range(i_d_ + 1, j_d_end):
            k_d_start = constraint_state.island.dofs_envelope_col_start[i_d_start + j_d_, i_b]
            if k_d_start <= i_d_:
                j_d = j_d_
                if qd.static(not rigid_config.is_single_island or rigid_config.sparse_solve):
                    j_d = island_state.dofs_idx[i_d_start + j_d_, i_b]
                dot = gs.qd_float(0.0)
                for k_d_ in range(qd.max(j_d_start, k_d_start), i_d_):
                    k_d = k_d_
                    if qd.static(not rigid_config.is_single_island or rigid_config.sparse_solve):
                        k_d = island_state.dofs_idx[i_d_start + k_d_, i_b]
                    dot = dot + (constraint_state.nt_H[i_b, j_d, k_d] * constraint_state.nt_H[i_b, i_d, k_d])
                constraint_state.nt_H[i_b, j_d, i_d] = (constraint_state.nt_H[i_b, j_d, i_d] - dot) * pivot_inv
    return is_indefinite


@qd.data_oriented
class NoExtraHessian:
    """Default empty extra-Hessian hook for direct per-island Cholesky factorization."""

    has_extra_hessian = False

    @qd.func
    def func_add_island_hessian_per_island(
        self,
        i_b: int,
        i_island: int,
        island_state: IslandState,
        constraint_state: ConstraintState,
        rigid_config: qd.template(),
    ):
        pass


NO_EXTRA_HESSIAN = NoExtraHessian()


@qd.func
def func_hessian_and_cholesky_factor_direct_per_island(
    i_b: int,
    i_island: int,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    reuse_cone_free: qd.template() = False,
    is_hessian_assembled: qd.template() = False,
    start_shifted: qd.template() = False,
    extra_hessian: qd.template() = NO_EXTRA_HESSIAN,
):
    """Assemble and factor one island's Hessian block, retrying with a growing relative diagonal shift on pivot
    cancellation (see func_factor_solve_tiled_per_island)."""
    EPS = rigid_info.EPS[None]
    MAX_RETRIES = qd.static(11 if start_shifted else 12)
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        n_dofs = constraint_state.nt_H.shape[1]

    diag_shift = gs.qd_float(0.0)
    if qd.static(start_shifted):
        diag_shift = func_next_cholesky_shift(diag_shift, n_dofs, EPS)
    for i_retry in range(MAX_RETRIES):
        is_assemble_needed = True
        if qd.static(is_hessian_assembled):
            is_assemble_needed = i_retry > 0
        if is_assemble_needed:
            if qd.static(reuse_cone_free):
                func_copy_cone_free_hessian_per_island(i_b, i_island, island_state, constraint_state, save=False)
                func_add_cone_hessian_block_per_island(
                    i_b,
                    i_island,
                    island_state,
                    constraint_state,
                    rigid_config,
                    scale_by_jacobi=rigid_config.enable_jacobi_equilibration,
                )
            else:
                func_hessian_direct_per_island(i_b, i_island, island_state, constraint_state, rigid_info, rigid_config)
            if qd.static(extra_hessian.has_extra_hessian):
                extra_hessian.func_add_island_hessian_per_island(
                    i_b, i_island, island_state, constraint_state, rigid_config
                )
        is_indefinite = func_cholesky_factor_direct_per_island(
            i_b, i_island, diag_shift, island_state, constraint_state, rigid_info, rigid_config
        )
        if not is_indefinite:
            break
        diag_shift = func_next_cholesky_shift(diag_shift, n_dofs, EPS)
    constraint_state.island.is_factor_shifted[i_island, i_b] = diag_shift > 0.0


@qd.func
def func_hessian_and_cholesky_factor_direct_per_env(
    i_b: int,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    compute_envelope: qd.template() = False,
    extra_hessian: qd.template() = NO_EXTRA_HESSIAN,
):
    # Combined Hessian build + Cholesky factor of every island of one env. compute_envelope sets each island's
    # structural skyline envelope first (callers do this once per step, then leave it False). An island standing
    # still (asleep, or converged in the iterations) keeps its factor.
    for i_island in range(island_state.n_islands[i_b]):
        if constraint_state.island.is_improved[i_island, i_b] and not func_is_tree_island(
            i_island, i_b, constraint_state, rigid_config
        ):
            if qd.static(compute_envelope):
                func_compute_envelope_per_island(
                    i_b, i_island, island_state, constraint_state, rigid_info, rigid_config
                )
            func_hessian_and_cholesky_factor_direct_per_island(
                i_b,
                i_island,
                island_state,
                constraint_state,
                rigid_info,
                rigid_config,
                extra_hessian=extra_hessian,
            )


@qd.func
def func_hessian_and_cholesky_factor_direct(
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    compute_envelope: qd.template() = False,
    extra_hessian: qd.template() = NO_EXTRA_HESSIAN,
):
    """Assemble and factor the Hessian block of every island still iterating, over the flat (env, island) grid.

    compute_envelope computes each island's structural skyline envelope before factoring; it is structural, so callers
    set it once per step (kernel_solve_init) and leave it False for the per-iteration re-factorizations.
    """
    B = constraint_state.nt_H.shape[0]

    # The block-diagonal Hessian factors per island; spread the islands across the (env, island) grid so they run
    # concurrently rather than serially within each env. max_islands bounds the per-env island count (at most one
    # island per tree); the guard skips the unused tail.
    max_islands = island_state.dof_slices.start.shape[0]
    qd.loop_config(
        name="hess_cholesky_factor_direct_island",
        serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL),
        block_dim=32,
    )
    for i_b, i_island in qd.ndrange(B, max_islands):
        if i_island < island_state.n_islands[i_b]:
            if constraint_state.island.is_improved[i_island, i_b] and not func_is_tree_island(
                i_island, i_b, constraint_state, rigid_config
            ):
                if qd.static(compute_envelope):
                    func_compute_envelope_per_island(
                        i_b, i_island, island_state, constraint_state, rigid_info, rigid_config
                    )
                func_hessian_and_cholesky_factor_direct_per_island(
                    i_b,
                    i_island,
                    island_state,
                    constraint_state,
                    rigid_info,
                    rigid_config,
                    extra_hessian=extra_hessian,
                )


@qd.func
def func_apply_constraint_hessian_per_env(
    i_b: int,
    tid: int,
    p: qd.Tensor,
    Ap: qd.Tensor,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    n_lanes: qd.template(),
    has_rows: qd.template(),
):
    """Apply the pyramidal constraint Hessian `M + J^T diag(D * active) J` to DOF vector `p` of environment `i_b` across `n_lanes` lanes."""
    n_dofs = p.shape[0]
    for i_chunk_ in range((n_dofs + n_lanes - 1) // n_lanes):
        i_d = i_chunk_ * n_lanes + tid
        if i_d < n_dofs:
            ap_entry = gs.qd_float(0.0)
            for j_d in range(rigid_info.dofs_mass_block_start[i_d], rigid_info.dofs_mass_block_end[i_d]):
                ap_entry = ap_entry + rigid_info.mass_mat[i_d, j_d, i_b] * p[j_d, i_b]
            Ap[i_d, i_b] = ap_entry
    if qd.static(n_lanes > 1):
        qd.simt.block.sync()
    if qd.static(has_rows):
        # Walk rows sequentially with warp-parallel inner products so disjoint DOF writes stay atomic-free
        n_rows = constraint_state.n_rows[i_b]
        for i_row in range(n_rows):
            if constraint_state.is_active[i_row, i_b]:
                n_row_dofs = constraint_state.jac_n_dofs[i_row, i_b]
                jac_p_lane = gs.qd_float(0.0)
                for i_chunk_ in range((n_row_dofs + n_lanes - 1) // n_lanes):
                    i_d_ = i_chunk_ * n_lanes + tid
                    if i_d_ < n_row_dofs:
                        i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                        jac_p_lane = jac_p_lane + constraint_state.jac[i_row, i_d, i_b] * p[i_d, i_b]
                jac_p = jac_p_lane
                if qd.static(n_lanes > 1):
                    jac_p = su.qd_block_sum(jac_p_lane)
                efc_D_jac_p = constraint_state.efc_D[i_row, i_b] * jac_p
                for i_chunk_ in range((n_row_dofs + n_lanes - 1) // n_lanes):
                    i_d_ = i_chunk_ * n_lanes + tid
                    if i_d_ < n_row_dofs:
                        i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                        Ap[i_d, i_b] = Ap[i_d, i_b] + constraint_state.jac[i_row, i_d, i_b] * efc_D_jac_p


@qd.func
def func_build_changed_row_list_per_env(i_b: int, constraint_state: ConstraintState):
    """Build a compact list of the rows whose active state changed.

    This reduces GPU thread divergence in the subsequent incremental Cholesky update by ensuring threads iterate
    only over rows that need processing, rather than branching over all rows.
    """
    n_changed = 0
    for i_row in range(constraint_state.n_rows[i_b]):
        if constraint_state.is_active[i_row, i_b] ^ constraint_state.was_active[i_row, i_b]:
            constraint_state.incr_changed_idx[n_changed, i_b] = i_row
            n_changed += 1
    constraint_state.n_incr_changed[i_b] = n_changed


@qd.func
def func_apply_rank1_dense_block(
    i_b: int, i_d_start: int, n_dofs: int, sign: float, constraint_state: ConstraintState, rigid_info: RigidInfo
) -> bool:
    """Apply one rank-1 update (sign +1) or downdate (sign -1) to the dense factor L of the dof block
    [i_d_start, i_d_start + n_dofs) in nt_H, every dof of an env holding one island.

    The working vector is pre-staged over the block's dofs in nt_vec at their global rows. Returns True on a
    non-positive downdate pivot. Shared by the active-set flip update (working vector jac * sqrt(D)) and the coupled
    cone update (block factor of the block staged one column at a time), so both maintain the dense factor through one
    code path.
    """
    EPS = rigid_info.EPS[None]
    is_degenerated = False
    for i_d_ in range(n_dofs):
        i_d = i_d_start + i_d_
        # Both thresholds are relative to the pivot they act on, whose units the working vector shares, so an update
        # counts as reaching a pivot, and a downdate as cancelling it, by the same fraction at any scene scale.
        L_ii = constraint_state.nt_H[i_b, i_d, i_d]
        if qd.abs(constraint_state.nt_vec[i_d, i_b]) > EPS * L_ii:
            L_ii_updated_sq = L_ii**2 + sign * constraint_state.nt_vec[i_d, i_b] ** 2
            if L_ii_updated_sq < EPS * L_ii**2:
                is_degenerated = True
                break
            L_ii_updated = qd.sqrt(L_ii_updated_sq)
            cos = L_ii_updated / L_ii
            cos_inv = 1 / cos
            sin = constraint_state.nt_vec[i_d, i_b] / L_ii
            constraint_state.nt_H[i_b, i_d, i_d] = L_ii_updated
            for j_d in range(i_d + 1, i_d_start + n_dofs):
                constraint_state.nt_H[i_b, j_d, i_d] = (
                    constraint_state.nt_H[i_b, j_d, i_d] + sin * constraint_state.nt_vec[j_d, i_b] * sign
                ) * cos_inv

            for j_d in range(i_d + 1, i_d_start + n_dofs):
                constraint_state.nt_vec[j_d, i_b] = (
                    constraint_state.nt_vec[j_d, i_b] * cos - sin * constraint_state.nt_H[i_b, j_d, i_d]
                )

    return is_degenerated


@qd.func
def func_rank1_flip_dense_block(
    i_b: int,
    i_row: int,
    i_d_start: int,
    n_dofs: int,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
) -> bool:
    """Fold the active-set flip of constraint row i_row into the dense factor of the dof block
    [i_d_start, i_d_start + n_dofs): the row's jac * sqrt(D) over the block's dofs, in scaled coordinates under Jacobi
    equilibration (see nt_jacobi in constraint/data.py), applied as a rank-1 update where the row turned active and a
    downdate where it turned inactive.

    Returns True on a non-positive downdate pivot.
    """
    sign = 1.0 if constraint_state.is_active[i_row, i_b] else -1.0
    efc_D_sqrt = qd.sqrt(constraint_state.efc_D[i_row, i_b])
    for i_d_ in range(n_dofs):
        i_d = i_d_start + i_d_
        vec = constraint_state.jac[i_row, i_d, i_b] * efc_D_sqrt
        if qd.static(rigid_config.enable_jacobi_equilibration):
            vec = vec * constraint_state.nt_jacobi[i_d, i_b]
        constraint_state.nt_vec[i_d, i_b] = vec
    return func_apply_rank1_dense_block(i_b, i_d_start, n_dofs, sign, constraint_state, rigid_info)


@qd.func
def func_hessian_and_cholesky_factor_incremental_dense_per_env(
    i_b: int, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
) -> bool:
    n_dofs = constraint_state.nt_H.shape[1]
    is_degenerated = False
    for i_row_ in range(constraint_state.n_incr_changed[i_b]):
        i_row = constraint_state.incr_changed_idx[i_row_, i_b]
        if func_rank1_flip_dense_block(i_b, i_row, 0, n_dofs, constraint_state, rigid_info, rigid_config):
            is_degenerated = True
    return is_degenerated


@qd.func
def func_apply_staged_rank_updates_per_island(
    i_b: int,
    i_island: int,
    i_d_min_: int,
    n_updates: int,
    signs,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
) -> bool:
    """Apply the staged rank-1 updates/downdates to the island's Cholesky block of L, in place in nt_H, in one sweep.

    The caller stages each update's working vector into nt_vec (slot-minor [i_d * hessian_rank_update_k + i_u]) and
    its sign (+1 update, -1 downdate) into signs, with i_d_min_ the smallest island-local support row across the
    staged vectors. This sweep is agnostic to the source: fused per-row J^T D J updates (one rank-1 each) or a
    contact's coupled second-order-cone block (staged as its block factor's columns). A rank-1 rotation at column
    i_d_ only reads state produced by earlier updates at that column and by its own rotations at earlier columns,
    so interleaving the updates per column is bit-identical to running them sequentially while visiting each L column
    once.

    Returns whether any downdate went indefinite, in which case the caller refactors the island directly (discarding the
    partially updated L).
    """
    EPS = rigid_info.EPS[None]
    i_d_start = island_state.dof_slices.start[i_island, i_b]
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n_dofs = constraint_state.nt_H.shape[1]

    is_degenerated = False
    for i_d_ in range(i_d_min_, n_dofs):
        i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
        i_u_start = i_d * rigid_config.hessian_rank_update_k
        # Diagonal phase: chain each update's rotation parameters through L_ii, in update order (the same value each
        # update would read had the previous ones fully completed - column-local state only).
        cos = qd.Vector.zero(gs.qd_float, rigid_config.hessian_rank_update_k)
        sin = qd.Vector.zero(gs.qd_float, rigid_config.hessian_rank_update_k)
        cos_inv = qd.Vector.zero(gs.qd_float, rigid_config.hessian_rank_update_k)
        is_rotated = qd.Vector.zero(gs.qd_int, rigid_config.hessian_rank_update_k)
        is_any_rotated = False
        L_ii = constraint_state.nt_H[i_b, i_d, i_d]
        for i_u in qd.static(range(rigid_config.hessian_rank_update_k)):
            if i_u < n_updates and not is_degenerated:
                vec_i = constraint_state.nt_vec[i_u_start + i_u, i_b]
                if qd.abs(vec_i) > EPS * L_ii:
                    L_ii_updated_sq = L_ii**2 + signs[i_u] * vec_i**2
                    if L_ii_updated_sq < EPS * L_ii**2:
                        is_degenerated = True
                    else:
                        L_ii_updated = qd.sqrt(L_ii_updated_sq)
                        cos_inv[i_u] = L_ii / L_ii_updated
                        cos[i_u] = L_ii_updated / L_ii
                        sin[i_u] = vec_i / L_ii
                        is_rotated[i_u] = 1
                        is_any_rotated = True
                        L_ii = L_ii_updated
        if is_degenerated:
            break
        constraint_state.nt_H[i_b, i_d, i_d] = L_ii
        # Row phase: apply the rotations of the updates to each coupled row, chaining L through them. Only rows whose
        # envelope reaches column i_d_ can couple, dofs_envelope_row_last bounding them, so a banded island sweeps its
        # bandwidth instead of every row below i_d_. A column that no update rotates leaves its rows as they are.
        if is_any_rotated:
            j_d_end = n_dofs
            if qd.static(rigid_config.sparse_solve):
                j_d_end = constraint_state.island.dofs_envelope_row_last[i_d_start + i_d_, i_b] + 1
            for j_d_ in range(i_d_ + 1, j_d_end):
                is_coupled = True
                if qd.static(rigid_config.sparse_solve):
                    is_coupled = constraint_state.island.dofs_envelope_col_start[i_d_start + j_d_, i_b] <= i_d_
                if is_coupled:
                    j_d = island_state.dofs_idx[i_d_start + j_d_, i_b]
                    j_u_start = j_d * rigid_config.hessian_rank_update_k
                    L_ji = constraint_state.nt_H[i_b, j_d, i_d]
                    for i_u in qd.static(range(rigid_config.hessian_rank_update_k)):
                        if is_rotated[i_u] == 1:
                            vec_j = constraint_state.nt_vec[j_u_start + i_u, i_b]
                            L_ji = (L_ji + signs[i_u] * sin[i_u] * vec_j) * cos_inv[i_u]
                            constraint_state.nt_vec[j_u_start + i_u, i_b] = cos[i_u] * vec_j - sin[i_u] * L_ji
                    constraint_state.nt_H[i_b, j_d, i_d] = L_ji
        for i_u in qd.static(range(rigid_config.hessian_rank_update_k)):
            if is_rotated[i_u] == 1:
                constraint_state.nt_vec[i_u_start + i_u, i_b] = gs.qd_float(0.0)
    return is_degenerated


@qd.func
def func_rank_k_update_per_island(
    i_b: int,
    i_island: int,
    n_updates: int,
    updates_row_idx,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
) -> bool:
    """Stage the flipped rows as per-row rank-1 J^T D J updates and apply them to the island's L.

    Each update's sign follows the row's active state (+1 turned active, -1 turned inactive), applied through
    func_apply_staged_rank_updates_per_island. nt_vec holds one working vector per update slot (slot-minor
    [i_d * hessian_rank_update_k + i_u]); the caller zeroes the island's entries once per attempt.
    """
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n_dofs = constraint_state.nt_H.shape[1]
    signs = qd.Vector.zero(gs.qd_float, rigid_config.hessian_rank_update_k)
    # Rows before the first support DOF of the updates hold an exact zero in every working vector, so the sweep starts
    # there.
    i_d_min_ = n_dofs
    for i_u in qd.static(range(rigid_config.hessian_rank_update_k)):
        if i_u < n_updates:
            i_row = updates_row_idx[i_u]
            signs[i_u] = 1.0 if constraint_state.is_active[i_row, i_b] else -1.0
            efc_D_sqrt = qd.sqrt(constraint_state.efc_D[i_row, i_b])
            for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                i_u_start = i_d * rigid_config.hessian_rank_update_k
                vec = constraint_state.jac[i_row, i_d, i_b] * efc_D_sqrt
                # Scaled coordinates, matching the maintained L; see nt_jacobi in constraint/data.py.
                if qd.static(rigid_config.enable_jacobi_equilibration):
                    vec = vec * constraint_state.nt_jacobi[i_d, i_b]
                constraint_state.nt_vec[i_u_start + i_u, i_b] = vec
                i_d_support_ = island_state.dofs_slot_idx[i_d, i_b]
                if i_d_support_ < i_d_min_:
                    i_d_min_ = i_d_support_
    return func_apply_staged_rank_updates_per_island(
        i_b, i_island, i_d_min_, n_updates, signs, island_state, constraint_state, rigid_info, rigid_config
    )


@qd.func
def func_factor_incremental_per_island(
    i_b: int,
    i_island: int,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
) -> bool:
    """Fold the active-set flips of island i_island into its Cholesky factor by fused rank-1 updates.

    The flipped rows are gathered into groups of hessian_rank_update_k, each applied as one column sweep over the
    island's dof list (see func_rank_k_update_per_island), whatever global dofs the island holds. Returns True on a
    degenerate downdate, the caller then refactoring the island directly.
    """
    i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
    n_rows = constraint_state.island.row_slices.n_items[i_island, i_b]
    i_d_start = island_state.dof_slices.start[i_island, i_b]
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n_dofs = constraint_state.nt_H.shape[1]
    for i_d_ in range(n_dofs):
        i_u_start = island_state.dofs_idx[i_d_start + i_d_, i_b] * rigid_config.hessian_rank_update_k
        for i_u in qd.static(range(rigid_config.hessian_rank_update_k)):
            constraint_state.nt_vec[i_u_start + i_u, i_b] = gs.qd_float(0.0)
    is_degenerated = False
    updates_row_idx = qd.Vector.zero(gs.qd_int, rigid_config.hessian_rank_update_k)
    n_updates = 0
    for i_row_ in range(n_rows):
        i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
        if constraint_state.is_active[i_row, i_b] ^ constraint_state.was_active[i_row, i_b]:
            updates_row_idx[n_updates] = i_row
            n_updates = n_updates + 1
            if n_updates == rigid_config.hessian_rank_update_k:
                if func_rank_k_update_per_island(
                    i_b, i_island, n_updates, updates_row_idx, island_state, constraint_state, rigid_info, rigid_config
                ):
                    is_degenerated = True
                    break
                n_updates = 0
    if not is_degenerated and n_updates > 0:
        if func_rank_k_update_per_island(
            i_b, i_island, n_updates, updates_row_idx, island_state, constraint_state, rigid_info, rigid_config
        ):
            is_degenerated = True
    return is_degenerated


@qd.func
def func_cone_rank_update_per_island(
    i_b: int,
    i_island: int,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
) -> bool:
    """Maintain this island's coupled elliptic-cone contribution in the Cholesky factor L incrementally.

    A middle-zone contact contributes J_c^T H_c J_c, which varies with the residual each iteration, so this downdates
    the previous block and updates the current one. With H_c = L_c L_c^T, that block equals the sum of rank-1 terms
    w_j w_j^T with w_j = sum over rows i >= j of L_c[i][j] J_i. The previous w_j stage into slots [0, CONE_DIM) (-1)
    and the current into slots [CONE_DIM, 2 * CONE_DIM) (+1), applied by the shared rank sweep. Downdating first leaves
    the intermediate factor the well-conditioned cone-free system. cone_Jaref_prev holds the previous residuals, indexed
    by the cone row offset past the equality and frictionloss rows. Returns True on a degenerate downdate, so the
    caller refactors the island directly.
    """
    EPS = rigid_info.EPS[None]
    RANK = qd.static(rigid_config.hessian_rank_update_k)
    CONE_DIM = qd.static(rigid_config.rows_per_contact)
    qd.static_assert(
        RANK >= 2 * CONE_DIM, "the cone downdate + update stages 2 * rows_per_contact nt_vec slots per DOF"
    )
    ne = constraint_state.n_rows_equality[i_b]
    nef = ne + constraint_state.n_rows_frictionloss[i_b]
    n_rows_cone = constraint_state.n_rows_cone[i_b]
    i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
    n_rows = constraint_state.island.row_slices.n_items[i_island, i_b]
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n_dofs = constraint_state.nt_H.shape[1]

    signs = qd.Vector.zero(gs.qd_float, RANK)
    for i_u in qd.static(range(2 * CONE_DIM)):
        signs[i_u] = 2 * (i_u // CONE_DIM) - 1

    is_degenerated = False
    for i_row_ in range(n_rows):
        if not is_degenerated:
            i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
            if i_row >= nef and i_row < nef + n_rows_cone and (i_row - nef) % CONE_DIM == 0:
                i_cone_row = i_row - nef
                cone = _func_cone_head_load(i_row, i_b, constraint_state, rigid_config)
                zone, N, T = _func_cone_zone(cone.jaref, cone, rigid_config)
                rows_jaref_prev = qd.Vector.zero(gs.qd_float, CONE_DIM)
                for i in qd.static(range(CONE_DIM)):
                    rows_jaref_prev[i] = constraint_state.cone_Jaref_prev[i_cone_row + i, i_b]
                zone_prev, N_prev, T_prev = _func_cone_zone(rows_jaref_prev, cone, rigid_config)

                if zone == 2 or zone_prev == 2:
                    cone_L = _func_cone_block_chol(cone.jaref, zone, N, T, cone, rigid_config, EPS)
                    cone_L_prev = _func_cone_block_chol(
                        rows_jaref_prev, zone_prev, N_prev, T_prev, cone, rigid_config, EPS
                    )
                    i_d_min_ = n_dofs
                    n_dofs_row = constraint_state.jac_n_dofs[i_row, i_b]
                    for i_d_ in range(n_dofs_row):
                        i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                        i_u_start = i_d * RANK
                        rows_jac = qd.Vector.zero(gs.qd_float, CONE_DIM)
                        for i in qd.static(range(CONE_DIM)):
                            rows_jac[i] = constraint_state.jac[i_row + i, i_d, i_b]
                        for i in qd.static(range(CONE_DIM)):
                            vec_prev = gs.qd_float(0.0)
                            vec = gs.qd_float(0.0)
                            for j in qd.static(range(i, CONE_DIM)):
                                vec_prev = vec_prev + cone_L_prev[qd.static(_tri_idx(i, j, CONE_DIM))] * rows_jac[j]
                                vec = vec + cone_L[qd.static(_tri_idx(i, j, CONE_DIM))] * rows_jac[j]
                            # Scaled coordinates, matching the maintained L; see nt_jacobi in constraint/data.py.
                            if qd.static(rigid_config.enable_jacobi_equilibration):
                                vec_prev = vec_prev * constraint_state.nt_jacobi[i_d, i_b]
                                vec = vec * constraint_state.nt_jacobi[i_d, i_b]
                            constraint_state.nt_vec[i_u_start + i, i_b] = vec_prev
                            constraint_state.nt_vec[i_u_start + CONE_DIM + i, i_b] = vec
                        i_d_support_ = island_state.dofs_slot_idx[i_d, i_b]
                        if i_d_support_ < i_d_min_:
                            i_d_min_ = i_d_support_

                    if func_apply_staged_rank_updates_per_island(
                        i_b,
                        i_island,
                        i_d_min_,
                        2 * CONE_DIM,
                        signs,
                        island_state,
                        constraint_state,
                        rigid_info,
                        rigid_config,
                    ):
                        is_degenerated = True

                for i in qd.static(range(CONE_DIM)):
                    constraint_state.cone_Jaref_prev[i_cone_row + i, i_b] = cone.jaref[i]
    return is_degenerated


@qd.func
def func_cone_rank_update_per_env(
    i_b: int, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
) -> bool:
    """Maintain the whole-env coupled elliptic-cone contribution in the Cholesky factor L incrementally.

    Whole-env analogue of func_cone_rank_update_per_island: per middle-zone contact it applies the factor of H_c as one
    column sweep per cone row of the previous block (-1) then of the current block (+1), reusing the same single
    rank-1 sweep as the active-set update. Downdating first keeps the intermediate factor the well-conditioned
    cone-free system. cone_Jaref_prev holds the previous residuals. Returns True on a degenerate downdate, so the caller
    refactors directly.
    """
    EPS = rigid_info.EPS[None]
    CONE_DIM = qd.static(rigid_config.rows_per_contact)
    n_dofs = constraint_state.nt_H.shape[1]
    ne = constraint_state.n_rows_equality[i_b]
    nef = ne + constraint_state.n_rows_frictionloss[i_b]
    n_rows_cone = constraint_state.n_rows_cone[i_b]

    is_degenerated = False
    if n_rows_cone > 0:
        for i_cone in range(n_rows_cone // CONE_DIM):
            if not is_degenerated:
                i_row_start = nef + i_cone * CONE_DIM
                i_cone_row = i_row_start - nef
                cone = _func_cone_head_load(i_row_start, i_b, constraint_state, rigid_config)
                zone, N, T = _func_cone_zone(cone.jaref, cone, rigid_config)
                rows_jaref_prev = qd.Vector.zero(gs.qd_float, CONE_DIM)
                for i in qd.static(range(CONE_DIM)):
                    rows_jaref_prev[i] = constraint_state.cone_Jaref_prev[i_cone_row + i, i_b]
                zone_prev, N_prev, T_prev = _func_cone_zone(rows_jaref_prev, cone, rigid_config)

                if zone == 2 or zone_prev == 2:
                    cone_L = _func_cone_block_chol(cone.jaref, zone, N, T, cone, rigid_config, EPS)
                    cone_L_prev = _func_cone_block_chol(
                        rows_jaref_prev, zone_prev, N_prev, T_prev, cone, rigid_config, EPS
                    )
                    # Term t stages column t of the previous factor, term CONE_DIM + t of the current one (downdate
                    # first, see the docstring), an all-zero term (side outside the middle zone) staging a zero vector
                    # the sweep skips.
                    updates_coef = qd.Matrix.zero(gs.qd_float, 2 * CONE_DIM, CONE_DIM)
                    for i in qd.static(range(CONE_DIM)):
                        for j in qd.static(range(i, CONE_DIM)):
                            updates_coef[i, j] = cone_L_prev[qd.static(_tri_idx(i, j, CONE_DIM))]
                            updates_coef[CONE_DIM + i, j] = cone_L[qd.static(_tri_idx(i, j, CONE_DIM))]
                    n_dofs_row = constraint_state.jac_n_dofs[i_row_start, i_b]
                    for i_u in range(2 * CONE_DIM):
                        if not is_degenerated:
                            sign = 2 * (i_u // CONE_DIM) - 1
                            for i_d in range(n_dofs):
                                constraint_state.nt_vec[i_d, i_b] = 0.0
                            for i_d_ in range(n_dofs_row):
                                i_d = constraint_state.jac_dofs_idx[i_row_start, i_d_, i_b]
                                vec = gs.qd_float(0.0)
                                for i in qd.static(range(CONE_DIM)):
                                    vec = vec + updates_coef[i_u, i] * constraint_state.jac[i_row_start + i, i_d, i_b]
                                # Scaled coordinates, matching the maintained L; see nt_jacobi in constraint/data.py
                                if qd.static(rigid_config.enable_jacobi_equilibration):
                                    vec = vec * constraint_state.nt_jacobi[i_d, i_b]
                                constraint_state.nt_vec[i_d, i_b] = vec
                            if func_apply_rank1_dense_block(i_b, 0, n_dofs, sign, constraint_state, rigid_info):
                                is_degenerated = True

                for i in qd.static(range(CONE_DIM)):
                    constraint_state.cone_Jaref_prev[i_cone_row + i, i_b] = cone.jaref[i]
    return is_degenerated


@qd.func
def func_factor_incremental_or_direct_per_island(
    i_b: int,
    i_island: int,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Maintain one island's Cholesky factor for the current active set, choosing per island between an incremental
    rank-1 update/downdate and a direct refactor.

    One rank-1 update sweeps the island's skyline envelope at O(sum_span) (sum_span = total row span = envelope
    nonzeros), so n_changed of them cost O(n_changed * sum_span); a direct refactor factors it at O(sum_span_sq)
    (sum_span_sq = sum of squared row spans). The elliptic cone adds one fused multi-rank sweep per middle-zone
    contact to the incremental side, which the rebuild bakes into the Hessian instead. Both costs are read straight
    off the envelope, so the decision compares them directly, with no scene-tuned constant. The choice must be per
    island, not on the env-wide flip count: the rebuild path refactors every island, so a global decision would
    needlessly refactor quiescent islands whenever flips are spread thin across many of them (e.g. several separated
    piles each toggling a single contact).
    """
    i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
    n_rows = constraint_state.island.row_slices.n_items[i_island, i_b]

    # Count active-set flips and, for the elliptic cone, the middle-zone cone contacts whose coupled block must be
    # refreshed this iteration (each fires one downdate + update below). A cone whose current AND previous
    # residuals sit outside the middle zone has no block baked in L and leaves the factor valid, so an island with no
    # flips and no middle-zone cones skips entirely; its cone_Jaref_prev goes stale, which is safe because a skipped
    # cone's stale residuals stay classified non-middle until the update runs again on its current residuals.
    n_changed = 0
    n_cone_passes = 0
    if qd.static(rigid_config.enable_elliptic_friction):
        nef = constraint_state.n_rows_equality[i_b] + constraint_state.n_rows_frictionloss[i_b]
        ncone = nef + constraint_state.n_rows_cone[i_b]
        for i_row_ in range(n_rows):
            i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
            if constraint_state.is_active[i_row, i_b] ^ constraint_state.was_active[i_row, i_b]:
                n_changed = n_changed + 1
                # Keep the persisted cone-free Hessian synced with the current active set, whichever factor path
                # runs below: the incremental path leaves it the only cone-free image of the flip, and the rebuild
                # path restores it into nt_H right after.
                if qd.static(rigid_config.enable_cone_free_hessian_reuse):
                    func_update_cone_free_hessian_flip(i_b, i_row, island_state, constraint_state, rigid_config)
            if i_row >= nef and i_row < ncone and (i_row - nef) % qd.static(rigid_config.rows_per_contact) == 0:
                if _func_cone_head_is_middle(i_row, i_b, nef, constraint_state, rigid_config):
                    n_cone_passes = n_cone_passes + 1
    else:
        for i_row_ in range(n_rows):
            i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
            if constraint_state.is_active[i_row, i_b] ^ constraint_state.was_active[i_row, i_b]:
                n_changed = n_changed + 1

    if n_changed > 0 or n_cone_passes > 0:
        i_d_start = island_state.dof_slices.start[i_island, i_b]
        n_dofs = island_state.dof_slices.n_items[i_island, i_b]
        # Estimate both costs from the skyline envelope, per envelope entry: a fused pass over the envelope pays the
        # index/envelope work once (n_passes * sum_span) plus one rotation per update (n_changed * sum_span), while a
        # direct refactor pays index work and one FMA on each of the sum_span_sq entries. Each middle-zone cone contact
        # adds a further fused sweep to the incremental side (its downdate + update: 2 rotations per cone row plus one
        # envelope pass), which the rebuild avoids by baking the cone into the Hessian. Incremental wins while
        # (n_changed + n_passes + (2 * rows_per_contact + 1) * n_cone_passes) * sum_span < 2 * sum_span_sq.
        sum_span = gs.qd_float(0.0)
        sum_span_sq = gs.qd_float(0.0)
        for i_d_ in range(n_dofs):
            row_span = gs.qd_float(i_d_ - constraint_state.island.dofs_envelope_col_start[i_d_start + i_d_, i_b])
            sum_span = sum_span + row_span
            sum_span_sq = sum_span_sq + row_span**2
        n_passes = (n_changed + rigid_config.hessian_rank_update_k - 1) // rigid_config.hessian_rank_update_k
        is_rebuild_needed = (
            constraint_state.island.is_factor_shifted[i_island, i_b] != 0
            or gs.qd_float(n_changed + n_passes + qd.static(2 * rigid_config.rows_per_contact + 1) * n_cone_passes)
            * sum_span
            > 2.0 * sum_span_sq
        )
        if not is_rebuild_needed:
            is_rebuild_needed = func_factor_incremental_per_island(
                i_b, i_island, island_state, constraint_state, rigid_info, rigid_config
            )
            # The active-set update above maintains the per-row J^T D J of active rows; the coupled middle-zone cone
            # block (its rows inactive) is disjoint from that and is maintained here by its downdate/update.
            if qd.static(rigid_config.enable_elliptic_friction):
                if not is_rebuild_needed:
                    if func_cone_rank_update_per_island(
                        i_b, i_island, island_state, constraint_state, rigid_info, rigid_config
                    ):
                        is_rebuild_needed = True
        if is_rebuild_needed:
            # The persisted cone-free Hessian already reflects the current active set (flip scatters above), so the
            # rebuild restores it by an envelope copy and bakes the current cone blocks on top; without it, the full
            # J^T D J reassembly runs.
            func_hessian_and_cholesky_factor_direct_per_island(
                i_b,
                i_island,
                island_state,
                constraint_state,
                rigid_info,
                rigid_config,
                reuse_cone_free=rigid_config.enable_cone_free_hessian_reuse,
            )


@qd.func
def func_hessian_and_cholesky_factor_incremental_per_env(
    i_b: int,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    if qd.static(rigid_config.enable_elliptic_friction and rigid_config.backend != gs.cpu):
        # The elliptic cone rides the incremental factor via a per-iteration block update backed by cone_Jaref_prev,
        # which only the CPU backend allocates; a GPU scalar factor here instead rebuilds with the cone baked in each
        # iteration.
        func_hessian_and_cholesky_factor_direct_per_env(i_b, island_state, constraint_state, rigid_info, rigid_config)
    elif qd.static(rigid_config.is_single_island):
        # The env's one island maintains its factor as the whole env, through the changed-row list, the dense block
        # taking a dof count the compiler knows. A shifted factor rebuilds from the unshifted Hessian once anything
        # changes so stale diagonal damping cannot persist across iterations. On CPU, a direct refactor also replaces
        # the rank-1 sweeps once their O(n_rank1 * n_dofs^2) cost exceeds the O(n_dofs^3) factorization.
        func_build_changed_row_list_per_env(i_b, constraint_state)
        n_changed = constraint_state.n_incr_changed[i_b]
        n_cone_passes = 0
        n_rank1 = n_changed
        if qd.static(rigid_config.enable_elliptic_friction):
            CONE_DIM = qd.static(rigid_config.rows_per_contact)
            nef = constraint_state.n_rows_equality[i_b] + constraint_state.n_rows_frictionloss[i_b]
            n_cones = constraint_state.n_rows_cone[i_b] // CONE_DIM
            for i_cone in range(n_cones):
                if _func_cone_head_is_middle(nef + i_cone * CONE_DIM, i_b, nef, constraint_state, rigid_config):
                    n_cone_passes = n_cone_passes + 1
            n_rank1 = n_rank1 + 2 * CONE_DIM * n_cone_passes
        if n_rank1 > 0:
            n_dofs = constraint_state.nt_H.shape[1]
            is_degenerated = constraint_state.island.is_factor_shifted[0, i_b] != 0
            if qd.static(rigid_config.backend == gs.cpu):
                # Without cone-free Hessian reuse, a direct refactor also reassembles J^T D J over the active rows
                # (sum_active_tri), so compare n_rank1 * sum_span against 2 * sum_span_sq + sum_active_tri on the dense
                # lower triangle (see func_factor_incremental_or_direct_per_island).
                sum_active_tri = gs.qd_float(0.0)
                for i_row in range(constraint_state.n_rows[i_b]):
                    if constraint_state.is_active[i_row, i_b]:
                        n_dofs_row = gs.qd_float(constraint_state.jac_n_dofs[i_row, i_b])
                        sum_active_tri = sum_active_tri + 0.5 * n_dofs_row * (n_dofs_row + 1.0)
                n_dofs_f = gs.qd_float(n_dofs)
                sum_span = 0.5 * n_dofs_f * (n_dofs_f - 1.0)
                sum_span_sq = n_dofs_f * (n_dofs_f - 1.0) * (2.0 * n_dofs_f - 1.0) / 6.0
                if gs.qd_float(n_rank1) * sum_span > 2.0 * sum_span_sq + sum_active_tri:
                    is_degenerated = True
            if not is_degenerated:
                if n_changed > 0:
                    is_degenerated = func_hessian_and_cholesky_factor_incremental_dense_per_env(
                        i_b, constraint_state, rigid_info, rigid_config
                    )
            # The active-set update above maintains the per-row J^T D J of the flipped rows; the coupled middle-zone
            # cone block varies with the residual each iteration, so it rides the same factor via its block update
            # here. Only the CPU backend reaches this incremental path for elliptic (a GPU scalar factor rebuilt above).
            if qd.static(rigid_config.enable_elliptic_friction):
                if not is_degenerated and n_cone_passes > 0:
                    if func_cone_rank_update_per_env(i_b, constraint_state, rigid_info, rigid_config):
                        is_degenerated = True
            if is_degenerated:
                func_hessian_and_cholesky_factor_direct_per_island(
                    i_b, 0, island_state, constraint_state, rigid_info, rigid_config
                )
    else:
        # Each island still iterating maintains its own factor by the fused rank-1 updates of its flipped rows over its
        # dof list, then of its middle-zone cone blocks, refactored directly where a downdate went indefinite or where
        # the prior factor carried a diagonal shift, however many islands the env holds. An island standing still keeps
        # its factor (see is_improved in IslandSolve).
        for i_island in range(island_state.n_islands[i_b]):
            if constraint_state.island.is_improved[i_island, i_b] and not func_is_tree_island(
                i_island, i_b, constraint_state, rigid_config
            ):
                is_island_degenerated = constraint_state.island.is_factor_shifted[i_island, i_b] != 0
                if not is_island_degenerated:
                    is_island_degenerated = func_factor_incremental_per_island(
                        i_b, i_island, island_state, constraint_state, rigid_info, rigid_config
                    )
                if qd.static(rigid_config.enable_elliptic_friction):
                    if not is_island_degenerated:
                        is_island_degenerated = func_cone_rank_update_per_island(
                            i_b, i_island, island_state, constraint_state, rigid_info, rigid_config
                        )
                if is_island_degenerated:
                    func_hessian_and_cholesky_factor_direct_per_island(
                        i_b, i_island, island_state, constraint_state, rigid_info, rigid_config
                    )


# ======================================== Cholesky Factorization and Solving =========================================


@qd.func
def func_cholesky_solve_per_island(
    i_b: int,
    i_island: int,
    rhs: qd.Tensor,
    out: qd.Tensor,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    """Solve L @ L.T @ out = rhs in place for island i_island, the right-hand side pre-scaled and the solution unscaled
    under Jacobi equilibration (see nt_jacobi in constraint/data.py).

    The island's factor sits in its block of nt_H at its global dof rows and columns, oriented by island-local position;
    the global Hessian is block-diagonal, so the island solves are independent and equal the single dense solve. An
    island whose dofs are one ascending run (see dof_range_start in IslandState) solves its block by offset; the others
    go through the dof list, confined to the skyline envelope of their rows on the CPU skyline path. The dense block
    read relies on the direct assembly zeroing the block below the envelope (see func_hessian_direct_per_island). The
    forward solve passes grad and Mgrad. The adjoint uses bw_r and bw_p to solve for a correction to bw_u (see
    kernel_solve_adjoint_u in backward.py).
    """
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n_dofs = constraint_state.nt_H.shape[1]
    i_d_range_start = island_state.dof_range_start[i_island, i_b]
    is_dense_block = False
    if qd.static(not rigid_config.sparse_solve):
        is_dense_block = i_d_range_start >= 0
    if is_dense_block:
        for i_d_ in range(n_dofs):
            i_d = i_d_range_start + i_d_
            x_i = rhs[i_d, i_b]
            if qd.static(rigid_config.enable_jacobi_equilibration):
                x_i = x_i * constraint_state.nt_jacobi[i_d, i_b]
            for j_d_ in range(i_d_):
                x_i = x_i - constraint_state.nt_H[i_b, i_d, i_d_range_start + j_d_] * out[i_d_range_start + j_d_, i_b]
            out[i_d, i_b] = x_i / constraint_state.nt_H[i_b, i_d, i_d]
        for i_d_rev_ in range(n_dofs):
            i_d_ = n_dofs - 1 - i_d_rev_
            i_d = i_d_range_start + i_d_
            x_i = out[i_d, i_b]
            for j_d_ in range(i_d_ + 1, n_dofs):
                x_i = x_i - constraint_state.nt_H[i_b, i_d_range_start + j_d_, i_d] * out[i_d_range_start + j_d_, i_b]
            out[i_d, i_b] = x_i / constraint_state.nt_H[i_b, i_d, i_d]
        if qd.static(rigid_config.enable_jacobi_equilibration):
            for i_d_ in range(n_dofs):
                out[i_d_range_start + i_d_, i_b] = (
                    out[i_d_range_start + i_d_, i_b] * constraint_state.nt_jacobi[i_d_range_start + i_d_, i_b]
                )
    else:
        i_d_start = island_state.dof_slices.start[i_island, i_b]
        for i_d_ in range(n_dofs):
            i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
            x_i = rhs[i_d, i_b]
            if qd.static(rigid_config.enable_jacobi_equilibration):
                x_i = x_i * constraint_state.nt_jacobi[i_d, i_b]
            for j_d_ in range(constraint_state.island.dofs_envelope_col_start[i_d_start + i_d_, i_b], i_d_):
                j_d = island_state.dofs_idx[i_d_start + j_d_, i_b]
                x_i = x_i - constraint_state.nt_H[i_b, i_d, j_d] * out[j_d, i_b]
            out[i_d, i_b] = x_i / constraint_state.nt_H[i_b, i_d, i_d]
        for i_d_rev_ in range(n_dofs):
            i_d_ = n_dofs - 1 - i_d_rev_
            i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
            x_i = out[i_d, i_b]
            j_d_end = n_dofs
            if qd.static(rigid_config.sparse_solve):
                j_d_end = constraint_state.island.dofs_envelope_row_last[i_d_start + i_d_, i_b] + 1
            for j_d_ in range(i_d_ + 1, j_d_end):
                if constraint_state.island.dofs_envelope_col_start[i_d_start + j_d_, i_b] <= i_d_:
                    j_d = island_state.dofs_idx[i_d_start + j_d_, i_b]
                    x_i = x_i - constraint_state.nt_H[i_b, j_d, i_d] * out[j_d, i_b]
            out[i_d, i_b] = x_i / constraint_state.nt_H[i_b, i_d, i_d]
        if qd.static(rigid_config.enable_jacobi_equilibration):
            for i_d_ in range(n_dofs):
                i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
                out[i_d, i_b] = out[i_d, i_b] * constraint_state.nt_jacobi[i_d, i_b]


# =====================================================================================================================
# ==================================================== Linesearch =====================================================
# =====================================================================================================================


@qd.func
def func_update_bracket_no_eval_local(pt: qd.template(), cand: qd.template()):
    """Bracket update using local candidate values, with no global memory access.

    Mutates pt (alpha, cost, dcost, d2cost, kink) in place from cand (alphas, costs, dcosts, d2costs, kinks) and
    returns (status, pt_alpha_next).
    """
    status = 0

    for i in qd.static(range(3)):
        if pt.dcost < 0 and cand.dcosts[i] < 0 and pt.dcost < cand.dcosts[i]:
            pt.alpha = cand.alphas[i]
            pt.cost = cand.costs[i]
            pt.dcost = cand.dcosts[i]
            pt.d2cost = cand.d2costs[i]
            pt.kink = cand.kinks[i]
            status = 1
        elif pt.dcost > 0 and cand.dcosts[i] > 0 and pt.dcost > cand.dcosts[i]:
            pt.alpha = cand.alphas[i]
            pt.cost = cand.costs[i]
            pt.dcost = cand.dcosts[i]
            pt.d2cost = cand.d2costs[i]
            pt.kink = cand.kinks[i]
            status = 2

    pt_alpha_next = pt.alpha
    if status > 0:
        pt_alpha_next = pt.alpha - pt.dcost / pt.d2cost

    return status, pt_alpha_next


# =====================================================================================================================
# ================================================= Solving Algorithm =================================================
# =====================================================================================================================


# ====================================================== Helpers ======================================================


def _tri_idx(i, j, dim):
    """Index of entry (i, j), i <= j, in the row-major packing of a dim x dim symmetric matrix's upper triangle.

    Used at trace time only (static loop indices), so the cone block algebra stays dimension-generic across the
    3-row (normal + 2 tangents) and 4-row (torsional friction adds the spin axis) elliptic cones. The same packing
    stores a lower-triangular factor column-major via _tri_idx(col, row).
    """
    return i * dim - i * (i - 1) // 2 + (j - i)


def _friction_blocks(rigid_config):
    """Row offset and width of each independently-bounded friction block of one elliptic contact, at trace time.

    Sliding friction spans the two tangent axes, torsional friction the spin axis and rolling friction the two tangent
    axes again, laid out as described in efc_frictionloss (see constraint/data.py). Only the 'signorini' resolution
    bounds them separately; 'convex' couples every axis into one ellipsoid.
    """
    blocks = [(1, 2)]
    if rigid_config.enable_torsional_friction:
        blocks.append((3, 1))
    if rigid_config.enable_rolling_friction:
        blocks.append((4, 2))
    return tuple(blocks)


@qd.func
def _func_cone_zone(rows_jaref, cone: qd.template(), rigid_config: qd.template()):
    """Classify one elliptic contact from its per-row residuals rows_jaref, for the resolution in force.

    Returns (zone, N, T). Under 'convex' these are MuJoCo's three cone zones - 0 = top (dual-cone interior, inactive), 1
    = bottom (polar cone, plain quadratic), 2 = middle (cone boundary) - with N and T the rescaled normal/tangential
    magnitudes the middle-zone force/cost/Hessian reuses.

    Under 'signorini' a contact only ever separates (zone 0) or carries force (zone 2), since friction is bounded
    against the normal force rather than traded against it: N carries the normal force scaling every friction disc,
    fixed at the current iterate in the tree solve and otherwise given by func_relatch_cone. T is unused as each disc
    has its own tangential magnitude. A sticking disc is quadratic within zone 2.

    cone is the struct returned by _func_cone_head_load; cone.latch is read under 'signorini'.
    """
    zone = 2
    N = gs.qd_float(0.0)
    T = gs.qd_float(0.0)
    if qd.static(rigid_config.enable_signorini_contact):
        N = cone.latch
        if N <= 0.0:
            zone = 0
    else:
        if cone.mu <= 0.0:
            # A completely frictionless contact reduces to a single unilateral normal row; never enter the coupled
            # middle zone, whose impedance divides by mu^2.
            zone = 0 if rows_jaref[0] >= 0.0 else 1
        else:
            N = cone.mu * rows_jaref[0]
            T_sq = gs.qd_float(0.0)
            for i in qd.static(range(1, rows_jaref.n)):
                T_i = cone.friction[i] * rows_jaref[i]
                T_sq = T_sq + T_i**2
            T = qd.sqrt(T_sq)
            # A residual on the polar boundary leaves the sign of mu * N + T to rounding, and the two zones supply
            # different curvature models, so two rigidly rotated copies of one scene take different search directions
            # from the same iterate. The dense solver assigns this band to the coupled zone. The tree model already
            # matches the sticking curvature at the boundary. Like MuJoCo it uses the sign directly.
            POLAR_TIE_RATIO = qd.static(1e-3)
            polar_tie_tol = gs.qd_float(0.0)
            if qd.static(not rigid_config.enable_mujoco_compatibility and not rigid_config.enable_tree_hessian):
                polar_tie_tol = POLAR_TIE_RATIO * T
            if N >= cone.mu * T or (T <= 0.0 and N >= 0.0):
                zone = 0
            elif cone.mu * N + T <= -polar_tie_tol or (T <= 0.0 and N < 0.0):
                zone = 1
    return zone, N, T


@qd.func
def _func_cone_head_load(i_row: int, i_b: int, constraint_state: ConstraintState, rigid_config: qd.template()):
    """Load the shared per-contact scalars of the elliptic cone whose head (normal) row is i_row.

    Returns a struct (efc_D, friction, mu, jaref, latch, step) containing the per-row impedances and friction
    coefficients (sliding on the head and tangent slots, torsion and rolling on their own, see efc_frictionloss in
    constraint/data.py), the regularized master coefficient mu = friction / sqrt(impratio) (computed as friction *
    sqrt(efc_D[0] / efc_D[1]) since the friction rows are impratio times stiffer), the per-row residuals, and under
    'signorini' the contact's latch, the normal force scaling its friction discs (see cone_latch in constraint/data.py).
    The step in residual coordinates supplies the radius for _func_cone_slip_metric.
    """
    CONE_DIM = qd.static(rigid_config.rows_per_contact)
    rows_efc_D = qd.Vector.zero(gs.qd_float, CONE_DIM)
    rows_jaref = qd.Vector.zero(gs.qd_float, CONE_DIM)
    for i in qd.static(range(CONE_DIM)):
        rows_efc_D[i] = constraint_state.efc_D[i_row + i, i_b]
        rows_jaref[i] = constraint_state.Jaref[i_row + i, i_b]
    friction = constraint_state.efc_frictionloss[i_row, i_b]
    rows_friction = qd.Vector.zero(gs.qd_float, CONE_DIM)
    for i in qd.static(range(CONE_DIM)):
        rows_friction[i] = friction
    if qd.static(rigid_config.enable_torsional_friction):
        for i in qd.static(range(3, CONE_DIM)):
            rows_friction[i] = constraint_state.efc_frictionloss[i_row + i, i_b]
    mu = friction * qd.sqrt(rows_efc_D[0] / rows_efc_D[1])
    latch = gs.qd_float(0.0)
    if qd.static(rigid_config.enable_tree_hessian and rigid_config.enable_signorini_contact):
        # The friction radius stays fixed during a search. At each new iterate it must correspond to the same pressure
        # as the normal force, even on the last iteration.
        latch = qd.max(-rows_efc_D[0] * rows_jaref[0], 0.0)
    elif qd.static(rigid_config.use_signorini_latch):
        nef = constraint_state.n_rows_equality[i_b] + constraint_state.n_rows_frictionloss[i_b]
        latch = constraint_state.cone_latch[(i_row - nef) // CONE_DIM, i_b]
    rows_step = qd.Vector.zero(gs.qd_float, CONE_DIM)
    if qd.static(rigid_config.use_convex_tree_cone):
        for i in qd.static(range(CONE_DIM)):
            rows_step[i] = constraint_state.jv[i_row + i, i_b]
    return qd.Struct(efc_D=rows_efc_D, friction=rows_friction, mu=mu, jaref=rows_jaref, latch=latch, step=rows_step)


@qd.func
def _func_cone_head_is_middle(
    i_row: int, i_b: int, nef: int, constraint_state: ConstraintState, rigid_config: qd.template()
) -> bool:
    """Whether elliptic cone contact head i_row sits in the middle (force-carrying) zone this iteration or last.

    The coupled block only fires its downdate/update when the current or previous residual is in the middle zone;
    the other zones leave the factor untouched. The incremental-vs-rebuild cost model uses this to charge only the
    cone contacts whose update actually runs.
    """
    i_cone_row = i_row - nef
    CONE_DIM = qd.static(rigid_config.rows_per_contact)
    cone = _func_cone_head_load(i_row, i_b, constraint_state, rigid_config)
    zone, N, T = _func_cone_zone(cone.jaref, cone, rigid_config)
    rows_jaref_prev = qd.Vector.zero(gs.qd_float, CONE_DIM)
    for i in qd.static(range(CONE_DIM)):
        rows_jaref_prev[i] = constraint_state.cone_Jaref_prev[i_cone_row + i, i_b]
    zone_prev, N_prev, T_prev = _func_cone_zone(rows_jaref_prev, cone, rigid_config)
    return zone == 2 or zone_prev == 2


@qd.func
def _func_cone_efc_D_mid(efc_D_normal: float, mu: float):
    """Middle-zone impedance efc_D_normal / (mu^2 * (1 + mu^2)), folding the normal impedance and the regularized
    coefficient of one elliptic contact."""
    return efc_D_normal / (mu**2 * (1.0 + mu**2))


@qd.func
def _func_disc_middle(rows_jaref, cone: qd.template(), rigid_config: qd.template()):
    """Force, cost and packed symmetric local Hessian of one elliptic contact under the 'signorini' resolution.

    The normal row is a plain unilateral quadratic, active on its own residual. Each friction block (see
    _friction_blocks) is the Huber of the disc of radius coefficient * cone.latch, the pressure at the start of the line
    search (see _func_cone_head_load). Its quadratic and conical branches agree in value and slope at saturation.
    Holding the radius fixed keeps tangential demand from increasing the normal force and makes the local Hessian
    block-diagonal.

    Returns (rows_force, cost, cone_H), cone_H packed row-major upper-triangle (see _tri_idx). Both Huber branches are
    positive semi-definite.

    With tree solves enabled, use the tightest tangent quadratic upper bound of a sliding disc, including on islands
    factored densely. For slip t, radius r > 0 and impedance D, the cost is the minimum over s >= r / D of (r / 2)
    (|t|^2 / s + s - r / D). Fixing s at its current minimizer gives the bound, with curvature w = r / s in every
    direction. Reflecting t across any plane through the origin keeps the cost, so for the displacement d any tangent
    upper bound must have d^T H d >= -2 w t^T d = w |d|^2. The force is exact. The line search also accounts for changes
    in pressure along the ray (see func_row_alpha_terms).
    """
    CONE_DIM = qd.static(rigid_config.rows_per_contact)
    rows_force = qd.Vector.zero(gs.qd_float, CONE_DIM)
    cone_H = qd.Vector.zero(gs.qd_float, CONE_DIM * (CONE_DIM + 1) // 2)
    cost = gs.qd_float(0.0)
    if rows_jaref[0] < 0.0:
        rows_force[0] = -cone.efc_D[0] * rows_jaref[0]
        cone_H[0] = cone.efc_D[0]
        cost = 0.5 * cone.efc_D[0] * rows_jaref[0] ** 2
    for i_start, n_rows_block in qd.static(_friction_blocks(rigid_config)):
        # The rows of a block share one impedance and one coefficient, both carried on its leading row.
        efc_D = cone.efc_D[i_start]
        radius = cone.friction[i_start] * cone.latch
        T_sq = gs.qd_float(0.0)
        for i in qd.static(range(i_start, i_start + n_rows_block)):
            T_sq = T_sq + rows_jaref[i] ** 2
        T = qd.sqrt(T_sq)
        if efc_D * T <= radius:
            cost = cost + 0.5 * efc_D * T_sq
            for i in qd.static(range(i_start, i_start + n_rows_block)):
                rows_force[i] = -efc_D * rows_jaref[i]
                cone_H[qd.static(_tri_idx(i, i, CONE_DIM))] = efc_D
        else:
            # T > 0 here: a saturated block has efc_D * T above a radius that is never negative.
            cost = cost + radius * (T - 0.5 * radius / efc_D)
            curvature = radius / T
            for i in qd.static(range(i_start, i_start + n_rows_block)):
                T_hat_i = rows_jaref[i] / T
                rows_force[i] = -radius * T_hat_i
                if qd.static(rigid_config.enable_tree_hessian):
                    # A small coupled island can switch to a dense factor within the tree solver. Its direction uses the
                    # same fixed-radius bound as the tree factor.
                    cone_H[qd.static(_tri_idx(i, i, CONE_DIM))] = curvature
                else:
                    cone_H[qd.static(_tri_idx(i, i, CONE_DIM))] = curvature * (1.0 - T_hat_i**2)
                    for j in qd.static(range(i + 1, i_start + n_rows_block)):
                        cone_H[qd.static(_tri_idx(i, j, CONE_DIM))] = -curvature * T_hat_i * (rows_jaref[j] / T)
    return rows_force, cost, cone_H


@qd.func
def _func_cone_middle(rows_jaref, N: float, T: float, cone: qd.template(), rigid_config: qd.template()):
    """Middle-zone force, cost and packed symmetric local Hessian of one elliptic contact, for the resolution in force:
    MuJoCo's coupled cone under 'convex', the latched-radius friction discs under 'signorini'.

    Returns (rows_force, cost, cone_H), cone_H packed row-major upper-triangle (see _tri_idx). N and T carry what
    _func_cone_zone returned for this contact; only valid in the middle zone.
    """
    if qd.static(rigid_config.enable_signorini_contact):
        return _func_disc_middle(rows_jaref, cone, rigid_config)
    return _func_cone_middle_convex(rows_jaref, N, T, cone, rigid_config)


@qd.func
def _func_cone_middle_convex(rows_jaref, N: float, T: float, cone: qd.template(), rigid_config: qd.template()):
    """Middle-zone (cone-boundary) force, cost, and packed symmetric local Hessian for one elliptic contact.

    Returns (rows_force, cost, cone_H): the per-row forces, the coupled cost, and the row-major upper-triangle packing
    (see _tri_idx) of the analytic second-order-cone projection Hessian of MuJoCo's elliptic cone. Only valid when the
    contact is in the middle zone (T > 0). In a tree solve, use the same fixed-normal bound as _func_tree_row_sqrt,
    except in MuJoCo compatibility mode.
    """
    CONE_DIM = qd.static(rows_jaref.n)
    # Normalize tangential residuals by T before squaring so every intermediate stays bounded in float32 even when T is
    # small enough for T**3 to flush to zero under subnormal flush-to-zero.
    rows_T_hat = qd.Vector.zero(gs.qd_float, CONE_DIM)
    for i in qd.static(range(1, CONE_DIM)):
        rows_T_hat[i] = cone.friction[i] * rows_jaref[i] / T
    efc_D_mid = _func_cone_efc_D_mid(cone.efc_D[0], cone.mu)
    gap = N - cone.mu * T

    rows_force = qd.Vector.zero(gs.qd_float, CONE_DIM)
    rows_force[0] = -efc_D_mid * gap * cone.mu
    for i in qd.static(range(1, CONE_DIM)):
        rows_force[i] = -rows_force[0] * rows_T_hat[i] * cone.friction[i]
    cost = 0.5 * efc_D_mid * gap**2

    # Curvature in the rescaled U-space, then pre/post-multiplied by G = diag(mu, cone.friction[1:]) and scaled by
    # efc_D_mid.
    mu_N_per_T = cone.mu * N / T
    diag_add = cone.mu**2 - mu_N_per_T
    h00 = efc_D_mid * cone.mu**2
    cross = -h00
    radial = cone.mu**2
    if qd.static(rigid_config.enable_tree_hessian and not rigid_config.enable_mujoco_compatibility):
        if rows_jaref[0] < 0.0:
            a_sq, normal_sq, gamma, delta = _func_cone_slip_metric(rows_jaref, T, rows_T_hat[1:CONE_DIM], cone)
            diag_add = cone.mu**2 * a_sq
            mu_N_per_T = cone.mu**2 * (1.0 - delta)
            radial = cone.mu**2 * (1.0 + gamma * (gamma * normal_sq))
            cross = h00 * (gamma * normal_sq - 1.0)
            h00 = h00 * (1.0 + normal_sq)
    cone_H = qd.Vector.zero(gs.qd_float, CONE_DIM * (CONE_DIM + 1) // 2)
    cone_H[0] = h00
    for i in qd.static(range(1, CONE_DIM)):
        cone_H[qd.static(_tri_idx(0, i, CONE_DIM))] = cross * cone.friction[i] * rows_T_hat[i]
    for i in qd.static(range(1, CONE_DIM)):
        entry = mu_N_per_T * rows_T_hat[i] ** 2 + diag_add
        if qd.static(rigid_config.enable_tree_hessian and not rigid_config.enable_mujoco_compatibility):
            off_axis = gs.qd_float(0.0)
            for k in qd.static(range(1, CONE_DIM)):
                if qd.static(k != i):
                    off_axis = off_axis + rows_T_hat[k] ** 2
            entry = radial * rows_T_hat[i] ** 2 + diag_add * off_axis
        cone_H[qd.static(_tri_idx(i, i, CONE_DIM))] = efc_D_mid * cone.friction[i] ** 2 * entry
        for j in qd.static(range(i + 1, CONE_DIM)):
            cone_H[qd.static(_tri_idx(i, j, CONE_DIM))] = (
                efc_D_mid * cone.friction[i] * cone.friction[j] * (mu_N_per_T * rows_T_hat[i] * rows_T_hat[j])
            )
    return rows_force, cost, cone_H


@qd.func
def _func_cone_block_product(cone_H, rows_jac_1, rows_jac_2):
    """One entry J_1^T H_c J_2 of the scattered coupled-cone Hessian.

    The packed symmetric local block H_c (see _tri_idx) is contracted with the cone rows' jacobian entries at the
    Hessian row DOF (rows_jac_1) and column DOF (rows_jac_2).
    """
    CONE_DIM = qd.static(rows_jac_1.n)
    product = gs.qd_float(0.0)
    for i in qd.static(range(CONE_DIM)):
        product = product + cone_H[qd.static(_tri_idx(i, i, CONE_DIM))] * rows_jac_1[i] * rows_jac_2[i]
        for j in qd.static(range(i + 1, CONE_DIM)):
            product = product + cone_H[qd.static(_tri_idx(i, j, CONE_DIM))] * (
                rows_jac_1[i] * rows_jac_2[j] + rows_jac_1[j] * rows_jac_2[i]
            )
    return product


@qd.func
def _func_cone_block_chol(
    rows_jaref, zone: int, N: float, T: float, cone: qd.template(), rigid_config: qd.template(), eps: float
):
    """Packed lower-triangular Cholesky factor of one contact's middle-zone Hessian H_c, entry L[i][j] stored
    column-major at _tri_idx(j, i).

    All entries are zero outside the middle zone. Diagonals are floored at EPS so a near-degenerate block cannot
    divide by zero (the last one at 0); a truly indefinite downdate built from the factor is caught later by the rank
    sweep's pivot test.
    """
    CONE_DIM = qd.static(rows_jaref.n)
    cone_L = qd.Vector.zero(gs.qd_float, CONE_DIM * (CONE_DIM + 1) // 2)
    if zone == 2:
        _rows_force, _cost, cone_H = _func_cone_middle(rows_jaref, N, T, cone, rigid_config)
        for i in qd.static(range(CONE_DIM)):
            pivot_sq = cone_H[qd.static(_tri_idx(i, i, CONE_DIM))]
            for j in qd.static(range(i)):
                pivot_sq = pivot_sq - cone_L[qd.static(_tri_idx(j, i, CONE_DIM))] ** 2
            if qd.static(i < CONE_DIM - 1):
                cone_L[qd.static(_tri_idx(i, i, CONE_DIM))] = qd.sqrt(qd.max(pivot_sq, eps))
            else:
                cone_L[qd.static(_tri_idx(i, i, CONE_DIM))] = qd.sqrt(qd.max(pivot_sq, 0.0))
            for j in qd.static(range(i + 1, CONE_DIM)):
                offdiag = cone_H[qd.static(_tri_idx(i, j, CONE_DIM))]
                for k in qd.static(range(i)):
                    offdiag = (
                        offdiag
                        - cone_L[qd.static(_tri_idx(k, j, CONE_DIM))] * cone_L[qd.static(_tri_idx(k, i, CONE_DIM))]
                    )
                cone_L[qd.static(_tri_idx(i, j, CONE_DIM))] = offdiag / cone_L[qd.static(_tri_idx(i, i, CONE_DIM))]
    return cone_L


@qd.func
def func_cone_middle_cost(i_row: int, i_b: int, constraint_state: ConstraintState, rigid_config: qd.template()):
    """Middle-zone cost of the elliptic contact whose head row is i_row; 0 outside.

    Shared by every linesearch/cost path so the coupled term is computed identically across arms, and taken from
    _func_cone_middle so the cost driving warm-start and convergence decisions is the one whose forces and Hessian
    the solve actually applies, under either resolution.
    """
    cone = _func_cone_head_load(i_row, i_b, constraint_state, rigid_config)
    zone, N, T = _func_cone_zone(cone.jaref, cone, rigid_config)
    cost = gs.qd_float(0.0)
    if zone == 2:
        _rows_force, cost, _cone_H = _func_cone_middle(cone.jaref, N, T, cone, rigid_config)
    return cost


@qd.func
def _func_disc_cost_along_alpha(rows_jv, alpha: float, cone: qd.template(), rigid_config: qd.template()):
    """Latched-radius contact cost and its first/second derivatives in the linesearch step alpha ('signorini').

    Evaluated at cone.jaref + alpha * rows_jv, returning (cost, dcost/dalpha, d2cost/dalpha2). The disc radii scale
    with cone.latch, the latched normal force of the alpha=0 iterate (see _func_cone_head_load), fixed along the whole
    search line so that cost, gradient and curvature describe the one frozen objective the Newton step descends. The
    normal row's activity and each block's stick/slip regime are re-classified at this alpha, as for every other
    unilateral and Huber row.
    """
    rows_jaref_alpha = cone.jaref + alpha * rows_jv
    cost = gs.qd_float(0.0)
    dcost = gs.qd_float(0.0)
    d2cost = gs.qd_float(0.0)
    if rows_jaref_alpha[0] < 0.0:
        cost = 0.5 * cone.efc_D[0] * rows_jaref_alpha[0] ** 2
        dcost = cone.efc_D[0] * rows_jaref_alpha[0] * rows_jv[0]
        d2cost = cone.efc_D[0] * rows_jv[0] ** 2
    for i_start, n_rows_block in qd.static(_friction_blocks(rigid_config)):
        efc_D = cone.efc_D[i_start]
        radius = cone.friction[i_start] * cone.latch
        T_sq = gs.qd_float(0.0)
        dT_sum = gs.qd_float(0.0)
        d2T_sum = gs.qd_float(0.0)
        for i in qd.static(range(i_start, i_start + n_rows_block)):
            T_sq = T_sq + rows_jaref_alpha[i] ** 2
            dT_sum = dT_sum + rows_jaref_alpha[i] * rows_jv[i]
            d2T_sum = d2T_sum + rows_jv[i] ** 2
        T = qd.sqrt(T_sq)
        if efc_D * T <= radius:
            cost = cost + 0.5 * efc_D * T_sq
            dcost = dcost + efc_D * dT_sum
            d2cost = d2cost + efc_D * d2T_sum
        else:
            dT = gs.qd_float(0.0)
            for i in qd.static(range(i_start, i_start + n_rows_block)):
                dT = dT + (rows_jaref_alpha[i] / T) * rows_jv[i]
            cost = cost + radius * (T - 0.5 * radius / efc_D)
            dcost = dcost + radius * dT
            d2cost = d2cost + (radius / T) * (d2T_sum - dT**2)
    return cost, dcost, d2cost


@qd.func
def _func_disc_cost_diff_along_alpha(rows_jv, alpha: float, cone: qd.template(), rigid_config: qd.template()):
    """Shifted latched-radius contact cost cost(alpha) - cost(0) and its derivatives in alpha ('signorini').

    Derivatives match _func_disc_cost_along_alpha exactly. Each term cancels its own shared constant analytically
    whenever its regime is unchanged - the normal row and a sticking block as a pure quadratic in alpha, a saturated
    block as the radius times the change in tangential magnitude - rather than subtracting two large absolute costs,
    which rounds the delta to zero in float32 near convergence. Only a term that changed regime pays the absolute
    subtraction, and there the two costs genuinely differ.
    """
    rows_jaref_alpha = cone.jaref + alpha * rows_jv
    _cost_alpha, dcost_alpha, d2cost_alpha = _func_disc_cost_along_alpha(rows_jv, alpha, cone, rigid_config)
    cost_diff = gs.qd_float(0.0)
    is_normal_active = rows_jaref_alpha[0] < 0.0
    if is_normal_active == (cone.jaref[0] < 0.0):
        if is_normal_active:
            cost_diff = cone.efc_D[0] * (alpha * rows_jv[0] * cone.jaref[0] + 0.5 * alpha**2 * rows_jv[0] ** 2)
    elif is_normal_active:
        cost_diff = 0.5 * cone.efc_D[0] * rows_jaref_alpha[0] ** 2
    else:
        cost_diff = -0.5 * cone.efc_D[0] * cone.jaref[0] ** 2
    for i_start, n_rows_block in qd.static(_friction_blocks(rigid_config)):
        efc_D = cone.efc_D[i_start]
        radius = cone.friction[i_start] * cone.latch
        T_sq = gs.qd_float(0.0)
        T0_sq = gs.qd_float(0.0)
        for i in qd.static(range(i_start, i_start + n_rows_block)):
            T_sq = T_sq + rows_jaref_alpha[i] ** 2
            T0_sq = T0_sq + cone.jaref[i] ** 2
        T = qd.sqrt(T_sq)
        T0 = qd.sqrt(T0_sq)
        is_stick = efc_D * T <= radius
        if is_stick == (efc_D * T0 <= radius):
            if is_stick:
                cost_diff = cost_diff + 0.5 * efc_D * (T_sq - T0_sq)
            else:
                cost_diff = cost_diff + radius * (T - T0)
        elif is_stick:
            cost_diff = cost_diff + 0.5 * efc_D * T_sq - radius * (T0 - 0.5 * radius / efc_D)
        else:
            cost_diff = cost_diff + radius * (T - 0.5 * radius / efc_D) - 0.5 * efc_D * T0_sq
    return cost_diff, dcost_alpha, d2cost_alpha


@qd.func
def _func_cone_cost_diff_along_alpha(rows_jv, alpha: float, cone: qd.template(), rigid_config: qd.template()):
    """The cost change of a cone and its two derivatives along the search direction.

    The tree solve starts from the full gradient. Here it needs the remainder after subtracting the linear term as well.
    Difference it before summation, even for one sliding contact.
    """
    if qd.static(rigid_config.enable_signorini_contact):
        return _func_disc_cost_diff_along_alpha(rows_jv, alpha, cone, rigid_config)
    is_centered = qd.static(rigid_config.use_convex_tree_cone)
    trial = cone.jaref + alpha * rows_jv
    zone0, N0, T0 = _func_cone_zone(cone.jaref, cone, rigid_config)
    zone, N, T = _func_cone_zone(trial, cone, rigid_config)
    if qd.static(is_centered):
        # At the origin, classify both endpoints with the same rounding on a cone boundary
        if qd.abs(alpha) <= 0.0:
            zone, N, T = zone0, N0, T0
    cost = gs.qd_float(0.0)
    dcost = gs.qd_float(0.0)
    d2cost = gs.qd_float(0.0)
    # The sticking Hessian is diagonal. Two sticking states give the difference exactly
    if zone == 1:
        d2cost = rows_jv.dot(cone.efc_D * rows_jv)
    if zone == 1 and zone0 == 1:
        dcost = d2cost * alpha
        cost = 0.5 * dcost * alpha
        if qd.static(not is_centered):
            dcost0 = rows_jv.dot(cone.efc_D * cone.jaref)
            dcost = dcost + dcost0
            cost = cost + alpha * dcost0
    elif zone == 1 or zone0 == 1:
        # The centered sliding formula below already includes transitions to and from sticking
        is_endpoint = True
        if qd.static(is_centered):
            is_endpoint = zone == 0 or zone0 == 0
        if is_endpoint:
            if zone == 1:
                force = cone.efc_D * trial
                cost = 0.5 * force.dot(trial)
                dcost = force.dot(rows_jv)
            else:
                force0 = cone.efc_D * cone.jaref
                cost0 = 0.5 * force0.dot(cone.jaref)
                dcost0 = force0.dot(rows_jv)
                cost = -cost0
                if qd.static(is_centered):
                    cost = cost - alpha * dcost0
                    dcost = -dcost0
    if zone == 2 or zone0 == 2:
        friction = cone.friction[1 : rows_jv.n]
        y0 = friction * cone.jaref[1 : rows_jv.n]
        y = friction * trial[1 : rows_jv.n]
        jv_t = friction * rows_jv[1 : rows_jv.n]
        jv_n = rows_jv[0]
        weight = cone.efc_D[0] / (1.0 + cone.mu**2)
        gap0 = T0 - cone.jaref[0]
        gap = T - trial[0]
        beta = jv_t.dot(y0 + y) / (T0 + T)
        if zone == 2:
            unit = y / T
            speed = jv_t.dot(unit)
            projected = jv_t - speed * unit
            d2cost = weight * ((jv_n - speed) ** 2 + (qd.sqrt(gap / T) * projected).norm_sqr())
            if qd.static(not is_centered):
                dcost = weight * gap * (speed - jv_n)
                if zone0 == 2:
                    cost = 0.5 * weight * alpha * (beta - jv_n) * (gap0 + gap)
                else:
                    cost = cost + 0.5 * weight * gap**2
        elif qd.static(not is_centered):
            cost = cost - 0.5 * weight * gap0**2
        if qd.static(is_centered):
            # In units of weight/2 the cost is max(T-x, 0)^2 + min(T/mu + mu*x, 0)^2. Along the chord of the norm, beta
            # = (T-T0)/alpha. For each square active over a fraction t of the chord, its integrated curvature has weight
            # t. Integrating again gives t^2 on entry and 2t-t^2 on exit. This avoids differencing two large costs.
            value = gs.qd_float(0.0)
            slope = gs.qd_float(0.0)
            for i in qd.static(range(2)):
                start, end = gap0, gap
                rate = beta - jv_n
                if qd.static(i == 1):
                    start, end = -T0 - cone.mu * N0, -T - cone.mu * N
                    rate = beta / cone.mu + cone.mu * jv_n
                if qd.max(start, end) > 0.0:
                    t = gs.qd_float(1.0)
                    if qd.min(start, end) < 0.0:
                        t = qd.max(start, end) / qd.abs(end - start)
                    active = t * rate**2
                    value = value + active * (t if start <= 0.0 else 2.0 - t)
                    slope = slope + active
            if T0 > 0.0 and T > 0.0:
                # The chord misses the rotation of the tangent. The norm remainder is T |unit - unit0|^2 / 2.
                # Symmetrizing the remainder gives the derivative.
                near = y0 / T0 if T0 <= T else y / T
                # Scale before squaring. Reassociation of min(T0, T) * |jv_t - beta * near|^2 can otherwise underflow
                # even when the ratio of the two norms is near one.
                scale = qd.sqrt(qd.min(T0, T) / qd.max(T0, T))
                turn = (scale * (jv_t - beta * near)).norm_sqr()
                stick = 1.0 + 1.0 / cone.mu**2
                radial0 = stick if zone0 == 1 else (gap0 / T0 if zone0 == 2 else 0.0)
                radial = stick if zone == 1 else (gap / T if zone == 2 else 0.0)
                value = value + radial0 * turn
                slope = slope + 0.5 * (radial0 + radial) * turn
            cost = 0.5 * weight * alpha**2 * value
            dcost = weight * alpha * slope
    return cost, dcost, d2cost


@qd.func
def func_relatch_cone(i_cone: int, i_b: int, normal_force: float, constraint_state: ConstraintState):
    """Move the latch of a cone toward the normal force and return it (see cone_latch in constraint/data.py).

    normal_force is the normal force of the iterate just reached. The first row update of a solve seeds the latch at
    it, and every later update closes the whole gap, or half of it when the gap changed sign without shrinking. The
    latch is zero only when normal_force is, the half step averaging two non-negative forces of which one is positive.

    Halving on a non-contracting oscillation is what makes the relatch converge where taking the force as it is
    cycles: the latch and the tangential demand it bounds then chase each other around the fixed point. A shrinking
    gap is a converging update, whose sign near the fixed point is down to rounding and must not steer the weight,
    or two rotated copies of one scene converge to different forces.
    """
    latch = constraint_state.cone_latch[i_cone, i_b]
    gap_prev = constraint_state.cone_latch_gap[i_cone, i_b]
    gap = normal_force - latch
    weight = gs.qd_float(1.0)
    if latch < 0.0:
        latch = normal_force
        gap = gs.qd_float(0.0)
    elif gap * gap_prev < 0.0 and qd.abs(gap) >= qd.abs(gap_prev):
        weight = 0.5
    latch = qd.max(latch + weight * gap, 0.0)
    constraint_state.cone_latch[i_cone, i_b] = latch
    constraint_state.cone_latch_gap[i_cone, i_b] = gap
    return latch


@qd.func
def func_cone_update_rows(i_row: int, i_b: int, constraint_state: ConstraintState, rigid_config: qd.template()):
    """Recompute is_active and efc_force for the rows of the elliptic cone whose head (normal) row is i_row, and
    return the coupled middle-zone cost contribution (0 outside the middle zone).

    The cone rows are one second-order cone (SOC) processed together at the head: bottom-zone rows keep is_active=True
    so the shared per-row cost/Hessian passes handle them, while middle-zone rows are excluded (is_active=False) with
    their coupled cost returned here and their coupled Hessian block added in assembly. Shared by every force-update
    path so the cone resolves identically across arms; per-row callers invoke it from the head thread only, keeping
    each row written exactly once (race-free).
    """
    CONE_DIM = qd.static(rigid_config.rows_per_contact)
    cone = _func_cone_head_load(i_row, i_b, constraint_state, rigid_config)
    if qd.static(rigid_config.use_signorini_latch):
        # The row update is the first pass to read the iterate of the line search, so the latch moves here, once per
        # iteration, before every other pass reads it.
        nef = constraint_state.n_rows_equality[i_b] + constraint_state.n_rows_frictionloss[i_b]
        cone.latch = func_relatch_cone(
            (i_row - nef) // CONE_DIM, i_b, qd.max(-cone.efc_D[0] * cone.jaref[0], 0.0), constraint_state
        )
    zone, N, T = _func_cone_zone(cone.jaref, cone, rigid_config)
    cost = gs.qd_float(0.0)
    if zone == 0:  # top: inactive
        for i in qd.static(range(CONE_DIM)):
            constraint_state.is_active[i_row + i, i_b] = False
            constraint_state.efc_force[i_row + i, i_b] = 0.0
    elif zone == 1:  # bottom: plain quadratic on all rows
        for i in qd.static(range(CONE_DIM)):
            constraint_state.is_active[i_row + i, i_b] = True
            constraint_state.efc_force[i_row + i, i_b] = -cone.jaref[i] * cone.efc_D[i]
    else:  # middle: cone boundary. Excluded from the per-row cost/Hessian; handled coupled.
        rows_force, cost_middle, _cone_H = _func_cone_middle(cone.jaref, N, T, cone, rigid_config)
        for i in qd.static(range(CONE_DIM)):
            constraint_state.is_active[i_row + i, i_b] = False
            constraint_state.efc_force[i_row + i, i_b] = rows_force[i]
        cost = cost_middle
    return cost


@qd.func
def func_is_row_moving(
    i_row: int,
    i_b: int,
    island_state: IslandState,
    constraint_state: ConstraintState,
    skip_settled_islands: qd.template(),
):
    """Whether constraint row i_row belongs to an island still iterating (see is_improved in IslandSolve).

    A row coupling no dof belongs to no island and is taken as moving, its update costing nothing. Always True unless
    skip_settled_islands, the gate of the per-iteration passes, which run for an env still iterating: an env holding one
    island then moves as a whole, and the island lookup is spared.
    """
    is_moving = True
    if qd.static(skip_settled_islands):
        if island_state.n_islands[i_b] > 1:
            i_island = constraint_state.island.rows_island_idx[i_row, i_b]
            if i_island >= 0:
                is_moving = constraint_state.island.is_improved[i_island, i_b] != 0
    return is_moving


@qd.func
def func_qfrc_scatter_sparse_per_env(
    i_b: int, island_state: IslandState, constraint_state: ConstraintState, walk_islands: qd.template()
):
    """Accumulate qfrc_constraint = J^T @ efc_force of one env by scattering each row over its sparse support.

    The dofs are cleared first. Under walk_islands the rows and dofs are those of the islands still moving, walked
    through the island lists by offset where a list holds consecutive indices (see func_update_constraint_per_env).
    """
    n_dofs = constraint_state.qfrc_constraint.shape[0]
    n_islands = 1
    if qd.static(walk_islands):
        n_islands = island_state.n_islands[i_b]
    for i_island in range(n_islands):
        is_moving = True
        i_row_start = 0
        i_row_end = constraint_state.n_rows[i_b]
        i_row_range_start = 0
        i_d_start = 0
        i_d_end = n_dofs
        i_d_range_start = 0
        if qd.static(walk_islands):
            is_moving = constraint_state.island.is_improved[i_island, i_b] != 0
            i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
            i_row_end = i_row_start + constraint_state.island.row_slices.n_items[i_island, i_b]
            i_row_range_start = func_list_range_start(constraint_state.island.rows_idx, i_row_start, i_row_end, i_b)
            i_d_start = island_state.dof_slices.start[i_island, i_b]
            i_d_end = i_d_start + island_state.dof_slices.n_items[i_island, i_b]
            i_d_range_start = island_state.dof_range_start[i_island, i_b]
        if is_moving:
            for i_d_ in range(i_d_end - i_d_start):
                i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                constraint_state.qfrc_constraint[i_d, i_b] = gs.qd_float(0.0)
            for i_row_ in range(i_row_end - i_row_start):
                i_row = func_list_item(constraint_state.island.rows_idx, i_row_, i_row_start, i_row_range_start, i_b)
                for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                    i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                    constraint_state.qfrc_constraint[i_d, i_b] = (
                        constraint_state.qfrc_constraint[i_d, i_b]
                        + constraint_state.jac[i_row, i_d, i_b] * constraint_state.efc_force[i_row, i_b]
                    )


@qd.func
def func_qfrc_gather_dense_per_env(i_b: int, constraint_state: ConstraintState):
    """qfrc_constraint = J^T @ efc_force of one env by gathering every dof over every row."""
    n_dofs = constraint_state.qfrc_constraint.shape[0]
    for i_d in range(n_dofs):
        qfrc_constraint = gs.qd_float(0.0)
        for i_row in range(constraint_state.n_rows[i_b]):
            qfrc_constraint = (
                qfrc_constraint + constraint_state.jac[i_row, i_d, i_b] * constraint_state.efc_force[i_row, i_b]
            )
        constraint_state.qfrc_constraint[i_d, i_b] = qfrc_constraint


@qd.func
def func_update_constraint_per_env(
    i_b: int,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    skip_settled_islands: qd.template() = False,
    update_qfrc: qd.template() = True,
):
    """Update the active set and constraint forces of one environment from its current Jaref.

    Return the non-quadratic part of the cost for comparing the two possible starting points of a solve.

    Under skip_settled_islands the pass walks the rows and dofs of the islands still moving through the island lists
    (rows_idx, dofs_idx, see IslandSolve and IslandState), by offset where a list holds consecutive indices: an island
    that stands still (see is_improved in IslandSolve) keeps its values, its Jaref being frozen, and its rows show no
    flip to the incremental factor, whose changed-row scan runs per moving island. The seed and replay walk the
    environment's plain ranges, as does a scene with a single island per environment (see is_single_island).
    """
    n_rows = constraint_state.n_rows[i_b]
    walk_islands = qd.static(skip_settled_islands and not rigid_config.is_single_island)
    n_islands = 1
    if qd.static(walk_islands):
        n_islands = island_state.n_islands[i_b]

    cost_sum = gs.qd_float(0.0)
    for i_island in range(n_islands):
        is_moving = True
        i_row_start = 0
        i_row_end = n_rows
        i_row_range_start = 0
        if qd.static(walk_islands):
            is_moving = constraint_state.island.is_improved[i_island, i_b] != 0
            i_row_start = constraint_state.island.row_slices.start[i_island, i_b]
            i_row_end = i_row_start + constraint_state.island.row_slices.n_items[i_island, i_b]
            i_row_range_start = func_list_range_start(constraint_state.island.rows_idx, i_row_start, i_row_end, i_b)
        if is_moving:
            # Snapshot the previous active set in a separate pass BEFORE any is_active is recomputed: a coupled
            # elliptic-cone head writes is_active for its two tangent rows, so capturing was_active inline (per row, in
            # the recompute loop) would read a tangent row's already-updated value once the head ran first, hiding its
            # flip from the incremental factor's changed-row list. Pyramidal rows only write their own is_active, so
            # they keep the fused inline snapshot below.
            if qd.static(
                rigid_config.solver_type == gs.constraint_solver.Newton and rigid_config.enable_elliptic_friction
            ):
                for i_row_ in range(i_row_end - i_row_start):
                    i_row = func_list_item(
                        constraint_state.island.rows_idx, i_row_, i_row_start, i_row_range_start, i_b
                    )
                    constraint_state.was_active[i_row, i_b] = constraint_state.is_active[i_row, i_b]
            # Beware 'is_active' does not refer to whether a row is active, but whether its quadratic cost is active
            for i_row_ in range(i_row_end - i_row_start):
                i_row = func_list_item(constraint_state.island.rows_idx, i_row_, i_row_start, i_row_range_start, i_b)
                cost_sum = cost_sum + _func_update_efc_force_per_row(i_row, i_b, constraint_state, rigid_config)

    # qfrc_constraint = J^T @ efc_force. Each row scatters over its sparse support, its cost following the islands'
    # sizes. A scene holding one island per env gathers every dof over every row, whose loads carry no dependent index.
    # The solve through the links goes without it (see func_update_gradient_per_island).
    if qd.static(update_qfrc):
        if qd.static(
            rigid_config.is_single_island and not rigid_config.sparse_solve and not rigid_config.enable_tree_hessian
        ):
            func_qfrc_gather_dense_per_env(i_b, constraint_state)
        elif qd.static(not rigid_config.enable_tree_hessian):
            func_qfrc_scatter_sparse_per_env(i_b, island_state, constraint_state, walk_islands)

    return cost_sum


@qd.func
def _func_update_efc_force_per_row(
    i_row: int, i_b: int, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Update is_active and efc_force of one (row, env) pair from its Jaref and return the row's extra cost.

    The extra cost is what the row adds beyond its quadratic term: the coupled cost of an elliptic cone resolved at its
    head row, the friction-loss cost of a frictionloss row, zero otherwise. The cooperative path discards it and
    recomputes the cost in _func_update_cost_coop together with the quadratic term, which spares the kernels an
    exchange of cost terms.
    """
    ne = constraint_state.n_rows_equality[i_b]
    nef = ne + constraint_state.n_rows_frictionloss[i_b]
    ncone = nef
    if qd.static(rigid_config.enable_elliptic_friction):
        ncone = ncone + constraint_state.n_rows_cone[i_b]

    cost = gs.qd_float(0.0)
    if qd.static(rigid_config.enable_elliptic_friction) and (nef <= i_row and i_row < ncone):
        # Elliptic cone contact: the coupled rows are resolved at the head row, which also writes the friction rows, so
        # each row is written exactly once whether the rows run on one thread or one thread each.
        if (i_row - nef) % qd.static(rigid_config.rows_per_contact) == 0:
            cost = func_cone_update_rows(i_row, i_b, constraint_state, rigid_config)
    else:
        if qd.static(
            rigid_config.solver_type == gs.constraint_solver.Newton and not rigid_config.enable_elliptic_friction
        ):
            constraint_state.was_active[i_row, i_b] = constraint_state.is_active[i_row, i_b]
        constraint_state.is_active[i_row, i_b] = True
        floss_force = gs.qd_float(0.0)
        if ne <= i_row and i_row < nef:
            floss = constraint_state.efc_frictionloss[i_row, i_b]
            diag = constraint_state.diag[i_row, i_b]
            bound = diag * floss
            is_neg = constraint_state.Jaref[i_row, i_b] <= -bound
            is_pos = constraint_state.Jaref[i_row, i_b] >= bound
            constraint_state.is_active[i_row, i_b] = not (is_neg or is_pos)
            floss_force = is_neg * floss + is_pos * -floss
            cost = is_neg * floss * (-0.5 * bound - constraint_state.Jaref[i_row, i_b])
            cost = cost + is_pos * floss * (-0.5 * bound + constraint_state.Jaref[i_row, i_b])
        elif nef <= i_row:
            constraint_state.is_active[i_row, i_b] = constraint_state.Jaref[i_row, i_b] < 0

        constraint_state.efc_force[i_row, i_b] = floss_force + (
            -constraint_state.Jaref[i_row, i_b]
            * constraint_state.efc_D[i_row, i_b]
            * constraint_state.is_active[i_row, i_b]
        )
    return cost


@qd.func
def _func_update_efc_force(constraint_state: ConstraintState, rigid_config: qd.template()):
    """Compute is_active and efc_force for every (row, env) with one thread per pair (qd.ndrange-parallel).

    Iteration order picks the coalesced ndrange under each layout: under transposed jac/Jaref/efc_force, lanes vary
    i_row so adjacent reads of the flipped per-row tensors stride 1; under canonical, lanes vary i_b.
    """
    max_rows = constraint_state.is_active.shape[0]
    B = constraint_state.grad.shape[1]

    # Snapshot was_active in its own parallel pass so every row is captured before any is_active recompute: the cone
    # head thread rewrites the is_active of its two tangent rows, which would otherwise race the tangent threads
    # capturing was_active. Pyramidal threads only write their own row, so they snapshot inline in the body.
    if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton and rigid_config.enable_elliptic_friction):
        qd.loop_config(name="snapshot_was_active", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_row, i_b in qd.ndrange(
            max_rows, B, axes=qd.static((1, 0) if rigid_config.enable_constraint_env_first else None)
        ):
            if i_row < constraint_state.n_rows[i_b]:
                constraint_state.was_active[i_row, i_b] = constraint_state.is_active[i_row, i_b]

    # On the cooperative path, one block per env strides its rows (see _func_update_constraint_forces in
    # solver_breakdown.py).
    if qd.static(rigid_config.enable_cooperative_constraint_kernels):
        BLOCK_DIM = qd.static(32)
        qd.loop_config(name="update_constraint_forces", block_dim=BLOCK_DIM)
        for i_b, tid in qd.ndrange(B, BLOCK_DIM):
            n_rows = constraint_state.n_rows[i_b]
            for i_chunk_ in range((n_rows + BLOCK_DIM - 1) // BLOCK_DIM):
                i_row = i_chunk_ * BLOCK_DIM + tid
                if i_row < n_rows:
                    _func_update_efc_force_per_row(i_row, i_b, constraint_state, rigid_config)
    else:
        qd.loop_config(name="update_constraint_forces", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_row, i_b in qd.ndrange(
            max_rows, B, axes=qd.static((1, 0) if rigid_config.enable_constraint_env_first else None)
        ):
            if i_row < constraint_state.n_rows[i_b]:
                _func_update_efc_force_per_row(i_row, i_b, constraint_state, rigid_config)


@qd.func
def _func_update_qfrc_constraint_coop(constraint_state: ConstraintState):
    """Compute qfrc_constraint = J^T @ efc_force with one thread per (dof, env), adjacent lanes varying the dof.

    The lanes of a warp then read consecutive dofs of every row of the env-first Jacobian (see jac in
    constraint/data.py), and each sums the rows of its env in order.
    """
    qd.loop_config(name="update_constraint_qfrc")
    for i_d, i_b in qd.ndrange(*constraint_state.qfrc_constraint.shape, axes=(1, 0)):
        qfrc = gs.qd_float(0.0)
        for i_row in range(constraint_state.n_rows[i_b]):
            qfrc = qfrc + constraint_state.jac[i_row, i_d, i_b] * constraint_state.efc_force[i_row, i_b]
        constraint_state.qfrc_constraint[i_d, i_b] = qfrc


@qd.func
def _func_update_cost_coop(
    qacc: qd.template(),
    Ma: qd.template(),
    cost: qd.template(),
    dyn_state: DynState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    """Compute the linesearch cost (M-norm Gauss + quadratic constraint terms) using one cooperating warp per env.

    Inner loop over dofs (lanes stride i_d): DOF-vec family is canonical (n_dofs, B) so reads here are *not*
    coalesced under the flipped layout, but the working set is small enough to live in cache. Inner loop over rows
    (lanes stride i_row): coalesced under flipped Jaref/efc_D/is_active. One reduce_all_add_tiled per scalar at
    the end.
    """
    B = constraint_state.grad.shape[1]
    BLOCK_DIM = qd.static(32)

    qd.loop_config(name="update_constraint_cost", block_dim=BLOCK_DIM)
    for i_b, tid in qd.ndrange(B, BLOCK_DIM):
        n_dofs = constraint_state.qfrc_constraint.shape[0]
        ne = constraint_state.n_rows_equality[i_b]
        nef = ne + constraint_state.n_rows_frictionloss[i_b]
        ncone = nef
        if qd.static(rigid_config.enable_elliptic_friction):
            ncone = ncone + constraint_state.n_rows_cone[i_b]
        n_rows = constraint_state.n_rows[i_b]

        cost_sum = gs.qd_float(0.0)

        for i_d_chunk_ in range((n_dofs + BLOCK_DIM - 1) // BLOCK_DIM):
            i_d = i_d_chunk_ * BLOCK_DIM + tid
            if i_d < n_dofs:
                cost_dof = (
                    0.5
                    * (Ma[i_d, i_b] - dyn_state.dofs.qf_smooth[i_d, i_b])
                    * (qacc[i_d, i_b] - dyn_state.dofs.acc_smooth[i_d, i_b])
                )
                cost_sum = cost_sum + cost_dof

        for i_row_chunk_ in range((n_rows + BLOCK_DIM - 1) // BLOCK_DIM):
            i_row = i_row_chunk_ * BLOCK_DIM + tid
            if i_row < n_rows:
                Jaref = constraint_state.Jaref[i_row, i_b]
                cost_sum = cost_sum + 0.5 * (
                    Jaref**2 * constraint_state.efc_D[i_row, i_b] * constraint_state.is_active[i_row, i_b]
                )
                if ne <= i_row and i_row < nef:
                    floss = constraint_state.efc_frictionloss[i_row, i_b]
                    diag = constraint_state.diag[i_row, i_b]
                    bound = diag * floss
                    is_neg = Jaref <= -bound
                    is_pos = Jaref >= bound
                    cost_sum = (
                        cost_sum + is_neg * floss * (-0.5 * bound - Jaref) + is_pos * floss * (-0.5 * bound + Jaref)
                    )
                if qd.static(rigid_config.enable_elliptic_friction) and (
                    nef <= i_row and i_row < ncone and (i_row - nef) % qd.static(rigid_config.rows_per_contact) == 0
                ):
                    # Middle-zone cone: add the coupled cost at the head only (per-row quadratics of bottom-zone rows are
                    # covered by the active-masked term above; top/middle rows are inactive there).
                    cost_sum = cost_sum + func_cone_middle_cost(i_row, i_b, constraint_state, rigid_config)

        cost_sum = su.qd_block_sum(cost_sum)

        if tid == 0:
            cost[i_b] = cost_sum


@qd.func
def func_update_constraint(
    qacc: qd.Tensor,
    Ma: qd.Tensor,
    cost: qd.Tensor,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    n_envs: int,
    update_qfrc: qd.template() = True,
):
    """Update the active set, constraint forces, and Gauss plus constraint cost at qacc, keeping Ma = M @ qacc."""
    func_initialize_Ma(Ma, qacc, rigid_info, rigid_config)
    func_initialize_Jaref(qacc, dyn_state, island_state, constraint_state, rigid_info, rigid_config, n_envs)
    if qd.static(rigid_config.enable_cooperative_constraint_kernels):
        _func_update_efc_force(constraint_state, rigid_config)
        if qd.static(update_qfrc):
            _func_update_qfrc_constraint_coop(constraint_state)
        _func_update_cost_coop(qacc, Ma, cost, dyn_state, constraint_state, rigid_config)
    else:
        qd.loop_config(name="update_constraint_cost", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
        for i_b in range(n_envs):
            cost_sum = func_update_constraint_per_env(
                i_b, island_state, constraint_state, rigid_config, update_qfrc=update_qfrc
            )
            # (Mx - Mx') * (x - x') over the dofs, D * (Jx - aref) ** 2 over the rows
            for i_d in range(qacc.shape[0]):
                cost_sum = cost_sum + 0.5 * (Ma[i_d, i_b] - dyn_state.dofs.qf_smooth[i_d, i_b]) * (
                    qacc[i_d, i_b] - dyn_state.dofs.acc_smooth[i_d, i_b]
                )
            for i_row in range(constraint_state.n_rows[i_b]):
                cost_sum = cost_sum + 0.5 * (
                    constraint_state.Jaref[i_row, i_b] ** 2
                    * constraint_state.efc_D[i_row, i_b]
                    * constraint_state.is_active[i_row, i_b]
                )
            cost[i_b] = cost_sum


@qd.func
def func_compute_initial_cost(
    qacc: qd.Tensor,
    Ma: qd.Tensor,
    cost: qd.Tensor,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    n_envs: int,
):
    """Evaluate one candidate acceleration for MuJoCo's choice of warm start, keeping its mass product."""
    func_update_constraint(
        qacc,
        Ma,
        cost,
        dyn_state,
        island_state,
        constraint_state,
        rigid_info,
        rigid_config,
        n_envs,
        update_qfrc=False,
    )


@qd.func
def func_initialize_constraint_forces(
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    n_envs: int,
):
    """Compute the active set and forces at qacc, either the starting point or the acceleration saved for replay."""
    func_initialize_Jaref(
        constraint_state.qacc, dyn_state, island_state, constraint_state, rigid_info, rigid_config, n_envs
    )
    if qd.static(rigid_config.enable_cooperative_constraint_kernels):
        _func_update_efc_force(constraint_state, rigid_config)
        if qd.static(not rigid_config.enable_tree_hessian):
            _func_update_qfrc_constraint_coop(constraint_state)
    else:
        qd.loop_config(name="update_constraint", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
        for i_b in range(n_envs):
            func_update_constraint_per_env(i_b, island_state, constraint_state, rigid_config)


@qd.func
def func_update_gradient_per_env(
    i_b: int,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Compute the gradient and Newton direction of each island still iterating in one environment.

    The dofs are walked through the island list by offset where it holds consecutive indices, and over the env's plain
    range in a scene holding one island per env (see is_single_island).
    """
    n_dofs = constraint_state.grad.shape[0]
    for i_island in range(island_state.n_islands[i_b]):
        i_d_start = 0
        i_d_end = n_dofs
        i_d_range_start = 0
        if qd.static(not rigid_config.is_single_island):
            i_d_start = island_state.dof_slices.start[i_island, i_b]
            i_d_end = i_d_start + island_state.dof_slices.n_items[i_island, i_b]
            i_d_range_start = island_state.dof_range_start[i_island, i_b]
        if qd.static(rigid_config.enable_tree_hessian):
            if constraint_state.island.is_improved[i_island, i_b]:
                func_update_gradient_per_island(
                    i_island, i_b, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config
                )
        elif constraint_state.island.is_improved[i_island, i_b]:
            for i_d_ in range(i_d_end - i_d_start):
                i_d = func_list_item(island_state.dofs_idx, i_d_, i_d_start, i_d_range_start, i_b)
                # dofs.force holds the smooth force only where the forward dynamics ran this step: a link woken at the
                # island build (see func_build_islands_per_env) still carries the total force of its last solve there.
                constraint_state.grad[i_d, i_b] = (
                    constraint_state.Ma[i_d, i_b]
                    - dyn_state.dofs.qf_smooth[i_d, i_b]
                    - constraint_state.qfrc_constraint[i_d, i_b]
                )
    if qd.static(rigid_config.solver_type == gs.constraint_solver.CG):
        func_solve_mass_per_env(i_b, constraint_state.grad, constraint_state.Mgrad, dyn_state, rigid_info, rigid_config)
    if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
        for i_island in range(island_state.n_islands[i_b]):
            if constraint_state.island.is_improved[i_island, i_b]:
                if not func_is_tree_island(i_island, i_b, constraint_state, rigid_config):
                    func_cholesky_solve_per_island(
                        i_b,
                        i_island,
                        constraint_state.grad,
                        constraint_state.Mgrad,
                        island_state,
                        constraint_state,
                        rigid_config,
                    )
                elif qd.static(rigid_config.enable_tree_hessian):
                    func_solve_island_trees(
                        i_island,
                        i_b,
                        dyn_state,
                        island_state,
                        constraint_state,
                        dyn_info,
                        rigid_info,
                        rigid_config,
                    )


@qd.func
def func_update_gradient_no_solve(
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Compute the gradient only (no Cholesky solve), used with a fused factor+solve that consumes grad directly.

    Under enable_cooperative_constraint_kernels the ndrange is swapped so adjacent lanes vary i_d - 3 of 4 in-loop
    accesses (grad, Ma, qfrc_constraint) are DOF-vec flipped, dyn_state.dofs.qf_smooth staying canonical.
    """
    if qd.static(rigid_config.enable_tree_hessian):
        qd.loop_config(name="update_gradient_islands", block_dim=32)
        for i_island, i_b in qd.ndrange(*constraint_state.island.is_improved.shape):
            if i_island < island_state.n_islands[i_b] and constraint_state.is_improved[i_b]:
                if constraint_state.n_rows[i_b] > 0 and constraint_state.island.is_improved[i_island, i_b]:
                    func_update_gradient_per_island(
                        i_island, i_b, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config
                    )
    else:
        qd.loop_config(name="update_gradient_no_solve", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_d, i_b in qd.ndrange(
            *constraint_state.grad.shape,
            axes=qd.static((1, 0) if rigid_config.enable_cooperative_constraint_kernels else None),
        ):
            if constraint_state.n_rows[i_b] > 0 and constraint_state.is_improved[i_b]:
                # The gradient of an island standing still is kept (see is_improved in IslandSolve)
                i_island = island_state.dofs_island_idx[i_d, i_b]
                if constraint_state.island.is_improved[i_island, i_b]:
                    constraint_state.grad[i_d, i_b] = (
                        constraint_state.Ma[i_d, i_b]
                        - dyn_state.dofs.qf_smooth[i_d, i_b]
                        - constraint_state.qfrc_constraint[i_d, i_b]
                    )


@qd.func
def func_update_gradient(
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_seed: qd.template(),
):
    """Compute the gradient and its preconditioned direction for every island still iterating.

    The conjugate gradient solver applies the inverse mass matrix on every iteration. When the blocks fit in shared
    memory, a warp handles one tree. The other solves run one thread per environment, including the Hessian factor
    if that thread owns the entire Newton iteration.
    """
    B = constraint_state.grad.shape[1]
    if qd.static(rigid_config.solver_type == gs.constraint_solver.CG and rigid_config.enable_shared_mass_assembly):
        N_LANES = qd.static(32)
        MAX_DOFS = qd.static(rigid_config.max_dofs_per_block)
        N_CHUNKS = qd.static((MAX_DOFS + N_LANES - 1) // N_LANES)
        n_trees = rigid_info.trees_n_dofs.shape[0]
        qd.loop_config(name="precondition_cg", block_dim=N_LANES)
        for i_bt, tid in qd.ndrange(B * n_trees, N_LANES):
            i_b, i_t = i_bt // n_trees, i_bt % n_trees
            sh_L = qd.simt.block.SharedArray((MAX_DOFS * (MAX_DOFS - 1) // 2,), gs.qd_float)
            i_island = 0
            if qd.static(not rigid_config.is_single_island):
                i_island = island_state.trees_island_idx[i_t, i_b]
            if i_island >= 0 and constraint_state.is_improved[i_b]:
                if constraint_state.island.is_improved[i_island, i_b]:
                    i_d_tree = rigid_info.trees_dof_start[i_t]
                    n_dofs_tree = rigid_info.trees_n_dofs[i_t]
                    i_d_start = i_d_tree
                    for _ in range(n_dofs_tree):
                        if i_d_start >= i_d_tree + n_dofs_tree:
                            break
                        i_d_end = rigid_info.dofs_mass_block_end[i_d_start]
                        n_dofs = i_d_end - i_d_start
                        grad = qd.Vector.zero(gs.qd_float, N_CHUNKS)
                        D_inv = qd.Vector.zero(gs.qd_float, N_CHUNKS)
                        for i_chunk_ in qd.static(range(N_CHUNKS)):
                            i_d_ = i_chunk_ * N_LANES + tid
                            if i_d_ < n_dofs:
                                i_d = i_d_start + i_d_
                                grad[i_chunk_] = (
                                    constraint_state.Ma[i_d, i_b]
                                    - dyn_state.dofs.qf_smooth[i_d, i_b]
                                    - constraint_state.qfrc_constraint[i_d, i_b]
                                )
                                constraint_state.grad[i_d, i_b] = grad[i_chunk_]
                                D_inv[i_chunk_] = rigid_info.mass_mat_D_inv[i_d, i_b]
                        func_stage_mass_factor(
                            i_b,
                            i_d_start,
                            tid,
                            sh_L,
                            island_state,
                            rigid_info,
                            rigid_config,
                            n_dofs,
                            is_contiguous=True,
                        )
                        Mgrad = su.qd_block_solve_ltdl(tid, grad, D_inv, sh_L, n_dofs)
                        for i_chunk_ in qd.static(range(N_CHUNKS)):
                            i_d_ = i_chunk_ * N_LANES + tid
                            if i_d_ < n_dofs:
                                constraint_state.Mgrad[i_d_start + i_d_, i_b] = Mgrad[i_chunk_]
                        su.qd_warp_sync(rigid_config.backend)
                        i_d_start = i_d_end
    else:
        qd.loop_config(name="update_gradient", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL, block_dim=32)
        for i_b in range(B):
            is_active = True
            if qd.static(not is_seed):
                if constraint_state.n_rows[i_b] <= 0 or not constraint_state.is_improved[i_b]:
                    is_active = False
            if is_active:
                if qd.static(not is_seed and rigid_config.has_per_env_solve_seed):
                    func_hessian_and_cholesky_factor_direct_per_env(
                        i_b, island_state, constraint_state, rigid_info, rigid_config
                    )
                func_update_gradient_per_env(
                    i_b, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config
                )


@qd.func
def func_initialize_Jaref(
    qacc: qd.Tensor,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    n_envs: int,
):
    if qd.static(rigid_config.enable_tree_hessian):
        qd.loop_config(name="init_tree_acc", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_island, i_b in qd.ndrange(*constraint_state.island.is_improved.shape):
            if i_island < island_state.n_islands[i_b]:
                func_update_island_acc(i_island, i_b, qacc, dyn_state, island_state, rigid_info)
    if qd.static(rigid_config.enable_parallel_init):
        _func_initialize_Jaref_parallel(qacc, constraint_state, rigid_info, rigid_config)
    else:
        _func_initialize_Jaref_serial(qacc, constraint_state, rigid_info, rigid_config, n_envs)


@qd.func
def _func_initialize_Jaref_serial(
    qacc: qd.template(),
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    n_envs: int,
):
    # Taking n_envs at runtime keeps LLVM from full-unrolling a small constant B and peeling i_b == 0 with a
    # different dot-product reassociation on CPU in performance mode.
    qd.loop_config(name="init_jaref", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(n_envs):
        for i_row in range(constraint_state.n_rows[i_b]):
            aref = constraint_state.aref[i_row, i_b]
            if qd.static(rigid_config.use_convex_tree_cone):
                constraint_state.jv[i_row, i_b] = 0.0
            constraint_state.Jaref[i_row, i_b] = func_row_dot(
                i_row, i_b, -aref, qacc, constraint_state, rigid_info, rigid_config
            )


@qd.func
def _func_initialize_Jaref_parallel(
    qacc: qd.template(), constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Initialize Jaref = J @ qacc, parallelised over (row, env)."""
    B = constraint_state.jac.shape[2]

    # Lanes vary the stride-1 axis of jac so jac loads coalesce: i_row under the flipped layout, i_b under canonical. On
    # the cooperative path, one block per env strides its rows (see _func_update_constraint_forces in
    # solver_breakdown.py).
    if qd.static(rigid_config.enable_cooperative_constraint_kernels):
        BLOCK_DIM = qd.static(32)
        qd.loop_config(name="init_jaref_parallel", block_dim=BLOCK_DIM)
        for i_b, tid in qd.ndrange(B, BLOCK_DIM):
            n_rows = constraint_state.n_rows[i_b]
            for i_chunk_ in range((n_rows + BLOCK_DIM - 1) // BLOCK_DIM):
                i_row = i_chunk_ * BLOCK_DIM + tid
                if i_row < n_rows:
                    aref = constraint_state.aref[i_row, i_b]
                    if qd.static(rigid_config.use_convex_tree_cone):
                        constraint_state.jv[i_row, i_b] = 0.0
                    constraint_state.Jaref[i_row, i_b] = func_row_dot(
                        i_row, i_b, -aref, qacc, constraint_state, rigid_info, rigid_config
                    )
    else:
        qd.loop_config(name="init_jaref_parallel", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_row, i_b in qd.ndrange(
            *constraint_state.Jaref.shape,
            axes=qd.static((1, 0) if rigid_config.enable_constraint_env_first else None),
        ):
            if i_row < constraint_state.n_rows[i_b]:
                aref = constraint_state.aref[i_row, i_b]
                if qd.static(rigid_config.use_convex_tree_cone):
                    constraint_state.jv[i_row, i_b] = 0.0
                constraint_state.Jaref[i_row, i_b] = func_row_dot(
                    i_row, i_b, -aref, qacc, constraint_state, rigid_info, rigid_config
                )


@qd.func
def func_initialize_Ma(Ma: qd.Tensor, qacc: qd.Tensor, rigid_info: RigidInfo, rigid_config: qd.template()):
    # Flipped mass_mat layout=(2,1,0): physical (B, n_dofs, n_dofs) with i_d stride-1. Make i_d the innermost
    # ndrange axis so adjacent lanes vary i_d -> coalesced reads of mass_mat[i_d, j_d, i_b]. qacc[j_d, i_b] is
    # constant within the warp -> broadcast load.
    qd.loop_config(name="init_ma", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_d, i_b in qd.ndrange(
        *qacc.shape, axes=qd.static((1, 0) if rigid_config.enable_constraint_env_first else None)
    ):
        Ma_entry = gs.qd_float(0.0)
        # Mass couples only DOFs within the same kinematic-tree block, so restrict to i_d's block (cross-block is zero).
        for j_d in range(rigid_info.dofs_mass_block_start[i_d], rigid_info.dofs_mass_block_end[i_d]):
            Ma_entry = Ma_entry + rigid_info.mass_mat[i_d, j_d, i_b] * qacc[j_d, i_b]
        Ma[i_d, i_b] = Ma_entry


# ======================================================= Core ========================================================


@qd.func
def func_group_rows_by_island(
    island_state: IslandState, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    B = constraint_state.n_rows.shape[0]
    if qd.static(rigid_config.enable_tiled_island_seed and not rigid_config.is_single_island):
        # The per-env appends in func_group_rows_by_island_per_env count from zero
        N_CLASSES = qd.static(
            len(island_tile_caps(rigid_config.island_tile_cap_first, rigid_config.island_tile_cap_last))
        )
        qd.loop_config(
            name="reset_factor_worklists", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        )
        for i_class in range(N_CLASSES):
            constraint_state.island.factor_worklist_n_islands[i_class] = 0

    # The rigid solver builds the island partition (links_island_idx, dofs_idx) before the contact constraints are
    # assembled. Grouping the rows by island needs the assembled Jacobian alone, so it runs first here, ahead of the
    # starting point, which follows the rows of each island, and of every per-island consumer below: by the lanes of
    # the block of the env where the cooperative kernels run, serially otherwise.
    N_LANES = qd.static(32 if rigid_config.enable_cooperative_constraint_kernels else 1)
    if qd.static(rigid_config.enable_cooperative_constraint_kernels):
        qd.loop_config(name="init_is_improved", block_dim=N_LANES)
    else:
        qd.loop_config(name="init_is_improved", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b, tid in qd.ndrange(B, N_LANES):
        if tid == 0:
            constraint_state.is_improved[i_b] = constraint_state.n_rows[i_b] > 0
        func_group_rows_by_island_per_env(i_b, tid, island_state, constraint_state, rigid_info, rigid_config)


@qd.func
def func_solve_init_pre(
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    n_envs: int,
    skip_above_cap: qd.template(),
    write_L: bool,
):
    # write_L is the one thing the two solve arms ask differently of this init, at runtime so that the kernel compiles
    # once for both: the monolith reads L back from nt_H in its incremental iterations, so its seed persists the
    # factor there, while the decomposed graph maintains the assembled Hessian in nt_H and re-factors every iteration.
    B = dyn_state.dofs.acc_smooth.shape[1]
    n_dofs = dyn_state.dofs.acc_smooth.shape[0]

    if qd.static(rigid_config.use_signorini_latch):
        # The first row update of the solve seeds every latch, see func_relatch_cone.
        qd.loop_config(name="reset_cone_latches", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_cone, i_b in qd.ndrange(
            *constraint_state.cone_latch.shape, axes=qd.static(eoa(constraint_state.cone_latch))
        ):
            constraint_state.cone_latch[i_cone, i_b] = -1.0

    func_group_rows_by_island(island_state, constraint_state, rigid_info, rigid_config)

    if qd.static(rigid_config.enable_mujoco_compatibility):
        func_compute_initial_cost(
            constraint_state.qacc_ws,
            constraint_state.Ma_ws,
            constraint_state.cost_ws,
            dyn_state,
            island_state,
            constraint_state,
            rigid_info,
            rigid_config,
            n_envs,
        )
        func_compute_initial_cost(
            dyn_state.dofs.acc_smooth,
            constraint_state.Ma,
            constraint_state.cost,
            dyn_state,
            island_state,
            constraint_state,
            rigid_info,
            rigid_config,
            n_envs,
        )

        # Pick the best starting point between current state and warmstart, an island free of constraints taking its
        # unconstrained acceleration, see below
        qd.loop_config(name="solve_init_pick_warmstart", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_d, i_b in qd.ndrange(n_dofs, B, axes=qd.static(eoa(constraint_state.qacc))):
            i_island = island_state.dofs_island_idx[i_d, i_b]
            is_constrained = False
            if i_island >= 0:
                is_constrained = constraint_state.island.row_slices.n_items[i_island, i_b] > 0
            if is_constrained and constraint_state.cost_ws[i_b] < constraint_state.cost[i_b]:
                constraint_state.qacc[i_d, i_b] = constraint_state.qacc_ws[i_d, i_b]
                constraint_state.Ma[i_d, i_b] = constraint_state.Ma_ws[i_d, i_b]
            else:
                constraint_state.qacc[i_d, i_b] = dyn_state.dofs.acc_smooth[i_d, i_b]
    else:
        # Always initialize from warmstart.
        # Under the DOF-vec flip, both qacc and qacc_ws are env-leading; swap the ndrange so adjacent lanes vary i_d
        # to coalesce those writes/reads. The dyn_state.dofs.acc_smooth read remains canonical (small per-env working
        # set, dominated by the qacc write).
        qd.loop_config(name="from_warmstart", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_d, i_b in qd.ndrange(
            n_dofs, B, axes=qd.static((1, 0) if rigid_config.enable_constraint_env_first else None)
        ):
            # An island free of constraints starts from its unconstrained acceleration, which solves it exactly, so it
            # never iterates, whatever constrains the other islands of the env.
            i_island = island_state.dofs_island_idx[i_d, i_b]
            is_constrained = False
            if i_island >= 0:
                is_constrained = constraint_state.island.row_slices.n_items[i_island, i_b] > 0
            if is_constrained and constraint_state.is_warmstart[i_b]:
                constraint_state.qacc[i_d, i_b] = constraint_state.qacc_ws[i_d, i_b]
            else:
                constraint_state.qacc[i_d, i_b] = dyn_state.dofs.acc_smooth[i_d, i_b]

        if qd.static(not rigid_config.enable_tree_hessian):
            func_initialize_Ma(constraint_state.Ma, constraint_state.qacc, rigid_info, rigid_config)

    func_initialize_constraint_forces(dyn_state, island_state, constraint_state, rigid_info, rigid_config, n_envs)

    constraint_state.n_solver_iters[()] = 0
    # The decomposed graph iterates while its counter is positive (see _kernel_solve_graph in solver_breakdown.py)
    constraint_state.n_iters_left[()] = rigid_info.iterations[None]

    if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton and rigid_config.enable_tiled_island_seed):
        # The tiled seed: every island's Hessian block assembled into nt_H, then factored and solved in its shared
        # tile, the same barrier-free factor the decomposed graph runs every iteration. The factor reads nt_H without
        # consuming it, so the graph starts from the assembled Hessian and maintains it from its first iteration on
        # (see _kernel_solve_graph), the coupled elliptic-cone block bracketed around the factor as the graph does. The
        # monolith keeps the cone in the L it persists, so the removal runs for the graph's seed alone.
        func_island_hessian_assemble_all(island_state, constraint_state, rigid_info, rigid_config)
        func_wrap_cone_hessian(
            island_state, constraint_state, rigid_config, is_removal=False, above_cap_only=False, is_enabled=True
        )
        if qd.static(not rigid_config.has_scalar_seed_factor):
            func_update_gradient_no_solve(dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config)
            if qd.static(rigid_config.enable_tree_hessian):
                func_solve_islands_trees(dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config)
            func_island_tiled_factor_solve_all(
                constraint_state.grad,
                constraint_state.Mgrad,
                island_state,
                constraint_state,
                rigid_info,
                rigid_config,
                skip_above_cap,
                write_L,
            )
    else:
        # Where the solve is seeded one env per thread (see has_per_env_solve_seed in rigid/data.py), the factor, the
        # gradient and the convergence certificate are left to the per-env seed at the end of this kernel.
        if qd.static(
            rigid_config.solver_type == gs.constraint_solver.Newton and not rigid_config.has_per_env_solve_seed
        ):
            # Seed the initial Hessian factor. The decomposed graph is linesearch-first, so its first linesearch
            # consumes the search direction computed here (this kernel is its "iteration 0"; the graph then computes
            # each subsequent direction at the end of an iteration).
            # compute_envelope=True computes each island's structural skyline envelope once, reused per iteration.
            func_hessian_and_cholesky_factor_direct(
                island_state, constraint_state, rigid_info, rigid_config, compute_envelope=True
            )

        if qd.static(not rigid_config.has_per_env_solve_seed):
            # Initial gradient (Mgrad = H^-1 grad for Newton, grad for CG), the decomposed arm's first search direction
            func_update_gradient(
                dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config, is_seed=True
            )


@qd.func
def func_solve_init_post(
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    n_envs: int,
    write_L: bool,
):
    B = dyn_state.dofs.acc_smooth.shape[1]
    n_dofs = dyn_state.dofs.acc_smooth.shape[0]
    if qd.static(
        rigid_config.solver_type == gs.constraint_solver.Newton
        and rigid_config.enable_tiled_island_seed
        and not rigid_config.has_scalar_seed_factor
    ):
        func_wrap_cone_hessian(
            island_state,
            constraint_state,
            rigid_config,
            is_removal=True,
            above_cap_only=False,
            is_enabled=not write_L,
        )

    qd.loop_config(name="assign_search", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_d, i_b in qd.ndrange(n_dofs, B, axes=qd.static((1, 0) if rigid_config.enable_constraint_env_first else None)):
        constraint_state.search[i_d, i_b] = -constraint_state.Mgrad[i_d, i_b]

    if qd.static(
        not rigid_config.requires_grad
        and not rigid_config.enable_mujoco_compatibility
        and not rigid_config.has_per_env_solve_seed
    ):
        # The certificate uses the seed gradient, so func_solve_seed_per_env checks its own seed.
        # A differentiable forward solve first tests convergence after a line search.
        # TODO: Remove the MuJoCo compatibility gate once on MuJoCo 3.11, which carries this criterion natively.
        if qd.static(rigid_config.enable_cooperative_constraint_kernels):
            BLOCK_DIM = qd.static(32)
            qd.loop_config(name="certify_converged", block_dim=BLOCK_DIM)
            for i_b, tid in qd.ndrange(B, BLOCK_DIM):
                if constraint_state.n_rows[i_b] > 0:
                    is_improved = False
                    if qd.static(rigid_config.is_single_island):
                        is_improved = linesearch.func_exit_island(
                            0,
                            i_b,
                            tid,
                            island_state,
                            constraint_state,
                            rigid_info,
                            rigid_config,
                            n_lanes=BLOCK_DIM,
                            certify=True,
                        )
                    else:
                        is_improved = linesearch.func_exit_islands_coop_per_env(
                            i_b, tid, island_state, constraint_state, rigid_info, rigid_config, certify=True
                        )
                    if tid == 0:
                        constraint_state.is_improved[i_b] = is_improved
        else:
            qd.loop_config(name="certify_converged", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
            for i_b in range(n_envs):
                if constraint_state.n_rows[i_b] > 0:
                    constraint_state.is_improved[i_b] = linesearch.func_exit_islands_serial_per_env(
                        i_b, island_state, constraint_state, rigid_info, rigid_config, certify=True
                    )

    if qd.static(rigid_config.has_per_env_solve_seed):
        # A fully-asleep env has no awake DOF to move, so its solve is a no-op that neither arm iterates.
        qd.loop_config(name="solve_seed", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL, block_dim=32)
        for i_b in range(n_envs):
            has_awake_work = constraint_state.n_rows[i_b] > 0
            if qd.static(rigid_config.use_hibernation):
                has_awake_work = has_awake_work and rigid_info.n_awake_dofs[i_b] > 0
            if has_awake_work:
                func_solve_seed_per_env(
                    i_b, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config
                )
            else:
                constraint_state.is_improved[i_b] = False

    # A free island starts at its exact solution, the unconstrained acceleration.
    qd.loop_config(name="settle_free_islands", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(n_envs):
        is_improved_any = False
        for i_island in range(island_state.n_islands[i_b]):
            if constraint_state.island.row_slices.n_items[i_island, i_b] == 0:
                constraint_state.island.is_improved[i_island, i_b] = False
            if constraint_state.island.is_improved[i_island, i_b]:
                is_improved_any = True
        if not is_improved_any:
            constraint_state.is_improved[i_b] = False


@qd.kernel(fastcache=True)
def kernel_solve_init(
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    n_envs: int,
    write_L: bool,
):
    func_solve_init_pre(
        dyn_state,
        island_state,
        constraint_state,
        dyn_info,
        rigid_info,
        rigid_config,
        n_envs,
        skip_above_cap=False,
        write_L=write_L,
    )
    func_solve_init_post(
        dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config, n_envs, write_L=write_L
    )


@qd.func
def func_solve_iter_per_env(
    i_b: int,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    errno: qd.Tensor,
):
    """One Newton / CG iteration of one env, every pass confined to the islands still iterating.

    The iteration runs the line search and step, the constraint update, the Hessian factor, the gradient, the exit test
    and the next search direction. A converged island stands still and costs nothing while the others iterate on (see
    is_improved in IslandSolve). The line search and the exit test run per island in lockstep (see linesearch.py), each
    island holding its own direction, step and convergence state.
    """
    constraint_state.is_improved[i_b] = linesearch.func_linesearch_islands_serial_per_env(
        i_b, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config, errno
    )

    if constraint_state.is_improved[i_b]:
        func_update_constraint_per_env(i_b, island_state, constraint_state, rigid_config, skip_settled_islands=True)

        if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
            # Within a step jac, M and efc_D are fixed, so H = M + J.T diag(D active) J depends only on the active mask.
            # The linesearch only moves qacc. kernel_solve_init already seeded the factor (nt_H holds L for the
            # seed's active set, and update_constraint above set was_active to it), so every iteration maintains it
            # by a rank-1 update/downdate per row that flipped active, a degenerate downdate falling back to a direct
            # refactor of the island. The CPU skyline path also refactors an island directly where the flips outnumber
            # what its envelope makes cheaper to update (see func_factor_incremental_or_direct_per_island).
            if qd.static(rigid_config.enable_signorini_contact):
                # A damped update leaves the latch off the normal force of the residuals the incremental update
                # reconstructs the previous disc block from, so the factor is rebuilt.
                func_hessian_and_cholesky_factor_direct_per_env(
                    i_b, island_state, constraint_state, rigid_info, rigid_config
                )
            elif qd.static(rigid_config.sparse_solve):
                for i_island in range(island_state.n_islands[i_b]):
                    if constraint_state.island.is_improved[i_island, i_b] and not func_is_tree_island(
                        i_island, i_b, constraint_state, rigid_config
                    ):
                        func_factor_incremental_or_direct_per_island(
                            i_b, i_island, island_state, constraint_state, rigid_info, rigid_config
                        )
            else:
                is_tree = False
                if qd.static(rigid_config.is_single_island):
                    is_tree = func_is_tree_island(0, i_b, constraint_state, rigid_config)
                if not is_tree:
                    func_hessian_and_cholesky_factor_incremental_per_env(
                        i_b, island_state, constraint_state, rigid_info, rigid_config
                    )

        func_update_gradient_per_env(i_b, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config)

        constraint_state.is_improved[i_b] = linesearch.func_exit_islands_serial_per_env(
            i_b, island_state, constraint_state, rigid_info, rigid_config, certify=False
        )


@qd.func
def func_solve_seed_per_env(
    i_b: int,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Seed the Newton solve of one env with its Hessian factor, its gradient, its first search direction and its
    convergence certificate.

    kernel_solve_init runs it one env per thread, for both solve arms, where the solve is seeded per env (see
    has_per_env_solve_seed in rigid/data.py). The Hessian block of the env is already assembled into nt_H where the
    tiled seed is on (see has_scalar_seed_factor), so only its factor remains to compute there.
    """
    n_dofs = constraint_state.qacc.shape[0]

    if qd.static(rigid_config.enable_tiled_island_seed):
        if not func_is_tree_island(0, i_b, constraint_state, rigid_config):
            func_hessian_and_cholesky_factor_direct_per_island(
                i_b, 0, island_state, constraint_state, rigid_info, rigid_config, is_hessian_assembled=True
            )
    else:
        func_hessian_and_cholesky_factor_direct_per_env(
            i_b, island_state, constraint_state, rigid_info, rigid_config, compute_envelope=True
        )
    func_update_gradient_per_env(i_b, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config)
    for i_d in range(n_dofs):
        constraint_state.search[i_d, i_b] = -constraint_state.Mgrad[i_d, i_b]
    if qd.static(not rigid_config.requires_grad and not rigid_config.enable_mujoco_compatibility):
        # Certificate gating: see kernel_solve_init.
        constraint_state.is_improved[i_b] = linesearch.func_exit_islands_serial_per_env(
            i_b, island_state, constraint_state, rigid_info, rigid_config, certify=True
        )


def _get_config(*args, **kwargs):
    # Positional index of rigid_config in solve_body's signature.
    return args[5] if len(args) > 5 else kwargs["rigid_config"]


def _get_geometry_hash(
    dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config, _n_iterations, errno
):
    # The dispatcher keeps the key of every geometry it has timed for the lifetime of the process, so the key must hold
    # no reference to the solver data, which would outlive the scene otherwise.
    return hash((constraint_state.jac.shape, rigid_config, _n_iterations))


@qd.kernel(fastcache=True)
def kernel_replay_constraint_forces(
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    n_envs: int,
):
    func_initialize_constraint_forces(dyn_state, island_state, constraint_state, rigid_info, rigid_config, n_envs)


def solve_body_replay(
    dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config, _n_iterations, errno
):
    """Replay the recorded acceleration without another iteration, even if the solve reached its iteration limit."""
    kernel_replay_constraint_forces(
        dyn_state, island_state, constraint_state, rigid_info, rigid_config, n_envs=dyn_state.dofs.acc_smooth.shape[1]
    )


# The replay of a step restores the solution of the solve rather than searching for it again (see replayed_by)
@replayed_by(solve_body_replay, outputs=("constraint_state.qacc",))
@qd.perf_dispatch(
    get_geometry_hash=_get_geometry_hash,
    first_warmup=1,
    warmup=0,
    active=2,
    repeat_after_count=300,
    repeat_after_seconds=0,
)
def solve_body(
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    _n_iterations: int,
    errno: qd.Tensor,
) -> None: ...


@qd.kernel(fastcache=True)
def _kernel_solve_monolith(
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    errno: qd.Tensor,
):
    B = constraint_state.grad.shape[1]

    # The monolith arm solves each env whole (32 envs packed per warp), the islands changing only the block structure of
    # the per-env factor (see func_solve_iter_per_env). Per-island parallelism is the decomposed arm's job.
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL, block_dim=32)
    for i_b in range(B):
        # A fully-asleep env has no awake DOF to move, so its Newton solve is a no-op. Skip the whole iteration loop
        # so step time tracks the awake set, not the total link count.
        has_awake_work = constraint_state.n_rows[i_b] > 0
        if qd.static(rigid_config.use_hibernation):
            has_awake_work = has_awake_work and rigid_info.n_awake_dofs[i_b] > 0
        if has_awake_work:
            for _ in range(rigid_info.iterations[None]):
                # Checked at the top so a solve certified converged on its seed runs zero iterations.
                if not constraint_state.is_improved[i_b]:
                    break
                func_solve_iter_per_env(
                    i_b, dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config, errno
                )
        else:
            constraint_state.is_improved[i_b] = False


@solve_body.register(
    # Runs whenever the decomposed arm is not specifically preferred, see _kernel_solve_monolith
    is_compatible=lambda *args, **kwargs: _get_config(*args, **kwargs).prefer_decomposed_solver != 1
)
def solve_body_monolith(
    dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config, _n_iterations, errno
):
    # The arm owns its init, which groups the rows by island, factors (persisting L in nt_H for the incremental
    # iterations) and seeds the gradient the packed-env body consumes: the dispatcher may run the other arm on the next
    # step while autotuning.
    kernel_solve_init(
        dyn_state,
        island_state,
        constraint_state,
        dyn_info,
        rigid_info,
        rigid_config,
        n_envs=dyn_state.dofs.acc_smooth.shape[1],
        write_L=True,
    )
    _kernel_solve_monolith(dyn_state, island_state, constraint_state, dyn_info, rigid_info, rigid_config, errno)


# =====================================================================================================================
# ==================================================== Finalization ===================================================
# =====================================================================================================================


@qd.func
def func_contact_constraint_wrench(
    i_c_: int,
    i_b: int,
    i_c_start: int,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    """Compute the wrench (linear force plus angular torque) of an awake contact from its solved constraint rows.

    Only awake contacts have rows. They form a contiguous block in contact order, starting at the first contact
    after the sleepers. When the block ends the row list, count from the end to skip the variable number of limits.
    """
    i_c = collider_state.contact_sort_idx[i_c_, i_b]
    contact_data_normal = collider_state.contact_data.normal[i_c, i_b]
    contact_data_friction = collider_state.contact_data.friction[i_c, i_b]

    ROWS_PER_CONTACT = qd.static(rigid_config.rows_per_contact)
    i_row_start = 0
    if qd.static(rigid_config.has_trailing_contact_rows):
        i_row_start = constraint_state.n_rows[i_b] - (collider_state.n_contacts[i_b] - i_c_) * ROWS_PER_CONTACT
    else:
        nef = constraint_state.n_rows_equality[i_b] + constraint_state.n_rows_frictionloss[i_b]
        i_row_start = nef + (i_c_ - i_c_start) * ROWS_PER_CONTACT
    force = qd.Vector.zero(gs.qd_float, 3)
    torque = qd.Vector.zero(gs.qd_float, 3)
    d1, d2 = gu.qd_orthogonals(contact_data_normal)
    if qd.static(rigid_config.enable_elliptic_friction):
        # The cone rows [normal, t1, t2(, spin)(, roll1, roll2)] are contiguous in the contact segment.
        # The spin and rolling rows carry torque only, so the linear contact force sums the first three.
        force = -contact_data_normal * constraint_state.efc_force[i_row_start, i_b]
        force = force + d1 * constraint_state.efc_force[i_row_start + 1, i_b]
        force = force + d2 * constraint_state.efc_force[i_row_start + 2, i_b]
        if qd.static(rigid_config.enable_torsional_friction):
            if collider_state.contact_data.friction_torsional[i_c, i_b] > 0.0:
                torque = torque - contact_data_normal * constraint_state.efc_force[i_row_start + 3, i_b]
        if qd.static(rigid_config.enable_rolling_friction):
            if collider_state.contact_data.friction_rolling[i_c, i_b] > 0.0:
                torque = torque + d1 * constraint_state.efc_force[i_row_start + 4, i_b]
                torque = torque + d2 * constraint_state.efc_force[i_row_start + 5, i_b]
    else:
        for i_row_ in qd.static(range(4)):
            d = (2 * (i_row_ % 2) - 1) * (d1 if i_row_ < 2 else d2)
            lin_dir = d * contact_data_friction - contact_data_normal
            force = force + lin_dir * constraint_state.efc_force[i_row_start + i_row_, i_b]
        # The torsional and rolling pyramid pairs mix the spin and tangent axes through the angular Jacobian. Their
        # linear part is the shared normal opposition.
        if qd.static(rigid_config.enable_torsional_friction):
            for i_row_ in qd.static(range(4, ROWS_PER_CONTACT)):
                force = force - contact_data_normal * constraint_state.efc_force[i_row_start + i_row_, i_b]
            friction_torsional = collider_state.contact_data.friction_torsional[i_c, i_b]
            if friction_torsional > 0.0:
                f_torsion = (
                    constraint_state.efc_force[i_row_start + 5, i_b] - constraint_state.efc_force[i_row_start + 4, i_b]
                )
                torque = torque + (friction_torsional * f_torsion) * contact_data_normal
        if qd.static(rigid_config.enable_rolling_friction):
            friction_rolling = collider_state.contact_data.friction_rolling[i_c, i_b]
            if friction_rolling > 0.0:
                f_roll_1 = (
                    constraint_state.efc_force[i_row_start + 7, i_b] - constraint_state.efc_force[i_row_start + 6, i_b]
                )
                f_roll_2 = (
                    constraint_state.efc_force[i_row_start + 9, i_b] - constraint_state.efc_force[i_row_start + 8, i_b]
                )
                torque = torque + (friction_rolling * f_roll_1) * d1 + (friction_rolling * f_roll_2) * d2
    return force, torque


@qd.func
def func_update_contact_force(
    collider_state: ColliderState, constraint_state: ConstraintState, rigid_config: qd.template()
):
    B = collider_state.n_contacts.shape[0]

    # A kept contact of a sleeper (see n_contacts_hibernated in collider/data.py) has no row and keeps the force of the
    # last solve it took part in, so a resting sleeper keeps reporting the support force it is at rest under. Each awake
    # contact takes its own thread where loops run in parallel, and the serial path visits the existing contacts only.
    if qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL):
        qd.loop_config(serialize=True)
        for i_b in range(B):
            i_c_start = collider_state.n_contacts_hibernated[i_b]
            for i_c_ in range(i_c_start, collider_state.n_contacts[i_b]):
                i_c = collider_state.contact_sort_idx[i_c_, i_b]
                force, torque = func_contact_constraint_wrench(
                    i_c_, i_b, i_c_start, collider_state, constraint_state, rigid_config
                )
                collider_state.contact_data.force[i_c, i_b] = force
                if qd.static(rigid_config.enable_torsional_friction):
                    collider_state.contact_data.torque[i_c, i_b] = torque
    else:
        qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_c_, i_b in qd.ndrange(
            *collider_state.contact_sort_idx.shape, axes=qd.static(eoa(collider_state.contact_data.force))
        ):
            i_c_start = collider_state.n_contacts_hibernated[i_b]
            if i_c_ >= i_c_start and i_c_ < collider_state.n_contacts[i_b]:
                i_c = collider_state.contact_sort_idx[i_c_, i_b]
                force, torque = func_contact_constraint_wrench(
                    i_c_, i_b, i_c_start, collider_state, constraint_state, rigid_config
                )
                collider_state.contact_data.force[i_c, i_b] = force
                if qd.static(rigid_config.enable_torsional_friction):
                    collider_state.contact_data.torque[i_c, i_b] = torque


@qd.func
def func_resolve_post(
    dyn_state: DynState,
    island_state: IslandState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    run_noslip: qd.template(),
    errno: qd.Tensor,
):
    """Update the accelerations from the solved constraint forces, then the contact forces.

    The noslip iterations run on the friction forces in between when run_noslip is set.
    """
    if qd.static(rigid_config.enable_tree_hessian):
        # The solve goes without qfrc_constraint = J^T @ efc_force
        qd.loop_config(name="update_qfrc_islands", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_island, i_b in qd.ndrange(*constraint_state.island.is_improved.shape):
            if i_island < island_state.n_islands[i_b]:
                i_d_start = island_state.dof_slices.start[i_island, i_b]
                for i_d_ in range(island_state.dof_slices.n_items[i_island, i_b]):
                    i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
                    constraint_state.qfrc_constraint[i_d, i_b] = 0.0
                    if func_has_link_inertia(i_d, rigid_info):
                        rigid_info.dofs_link_force[i_d, i_b] = qd.Vector.zero(gs.qd_float, 6)
                if constraint_state.n_rows[i_b] > 0:
                    func_add_island_rows_force(
                        i_island, i_b, 1.0, constraint_state.qfrc_constraint, constraint_state, rigid_info
                    )
                func_fold_island_force(
                    i_island, i_b, constraint_state.qfrc_constraint, dyn_state, island_state, rigid_info
                )
    func_update_qacc(dyn_state, constraint_state, rigid_config, errno)
    if qd.static(run_noslip):
        constraint_noslip.func_noslip(
            dyn_state, island_state, collider_state, constraint_state, rigid_info, rigid_config
        )
    func_update_contact_force(collider_state, constraint_state, rigid_config)


@qd.kernel(fastcache=True)
def kernel_resolve_post(
    dyn_state: DynState,
    island_state: IslandState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    run_noslip: qd.template(),
    errno: qd.Tensor,
):
    """Run func_resolve_post on its own, outside the substep graph that captures it (see kernel_substep_post)."""
    func_resolve_post(
        dyn_state, island_state, collider_state, constraint_state, rigid_info, rigid_config, run_noslip, errno
    )


@qd.func
def func_update_qacc(
    dyn_state: DynState, constraint_state: ConstraintState, rigid_config: qd.template(), errno: qd.Tensor
):
    B = dyn_state.dofs.acc.shape[1]

    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_d, i_b in qd.ndrange(*dyn_state.dofs.acc.shape, axes=qd.static(eoa(dyn_state.dofs.acc))):
        # A hibernated dof is left out of the solve, so its zero acceleration and last awake forces stand.
        is_awake = True
        if qd.static(rigid_config.use_hibernation):
            is_awake = not dyn_state.dofs.is_hibernated[i_d, i_b]
        if is_awake:
            dyn_state.dofs.acc[i_d, i_b] = constraint_state.qacc[i_d, i_b]
            dyn_state.dofs.force[i_d, i_b] = (
                dyn_state.dofs.qf_smooth[i_d, i_b] + constraint_state.qfrc_constraint[i_d, i_b]
            )
            constraint_state.qacc_ws[i_d, i_b] = constraint_state.qacc[i_d, i_b]
            if qd.math.isnan(constraint_state.qacc[i_d, i_b]):
                errno[i_b] = errno[i_b] | RIGID_ERROR_CODE.INVALID_FORCE_NAN

    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(B):
        constraint_state.is_warmstart[i_b] = True
