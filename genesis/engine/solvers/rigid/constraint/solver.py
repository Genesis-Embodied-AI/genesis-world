from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.simt as su
from genesis.engine.solvers.rigid.abd.forward_dynamics import func_solve_mass_batch, func_vel_at_point
from genesis.engine.solvers.rigid.abd.misc import (
    func_hibernate_island_if_settled,
    func_list_item,
    func_list_range_start,
    func_wakeup_island,
    linear_to_lower_tri,
)
from genesis.engine.solvers.rigid.collider.data import ColliderState
from genesis.engine.solvers.rigid.data import DynInfo, DynState, LinksState, RigidErrorCode, RigidInfo
from genesis.grad.bridge import no_grad, replayed_by
from genesis.utils.data import DataItem, eoa, iter_data
from genesis.utils.misc import (
    assign_indexed_tensor,
    broadcast_tensor,
    indices_to_mask,
    qd_to_numpy,
    qd_to_torch,
)

from ..collider.contact import func_add_contacts_force_to_links
from . import backward as backward_constraint_solver, linesearch, noslip as constraint_noslip
from .data import ConstraintState
from .island import (
    func_build_islands,
    func_build_islands_coop,
    func_build_single_island,
    func_build_single_island_coop,
    func_group_constraints_by_island,
    func_group_constraints_by_island_coop,
    func_reorder_island_dofs,
    func_sort_contacts,
    func_sort_contacts_coop,
)


def cholesky_tile_size_for(n_dofs):
    """Return the tile size of the register Cholesky kernels for a system of dofs.

    It is 16 where one tile of 16 lanes holds the system, or where tiles of 32 lanes would leave most lanes idle (33 to
    48 dofs), and 32 otherwise.
    """
    return 16 if (n_dofs <= 16 or 32 < n_dofs <= 48) else 32


def cholesky_packed_tile_shape(max_dofs):
    """Return the shape of the shared tile of the tiled factor of a block of dofs.

    The tile stacks the blocks of the lower triangle, each a square of the tile size (see cholesky_tile_size_for)
    padded by one column against bank conflicts (see func_packed_tile_pos). The sizes are native integers, as the
    shared array takes them.
    """
    tile_size = cholesky_tile_size_for(max_dofs)
    n_blocks = (max_dofs + tile_size - 1) // tile_size
    n_rows = min(tile_size, max_dofs)
    return int(n_blocks * (n_blocks + 1) // 2 * n_rows), int(n_rows + 1)


def island_tile_caps(cap_first, cap_last):
    """Return the ascending dof caps of the shared tiles of the per-island factor (see island_tile_cap_first)."""
    caps = []
    cap = cap_first
    while cap < cap_last:
        caps.append(cap)
        cap *= 2
    caps.append(cap_last)
    return tuple(caps)


@qd.func
def _func_clear_jac_row(i_con: int, i_b: int, constraint_state: ConstraintState):
    """Zero one row of the constraint Jacobian.

    Only the dofs of the support last recorded for row i_con are cleared, the row being zero elsewhere: every writer of
    a row records its support, and a cleared env records empty supports over zero rows (see
    constraint_solver_kernel_clear).
    """
    for i_d_ in range(constraint_state.jac_n_dofs[i_con, i_b]):
        i_d = constraint_state.jac_dofs_idx[i_con, i_d_, i_b]
        constraint_state.jac[i_con, i_d, i_b] = gs.qd_float(0.0)


@qd.func
def _append_relevant_dof(
    i_con: qd.int32, i_d: qd.int32, i_b: qd.int32, n: qd.int32, dedup: qd.int32, constraint_state: ConstraintState
):
    """Append dof i_d to jac_dofs_idx[i_con, :n, i_b] unless already present, returning the new count.

    A row coupling two links of the same kinematic tree walks both ancestor chains, so shared ancestor DOFs come up
    twice: every sparse consumer (J.v / J^T.v products, Hessian assembly, noslip residuals) treats the list as a set,
    and appending duplicates blindly can push the count past the row capacity (see jac_dofs_idx in constraint/data.py),
    spilling into the next row. The serialized CPU assembly rebuilds rows in index order and self-heals the spill, but
    the parallel GPU assembly does not, leaving clobbered supports. Duplicates only ever arise while walking the second
    chain of a row whose links share a kinematic root, so callers pass dedup=False everywhere else and the O(n) scan
    (which costs >10% on contact-heavy free-body scenes) is skipped.
    """
    is_new = True
    if dedup:
        for j in range(n):
            if constraint_state.jac_dofs_idx[i_con, j, i_b] == i_d:
                is_new = False
    if is_new:
        constraint_state.jac_dofs_idx[i_con, n, i_b] = i_d
        n = n + 1
    return n


@qd.func
def _sort_relevant_dofs_descending(
    i_con: qd.int32, i_b: qd.int32, n: qd.int32, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Insertion sort jac_dofs_idx[i_con, :n, i_b] in descending order.

    Only the sparse skyline / incremental Cholesky relies on globally descending DOF order; the J.v / J^T.v products
    and the per-island solves are order-independent. So the sort is skipped unless sparse_solve is set - it is a
    serial (data-dependent) loop that would otherwise serialize the parallel contact-assembly kernel on GPU. The
    array is typically <= 14 elements, so O(n^2) is fine.
    """
    if qd.static(rigid_config.sparse_solve):
        for i in range(1, n):
            key = constraint_state.jac_dofs_idx[i_con, i, i_b]
            j = i - 1
            while j >= 0 and constraint_state.jac_dofs_idx[i_con, j, i_b] < key:
                constraint_state.jac_dofs_idx[i_con, j + 1, i_b] = constraint_state.jac_dofs_idx[i_con, j, i_b]
                j -= 1
            constraint_state.jac_dofs_idx[i_con, j + 1, i_b] = key


if TYPE_CHECKING:
    from genesis.engine.solvers.rigid.rigid_solver import RigidSolver


class ConstraintSolver:
    def __init__(self, rigid_solver: "RigidSolver"):
        self._solver = rigid_solver
        self._collider = rigid_solver.collider

        self._solver_type = rigid_solver._options.constraint_solver
        self._n_iterations = int(rigid_solver._options.iterations)
        self.tolerance = rigid_solver._options.tolerance
        self.ls_iterations = rigid_solver._options.ls_iterations
        self.ls_tolerance = rigid_solver._options.ls_tolerance
        # Effective (CPU-gated) sparsity flag, resolved in the static config; the raw option may differ on GPU.
        self.sparse_solve = rigid_solver.rigid_config.sparse_solve

        # Note that it must be over-estimated because friction parameters and joint limits may be updated dynamically.
        # * rows_per_contact constraints per contact, bounded by the post-pruning contact budget enforced by the
        #   collider
        # * 1 constraint per 1DoF joint limit (upper and lower, if not inf)
        # * 1 constraint per dof frictionloss
        # * up to 6 constraints per equality (weld)
        # * 1 more constraint per dynamic constraint (a screw adds a friction row and a limit row to its 5 equality rows)
        # The collider resolves the option 'max_contacts' (see 'max_contacts' in 'Collider._init_collision_fields')
        rows_per_contact = rigid_solver.rigid_config.rows_per_contact
        self.len_constraints = (
            rows_per_contact * rigid_solver._options.max_contacts
            + sum(joint.type in (gs.JOINT_TYPE.REVOLUTE, gs.JOINT_TYPE.PRISMATIC) for joint in self._solver.joints)
            + self._solver.n_dofs
            + self._solver.n_candidate_equalities_ * 6
            + self._solver._options.max_dynamic_constraints
        )
        self.len_constraints_ = max(1, self.len_constraints)

        solver, config = self._solver, rigid_solver.rigid_config
        # A Jacobian row reaches the dofs of the kinematic chains of the two links it couples. Each pass of the walk
        # moves every link one ancestor up, adding the dofs of the ancestor it passes to its chain.
        links_n_dofs = np.array([link.n_dofs for link in solver.links], dtype=gs.np_int)
        links_parent_idx = np.array([link.parent_idx for link in solver.links], dtype=gs.np_int)
        links_chain_n_dofs = links_n_dofs.copy()
        links_ancestor_idx = links_parent_idx
        while (links_ancestor_idx >= 0).any():
            has_ancestor = links_ancestor_idx >= 0
            links_chain_n_dofs += np.where(has_ancestor, links_n_dofs[links_ancestor_idx], 0)
            links_ancestor_idx = np.where(has_ancestor, links_parent_idx[links_ancestor_idx], -1)
        # One update slot per fused update of the per-island factor, one for the whole-env factor of a single island
        nt_vec_n_slots = config.hessian_rank_update_batch if self.sparse_solve or not config.is_single_island else 1
        n_tile_classes = len(island_tile_caps(config.island_tile_cap_first, config.island_tile_cap_last))
        # A CPU thread, like serialized execution, runs its environments one after the other
        is_env_by_env = config.backend == gs.cpu or config.para_level < gs.PARA_LEVEL.ALL
        self.constraint_state = ConstraintState(
            sizes=dict(
                envs=solver.n_envs_,
                dofs=solver.n_dofs_,
                links=solver.n_links_,
                trees=solver.n_trees_,
                constraints=self.len_constraints_,
                contacts=rigid_solver._options.max_contacts,
                rows_per_contact=rows_per_contact,
                nt_vec_slots=nt_vec_n_slots,
                jac_dofs=min(solver.n_dofs_, max(2, 2 * links_chain_n_dofs.max(initial=0))),
                noslip_lanes=32 if config.enable_cooperative_noslip else 1,
                tile_classes=n_tile_classes,
            ),
            env_first={
                "cooperative_rows": config.constraint_layout_batch_first,
                "jacobian_rows": config.enable_cooperative_constraint_kernels or is_env_by_env,
                "serial_rows": is_env_by_env,
                ConstraintState.nt_H_cone_free_diag: True,
            },
            # The noslip columns hold the environments (see noslip_MinvJT), stored first along with the rows
            layout={ConstraintState.noslip_MinvJT: (1, 0) if config.constraint_layout_batch_first else None},
            unused=dict(
                newton=config.solver_type != gs.constraint_solver.Newton,
                cone_incremental=not (config.enable_elliptic_friction and config.backend == gs.cpu),
                signorini=not config.enable_signorini_contact,
                cone_free_reuse=not config.enable_cone_free_hessian_reuse,
                noslip=solver._options.noslip_iterations == 0,
                noslip_cooperative=not config.enable_cooperative_noslip,
                hibernation=not solver._use_hibernation,
                rcm=not config.sparse_solve,
                island_contacts=not (config.sparse_solve or config.enable_cooperative_constraint_kernels),
                worklists=not (config.enable_tiled_island_seed and not config.is_single_island),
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
        self.constraint_state.qd_n_equalities.from_numpy(
            np.full((self._solver.n_envs_,), self._solver.n_equalities, dtype=gs.np_int)
        )

        rigid_solver.changelog.register_arrays(self.data)
        rigid_solver.changelog.register_cleaner(self.reset)

        cs = self.constraint_state
        self.qd_n_equalities = cs.qd_n_equalities
        self.jac = cs.jac
        self.diag = cs.diag
        self.aref = cs.aref
        self.jac_n_dofs = cs.jac_n_dofs
        self.jac_dofs_idx = cs.jac_dofs_idx
        self.n_constraints = cs.n_constraints
        self.n_constraints_equality = cs.n_constraints_equality
        self.n_constraints_frictionloss = cs.n_constraints_frictionloss
        self.n_constraints_cone = cs.n_constraints_cone
        self.improved = cs.improved
        self.Jaref = cs.Jaref
        self.Ma = cs.Ma
        self.Ma_ws = cs.Ma_ws
        self.grad = cs.grad
        self.Mgrad = cs.Mgrad
        self.search = cs.search
        self.efc_D = cs.efc_D
        self.efc_force = cs.efc_force
        self.active = cs.active
        self.prev_active = cs.prev_active
        self.qfrc_constraint = cs.qfrc_constraint
        self.qacc = cs.qacc
        self.qacc_ws = cs.qacc_ws
        self.cost_ws = cs.cost_ws
        self.cost = cs.cost
        self.mv = cs.mv
        self.jv = cs.jv
        if self._solver_type == gs.constraint_solver.CG:
            self.cg_prev_grad = cs.cg_prev_grad
            self.cg_prev_Mgrad = cs.cg_prev_Mgrad
        if self._solver_type == gs.constraint_solver.Newton:
            self.nt_H = cs.nt_H
            self.nt_vec = cs.nt_vec

        self.reset()

        # A static link belongs to no tree, so the partition build labels it with no island (see func_build_islands):
        # its slot of links_island_idx holds -1 for the life of the scene. The hibernated-island daisy chain must start
        # empty (-1 = no successor); it persists across steps, written when an island hibernates and cleared on wakeup.
        self.constraint_state.island.links_island_idx.fill(-1)
        if self._solver._use_hibernation:
            self.constraint_state.island.hibernated_next_link.fill(-1)
        # A single-island scene keeps one island holding the links of its one tree. The labels of these links, and under
        # hibernation the list of the links of the island that the sleep and wake paths read, are written once here.
        # The partition build leaves them (see func_build_single_island). The reads are copies, since a view of an array
        # on CPU is read-only.
        if self._solver.rigid_config.is_single_island:
            links_idx = np.flatnonzero(qd_to_numpy(self._solver.rigid_info.links_tree_idx) == 0)
            links_island_idx = qd_to_numpy(self.constraint_state.island.links_island_idx, copy=True)
            links_island_idx[links_idx] = 0
            self.constraint_state.island.links_island_idx.from_numpy(links_island_idx)
            if self._solver._use_hibernation:
                link_id = qd_to_numpy(self.constraint_state.island.link_id, copy=True)
                link_id[: len(links_idx)] = links_idx[:, None]
                self.constraint_state.island.link_id.from_numpy(link_id)
                for link_slice in (
                    self.constraint_state.island.link_slices.n,
                    self.constraint_state.island.link_slices.curr,
                ):
                    link_slice_np = qd_to_numpy(link_slice, copy=True)
                    link_slice_np[0] = len(links_idx)
                    link_slice.from_numpy(link_slice_np)

    @property
    def data(self) -> Iterator[DataItem]:
        """Yield every array of the constraint solver, tagged by kind (see 'Solver.data')."""
        yield from iter_data(self, "constraint_state")

    def reset(self, envs_idx=None):
        """Cold-start the constraint solve in the environments of a mask or of indices, all of them for None.

        The warm start is reset where it is stale before the next step reads it (see 'ChangeLog.register_cleaner').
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
            reset_fn = constraint_solver_kernel_masked_reset
        else:
            envs_idx, reset_fn = self._solver.sim.sanitize_envs_idx(envs_idx), constraint_solver_kernel_reset
        reset_fn(envs_idx, self.constraint_state, self._solver.rigid_config)

    def clear(self, envs_idx=None):
        """Remove the constraints of the environments 'envs_idx' (None for all of them), their warm start aside."""

        if gs.use_zerocopy:
            n_constraints = qd_to_torch(self.constraint_state.n_constraints, copy=False)
            n_constraints_equality = qd_to_torch(self.constraint_state.n_constraints_equality, copy=False)
            n_constraints_frictionloss = qd_to_torch(self.constraint_state.n_constraints_frictionloss, copy=False)
            n_constraints_cone = qd_to_torch(self.constraint_state.n_constraints_cone, copy=False)
            qd_n_equalities = qd_to_torch(self.constraint_state.qd_n_equalities, copy=False)
            n_eq = self._solver.n_equalities
            if isinstance(envs_idx, torch.Tensor) and envs_idx.dtype == torch.bool:
                n_constraints.masked_fill_(envs_idx, 0)
                n_constraints_equality.masked_fill_(envs_idx, 0)
                n_constraints_frictionloss.masked_fill_(envs_idx, 0)
                n_constraints_cone.masked_fill_(envs_idx, 0)
                qd_n_equalities.masked_fill_(envs_idx, n_eq)
            elif isinstance(envs_idx, torch.Tensor):
                n_constraints.scatter_(0, envs_idx, 0)
                n_constraints_equality.scatter_(0, envs_idx, 0)
                n_constraints_frictionloss.scatter_(0, envs_idx, 0)
                n_constraints_cone.scatter_(0, envs_idx, 0)
                qd_n_equalities.scatter_(0, envs_idx, n_eq)
            else:
                env_mask = indices_to_mask(envs_idx)
                assign_indexed_tensor(n_constraints, env_mask, 0)
                assign_indexed_tensor(n_constraints_equality, env_mask, 0)
                assign_indexed_tensor(n_constraints_frictionloss, env_mask, 0)
                assign_indexed_tensor(n_constraints_cone, env_mask, 0)
                assign_indexed_tensor(qd_n_equalities, env_mask, n_eq)
            if gs.backend == gs.metal:
                torch.mps.synchronize()
            return

        if not isinstance(envs_idx, torch.Tensor):
            envs_idx = self._solver.sim.sanitize_envs_idx(envs_idx)
        if isinstance(envs_idx, torch.Tensor) and envs_idx.dtype == torch.bool:
            fn = constraint_solver_kernel_masked_clear
        else:
            fn = constraint_solver_kernel_clear
        fn(envs_idx, self.constraint_state, self._solver.rigid_info, self._solver.rigid_config)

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
        # func_solve_init is launched by each dispatch entrypoint (func_solve_body_monolith / func_solve_decomposed),
        # not here: only the entrypoint statically knows its arm, which determines whether the init factor/gradient is
        # done (monolith) or skipped (decomposed re-factors in-loop).
        func_solve_body(
            self._solver.dyn_state,
            self.constraint_state,
            self._solver.dyn_info,
            self._solver.rigid_info,
            self._solver.rigid_config,
            self._n_iterations,
        )
        kernel_resolve_post(
            self._solver.dyn_state,
            self._collider.collider_state,
            self.constraint_state,
            self._solver.dyn_info,
            self._solver.rigid_info,
            self._solver.rigid_config,
            self._solver._options.noslip_iterations > 0,
            self._solver._errno,
        )

    def get_equality_constraints(self, as_tensor: bool = True, to_torch: bool = True):
        n_eqs = tuple(self.constraint_state.qd_n_equalities.to_numpy())
        n_envs = len(n_eqs)
        n_eqs_max = max(n_eqs)

        if as_tensor:
            out_size = n_envs * n_eqs_max
        else:
            *n_eqs_starts, out_size = np.cumsum(n_eqs)

        if to_torch:
            iout = torch.full((out_size, 3), -1, dtype=gs.tc_int, device=gs.device)
            fout = torch.zeros((out_size, 6), dtype=gs.tc_float, device=gs.device)
        else:
            iout = np.full((out_size, 3), -1, dtype=gs.np_int)
            fout = np.zeros((out_size, 6), dtype=gs.np_float)

        if n_eqs_max > 0:
            kernel_get_equality_constraints(
                iout, fout, self.constraint_state, self._solver.dyn_info, self._solver.rigid_config, as_tensor
            )

        if as_tensor:
            iout = iout.reshape((n_envs, n_eqs_max, 3))
            eq_type, obj_a, obj_b = (iout[..., i] for i in range(3))
            efc_force = fout.reshape((n_envs, n_eqs_max, 6))
            values = (eq_type, obj_a, obj_b, fout)
        else:
            if to_torch:
                iout_chunks = torch.split(iout, n_eqs)
                efc_force = torch.split(fout, n_eqs)
            else:
                iout_chunks = np.split(iout, n_eqs_starts)
                efc_force = np.split(fout, n_eqs_starts)
            eq_type, obj_a, obj_b = tuple(zip(*([data[..., i] for i in range(3)] for data in iout_chunks)))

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
        n_equalities = (eq_const_info["type"] >= 0).sum(dim=-1)
        if (n_equalities[envs_idx] >= self._solver.n_equalities + self._solver._options.max_dynamic_constraints).any():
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
            self.constraint_state,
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
            self.constraint_state,
            self._solver.dyn_info,
            self._solver.rigid_info,
            self._solver.rigid_config,
        )

    def backward(self):
        """Adjoint solve of the constraint force computation.

        The caller must pre-populate the upstream gradient constraint_state.dL_dqacc (see
        RigidSolver._constraint_force_grad)."""
        if not self._solver._requires_grad:
            gs.raise_exception("Please set `requires_grad` to True in SimOptions to enable differentiable mode.")

        # 1. We first need to find a solution to A^T * u = g system.
        backward_constraint_solver.kernel_solve_adjoint_u(
            self.constraint_state, self._solver.dyn_info, self._solver.rigid_info, self._solver.rigid_config
        )

        # 2. Using the solution u, we can compute the gradients of the input variables.
        backward_constraint_solver.kernel_compute_gradients(self.constraint_state, self._solver.rigid_info)


# =====================================================================================================================
# ================================================= Getters / Setters =================================================
# =====================================================================================================================


@qd.kernel(fastcache=True)
def kernel_get_equality_constraints(
    iout: qd.types.ndarray(),
    fout: qd.types.ndarray(),
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_config: qd.template(),
    is_padded: qd.template(),
):
    _B = constraint_state.qd_n_equalities.shape[0]
    n_eqs_max = gs.qd_int(0)

    # this is a reduction operation (global max), we have to serialize it
    # TODO: a good unittest and a better implementation from Quadrants for this kind of reduction
    qd.loop_config(serialize=True)
    for i_b in range(_B):
        n_eqs = constraint_state.qd_n_equalities[i_b]
        if n_eqs > n_eqs_max:
            n_eqs_max = n_eqs

    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(_B):
        i_c_start = gs.qd_int(0)
        i_e_start = gs.qd_int(0)
        if qd.static(is_padded):
            i_e_start = i_b * n_eqs_max
        else:
            for j_b in range(i_b):
                i_e_start = i_e_start + constraint_state.qd_n_equalities[j_b]

        for i_e_ in range(constraint_state.qd_n_equalities[i_b]):
            i_e = i_e_start + i_e_

            iout[i_e, 0] = dyn_info.equalities.eq_type[i_e_, i_b]
            iout[i_e, 1] = dyn_info.equalities.eq_obj1id[i_e_, i_b]
            iout[i_e, 2] = dyn_info.equalities.eq_obj2id[i_e_, i_b]

            eq_type = dyn_info.equalities.eq_type[i_e_, i_b]
            n_rows = 1
            if eq_type == gs.EQUALITY_TYPE.CONNECT:
                n_rows = 3
            elif eq_type == gs.EQUALITY_TYPE.WELD:
                n_rows = 6
            elif eq_type == gs.EQUALITY_TYPE.SCREW:
                n_rows = 5
            for i_c_ in range(n_rows):
                fout[i_e, i_c_] = constraint_state.efc_force[i_c_start + i_c_, i_b]
            i_c_start = i_c_start + n_rows


# =====================================================================================================================
# =================================================== Problem Setup ===================================================
# =====================================================================================================================

# ====================================== Reset and Clear Constraint Solver State ======================================


@qd.func
def func_reset_warm_start(i_b: int, constraint_state: ConstraintState):
    constraint_state.is_warmstart[i_b] = False
    for i_d in range(constraint_state.qacc_ws.shape[0]):
        constraint_state.qacc_ws[i_d, i_b] = 0.0


@no_grad
@qd.kernel(fastcache=True)
def constraint_solver_kernel_reset(
    envs_idx: qd.types.ndarray(), constraint_state: ConstraintState, rigid_config: qd.template()
):
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        func_reset_warm_start(i_b, constraint_state)


@no_grad
@qd.kernel(fastcache=True)
def constraint_solver_kernel_masked_reset(
    envs_mask: qd.types.ndarray(), constraint_state: ConstraintState, rigid_config: qd.template()
):
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(envs_mask.shape[0]):
        if envs_mask[i_b]:
            func_reset_warm_start(i_b, constraint_state)


@qd.func
def func_clear_constraint_counts_at_env(i_b: int, constraint_state: ConstraintState, rigid_info: RigidInfo):
    """Reset the constraint counts of env i_b (see constraint_solver_kernel_clear)."""
    constraint_state.n_constraints[i_b] = 0
    constraint_state.n_constraints_equality[i_b] = 0
    constraint_state.n_constraints_frictionloss[i_b] = 0
    constraint_state.n_constraints_cone[i_b] = 0
    constraint_state.qd_n_equalities[i_b] = rigid_info.n_equalities[None]


@qd.kernel(fastcache=True)
def constraint_solver_kernel_clear(
    envs_idx: qd.types.ndarray(), constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Clear the constraints of the given envs, every row of their Jacobian included (see _func_clear_jac_row)."""
    n_dofs = constraint_state.qacc_ws.shape[0]
    len_constraints = constraint_state.jac.shape[0]

    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        func_clear_constraint_counts_at_env(i_b, constraint_state, rigid_info)

    # One thread per row of an env, consecutive threads following the memory order of the layout so that their writes
    # coalesce (see constraint_layout_batch_first)
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_c, i_b_ in qd.ndrange(
        len_constraints,
        envs_idx.shape[0],
        axes=qd.static((1, 0) if rigid_config.constraint_layout_batch_first else None),
    ):
        i_b = envs_idx[i_b_]
        for i_d in range(n_dofs):
            constraint_state.jac[i_c, i_d, i_b] = gs.qd_float(0.0)
        constraint_state.jac_n_dofs[i_c, i_b] = 0


@qd.kernel(fastcache=True)
def constraint_solver_kernel_masked_clear(
    envs_mask: qd.types.ndarray(), constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Clear the constraints of the envs the mask selects (see constraint_solver_kernel_clear)."""
    n_dofs = constraint_state.qacc_ws.shape[0]
    len_constraints = constraint_state.jac.shape[0]

    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(envs_mask.shape[0]):
        if envs_mask[i_b]:
            func_clear_constraint_counts_at_env(i_b, constraint_state, rigid_info)

    # See constraint_solver_kernel_clear
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_c, i_b in qd.ndrange(
        len_constraints,
        envs_mask.shape[0],
        axes=qd.static((1, 0) if rigid_config.constraint_layout_batch_first else None),
    ):
        if envs_mask[i_b]:
            for i_d in range(n_dofs):
                constraint_state.jac[i_c, i_d, i_b] = gs.qd_float(0.0)
            constraint_state.jac_n_dofs[i_c, i_b] = 0


# ========================================= Register Pre-Defined Constraints ==========================================


@qd.func
def _func_contact_row_direction(
    i_friction: int,
    normal: qd.types.vector(3),
    d1: qd.types.vector(3),
    d2: qd.types.vector(3),
    friction: float,
    friction_torsional: float,
    friction_rolling: float,
    rigid_config: qd.template(),
):
    """Direction of collision row i_friction, as a translational part n and an angular part n_ang.

    Elliptic rows [normal, t1, t2(, spin)(, roll1, roll2)] follow the contact frame unmixed (the cone couples them in
    the solver; the spin and rolling rows' friction strength lives in their regularization, see the diag computation
    in _add_friction_constraint). Pyramidal rows are 2 opposing friction-mixed edges per tangent axis, then the
    torsional and rolling pairs mixing the spin and tangent axes through the angular jacobian.
    """
    n = -normal
    n_ang = qd.Vector.zero(gs.qd_float, 3)
    if qd.static(rigid_config.enable_elliptic_friction):
        if i_friction == 1:
            n = d1
        elif i_friction == 2:
            n = d2
        if qd.static(rigid_config.enable_torsional_friction):
            # The spin axis opposes the contact normal like the normal row. A zero coefficient must zero the whole
            # row: the cone never bounds a zero-weighted axis, so its regularization alone would leak a spurious
            # viscous torque.
            if i_friction == 3:
                n = qd.Vector.zero(gs.qd_float, 3)
                if friction_torsional > 0.0:
                    n_ang = -normal
        if qd.static(rigid_config.enable_rolling_friction):
            # The rolling axes follow the tangent rows' frame; a zero coefficient zeroes them like the spin row.
            if i_friction >= 4:
                n = qd.Vector.zero(gs.qd_float, 3)
                if friction_rolling > 0.0:
                    n_ang = d1 if i_friction == 4 else d2
    else:
        d = (2 * (i_friction % 2) - 1) * (d1 if i_friction < 2 else d2)
        n = d * friction - normal
        if qd.static(rigid_config.enable_torsional_friction):
            # A zero coefficient zeroes the pair (aref alongside, see _add_friction_constraint): the rows would
            # otherwise degenerate to two extra pure-normal rows that stiffen the normal response and report phantom
            # contact force.
            if i_friction >= 4 and i_friction < 6:
                n = qd.Vector.zero(gs.qd_float, 3)
                if friction_torsional > 0.0:
                    n = -normal
                    n_ang = ((2 * (i_friction % 2) - 1) * friction_torsional) * normal
        if qd.static(rigid_config.enable_rolling_friction):
            # The rolling pairs mix the tangent axes; a zero coefficient zeroes them like the torsional pair.
            if i_friction >= 6:
                n = qd.Vector.zero(gs.qd_float, 3)
                if friction_rolling > 0.0:
                    n = -normal
                    n_ang = ((2 * (i_friction % 2) - 1) * friction_rolling) * (d1 if i_friction < 8 else d2)
    return n, n_ang


@qd.func
def _add_friction_constraint(
    i_b: int,
    i_col_: int,
    i_friction: int,
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Add one collision row to the constraint Jacobian and write its matching diag/aref/efc_D scalars.

    Pyramidal: one of the rows_per_contact friction-basis rows. Elliptic: one cone row (normal at i_friction 0),
    coupled by the Newton solver into a single second-order friction cone. Torsional friction appends the spin axis
    to either basis.
    """
    EPS = rigid_info.EPS[None]

    collision_con_start = constraint_state.n_constraints[i_b]

    n_hib = collider_state.n_contacts_hibernated[i_b]
    i_col = collider_state.contact_sort_idx[n_hib + i_col_, i_b]
    i_la = collider_state.contact_data.link_a[i_col, i_b]
    i_lb = collider_state.contact_data.link_b[i_col, i_b]

    contact_data_pos = collider_state.contact_data.pos[i_col, i_b]
    contact_data_normal = collider_state.contact_data.normal[i_col, i_b]
    contact_data_friction = collider_state.contact_data.friction[i_col, i_b]
    contact_data_sol_params = collider_state.contact_data.sol_params[i_col, i_b]
    contact_data_penetration = collider_state.contact_data.penetration[i_col, i_b]

    I_la = [i_la, i_b] if qd.static(rigid_config.batch_links_info) else i_la
    I_lb = [i_lb, i_b] if qd.static(rigid_config.batch_links_info) else i_lb

    # One mark per contact: the driver launches one thread per friction row
    if i_friction == 0:
        dyn_state.links.is_constrained[i_la, i_b] = True
        if i_lb > -1:
            dyn_state.links.is_constrained[i_lb, i_b] = True

    d1, d2 = gu.qd_orthogonals(contact_data_normal)

    invweight = dyn_info.links.invweight[I_la][0]
    if i_lb > -1:
        invweight = invweight + dyn_info.links.invweight[I_lb][0]

    contact_data_friction_torsional = gs.qd_float(0.0)
    if qd.static(rigid_config.enable_torsional_friction):
        contact_data_friction_torsional = collider_state.contact_data.friction_torsional[i_col, i_b]
    contact_data_friction_rolling = gs.qd_float(0.0)
    if qd.static(rigid_config.enable_rolling_friction):
        contact_data_friction_rolling = collider_state.contact_data.friction_rolling[i_col, i_b]
    n, n_ang = _func_contact_row_direction(
        i_friction,
        contact_data_normal,
        d1,
        d2,
        contact_data_friction,
        contact_data_friction_torsional,
        contact_data_friction_rolling,
        rigid_config,
    )

    rows_per_contact = qd.static(rigid_config.rows_per_contact)
    n_con = collision_con_start + i_col_ * rows_per_contact + i_friction
    _func_clear_jac_row(n_con, i_b, constraint_state)

    con_n_dofs = 0
    jac_qvel = gs.qd_float(0.0)

    # Ancestors share a root center of mass. Factor the angular projection using (w x r) . n = w . (r x n).
    offset_a = contact_data_pos - dyn_state.links.root_COM[i_la, i_b]
    offset_b = gs.qd_vec3(0.0, 0.0, 0.0)
    if i_lb >= 0:
        offset_b = contact_data_pos - dyn_state.links.root_COM[i_lb, i_b]
    direction_ang_a = offset_a.cross(n) + n_ang
    direction_ang_b = offset_b.cross(n) + n_ang

    # Shared ancestors contribute equal contact velocities. Descending link order stops both walks where they meet, so
    # the walk visits every dof of the row once and stores its entry outright.
    for i_walk in range(dyn_state.links.pos.shape[0]):
        if i_la == i_lb:
            break
        i_l = qd.max(i_la, i_lb)
        sign = gs.qd_float(-1.0) if i_la > i_lb else gs.qd_float(1.0)
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l

        # reverse order to make sure dofs in each row of self.jac_dofs_idx are strictly descending
        for i_d_ in range(dyn_info.links.n_dofs[I_l]):
            i_d = dyn_info.links.dof_end[I_l] - 1 - i_d_

            cdof_ang = dyn_state.dofs.cdof_ang[i_d, i_b]
            cdot_vel = dyn_state.dofs.cdof_vel[i_d, i_b]

            direction_ang = direction_ang_a if i_la > i_lb else direction_ang_b
            jac = sign * (cdot_vel.dot(n) + cdof_ang.dot(direction_ang))
            jac_qvel = jac_qvel + jac * dyn_state.dofs.vel[i_d, i_b]
            constraint_state.jac[n_con, i_d, i_b] = jac

            con_n_dofs = _append_relevant_dof(
                n_con, i_d, i_b, con_n_dofs, dedup=False, constraint_state=constraint_state
            )

        i_parent = dyn_info.links.parent_idx[I_l]
        if i_la > i_lb:
            i_la = i_parent
        else:
            i_lb = i_parent

    constraint_state.jac_n_dofs[n_con, i_b] = con_n_dofs
    _sort_relevant_dofs_descending(n_con, i_b, con_n_dofs, constraint_state, rigid_config)

    diag = gs.qd_float(0.0)
    aref = gs.qd_float(0.0)
    if qd.static(rigid_config.enable_elliptic_friction):
        # Friction rows carry no positional error (pure damping reference); the normal row references the penetration
        # depth. The impedance is shared (it depends only on penetration), and the friction rows are impratio times
        # stiffer than the normal row (R_t = R_n / impratio), matching MuJoCo's elliptic cone.
        pos_ref = -contact_data_penetration if i_friction == 0 else 0.0
        imp, aref = gu.imp_aref(contact_data_sol_params, -contact_data_penetration, jac_qvel, pos_ref)
        diag = invweight * (1 - imp) / imp
        if i_friction > 0:
            diag = diag / rigid_info.impratio[None]
        # The cone solver reads the contact friction coefficient off the head (normal) row, and the torsional and
        # rolling ones off their own rows.
        efc_frictionloss = contact_data_friction if i_friction == 0 else gs.qd_float(0.0)
        if qd.static(rigid_config.enable_torsional_friction):
            # The mu ratio lives in the spin row's regularization (jacobian unscaled), matching MuJoCo's elliptic
            # cone: it is what bounds the torsional torque at friction_torsional times the normal force once every
            # axis shares one ellipsoid. The 'signorini' resolution bounds each block by its own coefficient
            # explicitly, so rescaling there would only distort the row's stick stiffness. A zero coefficient keeps
            # the shared regularization: the row is zeroed at the source, so the value just has to stay finite.
            if i_friction == 3:
                if qd.static(not rigid_config.enable_signorini_contact):
                    if contact_data_friction_torsional > 0.0:
                        diag = diag * contact_data_friction**2 / contact_data_friction_torsional**2
                efc_frictionloss = contact_data_friction_torsional
        if qd.static(rigid_config.enable_rolling_friction):
            # The rolling rows carry the mu ratio in their regularization like the spin row.
            if i_friction >= 4:
                if qd.static(not rigid_config.enable_signorini_contact):
                    if contact_data_friction_rolling > 0.0:
                        diag = diag * contact_data_friction**2 / contact_data_friction_rolling**2
                efc_frictionloss = contact_data_friction_rolling
        constraint_state.efc_frictionloss[n_con, i_b] = efc_frictionloss
    else:
        imp, aref = gu.imp_aref(contact_data_sol_params, -contact_data_penetration, jac_qvel, -contact_data_penetration)
        # MuJoCo's regularized pyramid impedance: impratio shrinks the effective cone coefficient (mu_reg^2 = mu^2 /
        # impratio), stiffening the friction-mixed rows. Because every pyramid row mixes the normal direction, a high
        # ratio also stiffens the normal response - the reason to raise impratio with the elliptic cone instead.
        friction_sq_reg = contact_data_friction * contact_data_friction / rigid_info.impratio[None]
        diag = invweight + friction_sq_reg * invweight
        diag = diag * 2 * friction_sq_reg * (1 - imp) / imp
        if qd.static(rigid_config.enable_torsional_friction):
            # A zeroed torsional pair (see _func_contact_row_direction) must also drop the positional reference:
            # with it, the zero-jacobian rows would carry a phantom force that pollutes the reported contact force.
            if i_friction >= 4 and i_friction < 6 and contact_data_friction_torsional <= 0.0:
                aref = gs.qd_float(0.0)
        if qd.static(rigid_config.enable_rolling_friction):
            # A zeroed rolling pair drops its positional reference like the torsional pair.
            if i_friction >= 6 and contact_data_friction_rolling <= 0.0:
                aref = gs.qd_float(0.0)
    diag = qd.max(diag, EPS)
    constraint_state.diag[n_con, i_b] = diag
    constraint_state.aref[n_con, i_b] = aref
    constraint_state.efc_D[n_con, i_b] = 1 / diag


@qd.func
def _add_collision_constraints_per_friction(
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Build all collision-contact constraints with one GPU thread per friction-basis constraint.

    Per-friction threading: rows_per_contact times more threads than the legacy path; adjacent lanes vary the
    friction slot i_col_ * rows_per_contact + i_friction so within a warp adjacent threads write adjacent n_con
    values. One block per env strides the rows of its live contacts, an env holding a small share of the contact
    capacity.
    """
    _B = dyn_state.dofs.ctrl_mode.shape[1]
    rows_per_contact = qd.static(rigid_config.rows_per_contact)
    BLOCK_DIM = qd.static(32)

    qd.loop_config(name="add_collision_constraints", block_dim=BLOCK_DIM)
    for i_flat in range(_B * BLOCK_DIM):
        tid = i_flat % BLOCK_DIM
        i_b = i_flat // BLOCK_DIM
        # The live contacts are the ones after the kept contacts of the sleepers (see n_contacts_hibernated in
        # collider/data.py), i_col_ counting them and numbering the row group
        n_rows = (collider_state.n_contacts[i_b] - collider_state.n_contacts_hibernated[i_b]) * rows_per_contact
        for i_chunk_ in range((n_rows + BLOCK_DIM - 1) // BLOCK_DIM):
            slot = i_chunk_ * BLOCK_DIM + tid
            if slot < n_rows:
                i_col_ = slot // rows_per_contact
                i_friction = slot % rows_per_contact
                _add_friction_constraint(
                    i_b,
                    i_col_,
                    i_friction,
                    dyn_state,
                    collider_state,
                    constraint_state,
                    dyn_info,
                    rigid_info,
                    rigid_config,
                )


@qd.func
def _add_collision_constraints_per_contact(
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Build all collision-contact constraints with one GPU thread per contact."""
    EPS = rigid_info.EPS[None]
    rows_per_contact = qd.static(rigid_config.rows_per_contact)

    # Iteration order follows the jac layout: batch-outer keeps every write within one env's batch-first block, while
    # the batch-inner order keeps consecutive GPU threads on consecutive envs (coalesced batch-last).
    qd.loop_config(name="add_collision_constraints", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_col_, i_b in qd.ndrange(
        *collider_state.contact_data.link_a.shape,
        axes=qd.static((1, 0) if rigid_config.constraint_layout_batch_first else None),
    ):
        # i_col_ counts the live contacts, the ones after the kept contacts of the sleepers (see n_contacts_hibernated
        # in collider/data.py), and numbers the row group
        n_hib = collider_state.n_contacts_hibernated[i_b]
        if i_col_ < collider_state.n_contacts[i_b] - n_hib:
            collision_con_start = constraint_state.n_constraints[i_b]

            i_col = collider_state.contact_sort_idx[n_hib + i_col_, i_b]
            i_la = collider_state.contact_data.link_a[i_col, i_b]
            i_lb = collider_state.contact_data.link_b[i_col, i_b]

            contact_data_pos = collider_state.contact_data.pos[i_col, i_b]
            contact_data_normal = collider_state.contact_data.normal[i_col, i_b]
            contact_data_friction = collider_state.contact_data.friction[i_col, i_b]
            contact_data_sol_params = collider_state.contact_data.sol_params[i_col, i_b]
            contact_data_penetration = collider_state.contact_data.penetration[i_col, i_b]

            I_la = [i_la, i_b] if qd.static(rigid_config.batch_links_info) else i_la
            I_lb = [i_lb, i_b] if qd.static(rigid_config.batch_links_info) else i_lb

            dyn_state.links.is_constrained[i_la, i_b] = True
            if i_lb > -1:
                dyn_state.links.is_constrained[i_lb, i_b] = True

            # FIXME: The reference engine anchors the tangent frame of a plane-capsule contact to the capsule axis,
            # while this frame comes from the normal alone, so the friction rows of plane-capsule pairs do not match
            # it. Anchoring the frame would make the rows depend on the capsule quaternion, whose adjoint the manual
            # backward pass (kernel_manual_add_collision_constraints_bw) must then derive by hand.
            d1, d2 = gu.qd_orthogonals(contact_data_normal)

            invweight = dyn_info.links.invweight[I_la][0]
            if i_lb > -1:
                invweight = invweight + dyn_info.links.invweight[I_lb][0]

            contact_data_friction_torsional = gs.qd_float(0.0)
            if qd.static(rigid_config.enable_torsional_friction):
                contact_data_friction_torsional = collider_state.contact_data.friction_torsional[i_col, i_b]
            contact_data_friction_rolling = gs.qd_float(0.0)
            if qd.static(rigid_config.enable_rolling_friction):
                contact_data_friction_rolling = collider_state.contact_data.friction_rolling[i_col, i_b]

            n_con_head = collision_con_start + i_col_ * rows_per_contact
            for i_friction in range(rows_per_contact):
                n_con = n_con_head + i_friction
                _func_clear_jac_row(n_con, i_b, constraint_state)
            # The rows of a contact share the point whose velocity each dof moves, so both kinematic chains are walked
            # once: every dof's contribution to the point velocity is projected on each row's direction in turn, and
            # the support built on the head row is copied to the others.
            same_root = i_lb > -1 and dyn_info.links.root_idx[I_la] == dyn_info.links.root_idx[I_lb]
            con_n_dofs = 0
            for i_ab in range(2):
                sign = gs.qd_float(-1.0)
                i_l = i_la
                if i_ab == 1:
                    sign = gs.qd_float(1.0)
                    i_l = i_lb
                while i_l > -1:
                    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                    # reverse order to make sure dofs in each row of self.jac_dofs_idx are strictly descending
                    for i_d_ in range(dyn_info.links.n_dofs[I_l]):
                        i_d = dyn_info.links.dof_end[I_l] - 1 - i_d_
                        cdof_ang = dyn_state.dofs.cdof_ang[i_d, i_b]
                        cdot_vel = dyn_state.dofs.cdof_vel[i_d, i_b]
                        t_quat = gu.qd_identity_quat()
                        t_pos = contact_data_pos - dyn_state.links.root_COM[i_l, i_b]
                        _, vel = gu.qd_transform_motion_by_trans_quat(cdof_ang, cdot_vel, t_pos, t_quat)
                        diff = sign * vel
                        for i_friction in range(rows_per_contact):
                            n, n_ang = _func_contact_row_direction(
                                i_friction,
                                contact_data_normal,
                                d1,
                                d2,
                                contact_data_friction,
                                contact_data_friction_torsional,
                                contact_data_friction_rolling,
                                rigid_config,
                            )
                            n_con = n_con_head + i_friction
                            jac = diff @ n
                            if qd.static(rigid_config.enable_torsional_friction):
                                # Unconditional fma on zero n_ang rows: see _add_friction_constraint.
                                jac = jac + (sign * cdof_ang) @ n_ang
                            constraint_state.jac[n_con, i_d, i_b] = constraint_state.jac[n_con, i_d, i_b] + jac
                        con_n_dofs = _append_relevant_dof(
                            n_con_head, i_d, i_b, con_n_dofs, i_ab == 1 and same_root, constraint_state
                        )
                    i_l = dyn_info.links.parent_idx[I_l]
            _sort_relevant_dofs_descending(n_con_head, i_b, con_n_dofs, constraint_state, rigid_config)
            for i_friction in range(rows_per_contact):
                n_con = n_con_head + i_friction
                constraint_state.jac_n_dofs[n_con, i_b] = con_n_dofs
                if i_friction > 0:
                    for i_d_ in range(con_n_dofs):
                        constraint_state.jac_dofs_idx[n_con, i_d_, i_b] = constraint_state.jac_dofs_idx[
                            n_con_head, i_d_, i_b
                        ]
            for i_friction in range(rows_per_contact):
                n_con = n_con_head + i_friction
                jac_qvel = gs.qd_float(0.0)
                for i_d_ in range(con_n_dofs):
                    i_d = constraint_state.jac_dofs_idx[n_con_head, i_d_, i_b]
                    jac_qvel = jac_qvel + constraint_state.jac[n_con, i_d, i_b] * dyn_state.dofs.vel[i_d, i_b]
                diag = gs.qd_float(0.0)
                aref = gs.qd_float(0.0)
                if qd.static(rigid_config.enable_elliptic_friction):
                    # Friction rows carry no positional error (pure damping reference) and are impratio times stiffer
                    # than the normal row; the head (normal) row stores the contact friction for the cone solver.
                    pos_ref = -contact_data_penetration if i_friction == 0 else 0.0
                    imp, aref = gu.imp_aref(contact_data_sol_params, -contact_data_penetration, jac_qvel, pos_ref)
                    diag = invweight * (1 - imp) / imp
                    if i_friction > 0:
                        diag = diag / rigid_info.impratio[None]
                    efc_frictionloss = contact_data_friction if i_friction == 0 else gs.qd_float(0.0)
                    if qd.static(rigid_config.enable_torsional_friction):
                        # Spin-row regularization and torsional coefficient storage: see _add_friction_constraint.
                        if i_friction == 3:
                            if qd.static(not rigid_config.enable_signorini_contact):
                                if contact_data_friction_torsional > 0.0:
                                    diag = diag * contact_data_friction**2 / contact_data_friction_torsional**2
                            efc_frictionloss = contact_data_friction_torsional
                    if qd.static(rigid_config.enable_rolling_friction):
                        # Rolling-row regularization and coefficient storage: see _add_friction_constraint.
                        if i_friction >= 4:
                            if qd.static(not rigid_config.enable_signorini_contact):
                                if contact_data_friction_rolling > 0.0:
                                    diag = diag * contact_data_friction**2 / contact_data_friction_rolling**2
                            efc_frictionloss = contact_data_friction_rolling
                    constraint_state.efc_frictionloss[n_con, i_b] = efc_frictionloss
                else:
                    imp, aref = gu.imp_aref(
                        contact_data_sol_params, -contact_data_penetration, jac_qvel, -contact_data_penetration
                    )
                    # MuJoCo's regularized pyramid impedance: impratio shrinks the effective cone coefficient
                    # (mu_reg^2 = mu^2 / impratio), stiffening the friction-mixed rows.
                    friction_sq_reg = contact_data_friction * contact_data_friction / rigid_info.impratio[None]
                    diag = invweight + friction_sq_reg * invweight
                    diag = diag * 2 * friction_sq_reg * (1 - imp) / imp
                    if qd.static(rigid_config.enable_torsional_friction):
                        # A zeroed torsional pair drops its positional reference: see _add_friction_constraint.
                        if i_friction >= 4 and i_friction < 6 and contact_data_friction_torsional <= 0.0:
                            aref = gs.qd_float(0.0)
                    if qd.static(rigid_config.enable_rolling_friction):
                        # A zeroed rolling pair drops its positional reference: see _add_friction_constraint.
                        if i_friction >= 6 and contact_data_friction_rolling <= 0.0:
                            aref = gs.qd_float(0.0)
                diag = qd.max(diag, EPS)
                constraint_state.diag[n_con, i_b] = diag
                constraint_state.aref[n_con, i_b] = aref
                constraint_state.efc_D[n_con, i_b] = 1 / diag


@qd.func
def add_collision_constraints(
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    _B = dyn_state.dofs.ctrl_mode.shape[1]

    if qd.static(rigid_config.enable_cooperative_constraint_kernels):
        _add_collision_constraints_per_friction(
            dyn_state, collider_state, constraint_state, dyn_info, rigid_info, rigid_config
        )
    else:
        _add_collision_constraints_per_contact(
            dyn_state, collider_state, constraint_state, dyn_info, rigid_info, rigid_config
        )

    rows_per_contact = qd.static(rigid_config.rows_per_contact)
    qd.loop_config(name="add_collision_count", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(_B):
        n_collision_rows = (
            collider_state.n_contacts[i_b] - collider_state.n_contacts_hibernated[i_b]
        ) * rows_per_contact
        constraint_state.n_constraints[i_b] = constraint_state.n_constraints[i_b] + n_collision_rows
        # The elliptic cone rows are the whole collision segment (rows_per_contact contiguous per contact); joint
        # limits follow.
        if qd.static(rigid_config.enable_elliptic_friction):
            constraint_state.n_constraints_cone[i_b] = n_collision_rows
        else:
            constraint_state.n_constraints_cone[i_b] = 0


@qd.func
def func_equality_jdotv(
    i_b: int,
    i_l: int,
    anchor_pos: qd.types.vector(3),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    """Jacobian-derivative bias Jdot @ qvel of a link-attached anchor point.

    Contracting the per-dof columns of the anchor Jacobian time derivative with qvel collapses to link-level
    quantities: the ancestor-chain sum of vel * cdofd is the link's velocity-product spatial acceleration, and the
    link's angular velocity cd_ang contracts the per-column cdof correction terms. The per-column quaternion-dof
    correction (full-body velocity in place of the accumulated prefix) contracts with qvel to a self-cross that
    vanishes, so the stored cdofd is exact here. Returns (jdotv, cddb_ang): the linear Jdot @ qvel at the anchor and
    the angular Jdot @ qvel of the chain (the weld rotation rows need the latter). Both are zero for the world
    (i_l == -1).
    """
    jdotv = qd.Vector.zero(gs.qd_float, 3)
    cddb_ang = qd.Vector.zero(gs.qd_float, 3)
    if i_l > -1:
        cd_ang = dyn_state.links.cd_ang[i_l, i_b]
        offset = anchor_pos - dyn_state.links.root_COM[i_l, i_b]
        pvel = dyn_state.links.cd_vel[i_l, i_b] + cd_ang.cross(offset)
        cddb_vel = qd.Vector.zero(gs.qd_float, 3)
        while i_l > -1:
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
                cddb_ang = cddb_ang + dyn_state.dofs.cdofd_ang[i_d, i_b] * dyn_state.dofs.vel[i_d, i_b]
                cddb_vel = cddb_vel + dyn_state.dofs.cdofd_vel[i_d, i_b] * dyn_state.dofs.vel[i_d, i_b]
            i_l = dyn_info.links.parent_idx[I_l]
        jdotv = cddb_vel + cddb_ang.cross(offset) + cd_ang.cross(pvel)
    return jdotv, cddb_ang


@qd.func
def func_equality_link_rows(
    i_b: int, i_e: int, dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Return the rows of an equality constraint coupling two links: a connect, a weld or a screw.

    The equality is the one i_e of env i_b. Row r constrains lin_dirs[r] . (v1 - v2) + ang_dirs[r] . (w1 - w2) to bring
    errors[r] to zero, v1 being the velocity of point1 attached to link1, v2 of point2 attached to link2, and w1, w2
    their angular velocities. A connect keeps an anchor of each link together with 3 rows, a weld also keeps their
    orientations with 3 more, and a screw leaves link2 a single dof relative to link1 with 5 rows. The data of the
    equality holds:
    connect [0:3] the anchor in the frame of link1, [3:6] in the frame of link2
    weld    [0:3] the anchor in the frame of link2, [3:6] in the frame of link1, [6:10] the orientation of link2 relative
            to link1, [10] the torque scale of the rotation rows
    screw   see func_screw_frame
    Returns the number of rows, point1, point2, lin_dirs, ang_dirs, errors and the inverse weight of each row, the
    unused rows being zero.
    """
    EPS = rigid_info.EPS[None]

    eq_type = dyn_info.equalities.eq_type[i_e, i_b]
    i_l1 = dyn_info.equalities.eq_obj1id[i_e, i_b]
    i_l2 = dyn_info.equalities.eq_obj2id[i_e, i_b]
    I_l1 = [i_l1, i_b] if qd.static(rigid_config.batch_links_info) else i_l1
    I_l2 = [i_l2, i_b] if qd.static(rigid_config.batch_links_info) else i_l2
    eq_data = dyn_info.equalities.eq_data[i_e, i_b]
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
        anchor1_pos = gs.qd_vec3([eq_data[0], eq_data[1], eq_data[2]])
        anchor2_pos = gs.qd_vec3([eq_data[3], eq_data[4], eq_data[5]])
        point1 = gu.qd_transform_by_trans_quat(
            anchor1_pos, dyn_state.links.pos[i_l1, i_b], dyn_state.links.quat[i_l1, i_b]
        )
        point2 = gu.qd_transform_by_trans_quat(
            anchor2_pos, dyn_state.links.pos[i_l2, i_b], dyn_state.links.quat[i_l2, i_b]
        )
        for i_3 in qd.static(range(3)):
            lin_dirs[i_3, i_3] = 1.0
            errors[i_3] = point1[i_3] - point2[i_3]
            rows_invweight[i_3] = invweight[0]
    elif eq_type == gs.EQUALITY_TYPE.WELD:
        anchor2_pos = gs.qd_vec3([eq_data[0], eq_data[1], eq_data[2]])
        anchor1_pos = gs.qd_vec3([eq_data[3], eq_data[4], eq_data[5]])
        relpose = gs.qd_vec4([eq_data[6], eq_data[7], eq_data[8], eq_data[9]])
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
        for i_3 in qd.static(range(3)):
            lin_dirs[i_3, i_3] = 1.0
            errors[i_3] = point1[i_3] - point2[i_3]
            errors[i_3 + 3] = error_quat[i_3 + 1] * torquescale
            rows_invweight[i_3] = invweight[0]
            rows_invweight[i_3 + 3] = invweight[1]
            basis = qd.Vector.zero(gs.qd_float, 3)
            basis[i_3] = 1.0
            column = gu.qd_quat_mul(gu.qd_quat_mul_axis(inv_quat2, basis), quat_ref)
            for j_3 in qd.static(range(3)):
                ang_dirs[j_3 + 3, i_3] = 0.5 * torquescale * column[j_3 + 1]
    else:
        relpose = gs.qd_vec4([eq_data[6], eq_data[7], eq_data[8], eq_data[9]])
        axis_local = gs.qd_vec3([eq_data[10], eq_data[11], eq_data[12]])
        pitch_cos = eq_data[13]
        pitch_sin = eq_data[14]

        # point1 faces the anchor of link2 across the axis, so the two differ by the radial error alone.
        point1, point2, axis, travel = func_screw_frame(i_b, i_e, dyn_state, dyn_info)
        # Orientation link1 would have if rigidly attached to link2 at the reference pose.
        quat2_ref = gu.qd_quat_mul(dyn_state.links.quat[i_l2, i_b], gu.qd_inv_quat(relpose))

        # Rotation of link2 since the reference pose in link1's frame, real part non-negative for a turn in [-pi, pi].
        quat_delta = gu.qd_quat_mul(gu.qd_inv_quat(dyn_state.links.quat[i_l1, i_b]), quat2_ref)
        if quat_delta[0] < 0.0:
            quat_delta = -quat_delta
        turn_wrapped = 2.0 * qd.atan2(
            axis_local.dot(gs.qd_vec3([quat_delta[1], quat_delta[2], quat_delta[3]])), quat_delta[0]
        )
        turn = turn_wrapped
        if qd.abs(pitch_sin) > EPS:
            turn_travel = travel * pitch_cos / pitch_sin
            turn = turn_wrapped + 2.0 * qd.math.pi * qd.floor((turn_travel - turn_wrapped) / (2.0 * qd.math.pi) + 0.5)
        # The swing is that rotation once its twist about the axis is removed, as twice the vector part of its
        # quaternion, which keeps growing with the swing angle up to a half turn.
        half_turn_wrapped = 0.5 * turn_wrapped
        quat_twist = gs.qd_vec4(
            [
                qd.cos(half_turn_wrapped),
                qd.sin(half_turn_wrapped) * axis_local[0],
                qd.sin(half_turn_wrapped) * axis_local[1],
                qd.sin(half_turn_wrapped) * axis_local[2],
            ]
        )
        quat_swing = gu.qd_quat_mul(quat_delta, gu.qd_inv_quat(quat_twist))
        if quat_swing[0] < 0.0:
            quat_swing = -quat_swing
        swing = gu.qd_transform_by_quat(
            2.0 * gs.qd_vec3([quat_swing[1], quat_swing[2], quat_swing[3]]), dyn_state.links.quat[i_l1, i_b]
        )
        dir_u, dir_v = gu.qd_orthogonals(axis)

        # Two rows keep link2 on the axis, two keep it from swinging off it, and the last one couples its travel and turn
        n_rows = 5
        for i_3 in qd.static(range(3)):
            lin_dirs[0, i_3] = dir_u[i_3]
            lin_dirs[1, i_3] = dir_v[i_3]
            ang_dirs[2, i_3] = dir_u[i_3]
            ang_dirs[3, i_3] = dir_v[i_3]
            lin_dirs[4, i_3] = pitch_cos * axis[i_3]
            ang_dirs[4, i_3] = -pitch_sin * axis[i_3]
        errors[0] = dir_u.dot(point1 - point2)
        errors[1] = dir_v.dot(point1 - point2)
        errors[2] = -dir_u.dot(swing)
        errors[3] = -dir_v.dot(swing)
        errors[4] = pitch_sin * turn - pitch_cos * travel
        rows_invweight[0] = invweight[0]
        rows_invweight[1] = invweight[0]
        rows_invweight[2] = invweight[1]
        rows_invweight[3] = invweight[1]
        rows_invweight[4] = pitch_cos**2 * invweight[0] + pitch_sin**2 * invweight[1]
    return n_rows, point1, point2, lin_dirs, ang_dirs, errors, rows_invweight


@qd.func
def func_equality_links(
    i_b: int,
    i_e: int,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Add the rows of an equality constraint coupling two links: a connect, a weld or a screw.

    The equality is the one i_e of env i_b, its rows those of func_equality_link_rows. All types share one walk of the
    kinematic chains for the Jacobian of their rows and one for its bias.
    """
    EPS = rigid_info.EPS[None]

    eq_type = dyn_info.equalities.eq_type[i_e, i_b]
    i_l1 = dyn_info.equalities.eq_obj1id[i_e, i_b]
    i_l2 = dyn_info.equalities.eq_obj2id[i_e, i_b]
    eq_data = dyn_info.equalities.eq_data[i_e, i_b]
    n_rows, point1, point2, lin_dirs, ang_dirs, errors, rows_invweight = func_equality_link_rows(
        i_b, i_e, dyn_state, dyn_info, rigid_info, rigid_config
    )

    dyn_state.links.is_constrained[i_l1, i_b] = True
    if i_l2 > -1:
        dyn_state.links.is_constrained[i_l2, i_b] = True

    i_con = qd.atomic_add(constraint_state.n_constraints[i_b], n_rows)
    qd.atomic_add(constraint_state.n_constraints_equality[i_b], n_rows)
    jac_qvel = func_add_relative_motion_rows(
        i_con,
        i_b,
        i_l1,
        i_l2,
        n_rows,
        point1,
        point2,
        lin_dirs,
        ang_dirs,
        dyn_state,
        constraint_state,
        dyn_info,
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
    for i_ab in range(2):
        sign = gs.qd_float(1.0)
        i_l = i_l1
        point = point1
        if i_ab == 1:
            sign = gs.qd_float(-1.0)
            i_l = i_l2
            point = point2
        jdotv_link, cddb_ang_link = func_equality_jdotv(i_b, i_l, point, dyn_state, dyn_info, rigid_config)
        jdotv = jdotv + sign * jdotv_link
        cddb_ang = cddb_ang + sign * cddb_ang_link
        if i_l > -1:
            vel_rel = vel_rel + sign * func_vel_at_point(i_l, i_b, point, dyn_state.links)
            omega_rel = omega_rel + sign * dyn_state.links.cd_ang[i_l, i_b]
    arefs_bias = lin_dirs @ jdotv + ang_dirs @ cddb_ang
    if eq_type == gs.EQUALITY_TYPE.WELD:
        # The rotation rows also follow the orientations of both links: differentiating them in time with the product
        # rule, quaternion derivatives being qdot = 0.5 * (0, omega) * quat, adds the two terms below.
        relpose = gs.qd_vec4([eq_data[6], eq_data[7], eq_data[8], eq_data[9]])
        torquescale = eq_data[10]
        quat1 = dyn_state.links.quat[i_l1, i_b]
        quat2 = dyn_state.links.quat[i_l2, i_b]
        omega2 = dyn_state.links.cd_ang[i_l2, i_b]
        quat_ref = gu.qd_quat_mul(quat1, relpose)
        qdot1 = 0.5 * gu.qd_quat_mul(gs.qd_vec4([0.0, omega1[0], omega1[1], omega1[2]]), quat1)
        qdot2 = 0.5 * gu.qd_quat_mul(gs.qd_vec4([0.0, omega2[0], omega2[1], omega2[2]]), quat2)
        bias_quat2 = gu.qd_quat_mul(gu.qd_quat_mul_axis(gu.qd_inv_quat(qdot2), omega_rel), quat_ref)
        bias_quat1 = gu.qd_quat_mul(
            gu.qd_quat_mul_axis(gu.qd_inv_quat(quat2), omega_rel), gu.qd_quat_mul(qdot1, relpose)
        )
        for i_3 in qd.static(range(3)):
            arefs_bias[i_3 + 3] = arefs_bias[i_3 + 3] + 0.5 * (bias_quat2[i_3 + 1] + bias_quat1[i_3 + 1]) * torquescale
    elif eq_type == gs.EQUALITY_TYPE.SCREW:
        # The screw rows are attached to link1, so their rotation adds a term (omega1 x dir) . x = dir . (x x omega1)
        # for each relative velocity x.
        arefs_bias = arefs_bias + lin_dirs @ vel_rel.cross(omega1) + ang_dirs @ omega_rel.cross(omega1)

    sol_params = dyn_info.equalities.sol_params[i_e, i_b]
    error_norm = errors.norm()
    for i_r in range(n_rows):
        imp, aref = gu.imp_aref(sol_params, -error_norm, jac_qvel[i_r], errors[i_r])
        diag = qd.max(rows_invweight[i_r] * (1.0 - imp) / imp, EPS)

        constraint_state.diag[i_con + i_r, i_b] = diag
        constraint_state.aref[i_con + i_r, i_b] = aref - arefs_bias[i_r]
        constraint_state.efc_D[i_con + i_r, i_b] = 1.0 / diag


@qd.func
def func_equality_joint(
    i_b: int,
    i_e: int,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    EPS = rigid_info.EPS[None]

    sol_params = dyn_info.equalities.sol_params[i_e, i_b]

    I_joint1 = (
        [dyn_info.equalities.eq_obj1id[i_e, i_b], i_b]
        if qd.static(rigid_config.batch_joints_info)
        else dyn_info.equalities.eq_obj1id[i_e, i_b]
    )
    i_qpos1 = dyn_info.joints.q_start[I_joint1]
    i_dof1 = dyn_info.joints.dof_start[I_joint1]
    I_dof1 = [i_dof1, i_b] if qd.static(rigid_config.batch_dofs_info) else i_dof1

    i_joint2 = dyn_info.equalities.eq_obj2id[i_e, i_b]
    i_dof2 = -1
    diff = gs.qd_float(0.0)
    if i_joint2 >= 0:
        I_joint2 = [i_joint2, i_b] if qd.static(rigid_config.batch_joints_info) else i_joint2
        i_qpos2 = dyn_info.joints.q_start[I_joint2]
        i_dof2 = dyn_info.joints.dof_start[I_joint2]
        diff = rigid_info.qpos[i_qpos2, i_b] - rigid_info.qpos0[i_qpos2, i_b]

    n_con = qd.atomic_add(constraint_state.n_constraints[i_b], 1)
    qd.atomic_add(constraint_state.n_constraints_equality[i_b], 1)

    _func_clear_jac_row(n_con, i_b, constraint_state)

    pos1 = rigid_info.qpos[i_qpos1, i_b]
    ref1 = rigid_info.qpos0[i_qpos1, i_b]

    pos, deriv = gu.joint_equality_residual(pos1 - ref1, diff, dyn_info.equalities.eq_data[i_e, i_b])

    constraint_state.jac[n_con, i_dof1, i_b] = gs.qd_float(1.0)
    jac_qvel = dyn_state.dofs.vel[i_dof1, i_b]
    invweight = dyn_info.dofs.invweight[I_dof1]
    if i_joint2 >= 0:
        I_dof2 = [i_dof2, i_b] if qd.static(rigid_config.batch_dofs_info) else i_dof2
        constraint_state.jac[n_con, i_dof2, i_b] = -deriv
        jac_qvel = jac_qvel - deriv * dyn_state.dofs.vel[i_dof2, i_b]
        invweight = invweight + dyn_info.dofs.invweight[I_dof2]

    imp, aref = gu.imp_aref(sol_params, -qd.abs(pos), jac_qvel, pos)

    diag = qd.max(invweight * (1.0 - imp) / imp, EPS)

    constraint_state.diag[n_con, i_b] = diag
    constraint_state.aref[n_con, i_b] = aref
    constraint_state.efc_D[n_con, i_b] = 1.0 / diag

    # Populate jac_dofs_idx for this joint-equality constraint, so the sparse-Jacobian iterations see its relevant
    # DOFs (otherwise they would see 0 and produce zero forces, leading to NaN in the solver).
    con_n_dofs = 0
    constraint_state.jac_dofs_idx[n_con, con_n_dofs, i_b] = i_dof1
    con_n_dofs += 1
    if i_joint2 >= 0 and i_dof2 != i_dof1:
        constraint_state.jac_dofs_idx[n_con, con_n_dofs, i_b] = i_dof2
        con_n_dofs += 1
    constraint_state.jac_n_dofs[n_con, i_b] = con_n_dofs
    _sort_relevant_dofs_descending(n_con, i_b, con_n_dofs, constraint_state, rigid_config)


@qd.func
def func_clear_links_constrained(links_state: LinksState, rigid_config: qd.template()):
    """Reset the constraint involvement of every link (see is_constrained in rigid/data.py), which the constraint
    assembly or a coupler solving instead of it marks back for the substep."""
    qd.loop_config(name="clear_links_constrained", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(*links_state.pos.shape, axes=qd.static(eoa(links_state.is_constrained))):
        links_state.is_constrained[i_l, i_b] = False


@qd.func
def func_mark_link_constrained(i_l: int, i_b: int, links_state: LinksState):
    """Mark a link involved in a constraint for the substep, which keeps its free body on the standard update (see
    func_midpoint_eligible)."""
    links_state.is_constrained[i_l, i_b] = True


@qd.func
def func_add_equality_constraints(
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    _B = dyn_state.dofs.ctrl_mode.shape[1]

    # The equality funcs below and the collision assembly mark the constrained links back
    func_clear_links_constrained(dyn_state.links, rigid_config)

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_b in range(_B):
        constraint_state.n_constraints[i_b] = 0
        constraint_state.n_constraints_equality[i_b] = 0

        for i_e in range(constraint_state.qd_n_equalities[i_b]):
            if dyn_info.equalities.eq_type[i_e, i_b] == gs.EQUALITY_TYPE.JOINT:
                func_equality_joint(i_b, i_e, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config)
            else:
                func_equality_links(i_b, i_e, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config)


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
def _sort_contacts_and_build_islands(
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Build the island partition of every env and order its live contacts (see add_inequality_constraints) in one
    launch.

    Where the cooperative kernels run, a block serves each env: the lanes build the partition together
    (func_build_islands_coop), then sort together (func_sort_contacts_coop); elsewhere one thread per env does both.
    Both ways give the same partition and order. The build comes first: waking a struck sleeper promotes its kept
    contacts among the live ones, which the sort then orders with the rest. A single-island scene writes its partition
    outright (func_build_single_island), off the CPU skyline path and in every env where nothing sleeps.
    """
    _B = constraint_state.jac.shape[2]
    # Under hibernation the trivial partition serves the envs where nothing sleeps, the full build the others
    has_trivial_partition = qd.static(rigid_config.is_single_island and not rigid_config.sparse_solve)
    if qd.static(rigid_config.enable_tiled_island_seed and not rigid_config.is_single_island):
        # Reset the per-class (env, island) work-list counters before the per-env builds append to them
        N_CLASSES = qd.static(
            len(island_tile_caps(rigid_config.island_tile_cap_first, rigid_config.island_tile_cap_last))
        )
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_class in range(N_CLASSES):
            constraint_state.island.factor_worklist_size[i_class] = 0
    if qd.static(rigid_config.enable_cooperative_constraint_kernels):
        _K = qd.static(32)
        qd.loop_config(name="sort_contacts_and_build_islands", block_dim=_K)
        for i_flat in range(_B * _K):
            tid = i_flat % _K
            i_b = i_flat // _K
            if qd.static(has_trivial_partition):
                is_partition_trivial = True
                if qd.static(rigid_config.use_hibernation):
                    is_partition_trivial = rigid_info.n_awake_dofs[i_b] >= dyn_state.dofs.is_hibernated.shape[0]
                if is_partition_trivial:
                    func_build_single_island_coop(i_b, tid, constraint_state, rigid_info, rigid_config)
                else:
                    if qd.static(rigid_config.use_hibernation):
                        func_build_islands_coop(
                            i_b, tid, dyn_state, collider_state, constraint_state, dyn_info, rigid_info, rigid_config
                        )
            else:
                func_build_islands_coop(
                    i_b, tid, dyn_state, collider_state, constraint_state, dyn_info, rigid_info, rigid_config
                )
            qd.simt.block.sync()
            func_sort_contacts_coop(i_b, tid, dyn_state, collider_state, constraint_state)
            qd.simt.block.sync()
            if qd.static(not rigid_config.is_single_island):
                i_island = tid
                while i_island < constraint_state.island.n_islands[i_b]:
                    func_append_factor_worklist(i_b, i_island, constraint_state, rigid_config)
                    i_island = i_island + _K
    else:
        qd.loop_config(
            name="sort_contacts_and_build_islands", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL)
        )
        for i_b in range(_B):
            if qd.static(has_trivial_partition):
                is_partition_trivial = True
                if qd.static(rigid_config.use_hibernation):
                    is_partition_trivial = rigid_info.n_awake_dofs[i_b] >= dyn_state.dofs.is_hibernated.shape[0]
                if is_partition_trivial:
                    func_build_single_island(i_b, constraint_state, rigid_info, rigid_config)
                else:
                    if qd.static(rigid_config.use_hibernation):
                        func_build_islands(
                            i_b, dyn_state, collider_state, constraint_state, dyn_info, rigid_info, rigid_config
                        )
            else:
                func_build_islands(i_b, dyn_state, collider_state, constraint_state, dyn_info, rigid_info, rigid_config)
            func_sort_contacts(
                i_b,
                collider_state.n_contacts_hibernated[i_b],
                collider_state.n_contacts[i_b],
                dyn_state,
                collider_state,
            )
            if qd.static(rigid_config.sparse_solve and not has_trivial_partition):
                func_reorder_island_dofs(i_b, collider_state, constraint_state, rigid_info)
            if qd.static(rigid_config.enable_tiled_island_seed and not rigid_config.is_single_island):
                for i_island in range(constraint_state.island.n_islands[i_b]):
                    func_append_factor_worklist(i_b, i_island, constraint_state, rigid_config)


@qd.func
def func_append_factor_worklist(
    i_b: int, i_island: int, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Append island i_island of env i_b to the factor work-list of its size class, the smallest tile cap holding the
    island's dofs and the last class for the islands above every cap (see island_tile_caps).

    A hibernated island is left off the lists: its factor and solve are skipped for the whole step, every pass reading
    its gradient or direction being gated on improved (see IslandState).
    """
    is_listed = True
    if qd.static(rigid_config.use_hibernation):
        is_listed = constraint_state.island.is_hibernated[i_island, i_b] == 0
    if is_listed:
        CAPS = qd.static(island_tile_caps(rigid_config.island_tile_cap_first, rigid_config.island_tile_cap_last))
        N_CLASSES = qd.static(len(CAPS))
        region = constraint_state.island.factor_worklist_i_b.shape[0] // N_CLASSES
        n_island_dofs = constraint_state.island.dof_slices.n[i_island, i_b]
        i_class = N_CLASSES - 1
        for k in qd.static(range(N_CLASSES - 2, -1, -1)):
            if n_island_dofs <= CAPS[k]:
                i_class = k
        i_slot = i_class * region + qd.atomic_add(constraint_state.island.factor_worklist_size[i_class], 1)
        constraint_state.island.factor_worklist_i_b[i_slot] = i_b
        constraint_state.island.factor_worklist_i_island[i_slot] = i_island


@qd.func
def func_add_inequality_constraints(
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    # Order the contacts deterministically BEFORE assembling the contact constraints below: the contact-constraint
    # index i_c follows the logical contact order (contact_sort_idx), so fixing that order here makes both the solve
    # order and get_contacts deterministic despite the racy atomic_add narrowphase layout. Done here rather than in the
    # collider (which has no notion of constraints) or in func_solve_init (too late - contacts are consumed just below).
    # The collider's compacted contact_sort_idx is sorted in place. The island partition of the env rides the same
    # launch (see _sort_contacts_and_build_islands); the constraint grouping it feeds waits for the assembled
    # constraints, in func_solve_init.
    _sort_contacts_and_build_islands(dyn_state, collider_state, constraint_state, dyn_info, rigid_info, rigid_config)

    add_frictionloss_constraints(dyn_state, constraint_state, dyn_info, rigid_info, rigid_config)
    if qd.static(rigid_config.enable_collision):
        add_collision_constraints(dyn_state, collider_state, constraint_state, dyn_info, rigid_info, rigid_config)
    add_limit_constraints(dyn_state, constraint_state, dyn_info, rigid_info, rigid_config)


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
    i_con: int,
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
    """Write row i_con of the constraint system for the joint i_j past one of its limits."""
    EPS = rigid_info.EPS[None]
    I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
    I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d

    pos_delta = qd.min(pos_delta_min, pos_delta_max)
    jac = (pos_delta_min < pos_delta_max) * 2 - 1
    jac_qvel = jac * dyn_state.dofs.vel[i_d, i_b]
    imp, aref = gu.imp_aref(dyn_info.joints.sol_params[I_j], pos_delta, jac_qvel, pos_delta)
    diag = qd.max(dyn_info.dofs.invweight[I_d] * (1 - imp) / imp, EPS)

    constraint_state.diag[i_con, i_b] = diag
    constraint_state.aref[i_con, i_b] = aref
    constraint_state.efc_D[i_con, i_b] = 1 / diag

    _func_clear_jac_row(i_con, i_b, constraint_state)
    constraint_state.jac[i_con, i_d, i_b] = jac

    constraint_state.jac_n_dofs[i_con, i_b] = 1
    constraint_state.jac_dofs_idx[i_con, 0, i_b] = i_d


@qd.func
def func_screw_frame(i_b: int, i_e: int, dyn_state: DynState, dyn_info: DynInfo):
    """Locate a screw constraint in the world frame and measure its travel.

    The screw constraint is the equality i_e of env i_b. Its data follows the layout of kernel_add_dynamic_constraint,
    with the type-specific entries:
    [10:13] the unit screw axis, in the frame of link1
    [13:15] (cos, sin) of the direction of (1, p), p being the travel per radian of turn, so that the coupling row
            holds sin * turn - cos * travel at zero
    [15:17] the lower and upper travel limits
    [17]    the dry friction
    Returns the point of the axis facing the anchor of link2, that anchor, the axis and the travel of link2 along it,
    all in the world frame.
    """
    i_l1 = dyn_info.equalities.eq_obj1id[i_e, i_b]
    i_l2 = dyn_info.equalities.eq_obj2id[i_e, i_b]
    eq_data = dyn_info.equalities.eq_data[i_e, i_b]
    anchor2_pos = gs.qd_vec3([eq_data[0], eq_data[1], eq_data[2]])
    anchor1_pos = gs.qd_vec3([eq_data[3], eq_data[4], eq_data[5]])
    axis_local = gs.qd_vec3([eq_data[10], eq_data[11], eq_data[12]])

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
    i_con: int,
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
    rigid_config: qd.template(),
):
    """Write the Jacobian of consecutive constraint rows measuring the motion of a link relative to another.

    The rate of row i_con + i_r is lin_dirs[i_r] . (vel1 - vel2) + ang_dirs[i_r] . (omega1 - omega2), with vel1 the
    velocity of point1 attached to link i_l1 and vel2 that of point2 attached to link i_l2 (the world if -1), in env
    i_b. The first n_rows rows of the directions are written. One walk of both kinematic chains fills every row, and all
    the rows record the support of the walk. Returns the rate of each row.
    """
    for i_r in range(n_rows):
        _func_clear_jac_row(i_con + i_r, i_b, constraint_state)

    I_l1 = [i_l1, i_b] if qd.static(rigid_config.batch_links_info) else i_l1
    I_l2 = [i_l2, i_b] if qd.static(rigid_config.batch_links_info) else i_l2
    is_same_root = i_l2 > -1 and dyn_info.links.root_idx[I_l1] == dyn_info.links.root_idx[I_l2]

    con_n_dofs = 0
    jac_qvel = qd.Vector.zero(gs.qd_float, qd.static(lin_dirs.n))
    for i_ab in range(2):
        sign = gs.qd_float(1.0)
        i_l = i_l1
        point = point1
        if i_ab == 1:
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
                for i_r in qd.static(range(lin_dirs.n)):
                    if i_r < n_rows:
                        constraint_state.jac[i_con + i_r, i_d, i_b] = (
                            constraint_state.jac[i_con + i_r, i_d, i_b] + jac[i_r]
                        )
                con_n_dofs = _append_relevant_dof(
                    i_con, i_d, i_b, con_n_dofs, i_ab == 1 and is_same_root, constraint_state
                )
            i_l = dyn_info.links.parent_idx[I_l]

    # DOFs from two entities are only descending within each entity, while incremental Cholesky requires globally
    # descending order. All the rows share the support of the first one.
    _sort_relevant_dofs_descending(i_con, i_b, con_n_dofs, constraint_state, rigid_config)
    for i_r in range(n_rows):
        constraint_state.jac_n_dofs[i_con + i_r, i_b] = con_n_dofs
        if i_r > 0:
            for i_d_ in range(con_n_dofs):
                constraint_state.jac_dofs_idx[i_con + i_r, i_d_, i_b] = constraint_state.jac_dofs_idx[i_con, i_d_, i_b]
    return jac_qvel


@qd.func
def func_add_dynamic_constraint_rows_batch(
    tid: int,
    i_b: int,
    i_con_start: int,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Add the rows along the free motion of the dynamic constraints of an env: their dry friction and violated limits.

    The rows belong to env i_b, whose dynamic constraints are spread over the lanes of its block on the cooperative path
    of add_limit_constraints, lane tid taking one constraint at a time, and are all taken by a single thread otherwise.
    A screw constraint has a friction row resisting the turn about its axis, or the travel along it for an infinite
    pitch, and a limit row resisting the travel past a limit. The friction rows fill the end of the frictionloss block,
    which add_frictionloss_constraints reserves for them, and the limit rows follow row i_con_start - 1, both in the
    order of the constraints. One walk of the kinematic chains serves every row (see func_add_relative_motion_rows).
    Returns the row following the last limit row.
    """
    BLOCK_DIM = qd.static(
        32 if rigid_config.enable_cooperative_constraint_kernels and rigid_config.enable_joint_limit else 1
    )
    EPS = rigid_info.EPS[None]
    i_e_start = rigid_info.n_equalities[None]
    i_e_end = constraint_state.qd_n_equalities[i_b]
    n_chunks = (i_e_end - i_e_start + BLOCK_DIM - 1) // BLOCK_DIM

    # The number of reserved friction rows sets where they start
    n_friction = 0
    for i_chunk_ in range(n_chunks):
        i_e = i_e_start + i_chunk_ * BLOCK_DIM + tid
        has_friction = False
        if i_e < i_e_end:
            has_friction = (
                dyn_info.equalities.eq_type[i_e, i_b] == gs.EQUALITY_TYPE.SCREW
                and dyn_info.equalities.eq_data[i_e, i_b][17] > EPS
            )
        n_friction_chunk = qd.cast(has_friction, gs.qd_int)
        if qd.static(BLOCK_DIM > 1):
            _n_friction_incl, n_friction_chunk = su.qd_block_scan(n_friction_chunk)
        n_friction = n_friction + n_friction_chunk

    i_con_friction = (
        constraint_state.n_constraints_equality[i_b] + constraint_state.n_constraints_frictionloss[i_b] - n_friction
    )
    for i_chunk_ in range(n_chunks):
        i_e = i_e_start + i_chunk_ * BLOCK_DIM + tid
        has_friction = False
        has_limit = False
        point1 = qd.Vector.zero(gs.qd_float, 3)
        point2 = qd.Vector.zero(gs.qd_float, 3)
        axis = qd.Vector.zero(gs.qd_float, 3)
        travel = gs.qd_float(0.0)
        eq_data = qd.Vector.zero(gs.qd_float, 18)
        if i_e < i_e_end:
            if dyn_info.equalities.eq_type[i_e, i_b] == gs.EQUALITY_TYPE.SCREW:
                eq_data = dyn_info.equalities.eq_data[i_e, i_b]
                point1, point2, axis, travel = func_screw_frame(i_b, i_e, dyn_state, dyn_info)
                has_friction = eq_data[17] > EPS
                has_limit = travel < eq_data[15] or travel > eq_data[16]
        n_friction_incl = qd.cast(has_friction, gs.qd_int)
        n_friction_chunk = n_friction_incl
        n_limit_incl = qd.cast(has_limit, gs.qd_int)
        n_limit_chunk = n_limit_incl
        if qd.static(BLOCK_DIM > 1):
            n_friction_incl, n_friction_chunk = su.qd_block_scan(n_friction_incl)
            n_limit_incl, n_limit_chunk = su.qd_block_scan(n_limit_incl)

        if has_friction or has_limit:
            i_l1 = dyn_info.equalities.eq_obj1id[i_e, i_b]
            i_l2 = dyn_info.equalities.eq_obj2id[i_e, i_b]
            I_l1 = [i_l1, i_b] if qd.static(rigid_config.batch_links_info) else i_l1
            I_l2 = [i_l2, i_b] if qd.static(rigid_config.batch_links_info) else i_l2
            invweight = dyn_info.links.invweight[I_l1] + dyn_info.links.invweight[I_l2]
            pos_delta_min = travel - eq_data[15]
            pos_delta_max = eq_data[16] - travel

            for i_row in range(2):
                # The row measures the turn or the travel of link1 relative to link2, in the direction that the limit
                # row pushes link2 back inside the limits.
                is_friction = i_row == 0
                is_turn = is_friction and eq_data[13] > EPS
                lin_dir = axis
                ang_dir = qd.Vector.zero(gs.qd_float, 3)
                if is_turn:
                    lin_dir, ang_dir = ang_dir, lin_dir
                pos_delta = gs.qd_float(0.0)
                i_con = i_con_friction + n_friction_incl - 1
                is_active = has_friction
                if not is_friction:
                    pos_delta = qd.min(pos_delta_min, pos_delta_max)
                    if pos_delta_min < pos_delta_max:
                        lin_dir = -axis
                    i_con = i_con_start + n_limit_incl - 1
                    is_active = has_limit

                if is_active:
                    jac_qvel = func_add_relative_motion_rows(
                        i_con,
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
                        rigid_config,
                    )

                    row_invweight = invweight[1] if is_turn else invweight[0]
                    sol_params = dyn_info.equalities.sol_params[i_e, i_b]
                    imp, aref = gu.imp_aref(sol_params, pos_delta, jac_qvel[0], pos_delta)
                    diag = qd.max(row_invweight * (1.0 - imp) / imp, EPS)

                    constraint_state.diag[i_con, i_b] = diag
                    constraint_state.aref[i_con, i_b] = aref
                    constraint_state.efc_D[i_con, i_b] = 1.0 / diag
                    if is_friction:
                        constraint_state.efc_frictionloss[i_con, i_b] = eq_data[17]

        i_con_friction = i_con_friction + n_friction_chunk
        i_con_start = i_con_start + n_limit_chunk
    return i_con_start


@qd.func
def add_limit_constraints(
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Add the rows of the joints past their limits, then the rows along the free motion of the dynamic constraints.

    The dynamic constraints are handled in the same loop over the envs as the joints, sparing a launch of their own, and
    share its cooperative path (see func_add_dynamic_constraint_rows_batch).
    """
    _B = constraint_state.jac.shape[2]
    n_links = dyn_info.links.root_idx.shape[0]

    # On the cooperative path, one block per env takes 32 joints at a time, and a prefix sum over the lanes numbers the
    # rows of the joints at their limit in joint order, the order of the serial walk over links below.
    if qd.static(rigid_config.enable_cooperative_constraint_kernels and rigid_config.enable_joint_limit):
        BLOCK_DIM = qd.static(32)
        n_joints = dyn_info.joints.type.shape[0]
        qd.loop_config(name="add_limit_constraints", block_dim=BLOCK_DIM)
        for i_flat in range(_B * BLOCK_DIM):
            tid = i_flat % BLOCK_DIM
            i_b = i_flat // BLOCK_DIM
            i_con_start = constraint_state.n_constraints[i_b]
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
                        i_con_start + n_rows_incl - 1,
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
                i_con_start = i_con_start + n_rows_chunk
            i_con_start = func_add_dynamic_constraint_rows_batch(
                tid, i_b, i_con_start, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config
            )
            if tid == 0:
                constraint_state.n_constraints[i_b] = i_con_start
    else:
        # TODO: sparse mode
        qd.loop_config(name="add_limit_constraints", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
        for i_b in range(_B):
            if qd.static(rigid_config.enable_joint_limit):
                for i_l in range(n_links):
                    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                    for i_j in range(dyn_info.links.joint_start[I_l], dyn_info.links.joint_end[I_l]):
                        i_d, pos_delta_min, pos_delta_max = _func_joint_limit_gap(
                            i_j, i_b, dyn_info, rigid_info, rigid_config
                        )
                        if qd.min(pos_delta_min, pos_delta_max) < 0:
                            i_con = qd.atomic_add(constraint_state.n_constraints[i_b], 1)
                            _func_add_joint_limit_row(
                                i_con,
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
            constraint_state.n_constraints[i_b] = func_add_dynamic_constraint_rows_batch(
                0,
                i_b,
                constraint_state.n_constraints[i_b],
                dyn_state,
                constraint_state,
                dyn_info,
                rigid_info,
                rigid_config,
            )


@qd.func
def add_frictionloss_constraints(
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    EPS = rigid_info.EPS[None]

    _B = constraint_state.jac.shape[2]
    n_links = dyn_info.links.root_idx.shape[0]

    # TODO: sparse mode
    # FIXME: The condition `if dofs_info.frictionloss[I_d] > EPS:` is not correctly evaluated on Apple Metal
    # if `serialize=True`...
    qd.loop_config(
        name="add_frictionloss_constraints",
        serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL and rigid_config.backend != gs.metal),
    )
    for i_b in range(_B):
        constraint_state.n_constraints_frictionloss[i_b] = 0

        for i_l in range(n_links):
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l

            for i_j in range(dyn_info.links.joint_start[I_l], dyn_info.links.joint_end[I_l]):
                I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j

                for i_d in range(dyn_info.joints.dof_start[I_j], dyn_info.joints.dof_end[I_j]):
                    I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d

                    if dyn_info.dofs.frictionloss[I_d] > EPS:
                        jac = 1.0
                        jac_qvel = jac * dyn_state.dofs.vel[i_d, i_b]
                        imp, aref = gu.imp_aref(dyn_info.joints.sol_params[I_j], 0.0, jac_qvel, 0.0)
                        diag = qd.max(dyn_info.dofs.invweight[I_d] * (1.0 - imp) / imp, EPS)

                        i_con = qd.atomic_add(constraint_state.n_constraints[i_b], 1)
                        qd.atomic_add(constraint_state.n_constraints_frictionloss[i_b], 1)

                        constraint_state.diag[i_con, i_b] = diag
                        constraint_state.aref[i_con, i_b] = aref
                        constraint_state.efc_D[i_con, i_b] = 1.0 / diag
                        constraint_state.efc_frictionloss[i_con, i_b] = dyn_info.dofs.frictionloss[I_d]
                        _func_clear_jac_row(i_con, i_b, constraint_state)
                        constraint_state.jac[i_con, i_d, i_b] = jac

                        constraint_state.jac_dofs_idx[i_con, 0, i_b] = i_d
                        constraint_state.jac_n_dofs[i_con, i_b] = 1

        # The dry friction rows of the screw constraints close the block, written by func_add_dynamic_constraint_rows_batch.
        for i_e in range(rigid_info.n_equalities[None], constraint_state.qd_n_equalities[i_b]):
            if dyn_info.equalities.eq_type[i_e, i_b] == gs.EQUALITY_TYPE.SCREW:
                if dyn_info.equalities.eq_data[i_e, i_b][17] > EPS:
                    qd.atomic_add(constraint_state.n_constraints[i_b], 1)
                    qd.atomic_add(constraint_state.n_constraints_frictionloss[i_b], 1)


# ==================================== Runtime User-Specified Dynamic Constraints =====================================


@qd.kernel(fastcache=True)
def kernel_add_dynamic_constraint(
    i_l1: int,
    i_l2: int,
    i_l_anchor: int,
    envs_idx: qd.types.ndarray(),
    eq_type: int,
    anchor_pos: qd.types.ndarray(),
    eq_data_tail: qd.types.ndarray(),
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Register a constraint between two links, taking their current relative pose as its reference.

    The anchor of each selected env is its row of anchor_pos, a point given in the frame of link anchor_link_idx, and
    its type-specific entries are its row of eq_data_tail. The constraint data holds:
    [0:3]   the anchor, in the frame of link2
    [3:6]   the anchor, in the frame of link1
    [6:10]  the orientation of link2 relative to link1
    [10:18] the type-specific entries (see func_equality_links and func_screw_frame)
    Every selected env has an equality slot left (see ConstraintSolver.add_dynamic_constraint).
    """
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        i_e = constraint_state.qd_n_equalities[i_b]
        anchor = gu.qd_transform_by_trans_quat(
            gs.qd_vec3([anchor_pos[i_b_, 0], anchor_pos[i_b_, 1], anchor_pos[i_b_, 2]]),
            dyn_state.links.pos[i_l_anchor, i_b],
            dyn_state.links.quat[i_l_anchor, i_b],
        )
        pos1 = gu.qd_inv_transform_by_trans_quat(
            anchor, dyn_state.links.pos[i_l1, i_b], dyn_state.links.quat[i_l1, i_b]
        )
        pos2 = gu.qd_inv_transform_by_trans_quat(
            anchor, dyn_state.links.pos[i_l2, i_b], dyn_state.links.quat[i_l2, i_b]
        )
        relpose = gu.qd_quat_mul(gu.qd_inv_quat(dyn_state.links.quat[i_l1, i_b]), dyn_state.links.quat[i_l2, i_b])

        dyn_info.equalities.eq_type[i_e, i_b] = eq_type
        dyn_info.equalities.eq_obj1id[i_e, i_b] = i_l1
        dyn_info.equalities.eq_obj2id[i_e, i_b] = i_l2
        for i_3 in qd.static(range(3)):
            dyn_info.equalities.eq_data[i_e, i_b][i_3] = pos2[i_3]
            dyn_info.equalities.eq_data[i_e, i_b][i_3 + 3] = pos1[i_3]
        for i_4 in qd.static(range(4)):
            dyn_info.equalities.eq_data[i_e, i_b][i_4 + 6] = relpose[i_4]
        for i_t in qd.static(range(8)):
            dyn_info.equalities.eq_data[i_e, i_b][i_t + 10] = eq_data_tail[i_b_, i_t]

        dyn_info.equalities.sol_params[i_e, i_b] = qd.Vector(
            [2 * rigid_info.substep_dt[None], 1.0, 0.9, 0.95, 0.001, 0.5, 2.0]
        )

        constraint_state.qd_n_equalities[i_b] = constraint_state.qd_n_equalities[i_b] + 1


@qd.kernel(fastcache=True)
def kernel_delete_dynamic_constraint(
    i_l1: int,
    i_l2: int,
    envs_idx: qd.types.ndarray(),
    eq_type: int,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        for i_e in range(rigid_info.n_equalities[None], constraint_state.qd_n_equalities[i_b]):
            i_la = dyn_info.equalities.eq_obj1id[i_e, i_b]
            i_lb = dyn_info.equalities.eq_obj2id[i_e, i_b]
            if dyn_info.equalities.eq_type[i_e, i_b] == eq_type and (
                (i_la == i_l1 and i_lb == i_l2) or (i_la == i_l2 and i_lb == i_l1)
            ):
                # Nothing else wakes a link held asleep by the deleted constraint (see the hibernation pass of
                # func_build_islands)
                if qd.static(rigid_config.use_hibernation):
                    for i_side in range(2):
                        i_l = i_la
                        if i_side == 1:
                            i_l = i_lb
                        if dyn_state.links.is_hibernated[i_l, i_b]:
                            i_is = constraint_state.island.links_island_idx[i_l, i_b]
                            func_wakeup_island(
                                i_is, i_b, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config
                            )
                if i_e < constraint_state.qd_n_equalities[i_b] - 1:
                    # Swap-remove must move the whole constraint record, not just its type,
                    # otherwise the surviving slot keeps the deleted constraint's links/data.
                    i_last = constraint_state.qd_n_equalities[i_b] - 1
                    dyn_info.equalities.eq_type[i_e, i_b] = dyn_info.equalities.eq_type[i_last, i_b]
                    dyn_info.equalities.eq_obj1id[i_e, i_b] = dyn_info.equalities.eq_obj1id[i_last, i_b]
                    dyn_info.equalities.eq_obj2id[i_e, i_b] = dyn_info.equalities.eq_obj2id[i_last, i_b]
                    dyn_info.equalities.eq_data[i_e, i_b] = dyn_info.equalities.eq_data[i_last, i_b]
                    dyn_info.equalities.sol_params[i_e, i_b] = dyn_info.equalities.sol_params[i_last, i_b]
                constraint_state.qd_n_equalities[i_b] = constraint_state.qd_n_equalities[i_b] - 1


# =====================================================================================================================
# ================================================= Solving Iteration =================================================
# =====================================================================================================================

# ====================================== Hessian Matrix & Cholesky Factorization ======================================


@qd.func
def func_compute_island_envelope(
    i_b: int, i_island: int, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Compute one island's skyline envelope: the smallest island-local column that can be structurally nonzero in
    each local row of its Hessian block H = M + J.T @ D @ J. The two coupling sources are known a priori:
    - constraint supports: a constraint couples all DOFs in its support, so its smallest local DOF bounds the others;
    - mass: the kinematic tree (mass_parent_mask) couples a DOF with its ancestors and same-link DOFs.

    The island's DOFs are gathered in ascending global order (dof_id), so local order matches global order and the
    envelope is a valid band. Computed once per step (structural) and reused across Newton iterations.
    """
    n = constraint_state.island.dof_slices.n[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n = constraint_state.nt_H.shape[1]
    dof_base = constraint_state.island.dof_slices.start[i_island, i_b]
    con_base = constraint_state.island.constraint_slices.start[i_island, i_b]
    con_n = constraint_state.island.constraint_slices.n[i_island, i_b]

    for i_d_local in range(n):
        constraint_state.island.dof_env_start_local[dof_base + i_d_local, i_b] = i_d_local

    # Constraint coupling: a constraint's smallest live (|jac| > EPS) local DOF bounds the envelope of every other live
    # DOF it touches. Iterate the constraint's own support (jac_dofs_idx, mapped to island-local positions via
    # dof_local_pos) rather than scanning the whole island - O(support) instead of O(island size). The |jac| > EPS test
    # matches the whole-island scan it replaces and the assembly's outer guard, so DOFs that are structurally in the
    # support but currently have a zero Jacobian column are excluded identically, keeping the envelope deterministic.
    for i_lcon in range(con_n):
        i_c = constraint_state.island.constraint_id[con_base + i_lcon, i_b]
        col_min = n
        for i_jd in range(constraint_state.jac_n_dofs[i_c, i_b]):
            i_d_local = constraint_state.island.dof_local_pos[constraint_state.jac_dofs_idx[i_c, i_jd, i_b], i_b]
            if i_d_local < col_min:
                col_min = i_d_local
        for i_jd in range(constraint_state.jac_n_dofs[i_c, i_b]):
            i_d_local = constraint_state.island.dof_local_pos[constraint_state.jac_dofs_idx[i_c, i_jd, i_b], i_b]
            if col_min < constraint_state.island.dof_env_start_local[dof_base + i_d_local, i_b]:
                constraint_state.island.dof_env_start_local[dof_base + i_d_local, i_b] = col_min

    # Mass coupling: the smallest dof the mass matrix couples to each dof is a property of the kinematic tree
    # (dofs_mass_envelope_start), and it lies in the same island, so its local position bounds the envelope directly.
    for i_d_local in range(n):
        i_dg = constraint_state.island.dof_id[dof_base + i_d_local, i_b]
        j_dg = rigid_info.dofs_mass_envelope_start[i_dg]
        if j_dg < i_dg:
            j_d_local = constraint_state.island.dof_local_pos[j_dg, i_b]
            if j_d_local < constraint_state.island.dof_env_start_local[dof_base + i_d_local, i_b]:
                constraint_state.island.dof_env_start_local[dof_base + i_d_local, i_b] = j_d_local

    # Transpose the envelope into per-column heights: col_end[c] = max row whose envelope reaches column c. The
    # column-oriented sweeps (rank-1 update, direct factor, backward substitution) iterate rows (c, col_end[c]]
    # instead of testing every row below c against its envelope. O(sum_span), like the envelope itself.
    for i_d_local in range(n):
        constraint_state.island.dof_env_col_end[dof_base + i_d_local, i_b] = i_d_local
    for i_d_local in range(n):
        env_start = constraint_state.island.dof_env_start_local[dof_base + i_d_local, i_b]
        for j_d_local in range(env_start, i_d_local):
            if i_d_local > constraint_state.island.dof_env_col_end[dof_base + j_d_local, i_b]:
                constraint_state.island.dof_env_col_end[dof_base + j_d_local, i_b] = i_d_local


@qd.func
def func_add_cone_hessian_block(
    i_b: int,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    is_removal: qd.template() = False,
    scale_by_jacobi: qd.template() = False,
):
    """Accumulate J_c^T H_c J_c (the coupled elliptic-cone contribution) into the Hessian nt_H[i_b].

    A middle-zone contact adds the packed symmetric local block H_c over the cone rows' shared DOF support (top
    zone adds nothing; bottom zone is the plain per-row J^T D J the caller already accumulated with active=True). H_c
    is positive semi-definite (PSD), so nt_H stays symmetric positive definite (SPD) and the factor kernels are
    unchanged. is_removal negates the block, so a caller bracketing a non-destructive factor can carry the cone through
    an incrementally-maintained nt_H without a rebuild: add before the factor, remove after.

    On the CPU backend every cone's cone_prev_jaref is seeded from its current residuals, so the incremental factor's
    downdate targets exactly the block baked here (an adding caller always precedes the factor there).
    """
    n_rows = qd.static(rigid_config.rows_per_contact)
    ne = constraint_state.n_constraints_equality[i_b]
    nef = ne + constraint_state.n_constraints_frictionloss[i_b]
    n_cone = constraint_state.n_constraints_cone[i_b]
    for i_cone in range(n_cone // n_rows):
        i_head = nef + i_cone * n_rows
        rows_efc_D, rows_friction, con_mu, rows_jaref, latch = _func_cone_head_load(
            i_head, i_b, constraint_state, rigid_config
        )
        if qd.static(rigid_config.backend == gs.cpu):
            for i_r in qd.static(range(n_rows)):
                constraint_state.cone_prev_jaref[i_cone * n_rows + i_r, i_b] = rows_jaref[i_r]
        zone, N, T = _func_cone_zone(rows_jaref, con_mu, rows_friction, latch, rigid_config)
        if zone == 2:
            _rows_force, _cost, cone_H = _func_cone_middle(
                rows_jaref, rows_efc_D, con_mu, rows_friction, N, T, rigid_config
            )
            jac_n = constraint_state.jac_n_dofs[i_head, i_b]
            for i_d1_ in range(jac_n):
                i_d1 = constraint_state.jac_dofs_idx[i_head, i_d1_, i_b]
                # H_c applied to the entries of the cone rows at the first dof, the block being symmetric. A caller
                # bracketing a non-destructive factor maintains nt_H in scaled coordinates, which the block rides (see
                # nt_jacobi in constraint/data.py).
                rows_jac = qd.Vector.zero(gs.qd_float, n_rows)
                for i_r in qd.static(range(n_rows)):
                    rows_jac[i_r] = constraint_state.jac[i_head + i_r, i_d1, i_b]
                cone_H_jac = qd.Vector.zero(gs.qd_float, n_rows)
                for i_r in qd.static(range(n_rows)):
                    for j_r in qd.static(range(n_rows)):
                        cone_H_jac[i_r] = (
                            cone_H_jac[i_r]
                            + cone_H[qd.static(_tri_idx(min(i_r, j_r), max(i_r, j_r), n_rows))] * rows_jac[j_r]
                        )
                if qd.static(scale_by_jacobi):
                    cone_H_jac = cone_H_jac * constraint_state.nt_jacobi[i_d1, i_b]
                if qd.static(is_removal):
                    cone_H_jac = -cone_H_jac
                for i_d2_ in range(i_d1_ + 1):
                    i_d2 = constraint_state.jac_dofs_idx[i_head, i_d2_, i_b]
                    block = gs.qd_float(0.0)
                    for i_r in qd.static(range(n_rows)):
                        block = block + cone_H_jac[i_r] * constraint_state.jac[i_head + i_r, i_d2, i_b]
                    if qd.static(scale_by_jacobi):
                        block = block * constraint_state.nt_jacobi[i_d2, i_b]
                    row = qd.max(i_d1, i_d2)
                    col = qd.min(i_d1, i_d2)
                    constraint_state.nt_H[i_b, row, col] = constraint_state.nt_H[i_b, row, col] + block


@qd.func
def func_add_cone_hessian_block_coop(
    i_b: int,
    tid: int,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    is_removal: qd.template(),
    scale_by_jacobi: qd.template(),
):
    """Accumulate J_c^T H_c J_c into nt_H[i_b] (see func_add_cone_hessian_block) by the _K lanes of the env's block.

    The cones are taken in turn, every lane forming the cone's local block and the lanes striping the square of its
    dof support, the lower triangle written and the upper one skipped, one entry of nt_H per pair. Two cones on the
    same links share entries, so the lanes sync between cones. The lanes leave in sync.
    """
    _K = qd.static(32)
    n_rows = qd.static(rigid_config.rows_per_contact)
    ne = constraint_state.n_constraints_equality[i_b]
    nef = ne + constraint_state.n_constraints_frictionloss[i_b]
    n_cone = constraint_state.n_constraints_cone[i_b]
    for i_cone in range(n_cone // n_rows):
        i_head = nef + i_cone * n_rows
        rows_efc_D, rows_friction, con_mu, rows_jaref, latch = _func_cone_head_load(
            i_head, i_b, constraint_state, rigid_config
        )
        zone, N, T = _func_cone_zone(rows_jaref, con_mu, rows_friction, latch, rigid_config)
        if zone == 2:
            _rows_force, _cost, cone_H = _func_cone_middle(
                rows_jaref, rows_efc_D, con_mu, rows_friction, N, T, rigid_config
            )
            jac_n = constraint_state.jac_n_dofs[i_head, i_b]
            n_pairs = jac_n * jac_n
            for i_chunk_ in range((n_pairs + _K - 1) // _K):
                i_pair = i_chunk_ * _K + tid
                i_d1_ = i_pair // jac_n
                i_d2_ = i_pair - i_d1_ * jac_n
                if i_pair < n_pairs and i_d2_ <= i_d1_:
                    i_d1 = constraint_state.jac_dofs_idx[i_head, i_d1_, i_b]
                    i_d2 = constraint_state.jac_dofs_idx[i_head, i_d2_, i_b]
                    row = qd.max(i_d1, i_d2)
                    col = qd.min(i_d1, i_d2)
                    rows_jac_row = qd.Vector.zero(gs.qd_float, n_rows)
                    rows_jac_col = qd.Vector.zero(gs.qd_float, n_rows)
                    for i_r in qd.static(range(n_rows)):
                        rows_jac_row[i_r] = constraint_state.jac[i_head + i_r, row, i_b]
                        rows_jac_col[i_r] = constraint_state.jac[i_head + i_r, col, i_b]
                    block = _func_cone_block_product(cone_H, rows_jac_row, rows_jac_col)
                    # The block rides the stored Jacobi scale of nt_H, see nt_jacobi in constraint/data.py
                    if qd.static(scale_by_jacobi):
                        block = block * constraint_state.nt_jacobi[row, i_b] * constraint_state.nt_jacobi[col, i_b]
                    if qd.static(is_removal):
                        block = -block
                    constraint_state.nt_H[i_b, row, col] = constraint_state.nt_H[i_b, row, col] + block
        qd.simt.block.sync()


@qd.func
def func_wrap_cone_hessian(
    constraint_state: ConstraintState, rigid_config: qd.template(), is_removal: qd.template(), is_enabled: bool
):
    """Add (is_removal=False) or remove (is_removal=True) the coupled elliptic-cone Hessian block of every improved
    env, a no-op unless the elliptic cone is active and is_enabled holds. is_enabled is a runtime value: the seed
    passes it the arm flag write_L it takes at runtime (see func_solve_init).

    Bracketing the per-island tiled factor+solve, which reads nt_H without consuming it, with add then remove lets the
    cone ride the incrementally maintained nt_H: the current cone block is present while the factor reads nt_H, then
    removed so the next patch lands on a cone-free Hessian.
    """
    if qd.static(rigid_config.enable_elliptic_friction):
        _B = constraint_state.jac.shape[2]
        if qd.static(rigid_config.enable_cooperative_constraint_kernels):
            # The cones of an env by the lanes of its block, see func_add_cone_hessian_block_coop.
            _K = qd.static(32)
            qd.loop_config(name="wrap_cone_hessian", block_dim=_K)
            for i_flat in range(_B * _K):
                tid = i_flat % _K
                i_b = i_flat // _K
                if is_enabled and constraint_state.n_constraints[i_b] > 0 and constraint_state.improved[i_b]:
                    func_add_cone_hessian_block_coop(
                        i_b,
                        tid,
                        constraint_state,
                        rigid_config,
                        is_removal=is_removal,
                        scale_by_jacobi=rigid_config.enable_jacobi_equilibration,
                    )
        else:
            qd.loop_config(
                name="wrap_cone_hessian", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL, block_dim=32
            )
            for i_b in range(_B):
                if is_enabled and constraint_state.n_constraints[i_b] > 0 and constraint_state.improved[i_b]:
                    func_add_cone_hessian_block(
                        i_b,
                        constraint_state,
                        rigid_config,
                        is_removal=is_removal,
                        scale_by_jacobi=rigid_config.enable_jacobi_equilibration,
                    )


@qd.func
def func_add_cone_hessian_block_island(
    i_b: int,
    i_island: int,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    scale_by_jacobi: qd.template() = False,
):
    """Accumulate the coupled elliptic-cone contribution J_c^T H_c J_c of one island's middle-zone cones into nt_H.

    Island analogue of func_add_cone_hessian_block: a cone's rows share one DOF support and land in one island,
    so its middle-zone coupling is scattered over that support in the same island-local orientation as the
    assembly's J^T D J loop; the per-row J^T D J of the active rows is the caller's job. On the CPU backend every
    cone's cone_prev_jaref is seeded from its current residuals, so the incremental factor's downdate targets
    exactly the block baked here.
    """
    n_rows = qd.static(rigid_config.rows_per_contact)
    ne = constraint_state.n_constraints_equality[i_b]
    nef = ne + constraint_state.n_constraints_frictionloss[i_b]
    n_cone = constraint_state.n_constraints_cone[i_b]
    con_base = constraint_state.island.constraint_slices.start[i_island, i_b]
    con_n = constraint_state.island.constraint_slices.n[i_island, i_b]
    for i_lcon in range(con_n):
        i_c = constraint_state.island.constraint_id[con_base + i_lcon, i_b]
        if i_c >= nef and i_c < nef + n_cone and (i_c - nef) % n_rows == 0:
            rows_efc_D, rows_friction, con_mu, rows_jaref, latch = _func_cone_head_load(
                i_c, i_b, constraint_state, rigid_config
            )
            # cone_prev_jaref backs the CPU incremental downdate, so seed it on the CPU backend.
            if qd.static(rigid_config.backend == gs.cpu):
                i_cone_row = i_c - nef
                for i_r in qd.static(range(n_rows)):
                    constraint_state.cone_prev_jaref[i_cone_row + i_r, i_b] = rows_jaref[i_r]
            zone, N, T = _func_cone_zone(rows_jaref, con_mu, rows_friction, latch, rigid_config)
            if zone == 2:
                _rows_force, _cost, cone_H = _func_cone_middle(
                    rows_jaref, rows_efc_D, con_mu, rows_friction, N, T, rigid_config
                )
                jac_n = constraint_state.jac_n_dofs[i_c, i_b]
                for i_d1_ in range(jac_n):
                    i_d1 = constraint_state.jac_dofs_idx[i_c, i_d1_, i_b]
                    # H_c applied to the entries of the cone rows at the first dof, the block being symmetric. H is
                    # maintained in scaled coordinates; see nt_jacobi in constraint/data.py.
                    rows_jac = qd.Vector.zero(gs.qd_float, n_rows)
                    for i_r in qd.static(range(n_rows)):
                        rows_jac[i_r] = constraint_state.jac[i_c + i_r, i_d1, i_b]
                    cone_H_jac = qd.Vector.zero(gs.qd_float, n_rows)
                    for i_r in qd.static(range(n_rows)):
                        for j_r in qd.static(range(n_rows)):
                            cone_H_jac[i_r] = (
                                cone_H_jac[i_r]
                                + cone_H[qd.static(_tri_idx(min(i_r, j_r), max(i_r, j_r), n_rows))] * rows_jac[j_r]
                            )
                    if qd.static(scale_by_jacobi):
                        cone_H_jac = cone_H_jac * constraint_state.nt_jacobi[i_d1, i_b]
                    for i_d2_ in range(i_d1_, jac_n):
                        i_d2 = constraint_state.jac_dofs_idx[i_c, i_d2_, i_b]
                        row = qd.max(i_d1, i_d2)
                        col = qd.min(i_d1, i_d2)
                        if qd.static(rigid_config.sparse_solve):
                            if (
                                constraint_state.island.dof_local_pos[i_d1, i_b]
                                >= constraint_state.island.dof_local_pos[i_d2, i_b]
                            ) != (i_d1 >= i_d2):
                                row, col = col, row
                        block = gs.qd_float(0.0)
                        for i_r in qd.static(range(n_rows)):
                            block = block + cone_H_jac[i_r] * constraint_state.jac[i_c + i_r, i_d2, i_b]
                        if qd.static(scale_by_jacobi):
                            block = block * constraint_state.nt_jacobi[i_d2, i_b]
                        constraint_state.nt_H[i_b, row, col] = constraint_state.nt_H[i_b, row, col] + block


@qd.func
def func_copy_cone_free_hessian_island(i_b: int, i_island: int, constraint_state: ConstraintState, save: qd.template()):
    """Copy one island's skyline-envelope block between nt_H's factor slots and its packed cone-free mirror.

    save=True snapshots the freshly assembled cone-free block (before the cone blocks land) into each slot's mirror
    (diagonal into nt_H_cone_free_diag, whose lower slot belongs to the factor); save=False restores it for a
    rebuild. The islands partition the DOFs, so a block's mirror slots are never touched by another island or by any
    factor-side consumer. The envelope footprint covers every entry the assembly, cone bake and factor touch, so the
    copy is a complete block transfer.
    """
    n = constraint_state.island.dof_slices.n[i_island, i_b]
    dof_base = constraint_state.island.dof_slices.start[i_island, i_b]
    for i_d in range(n):
        i_dg = constraint_state.island.dof_id[dof_base + i_d, i_b]
        env_start = constraint_state.island.dof_env_start_local[dof_base + i_d, i_b]
        if qd.static(save):
            constraint_state.nt_H_cone_free_diag[i_dg, i_b] = constraint_state.nt_H[i_b, i_dg, i_dg]
        else:
            constraint_state.nt_H[i_b, i_dg, i_dg] = constraint_state.nt_H_cone_free_diag[i_dg, i_b]
        for j_d in range(env_start, i_d):
            j_dg = constraint_state.island.dof_id[dof_base + j_d, i_b]
            if qd.static(save):
                constraint_state.nt_H[i_b, j_dg, i_dg] = constraint_state.nt_H[i_b, i_dg, j_dg]
            else:
                constraint_state.nt_H[i_b, i_dg, j_dg] = constraint_state.nt_H[i_b, j_dg, i_dg]


@qd.func
def func_update_cone_free_hessian_flip(
    i_b: int, i_c: int, constraint_state: ConstraintState, rigid_config: qd.template()
):
    """Accumulate a flipped constraint's signed J^T D J rank-1 block into the packed cone-free Hessian.

    The sign follows the constraint's current active state (+D turned active, -D turned inactive), keeping the
    cone-free mirror of nt_H equal to the assembly of the current active set. The scatter mirrors the assembly's
    island-local storage orientation, transposed into each slot's mirror, with the diagonal in nt_H_cone_free_diag.
    """
    efc_D = constraint_state.efc_D[i_c, i_b]
    if not constraint_state.active[i_c, i_b]:
        efc_D = -efc_D
    jac_n = constraint_state.jac_n_dofs[i_c, i_b]
    for i_d1_ in range(jac_n):
        i_d1 = constraint_state.jac_dofs_idx[i_c, i_d1_, i_b]
        for i_d2_ in range(i_d1_, jac_n):
            i_d2 = constraint_state.jac_dofs_idx[i_c, i_d2_, i_b]
            v = constraint_state.jac[i_c, i_d1, i_b] * constraint_state.jac[i_c, i_d2, i_b] * efc_D
            # The mirror is maintained in scaled coordinates; see nt_jacobi in constraint/data.py
            if qd.static(rigid_config.enable_jacobi_equilibration):
                v = v * constraint_state.nt_jacobi[i_d1, i_b] * constraint_state.nt_jacobi[i_d2, i_b]
            if i_d1 == i_d2:
                constraint_state.nt_H_cone_free_diag[i_d1, i_b] = constraint_state.nt_H_cone_free_diag[i_d1, i_b] + v
            else:
                row = qd.max(i_d1, i_d2)
                col = qd.min(i_d1, i_d2)
                if qd.static(rigid_config.sparse_solve):
                    if (
                        constraint_state.island.dof_local_pos[i_d1, i_b]
                        >= constraint_state.island.dof_local_pos[i_d2, i_b]
                    ) != (i_d1 >= i_d2):
                        row, col = col, row
                constraint_state.nt_H[i_b, col, row] = constraint_state.nt_H[i_b, col, row] + v


@qd.func
def func_hessian_direct_batch(
    i_b: int, i_island: int, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Compute the Hessian block H = M + J.T @ D @ J of island i_island.

    Only the lower triangle is written (H is symmetric); the solver always reads from the lower triangle.

    The island's n x n block is assembled in place into the lower triangle of nt_H[i_b] at the island's global DOF
    rows/cols (dof_id maps the island's local index to its global dof, in ascending order). The global Hessian is block-
    diagonal by island, so the off-block entries are left untouched. The island's constraints are listed in
    constraint_id[constraint.start : +constraint.n].
    """
    n = constraint_state.island.dof_slices.n[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n = constraint_state.nt_H.shape[1]
    dof_base = constraint_state.island.dof_slices.start[i_island, i_b]
    con_base = constraint_state.island.constraint_slices.start[i_island, i_b]
    # Self-contained scale refresh over the island's own DOFs and constraints: assembly consumes it below, and a
    # lone island's rebuild must not depend on any other island assembling (see nt_jacobi in constraint/data.py).
    if qd.static(rigid_config.enable_jacobi_equilibration):
        con_n_scale = constraint_state.island.constraint_slices.n[i_island, i_b]
        for i_d in range(n):
            i_dg = constraint_state.island.dof_id[dof_base + i_d, i_b]
            constraint_state.nt_jacobi[i_dg, i_b] = rigid_info.mass_mat[i_dg, i_dg, i_b]
        # Each active row adds D * jac^2 to the diagonal of every dof of its support, the rows in list order so every
        # dof sums its rows in that order. Walking the rows' supports costs their total size, where a sweep of every dof
        # of the island over every row would read n_dofs * n_rows Jacobian entries, most of them structural zeros.
        for i_lcon in range(con_n_scale):
            i_c = constraint_state.island.constraint_id[con_base + i_lcon, i_b]
            if constraint_state.active[i_c, i_b]:
                efc_D = constraint_state.efc_D[i_c, i_b]
                for i_d_ in range(constraint_state.jac_n_dofs[i_c, i_b]):
                    i_dg = constraint_state.jac_dofs_idx[i_c, i_d_, i_b]
                    constraint_state.nt_jacobi[i_dg, i_b] = (
                        constraint_state.nt_jacobi[i_dg, i_b] + efc_D * constraint_state.jac[i_c, i_dg, i_b] ** 2
                    )
        if qd.static(rigid_config.enable_elliptic_friction):
            n_rows_scale = qd.static(rigid_config.rows_per_contact)
            nef_scale = constraint_state.n_constraints_equality[i_b] + constraint_state.n_constraints_frictionloss[i_b]
            n_cone_scale = constraint_state.n_constraints_cone[i_b]
            for i_lcon in range(con_n_scale):
                i_c = constraint_state.island.constraint_id[con_base + i_lcon, i_b]
                if i_c >= nef_scale and i_c < nef_scale + n_cone_scale and (i_c - nef_scale) % n_rows_scale == 0:
                    rows_efc_D, rows_friction, con_mu, rows_jaref, latch = _func_cone_head_load(
                        i_c, i_b, constraint_state, rigid_config
                    )
                    zone, N, T = _func_cone_zone(rows_jaref, con_mu, rows_friction, latch, rigid_config)
                    if zone == 2:
                        _rows_force, _cost, cone_H = _func_cone_middle(
                            rows_jaref, rows_efc_D, con_mu, rows_friction, N, T, rigid_config
                        )
                        jac_n = constraint_state.jac_n_dofs[i_c, i_b]
                        for i_d1_ in range(jac_n):
                            i_d1 = constraint_state.jac_dofs_idx[i_c, i_d1_, i_b]
                            rows_jac = qd.Vector.zero(gs.qd_float, n_rows_scale)
                            for i_r in qd.static(range(n_rows_scale)):
                                rows_jac[i_r] = constraint_state.jac[i_c + i_r, i_d1, i_b]
                            constraint_state.nt_jacobi[i_d1, i_b] = constraint_state.nt_jacobi[
                                i_d1, i_b
                            ] + _func_cone_block_product(cone_H, rows_jac, rows_jac)
        for i_d in range(n):
            i_dg = constraint_state.island.dof_id[dof_base + i_d, i_b]
            hess_diag = constraint_state.nt_jacobi[i_dg, i_b]
            s = gs.qd_float(1.0)
            if hess_diag > 0.0:
                s = 1.0 / qd.sqrt(hess_diag)
            constraint_state.nt_jacobi[i_dg, i_b] = s
    con_n = constraint_state.island.constraint_slices.n[i_island, i_b]
    # The assembly and the factor visit only the row's skyline envelope [env_start, i_d]: entries below env_start are
    # structurally zero (no constraint or mass coupling reaches them). The skyline solve reads within the same band; the
    # dense block solve (see func_cholesky_solve_batch) reads the whole lower triangle, so off the skyline path the
    # entries below the envelope are zeroed here rather than left as an earlier step's factor wrote them. The extra
    # stores run once per seed, which the solve's per-iteration dense reads amortize to nothing measurable.
    for i_d in range(n):
        i_dg = constraint_state.island.dof_id[dof_base + i_d, i_b]
        j_lo = 0
        if qd.static(rigid_config.sparse_solve):
            j_lo = constraint_state.island.dof_env_start_local[dof_base + i_d, i_b]
        for j_d in range(j_lo, i_d + 1):
            j_dg = constraint_state.island.dof_id[dof_base + j_d, i_b]
            constraint_state.nt_H[i_b, i_dg, j_dg] = gs.qd_float(0.0)
    # H += J.T @ D @ J by blocks: the rows_per_contact consecutive rows sharing one support (a contact) scatter
    # together, each pair of the support read and written once, oriented by island-local position like every
    # per-island factor and solve read of the block (dof_id permutes the trees on the CPU skyline path).
    n_rows = qd.static(rigid_config.rows_per_contact)
    i_lcon = 0
    while i_lcon < con_n:
        i_c = constraint_state.island.constraint_id[con_base + i_lcon, i_b]
        jac_n = constraint_state.jac_n_dofs[i_c, i_b]
        n_block = 1
        if i_lcon + n_rows <= con_n:
            is_block = True
            for i_r in qd.static(range(1, n_rows)):
                i_cr = constraint_state.island.constraint_id[con_base + i_lcon + i_r, i_b]
                if i_cr != i_c + i_r or constraint_state.jac_n_dofs[i_cr, i_b] != jac_n:
                    is_block = False
                else:
                    for i_jd in range(jac_n):
                        if (
                            constraint_state.jac_dofs_idx[i_c, i_jd, i_b]
                            != constraint_state.jac_dofs_idx[i_cr, i_jd, i_b]
                        ):
                            is_block = False
            if is_block:
                n_block = n_rows
        is_any_active = False
        for i_r in range(n_block):
            if constraint_state.active[i_c + i_r, i_b]:
                is_any_active = True
        if is_any_active:
            for i_d1_ in range(jac_n):
                i_d1 = constraint_state.jac_dofs_idx[i_c, i_d1_, i_b]
                # The entries of the block's rows at the first dof, weighted by D, the inactive rows left at zero. They
                # carry the rows' scales so H assembles equilibrated; see nt_jacobi in constraint/data.py.
                rows_coef = qd.Vector.zero(gs.qd_float, n_rows)
                for i_r in qd.static(range(n_rows)):
                    if i_r < n_block:
                        if constraint_state.active[i_c + i_r, i_b]:
                            rows_coef[i_r] = (
                                constraint_state.jac[i_c + i_r, i_d1, i_b] * constraint_state.efc_D[i_c + i_r, i_b]
                            )
                if qd.static(rigid_config.enable_jacobi_equilibration):
                    rows_coef = rows_coef * constraint_state.nt_jacobi[i_d1, i_b]
                for i_d2_ in range(i_d1_, jac_n):
                    i_d2 = constraint_state.jac_dofs_idx[i_c, i_d2_, i_b]
                    row = qd.max(i_d1, i_d2)
                    col = qd.min(i_d1, i_d2)
                    if qd.static(rigid_config.sparse_solve):
                        if (
                            constraint_state.island.dof_local_pos[i_d1, i_b]
                            >= constraint_state.island.dof_local_pos[i_d2, i_b]
                        ) != (i_d1 >= i_d2):
                            row, col = col, row
                    contrib = gs.qd_float(0.0)
                    for i_r in qd.static(range(n_rows)):
                        if i_r < n_block:
                            contrib = contrib + rows_coef[i_r] * constraint_state.jac[i_c + i_r, i_d2, i_b]
                    if qd.static(rigid_config.enable_jacobi_equilibration):
                        contrib = contrib * constraint_state.nt_jacobi[i_d2, i_b]
                    constraint_state.nt_H[i_b, row, col] = constraint_state.nt_H[i_b, row, col] + contrib
        i_lcon = i_lcon + n_block
    # H += M over the island's dofs, bounded by each dof's mass block (dofs_mass_block_start, mapped to local through
    # dof_local_pos): the mass couples no dofs across blocks, and a block lies within the envelope.
    for i_d in range(n):
        i_dg = constraint_state.island.dof_id[dof_base + i_d, i_b]
        mass_block_start = rigid_info.dofs_mass_block_start[i_dg]
        mass_lo = constraint_state.island.dof_local_pos[mass_block_start, i_b]
        for j_d in range(mass_lo, i_d + 1):
            j_dg = constraint_state.island.dof_id[dof_base + j_d, i_b]
            mass = rigid_info.mass_mat[i_dg, j_dg, i_b]
            # Scaled like the island scatter above
            if qd.static(rigid_config.enable_jacobi_equilibration):
                mass = mass * constraint_state.nt_jacobi[i_dg, i_b] * constraint_state.nt_jacobi[j_dg, i_b]
            constraint_state.nt_H[i_b, i_dg, j_dg] = constraint_state.nt_H[i_b, i_dg, j_dg] + mass
    # Persist the cone-free block before the cone blocks land, so a rebuild restores it by an envelope copy and
    # bakes the current cone blocks on top instead of reassembling J^T D J (func_factor_island_incremental_or_direct).
    if qd.static(rigid_config.enable_cone_free_hessian_reuse):
        func_copy_cone_free_hessian_island(i_b, i_island, constraint_state, save=True)
    # Coupled elliptic-cone Hessian block for this island's middle-zone cones; the per-row J^T D J of the active
    # rows was already added above.
    if qd.static(rigid_config.enable_elliptic_friction):
        func_add_cone_hessian_block_island(
            i_b, i_island, constraint_state, rigid_config, scale_by_jacobi=rigid_config.enable_jacobi_equilibration
        )


@qd.func
def func_packed_tile_pos(i: int, j: int, tile_size: qd.template(), max_dofs: qd.template()):
    """Return the row and column of entry (i, j), i >= j, of the lower triangle in the packed tile of the tiled factor.

    The tile holds the blocks of tile_size x tile_size of the lower triangle of a block of up to max_dofs dofs, one
    below the other in row-major block order ((0, 0), (1, 0), (1, 1), (2, 0), ...), the blocks above the diagonal being
    left out. A block of a single tile is the tile itself.
    """
    row, col = i, j
    if qd.static(max_dofs > tile_size):
        i_blk = i // tile_size
        j_blk = j // tile_size
        row = (i_blk * (i_blk + 1) // 2 + j_blk) * tile_size + i - i_blk * tile_size
        col = j - j_blk * tile_size
    return row, col


@qd.func
def func_next_cholesky_shift(diag_shift: float, n: int, eps: float) -> float:
    """Next relative diagonal shift after a Cholesky pivot breakdown (0 -> 4 * n * eps, then x32 per retry).

    With MAX_RETRIES = 12 (attempt 0 unshifted, attempts 1..11 shifted), even n = 1 in fp64 reaches
    4 * EPS_64 * 32^10 = 1.0, where any finite PSD Hessian H + diag_shift * diag(H) is guaranteed SPD with
    equilibrated min eigenvalue >= 0.5.
    """
    SHIFT_BASE = qd.static(4.0)
    SHIFT_GROWTH = qd.static(32.0)
    return SHIFT_BASE * gs.qd_float(n) * eps if diag_shift == 0.0 else diag_shift * SHIFT_GROWTH


@qd.func
def func_island_assemble_factor_solve_tiled(
    i_b: int,
    i_island: int,
    tid: int,
    sh_L,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    TileCls: qd.template(),
    tile_size: qd.template(),
    max_dofs: qd.template(),
    is_last_class: qd.template(),
    write_L: bool,
):
    """Barrier-free tiled Cholesky factor + triangular solve of one island's Newton system.

    Stages the island's Hessian block, held at its global dof rows and columns of nt_H, into the shared tile sh_L and
    factors it there with register-streaming TileTxT primitives, a block whose dofs are one ascending run copied tile
    by tile and a scattered one gathered through dof_id. sh_L holds the blocks of the lower triangle alone, packed one
    below the other (see func_packed_tile_pos), which spares the shared memory of the blocks above the diagonal.

    The call serves one size class of islands (see island_tile_caps), its tile of TileCls with tile_size lanes: an
    island of up to max_dofs dofs factors in the shared tile sh_L of max_dofs rows, and the last class also takes what
    no tile holds, the islands above max_dofs, which factor in global memory through the island's dof list, a path
    compiled only where an island can exceed the last cap (see has_island_above_tile_cap in rigid/data.py).

    nt_H holds the island's Hessian block on entry, assembled or maintained by func_island_hessian_assemble_all. The
    factor above the last cap runs in place, so it consumes the block, which the graph assembles anew every iteration.

    L stays in the shared tile sh_L (local island indices); grad/Mgrad are global, reached through dof_id. block.sync
    fences the staging before the cooperative factor and the result before the caller's termination test.

    write_L persists L from sh_L back into the island's nt_H block, needed when a later step reads L from nt_H rather
    than re-factoring (the monolith's incremental rank-1 iterations); the decomposed graph re-factors every iteration
    so it leaves write_L False and keeps nt_H holding the raw Hessian.
    """
    T = qd.static(tile_size)
    LOG2_T = qd.static(T.bit_length() - 1)
    EPS = rigid_info.EPS[None]

    n = constraint_state.island.dof_slices.n[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n = constraint_state.nt_H.shape[1]
    dof_base = constraint_state.island.dof_slices.start[i_island, i_b]
    # The dof list of a single-island scene is the identity (its one island holds every dof in order), so its block
    # is the whole of nt_H and its dofs read by index; another scene reads them through the list.
    i_d_start = 0
    is_contiguous = True
    if qd.static(not rigid_config.is_single_island):
        i_d_start = constraint_state.island.dof_id[dof_base, i_b]
        is_contiguous = constraint_state.island.dof_id[dof_base + n - 1, i_b] == i_d_start + n - 1

    # Retry with a growing relative diagonal shift (H + shift * diag(H)) whenever any Cholesky pivot cancels below
    # EPS * max(H_ii, EPS), discarding the partial factor rather than flooring pivots, so every accepted L is an exact
    # SPD Cholesky factor with |L_ij| <= sqrt((1 + shift) * H_ii).
    MAX_RETRIES = qd.static(12)

    # The island's gathered DOFs are ascending, so the block is contiguous iff first and last span exactly n indices.
    # Within the class the block is staged into the shared tile, by tile copies when contiguous and gathered through
    # dof_id otherwise, and factored there in place (fused factor + solve). Above the largest class the block factors
    # in nt_H global (no shared-memory DOF cap), so even a whole-body-sized island avoids a serial scalar solve.
    # Quadrants forbids `return` inside a runtime branch, so these are an if/elif.
    if n <= qd.static(max_dofs):
        N_BLOCKS = (n + T - 1) // T
        diag_shift = gs.qd_float(0.0)
        is_factored = False
        for _i_retry in range(MAX_RETRIES):
            if not is_factored:
                # --- Stage the lower triangle of the island block into sh_L (local indices) ---
                if is_contiguous:
                    for k_blk in range(N_BLOCKS):
                        k_blk_lo = k_blk * T
                        k_blk_hi = qd.min(k_blk_lo + T, n)
                        for i_blk in range(k_blk, N_BLOCKS):
                            i_blk_lo = i_blk * T
                            i_blk_hi = qd.min(i_blk_lo + T, n)
                            H_ik = TileCls.zeros(dtype=gs.qd_float)
                            H_ik[:] = constraint_state.nt_H[
                                i_b,
                                i_d_start + i_blk_lo : i_d_start + i_blk_hi,
                                i_d_start + k_blk_lo : i_d_start + k_blk_hi,
                            ]
                            i_tile_row, _ = func_packed_tile_pos(i_blk_lo, k_blk_lo, T, max_dofs)
                            sh_L[i_tile_row : i_tile_row + i_blk_hi - i_blk_lo, 0 : k_blk_hi - k_blk_lo] = H_ik
                else:
                    n_tri = n * (n + 1) // 2
                    i_tri = tid
                    while i_tri < n_tri:
                        i_d_local, j_d_local = linear_to_lower_tri(i_tri)
                        i_d = constraint_state.island.dof_id[dof_base + i_d_local, i_b]
                        j_d = constraint_state.island.dof_id[dof_base + j_d_local, i_b]
                        i_row, i_col = func_packed_tile_pos(i_d_local, j_d_local, T, max_dofs)
                        sh_L[i_row, i_col] = constraint_state.nt_H[i_b, i_d, j_d]
                        i_tri = i_tri + T
                qd.simt.block.sync()

                if diag_shift > 0.0:
                    for k_blk in range(N_BLOCKS):
                        k_blk_lo = k_blk * T
                        k_n = qd.min(T, n - k_blk_lo)
                        if tid < k_n:
                            k_tile_row, _ = func_packed_tile_pos(k_blk_lo, k_blk_lo, T, max_dofs)
                            sh_L[k_tile_row + tid, tid] = sh_L[k_tile_row + tid, tid] * (1.0 + diag_shift)
                    qd.simt.block.sync()

                # --- Blocked left-looking Cholesky in place in sh_L (register tiles, no block sync) ---
                # Column block k_blk reads its own blocks of H once, before it overwrites them with L, and the prior
                # columns it subtracts already hold L, so the factor needs no second buffer.
                is_indefinite = False
                for k_blk in range(N_BLOCKS):
                    if not is_indefinite:
                        k_blk_lo = k_blk * T
                        k_blk_hi = qd.min(k_blk_lo + T, n)
                        k_n = k_blk_hi - k_blk_lo
                        k_tile_row, _ = func_packed_tile_pos(k_blk_lo, k_blk_lo, T, max_dofs)
                        L_kk = TileCls.eye(dtype=gs.qd_float)
                        L_kk[:] = sh_L[k_tile_row : k_tile_row + k_n, 0:k_n]
                        for j_blk in range(k_blk):
                            kj_tile_row, _ = func_packed_tile_pos(k_blk_lo, j_blk * T, T, max_dofs)
                            for i_col in range(T):
                                v = sh_L[kj_tile_row : kj_tile_row + k_n, i_col]
                                L_kk -= qd.outer(v, v)
                        # Reject any pivot below EPS * max(H_ii, EPS) and abort before panel updates (no flooring).
                        diag_orig = gs.qd_float(1.0)
                        if tid < k_n:
                            diag_orig = sh_L[k_tile_row + tid, tid]
                        pivot_tol = EPS * qd.max(diag_orig, EPS)
                        L_kk.cholesky_(gs.qd_float(0.0))
                        sh_L[k_tile_row : k_tile_row + k_n, 0:k_n] = L_kk
                        is_lane_indefinite = tid < k_n and not (sh_L[k_tile_row + tid, tid] > qd.sqrt(pivot_tol))
                        is_indefinite = qd.simt.subgroup.any_true_tiled(is_lane_indefinite, LOG2_T) != 0
                        if not is_indefinite:
                            for i_blk in range(k_blk + 1, N_BLOCKS):
                                i_blk_lo = i_blk * T
                                i_n = qd.min(i_blk_lo + T, n) - i_blk_lo
                                ik_tile_row, _ = func_packed_tile_pos(i_blk_lo, k_blk_lo, T, max_dofs)
                                L_ik = TileCls.zeros(dtype=gs.qd_float)
                                L_ik[:] = sh_L[ik_tile_row : ik_tile_row + i_n, 0:k_n]
                                for j_blk in range(k_blk):
                                    ij_tile_row, _ = func_packed_tile_pos(i_blk_lo, j_blk * T, T, max_dofs)
                                    kj_tile_row, _ = func_packed_tile_pos(k_blk_lo, j_blk * T, T, max_dofs)
                                    for i_col in range(T):
                                        v_own = sh_L[ij_tile_row : ij_tile_row + i_n, i_col]
                                        v_diag = sh_L[kj_tile_row : kj_tile_row + k_n, i_col]
                                        L_ik -= qd.outer(v_own, v_diag)
                                L_kk.solve_triangular_(L_ik)
                                sh_L[ik_tile_row : ik_tile_row + i_n, 0:k_n] = L_ik

                if is_indefinite:
                    diag_shift = func_next_cholesky_shift(diag_shift, n, EPS)
                    qd.simt.block.sync()
                else:
                    is_factored = True

        # --- Triangular solve grad -> Mgrad from sh_L (local indices; grad/Mgrad global through dof_id) ---
        # Column-oriented substitutions on registers: lane tid holds rows tid + k * T of the vector, the lane owning row
        # j solves it and broadcasts it, and every lane removes its contribution from the rows it holds. A step costs
        # one broadcast and one multiply-add per row held, the substitutions being latency-bound at this size.
        N_ROWS_PER_LANE = qd.static((max_dofs + T - 1) // T)
        v = qd.Vector.zero(gs.qd_float, N_ROWS_PER_LANE)
        for k in qd.static(range(N_ROWS_PER_LANE)):
            i_d_local = k * T + tid
            if i_d_local < n:
                i_d = i_d_local
                if qd.static(not rigid_config.is_single_island):
                    i_d = constraint_state.island.dof_id[dof_base + i_d_local, i_b]
                v[k] = constraint_state.grad[i_d, i_b]
                # L factors the scaled block, so the solve wraps with nt_jacobi (see constraint/data.py).
                if qd.static(rigid_config.enable_jacobi_equilibration):
                    v[k] = v[k] * constraint_state.nt_jacobi[i_d, i_b]
        # The substitutions read rows of sh_L the factor wrote from other lanes
        qd.simt.block.sync()
        # Forward substitution L y = grad, then backward substitution L^T x = y, the direction resolved at compile time
        # so that each step carries a single update.
        for i_pass in qd.static(range(2)):
            for j_step in range(n):
                j_d_local = j_step
                if qd.static(i_pass == 1):
                    j_d_local = n - 1 - j_step
                j_row, j_col = func_packed_tile_pos(j_d_local, j_d_local, T, max_dofs)
                x_j = su.qd_lane_vector_get(v, j_d_local, T) / sh_L[j_row, j_col]
                for k in qd.static(range(N_ROWS_PER_LANE)):
                    i_d_local = k * T + tid
                    if i_d_local == j_d_local:
                        v[k] = x_j
                    else:
                        if qd.static(i_pass == 0):
                            if j_d_local < i_d_local and i_d_local < n:
                                i_row, i_col = func_packed_tile_pos(i_d_local, j_d_local, T, max_dofs)
                                v[k] = v[k] - sh_L[i_row, i_col] * x_j
                        else:
                            if i_d_local < j_d_local:
                                i_row, i_col = func_packed_tile_pos(j_d_local, i_d_local, T, max_dofs)
                                v[k] = v[k] - sh_L[i_row, i_col] * x_j

        # Write the solved Mgrad back to global memory (local registers -> global through dof_id)
        for k in qd.static(range(N_ROWS_PER_LANE)):
            i_d_local = k * T + tid
            if i_d_local < n:
                i_d = i_d_local
                if qd.static(not rigid_config.is_single_island):
                    i_d = constraint_state.island.dof_id[dof_base + i_d_local, i_b]
                constraint_state.Mgrad[i_d, i_b] = v[k]
                if qd.static(rigid_config.enable_jacobi_equilibration):
                    constraint_state.Mgrad[i_d, i_b] = v[k] * constraint_state.nt_jacobi[i_d, i_b]
        qd.simt.block.sync()

        # Persist the factor: store L's lower triangle (local sh_L) at the island's global dof rows and columns of
        # nt_H so a caller that reads L from nt_H instead of re-factoring (the monolith's incremental rank-1
        # iterations, see func_cholesky_solve_batch) finds it there.
        if write_L:
            if tid == 0:
                constraint_state.island.is_factor_shifted[i_island, i_b] = diag_shift > 0.0
            i_r = tid
            while i_r < n:
                i_d = i_r
                if qd.static(not rigid_config.is_single_island):
                    i_d = constraint_state.island.dof_id[dof_base + i_r, i_b]
                for j_d_local in range(i_r + 1):
                    j_d = j_d_local
                    if qd.static(not rigid_config.is_single_island):
                        j_d = constraint_state.island.dof_id[dof_base + j_d_local, i_b]
                    i_row, i_col = func_packed_tile_pos(i_r, j_d_local, T, max_dofs)
                    constraint_state.nt_H[i_b, i_d, j_d] = sh_L[i_row, i_col]
                i_r = i_r + T
            qd.simt.block.sync()
    elif qd.static(is_last_class and rigid_config.has_island_above_tile_cap):
        # Island above the last cap: the same register-tiled left-looking Cholesky with L kept in nt_H global, so there
        # is no dof cap, then a T-threaded triangular solve reading L from nt_H with Mgrad as the working vector. Every
        # row and column of the block is reached through the island's dof list, so a scattered island factors the same
        # way as a contiguous one (whose list is an offset, see func_list_item). The tile slice loads take one
        # contiguous range, so the tiles load and store their rows register by register, lane tid holding row tid
        # (the tile's r field). block_dim == T == one subgroup, so the cooperative tile accesses are lockstep and no
        # block.sync separates the column blocks.
        dof_range = constraint_state.island.dof_range_start[i_island, i_b]
        N_BLOCKS = (n + T - 1) // T
        diag_shift = gs.qd_float(0.0)
        is_factored = False
        for i_retry in range(MAX_RETRIES):
            if not is_factored:
                if i_retry > 0:
                    qd.simt.block.sync()
                    if tid == 0:
                        func_hessian_direct_batch(i_b, i_island, constraint_state, rigid_info, rigid_config)
                    qd.simt.block.sync()
                    for i_blk in range(N_BLOCKS):
                        i_d_local = i_blk * T + tid
                        if i_d_local < n:
                            i_d = func_list_item(
                                constraint_state.island.dof_id, dof_base + i_d_local, dof_base, dof_range, i_b
                            )
                            constraint_state.nt_H[i_b, i_d, i_d] = constraint_state.nt_H[i_b, i_d, i_d] * (
                                1.0 + diag_shift
                            )
                    qd.simt.block.sync()
                is_indefinite = False
                for k_blk in range(N_BLOCKS):
                    if not is_indefinite:
                        k_blk_lo = k_blk * T
                        k_n = qd.min(T, n - k_blk_lo)
                        k_d_row = func_list_item(
                            constraint_state.island.dof_id,
                            dof_base + qd.min(k_blk_lo + tid, n - 1),
                            dof_base,
                            dof_range,
                            i_b,
                        )
                        L_kk = TileCls.eye(dtype=gs.qd_float)
                        if tid < k_n:
                            for j in qd.static(range(T)):
                                if j < k_n:
                                    k_d_col = func_list_item(
                                        constraint_state.island.dof_id,
                                        dof_base + k_blk_lo + j,
                                        dof_base,
                                        dof_range,
                                        i_b,
                                    )
                                    L_kk.r[j] = constraint_state.nt_H[i_b, k_d_row, k_d_col]
                        for j_blk in range(k_blk):
                            j_blk_lo = j_blk * T
                            for i_col in range(T):
                                j_d = func_list_item(
                                    constraint_state.island.dof_id,
                                    dof_base + j_blk_lo + i_col,
                                    dof_base,
                                    dof_range,
                                    i_b,
                                )
                                v = gs.qd_float(0.0)
                                if tid < k_n:
                                    v = constraint_state.nt_H[i_b, k_d_row, j_d]
                                L_kk -= qd.outer(v, v)
                        # Reject any pivot below EPS * max(H_ii, EPS) and abort before panel updates (no flooring).
                        diag_orig = gs.qd_float(1.0)
                        if tid < k_n:
                            diag_orig = constraint_state.nt_H[i_b, k_d_row, k_d_row]
                        pivot_tol = EPS * qd.max(diag_orig, EPS)
                        L_kk.cholesky_(gs.qd_float(0.0))
                        is_lane_indefinite = False
                        if tid < k_n:
                            for j in qd.static(range(T)):
                                if j < k_n:
                                    k_d_col = func_list_item(
                                        constraint_state.island.dof_id,
                                        dof_base + k_blk_lo + j,
                                        dof_base,
                                        dof_range,
                                        i_b,
                                    )
                                    constraint_state.nt_H[i_b, k_d_row, k_d_col] = L_kk.r[j]
                            if not (constraint_state.nt_H[i_b, k_d_row, k_d_row] > qd.sqrt(pivot_tol)):
                                is_lane_indefinite = True
                        is_indefinite = qd.simt.subgroup.any_true_tiled(is_lane_indefinite, LOG2_T) != 0
                        if not is_indefinite:
                            # Every column of block k_blk lies inside the island, k_blk coming before i_blk.
                            for i_blk in range(k_blk + 1, N_BLOCKS):
                                i_blk_lo = i_blk * T
                                i_n = qd.min(T, n - i_blk_lo)
                                i_d_row = func_list_item(
                                    constraint_state.island.dof_id,
                                    dof_base + qd.min(i_blk_lo + tid, n - 1),
                                    dof_base,
                                    dof_range,
                                    i_b,
                                )
                                L_ik = TileCls.zeros(dtype=gs.qd_float)
                                if tid < i_n:
                                    for j in qd.static(range(T)):
                                        k_d_col = func_list_item(
                                            constraint_state.island.dof_id,
                                            dof_base + k_blk_lo + j,
                                            dof_base,
                                            dof_range,
                                            i_b,
                                        )
                                        L_ik.r[j] = constraint_state.nt_H[i_b, i_d_row, k_d_col]
                                for j_blk in range(k_blk):
                                    j_blk_lo = j_blk * T
                                    for i_col in range(T):
                                        j_d = func_list_item(
                                            constraint_state.island.dof_id,
                                            dof_base + j_blk_lo + i_col,
                                            dof_base,
                                            dof_range,
                                            i_b,
                                        )
                                        v_own = gs.qd_float(0.0)
                                        if tid < i_n:
                                            v_own = constraint_state.nt_H[i_b, i_d_row, j_d]
                                        v_diag = constraint_state.nt_H[i_b, k_d_row, j_d]
                                        L_ik -= qd.outer(v_own, v_diag)
                                L_kk.solve_triangular_(L_ik)
                                if tid < i_n:
                                    for j in qd.static(range(T)):
                                        k_d_col = func_list_item(
                                            constraint_state.island.dof_id,
                                            dof_base + k_blk_lo + j,
                                            dof_base,
                                            dof_range,
                                            i_b,
                                        )
                                        constraint_state.nt_H[i_b, i_d_row, k_d_col] = L_ik.r[j]
                if is_indefinite:
                    diag_shift = func_next_cholesky_shift(diag_shift, n, EPS)
                else:
                    is_factored = True
        if write_L and tid == 0:
            constraint_state.island.is_factor_shifted[i_island, i_b] = diag_shift > 0.0
        qd.simt.block.sync()

        # Triangular solve L L^T x = grad -> Mgrad, reading L from nt_H. Mgrad is the working vector (no shared tile,
        # so no dof cap); the T threads stripe each row's dot product and lane 0 writes the solved entry.
        i_d_local = tid
        while i_d_local < n:
            i_d = func_list_item(constraint_state.island.dof_id, dof_base + i_d_local, dof_base, dof_range, i_b)
            constraint_state.Mgrad[i_d, i_b] = constraint_state.grad[i_d, i_b]
            # L factors the scaled block, so the solve wraps with nt_jacobi (see constraint/data.py).
            if qd.static(rigid_config.enable_jacobi_equilibration):
                constraint_state.Mgrad[i_d, i_b] = (
                    constraint_state.grad[i_d, i_b] * constraint_state.nt_jacobi[i_d, i_b]
                )
            i_d_local = i_d_local + T
        qd.simt.block.sync()
        for i_r in range(n):
            i_d = func_list_item(constraint_state.island.dof_id, dof_base + i_r, dof_base, dof_range, i_b)
            dot = gs.qd_float(0.0)
            j_d_local = tid
            while j_d_local < i_r:
                j_d = func_list_item(constraint_state.island.dof_id, dof_base + j_d_local, dof_base, dof_range, i_b)
                dot = dot + constraint_state.nt_H[i_b, i_d, j_d] * constraint_state.Mgrad[j_d, i_b]
                j_d_local = j_d_local + T
            dot = su.qd_block_sum(dot, LOG2_T)
            if tid == 0:
                constraint_state.Mgrad[i_d, i_b] = (constraint_state.Mgrad[i_d, i_b] - dot) / constraint_state.nt_H[
                    i_b, i_d, i_d
                ]
            qd.simt.block.sync()
        for i_rev in range(n):
            i_r = n - 1 - i_rev
            i_d = func_list_item(constraint_state.island.dof_id, dof_base + i_r, dof_base, dof_range, i_b)
            dot = gs.qd_float(0.0)
            j_d_local = i_r + 1 + tid
            while j_d_local < n:
                j_d = func_list_item(constraint_state.island.dof_id, dof_base + j_d_local, dof_base, dof_range, i_b)
                dot = dot + constraint_state.nt_H[i_b, j_d, i_d] * constraint_state.Mgrad[j_d, i_b]
                j_d_local = j_d_local + T
            dot = su.qd_block_sum(dot, LOG2_T)
            if tid == 0:
                constraint_state.Mgrad[i_d, i_b] = (constraint_state.Mgrad[i_d, i_b] - dot) / constraint_state.nt_H[
                    i_b, i_d, i_d
                ]
            qd.simt.block.sync()
        if qd.static(rigid_config.enable_jacobi_equilibration):
            i_d_local = tid
            while i_d_local < n:
                i_d = func_list_item(constraint_state.island.dof_id, dof_base + i_d_local, dof_base, dof_range, i_b)
                constraint_state.Mgrad[i_d, i_b] = (
                    constraint_state.Mgrad[i_d, i_b] * constraint_state.nt_jacobi[i_d, i_b]
                )
                i_d_local = i_d_local + T
            qd.simt.block.sync()


@qd.func
def func_island_hessian_assemble_block(
    i_b: int,
    i_island: int,
    tid: int,
    sh_jac,
    sh_rows,
    sh_weights,
    sh_scan,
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
    first, then active rows are compacted in constraint order within each tile. Each staged Jacobian row is scaled by
    the square root of its weight. An island wider than the cap stages a pair of dof chunks in the two halves of sh_jac.

    Under Jacobi equilibration the block is scaled to unit diagonal afterwards, see nt_jacobi in constraint/data.py.
    """
    n = constraint_state.island.dof_slices.n[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n = constraint_state.nt_H.shape[1]
    dof_lo = constraint_state.island.dof_slices.start[i_island, i_b]
    dof_base = constraint_state.island.dof_range_start[i_island, i_b]
    con_base = constraint_state.island.constraint_slices.start[i_island, i_b]
    con_n = constraint_state.island.constraint_slices.n[i_island, i_b]
    n_tri = n * (n + 1) // 2
    for i_tri_chunk_ in range((n_tri + block_dim - 1) // block_dim):
        i_tri = i_tri_chunk_ * block_dim + tid
        if i_tri < n_tri:
            i_d_local, j_d_local = linear_to_lower_tri(i_tri)
            i_d, j_d = i_d_local, j_d_local
            if qd.static(not rigid_config.is_single_island):
                i_d = func_list_item(constraint_state.island.dof_id, dof_lo + i_d_local, dof_lo, dof_base, i_b)
                j_d = func_list_item(constraint_state.island.dof_id, dof_lo + j_d_local, dof_lo, dof_base, i_b)
            constraint_state.nt_H[i_b, i_d, j_d] = rigid_info.mass_mat[i_d, j_d, i_b]
    is_staged = True
    if qd.static(rigid_config.has_island_above_tile_cap):
        is_staged = n <= qd.static(rigid_config.island_tile_cap_last)
    for i_chunk in range((con_n + row_tile - 1) // row_tile):
        i_lcon_chunk = i_chunk * row_tile
        n_rows = qd.min(row_tile, con_n - i_lcon_chunk)
        qd.simt.block.sync()
        i_c = 0
        is_active = 0
        if tid < n_rows:
            i_c = con_base + i_lcon_chunk + tid
            if qd.static(not rigid_config.is_single_island):
                i_c = constraint_state.island.constraint_id[i_c, i_b]
            is_active = constraint_state.active[i_c, i_b]
        rank, n_active = su.qd_block_scan(is_active)
        if is_active:
            sh_rows[rank - 1] = i_c
            sh_weights[rank - 1] = qd.sqrt(constraint_state.efc_D[i_c, i_b])
        if tid == row_tile - 1:
            sh_scan[0] = n_active
        qd.simt.block.sync()
        n_rows = sh_scan[0]
        if n_rows > 0:
            if is_staged:
                for i_flat_chunk_ in range((n_rows * n + block_dim - 1) // block_dim):
                    i_flat = i_flat_chunk_ * block_dim + tid
                    if i_flat < n_rows * n:
                        i_r = i_flat // n
                        i_d_local = i_flat % n
                        i_c = sh_rows[i_r]
                        i_d = i_d_local
                        if qd.static(not rigid_config.is_single_island):
                            i_d = func_list_item(
                                constraint_state.island.dof_id, dof_lo + i_d_local, dof_lo, dof_base, i_b
                            )
                        weight = sh_weights[i_r]
                        sh_jac[i_r, i_d_local] = constraint_state.jac[i_c, i_d, i_b] * weight
                qd.simt.block.sync()
                for i_tri_chunk_ in range((n_tri + block_dim - 1) // block_dim):
                    i_tri = i_tri_chunk_ * block_dim + tid
                    if i_tri < n_tri:
                        i_d_local, j_d_local = linear_to_lower_tri(i_tri)
                        h = gs.qd_float(0.0)
                        for i_r in range(n_rows):
                            h = h + sh_jac[i_r, i_d_local] * sh_jac[i_r, j_d_local]
                        i_d, j_d = i_d_local, j_d_local
                        if qd.static(not rigid_config.is_single_island):
                            i_d = func_list_item(
                                constraint_state.island.dof_id, dof_lo + i_d_local, dof_lo, dof_base, i_b
                            )
                            j_d = func_list_item(
                                constraint_state.island.dof_id, dof_lo + j_d_local, dof_lo, dof_base, i_b
                            )
                        constraint_state.nt_H[i_b, i_d, j_d] += h
            else:
                # Above the cap the rows are staged by dof chunks of the cap width, a pair of chunks (a, b <= a) filling
                # the two halves of sh_jac, and the lanes accumulate the entries of that pair's block of the lower
                # triangle, so a Jacobian entry is read from global memory once per chunk pair per row tile.
                CAP = qd.static(rigid_config.island_tile_cap_last)
                n_chunks = (n + CAP - 1) // CAP
                for a in range(n_chunks):
                    a_lo = a * CAP
                    a_n = qd.min(CAP, n - a_lo)
                    for b in range(a + 1):
                        b_lo = b * CAP
                        b_n = qd.min(CAP, n - b_lo)
                        qd.simt.block.sync()
                        for i_flat_chunk_ in range((n_rows * (a_n + b_n) + block_dim - 1) // block_dim):
                            i_flat = i_flat_chunk_ * block_dim + tid
                            if i_flat < n_rows * (a_n + b_n):
                                i_r = i_flat // (a_n + b_n)
                                i_sh = i_flat - i_r * (a_n + b_n)
                                i_d_local = a_lo + i_sh
                                i_col = i_sh
                                if i_sh >= a_n:
                                    i_d_local = b_lo + i_sh - a_n
                                    i_col = CAP + i_sh - a_n
                                i_c = sh_rows[i_r]
                                i_d = i_d_local
                                if qd.static(not rigid_config.is_single_island):
                                    i_d = func_list_item(
                                        constraint_state.island.dof_id, dof_lo + i_d_local, dof_lo, dof_base, i_b
                                    )
                                weight = sh_weights[i_r]
                                sh_jac[i_r, i_col] = constraint_state.jac[i_c, i_d, i_b] * weight
                        qd.simt.block.sync()
                        # The lower triangle of the diagonal pair, the whole rectangle of an off-diagonal one.
                        n_entries = a_n * b_n
                        if a == b:
                            n_entries = a_n * (a_n + 1) // 2
                        for i_e_chunk_ in range((n_entries + block_dim - 1) // block_dim):
                            i_e = i_e_chunk_ * block_dim + tid
                            if i_e < n_entries:
                                i_local = i_e // b_n
                                j_local = i_e - i_local * b_n
                                if a == b:
                                    i_local, j_local = linear_to_lower_tri(i_e)
                                h = gs.qd_float(0.0)
                                for i_r in range(n_rows):
                                    h = h + sh_jac[i_r, i_local] * sh_jac[i_r, CAP + j_local]
                                i_d, j_d = a_lo + i_local, b_lo + j_local
                                if qd.static(not rigid_config.is_single_island):
                                    i_d = func_list_item(
                                        constraint_state.island.dof_id, dof_lo + a_lo + i_local, dof_lo, dof_base, i_b
                                    )
                                    j_d = func_list_item(
                                        constraint_state.island.dof_id, dof_lo + b_lo + j_local, dof_lo, dof_base, i_b
                                    )
                                # Atomic add of a single lane per entry, see func_island_hessian_patch_block
                                constraint_state.nt_H[i_b, i_d, j_d] += h
    if qd.static(rigid_config.enable_jacobi_equilibration):
        qd.simt.block.sync()
        for i_d_local_chunk_ in range((n + block_dim - 1) // block_dim):
            i_d_local = i_d_local_chunk_ * block_dim + tid
            if i_d_local < n:
                i_d = func_list_item(constraint_state.island.dof_id, dof_lo + i_d_local, dof_lo, dof_base, i_b)
                hess_diag = constraint_state.nt_H[i_b, i_d, i_d]
                s = gs.qd_float(1.0)
                if hess_diag > 0.0:
                    s = 1.0 / qd.sqrt(hess_diag)
                constraint_state.nt_jacobi[i_d, i_b] = s
        qd.simt.block.sync()
        for i_tri_chunk_ in range((n_tri + block_dim - 1) // block_dim):
            i_tri = i_tri_chunk_ * block_dim + tid
            if i_tri < n_tri:
                i_d_local, j_d_local = linear_to_lower_tri(i_tri)
                i_d, j_d = i_d_local, j_d_local
                if qd.static(not rigid_config.is_single_island):
                    i_d = func_list_item(constraint_state.island.dof_id, dof_lo + i_d_local, dof_lo, dof_base, i_b)
                    j_d = func_list_item(constraint_state.island.dof_id, dof_lo + j_d_local, dof_lo, dof_base, i_b)
                constraint_state.nt_H[i_b, i_d, j_d] = (
                    constraint_state.nt_H[i_b, i_d, j_d]
                    * constraint_state.nt_jacobi[i_d, i_b]
                    * constraint_state.nt_jacobi[j_d, i_b]
                )


@qd.func
def func_island_hessian_patch_block(
    i_b: int,
    i_island: int,
    tid: int,
    sh_jac,
    sh_rows,
    sh_weights,
    sh_scan,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    block_dim: qd.template(),
    row_tile: qd.template(),
):
    """Patch the maintained Hessian block of island i_island with its flipped rows, by the block_dim lanes of a block.

    The J^T D J of a row whose active state flipped since the previous iteration is added where the row turned active
    and subtracted where it turned inactive. The flipped rows are listed first, in constraint order, in the island's own
    slice of incr_changed_idx: the lanes stride over the island's rows in chunks, each chunk ranked by a prefix sum over
    the flip flags, per subgroup then across the subgroups through sh_scan (one slot per subgroup). The list is then
    taken row_tile rows at a time: the rows are staged dense over the island's dofs in sh_jac and their D, signed by
    their flip, in sh_weights, once for every lower-triangle entry, and every lane accumulates the deltas of one entry
    over the rows of the tile and adds the sum once. The deltas ride the scale the block was assembled with under Jacobi
    equilibration, see nt_jacobi in constraint/data.py.
    """
    _K = qd.static(32)
    N_SUBGROUPS = qd.static(block_dim // _K)
    con_base = constraint_state.island.constraint_slices.start[i_island, i_b]
    con_n = constraint_state.island.constraint_slices.n[i_island, i_b]
    n_changed = 0
    for i_chunk_ in range((con_n + block_dim - 1) // block_dim):
        i_lcon = i_chunk_ * block_dim + tid
        i_c = -1
        is_flipped = 0
        if i_lcon < con_n:
            i_c = constraint_state.island.constraint_id[con_base + i_lcon, i_b]
            if constraint_state.active[i_c, i_b] ^ constraint_state.prev_active[i_c, i_b]:
                is_flipped = 1
        rank_incl, _n_flipped = su.qd_block_scan(is_flipped)
        if tid % _K == _K - 1:
            sh_scan[tid // _K] = rank_incl
        qd.simt.block.sync()
        rank = n_changed + rank_incl - 1
        n_chunk = 0
        for i_sub in qd.static(range(N_SUBGROUPS)):
            if i_sub < tid // _K:
                rank = rank + sh_scan[i_sub]
            n_chunk = n_chunk + sh_scan[i_sub]
        if is_flipped == 1:
            constraint_state.incr_changed_idx[con_base + rank, i_b] = i_c
        n_changed = n_changed + n_chunk
        qd.simt.block.sync()
    if n_changed > 0:
        n = constraint_state.island.dof_slices.n[i_island, i_b]
        dof_lo = constraint_state.island.dof_slices.start[i_island, i_b]
        dof_base = constraint_state.island.dof_range_start[i_island, i_b]
        # One entry per lane, its delta summed over the rows of a tile and added once: a row-by-row accumulation into
        # nt_H would round each entry differently. The dofs are read through the island's list, by offset where they
        # are one run (see func_list_item).
        n_tri = n * (n + 1) // 2
        for i_tile_ in range((n_changed + row_tile - 1) // row_tile):
            n_rows = qd.min(row_tile, n_changed - i_tile_ * row_tile)
            qd.simt.block.sync()
            if tid < n_rows:
                i_c = constraint_state.incr_changed_idx[con_base + i_tile_ * row_tile + tid, i_b]
                sh_rows[tid] = i_c
                weight = constraint_state.efc_D[i_c, i_b]
                if not constraint_state.active[i_c, i_b]:
                    weight = -weight
                sh_weights[tid] = weight
            qd.simt.block.sync()
            for i_flat_chunk_ in range((n_rows * n + block_dim - 1) // block_dim):
                i_flat = i_flat_chunk_ * block_dim + tid
                if i_flat < n_rows * n:
                    i_r = i_flat // n
                    i_d_local = i_flat % n
                    i_c = sh_rows[i_r]
                    i_d = func_list_item(constraint_state.island.dof_id, dof_lo + i_d_local, dof_lo, dof_base, i_b)
                    sh_jac[i_r, i_d_local] = constraint_state.jac[i_c, i_d, i_b]
            qd.simt.block.sync()
            for i_tri_chunk_ in range((n_tri + block_dim - 1) // block_dim):
                i_tri = i_tri_chunk_ * block_dim + tid
                if i_tri < n_tri:
                    i_d_local, j_d_local = linear_to_lower_tri(i_tri)
                    i_d = func_list_item(constraint_state.island.dof_id, dof_lo + i_d_local, dof_lo, dof_base, i_b)
                    j_d = func_list_item(constraint_state.island.dof_id, dof_lo + j_d_local, dof_lo, dof_base, i_b)
                    delta = gs.qd_float(0.0)
                    for i_r in range(n_rows):
                        delta = delta + sh_weights[i_r] * sh_jac[i_r, i_d_local] * sh_jac[i_r, j_d_local]
                    if qd.static(rigid_config.enable_jacobi_equilibration):
                        delta = delta * constraint_state.nt_jacobi[i_d, i_b] * constraint_state.nt_jacobi[j_d, i_b]
                    # One lane owns the entry, so the atomic add that += compiles to returns the bits of a plain update,
                    # the lane issuing it without waiting on the read of the entry.
                    constraint_state.nt_H[i_b, i_d, j_d] += delta


@qd.func
def func_island_hessian_assemble_all(
    constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template(), patch: qd.template() = False
):
    """Assemble the Hessian block of every island of the work-list into nt_H ahead of the tiled factor.

    One block of BLOCK_DIM lanes per slot of the work-list the factor reads (func_island_hessian_assemble_block); the
    slot count is the static bound on the island count, so the launch shape is fixed for CUDA-graph capture and a block
    whose slot is past its class's current list exits at once.

    Under patch the blocks are maintained instead: each one is patched with the rows of the island whose active state
    flipped since the previous iteration (func_island_hessian_patch_block), a patch costing one pass per flipped row
    where the assembly costs one per row. An island above the last tile cap factors in place (see
    func_island_assemble_factor_solve_tiled), so its block is assembled anew.
    """
    N_CLASSES = qd.static(len(island_tile_caps(rigid_config.island_tile_cap_first, rigid_config.island_tile_cap_last)))
    LAST_CAP = qd.static(rigid_config.island_tile_cap_last)
    BLOCK_DIM = qd.static(128)
    ROW_TILE = qd.static(32)
    # A single-island scene launches one block per env, for its island 0 (see func_island_tiled_factor_solve_all). The
    # tensor is picked at compile time, a kernel-scope variable assigned twice costing a serial launch.
    n_slots = (
        constraint_state.n_constraints
        if qd.static(rigid_config.is_single_island)
        else constraint_state.island.factor_worklist_i_b
    ).shape[0]
    qd.loop_config(name="island_hessian_assemble", block_dim=BLOCK_DIM)
    for i_flat in range(n_slots * BLOCK_DIM):
        i_work = i_flat // BLOCK_DIM
        tid = i_flat % BLOCK_DIM
        sh_scan = qd.simt.block.SharedArray((BLOCK_DIM // 32,), gs.qd_int)
        sh_rows = qd.simt.block.SharedArray((ROW_TILE,), gs.qd_int)
        sh_weights = qd.simt.block.SharedArray((ROW_TILE,), gs.qd_float)
        # An island above the last cap stages its rows a chunk pair at a time (see func_island_hessian_assemble_block)
        sh_jac = qd.simt.block.SharedArray(
            (ROW_TILE, qd.static(2 * LAST_CAP if rigid_config.has_island_above_tile_cap else LAST_CAP)), gs.qd_float
        )
        i_b = i_work
        i_island = 0
        is_listed = True
        if qd.static(not rigid_config.is_single_island):
            region = n_slots // N_CLASSES
            i_class = i_work // region
            is_listed = i_work - i_class * region < constraint_state.island.factor_worklist_size[i_class]
            if is_listed:
                i_b = constraint_state.island.factor_worklist_i_b[i_work]
                i_island = constraint_state.island.factor_worklist_i_island[i_work]
        if is_listed:
            if constraint_state.n_constraints[i_b] > 0 and constraint_state.improved[i_b]:
                if constraint_state.island.improved[i_island, i_b]:
                    if qd.static(patch and rigid_config.has_island_above_tile_cap):
                        n = constraint_state.island.dof_slices.n[i_island, i_b]
                        if n <= LAST_CAP:
                            func_island_hessian_patch_block(
                                i_b,
                                i_island,
                                tid,
                                sh_jac,
                                sh_rows,
                                sh_weights,
                                sh_scan,
                                constraint_state,
                                rigid_config,
                                BLOCK_DIM,
                                ROW_TILE,
                            )
                        else:
                            func_island_hessian_assemble_block(
                                i_b,
                                i_island,
                                tid,
                                sh_jac,
                                sh_rows,
                                sh_weights,
                                sh_scan,
                                constraint_state,
                                rigid_info,
                                rigid_config,
                                BLOCK_DIM,
                                ROW_TILE,
                            )
                    elif qd.static(patch):
                        func_island_hessian_patch_block(
                            i_b,
                            i_island,
                            tid,
                            sh_jac,
                            sh_rows,
                            sh_weights,
                            sh_scan,
                            constraint_state,
                            rigid_config,
                            BLOCK_DIM,
                            ROW_TILE,
                        )
                    else:
                        func_island_hessian_assemble_block(
                            i_b,
                            i_island,
                            tid,
                            sh_jac,
                            sh_rows,
                            sh_weights,
                            sh_scan,
                            constraint_state,
                            rigid_info,
                            rigid_config,
                            BLOCK_DIM,
                            ROW_TILE,
                        )


@qd.func
def func_island_tiled_factor_solve_all(
    constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template(), write_L: bool
):
    """Barrier-free per-island factor + solve over the compact (env, island) work-list, one launch per island size
    class (see island_tile_caps).

    Drives func_island_assemble_factor_solve_tiled over the Hessian blocks held in nt_H. grad must already hold
    M*acc - force - qfrc (the no-solve gradient). write_L persists L into nt_H for a caller that reads the factor back
    (the monolith seed); the graph re-factors so it leaves it False.

    Every launch is a grid of one block of the class's tile size per slot of the class's work-list region, the static
    bound on its island count, so CUDA-graph capture sees a fixed launch and the hardware scheduler spreads the islands
    over the streaming multiprocessors; a block whose slot is past the list the partition build materialized exits at
    once. Each launch reserves the shared tile of its own class and sweeps the islands of that class alone, so the
    reservation of a launch follows the islands it factors instead of the largest island that could ever form. All T
    lanes of a block read the same work item, so n_constraints/improved and the hibernation and contiguity branches are
    uniform and the per-island block.sync is well-formed."""
    TILE_CAPS = qd.static(island_tile_caps(rigid_config.island_tile_cap_first, rigid_config.island_tile_cap_last))
    N_CLASSES = qd.static(len(TILE_CAPS))
    # A single-island scene launches the last class alone, one block per env for its island 0, and skips the
    # work-list: the last cap is the env's dof count rounded up to the tile, or the shared-memory bound below it, and
    # the lower caps are its halvings, so the env's island is a last-class island. Every other scene launches every
    # class over its work-list region.
    # The tensor is picked at compile time and the list size read by the lanes, see func_island_hessian_assemble_all
    region = (
        constraint_state.n_constraints
        if qd.static(rigid_config.is_single_island)
        else constraint_state.island.factor_worklist_i_b
    ).shape[0] // qd.static(1 if rigid_config.is_single_island else N_CLASSES)
    for i_class in qd.static(range(N_CLASSES)):
        if qd.static(not rigid_config.is_single_island or i_class == N_CLASSES - 1):
            MAX_DOFS = qd.static(TILE_CAPS[i_class])
            IS_LAST_CLASS = qd.static(i_class == N_CLASSES - 1)
            T = qd.static(cholesky_tile_size_for(MAX_DOFS))
            qd.loop_config(name="island_tiled_factor_solve", block_dim=T)
            for i_flat in range(region * T):
                i_work = i_flat // T
                tid = i_flat % T
                sh_L = qd.simt.block.SharedArray(qd.static(cholesky_packed_tile_shape(MAX_DOFS)), gs.qd_float)
                is_listed = True
                if qd.static(not rigid_config.is_single_island):
                    is_listed = i_work < constraint_state.island.factor_worklist_size[i_class]
                if is_listed:
                    i_b = i_work
                    i_island = 0
                    if qd.static(not rigid_config.is_single_island):
                        i_b = constraint_state.island.factor_worklist_i_b[i_class * region + i_work]
                        i_island = constraint_state.island.factor_worklist_i_island[i_class * region + i_work]
                    if constraint_state.n_constraints[i_b] > 0 and constraint_state.improved[i_b]:
                        # An island converged in the iterations keeps its factor and solve; a hibernated one is off the
                        # lists (see func_append_factor_worklist)
                        if constraint_state.island.improved[i_island, i_b]:
                            func_island_assemble_factor_solve_tiled(
                                i_b,
                                i_island,
                                tid,
                                sh_L,
                                constraint_state,
                                rigid_info,
                                rigid_config,
                                qd.simt.Tile32x32 if qd.static(T == 32) else qd.simt.Tile16x16,
                                T,
                                MAX_DOFS,
                                IS_LAST_CLASS,
                                write_L,
                            )


@qd.func
def func_cholesky_factor_direct_batch(
    i_b: int,
    i_island: int,
    diag_shift: float,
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

    n = constraint_state.island.dof_slices.n[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n = constraint_state.nt_H.shape[1]
    dof_base = constraint_state.island.dof_slices.start[i_island, i_b]
    # Factor the island's block in place at its global DOF rows/cols (dof_id is ascending, so all accesses below
    # stay in the lower triangle). The factorization is confined to each row's skyline envelope
    # (dof_env_start_local): a row's columns below its envelope start are structurally zero and fill-in stays
    # within the envelope, so a large island factors as a band instead of densely.
    is_indefinite = False
    for i_d in range(n):
        if not is_indefinite:
            i_dg = i_d
            if qd.static(not rigid_config.is_single_island or rigid_config.sparse_solve):
                i_dg = constraint_state.island.dof_id[dof_base + i_d, i_b]
            i_start = constraint_state.island.dof_env_start_local[dof_base + i_d, i_b]
            hess_diag = constraint_state.nt_H[i_b, i_dg, i_dg] * (1.0 + diag_shift)
            tmp = hess_diag
            for j_d in range(i_start, i_d):
                j_dg = j_d
                if qd.static(not rigid_config.is_single_island or rigid_config.sparse_solve):
                    j_dg = constraint_state.island.dof_id[dof_base + j_d, i_b]
                tmp = tmp - constraint_state.nt_H[i_b, i_dg, j_dg] ** 2
            # Abort without flooring when a pivot cancels below EPS * max(H_ii, EPS); the caller retries with a shift.
            # Writing 0.0 on the failed diagonal matches GPU's cholesky_(0.0) if all retries ever fail on corrupt input.
            pivot_tol = EPS * qd.max(hess_diag, EPS)
            if not (tmp > pivot_tol):
                is_indefinite = True
                constraint_state.nt_H[i_b, i_dg, i_dg] = gs.qd_float(0.0)
            if not is_indefinite:
                diag_val = qd.sqrt(tmp)
                constraint_state.nt_H[i_b, i_dg, i_dg] = diag_val
                inv = 1.0 / diag_val
                # Only rows whose envelope reaches column i_d can be nonzero there
                j_d_end = n
                if qd.static(rigid_config.sparse_solve):
                    j_d_end = constraint_state.island.dof_env_col_end[dof_base + i_d, i_b] + 1
                for j_d in range(i_d + 1, j_d_end):
                    j_start = constraint_state.island.dof_env_start_local[dof_base + j_d, i_b]
                    if j_start <= i_d:
                        j_dg = j_d
                        if qd.static(not rigid_config.is_single_island or rigid_config.sparse_solve):
                            j_dg = constraint_state.island.dof_id[dof_base + j_d, i_b]
                        dot = gs.qd_float(0.0)
                        for k_d in range(qd.max(i_start, j_start), i_d):
                            k_dg = k_d
                            if qd.static(not rigid_config.is_single_island or rigid_config.sparse_solve):
                                k_dg = constraint_state.island.dof_id[dof_base + k_d, i_b]
                            dot = dot + (
                                constraint_state.nt_H[i_b, j_dg, k_dg] * constraint_state.nt_H[i_b, i_dg, k_dg]
                            )
                        constraint_state.nt_H[i_b, j_dg, i_dg] = (constraint_state.nt_H[i_b, j_dg, i_dg] - dot) * inv
    return is_indefinite


@qd.func
def func_hessian_and_cholesky_factor_direct_island(
    i_b: int,
    i_island: int,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    reuse_cone_free: qd.template() = False,
    is_hessian_assembled: qd.template() = False,
):
    """Assemble and factor one island's Hessian block, retrying with a growing relative diagonal shift on pivot
    cancellation (see func_island_assemble_factor_solve_tiled)."""
    EPS = rigid_info.EPS[None]
    MAX_RETRIES = qd.static(12)
    n = constraint_state.island.dof_slices.n[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        n = constraint_state.nt_H.shape[1]

    diag_shift = gs.qd_float(0.0)
    is_factored = False
    for i_retry in range(MAX_RETRIES):
        if not is_factored:
            is_assemble_needed = True
            if qd.static(is_hessian_assembled):
                is_assemble_needed = i_retry > 0
            if is_assemble_needed:
                if qd.static(reuse_cone_free):
                    func_copy_cone_free_hessian_island(i_b, i_island, constraint_state, save=False)
                    func_add_cone_hessian_block_island(
                        i_b,
                        i_island,
                        constraint_state,
                        rigid_config,
                        scale_by_jacobi=rigid_config.enable_jacobi_equilibration,
                    )
                else:
                    func_hessian_direct_batch(i_b, i_island, constraint_state, rigid_info, rigid_config)
            is_indefinite = func_cholesky_factor_direct_batch(
                i_b, i_island, diag_shift, constraint_state, rigid_info, rigid_config
            )
            if not is_indefinite:
                is_factored = True
            else:
                diag_shift = func_next_cholesky_shift(diag_shift, n, EPS)
    constraint_state.island.is_factor_shifted[i_island, i_b] = diag_shift > 0.0


@qd.func
def func_hessian_and_cholesky_factor_direct_batch(
    i_b: int,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    compute_envelope: qd.template() = False,
):
    # Combined Hessian build + Cholesky factor of every island of one env. compute_envelope sets each island's
    # structural skyline envelope first (callers do this once per step, then leave it False). An island standing
    # still (asleep, or converged in the iterations) keeps its factor.
    for i_island in range(constraint_state.island.n_islands[i_b]):
        if constraint_state.island.improved[i_island, i_b]:
            if qd.static(compute_envelope):
                func_compute_island_envelope(i_b, i_island, constraint_state, rigid_info, rigid_config)
            func_hessian_and_cholesky_factor_direct_island(i_b, i_island, constraint_state, rigid_info, rigid_config)


@qd.func
def func_hessian_and_cholesky_factor_direct(
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    compute_envelope: qd.template() = False,
):
    """Assemble and factor the Hessian block of every island still iterating, over the flat (env, island) grid.

    compute_envelope computes each island's structural skyline envelope before factoring; it is structural, so callers
    set it once per step (func_solve_init) and leave it False for the per-iteration re-factorizations.
    """
    _B = constraint_state.jac.shape[2]

    # The block-diagonal Hessian factors per island; spread the islands across the (env, island) grid so they run
    # concurrently rather than serially within each env. max_islands bounds the per-env island count (at most one
    # island per tree); the guard skips the unused tail.
    max_islands = constraint_state.island.dof_slices.start.shape[0]
    qd.loop_config(
        name="hess_cholesky_factor_direct_island",
        serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL),
        block_dim=32,
    )
    for i_b, i_island in qd.ndrange(_B, max_islands):
        if i_island < constraint_state.island.n_islands[i_b]:
            if constraint_state.island.improved[i_island, i_b]:
                if qd.static(compute_envelope):
                    func_compute_island_envelope(i_b, i_island, constraint_state, rigid_info, rigid_config)
                func_hessian_and_cholesky_factor_direct_island(
                    i_b, i_island, constraint_state, rigid_info, rigid_config
                )


@qd.func
def func_build_changed_constraint_list(i_b: int, constraint_state: ConstraintState):
    """Build a compact list of constraint indices whose active state changed.

    This reduces GPU thread divergence in the subsequent incremental Cholesky update by ensuring threads iterate
    only over constraints that need processing, rather than branching over all constraints.
    """
    n_changed = 0
    for i_c in range(constraint_state.n_constraints[i_b]):
        if constraint_state.active[i_c, i_b] ^ constraint_state.prev_active[i_c, i_b]:
            constraint_state.incr_changed_idx[n_changed, i_b] = i_c
            n_changed += 1
    constraint_state.incr_n_changed[i_b] = n_changed


@qd.func
def func_apply_rank1_dense_block(
    i_b: int, i_d_start: int, n: int, sign: float, constraint_state: ConstraintState, rigid_info: RigidInfo
) -> bool:
    """Apply one rank-1 update (sign +1) or downdate (sign -1) to the dense factor L of the dof block
    [i_d_start, i_d_start + n) in nt_H, every dof of an env holding one island.

    The working vector is pre-staged over the block's dofs in nt_vec at their global rows. Returns True on a
    non-positive downdate pivot. Shared by the active-set flip update (working vector jac * sqrt(D)) and the coupled
    cone update (block factor of the block staged one column at a time), so both maintain the dense factor through one
    code path.
    """
    EPS = rigid_info.EPS[None]
    is_degenerated = False
    for i_d_local in range(n):
        i_d = i_d_start + i_d_local
        # Both thresholds are relative to the pivot they act on, whose units the working vector shares, so an update
        # counts as reaching a pivot, and a downdate as cancelling it, by the same fraction at any scene scale.
        Lkk = constraint_state.nt_H[i_b, i_d, i_d]
        if qd.abs(constraint_state.nt_vec[i_d, i_b]) > EPS * Lkk:
            tmp = Lkk**2 + sign * constraint_state.nt_vec[i_d, i_b] ** 2
            if tmp < EPS * Lkk**2:
                is_degenerated = True
                break
            r = qd.sqrt(tmp)
            c = r / Lkk
            cinv = 1 / c
            s = constraint_state.nt_vec[i_d, i_b] / Lkk
            constraint_state.nt_H[i_b, i_d, i_d] = r
            for j_d in range(i_d + 1, i_d_start + n):
                constraint_state.nt_H[i_b, j_d, i_d] = (
                    constraint_state.nt_H[i_b, j_d, i_d] + s * constraint_state.nt_vec[j_d, i_b] * sign
                ) * cinv

            for j_d in range(i_d + 1, i_d_start + n):
                constraint_state.nt_vec[j_d, i_b] = (
                    constraint_state.nt_vec[j_d, i_b] * c - s * constraint_state.nt_H[i_b, j_d, i_d]
                )

    return is_degenerated


@qd.func
def func_rank1_flip_dense_block(
    i_b: int,
    i_c: int,
    i_d_start: int,
    n: int,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
) -> bool:
    """Fold the active-set flip of constraint row i_c into the dense factor of the dof block [i_d_start, i_d_start + n):
    the row's jac * sqrt(D) over the block's dofs, in scaled coordinates under Jacobi equilibration (see nt_jacobi in
    constraint/data.py), applied as a rank-1 update where the row turned active and a downdate where it turned inactive.

    Returns True on a non-positive downdate pivot.
    """
    sign = 1.0 if constraint_state.active[i_c, i_b] else -1.0
    efc_D_sqrt = qd.sqrt(constraint_state.efc_D[i_c, i_b])
    for i_d_local in range(n):
        i_d = i_d_start + i_d_local
        v = constraint_state.jac[i_c, i_d, i_b] * efc_D_sqrt
        if qd.static(rigid_config.enable_jacobi_equilibration):
            v = v * constraint_state.nt_jacobi[i_d, i_b]
        constraint_state.nt_vec[i_d, i_b] = v
    return func_apply_rank1_dense_block(i_b, i_d_start, n, sign, constraint_state, rigid_info)


@qd.func
def func_hessian_and_cholesky_factor_incremental_dense_batch(
    i_b: int, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
) -> bool:
    n_dofs = constraint_state.nt_H.shape[1]
    is_degenerated = False
    for i_changed in range(constraint_state.incr_n_changed[i_b]):
        i_c = constraint_state.incr_changed_idx[i_changed, i_b]
        if func_rank1_flip_dense_block(i_b, i_c, 0, n_dofs, constraint_state, rigid_info, rigid_config):
            is_degenerated = True
    return is_degenerated


@qd.func
def func_apply_staged_rank_updates_island(
    i_b: int,
    i_island: int,
    i_d_local_start: int,
    n_u: int,
    signs,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
) -> bool:
    """Apply n_u staged rank-1 updates/downdates to the island's Cholesky block of L, in place in nt_H, fused into a
    single column sweep.

    The caller stages each update's working vector into nt_vec (slot-minor [i_d * hessian_rank_update_batch + i_u]) and
    its sign (+1 update, -1 downdate) into signs, with i_d_local_start the smallest island-local support row across the
    staged vectors. This sweep is agnostic to the source: batched per-constraint J^T D J rows (one rank-1 each) or a
    contact's coupled second-order-cone block (staged as its block factor's columns). A rank-1 rotation at column
    i_d_local only reads state produced by earlier updates at that column and by its own rotations at earlier columns,
    so interleaving the n_u updates per column is bit-identical to running them sequentially while visiting each L
    column once.

    Returns whether any downdate went indefinite, in which case the caller refactors the island directly (discarding the
    partially updated L).
    """
    EPS = rigid_info.EPS[None]
    dof_base = constraint_state.island.dof_slices.start[i_island, i_b]
    n = constraint_state.island.dof_slices.n[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n = constraint_state.nt_H.shape[1]

    is_degenerated = False
    for i_d_local in range(i_d_local_start, n):
        i_dg = constraint_state.island.dof_id[dof_base + i_d_local, i_b]
        slot_base = i_dg * rigid_config.hessian_rank_update_batch
        # Diagonal phase: chain each update's rotation parameters through Lkk, in batch order (the same value each
        # update would read had the previous ones fully completed - column-local state only).
        cs = qd.Vector.zero(gs.qd_float, rigid_config.hessian_rank_update_batch)
        ss = qd.Vector.zero(gs.qd_float, rigid_config.hessian_rank_update_batch)
        cinvs = qd.Vector.zero(gs.qd_float, rigid_config.hessian_rank_update_batch)
        is_rotated = qd.Vector.zero(gs.qd_int, rigid_config.hessian_rank_update_batch)
        is_any_rotated = False
        Lkk = constraint_state.nt_H[i_b, i_dg, i_dg]
        for i_u in qd.static(range(rigid_config.hessian_rank_update_batch)):
            if i_u < n_u and not is_degenerated:
                vk = constraint_state.nt_vec[slot_base + i_u, i_b]
                if qd.abs(vk) > EPS * Lkk:
                    tmp = Lkk**2 + signs[i_u] * vk**2
                    if tmp < EPS * Lkk**2:
                        is_degenerated = True
                    else:
                        r = qd.sqrt(tmp)
                        cinvs[i_u] = Lkk / r
                        cs[i_u] = r / Lkk
                        ss[i_u] = vk / Lkk
                        is_rotated[i_u] = 1
                        is_any_rotated = True
                        Lkk = r
        if is_degenerated:
            break
        constraint_state.nt_H[i_b, i_dg, i_dg] = Lkk
        # Row phase: apply the n_u rotations to each coupled row, chaining L through the batch. Only rows whose
        # envelope reaches column i_d_local can couple; col_end bounds them so a banded island sweeps its
        # bandwidth instead of every row below i_d_local. A column that no update rotates leaves its rows as they are.
        if is_any_rotated:
            j_d_local_end = n
            if qd.static(rigid_config.sparse_solve):
                j_d_local_end = constraint_state.island.dof_env_col_end[dof_base + i_d_local, i_b] + 1
            for j_d_local in range(i_d_local + 1, j_d_local_end):
                is_coupled = True
                if qd.static(rigid_config.sparse_solve):
                    is_coupled = constraint_state.island.dof_env_start_local[dof_base + j_d_local, i_b] <= i_d_local
                if is_coupled:
                    j_dg = constraint_state.island.dof_id[dof_base + j_d_local, i_b]
                    j_slot_base = j_dg * rigid_config.hessian_rank_update_batch
                    Lj = constraint_state.nt_H[i_b, j_dg, i_dg]
                    for i_u in qd.static(range(rigid_config.hessian_rank_update_batch)):
                        if is_rotated[i_u] == 1:
                            vj = constraint_state.nt_vec[j_slot_base + i_u, i_b]
                            Lj = (Lj + signs[i_u] * ss[i_u] * vj) * cinvs[i_u]
                            constraint_state.nt_vec[j_slot_base + i_u, i_b] = cs[i_u] * vj - ss[i_u] * Lj
                    constraint_state.nt_H[i_b, j_dg, i_dg] = Lj
        for i_u in qd.static(range(rigid_config.hessian_rank_update_batch)):
            if is_rotated[i_u] == 1:
                constraint_state.nt_vec[slot_base + i_u, i_b] = gs.qd_float(0.0)
    return is_degenerated


@qd.func
def func_rank_batch_update_island(
    i_b: int,
    i_island: int,
    n_u: int,
    batch_ic,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
) -> bool:
    """Stage n_u flipped constraints as per-constraint rank-1 J^T D J updates and apply them to the island's L.

    Each update's sign follows the constraint's active state (+1 turned active, -1 turned inactive), applied through
    func_apply_staged_rank_updates_island. nt_vec holds one working vector per batch slot (slot-minor
    [i_d * hessian_rank_update_batch + i_u]); the caller zeroes the island's entries once per attempt.
    """
    n = constraint_state.island.dof_slices.n[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n = constraint_state.nt_H.shape[1]
    signs = qd.Vector.zero(gs.qd_float, rigid_config.hessian_rank_update_batch)
    # Rows before the batch's first support DOF hold an exact zero in every working vector, so the sweep starts there.
    i_d_local_start = n
    for i_u in qd.static(range(rigid_config.hessian_rank_update_batch)):
        if i_u < n_u:
            i_c = batch_ic[i_u]
            signs[i_u] = 1.0 if constraint_state.active[i_c, i_b] else -1.0
            efc_D_sqrt = qd.sqrt(constraint_state.efc_D[i_c, i_b])
            for i_d_ in range(constraint_state.jac_n_dofs[i_c, i_b]):
                i_d = constraint_state.jac_dofs_idx[i_c, i_d_, i_b]
                slot_base = i_d * rigid_config.hessian_rank_update_batch
                v_stage = constraint_state.jac[i_c, i_d, i_b] * efc_D_sqrt
                # Scaled coordinates, matching the maintained L; see nt_jacobi in constraint/data.py.
                if qd.static(rigid_config.enable_jacobi_equilibration):
                    v_stage = v_stage * constraint_state.nt_jacobi[i_d, i_b]
                constraint_state.nt_vec[slot_base + i_u, i_b] = v_stage
                i_d_local_support = constraint_state.island.dof_local_pos[i_d, i_b]
                if i_d_local_support < i_d_local_start:
                    i_d_local_start = i_d_local_support
    return func_apply_staged_rank_updates_island(
        i_b, i_island, i_d_local_start, n_u, signs, constraint_state, rigid_info, rigid_config
    )


@qd.func
def func_factor_island_incremental_batch(
    i_b: int, i_island: int, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
) -> bool:
    """Fold the active-set flips of island i_island into its Cholesky factor by fused rank-1 updates.

    The flipped rows are gathered into batches of hessian_rank_update_batch, each applied as one column sweep over the
    island's dof list (see func_rank_batch_update_island), whatever global dofs the island holds. Returns True on a
    degenerate downdate, the caller then refactoring the island directly.
    """
    c_start = constraint_state.island.constraint_slices.start[i_island, i_b]
    c_n = constraint_state.island.constraint_slices.n[i_island, i_b]
    dof_base = constraint_state.island.dof_slices.start[i_island, i_b]
    n_isl_dofs = constraint_state.island.dof_slices.n[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n_isl_dofs = constraint_state.nt_H.shape[1]
    for i_d_local in range(n_isl_dofs):
        slot_base = constraint_state.island.dof_id[dof_base + i_d_local, i_b] * rigid_config.hessian_rank_update_batch
        for i_u in qd.static(range(rigid_config.hessian_rank_update_batch)):
            constraint_state.nt_vec[slot_base + i_u, i_b] = gs.qd_float(0.0)
    is_degenerated = False
    batch_ic = qd.Vector.zero(gs.qd_int, rigid_config.hessian_rank_update_batch)
    n_u = 0
    for i_lcon in range(c_n):
        i_c = constraint_state.island.constraint_id[c_start + i_lcon, i_b]
        if constraint_state.active[i_c, i_b] ^ constraint_state.prev_active[i_c, i_b]:
            batch_ic[n_u] = i_c
            n_u = n_u + 1
            if n_u == rigid_config.hessian_rank_update_batch:
                if func_rank_batch_update_island(
                    i_b, i_island, n_u, batch_ic, constraint_state, rigid_info, rigid_config
                ):
                    is_degenerated = True
                    break
                n_u = 0
    if not is_degenerated and n_u > 0:
        if func_rank_batch_update_island(i_b, i_island, n_u, batch_ic, constraint_state, rigid_info, rigid_config):
            is_degenerated = True
    return is_degenerated


@qd.func
def func_cone_rank_update_island(
    i_b: int, i_island: int, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
) -> bool:
    """Maintain this island's coupled elliptic-cone contribution in the Cholesky factor L incrementally.

    A middle-zone contact contributes J_c^T H_c J_c, which varies with the residual each iteration, so this downdates
    the previous block and updates the current one. With H_c = L_c L_c^T, that block equals the sum of rank-1 terms
    w_j w_j^T with w_j = sum over rows i >= j of L_c[i][j] J_i; the previous w_j stage into slots [0, n_rows) (-1) and
    the current into slots [n_rows, 2*n_rows) (+1), applied by the shared rank sweep. Downdating first leaves the
    intermediate factor the well-conditioned cone-free system. cone_prev_jaref holds the previous residuals, indexed
    by the cone row offset past the equality and frictionloss rows. Returns True on a degenerate downdate, so the
    caller refactors the island directly.
    """
    EPS = rigid_info.EPS[None]
    B = qd.static(rigid_config.hessian_rank_update_batch)
    n_rows = qd.static(rigid_config.rows_per_contact)
    qd.static_assert(B >= 2 * n_rows, "the cone downdate + update stages 2 * rows_per_contact nt_vec slots per DOF")
    ne = constraint_state.n_constraints_equality[i_b]
    nef = ne + constraint_state.n_constraints_frictionloss[i_b]
    n_cone = constraint_state.n_constraints_cone[i_b]
    con_base = constraint_state.island.constraint_slices.start[i_island, i_b]
    con_n = constraint_state.island.constraint_slices.n[i_island, i_b]
    n = constraint_state.island.dof_slices.n[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n = constraint_state.nt_H.shape[1]

    signs = qd.Vector.zero(gs.qd_float, B)
    for i_u in qd.static(range(2 * n_rows)):
        signs[i_u] = 2 * (i_u // n_rows) - 1

    is_degenerated = False
    for i_lcon in range(con_n):
        if not is_degenerated:
            i_c = constraint_state.island.constraint_id[con_base + i_lcon, i_b]
            if i_c >= nef and i_c < nef + n_cone and (i_c - nef) % n_rows == 0:
                i_cone_row = i_c - nef
                rows_efc_D, rows_friction, con_mu, rows_jaref_cur, latch = _func_cone_head_load(
                    i_c, i_b, constraint_state, rigid_config
                )
                cur_zone, cN, cT = _func_cone_zone(rows_jaref_cur, con_mu, rows_friction, latch, rigid_config)
                rows_jaref_prev = qd.Vector.zero(gs.qd_float, n_rows)
                for i_r in qd.static(range(n_rows)):
                    rows_jaref_prev[i_r] = constraint_state.cone_prev_jaref[i_cone_row + i_r, i_b]
                prev_zone, pN, pT = _func_cone_zone(rows_jaref_prev, con_mu, rows_friction, latch, rigid_config)

                if cur_zone == 2 or prev_zone == 2:
                    cone_L_cur = _func_cone_block_chol(
                        rows_jaref_cur, rows_efc_D, con_mu, rows_friction, cur_zone, cN, cT, rigid_config, EPS
                    )
                    cone_L_prev = _func_cone_block_chol(
                        rows_jaref_prev, rows_efc_D, con_mu, rows_friction, prev_zone, pN, pT, rigid_config, EPS
                    )
                    i_d_local_start = n
                    jac_n = constraint_state.jac_n_dofs[i_c, i_b]
                    for i_d_ in range(jac_n):
                        i_d = constraint_state.jac_dofs_idx[i_c, i_d_, i_b]
                        slot_base = i_d * B
                        rows_jac = qd.Vector.zero(gs.qd_float, n_rows)
                        for i_r in qd.static(range(n_rows)):
                            rows_jac[i_r] = constraint_state.jac[i_c + i_r, i_d, i_b]
                        for j_r in qd.static(range(n_rows)):
                            w_prev = gs.qd_float(0.0)
                            w_cur = gs.qd_float(0.0)
                            for i_r in qd.static(range(j_r, n_rows)):
                                w_prev = w_prev + cone_L_prev[qd.static(_tri_idx(j_r, i_r, n_rows))] * rows_jac[i_r]
                                w_cur = w_cur + cone_L_cur[qd.static(_tri_idx(j_r, i_r, n_rows))] * rows_jac[i_r]
                            # Scaled coordinates, matching the maintained L; see nt_jacobi in constraint/data.py.
                            if qd.static(rigid_config.enable_jacobi_equilibration):
                                w_prev = w_prev * constraint_state.nt_jacobi[i_d, i_b]
                                w_cur = w_cur * constraint_state.nt_jacobi[i_d, i_b]
                            constraint_state.nt_vec[slot_base + j_r, i_b] = w_prev
                            constraint_state.nt_vec[slot_base + n_rows + j_r, i_b] = w_cur
                        i_d_local_support = constraint_state.island.dof_local_pos[i_d, i_b]
                        if i_d_local_support < i_d_local_start:
                            i_d_local_start = i_d_local_support

                    if func_apply_staged_rank_updates_island(
                        i_b, i_island, i_d_local_start, 2 * n_rows, signs, constraint_state, rigid_info, rigid_config
                    ):
                        is_degenerated = True

                for i_r in qd.static(range(n_rows)):
                    constraint_state.cone_prev_jaref[i_cone_row + i_r, i_b] = rows_jaref_cur[i_r]
    return is_degenerated


@qd.func
def func_cone_rank_update_whole_env(
    i_b: int, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
) -> bool:
    """Maintain the whole-env coupled elliptic-cone contribution in the Cholesky factor L incrementally.

    Whole-env analogue of func_cone_rank_update_island: per middle-zone contact it applies the factor of H_c as one
    column sweep per cone row of the previous block (-1) then of the current block (+1), reusing the same single
    rank-1 sweep as the active-set update. Downdating first keeps the intermediate factor the well-conditioned
    cone-free system. cone_prev_jaref holds the previous residuals. Returns True on a degenerate downdate, so the caller
    refactors directly.
    """
    EPS = rigid_info.EPS[None]
    n_rows = qd.static(rigid_config.rows_per_contact)
    n_dofs = constraint_state.nt_H.shape[1]
    ne = constraint_state.n_constraints_equality[i_b]
    nef = ne + constraint_state.n_constraints_frictionloss[i_b]
    n_cone = constraint_state.n_constraints_cone[i_b]

    is_degenerated = False
    if n_cone > 0:
        for i_cone in range(n_cone // n_rows):
            if not is_degenerated:
                i_head = nef + i_cone * n_rows
                i_cone_row = i_head - nef
                rows_efc_D, rows_friction, con_mu, rows_jaref_cur, latch = _func_cone_head_load(
                    i_head, i_b, constraint_state, rigid_config
                )
                cur_zone, cN, cT = _func_cone_zone(rows_jaref_cur, con_mu, rows_friction, latch, rigid_config)
                rows_jaref_prev = qd.Vector.zero(gs.qd_float, n_rows)
                for i_r in qd.static(range(n_rows)):
                    rows_jaref_prev[i_r] = constraint_state.cone_prev_jaref[i_cone_row + i_r, i_b]
                prev_zone, pN, pT = _func_cone_zone(rows_jaref_prev, con_mu, rows_friction, latch, rigid_config)

                if cur_zone == 2 or prev_zone == 2:
                    cone_L_cur = _func_cone_block_chol(
                        rows_jaref_cur, rows_efc_D, con_mu, rows_friction, cur_zone, cN, cT, rigid_config, EPS
                    )
                    cone_L_prev = _func_cone_block_chol(
                        rows_jaref_prev, rows_efc_D, con_mu, rows_friction, prev_zone, pN, pT, rigid_config, EPS
                    )
                    # Term t stages column t of the previous factor, term n_rows + t of the current one (downdate
                    # first, see the docstring); an all-zero term (side outside the middle zone) stages a zero vector
                    # the sweep skips.
                    updates_coef = qd.Matrix.zero(gs.qd_float, 2 * n_rows, n_rows)
                    for j_r in qd.static(range(n_rows)):
                        for i_r in qd.static(range(j_r, n_rows)):
                            updates_coef[j_r, i_r] = cone_L_prev[qd.static(_tri_idx(j_r, i_r, n_rows))]
                            updates_coef[n_rows + j_r, i_r] = cone_L_cur[qd.static(_tri_idx(j_r, i_r, n_rows))]
                    jac_n = constraint_state.jac_n_dofs[i_head, i_b]
                    for i_u in range(2 * n_rows):
                        if not is_degenerated:
                            sign = 2 * (i_u // n_rows) - 1
                            for p in range(n_dofs):
                                constraint_state.nt_vec[p, i_b] = 0.0
                            for i_d_ in range(jac_n):
                                i_d = constraint_state.jac_dofs_idx[i_head, i_d_, i_b]
                                w = gs.qd_float(0.0)
                                for i_r in qd.static(range(n_rows)):
                                    w = w + updates_coef[i_u, i_r] * constraint_state.jac[i_head + i_r, i_d, i_b]
                                # Scaled coordinates, matching the maintained L; see nt_jacobi in constraint/data.py
                                if qd.static(rigid_config.enable_jacobi_equilibration):
                                    w = w * constraint_state.nt_jacobi[i_d, i_b]
                                constraint_state.nt_vec[i_d, i_b] = w
                            if func_apply_rank1_dense_block(i_b, 0, n_dofs, sign, constraint_state, rigid_info):
                                is_degenerated = True

                for i_r in qd.static(range(n_rows)):
                    constraint_state.cone_prev_jaref[i_cone_row + i_r, i_b] = rows_jaref_cur[i_r]
    return is_degenerated


@qd.func
def func_factor_island_incremental_or_direct(
    i_b: int, i_island: int, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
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
    c_start = constraint_state.island.constraint_slices.start[i_island, i_b]
    c_n = constraint_state.island.constraint_slices.n[i_island, i_b]

    # Count active-set flips and, for the elliptic cone, the middle-zone cone contacts whose coupled block must be
    # refreshed this iteration (each fires one downdate + update below). A cone whose current AND previous
    # residuals sit outside the middle zone has no block baked in L and leaves the factor valid, so an island with no
    # flips and no middle-zone cones skips entirely; its cone_prev_jaref goes stale, which is safe because a skipped
    # cone's stale residuals stay classified non-middle until the update runs again on its current residuals.
    n_changed = 0
    cone_passes = 0
    if qd.static(rigid_config.enable_elliptic_friction):
        nef = constraint_state.n_constraints_equality[i_b] + constraint_state.n_constraints_frictionloss[i_b]
        ncone = nef + constraint_state.n_constraints_cone[i_b]
        for i_lcon in range(c_n):
            i_c = constraint_state.island.constraint_id[c_start + i_lcon, i_b]
            if constraint_state.active[i_c, i_b] ^ constraint_state.prev_active[i_c, i_b]:
                n_changed = n_changed + 1
                # Keep the persisted cone-free Hessian synced with the current active set, whichever factor path
                # runs below: the incremental path leaves it the only cone-free image of the flip, and the rebuild
                # path restores it into nt_H right after.
                if qd.static(rigid_config.enable_cone_free_hessian_reuse):
                    func_update_cone_free_hessian_flip(i_b, i_c, constraint_state, rigid_config)
            if i_c >= nef and i_c < ncone and (i_c - nef) % qd.static(rigid_config.rows_per_contact) == 0:
                if _func_cone_head_is_middle(i_c, i_b, nef, constraint_state, rigid_config):
                    cone_passes = cone_passes + 1
    else:
        for i_lcon in range(c_n):
            i_c = constraint_state.island.constraint_id[c_start + i_lcon, i_b]
            if constraint_state.active[i_c, i_b] ^ constraint_state.prev_active[i_c, i_b]:
                n_changed = n_changed + 1

    if n_changed > 0 or cone_passes > 0:
        dof_base = constraint_state.island.dof_slices.start[i_island, i_b]
        n_isl_dofs = constraint_state.island.dof_slices.n[i_island, i_b]
        # Estimate both costs from the skyline envelope, per envelope entry: a fused pass over the envelope pays the
        # index/envelope work once (n_passes * sum_span) plus one rotation per update (n_changed * sum_span), while a
        # direct refactor pays index work and one FMA on each of the sum_span_sq entries. Each middle-zone cone contact
        # adds a further fused sweep to the incremental side (its downdate + update: 2 rotations per cone row plus one
        # envelope pass), which the rebuild avoids by baking the cone into the Hessian. Incremental wins while
        # (n_changed + n_passes + (2 * rows_per_contact + 1) * cone_passes) * sum_span < 2 * sum_span_sq. No
        # scene-tuned constant.
        sum_span = gs.qd_float(0.0)
        sum_span_sq = gs.qd_float(0.0)
        for i_d_local in range(n_isl_dofs):
            row_span = gs.qd_float(i_d_local - constraint_state.island.dof_env_start_local[dof_base + i_d_local, i_b])
            sum_span = sum_span + row_span
            sum_span_sq = sum_span_sq + row_span**2
        n_passes = (n_changed + rigid_config.hessian_rank_update_batch - 1) // rigid_config.hessian_rank_update_batch
        need_rebuild = (
            constraint_state.island.is_factor_shifted[i_island, i_b] != 0
            or gs.qd_float(n_changed + n_passes + qd.static(2 * rigid_config.rows_per_contact + 1) * cone_passes)
            * sum_span
            > 2.0 * sum_span_sq
        )
        if not need_rebuild:
            need_rebuild = func_factor_island_incremental_batch(
                i_b, i_island, constraint_state, rigid_info, rigid_config
            )
            # The active-set batch above maintains the per-row J^T D J of active rows; the coupled middle-zone cone
            # block (its rows inactive) is disjoint from that and is maintained here by its downdate/update.
            if qd.static(rigid_config.enable_elliptic_friction):
                if not need_rebuild:
                    if func_cone_rank_update_island(i_b, i_island, constraint_state, rigid_info, rigid_config):
                        need_rebuild = True
        if need_rebuild:
            # The persisted cone-free Hessian already reflects the current active set (flip scatters above), so the
            # rebuild restores it by an envelope copy and bakes the current cone blocks on top; without it, the full
            # J^T D J reassembly runs.
            func_hessian_and_cholesky_factor_direct_island(
                i_b,
                i_island,
                constraint_state,
                rigid_info,
                rigid_config,
                reuse_cone_free=rigid_config.enable_cone_free_hessian_reuse,
            )


@qd.func
def func_hessian_and_cholesky_factor_incremental_batch(
    i_b: int, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    if qd.static(rigid_config.enable_elliptic_friction and rigid_config.backend != gs.cpu):
        # The elliptic cone rides the incremental factor via a per-iteration block update backed by cone_prev_jaref,
        # which only the CPU backend allocates; a GPU scalar factor here instead rebuilds with the cone baked in each
        # iteration.
        func_hessian_and_cholesky_factor_direct_batch(i_b, constraint_state, rigid_info, rigid_config)
    elif qd.static(rigid_config.is_single_island):
        # The env's one island maintains its factor as the whole env, through the changed-row list, the dense block
        # taking a dof count the compiler knows. A shifted factor rebuilds from the unshifted Hessian once anything
        # changes so stale diagonal damping cannot persist across iterations.
        func_build_changed_constraint_list(i_b, constraint_state)
        is_degenerated = (
            constraint_state.island.is_factor_shifted[0, i_b] != 0 and constraint_state.incr_n_changed[i_b] > 0
        )
        if qd.static(rigid_config.enable_elliptic_friction):
            if constraint_state.island.is_factor_shifted[0, i_b] != 0:
                is_degenerated = True
        if not is_degenerated:
            is_degenerated = func_hessian_and_cholesky_factor_incremental_dense_batch(
                i_b, constraint_state, rigid_info, rigid_config
            )
        # The active-set update above maintains the per-row J^T D J of the flipped rows; the coupled middle-zone cone
        # block varies with the residual each iteration, so it rides the same factor via its block update here. Only
        # the CPU backend reaches this incremental path for elliptic (a GPU scalar factor rebuilt above).
        if qd.static(rigid_config.enable_elliptic_friction):
            if not is_degenerated:
                if func_cone_rank_update_whole_env(i_b, constraint_state, rigid_info, rigid_config):
                    is_degenerated = True
        if is_degenerated:
            func_hessian_and_cholesky_factor_direct_island(i_b, 0, constraint_state, rigid_info, rigid_config)
    else:
        # Each island still iterating maintains its own factor by the fused rank-1 updates of its flipped rows over its
        # dof list, then of its middle-zone cone blocks, refactored directly where a downdate went indefinite or where
        # the prior factor carried a diagonal shift, however many islands the env holds. An island standing still keeps
        # its factor (see improved in IslandState).
        for i_island in range(constraint_state.island.n_islands[i_b]):
            if constraint_state.island.improved[i_island, i_b]:
                is_island_degenerated = constraint_state.island.is_factor_shifted[i_island, i_b] != 0
                if not is_island_degenerated:
                    is_island_degenerated = func_factor_island_incremental_batch(
                        i_b, i_island, constraint_state, rigid_info, rigid_config
                    )
                if qd.static(rigid_config.enable_elliptic_friction):
                    if not is_island_degenerated:
                        is_island_degenerated = func_cone_rank_update_island(
                            i_b, i_island, constraint_state, rigid_info, rigid_config
                        )
                if is_island_degenerated:
                    func_hessian_and_cholesky_factor_direct_island(
                        i_b, i_island, constraint_state, rigid_info, rigid_config
                    )


# ======================================== Cholesky Factorization and Solving =========================================


@qd.func
def func_cholesky_solve_batch(
    i_b: int,
    i_island: int,
    rhs: qd.Tensor,
    out: qd.Tensor,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    """Solve L @ L.T @ out = rhs in place for island i_island, the right-hand side pre-scaled and the solution unscaled
    under Jacobi equilibration (see nt_jacobi in constraint/data.py).

    The island's factor sits in its block of nt_H at its global dof rows and columns, oriented by island-local position;
    the global Hessian is block-diagonal, so the island solves are independent and equal the single dense solve. An
    island whose dofs are one ascending run (see dof_range_start in IslandState) solves its block by offset; the others
    go through the dof list, confined to the skyline envelope of their rows on the CPU skyline path. The dense block
    read relies on the direct assembly zeroing the block below the envelope (see func_hessian_direct_batch). The forward
    solve passes grad and Mgrad, the adjoint solve dL_dqacc and bw_u (see kernel_solve_adjoint_u in backward.py).
    """
    n = constraint_state.island.dof_slices.n[i_island, i_b]
    if qd.static(rigid_config.is_single_island):
        # The env's one island holds every dof, a count the compiler knows and fixes the trip counts below with.
        n = constraint_state.nt_H.shape[1]
    i_d_start = constraint_state.island.dof_range_start[i_island, i_b]
    is_dense_block = False
    if qd.static(not rigid_config.sparse_solve):
        is_dense_block = i_d_start >= 0
    if is_dense_block:
        for i_d_local in range(n):
            i_d = i_d_start + i_d_local
            curr_out = rhs[i_d, i_b]
            if qd.static(rigid_config.enable_jacobi_equilibration):
                curr_out = curr_out * constraint_state.nt_jacobi[i_d, i_b]
            for j_d_local in range(i_d_local):
                curr_out = (
                    curr_out - constraint_state.nt_H[i_b, i_d, i_d_start + j_d_local] * out[i_d_start + j_d_local, i_b]
                )
            out[i_d, i_b] = curr_out / constraint_state.nt_H[i_b, i_d, i_d]
        for i_rev in range(n):
            i_d_local = n - 1 - i_rev
            i_d = i_d_start + i_d_local
            curr_out = out[i_d, i_b]
            for j_d_local in range(i_d_local + 1, n):
                curr_out = (
                    curr_out - constraint_state.nt_H[i_b, i_d_start + j_d_local, i_d] * out[i_d_start + j_d_local, i_b]
                )
            out[i_d, i_b] = curr_out / constraint_state.nt_H[i_b, i_d, i_d]
        if qd.static(rigid_config.enable_jacobi_equilibration):
            for i_d_local in range(n):
                out[i_d_start + i_d_local, i_b] = (
                    out[i_d_start + i_d_local, i_b] * constraint_state.nt_jacobi[i_d_start + i_d_local, i_b]
                )
    else:
        dof_lo = constraint_state.island.dof_slices.start[i_island, i_b]
        for i_d_local in range(n):
            i_d = constraint_state.island.dof_id[dof_lo + i_d_local, i_b]
            curr_out = rhs[i_d, i_b]
            if qd.static(rigid_config.enable_jacobi_equilibration):
                curr_out = curr_out * constraint_state.nt_jacobi[i_d, i_b]
            for j_d_local in range(constraint_state.island.dof_env_start_local[dof_lo + i_d_local, i_b], i_d_local):
                j_d = constraint_state.island.dof_id[dof_lo + j_d_local, i_b]
                curr_out = curr_out - constraint_state.nt_H[i_b, i_d, j_d] * out[j_d, i_b]
            out[i_d, i_b] = curr_out / constraint_state.nt_H[i_b, i_d, i_d]
        for i_rev in range(n):
            i_d_local = n - 1 - i_rev
            i_d = constraint_state.island.dof_id[dof_lo + i_d_local, i_b]
            curr_out = out[i_d, i_b]
            j_d_end = n
            if qd.static(rigid_config.sparse_solve):
                j_d_end = constraint_state.island.dof_env_col_end[dof_lo + i_d_local, i_b] + 1
            for j_d_local in range(i_d_local + 1, j_d_end):
                if constraint_state.island.dof_env_start_local[dof_lo + j_d_local, i_b] <= i_d_local:
                    j_d = constraint_state.island.dof_id[dof_lo + j_d_local, i_b]
                    curr_out = curr_out - constraint_state.nt_H[i_b, j_d, i_d] * out[j_d, i_b]
            out[i_d, i_b] = curr_out / constraint_state.nt_H[i_b, i_d, i_d]
        if qd.static(rigid_config.enable_jacobi_equilibration):
            for i_d_local in range(n):
                i_d = constraint_state.island.dof_id[dof_lo + i_d_local, i_b]
                out[i_d, i_b] = out[i_d, i_b] * constraint_state.nt_jacobi[i_d, i_b]


# =====================================================================================================================
# ==================================================== Linesearch =====================================================
# =====================================================================================================================


@qd.func
def update_bracket_no_eval_local(
    p_alpha: float,
    p_cost: float,
    p_grad: float,
    p_hess: float,
    p_kink: float,
    alphas: qd.types.vector(3),
    costs: qd.types.vector(3),
    grads: qd.types.vector(3),
    hess: qd.types.vector(3),
    kinks: qd.types.vector(3),
):
    """Bracket update using local candidate values. No global memory access or _func_linesearch_eval_at_alpha call.

    Args:
        p_alpha, p_cost, p_grad, p_hess, p_kink: current bracket point (scalar), with the regime change next beyond it.
        alphas, costs, grads, hess, kinks: qd.Vector(3) of candidate values.
    """
    flag = 0

    for i in qd.static(range(3)):
        if p_grad < 0 and grads[i] < 0 and p_grad < grads[i]:
            p_alpha, p_cost, p_grad, p_hess, p_kink = alphas[i], costs[i], grads[i], hess[i], kinks[i]
            flag = 1
        elif p_grad > 0 and grads[i] > 0 and p_grad > grads[i]:
            p_alpha, p_cost, p_grad, p_hess, p_kink = alphas[i], costs[i], grads[i], hess[i], kinks[i]
            flag = 2

    p_next_alpha = p_alpha
    if flag > 0:
        p_next_alpha = p_alpha - p_grad / p_hess

    return flag, p_alpha, p_cost, p_grad, p_hess, p_kink, p_next_alpha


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
def _func_cone_zone(rows_jaref, con_mu: float, rows_friction, latch: float, rigid_config: qd.template()):
    """Classify one elliptic contact from its per-row residuals rows_jaref, for the resolution in force.

    Returns (zone, N, T). Under 'convex' these are MuJoCo's three cone zones - 0 = top (dual-cone interior, inactive),
    1 = bottom (polar cone, plain quadratic), 2 = middle (cone boundary) - with N and T the rescaled normal/tangential
    magnitudes the middle-zone force/cost/Hessian reuses.

    Under 'signorini' a contact only ever separates (zone 0) or carries force (zone 2), since friction is bounded
    against the normal force rather than traded against it: N carries the latched normal force scaling every friction
    disc, zero only once the contact separates (see func_relatch_cone), and T is unused because each block has its own
    tangential magnitude. Zone 1 never occurs, a sticking block being a plain quadratic within the zone-2 block.

    con_mu, rows_friction and latch are those of _func_cone_head_load; latch is read under 'signorini'.
    """
    zone = 2
    N = gs.qd_float(0.0)
    T = gs.qd_float(0.0)
    if qd.static(rigid_config.enable_signorini_contact):
        N = latch
        if N <= 0.0:
            zone = 0
    else:
        N = con_mu * rows_jaref[0]
        T_sq = gs.qd_float(0.0)
        for i_r in qd.static(range(1, rows_jaref.n)):
            u = rows_friction[i_r] * rows_jaref[i_r]
            T_sq = T_sq + u**2
        T = qd.sqrt(T_sq)
        # A residual on the polar boundary leaves the sign of con_mu * N + T to rounding, and the two zones supply
        # different curvature models, so two rigidly rotated copies of one scene take different search directions from
        # the same iterate. Claiming the band for the coupled zone keeps the choice a property of the geometry: force
        # and cost agree across the boundary, only the Hessian differs. The reference behaviour keeps the bare sign.
        POLAR_TIE_RATIO = qd.static(1e-3)
        polar_tie_tol = gs.qd_float(0.0)
        if qd.static(not rigid_config.enable_mujoco_compatibility):
            polar_tie_tol = POLAR_TIE_RATIO * T
        if N >= con_mu * T or (T <= 0.0 and N >= 0.0):
            zone = 0
        elif con_mu * N + T <= -polar_tie_tol or (T <= 0.0 and N < 0.0):
            zone = 1
    return zone, N, T


@qd.func
def _func_cone_head_load(i_c: int, i_b: int, constraint_state: ConstraintState, rigid_config: qd.template()):
    """Load the shared per-contact scalars of the elliptic cone whose head (normal) row is i_c.

    Returns (rows_efc_D, rows_friction, con_mu, rows_jaref, latch): the per-row impedances, the per-row friction
    coefficients (sliding on the head and tangent slots, torsional and rolling on their own slots, see
    efc_frictionloss in constraint/data.py), the regularized master coefficient con_mu = friction / sqrt(impratio)
    (computed as friction * sqrt(rows_efc_D[0] / rows_efc_D[1]) since the friction rows are impratio times stiffer),
    the per-row residuals, and under 'signorini' the contact's latch, the normal force scaling its friction discs (see
    cone_latch in constraint/data.py).
    """
    n_rows = qd.static(rigid_config.rows_per_contact)
    rows_efc_D = qd.Vector.zero(gs.qd_float, n_rows)
    rows_jaref = qd.Vector.zero(gs.qd_float, n_rows)
    for i_r in qd.static(range(n_rows)):
        rows_efc_D[i_r] = constraint_state.efc_D[i_c + i_r, i_b]
        rows_jaref[i_r] = constraint_state.Jaref[i_c + i_r, i_b]
    friction = constraint_state.efc_frictionloss[i_c, i_b]
    rows_friction = qd.Vector.zero(gs.qd_float, n_rows)
    for i_r in qd.static(range(n_rows)):
        rows_friction[i_r] = friction
    if qd.static(rigid_config.enable_torsional_friction):
        for i_r in qd.static(range(3, n_rows)):
            rows_friction[i_r] = constraint_state.efc_frictionloss[i_c + i_r, i_b]
    con_mu = friction * qd.sqrt(rows_efc_D[0] / rows_efc_D[1])
    latch = gs.qd_float(0.0)
    if qd.static(rigid_config.enable_signorini_contact):
        nef = constraint_state.n_constraints_equality[i_b] + constraint_state.n_constraints_frictionloss[i_b]
        latch = constraint_state.cone_latch[(i_c - nef) // n_rows, i_b]
    return rows_efc_D, rows_friction, con_mu, rows_jaref, latch


@qd.func
def _func_cone_head_is_middle(
    i_c: int, i_b: int, nef: int, constraint_state: ConstraintState, rigid_config: qd.template()
) -> bool:
    """Whether elliptic cone contact head i_c sits in the middle (force-carrying) zone this iteration or last.

    The coupled block only fires its downdate/update when the current or previous residual is in the middle zone;
    the other zones leave the factor untouched. The incremental-vs-rebuild cost model uses this to charge only the
    cone contacts whose update actually runs.
    """
    i_cone_row = i_c - nef
    n_rows = qd.static(rigid_config.rows_per_contact)
    rows_efc_D, rows_friction, con_mu, rows_jaref, latch = _func_cone_head_load(
        i_c, i_b, constraint_state, rigid_config
    )
    cur_zone, cur_N, cur_T = _func_cone_zone(rows_jaref, con_mu, rows_friction, latch, rigid_config)
    rows_jaref_prev = qd.Vector.zero(gs.qd_float, n_rows)
    for i_r in qd.static(range(n_rows)):
        rows_jaref_prev[i_r] = constraint_state.cone_prev_jaref[i_cone_row + i_r, i_b]
    prev_zone, prev_N, prev_T = _func_cone_zone(rows_jaref_prev, con_mu, rows_friction, latch, rigid_config)
    return cur_zone == 2 or prev_zone == 2


@qd.func
def _func_cone_Dm(D0: float, con_mu: float):
    """Middle-zone impedance Dm = D0 / (con_mu^2 * (1 + con_mu^2)), folding the normal impedance and the regularized
    coefficient of one elliptic contact."""
    return D0 / (con_mu * con_mu * (1.0 + con_mu * con_mu))


@qd.func
def _func_disc_middle(rows_jaref, rows_efc_D, rows_friction, latch: float, rigid_config: qd.template()):
    """Force, cost and packed symmetric local Hessian of one elliptic contact under the 'signorini' resolution.

    The normal row is a plain unilateral quadratic, active on its own residual. Each friction block (see
    _friction_blocks) is the Huber of the disc of radius coefficient * latch, the latched normal force of the iterate
    (see func_relatch_cone): quadratic while the block sticks, conical once it saturates, the two agreeing in value,
    force and slope at the transition. Freezing the radius is what stops tangential demand from buying normal force,
    and makes the local Hessian block-diagonal: no block sees another's curvature, nor the normal row's.

    Returns (rows_force, cost, cone_H), cone_H packed row-major upper-triangle (see _tri_idx). Both Huber branches
    are positive semi-definite, so the assembled Hessian stays SPD as the coupled cone's does.
    """
    n_rows = qd.static(rigid_config.rows_per_contact)
    rows_force = qd.Vector.zero(gs.qd_float, n_rows)
    cone_H = qd.Vector.zero(gs.qd_float, n_rows * (n_rows + 1) // 2)
    cost = gs.qd_float(0.0)
    if rows_jaref[0] < 0.0:
        rows_force[0] = -rows_efc_D[0] * rows_jaref[0]
        cone_H[0] = rows_efc_D[0]
        cost = 0.5 * rows_efc_D[0] * rows_jaref[0] ** 2
    for i_0, width in qd.static(_friction_blocks(rigid_config)):
        # The rows of a block share one impedance and one coefficient, both carried on its leading row.
        D = rows_efc_D[i_0]
        radius = rows_friction[i_0] * latch
        T_sq = gs.qd_float(0.0)
        for i_r in qd.static(range(i_0, i_0 + width)):
            T_sq = T_sq + rows_jaref[i_r] ** 2
        T = qd.sqrt(T_sq)
        if D * T <= radius:
            cost = cost + 0.5 * D * T_sq
            for i_r in qd.static(range(i_0, i_0 + width)):
                rows_force[i_r] = -D * rows_jaref[i_r]
                cone_H[qd.static(_tri_idx(i_r, i_r, n_rows))] = D
        else:
            # T > 0 here: a saturated block has D * T above a radius that is never negative.
            cost = cost + radius * (T - 0.5 * radius / D)
            curvature = radius / T
            for i_r in qd.static(range(i_0, i_0 + width)):
                u_hat_i = rows_jaref[i_r] / T
                rows_force[i_r] = -radius * u_hat_i
                cone_H[qd.static(_tri_idx(i_r, i_r, n_rows))] = curvature * (1.0 - u_hat_i**2)
                for j_r in qd.static(range(i_r + 1, i_0 + width)):
                    cone_H[qd.static(_tri_idx(i_r, j_r, n_rows))] = -curvature * u_hat_i * (rows_jaref[j_r] / T)
    return rows_force, cost, cone_H


@qd.func
def _func_cone_middle(
    rows_jaref,
    rows_efc_D,
    con_mu: float,
    rows_friction,
    N: float,
    T: float,
    rigid_config: qd.template(),
):
    """Middle-zone force, cost and packed symmetric local Hessian of one elliptic contact, for the resolution in force:
    MuJoCo's coupled cone under 'convex', the latched-radius friction discs under 'signorini'.

    Returns (rows_force, cost, cone_H), cone_H packed row-major upper-triangle (see _tri_idx). N and T carry what
    _func_cone_zone returned for this contact; only valid in the middle zone.
    """
    if qd.static(rigid_config.enable_signorini_contact):
        return _func_disc_middle(rows_jaref, rows_efc_D, rows_friction, N, rigid_config)
    return _func_cone_middle_convex(rows_jaref, rows_efc_D[0], con_mu, rows_friction, N, T)


@qd.func
def _func_cone_middle_convex(rows_jaref, D0: float, con_mu: float, rows_friction, N: float, T: float):
    """Middle-zone (cone-boundary) force, cost, and packed symmetric local Hessian for one elliptic contact.

    Returns (rows_force, cost, cone_H): the per-row forces, the coupled cost, and the row-major upper-triangle
    packing (see _tri_idx) of the analytic second-order-cone projection Hessian of MuJoCo's elliptic cone. Only
    valid when the contact is in the middle zone (T > 0).
    """
    n_rows = qd.static(rows_jaref.n)
    # Normalize tangential residuals by T before squaring so every intermediate stays bounded in float32 even when T is
    # small enough for T**3 to flush to zero under subnormal flush-to-zero.
    rows_u_hat = qd.Vector.zero(gs.qd_float, n_rows)
    for i_r in qd.static(range(1, n_rows)):
        rows_u_hat[i_r] = rows_friction[i_r] * rows_jaref[i_r] / T
    Dm = _func_cone_Dm(D0, con_mu)
    NmT = N - con_mu * T

    rows_force = qd.Vector.zero(gs.qd_float, n_rows)
    rows_force[0] = -Dm * NmT * con_mu
    for i_r in qd.static(range(1, n_rows)):
        rows_force[i_r] = -rows_force[0] * rows_u_hat[i_r] * rows_friction[i_r]
    cost = 0.5 * Dm * NmT**2

    # Curvature in the rescaled U-space, then pre/post-multiplied by G = diag(con_mu, rows_friction[1:]) and
    # scaled by Dm.
    cN_T = con_mu * N / T
    diag_add = con_mu**2 - cN_T
    cone_H = qd.Vector.zero(gs.qd_float, n_rows * (n_rows + 1) // 2)
    cone_H[0] = Dm * con_mu**2
    for j_r in qd.static(range(1, n_rows)):
        cone_H[qd.static(_tri_idx(0, j_r, n_rows))] = -Dm * con_mu**2 * rows_friction[j_r] * rows_u_hat[j_r]
    for i_r in qd.static(range(1, n_rows)):
        cone_H[qd.static(_tri_idx(i_r, i_r, n_rows))] = (
            Dm * rows_friction[i_r] ** 2 * (cN_T * rows_u_hat[i_r] ** 2 + diag_add)
        )
        for j_r in qd.static(range(i_r + 1, n_rows)):
            cone_H[qd.static(_tri_idx(i_r, j_r, n_rows))] = (
                Dm * rows_friction[i_r] * rows_friction[j_r] * (cN_T * rows_u_hat[i_r] * rows_u_hat[j_r])
            )
    return rows_force, cost, cone_H


@qd.func
def _func_cone_block_product(cone_H, rows_jac_row, rows_jac_col):
    """One entry J_row^T H_c J_col of the scattered coupled-cone Hessian.

    The packed symmetric local block H_c (see _tri_idx) is contracted with the cone rows' jacobian entries at the
    Hessian row DOF and column DOF.
    """
    n_rows = qd.static(rows_jac_row.n)
    product = gs.qd_float(0.0)
    for i_r in qd.static(range(n_rows)):
        product = product + cone_H[qd.static(_tri_idx(i_r, i_r, n_rows))] * rows_jac_row[i_r] * rows_jac_col[i_r]
        for j_r in qd.static(range(i_r + 1, n_rows)):
            product = product + cone_H[qd.static(_tri_idx(i_r, j_r, n_rows))] * (
                rows_jac_row[i_r] * rows_jac_col[j_r] + rows_jac_row[j_r] * rows_jac_col[i_r]
            )
    return product


@qd.func
def _func_cone_block_chol(
    rows_jaref,
    rows_efc_D,
    con_mu: float,
    rows_friction,
    zone: int,
    N: float,
    T: float,
    rigid_config: qd.template(),
    eps: float,
):
    """Packed lower-triangular Cholesky factor of one contact's middle-zone Hessian H_c, entry L[i][j] stored
    column-major at _tri_idx(j, i).

    All entries are zero outside the middle zone. Diagonals are floored at EPS so a near-degenerate block cannot
    divide by zero (the last one at 0); a truly indefinite downdate built from the factor is caught later by the rank
    sweep's pivot test.
    """
    n_rows = qd.static(rows_jaref.n)
    cone_L = qd.Vector.zero(gs.qd_float, n_rows * (n_rows + 1) // 2)
    if zone == 2:
        _rows_force, _cost, cone_H = _func_cone_middle(
            rows_jaref, rows_efc_D, con_mu, rows_friction, N, T, rigid_config
        )
        for j_r in qd.static(range(n_rows)):
            pivot_sq = cone_H[qd.static(_tri_idx(j_r, j_r, n_rows))]
            for k_r in qd.static(range(j_r)):
                pivot_sq = pivot_sq - cone_L[qd.static(_tri_idx(k_r, j_r, n_rows))] ** 2
            if qd.static(j_r < n_rows - 1):
                cone_L[qd.static(_tri_idx(j_r, j_r, n_rows))] = qd.sqrt(qd.max(pivot_sq, eps))
            else:
                cone_L[qd.static(_tri_idx(j_r, j_r, n_rows))] = qd.sqrt(qd.max(pivot_sq, 0.0))
            for i_r in qd.static(range(j_r + 1, n_rows)):
                offdiag = cone_H[qd.static(_tri_idx(j_r, i_r, n_rows))]
                for k_r in qd.static(range(j_r)):
                    offdiag = (
                        offdiag
                        - cone_L[qd.static(_tri_idx(k_r, i_r, n_rows))] * cone_L[qd.static(_tri_idx(k_r, j_r, n_rows))]
                    )
                cone_L[qd.static(_tri_idx(j_r, i_r, n_rows))] = offdiag / cone_L[qd.static(_tri_idx(j_r, j_r, n_rows))]
    return cone_L


@qd.func
def func_cone_middle_cost(i_c: int, i_b: int, constraint_state: ConstraintState, rigid_config: qd.template()):
    """Middle-zone cost of the elliptic contact whose head row is i_c; 0 outside.

    Shared by every linesearch/cost path so the coupled term is computed identically across arms, and taken from
    _func_cone_middle so the cost driving warm-start and convergence decisions is the one whose forces and Hessian
    the solve actually applies, under either resolution.
    """
    rows_efc_D, rows_friction, con_mu, rows_jaref, latch = _func_cone_head_load(
        i_c, i_b, constraint_state, rigid_config
    )
    zone, N, T = _func_cone_zone(rows_jaref, con_mu, rows_friction, latch, rigid_config)
    c = gs.qd_float(0.0)
    if zone == 2:
        _rows_force, c, _cone_H = _func_cone_middle(rows_jaref, rows_efc_D, con_mu, rows_friction, N, T, rigid_config)
    return c


@qd.func
def _func_disc_cost_along_alpha(
    rows_jaref, rows_jv, alpha: float, rows_efc_D, rows_friction, latch: float, rigid_config: qd.template()
):
    """Latched-radius contact cost and its first/second derivatives in the linesearch step alpha ('signorini').

    Evaluated at rows_jaref + alpha * rows_jv, returning (cost, dcost/dalpha, d2cost/dalpha2). The disc radii scale
    with latch, the latched normal force of the alpha=0 iterate (see _func_cone_head_load), fixed along the whole
    search line so that cost, gradient and curvature describe the one frozen objective the Newton step descends. The
    normal row's activity and each block's stick/slip regime are re-classified at this alpha, as for every other
    unilateral and Huber row.
    """
    rows_jaref_alpha = rows_jaref + alpha * rows_jv
    cost = gs.qd_float(0.0)
    grad = gs.qd_float(0.0)
    hess = gs.qd_float(0.0)
    if rows_jaref_alpha[0] < 0.0:
        cost = 0.5 * rows_efc_D[0] * rows_jaref_alpha[0] ** 2
        grad = rows_efc_D[0] * rows_jaref_alpha[0] * rows_jv[0]
        hess = rows_efc_D[0] * rows_jv[0] ** 2
    for i_0, width in qd.static(_friction_blocks(rigid_config)):
        D = rows_efc_D[i_0]
        radius = rows_friction[i_0] * latch
        T_sq = gs.qd_float(0.0)
        dT_sum = gs.qd_float(0.0)
        d2T_sum = gs.qd_float(0.0)
        for i_r in qd.static(range(i_0, i_0 + width)):
            T_sq = T_sq + rows_jaref_alpha[i_r] ** 2
            dT_sum = dT_sum + rows_jaref_alpha[i_r] * rows_jv[i_r]
            d2T_sum = d2T_sum + rows_jv[i_r] ** 2
        T = qd.sqrt(T_sq)
        if D * T <= radius:
            cost = cost + 0.5 * D * T_sq
            grad = grad + D * dT_sum
            hess = hess + D * d2T_sum
        else:
            dT = gs.qd_float(0.0)
            for i_r in qd.static(range(i_0, i_0 + width)):
                dT = dT + (rows_jaref_alpha[i_r] / T) * rows_jv[i_r]
            cost = cost + radius * (T - 0.5 * radius / D)
            grad = grad + radius * dT
            hess = hess + (radius / T) * (d2T_sum - dT**2)
    return cost, grad, hess


@qd.func
def _func_cone_cost_along_alpha(
    rows_jaref,
    rows_jv,
    alpha: float,
    rows_efc_D,
    con_mu: float,
    rows_friction,
    latch: float,
    rigid_config: qd.template(),
):
    """Exact elliptic-contact cost and its first/second derivatives in the linesearch step alpha, for the resolution in
    force: MuJoCo's coupled cone under 'convex', the latched-radius friction discs under 'signorini'.

    Evaluated at rows_jaref + alpha * rows_jv, returning (cost, dcost/dalpha, d2cost/dalpha2). Under 'convex' the zone
    is re-classified at this alpha, so the cost is exact along the whole search line (top: 0; bottom: plain quadratic;
    middle: the cone potential 0.5*Dm*(N - con_mu*T)^2 differentiated through T = ||rows_friction[1:] *
    rows_jaref[1:]||).
    """
    if qd.static(rigid_config.enable_signorini_contact):
        return _func_disc_cost_along_alpha(rows_jaref, rows_jv, alpha, rows_efc_D, rows_friction, latch, rigid_config)
    rows_jaref_alpha = rows_jaref + alpha * rows_jv
    zone, N, T = _func_cone_zone(rows_jaref_alpha, con_mu, rows_friction, latch, rigid_config)
    cost = gs.qd_float(0.0)
    grad = gs.qd_float(0.0)
    hess = gs.qd_float(0.0)
    if zone == 1:
        for i_r in qd.static(range(rows_jaref_alpha.n)):
            cost = cost + rows_efc_D[i_r] * rows_jaref_alpha[i_r] ** 2
            grad = grad + rows_efc_D[i_r] * rows_jaref_alpha[i_r] * rows_jv[i_r]
            hess = hess + rows_efc_D[i_r] * rows_jv[i_r] ** 2
        cost = 0.5 * cost
    elif zone == 2:
        Dm = _func_cone_Dm(rows_efc_D[0], con_mu)
        dN = con_mu * rows_jv[0]
        dT = gs.qd_float(0.0)
        d2T_sum = gs.qd_float(0.0)
        for i_r in qd.static(range(1, rows_jaref_alpha.n)):
            u_hat = rows_friction[i_r] * rows_jaref_alpha[i_r] / T
            du = rows_friction[i_r] * rows_jv[i_r]
            dT = dT + u_hat * du
            d2T_sum = d2T_sum + du**2
        g = N - con_mu * T
        dg = dN - con_mu * dT
        cost = 0.5 * Dm * g**2
        grad = Dm * g * dg
        # Keep con_mu * N / T bounded before multiplying by (d2T_sum - dT**2) to avoid overflow when T is tiny.
        hess = Dm * (dg**2 + (con_mu**2 - con_mu * N / T) * (d2T_sum - dT**2))
    return cost, grad, hess


@qd.func
def _func_disc_cost_diff_along_alpha(
    rows_jaref, rows_jv, alpha: float, rows_efc_D, rows_friction, latch: float, rigid_config: qd.template()
):
    """Shifted latched-radius contact cost cost(alpha) - cost(0) and its derivatives in alpha ('signorini').

    Derivatives match _func_disc_cost_along_alpha exactly. Each term cancels its own shared constant analytically
    whenever its regime is unchanged - the normal row and a sticking block as a pure quadratic in alpha, a saturated
    block as the radius times the change in tangential magnitude - rather than subtracting two large absolute costs,
    which rounds the delta to zero in float32 near convergence. Only a term that changed regime pays the absolute
    subtraction, and there the two costs genuinely differ.
    """
    rows_jaref_alpha = rows_jaref + alpha * rows_jv
    _cost_alpha, grad, hess = _func_disc_cost_along_alpha(
        rows_jaref, rows_jv, alpha, rows_efc_D, rows_friction, latch, rigid_config
    )
    cost_diff = gs.qd_float(0.0)
    is_normal_active = rows_jaref_alpha[0] < 0.0
    if is_normal_active == (rows_jaref[0] < 0.0):
        if is_normal_active:
            cost_diff = rows_efc_D[0] * (alpha * rows_jv[0] * rows_jaref[0] + 0.5 * alpha**2 * rows_jv[0] ** 2)
    elif is_normal_active:
        cost_diff = 0.5 * rows_efc_D[0] * rows_jaref_alpha[0] ** 2
    else:
        cost_diff = -0.5 * rows_efc_D[0] * rows_jaref[0] ** 2
    for i_0, width in qd.static(_friction_blocks(rigid_config)):
        D = rows_efc_D[i_0]
        radius = rows_friction[i_0] * latch
        T_sq = gs.qd_float(0.0)
        T0_sq = gs.qd_float(0.0)
        for i_r in qd.static(range(i_0, i_0 + width)):
            T_sq = T_sq + rows_jaref_alpha[i_r] ** 2
            T0_sq = T0_sq + rows_jaref[i_r] ** 2
        T = qd.sqrt(T_sq)
        T0 = qd.sqrt(T0_sq)
        is_stick = D * T <= radius
        if is_stick == (D * T0 <= radius):
            if is_stick:
                cost_diff = cost_diff + 0.5 * D * (T_sq - T0_sq)
            else:
                cost_diff = cost_diff + radius * (T - T0)
        elif is_stick:
            cost_diff = cost_diff + 0.5 * D * T_sq - radius * (T0 - 0.5 * radius / D)
        else:
            cost_diff = cost_diff + radius * (T - 0.5 * radius / D) - 0.5 * D * T0_sq
    return cost_diff, grad, hess


@qd.func
def _func_cone_cost_diff_along_alpha(
    rows_jaref,
    rows_jv,
    alpha: float,
    rows_efc_D,
    con_mu: float,
    rows_friction,
    latch: float,
    rigid_config: qd.template(),
):
    """Shifted elliptic-contact cost cost(alpha) - cost(0) and its first/second derivatives in alpha, for the
    resolution in force.

    Derivatives match _func_cone_cost_along_alpha exactly; the value is the delta from alpha=0, computed zone-aware so
    the same-zone cases cancel the shared constant analytically (both-bottom: pure quadratic in alpha; both-middle:
    difference of squares on the cone gap) instead of subtracting two large absolute costs, which rounds the delta to
    zero in float32 near convergence. Mixed-zone pairs fall back to the absolute subtraction, where the two costs
    genuinely differ.
    """
    if qd.static(rigid_config.enable_signorini_contact):
        return _func_disc_cost_diff_along_alpha(
            rows_jaref, rows_jv, alpha, rows_efc_D, rows_friction, latch, rigid_config
        )
    cost_alpha, grad, hess = _func_cone_cost_along_alpha(
        rows_jaref, rows_jv, alpha, rows_efc_D, con_mu, rows_friction, latch, rigid_config
    )
    rows_jaref_alpha = rows_jaref + alpha * rows_jv
    zone, N, T = _func_cone_zone(rows_jaref_alpha, con_mu, rows_friction, latch, rigid_config)
    zone0, N0, T0 = _func_cone_zone(rows_jaref, con_mu, rows_friction, latch, rigid_config)
    cost_diff = gs.qd_float(0.0)
    if zone == zone0:
        if zone == 1:
            dcost_0 = gs.qd_float(0.0)
            d2cost = gs.qd_float(0.0)
            for i_r in qd.static(range(rows_jaref.n)):
                dcost_0 = dcost_0 + rows_efc_D[i_r] * rows_jv[i_r] * rows_jaref[i_r]
                d2cost = d2cost + rows_efc_D[i_r] * rows_jv[i_r] ** 2
            cost_diff = alpha * dcost_0 + alpha**2 * (0.5 * d2cost)
        elif zone == 2:
            Dm = _func_cone_Dm(rows_efc_D[0], con_mu)
            g = N - con_mu * T
            g0 = N0 - con_mu * T0
            cost_diff = 0.5 * Dm * (g - g0) * (g + g0)
    else:
        cost_0, _grad_0, _hess_0 = _func_cone_cost_along_alpha(
            rows_jaref, rows_jv, 0.0, rows_efc_D, con_mu, rows_friction, latch, rigid_config
        )
        cost_diff = cost_alpha - cost_0
    return cost_diff, grad, hess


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
    gap_previous = constraint_state.cone_latch_gap[i_cone, i_b]
    gap = normal_force - latch
    weight = gs.qd_float(1.0)
    if latch < 0.0:
        latch = normal_force
        gap = gs.qd_float(0.0)
    elif gap * gap_previous < 0.0 and qd.abs(gap) >= qd.abs(gap_previous):
        weight = 0.5
    latch = qd.max(latch + weight * gap, 0.0)
    constraint_state.cone_latch[i_cone, i_b] = latch
    constraint_state.cone_latch_gap[i_cone, i_b] = gap
    return latch


@qd.func
def func_cone_update_rows(i_c: int, i_b: int, constraint_state: ConstraintState, rigid_config: qd.template()):
    """Recompute active and efc_force for the rows of the elliptic cone whose head (normal) row is i_c, and return
    the coupled middle-zone cost contribution (0 outside the middle zone).

    The cone rows are one second-order cone (SOC) processed together at the head: bottom-zone rows keep active=True
    so the shared per-row cost/Hessian passes handle them, while middle-zone rows are excluded (active=False) with
    their coupled cost returned here and their coupled Hessian block added in assembly. Shared by every force-update
    path so the cone resolves identically across arms; per-row callers invoke it from the head thread only, keeping
    each row written exactly once (race-free).
    """
    n_rows = qd.static(rigid_config.rows_per_contact)
    rows_efc_D, rows_friction, con_mu, rows_jaref, latch = _func_cone_head_load(
        i_c, i_b, constraint_state, rigid_config
    )
    if qd.static(rigid_config.enable_signorini_contact):
        # The row update is the first pass to read the iterate of the line search, so the latch moves here, once per
        # iteration, before every other pass reads it.
        nef = constraint_state.n_constraints_equality[i_b] + constraint_state.n_constraints_frictionloss[i_b]
        latch = func_relatch_cone(
            (i_c - nef) // n_rows, i_b, qd.max(-rows_efc_D[0] * rows_jaref[0], 0.0), constraint_state
        )
    zone, N, T = _func_cone_zone(rows_jaref, con_mu, rows_friction, latch, rigid_config)
    cost = gs.qd_float(0.0)
    if zone == 0:  # top: inactive
        for i_r in qd.static(range(n_rows)):
            constraint_state.active[i_c + i_r, i_b] = False
            constraint_state.efc_force[i_c + i_r, i_b] = 0.0
    elif zone == 1:  # bottom: plain quadratic on all rows
        for i_r in qd.static(range(n_rows)):
            constraint_state.active[i_c + i_r, i_b] = True
            constraint_state.efc_force[i_c + i_r, i_b] = -rows_jaref[i_r] * rows_efc_D[i_r]
    else:  # middle: cone boundary. Excluded from the per-row cost/Hessian; handled coupled.
        rows_force, cost_middle, _cone_H = _func_cone_middle(
            rows_jaref, rows_efc_D, con_mu, rows_friction, N, T, rigid_config
        )
        for i_r in qd.static(range(n_rows)):
            constraint_state.active[i_c + i_r, i_b] = False
            constraint_state.efc_force[i_c + i_r, i_b] = rows_force[i_r]
        cost = cost_middle
    return cost


@qd.func
def func_is_row_moving(i_c: int, i_b: int, constraint_state: ConstraintState, skip_settled_islands: qd.template()):
    """Whether constraint row i_c belongs to an island still iterating (see improved in IslandState).

    A row coupling no dof belongs to no island and is taken as moving, its update costing nothing. Always True unless
    skip_settled_islands, the gate of the per-iteration passes, which run for an env still iterating: an env holding one
    island then moves as a whole, and the island lookup is spared.
    """
    is_moving = True
    if qd.static(skip_settled_islands):
        if constraint_state.island.n_islands[i_b] > 1:
            i_island = constraint_state.island.constraint_island_idx[i_c, i_b]
            if i_island >= 0:
                is_moving = constraint_state.island.improved[i_island, i_b] != 0
    return is_moving


@qd.func
def func_qfrc_scatter_sparse(i_b: int, constraint_state: ConstraintState, walk_islands: qd.template()):
    """Accumulate qfrc_constraint = J^T @ efc_force of one env by scattering each row over its sparse support.

    The dofs are cleared first. Under walk_islands the rows and dofs are those of the islands still moving, walked
    through the island lists by offset where a list holds consecutive indices (see func_update_constraint_batch).
    """
    n_dofs = constraint_state.qfrc_constraint.shape[0]
    n_groups = 1
    if qd.static(walk_islands):
        n_groups = constraint_state.island.n_islands[i_b]
    for i_group in range(n_groups):
        is_moving = True
        row_lo = 0
        row_hi = constraint_state.n_constraints[i_b]
        row_base = 0
        dof_lo = 0
        dof_hi = n_dofs
        dof_base = 0
        if qd.static(walk_islands):
            is_moving = constraint_state.island.improved[i_group, i_b] != 0
            row_lo = constraint_state.island.constraint_slices.start[i_group, i_b]
            row_hi = row_lo + constraint_state.island.constraint_slices.n[i_group, i_b]
            row_base = func_list_range_start(constraint_state.island.constraint_id, row_lo, row_hi, i_b)
            dof_lo = constraint_state.island.dof_slices.start[i_group, i_b]
            dof_hi = dof_lo + constraint_state.island.dof_slices.n[i_group, i_b]
            dof_base = constraint_state.island.dof_range_start[i_group, i_b]
        if is_moving:
            for i_pos in range(dof_lo, dof_hi):
                i_d = func_list_item(constraint_state.island.dof_id, i_pos, dof_lo, dof_base, i_b)
                constraint_state.qfrc_constraint[i_d, i_b] = gs.qd_float(0.0)
            for i_pos in range(row_lo, row_hi):
                i_c = func_list_item(constraint_state.island.constraint_id, i_pos, row_lo, row_base, i_b)
                for i_d_ in range(constraint_state.jac_n_dofs[i_c, i_b]):
                    i_d = constraint_state.jac_dofs_idx[i_c, i_d_, i_b]
                    constraint_state.qfrc_constraint[i_d, i_b] = (
                        constraint_state.qfrc_constraint[i_d, i_b]
                        + constraint_state.jac[i_c, i_d, i_b] * constraint_state.efc_force[i_c, i_b]
                    )


@qd.func
def func_qfrc_gather_dense(i_b: int, constraint_state: ConstraintState):
    """qfrc_constraint = J^T @ efc_force of one env by gathering every dof over every row."""
    n_dofs = constraint_state.qfrc_constraint.shape[0]
    for i_d in range(n_dofs):
        qfrc_constraint = gs.qd_float(0.0)
        for i_c in range(constraint_state.n_constraints[i_b]):
            qfrc_constraint = (
                qfrc_constraint + constraint_state.jac[i_c, i_d, i_b] * constraint_state.efc_force[i_c, i_b]
            )
        constraint_state.qfrc_constraint[i_d, i_b] = qfrc_constraint


@qd.func
def func_update_constraint_batch(
    i_b: int,
    qacc: qd.Tensor,
    Ma: qd.Tensor,
    cost: qd.Tensor,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
    skip_settled_islands: qd.template() = False,
):
    """Active flags, constraint forces, qfrc_constraint and cost of one env from its current Jaref.

    Under skip_settled_islands the pass walks the rows and dofs of the islands still moving through the island lists
    (constraint_id, dof_id, see IslandState), by offset where a list holds consecutive indices: an island that stands
    still (see improved in IslandState) keeps its values, its Jaref being frozen, and its rows show no flip to the
    incremental factor, whose changed-row scan runs per moving island. The seed leaves it False and walks the env's
    plain ranges, the island labels being resolved after this pass there, and so does every pass of a scene holding one
    island per env (see is_single_island), whose only island is the one still moving. The cost then sums the visited
    rows and dofs, which the iterations read nowhere; only the seed compares costs."""
    n_dofs = constraint_state.qfrc_constraint.shape[0]
    n_con = constraint_state.n_constraints[i_b]
    walk_islands = qd.static(skip_settled_islands and not rigid_config.is_single_island)
    n_groups = 1
    if qd.static(walk_islands):
        n_groups = constraint_state.island.n_islands[i_b]

    cost_i = gs.qd_float(0.0)
    for i_group in range(n_groups):
        is_moving = True
        row_lo = 0
        row_hi = n_con
        row_base = 0
        if qd.static(walk_islands):
            is_moving = constraint_state.island.improved[i_group, i_b] != 0
            row_lo = constraint_state.island.constraint_slices.start[i_group, i_b]
            row_hi = row_lo + constraint_state.island.constraint_slices.n[i_group, i_b]
            row_base = func_list_range_start(constraint_state.island.constraint_id, row_lo, row_hi, i_b)
        if is_moving:
            # Snapshot the previous active set in a separate pass BEFORE any active is recomputed: a coupled
            # elliptic-cone head writes active for its two tangent rows, so capturing prev_active inline (per row, in
            # the recompute loop) would read a tangent row's already-updated value once the head ran first, hiding its
            # flip from the incremental factor's changed-constraint list. Pyramidal rows only write their own active,
            # so they keep the fused inline snapshot below.
            if qd.static(
                rigid_config.solver_type == gs.constraint_solver.Newton and rigid_config.enable_elliptic_friction
            ):
                for i_pos in range(row_lo, row_hi):
                    i_c = func_list_item(constraint_state.island.constraint_id, i_pos, row_lo, row_base, i_b)
                    constraint_state.prev_active[i_c, i_b] = constraint_state.active[i_c, i_b]
            # Beware 'active' does not refer to whether a constraint is active, but rather whether its quadratic cost
            # is active
            for i_pos in range(row_lo, row_hi):
                i_c = func_list_item(constraint_state.island.constraint_id, i_pos, row_lo, row_base, i_b)
                cost_i = cost_i + _func_update_efc_force_body(i_c, i_b, constraint_state, rigid_config)

    # qfrc_constraint = J^T @ efc_force. Each row scatters over its sparse support, its cost following the islands'
    # sizes. A scene holding one island per env gathers every dof over every row, whose loads carry no dependent index.
    if qd.static(rigid_config.is_single_island and not rigid_config.sparse_solve):
        func_qfrc_gather_dense(i_b, constraint_state)
    else:
        func_qfrc_scatter_sparse(i_b, constraint_state, walk_islands)

    # (Mx - Mx') * (x - x') over the dofs, D * (Jx - aref) ** 2 over the rows
    for i_group in range(n_groups):
        is_moving = True
        row_lo = 0
        row_hi = n_con
        row_base = 0
        dof_lo = 0
        dof_hi = n_dofs
        dof_base = 0
        if qd.static(walk_islands):
            is_moving = constraint_state.island.improved[i_group, i_b] != 0
            row_lo = constraint_state.island.constraint_slices.start[i_group, i_b]
            row_hi = row_lo + constraint_state.island.constraint_slices.n[i_group, i_b]
            row_base = func_list_range_start(constraint_state.island.constraint_id, row_lo, row_hi, i_b)
            dof_lo = constraint_state.island.dof_slices.start[i_group, i_b]
            dof_hi = dof_lo + constraint_state.island.dof_slices.n[i_group, i_b]
            dof_base = constraint_state.island.dof_range_start[i_group, i_b]
        if is_moving:
            for i_pos in range(dof_lo, dof_hi):
                i_d = func_list_item(constraint_state.island.dof_id, i_pos, dof_lo, dof_base, i_b)
                cost_i = cost_i + 0.5 * (Ma[i_d, i_b] - dyn_state.dofs.qf_smooth[i_d, i_b]) * (
                    qacc[i_d, i_b] - dyn_state.dofs.acc_smooth[i_d, i_b]
                )
            for i_pos in range(row_lo, row_hi):
                i_c = func_list_item(constraint_state.island.constraint_id, i_pos, row_lo, row_base, i_b)
                cost_i = cost_i + 0.5 * (
                    constraint_state.Jaref[i_c, i_b] ** 2
                    * constraint_state.efc_D[i_c, i_b]
                    * constraint_state.active[i_c, i_b]
                )

    cost[i_b] = cost_i


@qd.func
def _func_update_efc_force_body(i_c: int, i_b: int, constraint_state: ConstraintState, rigid_config: qd.template()):
    """Update active and efc_force of one (constraint, env) pair from its Jaref and return the row's extra cost.

    The extra cost is what the row adds beyond its quadratic term: the coupled cost of an elliptic cone resolved at its
    head row, the friction-loss cost of a frictionloss row, zero otherwise. The cooperative path discards it and
    recomputes the cost in _func_update_cost_coop together with the quadratic term, which spares the kernels an
    exchange of cost terms.
    """
    ne = constraint_state.n_constraints_equality[i_b]
    nef = ne + constraint_state.n_constraints_frictionloss[i_b]
    ncone = nef
    if qd.static(rigid_config.enable_elliptic_friction):
        ncone = ncone + constraint_state.n_constraints_cone[i_b]

    cost = gs.qd_float(0.0)
    if qd.static(rigid_config.enable_elliptic_friction) and (nef <= i_c and i_c < ncone):
        # Elliptic cone contact: the coupled rows are resolved at the head row, which also writes the friction rows, so
        # each row is written exactly once whether the rows run on one thread or one thread each.
        if (i_c - nef) % qd.static(rigid_config.rows_per_contact) == 0:
            cost = func_cone_update_rows(i_c, i_b, constraint_state, rigid_config)
    else:
        if qd.static(
            rigid_config.solver_type == gs.constraint_solver.Newton and not rigid_config.enable_elliptic_friction
        ):
            constraint_state.prev_active[i_c, i_b] = constraint_state.active[i_c, i_b]
        constraint_state.active[i_c, i_b] = True
        floss_force = gs.qd_float(0.0)
        if ne <= i_c and i_c < nef:
            f = constraint_state.efc_frictionloss[i_c, i_b]
            r = constraint_state.diag[i_c, i_b]
            rf = r * f
            linear_neg = constraint_state.Jaref[i_c, i_b] <= -rf
            linear_pos = constraint_state.Jaref[i_c, i_b] >= rf
            constraint_state.active[i_c, i_b] = not (linear_neg or linear_pos)
            floss_force = linear_neg * f + linear_pos * -f
            cost = linear_neg * f * (-0.5 * rf - constraint_state.Jaref[i_c, i_b])
            cost = cost + linear_pos * f * (-0.5 * rf + constraint_state.Jaref[i_c, i_b])
        elif nef <= i_c:
            constraint_state.active[i_c, i_b] = constraint_state.Jaref[i_c, i_b] < 0

        constraint_state.efc_force[i_c, i_b] = floss_force + (
            -constraint_state.Jaref[i_c, i_b] * constraint_state.efc_D[i_c, i_b] * constraint_state.active[i_c, i_b]
        )
    return cost


@qd.func
def _func_update_efc_force(constraint_state: ConstraintState, rigid_config: qd.template()):
    """Compute active and efc_force for every (constraint, env) with one thread per pair (qd.ndrange-parallel).

    Iteration order picks the coalesced ndrange under each layout: under transposed jac/Jaref/efc_force, lanes vary
    i_c so adjacent reads of the flipped per-constraint tensors stride 1; under canonical, lanes vary i_b.
    """
    len_constraints = constraint_state.active.shape[0]
    _B = constraint_state.grad.shape[1]

    # Snapshot prev_active in its own parallel pass so every row is captured before any active recompute: the cone head
    # thread rewrites its two tangent rows' active, which would otherwise race the tangent threads capturing
    # prev_active. Pyramidal threads only write their own row, so they snapshot inline in the body (no extra pass).
    if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton and rigid_config.enable_elliptic_friction):
        qd.loop_config(name="snapshot_prev_active", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_c, i_b in qd.ndrange(
            len_constraints, _B, axes=qd.static((1, 0) if rigid_config.constraint_layout_batch_first else None)
        ):
            if i_c < constraint_state.n_constraints[i_b]:
                constraint_state.prev_active[i_c, i_b] = constraint_state.active[i_c, i_b]

    # On the cooperative path, one block per env strides its rows (see _func_update_constraint_forces in
    # solver_breakdown.py).
    if qd.static(rigid_config.enable_cooperative_constraint_kernels):
        BLOCK_DIM = qd.static(32)
        qd.loop_config(name="update_constraint_forces", block_dim=BLOCK_DIM)
        for i_flat in range(_B * BLOCK_DIM):
            tid = i_flat % BLOCK_DIM
            i_b = i_flat // BLOCK_DIM
            n_con = constraint_state.n_constraints[i_b]
            for i_chunk_ in range((n_con + BLOCK_DIM - 1) // BLOCK_DIM):
                i_c = i_chunk_ * BLOCK_DIM + tid
                if i_c < n_con:
                    _func_update_efc_force_body(i_c, i_b, constraint_state, rigid_config)
    else:
        qd.loop_config(name="update_constraint_forces", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_c, i_b in qd.ndrange(
            len_constraints, _B, axes=qd.static((1, 0) if rigid_config.constraint_layout_batch_first else None)
        ):
            if i_c < constraint_state.n_constraints[i_b]:
                _func_update_efc_force_body(i_c, i_b, constraint_state, rigid_config)


@qd.func
def _func_update_qfrc_constraint_coop(constraint_state: ConstraintState):
    """Compute qfrc_constraint = J^T @ efc_force with one thread per (dof, env), adjacent lanes varying the dof.

    The lanes of a warp then read consecutive dofs of every row of the batch-first Jacobian (see jac_layout in
    constraint/data.py), and each sums the rows of its env in order.
    """
    qd.loop_config(name="update_constraint_qfrc")
    for i_d, i_b in qd.ndrange(*constraint_state.qfrc_constraint.shape, axes=(1, 0)):
        qfrc = gs.qd_float(0.0)
        for i_c in range(constraint_state.n_constraints[i_b]):
            qfrc = qfrc + constraint_state.jac[i_c, i_d, i_b] * constraint_state.efc_force[i_c, i_b]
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

    Inner loop over dofs (lanes stride i_d): DOF-vec family is canonical (n_dofs, _B) so reads here are *not*
    coalesced under the flipped layout, but the working set is small enough to live in cache. Inner loop over
    constraints (lanes stride i_c): coalesced under flipped Jaref/efc_D/active. One reduce_all_add_tiled per scalar at
    the end.
    """
    _B = constraint_state.grad.shape[1]
    _K = qd.static(32)

    qd.loop_config(name="update_constraint_cost", block_dim=_K)
    for i_flat in range(_B * _K):
        tid = i_flat % _K
        i_b = i_flat // _K
        n_dofs = constraint_state.qfrc_constraint.shape[0]
        ne = constraint_state.n_constraints_equality[i_b]
        nef = ne + constraint_state.n_constraints_frictionloss[i_b]
        ncone = nef
        if qd.static(rigid_config.enable_elliptic_friction):
            ncone = ncone + constraint_state.n_constraints_cone[i_b]
        n_con = constraint_state.n_constraints[i_b]

        cost_i = gs.qd_float(0.0)

        i_d = tid
        while i_d < n_dofs:
            v = (
                0.5
                * (Ma[i_d, i_b] - dyn_state.dofs.qf_smooth[i_d, i_b])
                * (qacc[i_d, i_b] - dyn_state.dofs.acc_smooth[i_d, i_b])
            )
            cost_i = cost_i + v
            i_d = i_d + _K

        i_c = tid
        while i_c < n_con:
            Jaref_c = constraint_state.Jaref[i_c, i_b]
            cost_i = cost_i + 0.5 * (
                Jaref_c * Jaref_c * constraint_state.efc_D[i_c, i_b] * constraint_state.active[i_c, i_b]
            )
            if ne <= i_c and i_c < nef:
                f = constraint_state.efc_frictionloss[i_c, i_b]
                r = constraint_state.diag[i_c, i_b]
                rf = r * f
                linear_neg = Jaref_c <= -rf
                linear_pos = Jaref_c >= rf
                cost_i = cost_i + linear_neg * f * (-0.5 * rf - Jaref_c) + linear_pos * f * (-0.5 * rf + Jaref_c)
            if qd.static(rigid_config.enable_elliptic_friction) and (
                nef <= i_c and i_c < ncone and (i_c - nef) % qd.static(rigid_config.rows_per_contact) == 0
            ):
                # Middle-zone cone: add the coupled cost at the head only (per-row quadratics of bottom-zone rows are
                # covered by the active-masked term above; top/middle rows are inactive there).
                cost_i = cost_i + func_cone_middle_cost(i_c, i_b, constraint_state, rigid_config)
            i_c = i_c + _K

        cost_i = su.qd_block_sum(cost_i)

        if tid == 0:
            cost[i_b] = cost_i


@qd.func
def func_update_constraint(
    qacc: qd.Tensor,
    Ma: qd.Tensor,
    cost: qd.Tensor,
    dyn_state: DynState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    """Compute active / efc_force / qfrc_constraint / cost.

    Under ``enable_cooperative_constraint_kernels=True`` we run three sub-kernels (``_func_update_efc_force``,
    ``_func_update_qfrc_constraint_coop``, ``_func_update_cost_coop``) so per-constraint reads/writes coalesce against
    the batch-first jac and Tier-1 constraint-state tensors. Under canonical we keep the original 1-thread-per-env loop
    (bit-identical to the previous code path). The transpose heuristic disables the flip entirely under sparse_solve,
    so sparse runs always take the canonical path here.
    """
    if qd.static(rigid_config.enable_cooperative_constraint_kernels):
        _func_update_efc_force(constraint_state, rigid_config)
        _func_update_qfrc_constraint_coop(constraint_state)
        _func_update_cost_coop(qacc, Ma, cost, dyn_state, constraint_state, rigid_config)
    else:
        _B = constraint_state.jac.shape[2]
        qd.loop_config(name="update_constraint", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
        for i_b in range(_B):
            func_update_constraint_batch(i_b, qacc, Ma, cost, dyn_state, constraint_state, rigid_config)


@qd.func
def func_update_gradient_batch(
    i_b: int, dyn_state: DynState, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Gradient of every island of one env that still iterates and its Newton direction Mgrad through the island's
    factor. The dofs are walked through the island list by offset where it holds consecutive indices, and over the
    env's plain range in a scene holding one island per env (see is_single_island).
    """
    n_dofs = constraint_state.grad.shape[0]
    for i_island in range(constraint_state.island.n_islands[i_b]):
        dof_lo = 0
        dof_hi = n_dofs
        dof_base = 0
        if qd.static(not rigid_config.is_single_island):
            dof_lo = constraint_state.island.dof_slices.start[i_island, i_b]
            dof_hi = dof_lo + constraint_state.island.dof_slices.n[i_island, i_b]
            dof_base = constraint_state.island.dof_range_start[i_island, i_b]
        if constraint_state.island.improved[i_island, i_b]:
            for i_pos in range(dof_lo, dof_hi):
                i_d = func_list_item(constraint_state.island.dof_id, i_pos, dof_lo, dof_base, i_b)
                # dofs.force holds the smooth force only where the forward dynamics ran this step: a body woken at the
                # island build (see func_build_islands) still carries the total force of its last solve there.
                constraint_state.grad[i_d, i_b] = (
                    constraint_state.Ma[i_d, i_b]
                    - dyn_state.dofs.qf_smooth[i_d, i_b]
                    - constraint_state.qfrc_constraint[i_d, i_b]
                )
    if qd.static(rigid_config.solver_type == gs.constraint_solver.CG):
        func_solve_mass_batch(i_b, constraint_state.grad, constraint_state.Mgrad, dyn_state, rigid_info, rigid_config)
    if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
        for i_island in range(constraint_state.island.n_islands[i_b]):
            if constraint_state.island.improved[i_island, i_b]:
                func_cholesky_solve_batch(
                    i_b, i_island, constraint_state.grad, constraint_state.Mgrad, constraint_state, rigid_config
                )


@qd.func
def func_update_gradient_no_solve(dyn_state: DynState, constraint_state: ConstraintState, rigid_config: qd.template()):
    """Compute the gradient only (no Cholesky solve), used with a fused factor+solve that consumes grad directly.

    Under enable_cooperative_constraint_kernels the ndrange is swapped so adjacent lanes vary i_d - 3 of 4 in-loop
    accesses (grad, Ma, qfrc_constraint) are DOF-vec flipped; only dyn_state.dofs.force stays canonical.
    """
    qd.loop_config(name="update_gradient_no_solve", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_d, i_b in qd.ndrange(
        *constraint_state.grad.shape,
        axes=qd.static((1, 0) if rigid_config.enable_cooperative_constraint_kernels else None),
    ):
        if constraint_state.n_constraints[i_b] > 0 and constraint_state.improved[i_b]:
            # The gradient of an island standing still is kept (see improved in IslandState)
            i_island = constraint_state.island.dofs_island_idx[i_d, i_b]
            if constraint_state.island.improved[i_island, i_b]:
                constraint_state.grad[i_d, i_b] = (
                    constraint_state.Ma[i_d, i_b]
                    - dyn_state.dofs.qf_smooth[i_d, i_b]
                    - constraint_state.qfrc_constraint[i_d, i_b]
                )


@qd.func
def func_update_gradient(
    dyn_state: DynState, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Compute the gradient of every env and its solve (Mgrad = H^-1 grad for Newton, M^-1 grad for CG), one
    thread per env."""
    _B = constraint_state.jac.shape[2]

    qd.loop_config(name="update_gradient", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL, block_dim=32)
    for i_b in range(_B):
        func_update_gradient_batch(i_b, dyn_state, constraint_state, rigid_info, rigid_config)


@qd.func
def initialize_Jaref(qacc: qd.Tensor, constraint_state: ConstraintState, rigid_config: qd.template()):
    if qd.static(rigid_config.parallel_init):
        _initialize_Jaref_parallel(qacc, constraint_state, rigid_config)
    else:
        _initialize_Jaref_per_env(qacc, constraint_state, rigid_config)


@qd.func
def _initialize_Jaref_body(i_c: int, i_b: int, qacc: qd.template(), constraint_state: ConstraintState):
    Jaref = -constraint_state.aref[i_c, i_b]
    for i_d_ in range(constraint_state.jac_n_dofs[i_c, i_b]):
        i_d = constraint_state.jac_dofs_idx[i_c, i_d_, i_b]
        Jaref = Jaref + constraint_state.jac[i_c, i_d, i_b] * qacc[i_d, i_b]
    constraint_state.Jaref[i_c, i_b] = Jaref


@qd.func
def _initialize_Jaref_per_env(qacc: qd.template(), constraint_state: ConstraintState, rigid_config: qd.template()):
    _B = constraint_state.jac.shape[2]

    qd.loop_config(name="init_jaref", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(_B):
        for i_c in range(constraint_state.n_constraints[i_b]):
            _initialize_Jaref_body(i_c, i_b, qacc, constraint_state)


@qd.func
def _initialize_Jaref_parallel(qacc: qd.template(), constraint_state: ConstraintState, rigid_config: qd.template()):
    """Initialize Jaref = J @ qacc, parallelised over (constraint, env)."""
    _B = constraint_state.jac.shape[2]

    # Lanes vary the stride-1 axis of jac so jac loads coalesce: i_c under the flipped layout, i_b under canonical. On
    # the cooperative path, one block per env strides its rows (see _func_update_constraint_forces in
    # solver_breakdown.py).
    if qd.static(rigid_config.enable_cooperative_constraint_kernels):
        BLOCK_DIM = qd.static(32)
        qd.loop_config(name="init_jaref_parallel", block_dim=BLOCK_DIM)
        for i_flat in range(_B * BLOCK_DIM):
            tid = i_flat % BLOCK_DIM
            i_b = i_flat // BLOCK_DIM
            n_con = constraint_state.n_constraints[i_b]
            for i_chunk_ in range((n_con + BLOCK_DIM - 1) // BLOCK_DIM):
                i_c = i_chunk_ * BLOCK_DIM + tid
                if i_c < n_con:
                    _initialize_Jaref_body(i_c, i_b, qacc, constraint_state)
    else:
        qd.loop_config(name="init_jaref_parallel", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_c, i_b in qd.ndrange(
            *constraint_state.Jaref.shape,
            axes=qd.static((1, 0) if rigid_config.constraint_layout_batch_first else None),
        ):
            if i_c < constraint_state.n_constraints[i_b]:
                _initialize_Jaref_body(i_c, i_b, qacc, constraint_state)


@qd.func
def initialize_Ma(Ma: qd.Tensor, qacc: qd.Tensor, rigid_info: RigidInfo, rigid_config: qd.template()):
    # Flipped mass_mat layout=(2,1,0): physical (_B, n_dofs, n_dofs) with i_d1 stride-1. Make i_d1 the innermost
    # ndrange axis so adjacent lanes vary i_d1 -> coalesced reads of mass_mat[i_d1, i_d2, i_b]. qacc[i_d2, i_b] is
    # constant within the warp -> broadcast load.
    qd.loop_config(name="init_ma", serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_d1, i_b in qd.ndrange(
        *qacc.shape, axes=qd.static((1, 0) if rigid_config.constraint_layout_batch_first else None)
    ):
        Ma_ = gs.qd_float(0.0)
        # Mass couples only DOFs within the same kinematic-tree block, so restrict to i_d1's block (cross-block is
        # zero).
        for i_d2 in range(rigid_info.dofs_mass_block_start[i_d1], rigid_info.dofs_mass_block_end[i_d1]):
            Ma_ = Ma_ + rigid_info.mass_mat[i_d1, i_d2, i_b] * qacc[i_d2, i_b]
        Ma[i_d1, i_b] = Ma_


# ======================================================= Core ========================================================


@qd.kernel(fastcache=True)
def func_solve_init(
    dyn_state: DynState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    keep_qacc: qd.template(),
    write_L: bool,
):
    # keep_qacc starts the solve from qacc as it stands, the solution a replay restores (see func_solve_body_replay).
    # write_L is the one thing the two solve arms ask differently of this init, at runtime so that the kernel compiles
    # once for both: the monolith reads L back from nt_H in its incremental iterations, so its seed persists the
    # factor there, while the decomposed graph maintains the assembled Hessian in nt_H and re-factors every iteration.
    _B = dyn_state.dofs.acc_smooth.shape[1]
    n_dofs = dyn_state.dofs.acc_smooth.shape[0]

    if qd.static(rigid_config.enable_signorini_contact):
        # The first row update of the solve seeds every latch, see func_relatch_cone.
        qd.loop_config(name="reset_cone_latches", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_cone, i_b in qd.ndrange(
            *constraint_state.cone_latch.shape, axes=qd.static(eoa(constraint_state.cone_latch))
        ):
            constraint_state.cone_latch[i_cone, i_b] = -1.0

    # The island partition itself (links_island_idx / dof_id) is built earlier, in add_inequality_constraints, before
    # the contact constraints are assembled; grouping the constraints by island needs the assembled jac alone, so it
    # runs first, ahead of the starting point, which follows the constraints of each island, and of every per-island
    # consumer below: by the lanes of the env's block where the cooperative kernels run, serially otherwise.
    if qd.static(rigid_config.enable_cooperative_constraint_kernels):
        _K = qd.static(32)
        qd.loop_config(name="init_improved", block_dim=_K)
        for i_flat in range(_B * _K):
            tid = i_flat % _K
            i_b = i_flat // _K
            sh_chunk = qd.simt.block.SharedArray((_K,), gs.qd_int)
            if tid == 0:
                constraint_state.improved[i_b] = constraint_state.n_constraints[i_b] > 0
            func_group_constraints_by_island_coop(i_b, tid, sh_chunk, constraint_state, rigid_config)
    else:
        qd.loop_config(name="init_improved", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
        for i_b in qd.ndrange(_B):
            constraint_state.improved[i_b] = constraint_state.n_constraints[i_b] > 0
            func_group_constraints_by_island(i_b, constraint_state, rigid_config)

    if qd.static(keep_qacc):
        initialize_Ma(constraint_state.Ma, constraint_state.qacc, rigid_info, rigid_config)
    elif qd.static(rigid_config.enable_mujoco_compatibility):
        # Compute cost for warmstart state (i.e. acceleration at previous timestep)
        initialize_Ma(constraint_state.Ma_ws, constraint_state.qacc_ws, rigid_info, rigid_config)

        initialize_Jaref(constraint_state.qacc_ws, constraint_state, rigid_config)
        func_update_constraint(
            constraint_state.qacc_ws,
            constraint_state.Ma_ws,
            constraint_state.cost_ws,
            dyn_state,
            constraint_state,
            rigid_config,
        )

        # Compute cost for current state (assuming constraint-free acceleration)
        initialize_Ma(constraint_state.Ma, dyn_state.dofs.acc_smooth, rigid_info, rigid_config)

        initialize_Jaref(dyn_state.dofs.acc_smooth, constraint_state, rigid_config)
        func_update_constraint(
            dyn_state.dofs.acc_smooth,
            constraint_state.Ma,
            constraint_state.cost,
            dyn_state,
            constraint_state,
            rigid_config,
        )

        # Pick the best starting point between current state and warmstart, an island free of constraints taking its
        # unconstrained acceleration, see below
        qd.loop_config(name="solve_init_pick_warmstart", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_d, i_b in qd.ndrange(n_dofs, _B, axes=qd.static(eoa(constraint_state.qacc))):
            i_island = constraint_state.island.dofs_island_idx[i_d, i_b]
            is_constrained = False
            if i_island >= 0:
                is_constrained = constraint_state.island.constraint_slices.n[i_island, i_b] > 0
            if is_constrained and constraint_state.cost_ws[i_b] < constraint_state.cost[i_b]:
                constraint_state.qacc[i_d, i_b] = constraint_state.qacc_ws[i_d, i_b]
                constraint_state.Ma[i_d, i_b] = constraint_state.Ma_ws[i_d, i_b]
            else:
                constraint_state.qacc[i_d, i_b] = dyn_state.dofs.acc_smooth[i_d, i_b]
    else:
        # Always initialize from warmstart.
        # Under the DOF-vec flip, both qacc and qacc_ws are env-leading; swap the ndrange so adjacent lanes vary i_d
        # to coalesce those writes/reads. The dofs_state.acc_smooth read remains canonical (small per-env working
        # set, dominated by the qacc write).
        qd.loop_config(name="from_warmstart", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_d, i_b in qd.ndrange(
            n_dofs, _B, axes=qd.static((1, 0) if rigid_config.constraint_layout_batch_first else None)
        ):
            # An island free of constraints starts from its unconstrained acceleration, which solves it exactly, so it
            # never iterates, whatever constrains the other islands of the env.
            i_island = constraint_state.island.dofs_island_idx[i_d, i_b]
            is_constrained = False
            if i_island >= 0:
                is_constrained = constraint_state.island.constraint_slices.n[i_island, i_b] > 0
            if is_constrained and constraint_state.is_warmstart[i_b]:
                constraint_state.qacc[i_d, i_b] = constraint_state.qacc_ws[i_d, i_b]
            else:
                constraint_state.qacc[i_d, i_b] = dyn_state.dofs.acc_smooth[i_d, i_b]

        initialize_Ma(constraint_state.Ma, constraint_state.qacc, rigid_info, rigid_config)

    # Initialize solver accordingly
    initialize_Jaref(constraint_state.qacc, constraint_state, rigid_config)
    func_update_constraint(
        constraint_state.qacc, constraint_state.Ma, constraint_state.cost, dyn_state, constraint_state, rigid_config
    )

    constraint_state.solver_iter_counter[()] = 0
    # The decomposed graph iterates while its counter is positive (see _kernel_solve_graph in solver_breakdown.py)
    constraint_state.graph_counter[()] = rigid_info.iterations[None]

    if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton and rigid_config.enable_tiled_island_seed):
        # The tiled seed: every island's Hessian block assembled into nt_H, then factored and solved in its shared
        # tile, the same barrier-free factor the decomposed graph runs every iteration. The factor reads nt_H without
        # consuming it, so the graph starts from the assembled Hessian and maintains it from its first iteration on
        # (see _kernel_solve_graph), the coupled elliptic-cone block bracketed around the factor as the graph does. The
        # monolith keeps the cone in the L it persists, so the removal runs for the graph's seed alone.
        func_island_hessian_assemble_all(constraint_state, rigid_info, rigid_config)
        func_wrap_cone_hessian(constraint_state, rigid_config, is_removal=False, is_enabled=True)
        if qd.static(not rigid_config.has_scalar_seed_factor):
            func_update_gradient_no_solve(dyn_state, constraint_state, rigid_config)
            func_island_tiled_factor_solve_all(constraint_state, rigid_info, rigid_config, write_L)
            func_wrap_cone_hessian(constraint_state, rigid_config, is_removal=True, is_enabled=not write_L)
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
            func_hessian_and_cholesky_factor_direct(constraint_state, rigid_info, rigid_config, compute_envelope=True)

        if qd.static(not rigid_config.has_per_env_solve_seed):
            # Initial gradient (Mgrad = H^-1 grad for Newton, grad for CG), the decomposed arm's first search direction
            func_update_gradient(dyn_state, constraint_state, rigid_info, rigid_config)

    qd.loop_config(name="assign_search", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_d, i_b in qd.ndrange(
        n_dofs, _B, axes=qd.static((1, 0) if rigid_config.constraint_layout_batch_first else None)
    ):
        constraint_state.search[i_d, i_b] = -constraint_state.Mgrad[i_d, i_b]

    if qd.static(
        not rigid_config.requires_grad
        and not rigid_config.enable_mujoco_compatibility
        and not rigid_config.has_per_env_solve_seed
    ):
        # The certificate consumes the seed gradient, so the per-env seed certifies on its own (see
        # func_solve_seed_batch). The differentiable path keeps its full iteration trace.
        # TODO: Remove the MuJoCo compatibility gate once on MuJoCo 3.11, which carries this criterion natively.
        if qd.static(rigid_config.enable_cooperative_constraint_kernels):
            _K = qd.static(32)
            qd.loop_config(name="certify_converged", block_dim=_K)
            for i_flat in range(_B * _K):
                tid = i_flat % _K
                i_b = i_flat // _K
                if constraint_state.n_constraints[i_b] > 0:
                    improved = False
                    if qd.static(rigid_config.is_single_island):
                        improved = linesearch.func_exit_single_island(
                            i_b, tid, _K, constraint_state, rigid_info, rigid_config, is_coop=True, certify=True
                        )
                    else:
                        sh_acc = qd.simt.block.SharedArray((7 * _K,), gs.qd_float)
                        sh_pending = qd.simt.block.SharedArray((_K,), gs.qd_int)
                        sh_alpha = qd.simt.block.SharedArray((_K,), gs.qd_float)
                        improved = linesearch.func_exit_islands_coop(
                            i_b,
                            tid,
                            sh_acc,
                            sh_pending,
                            sh_alpha,
                            constraint_state,
                            rigid_info,
                            rigid_config,
                            certify=True,
                        )
                    if tid == 0:
                        constraint_state.improved[i_b] = improved
        else:
            qd.loop_config(name="certify_converged", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
            for i_b in qd.ndrange(_B):
                if constraint_state.n_constraints[i_b] > 0:
                    constraint_state.improved[i_b] = linesearch.func_exit_islands_serial(
                        i_b, constraint_state, rigid_info, rigid_config, certify=True
                    )

    if qd.static(rigid_config.has_per_env_solve_seed):
        # A fully-asleep env has no awake DOF to move, so its solve is a no-op that neither arm iterates.
        qd.loop_config(name="solve_seed", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL, block_dim=32)
        for i_b in range(_B):
            has_awake_work = constraint_state.n_constraints[i_b] > 0
            if qd.static(rigid_config.use_hibernation):
                has_awake_work = has_awake_work and rigid_info.n_awake_dofs[i_b] > 0
            if has_awake_work:
                func_solve_seed_batch(i_b, dyn_state, constraint_state, rigid_info, rigid_config)
            else:
                constraint_state.improved[i_b] = False

    # An island free of constraints starts from its unconstrained acceleration, its exact solution, so it stands still
    # from the seed on, the seed having factored its block for the backward pass.
    qd.loop_config(name="settle_free_islands", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(_B):
        is_improved_any = False
        for i_island in range(constraint_state.island.n_islands[i_b]):
            if constraint_state.island.constraint_slices.n[i_island, i_b] == 0:
                constraint_state.island.improved[i_island, i_b] = False
            if constraint_state.island.improved[i_island, i_b]:
                is_improved_any = True
        if not is_improved_any:
            constraint_state.improved[i_b] = False


@qd.func
def func_solve_iter(
    i_b: int, dyn_state: DynState, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """One Newton / CG iteration of one env, every pass confined to the islands still iterating.

    The iteration runs the line search and step, the constraint update, the Hessian factor, the gradient, the exit test
    and the next search direction. A converged island stands still and costs nothing while the others iterate on (see
    improved in IslandState). The line search and the exit test run per island in lockstep (see linesearch.py), each
    island holding its own direction, step and convergence state.
    """
    constraint_state.improved[i_b] = linesearch.func_linesearch_islands_serial(
        i_b, dyn_state, constraint_state, rigid_info, rigid_config
    )

    if constraint_state.improved[i_b]:
        func_update_constraint_batch(
            i_b,
            constraint_state.qacc,
            constraint_state.Ma,
            constraint_state.cost,
            dyn_state,
            constraint_state,
            rigid_config,
            skip_settled_islands=True,
        )

        if qd.static(rigid_config.solver_type == gs.constraint_solver.Newton):
            # Within a step jac, M and efc_D are fixed, so H = M + J.T diag(D active) J depends only on the active mask;
            # the linesearch only moves qacc, never H. func_solve_init already seeded the factor (nt_H holds L for the
            # seed's active set, and update_constraint above set prev_active to it), so every iteration maintains it
            # by a rank-1 update/downdate per row that flipped active, a degenerate downdate falling back to a direct
            # refactor of the island. The CPU skyline path also refactors an island directly where the flips outnumber
            # what its envelope makes cheaper to update (see func_factor_island_incremental_or_direct).
            if qd.static(rigid_config.enable_signorini_contact):
                # A damped update leaves the latch off the normal force of the residuals the incremental update
                # reconstructs the previous disc block from, so the factor is rebuilt.
                func_hessian_and_cholesky_factor_direct_batch(i_b, constraint_state, rigid_info, rigid_config)
            elif qd.static(rigid_config.sparse_solve):
                for i_island in range(constraint_state.island.n_islands[i_b]):
                    if constraint_state.island.improved[i_island, i_b]:
                        func_factor_island_incremental_or_direct(
                            i_b, i_island, constraint_state, rigid_info, rigid_config
                        )
            else:
                func_hessian_and_cholesky_factor_incremental_batch(i_b, constraint_state, rigid_info, rigid_config)

        func_update_gradient_batch(i_b, dyn_state, constraint_state, rigid_info, rigid_config)

        constraint_state.improved[i_b] = linesearch.func_exit_islands_serial(
            i_b, constraint_state, rigid_info, rigid_config, certify=False
        )


@qd.func
def func_solve_seed_batch(
    i_b: int, dyn_state: DynState, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Seed the Newton solve of one env with its Hessian factor, its gradient, its first search direction and its
    convergence certificate.

    func_solve_init runs it one env per thread, for both solve arms, where the solve is seeded per env (see
    has_per_env_solve_seed in rigid/data.py). The Hessian block of the env is already assembled into nt_H where the
    tiled seed is on (see has_scalar_seed_factor), so only its factor remains to compute there.
    """
    n_dofs = constraint_state.qacc.shape[0]

    if qd.static(rigid_config.enable_tiled_island_seed):
        func_hessian_and_cholesky_factor_direct_island(
            i_b, 0, constraint_state, rigid_info, rigid_config, is_hessian_assembled=True
        )
    else:
        func_hessian_and_cholesky_factor_direct_batch(
            i_b, constraint_state, rigid_info, rigid_config, compute_envelope=True
        )
    func_update_gradient_batch(i_b, dyn_state, constraint_state, rigid_info, rigid_config)
    for i_d in range(n_dofs):
        constraint_state.search[i_d, i_b] = -constraint_state.Mgrad[i_d, i_b]
    if qd.static(not rigid_config.requires_grad and not rigid_config.enable_mujoco_compatibility):
        # Certificate gating: see func_solve_init.
        constraint_state.improved[i_b] = linesearch.func_exit_islands_serial(
            i_b, constraint_state, rigid_info, rigid_config, certify=True
        )


def _get_config(*args, **kwargs):
    # Positional index of rigid_config in func_solve_body's signature.
    return args[4] if len(args) > 4 else kwargs["rigid_config"]


def _get_geometry_hash(dyn_state, constraint_state, dyn_info, rigid_info, rigid_config, _n_iterations):
    # The dispatcher keeps the key of every geometry it has timed for the lifetime of the process, so the key must hold
    # no reference to the solver data, which would outlive the scene otherwise.
    return hash((constraint_state.jac.shape, rigid_config, _n_iterations))


def func_solve_body_replay(dyn_state, constraint_state, dyn_info, rigid_info, rigid_config, _n_iterations):
    """
    Rebuild the solve at the solution it found, which the replay of a step restores, without searching for it.

    The init factors the Hessian there, which is all the backward pass of the solve reads.
    """
    func_solve_init(dyn_state, constraint_state, rigid_info, rigid_config, keep_qacc=True, write_L=True)


# The replay of a step restores the solution of the solve rather than searching for it again (see replayed_by)
@replayed_by(func_solve_body_replay, outputs=("constraint_state.qacc",))
@qd.perf_dispatch(
    get_geometry_hash=_get_geometry_hash,
    first_warmup=1,
    warmup=0,
    active=2,
    repeat_after_count=300,
    repeat_after_seconds=0,
)
def func_solve_body(
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    _n_iterations: int,
) -> None: ...


@qd.kernel(fastcache=True)
def _kernel_solve_monolith(
    dyn_state: DynState, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template()
):
    _B = constraint_state.grad.shape[1]

    # The monolith arm solves each env whole (32 envs packed per warp); islands change only the per-env factor's block
    # structure, handled inside func_solve_iter, not the iteration scheme. Per-island parallelism is the decomposed
    # arm's job, so there is no separate island body here - ON and OFF run the identical packed-env solve.
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL, block_dim=32)
    for i_b in range(_B):
        # A fully-asleep env has no awake DOF to move, so its Newton solve is a no-op. Skip the whole iteration loop
        # so step time tracks the awake set, not the total body count.
        has_awake_work = constraint_state.n_constraints[i_b] > 0
        if qd.static(rigid_config.use_hibernation):
            has_awake_work = has_awake_work and rigid_info.n_awake_dofs[i_b] > 0
        if has_awake_work:
            for it in range(rigid_info.iterations[None]):
                # Checked at the top so a solve certified converged on its seed runs zero iterations.
                if not constraint_state.improved[i_b]:
                    break
                func_solve_iter(i_b, dyn_state, constraint_state, rigid_info, rigid_config)
        else:
            constraint_state.improved[i_b] = False


@func_solve_body.register(
    # Runs whenever the decomposed arm is not specifically preferred. Solves each env whole with 32 envs packed per
    # warp; islands only reshape the per-env factor into block-diagonal blocks, they do not change the solve scheme.
    is_compatible=lambda *args, **kwargs: _get_config(*args, **kwargs).prefer_decomposed_solver != 1
)
def func_solve_body_monolith(dyn_state, constraint_state, dyn_info, rigid_info, rigid_config, _n_iterations):
    # This entrypoint statically IS the monolith arm, so it owns its init: func_solve_init groups the constraints by
    # island, factors (persisting L in nt_H for the incremental iterations) and seeds the gradient the packed-env body
    # consumes, then the solve kernel runs. Keeping the init inside the entrypoint (rather than in resolve, before the
    # dispatch) is what lets each arm declare its own init behavior - the dispatcher may run a different arm on the next
    # step during autotuning.
    func_solve_init(dyn_state, constraint_state, rigid_info, rigid_config, keep_qacc=False, write_L=True)
    _kernel_solve_monolith(dyn_state, constraint_state, rigid_info, rigid_config)


# =====================================================================================================================
# ==================================================== Finalization ===================================================
# =====================================================================================================================


@qd.func
def func_contact_constraint_wrench(
    i_c: int,
    i_b: int,
    n_first_contact: int,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    rigid_config: qd.template(),
):
    """Compute the wrench (linear force plus angular torque) of an awake contact from its solved constraint rows.

    The contact sits at position i_c of the contacts of env i_b. The rows of the awake contacts follow the equality and
    frictionloss constraints in contact order, past the first n_first_contact contacts, which belong to sleepers and
    own no row.
    """
    const_start = constraint_state.n_constraints_equality[i_b] + constraint_state.n_constraints_frictionloss[i_b]
    i_col = collider_state.contact_sort_idx[i_c, i_b]
    contact_data_normal = collider_state.contact_data.normal[i_col, i_b]
    contact_data_friction = collider_state.contact_data.friction[i_col, i_b]

    rows_per_contact = qd.static(rigid_config.rows_per_contact)
    i_row_group = i_c - n_first_contact
    base = i_row_group * rows_per_contact + const_start
    force = qd.Vector.zero(gs.qd_float, 3)
    torque = qd.Vector.zero(gs.qd_float, 3)
    d1, d2 = gu.qd_orthogonals(contact_data_normal)
    if qd.static(rigid_config.enable_elliptic_friction):
        # The cone rows [normal, t1, t2(, spin)(, roll1, roll2)] are contiguous in the collision segment.
        # The spin and rolling rows carry torque only, so the linear contact force sums the first three.
        force = -contact_data_normal * constraint_state.efc_force[base, i_b]
        force = force + d1 * constraint_state.efc_force[base + 1, i_b]
        force = force + d2 * constraint_state.efc_force[base + 2, i_b]
        if qd.static(rigid_config.enable_torsional_friction):
            if collider_state.contact_data.friction_torsional[i_col, i_b] > 0.0:
                torque = torque - contact_data_normal * constraint_state.efc_force[base + 3, i_b]
        if qd.static(rigid_config.enable_rolling_friction):
            if collider_state.contact_data.friction_rolling[i_col, i_b] > 0.0:
                torque = torque + d1 * constraint_state.efc_force[base + 4, i_b]
                torque = torque + d2 * constraint_state.efc_force[base + 5, i_b]
    else:
        for i_dir in qd.static(range(4)):
            d = (2 * (i_dir % 2) - 1) * (d1 if i_dir < 2 else d2)
            n = d * contact_data_friction - contact_data_normal
            force = force + n * constraint_state.efc_force[base + i_dir, i_b]
        # The torsional and rolling pyramid pairs mix the spin and tangent axes through the angular Jacobian. Their
        # linear part is the shared normal opposition.
        if qd.static(rigid_config.enable_torsional_friction):
            for i_dir in qd.static(range(4, rows_per_contact)):
                force = force - contact_data_normal * constraint_state.efc_force[base + i_dir, i_b]
            friction_torsional = collider_state.contact_data.friction_torsional[i_col, i_b]
            if friction_torsional > 0.0:
                f_torsion = constraint_state.efc_force[base + 5, i_b] - constraint_state.efc_force[base + 4, i_b]
                torque = torque + (friction_torsional * f_torsion) * contact_data_normal
        if qd.static(rigid_config.enable_rolling_friction):
            friction_rolling = collider_state.contact_data.friction_rolling[i_col, i_b]
            if friction_rolling > 0.0:
                f_roll1 = constraint_state.efc_force[base + 7, i_b] - constraint_state.efc_force[base + 6, i_b]
                f_roll2 = constraint_state.efc_force[base + 9, i_b] - constraint_state.efc_force[base + 8, i_b]
                torque = torque + (friction_rolling * f_roll1) * d1 + (friction_rolling * f_roll2) * d2
    return force, torque


@qd.func
def func_update_contact_force(
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    _B = dyn_state.links.contact_force.shape[1]

    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_l, i_b in qd.ndrange(
        *dyn_state.links.contact_force.shape, axes=qd.static(eoa(dyn_state.links.contact_force))
    ):
        dyn_state.links.contact_force[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)

    # A kept contact of a sleeper (see n_contacts_hibernated in collider/data.py) has no row and keeps the force of the
    # last solve it took part in, so a resting sleeper keeps reporting the support force it is at rest under. Each awake
    # contact takes its own thread where loops run in parallel, and the serial path visits the existing contacts only.
    if qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL):
        qd.loop_config(serialize=True)
        for i_b in range(_B):
            n_first_contact = collider_state.n_contacts_hibernated[i_b]
            for i_c in range(n_first_contact, collider_state.n_contacts[i_b]):
                i_col = collider_state.contact_sort_idx[i_c, i_b]
                force, torque = func_contact_constraint_wrench(
                    i_c, i_b, n_first_contact, collider_state, constraint_state, rigid_config
                )
                collider_state.contact_data.force[i_col, i_b] = force
                if qd.static(rigid_config.enable_torsional_friction):
                    collider_state.contact_data.torque[i_col, i_b] = torque
    else:
        qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_c, i_b in qd.ndrange(
            *collider_state.contact_sort_idx.shape, axes=qd.static(eoa(collider_state.contact_data.force))
        ):
            n_first_contact = collider_state.n_contacts_hibernated[i_b]
            if i_c >= n_first_contact and i_c < collider_state.n_contacts[i_b]:
                i_col = collider_state.contact_sort_idx[i_c, i_b]
                force, torque = func_contact_constraint_wrench(
                    i_c, i_b, n_first_contact, collider_state, constraint_state, rigid_config
                )
                collider_state.contact_data.force[i_col, i_b] = force
                if qd.static(rigid_config.enable_torsional_friction):
                    collider_state.contact_data.torque[i_col, i_b] = torque

    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(_B):
        func_add_contacts_force_to_links(i_b, dyn_state, collider_state)

        # The settled islands fall asleep here, once the solve has written the forces their contacts and dofs keep
        # reporting for as long as they sleep, and before the integration skips their dofs.
        if qd.static(rigid_config.use_hibernation):
            for i_island in range(constraint_state.island.n_islands[i_b]):
                func_hibernate_island_if_settled(
                    i_island, i_b, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config
                )


@qd.func
def func_resolve_post(
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    noslip: qd.template(),
    errno: qd.Tensor,
):
    """Update the accelerations from the solved constraint forces, then the contact forces.

    noslip runs the noslip iterations on the friction forces in between.
    """
    func_update_qacc(dyn_state, constraint_state, rigid_config, errno)
    if qd.static(noslip):
        constraint_noslip.func_noslip(dyn_state, collider_state, constraint_state, rigid_info, rigid_config)
    func_update_contact_force(dyn_state, collider_state, constraint_state, dyn_info, rigid_info, rigid_config)


@qd.kernel(fastcache=True)
def kernel_resolve_post(
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    noslip: qd.template(),
    errno: qd.Tensor,
):
    """Run func_resolve_post on its own, outside the substep graph that captures it (see kernel_substep_post)."""
    func_resolve_post(dyn_state, collider_state, constraint_state, dyn_info, rigid_info, rigid_config, noslip, errno)


@qd.func
def func_update_qacc(
    dyn_state: DynState, constraint_state: ConstraintState, rigid_config: qd.template(), errno: qd.Tensor
):
    _B = dyn_state.dofs.acc.shape[1]

    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_d, i_b in qd.ndrange(*dyn_state.dofs.acc.shape, axes=qd.static(eoa(dyn_state.dofs.acc))):
        # A hibernated dof is left out of the solve, so its zero acceleration and last awake forces stand.
        if qd.static(rigid_config.use_hibernation):
            if dyn_state.dofs.is_hibernated[i_d, i_b]:
                continue
        dyn_state.dofs.acc[i_d, i_b] = constraint_state.qacc[i_d, i_b]
        dyn_state.dofs.force[i_d, i_b] = dyn_state.dofs.qf_smooth[i_d, i_b] + constraint_state.qfrc_constraint[i_d, i_b]
        constraint_state.qacc_ws[i_d, i_b] = constraint_state.qacc[i_d, i_b]
        if qd.math.isnan(constraint_state.qacc[i_d, i_b]):
            errno[i_b] = errno[i_b] | RigidErrorCode.INVALID_FORCE_NAN

    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(_B):
        constraint_state.is_warmstart[i_b] = True
