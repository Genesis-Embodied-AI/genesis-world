import quadrants as qd

import genesis as gs
import genesis.utils.simt as su
from genesis.engine.solvers.rigid.collider.data import ColliderState
from genesis.engine.solvers.rigid.data import DynState, IslandState, RigidInfo
from .data import ConstraintState


@qd.func
def func_solve_mass_block(i_d_member: int, i_b: int, i_slot: int, vec: qd.Tensor, rigid_info: RigidInfo):
    """LDL^T forward-backward substitution on column i_slot of vec, over the mass block containing dof i_d_member.

    The factor is block-diagonal per mass block (see dofs_mass_block_start in rigid/data.py), with constant block bounds
    shared by every member dof, so a block is solvable independently from any member dof. The column is the env for a
    dof vector, a column of a lane for the per-lane scratch of the cooperative noslip sweep (see func_noslip).
    """
    i_d_start = rigid_info.dofs_mass_block_start[i_d_member]
    i_d_end = rigid_info.dofs_mass_block_end[i_d_member]

    # Each substitution walks the ancestors of a dof in its block (see func_solve_mass_block in forward_dynamics.py)
    n_dofs_block = i_d_end - i_d_start
    # Step 1: Solve w s.t. L^T @ w = y (backward substitution)
    for i_d_ in range(n_dofs_block):
        i_d = i_d_end - i_d_ - 1
        x_i = vec[i_d, i_slot]
        j_d = i_d
        for _ in range(n_dofs_block - 1):
            j_d = rigid_info.dofs_parent_idx[j_d]
            if j_d < i_d_start:
                break
            vec[j_d, i_slot] = vec[j_d, i_slot] - rigid_info.mass_mat_L[i_d, j_d, i_b] * x_i

    # Step 2: z = D^{-1} @ w
    for i_d in range(i_d_start, i_d_end):
        vec[i_d, i_slot] = vec[i_d, i_slot] * rigid_info.mass_mat_D_inv[i_d, i_b]

    # Step 3: Solve x s.t. L @ x = z (forward substitution)
    for i_d in range(i_d_start, i_d_end):
        x_i = vec[i_d, i_slot]
        j_d = i_d
        for _ in range(n_dofs_block - 1):
            j_d = rigid_info.dofs_parent_idx[j_d]
            if j_d < i_d_start:
                break
            x_i = x_i - rigid_info.mass_mat_L[i_d, j_d, i_b] * vec[j_d, i_slot]
        vec[i_d, i_slot] = x_i


@qd.func
def func_apply_Minv_rows(
    i_row1: int,
    i_row2: int,
    i_b: int,
    i_slot: int,
    jac_dofs_idx: qd.Tensor,
    coef_1: float,
    coef_2: float,
    vec: qd.Tensor,
    jac: qd.Tensor,
    jac_n_dofs: qd.Tensor,
    rigid_info: RigidInfo,
):
    """Compute vec[:, i_slot] = M^{-1} (coef_1 * J[i_row1]^T + coef_2 * J[i_row2]^T) over the touched mass blocks.

    Both rows must share the same dof support (e.g. the two edges of a friction-pyramid pair); the walk is driven by
    i_row1. The mass matrix is block-diagonal per kinematic tree, so scattering into fully-zeroed blocks and solving
    only those blocks is exact. Row dofs are sorted, so same-block dofs are contiguous and each block is visited once
    per pass. Working at block granularity (not entity granularity) keeps the touched dof range within the row's own
    island, which makes concurrent per-island sweeps of the same env race-free.
    """
    i_d_start_prev = gs.qd_int(-1)
    for i_d_ in range(jac_n_dofs[i_row1, i_b]):
        i_d = jac_dofs_idx[i_row1, i_d_, i_b]
        i_d_start = rigid_info.dofs_mass_block_start[i_d]
        if i_d_start != i_d_start_prev:
            for j_d in range(i_d_start, rigid_info.dofs_mass_block_end[i_d]):
                vec[j_d, i_slot] = gs.qd_float(0.0)
            i_d_start_prev = i_d_start
        vec[i_d, i_slot] = coef_1 * jac[i_row1, i_d, i_b] + coef_2 * jac[i_row2, i_d, i_b]

    i_d_start_prev = gs.qd_int(-1)
    for i_d_ in range(jac_n_dofs[i_row1, i_b]):
        i_d = jac_dofs_idx[i_row1, i_d_, i_b]
        i_d_start = rigid_info.dofs_mass_block_start[i_d]
        if i_d_start != i_d_start_prev:
            func_solve_mass_block(i_d, i_b, i_slot, vec, rigid_info)
            i_d_start_prev = i_d_start


@qd.func
def func_accumulate_row_blocks(
    i_row: int,
    i_b: int,
    i_slot1: int,
    i_slot2: int,
    coef_1: float,
    coef_2: float,
    jac_dofs_idx: qd.Tensor,
    vec_src: qd.Tensor,
    vec_dst: qd.Tensor,
    jac_n_dofs: qd.Tensor,
    rigid_info: RigidInfo,
):
    """Add coef_1 * vec_src[:, i_slot1] + coef_2 * vec_src[:, i_slot2] to vec_dst[:, i_b] over the mass blocks touched
    by constraint row i_row."""
    i_d_start_prev = gs.qd_int(-1)
    for i_d_ in range(jac_n_dofs[i_row, i_b]):
        i_d = jac_dofs_idx[i_row, i_d_, i_b]
        i_d_start = rigid_info.dofs_mass_block_start[i_d]
        if i_d_start != i_d_start_prev:
            for j_d in range(i_d_start, rigid_info.dofs_mass_block_end[i_d]):
                vec_dst[j_d, i_b] = vec_dst[j_d, i_b] + coef_1 * vec_src[j_d, i_slot1] + coef_2 * vec_src[j_d, i_slot2]
            i_d_start_prev = i_d_start


@qd.func
def func_dot_row(
    i_row: int, i_b: int, i_slot: int, jac_dofs_idx: qd.Tensor, vec: qd.Tensor, jac: qd.Tensor, jac_n_dofs: qd.Tensor
):
    """Sparse dot product J[i_row] * vec[:, i_slot] over the row dof support."""
    dot = gs.qd_float(0.0)
    for i_d_ in range(jac_n_dofs[i_row, i_b]):
        i_d = jac_dofs_idx[i_row, i_d_, i_b]
        dot += jac[i_row, i_d, i_b] * vec[i_d, i_slot]
    return dot


@qd.func
def func_color_rows_per_island(
    i_b: int,
    i_island: int,
    tid: int,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
):
    """Color the constraint rows of one island so that the rows of a color touch disjoint mass blocks.

    A color is a set of rows that a Gauss-Seidel sweep may update in any order, in parallel included, for the same
    result: two rows interact only through the mass blocks their dof supports share, so rows touching disjoint blocks
    read and write disjoint entries of qacc and of the force vector. The sweep visits the colors in order and the rows
    of a color all at once, which is a graph coloring of the rows with a conflict between any two sharing a block.

    Lane 0 walks the island's rows in index order and gives each row the smallest color past those already taken on
    its mass blocks: a per-block counter holds the next free color of the block, a row takes the largest counter over
    its blocks and moves every one of them past it. Rows sharing a block thus get distinct colors, and an island
    never needs more colors than it has rows, whatever the contact pattern. The lanes reset the counters over the
    island's dofs beforehand, and the color count is readable by every lane on return.
    """
    BLOCK_DIM = qd.static(32)
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    n_rows = constraint_state.island.row_slices.n_items[i_island, i_b]
    i_d_start = island_state.dof_slices.start[i_island, i_b]
    i_row_start = constraint_state.island.row_slices.start[i_island, i_b]

    for i_chunk_ in range((n_dofs + BLOCK_DIM - 1) // BLOCK_DIM):
        i_d_ = i_chunk_ * BLOCK_DIM + tid
        if i_d_ < n_dofs:
            i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
            constraint_state.noslip_blocks_n_colors[i_d, i_b] = 0
    qd.simt.block.sync()

    if tid == 0:
        n_colors = 0
        for i_row_ in range(n_rows):
            i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
            i_color = 0
            for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                i_d_block_start = rigid_info.dofs_mass_block_start[i_d]
                i_color = qd.max(i_color, constraint_state.noslip_blocks_n_colors[i_d_block_start, i_b])
            for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                i_d_block_start = rigid_info.dofs_mass_block_start[i_d]
                constraint_state.noslip_blocks_n_colors[i_d_block_start, i_b] = i_color + 1
            constraint_state.noslip_rows_color[i_row, i_b] = i_color
            n_colors = qd.max(n_colors, i_color + 1)
        constraint_state.noslip_islands_n_colors[i_island, i_b] = n_colors
    qd.simt.block.sync()


@qd.func
def func_refresh_qacc_per_island(
    i_b: int,
    i_island: int,
    tid: int,
    n_colors: int,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Recompute qacc = acc_smooth + M^{-1} J^T f from the current constraint forces, over one island.

    The force-update sweep maintains qacc incrementally; recomputing it exactly at the start of every iteration keeps
    the accumulated floating-point drift bounded to a single sweep. Only the island's own dofs and constraint rows are
    visited (mass blocks never straddle islands, and each block's first dof appears exactly once in the island's dof
    list regardless of the skyline dof reorder). The lanes of a cooperative block stride the dofs and scatter J^T f one
    color of rows at a time, the rows of a color touching disjoint dofs (see func_color_rows_per_island).
    """
    N_LANES = qd.static(32 if rigid_config.enable_cooperative_noslip else 1)
    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    n_rows = constraint_state.island.row_slices.n_items[i_island, i_b]
    i_d_start = island_state.dof_slices.start[i_island, i_b]
    i_row_start = constraint_state.island.row_slices.start[i_island, i_b]

    for i_chunk_ in range((n_dofs + N_LANES - 1) // N_LANES):
        i_d_ = i_chunk_ * N_LANES + tid
        if i_d_ < n_dofs:
            i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
            constraint_state.qfrc_constraint[i_d, i_b] = gs.qd_float(0.0)
            constraint_state.qacc[i_d, i_b] = gs.qd_float(0.0)
    if qd.static(rigid_config.enable_cooperative_noslip):
        qd.simt.block.sync()

    for i_color in range(n_colors):
        for i_chunk_ in range((n_rows + N_LANES - 1) // N_LANES):
            i_row_ = i_chunk_ * N_LANES + tid
            if i_row_ < n_rows:
                i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
                is_own_row = True
                if qd.static(rigid_config.enable_cooperative_noslip):
                    is_own_row = constraint_state.noslip_rows_color[i_row, i_b] == i_color
                if is_own_row:
                    force = constraint_state.efc_force[i_row, i_b]
                    for i_d_ in range(constraint_state.jac_n_dofs[i_row, i_b]):
                        i_d = constraint_state.jac_dofs_idx[i_row, i_d_, i_b]
                        constraint_state.qfrc_constraint[i_d, i_b] = (
                            constraint_state.qfrc_constraint[i_d, i_b] + constraint_state.jac[i_row, i_d, i_b] * force
                        )
        if qd.static(rigid_config.enable_cooperative_noslip):
            qd.simt.block.sync()

    for i_chunk_ in range((n_dofs + N_LANES - 1) // N_LANES):
        i_d_ = i_chunk_ * N_LANES + tid
        if i_d_ < n_dofs:
            i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
            # Solve each mass block once, when visiting its first dof (order-robust, unlike previous-block tracking,
            # since the island dof list may be permuted by the fill-reducing reorder).
            if i_d == rigid_info.dofs_mass_block_start[i_d]:
                constraint_state.qacc[i_d, i_b] = constraint_state.qfrc_constraint[i_d, i_b]
                for j_d in range(i_d + 1, rigid_info.dofs_mass_block_end[i_d]):
                    constraint_state.qacc[j_d, i_b] = constraint_state.qfrc_constraint[j_d, i_b]
                func_solve_mass_block(i_d, i_b, i_b, constraint_state.qacc, rigid_info)
    if qd.static(rigid_config.enable_cooperative_noslip):
        qd.simt.block.sync()

    for i_chunk_ in range((n_dofs + N_LANES - 1) // N_LANES):
        i_d_ = i_chunk_ * N_LANES + tid
        if i_d_ < n_dofs:
            i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
            constraint_state.qacc[i_d, i_b] = constraint_state.qacc[i_d, i_b] + dyn_state.dofs.acc_smooth[i_d, i_b]
    if qd.static(rigid_config.enable_cooperative_noslip):
        qd.simt.block.sync()


@qd.func
def func_noslip_update_row(
    i_row: int,
    i_b: int,
    i_lane: int,
    ne: int,
    nef: int,
    i_row_contact_end: int,
    EPS: float,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
):
    """Project the force of one constraint row and propagate the change to qacc, returning the change of the cost.

    A dry-friction (dof frictionloss) row gets a 1-dof update and a contact row that is the base of an opposing
    pyramid-edge pair (i_row, i_row + 1) the 2-dof update of the pair with the normal force fixed. Every other row keeps
    its force, with a zero cost change. M^{-1} J^T of the rows is computed in the columns 2 * i_lane and 2 * i_lane + 1
    of noslip_MinvJT, which the force change then reuses: M^{-1} J^T is linear in the coefficients of the rows.
    """
    res = qd.Vector.zero(gs.qd_float, 2)
    force_orig = qd.Vector.zero(gs.qd_float, 2)
    bias = qd.Vector.zero(gs.qd_float, 2)
    A_block = qd.Matrix.zero(gs.qd_float, 2, 2)

    cost_change = gs.qd_float(0.0)

    if i_row >= ne and i_row < nef:
        func_apply_Minv_rows(
            i_row,
            i_row,
            i_b,
            2 * i_lane,
            constraint_state.jac_dofs_idx,
            1.0,
            0.0,
            constraint_state.noslip_MinvJT,
            constraint_state.jac,
            constraint_state.jac_n_dofs,
            rigid_info,
        )
        A_diag = func_dot_row(
            i_row,
            i_b,
            2 * i_lane,
            constraint_state.jac_dofs_idx,
            constraint_state.noslip_MinvJT,
            constraint_state.jac,
            constraint_state.jac_n_dofs,
        )
        res[0] = (
            func_dot_row(
                i_row,
                i_b,
                i_b,
                constraint_state.jac_dofs_idx,
                constraint_state.qacc,
                constraint_state.jac,
                constraint_state.jac_n_dofs,
            )
            - constraint_state.aref[i_row, i_b]
        )

        force_orig[0] = constraint_state.efc_force[i_row, i_b]
        constraint_state.efc_force[i_row, i_b] -= res[0] / A_diag
        if constraint_state.efc_force[i_row, i_b] < -constraint_state.efc_frictionloss[i_row, i_b]:
            constraint_state.efc_force[i_row, i_b] = -constraint_state.efc_frictionloss[i_row, i_b]
        elif constraint_state.efc_force[i_row, i_b] > constraint_state.efc_frictionloss[i_row, i_b]:
            constraint_state.efc_force[i_row, i_b] = constraint_state.efc_frictionloss[i_row, i_b]
        force_delta = constraint_state.efc_force[i_row, i_b] - force_orig[0]
        cost_change = 0.5 * force_delta**2 * A_diag + force_delta * res[0]
        if force_delta != 0.0:
            func_accumulate_row_blocks(
                i_row,
                i_b,
                2 * i_lane,
                2 * i_lane,
                force_delta,
                0.0,
                constraint_state.jac_dofs_idx,
                constraint_state.noslip_MinvJT,
                constraint_state.qacc,
                constraint_state.jac_n_dofs,
                rigid_info,
            )
    elif i_row >= nef and i_row < i_row_contact_end and (i_row - nef) % 2 == 0:
        # Two phases through the single func_apply_Minv_rows call site, each solving M^{-1} J^T of one row of the pair
        # into its own column: together they give the symmetric 2x2 block of A (both rows share the same dof support,
        # so two block solves and three sparse dots suffice), then the force update runs at the end of phase 1, and the
        # force change reaches qacc as the combination of the two columns (skipped when the forces did not move).
        force_delta = qd.Vector.zero(gs.qd_float, 2)
        for i_row_ in range(2):
            func_apply_Minv_rows(
                i_row,
                i_row + 1,
                i_b,
                2 * i_lane + i_row_,
                constraint_state.jac_dofs_idx,
                1.0 - i_row_,
                i_row_,
                constraint_state.noslip_MinvJT,
                constraint_state.jac,
                constraint_state.jac_n_dofs,
                rigid_info,
            )
            for i in qd.static(range(2)):
                if i_row_ == 0 or i == 1:
                    dot = func_dot_row(
                        i_row + i,
                        i_b,
                        2 * i_lane + i_row_,
                        constraint_state.jac_dofs_idx,
                        constraint_state.noslip_MinvJT,
                        constraint_state.jac,
                        constraint_state.jac_n_dofs,
                    )
                    if i_row_ == 0:
                        A_block[0, i] = dot
                    else:
                        A_block[1, 1] = dot

            if i_row_ == 1 and A_block[0, 0] >= EPS and A_block[1, 1] >= EPS:
                A_block[1, 0] = A_block[0, 1]
                for i in qd.static(range(2)):
                    res[i] = (
                        func_dot_row(
                            i_row + i,
                            i_b,
                            i_b,
                            constraint_state.jac_dofs_idx,
                            constraint_state.qacc,
                            constraint_state.jac,
                            constraint_state.jac_n_dofs,
                        )
                        - constraint_state.aref[i_row + i, i_b]
                    )
                    force_orig[i] = constraint_state.efc_force[i_row + i, i_b]

                for i in qd.static(range(2)):
                    bias[i] = res[i]
                    for j in qd.static(range(2)):
                        bias[i] -= A_block[i, j] * force_orig[j]
                mid = 0.5 * (constraint_state.efc_force[i_row, i_b] + constraint_state.efc_force[i_row + 1, i_b])
                curvature = A_block[0, 0] + A_block[1, 1] - A_block[0, 1] - A_block[1, 0]
                slope = mid * (A_block[0, 0] - A_block[1, 1]) + bias[0] - bias[1]
                if curvature < EPS:
                    constraint_state.efc_force[i_row, i_b] = constraint_state.efc_force[i_row + 1, i_b] = mid
                else:
                    half_diff = -slope / curvature
                    if half_diff < -mid:
                        constraint_state.efc_force[i_row, i_b] = 0
                        constraint_state.efc_force[i_row + 1, i_b] = 2 * mid
                    elif half_diff > mid:
                        constraint_state.efc_force[i_row, i_b] = 2 * mid
                        constraint_state.efc_force[i_row + 1, i_b] = 0
                    else:
                        constraint_state.efc_force[i_row, i_b] = mid + half_diff
                        constraint_state.efc_force[i_row + 1, i_b] = mid - half_diff
                cost_change = func_cost_change(i_b, i_row, A_block, force_orig, res, constraint_state.efc_force, EPS, 2)

                for i in qd.static(range(2)):
                    force_delta[i] = constraint_state.efc_force[i_row + i, i_b] - force_orig[i]

        if force_delta[0] != 0.0 or force_delta[1] != 0.0:
            func_accumulate_row_blocks(
                i_row,
                i_b,
                2 * i_lane,
                2 * i_lane + 1,
                force_delta[0],
                force_delta[1],
                constraint_state.jac_dofs_idx,
                constraint_state.noslip_MinvJT,
                constraint_state.qacc,
                constraint_state.jac_n_dofs,
                rigid_info,
            )

    return cost_change


@qd.func
def func_noslip_per_island(
    i_b: int,
    i_island: int,
    tid: int,
    n_colors: int,
    dyn_state: DynState,
    island_state: IslandState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Matrix-free noslip force-update sweep over one island.

    The dual residual of row r is res_r = A f + b = J_r * qacc - aref_r with qacc = acc_smooth + M^{-1} J^T f, so
    the sweep maintains qacc instead of materializing the dense dual matrix AR = J M^{-1} J^T: each force update
    propagates to qacc through an M^{-1} solve restricted to the mass blocks the row touches, and the 1x1/2x2
    diagonal blocks of A needed by the updates are recomputed on the fly the same way. This keeps the pass linear in
    the number of rows (times the row support size) per iteration, instead of quadratic. A is block-diagonal
    by island and the updates touch only the row's own mass blocks, so concurrent sweeps of different islands of the
    same env are race-free and equivalent to the env-wide sweep.

    One thread sweeps the island's rows in index order (the per-island grouping is index-ordered). A cooperative
    block sweeps them one color at a time, its lanes updating the rows of the color in parallel: the rows of a color
    touch disjoint mass blocks (see func_color_rows_per_island), so their updates read and write disjoint entries of
    qacc and the sweep stays a Gauss-Seidel process, every color seeing the updates of the colors before it.
    """
    N_LANES = qd.static(32 if rigid_config.enable_cooperative_noslip else 1)
    EPS = rigid_info.EPS[None]

    ne = constraint_state.n_rows_equality[i_b]
    n_rows_frictionloss = constraint_state.n_rows_frictionloss[i_b]
    nef = ne + n_rows_frictionloss
    i_row_contact_end = nef + qd.static(rigid_config.rows_per_contact) * (
        collider_state.n_contacts[i_b] - collider_state.n_contacts_hibernated[i_b]
    )

    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    n_rows = constraint_state.island.row_slices.n_items[i_island, i_b]
    i_row_start = constraint_state.island.row_slices.start[i_island, i_b]

    scale = 1.0 / (rigid_info.meaninertia[i_b] * qd.max(1.0, n_dofs))

    # No-slip removes the regularization cost of the initial forces. Read both edges of every friction pair before
    # either can change, since updating the first row also updates its partner.
    improvement = gs.qd_float(0.0)
    for i_chunk_ in range((n_rows + N_LANES - 1) // N_LANES):
        i_row_ = i_chunk_ * N_LANES + tid
        if i_row_ < n_rows:
            i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
            force = constraint_state.efc_force[i_row, i_b]
            improvement = improvement + 0.5 * force**2 * constraint_state.diag[i_row, i_b]

    for _ in range(rigid_info.noslip_iterations[None]):
        func_refresh_qacc_per_island(
            i_b, i_island, tid, n_colors, dyn_state, island_state, constraint_state, rigid_info, rigid_config
        )

        for i_color in range(n_colors):
            for i_chunk_ in range((n_rows + N_LANES - 1) // N_LANES):
                i_row_ = i_chunk_ * N_LANES + tid
                if i_row_ < n_rows:
                    i_row = constraint_state.island.rows_idx[i_row_start + i_row_, i_b]
                    is_own_row = True
                    if qd.static(rigid_config.enable_cooperative_noslip):
                        is_own_row = constraint_state.noslip_rows_color[i_row, i_b] == i_color
                    if is_own_row:
                        i_lane = i_b * N_LANES + tid
                        improvement -= func_noslip_update_row(
                            i_row, i_b, i_lane, ne, nef, i_row_contact_end, EPS, constraint_state, rigid_info
                        )
            if qd.static(rigid_config.enable_cooperative_noslip):
                qd.simt.block.sync()

        if qd.static(rigid_config.enable_cooperative_noslip):
            # The exit test below must be lane-uniform (see qd_block_sum in utils/simt.py)
            improvement = su.qd_block_sum(improvement)

        if improvement * scale < rigid_info.noslip_tolerance[None]:
            break
        improvement = gs.qd_float(0.0)


@qd.func
def func_dual_finish_per_island(
    i_b: int,
    i_island: int,
    tid: int,
    n_colors: int,
    dyn_state: DynState,
    island_state: IslandState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Map the final constraint forces back to joint space over one island.

    The refresh recomputes qfrc_constraint = J^T f and qacc = acc_smooth + M^{-1} J^T f exactly from the swept
    forces; the remaining work is copying them into the per-dof state.
    """
    N_LANES = qd.static(32 if rigid_config.enable_cooperative_noslip else 1)
    func_refresh_qacc_per_island(
        i_b, i_island, tid, n_colors, dyn_state, island_state, constraint_state, rigid_info, rigid_config
    )

    n_dofs = island_state.dof_slices.n_items[i_island, i_b]
    i_d_start = island_state.dof_slices.start[i_island, i_b]

    for i_chunk_ in range((n_dofs + N_LANES - 1) // N_LANES):
        i_d_ = i_chunk_ * N_LANES + tid
        if i_d_ < n_dofs:
            i_d = island_state.dofs_idx[i_d_start + i_d_, i_b]
            dyn_state.dofs.acc[i_d, i_b] = constraint_state.qacc[i_d, i_b]
            dyn_state.dofs.force[i_d, i_b] = (
                dyn_state.dofs.qf_smooth[i_d, i_b] + constraint_state.qfrc_constraint[i_d, i_b]
            )


@qd.func
def func_noslip(
    dyn_state: DynState,
    island_state: IslandState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Noslip pass: matrix-free force-update sweep followed by the dual finish, fused per island.

    Islands are independent (A is block-diagonal by island and both phases touch only the island's own rows and dofs),
    so each (island, env) pair runs sweep and finish end-to-end, in one thread, or under enable_cooperative_noslip in
    one block of 32 lanes sharing the island's rows by color (see func_color_rows_per_island).
    """
    B = constraint_state.jac.shape[2]
    N_LANES = qd.static(32 if rigid_config.enable_cooperative_noslip else 1)

    # max_islands bounds the per-env island count (at most one island per tree); the guard skips the unused tail.
    # Iterate islands-major so that consecutive GPU lanes sweep the same island index across consecutive envs: envs
    # are replicas of one scene, so lanes execute identical control flow (island sizes match) and the batch-contiguous
    # field reads coalesce, instead of adjacent lanes diverging on different islands of one env.
    max_islands = island_state.dof_slices.start.shape[0]
    if qd.static(rigid_config.enable_cooperative_noslip):
        qd.loop_config(name="noslip", block_dim=N_LANES)
    else:
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    # FIXME: quadrants#1223 - 3D ndrange unpacks outer-to-inner with signed floor-div, inflating register usage.
    for i_ib, tid in qd.ndrange(max_islands * B, N_LANES):
        i_island, i_b = i_ib // B, i_ib % B
        if i_island < island_state.n_islands[i_b]:
            is_awake = True
            if qd.static(rigid_config.use_hibernation):
                is_awake = not island_state.is_hibernated[i_island, i_b]
            if is_awake:
                n_colors = 1
                if qd.static(rigid_config.enable_cooperative_noslip):
                    func_color_rows_per_island(i_b, i_island, tid, island_state, constraint_state, rigid_info)
                    n_colors = constraint_state.noslip_islands_n_colors[i_island, i_b]
                func_noslip_per_island(
                    i_b,
                    i_island,
                    tid,
                    n_colors,
                    dyn_state,
                    island_state,
                    collider_state,
                    constraint_state,
                    rigid_info,
                    rigid_config,
                )
                func_dual_finish_per_island(
                    i_b, i_island, tid, n_colors, dyn_state, island_state, constraint_state, rigid_info, rigid_config
                )


@qd.func
def func_cost_change(
    i_b: int,
    i_row_start: int,
    A_block: qd.types.matrix(2, 2),
    force_orig: qd.types.vector(2),
    res: qd.types.vector(2),
    force: qd.Tensor,
    EPS: float,
    dim: int,
):
    change = gs.qd_float(0.0)
    if dim == 1:
        force_delta = force[i_row_start, i_b] - force_orig[0]
        change = 0.5 * A_block[0, 0] * force_delta**2 + force_delta * res[0]
    else:
        force_delta = qd.Vector.zero(gs.qd_float, 2)
        for i in range(dim):
            force_delta[i] = force[i_row_start + i, i_b] - force_orig[i]
        for i in range(dim):
            for j in range(dim):
                change += 0.5 * A_block[i, j] * force_delta[i] * force_delta[j]
            change += force_delta[i] * res[i]
    if change > EPS:
        for i in range(dim):
            force[i_row_start + i, i_b] = force_orig[i]
        change = 0.0
    return change
