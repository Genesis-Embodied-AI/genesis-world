"""Scalar DOF rows of the linear system of a Newton solve, with 3x3 block-matrix entries grouped by segment."""

from typing import NamedTuple

import numpy as np

import quadrants as qd

import genesis as gs
from genesis.utils.data import ENVS, Data, DataKind, Size, field, iter_state_arrays
from genesis.utils.misc import qd_destroy_data

from .bcoo import (
    BCOOMatrixScratch,
    bcoo_matrix_sizes,
    func_add_by_key,
    func_add_vec3_by_key,
    func_read_entry,
    func_set_n_triplets,
)

DOFS = Size("dofs")
BLOCKS = Size("blocks")
NEWTON_SEGMENTS_PLUS_ONE = Size("newton_segments_plus_one")
STATIC_POSITIONS = Size("static_positions")
STATIC_BLOCKS = Size("static_blocks")
STATIC_BLOCKS_PLUS_ONE = Size("static_blocks_plus_one")
# Minimum capacities and growth factor applied when a solve outgrows its buffers
MIN_DOFS = 3 * 64 * 64
MIN_TRIPLETS = 64 * 64
ROWS_GROWTH_FACTOR = 1.2


class NewtonStaticBin(Data, kind=DataKind.CONSTANT):
    """Hessian blocks of fixed sparsity, summed every Newton iteration without sorting along a plan built once.

    Every environment shares the pattern. An assemble term writes the value of each of its positions into `values`.
    Unique block `u` sits at local 3x3 block `blocks_idx[u]` of DOF segment `blocks_segment_idx[u]` and sums, in this
    order, the positions `plan_positions[plan_offsets[u]]` to `plan_positions[plan_offsets[u + 1] - 1]`. The
    environment `i_b` of unique block `u` is entry `i_b * n_unique + u` of the Newton matrix.
    """

    blocks_segment_idx: qd.Tensor = field(int, shape=(STATIC_BLOCKS,))
    blocks_idx: qd.Tensor = field((int, 2), shape=(STATIC_BLOCKS,))
    plan_offsets: qd.Tensor = field(int, shape=(STATIC_BLOCKS_PLUS_ONE,))
    plan_positions: qd.Tensor = field(int, shape=(STATIC_POSITIONS,))
    values: qd.Tensor = field((float, (3, 3)), shape=(STATIC_POSITIONS, ENVS), kind=DataKind.SCRATCH)


class StaticBinPlan(NamedTuple):
    """Host-built unique blocks and reduce plan of the static bin (see 'NewtonStaticBin')."""

    blocks_segment_idx: np.ndarray
    blocks_idx: np.ndarray
    plan_offsets: np.ndarray
    plan_positions: np.ndarray


def build_static_bin_plan(patterns: list[tuple[int, np.ndarray]]) -> StaticBinPlan:
    """Sort the static blocks the assemble terms declare into unique blocks and the plan that sums their positions.

    Parameters
    ----------
    patterns : list[tuple[int, np.ndarray]]
        For every assemble term in registration order, its DOF segment index and the local 3x3 block pairs (n, 2) of
        its positions in the order it writes them. A pair and its mirror are the same block.
    """
    segments_idx = np.concatenate([np.full(len(pairs), i_seg, dtype=gs.np_int) for i_seg, pairs in patterns])
    pairs = np.concatenate([np.sort(pairs.reshape((-1, 2)), axis=-1) for _, pairs in patterns]).astype(gs.np_int)
    # A stable sort keeps the positions of each unique block ascending, the order the reduce sums them in
    order = np.lexsort((pairs[:, 1], pairs[:, 0], segments_idx))
    keys = np.stack((segments_idx[order], pairs[order, 0], pairs[order, 1]), axis=-1)
    is_first = np.ones(len(order), dtype=bool)
    is_first[1:] = (keys[1:] != keys[:-1]).any(axis=-1)
    blocks_start = np.flatnonzero(is_first)
    return StaticBinPlan(
        blocks_segment_idx=keys[blocks_start, 0],
        blocks_idx=keys[blocks_start, 1:],
        plan_offsets=np.append(blocks_start, len(order)).astype(gs.np_int),
        plan_positions=order.astype(gs.np_int),
    )


class NewtonRowsState(Data, kind=DataKind.SCRATCH, shape=(DOFS,)):
    """Linear system of the Newton iterations in natural scalar DOF indexing, with 3x3 block-matrix entries.

    The scalar DOFs of segment `s` span `segments_start[s]` to `segments_start[s + 1]`, with the last entry counting
    every scalar DOF (multiples of 3 for 3x3-block segments). `gradient` is the right-hand side, `solution` the linear
    solve result, and `r`, `z`, `p` and `Ap` the preconditioned conjugate gradient (PCG) vectors. `jacobi` holds the
    inverted 3x3 diagonal blocks indexed at `i_dof // 3`, `dofs_env_idx` maps each scalar DOF to its environment, and
    `matrix` holds the upper triangle of the Hessian anchored at top-left scalar `(i_dof, j_dof)` indices: the entries
    of the static bin (see 'NewtonStaticBin') first, then those summed from the triplets of the sorted bin. A position
    may hold an entry in both bins.
    """

    segments_start: qd.Tensor = field(int, shape=(NEWTON_SEGMENTS_PLUS_ONE,), ndarray=True)
    dofs_env_idx: qd.Tensor = field(int, ndarray=True)
    gradient: qd.Tensor = field(float, ndarray=True)
    solution: qd.Tensor = field(float, ndarray=True)
    r: qd.Tensor = field(float, ndarray=True)
    z: qd.Tensor = field(float, ndarray=True)
    p: qd.Tensor = field(float, ndarray=True)
    Ap: qd.Tensor = field(float, ndarray=True)
    jacobi: qd.Tensor = field((float, (3, 3)), shape=(BLOCKS,), ndarray=True)
    matrix: BCOOMatrixScratch


def grow_newton_rows(
    n_dofs: int,
    n_triplets: int,
    n_segments: int,
    n_static_entries: int,
    newton_rows: NewtonRowsState | None,
    newton_rows_replaced: list[NewtonRowsState],
) -> NewtonRowsState:
    """Return a NewtonRowsState holding at least `n_dofs` scalar DOFs and `n_triplets` 3x3 Hessian triplets.

    Replaced structs have their underlying ndarrays freed immediately and remain referenced in `newton_rows_replaced`
    until destroy time.

    Parameters
    ----------
    n_dofs : int
        Minimum number of scalar DOFs required (rounded up to a multiple of 3).
    n_triplets : int
        Minimum number of 3x3 Hessian triplets required.
    n_segments : int
        Number of registered DOF segments.
    n_static_entries : int
        Number of entries of the static bin, which precede the entries summed from the triplets.
    newton_rows : NewtonRowsState | None
        Current row buffers, or None on initial allocation.
    newton_rows_replaced : list[NewtonRowsState]
        Registry keeping retired struct wrappers alive so their Python object identities are not reused.
    """
    if newton_rows is not None:
        if newton_rows.dofs_env_idx.shape[0] >= n_dofs and newton_rows.matrix.triplets_row_idx.shape[0] >= n_triplets:
            return newton_rows
        # FIXME: quadrants#1074 - a launch is cached under the identity of its struct arguments, which a new struct
        # could take over from a dead one, so replaced structs stay referenced with their arrays freed.
        for _, array in iter_state_arrays(newton_rows):
            qd_destroy_data(array)
        newton_rows_replaced.append(newton_rows)
    max_dofs = max(int(np.ceil(n_dofs * ROWS_GROWTH_FACTOR)), MIN_DOFS)
    max_dofs = ((max_dofs + 2) // 3) * 3
    max_blocks = max_dofs // 3
    max_triplets = max(int(np.ceil(n_triplets * ROWS_GROWTH_FACTOR)), MIN_TRIPLETS)
    return NewtonRowsState(
        sizes={
            DOFS: max_dofs,
            BLOCKS: max_blocks,
            NEWTON_SEGMENTS_PLUS_ONE: max(n_segments, 1) + 1,
            NewtonRowsState.matrix: bcoo_matrix_sizes(
                max_triplets, block_shape=(3, 3), n_leading_entries=n_static_entries
            ),
        }
    )


def destroy_newton_rows(newton_rows: NewtonRowsState | None, newton_rows_replaced: list[NewtonRowsState]) -> None:
    """Free the current row buffers and drop all retired struct references."""
    if newton_rows is not None:
        for _, array in iter_state_arrays(newton_rows):
            qd_destroy_data(array)
    newton_rows_replaced.clear()


@qd.func
def func_read_vec3(vec: qd.Tensor, i_dof: int):
    """Read a 3-vector from 3 consecutive scalar entries starting at `i_dof`."""
    out = qd.Vector.zero(gs.qd_float, 3)
    for k in qd.static(range(3)):
        out[k] = vec[i_dof + k]
    return out


@qd.func
def func_write_vec3(vec: qd.Tensor, i_dof: int, value: qd.types.vector(3)):
    """Write a 3-vector into 3 consecutive scalar entries starting at `i_dof`."""
    for k in qd.static(range(3)):
        vec[i_dof + k] = value[k]


@qd.func
def func_add_vec3(vec: qd.Tensor, i_dof: int, value: qd.types.vector(3)):
    """Atomically add a 3-vector into 3 consecutive scalar entries starting at `i_dof`."""
    for k in qd.static(range(3)):
        qd.atomic_add(vec[i_dof + k], value[k])


@qd.func
def func_set_row_segments(segments_n_rows: qd.Tensor, newton_rows: NewtonRowsState):
    """Prefix-sum per-segment scalar DOF counts into `newton_rows.segments_start` from a single thread."""
    running = gs.qd_int(0)
    newton_rows.segments_start[0] = 0
    for i_seg in range(segments_n_rows.shape[0]):
        running = running + segments_n_rows[i_seg]
        newton_rows.segments_start[i_seg + 1] = running


@qd.func
def func_write_static_block(
    i_position: int, i_b: int, i_block: int, j_block: int, block: qd.types.matrix(3, 3), static_bin: NewtonStaticBin
):
    """Write the value of a static position, transposed when its local block row comes after its column."""
    block_stored = block
    if i_block > j_block:
        block_stored = block.transpose()
    static_bin.values[i_position, i_b] = block_stored


@qd.func(requires_top_level=True)
def func_reduce_static_bin(newton_rows: NewtonRowsState, static_bin: NewtonStaticBin):
    """Sum every static block of every environment along the plan into the leading entries of the Newton matrix."""
    n_blocks = static_bin.blocks_idx.shape[0]
    n_envs = static_bin.values.shape[1]
    for i_b, i_u in qd.ndrange(n_envs, n_blocks):
        block = qd.Matrix.zero(gs.qd_float, 3, 3)
        for i_plan in range(static_bin.plan_offsets[i_u], static_bin.plan_offsets[i_u + 1]):
            i_position = static_bin.plan_positions[i_plan]
            block = block + static_bin.values[i_position, i_b]
        i_seg = static_bin.blocks_segment_idx[i_u]
        dof_start = newton_rows.segments_start[i_seg]
        n_env_dofs = (newton_rows.segments_start[i_seg + 1] - dof_start) // n_envs
        blocks_idx = static_bin.blocks_idx[i_u]
        i_entry = i_b * n_blocks + i_u
        newton_rows.matrix.entries_row_idx[i_entry] = dof_start + n_env_dofs * i_b + 3 * blocks_idx[0]
        newton_rows.matrix.entries_col_idx[i_entry] = dof_start + n_env_dofs * i_b + 3 * blocks_idx[1]
        for i, j in qd.static(qd.ndrange(3, 3)):
            newton_rows.matrix.entries_value[9 * i_entry + 3 * i + j] = block[i, j]


@qd.func(requires_top_level=True)
def func_rows_precond_invert(newton_rows: NewtonRowsState):
    """Invert the diagonal 3x3 blocks of the Hessian into the equilibrated block Jacobi preconditioner.

    A diagonal block may hold an entry in both bins of the matrix, so the entries are summed before the inversion.
    """
    n_blocks = newton_rows.segments_start[newton_rows.segments_start.shape[0] - 1] // 3
    for i_block in range(n_blocks):
        newton_rows.jacobi[i_block] = qd.Matrix.zero(gs.qd_float, 3, 3)
    for i_entry in range(newton_rows.matrix.n_entries[()]):
        i_dof, j_dof, block = func_read_entry(i_entry, newton_rows.matrix, block_rows=3, block_cols=3)
        if i_dof == j_dof:
            qd.atomic_add(newton_rows.jacobi[i_dof // 3], block)
    for i_block in range(n_blocks):
        block = newton_rows.jacobi[i_block]
        diagonal = qd.Vector.zero(gs.qd_float, 3)
        for k in qd.static(range(3)):
            diagonal[k] = block[k, k]
        scale = qd.select(diagonal > 0.0, 1.0 / qd.sqrt(qd.select(diagonal > 0.0, diagonal, 1.0)), 1.0)
        scaling = scale.outer_product(scale)
        inverse = qd.Matrix.identity(gs.qd_float, 3)
        scaled_block = block * scaling
        if scaled_block.determinant() > 0.0:
            inverse = scaled_block.inverse()
        newton_rows.jacobi[i_block] = inverse * scaling


@qd.func(requires_top_level=True)
def func_rows_matvec(
    envs_mask: qd.Tensor,
    p_dot_ap: qd.Tensor,
    newton_rows: NewtonRowsState,
    has_p_dot_ap: qd.template(),
):
    """Add the matrix-vector product Ap = H p for every active environment, using the upper-triangle storage.

    With `has_p_dot_ap`, p . Ap of every active environment is accumulated into `p_dot_ap` in the energy form.
    """
    BLOCK_DIM = qd.static(256)
    qd.loop_config(name="newton_rows_matvec", block_dim=BLOCK_DIM)
    for i_blk, tid in qd.ndrange((newton_rows.matrix.n_entries[()] + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
        i_entry = i_blk * BLOCK_DIM + tid
        i_dof_key = gs.qd_int(-1)
        i_b_key = gs.qd_int(-1)
        product = qd.Vector.zero(gs.qd_float, 3)
        energy = gs.qd_float(0.0)
        if i_entry < newton_rows.matrix.n_entries[()]:
            i_dof, j_dof, block = func_read_entry(i_entry, newton_rows.matrix, block_rows=3, block_cols=3)
            i_b = newton_rows.dofs_env_idx[i_dof]
            if envs_mask[i_b]:
                i_dof_key = i_dof
                i_b_key = i_b
                p_col = func_read_vec3(newton_rows.p, j_dof)
                product = block @ p_col
                energy = p_col.dot(product)
                if i_dof != j_dof:
                    p_row = func_read_vec3(newton_rows.p, i_dof)
                    func_add_vec3(newton_rows.Ap, j_dof, block.transpose() @ p_row)
                    energy = 2.0 * p_row.dot(product)
        func_add_vec3_by_key(i_dof_key, product, newton_rows.Ap)
        if qd.static(has_p_dot_ap):
            func_add_by_key(i_b_key, energy, p_dot_ap)


__all__ = [
    "BLOCKS",
    "DOFS",
    "MIN_DOFS",
    "MIN_TRIPLETS",
    "NEWTON_SEGMENTS_PLUS_ONE",
    "STATIC_BLOCKS",
    "STATIC_BLOCKS_PLUS_ONE",
    "STATIC_POSITIONS",
    "ROWS_GROWTH_FACTOR",
    "NewtonRowsState",
    "NewtonStaticBin",
    "StaticBinPlan",
    "build_static_bin_plan",
    "destroy_newton_rows",
    "func_add_vec3",
    "func_read_vec3",
    "func_reduce_static_bin",
    "func_rows_matvec",
    "func_rows_precond_invert",
    "func_set_n_triplets",
    "func_set_row_segments",
    "func_write_static_block",
    "func_write_vec3",
    "grow_newton_rows",
]
