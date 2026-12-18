"""Block coordinate (BCOO) sparse matrix assembled from unsorted block triplets by sorting and summing duplicates."""

import quadrants as qd

import genesis as gs
from genesis.utils.data import Data, DataKind, Size, field
from genesis.utils.simt import qd_segmented_sum, qd_slot_neighbors

from .dynamic_exclusive_sum import (
    DynamicExclusiveSumScratch,
    dynamic_exclusive_sum_sizes,
    func_dynamic_exclusive_sum,
)
from .dynamic_radix_sort import DynamicRadixSortScratch, dynamic_radix_sort_sizes, func_dynamic_radix_sort

# Maximum triplet count, padded count for whole warps/tiles, maximum entry count, and scalar count per block
TRIPLETS = Size("triplets")
PADDED_TRIPLETS = Size("padded_triplets")
ENTRIES = Size("entries")
BLOCK_SCALARS = Size("block_scalars")


class BCOOMatrixScratch(Data, kind=DataKind.SCRATCH):
    """Sparse block matrix storing unsorted input triplets and sorted, summed entries.

    A writer owns the slots of its triplets and writes each one whole, dropping slots past the capacity. A symmetric
    matrix keeps the blocks of its upper triangle alone. The entries summed from the triplets are sorted by row then
    column and follow the leading entries a caller wrote itself (see 'func_reduce_triplets'), so that a position may
    hold several entries, which every reader adds.
    """

    n_triplets: qd.Tensor = field(int, shape=(), ndarray=True)
    n_padded_triplets: qd.Tensor = field(int, shape=(), ndarray=True)
    triplets_row_idx: qd.Tensor = field(int, shape=(TRIPLETS,), ndarray=True)
    triplets_col_idx: qd.Tensor = field(int, shape=(TRIPLETS,), ndarray=True)
    triplets_value: qd.Tensor = field(float, shape=(TRIPLETS * BLOCK_SCALARS,), ndarray=True)
    triplets_key: qd.Tensor = field(qd.u64, shape=(PADDED_TRIPLETS,), ndarray=True)
    triplets_source_idx: qd.Tensor = field(int, shape=(PADDED_TRIPLETS,), ndarray=True)
    keys_buffer: qd.Tensor = field(qd.u64, shape=(PADDED_TRIPLETS,), ndarray=True)
    sources_idx_buffer: qd.Tensor = field(int, shape=(PADDED_TRIPLETS,), ndarray=True)
    sorter: DynamicRadixSortScratch
    triplets_is_entry_end: qd.Tensor = field(int, shape=(PADDED_TRIPLETS,), ndarray=True)
    triplets_entry_idx: qd.Tensor = field(int, shape=(PADDED_TRIPLETS,), ndarray=True)
    scanner: DynamicExclusiveSumScratch
    n_entries: qd.Tensor = field(int, shape=(), ndarray=True)
    entries_row_idx: qd.Tensor = field(int, shape=(ENTRIES,), ndarray=True)
    entries_col_idx: qd.Tensor = field(int, shape=(ENTRIES,), ndarray=True)
    entries_value: qd.Tensor = field(float, shape=(ENTRIES * BLOCK_SCALARS,), ndarray=True)


def bcoo_matrix_sizes(capacity: int, block_shape: tuple[int, int], n_leading_entries: int = 0) -> dict:
    """Return the sizes of a matrix holding a bounded number of blocks of one shape.

    Parameters
    ----------
    capacity : int
        Maximum number of triplet blocks.
    block_shape : tuple[int, int]
        Row and column count of each dense block.
    n_leading_entries : int
        Number of entries the caller writes itself before those summed from the triplets. Defaults to 0.
    """
    n_padded_triplets = max(((max(capacity, 1) + 63) // 64) * 64, 64)
    return {
        TRIPLETS: capacity,
        PADDED_TRIPLETS: n_padded_triplets,
        ENTRIES: n_leading_entries + capacity,
        BLOCK_SCALARS: block_shape[0] * block_shape[1],
        BCOOMatrixScratch.sorter: dynamic_radix_sort_sizes(key_bits=64, capacity=n_padded_triplets),
        BCOOMatrixScratch.scanner: dynamic_exclusive_sum_sizes(n_padded_triplets),
    }


@qd.func
def func_add_by_key(i_key: int, value, out: qd.template(), n_components: qd.template() = 0):
    """Add a value into the entry of its key, -1 adding nothing.

    On GPU, the threads of a warp holding the same key sum their values first, so that runs of equal keys across
    consecutive threads cost one atomic addition each. Every lane of each warp takes part. A vector value of
    `n_components` components is summed component by component.
    """
    if qd.static(gs.backend == gs.cpu):
        if i_key >= 0:
            qd.atomic_add(out[i_key], value)
    else:
        tid = gs.qd_int(qd.simt.subgroup.invocation_id()) & 31
        i_key_prev, i_key_next = qd_slot_neighbors(tid, i_key)
        total = value
        is_tail = False
        if qd.static(n_components > 0):
            for k in qd.static(range(n_components)):
                total_k, is_tail = qd_segmented_sum(tid, i_key, i_key_prev, i_key_next, value[k])
                total[k] = total_k
        else:
            total, is_tail = qd_segmented_sum(tid, i_key, i_key_prev, i_key_next, value)
        if is_tail:
            qd.atomic_add(out[i_key], total)


@qd.func
def func_add_vec3_by_key(i_dof_key: int, value: qd.types.vector(3), out: qd.template()):
    """Add a 3-vector into 3 consecutive scalar entries starting at `i_dof_key`, -1 adding nothing.

    On GPU, the threads of a warp holding the same key sum their values first so runs of equal keys across consecutive
    threads cost one atomic addition per component. Every lane of each warp takes part.
    """
    if qd.static(gs.backend == gs.cpu):
        if i_dof_key >= 0:
            for k in qd.static(range(3)):
                qd.atomic_add(out[i_dof_key + k], value[k])
    else:
        tid = gs.qd_int(qd.simt.subgroup.invocation_id()) & 31
        i_key_prev, i_key_next = qd_slot_neighbors(tid, i_dof_key)
        total = qd.Vector.zero(gs.qd_float, 3)
        is_tail = False
        for k in qd.static(range(3)):
            total_k, is_tail = qd_segmented_sum(tid, i_dof_key, i_key_prev, i_key_next, value[k])
            total[k] = total_k
        if is_tail:
            for k in qd.static(range(3)):
                qd.atomic_add(out[i_dof_key + k], total[k])


@qd.func
def func_set_n_triplets(n_triplets: int, matrix: BCOOMatrixScratch):
    """Set the active triplet count, clamped to capacity, and the padded sort extent."""
    n_triplets_kept = qd.min(n_triplets, matrix.triplets_row_idx.shape[0])
    matrix.n_triplets[()] = n_triplets_kept
    matrix.n_padded_triplets[()] = qd.min((n_triplets_kept + 63) // 64 * 64, matrix.triplets_key.shape[0])


@qd.func
def func_write_triplet(i_t: int, i_row: int, j_row: int, block, matrix: BCOOMatrixScratch, is_symmetric: qd.template()):
    """Write a block into a triplet slot, dropping slots past the matrix capacity.

    A symmetric matrix stores a lower-triangle block as the transposed upper-triangle block.
    """
    if i_t < matrix.triplets_row_idx.shape[0]:
        i_row_stored = i_row
        j_row_stored = j_row
        block_stored = block
        if qd.static(is_symmetric):
            if i_row > j_row:
                i_row_stored = j_row
                j_row_stored = i_row
                block_stored = block.transpose()
        matrix.triplets_row_idx[i_t] = i_row_stored
        matrix.triplets_col_idx[i_t] = j_row_stored
        for i, j in qd.static(qd.ndrange(block.n, block.m)):
            matrix.triplets_value[i_t * (block.n * block.m) + i * block.m + j] = block_stored[i, j]


@qd.func
def func_read_entry(i_entry: int, matrix: BCOOMatrixScratch, block_rows: qd.template(), block_cols: qd.template()):
    """Return the row index, column index and dense block of a reduced entry."""
    block = qd.Matrix.zero(gs.qd_float, block_rows, block_cols)
    for i, j in qd.static(qd.ndrange(block_rows, block_cols)):
        block[i, j] = matrix.entries_value[i_entry * (block_rows * block_cols) + i * block_cols + j]
    return matrix.entries_row_idx[i_entry], matrix.entries_col_idx[i_entry], block


@qd.func(requires_top_level=True)
def func_compose_triplets_key(matrix: BCOOMatrixScratch):
    """Key every triplet by row then column, padding slots taking the maximum key so they sort last."""
    qd.loop_config(name="bcoo_compose_keys")
    for i_t in range(matrix.n_padded_triplets[()]):
        key = qd.u64(0xFFFFFFFFFFFFFFFF)
        if i_t < matrix.n_triplets[()]:
            key = (qd.u64(matrix.triplets_row_idx[i_t]) << qd.u64(32)) | qd.u64(matrix.triplets_col_idx[i_t])
        matrix.triplets_key[i_t] = key
        matrix.triplets_source_idx[i_t] = i_t


@qd.func(requires_top_level=True)
def func_mark_entry_ends(matrix: BCOOMatrixScratch):
    """Flag the last sorted triplet of every position, whose exclusive sum numbers the entries."""
    qd.loop_config(name="bcoo_mark_entry_ends")
    for i_t in range(matrix.n_padded_triplets[()]):
        is_entry_end = 0
        if i_t < matrix.n_triplets[()]:
            if i_t == matrix.n_triplets[()] - 1:
                is_entry_end = 1
            elif matrix.triplets_key[i_t] != matrix.triplets_key[i_t + 1]:
                is_entry_end = 1
        matrix.triplets_is_entry_end[i_t] = is_entry_end


@qd.func(requires_top_level=True)
def func_sort_triplets(matrix: BCOOMatrixScratch):
    """Sort the triplets by row then column and number the entries their positions make up."""
    func_compose_triplets_key(matrix)
    func_dynamic_radix_sort(
        matrix.triplets_key,
        matrix.keys_buffer,
        matrix.triplets_source_idx,
        matrix.sources_idx_buffer,
        matrix.n_padded_triplets,
        matrix.sorter,
        key_bits=64,
    )
    func_mark_entry_ends(matrix)
    func_dynamic_exclusive_sum(
        matrix.triplets_is_entry_end, matrix.triplets_entry_idx, matrix.n_padded_triplets, matrix.scanner
    )


@qd.func(requires_top_level=True)
def func_reduce_triplets(entry_start: int, matrix: BCOOMatrixScratch, block_scalars: qd.template()):
    """Sum the blocks of the sorted triplets into the entry of their position (see 'func_sort_triplets').

    The summed entries follow the `entry_start` entries the caller wrote before them.
    """
    BLOCK_DIM = qd.static(256)
    for _ in range(1):
        matrix.n_entries[()] = entry_start
    qd.loop_config(name="bcoo_clear_entries")
    for i_value in range(matrix.n_triplets[()] * block_scalars):
        matrix.entries_value[entry_start * block_scalars + i_value] = 0.0
    # Whole blocks run so every warp lane participates in segmented reduction (see 'func_add_by_key')
    qd.loop_config(name="bcoo_sum_triplets", block_dim=BLOCK_DIM)
    for i_blk, tid in qd.ndrange((matrix.n_triplets[()] + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
        i_t = i_blk * BLOCK_DIM + tid
        i_entry = gs.qd_int(-1)
        i_source = gs.qd_int(0)
        if i_t < matrix.n_triplets[()]:
            i_entry = entry_start + matrix.triplets_entry_idx[i_t]
            i_source = matrix.triplets_source_idx[i_t]
        for k in qd.static(range(block_scalars)):
            value = gs.qd_float(0.0)
            i_value = gs.qd_int(-1)
            if i_entry >= 0:
                value = matrix.triplets_value[i_source * block_scalars + k]
                i_value = i_entry * block_scalars + k
            func_add_by_key(i_value, value, matrix.entries_value)
    qd.loop_config(name="bcoo_publish_entries")
    for i_t in range(matrix.n_triplets[()]):
        if matrix.triplets_is_entry_end[i_t] != 0:
            i_entry = entry_start + matrix.triplets_entry_idx[i_t]
            key = matrix.triplets_key[i_t]
            matrix.entries_row_idx[i_entry] = gs.qd_int(key >> qd.u64(32))
            matrix.entries_col_idx[i_entry] = gs.qd_int(key & qd.u64(0xFFFFFFFF))
            if i_t == matrix.n_triplets[()] - 1:
                matrix.n_entries[()] = i_entry + 1
