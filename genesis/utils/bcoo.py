"""Symmetric block coordinate (BCOO) to warp-sliced ELLPACK (SELL-32) matrix built once per sparsity pattern and updated
by atomic-free triplet reduction.
"""

import quadrants as qd

import genesis as gs
from genesis.utils.data import Data, DataKind, Size, field
from genesis.utils.radix_sort import RadixSortScratch, func_radix_sort, radix_sort_sizes
from genesis.utils.simt import ExclusiveSumScratch, exclusive_sum_sizes, func_exclusive_sum, qd_block_max

# Row capacity (multiple of 32), warp count, triplet capacity, 64-padded triplet capacity, SELL-32 slots and block size
BCOO_ROWS = Size("bcoo_rows")
BCOO_WARPS = Size("bcoo_warps")
TRIPLETS = Size("triplets")
PADDED_TRIPLETS = Size("padded_triplets")
SELL_SLOTS = Size("sell_slots")
BLOCK_SCALARS = Size("block_scalars")


class BCOOMatrixScratch(Data, kind=DataKind.SCRATCH):
    """Sparse symmetric block coordinate (BCOO) matrix lowered into coalesced warp-sliced ELLPACK (SELL-32) layout.

    Writers emit upper-triangle triplet coordinates once per sparsity pattern (`func_build_bcoo_pattern`), including a
    diagonal triplet for every active row. Each 32-row warp stores its rows in interleaved slices of 32 lanes with
    structure-of-arrays `(BLOCK_SCALARS, SELL_SLOTS)` values so adjacent warp lanes read contiguous 128-byte cache
    lines. Every row's diagonal block lives at slice offset 0, and off-diagonal slots are sorted by column index for
    deterministic sparse matrix-vector accumulation and cache locality. Subsequent iterations write `triplets_value`
    alone and call `func_reduce_triplets_values` to sum triplets directly into `sell_values` without sorting or
    atomics.
    """

    n_rows: qd.Tensor = field(int, shape=(), ndarray=True)
    n_warps: qd.Tensor = field(int, shape=(), ndarray=True)
    n_triplets: qd.Tensor = field(int, shape=(), ndarray=True)
    n_padded_triplets: qd.Tensor = field(int, shape=(), ndarray=True)
    triplets_row_idx: qd.Tensor = field(int, shape=(TRIPLETS,), ndarray=True)
    triplets_col_idx: qd.Tensor = field(int, shape=(TRIPLETS,), ndarray=True)
    triplets_value: qd.Tensor = field(float, shape=(TRIPLETS * BLOCK_SCALARS,), ndarray=True)
    triplets_key: qd.Tensor = field(qd.u64, shape=(PADDED_TRIPLETS,), ndarray=True)
    triplets_source_idx: qd.Tensor = field(int, shape=(PADDED_TRIPLETS,), ndarray=True)
    keys_buffer: qd.Tensor = field(qd.u64, shape=(PADDED_TRIPLETS,), ndarray=True)
    triplets_source_idx_buffer: qd.Tensor = field(int, shape=(PADDED_TRIPLETS,), ndarray=True)
    sorter: RadixSortScratch
    triplets_is_entry_end: qd.Tensor = field(int, shape=(PADDED_TRIPLETS,), ndarray=True)
    triplets_entry_idx: qd.Tensor = field(int, shape=(PADDED_TRIPLETS,), ndarray=True)
    scanner: ExclusiveSumScratch
    n_entries: qd.Tensor = field(int, shape=(), ndarray=True)
    entries_row_idx: qd.Tensor = field(int, shape=(TRIPLETS,), ndarray=True)
    entries_col_idx: qd.Tensor = field(int, shape=(TRIPLETS,), ndarray=True)
    entries_triplet_start: qd.Tensor = field(int, shape=(TRIPLETS + 1,), ndarray=True)
    entries_sell_upper_idx: qd.Tensor = field(int, shape=(TRIPLETS,), ndarray=True)
    entries_sell_lower_idx: qd.Tensor = field(int, shape=(TRIPLETS,), ndarray=True)
    rows_n_nonzeros: qd.Tensor = field(int, shape=(BCOO_ROWS,), ndarray=True)
    rows_cursor: qd.Tensor = field(int, shape=(BCOO_ROWS,), ndarray=True)
    warps_n_nonzeros_max: qd.Tensor = field(int, shape=(BCOO_WARPS,), ndarray=True)
    warps_slice_start: qd.Tensor = field(int, shape=(BCOO_WARPS,), ndarray=True)
    warps_scanner: ExclusiveSumScratch
    sell_col_idx: qd.Tensor = field(int, shape=(SELL_SLOTS,), ndarray=True)
    sell_entry_tag: qd.Tensor = field(int, shape=(SELL_SLOTS,), ndarray=True)
    sell_values: qd.Tensor = field(float, shape=(BLOCK_SCALARS, SELL_SLOTS), ndarray=True)


def bcoo_matrix_sizes(
    max_rows: int, max_triplets: int, max_nonzeros_per_row: int, block_shape: tuple[int, int]
) -> dict[Size, int]:
    """Return sizes of a symmetric block coordinate (BCOO) to warp-sliced ELLPACK (SELL-32) matrix workspace.

    Parameters
    ----------
    max_rows : int
        Maximum number of block rows (rounded up to a multiple of 32).
    max_triplets : int
        Maximum number of input triplets.
    max_nonzeros_per_row : int
        Maximum number of nonzero blocks in any single row of the symmetric matrix.
    block_shape : tuple[int, int]
        Shape of each dense block.
    """
    n_rows_ = max(((max_rows + 31) // 32) * 32, 32)
    n_warps_ = n_rows_ // 32
    n_padded_triplets = max(((max(max_triplets, 1) + 63) // 64) * 64, 64)
    return {
        BCOO_ROWS: n_rows_,
        BCOO_WARPS: n_warps_,
        TRIPLETS: max(max_triplets, 1),
        PADDED_TRIPLETS: n_padded_triplets,
        SELL_SLOTS: max_nonzeros_per_row * n_rows_,
        BLOCK_SCALARS: block_shape[0] * block_shape[1],
        BCOOMatrixScratch.sorter: radix_sort_sizes(key_bits=64, capacity=n_padded_triplets),
        BCOOMatrixScratch.scanner: exclusive_sum_sizes(n_padded_triplets),
        BCOOMatrixScratch.warps_scanner: exclusive_sum_sizes(n_warps_),
    }


@qd.func
def func_set_n_triplets(n_rows: int, n_triplets: int, matrix: BCOOMatrixScratch):
    """Set the active row count, padded warp count, triplet count within capacity, and 64-padded sort extent."""
    n_triplets_kept = qd.min(n_triplets, matrix.triplets_row_idx.shape[0])
    n_rows_padded = ((n_rows + 31) // 32) * 32
    matrix.n_rows[()] = n_rows
    matrix.n_warps[()] = n_rows_padded >> 5
    matrix.n_triplets[()] = n_triplets_kept
    matrix.n_padded_triplets[()] = qd.min((n_triplets_kept + 63) // 64 * 64, matrix.triplets_key.shape[0])


@qd.func
def func_write_triplet_pattern(i_tri: int, i_row: int, j_row: int, matrix: BCOOMatrixScratch):
    """Write the (row, col) coordinates of a triplet slot, folding lower-triangle entries into the upper triangle."""
    if i_tri < matrix.triplets_row_idx.shape[0]:
        i_row_stored = i_row
        j_row_stored = j_row
        if i_row > j_row:
            i_row_stored = j_row
            j_row_stored = i_row
        matrix.triplets_row_idx[i_tri] = i_row_stored
        matrix.triplets_col_idx[i_tri] = j_row_stored


@qd.func
def func_write_triplet_value(i_tri: int, i_row: int, j_row: int, block, matrix: BCOOMatrixScratch):
    """Write the block values of a triplet slot, transposing when symmetric folding swapped its coordinates."""
    if i_tri < matrix.triplets_row_idx.shape[0]:
        block_stored = block
        if i_row > j_row:
            block_stored = block.transpose()
        for i, j in qd.static(qd.ndrange(block.n, block.m)):
            matrix.triplets_value[i_tri * (block.n * block.m) + i * block.m + j] = block_stored[i, j]


@qd.func
def func_add_triplet_value(i_tri: int, i_row: int, j_row: int, block, matrix: BCOOMatrixScratch):
    """Add a block to a triplet slot already written by the same thread (see 'func_write_triplet_value')."""
    if i_tri < matrix.triplets_row_idx.shape[0]:
        block_stored = block
        if i_row > j_row:
            block_stored = block.transpose()
        for i, j in qd.static(qd.ndrange(block.n, block.m)):
            i_val = i_tri * (block.n * block.m) + i * block.m + j
            matrix.triplets_value[i_val] = matrix.triplets_value[i_val] + block_stored[i, j]


@qd.func
def func_read_sell_block(i_slot: int, matrix: BCOOMatrixScratch, block_rows: qd.template(), block_cols: qd.template()):
    """Return the dense block stored at a coalesced warp-sliced ELLPACK (SELL-32) slot."""
    block = qd.Matrix.zero(gs.qd_float, block_rows, block_cols)
    for i, j in qd.static(qd.ndrange(block_rows, block_cols)):
        block[i, j] = matrix.sell_values[i * block_cols + j, i_slot]
    return block


@qd.func(requires_top_level=True)
def func_reduce_triplets_values(matrix: BCOOMatrixScratch, block_rows: qd.template(), block_cols: qd.template()):
    """Sum triplet blocks for each unique entry directly into symmetric warp-sliced ELLPACK (SELL-32) slots."""
    BLOCK_SIZE = qd.static(block_rows * block_cols)
    qd.loop_config(name="bcoo_reduce_values")
    for i_entry in range(matrix.n_entries[()]):
        i_tri_start = matrix.entries_triplet_start[i_entry]
        i_tri_end = matrix.entries_triplet_start[i_entry + 1]
        block = qd.Matrix.zero(gs.qd_float, block_rows, block_cols)
        for i_tri in range(i_tri_start, i_tri_end):
            i_src = matrix.triplets_source_idx[i_tri]
            for i, j in qd.static(qd.ndrange(block_rows, block_cols)):
                block[i, j] += matrix.triplets_value[i_src * BLOCK_SIZE + i * block_cols + j]
        i_slot_upper = matrix.entries_sell_upper_idx[i_entry]
        for i, j in qd.static(qd.ndrange(block_rows, block_cols)):
            matrix.sell_values[i * block_cols + j, i_slot_upper] = block[i, j]
        i_slot_lower = matrix.entries_sell_lower_idx[i_entry]
        if i_slot_lower >= 0:
            for i, j in qd.static(qd.ndrange(block_rows, block_cols)):
                matrix.sell_values[i * block_cols + j, i_slot_lower] = block[j, i]


@qd.func(requires_top_level=True)
def func_build_bcoo_pattern(matrix: BCOOMatrixScratch):
    """Sort triplets by (row, col) and build the deterministic symmetric warp-sliced ELLPACK (SELL-32) structure."""
    qd.loop_config(name="bcoo_compose_keys")
    for i_tri in range(matrix.n_padded_triplets[()]):
        key = qd.u64(0xFFFFFFFFFFFFFFFF)
        if i_tri < matrix.n_triplets[()]:
            key = (qd.u64(matrix.triplets_row_idx[i_tri]) << qd.u64(32)) | qd.u64(matrix.triplets_col_idx[i_tri])
        matrix.triplets_key[i_tri] = key
        matrix.triplets_source_idx[i_tri] = i_tri

    func_radix_sort(
        matrix.triplets_key,
        matrix.keys_buffer,
        matrix.triplets_source_idx,
        matrix.triplets_source_idx_buffer,
        matrix.n_padded_triplets,
        matrix.sorter,
        key_bits=64,
    )

    qd.loop_config(name="bcoo_mark_entry_ends")
    for i_tri in range(matrix.n_padded_triplets[()]):
        is_entry_end = 0
        if i_tri < matrix.n_triplets[()]:
            if i_tri == matrix.n_triplets[()] - 1:
                is_entry_end = 1
            elif matrix.triplets_key[i_tri] != matrix.triplets_key[i_tri + 1]:
                is_entry_end = 1
        matrix.triplets_is_entry_end[i_tri] = is_entry_end

    func_exclusive_sum(
        matrix.triplets_is_entry_end, matrix.triplets_entry_idx, matrix.n_padded_triplets, matrix.scanner
    )

    for _ in range(1):
        matrix.n_entries[()] = 0
        matrix.entries_triplet_start[0] = 0
    qd.loop_config(name="bcoo_clear_row_counts")
    for i_row in range(matrix.n_warps[()] * 32):
        matrix.rows_n_nonzeros[i_row] = 0
        # Slot 0 of every row is reserved for its diagonal block
        matrix.rows_cursor[i_row] = 1
    qd.loop_config(name="bcoo_publish_entries")
    for i_tri in range(matrix.n_triplets[()]):
        if matrix.triplets_is_entry_end[i_tri] != 0:
            i_entry = matrix.triplets_entry_idx[i_tri]
            key = matrix.triplets_key[i_tri]
            i_row = gs.qd_int(key >> qd.u64(32))
            j_row = gs.qd_int(key & qd.u64(0xFFFFFFFF))
            matrix.entries_row_idx[i_entry] = i_row
            matrix.entries_col_idx[i_entry] = j_row
            matrix.entries_triplet_start[i_entry + 1] = i_tri + 1
            qd.atomic_add(matrix.rows_n_nonzeros[i_row], 1)
            if i_row != j_row:
                qd.atomic_add(matrix.rows_n_nonzeros[j_row], 1)
            if i_tri == matrix.n_triplets[()] - 1:
                matrix.n_entries[()] = i_entry + 1
    if qd.static(gs.backend == gs.cpu):
        for i_warp in range(matrix.n_warps[()]):
            n_nonzeros_max = gs.qd_int(0)
            for i_lane in range(32):
                n_nonzeros_max = qd.max(n_nonzeros_max, matrix.rows_n_nonzeros[i_warp * 32 + i_lane])
            matrix.warps_n_nonzeros_max[i_warp] = n_nonzeros_max
    else:
        qd.loop_config(name="bcoo_warp_max_nnz", block_dim=32)
        for i_warp, i_lane in qd.ndrange(matrix.n_warps[()], 32):
            n_nonzeros_max = qd_block_max(matrix.rows_n_nonzeros[i_warp * 32 + i_lane])
            if i_lane == 0:
                matrix.warps_n_nonzeros_max[i_warp] = n_nonzeros_max

    func_exclusive_sum(matrix.warps_n_nonzeros_max, matrix.warps_slice_start, matrix.n_warps, matrix.warps_scanner)

    qd.loop_config(name="bcoo_assign_sell_slots")
    for i_entry in range(matrix.n_entries[()]):
        i_row = matrix.entries_row_idx[i_entry]
        j_row = matrix.entries_col_idx[i_entry]
        if i_row == j_row:
            i_slot_upper = matrix.warps_slice_start[i_row >> 5] * 32 + (i_row & 31)
            matrix.entries_sell_upper_idx[i_entry] = i_slot_upper
            matrix.entries_sell_lower_idx[i_entry] = -1
            matrix.sell_col_idx[i_slot_upper] = j_row
            matrix.sell_entry_tag[i_slot_upper] = i_entry * 2
        else:
            k_upper = qd.atomic_add(matrix.rows_cursor[i_row], 1)
            i_slot_upper = (matrix.warps_slice_start[i_row >> 5] + k_upper) * 32 + (i_row & 31)
            matrix.sell_col_idx[i_slot_upper] = j_row
            matrix.sell_entry_tag[i_slot_upper] = i_entry * 2
            k_lower = qd.atomic_add(matrix.rows_cursor[j_row], 1)
            i_slot_lower = (matrix.warps_slice_start[j_row >> 5] + k_lower) * 32 + (j_row & 31)
            matrix.sell_col_idx[i_slot_lower] = i_row
            matrix.sell_entry_tag[i_slot_lower] = i_entry * 2 + 1

    # Sort each row's off-diagonal slots by column index so SpMV accumulation order is deterministic and cache-friendly
    qd.loop_config(name="bcoo_sort_sell_rows")
    for i_row in range(matrix.n_rows[()]):
        n_nonzeros = matrix.rows_n_nonzeros[i_row]
        i_slot_base = matrix.warps_slice_start[i_row >> 5] * 32 + (i_row & 31)
        for i_slot_a_ in range(1, n_nonzeros):
            i_slot_a = i_slot_base + i_slot_a_ * 32
            col_min = matrix.sell_col_idx[i_slot_a]
            tag_min = matrix.sell_entry_tag[i_slot_a]
            i_slot_min = i_slot_a
            for i_slot_b_ in range(i_slot_a_ + 1, n_nonzeros):
                i_slot_b = i_slot_base + i_slot_b_ * 32
                col_b = matrix.sell_col_idx[i_slot_b]
                if col_b < col_min:
                    col_min = col_b
                    tag_min = matrix.sell_entry_tag[i_slot_b]
                    i_slot_min = i_slot_b
            if i_slot_min != i_slot_a:
                matrix.sell_col_idx[i_slot_min] = matrix.sell_col_idx[i_slot_a]
                matrix.sell_entry_tag[i_slot_min] = matrix.sell_entry_tag[i_slot_a]
                matrix.sell_col_idx[i_slot_a] = col_min
                matrix.sell_entry_tag[i_slot_a] = tag_min
            i_entry = tag_min >> 1
            if (tag_min & 1) == 0:
                matrix.entries_sell_upper_idx[i_entry] = i_slot_a
            else:
                matrix.entries_sell_lower_idx[i_entry] = i_slot_a
