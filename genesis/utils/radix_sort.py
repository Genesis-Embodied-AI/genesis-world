"""Stable radix sort of unsigned keys together with their permutation, over a number of keys read on the device."""

import quadrants as qd

import genesis as gs
from genesis.utils.data import Data, DataKind, Size, field

# The digits of a pass (one byte of a key) and the chunks of a CPU pass
RADIX_DIGITS = 256
CPU_CHUNKS = 256
# Staircase depth of the GPU histogram scan (256**4 > 2**31 covers every positive 32-bit count)
GPU_SCAN_DEPTH = 4

RADIX_SCRATCH = Size("radix_scratch")
RADIX_CHUNKS = Size("radix_chunks")


class RadixSortScratch(Data, kind=DataKind.SCRATCH):
    """Workspace of a stable radix sort of keys and of their permutation.

    On GPU, `scratch` holds the tile histograms and scan staircase of `qd.algorithms.sort`. On CPU, `chunk_offsets`
    holds the next output slot of every digit of every chunk.
    """

    scratch: qd.Tensor = field(qd.u32, shape=(RADIX_SCRATCH,), ndarray=True)
    chunk_offsets: qd.Tensor = field(int, shape=(RADIX_CHUNKS, RADIX_DIGITS), ndarray=True)


def radix_sort_sizes(key_bits: int, capacity: int) -> dict[Size, int]:
    """Return the sizes of the workspace of a sort over a bounded number of keys.

    Parameters
    ----------
    key_bits : int
        Width of the unsigned keys in bits, 32 or 64.
    capacity : int
        Maximum number of keys the sort covers.
    """
    assert key_bits in (32, 64)
    if gs.backend == gs.cpu:
        return {RADIX_SCRATCH: 1, RADIX_CHUNKS: CPU_CHUNKS}
    return {
        RADIX_SCRATCH: qd.algorithms.sort_scratch_slots(max(capacity, 1), GPU_SCAN_DEPTH),
        RADIX_CHUNKS: 1,
    }


@qd.func
def _func_key_digit(i_pass: int, key, key_bits: qd.template()):
    """Return the byte digit of a key sorted in one pass, from the least significant byte upward."""
    i_digit = gs.qd_int(0)
    if qd.static(key_bits == 32):
        i_digit = gs.qd_int((key >> qd.u32(8 * i_pass)) & qd.u32(255))
    else:
        i_digit = gs.qd_int((key >> qd.u64(8 * i_pass)) & qd.u64(255))
    return i_digit


@qd.func(requires_top_level=True)
def _func_cpu_pass(
    i_pass: int,
    keys_in: qd.Tensor,
    keys_out: qd.Tensor,
    permutation_in: qd.Tensor,
    permutation_out: qd.Tensor,
    n_keys: qd.Tensor,
    sorter: RadixSortScratch,
    key_bits: qd.template(),
):
    """Scatter the keys and the permutation by their digit of a pass, chunk by chunk."""
    n_chunks = sorter.chunk_offsets.shape[0]
    qd.loop_config(name="radix_sort_cpu_count")
    for i_chunk_ in range(n_chunks):
        for i_digit in range(256):
            sorter.chunk_offsets[i_chunk_, i_digit] = 0
        chunk_size = (n_keys[()] + n_chunks - 1) // n_chunks
        for i_in in range(i_chunk_ * chunk_size, qd.min(i_chunk_ * chunk_size + chunk_size, n_keys[()])):
            i_digit = _func_key_digit(i_pass, keys_in[i_in], key_bits)
            sorter.chunk_offsets[i_chunk_, i_digit] = sorter.chunk_offsets[i_chunk_, i_digit] + 1
    for _ in range(1):
        n_keys_before = gs.qd_int(0)
        for i_digit in range(256):
            for i_chunk_ in range(n_chunks):
                count = sorter.chunk_offsets[i_chunk_, i_digit]
                sorter.chunk_offsets[i_chunk_, i_digit] = n_keys_before
                n_keys_before += count
    qd.loop_config(name="radix_sort_cpu_scatter")
    for i_chunk_ in range(n_chunks):
        chunk_size = (n_keys[()] + n_chunks - 1) // n_chunks
        for i_in in range(i_chunk_ * chunk_size, qd.min(i_chunk_ * chunk_size + chunk_size, n_keys[()])):
            key = keys_in[i_in]
            i_digit = _func_key_digit(i_pass, key, key_bits)
            i_out = sorter.chunk_offsets[i_chunk_, i_digit]
            sorter.chunk_offsets[i_chunk_, i_digit] = i_out + 1
            keys_out[i_out] = key
            permutation_out[i_out] = permutation_in[i_in]


@qd.func(requires_top_level=True)
def func_radix_sort(
    keys: qd.Tensor,
    keys_buffer: qd.Tensor,
    permutation: qd.Tensor,
    permutation_buffer: qd.Tensor,
    n_keys: qd.Tensor,
    sorter: RadixSortScratch,
    key_bits: qd.template(),
):
    """Sort the leading keys of an array stably together with their permutation, in place.

    The sort covers the first `n_keys[()]` keys. The buffers hold the output of every other pass. The passes are even in
    number, so the sorted keys land back in the input arrays.
    """
    SCAN_DEPTH = qd.static(4)
    if qd.static(gs.backend == gs.cpu):
        for i_pass in qd.static(range(key_bits // 8)):
            if qd.static(i_pass % 2 == 0):
                _func_cpu_pass(i_pass, keys, keys_buffer, permutation, permutation_buffer, n_keys, sorter, key_bits)
            else:
                _func_cpu_pass(i_pass, keys_buffer, keys, permutation_buffer, permutation, n_keys, sorter, key_bits)
    else:
        if qd.static(key_bits == 32):
            qd.algorithms.sort(
                keys, keys_buffer, permutation, permutation_buffer, sorter.scratch, n_keys, qd.u32, True, 32, SCAN_DEPTH
            )
        else:
            qd.algorithms.sort(
                keys, keys_buffer, permutation, permutation_buffer, sorter.scratch, n_keys, qd.u64, True, 64, SCAN_DEPTH
            )
