import math

import numpy as np

import quadrants as qd

import genesis as gs
from genesis.utils.data import ENVS, Data, DataKind, Size, field
from genesis.utils.misc import qd_isfinite

# The base-2 logarithm of the lanes of a block, the unit of the subgroup helpers below
BLOCK_LOG2_LANES = 5


def requires_deterministic_accumulation() -> bool:
    """Return whether the accumulations of parallel threads must be independent of the order of the threads.

    These are the atomic adds, scatters and sums of terms from several threads. This holds with deterministic algorithms,
    except on a single thread of the CPU, which accumulates in a fixed order already.
    """
    return gs.use_deterministic_algorithms and not (gs.backend == gs.cpu and qd.cfg.cpu_max_num_threads == 1)


@qd.func
def qd_block_sum(value, log2_size: qd.template() = 5):
    """Sum a value over the lanes of a block, every lane receiving the bits the first lane of its block holds.

    A block is 2**log2_size consecutive lanes of the subgroup, so a subgroup wider than the block (64-lane AMDGPU
    wavefronts) holds several blocks, each summed on its own. A block of a single lane returns its value, so that code
    written over a lane count runs on a backend without subgroups.
    """
    value_sum = value
    if qd.static(log2_size > 0):
        # The butterfly adds the same operands on the two lanes of every pair, but the compiler contracts the multiply
        # that produced a lane's own operand into that add, so the two lanes round differently, and a decision every
        # lane takes on the sum then diverges. The source lane differs between the blocks of a subgroup, which SPIR-V
        # allows for a shuffle alone, its broadcast requiring the same source lane on every lane of the subgroup.
        value_sum = qd.simt.subgroup.reduce_all_add_tiled(value, log2_size)
        value_sum = qd.simt.subgroup.shuffle(
            value_sum, qd.u32(qd.simt.subgroup.invocation_id() >> log2_size << log2_size)
        )
    return value_sum


@qd.func
def qd_block_scan(value, log2_size: qd.template() = 5):
    """Inclusive prefix sum of a value over the lanes of a block, returning this lane's prefix and the block total.

    Every lane receives as total the bits the last lane of its block holds, so every lane carries the same running
    count across chunks. See qd_block_sum for the blocks, the source lane and a single-lane block.
    """
    value_incl = value
    value_total = value
    if qd.static(log2_size > 0):
        value_incl = qd.simt.subgroup.inclusive_add_tiled(value, log2_size)
        value_total = qd.simt.subgroup.shuffle(
            value_incl, qd.u32(qd.simt.subgroup.invocation_id() | ((1 << log2_size) - 1))
        )
    return value_incl, value_total


@qd.func
def qd_block_min(value):
    """Minimum of a value over the 32 lanes of a block, every lane receiving the bits the first lane of its block holds.

    See qd_block_sum for the blocks and the source lane.
    """
    value_min = qd.simt.subgroup.reduce_all_min_tiled(value, 5)
    return qd.simt.subgroup.shuffle(value_min, qd.u32(qd.simt.subgroup.invocation_id() >> 5 << 5))


@qd.func
def qd_block_max(value):
    """Maximum of a value over the 32 lanes of a block, every lane receiving the bits the first lane of its block holds.

    See qd_block_sum for the blocks and the source lane.
    """
    value_max = qd.simt.subgroup.reduce_all_max_tiled(value, 5)
    return qd.simt.subgroup.shuffle(value_max, qd.u32(qd.simt.subgroup.invocation_id() >> 5 << 5))


@qd.func
def qd_block_shuffle(value, i_lane):
    """Read a value from lane i_lane of the 32 lanes of a block, every lane of the block receiving it.

    See qd_block_sum for the blocks and the source lane.
    """
    return qd.simt.subgroup.shuffle(value, qd.u32((qd.simt.subgroup.invocation_id() >> 5 << 5) + i_lane))


@qd.func
def qd_block_ballot(predicate):
    """Mask of the lanes of a block that a predicate holds on, every lane of the block receiving it.

    Bit i of the mask stands for lane i of the block, see qd_block_sum for the blocks. Every lane of the subgroup takes
    part in the vote.
    """
    lane_base = qd.simt.subgroup.invocation_id() >> 5 << 5
    ballot = qd.simt.subgroup.ballot(qd.cast(predicate, qd.i32))
    return qd.u32((ballot >> qd.u64(lane_base)) & qd.u64(0xFFFFFFFF))


@qd.func
def qd_block_mask_rank(mask: qd.u32):
    """Count the lanes before this one and the total in a mask from qd_block_ballot.

    The first count is the destination of a selected lane when compacting the block in lane order. Counting bits
    avoids a full prefix sum when each lane contributes at most one entry.
    """
    i_lane = qd.simt.subgroup.invocation_id() % 32
    before = mask & ((qd.u32(1) << qd.u32(i_lane)) - qd.u32(1))
    return qd.cast(qd.math.popcnt(before), gs.qd_int), qd.cast(qd.math.popcnt(mask), gs.qd_int)


@qd.func
def qd_block_all(predicate):
    """Whether a predicate holds on every one of the 32 lanes of a block, every lane of the block receiving the answer.

    See qd_block_sum for the blocks. A vote over the whole subgroup would also read the lanes beyond a block that no
    thread runs (the upper half of a 64-lane AMDGPU wavefront running a 32-lane block), whose values are undefined.
    """
    return qd.simt.subgroup.all_true_tiled(predicate, 5) != 0


@qd.func
def qd_block_any(predicate, log2_size: qd.template() = 5):
    """Whether a predicate holds on any of the lanes of a block, every lane of the block receiving the answer.

    See qd_block_all for the lanes taking part in the vote, and qd_block_sum for the blocks and a single-lane block.
    """
    is_any = predicate
    if qd.static(log2_size > 0):
        is_any = qd.simt.subgroup.any_true_tiled(predicate, log2_size) != 0
    return is_any


@qd.func
def qd_warp_sync(backend: qd.template()):
    """Synchronize the lanes of a warp, each lane then reading what the others wrote before, in global memory included.

    Every lane of the warp must call it.
    """
    # The sync of a subgroup orders the memory accesses on CUDA alone. Elsewhere it takes a fence on both sides, the
    # first for the writes that precede it and the second for the reads that follow.
    if qd.static(backend != gs.cuda):
        qd.simt.subgroup.mem_fence()
    qd.simt.subgroup.sync()
    if qd.static(backend != gs.cuda):
        qd.simt.subgroup.mem_fence()


@qd.func
def qd_warps_sync(n_warps: int, backend: qd.template()):
    """Synchronize the warps running one job of a thread block, with a barrier of the whole block if there are several.

    A job running on a single warp syncs that warp alone, so that the warps of a block may each run a job of their own,
    such as one environment per warp, whose barriers fall at different points. Every warp running the job must call it
    with the same count.
    """
    if n_warps > 1:
        qd.simt.block.sync()
    else:
        qd_warp_sync(backend)


@qd.func
def qd_tile_cholesky(A: qd.template(), n_cols: int, eps: float, tile_dim: qd.template()):
    """Factor in place the leading block of a register tile of tile_dim lanes, A = L @ L^T with L its lower triangle.

    The rest of the tile, past the n_cols first rows and columns, must hold the identity and is left as is. A pivot is at
    least the square root of eps, read by the lane holding its row.
    """
    # FIXME: belongs in quadrants - this is 'cholesky_' of the tile with a runtime column count, which spares a system
    # narrower than the tile the columns past its size, the longest ones to compute.
    tid = qd.i32(qd.simt.subgroup.invocation_id())
    norm_sq = gs.qd_float(0.0)
    for k in qd.static(range(tile_dim)):
        if k < n_cols:
            L_kk = gs.qd_float(0.0)
            if tid == k:
                L_kk = qd.sqrt(qd.max(A.r[k] - norm_sq, eps))
                A.r[k] = L_kk
            L_kk = qd.simt.subgroup.shuffle(L_kk, qd.u32(k))
            # Two partial sums, which halves the chain of dependent additions
            dot_0 = gs.qd_float(0.0)
            dot_1 = gs.qd_float(0.0)
            for j in qd.static(range(k)):
                L_kj = qd.simt.subgroup.shuffle(A.r[j], qd.u32(k))
                if qd.static(j % 2 == 0):
                    dot_0 = dot_0 + L_kj * A.r[j]
                else:
                    dot_1 = dot_1 + L_kj * A.r[j]
            if tid > k and tid < n_cols:
                L_ik = (A.r[k] - (dot_0 + dot_1)) / L_kk
                A.r[k] = L_ik
                norm_sq = norm_sq + L_ik**2


@qd.func
def qd_lane_vector_get(v, i, block_dim: qd.template()):
    """Read entry i of a vector spread over the lanes of a block, every lane receiving it.

    Lane tid holds entries tid + k * block_dim of the vector in v[k], so the entry is broadcast from lane
    i % block_dim, which reads it from its register v[i // block_dim].
    """
    k_owner = i // block_dim
    v_owner = v[0]
    for k in qd.static(range(1, v.n)):
        if k == k_owner:
            v_owner = v[k]
    return qd.simt.subgroup.broadcast(v_owner, qd.u32(i - k_owner * block_dim))


@qd.func
def qd_lane_local_get(values: qd.template(), i_chunk_: int, block_dim: qd.template()):
    """Read an entry of the share of a buffer spread over the lanes of a block that this lane holds.

    The entry read is i_chunk_, see qd_lane_vector_get for the layout. The entries of a vector are scalars, those of a
    matrix its rows. With several lanes, the entry is selected among the few entries of the share by a static unroll,
    which keeps the share in registers where a runtime index would place it in local memory. A single lane holds the
    whole buffer and indexes it. The buffer is read in place, as the share of a single lane is the whole buffer.
    """
    if qd.static(len(values.get_shape()) == 2):
        row = values[0, :]
        if qd.static(block_dim > 1):
            for k in qd.static(range(1, values.n)):
                if k == i_chunk_:
                    row = values[k, :]
        else:
            row = qd.Vector([values[i_chunk_, j] for j in qd.static(range(values.m))])
        return row
    else:
        value = values[0]
        if qd.static(block_dim > 1):
            for k in qd.static(range(1, values.n)):
                if k == i_chunk_:
                    value = values[k]
        else:
            value = values[i_chunk_]
        return value


@qd.func
def qd_lane_local_set(values: qd.template(), i_chunk_: int, value, block_dim: qd.template()):
    """Replace in place an entry of the share of a buffer spread over the lanes of a block that this lane holds.

    Entry i_chunk_ takes value. See qd_lane_vector_get for the layout and qd_lane_local_get for the selection.
    """
    if qd.static(len(values.get_shape()) == 2):
        if qd.static(block_dim > 1):
            for k in qd.static(range(values.n)):
                if k == i_chunk_:
                    values[k, :] = value
        else:
            for j in qd.static(range(values.m)):
                values[i_chunk_, j] = value[j]
    elif qd.static(block_dim > 1):
        for k in qd.static(range(values.n)):
            if k == i_chunk_:
                values[k] = value
    else:
        values[i_chunk_] = value


@qd.func
def qd_lane_slot_read(values: qd.template(), k: int, block_dim: qd.template()):
    """Read a slot of a buffer spread over the lanes of a block, every lane of the block receiving it.

    The slot read is k, a scalar for a vector and a row for a matrix (see qd_lane_local_get). See qd_lane_vector_get for
    the layout. Every lane of the block must call it with the same k.
    """
    if qd.static(len(values.get_shape()) == 2):
        row = values[0, :]
        if qd.static(block_dim > 1):
            row = qd.Vector([qd_lane_vector_get(values[:, j], k, block_dim) for j in qd.static(range(values.m))])
        else:
            row = qd.Vector([values[k, j] for j in qd.static(range(values.m))])
        return row
    else:
        value = values[0]
        if qd.static(block_dim > 1):
            value = qd_lane_vector_get(values, k, block_dim)
        else:
            value = values[k]
        return value


@qd.func
def qd_block_solve_ltdl(tid: int, b: qd.template(), D_inv: qd.template(), sh_L: qd.template(), n: int):
    """Solve L^T D L x = b with a warp, where D is diagonal and L unit lower triangular.

    Each lane owns the same strided rows of the right-hand sides, inverse diagonal and solution, as in
    qd_lane_slot_read. The strict lower triangle is packed by row in shared memory. Broadcast each solved row once and
    subtract its contribution from every remaining equation. All lanes must enter both sweeps.
    """
    N_LANES = qd.static(32)
    x = b
    for j_rev in range(n - 1):
        j = n - 1 - j_rev
        x_j = qd_lane_slot_read(x, j, N_LANES)
        for k in qd.static(range(x.n)):
            i = k * N_LANES + tid
            if i < j:
                x_i = qd_lane_local_get(x, k, N_LANES) - sh_L[j * (j - 1) // 2 + i] * x_j
                qd_lane_local_set(x, k, x_i, N_LANES)
    for k in qd.static(range(x.n)):
        x_i = qd_lane_local_get(x, k, N_LANES) * D_inv[k]
        qd_lane_local_set(x, k, x_i, N_LANES)
    for j in range(n - 1):
        x_j = qd_lane_slot_read(x, j, N_LANES)
        for k in qd.static(range(x.n)):
            i = k * N_LANES + tid
            if j < i and i < n:
                x_i = qd_lane_local_get(x, k, N_LANES) - sh_L[i * (i - 1) // 2 + j] * x_j
                qd_lane_local_set(x, k, x_i, N_LANES)
    return x


@qd.func
def qd_lane_slot_gather(values: qd.template(), k: int, block_dim: qd.template()):
    """Read a slot of a buffer spread over the lanes of a block, each lane naming a slot of its own.

    The slot read is k, a scalar for a vector and a row for a matrix (see qd_lane_local_get). See qd_lane_vector_get for
    the layout. Every lane of the block must call it, unlike qd_lane_slot_read, whose slot is the same on every lane.
    """
    if qd.static(len(values.get_shape()) == 2):
        row = values[0, :]
        if qd.static(block_dim > 1):
            for i_chunk_ in qd.static(range(values.n)):
                row_k = qd.Vector(
                    [qd_block_shuffle(values[i_chunk_, j], k % block_dim) for j in qd.static(range(values.m))]
                )
                if i_chunk_ == k // block_dim:
                    row = row_k
        else:
            row = qd.Vector([values[k, j] for j in qd.static(range(values.m))])
        return row
    else:
        value = values[0]
        if qd.static(block_dim > 1):
            for i_chunk_ in qd.static(range(values.n)):
                value_k = qd_block_shuffle(values[i_chunk_], k % block_dim)
                if i_chunk_ == k // block_dim:
                    value = value_k
        else:
            value = values[k]
        return value


@qd.func
def qd_lane_slot_write(values: qd.template(), k: int, value, tid: int, block_dim: qd.template()):
    """Replace in place a slot of a buffer spread over the lanes of a block, on the lane holding it.

    Slot k takes value. See qd_lane_vector_get for the layout.
    """
    if k % block_dim == tid:
        qd_lane_local_set(values, k // block_dim, value, block_dim)


@qd.func
def qd_lane_slot_min(k: int, n_slots: int, n_chunks: qd.template(), block_dim: qd.template()):
    """Lowest of the slots the lanes of a block name, every lane of the block receiving it.

    Each lane names one of the slots it holds, or n_slots for none (see qd_lane_vector_get for the layout). The slots
    are taken chunk by chunk, the lowest lane naming a slot of the lowest chunk holding the lowest slot, which a ballot
    of the lanes finds where a min-reduction would take a shuffle per halving.
    """
    k_min = n_slots
    for i_chunk_ in qd.static(range(n_chunks)):
        lanes = qd_block_ballot(k < n_slots and k // block_dim == i_chunk_)
        if k_min == n_slots and lanes != 0:
            k_min = i_chunk_ * block_dim + qd.cast(qd.math.ffs(lanes), gs.qd_int) - 1
    return k_min


@qd.func
def qd_lane_mask_pop_first(masks: qd.template(), n_slots: int, block_dim: qd.template()):
    """Lowest slot a mask of lane-spread slots holds, cleared from the mask in place.

    Bit i of chunk r of the mask stands for slot r * block_dim + i, see qd_lane_vector_get for the layout. The slot is
    n_slots when the mask holds none.
    """
    k = n_slots
    for i_chunk_ in qd.static(range(masks.n)):
        if k == n_slots and masks[i_chunk_] != 0:
            k = i_chunk_ * block_dim + qd.cast(qd.math.ffs(masks[i_chunk_]), gs.qd_int) - 1
            masks[i_chunk_] = masks[i_chunk_] & (masks[i_chunk_] - 1)
    return k


@qd.func
def qd_is_lane_slot_seen(values: qd.template(), n_values: int, value: int, tid: int, block_dim: qd.template()):
    """Whether a value is among the leading slots of a buffer spread over the lanes of a block.

    The first n_values slots are searched. See qd_lane_vector_get for the layout. Every lane of the block must call it
    with the same arguments but tid.
    """
    N_CHUNKS = qd.static(values.n)
    is_seen = False
    for i_chunk_ in range(N_CHUNKS):
        if i_chunk_ * block_dim + tid < n_values and qd_lane_local_get(values, i_chunk_, block_dim) == value:
            is_seen = True
    if qd.static(block_dim > 1):
        is_seen = qd_block_any(is_seen)
    return is_seen


@qd.func
def func_count_equal_keys(i_key: int, keys: qd.types.ndarray()):
    """Return the length of a run of equal keys at its first entry and zero at all subsequent entries."""
    key = keys[i_key]
    is_first = True
    if i_key > 0:
        is_first = keys[i_key - 1] != key
    n_keys = 0
    if is_first:
        n_keys = 1
        for j_key in range(i_key + 1, keys.shape[0]):
            if keys[j_key] != key:
                break
            n_keys += 1
    return n_keys


@qd.func
def qd_slot_neighbors(tid, i_slot):
    """Slots of the two neighboring lanes of a 32-lane chunk, the inputs of qd_segment_bounds."""
    i_slot_prev = qd.simt.subgroup.shuffle_up(i_slot, qd.u32(1))
    i_slot_next = qd.simt.subgroup.shuffle_down(i_slot, qd.u32(1))
    return i_slot_prev, i_slot_next


@qd.func
def qd_segment_bounds(tid, i_slot, i_slot_prev, i_slot_next):
    """Whether lane tid of a 32-lane chunk opens and whether it closes the run of lanes sharing slot i_slot.

    i_slot_prev and i_slot_next are the slots of the neighboring lanes, a lane holding no item carrying slot -1. The
    chunk boundary closes every run, and the tail lane alone writes a segment out so segments accumulate in chunk order.
    """
    WARP_SIZE = qd.static(32)
    is_head = 1
    if tid > 0 and i_slot_prev == i_slot:
        is_head = 0
    is_tail = i_slot >= 0 and (tid == WARP_SIZE - 1 or i_slot_next != i_slot)
    return is_head, is_tail


@qd.func
def qd_segmented_sum_head(value, is_head: int):
    """Sum value over the lanes of a 32-lane chunk bounded by precomputed segment-head flags `is_head`."""
    return qd.simt.subgroup.segmented_reduce_add_tiled(value, is_head, 5)


@qd.func
def qd_segmented_sum(tid, i_slot, i_slot_prev, i_slot_next, value):
    """Sum value over the lanes of a 32-lane chunk that share slot i_slot.

    Returns the total and whether this lane is the segment's tail (see qd_segment_bounds).
    """
    is_head, is_tail = qd_segment_bounds(tid, i_slot, i_slot_prev, i_slot_next)
    return qd_segmented_sum_head(value, is_head), is_tail


@qd.func
def qd_segmented_min(tid, i_slot, i_slot_prev, i_slot_next, value):
    """Minimum of value over the lanes of a 32-lane chunk that share slot i_slot.

    Returns the minimum and whether this lane is the segment's tail, as qd_segmented_sum does.
    """
    is_head, is_tail = qd_segment_bounds(tid, i_slot, i_slot_prev, i_slot_next)
    value_min = qd.simt.subgroup.segmented_reduce_min_tiled(value, is_head, 5)
    return value_min, is_tail


@qd.func
def qd_segment_add(tid: int, i_slot: int, i_slot_prev: int, i_slot_next: int, i_row: int, value, sh_acc: qd.template()):
    """Add the segmented sum of value into entry [i_row, i_slot] of the shared array, from the tail lane of the
    segment.

    See qd_segmented_sum for the segments.
    """
    total, is_tail = qd_segmented_sum(tid, i_slot, i_slot_prev, i_slot_next, value)
    if is_tail:
        sh_acc[i_row, i_slot] = sh_acc[i_row, i_slot] + total


@qd.func
def qd_segment_min(tid: int, i_slot: int, i_slot_prev: int, i_slot_next: int, i_row: int, value, sh_min: qd.template()):
    """Fold the segmented minimum of value into entry [i_row, i_slot] of the shared array, from the tail lane of the
    segment.

    See qd_segmented_min for the segments.
    """
    value_min, is_tail = qd_segmented_min(tid, i_slot, i_slot_prev, i_slot_next, value)
    if is_tail:
        sh_min[i_row, i_slot] = qd.min(sh_min[i_row, i_slot], value_min)


# The values summed exactly whatever the order of their terms, and the bins each of them is cut into (see ExactSums)
EXACT_SUM_SLOTS = Size("exact_sum_slots")
EXACT_SUM_BINS = Size("exact_sum_bins")


class ExactSums(Data, kind=DataKind.SCRATCH, shape=(EXACT_SUM_SLOTS, EXACT_SUM_BINS, ENVS)):
    """
    Sums of floating-point terms added from parallel threads, whose result is the same whatever the order of the terms.

    A term is cut exactly into integer multiples of the unit of each bin, from the highest bin down, and each bin adds
    its multiples as a 64-bit integer, which integer addition makes independent of the order (see func_exact_sum_add).
    With units 2^b apart, a term adds less than 2^b to every bin but the highest, so a bin holds 2^(63 - b) terms before
    it overflows, and the highest bin holds terms below 2^(63 - b) times its unit. The part of a term below the unit of
    the lowest bin is dropped, the same whatever the order.
    """

    # The low and high 32 bits of the 64-bit integer sum of each bin
    bins_lo: qd.Tensor = field(int)
    bins_hi: qd.Tensor = field(int)
    # The unit of each bin, a power of two, in increasing order
    bins_unit: qd.Tensor = field(float, shape=(EXACT_SUM_BINS,), kind=DataKind.CONSTANT)
    # The sum of the terms of each slot that are 'inf' or 'nan', which no bin can hold and which the sum takes, 0 without
    # any. It is the same whatever the order of the terms, 'nan' absorbing every term and the infinities of opposite
    # signs giving 'nan'.
    slots_nonfinite: qd.Tensor = field(float, shape=(EXACT_SUM_SLOTS, ENVS))


def init_exact_sums_bins(exact_sums: ExactSums, exp_min: int = -120, exp_step: int = 32) -> None:
    """Populate the power-of-two bin units of an `ExactSums` struct from `2**exp_min` in steps of `2**exp_step`."""
    n_bins = exact_sums.bins_unit.shape[0]
    exact_sums.bins_unit.from_numpy(2.0 ** (exp_min + exp_step * np.arange(n_bins, dtype=gs.np_float)))


@qd.func
def func_exact_sum_add(i_s: int, i_b: int, value: float, exact_sums: ExactSums):
    """
    Add a term to a slot of exact sums.

    The cut of the term into bins is exact: from the highest bin down, the integer part of the term at the unit of a bin
    holds the leading bits of its mantissa, and the remainder the trailing ones. A bin adds its 64 bits as two 32-bit
    halves, the low half carrying into the high one.
    """
    if not qd_isfinite(value):
        qd.atomic_add(exact_sums.slots_nonfinite[i_s, i_b], value)
    elif value != 0.0:
        remainder = value
        for i_bin_ in range(exact_sums.bins_unit.shape[0]):
            if remainder != 0.0:
                i_bin = exact_sums.bins_unit.shape[0] - 1 - i_bin_
                unit = exact_sums.bins_unit[i_bin]
                count = qd.cast(remainder / unit, qd.i64)
                if count != 0:
                    remainder = remainder - qd.cast(count, gs.qd_float) * unit
                    count_lo = qd.cast(count & qd.i64(0xFFFFFFFF), qd.u32)
                    lo_prev = qd.cast(
                        qd.atomic_add(exact_sums.bins_lo[i_s, i_bin, i_b], qd.cast(count_lo, gs.qd_int)), qd.u32
                    )
                    carry = qd.select(lo_prev + count_lo < lo_prev, 1, 0)
                    # All terms in a bin contend for the same two words. Include the carry before skipping a zero increment
                    count_hi = qd.cast(count >> 32, gs.qd_int) + carry
                    if count_hi != 0:
                        qd.atomic_add(exact_sums.bins_hi[i_s, i_bin, i_b], count_hi)


@qd.func
def func_exact_sum_take(i_s: int, i_b: int, exact_sums: ExactSums, n_slots: qd.template() = 1):
    """
    Sum and clear consecutive slots from the highest bin down, combining counts before rounding to float.

    The sum is 'inf' or 'nan' if a term was, for the reader to detect.
    """
    total = gs.qd_float(0.0)
    for i_bin_ in range(exact_sums.bins_unit.shape[0]):
        i_bin = exact_sums.bins_unit.shape[0] - 1 - i_bin_
        count = qd.i64(0)
        for i_slot in qd.static(range(n_slots)):
            i_part = i_s + i_slot
            lo = exact_sums.bins_lo[i_part, i_bin, i_b]
            hi = exact_sums.bins_hi[i_part, i_bin, i_b]
            count = count + ((qd.cast(hi, qd.i64) << 32) | qd.cast(qd.cast(lo, qd.u32), qd.i64))
            if lo != 0:
                exact_sums.bins_lo[i_part, i_bin, i_b] = 0
            if hi != 0:
                exact_sums.bins_hi[i_part, i_bin, i_b] = 0
        # Adding zero for empty bins lets fast math reassociate the sum and lose small terms before cancellation
        if count != 0:
            total = total + qd.cast(count, gs.qd_float) * exact_sums.bins_unit[i_bin]
    for i_slot in qd.static(range(n_slots)):
        nf = exact_sums.slots_nonfinite[i_s + i_slot, i_b]
        if not qd_isfinite(nf) or nf != 0.0:
            total = total + nf
            exact_sums.slots_nonfinite[i_s + i_slot, i_b] = 0.0
    return total


@qd.func
def func_exact_sum_take_block(i_s: int, i_b: int, i_lane: int, exact_sums: ExactSums, n_lanes: qd.template()):
    """Sum and clear 32 consecutive slots cooperatively across 32 lanes on GPU, or sequentially on CPU."""
    total = gs.qd_float(0.0)
    if qd.static(n_lanes == 32):
        i_part = i_s + i_lane
        for i_bin_ in range(exact_sums.bins_unit.shape[0]):
            i_bin = exact_sums.bins_unit.shape[0] - 1 - i_bin_
            lo = qd.cast(exact_sums.bins_lo[i_part, i_bin, i_b], qd.u32)
            hi = exact_sums.bins_hi[i_part, i_bin, i_b]
            if lo != 0:
                exact_sums.bins_lo[i_part, i_bin, i_b] = 0
            if hi != 0:
                exact_sums.bins_hi[i_part, i_bin, i_b] = 0
            if qd_block_ballot(lo != 0 or hi != 0) != 0:
                for stride in qd.static((16, 8, 4, 2, 1)):
                    partner = i_lane ^ stride
                    lo_other = qd.cast(qd_block_shuffle(qd.cast(lo, gs.qd_int), partner), qd.u32)
                    hi_other = qd_block_shuffle(hi, partner)
                    lo_sum = lo + lo_other
                    carry = qd.select(lo_sum < lo, 1, 0)
                    lo = lo_sum
                    hi = hi + hi_other + carry
                count = (qd.cast(hi, qd.i64) << 32) | qd.cast(lo, qd.i64)
                if count != 0:
                    total = total + qd.cast(count, gs.qd_float) * exact_sums.bins_unit[i_bin]
        nonfinite = exact_sums.slots_nonfinite[i_part, i_b]
        is_nf = not qd_isfinite(nonfinite) or nonfinite != 0.0
        if is_nf:
            exact_sums.slots_nonfinite[i_part, i_b] = 0.0
        if qd_block_ballot(is_nf) != 0:
            total = total + qd_block_sum(nonfinite)
    else:
        total = func_exact_sum_take(i_s, i_b, exact_sums, n_slots=32)
    return total


# ------------------------------------------------------------------------------------
# ----------------- device-wide exclusive sum, run compaction & sort -----------------
# ------------------------------------------------------------------------------------

# Upper bound on CPU parallel chunks for device-wide scan and radix sort, capped by CPU thread count
_CPU_MAX_CHUNKS = 64
# Staircase depth of the GPU scan/sort histogram staircase (256**4 > 2**31 covers every positive 32-bit count)
_GPU_SCAN_DEPTH = 4
# Number of byte digits in one radix-sort pass
RADIX_DIGITS = 256

SCAN_SCRATCH = Size("scan_scratch")
SCAN_PARTIALS = Size("scan_partials")
SCAN_GPU = "scan_gpu"
SCAN_CPU = "scan_cpu"

RADIX_SCRATCH = Size("radix_scratch")
RADIX_CHUNKS = Size("radix_chunks")
RADIX_GPU = "radix_gpu"
RADIX_CPU = "radix_cpu"


def _cpu_chunk_count() -> int:
    return min(_CPU_MAX_CHUNKS, max(1, qd.cfg.cpu_max_num_threads))


class ExclusiveSumScratch(Data, kind=DataKind.SCRATCH):
    """Workspace of a device-wide exclusive prefix sum.

    On GPU, `scratch` stages the tile partials of the staircase scan (`qd.algorithms.exclusive_scan_add`). On CPU,
    `partial` holds the sum of the chunks before each chunk.
    """

    scratch: qd.Tensor = field(qd.u32, shape=(SCAN_SCRATCH,), ndarray=True, labels=SCAN_GPU)
    partial: qd.Tensor = field(int, shape=(SCAN_PARTIALS,), ndarray=True, labels=SCAN_CPU)


def exclusive_sum_sizes(capacity: int) -> dict[Size, int]:
    """Return the sizes of the workspace of an exclusive prefix sum over a bounded number of values.

    Parameters
    ----------
    capacity : int
        Maximum number of values the scan covers.
    """
    if gs.backend == gs.cpu:
        return {SCAN_SCRATCH: 0, SCAN_PARTIALS: _cpu_chunk_count()}
    return {
        SCAN_SCRATCH: qd.algorithms.exclusive_scan_scratch_slots(max(capacity, 1), _GPU_SCAN_DEPTH),
        SCAN_PARTIALS: 0,
    }


def exclusive_sum_unused() -> dict[str, bool]:
    """Return the `unused` label table for `ExclusiveSumScratch` on the active backend."""
    is_cpu = gs.backend == gs.cpu
    return {SCAN_GPU: is_cpu, SCAN_CPU: not is_cpu}


@qd.func(requires_top_level=True)
def func_exclusive_sum(values: qd.Tensor, output: qd.Tensor, n_values: qd.Tensor, scanner: ExclusiveSumScratch):
    """Write the exclusive prefix sum of the leading values of an array into a distinct output array.

    The sum covers the first `n_values[()]` values of `values` and lands in `output`. `values` and `output` must be
    distinct arrays.
    """
    SCAN_DEPTH = qd.static(4)
    if qd.static(gs.backend == gs.cpu):
        n_chunks = scanner.partial.shape[0]
        qd.loop_config(name="exclusive_sum_cpu_chunks")
        for i_chunk_ in range(n_chunks):
            chunk_size = (n_values[()] + n_chunks - 1) // n_chunks
            total = gs.qd_int(0)
            for i_item in range(i_chunk_ * chunk_size, qd.min(i_chunk_ * chunk_size + chunk_size, n_values[()])):
                total += values[i_item]
            scanner.partial[i_chunk_] = total
        for _ in range(1):
            total_before = gs.qd_int(0)
            for i_chunk_ in range(n_chunks):
                total = scanner.partial[i_chunk_]
                scanner.partial[i_chunk_] = total_before
                total_before += total
        qd.loop_config(name="exclusive_sum_cpu_scan")
        for i_chunk_ in range(n_chunks):
            chunk_size = (n_values[()] + n_chunks - 1) // n_chunks
            total_before = scanner.partial[i_chunk_]
            for i_item in range(i_chunk_ * chunk_size, qd.min(i_chunk_ * chunk_size + chunk_size, n_values[()])):
                value = values[i_item]
                output[i_item] = total_before
                total_before += value
    else:
        qd.algorithms.exclusive_scan_add(values, output, scanner.scratch, n_values[()], qd.i32, SCAN_DEPTH)


@qd.func(requires_top_level=True)
def func_compact_runs(
    is_start: qd.Tensor,
    run_idx: qd.Tensor,
    runs_start: qd.Tensor,
    n_runs: qd.Tensor,
    n_items: qd.Tensor,
    scanner: ExclusiveSumScratch,
):
    """Compact contiguous runs marked by `is_start[i] in {0, 1}` (with `is_start[0] == 1` when non-empty).

    Writes each item's 0-based run index into `run_idx[i]`, each run's start offset into `runs_start[0..n_runs]`
    (including the trailing sentinel `runs_start[n_runs] = n_items[()]`), and the total run count into `n_runs[()]`.
    """
    func_exclusive_sum(is_start, run_idx, n_items, scanner)
    for _ in range(1):
        n_runs[()] = 0
        runs_start[0] = 0
    qd.loop_config(name="compact_runs_publish")
    for i_item in range(n_items[()]):
        i_run = run_idx[i_item] + is_start[i_item] - 1
        run_idx[i_item] = i_run
        if is_start[i_item] != 0:
            runs_start[i_run] = i_item
        if i_item == n_items[()] - 1:
            n_runs[()] = i_run + 1
            runs_start[i_run + 1] = n_items[()]


class RadixSortScratch(Data, kind=DataKind.SCRATCH):
    """Workspace of a stable 64-bit unsigned radix sort (with optional permutation/value array).

    On GPU, `scratch` holds the tile histograms and scan staircase of `qd.algorithms.sort`. On CPU, `chunk_offsets`
    holds the next output slot of every byte digit of every chunk.
    """

    scratch: qd.Tensor = field(qd.u32, shape=(RADIX_SCRATCH,), ndarray=True, labels=RADIX_GPU)
    chunk_offsets: qd.Tensor = field(int, shape=(RADIX_CHUNKS, RADIX_DIGITS), ndarray=True, labels=RADIX_CPU)


def radix_sort_params(key_bits: int, max_keys: int) -> tuple[int, int]:
    """Return `(end_bit, log256_max_n)` for a 64-bit radix sort over `max_keys` keys using `key_bits` active bits.

    Outside performance mode (`gs.use_ndarray`), widens to `(64, max(log256_max_n, 4))` so compiled kernels serve every
    scene without recompilation.
    """
    assert 0 < key_bits <= 64
    end_bit = min(64, 16 * math.ceil(key_bits / 16))
    log256_max_n = 1
    while 256**log256_max_n < max(max_keys, 1):
        log256_max_n += 1
    if gs.use_ndarray:
        end_bit = 64
        log256_max_n = max(log256_max_n, _GPU_SCAN_DEPTH)
    return end_bit, log256_max_n


def radix_sort_sizes(capacity: int, log256_max_n: int = _GPU_SCAN_DEPTH) -> dict[Size, int]:
    """Return the sizes of the workspace of a 64-bit radix sort over a bounded number of keys."""
    if gs.backend == gs.cpu:
        return {RADIX_SCRATCH: 0, RADIX_CHUNKS: _cpu_chunk_count()}
    return {
        RADIX_SCRATCH: qd.algorithms.sort_scratch_slots(max(capacity, 1), log256_max_n),
        RADIX_CHUNKS: 0,
    }


def radix_sort_unused() -> dict[str, bool]:
    """Return the `unused` label table for `RadixSortScratch` on the active backend."""
    is_cpu = gs.backend == gs.cpu
    return {RADIX_GPU: is_cpu, RADIX_CPU: not is_cpu}


@qd.func(requires_top_level=True)
def _func_radix_cpu_pass(
    i_pass: int,
    keys_in: qd.Tensor,
    keys_out: qd.Tensor,
    values_in: qd.Tensor,
    values_out: qd.Tensor,
    n_keys: qd.Tensor,
    sorter: RadixSortScratch,
    has_values: qd.template(),
):
    """Scatter unsigned 64-bit keys (and optional values) by byte digit `i_pass`, chunk by chunk."""
    n_chunks = sorter.chunk_offsets.shape[0]
    shift = qd.u64(8 * i_pass)
    qd.loop_config(name="radix_sort_cpu_count")
    for i_chunk_ in range(n_chunks):
        for i_digit in range(256):
            sorter.chunk_offsets[i_chunk_, i_digit] = 0
        chunk_size = (n_keys[()] + n_chunks - 1) // n_chunks
        for i_in in range(i_chunk_ * chunk_size, qd.min(i_chunk_ * chunk_size + chunk_size, n_keys[()])):
            i_digit = gs.qd_int((keys_in[i_in] >> shift) & qd.u64(255))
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
            i_digit = gs.qd_int((key >> shift) & qd.u64(255))
            i_out = sorter.chunk_offsets[i_chunk_, i_digit]
            sorter.chunk_offsets[i_chunk_, i_digit] = i_out + 1
            keys_out[i_out] = key
            if qd.static(has_values):
                values_out[i_out] = values_in[i_in]


@qd.func(requires_top_level=True)
def func_radix_sort(
    keys: qd.Tensor,
    keys_buffer: qd.Tensor,
    values: qd.Tensor,
    values_buffer: qd.Tensor,
    n_keys: qd.Tensor,
    sorter: RadixSortScratch,
    has_values: qd.template() = True,
    end_bit: qd.template() = 64,
    log256_max_n: qd.template() = _GPU_SCAN_DEPTH,
):
    """Sort the leading `n_keys[()]` unsigned 64-bit keys stably in place (optionally carrying `values`).

    `end_bit` must be an even multiple of 8 (16, 32, 48, 64) so the ping-pong passes finish back in `keys` / `values`.
    When `has_values` is False, `values` and `values_buffer` may alias `keys` and `keys_buffer` and are not written.
    """
    if qd.static(gs.backend == gs.cpu):
        for i_pass in qd.static(range(end_bit // 8)):
            if qd.static(i_pass % 2 == 0):
                _func_radix_cpu_pass(i_pass, keys, keys_buffer, values, values_buffer, n_keys, sorter, has_values)
            else:
                _func_radix_cpu_pass(i_pass, keys_buffer, keys, values_buffer, values, n_keys, sorter, has_values)
    else:
        qd.algorithms.sort(
            keys,
            keys_buffer,
            values,
            values_buffer,
            sorter.scratch,
            n_keys,
            key_dtype=qd.u64,
            has_values=has_values,
            end_bit=end_bit,
            log256_max_n=log256_max_n,
        )
