import torch

import genesis as gs


class TensorRingBuffer:
    """
    A fixed-capacity ring over an existing torch tensor, its first dimension holding the slots.

    ``idx`` is a 0-d host integer tensor pointing to the most recent slot (``-1`` before the first rotation), kept on
    the host because reading a device index on every lookup would block on the device queue. The owner advances it,
    and paired or per-field rings may share one ``idx`` so that a single increment advances all of them.

    Parameters
    ----------
    buffer : torch.Tensor
        The backing tensor, of shape ``(N, *slot_shape)``.
    idx : torch.Tensor | None, optional
        Shared 0-d host integer cursor. Allocated and initialized to ``-1`` if omitted.
    """

    def __init__(self, buffer: torch.Tensor, idx: torch.Tensor | None = None):
        self.buffer = buffer
        self.N = buffer.shape[0]
        if idx is None:
            # Host memory is critical for performance and must be preserved: this index only ever selects a slot, and
            # reading a device-resident one back on the host would block on the device queue at every access.
            self.idx = torch.tensor(-1, dtype=gs.tc_int, device="cpu")
        else:
            self.idx = idx

    def at(
        self,
        idx: int | torch.Tensor,
        *others_idx: int | slice | torch.Tensor,
        copy: bool | None = None,
        per_row: bool = False,
    ) -> torch.Tensor:
        """
        Return the slot ``idx`` steps back (0 for the most recent), optionally sliced by ``others_idx``.

        ``copy=True`` always returns a clone, ``copy=None`` (default) returns a view when indexing allows it, and
        ``copy=False`` raises if allocation is required. When ``per_row`` is True, ``idx`` is a tensor whose leading
        dimensions match ``buffer.shape[1 : 1 + idx.ndim]`` selecting one slot per entry (broadcasting over any
        trailing element dimensions), returning a fresh tensor.
        """
        # 'idx' is free to be a device tensor: an int operand keeps the result on 'idx''s device so the selection stays
        # where the buffer lives.
        rel_idx = (int(self.idx) - idx) % self.N
        if per_row:
            sub = self.buffer[(slice(None), slice(None), *others_idx)] if others_idx else self.buffer
            idx_expanded = rel_idx.view(1, *rel_idx.shape, *([1] * (sub.ndim - 1 - rel_idx.ndim))).expand(
                1, *sub.shape[1:]
            )
            return sub.gather(0, idx_expanded)[0]

        assert len(others_idx) < self.buffer.ndim
        tensor = self.buffer[(rel_idx, *others_idx)]
        if tensor.untyped_storage().data_ptr() == self.buffer.untyped_storage().data_ptr():
            if copy:
                tensor = tensor.clone()
        elif copy is False:
            gs.raise_exception("Allocating memory is necessary but 'copy=False'.")
        return tensor

    def set(self, tensor: torch.Tensor) -> None:
        """Write ``tensor`` into the current slot."""
        self.buffer[int(self.idx)] = tensor
