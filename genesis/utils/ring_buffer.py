import torch

import genesis as gs


class TensorRingBuffer:
    """
    A fixed-capacity ring over an existing torch tensor, its first dimension holding the slots.

    ``idx`` is a 0-d host integer tensor pointing to the most recent slot (``-1`` before the first rotation), kept on
    the host because reading a device index on every lookup would block on the device queue. Two paired rings may share
    one ``idx`` so a single ``rotate`` advances both.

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

    @property
    def cursor(self) -> int:
        """The current slot index as a Python integer (for ScalarItem checkpointing)."""
        return int(self.idx.item())

    @cursor.setter
    def cursor(self, value: int) -> None:
        self.idx[()] = value

    def at(
        self,
        idx: int | torch.Tensor,
        *others_idx: int | slice | torch.Tensor,
        copy: bool | None = None,
        per_row: bool = False,
    ) -> torch.Tensor:
        """
        Return the slot ``idx`` steps back (0 for the most recent), optionally sliced by ``others_idx``.

        When ``per_row`` is True, ``idx`` is a 1-d tensor of length ``buffer.shape[1]`` selecting one slot per row of
        the second dimension, returning a fresh tensor of shape ``(buffer.shape[1], *trailing_slice_shape)``.
        """
        # 'idx' is free to be a device tensor: a 0-dim host tensor is a valid scalar operand of a device tensor, so the
        # result follows the device of 'idx' and the selection below stays where the buffer lives
        rel_idx = (self.idx - idx) % self.N
        if per_row:
            sub = self.buffer[(slice(None), slice(None), *others_idx)] if others_idx else self.buffer
            idx_expanded = rel_idx.view(1, -1, *([1] * (sub.ndim - 2))).expand(1, *sub.shape[1:])
            return sub.gather(0, idx_expanded).squeeze(0)

        assert len(others_idx) < self.buffer.ndim
        tensor = self.buffer[(rel_idx, *others_idx)]
        if tensor.untyped_storage().data_ptr() == self.buffer.untyped_storage().data_ptr():
            if copy:
                tensor = tensor.clone()
        elif copy is False:
            gs.raise_exception("Allocating memory is necessary but 'copy=False'.")
        return tensor

    def get(self, idx: int) -> torch.Tensor:
        """Return a clone of the raw backing slot ``idx``."""
        return self.buffer[idx].clone()

    def set(self, tensor: torch.Tensor) -> None:
        """Write ``tensor`` into the current slot."""
        self.buffer[self.idx] = tensor

    def rotate(self) -> None:
        """Advance the cursor to the next slot, wrapping around the ring."""
        self.idx[()] = (self.idx + 1) % self.N
