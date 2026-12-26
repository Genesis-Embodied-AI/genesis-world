from collections.abc import Callable, Hashable
from contextvars import ContextVar
from typing import Any

# The calls waiting for the end of the outermost chain of the current thread, by owner, None outside any chain
PENDING_CALLS: ContextVar[dict[Hashable, Callable[[], None]] | None] = ContextVar("pending_calls", default=None)


class call_chain:
    """Run a block as part of a chain of calls, running the calls left in 'PENDING_CALLS' as the outermost block ends.

    Every method guarded by 'gs.assert_built' is such a block, so that a public method calling others makes one chain.
    A consumer reacting to each of these calls leaves its reaction pending to run it once, on their outcome. A chain
    that raises still runs what is pending.
    """

    # A class, cheaper to enter than a generator, the block running on the hot path
    __slots__ = ("_token",)

    def __enter__(self) -> None:
        self._token = PENDING_CALLS.set({}) if PENDING_CALLS.get() is None else None

    def __exit__(self, *exc_info: Any) -> None:
        if self._token is None:
            return
        pending = PENDING_CALLS.get()
        # The chain is over before the pending calls run, since they may start chains of their own
        PENDING_CALLS.reset(self._token)
        for call in pending.values():
            call()
