"""Abstract interface for offscreen OpenGL context providers."""

from abc import ABC, abstractmethod
from collections.abc import Callable


class GLContext(ABC):
    """Lifecycle interface for an offscreen OpenGL context.

    All rendering targets framebuffer objects managed by the renderer itself, so a backend only needs to provide a valid
    current OpenGL context regardless of its default framebuffer dimensions.
    """

    @abstractmethod
    def create(self) -> None:
        """Allocate and initialize the underlying OpenGL context, which some backends leave current."""

    @abstractmethod
    def make_current(self) -> None:
        """Bind this OpenGL context to the calling thread."""

    @abstractmethod
    def release(self) -> None:
        """Unbind this OpenGL context from the calling thread."""

    def capture_current(self) -> Callable[[], None] | None:
        """Return a zero-argument callable restoring whichever GL context is currently bound, or None.

        The returned callable must remain valid after this instance is destroyed so tearing down one renderer never
        strands another renderer that was current on the same thread.

        A caller that destroys this instance before restoring must capture while the context of this instance is not
        current, or the callable would restore a destroyed context. Capture before 'create' for the same reason, since
        some backends leave the context they create current.
        """
        return None

    @abstractmethod
    def destroy(self) -> None:
        """Release all native resources owned by this OpenGL context."""

    def __del__(self):
        try:
            self.destroy()
        except Exception:
            pass
