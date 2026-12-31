"""Hidden pyglet window OpenGL context backend."""

from collections.abc import Callable
import sys

import OpenGL.contextdata
import pyglet

import genesis as gs

from ..constants import MIN_OPEN_GL_MAJOR, MIN_OPEN_GL_MINOR, TARGET_OPEN_GL_MAJOR, TARGET_OPEN_GL_MINOR
from .base import GLContext


class PygletContext(GLContext):
    """Offscreen OpenGL context backed by an invisible 1x1 pyglet window."""

    def __init__(self):
        self._window = None

    def create(self) -> None:
        pyglet.options["shadow_window"] = False
        try:
            pyglet.lib.x11.xlib.XInitThreads()
        except Exception:
            pass

        versions = ((TARGET_OPEN_GL_MAJOR, TARGET_OPEN_GL_MINOR), (MIN_OPEN_GL_MAJOR, MIN_OPEN_GL_MINOR))
        msaa_opts = ({"sample_buffers": 1, "samples": 4}, {})
        candidates = [
            pyglet.gl.Config(depth_size=24, double_buffer=True, major_version=major, minor_version=minor, **msaa)
            for major, minor in versions
            for msaa in msaa_opts
        ]

        last_err = None
        for cfg in candidates:
            try:
                self._window = pyglet.window.Window(config=cfg, visible=False, resizable=False, width=1, height=1)
                return
            except (pyglet.window.NoSuchConfigException, pyglet.gl.ContextException) as err:
                last_err = err

        gs.raise_exception_from(
            "Failed to create a pyglet OpenGL >= 3.3 context. Over SSH, make sure VirtualGL (vglrun) is active.",
            last_err,
        )

    def make_current(self) -> None:
        if self._window is not None:
            self._window.switch_to()

    def release(self) -> None:
        if self._window is not None:
            if sys.platform == "win32":
                try:
                    pyglet.gl.wgl.wglMakeCurrent(None, None)
                except Exception:
                    pass
            elif sys.platform == "linux":
                try:
                    pyglet.gl.xlib.glx.glXMakeContextCurrent(self._window.context.x_display, 0, 0, None)
                except Exception:
                    pass
        # Clear the record that pyglet keeps of the current context, so that 'capture_current' never takes this context
        # for one to restore, and the next 'make_current' binds it again rather than short-circuiting. 'gl_info' is
        # cleared in lockstep, as pyglet does itself: were it to report a context while none is current, matching pixel
        # formats on Windows would call WGL extension functions, which only resolve with a context current.
        pyglet.gl.current_context = None
        pyglet.gl.gl_info.remove_active_context()

    def capture_current(self) -> Callable[[], None] | None:
        ctx = pyglet.gl.current_context
        return ctx.set_current if ctx is not None else None

    def destroy(self) -> None:
        if self._window is None:
            return
        self.make_current()
        ctx_id = OpenGL.contextdata.getContext()
        try:
            self._window.context.destroy()
        except Exception:
            pass
        try:
            self._window.close()
        except Exception:
            pass
        self._window = None
        OpenGL.contextdata.cleanupContext(ctx_id)


__all__ = ["PygletContext"]
