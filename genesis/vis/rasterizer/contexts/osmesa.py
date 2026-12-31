"""OSMesa software offscreen OpenGL context backend."""

from collections.abc import Callable
import ctypes
import functools

import OpenGL.platform
import OpenGL.platform.osmesa

import genesis as gs

from .base import GLContext


# PyOpenGL binds every OpenGL function to the library of the platform selected when it is first imported, so the
# bindings below only exist when OSMesa was selected upfront, and every context of the process is then an OSMesa one
if not isinstance(OpenGL.platform.PLATFORM, OpenGL.platform.osmesa.OSMesaPlatform):
    gs.raise_exception("PYOPENGL_PLATFORM='osmesa' must be set before importing genesis.")

from OpenGL import GL as gl
from OpenGL import arrays
from OpenGL.osmesa import (
    OSMESA_CONTEXT_MAJOR_VERSION,
    OSMESA_CONTEXT_MINOR_VERSION,
    OSMESA_CORE_PROFILE,
    OSMESA_DEPTH_BITS,
    OSMESA_FORMAT,
    OSMESA_PROFILE,
    OSMESA_RGBA,
    OSMesaCreateContextAttribs,
    OSMesaDestroyContext,
    OSMesaGetColorBuffer,
    OSMesaGetCurrentContext,
    OSMesaMakeCurrent,
)


class OSMesaContext(GLContext):
    """Software offscreen OpenGL 3.3 Core context backed by Mesa OSMesa."""

    def __init__(self):
        self._context = None
        self._color_buf = None

    def create(self) -> None:
        attrs = arrays.GLintArray.asArray(
            [
                OSMESA_FORMAT,
                OSMESA_RGBA,
                OSMESA_DEPTH_BITS,
                24,
                OSMESA_PROFILE,
                OSMESA_CORE_PROFILE,
                OSMESA_CONTEXT_MAJOR_VERSION,
                3,
                OSMESA_CONTEXT_MINOR_VERSION,
                3,
                0,
            ]
        )
        self._context = OSMesaCreateContextAttribs(attrs, None)
        # OSMesa requires a default framebuffer backing store; 1x1 suffices since all rendering targets FBOs.
        self._color_buf = arrays.GLubyteArray.zeros((1, 1, 4))

    def make_current(self) -> None:
        if not OSMesaMakeCurrent(self._context, self._color_buf, gl.GL_UNSIGNED_BYTE, 1, 1):
            gs.raise_exception("Unable to make the OSMesa context current.")

    def release(self) -> None:
        OSMesaMakeCurrent(None, None, gl.GL_UNSIGNED_BYTE, 0, 0)

    def capture_current(self) -> Callable[[], None] | None:
        cur_ctx = OSMesaGetCurrentContext()
        if not cur_ctx:
            return None
        # A context is made current together with its color buffer, so both are needed to restore it
        width, height, _, buf = OSMesaGetColorBuffer(cur_ctx)
        return functools.partial(OSMesaMakeCurrent, cur_ctx, buf, gl.GL_UNSIGNED_BYTE, width, height)

    def destroy(self) -> None:
        if self._context is None:
            return
        # Release the current context only when it is this one, or a renderer that is mid-render would be stranded.
        # Handles are compared by address since PyOpenGL returns a fresh pointer object on every query.
        active_addr = ctypes.cast(OSMesaGetCurrentContext(), ctypes.c_void_p).value
        own_addr = ctypes.cast(self._context, ctypes.c_void_p).value
        if active_addr == own_addr:
            self.release()
        OSMesaDestroyContext(self._context)
        self._context = None
        self._color_buf = None


__all__ = ["OSMesaContext"]
