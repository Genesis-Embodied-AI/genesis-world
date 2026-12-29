"""macOS Core OpenGL (CGL) offscreen context backend."""

from collections.abc import Callable
import ctypes
import functools

import OpenGL.contextdata
import OpenGL.platform
import pyglet

import genesis as gs

from .base import GLContext


# CGL pixel format attributes and profile selector from macOS OpenGL framework headers.
_PFA_DEPTH_SIZE = 12
_PFA_ACCELERATED = 73
_PFA_OPENGL_PROFILE = 99
_PROFILE_3_2_CORE = 0x3200

# Open a private handle to the OpenGL framework resolved by PyOpenGL so ctypes prototypes stay isolated from PyOpenGL's
# internal context tracking handle.
_cgl_lib = ctypes.CDLL(OpenGL.platform.PLATFORM.CGL._name)

_choose_pixel_format = _cgl_lib.CGLChoosePixelFormat
_choose_pixel_format.argtypes = (
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_int),
)
_choose_pixel_format.restype = ctypes.c_int

_destroy_pixel_format = _cgl_lib.CGLDestroyPixelFormat
_destroy_pixel_format.argtypes = (ctypes.c_void_p,)
_destroy_pixel_format.restype = ctypes.c_int

_create_context = _cgl_lib.CGLCreateContext
_create_context.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
_create_context.restype = ctypes.c_int

_destroy_context = _cgl_lib.CGLDestroyContext
_destroy_context.argtypes = (ctypes.c_void_p,)
_destroy_context.restype = ctypes.c_int

_set_current_context = _cgl_lib.CGLSetCurrentContext
_set_current_context.argtypes = (ctypes.c_void_p,)
_set_current_context.restype = ctypes.c_int

_get_current_context = _cgl_lib.CGLGetCurrentContext
_get_current_context.argtypes = ()
_get_current_context.restype = ctypes.c_void_p


class CGLContext(GLContext):
    """Windowless macOS offscreen OpenGL context backed by Core OpenGL (CGL)."""

    def __init__(self):
        self._pixel_format = None
        self._context = None

    def create(self) -> None:
        # The compatibility profile caps the software renderer at GLSL 1.20, which cannot compile the shaders
        base_attrs = (_PFA_OPENGL_PROFILE, _PROFILE_3_2_CORE, _PFA_DEPTH_SIZE, 24)
        pixel_format = ctypes.c_void_p()
        num_formats = ctypes.c_int()

        # Prefer hardware-accelerated pixel formats, falling back to software (e.g. headless macOS VMs).
        for attrs in ((*base_attrs, _PFA_ACCELERATED), base_attrs):
            attr_buf = (ctypes.c_int * (len(attrs) + 1))(*attrs, 0)
            err = _choose_pixel_format(attr_buf, ctypes.byref(pixel_format), ctypes.byref(num_formats))
            if err == 0 and num_formats.value > 0:
                break
        else:
            gs.raise_exception(
                "Failed to find an OpenGL 3.2+ core profile pixel format. No OpenGL renderer is available on this "
                "machine."
            )

        context = ctypes.c_void_p()
        err = _create_context(pixel_format, None, ctypes.byref(context))
        if err != 0:
            _destroy_pixel_format(pixel_format)
            gs.raise_exception(f"Failed to create an offscreen CGL context (error {err}).")

        self._pixel_format = pixel_format
        self._context = context

    def make_current(self) -> None:
        if _set_current_context(self._context) != 0:
            gs.raise_exception("Unable to make the CGL context current.")
        # Invalidate pyglet's cached current-context tracking, or the next context switch of a viewer would be skipped.
        pyglet.gl.current_context = None
        pyglet.gl.gl_info.remove_active_context()

    def release(self) -> None:
        _set_current_context(None)

    def capture_current(self) -> Callable[[], None] | None:
        current = _get_current_context()
        if not current:
            return None
        return functools.partial(_set_current_context, ctypes.c_void_p(current))

    def destroy(self) -> None:
        if self._context is not None:
            # Release the current context only when it is this one, or a renderer that is mid-render would be stranded
            if _get_current_context() == self._context.value:
                OpenGL.contextdata.cleanupContext(OpenGL.contextdata.getContext())
                _set_current_context(None)
            _destroy_context(self._context)
            self._context = None
        if self._pixel_format is not None:
            _destroy_pixel_format(self._pixel_format)
            self._pixel_format = None


__all__ = ["CGLContext"]
