"""EGL surfaceless offscreen OpenGL context backend for Linux."""

import ctypes
import functools
import os
from collections.abc import Callable

import OpenGL.platform
import pyglet

import genesis as gs

from .base import GLContext


_EGL_PLATFORM_DEVICE_EXT = 0x313F
_MISSING_EGL_MSG = "EGL is required to create an offscreen OpenGL context, and it is unavailable on this system."


def _activate_egl_platform() -> None:
    plugin = OpenGL.platform.PlatformPlugin.by_name("egl")
    if plugin is None:
        gs.raise_exception("EGL platform plugin is not available.")
    platform_cls = plugin.load()
    plugin.loaded = True
    instance = platform_cls()
    # Probe libEGL explicitly so a missing library produces a clear Genesis error instead of an internal PyOpenGL trace.
    try:
        lib = instance.EGL
    except ImportError as e:
        gs.raise_exception_from(_MISSING_EGL_MSG, e)
    if lib is None:
        gs.raise_exception(_MISSING_EGL_MSG)
    instance.install(vars(OpenGL.platform))


_activate_egl_platform()
from OpenGL import EGL as egl
from OpenGL import arrays
from OpenGL._opaque import opaque_pointer_cls


def _load_egl_extension(symbol: str, restype, *argtypes):
    addr = egl.eglGetProcAddress(symbol)
    if not addr:
        return None
    fn_type = ctypes.CFUNCTYPE(restype, *argtypes)
    return fn_type(addr)


_EGLDeviceHandle = opaque_pointer_cls("EGLDeviceEXT")
_egl_query_devices = _load_egl_extension(
    "eglQueryDevicesEXT",
    egl.EGLBoolean,
    egl.EGLint,
    ctypes.POINTER(_EGLDeviceHandle),
    ctypes.POINTER(egl.EGLint),
)
_egl_get_platform_display = _load_egl_extension(
    "eglGetPlatformDisplayEXT",
    egl.EGLDisplay,
    egl.EGLenum,
    ctypes.c_void_p,
    ctypes.POINTER(egl.EGLint),
)


_HAS_DEVICE_EXT = _egl_query_devices is not None and _egl_get_platform_display is not None


def _enumerate_egl_devices() -> list[_EGLDeviceHandle]:
    if not _HAS_DEVICE_EXT:
        gs.raise_exception("EGL device enumeration extensions are unavailable.")
    count = egl.EGLint(0)
    if not _egl_query_devices(0, None, ctypes.byref(count)) or count.value <= 0:
        return []
    buf = (_EGLDeviceHandle * count.value)()
    if not _egl_query_devices(count.value, buf, ctypes.byref(count)) or count.value <= 0:
        return []
    return [buf[i] for i in range(count.value)]


def _open_display_for_device(device_handle: _EGLDeviceHandle | None):
    if device_handle is None:
        return egl.eglGetDisplay(egl.EGL_DEFAULT_DISPLAY)
    return _egl_get_platform_display(_EGL_PLATFORM_DEVICE_EXT, device_handle, None)


def _create_surfaceless_context(display):
    cfg_attrs = arrays.GLintArray.asArray(
        [
            egl.EGL_SURFACE_TYPE,
            egl.EGL_PBUFFER_BIT,
            egl.EGL_RED_SIZE,
            8,
            egl.EGL_GREEN_SIZE,
            8,
            egl.EGL_BLUE_SIZE,
            8,
            egl.EGL_DEPTH_SIZE,
            24,
            egl.EGL_COLOR_BUFFER_TYPE,
            egl.EGL_RGB_BUFFER,
            egl.EGL_RENDERABLE_TYPE,
            egl.EGL_OPENGL_BIT,
            egl.EGL_CONFORMANT,
            egl.EGL_OPENGL_BIT,
            egl.EGL_NONE,
        ]
    )
    ctx_attrs = arrays.GLintArray.asArray(
        [
            egl.EGL_CONTEXT_MAJOR_VERSION,
            4,
            egl.EGL_CONTEXT_MINOR_VERSION,
            1,
            egl.EGL_CONTEXT_OPENGL_PROFILE_MASK,
            egl.EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
            egl.EGL_NONE,
        ]
    )
    major = ctypes.c_long()
    minor = ctypes.c_long()
    n_configs = ctypes.c_long()
    configs = (egl.EGLConfig * 1)()

    if not egl.eglInitialize(display, major, minor):
        raise egl.EGLError("Unable to initialize EGL display.")
    if not egl.eglChooseConfig(display, cfg_attrs, configs, 1, n_configs):
        raise egl.EGLError("No EGL configuration satisfies the requested attributes.")
    if not egl.eglBindAPI(egl.EGL_OPENGL_API):
        raise egl.EGLError("Unable to bind OpenGL API in EGL.")
    context = egl.eglCreateContext(display, configs[0], egl.EGL_NO_CONTEXT, ctx_attrs)
    try:
        if not egl.eglMakeCurrent(display, egl.EGL_NO_SURFACE, egl.EGL_NO_SURFACE, context):
            raise egl.EGLError("Unable to make EGL context current.")
    except egl.EGLError:
        egl.eglDestroyContext(display, context)
        raise
    return context


class EGLContext(GLContext):
    """Surfaceless headless OpenGL 4.1 Core context backed by EGL."""

    def __init__(self, device_id: int | None = None):
        if not _HAS_DEVICE_EXT and device_id not in (None, 0):
            gs.raise_exception("EGL device enumeration is unavailable; selecting a specific device_id is unsupported.")
        self._device_id = device_id
        self._display = None
        self._context = None

    def create(self) -> None:
        if not _HAS_DEVICE_EXT:
            candidates: tuple[_EGLDeviceHandle | None, ...] = (None,)
        else:
            devices = _enumerate_egl_devices()
            if self._device_id is None:
                candidates = tuple(devices)
            else:
                if self._device_id < 0 or self._device_id >= len(devices):
                    raise ValueError(f"Invalid EGL device_id {self._device_id} for {len(devices)} detected device(s).")
                candidates = (devices[self._device_id],)

        last_err = None
        for idx, dev_handle in enumerate(candidates):
            target_id = idx if self._device_id is None else self._device_id
            gs.logger.debug(f"Attempting EGL context initialization on device {target_id}...")
            # Temporarily hide DISPLAY so headless EGL drivers do not attach to an X11 display.
            saved_display = os.environ.pop("DISPLAY", None)
            try:
                display = _open_display_for_device(dev_handle)
            finally:
                if saved_display is not None:
                    os.environ["DISPLAY"] = saved_display

            try:
                context = _create_surfaceless_context(display)
            except egl.EGLError as err:
                last_err = err
                continue

            self._display = display
            self._context = context
            self.make_current()
            return

        detail = "" if self._device_id is None else f" for EGL_DEVICE_ID='{self._device_id}'"
        raise egl.EGLError(f"Failed to initialize any EGL context{detail}.") from last_err

    def make_current(self) -> None:
        if not egl.eglMakeCurrent(self._display, egl.EGL_NO_SURFACE, egl.EGL_NO_SURFACE, self._context):
            gs.raise_exception("Unable to make the EGL context current.")
        # Invalidate pyglet's cached current-context tracking, or the next context switch of a window would be skipped.
        pyglet.gl.current_context = None
        pyglet.gl.gl_info.remove_active_context()

    def release(self) -> None:
        if self._display is not None:
            egl.eglMakeCurrent(self._display, egl.EGL_NO_SURFACE, egl.EGL_NO_SURFACE, egl.EGL_NO_CONTEXT)

    def capture_current(self) -> Callable[[], None] | None:
        cur_display = egl.eglGetCurrentDisplay()
        cur_context = egl.eglGetCurrentContext()
        if not cur_context:
            return None
        return functools.partial(egl.eglMakeCurrent, cur_display, egl.EGL_NO_SURFACE, egl.EGL_NO_SURFACE, cur_context)

    def destroy(self) -> None:
        if self._display is None:
            return
        if self._context is not None:
            # Release the current context only when it is this one, or a renderer that is mid-render would be stranded.
            # Compare raw pointer addresses because PyOpenGL wraps each eglGetCurrentContext call in a fresh handle.
            active_addr = ctypes.cast(egl.eglGetCurrentContext(), ctypes.c_void_p).value
            own_addr = ctypes.cast(self._context, ctypes.c_void_p).value
            if active_addr == own_addr:
                self.release()
            egl.eglDestroyContext(self._display, self._context)
            self._context = None
        # Leave the EGL display initialized; NVIDIA drivers fail with EGL_BAD_ACCESS if a terminated display is reused.
        self._display = None


__all__ = ["EGLContext"]
