"""Offscreen OpenGL context backends."""

import os
import sys

import genesis as gs

from .base import GLContext


def get_offscreen_context() -> GLContext:
    """Return the offscreen OpenGL context of the active platform, whose 'create' method is left to the caller."""
    default_backend = {"linux": "egl", "darwin": "cgl"}.get(sys.platform, "pyglet")
    backend = os.environ.get("PYOPENGL_PLATFORM", default_backend)
    if backend not in ("cgl", "egl", "osmesa", "pyglet"):
        gs.logger.warning(f"PYOPENGL_PLATFORM='{backend}' not supported. Falling back to 'pyglet'.")
        backend = "pyglet"
    if backend == "cgl" and sys.platform != "darwin":
        gs.raise_exception("PYOPENGL_PLATFORM='cgl' is only supported on MacOS.")

    if backend == "cgl":
        from .cgl import CGLContext

        ctx: GLContext = CGLContext()
    elif backend == "egl":
        from .egl import EGLContext

        device_env = os.environ.get("EGL_DEVICE_ID")
        ctx = EGLContext(device_id=int(device_env) if device_env is not None else None)
    elif backend == "osmesa":
        from .osmesa import OSMesaContext

        ctx = OSMesaContext()
    else:
        from .pyglet import PygletContext

        ctx = PygletContext()

    return ctx


__all__ = ["GLContext", "get_offscreen_context"]
