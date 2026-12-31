"""Lightweight pyglet window for displaying rendered camera images."""

import os
import sys
from typing import TYPE_CHECKING

import numpy as np

import pyglet
from pyglet.event import EVENT_HANDLED

from genesis.utils.misc import get_default_screen

if TYPE_CHECKING:
    from pyglet.image import Texture
    from pyglet.window import Window


def _release_window_context(window: "Window") -> None:
    if sys.platform == "win32":
        try:
            pyglet.gl.wgl.wglMakeCurrent(None, None)
        except Exception:
            pass
    elif sys.platform == "linux":
        try:
            pyglet.gl.xlib.glx.glXMakeContextCurrent(window.context.x_display, 0, 0, None)
        except Exception:
            pass
    pyglet.gl.current_context = None
    pyglet.gl.gl_info.remove_active_context()


def _restore_context(window: "Window | None", prev_context) -> None:
    if prev_context is not None:
        if window is None or prev_context is not window.context:
            prev_context.set_current()
    elif window is not None and window.context is not None:
        _release_window_context(window)


class ImageWindow:
    """Display a 2D grayscale or 3D RGB/RGBA uint8 image in a resizable pyglet window."""

    def __init__(self, title: str):
        self._title = title
        self._window: "Window | None" = None
        self._texture: "Texture | None" = None

    @property
    def is_open(self) -> bool:
        return self._window is not None

    def _create_window(self, width: int, height: int) -> None:
        pyglet.options["shadow_window"] = False
        if pyglet.options.get("dpi_scaling") != "real":
            pyglet.options["dpi_scaling"] = "real"
        screen = get_default_screen()
        # Use an unshared context so mismatched pixel formats (e.g. Viewer's MSAA / Core profile) never clash on Cocoa.
        config = screen.get_best_config(pyglet.gl.Config(double_buffer=True))
        window = pyglet.window.Window(
            width=width,
            height=height,
            caption=self._title,
            resizable=True,
            visible=False,
            vsync=False,
            screen=screen,
            context=config.create_context(None),
        )
        window.push_handlers(on_draw=self._on_draw, on_close=self._on_close)
        if not (pyglet.options["headless"] or os.environ.get("GS_HEADLESS")):
            window.set_visible(True)
        self._window = window

    def _draw(self) -> None:
        if self._window is not None and self._texture is not None:
            self._window.clear()
            self._texture.blit(0, 0, width=self._window.width, height=self._window.height)

    def _on_draw(self) -> None:
        if self._window is None or self._texture is None:
            return
        prev_context = pyglet.gl.current_context
        self._window.switch_to()
        try:
            self._draw()
            self._window.flip()
        finally:
            _restore_context(self._window, prev_context)

    def _on_close(self) -> bool:
        self.close()
        return EVENT_HANDLED

    def update(self, image: np.ndarray) -> None:
        if image.ndim == 2:
            # OpenGL 3.3 Core Profile removed GL_LUMINANCE and single-channel GL_RED renders red, so expand grayscale
            # frames to RGB.
            image = np.repeat(image[..., None], 3, axis=-1)
        height, width, channels = image.shape
        fmt = "RGBA" if channels == 4 else "RGB"

        prev_context = pyglet.gl.current_context
        try:
            if self._window is None:
                self._create_window(width, height)
            self._window.switch_to()

            if self._texture is not None and (self._texture.width != width or self._texture.height != height):
                self._texture.delete()
                self._texture = None
                self._window.set_size(width, height)

            flipped = np.ascontiguousarray(image[::-1])
            img_data = pyglet.image.ImageData(width, height, fmt, flipped.tobytes(), pitch=width * channels)
            if self._texture is None:
                self._texture = img_data.get_texture()
            else:
                self._texture.blit_into(img_data, 0, 0, 0)

            self._draw()
            self._window.flip()
        finally:
            _restore_context(self._window, prev_context)

    def dispatch_events(self) -> None:
        if self._window is not None:
            self._window.dispatch_events()

    def close(self) -> None:
        if self._window is None:
            return
        window, texture = self._window, self._texture
        self._window = None
        self._texture = None
        prev_context = pyglet.gl.current_context
        try:
            window.switch_to()
            if texture is not None:
                texture.delete()
            window.close()
        finally:
            _restore_context(None, prev_context if prev_context is not window.context else None)


__all__ = ["ImageWindow"]
