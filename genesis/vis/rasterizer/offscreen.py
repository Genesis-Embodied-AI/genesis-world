"""Headless offscreen OpenGL renderer wrapper for cameras."""

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from OpenGL.GL import GL_RENDERER, glGetString

import genesis as gs

from .constants import SOFTWARE_RENDERERS, RenderFlags
from .contexts import get_offscreen_context

if TYPE_CHECKING:
    from .renderer import Renderer
    from .scene import Node, Scene


class OffscreenRenderer:
    """Headless OpenGL context used by offscreen cameras.

    Parameters
    ----------
    seg_node_map : dict, optional
        Mapping from scene nodes to segmentation RGB colors. Defaults to None.
    """

    def __init__(self, seg_node_map: dict["Node", np.ndarray] | None = None):
        self._gl_context = get_offscreen_context()
        self._seg_node_map = seg_node_map
        self._is_current = False

        # Creating a context may make it current, so the context to restore must be captured first. Otherwise this one
        # would be left current, then restored after its destruction.
        prev_context = self._gl_context.capture_current()
        self._gl_context.create()
        self._gl_context.make_current()
        try:
            gl_device = glGetString(GL_RENDERER).decode()
            gs.logger.debug(f"Using offscreen rendering OpenGL device: {gl_device}")
            self._is_software = any(name in gl_device for name in SOFTWARE_RENDERERS)
            if self._is_software:
                gs.logger.info("Software rendering context detected. Beware rendering will be slow.")
        finally:
            self._gl_context.release()
            if prev_context is not None:
                prev_context()

    @property
    def is_software(self) -> bool:
        """bool : Whether this OpenGL context uses a CPU software rasterizer."""
        return self._is_software

    def make_current(self) -> None:
        """Bind the offscreen GL context to the current thread."""
        if self._is_current:
            gs.raise_exception("The context is current already. Please call 'make_uncurrent' first.")
        self._gl_context.make_current()
        self._is_current = True

    def make_uncurrent(self) -> None:
        """Unbind the offscreen GL context from the current thread."""
        if not self._is_current:
            gs.raise_exception("The method was called before making a context current.")
        self._gl_context.release()
        self._is_current = False

    def save_current_context(self) -> Callable[[], None] | None:
        """Capture whichever GL context is currently bound as a zero-argument restore callable."""
        return self._gl_context.capture_current()

    def render(
        self,
        scene: "Scene",
        renderer: "Renderer",
        camera_node: "Node",
        rgb: bool = True,
        depth: bool = False,
        seg: bool = False,
        normal: bool = False,
        shadow: bool = False,
        plane_reflection: bool = False,
        split_envs: bool = False,
        env_idx: int | None = None,
        debug_view: bool = False,
    ) -> tuple[np.ndarray, ...]:
        """Render requested modalities from a camera in the currently bound offscreen context."""
        if seg and rgb:
            gs.raise_exception("RGB and segmentation map cannot be rendered in the same forward pass.")
        if not self._is_current:
            gs.raise_exception(
                "Ensure that the right context is set before rendering. Please call the method 'make_current'."
            )
        return renderer.render_images(
            scene,
            RenderFlags.OFFSCREEN,
            camera_node,
            rgb=rgb,
            depth=depth,
            seg_node_map=self._seg_node_map if seg else None,
            normal=normal,
            shadow=shadow,
            plane_reflection=plane_reflection,
            split_envs=split_envs,
            env_idx=env_idx,
            debug_view=debug_view,
        )

    def delete(self) -> None:
        """Destroy the offscreen GL context and free its native handle."""
        # This context is not made current here: another renderer may be mid-render when this one is garbage collected.
        # 'destroy' makes it current only where the backend requires it.
        if self._gl_context is not None:
            self._gl_context.destroy()
            self._gl_context = None

    def __del__(self):
        try:
            self.delete()
        except Exception:
            pass


__all__ = ["OffscreenRenderer"]
