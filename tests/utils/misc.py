import numbers
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum

import numpy as np
import torch

from OpenGL.GL import GL_RENDERER, glGetString

import genesis as gs
from genesis.vis.rasterizer import OffscreenRenderer


@contextmanager
def no_cuda_sync() -> Iterator[None]:
    """Raise on synchronizing CUDA operations within the block, leaving other backends untouched."""
    if gs.device.type != "cuda":
        yield
        return
    prev_mode = torch.cuda.get_sync_debug_mode()
    # PyTorch warns once that synchronization debug mode is a prototype, which the test suite turns into an error
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Synchronization debug mode")
        torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)


def pprint_oneline(data, delimiter, digits=None):
    msg_items = []
    for key, value in data.items():
        if isinstance(value, Enum):
            value = value.name
        if digits is not None and isinstance(value, (numbers.Real, np.floating)):
            value = f"{value:.{digits}f}"
        msg_item = "=".join((key, str(value)))
        msg_items.append(msg_item)
    return delimiter.join(msg_items)


def get_masks_mean_color(rgb, masks):
    """Return the mean color of an image over each of some boolean masks.

    The masks stack along the axis before their image axes, and broadcast against the image over the axes before it,
    such as the environments of a camera rendering each one apart. The result holds one color per mask.
    """
    masks_weight = masks / masks.sum(axis=(-2, -1), keepdims=True)
    return np.sum(masks_weight[..., None] * rgb[..., None, :, :, :], axis=(-3, -2))


def get_shown_color(colors, colors_black, colors_white):
    """Return the color shown by some rendered colors, each channel 1 when lit and 0 when dark.

    A channel is lit when it matches that of a white surface and dark when it matches that of a black surface, both
    rendered under the same light. A channel matching neither is NaN, which matches no color.

    Parameters
    ----------
    colors : np.ndarray
        The rendered colors, the channels along the last axis.
    colors_black : np.ndarray
        The rendered color of a black surface, which broadcasts against the colors.
    colors_white : np.ndarray
        The rendered color of a white surface, which broadcasts against the colors.
    """
    # Specular reflection varies with the viewing angle, so two surfaces of the same color at different places in the
    # view render slightly differently
    COLOR_ATOL = 20.0

    is_lit, is_dark = np.abs(colors - colors_white) < COLOR_ATOL, np.abs(colors - colors_black) < COLOR_ATOL
    return np.select((is_lit, is_dark), (1.0, 0.0), np.nan)


def get_opengl_device() -> str:
    """Return the name of the device that OpenGL renders on offscreen, such as "Apple Software Renderer"."""
    renderer = OffscreenRenderer()
    renderer.make_current()
    try:
        return glGetString(GL_RENDERER).decode()
    finally:
        renderer.make_uncurrent()
        renderer.delete()
