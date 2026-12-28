"""OpenGL rasterizer of Genesis."""

import ctypes.util
import os
import sys

from genesis.utils.misc import has_display

# PyOpenGL binds every OpenGL function to the library of the platform selected when OpenGL is first imported (see
# OSMesaContext), so the platform must be settled here. Offscreen rendering on Linux goes through EGL, and a headless
# machine lacking it can still render through OSMesa, a self-contained software rasterizer: select it upfront, leaving
# an explicit choice untouched. A machine with a display keeps its window-system platform, which the viewer relies on.
if sys.platform == "linux" and "PYOPENGL_PLATFORM" not in os.environ:
    if ctypes.util.find_library("EGL") is None and ctypes.util.find_library("OSMesa") and not has_display():
        os.environ["PYOPENGL_PLATFORM"] = "osmesa"

from .camera import Camera, FisheyeCamera, OrthographicCamera, PerspectiveCamera
from .constants import AreaShape, RenderFlags, TexChannels, TextAlign, ViewFlags, WireframeMode
from .context import RasterizerContext
from .light import AreaLight, DirectionalLight, Light, PointLight, SpotLight
from .material import Material
from .mesh import Mesh
from .offscreen import OffscreenRenderer
from .primitive import Primitive
from .rasterizer import Rasterizer
from .renderer import Renderer
from .sampler import Sampler
from .scene import Node, Scene
from .texture import CubeMapTexture, Texture
from .viewer import Viewer

__all__ = [
    "AreaLight",
    "AreaShape",
    "Camera",
    "CubeMapTexture",
    "DirectionalLight",
    "FisheyeCamera",
    "Light",
    "Material",
    "Mesh",
    "Node",
    "OffscreenRenderer",
    "OrthographicCamera",
    "PerspectiveCamera",
    "PointLight",
    "Primitive",
    "Rasterizer",
    "RasterizerContext",
    "RenderFlags",
    "Renderer",
    "Sampler",
    "Scene",
    "SpotLight",
    "TexChannels",
    "TextAlign",
    "Texture",
    "ViewFlags",
    "Viewer",
    "WireframeMode",
]
