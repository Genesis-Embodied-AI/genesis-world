from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, NamedTuple

import numpy as np
import torch

import genesis as gs
from genesis.options.renderers import RendererOptions
from genesis.repr_base import RBC
from genesis.utils.misc import BuildableMixin
from genesis.utils.registry import Registry

if TYPE_CHECKING:
    from genesis.options.vis import VisOptions

    from .camera import Camera
    from .visualizer import Visualizer


# The renderer class of each class of renderer options, as 'Renderer.__init_subclass__' records it
RENDERERS_MAP: Registry[RendererOptions, "Renderer"] = Registry()


class CameraImages(NamedTuple):
    """The images of a camera, None for each of those that were not requested.

    They hold one image per rendered environment if the camera is batched (see 'Camera.is_batched').
    """

    rgb: np.ndarray | torch.Tensor | None
    """The colors, as integers from 0 to 255."""
    depth: np.ndarray | torch.Tensor | None
    """The depth along the line of sight, or along the ray of each pixel for a fisheye camera."""
    segmentation: np.ndarray | torch.Tensor | None
    """The index of what each pixel shows in 'Renderer.seg_idxc_map', 0 for the background."""
    normal: np.ndarray | torch.Tensor | None
    """The surface normals, as colors."""


class Renderer[OptionsT: RendererOptions](BuildableMixin, RBC, ABC):
    """The renderer drawing the images of the cameras of a scene.

    A renderer class states the class of the options configuring it as its generic argument, such as
    ``class MyRenderer(Renderer[MyRendererOptions])``. A scene given these options, or a subclass of them, as its
    `renderer` creates the renderer, whether Genesis or an extension declares it.

    A renderer implements 'add_camera', 'update_camera' and 'render_camera'. It reads what it draws from the render
    context of the simulator, and may leave the images it does not produce to the rasterizer of the visualizer, which
    exists in every scene for the interactive viewer and the debug cameras.
    """

    is_built_after_cameras: ClassVar[bool] = False
    """Whether 'build' runs once every camera is built, 'add_camera' and 'update_camera' then being called before it."""

    has_scene_lights: ClassVar[bool] = True
    """Whether the renderer draws the lights added with ``scene.add_light(options)``."""

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        RENDERERS_MAP.record(cls, Renderer)

    def __init__(self, visualizer: "Visualizer", options: OptionsT, vis_options: "VisOptions") -> None:
        self._visualizer = visualizer
        self._options = options

    @property
    def is_batched(self) -> bool:
        """Whether a camera bound to no environment gets one image per rendered environment.

        Such a camera is bound to the first rendered environment otherwise. False by default.
        """
        return False

    @property
    def is_software(self) -> bool:
        """Whether the renderer falls back to software rendering, once it is built. False by default."""
        return False

    @property
    def seg_idxc_map(self) -> dict:
        """What each index of the segmentation images stands for. That of the rasterizer by default."""
        return self._visualizer.context.seg_idxc_map

    @gs.assert_unbuilt
    def build(self) -> None:
        """Allocate what the renderer needs, the simulation being built."""
        self._is_built = True

    def destroy(self) -> None:
        """Release what the renderer holds."""
        self._is_built = False

    def reset(self) -> None:
        """Drop the images kept from previous renders, the scene or a camera having changed. Does nothing by default."""

    @abstractmethod
    def add_camera(self, camera: "Camera") -> None:
        """Register a camera as it builds, raising if the renderer does not support it."""

    @abstractmethod
    def update_camera(self, camera: "Camera") -> None:
        """Take the new pose or the new intrinsics of a camera into account."""

    @abstractmethod
    def render_camera(
        self,
        camera: "Camera",
        rgb: bool = True,
        depth: bool = False,
        segmentation: bool = False,
        normal: bool = False,
        antialiasing: bool = False,
    ) -> CameraImages:
        """Render the requested images of a camera, in the current state of the scene."""

    def render(
        self,
        rgb: bool = True,
        depth: bool = False,
        segmentation: bool = False,
        normal: bool = False,
        antialiasing: bool = False,
    ) -> CameraImages:
        """Render all the cameras at once, each item holding one image per camera. Raises by default."""
        gs.raise_exception(f"{type(self).__name__} does not support rendering all cameras at once.")

    def colorize_seg_idxc_arr(self, seg_idxc_arr: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """Return the colors of a segmentation image. Those of the rasterizer by default."""
        return self._visualizer.context.colorize_seg_idxc_arr(seg_idxc_arr)

    def add_light(
        self,
        pos,
        dir,
        color=(1.0, 1.0, 1.0),
        intensity=1.0,
        directional=False,
        castshadow=True,
        cutoff=45.0,
        attenuation=0.0,
    ) -> None:
        """Add a light given by its raw parameters. Raises by default."""
        gs.raise_exception(
            f"'scene.add_light(pos, dir, ...)' is not supported by {type(self).__name__}. Use "
            "'scene.add_light(options)' with the options of a light, such as 'gs.lights.DirectionalLight'."
        )

    def add_mesh_light(self, mesh, color, intensity, pos, quat, revert_dir, double_sided, cutoff) -> None:
        """Add a mesh emitting light. Raises by default."""
        gs.raise_exception(f"{type(self).__name__} does not support mesh lights. Use 'scene.add_light' instead.")
