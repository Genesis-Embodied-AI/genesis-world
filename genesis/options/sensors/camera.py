"""
Camera sensor options for Rasterizer, Raytracer, and Batch Renderer backends.
"""

from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from pydantic import Field, StrictBool

import genesis as gs
from genesis.typing import (
    Matrix4x4Type,
    PositiveFloat,
    PositiveInt,
    PositiveVec2IType,
    UnitVec4FType,
    ValidFloat,
    Vec3FType,
)
from genesis.utils.warnings import warn_once

from ..surfaces import Surface
from ..vis import FisheyeLens
from .options import KinematicSensorOptionsMixin

if TYPE_CHECKING:
    from genesis.engine.sensors.base_sensor import Sensor
    from genesis.engine.sensors.camera import BatchRendererCameraSensor, RasterizerCameraSensor, RaytracerCameraSensor


class BaseCameraOptions[SensorT: "Sensor"](KinematicSensorOptionsMixin[SensorT]):
    """
    Base class for camera sensor options containing common properties.

    Parameters
    ----------
    res : tuple[int, int]
        Resolution as (width, height). Default is (512, 512).
    pos : array-like[float, float, float]
        Camera position offset. If attached to a link, this is relative to the link frame.
        If not attached, this is relative to the world origin. Default is (3.5, 0.0, 1.5).
    lookat : array-like[float, float, float]
        Point the camera looks at, in the same frame as pos. Default is (0, 0, 0).
    up : array-like[float, float, float]
        Up vector for camera orientation. Default is (0, 0, 1).
    fov : float
        Vertical field of view in degrees. Default is 60.0.
    offset_T : array-like, shape (4, 4), optional
        4x4 transformation matrix specifying the camera's pose relative to the link it is attached to, or to the world
        origin for a static camera. It takes priority over pos, lookat and up. Default is None.
    """

    res: PositiveVec2IType = (512, 512)
    pos: Vec3FType = (3.5, 0.0, 1.5)
    lookat: Vec3FType = (0.0, 0.0, 0.0)
    up: Vec3FType = (0.0, 0.0, 1.0)
    fov: ValidFloat = Field(default=60.0, gt=0, lt=180)
    offset_T: Matrix4x4Type | None = None

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if self.history_length > 0:
            gs.raise_exception(
                "Camera sensors do not support `history_length`. The camera read path renders lazily on read() "
                "and bypasses the shared sensor cache that backs the history buffer."
            )
        if self.offset_T is not None:
            offset_T = np.array(self.offset_T)
            R = offset_T[:3, :3]
            # The tolerance leaves room for a matrix written by hand with three decimals
            is_rotation = np.allclose(R @ R.T, np.eye(3), atol=2e-3) and np.linalg.det(R) > 0.0
            if not is_rotation or not np.allclose(offset_T[3], (0.0, 0.0, 0.0, 1.0)):
                gs.raise_exception(f"offset_T must be a rigid transform, without scale or reflection. Got: {offset_T}")


class RasterizerCameraOptions(BaseCameraOptions["RasterizerCameraSensor"]):
    """
    Options for Rasterizer camera sensor (OpenGL-based rendering).

    A fisheye camera sees through a fisheye lens, whose wide view may span more than the half space in front of it.
    Given a `lens`, it follows the calibration of a real camera, its intrinsics and its distortion in the Kannala-Brandt
    model of OpenCV. Without lens, it is an equidistant projection, the circle inscribed in the image spanning `fov`.
    Its depth image holds the distance of each pixel to the camera along its ray. The faces of a cube map around the
    camera that the image reaches are rendered, up to six passes of the scene per image, and resampled.

    Parameters
    ----------
    model : str | None
        The projection of the camera: 'pinhole' or 'fisheye', None for that of its `lens`, pinhole without lens. Default
        is None.
    lens : gs.options.FisheyeLens | None
        The calibrated lens of a fisheye camera, which gives its field of view. Default is None.
    fov : float | None
        The vertical field of view in degrees, below 180, or for a fisheye camera the angle that the circle inscribed in
        its image spans, up to 360. A calibrated fisheye lens gives it. None for 60 degrees otherwise.
    near : float
        Near clipping plane distance. Default is 0.01.
    far : float
        Far clipping plane distance, the largest distance to the camera drawn for a fisheye camera. Default is 100.0.
    """

    model: Literal["pinhole", "fisheye"] | None = None
    lens: FisheyeLens | None = None
    fov: ValidFloat | None = Field(default=None, gt=0, le=360)
    near: PositiveFloat = 0.01
    far: PositiveFloat = 100.0

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if self.far <= self.near:
            gs.raise_exception(f"far must be greater than near, got near={self.near}, far={self.far}")
        if self.model is None:
            self.model = "pinhole" if self.lens is None else "fisheye"
        if self.lens is not None:
            if self.model != "fisheye":
                gs.raise_exception("A fisheye lens applies to the fisheye camera model alone.")
            if self.fov is not None:
                gs.raise_exception("The field of view of a camera with a calibrated fisheye lens comes from its lens.")
        elif self.fov is None:
            self.fov = 60.0
        elif self.model == "pinhole" and self.fov >= 180.0:
            gs.raise_exception(f"The field of view of a pinhole camera must be below 180 degrees, got {self.fov}.")


class RaytracerCameraOptions(BaseCameraOptions["RaytracerCameraSensor"]):
    """
    Options for Raytracer camera sensor (LuisaRender path tracing).

    Parameters
    ----------
    model : str
        Camera model: "pinhole" or "thinlens". Default is "pinhole".
    spp : int
        Samples per pixel for path tracing. Default is 256.
    denoise : bool
        Whether to apply denoising. Default is False.
    aperture : float
        The f-number of the lens of a thin-lens camera: its focal length over the diameter of its opening. A smaller
        f-number widens the opening and blurs more what lies away from the focus distance. Defaults to None, for 2.8.
    focal_len : float
        The focal length of the lens of a thin-lens camera in meters. At the same f-number, a longer focal length
        widens the opening and blurs more what lies away from the focus distance, while `fov` alone sets what the
        camera sees. Defaults to None, for 0.05.
    focus_dist : float
        Focus distance in meters for a thin-lens camera. It also sets how far the debug drawing of the view extends, for
        both camera models. Default is 3.0.
    """

    model: Literal["pinhole", "thinlens"] = "pinhole"
    spp: PositiveInt = 256
    denoise: StrictBool = False
    aperture: PositiveFloat | None = None
    focal_len: PositiveFloat | None = None
    focus_dist: PositiveFloat = 3.0

    # Deprecated (see 'gs.renderers.RayTracer', whose environment every camera of the scene shares)
    env_surface: Surface | None = Field(default=None, exclude=True, repr=False)
    env_radius: PositiveFloat = Field(default=15.0, exclude=True, repr=False)
    env_pos: Vec3FType = Field(default=(0.0, 0.0, 0.0), exclude=True, repr=False)
    env_quat: UnitVec4FType = Field(default=(1.0, 0.0, 0.0, 0.0), exclude=True, repr=False)

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if self.model == "thinlens":
            if self.aperture is None:
                self.aperture = 2.8
            if self.focal_len is None:
                self.focal_len = 0.05
        elif self.aperture is not None or self.focal_len is not None:
            gs.raise_exception(
                "aperture and focal_len apply to the thinlens camera model alone. Set `model='thinlens'`, or remove them."
            )
        for name in ("env_surface", "env_radius", "env_pos", "env_quat"):
            if name in self.model_fields_set:
                msg = (
                    f"'{name}' is deprecated and has no effect on a camera sensor. Set it on the renderer of the scene "
                    f"with 'gs.renderers.RayTracer({name}=...)' instead."
                )
                warn_once(type(self), msg)


class BatchRendererCameraOptions(BaseCameraOptions["BatchRendererCameraSensor"]):
    """
    Options for Batch Renderer camera sensor (Madrona GPU batch rendering).

    Note: All batch renderer cameras must have the same resolution.

    Parameters
    ----------
    model : str
        Camera model: "pinhole" or "fisheye". Default is "pinhole".
    use_rasterizer : bool
        Whether to use rasterizer mode. Default is True.
    """

    model: Literal["pinhole", "fisheye"] = "pinhole"
    near: PositiveFloat = 0.01
    far: PositiveFloat = 100.0
    use_rasterizer: StrictBool = True

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if self.far <= self.near:
            gs.raise_exception(f"far must be greater than near, got near={self.near}, far={self.far}")
