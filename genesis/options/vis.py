import sys
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np

from pydantic import Field, StrictBool, model_validator

import genesis as gs
import genesis.utils.geom as gu
from genesis.datatypes import List
from genesis.typing import (
    IArrayType,
    Matrix3x3Type,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    PositiveVec2FType,
    PositiveVec2IType,
    PositiveVec3FType,
    StrEnumType,
    UnitIntervalVec3Type,
    UnitVec3FType,
    UnitVec4FType,
    ValidFloat,
    Vec3FType,
    Vec4FType,
)
from genesis.utils.serialization import ignore_invalid_load

from .options import Options


if TYPE_CHECKING:
    LightType = Mapping[str, Any] | "DirectionalLight" | "PointLight" | "SpotLight" | "AreaLight"
    LightArray = Sequence[LightType]
else:
    LightType = Annotated["DirectionalLight | PointLight | SpotLight | AreaLight", Field(discriminator="type")]
    LightArray = Annotated[List[LightType], Field(strict=False)]


class ViewerOptions(Options):
    """
    Options configuring preperties of the interactive viewer.

    Note
    ----
    The viewer's camera uses the `Rasterizer` backend regardless of `gs.renderers.*` when creating the scene.

    Parameters
    ----------
    res : tuple, shape (2,), optional
        The resolution of the viewer. If not set, will auto-compute using resolution of the connected display.
    run_in_thread : bool
        Whether to run the viewer in a background thread, where it stays responsive while the simulation is idle. If
        None, it runs in a background thread wherever the platform supports it. MacOS only supports the main thread,
        so asking for a background thread there raises an error. A scene file recording such a request is loaded
        as asking for the platform default, so it opens on every platform.
    refresh_rate : int
        The rate (in frames per second) at which the viewer repaints on screen, and the framerate the video recorded
        from the viewer window is encoded at. Independent of the physics timestep, and of the framerate passed to
        `camera.start_recording`.
    realtime_factor : float | None
        Multiple of wall-clock real time that one second of playback stands for (1.0 is real time, 2.0 is twice as
        fast). When the viewer is shown, the simulation is paced to it, falling behind gracefully when it cannot keep
        up. It also sets the speed of the videos recorded by `camera.start_recording`, viewer or not. Set to None to
        run as fast as possible, which recordings treat as real time since there is no pace to follow. Defaults
        to 1.0.
    camera_pos : tuple of float, shape (3,)
        The position of the viewer's camera.
    camera_lookat : tuple of float, shape (3,)
        The lookat position that the camera.
    camera_up : tuple of float, shape (3,)
        The up vector of the camera's extrinsic pose.
    camera_fov : float
        The field of view (in degrees) of the camera.
    enable_help_text : bool
        Whether to enable the rendering of instructions text in the viewer.
    enable_default_keybinds : bool
        Whether to enable the default keyboard controls in the viewer.
    enable_gui : bool
        Whether to automatically attach the ImGui overlay panel when the viewer is constructed. Defaults
        to False. The overlay renders its own controls and captures keyboard input, so it requires
        enable_help_text and enable_default_keybinds to be False; they default to False when enable_gui is
        True, and explicitly setting either to True alongside enable_gui raises an error. Scene editing
        controls (Rebuild Scene, Add Entity, per-entity remove) are visible but disabled unless the scene
        is managed by a gs.InteractiveScene that supports them.
    update_on_setters : bool, optional
        Whether the viewer shows the changes of a setter (``set_pos``, ``set_qpos``, ...) right away, without waiting
        for a step. False speeds up a loop calling setters at every step, at the cost of showing these changes only at
        the next refresh of the viewer, which a step triggers. A script calling setters without stepping then leaves
        the window as it is, unresponsive to input when the window has no thread of its own (see ``run_in_thread``).
        Defaults to True.
    """

    res: PositiveVec2IType | None = None
    # MacOS serves the viewer window from its main thread only (see Visualizer).
    run_in_thread: Annotated[
        StrictBool | None, ignore_invalid_load((None, False) if sys.platform == "darwin" else (None, False, True))
    ] = None
    refresh_rate: PositiveInt = 60
    realtime_factor: PositiveFloat | None = 1.0
    camera_pos: Vec3FType = (3.5, 0.5, 2.5)
    camera_lookat: Vec3FType = (0.0, 0.0, 0.5)
    camera_up: Vec3FType = (0.0, 0.0, 1.0)
    camera_fov: float = 40
    enable_help_text: StrictBool = True
    enable_default_keybinds: StrictBool = True
    enable_gui: StrictBool = False
    update_on_setters: StrictBool = True
    # Deprecated alias for refresh_rate, resolved in model_post_init.
    max_FPS: PositiveInt | None = None

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        # 'max_FPS' is deprecated in favor of 'refresh_rate'; map it over when set, but refuse to guess which the user
        # meant when they also set 'refresh_rate' explicitly.
        if self.max_FPS is not None:
            if "refresh_rate" in self.model_fields_set:
                gs.raise_exception("'max_FPS' is deprecated and replaced by 'refresh_rate'; set only one of them.")
            gs.logger.warning("'max_FPS' is deprecated and will be removed; it now maps to 'refresh_rate'.")
            self.refresh_rate = self.max_FPS
        if not self.enable_gui:
            return
        # The GUI overlay renders its own controls and captures keyboard input, so the help-text overlay and default
        # keybind plugin must be off. Default them off when the user left them implicit, but raise if the user
        # explicitly requested a conflicting value.
        if self.enable_help_text:
            if "enable_help_text" in self.model_fields_set:
                gs.raise_exception("'enable_help_text' must be False when 'enable_gui' is True.")
            self.enable_help_text = False
        if self.enable_default_keybinds:
            if "enable_default_keybinds" in self.model_fields_set:
                gs.raise_exception("'enable_default_keybinds' must be False when 'enable_gui' is True.")
            self.enable_default_keybinds = False


class _ValueOptions(Options):
    """Options holding a single value, which goes positionally when written by hand and by keyword from a mapping."""

    def __init__(self, value: float | None = None, /, **data: Any) -> None:
        if value is not None:
            data["value"] = value
        super().__init__(**data)


class LightIntensity(_ValueOptions):
    """
    The intensity of a light in a given unit (see Lux, Lumen, Candela, Nit and EV100).

    Parameters
    ----------
    value : float
        The intensity, in the unit of the class.
    """

    unit: StrEnumType[gs.light_unit]
    value: ValidFloat


class Lux(LightIntensity):
    """The illuminance that a light gives a surface facing it, in lumen per square meter."""

    unit: Literal[gs.light_unit.lux] = gs.light_unit.lux
    value: NonNegativeFloat


class Lumen(LightIntensity):
    """The luminous flux of a light, the total light it emits."""

    unit: Literal[gs.light_unit.lumen] = gs.light_unit.lumen
    value: NonNegativeFloat


class Candela(LightIntensity):
    """The luminous intensity of a light, in lumen per steradian, the light it emits along one direction."""

    unit: Literal[gs.light_unit.candela] = gs.light_unit.candela
    value: NonNegativeFloat


class Nit(LightIntensity):
    """The luminance of the surface of a light, in candela per square meter."""

    unit: Literal[gs.light_unit.nit] = gs.light_unit.nit
    value: NonNegativeFloat


class EV100(LightIntensity):
    """
    The exposure value at ISO 100, a base-2 logarithmic scale of brightness.

    It reads as 2**(EV100 - 3) candela for a point or a spot light, and as 2**(EV100 - 3) nit for an area light. Its
    value lies in [-64, 64].
    """

    unit: Literal[gs.light_unit.ev100] = gs.light_unit.ev100
    value: Annotated[ValidFloat, Field(ge=-64.0, le=64.0)]


if TYPE_CHECKING:
    PunctualIntensityType = float | Lumen | Candela | EV100
    AreaIntensityType = float | Lumen | Nit | EV100
else:
    PunctualIntensityType = NonNegativeFloat | Annotated[Lumen | Candela | EV100, Field(discriminator="unit")]
    AreaIntensityType = NonNegativeFloat | Annotated[Lumen | Nit | EV100, Field(discriminator="unit")]


class Kelvin(_ValueOptions):
    """
    The color of the light of a black body at a temperature, such as 2700 K for a warm bulb or 6500 K for daylight.

    Parameters
    ----------
    value : float
        The temperature in kelvin, in [1667, 25000].
    """

    value: Annotated[ValidFloat, Field(ge=1667.0, le=25000.0)]

    @property
    def rgb(self) -> tuple[float, float, float]:
        """
        The color in linear sRGB, scaled so that its largest channel is 1, the intensity of the light setting the
        brightness.

        It follows the cubic fit of the Planckian locus by Kang et al. (2002). A channel outside the sRGB gamut, the
        blue at the lowest temperatures, is clipped to 0.
        """
        t_inv = 1e3 / self.value
        if self.value <= 4000.0:
            x = ((-0.2661239 * t_inv - 0.2343589) * t_inv + 0.8776956) * t_inv + 0.179910
        else:
            x = ((-3.0258469 * t_inv + 2.1070379) * t_inv + 0.2226347) * t_inv + 0.240390
        if self.value <= 2222.0:
            y = ((-1.1063814 * x - 1.34811020) * x + 2.18555832) * x - 0.20219683
        elif self.value <= 4000.0:
            y = ((-0.9549476 * x - 1.37418593) * x + 2.09137015) * x - 0.16748867
        else:
            y = ((3.0817580 * x - 5.87338670) * x + 3.75112997) * x - 0.37001483
        # The tristimulus values of unit luminance, then the linear sRGB primaries under the D65 white point
        xyz = np.array((x / y, 1.0, (1.0 - x - y) / y))
        xyz_to_rgb = np.array(
            (
                (3.2406, -1.5372, -0.4986),
                (-0.9689, 1.8758, 0.0415),
                (0.0557, -0.2040, 1.0570),
            )
        )
        rgb = np.clip(xyz_to_rgb @ xyz, 0.0, None)
        return tuple((rgb / rgb.max()).tolist())


class LightOptions(Options):
    """The options every kind of light shares (see DirectionalLight, PointLight, SpotLight and AreaLight)."""

    color: UnitIntervalVec3Type | Kelvin = (1.0, 1.0, 1.0)

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        # Every reader of the intensity sees a unit class, a float being lux on a directional light and lumen elsewhere
        if isinstance(self.intensity, float):
            self.intensity = Lux(self.intensity) if isinstance(self, DirectionalLight) else Lumen(self.intensity)

    @property
    def rgb(self) -> tuple[float, float, float]:
        """The color of the light in linear RGB, the color of a temperature for a ``Kelvin`` color."""
        return self.color.rgb if isinstance(self.color, Kelvin) else self.color

    def emission(self, intensity: LightIntensity) -> float:
        """
        Return an intensity of the light in the unit its kind emits in: lux for a directional light, candela for a point
        or a spot light, and nit for an area light.

        A flux in lumen spreads over the full sphere around a point or a spot light. EV100 reads as 2**(EV100 - 3)
        candela, or nit for an area light.
        """
        if isinstance(intensity, EV100):
            return 2.0 ** (intensity.value - 3.0)
        if isinstance(intensity, Lumen):
            return intensity.value / (4.0 * np.pi)
        return intensity.value


class DirectionalLight(LightOptions):
    """
    Light coming from infinitely far away along one direction, like the sun.

    Parameters
    ----------
    intensity : float | Lux, optional
        The illuminance of the light on a surface facing it, a float being in lux. Defaults to 1.
    dir : tuple of float, shape (3,), optional
        The direction the light travels in. Defaults to (0, 0, -1).
    angular_diameter : float, optional
        The angle in degrees that the source spans in the sky, in [0, 180], which softens the edges of shadows. The
        rasterizer draws sharp shadows whatever its value. Defaults to 0.
    color : tuple of float, shape (3,) | Kelvin, optional
        The color of the light, each channel in [0, 1], or a temperature. Defaults to white.
    """

    type: Literal["directional"] = "directional"
    intensity: NonNegativeFloat | Annotated[Lux, Field(strict=False)] = 1.0
    dir: UnitVec3FType = (0.0, 0.0, -1.0)
    angular_diameter: Annotated[NonNegativeFloat, Field(le=180.0)] = 0.0


class PositionedLight(LightOptions):
    """The options every light standing at a position shares (see PointLight, SpotLight and AreaLight)."""

    pos: Vec3FType = (0.0, 0.0, 0.0)
    quat: UnitVec4FType = (1.0, 0.0, 0.0, 0.0)
    range: PositiveFloat | None = None
    texture: str | None = None


class PointLight(PositionedLight):
    """
    Light shining in every direction from one point, like a bulb.

    Parameters
    ----------
    intensity : float | Lumen | Candela | EV100, optional
        The intensity of the light, a float being its luminous flux in lumen. Defaults to Candela(1.0).
    pos : tuple of float, shape (3,), optional
        The position of the light, in the frame of each environment. Defaults to (0, 0, 0).
    quat : tuple of float, shape (4,), optional
        The orientation of the light, as a quaternion (w, x, y, z), which orients its texture. Defaults to identity.
    range : float | None, optional
        The distance at which the light fades out to zero, which bounds the surfaces it lights. The light falls off
        faster than the physical inverse square at every distance, by 12% at half the range. None for a light that
        reaches every distance. Defaults to None.
    texture : str | None, optional
        The path of a cubemap image modulating the light by direction, as a lamp shade does. The rasterizer refuses it.
        Defaults to None.
    color : tuple of float, shape (3,) | Kelvin, optional
        The color of the light, each channel in [0, 1], or a temperature. Defaults to white.
    """

    type: Literal["point"] = "point"
    intensity: PunctualIntensityType = Candela(1.0)


class SpotLight(PositionedLight):
    """
    Light shining within a cone from one point, like a torch or a stage spot.

    Parameters
    ----------
    intensity : float | Lumen | Candela | EV100, optional
        The intensity of the light on its axis, a float being in lumen. A flux in lumen is the one the light would emit
        in every direction without its cone, so that the brightness on the axis stays the same whatever the angles of
        the cone. Defaults to Candela(1.0).
    inner_angle : float, optional
        The angle in degrees between the axis and the edge of the cone of full brightness. Defaults to 15.
    outer_angle : float, optional
        The angle in degrees between the axis and the edge of the cone, at which the light fades out to zero, in
        (inner_angle, 90). Defaults to 30.
    pos : tuple of float, shape (3,), optional
        The position of the light, in the frame of each environment. Defaults to (0, 0, 0).
    quat : tuple of float, shape (4,), optional
        The orientation of the light, as a quaternion (w, x, y, z). The cone points along the -z axis of the light
        frame. Defaults to identity, a cone pointing down.
    range : float | None, optional
        The distance at which the light fades out to zero (see PointLight). Defaults to None.
    texture : str | None, optional
        The path of an image projected by the light, as a gobo does. The rasterizer refuses it. Defaults to None.
    color : tuple of float, shape (3,) | Kelvin, optional
        The color of the light, each channel in [0, 1], or a temperature. Defaults to white.
    """

    type: Literal["spot"] = "spot"
    intensity: PunctualIntensityType = Candela(1.0)
    inner_angle: Annotated[ValidFloat, Field(ge=0.0, lt=90.0)] = 15.0
    outer_angle: Annotated[ValidFloat, Field(gt=0.0, lt=90.0)] = 30.0
    dir: UnitVec3FType | None = None
    cutoff: Annotated[ValidFloat, Field(gt=0.0, lt=90.0)] | None = None

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if self.dir is not None:
            if "quat" in self.model_fields_set:
                gs.raise_exception("'dir' is deprecated and replaced by 'quat'. Set only the latter.")
            gs.logger.warning(
                "'dir' of a spot light is deprecated. Use 'quat', which turns the -z axis of the light frame onto the "
                "axis of the cone."
            )
            # The frame the rasterizer built from 'dir', so that the light renders the same
            self.quat = tuple(gu.R_to_quat(gu.z_up_to_R(-np.array(self.dir))).tolist())
            self.dir = None
            # The cone of a spot light declared with 'dir' alone spans the former default 'cutoff' of 45 degrees
            if not self.model_fields_set & {"inner_angle", "outer_angle", "cutoff"}:
                self.inner_angle, self.outer_angle = 0.0, 45.0
        if self.cutoff is not None:
            if self.model_fields_set & {"inner_angle", "outer_angle"}:
                gs.raise_exception("'cutoff' is deprecated and replaced by 'outer_angle'. Set only the latter.")
            gs.logger.warning("'cutoff' is deprecated. Use 'outer_angle=cutoff' with 'inner_angle=0.0'.")
            self.inner_angle, self.outer_angle, self.cutoff = 0.0, self.cutoff, None
        if self.inner_angle >= self.outer_angle:
            gs.raise_exception(
                f"The 'inner_angle' of a spot light must be smaller than its 'outer_angle', got {self.inner_angle} and "
                f"{self.outer_angle}."
            )


class BarnDoors(Options):
    """
    Flaps around a rectangular area light, which cut its beam off at their edges.

    Parameters
    ----------
    angle : float
        The angle in degrees between each flap and the axis of the light, 0 for flaps parallel to it, in [0, 90].
    length : float
        The length of each flap, in meters.
    """

    angle: Annotated[ValidFloat, Field(ge=0.0, le=90.0)]
    length: NonNegativeFloat


class Spread(Options):
    """
    A beam that an area light emits within a cone around its axis, like a softbox with a grid.

    Parameters
    ----------
    angle : float
        The full angle of the cone in degrees, 180 for the hemisphere a bare area light emits in, in (0, 180].
    """

    angle: Annotated[ValidFloat, Field(gt=0.0, le=180.0)]


class Rectangle(Options):
    """
    A flat rectangular emitting surface in the xy plane of the light frame, like a panel or a window.

    Parameters
    ----------
    width : float, optional
        The size along x, in meters. Defaults to 1.
    height : float, optional
        The size along y, in meters. Defaults to 1.
    barn_doors : BarnDoors | None, optional
        Flaps around the rectangle that cut its beam off. Defaults to None.
    """

    type: Literal["rectangle"] = "rectangle"
    width: PositiveFloat = 1.0
    height: PositiveFloat = 1.0
    barn_doors: BarnDoors | None = None

    @property
    def area(self) -> float:
        """The area of the emitting surface, in square meters."""
        return self.width * self.height


class Disc(Options):
    """
    A flat elliptic emitting surface in the xy plane of the light frame, like a round ceiling lamp.

    Parameters
    ----------
    radius : float | tuple of float, shape (2,), optional
        The radius in meters, or its value along x and along y for an ellipse. Defaults to 0.5.
    """

    type: Literal["disc"] = "disc"
    radius: PositiveFloat | PositiveVec2FType = 0.5

    @property
    def area(self) -> float:
        """The area of the emitting surface, in square meters."""
        return np.pi * np.prod(np.broadcast_to(self.radius, 2))


class Sphere(Options):
    """
    An ellipsoidal emitting surface, like a bare bulb.

    Parameters
    ----------
    radius : float | tuple of float, shape (3,), optional
        The radius in meters, or its value along x, y and z for an ellipsoid. Defaults to 0.5.
    """

    type: Literal["sphere"] = "sphere"
    radius: PositiveFloat | PositiveVec3FType = 0.5

    @property
    def area(self) -> float:
        """
        The area of the emitting surface, in square meters.

        The area of an ellipsoid follows the approximation of Knud Thomsen, exact for a sphere, within 1.1% otherwise.
        """
        a_p, b_p, c_p = np.broadcast_to(self.radius, 3) ** 1.6075
        return 4.0 * np.pi * ((a_p * b_p + a_p * c_p + b_p * c_p) / 3.0) ** (1.0 / 1.6075)


class Tube(Options):
    """
    A cylindrical emitting surface along the x axis of the light frame, like a fluorescent tube.

    Parameters
    ----------
    length : float, optional
        The length along x, in meters. Defaults to 1.
    radius : float | tuple of float, shape (2,), optional
        The radius in meters, or its value along y and along z for an elliptic section. Defaults to 0.05.
    """

    type: Literal["tube"] = "tube"
    length: PositiveFloat = 1.0
    radius: PositiveFloat | PositiveVec2FType = 0.05

    @property
    def area(self) -> float:
        """
        The area of the emitting surface, the side of the cylinder without its ends, in square meters.

        The perimeter of an elliptic section follows the approximation of Ramanujan, exact for a circle.
        """
        a, b = np.broadcast_to(self.radius, 2)
        return self.length * np.pi * (3.0 * (a + b) - np.sqrt((3.0 * a + b) * (a + 3.0 * b)))


if TYPE_CHECKING:
    AreaShapeType = Mapping[str, Any] | Rectangle | Disc | Sphere | Tube
else:
    AreaShapeType = Annotated[Rectangle | Disc | Sphere | Tube, Field(discriminator="type")]


class AreaLight(PositionedLight):
    """
    Light emitted by a surface, like a panel, a window or a tube, whose shadows soften with its size.

    The rasterizer lights a surface with the light of the shape seen from it, and draws hard shadows cast from the
    center of the shape. It ignores the spread and the barn doors.

    Parameters
    ----------
    intensity : float | Lumen | Nit | EV100, optional
        The intensity of the light, a float being its luminous flux in lumen. A flux leaves one side of a flat shape,
        and the whole surface of a sphere or a tube. Defaults to Lumen(1.0).
    shape : Rectangle | Disc | Sphere | Tube, optional
        The emitting surface, with its dimensions. Defaults to a 1 m square.
    spread : Spread | None, optional
        A cone the light emits within. None for the full hemisphere of a flat shape. Barn doors and a spread exclude
        each other. The rasterizer ignores it. Defaults to None.
    pos : tuple of float, shape (3,), optional
        The position of the center of the light, in the frame of each environment. Defaults to (0, 0, 0).
    quat : tuple of float, shape (4,), optional
        The orientation of the light, as a quaternion (w, x, y, z). A flat light emits along the -z axis of the light
        frame. Defaults to identity, a light emitting down.
    range : float | None, optional
        The distance at which the light fades out to zero (see PointLight). Defaults to None.
    texture : str | None, optional
        The path of an image modulating the light across its surface. The rasterizer refuses it. Defaults to None.
    color : tuple of float, shape (3,) | Kelvin, optional
        The color of the light, each channel in [0, 1], or a temperature. Defaults to white.
    """

    type: Literal["area"] = "area"
    intensity: AreaIntensityType = Lumen(1.0)
    shape: AreaShapeType = Rectangle()
    spread: Spread | None = None

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if self.spread is not None and isinstance(self.shape, Rectangle) and self.shape.barn_doors is not None:
            gs.raise_exception("An area light takes barn doors or a spread, not both.")

    def emission(self, intensity: LightIntensity) -> float:
        # A flux in lumen leaves the emitting surface as a lambertian emitter, which gives out pi times its luminance
        if isinstance(intensity, Lumen):
            return intensity.value / (np.pi * self.shape.area)
        return super().emission(intensity)


DEFAULT_LIGHT = DirectionalLight(dir=(-1.0, -1.0, -1.0), intensity=5.0)
"""The light of a scene declaring none (see ``scene.add_light``)."""


class ThinLens(Options):
    """
    The lens of a thin-lens camera, which blurs what lies away from its focus distance (depth of field).

    Parameters
    ----------
    aperture : float, optional
        The f-number of the lens: its focal length over the diameter of its opening. A smaller f-number widens the
        opening and blurs more what lies away from the focus distance. Defaults to 2.8.
    focal_len : float, optional
        The focal length of the lens in meters. At the same f-number, a longer focal length widens the opening and blurs
        more what lies away from the focus distance, while the field of view of the camera alone sets what it sees.
        Defaults to 0.05.
    focus_dist : float | None, optional
        The distance in meters at which the camera is in focus, that from its position to the point it looks at if None.
        Defaults to None.
    """

    aperture: PositiveFloat = 2.8
    focal_len: PositiveFloat = 0.05
    focus_dist: PositiveFloat | None = None


class FisheyeLens(Options):
    """
    The calibrated lens of a fisheye camera, following the Kannala-Brandt model of the fisheye module of OpenCV.

    A ray making an angle theta with the line of sight reaches the image at the distance
    theta * (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8) from the principal point, in units of the focal
    lengths. The model holds beyond a right angle, so that a camera may see more than the half space in front of it.
    The calibration of a camera with OpenCV gives both parameters, for the resolution it was calibrated at.

    Parameters
    ----------
    intrinsics : array_like, shape (3, 3)
        The camera matrix: the focal lengths fx and fy on its diagonal and the principal point (cx, cy) in its last
        column, in pixels from the top-left corner of the image, the rows going down.
    distortion : array_like, shape (4,), optional
        The distortion coefficients (k1, k2, k3, k4). Defaults to zeros, an equidistant projection.
    """

    intrinsics: Matrix3x3Type
    distortion: Vec4FType = (0.0, 0.0, 0.0, 0.0)

    @classmethod
    def equidistant(cls, res, fov) -> "FisheyeLens":
        """Return the lens of an equidistant fisheye, the circle inscribed in its image spanning its field of view.

        Parameters
        ----------
        res : tuple of int, shape (2,)
            The resolution of the camera, as (width, height).
        fov : float
            The angle that the circle inscribed in the image spans, in degrees, in (0, 360].
        """
        if not 0.0 < fov <= 360.0:
            gs.raise_exception(f"The field of view of an equidistant fisheye must lie in (0, 360] degrees, got {fov}.")
        f = 0.5 * min(res) / np.deg2rad(0.5 * fov)
        return cls(intrinsics=((f, 0.0, 0.5 * res[0]), (0.0, f, 0.5 * res[1]), (0.0, 0.0, 1.0)))

    @model_validator(mode="after")
    def _validate_intrinsics(self):
        (fx, skew, _), (zero_10, fy, _), last_row = self.intrinsics
        if fx <= 0.0 or fy <= 0.0:
            gs.raise_exception(f"The focal lengths of a fisheye lens must be positive, got fx={fx} and fy={fy}.")
        if not np.allclose((skew, zero_10, *last_row), (0.0, 0.0, 0.0, 0.0, 1.0), atol=gs.EPS):
            gs.raise_exception(
                "The camera matrix of a fisheye lens holds the focal lengths on its diagonal, the principal point in "
                f"its last column, and (0, 0, 1) in its last row, got {self.intrinsics}."
            )
        return self


class EntityVisOptions(Options):
    """
    How the debug view of the scene draws an entity (see ``VisOptions.debug``), set as the ``vis`` of its entity spec.

    Parameters
    ----------
    debug : bool | None, optional
        Whether the interactive viewer and the debug cameras show the entity in its debug representation, whatever
        ``VisOptions.debug`` asks for the other entities, or as it looks if False. None follows ``VisOptions.debug``.
        Set it to inspect a few entities while the rest of the scene keeps its looks. Defaults to None.
    debug_vis_mode : str | None, optional
        The debug representation of the entity, showing what the simulation sees: 'collision' (the collision geoms of a
        rigid entity) or 'sdf' (the surface of the signed distance field of its collision geoms, valid when the physics
        of the scene loads these fields), 'particle' (the particles of an entity of the MPM, SPH or PBD solver), 'tet'
        (the surface of the tetrahedra of an FEM entity). None takes the first of these the kind of entity accepts.
        Defaults to None.
    """

    debug: StrictBool | None = None
    debug_vis_mode: Literal["collision", "particle", "sdf", "tet"] | None = None


class VisOptions(Options):
    """
    This configures visualization-related properties that are independent of the viewer or camera.

    Parameters
    ----------
    debug : bool
        Whether the interactive viewer and the debug cameras (see the ``debug`` argument of ``scene.add_camera``) show
        the scene as the simulation sees it rather than as it looks, which the "Debug View" control of the interactive
        viewer toggles for both. Each entity then takes its debug representation (see ``EntityVisOptions``): the
        collision geometry of a rigid entity, the particles of a particle-based one, the tetrahedra of an FEM one. A
        scene whose other cameras show it as it looks holds both representations, at the cost of the memory and the draw
        calls of both. Defaults to False.
    show_world_frame : bool
        Whether to draw the world frame, a marker that the interactive viewer and the debug cameras draw. Default to
        False.
    world_frame_size : float
        The length (in meters) of the world frame's axes.
    show_link_frame : bool
        Deprecated: use ``RigidOptions(vis=RigidVisOptions(link_frames=True))``. Whether to draw the frame of each
        link.
    link_frame_size : float
        Deprecated: use ``RigidOptions(vis=RigidVisOptions(link_frame_size=...))``. The length (in meters) of the axes
        of the link frames.
    show_cameras : bool
        Whether to render the cameras added to the scene, together with their frustums. Default to False.
    shadow : bool
        Whether to render shadows. Each light casting shadows costs a render of the scene from it, and the rasterizer
        draws the shadows of the first 4 lights that the scene declares. Defaults to True.
    plane_reflection : bool
        Whether a plane mirrors the scene in the rasterizer, as much as the reflectance of its surface gives and blurred
        by its roughness. It costs one more render of the scene per frame of each camera. Defaults to False.
    split_envs : bool
        Whether the cameras render each environment in its own world, split from the others, or all the environments
        as if they shared one scene, laid out side by side as the interactive viewer shows them. Split, a camera returns
        one image per rendered environment, stacked along a leading dimension, each drawn from the same viewpoint and
        lit by the lights of its environment, at the cost of one render per environment. Merged, a camera returns one
        image of the whole grid from a viewpoint bound to one environment, which is cheaper and shows the environments
        next to each other, each lit by its own lights, with the shadows of point, spot and area lights in the first
        rendered environment alone. This is only an option for Rasterizer, and applies to the scene cameras, those
        showing the debug representation included. Camera sensors and BatchRender always render the environments split.
        Defaults to False.
    background_color : tuple of float, shape (3,)
        The color of the scene background.
    ambient_light : tuple of float, shape (3,)
        The color of the scene's ambient light.
    exposure : float
        The exposure of the rasterizer, in stops within [-64, 64]: each stop doubles the light that the lights of the
        scene give, the ambient light and the emissive surfaces keeping theirs. Lights of physical intensities, such as
        a sun of 100000 lux, saturate the surfaces they light at exposure 0 and need a negative exposure. Defaults to 0.
    visualize_mpm_boundary : bool
        Deprecated: use ``MPMOptions(vis=MPMVisOptions(boundary=True))``. Whether to draw the boundary of
        the MPM solver.
    visualize_sph_boundary : bool
        Deprecated: use ``SPHOptions(vis=ParticleVisOptions(boundary=True))``. Whether to draw the boundary of
        the SPH solver.
    visualize_pbd_boundary : bool
        Deprecated: use ``PBDOptions(vis=PBDVisOptions(boundary=True))``. Whether to draw the boundary of
        the PBD solver.
    segmentation_level : str
        The segmentation level used for segmentation mask rendering. Should be one of ['entity', 'link', 'geom'].
        Defaults to 'link'.
    render_particle_as : str
        How particles in the scene should be rendered. Should be one of ['sphere', 'tet']. Defaults to 'sphere'.
    particle_size_scale : float
        Scale applied to actual particle size for rendering. Defaults to 1.0.
    contact_force_scale : float
        Deprecated: use ``RigidOptions(vis=RigidVisOptions(contact_force_scale=...))``. The length of the arrow of a
        contact force per newton, in meters.
    n_support_neighbors : int
        Deprecated: use ``n_support_neighbors`` of ``MPMVisOptions`` or ``PBDVisOptions``, the ``vis`` options of the
        MPM and PBD solvers.
    rendered_envs_idx : list, optional
        Indices of the environments that will be rendered. If not provided, all the environments will be considered.
        Defaults to None.
    n_rendered_envs : int, optional
        This option is deprecated. Please use `rendered_envs_idx` instead.
    """

    debug: StrictBool = False
    show_world_frame: StrictBool = False
    world_frame_size: float = 1.0
    show_link_frame: StrictBool | None = None
    link_frame_size: PositiveFloat | None = None
    show_cameras: StrictBool = False
    shadow: StrictBool = True
    plane_reflection: StrictBool = False
    split_envs: StrictBool = False
    background_color: UnitIntervalVec3Type = (0.04, 0.08, 0.12)
    ambient_light: UnitIntervalVec3Type = (0.1, 0.1, 0.1)
    exposure: Annotated[ValidFloat, Field(ge=-64.0, le=64.0)] = 0.0
    visualize_mpm_boundary: StrictBool | None = None
    visualize_sph_boundary: StrictBool | None = None
    visualize_pbd_boundary: StrictBool | None = None
    segmentation_level: Literal["entity", "link", "geom"] = "link"
    render_particle_as: Literal["sphere", "tet"] = "sphere"
    particle_size_scale: PositiveFloat = 1.0
    contact_force_scale: PositiveFloat | None = None
    n_support_neighbors: PositiveInt | None = None
    rendered_envs_idx: IArrayType | None = None
    lights: LightArray | None = None

    @model_validator(mode="before")
    @classmethod
    def _handle_deprecated_n_rendered_envs(cls, data: dict) -> dict:
        n_rendered_envs = data.pop("n_rendered_envs", None)
        if n_rendered_envs is not None:
            gs.logger.warning(
                "Viewer option 'n_rendered_envs' is deprecated and will be removed in a future release. "
                "Please use 'rendered_envs_idx' instead."
            )
            if data.get("rendered_envs_idx") is not None:
                raise ValueError("Cannot specify both 'n_rendered_envs' and 'rendered_envs_idx'.")
            data["rendered_envs_idx"] = tuple(range(n_rendered_envs))
        if data.get("lights") is not None:
            gs.logger.warning(
                "Visualization option 'lights' is deprecated. Add each light with 'scene.add_light(light)'."
            )
        env_separate_rigid = data.pop("env_separate_rigid", None)
        if env_separate_rigid is not None:
            gs.logger.warning(
                "Viewer option 'env_separate_rigid' is deprecated and will be removed in a future release. "
                "Please use 'split_envs' instead."
            )
            if data.get("split_envs") is not None:
                raise ValueError("Cannot specify both 'env_separate_rigid' and 'split_envs'.")
            data["split_envs"] = env_separate_rigid
        for name, replacement in (
            ("show_link_frame", "'RigidOptions(vis=RigidVisOptions(link_frames={}))'"),
            ("link_frame_size", "'RigidOptions(vis=RigidVisOptions(link_frame_size={}))'"),
            ("contact_force_scale", "'RigidOptions(vis=RigidVisOptions(contact_force_scale={}))'"),
            ("visualize_mpm_boundary", "'MPMOptions(vis=MPMVisOptions(boundary={}))'"),
            ("visualize_sph_boundary", "'SPHOptions(vis=ParticleVisOptions(boundary={}))'"),
            ("visualize_pbd_boundary", "'PBDOptions(vis=PBDVisOptions(boundary={}))'"),
            (
                "n_support_neighbors",
                "'MPMOptions(vis=MPMVisOptions(n_support_neighbors={0}))' or "
                "'PBDOptions(vis=PBDVisOptions(n_support_neighbors={0}))'",
            ),
        ):
            value = data.get(name)
            if value is not None:
                gs.logger.warning(
                    f"Visualization option '{name}' is deprecated. Use {replacement.format(value)} instead."
                )
        return data
