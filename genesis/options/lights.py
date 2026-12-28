"""The lights of a scene, their units of intensity and the shapes of area lights (see ``scene.add_light``)."""

from typing import Annotated, Any, ClassVar

import numpy as np

from pydantic import Field, StrictBool

import genesis as gs
from genesis.typing import (
    NonNegativeFloat,
    PositiveFloat,
    PositiveVec2FType,
    PositiveVec3FType,
    UnitIntervalVec3Type,
    UnitVec3FType,
    UnitVec4FType,
    ValidFloat,
    Vec3FType,
)

from .options import Options

XYZ_TO_RGB = np.array(
    (
        (3.2404542, -1.5371385, -0.4985314),
        (-0.9692660, 1.8760108, 0.0415560),
        (0.0556434, -0.2040259, 1.0572252),
    )
)
"""The matrix turning CIE XYZ tristimulus values into linear sRGB.

It is the inverse of the matrix that the chromaticities of the sRGB primaries (IEC 61966-2-1) give under the D65 white
point, whose tristimulus values are (0.95047, 1.0, 1.08883).
"""

FLOAT32_MAX = float(np.finfo(np.float32).max)
"""The largest value of the pose and of the dimmer of a light, which the renderers store in single precision."""


# ============================== Units and color temperature ==============================


class _LightUnit(Options):
    value: ValidFloat

    def __init__(self, value: ValidFloat, **data: Any) -> None:
        super().__init__(value=value, **data)


class Lux(_LightUnit):
    """The illuminance that a light gives a surface facing it, in lumen per square meter."""

    value: NonNegativeFloat


class Lumen(_LightUnit):
    """The luminous flux of a light, the total light it emits."""

    value: NonNegativeFloat


class Candela(_LightUnit):
    """The luminous intensity of a light, in lumen per steradian, the light it emits along one direction."""

    value: NonNegativeFloat


class Nit(_LightUnit):
    """The luminance of the surface of a light, in candela per square meter."""

    value: NonNegativeFloat


class EV100(_LightUnit):
    """
    The exposure value at ISO 100, a base-2 logarithmic scale of brightness, which may be negative.

    It reads as 2.5 * 2**EV100 lux for a directional light, 2**(EV100 - 3) candela for a point or a spot light, and
    2**(EV100 - 3) nit for an area light.
    """


class Kelvin(_LightUnit):
    """The color of the light of a black body at a temperature, like 2700 K for a warm bulb or 6500 K for daylight."""

    value: Annotated[ValidFloat, Field(ge=1667.0, le=25000.0)]

    @property
    def rgb(self) -> tuple[float, float, float]:
        """
        The color in linear sRGB, scaled so that its largest channel is 1.

        A channel outside the sRGB gamut, the blue at the lowest temperatures, is clipped to 0. The chromaticity (x, y)
        of the black body comes from two cubic polynomials, x from 1000 / T and y from x. Their coefficients are those
        of Kim et al., "Color temperature conversion system and method using the same", US patent 7024034 (2006).
        """
        if self.value <= 4000.0:
            x_coeffs = (-0.2661239, -0.2343580, 0.8776956, 0.179910)
        else:
            x_coeffs = (-3.0258469, 2.1070379, 0.2226347, 0.240390)
        if self.value <= 2222.0:
            y_coeffs = (-1.1063814, -1.34811020, 2.18555832, -0.20219683)
        elif self.value <= 4000.0:
            y_coeffs = (-0.9549476, -1.37418593, 2.09137015, -0.16748867)
        else:
            y_coeffs = (3.0817580, -5.87338670, 3.75112997, -0.37001483)
        x = np.polyval(x_coeffs, 1000.0 / self.value)
        y = np.polyval(y_coeffs, x)

        rgb = np.clip(XYZ_TO_RGB @ (x / y, 1.0, (1.0 - x - y) / y), 0.0, None)
        return tuple((rgb / rgb.max()).tolist())


# ============================== Lights ==============================


class LightOptions(Options):
    """
    The options every kind of light shares (see DirectionalLight, PointLight, SpotLight and AreaLight).

    A float intensity is read in the unit a kind of light takes by default: lux for a directional light, candela for a
    point or a spot light, and nit for an area light.
    """

    default_unit: ClassVar[type[_LightUnit]] = Candela
    """The unit of a float intensity of this kind of light."""

    intensity: NonNegativeFloat | _LightUnit = 1.0
    color: UnitIntervalVec3Type | Kelvin = (1.0, 1.0, 1.0)
    dimmer: NonNegativeFloat = 1.0
    enable_shadows: StrictBool = True

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if isinstance(self.intensity, float):
            self.intensity = self.default_unit(self.intensity)
        if self.dimmer > FLOAT32_MAX:
            gs.raise_exception(f"The dimmer of a light must be finite in single precision, got {self.dimmer}.")

    @property
    def rgb(self) -> tuple[float, float, float]:
        """The color of the light in linear RGB, the color of a temperature for a ``Kelvin`` color."""
        return self.color.rgb if isinstance(self.color, Kelvin) else self.color

    @property
    def emission(self) -> float:
        """
        The intensity in the default unit of this kind of light, before the dimmer scales it.

        The unit is lux for a directional light, candela for a point or a spot light, and nit for an area light.
        """
        if isinstance(self.intensity, EV100):
            return np.exp2(self.intensity.value - 3.0)
        return self.intensity.value


class DirectionalLight(LightOptions):
    """
    Light coming from infinitely far away along one direction, like the sun.

    Parameters
    ----------
    intensity : float | Lux | Nit | EV100, optional
        The intensity of the light: its illuminance on a surface facing it, a float being in lux, or the luminance of
        the disc of the source in the sky, which takes a positive 'angular_diameter'. Defaults to 1 lux.
    dir : tuple of float, shape (3,), optional
        The direction the light travels in. Defaults to (0, 0, -1).
    angular_diameter : float, optional
        The angle in degrees that the source spans in the sky, in [0, 180], which softens the edges of shadows and sets
        the illuminance of a luminance in nit. The rasterizer draws sharp shadows whatever its value. Defaults to 0.
    color : tuple of float, shape (3,) | Kelvin, optional
        The color of the light, each channel in [0, 1], or a temperature. Defaults to white.
    dimmer : float, optional
        The factor scaling the intensity, 0 to turn the light off. Defaults to 1.
    enable_shadows : bool, optional
        Whether the light casts shadows. For each rendered environment, a light casting shadows costs one more render
        of the scene, three for a spot light whose 'outer_angle' exceeds 60 degrees, or six for a point or an area
        light, and as many of its transparent surfaces. The rasterizer draws the shadows of the first 4 such lights.
        Defaults to True.
    """

    default_unit: ClassVar[type[_LightUnit]] = Lux

    intensity: NonNegativeFloat | Lux | Nit | EV100 = 1.0
    dir: UnitVec3FType = (0.0, 0.0, -1.0)
    angular_diameter: Annotated[NonNegativeFloat, Field(le=180.0)] = 0.0

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        # The luminance of a source spanning no angle in the sky gives no illuminance
        if isinstance(self.intensity, Nit) and self.angular_diameter <= 0.0:
            gs.raise_exception("A directional light given in nit needs a positive 'angular_diameter'.")

    @property
    def emission(self) -> float:
        if isinstance(self.intensity, EV100):
            # An incident light meter at ISO 100 with the calibration constant 250 reads 2**EV100 * 250 / 100 lux
            return 2.5 * np.exp2(self.intensity.value)
        if isinstance(self.intensity, Nit):
            # A disc of uniform luminance L and angular radius a gives pi * L * sin(a)**2
            return np.pi * self.intensity.value * np.sin(np.deg2rad(0.5 * self.angular_diameter)) ** 2
        return self.intensity.value


class PositionedLight(LightOptions):
    """The options every light standing at a position shares (see PointLight, SpotLight and AreaLight)."""

    pos: Vec3FType = (0.0, 0.0, 0.0)
    quat: UnitVec4FType = (1.0, 0.0, 0.0, 0.0)
    range: PositiveFloat | None = None
    texture: str | None = None

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if max(map(abs, self.pos)) > FLOAT32_MAX:
            gs.raise_exception(f"The position of a light must be finite in single precision, got {self.pos}.")


class PointLight(PositionedLight):
    """
    Light shining in every direction from one point, like a bulb.

    The rasterizer spreads the texels of its shadows over all these directions, so an object loses its shadow at a
    distance of a few hundred times its size. A spot light whose cone fits the scene keeps the shadows sharp from afar.

    Parameters
    ----------
    intensity : float | Candela | Lumen | EV100, optional
        The intensity of the light, a float being in candela. A flux in lumen spreads over the full sphere.
        Defaults to 1 candela.
    pos : tuple of float, shape (3,), optional
        The position of the light, in the frame of each environment. Defaults to (0, 0, 0).
    quat : tuple of float, shape (4,), optional
        The orientation of the light, as a quaternion (w, x, y, z), which orients its texture. Defaults to identity.
    range : float | None, optional
        The distance at which the light fades out to zero, which bounds the surfaces it lights. The light falls off
        faster than the physical inverse square, by the factor 1 - distance / range. None for a light that reaches
        every distance. Defaults to None.
    texture : str | None, optional
        The path of a cubemap image modulating the light by direction, as a lamp shade does. The rasterizer refuses it.
        Defaults to None.
    color : tuple of float, shape (3,) | Kelvin, optional
        The color of the light, each channel in [0, 1], or a temperature. Defaults to white.
    dimmer : float, optional
        The factor scaling the intensity, 0 to turn the light off. Defaults to 1.
    enable_shadows : bool, optional
        Whether the light casts shadows (see DirectionalLight). Defaults to True.
    """

    intensity: NonNegativeFloat | Candela | Lumen | EV100 = 1.0

    @property
    def emission(self) -> float:
        if isinstance(self.intensity, Lumen):
            return self.intensity.value / (4.0 * np.pi)
        return super().emission


class SpotLight(PositionedLight):
    """
    Light shining within a cone from one point, like a torch or a stage spot.

    Parameters
    ----------
    intensity : float | Candela | Lumen | EV100, optional
        The intensity of the light on its axis, a float being in candela. A flux in lumen spreads over the cone, the
        inner cone plus a third of the band where the light fades out, so that narrowing the cone concentrates it.
        Defaults to 1 candela.
    inner_angle : float, optional
        The angle in degrees between the axis and the edge of the cone of full brightness, in [0, outer_angle).
        Defaults to 0.
    outer_angle : float, optional
        The angle in degrees between the axis and the edge of the cone, at which the light fades out to zero, in
        (0, 90). Defaults to 45.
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
    dimmer : float, optional
        The factor scaling the intensity, 0 to turn the light off. Defaults to 1.
    enable_shadows : bool, optional
        Whether the light casts shadows (see DirectionalLight). Defaults to True.
    """

    intensity: NonNegativeFloat | Candela | Lumen | EV100 = 1.0
    inner_angle: Annotated[ValidFloat, Field(ge=0.0, lt=90.0)] = 0.0
    outer_angle: Annotated[ValidFloat, Field(gt=0.0, lt=90.0)] = 45.0

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if self.inner_angle >= self.outer_angle:
            gs.raise_exception(
                f"The 'inner_angle' of a spot light must be smaller than its 'outer_angle', got {self.inner_angle} and "
                f"{self.outer_angle}."
            )

    @property
    def emission(self) -> float:
        if isinstance(self.intensity, Lumen):
            # The falloff squares a ramp linear in the cosine, which averages 1/3 over the band of the falloff
            half_angles = np.deg2rad((self.inner_angle, self.outer_angle))
            inner_solid_angle, outer_solid_angle = 4.0 * np.pi * np.sin(0.5 * half_angles) ** 2
            return self.intensity.value / ((2.0 * inner_solid_angle + outer_solid_angle) / 3.0)
        return super().emission


# ============================== Area shapes ==============================


class AreaShape(Options):
    """The emitting surface of an area light, in the frame of the light (see Rectangle, Disc, Sphere and Tube)."""

    @property
    def dimensions(self) -> tuple[float, float, float]:
        """
        The dimensions of the shape along the x, y and z axes of the light frame, in meters.

        They are the full width and height of a rectangle, the radii of a disc or a sphere, and the full length of a
        tube followed by its radii. A flat shape has no extent along z.
        """
        raise NotImplementedError

    @property
    def area(self) -> float:
        """The area of the emitting surface, in square meters."""
        raise NotImplementedError


class Rectangle(AreaShape):
    """
    A flat rectangular emitting surface in the xy plane of the light frame, like a panel or a window.

    Parameters
    ----------
    width : float, optional
        The size along x, in meters. Defaults to 1.
    height : float, optional
        The size along y, in meters. Defaults to 1.
    """

    width: PositiveFloat = 1.0
    height: PositiveFloat = 1.0

    @property
    def dimensions(self) -> tuple[float, float, float]:
        return (self.width, self.height, 0.0)

    @property
    def area(self) -> float:
        return self.width * self.height


class Disc(AreaShape):
    """
    A flat elliptic emitting surface in the xy plane of the light frame, like a round ceiling lamp.

    Parameters
    ----------
    radii : float | tuple of float, shape (2,), optional
        The radius in meters, or its values along x and y for an ellipse. Defaults to 1.
    """

    radii: PositiveFloat | PositiveVec2FType = 1.0

    @property
    def dimensions(self) -> tuple[float, float, float]:
        return (*np.broadcast_to(self.radii, 2).tolist(), 0.0)

    @property
    def area(self) -> float:
        return np.pi * np.prod(np.broadcast_to(self.radii, 2))


class Sphere(AreaShape):
    """
    An ellipsoidal emitting surface, like a bare bulb.

    Parameters
    ----------
    radii : float | tuple of float, shape (3,), optional
        The radius in meters, or its values along x, y and z for an ellipsoid. Defaults to 1.
    """

    radii: PositiveFloat | PositiveVec3FType = 1.0

    @property
    def dimensions(self) -> tuple[float, float, float]:
        return tuple(np.broadcast_to(self.radii, 3).tolist())

    @property
    def area(self) -> float:
        """
        The area of the emitting surface, in square meters.

        The area of an ellipsoid follows the approximation of Knud Thomsen, exact for a sphere, within 1.1% otherwise.
        """
        a_p, b_p, c_p = np.broadcast_to(self.radii, 3) ** 1.6075
        return 4.0 * np.pi * ((a_p * b_p + a_p * c_p + b_p * c_p) / 3.0) ** (1.0 / 1.6075)


class Tube(AreaShape):
    """
    A cylindrical emitting surface along the x axis of the light frame, like a fluorescent tube.

    Parameters
    ----------
    length : float, optional
        The length along x, in meters. Defaults to 1.
    radii : float | tuple of float, shape (2,), optional
        The radius in meters, or its values along y and z for an elliptic section. Defaults to 1.
    """

    length: PositiveFloat = 1.0
    radii: PositiveFloat | PositiveVec2FType = 1.0

    @property
    def dimensions(self) -> tuple[float, float, float]:
        return (self.length, *np.broadcast_to(self.radii, 2).tolist())

    @property
    def area(self) -> float:
        """
        The area of the emitting surface, the side of the cylinder without its ends, in square meters.

        The perimeter of an elliptic section follows the approximation of Ramanujan, exact for a circle.
        """
        a, b = np.broadcast_to(self.radii, 2)
        return self.length * np.pi * (3.0 * (a + b) - np.sqrt((3.0 * a + b) * (a + 3.0 * b)))


# ============================== Beam controls ==============================


class BeamControl(Options):
    """A control shaping the beam of an area light (see BarnDoors and Spread)."""


class BarnDoors(BeamControl):
    """
    Flaps around a rectangular area light, which cut its beam off at their edges.

    Parameters
    ----------
    angle : float, optional
        The angle in degrees between each flap and the axis of the light, 0 for flaps parallel to it, in [0, 90].
        Defaults to 90.
    length : float, optional
        The length of each flap, in meters. Defaults to 0.
    """

    angle: Annotated[ValidFloat, Field(ge=0.0, le=90.0)] = 90.0
    length: NonNegativeFloat = 0.0


class Spread(BeamControl):
    """
    A beam that an area light emits within a cone around its axis, like a softbox with a grid.

    Parameters
    ----------
    angle : float, optional
        The full angle of the cone in degrees, 180 for the hemisphere a bare area light emits in, in (0, 180].
        Defaults to 180.
    """

    angle: Annotated[ValidFloat, Field(gt=0.0, le=180.0)] = 180.0


class AreaLight(PositionedLight):
    """
    Light emitted by a surface, like a panel, a window or a tube, whose shadows soften with its size.

    The rasterizer approximates the light of the shape, exactly on the axis of a disc and too bright close to a sphere,
    and gives its shadows a grain where they soften. The shadows only account for the sides of the objects that the
    center of the light sees, so a wide light leaves the foot of an object and the shadow of a small one too bright. The
    rasterizer ignores the beam and draws no emitter.

    Parameters
    ----------
    intensity : float | Nit | Lumen | EV100, optional
        The intensity of the light, a float being the luminance of its surface in nit. A flux in lumen leaves one side
        of a flat shape, and the whole surface of a sphere or a tube. Defaults to 1 nit.
    shape : Rectangle | Disc | Sphere | Tube, optional
        The emitting surface, with its dimensions. Defaults to a 1 m square.
    beam : BarnDoors | Spread | None, optional
        A control shaping the beam, None for the full hemisphere of a flat shape. Barn doors fit a rectangle alone.
        The rasterizer ignores it. Defaults to None.
    is_surface_visible : bool, optional
        Whether cameras see the emitting surface. The rasterizer draws no emitter whatever its value. Defaults to True.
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
    dimmer : float, optional
        The factor scaling the intensity, 0 to turn the light off. Defaults to 1.
    enable_shadows : bool, optional
        Whether the light casts shadows (see PointLight). Defaults to True.
    """

    default_unit: ClassVar[type[_LightUnit]] = Nit

    intensity: NonNegativeFloat | Nit | Lumen | EV100 = 1.0
    shape: Rectangle | Disc | Sphere | Tube = Field(default_factory=Rectangle)
    beam: BarnDoors | Spread | None = None
    is_surface_visible: StrictBool = True

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if isinstance(self.beam, BarnDoors) and not isinstance(self.shape, Rectangle):
            gs.raise_exception("Barn doors fit a rectangular area light alone.")

    @property
    def emission(self) -> float:
        # A flux in lumen leaves the emitting surface as a lambertian emitter, which gives out pi times its luminance
        if isinstance(self.intensity, Lumen):
            return self.intensity.value / (np.pi * self.shape.area)
        return super().emission


DEFAULT_LIGHT = DirectionalLight(intensity=5.0, dir=(-1.0, -1.0, -1.0))
"""The light of a scene declaring none (see ``scene.add_light``)."""
