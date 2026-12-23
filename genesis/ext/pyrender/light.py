"""The lights of the rasterizer: those of the KHR_lights_punctual extension of glTF 2.0, and area lights."""

from abc import ABC, abstractmethod

from OpenGL.GL import GL_CLAMP_TO_BORDER, GL_FLOAT, GL_HALF_FLOAT, GL_LINEAR, GL_NEAREST, GL_UNSIGNED_SHORT

from .constants import (
    DIRECTIONAL_SHADOW_TEX_SZ,
    POINT_SHADOW_TEX_SZ,
    POINT_TRANSMITTANCE_TEX_SZ,
    SPOT_SHADOW_TEX_SZ,
    TRANSMITTANCE_TEX_SZ,
    LightType,
    RenderFlags,
    TexChannels,
)
from .sampler import Sampler
from .texture import CubeMapTexture, Texture


class Light(ABC):
    """A light, which shines along the -z axis of its own frame when it has a direction.

    A light stands at a pose of its own in each environment, and the pose of its node is ignored. A change of its color,
    intensity or poses takes effect with 'Scene.bump_lights_revision'.

    Parameters
    ----------
    color : (n_envs, 3) float
        The RGB color of the light in linear space in each rendered environment.
    intensity : (n_envs,) float
        The brightness of the light in each rendered environment: in lux for a directional light, in candela for a
        point or a spot light, and in nit for an area light.
    poses : (n_envs, 4, 4) float
        The homogeneous transform from the frame of the light to that of each rendered environment.
    """

    light_type: int
    """The kind of the light (see LightType)."""
    shadow_flag: int
    """The render flag asking for the shadows of this kind of light (see RenderFlags)."""

    def __init__(self, color, intensity, poses):
        self.color = color
        self.intensity = intensity
        self.poses = poses
        # Whether the light may take one of the shadow slots (see 'lights_shadow_slot' in 'JITRenderer.set_light')
        self.enable_shadows = True
        self._shadow_texture = None
        self._transmittance_texture = None
        # (scene revision, environment index, kind of view, is_grid) the shadow texture holds a map for, None until one
        # is rendered. See Scene.revision and ViewFlags.
        self.shadow_map_revision = None

    @property
    def shadow_texture(self):
        """Texture or CubeMapTexture : The shadow map of the light, None until 'generate_shadow_texture'."""
        return self._shadow_texture

    @shadow_texture.setter
    def shadow_texture(self, value):
        if self._shadow_texture is not None and self._shadow_texture._in_context():
            self._shadow_texture.delete()
        self._shadow_texture = value

    @property
    def transmittance_texture(self):
        """Texture or CubeMapTexture : The share of each color of the light that transparent surfaces let through, and
        the depth of the nearest of them, None until 'generate_shadow_texture'."""
        return self._transmittance_texture

    @transmittance_texture.setter
    def transmittance_texture(self, value):
        if self._transmittance_texture is not None and self._transmittance_texture._in_context():
            self._transmittance_texture.delete()
        self._transmittance_texture = value

    @abstractmethod
    def generate_shadow_texture(self):
        """Create the shadow map and the transmittance map of the light, which the renderer then uploads."""


def _make_transmittance_texture(data_format):
    # The tint of the light varies slowly across a transparent surface, which a coarser map holds. Beyond the map, its
    # white border lets the light through untinted. Its alpha holds the depth of the nearest transparent surface, as the
    # shadow map does (see the shadow texture of each light for the precision it needs).
    return Texture(
        width=TRANSMITTANCE_TEX_SZ,
        height=TRANSMITTANCE_TEX_SZ,
        source_channels=TexChannels.RGBA,
        data_format=data_format,
        sampler=Sampler(
            mag_filter=GL_LINEAR, min_filter=GL_LINEAR, wrap_s=GL_CLAMP_TO_BORDER, wrap_t=GL_CLAMP_TO_BORDER
        ),
    )


class DirectionalLight(Light):
    """A light infinitely far away, whose rays are parallel and keep their intensity whatever the distance.

    Parameters
    ----------
    color : (n_envs, 3) float
        The RGB color of the light in linear space in each rendered environment.
    intensity : (n_envs,) float
        The illuminance of the light, in lux.
    poses : (n_envs, 4, 4) float
        The homogeneous transform from the frame of the light to that of each rendered environment.
    """

    light_type = LightType.DIRECTIONAL
    shadow_flag = RenderFlags.SHADOWS_DIRECTIONAL

    def generate_shadow_texture(self):
        self.shadow_texture = Texture(
            width=DIRECTIONAL_SHADOW_TEX_SZ,
            height=DIRECTIONAL_SHADOW_TEX_SZ,
            source_channels=TexChannels.DEPTH,
            data_format=GL_UNSIGNED_SHORT,
        )
        self.transmittance_texture = _make_transmittance_texture(GL_HALF_FLOAT)


class PointLight(Light):
    """A light shining in every direction from its position, whose intensity decays as the inverse square distance.

    Parameters
    ----------
    color : (n_envs, 3) float
        The RGB color of the light in linear space in each rendered environment.
    intensity : (n_envs,) float
        The luminous intensity of the light, in candela.
    poses : (n_envs, 4, 4) float
        The homogeneous transform from the frame of the light to that of each rendered environment.
    range : float | None, optional
        The distance at which the light fades out to zero, None for a light reaching every distance. Defaults to None.
    """

    light_type = LightType.POINT
    shadow_flag = RenderFlags.SHADOWS_POINT

    def __init__(self, color, intensity, poses, range=None):
        super().__init__(color, intensity, poses)
        self.range = range

    def generate_shadow_texture(self):
        # The depth cube map is compared texel by texel, while the tint of the light, which varies slowly across a
        # transparent surface, is read filtered from a coarser map
        self.shadow_texture = CubeMapTexture(
            POINT_SHADOW_TEX_SZ, TexChannels.DEPTH, GL_FLOAT, Sampler(mag_filter=GL_NEAREST, min_filter=GL_NEAREST)
        )
        self.transmittance_texture = CubeMapTexture(
            POINT_TRANSMITTANCE_TEX_SZ,
            TexChannels.RGBA,
            GL_HALF_FLOAT,
            Sampler(mag_filter=GL_LINEAR, min_filter=GL_LINEAR),
        )


class SpotLight(Light):
    """A light shining in a cone from its position, whose intensity decays as the inverse square distance.

    The intensity is full within the inner cone and fades out to zero at the edge of the outer cone.

    Parameters
    ----------
    color : (n_envs, 3) float
        The RGB color of the light in linear space in each rendered environment.
    intensity : (n_envs,) float
        The luminous intensity of the light on the axis of its cone, in candela.
    poses : (n_envs, 4, 4) float
        The homogeneous transform from the frame of the light to that of each rendered environment.
    inner_cone_angle : float
        The angle between the axis and the edge of the cone of full intensity, in radians.
    outer_cone_angle : float
        The angle between the axis of the cone and its edge, in radians, up to 'SPOT_SHADOW_MAX_ANGLE' in constants.py.
    range : float | None, optional
        The distance at which the light fades out to zero, None for a light reaching every distance. Defaults to None.
    """

    light_type = LightType.SPOT
    shadow_flag = RenderFlags.SHADOWS_SPOT

    def __init__(self, color, intensity, poses, inner_cone_angle, outer_cone_angle, range=None):
        super().__init__(color, intensity, poses)
        self.inner_cone_angle = inner_cone_angle
        self.outer_cone_angle = outer_cone_angle
        self.range = range

    def generate_shadow_texture(self):
        # The shadow camera of a spot light projects in perspective from a near plane close to the light (see 'Texture')
        self.shadow_texture = Texture(
            width=SPOT_SHADOW_TEX_SZ,
            height=SPOT_SHADOW_TEX_SZ,
            source_channels=TexChannels.DEPTH,
            data_format=GL_FLOAT,
        )
        self.transmittance_texture = _make_transmittance_texture(GL_FLOAT)


class WideSpotLight(PointLight):
    """A spot light whose cone is too wide for a single shadow map, and whose shadows are those of a point light.

    Parameters
    ----------
    color : (n_envs, 3) float
        The RGB color of the light in linear space in each rendered environment.
    intensity : (n_envs,) float
        The luminous intensity of the light on the axis of its cone, in candela.
    poses : (n_envs, 4, 4) float
        The homogeneous transform from the frame of the light to that of each rendered environment.
    inner_cone_angle : float
        The angle between the axis and the edge of the cone of full intensity, in radians.
    outer_cone_angle : float
        The angle between the axis of the cone and its edge, in radians, in (inner_cone_angle, pi / 2).
    range : float | None, optional
        The distance at which the light fades out to zero, None for a light reaching every distance. Defaults to None.
    """

    def __init__(self, color, intensity, poses, inner_cone_angle, outer_cone_angle, range=None):
        super().__init__(color, intensity, poses, range)
        self.inner_cone_angle = inner_cone_angle
        self.outer_cone_angle = outer_cone_angle


class AreaLight(PointLight):
    """A light emitted by a surface, whose shadows are those of a point light at its center.

    A surface receives the light of the shape as if it all came from the point of the shape facing it. The irradiance
    there is that of an ellipse of the same projected area, which stays below pi times the luminance. It is exact on the
    axis of a disc or an ellipse, and approximate for the other shapes and away from the axis. A flat shape emits along
    the -z axis of its frame.

    Parameters
    ----------
    color : (n_envs, 3) float
        The RGB color of the light in linear space in each rendered environment.
    intensity : (n_envs,) float
        The luminance of the surface of the light in nit in each rendered environment.
    poses : (n_envs, 4, 4) float
        The homogeneous transform from the frame of the light to that of each rendered environment.
    shape : int
        The shape of the surface (see AreaShape in constants.py).
    dimensions : (3,) float
        The half-extents of a rectangle along x and y, the radii of a disc along x and y, the radii of a sphere along x,
        y and z, or the half-length of a tube along x and its radii along y and z, in meters.
    area : float
        The area of the emitting surface, in square meters.
    range : float | None, optional
        The distance at which the light fades out to zero, None for a light reaching every distance. Defaults to None.
    """

    def __init__(self, color, intensity, poses, shape, dimensions, area, range=None):
        super().__init__(color, intensity, poses, range)
        self.shape = shape
        self.dimensions = dimensions
        self.area = area
