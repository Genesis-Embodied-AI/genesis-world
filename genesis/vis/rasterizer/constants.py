from enum import IntEnum

DEFAULT_Z_NEAR = 0.05
"""The near plane of the camera of the viewer, in meters."""
DEFAULT_Z_FAR = 100.0
"""The far plane of the camera of the viewer, in meters."""
DEFAULT_SCENE_SCALE = 5.0
"""The size of the scene that the camera of the viewer frames at first, in meters."""
MAX_N_SHADOW_LIGHTS = 4
"""The maximum number of lights casting shadows in a scene (see 'set_light' in jit_render.py)."""
TARGET_OPEN_GL_MAJOR = 4
"""The major version of the OpenGL context requested first."""
TARGET_OPEN_GL_MINOR = 2
"""The minor version of the OpenGL context requested first."""
MIN_OPEN_GL_MAJOR = 3
"""The major version of the oldest OpenGL context accepted."""
MIN_OPEN_GL_MINOR = 3
"""The minor version of the oldest OpenGL context accepted."""
MAX_CAMERA_SAMPLES = 4
"""The number of samples per pixel smoothing the edges in the images of the cameras, where the GPU supports as many."""
VIEWER_SAMPLES = (2, 0)
"""The numbers of samples per pixel to request for the window of the viewer, in order of preference."""
SOFTWARE_RENDERERS = ("llvmpipe", "Apple Software Renderer")
"""The names of the OpenGL renderers running on the CPU, which make rendering slow."""
FLOAT_SZ = 4
"""The size of a GL float, in bytes."""
UINT_SZ = 4
"""The size of a GL unsigned integer, in bytes."""
DIRECTIONAL_SHADOW_TEX_SZ = 4096
"""The width and height of the shadow map of a directional light, in texels."""
POINT_SHADOW_TEX_SZ = 2048
"""The width and height of each face of the shadow cube map of a point light, in texels."""
SPOT_SHADOW_TEX_SZ = 2048
"""The width and height of each shadow map of a spot light, in texels. The single map of a cone opening past 45 degrees
is larger, so that its texels stay as fine (see 'SpotLight' in light.py)."""
SPOT_SINGLE_MAP_MAX_ANGLE = 60.0
"""The angle between the axis and the edge of the widest cone that a single shadow map covers, in degrees. A map of fine
texels grows without bound as its cone opens to half a turn. At this angle it is as large as the maps of a wider cone
together, which take one draw each."""
N_SPOT_WIDE_MAPS = 3
"""The number of shadow maps covering a wider cone, side by side in one texture (see 'SPOT_WIDE_EDGES')."""
SHADOW_NEAR = 0.001
"""The distance from a positioned light at which its shadow maps start, in meters. It costs no precision, since the
fragments write their own depth (see mesh_depth.frag)."""
MIN_SHADOW_EXTENT = 1e-4
"""The tangent of the smallest half-angle that the shadow map of a positioned light spans. The positions of the objects,
in single precision, resolve no finer texels."""
TRANSMITTANCE_TEX_SZ = 1024
"""The width and height of the map of the light that transparent surfaces let through, for a directional light or a spot
light with a single map, in texels."""
POINT_TRANSMITTANCE_TEX_SZ = 512
"""The width and height of each face of the same cube map for a point light, and of each of the maps covering a wide
spot light, in texels."""
TEXT_PADDING = 20
"""The margin between the text and the edges of the window, in pixels."""
FONT_SIZE = 26
"""The height of the text of the viewer, in pixels."""
FONT_COLOR_LIGHTMODE = (0.0, 0.0, 0.0, 0.85)
"""The RGBA color of the text over a light background."""
FONT_COLOR_DARKMODE = (1.0, 1.0, 1.0, 0.85)
"""The RGBA color of the text over a dark background."""


class RenderFlags:
    """Bitmask flags controlling pass selection and rendering options."""

    NONE = 0
    """Normal PBR Render."""
    DEPTH_ONLY = 1 << 0
    """Only render the depth buffer."""
    OFFSCREEN = 1 << 1
    """Render offscreen and return the depth and (optionally) color buffers."""
    FLIP_WIREFRAME = 1 << 2
    """Invert the status of wireframe rendering for each mesh."""
    ALL_WIREFRAME = 1 << 3
    """Render all meshes as wireframes."""
    ALL_SOLID = 1 << 4
    """Render all meshes as solids."""
    SHADOWS_DIRECTIONAL = 1 << 5
    """Render shadows for directional lights."""
    SHADOWS_POINT = 1 << 6
    """Render shadows for point lights."""
    SHADOWS_SPOT = 1 << 7
    """Render shadows for spot lights."""
    SHADOWS_ALL = SHADOWS_DIRECTIONAL | SHADOWS_POINT | SHADOWS_SPOT
    """Render shadows for all lights."""
    VERTEX_NORMALS = 1 << 8
    """Render vertex normals."""
    FACE_NORMALS = 1 << 9
    """Render face normals."""
    NORMAL = 1 << 12
    """Render the normal of the surfaces in world space, encoded as a color."""
    SEG = 1 << 13
    """Render segmentation."""
    RET_DEPTH = 1 << 14
    """Return depth."""
    SKIP_FLOOR = 1 << 15
    """Skip the floor."""
    REFLECTIVE_FLOOR = 1 << 16
    """Render the reflection of floor."""
    ENV_SEPARATE = 1 << 17
    """Render each environment separately."""
    SKIP_MARKERS = 1 << 18
    """Skip rendering marker nodes (debug arrows, frames, etc.)."""
    MARKER_XRAY = 1 << 19
    """Render occluded markers with darkened transparency (X-ray mode)."""


class TexChannels(IntEnum):
    """The channels that a texture holds."""

    R = 0
    GB = 1
    """The green and the blue channels of the source, those of the metalness and the roughness."""
    RGB = 2
    RGBA = 3
    DEPTH = 4

    @property
    def n_channels(self):
        """int : The number of channels."""
        return (1, 2, 3, 4, 1)[self]


class LightType:
    """The kind of a light, which selects the array of its shadow maps in the compiled passes."""

    DIRECTIONAL = 0
    POINT = 1
    SPOT = 2


LIGHT_KIND_AREA = 3
"""The kind that the shader reads for an area light, whose shadow maps are those of a point light."""


class AreaShape:
    """The shape of the emitting surface of an area light, as the shader reads it."""

    RECTANGLE = 0
    DISC = 1
    SPHERE = 2
    TUBE = 3


LIGHTS_UNIFORM = ("directional_lights", "point_lights", "spot_lights")
"""The uniform array of the shadow maps of the lights of each kind, in the order of the values of 'LightType'."""
LIGHT_FIELDS = (
    "shadow_map",
    "transmittance_map",
    "center",
    "light_matrix",
)
"""The fields of the uniform of the shadow maps of a light that the compiled passes set."""
UNIFORMS_NAME = (
    "M",
    "V",
    "P",
    "cam_pos",
    "ambient_light",
    "reflection_mat",
    "debug_view",
    "env_offset_scale",
    "floor_tex",
    "screen_size",
    "normal_magnitude",
    "color",
    "lights",
    "lights_row",
    "material.base_color_factor",
    "material.metallic_factor",
    "material.roughness_factor",
    "material.emissive_factor",
    "material.transmission_factor",
    "material.ior",
    "material.base_color_layer",
    "material.emissive_layer",
    "material.normal_texture",
    "material.emissive_texture",
    "material.base_color_texture",
    "material.metallic_roughness_texture",
    "material.occlusion_texture",
    "light_idx",
    "light_center",
    "light_matrix",
    "base_color_factor",
    "transmission_factor",
    "ior",
    "base_color_texture",
    "base_color_layer",
) + tuple(
    f"{lights}[{i}].{field}" for lights in LIGHTS_UNIFORM for i in range(MAX_N_SHADOW_LIGHTS) for field in LIGHT_FIELDS
)
"""The uniforms that the compiled passes set, whose location each program resolves once (see 'ShaderProgram').

The texture samplers of a material follow the order of the bits of 'TexFlags', and the fields of the lights come last,
one block of 'LIGHT_FIELDS' per slot of each array of 'LIGHTS_UNIFORM'.
"""


class ViewFlags:
    """Which views draw a mesh, as a bitwise or of the flags below (see 'Mesh.views').

    The views that show the scene as it looks and the debug views render from a single scene, each drawing only the
    meshes whose flags include its kind.
    """

    NORMAL = 1
    """Drawn by the views that show the scene as it looks."""
    DEBUG = 2
    """Drawn by the debug views."""


class WireframeMode(IntEnum):
    """How the viewer draws the meshes, as solids or as wireframes."""

    MATERIAL = 0
    """Each mesh as its material says."""
    FLIP = 1
    """Each mesh the other way than its material says."""
    WIREFRAME = 2
    """Every mesh as a wireframe."""
    SOLID = 3
    """Every mesh as a solid."""


class TextAlign(IntEnum):
    """The corner of a text that its position gives."""

    TOP_LEFT = 0
    """The top-left corner."""
    BOTTOM_RIGHT = 1
    """The bottom-right corner."""


class BufFlags:
    """The vertex buffers that a primitive holds besides its positions."""

    POSITION = 0
    NORMAL = 1
    TEXCOORD_0 = 2
    COLOR_0 = 4


class TexFlags:
    NONE = 0
    NORMAL = 1
    EMISSIVE = 2
    BASE_COLOR = 4
    METALLIC_ROUGHNESS = 8
    OCCLUSION = 16


class ProgramFlags:
    """Bitmask selecting shader pass specialization for a primitive."""

    NONE = 0
    USE_MATERIAL = 1 << 0
    VERTEX_NORMALS = 1 << 1
    FACE_NORMALS = 1 << 2
    POINT_SHADOW = 1 << 3
    SPOT_SHADOW = 1 << 4
    SHADOW = 1 << 5
    TRANSMITTANCE = 1 << 6
