import contextlib
import ctypes
import os
from typing import NamedTuple

import numpy as np

import numba as nb
import OpenGL.GL as GL
import OpenGL.constant as GL_constant

import genesis as gs
import genesis.utils.geom as gu
from genesis.utils.warnings import warn_once

from .camera import OrthographicCamera, PerspectiveCamera
from .constants import (
    BufFlags,
    FLOAT_SZ,
    LIGHT_FIELDS,
    LIGHT_KIND_AREA,
    LightType,
    MAX_N_SHADOW_LIGHTS,
    MIN_SHADOW_EXTENT,
    N_SPOT_WIDE_MAPS,
    ProgramFlags,
    RenderFlags,
    SHADOW_NEAR,
    TexChannels,
    TexFlags,
    UNIFORMS_NAME,
    ViewFlags,
)
from .light import AreaLight, DirectionalLight, PointLight, SpotLight
from .numba_gl_wrapper import GLWrapper
from .texture import Texture
from .utils import transform_box


# Corner lookup indices into a flattened (2, 3) axis-aligned bounding box [min_x, min_y, min_z, max_x, max_y, max_z].
CORNER_INDICES = np.array([(3 * x, 3 * y + 1, 3 * z + 2) for z in (0, 1) for y in (0, 1) for x in (0, 1)])


_DISABLE_OFFSCREEN_MARKERS = "GS_DISABLE_OFFSCREEN_MARKERS" in os.environ

# The rotation from the world frame to the camera frame of each face of a cube map, in the order of the faces of OpenGL
# (+x, -x, +y, -y, +z, -z). The camera looks along its -z axis, and its y axis follows the orientation of the faces that
# OpenGL cube maps define.
_CUBE_MAP_FACES_DIR = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float64)
_CUBE_MAP_FACES_UP = np.array([[0, -1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [0, -1, 0], [0, -1, 0]], np.float64)
CUBE_MAP_FACES_ROT = np.stack(
    (np.cross(_CUBE_MAP_FACES_UP, -_CUBE_MAP_FACES_DIR), _CUBE_MAP_FACES_UP, -_CUBE_MAP_FACES_DIR), axis=1
)

# The projection of a shadow map that sees a right angle of the scene, then that of each face of a cube map, which takes
# the frame of the map to the clip space of the face
SHADOW_PROJECTION = PerspectiveCamera(yfov=np.pi / 2, znear=SHADOW_NEAR, aspect_ratio=1.0).get_projection_matrix()
CUBE_MAP_FACES_PROJECTION = SHADOW_PROJECTION @ gu.R_to_T(CUBE_MAP_FACES_ROT)

# The directions, in the frame of a spot light, that the maps covering a wide cone look along: the three edges of a cube
# that meet at the corner on the light, the diagonal of the cube being the axis of the cone. In the frame of these
# edges, the point (x, y, z) belongs to the map of its largest coordinate. The ratios of its other coordinates to that
# one are at most 1, and at least -2 in front of the light, where x + y + z >= 0. A cube map takes twice as many maps.
SPOT_WIDE_EDGES = np.array(
    [
        [np.sqrt(2.0 / 3.0) * np.cos(angle), np.sqrt(2.0 / 3.0) * np.sin(angle), -np.sqrt(1.0 / 3.0)]
        for angle in np.linspace(0.0, 2.0 * np.pi, N_SPOT_WIDE_MAPS, endpoint=False)
    ]
)


class PassPrograms(NamedTuple):
    """The shader programs drawing each primitive in a pass."""

    ids: np.ndarray
    """The program of each primitive."""
    uniforms_loc: np.ndarray
    """The location of each uniform of 'UNIFORMS_NAME' in the program of each primitive, one row per primitive."""


class PlacedGroup(NamedTuple):
    """Primitives placed through instance transforms that share an instance count, so that their poses stack."""

    idx: np.ndarray
    """The indices of the primitives of the group."""
    rows: np.ndarray
    """The rows of the transforms of the instances of each primitive of the group (see 'JITRenderer.instances_pose')."""


def load_const(const_name):
    c = GL.__getattribute__(const_name)
    if isinstance(c, GL_constant.FloatConstant):
        return float(c)
    if isinstance(c, GL_constant.IntConstant) or isinstance(c, GL_constant.LongConstant):
        return int(c)
    assert isinstance(c, GL_constant.StringConstant)
    return str(c, "utf-8")


GL_TRUE = load_const("GL_TRUE")
GL_FALSE = load_const("GL_FALSE")
GL_TEXTURE0 = load_const("GL_TEXTURE0")
GL_TEXTURE_2D = load_const("GL_TEXTURE_2D")
GL_TEXTURE_2D_ARRAY = load_const("GL_TEXTURE_2D_ARRAY")
GL_TEXTURE_CUBE_MAP = load_const("GL_TEXTURE_CUBE_MAP")
GL_TEXTURE_BUFFER = load_const("GL_TEXTURE_BUFFER")
GL_BLEND = load_const("GL_BLEND")
GL_SRC_ALPHA = load_const("GL_SRC_ALPHA")
GL_ONE_MINUS_SRC_ALPHA = load_const("GL_ONE_MINUS_SRC_ALPHA")
GL_ONE = load_const("GL_ONE")
GL_SRC1_COLOR = load_const("GL_SRC1_COLOR")
GL_FRONT_AND_BACK = load_const("GL_FRONT_AND_BACK")
GL_LINE = load_const("GL_LINE")
GL_FILL = load_const("GL_FILL")
GL_POLYGON_OFFSET_LINE = load_const("GL_POLYGON_OFFSET_LINE")
GL_CULL_FACE = load_const("GL_CULL_FACE")
GL_CW = load_const("GL_CW")
GL_CCW = load_const("GL_CCW")
GL_BACK = load_const("GL_BACK")
GL_FRONT = load_const("GL_FRONT")
GL_PROGRAM_POINT_SIZE = load_const("GL_PROGRAM_POINT_SIZE")
GL_UNSIGNED_INT = load_const("GL_UNSIGNED_INT")
GL_RGBA = load_const("GL_RGBA")
GL_DEPTH_COMPONENT = load_const("GL_DEPTH_COMPONENT")
GL_UNSIGNED_BYTE = load_const("GL_UNSIGNED_BYTE")
GL_FLOAT = load_const("GL_FLOAT")
GL_ARRAY_BUFFER = load_const("GL_ARRAY_BUFFER")
GL_STREAM_DRAW = load_const("GL_STREAM_DRAW")

RenderFlags_DEPTH_ONLY = RenderFlags.DEPTH_ONLY
RenderFlags_RET_DEPTH = RenderFlags.RET_DEPTH
RenderFlags_SEG = RenderFlags.SEG
RenderFlags_FLIP_WIREFRAME = RenderFlags.FLIP_WIREFRAME
RenderFlags_ALL_WIREFRAME = RenderFlags.ALL_WIREFRAME
RenderFlags_ALL_SOLID = RenderFlags.ALL_SOLID
RenderFlags_SHADOWS_DIRECTIONAL = RenderFlags.SHADOWS_DIRECTIONAL
RenderFlags_SHADOWS_SPOT = RenderFlags.SHADOWS_SPOT
RenderFlags_SHADOWS_POINT = RenderFlags.SHADOWS_POINT
RenderFlags_SHADOWS_ALL = RenderFlags.SHADOWS_ALL
RenderFlags_SKIP_FLOOR = RenderFlags.SKIP_FLOOR
RenderFlags_OFFSCREEN = RenderFlags.OFFSCREEN
RenderFlags_REFLECTIVE_FLOOR = RenderFlags.REFLECTIVE_FLOOR
RenderFlags_NORMAL = RenderFlags.NORMAL
RenderFlags_NORMALS = RenderFlags.VERTEX_NORMALS | RenderFlags.FACE_NORMALS
LightType_DIRECTIONAL = LightType.DIRECTIONAL
LightType_POINT = LightType.POINT
LightType_SPOT = LightType.SPOT
TexFlags_EMISSIVE = TexFlags.EMISSIVE
TexFlags_BASE_COLOR = TexFlags.BASE_COLOR
# The largest difference between the components of two poses of a light whose environments share its shadow maps
SHARED_POSE_TOL = 1e-5

# The flag casting the shadows of the lights of each kind, in the order of the values of 'LightType'
LIGHTS_SHADOW_FLAG = (RenderFlags_SHADOWS_DIRECTIONAL, RenderFlags_SHADOWS_POINT, RenderFlags_SHADOWS_SPOT)

# The index of each uniform in the table of locations of a program (see 'UNIFORMS_NAME')
U_M = UNIFORMS_NAME.index("M")
U_V = UNIFORMS_NAME.index("V")
U_P = UNIFORMS_NAME.index("P")
U_CAM_POS = UNIFORMS_NAME.index("cam_pos")
U_AMBIENT_LIGHT = UNIFORMS_NAME.index("ambient_light")
U_REFLECTION_MAT = UNIFORMS_NAME.index("reflection_mat")
U_DEBUG_VIEW = UNIFORMS_NAME.index("debug_view")
U_ENV_OFFSET_SCALE = UNIFORMS_NAME.index("env_offset_scale")
U_FLOOR_TEX = UNIFORMS_NAME.index("floor_tex")
U_SCREEN_SIZE = UNIFORMS_NAME.index("screen_size")
U_NORMAL_MAGNITUDE = UNIFORMS_NAME.index("normal_magnitude")
U_COLOR = UNIFORMS_NAME.index("color")
U_LIGHTS_TEX = UNIFORMS_NAME.index("lights")
U_LIGHTS_ROW = UNIFORMS_NAME.index("lights_row")
U_MATERIAL_BASE_COLOR_FACTOR = UNIFORMS_NAME.index("material.base_color_factor")
U_MATERIAL_METALLIC_FACTOR = UNIFORMS_NAME.index("material.metallic_factor")
U_MATERIAL_ROUGHNESS_FACTOR = UNIFORMS_NAME.index("material.roughness_factor")
U_MATERIAL_EMISSIVE_FACTOR = UNIFORMS_NAME.index("material.emissive_factor")
U_MATERIAL_TRANSMISSION_FACTOR = UNIFORMS_NAME.index("material.transmission_factor")
U_MATERIAL_IOR = UNIFORMS_NAME.index("material.ior")
U_MATERIAL_BASE_COLOR_LAYER = UNIFORMS_NAME.index("material.base_color_layer")
U_MATERIAL_EMISSIVE_LAYER = UNIFORMS_NAME.index("material.emissive_layer")
U_MATERIAL_TEXTURES = UNIFORMS_NAME.index("material.normal_texture")
U_LIGHT_IDX = UNIFORMS_NAME.index("light_idx")
U_LIGHT_CENTER = UNIFORMS_NAME.index("light_center")
U_LIGHT_MATRIX = UNIFORMS_NAME.index("light_matrix")
U_BASE_COLOR_FACTOR = UNIFORMS_NAME.index("base_color_factor")
U_TRANSMISSION_FACTOR = UNIFORMS_NAME.index("transmission_factor")
U_IOR = UNIFORMS_NAME.index("ior")
U_BASE_COLOR_TEXTURE = UNIFORMS_NAME.index("base_color_texture")
U_BASE_COLOR_LAYER = UNIFORMS_NAME.index("base_color_layer")
U_LIGHTS = UNIFORMS_NAME.index("directional_lights[0].shadow_map")
N_LIGHT_FIELDS = len(LIGHT_FIELDS)
U_LIGHT_SHADOW_MAP = LIGHT_FIELDS.index("shadow_map")
U_LIGHT_TRANSMITTANCE_MAP = LIGHT_FIELDS.index("transmittance_map")
U_LIGHT_SHADOW_CENTER = LIGHT_FIELDS.index("center")
U_LIGHT_LIGHT_MATRIX = LIGHT_FIELDS.index("light_matrix")


@nb.jit(nopython=True, cache=True)
def set_uniform_matrix_4fv(loc, value, gl):
    gl.glUniformMatrix4fv(loc, value.size // 16, GL_TRUE, address_to_ptr(value.ctypes.data))


@nb.jit(nopython=True, cache=True)
def set_uniform_3fv(loc, value, gl):
    gl.glUniform3fv(loc, 1, address_to_ptr(value.ctypes.data))


@nb.jit(nopython=True, cache=True)
def set_uniform_4fv(loc, value, gl):
    gl.glUniform4fv(loc, 1, address_to_ptr(value.ctypes.data))


@nb.jit(nopython=True, cache=True)
def set_texture_layers(uniforms_loc, tex_flags, layers, gl):
    """Set the layers that the base color (0) and the emissive (1) texture arrays of a material are sampled at."""
    if tex_flags & (TexFlags_BASE_COLOR << 8):
        gl.glUniform1f(uniforms_loc[U_MATERIAL_BASE_COLOR_LAYER], layers[0])
    if tex_flags & (TexFlags_EMISSIVE << 8):
        gl.glUniform1f(uniforms_loc[U_MATERIAL_EMISSIVE_LAYER], layers[1])


@nb.jit(nopython=True, cache=True)
def bind_lighting(
    uniforms_loc,
    flags,
    lights_type,
    shadow_map,
    transmittance_map,
    lights_center,
    light_matrix,
    lights_shadow_slot,
    lights_tex,
    ambient_light,
    env_idx,
    gl,
):
    """Bind the lights and the shadow maps that a draw reads.

    The lights are those of the rendered environment 'env_idx', or those of the environment of each instance for -1.
    """
    set_uniform_3fv(uniforms_loc[U_AMBIENT_LIGHT], ambient_light, gl)
    # A draw fails when sampler uniforms of two types point at the same texture unit, and every sampler left unset reads
    # unit 0, as the material textures (sampler2D) do. So the samplers of the shadow maps (sampler2DShadow, samplerCube)
    # and of the lights (samplerBuffer) take units of their own. A program declares the shadow maps of the lights
    # holding a shadow slot alone (see 'Renderer.render'), so this binds every one of them.
    active_texture = 1

    # The lights holding a shadow slot
    for i in range(len(lights_type)):
        light_type = lights_type[i]
        if flags & LIGHTS_SHADOW_FLAG[light_type]:
            u = U_LIGHTS + (light_type * MAX_N_SHADOW_LIGHTS + lights_shadow_slot[i]) * N_LIGHT_FIELDS
            tex_type = GL_TEXTURE_CUBE_MAP if light_type == LightType_POINT else GL_TEXTURE_2D
            gl.glActiveTexture(GL_TEXTURE0 + active_texture)
            gl.glBindTexture(tex_type, shadow_map[i])
            gl.glUniform1i(uniforms_loc[u + U_LIGHT_SHADOW_MAP], active_texture)
            gl.glActiveTexture(GL_TEXTURE0 + active_texture + 1)
            gl.glBindTexture(tex_type, transmittance_map[i])
            gl.glUniform1i(uniforms_loc[u + U_LIGHT_TRANSMITTANCE_MAP], active_texture + 1)
            n_matrices = N_SPOT_WIDE_MAPS if light_type == LightType_SPOT else 1
            set_uniform_matrix_4fv(uniforms_loc[u + U_LIGHT_LIGHT_MATRIX], light_matrix[i, :n_matrices], gl)
            if light_type == LightType_DIRECTIONAL:
                set_uniform_3fv(uniforms_loc[u + U_LIGHT_SHADOW_CENTER], lights_center[i], gl)
            active_texture += 2

    # Every light, read from a buffer texture (see 'JITRenderer.set_light')
    gl.glActiveTexture(GL_TEXTURE0 + active_texture)
    gl.glBindTexture(GL_TEXTURE_BUFFER, lights_tex)
    gl.glUniform1i(uniforms_loc[U_LIGHTS_TEX], active_texture)
    gl.glUniform1i(uniforms_loc[U_LIGHTS_ROW], max(env_idx, 0))
    active_texture += 1

    return active_texture


@nb.jit(nopython=True, cache=True)
def compute_bounds(pose, instance_bounds, grid_offset_bounds, is_floor, is_unbounded, corners, scene_bounds):
    """Compute the world corners of the bounds of each primitive, and the bounds of the scene.

    The grid pass moves an instance by its offset after the node pose (see 'mesh.vert'), so its bounds widen the world
    bounds by the range of the offsets. The scene bounds follow 'Scene.bounds': a floor counts by its centre alone, and
    a marker or an empty primitive for nothing.

    Parameters
    ----------
    pose : np.ndarray
        The pose of the node of each primitive.
    instance_bounds : np.ndarray
        The bounds the instances of each primitive cover in the frame of its node.
    grid_offset_bounds : np.ndarray
        The range of the offsets the grid pass moves the instances of each primitive by.
    is_floor : np.ndarray
        Whether each primitive is a floor.
    is_unbounded : np.ndarray
        Whether each primitive counts for nothing in the bounds of the scene.
    corners : np.ndarray
        The output corners of each primitive, for a pass drawing one environment (0) and for the grid pass (1).
    scene_bounds : np.ndarray
        The output lower and upper corners of the scene, for a pass drawing one environment (0) and for the grid pass
        (1).

    Returns
    -------
    is_bounded : bool
        Whether some primitive bounds the scene, without which 'scene_bounds' is left undefined.
    """
    is_bounded = False
    scene_bounds[:, 0] = np.inf
    scene_bounds[:, 1] = -np.inf
    grid_box = np.empty((2, 3), corners.dtype)
    centre = np.empty(3, corners.dtype)
    for i in range(len(pose)):
        grid_box[0] = np.inf
        grid_box[1] = -np.inf
        for c in range(8):
            for a in range(3):
                value = pose[i, a, 3]
                for b in range(3):
                    i_bound = CORNER_INDICES[c, b]
                    value += pose[i, a, b] * instance_bounds[i, i_bound // 3, i_bound % 3]
                corners[0, i, c, a] = value
                grid_box[0, a] = min(grid_box[0, a], value)
                grid_box[1, a] = max(grid_box[1, a], value)
        for c in range(8):
            for a in range(3):
                i_corner = CORNER_INDICES[c, a]
                corners[1, i, c, a] = grid_box[i_corner // 3, a] + grid_offset_bounds[i, i_corner // 3, a]
        if is_unbounded[i]:
            continue
        is_bounded = True
        for i_pass in range(2):
            if is_floor[i]:
                centre[:] = 0.0
                for c in range(8):
                    centre += corners[i_pass, i, c]
                centre /= 8
                for a in range(3):
                    scene_bounds[i_pass, 0, a] = min(scene_bounds[i_pass, 0, a], centre[a])
                    scene_bounds[i_pass, 1, a] = max(scene_bounds[i_pass, 1, a], centre[a])
            else:
                for c in range(8):
                    for a in range(3):
                        scene_bounds[i_pass, 0, a] = min(scene_bounds[i_pass, 0, a], corners[i_pass, i, c, a])
                        scene_bounds[i_pass, 1, a] = max(scene_bounds[i_pass, 1, a], corners[i_pass, i, c, a])
    return is_bounded


@nb.jit(nopython=True, cache=True)
def is_outside_view(corners, view_proj):
    """Tell whether the box of each primitive lies outside the view volume of a camera.

    A box lies outside when its 8 corners lie outside one of the planes of the volume. A point inside has clip
    coordinates with -w <= x, y, z <= w.

    Parameters
    ----------
    corners : np.ndarray
        The world corners of the box of each primitive.
    view_proj : np.ndarray
        The view-projection matrix of the camera.
    """
    is_outside = np.zeros(len(corners), np.bool_)
    clip = np.empty(4, view_proj.dtype)
    n_above = np.empty(3, np.int32)
    n_below = np.empty(3, np.int32)
    for i in range(len(corners)):
        n_above[:] = 0
        n_below[:] = 0
        for c in range(8):
            for a in range(4):
                clip[a] = view_proj[a, 3]
                for b in range(3):
                    clip[a] += view_proj[a, b] * corners[i, c, b]
            for a in range(3):
                n_above[a] += clip[a] > clip[3]
                n_below[a] += clip[a] < -clip[3]
        is_outside[i] = (n_above == 8).any() or (n_below == 8).any()
    return is_outside


@nb.jit(nopython=True, cache=True)
def fit_views(points, z_near):
    """Aim a camera standing at the origin at each set of points.

    Parameters
    ----------
    points : np.ndarray
        The points of each set, by set then point.
    z_near : float
        The distance from the camera, along the axis that it looks along, that every point has to exceed.

    Returns
    -------
    rots : np.ndarray
        The rotation of each camera, which looks along its -z axis at the center of the points.
    extents : np.ndarray
        The tangent of the half-angle that each camera spans to see its points, infinite where one of them stands
        beside or behind the camera.
    """
    rots = np.empty((len(points), 3, 3))
    extents = np.full(len(points), np.inf)
    coords = np.empty(3)
    for i in range(len(points)):
        rots[i] = np.eye(3)
        z = np.zeros(3)
        for j in range(points.shape[1]):
            for a in range(3):
                z[a] -= points[i, j, a] / points.shape[1]
        dist = np.sqrt(np.sum(z**2))
        if dist <= z_near:
            continue
        z /= dist
        # The other axes start from that of the frame which stands the furthest from z
        i_side = np.argmin(np.abs(z))
        x = -z[i_side] * z
        x[i_side] += 1.0
        x /= np.sqrt(np.sum(x**2))
        rots[i, :, 0] = x
        rots[i, :, 1] = np.cross(z, x)
        rots[i, :, 2] = z
        extent = 0.0
        for j in range(points.shape[1]):
            for a in range(3):
                coords[a] = 0.0
                for b in range(3):
                    coords[a] += rots[i, b, a] * points[i, j, b]
            if coords[2] > -z_near:
                extent = np.inf
                break
            extent = max(extent, abs(coords[0] / coords[2]), abs(coords[1] / coords[2]))
        extents[i] = extent
    return rots, extents


@nb.extending.intrinsic
def address_to_ptr(typingctx, src):
    """returns a void pointer from a given memory address"""
    sig = nb.core.types.voidptr(src)

    def codegen(cgctx, builder, sig, args):
        return builder.inttoptr(args[0], nb.core.cgutils.voidptr_t)

    return sig, codegen


def is_env_pass(flags):
    """Tell whether a pass draws one environment where it is, rather than every environment side by side on the grid.

    A camera bound to an environment draws it alone. The viewer window draws the grid whatever the separation setting,
    which picks how its cameras render (see 'JITRenderer.env_offset_buffer').
    """
    return bool(flags & RenderFlags.ENV_SEPARATE and flags & RenderFlags.OFFSCREEN)


class JITRenderer:
    def __init__(self, scene, envs_offset, env_spacing):
        self.gl = None
        self._forward_pass = None
        self._shadow_mapping_pass = None
        self._read_depth_buf = None
        self._read_color_buf = None
        self._read_color_buf_into = None
        self._update_buffer_fn = None
        self._depth_read_buf = None
        self._color_read_buf = None
        self._buffer = dict()
        self._scene = scene
        # The kind of view the next passes draw, whose meshes alone they draw (see 'Mesh.views'), which the caller of a
        # render sets.
        self.view = ViewFlags.NORMAL
        # Offset of each rendered environment in the pass drawing them side by side. Instance k of an
        # environment-instanced primitive (see Primitive.is_env_instanced) reads row k through an instance attribute
        # fed by 'env_offset_buffer', so the poses stay the true ones and a pass rendering one environment at a time
        # leaves the offsets out by scaling the attribute to zero.
        self.envs_offset = np.ascontiguousarray(envs_offset, dtype=np.float32)
        self.env_offset_buffer = None
        # The rendered environments over the cells of the lattice their offsets lie on, which a primitive drawn as is
        # in every environment reads to find the environment of each fragment (see 'lights' in mesh.frag): the first
        # cell and the inverse of the spacing, the number of cells along each axis and that of environments, then the
        # row of each cell, -1 for a cell holding no rendered environment. Environments standing at the same place share
        # a cell, which holds the first of them: the rows are written in reverse order.
        spacing = np.array(env_spacing, dtype=np.float32)
        inv_spacing = np.divide(1.0, spacing, out=np.zeros(2, np.float32), where=np.abs(spacing) > gs.EPS)
        envs_cell = np.rint((self.envs_offset[:, :2] - self.envs_offset[0, :2]) * inv_spacing).astype(np.int32)
        cell_start = envs_cell.min(axis=0)
        n_cells = envs_cell.max(axis=0) - cell_start + 1
        cells_row = np.full((n_cells[1], n_cells[0]), -1.0, np.float32)
        cells_idx = envs_cell[::-1] - cell_start
        cells_row[cells_idx[:, 1], cells_idx[:, 0]] = np.arange(len(envs_cell))[::-1]
        self.envs_lattice_texels = np.zeros((2 + cells_row.size, 4), np.float32)
        self.envs_lattice_texels[0, :2] = self.envs_offset[0, :2] + cell_start * spacing
        self.envs_lattice_texels[0, 2:] = inv_spacing
        self.envs_lattice_texels[1, :2] = n_cells
        self.envs_lattice_texels[1, 2] = len(self.envs_offset)
        self.envs_lattice_texels[2:, 0] = cells_row.reshape(-1)
        # The GL buffer of the transforms of the instances of every primitive (see 'instances_pose')
        self.instances_buffer = None
        # Scene revision the node poses and the bounds were last gathered at, and nodes revision the node poses were
        # last read at (see 'Scene.revision' and 'Scene.nodes_revision')
        self._scene_revision = None
        self._nodes_revision = None
        # (scene revision, grid pass) the light setup was last done for, and whether it found every shadow texture in
        # the context. See 'set_lighting'.
        self._lights_revision = None
        self._is_lighting_ready = False
        # The GL buffer of the lights and the buffer texture reading it, and whether it holds the texels that
        # 'set_light' gathered last (see 'set_lighting')
        self._lights_buffer = None
        self.lights_tex = 0
        self._is_lights_uploaded = False
        self._depth_read_buf = None
        self._color_read_buf = None
        # The lights revision the texels of the lights were gathered at (see 'set_light')
        self._lights_texels_revision = None
        # The number of tiles along the sides of the shadow maps of each light in the grid pass, as of that revision
        self._lights_grid_n_tiles = None
        # Meshes and textures held in the GL context, and the (topology revision, lights revision, shadow flags) they
        # were last synced for (see 'update_context'). The context is shared by every renderer of the scene, so the
        # bookkeeping lives here rather than per renderer.
        self._meshes = set()
        self._mesh_textures = set()
        self._shadow_textures = set()
        self._placeholder_texture = None
        self._context_revision = None
        self.set_primitive([], [])
        self.set_light(is_grid=False)
        self.reflection_mat = np.identity(4, np.float32)

    def _update_instances(self):
        """Refresh the bounds that the instances of each placed primitive cover."""
        for idx, rows in self._placed_groups:
            poses = self.instances_pose[rows].swapaxes(-1, -2)
            self.instance_bounds[idx] = transform_box(self.bounds_geom[idx], poses)

    def update(self):
        """Gather the primitives and the poses of the scene that changed since the last call."""
        scene = self._scene
        if scene.has_meshes_changed:
            node_list, primitive_list = [], []
            for node in scene.sorted_mesh_nodes():
                for primitive in node.mesh.primitives:
                    node_list.append(node)
                    primitive_list.append(primitive)
            self.set_primitive(node_list, primitive_list)
            scene.has_meshes_changed = False
        elif self._scene_revision != scene.revision:
            # A node moves through Scene.set_pose, which advances the nodes revision. Its own transform setters leave it
            # alone.
            if self._nodes_revision != scene.nodes_revision:
                for i, node in enumerate(self.node_list):
                    self.pose[i] = scene.get_pose(node)
            # Instances move with the simulation, so where they place their primitive has to be refreshed as well
            self._update_instances()
        if self._scene_revision != scene.revision:
            # A scene of markers keeps the bounds of 'Scene.bounds'. The light setup holds the bounds it was given, so
            # every update writes fresh ones.
            scene_bounds = np.empty((2, 2, 3), np.float32)
            is_bounded = compute_bounds(
                self.pose,
                self.instance_bounds,
                self.grid_offset_bounds,
                self.is_floor,
                self.is_marker | (self.n_instances == 0) | (self.n_indices == 0),
                self.corners,
                scene_bounds,
            )
            if is_bounded:
                self.scene_bounds = {False: scene_bounds[0], True: scene_bounds[1]}
        self._scene_revision = scene.revision
        self._nodes_revision = scene.nodes_revision

    def set_lighting(self, is_grid):
        """Set up the lights for a pass, and tell whether every shadow texture was found in the context.

        The setup follows the scene: the light poses and the bounds the directional shadow frustum is fitted to, which
        the grid pass has its own of. It stays unsettled while a shadow texture is missing from the context, so the next
        render tries again.

        Parameters
        ----------
        is_grid : bool
            Whether the pass draws the environments side by side (see 'is_env_pass').

        Returns
        -------
        is_lighting_ready : bool
            Whether every shadow texture was found in the context.
        """
        scene = self._scene
        if self.scene_bounds[is_grid] is not None:
            scene.bounds = self.scene_bounds[is_grid]
        lights_revision = (scene.revision, is_grid)
        if self._lights_revision != lights_revision:
            self._is_lighting_ready = self.set_light(is_grid)
            self._lights_revision = lights_revision if self._is_lighting_ready else None
        if not self._is_lights_uploaded:
            n_texels_max = GL.glGetIntegerv(GL.GL_MAX_TEXTURE_BUFFER_SIZE)
            if len(self.lights_texels) > n_texels_max:
                gs.raise_exception(
                    f"The lights of the rendered environments take {len(self.lights_texels)} texels, beyond the "
                    f"{n_texels_max} that the OpenGL driver holds. Declare fewer lights or render fewer environments."
                )
            if self._lights_buffer is None:
                self._lights_buffer = GL.glGenBuffers(1)
            GL.glBindBuffer(GL.GL_TEXTURE_BUFFER, self._lights_buffer)
            GL.glBufferData(GL.GL_TEXTURE_BUFFER, self.lights_texels.nbytes, self.lights_texels, GL.GL_STATIC_DRAW)
            GL.glBindBuffer(GL.GL_TEXTURE_BUFFER, 0)
            # The buffer texture reads the data store of the buffer, re-bound whenever the buffer data store changes
            if self.lights_tex == 0:
                self.lights_tex = GL.glGenTextures(1)
            GL.glBindTexture(GL.GL_TEXTURE_BUFFER, self.lights_tex)
            GL.glTexBuffer(GL.GL_TEXTURE_BUFFER, GL.GL_RGBA32F, self._lights_buffer)
            GL.glBindTexture(GL.GL_TEXTURE_BUFFER, 0)
            self._is_lights_uploaded = True
        return self._is_lighting_ready

    def _add_primitive_to_context(self, primitive):
        """Upload a primitive to the GL context, reading the offset and the row of the environments it stands in."""
        if self.env_offset_buffer is None:
            # The offset of each environment, then its row plus one, after a row of zeros that a primitive drawn as is
            # in every environment reads (see 'mesh.vert')
            n_envs = len(self.envs_offset)
            envs_offset_row = np.zeros((1 + n_envs, 4), np.float32)
            envs_offset_row[1:, :3] = self.envs_offset
            envs_offset_row[1:, 3] = np.arange(1, n_envs + 1)
            self.env_offset_buffer = GL.glGenBuffers(1)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.env_offset_buffer)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, envs_offset_row.nbytes, envs_offset_row, GL.GL_STATIC_DRAW)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        primitive._add_to_context(self.env_offset_buffer)

    def update_context(self, flags):
        """Add to the GL context the meshes and textures the scene holds and free the ones it dropped.

        Runs once per topology revision, lights revision and set of shadow flags, which decide the lights given a shadow
        texture. The meshes and their textures change with the nodes added and removed alone, never with their poses.

        Parameters
        ----------
        flags : int
            The render flags of the pass (see RenderFlags).
        """
        scene = self._scene
        shadow_flags = flags & RenderFlags.SHADOWS_ALL
        if self._context_revision == (scene.topology_revision, scene.lights_revision, shadow_flags):
            return
        self._context_revision = (scene.topology_revision, scene.lights_revision, shadow_flags)

        # Get existing and new meshes
        scene_meshes_new = scene.meshes.copy()
        scene_meshes_old = self._meshes

        # Remove from context old meshes that are now irrelevant
        for mesh in scene_meshes_old - scene_meshes_new:
            for p in mesh.primitives:
                p.delete()

        # Update set of meshes right away, so that the context can be cleaned up correctly in case of failure
        self._meshes = scene_meshes_new

        # Add new meshes to context
        for mesh in scene_meshes_new - scene_meshes_old:
            for p in mesh.primitives:
                self._add_primitive_to_context(p)

        # Update mesh textures
        mesh_textures = set()
        for m in scene_meshes_new:
            for p in m.primitives:
                mesh_textures |= p.material.textures

        # Add new textures to context
        for texture in mesh_textures - self._mesh_textures:
            texture._add_to_context()

        # Remove old textures from context
        for texture in self._mesh_textures - mesh_textures:
            texture.delete()

        self._mesh_textures = mesh_textures.copy()

        if shadow_flags and sum(node.light.enable_shadows for node in scene.light_nodes) > MAX_N_SHADOW_LIGHTS:
            warn_once(
                self,
                f"The rasterizer draws the shadows of the first {MAX_N_SHADOW_LIGHTS} lights casting shadows, "
                "and the lights declared after them shine through everything. Set 'enable_shadows=False' on the lights "
                "whose shadows matter least.",
            )
        shadow_textures = set()
        for node in scene.shadowed_light_nodes:
            light = node.light
            if flags & light.shadow_flag and light.shadow_texture is None:
                light.generate_shadow_texture()
            if light.shadow_texture is not None:
                shadow_textures.add(light.shadow_texture)
                shadow_textures.add(light.transmittance_texture)

        # Add new textures to context
        for texture in shadow_textures - self._shadow_textures:
            texture._add_to_context()

        # Remove old textures from context
        for texture in self._shadow_textures - shadow_textures:
            texture.delete()

        self._shadow_textures = shadow_textures.copy()

    def delete(self):
        """Free the GL resources of the meshes and textures held in the context."""
        for mesh in self._meshes:
            for p in mesh.primitives:
                try:
                    p.delete()
                except (GL.error.GLError, GL.error.NullFunctionError):
                    pass
        self._meshes.clear()

        placeholder_textures = () if self._placeholder_texture is None else (self._placeholder_texture,)
        for texture in (*self._mesh_textures, *self._shadow_textures, *placeholder_textures):
            try:
                texture.delete()
            except (GL.error.GLError, GL.error.NullFunctionError):
                pass
        self._mesh_textures.clear()
        self._shadow_textures.clear()
        self._placeholder_texture = None
        self._context_revision = None
        for buffer in (self.env_offset_buffer, self.instances_buffer, self._lights_buffer):
            if buffer is not None:
                try:
                    GL.glDeleteBuffers(1, [buffer])
                except (GL.error.GLError, GL.error.NullFunctionError):
                    pass
        if self.lights_tex != 0:
            try:
                GL.glDeleteTextures(1, [self.lights_tex])
            except (GL.error.GLError, GL.error.NullFunctionError):
                pass
        self.env_offset_buffer = None
        self.instances_buffer = None
        self._lights_buffer = None
        self.lights_tex = 0
        self._is_lights_uploaded = False
        self._depth_read_buf = None
        self._color_read_buf = None

    def set_light(self, is_grid):
        """Gather the lights of the scene, and tell whether every shadow texture was found in the context.

        Every rendered environment holds every light, with a radiance of its own (see 'Light.color'). The grid pass
        shades each environment with its own lights, standing where that environment is drawn in the grid. It draws the
        shadows of each environment in a tile of its own of the shadow maps of a light, or in the whole maps for a
        directional light keeping one direction and for any other light standing at one place of the grid.
        """
        scene = self._scene
        light_nodes = scene.light_nodes
        shadowed_nodes = scene.shadowed_light_nodes
        n = len(light_nodes)
        n_envs = len(self.envs_offset)

        # The texels of the buffer texture read by 'lights' in mesh.frag follow the lights alone, so that the light
        # setup following the bounds of the scene at every step uploads nothing. They hold the positions in the frame
        # of each environment, and the grid pass adds the offset of the environment of each instance in the shader, so
        # that grid passes and environment passes share them.
        if self._lights_texels_revision != scene.lights_revision:
            # A map split into tiles holds the shadows of each environment at a fraction of its resolution. A light
            # shining the same way on the whole grid keeps its maps whole instead, and the environments cast shadows on
            # each other, as they do under the sun. Neither the rotation of a light about its axis nor that of a light
            # whose maps look all around moves its maps.
            self._lights_grid_n_tiles = np.ones(len(shadowed_nodes), np.int32)
            for i, node in enumerate(shadowed_nodes):
                poses = node.light.poses
                gap = 0.0
                if not isinstance(node.light, PointLight):
                    gap = np.abs(poses[:, :3, 2] - poses[0, :3, 2]).max()
                if not isinstance(node.light, DirectionalLight):
                    positions = poses[:, :3, 3] + self.envs_offset
                    gap = max(gap, np.abs(positions - positions[0]).max())
                if gap > SHARED_POSE_TOL:
                    self._lights_grid_n_tiles[i] = np.ceil(np.sqrt(n_envs))
            is_pose_shared = not any(np.abs(node.light.poses - node.light.poses[0]).any() for node in light_nodes)

            # The kind of each light casting shadows, the slot of its shadow maps in the array of its kind, and the
            # number of slots of each kind. The arrays share the texture units of every driver with the material
            # textures, so the lights of 'Scene.shadowed_light_nodes' alone hold a slot, and the others light the scene
            # without shadows. An area light holds a slot among the point lights, and is counted as LIGHT_KIND_AREA too.
            self.shadowed_idx_by_node = {node: i for i, node in enumerate(shadowed_nodes)}
            # The index of each of these lights among those of the scene, which finds its texels in the shaders
            self.lights_idx = [i for i, node in enumerate(light_nodes) if node in self.shadowed_idx_by_node]
            self.lights_type = np.array([node.light.light_type for node in shadowed_nodes], np.int32)
            self.lights_shadow_slot = np.zeros(len(shadowed_nodes), np.int32)
            self.n_shadow_slots = np.zeros(LIGHT_KIND_AREA + 1, np.int32)
            for i, light_type in enumerate(self.lights_type):
                self.lights_shadow_slot[i] = self.n_shadow_slots[light_type]
                self.n_shadow_slots[light_type] += 1
            self.n_shadow_slots[LIGHT_KIND_AREA] = sum(isinstance(node.light, AreaLight) for node in shadowed_nodes)

            # A header holding the number of lights, the first texel of the lattice of the environments, the first texel
            # of the poses and the number of texels from the poses of an environment to those of the next one, 0 where
            # one set of poses stands for every environment. Then come the texels of each light, those of each
            # environment, the poses and the lattice (see 'envs_lattice_texels' for what it holds).
            # Three texels per light: the kind, the inner and the outer bound of the falloff of a spot light and the
            # range (0 for a light reaching every distance), then the shadow slot (-1 for none), the shape and the area
            # of an area light and the number of tiles along the sides of the shadow maps in the grid pass, then the
            # dimensions of that shape.
            # Per environment, one texel with its offset in the grid, then one texel per light with its radiance.
            # Two texels per light and set of poses: the position and the direction (-z axis of the light). Their fourth
            # components and that of the radiance hold the x axis of the light.
            n_poses = 1 if is_pose_shared else n_envs
            poses_start = 1 + 3 * n + n_envs * (1 + n)
            lattice_start = poses_start + 2 * n * n_poses
            header = np.array(((n, lattice_start, poses_start, 2 * n if n_poses > 1 else 0),), np.float32)
            lights_texels = np.zeros((n, 3, 4), np.float32)
            envs_texels = np.zeros((n_envs, 1 + n, 4), np.float32)
            poses_texels = np.zeros((n_poses, n, 2, 4), np.float32)
            envs_texels[:, 0, :3] = self.envs_offset
            for i, node in enumerate(light_nodes):
                light = node.light
                lights_texels[i, 0, 0] = LIGHT_KIND_AREA if isinstance(light, AreaLight) else light.light_type
                if not isinstance(light, DirectionalLight) and light.range is not None:
                    lights_texels[i, 0, 3] = light.range
                if isinstance(light, SpotLight):
                    # The falloff is linear in the cosine of the angle to the axis. The bounds hold 2 * (1 - cos), the
                    # squared distance between two unit vectors at that angle, since the cosines of the angles of a
                    # narrow cone round to the same value.
                    lights_texels[i, 0, 1] = 4.0 * np.sin(0.5 * light.inner_cone_angle) ** 2
                    lights_texels[i, 0, 2] = 4.0 * np.sin(0.5 * light.outer_cone_angle) ** 2
                if isinstance(light, AreaLight):
                    lights_texels[i, 1, 1:3] = light.shape, light.area
                    lights_texels[i, 2, :3] = light.dimensions
                envs_texels[:, 1 + i, :3] = light.intensity[:, None] * light.color
                envs_texels[:, 1 + i, 3] = light.poses[:, 2, 0]
                poses_texels[:, i, 0, :3] = light.poses[:n_poses, :3, 3]
                poses_texels[:, i, 1, :3] = -light.poses[:n_poses, :3, 2]
                poses_texels[:, i, :, 3] = light.poses[:n_poses, :2, 0]
            lights_texels[:, 1, 0] = -1
            lights_texels[self.lights_idx, 1, 0] = self.lights_shadow_slot
            lights_texels[self.lights_idx, 1, 3] = self._lights_grid_n_tiles
            for i, node, n_tiles in zip(self.lights_idx, shadowed_nodes, self._lights_grid_n_tiles):
                if n_tiles == 1 and not isinstance(node.light, PointLight):
                    # The environments sharing a map agree on its axes, whatever the rotation of the light about its own
                    envs_texels[:, 1 + i, 3] = node.light.poses[0, 2, 0]
                    poses_texels[:, i, :, 3] = node.light.poses[0, :2, 0]
            blocks = (header, lights_texels, envs_texels, poses_texels, self.envs_lattice_texels)
            self.lights_texels = np.concatenate([block.reshape((-1, 4)) for block in blocks])
            self._lights_texels_revision = scene.lights_revision
            self._is_lights_uploaded = False

        self.lights_n_tiles = self._lights_grid_n_tiles if is_grid else np.ones(len(shadowed_nodes), np.int32)
        self.shadow_map = np.zeros(len(shadowed_nodes), np.int32)
        self.transmittance_map = np.zeros(len(shadowed_nodes), np.int32)
        # The center of the shadow map of each directional light, in the frame of each environment for a tiled map
        self.lights_center = np.zeros((len(shadowed_nodes), 3), np.float32)
        # The transforms from the frame of each light to the clip space of its shadow maps, zero for the maps it lacks.
        # The frame of a directional light stands at its center above, and that of a point light keeps the world axes.
        # The first transform of a point light stretches its frame, and those of the six faces take it to clip space.
        # Each environment drawn alone has transforms of its own, while the grid pass has a single set of them.
        n_views = 1 if is_grid else n_envs
        self.lights_matrix = np.zeros((n_views, len(shadowed_nodes), 7, 4, 4), np.float32)

        self.ambient_light = np.array(scene.ambient_light, np.float32)

        is_textures_ready = True
        for i, node in enumerate(shadowed_nodes):
            light = node.light
            if light.shadow_texture is not None:
                if light.shadow_texture._in_context() and light.transmittance_texture._in_context():
                    self.shadow_map[i] = light.shadow_texture._texid
                    self.transmittance_map[i] = light.transmittance_texture._texid
                else:
                    is_textures_ready = False

            is_shared = is_grid and self.lights_n_tiles[i] == 1
            bounds = self.scene_bounds[is_shared]
            if bounds is None:
                bounds = scene.bounds
            if isinstance(light, DirectionalLight):
                # The shadow camera of a directional light looks at the scene from outside its bounds. Its map spans the
                # bounding sphere of the scene, whose radius is half the diagonal. Every shadow lies inside it, since a
                # shadow falls where the light meets a caster first, and every caster lies inside the sphere. A tile
                # spans the bounds of the environments in their own frame.
                scale = np.linalg.norm(bounds[1] - bounds[0])
                if scale < 1e-6:
                    scale = 1.0
                self.lights_center[i] = bounds.mean(axis=0)
                camera = OrthographicCamera(xmag=0.5 * scale, ymag=0.5 * scale, znear=0.01 * scale, zfar=10 * scale)
                P = camera.get_projection_matrix()
                self.lights_matrix[:, i, 0] = P @ gu.trans_to_T(np.array((0.0, 0.0, -scale)))
                continue

            # The rotation of the camera that looks at the bounds of the scene from the light, and the tangent of the
            # half-angle that it sees, infinite for a light standing among the objects. Every shadow falls within this
            # angle, since it lies behind its caster. The tiles of a map share the camera, which sees the bounds from
            # the pose of the light in each environment.
            positions = light.poses[:1, :3, 3] + self.envs_offset[0] if is_shared else light.poses[:, :3, 3]
            corners = bounds[CORNER_INDICES // 3, CORNER_INDICES % 3] - positions[:, np.newaxis]
            if isinstance(light, SpotLight):
                # The environments sharing a map in the grid agree on its axes (see 'lights_texels')
                corners = corners @ light.poses[: 1 if self._lights_grid_n_tiles[i] == 1 else None, :3, :3]
            views_rot, views_extent = fit_views(corners.reshape((n_views, -1, 3)), SHADOW_NEAR)
            # The margin holds the filters
            views_extent = np.maximum(1.01 * views_extent, MIN_SHADOW_EXTENT)

            if isinstance(light, PointLight):
                # Around a light that sees all the objects within an angle narrower than that of a face, the scene is
                # stretched until they fill the face looking at them. The other faces still see everything else.
                is_fitted = views_extent < 1.0
                self.lights_matrix[:, i, 0] = np.eye(4)
                self.lights_matrix[is_fitted, i, 0, :3, :3] = views_rot[is_fitted].swapaxes(1, 2)
                self.lights_matrix[is_fitted, i, 0, :2] /= views_extent[is_fitted, np.newaxis, np.newaxis]
                self.lights_matrix[:, i, 1:] = CUBE_MAP_FACES_PROJECTION
                continue

            if light.n_shadow_maps == 1:
                # The map sees the cone with a margin for the filters
                cone_extent = 1.01 * np.tan(light.outer_cone_angle)
            else:
                # Each map spans the ratios of 'SPOT_WIDE_EDGES' that the cone reaches, with a margin for the filters.
                # The lowest one, r, is on the edge of the cone where the other ratio is 1, so that the cosine of the
                # angle of the cone is (2 + r) / sqrt(3 * (2 + r^2)).
                k = 3.0 * np.cos(light.outer_cone_angle) ** 2
                ratio_min = 2.0 * (k - 2.0) / (2.0 + np.sqrt(k * (6.0 - 2.0 * k)))
                ratio_mid, cone_extent = 0.5 * (1.0 + ratio_min), 0.5 * 1.01 * (1.0 - ratio_min)
            # A single map looking at the objects replaces those covering the cone where its texels are finer
            is_fitted = views_extent < cone_extent
            if is_fitted.any():
                self.lights_matrix[is_fitted, i, 0] = SHADOW_PROJECTION @ gu.R_to_T(views_rot[is_fitted].swapaxes(1, 2))
                self.lights_matrix[is_fitted, i, 0, :2] /= views_extent[is_fitted, np.newaxis, np.newaxis]
            if is_fitted.all():
                continue
            if light.n_shadow_maps == 1:
                self.lights_matrix[~is_fitted, i, 0] = SHADOW_PROJECTION
                self.lights_matrix[~is_fitted, i, 0, :2] /= cone_extent
            else:
                matrices = np.zeros((N_SPOT_WIDE_MAPS, 4, 4))
                matrices[:, 0, :3] = (np.roll(SPOT_WIDE_EDGES, -1, axis=0) - ratio_mid * SPOT_WIDE_EDGES) / cone_extent
                matrices[:, 1, :3] = (np.roll(SPOT_WIDE_EDGES, 1, axis=0) - ratio_mid * SPOT_WIDE_EDGES) / cone_extent
                matrices[:, 2:, :3] = SPOT_WIDE_EDGES[:, None]
                matrices[:, 2, 3] = -2.0 * SHADOW_NEAR
                self.lights_matrix[~is_fitted, i, :N_SPOT_WIDE_MAPS] = matrices

        return is_textures_ready

    def set_primitive(self, node_list, primitive_list):
        self.node_list = node_list
        self.primitive_list = primitive_list

        n = len(primitive_list)
        self.vao_id = np.zeros(n, np.int32)
        # The programs of each pass (see 'load_programs')
        self.programs = {}
        self.pose = np.zeros((n, 4, 4), np.float32)
        # The textures of each slot of the material, in the order of the bits of 'TexFlags', and the flags of the slots
        # filled, the bit of slot i shifted by 8 marking a texture array
        self.textures = np.zeros((n, 5), np.int32)
        self.tex_flags = np.zeros(n, np.int32)
        # Row i of texture_layers holds, for each rendered environment, the layer of the base color (0) and emissive (1)
        # texture arrays that a layered primitive samples (see 'Primitive.texture_layers').
        # texture_layers_idx maps each primitive to its row, or -1 for a primitive sampling no texture array.
        is_layered = np.array([primitive.texture_layers is not None for primitive in primitive_list], np.bool_)
        self.texture_layers_idx = np.full(n, -1, np.int32)
        self.texture_layers_idx[is_layered] = np.arange(np.count_nonzero(is_layered))
        self.texture_layers = np.zeros((np.count_nonzero(is_layered), len(self.envs_offset), 2), np.float32)
        self.base_color_factor = np.zeros((n, 4), np.float32)
        self.metallic_factor = np.zeros(n, np.float32)
        self.roughness_factor = np.zeros(n, np.float32)
        self.emissive_factor = np.zeros((n, 3), np.float32)
        self.transmission_factor = np.zeros(n, np.float32)
        self.ior = np.zeros(n, np.float32)
        self.is_blended = np.zeros(n, np.bool_)
        self.is_wireframe = np.zeros(n, np.bool_)
        # The one floor the reflection is set up for (see 'reflection_mat')
        self.is_reflective_floor = np.zeros(n, np.bool_)
        self.is_transparent = np.zeros(n, np.bool_)
        self.is_marker = np.zeros(n, np.bool_)
        # A heterogeneous variant, drawn in the environments it is active in alone (see 'env_active')
        self.is_env_filtered = np.zeros(n, np.bool_)
        self.is_double_sided = np.zeros(n, np.bool_)
        self.is_transmissive = np.zeros(n, np.bool_)
        self.mode = np.zeros(n, np.int32)
        self.n_instances = np.zeros(n, np.int32)
        # The visibility of each primitive in each environment, which an env filtered primitive alone reads (see
        # 'is_env_filtered'). Its environments are those of the instance poses.
        n_env = max((len(p.poses) for p in primitive_list if p.poses is not None), default=1)
        self.env_active = np.ones((n, n_env), np.bool_)
        # The number of indices of each primitive, or minus its number of positions for a primitive without indices
        self.n_indices = np.zeros(n, np.int32)
        # The views drawing each primitive (see 'Mesh.views')
        self.views = np.zeros(n, np.int8)
        # GL buffer of the instance tints of a primitive carrying them, 0 otherwise (see Primitive.inst_tints)
        self.inst_tint_buffer_id = np.zeros(n, np.int32)
        self.inst_attr_start = np.zeros(n, np.int32)
        self.is_instance_placed = np.zeros(n, np.bool_)
        # Per primitive: the bounds of the bare geometry, the bounds its instances cover, the range of the offsets the
        # grid pass moves them by, and whether it is a floor. The scene bounds count a floor by its centre alone
        # (see 'update').
        self.bounds_geom = np.zeros((n, 2, 3), np.float32)
        self.instance_bounds = np.zeros((n, 2, 3), np.float32)
        self.grid_offset_bounds = np.zeros((n, 2, 3), np.float32)
        self.is_floor = np.zeros(n, np.bool_)
        self.is_env_instanced = np.zeros(n, np.bool_)
        # Index among the rendered environments of the one a primitive is placed in, -1 for none (see Primitive.env_idx)
        self.env_row = np.full(n, -1, np.int32)
        # Axis-aligned bounds of what is drawn, for a pass rendering one environment at a time (False) and for the
        # grid pass (True), None until a bounded primitive exists (see 'update')
        self.scene_bounds = {False: None, True: None}
        # World corners of the bounds of each primitive, for a pass rendering one environment at a time (0) and for the
        # grid pass (1) (see 'update')
        self.corners = np.zeros((2, n, 8, 3), np.float32)
        self._primitive_index = {primitive: i for i, primitive in enumerate(primitive_list)}

        has_floor = False

        for i, primitive in enumerate(primitive_list):
            if primitive._vaid is None:
                self._add_primitive_to_context(primitive)
            self.vao_id[i] = primitive._vaid
            self.pose[i] = self._scene.get_pose(node_list[i])
            # Update single placements and per-environment placements together. A cloud of instances (particles)
            # updates its bounds with its poses in 'update_poses'.
            self.is_instance_placed[i] = (
                primitive.poses is not None
                and primitive.max_instances is None
                and (len(primitive.poses) == 1 or primitive.is_env_instanced)
            )
            # A primitive without vertices keeps its zero bounds.
            positions = primitive.positions
            if len(positions):
                self.bounds_geom[i, 0] = positions.min(axis=0)
                self.bounds_geom[i, 1] = positions.max(axis=0)
            self.is_floor[i] = primitive.is_floor
            self.is_env_instanced[i] = primitive.is_env_instanced
            if primitive.env_idx is not None:
                self.env_row[i] = primitive.env_idx
            # The bounds the instances cover, refreshed with the instance transforms afterwards (see 'update_poses')
            if primitive.poses is not None and len(primitive.poses):
                poses = primitive.poses
            else:
                poses = np.eye(4, dtype=np.float32)[np.newaxis]
            self.instance_bounds[i] = transform_box(self.bounds_geom[i], poses)

            material = primitive.material
            for i_slot, texture in enumerate(material.slots_texture):
                if texture is not None:
                    self.textures[i, i_slot] = texture._texid
                    self.tex_flags[i] |= 1 << i_slot
                    if texture.tex_type == GL_TEXTURE_2D_ARRAY:
                        self.tex_flags[i] |= 1 << (i_slot + 8)

            self.base_color_factor[i] = material.base_color_factor
            self.metallic_factor[i] = material.metallic_factor
            self.roughness_factor[i] = material.roughness_factor
            self.emissive_factor[i] = material.emissive_factor
            self.transmission_factor[i] = material.transmission_factor
            self.ior[i] = material.ior

            self.is_blended[i] = material.is_blended
            self.is_wireframe[i] = material.wireframe
            self.is_reflective_floor[i] = primitive.is_floor and not has_floor
            self.is_transparent[i] = primitive.is_transparent
            self.is_marker[i] = node_list[i].mesh.is_marker
            self.is_double_sided[i] = primitive.double_sided
            self.is_transmissive[i] = material.is_transmissive
            self.views[i] = node_list[i].mesh.views
            # A pass drawing one environment draws the instance of that environment of a per-environment instanced
            # primitive, and every instance of any other, which the culling below keeps to its environment
            if primitive.is_env_instanced and not primitive.envs.all():
                self.is_env_filtered[i] = True
                self.env_active[i, : len(primitive.envs)] = primitive.envs

            if primitive.is_floor:
                has_floor = True

            self.mode[i] = primitive.mode
            self.n_instances[i] = len(primitive.poses) if primitive.poses is not None else 1
            self.n_indices[i] = primitive.indices.size if primitive.indices is not None else -len(primitive.positions)
            self.inst_tint_buffer_id[i] = primitive.buffers_id.get("inst_tint", 0)
            self.inst_attr_start[i] = primitive._inst_attr_start

        # The transforms of the instances of every primitive, transposed as the shaders read them (see 'INST_M_LOC' in
        # renderer.py). Those of primitive i start at row 'instances_start[i]', with room up to 'instances_start[i + 1]'
        # for a number of instances that grows (see 'Primitive.max_instances'). They move together in one GL buffer,
        # which the vertex array of each primitive reads at its rows, so that the poses that changed upload at once (see
        # 'update_poses').
        self.instances_start = np.zeros(n + 1, np.int64)
        max_instances = [
            n_instances if primitive.max_instances is None else primitive.max_instances
            for primitive, n_instances in zip(primitive_list, self.n_instances)
        ]
        np.cumsum(max_instances, out=self.instances_start[1:])
        self.instances_pose = np.empty((self.instances_start[-1], 4, 4), np.float32)
        for i, primitive in enumerate(primitive_list):
            poses = np.eye(4)[np.newaxis] if primitive.poses is None else primitive.poses
            instance_start = self.instances_start[i]
            self.instances_pose[instance_start : instance_start + len(poses)] = poses.swapaxes(1, 2)
        # The primitives whose transforms changed since the last upload
        self.is_pose_changed = np.ones(n, np.bool_)
        if self.instances_buffer is not None:
            GL.glDeleteBuffers(1, [self.instances_buffer])
            self.instances_buffer = None
        if len(self.instances_pose):
            self.instances_buffer = GL.glGenBuffers(1)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.instances_buffer)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, self.instances_pose.nbytes, None, GL.GL_STREAM_DRAW)
            # Each transform spans 4 attribute locations, one column apiece
            for i in range(n):
                GL.glBindVertexArray(self.vao_id[i])
                for j in range(4):
                    location = self.inst_attr_start[i] + j
                    offset = ctypes.c_void_p(16 * FLOAT_SZ * int(self.instances_start[i]) + 4 * FLOAT_SZ * j)
                    GL.glEnableVertexAttribArray(location)
                    GL.glVertexAttribPointer(location, 4, GL.GL_FLOAT, GL.GL_FALSE, 16 * FLOAT_SZ, offset)
                    GL.glVertexAttribDivisor(location, 1)
            GL.glBindVertexArray(0)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

        # The grid pass moves an instance placed in one environment by the offset of that environment, and instance k of
        # an environment-instanced primitive by the offset of environment k (see 'mesh.vert')
        is_env_placed = self.env_row >= 0
        self.grid_offset_bounds[is_env_placed] = self.envs_offset[self.env_row[is_env_placed], np.newaxis]
        self.grid_offset_bounds[self.is_env_instanced] = (self.envs_offset.min(axis=0), self.envs_offset.max(axis=0))

        self.update_texture_layers([primitive_list[i] for i in np.flatnonzero(is_layered)])

        # Gate the per-env culling to scenes with heterogeneous variants or primitives standing in one environment
        self._has_env_filtered = bool(self.is_env_filtered.any() or (self.env_row >= 0).any())

        # The placed primitives are refreshed together, in groups of equal instance count so that their poses stack.
        # Their instance count is fixed by the buffers sized on it. A group without an instance has nothing to reduce.
        n_instances_placed = {}
        for i in np.flatnonzero(self.is_instance_placed):
            n_instances_placed.setdefault(len(primitive_list[i].poses), []).append(i)
        self._placed_groups = [
            PlacedGroup(np.array(idx), self.instances_start[idx, np.newaxis] + np.arange(n_instances))
            for n_instances, idx in n_instances_placed.items()
            if n_instances > 0
        ]
        self._update_instances()

    @contextlib.contextmanager
    def _culled(self, env_idx, view_proj=None, is_grid=False):
        """Zero the index count of the primitives that a pass leaves out while it runs, so that their draw is empty.

        These are the primitives absent from the environment drawn (heterogeneous variants, and those standing in
        another environment), those that the kind of view drawn leaves out (see 'view'), and, given the view-projection
        matrix of a camera, those whose bounds lie outside its view volume.
        """
        is_culled = (self.views & self.view) == 0
        if view_proj is not None:
            is_culled |= is_outside_view(self.corners[int(is_grid)], view_proj)
        if env_idx >= 0 and self._has_env_filtered:
            is_culled |= (self.env_row >= 0) & (self.env_row != env_idx)
            # Only the env filtered primitives carry one visibility per environment. Primitives standing in a single
            # environment (env_row) alone may leave 'env_active' narrower than the rendered environments.
            if self.is_env_filtered.any():
                is_culled[self.is_env_filtered] |= ~self.env_active[self.is_env_filtered, env_idx]
        if not is_culled.any():
            yield
            return
        n_indices_culled = self.n_indices[is_culled].copy()
        self.n_indices[is_culled] = 0
        try:
            yield
        finally:
            self.n_indices[is_culled] = n_indices_culled

    def load_programs(self, renderer, flags, program_flags):
        """Return the programs of a pass, resolved once per set of flags and per set of shadows to draw."""
        # The arrays of shadow maps that a program declares follow the shadow slots of the lights (see 'set_light')
        n_shadow_slots = tuple(self.n_shadow_slots.tolist())
        has_transparent_caster = bool((self.is_transparent & ~self.is_marker).any())
        programs_key = (flags, program_flags, n_shadow_slots, has_transparent_caster)
        if programs_key not in self.programs:
            program_ids = np.zeros_like(self.vao_id)
            uniforms_loc = np.zeros((len(self.vao_id), len(UNIFORMS_NAME)), np.int32)
            for i, primitive in enumerate(self.primitive_list):
                prim_flags = flags
                # Markers are excluded from scene bounds, so shadow maps may not cover them. Disable shadow
                # reception while keeping full lighting.
                if self.is_marker[i]:
                    prim_flags &= ~RenderFlags.SHADOWS_ALL
                # A single floor mirrors the scene, the one the reflection is set up for (see 'reflection_mat')
                if not self.is_reflective_floor[i]:
                    prim_flags &= ~RenderFlags.REFLECTIVE_FLOOR
                program = renderer._get_primitive_program(
                    primitive, prim_flags, program_flags, n_shadow_slots, has_transparent_caster
                )
                program_ids[i] = program._program_id
                uniforms_loc[i] = program.uniforms_loc
            self.programs[programs_key] = PassPrograms(program_ids, uniforms_loc)
        return self.programs[programs_key]

    def gen_func_ptr(self):
        """Compile the passes of the renderer, once, with the OpenGL functions of the current context."""
        if self.gl is not None:
            return
        self.gl = GLWrapper()

        IS_OPENGL_42_AVAILABLE = "glDrawElementsInstancedBaseInstance" in self.gl.gl_funcs

        @nb.jit(
            nb.none(
                nb.int32,
                nb.int32,
                nb.int32,
                nb.int32,
                nb.int64,
                nb.int32,
                nb.int32,
                nb.int32,
                nb.int32,
                nb.boolean,
                self.gl.wrapper_type,
            ),
            cache=True,
        )
        def draw_instances(
            mode,
            n_indices,
            n_instances,
            k,
            instance_start,
            inst_attr_start,
            instances_buffer,
            env_offset_buffer,
            inst_tint_buffer_id,
            is_env_instanced,
            gl,
        ):
            """Draw the instance k of the primitive whose vertex array is bound, or all of them for k = -1.

            A positive index count draws the indices, a negative one that many vertices in order.
            """
            if k < 0:
                if n_indices > 0:
                    gl.glDrawElementsInstanced(mode, n_indices, GL_UNSIGNED_INT, address_to_ptr(0), n_instances)
                else:
                    gl.glDrawArraysInstanced(mode, 0, -n_indices, n_instances)
            elif IS_OPENGL_42_AVAILABLE:
                if n_indices > 0:
                    gl.glDrawElementsInstancedBaseInstance(mode, n_indices, GL_UNSIGNED_INT, address_to_ptr(0), 1, k)
                else:
                    gl.glDrawArraysInstancedBaseInstance(mode, 0, -n_indices, 1, k)
            else:
                # OpenGL 4.1 draws no instance but the first, so the instance attributes start at instance k for the
                # draw, and at the first one again afterwards, the state of the vertex array being shared by every draw
                for i_rebase in range(2):
                    k_attr = k if i_rebase == 0 else 0
                    gl.glBindBuffer(GL_ARRAY_BUFFER, instances_buffer)
                    for j in range(4):
                        offset = (instance_start + k_attr) * 64 + j * 16
                        gl.glVertexAttribPointer(inst_attr_start + j, 4, GL_FLOAT, 0, 64, address_to_ptr(offset))
                    if is_env_instanced:
                        gl.glBindBuffer(GL_ARRAY_BUFFER, env_offset_buffer)
                        gl.glVertexAttribPointer(
                            inst_attr_start + 4, 4, GL_FLOAT, 0, 16, address_to_ptr((1 + k_attr) * 16)
                        )
                    if inst_tint_buffer_id:
                        gl.glBindBuffer(GL_ARRAY_BUFFER, inst_tint_buffer_id)
                        gl.glVertexAttribPointer(inst_attr_start + 5, 4, GL_FLOAT, 0, 16, address_to_ptr(k_attr * 16))
                    if i_rebase == 0:
                        if n_indices > 0:
                            gl.glDrawElementsInstanced(mode, n_indices, GL_UNSIGNED_INT, address_to_ptr(0), 1)
                        else:
                            gl.glDrawArraysInstanced(mode, 0, -n_indices, 1)

        @nb.jit(
            nb.none(
                nb.int32[:],
                nb.int32[:],
                nb.int32[:, :],
                nb.float32[:, :, :],
                nb.int32[:],
                nb.int32[:, :],
                nb.float32[:, :],
                nb.float32[:],
                nb.float32[:],
                nb.float32[:, :],
                nb.float32[:],
                nb.float32[:],
                nb.boolean[:],
                nb.boolean[:],
                nb.boolean[:],
                nb.boolean[:],
                nb.boolean[:],
                nb.boolean[:],
                nb.boolean[:],
                nb.boolean[:],
                nb.int32[:],
                nb.int32[:],
                nb.int32[:],
                nb.int32[:],
                nb.int32[:],
                nb.int32[:],
                nb.float32[:, :],
                nb.float32[:, :, :, :],
                nb.int32[:],
                nb.int32,
                nb.float32[:],
                nb.float32[:, :],
                nb.float32[:, :],
                nb.float32[:],
                nb.int32,
                nb.float32[:, :],
                nb.float32[:, :],
                nb.int32,
                nb.int32,
                nb.float32[:],
                nb.int32,
                nb.int64[:],
                nb.int32[:],
                nb.int32[:],
                nb.boolean[:, :],
                nb.int32,
                nb.int32[:],
                nb.float32,
                nb.int32,
                nb.boolean[:],
                nb.int32,
                nb.int32,
                nb.float32[:, :, :],
                nb.int32[:],
                nb.float32[:],
                self.gl.wrapper_type,
            ),
            cache=True,
        )
        def forward_pass(
            vao_id,
            program_id,
            uniforms_loc,
            pose,
            tex_flags,
            textures,
            base_color_factor,
            metallic_factor,
            roughness_factor,
            emissive_factor,
            transmission_factor,
            ior,
            is_blended,
            is_wireframe,
            is_reflective_floor,
            is_marker,
            is_env_filtered,
            is_transmissive,
            is_double_sided,
            is_transparent,
            mode,
            n_instances,
            n_indices,
            lights_type,
            shadow_map,
            transmittance_map,
            lights_center,
            light_matrix,
            lights_shadow_slot,
            lights_tex,
            ambient_light,
            mat_V,
            mat_P,
            cam_pos,
            flags,
            color_list,
            reflection_mat,
            floor_tex,
            placeholder_tex,
            screen_size,
            env_idx,
            instances_start,
            inst_tint_buffer_id,
            inst_attr_start,
            env_active,
            n_transparent,
            draw_order,
            env_offset_scale,
            debug_view,
            is_env_instanced,
            instances_buffer,
            env_offset_buffer,
            texture_layers,
            texture_layers_idx,
            normal_magnitude,
            gl,
        ):
            # A pass drawing the normals draws them alone, as lines of a single color (see vertex_normals.geom)
            is_normal_pass = flags & RenderFlags_NORMALS
            is_rgba = not (flags & RenderFlags_DEPTH_ONLY or flags & RenderFlags_SEG or is_normal_pass)
            # A pass of the color image shades the surfaces with their material and the lights
            is_shaded = is_rgba and not flags & RenderFlags_NORMAL

            # Every sampler left unset reads unit 0, which holds a placeholder until a material binds a texture there
            # (see bind_lighting). This also unbinds the mirror image that a floor pass draws into.
            gl.glActiveTexture(GL_TEXTURE0)
            gl.glBindTexture(GL_TEXTURE_2D, placeholder_tex)

            # A reflection reverses winding. Keep culling and gl_FrontFacing consistent in the mirror.
            is_reflected = np.linalg.det(reflection_mat) < 0
            if is_reflected:
                gl.glFrontFace(GL_CW)
            last_pid = -1
            lighting_texture = 0

            # A single depth per draw cannot order nested surfaces. Test translucent faces against opaque depth and
            # defer their own depth writes until all colours have blended.
            if not is_shaded or n_transparent < 2:
                n_transparent = 0
            n_color = len(draw_order)
            n_depth = n_transparent if flags & RenderFlags_RET_DEPTH or debug_view else 0
            for i_draw in range(n_color + n_depth):
                if i_draw == n_color:
                    gl.glDepthMask(GL_TRUE)
                    gl.glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE)
                i_p = draw_order[i_draw if i_draw < n_color else i_draw - n_depth]
                # Only render markers on the main graphical window, while skipping plane-reflection. A primitive this
                # pass hides has no index to draw, and its state setup costs the driver as much as a draw.
                if (
                    n_indices[i_p] == 0
                    or ((is_reflective_floor[i_p] or is_marker[i_p]) and flags & RenderFlags_SKIP_FLOOR)
                    or (
                        is_marker[i_p]
                        and (not is_rgba or (flags & RenderFlags_OFFSCREEN and _DISABLE_OFFSCREEN_MARKERS))
                    )
                ):
                    continue

                is_wireframe_drawn = is_wireframe[i_p] and not flags & RenderFlags_ALL_SOLID
                if flags & RenderFlags_FLIP_WIREFRAME:
                    is_wireframe_drawn = not is_wireframe_drawn
                is_wireframe_drawn = is_wireframe_drawn or flags & RenderFlags_ALL_WIREFRAME

                # Shared wireframe edges need depth writes so adjacent triangles blend each edge only once.
                if n_color - n_transparent <= i_draw < n_color:
                    gl.glDepthMask(GL_TRUE if is_wireframe_drawn else GL_FALSE)
                elif i_draw >= n_color and is_wireframe_drawn:
                    continue

                pid = program_id[i_p]
                if pid != last_pid:
                    gl.glUseProgram(pid)
                    if is_shaded:
                        # The programs of the markers receive no shadow (see 'load_programs')
                        light_flags = flags
                        if is_marker[i_p]:
                            light_flags &= ~RenderFlags_SHADOWS_ALL
                        lighting_texture = bind_lighting(
                            uniforms_loc[i_p],
                            light_flags,
                            lights_type,
                            shadow_map,
                            transmittance_map,
                            lights_center,
                            light_matrix,
                            lights_shadow_slot,
                            lights_tex,
                            ambient_light,
                            env_idx,
                            gl,
                        )
                        set_uniform_3fv(uniforms_loc[i_p, U_CAM_POS], cam_pos, gl)
                        set_uniform_matrix_4fv(uniforms_loc[i_p, U_REFLECTION_MAT], reflection_mat, gl)
                        # The instance tints show in the debug views alone (see 'Primitive.inst_tints')
                        if inst_tint_buffer_id[i_p]:
                            gl.glUniform1i(uniforms_loc[i_p, U_DEBUG_VIEW], debug_view)

                    set_uniform_matrix_4fv(uniforms_loc[i_p, U_V], mat_V, gl)
                    set_uniform_matrix_4fv(uniforms_loc[i_p, U_P], mat_P, gl)
                    gl.glUniform1f(uniforms_loc[i_p, U_ENV_OFFSET_SCALE], env_offset_scale)

                    last_pid = pid

                active_texture = lighting_texture

                # The program of a reflective floor samples the mirror image (see REFLECTIVE_FLOOR in renderer.py)
                if flags & RenderFlags_REFLECTIVE_FLOOR and is_reflective_floor[i_p]:
                    gl.glActiveTexture(GL_TEXTURE0 + active_texture)
                    gl.glBindTexture(GL_TEXTURE_2D, floor_tex)
                    gl.glUniform1i(uniforms_loc[i_p, U_FLOOR_TEX], active_texture)
                    gl.glUniform2f(uniforms_loc[i_p, U_SCREEN_SIZE], screen_size[0], screen_size[1])
                    active_texture += 1

                set_uniform_matrix_4fv(uniforms_loc[i_p, U_M], pose[i_p], gl)
                if is_normal_pass:
                    gl.glUniform1f(uniforms_loc[i_p, U_NORMAL_MAGNITUDE], normal_magnitude[i_p])
                gl.glBindVertexArray(vao_id[i_p])

                if is_shaded:
                    tf = tex_flags[i_p]
                    # An unset sampler reads unit 0. Keep texture arrays off unit 0, since a sampler2D and a
                    # sampler2DArray reading one unit make the draw invalid.
                    if tf >> 8 and active_texture == 0:
                        active_texture = 1
                    for i in range(textures.shape[1]):
                        if tf & (1 << i):
                            gl.glActiveTexture(GL_TEXTURE0 + active_texture)
                            is_array = tf & (1 << (i + 8))
                            gl.glBindTexture(GL_TEXTURE_2D_ARRAY if is_array else GL_TEXTURE_2D, textures[i_p, i])
                            gl.glUniform1i(uniforms_loc[i_p, U_MATERIAL_TEXTURES + i], active_texture)
                            active_texture += 1

                    set_uniform_4fv(uniforms_loc[i_p, U_MATERIAL_BASE_COLOR_FACTOR], base_color_factor[i_p], gl)
                    gl.glUniform1f(uniforms_loc[i_p, U_MATERIAL_METALLIC_FACTOR], metallic_factor[i_p])
                    gl.glUniform1f(uniforms_loc[i_p, U_MATERIAL_ROUGHNESS_FACTOR], roughness_factor[i_p])
                    set_uniform_3fv(uniforms_loc[i_p, U_MATERIAL_EMISSIVE_FACTOR], emissive_factor[i_p], gl)
                    gl.glUniform1f(uniforms_loc[i_p, U_MATERIAL_TRANSMISSION_FACTOR], transmission_factor[i_p])
                    gl.glUniform1f(uniforms_loc[i_p, U_MATERIAL_IOR], ior[i_p])

                    if is_transmissive[i_p]:
                        # A transmissive material adds the light it reflects to the background, which its second output
                        # attenuates by the light it lets through (see 'frag_transmittance' in mesh.frag)
                        gl.glEnable(GL_BLEND)
                        gl.glBlendFunc(GL_ONE, GL_SRC1_COLOR)
                    elif is_blended[i_p]:
                        # Blending is enabled where needed alone, since it makes the results of Nvidia GPUs
                        # non-deterministic
                        gl.glEnable(GL_BLEND)
                        # The alpha accumulates the coverage of the fragments, which the mirror image of a floor reads
                        # (see REFLECTIVE_FLOOR in mesh.frag)
                        gl.glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA)
                    else:
                        gl.glDisable(GL_BLEND)

                    if is_wireframe_drawn:
                        gl.glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
                        # The edges are pulled toward the camera, so that edges drawn over the faces of the same mesh
                        # win the depth test against them rather than fighting it
                        gl.glEnable(GL_POLYGON_OFFSET_LINE)
                        gl.glPolygonOffset(-1.0, -1.0)
                    else:
                        gl.glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
                        gl.glDisable(GL_POLYGON_OFFSET_LINE)
                else:
                    gl.glDisable(GL_BLEND)
                    gl.glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
                    gl.glDisable(GL_POLYGON_OFFSET_LINE)

                gl.glDisable(GL_PROGRAM_POINT_SIZE)

                if flags & RenderFlags_SEG:
                    if color_list[i_p, 0] < -1:
                        gl.glBindVertexArray(0)
                        continue
                    set_uniform_3fv(uniforms_loc[i_p, U_COLOR], color_list[i_p], gl)

                # A texture array is sampled at the layer of the environment drawn
                i_layers = texture_layers_idx[i_p]
                is_layer_set = i_layers >= 0 and is_shaded
                if is_layer_set and env_idx >= 0:
                    set_texture_layers(uniforms_loc[i_p], tex_flags[i_p], texture_layers[i_layers, env_idx], gl)

                # Blend the far wall before the near one. Emitting both windings per triangle instead makes
                # a translucent shell's color depend on which triangle the mesh happens to list first.
                draw_both = is_double_sided[i_p] or (is_rgba and is_transmissive[i_p])
                separate_faces = draw_both and is_shaded and is_transparent[i_p] and i_draw < n_color
                if draw_both and not separate_faces:
                    gl.glDisable(GL_CULL_FACE)
                else:
                    gl.glEnable(GL_CULL_FACE)
                for i_face_pass in range(2 if separate_faces else 1):
                    gl.glCullFace(GL_FRONT if separate_faces and i_face_pass == 0 else GL_BACK)
                    if (is_env_filtered[i_p] or is_layer_set) and env_idx == -1:
                        # Combined draw-all of a heterogeneous variant: draw only the environments it is active in,
                        # otherwise the variant would be drawn in every environment's instance. A primitive sampling a
                        # texture array is drawn one environment at a time too, each at its own layer.
                        for k in range(n_instances[i_p]):
                            if not env_active[i_p, k]:
                                continue
                            if is_layer_set:
                                set_texture_layers(uniforms_loc[i_p], tex_flags[i_p], texture_layers[i_layers, k], gl)
                            draw_instances(
                                mode[i_p],
                                n_indices[i_p],
                                n_instances[i_p],
                                k,
                                instances_start[i_p],
                                inst_attr_start[i_p],
                                instances_buffer,
                                env_offset_buffer,
                                inst_tint_buffer_id[i_p],
                                is_env_instanced[i_p],
                                gl,
                            )
                    else:
                        draw_instances(
                            mode[i_p],
                            n_indices[i_p],
                            n_instances[i_p],
                            env_idx if is_env_instanced[i_p] else -1,
                            instances_start[i_p],
                            inst_attr_start[i_p],
                            instances_buffer,
                            env_offset_buffer,
                            inst_tint_buffer_id[i_p],
                            is_env_instanced[i_p],
                            gl,
                        )

                gl.glBindVertexArray(0)
            if is_reflected:
                gl.glFrontFace(GL_CCW)
            if n_depth:
                gl.glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE)
            elif n_transparent:
                gl.glDepthMask(GL_TRUE)
            gl.glUseProgram(0)
            gl.glFlush()

        @nb.jit(
            nb.none(
                nb.int32[:],
                nb.int32[:],
                nb.int32[:, :],
                nb.float32[:, :, :],
                nb.int32[:],
                nb.int32[:],
                nb.int32[:],
                nb.int32,
                nb.float32[:],
                nb.float32[:, :, :],
                nb.boolean,
                nb.boolean[:],
                nb.boolean[:],
                nb.boolean[:],
                nb.int32,
                nb.int64[:],
                nb.int32[:],
                nb.int32[:],
                nb.boolean[:, :],
                nb.float32,
                nb.boolean[:],
                nb.int32,
                nb.int32,
                nb.int32,
                nb.boolean[:],
                nb.int32,
                nb.int32[:],
                nb.int32[:, :],
                nb.float32[:, :],
                nb.float32[:],
                nb.float32[:],
                nb.float32[:, :, :],
                nb.int32[:],
                self.gl.wrapper_type,
            ),
            cache=True,
        )
        def shadow_mapping_pass(
            vao_id,
            program_id,
            uniforms_loc,
            pose,
            mode,
            n_instances,
            n_indices,
            i_light,
            light_center,
            light_matrix,
            is_transmittance,
            is_marker,
            is_transparent,
            is_env_filtered,
            env_idx,
            instances_start,
            inst_attr_start,
            inst_tint_buffer_id,
            env_active,
            env_offset_scale,
            is_env_instanced,
            instances_buffer,
            env_offset_buffer,
            lights_tex,
            is_env_shared,
            n_tiled_envs,
            tex_flags,
            textures,
            base_color_factor,
            transmission_factor,
            ior,
            texture_layers,
            texture_layers_idx,
            gl,
        ):
            # The material textures take the texture unit 0 (see 'bind_lighting')
            gl.glActiveTexture(GL_TEXTURE0 + 1)
            gl.glBindTexture(GL_TEXTURE_BUFFER, lights_tex)
            last_pid = -1
            for i_p in range(len(vao_id)):
                # Markers cast no shadow, and culled or empty primitives skip state setup
                if is_marker[i_p] or n_indices[i_p] == 0 or n_instances[i_p] == 0:
                    continue
                # The transmittance map holds the transparent surfaces alone (see '_shadow_mapping_pass' in renderer.py)
                if is_transmittance and not is_transparent[i_p]:
                    continue

                pid = program_id[i_p]
                if pid != last_pid:
                    gl.glUseProgram(pid)

                    gl.glUniform1i(uniforms_loc[i_p, U_LIGHTS_TEX], 1)
                    gl.glUniform1i(uniforms_loc[i_p, U_LIGHTS_ROW], max(env_idx, 0))
                    gl.glUniform1i(uniforms_loc[i_p, U_LIGHT_IDX], i_light)
                    set_uniform_3fv(uniforms_loc[i_p, U_LIGHT_CENTER], light_center, gl)
                    set_uniform_matrix_4fv(uniforms_loc[i_p, U_LIGHT_MATRIX], light_matrix, gl)
                    gl.glUniform1f(uniforms_loc[i_p, U_ENV_OFFSET_SCALE], env_offset_scale)

                    last_pid = pid

                set_uniform_matrix_4fv(uniforms_loc[i_p, U_M], pose[i_p], gl)
                gl.glBindVertexArray(vao_id[i_p])

                # A transparent surface casts a shadow as dark as it is opaque (see mesh_depth.frag), and so does a
                # texture array whatever the layer shown (see TRANSPARENT_SHADOW in renderer.py). A texture array is
                # sampled at the layer of the environment drawn.
                i_layers = texture_layers_idx[i_p]
                is_layer_set = False
                tf = tex_flags[i_p]
                if is_transparent[i_p] or tf & (TexFlags_BASE_COLOR << 8):
                    set_uniform_4fv(uniforms_loc[i_p, U_BASE_COLOR_FACTOR], base_color_factor[i_p], gl)
                    gl.glUniform1f(uniforms_loc[i_p, U_TRANSMISSION_FACTOR], transmission_factor[i_p])
                    if is_transmittance:
                        gl.glUniform1f(uniforms_loc[i_p, U_IOR], ior[i_p])
                    if tf & TexFlags_BASE_COLOR:
                        gl.glActiveTexture(GL_TEXTURE0)
                        gl.glBindTexture(
                            GL_TEXTURE_2D_ARRAY if tf & (TexFlags_BASE_COLOR << 8) else GL_TEXTURE_2D, textures[i_p, 2]
                        )
                        gl.glUniform1i(uniforms_loc[i_p, U_BASE_COLOR_TEXTURE], 0)
                        is_layer_set = i_layers >= 0
                        if is_layer_set:
                            layer = texture_layers[i_layers, max(env_idx, 0), 0]
                            gl.glUniform1f(uniforms_loc[i_p, U_BASE_COLOR_LAYER], layer)

                # Both faces of a transparent surface filter the light, and blend into the transmittance map
                if is_transmittance:
                    gl.glDisable(GL_CULL_FACE)
                    gl.glEnable(GL_BLEND)
                else:
                    gl.glEnable(GL_CULL_FACE)
                    gl.glCullFace(GL_BACK)
                    gl.glDisable(GL_BLEND)
                gl.glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
                gl.glDisable(GL_POLYGON_OFFSET_LINE)
                gl.glDisable(GL_PROGRAM_POINT_SIZE)

                if n_tiled_envs > 0 and is_env_shared[i_p]:
                    # Draw each instance once in the tile of every environment, by holding its attributes over as many
                    # instances (see the row of the environment in mesh_depth.vert)
                    for j in range(5):
                        n_repeats = n_tiled_envs if j < 4 else n_tiled_envs * n_instances[i_p]
                        gl.glVertexAttribDivisor(inst_attr_start[i_p] + j, n_repeats)
                    draw_instances(
                        mode[i_p],
                        n_indices[i_p],
                        n_instances[i_p] * n_tiled_envs,
                        -1,
                        instances_start[i_p],
                        inst_attr_start[i_p],
                        instances_buffer,
                        env_offset_buffer,
                        inst_tint_buffer_id[i_p],
                        is_env_instanced[i_p],
                        gl,
                    )
                    # Every instance reads the same environment, those that the primitive gains later included
                    for j in range(5):
                        gl.glVertexAttribDivisor(inst_attr_start[i_p] + j, 1 if j < 4 else np.iinfo(np.int32).max)
                elif (is_env_filtered[i_p] or is_layer_set) and env_idx == -1:
                    # Combined draw-all of a heterogeneous variant: shadow only the environments it is active in,
                    # otherwise the variant would cast a shadow in every environment's instance. A primitive sampling a
                    # texture array casts the shadow of one environment at a time, each at its own layer.
                    for k in range(n_instances[i_p]):
                        if not env_active[i_p, k]:
                            continue
                        if is_layer_set:
                            gl.glUniform1f(uniforms_loc[i_p, U_BASE_COLOR_LAYER], texture_layers[i_layers, k, 0])
                        draw_instances(
                            mode[i_p],
                            n_indices[i_p],
                            n_instances[i_p],
                            k,
                            instances_start[i_p],
                            inst_attr_start[i_p],
                            instances_buffer,
                            env_offset_buffer,
                            inst_tint_buffer_id[i_p],
                            is_env_instanced[i_p],
                            gl,
                        )
                else:
                    draw_instances(
                        mode[i_p],
                        n_indices[i_p],
                        n_instances[i_p],
                        env_idx if is_env_instanced[i_p] else -1,
                        instances_start[i_p],
                        inst_attr_start[i_p],
                        instances_buffer,
                        env_offset_buffer,
                        inst_tint_buffer_id[i_p],
                        is_env_instanced[i_p],
                        gl,
                    )

                gl.glBindVertexArray(0)
            gl.glUseProgram(0)
            gl.glFlush()

        @nb.jit(
            nb.none(
                nb.int32,
                nb.int32,
                nb.float32,
                nb.float32,
                nb.float32[:, ::1],
                nb.float32[:, ::1],
                self.gl.wrapper_type,
            ),
            cache=True,
            error_model="numpy",
        )
        def read_depth_buf(width, height, z_near, z_far, scratch, out, gl):
            gl.glReadPixels(0, 0, width, height, GL_DEPTH_COMPONENT, GL_FLOAT, address_to_ptr(scratch.ctypes.data))
            if z_far < 0.0:
                for y in range(height):
                    src_y = height - 1 - y
                    for x in range(width):
                        out[y, x] = z_near / (np.float32(1.0) - scratch[src_y, x])
            else:
                nf = z_near * z_far
                diff = z_far - z_near
                for y in range(height):
                    src_y = height - 1 - y
                    for x in range(width):
                        out[y, x] = nf / (z_far - scratch[src_y, x] * diff)

        @nb.jit(nb.uint8[:, :, :](nb.int32, nb.int32, self.gl.wrapper_type), cache=True)
        def read_color_buf(width, height, gl):
            # Drivers copy RGBA pixels as they are stored, while reading RGB converts each pixel
            buf = np.empty((height, width, 4), np.uint8)
            gl.glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, address_to_ptr(buf.ctypes.data))
            return buf[::-1, :, :3]

        @nb.jit(
            nb.none(nb.int32, nb.int32, nb.uint8[:, :, ::1], nb.uint8[:, :, ::1], self.gl.wrapper_type),
            cache=True,
        )
        def read_color_buf_into(width, height, scratch, out, gl):
            gl.glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, address_to_ptr(scratch.ctypes.data))
            for y in range(height):
                src_y = height - 1 - y
                for x in range(width):
                    out[y, x, 0] = scratch[src_y, x, 0]
                    out[y, x, 1] = scratch[src_y, x, 1]
                    out[y, x, 2] = scratch[src_y, x, 2]

        @nb.jit(nb.none(nb.int64[:, :], self.gl.wrapper_type), cache=True)
        def update_buffer(updates, gl):
            """Write ranges of GL buffers, given per row as the buffer, the byte offset and size of the range, the
            address of the data and the byte size of the buffer, -1 for a buffer to skip.

            A write of a whole buffer allocates it anew first, so that the driver does not wait for the draws still
            reading its previous content.
            """
            for i in range(updates.shape[0]):
                buffer_id = updates[i, 0]
                offset = updates[i, 1]
                size = updates[i, 2]
                buffer_size = updates[i, 4]
                if buffer_id >= 0:
                    gl.glBindBuffer(GL_ARRAY_BUFFER, buffer_id)
                    if offset == 0 and size == buffer_size:
                        gl.glBufferData(
                            GL_ARRAY_BUFFER,
                            buffer_size,
                            address_to_ptr(updates[i, 3] if size > 0 else 0),
                            GL_STREAM_DRAW,
                        )
                    elif size > 0:
                        gl.glBufferSubData(GL_ARRAY_BUFFER, offset, size, address_to_ptr(updates[i, 3]))
            gl.glBindBuffer(GL_ARRAY_BUFFER, 0)

        self._forward_pass = forward_pass
        self._shadow_mapping_pass = shadow_mapping_pass
        self._read_depth_buf = read_depth_buf
        self._read_color_buf = read_color_buf
        self._read_color_buf_into = read_color_buf_into
        self._update_buffer_fn = update_buffer

    def forward_pass(
        self,
        renderer,
        V,
        P,
        cam_pos,
        flags,
        program_flags,
        screen_size,
        color_list=None,
        reflection_mat=np.identity(4, np.float32),
        floor_tex=0,
        env_idx=-1,
        markers_only=False,
    ):
        programs = self.load_programs(renderer, flags, program_flags)
        self.gen_func_ptr()
        if self._placeholder_texture is None:
            self._placeholder_texture = Texture(
                source=np.full((1, 1, 4), 255, np.uint8), source_channels=TexChannels.RGBA
            )
            self._placeholder_texture._add_to_context()
        # The primitives a pass leaves out have their index count set to 0 for the pass, so that no draw call renders
        # them: the markers for the cameras that skip them, everything but the markers for the X-ray pass, and the
        # primitives without normals for the pass drawing the normals.
        is_hidden = np.zeros_like(self.is_marker)
        if flags & RenderFlags.SKIP_MARKERS:
            is_hidden |= self.is_marker
        if markers_only:
            is_hidden |= ~self.is_marker
        # The normals drawn span 5% of the diagonal of the bounding box of their primitive
        normal_magnitude = np.empty(0, np.float32)
        if flags & RenderFlags_NORMALS:
            is_hidden |= [not primitive.buf_flags & BufFlags.NORMAL for primitive in self.primitive_list]
            normal_magnitude = np.array([0.05 * primitive.scale for primitive in self.primitive_list], np.float32)
        n_indices_hidden = self.n_indices[is_hidden].copy()
        self.n_indices[is_hidden] = 0

        # The floor pass mirrors the scene through the view matrix itself, so that every pass positions its vertices
        # with the same expression (see 'invariant' in mesh.vert). The mirror reverses which of two meshes lies behind
        # the other, so the depth row carries it too.
        V = V @ reflection_mat
        # A long surface can lie behind another primitive even when its centre is nearer the camera, as for a
        # floor under a box. Sort translucent primitives by their farthest bound. Negating the view axis sorts
        # opaque ones nearest first for early depth rejection. Intersecting surfaces still share one key per draw.
        if env_idx < 0:
            depths = self.corners[int(not is_env_pass(flags))] @ V[2, :3]
            depths[~self.is_transparent] *= -1
            sort_depth = depths.min(axis=1)
        else:
            # Project the bounds of this environment's instance alone. Instance poses are transposed for OpenGL.
            view_rows = V[2] @ self.pose
            placed = self.is_env_instanced & (self.n_instances > 1)
            rows = self.instances_start[:-1][placed] + env_idx
            view_rows[placed] = np.einsum("nij,nj->ni", self.instances_pose[rows], view_rows[placed])
            bounds = np.where(placed[:, None, None], self.bounds_geom, self.instance_bounds)
            view_rows[~self.is_transparent] *= -1
            axes = view_rows[:, :3]
            corner = np.where(axes >= 0, bounds[:, 0], bounds[:, 1])
            sort_depth = np.einsum("ij,ij->i", axes, corner) + view_rows[:, 3]
        draw_order = np.lexsort((sort_depth, self.is_transparent)).astype(np.int32)

        with self._culled(env_idx, P @ V, not is_env_pass(flags)):
            self._forward_pass(
                self.vao_id,
                *programs,
                self.pose,
                self.tex_flags,
                self.textures,
                self.base_color_factor,
                self.metallic_factor,
                self.roughness_factor,
                self.emissive_factor,
                self.transmission_factor,
                self.ior,
                self.is_blended,
                self.is_wireframe,
                self.is_reflective_floor,
                self.is_marker,
                self.is_env_filtered,
                self.is_transmissive,
                self.is_double_sided,
                self.is_transparent,
                self.mode,
                self.n_instances,
                self.n_indices,
                self.lights_type,
                self.shadow_map,
                self.transmittance_map,
                self.lights_center,
                self.lights_matrix[max(env_idx, 0)],
                self.lights_shadow_slot,
                self.lights_tex,
                self.ambient_light,
                np.ascontiguousarray(V, dtype=np.float32),
                np.ascontiguousarray(P, dtype=np.float32),
                np.ascontiguousarray(cam_pos, dtype=np.float32),
                flags,
                color_list if flags & RenderFlags.SEG else np.empty((0, 3), np.float32),
                reflection_mat,
                floor_tex,
                self._placeholder_texture._texid,
                screen_size,
                env_idx,
                self.instances_start,
                self.inst_tint_buffer_id,
                self.inst_attr_start,
                self.env_active,
                0 if markers_only else np.count_nonzero(self.is_transparent),
                draw_order,
                0.0 if is_env_pass(flags) else 1.0,
                int(self.view == ViewFlags.DEBUG),
                self.is_env_instanced,
                self.instances_buffer if self.instances_buffer is not None else 0,
                self.env_offset_buffer if self.env_offset_buffer is not None else 0,
                self.texture_layers,
                self.texture_layers_idx,
                normal_magnitude,
                self.gl.wrapper_instance,
            )
        self.n_indices[is_hidden] = n_indices_hidden

    def shadow_mapping_pass(self, renderer, light_node, flags, env_idx=-1, is_transmittance=False):
        """Render the shadow maps of a light, or its transmittance maps (see mesh_depth.frag for what they hold).

        Parameters
        ----------
        renderer : Renderer
            The renderer whose shader programs draw the pass.
        light_node : Node
            The node of the light, among the lights of the last 'set_light'.
        flags : int
            The render flags of the pass.
        env_idx : int, optional
            The environment drawn, -1 for all of them. Defaults to -1.
        is_transmittance : bool, optional
            Whether the pass renders the transmittance maps of the light rather than its shadow maps. Defaults to False.
        """
        light = light_node.light
        i_shadowed = self.shadowed_idx_by_node[light_node]
        is_point = light.light_type == LightType.POINT
        program_flags = ProgramFlags.POINT_SHADOW if is_point else ProgramFlags.SHADOW
        if light.light_type == LightType.SPOT:
            program_flags |= ProgramFlags.SPOT_SHADOW
        if is_transmittance:
            program_flags |= ProgramFlags.TRANSMITTANCE
        programs = self.load_programs(renderer, flags, program_flags)
        self.gen_func_ptr()
        size = (light.transmittance_texture if is_transmittance else light.shadow_texture).height
        # A single draw covers the six faces of the cube map of a point light (see point_shadow.geom)
        n_matrices = 7 if is_point else 1
        is_grid = not is_env_pass(flags)
        # The planes that cut the primitives at the edges of the tile of their environment (see mesh_depth.vert)
        is_tiled = self.lights_n_tiles[i_shadowed] > 1
        if is_tiled:
            for i in range(4):
                GL.glEnable(GL.GL_CLIP_DISTANCE0 + i)
        try:
            # The transform from the scene to the frame of a spot light, whose maps each see a part of the objects. The
            # tiles of a map see them from several poses.
            view = None
            if light.light_type == LightType.SPOT and not is_tiled:
                is_pose_shared = self._lights_grid_n_tiles[i_shadowed] == 1
                pose = light.poses[0 if is_pose_shared else max(env_idx, 0)].copy()
                pose[:3, 3] = light.poses[max(env_idx, 0), :3, 3]
                if is_grid:
                    pose[:3, 3] += self.envs_offset[0]
                view = gu.inv_T(pose)
            for i_map in range(light.n_shadow_maps):
                matrices = self.lights_matrix[max(env_idx, 0), i_shadowed, i_map : i_map + n_matrices]
                # A single map may stand for all of them (see 'set_light')
                if not matrices.any():
                    continue
                view_proj = matrices[0] @ view if view is not None else None
                with self._culled(env_idx, view_proj, is_grid):
                    GL.glViewport(i_map * size, 0, size, size)
                    self._shadow_mapping_pass(
                        self.vao_id,
                        *programs,
                        self.pose,
                        self.mode,
                        self.n_instances,
                        self.n_indices,
                        self.lights_idx[i_shadowed],
                        self.lights_center[i_shadowed],
                        matrices,
                        is_transmittance,
                        self.is_marker,
                        self.is_transparent,
                        self.is_env_filtered,
                        env_idx,
                        self.instances_start,
                        self.inst_attr_start,
                        self.inst_tint_buffer_id,
                        self.env_active,
                        1.0 if is_grid else 0.0,
                        self.is_env_instanced,
                        self.instances_buffer if self.instances_buffer is not None else 0,
                        self.env_offset_buffer if self.env_offset_buffer is not None else 0,
                        self.lights_tex,
                        (self.env_row < 0) & ~self.is_env_instanced,
                        len(self.envs_offset) if is_tiled else 0,
                        self.tex_flags,
                        self.textures,
                        self.base_color_factor,
                        self.transmission_factor,
                        self.ior,
                        self.texture_layers,
                        self.texture_layers_idx,
                        self.gl.wrapper_instance,
                    )
        finally:
            if is_tiled:
                for i in range(4):
                    GL.glDisable(GL.GL_CLIP_DISTANCE0 + i)

    def update_texture_layers(self, primitives) -> None:
        """Copy the texture array layers each rendered environment of some primitives samples, for the next render pass.

        Parameters
        ----------
        primitives : iterable of Primitive
            The primitives whose layers changed. Those that this renderer does not draw are skipped.
        """
        is_shadow_changed = False
        for primitive in primitives:
            i = self._primitive_index.get(primitive)
            if i is not None:
                self.texture_layers[self.texture_layers_idx[i]] = primitive.texture_layers
                self.is_transparent[i] = primitive.is_transparent
                if self.tex_flags[i] & (TexFlags.BASE_COLOR << 8):
                    is_shadow_changed = True
        # The shadow of a base color texture array follows the layers shown (see TRANSPARENT_SHADOW in renderer.py),
        # while a shadow map is rendered again only once its key changes (see 'shadow_map_revision' in light.py)
        if is_shadow_changed:
            for light_node in self._scene.light_nodes:
                light_node.light.shadow_map_revision = None

    def update_buffer(self, primitives, buffer_name, data):
        """Queue the update of one vertex buffer of several primitives, flushed during the next render pass.

        New vertex positions update the bounds of the bare geometry and of the instances. A placed primitive refreshes
        the latter in bulk instead (see '_update_instances').

        Parameters
        ----------
        primitives : Sequence[Primitive]
            The primitives.
        buffer_name : str
            The buffer, such as 'pos', 'normal' or 'inst_tint'.
        data : Sequence[np.ndarray]
            The new content of the buffer of each primitive.
        """
        # The GL buffer is looked up as the queue is flushed, since a primitive enters the GL context at its first
        # render pass, after which the updates queued before it still apply
        for primitive, primitive_data in zip(primitives, data):
            self._buffer[(primitive, buffer_name)] = primitive_data
            i = self._primitive_index.get(primitive)
            if i is not None and buffer_name == "element":
                self.n_indices[i] = primitive_data.size
            if i is not None and buffer_name == "pos":
                if primitive.indices is None:
                    self.n_indices[i] = -len(primitive_data)
                if len(primitive_data):
                    self.bounds_geom[i, 0] = primitive_data.min(axis=0)
                    self.bounds_geom[i, 1] = primitive_data.max(axis=0)
                else:
                    self.bounds_geom[i] = 0.0
                # The bounds of the instances follow the new box. A placed primitive refreshes them in bulk.
                if not self.is_instance_placed[i]:
                    instance_poses = primitive.poses
                    if instance_poses is None or not len(instance_poses):
                        instance_poses = np.eye(4, dtype=np.float32)[np.newaxis]
                    self.instance_bounds[i] = transform_box(self.bounds_geom[i], instance_poses)
        self._scene.bump_revision()

    def update_poses(self, primitives, poses):
        """Set the transforms of the instances of several primitives, uploaded during the next render pass.

        The bounds of the instances follow, except for a placed primitive, which refreshes them in bulk (see
        '_update_instances'). A primitive that this renderer starts drawing at its next render pass reads its transforms
        from 'Primitive.poses' then.

        Parameters
        ----------
        primitives : Sequence[Primitive]
            The primitives, each with the number of instances it was drawn with so far, or any number up to
            'Primitive.max_instances' for one stating it.
        poses : np.ndarray
            The transform of each instance of each primitive, one row per primitive.
        """
        idx = np.fromiter((self._primitive_index.get(primitive, -1) for primitive in primitives), int, len(primitives))
        is_drawn = idx >= 0
        idx, poses = idx[is_drawn], poses[is_drawn]
        assert (poses.shape[1] <= self.instances_start[idx + 1] - self.instances_start[idx]).all()
        self.n_instances[idx] = poses.shape[1]
        rows = self.instances_start[idx, np.newaxis] + np.arange(poses.shape[1])
        self.instances_pose[rows] = poses.swapaxes(-1, -2)
        self.is_pose_changed[idx] = True
        is_placed = self.is_instance_placed[idx]
        if poses.shape[1] and not is_placed.all():
            self.instance_bounds[idx[~is_placed]] = transform_box(self.bounds_geom[idx[~is_placed]], poses[~is_placed])
        self._scene.bump_revision()

    def flush_buffer(self):
        """Upload the transforms of the instances that changed and the queued buffer updates, and clear the queue."""
        # One row per write (see 'update_buffer' in 'gen_func_ptr')
        updates = []
        buffers = []
        for (primitive, buffer_name), data in self._buffer.items():
            dtype = np.uint32 if buffer_name == "element" else np.float32
            buffer = np.ascontiguousarray(data, dtype=dtype)
            buffers.append(buffer)
            # A primitive removed from the scene since the update was queued holds no buffer, which the upload skips
            buffer_id = primitive.buffers_id.get(buffer_name, -1)
            updates.append((buffer_id, 0, buffer.nbytes, buffer.ctypes.data, buffer.nbytes))
        if self.instances_buffer is not None and self.is_pose_changed.any():
            # The transforms upload by runs of neighbouring primitives, a single run when every primitive moved
            is_changed = np.concatenate(([False], self.is_pose_changed, [False]))
            runs = np.flatnonzero(is_changed[1:] != is_changed[:-1]).reshape((-1, 2))
            stride = self.instances_pose.strides[0]
            address = self.instances_pose.ctypes.data
            for start, end in self.instances_start[runs] * stride:
                updates.append((self.instances_buffer, start, end - start, address + start, self.instances_pose.nbytes))
            self.is_pose_changed[:] = False
        if not updates:
            return

        self.gen_func_ptr()
        self._update_buffer_fn(np.array(updates, dtype=np.int64), self.gl.wrapper_instance)
        self._buffer.clear()

    def read_depth_buf(self, width, height, z_near, z_far, out=None):
        """Read the depth buffer of the current framebuffer as the distance to the camera plane, rows from the top.

        Parameters
        ----------
        width : int
            The width of the buffer, in pixels.
        height : int
            The height of the buffer, in pixels.
        z_near : float
            The near plane of the camera.
        z_far : float
            The far plane of the camera, negative for an infinite projection.
        out : (height, width) float32, optional
            Contiguous destination buffer to populate directly. Allocated if None.
        """
        self.gen_func_ptr()
        if self._depth_read_buf is None or self._depth_read_buf.shape != (height, width):
            self._depth_read_buf = np.empty((height, width), np.float32)
        if out is None:
            out = np.empty((height, width), np.float32)
        self._read_depth_buf(width, height, z_near, z_far, self._depth_read_buf, out, self.gl.wrapper_instance)
        return out

    def read_color_buf(self, width, height, out=None):
        """Read the RGB color buffer of the current framebuffer, rows from the top.

        Parameters
        ----------
        width : int
            The width of the buffer, in pixels.
        height : int
            The height of the buffer, in pixels.
        out : (height, width, 3) uint8, optional
            Contiguous destination buffer to populate directly. When None, returns a zero-copy RGB view into the
            freshly read RGBA buffer.
        """
        self.gen_func_ptr()
        if out is None:
            return self._read_color_buf(width, height, self.gl.wrapper_instance)
        if self._color_read_buf is None or self._color_read_buf.shape != (height, width, 4):
            self._color_read_buf = np.empty((height, width, 4), np.uint8)
        self._read_color_buf_into(width, height, self._color_read_buf, out, self.gl.wrapper_instance)
        return out
