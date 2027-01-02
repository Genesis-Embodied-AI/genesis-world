from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numba as nb
import numpy as np
import torch

from OpenGL.GL import GL_HALF_FLOAT, GL_TEXTURE_2D_ARRAY, GL_UNSIGNED_BYTE
import trimesh

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.mesh as mu
from genesis.constants import TEXTURE_MAP_TYPE
from genesis.engine.render_context import (
    Arrows,
    CircularArrows,
    DynamicMesh,
    Frames,
    Lines,
    Points,
    SegmentationKeys,
    Shape,
    StaticMeshBatch,
    TextureVariants,
)
from genesis.engine.state_change import StateChange, Subscriber, Tracker
from genesis.options.lights import Disc, Rectangle, Sphere, Tube
from genesis.typing import IndexType
from genesis.utils.misc import BuildableMixin, tensor_to_array

from .constants import AreaShape, TexChannels, ViewFlags
from .jit_render import JITRenderer
from .light import AreaLight, DirectionalLight, PointLight, SpotLight
from .material import Material
from .mesh import Mesh
from .primitive import Primitive
from .scene import Node, Scene
from .texture import Texture


# Magnitude beyond which a transform entry marks a pose that blew up, which the drawn node then stops following
POSE_MAX_ABS = 1e20

# The levels of 'VisOptions.segmentation_level', in the order of the keys of SegmentationKeys
SEGMENTATION_LEVELS = ("entity", "link", "geom")

# The type of each shape of an area light in the shader, and the factors turning the dimensions of its options into the
# half-extents and the radii that the shader takes (see 'AreaLight' in light.py)
AREA_SHAPES = {
    Rectangle: (AreaShape.RECTANGLE, np.array((0.5, 0.5, 0.0))),
    Disc: (AreaShape.DISC, np.array((1.0, 1.0, 0.0))),
    Sphere: (AreaShape.SPHERE, np.array((1.0, 1.0, 1.0))),
    Tube: (AreaShape.TUBE, np.array((0.5, 1.0, 1.0))),
}


@nb.jit(nopython=True, cache=True)
def _rgb_to_idxc_3d(rgb):
    h, w = rgb.shape[0], rgb.shape[1]
    out = np.empty((h, w), dtype=np.int64)
    for i in range(h):
        for j in range(w):
            out[i, j] = (np.int64(rgb[i, j, 0]) << 16) | (np.int64(rgb[i, j, 1]) << 8) | np.int64(rgb[i, j, 2])
    return out


@nb.jit(nopython=True, cache=True)
def _rgb_to_idxc_4d(rgb):
    b, h, w = rgb.shape[0], rgb.shape[1], rgb.shape[2]
    out = np.empty((b, h, w), dtype=np.int64)
    for k in range(b):
        for i in range(h):
            for j in range(w):
                out[k, i, j] = (
                    (np.int64(rgb[k, i, j, 0]) << 16) | (np.int64(rgb[k, i, j, 1]) << 8) | np.int64(rgb[k, i, j, 2])
                )
    return out


class _MaterialFactors(NamedTuple):
    metallic_factor: float = 0.0
    roughness_factor: float = 1.0
    base_color_factor: tuple[float, float, float] = (1.0, 1.0, 1.0)
    transmission_factor: float = 0.0
    ior: float | None = None
    is_transparent: bool | None = None


def _get_material_factors(surface: "gs.surfaces.Surface | None") -> _MaterialFactors:
    # A mesh drawn without a surface (a marker, a debug geometry) takes the factors of the default surface
    if surface is None:
        return _MaterialFactors()
    opacity_mode = surface.opacity_mode
    return _MaterialFactors(
        surface.metallic_factor,
        surface.roughness_factor,
        surface.base_color_factor,
        surface.transmission_factor,
        surface.ior,
        None if opacity_mode is None else opacity_mode == gs.OPACITY_MODE.TRANSPARENT,
    )


class SegmentationColorMap:
    def __init__(self, seed: int = 0, to_torch: bool = False):
        self.seed = seed
        self.to_torch = to_torch
        self.idxc_map = {0: -1}
        self.key_map = {-1: 0}
        self.idxc_to_color = None

    def seg_key_to_idxc(self, seg_key):
        seg_idxc = self.key_map.setdefault(seg_key, len(self.key_map))
        self.idxc_map[seg_idxc] = seg_key
        return seg_idxc

    def seg_idxc_to_key(self, seg_idxc):
        return self.idxc_map[seg_idxc]

    def colorize_seg_idxc_arr(self, seg_idxc_arr):
        self.generate_seg_colors()
        return self.idxc_to_color[seg_idxc_arr]

    def generate_seg_colors(self):
        """Generate the colors of the keys registered since the latest generation, keeping the colors generated before.

        The keys of each generation take evenly spaced hues shuffled among them, the background staying black, so that
        the colors of the keys registered first do not depend on the keys registered after them.
        """
        # seg_key: same as entity/link/geom's idx
        # seg_idxc: segmentation index of objects
        # seg_idxc_rgb: colorized seg_idxc internally used by renderer
        n_colored = 0 if self.idxc_to_color is None else len(self.idxc_to_color)
        num_keys = len(self.key_map) - n_colored
        if num_keys == 0:
            return

        # Evenly spaced hues
        hues = np.linspace(0.0, 1.0, num_keys, endpoint=False)
        rng = np.random.default_rng(seed=self.seed + n_colored)
        rng.shuffle(hues)

        rgb = mu.hsv_to_rgb(hues, saturation=0.8, value=0.95)
        # The first color of the first generation is the black background
        if n_colored == 0:
            rgb[0] = 0.0
        rgb = mu.color_f32_to_u8(rgb)

        # Store the generated map
        if self.to_torch:
            rgb = torch.from_numpy(rgb).to(device=gs.device)
            self.idxc_to_color = rgb if self.idxc_to_color is None else torch.cat((self.idxc_to_color, rgb))
        else:
            self.idxc_to_color = rgb if self.idxc_to_color is None else np.concatenate((self.idxc_to_color, rgb))


class TextureBinding(NamedTuple):
    """The texture array a dynamic texture of a mesh is drawn from, and the primitives drawing the mesh."""

    texture: TextureVariants
    texture_array: "Texture"
    """The array holding the image of each variant, then that of the batched variant in each rendered environment."""
    primitives: list["Primitive"]
    tracker: Tracker
    """The writes and resets of the texture since its images and layers were last drawn (see 'TextureVariants')."""


@dataclass(eq=False)
class RowsSelection:
    """The rows of the shapes of some environments holding a rendered environment, and the position of that
    environment among the rendered ones, which every read of these shapes gathers."""

    rows: "np.ndarray | slice"
    envs_pos: np.ndarray
    # Whether the rows are the rendered environments in order
    is_all_rendered: bool
    # Whether the shapes hold a single row drawn once where it stands (see 'Shape.is_shared')
    is_shared: bool = False


@dataclass(eq=False)
class ShapeNodes:
    """The nodes drawing a shape of the render context, and what updating them reads (see 'RasterizerContext')."""

    nodes: list["Node | None"]
    # Whether the shape is a marker, which the debug views alone draw and which takes no part in segmentation
    is_marker: bool
    # The rows of the shape the nodes draw, shared by the shapes of the same environments
    selection: RowsSelection
    # The refreshes of the arrays of the shape and the changes of the reads holding its parts, since the nodes were last
    # synced (see 'RenderContext.track').
    refreshes_tracker: Tracker
    reads_tracker: Tracker
    # Whether its scoped context refreshed the shape since its nodes were last updated, while no view drew it
    is_refreshed: bool = False
    # The meshes of a StaticMeshBatch posed per rendered environment: their positions in the batch, their rasterizer
    # meshes and primitives, and the positions among them of the floors.
    meshes_posed: np.ndarray | None = None
    meshes: list["Mesh"] | None = None
    primitives: list["Primitive"] | None = None
    floors_idx: list[int] | None = None
    # The tetrahedra drawing the particles of a Points shape drawn as such
    tets_mesh: trimesh.Trimesh | None = None
    # The rows of a DynamicMesh shape drawn, a change of which makes its nodes anew
    rows_shown: np.ndarray | None = None
    # The is_active tensor last synced for a StaticMeshBatch, identity-checked to avoid host readback on pose updates
    active_mask: torch.Tensor | None = None
    # The views drawing each node (see 'ViewFlags')
    nodes_views: np.ndarray | None = None
    # The texture arrays the dynamic textures of the meshes of the shape are drawn from
    textures: list[TextureBinding] = field(default_factory=list)


def _reusable_dynamic_mesh_key(shape: Shape, shape_nodes: ShapeNodes | None) -> tuple | None:
    if (
        not isinstance(shape, DynamicMesh)
        or shape.particles is None
        or shape.verts_idx is not None
        or shape.uvs is not None
        or shape.colors is not None
        or shape.textures
        or shape.is_active is not None
        or shape.tint is not None
        or shape.surface is None
        or not shape.surface.smooth
        or len(shape.envs) != 1
    ):
        return None
    if shape_nodes is not None:
        if shape_nodes.is_marker or len(shape_nodes.nodes) != 1 or shape_nodes.nodes[0] is None:
            return None
        primitive = shape_nodes.nodes[0].mesh.primitives[0]
        # A mesh without vertices holds no color to give to the vertices of the next one (see '_update_mesh')
        if (
            len(primitive.positions) == 0
            or primitive.vertex_mapping is not None
            or primitive.indices is None
            or primitive.normals is None
            or primitive.inst_tints is not None
        ):
            return None
    return (shape.seg_keys, shape.envs, id(shape.surface))


class RasterizerContext(BuildableMixin):
    def __init__(self, options):
        self.show_world_frame = options.show_world_frame
        self.world_frame_size = options.world_frame_size
        self.show_cameras = options.show_cameras
        self.shadow = options.shadow
        self.plane_reflection = options.plane_reflection
        self.ambient_light = options.ambient_light
        self.background_color = options.background_color
        self.segmentation_level = options.segmentation_level
        self.particle_size_scale = options.particle_size_scale
        self.render_particle_as = options.render_particle_as
        self.rendered_envs_idx = list(options.rendered_envs_idx) if options.rendered_envs_idx is not None else None
        self.split_envs = options.split_envs
        # The step of the latest sync (see 'update')
        self._t = -1

        # nodes
        # The node of each light of the scene, and the tracker of its changes since the latest sync (see 'update')
        self._lights_node: list["Node"] = []
        self._lights_tracker: list[Tracker] = []
        self.world_frame_node = None
        self.frustum_nodes = dict()  # nodes camera frustums
        # The nodes drawing each shape of the render context, and the rows of the shapes of each selection of
        # environments (see '_sync_shapes').
        self._shapes_nodes: dict[Shape, ShapeNodes] = {}
        self._rows_envs: dict[tuple[int, ...], RowsSelection] = {}
        # The changes of the solvers since the last sync, which a render inside a setter reads as well
        self._trackers: list[Tracker] = []
        # Whether each view drawn from the context is a debug view (see 'add_view')
        self._views: dict[Any, bool] = {}
        # The nodes drawing the meshes and particles of each part of the scene, by its segmentation keys, and the keys
        # of each such node.
        self.nodes_by_seg_keys: dict[SegmentationKeys, list["Node"]] = {}
        self._nodes_seg_keys: dict["Node", SegmentationKeys] = {}
        self.seg_node_map = dict()
        self.seg_color_map = SegmentationColorMap()

        self.world_frame_shown = False
        self.camera_frustum_shown = False
        self.world_frame_mesh = mu.create_frame(
            origin_radius=0.012,
            axis_radius=0.005,
            axis_length=self.world_frame_size,
            head_radius=0.01,
            head_length=0.03,
        )

    @gs.assert_unbuilt
    def build(self, scene, env_spacing):
        self.scene = scene
        self.sim = scene.sim
        self.visualizer = scene.visualizer
        # Every category counts, since a shape or a marker may follow any of them (see 'Shape.invalidated_by'), and only
        # the nodes of the shapes whose scoped context refreshed are updated (see '_sync_shapes')
        self._trackers = [solver.changelog.track(*StateChange) for solver in self.sim.active_solvers]

        # Update visuals at this point avoids nasty visual artifacts during Scene build
        self.visualizer.update_cameras()

        if self.rendered_envs_idx is None:
            self.rendered_envs_idx = list(range(max(self.scene.n_envs, 1)))
        # The position of each rendered environment among them
        self._rendered_envs_pos = {i_b: i_r for i_r, i_b in enumerate(self.rendered_envs_idx)}
        # The rendered environments on the device, which select the images of the dynamic textures they show
        self._rendered_envs_t = torch.tensor(self.rendered_envs_idx, dtype=gs.tc_int, device=gs.device)

        # Rasterizer scene
        self._scene = Scene(
            ambient_light=self.ambient_light, bg_color=self.background_color, n_envs=len(self.rendered_envs_idx)
        )

        self.jit = JITRenderer(self._scene, self.scene.envs_offset[self.rendered_envs_idx], env_spacing)

        self._read_lights = scene.read_lights
        self.add_lights(self._read_lights())

        if self.show_world_frame:
            self.on_world_frame()
        if self.show_cameras:
            self.on_camera_frustum()

        # A change of the render context outside a step, such as a write of the appearance of an entity, shows at the
        # next sync, which a sync between two steps skips otherwise (see 'update').
        def on_change(changes: frozenset[StateChange], **indices: IndexType | None) -> None:
            self._t = -1

        self.sim.render_context.subscribe(Subscriber(to=frozenset(StateChange), callback=on_change))

        # The nodes are made at the first update, once the views drawn from the context are known (see 'add_view')
        self._is_built = True

    def destroy(self):
        self._is_built = False
        self._trackers.clear()
        self._lights_node.clear()
        self._lights_tracker.clear()
        self._read_lights = None
        for shape in tuple(self._shapes_nodes):
            self._remove_shape_nodes(shape)
        for node in self.frustum_nodes.values():
            self.remove_node(node)
        self.frustum_nodes.clear()
        self.nodes_by_seg_keys.clear()
        self._nodes_seg_keys.clear()
        self._views.clear()
        self._rows_envs.clear()

    def reset(self):
        """Sync the nodes at the next update, whatever the step it is called at."""
        self._t = -1

    def add_view(self, view: Any, is_debug: bool) -> None:
        """Record a view drawn from the context, the camera or the viewer, and whether it is a debug view.

        A debug view draws the markers and the scene as the debug read of the render context holds it, the other views
        the scene as it looks (see 'RenderContext.get_shapes'). The nodes of the reads and of the markers some view asks
        for exist from the next sync on, each drawn by the views it is meant for (see 'ViewFlags').
        """
        self._views[view] = is_debug
        self.reset()

    def remove_view(self, view: Any) -> None:
        """Forget a view recorded by 'add_view'."""
        self._views.pop(view, None)

    def add_node(self, obj, **kwargs):
        with self.scene.visualizer.viewer_lock:
            return self._scene.add(obj, **kwargs)

    def remove_node(self, node):
        if self.scene.visualizer is None:
            self._scene.remove_node(node)
        else:
            with self.scene.visualizer.viewer_lock:
                self._scene.remove_node(node)

    def set_node_pose(self, node, pose):
        self._scene.set_pose(node, pose)

    def update_camera_frustum(self, camera):
        if self.camera_frustum_shown:
            self.set_node_pose(self.frustum_nodes[camera.uid], camera.transform)

    def on_camera_frustum(self):
        if not self.camera_frustum_shown:
            for camera in self.cameras:
                self.frustum_nodes[camera.uid] = self.add_node(
                    Mesh.from_trimesh(mu.create_camera_frustum(camera, color=(1.0, 1.0, 1.0, 0.3)), smooth=False)
                )
            self.camera_frustum_shown = True

    def off_camera_frustum(self):
        if self.camera_frustum_shown:
            for camera in self.cameras:
                self.remove_node(self.frustum_nodes[camera.uid])
            self.frustum_nodes.clear()
            self.camera_frustum_shown = False

    def on_world_frame(self):
        if not self.world_frame_shown:
            mesh = Mesh.from_trimesh(self.world_frame_mesh, smooth=True, is_marker=True)
            self.world_frame_node = self.add_node(mesh)
            self.world_frame_shown = True

    def off_world_frame(self):
        if self.world_frame_shown:
            self.remove_node(self.world_frame_node)
            self.world_frame_node = None
            self.world_frame_shown = False

    def _sync_shapes(self) -> None:
        """Sync the nodes with the shapes and the markers of the render context in the rendered environments (see
        'RenderContext.get_shapes').

        The read of the scene as it looks is made when some view draws it, and the debug read and the markers when some
        debug view draws them. Without view, the scene as it looks is drawn. A shape returned again keeps its nodes,
        updated once its scoped context refreshed it or changed the reads holding its parts, a new one gets nodes of its
        own, and the nodes of a shape the context no longer returns are removed. The nodes of a shape no view draws,
        such as a debug representation the debug state hides, are made and updated once some view draws it, and kept
        as it is hidden again.
        """
        context = self.sim.render_context
        views_is_debug = tuple(self._views.values()) or (False,)
        has_normal_view, has_debug_view = not all(views_is_debug), any(views_is_debug)
        shapes: dict[Shape, None] = {}
        markers: tuple[Shape, ...] = ()
        if has_normal_view:
            shapes.update(dict.fromkeys(context.get_shapes(self.rendered_envs_idx, debug=False)))
        if has_debug_view:
            shapes.update(dict.fromkeys(context.get_shapes(self.rendered_envs_idx, debug=True)))
            markers = context.get_markers(self.rendered_envs_idx)
            shapes.update(dict.fromkeys(markers))
        reusable: dict[tuple, tuple[Shape, ShapeNodes]] = {}
        for shape in tuple(self._shapes_nodes):
            if shape not in shapes:
                key = _reusable_dynamic_mesh_key(shape, self._shapes_nodes[shape])
                if key is not None and key not in reusable:
                    reusable[key] = (shape, self._shapes_nodes.pop(shape))
                else:
                    self._remove_shape_nodes(shape)
        markers = set(markers)
        arrays_host: dict[tuple, np.ndarray] = {}
        for shape in shapes:
            reads = shape.reads
            is_drawn = reads is None or has_normal_view and reads.normal.any() or has_debug_view and reads.debug.any()
            shape_nodes = self._shapes_nodes.get(shape)
            if shape_nodes is None:
                if not is_drawn:
                    continue
                if shape not in markers:
                    reuse_key = _reusable_dynamic_mesh_key(shape, None)
                    reused = reusable.pop(reuse_key, None) if reuse_key is not None else None
                    if reused is not None:
                        old_shape, shape_nodes = reused
                        if old_shape.surface == shape.surface:
                            shape_nodes.refreshes_tracker = context.track(shape, StateChange.GEOMETRY)
                            shape_nodes.reads_tracker = context.track(shape, StateChange.VISUAL)
                            shape_nodes.refreshes_tracker.pull()
                            shape_nodes.reads_tracker.pull()
                            verts = self._read(shape.verts, shape_nodes, arrays_host)
                            faces = tensor_to_array(shape.faces)
                            normals = (
                                None
                                if shape.normals is None
                                else self._read(shape.normals, shape_nodes, arrays_host)[0]
                            )
                            self._update_mesh(shape_nodes.nodes[0], verts[0], faces, normals)
                            self._set_nodes_views(shape, shape_nodes)
                            self._shapes_nodes[shape] = shape_nodes
                            continue
                        self._remove_nodes(shape_nodes)
                # The segmentation keys of the debug read alone take colors of their own, after those of the scene as it
                # looks, whose colors then stay those of a scene without debug view (see 'generate_seg_colors').
                if shape.reads is not None and not shape.reads.normal.any():
                    self.seg_color_map.generate_seg_colors()
                # The shapes of the same environments share their rows, which the reads of a sync are keyed on
                selection = self._rows_envs.get(None if shape.is_shared else shape.envs)
                if selection is None and shape.is_shared:
                    selection = self._rows_envs[None] = RowsSelection(
                        slice(None), np.zeros(1, dtype=gs.np_int), is_all_rendered=True, is_shared=True
                    )
                elif selection is None:
                    envs_pos = np.array([self._rendered_envs_pos.get(i_b, -1) for i_b in shape.envs], dtype=gs.np_int)
                    rows = np.flatnonzero(envs_pos >= 0)
                    envs_pos = envs_pos[rows]
                    if len(rows) == len(shape.envs):
                        rows = slice(None)
                    is_all_rendered = np.array_equal(envs_pos, np.arange(len(self.rendered_envs_idx)))
                    selection = self._rows_envs[shape.envs] = RowsSelection(rows, envs_pos, is_all_rendered)
                shape_nodes = ShapeNodes(
                    nodes=[],
                    is_marker=shape in markers,
                    selection=selection,
                    refreshes_tracker=context.track(shape, StateChange.GEOMETRY),
                    reads_tracker=context.track(shape, StateChange.VISUAL),
                )
                # The nodes are made from the shape as it stands
                shape_nodes.refreshes_tracker.pull()
                shape_nodes.reads_tracker.pull()
                self._sync_shape_nodes(shape, shape_nodes, arrays_host)
                self._shapes_nodes[shape] = shape_nodes
                continue
            # The nodes of a shape no view draws are updated once some view draws it
            if shape_nodes.refreshes_tracker.pull() is not None:
                shape_nodes.is_refreshed = True
            if shape_nodes.is_refreshed and is_drawn:
                self._sync_shape_nodes(shape, shape_nodes, arrays_host)
                shape_nodes.is_refreshed = False
            if shape_nodes.reads_tracker.pull() is not None:
                self._set_nodes_views(shape, shape_nodes)
            for binding in shape_nodes.textures:
                self._update_texture(binding)
        for _, shape_nodes in reusable.values():
            self._remove_nodes(shape_nodes)

    def _remove_nodes(self, shape_nodes: ShapeNodes) -> None:
        for node in shape_nodes.nodes:
            if node is not None:
                self.remove_node_seg(node)
                self.remove_node(node)
                seg_nodes = self.nodes_by_seg_keys.get(self._nodes_seg_keys.pop(node, None))
                if seg_nodes is not None:
                    seg_nodes.remove(node)
        shape_nodes.nodes.clear()
        shape_nodes.textures.clear()

    def _remove_shape_nodes(self, shape: Shape) -> None:
        shape_nodes = self._shapes_nodes.pop(shape)
        self._remove_nodes(shape_nodes)

    def _add_node_seg(self, mesh: "Mesh", seg_keys: SegmentationKeys | None) -> "Node":
        node = self.add_node(mesh)
        if seg_keys is not None:
            self.nodes_by_seg_keys.setdefault(seg_keys, []).append(node)
            self._nodes_seg_keys[node] = seg_keys
            self.create_node_seg(seg_keys[SEGMENTATION_LEVELS.index(self.segmentation_level)], node)
        return node

    @staticmethod
    def _read(
        tensor: torch.Tensor, shape_nodes: ShapeNodes, arrays_host: dict[tuple, np.ndarray], dtype=None
    ) -> np.ndarray:
        # The rows of the rendered environments of a tensor on the host, read once per sync whatever the shapes viewing
        # it, by the memory they view.
        selection = shape_nodes.selection
        key = (tensor.data_ptr(), tensor.shape, tensor.stride(), selection)
        array = arrays_host.get(key)
        if array is None:
            array = arrays_host[key] = tensor_to_array(tensor[selection.rows], dtype=dtype)
        return array

    def _pad_envs(self, shape_nodes: ShapeNodes, values_T: np.ndarray) -> np.ndarray:
        # The transforms of every rendered environment, from those of the rows of a shape, the identity standing for
        # the environments the shape leaves out.
        if shape_nodes.selection.is_all_rendered:
            return values_T
        n_rendered = len(self.rendered_envs_idx)
        values_T_padded = np.tile(np.eye(4, dtype=values_T.dtype), (n_rendered, *values_T.shape[1:-2], 1, 1))
        values_T_padded[shape_nodes.selection.envs_pos] = values_T
        return values_T_padded

    def _get_envs_mask(self, shape_nodes: ShapeNodes) -> np.ndarray | None:
        # A shared shape is drawn in every view
        if shape_nodes.selection.is_shared:
            return None
        envs_mask = np.zeros(len(self.rendered_envs_idx), dtype=np.bool_)
        envs_mask[shape_nodes.selection.envs_pos] = True
        return envs_mask

    def _sync_shape_nodes(self, shape: Shape, shape_nodes: ShapeNodes, arrays_host: dict[tuple, np.ndarray]) -> None:
        """Make the nodes drawing a shape when it has none or when what they draw changed, and update them otherwise.

        Each kind of shape reads its arrays once, then makes nodes from them or writes them into the buffers of the
        existing nodes, None standing for a part no rendered environment holds.
        """
        nodes = shape_nodes.nodes
        is_marker = shape_nodes.is_marker
        is_new = not nodes
        selection = shape_nodes.selection
        # The rendered environment each row of a shape drawn one node per row stands in, None for a shared shape
        nodes_env = [None] if selection.is_shared else selection.envs_pos.tolist()
        # The nodes are made drawn by no view, the views drawing each being set once they all exist, see
        # '_set_nodes_views'.
        views = 0
        if isinstance(shape, StaticMeshBatch):
            # The transforms of the meshes in each rendered environment, a marker hidden in an environment being placed
            # out of sight there, so that its nodes keep their instances.
            poses_T = gu.trans_quat_to_T(
                self._read(shape.pos, shape_nodes, arrays_host), self._read(shape.quat, shape_nodes, arrays_host)
            )
            if shape.scale is not None:
                poses_T[..., :3, :3] = poses_T[..., :3, :3] @ self._read(shape.scale, shape_nodes, arrays_host)
            if is_marker and shape.is_active is not None:
                is_active = self._read(shape.is_active, shape_nodes, arrays_host, dtype=np.bool_)
                poses_T[..., :3, 3] = np.where(is_active[..., None], poses_T[..., :3, 3], gu.nowhere())
            poses_T = self._pad_envs(shape_nodes, poses_T)
            # The tints of the meshes in each rendered environment, none in the environments the shape leaves out
            tints = None
            if shape.tint is not None:
                tints = np.zeros((len(self.rendered_envs_idx), len(shape), 4), dtype=np.float32)
                tints[selection.envs_pos] = self._read(shape.tint, shape_nodes, arrays_host)
            # A tint or active mask change makes the nodes anew, since the shaders and instance selections depend on
            # them. StaticMeshBatch.is_active only changes when RenderContext forks a new mask on visibility updates, so
            # object identity avoids reading the mask back to the host on pose-only refreshes.
            primitives = shape_nodes.primitives
            is_active_changed = not is_marker and shape.is_active is not shape_nodes.active_mask
            if not is_new and (
                is_active_changed or (primitives and (tints is None) != (primitives[0].inst_tints is None))
            ):
                self._remove_nodes(shape_nodes)
                is_new = True
            if is_new:
                shape_nodes.active_mask = None if is_marker else shape.is_active
                # One node per mesh, holding one instance per rendered environment holding it. Among the textured
                # meshes, a single material is reused per genesis surface and per trimesh material (see
                # 'surface_uvs_to_trimesh_visual'), so that meshes sharing either one (e.g. the many textured submeshes
                # of a GLB, kept separate to preserve baked convex decompositions) expose the same Texture instances, of
                # which the renderer keeps a single host copy and GPU upload. An untextured mesh (without uvs) is drawn
                # with a material of its own, its color being in its vertices, which a mesh given a material drops. A
                # horizontal plane wider than the environment spacing is one shared floor: one instance where the plane
                # stands, in place of one copy per environment fighting over the same depth once laid out on the grid,
                # which lies under every environment in a pass drawing one environment as well.
                # The material of each surface and of each trimesh material made so far, found by identity
                vis_materials: list[tuple[tuple, "Material"]] = []
                envs_mask = self._get_envs_mask(shape_nodes)
                is_active = None
                # A marker hides some of its meshes in some environments by their transforms alone, set above
                if shape.is_active is not None and not is_marker:
                    is_active = np.zeros((len(self.rendered_envs_idx), len(shape)), dtype=np.bool_)
                    is_active[shape_nodes.selection.envs_pos] = self._read(
                        shape.is_active, shape_nodes, arrays_host, dtype=np.bool_
                    )
                for i_m, geometry in enumerate(shape.geometries):
                    envs = envs_mask if is_active is None else is_active[:, i_m]
                    if envs is not None and not envs.any():
                        nodes.append(None)
                        continue
                    pose_T = poses_T[:, i_m]
                    mesh_tints = None if tints is None else tints[:, i_m]
                    floor = geometry.floor
                    if floor is not None and envs is not None and envs.all():
                        if (
                            abs(floor.normal[0]) < gs.EPS
                            and abs(floor.normal[1]) < gs.EPS
                            and self.scene.env_spacing[0] < floor.size[0]
                            and self.scene.env_spacing[1] < floor.size[1]
                        ):
                            # A shared floor stands for every environment, so it is drawn as it looks
                            pose_T = pose_T[:1]
                            envs = None
                            mesh_tints = None
                    verts = tensor_to_array(geometry.verts)
                    mesh = trimesh.Trimesh(
                        verts,
                        tensor_to_array(geometry.faces),
                        process=False,
                    )
                    if geometry.visual is None:
                        mesh.visual = mu.surface_uvs_to_trimesh_visual(
                            geometry.surface, uvs=geometry.uvs, n_verts=len(verts)
                        )
                    else:
                        mesh.visual = geometry.visual
                    # A marker is drawn with the colors its visual states alone, and a mesh showing a dynamic texture
                    # binds the texture arrays it is drawn from to a material of its own.
                    material_keys = []
                    if (
                        geometry.surface is not None
                        and not geometry.textures
                        and isinstance(mesh.visual, trimesh.visual.TextureVisuals)
                    ):
                        material_keys += [(geometry.surface,), (mesh.visual.material,)]
                    keys_material = [
                        next(
                            (
                                material
                                for key_made, material in vis_materials
                                if key_made[0] is key[0] and key_made == key
                            ),
                            None,
                        )
                        for key in material_keys
                    ]
                    materials = [material for material in keys_material if material is not None]
                    mesh_node = Mesh.from_trimesh(
                        mesh=mesh,
                        normals=tensor_to_array(geometry.normals),
                        poses=pose_T,
                        smooth=geometry.is_smooth if geometry.surface is None else geometry.surface.smooth,
                        double_sided=geometry.surface is not None and geometry.surface.double_sided,
                        is_floor=floor is not None,
                        envs=envs,
                        material=materials[0] if materials else None,
                        is_marker=is_marker,
                        views=0,
                        inst_tints=mesh_tints,
                        **_get_material_factors(geometry.surface)._asdict(),
                    )
                    mesh_node.primitives[0].material.wireframe = geometry.is_wireframe
                    vis_materials += [
                        (key, mesh_node.primitives[0].material)
                        for key, material in zip(material_keys, keys_material)
                        if material is None
                    ]
                    nodes.append(self._add_node_seg(mesh_node, seg_keys=None if is_marker else geometry.seg_keys))
                    if geometry.textures:
                        self._bind_textures(shape_nodes, geometry.textures, mesh_node.primitives[:1])
                    if floor is not None:
                        self.set_reflection_mat(pose_T)
                n_instances = len(poses_T)
                meshes_posed = [
                    i_m
                    for i_m, node in enumerate(nodes)
                    if node is not None and len(node.mesh.primitives[0].poses) == n_instances
                ]
                shape_nodes.meshes_posed = np.array(meshes_posed, dtype=gs.np_int)
                shape_nodes.meshes = [nodes[i_m].mesh for i_m in meshes_posed]
                shape_nodes.primitives = [nodes[i_m].mesh.primitives[0] for i_m in meshes_posed]
                shape_nodes.floors_idx = [
                    i for i, i_m in enumerate(meshes_posed) if shape.geometries[i_m].floor is not None
                ]
            else:
                meshes, primitives = shape_nodes.meshes, shape_nodes.primitives
                if not meshes:
                    return
                poses_T = poses_T.swapaxes(0, 1)
                if len(meshes) < len(shape):
                    poses_T = poses_T[shape_nodes.meshes_posed]
                # A part whose pose blew up keeps the transform it was last drawn with, rather than vanishing and
                # dragging the scene bounds, and the shadow map fitted to them, along.
                is_pose_valid = (np.abs(poses_T) < POSE_MAX_ABS).all(axis=(-2, -1))
                if not is_pose_valid.all():
                    for primitive, pose_T, is_valid in zip(primitives, poses_T, is_pose_valid):
                        pose_T[~is_valid] = primitive.poses[~is_valid]
                # Each primitive takes a view of the poses laid out contiguously
                poses_T = np.ascontiguousarray(poses_T, dtype=np.float32)
                for mesh, primitive, pose_T in zip(meshes, primitives, poses_T):
                    mesh._bounds = None
                    primitive.poses = pose_T
                self.jit.update_poses(primitives, poses_T)
                for i in shape_nodes.floors_idx:
                    self.set_reflection_mat(poses_T[i])
                if tints is not None:
                    tints = tints.swapaxes(0, 1)
                    if len(meshes) < len(shape):
                        tints = tints[shape_nodes.meshes_posed]
                    for primitive, mesh_tints in zip(primitives, tints):
                        primitive.inst_tints = mesh_tints
                    self.jit.update_buffer(primitives, "inst_tint", tints)
        elif isinstance(shape, DynamicMesh):
            if shape.verts_idx is None:
                verts = self._read(shape.verts, shape_nodes, arrays_host)
            else:
                # The vertices meshes share are gathered on the device, which reads them faster than the host does,
                # those of every drawn mesh viewing the same array at once with one read of the device (see
                # 'DynamicMesh.verts_idx').
                key = ("gathered", shape)
                verts = arrays_host.get(key)
                if verts is None:
                    meshes = [
                        mesh
                        for mesh, mesh_nodes in self._shapes_nodes.items()
                        if isinstance(mesh, DynamicMesh)
                        and mesh.verts_idx is not None
                        and mesh.verts is shape.verts
                        and mesh_nodes.selection is selection
                    ]
                    if shape not in meshes:
                        meshes.append(shape)
                    meshes_verts_idx = torch.cat([mesh.verts_idx for mesh in meshes])
                    meshes_verts = tensor_to_array(torch.index_select(shape.verts[selection.rows], 1, meshes_verts_idx))
                    vert_start = 0
                    for mesh in meshes:
                        vert_end = vert_start + len(mesh.verts_idx)
                        arrays_host[("gathered", mesh)] = meshes_verts[:, vert_start:vert_end]
                        vert_start = vert_end
                    verts = arrays_host[key]
            rows_shown = np.ones(len(verts), dtype=np.bool_)
            if shape.is_active is not None:
                rows_shown = self._read(shape.is_active, shape_nodes, arrays_host, dtype=np.bool_)
            tints = None if shape.tint is None else self._read(shape.tint, shape_nodes, arrays_host)
            # A row shown or hidden makes the nodes anew, and so does a tint gained or lost (see StaticMeshBatch above)
            is_tint_changed = any(
                (tints is None) != (node.mesh.primitives[0].inst_tints is None) for node in nodes if node is not None
            )
            if not is_new and ((rows_shown != shape_nodes.rows_shown).any() or is_tint_changed):
                self._remove_nodes(shape_nodes)
                is_new = True
            if is_new:
                # A copy, the host read of a tensor on the host viewing it in place
                shape_nodes.rows_shown = rows_shown.copy()
                faces = tensor_to_array(shape.faces)
                colors = None if shape.colors is None else self._read(shape.colors, shape_nodes, arrays_host)
                normals = None if shape.normals is None else self._read(shape.normals, shape_nodes, arrays_host)
                for i_r, (env_i, vverts) in enumerate(zip(nodes_env, verts)):
                    if not rows_shown[i_r]:
                        nodes.append(None)
                        continue
                    if colors is None:
                        visual = mu.surface_uvs_to_trimesh_visual(shape.surface, uvs=shape.uvs, n_verts=len(vverts))
                    else:
                        visual = trimesh.visual.ColorVisuals(vertex_colors=mu.color_f32_to_u8(colors[i_r]))
                    mesh_node = Mesh.from_trimesh(
                        trimesh.Trimesh(vverts, faces, visual=visual, process=False),
                        smooth=shape.surface is not None and shape.surface.smooth,
                        double_sided=shape.surface is not None and shape.surface.double_sided,
                        envs=env_i,
                        is_marker=is_marker,
                        views=views,
                        inst_tints=None if tints is None else tints[i_r, None],
                        normals=None if normals is None else normals[i_r],
                        **_get_material_factors(shape.surface)._asdict(),
                    )
                    nodes.append(self._add_node_seg(mesh_node, seg_keys=None if is_marker else shape.seg_keys))
                if shape.textures:
                    primitives = [node.mesh.primitives[0] for node in nodes if node is not None]
                    self._bind_textures(shape_nodes, shape.textures, primitives)
            else:
                for i_r, (node, vverts) in enumerate(zip(nodes, verts)):
                    if node is not None:
                        self._update_vertices(node, vverts)
                        if tints is not None:
                            node.mesh.primitives[0].inst_tints = tints[i_r, None]
                            self.jit.update_buffer(node.mesh.primitives, "inst_tint", (tints[i_r, None],))
        elif isinstance(shape, Points):
            poss = self._read(shape.pos, shape_nodes, arrays_host)
            # The points drawn in each row. The inactive ones are left out rather than placed out of sight, where they
            # would cost as much to draw and stretch the bounds of the scene, which the shadow maps are fitted to.
            rows_shown = [slice(None)] * len(poss)
            if shape.is_active is not None:
                # The flags are integers on Metal (see 'gs.qd_bool'), which masks read as indices
                rows_shown = self._read(shape.is_active, shape_nodes, arrays_host, dtype=np.bool_)
            # Points drawn as pixels hold their positions in their vertices, which only new nodes take
            if not is_new and shape.radius == 0.0:
                self._remove_nodes(shape_nodes)
                is_new = True
            if is_new:
                if poss.shape[1] == 0:
                    return
                # The particles of an entity are drawn at the scale of the visualization options
                radius = shape.radius if shape.seg_keys is None else shape.radius * self.particle_size_scale
                colors = None if not isinstance(shape.color, torch.Tensor) else tensor_to_array(shape.color)
                if radius == 0.0:
                    sphere = None
                elif shape.surface is None:
                    sphere = mu.create_ellipsoid(radii=radius, color=shape.color)
                else:
                    sphere = mu.create_ellipsoid(radii=radius, subdivisions=1)
                    sphere.visual = mu.surface_uvs_to_trimesh_visual(shape.surface, n_verts=len(sphere.vertices))
                is_tets = not is_marker and self.render_particle_as == "tet"
                if is_tets:
                    shape_nodes.tets_mesh = mu.create_tets_mesh(poss.shape[1], radius)
                    shape_nodes.tets_mesh.visual = mu.surface_uvs_to_trimesh_visual(
                        shape.surface, n_verts=len(shape_nodes.tets_mesh.vertices)
                    )
                material_factors = _get_material_factors(shape.surface)._asdict()
                for env_i, pos, is_shown in zip(nodes_env, poss, rows_shown):
                    if sphere is None:
                        mesh_node = Mesh.from_points(
                            pos[is_shown],
                            colors=None if colors is None else colors[is_shown],
                            is_marker=is_marker,
                            envs=env_i,
                            views=views,
                        )
                    elif is_tets:
                        # The buffers holding the static attributes of the vertices are sized for every particle, and
                        # the vertices of those shown are written below.
                        mesh_node = Mesh.from_trimesh(
                            shape_nodes.tets_mesh,
                            smooth=False,
                            envs=env_i,
                            views=views,
                            **material_factors,
                        )
                    else:
                        mesh_node = Mesh.from_trimesh(
                            sphere,
                            smooth=True,
                            poses=gu.trans_to_T(pos[is_shown]),
                            envs=env_i,
                            is_marker=is_marker,
                            views=views,
                            max_instances=len(pos),
                            **material_factors,
                        )
                    nodes.append(self._add_node_seg(mesh_node, seg_keys=None if is_marker else shape.seg_keys))
            if shape_nodes.tets_mesh is not None:
                vels = self._read(shape.vel, shape_nodes, arrays_host)
                tets_verts = shape_nodes.tets_mesh.vertices.reshape((poss.shape[1], -1, 3))
                for node, pos, vel, is_shown in zip(nodes, poss, vels, rows_shown):
                    verts = tets_verts[is_shown].reshape((-1, 3))
                    verts = mu.transform_tets_mesh_verts(verts, positions=pos[is_shown], zs=vel[is_shown])
                    # The vertices are split per face, and the faces of the tetrahedra follow one another
                    n_faces = len(verts) // tets_verts.shape[1] * (len(shape_nodes.tets_mesh.faces) // len(tets_verts))
                    node.mesh.primitives[0].vertex_mapping = shape_nodes.tets_mesh.faces[:n_faces].reshape((-1,))
                    self._update_vertices(node, verts)
            elif not is_new:
                for node, pos, is_shown in zip(nodes, poss, rows_shown):
                    primitive = node.mesh.primitives[0]
                    primitive.poses = gu.trans_to_T(pos[is_shown])
                    self.jit.update_poses((primitive,), primitive.poses[np.newaxis])
        elif isinstance(shape, (Arrows, CircularArrows)):
            # Each rendered environment holds batched arrow geometry so tube/shaft radii and arrowhead proportions stay
            # independent of arrow length/ring radius. Circular arrows split the opaque rings and translucent axis
            # cylinders into separate nodes so opaque rings remain in the opaque render pass.
            pos = self._read(shape.pos, shape_nodes, arrays_host)
            vecs = self._read(shape.vec, shape_nodes, arrays_host)
            n_arrows = pos.shape[1]
            if n_arrows == 0:
                if not is_new:
                    self._remove_nodes(shape_nodes)
                return
            radius = shape.radius
            if isinstance(radius, torch.Tensor):
                radius = tensor_to_array(x=radius[selection.rows] if radius.ndim == 2 else radius)
            radius = np.broadcast_to(radius, vecs.shape[:2])
            is_active = (
                None
                if shape.is_active is None
                else self._read(shape.is_active, shape_nodes, arrays_host, dtype=np.bool_)
            )
            if isinstance(shape, Arrows):
                arrow_verts, arrow_faces = mu.transform_arrows_verts(pos, vecs, radius, is_active)
                parts = ((arrow_verts, arrow_faces, 1.0),)
            else:
                up = None if shape.up is None else self._read(shape.up, shape_nodes, arrays_host)
                ring_verts, axis_verts, ring_faces, axis_faces = mu.transform_circular_arrows_verts(
                    pos, vecs, radius, is_active, up
                )
                parts = ((ring_verts, ring_faces, 1.0), (axis_verts, axis_faces, 0.45))
            if is_new:
                rgba_base = mu.color_to_rgba(
                    shape.color if isinstance(shape.color, tuple) else tensor_to_array(shape.color)
                )
                part_visuals = []
                for verts_part, _, alpha_scale in parts:
                    n_part_v = len(verts_part[0]) // n_arrows
                    if alpha_scale != 1.0:
                        rgba = rgba_base.copy()
                        rgba[..., 3] *= alpha_scale
                    else:
                        rgba = rgba_base
                    vc_u8 = mu.color_f32_to_u8(rgba)
                    vc = (
                        np.tile(vc_u8, (n_arrows * n_part_v, 1))
                        if rgba.ndim == 1
                        else np.repeat(vc_u8, n_part_v, axis=0)
                    )
                    part_visuals.append(trimesh.visual.ColorVisuals(vertex_colors=vc))
                for i_r, env_i in enumerate(nodes_env):
                    for (verts_part, faces_part, _), visual_part in zip(parts, part_visuals):
                        mesh_node = Mesh.from_trimesh(
                            trimesh.Trimesh(verts_part[i_r], faces_part, visual=visual_part, process=False),
                            smooth=True,
                            envs=env_i,
                            is_marker=True,
                            views=views,
                        )
                        nodes.append(self.add_node(mesh_node))
            else:
                n_parts = len(parts)
                for i_r in range(len(nodes_env)):
                    for i_p, (verts_part, _, _) in enumerate(parts):
                        self._update_vertices(nodes[n_parts * i_r + i_p], verts_part[i_r])
        elif isinstance(shape, (Frames, Lines)):
            if isinstance(shape, Frames):
                # The transforms of the instances of each node, one node per frame and one instance per environment.
                # They scale the frame of unit length, so that a frame resized keeps its nodes.
                nodes_T = gu.trans_quat_to_T(
                    self._read(shape.pos, shape_nodes, arrays_host), self._read(shape.quat, shape_nodes, arrays_host)
                )
                nodes_T[..., :3, :3] *= shape.length
            else:
                # The transform placing the unit mesh of each element in each rendered environment: the unit mesh
                # stretched along its z axis by the length of the element and across by its radius gives the mesh of
                # the element, an element of zero length collapsing to a point.
                starts = self._read(shape.start, shape_nodes, arrays_host)
                vecs = self._read(shape.end, shape_nodes, arrays_host) - starts
                radius = shape.radius
                if isinstance(radius, torch.Tensor):
                    radius = tensor_to_array(x=radius[selection.rows] if radius.ndim == 2 else radius)
                R = gu.z_up_to_R(vecs.astype(np.float32))
                R[..., :, :2] *= np.broadcast_to(radius, vecs.shape[:2])[..., None, None]
                R[..., :, 2] *= np.linalg.norm(vecs, axis=-1)[..., None]
                nodes_T = gu.trans_R_to_T(starts.astype(np.float32), R)
            # An inactive element is placed out of sight, so that its node keeps its instances
            if shape.is_active is not None:
                is_active = self._read(shape.is_active, shape_nodes, arrays_host, dtype=np.bool_)
                nodes_T[..., :3, 3] = np.where(is_active[..., None], nodes_T[..., :3, 3], gu.nowhere())
            nodes_T = self._pad_envs(shape_nodes, nodes_T).swapaxes(0, 1)
            if is_new and isinstance(shape, Frames):
                mesh = trimesh.creation.axis(origin_size=0.03, axis_radius=0.025, axis_length=1.0)
                mesh.visual.face_colors[:, :3] = (0.7 * mesh.visual.face_colors[:, :3]).astype(int)
                envs_mask = self._get_envs_mask(shape_nodes)
                for frame_T in nodes_T:
                    nodes.append(self.add_node(Mesh.from_trimesh(mesh, poses=frame_T, is_marker=True, envs=envs_mask)))
            elif is_new:
                # One node per element, holding one instance per rendered environment of the unit mesh it stretches
                colors = None if isinstance(shape.color, tuple) else tensor_to_array(shape.color).tolist()
                envs_mask = self._get_envs_mask(shape_nodes)
                for i_el, element_T in enumerate(nodes_T):
                    color = shape.color if colors is None else tuple(colors[i_el])
                    mesh = mu.create_cylinder(radius=1.0, height=1.0, sections=12, color=color)
                    mesh.apply_translation((0.0, 0.0, 0.5))
                    mesh_node = Mesh.from_trimesh(mesh, poses=element_T, is_marker=True, envs=envs_mask)
                    nodes.append(self.add_node(mesh_node))
            else:
                for node, node_T in zip(nodes, nodes_T):
                    primitive = node.mesh.primitives[0]
                    primitive.poses = node_T
                    self.jit.update_poses((primitive,), node_T[np.newaxis])
        if is_new:
            shape_nodes.nodes_views = None
            self._set_nodes_views(shape, shape_nodes)

    def _bind_textures(
        self, shape_nodes: ShapeNodes, textures: tuple[TextureVariants, ...], primitives: list["Primitive"]
    ) -> None:
        for texture in textures:
            # A dynamic texture is the base color of the material when the surface draws it as its color, and its
            # emissive texture otherwise (see 'surface_uvs_to_trimesh_visual').
            images = texture.variants
            if texture.batched is not None:
                images = torch.cat((images, texture.batched[self._rendered_envs_t]))
            # The arrays hold the images in the format of their map, which the shaders read from the type of the array.
            # An opaque base color texture drops its alpha channel so no alpha scan or blending runs.
            is_rgba = texture.is_base_color and texture.variants.shape[-1] == 4
            texture_array = Texture(
                source=tensor_to_array(images),
                source_channels=TexChannels.RGBA if is_rgba else TexChannels.RGB,
                tex_type=GL_TEXTURE_2D_ARRAY,
                data_format=GL_UNSIGNED_BYTE if texture.map_type == TEXTURE_MAP_TYPE.DIFFUSE else GL_HALF_FLOAT,
            )
            for primitive in primitives:
                if texture.is_base_color:
                    primitive.material.base_color_texture = texture_array
                else:
                    primitive.material.emissive_texture = texture_array
                if primitive.texture_layers is None:
                    primitive.texture_layers = np.zeros((len(self.rendered_envs_idx), 2), dtype=np.float32)
            binding = TextureBinding(texture, texture_array, primitives, texture.changelog.track(StateChange.VISUAL))
            shape_nodes.textures.append(binding)
            self._update_texture(binding)

    def _update_texture(self, binding: TextureBinding) -> None:
        """Upload the batched images a write or a reset shows in the rendered environments, and set their layers.

        A texture just bound counts as written in every environment.
        """
        record = binding.tracker.pull()
        if record is None:
            return
        texture = binding.texture
        n_variants = len(texture.variants)
        # The layers are set on the host, which reads the variant of each rendered environment once
        variants_idx = tensor_to_array(texture.variants_idx[self._rendered_envs_t])
        is_batched = variants_idx < 0
        envs_is_reached = True if record.envs is None else tensor_to_array(record.envs[self._rendered_envs_t])
        envs_pos_written = np.flatnonzero(is_batched & envs_is_reached)
        if envs_pos_written.size > 0:
            images = tensor_to_array(texture.batched[self._rendered_envs_t[envs_pos_written]])
            binding.texture_array.set_layers(n_variants + envs_pos_written, images)
            self._scene.updated_textures.add(binding.texture_array)
        envs_layer = np.where(is_batched, n_variants + np.arange(len(variants_idx)), variants_idx)
        binding.texture_array.layers_shown = envs_layer
        column = 0 if texture.is_base_color else 1
        for primitive in binding.primitives:
            # A primitive standing in one environment samples its layer whichever row a pass reads
            env_idx = primitive.env_idx
            primitive.texture_layers[:, column] = envs_layer if env_idx is None else envs_layer[env_idx]
        self.jit.update_texture_layers(binding.primitives)

    def _set_nodes_views(self, shape: Shape, shape_nodes: ShapeNodes) -> None:
        # The debug views draw the markers and the parts of the shapes the debug read holds, the other views the parts
        # the read of the scene as it looks holds, each node of a StaticMeshBatch drawing one of its meshes and the
        # nodes of another shape drawing it whole (see 'Shape.reads').
        n_nodes = len(shape_nodes.nodes)
        if shape_nodes.is_marker:
            views = np.full(n_nodes, ViewFlags.DEBUG)
        elif shape.reads is None:
            views = np.full(n_nodes, ViewFlags.NORMAL | ViewFlags.DEBUG)
        else:
            reads = shape.reads
            views = reads.normal * ViewFlags.NORMAL | reads.debug * ViewFlags.DEBUG
            views = np.broadcast_to(views, n_nodes)
        nodes_changed = (
            range(len(views)) if shape_nodes.nodes_views is None else np.flatnonzero(views != shape_nodes.nodes_views)
        )
        for i_n in nodes_changed:
            node = shape_nodes.nodes[i_n]
            if node is not None:
                node.mesh.views = int(views[i_n])
                self._scene.has_meshes_changed = True
                # What the views draw changed, which the shadow maps follow (see 'Scene.revision')
                self._scene.bump_revision()
        shape_nodes.nodes_views = views

    def _update_vertices(self, node: "Node", vverts: np.ndarray) -> None:
        (primitive,) = node.mesh.primitives
        update_data = vverts.astype(np.float32, copy=False)
        if primitive.vertex_mapping is not None:
            update_data = update_data[primitive.vertex_mapping]
        # Keep the CPU arrays and cached bounds current for primitives updated before their first render pass
        primitive.positions = update_data
        primitive._bounds = None
        primitive._bounds_0 = None
        self.jit.update_buffer(node.mesh.primitives, "pos", (update_data,))
        if primitive.normals is not None:
            normals = primitive.compute_normals(update_data)
            primitive.normals = normals
            self.jit.update_buffer(node.mesh.primitives, "normal", (normals,))

    def _update_mesh(
        self, node: "Node", vverts: np.ndarray, faces: np.ndarray, normals: np.ndarray | None = None
    ) -> None:
        (primitive,) = node.mesh.primitives
        positions = np.ascontiguousarray(vverts, dtype=np.float32)
        indices = np.ascontiguousarray(faces, dtype=np.int32)
        primitive.positions = positions
        primitive.indices = indices
        primitive._bounds = None
        primitive._bounds_0 = None
        node.mesh._bounds = None
        self.jit.update_buffer(node.mesh.primitives, "pos", (positions,))
        self.jit.update_buffer(node.mesh.primitives, "element", (indices,))
        if primitive.color_0 is not None:
            # A draw reads one color per vertex, so the buffer must follow their number. A reusable mesh has a uniform
            # color and no texture coordinates, so its static buffer holds the colors alone.
            colors = np.tile(primitive.color_0[:1], (len(positions), 1))
            primitive.color_0 = colors
            self.jit.update_buffer(node.mesh.primitives, "vertex", (colors,))
        if primitive.normals is not None:
            if normals is None:
                normals = primitive.compute_normals(positions)
            else:
                normals = np.ascontiguousarray(normals, dtype=np.float32)
            primitive.normals = normals
            self.jit.update_buffer(node.mesh.primitives, "normal", (normals,))

    def set_reflection_mat(self, geom_T):
        height = geom_T[0, 2, 3]
        self.jit.reflection_mat = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, height * 2],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    def update(self):
        """
        Sync the nodes with the state of the scene.

        The nodes of a shape are updated once the render context refreshed it, after a change of state of its solver.
        """
        # Every tracker is pulled, whichever of them reports a change
        is_modified = any([tracker.pull() is not None for tracker in self._trackers])

        # Early return if already updated previously
        if not is_modified and self._t >= self.scene.sim.cur_step_global:
            return

        # The interactive viewer draws from its own thread whatever is uploaded here
        with self.scene.visualizer.viewer_lock:
            # Update current time right away
            self._t = self.scene.sim.cur_step_global

            # Force updating rendering-only quantities that are not updated automatically during simulation
            self.visualizer.update_cameras()

            # Reset scene bounds to trigger recomputation. They are involved in shadow map.
            self._scene._bounds = None

            self._sync_shapes()

            # The read moves the lights attached to a link, which their trackers report.
            # Every tracker is pulled, so that none reports the same change at the next update.
            lights = self._read_lights()
            if any([tracker.pull() is not None for tracker in self._lights_tracker]):
                for node, values in zip(self._lights_node, self._get_lights_values(lights)):
                    node.light.color, node.light.intensity, node.light.poses = values
                self._scene.bump_lights_revision()

            # Update camera fructum
            for camera in self.visualizer.cameras:
                self.update_camera_frustum(camera)

    def add_lights(self, lights):
        """Draw the lights of a record in the rendered environments, and follow their changes (see ``LightsData``)."""
        for options, changelog, values in zip(lights.options, lights.changelogs, self._get_lights_values(lights)):
            if isinstance(options, gs.lights.PositionedLight) and options.texture is not None:
                gs.raise_exception(f"The rasterizer cannot draw the 'texture' of a light, got {options.texture!r}.")
            if isinstance(options, gs.lights.DirectionalLight):
                light = DirectionalLight(*values)
            elif isinstance(options, gs.lights.PointLight):
                light = PointLight(*values, options.range)
            elif isinstance(options, gs.lights.SpotLight):
                inner_cone_angle, outer_cone_angle = np.deg2rad(options.inner_angle), np.deg2rad(options.outer_angle)
                light = SpotLight(*values, inner_cone_angle, outer_cone_angle, options.range)
            else:
                shape_type, scale = AREA_SHAPES[type(options.shape)]
                dimensions = scale * options.shape.dimensions
                light = AreaLight(*values, shape_type, dimensions, options.shape.area, options.range)
            light.enable_shadows = options.enable_shadows
            self._lights_node.append(self.add_node(light))
            tracker = changelog.track(StateChange.VISUAL)
            tracker.pull()
            self._lights_tracker.append(tracker)

    def _get_lights_values(self, lights):
        """Return the color, the intensity and the pose of each light in the rendered environments."""
        color = tensor_to_array(lights.color[self._rendered_envs_t], dtype=np.float32)
        # In double precision, since an intensity may exceed the largest single value where its product does not
        dimmer = tensor_to_array(lights.dimmer[self._rendered_envs_t], dtype=np.float64)
        pos = tensor_to_array(lights.pos[self._rendered_envs_t])
        quat = tensor_to_array(lights.quat[self._rendered_envs_t])
        poses = gu.trans_quat_to_T(pos, quat).astype(np.float32)
        lights_values = []
        for i, emission in enumerate(lights.emission):
            radiance = (emission * dimmer[:, i]).astype(np.float32)
            lights_values.append((color[:, i], radiance, poses[:, i]))
        return lights_values

    def create_node_seg(self, seg_key, seg_node):
        seg_idxc = self.seg_color_map.seg_key_to_idxc(seg_key)
        if seg_node:
            self.seg_node_map[seg_node] = self.seg_idxc_to_idxc_rgb(seg_idxc)

    def remove_node_seg(self, seg_node):
        self.seg_node_map.pop(seg_node, None)

    def seg_idxc_to_idxc_rgb(self, seg_idxc):
        seg_idxc_rgb = np.array(
            [
                (seg_idxc >> 16) & 0xFF,
                (seg_idxc >> 8) & 0xFF,
                seg_idxc & 0xFF,
            ],
            dtype=np.int32,
        )
        return seg_idxc_rgb

    def seg_idxc_rgb_arr_to_idxc_arr(self, seg_idxc_rgb_arr):
        if seg_idxc_rgb_arr.ndim == 3:
            return _rgb_to_idxc_3d(seg_idxc_rgb_arr)
        if seg_idxc_rgb_arr.ndim == 4:
            return _rgb_to_idxc_4d(seg_idxc_rgb_arr)
        seg_idxc_rgb_arr = seg_idxc_rgb_arr.astype(np.int64, copy=False)
        return (seg_idxc_rgb_arr[..., 0] << 16) | (seg_idxc_rgb_arr[..., 1] << 8) | seg_idxc_rgb_arr[..., 2]

    def colorize_seg_idxc_arr(self, seg_idxc_arr):
        return self.seg_color_map.colorize_seg_idxc_arr(seg_idxc_arr)

    @property
    def cameras(self):
        return self.visualizer.cameras

    @property
    def seg_idxc_map(self):
        return self.seg_color_map.idxc_map
