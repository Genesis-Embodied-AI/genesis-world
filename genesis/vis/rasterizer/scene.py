"""Flat scene representation for the Genesis OpenGL rasterizer."""

import numpy as np

from .camera import Camera
from .constants import MAX_N_SHADOW_LIGHTS
from .light import Light
from .mesh import Mesh
from .utils import format_color_vector, transform_box


class Node:
    """Scene item associating a mesh, camera, or light with a world-space transform.

    Parameters
    ----------
    camera : Camera, optional
        Camera attached to the node. Defaults to None.
    mesh : Mesh, optional
        Mesh attached to the node. Defaults to None.
    light : Light, optional
        Light attached to the node. Defaults to None.
    matrix : (4, 4) or (n_envs, 4, 4) float, optional
        World-space homogeneous transform: (4, 4) for mesh nodes, and (4, 4) or (n_envs, 4, 4) for camera nodes.
        Defaults to identity.
    """

    def __init__(
        self,
        camera: Camera | None = None,
        mesh: Mesh | None = None,
        light: Light | None = None,
        matrix: np.ndarray | None = None,
    ):
        self.camera = camera
        self.mesh = mesh
        self.light = light
        self._matrix: np.ndarray = np.eye(4) if matrix is None else matrix

    @property
    def matrix(self) -> np.ndarray:
        """(4, 4) or (n_envs, 4, 4) float : Copy of the node's world-space transform."""
        return self._matrix.copy()

    @matrix.setter
    def matrix(self, value: np.ndarray) -> None:
        # Poses update every simulation frame, so store the array directly without copying.
        self._matrix = value


class Scene:
    """Flat collection of mesh, camera, and light nodes rendered by the OpenGL rasterizer.

    Parameters
    ----------
    bg_color : (4,) float, optional
        Background RGBA color. Defaults to opaque white.
    ambient_light : (3,) float, optional
        Ambient RGB irradiance. Defaults to black.
    n_envs : int, optional
        Number of rendered environments. Defaults to 1.
    """

    def __init__(
        self,
        bg_color: np.ndarray | tuple[float, ...] | None = None,
        ambient_light: np.ndarray | tuple[float, ...] | None = None,
        n_envs: int = 1,
    ):
        self.bg_color = np.ones(4) if bg_color is None else format_color_vector(bg_color, 4)
        self.ambient_light = np.zeros(3) if ambient_light is None else format_color_vector(ambient_light, 3)
        self.n_envs = n_envs

        # Map each node to its monotonic insertion order for deterministic tie-breaking during draw sorting.
        self._node_order: dict[Node, int] = {}
        self._next_order = 0

        self.mesh_nodes: dict[Node, None] = {}
        self.light_nodes: dict[Node, None] = {}
        self._camera_nodes: dict[Node, None] = {}
        self._main_camera_node: Node | None = None

        self._bounds: np.ndarray | None = None
        self._revision = 0
        self._nodes_revision = 0
        self._topology_revision = 0
        self._lights_revision = 0

        self.has_meshes_changed = False
        """bool : Whether mesh membership changed since the compiled render state was last built."""
        self.updated_textures: set = set()
        """set of Texture : Textures with pending host-side edits to upload before the next draw."""

    @property
    def nodes(self):
        """KeysView of Node : All nodes currently registered in the scene."""
        return self._node_order.keys()

    @property
    def revision(self) -> int:
        """int : Monotonic counter incremented on any visual change to the scene."""
        return self._revision

    @property
    def nodes_revision(self) -> int:
        """int : Monotonic counter incremented when nodes are added, removed, or moved."""
        return self._nodes_revision

    @property
    def topology_revision(self) -> int:
        """int : Monotonic counter incremented only when nodes are added or removed."""
        return self._topology_revision

    @property
    def lights_revision(self) -> int:
        """int : Monotonic counter incremented when lights are added, removed, or modified."""
        return self._lights_revision

    @property
    def shadowed_light_nodes(self) -> list[Node]:
        """list of Node : Up to MAX_N_SHADOW_LIGHTS shadow-casting light nodes in insertion order."""
        return [node for node in self.light_nodes if node.light.enable_shadows][:MAX_N_SHADOW_LIGHTS]

    @property
    def meshes(self) -> set[Mesh]:
        """set of Mesh : Distinct meshes referenced by scene nodes."""
        return {node.mesh for node in self.mesh_nodes}

    @property
    def main_camera_node(self) -> Node | None:
        """Node | None : Active camera node used when no explicit camera is supplied."""
        return self._main_camera_node

    @main_camera_node.setter
    def main_camera_node(self, node: Node):
        assert node in self._node_order
        self._main_camera_node = node

    @property
    def bounds(self) -> np.ndarray:
        """(2, 3) float : Axis-aligned bounding box of non-marker scene meshes (floors counted by centroid)."""
        if self._bounds is None:
            boxes = []
            for node in self.mesh_nodes:
                mesh = node.mesh
                if mesh.is_marker or all(p.is_empty for p in mesh.primitives):
                    continue
                pose = node._matrix
                if any(p.is_floor for p in mesh.primitives):
                    pt = pose[:3, :3] @ mesh.centroid + pose[:3, 3]
                    boxes.append(np.stack((pt, pt), axis=0))
                else:
                    boxes.append(transform_box(mesh.bounds, pose[np.newaxis]))
            if boxes:
                stacked = np.stack(boxes, axis=0)
                self._bounds = np.stack((stacked[:, 0].min(axis=0), stacked[:, 1].max(axis=0)), axis=0)
            else:
                self._bounds = np.zeros((2, 3))
        return self._bounds

    @bounds.setter
    def bounds(self, value: np.ndarray | None):
        # Allow bulk pose updaters to populate cached bounds directly without per-node recomputation.
        self._bounds = value

    @property
    def centroid(self) -> np.ndarray:
        """(3,) float : Midpoint of the scene bounding box."""
        return 0.5 * (self.bounds[0] + self.bounds[1])

    @property
    def scale(self) -> float:
        """float : Diagonal length of the scene bounding box, floored away from zero."""
        return max(float(np.linalg.norm(self.bounds[1] - self.bounds[0])), 1e-7)

    def bump_revision(self) -> None:
        """Record an out-of-band scene mutation such as an in-place vertex buffer upload."""
        self._revision += 1

    def bump_lights_revision(self) -> None:
        """Record an out-of-band light parameter or pose mutation."""
        self._revision += 1
        self._lights_revision += 1

    def has_node(self, node: Node) -> bool:
        """Return whether a node is registered in the scene."""
        return node in self._node_order

    def add(self, obj: Mesh | Light | Camera | Node, pose: np.ndarray | None = None) -> Node:
        """Wrap a mesh, light, or camera in a node (or accept an existing node) and register it.

        Parameters
        ----------
        obj : Mesh or Light or Camera or Node
            Item to insert into the scene.
        pose : (4, 4) or (n_envs, 4, 4) float, optional
            Initial world-space transform ((4, 4) for meshes, (4, 4) or (n_envs, 4, 4) for cameras). Defaults to
            identity.

        Returns
        -------
        node : Node
            The registered scene node.
        """
        if isinstance(obj, Node):
            node = obj
        else:
            assert isinstance(obj, (Mesh, Light, Camera))
            node = Node(
                mesh=obj if isinstance(obj, Mesh) else None,
                light=obj if isinstance(obj, Light) else None,
                camera=obj if isinstance(obj, Camera) else None,
                matrix=pose,
            )
        self.add_node(node)
        return node

    def add_node(self, node: Node) -> None:
        """Register an existing node in the scene."""
        assert node not in self._node_order
        self._node_order[node] = self._next_order
        self._next_order += 1

        if node.mesh is not None:
            self.mesh_nodes[node] = None
            self.has_meshes_changed = True
        if node.light is not None:
            self.light_nodes[node] = None
            self._lights_revision += 1
        if node.camera is not None:
            self._camera_nodes[node] = None
            if self._main_camera_node is None:
                self._main_camera_node = node

        self._bounds = None
        self._revision += 1
        self._nodes_revision += 1
        self._topology_revision += 1

    def remove_node(self, node: Node) -> None:
        """Unregister a node from the scene."""
        del self._node_order[node]

        if node.mesh is not None:
            del self.mesh_nodes[node]
            self.has_meshes_changed = True
        if node.light is not None:
            del self.light_nodes[node]
            self._lights_revision += 1
        if node.camera is not None:
            del self._camera_nodes[node]
            if self._main_camera_node is node:
                self._main_camera_node = next(iter(self._camera_nodes), None)

        self._bounds = None
        self._revision += 1
        self._nodes_revision += 1
        self._topology_revision += 1

    def get_pose(self, node: Node) -> np.ndarray:
        """Return a copy of a node's world-space transform."""
        assert node in self._node_order
        return node.matrix

    def set_pose(self, node: Node, pose: np.ndarray) -> None:
        """Update a node's world-space transform."""
        assert node in self._node_order and node.light is None
        node.matrix = pose
        if node.mesh is not None:
            # Moving a mesh changes what every renderer draws, while moving a camera changes the viewpoint only
            self._bounds = None
            self._revision += 1
            self._nodes_revision += 1

    def sorted_mesh_nodes(self, env_idx: int = -1) -> list[Node]:
        """Return mesh nodes ordered front-to-back for opaques and back-to-front for transparents.

        Parameters
        ----------
        env_idx : int, optional
            Environment index selecting the camera pose for batched cameras, -1 for env 0. Defaults to -1.
        """
        nodes = list(self.mesh_nodes)
        if not nodes:
            return nodes

        cam_pose = self._main_camera_node._matrix
        if cam_pose.ndim == 3:
            cam_pose = cam_pose[max(env_idx, 0)]

        # OpenGL cameras look down -Z, so forward distance along the view ray is dot(p - eye, -z_axis).
        forward = -cam_pose[:3, 2]
        eye = cam_pose[:3, 3]

        poses = np.stack([node._matrix for node in nodes], axis=0)
        local_centers = np.array([node.mesh.centroid for node in nodes])
        world_centers = np.einsum("nij,nj->ni", poses[:, :3, :3], local_centers) + poses[:, :3, 3]
        view_depth = (world_centers - eye) @ forward

        transparent = np.fromiter((node.mesh.is_transparent for node in nodes), dtype=bool, count=len(nodes))
        order_key = np.fromiter((self._node_order[node] for node in nodes), dtype=np.int64, count=len(nodes))
        depth_key = np.where(transparent, -view_depth, view_depth)
        idx = np.lexsort((order_key, depth_key, transparent))
        return [nodes[i] for i in idx]
