from typing import ClassVar

import numpy as np
import OpenGL

import genesis as gs
from genesis.options.renderers import Rasterizer as RasterizerOptions
from genesis.vis.base_renderer import CameraImages
from genesis.vis.base_renderer import Renderer as BaseRenderer
from genesis.vis.camera import Camera

from .camera import FisheyeCamera, PerspectiveCamera
from .offscreen import OffscreenRenderer
from .renderer import Renderer


class Rasterizer(BaseRenderer[RasterizerOptions]):
    is_batched: ClassVar[bool] = True

    def __init__(self, visualizer, options, vis_options):
        super().__init__(visualizer, options, vis_options)
        self._viewer = visualizer.viewer
        self._context = visualizer.context
        self._camera_nodes = dict()
        self._camera_targets = dict()
        self._offscreen = self._viewer is None
        self._renderer = None
        self._buffer_updates = None

    @gs.assert_unbuilt
    def build(self):
        if self._context is not None:
            if self._offscreen:
                self._renderer = OffscreenRenderer(seg_node_map=self._context.seg_node_map)
            self.visualizer = self._context.visualizer

        self._is_built = True

    def add_camera(self, camera):
        if camera.model == "fisheye":
            (fx, _, cx), (_, fy, cy), _ = camera.lens.intrinsics
            camera_node = FisheyeCamera((fx, fy, cx, cy), camera.lens.distortion, znear=camera.near, zfar=camera.far)
        else:
            camera_node = PerspectiveCamera(
                yfov=np.deg2rad(camera.fov), znear=camera.near, zfar=camera.far, aspect_ratio=camera.aspect_ratio
            )
        self._camera_nodes[camera.uid] = self._context.add_node(camera_node)
        self._camera_targets[camera.uid] = Renderer(camera.res[0], camera.res[1], self._context.jit)
        # A camera sensor shows the scene as it looks, without markers
        self._context.add_view(camera, is_debug=isinstance(camera, Camera) and camera.debug)

    def update_camera(self, camera):
        if camera.model != "fisheye":
            self._camera_nodes[camera.uid].camera.yfov = np.deg2rad(camera.fov)
        self._context.set_node_pose(self._camera_nodes[camera.uid], camera.transform)
        self._context.update_camera_frustum(camera)

    def remove_camera(self, camera):
        self._context.remove_node(self._camera_nodes[camera.uid])
        del self._camera_nodes[camera.uid]
        self._context.remove_view(camera)
        if self._offscreen:
            self._camera_targets[camera.uid].delete()
        else:
            self._viewer.close_offscreen(self._camera_targets[camera.uid])
        del self._camera_targets[camera.uid]

    @gs.assert_built
    def render_camera(self, camera, rgb=True, depth=False, segmentation=False, normal=False, antialiasing=False):
        """Render the requested images of a camera, in the current state of the scene.

        A camera sensor gets one image per environment, rendered from the pose it holds in each. A camera of the scene
        gets the same, or the image of the environment it is bound to, if it renders them apart (see 'Camera.build'). It
        gets one image of the environments laid out side by side otherwise.
        """
        self._context.update()
        self.update_camera(camera)

        rgb_arr, depth_arr, seg_idxc_arr, normal_arr = None, None, None, None
        debug_view, split_envs, env_idx = False, True, None
        if isinstance(camera, Camera):
            debug_view = camera.debug
            split_envs = camera._is_split and self._visualizer.scene.n_envs > 0
            if split_envs and camera.env_idx is not None:
                env_idx = self._context.rendered_envs_idx.index(camera.env_idx)
        if self._offscreen:
            # Set the context
            self._renderer.make_current()

            try:
                if rgb or depth or normal:
                    retval = self._renderer.render(
                        self._context._scene,
                        self._camera_targets[camera.uid],
                        camera_node=self._camera_nodes[camera.uid],
                        split_envs=split_envs,
                        rgb=rgb,
                        normal=normal,
                        seg=False,
                        depth=depth,
                        plane_reflection=rgb and self._context.plane_reflection,
                        shadow=rgb and self._context.shadow,
                        env_idx=env_idx,
                        debug_view=debug_view,
                    )

                if segmentation:
                    seg_idxc_rgb_arr, *_ = self._renderer.render(
                        self._context._scene,
                        self._camera_targets[camera.uid],
                        camera_node=self._camera_nodes[camera.uid],
                        split_envs=split_envs,
                        rgb=False,
                        normal=False,
                        seg=True,
                        depth=False,
                        plane_reflection=False,
                        shadow=False,
                        env_idx=env_idx,
                        debug_view=debug_view,
                    )
            finally:
                # Unset the context
                self._renderer.make_uncurrent()
        else:
            # Render
            if rgb or depth or normal:
                retval = self._viewer.render_offscreen(
                    self._camera_nodes[camera.uid],
                    self._camera_targets[camera.uid],
                    rgb=rgb,
                    depth=depth,
                    normal=normal,
                    seg=False,
                    split_envs=split_envs,
                    env_idx=env_idx,
                    debug_view=debug_view,
                )

            if segmentation:
                seg_idxc_rgb_arr, *_ = self._viewer.render_offscreen(
                    self._camera_nodes[camera.uid],
                    self._camera_targets[camera.uid],
                    rgb=False,
                    depth=False,
                    normal=False,
                    seg=True,
                    split_envs=split_envs,
                    env_idx=env_idx,
                    debug_view=debug_view,
                )

        if segmentation:
            seg_idxc_arr = self._context.seg_idxc_rgb_arr_to_idxc_arr(seg_idxc_rgb_arr)

        if rgb:
            rgb_arr = retval[0]
        if depth:
            depth_arr = retval[int(rgb)]
        if normal:
            normal_arr = retval[int(rgb + depth)]
        return CameraImages(rgb_arr, depth_arr, seg_idxc_arr, normal_arr)

    def destroy(self):
        for node in self._camera_nodes.values():
            self._context.remove_node(node)
        self._camera_nodes.clear()

        if self._offscreen:
            if self._renderer is not None:
                # Freeing this renderer's GL resources (its camera targets and its own context) requires its
                # context to be current, but the current context is process/thread-global and may belong to
                # another renderer (e.g. one mid-render). Save it, free on our context, then restore it after
                # destroying our context so the other renderer is left current rather than stranded. The saved
                # restore callable is self-contained, so it still works once our own platform is gone.
                try:
                    restore_context = self._renderer.save_current_context()
                    self._renderer.make_current()
                    for camera_target in self._camera_targets.values():
                        try:
                            camera_target.delete()
                        except (OpenGL.error.NullFunctionError, OSError):
                            pass
                    self._context.jit.delete()
                    self._renderer.delete()
                    if restore_context is not None:
                        restore_context()
                except (OpenGL.error.GLError, OpenGL.error.NullFunctionError, ImportError):
                    pass
                del self._renderer
                self._renderer = None
        else:
            for camera_target in self._camera_targets.values():
                try:
                    if self._viewer is not None:
                        self._viewer.close_offscreen(camera_target)
                except (OpenGL.error.NullFunctionError, OSError):
                    pass
        self._camera_targets.clear()
        self._is_built = False

    @property
    def viewer(self):
        return self._viewer

    @property
    def offscreen(self):
        return self._offscreen
