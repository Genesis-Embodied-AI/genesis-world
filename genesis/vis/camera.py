import os
import time
from functools import cached_property

import numpy as np
import torch

import genesis as gs
import genesis.utils.geom as gu
from genesis.constants import IMAGE_TYPE
from genesis.repr_base import RBC
from genesis.utils.image_exporter import as_grayscale_image
from genesis.utils.misc import BuildableMixin, get_entry_point_name, sanitize_index, tensor_to_array
from genesis.utils.video_encoder import VideoEncoder

RECORDING_DEFAULT_FPS = 60


class Camera(BuildableMixin, RBC):
    """
    A camera which can be used to render RGB, depth, and segmentation images.

    Supports either rasterizer or raytracer for rendering, specified by `scene.renderer`.

    Parameters
    ----------
    visualizer : genesis.Visualizer
        The visualizer object that the camera is associated with.
    idx : int
        The index of the camera.
    model : str
        The projection of the camera: 'pinhole' or 'fisheye'.
    res : tuple of int, shape (2,)
        The resolution of the camera, specified as a tuple (width, height).
    pos : tuple of float, shape (3,)
        The position of the camera in the scene, specified as (x, y, z).
    lookat : tuple of float, shape (3,)
        The point in the scene that the camera is looking at, specified as (x, y, z).
    up : tuple of float, shape (3,)
        The up vector of the camera, defining its orientation, specified as (x, y, z).
    fov : float
        The vertical field of view of the camera in degrees, in (0, 180) for a pinhole camera and in (0, 360] for an
        equidistant fisheye camera.
    lens : genesis.options.ThinLens | None
        The lens of a pinhole camera, which makes it a thin-lens camera blurring what lies away from its focus distance,
        None for a sharp image.
    GUI : bool
        Whether to display the camera's rendered image in a separate GUI window.
    spp : int, optional
        Samples per pixel. Only available when using the RayTracer renderer. Defaults to 256.
    denoise : bool
        Whether to denoise the camera's rendered image. Only available when using the RayTracer renderer.
        Defaults to True.  If OptiX denoiser is not available on your platform, consider enabling the OIDN denoiser
        option when building RayTracer.
    near : float
        Distance from camera center to near plane in meters.
        Only available when using rasterizer in Rasterizer and BatchRender renderer. Defaults to 0.05.
    far : float
        Distance from camera center to far plane in meters.
        Only available when using rasterizer in Rasterizer and BatchRender renderer. Defaults to 100.0.
    transform : np.ndarray, shape (4, 4), optional
        The transform matrix of the camera.
    env_idx : int, optional
        The index of the environment to track the camera.
    debug : bool, optional
        Whether the camera is a debug camera, which draws what the interactive viewer draws without its interaction:
        the markers, and each entity in its debug representation while the viewer shows it (see ``VisOptions.debug``).
        The Rasterizer renders it whatever the renderer of the scene, so that it records the simulation at any
        resolution and from any pose without interfering with what robots perceive from their environment. Defaults to
        False.
    """

    def __init__(
        self,
        visualizer,
        idx=0,
        model="pinhole",
        res=(320, 320),
        pos=(0.5, 2.5, 3.5),
        lookat=(0.5, 0.5, 0.5),
        up=(0.0, 0.0, 1.0),
        fov=30,
        lens=None,
        GUI=False,
        spp=256,
        denoise=True,
        near=0.05,
        far=100.0,
        transform=None,
        env_idx=None,
        debug=False,
    ):
        self._idx = idx
        self._uid = gs.UID()
        self._model = "thinlens" if isinstance(lens, gs.options.ThinLens) else model
        self._res = res
        self._fov = fov
        self._lens = lens
        self._GUI = GUI
        self._spp = spp
        self._denoise = denoise
        self._near = near
        self._far = far
        # The pose is kept in double precision whatever the precision of the simulation, so that the rendered view does
        # not depend on it: a rounding error of single precision on the camera pose is enough to move the edges of the
        # geometry across the samples of a pixel. The public getters return the precision of the simulation.
        self._initial_pos = tensor_to_array(pos, dtype=np.float64)
        self._initial_lookat = tensor_to_array(lookat, dtype=np.float64)
        self._initial_up = tensor_to_array(up, dtype=np.float64)
        self._initial_transform = None
        if transform is not None:
            self._initial_transform = tensor_to_array(transform, dtype=np.float64)
        self._aspect_ratio = self._res[0] / self._res[1]  # width / height
        self._visualizer = visualizer
        self._debug = debug

        self._rasterizer = None
        self._raytracer = None
        self._batch_renderer = None

        self._env_idx = int(env_idx) if env_idx is not None else None
        # The index of the environment among the rendered ones, for a camera rendering its environment alone
        self._render_env_idx = None
        self._envs_offset = None

        self._is_recording = False
        self._recorded_fps = 0.0
        self._recorded_steps_per_frame = 1
        self._recorded_t_next = 0
        self._recorded_encoders = []

        self._attached_link = None
        self._attached_offset_T = None

        self._followed_entity = None
        self._follow_pos_rel = None
        self._follow_fixed_axis = None
        self._follow_smoothing = None
        self._follow_fix_orientation = None

        if model not in ("pinhole", "fisheye"):
            gs.raise_exception(f"Invalid camera model: {model}")
        if isinstance(lens, gs.options.ThinLens) and model != "pinhole":
            gs.raise_exception("A thin lens applies to the pinhole camera model alone.")
        if isinstance(lens, gs.options.FisheyeLens) and model != "fisheye":
            gs.raise_exception("A fisheye lens applies to the fisheye camera model alone.")
        if model == "pinhole" and not 0.0 < fov < 180.0:
            gs.raise_exception(f"The field of view of a pinhole camera must lie in (0, 180) degrees, got {fov}.")

        # The field of view of a calibrated fisheye lens spans the shorter side of the image through its principal
        # point, as that of an equidistant fisheye spans the circle inscribed in the image
        if isinstance(lens, gs.options.FisheyeLens):
            (fx, _, cx), (_, fy, cy), _ = lens.intrinsics
            width, height = res
            edges_pixel = ((cx, 0.0), (cx, height)) if height <= width else ((0.0, cy), (width, cy))
            _, edges_angle = gu.fisheye_pixels_to_rays(np.array(edges_pixel), (fx, fy, cx, cy), lens.distortion)
            self._fov = np.rad2deg(edges_angle.sum())

        # A fisheye camera without calibration is equidistant
        if model == "fisheye" and lens is None:
            self._lens = gs.options.FisheyeLens.equidistant(res, fov)

        # A thin lens focuses on the point the camera looks at unless it states its focus distance
        if isinstance(lens, gs.options.ThinLens) and lens.focus_dist is None:
            focus_dist = float(np.linalg.norm(np.subtract(lookat, pos)))
            self._lens = lens.model_copy(update=dict(focus_dist=focus_dist))

    @gs.assert_unbuilt
    def build(self):
        self._rasterizer = self._visualizer.rasterizer
        if not self._debug:
            self._raytracer = self._visualizer.raytracer
            self._batch_renderer = self._visualizer.batch_renderer

        if self._batch_renderer is not None:
            self._is_batched = self._visualizer.scene.n_envs > 0
            if self._env_idx is not None:
                gs.raise_exception("Binding a camera to one specific environment index not supported by BatchRender.")
        else:
            self._rasterizer.add_camera(self)
            if self._raytracer is not None:
                self._is_batched = False
                self._raytracer.add_camera(self)
            else:
                self._is_batched = (
                    self._visualizer.scene.n_envs > 0 and self._visualizer._context.split_envs and self._env_idx is None
                )
            if self._visualizer.scene.n_envs > 0:
                if self._env_idx is None:
                    if not self._is_batched:
                        self._env_idx = int(self._visualizer._context.rendered_envs_idx[0])
                        if self._visualizer.scene.n_envs > 1:
                            gs.logger.info(
                                "Raytracer and Rasterizer requires binding to the camera with a specific environment "
                                "index. Defaulting to 'rendered_envs_idx[0]'. Please specify 'env_idx' if necessary."
                            )
                elif self._env_idx not in self._visualizer._context.rendered_envs_idx:
                    gs.raise_exception("Environment index bound to the camera not in 'VisOptions.rendered_envs_idx'.")
                # A bound camera renders its environment alone when the environments are rendered separately. The
                # raytracer lays out every environment side by side, so the channels the rasterizer renders for a
                # raytraced camera keep that layout.
                if self._raytracer is None and self._env_idx is not None and self._visualizer._context.split_envs:
                    self._render_env_idx = self._visualizer._context.rendered_envs_idx.index(self._env_idx)
            else:
                assert self._env_idx is None

        if self._is_batched and self._env_idx is None:
            batch_size = (len(self._visualizer._context.rendered_envs_idx),)
        else:
            batch_size = ()
        self._pos = np.empty((*batch_size, 3), dtype=np.float64)
        self._lookat = np.empty((*batch_size, 3), dtype=np.float64)
        self._up = np.empty((*batch_size, 3), dtype=np.float64)
        self._transform = np.empty((*batch_size, 4, 4), dtype=np.float64)
        self._quat = np.empty((*batch_size, 4), dtype=np.float64)

        if self._is_batched and self._env_idx is None:
            envs_offset = self._visualizer._scene.envs_offset[self._visualizer._context.rendered_envs_idx]
        else:
            envs_offset = self._visualizer._scene.envs_offset[self._env_idx or 0]
        self._envs_offset = tensor_to_array(envs_offset, dtype=np.float64)

        # Must consider the building process done before setting initial pose, otherwise it will fail
        self._is_built = True
        self.set_pose(
            transform=self._initial_transform, pos=self._initial_pos, lookat=self._initial_lookat, up=self._initial_up
        )
        if self._followed_entity is not None:
            self.follow_entity(
                self._followed_entity, self._follow_fixed_axis, self._follow_smoothing, self._follow_fix_orientation
            )

        # FIXME: For some reason, it is necessary to update the camera twice...
        if self._raytracer is not None:
            self._raytracer.update_camera(self)

    def destroy(self):
        # Finalizing here is what makes stopping a recording explicitly optional: a camera going away still leaves a
        # playable video behind rather than a truncated file and a thread nobody joins.
        if self._recorded_encoders:
            try:
                self.stop_recording()
            except gs.GenesisException as e:
                # Tearing down carries on regardless, so that a video failing to encode takes neither the other
                # cameras nor the renderers down with it. The encoding error itself was reported when it happened.
                gs.logger.warning(f"{e}")
        self._is_built = False

    def attach(self, rigid_link, offset_T):
        """
        Attach the camera to a rigid link in the scene.

        Once attached, the camera's position and orientation can be updated relative to the attached link using
        `move_to_attach()`. This is useful for mounting the camera to dynamic entities like robots or articulated
        objects.

        Parameters
        ----------
        rigid_link : genesis.RigidLink
            The rigid link to which the camera should be attached.
        offset_T : np.ndarray, shape (4, 4)
            The transformation matrix specifying the camera's pose relative to the rigid link.
        """
        if self._followed_entity is not None:
            gs.raise_exception("Impossible to attach a camera that is already following an entity.")

        self._attached_link = rigid_link
        self._attached_offset_T = tensor_to_array(offset_T, dtype=np.float64)

    def detach(self):
        """
        Detach the camera from the currently attached rigid link.

        After detachment, the camera will stop following the motion of the rigid link and maintain its current world
        pose. Calling this method has no effect if the camera is not currently attached.
        """
        self._attached_link = None
        self._attached_offset_T = None

    def move_to_attach(self):
        """
        Move the camera to follow the currently attached rigid link.

        This method updates the camera's pose using the transform of the attached rigid link combined with the
        specified offset. It should only be called after `attach()` has been used.

        Raises
        ------
        Exception
            If the camera has not been attached to a rigid link.
        """
        if self._attached_link is None:
            gs.raise_exception("Camera not attached to any rigid link.")

        if self._is_batched and self._env_idx is None:
            link_pos = self._attached_link.get_pos(self._visualizer._context.rendered_envs_idx, relative=False)
            link_quat = self._attached_link.get_quat(self._visualizer._context.rendered_envs_idx, relative=False)
        else:
            link_pos = self._attached_link.get_pos(self._env_idx, relative=False).reshape((-1,))
            link_quat = self._attached_link.get_quat(self._env_idx, relative=False).reshape((-1,))
        link_T = gu.trans_quat_to_T(
            tensor_to_array(link_pos, dtype=np.float64), tensor_to_array(link_quat, dtype=np.float64)
        )
        transform = link_T @ self._attached_offset_T
        self.set_pose(transform=transform)

    def follow_entity(self, entity, fixed_axis=(None, None, None), smoothing=None, fix_orientation=False):
        """
        Set the camera to follow a specified rigid entity.

        Parameters
        ----------
        entity : genesis.Entity
            The entity to follow.
        fixed_axis : (float, float, float), optional
            The fixed axis for the camera's movement. For each axis, if None, the camera will move freely. If a float,
            the viewer will be fixed on at that value. For example, [None, None, None] will allow the camera to move
            freely while following, [None, None, 0.5] will fix the viewer's z-axis at 0.5.
        smoothing : float, optional
            The smoothing factor for the camera's movement. If None, no smoothing will be applied.
        fix_orientation : bool, optional
            If True, the camera will maintain its orientation relative to the world. If False, the camera will look at
            the base link of the entity.
        """
        if self._attached_link is not None:
            gs.raise_exception("Impossible to following an entity with a camera that is already attached.")

        # The pose of the entity in the environments the camera renders is only known once the scene is built, the
        # variant of a heterogeneous entity standing wherever its morph puts it, so the offset is measured then
        pos_rel = None
        if self._is_built:
            if self._is_batched and self._env_idx is None:
                entity_pos = entity.get_pos(self._visualizer._context.rendered_envs_idx, relative=False)
            else:
                entity_pos = entity.get_pos(self._env_idx, relative=False).reshape((-1,))
            pos_rel = self._pos - tensor_to_array(entity_pos, dtype=np.float64)
            if (np.abs(pos_rel) < gs.EPS).all(axis=-1).any():
                gs.raise_exception("Camera must not be co-located with base link of entity to which it is attached.")

        self._followed_entity = entity
        self._follow_pos_rel = pos_rel
        self._follow_fixed_axis = fixed_axis
        self._follow_smoothing = smoothing
        self._follow_fix_orientation = fix_orientation

    def unfollow_entity(self):
        """
        Stop following any rigid entity with the camera.

        Calling this method has no effect if the camera is not currently following any entity.
        """
        self._followed_entity = None
        self._follow_pos_rel = None
        self._follow_fixed_axis = None
        self._follow_smoothing = None
        self._follow_fix_orientation = None

    @gs.assert_built
    def update_following(self):
        """
        Update the camera position to follow the specified rigid entity.
        """
        if self._followed_entity is None:
            gs.raise_exception("Camera not following any rigid entity.")

        # Keep the camera orientation fixed by overriding the lookat point if requested
        env_idx = self._env_idx if self._is_batched and self._env_idx is not None else ()
        if self._follow_fix_orientation:
            camera_transform = self._transform[env_idx].copy()
            camera_lookat = None
            camera_pos = camera_transform[..., :3, 3]
        else:
            camera_lookat = self._lookat[env_idx].copy()
            camera_pos = self._pos[env_idx].copy()

        # Query entity and relative camera positions
        if self._is_batched and self._env_idx is None:
            entity_pos = self._followed_entity.get_pos(self._visualizer._context.rendered_envs_idx, relative=False)
        else:
            entity_pos = self._followed_entity.get_pos(self._env_idx, relative=False).reshape((-1,))
        entity_pos = tensor_to_array(entity_pos, dtype=np.float64)
        follow_pos_rel = self._follow_pos_rel

        # Smooth camera movement with a low-pass filter, in particular Exponential Moving Average (EMA) if requested
        camera_pos -= follow_pos_rel
        if self._follow_smoothing is not None:
            camera_pos[:] = self._follow_smoothing * camera_pos + (1.0 - self._follow_smoothing) * entity_pos
            if not self._follow_fix_orientation:
                camera_lookat[:] = self._follow_smoothing * camera_lookat + (1.0 - self._follow_smoothing) * entity_pos
        else:
            camera_pos[:] = entity_pos
            if not self._follow_fix_orientation:
                camera_lookat[:] = entity_pos
        camera_pos += follow_pos_rel

        # Fix the camera's position along the specified axis if requested
        for i_a, fixed_axis in enumerate(self._follow_fixed_axis):
            if fixed_axis is not None:
                camera_pos[..., i_a] = fixed_axis

        # Update the pose of all camera at once
        if self._follow_fix_orientation:
            self.set_pose(transform=camera_transform)
        else:
            self.set_pose(pos=camera_pos, lookat=camera_lookat)

    @gs.assert_built
    def _batch_render(
        self,
        rgb=True,
        depth=False,
        segmentation=False,
        normal=False,
        antialiasing=True,
    ):
        """
        Render the camera view with batch renderer.
        """
        assert self._visualizer._batch_renderer is not None

        # Render all cameras at once no matter what
        buffers = list(self._batch_renderer.render(rgb, depth, segmentation, normal, antialiasing))

        # Only return current camera data
        for i, buffer in enumerate(buffers):
            if buffer is not None:
                buffers[i] = buffer[self.idx]

        return tuple(buffers)

    @gs.assert_built
    def render(
        self,
        rgb=True,
        depth=False,
        segmentation=False,
        colorize_seg=False,
        normal=False,
        antialiasing=False,
    ):
        """
        Render the camera view.

        Note
        ----
        The segmentation mask can be colorized, and if not colorized, it will store a segmentation index in each pixel
        based on the segmentation level specified in `VisOptions.segmentation_level`. `scene.segmentation_idx_dict` maps
        each index to its entity, (entity, link) or (entity, link, geom).

        Note
        ----
        If `split_envs` in `VisOptions` is set to True, an unbound camera returns a stack of images, with the
        number of images equal to `len(rendered_envs_idx)`. A bound camera returns one image of its environment.

        Parameters
        ----------
        rgb : bool, optional
            Whether to render RGB image(s).
        depth : bool, optional
            Whether to render depth image(s).
        segmentation : bool, optional
            Whether to render the segmentation mask(s).
        colorize_seg : bool, optional
            If True, the segmentation mask will be colorized.
        normal : bool, optional
            Whether to render the surface normal.
        antialiasing : bool, optional
            Whether to apply anti-aliasing. Only supported by 'BatchRenderer' for now.

        Returns
        -------
        rgb_arr : np.ndarray
            The rendered RGB image(s).
        depth_arr : np.ndarray
            The rendered depth image(s).
        seg_arr : np.ndarray
            The rendered segmentation mask(s).
        normal_arr : np.ndarray
            The rendered surface normal(s).
        """
        # Render the current frame
        rgb_arr, depth_arr, seg_arr, seg_color_arr, seg_idxc_arr, normal_arr = None, None, None, None, None, None
        if self._batch_renderer is not None:
            rgb_arr, depth_arr, seg_idxc_arr, normal_arr = self._batch_render(
                rgb, depth, segmentation, normal, antialiasing
            )
        elif self._raytracer is not None:
            if rgb:
                self._raytracer.update_scene()
                rgb_arr = self._raytracer.render_camera(self)

            if depth or segmentation or normal:
                self._rasterizer.update_scene()
                _, depth_arr, seg_idxc_arr, normal_arr = self._rasterizer.render_camera(
                    self, False, depth, segmentation, normal=normal, split_envs=self._is_batched
                )
        else:
            self._rasterizer.update_scene()
            rgb_arr, depth_arr, seg_idxc_arr, normal_arr = self._rasterizer.render_camera(
                self, rgb, depth, segmentation, normal=normal, split_envs=self._is_batched, env_idx=self._render_env_idx
            )

        # Colorize the segmentation map is necessary
        if seg_idxc_arr is not None:
            if colorize_seg or (self._GUI and self._visualizer.has_display):
                seg_color_arr = self._visualizer.colorize_seg_idxc_arr(seg_idxc_arr)
            seg_arr = seg_color_arr if colorize_seg else seg_idxc_arr

        # Display images if requested and supported
        if self._GUI and self._visualizer.has_display:
            # Postpone import of OpenCV at runtime to reduce hard system dependencies
            import cv2

            title = f"Genesis - Camera {self._idx}"
            if self._debug:
                title += " (debug)"
            if self._is_batched:
                rendered_envs_idx = self._visualizer._context.rendered_envs_idx
                title += f" - Environments {rendered_envs_idx}"
            for img_type, (flag, buffer) in enumerate(
                ((rgb, rgb_arr), (depth, depth_arr), (segmentation, seg_color_arr), (normal, normal_arr))
            ):
                if flag:
                    buffer = tensor_to_array(buffer)
                    if img_type == IMAGE_TYPE.DEPTH:
                        buffer = as_grayscale_image(buffer, black_to_white=False)
                    else:
                        buffer = np.flip(buffer, axis=-1)
                    if self._is_batched:
                        buffer = np.concatenate(list(buffer), axis=1)
                    cv2.imshow(f"{title} [{IMAGE_TYPE(img_type)}]", buffer)
            cv2.waitKey(1)

        return rgb_arr if rgb else None, depth_arr, seg_arr, normal_arr

    def distance_center_to_plane(self, center_dis):
        """Convert the distance of each pixel to the camera along its ray into the depth along the line of sight.

        Parameters
        ----------
        center_dis : np.ndarray | torch.Tensor, shape (..., height, width)
            The distance of each pixel to the camera along its ray.
        """
        rays_cosine = self._rays_cosine
        if isinstance(center_dis, torch.Tensor):
            rays_cosine = torch.as_tensor(rays_cosine, dtype=gs.tc_float, device=gs.device)
        return center_dis * rays_cosine

    @cached_property
    def _rays_cosine(self):
        (fx, _, cx), (_, fy, cy), _ = self.intrinsics
        return gu.pixels_ray_cosine(self._res, (fx, fy, cx, cy), self.distortion)

    @gs.assert_built
    def render_pointcloud(self, world_frame=True):
        """
        Render a partial point cloud from the camera view.

        Parameters
        ----------
        world_frame : bool, optional
            Whether the point cloud is on camera frame or world frame.

        Returns
        -------
        pc : np.ndarray
            Numpy array of shape (res[0], res[1], 3) or (N, res[0], res[1], 3).
            Represents the point cloud in each pixel.
        mask_arr : np.ndarray
            The valid depth mask. boolean array of same shape as depth_arr
        """
        # Compute the (denormalized) depth map
        if self._batch_renderer is not None:
            _, depth_arr, _, _ = self._batch_render(rgb=False, depth=True, segmentation=False, normal=False)
            # FIXME: Avoid converting to numpy
            depth_arr = tensor_to_array(depth_arr)
        else:
            self._rasterizer.update_scene()
            _, depth_arr, _, _ = self._rasterizer.render_camera(
                self,
                rgb=False,
                depth=True,
                segmentation=False,
                normal=False,
                split_envs=self._is_batched,
                env_idx=self._render_env_idx,
            )

        # Mask out invalid depth
        mask = (self.near < depth_arr) & (depth_arr < self.far * (1.0 - 1e-3))

        # Compute normalized pixel coordinates
        width, height = self.res
        v, u = np.meshgrid(np.arange(height, dtype=np.int32), np.arange(width, dtype=np.int32), indexing="ij")
        u = u.reshape((-1,))
        v = v.reshape((-1,))

        # Convert to the frame of the camera of OpenCV, from the depth along the line of sight of a pinhole camera, and
        # from the distance to the centre of projection along the ray of the pixel for a fisheye camera
        depth_grid = depth_arr[..., v, u]
        fx, fy, cx, cy = self.intrinsics[0, 0], self.intrinsics[1, 1], self.cx, self.cy
        if self._model == "fisheye":
            rays, _ = gu.fisheye_pixels_to_rays(
                np.stack((u + 0.5, v + 0.5), axis=-1), (fx, fy, cx, cy), self.distortion
            )
            points = depth_grid[..., None] * rays
        else:
            points = depth_grid[..., None] * np.stack(
                ((u + 0.5 - cx) / fx, (v + 0.5 - cy) / fy, np.ones(len(u))), axis=-1
            )

        point_cloud = np.concatenate((points, np.ones((*points.shape[:-1], 1))), axis=-1)
        if world_frame:
            T_OPENGL_TO_OPENCV = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float32)
            cam_pose = self.transform @ T_OPENGL_TO_OPENCV
            point_cloud = point_cloud @ cam_pose.swapaxes(-1, -2)

        point_cloud = point_cloud[..., :3].reshape((*depth_arr.shape, 3))
        return point_cloud, mask

    def set_pose(self, transform=None, pos=None, lookat=None, up=None, envs_idx=None):
        """
        Set the pose of the camera.
        Note that `transform` has a higher priority than `pos`, `lookat`, and `up`.
        If `transform` is provided, the camera pose will be set based on the transform matrix.
        Otherwise, the camera pose will be set based on `pos`, `lookat`, and `up`.

        Parameters
        ----------
        transform : np.ndarray, shape (4, 4) or (N, 4, 4), optional
            The transform matrix of the camera.
        pos : array-like, shape (3,) or (N, 3), optional
            The position of the camera.
        lookat : array-like, shape (3,) or (N, 3), optional
            The lookat point of the camera.
        up : array-like, shape (3,) or (N, 3), optional
            The up vector of the camera.
        envs_idx : array of indices in integers, optional
            The environment indices for which to update the pose. If not provided, the camera pose will be set for the
            specific environment bound to the camera if any, all the environments otherwise.
        """
        # Early return if nothing to do
        if pos is None and lookat is None and up is None and transform is None:
            return

        # Sanitize 'envs_idx' input argument
        if envs_idx is not None:
            if not self._is_batched:
                gs.raise_exception("Camera does not support batching. Impossible to specify 'envs_idx'.")
            if self._env_idx is not None:
                gs.raise_exception("Camera already bound to a specific environment. Impossible to specify 'envs_idx'.")
        if self._is_batched:
            if envs_idx is None:
                envs_idx = (self._env_idx,) if self._env_idx is not None else ()
                n_envs = len(self._visualizer._context.rendered_envs_idx)
            else:
                envs_idx = tensor_to_array(sanitize_index(envs_idx, -1, self._visualizer.scene.n_envs, 0, "envs_idx"))
                rendered_envs_idx = np.array(self._visualizer._context.rendered_envs_idx)
                is_rendered = envs_idx[:, None] == rendered_envs_idx
                if not is_rendered.any(axis=1).all():
                    gs.raise_exception("Environment index not in 'VisOptions.rendered_envs_idx'.")
                # The pose of the camera is stored per rendered environment, in the order of 'rendered_envs_idx'
                envs_idx = is_rendered.argmax(axis=1)
                n_envs = len(envs_idx)
        else:
            envs_idx = ()

        # Sanitize 'pos', 'lookat', 'up', 'transform' input arguments
        if pos is not None:
            pos = tensor_to_array(pos, dtype=np.float64)
            if pos.ndim > (1 + self._is_batched) or pos.shape[-1] != 3:
                gs.raise_exception(f"Pos shape {pos.shape} does not match (N, 3)")
            if self._is_batched and pos.ndim == 1:
                pos = np.broadcast_to(pos, (n_envs, 3))
        if lookat is not None:
            lookat = tensor_to_array(lookat, dtype=np.float64)
            if lookat.ndim > (1 + self._is_batched) or lookat.shape[-1] != 3:
                gs.raise_exception(f"Lookat shape {lookat.shape} does not match (N, 3)")
            if self._is_batched and lookat.ndim == 1:
                lookat = np.broadcast_to(lookat, (n_envs, 3))
        if up is not None:
            up = tensor_to_array(up, dtype=np.float64)
            if up.ndim > (1 + self._is_batched) or up.shape[-1] != 3:
                gs.raise_exception(f"Up shape {up.shape} does not match (N, 3)")
            if self._is_batched and up.ndim == 1:
                up = np.broadcast_to(up, (n_envs, 3))
        if transform is not None:
            if any(data is not None for data in (pos, lookat, up)):
                gs.raise_exception("Must specify either 'transform', or ('pos', 'lookat', 'up').")
            transform = tensor_to_array(transform, dtype=np.float64)
            if transform.ndim > (2 + self._is_batched) or transform.shape[-2:] != (4, 4):
                gs.raise_exception(f"Transform shape {transform.shape} does not match (N, 4, 4)")
            if self._is_batched and transform.ndim == 2:
                transform = np.broadcast_to(transform, (n_envs, 4, 4))
        if self._is_batched:
            for data in (transform, pos, lookat, up):
                if data is not None and len(data) != n_envs:
                    gs.raise_exception("Input data inconsistent with 'envs_idx'.")

        # Compute redundant quantities
        if transform is None:
            pos_ = pos if pos is not None else self._pos[envs_idx]
            lookat_ = lookat if lookat is not None else self._lookat[envs_idx]
            up_ = up if up is not None else self._up[envs_idx]
            transform = gu.pos_lookat_up_to_T(pos_, lookat_, up_)
        else:
            pos, lookat, up = gu.T_to_pos_lookat_up(transform)

        # Update camera transform
        if pos is not None:
            self._pos[envs_idx] = pos
        if lookat is not None:
            self._lookat[envs_idx] = lookat
        # Update up with the computed Y-axis from rotation matrix
        self._up[envs_idx] = transform[..., :3, 1]
        self._transform[envs_idx] = transform
        self._quat[envs_idx] = gu.R_to_quat(transform[..., :3, :3])

        # Refresh rendering backend to taken into account updated camera pose
        if self._raytracer is not None:
            self._raytracer.update_camera(self)
        if self._batch_renderer is None:
            self._rasterizer.update_camera(self)
        else:
            # The batch renderer keeps the images of its cameras until the scene or one of its cameras changes
            self._batch_renderer.reset()

    def update_recording(self):
        """
        Render and encode one frame if a recording is active and due, as part of refreshing the visualization.

        Only a step that advanced the simulation reaches this, so a frame holds the state that step produced, the
        final one included, and a step vetoed by a pre-step callback contributes nothing.
        """
        if not self._is_recording:
            return

        # The pace can be changed from the viewer while a recording is running, and one second of video stands for one
        # second of it, so how much simulated time a frame covers follows it rather than what it was when the recording
        # started. The framerate the video is encoded at was settled when its stream was opened.
        viewer = self._visualizer.viewer
        realtime_factor = (
            viewer.realtime_factor if viewer is not None else self._visualizer.scene.options.viewer.realtime_factor
        ) or 1.0
        self._recorded_steps_per_frame = max(
            1, round(realtime_factor / (self._recorded_fps * self._visualizer.scene.dt))
        )

        t_scene = self._visualizer.scene.sim.cur_step_global
        # A deadline further ahead than one interval is left over from a clock that has since been rewound, by a reset
        # of the scene for instance, and would otherwise hold back every frame until the clock caught up with it
        if t_scene + self._recorded_steps_per_frame < self._recorded_t_next:
            self._recorded_t_next = t_scene + self._recorded_steps_per_frame
        if t_scene < self._recorded_t_next:
            return

        # Counted from where the span started rather than from an absolute step count, so that recording the same
        # number of steps yields the same number of frames wherever it starts and however long it was paused for.
        self._recorded_t_next = t_scene + self._recorded_steps_per_frame

        rgb_arr, *_ = self.render(rgb=True, depth=False, segmentation=False, normal=False)
        # The device transfer happens here, on the thread owning the rendering context, so that the encoders only ever
        # receive CPU frames they are free to consume asynchronously.
        rgb_frame = tensor_to_array(rgb_arr)
        if self._is_batched and self._env_idx is None:
            for env_frame, encoder in zip(rgb_frame, self._recorded_encoders):
                encoder.write(env_frame)
        else:
            self._recorded_encoders[0].write(rgb_frame)

    @gs.assert_built
    def start_recording(self, save_to_filename=None, fps=None):
        """
        Start recording on the camera. The camera renders itself as the scene is stepped, and every frame is encoded
        and streamed to the video file straight away, so the recording length is never limited by memory.

        Called again after `camera.pause_recording()`, it resumes the very same video, in which case neither the
        filename nor the framerate may be given since they are fixed for the whole of a video.

        If `split_envs` in `VisOptions` is set to True, each environment records to its own video file,
        identified by the index of the environment.

        Parameters
        ----------
        save_to_filename : str, optional
            Name of the output video file, ending in '.mp4'. Defaults to the name of the script the process was
            launched from, with camera idx, a timestamp and '.mp4' extension.
        fps : float, optional
            Framerate of the recorded video. A low framerate keeps the file small and spares the renderer, at the
            cost of temporal resolution; a high one resolves fast motion. One second of video always covers one
            second of `ViewerOptions.realtime_factor`-paced time whatever the framerate. Frames are one whole number
            of simulation steps apart, so the closest achievable framerate is used and never exceeds one frame per
            step. Defaults to 60.
        """
        if self._is_recording:
            gs.raise_exception("Recording already started.")

        if self._recorded_encoders:
            if save_to_filename is not None or fps is not None:
                gs.raise_exception("Resuming a paused recording cannot change 'save_to_filename' nor 'fps'.")
            self._recorded_t_next = self._visualizer.scene.sim.cur_step_global + self._recorded_steps_per_frame
            self._is_recording = True
            return

        if fps is None:
            fps = RECORDING_DEFAULT_FPS
        if fps <= 0.0:
            gs.raise_exception("Framerate of a recording must be positive.")
        if save_to_filename is None:
            save_to_filename = f"{get_entry_point_name()}_cam_{self.idx}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"

        # A realtime factor left unset means running as fast as possible, which carries no time scale to honor.
        viewer = self._visualizer.viewer
        realtime_factor = (
            viewer.realtime_factor if viewer is not None else self._visualizer.scene.options.viewer.realtime_factor
        ) or 1.0
        dt = self._visualizer.scene.dt
        steps_per_frame = realtime_factor / (fps * dt)
        self._recorded_fps = fps
        self._recorded_steps_per_frame = max(1, round(steps_per_frame))
        # A whole number of steps must elapse between two frames, so the achievable framerate is the requested one
        # rounded to that grid. Encoding at it rather than at the requested one is what keeps playback on pace.
        fps_recorded = realtime_factor / (self._recorded_steps_per_frame * dt)
        if abs(steps_per_frame - self._recorded_steps_per_frame) > gs.EPS:
            gs.logger.warning(f"fps={fps} is not reachable with dt={dt}. Recording at fps={fps_recorded} instead.")

        if self._is_batched and self._env_idx is None:
            name, ext = os.path.splitext(save_to_filename)
            filenames = [f"{name}_{env_idx}{ext}" for env_idx in self._visualizer._context.rendered_envs_idx]
        else:
            filenames = [save_to_filename]
        for filename in filenames:
            self._recorded_encoders.append(VideoEncoder(filename, fps_recorded, is_threaded=True))

        self._recorded_t_next = self._visualizer.scene.sim.cur_step_global + self._recorded_steps_per_frame
        self._is_recording = True

    @gs.assert_built
    def pause_recording(self):
        """
        Pause recording on the camera. No frame is added to the video until recording is resumed by calling
        `camera.start_recording()` again, and the frames recorded so far are kept. The paused span leaves no gap in
        the video.
        """
        if not self._is_recording:
            gs.raise_exception("Recording not started.")
        self._is_recording = False

    @gs.assert_built
    def stop_recording(self):
        """
        Stop recording on the camera and finalize the video file(s) named by `camera.start_recording`.

        Frames are encoded as they are recorded, so this only flushes the ones the encoder still holds and closes
        the file(s). Recording may be started again afterwards, with a different filename and framerate.
        """
        if not self._recorded_encoders:
            gs.raise_exception("Recording not started.")

        # Every file is finalized before the first failure is reported, so that one environment failing to encode
        # neither leaves the others open nor holds the camera in a state where recording cannot be started again.
        error = None
        for encoder in self._recorded_encoders:
            try:
                encoder.close()
            except gs.GenesisException as e:
                error = e
        self._recorded_encoders.clear()
        self._is_recording = False
        if error is not None:
            raise error

    def get_pos(self, envs_idx=None):
        """The current position of the camera."""
        assert self._env_idx is None or envs_idx is None
        pos = self._pos
        if self._batch_renderer is None and not self._visualizer._context.split_envs:
            pos = pos + self._envs_offset
        tensor = torch.as_tensor(pos, dtype=gs.tc_float, device=gs.device)
        return tensor if envs_idx is None else tensor[envs_idx]

    def get_lookat(self, envs_idx=None):
        """The current lookat point of the camera."""
        assert self._env_idx is None or envs_idx is None
        lookat = self._lookat
        if self._batch_renderer is None and not self._visualizer._context.split_envs:
            lookat = lookat + self._envs_offset
        tensor = torch.as_tensor(lookat, dtype=gs.tc_float, device=gs.device)
        return tensor if envs_idx is None else tensor[envs_idx]

    def get_up(self, envs_idx=None):
        """The current up vector of the camera."""
        assert self._env_idx is None or envs_idx is None
        tensor = torch.as_tensor(self._up, dtype=gs.tc_float, device=gs.device)
        return tensor if envs_idx is None else tensor[envs_idx]

    def get_quat(self, envs_idx=None):
        """The current quaternion of the camera."""
        assert self._env_idx is None or envs_idx is None
        tensor = torch.as_tensor(self._quat, dtype=gs.tc_float, device=gs.device)
        return tensor if envs_idx is None else tensor[envs_idx]

    def get_transform(self, envs_idx=None):
        """
        The current transform matrix of the camera.
        """
        assert self._env_idx is None or envs_idx is None
        transform = self._transform
        if self._batch_renderer is None and not self._visualizer._context.split_envs:
            transform = transform.copy()
            transform[..., :3, 3] += self._envs_offset
        tensor = torch.as_tensor(transform, dtype=gs.tc_float, device=gs.device)
        return tensor if envs_idx is None else tensor[envs_idx]

    def _repr_brief(self):
        return f"{self.__repr_name__()}: idx: {self._idx}, pos: {self.pos}, lookat: {self.lookat}"

    @property
    def is_built(self):
        """Whether the camera is built."""
        return self._is_built

    @property
    def idx(self):
        """The global integer index of the camera."""
        return self._idx

    @property
    def uid(self):
        """The unique ID of the camera"""
        return self._uid

    @property
    def model(self):
        """The camera model: `pinhole`, `thinlens` or `fisheye`."""
        return self._model

    @property
    def res(self):
        """The resolution of the camera."""
        return self._res

    @property
    def fov(self):
        """The field of view of the camera."""
        return self._fov

    @property
    def lens(self) -> "gs.options.ThinLens | gs.options.FisheyeLens | None":
        """The lens of a thin-lens camera, its focus distance resolved, or of a fisheye camera, equidistant without
        calibration, None for a pinhole camera."""
        return self._lens

    @property
    def aperture(self) -> float | None:
        """Deprecated: use 'lens'. The f-number of the lens of a thin-lens camera, None for another camera."""
        gs.logger.warning("'Camera.aperture' is deprecated. Use 'Camera.lens' instead.")
        return self._lens.aperture if isinstance(self._lens, gs.options.ThinLens) else None

    @property
    def focal_len(self) -> float | None:
        """Deprecated: use 'lens'. The focal length of the lens of a thin-lens camera, None for another camera."""
        gs.logger.warning("'Camera.focal_len' is deprecated. Use 'Camera.lens' instead.")
        return self._lens.focal_len if isinstance(self._lens, gs.options.ThinLens) else None

    @property
    def focus_dist(self) -> float | None:
        """Deprecated: use 'lens'. The focus distance of the lens of a thin-lens camera, None for another camera."""
        gs.logger.warning("'Camera.focus_dist' is deprecated. Use 'Camera.lens' instead.")
        return self._lens.focus_dist if isinstance(self._lens, gs.options.ThinLens) else None

    @property
    def GUI(self):
        """Whether the camera will display the rendered images in a separate window."""
        return self._GUI

    @GUI.setter
    def GUI(self, value):
        self._GUI = value

    @property
    def spp(self):
        """Samples per pixel of the camera."""
        return self._spp

    @property
    def denoise(self):
        """Whether the camera will denoise the rendered image in raytracer."""
        return self._denoise

    @property
    def near(self):
        """The near plane of the camera."""
        return self._near

    @property
    def far(self):
        """The far plane of the camera."""
        return self._far

    @property
    def aspect_ratio(self):
        """The aspect ratio of the camera."""
        return self._aspect_ratio

    @property
    def env_idx(self):
        """Index of the environment bound to the camera, if any."""
        return self._env_idx

    @property
    def debug(self) -> bool:
        """Whether the camera is a debug camera, which draws what the interactive viewer draws."""
        return self._debug

    @property
    def pos(self):
        """The current position of the camera for the tracked environment."""
        envs_idx = self._env_idx if self._is_batched else None
        return tensor_to_array(self.get_pos(envs_idx), dtype=np.float32)

    @property
    def lookat(self):
        """The current lookat point of the camera for the tracked environment."""
        envs_idx = self._env_idx if self._is_batched else None
        return tensor_to_array(self.get_lookat(envs_idx), dtype=np.float32)

    @property
    def up(self):
        """The current up vector of the camera for the tracked environment."""
        envs_idx = self._env_idx if self._is_batched else None
        return tensor_to_array(self.get_up(envs_idx), dtype=np.float32)

    @property
    def transform(self):
        """The current transform matrix of the camera for the tracked environment."""
        envs_idx = self._env_idx if self._is_batched else None
        return tensor_to_array(self.get_transform(envs_idx), dtype=np.float32)

    @property
    def extrinsics(self):
        """The current extrinsics matrix of the camera."""
        res = self.transform.copy()
        res[..., :3, 1:3] *= -1
        res.flags.writeable = False
        return np.linalg.inv(res)

    @cached_property
    def intrinsics(self):
        """The intrinsics matrix of the camera: its focal lengths and its principal point, in pixels from the top-left
        corner of the image. Those of a fisheye camera follow the Kannala-Brandt model of OpenCV (see 'distortion')."""
        if self._model == "fisheye":
            res = np.array(self._lens.intrinsics)
        else:
            # A pinhole camera spans its vertical field of view
            f = 0.5 * self._res[1] / np.tan(np.deg2rad(0.5 * self._fov))
            res = np.array([[f, 0.0, 0.5 * self._res[0]], [0.0, f, 0.5 * self._res[1]], [0.0, 0.0, 1.0]])
        res.flags.writeable = False
        return res

    @property
    def distortion(self):
        """The distortion coefficients (k1, k2, k3, k4) of a fisheye camera, following the Kannala-Brandt model of
        OpenCV, all zero for an equidistant projection, None for another camera."""
        return self._lens.distortion if self._model == "fisheye" else None

    @cached_property
    def projection_matrix(self):
        """Return the projection matrix for this camera."""
        if self._model == "fisheye":
            gs.raise_exception("A fisheye camera bends the lines it sees, which no projection matrix holds.")
        a = self._aspect_ratio
        t = np.tan(np.deg2rad(0.5 * self._fov))
        n = self.near
        f = self.far
        res = np.array(
            [
                [1.0 / (a * t), 0.0, 0.0, 0.0],
                [0.0, 1.0 / t, 0.0, 0.0],
                [0.0, 0.0, (f + n) / (n - f), (2 * f * n) / (n - f)],
                [0.0, 0.0, -1.0, 0.0],
            ]
        )
        res.flags.writeable = False
        return res

    @cached_property
    def f(self):
        """The vertical focal length of the camera, in pixels (see 'intrinsics')."""
        return self.intrinsics[1, 1]

    @cached_property
    def cx(self):
        """The horizontal position of the principal point, in pixels from the left edge of the image."""
        return self.intrinsics[0, 2]

    @cached_property
    def cy(self):
        """The vertical position of the principal point, in pixels from the top edge of the image."""
        return self.intrinsics[1, 2]
