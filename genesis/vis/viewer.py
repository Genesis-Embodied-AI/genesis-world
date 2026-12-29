import importlib
import os
import sys
import threading
import time
from traceback import TracebackException
from typing import TYPE_CHECKING

import numpy as np
import OpenGL.error
import OpenGL.platform
import pyglet

import genesis as gs
import genesis.utils.geom as gu
from genesis.options.viewer_plugins import DefaultControlsOptions, ImGuiOverlayOptions, ViewerPluginOptions
from genesis.repr_base import RBC
from genesis.utils.misc import BuildableMixin, redirect_libc_stderr, tensor_to_array
from genesis.utils.tools import Rate
from genesis.vis import rasterizer
from genesis.vis.keybindings import Key, KeyAction, Keybind, KeyMod

# Imported for the overlay plugin to be registered for its options
from genesis.vis.rasterizer.overlay import ImGuiOverlayPlugin  # noqa: F401
from genesis.vis.viewer_plugins import VIEWER_PLUGINS_MAP

if TYPE_CHECKING:
    from genesis.options.vis import ViewerOptions
    from genesis.vis.viewer_plugins import ViewerPlugin


class ViewerLock:
    def __init__(self, viewer_window):
        self._window = viewer_window

    def __enter__(self):
        self._window.render_lock.acquire()

    def __exit__(self, exc_type, exc_value, traceback):
        self._window.render_lock.release()


class Viewer(BuildableMixin, RBC):
    def __init__(self, options: "ViewerOptions", context):
        self._res = options.res
        self._run_in_thread = options.run_in_thread
        self._refresh_rate = options.refresh_rate
        self._realtime_factor = options.realtime_factor
        self._update_on_setters = options.update_on_setters
        self._camera_init_pos = np.asarray(options.camera_pos, dtype=np.float64)
        self._camera_init_lookat = np.asarray(options.camera_lookat, dtype=np.float64)
        self._camera_up = np.asarray(options.camera_up, dtype=np.float64)
        self._camera_fov = options.camera_fov

        self._enable_help_text = options.enable_help_text
        self._plugins: list["ViewerPlugin"] = []
        plugins_options = list(options.plugins)
        if options.enable_default_keybinds:
            plugins_options.insert(0, DefaultControlsOptions())
        if options.enable_gui and not any(isinstance(plugin, ImGuiOverlayOptions) for plugin in plugins_options):
            plugins_options.append(ImGuiOverlayOptions())
        for plugin_options in plugins_options:
            self.add_plugin(plugin_options)

        # Validate viewer options
        if any(e.shape != (3,) for e in (self._camera_init_pos, self._camera_init_lookat, self._camera_up)):
            gs.raise_exception("ViewerOptions.camera_(pos|lookat|up) must be sequences of length 3.")

        self._window = None
        self.context = context
        self.context.add_view(self, is_debug=True)
        self.scene = None

        self._followed_entity = None
        self._follow_fixed_axis = None
        self._follow_smoothing = None
        self._follow_fix_orientation = None
        self._follow_lookat = None

        # Wall-clock time of the last on-screen redraw, used to cap single-thread redraws at refresh_rate (the
        # background-thread viewer paces its own redraws). Real-time pacing waits until the scene is built so the
        # physics dt is known.
        self._last_refresh_time = None
        self._step_pacer = None

    @gs.assert_unbuilt
    def build(self, scene):
        self.scene = scene

        # When the viewer is shown, hold the stepping loop to realtime_factor x wall-clock real time: each step advances
        # dt seconds of simulation, so it should take dt / realtime_factor seconds of wall time. Rate skips sleeping
        # when already behind, so a sim that cannot keep up simply runs as fast as it can.
        self._step_pacer = None if self._realtime_factor is None else Rate(self._realtime_factor / scene.sim.dt)

        # set viewer camera
        self.setup_camera()

        # Reuse an existing window across an InteractiveScene rebuild instead of opening a new one (which
        # would close and reopen the OS window). The preserved viewer window is re-pointed at the rebuilt
        # scene graph in place.
        if self._window is not None:
            self._window.rebind(self.context, self._plugins)
            self.lock = ViewerLock(self._window)
            self._is_built = True
            return

        # Try all candidate onscreen OpenGL "platforms" if none is specifically requested. OSMesa is ruled out for the
        # viewer: it binds PyOpenGL to its own private copy of Mesa for the whole process (see OSMesaPlatform), which
        # the window-system context of the viewer cannot be driven through.
        opengl_platform_orig = os.environ.get("PYOPENGL_PLATFORM")
        if opengl_platform_orig == "osmesa":
            gs.raise_exception(
                "PYOPENGL_PLATFORM='osmesa' only supports offscreen rendering. Unset it or disable the interactive "
                "viewer."
            )
        if opengl_platform_orig is None:
            if sys.platform == "win32":
                all_opengl_platforms = ("wgl",)  # same as "native"
            elif sys.platform == "linux":
                if pyglet.options.get("headless"):
                    # pyglet's headless windowing creates an EGL pbuffer context, so only the matching PyOpenGL EGL
                    # platform can share it; native/glx query a different context and fail with "no valid context",
                    # churning GL state on the way out.
                    all_opengl_platforms = ("egl",)
                else:
                    # "native" is platform-specific ("egl" or "glx")
                    all_opengl_platforms = ("native", "egl", "glx")
            else:
                all_opengl_platforms = ("native",)
        else:
            all_opengl_platforms = (opengl_platform_orig,)

        for i, platform in enumerate(all_opengl_platforms):
            # Force re-import OpenGL platform
            os.environ["PYOPENGL_PLATFORM"] = platform
            importlib.reload(OpenGL.platform)

            try:
                gs.logger.debug(f"Trying to create OpenGL Context for PYOPENGL_PLATFORM='{platform}'...")
                with open(os.devnull, "w") as stderr, redirect_libc_stderr(stderr):
                    self._window = rasterizer.Viewer(
                        context=self.context,
                        viewport_size=self._res,
                        run_in_thread=self._run_in_thread,
                        view_center=self._camera_init_lookat,
                        shadow=self.context.shadow,
                        plane_reflection=self.context.plane_reflection,
                        enable_help_text=self._enable_help_text,
                        plugins=self._plugins,
                        debug_view=True,
                        window_title=f"Genesis {gs.__version__}",
                        refresh_rate=self._refresh_rate,
                    )
                    if not self._run_in_thread:
                        self._window.start(auto_refresh=False)
                    self._window.wait_until_initialized()
                break
            except (OpenGL.error.Error, RuntimeError) as e:
                # Invalid OpenGL context. Trying another platform if any...
                traceback = TracebackException.from_exception(e)
                gs.logger.debug("".join(traceback.format()))

                # Clear broken OpenGL context if it went this far
                if self._window is not None:
                    self._window.close()
                    self._window = None

                if i == len(all_opengl_platforms) - 1:
                    raise
            finally:
                # Restore original platform systematically
                del os.environ["PYOPENGL_PLATFORM"]
                if opengl_platform_orig is not None:
                    os.environ["PYOPENGL_PLATFORM"] = opengl_platform_orig

        self.lock = ViewerLock(self._window)

        dt = self.scene.sim.dt
        # Real-time target step rate the pacer aims for; compare against the reported "Running at X FPS" to tell
        # whether the loop is real-time-bounded (X ~ target) or compute-bounded (X < target).
        target = "uncapped" if self._realtime_factor is None else f"{self._realtime_factor / dt:.1f} FPS"
        gs.logger.info(
            f"Viewer created. Resolution: ~<{self._res[0]}×{self._res[1]}>~, refresh_rate: ~<{self._refresh_rate}>~, "
            f"dt: ~<{dt}>~s, realtime_factor: ~<{self._realtime_factor}>~ (real-time target: ~<{target}>~)."
        )

        self._is_built = True

    def run(self):
        if self._window is None:
            gs.raise_exception("Viewer must be built successfully before calling this method.")
        self._window.run()

    def stop(self):
        if self._window is not None and self._window.is_active:
            self._window.close()

    def destroy(self):
        self.stop()
        self.context.remove_view(self)
        self._is_built = False

    def is_alive(self):
        if self._window is None:
            return False
        if self._window._exception is not None:
            if self._window.is_active:
                try:
                    self._window.close()
                except Exception:
                    pass
            gs.raise_exception_from("Unexpected viewer error.", self._window._exception)
        return self._window.is_active

    def setup_camera(self):
        yfov = self._camera_fov / 180.0 * np.pi
        pose = gu.pos_lookat_up_to_T(self._camera_init_pos, self._camera_init_lookat, self._camera_up)
        self._camera_up = pose[:3, 1].copy()
        self._camera_node = self.context.add_node(rasterizer.PerspectiveCamera(yfov=yfov), pose=pose)

    def update(self, auto_refresh=None, force=False):
        """Sync the drawn scene with the scene and repaint the window, at most refresh_rate times per second.

        'force' refreshes right away instead of waiting for the next refresh. 'auto_refresh' repaints the window from
        the calling thread, for a viewer that has no thread of its own. If None, it is True when called from the viewer
        thread. It raises once the window is closed, which ends the script that shows it at its next step or setter.
        """
        if not self.is_alive():
            gs.raise_exception("Viewer closed.")

        if self._followed_entity is not None:
            self.update_following()

        # Sync the drawn scene with the simulation at most refresh_rate times per second, independently of how often
        # the simulation steps: a redraw is the only consumer of the sync, and stepping runs far more often than the
        # screen repaints. A camera rendering in between syncs the scene itself.
        now = time.perf_counter()
        is_refresh_due = self._last_refresh_time is None or now - self._last_refresh_time >= 1.0 / self._refresh_rate
        if force or is_refresh_due:
            self._last_refresh_time = now
            with self.lock:
                # The context syncs the scene once a step or a setter made it stale (see 'RasterizerContext.update')
                self.context.update()

                # Refresh viewer by default if and if this is possible
                if auto_refresh is None:
                    viewer_thread = self._window._thread or threading.main_thread()
                    auto_refresh = viewer_thread == threading.current_thread()

                if auto_refresh and not self._window.run_in_thread:
                    self._window.refresh()

    def update_on_sim_step(self, advanced):
        """Run the per-step callbacks of the viewer, then pace the stepping loop.

        The callbacks of held keys and of plugins run first. If the step 'advanced' the simulation, the loop is then
        paced to real time scaled by realtime_factor. Otherwise (a paused scene), it waits one refresh period of the
        viewer, so that a paused loop does not spin. The window stays responsive during the wait (see 'sleep').
        """
        self._window.update_on_sim_step(advanced)

        # Read the pacer once, since the realtime_factor setter may swap it from the viewer thread
        step_pacer = self._step_pacer
        if not advanced:
            duration = 1.0 / self._refresh_rate
        elif step_pacer is not None:
            duration = step_pacer.advance()
        else:
            duration = 0.0
        self.sleep(duration)

    def sleep(self, duration):
        """Wait for 'duration' seconds while keeping the window responsive.

        A window without a thread of its own is serviced only by the calling thread, so it is refreshed meanwhile at the
        refresh rate, which repaints it and handles the user input. A window with a thread of its own is serviced by
        that thread, and the caller just sleeps.
        """
        # Without any time to wait, a refresh would repaint what the caller just drew if drawing it took longer than a
        # refresh period
        if duration <= 0.0:
            return
        time_end = time.perf_counter() + duration
        if not self._window.run_in_thread:
            time_refresh = self._last_refresh_time + 1.0 / self._refresh_rate
            while time_refresh < time_end:
                time.sleep(max(time_refresh - time.perf_counter(), 0.0))
                self.update()
                time_refresh = self._last_refresh_time + 1.0 / self._refresh_rate
        time.sleep(max(time_end - time.perf_counter(), 0.0))

    def close_offscreen(self, render_target):
        return self._window.close_offscreen(render_target)

    def render_offscreen(
        self,
        camera_node,
        render_target,
        rgb=True,
        depth=False,
        seg=False,
        normal=False,
        split_envs=False,
        env_idx=None,
        debug_view=True,
    ):
        return self._window.render_offscreen(
            camera_node,
            render_target,
            rgb,
            depth,
            seg,
            normal,
            split_envs=split_envs,
            env_idx=env_idx,
            debug_view=debug_view,
        )

    def set_camera_pose(self, pose=None, pos=None, lookat=None):
        """
        Set viewer camera pose.

        Parameters
        ----------
        pose : array-like, shape (4, 4), optional
            Camera-to-world pose. If provided, `pos` is ignored.
        pos : array-like, shape (3,), optional
            Camera position.
        lookat : array-like, shape (3,), optional
            Camera lookat point, which the camera orbits about. With a pose, defaults to the point along the view axis
            of the camera, as far from it as the former one.
        """
        if pose is None:
            pos = self._camera_init_pos if pos is None else tensor_to_array(pos, dtype=np.float64)
            lookat = self._camera_init_lookat if lookat is None else tensor_to_array(lookat, dtype=np.float64)
            up = self._camera_up

            pose = gu.pos_lookat_up_to_T(pos, lookat, up)
        else:
            pose = tensor_to_array(pose, dtype=np.float64)
            if pose.shape != (4, 4):
                gs.raise_exception("pose should be a 4x4 matrix.")
            if lookat is not None:
                lookat = tensor_to_array(lookat, dtype=np.float64)
        self._camera_up = pose[:3, 1].copy()
        self._window.trackball.set_camera_pose(pose, lookat)

    def follow_entity(self, entity, fixed_axis=(None, None, None), smoothing=None, fix_orientation=False):
        """
        Set the viewer to follow a specified entity.
        Parameters
        ----------
        entity : genesis.Entity
            The entity to follow.
        fixed_axis : (float, float, float), optional
            The fixed axis for the viewer's movement. For each axis, if None, the viewer will move freely. If a float, the viewer will be fixed on at that value.
            For example, [None, None, None] will allow the viewer to move freely while following, [None, None, 0.5] will fix the viewer's z-axis at 0.5.
        smoothing : float, optional
            The smoothing factor in ]0,1[ for the viewer's movement. If None, no smoothing will be applied.
        fix_orientation : bool, optional
            If True, the viewer will maintain its orientation relative to the world. If False, the viewer will look at the base link of the entity.
        """
        self._followed_entity = entity
        self._follow_fixed_axis = fixed_axis
        self._follow_smoothing = smoothing
        self._follow_fix_orientation = fix_orientation
        self._follow_lookat = self._camera_init_lookat

    def update_following(self):
        """
        Update the viewer position to follow the specified entity.
        """
        entity_pos = tensor_to_array(self._followed_entity.get_pos(relative=False))
        if entity_pos.ndim > 1:  # check for multiple envs
            entity_pos = entity_pos[0]
        # numpy < 2.0 doesn't support the copy keyword argument in np.asarray()
        camera_transform = np.array(self._window.trackball.pose, copy=True)
        camera_pos = np.array(self._window.trackball.pose[:3, 3])

        if self._follow_smoothing is not None:
            # Smooth viewer movement with a low-pass filter
            camera_pos = self._follow_smoothing * camera_pos + (1 - self._follow_smoothing) * (
                entity_pos + self._camera_init_pos
            )
            self._follow_lookat = (
                self._follow_smoothing * self._follow_lookat + (1 - self._follow_smoothing) * entity_pos
            )
        else:
            camera_pos = entity_pos + self._camera_init_pos
            self._follow_lookat = entity_pos

        for i, fixed_axis in enumerate(self._follow_fixed_axis):
            # Fix the camera's position along the specified axis
            if fixed_axis is not None:
                camera_pos[i] = fixed_axis

        if self._follow_fix_orientation:
            # Keep the camera orientation fixed by overriding the lookat point
            camera_transform[:3, 3] = camera_pos
            self.set_camera_pose(pose=camera_transform)
        else:
            self.set_camera_pose(pos=camera_pos, lookat=self._follow_lookat)

    @gs.assert_built
    def register_keybinds(self, /, *keybinds: Keybind, overwrite: bool = False) -> None:
        """
        Register a callback function to be called when a key is pressed.

        Parameters
        ----------
        keybinds : Keybind
            One or more Keybind objects to register. See Keybind documentation for usage.
        """
        self._window.register_keybinds(*keybinds, overwrite=overwrite)

    @gs.assert_built
    def remap_keybind(
        self,
        keybind_name: str,
        new_key: Key,
        new_key_mods: tuple[KeyMod] | None,
        new_key_action: KeyAction = KeyAction.PRESS,
    ) -> None:
        """
        Remap an existing keybind by name to a new key combination.

        Parameters
        ----------
        keybind_name : str
            The name of the keybind to remap.
        new_key : int
            The new key code from pyglet.
        new_key_mods : tuple[KeyMod] | None
            The new modifier keys pressed.
        new_key_action : KeyAction, optional
            The new type of key action. If not provided, the key action of the old keybind is used.
        """
        self._window.remap_keybind(
            keybind_name,
            new_key,
            new_key_mods,
            new_key_action,
        )

    @gs.assert_built
    def remove_keybind(self, keybind_name: str) -> None:
        """
        Remove an existing keybind by name.

        Parameters
        ----------
        keybind_name : str
            The name of the keybind to remove.
        """
        self._window.remove_keybind(keybind_name)

    def add_plugin(self, plugin: "ViewerPluginOptions | ViewerPlugin") -> "ViewerPlugin":
        """
        Add a viewer plugin to the viewer.

        Parameters
        ----------
        plugin : ViewerPluginOptions | ViewerPlugin
            The options of the viewer plugin to create and add, or the plugin itself.

        Returns
        -------
        plugin : ViewerPlugin
            The viewer plugin added.
        """
        if isinstance(plugin, ViewerPluginOptions):
            plugin_cls = VIEWER_PLUGINS_MAP.lookup(type(plugin))
            if plugin_cls is None:
                gs.raise_exception(
                    f"No viewer plugin is registered for {type(plugin).__name__}. Import the module declaring it."
                )
            plugin = plugin_cls(plugin)

        # Register first so a failure in the plugin's build() leaves the viewer's plugin set unchanged; the plugin
        # is only recorded once it has successfully attached. The render lock serializes the attach with the viewer
        # thread when running in a thread; it is reentrant, so this is a no-op when called from a render callback
        # (e.g. the overlay Plugins tab) that already holds it.
        if self._is_built:
            with self._window.render_lock:
                self._window.register_plugin(plugin)
        self._plugins.append(plugin)
        return plugin

    def remove_plugin(self, plugin: "ViewerPlugin") -> None:
        """
        Remove a viewer plugin from the viewer, detaching it from the live render loop if already built.

        Parameters
        ----------
        plugin : ViewerPlugin
            The viewer plugin to remove.
        """
        if plugin in self._plugins:
            self._plugins.remove(plugin)
        if self._is_built and plugin in self._window.plugins:
            # Hold the (reentrant) render lock so the detach is serialized with the viewer thread, then drop the
            # plugin via copy-on-write so a dispatch loop already iterating self.plugins finishes on its snapshot.
            with self._window.render_lock:
                self._window.plugins = [p for p in self._window.plugins if p is not plugin]
                self._window.remove_handlers(plugin)
                plugin.on_close()

    @gs.assert_built
    def toggle_recording(self) -> bool:
        """
        Start or stop recording the on-screen viewer to a video file, returning the resulting record state.

        Stopping prompts for a destination file. This is the same on-screen capture toggled by the 'R' shortcut.
        """
        return self._window.toggle_recording()

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def recording(self) -> bool:
        """Whether the viewer is currently recording its on-screen output to a video file."""
        return self._window.is_recording

    @property
    def plugins(self):
        """The registered viewer plugins, read-only; use ``add_plugin`` to register one."""
        return tuple(self._plugins)

    @property
    def res(self):
        return self._res

    @property
    def refresh_rate(self):
        return self._refresh_rate

    @property
    def realtime_factor(self):
        return self._realtime_factor

    @realtime_factor.setter
    def realtime_factor(self, value):
        # Rebuild the pacer for the new factor (None -> uncapped). Reassigning the pacer reference is atomic, so
        # update_on_sim_step() reading it on the stepping thread always sees a consistent object.
        self._realtime_factor = value
        if value is None or self.scene is None:
            self._step_pacer = None
        else:
            self._step_pacer = Rate(value / self.scene.sim.dt)

    @property
    def update_on_setters(self) -> bool:
        """Whether the viewer shows the changes of a setter right away (see ``ViewerOptions.update_on_setters``)."""
        return self._update_on_setters

    @property
    def camera_pos(self):
        """
        Get the camera's current position.
        """
        return np.array(self._window.trackball.pose[:3, 3])

    @property
    def camera_lookat(self):
        """
        Get the camera's current lookat point, which it orbits about.
        """
        return self._window.trackball.target.copy()

    @property
    def camera_pose(self):
        """
        Get the camera's current pose represented by a 4x4 matrix.
        """
        return np.array(self._window.trackball.pose)

    @property
    def camera_up(self):
        return self._camera_up

    @property
    def camera_fov(self):
        return self._camera_fov
