import re
import sys
import threading
import time

import numpy as np
import pytest

import av
import OpenGL.error
from PIL import Image

import genesis as gs
import genesis.utils.geom as gu
from genesis.options.sensors import RasterizerCameraOptions
from genesis.recorders.trajectory import TRAJECTORY_FORMAT, Trajectory
from genesis.utils.misc import tensor_to_array
from genesis.utils.video_encoder import VideoEncoder
from genesis.vis.keybindings import Key, KeyAction, Keybind, KeyMod, MouseButton
from genesis.vis.viewer_plugins import ViewerPlugin
from genesis.vis.viewer_plugins.plugins.mouse_interaction import GRAB_ACC

from ..conftest import IS_INTERACTIVE_VIEWER_AVAILABLE, SKIP_NO_IMGUI_BUNDLE, SKIP_NO_VIEWER, is_imgui_bundle_supported
from ..utils.assertions import assert_allclose, assert_equal, rgb_array_to_png_bytes
from .conftest import RENDERER_TYPE

CAM_RES = (480, 320)


# Note that software emulation is so slow that it may takes minutes to render a single frame...
def wait_for_viewer_events(viewer, condition_fn, timeout=300.0, sleep_interval=0.1):
    """Utility function to wait for viewer events to be processed in a threaded viewer."""
    if not viewer.run_in_thread:
        viewer.dispatch_pending_events()
        viewer.dispatch_events()

    for _ in range(int(timeout / sleep_interval)):
        if condition_fn():
            return
        time.sleep(sleep_interval)
    else:
        raise AssertionError("Keyboard event not processed before timeout")


@pytest.mark.required
@pytest.mark.skipif(not IS_INTERACTIVE_VIEWER_AVAILABLE, reason=SKIP_NO_VIEWER)
def test_plugin_options(plugin_registries, tol, tmp_path):
    class StepCounterOptions(gs.options.ViewerPluginOptions):
        increment: int = 1

    class StepCounterPlugin(ViewerPlugin[StepCounterOptions]):
        def __init__(self, options):
            super().__init__(options)
            self.count = 0

        def update_on_sim_step(self, advanced):
            self.count += self.options.increment

    with pytest.raises(gs.GenesisException, match="enable_gui"):
        gs.options.ViewerOptions(
            enable_gui=False,
            plugins=(gs.viewer_plugins.ImGuiOverlay(),),
        )
    assert gs.options.ViewerOptions(plugins=(gs.viewer_plugins.ImGuiOverlay(),)).enable_gui

    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            run_in_thread=False,
            enable_help_text=False,
            enable_default_keybinds=False,
            plugins=(gs.viewer_plugins.MouseInteraction(spring_slack=0.05),),
        ),
        show_viewer=True,
    )
    (mouse,) = scene.viewer.plugins
    assert isinstance(mouse, gs.vis.viewer_plugins.MouseInteractionPlugin)
    assert_allclose(mouse.options.spring_slack, 0.05, tol=tol)
    counter = scene.viewer.add_plugin(StepCounterOptions(increment=2))
    scene.build()
    counter_late = scene.viewer.add_plugin(StepCounterOptions())
    scene.step()
    scene.step()
    assert counter.count == 4
    assert counter_late.count == 2

    # Viewer plugin options round-trip through scene export and load, leaving plugins added via add_plugin out
    export_path = tmp_path / "viewer_plugins.gscene"
    scene.export(export_path)
    scene.destroy()
    (loaded_mouse,) = gs.Scene.load(export_path, show_viewer=True).viewer.plugins
    assert isinstance(loaded_mouse, gs.vis.viewer_plugins.MouseInteractionPlugin)
    assert_allclose(loaded_mouse.options.spring_slack, 0.05, tol=tol)


@pytest.mark.required
@pytest.mark.skipif(not IS_INTERACTIVE_VIEWER_AVAILABLE, reason=SKIP_NO_VIEWER)
def test_disable_defaults():
    # Test with keyboard shortcuts DISABLED
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            run_in_thread=(sys.platform == "linux"),
            enable_help_text=False,
            enable_default_keybinds=False,
        ),
        profiling_options=gs.options.ProfilingOptions(
            show_FPS=False,
        ),
        show_viewer=True,
    )
    scene.build()
    viewer_window = scene.visualizer.viewer._window
    assert viewer_window.is_active

    # Verify the flag is set correctly
    assert viewer_window._enable_help_text is False
    # Verify that no keybindings are registered
    assert len(viewer_window._keybindings) == 0


@pytest.mark.required
@pytest.mark.skipif(not IS_INTERACTIVE_VIEWER_AVAILABLE, reason=SKIP_NO_VIEWER)
@pytest.mark.parametrize("n_envs", [0, 2])
def test_default_plugin(n_envs, tmp_path):
    DT = 0.01

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
        ),
        viewer_options=gs.options.ViewerOptions(
            res=CAM_RES,
            run_in_thread=(sys.platform == "linux"),
            camera_pos=(2.0, 0.0, 1.0),
            camera_lookat=(0.0, 0.0, 0.0),
            camera_fov=30,
            enable_help_text=True,
            enable_default_keybinds=True,
        ),
        profiling_options=gs.options.ProfilingOptions(
            show_FPS=False,
        ),
        show_viewer=True,
    )

    # The ground stays within the view of the camera, which the software renderer requires to render identical frames
    # of identical states
    scene.add_entity(
        gs.morphs.Plane(
            plane_size=(1.0, 1.0),
        ),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, 0.0, 0.2),
            euler=(30, 40, 0),
        )
    )
    cam = scene.add_camera(
        res=CAM_RES,
        pos=(2.0, 0.0, 1.0),
        lookat=(0.0, 0.0, 0.0),
        fov=30,
    )
    trajectory_path = tmp_path / f"run{TRAJECTORY_FORMAT}"
    scene.start_recording(
        gs.recorders.TrajectoryFile(
            filename=str(trajectory_path),
            hz=50.0,
        )
    )
    scene.build(n_envs=n_envs)

    viewer_window = scene.visualizer.viewer._window
    assert viewer_window.is_active

    assert len(viewer_window._keybindings) > 0, "Expected default keybindings to be registered."

    # Add a custom keybind
    flags = [False, False, False]

    def toggle_flag(idx):
        flags[idx] = not flags[idx]

    scene.viewer.register_keybinds(
        Keybind(
            name="toggle_flag_0",
            key=Key._0,
            key_action=KeyAction.PRESS,
            callback=lambda: toggle_flag(0),
        ),
        Keybind(
            name="toggle_flag_1",
            key=Key._1,
            key_action=KeyAction.PRESS,
            key_mods=(KeyMod.SHIFT, KeyMod.CTRL),
            callback=toggle_flag,
            args=(1,),
        ),
    )

    # Press key to toggle flag on
    viewer_window.dispatch_event("on_key_press", Key._0, 0)
    # Press key with modifiers to toggle flag off
    viewer_window.dispatch_event("on_key_press", Key._1, KeyMod.SHIFT | KeyMod.CTRL)
    # Wait for the last event. The viewer thread can still be building the frame mesh after both flags change.
    viewer_window.dispatch_event("on_key_release", Key.W, 0)

    wait_for_viewer_events(viewer_window, lambda: viewer_window.gs_context.world_frame_shown)

    assert flags[0], "Expected custom keybind callback to toggle flag on."
    assert flags[1], "Expected custom keybind with key modifiers to toggle flag on."

    # Remove the keybind and press key to verify it no longer works
    scene.viewer.remove_keybind("toggle_flag_0")
    viewer_window.dispatch_event("on_key_press", Key._0, 0)
    # Remap the keybind and check it works
    scene.viewer.remap_keybind("toggle_flag_1", new_key=Key._2, new_key_mods=None)
    viewer_window.dispatch_event("on_key_press", Key._2, 0)

    wait_for_viewer_events(viewer_window, lambda: not flags[1])

    assert flags[0], "Keybind was not removed properly."
    assert not flags[1], "Expected rebinded keybind to toggle flag off."

    # Error when remapping non-existent keybind
    with pytest.raises(ValueError):
        scene.viewer.remap_keybind("non_existent_keybind", new_key=Key._3, new_key_mods=None)

    # Error when adding a keybind with same key
    with pytest.raises(ValueError):
        scene.viewer.register_keybinds(
            Keybind(name="conflicting_keybind", key=Key._2, key_action=KeyAction.PRESS, callback=lambda: None),
            overwrite=False,
        )

    # Force overwrite
    scene.viewer.register_keybinds(
        Keybind(name="conflicting_keybind", key=Key._2, key_action=KeyAction.PRESS, callback=lambda: None),
        overwrite=True,
    )

    # allow_overload=False: conflicts with any same-key binding; overwrite=True clears all siblings
    scene.viewer.register_keybinds(
        Keybind(name="key3_press", key=Key._3, key_action=KeyAction.PRESS, callback=lambda: None),
        Keybind(name="key3_release", key=Key._3, key_action=KeyAction.RELEASE, callback=lambda: None),
    )
    with pytest.raises(ValueError):
        scene.viewer.register_keybinds(
            Keybind(
                name="key3_exclusive",
                key=Key._3,
                key_action=KeyAction.HOLD,
                allow_overload=False,
                callback=lambda: None,
            ),
            overwrite=False,
        )
    scene.viewer.register_keybinds(
        Keybind(
            name="key3_exclusive",
            key=Key._3,
            key_action=KeyAction.PRESS,
            allow_overload=False,
            callback=lambda: None,
        ),
        overwrite=True,
    )
    assert viewer_window._keybindings.get_by_name("key3_press") is None
    assert viewer_window._keybindings.get_by_name("key3_release") is None

    # Only the steps are paced to real time, so that a loop of setters runs at full speed, and a trajectory replays at
    # one step of wall time per simulated step, the steps between its frames included. A slow machine only makes a loop
    # longer, so a paced loop is checked against a lower bound, while a loop that must not be paced is checked against
    # a period that no slowdown comes close to.
    rgb_start, *_ = cam.render()
    for _ in range(5):
        scene.step()
    scene.stop_recording()
    trajectory = Trajectory(trajectory_path, scene=scene)
    n_steps_replayed = round((trajectory.time(-1) - trajectory.time(0)).max() / DT)

    period = 600.0
    scene.viewer.realtime_factor = DT / period
    time_start = time.perf_counter()
    for _ in range(5):
        box.set_pos((0.0, 0.0, 0.2))
    assert time.perf_counter() - time_start < period
    # A step hidden from the viewer is not paced, while the update showing it by hand is
    time_start = time.perf_counter()
    for _ in range(2):
        scene.step(update_visualizer=False)
    assert time.perf_counter() - time_start < period

    period = 0.2
    scene.viewer.realtime_factor = DT / period
    time_start = time.perf_counter()
    trajectory.play()
    assert time.perf_counter() - time_start > (n_steps_replayed - 0.5) * period
    time_start = time.perf_counter()
    for _ in range(2):
        scene.step()
    assert time.perf_counter() - time_start > period
    time_start = time.perf_counter()
    for _ in range(2):
        scene.step(update_visualizer=False)
        scene.visualizer.update(force=False)
    assert time.perf_counter() - time_start > period

    # A window driven by the stepping loop keeps handling the user input while a step waits for its pace: a key pressed
    # right before the step starts waiting is handled before the step returns. The pace is set at that same moment,
    # which starts its period afresh, so that the step waits a whole period whatever its own work took, and a period
    # longer than the refresh of the viewer holds one refresh at least.
    class KeyPressOnStep(gs.vis.viewer_plugins.ViewerPlugin):
        def update_on_sim_step(self, advanced: bool):
            self.viewer.dispatch_event("on_key_press", Key._4, 0)
            self.scene.viewer.realtime_factor = DT / 0.5

    scene.viewer.register_keybinds(
        Keybind(
            name="toggle_flag_2",
            key=Key._4,
            key_action=KeyAction.PRESS,
            callback=lambda: toggle_flag(2),
        ),
    )
    key_presser = scene.viewer.add_plugin(KeyPressOnStep())
    scene.step()
    scene.viewer.remove_plugin(key_presser)
    if not viewer_window.run_in_thread:
        assert flags[2]

    # The cameras draw a restored frame at once
    rgb_moved, *_ = cam.render()
    trajectory.seek(0)
    rgb_seek, *_ = cam.render()
    assert (rgb_moved != rgb_start).any()
    assert_equal(rgb_seek, rgb_start)


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
@pytest.mark.skipif(not IS_INTERACTIVE_VIEWER_AVAILABLE, reason=SKIP_NO_VIEWER)
@pytest.mark.skipif(not is_imgui_bundle_supported, reason=SKIP_NO_IMGUI_BUNDLE)
def test_key_press(renderer_type, tmp_path, monkeypatch, renderer, png_snapshot):
    IMAGE_FILENAME = tmp_path / "screenshot.png"
    VIDEO_FILENAME = tmp_path / "video.mp4"

    # Mock 'get_save_filename' to avoid poping up an interactive dialog
    def get_save_filename(self, file_exts):
        return VIDEO_FILENAME if file_exts == ["mp4"] else IMAGE_FILENAME

    monkeypatch.setattr("genesis.vis.rasterizer.viewer.Viewer._get_save_filename", get_save_filename)

    # The encoding of a frame blocks until released, which must not hold up the simulation
    is_encoding, is_encoder_released = threading.Event(), threading.Event()

    class BlockingVideoEncoder(VideoEncoder):
        def write(self, frame):
            is_encoding.set()
            is_encoder_released.wait()
            super().write(frame)

    monkeypatch.setattr("genesis.vis.rasterizer.viewer.VideoEncoder", BlockingVideoEncoder)

    # Mock 'on_key_release' to determine whether requests have been processed
    n_key_releases = 0
    on_key_release_orig = gs.vis.rasterizer.viewer.Viewer.on_key_release

    def on_key_release(self, symbol: int, modifiers: int):
        nonlocal n_key_releases
        ret = on_key_release_orig(self, symbol, modifiers)
        n_key_releases += 1
        return ret

    monkeypatch.setattr("genesis.vis.rasterizer.viewer.Viewer.on_key_release", on_key_release)

    # Create a scene
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            # Force screen-independent low-quality resolution when running unit tests for consistency.
            # Still, it must be large enough since rendering text involved alpha blending, which is platform-dependent.
            res=(640, 480),
            # Enable running in background thread if supported by the platform.
            # Note that windows is not supported because it would trigger the following exception if some previous tests
            # was only using rasterizer without interactive viewer:
            # 'EventLoop.run() must be called from the same thread that imports pyglet.app'.
            run_in_thread=(sys.platform == "linux"),
        ),
        renderer=renderer,
        show_viewer=True,
        show_FPS=False,
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.5, 0.5, 0.5),
            pos=(0.0, 0.0, 0.0),
            # The viewer records whatever it last drew, which may lag a step behind the scene in contrast to cameras and
            # camera sensors, so the box must not move by itself for the recorded frames to be deterministic
            fixed=True,
        ),
    )
    scene.build()
    viewer_window = scene.visualizer.viewer._window
    assert viewer_window.is_active

    # A viewer drawing from the main thread encodes there as well
    if not viewer_window.run_in_thread:
        is_encoder_released.set()

    # Try saving the current frame
    viewer_window.dispatch_event("on_key_release", Key.S, 0)
    wait_for_viewer_events(viewer_window, lambda: n_key_releases == 1)

    # Record a video of the pose the recording starts at and of another one, a frame each however many times the viewer
    # draws them. The viewer records a frame once the simulation advances, so a step follows the pose setter. Only the
    # watchdog releases the encoder if the simulation waits for it, or if the test fails before releasing it.
    watchdog = threading.Timer(30.0, is_encoder_released.set)
    watchdog.start()
    viewer_window.dispatch_event("on_key_release", Key.R, 0)
    wait_for_viewer_events(viewer_window, lambda: n_key_releases == 2)
    scene.visualizer.update(force=True)
    wait_for_viewer_events(viewer_window, lambda: viewer_window._last_recorded_t == scene.sim.cur_step_global)
    wait_for_viewer_events(viewer_window, is_encoding.is_set)
    box.set_pos((0.0, 0.4, 0.0))
    scene.step()
    scene.visualizer.update(force=True)
    watchdog.cancel()
    assert not viewer_window.run_in_thread or not is_encoder_released.is_set()
    is_encoder_released.set()
    wait_for_viewer_events(viewer_window, lambda: viewer_window._last_recorded_t == scene.sim.cur_step_global)
    viewer_window.dispatch_event("on_key_release", Key.R, 0)
    wait_for_viewer_events(viewer_window, lambda: n_key_releases == 3)
    with av.open(VIDEO_FILENAME) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    assert len(frames) == 2

    # A resize of the window stops the recording and saves the frames recorded at the previous size
    viewer_window.dispatch_event("on_key_release", Key.R, 0)
    wait_for_viewer_events(viewer_window, lambda: n_key_releases == 4)
    scene.visualizer.update(force=True)
    wait_for_viewer_events(viewer_window, lambda: viewer_window._last_recorded_t == scene.sim.cur_step_global)
    width, height = viewer_window.viewport_size
    viewer_window.dispatch_event("on_resize", width + 2, height)
    wait_for_viewer_events(viewer_window, lambda: not viewer_window.is_recording)
    viewer_window.dispatch_event("on_resize", width, height)
    with av.open(VIDEO_FILENAME) as container:
        assert sum(1 for _ in container.decode(video=0)) == 1

    # The frames of the links show once toggled on, and leave once toggled off
    rgbs = []
    for n_releases in (4, 5, 6):
        if n_releases > 4:
            viewer_window.dispatch_event("on_key_release", Key.L, 0)
            wait_for_viewer_events(viewer_window, lambda: n_key_releases == n_releases)
        rgb, *_ = viewer_window.render_offscreen(
            viewer_window._camera_node, viewer_window._renderer, rgb=True, depth=False, seg=False, normal=False
        )
        rgbs.append(rgb)
    rgb_frames_off, rgb_frames_on, rgb_frames_toggled_off = rgbs
    assert (rgb_frames_on != rgb_frames_off).any()
    assert_equal(rgb_frames_toggled_off, rgb_frames_off)

    # Skip the rest of the test if necessary.
    # Similarly, 'glBlitFramebuffer(..., GL_DEPTH_BUFFER_BIT, GL_NEAREST)' involved in offscreen rendering of depth map
    # with interactive viewer enabled takes ages on old CPU-based Mesa rendering driver (~15000s).
    if sys.platform == "linux":
        glinfo = viewer_window.context.get_info()
        renderer = glinfo.get_renderer()
        if "llvmpipe" in renderer:
            llvm_version = re.search(r"LLVM\s+([\d.]+)", renderer).group(1)
            if llvm_version < "20":
                pytest.xfail("Text is blurry on Linux using old CPU-based Mesa rendering driver.")

    # Make sure that the result is valid
    with open(IMAGE_FILENAME, "rb") as f:
        assert f.read() == png_snapshot
    for frame in frames:
        assert rgb_array_to_png_bytes(frame) == png_snapshot

    # Vertex normals and face normals are drawn on screen in blue (0.1, 0.1, 1.0) over the scene; exercising V -> F ->
    # V -> F covers all three shader variants of vertex_normals.geom (vertex only, both, and face only).
    normal_pixel_counts = []
    expected_releases = 6
    for key in (None, Key.V, Key.F, Key.V, Key.F):
        if key is not None:
            expected_releases += 1
            viewer_window.dispatch_event("on_key_release", key, 0)
            wait_for_viewer_events(viewer_window, lambda: n_key_releases == expected_releases)
        expected_releases += 1
        viewer_window.dispatch_event("on_key_release", Key.S, 0)
        wait_for_viewer_events(viewer_window, lambda: n_key_releases == expected_releases)
        with Image.open(IMAGE_FILENAME) as image:
            frame = np.asarray(image)
        normal_mask = (frame[:, :, 2] > 200) & (frame[:, :, 0] < 50) & (frame[:, :, 1] < 50)
        normal_pixel_counts.append(int(normal_mask.sum()))
    n_base, n_vert_only, n_both, n_face_only, n_off = normal_pixel_counts
    assert n_base == 0
    assert n_vert_only > 0
    assert n_both > n_vert_only
    assert 0 < n_face_only < n_both
    assert n_off == 0


@pytest.mark.required
@pytest.mark.skipif(not IS_INTERACTIVE_VIEWER_AVAILABLE, reason=SKIP_NO_VIEWER)
@pytest.mark.parametrize(
    "n_envs, env_spacing, n_envs_per_row, target_env_idx, target_offset, use_visual_geom, use_force",
    [
        (0, (0.0, 0.0), None, None, (0.0, 0.0, 0.0), False, True),
        # Two envs spaced along x so envs_offset is non-zero. Camera is positioned over env 1, so a viewport-center
        # click must pick env 1 (exercising kernel_cast_ray's per-env offset transform) and leave env 0 untouched.
        (2, (0.5, 0.0), 1, 1, (0.25, 0.0, 0.0), False, True),
        (2, (0.5, 0.0), 1, 1, (0.25, 0.0, 0.0), True, False),
    ],
)
def test_mouse_interaction_plugin(
    n_envs,
    env_spacing,
    n_envs_per_row,
    target_env_idx,
    target_offset,
    use_visual_geom,
    use_force,
    lidded_box_and_slider_mjcf,
    monkeypatch,
):
    DT = 0.02
    MASS = 100.0
    BOX_LENGTH = 0.2
    STEPS = 20
    SETTLE_STEPS = 10
    DRAG_DY = 8
    SPRING_SLACK = 0.02
    CAM_FOV = 30
    # Probe lanes parked along y, clear of the drag: envs are spaced along x only, so a lane is one env's alone.
    DECOY_SIZE = 0.4
    DECOY_Z = 0.5
    TARGET_SIZE = 0.2
    TARGET_Z = 1.5
    LID_LANE_Y = -1.0
    LID_SHIFT_Y = 0.4
    WHEEL_LANE_Y = -1.75
    ROBOT_LANE_Y = -2.0
    STACK_LANE_Y = 1.5
    KINEMATIC_LANE_Y = 2.0
    OPTOUT_LANE_Y = 2.5
    EDGE_LANE_Y = 4.0
    # Kept within half the env spacing, so that the probes below reach this env's copy alone.
    EDGE_RADIUS = 0.15
    EDGE_PROBE_RANGE = 0.05
    PROBE_Z = 3.0
    CONCURRENT_PROBES = 200
    RAY_T = 0.35
    target_offset = np.asarray(target_offset, dtype=gs.np_float)
    CAM_POS = np.array((target_offset[0], 0.6, 1.2))
    CAM_LOOKAT = np.array((target_offset[0], target_offset[1], target_offset[2] + BOX_LENGTH))

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, 0.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            # Forces odd resolution so that mouse clicks are centered on pixels
            res=(2 * (CAM_RES[0] // 2) + 1, 2 * (CAM_RES[0] // 2) + 1),
            run_in_thread=(sys.platform == "linux"),
            camera_pos=CAM_POS,
            # looking to the top of the box at the target env
            camera_lookat=CAM_LOOKAT,
            camera_fov=CAM_FOV,
        ),
        show_viewer=True,
        show_FPS=False,
    )

    scene.add_entity(
        gs.morphs.Plane(),
    )
    box = scene.add_entity(
        spec=gs.entities.Rigid(
            morph=gs.morphs.Box(
                size=(BOX_LENGTH, BOX_LENGTH, BOX_LENGTH),
                pos=(0.0, 0.0, BOX_LENGTH / 2),
            ),
            material=gs.materials.Rigid(
                rho=MASS / (BOX_LENGTH**3),
            ),
            surface=gs.surfaces.Default(
                smooth=False,
            ),
            use_visual_raycasting=True,
        ),
    )
    # A slider, beside a box of the same size and mass made of a heavy base topped by a light lid turning about the
    # vertical
    lidded_box = scene.add_entity(
        morph=gs.morphs.MJCF(
            file=lidded_box_and_slider_mjcf,
            pos=(0.0, LID_LANE_Y, 0.0),
        ),
        surface=gs.surfaces.Default(
            smooth=False,
        ),
    )
    # A fixed-base arm reaching along its lane, which keeps it clear of the copies of the other envs
    robot = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
            pos=(0.0, ROBOT_LANE_Y, 0.0),
            euler=(0.0, 0.0, -90.0),
        ),
    )
    # A wheel of radius 0.1 spinning about y through its center of mass, which cannot translate
    wheel = scene.add_entity(
        gs.morphs.URDF(
            file="urdf/wheel/wheel.urdf",
            pos=(0.0, WHEEL_LANE_Y, 0.2),
            scale=0.2,
            fixed=True,
        ),
    )
    # One lane stacks a collision-only box under a visual-only one, so the two cast modes land on different entities.
    decoy = scene.add_entity(
        gs.morphs.Box(
            size=(DECOY_SIZE,) * 3,
            pos=(0.0, STACK_LANE_Y, DECOY_Z),
            fixed=True,
            visualization=False,
        ),
    )
    target = scene.add_entity(
        spec=gs.entities.Rigid(
            morph=gs.morphs.Box(
                size=(TARGET_SIZE,) * 3,
                pos=(0.0, STACK_LANE_Y, TARGET_Z),
                fixed=True,
                collision=False,
            ),
            use_visual_raycasting=True,
        ),
    )
    # A kinematic entity carries visual meshes only, in a separate solver from the rigid entities above.
    kinematic = scene.add_entity(
        spec=gs.entities.Kinematic(
            morph=gs.morphs.Box(
                size=(BOX_LENGTH,) * 3,
                pos=(0.0, KINEMATIC_LANE_Y, BOX_LENGTH / 2),
            ),
            material=gs.materials.Kinematic(),
            use_visual_raycasting=True,
        ),
    )
    # Without the opt-in, an entity stays unpickable.
    scene.add_entity(
        gs.morphs.Box(
            size=(TARGET_SIZE,) * 3,
            pos=(0.0, OPTOUT_LANE_Y, TARGET_Z),
            fixed=True,
            collision=False,
        ),
    )
    # Rotated so that none of its triangle edges lines up with a coordinate plane, which is what puts a probe aimed at
    # an edge within rounding of it. Parked far enough along y for the probes to reach it without crossing anything,
    # and high enough that the ones coming from below still start above the ground.
    edge_target = scene.add_entity(
        gs.morphs.Sphere(
            radius=EDGE_RADIUS,
            pos=(0.0, EDGE_LANE_Y, EDGE_RADIUS + 2.0 * EDGE_PROBE_RANGE),
            quat=(0.5, 0.5, 0.5, 0.5),
            fixed=True,
        ),
    )
    # A plugin drawn before the mouse interaction one reports every draw of the plugins
    is_drawing = threading.Event()

    class DrawProbe(gs.vis.viewer_plugins.ViewerPlugin):
        def on_draw(self):
            is_drawing.set()

    scene.viewer.add_plugin(DrawProbe())
    scene.viewer.add_plugin(
        gs.viewer_plugins.MouseInteraction(
            use_force=use_force,
            spring_slack=SPRING_SLACK,
            use_visual_geom=use_visual_geom,
        )
    )
    scene.build(
        n_envs=n_envs,
        env_spacing=env_spacing,
        n_envs_per_row=n_envs_per_row,
    )

    viewer_window = scene.visualizer.viewer._window
    assert viewer_window.is_active

    # Without a spring, the plugin moves the held box during the step, which syncs the viewer. A threaded viewer
    # starting to draw its plugins meanwhile would hold the render lock that this sync takes, while the mouse plugin
    # waits for the step to finish with the box: neither thread would ever return. Such a draw is counted instead.
    n_draws_while_moving = 0
    if not use_force and viewer_window.run_in_thread:
        set_pos = box.set_pos

        def set_pos_unless_drawing(*args, **kwargs):
            nonlocal n_draws_while_moving
            is_drawing.clear()
            if is_drawing.wait(timeout=0.5):
                n_draws_while_moving += 1
            else:
                set_pos(*args, **kwargs)

        monkeypatch.setattr(box, "set_pos", set_pos_unless_drawing)

    # Sanity-check the scene actually applies the offset we want to exercise.
    if target_env_idx is not None:
        assert_allclose(scene.envs_offset[target_env_idx], target_offset, tol=gs.EPS)

    class EventCounterHandler:
        def __init__(self):
            self.count = 0

        def on_mouse_press(self, x: int, y: int, button: int, modifiers: int):
            self.count += 1

        def on_mouse_drag(self, x: int, y: int, dx: int, dy: int, buttons: int, modifiers: int):
            self.count += 1

        def on_mouse_release(self, x: int, y: int, buttons: int, modifiers: int):
            self.count += 1

    event_counter = EventCounterHandler()
    expected_count = 0

    def wait_for_event_handled():
        nonlocal expected_count
        expected_count += 1
        wait_for_viewer_events(viewer_window, lambda: event_counter.count == expected_count)
        # The counter is pushed after the plugins, so a threaded viewer calls it first and counts an event that the
        # plugins may still be handling. That viewer handles every pending event before drawing its plugins, so the
        # next draw follows the handlers of the plugins.
        if viewer_window.run_in_thread:
            is_drawing.clear()
            wait_for_viewer_events(viewer_window, is_drawing.is_set)

    viewer_window.push_handlers(event_counter)

    scene.step()

    assert_allclose(box.get_vel(), 0, tol=gs.EPS)

    initial_pos = tensor_to_array(box.get_pos())
    # Position of the env the cursor will pick (target_env_idx for multi-env, the only env otherwise).
    initial_pos_target = initial_pos if target_env_idx is None else initial_pos[target_env_idx]

    viewport_size = viewer_window._viewport_size
    x, y = viewport_size[0] // 2, viewport_size[1] // 2
    plugin = next(p for p in scene.viewer.plugins if isinstance(p, gs.vis.viewer_plugins.MouseInteractionPlugin))

    # Press mouse to grab the box
    viewer_window.dispatch_event("on_mouse_press", x, y, MouseButton.LEFT, 0)
    wait_for_event_handled()

    # Confirm the raycaster picked the expected env
    if target_env_idx is not None:
        assert plugin._interact_env_idx == target_env_idx, (
            f"Expected mouse to pick env {target_env_idx}, got env {plugin._interact_env_idx}"
        )

    cursor_pos_start = plugin._prev_mouse_scene_pos.copy()
    rgb_arrs = []
    for i in range(STEPS):
        y += DRAG_DY
        viewer_window.dispatch_event("on_mouse_drag", x, y, 0, DRAG_DY, MouseButton.LEFT, 0)
        wait_for_event_handled()
        # A setter called during the drag, as a controller running alongside would, must not release the grab, since a
        # setter is not a step. The kinematic entity is set where it already stands, so the drag is all that moves.
        kinematic.set_pos((0.0, KINEMATIC_LANE_Y, BOX_LENGTH / 2))
        cursor_pos_prev = plugin._prev_mouse_scene_pos
        scene.step()
        if (i + 1) % (STEPS // 2) == 0:
            rgb_arr, *_ = viewer_window.render_offscreen(
                viewer_window._camera_node, viewer_window._renderer, rgb=True, depth=False, seg=False, normal=False
            )
            rgb_arrs.append(rgb_arr)

    # The motion of the cursor in the scene at the last step, which the grabbed points of other entities are held to
    box_cursor_vel = (plugin._prev_mouse_scene_pos - cursor_pos_prev) / DT
    assert n_draws_while_moving == 0
    assert not np.array_equal(rgb_arrs[0], rgb_arrs[1]), "Expected images to be different after dragging the object."

    final_pos = tensor_to_array(box.get_pos())
    final_vel = tensor_to_array(box.get_vel())
    final_pos_target = final_pos if target_env_idx is None else final_pos[target_env_idx]
    final_vel_target = final_vel if target_env_idx is None else final_vel[target_env_idx]

    assert_allclose(
        final_vel_target[:2],
        0.0,
        tol=0.002,
        err_msg="Final x and y velocities should be near zero since dragging only in z direction.",
    )

    total_world_displacement = float(plugin._prev_mouse_scene_pos[2] - cursor_pos_start[2])

    displacement_z = final_pos_target[2] - initial_pos_target[2]
    assert displacement_z > gs.EPS, "Box should have moved upward"
    if use_force:
        assert displacement_z < total_world_displacement, (
            "Box displacement should be less than mouse displacement from spring lag"
        )

    # Non-target envs (multi-env case) must not have moved.
    if target_env_idx is not None:
        for i in range(n_envs):
            if i == target_env_idx:
                continue
            assert_allclose(
                final_pos[i],
                initial_pos[i],
                tol=1e-3,
                err_msg=f"Env {i} box must not move when picking env {target_env_idx}.",
            )

    viewer_window.dispatch_event("on_mouse_release", x, y, MouseButton.LEFT, 0)
    scene.step()
    wait_for_event_handled()
    rgb_arr, *_ = viewer_window.render_offscreen(
        viewer_window._camera_node, viewer_window._renderer, rgb=True, depth=False, seg=False, normal=False
    )
    if use_force:
        assert not np.array_equal(rgb_arrs[-1], rgb_arr), "Expected visualization to change after releasing the object."
    else:
        # Moved without any velocity, the box stays where it is let go
        assert_allclose(box.get_pos(), final_pos, tol=gs.EPS)

    if use_force:
        # The forces from mouse spring are approximate, so use a large tolerance.
        # FIXME: Use a more accurate model to predict final velocity.
        total_sim_time = STEPS * DT
        avg_mouse_velocity = total_world_displacement / total_sim_time
        num_tau = total_sim_time * np.sqrt(GRAB_ACC / SPRING_SLACK)
        velocity_fraction = 1.0 - (1.0 + num_tau) * np.exp(-num_tau)
        expected_vel_z = avg_mouse_velocity * velocity_fraction

        assert_allclose(
            final_vel_target[2],
            expected_vel_z,
            rtol=0.5,
            err_msg="Final z velocity does not match expected value based on spring dynamics.",
        )

        # Every grabbed point follows the cursor as the box does, however heavy the rest of the entity it drags along:
        # the lid of the lidded box, the forearm of the arm grabbed away from its center of mass, a link that cannot
        # rotate (the slider) and a link whose center of mass cannot translate (the wheel). The first grab follows a
        # reset, which rewinds the step counter, and setters moving the lidded box and the arm between steps. The cursor
        # slides across the face of the wheel to turn it, then holds still so the wheel settles instead of running away.
        box_response = final_vel_target @ box_cursor_vel / (box_cursor_vel @ box_cursor_vel)
        scene.reset()
        lidded_box.set_pos(tensor_to_array(lidded_box.get_pos()) + (0.0, LID_SHIFT_Y, 0.0))
        robot.set_qpos((0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.79, 0.04, 0.04))
        forearm = robot.get_link("link5")
        forearm_pos = tensor_to_array(forearm.get_pos(envs_idx=target_env_idx, relative=False).squeeze(0))
        forearm_quat = tensor_to_array(forearm.get_quat(envs_idx=target_env_idx, relative=False).squeeze(0))
        forearm_point = gu.transform_by_trans_quat(np.array((-0.03, 0.1, -0.1)), forearm_pos, forearm_quat)
        slider_pos = tensor_to_array(
            lidded_box.get_link("slider").get_pos(envs_idx=target_env_idx, relative=False).squeeze(0)
        )
        wheel_pos = tensor_to_array(wheel.links[-1].get_pos(envs_idx=target_env_idx, relative=False).squeeze(0))
        drags = [
            (lidded_box.get_link("lid"), CAM_LOOKAT + (0.0, LID_LANE_Y + LID_SHIFT_Y, 0.0), (0, DRAG_DY), 0),
            (forearm, forearm_point + target_offset, (0, DRAG_DY), 0),
            (lidded_box.get_link("slider"), slider_pos + target_offset, (0, DRAG_DY), 0),
            (wheel.links[-1], wheel_pos + (0.0, 0.0, 0.06) + target_offset, (DRAG_DY // 4, 0), SETTLE_STEPS),
        ]
        aim_dir = (CAM_LOOKAT - CAM_POS) / np.linalg.norm(CAM_LOOKAT - CAM_POS)
        for link, point, (drag_dx, drag_dy), n_settle_steps in drags:
            scene.viewer.set_camera_pose(pos=point + (CAM_POS - CAM_LOOKAT), lookat=point)
            # A press casts its ray from the camera of the last draw, so it follows the move once a whole draw has run
            # since, a threaded viewer being possibly halfway through a draw when the camera moves.
            for _ in range(2):
                is_drawing.clear()
                scene.viewer.update(force=True)
                wait_for_viewer_events(viewer_window, is_drawing.is_set)
            x, y = viewport_size[0] // 2, viewport_size[1] // 2
            viewer_window.dispatch_event("on_mouse_press", x, y, MouseButton.LEFT, 0)
            wait_for_event_handled()
            # The press grabs the aimed link, at a point on the ray through the center of the view
            assert plugin._held_link is link
            point_local = plugin._held_point_local
            link_pos = tensor_to_array(link.get_pos(envs_idx=target_env_idx, relative=False).squeeze(0))
            link_quat = tensor_to_array(link.get_quat(envs_idx=target_env_idx, relative=False).squeeze(0))
            point_offset = gu.transform_by_trans_quat(point_local, link_pos, link_quat) + target_offset - point
            assert np.linalg.norm(point_offset - (point_offset @ aim_dir) * aim_dir) < 2e-3
            for _ in range(STEPS):
                x, y = x + drag_dx, y + drag_dy
                viewer_window.dispatch_event("on_mouse_drag", x, y, drag_dx, drag_dy, MouseButton.LEFT, 0)
                wait_for_event_handled()
                cursor_pos_prev = plugin._prev_mouse_scene_pos
                scene.step()
            cursor_vel = (plugin._prev_mouse_scene_pos - cursor_pos_prev) / DT
            link_quat = tensor_to_array(link.get_quat(envs_idx=target_env_idx, relative=False).squeeze(0))
            link_vel = tensor_to_array(link.get_vel(envs_idx=target_env_idx, relative=False).squeeze(0))
            link_ang = tensor_to_array(link.get_ang(envs_idx=target_env_idx).squeeze(0))
            point_vel = link_vel + np.cross(link_ang, gu.transform_by_quat(point_local, link_quat))
            point_vel_along = point_vel @ cursor_vel / (cursor_vel @ cursor_vel)
            assert_allclose(point_vel_along, box_response, rtol=0.5)
            # The lidded box swings about its lid at most, which keeps the grabbed point on the cursor
            if link.name == "lid":
                assert np.linalg.norm(point_vel - point_vel_along * cursor_vel) < 0.002
            for _ in range(n_settle_steps):
                scene.step()
            if n_settle_steps > 0:
                settled_ang = tensor_to_array(link.get_ang(envs_idx=target_env_idx).squeeze(0))
                assert np.linalg.norm(settled_ang) < 0.05
            viewer_window.dispatch_event("on_mouse_release", x, y, MouseButton.LEFT, 0)
            wait_for_event_handled()

    probe_dir = (0.0, 0.0, -1.0)
    stack_probe = (target_offset[0], STACK_LANE_Y, PROBE_Z)
    stack_entity = target if use_visual_geom else decoy
    stack_distance = PROBE_Z - ((TARGET_Z + 0.5 * TARGET_SIZE) if use_visual_geom else (DECOY_Z + 0.5 * DECOY_SIZE))
    stack_position = (*stack_probe[:2], PROBE_Z - stack_distance)
    stack_hit = plugin._raycaster.cast(stack_probe, probe_dir)
    assert stack_hit.geom.entity is stack_entity
    assert_allclose(stack_hit.distance, stack_distance, tol=1e-6)
    assert_allclose(stack_hit.position, stack_position, tol=1e-6)

    # A hit stays the answer to its own ray once a later cast has run, both reading the same buffers.
    plugin._raycaster.cast((target_offset[0], OPTOUT_LANE_Y, PROBE_Z), probe_dir)
    assert_allclose(stack_hit.position, stack_position, tol=1e-6)
    assert stack_hit.env_idx == target_env_idx

    # The plugin casts a hover ray of its own on every frame the viewer draws, which overlaps a cast issued from here
    # wherever the viewer runs in a thread. Casting the opt-out lane alongside reproduces that overlap on every
    # platform: it answers with another entity in one cast mode and with nothing in the other, both of which the probes
    # below report should two casts share the hit they read back.
    is_hovering = True

    def hover():
        while is_hovering:
            plugin._raycaster.cast((target_offset[0], OPTOUT_LANE_Y, PROBE_Z), probe_dir)

    hover_thread = threading.Thread(target=hover)
    hover_thread.start()
    try:
        for _ in range(CONCURRENT_PROBES):
            stack_hit = plugin._raycaster.cast(stack_probe, probe_dir)
            assert stack_hit.geom.entity is stack_entity
            assert_allclose(stack_hit.distance, stack_distance, tol=1e-6)
        # A hover cast raising would leave the probes above running alone, hence unable to catch anything.
        assert hover_thread.is_alive()
    finally:
        is_hovering = False
        hover_thread.join()

    if not use_visual_geom:
        # A ray crossing the surface exactly on an edge shared by two triangles must be reported as a hit: the two
        # inside tests disagree there, so rounding can place the ray outside both triangles at once and let it through
        # the surface. Every edge of a closed mesh is shared, and aiming radially at each midpoint of a convex one
        # meets that edge first.
        edge_geom = edge_target.geoms[0]
        edge_verts = tensor_to_array(edge_geom.get_verts())
        if target_env_idx is not None:
            edge_verts = edge_verts[target_env_idx] + target_offset
        edge_center = edge_verts.mean(axis=0)
        for face in edge_geom.init_faces:
            for i_v0, i_v1 in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                midpoint = 0.5 * (edge_verts[i_v0] + edge_verts[i_v1])
                outward = midpoint - edge_center
                outward /= np.linalg.norm(outward)
                edge_hit = plugin._raycaster.cast(midpoint + EDGE_PROBE_RANGE * outward, -outward)
                assert edge_hit is not None and edge_hit.geom.entity is edge_target
                assert_allclose(edge_hit.distance, EDGE_PROBE_RANGE, tol=5e-6)
        return

    kinematic_hit = plugin._raycaster.cast((target_offset[0], KINEMATIC_LANE_Y, PROBE_Z), probe_dir)
    assert kinematic_hit.geom.entity is kinematic
    assert_allclose(kinematic_hit.distance, PROBE_Z - BOX_LENGTH, tol=1e-6)
    assert plugin._raycaster.cast((target_offset[0], OPTOUT_LANE_Y, PROBE_Z), probe_dir) is None

    # A kinematic entity carries no mass or inertia, so dragging it is forbidden. RAY_T places it that fraction of the
    # way from the camera to what it looks at, which puts it on the centre ray ahead of anything the box can reach.
    parked_pos = (0.0, CAM_POS[1] * (1.0 - RAY_T), CAM_POS[2] - RAY_T * (CAM_POS[2] - BOX_LENGTH))
    kinematic.set_pos(parked_pos)
    scene.step()
    x, y = viewport_size[0] // 2, viewport_size[1] // 2
    viewer_window.dispatch_event("on_mouse_motion", x, y, 0, 0)
    viewer_window.dispatch_event("on_mouse_press", x, y, MouseButton.LEFT, 0)
    wait_for_event_handled()
    viewer_window.dispatch_event("on_mouse_drag", x, y + DRAG_DY, 0, DRAG_DY, MouseButton.LEFT, 0)
    wait_for_event_handled()
    scene.step()

    assert viewer_window.is_active
    assert plugin._held_link is None
    assert_allclose(kinematic.get_pos(), parked_pos, tol=gs.EPS)


@pytest.mark.skipif(not IS_INTERACTIVE_VIEWER_AVAILABLE, reason=SKIP_NO_VIEWER)
@pytest.mark.parametrize("add_box", [False, True])
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
def test_add_camera_consistency(add_box, renderer, show_viewer):
    CAM_RES = (128, 128)
    CAM_POS = (0.0, -2.0, 1.5)
    CAM_LOOKAT = (0.0, 0.0, 0.0)
    CAM_FOV = 60.0

    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            ambient_light=(0.1, 0.1, 0.1),
        ),
        viewer_options=gs.options.ViewerOptions(
            res=CAM_RES,
            camera_pos=CAM_POS,
            camera_lookat=CAM_LOOKAT,
            camera_fov=CAM_FOV,
        ),
        renderer=renderer,
        show_viewer=True,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    if add_box:
        scene.add_entity(
            gs.morphs.Box(
                size=(0.1, 0.1, 0.1),
                pos=(0.1, 0.1, 0.1),
                fixed=True,
            ),
        )
    camera = scene.add_camera(
        res=CAM_RES,
        pos=CAM_POS,
        lookat=CAM_LOOKAT,
        fov=CAM_FOV,
        GUI=show_viewer,
    )
    scene.build()

    # Both cameras compute the look-at pose in double precision, whatever the precision of the simulation, the camera
    # handing it over in single precision
    cam_pose = gu.pos_lookat_up_to_T(np.array(CAM_POS), np.array(CAM_LOOKAT), np.array((0.0, 0.0, 1.0)))
    assert_equal(scene.viewer.camera_pose, cam_pose)
    assert_equal(camera.transform, cam_pose.astype(np.float32))

    # Render from interactive viewer
    viewer_window = scene.visualizer.viewer._window
    assert viewer_window.is_active
    viewer_rgb, *_ = viewer_window.render_offscreen(
        viewer_window._camera_node, viewer_window._renderer, rgb=True, depth=False, seg=False, normal=False
    )

    # Render from add_camera
    add_cam_rgb, *_ = camera.render(rgb=True)

    # Compare brightness (mean pixel value)
    viewer_brightness = viewer_rgb.mean()
    add_cam_brightness = add_cam_rgb.mean()

    brightness_ratio = add_cam_brightness / viewer_brightness
    assert 0.99 <= brightness_ratio <= 1.01, (
        f"add_camera brightness ({add_cam_brightness:.2f}) should match "
        f"interactive viewer brightness ({viewer_brightness:.2f}), "
        f"but ratio is {brightness_ratio:.2f}"
    )


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
@pytest.mark.skipif(not IS_INTERACTIVE_VIEWER_AVAILABLE, reason=SKIP_NO_VIEWER)
def test_rasterizer_camera_sensor(renderer):
    # The sensor must share the interactive viewer's OpenGL context instead of creating a conflicting one.
    CAM_RES = (128, 64)

    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            res=CAM_RES,
            run_in_thread=False,
        ),
        renderer=renderer,
        show_viewer=True,
    )
    # At least one entity is needed to ensure the rendered image is not entirely blank,
    # otherwise it is not possible to verify that something was actually rendered.
    scene.add_entity(
        gs.morphs.Plane(),
    )
    camera_sensor = scene.add_sensor(
        RasterizerCameraOptions(
            res=CAM_RES,
        )
    )
    scene.build()

    viewer_window = scene.visualizer.viewer._window
    assert viewer_window.is_active

    scene.step()

    data = camera_sensor.read()
    assert data.rgb.float().std() > 1.0, "RGB std too low, image may be blank"


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
@pytest.mark.skipif(not IS_INTERACTIVE_VIEWER_AVAILABLE, reason=SKIP_NO_VIEWER)
def test_camera_viewer_resolution_independence(renderer):
    # A camera renders into its own offscreen FBO, sized to the camera resolution and independent of the
    # interactive window. With an interactive viewer shown, the rendered image must still match the camera
    # resolution, not the (different) viewer resolution, otherwise it no longer matches the camera intrinsics.
    viewer_res = (640, 480)
    camera_res = (360, 240)
    box_halfsize = 0.5
    camera_dist = 3.0
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            res=viewer_res,
        ),
        renderer=renderer,
        show_viewer=True,
        show_FPS=False,
    )
    scene.add_entity(
        gs.morphs.Box(
            size=(2.0 * box_halfsize, 2.0 * box_halfsize, 2.0 * box_halfsize),
            pos=(0.0, 0.0, 0.0),
            fixed=True,
        ),
    )
    camera = scene.add_camera(
        res=camera_res,
        pos=(0.0, 0.0, camera_dist),
        lookat=(0.0, 0.0, 0.0),
        near=1.0,
        far=10.0,
    )
    scene.build()

    rgb, depth, _, _ = camera.render(rgb=True, depth=True)
    assert rgb.shape[:2] == (camera_res[1], camera_res[0])
    assert depth.shape[:2] == (camera_res[1], camera_res[0])

    # The on-axis center pixel hits the front face of the box, at metric depth camera_dist - box_halfsize.
    assert_allclose(depth[camera_res[1] // 2, camera_res[0] // 2], camera_dist - box_halfsize, atol=1e-3)


@pytest.mark.required
@pytest.mark.parametrize("with_viewer", [False, True])
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
@pytest.mark.skipif(not IS_INTERACTIVE_VIEWER_AVAILABLE, reason=SKIP_NO_VIEWER)
def test_camera_gui(with_viewer, renderer):
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            run_in_thread=(sys.platform == "linux"),
        ),
        renderer=renderer,
        show_viewer=with_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    scene.add_entity(
        gs.morphs.Box(
            size=(0.5, 0.5, 0.5),
            pos=(0.0, 0.0, 0.5),
            fixed=True,
        ),
    )
    camera = scene.add_camera(
        res=(129, 96),
        pos=(2.0, 0.0, 1.2),
        lookat=(0.0, 0.0, 0.5),
        GUI=True,
    )
    scene.build()

    # Render twice so both initial window/texture creation and subsequent frame updates (plus GL context round-trips)
    # are exercised.
    rgb_0, depth_0, seg_0, normal_0 = camera.render(rgb=True, depth=True, segmentation=True, normal=True)
    rgb_1, depth_1, seg_1, normal_1 = camera.render(rgb=True, depth=True, segmentation=True, normal=True)
    assert_equal(rgb_1, rgb_0)
    assert_equal(depth_1, depth_0)
    assert_equal(seg_1, seg_0)
    assert_equal(normal_1, normal_0)
    assert "cv2" not in sys.modules

    if with_viewer:
        assert scene.viewer.is_alive()

    # Disabling GUI tears down the camera windows cleanly and leaves subsequent renders intact
    camera.GUI = False
    rgb_2, *_ = camera.render(rgb=True)
    assert_equal(rgb_2, rgb_0)


@pytest.mark.required
@pytest.mark.skipif(not IS_INTERACTIVE_VIEWER_AVAILABLE, reason=SKIP_NO_VIEWER)
def test_thread_crash_traceback_report():
    class CrashOnDrawPlugin(gs.vis.viewer_plugins.ViewerPlugin):
        def __init__(self):
            super().__init__()
            self.should_crash = False
            self.crash_started = threading.Event()

        def on_draw(self):
            if self.should_crash:
                # Leave time for the main thread to ask for an image before the viewer dies
                self.crash_started.set()
                time.sleep(0.5)
                raise AttributeError("Deliberate viewer thread crash.")

    run_in_thread = sys.platform == "linux"
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            run_in_thread=run_in_thread,
        ),
        show_viewer=True,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    camera = scene.add_camera(
        res=(64, 64),
    )
    crash_plugin = CrashOnDrawPlugin()
    scene.viewer.add_plugin(crash_plugin)
    scene.build()
    camera.render()

    # Enable crashing only after init is complete to avoid corrupting the init path
    crash_plugin.should_crash = True

    if run_in_thread:
        # The viewer serves the cameras between two frames, so the request must come once the crashing frame has started
        assert crash_plugin.crash_started.wait(timeout=30.0)

        # The camera waiting for its image when the viewer thread dies reports the error, and so does any later step
        for func in (camera.render, scene.step):
            with pytest.raises(gs.GenesisException) as exc_info:
                func()
            assert exc_info.type is gs.GenesisException
            assert isinstance(exc_info.value.__cause__, AttributeError)
            assert "Deliberate viewer thread crash." in str(exc_info.value.__cause__)
    else:
        # Non-threaded: exception propagates directly through scene.step(), which redraws only once a refresh is due
        time.sleep(1.0 / scene.viewer.refresh_rate)
        with pytest.raises(AttributeError, match="Deliberate viewer thread crash."):
            scene.step()
        with pytest.raises(AttributeError, match="Deliberate viewer thread crash."):
            scene.viewer.run()
