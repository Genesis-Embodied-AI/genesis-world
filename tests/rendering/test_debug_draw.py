import os
import sys

import numpy as np
import pytest
import torch

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.mesh as mu
from genesis.engine.render_context import LABELS_HUE_STEP, Points
from genesis.engine.solvers.rigid.rigid_solver import HIBERNATION_TINT
from genesis.utils.misc import qd_to_torch

from ..conftest import IS_INTERACTIVE_VIEWER_AVAILABLE, SKIP_NO_VIEWER
from ..utils.assertions import assert_allclose, assert_equal, rgb_array_to_png_bytes
from .conftest import RENDERER_TYPE


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
def test_draw_debug(renderer, show_viewer):
    if "GS_DISABLE_OFFSCREEN_MARKERS" in os.environ:
        pytest.skip("Offscreen rendering of markers is forcibly disabled. Skipping...")

    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            rendered_envs_idx=[0, 2],
        ),
        renderer=renderer,
        show_viewer=show_viewer,
        show_FPS=False,
    )
    cam = scene.add_camera(
        pos=(3.5, 0.5, 2.5),
        lookat=(0.0, 0.0, 0.5),
        up=(0.0, 0.0, 1.0),
        res=(640, 640),
        env_idx=2,
        GUI=show_viewer,
        debug=True,
    )
    scene.build(n_envs=3)

    rgb_array, *_ = cam.render(rgb=True, depth=False, segmentation=False, colorize_seg=False, normal=False)
    assert_allclose(np.std(rgb_array.reshape((-1, 3)), axis=0), 0.0, tol=gs.EPS)

    arrow_obj = scene.draw_debug_arrow(
        pos=(0, 0.4, 0.1),
        vec=(0, 0.3, 0.8),
        color=(1, 0, 0),
    )
    circular_arrow_obj = scene.draw_debug_circular_arrow(
        pos=(0.3, -0.3, 0.3),
        vec=(0.0, 0.0, 0.15),
        color=(1, 0.5, 0, 1),
    )
    scene.draw_debug_line(
        start=(0.7, -0.3, 0.7),
        end=(0.6, 0.2, 0.7),
        radius=0.01,
        color=(1, 0, 0, 1),
    )
    sphere_obj = scene.draw_debug_sphere(
        pos=(-0.3, 0.3, 0.0),
        radius=0.15,
        color=(0, 1, 0),
    )
    frame_obj = scene.draw_debug_frame(
        T=np.array(
            [
                [1.0, 0.0, 0.0, -0.3],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, -0.2],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
        axis_length=0.5,
        origin_size=0.03,
        axis_radius=0.02,
    )
    scene.visualizer.update()

    rgb_array, *_ = cam.render(rgb=True, depth=False, segmentation=False, colorize_seg=False, normal=False)
    rgb_array_flat = rgb_array.reshape((-1, 3)).astype(np.int32)
    assert (np.std(rgb_array_flat, axis=0) > 10.0).any()
    rgb_array_prev = rgb_array_flat

    # An arrow drawn for every environment at once holds one shared instance while a frame and a sphere hold one
    # per environment, so placing all three again is what says an object keeps the instances it was drawn with.
    poses = gu.trans_to_T(np.zeros((2, 2, 3)))
    for i in range(2):
        poses[:, i] = gu.trans_quat_to_T(2.0 * (np.random.rand(2, 3) - 0.5), np.random.rand(2, 4))
        arrow_pose = gu.trans_quat_to_T(2.0 * (np.random.rand(3) - 0.5), np.random.rand(4))
        circular_pose = gu.trans_quat_to_T(2.0 * (np.random.rand(3) - 0.5), np.random.rand(4))
        scene.update_debug_objects(
            [frame_obj, sphere_obj, arrow_obj, circular_arrow_obj], [*poses, arrow_pose, circular_pose]
        )
        scene.visualizer.update()
        rgb_array, *_ = cam.render(rgb=True, depth=False, segmentation=False, colorize_seg=False, normal=False)
        rgb_array_flat = rgb_array.reshape((-1, 3)).astype(np.int32)
        assert (np.std(rgb_array_flat - rgb_array_prev, axis=0) > 10.0).any()
        rgb_array_prev = rgb_array_flat

    scene.clear_debug_objects()
    scene.visualizer.update()
    rgb_array, *_ = cam.render(rgb=True, depth=False, segmentation=False, colorize_seg=False, normal=False)
    assert_allclose(np.std(rgb_array.reshape((-1, 3)), axis=0), 0.0, tol=gs.EPS)

    # Points hold no normals, and face the camera in the image of the normals as they are shaded
    points_obj = scene.draw_debug_points(poss=0.05 * np.random.rand(100, 3), colors=(1.0, 0.0, 0.0, 1.0))
    scene.visualizer.update()
    *_, normal_array = cam.render(rgb=False, depth=False, segmentation=False, colorize_seg=False, normal=True)
    cam_dir = np.array((3.5, 0.5, 2.5)) / np.linalg.norm((3.5, 0.5, 2.5))
    assert np.isclose(normal_array, (0.5 * cam_dir + 0.5) * 255.0, atol=3.0).all(axis=-1).any()
    scene.clear_debug_object(points_obj)
    scene.visualizer.update()

    # A mesh is drawn at the scale of its transform, and placed again at the scale of the new one
    boxes_T = gu.trans_to_T(np.array(((0.0, 0.0, 0.5), (0.0, 0.0, 0.5))))
    boxes_T[:, :3, :3] *= np.array((2.0, 4.0))[:, None, None]
    box_obj = scene.draw_debug_mesh(mu.create_box(extents=(0.1, 0.1, 0.1), color=(0.0, 0.0, 1.0, 1.0)), T=boxes_T[0])
    box_widths = []
    for box_T in boxes_T:
        if box_widths:
            scene.update_debug_objects([box_obj], [box_T])
        rgb_array, *_ = cam.render(rgb=True, depth=False, segmentation=False, colorize_seg=False, normal=False)
        box_cols = np.flatnonzero((rgb_array != rgb_array[0, 0]).any(axis=(0, 2)))
        box_widths.append(box_cols[-1] - box_cols[0])
    assert_allclose(box_widths[1] / box_widths[0], 2.0, tol=0.1)


@pytest.mark.slow  # ~250s
@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
@pytest.mark.skipif(not IS_INTERACTIVE_VIEWER_AVAILABLE, reason=SKIP_NO_VIEWER)
def test_sensors_draw_debug(n_envs, renderer_type, renderer, png_snapshot):
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            # Force screen-independent low-quality resolution when running unit tests for consistency
            res=(320, 320),
            # Enable running in background thread if supported by the platform
            run_in_thread=(sys.platform == "linux"),
            camera_pos=(2.0, 2.0, 2.0),
            camera_lookat=(0.0, 0.0, 0.2),
        ),
        profiling_options=gs.options.ProfilingOptions(
            show_FPS=False,
        ),
        renderer=renderer,
        show_viewer=True,
    )

    # A small ground whose corners all stay in view, since a software renderer misdraws geometry that leaves the view
    scene.add_entity(
        gs.morphs.Plane(
            pos=(0.0, 0.3, 0.0),
            plane_size=(1.0, 1.2),
        ),
    )

    floating_box = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.5),
            fixed=True,
        )
    )
    floating_box.add_sensor(
        gs.sensors.IMU(
            pos_offset=(0.0, 0.0, 0.1),
            draw_debug=True,
        )
    )

    ground_box = scene.add_entity(
        gs.morphs.Box(
            size=(0.4, 0.2, 0.1),
            pos=(-0.25, 0.0, 0.05),
        ),
        material=gs.materials.Rigid(
            rho=200.0,
        ),
    )
    contact_sensor = ground_box.add_sensor(
        gs.sensors.Contact(
            draw_debug=True,
            debug_sphere_radius=0.08,
            debug_color=(1.0, 0.5, 1.0, 1.0),
        )
    )
    ground_box.add_sensor(
        gs.sensors.ContactForce(
            draw_debug=True,
            debug_scale=0.01,
        )
    )
    floating_box.add_sensor(
        gs.sensors.Raycaster(
            pattern=gs.sensors.raycaster.GridPattern(
                resolution=0.2,
                size=(0.4, 0.4),
                direction=(0.0, 0.0, -1.0),
            ),
            pos_offset=(0.2, 0.0, -0.1),
            return_world_frame=True,
            draw_debug=True,
        )
    )
    floating_box.add_sensor(
        gs.sensors.Raycaster(
            pattern=gs.sensors.raycaster.SphericalPattern(
                n_points=(6, 6),
                fov=(60.0, (-120.0, -60.0)),
            ),
            pos_offset=(0.0, 0.5, 0.0),
            return_world_frame=False,
            draw_debug=True,
            debug_sphere_radius=0.01,
            debug_ray_start_color=(1.0, 1.0, 0.0, 1.0),
            debug_ray_hit_color=(0.5, 1.0, 1.0, 1.0),
        )
    )
    # Behind the camera, so that turning it changes nothing in view. A half turn about the vertical axis maps the box
    # onto itself, which keeps the bounds of the scene that the shadows are fitted to.
    kinematic_box = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(2.4, 2.4, 2.2),
        ),
        material=gs.materials.Kinematic(),
    )

    scene.build(n_envs=n_envs)

    for _ in range(5):
        scene.step()

    viewer_window = scene.visualizer.viewer._window
    assert viewer_window.is_active
    rgb_arr, *_ = viewer_window.render_offscreen(
        viewer_window._camera_node, viewer_window._renderer, rgb=True, depth=False, seg=False, normal=False
    )

    assert rgb_array_to_png_bytes(rgb_arr) == png_snapshot

    # A sensor reading is a step output, so a setter moving the scene hides the debug drawing of the sensors until the
    # next step rather than showing the previous reading at the new pose. The pink sphere of the contact sensor marks
    # the contact of the ground box, and it stays hidden once a setter lifts the box, right away and after a step.
    # A setter on a solver the readings of no sensor depend on keeps the debug drawing of every sensor.
    PINK_LOWER, PINK_UPPER = (200, 60, 200), (255, 190, 255)
    assert ((PINK_LOWER <= rgb_arr) & (rgb_arr <= PINK_UPPER)).all(axis=-1).any()
    # The sphere the user hides is gone until shown again
    (contact_sphere,) = (
        marker
        for marker in scene.sim.render_context.get_markers()
        if isinstance(marker, Points) and marker.color == (1.0, 0.5, 1.0, 1.0)
    )
    pink_pixel_counts = []
    for hidden in (True, False):
        contact_sensor.render_context.set_hidden(contact_sphere, hidden)
        rgb_shown, *_ = viewer_window.render_offscreen(
            viewer_window._camera_node, viewer_window._renderer, rgb=True, depth=False, seg=False, normal=False
        )
        pink_pixel_counts.append(((PINK_LOWER <= rgb_shown) & (rgb_shown <= PINK_UPPER)).all(axis=-1).sum())
    assert pink_pixel_counts[0] < pink_pixel_counts[1]
    assert_equal(rgb_shown, rgb_arr)
    kinematic_box.set_quat((0.0, 0.0, 0.0, 1.0))
    rgb_arr_kept, *_ = viewer_window.render_offscreen(
        viewer_window._camera_node, viewer_window._renderer, rgb=True, depth=False, seg=False, normal=False
    )
    assert_equal(rgb_arr_kept, rgb_arr)
    ground_box.set_pos((-0.25, 0.0, 0.3))
    for _ in range(2):
        rgb_arr, *_ = viewer_window.render_offscreen(
            viewer_window._camera_node, viewer_window._renderer, rgb=True, depth=False, seg=False, normal=False
        )
        assert not ((PINK_LOWER <= rgb_arr) & (rgb_arr <= PINK_UPPER)).all(axis=-1).any()
        scene.step()


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_tactile_debug_markers(show_viewer, n_envs, tol):
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, -1.5, 1.0),
            camera_lookat=(0.25, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
        name="plane",
    )
    box_a = scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, 0.0, 0.10),
        )
    )
    box_b = scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.5, 0.0, 0.10),
        )
    )

    # Probe 0 sits on the bottom face (touching the plane); probe 1 sits on the top face (not in contact).
    probes_bottom_top = ((0.0, 0.0, -0.1), (0.0, 0.0, 0.1))
    normals_bottom_top = ((0.0, 0.0, -1.0), (0.0, 0.0, 1.0))
    depth_rgb = (0.2, 0.8, 0.4)
    prox_rgb = (0.9, 0.4, 0.1)

    depth_sensor = box_a.add_sensor(
        gs.sensors.ContactDepthProbe(
            probe_local_pos=probes_bottom_top,
            probe_radius=0.02,
            debug_probe_color=depth_rgb,
            debug_contact_color=depth_rgb,
            draw_debug=True,
        )
    )
    box_a.add_sensor(
        gs.sensors.ProximityTaxel(
            probe_local_pos=probes_bottom_top,
            probe_local_normal=normals_bottom_top,
            probe_radius=0.02,
            track_link_idx=gs.indices.Entity.named("plane"),
            debug_probe_color=prox_rgb,
            draw_debug=True,
        )
    )
    box_a.add_sensor(
        gs.sensors.ProximityTaxel(
            probe_local_pos=probes_bottom_top,
            probe_local_normal=normals_bottom_top,
            probe_radius=0.02,
            track_link_idx=gs.indices.Entity.named("plane"),
            debug_probe_color=prox_rgb,
        )
    )
    box_b.add_sensor(
        gs.sensors.ProximityTaxel(
            probe_local_pos=probes_bottom_top,
            probe_local_normal=normals_bottom_top,
            probe_radius=0.02,
            track_link_idx=gs.indices.Entity.named("plane"),
            debug_probe_color=prox_rgb,
            draw_debug=True,
        )
    )

    scene.build(n_envs=n_envs)
    for _ in range(3):
        scene.step()

    # Confirm mixed contact state so the union check catches overwriting probe activity with contact activity.
    depths = depth_sensor.read()
    assert (depths[..., 0] > 0.0).all()
    assert_equal(depths[..., 1], 0.0)

    scene.sim.render_context.get_markers()
    scene.step()
    markers = scene.sim.render_context.get_markers()

    # Matching probe and contact colors share one Points marker whose activity is the union of both groups.
    (depth_centers,) = (m for m in markers if isinstance(m, Points) and m.color == (*depth_rgb, 1.0))
    assert depth_centers.is_active.all()

    # Non-contiguous ProximityTaxel debug selection [0, 2] draws 4 probes (2 on box_a + 2 on box_b), skipping sensor 1.
    (prox_centers,) = (m for m in markers if isinstance(m, Points) and m.color == (*prox_rgb, 1.0))
    local_probes = torch.tensor(probes_bottom_top, dtype=gs.tc_float, device=gs.device)
    expected_a = gu.transform_by_trans_quat(local_probes, box_a.get_pos()[..., None, :], box_a.get_quat()[..., None, :])
    expected_b = gu.transform_by_trans_quat(local_probes, box_b.get_pos()[..., None, :], box_b.get_quat()[..., None, :])
    expected_pos = torch.cat((expected_a, expected_b), dim=-2)
    actual_pos = prox_centers.pos[0] if n_envs == 0 else prox_centers.pos
    assert_allclose(actual_pos, expected_pos, tol=tol)


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.skipif(not IS_INTERACTIVE_VIEWER_AVAILABLE, reason=SKIP_NO_VIEWER)
def test_draw_debug_frustum_and_trajectory(n_envs, renderer_type, renderer, png_snapshot):
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            # Force screen-independent low-quality resolution when running unit tests for consistency
            res=(480, 320),
            # Enable running in background thread if supported by the platform
            run_in_thread=(sys.platform == "linux"),
            camera_pos=(3.5, 0.0, 2.5),
            camera_lookat=(0.0, 0.0, 0.5),
        ),
        profiling_options=gs.options.ProfilingOptions(
            show_FPS=False,
        ),
        renderer=renderer,
        show_viewer=True,
    )

    # Add a box inside the sensor camera frustum
    scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.4, 0.0, 0.7),
            fixed=True,
        ),
        surface=gs.surfaces.Default(
            color=(0.2, 0.6, 1.0, 1.0),
        ),
    )

    sensor_cam = scene.add_camera(
        res=(640, 480),
        pos=(0.0, 0.0, 0.9),
        lookat=(0.8, 0.0, 0.5),
        up=(0.0, 1.0, 0.0),
        fov=30,
        near=0.1,
        far=0.7,
        GUI=False,
    )

    scene.build(n_envs=n_envs)

    scene.draw_debug_frustum(sensor_cam, color=(0.0, 1.0, 0.0, 0.3))

    t = np.linspace(0, 2 * np.pi, 50)
    positions = np.column_stack([0.8 * np.cos(t), 0.8 * np.sin(t), np.full_like(t, 0.5)])
    scene.draw_debug_trajectory(positions, radius=0.02, color=(1.0, 0.5, 0.0, 1.0))

    viewer_window = scene.visualizer.viewer._window
    assert viewer_window.is_active

    scene.visualizer.viewer.update(auto_refresh=True, force=True)
    rgb_arr, *_ = viewer_window.render_offscreen(
        viewer_window._camera_node, viewer_window._renderer, rgb=True, depth=False, seg=False, normal=False
    )

    assert rgb_array_to_png_bytes(rgb_arr) == png_snapshot


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_islands_and_hibernation_colors(n_envs, renderer, show_viewer):
    RES = (160, 120)
    BOX_COLOR = (0.85, 0.45, 0.2, 1.0)
    # The stacked box is the same color at half the brightness, telling the geoms of one island apart by brightness
    DARK_BOX_COLOR = (0.425, 0.225, 0.1, 1.0)

    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            use_hibernation=True,
            vis=gs.options.RigidVisOptions(
                islands=True,
                hibernation=True,
            ),
        ),
        vis_options=gs.options.VisOptions(
            # Ambient light alone shades every face of a link with its exact color, which is read back pixel by pixel
            ambient_light=(1.0, 1.0, 1.0),
            lights=[],
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.3, -2.4, 1.4),
            camera_lookat=(0.3, 0.0, 0.15),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    # The ground is a fixed box, which belongs to no island and stays drawn as it is. Software rendering backends
    # misrasterize geometry reaching outside the frustum, so it is sized to stay in frame.
    scene.add_entity(
        gs.morphs.Box(
            size=(2.0, 1.0, 0.02),
            pos=(0.3, 0.0, -0.01),
            fixed=True,
        ),
        surface=gs.surfaces.Default(
            color=(0.6, 0.85, 0.55, 1.0),
        ),
    )
    # Two boxes stacked on the ground, one island through their contact, and a third one resting on its own
    boxes = [
        scene.add_entity(
            gs.morphs.Box(
                size=(0.2, 0.2, 0.2),
                pos=pos,
            ),
            surface=gs.surfaces.Default(
                color=color,
            ),
        )
        for pos, color in (
            ((0.0, 0.0, 0.1), BOX_COLOR),
            ((0.0, 0.0, 0.3), DARK_BOX_COLOR),
            ((0.7, 0.0, 0.1), BOX_COLOR),
        )
    ]
    # The debug cameras draw the colors, and the other ones the entities as they look, each in its environment
    cams_debug, cams_plain = (
        [
            scene.add_camera(
                res=RES,
                pos=(0.3, -2.4, 1.4),
                lookat=(0.3, 0.0, 0.15),
                fov=45,
                env_idx=env_idx,
                debug=debug,
            )
            for env_idx in (range(n_envs) if n_envs > 0 else (None,))
        ]
        for debug in (True, False)
    )
    scene.build(n_envs=n_envs)
    render_context = scene.rigid_solver.render_context
    # In the second environment the third box tops the stack, so every box shares one island there
    if n_envs > 0:
        boxes[2].set_pos((0.0, 0.0, 0.5), envs_idx=1)
    links_idxc = {key[1]: idxc for idxc, key in scene.segmentation_idx_dict.items() if idxc > 0}

    def get_links_color(cams):
        rgb, _, seg, _ = zip(*(cam.render(rgb=True, segmentation=True) for cam in cams))
        # The median over the pixels of a link leaves its antialiased edges out
        return np.array(
            [
                [np.median(rgb_env[seg_env == links_idxc[link.idx]], axis=0) for link in scene.rigid_solver.links]
                for rgb_env, seg_env in zip(rgb, seg)
            ]
        )

    # Long enough for the top box to join the island, short enough for every link to stay awake
    for _ in range(5):
        scene.step()

    # Awake, the links of one island share one hue, each at the brightness of its own material, and the islands of one
    # environment have distinct hues. The cameras showing the scene as it looks draw the materials.
    colors_awake = get_links_color(cams_debug)
    colors_plain = get_links_color(cams_plain)
    assert_allclose(colors_plain[:, (1, 3)], 255.0 * np.array(BOX_COLOR[:3]), atol=4.0)
    assert_allclose(colors_plain[:, 2].sum(axis=-1) / colors_plain[:, 1].sum(axis=-1), 0.5, atol=0.05)
    # Pixels encode the shaded color through a gamma that is no exact inverse of the sRGB decode of the material, so a
    # brightness scaling shifts their chromaticity by a few percent
    chroma_awake = colors_awake / colors_awake.sum(axis=-1, keepdims=True)
    assert_allclose(chroma_awake[:, 1], chroma_awake[:, 2], atol=0.04)
    assert_allclose(colors_awake[:, 2].sum(axis=-1) / colors_awake[:, 1].sum(axis=-1), 0.5, atol=0.05)
    assert np.abs(chroma_awake[0, 3] - chroma_awake[0, 1]).max() > 0.2
    if n_envs > 0:
        assert_allclose(colors_awake[1, 3], colors_awake[1, 1], atol=1.0)

    # Asleep, the links keep the hue of their island, faded toward grey
    for _ in range(30):
        scene.step()
    assert qd_to_torch(scene.rigid_solver.dyn_state.links.is_hibernated)[1:].all()
    colors_asleep = get_links_color(cams_debug)
    assert_allclose(get_links_color(cams_plain), colors_plain, atol=1.0)

    # Without the islands, a sleeping link is its material faded toward the same grey, and without hibernation either
    # the debug views draw the links as they look, the ground throughout
    render_context.set_islands(False)
    colors_asleep_plain = get_links_color(cams_debug)
    render_context.set_hibernation(False)
    assert_allclose(get_links_color(cams_debug), colors_plain, atol=1.0)
    for colors in (colors_awake, colors_asleep, colors_asleep_plain):
        assert_equal(colors[:, 0], colors_plain[:, 0])
    # The grey a sleeping link fades toward is read off the fade of its material, then the fade of its island color
    # must land on the same grey
    weight = HIBERNATION_TINT[3]
    grey = (colors_asleep_plain - (1.0 - weight) * colors_plain) / weight
    assert (grey[:, 1:].std(axis=-1) < 6.0).all()
    assert_allclose(colors_asleep[:, 1:], (1.0 - weight) * colors_awake[:, 1:] + weight * grey[:, 1:], atol=6.0)

    # The islands alone color the sleeping links as when they were awake
    render_context.set_islands(True)
    assert_allclose(get_links_color(cams_debug), colors_awake, atol=1.0)


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
def test_collision_wireframe(renderer, png_snapshot, show_viewer):
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            vis=gs.options.RigidVisOptions(
                collision_wireframe=True,
            ),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, -0.8, 0.6),
            camera_lookat=(0.0, 0.0, 0.1),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, -0.2, 0.1),
        ),
    )
    scene.add_entity(
        gs.morphs.Sphere(
            radius=0.1,
            pos=(0.0, 0.2, 0.1),
        ),
    )
    cam = scene.add_camera(
        res=(320, 240),
        pos=(1.0, -0.8, 0.6),
        lookat=(0.0, 0.0, 0.1),
        fov=40,
        debug=True,
    )
    scene.build()

    # The edges are a pixel wide, which each renderer rasterizes slightly differently
    png_snapshot.extension._blurred_kernel_size = 3
    rgb, *_ = cam.render(rgb=True)
    assert rgb_array_to_png_bytes(rgb) == png_snapshot


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
def test_external_forces_arrows(renderer, png_snapshot, show_viewer):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, 0.0),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -1.0, 0.3),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(-0.15, 0.0, 0.0),
        ),
    )
    box_torque = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.15, 0.0, 0.0),
        ),
    )
    cams = [
        scene.add_camera(
            res=(320, 240),
            pos=(0.0, -1.0, 0.3),
            lookat=(0.0, 0.0, 0.0),
            fov=40,
            env_idx=env_idx,
            debug=True,
        )
        for env_idx in range(2)
    ]
    scene.build(n_envs=2)

    # A force pushes the first box and a pure torque twists the second in the first environment alone over one step.
    # Their linear and circular arrows are drawn after the step, through the commands that follow, and are gone after a
    # step without them.
    box.base_link.apply_external_force((20.0, 0.0, 0.0), envs_idx=[0])
    box_torque.base_link.apply_external_torque((0.0, 0.0, 20.0), envs_idx=[0])
    scene.step()
    box.control_dofs_force(0.0)
    for _ in range(2):
        for cam in cams:
            rgb_env, *_ = cam.render(rgb=True)
            assert rgb_array_to_png_bytes(rgb_env) == png_snapshot
        scene.step()


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
def test_circular_arrows(renderer, png_snapshot, show_viewer):
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            constraint_solver=gs.constraint_solver.Newton,
            friction_cone=gs.friction_cone.elliptic,
            enable_torsional_friction=True,
            enable_rolling_friction=True,
            vis=gs.options.RigidVisOptions(
                contact_force_scale=0.03,
            ),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -1.6, 0.8),
            camera_lookat=(0.0, 0.0, 0.15),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    # Finite ground plane sized to sit inside the camera frustum for software renderer parity
    scene.add_entity(
        morph=gs.morphs.Plane(
            plane_size=(1.6, 0.8),
        ),
        material=gs.materials.Rigid(
            friction=0.1,
            friction_torsional=0.30,
            friction_rolling=0.30,
        ),
    )
    sphere = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=0.10,
            pos=(-0.35, 0.0, 0.10),
        ),
        material=gs.materials.Rigid(
            friction=0.1,
            friction_torsional=0.30,
            friction_rolling=0.30,
        ),
        visualize_contact=True,
    )
    box_imu = scene.add_entity(
        gs.morphs.Box(
            size=(0.14, 0.14, 0.14),
            pos=(0.35, 0.0, 0.40),
        ),
    )
    box_imu.add_sensor(
        gs.sensors.IMU(
            draw_debug=True,
            debug_acc_scale=0.005,
            debug_gyro_scale=0.015,
            debug_mag_scale=0.05,
        )
    )
    cam = scene.add_camera(
        res=(320, 240),
        pos=(0.0, -1.6, 0.8),
        lookat=(0.0, 0.0, 0.15),
        fov=45,
        debug=True,
    )
    scene.build()

    scene.draw_debug_circular_arrow(
        pos=(0.0, 0.0, 0.35),
        vec=(0.0, 0.0, 0.10),
        color=(1.0, 0.2, 0.2, 1.0),
    )
    for _ in range(15):
        scene.step()
    sphere.set_dofs_velocity([0.0, 0.0, 0.0, 0.0, 25.0, 35.0])
    box_imu.set_dofs_velocity([0.0, 0.0, 0.0, 2.0, -2.0, 8.0])
    scene.step()

    rgb, *_ = cam.render(rgb=True)
    assert rgb_array_to_png_bytes(rgb) == png_snapshot


@pytest.mark.required
def test_islands_colors_single_tree(renderer, show_viewer):
    RES = (160, 120)
    BOX_COLOR = (0.85, 0.45, 0.2, 1.0)

    # A single box is the only kinematic tree of the scene, which then forms a single island
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            use_hibernation=True,
            vis=gs.options.RigidVisOptions(
                islands=True,
                hibernation=True,
            ),
        ),
        vis_options=gs.options.VisOptions(
            ambient_light=(1.0, 1.0, 1.0),
            lights=[],
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -2.4, 1.4),
            camera_lookat=(0.0, 0.0, 0.15),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Box(
            size=(1.0, 1.0, 0.02),
            pos=(0.0, 0.0, -0.01),
            fixed=True,
        ),
    )
    scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, 0.0, 0.1),
        ),
        surface=gs.surfaces.Default(
            color=BOX_COLOR,
        ),
    )
    cams = [
        scene.add_camera(
            res=RES,
            pos=(0.0, -2.4, 1.4),
            lookat=(0.0, 0.0, 0.15),
            fov=45,
            env_idx=env_idx,
            debug=True,
        )
        for env_idx in range(2)
    ]
    scene.build(n_envs=2)
    box_idxc = next(idxc for idxc, key in scene.segmentation_idx_dict.items() if idxc > 0 and key[1] == 1)

    def get_box_chroma():
        rgb, _, seg, _ = zip(*(cam.render(rgb=True, segmentation=True) for cam in cams))
        colors = np.array([np.median(rgb_env[seg_env == box_idxc], axis=0) for rgb_env, seg_env in zip(rgb, seg)])
        return colors / colors.sum(axis=-1, keepdims=True)

    # The box takes the hue of its island, then fades toward grey once asleep
    scene.step()
    chroma_awake = get_box_chroma()
    assert (np.abs(chroma_awake - np.array(BOX_COLOR[:3]) / sum(BOX_COLOR[:3])).max(axis=-1) > 0.2).all()
    for _ in range(50):
        scene.step()
        if qd_to_torch(scene.rigid_solver.dyn_state.links.is_hibernated)[1:].all():
            break
    assert qd_to_torch(scene.rigid_solver.dyn_state.links.is_hibernated)[1:].all()
    chroma_asleep = get_box_chroma()
    assert (np.abs(chroma_asleep - 1.0 / 3.0).max(axis=-1) < np.abs(chroma_awake - 1.0 / 3.0).max(axis=-1)).all()


@pytest.mark.required
def test_debug_particle_tracking(renderer):
    RES = (160, 120)

    if "GS_DISABLE_OFFSCREEN_MARKERS" in os.environ:
        pytest.skip("Offscreen rendering of markers is forcibly disabled. Skipping...")

    scene = gs.Scene(
        sph_options=gs.options.SPHOptions(
            particle_size=0.04,
        ),
        vis_options=gs.options.VisOptions(
            ambient_light=(1.0, 1.0, 1.0),
            lights=[],
            debug=True,
        ),
        renderer=renderer,
        show_viewer=False,
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.12, 0.12, 0.12),
            pos=(0.0, 0.0, 0.2),
        ),
        material=gs.materials.SPH.Liquid(
            sampler="regular",
        ),
    )
    cams = [
        scene.add_camera(
            res=RES,
            pos=(0.0, -0.8, 0.2),
            lookat=(0.0, 0.0, 0.2),
            fov=40,
            env_idx=env_idx,
            debug=True,
        )
        for env_idx in range(2)
    ]
    scene.build(n_envs=2)

    # Both markers start on the left. In the second environment one particle moves right and the other disappears.
    liquid.set_particles_pos(poss=[(-0.15, -0.2, 0.15), (-0.15, -0.2, 0.25)], particles_idx_local=[1, 5])
    marker = scene.draw_debug_particles(liquid, particles_idx_local=[1, 5], radius=0.04, color=(0.0, 1.0, 0.0, 1.0))
    before = np.stack([cam.render()[0] for cam in cams])
    liquid.set_particles_pos(poss=(0.15, -0.2, 0.15), particles_idx_local=1, envs_idx=1)
    liquid.set_particles_active(actives=False, particles_idx_local=5, envs_idx=1)
    after = np.stack([cam.render()[0] for cam in cams])

    for rgb, right in ((before, False), (after, True)):
        green = np.isclose(rgb, (0, 255, 0), atol=3.0).all(axis=-1)
        halves = green.reshape(2, RES[1], 2, RES[0] // 2).any(axis=(1, 3))
        assert_equal(halves, [[True, False], [not right, right]])

    scene.clear_debug_object(marker)
    cleared = np.stack([cam.render()[0] for cam in cams])
    assert not np.isclose(cleared, (0, 255, 0), atol=3.0).all(axis=-1).any()

    with pytest.raises(gs.GenesisException):
        scene.draw_debug_particles(liquid, particles_idx_local=[0], radius=0.0)
    with pytest.raises(gs.GenesisException):
        scene.draw_debug_particles(liquid, particles_idx_local=[liquid.n_particles])


@pytest.mark.required
def test_muscle_groups_colors(renderer):
    RES = (160, 120)
    MUSCLE_COLOR = (0.5, 0.5, 0.5)

    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            # Ambient light alone shades every particle with its exact color, which is read back pixel by pixel
            ambient_light=(1.0, 1.0, 1.0),
            lights=[],
            debug=True,
        ),
        renderer=renderer,
        show_viewer=False,
    )
    muscle = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, 0.0, 0.15),
        ),
        material=gs.materials.MPM.Muscle(
            sampler="regular",
            n_groups=2,
        ),
        surface=gs.surfaces.Default(
            color=MUSCLE_COLOR,
        ),
    )
    cams = [
        scene.add_camera(
            res=RES,
            pos=(0.0, -0.8, 0.15),
            lookat=(0.0, 0.0, 0.15),
            fov=40,
            env_idx=env_idx,
            debug=True,
        )
        for env_idx in range(2)
    ]
    scene.build(n_envs=2)

    # The camera looks along +y, so that the left half of the image shows the particles on the side of negative x
    is_particle_right = muscle.get_particles_pos()[0, :, 0] > 0.0
    groups_rgb = 255.0 * mu.hsv_to_rgb(np.array([0.0, LABELS_HUE_STEP]), saturation=0.8, value=0.95)

    def get_sides_color():
        rgb, _, seg, _ = zip(*(cam.render(rgb=True, segmentation=True) for cam in cams))
        is_muscle = np.stack(seg) == next(
            idxc for idxc, key in scene.segmentation_idx_dict.items() if key == muscle.idx
        )
        # The median over the pixels of each side leaves the antialiased edges and the middle column out
        return np.array(
            [
                [
                    np.median(rgb_env[:, cols][is_muscle_env[:, cols]], axis=0)
                    for cols in (slice(0, 70), slice(90, None))
                ]
                for rgb_env, is_muscle_env in zip(rgb, is_muscle)
            ]
        )

    # A single muscle group draws the muscle in the color of its surface
    assert_allclose(get_sides_color(), 255.0 * np.array(MUSCLE_COLOR), atol=5.0)
    # Several groups draw each side in the color of its group in every environment, following the groups at runtime
    for groups_side in ((0, 1), (1, 0)):
        muscle.set_muscle_group(torch.where(is_particle_right, groups_side[1], groups_side[0]))
        assert_allclose(get_sides_color(), np.broadcast_to(groups_rgb[list(groups_side)], (2, 2, 3)), atol=5.0)
