import gc
import sys
import weakref
from importlib.util import find_spec

import numpy as np
import pytest
import torch

import genesis as gs
from genesis.engine.render_context import StaticMeshBatch
from genesis.utils.geom import pos_lookat_up_to_T, trans_quat_to_T, trans_to_T
from genesis.utils.misc import tensor_to_array

from ..conftest import SKIP_NO_LUISA, SKIP_NO_MADRONA
from ..utils.assertions import assert_allclose, assert_equal, assert_pixel_match, rgb_array_to_png_bytes

# LuisaRenderPy is found through the path that genesis appends as it is imported
ENABLE_RAYTRACER = find_spec("LuisaRenderPy") is not None
ENABLE_MADRONA = find_spec("gs_madrona") is not None


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 1])
def test_rasterizer_non_batched(n_envs, show_viewer):
    scene = gs.Scene(
        profiling_options=gs.options.ProfilingOptions(
            show_FPS=False,
        ),
        show_viewer=show_viewer,
    )

    # Finite plane sized and placed to sit fully inside raster_cam0's frustum: the Apple Software Renderer misrasterizes
    # any geometry with vertices outside the view, which would break the exact post-reset frame comparison below.
    scene.add_entity(
        morph=gs.morphs.Plane(
            pos=(-1.75, 0.0, 0.0),
            plane_size=(6.5, 6.0),
        ),
        surface=gs.surfaces.Rough(
            color=(0.4, 0.4, 0.4),
        ),
    )

    sphere = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=0.5,
            pos=(0.0, 0.0, 2.0),
        ),
        surface=gs.surfaces.Smooth(
            color=(1.0, 0.5, 0.5),
        ),
    )

    scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.3, 0.3, 0.3),
            pos=(1.0, 1.0, 1.0),
        ),
        surface=gs.surfaces.Rough(
            color=(0.5, 1.0, 0.5),
        ),
    )

    # Kinematic mesh in addition to the rigid entities above, so the camera-mount path is exercised against both
    # entity kinds via raster_cam_attached_kin below.
    kin_box = scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/sphere.obj",
            scale=0.3,
            pos=(-1.0, 1.0, 1.0),
            fixed=True,
        ),
        material=gs.materials.Kinematic(),
        surface=gs.surfaces.Rough(
            color=(0.5, 0.5, 1.0),
        ),
    )

    scene.add_light(
        gs.lights.DirectionalLight(
            intensity=5.0,
        ),
    )
    raster_cam0 = scene.add_sensor(
        gs.sensors.RasterizerCameraOptions(
            res=(512, 512),
            pos=(6.0, 0.0, 4.0),
            lookat=(0.0, 0.0, 1.0),
            up=(0.0, 0.0, 1.0),
            fov=60.0,
            near=0.1,
            far=100.0,
        )
    )
    # The pose of a static camera given as a transform
    raster_cam_static_offset_T = scene.add_sensor(
        gs.sensors.RasterizerCameraOptions(
            res=(256, 256),
            offset_T=pos_lookat_up_to_T(
                np.array((0.0, 3.0, 2.0)),
                np.array((0.0, 0.0, 1.0)),
                np.array((0.0, 0.0, 1.0)),
            ),
            fov=45.0,
        )
    )
    raster_cam1 = scene.add_sensor(
        gs.sensors.RasterizerCameraOptions(
            res=(256, 256),
            pos=(0.0, 3.0, 2.0),
            lookat=(0.0, 0.0, 1.0),
            up=(0.0, 0.0, 1.0),
            fov=45.0,
            draw_debug=True,
        )
    )
    raster_cam_attached = sphere.add_sensor(
        gs.sensors.RasterizerCameraOptions(
            res=(320, 240),
            pos=(0.0, 0.0, 1.0),  # Relative to link when attached
            lookat=(0.0, 0.0, 0.0),
            up=(0.0, 0.0, 1.0),
            fov=70.0,
        )
    )
    offset_T = np.eye(4)
    offset_T[2, 3] = 1.0
    raster_cam_offset_T = sphere.add_sensor(
        gs.sensors.RasterizerCameraOptions(
            res=(320, 240),
            pos=(0.0, 0.0, 1.0),
            lookat=(0.0, 0.0, 0.0),
            up=(0.0, 0.0, 1.0),
            fov=70.0,
            offset_T=offset_T,
            draw_debug=True,
        )
    )
    # Mount on a kinematic entity to exercise the cross-solver attach path
    raster_cam_attached_kin = kin_box.add_sensor(
        gs.sensors.RasterizerCameraOptions(
            res=(320, 240),
            pos=(0.0, 0.0, 1.0),
            lookat=(0.0, 0.0, 0.0),
            up=(0.0, 0.0, 1.0),
            fov=70.0,
        )
    )

    scene.build(n_envs=n_envs)
    for _ in range(10):
        scene.step()
    data_cam0 = raster_cam0.read()
    data_cam1 = raster_cam1.read()
    data_attached = raster_cam_attached.read()
    data_offset_T = raster_cam_offset_T.read()
    data_attached_kin = raster_cam_attached_kin.read()

    for _cam_name, data in [
        ("cam0", data_cam0),
        ("cam1", data_cam1),
        ("attached", data_attached),
        ("offset_T", data_offset_T),
        ("attached_kin", data_attached_kin),
    ]:
        rgb_np = tensor_to_array(data.rgb)
        mean = np.mean(rgb_np)
        assert 1.0 < mean < 254.0
        variance = np.var(rgb_np)
        assert variance > 1.0
    # A read is a snapshot: writing into it leaves the frames the next read serves intact
    rgb_cam0 = data_cam0.rgb.clone()
    data_cam0.rgb.zero_()
    assert_equal(raster_cam0.read().rgb, rgb_cam0)
    # Note that an integer envs_idx should still keep the env axis.
    if n_envs > 0:
        assert_equal(raster_cam0.read(envs_idx=0).rgb, rgb_cam0[:1])

    def _get_camera_world_T(sensor):
        node = sensor._array.renderer._camera_nodes[sensor.idx]
        pose = sensor._array.context._scene.get_pose(node)
        if pose.ndim == 3:
            pose = pose[0]
        return pose.copy()

    # The plane crosses the border of the view, where the Apple Software Renderer turns the rounding of the pose into
    # visible differences between the images, so the poses that the renderer draws from are compared instead.
    raster_cam_static_offset_T.read()
    assert_allclose(_get_camera_world_T(raster_cam_static_offset_T), _get_camera_world_T(raster_cam1), tol=1e-5)

    # Debug cameras of one array share one StaticMeshBatch, with a translucent view frustum per camera posed where
    # each renders from and rays between its clipping planes matching fov and aspect ratio.
    (cameras_marker,) = (
        marker for marker in scene.sim.render_context.get_markers() if isinstance(marker, StaticMeshBatch)
    )
    view_indices = [
        idx for idx, geom in enumerate(cameras_marker.geometries) if (geom.visual.vertex_colors[:, 3] < 255).all()
    ]
    assert len(view_indices) == 2
    for sensor, fov, aspect_ratio in ((raster_cam1, 45.0, 1.0), (raster_cam_offset_T, 70.0, 320 / 240)):
        camera_T = _get_camera_world_T(sensor)
        view_idx = min(
            view_indices, key=lambda idx: np.linalg.norm(tensor_to_array(cameras_marker.pos[0, idx]) - camera_T[:3, 3])
        )
        assert_allclose(
            trans_quat_to_T(cameras_marker.pos[0, view_idx], cameras_marker.quat[0, view_idx]), camera_T, tol=1e-5
        )
        view = cameras_marker.geometries[view_idx]
        verts = tensor_to_array(view.verts)
        assert (np.isclose(-verts[:, 2], 0.01, rtol=1e-5) | np.isclose(-verts[:, 2], 100.0, rtol=1e-5)).all()
        verts_slope = np.abs(verts[:, :2] / verts[:, 2:]).max(axis=0)
        assert_allclose(verts_slope, np.tan(np.deg2rad(fov / 2)) * np.array((aspect_ratio, 1.0)), tol=1e-5)

    cam_pos_initial = _get_camera_world_T(raster_cam_attached)[:3, 3]
    cam_pos_initial_offset_T = _get_camera_world_T(raster_cam_offset_T)[:3, 3]

    for _ in range(10):  # Test over multiple steps
        scene.step()

    raster_cam_attached.read()
    cam_pos_final = _get_camera_world_T(raster_cam_attached)[:3, 3]
    cam_move_dist = np.linalg.norm(cam_pos_final - cam_pos_initial)
    assert cam_move_dist > 1e-2
    raster_cam_offset_T.read()
    cam_pos_final_offset_T = _get_camera_world_T(raster_cam_offset_T)[:3, 3]
    cam_move_dist_offset_T = np.linalg.norm(cam_pos_final_offset_T - cam_pos_initial_offset_T)
    assert cam_move_dist_offset_T > 1e-2
    assert_allclose(cam_move_dist_offset_T, cam_move_dist, atol=1e-2)

    # A reset restores state, so the cached frame must follow the restored state. Render two visibly-distinct states,
    # each fresh after a reset, then confirm that resetting back to either one reproduces its frame exactly rather than
    # returning the other cached frame. Both resets pass an explicit state because reset with a state argument also
    # overwrites the registered initial state.
    scene.reset()
    default_state = scene.get_state()
    default_frame = raster_cam0.read().rgb.clone()
    # read_sensors() renders every camera of the type; with mixed resolutions, rgb is packed as ([B,] total_pixels, 3)
    bulk_frames = scene.read_sensors()[gs.sensors.types.RasterizerCameraOptions]
    flat_pixels = default_frame.reshape((*default_frame.shape[:-3], -1, 3))
    assert_equal(bulk_frames.rgb[..., : flat_pixels.shape[-2], :], flat_pixels)
    # Moving an entity without stepping invalidates the cached frame through the solver's geometry tracker
    sphere.set_pos(pos=(0.0, 1.0, 2.0))
    shifted_frame = raster_cam0.read().rgb.clone()
    assert (shifted_frame != default_frame).any()
    shifted_state = scene.get_state()

    scene.reset(state=default_state)
    assert_equal(raster_cam0.read().rgb, default_frame)
    scene.reset(state=shifted_state)
    assert_equal(raster_cam0.read().rgb, shifted_frame)

    # set_pos_offset updates both static and attached camera world poses and invalidates cached frames
    raster_cam0.set_pos_offset((2.5, 0.0, 1.0))
    raster_cam_attached.set_pos_offset((0.0, 2.0, 0.0))
    assert_allclose(raster_cam0.get_pos(), (2.5, 0.0, 1.0), tol=1e-5)
    assert_allclose(
        raster_cam_attached.get_pos(), sphere.get_pos() + torch.tensor((0.0, 2.0, 0.0), device=gs.device), tol=1e-5
    )
    offset_frame = raster_cam0.read().rgb.clone()
    assert (offset_frame != shifted_frame).any()

    # Checkpointing a detached camera restores both its pose offset and renderer transform, and invalidating DERIVED
    # re-renders from that restored pose rather than the moved pose.
    checkpoint = scene.__getstate__()
    raster_cam0.set_pos_offset((-2.0, 0.0, 1.0))
    moved_frame = raster_cam0.read().rgb.clone()
    assert (moved_frame != offset_frame).any()
    scene.__setstate__(checkpoint)
    assert_allclose(raster_cam0.get_pos(), (2.5, 0.0, 1.0), tol=1e-5)
    assert_equal(raster_cam0.read().rgb, offset_frame)
    # Force a fresh render from the restored renderer transform to prove the renderer itself was moved back
    raster_cam0._array.forget_frames()
    assert_equal(raster_cam0.read().rgb, offset_frame)


@pytest.mark.required
def test_rasterizer_batched(show_viewer, png_snapshot):
    CAM_RES = (128, 128)

    scene = gs.Scene(show_viewer=show_viewer)
    scene.add_entity(
        gs.morphs.Plane(
            pos=(-2.0, 0.0, 0.0),
            plane_size=(8.0, 3.0),
        ),
    )
    sphere = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=0.3,
        ),
        surface=gs.surfaces.Smooth(
            color=(1.0, 0.5, 0.5),
        ),
    )
    camera = scene.add_sensor(
        gs.sensors.RasterizerCameraOptions(
            res=CAM_RES,
            pos=(4.0, 0.0, 1.5),
            lookat=(0.0, 0.0, 0.5),
            fov=60.0,
            draw_debug=show_viewer,
        )
    )
    scene.build(n_envs=2)

    sphere.set_pos([[0.0, 0.0, 2.0], [1.0, 0.5, 0.3]])
    scene.step()

    data = camera.read()

    assert data.rgb.shape == (2, *CAM_RES, 3)
    assert data.rgb.dtype == torch.uint8
    assert (data.rgb[0] != data.rgb[1]).any(), "Frames should be different"

    # Ground-truth per-env identity (independent of any screen-axis assumption): env 1's sphere sits closer to the
    # camera (x=1 vs x=0), so it must cover strictly more pixels at its own batch index. A reversed batched read would
    # place the larger sphere at index 0 and fail this.
    sphere_px = [int(((data.rgb[i][..., 0].int() - data.rgb[i][..., 1].int()) > 40).sum()) for i in range(scene.n_envs)]
    assert sphere_px[1] > sphere_px[0], f"data.rgb index must match env index; got per-env sphere pixels {sphere_px}"

    for i in range(scene.n_envs):
        assert rgb_array_to_png_bytes(data.rgb[i]) == png_snapshot


@pytest.mark.slow  # ~200s
@pytest.mark.required
def test_rasterizer_attached_batched(show_viewer, png_snapshot, tol):
    scene = gs.Scene(show_viewer=show_viewer)

    # Add a plane
    scene.add_entity(
        gs.morphs.Plane(),
    )

    # Add a sphere
    sphere = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=0.3,
            pos=(0.0, 0.0, 1.0),
        ),
        surface=gs.surfaces.Smooth(
            color=(1.0, 0.5, 0.5),
        ),
    )

    cam_pos = (-0.4, 0.1, 2.0)
    cam_lookat = (-0.6, 0.4, 1.0)
    cam_up = (0.0, 0.0, 1.0)
    camera = sphere.add_sensor(
        gs.sensors.RasterizerCameraOptions(
            res=(64, 64),
            pos=cam_pos,
            lookat=cam_lookat,
            up=cam_up,
            fov=60.0,
            draw_debug=show_viewer,
        )
    )

    scene.build(n_envs=2)

    sphere.set_pos([[0.0, 0.0, 1.0], [0.2, 0.0, 0.5]])
    # 45° around Z for env 0, 30° around X for env 1
    sphere.set_quat([[1.0, 0.0, 0.0, 0.4], [1.0, 0.3, 0.0, 0.0]])
    scene.step()

    data = camera.read()

    assert data.rgb.shape == (2, 64, 64, 3)
    assert data.rgb.dtype == torch.uint8
    try:
        assert (data.rgb[0] != data.rgb[1]).any(), "We should have different frames"
    except AssertionError:
        if sys.platform == "darwin" and scene.visualizer.is_software:
            pytest.xfail("Flaky on MacOS with Apple Software Renderer.")
        raise

    # Verify camera pose matches the analytical formula
    offset_T = pos_lookat_up_to_T(
        np.array(cam_pos, dtype=gs.np_float),
        np.array(cam_lookat, dtype=gs.np_float),
        np.array(cam_up, dtype=gs.np_float),
    )
    sphere_pos = tensor_to_array(sphere.get_pos())
    sphere_quat = tensor_to_array(sphere.get_quat())
    link_T = trans_quat_to_T(sphere_pos, sphere_quat)
    expected_T = link_T @ offset_T

    camera_node = camera._array.renderer._camera_nodes[camera.idx]
    actual_pose = camera._array.context._scene.get_pose(camera_node)
    assert_allclose(actual_pose, expected_T, tol=tol)

    for i in range(scene.n_envs):
        try:
            assert rgb_array_to_png_bytes(data.rgb[i]) == png_snapshot
        except AssertionError:
            if sys.platform == "darwin" and scene.visualizer.is_software:
                pytest.xfail("Flaky on MacOS with Apple Software Renderer. Nothing but the background was rendered.")
            raise


@pytest.mark.required
def test_rasterizer_destroy():
    scene = gs.Scene(show_viewer=False)
    scene.add_entity(
        gs.morphs.Plane(),
    )
    cam1 = scene.add_sensor(
        gs.sensors.RasterizerCameraOptions(
            res=(64, 64),
        )
    )
    cam2 = scene.add_sensor(
        gs.sensors.RasterizerCameraOptions(
            res=(32, 32),
        )
    )
    # Keep solvers alive across destroy to verify their changelogs hold no back-reference to the camera array.
    solvers = list(scene.sim.solvers)

    scene.build()
    cam1.read()
    cam2.read()

    offscreen_renderer_ref = weakref.ref(cam1._array.renderer._renderer)
    array_ref = weakref.ref(cam1._array)
    scene.destroy()
    cam1 = cam2 = None
    gc.collect()

    assert offscreen_renderer_ref() is None
    assert array_ref() is None


@pytest.mark.required
@pytest.mark.parametrize("backend", [gs.cuda])
@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.skipif(not ENABLE_MADRONA, reason=SKIP_NO_MADRONA)
def test_batch_renderer(n_envs, png_snapshot):
    CAM_RES = (128, 256)

    scene = gs.Scene(show_viewer=False)
    scene.add_entity(
        gs.morphs.Plane(),
    )
    sphere = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=0.5,
            pos=(0.0, 0.0, 1.0),
        ),
        surface=gs.surfaces.Default(
            color=(1.0, 0.5, 0.5),
        ),
    )

    scene.add_light(
        gs.lights.SpotLight(
            pos=(2.0, 2.0, 5.0),
            color=(1.0, 0.5, 0.25),
            intensity=1.0,
            outer_angle=45.0,
        )
    )
    camera_common_options = dict(
        res=CAM_RES,
        pos=(-2.0, 0.0, 1.5),
        lookat=(0.0, 0.0, 1.0),
        up=(0.0, 0.0, 1.5),
        fov=70.0,
        use_rasterizer=True,
    )
    camera_1 = scene.add_sensor(
        gs.sensors.BatchRendererCameraOptions(
            **camera_common_options,
        )
    )
    camera_2 = sphere.add_sensor(
        gs.sensors.BatchRendererCameraOptions(
            **camera_common_options,
            offset_T=trans_to_T(np.array([0.0, 0.0, 3.0])),
        )
    )
    # The pose of the first camera given as a transform
    camera_3 = scene.add_sensor(
        gs.sensors.BatchRendererCameraOptions(
            res=CAM_RES,
            fov=70.0,
            use_rasterizer=True,
            offset_T=pos_lookat_up_to_T(
                np.array((-2.0, 0.0, 1.5)),
                np.array((0.0, 0.0, 1.0)),
                np.array((0.0, 0.0, 1.5)),
            ),
        )
    )
    scene.add_sensor(
        gs.sensors.BatchRendererCameraOptions(
            res=CAM_RES,
            fov=70.0,
            model="fisheye",
            use_rasterizer=True,
            draw_debug=True,
        )
    )

    scene.build(n_envs=n_envs)

    scene.step()
    for camera in (camera_1, camera_2):
        data = camera.read()
        if n_envs > 0:
            for i in range(n_envs):
                assert rgb_array_to_png_bytes(data.rgb[i]) == png_snapshot
        else:
            assert rgb_array_to_png_bytes(data.rgb) == png_snapshot
    # The camera poses differ by rounding, allow rgb value difference so not flaky
    assert_allclose(camera_3.read().rgb, camera_1.read().rgb, atol=5.0)

    # The view of a rasterized fisheye is the disk inscribed in its image: its rays reach half its field of view in
    # every direction, between its clipping planes
    (markers,) = scene.sim.render_context.get_markers()
    verts = tensor_to_array(markers.geometries[1].verts)
    assert (np.isclose(-verts[:, 2], 0.01, rtol=1e-5) | np.isclose(-verts[:, 2], 100.0, rtol=1e-5)).all()
    verts_angle = np.arctan2(np.linalg.norm(verts[:, :2], axis=-1), -verts[:, 2])
    assert_allclose(verts_angle.max(), np.deg2rad(70.0 / 2), tol=1e-5)


@pytest.mark.required
@pytest.mark.parametrize("backend", [gs.cuda])
@pytest.mark.skipif(not ENABLE_MADRONA, reason=SKIP_NO_MADRONA)
def test_batch_renderer_destroy():
    scene = gs.Scene(show_viewer=False)
    # FIXME: This test fails without any entities in the scene.
    scene.add_entity(
        gs.morphs.Plane(),
    )
    cam1 = scene.add_sensor(
        gs.sensors.BatchRendererCameraOptions(
            res=(64, 64),
            use_rasterizer=True,
        )
    )
    cam2 = scene.add_sensor(
        gs.sensors.BatchRendererCameraOptions(
            res=(64, 64),
            use_rasterizer=True,
        )
    )

    scene.build()
    cam1.read()
    cam2.read()

    # The renderer and the frames die with the scene, whatever handle survives it
    renderer_ref = weakref.ref(cam1._array.renderer)
    image_ref = weakref.ref(cam1._array.images[0])
    scene.destroy()
    gc.collect()

    assert renderer_ref() is None
    assert image_ref() is None


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 1])
@pytest.mark.skipif(not ENABLE_RAYTRACER, reason=SKIP_NO_LUISA)
def test_raytracer(n_envs, png_snapshot, tol):
    # Relax pixel matching because RayTracer is not deterministic between different hardware (eg RTX6000 vs H100), even
    # without denoiser.
    png_snapshot.extension._blurred_kernel_size = 3

    scene = gs.Scene(
        renderer=gs.renderers.RayTracer(
            env_surface=gs.surfaces.Emission(
                emissive_texture=gs.textures.ColorTexture(
                    color=(0.2, 0.3, 0.5),
                ),
            ),
            env_radius=20.0,
        ),
        show_viewer=False,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    sphere = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=0.5,
            pos=(0.0, 0.0, 1.0),
        ),
        surface=gs.surfaces.Default(
            color=(1.0, 0.5, 0.5),
        ),
    )

    scene.add_mesh_light(
        morph=gs.morphs.Sphere(
            pos=(2.0, 2.0, 5.0),
            radius=0.5,
        ),
        color=(10.0, 10.0, 10.0, 1.0),
        intensity=1.0,
    )
    camera_common_options = dict(
        res=(128, 256),
        pos=(-2.0, 0.0, 1.5),
        lookat=(0.0, 0.0, 1.0),
        up=(0.0, 0.0, 1.5),
        fov=70.0,
        model="pinhole",
        spp=64,
        denoise=False,
    )
    camera_1 = scene.add_sensor(
        gs.sensors.RaytracerCameraOptions(
            **camera_common_options,
        )
    )
    camera_2 = sphere.add_sensor(
        gs.sensors.RaytracerCameraOptions(
            **camera_common_options,
            offset_T=trans_to_T(np.array([0.0, 0.0, 3.0])),
        )
    )
    # Attached without offset_T, the pose given by pos, lookat and up becomes the offset relative to the link
    camera_3 = sphere.add_sensor(
        gs.sensors.RaytracerCameraOptions(
            **camera_common_options,
        )
    )
    scene_camera = scene.add_camera(
        model="pinhole",
        res=camera_common_options["res"],
        fov=camera_common_options["fov"],
        spp=camera_common_options["spp"],
        denoise=False,
        near=0.05,
        far=100.0,
        env_idx=None if n_envs == 0 else 0,
    )

    scene.build(n_envs=n_envs)

    camera_offset_T = pos_lookat_up_to_T(
        np.array(camera_common_options["pos"], dtype=gs.np_float),
        np.array(camera_common_options["lookat"], dtype=gs.np_float),
        np.array(camera_common_options["up"], dtype=gs.np_float),
    )
    scene_camera.attach(sphere.base_link, offset_T=camera_offset_T)

    scene.step()
    for camera in (camera_1, camera_2):
        data = camera.read()
        if n_envs > 0:
            for i in range(n_envs):
                assert rgb_array_to_png_bytes(data.rgb[i]) == png_snapshot
        else:
            assert rgb_array_to_png_bytes(data.rgb) == png_snapshot

    scene_camera.move_to_attach()
    scene_rgb, *_ = scene_camera.render(rgb=True)
    camera_rgb = camera_3.read().rgb
    # CameraSensorArray composes link and offset poses in gs.tc_float while Camera.move_to_attach multiplies 4x4
    # matrices in float64. The two transforms agree to fp32 precision, while Monte Carlo path tracing turns a 1-ULP
    # ray perturbation into a handful of pixel differences.
    camera_pos = camera_3.get_pos()
    camera_quat = camera_3.get_quat()
    camera_T = trans_quat_to_T(
        camera_pos if n_envs == 0 else camera_pos[0], camera_quat if n_envs == 0 else camera_quat[0]
    )
    assert_allclose(camera_T, scene_camera.transform, tol=tol)
    assert_pixel_match(tensor_to_array(camera_rgb if n_envs == 0 else camera_rgb[0]), scene_rgb)


@pytest.mark.required
@pytest.mark.skipif(not ENABLE_RAYTRACER, reason=SKIP_NO_LUISA)
def test_raytracer_thin_lens(show_viewer):
    CAMERA_POS = (1.5, 0.0, 0.6)
    CAMERA_LOOKAT = (0.0, 0.0, 0.1)

    scene = gs.Scene(
        renderer=gs.renderers.RayTracer(),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=CAMERA_POS,
            camera_lookat=CAMERA_LOOKAT,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, 0.0, 0.1),
        ),
        surface=gs.surfaces.Default(
            color=(1.0, 0.5, 0.2),
        ),
    )
    scene.add_mesh_light(
        morph=gs.morphs.Sphere(
            pos=(2.0, 2.0, 5.0),
            radius=0.5,
        ),
        color=(10.0, 10.0, 10.0, 1.0),
        intensity=1.0,
    )
    sensors = []
    for model, aperture, focal_len in (("pinhole", None, None), ("thinlens", 2.0, 0.05), ("thinlens", 2.0, 0.3)):
        sensor = scene.add_sensor(
            gs.sensors.RaytracerCameraOptions(
                res=(320, 240),
                pos=CAMERA_POS,
                lookat=CAMERA_LOOKAT,
                fov=40.0,
                model=model,
                spp=64,
                denoise=False,
                aperture=aperture,
                focal_len=focal_len,
                focus_dist=np.linalg.norm(np.subtract(CAMERA_LOOKAT, CAMERA_POS)),
            )
        )
        sensors.append(sensor)
    camera = scene.add_camera(
        res=(320, 240),
        pos=CAMERA_POS,
        lookat=CAMERA_LOOKAT,
        fov=40.0,
        spp=64,
        denoise=False,
        lens=gs.options.ThinLens(
            aperture=2.0,
            focal_len=0.3,
        ),
    )
    scene.build()

    scene.step()
    images = [tensor_to_array(sensor.read().rgb) for sensor in sensors]
    images.append(camera.render(rgb=True)[0])
    boxes_extent, floor_sharpnesses = [], []
    for rgb in images:
        rgb = rgb.astype(np.float32)
        ys, xs = np.nonzero(rgb[..., 0] - rgb[..., 2] > 60.0)
        boxes_extent.append((xs.min(), xs.max(), ys.min(), ys.max()))
        # The edges of the far floor, on the image averaged over blocks of pixels against the noise of the sampling
        floor_luminance = rgb[24:72, :, :].mean(axis=-1).reshape((12, 4, 80, 4)).mean(axis=(1, 3))
        floor_sharpnesses.append(np.hypot(*np.gradient(floor_luminance)).mean())

    # The field of view frames the scene whatever the lens, as a short focal length shows the box around the focus
    # distance sharp
    assert_allclose(boxes_extent[1], boxes_extent[0], atol=1.0)
    # A longer focal length at the same f-number is a wider lens, which blurs more the floor behind the box
    assert floor_sharpnesses[2] < 0.85 * floor_sharpnesses[1]
    # The lens of a camera of the scene renders as that of a camera sensor
    assert_allclose(boxes_extent[3], boxes_extent[2], atol=1.0)
    assert_allclose(floor_sharpnesses[3], floor_sharpnesses[2], rtol=0.02)


@pytest.mark.required
@pytest.mark.skipif(not ENABLE_RAYTRACER, reason=SKIP_NO_LUISA)
def test_raytracer_destroy():
    scene = gs.Scene(
        renderer=gs.renderers.RayTracer(
            env_surface=gs.surfaces.Emission(
                emissive_texture=gs.textures.ColorTexture(color=(0.2, 0.3, 0.5)),
            ),
            env_radius=20.0,
        ),
        show_viewer=False,
    )

    cam1 = scene.add_sensor(
        gs.sensors.RaytracerCameraOptions(
            res=(64, 64),
        )
    )
    cam2 = scene.add_sensor(
        gs.sensors.RaytracerCameraOptions(
            res=(64, 64),
        )
    )

    scene.build()
    cam1.read()
    cam2.read()

    # The frames die with the scene, whatever handle survives it
    image_ref = weakref.ref(cam1._array.images[0])
    scene.destroy()
    gc.collect()

    assert image_ref() is None


@pytest.mark.required
def test_lookat_entity(show_viewer, png_snapshot):
    scene = gs.Scene(show_viewer=show_viewer)

    # Colored spheres at distinct locations so each camera sees different content
    attach_sphere = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=0.5,
            pos=(0.0, 0.0, 0.5),
        ),
        surface=gs.surfaces.Smooth(
            color=(1.0, 0.2, 0.2),
        ),
    )
    for pos, color in (
        ((2.0, 0.0, 0.5), (0.2, 1.0, 0.2)),
        ((0.0, 1.5, 0.5), (0.3, 0.3, 1.0)),
        ((0.0, -1.5, 0.5), (1.0, 1.0, 0.0)),
    ):
        scene.add_entity(
            morph=gs.morphs.Sphere(
                radius=0.5,
                pos=pos,
            ),
            surface=gs.surfaces.Smooth(
                color=color,
            ),
        )

    cameras = []
    for anchor, camera_options in (
        # Attached cameras: same offset position, different lookat targets
        (attach_sphere, dict(pos=(0.0, 0.0, 1.5), lookat=(0.0, 1.5, 0.5), fov=70.0)),
        (attach_sphere, dict(pos=(0.0, 0.0, 1.5), lookat=(0.0, -1.5, 0.5), fov=70.0)),
        # Detached cameras: same position, different lookat targets
        (None, dict(pos=(0.0, 0.0, 2.5), lookat=(0.0, 0.0, 0.5), fov=60.0)),
        (None, dict(pos=(0.0, 0.0, 2.5), lookat=(2.0, 0.0, 0.5), fov=60.0)),
    ):
        camera = scene.add_sensor(
            anchor,
            gs.sensors.RasterizerCameraOptions(
                res=(64, 64),
                up=(0.0, 0.0, 1.0),
                **camera_options,
            ),
        )
        cameras.append(camera)

    scene.build()

    # Snapshot check for every camera
    for camera in cameras:
        assert rgb_array_to_png_bytes(camera.read().rgb) == png_snapshot


@pytest.mark.required
def test_destroy_unbuilt_scene_with_camera():
    scene = gs.Scene(show_viewer=False)
    scene.add_entity(
        gs.morphs.Plane(),
    )
    scene.add_sensor(
        gs.sensors.RasterizerCameraOptions(
            res=(64, 64),
        )
    )

    scene.destroy()


@pytest.mark.required
def test_destroy_idempotent_with_camera():
    scene = gs.Scene(show_viewer=False)
    camera = scene.add_sensor(
        gs.sensors.RasterizerCameraOptions(
            res=(64, 64),
        )
    )

    scene.build()
    camera.read()

    scene.destroy()
    scene.destroy()
