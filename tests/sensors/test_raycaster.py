import textwrap
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.render_context import Points
from genesis.utils.misc import tensor_to_array
from genesis.vis.viewer_plugins.raycast import Raycaster

from ..utils.assertions import assert_allclose, assert_equal


# A raycast consumer refreshes the solver's forward kinematics before casting; under MuJoCo compatibility the
# solver relies on redoing that itself, geoms included, so the arm below pins that a raycaster leaves the physics
# alone - obstacle_1 falls onto the ground plane and the grid rays must still find its top face where it rests.
@pytest.mark.parametrize(
    "n_envs, enable_mujoco_compatibility", [(0, False), pytest.param(2, True, marks=pytest.mark.required)]
)
def test_hits(show_viewer, n_envs, enable_mujoco_compatibility, tol):
    NUM_RAYS_XY = (3, 5)
    SPHERE_POS = (2.5, 0.5, 1.0)
    BOX_SIZE = 0.05
    RAYCAST_BOX_SIZE = 0.1
    RAYCAST_GRID_SIZE_X = 1.0
    RAYCAST_HEIGHT = 1.0
    GRAZE_FACE_Z = 1.0
    GRAZE_RANGE = 1.0

    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            enable_mujoco_compatibility=enable_mujoco_compatibility,
        ),
        vis_options=gs.options.VisOptions(
            split_envs=False,
            rendered_envs_idx=(0,),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(-3.0, RAYCAST_GRID_SIZE_X * (NUM_RAYS_XY[1] / NUM_RAYS_XY[0]), 2 * RAYCAST_HEIGHT),
            camera_lookat=(1.5, RAYCAST_GRID_SIZE_X * (NUM_RAYS_XY[1] / NUM_RAYS_XY[0]), RAYCAST_HEIGHT),
        ),
        profiling_options=gs.options.ProfilingOptions(
            show_FPS=False,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())

    spherical_sensor = scene.add_entity(
        gs.morphs.Sphere(
            radius=RAYCAST_HEIGHT,
            pos=SPHERE_POS,
            fixed=True,
        ),
    )
    spherical_raycaster = spherical_sensor.add_sensor(
        gs.sensors.Raycaster(
            pattern=gs.sensors.raycaster.SphericalPattern(
                n_points=NUM_RAYS_XY,
            ),
            return_world_frame=False,
            draw_debug=show_viewer,
            debug_ray_start_color=(0.0, 0.0, 0.0, 0.0),
            debug_ray_hit_color=(1.0, 0.0, 0.0, 1.0),
        )
    )

    grid_sensor = scene.add_entity(
        gs.morphs.Box(
            size=(RAYCAST_BOX_SIZE, RAYCAST_BOX_SIZE, RAYCAST_BOX_SIZE),
            pos=(0.0, 0.0, RAYCAST_HEIGHT + 0.5 * RAYCAST_BOX_SIZE),
            collision=False,
            fixed=False,
        ),
    )
    grid_res = RAYCAST_GRID_SIZE_X / (NUM_RAYS_XY[0] - 1)
    grid_size_y = grid_res * (NUM_RAYS_XY[1] - 1)
    grid_raycaster = grid_sensor.add_sensor(
        gs.sensors.Raycaster(
            pattern=gs.sensors.raycaster.GridPattern(
                resolution=grid_res,
                size=(RAYCAST_GRID_SIZE_X, grid_size_y),
                direction=(0.0, 0.0, -1.0),  # pointing downwards to ground
            ),
            pos_offset=(0.0, 0.0, -0.5 * RAYCAST_BOX_SIZE),
            return_world_frame=True,
            draw_debug=show_viewer,
            debug_ray_start_color=(0.0, 0.0, 0.0, 0.0),
            debug_ray_hit_color=(0.0, 1.0, 0.0, 1.0),
        )
    )
    depth_camera = spherical_sensor.add_sensor(
        gs.sensors.DepthCamera(
            pattern=gs.sensors.raycaster.DepthCameraPattern(
                res=NUM_RAYS_XY[::-1],
            ),
            draw_debug=show_viewer,
            debug_ray_start_color=(0.0, 0.0, 0.0, 0.0),
            debug_ray_hit_color=(0.0, 0.0, 1.0, 1.0),
        ),
    )
    depth_camera_depth_only = spherical_sensor.add_sensor(
        gs.sensors.DepthCamera(
            pattern=gs.sensors.raycaster.DepthCameraPattern(
                res=NUM_RAYS_XY[::-1],
            ),
            return_points=False,
        ),
    )

    # A ray grazing a face from just below must still find it. The face sits on a power of two, so a mount one float
    # under it starts within half an eps, and the ray rises through the face only ten hit-distances later.
    scene.add_entity(
        gs.morphs.Box(
            size=(BOX_SIZE, BOX_SIZE, GRAZE_FACE_Z),
            pos=(0.0, -RAYCAST_GRID_SIZE_X, 0.5 * GRAZE_FACE_Z),
            fixed=True,
        ),
    )
    graze_origin_z = np.nextafter(gs.np_float(GRAZE_FACE_Z), gs.np_float(0.0))
    graze_sensor = scene.add_entity(
        gs.morphs.Box(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            pos=(-(GRAZE_RANGE + 0.5 * BOX_SIZE), -RAYCAST_GRID_SIZE_X, graze_origin_z),
            collision=False,
            fixed=True,
        ),
    )
    graze_raycaster = graze_sensor.add_sensor(
        gs.sensors.Raycaster(
            pattern=gs.sensors.raycaster.GridPattern(
                resolution=1.0,
                size=(0.0, 0.0),
                direction=(1.0, 0.0, 0.1 * (GRAZE_FACE_Z - graze_origin_z) / GRAZE_RANGE),
            ),
            max_range=2.0 * GRAZE_RANGE,
            no_hit_value=-1.0,
        )
    )

    obstacle_1 = scene.add_entity(
        spec=gs.entities.Rigid(
            morph=gs.morphs.Box(
                size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
                pos=(grid_res, grid_res, 0.5 * BOX_SIZE),
            ),
            use_visual_raycasting=True,
        ),
    )
    obstacle_2 = scene.add_entity(
        gs.morphs.Box(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            pos=(RAYCAST_GRID_SIZE_X, grid_size_y, RAYCAST_HEIGHT + RAYCAST_BOX_SIZE + BOX_SIZE),
            fixed=True,
        ),
    )

    # Build the simulation and do one step
    scene.build(n_envs=n_envs)
    batch_shape = (n_envs,) if n_envs > 0 else ()

    # Validate grid raycast
    for obstacle_pos, sensor_pos, hit_ij in (
        (None, None, (-1, -2)),
        ((grid_res, grid_res, BOX_SIZE), None, (-1, -2)),
        (None, (*(grid_res * (e - 2) for e in NUM_RAYS_XY), RAYCAST_HEIGHT + 0.5 * RAYCAST_BOX_SIZE), (1, 0)),
    ):
        # Update obstacle and/or sensor position if necessary
        if obstacle_pos is not None:
            obstacle_1.set_pos(np.tile(obstacle_pos, (*batch_shape, 1)))
        obstacle_pos = obstacle_1.get_pos()
        if sensor_pos is not None:
            grid_sensor.set_pos(np.tile(sensor_pos, (*batch_shape, 1)))
        scene.sim._sensor_manager.step()
        if show_viewer:
            scene.visualizer.update(force=True)

        # Fetch updated sensor data
        grid_hits = grid_raycaster.read().points
        grid_distances = grid_raycaster.read().distances
        assert grid_distances.shape == (*batch_shape, *NUM_RAYS_XY)

        # Check hits
        grid_sensor_origin = grid_sensor.get_pos()
        x_rel = torch.linspace(-0.5, 0.5, NUM_RAYS_XY[0], dtype=gs.tc_float, device=gs.device)
        y_rel = torch.linspace(-0.5, 0.5, NUM_RAYS_XY[1], dtype=gs.tc_float, device=gs.device)
        x = x_rel * RAYCAST_GRID_SIZE_X + grid_sensor_origin[..., [0]]
        y = y_rel * grid_size_y + grid_sensor_origin[..., [1]]
        # xg, yg = torch.meshgrid(x, y, indexing="ij")
        xg = x.unsqueeze(-1).expand((*batch_shape, -1, NUM_RAYS_XY[1]))
        yg = y.unsqueeze(-2).expand((*batch_shape, NUM_RAYS_XY[0], -1))
        zg = torch.zeros((*batch_shape, *NUM_RAYS_XY), dtype=gs.tc_float, device=gs.device)
        zg[(..., *hit_ij)] = obstacle_pos[..., 2] + 0.5 * BOX_SIZE
        grid_hits_ref = torch.stack([xg, yg, zg], dim=-1)
        assert_allclose(grid_hits, grid_hits_ref, tol=gs.EPS)

        # Check distances
        grid_distances_ref = torch.full(
            (*batch_shape, *NUM_RAYS_XY), RAYCAST_HEIGHT, dtype=gs.tc_float, device=gs.device
        )
        grid_distances_ref[(..., *hit_ij)] = RAYCAST_HEIGHT - obstacle_pos[..., 2] - 0.5 * BOX_SIZE
        assert_allclose(grid_distances, grid_distances_ref, tol=gs.EPS)

    assert_allclose(graze_raycaster.read().distances, GRAZE_RANGE, tol=gs.EPS)

    # Validate spherical raycast
    spherical_distances = spherical_raycaster.read().distances
    assert spherical_distances.shape == (*batch_shape, *NUM_RAYS_XY)
    # Note that the tolerance must be large because the sphere geometry is discretized
    assert_allclose(spherical_distances, RAYCAST_HEIGHT, tol=5e-3)
    # The horizontal scan lines of a full rotation are evenly spaced, the gap between the last and the first included
    spherical_azimuths = torch.deg2rad(torch.linspace(-180.0, 180.0, NUM_RAYS_XY[0] + 1, dtype=gs.tc_float)[:-1])
    spherical_dirs_xy = torch.nn.functional.normalize(spherical_raycaster.read().points[..., :2], dim=-1)
    assert_allclose(spherical_dirs_xy[..., 0], spherical_azimuths.cos()[:, None], tol=tol)
    assert_allclose(spherical_dirs_xy[..., 1], spherical_azimuths.sin()[:, None], tol=tol)
    # Same for a full rotation on either axis, vertical included
    full_rotation_angles = gs.sensors.raycaster.SphericalPattern(fov=(360.0, 360.0), n_points=NUM_RAYS_XY).angles
    for angles, n_points in zip(full_rotation_angles, NUM_RAYS_XY):
        angles_ref = torch.deg2rad(torch.linspace(-180.0, 180.0, n_points + 1, dtype=gs.tc_float)[:-1])
        assert_allclose(angles, angles_ref, tol=tol)

    # Check that we can read image from depth camera
    assert_equal(depth_camera.read_image().shape, batch_shape + NUM_RAYS_XY)
    # Note that the tolerance must be large because the sphere geometry is discretized
    assert_allclose(depth_camera.read_image(), RAYCAST_HEIGHT, tol=5e-3)

    # Check the distances-only depth camera: distances bit-identical to its points-enabled twin
    assert_equal(depth_camera_depth_only.read().distances, depth_camera.read().distances)
    # The points-enabled twin keeps consistent points while packed next to a smaller distances-only cache block
    assert_allclose(depth_camera.read().points.norm(dim=-1), depth_camera.read().distances, tol=gs.EPS)

    # Imperfections must land on the sensor they are set on, whatever the per-sensor cache sizes
    depth_camera_depth_only.set_bias(0.05)
    scene.sim._sensor_manager.step()
    assert_allclose(
        depth_camera_depth_only.read().distances,
        depth_camera_depth_only.read_ground_truth().distances + 0.05,
        tol=gs.EPS,
    )
    assert_equal(depth_camera.read().points, depth_camera.read_ground_truth().points)
    assert_equal(depth_camera.read().distances, depth_camera.read_ground_truth().distances)

    # Simulate for a while and check again that the ray is casted properly
    offset = torch.from_numpy(np.random.rand(*batch_shape, 3)).to(dtype=gs.tc_float, device=gs.device)
    for entity in (grid_sensor, obstacle_1, obstacle_2):
        pos = entity.get_pos() + offset
        if entity is obstacle_2:
            pos[..., 2] = BOX_SIZE / 2
        entity.set_pos(pos)
    grid_sensor_pos = grid_sensor.get_pos()
    for _ in range(60):
        scene.step()
    grid_sensor.set_pos(grid_sensor_pos)
    scene.sim._sensor_manager.step()
    if show_viewer:
        scene.visualizer.update(force=True)

    grid_distances = grid_raycaster.read().distances
    grid_distances_ref = torch.full((*batch_shape, *NUM_RAYS_XY), RAYCAST_HEIGHT, dtype=gs.tc_float, device=gs.device)
    grid_distances_ref[(..., -1, -2)] = RAYCAST_HEIGHT - BOX_SIZE
    grid_distances_ref[(..., *hit_ij)] = RAYCAST_HEIGHT - BOX_SIZE
    grid_distances_ref += offset[..., 2].reshape((*(-1 for e in batch_shape), 1, 1))
    assert_allclose(grid_distances, grid_distances_ref, tol=1e-3)


@pytest.fixture
def boxes_tower():
    mjcf = ET.Element("mujoco")
    worldbody = ET.SubElement(mjcf, "worldbody")
    lower = ET.SubElement(worldbody, "body", name="lower", pos="0 0 0.5")
    ET.SubElement(lower, "geom", type="box", size="0.1 0.1 0.1")
    upper = ET.SubElement(lower, "body", name="upper", pos="0 0 0.5")
    ET.SubElement(upper, "joint", type="hinge", axis="0 0 1")
    ET.SubElement(upper, "geom", type="box", size="0.1 0.1 0.1")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.mark.required("sparse")
@pytest.mark.parametrize("n_envs", [2, 0])
@pytest.mark.parametrize("kin_raycastable", [True, False])
def test_visual(boxes_tower, tmp_path, show_viewer, n_envs, kin_raycastable, tol):
    # Two depth cameras, one per entity:
    #   - cam_kin -> KinematicEntity sphere. When use_visual_raycasting=True the depth camera reads the entity's
    #     visual mesh (including the vertices set_vverts writes, which survive step() until set_vverts shows the mesh
    #     of the asset again). When False the kinematic entity is completely ignored by the raycaster.
    #   - cam_rigid -> RigidEntity whose visual mesh (sphere radius 0.2) is intentionally different from its collision
    #     mesh (capsule radius 0.05). With use_visual_raycasting=True the depth must match the visual sphere.
    urdf_path = tmp_path / "vis_diff.urdf"
    urdf_path.write_text(
        textwrap.dedent(
            """
            <robot name="vis_diff">
                <link name="root">
                    <visual>
                        <origin rpy="0 0 0" xyz="0 0 0"/>
                        <geometry>
                            <sphere radius="0.2"/>
                        </geometry>
                    </visual>
                    <collision>
                        <origin rpy="0 0 0" xyz="0 0 0"/>
                        <geometry>
                            <capsule radius="0.05" length="0.05"/>
                        </geometry>
                    </collision>
                </link>
            </robot>
            """
        )
    )

    scene = gs.Scene(
        profiling_options=gs.options.ProfilingOptions(
            show_FPS=False,
        ),
        show_viewer=show_viewer,
    )
    plane = scene.add_entity(gs.morphs.Plane())
    kin_sphere = scene.add_entity(
        spec=gs.entities.Kinematic(
            morph=gs.morphs.Mesh(
                file="meshes/sphere.obj",
                scale=0.2,
                pos=(0.0, 0.0, 0.5),
                fixed=True,
            ),
            dynamic_vertices=gs.surfaces.DynamicVertices(
                is_batched=True,
            ),
            use_visual_raycasting=kin_raycastable,
        ),
    )
    scene.add_entity(
        spec=gs.entities.Rigid(
            morph=gs.morphs.URDF(
                file=str(urdf_path),
                pos=(0.0, 0.0, 1.5),
                fixed=True,
            ),
            name="vis_diff",
            use_visual_raycasting=True,
        ),
    )
    # The dynamic vertices place the visual mesh in the world, where the excluded links are filtered per face
    scene.add_entity(
        spec=gs.entities.Rigid(
            morph=gs.morphs.Box(
                size=(0.2, 0.2, 0.2),
                pos=(3.0, 0.0, 1.0),
                fixed=True,
            ),
            name="dynamic_box",
            dynamic_vertices=gs.surfaces.DynamicVertices(),
            use_visual_raycasting=True,
        ),
    )
    scene.add_entity(
        morph=gs.morphs.MJCF(
            file=boxes_tower,
            pos=(-3.0, 0.0, 0.0),
        ),
        name="tower",
    )
    cam_kin = plane.add_sensor(
        gs.sensors.DepthCamera(
            pattern=gs.sensors.DepthCameraPattern(
                res=(40, 30),
                fov_horizontal=30.0,
            ),
            pos_offset=(-1.0, 0.0, 0.5),
            euler_offset=(0.0, 0.0, 0.0),
            max_range=5.0,
            return_world_frame=True,
        ),
    )
    cam_rigid = plane.add_sensor(
        gs.sensors.DepthCamera(
            pattern=gs.sensors.DepthCameraPattern(
                res=(40, 30),
                fov_horizontal=30.0,
            ),
            pos_offset=(-1.0, 0.0, 1.5),
            euler_offset=(0.0, 0.0, 0.0),
            max_range=5.0,
            return_world_frame=True,
        ),
    )
    # Two downward rays on the vertical axis of both spheres. Excluding the rigid entity hides both its collision
    # capsule and its visual sphere. Excluding the plane, the mount of the second ray, hides the plane alone, although
    # the kinematic sphere has the same link index in the kinematic solver.
    pattern = gs.sensors.raycaster.GridPattern(
        size=(0.0, 0.0),
        direction=(0.0, 0.0, -1.0),
    )
    static_excl_ray = scene.add_sensor(
        gs.sensors.Raycaster(
            pattern=pattern,
            pos_offset=(0.0, 0.0, 2.5),
            max_range=5.0,
            exclude_link_idx=gs.indices.Entity.named("vis_diff"),
        ),
    )
    mount_excl_ray = plane.add_sensor(
        gs.sensors.Raycaster(
            pattern=pattern,
            pos_offset=(0.0, 0.0, 1.0),
            max_range=5.0,
            exclude_link_idx=gs.indices.Link.all(),
        ),
    )
    dynamic_box_rays = [
        scene.add_sensor(
            gs.sensors.Raycaster(
                pattern=pattern,
                pos_offset=(3.0, 0.0, 2.0),
                exclude_link_idx=exclude_link_idx,
            ),
        )
        for exclude_link_idx in ((), gs.indices.Entity.named("dynamic_box"))
    ]
    # Carried by a kinematic entity, above the tower whose upper link alone is excluded
    tower_ray = kin_sphere.add_sensor(
        gs.sensors.Raycaster(
            pattern=pattern,
            pos_offset=(-3.0, 0.0, 1.5),
            exclude_link_idx=gs.indices.Entity.named("tower").select(gs.indices.Link.named("upper")),
        ),
    )
    if n_envs > 0:
        scene.build(n_envs=n_envs)
    else:
        scene.build()
    scene.step()

    # Each camera at x=-1 along its own z-row looks along +x. The center pixel hits the closest point of its target
    # sphere at x=-0.2 -> depth 0.8. For cam_rigid this comes from the visual mesh (not the collision capsule). When
    # the kinematic entity opts out of raycasting, cam_kin sees nothing and returns the no_hit_value (max_range=5.0).
    NO_HIT = 5.0  # max_range
    kin_at_origin = 0.8 if kin_raycastable else NO_HIT
    kin_scaled = 0.6 if kin_raycastable else NO_HIT
    assert_allclose(cam_kin.read_image()[..., 15, 20], kin_at_origin, tol=1e-2)
    assert_allclose(cam_rigid.read_image()[..., 15, 20], 0.8, tol=1e-2)
    assert_allclose(dynamic_box_rays[0].read().distances, 0.9, tol=tol)
    assert_allclose(dynamic_box_rays[1].read().distances, 2.0, tol=tol)
    assert_allclose(tower_ray.read().distances, 1.4, tol=tol)
    assert_allclose(static_excl_ray.read().distances, 1.8 if kin_raycastable else 2.5, tol=tol)
    assert_allclose(mount_excl_ray.read().distances, 0.3 if kin_raycastable else NO_HIT, tol=tol)

    # Scale the kinematic sphere by 2x around its center via per-vertex set_vverts, in the frame of its visual geom. The
    # new radius is 0.4, so the closest point becomes x=-0.4 and the depth at the center pixel drops to 0.6. Scaling
    # perturbs each vvert by a different amount, so only the correct vvert-to-state mapping yields 0.6, while cam_rigid
    # stays put.
    vverts_local = tensor_to_array(kin_sphere.get_vverts()) - np.array([0.0, 0.0, 0.5])
    kin_sphere.set_vverts(vverts_local * 2.0)
    scene.step()
    assert_allclose(cam_kin.read_image()[..., 15, 20], kin_scaled, tol=1e-2)
    assert_allclose(cam_rigid.read_image()[..., 15, 20], 0.8, tol=1e-2)
    assert_allclose(static_excl_ray.read().distances, 1.6 if kin_raycastable else 2.5, tol=tol)
    assert_allclose(mount_excl_ray.read().distances, 0.1 if kin_raycastable else NO_HIT, tol=tol)

    # Push the kinematic sphere far away. cam_kin should report no_hit_value at the center pixel; cam_rigid still sees
    # the rigid visual sphere.
    kin_sphere.set_vverts(np.full(vverts_local.shape, 100.0))
    scene.step()
    assert_allclose(cam_kin.read_image()[..., 15, 20], NO_HIT, tol=gs.EPS)
    assert_allclose(cam_rigid.read_image()[..., 15, 20], 0.8, tol=1e-2)
    assert_allclose(static_excl_ray.read().distances, 2.5, tol=tol)
    assert_allclose(mount_excl_ray.read().distances, NO_HIT, tol=gs.EPS)

    # Showing the mesh of the asset again returns the original hit distance on cam_kin; cam_rigid stays put.
    kin_sphere.set_vverts(None)
    scene.step()
    assert_allclose(cam_kin.read_image()[..., 15, 20], kin_at_origin, tol=1e-2)
    assert_allclose(cam_rigid.read_image()[..., 15, 20], 0.8, tol=1e-2)
    assert_allclose(static_excl_ray.read().distances, 1.8 if kin_raycastable else 2.5, tol=tol)
    assert_allclose(mount_excl_ray.read().distances, 0.3 if kin_raycastable else NO_HIT, tol=tol)


@pytest.mark.required
def test_lidar_bvh_parallel_env(show_viewer, tol):
    SHARED_OBSTACLE_1_X = 1.2
    SHARED_OBSTACLE_2_X = 1.3
    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            rendered_envs_idx=(1,),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1, -5, 3),
            camera_lookat=(1, 0.5, 0),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())

    sensor_mount = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.5),
            fixed=True,
            collision=False,
        )
    )
    obstacle_1 = scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(1.0, 0.0, 0.5),
            fixed=True,
        ),
    )
    obstacle_2 = scene.add_entity(
        gs.morphs.Box(
            size=(0.05, 0.4, 0.4),
            pos=(1.0, 0.0, 0.5),
            fixed=True,
        ),
    )

    lidar = sensor_mount.add_sensor(
        gs.sensors.Lidar(
            pattern=gs.options.sensors.SphericalPattern(
                n_points=(1, 1),
                fov=(0.0, 0.0),
            ),
            max_range=5.0,
            draw_debug=show_viewer,
            debug_ray_start_color=(0.0, 0.0, 0.0, 0.0),
            debug_ray_hit_color=(1.0, 0.0, 0.0, 1.0),
        )
    )

    scene.build(n_envs=2)

    sensor_positions = np.array([[0.0, 0.0, 0.5], [0.0, 1.0, 0.5]], dtype=gs.np_float)
    obstacle_1_positions = np.array([[1.1, 0.0, 0.5], [2.5, 1.0, 0.5]], dtype=gs.np_float)
    obstacle_2_positions = np.array([[1.4, 0.0, 0.5], [2.2, 1.0, 0.5]], dtype=gs.np_float)
    sensor_mount.set_pos(sensor_positions)
    obstacle_1.set_pos(obstacle_1_positions)
    obstacle_2.set_pos(obstacle_2_positions)

    scene.step()

    distances = lidar.read().distances
    assert distances.shape == (2, 1, 1)
    lidar_distances = distances[:, 0, 0]

    front_positions = np.minimum(obstacle_1_positions[:, 0] - 0.1, obstacle_2_positions[:, 0] - 0.025)
    expected_distances = front_positions - sensor_positions[:, 0]
    assert_allclose(lidar_distances, expected_distances, tol=tol)

    # Make the obstacle geometry identical across envs (sensors still differ in x): the set_pos calls must reach the
    # cast, otherwise it keeps casting against the stale poses.
    shared_sensor_positions = np.array([[0.0, 0.0, 0.5], [0.5, 0.0, 0.5]], dtype=gs.np_float)
    sensor_mount.set_pos(shared_sensor_positions)
    obstacle_1.set_pos((SHARED_OBSTACLE_1_X, 0.0, 0.5))
    obstacle_2.set_pos((SHARED_OBSTACLE_2_X, 0.0, 0.5))

    scene.step()

    shared_distances = lidar.read().distances[:, 0, 0]
    shared_expected = min(SHARED_OBSTACLE_1_X - 0.1, SHARED_OBSTACLE_2_X - 0.025) - shared_sensor_positions[:, 0]
    assert_allclose(shared_distances, shared_expected, tol=tol)


@pytest.mark.parametrize("n_envs", [0, pytest.param(4, marks=pytest.mark.required)])
def test_cast_per_env_geoms(show_viewer, n_envs):
    scene = gs.Scene(show_viewer=show_viewer)
    scene.add_entity(gs.morphs.Plane())
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.4, 0.4, 0.4),
            pos=(1.0, 0.0, 0.5),
            fixed=True,
        )
    )
    sensor_mount = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.5),
            fixed=True,
            collision=False,
        )
    )
    visual_box = scene.add_entity(
        spec=gs.entities.Kinematic(
            morph=gs.morphs.Box(
                size=(0.4, 0.4, 0.4),
                pos=(6.0, 0.0, 0.5),
                fixed=True,
                collision=False,
            ),
            material=gs.materials.Kinematic(),
            use_visual_raycasting=True,
        ),
    )
    movable_box = scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(3.0, 2.0, 0.5),
        )
    )
    lidar = sensor_mount.add_sensor(
        gs.sensors.Lidar(
            pattern=gs.options.sensors.SphericalPattern(n_points=(1, 1), fov=(0.0, 0.0)),
            max_range=8.0,
        )
    )
    scene.build(n_envs=n_envs)
    scene.step()

    assert_allclose(lidar.read().distances[..., 0, 0], 0.8, tol=5e-3)

    if n_envs > 0:
        # A per-env set_pos on the fixed box diverges the envs, each env reading its own moved box. The env order is
        # deliberately non-monotonic in x, so any confusion between environments shifts the distances.
        box.set_pos(np.array([[1.0, 0.0, 0.5], [4.0, 0.0, 0.5], [3.0, 0.0, 0.5], [2.0, 0.0, 0.5]], dtype=gs.np_float))
        scene.step()
        assert_allclose(lidar.read().distances[:, 0, 0], (0.8, 3.8, 2.8, 1.8), tol=5e-3)

        # A per-env set_pos on the visual box, with interleaved env membership: the merge picks the visual hit where
        # it is the closest.
        visual_box.set_pos(
            np.array([[6.0, 0.0, 0.5], [6.0, 0.0, 0.5], [1.5, 0.0, 0.5], [6.0, 0.0, 0.5]], dtype=gs.np_float)
        )
        scene.step()
        assert_allclose(lidar.read().distances[:, 0, 0], (0.8, 3.8, 1.3, 1.8), tol=5e-3)

        # Diverge the movable box per env (off the ray corridor), then restore the fixed box to identical poses
        movable_box.set_pos(
            np.array([[3.0, 2.0, 0.5], [4.0, 2.0, 0.5], [5.0, 2.0, 0.5], [6.0, 2.0, 0.5]], dtype=gs.np_float)
        )
        box.set_pos((1.0, 0.0, 0.5))
        scene.step()
        assert_allclose(lidar.read().distances[:, 0, 0], 0.8, tol=5e-3)

        # A reset restores the built geometry
        scene.reset()
        scene.step()
        assert_allclose(lidar.read().distances[:, 0, 0], 0.8, tol=5e-3)


@pytest.mark.required
def test_lidar_cache_offset_parallel_env(show_viewer, tol):
    scene = gs.Scene(show_viewer=show_viewer)

    scene.add_entity(
        gs.morphs.Plane(),
    )
    cube = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 1.0),
            pos=(0.0, 0.0, 0.5),
        ),
    )

    sensors = [
        cube.add_sensor(
            gs.sensors.Raycaster(
                pattern=gs.sensors.raycaster.SphericalPattern(
                    n_points=(2, 2),
                ),
                return_world_frame=False,
            )
        ),
        cube.add_sensor(
            gs.sensors.Raycaster(
                pattern=gs.sensors.raycaster.SphericalPattern(
                    n_points=(2, 2),
                ),
                return_world_frame=False,
            )
        ),
        cube.add_sensor(
            gs.sensors.Raycaster(
                pattern=gs.sensors.raycaster.SphericalPattern(
                    n_points=(2, 2),
                ),
                return_world_frame=False,
            )
        ),
    ]

    scene.build()

    scene.step()
    for sensor in sensors:
        sensor_data = sensor.read()
        assert (sensor_data.distances > gs.EPS).any()
        assert (sensor_data.points.abs() > gs.EPS).any()


@pytest.mark.required
def test_heterogeneous_object(show_viewer, tol):
    scene = gs.Scene(show_viewer=show_viewer)
    scene.add_entity(gs.morphs.Plane())
    sensor_mount = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.5),
            fixed=True,
            collision=False,
        )
    )
    # Without per-env geom masking an env casts against the union of all variants (they share one vertex buffer). The
    # variants are concentric obstacles of decreasing near-face distance, so each env's own variant is the farthest
    # hit. A missing mask is then observable as an env shadowing its variant with a nearer one belonging to another env.
    het_obstacle = scene.add_entity(
        spec=gs.entities.Rigid(
            morph=(
                gs.morphs.Box(size=(0.2, 0.2, 0.2), pos=(1.0, 0.0, 0.5), fixed=True),
                gs.morphs.Sphere(radius=0.2, pos=(1.0, 0.0, 0.5), fixed=True),
                gs.morphs.Box(size=(0.6, 0.6, 0.6), pos=(1.0, 0.0, 0.5), fixed=True),
            ),
            use_visual_raycasting=True,
        ),
    )
    # A box primitive puts its vgeom at the link origin, so these same-pos variants hold identical vgeom poses and
    # differ only in rest-pose vverts: the active vgeom range of each environment alone tells them apart.
    scene.add_entity(
        spec=gs.entities.Kinematic(
            morph=(
                gs.morphs.Box(size=(0.2, 0.2, 0.2), pos=(4.0, 0.0, 0.5), fixed=True),
                gs.morphs.Box(size=(0.4, 0.4, 0.4), pos=(4.0, 0.0, 0.5), fixed=True),
                gs.morphs.Box(size=(0.6, 0.6, 0.6), pos=(4.0, 0.0, 0.5), fixed=True),
            ),
            material=gs.materials.Kinematic(),
            use_visual_raycasting=True,
        ),
    )
    movable_box = scene.add_entity(
        gs.morphs.Box(
            size=(0.05, 0.4, 0.4),
            pos=(3.0, 2.0, 0.5),
        )
    )
    lidar = sensor_mount.add_sensor(
        gs.sensors.Lidar(
            pattern=gs.options.sensors.SphericalPattern(n_points=(1, 1), fov=(0.0, 0.0)),
            max_range=5.0,
            draw_debug=show_viewer,
        )
    )

    scene.build(n_envs=6)
    scene.step()

    # Balanced variant mapping assigns contiguous env blocks: envs (0, 1) -> variant 0, (2, 3) -> 1, (4, 5) -> 2.
    distances = lidar.read().distances[:, 0, 0]
    assert_allclose(distances, (0.9, 0.9, 0.8, 0.8, 0.7, 0.7), tol=5e-3)

    # The movable box slides into the ray's path: its closer hit wins identically in every env, in front of each
    # env's own variant.
    movable_box.set_pos((0.5, 0.0, 0.5))
    scene.step()
    assert_allclose(lidar.read().distances[:, 0, 0], 0.475, tol=5e-3)

    # And back out: each env again sees exactly its own variant.
    movable_box.set_pos((3.0, 2.0, 0.5))
    scene.step()
    assert_allclose(lidar.read().distances[:, 0, 0], (0.9, 0.9, 0.8, 0.8, 0.7, 0.7), tol=5e-3)

    # Sending the rigid variants out of range leaves the kinematic ones as the nearest hit, each env still reading
    # its own.
    het_obstacle.set_pos((10.0, 0.0, 0.5))
    scene.step()
    assert_allclose(lidar.read().distances[:, 0, 0], (3.9, 3.9, 3.8, 3.8, 3.7, 3.7), tol=5e-3)


@pytest.mark.parametrize("n_envs", [0, pytest.param(2, marks=pytest.mark.required)])
def test_cast_fixed_and_moving_geoms(show_viewer, n_envs, tol):
    MOUNT_Z = 3.0
    FIXED_TOP_Z = 1.0
    VISUAL_TOP_Z = 0.5
    MOVABLE_TOP_Z = 2.4  # movable box (edge 0.4) centered at z=2.2
    FAR_POS = (5.0, 5.0, 0.2)
    NO_HIT = -1.0  # below max_range on purpose: a miss must still lose the merge against any real hit
    DT = 0.01
    TACTILE_POS = (10.0, 0.0)  # tactile cluster, laterally away from the ray corridor
    PAD_POS_Z = 0.0025  # pad half-height 0.003: rests 0.5mm into the table so the table becomes a probe candidate
    TACTILE_BOX_BOTTOM_Z = -0.001
    PROBE_RADIUS = 0.005
    PROBE_1_LOCAL_Z = -0.002  # world z=0.0005: 0.5mm above the table top, 1.5mm inside the box above its bottom face
    PROBE_2_LOCAL = (0.018, 0.0, 0.002)  # world z=0.0045: 2mm inside the box's x side face, the nearest face overall

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    fixed_box = scene.add_entity(
        gs.morphs.Box(
            size=(1.0, 1.0, 1.0),
            pos=(0.0, 0.0, 0.5),
            fixed=True,
            batch_fixed_verts=False,
        )
    )
    visual_box = scene.add_entity(
        spec=gs.entities.Rigid(
            morph=gs.morphs.Box(
                size=(1.0, 1.0, 0.5),
                pos=(0.0, 0.0, 0.25),
                fixed=True,
                collision=False,
            ),
            use_visual_raycasting=True,
        ),
    )
    mount = scene.add_entity(
        gs.morphs.Box(
            size=(0.05, 0.05, 0.05),
            pos=(0.0, 0.0, MOUNT_Z),
            fixed=True,
            collision=False,
        )
    )
    movable_box = scene.add_entity(
        gs.morphs.Box(
            size=(0.4, 0.4, 0.4),
            pos=FAR_POS,
        )
    )
    # Tactile cluster: a movable sensor pad resting 0.5mm into a fixed table with a movable box pressed
    # through it, so its probes hold candidates on both.
    table = scene.add_entity(
        gs.morphs.Box(
            size=(0.4, 0.4, 0.1),
            pos=(*TACTILE_POS, -0.05),
            fixed=True,
            batch_fixed_verts=False,
        )
    )
    pad = scene.add_entity(
        gs.morphs.Box(
            size=(0.04, 0.04, 0.006),
            pos=(*TACTILE_POS, PAD_POS_Z),
        )
    )
    tactile_box = scene.add_entity(
        gs.morphs.Box(
            size=(0.04, 0.04, 0.04),
            pos=(*TACTILE_POS, TACTILE_BOX_BOTTOM_Z + 0.02),
        )
    )
    depth_probe = pad.add_sensor(
        gs.sensors.ContactDepthProbe(
            probe_local_pos=((0.0, 0.0, PROBE_1_LOCAL_Z), PROBE_2_LOCAL),
            probe_radius=PROBE_RADIUS,
            contact_depth_query="raycast",
        )
    )
    taxel = pad.add_sensor(
        gs.sensors.KinematicTaxel(
            probe_local_pos=((0.0, 0.0, PROBE_1_LOCAL_Z), PROBE_2_LOCAL),
            probe_radius=PROBE_RADIUS,
            normal_stiffness=100.0,
            normal_damping=0.0,
            shear_scalar=0.0,
            twist_scalar=0.0,
            contact_depth_query="raycast",
        )
    )
    sensor = mount.add_sensor(
        gs.sensors.Raycaster(
            pattern=gs.sensors.raycaster.GridPattern(resolution=1.0, size=(0.0, 0.0), direction=(0.0, 0.0, -1.0)),
            return_world_frame=False,
            no_hit_value=NO_HIT,
        )
    )
    distances_only_sensor = mount.add_sensor(
        gs.sensors.Raycaster(
            pattern=gs.sensors.raycaster.GridPattern(resolution=1.0, size=(0.0, 0.0), direction=(0.0, 0.0, -1.0)),
            return_world_frame=False,
            return_points=False,
            no_hit_value=NO_HIT,
        )
    )
    scene.build(n_envs=n_envs)

    def assert_distances(expected, tol=gs.EPS):
        assert_allclose(sensor.read().distances, expected, tol=tol)
        assert_allclose(distances_only_sensor.read().distances, expected, tol=tol)

    # Movable box parked far away: the ray hits the fixed box top, the closer collision hit surviving the merge with
    # the farther visual hit.
    scene.step()
    assert_distances(MOUNT_Z - FIXED_TOP_Z)

    # Tactile probes pick the globally nearest triangle. The contact response of the step above displaced the
    # interpenetrating movable pair, so their poses are restored, and the candidate contact pairs (pad-table, pad-box)
    # detected anew at them, before sampling the sensors alone. Probe 1 is nearer to the table face (0.5mm outside)
    # than to the box bottom (1.5mm inside): a choice by deepest penetration instead of smallest signed-distance
    # magnitude would report the larger depth of the box. Probe 2 is nearest to the x side face of the box (2mm inside).
    pad.set_pos((*TACTILE_POS, PAD_POS_Z))
    tactile_box.set_pos((*TACTILE_POS, TACTILE_BOX_BOTTOM_Z + 0.02))
    scene.rigid_solver.detect_collision()
    scene.sim._sensor_manager.step()
    probe_1_world_z = PAD_POS_Z + PROBE_1_LOCAL_Z
    assert_allclose(
        depth_probe.read_ground_truth(),
        (PROBE_RADIUS - probe_1_world_z, PROBE_RADIUS + 0.002),
        tol=1e-6,
    )
    # The taxel's contact normal must come from the same nearest triangle: the table's upward face at probe 1 (the
    # box's deeper answer would push along its bottom face's downward normal instead).
    assert (taxel.read_ground_truth().force[..., 0, 2] > gs.EPS).all()
    # Park the tactile pair apart: left interpenetrating, the contact response keeps ejecting them across the scene.
    pad.set_pos((*TACTILE_POS, 1.0))
    tactile_box.set_pos((10.0, 3.0, 1.0))

    # Movable box under the ray, above the fixed box: the closer movable hit wins
    movable_box.set_pos((0.0, 0.0, MOVABLE_TOP_Z - 0.2))
    scene.step()
    assert_distances(MOUNT_Z - MOVABLE_TOP_Z)

    # Movable box parked again: back to the fixed hit.
    movable_box.set_pos(FAR_POS)
    scene.step()
    assert_distances(MOUNT_Z - FIXED_TOP_Z)

    # Teleporting the fixed box lets the ray fall through to the visual box: a first-pass miss followed by a
    # last-pass hit, the ordering that would report NO_HIT if a miss stamped it before the merge completed.
    fixed_box.set_pos((5.0, -5.0, 0.5))
    scene.step()
    assert_distances(MOUNT_Z - VISUAL_TOP_Z)

    # Same ordering with the hit coming from the collision pass instead of the visual one.
    movable_box.set_pos((0.0, 0.0, MOVABLE_TOP_Z - 0.2))
    scene.step()
    assert_distances(MOUNT_Z - MOVABLE_TOP_Z)

    # Move everything out of the ray's path: only a miss on every pass settles to no_hit_value.
    visual_box.set_pos((5.0, 0.0, 0.25))
    movable_box.set_pos(FAR_POS)
    scene.step()
    assert_distances(NO_HIT)

    # Physics-driven motion: a constant downward velocity moves the movable box without any GEOMETRY event, and the
    # cast tracks the fall.
    movable_box.set_pos((0.0, 0.0, MOVABLE_TOP_Z - 0.2))
    movable_box.set_dofs_velocity((0.0, 0.0, -1.0), dofs_idx_local=slice(0, 3))
    scene.step()
    assert_distances(MOUNT_Z - MOVABLE_TOP_Z + DT, tol=tol)
    scene.step()
    assert_distances(MOUNT_Z - MOVABLE_TOP_Z + 2 * DT, tol=tol)

    # A reset restores the initial poses, the teleported fixed box included
    scene.reset()
    scene.step()
    assert_distances(MOUNT_Z - FIXED_TOP_Z)

    # The movable box behind the fixed one: the nearer fixed hit wins
    movable_box.set_pos((0.0, 0.0, -0.5))
    scene.step()
    assert_distances(MOUNT_Z - FIXED_TOP_Z)

    # The viewer picks through the same trees: a ray down from the mount meets the movable box moved in front on the
    # collision meshes, and the visual box on the meshes opted into visual raycasting
    movable_box.set_pos((0.0, 0.0, MOVABLE_TOP_Z - 0.2))
    scene.step()
    for use_visual_geom, top_z in ((False, MOVABLE_TOP_Z), (True, VISUAL_TOP_Z)):
        hit = Raycaster(scene, use_visual_geom=use_visual_geom).cast((0.0, 0.0, MOUNT_Z), (0.0, 0.0, -1.0))
        assert_allclose(hit.distance, MOUNT_Z - top_z, tol=tol)


@pytest.mark.required
@pytest.mark.parametrize("use_visual_raycasting", [False, True])
@pytest.mark.parametrize("n_envs", [0, 2])
def test_pose_offsets(show_viewer, use_visual_raycasting, n_envs, tol):
    BOX_EULERS = ((30.0, 20.0, 45.0), (-25.0, 15.0, -60.0))
    ALIGNED_POS_OFFSET = (0.0, 0.0, -0.6)
    ALIGNED_EULER_OFFSET = (20.0, -10.0, 30.0)
    RAY_START_COLOR = (0.0, 1.0, 0.0, 1.0)
    ALIGNED_TOL = 20.0 * gs.EPS

    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(3.0, -3.0, 3.0),
            camera_lookat=(0.5, 0.0, 1.5),
        ),
        show_viewer=show_viewer,
    )
    # The rounding error of an oblique hit scales with the size of the triangle, far above the other ones for the default
    # size of the plane
    scene.add_entity(
        gs.morphs.Plane(
            plane_size=(20.0, 20.0),
        ),
    )
    # Raycasting against the visual meshes too composes the sensor poses on another code path
    box = scene.add_entity(
        spec=gs.entities.Rigid(
            morph=gs.morphs.Box(
                size=(0.2, 0.2, 0.2),
                pos=(0.0, 0.0, 1.0),
                fixed=True,
            ),
            name="box",
            use_visual_raycasting=use_visual_raycasting,
        ),
    )
    pattern = gs.sensors.raycaster.GridPattern(
        size=(0.0, 0.0),
        direction=(0.0, 0.0, -1.0),
    )
    static_ray = scene.add_sensor(
        gs.sensors.Raycaster(
            pattern=pattern,
            pos_offset=(1.0, 0.0, 2.0),
        )
    )
    attached_ray = box.add_sensor(
        gs.sensors.Raycaster(
            pattern=pattern,
            pos_offset=(0.5, 0.0, 0.5),
            return_world_frame=True,
        )
    )
    aligned_pattern = gs.sensors.raycaster.GridPattern(
        resolution=0.5,
        size=(0.5, 0.5),
        direction=(0.0, 0.0, -1.0),
    )
    aligned_rays = {
        ray_alignment: box.add_sensor(
            gs.sensors.Raycaster(
                pattern=aligned_pattern,
                pos_offset=ALIGNED_POS_OFFSET,
                euler_offset=ALIGNED_EULER_OFFSET,
                return_world_frame=True,
                ray_alignment=ray_alignment,
                draw_debug=True,
                debug_ray_start_color=RAY_START_COLOR,
            )
        )
        for ray_alignment in ("base", "yaw", "world")
    }
    # Two grids of rays falling on the box from above, the second one passing through the box down to the plane
    grid_rays = [
        scene.add_sensor(
            gs.sensors.Raycaster(
                pattern=gs.sensors.raycaster.GridPattern(
                    resolution=0.05,
                    size=(0.1, 0.1),
                    direction=(0.0, 0.0, -1.0),
                ),
                pos_offset=(0.0, 0.0, 2.0),
                exclude_link_idx=exclude_link_idx,
            )
        )
        for exclude_link_idx in ((), gs.indices.Entity.named("box"))
    ]

    scene.build(n_envs=n_envs)

    scene.step()
    assert_allclose(grid_rays[0].read().distances, 0.9, tol=tol)
    assert_allclose(grid_rays[1].read().distances, 2.0, tol=tol)
    static_data = static_ray.read()
    attached_data = attached_ray.read()
    assert_allclose(static_data.distances, 2.0, tol=tol)
    assert_allclose(static_data.points, (0.0, 0.0, -2.0), tol=tol)
    assert_allclose(attached_data.distances, 1.5, tol=tol)
    assert_allclose(attached_data.points, (0.5, 0.0, 0.0), tol=tol)

    # Runtime offset updates take effect immediately on the next step, including per-environment updates.
    static_ray.set_pos_offset((1.0, 0.0, 3.5))
    attached_ray.set_pos_offset((0.75, -0.25, 1.25))
    if n_envs > 0:
        static_ray.set_pos_offset((1.0, 0.0, 4.0), envs_idx=1)
    expected_z = np.array([[[3.5]], [[4.0]]]) if n_envs > 0 else np.array([[3.5]])
    expected_pts = np.zeros((*expected_z.shape, 3))
    expected_pts[..., 2] = -expected_z
    scene.step()
    static_data = static_ray.read()
    attached_data = attached_ray.read()
    assert_allclose(static_data.distances, expected_z, tol=tol)
    assert_allclose(static_data.points, expected_pts, tol=tol)
    assert_allclose(attached_data.distances, 2.25, tol=tol)
    assert_allclose(attached_data.points, (0.75, -0.25, 0.0), tol=tol)

    # Rotating by 60 degrees around X tilts the downward ray (hit distance doubles) while local points stay along -Z.
    cos30, sin30 = np.cos(np.deg2rad(30.0)), np.sin(np.deg2rad(30.0))
    static_ray.set_quat_offset((cos30, sin30, 0.0, 0.0))
    scene.step()
    static_data = static_ray.read()
    assert_allclose(static_data.distances, 2.0 * expected_z, tol=tol)
    assert_allclose(static_data.points, 2.0 * expected_pts, tol=tol)

    # Compose the mount offset in the link frame (link * offset): rotating the link +90 deg around Z and the sensor +60
    # deg around the link's X tilts the downward ray along world -X (not +Y as offset * link would).
    box.set_quat(gu.euler_to_quat((0.0, 0.0, 90.0)))
    attached_ray.set_quat_offset((cos30, sin30, 0.0, 0.0))
    scene.step()
    attached_data = attached_ray.read()
    assert_allclose(attached_data.distances, 4.5, tol=tol)
    assert_allclose(attached_data.points, (0.25 - 4.5 * np.sqrt(3.0) / 2.0, 0.75, 0.0), tol=tol)

    # An aligned sensor mounts at the full pose of the link, then orients its rays by the heading of the link for 'yaw'
    # or by the world axes for 'world', before its orientation offset. The rays start below the tilted box.
    box_euler = torch.tensor(BOX_EULERS if n_envs > 0 else BOX_EULERS[0], dtype=gs.tc_float, device=gs.device)
    box.set_quat(gu.xyz_to_quat(box_euler, rpy=True, degrees=True))
    box_quat = box.get_quat()
    sensor_pos = box.get_pos() + gu.transform_by_quat(
        torch.tensor(ALIGNED_POS_OFFSET, dtype=gs.tc_float, device=gs.device), box_quat
    )
    yaw_quat = gu.xyz_to_quat(box_euler * box_euler.new_tensor((0.0, 0.0, 1.0)), rpy=True, degrees=True)
    world_quat = torch.tensor((1.0, 0.0, 0.0, 0.0), dtype=gs.tc_float, device=gs.device)
    offset_quat = gu.xyz_to_quat(
        torch.tensor(ALIGNED_EULER_OFFSET, dtype=gs.tc_float, device=gs.device), rpy=True, degrees=True
    )
    scene.step()
    expected_starts = []
    for ray_alignment, aligned_quat in (("base", box_quat), ("yaw", yaw_quat), ("world", world_quat)):
        quat = gu.transform_quat_by_quat(offset_quat, aligned_quat)[..., None, None, :]
        starts = sensor_pos[..., None, None, :] + gu.transform_by_quat(aligned_pattern.ray_starts, quat)
        dirs = gu.transform_by_quat(aligned_pattern.ray_dirs, quat)
        distances = -starts[..., 2] / dirs[..., 2]
        points = starts + distances[..., None] * dirs
        aligned_data = aligned_rays[ray_alignment].read()
        assert_allclose(aligned_data.distances, distances, tol=ALIGNED_TOL)
        assert_allclose(aligned_data.points, points, tol=ALIGNED_TOL)
        expected_starts.append(starts.reshape((*starts.shape[:-3], -1, 3)))

    # The debug spheres of the ray starts of the aligned sensors share one marker, in the order the sensors were added.
    # They are drawn where a restored checkpoint puts the box, whatever the pose of the last cast.
    checkpoint = scene.__getstate__()
    box.set_quat((1.0, 0.0, 0.0, 0.0))
    scene.step()
    scene.__setstate__(checkpoint)
    (starts_marker,) = (
        marker
        for marker in scene.sim.render_context.get_markers()
        if isinstance(marker, Points) and marker.color == RAY_START_COLOR
    )
    starts_pos = starts_marker.pos[0] if n_envs == 0 else starts_marker.pos
    assert_allclose(starts_pos, torch.cat(expected_starts, dim=-2), tol=tol)
