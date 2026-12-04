import os
import xml.etree.ElementTree as ET

import igl
import numpy as np
import pytest
import torch
import trimesh

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.mesh as mu
import genesis.utils.terrain as tu
from genesis.utils.misc import get_assets_dir, tensor_to_array

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(gs.gpu, marks=pytest.mark.required),
        gs.cpu,  # This test takes too much time of CPU (~1000s)
    ],
)
@pytest.mark.parametrize("is_named", [True, False])
def test_generation(is_named, show_viewer, tol):
    TERRAIN_PATTERN = [
        ["flat_terrain", "flat_terrain", "flat_terrain", "flat_terrain", "flat_terrain"],
        ["flat_terrain", "fractal_terrain", "random_uniform_terrain", "sloped_terrain", "flat_terrain"],
        ["flat_terrain", "pyramid_sloped_terrain", "discrete_obstacles_terrain", "wave_terrain", "flat_terrain"],
        ["flat_terrain", "stairs_terrain", "pyramid_stairs_terrain", "stepping_stones_terrain", "flat_terrain"],
        ["flat_terrain", "flat_terrain", "flat_terrain", "flat_terrain", "flat_terrain"],
    ]
    TERRAIN_OFFSET = (10.0, -10.0, -1.0)
    TERRAIN_SIZE = 10.0
    SUBTERRAIN_GRID_SIZE = 15
    OBJ_SIZE = 0.1
    OBJ_HEIGHT_INIT = 0.3
    NUM_OBJ_SQRT = 15

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.006,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(-5.0 + TERRAIN_OFFSET[0], -5.0 + TERRAIN_OFFSET[1], 10.0 + TERRAIN_OFFSET[2]),
            camera_lookat=(5.0 + TERRAIN_OFFSET[0], 5.0 + TERRAIN_OFFSET[1], 0.0 + TERRAIN_OFFSET[2]),
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    terrain_kwargs = dict(
        pos=TERRAIN_OFFSET,
        n_subterrains=(len(TERRAIN_PATTERN),) * 2,
        subterrain_size=(TERRAIN_SIZE / len(TERRAIN_PATTERN),) * 2,
        horizontal_scale=TERRAIN_SIZE / len(TERRAIN_PATTERN) / SUBTERRAIN_GRID_SIZE,
        vertical_scale=0.05,
        subterrain_types=TERRAIN_PATTERN,
        randomize=False,
        name="my_terrain" if is_named else None,
        # A 17 deg ramp, gentle enough for a dropped cube to stop tumbling and rest on it.
        subterrain_parameters={"sloped_terrain": {"slope": -0.3}},
    )
    # FIXME: Collision detection is very unstable for 'stepping_stones' pattern.
    terrain = scene.add_entity(
        morph=gs.morphs.Terrain(**terrain_kwargs),
    )
    obj = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(1.0, 1.0, 1.0),
            size=(0.1, 0.1, 0.1),
        ),
        surface=gs.surfaces.Default(
            color=(1.0, 0.0, 0.0, 1.0),
        ),
    )
    scene.build(n_envs=NUM_OBJ_SQRT**2)

    # Spread objects across the entire field
    obj_pos_1d = torch.linspace(OBJ_SIZE / 2, TERRAIN_SIZE - OBJ_SIZE / 2, NUM_OBJ_SQRT)
    obj_pos_init_rel = torch.cartesian_prod(*(obj_pos_1d,) * 2, torch.tensor((OBJ_HEIGHT_INIT,)))
    obj.set_pos(obj_pos_init_rel + torch.tensor(TERRAIN_OFFSET))

    # Drop the objects and simulate for a while.
    for _ in range(600):
        scene.step()

    # Check that objects are not moving anymore
    assert_allclose(obj.get_vel(), 0.0, tol=0.1)

    # Check the the terrain is not entirely flat and has the expected size
    terrain_min_corner, terrain_max_corner = tensor_to_array(terrain.geoms[0].get_AABB()) - TERRAIN_OFFSET
    assert_allclose(terrain_min_corner[:2], 0.0, tol=gs.EPS)
    assert_allclose(terrain_max_corner[:2], TERRAIN_SIZE, tol=gs.EPS)
    assert terrain_min_corner[2] < -1.0  # Stepping stone depth
    assert terrain_max_corner[2] > 0.01  # FIXME: It should not be larger than 'vertical_scale'

    # Check that all objects are in contact with the terrain
    obj_pos = tensor_to_array(obj.get_pos()) - TERRAIN_OFFSET
    terrain_mesh = terrain.geoms[0].mesh
    signed_distance, *_ = igl.signed_distance(obj_pos, terrain_mesh.verts, terrain_mesh.faces)
    assert (signed_distance > 0.0).all()
    assert (signed_distance < 2 * OBJ_SIZE).all()

    # Check if cache is being reloaded as expected
    if is_named:
        scene = gs.Scene()
        terrain_2 = scene.add_entity(
            morph=gs.morphs.Terrain(**{**terrain_kwargs, **dict(randomize=True)}),
        )
        terrain_2_mesh = terrain_2.geoms[0].mesh
        assert_allclose(terrain_mesh.verts, terrain_2_mesh.verts, tol=tol)


@pytest.mark.required
def test_discrete_obstacles():
    scene = gs.Scene()
    terrain = scene.add_entity(
        gs.morphs.Terrain(
            n_subterrains=(1, 1),
            subterrain_size=(6.0, 6.0),
            horizontal_scale=0.5,
            vertical_scale=0.5,
            subterrain_types=[["discrete_obstacles_terrain"]],
            subterrain_parameters={
                "discrete_obstacles_terrain": {
                    "max_height": 1.0,
                    "platform_size": 1.0,
                }
            },
        )
    )
    scene.build()
    height_field = terrain.geoms[0].metadata["height_field"]
    platform = height_field[5:7, 5:7]

    assert height_field.max() == 2.0
    assert height_field.min() == -2.0
    assert (platform < gs.EPS).all()


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_get_terrain_height(n_envs, tol):
    height_field = np.array(
        [
            [0.0, 4.0, 9.0, 15.0],
            [10.0, 20.0, 33.0, 49.0],
            [30.0, 50.0, 73.0, 99.0],
        ],
    )
    quat_yaw = gu.xyz_to_quat(np.array((0.0, 0.0, 90.0)), degrees=True)

    scene = gs.Scene(show_viewer=False)
    terrain = scene.add_entity(
        morph=gs.morphs.Terrain(
            pos=(2.0, -1.0, 0.3),
            quat=quat_yaw,
            batch_fixed_verts=True,
            horizontal_scale=0.5,
            vertical_scale=0.1,
            height_field=height_field,
        ),
    )
    visual_terrain = scene.add_entity(
        morph=gs.morphs.Terrain(
            pos=(30.0, 40.0, 3.0),
            quat=gu.xyz_to_quat(np.array((0.0, 0.0, 37.0)), degrees=True),
            collision=False,
            horizontal_scale=0.25,
            vertical_scale=0.01,
            height_field=np.add.outer(np.arange(3), 2 * np.arange(3)),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
        ),
    )
    scene.build(n_envs=n_envs)

    initial_height = terrain.get_terrain_height((2.0, -0.5))
    assert_allclose(initial_height, 1.3, tol=tol)

    visual_pose = gu.trans_quat_to_T(np.array(visual_terrain.morph.pos), np.array(visual_terrain.morph.quat))
    visual_position = visual_pose @ np.array((0.5, 0.25, 0.0, 1.0))
    visual_height = visual_terrain.get_terrain_height(visual_position[:2])
    assert_allclose(visual_height, 3.04, tol=tol)

    if n_envs:
        shared_positions = terrain.get_terrain_height((((2.0, -1.0), (2.0, -0.5)),))
        assert_allclose(shared_positions, ((0.3, 1.3), (0.3, 1.3)), tol=tol)

        terrain.set_pos(((10.0, 20.0, 1.0), (-3.0, 4.0, -2.0)), relative=False)
        terrain.set_quat(np.stack((gu.identity_quat(), quat_yaw)), relative=False)
    else:
        terrain.set_pos((10.0, 20.0, 1.0), relative=False)
        terrain.set_quat((1.0, 0.0, 0.0, 0.0), relative=False)

    positions = (
        (10.0, 20.0),
        (10.5, 20.0),
        (10.0, 20.5),
        (10.125, 20.25),
        (10.375, 20.25),
        (11.0, 21.5),
    )
    terrain_mesh = terrain.geoms[0].trimesh.copy()
    terrain_mesh.apply_transform(gu.trans_quat_to_T(np.array((10.0, 20.0, 1.0)), gu.identity_quat()))
    ray_origins = np.column_stack((positions, np.full(len(positions), terrain_mesh.bounds[1, 2] + 1.0)))
    ray_directions = np.tile((0.0, 0.0, -1.0), (len(positions), 1))
    locations, ray_ids, _ = terrain_mesh.ray.intersects_location(
        ray_origins=ray_origins, ray_directions=ray_directions, multiple_hits=False
    )
    expected = locations[np.argsort(ray_ids), 2]
    if n_envs:
        heights = terrain.get_terrain_height(positions, envs_idx=[0])

        positions_per_env = ((positions[3], positions[4]), ((-3.25, 4.125), (-3.25, 4.375)))
        heights_per_env = terrain.get_terrain_height(positions_per_env)
        assert_allclose(heights_per_env, ((1.45, 2.1), (-1.55, -0.9)), tol=tol)

        one_position_per_env = terrain.get_terrain_height(((positions_per_env[0][0],), (positions_per_env[1][0],)))
        assert_allclose(one_position_per_env, ((1.45,), (-1.55,)), tol=tol)

        heights_env_1 = terrain.get_terrain_height(positions_per_env[1], envs_idx=1)
        assert_allclose(heights_env_1, (-1.55, -0.9), tol=tol)
    else:
        heights = terrain.get_terrain_height(positions)

    assert_allclose(heights, expected, tol=1e-6)

    envs_idx = [0] if n_envs else None
    boundary_heights = terrain.get_terrain_height(((9.5, 20.0), (9.499, 20.0), (np.nan, 20.0)), envs_idx=envs_idx)
    assert_allclose(boundary_heights[..., 0], 1.0, tol=tol)
    assert torch.isnan(boundary_heights[..., 1:]).all()

    with pytest.raises(gs.GenesisException):
        terrain.get_terrain_height((10.0, 20.0, 1.0), envs_idx=envs_idx)

    terrain.set_quat(gu.xyz_to_quat(np.array((5e-4, 0.0, 0.0))), envs_idx=envs_idx, relative=False)
    height = terrain.get_terrain_height((10.0, 20.0), envs_idx=envs_idx)
    assert_allclose(height, 1.0, tol=tol)

    terrain.set_quat(gu.xyz_to_quat(np.array((2e-3, 0.0, 0.0))), envs_idx=envs_idx, relative=False)
    height = terrain.get_terrain_height((10.0, 20.0), envs_idx=envs_idx)
    assert torch.isnan(height).all()


@pytest.mark.required
def test_subterrain_parameters(show_viewer):
    VERTICAL_SCALE = 0.005
    HEIGHT = 0.5

    # The random uniform tile draws its heights on a coarse grid of 2 x 3 samples, interpolated by a line and a parabola
    random_uniform_parameters = {"min_height": HEIGHT, "max_height": HEIGHT, "step": HEIGHT, "downsampled_scale": 5.0}
    scene_ref = gs.Scene(show_viewer=show_viewer)
    terrain_ref = scene_ref.add_entity(
        morph=gs.morphs.Terrain(
            n_subterrains=(1, 2),
            subterrain_size=(12.0, 18.0),
            horizontal_scale=0.25,
            vertical_scale=VERTICAL_SCALE,
            subterrain_types=[["wave_terrain", "random_uniform_terrain"]],
            name="wave_terrain",
            subterrain_parameters={"random_uniform_terrain": random_uniform_parameters},
        )
    )
    height_ref = terrain_ref.geoms[0].metadata["height_field"]

    scene_test = gs.Scene(show_viewer=show_viewer)
    terrain_test = scene_test.add_entity(
        morph=gs.morphs.Terrain(
            n_subterrains=(1, 2),
            subterrain_size=(12.0, 18.0),
            horizontal_scale=0.25,
            vertical_scale=VERTICAL_SCALE,
            subterrain_types=[["wave_terrain", "random_uniform_terrain"]],
            name="wave_terrain",
            subterrain_parameters={
                "wave_terrain": {"amplitude": 0.2},
                "random_uniform_terrain": random_uniform_parameters,
            },
        )
    )
    height_test = terrain_test.geoms[0].metadata["height_field"]

    n_cols_wave = int(18.0 / 0.25)
    assert_equal(2.0 * height_ref[:, :n_cols_wave], height_test[:, :n_cols_wave])
    assert_equal(height_test[:, n_cols_wave:], HEIGHT / VERTICAL_SCALE)


def test_mesh_to_heightfield(asset_tmp_path, show_viewer):
    horizontal_scale = 2.0
    path_terrain = os.path.join(get_assets_dir(), "meshes", "terrain_45.obj")

    hf_terrain, xs, ys = tu.mesh_to_heightfield(path_terrain, spacing=horizontal_scale, oversample=1)

    # The same terrain authored Y-up must sample to the same height field once its up axis is declared
    mesh_terrain_yup = trimesh.load(path_terrain, force="mesh")
    mesh_terrain_yup.apply_transform(mu.Y_UP_TRANSFORM)
    path_terrain_yup = asset_tmp_path / "terrain_45_yup.obj"
    mesh_terrain_yup.export(path_terrain_yup)
    hf_terrain_yup, _, ys_yup = tu.mesh_to_heightfield(
        path_terrain_yup, spacing=horizontal_scale, oversample=1, up_axis="y"
    )
    assert_equal(hf_terrain_yup, hf_terrain)
    assert_equal(ys_yup, ys)

    # default heightfield starts at 0, 0, 0
    # translate to the center of the mesh
    translation = np.array([np.nanmin(xs), np.nanmin(ys), 0])

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(5, 0, -5),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0, -5, 7),
            camera_lookat=(10, 15, 4),
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    terrain_heightfield = scene.add_entity(
        morph=gs.morphs.Terrain(
            horizontal_scale=horizontal_scale,
            vertical_scale=1.0,
            height_field=hf_terrain,
            pos=translation,
        ),
    )
    ball = scene.add_entity(
        gs.morphs.Sphere(
            pos=(10, 15, 7),
            radius=1,
        ),
    )
    scene.build()

    for i in range(70):
        scene.step()

    # The ball is at rest (on the terrain)
    assert_allclose(ball.get_dofs_velocity(), 0, tol=1e-3)


@pytest.mark.required
@pytest.mark.parametrize("horizontal_scale", [0.02, 0.1, 1.0])
@pytest.mark.parametrize("profile", ["flat", "slope", "groove", "step"])
def test_coulomb_friction_on_faces_and_edges(horizontal_scale, profile, free_capsule, ellipsoid, show_viewer):
    BOX_SIZE = (0.12, 0.06, 0.025)
    CYLINDER_RADIUS = 0.04
    CYLINDER_HEIGHT = 0.03
    SPHERE_RADIUS = 0.04
    TERRAIN_SIZE = 6.0
    ANGLE = 15.0
    STEP_HEIGHT = 0.05
    STEP_OVERHANG = 0.01
    FRICTION_SLIDING = 0.1
    SPEED_SLIDING = 0.5
    GRAVITY = 9.81
    DT = 0.01
    N_STEPS = 100

    # The terrain samples one plane tilted about the y axis, two planes meeting along the y axis in a V-groove, or a
    # tread whose edge along the y axis drops to a lower one, with cells either much smaller or much larger than the
    # geoms
    angle = np.deg2rad(ANGLE) if profile in ("slope", "groove") else 0.0
    tan_angle = np.tan(angle)
    n_samples = round(TERRAIN_SIZE / horizontal_scale) + 1
    samples_x = np.linspace(-0.5 * TERRAIN_SIZE, 0.5 * TERRAIN_SIZE, n_samples)
    samples_height = tan_angle * (np.abs(samples_x) if profile == "groove" else samples_x)
    if profile == "step":
        samples_height = np.where(samples_x > -0.5 * horizontal_scale, 0.0, -STEP_HEIGHT)

    # The elliptic cone is the exact Coulomb cone, which holds a geom on a slope steeper than its friction coefficient
    # without the tangential creep of the pyramidal cone
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            friction_cone=gs.friction_cone.elliptic,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, -2.0, 1.5),
            camera_lookat=(0.0, 0.0, 0.0),
            camera_fov=30,
        ),
        show_viewer=show_viewer,
    )
    # A contact takes the larger friction coefficient of its two geoms, so the terrain takes the smallest one
    scene.add_entity(
        morph=gs.morphs.Terrain(
            pos=(-0.5 * TERRAIN_SIZE, -0.5 * TERRAIN_SIZE, 0.0),
            height_field=np.tile(samples_height[:, None], (1, n_samples)),
            horizontal_scale=horizontal_scale,
            vertical_scale=1.0,
        ),
        material=gs.materials.Rigid(
            friction=1e-2,
        ),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            size=BOX_SIZE,
        ),
    )
    mesh_box = scene.add_entity(
        morph=gs.morphs.MeshSet(
            files=(trimesh.creation.box(extents=BOX_SIZE),),
            decimate=False,
        ),
    )
    capsule = scene.add_entity(
        morph=gs.morphs.MJCF(
            file=free_capsule,
        ),
    )
    cylinder = scene.add_entity(
        morph=gs.morphs.Cylinder(
            height=CYLINDER_HEIGHT,
            radius=CYLINDER_RADIUS,
        ),
    )
    lying_cylinder = scene.add_entity(
        morph=gs.morphs.Cylinder(
            height=4.0 * CYLINDER_HEIGHT,
            radius=0.5 * CYLINDER_RADIUS,
        ),
    )
    # A hexagonal prism is a convex hull whose support points are its vertices, with two of its sides along the y axis
    prism_mesh = trimesh.creation.cylinder(radius=CYLINDER_RADIUS, height=CYLINDER_HEIGHT, sections=6)
    prism_mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 6.0, (0.0, 0.0, 1.0)))
    prism = scene.add_entity(
        morph=gs.morphs.MeshSet(
            files=(prism_mesh,),
            decimate=False,
        ),
    )
    ellipsoid_entity = scene.add_entity(
        morph=gs.morphs.MJCF(
            file=ET.tostring(ellipsoid, encoding="unicode"),
        ),
    )
    sphere = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=SPHERE_RADIUS,
        ),
    )
    sliding_box = scene.add_entity(
        morph=gs.morphs.Box(
            size=BOX_SIZE,
        ),
        material=gs.materials.Rigid(
            friction=FRICTION_SLIDING,
        ),
    )
    scene.build(n_envs=4)

    # Each env places the geoms differently, and the last two turn the geoms on a face about its normal. The geoms
    # bridge the groove, the boxes along their length and the capsule and the lying cylinder along their axis. On the
    # step, they overhang the edge with their center of mass over the tread.
    xy = np.array([[0.0, 0.0], [0.37, 0.11], [-0.53, 0.29], [0.21, -0.44]])
    box_yaw = np.deg2rad([0.0, 0.0, 45.0, 45.0])
    if profile == "groove":
        xy[:, 0] = 0.0
        box_yaw[:] = 0.0
    elif profile == "step":
        xy[:, 0] = STEP_OVERHANG

    # The geoms lie along the slope, or rest on both faces of the groove, 0.1 mm deep in the ground so that every face
    # they rest on catches them on the first step whatever the rounding. Each geom has its lowest point along the normal
    # of a face half its height below its center, and its points resting on the groove at its half width along x.
    capsule_radius, capsule_half_length = capsule.geoms[0].data[0], 0.5 * capsule.geoms[0].data[1]
    ellipsoid_a, _, ellipsoid_c = ellipsoid_entity.geoms[0].data[:3]
    prism_half_width = prism_mesh.vertices[:, 0].max()
    entities_half_height = (
        0.5 * BOX_SIZE[2],
        0.5 * BOX_SIZE[2],
        capsule_radius,
        0.5 * CYLINDER_HEIGHT,
        0.5 * CYLINDER_RADIUS,
        0.5 * CYLINDER_HEIGHT,
        ellipsoid_c,
        SPHERE_RADIUS,
        0.5 * BOX_SIZE[2],
    )
    if profile == "groove":
        quat_tilt = np.tile(gu.identity_quat(), (4, 1))
        # A round end rests on each face at the point of the face its normal reaches
        support_capsule = capsule_radius / np.cos(angle)
        support_ellipsoid = np.hypot(ellipsoid_a * np.sin(angle), ellipsoid_c * np.cos(angle)) / np.cos(angle)
        entities_bottom = (
            tan_angle * 0.5 * BOX_SIZE[0],
            tan_angle * 0.5 * BOX_SIZE[0],
            tan_angle * capsule_half_length + support_capsule - capsule_radius,
            tan_angle * CYLINDER_RADIUS,
            tan_angle * 2.0 * CYLINDER_HEIGHT,
            tan_angle * prism_half_width,
            support_ellipsoid - ellipsoid_c,
            SPHERE_RADIUS / np.cos(angle) - SPHERE_RADIUS,
            tan_angle * 0.5 * BOX_SIZE[0],
        )
        offsets_z = np.zeros(4)
    else:
        quat_tilt = np.tile(gu.rotvec_to_quat(np.array([0.0, -angle, 0.0])), (4, 1))
        entities_bottom = (0.0,) * 9
        offsets_z = tan_angle * xy[:, 0]
    # A curved base rests on the slope rolled downhill by the angle at which its contact point lies straight below its
    # center, where the point of the ellipsoid of normal n satisfies (a^2 - c^2) tan(phi) / (a^2 tan(phi)^2 + c^2) =
    # tan(angle). Its lowest point along the normal then stands sqrt(a^2 sin(phi)^2 + c^2 cos(phi)^2) below its center.
    ellipsoid_ac = ellipsoid_a**2 - ellipsoid_c**2
    if profile == "slope":
        discriminant = ellipsoid_ac**2 - 4.0 * (ellipsoid_a * ellipsoid_c * tan_angle) ** 2
        ellipsoid_roll = np.arctan((ellipsoid_ac - np.sqrt(discriminant)) / (2.0 * ellipsoid_a**2 * tan_angle))
    else:
        ellipsoid_roll = 0.0
    quat_ellipsoid = gu.transform_quat_by_quat(
        np.tile(gu.rotvec_to_quat(np.array([0.0, -ellipsoid_roll, 0.0])), (4, 1)), quat_tilt
    )
    if profile != "groove":
        entities_half_height = list(entities_half_height)
        entities_half_height[6] = np.hypot(ellipsoid_a * np.sin(ellipsoid_roll), ellipsoid_c * np.cos(ellipsoid_roll))
    quat_yaw = gu.transform_quat_by_quat(gu.rotvec_to_quat(box_yaw[:, None] * np.array([0.0, 0.0, 1.0])), quat_tilt)
    # The lying cylinder has its axis along x
    quat_lying = gu.transform_quat_by_quat(
        np.tile(gu.rotvec_to_quat(np.array([0.0, 0.5 * np.pi, 0.0])), (4, 1)), quat_tilt
    )
    entities = (box, mesh_box, capsule, cylinder, lying_cylinder, prism, ellipsoid_entity, sphere, sliding_box)
    for entity, offset_y, half_height, bottom, quat in zip(
        entities,
        (0.0, 0.6, -0.6, -1.2, 1.8, -1.8, 2.4, -2.4, 1.2),
        entities_half_height,
        entities_bottom,
        (quat_yaw, quat_yaw, quat_tilt, quat_yaw, quat_lying, quat_yaw, quat_ellipsoid, quat_tilt, quat_yaw),
    ):
        entity_z = offsets_z + bottom + half_height / np.cos(0.0 if profile == "groove" else angle) - 1e-4
        entity.set_pos(np.stack([xy[:, 0], xy[:, 1] + offset_y, entity_z], axis=-1))
        entity.set_quat(quat)
    entities_pos = [tensor_to_array(entity.get_pos()) for entity in entities]
    entities_quat = [tensor_to_array(entity.get_quat()) for entity in entities]

    # The sliding box slides down the slope from rest, and is launched along the y axis on flat ground, along the
    # groove, whose faces press it with a normal force of m * g / cos(angle) in total, and along the edge of the step
    normal = np.array([-np.sin(angle), 0.0, np.cos(angle)]) if profile == "slope" else np.array([0.0, 0.0, 1.0])
    if profile == "slope":
        speed_init = 0.0
        acc_sliding = GRAVITY * (np.sin(angle) - FRICTION_SLIDING * np.cos(angle))
        direction_sliding = np.cross(normal, (0.0, 1.0, 0.0))
    else:
        speed_init = SPEED_SLIDING
        acc_sliding = -GRAVITY * FRICTION_SLIDING / np.cos(angle)
        direction_sliding = np.array([0.0, 1.0, 0.0])
    sliding_box.set_dofs_velocity(np.tile([*(speed_init * direction_sliding), 0.0, 0.0, 0.0], (4, 1)))

    # The sphere rolls down the slope without slipping, at the acceleration 5/7 g sin(angle) of a solid sphere, and
    # stays at rest elsewhere
    acc_rolling = 5.0 / 7.0 * GRAVITY * np.sin(angle) if profile == "slope" else 0.0

    for _ in range(N_STEPS):
        scene.step()

    # Every other geom stays at rest, since the slope is below its friction coefficient, the groove wedges it, or the
    # tread holds its center of mass. The sliding box moves at the constant acceleration of Coulomb friction until it
    # stops, its speed integrated over the steps as semi-implicit Euler does, and keeps its heading, since the friction
    # acts under its center of mass. Along the normal, each geom settles to the penetration at which the soft contact
    # carries its weight. A geom on flat ground stays level to rounding, while the soft contact deflects under the share
    # of the weight along a tilted face, and under the weight carried off center by the edge of the step.
    speeds_sliding = np.clip(speed_init + acc_sliding * DT * np.arange(1, N_STEPS + 1), 0.0, None)
    dist_sliding = DT * speeds_sliding.sum()
    dist_rolling = DT * (acc_rolling * DT * np.arange(1, N_STEPS + 1)).sum()
    direction_rolling = np.cross(normal, (0.0, 1.0, 0.0))
    # The tilt of a geom on the step also moves its center of mass, along the tread and into it
    rotation_tol, tangential_tol, normal_tol = {"flat": (1e-6, 5e-5, 2e-4), "step": (5e-3, 2e-4, 5e-4)}.get(
        profile, (5e-4, 5e-5, 2e-4)
    )
    entities_tol = [(rotation_tol, tangential_tol, normal_tol)] * 9
    # The patch of the cylinder and of the prism, four points of their base, is narrower than the base of a box, so the
    # soft contact turns them more under the share of their weight along the slope
    if profile == "slope":
        entities_tol[3] = (1e-3, tangential_tol, normal_tol)
        entities_tol[5] = (2e-3, tangential_tol, normal_tol)
    # The ellipsoid and the sphere carry their whole weight on one contact, which settles deeper. The rolling sphere
    # slips on its soft contact as it would on a plane.
    entities_tol[6] = (rotation_tol, tangential_tol, 5e-4)
    entities_tol[7] = (1e-1, 5e-3, 5e-4) if profile == "slope" else (rotation_tol, tangential_tol, 5e-4)
    entities_motion = [(0.0, direction_sliding, 0.0)] * 7
    entities_motion += [
        (dist_rolling, direction_rolling, dist_rolling / SPHERE_RADIUS),
        (dist_sliding, direction_sliding, 0.0),
    ]
    for entity, pos, quat, (dist, direction, angle_rolled), (rotation_tol, tangential_tol, normal_tol) in zip(
        entities, entities_pos, entities_quat, entities_motion, entities_tol
    ):
        rotvec_rolled = np.tile(angle_rolled * np.cross(normal, direction), (len(quat), 1))
        quat_rolled = gu.transform_quat_by_quat(quat, gu.rotvec_to_quat(rotvec_rolled))
        quat_delta = gu.transform_quat_by_quat(tensor_to_array(entity.get_quat()), gu.inv_quat(quat_rolled))
        assert_allclose(gu.quat_to_rotvec(quat_delta), 0.0, atol=rotation_tol)
        pos_delta = tensor_to_array(entity.get_pos()) - pos
        dist_normal = pos_delta @ normal
        assert_allclose(pos_delta - dist_normal[:, None] * normal, dist * direction, atol=tangential_tol)
        assert_allclose(dist_normal, 0.0, atol=normal_tol)


@pytest.mark.required
def test_multicontact_sphere_vs_terrain(show_viewer, tol):
    GRID_N = 13
    APEX_IDX = GRID_N // 2
    VERTICAL_SCALE = 0.04
    HORIZONTAL_SCALE = 0.05
    SPHERE_RADIUS = 0.1

    ii, jj = np.meshgrid(np.arange(GRID_N), np.arange(GRID_N), indexing="ij")
    hf = (np.abs(ii - APEX_IDX) + np.abs(jj - APEX_IDX)).astype(np.int16)
    terrain_pos = (-APEX_IDX * HORIZONTAL_SCALE, -APEX_IDX * HORIZONTAL_SCALE, 0.0)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.01,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, -1.0, 0.8),
            camera_lookat=(0.0, 0.0, 0.0),
            camera_fov=30,
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    scene.add_entity(
        morph=gs.morphs.Terrain(
            pos=terrain_pos,
            height_field=hf,
            horizontal_scale=HORIZONTAL_SCALE,
            vertical_scale=VERTICAL_SCALE,
        ),
        surface=gs.surfaces.Default(
            color=(0.4, 0.8, 0.4),
        ),
    )
    sphere = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=SPHERE_RADIUS,
        ),
        surface=gs.surfaces.Default(
            color=(0.95, 0.2, 0.2),
        ),
        visualize_contact=True,
    )

    scene.build()

    sphere.set_pos(torch.tensor([0.0, 0.0, 0.25]))

    for _ in range(80):
        scene.step()
        print(sphere.get_dofs_velocity())

    # Sphere is at rest at the apex of the pit. Equilibrium height is set by the four-wall solid angle: contacts on the
    # opposing pyramid walls push the sphere upward, so it sits above the apex vertex but well below the rim.
    pos_final = sphere.get_pos()
    assert_allclose(pos_final[:2], 0.0, tol=2.0 * HORIZONTAL_SCALE)
    assert SPHERE_RADIUS < pos_final[2] < APEX_IDX * VERTICAL_SCALE + SPHERE_RADIUS

    vel_final = sphere.get_dofs_velocity()
    assert_allclose(vel_final, 0.0, tol=1e-5)
