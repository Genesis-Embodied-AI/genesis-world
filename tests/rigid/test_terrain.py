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
from genesis.options import terrain
from genesis.utils.misc import get_assets_dir, tensor_to_array

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(gs.gpu, marks=pytest.mark.required),
        gs.cpu,  # This test takes too much time of CPU (~1000s)
    ],
)
def test_generation(show_viewer):
    TERRAIN_PATTERN = (
        (terrain.Flat(), terrain.Flat(), terrain.Flat(), terrain.Flat(), terrain.Flat()),
        (terrain.Flat(), terrain.Fractal(), terrain.RandomUniform(), terrain.Sloped(), terrain.Flat()),
        (
            terrain.Flat(),
            terrain.PyramidSloped(),
            terrain.DiscreteObstacles(),
            terrain.Wave(),
            terrain.Flat(),
        ),
        (
            terrain.Flat(),
            terrain.Stairs(),
            terrain.PyramidStairs(),
            terrain.SteppingStones(),
            terrain.Flat(),
        ),
        (terrain.Flat(), terrain.Flat(), terrain.Flat(), terrain.Flat(), terrain.Flat()),
    )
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
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    terrain_kwargs = dict(
        pos=TERRAIN_OFFSET,
        size=(TERRAIN_SIZE, TERRAIN_SIZE),
        cell_size=TERRAIN_SIZE / len(TERRAIN_PATTERN) / SUBTERRAIN_GRID_SIZE,
        height_field=terrain.TiledHeightField(TERRAIN_PATTERN),
    )
    # FIXME: Collision detection is very unstable for 'stepping_stones' pattern.
    terrain_entity = scene.add_entity(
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
    # Spread objects across the entire field, clear of the gaps between the stepping stones that would swallow them
    obj_pos_1d = torch.linspace(OBJ_SIZE / 2, TERRAIN_SIZE - OBJ_SIZE / 2, NUM_OBJ_SQRT)
    obj_pos_init_rel = torch.cartesian_prod(*(obj_pos_1d,) * 2, torch.tensor((OBJ_HEIGHT_INIT,)))
    cell_size = terrain_kwargs["cell_size"]
    footprints_lo = np.floor((tensor_to_array(obj_pos_init_rel[:, :2]) - OBJ_SIZE) / cell_size).clip(min=0)
    footprints_hi = np.ceil((tensor_to_array(obj_pos_init_rel[:, :2]) + OBJ_SIZE) / cell_size) + 1
    is_over_gap = np.array(
        [
            (terrain_entity.heights[int(x_lo) : int(x_hi), int(y_lo) : int(y_hi)] < -1.0).any()
            for (x_lo, y_lo), (x_hi, y_hi) in zip(footprints_lo, footprints_hi)
        ]
    )
    assert is_over_gap.any()
    obj_pos_init_rel = obj_pos_init_rel[torch.from_numpy(~is_over_gap)]
    scene.build(n_envs=len(obj_pos_init_rel))
    obj.set_pos(obj_pos_init_rel + torch.tensor(TERRAIN_OFFSET))

    # Drop the objects and simulate until they rest, a cube dropped on the ramp tumbling down to its foot
    for _ in range(900):
        scene.step()

    # Check that objects are not moving anymore
    assert_allclose(obj.get_vel(), 0.0, tol=0.1)

    # Check the the terrain is not entirely flat and has the expected size
    terrain_min_corner, terrain_max_corner = tensor_to_array(terrain_entity.geoms[0].get_AABB()) - TERRAIN_OFFSET
    assert_allclose(terrain_min_corner[:2], 0.0, tol=gs.EPS)
    assert_allclose(terrain_max_corner[:2], TERRAIN_SIZE, tol=gs.EPS)
    assert terrain_min_corner[2] < -1.0  # Stepping stone depth
    assert terrain_max_corner[2] > 0.01

    # Check that all objects are in contact with the terrain
    obj_pos = tensor_to_array(obj.get_pos()) - TERRAIN_OFFSET
    terrain_mesh = terrain_entity.geoms[0].mesh
    signed_distance, *_ = igl.signed_distance(obj_pos, terrain_mesh.verts, terrain_mesh.faces)
    assert (signed_distance > 0.0).all()
    assert (signed_distance < 2 * OBJ_SIZE).all()

    # The seed decides every random number, so loading the morph again gives the same surface
    scene = gs.Scene()
    terrain_2 = scene.add_entity(
        morph=gs.morphs.Terrain(**terrain_kwargs),
    )
    assert_equal(terrain_2.heights, terrain_entity.heights)


@pytest.mark.required
def test_discrete_obstacles():
    scene = gs.Scene()
    terrain_entity = scene.add_entity(
        gs.morphs.Terrain(
            size=(6.0, 6.0),
            cell_size=0.5,
            height_field=terrain.DiscreteObstacles(
                max_height=1.0,
                platform_size=1.0,
            ),
        )
    )
    scene.build()
    heights = terrain_entity.heights
    platform = heights[5:7, 5:7]

    # The obstacles rise or sink by 'max_height' or half of it
    assert (np.abs(heights) > gs.EPS).any()
    assert (np.abs(heights[..., None] - np.array((-1.0, -0.5, 0.0, 0.5, 1.0))) < gs.EPS).any(axis=-1).all()
    assert (np.abs(platform) < gs.EPS).all()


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
    terrain_entity = scene.add_entity(
        morph=gs.morphs.Terrain(
            pos=(2.0, -1.0, 0.3),
            quat=quat_yaw,
            batch_fixed_verts=True,
            cell_size=0.5,
            height_field=terrain.SampledHeightField(heights=0.1 * height_field),
        ),
    )
    visual_terrain = scene.add_entity(
        morph=gs.morphs.Terrain(
            pos=(30.0, 40.0, 3.0),
            quat=gu.xyz_to_quat(np.array((0.0, 0.0, 37.0)), degrees=True),
            collision=False,
            cell_size=0.25,
            height_field=terrain.SampledHeightField(heights=0.01 * np.add.outer(np.arange(3), 2 * np.arange(3))),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
        ),
    )
    scene.build(n_envs=n_envs)

    initial_height = terrain_entity.get_terrain_height((2.0, -0.5))
    assert_allclose(initial_height, 1.3, tol=tol)

    visual_pose = gu.trans_quat_to_T(np.array(visual_terrain.morph.pos), np.array(visual_terrain.morph.quat))
    visual_position = visual_pose @ np.array((0.5, 0.25, 0.0, 1.0))
    visual_height = visual_terrain.get_terrain_height(visual_position[:2])
    assert_allclose(visual_height, 3.04, tol=tol)

    if n_envs:
        shared_positions = terrain_entity.get_terrain_height((((2.0, -1.0), (2.0, -0.5)),))
        assert_allclose(shared_positions, ((0.3, 1.3), (0.3, 1.3)), tol=tol)

        terrain_entity.set_pos(((10.0, 20.0, 1.0), (-3.0, 4.0, -2.0)), relative=False)
        terrain_entity.set_quat(np.stack((gu.identity_quat(), quat_yaw)), relative=False)
    else:
        terrain_entity.set_pos((10.0, 20.0, 1.0), relative=False)
        terrain_entity.set_quat((1.0, 0.0, 0.0, 0.0), relative=False)

    positions = (
        (10.0, 20.0),
        (10.5, 20.0),
        (10.0, 20.5),
        (10.125, 20.25),
        (10.375, 20.25),
        (11.0, 21.5),
    )
    terrain_mesh = terrain_entity.geoms[0].trimesh.copy()
    terrain_mesh.apply_transform(gu.trans_quat_to_T(np.array((10.0, 20.0, 1.0)), gu.identity_quat()))
    ray_origins = np.column_stack((positions, np.full(len(positions), terrain_mesh.bounds[1, 2] + 1.0)))
    ray_directions = np.tile((0.0, 0.0, -1.0), (len(positions), 1))
    locations, ray_ids, _ = terrain_mesh.ray.intersects_location(
        ray_origins=ray_origins, ray_directions=ray_directions, multiple_hits=False
    )
    expected = locations[np.argsort(ray_ids), 2]
    if n_envs:
        heights = terrain_entity.get_terrain_height(positions, envs_idx=[0])

        positions_per_env = ((positions[3], positions[4]), ((-3.25, 4.125), (-3.25, 4.375)))
        heights_per_env = terrain_entity.get_terrain_height(positions_per_env)
        assert_allclose(heights_per_env, ((1.45, 2.1), (-1.55, -0.9)), tol=tol)

        one_position_per_env = terrain_entity.get_terrain_height(
            ((positions_per_env[0][0],), (positions_per_env[1][0],))
        )
        assert_allclose(one_position_per_env, ((1.45,), (-1.55,)), tol=tol)

        heights_env_1 = terrain_entity.get_terrain_height(positions_per_env[1], envs_idx=1)
        assert_allclose(heights_env_1, (-1.55, -0.9), tol=tol)
    else:
        heights = terrain_entity.get_terrain_height(positions)

    assert_allclose(heights, expected, tol=1e-6)

    envs_idx = [0] if n_envs else None
    boundary_heights = terrain_entity.get_terrain_height(
        ((9.5, 20.0), (9.499, 20.0), (np.nan, 20.0)), envs_idx=envs_idx
    )
    assert_allclose(boundary_heights[..., 0], 1.0, tol=tol)
    assert torch.isnan(boundary_heights[..., 1:]).all()

    with pytest.raises(gs.GenesisException):
        terrain_entity.get_terrain_height((10.0, 20.0, 1.0), envs_idx=envs_idx)

    terrain_entity.set_quat(gu.xyz_to_quat(np.array((5e-4, 0.0, 0.0))), envs_idx=envs_idx, relative=False)
    height = terrain_entity.get_terrain_height((10.0, 20.0), envs_idx=envs_idx)
    assert_allclose(height, 1.0, tol=tol)

    terrain_entity.set_quat(gu.xyz_to_quat(np.array((2e-3, 0.0, 0.0))), envs_idx=envs_idx, relative=False)
    height = terrain_entity.get_terrain_height((10.0, 20.0), envs_idx=envs_idx)
    assert torch.isnan(height).all()


@pytest.mark.required
def test_height_fields(show_viewer):
    class Ridges(terrain.HeightField):
        spacing: float = 0.5
        height: float = 0.08

        def sample(self, grid, rng):
            return self.height * (np.sin(2.0 * np.pi * grid.x / self.spacing) > 0.0)

    scene = gs.Scene(
        show_viewer=show_viewer,
    )
    # The coarse grid of the last random uniform terrain holds 2 x 3 heights, interpolated by a line and a parabola
    random_uniform_coarse = terrain.RandomUniform(min_height=0.5, max_height=0.5, step=0.5, downsampled_scale=5.0)
    heights_slope = np.flipud(np.linspace(0.0, 1.0, 49)[:, None].repeat(25, axis=1))
    terrains = [
        scene.add_entity(
            morph=gs.morphs.Terrain(
                pos=(30.0 * i_t, 0.0, 0.0),
                size=size,
                height_field=height_field,
                seed=seed,
            ),
        )
        for i_t, (height_field, size, seed) in enumerate(
            (
                (terrain.TiledHeightField(((terrain.Wave(),), (terrain.Wave(),))), (24.0, 12.0), 0),
                (terrain.TiledHeightField(((terrain.Wave(amplitude=0.2),), (Ridges(),))), (24.0, 12.0), 0),
                (terrain.TiledHeightField(((terrain.RandomUniform(),), (terrain.RandomUniform(),))), (24.0, 12.0), 0),
                (terrain.TiledHeightField(((terrain.RandomUniform(),), (terrain.RandomUniform(),))), (24.0, 12.0), 1),
                (terrain.SteppingStones(), (24.0, 12.0), 0),
                (terrain.PyramidSloped(platform_size=30.0), (24.0, 12.0), 0),
                (random_uniform_coarse, (12.0, 18.0), 0),
                (terrain.DiscreteObstacles(num_rects=0), (24.0, 12.0), 0),
                (terrain.DiscreteObstacles(platform_size=30.0), (24.0, 12.0), 0),
                (terrain.Fractal(levels=0), (24.0, 12.0), 0),
                (terrain.SteppingStones(platform_size=30.0), (24.0, 12.0), 0),
                (terrain.SampledHeightField(heights=heights_slope), (12.0, 6.0), 0),
            )
        )
    ]
    (
        heights_wave,
        heights_wave_ridges,
        heights_random_0,
        heights_random_1,
        heights_stones,
        heights_platform,
        heights_random_coarse,
        heights_no_obstacles,
        heights_obstacles_platform,
        heights_no_octaves,
        heights_stones_platform,
        heights_sampled,
    ) = (terrain_entity.heights for terrain_entity in terrains)
    # Each tile samples its own grid, the second one starting at x = 0 where the first one ends
    assert_allclose(heights_wave_ridges[:48], 2.0 * heights_wave[:48], tol=gs.EPS)
    x_ridges = 0.25 * np.arange(49)[:, None]
    assert_allclose(heights_wave_ridges[49:], 0.08 * (np.sin(2.0 * np.pi * x_ridges[1:] / 0.5) > 0.0), tol=gs.EPS)
    # Each tile draws from its own random stream, which the seed decides
    assert (np.abs(heights_random_0[:48] - heights_random_0[49:]) > gs.EPS).any()
    assert (np.abs(heights_random_0 - heights_random_1) > gs.EPS).any()
    # The stones rise or sink by up to 'max_height', and the gaps between them sit at the depth of the holes
    is_gap = np.abs(heights_stones + 10.0) < gs.EPS
    assert is_gap.any()
    assert (np.abs(heights_stones[~is_gap]) < 0.2 + gs.EPS).all()
    # A platform wider than the terrain flattens all of it
    assert_allclose(heights_platform, 0.0, tol=gs.EPS)
    assert_allclose(heights_random_coarse, 0.5, tol=gs.EPS)
    assert_allclose(heights_no_obstacles, 0.0, tol=gs.EPS)
    assert_allclose(heights_obstacles_platform, 0.0, tol=gs.EPS)
    assert_allclose(heights_no_octaves, 0.0, tol=gs.EPS)
    assert_allclose(heights_stones_platform, 0.0, tol=gs.EPS)
    assert_allclose(heights_sampled, heights_slope, tol=gs.EPS)

    with pytest.raises(gs.GenesisException, match="no multiple of 'cell_size'"):
        gs.morphs.Terrain(size=(10.1, 10.0))
    with pytest.raises(gs.GenesisException, match="differs from the extent of the samples"):
        gs.morphs.Terrain(
            height_field=terrain.SampledHeightField(heights=np.zeros((5, 5))),
            size=(2.0, 2.0),
            cell_size=0.25,
        )
    with pytest.raises(gs.GenesisException, match="exceeds 'max_height'"):
        terrain.RandomUniform(min_height=0.1, max_height=-0.1)
    with pytest.raises(gs.GenesisException, match="exceeds 'max_size'"):
        terrain.DiscreteObstacles(min_size=2.0, max_size=1.0)
    with pytest.raises(gs.GenesisException, match="the same number of tiles"):
        terrain.TiledHeightField(((terrain.Wave(), terrain.Wave()), (terrain.Wave(),)))
    with pytest.raises(gs.GenesisException, match="half the extent"):
        gs.morphs.Terrain(size=(12.0, 8.0), height_field=terrain.RandomUniform(downsampled_scale=5.0))
    with pytest.raises(gs.GenesisException, match="less than the cell size"):
        gs.morphs.Terrain(height_field=terrain.Stairs(step_width=0.1))
    with pytest.raises(gs.GenesisException, match="less than the cell size"):
        gs.morphs.Terrain(height_field=terrain.SteppingStones(stone_size=0.1))
    with pytest.raises(gs.GenesisException, match="do not split into 3 tiles"):
        gs.morphs.Terrain(
            height_field=terrain.TiledHeightField(((terrain.Wave(), terrain.Wave(), terrain.Wave()),)), size=(12.0, 4.0)
        )


def test_mesh_to_heightfield(asset_tmp_path, show_viewer):
    cell_size = 2.0
    path_terrain = os.path.join(get_assets_dir(), "meshes", "terrain_45.obj")

    hf_terrain, xs, ys = tu.mesh_to_heightfield(path_terrain, spacing=cell_size, oversample=1)

    # The same terrain authored Y-up must sample to the same height field once its up axis is declared
    mesh_terrain_yup = trimesh.load(path_terrain, force="mesh")
    mesh_terrain_yup.apply_transform(mu.Y_UP_TRANSFORM)
    path_terrain_yup = asset_tmp_path / "terrain_45_yup.obj"
    mesh_terrain_yup.export(path_terrain_yup)
    hf_terrain_yup, _, ys_yup = tu.mesh_to_heightfield(path_terrain_yup, spacing=cell_size, oversample=1, up_axis="y")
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
            cell_size=cell_size,
            height_field=terrain.SampledHeightField(heights=hf_terrain),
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
@pytest.mark.parametrize(
    "cell_size, profiles",
    [
        (0.02, ("flat", "groove", "slope")),
        (0.1, ("flat", "groove", "slope")),
        (1.0, ("flat", "groove", "slope")),
        # FIXME: The tilted points spanning the patch of a geom across the edge of a step miss its far end once the soft
        # contact pitches the geom by more than the tilt, and the crease adds contacts on the tread that the patch spans
        # already, in a number that changes from step to step. The contacts flicker and the geom keeps chattering.
        pytest.param(0.02, ("step",), marks=pytest.mark.xfail(strict=True)),
        # FIXME: The tilted points of a flat base held by two rails overhang between and beyond them, so that its patch
        # on the plane of the rails ends empty and each rail keeps one deepest point alone, along one edge of the base.
        # The base rocks from one edge to the other at every step.
        pytest.param(0.02, ("rails",), marks=pytest.mark.xfail(strict=True)),
    ],
)
def test_geoms_on_face_or_edge_rest(cell_size, profiles, precision, free_capsule, ellipsoid, show_viewer):
    BOX_SIZE = (0.12, 0.06, 0.025)
    CYLINDER_RADIUS = 0.04
    CYLINDER_HEIGHT = 0.03
    SPHERE_RADIUS = 0.04
    ANGLE = np.deg2rad(15.0)
    STEP_HEIGHT = 0.05
    STEP_OVERHANG = 0.01
    RAIL_HEIGHT = 0.01
    BAND_WIDTH = 5.0
    N_STEPS = 100

    # Each profile varies along the x axis over a band of y of its own, wide enough to hold the geoms away from the
    # other bands: a flat plane, a plane tilted about the y axis, two planes meeting along the y axis in a V-groove,
    # a tread whose edge along the y axis drops to a lower one over a cell, or two rails one cell wide on either side of
    # the origin, two cells apart, which hold a flat base on two separate faces of one plane. The cells are either much
    # smaller or much larger than the geoms.
    tan_angle = np.tan(ANGLE)
    samples_x = cell_size * np.arange(-round(1.0 / cell_size), round(1.0 / cell_size) + 1)
    profiles_height = []
    for profile in profiles:
        height = np.zeros_like(samples_x)
        if profile == "slope":
            height = tan_angle * samples_x
        elif profile == "groove":
            height = tan_angle * np.abs(samples_x)
        elif profile == "step":
            height = np.where(samples_x > -0.5 * cell_size, 0.0, -STEP_HEIGHT)
        elif profile == "rails":
            height = np.where(np.abs(np.abs(samples_x) - 1.5 * cell_size) < cell_size, RAIL_HEIGHT, 0.0)
        profiles_height.append(height)
    n_band_samples = round(BAND_WIDTH / cell_size)
    height_field = np.repeat(np.stack(profiles_height, axis=-1), n_band_samples, axis=-1)
    # The middle band lies at the origin, as far from it as single precision keeps a contact on two faces symmetric
    bands_y = cell_size * n_band_samples * (np.arange(len(profiles)) - len(profiles) // 2)
    terrain_y = bands_y[0] - 0.5 * cell_size * (n_band_samples - 1)

    # The elliptic cone is the exact Coulomb cone, which holds a geom on a slope steeper than its friction coefficient
    # without the tangential creep of the pyramidal cone
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            friction_cone=gs.friction_cone.elliptic,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(-2.0, -2.0, 1.5),
            camera_lookat=(0.0, 0.0, 0.0),
            camera_fov=40,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Terrain(
            pos=(samples_x[0], terrain_y, 0.0),
            cell_size=cell_size,
            height_field=terrain.SampledHeightField(heights=height_field),
        ),
    )
    # A hexagonal prism is a convex hull whose support points are its vertices, with two of its sides along the y axis
    prism_mesh = trimesh.creation.cylinder(radius=CYLINDER_RADIUS, height=CYLINDER_HEIGHT, sections=6)
    prism_mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 6.0, (0.0, 0.0, 1.0)))
    prism_half_width = prism_mesh.vertices[:, 0].max()
    quat_identity = gu.identity_quat()
    quat_lying = gu.rotvec_to_quat(np.array([0.0, 0.5 * np.pi, 0.0]))

    # Every geom comes with its half height along the normal of a face, the height of its lowest point above the crease
    # of the groove it bridges, the boxes, the capsule and the lying cylinder along their length, its orientation,
    # whether each env turns it about the vertical, and what it rests on: a face of its base, or a line or a point of
    # its curved base. A round end rests on each face of the groove at the point of the face its normal reaches.
    entities = []
    for profile, band_y in zip(profiles, bands_y):
        # The box comes as a primitive in half of the envs and as a mesh in the other half
        box = scene.add_entity(
            morph=(
                gs.morphs.Box(
                    size=BOX_SIZE,
                ),
                gs.morphs.MeshSet(
                    files=(trimesh.creation.box(extents=BOX_SIZE),),
                    decimate=False,
                ),
            ),
            visualize_contact=True,
        )
        box_half_height, box_bottom = 0.5 * BOX_SIZE[2], tan_angle * 0.5 * BOX_SIZE[0]
        entities.append((box, profile, band_y - 1.2, box_half_height, box_bottom, quat_identity, True, "face"))
        capsule = scene.add_entity(
            morph=gs.morphs.MJCF(
                file=free_capsule,
            ),
            visualize_contact=True,
        )
        capsule_radius, capsule_half_length = capsule.geoms[0].data[0], 0.5 * capsule.geoms[0].data[1]
        capsule_bottom = tan_angle * capsule_half_length + capsule_radius / np.cos(ANGLE) - capsule_radius
        entities.append((capsule, profile, band_y - 0.8, capsule_radius, capsule_bottom, quat_identity, False, "line"))
        cylinder = scene.add_entity(
            morph=gs.morphs.Cylinder(
                height=CYLINDER_HEIGHT,
                radius=CYLINDER_RADIUS,
            ),
            visualize_contact=True,
        )
        cylinder_half_height, cylinder_bottom = 0.5 * CYLINDER_HEIGHT, tan_angle * CYLINDER_RADIUS
        entities.append(
            (cylinder, profile, band_y - 0.4, cylinder_half_height, cylinder_bottom, quat_identity, True, "face")
        )
        lying_cylinder = scene.add_entity(
            morph=gs.morphs.Cylinder(
                height=4.0 * CYLINDER_HEIGHT,
                radius=0.5 * CYLINDER_RADIUS,
            ),
            visualize_contact=True,
        )
        lying_half_height, lying_bottom = 0.5 * CYLINDER_RADIUS, tan_angle * 2.0 * CYLINDER_HEIGHT
        entities.append((lying_cylinder, profile, band_y, lying_half_height, lying_bottom, quat_lying, False, "line"))
        prism = scene.add_entity(
            morph=gs.morphs.MeshSet(
                files=(prism_mesh,),
                decimate=False,
            ),
            visualize_contact=True,
        )
        prism_half_height, prism_bottom = 0.5 * CYLINDER_HEIGHT, tan_angle * prism_half_width
        entities.append((prism, profile, band_y + 0.4, prism_half_height, prism_bottom, quat_identity, True, "face"))
        # A curved base rolls down the slope about its point of contact, and rests on the edges of the rails rather
        # than on their faces, so that the spheroid and the sphere rest on the other profiles alone
        if profile not in ("slope", "rails"):
            spheroid = scene.add_entity(
                morph=gs.morphs.MJCF(
                    file=ET.tostring(ellipsoid, encoding="unicode"),
                ),
                visualize_contact=True,
            )
            spheroid_a, _, spheroid_c = spheroid.geoms[0].data[:3]
            spheroid_support = np.hypot(spheroid_a * np.sin(ANGLE), spheroid_c * np.cos(ANGLE)) / np.cos(ANGLE)
            spheroid_bottom = spheroid_support - spheroid_c
            entities.append(
                (spheroid, profile, band_y + 0.8, spheroid_c, spheroid_bottom, quat_identity, False, "point")
            )
            sphere = scene.add_entity(
                morph=gs.morphs.Sphere(
                    radius=SPHERE_RADIUS,
                ),
                visualize_contact=True,
            )
            sphere_bottom = SPHERE_RADIUS / np.cos(ANGLE) - SPHERE_RADIUS
            entities.append(
                (sphere, profile, band_y + 1.2, SPHERE_RADIUS, sphere_bottom, quat_identity, False, "point")
            )
    scene.build(n_envs=4)

    # Each env places the geoms differently, at yaws of 0 and 45 deg, both for the box and its mesh, and along x except
    # in the groove, which the geoms bridge unturned, and over the rails, which they bridge at their center. On the
    # step, they overhang the edge with their center of mass over the tread. They start 0.1 mm deep in the ground, so
    # that every face they rest on catches them on the first step whatever the rounding.
    offsets_x = np.array([0.0, 0.37, -0.53, 0.21])
    offsets_y = np.array([0.0, 0.11, 0.29, -0.14])
    quats_yaw = gu.rotvec_to_quat(np.outer(np.deg2rad([0.0, 45.0, 0.0, 45.0]), (0.0, 0.0, 1.0)))
    quat_tilt = gu.rotvec_to_quat(np.array([0.0, -ANGLE, 0.0]))
    for entity, profile, y, half_height, groove_bottom, quat, is_yawed, _ in entities:
        quats = np.tile(quat, (4, 1))
        if is_yawed and profile != "groove":
            quats = gu.transform_quat_by_quat(quats, quats_yaw)
        x, z = offsets_x, np.full(4, half_height)
        if profile == "slope":
            quats = gu.transform_quat_by_quat(quats, np.tile(quat_tilt, (4, 1)))
            z = tan_angle * offsets_x + half_height / np.cos(ANGLE)
        elif profile == "groove":
            x, z = np.zeros(4), np.full(4, groove_bottom + half_height)
        elif profile == "rails":
            x, z = np.zeros(4), np.full(4, RAIL_HEIGHT + half_height)
        elif profile == "step":
            x = np.full(4, STEP_OVERHANG)
        entity.set_pos(np.stack((x, y + offsets_y, z - 1e-4), axis=-1))
        entity.set_quat(quats)
    entities_pos = [tensor_to_array(entity.get_pos()) for entity, *_ in entities]
    entities_quat = [tensor_to_array(entity.get_quat()) for entity, *_ in entities]

    # The geoms settle within the first half of the steps, then stay at rest
    vels_max = [torch.zeros_like(entity.get_dofs_velocity()) for entity, *_ in entities]
    for i_step in range(N_STEPS):
        scene.step()
        if i_step >= N_STEPS // 2:
            for vel_max, (entity, *_) in zip(vels_max, entities):
                torch.maximum(vel_max, entity.get_dofs_velocity().abs(), out=vel_max)

    # Every geom stays at rest: the slope is below its friction coefficient, the groove wedges it, or the tread holds
    # its center of mass. It sinks to the penetration at which the soft contact carries its weight, still sinking in the
    # second half of the steps. It stays level to rounding on flat ground and in the groove, while the soft contact lets
    # it tilt and creep under the share of its weight along a tilted face, and tilt under the weight carried off center
    # by the edge of the step.
    for (entity, profile, *_, contact_kind), pos, quat, vel_max in zip(entities, entities_pos, entities_quat, vels_max):
        # Single precision leaves a geom at rest turning at the rounding of the contact forces
        is_single = precision == "32"
        rotation_tol, tangential_tol, angvel_tol = 5e-6, 2e-7, 1e-4 if is_single else 1e-7
        if profile == "slope":
            rotation_tol, tangential_tol = 2e-3, 5e-5
        elif profile == "step":
            rotation_tol, tangential_tol = 5e-3, 2e-4
        elif profile == "groove" and contact_kind != "face":
            # The solver spins a curved base about the groove as it absorbs its initial penetration, as it does between
            # two tilted planes. Nothing then holds it from rolling or yawing in the groove, which the rounding of
            # single precision drives, as between two tilted planes too.
            rotation_tol = 5e-4 if is_single else 1e-4
            tangential_tol = 5e-6 if is_single else 2e-7
            angvel_tol = 5e-4 if is_single else 1e-7
        # The soft contact lets a geom settle least on a face of its base, more on a line and most on a point
        settling_tol = 5e-5
        if contact_kind == "line":
            settling_tol = 2e-4
        elif contact_kind == "point":
            settling_tol = 5e-4
        normal = np.array((-np.sin(ANGLE), 0.0, np.cos(ANGLE)) if profile == "slope" else (0.0, 0.0, 1.0))
        quat_delta = gu.transform_quat_by_quat(tensor_to_array(entity.get_quat()), gu.inv_quat(quat))
        assert_allclose(gu.quat_to_rotvec(quat_delta), 0.0, atol=rotation_tol)
        pos_delta = tensor_to_array(entity.get_pos()) - pos
        dist_normal = pos_delta @ normal
        assert_allclose(pos_delta - dist_normal[:, None] * normal, 0.0, atol=tangential_tol)
        assert_allclose(dist_normal, 0.0, atol=settling_tol)
        assert_allclose(vel_max[:, 3:], 0.0, atol=angvel_tol)
        assert_allclose(vel_max[:, :3], 0.0, atol=1e-4)


@pytest.mark.required
@pytest.mark.parametrize("cell_size", [0.02, 1.0])
def test_slide_and_roll(cell_size, show_viewer):
    BOX_SIZE = (0.12, 0.06, 0.025)
    SPHERE_RADIUS = 0.04
    ANGLE = np.deg2rad(15.0)
    STEP_HEIGHT = 0.05
    STEP_OVERHANG = 0.01
    BAND_WIDTH = 5.0
    FRICTION_SLIDING = 0.1
    SPEED_SLIDING = 1.5
    GRAVITY = 9.81
    DT = 0.01
    N_STEPS = 100

    # Each profile varies along the x axis over a band of y of its own (see test_geoms_on_face_or_edge_rest),
    # with cells either much smaller or much larger than the geoms
    profiles = ("flat", "slope", "groove", "step")
    tan_angle = np.tan(ANGLE)
    samples_x = cell_size * np.arange(-round(2.0 / cell_size), round(2.0 / cell_size) + 1)
    profiles_height = (
        np.zeros_like(samples_x),
        tan_angle * samples_x,
        tan_angle * np.abs(samples_x),
        np.where(samples_x > -0.5 * cell_size, 0.0, -STEP_HEIGHT),
    )
    n_band_samples = round(BAND_WIDTH / cell_size)
    height_field = np.repeat(np.stack(profiles_height, axis=-1), n_band_samples, axis=-1)
    bands_y = cell_size * (n_band_samples * np.arange(len(profiles)) + 0.5 * (n_band_samples - 1))

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            friction_cone=gs.friction_cone.elliptic,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(-2.0, bands_y[1] - 2.0, 1.5),
            camera_lookat=(0.0, bands_y[1], 0.0),
            camera_fov=40,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        show_viewer=show_viewer,
    )
    # A contact takes the larger friction coefficient of its two geoms, so the terrain takes the smallest one
    scene.add_entity(
        morph=gs.morphs.Terrain(
            pos=(samples_x[0], 0.0, 0.0),
            cell_size=cell_size,
            height_field=terrain.SampledHeightField(heights=height_field),
        ),
        material=gs.materials.Rigid(
            friction=1e-2,
        ),
    )
    boxes = []
    for _ in profiles:
        box = scene.add_entity(
            morph=gs.morphs.Box(
                size=BOX_SIZE,
            ),
            material=gs.materials.Rigid(
                friction=FRICTION_SLIDING,
            ),
            visualize_contact=True,
        )
        boxes.append(box)
    sphere = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=SPHERE_RADIUS,
        ),
        visualize_contact=True,
    )
    scene.build(n_envs=4)

    # Each env places the geoms differently, the boxes at yaws of 0 and 45 deg, except in the groove, which they bridge
    # along their length, and over the step, whose edge they overhang with their center of mass over the tread. They
    # start 0.1 mm deep in the ground (see test_geoms_on_face_or_edge_rest).
    offsets_x = np.array([0.0, 0.37, -0.53, 0.21])
    offsets_y = np.array([0.0, 0.11, 0.29, -0.14])
    quats_yaw = gu.rotvec_to_quat(np.outer(np.deg2rad([0.0, 45.0, 0.0, 45.0]), (0.0, 0.0, 1.0)))
    quat_tilt = np.tile(gu.rotvec_to_quat(np.array([0.0, -ANGLE, 0.0])), (4, 1))
    boxes_x = (offsets_x, offsets_x, np.zeros(4), np.full(4, STEP_OVERHANG))
    boxes_z = (
        np.full(4, 0.5 * BOX_SIZE[2]),
        tan_angle * offsets_x + 0.5 * BOX_SIZE[2] / np.cos(ANGLE),
        np.full(4, tan_angle * 0.5 * BOX_SIZE[0] + 0.5 * BOX_SIZE[2]),
        np.full(4, 0.5 * BOX_SIZE[2]),
    )
    quats_groove = np.tile(gu.identity_quat(), (4, 1))
    boxes_quats = (quats_yaw, gu.transform_quat_by_quat(quats_yaw, quat_tilt), quats_groove, quats_yaw)
    for box, band_y, x, z, quats in zip(boxes, bands_y, boxes_x, boxes_z, boxes_quats):
        box.set_pos(np.stack((x, band_y + offsets_y, z - 1e-4), axis=-1))
        box.set_quat(quats)
    sphere_z = tan_angle * offsets_x + SPHERE_RADIUS / np.cos(ANGLE)
    sphere.set_pos(np.stack((offsets_x, bands_y[1] + 1.0 + offsets_y, sphere_z - 1e-4), axis=-1))

    # The box slides down the slope from rest, and is launched along the y axis on flat ground, along the groove, whose
    # faces press it with a normal force of m * g / cos(angle) in total, and along the edge of the step
    normal_slope = np.array([-np.sin(ANGLE), 0.0, np.cos(ANGLE)])
    direction_downhill = np.cross(normal_slope, (0.0, 1.0, 0.0))
    for box, profile in zip(boxes, profiles):
        if profile != "slope":
            box.set_dofs_velocity([0.0, SPEED_SLIDING, 0.0, 0.0, 0.0, 0.0])
    boxes_pos = [tensor_to_array(box.get_pos()) for box in boxes]
    boxes_quat = [tensor_to_array(box.get_quat()) for box in boxes]
    sphere_pos, sphere_quat = tensor_to_array(sphere.get_pos()), tensor_to_array(sphere.get_quat())

    for _ in range(N_STEPS):
        scene.step()

    # The box moves at the constant acceleration of Coulomb friction, its speed integrated over the steps as
    # semi-implicit Euler does, and keeps its heading, since the friction acts under its center of mass. It is launched
    # fast enough to slide over every step, since a box resting across the edge of the step chatters (see the step case
    # of test_geoms_on_face_or_edge_rest).
    steps = np.arange(1, N_STEPS + 1)
    for box, profile, pos, quat in zip(boxes, profiles, boxes_pos, boxes_quat):
        normal, direction = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
        speed_init, acc = SPEED_SLIDING, -GRAVITY * FRICTION_SLIDING / np.cos(ANGLE if profile == "groove" else 0.0)
        if profile == "slope":
            normal, direction = normal_slope, direction_downhill
            speed_init, acc = 0.0, GRAVITY * (np.sin(ANGLE) - FRICTION_SLIDING * np.cos(ANGLE))
        dist = DT * (speed_init + acc * DT * steps).sum()
        quat_delta = gu.transform_quat_by_quat(tensor_to_array(box.get_quat()), gu.inv_quat(quat))
        # The soft contact deflects under the weight carried off center by the edge of the step
        rotation_tol, tangential_tol, normal_tol = (5e-3, 1e-4, 2e-4) if profile == "step" else (5e-4, 1e-5, 5e-5)
        assert_allclose(gu.quat_to_rotvec(quat_delta), 0.0, atol=rotation_tol)
        pos_delta = tensor_to_array(box.get_pos()) - pos
        dist_normal = pos_delta @ normal
        assert_allclose(pos_delta - dist_normal[:, None] * normal, dist * direction, atol=tangential_tol)
        assert_allclose(dist_normal, 0.0, atol=normal_tol)

    # The sphere rolls down the slope without slipping, at the acceleration 5/7 g sin(angle) of a solid sphere. It slips
    # on its soft contact by a few millimeters over the distance rolled, as it does on a tilted plane, and settles on
    # its single contact as in test_geoms_on_face_or_edge_rest.
    dist_rolling = DT * (5.0 / 7.0 * GRAVITY * np.sin(ANGLE) * DT * steps).sum()
    rotvec_rolled = np.tile(dist_rolling / SPHERE_RADIUS * np.cross(normal_slope, direction_downhill), (4, 1))
    quat_rolled = gu.transform_quat_by_quat(sphere_quat, gu.rotvec_to_quat(rotvec_rolled))
    quat_delta = gu.transform_quat_by_quat(tensor_to_array(sphere.get_quat()), gu.inv_quat(quat_rolled))
    assert_allclose(gu.quat_to_rotvec(quat_delta), 0.0, atol=1e-1)
    pos_delta = tensor_to_array(sphere.get_pos()) - sphere_pos
    dist_normal = pos_delta @ normal_slope
    assert_allclose(pos_delta - dist_normal[:, None] * normal_slope, dist_rolling * direction_downhill, atol=5e-3)
    assert_allclose(dist_normal, 0.0, atol=5e-4)


@pytest.mark.required
def test_multicontact_sphere_vs_terrain(show_viewer, tol):
    GRID_N = 13
    APEX_IDX = GRID_N // 2
    VERTICAL_SCALE = 0.04
    CELL_SIZE = 0.05
    SPHERE_RADIUS = 0.1

    ii, jj = np.meshgrid(np.arange(GRID_N), np.arange(GRID_N), indexing="ij")
    hf = (np.abs(ii - APEX_IDX) + np.abs(jj - APEX_IDX)).astype(np.int16)
    terrain_pos = (-APEX_IDX * CELL_SIZE, -APEX_IDX * CELL_SIZE, 0.0)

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
            height_field=terrain.SampledHeightField(heights=VERTICAL_SCALE * hf),
            cell_size=CELL_SIZE,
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
    assert_allclose(pos_final[:2], 0.0, tol=2.0 * CELL_SIZE)
    assert SPHERE_RADIUS < pos_final[2] < APEX_IDX * VERTICAL_SCALE + SPHERE_RADIUS

    vel_final = sphere.get_dofs_velocity()
    assert_allclose(vel_final, 0.0, tol=1e-5)
