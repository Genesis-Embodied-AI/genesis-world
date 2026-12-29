import itertools
import os

import numpy as np
import pytest
import torch
import trimesh

import igl

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.mesh as mu
import genesis.utils.terrain as tu
from genesis.options import terrain
from genesis.utils.assets import get_asset_path
from genesis.utils.misc import tensor_to_array

from ..utils.assertions import assert_allclose, assert_equal
from ..utils.collision import get_terrain_contacts_quality
from ..utils.meshes import build_random_convex_mesh, build_random_cylinder_mesh


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(gs.gpu, marks=pytest.mark.required),
        gs.cpu,  # This test takes too much time of CPU (~1000s)
    ],
)
@pytest.mark.parametrize("geom_mode", ["primitive", "minimal", "dense"])
def test_generation(geom_mode, show_viewer):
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
    terrain_entity = scene.add_entity(
        gs.morphs.Terrain(**terrain_kwargs),
    )
    # The cube comes as a primitive, as the mesh of its corners, or as a mesh with hundreds of vertices at random
    # places, as that of a scanned object
    obj_mesh = trimesh.creation.box(extents=(OBJ_SIZE,) * 3)
    if geom_mode == "dense":
        obj_mesh = build_random_convex_mesh(obj_mesh, n_verts=400)
    obj = scene.add_entity(
        morph=(
            gs.morphs.Box(
                size=(OBJ_SIZE,) * 3,
                pos=(1.0, 1.0, 1.0),
            )
            if geom_mode == "primitive"
            else gs.morphs.MeshSet(
                files=(obj_mesh,),
                pos=(1.0, 1.0, 1.0),
                decimate=False,
            )
        ),
        surface=gs.surfaces.Default(
            color=(1.0, 0.0, 0.0, 1.0),
        ),
    )
    # Spread objects across the entire field, except over the gaps between the stepping stones that would swallow them
    obj_pos_1d = torch.linspace(OBJ_SIZE / 2, TERRAIN_SIZE - OBJ_SIZE / 2, NUM_OBJ_SQRT)
    obj_pos_init_rel = torch.cartesian_prod(*(obj_pos_1d,) * 2, torch.tensor((OBJ_HEIGHT_INIT,)))
    cells_idx = np.floor(tensor_to_array(obj_pos_init_rel[:, :2]) / terrain_kwargs["cell_size"]).astype(gs.np_int)
    cells_corners = [terrain_entity.heights[tuple((cells_idx + corner).T)] for corner in np.ndindex(2, 2)]
    is_over_gap = np.min(cells_corners, axis=0) < -1.0
    assert is_over_gap.any()
    obj_pos_init_rel = obj_pos_init_rel[torch.from_numpy(~is_over_gap)]
    scene.build(n_envs=len(obj_pos_init_rel))
    obj.set_pos(obj_pos_init_rel + torch.tensor(TERRAIN_OFFSET))

    # Drop the objects and simulate until they rest, a cube dropped on the ramp tumbling down to its foot
    for _ in range(900):
        scene.step()

    # Check that objects are not moving anymore
    assert_allclose(obj.get_vel(), 0.0, tol=0.1)

    # Check that the terrain has the expected size
    terrain_min_corner, terrain_max_corner = tensor_to_array(terrain_entity.geoms[0].get_AABB()) - TERRAIN_OFFSET
    assert_allclose(terrain_min_corner[:2], 0.0, tol=gs.EPS)
    assert_allclose(terrain_max_corner[:2], TERRAIN_SIZE, tol=gs.EPS)
    # The collision geom spans the sampled heights, the bottom of the stone gaps included, up to the single precision of
    # its vertices
    assert_allclose(terrain_min_corner[2], terrain_entity.heights.min(), tol=5e-8)
    assert_allclose(terrain_max_corner[2], terrain_entity.heights.max(), tol=5e-8)
    assert terrain_entity.heights.min() < -1.0
    # The samples inside the stepping stones tile, its borders shared with the neighbouring tiles left out
    stones_samples = slice(3 * SUBTERRAIN_GRID_SIZE + 1, 4 * SUBTERRAIN_GRID_SIZE)
    assert terrain_entity.heights[stones_samples, stones_samples].max() <= terrain.SteppingStones().max_height

    # Check that all objects are in contact with the terrain
    obj_pos = tensor_to_array(obj.get_pos()) - TERRAIN_OFFSET
    terrain_mesh = terrain_entity.geoms[0].mesh
    signed_distance, *_ = igl.signed_distance(obj_pos, terrain_mesh.verts, terrain_mesh.faces)
    assert (signed_distance > 0.0).all()
    assert (signed_distance < 2 * OBJ_SIZE).all()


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
            seed=1,
        )
    )
    heights = terrain_entity.heights
    platform = heights[5:7, 5:7]

    # The obstacles rise or sink by 'max_height' or half of it
    assert_equal(heights.max(), 1.0)
    assert_equal(heights.min(), -1.0)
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
        gs.morphs.Terrain(
            pos=(2.0, -1.0, 0.3),
            quat=quat_yaw,
            batch_fixed_verts=True,
            cell_size=0.5,
            height_field=terrain.SampledHeightField(heights=0.1 * height_field),
        ),
    )
    visual_terrain = scene.add_entity(
        gs.morphs.Terrain(
            pos=(30.0, 40.0, 3.0),
            quat=gu.xyz_to_quat(np.array((0.0, 0.0, 37.0)), degrees=True),
            collision=False,
            cell_size=0.25,
            height_field=terrain.SampledHeightField(heights=0.01 * np.add.outer(np.arange(3), 2 * np.arange(3))),
        ),
    )
    scene.add_entity(
        gs.morphs.Box(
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
        spacing: float = 0.7
        height: float = 0.08

        def sample(self, grid, rng):
            return self.height * np.sin(2.0 * np.pi * grid.x / self.spacing)

    class Row(terrain.HeightField):
        def sample(self, grid, rng):
            return np.zeros((1, grid.x.shape[1]))

    scene = gs.Scene(
        show_viewer=show_viewer,
    )
    # The coarse grid of the last random uniform terrain holds 2 x 3 heights, interpolated by a line and a parabola
    random_uniform_coarse = terrain.RandomUniform(min_height=0.5, max_height=0.5, step=0.5, downsampled_scale=5.0)
    heights_slope = np.flipud(np.linspace(0.0, 1.0, 49)[:, None].repeat(25, axis=1))
    terrains = [
        scene.add_entity(
            gs.morphs.Terrain(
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
                (terrain.TiledHeightField(((terrain.Flat(),), (terrain.RandomUniform(),))), (24.0, 12.0), 0),
                (terrain.TiledHeightField(((terrain.RandomUniform(),), (terrain.RandomUniform(),))), (24.0, 12.0), 0),
                (terrain.RandomUniform(), (12.0, 12.0), None),
                (terrain.RandomUniform(), (12.0, 12.0), None),
                (terrain.Sloped(slope=0.5), (12.0, 6.0), 0),
                (terrain.PyramidSloped(slope=0.1, platform_size=0.0), (12.0, 12.0), 0),
                (terrain.PyramidStairs(step_width=0.75, step_height=0.1, platform_size=4.0), (12.0, 12.0), 0),
                (terrain.Stairs(step_width=0.6, step_height=0.1), (12.0, 6.0), 0),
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
        heights_random_second_tile,
        heights_random_repeat,
        heights_unseeded_0,
        heights_unseeded_1,
        heights_sloped,
        heights_pyramid,
        heights_pyramid_stairs,
        heights_stairs,
    ) = (terrain_entity.heights for terrain_entity in terrains)
    # Each tile samples its own grid, the second one starting at x = 0 where the first one ends
    assert_equal(heights_wave_ridges[:48], 2.0 * heights_wave[:48])
    x_ridges = 0.25 * np.arange(49)[:, None]
    assert_allclose(heights_wave_ridges[49:], 0.08 * np.sin(2.0 * np.pi * x_ridges[1:] / 0.7), tol=1e-6)
    # The border the tiles share takes the higher of the end of the wave and the start of the ridges, at zero height
    heights_wave_end = 0.1 * (np.sin(4.0 * np.pi * 48 / 49) + np.cos(4.0 * np.pi * np.arange(49) / 49))
    assert_allclose(heights_wave_ridges[48], np.maximum(heights_wave_end, 0.0), tol=1e-6)
    # Each tile draws from its own random stream, which the seed decides and the other tiles leave unchanged
    assert (np.abs(heights_random_0[1:48] - heights_random_0[49:96]) > gs.EPS).any()
    assert (np.abs(heights_random_0 - heights_random_1) > gs.EPS).any()
    assert_equal(heights_random_repeat, heights_random_0)
    assert_equal(heights_random_second_tile[49:], heights_random_0[49:])
    assert (np.abs(heights_unseeded_0 - heights_unseeded_1) > gs.EPS).any()
    # The slopes and the stairs climb along x, the pyramids from every border
    x_samples = 0.25 * np.arange(49)
    assert_allclose(heights_sloped, 0.5 * x_samples[:, None], tol=1e-6)
    to_border = np.minimum(np.arange(49), 48 - np.arange(49))
    assert_allclose(heights_pyramid, 0.1 * 0.25 * 24.5 * np.outer(to_border, to_border) / 24**2, tol=1e-6)
    # The steps stop once the platform is at most 4 m wide, after 6 steps of 3 samples on each side
    n_steps_border = np.minimum(np.minimum.outer(to_border, to_border) // 3, 6)
    assert_allclose(heights_pyramid_stairs, 0.1 * n_steps_border, tol=1e-6)
    # A step of 0.6 m holds 2 whole cells, and the last sample is past the last whole step
    heights_steps = np.where(np.arange(49) < 48, 0.1 * (np.arange(49) // 2 + 1), 0.0)
    assert_allclose(heights_stairs, np.broadcast_to(heights_steps[:, None], (49, 25)), tol=1e-6)
    # The stones rise or sink by up to 'max_height', and the gaps between them sit at the depth of the holes
    is_gap = np.abs(heights_stones + 10.0) < gs.EPS
    assert is_gap.any()
    assert (np.abs(heights_stones[~is_gap]) < 0.2 + gs.EPS).all()
    # A platform wider than the terrain flattens all of it
    assert_equal(heights_platform, 0.0)
    assert_allclose(heights_random_coarse, 0.5, tol=gs.EPS)
    assert_equal(heights_no_obstacles, 0.0)
    assert_equal(heights_obstacles_platform, 0.0)
    assert_equal(heights_no_octaves, 0.0)
    assert_equal(heights_stones_platform, 0.0)
    assert_allclose(heights_sampled, heights_slope, tol=gs.EPS)

    # A size of single precision is a multiple of the cell size up to its own rounding, whatever the number of cells
    assert gs.morphs.Terrain(size=(float(np.float32(7.2)), 7.2), cell_size=0.1).grid.x.shape == (73, 73)
    # Lengths that are exact multiples of the cell size lose no sample to rounding, 0.7 / 0.1 and 0.3 / 0.1 being just
    # below 7 and 3
    morph_fine = gs.morphs.Terrain(
        size=(0.7, 0.7),
        cell_size=0.1,
        height_field=terrain.Stairs(step_width=0.3, step_height=0.1),
    )
    _, _, heights_fine = tu.parse_terrain(morph_fine, gs.surfaces.Default())
    assert_allclose(heights_fine[:, 0], (0.1, 0.1, 0.1, 0.2, 0.2, 0.2, 0.0, 0.0), tol=1e-6)
    # The top height is drawable, 1.2 / 0.05 being just below 24
    morph_top = gs.morphs.Terrain(
        size=(60.0, 60.0),
        height_field=terrain.RandomUniform(min_height=0.0, max_height=1.2, step=0.05, downsampled_scale=0.25),
    )
    _, _, heights_top = tu.parse_terrain(morph_top, gs.surfaces.Default())
    assert_allclose(heights_top.max(), 1.2, tol=1e-5)

    # The deprecated arguments give the surface of the options that replace them
    for kwargs_deprecated, kwargs in (
        (dict(horizontal_scale=0.5, height_field=np.full((5, 7), 3.0)), dict(cell_size=0.5, height=0.015)),
        (dict(vertical_scale=0.1, height_field=np.full((5, 7), 3.0)), dict(cell_size=0.25, height=0.3)),
    ):
        morph = gs.morphs.Terrain(**kwargs_deprecated)
        assert_allclose(morph.cell_size, kwargs["cell_size"], tol=gs.EPS)
        _, _, heights = tu.parse_terrain(morph, gs.surfaces.Default())
        assert_allclose(heights, np.full((5, 7), kwargs["height"]), tol=1e-6)
    morph_subterrains = gs.morphs.Terrain(
        n_subterrains=(1, 2),
        subterrain_size=(6.0, 6.0),
        subterrain_types=[["wave_terrain", "random_uniform_terrain"]],
        subterrain_parameters={
            "wave_terrain": {"amplitude": 0.2},
            "random_uniform_terrain": {"downsampled_scale": None},
        },
    )
    morph_tiles = gs.morphs.Terrain(
        size=(6.0, 12.0),
        height_field=terrain.TiledHeightField(
            ((terrain.Wave(amplitude=0.2), terrain.RandomUniform(downsampled_scale=0.25)),)
        ),
    )
    _, _, heights_subterrains = tu.parse_terrain(morph_subterrains, gs.surfaces.Default())
    _, _, heights_tiles = tu.parse_terrain(morph_tiles, gs.surfaces.Default())
    assert_equal(heights_subterrains, heights_tiles)

    with pytest.raises(gs.GenesisException, match="no multiple of 'cell_size'"):
        gs.morphs.Terrain(size=(10.1, 10.0))
    with pytest.raises(gs.GenesisException, match="differ in shape from the grid"):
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
    with pytest.raises(gs.GenesisException, match="less than the cell size"):
        gs.morphs.Terrain(height_field=terrain.DiscreteObstacles(min_size=0.1, max_size=0.2))
    with pytest.raises(gs.GenesisException, match="less than the cell size"):
        gs.morphs.Terrain(height_field=terrain.TiledHeightField(((terrain.Stairs(step_width=0.1),),)))
    with pytest.raises(gs.GenesisException, match="at least two samples"):
        terrain.SampledHeightField(heights=np.zeros((1, 5)))
    with pytest.raises(gs.GenesisException, match="not finite"):
        terrain.SampledHeightField(heights=np.full((5, 5), np.nan))
    with pytest.raises(gs.GenesisException, match="positive and finite"):
        gs.morphs.Terrain(height_field=np.zeros((5, 5)), vertical_scale=0.0)
    for name, match in (("amplitud", "amplitud"), ("platform_size", "does not take 'platform_size'")):
        with pytest.raises(gs.GenesisException, match=match):
            gs.morphs.Terrain(subterrain_types="wave_terrain", subterrain_parameters={"wave_terrain": {name: 1.0}})
    for height_field in (Row(), terrain.TiledHeightField(((Row(),),))):
        with pytest.raises(gs.GenesisException, match="sampled heights of shape"):
            tu.parse_terrain(gs.morphs.Terrain(height_field=height_field), gs.surfaces.Default())
    with pytest.raises(gs.GenesisException, match="do not split into 3 tiles"):
        gs.morphs.Terrain(
            height_field=terrain.TiledHeightField(((terrain.Wave(), terrain.Wave(), terrain.Wave()),)), size=(12.0, 4.0)
        )


def test_mesh_to_heightfield(asset_tmp_path, show_viewer):
    cell_size = 2.0
    path_terrain = get_asset_path("meshes/terrain_45.obj")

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
        gs.morphs.Terrain(
            cell_size=cell_size,
            height_field=terrain.SampledHeightField(heights=hf_terrain),
            pos=translation,
        ),
    )
    ball = scene.add_entity(
        gs.morphs.Sphere(
            radius=1,
            pos=(10, 15, 7),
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
        (0.02, ("step", "rails")),
    ],
)
@pytest.mark.parametrize("geom_mode", ["primitive", "minimal", "dense"])
def test_geoms_on_face_or_edge_rest(cell_size, profiles, geom_mode, precision, show_viewer):
    BOX_SIZE = (0.12, 0.06, 0.025)
    CYLINDER_RADIUS = 0.04
    CYLINDER_HEIGHT = 0.03
    SPHERE_RADIUS = 0.04
    ANGLE = np.deg2rad(15.0)
    STEP_HEIGHT = 0.05
    STEP_OVERHANG = 0.01
    RAIL_HEIGHT = 0.01
    BAND_WIDTH = 5.0
    CUBE_SIZE = 0.06
    BURIED_TILT = np.deg2rad(54.7)
    BURIED_TIMECONST = 0.1
    N_STEPS = 100
    N_STEPS_MEASURE = 10
    COVERAGE_MIN = 0.5
    SUPPORT_MIN = 0.65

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

    scene = gs.Scene(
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
    terrain_entity = scene.add_entity(
        gs.morphs.Terrain(
            pos=(samples_x[0], terrain_y, 0.0),
            cell_size=cell_size,
            height_field=terrain.SampledHeightField(heights=height_field),
        ),
    )
    # The box, the cylinders and the buried boxes come as primitives, as meshes with the fewest vertices that describe
    # them, or as meshes with hundreds of vertices at random places, as those of a scanned object, the hexagonal prism
    # as a mesh in every case. The prism has two of its sides along the y axis.
    is_primitive = geom_mode == "primitive"
    box_mesh = trimesh.creation.box(extents=BOX_SIZE)
    prism_mesh = trimesh.creation.cylinder(radius=CYLINDER_RADIUS, height=CYLINDER_HEIGHT, sections=6)
    prism_mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 6.0, (0.0, 0.0, 1.0)))
    cube_mesh = trimesh.creation.box(extents=(CUBE_SIZE,) * 3)
    if geom_mode == "dense":
        box_mesh, prism_mesh, cube_mesh = (
            build_random_convex_mesh(mesh, n_verts=400) for mesh in (box_mesh, prism_mesh, cube_mesh)
        )
    prism_half_width = CYLINDER_RADIUS * np.cos(np.pi / 6.0)
    # A side of every mesh cylinder lies under the lying one and faces each face of the groove, rather than an edge on
    # which they would balance, its sides lying at the radius of the primitives. The minimal ones are turned by half a
    # section for it (see build_random_cylinder_mesh for the dense ones).
    cylinders_size = ((CYLINDER_RADIUS, CYLINDER_HEIGHT), (0.5 * CYLINDER_RADIUS, 4.0 * CYLINDER_HEIGHT))
    if geom_mode == "dense":
        cylinder_mesh, long_mesh = (
            build_random_cylinder_mesh(radius, height, n_verts=400) for radius, height in cylinders_size
        )
    else:
        radius_scale = 1.0 / np.cos(np.pi / 16)
        cylinder_mesh, long_mesh = (
            trimesh.creation.cylinder(radius=radius_scale * radius, height=height, sections=16)
            for radius, height in cylinders_size
        )
        for mesh in (cylinder_mesh, long_mesh):
            mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 16, (0.0, 0.0, 1.0)))
    quat_identity = gu.identity_quat()
    quat_lying = gu.rotvec_to_quat(np.array([0.0, 0.5 * np.pi, 0.0]))

    # Every geom comes with its half height along the normal of a face, the height of its lowest point above the crease
    # of the groove it bridges, the boxes, the capsule and the lying cylinder along their length, its orientation,
    # whether each env turns it about the vertical, and what it rests on: a face of its base, a round face, or a line or
    # a point of its curved base. A round end rests on each face of the groove at the point of the face its normal
    # reaches.
    entities = []
    for profile, band_y in zip(profiles, bands_y):
        box = scene.add_entity(
            morph=(
                gs.morphs.Box(
                    size=BOX_SIZE,
                )
                if is_primitive
                else gs.morphs.MeshSet(
                    files=(box_mesh,),
                    decimate=False,
                )
            ),
            visualize_contact=True,
        )
        box_half_height, box_bottom = 0.5 * BOX_SIZE[2], tan_angle * 0.5 * BOX_SIZE[0]
        entities.append((box, profile, band_y - 1.2, box_half_height, box_bottom, quat_identity, True, "face"))
        capsule = scene.add_entity(
            morph=gs.morphs.Capsule(
                height=0.2,
                radius=0.03,
            ),
            visualize_contact=True,
        )
        capsule_radius, capsule_half_length = capsule.geoms[0].data[0], 0.5 * capsule.geoms[0].data[1]
        capsule_bottom = tan_angle * capsule_half_length + capsule_radius / np.cos(ANGLE) - capsule_radius
        entities.append((capsule, profile, band_y - 0.8, capsule_radius, capsule_bottom, quat_lying, False, "line"))
        cylinder = scene.add_entity(
            morph=(
                gs.morphs.Cylinder(
                    radius=CYLINDER_RADIUS,
                    height=CYLINDER_HEIGHT,
                )
                if is_primitive
                else gs.morphs.MeshSet(
                    decimate=False,
                    files=(cylinder_mesh,),
                )
            ),
            visualize_contact=True,
        )
        cylinder_half_height, cylinder_bottom = 0.5 * CYLINDER_HEIGHT, tan_angle * CYLINDER_RADIUS
        entities.append(
            (cylinder, profile, band_y - 0.4, cylinder_half_height, cylinder_bottom, quat_identity, True, "round")
        )
        lying_cylinder = scene.add_entity(
            morph=(
                gs.morphs.Cylinder(
                    radius=0.5 * CYLINDER_RADIUS,
                    height=4.0 * CYLINDER_HEIGHT,
                )
                if is_primitive
                else gs.morphs.MeshSet(
                    decimate=False,
                    files=(long_mesh,),
                )
            ),
            visualize_contact=True,
        )
        lying_half_height, lying_bottom = 0.5 * CYLINDER_RADIUS, tan_angle * 2.0 * CYLINDER_HEIGHT
        entities.append((lying_cylinder, profile, band_y, lying_half_height, lying_bottom, quat_lying, False, "line"))
        # The same cylinder standing on its end, its center of mass high over a narrow base, which reaches the edges of
        # the rails alone
        if profile != "rails":
            standing_cylinder = scene.add_entity(
                morph=(
                    gs.morphs.Cylinder(
                        radius=0.5 * CYLINDER_RADIUS,
                        height=4.0 * CYLINDER_HEIGHT,
                    )
                    if is_primitive
                    else gs.morphs.MeshSet(
                        decimate=False,
                        files=(long_mesh,),
                    )
                ),
                visualize_contact=True,
            )
            standing_half_height, standing_bottom = 2.0 * CYLINDER_HEIGHT, tan_angle * 0.5 * CYLINDER_RADIUS
            entities.append(
                (
                    standing_cylinder,
                    profile,
                    band_y - 1.6,
                    standing_half_height,
                    standing_bottom,
                    quat_identity,
                    True,
                    "round",
                )
            )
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
                morph=gs.morphs.Ellipsoid(
                    radii=(0.05, 0.05, 0.02),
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
    # A cube sunk halfway into the flat band, tilted about a horizontal axis along none of its edges so that a corner
    # reaches far deeper than the rest of the part of it under the ground, and the same cube resting on a face
    cubes = []
    if "flat" in profiles:
        for _ in range(2):
            cube = scene.add_entity(
                morph=(
                    gs.morphs.Box(
                        size=(CUBE_SIZE,) * 3,
                    )
                    if is_primitive
                    else gs.morphs.MeshSet(
                        files=(cube_mesh,),
                        decimate=False,
                    )
                ),
                visualize_contact=True,
            )
            cubes.append(cube)
    scene.build(n_envs=4)

    # Each env places the geoms differently, at yaws of 0 and 45 deg, and along x except in the groove, which the geoms
    # bridge unturned, and over the rails, which they bridge at their center. On the step, they overhang the edge with
    # their center of mass over the tread. They start 0.1 mm deep in the ground, so that every face they rest on catches
    # them on the first step whatever the rounding.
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
    # The buried cube starts with its center on the ground, and the other cube 0.1 mm deep on a face. Both respond
    # softly to their contacts, so that the buried cube rises back slowly from deep under the ground.
    quat_buried = gu.rotvec_to_quat(BURIED_TILT * np.array([np.cos(np.pi / 6.0), np.sin(np.pi / 6.0), 0.0]))
    cubes_quat = (gu.transform_quat_by_quat(np.tile(quat_buried, (4, 1)), quats_yaw), quats_yaw)
    for cube, y, z, quats in zip(cubes, (1.6, 1.4), (0.0, 0.5 * CUBE_SIZE - 1e-4), cubes_quat):
        cube.set_pos(np.stack((offsets_x, bands_y[0] + y + offsets_y, np.full(4, z)), axis=-1))
        cube.set_quat(quats)
        cube.geoms[0].set_sol_params((BURIED_TIMECONST, *tensor_to_array(cube.geoms[0].get_sol_params())[1:]))
    cube_corners = 0.5 * CUBE_SIZE * np.array(list(itertools.product((-1.0, 1.0), repeat=3)))
    buried_top_min = np.full(4, np.inf)

    # The geoms settle within the first half of the steps, then stay at rest. The contacts of each step are those of the
    # pose before it, which the coverage and the support of their patches are measured against, every few steps since
    # the measure samples the whole surface of every geom.
    vels_max = [torch.zeros_like(entity.get_dofs_velocity()) for entity, *_ in entities]
    coverages_min = [np.ones(4) for _ in entities]
    supports_min = [np.ones(4) for _ in entities]
    for i_step in range(N_STEPS):
        is_resting = i_step >= N_STEPS // 2
        is_measured = is_resting and i_step % N_STEPS_MEASURE == 0
        if is_measured:
            entities_verts = [entity.get_verts() for entity, *_ in entities]
        scene.step()
        if is_resting:
            for vel_max, (entity, *_) in zip(vels_max, entities):
                torch.maximum(vel_max, entity.get_dofs_velocity().abs(), out=vel_max)
        if is_measured:
            for coverage_min, support_min, (entity, *_), verts in zip(
                coverages_min, supports_min, entities, entities_verts
            ):
                coverage, support = get_terrain_contacts_quality(entity, terrain_entity, verts)
                np.minimum(coverage_min, coverage, out=coverage_min)
                np.minimum(support_min, support, out=support_min)
        if cubes:
            buried_rot = gu.quat_to_R(tensor_to_array(cubes[0].get_quat()))
            buried_top = tensor_to_array(cubes[0].get_pos())[:, 2] + (buried_rot[:, 2] @ cube_corners.T).max(axis=-1)
            np.minimum(buried_top_min, buried_top, out=buried_top_min)

    # Every geom stays at rest: the slope is below its friction coefficient, the groove wedges it, or the tread holds
    # its center of mass. It sinks to the penetration at which the soft contact carries its weight, still sinking in the
    # second half of the steps.
    for (entity, profile, *_, contact_kind), pos, quat, vel_max, coverage_min, support_min in zip(
        entities, entities_pos, entities_quat, vels_max, coverages_min, supports_min
    ):
        # The contacts of every patch hold the load of the part of the geom pressed into its face of the terrain nearly
        # as well as any as many points could, and span a fair share of it
        assert (coverage_min > COVERAGE_MIN).all()
        assert (support_min > SUPPORT_MIN).all()
        # A geom settles at a pose of its own where its base meets the terrain at several places, as it does on planes,
        # the most for a base whose vertices lie at random places or a round face, whose rim offers patch corners as
        # good as each other. The soft contact lets it creep down a slope under the share of its weight along the face,
        # as on a tilted plane, and the weight carried off center by the edge of a step tilts it. Its contacts may
        # switch between the corners of its patches as it settles, which jolts it slightly.
        is_round = contact_kind == "round"
        if profile == "slope":
            rotation_tol, tangential_tol = (5e-2, 5e-3) if is_round else (1e-2, 5e-3)
        elif profile == "step":
            rotation_tol, tangential_tol = (5e-3, 5e-4) if is_round else (1e-2, 5e-4)
        else:
            rotation_tol, tangential_tol = (5e-2, 2e-3) if is_round else (5e-2, 1e-3)
        # The soft contact lets a geom sink least on a face of its base, more on a line, a point or a round face
        settling_tol = 1e-4 if contact_kind == "face" else 5e-4
        normal = np.array((-np.sin(ANGLE), 0.0, np.cos(ANGLE)) if profile == "slope" else (0.0, 0.0, 1.0))
        quat_delta = gu.transform_quat_by_quat(tensor_to_array(entity.get_quat()), gu.inv_quat(quat))
        assert_allclose(gu.quat_to_rotvec(quat_delta), 0.0, atol=rotation_tol)
        pos_delta = tensor_to_array(entity.get_pos()) - pos
        dist_normal = pos_delta @ normal
        assert_allclose(pos_delta - dist_normal[:, None] * normal, 0.0, atol=tangential_tol)
        assert_allclose(dist_normal, 0.0, atol=settling_tol)
        assert_allclose(vel_max[:, 3:], 0.0, atol=8e-2)
        assert_allclose(vel_max[:, :3], 0.0, atol=5e-3)

    # The buried cube rises back to rest on a face without ever sinking under the ground, as the other cube rests
    if cubes:
        buried_rot = gu.quat_to_R(tensor_to_array(cubes[0].get_quat()))
        assert (buried_top_min > 0.0).all()
        assert_allclose(np.sort(np.abs(buried_rot[:, 2]), axis=-1)[:, :2], 0.0, atol=1e-2)
        assert_allclose(cubes[0].get_dofs_velocity()[:, 3:], 0.0, atol=8e-2)
        assert_allclose(cubes[0].get_dofs_velocity()[:, :3], 0.0, atol=5e-3)
        assert_allclose(cubes[0].get_pos()[..., 2], cubes[1].get_pos()[..., 2], atol=1e-4)


@pytest.mark.required
@pytest.mark.parametrize("geom_mode", ["minimal", "dense"])
def test_pyramid_corner_rest(geom_mode, show_viewer):
    CELL_SIZE = 0.01
    WALL_SLOPE = 2.0
    WALL_HEIGHT = 0.05
    PYRAMID_HEIGHT = 0.04
    FLOOR_HALF_WIDTH = 0.03
    CLEARANCE = 0.002
    FRICTION = 0.1
    GRAVITY = (2.0, -2.0, -9.81)
    N_STEPS = 80

    # A floor meets two walls rising at the slope of the sides of an inverted truncated square pyramid, past
    # x = FLOOR_HALF_WIDTH and y = -FLOOR_HALF_WIDTH, along a crease that follows the diagonal along which the cells of
    # the height field are cut. The walls rise higher than the pyramid, so that its sides lie against them whole.
    samples = CELL_SIZE * np.arange(-10, 11)
    height_field = np.clip(
        WALL_SLOPE * np.maximum(samples[:, None] - FLOOR_HALF_WIDTH, -samples[None, :] - FLOOR_HALF_WIDTH),
        0.0,
        WALL_HEIGHT,
    )
    half_width_bottom = FLOOR_HALF_WIDTH - CLEARANCE
    half_width_top = half_width_bottom + PYRAMID_HEIGHT / WALL_SLOPE
    pyramid_verts = [
        (sign_x * half_width, sign_y * half_width, z)
        for half_width, z in ((half_width_bottom, -0.5 * PYRAMID_HEIGHT), (half_width_top, 0.5 * PYRAMID_HEIGHT))
        for sign_x, sign_y in itertools.product((-1.0, 1.0), repeat=2)
    ]
    # The pyramid comes as the mesh of its corners, or as a mesh with hundreds of vertices at random places, as that of
    # a scanned object
    pyramid_mesh = trimesh.convex.convex_hull(pyramid_verts)
    if geom_mode == "dense":
        pyramid_mesh = build_random_convex_mesh(pyramid_mesh, n_verts=400)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=GRAVITY,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(-0.15, 0.2, 0.15),
            camera_lookat=(0.0, 0.0, 0.0),
            camera_fov=40,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        show_viewer=show_viewer,
    )
    # A contact takes the larger friction coefficient of its two geoms, so both take the low one that lets the
    # pyramid slide into the corner
    scene.add_entity(
        gs.morphs.Terrain(
            pos=(samples[0], samples[0], 0.0),
            cell_size=CELL_SIZE,
            height_field=terrain.SampledHeightField(heights=height_field),
        ),
        material=gs.materials.Rigid(
            friction=FRICTION,
        ),
    )
    pyramid = scene.add_entity(
        morph=gs.morphs.MeshSet(
            decimate=False,
            files=(pyramid_mesh,),
            pos=(0.0, 0.0, 0.5 * PYRAMID_HEIGHT - 1e-4),
        ),
        material=gs.materials.Rigid(
            friction=FRICTION,
        ),
        visualize_contact=True,
    )
    scene.build(n_envs=2)
    pos_init = tensor_to_array(pyramid.get_pos())

    for _ in range(N_STEPS):
        scene.step()

    # The pyramid starts in the middle of the floor, its sides parallel to the walls a clearance away from them, and the
    # gravity tilted toward the corner pushes it there. It comes to rest against both walls and the floor, which hold it
    # along their own normals alone, faces bulging between their vertices stopping it short and lifting it, as flat
    # walls do.
    pos_delta = tensor_to_array(pyramid.get_pos()) - pos_init
    assert_allclose(pos_delta[:, :2], (CLEARANCE, -CLEARANCE), atol=2e-4)
    assert_allclose(pyramid.get_pos()[:, 2], 0.5 * PYRAMID_HEIGHT, atol=2e-4)
    assert_allclose(gu.quat_to_rotvec(tensor_to_array(pyramid.get_quat())), 0.0, atol=2e-3)
    assert_allclose(pyramid.get_dofs_velocity(), 0.0, atol=2e-2)


# FIXME: A cube leaning on its edge against a steep terrain face yaws at a few hundredths of rad/s under the soft
# contact, until it tips over after a few hundred steps.
@pytest.mark.xfail(strict=True)
def test_box_edge_wall_rest(show_viewer):
    CELL_SIZE = 2.0 / 15.0
    VERTICAL_SCALE = 0.05
    N_STEPS = 50

    # A ramp of 26 deg ends against a wall nearly 1 m high, its top rippled, in which a cube rests on one of its edges
    # along the ramp, a corner pressed against the wall
    height_field = np.array(
        [
            [-14.4375] * 7,
            [-15.75] * 7,
            [-17.0625] * 7,
            [-18.375] * 7,
            [1.0, 0.707107, 0.0, -0.707107, -1.0, -0.707107, 0.0],
            [1.707107, 1.414214, 0.707107, 0.0, -0.292893, 0.0, 0.707107],
            [2.0, 1.707107, 1.0, 0.292893, 0.0, 0.292893, 1.0],
        ]
    )
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.006,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(13.3, -3.0, -1.4),
            camera_lookat=(13.8, -2.5, -1.8),
            camera_fov=40,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Terrain(
            pos=(10.0 + 26.0 * CELL_SIZE, -10.0 + 53.0 * CELL_SIZE, -1.0),
            cell_size=CELL_SIZE,
            height_field=terrain.SampledHeightField(heights=VERTICAL_SCALE * height_field),
        ),
    )
    cube = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
        ),
        visualize_contact=True,
    )
    scene.build()
    cube.set_qpos([13.801114, -2.518307, -1.812984, 0.633163, -0.636772, 0.388216, 0.207159])

    for _ in range(N_STEPS):
        scene.step()

    # The cube stays at rest against the wall
    assert_allclose(cube.get_dofs_velocity(), 0.0, atol=5e-3)


@pytest.mark.required
@pytest.mark.parametrize("geom_mode", ["primitive", "minimal", "dense"])
@pytest.mark.parametrize("terrain_mode", ["minimal", "dense"])
def test_cylinder_trough_rest(geom_mode, terrain_mode, show_viewer):
    CYLINDER_RADIUS = 0.03
    CYLINDER_LENGTH = 0.12
    TROUGH_DEPTH = 0.5 * CYLINDER_RADIUS
    N_RIM_SAMPLES = 8
    GRAVITY = (2.0, 0.0, -9.81)
    PUSH_ANGLE_MAX = np.deg2rad(60.0)
    N_STEPS_SETTLE, N_STEPS_PUSH, N_STEPS_REST = 20, 60, 20

    # The trough is the polygon circumscribed to the cylinder across x, each facet tangent to it, so that the cylinder
    # rests on every facet at once, a few of them or many as the cells of the height field are wide or narrow. The
    # facets are built outward from the bottom one, whose tangency point is its middle, each next one tangent from the
    # end of the previous one, up to the depth of the trough, past which the ground is flat.
    cell_size = 0.01 if terrain_mode == "minimal" else 0.002
    tangency_x = 0.5 * cell_size
    tangency_z = -np.sqrt(CYLINDER_RADIUS**2 - tangency_x**2)
    profile_z = [
        tangency_z + tangency_x**2 / tangency_z,
        tangency_z + tangency_x * (cell_size - tangency_x) / -tangency_z,
    ]
    while profile_z[-1] < TROUGH_DEPTH - CYLINDER_RADIUS:
        vertex = np.array([cell_size * (len(profile_z) - 1), profile_z[-1]])
        dist_sqr = vertex @ vertex
        across = np.sqrt(dist_sqr - CYLINDER_RADIUS**2) * np.array([vertex[1], -vertex[0]])
        tangency = (CYLINDER_RADIUS**2 * vertex - CYLINDER_RADIUS * across) / dist_sqr
        profile_z.append(vertex[1] + (tangency[1] - vertex[1]) / (tangency[0] - vertex[0]) * cell_size)
    profile_z = np.concatenate((profile_z, np.full(N_RIM_SAMPLES, profile_z[-1])))
    profile_z = np.concatenate((profile_z[:0:-1], profile_z))
    samples_x = cell_size * (np.arange(len(profile_z)) - (len(profile_z) - 1) // 2)
    samples_y = cell_size * np.arange(-round(0.1 / cell_size), round(0.1 / cell_size) + 1)
    height_field = np.repeat(profile_z[:, None] - profile_z.min(), len(samples_y), axis=1)
    axis_z = -profile_z.min()

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=GRAVITY,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.15, -0.25, 0.15),
            camera_lookat=(0.0, 0.0, axis_z),
            camera_fov=40,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Terrain(
            pos=(samples_x[0], samples_y[0], 0.0),
            cell_size=cell_size,
            height_field=terrain.SampledHeightField(heights=height_field),
        ),
    )
    # The cylinder comes as a primitive, as the mesh of its 16 sections, or as a mesh with hundreds of vertices at
    # random places, as that of a scanned object, its axis along y
    if geom_mode == "dense":
        cylinder_mesh = build_random_cylinder_mesh(CYLINDER_RADIUS, CYLINDER_LENGTH, n_verts=400)
    else:
        cylinder_mesh = trimesh.creation.cylinder(radius=CYLINDER_RADIUS, height=CYLINDER_LENGTH, sections=16)
    cylinder = scene.add_entity(
        morph=(
            gs.morphs.Cylinder(
                radius=CYLINDER_RADIUS,
                height=CYLINDER_LENGTH,
            )
            if geom_mode == "primitive"
            else gs.morphs.MeshSet(
                decimate=False,
                files=(cylinder_mesh,),
            )
        ),
        visualize_contact=True,
    )
    scene.build(n_envs=2)
    cylinder.set_pos((0.0, 0.0, axis_z))
    cylinder.set_quat(gu.rotvec_to_quat(np.array([0.5 * np.pi, 0.0, 0.0])))
    quat_init = tensor_to_array(cylinder.get_quat())

    # The cylinder settles in the trough on many facets at once, its axis where the axis of the trough is, but for the
    # penetration of the soft contact along the gravity tilted across the trough, and without turning but about its
    # axis, which no contact force acts about
    for _ in range(N_STEPS_SETTLE):
        scene.step()
    pos_settled = tensor_to_array(cylinder.get_pos())
    quat_settled = tensor_to_array(cylinder.get_quat())
    quat_delta = gu.transform_quat_by_quat(quat_settled, gu.inv_quat(quat_init))
    assert_allclose(pos_settled, (0.0, 0.0, axis_z), atol=1e-3)
    assert_allclose(gu.quat_to_rotvec(quat_delta)[:, (0, 2)], 0.0, atol=2e-2)

    # A force 4.5 times its weight then pushes it, whose direction swings across the trough and whose point slides
    # along its axis, which presses it on facets of either side by either end, and which the soft contact gives way to
    push_magnitude = 4.5 * tensor_to_array(cylinder.get_mass()) * np.linalg.norm(GRAVITY)
    for i_push in range(N_STEPS_PUSH):
        phase = 2.0 * np.pi * i_push / N_STEPS_PUSH
        angle = PUSH_ANGLE_MAX * np.sin(phase)
        force = push_magnitude * np.array((np.sin(angle), 0.2 * np.sin(3.0 * phase), -np.cos(angle)))
        point_offset = np.array((0.0, 0.5 * CYLINDER_LENGTH * np.sin(2.0 * phase), 0.0))
        cylinder.base_link.apply_external_force(
            np.tile(force, (2, 1)), pos=tensor_to_array(cylinder.get_pos()) + point_offset
        )
        scene.step()

    # Left alone, it comes back to where it settled. The facets press it alike, so that the contacts switch between
    # them with the rounding, which keeps it moving slightly. A cylinder made of n sides turns about its axis freely in
    # a trough fitting its circle, its corners moving its axis by up to r * (1 - cos(pi / n)).
    for _ in range(N_STEPS_REST):
        scene.step()
    quat_delta = gu.transform_quat_by_quat(tensor_to_array(cylinder.get_quat()), gu.inv_quat(quat_settled))
    assert_allclose(cylinder.get_pos(), pos_settled, atol=1e-3)
    assert_allclose(gu.quat_to_rotvec(quat_delta), 0.0, atol=5e-2)
    assert_allclose(cylinder.get_dofs_velocity()[:, :3], 0.0, atol=2e-3)
    assert_allclose(cylinder.get_dofs_velocity()[:, 3:], 0.0, atol=5e-2)


@pytest.mark.required
@pytest.mark.parametrize("cell_size", [0.02, 1.0])
@pytest.mark.parametrize("geom_mode", ["primitive", "minimal", "dense"])
def test_contact_patch_quality(cell_size, geom_mode, show_viewer):
    BOX_SIZE = (0.12, 0.06, 0.025)
    CYLINDER_RADIUS = 0.04
    CYLINDER_HEIGHT = 0.03
    SAGS = (0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
    DEPTHS = (1e-6, 1e-5, 1e-4, 1e-3)
    COVERAGE_MIN = 0.5
    SUPPORT_MIN = 0.65

    # A box and a cylinder standing on its end, pressed into a flat terrain to a depth of their own in each env, as
    # primitives, as meshes with the fewest vertices that describe them, or as meshes with hundreds of vertices at
    # random places, as those of a scanned object, whose faces sag from flat to domed. The part of a geom under the
    # terrain is the whole face it rests on, or a disc around the middle of a domed face pressed less deep than it sags.
    sags = SAGS if geom_mode == "dense" else SAGS[:1]
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -0.8, 0.4),
            camera_lookat=(0.0, 0.0, 0.0),
            camera_fov=40,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        show_viewer=show_viewer,
    )
    n_cells = max(round(2.0 / cell_size), 1)
    terrain_entity = scene.add_entity(
        gs.morphs.Terrain(
            pos=(-1.0, -1.0, 0.0),
            cell_size=cell_size,
            height_field=terrain.SampledHeightField(heights=np.zeros((n_cells + 1, n_cells + 1))),
        ),
    )
    geoms = []
    for i_sag, sag in enumerate(sags):
        box_mesh = trimesh.creation.box(extents=BOX_SIZE)
        cylinder_mesh = trimesh.creation.cylinder(radius=CYLINDER_RADIUS, height=CYLINDER_HEIGHT, sections=16)
        if geom_mode == "dense":
            box_mesh = build_random_convex_mesh(box_mesh, n_verts=400, bulge=sag)
            cylinder_mesh = build_random_cylinder_mesh(CYLINDER_RADIUS, CYLINDER_HEIGHT, n_verts=400, bulge=sag)
        for i_shape, mesh in enumerate((box_mesh, cylinder_mesh)):
            pos = (0.2 * i_sag - 0.5, 0.2 * i_shape - 0.1, 0.5)
            if geom_mode == "primitive":
                morph = (
                    gs.morphs.Box(
                        size=BOX_SIZE,
                        pos=pos,
                    )
                    if i_shape == 0
                    else gs.morphs.Cylinder(
                        radius=CYLINDER_RADIUS,
                        height=CYLINDER_HEIGHT,
                        pos=pos,
                    )
                )
            else:
                morph = gs.morphs.MeshSet(
                    decimate=False,
                    files=(mesh,),
                    pos=pos,
                )
            geoms.append(
                scene.add_entity(
                    morph=morph,
                    visualize_contact=True,
                )
            )
    scene.build(n_envs=len(DEPTHS))
    for geom in geoms:
        verts_z_min = tensor_to_array(geom.get_verts())[..., 2].min(axis=-1)
        geom.set_pos(tensor_to_array(geom.get_pos()) - np.outer(verts_z_min + DEPTHS, (0.0, 0.0, 1.0)))

    # The contacts the step detects at the pose it starts from hold the load of the part of each geom under the terrain
    # nearly as well as any as many points could, and span a fair share of it, however deep it is pressed and however
    # much its face sags
    geoms_verts = [geom.get_verts() for geom in geoms]
    scene.step()
    for geom, verts in zip(geoms, geoms_verts):
        coverage, support = get_terrain_contacts_quality(geom, terrain_entity, verts)
        assert (coverage > COVERAGE_MIN).all()
        assert (support > SUPPORT_MIN).all()


@pytest.mark.required
@pytest.mark.parametrize("geom_mode", ["primitive", "minimal", "dense"])
def test_box_rough_terrain_rest(geom_mode, show_viewer):
    BOX_SIZE = (0.12, 0.06, 0.025)
    CELL_SIZE = 0.002
    SUBTERRAIN_SIZE = 0.2
    ROUGHNESS = (5e-4, 1e-3, 2e-3, 5e-3)
    WAVELENGTH_RANGE = (0.02, 0.05)
    N_WAVES = 8
    N_STEPS_SETTLE, N_STEPS_REST = 40, 30

    # Each sub-terrain is a dense ground of smooth random bumps, a sum of waves of a few centimeters whose crests reach
    # its roughness, the box spanning several of them so that it rests on the tops of a few bumps
    rng = np.random.default_rng(0)
    n_cells = round(SUBTERRAIN_SIZE / CELL_SIZE)
    samples = CELL_SIZE * np.arange(n_cells)
    grid = np.stack(np.meshgrid(samples, samples, indexing="ij"), axis=-1)
    subterrains_height = []
    for roughness in ROUGHNESS:
        directions_angle = rng.uniform(0.0, 2.0 * np.pi, N_WAVES)
        directions = np.stack((np.cos(directions_angle), np.sin(directions_angle)), axis=-1)
        wavenumbers = 2.0 * np.pi / rng.uniform(*WAVELENGTH_RANGE, N_WAVES)
        phases = rng.uniform(0.0, 2.0 * np.pi, N_WAVES)
        height = np.cos((grid @ directions.T) * wavenumbers + phases).sum(axis=-1)
        subterrains_height.append(roughness * height / np.abs(height).max())
    height_field = np.concatenate(subterrains_height, axis=0) - min(map(np.min, subterrains_height))

    # The box comes as a primitive, as the mesh of its corners, or as a mesh with hundreds of vertices at random places,
    # as that of a scanned object
    box_mesh = trimesh.creation.box(extents=BOX_SIZE)
    if geom_mode == "dense":
        box_mesh = build_random_convex_mesh(box_mesh, n_verts=400)

    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.4, -0.5, 0.3),
            camera_lookat=(0.4, 0.1, 0.0),
            camera_fov=40,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Terrain(
            cell_size=CELL_SIZE,
            height_field=terrain.SampledHeightField(heights=height_field),
        ),
    )
    # Each box starts level over the middle of its sub-terrain, touching the highest bump under it
    center = 0.5 * CELL_SIZE * (n_cells - 1)
    is_under = np.all(np.abs(grid - center) <= 0.5 * np.array(BOX_SIZE[:2]), axis=-1)
    boxes = []
    for i_sub in range(len(ROUGHNESS)):
        subterrain_height = height_field[i_sub * n_cells : (i_sub + 1) * n_cells]
        pos = (i_sub * SUBTERRAIN_SIZE + center, center, subterrain_height[is_under].max() + 0.5 * BOX_SIZE[2] - 1e-4)
        if geom_mode == "primitive":
            morph = gs.morphs.Box(
                size=BOX_SIZE,
                pos=pos,
            )
        else:
            morph = gs.morphs.MeshSet(
                decimate=False,
                files=(box_mesh,),
                pos=pos,
            )
        boxes.append(
            scene.add_entity(
                morph=morph,
                visualize_contact=True,
            )
        )
    scene.build(n_envs=2)

    for _ in range(N_STEPS_SETTLE):
        scene.step()
    boxes_pos = [tensor_to_array(box.get_pos()) for box in boxes]
    boxes_quat = [tensor_to_array(box.get_quat()) for box in boxes]
    for _ in range(N_STEPS_REST):
        scene.step()

    # A rigid box lands on the tops of a few bumps and stays there, however rough the ground is, whatever the meshes of
    # the box and of the ground. The soft contact lets it creep slowly about the tilted faces of the bumps it rests on,
    # and its contacts move between the faces of the bumps as it does, which jolts it slightly now and then.
    for box, pos, quat in zip(boxes, boxes_pos, boxes_quat):
        assert_allclose(box.get_pos(), pos, atol=1e-4)
        quat_delta = gu.transform_quat_by_quat(gu.inv_quat(quat), tensor_to_array(box.get_quat()))
        assert_allclose(gu.quat_to_rotvec(quat_delta), 0.0, atol=2e-3)
        assert_allclose(box.get_dofs_velocity(), 0.0, atol=8e-2)


@pytest.mark.required
@pytest.mark.parametrize("cell_size", [0.02, 1.0])
@pytest.mark.parametrize("geom_mode", ["primitive", "minimal", "dense"])
def test_slide_and_roll(cell_size, geom_mode, show_viewer):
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
        # Sliding friction would otherwise push the boxes off the ground
        rigid_options=gs.options.RigidOptions(
            contact_resolution=gs.contact_resolution.signorini,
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
        gs.morphs.Terrain(
            pos=(samples_x[0], 0.0, 0.0),
            cell_size=cell_size,
            height_field=terrain.SampledHeightField(heights=height_field),
        ),
        material=gs.materials.Rigid(
            friction=1e-2,
        ),
    )
    # The boxes come as primitives, as the meshes of their corners, or as meshes with hundreds of vertices at random
    # places, as those of a scanned object, while the sphere rolls on its curved surface alone
    box_mesh = trimesh.creation.box(extents=BOX_SIZE)
    if geom_mode == "dense":
        box_mesh = build_random_convex_mesh(box_mesh, n_verts=400)
    boxes = []
    for _ in profiles:
        box = scene.add_entity(
            morph=(
                gs.morphs.Box(
                    size=BOX_SIZE,
                )
                if geom_mode == "primitive"
                else gs.morphs.MeshSet(
                    files=(box_mesh,),
                    decimate=False,
                )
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
    # fast enough to slide over every step.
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
        rotation_tol, tangential_tol, normal_tol = (5e-3, 1e-4, 2e-4) if profile == "step" else (5e-4, 5e-5, 5e-5)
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
        gs.morphs.Terrain(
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
