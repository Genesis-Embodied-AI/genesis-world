import itertools
import sys

import numpy as np
import pytest
import torch
import trimesh

import av
import OpenGL.contextdata
from OpenGL.GL import GL_ARRAY_BUFFER, glBindBuffer, glGenBuffers, glGetBufferSubData

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.render_context import Arrows, CircularArrows, Frames, Lines, Points
from genesis.engine.solvers.fem_solver import FEMScopedRenderContext
from genesis.engine.state_change import StateChange
from genesis.options.sensors import RasterizerCameraOptions
from genesis.utils import set_random_seed
from genesis.utils.image_exporter import FrameImageExporter, as_grayscale_image
from genesis.utils.misc import tensor_to_array
from genesis.utils.video_encoder import VideoEncoder
from genesis.vis.rasterizer import OffscreenRenderer, Primitive

from ..conftest import IS_INTERACTIVE_VIEWER_AVAILABLE, SKIP_NO_VIEWER, TOL_SINGLE
from ..utils.assertions import assert_allclose, assert_equal, assert_pixel_match, rgb_array_to_png_bytes
from ..utils.misc import get_masks_mean_color, get_shown_color
from .conftest import RENDERER_TYPE, build_planes_scene


@pytest.mark.required
@pytest.mark.parametrize(
    "renderer_type",
    [
        RENDERER_TYPE.RASTERIZER,
        RENDERER_TYPE.RAYTRACER,
        RENDERER_TYPE.BATCHRENDER_RASTERIZER,
        RENDERER_TYPE.BATCHRENDER_RAYTRACER,
    ],
)
def test_render_api(show_viewer, renderer_type, renderer):
    IS_BATCHRENDER = renderer_type in (RENDERER_TYPE.BATCHRENDER_RASTERIZER, RENDERER_TYPE.BATCHRENDER_RAYTRACER)

    scene = gs.Scene(
        renderer=renderer,
        show_viewer=show_viewer,
        show_FPS=False,
    )
    if IS_BATCHRENDER:
        scene.add_light(
            pos=(0.0, 0.0, 1.5),
            dir=(1.0, 1.0, -2.0),
            directional=True,
            castshadow=True,
            cutoff=45.0,
            intensity=0.5,
        )
        scene.add_light(
            pos=(4.0, -4.0, 4.0),
            dir=(-1.0, 1.0, -1.0),
            directional=False,
            castshadow=True,
            cutoff=45.0,
            intensity=0.5,
        )
    scene.add_entity(
        gs.morphs.Sphere(
            radius=1.0,
            pos=(0.0, 0.0, 0.0),
            fixed=True,
        ),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.5, 0.5, 0.5),
            pos=(2.0, 0.0, 0.0),
        ),
    )
    camera = scene.add_camera(
        pos=(0.0, 0.0, 10.0),
        lookat=(0.0, 0.0, 0.0),
        GUI=show_viewer,
    )
    scene.build()

    rgb_arrs, depth_arrs, seg_arrs, normal_arrs = [], [], [], []
    for rgb, depth, seg, normal in itertools.product((True, False), repeat=4):
        rgb_arr, depth_arr, seg_arr, normal_arr = camera.render(rgb=rgb, depth=depth, segmentation=seg, normal=normal)
        if rgb:
            rgb_arrs.append(tensor_to_array(rgb_arr).astype(np.float32))
        if depth:
            if renderer_type == RENDERER_TYPE.BATCHRENDER_RAYTRACER:
                depth_arr[~torch.isfinite(depth_arr)] = 0
            depth_arrs.append(tensor_to_array(depth_arr).astype(np.float32))
        if seg:
            seg_arrs.append(tensor_to_array(seg_arr).astype(np.float32))
        if normal:
            normal_arrs.append(tensor_to_array(normal_arr).astype(np.float32))

    assert_equal(np.diff(rgb_arrs, axis=0), 0.0)
    assert_equal(np.diff(seg_arrs, axis=0), 0.0)
    assert_equal(np.diff(normal_arrs, axis=0), 0.0)
    assert_equal(np.diff(depth_arrs, axis=0), 0.0)

    if IS_BATCHRENDER:
        # An output already rendered in the step comes back along with one rendered for the first time
        rgb_arr, *_ = camera.render(rgb=True)
        rgb_arr_cached, *_ = camera.render(rgb=True, depth=True)
        assert_equal(rgb_arr_cached, rgb_arr)

    if renderer_type == RENDERER_TYPE.RASTERIZER:
        # An entity whose pose blew up stays drawn where it last was, and follows its pose again once it is valid. A
        # setter reaches the next render without a step.
        box.set_pos((float("nan"), 0.0, 0.0))
        rgb_frozen, *_ = camera.render(rgb=True)
        assert_equal(rgb_frozen, rgb_arrs[0])
        box.set_pos((-2.0, 0.0, 0.0))
        rgb_moved, *_ = camera.render(rgb=True)
        assert (rgb_moved != rgb_frozen).any()


@pytest.mark.required
def test_emissive_composites(base_plus_emissive_glb, show_viewer, renderer):
    # The rasterizer must composite emissive on top of the base color under flat ambient light, checked on one scene
    # whose entities are separated by segmentation:
    #  - image_quad: a rigid GLB pairing a red base atlas with a blue emissive atlas keeps red dominant (the base is
    #    neither dropped to black nor replaced by the emissive map) while blue is lifted well above the base's own blue.
    #  - fem_quad: a deformable entity with a red base and a blue emissive behaves the same, exercising the non-rigid
    #    render path (which builds its material identically through surface_uvs_to_trimesh_visual).
    #  - base_green vs emissive_green: a plain green surface and a black-base surface whose green imagery lives in
    #    emissive render at the same brightness. get_rgba already packs that emissive as the albedo, so adding it again
    #    would double it; the two must match.
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-3,
        ),
        vis_options=gs.options.VisOptions(
            shadow=False,
            ambient_light=(1.0, 1.0, 1.0),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
        show_FPS=False,
    )
    image_quad = scene.add_entity(
        gs.morphs.Mesh(
            file=base_plus_emissive_glb,
            pos=(-4.5, 0.0, 0.0),
            fixed=True,
            collision=False,
            file_meshes_are_zup=True,
        ),
    )
    base_green = scene.add_entity(
        morph=gs.morphs.Box(
            size=(2.0, 2.0, 0.1),
            pos=(-1.5, 0.0, 0.0),
            fixed=True,
        ),
        surface=gs.surfaces.BSDF(
            color=(0.0, 0.6, 0.0),
        ),
    )
    emissive_green = scene.add_entity(
        morph=gs.morphs.Box(
            size=(2.0, 2.0, 0.1),
            pos=(1.5, 0.0, 0.0),
            fixed=True,
        ),
        surface=gs.surfaces.BSDF(
            color=(0.0, 0.0, 0.0),
            emissive=(0.0, 0.6, 0.0),
        ),
    )
    fem_quad = scene.add_entity(
        morph=gs.morphs.Box(
            size=(2.0, 2.0, 0.5),
            pos=(4.5, 0.0, 0.0),
        ),
        material=gs.materials.FEM.Elastic(),
        surface=gs.surfaces.BSDF(
            color=(0.9, 0.0, 0.0),
            emissive=(0.0, 0.0, 0.6),
        ),
    )
    camera = scene.add_camera(
        pos=(0.0, 0.0, 16.0),
        lookat=(0.0, 0.0, 0.0),
        res=(256, 96),
        GUI=show_viewer,
    )
    scene.build()

    rgb, _, segmentation, _ = camera.render(rgb=True, segmentation=True)
    # Segmentation labels background 0 and each entity by its index plus one, giving exact per-entity pixel masks.
    entities = (image_quad, base_green, emissive_green, fem_quad)
    means = {e: rgb[segmentation == e.idx + 1].mean(axis=0) for e in entities}
    assert all(np.isfinite(mean).all() for mean in means.values())

    # Base color preserved and emissive added on top, on both a rigid and a deformable entity: red stays dominant
    # (not replaced by the blue emissive) while blue is lifted well above the base's own blue (which renders near 40).
    for e in (image_quad, fem_quad):
        assert means[e][0] > means[e][2]
        assert means[e][2] > 120.0
    # The emissive that get_rgba already packed as albedo renders once, matching the plain green surface.
    assert means[emissive_green][1] > 120.0
    assert abs(means[emissive_green][1] - means[base_green][1]) < 30.0


@pytest.mark.required
def test_dynamic_texture(base_plus_emissive_glb, translucent_box_mesh, show_viewer, png_snapshot):
    RED = (1.0, 0.0, 0.0)
    GREEN = (0.0, 1.0, 0.0)
    BLUE = (0.0, 0.0, 1.0)
    YELLOW = (1.0, 1.0, 0.0)
    MAGENTA = (1.0, 0.0, 1.0)

    # A screen switching between named variants, a label showing the texture of its asset or an image per environment,
    # a lamp drawing an emission over its dark red base color, and a plane showing the texture of its asset. The static
    # surfaces after them are the references a dynamic texture renders as: the lamp under a green emission, then black
    # and white.
    scene, (screen, label, lamp, reference, lamp_static, plane_black, plane_white), camera = build_planes_scene(
        (
            gs.surfaces.Emission(
                emissive_texture=gs.textures.DynamicTexture(
                    resolution=(16, 16),
                    variants={
                        "blue": gs.textures.ColorTexture(
                            color=BLUE,
                        ),
                        "red": gs.textures.ColorTexture(
                            color=RED,
                        ),
                    },
                ),
            ),
            gs.surfaces.Rough(
                diffuse_texture=gs.textures.DynamicTexture(
                    resolution=(8, 8),
                    is_batched=True,
                ),
            ),
            gs.surfaces.Default(
                color=(0.3, 0.0, 0.0),
                emissive_texture=gs.textures.DynamicTexture(
                    resolution=(16, 16),
                    variants=(
                        gs.textures.ColorTexture(
                            color=MAGENTA,
                        ),
                        gs.textures.ImageTexture(
                            image_array=np.full((1, 1, 3), (0, 128, 0), dtype=np.uint8),
                        ),
                    ),
                    is_batched=True,
                ),
            ),
            gs.surfaces.Rough(),
            gs.surfaces.Default(
                color=(0.3, 0.0, 0.0),
                emissive=GREEN,
            ),
            gs.surfaces.Rough(
                color=(0.0, 0.0, 0.0),
            ),
            gs.surfaces.Rough(
                color=(1.0, 1.0, 1.0),
            ),
        ),
        plane_size=(1.0, 1.0),
        camera_pos=(0.0, 0.0, 4.0),
        camera_res=(256, 64),
        show_viewer=show_viewer,
    )
    # An asset giving a color and an emission, out of view, on a surface drawing its color in the emissive map
    glow = scene.add_entity(
        morph=gs.morphs.Mesh(
            file=base_plus_emissive_glb,
            pos=(0.0, 20.0, 0.0),
            fixed=True,
        ),
        surface=gs.surfaces.Emission(
            emissive_texture=gs.textures.DynamicTexture(
                resolution=(4, 4),
            ),
        ),
    )
    # An asset whose texture is translucent, out of view
    translucent_box = scene.add_entity(
        morph=gs.morphs.MeshSet(
            files=(translucent_box_mesh,),
            pos=(0.0, 40.0, 0.0),
            fixed=True,
        ),
        surface=gs.surfaces.Default(
            diffuse_texture=gs.textures.DynamicTexture(
                resolution=(4, 4),
            ),
        ),
    )
    # The camera sensor renders through a rasterizer of its own, which reads the dynamic textures apart from the camera
    sensor = scene.add_sensor(
        RasterizerCameraOptions(
            res=(256, 64),
            pos=(0.0, 0.0, 4.0),
            lookat=(0.0, 0.0, 0.0),
            fov=40.0,
        )
    )
    scene.build(n_envs=2)

    rgb, _, segmentation, _ = camera.render(rgb=True, segmentation=True)
    planes = (screen, label, lamp, reference, lamp_static, plane_black, plane_white)
    masks = segmentation[:, None] == np.array([plane.idx + 1 for plane in planes])[:, None, None]

    # The variants at build: the first color of the screen, the asset texture of the label, which matches the reference
    # plane, and the magenta emission of the lamp.
    colors = get_masks_mean_color(rgb, masks)
    assert_equal(get_shown_color(colors[:, [0, 2]], colors[:, None, 5], colors[:, None, 6]), [BLUE, MAGENTA])
    assert_allclose(colors[:, 1], colors[:, 3], atol=10.0)
    lamp_initial = colors[:, 2]
    # A variant left to None shows the texture the asset gives, its opacity included
    assert_equal(translucent_box.get_texture()[..., 0, 0, :], (255, 0, 0, 128))
    # A variant left to None shows the color the asset gives, red, over its emission
    glow_variant = glow.get_texture()
    assert (glow_variant[..., 0] > 0.5).all() and (glow_variant[..., 1:3] < 0.1).all()

    # A variant shown by name in one environment, one image per environment written into the batched variant, and a
    # color shared by every one. The images as drawn are those of the shown variant, in the format of the map.
    screen.set_texture(envs_idx=1, variant="red")
    label.set_texture([GREEN, YELLOW])
    lamp.set_texture(gs.textures.ColorTexture(color=GREEN))
    assert_equal(screen.get_texture()[:, 4, 4], [BLUE, RED])
    assert_equal(label.get_texture(envs_idx=1)[:, 4, 4], (255, 255, 0, 255))
    # The camera shows the changes at its next render, while the sensor renders them at the next step. The lamp renders
    # as a static surface of the same base color and emission.
    rgb_switched = camera.render(rgb=True)[0]
    for frame in rgb_switched:
        assert rgb_array_to_png_bytes(frame) == png_snapshot
    scene.step()
    for rgb in (rgb_switched, tensor_to_array(sensor.read().rgb)):
        colors = get_masks_mean_color(rgb, masks)
        colors_shown = get_shown_color(colors[:, :2], colors[:, None, 5], colors[:, None, 6])
        assert_equal(colors_shown, [[BLUE, GREEN], [RED, YELLOW]])
        assert_allclose(colors[:, 2], colors[:, 4], atol=10.0)
        # The lamp keeps the red of its dark red base under the green emission, which lights it as much as white
        assert (colors[:, 2, 0] > colors[:, 5, 0] + 20.0).all() and (colors[:, 2, 1] > colors[:, 6, 1] - 20.0).all()

    # The emissive map holds linear values: an sRGB image variant shows as its decoded value written as pixels
    lamp.set_texture(variant=1)
    colors_variant = get_masks_mean_color(camera.render(rgb=True)[0], masks)
    lamp.set_texture((0.0, ((128 / 255 + 0.055) / 1.055) ** 2.4, 0.0))
    colors_drawn = get_masks_mean_color(camera.render(rgb=True)[0], masks)
    assert_equal(colors_variant[:, 2], colors_drawn[:, 2])

    # A reset of one environment shows the first variants there again, the asset texture of the plane, and a reset of
    # the scene does so in every environment.
    scene.reset(envs_idx=1)
    colors = get_masks_mean_color(camera.render(rgb=True)[0], masks)
    assert_equal(get_shown_color(colors[0, 1], colors[0, 5], colors[0, 6]), GREEN)
    assert_allclose(colors[1, 1], colors[1, 3], atol=10.0)
    scene.reset()
    colors = get_masks_mean_color(camera.render(rgb=True)[0], masks)
    assert_equal(get_shown_color(colors[:, 0], colors[:, 5], colors[:, 6]), BLUE)
    assert_allclose(colors[:, 1], colors[:, 3], atol=10.0)
    assert_equal(colors[:, 2], lamp_initial)

    # Two writes into different environments between renders both show
    label.set_texture(RED, envs_idx=0)
    label.set_texture(BLUE, envs_idx=1)
    colors = get_masks_mean_color(camera.render(rgb=True)[0], masks)
    assert_equal(get_shown_color(colors[:, 1], colors[:, 5], colors[:, 6]), [RED, BLUE])


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_dynamic_texture_side_by_side_envs(n_envs, translucent_box_mesh, show_viewer):
    RED = (1.0, 0.0, 0.0)
    GREEN = (0.0, 1.0, 0.0)
    BLUE = (0.0, 0.0, 1.0)
    YELLOW = (1.0, 1.0, 0.0)
    MAGENTA = (1.0, 0.0, 1.0)

    # The black and white planes are the references of the colors shown
    scene, (screen, tile, lamp, plane_black, plane_white), camera = build_planes_scene(
        (
            gs.surfaces.Emission(
                emissive_texture=gs.textures.DynamicTexture(
                    resolution=(4, 4),
                    variants=(
                        gs.textures.ColorTexture(
                            color=RED,
                        ),
                        gs.textures.ColorTexture(
                            color=BLUE,
                        ),
                        gs.textures.ColorTexture(
                            color=(0.5, 0.5, 0.5),
                        ),
                    ),
                    is_batched=True,
                ),
            ),
            gs.surfaces.Emission(
                emissive_texture=gs.textures.DynamicTexture(
                    resolution=(1, 1),
                    is_batched=True,
                ),
            ),
            gs.surfaces.Default(
                color=(0.0, 0.0, 0.0),
                emissive_texture=gs.textures.DynamicTexture(
                    resolution=(1, 1),
                    variants=(
                        gs.textures.ColorTexture(
                            color=(0.0, 0.0, 0.0),
                        ),
                    ),
                    is_batched=True,
                ),
            ),
            gs.surfaces.Rough(
                color=(0.0, 0.0, 0.0),
            ),
            gs.surfaces.Rough(
                color=(1.0, 1.0, 1.0),
            ),
        ),
        plane_size=(0.4, 1.0),
        camera_pos=(0.0, 0.75, 4.0),
        camera_res=(128, 128),
        show_viewer=show_viewer,
        debug=True,
    )
    # The black and white boxes beside the deformable entities are the references of the colors they show. They come
    # before the deformable entities, whose segmentation indices follow those of every rigid link.
    box_black, box_white = (
        scene.add_entity(
            morph=gs.morphs.Box(
                size=(0.4, 0.4, 0.4),
                pos=(box_x, 0.0, 0.3),
                fixed=True,
            ),
            surface=gs.surfaces.Rough(
                color=box_color,
            ),
        )
        for box_x, box_color in ((4.5, (0.0, 0.0, 0.0)), (6.5, (1.0, 1.0, 1.0)))
    )
    # The deformable entities show a dynamic texture too, out of the view of the first camera
    deformable_surface = gs.surfaces.Emission(
        emissive_texture=gs.textures.DynamicTexture(
            resolution=(1, 1),
            variants=(
                gs.textures.ColorTexture(
                    color=RED,
                ),
                gs.textures.ColorTexture(
                    color=BLUE,
                ),
            ),
        ),
    )
    block = scene.add_entity(
        morph=gs.morphs.MeshSet(
            files=(translucent_box_mesh,),
            pos=(5.0, 0.0, 0.3),
        ),
        material=gs.materials.FEM.Elastic(),
        surface=deformable_surface,
    )
    cube = scene.add_entity(
        morph=gs.morphs.MeshSet(
            files=(translucent_box_mesh,),
            pos=(6.0, 0.0, 0.3),
        ),
        material=gs.materials.PBD.Elastic(),
        surface=deformable_surface,
    )
    deformable_camera = scene.add_camera(
        pos=(5.5, 0.75, 4.0),
        lookat=(5.5, 0.75, 0.0),
        res=(128, 128),
        fov=40.0,
        debug=True,
    )
    scene.build(n_envs=n_envs, env_spacing=(0.0, 1.5))
    (vgeom,) = screen.vgeoms
    n_envs_ = max(n_envs, 1)

    # One image holds every environment, environment 0 in the bottom half and environment 1 in the top half
    envs_rows_mask = (np.arange(128) >= 64) == (np.arange(n_envs_) == 0)[:, None]
    _, _, segmentation, _ = camera.render(rgb=False, segmentation=True)
    entities_seg_idx = np.array([entity.idx + 1 for entity in (screen, tile, lamp, plane_black, plane_white)])
    masks = (segmentation == entities_seg_idx[:, None, None]) & envs_rows_mask[:, None, :, None]

    # The batched variant shows its own image in each environment, as the color of the surface, which the emission
    # stands for over a black base color. Each image is one pixel wide, so its rows are no multiple of 4 bytes.
    tile.set_texture([GREEN, MAGENTA][:n_envs_])
    lamp.set_texture([GREEN, BLUE][:n_envs_])
    colors = get_masks_mean_color(camera.render(rgb=True)[0], masks)
    colors_shown = get_shown_color(colors, colors[:, None, 3], colors[:, None, 4])
    assert_equal(colors_shown[:, 1], [GREEN, MAGENTA][:n_envs_])
    assert_equal(colors_shown[:, 2], [GREEN, BLUE][:n_envs_])

    # A variant per environment, then an image per environment, then a variant beside an image, then an image written
    # in the last environment alone, which leaves the image of the others as it was. A color the surface draws as its
    # base color is sRGB, as for a static color, held linear in the emissive map.
    vgeom.set_texture(variant=2)
    # The emissive map holds float16 values, rounded to a relative 2^-11
    assert_allclose(vgeom.get_texture()[..., 0, 0, :3], ((0.5 + 0.055) / 1.055) ** 2.4, rtol=5e-4)
    vgeom.set_texture(variant=[0, 1][:n_envs_])
    assert_equal(vgeom.get_texture()[..., 0, 0, :], [RED, BLUE][:n_envs_])
    colors = get_masks_mean_color(camera.render(rgb=True)[0], masks)
    assert_equal(get_shown_color(colors[:, 0], colors[:, 3], colors[:, 4]), [RED, BLUE][:n_envs_])
    vgeom.set_texture([GREEN, YELLOW][:n_envs_])
    colors = get_masks_mean_color(camera.render(rgb=True)[0], masks)
    assert_equal(get_shown_color(colors[:, 0], colors[:, 3], colors[:, 4]), [GREEN, YELLOW][:n_envs_])
    last_env_idx = n_envs_ - 1 if n_envs > 0 else None
    vgeom.set_texture(envs_idx=last_env_idx, variant=0)
    colors = get_masks_mean_color(camera.render(rgb=True)[0], masks)
    assert_equal(get_shown_color(colors[:, 0], colors[:, 3], colors[:, 4]), [GREEN, RED][-n_envs_:])
    vgeom.set_texture(BLUE, envs_idx=last_env_idx)
    colors = get_masks_mean_color(camera.render(rgb=True)[0], masks)
    assert_equal(get_shown_color(colors[:, 0], colors[:, 3], colors[:, 4]), [GREEN, BLUE][-n_envs_:])

    # The deformable entities switch their variant per environment as a rigid one does, the visual geom of the FEM
    # entity reading the variant of each environment as the entity set it.
    block.set_texture(variant=[1, 0][:n_envs_])
    cube.set_texture(variant=[1, 0][:n_envs_])
    _, _, segmentation, _ = deformable_camera.render(rgb=False, segmentation=True)
    boxes_seg_idx = np.array([entity.idx + 1 for entity in (block, cube, box_black, box_white)])
    boxes_masks = (segmentation == boxes_seg_idx[:, None, None, None]) & envs_rows_mask[:, :, None]
    boxes_colors = get_masks_mean_color(deformable_camera.render(rgb=True)[0], boxes_masks)
    assert_equal(get_shown_color(boxes_colors[:2], boxes_colors[2], boxes_colors[3]), [BLUE, RED][:n_envs_])
    assert_equal(block.vgeoms[0].get_texture()[..., 0, 0, :], [BLUE, RED][:n_envs_])
    assert_equal(block.get_texture()[..., 0, 0, :], [BLUE, RED][:n_envs_])


@pytest.mark.required
def test_surface_metallic_roughness(glossy_quad_mesh, show_viewer):
    GRAY = (0.3, 0.3, 0.3)
    HALF = (0.5, 0.5, 0.5)
    EMISSION = 0.02
    DARK = 0.001

    # A dielectric, a polished metal and a rough metal of the same gray, a dark rough metal lit by its emission, gold
    # and aluminium of the same tint, a white image tinted by its image color beside a plain surface of that color, and
    # an asset drawn as a metal whose material sets its shininess. The dielectric and the polished metal share one
    # texture. The dark metal faces the camera, where it reflects none of the light of the lamps.
    gray_texture = gs.textures.ImageTexture(
        image_array=np.full((4, 4, 3), 128, dtype=np.uint8),
    )
    tinted_texture = gs.textures.ImageTexture(
        image_array=np.full((4, 4, 3), 255, dtype=np.uint8),
        image_color=HALF,
    )
    scene, planes, camera = build_planes_scene(
        (
            gs.surfaces.Rough(
                diffuse_texture=gray_texture,
            ),
            gs.surfaces.Default(
                roughness=0.1,
                metallic=1.0,
                diffuse_texture=gray_texture,
            ),
            gs.surfaces.Default(
                color=HALF,
                metallic=1.0,
            ),
            gs.surfaces.Default(
                color=(DARK, DARK, DARK),
                roughness=1.0,
                metallic=1.0,
                emissive=(EMISSION, EMISSION, EMISSION),
            ),
            gs.surfaces.Gold(
                color=GRAY,
            ),
            gs.surfaces.Aluminium(
                color=GRAY,
            ),
            gs.surfaces.Rough(
                color=HALF,
            ),
            gs.surfaces.Rough(
                diffuse_texture=tinted_texture,
            ),
        ),
        plane_size=(1.0, 1.0),
        camera_pos=(0.0, 0.0, 4.0),
        camera_res=(512, 64),
        show_viewer=show_viewer,
    )
    quad = scene.add_entity(
        morph=gs.morphs.MeshSet(
            files=(glossy_quad_mesh,),
            pos=(5.625, 0.0, 0.0),
            fixed=True,
        ),
        surface=gs.surfaces.Default(
            metallic=1.0,
        ),
    )
    # A primitive holds no texture coordinates, so it is drawn with the mean color of an image texture
    boxes = [
        scene.add_entity(
            morph=gs.morphs.Box(
                size=(1.0, 1.0, 0.05),
                pos=(box_x, 0.0, 0.0),
                fixed=True,
            ),
            surface=surface,
        )
        for box_x, surface in (
            (6.875, gs.surfaces.Rough(color=HALF)),
            (8.125, gs.surfaces.Rough(diffuse_texture=tinted_texture)),
        )
    ]
    scene.build(n_envs=2)

    rgb, _, segmentation, _ = camera.render(rgb=True, segmentation=True)
    entities = (*planes, quad, *boxes)
    masks = segmentation[:, None] == np.array([entity.idx + 1 for entity in entities])[:, None, None]
    (
        color_dielectric,
        color_metal_polished,
        color_metal_rough,
        color_emissive,
        color_gold,
        color_aluminium,
        color_plain,
        color_tinted,
        color_quad,
        color_box_plain,
        color_box_tinted,
    ) = get_masks_mean_color(rgb, masks).swapaxes(0, 1)
    # A metal diffuses no light. A polished one mirrors the sky, which outshines the light that a rough one scatters,
    # and a dielectric diffuses more light than a rough metal.
    assert (color_metal_polished > color_metal_rough + 10.0).all()
    assert (color_dielectric > color_metal_rough + 10.0).all()
    # The shininess of the asset sets the roughness of its surface, which draws it between a polished and a rough metal
    assert (color_quad > color_metal_rough + 10.0).all() and (color_quad < color_metal_polished).all()
    # Each metal reflects light in the color of its albedo, which the color of its surface tints: gold reflects less
    # blue than red, and aluminium all colors alike
    assert (color_gold[..., 2] < 0.75 * color_gold[..., 0]).all()
    assert_allclose(color_aluminium[..., 0], color_aluminium[..., 2], atol=1.0)
    # The image color of a texture scales its texels, on a mesh with texture coordinates and on a primitive alike
    assert_allclose(color_tinted, color_plain, atol=0.5)
    assert_allclose(color_box_tinted, color_box_plain, atol=0.5)
    # The dark metal shows its emission and its color under the ambient light, encoded as sRGB values
    radiance = EMISSION + (DARK / 12.92 if DARK <= 0.04045 else ((DARK + 0.055) / 1.055) ** 2.4)
    assert_allclose(color_emissive, 255.0 * (1.055 * radiance ** (1.0 / 2.4) - 0.055), atol=0.5)


@pytest.mark.required
@pytest.mark.parametrize(
    "renderer_type",
    [RENDERER_TYPE.RASTERIZER, RENDERER_TYPE.BATCHRENDER_RASTERIZER, RENDERER_TYPE.BATCHRENDER_RAYTRACER],
)
# Debug mode is forced for the batched scene, whose rendered snapshots are sensitive to fast-math
@pytest.mark.parametrize("n_envs", [0, pytest.param(4, marks=pytest.mark.debug(True))])
def test_render_api_advanced(tmp_path, n_envs, show_viewer, png_snapshot, renderer_type, renderer):
    # Coincident triangles, which the meshes of the robot hold, tie in the depth test. Every rasterizer breaks the tie
    # with its own rounding, so that the surfaces they cover come out speckled differently from one to the next.
    png_snapshot.extension._std_err_threshold = 2.0

    CAM_RES = (256, 256)
    DIFF_TOL = 0.01
    NUM_STEPS = 5

    IS_BATCHRENDER = renderer_type in (RENDERER_TYPE.BATCHRENDER_RASTERIZER, RENDERER_TYPE.BATCHRENDER_RAYTRACER)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.04,
        ),
        rigid_options=gs.options.RigidOptions(
            enable_collision=False,
        ),
        renderer=renderer,
        show_viewer=False,
        show_FPS=False,
    )
    robot = scene.add_entity(
        gs.morphs.URDF(
            file="urdf/go2/urdf/go2.urdf",
            merge_fixed_links=False,
        ),
        material=gs.materials.Rigid(
            rho=200.0,
        ),
    )
    # The rasterizer draws the environments side by side in the debug cameras alone
    is_grid = n_envs > 0 and not IS_BATCHRENDER
    cameras = []
    for i in range(max(1 if IS_BATCHRENDER else n_envs, 1)):
        env_idx = None if i < 1 else i
        cam_0 = scene.add_camera(
            res=CAM_RES,
            pos=(1.5, 0.5, 1.5),
            lookat=(0.0, 0.0, 0.5),
            fov=45,
            near=0.05,
            far=100.0,
            env_idx=env_idx,
            debug=is_grid,
            GUI=show_viewer,
        )
        cam_1 = scene.add_camera(
            res=CAM_RES,
            pos=(0.8, -0.5, 0.8),
            lookat=(0.0, 0.0, 0.5),
            fov=45,
            near=0.05,
            far=100.0,
            env_idx=env_idx,
            debug=is_grid,
            GUI=show_viewer,
        )
        cam_2 = scene.add_camera(
            res=CAM_RES,
            fov=45,
            env_idx=env_idx,
            near=0.05,
            far=100.0,
            debug=is_grid,
            GUI=show_viewer,
        )
        cameras += (cam_0, cam_1, cam_2)
    cam_debug = scene.add_camera(
        res=(640, 480),
        pos=(1.5, 0.5, 1.5),
        lookat=(0.0, 0.0, 0.5),
        fov=45,
        debug=True,
        GUI=show_viewer,
    )
    if IS_BATCHRENDER:
        scene.add_light(
            pos=(0.0, 0.0, 1.5),
            dir=(1.0, 1.0, -2.0),
            directional=True,
            castshadow=True,
            cutoff=45.0,
            intensity=0.5,
        )
        scene.add_light(
            pos=(4.0, -4.0, 4.0),
            dir=(-1.0, 1.0, -1.0),
            directional=False,
            castshadow=True,
            cutoff=45.0,
            intensity=0.5,
        )
    scene.build(n_envs=n_envs, env_spacing=(4.0, 4.0))

    # Attach cameras
    for i in range(0, len(cameras), 3):
        cameras[i + 1].follow_entity(robot)
        pose_rel = gu.trans_R_to_T(np.array([0.1, 0.0, 0.2]), np.eye(3))
        cameras[i + 2].attach(robot.get_link("Head_upper"), pose_rel)

    # Create image exporter
    exporter = FrameImageExporter(tmp_path)

    # Initialize the simulation
    set_random_seed(1)
    for i in range(max(n_envs, 1)):
        qpos = torch.zeros(robot.n_dofs, device=gs.device)
        qpos[:2] = torch.as_tensor(np.random.rand(2), dtype=gs.tc_float, device=gs.device) - 0.5
        qpos[2] = 1.0
        qpos[3:6] = 0.5 * (torch.as_tensor(np.random.rand(3), dtype=gs.tc_float, device=gs.device) - 0.5)
        qpos[6:] = torch.as_tensor(np.random.rand(robot.n_dofs - 6), dtype=gs.tc_float, device=gs.device) - 0.5
        robot.set_dofs_position(qpos, envs_idx=([i] if n_envs else None))

        qvel = torch.zeros(robot.n_dofs, device=gs.device)
        qvel[:6] = torch.as_tensor(np.random.rand(6), dtype=gs.tc_float, device=gs.device) - 0.5
        robot.set_dofs_velocity(qvel, envs_idx=([i] if n_envs else None))

    # Run a few simulation steps while monitoring the result
    cam_debug.start_recording(save_to_filename=(tmp_path / "video.mp4"))

    frames_prev = None
    for i in range(NUM_STEPS):
        # Move forward step forward in time
        scene.step()

        # Render cameras
        if IS_BATCHRENDER:
            # Note that the individual cameras is rendered alone first on purpose to make sure it works
            rgb_1, depth_1, seg_1, normal_1 = cam_1.render(
                rgb=True, depth=True, segmentation=True, colorize_seg=True, normal=True
            )
            rgb_all, depth_all, seg_all, normal_all = scene.render_all_cameras(
                rgb=True, depth=True, segmentation=True, colorize_seg=True, normal=True
            )
            assert all(isinstance(img_data, torch.Tensor) for img_data in (rgb_1, depth_1, seg_1, normal_1))
            assert all(isinstance(img_data, torch.Tensor) for img_data in (*rgb_all, *depth_all, *seg_all, *normal_all))
        else:
            # Emulate batch rendering which is not supported natively
            rgb_all, depth_all, seg_all, normal_all = zip(
                *(
                    camera.render(rgb=True, depth=True, segmentation=True, colorize_seg=True, normal=True)
                    for camera in cameras
                )
            )
            if n_envs > 0:
                rgb_all, depth_all, seg_all, normal_all = (
                    tuple(np.swapaxes(np.stack(img_data, axis=0).reshape((n_envs, 3, *img_data[0].shape)), 0, 1))
                    for img_data in (rgb_all, depth_all, seg_all, normal_all)
                )
            rgb_1, depth_1, seg_1, normal_1 = rgb_all[1], depth_all[1], seg_all[1], normal_all[1]

        # Check that the dimensions are valid
        batch_shape = (*((n_envs,) if n_envs else ()), *CAM_RES)
        assert len(rgb_all) == len(depth_all) == 3
        assert all(e.shape == (*batch_shape, 3) for e in (*rgb_all, *seg_all, *normal_all, rgb_1, seg_1, normal_1))
        assert all(e.shape == batch_shape for e in (*depth_all, depth_1))

        # Check that the camera whose output was rendered individually is matching batched output
        for img_data_1, img_data_2 in (
            (rgb_all[1], rgb_1),
            (depth_all[1], depth_1),
            (seg_all[1], seg_1),
            (normal_all[1], normal_1),
        ):
            assert_allclose(img_data_1, img_data_2, tol=gs.EPS)

        # Check that there is something to see here
        depth_normalized_all = tuple(as_grayscale_image(tensor_to_array(img_data)) for img_data in depth_all)
        frame_data = tuple(
            tensor_to_array(img_data).astype(np.float32)
            for img_data in (*rgb_all, *depth_normalized_all, *seg_all, *normal_all)
        )
        for img_data in frame_data:
            for img_data_i in img_data if n_envs else (img_data,):
                assert np.max(np.std(img_data_i.reshape((-1, img_data_i.shape[-1])), axis=0)) > 10.0

        # Export a few frames for later pixel-matching validation
        if i < 2:
            exporter.export_frame_all_cameras(i, rgb=rgb_all, depth=depth_all, segmentation=seg_all, normal=normal_all)
            exporter.export_frame_single_camera(
                i, cam_1.idx, rgb=rgb_1, depth=depth_1, segmentation=seg_1, normal=normal_1
            )

        # Check that cameras are recording different part of the scene
        for rgb_diff in np.diff(frame_data[:3], axis=0):
            for rgb_diff_i in rgb_diff if n_envs else (rgb_diff,):
                assert np.max(np.std(rgb_diff.reshape((-1, rgb_diff_i.shape[-1])), axis=0)) > 10.0

        # Check that images are changing over time.
        # We expect sufficient difference between two consecutive frames.
        if frames_prev is not None:
            for img_data_prev, img_data in zip(frames_prev, frame_data):
                img_diff = np.abs(img_data_prev - img_data)
                assert np.sum(img_diff > np.finfo(np.float32).eps) > DIFF_TOL * img_data.size
        frames_prev = frame_data

        # Add current frame to monitor video
        rgb_debug, *_ = cam_debug.render(rgb=True, depth=False, segmentation=False, colorize_seg=False, normal=False)
        assert isinstance(rgb_debug, np.ndarray)
        assert rgb_debug.shape == (480, 640, 3)

    cam_debug.stop_recording()

    # A marker in front of the robot, which the debug cameras draw whatever the renderer of the scene, the Rasterizer
    # rendering them, and the other cameras leave out.
    scene.draw_debug_sphere(pos=(0.3, 0.1, 0.9), radius=0.1, color=(1.0, 0.0, 1.0, 1.0))
    rgb_debug, *_ = cam_debug.render(rgb=True)
    rgb_0, *_ = cameras[0].render(rgb=True)
    for rgb_i, is_marker_drawn in ((rgb_debug, True), (tensor_to_array(rgb_0), is_grid)):
        red, green, blue = np.moveaxis(rgb_i, -1, 0)
        assert ((red > 150) & (green < 80) & (blue > 150)).any() == is_marker_drawn

    # Every simulation step must have contributed exactly one frame at the default framerate, which is higher than
    # the step rate of this scene
    with av.open(tmp_path / "video.mp4") as container:
        assert sum(1 for _ in container.decode(video=0)) == NUM_STEPS

    # Verify that the output is correct pixel-wise over multiple simulation steps
    for image_file in sorted(tmp_path.rglob("*.png")):
        with open(image_file, "rb") as f:
            assert f.read() == png_snapshot


@pytest.mark.slow  # ~250s
@pytest.mark.required
@pytest.mark.parametrize(
    "renderer_type",
    [RENDERER_TYPE.RASTERIZER, RENDERER_TYPE.BATCHRENDER_RASTERIZER, RENDERER_TYPE.BATCHRENDER_RAYTRACER],
)
def test_deterministic(tmp_path, renderer_type, renderer, show_viewer, tol):
    IS_BATCHRENDER = renderer_type in (RENDERER_TYPE.BATCHRENDER_RASTERIZER, RENDERER_TYPE.BATCHRENDER_RAYTRACER)

    CAM_POS_LOCAL = (0.0, 0.0, 2.0)
    CAM_LOOKAT_LOCAL = (0.0, 0.0, 0.0)

    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            # When env are not separated, their world pos is different, which affects lighting
            shadow=False,
        ),
        renderer=renderer,
        show_viewer=False,
        show_FPS=False,
    )
    if IS_BATCHRENDER:
        scene.add_light(
            pos=(0.0, 0.0, 1.5),
            dir=(1.0, 1.0, -2.0),
            directional=True,
            castshadow=True,
            cutoff=45.0,
            intensity=0.5,
        )
        scene.add_light(
            pos=(4.0, -4.0, 4.0),
            dir=(-1.0, 1.0, -1.0),
            directional=False,
            castshadow=True,
            cutoff=45.0,
            intensity=0.5,
        )
    scene.add_entity(
        morph=gs.morphs.Plane(
            plane_size=(1.5, 1.5),
        ),
        surface=gs.surfaces.Aluminium(
            ior=10.0,
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/sphere.obj",
            scale=0.1,
            pos=(-0.2, -0.8, 0.2),
            fixed=True,
        ),
        surface=gs.surfaces.Rough(
            diffuse_texture=gs.textures.ColorTexture(
                color=(1.0, 0.5, 0.5),
            ),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/sphere.obj",
            scale=0.1,
            pos=(-0.2, -0.5, 0.2),
            fixed=True,
        ),
        surface=gs.surfaces.Rough(
            color=(1.0, 1.0, 1.0),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/sphere.obj",
            scale=0.1,
            pos=(-0.2, -0.2, 0.2),
            fixed=True,
        ),
        surface=gs.surfaces.Smooth(
            color=(0.6, 0.8, 1.0),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/sphere.obj",
            scale=0.1,
            pos=(-0.2, 0.2, 0.2),
            fixed=True,
        ),
        surface=gs.surfaces.Iron(
            color=(1.0, 1.0, 1.0),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/sphere.obj",
            scale=0.1,
            pos=(-0.2, 0.5, 0.2),
            fixed=True,
        ),
        surface=gs.surfaces.Gold(
            color=(1.0, 1.0, 1.0),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/sphere.obj",
            scale=0.1,
            pos=(-0.2, 0.8, 0.2),
            fixed=True,
        ),
        surface=gs.surfaces.Glass(
            color=(1.0, 1.0, 1.0),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/sphere.obj",
            scale=0.1,
            pos=(0.2, -0.8, 0.2),
            fixed=True,
        ),
        surface=gs.surfaces.Smooth(
            color=(1.0, 1.0, 1.0, 0.5),
        ),
    )
    scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/wooden_sphere_OBJ/wooden_sphere.obj",
            scale=0.025,
            pos=(0.2, -0.5, 0.2),
            fixed=True,
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/wooden_sphere_OBJ/wooden_sphere.obj",
            scale=0.025,
            pos=(0.2, -0.2, 0.2),
            fixed=True,
        ),
        surface=gs.surfaces.Rough(
            diffuse_texture=gs.textures.ImageTexture(
                image_path="textures/checker.png",
            )
        ),
    )
    robot = scene.add_entity(
        gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"),
    )
    cam = scene.add_camera(
        pos=CAM_POS_LOCAL,
        lookat=CAM_LOOKAT_LOCAL,
        res=(500, 500),
        fov=60,
        GUI=show_viewer,
        debug=not IS_BATCHRENDER,
    )
    scene.build(n_envs=3, env_spacing=(2.0, 2.0))

    cam.start_recording(save_to_filename=(tmp_path / "video.mp4"))
    for _ in range(7):
        dofs_lower_bound, dofs_upper_bound = robot.get_dofs_limit()
        qpos = dofs_lower_bound + (dofs_upper_bound - dofs_lower_bound) * torch.as_tensor(
            np.random.rand(robot.n_qs), dtype=gs.tc_float, device=gs.device
        )

        steps_rgb_arrays = []
        for _ in range(2):
            scene.step()
            robot.set_qpos(qpos)

            if IS_BATCHRENDER:
                rgb_array_all, *_ = cam.render(
                    rgb=True, depth=False, segmentation=False, colorize_seg=False, normal=False
                )

            env_rgb_array = None
            for i_b in range(scene.n_envs):
                if IS_BATCHRENDER:
                    rgb_array = rgb_array_all[i_b]
                else:
                    # When env are not separated, scene cameras observe ALL batched environments. Moreover, scene
                    # cameras are operating in local frame of the env they bind to rather than world-frame, for
                    # consistency with camera sensors. As a result, the pos offset to apply for looking at each parallel
                    # env depends on the env the camera is bound to.
                    env_offset = scene.envs_offset[i_b] - scene.envs_offset[cam.env_idx]
                    cam.set_pose(pos=CAM_POS_LOCAL + env_offset, lookat=CAM_LOOKAT_LOCAL + env_offset)
                    rgb_array, *_ = cam.render(
                        rgb=True, depth=False, segmentation=False, colorize_seg=False, normal=False
                    )
                rgb_array = tensor_to_array(rgb_array).astype(np.float32)

                assert rgb_array.reshape((-1, 3)).std(axis=0).max() > 20.0
                if env_rgb_array is None:
                    env_rgb_array = rgb_array
                else:
                    rgb_env_diff = np.abs(env_rgb_array - rgb_array)
                    assert rgb_env_diff.mean() < 0.002, "Per-env renders do not match"

            steps_rgb_arrays.append(env_rgb_array)

        rgb_step_diff = np.abs(np.diff(steps_rgb_arrays, axis=0))
        assert rgb_step_diff.mean() < gs.EPS, "Per-step renders do not match"

    cam.stop_recording()


@pytest.mark.required
@pytest.mark.parametrize(
    "renderer_type",
    [RENDERER_TYPE.RASTERIZER, RENDERER_TYPE.BATCHRENDER_RASTERIZER, RENDERER_TYPE.BATCHRENDER_RAYTRACER],
)
@pytest.mark.parametrize("n_envs", [0, 4])
def test_renders_heterogeneous_entities(n_envs, show_viewer, png_snapshot, renderer_type, renderer):
    # A heterogeneous entity instantiates a different morph variant per environment (a sphere in some envs, the duck
    # mesh in others). Each variant must render only in the environments it is active in - and this must hold across
    # every supported renderer. A debug camera of the rasterizer composites all environments into a single image, while
    # the Madrona batch renderer returns one image per environment; both must apply the same per-environment visibility.
    # A homogeneous green box renders alongside to confirm ordinary entities are unaffected by the masking. The captured
    # snapshot is the ground truth.
    CAM_RES = (160, 120)
    IS_BATCHRENDER = renderer_type in (RENDERER_TYPE.BATCHRENDER_RASTERIZER, RENDERER_TYPE.BATCHRENDER_RAYTRACER)

    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            shadow=False,
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(
            plane_size=(5.0, 5.0),
        ),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.3, 0.3, 0.3),
        ),
        surface=gs.surfaces.Smooth(
            color=(0.3, 0.8, 0.3),
        ),
    )
    heterogeneous = scene.add_entity(
        (
            gs.morphs.Sphere(
                radius=0.3,
            ),
            gs.morphs.Mesh(
                file="meshes/duck/duck.obj",
                scale=0.003,
                euler=(90.0, 0.0, 90.0),
            ),
        ),
    )
    camera = scene.add_camera(
        res=CAM_RES,
        pos=(0.0, 5.0, 2.6),
        lookat=(0.0, 0.0, 0.2),
        fov=55.0,
        GUI=show_viewer,
        debug=not IS_BATCHRENDER,
    )
    # The batch renderer has no built-in lighting, so add explicit lights; the rasterizer lights itself.
    if IS_BATCHRENDER:
        scene.add_light(
            pos=(0.0, 0.0, 1.5),
            dir=(1.0, 1.0, -2.0),
            directional=True,
            castshadow=True,
            cutoff=45.0,
            intensity=0.5,
        )
        scene.add_light(
            pos=(4.0, -4.0, 4.0),
            dir=(-1.0, 1.0, -1.0),
            directional=False,
            castshadow=True,
            cutoff=45.0,
            intensity=0.5,
        )

    scene.build(n_envs=n_envs)

    # The sphere variant fills the first environments and the duck the rest, placed on opposite sides so the duck
    # (yellow) occupies a known half of the image. The box (homogeneous) sits at the back of every environment.
    box_pos = np.array([[0.0, 1.4, 0.15], [0.4, 1.4, 0.15], [-0.4, 1.4, 0.15], [0.2, 1.4, 0.15]])
    het_pos = np.array([[-1.2, 0.3, 0.3], [-1.2, -0.3, 0.3], [1.2, 0.3, 0.3], [1.2, -0.3, 0.3]])
    if n_envs == 0:
        box.set_pos(box_pos[0])
        heterogeneous.set_pos(het_pos[0])
    else:
        box.set_pos(box_pos[:n_envs])
        heterogeneous.set_pos(het_pos[:n_envs])

    rgb = tensor_to_array(camera.render(rgb=True)[0])
    # The batch renderer returns one image per environment; the rasterizer composites all environments into one image.
    per_env = IS_BATCHRENDER and n_envs > 0
    if per_env:
        assert rgb.shape == (n_envs, *CAM_RES[::-1], 3)
        frames = list(rgb)
    else:
        assert rgb.shape == (*CAM_RES[::-1], 3)
        frames = [rgb]

    def duck_yellow(img):
        # Yellow-pixel mask isolating the (textured) duck variant from the plane, box and white sphere.
        return (img[..., 0].astype(int) > 120) & (img[..., 1].astype(int) > 120) & (img[..., 2].astype(int) < 110)

    # The homogeneous green box renders in every frame.
    for frame in frames:
        assert ((frame[..., 1].astype(int) - frame[..., 0].astype(int)) > 40).sum() > 0

    if per_env:
        # Distinct per-env variants and positions mean no two environments may render identically.
        for i in range(len(frames)):
            for j in range(i + 1, len(frames)):
                assert (frames[i] != frames[j]).any()
        # The duck variant is active in only a subset of environments, so it must not leak into the others: at least
        # one environment must show it and at least one must show none of it.
        counts = [int(duck_yellow(frame).sum()) for frame in frames]
        assert max(counts) > 3, f"duck variant never rendered; yellow per env={counts}"
        assert min(counts) <= max(counts) // 8, f"duck variant leaked into inactive envs; yellow per env={counts}"
    elif n_envs > 1:
        # Combined image: the duck variant (yellow) belongs to the environments on one side, so it must not be
        # duplicated into the sphere environments on the other side.
        half = rgb.shape[1] // 2
        yellow = duck_yellow(rgb)
        left, right = int(yellow[:, :half].sum()), int(yellow[:, half:].sum())
        assert max(left, right) > 3 * min(left, right), f"duck must render only in its env; yellow={left, right}"
    else:
        # Single environment: the duck variant is inactive there and must be masked out entirely; only the sphere shows.
        n_yellow = int(duck_yellow(rgb).sum())
        assert n_yellow <= 3, f"masked duck variant must not render; yellow={n_yellow}"

    for frame in frames:
        assert rgb_array_to_png_bytes(frame) == png_snapshot


@pytest.mark.parametrize(
    "renderer_type, is_debug",
    [
        (RENDERER_TYPE.RASTERIZER, False),
        (RENDERER_TYPE.RASTERIZER, True),
        (RENDERER_TYPE.BATCHRENDER_RASTERIZER, False),
        (RENDERER_TYPE.BATCHRENDER_RAYTRACER, False),
    ],
)
@pytest.mark.parametrize("segmentation_level", ["entity", "link", "geom"])
def test_segmentation_map(segmentation_level, is_debug, renderer_type, renderer, show_viewer):
    # A subclass stating no component leaves its base drawing the FEM entities
    class EmptyScopedRenderContext(FEMScopedRenderContext):
        def build(self):
            pass

    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            enable_collision=False,  # Disable many physics features to speedup compilation
        ),
        fem_options=gs.options.FEMOptions(
            use_implicit_solver=True,  # Implicit solver allows for larger timestep without failure on GPU backend
            n_pcg_iterations=40,  # Reduce number of iterations to speedup runtime
        ),
        coupler_options=gs.options.LegacyCouplerOptions(
            rigid_mpm=False,
            rigid_sph=False,
            rigid_pbd=False,
            rigid_fem=False,
            mpm_sph=False,
            mpm_pbd=False,
            fem_mpm=False,
            fem_sph=False,
        ),
        vis_options=gs.options.VisOptions(
            debug=is_debug,
            segmentation_level=segmentation_level,
        ),
        renderer=renderer,
        show_viewer=False,
        show_FPS=False,
    )

    robot = scene.add_entity(
        gs.morphs.URDF(
            file="urdf/simple/two_link_arm.urdf",
            pos=(-1.0, -1.0, 0.5),
            euler=(0, 0, 90),
        ),
    )

    # Each duck is drawn as its material decides, the liquid as a reconstructed surface, and in the debug view as its
    # kind of entity is by default, the kinematic duck drawing nothing since it is visual only.
    materials = (gs.materials.Rigid(),)
    if renderer_type == RENDERER_TYPE.RASTERIZER:
        materials = (
            *materials,
            gs.materials.FEM.Elastic(),
            gs.materials.MPM.Elastic(),
            gs.materials.PBD.Cloth(),
            gs.materials.SPH.Liquid(),
            gs.materials.Kinematic(),
        )

    ducks = []
    for i, material in enumerate(materials):
        col_idx, row_idx = i // 3 - 1, i % 3 - 1
        ducks.append(
            scene.add_entity(
                material=material,
                morph=gs.morphs.Mesh(
                    file="meshes/duck.obj",
                    scale=0.1,
                    pos=(col_idx * 0.5, row_idx * 0.5, 0.5),
                ),
                surface=gs.surfaces.Default(
                    color=np.random.rand(3),
                ),
            )
        )

    camera = scene.add_camera(
        # Using very low resolution to speed up rendering
        res=(128, 128),
        pos=(2.0, 0.0, 2.0),
        lookat=(0, 0, 0.5),
        fov=40,
        GUI=show_viewer,
        debug=is_debug,
    )
    scene.build()

    idx_dict = scene.segmentation_idx_dict
    # The kinematic duck is visual only, which the debug view leaves out
    debug_entities_idx = [
        entity.idx
        for entity in scene.entities
        if isinstance(entity.material, gs.materials.Rigid) or not isinstance(entity.material, gs.materials.Kinematic)
    ]
    if is_debug:
        # The debug view holds a key per collision geom of each rigid entity, and one per entity of the other kinds
        rigid_keys = set()
        for entity in scene.entities:
            if isinstance(entity.material, gs.materials.Rigid):
                for geom in entity.geoms:
                    rigid_keys.add(
                        {
                            "entity": entity.idx,
                            "link": (entity.idx, geom.link.idx),
                            "geom": (entity.idx, geom.link.idx, geom.idx),
                        }[segmentation_level]
                    )
        seg_keys = set(idx_dict.values()) - {-1}
        assert rigid_keys <= seg_keys
        with pytest.raises(gs.GenesisException, match="debug representations"):
            scene.rigid_solver.render_context.get_shapes(debug_vis_mode="tet")
        assert sorted(key if isinstance(key, int) else key[0] for key in seg_keys - rigid_keys) == [
            entity.idx for entity in scene.entities if not isinstance(entity.material, gs.materials.Kinematic)
        ]
    else:
        # Segmentation count: background(1) + URDF links/entity + duck materials. Rigid and Kinematic ducks hold tuple
        # keys at link/geom level, other ducks int keys. The URDF has 2 visual links. FEM entities hold per-visual-geom
        # tuple keys (entity.idx, i_g) only at "geom" level, and a plain int entity.idx at "link" and "entity" levels.
        n_rigid_like = sum(isinstance(m, gs.materials.Kinematic) for m in materials)
        n_fem_geom = (
            sum(isinstance(m, gs.materials.FEM.Elastic) for m in materials) if segmentation_level == "geom" else 0
        )
        seg_num = len(materials) + (2 if segmentation_level == "entity" else 3)
        assert len(idx_dict) == seg_num
        n_tuple_keys = sum(isinstance(seg_key, tuple) for seg_key in idx_dict.values())
        # At entity level no tuple keys; at link level: 2 URDF links + rigid-like ducks; at geom level additionally
        # one tuple per FEM visual geom (the FEM ducks have one each, so counting FEM entities suffices).
        assert n_tuple_keys == (0 if segmentation_level == "entity" else 2 + n_rigid_like + n_fem_geom)

    for i in range(2):
        scene.step()
        _, _, seg, _ = camera.render(rgb=False, depth=False, segmentation=True, colorize_seg=False, normal=False)
        seg = tensor_to_array(seg)
        if is_debug:
            # Some collision geoms hide behind others, so that every entity the physics sees shows in the image rather
            # than every key.
            seg_entities_idx = {
                seg_key if isinstance(seg_key, int) else seg_key[0]
                for seg_key in (idx_dict[seg_idx] for seg_idx in np.unique(seg.flat) if seg_idx > 0)
            }
            assert sorted(seg_entities_idx) == debug_entities_idx
        else:
            assert_equal(np.sort(np.unique(seg.flat)), np.arange(0, seg_num))


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER, RENDERER_TYPE.RAYTRACER])
def test_multi_submesh_fem_render(renderer_type, renderer, show_viewer, png_snapshot):
    CAM_RES = (256, 256)

    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            # RayTracer draws all rendered environments into one scene, so select env 0 alone to avoid superimposing
            # the two unspaced environments.
            rendered_envs_idx=[0] if renderer_type == RENDERER_TYPE.RAYTRACER else None,
            segmentation_level="geom",
        ),
        renderer=renderer,
        show_viewer=show_viewer,
        show_FPS=False,
    )
    # Every vertex of the scene must stay inside the camera frustum: the Apple Software Renderer misrasterizes
    # out-of-frustum geometry.
    fem = scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/trashbag_rope.glb",
            group_by_material=True,
        ),
        material=gs.materials.FEM.Cloth(),
    )
    camera = scene.add_camera(
        res=CAM_RES,
        pos=(0.6, 0.6, 0.55),
        lookat=(0.0, 0.0, 0.32),
        fov=45,
        GUI=show_viewer,
        denoise=False,
    )
    scene.build(n_envs=2)

    # Move the entity after build so rendering exercises the per-sub-mesh vertex update path. The second environment
    # holds it lower, so that each environment of a split render shows its own copy.
    fem.set_position([[0.0, 0.0, 0.2], [0.0, 0.0, 0.1]])

    # RayTracer is non-deterministic across GPUs: relax the pixel match for the color-like outputs
    if renderer_type == RENDERER_TYPE.RAYTRACER:
        png_snapshot.extension._std_err_threshold = 3.0
        png_snapshot.extension._blurred_kernel_size = 3

    if renderer_type == RENDERER_TYPE.RAYTRACER:
        # RayTracer only produces the RGB channel.
        rgb, *_ = camera.render(rgb=True)
        assert rgb_array_to_png_bytes(rgb) == png_snapshot
    else:
        (rgb_0, _), (depth_0, _), (seg_0, seg_1), (normal_0, _) = camera.render(
            rgb=True, depth=True, segmentation=True, colorize_seg=True, normal=True
        )
        # Each environment shows its own copy of the entity, held at a different height.
        is_fem_0, is_fem_1 = (seg.any(axis=-1) for seg in (seg_0, seg_1))
        assert is_fem_0.any() and is_fem_1.any()
        assert (is_fem_0 != is_fem_1).any()
        assert rgb_array_to_png_bytes(rgb_0) == png_snapshot
        assert rgb_array_to_png_bytes(as_grayscale_image(tensor_to_array(depth_0))) == png_snapshot
        assert rgb_array_to_png_bytes(normal_0) == png_snapshot

        # Segmentation ids are integer labels rasterized without anti-aliasing, so coverage is fixed by the OpenGL
        # fill rules and identical on every renderer: assert the map bit-exactly. This is the channel that proves
        # each sub-mesh reaches the renderer with its own id.
        png_snapshot.extension._std_err_threshold = 0.0
        png_snapshot.extension._ratio_err_threshold = 0.0
        png_snapshot.extension._blurred_kernel_size = 1
        assert rgb_array_to_png_bytes(seg_0) == png_snapshot


@pytest.mark.required
@pytest.mark.parametrize(
    "renderer_type",
    [RENDERER_TYPE.RASTERIZER, RENDERER_TYPE.BATCHRENDER_RASTERIZER, RENDERER_TYPE.BATCHRENDER_RAYTRACER],
)
def test_point_cloud(renderer_type, renderer, show_viewer):
    N_ENVS = 2
    CAM_RES = (256, 256)
    CAMERA_DIST = 8.0
    OBJ_OFFSET = 10.0
    BOX_HALFSIZE = 1.0
    SPHERE_RADIUS = 1.0

    IS_BATCHRENDER = renderer_type in (RENDERER_TYPE.BATCHRENDER_RASTERIZER, RENDERER_TYPE.BATCHRENDER_RAYTRACER)

    scene = gs.Scene(
        renderer=renderer,
        show_viewer=show_viewer,
        show_FPS=False,
    )
    if IS_BATCHRENDER:
        scene.add_light(
            pos=(0.0, 0.0, 1.5),
            dir=(1.0, 1.0, -2.0),
            directional=True,
            castshadow=True,
            cutoff=45.0,
            intensity=0.5,
        )
        scene.add_light(
            pos=(4.0, -4.0, 4.0),
            dir=(-1.0, 1.0, -1.0),
            directional=False,
            castshadow=True,
            cutoff=45.0,
            intensity=0.5,
        )
    scene.add_entity(
        gs.morphs.Sphere(
            radius=SPHERE_RADIUS,
            pos=(0.0, OBJ_OFFSET, 0.0),
            fixed=True,
        ),
    )
    scene.add_entity(
        gs.morphs.Box(
            size=(2.0 * BOX_HALFSIZE, 2.0 * BOX_HALFSIZE, 2.0 * BOX_HALFSIZE),
            pos=(0.0, -OBJ_OFFSET, 0.0),
            fixed=True,
        )
    )
    camera_sphere = scene.add_camera(
        res=CAM_RES,
        pos=(0.0, OBJ_OFFSET, CAMERA_DIST),
        lookat=(0.0, OBJ_OFFSET, 0.0),
        near=2.0,
        far=15.0,
        GUI=show_viewer,
    )
    camera_box_1 = scene.add_camera(
        res=CAM_RES,
        pos=(0.0, -OBJ_OFFSET, CAMERA_DIST),
        lookat=(0.0, -OBJ_OFFSET, 0.0),
        near=2.0,
        far=15.0,
        GUI=show_viewer,
    )
    camera_box_2 = scene.add_camera(
        res=CAM_RES,
        pos=np.array((CAMERA_DIST, CAMERA_DIST - OBJ_OFFSET, CAMERA_DIST)),
        lookat=(0.0, -OBJ_OFFSET, 0.0),
        near=2.0,
        far=15.0,
        GUI=show_viewer,
    )
    scene.build(n_envs=N_ENVS)

    if show_viewer:
        for camera in scene.visualizer.cameras:
            camera.render(rgb=True, depth=True)

    point_cloud, mask = camera_box_1.render_pointcloud(world_frame=False)
    assert point_cloud.shape == (N_ENVS, *CAM_RES, 3)
    point_cloud = point_cloud[mask]
    assert_allclose(CAMERA_DIST - point_cloud[:, 2], BOX_HALFSIZE, atol=1e-4)
    assert np.all(-BOX_HALFSIZE <= point_cloud[:, :2].min(axis=0))
    assert np.all(point_cloud[:, :2].max(axis=0) <= BOX_HALFSIZE)

    point_cloud, mask = camera_box_2.render_pointcloud(world_frame=False)
    assert point_cloud.shape == (N_ENVS, *CAM_RES, 3)
    point_cloud = point_cloud[mask]
    point_cloud = point_cloud @ gu.z_up_to_R(np.array((1.0, 1.0, 1.0)), np.array((0.0, 0.0, 1.0))).T
    point_cloud -= np.array((CAMERA_DIST, CAMERA_DIST, CAMERA_DIST))
    # FIXME: Tolerance must be increased whe using Apple's Software Rendering, probably due to an OpenGL bug...
    tol = 2e-4 if sys.platform == "darwin" else 1e-4
    assert_allclose(np.linalg.norm(point_cloud, ord=float("inf"), axis=-1), BOX_HALFSIZE, atol=tol)

    point_cloud, mask = camera_box_2.render_pointcloud(world_frame=True)
    assert point_cloud.shape == (N_ENVS, *CAM_RES, 3)
    point_cloud = point_cloud[mask]
    point_cloud += np.array((0.0, OBJ_OFFSET, 0.0))
    assert_allclose(np.linalg.norm(point_cloud, ord=float("inf"), axis=-1), BOX_HALFSIZE, atol=tol)

    # It is not possible to get higher accuracy because of tesselation
    point_cloud, mask = camera_sphere.render_pointcloud(world_frame=False)
    assert point_cloud.shape == (N_ENVS, *CAM_RES, 3)
    point_cloud = point_cloud[mask]
    assert_allclose(np.linalg.norm((0.0, 0.0, CAMERA_DIST) - point_cloud, axis=-1), SPHERE_RADIUS, atol=1e-2)


@pytest.mark.parametrize(
    "renderer_type",
    [RENDERER_TYPE.RASTERIZER, RENDERER_TYPE.BATCHRENDER_RASTERIZER, RENDERER_TYPE.BATCHRENDER_RAYTRACER],
)
def test_render_planes(tmp_path, png_snapshot, renderer_type, renderer):
    IS_BATCHRENDER = renderer_type in (RENDERER_TYPE.BATCHRENDER_RASTERIZER, RENDERER_TYPE.BATCHRENDER_RAYTRACER)

    for test_idx, (plane_size, tile_size) in enumerate(
        (
            ((3, 4.5), (0.5, 0.75)),
            ((3.0, 5.0), (5.0, 3.0)),
            ((4.0, 4.0), (1.0, 1.0)),
        )
    ):
        scene = gs.Scene(
            renderer=renderer,
            show_viewer=False,
            show_FPS=False,
        )
        if IS_BATCHRENDER:
            scene.add_light(
                pos=(0.0, 0.0, 1.5),
                dir=(1.0, 1.0, -2.0),
                directional=True,
                castshadow=True,
                cutoff=45.0,
                intensity=0.5,
            )
            scene.add_light(
                pos=(4.0, -4.0, 4.0),
                dir=(-1.0, 1.0, -1.0),
                directional=False,
                castshadow=True,
                cutoff=45.0,
                intensity=0.5,
            )
        scene.add_entity(
            gs.morphs.Plane(plane_size=plane_size, tile_size=tile_size),
        )
        camera = scene.add_camera(
            res=(256, 256),
            pos=(0.0, 0.0, 8),
            lookat=(0.0, 0.0, 0.0),
            fov=45,
            GUI=False,
        )
        scene.build()

        exporter = FrameImageExporter(tmp_path)
        rgba, depth, _, _ = camera.render(rgb=True, depth=False)
        exporter.export_frame_single_camera(test_idx, camera.idx, rgb=rgba, depth=depth)

    for image_file in sorted(tmp_path.rglob("*.png")):
        with open(image_file, "rb") as f:
            assert f.read() == png_snapshot


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
@pytest.mark.skipif(not IS_INTERACTIVE_VIEWER_AVAILABLE, reason=SKIP_NO_VIEWER)
def test_render_oversized_resolution(renderer):
    # Verify that ``render_offscreen`` honors the user-requested viewport size even when it exceeds the available
    # display area, by requesting a viewer larger than GitHub-hosted Apple M1 macos-15 runners can actually allocate
    # and checking the returned image dimensions still match the request.
    requested_res = (1920, 1440)
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            res=requested_res,
        ),
        renderer=renderer,
        show_viewer=True,
        show_FPS=False,
    )
    scene.build()
    viewer_window = scene.visualizer.viewer._window
    assert viewer_window.is_active
    rgb, *_ = viewer_window.render_offscreen(
        viewer_window._camera_node,
        viewer_window._renderer,
        rgb=True,
        depth=False,
        seg=False,
        normal=False,
    )
    assert rgb.shape[:2] == (requested_res[1], requested_res[0])


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
def test_context_isolation(renderer_type):
    # Each offscreen scene owns a separate GL context, but the platform's current-context state is process/thread
    # global. Tearing down one scene's renderer while another is mid-render - which happens under cyclic GC, or
    # when the render thread deletes a retired renderer - must leave the rendering scene's context untouched. Force
    # that interleaving by destroying scene B in the middle of scene A's render, and assert A renders exactly as it
    # does without the interference, rather than rendering on B's destroyed context or losing its context entirely.
    # The two scenes must own independent renderers, hence a fresh Rasterizer each rather than a shared instance.
    scene_a = gs.Scene(
        renderer=gs.renderers.Rasterizer(),
        show_viewer=False,
        show_FPS=False,
    )
    scene_a.add_entity(
        gs.morphs.Box(
            size=(0.3, 0.3, 0.3),
            pos=(0.0, 0.0, 0.5),
        )
    )
    camera_a = scene_a.add_camera(
        res=(64, 64),
        pos=(1.5, 1.5, 1.0),
        lookat=(0.0, 0.0, 0.0),
    )
    scene_a.build()
    rgb_reference = camera_a.render(rgb=True)[0]

    # Distinct content so that rendering A on B's context would be visibly wrong rather than coincidentally equal.
    scene_b = gs.Scene(
        renderer=gs.renderers.Rasterizer(),
        show_viewer=False,
        show_FPS=False,
    )
    scene_b.add_entity(
        gs.morphs.Box(
            size=(0.3, 0.3, 0.3),
            pos=(0.0, 0.0, 5.0),
        )
    )
    camera_b = scene_b.add_camera(
        res=(64, 64),
        pos=(1.5, 1.5, 1.0),
        lookat=(0.0, 0.0, 0.0),
    )
    scene_b.build()
    camera_b.render(rgb=True)

    # Destroy scene B right after scene A's renderer makes its context current, i.e. mid-render, then check the current
    # context directly: a stranded context does not necessarily corrupt the rendered pixels on every driver, so
    # asserting on pixels alone is not enough to catch it. 'save_current_context' returns a restore callable for the
    # current context, or None when none is current, so a stranded context surfaces as None here.
    renderer_a = scene_a.visualizer._rasterizer._renderer
    original_make_current = renderer_a.make_current
    renderer_c = None
    restore_after_destroy = None
    context_before_create, context_after_create = None, None

    def make_current_then_interfere():
        nonlocal renderer_c, restore_after_destroy, context_before_create, context_after_create
        original_make_current()
        if renderer_c is None:
            scene_b.destroy()
            restore_after_destroy = renderer_a.save_current_context()
            # Creating a context makes it current on some platforms, which must not take over the one of scene A either
            context_before_create = OpenGL.contextdata.getContext()
            renderer_c = OffscreenRenderer()
            context_after_create = OpenGL.contextdata.getContext()

    renderer_a.make_current = make_current_then_interfere
    rgb_after = camera_a.render(rgb=True)[0]
    renderer_c.delete()

    assert restore_after_destroy is not None
    assert context_after_create == context_before_create
    assert_pixel_match(
        rgb_after,
        rgb_reference,
        err_msg="Scene A rendered differently after another context was destroyed and created mid-render.",
    )


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
def test_camera_follow_entity(n_envs, renderer, show_viewer):
    CAM_RES = (100, 100)

    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            segmentation_level="entity",
            rendered_envs_idx=[max(n_envs - 1, 0)],
        ),
        renderer=renderer,
        show_viewer=False,
        show_FPS=False,
    )
    for pos in ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)):
        obj = scene.add_entity(
            gs.morphs.Box(
                size=(0.1, 0.1, 0.1),
                pos=pos,
            ),
        )
        cam = scene.add_camera(
            res=CAM_RES,
            pos=(0.0, 0.0, 0.0),
            lookat=(1.0, 0, 0.0),
            env_idx=1 if n_envs else None,
            GUI=show_viewer,
        )
        cam.follow_entity(obj, smoothing=None)
        cam.unfollow_entity()

    scene.build(n_envs=n_envs)

    for cam, obj in zip(scene.visualizer.cameras, scene.entities):
        cam.follow_entity(obj, smoothing=None)

    # First render
    seg_mask = None
    for entity_idx, cam in enumerate(scene.visualizer.cameras, 1):
        _, _, seg, _ = cam.render(rgb=False, segmentation=True)
        assert (np.unique(seg) == (0, entity_idx)).all()
        if seg_mask is None:
            seg_mask = seg != 0
        else:
            assert ((seg != 0) == seg_mask).all()

    # Second render - same
    for i, obj in enumerate(scene.entities):
        obj.set_pos((10.0, 0.0, i), envs_idx=([1] if n_envs else None))
    for entity_idx, cam in enumerate(scene.visualizer.cameras, 1):
        _, _, seg, _ = cam.render(rgb=False, segmentation=True)
        assert (np.unique(seg) == (0, entity_idx)).all()
        assert ((seg != 0) == seg_mask).all()

    # Third render - All objects but all different
    for i, obj in enumerate(scene.entities):
        obj.set_pos((0.1 * ((i // 2) % 2 - 1), 0.1 * (i % 2), 0.1 * i), envs_idx=([1] if n_envs else None))
    seg_masks = []
    for cam in scene.visualizer.cameras:
        _, _, seg, _ = cam.render(rgb=False, segmentation=True)
        assert (np.unique(seg) == np.arange(len(scene.entities) + 1)).all()
        seg_masks.append(seg != 0)
    assert np.diff(seg_masks, axis=0).any(axis=(1, 2)).all()

    # Track a trajectory over time
    for i in range(3):
        pos = 2.0 * (np.random.rand(3) - 0.5)
        quat = gu.rotvec_to_quat(np.pi * (np.random.rand(3) - 0.5))
        obj.set_pos(pos + np.array([10.0, 0.0, 0.0]), envs_idx=([1] if n_envs else None))
        obj.set_quat(quat, envs_idx=([1] if n_envs else None))
        _, _, seg, _ = cam.render(segmentation=True)
        assert (np.unique(seg) == (0, entity_idx)).all()
        assert not seg[tuple([*range(0, res // 3), *range(2 * res // 3, res)] for res in CAM_RES)].any()


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
def test_rod_cube_contact_arrows(renderer, png_snapshot, show_viewer):
    # The contact arrows of a slender rod scale with its thickness, those of a cube with its diagonal. Both start a
    # ten-thousandth into the ground, so that they touch it from the first step.
    PENETRATION = 1e-4
    ROD_RADIUS = 0.02
    CUBE_SIZE = 0.05

    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        renderer=renderer,
        show_viewer=False,
        show_FPS=False,
    )
    scene.add_entity(
        gs.morphs.Plane(
            # Software rendering backends misrasterize geometry reaching outside the frustum
            plane_size=(0.46, 0.26),
        ),
    )
    scene.add_entity(
        gs.morphs.Cylinder(
            radius=ROD_RADIUS,
            height=0.4,
            pos=(0.0, -0.05, ROD_RADIUS - PENETRATION),
            euler=(0.0, 90.0, 0.0),
        ),
        visualize_contact=True,
    )
    scene.add_entity(
        gs.morphs.Box(
            size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
            pos=(0.0, 0.08, 0.5 * CUBE_SIZE - PENETRATION),
        ),
        visualize_contact=True,
    )
    cam = scene.add_camera(
        res=(512, 288),
        pos=(0.3, -0.4, 0.3),
        lookat=(0.02, -0.03, 0.0),
        fov=40,
        GUI=show_viewer,
        debug=True,
    )
    scene.build()
    scene.step()

    rgb, *_ = cam.render()
    assert rgb_array_to_png_bytes(rgb) == png_snapshot


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
def test_camera_gimbal_lock_singularity(renderer, show_viewer):
    # Minimal scene
    scene = gs.Scene(
        renderer=renderer,
        show_viewer=show_viewer,
        show_FPS=False,
    )
    cam = scene.add_camera(
        pos=(0.0, -1.5, 5.0),
        lookat=(0.0, 0.0, 0.0),
    )
    scene.build()

    prev_right = None

    # Move camera through singularity along y-axis: y=-1.5 to y=1.5 (singularity at y=0)
    for i in range(7):
        cam.set_pose(pos=(0.0, -1.5 + i * 0.5, 5.0), lookat=(0.0, 0.0, 0.0))

        # Get the right vector (x-axis) from camera transform
        transform = cam.get_transform()
        right = transform[:3, 0]

        # Check direction with the previous one
        if prev_right is not None:
            assert torch.dot(prev_right, right) > 0.0

        prev_right = right

        # The extrinsics follow the camera: the lookat point lies on the optical axis, at the distance of the camera
        assert_allclose(cam.extrinsics @ (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, np.linalg.norm(cam.pos), 1.0), tol=1e-6)

    # Move camera through singularity along x-axis: x=-1.5 to x=1.5 (singularity at x=0)
    prev_right = None
    for i in range(7):
        cam.set_pose(pos=(-1.5 + i * 0.5, 0.0, 5.0), lookat=(0.0, 0.0, 0.0))

        # Get the right vector (x-axis) from camera transform
        transform = cam.get_transform()
        right = transform[:3, 0]

        # Check direction with the previous one
        if prev_right is not None:
            assert torch.dot(prev_right, right) > 0.0

        prev_right = right


@pytest.mark.slow  # ~250s
@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
@pytest.mark.parametrize("force_show_viewer", [False, True])
def test_rasterizer_env_separate(renderer, png_snapshot, show_viewer, force_show_viewer):
    if force_show_viewer and not IS_INTERACTIVE_VIEWER_AVAILABLE:
        pytest.skip(SKIP_NO_VIEWER)

    CAM_RES = (256, 256)
    RENDERED_ENVS = (1, 2)

    # One threshold for every frame. The viewer frame needs it, because its marker lines land on slightly different
    # pixels depending on the rasterizer.
    STD_ERR_THR = 1.5

    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            vis=gs.options.RigidVisOptions(
                link_frames=True,
            ),
        ),
        vis_options=gs.options.VisOptions(
            show_world_frame=True,
            split_envs=True,
            rendered_envs_idx=RENDERED_ENVS,
        ),
        viewer_options=gs.options.ViewerOptions(
            res=CAM_RES,
            run_in_thread=False,
            # A refresh period long enough for no refresh to fall between a setter and the frame drawn right after it
            refresh_rate=1,
            # Far enough back for the whole ground to fit in frame, as every camera below requires
            camera_pos=(3.0, 0.3, 2.0),
            camera_lookat=(0.0, 0.0, 0.4),
            enable_help_text=False,
            enable_default_keybinds=False,
        ),
        renderer=renderer,
        show_viewer=force_show_viewer,
        show_FPS=False,
    )
    scene.add_entity(
        gs.morphs.Plane(
            # Software rendering backends misrasterize geometry reaching outside the frustum, so every vertex of the
            # ground stays in frame from each camera below. Collision keeps its own infinite plane.
            plane_size=(1.4, 1.4),
        )
    )
    franka = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
        ),
        visualize_contact=True,
    )

    cam = scene.add_camera(
        res=CAM_RES,
        pos=(3.5, 0.0, 2.5),
        lookat=(0.0, 0.0, 0.5),
        fov=30,
        GUI=show_viewer,
    )
    cam_debug = scene.add_camera(
        res=CAM_RES,
        pos=(3.5, 0.0, 2.5),
        lookat=(0.0, 0.0, 0.5),
        fov=30,
        debug=True,
        GUI=show_viewer,
    )
    cam_bound = scene.add_camera(
        res=CAM_RES,
        pos=(3.5, 0.0, 2.5),
        lookat=(0.0, 0.0, 0.5),
        fov=30,
        GUI=show_viewer,
        env_idx=RENDERED_ENVS[1],
    )
    scene.build(n_envs=4, env_spacing=(0.3, 0.3))

    # The rendered environments hold an arm resting against the ground, whose contacts give the contact markers
    # something to draw, and an arm yawed a quarter turn and reaching sideways, so the two render as differently as the
    # arm's reach allows. The others hold resting arms of their own from a converged simulation.
    dofs_pos = np.array(
        (
            (-2.717, -1.763, -2.217, -2.566, 0.226, 2.933, 1.307, 0.017, 0.017),
            (1.728, -1.763, -2.157, -2.275, -0.327, 2.201, 1.833, 0.018, 0.018),
            (1.57, 1.0, 0.0, -0.5, 0.0, 1.5, 0.0, 0.04, 0.04),
            (-2.098, 1.763, -1.004, -2.421, -0.227, 2.850, -0.136, 0.020, 0.020),
        )
    )
    franka.set_dofs_position(dofs_pos)
    scene.step()

    # Capture viewer screenshot when the interactive viewer is enabled. The viewer syncs at most once per refresh
    # period, which the setter right before the step may just have used, so the frame of the step is synced explicitly.
    if force_show_viewer:
        scene.visualizer.update(force=True)
        viewer_window = scene.visualizer.viewer._window
        assert viewer_window.is_active
        viewer_window.switch_to()
        viewer_window.on_draw()
        viewer_rgb = viewer_window._renderer.jit.read_color_buf(*viewer_window._viewport_size)

        png_snapshot.extension._std_err_threshold = STD_ERR_THR
        assert rgb_array_to_png_bytes(viewer_rgb) == png_snapshot

        # The interactive viewer shows a setter right away, without stepping
        franka.set_dofs_position(np.roll(dofs_pos, 1, axis=0))
        viewer_window.on_draw()
        viewer_rgb_set = viewer_window._renderer.jit.read_color_buf(*viewer_window._viewport_size)
        scene.visualizer.update(force=True)
        viewer_window.on_draw()
        viewer_rgb_forced = viewer_window._renderer.jit.read_color_buf(*viewer_window._viewport_size)
        assert_equal(viewer_rgb_set, viewer_rgb_forced)
        # The contacts of the last step no longer hold once a setter moved the arms, so their markers go away until the
        # next step, as after a reset to the same state
        scene.reset(scene.get_state())
        viewer_window.on_draw()
        viewer_rgb_reset = viewer_window._renderer.jit.read_color_buf(*viewer_window._viewport_size)
        assert_equal(viewer_rgb_set, viewer_rgb_reset)
        franka.set_dofs_position(dofs_pos)
        scene.step()

    # Render both cameras
    rgb, *_ = cam.render(rgb=True)
    rgb_debug, *_ = cam_debug.render(rgb=True)
    assert rgb is not None and rgb_debug is not None

    assert rgb.shape == (len(RENDERED_ENVS), *CAM_RES, 3)
    assert rgb_debug.shape == (len(RENDERED_ENVS), *CAM_RES, 3)

    # Batched set_pose: keep side view for env 0, switch to top-down view for env 1
    rgb_before = rgb.copy()
    cam.set_pose(
        pos=[(3.5, 0.0, 2.5), (0.0, 0.0, 4.0)],
        lookat=[(0.0, 0.0, 0.5), (0.0, 0.0, 0.0)],
        up=[(0.0, 0.0, 1.0), (0.0, 1.0, 0.0)],
    )
    rgb_after, *_ = cam.render(rgb=True)
    assert rgb_after is not None
    assert rgb_after.shape == (len(RENDERED_ENVS), *CAM_RES, 3)

    # First env kept same pose — render should match; second env uses top-down view — render must differ
    assert np.abs(rgb_after[0].astype(np.float32) - rgb_before[0].astype(np.float32)).mean() < 1.0
    assert np.abs(rgb_after[1].astype(np.float32) - rgb_before[1].astype(np.float32)).mean() > 5.0

    # Setting the pose of the second rendered environment alone gives the same views
    cam.set_pose(
        pos=(3.5, 0.0, 2.5),
        lookat=(0.0, 0.0, 0.5),
        up=(0.0, 0.0, 1.0),
    )
    cam.set_pose(
        pos=(0.0, 0.0, 4.0),
        lookat=(0.0, 0.0, 0.0),
        up=(0.0, 1.0, 0.0),
        envs_idx=RENDERED_ENVS[1],
    )
    buffers_env = cam.render(rgb=True, depth=True, segmentation=True, normal=True)
    assert_equal(buffers_env[0], rgb_after)
    # A camera bound to a rendered environment renders that environment alone, as the batched camera does, whatever
    # its index among the rendered environments
    cam_bound.set_pose(
        pos=(0.0, 0.0, 4.0),
        lookat=(0.0, 0.0, 0.0),
        up=(0.0, 1.0, 0.0),
    )
    buffers_bound = cam_bound.render(rgb=True, depth=True, segmentation=True, normal=True)
    for buffer_bound, buffer_env in zip(buffers_bound, buffers_env):
        assert_equal(buffer_bound, buffer_env[1])
    with pytest.raises(gs.GenesisException):
        cam.set_pose(pos=(0.0, 0.0, 4.0), envs_idx=0)

    # Restore original camera pose for snapshot comparisons
    cam.set_pose(
        pos=(3.5, 0.0, 2.5),
        lookat=(0.0, 0.0, 0.5),
    )
    rgb, *_ = cam.render(rgb=True)
    assert rgb is not None

    # The camera without markers shows the robots alone in each environment
    png_snapshot.extension._std_err_threshold = STD_ERR_THR
    for rgb_i in rgb:
        assert rgb_array_to_png_bytes(rgb_i) == png_snapshot

    # The camera drawing the markers shows the frames and the contact arrows in each environment
    for rgb_debug_i in rgb_debug:
        assert rgb_array_to_png_bytes(rgb_debug_i) == png_snapshot

    # Debug and non-debug must differ: markers add pixels that change between the two
    for i, (rgb_i, rgb_debug_i) in enumerate(zip(rgb, rgb_debug)):
        marker_diff = np.abs(rgb_i.astype(np.float32) - rgb_debug_i.astype(np.float32))
        n_diff_pixels = np.sum(marker_diff.max(axis=-1) > 0)
        assert n_diff_pixels > 100, (
            f"Debug and non-debug too similar for env {i} ({n_diff_pixels} pixels differ) — markers not visible"
        )

    # Per-env renders must differ since robots have different joint configurations
    for env_rgb in (rgb, rgb_debug):
        env_diff = np.abs(env_rgb[0].astype(np.float32) - env_rgb[1].astype(np.float32))
        assert env_diff.mean() > 5.0, "Per-env renders are too similar — env isolation may be broken"

    # The markers drawn for other contacts, then cleared by a reset that brings back the first state, never show again
    franka.set_dofs_position(dofs_pos[::-1])
    for _ in range(2):
        scene.step()
    cam_debug.render(rgb=True)
    scene.reset()
    franka.set_dofs_position(dofs_pos)
    scene.step()
    rgb_debug_reset, *_ = cam_debug.render(rgb=True)
    assert_equal(rgb_debug_reset, rgb_debug)

    # The contacts of the latest step no longer hold after a reset, so their arrows, cyan and magenta, leave the arm
    # resting against the ground until the next step, while the frames of the links stay, and the arm in contact with
    # nothing renders as before.
    scene.reset(scene.get_state())
    rgb_debug_hidden, *_ = cam_debug.render(rgb=True)
    scene.step()
    rgb_debug_step, *_ = cam_debug.render(rgb=True)
    arrow_pixel_counts = []
    for rgb_debug_i in (rgb_debug, rgb_debug_hidden, rgb_debug_step):
        red, green, blue = np.moveaxis(rgb_debug_i[0], -1, 0)
        is_arrow = (blue > 120) & (((green > 120) & (red < 60)) | ((red > 120) & (green < 60)))
        arrow_pixel_counts.append(is_arrow.sum())
    assert arrow_pixel_counts[0] > 0 and arrow_pixel_counts[1] == 0 and arrow_pixel_counts[2] > 0
    assert (rgb_debug_hidden[0] != rgb[0]).any(axis=-1).sum() > 1000
    assert_equal(rgb_debug_hidden[1], rgb_debug[1])


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
@pytest.mark.parametrize("context_mode", ["sensor_only", "with_scene_camera", "with_viewer"])
def test_rasterizer_sensor_env_spacing_invariance(renderer, context_mode):
    if context_mode == "with_viewer" and not IS_INTERACTIVE_VIEWER_AVAILABLE:
        pytest.skip(SKIP_NO_VIEWER)

    CAM_RES = (128, 128)

    # The sensor and the scene camera below render each environment apart, and the window shows them side by side
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            res=CAM_RES,
            run_in_thread=False,
            camera_pos=(2.0, -2.0, 1.5),
            camera_lookat=(0.0, 0.0, 0.3),
            enable_help_text=False,
        ),
        renderer=renderer,
        show_viewer=context_mode == "with_viewer",
        show_FPS=False,
    )
    # The environments are spaced by a length that is no multiple of the 1 m checker tile of the floor, so a floor
    # pattern anchored to the world rather than to the environment would show in the images. The floors stay clear of
    # each other and fit in every frame below, as a software renderer misrasterizes geometry outside the frustum.
    scene.add_entity(
        gs.morphs.Plane(
            plane_size=(1.4, 1.4),
        ),
    )
    scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/duck.obj",
            scale=0.02,
            pos=(0.0, 0.0, 0.05),
            euler=(90.0, 90.0, 0.0),
            fixed=True,
        ),
    )
    scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.4, 0.3, 0.1),
            fixed=True,
        ),
        surface=gs.surfaces.Default(
            color=(0.8, 0.2, 0.2),
        ),
    )
    scene.add_entity(
        gs.morphs.Sphere(
            radius=0.15,
            pos=(-0.4, 0.2, 0.15),
            fixed=True,
        ),
        surface=gs.surfaces.Default(
            color=(0.2, 0.3, 0.9),
        ),
    )
    # The window draws the environments in one shared world, where a point light lights each of them differently, so
    # its frames are compared under the directional light alone
    scene.add_light(
        gs.lights.DirectionalLight(
            intensity=3.0,
            dir=(-1.0, -1.0, -2.0),
        ),
    )
    if context_mode != "with_viewer":
        scene.add_light(
            gs.lights.PointLight(
                intensity=5.0,
                color=(1.0, 0.5, 0.25),
                pos=(1.0, -1.0, 2.0),
            ),
        )
    sensor = scene.add_sensor(
        RasterizerCameraOptions(
            res=CAM_RES,
            pos=(2.0, -2.0, 1.5),
            lookat=(0.0, 0.0, 0.3),
            fov=40.0,
        )
    )
    if context_mode == "with_scene_camera":
        cam = scene.add_camera(
            res=CAM_RES,
            pos=(2.0, -2.0, 1.5),
            lookat=(0.0, 0.0, 0.3),
            fov=40.0,
            GUI=False,
        )
    scene.build(n_envs=2, env_spacing=(2.3, 2.3))

    # The environments hold the same state at different places of the grid, so their images must be the same down to
    # the shading and the shadows, which must show for the comparison to mean anything
    rgb = sensor.read().rgb
    assert rgb[0].float().std() > 10.0
    assert_equal(rgb[0], rgb[1])
    if context_mode == "with_scene_camera":
        rgb, *_ = cam.render(rgb=True)
        assert rgb[0].std() > 10.0
        assert_equal(rgb[0], rgb[1])
    if context_mode == "with_viewer":
        # The window lays the environments out side by side, each on its own floor, so from one viewpoint relative to
        # each environment it shows the same frame, up to where the shadow map is sampled. The viewpoint faces across
        # the row of environments, so the neighbour stays out of frame.
        viewer = scene.visualizer.viewer
        viewer_window = viewer._window
        frames = []
        for env_offset in scene.envs_offset:
            viewer.set_camera_pose(pos=(2.8, 0.0, 1.5) + env_offset, lookat=(0.0, 0.0, 0.3) + env_offset)
            frame, *_ = viewer_window.render_offscreen(
                viewer_window._camera_node, viewer_window._renderer, rgb=True, depth=False, seg=False, normal=False
            )
            frames.append(frame)
        assert frames[0].std() > 10.0
        assert_pixel_match(frames[0], frames[1])


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
@pytest.mark.parametrize("n_envs", [0, 2])
def test_rasterizer_offset_mesh_rotation(renderer, n_envs):
    scene = gs.Scene(
        renderer=renderer,
        show_viewer=False,
    )
    box = trimesh.creation.box(extents=(0.2, 0.2, 0.2)).apply_translation((1.0, 0.0, 0.0))
    # The box stands 1 m from the origin of its mesh, so a quarter turn about the vertical axis moves it onto the y
    # axis. The camera frames it there, far from where it would stand unturned.
    scene.add_entity(
        gs.morphs.MeshSet(
            files=(box,),
            euler=(0.0, 0.0, 90.0),
            fixed=True,
        ),
        surface=gs.surfaces.Default(
            color=(1.0, 0.0, 0.0),
        ),
    )
    sensor = scene.add_sensor(
        RasterizerCameraOptions(
            res=(64, 64),
            pos=(0.6, 1.0, 0.8),
            lookat=(0.0, 1.0, 0.0),
            fov=40.0,
        )
    )
    scene.build(n_envs=n_envs)

    assert (sensor.read().rgb[..., 28:36, 28:36, 0] > 100).all()


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
@pytest.mark.parametrize("n_envs", [0, 1, 2])
def test_video_recording_lifecycle(n_envs, tmp_path, monkeypatch, renderer, show_viewer):
    DT = 0.01
    # One frame every other step, so that a span of N_STEPS resolves 2 frames and the paused span below skips 2
    FPS = 50.0
    N_STEPS = 4

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.5, 0.0, 1.5),
            camera_lookat=(0.0, 0.0, 0.5),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, 0.0, 0.5),
        ),
    )
    cam = scene.add_camera(
        res=(64, 64),
        pos=(2.5, 0.0, 1.5),
        lookat=(0.0, 0.0, 0.5),
    )
    scene.build(n_envs=n_envs)
    # The box stands at a place of its own in each environment, which tells their videos apart
    if n_envs > 0:
        box.set_pos([[0.0, 0.3 * i_b, 0.5] for i_b in range(n_envs)])

    # Encoding is lossy, so the frames handed to the encoder are intercepted to compare them exactly
    frames_encoded = []
    write = VideoEncoder.write

    def write_intercepted(self, frame):
        frames_encoded.append(frame.copy())
        write(self, frame)

    monkeypatch.setattr("genesis.utils.video_encoder.VideoEncoder.write", write_intercepted)

    with pytest.raises(gs.GenesisException, match="Recording not started"):
        cam.stop_recording()
    with pytest.raises(gs.GenesisException, match="Recording not started"):
        cam.pause_recording()

    # A camera returning one image per environment writes one video for each
    video_suffixes = [f"_{i_b}" for i_b in range(n_envs)] if n_envs > 0 else [""]

    # One frame every 1 / FPS of simulated time, whether or not 'render' is ever called by the user
    cam.start_recording(save_to_filename=tmp_path / "paused.mp4", fps=FPS)
    with pytest.raises(gs.GenesisException, match="Recording already started"):
        cam.start_recording()
    for _ in range(N_STEPS):
        scene.step()
        cam.render()

    # A paused span leaves the video untouched, and starting again carries on with the very same file
    cam.pause_recording()
    with pytest.raises(gs.GenesisException, match="cannot change"):
        cam.start_recording(fps=2.0 * FPS)
    for _ in range(N_STEPS):
        scene.step()
    cam.start_recording()
    for _ in range(N_STEPS):
        scene.step()
    cam.stop_recording()

    # Refreshing the visualization after the step is what puts the state that step produced in the video: the last
    # frame is the final state itself, and the one before it is genuinely different
    rgb_final, *_ = cam.render(rgb=True, depth=False, segmentation=False, normal=False)
    assert rgb_final.shape == (*((n_envs,) if n_envs > 0 else ()), 64, 64, 3)
    n_videos = len(video_suffixes)
    frames_prev, frames_final = frames_encoded[-2 * n_videos : -n_videos], frames_encoded[-n_videos:]
    assert_equal(np.stack(frames_final), rgb_final.reshape((n_videos, 64, 64, 3)))
    for frame_prev, frame_final in zip(frames_prev, frames_final):
        assert (frame_prev != frame_final).any()
    if n_envs > 1:
        assert (frames_final[0] != frames_final[1]).any()

    # The two recorded spans each contribute one frame per cadence, and the paused one contributes none
    steps_per_frame = round(1.0 / (FPS * DT))
    for video_suffix in video_suffixes:
        with av.open(tmp_path / f"paused{video_suffix}.mp4") as container:
            stream = container.streams.video[0]
            assert stream.average_rate == FPS
            assert sum(1 for _ in container.decode(stream)) == 2 * N_STEPS // steps_per_frame

    # Recording again writes a separate video, and the framerate may differ from the previous one
    cam.start_recording(save_to_filename=tmp_path / "fast.mp4", fps=2.0 * FPS)
    for _ in range(N_STEPS):
        scene.step()
    cam.stop_recording()

    for video_suffix in video_suffixes:
        with av.open(tmp_path / f"fast{video_suffix}.mp4") as container:
            stream = container.streams.video[0]
            assert stream.average_rate == 2.0 * FPS
            # Twice the framerate resolves twice as many frames out of the same simulated span, capped at one per step
            assert sum(1 for _ in container.decode(stream)) == N_STEPS

    # Steps vetoed by another callback advance no simulated time, so they contribute no frame, and a recording that
    # never gets one leaves no file behind
    cam.start_recording(save_to_filename=tmp_path / "vetoed.mp4", fps=FPS)
    scene.register_pre_step_callback(lambda: True)
    for _ in range(N_STEPS):
        scene.step()
    cam.stop_recording()

    assert not list(tmp_path.glob("vetoed*"))


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
@pytest.mark.parametrize("split_envs", [True, False])
def test_light_per_env(split_envs, renderer, show_viewer, tol):
    N_ENVS = 4
    RES = 64
    CAM_HEIGHT = 4.0
    CAM_XY = 0.0 if split_envs else 0.6
    # Turns by 45 degrees around y
    TURN_RIGHT = gu.xyz_to_quat(np.array((0.0, np.pi / 4, 0.0)))
    TURN_LEFT = gu.xyz_to_quat(np.array((0.0, -np.pi / 4, 0.0)))

    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            background_color=(0.0, 0.0, 0.0),
            ambient_light=(0.0, 0.0, 0.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -3.0, 3.0),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    # A shared floor wholly in view of every camera, as software rendering backends require
    scene.add_entity(
        morph=gs.morphs.Plane(
            plane_size=(2.6, 2.6),
        ),
        surface=gs.surfaces.Rough(
            color=(0.5, 0.5, 0.5),
        ),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, 0.0, 0.1),
        ),
    )
    sun = scene.add_light(
        gs.lights.DirectionalLight(
            intensity=2.0,
            dir=(1.0, 0.0, -1.0),
        ),
    )
    sun_opposite = scene.add_light(
        gs.lights.DirectionalLight(
            intensity=gs.lights.Lux(2.0),
            dimmer=0.0,
            dir=(-1.0, 0.0, -1.0),
        ),
    )
    spot = scene.add_light(
        gs.lights.SpotLight(
            dimmer=0.0,
            quat=TURN_LEFT,
            inner_angle=30.0,
            outer_angle=40.0,
        ),
    )
    lamp = scene.add_light(
        gs.lights.PointLight(
            dimmer=0.0,
            pos=(0.0, 0.0, 1.0),
        ),
    )
    # Two bulbs over the box, one of a short range and one following the box
    glow = scene.add_light(
        gs.lights.PointLight(
            intensity=0.02,
            dimmer=0.0,
            pos=(0.0, 0.0, 0.3),
            range=0.4,
        ),
    )
    bulb = scene.add_light(
        gs.lights.PointLight(
            intensity=0.02,
            dimmer=0.0,
            pos=(0.0, 0.0, 0.2),
        ),
    )
    box.base_link.attach_light(bulb)
    tube = scene.add_light(
        gs.lights.AreaLight(
            intensity=2.0,
            dimmer=0.0,
            pos=(0.0, 0.0, 0.6),
            shape=gs.lights.Tube(
                length=0.8,
                radii=0.02,
            ),
        ),
    )
    cam = scene.add_camera(
        res=(RES, RES),
        pos=(CAM_XY, CAM_XY, CAM_HEIGHT),
        lookat=(CAM_XY, CAM_XY, 0.0),
        up=(0.0, 1.0, 0.0),
        fov=40.0,
        debug=not split_envs,
    )
    scene.build(n_envs=N_ENVS, env_spacing=(1.2, 1.2))
    rgb_init = cam.render()[0]

    sun.set_color(torch.tensor((1.0, 0.0, 0.0), dtype=gs.tc_float, device=gs.device), envs_idx=1)
    sun.set_dimmer(0.0, envs_idx=[2, 3])
    sun_opposite.set_dimmer(1.0, envs_idx=slice(-1, None))
    # The spot light aims at the box from the right in environments 0 and 1, and from the left in the others. The lamp
    # shines from the same places in every direction, and the lower end of the tube is on the same side.
    for light in (spot, lamp):
        light.set_pos((-0.6, 0.0, 0.6))
        light.set_pos([[0.6, 0.0, 0.6], [0.4, 0.0, 0.8]], envs_idx=slice(0, 2))
    spot.set_quat([TURN_RIGHT, TURN_RIGHT, TURN_LEFT, TURN_LEFT])
    tube.set_quat([TURN_RIGHT, TURN_RIGHT, TURN_LEFT, TURN_LEFT])
    glow.set_dimmer(1.0, envs_idx=[False, False, True, False])
    assert_allclose(sun.get_color(), ((1.0, 1.0, 1.0), (1.0, 0.0, 0.0), (1.0, 1.0, 1.0), (1.0, 1.0, 1.0)), tol=tol)
    assert_allclose(sun.get_color(envs_idx=1), ((1.0, 0.0, 0.0),), tol=tol)
    assert_equal(sun.get_dimmer(envs_idx=[0, 2]), (1.0, 0.0))
    assert_allclose(lamp.get_pos(envs_idx=slice(0, 2)), ((0.6, 0.0, 0.6), (0.4, 0.0, 0.8)), tol=tol)
    assert_allclose(spot.get_quat(envs_idx=0), (TURN_RIGHT,), tol=tol)
    rgb = cam.render()[0]
    images = rgb if split_envs else np.broadcast_to(rgb, (N_ENVS, *rgb.shape))
    envs_offset = np.zeros((N_ENVS, 3)) if split_envs else scene.envs_offset - scene.envs_offset[0]
    pixel_size = 2.0 * CAM_HEIGHT * np.tan(np.deg2rad(20.0)) / RES
    coords = (np.arange(RES) - 0.5 * (RES - 1)) * pixel_size
    x = CAM_XY + coords[None, None, :] - envs_offset[:, 0, None, None]
    y = CAM_XY - coords[None, :, None] - envs_offset[:, 1, None, None]
    # The patches of the ground on either side of the box, which it hides from the light coming from the other side
    is_right = (x > 0.17) & (x < 0.26) & (np.abs(y) < 0.05)
    is_left = (x < -0.17) & (x > -0.26) & (np.abs(y) < 0.05)
    is_ground = (np.abs(x) < 0.45) & (np.abs(y) < 0.45)
    is_lit = (x > -0.33) & (x < -0.24) & (np.abs(y) < 0.05)
    is_box_top = np.hypot(x, y) < 0.05
    is_far = is_ground & (np.hypot(x, y) > 0.3)

    assert_equal(images[2][is_far[2]], 0)
    assert (images[2][is_box_top[2]] > 0).all()
    assert_equal(images[0][is_right[0]], 0)
    assert_equal(images[1][is_ground[1]][..., 1:], 0)
    assert (images[0][is_lit[0]] > 0).all()
    assert_equal(images[1][is_lit[1]][..., 0], images[0][is_lit[0]][..., 0])
    assert_equal(images[3][is_left[3]], 0)
    assert (images[3][is_right[3]] > 0).all()
    if split_envs:
        assert_equal(images[1][..., 0], images[0][..., 0])

    # The sun alone in every environment, turned around in environment 1
    sun.set_color((1.0, 1.0, 1.0))
    sun.set_dimmer(1.0)
    for light in (sun_opposite, glow):
        light.set_dimmer(0.0)
    sun.set_dir((-1.0, 0.0, -1.0), envs_idx=1)
    assert_allclose(sun.get_dir(envs_idx=1), ((-np.sqrt(0.5), 0.0, -np.sqrt(0.5)),), tol=tol)
    rgb = cam.render()[0]
    images = rgb if split_envs else np.broadcast_to(rgb, (N_ENVS, *rgb.shape))
    for i_b in (0, 2, 3):
        assert_equal(images[i_b][is_right[i_b]], 0)
        assert (images[i_b][is_left[i_b]] > 0).all()
    assert (images[1][is_right[1]] > 0).all()
    assert_equal(images[1][is_left[1]], 0)
    sun.set_dimmer(0.0)

    # The spot light then the lamp alone, the shadow of the box falling away from them
    for light in (spot, lamp):
        light.set_dimmer(1.0)
        rgb = cam.render()[0]
        light.set_dimmer(0.0)
        images = rgb if split_envs else np.broadcast_to(rgb, (N_ENVS, *rgb.shape))
        for i_b, is_facing, is_behind in zip(
            range(N_ENVS), (is_right, is_right, is_left, is_left), (is_left, is_left, is_right, is_right)
        ):
            assert (images[i_b][is_facing[i_b]] > 0).all()
            assert_equal(images[i_b][is_behind[i_b]], 0)

    # The tube alone, brighter on the side of its lower end
    tube.set_dimmer(1.0)
    rgb = cam.render()[0]
    tube.set_dimmer(0.0)
    images = rgb if split_envs else np.broadcast_to(rgb, (N_ENVS, *rgb.shape))
    assert images[0][is_right[0]].min() > images[0][is_left[0]].max()
    assert images[2][is_left[2]].min() > images[2][is_right[2]].max()

    # The bulb alone, moved by the box to the right in environment 1 and to the left in environment 2
    bulb.set_dimmer(1.0)
    box.set_pos([[0.3, 0.0, 0.1], [-0.3, 0.0, 0.1]], envs_idx=[1, 2])
    rgb = cam.render()[0]
    # Two patches free of the box in every environment
    is_beside_right = (x > 0.12) & (x < 0.18) & (np.abs(y) > 0.15) & (np.abs(y) < 0.3)
    is_beside_left = (x < -0.12) & (x > -0.18) & (np.abs(y) > 0.15) & (np.abs(y) < 0.3)
    images = rgb if split_envs else np.broadcast_to(rgb, (N_ENVS, *rgb.shape))
    assert images[1][is_beside_right[1]].min() > images[1][is_beside_left[1]].max()
    assert images[2][is_beside_left[2]].min() > images[2][is_beside_right[2]].max()

    # A new attachment is drawn at once, here to the right of the box in environment 0
    bulb.detach()
    box.base_link.attach_light(bulb, pos=(0.3, 0.0, 0.2))
    rgb = cam.render()[0]
    images = rgb if split_envs else np.broadcast_to(rgb, (N_ENVS, *rgb.shape))
    assert images[0][is_beside_right[0]].min() > images[0][is_beside_left[0]].max()

    # A reset is drawn at once, with no light following a link that the reset moves too
    bulb.detach()
    sun.set_color(gs.lights.Kelvin(2700.0), envs_idx=1)
    cam.render()
    scene.reset()
    assert_equal(cam.render()[0], rgb_init)


@pytest.mark.required
def test_light_attachment(show_viewer, tol):
    TURN_RIGHT = gu.xyz_to_quat(np.array((0.0, np.pi / 4, 0.0)))
    TURN_LEFT = gu.xyz_to_quat(np.array((0.0, -np.pi / 4, 0.0)))

    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, -2.0, 1.5),
            camera_lookat=(0.5, 0.0, 0.2),
        ),
        show_viewer=show_viewer,
    )
    box = scene.add_entity(
        gs.morphs.Box(
            pos=(0.0, 0.0, 0.1),
            size=(0.2, 0.2, 0.2),
        ),
    )
    # A fixed link whose own frame is turned with respect to the pose of its entity
    post = scene.add_entity(
        gs.morphs.Box(
            pos=(1.0, 0.0, 0.1),
            offset_quat=TURN_RIGHT,
            fixed=True,
            size=(0.2, 0.2, 0.2),
        ),
    )
    sun = scene.add_light(
        gs.lights.DirectionalLight(),
    )
    bulb = scene.add_light(
        gs.lights.PointLight(
            pos=(0.0, 0.0, 0.2),
            quat=TURN_RIGHT,
        ),
    )
    beam = scene.add_light(
        gs.lights.DirectionalLight(),
    )
    # A light can be attached to another link before the build once detached
    post.base_link.attach_light(bulb)
    bulb.detach()
    box.base_link.attach_light(bulb)
    post.base_link.attach_light(beam)
    scene.build(n_envs=2)
    assert_allclose(bulb.get_pos(), (0.0, 0.0, 0.3), tol=tol)
    assert_allclose(bulb.get_quat(), TURN_RIGHT, tol=tol)
    assert_allclose(beam.get_dir(), (-np.sqrt(0.5), 0.0, -np.sqrt(0.5)), tol=tol)

    box.set_pos((0.3, 0.0, 0.1), envs_idx=1)
    assert_allclose(bulb.get_pos(), ((0.0, 0.0, 0.3), (0.3, 0.0, 0.3)), tol=tol)

    # A light attached after the build takes its given pose in the frame of the link
    box.base_link.attach_light(sun, quat=(1.0, 0.0, 0.0, 0.0))
    box.set_quat(TURN_LEFT)

    # A light detached right after its link moved stands where the link left it, and takes a position again
    bulb.detach()
    assert_allclose(sun.get_dir(), (np.sqrt(0.5), 0.0, -np.sqrt(0.5)), tol=tol)
    box.set_quat((1.0, 0.0, 0.0, 0.0))
    offset = 0.2 * np.sqrt(0.5)
    assert_allclose(bulb.get_pos(), ((-offset, 0.0, 0.1 + offset), (0.3 - offset, 0.0, 0.1 + offset)), tol=tol)
    bulb.set_pos((0.0, 1.0, 0.0), envs_idx=1)
    assert_allclose(bulb.get_pos(), ((-offset, 0.0, 0.1 + offset), (0.0, 1.0, 0.0)), tol=tol)

    # A step changes no light on a fixed link, which still follows the setters of the link
    lights = scene.read_lights()
    beam_tracker = lights.changelogs[2].track(StateChange.VISUAL)
    beam_tracker.pull()
    scene.step()
    scene.read_lights()
    assert beam_tracker.pull() is None
    post.set_quat(TURN_LEFT)
    scene.step()
    assert_allclose(beam.get_dir(), (0.0, 0.0, -1.0), tol=tol)
    assert beam_tracker.pull() is not None

    # A reset restores the lights of the environments it covers
    beam.set_dimmer(0.5)
    scene.reset(envs_idx=0)
    assert_allclose(bulb.get_pos(), ((0.0, 0.0, 0.3), (0.0, 1.0, 0.0)), tol=tol)
    assert_equal(beam.get_dimmer(), (1.0, 0.5))
    # The sun and the bulb remain changed, one attached and the other detached since the build
    assert_equal(lights.is_changed, ((True, True, False), (True, True, True)))
    scene.reset()
    assert_equal(beam.get_dimmer(), 1.0)
    assert_equal(lights.is_changed, (True, True, False))
    assert_allclose(bulb.get_pos(), (0.0, 0.0, 0.3), tol=tol)
    assert_allclose(bulb.get_quat(), TURN_RIGHT, tol=tol)

    # A light attached to a link, before or after the build, keeps following it after a reset
    for entity in (box, post):
        entity.set_quat(TURN_LEFT)
    assert_allclose(sun.get_dir(), (np.sqrt(0.5), 0.0, -np.sqrt(0.5)), tol=tol)
    assert_allclose(beam.get_dir(), (0.0, 0.0, -1.0), tol=tol)

    # A light standing in the world at the build returns to it once detached
    sun.detach()
    scene.reset()
    assert_allclose(sun.get_dir(), (0.0, 0.0, -1.0), tol=tol)
    assert_equal(lights.is_changed, (False, True, False))


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
@pytest.mark.parametrize("env_spacing", [(0.0, 0.0), (0.0, 1.2)])
def test_light_grid_view_shared_floor(env_spacing, renderer, show_viewer):
    RES = 64
    CAM_HEIGHT = 4.0

    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            rendered_envs_idx=[1, 2],
            background_color=(0.0, 0.0, 0.0),
            ambient_light=(0.0, 0.0, 0.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -3.0, 3.0),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(
            plane_size=(2.6, 2.6),
        ),
        surface=gs.surfaces.Rough(
            color=(0.5, 0.5, 0.5),
        ),
    )
    # A shared canopy spanning both rendered environments, exercising tiled shadow casting for shared primitives
    scene.add_entity(
        gs.morphs.Plane(
            pos=(-0.25, 0.5 * env_spacing[1], 0.3),
            plane_size=(0.12, env_spacing[1] + 0.4),
        ),
    )
    scene.add_entity(
        gs.morphs.Box(
            pos=(0.0, 0.0, 0.3),
            fixed=True,
            size=(0.2, 0.2, 0.2),
        ),
    )
    bulb = scene.add_light(
        gs.lights.PointLight(
            intensity=2.0,
            pos=(-0.6, 0.0, 0.9),
        ),
    )
    cam = scene.add_camera(
        res=(RES, RES),
        pos=(0.0, 0.0, CAM_HEIGHT),
        lookat=(0.0, 0.0, 0.0),
        up=(0.0, 1.0, 0.0),
        fov=40.0,
        debug=True,
    )
    scene.build(n_envs=3, env_spacing=env_spacing, n_envs_per_row=3)
    bulb.set_color([(0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
    rgb = cam.render()[0]

    coords = (np.arange(RES) - 0.5 * (RES - 1)) * 2.0 * CAM_HEIGHT * np.tan(np.deg2rad(20.0)) / RES
    x, y = coords[None, :], -coords[:, None]
    for env_y, i_channel in ((0.0, 0), (env_spacing[1], 0 if env_spacing[1] < gs.EPS else 1)):
        is_box_shadow = (np.abs(x - 0.3) < 0.05) & (np.abs(y - env_y) < 0.05)
        is_shared_shadow = (np.abs(x + 0.075) < 0.04) & (np.abs(y - (env_y - 0.18)) < 0.04)
        assert_equal(rgb[is_box_shadow], 0)
        assert_equal(rgb[is_shared_shadow], 0)
        is_lit = (np.abs(x + 0.4) < 0.05) & (np.abs(y - env_y) < 0.05)
        assert (rgb[is_lit][..., i_channel] > 0).all()
        assert_equal(np.delete(rgb[is_lit], i_channel, axis=-1), 0)


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
def test_light_types_units_and_shadows(renderer, show_viewer, tol):
    # Odd resolution puts a pixel center on the camera axis at (0, 0)
    RES = 65
    CENTRE = RES // 2
    CAM_HEIGHT = 3.5
    ILLUMINANCE = 2.0
    CANDELA = ILLUMINANCE
    POS = (0.0, 0.0, 1.0)
    AREA_HEIGHT = 0.2
    AREA_POS = (0.0, 0.0, AREA_HEIGHT)
    SHADOW_Y = 0.5
    SHADOW_POS = (-0.6, SHADOW_Y, 0.9)
    SHADOW_QUAT = gu.R_to_quat(gu.z_up_to_R(np.array((-1.0, 0.0, 1.0))))
    QUAT_FLIP_X = gu.xyz_to_quat(np.array((np.pi, 0.0, 0.0)))

    ELLIPSE = gs.lights.Disc(
        radii=(0.6, 0.1),
    )
    RECTANGLE = gs.lights.Rectangle(
        width=0.4,
        height=0.2,
    )
    ELLIPSOID = gs.lights.Sphere(
        radii=(0.6, 0.1, 0.3),
    )
    ELLIPTIC_TUBE = gs.lights.Tube(
        length=0.6,
        radii=(0.05, 0.1),
    )
    ELLIPSE_NIT = (
        ILLUMINANCE
        * np.sqrt((ELLIPSE.radii[0] ** 2 + AREA_HEIGHT**2) * (ELLIPSE.radii[1] ** 2 + AREA_HEIGHT**2))
        / (np.pi * ELLIPSE.radii[0] * ELLIPSE.radii[1])
    )
    NIT = ILLUMINANCE / np.pi
    SPOT_SOLID_ANGLE = 4.0 * np.pi * (2.0 * np.sin(np.deg2rad(15.0)) ** 2 + np.sin(np.deg2rad(30.0)) ** 2) / 3.0
    RANGE_SHARE = 1.0 - 1.0 / 1.1

    # Pure-Python photometry unit conversions, Kelvin temperature branches, and deprecated vis light conversions
    assert_allclose(gs.lights.DirectionalLight(intensity=gs.lights.Lux(ILLUMINANCE)).emission, ILLUMINANCE, tol=tol)
    assert_allclose(
        gs.lights.DirectionalLight(intensity=gs.lights.EV100(np.log2(ILLUMINANCE / 2.5))).emission,
        ILLUMINANCE,
        tol=tol,
    )
    assert_allclose(
        gs.lights.DirectionalLight(
            intensity=gs.lights.Nit(ILLUMINANCE / (np.pi * np.sin(np.deg2rad(5.0)) ** 2)),
            angular_diameter=10.0,
        ).emission,
        ILLUMINANCE,
        tol=tol,
    )
    assert_allclose(gs.lights.PointLight(intensity=gs.lights.Lumen(4.0 * np.pi * CANDELA)).emission, CANDELA, tol=tol)
    assert_allclose(gs.lights.PointLight(intensity=gs.lights.EV100(3.0 + np.log2(CANDELA))).emission, CANDELA, tol=tol)
    assert_allclose(
        gs.lights.SpotLight(
            intensity=gs.lights.Lumen(CANDELA * SPOT_SOLID_ANGLE),
            inner_angle=30.0,
            outer_angle=60.0,
        ).emission,
        CANDELA,
        tol=tol,
    )
    for shape in (RECTANGLE, ELLIPSE, ELLIPSOID, ELLIPTIC_TUBE):
        assert_allclose(
            gs.lights.AreaLight(intensity=gs.lights.Lumen(np.pi * NIT * shape.area), shape=shape).emission,
            NIT,
            tol=tol,
        )
    warm, warmer, cold = gs.lights.Kelvin(2700.0).rgb, gs.lights.Kelvin(2000.0).rgb, gs.lights.Kelvin(10000.0).rgb
    assert warm[2] < warm[1] < warm[0]
    assert_allclose(warm[0], 1.0, tol=tol)
    assert warmer[1] < warm[1] and warmer[2] < warm[2]
    assert cold[0] < cold[1] < cold[2]
    assert_allclose(cold[2], 1.0, tol=tol)
    assert_allclose(
        gs.options.vis.DirectionalLight(dir=(0.0, 0.0, -1.0), color=(1.0, 1.0, 1.0), intensity=ILLUMINANCE)
        .to_light()
        .emission,
        ILLUMINANCE,
        tol=tol,
    )
    assert_allclose(
        gs.options.vis.PointLight(pos=POS, color=(1.0, 1.0, 1.0), intensity=CANDELA).to_light().emission,
        CANDELA,
        tol=tol,
    )
    vis_spot = gs.options.vis.SpotLight(
        pos=POS, dir=(0.0, 0.0, -1.0), color=(1.0, 1.0, 1.0), intensity=CANDELA, cutoff=1.0
    ).to_light()
    assert_allclose(vis_spot.emission, CANDELA * ((1.0 - np.cos(np.deg2rad(1.0))) / 0.001) ** 2, tol=tol)

    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            background_color=(0.0, 0.0, 0.0),
            ambient_light=(0.0, 0.0, 0.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -3.0, 3.0),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            size=(1.4, 1.4, 0.02),
            pos=(0.0, 0.2, -0.01),
            fixed=True,
        ),
        surface=gs.surfaces.Rough(
            color=(0.5, 0.5, 0.5),
        ),
    )
    scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, SHADOW_Y, 0.3),
            fixed=True,
        ),
    )

    # One rendered light per distinct shader/shadow codepath: unshadowed control + spot, area, and point shadows
    shadow_lights = (
        gs.lights.PointLight(
            intensity=2.0,
            enable_shadows=False,
            pos=SHADOW_POS,
        ),
        gs.lights.SpotLight(
            intensity=5.0,
            pos=SHADOW_POS,
            quat=SHADOW_QUAT,
            outer_angle=89.0,
        ),
        gs.lights.AreaLight(
            intensity=20.0,
            pos=SHADOW_POS,
            quat=SHADOW_QUAT,
            shape=gs.lights.Disc(
                radii=0.2,
            ),
        ),
        gs.lights.PointLight(
            intensity=2.0,
            pos=SHADOW_POS,
        ),
    )
    # Matching illuminance at (0, 0) across directional, ranged point, spot cone, and area disc
    matched_lights = (
        gs.lights.DirectionalLight(
            intensity=ILLUMINANCE,
            enable_shadows=False,
        ),
        gs.lights.PointLight(
            intensity=CANDELA / RANGE_SHARE,
            enable_shadows=False,
            pos=POS,
            range=1.1,
        ),
        gs.lights.SpotLight(
            intensity=CANDELA,
            enable_shadows=False,
            pos=POS,
            inner_angle=5.0,
            outer_angle=20.0,
        ),
        gs.lights.AreaLight(
            intensity=ELLIPSE_NIT,
            enable_shadows=False,
            pos=AREA_POS,
            shape=ELLIPSE,
        ),
    )
    # Remaining area shape shader branches (rectangle, tube, ellipsoid)
    shape_lights = (
        gs.lights.AreaLight(
            intensity=NIT,
            enable_shadows=False,
            pos=AREA_POS,
            shape=RECTANGLE,
        ),
        gs.lights.AreaLight(
            intensity=NIT,
            enable_shadows=False,
            pos=(0.0, 0.0, AREA_HEIGHT + ELLIPTIC_TUBE.radii[1]),
            shape=ELLIPTIC_TUBE,
        ),
        gs.lights.AreaLight(
            intensity=NIT,
            enable_shadows=False,
            pos=(0.0, 0.0, AREA_HEIGHT + ELLIPSOID.radii[2]),
            shape=ELLIPSOID,
        ),
    )
    # Dark cutoffs: beyond range and behind flat area emitter
    dark_lights = (
        gs.lights.PointLight(
            intensity=CANDELA,
            enable_shadows=False,
            pos=POS,
            range=0.9,
        ),
        gs.lights.AreaLight(
            intensity=NIT,
            enable_shadows=False,
            pos=AREA_POS,
            quat=QUAT_FLIP_X,
            shape=RECTANGLE,
        ),
    )
    lights_options = (*shadow_lights, *matched_lights, *shape_lights, *dark_lights)
    n_envs = len(lights_options)
    for options in lights_options:
        scene.add_light(options)
    cam = scene.add_camera(
        res=(RES, RES),
        pos=(0.0, 0.0, CAM_HEIGHT),
        lookat=(0.0, 0.0, 0.0),
        up=(0.0, 1.0, 0.0),
        fov=40.0,
    )
    scene.build(n_envs=n_envs)
    for i_light, light in enumerate(scene.lights):
        light.set_dimmer(0.0, envs_idx=[i_b for i_b in range(n_envs) if i_b != i_light])
    rgb_shadow, rgb_matched, rgb_shape, rgb_dark = np.split(
        cam.render()[0],
        np.cumsum([len(shadow_lights), len(matched_lights), len(shape_lights)]),
    )
    rgb_sun, _, rgb_spot, rgb_ellipse = rgb_matched

    coords = (np.arange(RES) - CENTRE) * 2.0 * CAM_HEIGHT * np.tan(np.deg2rad(20.0)) / RES
    x, y = coords[None, :], -coords[:, None]
    is_shadow = (np.abs(x - 0.3) < 0.03) & (np.abs(y - SHADOW_Y) < 0.03)
    is_lit = (np.abs(x + 0.4) < 0.05) & (np.abs(y - SHADOW_Y) < 0.05)
    assert (rgb_shadow[:, is_lit] > 0).all()
    assert_equal(rgb_shadow[1:, is_shadow], 0)
    assert (rgb_shadow[0, is_shadow] > 0).all()

    is_ground = (np.abs(x) < 0.45) & (y > -0.45) & (y < 0.25)
    assert_equal(rgb_matched[:, CENTRE, CENTRE], rgb_sun[CENTRE, CENTRE])
    assert_equal(rgb_dark[:, is_ground], 0)

    # Spot cone: mid-band falls off strictly below reference and outer cone (> 20 deg) is dark
    r = np.hypot(x, y)
    is_spot_mid = is_ground & (r > 0.15) & (r < 0.25)
    is_spot_outer = is_ground & (r > 0.40)
    assert (rgb_spot[is_spot_mid] > 0).all() and (rgb_spot[is_spot_mid] < rgb_sun[is_spot_mid]).all()
    assert_equal(rgb_spot[is_spot_outer], 0)

    # Area shapes: lit, below infinite-plane ceiling, and elongated shapes brighter along their x axis
    is_far = (coords > 0.15) & (coords < 0.35)
    assert (rgb_shape[:, CENTRE, CENTRE] > 0).all()
    assert (rgb_shape[:, is_ground] < rgb_sun[is_ground]).all()
    assert (rgb_ellipse[CENTRE, is_far] > rgb_ellipse[is_far, CENTRE]).all()
    assert (rgb_shape[:2, CENTRE, is_far] > rgb_shape[:2, is_far, CENTRE]).all()


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
@pytest.mark.parametrize("split_envs", [True, False])
def test_light_shadows(split_envs, renderer, show_viewer, png_snapshot):
    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            background_color=(0.0, 0.0, 0.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -2.0, 2.5),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, -0.01),
            fixed=True,
            size=(1.6, 1.6, 0.02),
        ),
        surface=gs.surfaces.Rough(
            color=(0.6, 0.6, 0.6),
        ),
    )
    # A box floating above the floor, a wall standing on it and a translucent sheet
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.35, 0.25),
            fixed=True,
            size=(0.2, 0.2, 0.2),
        ),
        surface=gs.surfaces.Rough(
            color=(0.9, 0.4, 0.2),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, -0.1, 0.075),
            fixed=True,
            size=(0.03, 0.4, 0.15),
        ),
        surface=gs.surfaces.Rough(
            color=(0.2, 0.5, 0.9),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, -0.55, 0.25),
            fixed=True,
            size=(0.2, 0.2, 0.01),
        ),
        surface=gs.surfaces.Rough(
            color=(0.2, 0.9, 0.2, 0.5),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Sphere(
            pos=(-0.35, -0.45, 0.1),
            fixed=True,
            radius=0.1,
        ),
        surface=gs.surfaces.Rough(
            color=(0.8, 0.8, 0.3),
        ),
    )
    # A bulb, a spot light too wide for a single map, one that a larger map holds, and a panel turned about its axis
    bulb = scene.add_light(
        gs.lights.PointLight(
            intensity=0.1,
            pos=(-0.08, -0.1, 0.1),
        ),
    )
    wide_spot = scene.add_light(
        gs.lights.SpotLight(
            intensity=2.0,
            pos=(-0.5, 0.0, 0.8),
            inner_angle=80.0,
            outer_angle=88.0,
        ),
    )
    spot = scene.add_light(
        gs.lights.SpotLight(
            intensity=2.0,
            pos=(-0.4, 0.0, 0.7),
            inner_angle=50.0,
            outer_angle=58.0,
        ),
    )
    panel = scene.add_light(
        gs.lights.AreaLight(
            intensity=12.0,
            pos=(-0.5, 0.0, 0.9),
            quat=(0.94, 0.0, 0.0, 0.342),
            shape=gs.lights.Rectangle(
                width=0.8,
                height=0.2,
            ),
        ),
    )
    cam = scene.add_camera(
        res=(256, 256) if split_envs else (384, 256),
        pos=(0.0, -1.6, 2.6) if split_envs else (1.8, -2.0, 5.2),
        lookat=(0.0, 0.0, 0.0) if split_envs else (1.8, 0.9, 0.0),
        fov=40.0,
        debug=not split_envs,
    )
    # Each light shines in one environment alone, besides the bulb and the panel that a second one moves
    envs_light = (bulb, wide_spot, spot, panel, bulb, panel)
    n_envs = len(envs_light)
    scene.build(n_envs=n_envs, env_spacing=(1.8, 1.8), n_envs_per_row=2)
    for light in scene.lights:
        light.set_dimmer([float(env_light is light) for env_light in envs_light])
    # The bulb and the wide spot light far away, each giving half of the light, and the panel low on the other side.
    # Environments side by side share the texels of the maps, which hold no shadow from as far.
    scale = 10.0 if split_envs else 1.0
    for light, dimmer in ((bulb, 5e3), (wide_spot, 2.5e2)):
        light.set_pos((-15.0 * scale, 0.0, 17.0 * scale), envs_idx=4)
        light.set_dimmer(dimmer * scale**2, envs_idx=4)
    panel.set_pos((0.6, 0.3, 0.5), envs_idx=5)

    rgb = cam.render()[0]
    for image in rgb if split_envs else (rgb,):
        assert rgb_array_to_png_bytes(image) == png_snapshot
    # The far bulb lights the floor evenly up to the foot of the wall that faces it. A snapshot tolerates a dark line as
    # thin as the texels of a shadow map.
    if split_envs:
        assert np.ptp(rgb[4, 115:145, 100:126], axis=(0, 1)).max() < 5


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
def test_area_light_penumbra(renderer, show_viewer):
    RES = 64
    CAM_HEIGHT = 0.45
    CAM_FOV = 70.0
    LIGHT_HEIGHT = 1.0
    LIGHT_RADIUS = 0.2
    BLADE_HEIGHT = 0.5

    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            background_color=(0.0, 0.0, 0.0),
            ambient_light=(0.0, 0.0, 0.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, -2.0, 1.5),
            camera_lookat=(0.0, 0.0, 0.3),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(
            plane_size=(2.0, 2.0),
        ),
    )
    # A blade covering x < 0
    scene.add_entity(
        gs.morphs.Box(
            pos=(-0.5, 0.0, BLADE_HEIGHT),
            fixed=True,
            size=(1.0, 2.0, 0.002),
        ),
    )
    shapes = (
        gs.lights.Disc(
            radii=LIGHT_RADIUS,
        ),
        gs.lights.Sphere(
            radii=LIGHT_RADIUS,
        ),
        gs.lights.Rectangle(
            width=2.0 * LIGHT_RADIUS,
            height=2.0 * LIGHT_RADIUS,
        ),
        gs.lights.Tube(
            length=2.0 * LIGHT_RADIUS,
            radii=0.05,
        ),
    )
    # Each shape with shadows in its environment, paired with the same light without shadows as reference
    for enable_shadows in (True, False):
        for shape in shapes:
            scene.add_light(
                gs.lights.AreaLight(
                    intensity=gs.lights.Lumen(10.0),
                    enable_shadows=enable_shadows,
                    pos=(0.0, 0.0, LIGHT_HEIGHT),
                    shape=shape,
                )
            )
    cam = scene.add_camera(
        res=(RES, RES),
        pos=(0.0, 0.0, CAM_HEIGHT),
        lookat=(0.0, 0.0, 0.0),
        up=(0.0, 1.0, 0.0),
        fov=CAM_FOV,
    )
    n_shapes = len(shapes)
    scene.build(n_envs=2 * n_shapes)
    for i_light, light in enumerate(scene.lights):
        light.set_dimmer(0.0, envs_idx=[i_b for i_b in range(2 * n_shapes) if i_b != i_light])

    # The camera hangs below the blade and looks down -z, with x to the right of the image
    srgb = cam.render()[0][..., 0] / 255.0
    luminance = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    visibility = (luminance[:n_shapes] / luminance[n_shapes:]).mean(axis=1)
    x = (np.arange(RES) - 0.5 * (RES - 1)) * 2.0 * CAM_HEIGHT * np.tan(np.deg2rad(0.5 * CAM_FOV)) / RES

    # Seen from the floor, the edge of the blade draws a line across each shape, hiding the part of it on one side
    line = np.clip(x * (LIGHT_HEIGHT - BLADE_HEIGHT) / (BLADE_HEIGHT * LIGHT_RADIUS), -1.0, 1.0)
    visibility_round = 1.0 - (np.arccos(line) - line * np.sqrt(1.0 - line**2)) / np.pi
    visibility_linear = 0.5 * (1.0 + line)
    for i_shape, ref in enumerate((visibility_round, visibility_round, visibility_linear, visibility_linear)):
        assert_allclose(visibility[i_shape], ref, atol=0.05)


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
@pytest.mark.parametrize(
    "alpha_source, n_envs", [("color", 2), ("image_texture", 2), ("dynamic_texture", 0), ("dynamic_texture", 2)]
)
@pytest.mark.parametrize("red_alpha_u8", [0, 128])
@pytest.mark.parametrize("light_type", ["directional", "point", "spot"])
def test_surface_opacity_and_transmission(
    alpha_source, n_envs, red_alpha_u8, light_type, translucent_box_mesh, renderer, show_viewer
):
    # Alphas that 8-bit texels store exactly, so that every source gives the same opacity
    RED = (1.0, 0.0, 0.0, red_alpha_u8 / 255)
    BLUE = (0.0, 0.0, 1.0, 128 / 255)
    # The linear color of a glass, which lets through that share of each color of the light at each of its faces
    GLASS_LINEAR = np.array([0.8, 0.4, 0.1])
    # The dynamic texture of the blue box shows an opaque image in environment 0 when there are several, which the
    # translucent image of environment 1 must leave as it is
    blues_color = [BLUE] if alpha_source != "dynamic_texture" or n_envs == 0 else [(0.0, 0.0, 1.0, 1.0), BLUE]
    blues_alpha = np.array([color[3] for color in blues_color])[:, None]
    RES = 64
    # Wholly inside the field of view, high enough above the pair to project clear of the patch sampled below. Geometry
    # straddling the frustum boundary is misrasterized by software rendering backends, so it stays clear of the edge.
    PARKED = (0.0, 0.0, 1.2)
    CENTRE = slice(RES // 2 - 3, RES // 2 + 3)

    # Lighting the faces that the camera sees head-on keeps them clear of the edge of the shadow of their own box, and
    # the shadow of each box falls clear of the other box. The point and spot lights stand along the same direction from
    # the red box, the spot aiming at it, as bright on the slab below it.
    if light_type == "directional":
        light = gs.lights.DirectionalLight(
            intensity=5.0,
            dir=(-1.0, -1.0, -2.0),
        )
    elif light_type == "point":
        light = gs.lights.PointLight(
            intensity=255.0,
            pos=(3.3, 2.7, 5.9),
        )
    else:
        light = gs.lights.SpotLight(
            intensity=255.0,
            pos=(3.3, 2.7, 5.9),
            quat=gu.R_to_quat(gu.z_up_to_R(np.array((1.0, 1.0, 2.0)))),
            outer_angle=30.0,
        )

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            # The boxes are placed by hand and their overlap is what is measured, so nothing may pull them down
            gravity=(0.0, 0.0, 0.0),
        ),
        vis_options=gs.options.VisOptions(
            # Black leaves each surface worth exactly its own contribution, so the composite below needs no offset
            background_color=(0.0, 0.0, 0.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.5, 0.0, 0.5),
            camera_lookat=(0.0, 0.0, 0.5),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    scene.add_light(light)
    # The red box of a dynamic texture shows an opaque variant from build (auto opacity), while the blue one exercises
    # numeric opacity multiplying RGBA alpha (static image_texture and dynamic_texture at n_envs == 0) and forced
    # transparent mode preserving per-env dynamic alpha (n_envs == 2).
    if alpha_source == "color":
        surfaces = [
            gs.surfaces.Default(
                color=color,
            )
            for color in (RED, BLUE)
        ]
    elif alpha_source == "image_texture":
        surfaces = [
            gs.surfaces.Default(
                opacity=opacity,
                diffuse_texture=gs.textures.ImageTexture(
                    image_array=np.array([[color]]),
                ),
            )
            for color, opacity in ((RED, 1.0), ((*BLUE[:3], 160 / 255), 0.8))
        ]
    else:
        surfaces = [
            gs.surfaces.Default(
                opacity=opacity,
                diffuse_texture=gs.textures.DynamicTexture(
                    resolution=(4, 4),
                    variants=tuple(gs.textures.ColorTexture(color=color) for color in colors),
                    is_batched=is_batched,
                ),
            )
            for colors, is_batched, opacity in (
                ((RED[:3], RED), False, 1.0),
                ((BLUE[:3],), True, 0.8 if n_envs == 0 else "transparent"),
            )
        ]
    # A slab receiving the shadow of the red box, wholly in view of every camera: software rendering backends
    # misrasterize geometry straddling the edge of the view
    scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.4, 0.4, 0.02),
            pos=(0.35, -0.25, 0.1),
            fixed=True,
        ),
        surface=gs.surfaces.Rough(
            color=(0.3, 0.3, 0.3),
        ),
    )
    # Same size and lined up along the axis the camera sits on, so that the nearer one covers the farther one
    red = scene.add_entity(
        gs.morphs.MeshSet(
            files=(translucent_box_mesh,),
            pos=(0.6, 0.0, 0.5),
            scale=0.5,
        ),
        surface=surfaces[0],
    )
    blue = scene.add_entity(
        gs.morphs.MeshSet(
            files=(translucent_box_mesh,),
            pos=(-0.6, 0.0, 0.5),
            scale=0.5,
        ),
        surface=surfaces[1],
    )
    # An opaque box of the size of the red one, forced opaque over a translucent asset or dynamic texture so that it
    # casts the darkest shadow and blocks what lies behind it whatever its alpha
    occluder_surface = (
        gs.surfaces.Default(
            opacity="opaque",
            diffuse_texture=gs.textures.DynamicTexture(
                resolution=(4, 4),
                variants=(
                    gs.textures.ColorTexture(
                        color=RED,
                    ),
                ),
                is_batched=True,
            ),
        )
        if alpha_source == "dynamic_texture"
        else gs.surfaces.Default(
            opacity="opaque",
        )
    )
    occluder = scene.add_entity(
        gs.morphs.MeshSet(
            files=(translucent_box_mesh,),
            pos=PARKED,
            scale=0.5,
        ),
        surface=occluder_surface,
    )
    # A glass box of the size of the red one
    glass = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=PARKED,
        ),
        surface=gs.surfaces.Glass(
            color=tuple(1.055 * GLASS_LINEAR ** (1.0 / 2.4) - 0.055),
        ),
    )
    cam = scene.add_camera(
        res=(RES, RES),
        pos=(2.5, 0.0, 0.5),
        lookat=(0.0, 0.0, 0.5),
    )
    # Looking at the shadow of the red box on the slab
    cam_floor = scene.add_camera(
        res=(RES, RES),
        pos=(0.4, -1.1, 0.7),
        lookat=(0.4, -0.2, 0.11),
    )
    scene.build(n_envs=n_envs)
    # The red box of a dynamic texture is drawn opaque first, then shows its translucent variant
    if alpha_source == "dynamic_texture":
        cam_floor.render()
        red.set_texture(variant=1)

    def centre_patch(pos_red, pos_blue):
        red.set_pos(pos_red)
        blue.set_pos(pos_blue)
        scene.step()
        rgb, *_ = cam.render()
        return tensor_to_array(rgb)[..., CENTRE, CENTRE, :].mean(axis=(-3, -2))

    # Where the two overlap, the near surface composites over whatever the far one left, so the pair is worth the near
    # one plus what survives of the far one. A far surface painted before the near one keeps that contribution; painted
    # afterwards it fails the depth test and vanishes, leaving the near box alone.
    patch_red = centre_patch((0.6, 0.0, 0.5), PARKED)
    if alpha_source == "dynamic_texture":
        # When n_envs == 0, opacity=0.8 multiplies the batched RGBA alpha (160/255 * 0.8 == 128/255 == BLUE[3])
        blue.set_texture((*BLUE[:3], 160 / 255) if n_envs == 0 else blues_color)
        occluder.set_texture(RED)
    patch_blue = centre_patch(PARKED, (-0.6, 0.0, 0.5))
    patch_pair = centre_patch((0.6, 0.0, 0.5), (-0.6, 0.0, 0.5))
    assert_allclose(patch_pair, patch_red + (1.0 - RED[3]) * patch_blue, atol=1.0)

    # Rendering the same scene again gives the same image, whichever order two surfaces at the same depth end up in
    rgb, *_ = cam.render()
    assert_equal(cam.render()[0], rgb)

    # Bringing the blue box in front of the red one swaps which of the two composites over the other
    patch_blue_ahead = centre_patch(PARKED, (1.2, 0.0, 0.5))
    patch_pair_swapped = centre_patch((0.6, 0.0, 0.5), (1.2, 0.0, 0.5))
    assert_allclose(patch_pair_swapped, patch_blue_ahead + (1.0 - blues_alpha) * patch_red, atol=1.0)

    # Crossing the camera over to the other side reverses which one is in front just the same
    cam.set_pose(pos=(-2.5, 0.0, 0.5), lookat=(0.0, 0.0, 0.5))
    patch_red_across = centre_patch((0.6, 0.0, 0.5), PARKED)
    patch_blue_across = centre_patch(PARKED, (-0.6, 0.0, 0.5))
    patch_pair_across = centre_patch((0.6, 0.0, 0.5), (-0.6, 0.0, 0.5))
    assert_allclose(patch_pair_across, patch_blue_across + (1.0 - blues_alpha) * patch_red_across, atol=1.0)

    # A surface forced opaque blocks what lies behind it whatever the alpha of its asset or dynamic texture
    occluder.set_pos((-0.6, 0.0, 0.5))
    patch_occluder = centre_patch(PARKED, PARKED)
    assert_equal(centre_patch(PARKED, (0.6, 0.0, 0.5)), patch_occluder)
    occluder.set_pos(PARKED)

    # Each face of a translucent color blocks the share of the light that its alpha covers, its shadow ranging from none
    # when transparent to that of an opaque box of the same shape, and tints the rest by its linear color as much as its
    # alpha covers. The light crosses the two faces of the box, and the shares hold in linear light.
    def floor_patch(pos_red, pos_occluder):
        # The scene is rendered as it stands when no position is given
        if pos_red is not None:
            red.set_pos(pos_red)
            occluder.set_pos(pos_occluder)
            scene.step()
        rgb = tensor_to_array(cam_floor.render()[0])[..., CENTRE, CENTRE, :].mean(axis=(-3, -2)) / 255.0
        return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)

    blue.set_pos(PARKED)
    floor_lit = floor_patch(PARKED, PARKED)
    floor_dark = floor_patch(PARKED, (0.6, 0.0, 0.5))
    floor_shadowed = floor_patch((0.6, 0.0, 0.5), PARKED)
    red_passed = ((1.0 - RED[3]) * ((1.0 - RED[3]) + RED[3] * np.array(RED[:3]))) ** 2
    assert_allclose((floor_lit - floor_shadowed) / (floor_lit - floor_dark), 1.0 - red_passed, atol=0.02)

    # The shadow of a dynamic texture follows the variant shown, as soon as it is shown
    if alpha_source == "dynamic_texture":
        red.set_texture(variant=0)
        assert_allclose(floor_patch(None, None), floor_dark, atol=0.02)
        red.set_texture(variant=1)
        assert_allclose(floor_patch(None, None), floor_shadowed, atol=0.02)

    # Each of the two faces of a glass box lets through each color of the light as its linear color gives, less what its
    # interface reflects head-on, which its index of refraction gives
    glass.set_pos((0.6, 0.0, 0.5))
    floor_glass = floor_patch(PARKED, PARKED)
    f0 = ((glass.surface.ior - 1.0) / (glass.surface.ior + 1.0)) ** 2
    transmitted = ((1.0 - f0) * GLASS_LINEAR) ** 2
    assert_allclose((floor_lit - floor_glass) / (floor_lit - floor_dark), 1.0 - transmitted, atol=0.02)


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
@pytest.mark.parametrize("debug", [False, True])
def test_debug_view_transparency(debug, renderer, show_viewer):
    OPACITY = 0.7
    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            debug=True,
            background_color=(0.0, 0.0, 0.0),
            shadow=False,
            ambient_light=(1.0, 1.0, 1.0),
            lights=[],
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    slab = scene.add_entity(
        gs.morphs.Box(
            fixed=True,
            size=(0.4, 0.75, 0.2),
        ),
    )
    cube = scene.add_entity(
        spec=gs.entities.Rigid(
            morph=gs.morphs.Box(
                pos=(0.0, 0.0, 0.05),
                fixed=True,
                size=(0.1, 0.1, 0.1),
            ),
            surface=gs.surfaces.Default(
                color=(1.0, 0.0, 0.0),
                opacity=OPACITY,
            ),
            vis=gs.options.EntityVisOptions(
                debug=debug,
            ),
        ),
    )
    cam = scene.add_camera(res=(64, 64), pos=(0.0, -1.0, 0.45), lookat=(0.0, 0.0, 0.05), fov=45, debug=True)
    scene.build()

    # Sliding the slab underneath the cube reverses their centre depths without changing which surface is in front.
    colors = []
    for y in (-0.1, 0.1):
        slab.set_pos((0.0, y, -0.1))
        colors.append(tensor_to_array(cam.render()[0])[30:34, 30:34])
    assert_equal(colors[0], colors[1])

    # The cube must also remain visible inside the translucent collision mesh.
    slab.set_pos((0.0, 0.1, 0.05))
    nested = tensor_to_array(cam.render()[0])[30:34, 30:34]
    cube.set_pos((1.0, 0.0, 0.05))
    slab_only = tensor_to_array(cam.render()[0])[30:34, 30:34]
    assert (nested != slab_only).any(axis=-1).all()
    if not debug:
        assert (colors[0][..., :1] > colors[0][..., 1:]).all()
        slab.set_pos((0.0, 0.1, -0.1))
        behind = tensor_to_array(cam.render()[0])[30:34, 30:34]
        # The rasterizer rounds the composited colour to the nearest 8-bit value.
        assert_allclose(colors[0], (255 * OPACITY, 0, 0) + (1 - OPACITY) * behind, atol=1)


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
def test_debug_view_collision_geom_shadows(renderer, show_viewer):
    RES = 64
    CENTRE = slice(RES // 2 - 3, RES // 2 + 3)
    # Out of view, its shadow off the slab
    PARKED = (1.5, 0.0, 0.5)

    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(-0.5, -2.0, 2.0),
            camera_lookat=(-0.2, 0.0, 0.3),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    scene.add_light(
        gs.lights.DirectionalLight(
            intensity=5.0,
            dir=(-1.0, 0.0, -1.0),
        ),
    )
    # A slab receiving the shadows, wholly in view of the cameras: software rendering backends misrasterize geometry
    # straddling the edge of the view
    scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.3, 0.3, 0.02),
            pos=(-0.5, 0.2, -0.01),
            fixed=True,
        ),
        surface=gs.surfaces.Rough(
            color=(0.3, 0.3, 0.3),
        ),
    )
    # A sphere drawn as the scene looks, and a larger box drawn by the debug views, at the same place
    sphere = scene.add_entity(
        gs.morphs.Sphere(
            radius=0.1,
            pos=PARKED,
            fixed=True,
            collision=False,
        ),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.6, 0.6, 0.6),
            pos=PARKED,
            fixed=True,
            visualization=False,
        ),
    )
    # Looking down at a patch of the slab that the shadow of the box covers and that of the sphere leaves out, with the
    # sphere and the box out of view
    cam = scene.add_camera(
        res=(RES, RES),
        pos=(-0.5, 0.2, 3.0),
        lookat=(-0.5, 0.2, 0.0),
        up=(0.0, 1.0, 0.0),
        fov=8,
    )
    cam_debug = scene.add_camera(
        res=(RES, RES),
        pos=(-0.5, 0.2, 3.0),
        lookat=(-0.5, 0.2, 0.0),
        up=(0.0, 1.0, 0.0),
        fov=8,
        debug=True,
    )
    scene.build()

    # The view of the scene as it looks renders first, whose shadow map the debug view must not reuse
    floors = []
    for pos in (PARKED, (0.0, 0.0, 0.5)):
        sphere.set_pos(pos)
        box.set_pos(pos)
        scene.step()
        floors.append([tensor_to_array(c.render()[0])[CENTRE, CENTRE].mean(axis=(0, 1)) for c in (cam, cam_debug)])
    (floor_lit, floor_debug_lit), (floor, floor_debug) = floors
    # The shadow of the box darkens the patch in the debug view alone, the sphere leaving it lit in the other one
    assert_allclose(floor, floor_lit, atol=1.0)
    assert (floor_debug < 0.5 * floor_debug_lit).all()


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
def test_glass_tint(renderer, show_viewer):
    TINT = (1.0, 0.6, 0.3)
    IOR = 1.8
    RES = 64
    # An alpha that 8-bit texels store exactly
    VEIL_ALPHA = 128 / 255
    PARKED = (0.0, 0.0, 1.2)
    CENTRE = slice(RES // 2 - 3, RES // 2 + 3)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=0.02,
            lower_bound=(0.3, 1.2, 0.2),
            upper_bound=(0.9, 1.8, 0.8),
        ),
        vis_options=gs.options.VisOptions(
            # The shadow of a transparent surface on the board behind it would darken the board in the composite only
            shadow=False,
            background_color=(0.0, 0.0, 0.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.5, 0.0, 0.5),
            camera_lookat=(0.0, 0.0, 0.5),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    # A glass box, a liquid drawn with the surface of water by default, and a half-covering transmissive box, each with
    # a camera looking through it
    glass = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.5, 0.5, 0.5),
            pos=(0.6, 0.0, 0.5),
        ),
        surface=gs.surfaces.Glass(
            color=TINT,
            ior=IOR,
        ),
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.4, 0.4, 0.4),
            pos=(0.6, 1.5, 0.5),
        ),
        material=gs.materials.SPH.Liquid(
            sampler="regular",
        ),
    )
    veil = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.5, 0.5, 0.5),
            pos=(0.6, -1.5, 0.5),
        ),
        surface=gs.surfaces.BSDF(
            color=TINT,
            opacity=VEIL_ALPHA,
            ior=IOR,
            specular_trans=1.0,
        ),
    )
    board = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.5, 0.5, 0.5),
            pos=(-0.6, 0.0, 0.5),
        ),
        surface=gs.surfaces.Rough(
            color=(0.5, 0.5, 0.5),
        ),
    )
    cam_glass, cam_liquid, cam_veil = (
        scene.add_camera(
            res=(RES, RES),
            pos=(2.5, cam_y, 0.5),
            lookat=(0.0, cam_y, 0.5),
        )
        for cam_y in (0.0, 1.5, -1.5)
    )
    scene.build(n_envs=2)

    def centre_patch(cam, pos_board, show_surfaces):
        board.set_pos(pos_board)
        glass.set_pos((0.6, 0.0, 0.5) if show_surfaces else PARKED)
        veil.set_pos((0.6, -1.5, 0.5) if show_surfaces else (0.0, -1.5, 1.2))
        if show_surfaces:
            liquid.activate()
        else:
            liquid.deactivate()
        scene.step()
        rgb, *_ = cam.render()
        return tensor_to_array(rgb)[..., CENTRE, CENTRE, :].mean(axis=(-3, -2))

    # Seen head-on, each face of a transparent surface reflects the share of the light that its index of refraction
    # gives, and lets the rest through tinted by its color. The near and the far faces each scale the sRGB values of the
    # background by the encoding of that transmittance, over the share of the face that its opacity covers.
    for cam, cam_y, surface, tint, coverage in (
        (cam_glass, 0.0, glass.surface, TINT, 1.0),
        (cam_liquid, 1.5, liquid.surface, liquid.surface.texture.color, 1.0),
        (cam_veil, -1.5, veil.surface, TINT, VEIL_ALPHA),
    ):
        patch_alone = centre_patch(cam, PARKED, show_surfaces=True)
        patch_board = centre_patch(cam, (-0.6, cam_y, 0.5), show_surfaces=False)
        patch_pair = centre_patch(cam, (-0.6, cam_y, 0.5), show_surfaces=True)
        f0 = ((surface.ior - 1.0) / (surface.ior + 1.0)) ** 2
        tint = np.array(tint)
        transmittance = (1.0 - f0) * np.where(tint <= 0.04045, tint / 12.92, ((tint + 0.055) / 1.055) ** 2.4)
        transmittance = np.where(
            transmittance <= 0.0031308, 12.92 * transmittance, 1.055 * transmittance ** (1.0 / 2.4) - 0.055
        )
        transmittance = 1.0 - coverage + coverage * transmittance
        assert_allclose(patch_pair, patch_alone + transmittance**2 * patch_board, atol=0.5)

    # The glass encloses the water, but its centre lies behind the centre of the water. Drawing
    # the glass first must still show the water through the front face and report that face's depth.
    board.set_pos(PARKED)
    glass.set_pos((0.58, 1.5, 0.5))
    liquid.deactivate()
    scene.step()
    glass_rgb, glass_depth, *_ = cam_liquid.render(depth=True)
    liquid.activate()
    scene.step()
    filled_rgb, filled_depth, *_ = cam_liquid.render(depth=True)
    rgb, *_ = cam_liquid.render()
    assert_equal(filled_rgb, rgb)
    assert_allclose(filled_depth[..., CENTRE, CENTRE], glass_depth[..., CENTRE, CENTRE], atol=1e-5)
    red_empty = tensor_to_array(glass_rgb)[..., CENTRE, CENTRE, 0].mean(axis=(-2, -1))
    red_filled = tensor_to_array(filled_rgb)[..., CENTRE, CENTRE, 0].mean(axis=(-2, -1))
    assert (red_filled < red_empty).all()


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
@pytest.mark.parametrize("transmission", [False, True])
def test_double_sided_opacity(transmission, renderer, show_viewer):
    OPACITY = 128 / 255
    BLUE = (0.0, 0.0, 1.0)
    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            shadow=False,
            background_color=(0.0, 0.0, 0.0),
            ambient_light=(1.0, 1.0, 1.0),
            lights=[],
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Box(
            fixed=True,
            size=(0.5, 0.5, 0.5),
        ),
        surface=gs.surfaces.Default(color=(1.0, 1.0, 1.0), double_sided=True, opacity=OPACITY),
    )
    # The inner box is closer to one camera and farther from the other, while staying inside the white box.
    scene.add_entity(
        gs.morphs.Box(
            pos=(0.05, 0.0, 0.0),
            collision=False,
            fixed=True,
            size=(0.2, 0.2, 0.2),
        ),
        surface=gs.surfaces.Water(color=BLUE) if transmission else gs.surfaces.Default(color=BLUE, opacity=OPACITY),
    )
    # Opposite views exchange the near and far faces without changing the order of the mesh triangles.
    # A debug camera showing the visual meshes must blend their surfaces just like a regular camera.
    cameras = [
        scene.add_camera(res=(64, 64), pos=(x, 0.0, 0.0), lookat=(0.0, 0.0, 0.0), fov=30, debug=debug)
        for x, debug in ((-2.0, False), (2.0, True))
    ]
    scene.build()

    for camera in cameras:
        rgb, depth, *_ = camera.render(depth=True)
        assert_equal(rgb, camera.render()[0])
        pixels = tensor_to_array(rgb)
        # Each wall lets the same fraction of the background through. Each blend rounds to the nearest 8-bit value.
        assert_allclose(pixels[30:34, 20:24], 255 * (1 - (1 - OPACITY) ** 2), atol=1)
        # The blue box must show through the white walls without changing the depth of the planar front face.
        centre = pixels[30:34, 30:34]
        assert (centre[..., 2] > centre[..., 0]).all()
        # OpenGL returns single-precision depth regardless of simulation precision.
        assert_allclose(depth[30:34, 20:34], 2.0 - 0.25, tol=TOL_SINGLE)


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
@pytest.mark.parametrize("roughness", [0.04, 1.0])
def test_plane_reflection(roughness, renderer, show_viewer):
    RED = 0.8
    AMBIENT = 0.5
    RES = 256
    CENTRE = slice(RES // 2 - 3, RES // 2 + 3)

    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            # The shadow of the box would darken the floor along with its mirror image
            shadow=False,
            plane_reflection=True,
            background_color=(0.0, 0.0, 0.0),
            # Under a uniform light alone, every face of a dielectric shows its linear color scaled by that light
            ambient_light=(AMBIENT, AMBIENT, AMBIENT),
            lights=[],
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -1.0, 1.0),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    # A floor and a box wholly in view of the camera and of its mirror image, since a software renderer misdraws
    # geometry that leaves the view
    scene.add_entity(
        morph=gs.morphs.Plane(
            plane_size=(0.4, 0.4),
        ),
        surface=gs.surfaces.Default(
            color=(0.0, 0.0, 0.0),
            roughness=roughness,
        ),
    )
    # The camera sees the face of the box that looks back along the view direction mirrored by the floor
    box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.6, 0.6, 0.6),
            pos=(0.0, 1.6, 1.4),
            fixed=True,
        ),
        surface=gs.surfaces.Default(
            color=(RED, 0.0, 0.0),
        ),
    )
    cam = scene.add_camera(
        res=(RES, RES),
        pos=(0.0, -1.0, 1.0),
        lookat=(0.0, 0.0, 0.0),
    )
    scene.build()

    def floor_patch():
        rgb = tensor_to_array(cam.render()[0])[CENTRE, CENTRE] / 255.0
        return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).mean(axis=(0, 1))

    floor_mirrored = floor_patch()
    box.set_pos((50.0, 1.6, 1.4))
    floor_alone = floor_patch()

    # The floor adds the mirror image of the scene in linear light, weighted by the share of the light that a
    # dielectric surface of that roughness reflects at the view angle (the analytical fit of its environment BRDF)
    nv = np.cos(np.pi / 4)
    env_r = roughness * np.array([-1.0, -0.0275, -0.572, 0.022]) + np.array([1.0, 0.0425, 1.04, -0.04])
    env_a = min(env_r[0] ** 2, 2.0 ** (-9.28 * nv)) * env_r[0] + env_r[1]
    env_ab = np.array([-1.04, 1.04]) * env_a + env_r[2:]
    reflectance = 0.04 * env_ab[0] + env_ab[1]
    radiance = AMBIENT * ((RED + 0.055) / 1.055) ** 2.4
    assert_allclose(floor_mirrored - floor_alone, (reflectance * radiance, 0.0, 0.0), atol=1e-4)


@pytest.mark.required
def test_vertex_normals():
    # The geometry is flat, but the supplied shading normals describe a curved surface.
    primitive = Primitive(
        positions=[(0, 0, 0), (1, 0, 0), (0, 1, 0)],
        normals=[(0, 0, 1), (0.6, 0, 0.8), (0, 0.6, 0.8)],
    )
    context = OffscreenRenderer()
    context.make_current()
    try:
        primitive._add_to_context(env_offset_buffer=glGenBuffers(1))
        glBindBuffer(GL_ARRAY_BUFFER, primitive.buffers_id["normal"])
        data = glGetBufferSubData(GL_ARRAY_BUFFER, 0, primitive.normals.nbytes)
        assert_equal(data.view(primitive.normals.dtype).reshape(primitive.normals.shape), primitive.normals)
    finally:
        primitive.delete()
        context.make_uncurrent()
        context.delete()


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
def test_normal_map(renderer, show_viewer):
    TILT = np.deg2rad(40.0)
    AZIMUTH = np.deg2rad(30.0)
    RES = 64
    CENTRE = slice(RES // 2 - 4, RES // 2 + 4)

    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -3.0, 2.0),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    # A light coming from aside shades a surface differently for every direction its normal tilts towards
    scene.add_light(
        gs.lights.DirectionalLight(
            intensity=3.0,
            dir=(-0.3, 0.5, -1.0),
        ),
    )
    # A floor whose normal map holds a normal tilted by TILT towards its texture axes u and v, which run along x and y,
    # its components from -1 to 1 encoded from 0 to 255, and a floor tilted by as much
    tilt_uv = np.sin(TILT) * np.array([np.cos(AZIMUTH), np.sin(AZIMUTH)])
    normal_rgb = np.round((np.array([*tilt_uv, np.cos(TILT)]) + 1.0) * 127.5).astype(np.uint8)
    for x, normal, normal_texture in (
        (
            -1.0,
            (0.0, 0.0, 1.0),
            gs.textures.ImageTexture(image_array=np.tile(normal_rgb, (4, 4, 1)), encoding="linear"),
        ),
        (1.0, (*tilt_uv, np.cos(TILT)), None),
    ):
        scene.add_entity(
            morph=gs.morphs.Plane(
                pos=(x, 0.0, 0.0),
                normal=normal,
                plane_size=(1.0, 1.0),
            ),
            surface=gs.surfaces.Rough(
                color=(0.6, 0.6, 0.6),
                normal_texture=normal_texture,
            ),
        )
    # Each floor wholly in view of its camera, since a software renderer misdraws geometry that leaves the view
    cam_mapped, cam_tilted = (
        scene.add_camera(
            res=(RES, RES),
            pos=(x, 0.0, 2.0),
            lookat=(x, 0.0, 0.0),
            up=(0.0, 1.0, 0.0),
            fov=40,
        )
        for x in (-1.0, 1.0)
    )
    scene.build()

    patch_mapped, patch_tilted = (
        tensor_to_array(cam.render()[0])[CENTRE, CENTRE].mean(axis=(0, 1)) for cam in (cam_mapped, cam_tilted)
    )
    assert_allclose(patch_mapped, patch_tilted, atol=2.0)


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
def test_occlusion_map(renderer, show_viewer):
    AMBIENT = 0.2
    RES = 64
    CENTRE = slice(RES // 2 - 4, RES // 2 + 4)

    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            ambient_light=(AMBIENT, AMBIENT, AMBIENT),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -3.0, 2.0),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    scene.add_light(
        gs.lights.DirectionalLight(),
    )
    # A white floor whose occlusion map hides it from the ambient light, and the same floor without it
    for x, occlusion_texture in (
        (-1.0, gs.textures.ImageTexture(image_array=np.zeros((4, 4), np.uint8), encoding="linear")),
        (1.0, None),
    ):
        scene.add_entity(
            morph=gs.morphs.Plane(
                pos=(x, 0.0, 0.0),
                plane_size=(1.0, 1.0),
            ),
            surface=gs.surfaces.Rough(
                color=(1.0, 1.0, 1.0),
                occlusion_texture=occlusion_texture,
            ),
        )
    # Each floor wholly in view of its camera, since a software renderer misdraws geometry that leaves the view
    cam_occluded, cam_lit = (
        scene.add_camera(
            res=(RES, RES),
            pos=(x, 0.0, 2.0),
            lookat=(x, 0.0, 0.0),
            up=(0.0, 1.0, 0.0),
            fov=40,
        )
        for x in (-1.0, 1.0)
    )
    scene.build()

    # The floors take the same light from the lamp, seen from the same view, while the occluded one loses the ambient
    # light that its white surface diffuses
    patch_occluded, patch_lit = (
        tensor_to_array(cam.render()[0])[CENTRE, CENTRE] / 255.0 for cam in (cam_occluded, cam_lit)
    )
    radiance_occluded, radiance_lit = (
        np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).mean(axis=(0, 1))
        for rgb in (patch_occluded, patch_lit)
    )
    assert_allclose(radiance_lit - radiance_occluded, AMBIENT, tol=2e-3)


@pytest.mark.required
@pytest.mark.parametrize("renderer_type", [RENDERER_TYPE.RASTERIZER])
def test_fisheye_camera(renderer, show_viewer):
    CAM_POS = np.array((0.0, 0.0, 1.0))
    DIST = 2.0
    RADIUS = 0.2

    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            segmentation_level="entity",
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(-4.0, -4.0, 4.0),
            camera_lookat=(0.0, 0.0, 1.0),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    # Spheres seen at an angle theta from the line of sight of the cameras and an azimuth phi around it, in the frame of
    # OpenCV, which looks along +x of the world with its y axis down the image
    spheres_angle = np.deg2rad(((0.0, 0.0), (50.0, 30.0), (80.0, 200.0), (120.0, 100.0), (160.0, 300.0)))
    theta, phi = spheres_angle.T
    rays_cv = np.stack((np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)), axis=-1)
    spheres_pos = CAM_POS + DIST * rays_cv @ np.array(((0.0, -1.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)))
    spheres = [
        scene.add_entity(
            gs.morphs.Sphere(
                radius=RADIUS,
                pos=sphere_pos,
            ),
        )
        for sphere_pos in spheres_pos
    ]
    # The calibration of a fisheye lens at a quarter of its resolution, which sees about 90 degrees on either side, and
    # an equidistant fisheye seeing all around it. A camera sensor sees through the same lens, its view drawn.
    lens = gs.options.FisheyeLens(
        intrinsics=((132.94, 0.0, 203.87), (0.0, 132.91, 156.44), (0.0, 0.0, 1.0)),
        distortion=(0.0320, 0.00347, 0.000385, -0.000154),
    )
    cam_calibrated = scene.add_camera(
        res=(408, 316),
        pos=CAM_POS,
        lookat=CAM_POS + (1.0, 0.0, 0.0),
        lens=lens,
    )
    cam_sensor = scene.add_sensor(
        RasterizerCameraOptions(
            res=(408, 316),
            pos=CAM_POS,
            lookat=CAM_POS + (1.0, 0.0, 0.0),
            lens=lens,
            near=0.1,
            far=20.0,
            draw_debug=True,
        )
    )
    cam_equidistant = scene.add_camera(
        model="fisheye",
        res=(256, 256),
        pos=CAM_POS,
        lookat=CAM_POS + (1.0, 0.0, 0.0),
        fov=360.0,
    )
    scene.build()

    entities_seg_idx = {entity_idx: seg_idx for seg_idx, entity_idx in scene.segmentation_idx_dict.items()}
    for cam, spheres_drawn in ((cam_calibrated, spheres[:3]), (cam_equidistant, spheres)):
        _, depth, seg, _ = cam.render(rgb=False, depth=True, segmentation=True)
        points, _ = cam.render_pointcloud()
        (fx, _, cx), (_, fy, cy), _ = cam.intrinsics
        k1, k2, k3, k4 = cam.distortion
        for sphere, sphere_pos, (theta, phi) in zip(spheres_drawn, spheres_pos, spheres_angle):
            # The pixel holding the centre of the sphere, whose ray reaches the sphere at its radius from the centre, up
            # to the offset of the centre of the pixel and the facets of the mesh of the sphere
            theta_d = theta * (1.0 + k1 * theta**2 + k2 * theta**4 + k3 * theta**6 + k4 * theta**8)
            u, v = int(fx * theta_d * np.cos(phi) + cx), int(fy * theta_d * np.sin(phi) + cy)
            assert seg[v, u] == entities_seg_idx[sphere.idx]
            assert_allclose(depth[v, u], DIST - RADIUS, atol=5e-3)
            assert_allclose(np.linalg.norm(points[v, u] - sphere_pos), RADIUS, atol=5e-3)

    # The corners of the image of the equidistant fisheye lie beyond the rays pointing backwards, which no ray reaches
    _, depth, seg, _ = cam_equidistant.render(rgb=False, depth=True, segmentation=True)
    assert_equal(seg[[0, 0, -1, -1], [0, -1, 0, -1]], 0)
    assert_allclose(depth[[0, 0, -1, -1], [0, -1, 0, -1]], cam_equidistant.far, tol=1e-5)

    # The sensor renders what the camera does, up to the precision of its pose, and its view reaches the ray of the
    # corner of the image farthest from the principal point, between its clipping distances
    rgb, *_ = cam_calibrated.render(rgb=True)
    assert_allclose(cam_sensor.read().rgb, rgb, atol=2)
    (markers,) = scene.sim.render_context.get_markers()
    verts = tensor_to_array(markers.geometries[1].verts)
    assert_allclose(np.linalg.norm(verts, axis=-1).max(), 20.0, tol=1e-5)
    _, corners_angle = gu.fisheye_pixels_to_rays(
        np.array(((0.0, 0.0), (408.0, 0.0), (0.0, 316.0), (408.0, 316.0))),
        (132.94, 132.91, 203.87, 156.44),
        lens.distortion,
    )
    verts_angle = np.arctan2(np.linalg.norm(verts[:, :2], axis=-1), -verts[:, 2])
    assert_allclose(verts_angle.max(), corners_angle.max(), tol=1e-5)

    # The frustum of the camera bends as its view does, reaching the same ray at its far clipping distance
    frustum = scene.draw_debug_frustum(cam_calibrated)
    verts = tensor_to_array(frustum.geometries[0].verts)
    verts_far = verts[np.linalg.norm(verts, axis=-1) > 0.999 * cam_calibrated.far]
    verts_far_angle = np.arctan2(np.linalg.norm(verts_far[:, :2], axis=-1), -verts_far[:, 2])
    assert_allclose(verts_far_angle.max(), corners_angle.max(), tol=1e-5)


@pytest.mark.required
@pytest.mark.parametrize(
    "renderer_type, n_envs",
    [
        (RENDERER_TYPE.RASTERIZER, 0),
        (RENDERER_TYPE.RASTERIZER, 3),
        (RENDERER_TYPE.RAYTRACER, 0),
    ],
)
def test_entity_visibility(n_envs, renderer_type, renderer, show_viewer):
    IS_RAYTRACER = renderer_type == RENDERER_TYPE.RAYTRACER
    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            vis=gs.options.RigidVisOptions(
                link_frames=True,
            ),
        ),
        fem_options=gs.options.FEMOptions(
            vis=gs.options.FEMVisOptions(
                constraints=True,
            ),
        ),
        pbd_options=gs.options.PBDOptions(
            vis=gs.options.PBDVisOptions(
                constraints=True,
            ),
        ),
        vis_options=gs.options.VisOptions(
            segmentation_level="entity",
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, 0.0, 0.5),
            camera_lookat=(0.0, 0.0, 0.5),
        ),
        renderer=renderer,
        show_viewer=show_viewer,
    )
    rigid_box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, -0.35, 0.5),
            fixed=True,
        ),
        surface=gs.surfaces.Default(
            color=(0.8, 0.1, 0.1),
        ),
    )
    fem_sphere = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=0.12,
            pos=(0.0, 0.0, 0.5),
        ),
        material=gs.materials.FEM.Elastic(),
        surface=gs.surfaces.Default(
            color=(0.1, 0.7, 0.1),
        ),
    )
    pbd_box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, 0.35, 0.5),
        ),
        material=gs.materials.PBD.Elastic(),
        surface=gs.surfaces.Default(
            color=(0.1, 0.1, 0.8),
        ),
    )
    camera = scene.add_camera(
        res=(64, 64),
        pos=(2.0, 0.0, 0.5),
        lookat=(0.0, 0.0, 0.5),
        fov=45,
        denoise=False,
    )
    # Debug cameras draw all environments side by side, so env_spacing=(3, 3) and far=2.8 keep each camera's frustum
    # confined to its own environment without clipping into neighboring ones
    debug_cameras = [
        scene.add_camera(
            res=(64, 64),
            pos=(2.0, 0.0, 0.5),
            lookat=(0.0, 0.0, 0.5),
            fov=45,
            far=2.8,
            env_idx=i_b if n_envs > 0 else None,
            debug=True,
        )
        for i_b in range(max(n_envs, 1))
    ]
    cam_sensor = None
    if n_envs == 0 and not IS_RAYTRACER:
        cam_sensor = scene.add_sensor(
            RasterizerCameraOptions(
                res=(64, 64),
                pos=(2.0, 0.0, 0.5),
                lookat=(0.0, 0.0, 0.5),
                fov=45,
            )
        )
    scene.build(n_envs=n_envs, env_spacing=(3.0, 3.0))

    # Pin one FEM vertex with an offset target, fix one PBD particle, and apply an external wrench on rigid_box
    fem_sphere.set_vertex_constraints(
        verts_idx_local=[0],
        target_poss=fem_sphere.get_verts_pos()[..., [0], :]
        + torch.tensor([0.0, 0.0, 0.1], dtype=gs.tc_float, device=gs.device),
    )
    pbd_box.fix_particles(particles_idx_local=[0])
    scene.reset(scene.get_state())
    scene.sim.rigid_solver.apply_links_external_wrench(
        force=(1.0, 0.0, 0.0), torque=(1.0, 0.0, 0.0), links_idx=rigid_box.base_link_idx
    )

    # Refusals: foreign entity and envs_idx on non-parallelized scene
    with pytest.raises(gs.GenesisException, match="does not belong"):
        scene.sim.fem_solver.render_context.set_visible(rigid_box, False)
    if n_envs == 0:
        with pytest.raises(gs.GenesisException, match="non-parallelized"):
            rigid_box.set_visible(False, envs_idx=[0])

    entities = (rigid_box, fem_sphere, pbd_box)
    entities_seg_idx = {entity_idx: seg_idx for seg_idx, entity_idx in scene.segmentation_idx_dict.items()}
    seg_ids = tuple(entities_seg_idx[entity.idx] for entity in entities)

    def render_segs(is_debug=False):
        if is_debug:
            return np.stack([cam.render(rgb=False, segmentation=True)[2] for cam in debug_cameras], axis=0)
        _, _, seg, _ = camera.render(rgb=False, segmentation=True)
        return seg if n_envs > 0 else seg[None]

    def get_markers_state():
        markers = scene.sim.render_context.get_markers()
        frames = next(shape for shape in markers if isinstance(shape, Frames))
        fem_lines = next(shape for shape in markers if isinstance(shape, Lines))
        points_cnt = sum(shape.is_active.sum(dim=1) for shape in markers if isinstance(shape, Points))
        wrench_cnt = sum(shape.is_active.sum(dim=1) for shape in markers if isinstance(shape, (Arrows, CircularArrows)))
        return frames.is_active, fem_lines.is_active.sum(dim=1), points_cnt, wrench_cnt

    seg_normal_init = render_segs(is_debug=False)
    seg_debug_init = render_segs(is_debug=True)
    rgb_init = camera.render(rgb=True)[0] if IS_RAYTRACER else None
    sensor_rgb_init = None if cam_sensor is None else cam_sensor.read().rgb.clone()
    frames_active, lines_cnt, pts_cnt, wrench_cnt = get_markers_state()
    assert frames_active is None or frames_active.all()
    assert_equal(lines_cnt, 1)
    assert_equal(pts_cnt, 2)
    assert_equal(wrench_cnt, 2)
    for seg_id in seg_ids:
        assert (seg_normal_init == seg_id).any(axis=(1, 2)).all()
        assert (seg_debug_init == seg_id).any(axis=(1, 2)).all()

    if n_envs == 0:
        # Hiding each entity removes it from normal view, debug view, markers, and camera sensor / raytracer output
        with torch.inference_mode():
            for entity in entities:
                entity.set_visible(False)
        for entity in entities:
            assert_equal(entity.get_visible(), False)
        frames_active, lines_cnt, pts_cnt, wrench_cnt = get_markers_state()
        assert_equal(frames_active, [[False]])
        assert_equal(lines_cnt, [0])
        assert_equal(pts_cnt, [0])
        assert_equal(wrench_cnt, [0])
        assert_equal(render_segs(is_debug=False), 0)
        assert_equal(render_segs(is_debug=True), 0)
        if IS_RAYTRACER:
            rgb_hidden = camera.render(rgb=True)[0]
            for seg_id in seg_ids:
                mask = seg_normal_init[0] == seg_id
                assert np.abs(rgb_hidden.astype(float) - rgb_init.astype(float))[mask].mean() > 15.0
        else:
            assert not torch.equal(cam_sensor.read().rgb, sensor_rgb_init)

        # Showing entities again outside inference_mode restores visibility and markers
        for entity in entities:
            entity.set_visible(True)
            assert_equal(entity.get_visible(), True)
        frames_active, lines_cnt, pts_cnt, wrench_cnt = get_markers_state()
        assert frames_active is None or frames_active.all()
        assert_equal(lines_cnt, [1])
        assert_equal(pts_cnt, [2])
        assert_equal(wrench_cnt, [2])
        assert_equal(render_segs(is_debug=False), seg_normal_init)
        assert_equal(render_segs(is_debug=True), seg_debug_init)
        if IS_RAYTRACER:
            rgb_restored = camera.render(rgb=True)[0]
            for seg_id in seg_ids:
                mask = seg_normal_init[0] == seg_id
                assert np.abs(rgb_restored.astype(float) - rgb_init.astype(float))[mask].mean() < 5.0
        else:
            assert_equal(cam_sensor.read().rgb, sensor_rgb_init)
    else:
        # Hide each entity in a distinct subset of environments, including calls inside inference_mode
        with torch.inference_mode():
            rigid_box.set_visible(False, envs_idx=[1])
            fem_sphere.set_visible(torch.tensor([True, False, False], device=gs.device))
            pbd_box.set_visible(False, envs_idx=[0, 2])
        expected = ([True, False, True], [True, False, False], [False, True, False])
        for entity, exp in zip(entities, expected):
            assert_equal(entity.get_visible(), exp)
        frames_active, lines_cnt, pts_cnt, wrench_cnt = get_markers_state()
        assert_equal(frames_active, [[True], [False], [True]])
        assert_equal(lines_cnt, [1, 0, 0])
        assert_equal(pts_cnt, [1, 1, 0])
        assert_equal(wrench_cnt, [2, 0, 2])
        for is_debug in (False, True):
            seg = render_segs(is_debug=is_debug)
            for seg_id, exp in zip(seg_ids, expected):
                assert_equal((seg == seg_id).any(axis=(1, 2)), exp)

        # Stepping keeps masked rigid and deformable entities hidden across pose refreshes
        scene.step()
        seg_stepped = render_segs(is_debug=False)
        for seg_id, exp in zip(seg_ids, expected):
            assert_equal((seg_stepped == seg_id).any(axis=(1, 2)), exp)

        # Updating visibility outside inference_mode works cleanly
        rigid_box.set_visible(True, envs_idx=[1])
        assert_equal(rigid_box.get_visible(), [True, True, True])
        frames_active, _, _, _ = get_markers_state()
        assert frames_active is None or frames_active.all()
        assert (render_segs(is_debug=False)[1] == seg_ids[0]).any()

        # Partial reset restores visibility and markers only in the reset environment
        scene.reset(envs_idx=[1])
        assert_equal(fem_sphere.get_visible(), [True, True, False])
        assert_equal(pbd_box.get_visible(), [False, True, False])
        _, lines_cnt, pts_cnt, _ = get_markers_state()
        assert_equal(lines_cnt, [1, 1, 0])
        assert_equal(pts_cnt, [1, 2, 0])
        seg_partial = render_segs(is_debug=False)
        assert_equal((seg_partial == seg_ids[1]).any(axis=(1, 2)), [True, True, False])
        assert_equal((seg_partial == seg_ids[2]).any(axis=(1, 2)), [False, True, False])

        # Full reset restores all entities and markers across all environments
        scene.reset()
        for entity in entities:
            assert_equal(entity.get_visible(), [True, True, True])
        frames_active, lines_cnt, pts_cnt, _ = get_markers_state()
        assert frames_active is None or frames_active.all()
        assert_equal(lines_cnt, 1)
        assert_equal(pts_cnt, 2)
        assert_equal(render_segs(is_debug=False), seg_normal_init)
        assert_equal(render_segs(is_debug=True), seg_debug_init)
