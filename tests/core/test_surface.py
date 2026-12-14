import numpy as np
import pytest
import trimesh
from pydantic import BaseModel

import genesis as gs
import genesis.utils.mesh as mu
from genesis.engine.mesh import Mesh
from genesis.options.surfaces import DiffuseSurface, Surface
from genesis.options.textures import ColorTexture, DynamicTexture, ImageTexture

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.required
def test_surface_shortcut_resolution(tmp_path):
    # Plastic family: color resolves to diffuse_texture; the Rough subclass roughness default (1.0) feeds
    # roughness_texture and default_roughness.
    rough = gs.surfaces.Rough(color=(0.4, 0.4, 0.4))
    assert rough.color == (0.4, 0.4, 0.4)
    assert rough.roughness == 1.0
    assert rough.diffuse_texture.color == (0.4, 0.4, 0.4)
    assert rough.roughness_texture.color == (1.0,)
    assert rough.default_roughness == 1.0

    # Glass: color resolves to specular_texture and the thickness shortcut is honored on the same path.
    glass = gs.surfaces.Glass(color=(0.6, 0.8, 1.0), thickness=0.02)
    assert glass.specular_texture.color == (0.6, 0.8, 1.0)
    assert glass.thickness_texture.color == (0.02,)

    # BSDF exercises multiple shortcuts at once.
    bsdf = gs.surfaces.BSDF(color=(0.2, 0.3, 0.4), roughness=0.3, metallic=0.5)
    assert bsdf.diffuse_texture.color == (0.2, 0.3, 0.4)
    assert bsdf.roughness_texture.color == (0.3,)
    assert bsdf.metallic_texture.color == (0.5,)
    assert bsdf.default_roughness == 0.3

    # Emission: color resolves to emissive_texture.
    emit = gs.surfaces.Emission(color=(1.0, 1.0, 0.0))
    assert emit.emissive_texture.color == (1.0, 1.0, 0.0)
    # An emission read from an HDR file keeps its path rather than pixels, which no part of the resolution reads
    hdr_path = tmp_path / "sky.hdr"
    hdr_path.touch()
    hdr_emit = gs.surfaces.Emission(
        emissive_texture=gs.textures.ImageTexture(
            image_path=str(hdr_path),
            encoding="linear",
        ),
    )
    assert hdr_emit.emissive_texture.image_path == str(hdr_path)
    # The renderers that read no HDR file draw the emission white
    assert_allclose(hdr_emit.get_rgba().color, 1.0, tol=gs.EPS)
    # An HDR base scaled to black defers to the emission
    hdr_black = gs.surfaces.BSDF(
        diffuse_texture=gs.textures.ImageTexture(
            image_path=str(hdr_path),
            image_color=0.0,
            encoding="linear",
        ),
        emissive_texture=ColorTexture(
            color=(1.0, 0.5, 0.0),
        ),
    )
    assert_allclose(hdr_black.get_rgba().color, (1.0, 0.5, 0.0, 1.0), tol=gs.EPS)

    # Explicit default_roughness wins over the roughness shortcut.
    override = gs.surfaces.Rough(roughness=0.7, default_roughness=0.5)
    assert override.default_roughness == 0.5

    # Nesting an already-resolved surface in another Pydantic model must not re-trigger resolution.
    class Wrapper(BaseModel):
        surface: Surface

    for surface in (rough, glass, bsdf, emit):
        Wrapper(surface=surface)
    Wrapper(surface=rough)
    assert rough.diffuse_texture.color == (0.4, 0.4, 0.4)
    assert rough.roughness_texture.color == (1.0,)

    # Passing both the shortcut and its resolved texture at construction is a user error.
    with pytest.raises(Exception, match="'color' and 'diffuse_texture' cannot both be set"):
        gs.surfaces.Rough(color=(1.0, 0.0, 0.0), diffuse_texture=ColorTexture(color=(0.0, 1.0, 0.0)))
    with pytest.raises(Exception, match="'thickness' and 'thickness_texture' cannot both be set"):
        gs.surfaces.Glass(thickness=0.02, thickness_texture=ColorTexture(color=(0.05,)))


@pytest.mark.required
def test_packed_rgba_per_env_batched_fallback():
    # Base-over-emissive selection and its black-base fallback are exercised end to end by the rasterizer emissive
    # test. Per-environment (batched) textures, however, are consumed only by the batch renderer, so their behaviour is
    # asserted here on the packed RGBA directly. A black base entry defers to its emissive while a nonblack entry in
    # the same batch keeps its base; blackness is the effective texel x factor, so a green texture masked to black by
    # a red-only factor still defers. A batch with no fallback keeps a stable identity so the packed-RGBA cache hits.
    base = gs.textures.ImageTexture(image_array=np.full((4, 4, 3), (201, 166, 105), dtype=np.uint8))
    emissive = gs.textures.ImageTexture(image_array=np.full((4, 4, 3), (76, 122, 64), dtype=np.uint8))
    masked_black = gs.textures.ImageTexture(
        image_array=np.full((4, 4, 3), (0, 255, 0), dtype=np.uint8),
        image_color=(1.0, 0.0, 0.0),
    )
    base_batch = gs.textures.BatchTexture(textures=[masked_black, base])
    emissive_batch = gs.textures.BatchTexture(textures=[emissive, emissive])
    rgba = gs.surfaces.BSDF(diffuse_texture=base_batch, emissive_texture=emissive_batch).get_rgba(batch=True)
    assert_equal(rgba.textures[0].image_array[..., :3], emissive.image_array)
    assert_equal(rgba.textures[1].image_array[..., :3], base.image_array)

    stable_surface = gs.surfaces.BSDF(diffuse_texture=gs.textures.BatchTexture(textures=[base, base]))
    assert stable_surface.get_rgba(batch=True) is stable_surface.get_rgba(batch=True)


@pytest.mark.required
def test_flat_base_with_image_emissive_uv():
    # A flat base color plus an image emissive: with UVs the built visual must carry them so the emissive atlas is
    # composited, but without UVs it must fall back to a plain color visual, otherwise a material with an emissive
    # texture but no texcoords makes the shader reference an undeclared uv_0 and fail to compile.
    surface = gs.surfaces.BSDF(
        color=(0.9, 0.0, 0.0),
        emissive_texture=gs.textures.ImageTexture(image_array=np.full((4, 4, 3), (20, 20, 200), dtype=np.uint8)),
    )
    with_uvs = mu.surface_uvs_to_trimesh_visual(surface, uvs=np.zeros((3, 2), dtype=np.float32), n_verts=3)
    assert with_uvs.uv is not None
    assert with_uvs.material.emissiveTexture is not None

    without_uvs = mu.surface_uvs_to_trimesh_visual(surface, uvs=None, n_verts=3)
    assert isinstance(without_uvs, trimesh.visual.ColorVisuals)


@pytest.mark.required
def test_surface_opacity_mode():
    # Only diffuse-albedo surfaces inherit from DiffuseSurface and accept opacity / opacity_mode
    for cls in (
        gs.surfaces.Metal,
        gs.surfaces.Iron,
        gs.surfaces.Plastic,
        gs.surfaces.Rough,
        gs.surfaces.BSDF,
        gs.surfaces.Default,
    ):
        assert issubclass(cls, DiffuseSurface)
    for cls in (gs.surfaces.Glass, gs.surfaces.Water, gs.surfaces.Emission):
        assert not issubclass(cls, DiffuseSurface)

    rgba_image = np.full((4, 4, 4), (200, 100, 50, 128), dtype=np.uint8)
    mask_image = np.full((4, 4), 64, dtype=np.uint8)

    # Default (None) leaves opacity_mode unset and extracts alpha from static RGBA textures
    auto_rgba = gs.surfaces.Default(
        diffuse_texture=ImageTexture(
            image_array=rgba_image.copy(),
        ),
    )
    assert auto_rgba.opacity_mode is None
    assert_allclose(auto_rgba.opacity_texture.color, (128 / 255,), tol=1e-6)
    assert auto_rgba.diffuse_texture.channel == 3

    # Numeric opacity overrides static RGBA texture alpha without setting opacity_mode
    forced_float = gs.surfaces.Default(
        opacity=0.4,
        diffuse_texture=ImageTexture(
            image_array=rgba_image.copy(),
        ),
    )
    assert forced_float.opacity_mode is None
    assert_allclose(forced_float.opacity_texture.color, (0.4,), tol=gs.EPS)
    assert forced_float.diffuse_texture.channel == 3

    # 'opaque' sets opacity_mode, discards static RGBA alpha, and rejects subsequent asset/forced translucent updates
    forced_opaque = gs.surfaces.Metal(
        opacity="opaque",
        diffuse_texture=ImageTexture(
            image_array=rgba_image.copy(),
        ),
    )
    assert forced_opaque.opacity_mode == "opaque"
    assert_allclose(forced_opaque.opacity_texture.color, (1.0,), tol=gs.EPS)
    assert forced_opaque.diffuse_texture.channel == 3
    forced_opaque.update_texture(opacity_texture=ColorTexture(color=(0.2,)), force=True)
    assert_allclose(forced_opaque.opacity_texture.color, (1.0,), tol=gs.EPS)

    # 'transparent' sets opacity_mode while preserving explicit opacity_texture or extracted RGBA alpha
    forced_transparent = gs.surfaces.Plastic(
        opacity="transparent",
        opacity_texture=ImageTexture(
            image_array=mask_image.copy(),
            encoding="linear",
        ),
    )
    assert forced_transparent.opacity_mode == "transparent"
    assert_equal(forced_transparent.opacity_texture.image_array, mask_image)

    # DynamicTexture keeps opacity_texture=None across asset update_texture when opacity is None or 'transparent',
    # and accepts explicit numeric, 'opaque', or ImageTexture overrides
    dyn_auto = gs.surfaces.Default(
        diffuse_texture=DynamicTexture(
            resolution=(4, 4),
            is_batched=True,
        ),
    )
    dyn_auto.update_texture(opacity_texture=ColorTexture(color=(0.3,)))
    assert dyn_auto.opacity_mode is None
    assert dyn_auto.opacity_texture is None

    dyn_transparent = gs.surfaces.Default(
        opacity="transparent",
        diffuse_texture=DynamicTexture(
            resolution=(4, 4),
            is_batched=True,
        ),
    )
    dyn_transparent.update_texture(opacity_texture=ColorTexture(color=(0.3,)))
    assert dyn_transparent.opacity_mode == "transparent"
    assert dyn_transparent.opacity_texture is None

    dyn_opaque = gs.surfaces.Default(
        opacity="opaque",
        diffuse_texture=DynamicTexture(
            resolution=(4, 4),
            is_batched=True,
        ),
    )
    assert dyn_opaque.opacity_mode == "opaque"
    assert_allclose(dyn_opaque.opacity_texture.color, (1.0,), tol=gs.EPS)

    dyn_float = gs.surfaces.Default(
        opacity=0.5,
        diffuse_texture=DynamicTexture(
            resolution=(4, 4),
            is_batched=True,
        ),
    )
    assert dyn_float.opacity_mode is None
    assert_allclose(dyn_float.opacity_texture.color, (0.5,), tol=gs.EPS)

    # Serialization round-trip and Mesh.set_surface preserve opacity_mode and opacity_texture
    class Wrapper(BaseModel):
        surface: Surface

    for surface in (
        auto_rgba,
        forced_float,
        forced_opaque,
        forced_transparent,
        dyn_auto,
        dyn_transparent,
        dyn_opaque,
        dyn_float,
    ):
        Wrapper(surface=surface)
        restored = type(surface)(
            **{name: value for name, value in surface if not type(surface).model_fields[name].exclude}
        )
        assert restored.opacity_mode == surface.opacity_mode
        assert (restored.opacity_texture is None) == (surface.opacity_texture is None)

    mesh = Mesh.from_trimesh(
        trimesh.creation.box(),
        surface=gs.surfaces.Default(
            color=(1.0, 0.0, 0.0),
            opacity=0.5,
        ),
    )
    mesh.set_surface(gs.surfaces.Default(opacity="transparent"))
    assert mesh.surface.opacity_mode == "transparent"
    assert_allclose(mesh.surface.opacity_texture.color, (0.5,), tol=gs.EPS)
    mesh.set_surface(gs.surfaces.Default(opacity="opaque"))
    assert mesh.surface.opacity_mode == "opaque"
    assert_allclose(mesh.surface.opacity_texture.color, (1.0,), tol=gs.EPS)

    # Invalid and contradictory combinations are refused
    with pytest.raises(Exception):
        gs.surfaces.Glass(opacity=0.5)
    with pytest.raises(Exception):
        gs.surfaces.Glass(opacity="opaque")
    with pytest.raises(Exception):
        gs.surfaces.Emission(opacity="transparent")
    with pytest.raises(Exception, match="'opacity' and 'opacity_texture' cannot both be set"):
        gs.surfaces.Default(opacity=0.5, opacity_texture=ColorTexture(color=(0.5,)))
    with pytest.raises(Exception, match="'opacity' and 'opacity_texture' cannot both be set"):
        gs.surfaces.Default(opacity="opaque", opacity_texture=ColorTexture(color=(0.5,)))
    with pytest.raises(Exception, match="'opacity' and 'opacity_mode' cannot both be set"):
        gs.surfaces.Default(opacity="opaque", opacity_mode="transparent")
    with pytest.raises(Exception, match="translucent 'opacity_texture'"):
        gs.surfaces.Default(opacity=0.5, opacity_mode="opaque")
    with pytest.raises(Exception, match="translucent 'opacity_texture'"):
        gs.surfaces.Default(
            opacity_mode="opaque", opacity_texture=ImageTexture(image_array=mask_image.copy(), encoding="linear")
        )
    with pytest.raises(Exception, match="nonzero transmission cannot be opaque"):
        gs.surfaces.BSDF(opacity="opaque", specular_trans=0.5)
    with pytest.raises(Exception, match="nonzero transmission cannot be opaque"):
        gs.surfaces.BSDF(opacity="opaque", diffuse_trans=0.5)
    with pytest.raises(Exception):
        gs.surfaces.Default(opacity="invalid")
    with pytest.raises(Exception):
        gs.surfaces.Default(opacity=1.5)
    with pytest.raises(Exception):
        gs.surfaces.Default(opacity=True)
