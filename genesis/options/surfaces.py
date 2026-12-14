import math
from typing import Annotated, Any, ClassVar, Literal, Self

import numpy as np
from PIL import Image

from pydantic import Field, StrictBool, computed_field, field_validator, model_validator

import genesis as gs
from genesis.typing import FArrayType, FGridArrayType, StrEnumType, UnitInterval, ValidFloat
from genesis.utils import mesh as mu
from genesis.utils.cache import OwnedCache, get_hashkey

from .misc import FoamOptions
from .options import Options
from .textures import BatchTexture, ColorTexture, DynamicTexture, ImageTexture, StaticTexture, Texture


############################ Base ############################


class DynamicVertices(Options):
    """
    The vertices of a visual geom switching at runtime between variants, or written per environment by the user.

    The vertices lie in the frame of the visual geom, which keeps following its link. Each parallel environment shows
    one of a fixed set of variants declared here, or the batched variant if any, which holds one set of vertices per
    environment written at runtime. Once the scene is built, ``vgeom.set_vverts(vverts)`` writes the batched variant in
    the selected environments and shows it, and ``vgeom.set_vverts(variant=...)`` shows a variant there by position or
    by name, the mesh of the asset whatever the variants for None, the default. Giving both raises.
    ``vgeom.get_vverts`` returns the vertices as drawn, in the world. Every renderer and the ray casting on visual geoms
    draw them. They are appearance, which checkpoints leave out, and a reset shows the first variant again. Only the
    visual geoms of rigid and kinematic entities admit them, through ``gs.options.VGeom.dynamic_vertices`` or the
    ``dynamic_vertices`` of the entity spec.

    Parameters
    ----------
    variants : tuple[array_like | None, ...] | dict[str, array_like | None], optional
        The vertices an environment switches between, each the position of every vertex of the visual geom in its frame,
        of shape (n_vverts, 3), or None for the mesh of the asset. A mapping names them, so that they are shown by name
        as well as by position. Each variant costs the memory of the vertices of the visual geom. Every environment
        shows the first variant at build and after a reset. Default is one variant, the mesh of the asset.
    is_batched : bool, optional
        Whether the visual geom holds a batched variant, whose vertices are written per environment at runtime. It costs
        the memory of the vertices of the visual geom in every environment, so leave it off when switching between the
        variants suffices. Defaults to False.
    """

    variants: (
        Annotated[tuple[FGridArrayType | None, ...], Field(min_length=1, strict=False)]
        | Annotated[dict[str, FGridArrayType | None], Field(min_length=1)]
    ) = (None,)
    is_batched: StrictBool = False


class Surface(Options):
    """
    Base class for all surfaces types in Genesis.

    A ``Surface`` object encapsulates all visual information used for rendering an entity or its sub-components (links,
    geoms, ...). The surface contains different types of textures depending on the surface type (e.g. diffuse, specular,
    roughness, metallic, normal, emissive). Each one of them is a `gs.textures.Texture` object.

    Tip
    ---
    If any of the textures only has single value (instead of a map), you can use the shortcut parameter (e.g., `color`,
    `roughness`, `metallic`, `emissive`) instead of creating a texture object.

    Note
    ----
    This class should *not* be instantiated directly.

    Parameters
    ----------
    color : tuple | None, optional
        Color of the surface. Shortcut for the primary texture with a single color.
    roughness : float | None, optional
        Roughness of the surface. Shortcut for `roughness_texture` with a single value.
    metallic : float | None, optional
        Metalness of the surface. Shortcut for `metallic_texture` with a single value.
    emissive : tuple | None, optional
        Emissive color of the surface. Shortcut for `emissive_texture` with a single color.
    ior : float, optional
        Index of Refraction.
    default_roughness : float, optional
        Default roughness value when `roughness` is not set and the asset does not have a roughness texture. Defaults
        to 1.0.
    vis_mode : str | None, optional
        Deprecated: the material decides how the entity is drawn outside of the debug view, as a mesh ('visual') or as
        the surface reconstructed from its particles ('recon'). This field accepts that value, or a debug
        representation of the entity (see ``gs.options.EntityVisOptions``), which then shows the entity in every view,
        debug or not. Set the ``vis`` options of the entity spec instead.
    smooth : bool, optional
        Whether to smooth face normals by interpolating vertex normals.
    double_sided : bool | None, optional
        Whether to render both sides of the surface. Useful for non-watertight 2D objects. Defaults to True for Cloth
        material and False for others.
    cutoff : float
        The cutoff angle of emission. Defaults to 180.0.
    normal_diff_clamp : float, optional
        Controls the threshold for computing surface normals by interpolating vertex normals.
    recon_backend : str | None, optional
        Deprecated: use ``recon_backend`` of the ``vis`` options of the particle solver (see ``ParticleVisOptions``),
        which this value sets, a conflicting value raising. Defaults to None.
    generate_foam : bool, optional
        Whether to generate foam particles for visual effects for particle-based entities.
    foam_options : gs.options.FoamOptions, optional
        Options for foam generation.
    """

    _color_target: ClassVar[str] = "diffuse_texture"

    # Shortcut fields — resolved to texture fields by _resolve_shortcuts, excluded from serialization.
    color: FArrayType | None = Field(default=None, exclude=True, repr=False)
    roughness: UnitInterval | None = Field(default=None, exclude=True, repr=False)
    metallic: UnitInterval | None = Field(default=None, exclude=True, repr=False)
    emissive: FArrayType | None = Field(default=None, exclude=True, repr=False)

    ior: float | None = None
    default_roughness: UnitInterval = 1.0
    vis_mode: Literal["visual", "collision", "particle", "sdf", "recon"] | None = None
    smooth: StrictBool = True
    double_sided: StrictBool | None = None
    cutoff: float = 180.0
    normal_diff_clamp: float = 180.0
    recon_backend: Literal["splashsurf", "levelset"] | None = None
    generate_foam: StrictBool = False
    foam_options: FoamOptions = Field(default_factory=FoamOptions)

    @field_validator("recon_backend", mode="before")
    @classmethod
    def _deprecate_recon_backend(cls, value: Any) -> Any:
        if value is not None:
            gs.logger.warning(
                "'surface.recon_backend' is deprecated. Use 'recon_backend' of 'ParticleVisOptions', the 'vis' options "
                "of the particle solver, instead."
            )
        if value == "openvdb":
            return "levelset"
        return value

    @model_validator(mode="before")
    @classmethod
    def _resolve_shortcuts(cls, data: Any) -> Any:
        # Route each shortcut into its texture counterpart. Subclasses that don't expose a given texture (e.g. Glass has
        # no opacity_texture) are skipped via the model_fields guard, and class defaults like `Rough.roughness = 1.0`
        # are honored.
        for shortcut, texture_field in (
            ("color", cls._color_target),
            ("roughness", "roughness_texture"),
            ("metallic", "metallic_texture"),
            ("thickness", "thickness_texture"),
            ("emissive", "emissive_texture"),
        ):
            if texture_field not in cls.model_fields:
                continue
            # The default of a shortcut fills an unset texture alone, which keeps the textures of a surface validated
            # again from them (see 'Mesh.set_surface').
            value = data.get(shortcut)
            if data.get(texture_field) is not None:
                if value is not None:
                    gs.raise_exception(f"'{shortcut}' and '{texture_field}' cannot both be set.")
                continue
            if value is None:
                field = cls.model_fields.get(shortcut)
                value = None if field is None else field.default
            if value is not None:
                data[texture_field] = ColorTexture(color=value)

        # Mirror the roughness shortcut into default_roughness unless the user passed an explicit value.
        if "default_roughness" not in data and "roughness" in cls.model_fields:
            roughness = data.get("roughness", cls.model_fields["roughness"].default)
            if roughness is not None:
                data["default_roughness"] = float(roughness)

        return data

    @model_validator(mode="after")
    def _check_dynamic_textures(self) -> Self:
        fields = dict(self)
        # Resolving the color of a surface reads the pixels of its textures, which a texture read from an HDR file lacks
        if not any(isinstance(value, DynamicTexture) for value in fields.values()):
            return self
        for name, value in fields.items():
            if isinstance(value, DynamicTexture) and (
                name not in ("diffuse_texture", "emissive_texture")
                or (value is not self.texture and value is not self.emission)
            ):
                gs.raise_exception(
                    f"A dynamic texture fills 'diffuse_texture' or 'emissive_texture' alone, and only where the "
                    f"surface draws its color or its emission, got '{name}' on {type(self).__name__}."
                )
        # A dynamic texture fills one map, both maps being drawn from it otherwise
        diffuse_texture = fields.get("diffuse_texture")
        if isinstance(diffuse_texture, DynamicTexture) and diffuse_texture is fields.get("emissive_texture"):
            gs.raise_exception("A dynamic texture fills one map of a surface. Declare one for each map instead.")
        textures = [value for value in fields.values() if isinstance(value, Texture)]
        # A batch texture is drawn by the batch renderer alone, which draws no dynamic texture
        if any(isinstance(texture, BatchTexture) for texture in textures) and any(
            isinstance(texture, DynamicTexture) for texture in textures
        ):
            gs.raise_exception("A batch texture cannot be given with a dynamic texture on one surface.")
        return self

    @property
    def texture(self) -> Texture | None:
        raise NotImplementedError

    @texture.setter
    def texture(self, value: Texture | None) -> None:
        raise NotImplementedError

    @property
    def emission(self) -> Texture | None:
        return None

    @property
    def requires_uv(self) -> bool:
        return False

    @property
    def roughness_factor(self) -> float:
        """Mean roughness of the surface.

        The rasterizer draws the whole surface with this value. It is the mean value of the roughness texture of the
        surface, or 'default_roughness' for a surface without one.
        """
        return self.default_roughness

    @property
    def base_color_factor(self) -> tuple[float, float, float]:
        """Color that the rasterizer multiplies the color of the surface by.

        It is the albedo of a metal, which the color of the surface tints as it does for the ray tracer, and white for
        any other surface.
        """
        return (1.0, 1.0, 1.0)

    @property
    def metallic_factor(self) -> float:
        """Mean metalness of the surface.

        The rasterizer draws the whole surface with this value. It is the mean value of the metallic texture of the
        surface, 1.0 for a metal, and 0.0 for any other surface without a metallic texture.
        """
        return 0.0

    @property
    def transmission_factor(self) -> float:
        """Share of the light that the surface lets through.

        The rasterizer draws a surface letting light through as a clear dielectric tinted by its color, which reflects
        more light at grazing angles, as its index of refraction gives. It is 1.0 for glass, the specular transmission
        of a BSDF surface, and 0.0 otherwise.
        """
        return 0.0

    @computed_field
    @property
    def opacity_mode(self) -> gs.OPACITY_MODE | None:
        """Resolved opacity mode: OPAQUE, TRANSPARENT, or None when resolved dynamically (e.g. DynamicTexture)."""
        return gs.OPACITY_MODE.OPAQUE

    def get_rgba(self, batch: bool = False) -> BatchTexture | Texture:
        return _make_rgba(_resolve_albedo(self.texture, self.emission), None, batch)

    def update_texture(
        self,
        *,
        color_texture: Texture | None = None,
        ior: float | None = None,
        double_sided: bool | None = None,
        force: bool = False,
        **kwargs,
    ) -> None:
        """
        Update the surface textures using given attributes.

        If the surface already contains corresponding textures, the existing ones have higher priority and won't be
        overridden. Force overriding can be enabled by setting force=True.
        """
        # update primary texture
        if self.texture is None or force:
            if color_texture is not None:
                self.texture = color_texture
            elif not force:
                self.texture = ColorTexture()

        # update ior
        if self.ior is None or force:
            if ior is not None:
                self.ior = ior
            elif not force:
                self.ior = 1.5

        # update double sided
        if self.double_sided is None or force:
            if double_sided is not None:
                self.double_sided = double_sided

    @staticmethod
    def _update_field(
        current: Texture | None, new: Texture | None, default: Texture | None, force: bool
    ) -> Texture | None:
        if current is None or force:
            if new is not None:
                return new
            elif not force and default is not None:
                return default
        return current


class DiffuseSurface(Surface):
    """
    Base class for diffuse-albedo surfaces supporting opacity and alpha modes.

    Note
    ----
    This class should *not* be instantiated directly.

    Parameters
    ----------
    opacity : float | gs.OPACITY_MODE, optional
        Opacity of the surface. A float in [0, 1] sets a uniform opacity factor (shortcut for `opacity_texture`),
        multiplying any alpha carried by `diffuse_texture` or `emissive_texture` (matching glTF ``baseColorFactor.a``).
        ``gs.OPACITY_MODE.OPAQUE`` (or ``"opaque"``) forces the opaque render path and discards alpha for the lifetime
        of the surface. ``gs.OPACITY_MODE.TRANSPARENT`` (or ``"transparent"``) forces the transparent render path
        without modifying the texture's alpha channel. Defaults to 1.0 (preserves texture alpha and resolves
        ``opacity_mode`` automatically).
    diffuse_texture : gs.textures.Texture | None, optional
        Diffuse (basic color) texture of the surface.
    opacity_texture : gs.textures.Texture | None, optional
        Opacity texture of the surface. Multiplies any alpha carried by `diffuse_texture`, including a dynamic texture.
    roughness_texture : gs.textures.Texture | None, optional
        Roughness texture of the surface.
    normal_texture : gs.textures.Texture | None, optional
        Normal texture of the surface.
    occlusion_texture : gs.textures.ImageTexture | None, optional
        Ambient occlusion texture of the surface, the share of the ambient light reaching each point, read from its
        first channel. The rasterizer darkens creases and cavities by it, which its lighting cannot shade otherwise,
        for one more texture lookup per pixel. The raytracer computes this occlusion itself and ignores the texture.
    emissive_texture : gs.textures.Texture | None, optional
        Emissive texture of the surface.
    """

    opacity: UnitInterval | StrEnumType[gs.OPACITY_MODE] = Field(default=1.0, exclude=True, repr=False)

    forced_opacity_mode: StrEnumType[gs.OPACITY_MODE] | None = Field(default=None, repr=False)
    diffuse_texture: Texture | None = None
    opacity_texture: Texture | None = None
    roughness_texture: Texture | None = None
    normal_texture: Texture | None = None
    occlusion_texture: ImageTexture | None = None
    emissive_texture: Texture | None = None

    @model_validator(mode="before")
    @classmethod
    def _resolve_opacity(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        value = data.get("opacity")
        if value is None:
            return data
        if isinstance(value, (bool, np.bool_)):
            gs.raise_exception("'opacity' must be a float in [0, 1], 'opaque', or 'transparent', not bool.")
        if isinstance(value, str):
            if value in gs.OPACITY_MODE:
                mode = gs.OPACITY_MODE(value)
                if data.get("forced_opacity_mode") is not None:
                    gs.raise_exception("'opacity' and 'forced_opacity_mode' cannot both be set.")
                data["forced_opacity_mode"] = mode
                if mode == gs.OPACITY_MODE.OPAQUE:
                    if data.get("opacity_texture") is not None:
                        gs.raise_exception("'opacity' and 'opacity_texture' cannot both be set.")
                    data["opacity_texture"] = ColorTexture(color=(1.0,))
        else:
            if data.get("opacity_texture") is not None:
                gs.raise_exception("'opacity' and 'opacity_texture' cannot both be set.")
            data["opacity_texture"] = ColorTexture(color=value)
        return data

    @model_validator(mode="after")
    def _post_init(self) -> Self:
        discard_alpha = self.forced_opacity_mode == gs.OPACITY_MODE.OPAQUE
        if discard_alpha:
            if _is_translucent_opacity(self.opacity_texture):
                gs.raise_exception("An opaque surface cannot have a translucent 'opacity_texture'.")
            self.opacity_texture = ColorTexture(color=(1.0,))
        extracted = self._extract_opacity_from(
            self.diffuse_texture, self.emissive_texture, self.opacity_texture, discard_alpha=discard_alpha
        )
        if extracted is not self.opacity_texture:
            self.opacity_texture = extracted
        return self

    @computed_field
    @property
    def opacity_mode(self) -> gs.OPACITY_MODE | None:
        if self.forced_opacity_mode is not None:
            return self.forced_opacity_mode
        if _is_translucent_opacity(self.opacity_texture):
            return gs.OPACITY_MODE.TRANSPARENT
        if isinstance(self.diffuse_texture, DynamicTexture) or (
            isinstance(self.emissive_texture, DynamicTexture)
            and (self.diffuse_texture is None or (gs.EPS is not None and isinstance(self.get_rgba(), DynamicTexture)))
        ):
            return None
        if self.diffuse_texture is None and self.emissive_texture is None:
            return None
        return gs.OPACITY_MODE.OPAQUE

    @property
    def roughness_factor(self) -> float:
        return _get_texture_mean_value(self.roughness_texture, self.default_roughness)

    @property
    def texture(self) -> Texture | None:
        return self.diffuse_texture

    @texture.setter
    def texture(self, value: Texture | None) -> None:
        self.diffuse_texture = value

    @property
    def emission(self) -> Texture | None:
        return self.emissive_texture

    @property
    def requires_uv(self) -> bool:
        return any(
            t is not None and t.requires_uv
            for t in (
                self.diffuse_texture,
                self.opacity_texture,
                self.roughness_texture,
                self.normal_texture,
                self.occlusion_texture,
                self.emissive_texture,
            )
        )

    def get_rgba(self, batch: bool = False) -> BatchTexture | Texture:
        return _make_rgba(_resolve_albedo(self.texture, self.emission), self.opacity_texture, batch)

    def update_texture(
        self,
        *,
        opacity_texture: Texture | None = None,
        roughness_texture: Texture | None = None,
        normal_texture: Texture | None = None,
        occlusion_texture: ImageTexture | None = None,
        emissive_texture: Texture | None = None,
        force: bool = False,
        **kwargs,
    ) -> None:
        has_diffuse = self.diffuse_texture is not None
        super().update_texture(force=force, **kwargs)
        is_dynamic_color = isinstance(self.diffuse_texture, DynamicTexture) or (
            isinstance(self.emissive_texture, DynamicTexture) and isinstance(self.get_rgba(), DynamicTexture)
        )
        if self.forced_opacity_mode == gs.OPACITY_MODE.OPAQUE:
            self.opacity_texture = ColorTexture(color=(1.0,))
        elif not is_dynamic_color:
            if not force and not has_diffuse and self.opacity_texture is not None and opacity_texture is not None:
                self.opacity_texture = multiply_opacity(self.opacity_texture, opacity_texture)
            else:
                self.opacity_texture = self._update_field(
                    self.opacity_texture, opacity_texture, ColorTexture(color=(1.0,)), force
                )
        elif force and opacity_texture is not None:
            self.opacity_texture = opacity_texture
        self.roughness_texture = self._update_field(
            self.roughness_texture, roughness_texture, ColorTexture(color=(self.default_roughness,)), force
        )
        self.normal_texture = self._update_field(self.normal_texture, normal_texture, None, force)
        self.occlusion_texture = self._update_field(self.occlusion_texture, occlusion_texture, None, force)
        self.emissive_texture = self._update_field(self.emissive_texture, emissive_texture, None, force)

    @staticmethod
    def _extract_opacity_from(
        texture: Texture | None,
        emissive: Texture | None,
        opacity: Texture | None,
        *,
        discard_alpha: bool = False,
    ) -> Texture | None:
        extracted = None
        if isinstance(texture, StaticTexture):
            extracted = texture.check_dim(3)
        if isinstance(emissive, StaticTexture):
            emissive_alpha = emissive.check_dim(3)
            # The image of a dynamic diffuse texture holds its own opacity, so the alpha of the emission is dropped
            if extracted is None and not isinstance(texture, DynamicTexture):
                extracted = emissive_alpha
        if discard_alpha or extracted is None:
            return opacity
        if opacity is None:
            return extracted
        return multiply_opacity(opacity, extracted)


def _is_translucent_opacity(texture: Texture | None) -> bool:
    """Return True if a single-channel opacity texture has any alpha value strictly below 1.0 (255)."""
    if texture is None:
        return False
    if isinstance(texture, BatchTexture):
        return any(_is_translucent_opacity(tex) for tex in texture.textures)
    if isinstance(texture, ColorTexture):
        return texture.color[0] < 1.0 and not math.isclose(texture.color[0], 1.0)
    if isinstance(texture, ImageTexture):
        if texture.image_color[0] < 1.0 and not math.isclose(texture.image_color[0], 1.0):
            return True
        if texture.image_array is not None:
            arr = texture.image_array[..., 0] if texture.image_array.ndim == 3 else texture.image_array
            return bool(arr.min(axis=0).min() < 255)
    return False


def multiply_opacity(a: StaticTexture, b: StaticTexture) -> StaticTexture:
    """Multiply two single-channel static opacity textures (e.g. surface opacity factor and diffuse texture alpha)."""
    if isinstance(a, BatchTexture) or isinstance(b, BatchTexture):
        list_a = a.textures if isinstance(a, BatchTexture) else [a]
        list_b = b.textures if isinstance(b, BatchTexture) else [b]
        n = len(list_a) * len(list_b) // math.gcd(len(list_a), len(list_b))
        textures = []
        for i in range(n):
            tex_a, tex_b = list_a[i % len(list_a)], list_b[i % len(list_b)]
            if tex_a is None or tex_b is None:
                textures.append(tex_a if tex_a is not None else tex_b)
            else:
                textures.append(multiply_opacity(tex_a, tex_b))
        return BatchTexture(textures=textures).check_simplify()
    if isinstance(a, ColorTexture) and isinstance(b, ColorTexture):
        return ColorTexture(color=(a.color[0] * b.color[0],))
    if isinstance(a, ColorTexture) or isinstance(b, ColorTexture):
        color_tex, img_tex = (a, b) if isinstance(a, ColorTexture) else (b, a)
        scale = (img_tex.image_color[0] * color_tex.color[0],)
        if img_tex.image_array is None:
            return ImageTexture(image_path=img_tex.image_path, image_color=scale, encoding=img_tex.encoding)
        arr = img_tex.image_array[..., 0] if img_tex.image_array.ndim == 3 else img_tex.image_array
        return ImageTexture(image_array=arr, image_color=scale, encoding=img_tex.encoding).check_simplify()
    assert isinstance(a, ImageTexture) and isinstance(b, ImageTexture)
    if a.image_array is None or b.image_array is None:
        return a if a.image_array is not None else b
    a_arr = a.image_array[..., 0] if a.image_array.ndim == 3 else a.image_array
    b_arr = b.image_array[..., 0] if b.image_array.ndim == 3 else b.image_array
    if a_arr.shape != b_arr.shape:
        a_arr = mu.PIL_to_array(
            Image.fromarray(a_arr).resize((b_arr.shape[1], b_arr.shape[0]), Image.Resampling.BILINEAR)
        )
    prod = (a_arr.astype(np.float32) * b_arr.astype(np.float32) / 255.0).round().astype(np.uint8)
    scale = (a.image_color[0] * b.image_color[0],)
    return ImageTexture(image_array=prod, image_color=scale, encoding="linear").check_simplify()


# RGBA textures merged by '_make_rgba' from the color and opacity textures of the surfaces, keyed on the content of
# those textures and owned by them. Surfaces drawing the same colors (the textured submeshes of a GLB, every entity
# loaded from one asset) share a single merged array, and a texture update swaps in a new instance, which releases the
# entry along with the last instance holding the former content.
_RGBA_CACHE = OwnedCache()


def _get_texture_mean_value(texture: Texture | None, default: float) -> float:
    # The rasterizer draws the first texture of a batch, as it does for the color (see '_make_rgba')
    if isinstance(texture, BatchTexture):
        texture = texture.textures[0]
    # A texture holding one value per point, such as a roughness map, holds it in its first channel
    if isinstance(texture, ColorTexture):
        return texture.color[0]
    if isinstance(texture, ImageTexture):
        # The mean color of a single-channel image is a scalar
        return float(np.atleast_1d(texture.mean_color)[0] * texture.image_color[0])
    # A surface refuses a dynamic texture for its roughness and metallic maps (see '_check_dynamic_textures')
    assert texture is None
    return default


def _resolve_albedo(base_texture: Texture | None, emissive_texture: Texture | None) -> Texture | None:
    # Packed RGBA feeds renderers that read it as base color, so prefer the base-color texture. Fall back to emissive
    # only when the base is absent or fully black, which keeps zero-base-factor assets (visible imagery authored into
    # emissive) renderable without letting an emissive map override an ordinary authored base color. Batched textures
    # decide the fallback per entry: a mixed batch resolves each environment on its own base color rather than on
    # whether any environment is black.
    is_base_batched = isinstance(base_texture, BatchTexture)
    is_emissive_batched = isinstance(emissive_texture, BatchTexture)
    if is_base_batched or is_emissive_batched:
        base_batch = base_texture.textures if is_base_batched else [base_texture]
        emissive_batch = emissive_texture.textures if is_emissive_batched else [emissive_texture]
        # Least common multiple keeps every base/emissive pairing, matching how _make_rgba combines batch dimensions.
        count = math.lcm(len(base_batch), len(emissive_batch))
        resolved = [
            _resolve_albedo(base_batch[i % len(base_batch)], emissive_batch[i % len(emissive_batch)])
            for i in range(count)
        ]
        # Return the original batch object when no entry fell back, so that it owns the entry of _make_rgba's cache
        # rather than a wrapper built anew on each call, whose entry would be released and computed again each time.
        if is_base_batched and len(resolved) == len(base_batch) and all(r is b for r, b in zip(resolved, base_batch)):
            return base_texture
        return BatchTexture(textures=resolved)
    # A dynamic texture holds no image to tell whether it is black, so that it stands as the albedo whatever it shows
    if base_texture is not None and not (isinstance(base_texture, StaticTexture) and base_texture.is_black):
        return base_texture
    return emissive_texture if emissive_texture is not None else base_texture


def _make_rgba(color_texture: Texture | None, opacity_texture: Texture | None, batch: bool) -> "BatchTexture | Texture":
    # The image of a dynamic texture is written at runtime and holds its own opacity
    if isinstance(color_texture, DynamicTexture):
        return color_texture

    input_textures = [texture for texture in (color_texture, opacity_texture) if texture is not None]
    # TODO: Identical pixels loaded from distinct files are not shared, since 'image_path' is part of the key. Sharing
    # them requires texture-specific hashing, which 'get_hashkey' leaves out to stay generic.
    cache_key = get_hashkey(color_texture, opacity_texture, batch)
    result = _RGBA_CACHE.find(cache_key)
    if result is None:
        all_textures = []
        for texture in (color_texture, opacity_texture):
            textures = texture.textures if isinstance(texture, BatchTexture) else [texture]
            all_textures.append(textures if batch else textures[:1])
        color_textures, opacity_textures = all_textures

        rgba_textures = []
        num_colors = len(color_textures)
        num_opacities = len(opacity_textures)
        num_rgba = num_colors * num_opacities // math.gcd(num_colors, num_opacities)

        for i in range(num_rgba):
            color_texture = color_textures[i % num_colors]
            opacity_texture = opacity_textures[i % num_opacities]

            if isinstance(color_texture, ColorTexture):
                if isinstance(opacity_texture, ColorTexture):
                    rgba_texture = ColorTexture(color=(*color_texture.color, *opacity_texture.color))
                elif isinstance(opacity_texture, ImageTexture) and opacity_texture.image_array is not None:
                    rgb_color = mu.color_f32_to_u8(color_texture.color)
                    rgb_array = np.full((*opacity_texture.image_array.shape[:2], 3), rgb_color, dtype=np.uint8)
                    rgba_array = np.dstack((rgb_array, opacity_texture.image_array))
                    rgba_scale = (1.0, 1.0, 1.0, *opacity_texture.image_color)
                    rgba_texture = ImageTexture(image_array=rgba_array, image_color=rgba_scale)
                else:
                    rgba_texture = ColorTexture(color=(*color_texture.color, 1.0))

            elif isinstance(color_texture, ImageTexture) and color_texture.image_array is not None:
                if isinstance(opacity_texture, ColorTexture):
                    a_color = mu.color_f32_to_u8(opacity_texture.color)
                    a_array = np.full((*color_texture.image_array.shape[:2],), a_color, dtype=np.uint8)
                    rgba_array = np.dstack((color_texture.image_array, a_array))
                    rgba_scale = (*color_texture.image_color, 1.0)
                elif (
                    isinstance(opacity_texture, ImageTexture)
                    and opacity_texture.image_array is not None
                    and opacity_texture.image_array.shape[:2] == color_texture.image_array.shape[:2]
                ):
                    rgba_array = np.dstack((color_texture.image_array, opacity_texture.image_array))
                    rgba_scale = (*color_texture.image_color, *opacity_texture.image_color)
                else:
                    if isinstance(opacity_texture, ImageTexture) and opacity_texture.image_array is not None:
                        gs.logger.warning(
                            "Color and opacity image shapes do not match. Fall back to fully opaque texture."
                        )
                    a_array = np.full(color_texture.image_array.shape[:2], 255, dtype=np.uint8)
                    rgba_array = np.dstack((color_texture.image_array, a_array))
                    rgba_scale = (*color_texture.image_color, 1.0)
                rgba_texture = ImageTexture(image_array=rgba_array, image_color=rgba_scale)

            else:
                rgba_texture = ColorTexture(color=(1.0, 1.0, 1.0, 1.0))

            rgba_textures.append(rgba_texture)

        result = BatchTexture(textures=rgba_textures) if batch else rgba_textures[0]
        # Read-only like the textures they are merged from (see '_COLOR_TEXTURES_CACHE')
        for rgba_texture in result.textures if isinstance(result, BatchTexture) else (result,):
            if isinstance(rgba_texture, ImageTexture):
                rgba_texture.image_array.flags.writeable = False
    for texture in input_textures:
        _RGBA_CACHE.own(texture, cache_key, result)
    return result


############################ Surface types ############################
class Glass(Surface):
    """
    Glass surface with specular reflection and transmission.

    Parameters
    ----------
    color : tuple | None, optional
        Specular color of the surface. Shortcut for `specular_texture` with a single color.
    roughness : float, optional
        Roughness of the surface. Defaults to 0.0.
    ior : float, optional
        Index of Refraction. Defaults to 1.5.
    subsurface : bool
        Whether to apply a simple BSSRDF subsurface to the glass material.
    thickness : float | None, optional
        The thickness of the top surface when 'subsurface' is set to True. Shortcut for `thickness_texture`.
    specular_texture : gs.textures.Texture | None, optional
        Specular texture of the surface.
    diffuse_texture : gs.textures.Texture | None, optional
        Diffuse texture of the surface.
    transmission_texture : gs.textures.Texture | None, optional
        Transmission texture of the surface.
    thickness_texture : gs.textures.Texture | None, optional
        The thickness texture of the top surface.
    roughness_texture : gs.textures.Texture | None, optional
        Roughness texture of the surface.
    normal_texture : gs.textures.Texture | None, optional
        Normal texture of the surface.
    occlusion_texture : gs.textures.ImageTexture | None, optional
        Ambient occlusion texture of the surface, the share of the ambient light reaching each point, read from its
        first channel. The rasterizer darkens creases and cavities by it, which its lighting cannot shade otherwise,
        for one more texture lookup per pixel. The raytracer computes this occlusion itself and ignores the texture.
    emissive_texture : gs.textures.Texture | None, optional
        Emissive texture of the surface.
    """

    _color_target: ClassVar[str] = "specular_texture"

    roughness: UnitInterval | None = Field(default=0.0, exclude=True, repr=False)
    ior: float | None = 1.5
    thickness: ValidFloat | None = Field(default=None, exclude=True, repr=False)

    subsurface: StrictBool = False
    specular_texture: Texture | None = None
    diffuse_texture: Texture | None = None
    transmission_texture: Texture | None = None
    thickness_texture: Texture | None = None
    roughness_texture: Texture | None = None
    normal_texture: Texture | None = None
    occlusion_texture: ImageTexture | None = None
    emissive_texture: Texture | None = None

    @model_validator(mode="after")
    def _post_init(self) -> Self:
        # Truncate specular/emissive textures to 3 channels (discard alpha for Glass which has no opacity_texture)
        if isinstance(self.specular_texture, StaticTexture):
            self.specular_texture.check_dim(3)
        if isinstance(self.emissive_texture, StaticTexture):
            self.emissive_texture.check_dim(3)
        if self.specular_texture is not None and self.transmission_texture is None:
            self.transmission_texture = self.specular_texture
        return self

    @property
    def roughness_factor(self) -> float:
        return _get_texture_mean_value(self.roughness_texture, self.default_roughness)

    @computed_field
    @property
    def opacity_mode(self) -> gs.OPACITY_MODE | None:
        return gs.OPACITY_MODE.TRANSPARENT

    @property
    def transmission_factor(self) -> float:
        return 1.0

    @property
    def texture(self) -> Texture | None:
        return self.specular_texture

    @texture.setter
    def texture(self, value: Texture | None) -> None:
        self.specular_texture = value
        self.transmission_texture = value

    @property
    def emission(self) -> Texture | None:
        return self.emissive_texture

    @property
    def requires_uv(self) -> bool:
        return any(
            t is not None and t.requires_uv
            for t in (
                self.specular_texture,
                self.diffuse_texture,
                self.transmission_texture,
                self.thickness_texture,
                self.roughness_texture,
                self.normal_texture,
                self.occlusion_texture,
                self.emissive_texture,
            )
        )

    def update_texture(
        self,
        *,
        roughness_texture: Texture | None = None,
        normal_texture: Texture | None = None,
        occlusion_texture: ImageTexture | None = None,
        emissive_texture: Texture | None = None,
        force: bool = False,
        **kwargs,
    ) -> None:
        super().update_texture(force=force, **kwargs)
        self.roughness_texture = self._update_field(
            self.roughness_texture, roughness_texture, ColorTexture(color=(self.default_roughness,)), force
        )
        self.normal_texture = self._update_field(self.normal_texture, normal_texture, None, force)
        self.occlusion_texture = self._update_field(self.occlusion_texture, occlusion_texture, None, force)
        self.emissive_texture = self._update_field(self.emissive_texture, emissive_texture, None, force)


# The sRGB encoding of the albedo of each metal (see 'Metal.base_color_factor'), which approximates its reflectance at
# normal incidence. The linear values are those of the Nyx renderer plugin (gs-nyx), so that both renderers draw a metal
# alike.
_METALS_ALBEDO: dict[gs.METAL_TYPE, tuple[float, float, float]] = {
    gs.METAL_TYPE.ALUMINIUM: (0.962, 0.965, 0.966),
    gs.METAL_TYPE.GOLD: (1.000, 0.893, 0.590),
    gs.METAL_TYPE.COPPER: (0.969, 0.811, 0.750),
    gs.METAL_TYPE.BRASS: (0.959, 0.895, 0.682),
    gs.METAL_TYPE.IRON: (0.755, 0.744, 0.731),
    gs.METAL_TYPE.TITANIUM: (0.695, 0.665, 0.635),
    gs.METAL_TYPE.VANADIUM: (0.757, 0.752, 0.765),
    gs.METAL_TYPE.LITHIUM: (0.962, 0.950, 0.910),
}


class Metal(DiffuseSurface):
    """
    Metal surface.

    Parameters
    ----------
    color : tuple | None, optional
        Diffuse color of the surface. Shortcut for `diffuse_texture` with a single color.
    metal_type : gs.METAL_TYPE, optional
        Type of metal, indicating a specific index of refraction (IOR). Possible values are members of
        ``gs.METAL_TYPE`` (['aluminium', 'gold', 'copper', 'brass', 'iron', 'titanium', 'vanadium', 'lithium']).
        Defaults to ``gs.METAL_TYPE.IRON``.
    diffuse_texture : gs.textures.Texture | None, optional
        Diffuse (basic color) texture of the surface.
    opacity_texture : gs.textures.Texture | None, optional
        Opacity texture of the surface.
    roughness_texture : gs.textures.Texture | None, optional
        Roughness texture of the surface.
    normal_texture : gs.textures.Texture | None, optional
        Normal texture of the surface.
    occlusion_texture : gs.textures.ImageTexture | None, optional
        Ambient occlusion texture of the surface, the share of the ambient light reaching each point, read from its
        first channel. The rasterizer darkens creases and cavities by it, which its lighting cannot shade otherwise,
        for one more texture lookup per pixel. The raytracer computes this occlusion itself and ignores the texture.
    emissive_texture : gs.textures.Texture | None, optional
        Emissive texture of the surface.
    """

    roughness: UnitInterval | None = Field(default=0.1, exclude=True, repr=False)

    metal_type: StrEnumType[gs.METAL_TYPE] = gs.METAL_TYPE.IRON

    @property
    def metallic_factor(self) -> float:
        return 1.0

    @property
    def base_color_factor(self) -> tuple[float, float, float]:
        return _METALS_ALBEDO[self.metal_type]


class Plastic(DiffuseSurface):
    """
    Plastic surface is the most basic type of surface.

    Parameters
    ----------
    color : tuple | None, optional
        Diffuse color of the surface. Shortcut for `diffuse_texture` with a single color.
    ior : float, optional
        Index of Refraction. Defaults to 1.0.
    diffuse_texture : gs.textures.Texture | None, optional
        Diffuse (basic color) texture of the surface.
    specular_texture : gs.textures.Texture | None, optional
        Specular texture of the surface.
    opacity_texture : gs.textures.Texture | None, optional
        Opacity texture of the surface.
    roughness_texture : gs.textures.Texture | None, optional
        Roughness texture of the surface.
    normal_texture : gs.textures.Texture | None, optional
        Normal texture of the surface.
    occlusion_texture : gs.textures.ImageTexture | None, optional
        Ambient occlusion texture of the surface, the share of the ambient light reaching each point, read from its
        first channel. The rasterizer darkens creases and cavities by it, which its lighting cannot shade otherwise,
        for one more texture lookup per pixel. The raytracer computes this occlusion itself and ignores the texture.
    emissive_texture : gs.textures.Texture | None, optional
        Emissive texture of the surface.
    """

    ior: float | None = 1.0

    specular_texture: Texture | None = None

    @property
    def requires_uv(self) -> bool:
        return super().requires_uv or (self.specular_texture is not None and self.specular_texture.requires_uv)


class BSDF(DiffuseSurface):
    """
    Disney BSDF surface with principled shading.

    Parameters
    ----------
    color : tuple | None, optional
        Diffuse color of the surface. Shortcut for `diffuse_texture` with a single color.
    ior : float, optional
        Index of Refraction. Defaults to 1.0.
    specular_trans : float, optional
        Specular transmission. Defaults to 0.0.
    diffuse_trans : float, optional
        Diffuse transmission. Defaults to 0.0.
    diffuse_texture : gs.textures.Texture | None, optional
        Diffuse (basic color) texture of the surface.
    opacity_texture : gs.textures.Texture | None, optional
        Opacity texture of the surface.
    roughness_texture : gs.textures.Texture | None, optional
        Roughness texture of the surface.
    metallic_texture : gs.textures.Texture | None, optional
        Metallic texture of the surface.
    normal_texture : gs.textures.Texture | None, optional
        Normal texture of the surface.
    occlusion_texture : gs.textures.ImageTexture | None, optional
        Ambient occlusion texture of the surface, the share of the ambient light reaching each point, read from its
        first channel. The rasterizer darkens creases and cavities by it, which its lighting cannot shade otherwise,
        for one more texture lookup per pixel. The raytracer computes this occlusion itself and ignores the texture.
    emissive_texture : gs.textures.Texture | None, optional
        Emissive texture of the surface.
    """

    ior: float | None = 1.0

    metallic_texture: Texture | None = None
    specular_trans: float = 0.0
    diffuse_trans: float = 0.0

    @model_validator(mode="after")
    def _check_transmission(self) -> Self:
        if self.forced_opacity_mode == gs.OPACITY_MODE.OPAQUE and (
            self.specular_trans > 0.0 or self.diffuse_trans > 0.0
        ):
            gs.raise_exception("A surface with nonzero transmission cannot be opaque.")
        return self

    @property
    def metallic_factor(self) -> float:
        return _get_texture_mean_value(self.metallic_texture, 0.0)

    @computed_field
    @property
    def opacity_mode(self) -> gs.OPACITY_MODE | None:
        if self.specular_trans > 0.0 or self.diffuse_trans > 0.0:
            return gs.OPACITY_MODE.TRANSPARENT
        return super().opacity_mode

    @property
    def transmission_factor(self) -> float:
        return self.specular_trans

    @property
    def requires_uv(self) -> bool:
        return super().requires_uv or (self.metallic_texture is not None and self.metallic_texture.requires_uv)

    def update_texture(
        self,
        *,
        metallic_texture: Texture | None = None,
        force: bool = False,
        **kwargs,
    ) -> None:
        super().update_texture(force=force, **kwargs)
        self.metallic_texture = self._update_field(self.metallic_texture, metallic_texture, None, force)


class Emission(Surface):
    """
    Emission surface. This surface emits light. Note that in Genesis's ray tracing pipeline, lights are not a special
    type of objects, but simply entities with emission surfaces.

    Parameters
    ----------
    color : tuple | None, optional
        Emissive color. Shortcut for `emissive_texture` with a single color.
    emissive : tuple | None, optional
        Emissive color. Shortcut for `emissive_texture` with a single color.
    emissive_texture : gs.textures.Texture | None, optional
        Emissive texture of the surface.
    """

    _color_target: ClassVar[str] = "emissive_texture"

    emissive_texture: Texture | None = None

    @property
    def texture(self) -> Texture | None:
        return self.emissive_texture

    @texture.setter
    def texture(self, value: Texture | None) -> None:
        self.emissive_texture = value

    @property
    def emission(self) -> Texture | None:
        return self.emissive_texture

    @property
    def requires_uv(self) -> bool:
        return self.emissive_texture is not None and self.emissive_texture.requires_uv

    @model_validator(mode="after")
    def _post_init(self) -> Self:
        if isinstance(self.emissive_texture, StaticTexture):
            self.emissive_texture.check_dim(3)
        return self

    def update_texture(self, *, emissive_texture: Texture | None = None, force: bool = False, **kwargs) -> None:
        super().update_texture(force=force, **kwargs)
        self.emissive_texture = self._update_field(self.emissive_texture, emissive_texture, None, force)


############################ Handy shortcuts ############################
class Default(BSDF):
    """
    The default surface type used in Genesis. This is an alias for `BSDF`.
    """

    pass


class Rough(Plastic):
    """
    Shortcut for a rough plastic surface.
    """

    roughness: UnitInterval | None = Field(default=1.0, exclude=True, repr=False)
    ior: float | None = 1.5


class Smooth(Plastic):
    """
    Shortcut for a smooth plastic surface.
    """

    roughness: UnitInterval | None = Field(default=0.1, exclude=True, repr=False)
    ior: float | None = 1.5


class Reflective(Plastic):
    """
    Shortcut for a reflective (smoother than `Smooth`) plastic surface.
    """

    roughness: UnitInterval | None = Field(default=0.01, exclude=True, repr=False)
    ior: float | None = 2.0


class Collision(Plastic):
    """
    Default surface type for collision geometry with a grey color by default.
    """

    color: FArrayType | None = Field(default=(0.5, 0.5, 0.5), exclude=True, repr=False)


class Water(Glass):
    """
    Shortcut for a water surface (using Glass surface with proper values).
    """

    color: FArrayType | None = Field(default=(0.61, 0.98, 0.93), exclude=True, repr=False)
    roughness: UnitInterval | None = Field(default=0.2, exclude=True, repr=False)
    ior: float | None = 1.2


class Iron(Metal):
    """
    Shortcut for a metallic surface with `metal_type = 'iron'`.
    """

    pass


class Aluminium(Metal):
    """
    Shortcut for a metallic surface with `metal_type = 'aluminium'`.
    """

    metal_type: StrEnumType[gs.METAL_TYPE] = gs.METAL_TYPE.ALUMINIUM


class Copper(Metal):
    """
    Shortcut for a metallic surface with `metal_type = 'copper'`.
    """

    metal_type: StrEnumType[gs.METAL_TYPE] = gs.METAL_TYPE.COPPER


class Gold(Metal):
    """
    Shortcut for a metallic surface with `metal_type = 'gold'`.
    """

    metal_type: StrEnumType[gs.METAL_TYPE] = gs.METAL_TYPE.GOLD
