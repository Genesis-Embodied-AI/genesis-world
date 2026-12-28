"""OpenGL 2D, 2D-array, and cubemap texture objects."""

from typing import Any

import numpy as np
import OpenGL
from OpenGL.GL import (
    GL_CLAMP_TO_BORDER,
    GL_CLAMP_TO_EDGE,
    GL_COLOR_ATTACHMENT0,
    GL_COMPARE_REF_TO_TEXTURE,
    GL_DEPTH_ATTACHMENT,
    GL_DEPTH_COMPONENT,
    GL_DEPTH_COMPONENT16,
    GL_DEPTH_COMPONENT24,
    GL_DEPTH_COMPONENT32F,
    GL_FLOAT,
    GL_FRAMEBUFFER,
    GL_GREATER,
    GL_HALF_FLOAT,
    GL_LINEAR,
    GL_LINEAR_MIPMAP_LINEAR,
    GL_MAX_ARRAY_TEXTURE_LAYERS,
    GL_NEAREST,
    GL_RED,
    GL_RG,
    GL_RGB,
    GL_RGB16F,
    GL_RGBA,
    GL_RGBA16F,
    GL_TEXTURE_2D,
    GL_TEXTURE_2D_ARRAY,
    GL_TEXTURE_BORDER_COLOR,
    GL_TEXTURE_COMPARE_FUNC,
    GL_TEXTURE_COMPARE_MODE,
    GL_TEXTURE_CUBE_MAP,
    GL_TEXTURE_CUBE_MAP_POSITIVE_X,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_R,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_UNPACK_ALIGNMENT,
    GL_UNSIGNED_BYTE,
    GL_UNSIGNED_INT,
    GL_UNSIGNED_SHORT,
    glBindTexture,
    glDeleteTextures,
    glFramebufferTexture,
    glFramebufferTexture2D,
    glGenTextures,
    glGenerateMipmap,
    glGetFloat,
    glGetIntegerv,
    glPixelStorei,
    glTexImage2D,
    glTexImage3D,
    glTexParameterf,
    glTexParameterfv,
    glTexParameteri,
    glTexSubImage3D,
)
from OpenGL.GL.EXT import texture_filter_anisotropic

import genesis as gs

from .constants import TexChannels
from .sampler import Sampler
from .utils import format_texture_source


_CHANNEL_GL_FORMAT = (GL_RED, GL_RG, GL_RGB, GL_RGBA, GL_DEPTH_COMPONENT)
_DEPTH_INTERNAL_FORMATS = {
    GL_UNSIGNED_SHORT: GL_DEPTH_COMPONENT16,
    GL_UNSIGNED_INT: GL_DEPTH_COMPONENT24,
}


class Texture:
    """Host-backed or render-target OpenGL texture (2D or 2D array)."""

    def __init__(
        self,
        sampler: Sampler | None = None,
        source: Any = None,
        source_channels: TexChannels | None = None,
        width: int | None = None,
        height: int | None = None,
        tex_type: int = GL_TEXTURE_2D,
        data_format: int = GL_UNSIGNED_BYTE,
    ):
        self.source_channels = source_channels
        self.sampler = Sampler() if sampler is None else sampler
        self.width = width
        self.height = height
        self.tex_type = tex_type
        self.data_format = data_format
        self.source = source

        self._texid: int | None = None
        self._pending_layers: dict[int, np.ndarray] = {}
        self.layers_shown: np.ndarray | None = None

    @property
    def source(self):
        return self._source

    @source.setter
    def source(self, value):
        if value is None:
            self._source = None
        elif isinstance(value, np.ndarray) and value.ndim == 4:
            self._source = np.ascontiguousarray(value[..., : self.source_channels.n_channels])
        else:
            self._source = format_texture_source(value, self.source_channels)

        self._layers_alpha_min = None
        if self.source_channels == TexChannels.RGBA and self._source is not None:
            self._layers_alpha_min = self._source[..., 3].min(axis=(-2, -1))

    @property
    def is_transparent(self) -> bool:
        """Return whether any visible texel has alpha below fully opaque."""
        if self._layers_alpha_min is None:
            return False
        mins = self._layers_alpha_min if self.layers_shown is None else self._layers_alpha_min[self.layers_shown]
        opaque = 255 if self._source.dtype == np.uint8 else 1.0
        return bool((mins < opaque).any())

    @property
    def _gl_format(self) -> int:
        return _CHANNEL_GL_FORMAT[self.source_channels]

    @property
    def _gl_internal_format(self) -> int:
        fmt = self._gl_format
        if fmt == GL_DEPTH_COMPONENT:
            return _DEPTH_INTERNAL_FORMATS.get(self.data_format, GL_DEPTH_COMPONENT32F)
        if self.data_format == GL_HALF_FLOAT:
            return GL_RGBA16F if fmt == GL_RGBA else GL_RGB16F
        return fmt

    def set_layers(self, layers_idx: np.ndarray, images: np.ndarray) -> None:
        """Stage updated layers of a 2D texture array for the next GPU upload."""
        n_ch = self.source_channels.n_channels
        for layer, img in zip(layers_idx.tolist(), images[..., :n_ch]):
            self._pending_layers[layer] = np.ascontiguousarray(img[::-1])
        if self._layers_alpha_min is not None:
            self._layers_alpha_min[layers_idx] = images[..., 3].min(axis=(-2, -1))

    def upload_layers(self) -> None:
        """Transfer staged 2D texture array layers to the GPU and clear the staging dict."""
        if self._texid is None or not self._pending_layers:
            return
        height, width = self._source.shape[1:3]
        glBindTexture(self.tex_type, self._texid)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        for layer, pixels in self._pending_layers.items():
            glTexSubImage3D(self.tex_type, 0, 0, 0, layer, width, height, 1, self._gl_format, self.data_format, pixels)
        self._pending_layers.clear()
        glBindTexture(self.tex_type, 0)

    def _in_context(self) -> bool:
        return self._texid is not None

    def _add_to_context(self) -> None:
        if self._texid is not None:
            return

        fmt = self._gl_format
        internal_fmt = self._gl_internal_format
        is_array = self.tex_type == GL_TEXTURE_2D_ARRAY
        has_source = self._source is not None

        pixels = None
        width, height = self.width, self.height
        if has_source:
            flip_axis = 1 if is_array else 0
            pixels = np.ascontiguousarray(np.flip(self._source, axis=flip_axis))
            height, width = self._source.shape[1:3] if is_array else self._source.shape[:2]

        self._texid = glGenTextures(1)
        glBindTexture(self.tex_type, self._texid)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)

        if is_array:
            max_layers = glGetIntegerv(GL_MAX_ARRAY_TEXTURE_LAYERS)
            if len(self._source) > max_layers:
                gs.raise_exception(
                    f"A dynamic texture takes {len(self._source)} layers, more than the {max_layers} this GPU holds. "
                    "Use fewer variants, or for a texture with a batched variant, render fewer environments with "
                    "'rendered_envs_idx' of the visualization options."
                )
            glTexImage3D(
                self.tex_type, 0, internal_fmt, width, height, len(self._source), 0, fmt, self.data_format, pixels
            )
        else:
            glTexImage2D(self.tex_type, 0, internal_fmt, width, height, 0, fmt, self.data_format, pixels)

        if has_source and not is_array:
            glGenerateMipmap(self.tex_type)

        mag = self.sampler.mag_filter
        if mag is None:
            mag = GL_LINEAR if has_source else GL_NEAREST
        min_f = self.sampler.min_filter
        if min_f is None:
            if is_array:
                min_f = GL_LINEAR
            elif has_source:
                min_f = GL_LINEAR_MIPMAP_LINEAR
            else:
                min_f = GL_NEAREST

        glTexParameteri(self.tex_type, GL_TEXTURE_MAG_FILTER, mag)
        glTexParameteri(self.tex_type, GL_TEXTURE_MIN_FILTER, min_f)
        glTexParameteri(self.tex_type, GL_TEXTURE_WRAP_S, self.sampler.wrap_s)
        glTexParameteri(self.tex_type, GL_TEXTURE_WRAP_T, self.sampler.wrap_t)

        border = (
            np.ones(4, dtype=np.float32)
            if fmt == GL_DEPTH_COMPONENT or self.data_format == GL_HALF_FLOAT
            else np.full(4, 255, dtype=np.uint8)
        )
        glTexParameterfv(self.tex_type, GL_TEXTURE_BORDER_COLOR, border)

        if fmt == GL_DEPTH_COMPONENT and self.data_format == GL_UNSIGNED_SHORT:
            # 16-bit hardware shadow map sampled via sampler2DShadow with bilinear PCF and lit outside border.
            glTexParameteri(self.tex_type, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE)
            glTexParameteri(self.tex_type, GL_TEXTURE_COMPARE_FUNC, GL_GREATER)
            glTexParameteri(self.tex_type, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexParameteri(self.tex_type, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(self.tex_type, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER)
            glTexParameteri(self.tex_type, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER)

        if has_source:
            if texture_filter_anisotropic.glInitTextureFilterAnisotropicEXT():
                max_aniso = glGetFloat(texture_filter_anisotropic.GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT)
                glTexParameterf(self.tex_type, texture_filter_anisotropic.GL_TEXTURE_MAX_ANISOTROPY_EXT, max_aniso)
            else:
                gs.logger.debug("Current OpenGL context does not support anisotropic filtering. Disabling it...")

        glBindTexture(self.tex_type, 0)

    def _bind(self) -> None:
        glBindTexture(self.tex_type, self._texid)

    def _unbind(self) -> None:
        glBindTexture(self.tex_type, 0)

    def _bind_as_depth_attachment(self) -> None:
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, self.tex_type, self._texid, 0)

    def _bind_as_color_attachment(self) -> None:
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, self.tex_type, self._texid, 0)

    def delete(self) -> None:
        """Delete the OpenGL texture object."""
        self._unbind()
        if self._texid is None:
            return
        try:
            glDeleteTextures([self._texid])
        except OpenGL.error.Error:
            pass
        self._texid = None


class CubeMapTexture(Texture):
    """Six-face OpenGL cubemap texture used as a depth or color render target."""

    def __init__(self, size: int, source_channels: TexChannels, data_format: int, sampler: Sampler):
        super().__init__(
            sampler=sampler,
            source_channels=source_channels,
            width=size,
            height=size,
            tex_type=GL_TEXTURE_CUBE_MAP,
            data_format=data_format,
        )

    def _add_to_context(self) -> None:
        if self._texid is not None:
            return
        self._texid = glGenTextures(1)
        glBindTexture(self.tex_type, self._texid)
        for i_face in range(6):
            glTexImage2D(
                GL_TEXTURE_CUBE_MAP_POSITIVE_X + i_face,
                0,
                self._gl_internal_format,
                self.width,
                self.height,
                0,
                self._gl_format,
                self.data_format,
                None,
            )
        glTexParameteri(self.tex_type, GL_TEXTURE_MAG_FILTER, self.sampler.mag_filter)
        glTexParameteri(self.tex_type, GL_TEXTURE_MIN_FILTER, self.sampler.min_filter)
        for axis in (GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TEXTURE_WRAP_R):
            glTexParameteri(self.tex_type, axis, GL_CLAMP_TO_EDGE)
        glBindTexture(self.tex_type, 0)

    def _bind_as_depth_attachment(self, i_face: int | None = None) -> None:
        if i_face is None:
            glFramebufferTexture(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, self._texid, 0)
        else:
            glFramebufferTexture2D(
                GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_CUBE_MAP_POSITIVE_X + i_face, self._texid, 0
            )

    def _bind_as_color_attachment(self, i_face: int | None = None) -> None:
        if i_face is None:
            glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, self._texid, 0)
        else:
            glFramebufferTexture2D(
                GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_CUBE_MAP_POSITIVE_X + i_face, self._texid, 0
            )
