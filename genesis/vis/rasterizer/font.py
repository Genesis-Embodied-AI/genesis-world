"""Single-atlas ASCII glyph rasterization and OpenGL text rendering."""

import ctypes
import os
from pathlib import Path

import freetype
import numpy as np
import OpenGL
from OpenGL.GL import (
    GL_ARRAY_BUFFER,
    GL_BLEND,
    GL_CLAMP_TO_EDGE,
    GL_DEPTH_TEST,
    GL_DYNAMIC_DRAW,
    GL_FALSE,
    GL_FILL,
    GL_FLOAT,
    GL_FRONT_AND_BACK,
    GL_LINEAR,
    GL_NEAREST,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_SRC_ALPHA,
    GL_TEXTURE0,
    GL_TRIANGLES,
    GL_UNPACK_ALIGNMENT,
    glActiveTexture,
    glBindBuffer,
    glBindVertexArray,
    glBlendFunc,
    glBufferData,
    glDeleteBuffers,
    glDeleteVertexArrays,
    glDisable,
    glDrawArrays,
    glEnable,
    glEnableVertexAttribArray,
    glGenBuffers,
    glGenVertexArrays,
    glPixelStorei,
    glPolygonMode,
    glVertexAttribPointer,
)

from .constants import FLOAT_SZ, TexChannels, TextAlign
from .sampler import Sampler
from .texture import Texture


_FONTS_ROOT = Path(__file__).parent / "fonts"
_ASCII_COUNT = 128
_ATLAS_COLS = 16


def _rasterize_ascii_atlas(font_path: Path, pixel_height: int):
    """Rasterize the 128 ASCII glyphs into a single padded texture atlas plus glyph metrics."""
    face = freetype.Face(str(font_path))
    face.set_pixel_sizes(0, pixel_height)
    deterministic = "PYTEST_VERSION" in os.environ

    glyph_bitmaps = []
    sizes = np.zeros((_ASCII_COUNT, 2), dtype=np.int32)
    bearings = np.zeros((_ASCII_COUNT, 2), dtype=np.int32)
    advances = np.zeros(_ASCII_COUNT, dtype=np.int32)

    for code in range(_ASCII_COUNT):
        if deterministic:
            # Bit-exact 1-bit monochrome glyphs keep snapshot tests invariant across FreeType versions.
            face.load_char(
                chr(code),
                freetype.FT_LOAD_RENDER
                | freetype.FT_LOAD_MONOCHROME
                | freetype.FT_LOAD_NO_HINTING
                | freetype.FT_LOAD_NO_AUTOHINT,
            )
            bm = face.glyph.bitmap
            packed = np.asarray(bm.buffer, dtype=np.uint8)
            img = np.unpackbits(packed).reshape(bm.rows, bm.pitch * 8)[:, : bm.width].astype(np.float32)
        else:
            face.load_char(chr(code))
            bm = face.glyph.bitmap
            img = (np.asarray(bm.buffer, dtype=np.float32) / 255.0).reshape((bm.rows, bm.width))

        glyph_bitmaps.append(img)
        sizes[code] = (bm.width, bm.rows)
        bearings[code] = (face.glyph.bitmap_left, face.glyph.bitmap_top)
        advances[code] = face.glyph.advance.x >> 6

    cell_h = max(bm.shape[0] for bm in glyph_bitmaps) + 2
    cell_w = max(bm.shape[1] for bm in glyph_bitmaps) + 2
    atlas_h = (_ASCII_COUNT // _ATLAS_COLS) * cell_h
    atlas_w = _ATLAS_COLS * cell_w
    atlas = np.zeros((atlas_h, atlas_w), dtype=np.float32)
    uv_boxes = np.zeros((_ASCII_COUNT, 4), dtype=np.float32)

    for code, img in enumerate(glyph_bitmaps):
        h, w = img.shape
        y0 = (code // _ATLAS_COLS) * cell_h + 1
        x0 = (code % _ATLAS_COLS) * cell_w + 1
        if img.size:
            # Pad each cell by 1 px with edge replication so linear sampling never bleeds from neighbor glyphs.
            atlas[y0 - 1 : y0 + h + 1, x0 - 1 : x0 + w + 1] = np.pad(img, 1, mode="edge")
        # Texture upload flips image rows vertically, so row y maps to v = 1 - y / atlas_h.
        uv_boxes[code] = (x0 / atlas_w, 1.0 - (y0 + h) / atlas_h, (x0 + w) / atlas_w, 1.0 - y0 / atlas_h)

    filt = GL_NEAREST if deterministic else GL_LINEAR
    sampler = Sampler(mag_filter=filt, min_filter=filt, wrap_s=GL_CLAMP_TO_EDGE, wrap_t=GL_CLAMP_TO_EDGE)
    texture = Texture(sampler=sampler, source=atlas, source_channels=TexChannels.R)
    return texture, sizes, bearings, advances, uv_boxes


class Font:
    """Single-size ASCII font rendered in one draw call from a glyph atlas."""

    def __init__(self, font_file: Path | str, font_pt: int):
        self._atlas, self._sizes, self._bearings, self._advances, self._uv_boxes = _rasterize_ascii_atlas(
            Path(font_file), font_pt
        )
        self._vao: int | None = None
        self._vbo: int | None = None

    def _in_context(self) -> bool:
        return self._vao is not None

    def _add_to_context(self) -> None:
        self._vao = glGenVertexArrays(1)
        self._vbo = glGenBuffers(1)
        glBindVertexArray(self._vao)
        glBindBuffer(GL_ARRAY_BUFFER, self._vbo)
        glBufferData(GL_ARRAY_BUFFER, FLOAT_SZ * 24, None, GL_DYNAMIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 4 * FLOAT_SZ, ctypes.c_void_p(0))
        glBindVertexArray(0)

        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        if not self._atlas._in_context():
            self._atlas._add_to_context()

    def delete(self) -> None:
        """Free the glyph atlas texture and quad geometry buffers."""
        glBindVertexArray(0)
        self._atlas.delete()
        if self._vao is not None:
            glDeleteVertexArrays(1, [self._vao])
            glDeleteBuffers(1, [self._vbo])
            self._vao = None
            self._vbo = None

    def render_string(self, text: str, x: float, y: float, align: TextAlign) -> None:
        """Draw an ASCII text line using the currently bound text shader program."""
        codes = np.frombuffer(text.encode("ascii"), dtype=np.uint8)
        if not len(codes):
            return

        sizes = self._sizes[codes]
        bearings = self._bearings[codes]
        advances = self._advances[codes]

        if align == TextAlign.BOTTOM_RIGHT:
            x -= float(advances.sum())
        else:
            y -= float(max(bearings[:, 1].max(), 0))

        pen_x = x + np.concatenate(((0.0,), np.cumsum(advances[:-1])))
        x0 = pen_x + bearings[:, 0]
        x1 = x0 + sizes[:, 0]
        y0 = y - (sizes[:, 1] - bearings[:, 1])
        y1 = y0 + sizes[:, 1]
        u0, v0, u1, v1 = self._uv_boxes[codes].T

        quads = np.empty((len(codes), 6, 4), dtype=np.float32)
        quads[:, 0] = np.column_stack((x0, y0, u0, v0))
        quads[:, 1] = np.column_stack((x1, y0, u1, v0))
        quads[:, 2] = np.column_stack((x1, y1, u1, v1))
        quads[:, 3] = quads[:, 2]
        quads[:, 4] = np.column_stack((x0, y1, u0, v1))
        quads[:, 5] = quads[:, 0]

        glActiveTexture(GL_TEXTURE0)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDisable(GL_DEPTH_TEST)
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

        glBindVertexArray(self._vao)
        self._atlas._bind()
        glBindBuffer(GL_ARRAY_BUFFER, self._vbo)
        glBufferData(GL_ARRAY_BUFFER, quads.nbytes, quads, GL_DYNAMIC_DRAW)
        glDrawArrays(GL_TRIANGLES, 0, 6 * len(codes))
        glBindVertexArray(0)
        self._atlas._unbind()


class FontCache:
    """Context-scoped cache of loaded Font atlases."""

    def __init__(self):
        self._fonts: dict[tuple[object, str, int], Font] = {}

    def get_font(self, font_name: str, font_pt: int) -> Font:
        """Fetch or rasterize a font atlas for the current GL context."""
        cache_key = (OpenGL.contextdata.getContext(), font_name, font_pt)
        font = self._fonts.get(cache_key)
        if font is None:
            font = Font(_FONTS_ROOT / f"{font_name}.ttf", font_pt)
            self._fonts[cache_key] = font
        return font

    def clear(self) -> None:
        """Release all cached fonts across contexts."""
        for font in self._fonts.values():
            try:
                font.delete()
            except OpenGL.error.GLError:
                pass
        self._fonts.clear()
