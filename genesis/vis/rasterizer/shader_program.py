"""GLSL shader compilation, preprocessing, and per-context program caching."""

from pathlib import Path
import re

import numpy as np
import OpenGL
from OpenGL.GL import (
    GL_FRAGMENT_SHADER,
    GL_GEOMETRY_SHADER,
    GL_TRUE,
    GL_VERTEX_SHADER,
    glBindVertexArray,
    glDeleteProgram,
    glDeleteVertexArrays,
    glGenVertexArrays,
    glGetUniformLocation,
    glUniform1i,
    glUniform4fv,
    glUniformMatrix4fv,
    glUseProgram,
    shaders,
)

from .constants import UNIFORMS_NAME


_SHADERS_ROOT = Path(__file__).parent / "shaders"
_IFDEF_PATTERN = re.compile(r"#(ifdef|ifndef)\s+([A-Za-z_][A-Za-z_0-9]*)\s*$", re.MULTILINE)


def _preprocess_glsl(source_path: Path, macros: dict[str, int]) -> str:
    src = source_path.read_text()

    def _eval_directive(match: re.Match) -> str:
        is_defined = match.group(2) in macros
        active = is_defined if match.group(1) == "ifdef" else not is_defined
        return "#if 1" if active else "#if 0"

    # Resolve the directives testing a macro before replacing the macros by their values, which would otherwise replace
    # the names that these directives test
    src = _IFDEF_PATTERN.sub(_eval_directive, src)
    for name, value in macros.items():
        src = src.replace(name, str(value))
    return src


class ShaderProgram:
    """Compiled and linked OpenGL shader program with cached uniform locations."""

    def __init__(
        self,
        vertex_shader: Path | str,
        fragment_shader: Path | str,
        geometry_shader: Path | str | None = None,
        defines: dict[str, int] | None = None,
    ):
        self._stages: tuple[tuple[int, Path], ...] = tuple(
            stage
            for stage in (
                (GL_VERTEX_SHADER, Path(vertex_shader)),
                (GL_FRAGMENT_SHADER, Path(fragment_shader)),
                (GL_GEOMETRY_SHADER, Path(geometry_shader)) if geometry_shader is not None else None,
            )
            if stage is not None
        )
        self._macros: dict[str, int] = dict(defines) if defines else {}
        self._program_id: int | None = None
        self._dummy_vao: int | None = None
        # The location of each uniform of 'UNIFORMS_NAME', -1 for one the program lacks or leaves unused. The compiled
        # passes set the uniforms by location, since a lookup by name on every draw costs more than setting the value.
        self.uniforms_loc: np.ndarray | None = None

    def _in_context(self) -> bool:
        return self._program_id is not None

    def _add_to_context(self) -> None:
        assert self._program_id is None
        compiled = [shaders.compileShader(_preprocess_glsl(path, self._macros), stage) for stage, path in self._stages]
        # Core-profile PyOpenGL program creation expects a bound VAO.
        if self._dummy_vao is None:
            self._dummy_vao = glGenVertexArrays(1)
        glBindVertexArray(self._dummy_vao)
        self._program_id = shaders.compileProgram(*compiled, validate=False)
        glBindVertexArray(0)
        self.uniforms_loc = np.fromiter(
            (glGetUniformLocation(self._program_id, name) for name in UNIFORMS_NAME),
            dtype=np.int32,
            count=len(UNIFORMS_NAME),
        )

    def _bind(self) -> None:
        assert self._program_id is not None
        glUseProgram(self._program_id)

    def _unbind(self) -> None:
        glUseProgram(0)

    def delete(self) -> None:
        """Delete the linked GL program and its auxiliary VAO."""
        if self._program_id is None:
            return
        try:
            glDeleteProgram(self._program_id)
            glDeleteVertexArrays(1, [self._dummy_vao])
        except OpenGL.error.Error:
            pass
        self._program_id = None
        self._dummy_vao = None
        self.uniforms_loc = None

    def set_uniform(self, name: str, value: int | np.ndarray | tuple[float, ...]) -> None:
        """Assign an integer, vec4, or mat4 uniform on the currently bound program."""
        loc = glGetUniformLocation(self._program_id, name)
        if isinstance(value, int):
            glUniform1i(loc, value)
            return
        arr = np.ascontiguousarray(value, dtype=np.float32)
        if arr.ndim == 1:
            glUniform4fv(loc, 1, arr)
        else:
            glUniformMatrix4fv(loc, 1, GL_TRUE, arr)


class ShaderProgramCache:
    """Context-scoped cache of compiled ShaderProgram instances."""

    def __init__(self):
        self._programs: dict[tuple[object, str, str, str | None, tuple[tuple[str, int], ...]], ShaderProgram] = {}

    def get_program(
        self,
        vertex_shader: str,
        fragment_shader: str,
        geometry_shader: str | None = None,
        defines: dict[str, int] | None = None,
    ) -> ShaderProgram:
        """Fetch or create a ShaderProgram for the current GL context and macro set."""
        macro_items = tuple(sorted(defines.items())) if defines else ()
        cache_key = (OpenGL.contextdata.getContext(), vertex_shader, fragment_shader, geometry_shader, macro_items)
        program = self._programs.get(cache_key)
        if program is None:
            program = ShaderProgram(
                vertex_shader=_SHADERS_ROOT / vertex_shader,
                fragment_shader=_SHADERS_ROOT / fragment_shader,
                geometry_shader=_SHADERS_ROOT / geometry_shader if geometry_shader is not None else None,
                defines=defines,
            )
            self._programs[cache_key] = program
        return program

    def clear(self) -> None:
        """Delete all cached shader programs across contexts."""
        for program in self._programs.values():
            try:
                program.delete()
            except OpenGL.error.GLError:
                pass
        self._programs.clear()
