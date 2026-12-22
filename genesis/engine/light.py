"""The handle of a light of the scene (see ``scene.add_light``)."""

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.render_context import Lights
from genesis.options.lights import LightOptions
from genesis.repr_base import RBC
from genesis.utils.misc import BuildableMixin, tensor_to_array

if TYPE_CHECKING:
    from genesis.options.lights import Kelvin


class LightWrite(NamedTuple):
    """A color or a dimmer set in some environments."""

    envs_idx: tuple[int, ...] | None
    """The environments it is set in, None for all of them."""
    color: tuple[float, float, float] | None = None
    """The color in linear RGB, None for a write of the dimmer."""
    dimmer: float | None = None
    """The dimmer, None for a write of the color."""


@dataclasses.dataclass
class LightDescription:
    """Describe one light as it was added to a scene: its options, and what its handle set per environment."""

    options: LightOptions
    writes: list[LightWrite] = dataclasses.field(default_factory=list)
    """The colors and the dimmers set before the scene builds, in the order they were set."""


class Light(BuildableMixin, RBC):
    """A light of the scene, in every environment, with a color and a dimmer per environment."""

    def __init__(self, desc: LightDescription) -> None:
        self._desc = desc

    @property
    def options(self) -> LightOptions:
        """The options the light is declared with."""
        return self._desc.options

    @gs.assert_unbuilt
    def set_color(
        self,
        color: "tuple[float, float, float] | Kelvin",
        envs_idx: int | range | Sequence[int] | np.ndarray | torch.Tensor | None = None,
    ) -> None:
        """
        Set the color of the light in some environments, before the scene builds.

        Parameters
        ----------
        color : tuple of float, shape (3,) | Kelvin
            The color, as the option ``color`` of the light takes it.
        envs_idx : None | int | array_like, optional
            The environments to set it in, every environment if None. A scene without parallel environments takes None
            alone, which it checks as it builds. Defaults to None.
        """
        color = type(self.options)(color=color).rgb
        self._desc.writes.append(LightWrite(_sanitize_envs_idx(envs_idx), color=color))

    @gs.assert_unbuilt
    def set_dimmer(
        self, dimmer: float, envs_idx: int | range | Sequence[int] | np.ndarray | torch.Tensor | None = None
    ) -> None:
        """
        Set the dimmer of the light in some environments, before the scene builds.

        Parameters
        ----------
        dimmer : float
            The factor scaling the intensity of the options, 0 to turn the light off and above 1 to brighten it.
        envs_idx : None | int | array_like, optional
            The environments to set it in, every environment if None. A scene without parallel environments takes None
            alone, which it checks as it builds. Defaults to None.
        """
        dimmer = type(self.options)(dimmer=dimmer).dimmer
        self._desc.writes.append(LightWrite(_sanitize_envs_idx(envs_idx), dimmer=dimmer))

    def build(self, n_envs: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Settle the color and the dimmer of the light in each environment, 'n_envs' being their number.

        Returns the color of the light in linear RGB and its dimmer, each with one row per environment, a single row
        without parallel ones.
        """
        color = np.tile(self.options.rgb, (max(n_envs, 1), 1))
        dimmer = np.full(max(n_envs, 1), self.options.dimmer)
        for write in self._desc.writes:
            if write.envs_idx is not None:
                if n_envs == 0:
                    gs.raise_exception("A scene without parallel environments takes 'envs_idx=None' alone.")
                if max(write.envs_idx) >= n_envs:
                    gs.raise_exception(f"'envs_idx' out of range: {write.envs_idx} for {n_envs} environments.")
            envs_idx = slice(None) if write.envs_idx is None else list(write.envs_idx)
            if write.color is not None:
                color[envs_idx] = write.color
            else:
                dimmer[envs_idx] = write.dimmer
        self._is_built = True
        return color, dimmer


def build_lights(lights: Sequence[Light], n_envs: int) -> Lights:
    """Build lights into the record that the renderers read, 'n_envs' being the number of parallel environments."""
    n_envs_, n_lights = max(n_envs, 1), len(lights)
    color = np.empty((n_envs_, n_lights, 3), gs.np_float)
    dimmer = np.empty((n_envs_, n_lights), gs.np_float)
    pos = np.zeros((n_envs_, n_lights, 3), gs.np_float)
    quat = np.empty((n_envs_, n_lights, 4), gs.np_float)
    dimensions = np.zeros((n_lights, 3), gs.np_float)
    for i, light in enumerate(lights):
        color[:, i], dimmer[:, i] = light.build(n_envs)
        options = light.options
        if isinstance(options, gs.lights.DirectionalLight):
            quat[:, i] = gu.R_to_quat(gu.z_up_to_R(-np.array(options.dir)))
        else:
            pos[:, i], quat[:, i] = options.pos, options.quat
        if isinstance(options, gs.lights.AreaLight):
            dimensions[i] = options.shape.dimensions
    return Lights(tuple(light.options for light in lights), dimensions, color, dimmer, pos, quat)


def _sanitize_envs_idx(envs_idx) -> tuple[int, ...] | None:
    if envs_idx is None:
        return None
    envs_idx = np.atleast_1d(tensor_to_array(envs_idx))
    if envs_idx.ndim != 1 or len(envs_idx) == 0 or not np.issubdtype(envs_idx.dtype, np.integer):
        gs.raise_exception(f"'envs_idx' must be an index or a nonempty sequence of indices, got {envs_idx.tolist()}.")
    if (envs_idx < 0).any() or len(np.unique(envs_idx)) < len(envs_idx):
        gs.raise_exception(f"'envs_idx' must hold distinct nonnegative indices, got {envs_idx.tolist()}.")
    return tuple(envs_idx.tolist())
