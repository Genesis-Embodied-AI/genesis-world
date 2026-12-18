"""The handle of a light of the scene (see ``scene.add_light``)."""

from typing import TYPE_CHECKING

import numpy as np

import genesis as gs
from genesis.repr_base import RBC
from genesis.utils.misc import BuildableMixin, tensor_to_array

if TYPE_CHECKING:
    from genesis.options.vis import Kelvin, LightIntensity, LightOptions
    from genesis.typing import IndexType


class Light(BuildableMixin, RBC):
    """A light of the scene, in every environment, with an intensity and a color per environment."""

    def __init__(self, options: "LightOptions") -> None:
        self._options = options
        # The values set before build in the order they were set, each with the environments it selects, None for all
        self._intensity_writes: list[tuple[tuple[int, ...] | None, "LightIntensity"]] = []
        self._color_writes: list[tuple[tuple[int, ...] | None, "tuple[float, float, float] | Kelvin"]] = []

    @property
    def options(self) -> "LightOptions":
        """The options the light is declared with."""
        return self._options

    @gs.assert_unbuilt
    def set_intensity(self, intensity: "float | LightIntensity", envs_idx: "IndexType | None" = None) -> None:
        """
        Set the intensity of the light in some environments, before the scene builds.

        Parameters
        ----------
        intensity : float | LightIntensity
            The intensity, as the option ``intensity`` of the light takes it. An intensity of 0 turns the light off.
        envs_idx : None | int | array_like, optional
            The environments to set it in, every environment if None. A scene without parallel environments takes None
            alone, which it checks as it builds. Defaults to None.
        """
        intensity = type(self._options)(intensity=intensity).intensity
        self._intensity_writes.append((_sanitize_envs_idx(envs_idx), intensity))

    @gs.assert_unbuilt
    def set_color(self, color: "tuple[float, float, float] | Kelvin", envs_idx: "IndexType | None" = None) -> None:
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
        self._color_writes.append((_sanitize_envs_idx(envs_idx), type(self._options)(color=color).color))

    def build(self, n_envs: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Settle the intensity and the color of the light in each environment, 'n_envs' being their number.

        Returns the emission of the light in each environment, in the unit of its kind (see ``LightOptions.emission``),
        then its color in linear RGB, each with one row per environment, a single row without parallel ones.
        """
        options = self._options
        intensity = np.full(max(n_envs, 1), options.emission(options.intensity))
        color = np.empty((max(n_envs, 1), 3))
        color[:] = options.color.rgb if isinstance(options.color, gs.options.vis.Kelvin) else options.color
        for values, writes in ((intensity, self._intensity_writes), (color, self._color_writes)):
            for envs_idx, value in writes:
                if envs_idx is not None:
                    if n_envs == 0:
                        gs.raise_exception("A scene without parallel environments takes 'envs_idx=None' alone.")
                    if max(envs_idx) >= n_envs:
                        gs.raise_exception(f"'envs_idx' out of range: {envs_idx} for {n_envs} environments.")
                if values is intensity:
                    value = options.emission(value)
                elif isinstance(value, gs.options.vis.Kelvin):
                    value = value.rgb
                values[slice(None) if envs_idx is None else list(envs_idx)] = value
        self._is_built = True
        return intensity, color


def _sanitize_envs_idx(envs_idx: "IndexType | None") -> tuple[int, ...] | None:
    if envs_idx is None:
        return None
    envs_idx = np.atleast_1d(tensor_to_array(envs_idx))
    if envs_idx.ndim != 1 or len(envs_idx) == 0 or not np.issubdtype(envs_idx.dtype, np.integer):
        gs.raise_exception(f"'envs_idx' must be an index or a nonempty sequence of indices, got {envs_idx.tolist()}.")
    if (envs_idx < 0).any() or len(np.unique(envs_idx)) < len(envs_idx):
        gs.raise_exception(f"'envs_idx' must hold distinct nonnegative indices, got {envs_idx.tolist()}.")
    return tuple(envs_idx.tolist())
