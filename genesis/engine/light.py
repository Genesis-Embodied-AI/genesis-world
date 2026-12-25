"""The handle of a light of the scene (see ``scene.add_light``)."""

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

import genesis as gs
from genesis.options.lights import Kelvin, LightOptions
from genesis.repr_base import RBC
from genesis.utils.misc import BuildableMixin, sanitize_index, tensor_to_array

if TYPE_CHECKING:
    from genesis.typing import IndexType


class LightPatch(NamedTuple):
    """A color or a dimmer patch set in some environments before the scene builds."""

    envs_idx: np.ndarray | slice | None
    """The indices or the mask of the environments it is set in, None for all of them."""
    color: tuple[float, float, float] | None = None
    """The color in linear RGB, None for a patch of the dimmer."""
    dimmer: float | None = None
    """The dimmer, None for a patch of the color."""


@dataclasses.dataclass
class LightDescription:
    """Describe one light as it was added to a scene: its options and its per-environment patches."""

    options: LightOptions
    patches: list[LightPatch] = dataclasses.field(default_factory=list)
    """The colors and the dimmers set before the scene builds, in the order they were set."""


class Light(BuildableMixin, RBC):
    """A light of the scene, in every environment, with a color and a dimmer per environment."""

    def __init__(self, options: LightOptions, patches: Sequence[LightPatch] = ()) -> None:
        self._desc = LightDescription(options.model_copy(deep=True), list(patches))

    @property
    def options(self) -> LightOptions:
        """The options the light is declared with."""
        return self._desc.options

    @property
    def desc(self) -> LightDescription:
        """The description this light was created from, which 'Scene.export' writes it as."""
        return self._desc

    def build(self, n_envs: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Settle the color and the dimmer of the light in each parallel environment.

        Returns the color of the light in linear RGB and its dimmer, each with one row per environment, or a single row
        in a scene without parallel environments.
        """
        color = np.tile(self.options.rgb, (max(n_envs, 1), 1))
        dimmer = np.full(max(n_envs, 1), self.options.dimmer)
        for patch in self._desc.patches:
            envs_idx = slice(None)
            if patch.envs_idx is not None:
                if n_envs == 0:
                    gs.raise_exception("A scene without parallel environments takes 'envs_idx=None' alone.")
                envs_idx = tensor_to_array(sanitize_index(patch.envs_idx, -1, n_envs, 0, "envs_idx"))
                # 'sanitize_index' leaves the range to its caller
                if ((envs_idx < 0) | (envs_idx >= n_envs)).any():
                    gs.raise_exception(f"'envs_idx' out of range: {envs_idx.tolist()} for {n_envs} environments.")
            if patch.color is not None:
                color[envs_idx] = patch.color
            else:
                dimmer[envs_idx] = patch.dimmer
        self._is_built = True
        return color, dimmer

    @gs.assert_unbuilt
    def set_color(self, color: tuple[float, float, float] | Kelvin, envs_idx: "IndexType | None" = None) -> None:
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
        if envs_idx is not None and not isinstance(envs_idx, slice):
            # A copy, since the environments set before the scene builds outlive the call
            envs_idx = np.array(tensor_to_array(envs_idx))
        self._desc.patches.append(LightPatch(envs_idx, color=color))

    @gs.assert_unbuilt
    def set_dimmer(self, dimmer: float, envs_idx: "IndexType | None" = None) -> None:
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
        if envs_idx is not None and not isinstance(envs_idx, slice):
            # See 'set_color'
            envs_idx = np.array(tensor_to_array(envs_idx))
        self._desc.patches.append(LightPatch(envs_idx, dimmer=dimmer))
