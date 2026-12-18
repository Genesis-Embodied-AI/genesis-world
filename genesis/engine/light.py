"""The handle of a light of the scene (see ``scene.add_light``)."""

from typing import TYPE_CHECKING

from genesis.repr_base import RBC

if TYPE_CHECKING:
    from genesis.options.vis import LightOptions


class Light(RBC):
    """A light of the scene, in every environment or in some of them."""

    def __init__(self, options: "LightOptions", envs_idx: tuple[int, ...] | None) -> None:
        self._options = options
        self._envs_idx = envs_idx

    @property
    def options(self) -> "LightOptions":
        """The options the light is declared with."""
        return self._options

    @property
    def envs_idx(self) -> tuple[int, ...] | None:
        """The environments holding the light, None for every environment."""
        return self._envs_idx
