import re
from enum import Enum, auto
from typing import TYPE_CHECKING, Annotated, ClassVar

from pydantic import BeforeValidator, ConfigDict, StrictBool, StrictStr, field_validator
from pydantic_core import PydanticCustomError

import genesis as gs
from genesis.constants import STRUCTURE
from genesis.options.options import Options

if TYPE_CHECKING:
    from genesis.engine.entities.base_entity import Entity


SAMPLER_PATTERN = re.compile(r"pbs(-[1-9]\d*)?|random|regular(-min-volume)?")


def _validate_sampler(v: str) -> str:
    if not isinstance(v, str) or not SAMPLER_PATTERN.fullmatch(v):
        raise PydanticCustomError(
            "invalid_sampler",
            "Input should be 'pbs', 'pbs-<res>' with a positive resolution, 'random', 'regular' or "
            "'regular-min-volume'",
            {"value": v},
        )
    return v


SamplerType = Annotated[str, BeforeValidator(_validate_sampler)]


class FieldRole(Enum):
    """What a field of a material stands for, given beside its type as ``Annotated[..., FieldRole.SIMULATION]``."""

    SIMULATION = auto()
    """How the entities of the material are simulated rather than what they are made of, such as the resolution of a
    grid. Materials differing by such fields alone are the same material in a pair (see ``Scene.set_material_pair``)."""


class Material[EntityT: "Entity"](Options):
    """
    The base class of materials.

    Note
    ----
    This class should *not* be instantiated directly.

    Parameters
    ----------
    name : str | None, optional
        A name telling the material apart from others of equal parameters, which are otherwise the same material in the
        pairs of ``Scene.set_material_pair``. Defaults to None.
    """

    # Frozen, so that entities share a material as configuration and materials of equal options compare and hash equal
    model_config = ConfigDict(frozen=True)

    structure: ClassVar[STRUCTURE]
    """How the shape and the connectivity of the entities of the material change, which decides how they are drawn and
    whether their visual geoms admit DynamicVertices."""

    name: StrictStr | None = None
    use_visual_raycasting: Annotated[StrictBool | None, FieldRole.SIMULATION] = None

    @field_validator("use_visual_raycasting")
    @classmethod
    def _deprecate_use_visual_raycasting(cls, value: bool | None) -> bool | None:
        if value is not None:
            gs.logger.warning(
                "'use_visual_raycasting' of the material is deprecated. Set it on the entity spec instead, such as "
                f"'gs.entities.Rigid(use_visual_raycasting={value})'."
            )
        return value

    @property
    def _physical_key(self) -> tuple:
        """What identifies the material in a pair: its class and its fields, those of role SIMULATION excluded."""
        cls = type(self)
        return (
            cls,
            *(
                getattr(self, name)
                for name, info in cls.model_fields.items()
                if FieldRole.SIMULATION not in info.metadata
            ),
        )
