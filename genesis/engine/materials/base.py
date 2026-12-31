import re
from typing import TYPE_CHECKING, Annotated, ClassVar

from pydantic import BeforeValidator, ConfigDict, Field, StrictBool, StrictStr, field_validator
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


class EntityOnly:
    """Metadata marker for material fields that apply to the entity as a whole and cannot be overridden per geom."""


class Material[EntityT: "Entity"](Options):
    """
    The base class of materials.

    Note
    ----
    This class should *not* be instantiated directly.

    Parameters
    ----------
    name : str | None, optional
        A name identifying the material in the pairs of ``Scene.set_material_pair``. Entities whose materials share a
        name must use the same material class. Defaults to None.
    """

    # Frozen, so that entities share a material as configuration and materials of equal options compare and hash equal
    model_config = ConfigDict(frozen=True)

    structure: ClassVar[STRUCTURE]
    """How the shape and the connectivity of the entities of the material change, which decides how they are drawn and
    whether their visual geoms admit DynamicVertices."""

    name: Annotated[StrictStr, Field(min_length=1)] | None = None
    use_visual_raycasting: Annotated[StrictBool | None, EntityOnly] = None

    @field_validator("use_visual_raycasting")
    @classmethod
    def _deprecate_use_visual_raycasting(cls, value: bool | None) -> bool | None:
        if value is not None:
            gs.logger.warning(
                "'use_visual_raycasting' of the material is deprecated. Set it on the entity spec instead, such as "
                f"'gs.entities.Rigid(use_visual_raycasting={value})'."
            )
        return value
