"""Options of the contacts between a pair of materials (see 'Scene.set_material_pair')."""

from pydantic import ConfigDict

from genesis.engine.materials.rigid import FrictionRollingType, FrictionTorsionalType, FrictionType

from .options import Options


class RigidContact(Options):
    """Options of the contacts between two rigid materials (see ``Scene.set_material_pair``).

    A field left to None keeps the value the contacts take otherwise: the one of a less specific pair, else the largest
    coefficient of the two geoms in contact.

    Parameters
    ----------
    friction : float | None, optional
        The sliding friction coefficient, in [0.0, 5.0] for simulation stability. Defaults to None.
    friction_torsional : float | None, optional
        The torsional friction coefficient in meters (see ``gs.materials.Rigid.friction_torsional``). Defaults to None.
    friction_rolling : float | None, optional
        The rolling friction coefficient in meters (see ``gs.materials.Rigid.friction_rolling``). Defaults to None.
    """

    # Frozen, since assigning a field skips the validators
    model_config = ConfigDict(frozen=True)

    friction: FrictionType | None = None
    friction_torsional: FrictionTorsionalType | None = None
    friction_rolling: FrictionRollingType | None = None
