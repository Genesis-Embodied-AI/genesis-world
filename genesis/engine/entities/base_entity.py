from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, NamedTuple

import numpy as np
import torch

import genesis as gs
from genesis.engine.materials.base import Material
from genesis.options.surfaces import Surface
from genesis.repr_base import RBC
from genesis.utils.misc import BuildableMixin, DeprecationError

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity.rigid_link import KinematicLink
    from genesis.engine.sensors.base_sensor import Sensor
    from genesis.engine.solvers.base_solver import Solver
    from genesis.options.sensors.options import SensorOptions
    from genesis.typing import IndexType


@dataclass
class EntityDescription:
    """Base class of what one entity of a scene is created from, whatever the solver simulating it.

    The entity spec is the record of what the entity is built from, and a kind of description holds alongside it
    only what its resolution derives, the surface resolved from the spec first.
    """

    spec: gs.entities.Spec
    surface: Surface

    @property
    def coupled_entities(self) -> tuple[str, ...]:
        """Names of entities added before this one whose resolved description is coupled with it."""
        return ()

    @property
    def owned_entities(self) -> tuple[str, ...]:
        """Names of part entities created by resolving this description."""
        return ()


class EntityHooks(NamedTuple):
    """The identifier of an entity and the calls adding and reading its sensors, which the scene adding it hands it."""

    uid: gs.UID
    """The identifier of the entity, whose short form no other entity of the scene shares."""
    add_sensor: "Callable[[Entity | KinematicLink, SensorOptions], Sensor]"
    """Add a sensor to the scene, attached to the entity or to one of its links (see 'Scene.add_sensor')."""
    read_sensors: "Callable[[IndexType | None, int, bool], dict[int, NamedTuple | torch.Tensor]]"
    """Read the sensors attached to the entity of the given index (see 'Scene.read_sensors')."""


class Entity(BuildableMixin, RBC):
    """
    Base class for all types of entities.
    """

    _description_cls: ClassVar[type[EntityDescription]]

    def __init__(self, idx: int, hooks: EntityHooks, solver: "Solver | None", desc: EntityDescription) -> None:
        # A description read from a file can carry any class whose fields match
        if type(desc) is not self._description_cls:
            gs.raise_exception(f"{type(self).__name__} cannot be described by {type(desc).__name__}.")
        spec = desc.spec
        self._desc = desc
        self._idx = idx
        self._idx_local: int | None = None if solver is None else solver.n_entities
        self._hooks = hooks
        self._solver = solver
        # An entity built from several morphs, the variants of a heterogeneous entity, holds the primary one here
        self._morph = spec.morphs[0]
        self._surface = desc.surface
        # The sensors attached to the entity or to its links, in the order they were added
        self._sensors: "gs.List[Sensor]" = gs.List()

        if spec.name is not None:
            self._name = spec.name
        else:
            self._name = f"{self._get_morph_identifier()}_{hooks.uid.short()}"
        self._spec = spec._held_copy(update={"name": self._name})
        # The scene names an entity as it is added, so the description takes the spec recording that name
        desc.spec = self._spec

        gs.logger.info(f"Adding ~<{self.__repr_name__()}>~ ~~<{self._name}>~~. idx: ~<{self._idx}>~, spec: ~<{spec}>~.")

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def uid(self):
        """Unique identifier for the entity."""
        return self._hooks.uid

    @property
    def idx(self):
        return self._idx

    @property
    def idx_local(self) -> int | None:
        """Ordinal index of the entity in its solver (`solver.entities`), or None if solverless."""
        return self._idx_local

    @property
    def scene(self):
        raise DeprecationError("This property has been removed. Please use the scene the entity was added to instead.")

    @property
    def solver(self):
        return self._solver

    @property
    def surface(self):
        return self._surface

    @property
    def morph(self):
        return self._morph

    @property
    def desc(self) -> EntityDescription:
        """The description this entity was created from, which 'Scene.export' writes it as."""
        return self._desc

    @property
    def spec(self) -> gs.entities.Spec:
        """The copy of the spec this entity was constructed from, its name included, which records no more patches.

        They hold the morph and the surface given to the scene, the morph taking the defaults the entity resolves.
        """
        return self._spec

    @property
    def material(self) -> Material:
        """The material of the entity."""
        return self._spec.material

    def _destroy(self) -> None:
        self._is_built = False

    def _repr_brief(self):
        return f"{self.__repr_name__()}, idx: {self.idx}, morph: {self._repr_morph()}, material: {self.material}"

    def _repr_morph(self):
        return f"{self.morph}"

    @property
    def name(self) -> str:
        """
        The name of this entity.

        Returns
        -------
        str
            The entity's name. If a user-specified name was provided during creation,
            that name is returned. Otherwise, an auto-generated name based on the
            morph type and UID is returned.
        """
        return self._name

    @gs.assert_unbuilt
    def add_sensor[SensorT: "Sensor"](self, options: "SensorOptions[SensorT]") -> SensorT:
        """
        Attach a sensor to this entity (see ``Scene.add_sensor``).

        Parameters
        ----------
        options : SensorOptions
            The options for the sensor, describing it relative to this entity.

        Returns
        -------
        sensor : Sensor
            The sensor, which ``sensors`` lists from then on.
        """
        return self._hooks.add_sensor(self, options)

    @property
    def sensors(self) -> "gs.List[Sensor]":
        """List of sensors attached to this entity, as a copy."""
        return gs.List(self._sensors)

    @gs.assert_built
    def read_sensors(self, envs_idx=None, is_ground_truth: bool = False) -> "dict[int, NamedTuple | torch.Tensor]":
        """
        Read every sensor attached to this entity as one structured value per sensor type.

        Always returns fresh tensors independent of the internal sensor storage; the caller is free to mutate the
        result.

        Parameters
        ----------
        envs_idx : array-like | int | slice | None
            Environment selection. Defaults to all environments.
        is_ground_truth : bool
            When True, return ground-truth readings instead of measured readings.

        Returns
        -------
        dict[int, NamedTuple | torch.Tensor]
            For each sensor type with at least one sensor on this entity (keyed by ``gs.sensors.types.<Name>``), its
            structured ``DataT`` aggregate with shape ``([B,] [history,] count, *elem_shape)`` per field (omitting
            ``B`` when ``n_envs == 0``).
        """
        return self._hooks.read_sensors(envs_idx, self._idx, is_ground_truth)

    def _get_global_idx(self, idx_local, idx_local_max, idx_global_start=0, *, unsafe=False, batched_idx=False):
        if idx_local is None:
            idx_global = range(idx_global_start, idx_local_max + idx_global_start)
        elif isinstance(idx_local, (int, np.integer)):
            if idx_local < 0:
                idx_local = idx_local_max + idx_local
            idx_global = (idx_local + idx_global_start,)
        elif isinstance(idx_local, slice):
            start, stop, step = idx_local.indices(idx_local_max)
            idx_global = range(start + idx_global_start, stop + idx_global_start, step)
            if step < 0:
                idx_global = tuple(idx_global)
        elif isinstance(idx_local, range):
            if idx_local and -idx_local_max <= idx_local[0] < 0 and -idx_local_max <= idx_local[-1] < 0:
                # Every entry shifts by the same amount, so the constant step and the range form are preserved
                idx_global = range(
                    idx_local.start + idx_local_max + idx_global_start,
                    idx_local.stop + idx_local_max + idx_global_start,
                    idx_local.step,
                )
            elif idx_local and (idx_local[0] < 0 or idx_local[-1] < 0):
                # Mixed-sign entries wrap by different amounts, which breaks the constant step
                idx_global = [
                    i + idx_global_start + (idx_local_max if -idx_local_max <= i < 0 else 0) for i in idx_local
                ]
            else:
                idx_global = range(
                    idx_local.start + idx_global_start, idx_local.stop + idx_global_start, idx_local.step
                )
            if isinstance(idx_global, range) and idx_global.step < 0:
                idx_global = tuple(idx_global)
        elif isinstance(idx_local, (list, tuple)) and not (batched_idx and np.ndim(idx_local) == 2):
            try:
                idx_global = [
                    i + idx_global_start + (idx_local_max if -idx_local_max <= i < 0 else 0) for i in idx_local
                ]
            except TypeError:
                gs.raise_exception("Expecting a sequence of integers for `idx_local`.")
        else:
            if isinstance(idx_local, (list, tuple)):
                idx_local = np.asarray(idx_local)
            if isinstance(idx_local, torch.Tensor):
                if idx_local.dtype == torch.bool:
                    if idx_local.shape != (idx_local_max,):
                        gs.raise_exception(f"Boolean masks for `idx_local` must have shape ({idx_local_max},).")
                    idx_local, *_ = torch.where(idx_local)
                    is_negative_wrap_required = False
                else:
                    is_negative_wrap_required = idx_local.dtype.is_signed
                    where = torch.where
            elif isinstance(idx_local, np.ndarray):
                if np.issubdtype(idx_local.dtype, np.bool_):
                    if idx_local.shape != (idx_local_max,):
                        gs.raise_exception(f"Boolean masks for `idx_local` must have shape ({idx_local_max},).")
                    idx_local, *_ = np.where(idx_local)
                    is_negative_wrap_required = False
                else:
                    is_negative_wrap_required = not np.issubdtype(idx_local.dtype, np.unsignedinteger)
                    where = np.where
            else:
                gs.raise_exception("Expecting integer indices for `idx_local`.")
            if is_negative_wrap_required:
                # Wrap valid Python-style negatives before the global offset so those entries stay local to the entity
                is_valid_negative = (-idx_local_max <= idx_local) & (idx_local < 0)
                idx_local = where(is_valid_negative, idx_local + idx_local_max, idx_local)
            # Increment may be slow when dealing with heterogenuous data, so it must be avoided if possible
            if idx_global_start > 0:
                idx_global = idx_local + idx_global_start
            else:
                idx_global = idx_local

        # Early return if unsafe
        if unsafe:
            return idx_global

        # Perform a bunch of sanity checks
        idx_global = torch.as_tensor(idx_global, dtype=gs.tc_int, device=gs.device).contiguous()
        ndim = idx_global.ndim
        if ndim == 0:
            idx_global = idx_global[None]
        elif ndim > 1:
            gs.raise_exception("Expecting a 1D tensor for local index.")

        # FIXME: This check is too expensive
        # if (idx_global < 0).any() or (idx_global >= idx_global_start + idx_local_max).any():
        #     gs.raise_exception("`idx_local` exceeds valid range.")

        return idx_global

    # ------------------------------------------------------------------------------------
    # --------------------------------- naming methods -----------------------------------
    # ------------------------------------------------------------------------------------

    def _get_morph_identifier(self) -> str:
        """
        Get the identifier string from the morph for name generation.

        Must be overridden in subclasses to provide type-specific identifiers.
        """
        raise NotImplementedError
