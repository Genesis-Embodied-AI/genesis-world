from abc import ABC, abstractmethod
from collections.abc import Mapping
from enum import IntEnum
from typing import TYPE_CHECKING, Generic, TypeVar

import genesis as gs
from genesis.engine.solvers.base_solver import CheckpointMixin, ErrnoMixin
from genesis.options.solvers import BaseCouplerOptions
from genesis.repr_base import RBC
from genesis.typing import IndexType
from genesis.utils.misc import BatchedMixin, BuildableMixin
from genesis.utils.registry import Registry

if TYPE_CHECKING:
    from genesis.engine.entities.base_entity import EntityDescription
    from genesis.engine.render_context import ScopedRenderContext
    from genesis.engine.simulator import Simulator
    from genesis.engine.solvers.base_solver import Solver


OptionsT = TypeVar("OptionsT", bound=BaseCouplerOptions)


# The coupler class of each class of coupler options, as 'Coupler.__init_subclass__' records it
COUPLERS_MAP: Registry[BaseCouplerOptions, "Coupler"] = Registry()


class Coupler(BuildableMixin, BatchedMixin, ErrnoMixin, CheckpointMixin, RBC, ABC, Generic[OptionsT]):
    """The coupler handling the interactions between the solvers of a scene.

    A coupler class states the class of the options configuring it as its generic argument, such as
    ``class SAPCoupler(Coupler[SAPCouplerOptions])``. A scene given these options, or a subclass of them, as its
    `coupler_options` creates the coupler, whether Genesis or an extension declares it. It takes over part of the
    substep of a solver through 'resolve_handover'.

    A coupler implements 'build' and 'couple'. It allocates its data as it builds, the error flags it registers with
    'ErrnoMixin.register_errors' included. A coupler whose whole state lives in the arrays 'data' yields sets
    `is_checkpointable` (see 'CheckpointMixin').

    A coupler drawing part of the scene itself, such as the entities whose geometry it simulates in some environments,
    declares a scoped context class for its own class, such as
    ``class MyScopedRenderContext(ScopedRenderContext[MyCoupler])``, which it holds as `render_context`.
    """

    is_differentiable: bool = False
    """Whether the coupler supports a scene with `requires_grad` (see 'Solver.is_differentiable')."""

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        COUPLERS_MAP.record(cls, Coupler)

    @property
    def is_active(self) -> bool:
        """Whether the coupler has work to do in the scene, once it is built. True by default.

        The substeps skip 'preprocess', 'couple' and 'postprocess' otherwise.
        """
        return True

    def resolve_handover(self) -> Mapping[type["Solver"], IntEnum]:
        """Return the stage of its substep at which each solver hands over to the coupler.

        Such a solver runs its substep up to that stage, 'couple' takes over the work the stage describes, then the
        solver runs the rest of its substep. A solver declares its stages in its `stage_cls`, such as 'RIGID_STAGE' for
        the rigid solver. The solvers left out run their substep whole, which is the case of all of them by default.

        The simulator calls it as the scene builds, once every entity is added and before any solver builds.

        Returns
        -------
        handover : Mapping[type[Solver], IntEnum]
            The stage by solver class. It applies to the subclasses of that class too, unless they have their own.
        """
        return {}

    def check_entity(self, desc: "EntityDescription") -> None:
        """Raise if the coupler does not support an entity, as it is added to the scene.

        Nothing of the entity is in the scene yet, which stays usable once it is refused. The entity is judged alone,
        without the others of the scene. Does nothing by default.

        Parameters
        ----------
        desc : EntityDescription
            The description of the entity, its asset being read. Its material is `desc.spec.material`.
        """

    def __init__(self, simulator: "Simulator", options: OptionsT) -> None:
        self.sim = simulator
        self.options = options
        # The part of the render context the coupler draws, registered by the simulator once the coupler is built and
        # after every solver, so that its scoped context resets after theirs (see 'RenderContext.reset'). It reads empty
        # for a coupler whose class records no scoped context.
        self.render_context: "ScopedRenderContext | None" = None

    @gs.assert_unbuilt
    @abstractmethod
    def build(self, n_envs: int) -> None:
        """Allocate the data of the coupler, once every solver is built and the substep interval is known.

        An implementation calls it first, and sets `_is_built` once its data is valid.

        Parameters
        ----------
        n_envs : int
            The number of parallel environments, 0 for a scene without them.
        """
        super().build(n_envs)

    def destroy(self) -> None:
        """Release what the coupler holds outside its data, a coupler whose build failed or never ran included."""
        self._is_built = False

    def reset(self, envs_idx: IndexType | None = None) -> None:
        """Restart what the coupler holds outside its data in the given environments, all of them if None.

        The state of a checkpointable coupler is written back beforehand by 'set_state'. Does nothing by default.
        """

    def preprocess(self, i_substep: int) -> None:
        """Prepare the coupling of a substep, before any solver starts the substep. Does nothing by default."""

    @abstractmethod
    def couple(self, i_substep: int) -> None:
        """Apply the interactions between the solvers within a substep.

        It runs after the 'substep_pre_coupling' of every solver and before the 'substep_post_coupling' of any.
        `i_substep` is the index of the substep within the step, from which 'func_get_time' gets the time.
        """

    def postprocess(self, i_substep: int) -> None:
        """Finish the coupling of a substep, once every solver ended the substep. Does nothing by default."""
