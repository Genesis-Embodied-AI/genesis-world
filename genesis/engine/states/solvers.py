import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import torch

from genesis.repr_base import RBC
from genesis.utils.data import DataKind

if TYPE_CHECKING:
    from genesis.engine.scene import Scene


@dataclasses.dataclass
class SolverCheckpoint:
    """The arrays of one checkpointable system (a solver, the coupler or a sensor array).

    A checkpoint '__getstate__' reads holds every kind a step reads from one step to the next (see 'CHECKPOINT_KINDS'),
    so stepping on from it lands where the original went. A trajectory frame may hold the state alone, and writing it
    back recomputes what it leaves out. Each array stands under the name the system gives it, copied where it lives:
    on the device as a torch tensor when zero-copy views exist, as a numpy array otherwise. The static configs come
    along as provenance and are never written back.
    """

    arrays: dict[str, np.ndarray | torch.Tensor]
    configs: dict[str, object]
    kinds: frozenset[DataKind]


@dataclasses.dataclass(frozen=True)
class ChangeLogCheckpoint:
    """What a change log needs to resume from the recorded arrays.

    A reset can restore valid warm starts while leaving other derived arrays stale.
    Inputs expire independently at the end of a step.
    """

    is_modified: bool
    is_input_stale: bool
    warm_starts_fresh: bool


@dataclasses.dataclass
class SimulatorCheckpoint:
    """The step counters, arrays and change logs needed to resume a simulation.

    'systems' maps each active solver, the coupler and each sensor type to its checkpoint, keyed by class name.
    'logs' holds the flags for the active solvers. Sensor arrays restore their own state.
    """

    steps: np.ndarray | torch.Tensor
    systems: dict[str, SolverCheckpoint]
    logs: dict[str, ChangeLogCheckpoint]


class SimState(RBC):
    """
    The state a simulation stands in between two steps, which 'Scene.reset' restores.

    It holds the state of every active solver under the name of its class (see 'Solver.get_state'), and the number of
    steps the scene ran when it was taken.
    """

    def __init__(self, scene: "Scene", s_global: int, solvers: dict[str, SolverCheckpoint]) -> None:
        self._scene = scene
        self._s_global = s_global
        self._solvers = solvers

    @property
    def scene(self) -> "Scene":
        return self._scene

    @property
    def s_global(self) -> int:
        return self._s_global

    @property
    def solvers(self) -> dict[str, SolverCheckpoint]:
        """The state of every active solver, under the name of its class."""
        return self._solvers
