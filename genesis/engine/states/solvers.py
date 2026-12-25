import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import torch

from genesis.repr_base import RBC
from genesis.utils.data import DataKind

if TYPE_CHECKING:
    from genesis.engine.scene import Scene


@dataclasses.dataclass
class SystemCheckpoint:
    """The arrays of one checkpointable system (a solver, the coupler or a sensor array).

    A checkpoint '__getstate__' reads holds every kind a step reads from one step to the next (see 'CHECKPOINT_KINDS'),
    so stepping on from it lands where the original went. A trajectory frame may hold the state alone, and writing it
    back recomputes what it leaves out. Each array stands under the name the system gives it, copied where it lives: on
    the device as a torch tensor when zero-copy views exist, as a numpy array otherwise. The static configs come along
    as provenance and are never written back.
    """

    arrays: dict[str, np.ndarray | torch.Tensor]
    configs: dict[str, object]
    kinds: frozenset[DataKind]


@dataclasses.dataclass(frozen=True)
class ChangeLogCheckpoint:
    """Flags for derived arrays and inputs after applying per-environment invalidations."""

    is_modified: bool
    is_input_stale: bool


@dataclasses.dataclass
class SimulatorCheckpoint:
    """The step counters, arrays and change logs needed to resume a simulation.

    'systems' maps each active solver, the coupler and each sensor type to its checkpoint, keyed by class name. 'logs'
    holds the flags for the active solvers. Sensor arrays restore their own state.
    """

    steps: np.ndarray | torch.Tensor
    systems: dict[str, SystemCheckpoint]
    logs: dict[str, ChangeLogCheckpoint]


class SimState(RBC):
    """
    The state a simulation stands in between two steps, which 'Scene.reset' restores.

    It holds the step count and the state of each checkpointable solver, coupler and sensor array. The private
    build snapshot leaves sensor initialization to the sensors' reset routines.
    """

    def __init__(
        self,
        scene: "Scene",
        s_global: int,
        solvers: dict[str, SystemCheckpoint],
        sensors: dict[str, SystemCheckpoint] | None = None,
    ) -> None:
        self._scene = scene
        self._s_global = s_global
        self._solvers = solvers
        self._sensors = sensors

    @property
    def scene(self) -> "Scene":
        return self._scene

    @property
    def s_global(self) -> int:
        return self._s_global

    @property
    def solvers(self) -> dict[str, SystemCheckpoint]:
        """Each checkpointable solver and coupler keyed by class name."""
        return self._solvers

    @property
    def sensors(self) -> dict[str, SystemCheckpoint] | None:
        """Sensor arrays keyed by sensor type, or None to run each sensor's reset routine."""
        return self._sensors
