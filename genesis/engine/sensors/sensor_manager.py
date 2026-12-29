from typing import TYPE_CHECKING, NamedTuple

import torch

import genesis as gs
from genesis.options.sensors import types as _sensor_types_namespace
from genesis.options.sensors.options import SensorOptions
from genesis.typing import IndexType
from genesis.utils.misc import BatchedMixin, BuildableMixin
from genesis.utils.registry import Registry

from .base_sensor import Sensor, SensorArray, SharedSensorContext, sensor_init_args

if TYPE_CHECKING:
    from genesis.engine.entities import Entity
    from genesis.engine.entities.rigid_entity.rigid_link import KinematicLink
    from genesis.engine.simulator import Simulator
    from genesis.engine.states import SystemCheckpoint


class SensorManager(BuildableMixin, BatchedMixin):
    """
    The sensor arrays of a scene, one per sensor type, driven like the solvers of the simulator.

    `create_sensor` resolves the sensor class of the options, constructs the array of that type on its first sensor and
    hands the array the new handle. `get_context` constructs a shared context on its first request; the contexts are
    refreshed before the arrays at every step, so an array reads them current.
    """

    # Maps sensor options class -> sensor class for runtime dispatch.
    SENSOR_TYPES_MAP: Registry[SensorOptions, "Sensor"] = Registry()

    @classmethod
    def register_sensor_type(cls, options_cls: type[SensorOptions], sensor_cls: type["Sensor"]) -> None:
        cls.SENSOR_TYPES_MAP[options_cls] = sensor_cls
        _sensor_types_namespace.get_id(options_cls)

    def __init__(self, sim: "Simulator"):
        self._sim = sim
        self._sensors: list[Sensor] = []
        self._arrays: dict[type[Sensor], SensorArray] = {}
        # Cross-type shared contexts, keyed by class so every array asking for the same context gets the one instance
        # (see SharedSensorContext)
        self._shared_contexts: dict[type[SharedSensorContext], SharedSensorContext] = {}

    def create_sensor(self, sensor_options: "SensorOptions", anchor: "Entity | KinematicLink | None") -> "Sensor":
        # The sensor completes its options as it is constructed, so it takes a copy, leaving the options of the user
        # free to attach the same sensor to another entity. The copy is shallow: the sensor assigns whole fields, and
        # options of plugins may hold native objects that cannot be copied (the assets of a renderer).
        sensor_options = sensor_options.model_copy()
        sensor_cls = SensorManager.SENSOR_TYPES_MAP.lookup(type(sensor_options))
        if sensor_cls is None:
            options_name = type(sensor_options).__name__
            gs.raise_exception(
                f"No sensor class is registered for {options_name}. Name it as the generic argument of its options, "
                f"e.g. `class {options_name}(SensorOptions['MySensor']): ...`, or import the module declaring it."
            )
        # One array per sensor type, constructed on its first sensor: two types built on the same array class get one
        # array each, and a bulk read keeps one entry per type
        # A type registers its array only once its first sensor constructs, since an empty array cannot build.
        array = self._arrays.get(sensor_cls)
        if array is None:
            array = sensor_cls._array_cls(self._sim, self)
        with sensor_init_args(self, anchor, array):
            sensor = sensor_cls(sensor_options)
        self._arrays[sensor_cls] = array
        array.add_sensor(sensor)
        self._sensors.append(sensor)
        return sensor

    def get_context(self, context_cls: type[SharedSensorContext]) -> SharedSensorContext:
        """The shared context of the given class, constructed on its first request and shared by every array asking."""
        context = self._shared_contexts.get(context_cls)
        if context is None:
            context = context_cls(self._sim)
            self._shared_contexts[context_cls] = context
        return context

    @gs.assert_unbuilt
    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        self._sim.step_timer.add_phases(*(f"sensors/{sensor_cls.__name__}" for sensor_cls in self._arrays))
        for array in self._arrays.values():
            array.build(n_envs)
            array._is_built = True
        self._is_built = True

    def destroy(self) -> None:
        self._is_built = False
        for context in self._shared_contexts.values():
            context.destroy()
        self._shared_contexts.clear()
        for array in self._arrays.values():
            array.destroy()
        self._arrays.clear()
        self._sensors.clear()

    def reset(self, envs_idx: IndexType | None = None, *, state: dict[str, "SystemCheckpoint"] | None = None) -> None:
        if not self._arrays:
            return
        # A reset may change otherwise-static geometry, so a context rebuilds before any array reads it again
        for context in self._shared_contexts.values():
            context.reset(envs_idx)
        for sensor_cls, array in self._arrays.items():
            if state is not None and array.is_checkpointable:
                array.set_state(state[sensor_cls.__name__], envs_idx)
            else:
                array.reset(envs_idx)

    def step(self) -> None:
        # Each shared context is refreshed once per step, before the arrays read it
        for context in self._shared_contexts.values():
            context.update()
        step_timer = self._sim.step_timer
        for sensor_cls, array in self._arrays.items():
            step_timer.start_phase(f"sensors/{sensor_cls.__name__}")
            array.step()
        step_timer.stop_phase()

    def read_sensors(
        self, entity_idx: int | None = None, envs_idx: IndexType | None = None, is_ground_truth: bool = False
    ) -> "dict[int, NamedTuple | torch.Tensor]":
        """
        Read every sensor of the scene, one structured value per sensor type.

        Every returned tensor is fresh and independent of the internal sensor storage, so the caller is free to mutate
        it.

        Parameters
        ----------
        entity_idx : int | None
            - None (default): include every sensor in the scene.
            - k >= 0: include only sensors whose `entity_idx == k`.
            - -1: include only static sensors (those not attached to any entity).
        envs_idx : array-like | int | slice | None
            The environments to read, all of them when None.
        is_ground_truth : bool
            When True, return ground-truth readings instead of measured readings.

        Returns
        -------
        dict[int, NamedTuple | torch.Tensor]
            For each sensor type present (keyed by its `gs.sensors.types` id), its structured ``DataT`` aggregate with
            shape ``([B,] [history,] count, *elem_shape)`` per field (omitting ``B`` when ``n_envs == 0``). For sensors
            without history, the history dimension is omitted.
        """
        result: "dict[int, NamedTuple | torch.Tensor]" = {}
        for sensor_cls, array in self._arrays.items():
            if entity_idx is None:
                data = array.read(envs_idx=envs_idx, is_ground_truth=is_ground_truth, copy=True)
            else:
                sensors_sel = array.entity_sensors_idx(entity_idx)
                if sensors_sel is None:
                    continue
                data = array.read(sensors_sel, envs_idx, is_ground_truth=is_ground_truth, copy=True)
            # The options of a sensor may be of a subclass of those its class is registered for
            type_id = _sensor_types_namespace.get_id(sensor_cls._options_cls)
            result[type_id] = data
        return result

    @property
    def sim(self) -> "Simulator":
        """The simulator the sensors of the manager read."""
        return self._sim

    @property
    def arrays(self) -> dict[str, SensorArray]:
        """Sensor arrays keyed by the class name of the sensor type each array owns."""
        return {sensor_cls.__name__: array for sensor_cls, array in self._arrays.items()}

    @property
    def n_sensors(self) -> int:
        return len(self._sensors)

    @property
    def sensors(self) -> "gs.List[Sensor]":
        return gs.List(self._sensors)
