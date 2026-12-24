import importlib
import pkgutil
import sys
import traceback
from typing import TYPE_CHECKING, ForwardRef, NamedTuple, get_args, get_origin

import torch

import genesis as gs
from genesis.options.sensors import types as _sensor_types_namespace
from genesis.options.sensors.options import SensorOptions
from genesis.typing import IndexType
from genesis.utils.misc import BatchedMixin, BuildableMixin

from .base_sensor import Sensor, SensorArray, SharedSensorContext, sensor_init_args

if TYPE_CHECKING:
    from genesis.engine.entities import Entity
    from genesis.engine.entities.rigid_entity.rigid_link import KinematicLink
    from genesis.engine.simulator import Simulator
    from genesis.engine.states import SystemCheckpoint
    from genesis.recorders.recorder_manager import RecorderManager


class SensorManager(BuildableMixin, BatchedMixin):
    """
    The sensor arrays of a scene, one per sensor type, driven like the solvers of the simulator.

    `create_sensor` resolves the sensor class of the options, constructs the array of that type on its first sensor and
    hands the array the new handle. `get_context` constructs each shared context on its first request. The manager
    updates these contexts before the arrays read them at each step.
    """

    # Maps sensor options class -> sensor class for runtime dispatch.
    SENSOR_TYPES_MAP: dict[type[SensorOptions], type["Sensor"]] = {}

    @classmethod
    def register_sensor_type(cls, options_cls: type[SensorOptions], sensor_cls: type["Sensor"]) -> None:
        cls.SENSOR_TYPES_MAP[options_cls] = sensor_cls
        _sensor_types_namespace.get_id(options_cls)

    def __init__(self, sim: "Simulator", recorder_manager: "RecorderManager"):
        self._sim = sim
        self._recorder_manager = recorder_manager
        self._step_timer = sim.step_timer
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
        sensor_cls = SensorManager._resolve_sensor_cls(type(sensor_options))
        # One array per sensor type, constructed on its first sensor: two types built on the same array class get one
        # array each, and a bulk read keeps one entry per type
        # A type registers its array only once its first sensor constructs, since an empty array cannot build.
        array = self._arrays.get(sensor_cls)
        if array is None:
            array = sensor_cls._array_cls(self._sim, self)
        with sensor_init_args(self, self.n_sensors, anchor, array, self._recorder_manager):
            sensor = sensor_cls(sensor_options)
        self._arrays[sensor_cls] = array
        array.add_sensor(sensor)
        self._sensors.append(sensor)
        if sensor.entity is not None:
            sensor.entity._sensors.append(sensor)
        return sensor

    @staticmethod
    def _resolve_sensor_cls(options_cls: type["SensorOptions"]) -> type["Sensor"]:
        """
        Resolve the sensor class of an options class.

        The registry is consulted first. On a miss, the options class must name its sensor type through its generic
        parameter, and the sibling modules of the options package are imported, which registers the sensor class.
        """
        sensor_cls = SensorManager.SENSOR_TYPES_MAP.get(options_cls)
        if sensor_cls is not None:
            return sensor_cls

        # Not registered yet: check that the options class specifies its sensor type, then try to discover it. The
        # sensor class name is extracted from the generic metadata on the options class bases.
        is_parameterized = False
        for base in options_cls.__bases__:
            meta = base.__pydantic_generic_metadata__
            if meta["origin"] is not None and issubclass(meta["origin"], SensorOptions):
                is_parameterized = bool(meta["args"]) and isinstance(meta["args"][0], str)
                break
        # Fallback: typing introspection on __orig_bases__ (for pydantic versions that flatten bases)
        if not is_parameterized:
            for base in options_cls.__orig_bases__:
                origin = get_origin(base)
                if origin is not None and issubclass(origin, SensorOptions):
                    args = get_args(base)
                    is_parameterized = bool(args) and isinstance(args[0], (str, ForwardRef))
                    break

        if not is_parameterized:
            gs.raise_exception(
                f"{options_cls.__name__} must parameterize its SensorOptions base with a sensor class, "
                f"e.g. `class {options_cls.__name__}(SensorOptions['MySensor']): ...`"
            )

        # Try to discover the sensor module from sibling modules of the options package. A sibling module lacking an
        # optional dependency is skipped, and reported if no other sibling registers the sensor class. Any other import
        # error is logged with its traceback and skipped as well, so that a broken external plugin never crashes Genesis.
        skipped_modules_error = []
        options_module = options_cls.__module__
        if "." in options_module:
            pkg_name = options_module.rsplit(".", 1)[0]
            pkg = sys.modules.get(pkg_name)
            if pkg is not None:
                pkg_path = pkg.__dict__.get("__path__")
                if pkg_path is not None:
                    for _, modname, _ in pkgutil.iter_modules(pkg_path, pkg.__name__ + "."):
                        if modname not in sys.modules:
                            try:
                                importlib.import_module(modname)
                            except ModuleNotFoundError as e:
                                skipped_modules_error.append(f"{modname}: {e}")
                                continue
                            except Exception:
                                gs.logger.warning(
                                    f"Failed to import sensor module '{modname}':\n{traceback.format_exc()}"
                                )
                                continue
                        if options_cls in SensorManager.SENSOR_TYPES_MAP:
                            return SensorManager.SENSOR_TYPES_MAP[options_cls]

        gs.raise_exception(
            f"No sensor class registered for {options_cls.__name__}. Ensure the sensor module is in the same "
            "package as the options module, or import the sensor class manually before calling add_sensor()."
            + "".join(f"\nSkipped for a missing dependency: {error}" for error in skipped_modules_error)
        )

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
        self._step_timer.add_phases(*(f"sensors/{sensor_cls.__name__}" for sensor_cls in self._arrays))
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
        for sensor_cls, array in self._arrays.items():
            self._step_timer.start_phase(f"sensors/{sensor_cls.__name__}")
            array.step()
        self._step_timer.stop_phase()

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
        for array in self._arrays.values():
            sensors_idx = None
            if entity_idx is not None:
                sensors_idx = array.entity_sensors_idx(entity_idx)
                if sensors_idx is None:
                    continue
            data = array.read(sensors_idx, envs_idx, is_ground_truth=is_ground_truth, copy=True)
            options_cls = type(array.sensors[0].options)
            type_id = _sensor_types_namespace.get_id(options_cls)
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
