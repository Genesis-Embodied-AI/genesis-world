import math
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, ClassVar, Generic, NamedTuple, TypeVar, get_args, get_origin

import numpy as np
import torch

import typing_extensions

import quadrants as qd

import genesis as gs
from genesis.engine.entities.base_entity import Entity
from genesis.engine.entities.rigid_entity import KinematicEntity, RigidEntity
from genesis.engine.render_context import RenderContext, ScopedRenderContext, Shape
from genesis.engine.solvers.base_solver import CheckpointMixin
from genesis.engine.solvers.rigid.data import LinksState
from genesis.engine.state_change import ChangeLog, StateChange, TrackableMixin
from genesis.repr_base import RBC
from genesis.typing import IndexType, LaxFArrayType, NumArrayType, NumericType
from genesis.utils.data import (
    ENVS,
    ArrayItem,
    ConfigItem,
    Data,
    DataItem,
    DataKind,
    ScalarItem,
    Size,
    field,
    iter_data,
)
from genesis.utils.geom import euler_to_quat
from genesis.utils.misc import BatchedMixin, BuildableMixin, assign_indexed_tensor, indices_to_mask, qd_to_torch
from genesis.utils.ring_buffer import TensorRingBuffer

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity.rigid_link import KinematicLink
    from genesis.engine.simulator import Simulator
    from genesis.engine.solvers import RigidSolver
    from genesis.engine.solvers.kinematic_solver import KinematicSolver
    from genesis.engine.states.solvers import SolverCheckpoint
    from genesis.options.sensors.options import SensorOptions
    from genesis.recorders.base_recorder import Recorder, RecorderOptions

    from .sensor_manager import SensorManager


SENSORS = Size("sensors")
COLS = Size("cols")
TIMELINE_DEPTH = Size("timeline_depth")
RETURN_DEPTH = Size("return_depth")


class SensorsState(Data, kind=DataKind.STATE):
    """Ground-truth/intermediate caches and intermediate timeline rings of a sensor array.

    Stored in native environment-last memory order so warps stepping across environments access contiguous memory.
    """

    ground_truth_cache: qd.Tensor = field(float, shape=(COLS, ENVS))
    ground_truth_timeline: qd.Tensor = field(float, shape=(TIMELINE_DEPTH, COLS, ENVS))
    measured_timeline: qd.Tensor = field(float, shape=(TIMELINE_DEPTH, COLS, ENVS))
    intermediate_cache: qd.Tensor = field(float, shape=(COLS, ENVS))


class SensorsReturnState(Data, kind=DataKind.STATE):
    """Return-space timeline rings and delayed return cache of a float sensor array."""

    ground_truth_return_timeline: qd.Tensor = field(float, shape=(RETURN_DEPTH, COLS, ENVS))
    measured_return_timeline: qd.Tensor = field(float, shape=(RETURN_DEPTH, COLS, ENVS))
    return_cache: qd.Tensor = field(float, shape=(COLS, ENVS))


class SensorsBoolReturnState(Data, kind=DataKind.STATE):
    """Boolean return-space timeline rings and delayed return cache of a sensor array."""

    ground_truth_return_timeline: qd.Tensor = field(bool, shape=(RETURN_DEPTH, COLS, ENVS))
    measured_return_timeline: qd.Tensor = field(bool, shape=(RETURN_DEPTH, COLS, ENVS))
    return_cache: qd.Tensor = field(bool, shape=(COLS, ENVS))


class SensorsDelayInfo(Data, kind=DataKind.CONSTANT):
    """Per-column sensor index and constant integer read delay for fused Quadrants delay sampling."""

    cols_sensor_idx: qd.Tensor = field(int, shape=(COLS,))
    delays_cols: qd.Tensor = field(int, shape=(COLS,))


class SensorsJitterInfo(Data, kind=DataKind.INFO):
    """Per-sensor per-environment read jitter (in steps) and per-step scratch shift."""

    jitter_ts: qd.Tensor = field(float, shape=(SENSORS, ENVS))
    cur_shift: qd.Tensor = field(int, shape=(SENSORS, ENVS), kind=DataKind.SCRATCH)


class SensorsImperfectionsInfo(Data, kind=DataKind.INFO):
    """Per-column per-environment hardware imperfection parameters."""

    resolution: qd.Tensor = field(float, shape=(COLS, ENVS))
    bias: qd.Tensor = field(float, shape=(COLS, ENVS))
    random_walk: qd.Tensor = field(float, shape=(COLS, ENVS))
    noise: qd.Tensor = field(float, shape=(COLS, ENVS))


class SensorsImperfectionsState(Data, kind=DataKind.STATE):
    """Per-column per-environment accumulated random-walk offset."""

    cur_random_walk: qd.Tensor = field(float, shape=(COLS, ENVS))


class SensorsCacheInfo(Data, kind=DataKind.CONSTANT):
    """Per-sensor starting column in the flat cache of a sensor array."""

    cache_start: qd.Tensor = field(int, shape=(SENSORS,))


class SensorsLinksInfo(Data, kind=DataKind.INFO):
    """Link attachment indices and per-environment local pose offsets of a link-attached sensor array."""

    links_idx: qd.Tensor = field(int, shape=(SENSORS,), kind=DataKind.CONSTANT)
    offsets_pos: qd.Tensor = field((float, 3), shape=(SENSORS, ENVS))
    offsets_quat: qd.Tensor = field((float, 4), shape=(SENSORS, ENVS))


@qd.kernel(fastcache=True)
def _kernel_copy_raw_to_timelines(i_slot: int, sensors_state: SensorsState):
    """Copy raw ground_truth_cache into slot ``i_slot`` of both intermediate timeline rings."""
    n_cols = sensors_state.ground_truth_cache.shape[0]
    B = sensors_state.ground_truth_cache.shape[1]
    for i_c, i_b in qd.ndrange(n_cols, B):
        val = sensors_state.ground_truth_cache[i_c, i_b]
        sensors_state.ground_truth_timeline[i_slot, i_c, i_b] = val
        sensors_state.measured_timeline[i_slot, i_c, i_b] = val


@qd.kernel(fastcache=True)
def _kernel_finalize_step(
    i_slot: int,
    sensors_state: SensorsState,
    imp_state: SensorsImperfectionsState,
    imp_info: SensorsImperfectionsInfo,
    eps: float,
    has_random_walk: qd.template(),
    has_noise: qd.template(),
    has_bias: qd.template(),
    has_resolution: qd.template(),
):
    """Copy slot ``i_slot`` of both timelines into caches and apply hardware imperfections in one coalesced pass."""
    n_cols = sensors_state.ground_truth_cache.shape[0]
    B = sensors_state.ground_truth_cache.shape[1]
    for i_c, i_b in qd.ndrange(n_cols, B):
        sensors_state.ground_truth_cache[i_c, i_b] = sensors_state.ground_truth_timeline[i_slot, i_c, i_b]
        val = sensors_state.measured_timeline[i_slot, i_c, i_b]
        if qd.static(has_random_walk):
            rw = imp_state.cur_random_walk[i_c, i_b] + qd.randn(gs.qd_float) * imp_info.random_walk[i_c, i_b]
            imp_state.cur_random_walk[i_c, i_b] = rw
            val = val + rw
        if qd.static(has_noise):
            val = val + qd.randn(gs.qd_float) * imp_info.noise[i_c, i_b]
        if qd.static(has_bias):
            val = val + imp_info.bias[i_c, i_b]
        if qd.static(has_resolution):
            res = imp_info.resolution[i_c, i_b]
            if res > eps:
                val = qd.round(val / res) * res
        sensors_state.intermediate_cache[i_c, i_b] = val


@qd.func
def func_draw_jitter_shift(i_s: int, i_b: int, jitter_info: SensorsJitterInfo):
    """Draw one integer ring-slot jitter shift per (sensor, env) via probabilistic rounding."""
    # One draw per (sensor, env) shared across all columns of the sensor; probabilistic rounding onto integer
    # ring slots preserves the expected continuous-time jitter shift without interpolating across slots.
    jitter_info.cur_shift[i_s, i_b] = gs.qd_int(
        qd.random(gs.qd_float) * jitter_info.jitter_ts[i_s, i_b] + qd.random(gs.qd_float)
    )


@qd.func
def func_push_return_and_delay_col(
    i_ret_slot: int,
    i_c: int,
    i_b: int,
    gt_val,
    meas_val,
    return_state: qd.template(),
    jitter_info: SensorsJitterInfo,
    delay_info: SensorsDelayInfo,
    has_delay: qd.template(),
    has_jitter: qd.template(),
):
    """Write ``gt_val`` and ``meas_val`` to slot ``i_ret_slot`` of the return rings and sample the delayed output."""
    return_depth = return_state.measured_return_timeline.shape[0]
    return_state.ground_truth_return_timeline[i_ret_slot, i_c, i_b] = gt_val
    return_state.measured_return_timeline[i_ret_slot, i_c, i_b] = meas_val
    if qd.static(has_delay or has_jitter):
        delay_steps = delay_info.delays_cols[i_c]
        if qd.static(has_jitter):
            i_s = delay_info.cols_sensor_idx[i_c]
            delay_steps = delay_steps + jitter_info.cur_shift[i_s, i_b]
        i_read_slot = (i_ret_slot - delay_steps + return_depth) % return_depth
        return_state.return_cache[i_c, i_b] = return_state.measured_return_timeline[i_read_slot, i_c, i_b]
    else:
        return_state.return_cache[i_c, i_b] = meas_val


@qd.kernel(fastcache=True)
def _kernel_push_return_and_delay(
    i_ret_slot: int,
    sensors_state: SensorsState,
    return_state: SensorsReturnState,
    jitter_info: SensorsJitterInfo,
    delay_info: SensorsDelayInfo,
    has_delay: qd.template(),
    has_jitter: qd.template(),
):
    """Push GT/measured caches into slot ``i_ret_slot`` of the return rings and sample delayed outputs in one launch."""
    n_cols = sensors_state.ground_truth_cache.shape[0]
    B = sensors_state.ground_truth_cache.shape[1]
    n_sensors = jitter_info.jitter_ts.shape[0]

    if qd.static(has_jitter):
        for i_s, i_b in qd.ndrange(n_sensors, B):
            func_draw_jitter_shift(i_s, i_b, jitter_info)

    for i_c, i_b in qd.ndrange(n_cols, B):
        gt_val = sensors_state.ground_truth_cache[i_c, i_b]
        meas_val = sensors_state.intermediate_cache[i_c, i_b]
        func_push_return_and_delay_col(
            i_ret_slot,
            i_c,
            i_b,
            gt_val,
            meas_val,
            return_state,
            jitter_info,
            delay_info,
            has_delay=has_delay,
            has_jitter=has_jitter,
        )


def _to_tuple(*values: NumArrayType, length_per_value: int = 3) -> tuple[NumericType, ...]:
    """Concatenate the input values into one flat tuple, each scalar repeated ``length_per_value`` times."""
    full_tuple = ()
    for value in values:
        if isinstance(value, NumericType):
            value = (value,) * length_per_value
        elif isinstance(value, torch.Tensor):
            value = value.reshape((-1,))
        full_tuple += tuple(value)
    return full_tuple


class _SensorInitArgs(NamedTuple):
    manager: "SensorManager"
    anchor: "Entity | KinematicLink | None"
    array: "SensorArray"


_SENSOR_INIT_ARGS: ContextVar[_SensorInitArgs | None] = ContextVar("sensor_init_args", default=None)


@contextmanager
def sensor_init_args(
    manager: "SensorManager",
    anchor: "Entity | KinematicLink | None",
    array: "SensorArray",
) -> Iterator[None]:
    """Provide the constructor of the sensor created within the block with the arguments its manager owns.

    The constructor of a sensor takes its options alone, and the base constructor reads the rest from the block.

    Parameters
    ----------
    manager : SensorManager
        The manager the sensor belongs to.
    anchor : Entity | KinematicLink | None
        The entity the sensor is attached to, or the link of an entity, None for a static sensor.
    array : SensorArray
        The array owning the tensors of every sensor of the class.
    """
    token = _SENSOR_INIT_ARGS.set(_SensorInitArgs(manager, anchor, array))
    try:
        yield
    finally:
        _SENSOR_INIT_ARGS.reset(token)


class SharedSensorContext(ABC):
    """
    A resource shared by several sensor arrays, such as the raycast bounding volume hierarchies (BVHs) that a raycaster
    and a tactile array both cast against.

    An array fetches the context it reads with `SensorManager.get_context` in its `build`, and every array asking for
    the same class gets the one instance SensorManager owns. An array aggregates the state of every sensor of one type,
    and one kernel runs over them. A context is a single resource that several types read. The results of an array are
    identical whether or not the resource is shared, and SensorManager keeps them consistent.

    SensorManager constructs the context with the sim when the first array requesting it calls `get_context`. The
    context stays an empty shell until a consumer activates it:

    - ``activate``: a consuming array calls it from its own ``build``, when the scene geometry is available. The first
      call constructs the resource, and later calls have no effect.
    - ``update``: the manager calls it once per step before the arrays step. An inactive context skips it.
    - ``reset`` and ``destroy``: the manager calls them on ``scene.reset()`` and at teardown.

    Reading the resource of an inactive context raises. Subclasses implement every lifecycle method and guard
    ``update``, ``reset`` and ``destroy`` on ``is_active``.
    """

    def __init__(self, sim: "Simulator"):
        self._sim = sim
        self._active = False

    @property
    def is_active(self) -> bool:
        return self._active

    @abstractmethod
    def activate(self) -> None:
        """
        Mark the context active and construct the resource.

        A consuming array calls it from its ``build``, when the scene geometry is available. Later calls have no effect.
        """

    @abstractmethod
    def update(self) -> None:
        """
        Refresh the resource for the current step.

        SensorManager calls it once per step, before the arrays step. An inactive context skips the refresh.
        """

    @abstractmethod
    def reset(self, envs_idx: IndexType | None) -> None:
        """
        Reset the resource.

        SensorManager calls it on ``scene.reset()``. An inactive context skips the reset.
        """

    @abstractmethod
    def destroy(self) -> None:
        """Release the resources the context holds when the scene is torn down."""


OptionsT = TypeVar("OptionsT", bound="SensorOptions")
ArrayT = TypeVar("ArrayT", bound="SensorArray")
DataT = typing_extensions.TypeVar("DataT", default=tuple, covariant=True)


class Sensor(TrackableMixin, BuildableMixin, RBC, Generic[OptionsT, ArrayT]):
    """
    Handle of one sensor: its options, its index among the sensors of its type, and the array of that type.

    Every sensor of a type belongs to one `SensorArray`, which owns every tensor and runs every kernel over all of them
    at once. The handle only names one of them: `read` and every setter delegate to the array with the index. Users
    obtain handles from `scene.add_sensor(options)`, `entity.add_sensor(options)` or `link.add_sensor(options)`.

    A concrete sensor class declares its options and its array as the generic parameters::

        class MySensor(Sensor[MyOptions, MySensorArray]): ...
    """

    _options_cls: ClassVar[type]
    _array_cls: ClassVar[type]
    # The kinds of entity the sensor attaches to, None standing for no entity, which makes the sensor static
    _anchor_entity_cls: ClassVar[frozenset[type[Entity] | None]] = frozenset({None, Entity})

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for base in cls.__orig_bases__:
            origin = get_origin(base)
            if origin is not None and issubclass(origin, Sensor):
                args = get_args(base)
                if len(args) >= 1 and not isinstance(args[0], TypeVar):
                    cls._options_cls = args[0]
                if len(args) >= 2 and not isinstance(args[1], TypeVar):
                    cls._array_cls = args[1]
                break
        # A class naming its own options is a concrete sensor type: it registers itself and needs its array
        if "_options_cls" in cls.__dict__:
            if "_array_cls" not in cls.__dict__:
                raise TypeError(f"{cls.__name__} must specify Sensor[OptionsT, ArrayT].")
            from .sensor_manager import SensorManager

            SensorManager.SENSOR_TYPES_MAP[cls._options_cls] = cls

    def __init__(self, options: OptionsT):
        init_args = _SENSOR_INIT_ARGS.get()
        if init_args is None:
            gs.raise_exception(f"'{type(self).__name__}' is created by 'add_sensor' of a scene, an entity or a link.")
        self._options: OptionsT = options
        self._manager: "SensorManager" = init_args.manager
        self._array: ArrayT = init_args.array
        anchor = init_args.anchor
        entity = anchor if anchor is None or isinstance(anchor, Entity) else anchor.entity
        if not any(entity is None if cls is None else isinstance(entity, cls) for cls in self._anchor_entity_cls):
            if entity is None:
                gs.raise_exception(
                    f"{type(self).__name__} is attached to an entity. Add it with 'entity.add_sensor(...)'."
                )
            entity_cls_names = " or ".join(sorted(cls.__name__ for cls in self._anchor_entity_cls if cls is not None))
            gs.raise_exception(
                f"{type(self).__name__} attaches to a {entity_cls_names}, and entity '{entity.name}' is a "
                f"{type(entity).__name__}."
            )
        # The index of the entity the sensor is attached to, -1 for a static sensor. The entity itself is looked up as
        # it is used, so that the sensor does not keep it alive (see 'entity').
        self._entity_idx: int = -1 if entity is None else entity.idx
        # Index among the sensors of the type, fixed at build once the array has ordered them
        self._idx: int = -1
        # The part of the render context the sensor draws, its markers when 'draw_debug' asks for them, set as it builds
        self.render_context: ScopedRenderContext | None = None

    @property
    def options(self) -> OptionsT:
        """The options this sensor was added with."""
        return self._options

    @property
    def idx(self) -> int:
        """Index of the sensor among the sensors of its type, fixed at build."""
        return self._idx

    @property
    def entity_idx(self) -> int:
        """The index of the entity the sensor is attached to among the entities of the scene, -1 for a static sensor."""
        return self._entity_idx

    @property
    def entity(self) -> "Entity | None":
        """The entity the sensor is attached to, None for a static sensor."""
        return None if self._entity_idx < 0 else self._manager.sim.entities[self._entity_idx]

    def destroy(self) -> None:
        self._is_built = False

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        """Return the markers showing the readings of the sensor, written in the environments ``envs_idx``."""
        return self._array._update_markers(self._idx, markers, envs_idx)

    @gs.assert_built
    def read(self, envs_idx: IndexType | None = None) -> "NamedTuple | torch.Tensor":
        """
        Read the latest measured data of this sensor, as of the last `scene.step()`.

        Parameters
        ----------
        envs_idx : array_like, optional
            The indices of the environments to read. If None, read all environments.

        Returns
        -------
        data
            The measured sensor data, formatted per the return type of the array.
        """
        return self._array.read(self._idx, envs_idx)

    @gs.assert_built
    def read_ground_truth(self, envs_idx: IndexType | None = None) -> "NamedTuple | torch.Tensor":
        """
        Read the latest ground-truth data of this sensor, as of the last `scene.step()`.

        Parameters
        ----------
        envs_idx : array_like, optional
            The indices of the environments to read. If None, read all environments.

        Returns
        -------
        data
            The ground-truth sensor data, formatted per the return type of the array.
        """
        return self._array.read(self._idx, envs_idx, is_ground_truth=True)

    @gs.assert_unbuilt
    def start_recording(self, rec_options: "RecorderOptions") -> "Recorder":
        """
        Record the measured data of this sensor at every step, as the recorder options describe.

        Parameters
        ----------
        rec_options : RecorderOptions
            The options of the recorder to attach.

        Returns
        -------
        recorder : Recorder
            The recorder attached to this sensor.
        """
        return self._manager.sim.scene.add_recorder(self.read, rec_options)


class SensorScopedRenderContext(ScopedRenderContext[Sensor]):
    """The markers of the readings of a sensor drawing them (see 'Sensor._update_markers')."""

    def __init__(self, sensor: Sensor, context: RenderContext) -> None:
        super().__init__(sensor, context)
        # The markers the sensor returned last (see 'Sensor._update_markers')
        self._markers: tuple[Shape, ...] = ()

    def update_markers(self, envs_idx: torch.Tensor) -> tuple[Shape, ...]:
        envs_idx = envs_idx if self.owner._manager.n_envs > 0 else None
        self._markers = self.owner._update_markers(self._markers, envs_idx)
        # A marker draws what the sensor measured, so a fork without any item is returned while a change it follows
        # occurred since the latest measurement, which the solvers commit at each substep and the sensor once measured.
        return tuple(
            marker.fork(is_active=torch.zeros_like(marker.is_active))
            if any(trackable.changelog.is_modified(*changes) for trackable, changes in marker.invalidated_by.items())
            else marker
            for marker in self._markers
        )


class SensorArray(CheckpointMixin, TrackableMixin, BuildableMixin, BatchedMixin, RBC, Generic[OptionsT, DataT]):
    """
    Array of every sensor of one type in the scene: it owns their tensors and simulates all of them at once.

    It relates to its sensors as a solver to its entities. SensorManager constructs it with the sim when the first
    sensor of the type is added, hands it every sensor handle through `add_sensor`, then drives it like a solver:
    `build` lays out the caches and computes every table from all the sensors at once, `step` computes one step of data
    for all of them, `reset` and `destroy` follow the scene. Handles read and write their sensor's slice of the tensors
    through the array, with their index.

    An array reading a resource shared with other types fetches it with `SensorManager.get_context` in its `build` (see
    SharedSensorContext); SensorManager constructs the context on the first request and refreshes it before the arrays
    step.

    Data read or written by Quadrants kernels lives in declarative `Data` structs (`sensors_state`, `sensors_cache_info`,
    `links_info`) with zero-copy torch views bound once in `build`. Data touched by torch alone stays as torch tensors.
    `data` yields both for scene checkpoints and `.gstraj` trajectories (see `CheckpointMixin`).

    Every attribute is created in `build`. The constructor holds only what `destroy` releases after an aborted build.
    """

    is_checkpointable: bool = True

    # Whether the sensors of this type go through the per-step ring pipeline (caches, delay sampling, transform
    # recurrence, history snapshots). A type computing its data on read (cameras) opts out: it owns its storage,
    # overrides `read` and `read_all`, and refuses the options the pipeline implements.
    has_ring_pipeline: ClassVar[bool] = True

    # The return type of the sensors of this type, taken from the generic parameter; a bare tuple by default
    _return_data_cls: ClassVar[type] = tuple

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for base in cls.__orig_bases__:
            origin = get_origin(base)
            if origin is not None and issubclass(origin, SensorArray):
                args = get_args(base)
                if len(args) >= 2 and not isinstance(args[1], TypeVar):
                    cls._return_data_cls = args[1]
                break
        # Strict contract: overriding `_post_process` requires overriding `_get_intermediate_dtype` so the intermediate
        # and return spaces stay structurally distinct even when their dtypes happen to coincide.
        if "_post_process" in cls.__dict__ and "_get_intermediate_dtype" not in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} overrides `_post_process` without `_get_intermediate_dtype`; declare the "
                "intermediate dtype explicitly (a no-op override returning `_get_cache_dtype()` is acceptable when "
                "they coincide)."
            )

    def __init__(self, sim: "Simulator", manager: "SensorManager"):
        self._sim = sim
        self._manager = manager
        self._sensors: list[Sensor] = []

    # =============================== registration ===============================

    def add_sensor(self, sensor: Sensor) -> None:
        """Register a sensor handle before the build."""
        options = sensor.options
        # The ring pipeline is what implements delay, jitter and history, so a type opting out refuses them rather than
        # silently ignoring them
        if not self.has_ring_pipeline:
            for name, value in (
                ("delay", options.delay),
                ("jitter", options.jitter),
                ("history_length", options.history_length),
            ):
                if value > 0:
                    gs.raise_exception(f"{type(sensor).__name__} does not support `{name}`; got {name}={value}.")
        self._sensors.append(sensor)

    @property
    def sensors(self) -> list[Sensor]:
        return self._sensors

    @property
    def n_sensors(self) -> int:
        return len(self._sensors)

    # =============================== methods to implement ===============================

    def _get_return_format(self, sensor: Sensor) -> tuple[int | tuple[int, ...], ...]:
        """
        Return the shape of each tensor ``sensor`` reads.

        The sensor and its options are free to shape the return (the pattern of a raycaster, the resolution of a camera,
        the probe positions of a proximity sensor, the DOFs of a joint torque sensor). A single tensor is described by
        one tuple such as ``(N,)``, several tensors by a tuple of tuples such as ``((3,), (3,), (3,))`` for the
        ``NamedTuple(lin_acc, ang_vel, mag)`` of the IMU.
        """
        raise NotImplementedError(f"{type(self).__name__} has not implemented `_get_return_format()`.")

    def _get_cache_dtype(self) -> torch.dtype:
        """Return the dtype of the tensors the sensors read, one dtype for the whole type."""
        raise NotImplementedError(f"{type(self).__name__} has not implemented `_get_cache_dtype()`.")

    def _get_intermediate_dtype(self) -> torch.dtype:
        """
        Return the dtype of the pipeline-internal cache, which defaults to the return dtype.

        An array whose ``_post_process`` changes the dtype overrides it too, as ContactSensor does with a float
        intermediate and a bool return.
        """
        return self._get_cache_dtype()

    def _update_cache(self) -> None:
        """
        Compute one step of sensor data into the caches, up to the per-step working buffer.

        The hook writes four buffers of shape ``(B, cols)``:

        - ``_ground_truth_cache``, the ground truth (GT) after the transform.
        - slot 0 of ``_ground_truth_timeline``, the GT write slot of the step.
        - slot 0 of ``_measured_timeline``, the measured write slot of the step, after the physics imperfections and the
          transform and before the hardware imperfections.
        - ``_intermediate_cache``, the measured value after the hardware imperfections and before ``_post_process`` and
          the delay sampling.

        `step` runs ``_post_process``, the return-space rings and the delay sampling after this hook returns.
        """
        raise NotImplementedError(f"{type(self).__name__} has not implemented `_update_cache()`.")

    def _apply_delay(self, return_ring: TensorRingBuffer, return_cache: torch.Tensor) -> None:
        """
        Sample stale slots of the measured return-space ring into the user-visible measured return cache.

        The default is a per-sensor zero-order hold (ZOH) at ``delay + jitter`` steps back, which holds for every return
        dtype (bool, int, uint8, quantized float). An override may sample a float return space more smoothly, for
        instance by a linear interpolation between adjacent slots.

        ``return_ring`` is the measured return-space ring: slot 0 holds the value of the current step and slot ``k`` the
        value ``k`` steps back. ``return_cache`` is the measured return cache to populate, of the same shape and dtype
        as the ring.
        """
        if not self.has_any_delay and not self.has_any_jitter:
            # Fast path: no per-sensor delay loop, just copy the most recent slot type-wide.
            return_cache.copy_(return_ring.at(0, copy=False))
            return

        if self.has_any_jitter:
            # Uniform jitter in [0, jitter_ts) per env per sensor, one draw shared by the columns of a sensor. Combined
            # with the `jitter <= delay` and `jitter < dt` option constraints, the effective per-step shift cannot wrap
            # the ring. Probabilistic rounding of the continuous-time delay onto integer ring slots: with `jitter < dt`
            # (one slot), the realized jitter sample `j` is in `[0, 1)`; adding `uniform[0, 1)` then flooring picks the
            # next slot (`D + 1`) with probability `j`, preserving the expected jitter shift while staying dtype-safe
            # (no interpolation between adjacent slots).
            cur_jitter_ts = torch.rand_like(self.jitter_ts).mul_(self.jitter_ts)
            cur_delays_ts = self.delays_ts + cur_jitter_ts + torch.rand_like(cur_jitter_ts)
            # The gather of the ring takes an int64 index
            delays_cols = cur_delays_ts.to(dtype=torch.int64)[:, self._cols_sensor_idx]
        else:
            delays_cols = self._delays_cols
        return_cache.copy_(return_ring.at(delays_cols, per_row=True))

    def _post_process(self, tensor: torch.Tensor, timeline: TensorRingBuffer, *, is_measured: bool) -> torch.Tensor:
        """
        Project from intermediate space to return space. Called once per branch per step.

        ``tensor`` is the per-type intermediate cache ``(B, total_cache_size)`` (after physics, transform and hardware
        imperfections for measured, after transform for GT). Return the projected tensor in return dtype; `step` writes
        it into slot 0 of the return-space ring, which `_apply_delay` then samples.

        ``timeline`` is that return-space ring, rotated AFTER this call returns, so ``timeline.at(0)`` holds the
        previous step's output, ``timeline.at(1)`` the step before that, and so on. ``is_measured`` names the branch.
        """
        return tensor

    def _update_markers(self, i_s: int, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        """Return the markers showing the readings of sensor ``i_s``, written in the environments ``envs_idx``."""
        raise NotImplementedError(f"{type(self).__name__} draws no marker.")

    # =============================== lifecycle ===============================

    @gs.assert_unbuilt
    def build(self, n_envs: int) -> None:
        """
        Order the sensors by entity, lay out the flat cache and allocate the rings and delay tables for the type.

        Subclasses call `super().build(n_envs)` first, then compute their own tables from `self._sensors` at once.
        """
        super().build(n_envs)
        if not gs.use_zerocopy.is_supported:
            gs.raise_exception(
                "Sensors require zero-copy views between Quadrants and PyTorch, which this backend or "
                "GS_ENABLE_ZEROCOPY=0 disables."
            )
        self._dt = self._sim.dt
        self.changelog = ChangeLog(self.n_envs_)

        # Sort by entity index so sensors attached to one entity occupy one contiguous slice of the flat cache. Static
        # sensors take -1 and group together. Python's sort is stable, keeping registration order within each entity.
        self._sensors.sort(key=lambda sensor: sensor.entity_idx)
        for i_s, sensor in enumerate(self._sensors):
            sensor._idx = i_s
            sensor._is_built = True
            sensor.changelog = ChangeLog(self.n_envs_)
            sensor.render_context = self._sim.render_context.register(sensor, is_empty=not sensor.options.draw_debug)

        # Compute each sensor's cache layout from its return format and history length
        self._sensors_cache_offset: list[int] = []
        self.cache_sizes: list[int] = []
        self._sensors_cache_slices: list[list[slice]] = []
        self._sensors_read_slices: list[list[slice]] = []
        self._sensors_return_shapes: list[tuple[tuple[int, ...], ...]] = []
        self.history_lengths: list[int] = []
        # Entity index -> contiguous column slice of this type's cache, -1 for static sensors
        entity_spans: dict[int, list[int]] = {}
        total_cache_size = 0
        for sensor in self._sensors:
            return_format = self._get_return_format(sensor)
            assert len(return_format) > 0
            intrinsic_shapes: tuple[tuple[int, ...], ...] = (
                (return_format,) if isinstance(return_format[0], int) else return_format
            )
            history_length = sensor.options.history_length
            cache_slices: list[slice] = []
            read_slices: list[slice] = []
            cache_size = 0
            read_offset = 0
            for shape in intrinsic_shapes:
                data_size = math.prod(shape)
                cache_slices.append(slice(cache_size, cache_size + data_size))
                cache_size += data_size
                span = data_size * history_length if history_length > 0 else data_size
                read_slices.append(slice(read_offset, read_offset + span))
                read_offset += span
            return_shapes = (
                tuple((history_length, *shape) for shape in intrinsic_shapes)
                if history_length > 0
                else intrinsic_shapes
            )
            self._sensors_cache_offset.append(total_cache_size)
            self.cache_sizes.append(cache_size)
            self._sensors_cache_slices.append(cache_slices)
            self._sensors_read_slices.append(read_slices)
            self._sensors_return_shapes.append(return_shapes)
            self.history_lengths.append(history_length)

            entity_idx = sensor.entity_idx
            if entity_idx in entity_spans:
                entity_spans[entity_idx][1] = total_cache_size + cache_size
            else:
                entity_spans[entity_idx] = [total_cache_size, total_cache_size + cache_size]
            total_cache_size += cache_size

        self._entity_slices: dict[int, slice] = {
            entity_idx: slice(start, stop) for entity_idx, (start, stop) in entity_spans.items()
        }
        self.n_cols = total_cache_size
        self.sensors_cache_info = SensorsCacheInfo(sizes={"sensors": self.n_sensors})
        self.sensors_cache_info.cache_start.from_numpy(np.array(self._sensors_cache_offset, dtype=gs.np_int))
        self.sensors_state: SensorsState | None = None

        if not self.has_ring_pipeline:
            return

        # Delay and jitter tables, one column per sensor, replicated over every environment
        delays_ts: list[int] = []
        jitter_ts: list[float] = []
        delay_depth = 1
        for sensor in self._sensors:
            options = sensor.options
            if options.jitter >= self._dt + gs.EPS:
                gs.raise_exception(
                    f"Sensor jitter must not exceed the simulation step dt={self._dt}; got jitter={options.jitter}."
                )
            delay_ts = round(options.delay / self._dt)
            if not np.isclose(options.delay / self._dt, delay_ts, atol=gs.EPS):
                gs.logger.warning(
                    f"{type(sensor).__name__}: Read delay should be a multiple of the simulation time step. Got "
                    f"{options.delay} and {self._dt}. Actual read delay will be {delay_ts * self._dt}."
                )
            delays_ts.append(delay_ts)
            jitter_ts.append(options.jitter / self._dt)
            # A delay reserves one slot past `delay_ts` for the jitter shift, which `set_jitter` can raise at any time;
            # without that slot, `at()` wraps modulo the depth and returns the newest frame as the oldest
            delay_depth = max(delay_depth, delay_ts + (2 if options.delay > 0.0 else 1))

        n_envs_ = self.n_envs_
        self.delays_ts = torch.stack([torch.as_tensor(delays_ts, dtype=gs.tc_int, device=gs.device)] * n_envs_)
        self.sensors_jitter_info = SensorsJitterInfo(
            sizes={"sensors": self.n_sensors, "envs": n_envs_},
            unused={SensorsJitterInfo.cur_shift: delay_depth <= 1},
        )
        self.jitter_ts = qd_to_torch(self.sensors_jitter_info.jitter_ts, transpose=True, copy=False)
        self.jitter_ts[:] = torch.as_tensor(jitter_ts, dtype=gs.tc_float, device=gs.device)
        self.has_any_delay = any(delay > 0 for delay in delays_ts)
        self.has_any_jitter = any(jitter > gs.EPS for jitter in jitter_ts)

        # Intermediate caches and paired timeline rings, in intermediate dtype
        intermediate_dtype = self._get_intermediate_dtype()
        return_dtype = self._get_cache_dtype()
        cache_shape = (n_envs_, total_cache_size)
        max_history = max(self.history_lengths, default=0)
        timeline_depth = max(2, max_history)
        if intermediate_dtype == gs.tc_float:
            self.sensors_state = SensorsState(
                sizes={"cols": total_cache_size, "timeline_depth": timeline_depth, "envs": n_envs_},
            )
            self._ground_truth_cache = qd_to_torch(self.sensors_state.ground_truth_cache, transpose=True, copy=False)
            self._intermediate_cache = qd_to_torch(self.sensors_state.intermediate_cache, transpose=True, copy=False)
            gt_timeline_buf = qd_to_torch(
                self.sensors_state.ground_truth_timeline, transpose=True, copy=False
            ).transpose(0, 1)
            measured_timeline_buf = qd_to_torch(
                self.sensors_state.measured_timeline, transpose=True, copy=False
            ).transpose(0, 1)
        else:
            self._ground_truth_cache = torch.zeros(cache_shape, dtype=intermediate_dtype, device=gs.device)
            self._intermediate_cache = torch.zeros(cache_shape, dtype=intermediate_dtype, device=gs.device)
            gt_timeline_buf = torch.zeros((timeline_depth, *cache_shape), dtype=intermediate_dtype, device=gs.device)
            measured_timeline_buf = torch.zeros(
                (timeline_depth, *cache_shape), dtype=intermediate_dtype, device=gs.device
            )
        self._measured_timeline = TensorRingBuffer(measured_timeline_buf)
        self._ground_truth_timeline = TensorRingBuffer(gt_timeline_buf, idx=self._measured_timeline.idx)

        # Return-space caches and rings: allocated when delay, history or an overridden `_post_process` needs them;
        # otherwise the return caches alias the intermediate ones directly with no extra buffer or copy.
        is_post_process_overridden = type(self)._post_process is not SensorArray._post_process
        self.sensors_return_state: SensorsReturnState | SensorsBoolReturnState | None = None
        self.sensors_delay_info: SensorsDelayInfo | None = None
        if delay_depth > 1 or max_history > 0 or is_post_process_overridden:
            return_depth = max(delay_depth, max_history, 2 if is_post_process_overridden else 1)
            if return_dtype in (gs.tc_float, gs.tc_bool):
                return_state_cls = SensorsReturnState if return_dtype == gs.tc_float else SensorsBoolReturnState
                self.sensors_return_state = return_state_cls(
                    sizes={"cols": total_cache_size, "return_depth": return_depth, "envs": n_envs_},
                )
                gt_return_buf = qd_to_torch(
                    self.sensors_return_state.ground_truth_return_timeline, transpose=True, copy=False
                ).transpose(0, 1)
                measured_return_buf = qd_to_torch(
                    self.sensors_return_state.measured_return_timeline, transpose=True, copy=False
                ).transpose(0, 1)
                self._return_cache = qd_to_torch(self.sensors_return_state.return_cache, transpose=True, copy=False)
            else:
                gt_return_buf = torch.zeros((return_depth, *cache_shape), dtype=return_dtype, device=gs.device)
                measured_return_buf = torch.zeros((return_depth, *cache_shape), dtype=return_dtype, device=gs.device)
                self._return_cache = torch.zeros(cache_shape, dtype=return_dtype, device=gs.device)
            self._ground_truth_return_timeline: TensorRingBuffer | None = TensorRingBuffer(gt_return_buf)
            self._measured_return_timeline: TensorRingBuffer | None = TensorRingBuffer(
                measured_return_buf, idx=self._ground_truth_return_timeline.idx
            )
        else:
            self._ground_truth_return_timeline = None
            self._measured_return_timeline = None
            self._return_cache = self._intermediate_cache
        self._history_idx = torch.arange(max_history, device=gs.device, dtype=torch.int32)
        # The sensor of each column of the flat cache, and the read delay of each column per environment, so delay
        # sampling gathers every sensor in one pass (allocated only when at least one sensor declares a delay).
        if delay_depth > 1:
            cols_sensor_idx_np = np.repeat(np.arange(self.n_sensors, dtype=gs.np_int), self.cache_sizes)
            delays_cols_list = [delay_ts for delay_ts, size in zip(delays_ts, self.cache_sizes) for _ in range(size)]
            self._cols_sensor_idx: torch.Tensor | None = torch.as_tensor(
                cols_sensor_idx_np, dtype=torch.int64, device=gs.device
            )
            self._delays_cols: torch.Tensor | None = torch.stack(
                [torch.as_tensor(delays_cols_list, dtype=torch.int64, device=gs.device)] * n_envs_
            )
            if self.sensors_return_state is not None:
                self.sensors_delay_info = SensorsDelayInfo(sizes={"cols": total_cache_size})
                self.sensors_delay_info.cols_sensor_idx.from_numpy(cols_sensor_idx_np)
                self.sensors_delay_info.delays_cols.from_numpy(np.array(delays_cols_list, dtype=gs.np_int))
        else:
            self._cols_sensor_idx = None
            self._delays_cols = None
        if self.sensors_return_state is not None and self.sensors_delay_info is None:
            # Placeholder delay info (unused when delay_depth == 1) so _kernel_push_return_and_delay compiles uniformly
            self.sensors_delay_info = SensorsDelayInfo(sizes={"cols": total_cache_size}, unused=True)
        self._use_qd_return_pipeline = (
            self.sensors_state is not None
            and self.sensors_return_state is not None
            and not is_post_process_overridden
            and type(self)._apply_delay is SensorArray._apply_delay
        )
        if gs.backend == gs.metal:
            torch.mps.synchronize()

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield every array and scalar of the sensor array for checkpoints and trajectories."""
        yield from iter_data(self, "sensors_cache_info")
        if not self.has_ring_pipeline:
            return
        yield ArrayItem("delays_ts", DataKind.CONSTANT, self.delays_ts, envs_axis=0)
        yield from iter_data(self, "sensors_jitter_info")
        if self.sensors_state is not None:
            yield from iter_data(self, "sensors_state")
        else:
            yield ArrayItem("ground_truth_cache", DataKind.STATE, self._ground_truth_cache, envs_axis=0)
            yield ArrayItem("ground_truth_timeline", DataKind.STATE, self._ground_truth_timeline.buffer, envs_axis=1)
            yield ArrayItem("measured_timeline", DataKind.STATE, self._measured_timeline.buffer, envs_axis=1)
            yield ArrayItem("intermediate_cache", DataKind.STATE, self._intermediate_cache, envs_axis=0)
        yield ScalarItem("timeline_idx", DataKind.STATE, self._measured_timeline, "cursor")
        if self._measured_return_timeline is not None:
            if self.sensors_return_state is not None:
                yield from iter_data(self, "sensors_return_state")
            else:
                yield ArrayItem(
                    "ground_truth_return_timeline",
                    DataKind.STATE,
                    self._ground_truth_return_timeline.buffer,
                    envs_axis=1,
                )
                yield ArrayItem(
                    "measured_return_timeline", DataKind.STATE, self._measured_return_timeline.buffer, envs_axis=1
                )
                yield ArrayItem("return_cache", DataKind.STATE, self._return_cache, envs_axis=0)
            yield ScalarItem("return_timeline_idx", DataKind.STATE, self._ground_truth_return_timeline, "cursor")

    def load_checkpoint(
        self,
        checkpoint: "SolverCheckpoint",
        *,
        boundary_only: bool = False,
        envs_idx: IndexType | None = None,
    ) -> list[DataItem]:
        items = super().load_checkpoint(checkpoint, boundary_only=boundary_only, envs_idx=envs_idx)
        if self.has_ring_pipeline and DataKind.INFO in checkpoint.kinds:
            self.has_any_jitter = bool((self.jitter_ts > gs.EPS).any().item())
        return items

    def _step_return_pipeline(self) -> None:
        """Project intermediate caches into return-space rings and sample delayed measured outputs."""
        if self._use_qd_return_pipeline:
            self._ground_truth_return_timeline.rotate()
            _kernel_push_return_and_delay(
                int(self._ground_truth_return_timeline.idx),
                self.sensors_state,
                self.sensors_return_state,
                self.sensors_jitter_info,
                self.sensors_delay_info,
                has_delay=self.has_any_delay,
                has_jitter=self.has_any_jitter,
            )
        else:
            if self.sensors_state is not None and gs.backend == gs.metal:
                qd.sync()
            measured_projected = self._post_process(
                self._intermediate_cache, self._measured_return_timeline, is_measured=True
            )
            ground_truth_projected = self._post_process(
                self._ground_truth_cache, self._ground_truth_return_timeline, is_measured=False
            )
            self._ground_truth_return_timeline.rotate()
            self._measured_return_timeline.set(measured_projected)
            self._ground_truth_return_timeline.set(ground_truth_projected)
            self._apply_delay(self._measured_return_timeline, self._return_cache)

    def step(self) -> None:
        """Advance the sensors of this type by one simulation step."""
        if self.has_ring_pipeline:
            # Timeline rings rotate before `_update_cache` so slot 0 is a fresh write slot and slot 1 holds the previous
            # step for `_apply_transform` recurrence. Both rings share their index, so one rotation advances both.
            self._measured_timeline.rotate()
            self._update_cache()
            if self._measured_return_timeline is not None:
                self._step_return_pipeline()
        # The readings sample the sensors as they stand (see 'Shape.invalidated_by')
        for sensor in self._sensors:
            sensor.changelog.commit()

    def _check_envs_idx(self, envs_idx: IndexType | None) -> None:
        if self.n_envs == 0 and envs_idx is not None:
            gs.raise_exception("`envs_idx` is not supported for non-parallelized scene.")
        if isinstance(envs_idx, (int, np.integer)) and not -self.n_envs <= envs_idx < self.n_envs:
            gs.raise_exception(f"`envs_idx` out of range: {envs_idx} not in [{-self.n_envs}, {self.n_envs}).")

    def reset(self, envs_idx: IndexType | None = None) -> None:
        """
        Reset the sensors of the type in the given environments, clearing every cache and ring.

        A subclass holding state overrides it, calls super first and clears its own. A type computing its data on read
        has no cache.
        """
        self._check_envs_idx(envs_idx)
        if not self.has_ring_pipeline:
            return
        envs_mask = indices_to_mask(slice(None) if envs_idx is None else envs_idx)
        self._ground_truth_cache[envs_mask] = 0
        self._intermediate_cache[envs_mask] = 0
        for ring in (
            self._ground_truth_timeline,
            self._measured_timeline,
            self._ground_truth_return_timeline,
            self._measured_return_timeline,
        ):
            if ring is not None:
                ring.buffer[(slice(None), *envs_mask)] = 0
        if self._return_cache is not self._intermediate_cache:
            self._return_cache[envs_mask] = 0
        if self.sensors_state is not None and gs.backend == gs.metal:
            torch.mps.synchronize()

    def destroy(self) -> None:
        """Release the resources of the type, when the scene is destroyed."""
        self._is_built = False
        for sensor in self._sensors:
            sensor.destroy()

    # =============================== reads and writes ===============================

    def read(self, i_s: int, envs_idx: IndexType | None = None, is_ground_truth: bool = False) -> DataT:
        """Read sensor ``i_s``, as of the last step, formatted per the return type (with the history stacked in front
        of each returned tensor when the sensor keeps one)."""
        self._check_envs_idx(envs_idx)
        if self.sensors_state is not None and gs.backend == gs.metal:
            qd.sync()
        start = self._sensors_cache_offset[i_s]
        cache_slice = slice(start, start + self.cache_sizes[i_s])
        history_length = self.history_lengths[i_s]
        if history_length > 0:
            history = self._gather_history(history_length, is_ground_truth)[:, :, cache_slice]
            blocks = [
                history[..., rel_slice].reshape((history.shape[0], -1)) for rel_slice in self._sensors_cache_slices[i_s]
            ]
            tensor = blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=1)
        else:
            # The return cache `step` populated; _get_formatted_data selects the environments from it
            tensor = self._ground_truth_return(is_ground_truth)[:, cache_slice]
        return self._get_formatted_data(i_s, tensor, envs_idx, is_fresh=history_length > 0)

    def read_all(
        self, entity_idx: int | None = None, envs_idx: IndexType | None = None, is_ground_truth: bool = False
    ) -> torch.Tensor | None:
        """
        Read every sensor of the type as one tensor, or only those attached to an entity.

        Returns a fresh tensor of shape ``([B,] [history,] cache_size)`` (omitting ``B`` when ``n_envs == 0``), the
        history dimension present when a sensor of the type keeps one, or None when no sensor of the type is attached
        to the requested entity. ``entity_idx`` None selects every sensor, ``-1`` the static ones.
        """
        self._check_envs_idx(envs_idx)
        if self.sensors_state is not None and gs.backend == gs.metal:
            qd.sync()
        if entity_idx is None:
            cols = slice(0, sum(self.cache_sizes))
        else:
            cols = self._entity_slices.get(-1 if entity_idx < 0 else entity_idx)
            if cols is None:
                return None
        max_history = max(self.history_lengths, default=0)
        if max_history > 0:
            tensor = self._gather_history(max_history, is_ground_truth)[indices_to_mask(envs_idx, None, cols)]
        else:
            return_cache = self._ground_truth_return(is_ground_truth)
            mask = indices_to_mask(envs_idx, cols)
            tensor = return_cache[mask]
            # Advanced indexing already returns a fresh tensor, so only basic slicing aliases the cached buffer.
            if not any(isinstance(entry, torch.Tensor) for entry in mask):
                tensor = tensor.clone()
        if self.n_envs == 0:
            tensor = tensor[0]
        return tensor

    def _ground_truth_return(self, is_ground_truth: bool) -> torch.Tensor:
        """Return the cache of the requested branch, as the last step left it.

        The measured branch reads the return cache that delay sampling fills. The ground-truth branch has no delay and
        reads slot 0 of its return ring directly, or the ground-truth cache when the type allocates no return ring.
        """
        if not is_ground_truth:
            return self._return_cache
        if self._ground_truth_return_timeline is not None:
            return self._ground_truth_return_timeline.at(0, copy=False)
        return self._ground_truth_cache

    def _gather_history(self, history_length: int, is_ground_truth: bool) -> torch.Tensor:
        """The last ``history_length`` post-everything snapshots of the type, as a fresh ``(B, H, cols)`` tensor."""
        # The return-space ring records the final value observed at each step; the intermediate ring holds
        # pre-hardware-imperfection values and would yield a wrong history
        ring = self._ground_truth_return_timeline if is_ground_truth else self._measured_return_timeline
        return ring.at(self._history_idx[:history_length]).transpose(0, 1)

    def _get_formatted_data(
        self, i_s: int, tensor: torch.Tensor, envs_idx: IndexType | None = None, *, is_fresh: bool = False
    ) -> DataT:
        """Split the flat data of sensor ``i_s`` into fresh tensors of its return type, for the given environments (the
        environment axis dropped when the scene has none)."""
        mask = indices_to_mask(envs_idx)
        tensor_chunk = tensor[mask]
        # A read is a snapshot the caller keeps across steps, so a slice selection over a cached buffer is copied
        if not is_fresh and not any(isinstance(entry, torch.Tensor) for entry in mask):
            tensor_chunk = tensor_chunk.clone()
        n_selected = tensor_chunk.shape[0]
        tensor_chunk = tensor_chunk.reshape((n_selected, -1))
        return_values = []
        for shape, read_slice in zip(self._sensors_return_shapes[i_s], self._sensors_read_slices[i_s]):
            field_data = tensor_chunk[..., read_slice].reshape((n_selected, *shape))
            if self.n_envs == 0:
                field_data = field_data[0]
            return_values.append(field_data)
        if len(return_values) == 1:
            return return_values[0]
        return self._return_data_cls(*return_values)

    def _set_field(
        self,
        i_s: int,
        value: LaxFArrayType,
        field: torch.Tensor,
        col_idx: int | slice,
        envs_idx: IndexType | None = None,
    ) -> None:
        """Write ``value`` into ``col_idx`` of a per-environment table for the given environments."""
        self._check_envs_idx(envs_idx)
        n_trailing = field.ndim - (2 if isinstance(col_idx, int) else 1)
        assign_indexed_tensor(
            field,
            indices_to_mask(envs_idx, col_idx, keepdim=False),
            value,
            ("envs_idx", *("" for _ in range(n_trailing))),
        )
        # The parameters of a sensor are its model, whose changes its markers and trajectory recorder follow
        if gs.backend == gs.metal:
            torch.mps.synchronize()
        self.changelog.add(StateChange.MODEL, envs_idx=envs_idx)
        self._sensors[i_s].changelog.add(StateChange.MODEL, envs_idx=envs_idx)

    def set_jitter(self, i_s: int, jitter: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        """Set the read jitter of sensor ``i_s``, in seconds, for the given environments."""
        jitter_np = np.asarray(jitter, dtype=gs.np_float)
        if np.any(jitter_np < 0):
            gs.raise_exception(f"Sensor jitter must be non-negative; got jitter={jitter_np.tolist()}.")
        if np.any(jitter_np >= self._dt + gs.EPS):
            gs.raise_exception(
                f"Sensor jitter must not exceed the simulation step dt={self._dt}; got jitter={jitter_np.tolist()}."
            )
        # Same bound as `SensorOptions.model_post_init`, enforced here because only a sensor declaring a delay at build
        # time gets the ring slot a jittered read reaches (see the delay depth in `build`)
        delay = self._sensors[i_s].options.delay
        if np.any(jitter_np > delay):
            gs.raise_exception(
                f"Sensor jitter must not exceed the read delay={delay}; got jitter={jitter_np.tolist()}."
            )
        self._set_field(i_s, jitter_np / self._dt, self.jitter_ts, slice(i_s, i_s + 1), envs_idx)
        # Latch the slow-path flag without a GPU->CPU sync (load_checkpoint recomputes it exactly on restore)
        self.has_any_jitter = True


@qd.func
def func_sensor_link_pose(i_l: int, i_b: int, links_state: LinksState):
    """Return the world position and orientation of the link a sensor is attached to, the identity for a sensor
    attached to no entity (link -1), which sits in the world frame."""
    pos = qd.Vector.zero(gs.qd_float, 3)
    quat = qd.Vector([1.0, 0.0, 0.0, 0.0], dt=gs.qd_float)
    if i_l >= 0:
        pos = links_state.pos[i_l, i_b]
        quat = links_state.quat[i_l, i_b]
    return pos, quat


@qd.func
def func_sensor_link_motion(i_l: int, i_b: int, links_state: LinksState):
    """Return the spatial velocity and acceleration of the link a sensor is attached to, as the kinematic tree states
    them at the center of mass of its root: (cd_vel, cd_ang, cacc_vel, cacc_ang, root_COM).

    A sensor attached to no entity (link -1) is at rest in the world frame, every term being zero.
    """
    cd_vel = qd.Vector.zero(gs.qd_float, 3)
    cd_ang = qd.Vector.zero(gs.qd_float, 3)
    cacc_vel = qd.Vector.zero(gs.qd_float, 3)
    cacc_ang = qd.Vector.zero(gs.qd_float, 3)
    root_com = qd.Vector.zero(gs.qd_float, 3)
    if i_l >= 0:
        cd_vel = links_state.cd_vel[i_l, i_b]
        cd_ang = links_state.cd_ang[i_l, i_b]
        cacc_vel = links_state.cacc_vel[i_l, i_b]
        cacc_ang = links_state.cacc_ang[i_l, i_b]
        root_com = links_state.root_COM[i_l, i_b]
    return cd_vel, cd_ang, cacc_vel, cacc_ang, root_com


class _SolverLinkGroup(NamedTuple):
    """The sensors attached to one kinematic solver: their solver-local link indices and their columns in the tables
    of the type."""

    solver: "KinematicSolver"
    # Solver-local link index of each sensor of the group
    links_idx: torch.Tensor
    # Column of the type's tables each link pose lands in
    sensor_cols: torch.Tensor


class LinkAttachedSensorArrayMixin:
    """Array of sensors attached to a link, holding their link indices and pose offsets in ``links_info``.

    A sensor attached to no entity is static, with link index -1.
    """

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        n_envs_ = self.n_envs_
        self.links_info = SensorsLinksInfo(sizes={"sensors": self.n_sensors, "envs": n_envs_})
        self.links_info.links_idx.from_numpy(np.array([sensor.link_idx for sensor in self._sensors], dtype=gs.np_int))
        self.links_idx = qd_to_torch(self.links_info.links_idx, copy=False)
        offsets_pos = [sensor.options.pos_offset for sensor in self._sensors]
        offsets_quat = euler_to_quat([sensor.options.euler_offset for sensor in self._sensors])
        self.offsets_pos = qd_to_torch(self.links_info.offsets_pos, transpose=True, copy=False)
        self.offsets_quat = qd_to_torch(self.links_info.offsets_quat, transpose=True, copy=False)
        self.offsets_pos[:] = torch.as_tensor(offsets_pos, dtype=gs.tc_float, device=gs.device)
        self.offsets_quat[:] = torch.as_tensor(offsets_quat, dtype=gs.tc_float, device=gs.device)
        if gs.backend == gs.metal:
            torch.mps.synchronize()

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "links_info")

    def set_pos_offset(self, i_s: int, pos_offset: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        self._set_field(i_s, pos_offset, self.offsets_pos, i_s, envs_idx)

    def set_quat_offset(self, i_s: int, quat_offset: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        self._set_field(i_s, quat_offset, self.offsets_quat, i_s, envs_idx)


class KinematicSensorArrayMixin(LinkAttachedSensorArrayMixin):
    """
    Array of sensors attached to a KinematicEntity (or any subclass, including RigidEntity).

    The attached sensors are bucketed at build into per-solver ``_SolverLinkGroup`` entries so the per-step gather is
    one bulk read per solver. Static sensors keep an identity link pose, leaving the kernel to apply ``pos_offset`` /
    ``euler_offset`` in world frame.
    """

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        # One bucket per solver, holding the link of each attached sensor and the per-type column its pose lands in
        groups: dict["KinematicSolver", tuple[list[int], list[int]]] = {}
        for i_s, sensor in enumerate(self._sensors):
            link = sensor.link
            if link is not None:
                links_idx, sensor_cols = groups.setdefault(link.entity.solver, ([], []))
                links_idx.append(sensor.link_idx)
                sensor_cols.append(i_s)
        self.solver_groups = [
            _SolverLinkGroup(
                solver=solver,
                links_idx=torch.tensor(links_idx, dtype=gs.tc_int, device=gs.device),
                sensor_cols=torch.tensor(sensor_cols, dtype=gs.tc_int, device=gs.device),
            )
            for solver, (links_idx, sensor_cols) in groups.items()
        ]


class RigidSensorArrayMixin(LinkAttachedSensorArrayMixin):
    """Array of sensors attached to a RigidEntity (or static): the rigid solver and the global link index of each."""

    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        self.solver: "RigidSolver" = self._sim.rigid_solver


class LinkAttachedSensorMixin:
    """Handle of a sensor attached to a link of a kinematic entity, or static."""

    _anchor_entity_cls = frozenset({None, KinematicEntity})

    def __init__(self, options: "SensorOptions"):
        super().__init__(options)
        # An entity stands for its base link. The link itself is looked up as it is used, so that the sensor does not
        # keep it alive (see 'link').
        link = _SENSOR_INIT_ARGS.get().anchor
        if isinstance(link, Entity):
            link = link.base_link
        self._link_idx: int = -1 if link is None else link.idx

    @property
    def link_idx(self) -> int:
        """The index of the link the sensor is attached to among the links of its solver, -1 for a static sensor."""
        return self._link_idx

    @property
    def link(self) -> "KinematicLink | None":
        """The link the sensor is attached to, None for a static sensor."""
        if self._entity_idx < 0:
            return None
        entity = self._manager.sim.entities[self._entity_idx]
        return entity.links[self._link_idx - entity.link_start]


class LinkPoseSensorMixin(LinkAttachedSensorMixin, BuildableMixin):
    """Handle of a link-attached sensor exposing pose-offset setters."""

    @gs.assert_built
    def set_pos_offset(self, pos_offset: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        self._array.set_pos_offset(self._idx, pos_offset, envs_idx)

    @gs.assert_built
    def set_quat_offset(self, quat_offset: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        self._array.set_quat_offset(self._idx, quat_offset, envs_idx)


class RigidSensorMixin(LinkPoseSensorMixin):
    """Handle of a sensor attached to a RigidEntity (or static)."""

    _anchor_entity_cls = frozenset({None, RigidEntity})


class SimpleSensorArray(SensorArray[OptionsT, DataT]):
    """
    Array of the sensor types that go through the standard per-step pipeline.

    Pipeline (per branch, in execution order):

    - Ground truth (GT) branch: ``raw -> _apply_transform(is_measured=False) -> _post_process(is_measured=False) ->
      ground truth``.
    - Measured branch: ``raw -> _apply_physics_imperfections -> _apply_transform(is_measured=True) ->
      _apply_hardware_imperfections -> _post_process(is_measured=True) -> delay sampling -> measured``.

    ``_update_raw_data`` and ``_apply_physics_imperfections`` are packaged inside ``_update_current_timestep_data``;
    override the latter to fuse them in a single kernel pass.

    Both branches keep their own intermediate-space timeline ring (``_ground_truth_timeline`` /
    ``_measured_timeline``). The timeline rings store post-transform, PRE-hardware-imperfections data, so
    ``_apply_transform`` recurrence reads clean previous slots and stateful filters (e.g. thermal dissipation) are not
    contaminated by hardware noise. Hardware imperfections mutate a per-step working buffer (the intermediate cache),
    never a timeline ring. The post-``_post_process`` snapshot of that working buffer is then frozen into slot 0 of the
    return-space ring, and delay sampling reads stale slots of the return-space ring to produce the user-visible value,
    so each delayed read returns the post-everything signal observed at the step of capture.

    Concrete arrays override the hooks (``_update_raw_data``, ``_update_current_timestep_data``,
    ``_apply_physics_imperfections``, ``_apply_transform``, ``_apply_hardware_imperfections``, ``_post_process``)
    rather than ``_update_cache`` itself. History reads gather post-everything snapshots from the return-space ring,
    so ``read`` with a history returns the final measured values observed at each past step.
    """

    def build(self, n_envs: int) -> None:
        """Stack the imperfection parameters of every sensor, one span per sensor over the elements of its cache."""
        super().build(n_envs)

        n_envs_ = self.n_envs_
        # The imperfections apply elementwise to the flat cache, so each value spreads over its sensor's span
        spans = [(sensor.options, cache_size) for sensor, cache_size in zip(self._sensors, self.cache_sizes)]
        resolution = sum((_to_tuple(sensor_options.resolution, length_per_value=n) for sensor_options, n in spans), ())
        bias = sum((_to_tuple(sensor_options.bias, length_per_value=n) for sensor_options, n in spans), ())
        random_walk = sum(
            (_to_tuple(sensor_options.random_walk, length_per_value=n) for sensor_options, n in spans), ()
        )
        noise = sum((_to_tuple(sensor_options.noise, length_per_value=n) for sensor_options, n in spans), ())
        self.imperfections_info: SensorsImperfectionsInfo | None = None
        self.imperfections_state: SensorsImperfectionsState | None = None
        if self.sensors_state is not None:
            self.imperfections_info = SensorsImperfectionsInfo(sizes={"cols": self.n_cols, "envs": n_envs_})
            self.imperfections_state = SensorsImperfectionsState(sizes={"cols": self.n_cols, "envs": n_envs_})
            self.resolution = qd_to_torch(self.imperfections_info.resolution, transpose=True, copy=False)
            self.bias = qd_to_torch(self.imperfections_info.bias, transpose=True, copy=False)
            self.random_walk = qd_to_torch(self.imperfections_info.random_walk, transpose=True, copy=False)
            self.noise = qd_to_torch(self.imperfections_info.noise, transpose=True, copy=False)
            self._cur_random_walk = qd_to_torch(self.imperfections_state.cur_random_walk, transpose=True, copy=False)
            self.resolution[:] = torch.as_tensor(resolution, dtype=gs.tc_float, device=gs.device)
            self.bias[:] = torch.as_tensor(bias, dtype=gs.tc_float, device=gs.device)
            self.random_walk[:] = torch.as_tensor(random_walk, dtype=gs.tc_float, device=gs.device)
            self.noise[:] = torch.as_tensor(noise, dtype=gs.tc_float, device=gs.device)
            if gs.backend == gs.metal:
                torch.mps.synchronize()
        else:
            self.resolution = torch.stack([torch.as_tensor(resolution, dtype=gs.tc_float, device=gs.device)] * n_envs_)
            self.bias = torch.stack([torch.as_tensor(bias, dtype=gs.tc_float, device=gs.device)] * n_envs_)
            self.random_walk = torch.stack(
                [torch.as_tensor(random_walk, dtype=gs.tc_float, device=gs.device)] * n_envs_
            )
            self._cur_random_walk = torch.zeros_like(self.random_walk)
            self.noise = torch.stack([torch.as_tensor(noise, dtype=gs.tc_float, device=gs.device)] * n_envs_)
        # Python flags gating the per-step imperfection work without a GPU sync
        self.has_any_noise = any(v > gs.EPS for v in noise)
        self.has_any_random_walk = any(v > gs.EPS for v in random_walk)
        self.has_any_bias = any(abs(v) > gs.EPS for v in bias)
        self.has_any_resolution = any(v > gs.EPS for v in resolution)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        if self.imperfections_info is not None:
            yield from iter_data(self, "imperfections_info")
            yield from iter_data(self, "imperfections_state")
        else:
            yield ArrayItem("resolution", DataKind.INFO, self.resolution, envs_axis=0)
            yield ArrayItem("bias", DataKind.INFO, self.bias, envs_axis=0)
            yield ArrayItem("random_walk", DataKind.INFO, self.random_walk, envs_axis=0)
            yield ArrayItem("noise", DataKind.INFO, self.noise, envs_axis=0)
            yield ArrayItem("cur_random_walk", DataKind.STATE, self._cur_random_walk, envs_axis=0)

    def load_checkpoint(
        self,
        checkpoint: "SolverCheckpoint",
        *,
        boundary_only: bool = False,
        envs_idx: IndexType | None = None,
    ) -> list[DataItem]:
        items = super().load_checkpoint(checkpoint, boundary_only=boundary_only, envs_idx=envs_idx)
        if DataKind.INFO in checkpoint.kinds:
            self.has_any_resolution = bool((self.resolution > gs.EPS).any().item())
            self.has_any_bias = bool((self.bias.abs() > gs.EPS).any().item())
            self.has_any_random_walk = bool((self.random_walk > gs.EPS).any().item())
            self.has_any_noise = bool((self.noise > gs.EPS).any().item())
        return items

    def reset(self, envs_idx: IndexType | None = None) -> None:
        super().reset(envs_idx)
        envs_mask = indices_to_mask(slice(None) if envs_idx is None else envs_idx)
        self._cur_random_walk[envs_mask] = 0.0
        if self.imperfections_state is not None and gs.backend == gs.metal:
            torch.mps.synchronize()

    def set_resolution(self, i_s: int, resolution: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        start = self._sensors_cache_offset[i_s]
        self._set_field(i_s, resolution, self.resolution, slice(start, start + self.cache_sizes[i_s]), envs_idx)
        self.has_any_resolution = True

    def set_bias(self, i_s: int, bias: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        start = self._sensors_cache_offset[i_s]
        self._set_field(i_s, bias, self.bias, slice(start, start + self.cache_sizes[i_s]), envs_idx)
        self.has_any_bias = True

    def set_random_walk(self, i_s: int, random_walk: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        start = self._sensors_cache_offset[i_s]
        self._set_field(i_s, random_walk, self.random_walk, slice(start, start + self.cache_sizes[i_s]), envs_idx)
        self.has_any_random_walk = True

    def set_noise(self, i_s: int, noise: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        start = self._sensors_cache_offset[i_s]
        self._set_field(i_s, noise, self.noise, slice(start, start + self.cache_sizes[i_s]), envs_idx)
        self.has_any_noise = True

    # Built-in arrays whose `_update_raw_data` writes on the Quadrants stream set this True to avoid an MPS sync.
    _is_qd_raw_data: ClassVar[bool] = False
    # Built-in arrays whose `_apply_transform` runs on Quadrants or gates its own Metal sync set this False.
    _sync_torch_transform: ClassVar[bool] = True

    @property
    def _has_extra_hardware_imperfections(self) -> bool:
        """Whether a subclass overrides ``_apply_hardware_imperfections`` with extra per-step work."""
        return type(self)._apply_hardware_imperfections is not SimpleSensorArray._apply_hardware_imperfections

    def _update_cache(self) -> None:
        # Both branches start from the same raw signal; the ring contract is in the class docstring
        ground_truth_slot_0 = self._ground_truth_timeline.at(0, copy=False)
        measured_slot_0 = self._measured_timeline.at(0, copy=False)
        self._update_current_timestep_data(ground_truth_slot_0, measured_slot_0)
        if type(self)._apply_transform is not SimpleSensorArray._apply_transform:
            needs_sync = self._sync_torch_transform and self.sensors_state is not None and gs.backend == gs.metal
            if needs_sync:
                qd.sync()
            self._apply_transform(ground_truth_slot_0, self._ground_truth_timeline, is_measured=False)
            self._apply_transform(measured_slot_0, self._measured_timeline, is_measured=True)
            if needs_sync:
                torch.mps.synchronize()
        if self.sensors_state is not None and not self._has_extra_hardware_imperfections:
            _kernel_finalize_step(
                int(self._measured_timeline.idx),
                self.sensors_state,
                self.imperfections_state,
                self.imperfections_info,
                eps=gs.EPS,
                has_random_walk=self.has_any_random_walk,
                has_noise=self.has_any_noise,
                has_bias=self.has_any_bias,
                has_resolution=self.has_any_resolution,
            )
        else:
            if self.sensors_state is not None and gs.backend == gs.metal:
                qd.sync()
            self._ground_truth_cache.copy_(ground_truth_slot_0)
            self._intermediate_cache.copy_(measured_slot_0)
            self._apply_hardware_imperfections(self._intermediate_cache)
            if self.sensors_state is not None and gs.backend == gs.metal:
                torch.mps.synchronize()

    def _update_current_timestep_data(self, ground_truth_slot_0: torch.Tensor, measured_slot_0: torch.Tensor) -> None:
        """
        Compute the raw signal of the step and the measured signal with its physics imperfections.

        The default computes the raw signal into the ground-truth cache, copies it into both slots and perturbs the
        measured one. A sensor integrating its own state finds the previous step in the ground-truth cache. An override
        fuses both computations in one kernel pass.

        Parameters
        ----------
        ground_truth_slot_0 : torch.Tensor
            Slot 0 of the ground-truth timeline ring, to fill with the raw signal.
        measured_slot_0 : torch.Tensor
            Slot 0 of the measured timeline ring, to fill with the perturbed signal.
        """
        self._update_raw_data()
        if self.sensors_state is not None:
            if not self._is_qd_raw_data and gs.backend == gs.metal:
                torch.mps.synchronize()
            _kernel_copy_raw_to_timelines(int(self._measured_timeline.idx), self.sensors_state)
            if type(self)._apply_physics_imperfections is not SimpleSensorArray._apply_physics_imperfections:
                if gs.backend == gs.metal:
                    qd.sync()
                self._apply_physics_imperfections(measured_slot_0, self._measured_timeline)
                if gs.backend == gs.metal:
                    torch.mps.synchronize()
        else:
            ground_truth_slot_0.copy_(self._ground_truth_cache)
            measured_slot_0.copy_(self._ground_truth_cache)
            self._apply_physics_imperfections(measured_slot_0, self._measured_timeline)

    def _update_raw_data(self) -> None:
        """
        Compute the raw signal of every sensor of the type into ``sensors_state.ground_truth_cache`` (or its torch view
        ``_ground_truth_cache``), which holds the previous step's raw signal on entry.
        """
        raise NotImplementedError(f"{type(self).__name__} has not implemented `_update_raw_data()`.")

    def _apply_physics_imperfections(self, measured_slot_0: torch.Tensor, timeline: TensorRingBuffer) -> None:
        """
        Perturb the measured signal with the imperfections of the physical phenomenon, before the sensor element
        transduces it.

        ``measured_slot_0`` is slot 0 of the measured timeline ring and holds the raw signal on entry, to mutate
        in place. ``timeline`` is the measured ring, whose previous slots (``timeline.at(1)``, ...) serve
        stateful perturbations.
        """

    def _apply_transform(self, data: torch.Tensor, timeline: TensorRingBuffer, *, is_measured: bool) -> None:
        """
        Transform the signal of one branch, by a coordinate change or a filter of the sensor element.

        ``data`` is slot 0 of the timeline ring of the branch, to mutate in place. ``timeline`` is that ring: the ground
        truth (GT) ring on the GT branch, the measured ring on the measured branch. A stateful filter reads the previous
        slots with ``timeline.at(1)``, ``timeline.at(2)`` and so on. The rings hold the signal before the hardware
        imperfections, so a recurrence accumulates no hardware noise.

        ``is_measured`` names the branch. The hook runs on both branches, and a branch-symmetric effect such as a frame
        change applies to both. An effect of the sensor element that belongs to the measured signal alone, such as a
        resistor-capacitor (RC) time constant or a mechanical bandwidth, is gated on ``is_measured``.
        """

    def _apply_hardware_imperfections(self, measured_slot_0: torch.Tensor) -> None:
        """
        Apply the perturbations of the embedded sampling layer at the sensor output: random walk, noise, bias and
        quantization.

        A precomputed Python flag (``has_any_*``) gates each contribution, and a type with all-zero values pays no GPU
        work. ``measured_slot_0`` is the working buffer ``_post_process`` projects next, so the mutations stay local
        to the current step and out of the ``_apply_transform`` recurrence. An effect with memory across the output,
        such as a gain with memory, belongs in ``_post_process``, which sees the return-space ring and reads its
        previous slots.
        """
        if self.has_any_random_walk:
            self._cur_random_walk += torch.normal(0.0, self.random_walk)
            measured_slot_0 += self._cur_random_walk
        if self.has_any_noise:
            measured_slot_0 += torch.normal(0.0, self.noise)
        if self.has_any_bias:
            measured_slot_0 += self.bias
        if self.has_any_resolution:
            resolution = self.resolution
            mask = resolution > gs.EPS
            safe_res = torch.where(mask, resolution, 1.0)
            quantized = torch.round(measured_slot_0 / safe_res) * safe_res
            measured_slot_0.copy_(torch.where(mask, quantized, measured_slot_0))


class SimpleSensor(Sensor[OptionsT, ArrayT]):
    """Handle of a sensor going through the standard per-step pipeline: the setters of its imperfections."""

    @gs.assert_built
    def set_resolution(self, resolution: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        self._array.set_resolution(self._idx, resolution, envs_idx)

    @gs.assert_built
    def set_bias(self, bias: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        self._array.set_bias(self._idx, bias, envs_idx)

    @gs.assert_built
    def set_random_walk(self, random_walk: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        self._array.set_random_walk(self._idx, random_walk, envs_idx)

    @gs.assert_built
    def set_noise(self, noise: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        self._array.set_noise(self._idx, noise, envs_idx)

    @gs.assert_built
    def set_jitter(self, jitter: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        self._array.set_jitter(self._idx, jitter, envs_idx)
