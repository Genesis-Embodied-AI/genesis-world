import math
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, Generic, NamedTuple, TypeVar, get_args, get_origin

import numpy as np
import torch

import typing_extensions

import quadrants as qd

import genesis as gs
from genesis.engine.attachment import Anchor, group_links_by_solver
from genesis.engine.entities.base_entity import Entity
from genesis.engine.entities.rigid_entity import KinematicEntity, RigidEntity
from genesis.engine.render_context import RenderContext, ScopedRenderContext, Shape
from genesis.engine.solvers.base_solver import CheckpointMixin
from genesis.engine.solvers.rigid.data import LinksState
from genesis.engine.state_change import ChangeLog, StateChange, TrackableMixin
from genesis.options.sensors import SensorOptions
from genesis.repr_base import RBC
from genesis.typing import IndexType, LaxFArrayType, NumericType
from genesis.utils.data import (
    ENVS,
    ArrayItem,
    ConfigItem,
    Data,
    DataItem,
    DataKind,
    ScalarItem,
    Size,
    eoa,
    field,
    iter_data,
)
from genesis.utils.geom import euler_to_quat, qd_hash01, qd_hash_randn
from genesis.utils.misc import (
    BatchedMixin,
    BuildableMixin,
    assign_indexed_tensor,
    broadcast_tensor,
    data_to_array,
    drop_repeated_index,
    indices_to_mask,
    qd_from_torch,
    qd_to_torch,
    sanitize_index,
    tensor_to_array,
)
from genesis.utils.ring_buffer import RingCursor, TensorRingBuffer

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity.rigid_link import KinematicLink
    from genesis.engine.simulator import Simulator
    from genesis.engine.solvers import RigidSolver
    from genesis.engine.states.solvers import SystemCheckpoint
    from genesis.recorders.base_recorder import Recorder, RecorderOptions

    from .sensor_manager import SensorManager


class FieldSpec(NamedTuple):
    """
    Shape, dtype, and packing layout of one sensor field.

    Parameters
    ----------
    shape : tuple[int, ...]
        Per-sensor shape returned by ``read()`` (excluding environment and history axes).
    dtype : torch.dtype | None
        Element dtype of the field; defaults to ``gs.tc_float`` at build time.
    elem_ndim : int | None
        Trailing dimensions preserved on the aggregate buffer. When ``None`` (the default), every sensor contributes
        one element of shape ``shape`` so the aggregate buffer has shape ``(B, n_sensors, *shape)`` when uniform. When
        an integer ``k``, the leading ``len(shape) - k`` dimensions pack along axis 1 so the aggregate buffer has shape
        ``(B, sum(counts), *shape[len(shape) - k :])`` (for instance ``elem_ndim=1`` for ``(*layout, 3)`` probes gives
        ``(B, total_probes, 3)``, and ``elem_ndim=0`` for ``(n_dofs,)`` or ``(nx, ny, nz)`` gives ``(B, total)``).
    """

    shape: tuple[int, ...]
    dtype: torch.dtype | None = None
    elem_ndim: int | None = None


class _FieldLayout(NamedTuple):
    """Resolved aggregate layout of one leaf field across every sensor of an array."""

    dtype: torch.dtype
    elem_shape: tuple[int, ...]
    total_count: int
    sensor_slices: tuple[slice | None, ...]
    sensor_shapes: tuple[tuple[int, ...] | None, ...]
    sensor_counts: tuple[int, ...]
    is_uniform: bool
    elem_sensor_idx: torch.Tensor


def _resolve_field_layouts(
    sensors: list["Sensor"],
    per_sensor_specs: list[tuple[FieldSpec | None, ...]],
) -> tuple[_FieldLayout, ...]:
    """Resolve per-field aggregate layouts from the per-sensor ``FieldSpec`` tuples."""
    n_sensors = len(sensors)
    n_fields = len(per_sensor_specs[0])
    layouts: list[_FieldLayout] = []
    for k in range(n_fields):
        specs_k = [specs[k] for specs in per_sensor_specs]
        present = [spec for spec in specs_k if spec is not None]
        if not present:
            layouts.append(
                _FieldLayout(
                    dtype=gs.tc_float,
                    elem_shape=(),
                    total_count=0,
                    sensor_slices=(None,) * n_sensors,
                    sensor_shapes=(None,) * n_sensors,
                    sensor_counts=(0,) * n_sensors,
                    is_uniform=False,
                    elem_sensor_idx=torch.empty((0,), dtype=torch.int64, device=gs.device),
                )
            )
            continue

        dtype = gs.tc_float if present[0].dtype is None else present[0].dtype
        for spec in present[1:]:
            spec_dtype = gs.tc_float if spec.dtype is None else spec.dtype
            if spec_dtype != dtype:
                gs.raise_exception(
                    f"All sensors of a type must share one dtype per field; got {dtype} and {spec_dtype}."
                )

        explicit_ndims = {spec.elem_ndim for spec in present if spec.elem_ndim is not None}
        if len(explicit_ndims) > 1:
            gs.raise_exception(f"Inconsistent elem_ndim values for field {k}: {sorted(explicit_ndims)}.")

        if explicit_ndims:
            elem_ndim = next(iter(explicit_ndims))
            elem_shape = present[0].shape[len(present[0].shape) - elem_ndim :] if elem_ndim > 0 else ()
            for spec in present[1:]:
                s_elem = spec.shape[len(spec.shape) - elem_ndim :] if elem_ndim > 0 else ()
                if s_elem != elem_shape:
                    gs.raise_exception(
                        f"Field {k} trailing element shapes disagree across sensors: {elem_shape} vs {s_elem}."
                    )
            is_fixed_one = False
        elif all(spec.shape == present[0].shape for spec in present[1:]):
            elem_shape = present[0].shape
            is_fixed_one = True
        else:
            # Heterogeneous per-sensor shapes without explicit elem_ndim pack all elements along axis 1.
            elem_shape = ()
            is_fixed_one = False

        sensor_slices: list[slice | None] = []
        sensor_shapes: list[tuple[int, ...] | None] = []
        sensor_counts: list[int] = []
        elem_sensor_idx_list: list[int] = []
        total_count = 0
        elem_ndim_len = len(elem_shape)
        for i_s, spec in enumerate(specs_k):
            if spec is None:
                sensor_slices.append(None)
                sensor_shapes.append(None)
                sensor_counts.append(0)
                continue
            count = 1 if is_fixed_one else math.prod(spec.shape[: len(spec.shape) - elem_ndim_len])
            sensor_slices.append(slice(total_count, total_count + count))
            sensor_shapes.append(spec.shape)
            sensor_counts.append(count)
            elem_sensor_idx_list.extend([i_s] * count)
            total_count += count

        is_uniform = is_fixed_one and len(present) == n_sensors
        layouts.append(
            _FieldLayout(
                dtype=dtype,
                elem_shape=elem_shape,
                total_count=total_count,
                sensor_slices=tuple(sensor_slices),
                sensor_shapes=tuple(sensor_shapes),
                sensor_counts=tuple(sensor_counts),
                is_uniform=is_uniform,
                elem_sensor_idx=torch.tensor(elem_sensor_idx_list, dtype=gs.tc_int, device=gs.device),
            )
        )
    return tuple(layouts)


def _select_layout_elems(layout: _FieldLayout, resolved: tuple[int, ...]) -> tuple[slice | list[int] | None, int]:
    """Collapse a validated sensor selection into a contiguous slice when possible, or a flat element index list."""
    if not resolved:
        return slice(0, 0), 0
    present = [layout.sensor_slices[i] for i in resolved if layout.sensor_slices[i] is not None]
    if not present:
        return None, 0
    total = sum(sl.stop - sl.start for sl in present)
    if all(a.stop == b.start for a, b in zip(present, present[1:])):
        return slice(present[0].start, present[-1].stop), total
    if layout.is_uniform:
        return list(resolved), total
    return [i_e for sl in present for i_e in range(sl.start, sl.stop)], total


def _uniform_or_tensor(values: list[Any]) -> Any:
    """Return the single value when all entries are equal, otherwise a device float tensor."""
    return values[0] if len(set(values)) == 1 else torch.tensor(values, dtype=gs.tc_float, device=gs.device)


def _resolve_link_selectors(solver: "RigidSolver", entity: Entity, selectors: tuple[Any, ...]) -> tuple[int, ...]:
    """Resolve entity-scoped link selectors to deduplicated global link indices."""
    with gs.indices.scope(solver), gs.indices.scope(entity):
        return tuple(dict.fromkeys(link.idx for selector in selectors for link in selector.resolve()))


class _StructuredTimeline:
    """Multi-field timeline mirroring ``TensorRingBuffer`` for plugin hooks."""

    def __init__(self, rings: tuple[TensorRingBuffer | None, ...], data_cls: type):
        self.rings = rings
        self._data_cls = data_cls
        first = next((r for r in rings if r is not None), None)
        self.N = 0 if first is None else first.N

    def at(
        self,
        idx: int | torch.Tensor,
        *others_idx: int | slice | torch.Tensor,
        copy: bool | None = None,
        per_row: bool = False,
    ):
        return self._data_cls(
            *(None if ring is None else ring.at(idx, *others_idx, copy=copy, per_row=per_row) for ring in self.rings)
        )

    def set(self, data: Any) -> None:
        """Write each field of ``data`` into the current slot of its ring."""
        for ring, leaf in zip(self.rings, data):
            if ring is not None and leaf is not None:
                ring.set(leaf)


def _write_imperfection_leaf(
    leaf: torch.Tensor,
    layout: _FieldLayout,
    i_s: int,
    val: Any,
    envs_idx: IndexType | None,
) -> None:
    sl = layout.sensor_slices[i_s]
    assert sl is not None
    if isinstance(val, NumericType):
        v = val
    else:
        v = torch.as_tensor(val, dtype=layout.dtype, device=gs.device)
        expected_shape = (layout.sensor_counts[i_s], *layout.elem_shape)
        expected_numel = math.prod(expected_shape)
        accepted = {expected_shape, layout.sensor_shapes[i_s], (expected_numel,)}
        if v.ndim == 0 or v.shape in accepted:
            v = v if v.ndim == 0 else v.reshape(expected_shape)
        elif v.ndim >= 2 and v.shape[1:] in accepted:
            v = v.reshape((v.shape[0], *expected_shape))
        elif v.ndim == 1 and expected_numel == 1:
            # One value per selected environment for a sensor holding a single element
            v = v.reshape((v.shape[0], *expected_shape))
        else:
            gs.raise_exception(
                f"Imperfection value shape {tuple(v.shape)} does not match sensor shape "
                f"{layout.sensor_shapes[i_s]} (or flat {expected_numel})."
            )
    assign_indexed_tensor(
        leaf,
        indices_to_mask(envs_idx, sl, keepdim=False),
        v,
        ("envs_idx", *("" for _ in range(leaf.ndim - 1))),
    )


def sanitize_sensor_value(
    value: Any, name: str, *, lower_bound: float | None = None, is_bound_excluded: bool = False
) -> Any:
    """
    Return a value given to a setter in a form ready to be written, once checked to be finite and within its bound.

    A Python scalar is returned as it is and a sequence as a new array. A tensor is returned as it is too, unchecked if
    it is not in host memory, since reading it back would wait on its device.
    """
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            return value
        value_np = tensor_to_array(value, dtype=gs.np_float)
    else:
        # A list, since 'data_to_array' rebuilds a sequence from a generator and turns a named tuple into a dict
        value_np = np.array(data_to_array([*value] if isinstance(value, Sequence) else value), dtype=gs.np_float)
        if not isinstance(value, NumericType):
            value = value_np
    if not np.isfinite(value_np).all():
        gs.raise_exception(f"Sensor {name} must be finite. Got: {value}")
    if lower_bound is not None:
        is_invalid = value_np <= lower_bound if is_bound_excluded else value_np < lower_bound
        if is_invalid.any():
            requirement = "greater than" if is_bound_excluded else "at least"
            gs.raise_exception(f"Sensor {name} must be {requirement} {lower_bound}. Got: {value}")
    return value


def _may_be_nonzero(value: Any, *, use_abs: bool = False) -> bool:
    if value is None:
        return False
    if isinstance(value, NumericType):
        return (abs(float(value)) if use_abs else float(value)) > gs.EPS
    if isinstance(value, torch.Tensor):
        # Conservative zero-sync latch for device tensors so setters never stall on a GPU->CPU readback.
        return True
    if isinstance(value, tuple):
        return any(_may_be_nonzero(v, use_abs=use_abs) for v in value)
    arr = np.asarray(value, dtype=gs.np_float)
    return bool(np.any((np.abs(arr) if use_abs else arr) > gs.EPS))


def _alloc_field_tensor(layout: _FieldLayout, n_envs: int, depth: int | None = None) -> torch.Tensor | None:
    """
    Allocate a C-contiguous per-environment tensor matching Quadrants' memory order and return its batch-first view.

    On CPU, backing storage is env-first ``([depth,] n_envs, total_count, *elem_shape)``; on GPU, backing storage is
    env-last ``([depth,] total_count, n_envs, *elem_shape)`` transposed to batch-first so both CPU threads and GPU
    warps get coalesced accesses while Python consumers always see ``([depth,] n_envs, total_count, *elem_shape)``.
    """
    if layout.total_count == 0:
        return None
    if gs.backend == gs.cpu:
        shape = (
            (n_envs, layout.total_count, *layout.elem_shape)
            if depth is None
            else (depth, n_envs, layout.total_count, *layout.elem_shape)
        )
        return torch.zeros(shape, dtype=layout.dtype, device=gs.device)
    if depth is None:
        raw = torch.zeros((layout.total_count, n_envs, *layout.elem_shape), dtype=layout.dtype, device=gs.device)
        return raw.transpose(0, 1)
    raw = torch.zeros((depth, layout.total_count, n_envs, *layout.elem_shape), dtype=layout.dtype, device=gs.device)
    return raw.transpose(1, 2)


def _view_3d_contiguous(tensor: torch.Tensor, is_env_first: bool) -> torch.Tensor:
    """View a ``(B, n_elems, *elem_shape)`` tensor as a contiguous 3-D tensor for Quadrants kernels."""
    n_envs, n_elems = tensor.shape[0], tensor.shape[1]
    n_comp = math.prod(tensor.shape[2:])
    if is_env_first:
        return tensor.contiguous().reshape((n_envs, n_elems, n_comp))
    return tensor.transpose(0, 1).contiguous().reshape((n_elems, n_envs, n_comp))


def _view_4d_contiguous(tensor: torch.Tensor, is_env_first: bool) -> torch.Tensor:
    """View a ``(depth, B, n_elems, *elem_shape)`` ring tensor as a contiguous 4-D tensor for Quadrants kernels."""
    depth, n_envs, n_elems = tensor.shape[0], tensor.shape[1], tensor.shape[2]
    n_comp = math.prod(tensor.shape[3:])
    if is_env_first:
        return tensor.contiguous().reshape((depth, n_envs, n_elems, n_comp))
    return tensor.transpose(1, 2).contiguous().reshape((depth, n_elems, n_envs, n_comp))


@qd.kernel(fastcache=True)
def _kernel_apply_hardware_imperfections(
    i_field: int,
    rng_seed: int,
    rng_step: qd.Tensor,
    leaf: qd.types.ndarray(ndim=3),
    rw: qd.types.ndarray(ndim=3),
    cur_rw: qd.types.ndarray(ndim=3),
    noise: qd.types.ndarray(ndim=3),
    bias: qd.types.ndarray(ndim=3),
    resolution: qd.types.ndarray(ndim=3),
    eps: float,
    is_env_first: qd.template(),
    has_rw: qd.template(),
    has_noise: qd.template(),
    has_bias: qd.template(),
    has_res: qd.template(),
):
    """Fuse random walk, Gaussian noise, bias, and quantization into one pass over a 3-D field view."""
    n_0 = leaf.shape[0]
    n_1 = leaf.shape[1]
    n_comp = leaf.shape[2]
    for i_0, i_1 in qd.ndrange(n_0, n_1):
        i_b = i_0 if qd.static(is_env_first) else i_1
        i_e = i_1 if qd.static(is_env_first) else i_0
        for i_c in range(n_comp):
            val = leaf[i_0, i_1, i_c]
            k3_base = (i_field * 0x10000 + i_e * n_comp + i_c) << 3
            if qd.static(has_rw):
                rw_val = (
                    cur_rw[i_0, i_1, i_c] + qd_hash_randn(rng_seed, rng_step[i_b], i_b, k3_base | 3) * rw[i_0, i_1, i_c]
                )
                cur_rw[i_0, i_1, i_c] = rw_val
                val = val + rw_val
            if qd.static(has_noise):
                val = val + qd_hash_randn(rng_seed, rng_step[i_b], i_b, k3_base | 4) * noise[i_0, i_1, i_c]
            if qd.static(has_bias):
                val = val + bias[i_0, i_1, i_c]
            if qd.static(has_res):
                res = resolution[i_0, i_1, i_c]
                if res > eps:
                    val = qd.round(val / res) * res
            leaf[i_0, i_1, i_c] = val


@qd.kernel(fastcache=True)
def _kernel_apply_delay(
    cur_idx: int,
    rng_seed: int,
    rng_step: qd.Tensor,
    ring: qd.types.ndarray(ndim=4),
    out: qd.types.ndarray(ndim=3),
    delays_ts: qd.types.ndarray(ndim=2),
    jitter_ts: qd.types.ndarray(ndim=2),
    elem_sensor_idx: qd.types.ndarray(ndim=1),
    is_env_first: qd.template(),
    delays_env_first: qd.template(),
    is_uniform: qd.template(),
    has_jitter: qd.template(),
):
    """Sample stale ring slots at ``delay + jitter`` steps back with deterministic counter-based jitter."""
    depth = ring.shape[0]
    n_0 = out.shape[0]
    n_1 = out.shape[1]
    n_comp = out.shape[2]
    for i_0, i_1 in qd.ndrange(n_0, n_1):
        i_b = i_0 if qd.static(is_env_first) else i_1
        i_e = i_1 if qd.static(is_env_first) else i_0
        i_s = i_e if qd.static(is_uniform) else elem_sensor_idx[i_e]
        delay = delays_ts[i_b, i_s] if qd.static(delays_env_first) else delays_ts[i_s, i_b]
        if qd.static(has_jitter):
            u0 = qd_hash01(rng_seed, rng_step[i_b], i_b, (i_s << 3) | 1)
            u1 = qd_hash01(rng_seed, rng_step[i_b], i_b, (i_s << 3) | 2)
            jit = jitter_ts[i_b, i_s] if qd.static(delays_env_first) else jitter_ts[i_s, i_b]
            delay = int(gs.qd_float(delay) + u0 * jit + u1)
        i_slot = (cur_idx - delay) % depth
        if i_slot < 0:
            i_slot = i_slot + depth
        for i_c in range(n_comp):
            out[i_0, i_1, i_c] = ring[i_slot, i_0, i_1, i_c]


@qd.kernel(fastcache=True)
def _kernel_set_field(
    items_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    values: qd.types.ndarray(),
    target: qd.Tensor,
):
    """Set scalar, vector, or matrix entries of a per-environment sensor table."""
    for i_item_, i_b_ in qd.ndrange(items_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(target))):
        i_item = items_idx[i_item_]
        i_b = envs_idx[i_b_]
        if i_item >= 0 and i_b >= 0:
            if qd.static(target[i_item, i_b].is_tensor()):
                if qd.static(len(target[i_item, i_b].get_shape()) == 2):
                    for i, j in qd.static(qd.ndrange(target[i_item, i_b].n, target[i_item, i_b].m)):
                        target[i_item, i_b][i, j] = values[i_b_, i_item_, i, j]
                else:
                    for i in qd.static(range(target[i_item, i_b].n)):
                        target[i_item, i_b][i] = values[i_b_, i_item_, i]
            else:
                target[i_item, i_b] = values[i_b_, i_item_]


@qd.kernel(fastcache=True)
def _kernel_fill_field_scalar(envs_idx: qd.types.ndarray(), value: float, target: qd.Tensor):
    """Fill every element of a per-environment sensor field with a scalar."""
    for i_item, i_b_ in qd.ndrange(target.shape[0], envs_idx.shape[0], axes=qd.static(eoa(target))):
        i_b = envs_idx[i_b_]
        if qd.static(target[i_item, i_b].is_tensor()):
            for i in qd.static(range(target[i_item, i_b].n)):
                target[i_item, i_b][i] = value
        else:
            target[i_item, i_b] = value


@qd.kernel(fastcache=True)
def _kernel_fill_field_per_elem(envs_idx: qd.types.ndarray(), values: qd.types.ndarray(), target: qd.Tensor):
    """Fill every element of a per-environment scalar sensor field from a per-element vector."""
    for i_item, i_b_ in qd.ndrange(target.shape[0], envs_idx.shape[0], axes=qd.static(eoa(target))):
        i_b = envs_idx[i_b_]
        target[i_item, i_b] = values[i_item]


@qd.kernel(fastcache=True)
def _kernel_fill_ring_scalar(envs_idx: qd.types.ndarray(), value: float, target: qd.Tensor):
    """Fill every slot and element of a per-environment sensor ring with a scalar."""
    for i_flat, i_b_ in qd.ndrange(target.shape[0] * target.shape[1], envs_idx.shape[0], axes=qd.static(eoa(target))):
        i_slot = i_flat // target.shape[1]
        i_item = i_flat % target.shape[1]
        i_b = envs_idx[i_b_]
        if qd.static(target[i_slot, i_item, i_b].is_tensor()):
            for i in qd.static(range(target[i_slot, i_item, i_b].n)):
                target[i_slot, i_item, i_b][i] = value
        else:
            target[i_slot, i_item, i_b] = value


@qd.kernel(fastcache=True)
def _kernel_fill_ring_per_elem(envs_idx: qd.types.ndarray(), values: qd.types.ndarray(), target: qd.Tensor):
    """Fill every slot of a per-environment scalar sensor ring from a per-element vector."""
    for i_flat, i_b_ in qd.ndrange(target.shape[0] * target.shape[1], envs_idx.shape[0], axes=qd.static(eoa(target))):
        i_slot = i_flat // target.shape[1]
        i_item = i_flat % target.shape[1]
        i_b = envs_idx[i_b_]
        target[i_slot, i_item, i_b] = values[i_item]


SENSORS = Size("sensors")
ELEMS = Size("elems")
TIMELINE_DEPTH = Size("timeline_depth")
RETURN_DEPTH = Size("return_depth")


class SensorAttachmentInfo(Data, kind=DataKind.INFO):
    """Link attachment indices of a link-attached sensor array, and its pose offsets if it takes any."""

    links_idx: qd.Tensor = field(int, shape=(SENSORS,), kind=DataKind.CONSTANT)
    offsets_pos: qd.Tensor = field((float, 3), shape=(SENSORS, ENVS))
    offsets_quat: qd.Tensor = field((float, 4), shape=(SENSORS, ENVS))


class SensorStepCounters(Data, kind=DataKind.STATE):
    """Device counters for compute graph replay.

    The shared ring cursors advance in lockstep with the host. Each environment has its own noise counter so a
    partial restore can rewind its stream independently.
    """

    rng_step: qd.Tensor = field(int, shape=(ENVS,))
    tl_idx: qd.Tensor = field(int, shape=())
    ret_idx: qd.Tensor = field(int, shape=())


class SensorDelayInfo(Data, kind=DataKind.INFO):
    """Per-sensor, per-environment delay and jitter tables for Quadrants delay sampling."""

    delays_ts: qd.Tensor = field(int, shape=(SENSORS, ENVS), kind=DataKind.CONSTANT)
    jitter_ts: qd.Tensor = field(float, shape=(SENSORS, ENVS))


class ScalarImperfectionData(Data, kind=DataKind.INFO):
    """Hardware readout imperfection tables for a scalar float sensor field."""

    random_walk: qd.Tensor = field(float, shape=(ELEMS, ENVS))
    cur_random_walk: qd.Tensor = field(float, shape=(ELEMS, ENVS), kind=DataKind.STATE)
    noise: qd.Tensor = field(float, shape=(ELEMS, ENVS))
    bias: qd.Tensor = field(float, shape=(ELEMS, ENVS))
    resolution: qd.Tensor = field(float, shape=(ELEMS, ENVS))


class Vec3ImperfectionData(Data, kind=DataKind.INFO):
    """Hardware readout imperfection tables for a 3-vector float sensor field."""

    random_walk: qd.Tensor = field((float, 3), shape=(ELEMS, ENVS))
    cur_random_walk: qd.Tensor = field((float, 3), shape=(ELEMS, ENVS), kind=DataKind.STATE)
    noise: qd.Tensor = field((float, 3), shape=(ELEMS, ENVS))
    bias: qd.Tensor = field((float, 3), shape=(ELEMS, ENVS))
    resolution: qd.Tensor = field((float, 3), shape=(ELEMS, ENVS))


class ScalarFieldPipelineState(Data, kind=DataKind.STATE):
    """Per-field intermediate and return-space storage for a scalar float sensor field."""

    ground_truth: qd.Tensor = field(float, shape=(ELEMS, ENVS))
    gt_tl: qd.Tensor = field(float, shape=(TIMELINE_DEPTH, ELEMS, ENVS))
    m_tl: qd.Tensor = field(float, shape=(TIMELINE_DEPTH, ELEMS, ENVS))
    intermediate: qd.Tensor = field(float, shape=(ELEMS, ENVS))
    output: qd.Tensor = field(float, shape=(ELEMS, ENVS))
    gt_ring: qd.Tensor = field(float, shape=(RETURN_DEPTH, ELEMS, ENVS))
    m_ring: qd.Tensor = field(float, shape=(RETURN_DEPTH, ELEMS, ENVS))
    elem_sensor_idx: qd.Tensor = field(int, shape=(ELEMS,), kind=DataKind.CONSTANT)


class Vec3FieldPipelineState(Data, kind=DataKind.STATE):
    """Per-field intermediate and return-space storage for a 3-vector float sensor field."""

    ground_truth: qd.Tensor = field((float, 3), shape=(ELEMS, ENVS))
    gt_tl: qd.Tensor = field((float, 3), shape=(TIMELINE_DEPTH, ELEMS, ENVS))
    m_tl: qd.Tensor = field((float, 3), shape=(TIMELINE_DEPTH, ELEMS, ENVS))
    intermediate: qd.Tensor = field((float, 3), shape=(ELEMS, ENVS))
    output: qd.Tensor = field((float, 3), shape=(ELEMS, ENVS))
    gt_ring: qd.Tensor = field((float, 3), shape=(RETURN_DEPTH, ELEMS, ENVS))
    m_ring: qd.Tensor = field((float, 3), shape=(RETURN_DEPTH, ELEMS, ENVS))
    elem_sensor_idx: qd.Tensor = field(int, shape=(ELEMS,), kind=DataKind.CONSTANT)


class BoolFieldPipelineState(Data, kind=DataKind.STATE):
    """Per-field return-space storage for a scalar boolean sensor field."""

    output: qd.Tensor = field(bool, shape=(ELEMS, ENVS))
    gt_ring: qd.Tensor = field(bool, shape=(RETURN_DEPTH, ELEMS, ENVS))
    m_ring: qd.Tensor = field(bool, shape=(RETURN_DEPTH, ELEMS, ENVS))
    elem_sensor_idx: qd.Tensor = field(int, shape=(ELEMS,), kind=DataKind.CONSTANT)


@qd.kernel(fastcache=True)
def _kernel_set_step_counters(
    i_slot_timeline: int,
    i_slot_return: int,
    counters: SensorStepCounters,
    advance_rng: bool,
):
    """Copy the ring cursors. Only a step advances the noise streams, which a restore copied separately."""
    for i_b in range(counters.rng_step.shape[0]):
        if advance_rng:
            counters.rng_step[i_b] = counters.rng_step[i_b] + 1
        if i_b == 0:
            counters.tl_idx[None] = i_slot_timeline
            counters.ret_idx[None] = i_slot_return


@qd.func
def func_advance_step_counters(
    counters: SensorStepCounters,
    timeline_depth: int,
    return_depth: int,
    has_ret_ring: qd.template(),
):
    """Advance device-resident RNG step and ring cursors at the start of a sensor compute graph."""
    for i_b in range(counters.rng_step.shape[0]):
        counters.rng_step[i_b] = counters.rng_step[i_b] + 1
        if i_b == 0:
            counters.tl_idx[None] = (counters.tl_idx[None] + 1) % timeline_depth
            if qd.static(has_ret_ring):
                counters.ret_idx[None] = (counters.ret_idx[None] + 1) % return_depth


@qd.func
def func_apply_field_imperfections(
    i_field: int,
    i_e: int,
    i_b: int,
    rng_seed: int,
    rng_step: int,
    val,
    imp_data: qd.template(),
    eps: float,
    has_rw: qd.template(),
    has_noise: qd.template(),
    has_bias: qd.template(),
    has_res: qd.template(),
):
    """Apply random walk, Gaussian noise, bias, and resolution quantization to one scalar or vector element."""
    v_m = val
    if qd.static(val.is_tensor()):
        if qd.static(has_rw):
            cur_rw_v = imp_data.cur_random_walk[i_e, i_b]
            rw_v = imp_data.random_walk[i_e, i_b]
            for i_c in qd.static(range(val.n)):
                k3_base = (i_field * 0x10000 + i_e * val.n + i_c) << 3
                cur_rw_v[i_c] = cur_rw_v[i_c] + qd_hash_randn(rng_seed, rng_step, i_b, k3_base | 3) * rw_v[i_c]
            imp_data.cur_random_walk[i_e, i_b] = cur_rw_v
            v_m = v_m + cur_rw_v
        if qd.static(has_noise):
            noise_v = imp_data.noise[i_e, i_b]
            for i_c in qd.static(range(val.n)):
                k3_base = (i_field * 0x10000 + i_e * val.n + i_c) << 3
                v_m[i_c] = v_m[i_c] + qd_hash_randn(rng_seed, rng_step, i_b, k3_base | 4) * noise_v[i_c]
        if qd.static(has_bias):
            v_m = v_m + imp_data.bias[i_e, i_b]
        if qd.static(has_res):
            res_v = imp_data.resolution[i_e, i_b]
            for i_c in qd.static(range(val.n)):
                res = res_v[i_c]
                if res > eps:
                    v_m[i_c] = qd.round(v_m[i_c] / res) * res
    else:
        k3_base = (i_field * 0x10000 + i_e) << 3
        if qd.static(has_rw):
            rw_step = qd_hash_randn(rng_seed, rng_step, i_b, k3_base | 3) * imp_data.random_walk[i_e, i_b]
            rw_val = imp_data.cur_random_walk[i_e, i_b] + rw_step
            imp_data.cur_random_walk[i_e, i_b] = rw_val
            v_m = v_m + rw_val
        if qd.static(has_noise):
            v_m = v_m + qd_hash_randn(rng_seed, rng_step, i_b, k3_base | 4) * imp_data.noise[i_e, i_b]
        if qd.static(has_bias):
            v_m = v_m + imp_data.bias[i_e, i_b]
        if qd.static(has_res):
            res = imp_data.resolution[i_e, i_b]
            if res > eps:
                v_m = qd.round(v_m / res) * res
    return v_m


@qd.func
def func_sample_delay_slot(
    i_s: int,
    i_b: int,
    ret_idx: int,
    ret_depth: int,
    rng_seed: int,
    rng_step: int,
    delay_info: SensorDelayInfo,
    has_jitter: qd.template(),
) -> int:
    """Compute the ring-buffer slot index for sensor ``i_s`` after applying configured delay and optional jitter."""
    delay = delay_info.delays_ts[i_s, i_b]
    if qd.static(has_jitter):
        u0 = qd_hash01(rng_seed, rng_step, i_b, (i_s << 3) | 1)
        u1 = qd_hash01(rng_seed, rng_step, i_b, (i_s << 3) | 2)
        delay = int(gs.qd_float(delay) + u0 * delay_info.jitter_ts[i_s, i_b] + u1)
    i_slot = (ret_idx - delay) % ret_depth
    if i_slot < 0:
        i_slot = i_slot + ret_depth
    return i_slot


@qd.func
def func_finalize_float_field(
    i_field: int,
    rng_seed: int,
    gt: qd.Tensor,
    gt_tl: qd.Tensor,
    m_tl: qd.Tensor,
    pipe_state: qd.template(),
    imp_data: qd.template(),
    counters: SensorStepCounters,
    delay_info: SensorDelayInfo,
    eps: float,
    copy_from_gt: qd.template(),
    has_rw: qd.template(),
    has_noise: qd.template(),
    has_bias: qd.template(),
    has_res: qd.template(),
    has_ret_ring: qd.template(),
    is_uniform: qd.template(),
    has_delay: qd.template(),
    has_jitter: qd.template(),
):
    """Fuse timeline sync, readout imperfections, return-ring push, and delay sampling in one pass."""
    for i_e, i_b in qd.ndrange(gt.shape[0], gt.shape[1], axes=qd.static(eoa(gt))):
        rng_step = counters.rng_step[i_b]
        tl_idx = counters.tl_idx[None]
        v_gt = gt[i_e, i_b]
        v_m = v_gt
        if qd.static(copy_from_gt):
            gt_tl[tl_idx, i_e, i_b] = v_gt
            m_tl[tl_idx, i_e, i_b] = v_gt
        else:
            v_gt = gt_tl[tl_idx, i_e, i_b]
            v_m = m_tl[tl_idx, i_e, i_b]
            gt[i_e, i_b] = v_gt
        v_m = func_apply_field_imperfections(
            i_field,
            i_e,
            i_b,
            rng_seed,
            rng_step,
            v_m,
            imp_data,
            eps=eps,
            has_rw=has_rw,
            has_noise=has_noise,
            has_bias=has_bias,
            has_res=has_res,
        )
        pipe_state.intermediate[i_e, i_b] = v_m
        if qd.static(has_ret_ring):
            ret_idx = counters.ret_idx[None]
            ret_depth = pipe_state.m_ring.shape[0]
            pipe_state.gt_ring[ret_idx, i_e, i_b] = v_gt
            pipe_state.m_ring[ret_idx, i_e, i_b] = v_m
            if qd.static(has_delay or has_jitter):
                i_s = i_e
                if qd.static(not is_uniform):
                    i_s = pipe_state.elem_sensor_idx[i_e]
                i_slot = func_sample_delay_slot(
                    i_s, i_b, ret_idx, ret_depth, rng_seed, rng_step, delay_info, has_jitter=has_jitter
                )
                pipe_state.output[i_e, i_b] = pipe_state.m_ring[i_slot, i_e, i_b]
            else:
                pipe_state.output[i_e, i_b] = v_m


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

    An array fetches the context it reads with ``SensorManager.get_context`` in its ``build``, and every array asking
    for the same class gets the one instance SensorManager owns. Reading the resource of an inactive context raises.
    """

    def __init__(self, sim: "Simulator"):
        self._sim = sim
        self._active = False

    @property
    def is_active(self) -> bool:
        return self._active

    @abstractmethod
    def activate(self) -> None:
        """Mark the context active and construct the resource on the first call."""

    @abstractmethod
    def update(self) -> None:
        """Refresh the resource for the current step when active."""

    @abstractmethod
    def reset(self, envs_idx: IndexType | None) -> None:
        """Reset the resource on ``scene.reset()`` when active."""

    @abstractmethod
    def destroy(self) -> None:
        """Release the resources the context holds when the scene is torn down."""


@dataclass
class SensorDescription:
    """Describe one sensor as it was added to a scene: its options and what it is attached to.

    ``anchor`` is None for a static sensor, or an ``Anchor`` describing the entity, link, or other scene target
    the sensor is attached to.
    """

    options: SensorOptions
    anchor: Anchor | None = None


OptionsT = TypeVar("OptionsT", bound="SensorOptions")
ArrayT = TypeVar("ArrayT", bound="SensorArray")
DataT = typing_extensions.TypeVar("DataT", default=torch.Tensor, covariant=True)


class Sensor(BuildableMixin, RBC, Generic[OptionsT, ArrayT]):
    """
    Handle of one sensor: its options, its index among the sensors of its type, and the array of that type.

    Every sensor of a type belongs to one ``SensorArray``, which owns every tensor and runs every kernel over all of
    them at once. The handle only names one of them: ``read`` and every setter delegate to the array with the index.
    Users obtain handles from ``scene.add_sensor(options)``, ``entity.add_sensor(options)`` or
    ``link.add_sensor(options)``.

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

            SensorManager.register_sensor_type(cls._options_cls, cls)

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
        # Scene-wide ordinal insertion index (matches `scene.sensors[sensor.idx] is sensor`, like `Entity.idx`).
        self._idx: int = self._manager.n_sensors
        # Per-array ordinal insertion index (matches `array.sensors[sensor.idx_local] is sensor`, like
        # `Entity.idx_local`).
        self._idx_local: int = self._array.n_sensors
        self._desc: SensorDescription = SensorDescription(
            options=self._options,
            anchor=Anchor.from_target(anchor),
        )

    @property
    def desc(self) -> SensorDescription:
        """The description this sensor was created from."""
        return self._desc

    @property
    def render_context(self) -> ScopedRenderContext | None:
        """The render context of the array this sensor belongs to, set once built."""
        return self._array.render_context

    @property
    def options(self) -> OptionsT:
        """The options this sensor was added with."""
        return self._options

    @property
    def idx(self) -> int:
        """Ordinal index of the sensor in ``scene.sensors``."""
        return self._idx

    @property
    def idx_local(self) -> int:
        """Ordinal index of the sensor in its sensor array (and in ``scene.read_sensors()[sensor_type]``)."""
        return self._idx_local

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

    @gs.assert_built
    def read(self, envs_idx: IndexType | None = None) -> "NamedTuple | torch.Tensor":
        """Read the latest measured data of this sensor, as of the last ``scene.step()``."""
        return self._array.read(self._idx_local, envs_idx, copy=True)

    @gs.assert_built
    def read_ground_truth(self, envs_idx: IndexType | None = None) -> "NamedTuple | torch.Tensor":
        """Read the latest ground-truth data of this sensor, as of the last ``scene.step()``."""
        return self._array.read(self._idx_local, envs_idx, is_ground_truth=True, copy=True)

    @gs.assert_unbuilt
    def start_recording(self, rec_options: "RecorderOptions") -> "Recorder":
        """
        Record the measured data of this sensor at every step, as the recorder options describe.

        To preprocess data before recording, call ``scene.add_recorder`` directly with a custom data function.
        """
        return self._manager.sim.scene.add_recorder(self.read, rec_options)


class SensorArray(CheckpointMixin, TrackableMixin, BuildableMixin, BatchedMixin, RBC, Generic[OptionsT, DataT]):
    """
    Array of every sensor of one type in the scene: it owns their per-field aggregate tensors and steps all of them.

    It relates to its sensors as a solver to its entities. SensorManager constructs it with the sim when the first
    sensor of the type is added, hands it every sensor handle through ``add_sensor``, then drives it like a solver:
    ``build`` resolves each field's aggregate layout and allocates its buffers and rings from all sensors at once,
    ``step`` computes one step of data for all of them, and ``reset`` and ``destroy`` follow the scene.
    """

    # Whether the sensors of this type go through the per-step ring pipeline (caches, delay sampling, transform
    # recurrence, history snapshots). On-read types (cameras) opt out, own their storage, and override `read`.
    has_ring_pipeline: ClassVar[bool] = True

    def __init__(self, sim: "Simulator", manager: "SensorManager"):
        self._sim = sim
        self._manager = manager
        self._sensors: list[Sensor] = []
        self._reset_value: float | torch.Tensor = 0.0
        self._rng_seed: int = 0
        self._needs_metal_sync: bool = False
        self._step_counters: SensorStepCounters | None = None
        self._delay_info: SensorDelayInfo | None = None
        self._pipe_states: tuple[ScalarFieldPipelineState | Vec3FieldPipelineState | None, ...] = ()
        self._ret_bool_states: tuple[BoolFieldPipelineState | None, ...] = ()
        self.render_context: ScopedRenderContext | None = None

    # =============================== registration ===============================

    def add_sensor(self, sensor: Sensor) -> None:
        """Register a sensor handle before the build."""
        options = sensor.options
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

    # =============================== structure helpers ===============================

    @staticmethod
    def _wrap(leaves: tuple[Any, ...], data_cls: type | None) -> Any:
        return leaves[0] if data_cls is None else data_cls(*leaves)

    @staticmethod
    def _unwrap(data: Any) -> tuple[Any, ...]:
        return data if isinstance(data, tuple) else (data,)

    @staticmethod
    def _wrap_timeline(
        rings: tuple[TensorRingBuffer | None, ...], data_cls: type | None
    ) -> TensorRingBuffer | _StructuredTimeline:
        return rings[0] if data_cls is None else _StructuredTimeline(rings, data_cls)

    @staticmethod
    def _copy_leaves(dst: tuple[torch.Tensor | None, ...], src: tuple[torch.Tensor | None, ...]) -> None:
        pairs = [(d, s) for d, s in zip(dst, src) if d is not None and s is not None]
        if len(pairs) > 1:
            dsts, srcs = zip(*pairs)
            torch._foreach_copy_(dsts, srcs)
        elif pairs:
            pairs[0][0].copy_(pairs[0][1])

    # =============================== methods to implement ===============================

    def _get_field_specs(self, sensor: Sensor) -> FieldSpec | tuple[FieldSpec | None, ...]:
        """
        Return the ``FieldSpec`` (or ``DataT`` NamedTuple of ``FieldSpec | None``) describing what ``sensor`` reads.

        Each field carries its own shape, dtype (defaulting to ``gs.tc_float``), and optional packing ``elem_ndim``,
        allowing heterogeneous-dtype structured outputs (such as RGB ``uint8`` alongside ``float`` depth).
        """
        raise NotImplementedError(f"{type(self).__name__} has not implemented `_get_field_specs()`.")

    def _get_intermediate_specs(self, sensor: Sensor) -> FieldSpec | tuple[FieldSpec | None, ...]:
        """
        Return the ``FieldSpec`` (or NamedTuple of ``FieldSpec | None``) of the pipeline-internal intermediate space.

        Defaults to ``_get_field_specs(sensor)``. Override when ``_post_process`` changes field dtype or shape
        (for example ``ContactSensorArray``, which counts contacts in float and thresholds to bool).
        """
        return self._get_field_specs(sensor)

    def _update_cache(self) -> None:
        """
        Compute one step of sensor data into the intermediate caches and timeline rings.

        Must populate ``self._ground_truth_cache`` (for ground-truth reads) and ``self._intermediate_cache`` (for
        measured reads), and write the current step into slot 0 of ``self._ground_truth_timeline`` /
        ``self._measured_timeline`` (which are already rotated before this call).
        """
        raise NotImplementedError(f"{type(self).__name__} has not implemented `_update_cache()`.")

    def _apply_delay(
        self,
        return_ring: TensorRingBuffer | _StructuredTimeline,
        return_cache: DataT,
    ) -> None:
        """
        Sample stale slots of the measured return-space ring into ``return_cache``.

        The default is a zero-order hold (ZOH) at ``delay + jitter`` steps back, with one jitter draw per
        ``(env, sensor)`` shared across every field of that sensor. ZOH is the only dtype-safe default because
        interpolation across slots is undefined for discrete/boolean/uint8 outputs; continuous float sensors wanting
        linear interpolation may override this hook.
        """
        ring_leaves = return_ring.rings if isinstance(return_ring, _StructuredTimeline) else (return_ring,)
        cache_leaves = self._unwrap(return_cache)
        if not self.has_any_delay and not self.has_any_jitter:
            self._copy_leaves(
                cache_leaves,
                tuple(None if r is None else r.at(0, copy=False) for r in ring_leaves),
            )
            return

        assert self._ret_cursor is not None
        cur_idx = self._ret_cursor.idx
        is_env_first = gs.backend == gs.cpu
        use_cached = return_ring is self._measured_return_timeline and return_cache is self._return_cache
        if gs.use_zerocopy and gs.backend == gs.metal:
            torch.mps.synchronize()
        delays_env_first = is_env_first or self._delay_info is None
        delays_v = self.delays_ts if delays_env_first else self.delays_ts.T
        jitter_v = self.jitter_ts if delays_env_first else self.jitter_ts.T
        for i_field, (layout, ring_leaf, cache_leaf) in enumerate(zip(self._return_layouts, ring_leaves, cache_leaves)):
            if ring_leaf is None or cache_leaf is None:
                continue
            if use_cached:
                ring_v = self._m_ret_rings_4d[i_field]
                out_v = self._ret_views_3d[i_field]
                is_view_aliased = True
            else:
                ring_buf = ring_leaf.buffer
                out_buf = cache_leaf
                # Metal kernels accept uint8 rather than 1-byte torch.bool when a custom plugin uses torch.bool
                if gs.backend == gs.metal and ring_buf.dtype == torch.bool:
                    ring_buf = ring_buf.view(torch.uint8)
                    out_buf = out_buf.view(torch.uint8)
                ring_v = _view_4d_contiguous(ring_buf, is_env_first)
                out_v = _view_3d_contiguous(out_buf, is_env_first)
                is_view_aliased = out_v.data_ptr() == out_buf.data_ptr()
            _kernel_apply_delay(
                cur_idx,
                self._rng_seed,
                self._step_counters.rng_step,
                ring_v,
                out_v,
                delays_v,
                jitter_v,
                layout.elem_sensor_idx,
                is_env_first=is_env_first,
                delays_env_first=delays_env_first,
                is_uniform=layout.is_uniform,
                has_jitter=self.has_any_jitter,
            )
            if not is_view_aliased:
                src = out_v if is_env_first else out_v.transpose(0, 1)
                out_buf.copy_(src.reshape(out_buf.shape))
        if gs.use_zerocopy and gs.backend == gs.metal:
            qd.sync()

    def _post_process(
        self,
        data: Any,
        timeline: TensorRingBuffer | _StructuredTimeline,
        *,
        is_measured: bool,
    ) -> DataT:
        """
        Project from intermediate space to return space. Called once per branch per step.

        ``timeline`` is the return-space ring, rotated AFTER this call returns, so ``timeline.at(0)`` holds the
        previous step's output (useful for Schmitt-trigger hysteresis or latched discrete state). ``is_measured``
        names the branch. Override ``_get_intermediate_specs`` whenever the intermediate dtype or shape differs
        from ``_get_field_specs``.
        """
        return data

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        """
        Create or update the debug markers of all ``draw_debug=True`` sensors in this array.

        ``markers`` is empty on the first call (create and return the tuple of ``Shape`` markers) and holds the
        previously returned tuple on subsequent calls (update buffers in place for ``envs_idx``). ``envs_idx`` is a
        1-D device tensor when ``n_envs > 0``, or ``None`` when ``n_envs == 0`` (update the single row).
        """
        raise NotImplementedError(f"{type(self).__name__} draws no marker.")

    # =============================== lifecycle ===============================

    def _build_field_storage(
        self,
    ) -> (
        tuple[
            tuple[qd.Tensor | None, ...],
            tuple[qd.Tensor | None, ...],
            tuple[qd.Tensor | None, ...],
        ]
        | None
    ):
        """Optionally build the sensor type's declarative ``Data`` struct and return its per-field ``qd.Tensor`` leaves.

        Returns ``(gt_leaves, gt_tl_leaves, m_tl_leaves)`` aligned with ``self._intermediate_layouts``, or ``None`` for
        arrays whose caches and timeline rings stay plain Torch.
        """
        return None

    @staticmethod
    def _wrap_field_view(
        raw: qd.Tensor | None, layout: _FieldLayout, n_envs: int, depth: int | None = None
    ) -> torch.Tensor | None:
        if raw is not None and gs.use_zerocopy:
            view = qd_to_torch(raw, transpose=True, copy=False)
            if depth is not None:
                view = view.transpose(0, 1)
            expected_ndim = (3 if depth is not None else 2) + len(layout.elem_shape)
            if view.ndim < expected_ndim:
                view = view.unsqueeze(-1)
            return view
        return _alloc_field_tensor(layout, n_envs, depth)

    @gs.assert_unbuilt
    def build(self, n_envs: int) -> None:
        """Resolve field layouts in insertion order and allocate buffers, rings, and delay tables."""
        super().build(n_envs)
        self._dt = self._sim.dt
        self.changelog = ChangeLog(self.n_envs_)

        # Keep sensors in insertion order; record per-entity index groups as a contiguous slice whenever possible.
        entity_sensor_lists: dict[int, list[int]] = {}
        for i_s, sensor in enumerate(self._sensors):
            sensor._is_built = True
            entity_sensor_lists.setdefault(sensor.entity_idx, []).append(i_s)
        self._entity_sensors_idx: dict[int, slice | list[int]] = {
            e_idx: (slice(indices[0], indices[-1] + 1) if len(indices) == indices[-1] - indices[0] + 1 else indices)
            for e_idx, indices in entity_sensor_lists.items()
        }
        self._debug_sensors_idx: list[int] = [
            i_s for i_s, sensor in enumerate(self._sensors) if sensor.options.draw_debug
        ]
        self.render_context = self._sim.render_context.register(self, is_empty=not self._debug_sensors_idx)

        if not self.has_ring_pipeline:
            return

        self.history_lengths: list[int] = [sensor.options.history_length for sensor in self._sensors]
        raw_ret_specs = [self._get_field_specs(sensor) for sensor in self._sensors]
        raw_int_specs = [self._get_intermediate_specs(sensor) for sensor in self._sensors]
        self._ret_data_cls: type | None = None if isinstance(raw_ret_specs[0], FieldSpec) else type(raw_ret_specs[0])
        self._int_data_cls: type | None = None if isinstance(raw_int_specs[0], FieldSpec) else type(raw_int_specs[0])
        self._return_layouts: tuple[_FieldLayout, ...] = _resolve_field_layouts(
            self._sensors,
            [(specs,) if self._ret_data_cls is None else specs for specs in raw_ret_specs],
        )
        self._intermediate_layouts: tuple[_FieldLayout, ...] = _resolve_field_layouts(
            self._sensors,
            [(specs,) if self._int_data_cls is None else specs for specs in raw_int_specs],
        )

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
            # without that slot, `at()` wraps modulo the depth and returns the newest frame as the oldest.
            delay_depth = max(delay_depth, delay_ts + (2 if options.delay > 0.0 else 1))

        n_envs_ = self.n_envs_
        delays_cpu = np.broadcast_to(np.array(delays_ts, dtype=gs.np_int)[:, None], (self.n_sensors, n_envs_))
        jitter_cpu = np.broadcast_to(np.array(jitter_ts, dtype=gs.np_float)[:, None], (self.n_sensors, n_envs_))
        if gs.use_zerocopy:
            self._delay_info = SensorDelayInfo(sizes={SENSORS: self.n_sensors, ENVS: n_envs_})
            self._delay_info.delays_ts.from_numpy(np.ascontiguousarray(delays_cpu))
            self._delay_info.jitter_ts.from_numpy(np.ascontiguousarray(jitter_cpu))
            self.delays_ts = qd_to_torch(self._delay_info.delays_ts, transpose=True, copy=False)
            self.jitter_ts = qd_to_torch(self._delay_info.jitter_ts, transpose=True, copy=False)
        else:
            self.delays_ts = torch.stack([torch.as_tensor(delays_ts, dtype=gs.tc_int, device=gs.device)] * n_envs_)
            self.jitter_ts = torch.stack([torch.as_tensor(jitter_ts, dtype=gs.tc_float, device=gs.device)] * n_envs_)
        # Python flags gate per-step delay/jitter work on the host without a GPU-syncing reduction.
        self.has_any_delay = any(delay > 0 for delay in delays_ts)
        self.has_any_jitter = any(jitter > gs.EPS for jitter in jitter_ts)

        # Intermediate working caches and paired timeline rings, backed by Data structs under zero-copy (so built-in
        # sensors can run inside a single Quadrants compute graph) and env-last Torch tensors otherwise.
        max_history = max(self.history_lengths, default=0)
        self._tl_depth = max(2, max_history)
        self._tl_cursor = RingCursor()
        is_post_process_overridden = type(self)._post_process is not SensorArray._post_process
        has_ret_rings = delay_depth > 1 or max_history > 0 or is_post_process_overridden
        self._ret_depth = max(delay_depth, max_history, 2 if is_post_process_overridden else 1) if has_ret_rings else 0
        self._ret_cursor: RingCursor | None = RingCursor() if has_ret_rings else None
        self._step_counters = SensorStepCounters(sizes={ENVS: n_envs_})
        n_int_fields = len(self._intermediate_layouts)
        qd_storage = self._build_field_storage()
        if qd_storage is None:
            self._gt_raws: tuple[qd.Tensor | None, ...] = (None,) * n_int_fields
            self._gt_tl_raws: tuple[qd.Tensor | None, ...] = (None,) * n_int_fields
            self._m_tl_raws: tuple[qd.Tensor | None, ...] = (None,) * n_int_fields
        else:
            self._gt_raws, self._gt_tl_raws, self._m_tl_raws = qd_storage

        pipe_states: list[ScalarFieldPipelineState | Vec3FieldPipelineState | None] = []
        gt_qd_list: list[qd.Tensor | None] = []
        gt_tl_qd_list: list[qd.Tensor | None] = []
        m_tl_qd_list: list[qd.Tensor | None] = []
        int_leaves_list: list[torch.Tensor | None] = []
        same_ret_schema = self._ret_data_cls is self._int_data_cls and len(self._return_layouts) == n_int_fields
        same_ret_field = tuple(
            same_ret_schema
            and lay.dtype == ret.dtype
            and lay.elem_shape == ret.elem_shape
            and lay.sensor_slices == ret.sensor_slices
            for lay, ret in zip(self._intermediate_layouts, self._return_layouts)
        )
        for k, lay in enumerate(self._intermediate_layouts):
            gt_raw, gt_tl_raw, m_tl_raw = self._gt_raws[k], self._gt_tl_raws[k], self._m_tl_raws[k]
            pipe_cls = (
                ScalarFieldPipelineState
                if lay.dtype == gs.tc_float and lay.elem_shape in ((), (1,))
                else Vec3FieldPipelineState
                if lay.dtype == gs.tc_float and lay.elem_shape == (3,)
                else None
            )
            if gs.use_zerocopy and lay.total_count > 0 and pipe_cls is not None:
                use_ret_on_pipe = has_ret_rings and same_ret_field[k]
                unused = {
                    pipe_cls.ground_truth: gt_raw is not None,
                    pipe_cls.gt_tl: gt_tl_raw is not None,
                    pipe_cls.m_tl: m_tl_raw is not None,
                    pipe_cls.output: not use_ret_on_pipe,
                    pipe_cls.gt_ring: not use_ret_on_pipe,
                    pipe_cls.m_ring: not use_ret_on_pipe,
                    pipe_cls.elem_sensor_idx: (not use_ret_on_pipe) or lay.is_uniform,
                }
                sizes = {ELEMS: lay.total_count, ENVS: n_envs_}
                if gt_tl_raw is None or m_tl_raw is None:
                    sizes[TIMELINE_DEPTH] = self._tl_depth
                if use_ret_on_pipe:
                    sizes[RETURN_DEPTH] = self._ret_depth
                pipe = pipe_cls(sizes=sizes, unused=unused)
                if use_ret_on_pipe and not lay.is_uniform:
                    qd_from_torch(pipe.elem_sensor_idx, lay.elem_sensor_idx)
                pipe_states.append(pipe)
                gt_qd_list.append(pipe.ground_truth if gt_raw is None else gt_raw)
                gt_tl_qd_list.append(pipe.gt_tl if gt_tl_raw is None else gt_tl_raw)
                m_tl_qd_list.append(pipe.m_tl if m_tl_raw is None else m_tl_raw)
                int_leaves_list.append(self._wrap_field_view(pipe.intermediate, lay, n_envs_))
            else:
                pipe_states.append(None)
                gt_qd_list.append(gt_raw)
                gt_tl_qd_list.append(gt_tl_raw)
                m_tl_qd_list.append(m_tl_raw)
                int_leaves_list.append(_alloc_field_tensor(lay, n_envs_))

        self._pipe_states = tuple(pipe_states)
        self._gt_qd = tuple(gt_qd_list)
        self._gt_tl_qd = tuple(gt_tl_qd_list)
        self._m_tl_qd = tuple(m_tl_qd_list)
        self._has_any_qd_gt: bool = any(raw is not None for raw in self._gt_raws)
        self._has_any_qd_storage: bool = any(
            raw is not None for raws in (self._gt_raws, self._gt_tl_raws, self._m_tl_raws) for raw in raws
        )
        self._gt_leaves = tuple(
            self._wrap_field_view(raw, lay, n_envs_) for raw, lay in zip(self._gt_qd, self._intermediate_layouts)
        )
        self._int_leaves = tuple(int_leaves_list)
        gt_tl_views = tuple(
            self._wrap_field_view(raw, lay, n_envs_, self._tl_depth)
            for raw, lay in zip(self._gt_tl_qd, self._intermediate_layouts)
        )
        m_tl_views = tuple(
            self._wrap_field_view(raw, lay, n_envs_, self._tl_depth)
            for raw, lay in zip(self._m_tl_qd, self._intermediate_layouts)
        )
        self._gt_tl_rings = tuple(
            None if v is None else TensorRingBuffer(v, cursor=self._tl_cursor) for v in gt_tl_views
        )
        self._m_tl_rings = tuple(None if v is None else TensorRingBuffer(v, cursor=self._tl_cursor) for v in m_tl_views)
        self._ground_truth_cache = self._wrap(self._gt_leaves, self._int_data_cls)
        self._intermediate_cache = self._wrap(self._int_leaves, self._int_data_cls)
        self._measured_timeline = self._wrap_timeline(self._m_tl_rings, self._int_data_cls)
        self._ground_truth_timeline = self._wrap_timeline(self._gt_tl_rings, self._int_data_cls)

        # Return-space rings and cache: allocated only when delay, history, or an overridden `_post_process` needs
        # them; otherwise `_ret_leaves` aliases `_int_leaves` directly with zero extra memory or copies.
        ret_bool_states: list[BoolFieldPipelineState | None] = []
        if has_ret_rings:
            gt_ret_views_list: list[torch.Tensor | None] = []
            m_ret_views_list: list[torch.Tensor | None] = []
            ret_leaves_list: list[torch.Tensor | None] = []
            for k, lay in enumerate(self._return_layouts):
                pipe = self._pipe_states[k] if same_ret_field[k] else None
                if pipe is not None:
                    ret_bool_states.append(None)
                    gt_ret_views_list.append(self._wrap_field_view(pipe.gt_ring, lay, n_envs_, self._ret_depth))
                    m_ret_views_list.append(self._wrap_field_view(pipe.m_ring, lay, n_envs_, self._ret_depth))
                    ret_leaves_list.append(self._wrap_field_view(pipe.output, lay, n_envs_))
                elif (
                    gs.use_zerocopy and lay.total_count > 0 and lay.dtype == gs.tc_bool and lay.elem_shape in ((), (1,))
                ):
                    bpipe = BoolFieldPipelineState(
                        sizes={ELEMS: lay.total_count, ENVS: n_envs_, RETURN_DEPTH: self._ret_depth},
                        unused={BoolFieldPipelineState.elem_sensor_idx: lay.is_uniform},
                    )
                    if not lay.is_uniform:
                        qd_from_torch(bpipe.elem_sensor_idx, lay.elem_sensor_idx)
                    ret_bool_states.append(bpipe)
                    gt_ret_views_list.append(self._wrap_field_view(bpipe.gt_ring, lay, n_envs_, self._ret_depth))
                    m_ret_views_list.append(self._wrap_field_view(bpipe.m_ring, lay, n_envs_, self._ret_depth))
                    ret_leaves_list.append(self._wrap_field_view(bpipe.output, lay, n_envs_))
                else:
                    ret_bool_states.append(None)
                    gt_ret_views_list.append(_alloc_field_tensor(lay, n_envs_, self._ret_depth))
                    m_ret_views_list.append(_alloc_field_tensor(lay, n_envs_, self._ret_depth))
                    ret_leaves_list.append(_alloc_field_tensor(lay, n_envs_))
            self._ret_leaves = tuple(ret_leaves_list)
            self._gt_ret_rings: tuple[TensorRingBuffer | None, ...] | None = tuple(
                None if v is None else TensorRingBuffer(v, cursor=self._ret_cursor) for v in gt_ret_views_list
            )
            self._m_ret_rings: tuple[TensorRingBuffer | None, ...] | None = tuple(
                None if v is None else TensorRingBuffer(v, cursor=self._ret_cursor) for v in m_ret_views_list
            )
            self._ground_truth_return_timeline: TensorRingBuffer | _StructuredTimeline | None = self._wrap_timeline(
                self._gt_ret_rings, self._ret_data_cls
            )
            self._measured_return_timeline: TensorRingBuffer | _StructuredTimeline | None = self._wrap_timeline(
                self._m_ret_rings, self._ret_data_cls
            )
            self._return_cache: DataT = self._wrap(self._ret_leaves, self._ret_data_cls)
        else:
            self._gt_ret_rings = None
            self._m_ret_rings = None
            self._ground_truth_return_timeline = None
            self._measured_return_timeline = None
            self._ret_leaves = self._int_leaves
            self._return_cache = self._intermediate_cache
        self._ret_bool_states = tuple(ret_bool_states)
        is_env_first = gs.backend == gs.cpu
        self._int_views_3d = tuple(
            None if leaf is None else _view_3d_contiguous(leaf, is_env_first) for leaf in self._int_leaves
        )
        if self._m_ret_rings is not None:
            self._m_ret_rings_4d: tuple[torch.Tensor | None, ...] = tuple(
                None
                if r is None
                else _view_4d_contiguous(
                    r.buffer.view(torch.uint8) if gs.backend == gs.metal and r.buffer.dtype == torch.bool else r.buffer,
                    is_env_first,
                )
                for r in self._m_ret_rings
            )
            self._ret_views_3d: tuple[torch.Tensor | None, ...] = tuple(
                None
                if leaf is None
                else _view_3d_contiguous(
                    leaf.view(torch.uint8) if gs.backend == gs.metal and leaf.dtype == torch.bool else leaf,
                    is_env_first,
                )
                for leaf in self._ret_leaves
            )
        else:
            self._m_ret_rings_4d = ()
            self._ret_views_3d = ()
        self._history_idx = torch.arange(max_history, device=gs.device, dtype=torch.int32)
        self._rng_seed = int(torch.randint(0, 2**31 - 1, (), dtype=torch.int64).item())
        self._step_counters.rng_step.fill(0)
        self._sync_step_counters_to_device()

    def _iter_field_items(
        self,
        prefix: str,
        kind: DataKind,
        view_leaves: tuple[torch.Tensor | None, ...],
        data_cls: type | None,
        *,
        is_ring: bool = False,
    ) -> Iterator[DataItem]:
        names = data_cls._fields if data_cls is not None else ("",)
        for field_name, view_leaf in zip(names, view_leaves):
            if view_leaf is None:
                continue
            item_name = f"{prefix}.{field_name}" if field_name else prefix
            yield ArrayItem(item_name, kind, view_leaf, envs_axis=1 if is_ring else 0)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield every array and scalar of the sensor array for checkpoints and trajectories."""
        if not self.has_ring_pipeline:
            return
        yield ScalarItem("rng_seed", DataKind.INFO, self, "_rng_seed")
        yield ArrayItem("rng_step", DataKind.STATE, self._step_counters.rng_step, envs_axis=0)
        yield ArrayItem("delays_ts", DataKind.CONSTANT, self.delays_ts, envs_axis=0)
        yield ArrayItem("jitter_ts", DataKind.INFO, self.jitter_ts, envs_axis=0)
        yield ScalarItem("has_any_jitter", DataKind.INFO, self, "has_any_jitter")
        yield from self._iter_field_items("ground_truth_cache", DataKind.STATE, self._gt_leaves, self._int_data_cls)
        # When return rings exist, `_int_leaves` is overwritten every step and never read across steps (pure SCRATCH).
        int_kind = DataKind.SCRATCH if self._m_ret_rings is not None else DataKind.STATE
        yield from self._iter_field_items("intermediate_cache", int_kind, self._int_leaves, self._int_data_cls)
        yield from self._iter_field_items(
            "ground_truth_timeline",
            DataKind.STATE,
            tuple(None if r is None else r.buffer for r in self._gt_tl_rings),
            self._int_data_cls,
            is_ring=True,
        )
        yield from self._iter_field_items(
            "measured_timeline",
            DataKind.STATE,
            tuple(None if r is None else r.buffer for r in self._m_tl_rings),
            self._int_data_cls,
            is_ring=True,
        )
        yield ScalarItem("timeline_cursor", DataKind.STATE, self._tl_cursor, "idx")
        if self._m_ret_rings is not None:
            yield from self._iter_field_items(
                "ground_truth_return_timeline",
                DataKind.STATE,
                tuple(None if r is None else r.buffer for r in self._gt_ret_rings),
                self._ret_data_cls,
                is_ring=True,
            )
            yield from self._iter_field_items(
                "measured_return_timeline",
                DataKind.STATE,
                tuple(None if r is None else r.buffer for r in self._m_ret_rings),
                self._ret_data_cls,
                is_ring=True,
            )
            yield from self._iter_field_items("return_cache", DataKind.STATE, self._ret_leaves, self._ret_data_cls)
            assert self._ret_cursor is not None
            yield ScalarItem("return_timeline_cursor", DataKind.STATE, self._ret_cursor, "idx")

    def _sync_metal_after_graph(self) -> None:
        if self._needs_metal_sync:
            qd.sync()
            self._needs_metal_sync = False

    def _sync_step_counters_to_device(self, *, advance_rng: bool = False) -> None:
        return_slot_idx = -1 if self._ret_cursor is None else self._ret_cursor.idx
        _kernel_set_step_counters(self._tl_cursor.idx, return_slot_idx, self._step_counters, advance_rng)

    def _advance_host_counters(self) -> None:
        self._tl_cursor.idx = (self._tl_cursor.idx + 1) % self._tl_depth
        if self._ret_cursor is not None:
            self._ret_cursor.idx = (self._ret_cursor.idx + 1) % self._ret_depth

    def _finish_graph_step(self) -> None:
        self._advance_host_counters()
        if gs.backend == gs.metal:
            self._needs_metal_sync = True
        self.changelog.commit()

    @property
    def _can_use_qd_graph(self) -> bool:
        return (
            bool(gs.use_zerocopy)
            and self._step_counters is not None
            and self._delay_info is not None
            and all(
                p is not None or lay.total_count == 0 for p, lay in zip(self._pipe_states, self._intermediate_layouts)
            )
        )

    def load_checkpoint(
        self,
        checkpoint: "SystemCheckpoint",
        *,
        boundary_only: bool = False,
        envs_idx: IndexType | None = None,
    ) -> list[DataItem]:
        self._sync_metal_after_graph()
        if boundary_only and envs_idx is not None and self.has_ring_pipeline:
            # Each pair of rings shares a cursor across environments. Move the saved slots into the live order
            # so that restoring one environment leaves the others at their current delay.
            arrays = checkpoint.arrays
            for timeline, cursor, depth in (
                ("timeline", self._tl_cursor, self._tl_depth),
                ("return_timeline", self._ret_cursor, self._ret_depth),
            ):
                if cursor is None:
                    continue
                shift = (cursor.idx - arrays[f"{timeline}_cursor"].item()) % depth
                if shift:
                    if arrays is checkpoint.arrays:
                        arrays = arrays.copy()
                    prefixes = (f"ground_truth_{timeline}", f"measured_{timeline}")
                    for name, array in arrays.items():
                        if name.startswith(prefixes):
                            arrays[name] = torch.roll(array, shifts=shift, dims=0)
            if arrays is not checkpoint.arrays:
                checkpoint = replace(checkpoint, arrays=arrays)
        items = super().load_checkpoint(checkpoint, boundary_only=boundary_only, envs_idx=envs_idx)
        if self.has_ring_pipeline:
            # A restore with zero-copy disabled may be followed by a step using the device cursors
            self._sync_step_counters_to_device()
            if not gs.use_zerocopy and self._has_any_qd_storage:
                for raw, view in zip(self._gt_raws, self._gt_leaves):
                    if raw is not None and view is not None:
                        src = view.squeeze(-1) if view.ndim > len(raw.shape) else view
                        qd_from_torch(raw, src.transpose(0, 1).contiguous())
                for raws, rings in ((self._gt_tl_raws, self._gt_tl_rings), (self._m_tl_raws, self._m_tl_rings)):
                    for raw, ring in zip(raws, rings):
                        if raw is not None and ring is not None:
                            src = ring.buffer.squeeze(-1) if ring.buffer.ndim > len(raw.shape) else ring.buffer
                            qd_from_torch(raw, src.transpose(1, 2).contiguous())
        if not boundary_only:
            self.changelog.commit()
        return items

    def step(self) -> None:
        """Advance the sensors of this type by one simulation step."""
        if self.has_ring_pipeline:
            # Timeline rings rotate before `_update_cache` so slot 0 is a fresh write slot and slot 1 holds the previous
            # step for `_apply_transform` recurrence. Both rings share their cursor, so one rotation advances both.
            self._tl_cursor.idx = (self._tl_cursor.idx + 1) % self._tl_depth
            self._sync_step_counters_to_device(advance_rng=True)
            self._update_cache()
            if self._m_ret_rings is not None:
                # Return-space rings rotate AFTER `_post_process` so `timeline.at(0)` holds the previous step's
                # finished output (useful for Schmitt-trigger latches or discrete state).
                measured_projected = self._post_process(
                    self._intermediate_cache, self._measured_return_timeline, is_measured=True
                )
                ground_truth_projected = self._post_process(
                    self._ground_truth_cache, self._ground_truth_return_timeline, is_measured=False
                )
                assert self._ret_cursor is not None
                self._ret_cursor.idx = (self._ret_cursor.idx + 1) % self._ret_depth
                self._copy_leaves(
                    tuple(None if r is None else r.at(0, copy=False) for r in self._m_ret_rings),
                    self._unwrap(measured_projected),
                )
                self._copy_leaves(
                    tuple(None if r is None else r.at(0, copy=False) for r in self._gt_ret_rings),
                    self._unwrap(ground_truth_projected),
                )
                self._apply_delay(self._measured_return_timeline, self._return_cache)
        # The readings sample the sensors as they stand (see 'Shape.invalidated_by')
        self.changelog.commit()

    def _resolve_sensors_idx(self, sensors_idx: IndexType | None) -> tuple[int, ...]:
        """Resolve ``sensors_idx`` to a tuple of validated sensor indices in ``[0, n_sensors)``."""
        n_sensors = self.n_sensors
        if sensors_idx is None:
            return tuple(range(n_sensors))
        if isinstance(sensors_idx, (int, np.integer)):
            idx = int(sensors_idx)
            if not -n_sensors <= idx < n_sensors:
                gs.raise_exception(f"`sensors_idx` out of range: {idx} not in [{-n_sensors}, {n_sensors}).")
            return (idx % n_sensors,)
        if isinstance(sensors_idx, slice):
            return tuple(range(*sensors_idx.indices(n_sensors)))
        idx_np = tensor_to_array(sensors_idx) if isinstance(sensors_idx, torch.Tensor) else np.asarray(sensors_idx)
        if idx_np.size == 0:
            return ()
        try:
            return tuple(np.atleast_1d(np.arange(n_sensors)[idx_np]).tolist())
        except IndexError as e:
            gs.raise_exception_from(f"`sensors_idx` out of range for {n_sensors} sensors.", e)

    def entity_sensors_idx(self, entity_idx: int) -> slice | list[int] | None:
        """Return the sensor indices attached to ``entity_idx`` (``-1`` for static), or ``None``."""
        return self._entity_sensors_idx.get(-1 if entity_idx < 0 else entity_idx)

    def reset(self, envs_idx: IndexType | None = None) -> None:
        """Reset the sensors of the type in the given environments, clearing every cache and ring."""
        self._sync_metal_after_graph()
        self._check_envs_idx(envs_idx)
        self._fill_caches(envs_idx, self._reset_value)

    def _fill_qd_field(self, target: qd.Tensor, envs_idx: IndexType | None, value: float | torch.Tensor) -> None:
        """Fill a per-environment Quadrants field through its zero-copy view or a kernel."""
        if gs.use_zerocopy:
            view = qd_to_torch(target, transpose=True, copy=False)
            assign_indexed_tensor(view, indices_to_mask(envs_idx), value)
            return
        envs_idx_san = self.sanitize_envs_idx(envs_idx)
        if isinstance(value, torch.Tensor):
            _kernel_fill_field_per_elem(envs_idx_san, value.contiguous(), target)
        else:
            _kernel_fill_field_scalar(envs_idx_san, float(value), target)

    def _fill_qd_ring(self, target: qd.Tensor, envs_idx: IndexType | None, value: float | torch.Tensor) -> None:
        """Fill a per-environment Quadrants ring through its zero-copy view or a kernel."""
        if gs.use_zerocopy:
            view = qd_to_torch(target, transpose=True, copy=False).transpose(0, 1)
            assign_indexed_tensor(view, indices_to_mask(None, envs_idx), value)
            return
        envs_idx_san = self.sanitize_envs_idx(envs_idx)
        if isinstance(value, torch.Tensor):
            _kernel_fill_ring_per_elem(envs_idx_san, value.contiguous(), target)
        else:
            _kernel_fill_ring_scalar(envs_idx_san, float(value), target)

    def _fill_caches(self, envs_idx: IndexType | None, value: float | torch.Tensor) -> None:
        """Fill every cache and ring of the given environments with a value, broadcast against the elements."""
        if not self.has_ring_pipeline:
            return
        envs_mask = indices_to_mask(envs_idx)
        ring_mask = indices_to_mask(None, envs_idx)
        for leaves in (
            self._gt_leaves,
            self._int_leaves,
            *((self._ret_leaves,) if self._m_ret_rings is not None else ()),
        ):
            for leaf in leaves:
                if leaf is not None:
                    leaf[envs_mask] = value
        for rings in (self._gt_tl_rings, self._m_tl_rings, self._gt_ret_rings, self._m_ret_rings):
            if rings is not None:
                for leaf_ring in rings:
                    if leaf_ring is not None:
                        leaf_ring.buffer[ring_mask] = value
        if (
            self._has_any_qd_storage
            or any(p is not None for p in self._pipe_states)
            or any(p is not None for p in self._ret_bool_states)
        ):
            if gs.use_zerocopy:
                if gs.backend == gs.metal:
                    torch.mps.synchronize()
            elif self._has_any_qd_storage:
                for raw in self._gt_raws:
                    if raw is not None:
                        self._fill_qd_field(raw, envs_idx, value)
                for raw_rings in (self._gt_tl_raws, self._m_tl_raws):
                    for raw in raw_rings:
                        if raw is not None:
                            self._fill_qd_ring(raw, envs_idx, value)

    def destroy(self) -> None:
        """Release the resources of the type when the scene is destroyed."""
        self._is_built = False
        for sensor in self._sensors:
            sensor.destroy()

    # =============================== reads and writes ===============================

    def read(
        self,
        sensors_idx: IndexType | None = None,
        envs_idx: IndexType | None = None,
        *,
        is_ground_truth: bool = False,
        copy: bool | None = True,
    ) -> DataT:
        """
        Read the latest data of the selected sensors, structured as ``DataT``.

        Parameters
        ----------
        sensors_idx : IndexType | None, optional
            Sensor selection in ``[0, n_sensors)`` (all sensors when ``None``). An integer returns that sensor's
            reading with shape ``([B,] [history,] *sensor_shape)`` per field; any other selection returns the
            aggregate with shape ``([B,] [history,] count, *elem_shape)`` per field. Defaults to ``None``.
        envs_idx : IndexType | None, optional
            Environment selection for parallelized scenes (all environments when ``None``). Defaults to ``None``.
        is_ground_truth : bool, optional
            Whether to read the noiseless, delay-free ground-truth branch. Defaults to ``False``.
        copy : bool | None, optional
            ``True`` always returns fresh tensors, ``None`` returns a view when zero-copy allows it, and ``False``
            raises if allocation is required. Defaults to ``True``.
        """
        self._sync_metal_after_graph()
        self._check_envs_idx(envs_idx)
        is_scalar = isinstance(sensors_idx, (int, np.integer))
        # Uniform arrays without history pass a 1-D device tensor straight to `indices_to_mask` (zero GPU syncs,
        # matching solver getters; out-of-range GPU tensor indices are unchecked by design, see `indices_to_mask`).
        if (
            isinstance(sensors_idx, torch.Tensor)
            and sensors_idx.ndim == 1
            and all(layout.is_uniform for layout in self._return_layouts if layout.total_count > 0)
            and not any(self.history_lengths)
        ):
            resolved: tuple[int, ...] | None = None
            history_length = 0
        else:
            resolved = self._resolve_sensors_idx(sensors_idx)
            history_length = (
                self.history_lengths[resolved[0]]
                if is_scalar
                else max((self.history_lengths[i] for i in resolved), default=0)
            )
        ret_leaves = (
            self._ret_leaves
            if not is_ground_truth
            else (
                tuple(None if r is None else r.at(0, copy=False) for r in self._gt_ret_rings)
                if self._gt_ret_rings is not None
                else self._gt_leaves
            )
        )
        # History reads source from the return-space ring (post-hardware-imperfections), never the intermediate ring.
        ring_leaves = (
            (self._gt_ret_rings if is_ground_truth else self._m_ret_rings)
            if history_length > 0
            else (None,) * len(self._return_layouts)
        )
        out_leaves: list[torch.Tensor | None] = []
        for layout, ret_leaf, ring_leaf in zip(self._return_layouts, ret_leaves, ring_leaves):
            if layout.total_count == 0:
                out_leaves.append(None)
                continue
            if resolved is None:
                elem_sel: Any = sensors_idx
                shape = None
            elif is_scalar:
                i_s = resolved[0]
                elem_sel = layout.sensor_slices[i_s]
                shape = layout.sensor_shapes[i_s]
                if elem_sel is None or shape is None:
                    out_leaves.append(None)
                    continue
            elif sensors_idx is None:
                elem_sel = slice(None)
                shape = None
            else:
                elem_sel, _ = _select_layout_elems(layout, resolved)
                if elem_sel is None:
                    out_leaves.append(None)
                    continue
                shape = None

            if history_length > 0:
                if copy is False:
                    gs.raise_exception("Allocating memory is necessary but 'copy=False'.")
                hist = ring_leaf.at(self._history_idx[:history_length]).transpose(0, 1)
                # Two index tensors around the history slice would move their broadcast dimension to the front, ahead of
                # the history axis, so the environments and the elements are selected one after the other.
                leaf = hist[indices_to_mask(envs_idx, boolean_mask=False)]
                leaf = leaf[indices_to_mask(None, None, elem_sel, boolean_mask=False)]
                if is_scalar:
                    leaf = leaf.reshape((leaf.shape[0], history_length, *shape))
            else:
                if envs_idx is None and isinstance(elem_sel, slice):
                    leaf = ret_leaf[:, elem_sel]
                    if is_scalar:
                        leaf = leaf.reshape((leaf.shape[0], *shape))
                    if copy is True:
                        leaf = leaf.clone()
                else:
                    mask = indices_to_mask(envs_idx, elem_sel, boolean_mask=False, allow_fancy=copy is not False)
                    leaf = ret_leaf[mask]
                    if is_scalar:
                        leaf = leaf.reshape((leaf.shape[0], *shape))
                    if copy is True and not any(isinstance(entry, torch.Tensor) for entry in mask):
                        leaf = leaf.clone()
            if self.n_envs == 0:
                leaf = leaf[0]
            out_leaves.append(leaf)
        return self._wrap(tuple(out_leaves), self._ret_data_cls)

    def _sanitize_field_indices(
        self, n_items: int, items_idx: IndexType | None, envs_idx: IndexType | None
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Sanitize item and environment selections for non-zero-copy kernel fallbacks."""
        is_scalar_item = isinstance(items_idx, (int, np.integer))
        if is_scalar_item:
            idx = int(items_idx)
            if not -n_items <= idx < n_items:
                gs.raise_exception(f"`sensors_idx` out of range: {items_idx} not in [{-n_items}, {n_items}).")
            items_idx_san = torch.tensor([idx % n_items], dtype=gs.tc_int, device=gs.device)
        else:
            items_idx_san = sanitize_index(items_idx, -1, n_items, 0, "sensors_idx")
        return items_idx_san, self.sanitize_envs_idx(envs_idx), is_scalar_item

    @staticmethod
    def _write_torch_field(
        value: LaxFArrayType,
        target: torch.Tensor,
        items_idx: IndexType | None,
        envs_idx: IndexType | None,
    ) -> None:
        """Write into a per-environment batch-first Torch tensor or zero-copy view."""
        n_items = target.shape[1]
        n_trailing = target.ndim - 2
        is_scalar_env = isinstance(envs_idx, (int, np.integer))
        is_scalar_item = isinstance(items_idx, (int, np.integer))
        if is_scalar_item and not -n_items <= int(items_idx) < n_items:
            gs.raise_exception(f"`sensors_idx` out of range: {items_idx} not in [{-n_items}, {n_items}).")
        dim_names = (
            *(() if is_scalar_env else ("envs_idx",)),
            *(() if is_scalar_item else ("sensors_idx",)),
            *("" for _ in range(n_trailing)),
        )
        assign_indexed_tensor(target, indices_to_mask(envs_idx, items_idx, keepdim=False), value, dim_names)

    def _write_qd_field(
        self,
        value: LaxFArrayType,
        target: qd.Tensor,
        items_idx: IndexType | None,
        envs_idx: IndexType | None,
    ) -> None:
        """Write into a per-environment Quadrants field via zero-copy view or fallback kernel.

        On Metal, the caller flushes ``torch.mps.synchronize()`` once after a batch of zero-copy writes.
        """
        if gs.use_zerocopy:
            view = qd_to_torch(target, transpose=True, copy=False)
            self._write_torch_field(value, view, items_idx, envs_idx)
            return
        elem_shape = target.element_shape if isinstance(target, (qd.VectorTensor, qd.MatrixTensor)) else ()
        is_scalar_env = isinstance(envs_idx, (int, np.integer))
        items_idx_san, envs_idx_san, is_scalar_item = self._sanitize_field_indices(target.shape[0], items_idx, envs_idx)
        dim_names = (
            *(() if is_scalar_env else ("envs_idx",)),
            *(() if is_scalar_item else ("sensors_idx",)),
            *("" for _ in range(len(elem_shape))),
        )
        target_shape = (
            *(() if is_scalar_env else (len(envs_idx_san),)),
            *(() if is_scalar_item else (len(items_idx_san),)),
            *elem_shape,
        )
        values = broadcast_tensor(value, gs.tc_float, target_shape, dim_names)
        if is_scalar_env:
            values = values.unsqueeze(0)
        if is_scalar_item:
            values = values.unsqueeze(1)
        items_idx_san, (values,) = drop_repeated_index(
            items_idx, items_idx_san, (values,), axis=1, max_size=target.shape[0]
        )
        envs_idx_san, (values,) = drop_repeated_index(envs_idx, envs_idx_san, (values,), axis=0, max_size=self.n_envs_)
        _kernel_set_field(items_idx_san, envs_idx_san, values.contiguous(), target)

    def _set_field(
        self,
        value: LaxFArrayType,
        target: torch.Tensor | qd.Tensor,
        sensors_idx: IndexType | None = None,
        envs_idx: IndexType | None = None,
        *,
        col_idx: IndexType | None = None,
    ) -> None:
        """Write a sanitized value into selected items of a per-environment table and record a model change."""
        self._check_envs_idx(envs_idx)
        target_idx = (slice(None) if sensors_idx is None else sensors_idx) if col_idx is None else col_idx
        # Torch lets a tensor carry a leading axis of size 1 for the environment that an integer selects, while
        # 'broadcast_tensor' refuses an array with more axes than the selection
        if isinstance(value, np.ndarray):
            value = torch.as_tensor(value, dtype=gs.tc_float, device=gs.device)
        if isinstance(target, torch.Tensor):
            self._write_torch_field(value, target, target_idx, envs_idx)
        else:
            self._write_qd_field(value, target, target_idx, envs_idx)
            if gs.use_zerocopy and gs.backend == gs.metal:
                torch.mps.synchronize()
        self.changelog.add(StateChange.MODEL, envs_idx=envs_idx)

    def set_jitter(
        self,
        jitter: LaxFArrayType,
        sensors_idx: IndexType | None = None,
        envs_idx: IndexType | None = None,
    ) -> None:
        """
        Set the read jitter, in seconds, for the selected sensors and environments.

        Parameters
        ----------
        jitter : LaxFArrayType
            Non-negative jitter bound in seconds, not exceeding ``dt`` or each selected sensor's ``delay``.
        sensors_idx : IndexType | None, optional
            Sensor selection in ``[0, n_sensors)`` (all sensors when ``None``). Defaults to ``None``.
        envs_idx : IndexType | None, optional
            Environment selection for parallelized scenes (all environments when ``None``). Defaults to ``None``.
        """
        if not self.has_ring_pipeline:
            gs.raise_exception(f"{type(self).__name__} does not support read jitter.")
        resolved = self._resolve_sensors_idx(sensors_idx)
        jitter_np = sanitize_sensor_value(tensor_to_array(jitter, dtype=gs.np_float), "jitter", lower_bound=0.0)
        if np.any(jitter_np >= self._dt + gs.EPS):
            gs.raise_exception(
                f"Sensor jitter must not exceed the simulation step dt={self._dt}; got jitter={jitter_np.tolist()}."
            )
        delays = np.array([self._sensors[i_s].options.delay for i_s in resolved], dtype=gs.np_float)
        if np.any(jitter_np > delays + gs.EPS):
            gs.raise_exception(
                f"Sensor jitter must not exceed each sensor's read delay={delays.tolist()}; "
                f"got jitter={jitter_np.tolist()}."
            )
        self._sync_metal_after_graph()
        col_idx = slice(resolved[0], resolved[0] + 1) if isinstance(sensors_idx, (int, np.integer)) else sensors_idx
        jitter_ts = jitter_np / self._dt
        jitter_target = self._delay_info.jitter_ts if self._delay_info is not None else self.jitter_ts
        self._set_field(jitter_ts, jitter_target, sensors_idx, envs_idx, col_idx=col_idx)
        if np.any(jitter_ts > gs.EPS):
            self.has_any_jitter = True
        else:
            self.has_any_jitter = bool((self.jitter_ts > gs.EPS).any().item())


@qd.func
def func_sensor_link_pose(i_l: int, i_b: int, links_state: LinksState):
    """Return the world position and orientation of the link a sensor is attached to, or identity when static."""
    pos = qd.Vector.zero(gs.qd_float, 3)
    quat = qd.Vector([1.0, 0.0, 0.0, 0.0], dt=gs.qd_float)
    if i_l >= 0:
        pos = links_state.pos[i_l, i_b]
        quat = links_state.quat[i_l, i_b]
    return pos, quat


@qd.func
def func_sensor_link_vel(i_l: int, i_b: int, pos: qd.types.vector(3), links_state: LinksState):
    """Return the classical linear and angular velocity of a sensor's link at a world point, zeros when static."""
    vel = qd.Vector.zero(gs.qd_float, 3)
    ang = qd.Vector.zero(gs.qd_float, 3)
    if i_l >= 0:
        ang = links_state.cd_ang[i_l, i_b]
        vel = links_state.cd_vel[i_l, i_b] + ang.cross(pos - links_state.root_COM[i_l, i_b])
    return vel, ang


class LinkAttachedSensorArrayMixin:
    """Array of sensors attached to a link."""

    # Whether the sensors of the array take a pose offset from their link (see OffsettableSensorArrayMixin)
    _has_pose_offsets: ClassVar[bool] = False

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        n_envs_ = self.n_envs_
        self.attachment_info = SensorAttachmentInfo(
            sizes={"sensors": self.n_sensors, "envs": n_envs_},
            unused={(SensorAttachmentInfo.offsets_pos, SensorAttachmentInfo.offsets_quat): not self._has_pose_offsets},
        )
        links_idx = np.array([sensor.link_idx for sensor in self._sensors], dtype=gs.np_int)
        self.attachment_info.links_idx.from_numpy(links_idx)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "attachment_info")


class OffsettableSensorArrayMixin(LinkAttachedSensorArrayMixin):
    """Array of sensors mounted at a pose offset from their link, writable per sensor and environment."""

    _has_pose_offsets: ClassVar[bool] = True

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        n_envs_ = self.n_envs_
        offsets_pos, offsets_quat = self._init_pose_offsets()
        qd_from_torch(self.attachment_info.offsets_pos, offsets_pos[:, None].expand(-1, n_envs_, -1).contiguous())
        qd_from_torch(self.attachment_info.offsets_quat, offsets_quat[:, None].expand(-1, n_envs_, -1).contiguous())
        if gs.use_zerocopy and gs.backend == gs.metal:
            torch.mps.synchronize()

    def _init_pose_offsets(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the position and quaternion offset of each sensor that its options state, shared by every env."""
        offsets_pos = torch.tensor(
            [sensor.options.pos_offset for sensor in self._sensors], dtype=gs.tc_float, device=gs.device
        )
        offsets_euler = [sensor.options.euler_offset for sensor in self._sensors]
        offsets_quat = torch.as_tensor(euler_to_quat(offsets_euler), dtype=gs.tc_float, device=gs.device)
        return offsets_pos, offsets_quat

    def set_pos_offset(
        self,
        pos_offset: LaxFArrayType,
        sensors_idx: IndexType | None = None,
        envs_idx: IndexType | None = None,
    ) -> None:
        pos_offset = sanitize_sensor_value(pos_offset, "position offset")
        self._set_field(pos_offset, self.attachment_info.offsets_pos, sensors_idx, envs_idx)

    def set_quat_offset(
        self,
        quat_offset: LaxFArrayType,
        sensors_idx: IndexType | None = None,
        envs_idx: IndexType | None = None,
    ) -> None:
        quat_offset = sanitize_sensor_value(quat_offset, "quaternion offset")
        if isinstance(quat_offset, NumericType) or quat_offset.shape[-1:] != (4,):
            gs.raise_exception(f"Sensor quaternion offset must hold 4 components (w, x, y, z). Got: {quat_offset}")
        if isinstance(quat_offset, torch.Tensor):
            # The norm of torch refuses a tensor of integers
            quat_offset = quat_offset.to(dtype=gs.tc_float)
            quat_norm = torch.linalg.vector_norm(quat_offset, dim=-1, keepdim=True)
        else:
            quat_norm = np.linalg.norm(quat_offset, axis=-1, keepdims=True)
        # The norm of components too large for the precision overflows, which would write a zero quaternion
        quat_norm = sanitize_sensor_value(
            quat_norm, "quaternion offset norm", lower_bound=gs.EPS, is_bound_excluded=True
        )
        self._set_field(quat_offset / quat_norm, self.attachment_info.offsets_quat, sensors_idx, envs_idx)


class SensorArrayScopedRenderContext(ScopedRenderContext[SensorArray]):
    """The markers of the readings of a sensor array drawing them (see 'SensorArray._update_markers')."""

    def __init__(self, array: SensorArray, context: RenderContext) -> None:
        super().__init__(array, context)
        self._markers: tuple[Shape, ...] = ()

    def update_markers(self, envs_idx: torch.Tensor) -> tuple[Shape, ...]:
        envs_idx = envs_idx if self.owner.n_envs > 0 else None
        self._markers = self.owner._update_markers(self._markers, envs_idx)
        # A marker draws what the sensors measured, so a fork without any item is returned while a change it follows
        # occurred since the latest measurement, which the solvers commit at each substep and the array once measured.
        return tuple(
            marker.fork(is_active=torch.zeros_like(marker.is_active))
            if any(trackable.changelog.is_modified(*changes) for trackable, changes in marker.invalidated_by.items())
            else marker
            for marker in self._markers
        )


class KinematicSensorArrayMixin(LinkAttachedSensorArrayMixin):
    """Array of sensors attached to a KinematicEntity (or any subclass), bucketed per solver."""

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        self.solver_groups = group_links_by_solver([sensor.link for sensor in self._sensors])


class RigidSensorArrayMixin(LinkAttachedSensorArrayMixin):
    """Array of sensors attached to a RigidEntity (or static): the rigid solver and global link index of each."""

    def build(self, n_envs: int) -> None:
        self.solver: "RigidSolver" = self._sim.rigid_solver
        super().build(n_envs)

        self.links_idx = qd_to_torch(self.attachment_info.links_idx, copy=None)


class LinkAttachedSensorMixin:
    """Handle of a sensor attached to a link of a kinematic entity, or static."""

    _anchor_entity_cls = frozenset({None, KinematicEntity})

    def __init__(self, options: "SensorOptions"):
        super().__init__(options)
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


class OffsettableSensorMixin(LinkAttachedSensorMixin, BuildableMixin):
    """Handle of a sensor mounted at a pose offset from its link, exposing the setters of the offset."""

    @gs.assert_built
    def set_pos_offset(self, pos_offset: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        """
        Set the position of the sensor in the frame of its link, or in the world frame for a static sensor.

        A non-finite value raises, unless it is given as a tensor on a device other than the CPU, which is not checked.

        Parameters
        ----------
        pos_offset : array-like
            The position, shared by the selected environments or one per environment.
        envs_idx : array-like | None
            The environments to set. Defaults to None, for all of them.
        """
        self._array.set_pos_offset(pos_offset, self._idx_local, envs_idx)

    @gs.assert_built
    def set_quat_offset(self, quat_offset: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        """
        Set the orientation of the sensor in the frame of its link, or in the world frame for a static sensor.

        The quaternion is normalized. A null or non-finite one raises, unless it is given as a tensor on a device other
        than the CPU, which is not checked.

        Parameters
        ----------
        quat_offset : array-like
            The quaternion (w, x, y, z), shared by the selected environments or one per environment.
        envs_idx : array-like | None
            The environments to set. Defaults to None, for all of them.
        """
        self._array.set_quat_offset(quat_offset, self._idx_local, envs_idx)


class RigidSensorMixin(LinkAttachedSensorMixin):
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

    Every hook receives the structured per-field ``DataT`` views (a single ``torch.Tensor`` for single-field sensors,
    or a ``NamedTuple`` of per-field aggregate tensors for multi-field sensors). Hardware imperfections apply
    elementwise to every floating-point intermediate field, leaving integer/boolean fields untouched.
    """

    def _sanitize_imperfection(self, value: Any, name: str, *, lower_bound: float | None = 0.0) -> Any:
        if self._int_data_cls is not None and isinstance(value, self._int_data_cls):
            return self._int_data_cls(
                *(None if v is None else sanitize_sensor_value(v, name, lower_bound=lower_bound) for v in value)
            )
        return sanitize_sensor_value(value, name, lower_bound=lower_bound)

    def _set_imperfection(
        self,
        value: Any,
        leaves: tuple[torch.Tensor | None, ...],
        sensors_idx: IndexType | None = None,
        envs_idx: IndexType | None = None,
        *,
        record_change: bool = True,
    ) -> None:
        self._sync_metal_after_graph()
        self._check_envs_idx(envs_idx)
        resolved = self._resolve_sensors_idx(sensors_idx)
        for i_s in resolved:
            active = [
                (k, leaf, self._intermediate_layouts[k])
                for k, leaf in enumerate(leaves)
                if leaf is not None and self._intermediate_layouts[k].sensor_slices[i_s] is not None
            ]
            if not active:
                continue
            if isinstance(value, NumericType) or (isinstance(value, (np.ndarray, torch.Tensor)) and value.ndim == 0):
                for _, leaf, layout in active:
                    _write_imperfection_leaf(leaf, layout, i_s, value, envs_idx)
            elif self._int_data_cls is not None and isinstance(value, self._int_data_cls):
                for k, leaf, layout in active:
                    field_val = value[k]
                    if field_val is not None:
                        _write_imperfection_leaf(leaf, layout, i_s, field_val, envs_idx)
            elif len(active) == 1:
                _, leaf, layout = active[0]
                _write_imperfection_leaf(leaf, layout, i_s, value, envs_idx)
            else:
                # Flat sequence spanning every active float leaf of sensor i_s (e.g. a 9-tuple on IMU).
                t = torch.as_tensor(value, dtype=active[0][2].dtype, device=gs.device)
                n_elems = [layout.sensor_counts[i_s] * math.prod(layout.elem_shape) for _, _, layout in active]
                if sum(n_elems) != t.shape[-1]:
                    gs.raise_exception(
                        f"Expected {sum(n_elems)} imperfection values for sensor {i_s}, got {t.shape[-1]}."
                    )
                start = 0
                for (_, leaf, layout), n_elem in zip(active, n_elems):
                    _write_imperfection_leaf(leaf, layout, i_s, t[..., start : start + n_elem], envs_idx)
                    start += n_elem
        if record_change:
            if gs.use_zerocopy and gs.backend == gs.metal:
                torch.mps.synchronize()
            self.changelog.add(StateChange.MODEL, envs_idx=envs_idx)

    def build(self, n_envs: int) -> None:
        """Allocate per-field imperfection tables and populate them from every sensor's options."""
        super().build(n_envs)

        imp_data_list: list[ScalarImperfectionData | Vec3ImperfectionData | None] = []
        res_list: list[torch.Tensor | None] = []
        bias_list: list[torch.Tensor | None] = []
        rw_list: list[torch.Tensor | None] = []
        cur_rw_list: list[torch.Tensor | None] = []
        noise_list: list[torch.Tensor | None] = []
        for lay in self._intermediate_layouts:
            if not lay.dtype.is_floating_point or lay.total_count == 0:
                imp_data_list.append(None)
                for dst in (res_list, bias_list, rw_list, cur_rw_list, noise_list):
                    dst.append(None)
                continue
            imp_cls = (
                ScalarImperfectionData
                if lay.dtype == gs.tc_float and lay.elem_shape in ((), (1,))
                else Vec3ImperfectionData
                if lay.dtype == gs.tc_float and lay.elem_shape == (3,)
                else None
            )
            if gs.use_zerocopy and lay.total_count > 0 and imp_cls is not None:
                imp = imp_cls(sizes={ELEMS: lay.total_count, ENVS: self.n_envs_})
                imp_data_list.append(imp)
                res_list.append(self._wrap_field_view(imp.resolution, lay, self.n_envs_))
                bias_list.append(self._wrap_field_view(imp.bias, lay, self.n_envs_))
                rw_list.append(self._wrap_field_view(imp.random_walk, lay, self.n_envs_))
                cur_rw_list.append(self._wrap_field_view(imp.cur_random_walk, lay, self.n_envs_))
                noise_list.append(self._wrap_field_view(imp.noise, lay, self.n_envs_))
            else:
                imp_data_list.append(None)
                for dst in (res_list, bias_list, rw_list, cur_rw_list, noise_list):
                    dst.append(_alloc_field_tensor(lay, self.n_envs_))
        self._imp_data: tuple[ScalarImperfectionData | Vec3ImperfectionData | None, ...] = tuple(imp_data_list)
        self._resolution = tuple(res_list)
        self._bias = tuple(bias_list)
        self._random_walk = tuple(rw_list)
        self._cur_random_walk = tuple(cur_rw_list)
        self._noise = tuple(noise_list)
        self.resolution = self._wrap(self._resolution, self._int_data_cls)
        self.bias = self._wrap(self._bias, self._int_data_cls)
        self.random_walk = self._wrap(self._random_walk, self._int_data_cls)
        self.noise = self._wrap(self._noise, self._int_data_cls)
        is_env_first = gs.backend == gs.cpu
        (
            self._res_views_3d,
            self._bias_views_3d,
            self._rw_views_3d,
            self._cur_rw_views_3d,
            self._noise_views_3d,
        ) = (
            tuple(None if leaf is None else _view_3d_contiguous(leaf, is_env_first) for leaf in leaves)
            for leaves in (self._resolution, self._bias, self._random_walk, self._cur_random_walk, self._noise)
        )

        # Python flags gate hardware-imperfection kernels on the host without a per-step GPU-syncing reduction.
        # Setters latch them to True without ever clearing them back to False so runtime setters never sync the device.
        self.has_any_noise = False
        self.has_any_random_walk = False
        self.has_any_bias = False
        self.has_any_resolution = False
        has_float_leaf = any(leaf is not None for leaf in self._noise)
        for i_s, sensor in enumerate(self._sensors):
            opts = sensor.options
            self._set_imperfection(opts.resolution, self._resolution, i_s, record_change=False)
            self._set_imperfection(opts.bias, self._bias, i_s, record_change=False)
            self._set_imperfection(opts.random_walk, self._random_walk, i_s, record_change=False)
            self._set_imperfection(opts.noise, self._noise, i_s, record_change=False)
            if has_float_leaf:
                self.has_any_resolution |= _may_be_nonzero(opts.resolution)
                self.has_any_bias |= _may_be_nonzero(opts.bias, use_abs=True)
                self.has_any_random_walk |= _may_be_nonzero(opts.random_walk)
                self.has_any_noise |= _may_be_nonzero(opts.noise)
        if gs.use_zerocopy and gs.backend == gs.metal:
            torch.mps.synchronize()

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        names = self._int_data_cls._fields if self._int_data_cls is not None else ("",)
        for table_name, kind, leaves in (
            ("resolution", DataKind.INFO, self._resolution),
            ("bias", DataKind.INFO, self._bias),
            ("random_walk", DataKind.INFO, self._random_walk),
            ("cur_random_walk", DataKind.STATE, self._cur_random_walk),
            ("noise", DataKind.INFO, self._noise),
        ):
            for field_name, leaf in zip(names, leaves):
                if leaf is not None:
                    item_name = f"{table_name}.{field_name}" if field_name else table_name
                    yield ArrayItem(item_name, kind, leaf, envs_axis=0)
        for flag_name in ("has_any_resolution", "has_any_bias", "has_any_random_walk", "has_any_noise"):
            yield ScalarItem(flag_name, DataKind.INFO, self, flag_name)

    def reset(self, envs_idx: IndexType | None = None) -> None:
        super().reset(envs_idx)
        envs_mask = indices_to_mask(envs_idx)
        for leaf in self._cur_random_walk:
            if leaf is not None:
                leaf[envs_mask] = 0.0
        if gs.use_zerocopy and gs.backend == gs.metal:
            torch.mps.synchronize()

    def set_resolution(
        self,
        resolution: LaxFArrayType,
        sensors_idx: IndexType | None = None,
        envs_idx: IndexType | None = None,
    ) -> None:
        resolution = self._sanitize_imperfection(resolution, "resolution")
        self._set_imperfection(resolution, self._resolution, sensors_idx, envs_idx)
        if _may_be_nonzero(resolution):
            self.has_any_resolution = True

    def set_bias(
        self,
        bias: LaxFArrayType,
        sensors_idx: IndexType | None = None,
        envs_idx: IndexType | None = None,
    ) -> None:
        bias = self._sanitize_imperfection(bias, "bias", lower_bound=None)
        self._set_imperfection(bias, self._bias, sensors_idx, envs_idx)
        if _may_be_nonzero(bias, use_abs=True):
            self.has_any_bias = True

    def set_random_walk(
        self,
        random_walk: LaxFArrayType,
        sensors_idx: IndexType | None = None,
        envs_idx: IndexType | None = None,
    ) -> None:
        random_walk = self._sanitize_imperfection(random_walk, "random walk")
        self._set_imperfection(random_walk, self._random_walk, sensors_idx, envs_idx)
        if _may_be_nonzero(random_walk):
            self.has_any_random_walk = True

    def set_noise(
        self,
        noise: LaxFArrayType,
        sensors_idx: IndexType | None = None,
        envs_idx: IndexType | None = None,
    ) -> None:
        noise = self._sanitize_imperfection(noise, "noise")
        self._set_imperfection(noise, self._noise, sensors_idx, envs_idx)
        if _may_be_nonzero(noise):
            self.has_any_noise = True

    def _update_cache(self) -> None:
        gt_slot_0_leaves = tuple(None if r is None else r.at(0, copy=False) for r in self._gt_tl_rings)
        m_slot_0_leaves = tuple(None if r is None else r.at(0, copy=False) for r in self._m_tl_rings)
        ground_truth_slot_0 = self._wrap(gt_slot_0_leaves, self._int_data_cls)
        measured_slot_0 = self._wrap(m_slot_0_leaves, self._int_data_cls)
        self._update_current_timestep_data(ground_truth_slot_0, measured_slot_0)
        # Ground-truth branch
        self._apply_transform(ground_truth_slot_0, self._ground_truth_timeline, is_measured=False)
        self._copy_leaves(self._gt_leaves, gt_slot_0_leaves)
        # Measured branch, then hardware imperfections on the working buffer so the timeline ring stays clean
        self._apply_transform(measured_slot_0, self._measured_timeline, is_measured=True)
        self._copy_leaves(self._int_leaves, m_slot_0_leaves)
        self._apply_hardware_imperfections(self._intermediate_cache)

    def _update_current_timestep_data(self, ground_truth_slot_0: Any, measured_slot_0: Any) -> None:
        """
        Populate both ``ground_truth_slot_0`` (clean) and ``measured_slot_0`` (with physics imperfections).

        Default implementation computes raw data once via ``_update_raw_data``, copies it to both slots, and runs
        ``_apply_physics_imperfections`` on ``measured_slot_0``. Override to fuse both branches into a single kernel
        pass (for example when probe sensing radius noise affects the geometry query itself).
        """
        self._update_raw_data(self._ground_truth_cache)
        if self._has_any_qd_gt and gs.use_zerocopy and gs.backend == gs.metal:
            qd.sync()
        self._copy_leaves(self._unwrap(ground_truth_slot_0), self._gt_leaves)
        self._copy_leaves(self._unwrap(measured_slot_0), self._gt_leaves)
        self._apply_physics_imperfections(measured_slot_0, self._measured_timeline)

    def _update_raw_data(self, raw_data: Any) -> None:
        """Compute the raw signal of every sensor of the type into ``raw_data`` in place."""
        raise NotImplementedError(f"{type(self).__name__} has not implemented `_update_raw_data()`.")

    def _apply_physics_imperfections(
        self, measured_slot_0: Any, timeline: TensorRingBuffer | _StructuredTimeline
    ) -> None:
        """
        Perturb ``measured_slot_0`` in place with physical-phenomenon imperfections before ``_apply_transform``.

        Changes written here persist in ``timeline`` and propagate through stateful transforms such as hysteresis or
        RC filters, whereas hardware readout imperfections belong in ``_apply_hardware_imperfections``.
        """

    def _apply_transform(
        self, data: Any, timeline: TensorRingBuffer | _StructuredTimeline, *, is_measured: bool
    ) -> None:
        """
        Transform ``data`` in place by a coordinate change, spatial coupling, or stateful sensor-element filter.

        Called once for ground truth (``is_measured=False``) and once for measured (``is_measured=True``).
        ``timeline`` is already rotated, so ``timeline.at(0)`` is ``data`` and ``timeline.at(1)`` is the previous step.
        """

    def _apply_hardware_imperfections(self, measured_slot_0: Any) -> None:
        """
        Apply readout-stage imperfections (random walk, noise, bias, quantization) in place on ``measured_slot_0``.

        Runs on ``_intermediate_cache`` (a copy of slot 0), keeping ``_measured_timeline`` clean so readout noise
        does not compound through ``_apply_transform`` recurrence on subsequent steps.
        """
        if not (self.has_any_random_walk or self.has_any_noise or self.has_any_bias or self.has_any_resolution):
            return
        is_env_first = gs.backend == gs.cpu
        use_cached = measured_slot_0 is self._intermediate_cache
        if gs.use_zerocopy and gs.backend == gs.metal:
            torch.mps.synchronize()
        for i_field, (leaf, rw_v, cur_rw_v, noise_v, bias_v, res_v) in enumerate(
            zip(
                self._unwrap(measured_slot_0),
                self._rw_views_3d,
                self._cur_rw_views_3d,
                self._noise_views_3d,
                self._bias_views_3d,
                self._res_views_3d,
            )
        ):
            if leaf is None or rw_v is None:
                continue
            if use_cached:
                leaf_v = self._int_views_3d[i_field]
                is_leaf_aliased = True
            else:
                leaf_v = _view_3d_contiguous(leaf, is_env_first)
                is_leaf_aliased = leaf_v.data_ptr() == leaf.data_ptr()
            _kernel_apply_hardware_imperfections(
                i_field,
                self._rng_seed,
                self._step_counters.rng_step,
                leaf_v,
                rw_v,
                cur_rw_v,
                noise_v,
                bias_v,
                res_v,
                eps=gs.EPS,
                is_env_first=is_env_first,
                has_rw=self.has_any_random_walk,
                has_noise=self.has_any_noise,
                has_bias=self.has_any_bias,
                has_res=self.has_any_resolution,
            )
            if not is_leaf_aliased:
                src = leaf_v if is_env_first else leaf_v.transpose(0, 1)
                leaf.copy_(src.reshape(leaf.shape))
        if gs.use_zerocopy and gs.backend == gs.metal:
            qd.sync()


class SimpleSensor(Sensor[OptionsT, ArrayT]):
    """Handle of a sensor going through the standard per-step pipeline: the setters of its imperfections."""

    @gs.assert_built
    def set_resolution(self, resolution: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        """
        Set the step to which the readings of the sensor are rounded.

        A negative or non-finite value raises, unless given as a tensor outside of the CPU, which is not checked.

        Parameters
        ----------
        resolution : array-like
            The steps, 0 for none: a scalar for every element of the reading, or one value per element,
            shared by the selected environments or one set per environment.
        envs_idx : array-like | None
            The environments to set. Defaults to None, for all of them.
        """
        self._array.set_resolution(resolution, self._idx_local, envs_idx)

    @gs.assert_built
    def set_bias(self, bias: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        """
        Set the constant offset added to the readings of the sensor.

        A non-finite value raises, unless given as a tensor outside of the CPU, which is not checked.

        Parameters
        ----------
        bias : array-like
            The offsets: a scalar for every element of the reading, or one value per element,
            shared by the selected environments or one set per environment.
        envs_idx : array-like | None
            The environments to set. Defaults to None, for all of them.
        """
        self._array.set_bias(bias, self._idx_local, envs_idx)

    @gs.assert_built
    def set_random_walk(self, random_walk: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        """
        Set the standard deviation of the random walk, which accumulates as a drift of the readings of the sensor.

        A negative or non-finite value raises, unless given as a tensor outside of the CPU, which is not checked.

        Parameters
        ----------
        random_walk : array-like
            The standard deviations, 0 for none: a scalar for every element of the reading, or one value per element,
            shared by the selected environments or one set per environment.
        envs_idx : array-like | None
            The environments to set. Defaults to None, for all of them.
        """
        self._array.set_random_walk(random_walk, self._idx_local, envs_idx)

    @gs.assert_built
    def set_noise(self, noise: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        """
        Set the standard deviation of the white noise added to the readings of the sensor.

        A negative or non-finite value raises, unless given as a tensor outside of the CPU, which is not checked.

        Parameters
        ----------
        noise : array-like
            The standard deviations, 0 for none: a scalar for every element of the reading, or one value per element,
            shared by the selected environments or one set per environment.
        envs_idx : array-like | None
            The environments to set. Defaults to None, for all of them.
        """
        self._array.set_noise(noise, self._idx_local, envs_idx)

    @gs.assert_built
    def set_jitter(self, jitter: LaxFArrayType, envs_idx: IndexType | None = None) -> None:
        self._array.set_jitter(jitter, self._idx_local, envs_idx)
