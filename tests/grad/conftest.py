import collections
import contextlib
import dataclasses
import functools
import operator
import weakref
import xml.etree.ElementTree as ET
from typing import NamedTuple

import pytest

from ..conftest import lazy_imports

# Imported on first use (see pytest_sessionstart in tests/conftest.py)
with lazy_imports():
    import torch

    import quadrants as qd

    import genesis as gs
    from genesis.engine.state_change import _LaunchTracker, no_read_guard, untracked_launches
    from genesis.grad import bridge
    from genesis.grad.bridge import LaunchRecorder, ReplayedFunction, ReplayRecord
    from genesis.utils.data import iter_state_arrays
    from genesis.utils.kernel_access import get_accessed_paths
    from genesis.utils.misc import qd_from_torch, qd_to_torch


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "no_adjoint_check(*kernels): disable the autouse per-entry finite-difference adjoint check for this test, "
        "or only for entries launching any of the named kernels.",
    )


@pytest.fixture(autouse=True)
def step_overwrites(backend, monkeypatch):
    # Check that the backward pass of a recorded rollout saves every overwrite it needs (see LaunchRecorder): before
    # each entry of a recorder, copy the arrays its launches use that the reversal of an earlier entry needs, and
    # report those the entry changed without the recorder saving them. The arrays a kernel writes follow from its
    # source alone, the same on every backend, so it runs on CPU alone.
    if isinstance(backend, str):
        backend = getattr(gs.constants.backend, backend)
    if backend != gs.cpu:
        yield
        return

    insert, entry, reverse, exit_, paused = operator.attrgetter("insert", "entry", "reverse", "__exit__", "paused")(
        LaunchRecorder
    )
    # Per recorder, released with it since a later one may take its identity: the arrays its closed entries used, the
    # values before its open entry, the launches of that entry, and the entry itself.
    arrays_used, values_before, launches_open, entry_open = (weakref.WeakKeyDictionary() for _ in range(4))
    overwrites = set()
    writes_untracked = set()
    # The copies of the checker are kernel launches of their own without zero-copy views, which it does not record, nor
    # the launches a recorder leaves out of its entries (see 'LaunchRecorder.paused')
    is_copying = False
    recorders_paused = weakref.WeakSet()
    # The reversal of a recorder puts the arrays back as its launches found them, which the change log takes as they
    # are, so a launch it tracks during the reversal is reported (see 'LaunchRecorder.reverse')
    tracker_insert = _LaunchTracker.insert
    n_reversals = 0
    launches_tracked = set()
    # The replay of a substep runs each refresh of the state as many times as the substep did, once at most (see
    # 'recorded_state_refreshes'), so a refresh of the state it runs again is reported
    replaying, run_unrecorded = ReplayRecord.replaying, bridge._run_unrecorded
    replayed_refreshes = None
    refreshes_repeated = set()

    # The arrays a launch uses in its struct arguments, per compiled kernel and struct arguments. The structs are kept
    # along with them, since a later one may take the identity of a struct released before.
    structs_arrays_used: dict[tuple, tuple[list, list]] = {}

    def iter_arrays_used(kernel, args):
        key = kernel.ensure_compiled(*args)
        structs = [arg for arg in args if dataclasses.is_dataclass(arg)]
        launch_key = (key, *(id(struct) for struct in structs))
        if launch_key not in structs_arrays_used:
            used_argument_paths = kernel._used_py_dataclass_parameters_by_key_enforcing.get(key)
            arrays = []
            stack = [
                ((arg_meta.name,), arg)
                for arg_meta, arg in zip(kernel._declared_arg_metas, args)
                if dataclasses.is_dataclass(arg)
            ]
            while stack:
                path, struct = stack.pop()
                for field in dataclasses.fields(struct):
                    value = getattr(struct, field.name)
                    if isinstance(value, (qd.Tensor, qd.Field, qd.Ndarray)):
                        array_path = (*path, field.name)
                        if used_argument_paths is None or array_path in used_argument_paths:
                            arrays.append((array_path, value))
                    elif dataclasses.is_dataclass(value):
                        stack.append(((*path, field.name), value))
            structs_arrays_used[launch_key] = (structs, arrays)
        _, arrays = structs_arrays_used[launch_key]
        yield from arrays
        for arg_meta, arg in zip(kernel._declared_arg_metas, args):
            if isinstance(arg, (qd.Tensor, qd.Field, qd.Ndarray)):
                yield (arg_meta.name,), arg

    def close_entry(recorder):
        nonlocal is_copying
        values = values_before.pop(recorder, {})
        launches = launches_open.pop(recorder, [])
        open_entry = entry_open.pop(recorder, None)
        if not launches:
            return
        arrays_saved = {
            id(array._impl if isinstance(array, qd.Tensor) else array) for array, _ in open_entry.arrays_saved
        }
        arrays_saved.update(open_entry.views)
        recorder_arrays_used = arrays_used.get(recorder, set())
        is_reversible = open_entry.is_autodiff or open_entry.backward is not None
        is_copying = True
        for key, (path, array, value) in values.items():
            check_overwrite = key in recorder_arrays_used and key not in arrays_saved
            check_write = is_reversible and array.has_grad() and key not in open_entry.grad_arrays_written
            if check_overwrite or check_write:
                with no_read_guard():
                    value_after = qd_to_torch(array, copy=True)
                # Entries the solver leaves at NaN compare equal to themselves
                if value.is_floating_point():
                    is_unchanged = torch.allclose(value_after, value, rtol=0.0, atol=0.0, equal_nan=True)
                else:
                    is_unchanged = torch.equal(value_after, value)
                if not is_unchanged:
                    if check_overwrite:
                        overwrites.add(f"{launches[0][0].func.__name__} overwrites {path}")
                    if check_write:
                        writes_untracked.add(f"{launches[0][0].func.__name__} writes {path}")
        is_copying = False
        if not is_reversible:
            return
        recorder_arrays_used = arrays_used.setdefault(recorder, set())
        for kernel, args in launches:
            if open_entry.is_autodiff and kernel.func in bridge._REVERSE_ARGUMENTS:
                args = bridge._get_reverse_args(kernel.func, args)
                kernel = kernel.grad
            recorder_arrays_used.update(
                id(array._impl if isinstance(array, qd.Tensor) else array)
                for _, array in iter_arrays_used(kernel, args)
            )

    def checked_insert(recorder, kernel, args):
        nonlocal is_copying
        if is_copying:
            return
        if recorder in recorders_paused:
            insert(recorder, kernel, args)
            return
        # A launch may trigger launches of its own as it is inserted, such as the refresh of a derived array it reads,
        # which run before it as entries of their own (see 'genesis.engine.state_change'), so the values before it are
        # taken once they are done, and its entry is the one its insertion leaves last.
        insert(recorder, kernel, args)
        if entry_open.get(recorder) is not recorder.entries[-1]:
            close_entry(recorder)
        entry_open[recorder] = recorder.entries[-1]
        is_reversible = entry_open[recorder].is_autodiff or entry_open[recorder].backward is not None
        recorder_arrays_used = arrays_used.get(recorder, set())
        values = values_before.setdefault(recorder, {})
        is_copying = True
        with no_read_guard():
            for path, array in iter_arrays_used(kernel, args):
                raw_id = id(array._impl if isinstance(array, qd.Tensor) else array)
                needs_check = raw_id in recorder_arrays_used or (
                    is_reversible and array.has_grad() and raw_id not in entry_open[recorder].grad_arrays_written
                )
                if needs_check and raw_id not in values:
                    values[raw_id] = (".".join(path), array, qd_to_torch(array, copy=True))
        is_copying = False
        launches_open.setdefault(recorder, []).append((kernel, args))

    @contextlib.contextmanager
    def checked_paused(recorder):
        recorders_paused.add(recorder)
        try:
            with paused(recorder):
                yield
        finally:
            recorders_paused.discard(recorder)

    def checked_entry(recorder, *args, **kwargs):
        close_entry(recorder)
        return entry(recorder, *args, **kwargs)

    def checked_reverse(recorder, *args, **kwargs):
        nonlocal n_reversals
        close_entry(recorder)
        n_reversals += 1
        try:
            return reverse(recorder, *args, **kwargs)
        finally:
            n_reversals -= 1

    @contextlib.contextmanager
    def checked_replaying(record, i_substep):
        nonlocal replayed_refreshes
        replayed_refreshes, replayed_refreshes_outer = collections.Counter(), replayed_refreshes
        try:
            with replaying(record, i_substep):
                yield
        finally:
            replayed_refreshes = replayed_refreshes_outer

    def checked_run_unrecorded(refresh, args):
        if replayed_refreshes is not None:
            replayed_refreshes[refresh] += 1
            if replayed_refreshes[refresh] > 1:
                refreshes_repeated.add(
                    refresh.func.__qualname__ if isinstance(refresh, functools.partial) else str(refresh)
                )
        return run_unrecorded(refresh, args)

    def checked_tracker_insert(tracker, kernel, args):
        if n_reversals and (not tracker.is_suspended or tracker.is_refreshing):
            launches_tracked.add(kernel.func.__name__)
        return tracker_insert(tracker, kernel, args)

    # A recorder of the calls between two steps is exited after each call, before the step runs unrecorded
    def checked_exit(recorder, *args):
        close_entry(recorder)
        return exit_(recorder, *args)

    monkeypatch.setattr(LaunchRecorder, "insert", checked_insert)
    monkeypatch.setattr(LaunchRecorder, "entry", checked_entry)
    monkeypatch.setattr(LaunchRecorder, "reverse", checked_reverse)
    monkeypatch.setattr(LaunchRecorder, "__exit__", checked_exit)
    monkeypatch.setattr(LaunchRecorder, "paused", checked_paused)
    monkeypatch.setattr(_LaunchTracker, "insert", checked_tracker_insert)
    monkeypatch.setattr(ReplayRecord, "replaying", checked_replaying)
    monkeypatch.setattr(bridge, "_run_unrecorded", checked_run_unrecorded)
    yield
    assert not overwrites, f"Overwrites the backward pass does not save: {sorted(overwrites)}"
    assert not writes_untracked, f"Differentiable writes missing from grad_arrays_written: {sorted(writes_untracked)}"
    assert not launches_tracked, f"Launches the change log tracks during a backward pass: {sorted(launches_tracked)}"
    assert not refreshes_repeated, f"Refreshes of the state a replayed substep runs again: {sorted(refreshes_repeated)}"


class _CheckedArray(NamedTuple):
    array: object
    name: str


class _SavedArray(NamedTuple):
    array: object
    value: object


class _CheckedEntry(NamedTuple):
    arrays: dict[int, _CheckedArray]
    values_before: dict[int, _SavedArray]


@contextlib.contextmanager
def _check_adjoint(
    launches: list,
    arrays_checked: dict[int, _CheckedArray],
    values_before: dict[int, _SavedArray],
    rtol: float,
):
    STEP = 2e-7
    keys_written = [key for key in arrays_checked if key in values_before]
    with untracked_launches(), no_read_guard():
        grads_before = {key: qd_to_torch(item.array.grad, copy=True) for key, item in arrays_checked.items()}
        values_start = {
            key: values_before[key].value if key in values_before else qd_to_torch(item.array, copy=True)
            for key, item in arrays_checked.items()
        }
    yield
    with untracked_launches(), no_read_guard():
        generator = torch.Generator().manual_seed(0)
        directions, adjoints = {}, {}
        for key, item in arrays_checked.items():
            value = values_start[key]
            direction = torch.randn(value.shape, dtype=value.dtype, generator=generator).to(value.device)
            # Keep finite-difference perturbations on the valid manifold of structured solver arrays: unit quaternions,
            # sparse symmetric mass matrices, and non-empty MPM grid cells.
            if item.name.endswith((".quat", ".quat_bw", ".inertial_quat")):
                direction = direction - (direction * value).sum(dim=-1, keepdim=True) * value
            elif item.name.endswith(".mass_mat"):
                direction = 0.5 * (direction + direction.transpose(0, 1)) * (value.abs() > gs.EPS)
            elif item.name.endswith(".grid.mass"):
                direction = direction * (value > 0)
            grad = qd_to_torch(item.array.grad)
            if key not in values_before:
                grad = grad - grads_before[key]
            directions[key] = direction
            adjoints[key] = float((grad * direction).sum())
        adjoint = sum(adjoints.values())
        values_after = [
            _SavedArray(saved.array, qd_to_torch(saved.array, copy=True)) for saved in values_before.values()
        ]

        def run_fd(key_moved: int | None) -> tuple[float, float]:
            # Fourth-order central differences keep truncation below rounding where launches bend sharply over STEP
            differences = dict.fromkeys(keys_written, 0.0)
            magnitudes = dict.fromkeys(keys_written, 0.0)
            for step, weight in ((2.0 * STEP, -1.0), (STEP, 8.0), (-STEP, -8.0), (-2.0 * STEP, 1.0)):
                for saved in values_before.values():
                    qd_from_torch(saved.array, saved.value)
                for key, item in arrays_checked.items():
                    is_moved = key_moved is None or key == key_moved
                    qd_from_torch(
                        item.array, values_start[key] + step * directions[key] if is_moved else values_start[key]
                    )
                for kernel, args in launches:
                    kernel(*[arg.detach() if isinstance(arg, torch.Tensor) else arg for arg in args])
                for key in keys_written:
                    value = qd_to_torch(arrays_checked[key].array)
                    differences[key] = differences[key] + weight * value
                    magnitudes[key] = magnitudes[key] + abs(weight) * value.abs()
            projection = sum(float((grads_before[key] * differences[key]).sum()) for key in keys_written)
            magnitude = sum(float((grads_before[key].abs() * magnitudes[key]).sum()) for key in keys_written)
            # Multi-kernel entries (e.g. constraint solve on grad_cartpole) accumulate ~10 ulps of fp64 rounding in the
            # fourth-order stencil difference, so allow 16 ulps of output magnitude as the rounding floor.
            return projection / (12.0 * STEP), 16.0 * torch.finfo(gs.tc_float).eps * magnitude / (12.0 * STEP)

        fd_all, fd_noise = run_fd(key_moved=None)
        error_max = rtol * max(abs(fd_all), abs(adjoint)) + fd_noise
        mismatches = []
        if abs(fd_all - adjoint) > error_max:
            for key, item in arrays_checked.items():
                fd_key, _ = run_fd(key)
                if abs(fd_key - adjoints[key]) > error_max:
                    mismatches.append(f"{item.name} {fd_key:.6e} against {adjoints[key]:.6e}")
        for saved in values_after:
            qd_from_torch(saved.array, saved.value)
        for key, item in arrays_checked.items():
            if key not in values_before:
                qd_from_torch(item.array, values_start[key])
    if abs(fd_all - adjoint) > error_max:
        gs.raise_exception(
            f"The reversal of {', '.join(kernel.func.__name__ for kernel, _ in launches)} gives {adjoint:.6e} where "
            f"the finite differences of its launches give {fd_all:.6e}, by array: {', '.join(mismatches)}."
        )


@pytest.fixture(autouse=True)
def adjoint_check(request, precision, monkeypatch):
    # Dot-product test of every reversed LaunchRecorder entry against fourth-order finite differences of its launches
    # (double precision only). Consecutive entries coupled across gauge or overwrite/scatter boundaries (grid reset ->
    # SVD -> P2G, or rigid smooth acceleration -> implicit MPM coupled Newton overwrite) are checked together as one
    # window so the solver code stays untouched.
    markers = list(request.node.iter_markers("no_adjoint_check"))
    if precision != "64" or any(not marker.args for marker in markers):
        yield
        return

    RTOL = 2e-7
    GROUPED_SEQUENCES = (
        ("kernel_reset_grid", "kernel_svd", "kernel_transfer_particles_to_grid"),
        ("kernel_compute_smooth_qacc", "kernel_sort_particles"),
    )
    skipped_kernels = frozenset(name for marker in markers for name in marker.args)

    orig_insert, orig_reverse, orig_paused = operator.attrgetter("insert", "reverse", "paused")(LaunchRecorder)
    orig_replayed_call = ReplayedFunction.__call__
    entries_checked: weakref.WeakKeyDictionary[LaunchRecorder, dict[int, _CheckedEntry]] = weakref.WeakKeyDictionary()
    recorders_paused: weakref.WeakSet[LaunchRecorder] = weakref.WeakSet()
    launch_info_cache: dict[tuple, tuple[dict[int, _CheckedArray], list]] = {}

    @contextlib.contextmanager
    def checked_paused(recorder):
        recorders_paused.add(recorder)
        try:
            with orig_paused(recorder):
                yield
        finally:
            recorders_paused.discard(recorder)

    def checked_insert(recorder, kernel, args):
        orig_insert(recorder, kernel, args)
        if recorder in recorders_paused or not recorder.entries:
            return
        entry = recorder.entries[-1]
        if not (entry.is_autodiff or entry.backward is not None):
            return
        key = kernel.ensure_compiled(*args)
        structs = [arg for arg in args if dataclasses.is_dataclass(arg)]
        launch_key = (key, *(id(struct) for struct in structs))
        launch_info = launch_info_cache.get(launch_key)
        if launch_info is None:
            used_argument_paths = kernel._used_py_dataclass_parameters_by_key_enforcing.get(key)
            paths_written = get_accessed_paths(kernel.func, args[0] if kernel.is_classkernel else None).paths_written
            arrays_with_grad, arrays_written = {}, []
            for arg_meta, arg in zip(kernel._declared_arg_metas, args):
                if dataclasses.is_dataclass(arg):
                    for path, array in iter_state_arrays(arg):
                        path = (arg_meta.name, *path)
                        if used_argument_paths is None or path in used_argument_paths:
                            if array.has_grad():
                                arrays_with_grad[id(array)] = _CheckedArray(array, ".".join(path))
                            if path in paths_written:
                                arrays_written.append(array)
            launch_info = (arrays_with_grad, arrays_written)
            launch_info_cache[launch_key] = launch_info
        arrays_with_grad, arrays_written = launch_info
        rec_entries = entries_checked.setdefault(recorder, {})
        checked = rec_entries.setdefault(len(recorder.entries) - 1, _CheckedEntry(arrays={}, values_before={}))
        checked.arrays.update(arrays_with_grad)
        with recorder.paused(), no_read_guard():
            for array in arrays_written:
                if id(array) not in checked.values_before:
                    checked.values_before[id(array)] = _SavedArray(array, qd_to_torch(array, copy=True))

    def checked_reverse(recorder, start: int = 0, stop: int | None = None):
        i_stop = len(recorder.entries) if stop is None else stop
        rec_entries = entries_checked.get(recorder, {})
        tensors_grad = {}
        while i_stop > start:
            i_start = i_stop - 1
            for seq in GROUPED_SEQUENCES:
                n_seq = len(seq)
                if i_stop - n_seq >= start and all(
                    recorder.entries[i_stop - n_seq + j].launches
                    and recorder.entries[i_stop - n_seq + j].launches[0][0].func.__name__ == seq[j]
                    for j in range(n_seq)
                ):
                    i_start = i_stop - n_seq
                    break
            launches, arrays, values_before = [], {}, {}
            for i_entry in range(i_start, i_stop):
                checked = rec_entries.pop(i_entry, None)
                if checked is not None:
                    launches.extend(recorder.entries[i_entry].launches)
                    arrays.update(checked.arrays)
                    for key, saved in checked.values_before.items():
                        values_before.setdefault(key, saved)
            is_skipped = any(kernel.func.__name__ in skipped_kernels for kernel, _ in launches)
            ctx = (
                _check_adjoint(launches, arrays, values_before, RTOL)
                if launches and not is_skipped
                else contextlib.nullcontext()
            )
            with ctx:
                slice_grads = orig_reverse(recorder, i_start, i_stop)
            for tensor_id, grad in slice_grads.items():
                if tensor_id in tensors_grad:
                    tensors_grad[tensor_id] = tensors_grad[tensor_id] + grad
                else:
                    tensors_grad[tensor_id] = grad
            i_stop = i_start
        return tensors_grad

    def checked_replayed_call(self, *args, **kwargs):
        record = bridge._REPLAY_RECORD.get()
        # Run the full function during recorded replays so FD reruns recompute outputs from perturbed inputs, while
        # keeping normal output saving during the forward pass.
        if record is not None and record.is_replaying:
            return self.__wrapped__(*args, **kwargs)
        return orig_replayed_call(self, *args, **kwargs)

    monkeypatch.setattr(LaunchRecorder, "insert", checked_insert)
    monkeypatch.setattr(LaunchRecorder, "reverse", checked_reverse)
    monkeypatch.setattr(LaunchRecorder, "paused", checked_paused)
    monkeypatch.setattr(ReplayedFunction, "__call__", checked_replayed_call)
    yield


def _add_hinge_arm(parent, body_name, pos, axis="0 1 0", joint_pos=None, **joint_kwargs):
    """Add a 1-DOF hinge arm link (y-axis hinge by default, capsule geom, explicit inertia) and return its body
    element."""
    body = ET.SubElement(parent, "body", name=body_name, pos=pos)
    if joint_pos is not None:
        joint_kwargs["pos"] = joint_pos
    ET.SubElement(body, "joint", type="hinge", axis=axis, **joint_kwargs)
    ET.SubElement(body, "inertial", mass="0.5", pos="0.1 0 0", diaginertia="0.01 0.01 0.01")
    ET.SubElement(body, "geom", type="capsule", fromto="0 0 0 0.2 0 0", size="0.02", contype="0", conaffinity="0")
    return body


@pytest.fixture(scope="session")
def grad_free():
    mjcf = ET.Element("mujoco", model="free")
    worldbody = ET.SubElement(mjcf, "worldbody")
    body = ET.SubElement(worldbody, "body", name="chassis", pos="0 0 0")
    # The anisotropic inertia, the fixed child moving the center of mass off the joint origin and the armature coupling
    # the translation to the rotation drive every path of the midpoint integration of a free body
    ET.SubElement(body, "joint", type="free", armature="0.05")
    ET.SubElement(body, "inertial", mass="1.0", pos="0 0 0", diaginertia="0.1 0.2 0.3")
    ET.SubElement(body, "geom", type="box", size="0.1 0.1 0.1", contype="0", conaffinity="0")
    payload = ET.SubElement(body, "body", name="payload", pos="0.2 0.1 0")
    ET.SubElement(payload, "inertial", mass="0.5", pos="0 0 0", diaginertia="0.01 0.02 0.03")
    ET.SubElement(payload, "geom", type="sphere", size="0.05", contype="0", conaffinity="0")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def grad_revolute():
    mjcf = ET.Element("mujoco", model="revolute")
    worldbody = ET.SubElement(mjcf, "worldbody")
    _add_hinge_arm(worldbody, "arm", "0 0 0", stiffness="2.0")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def grad_fixed_base():
    mjcf = ET.Element("mujoco", model="fixed_base")
    worldbody = ET.SubElement(mjcf, "worldbody")
    # A world link carrying a non-colliding geom stays as a fixed root link (`fixed_root_idx == 0`) whose pose setters
    # move per env: `arm` hangs via a fixed child (`base`, same root), while `arm_root` hangs directly from the world
    # link as its own kinematic root (`root_idx == i_l` with `parent_idx == 0`).
    ET.SubElement(worldbody, "geom", type="sphere", size="0.02", contype="0", conaffinity="0")
    base = ET.SubElement(worldbody, "body", name="base", pos="0 0 0")
    ET.SubElement(base, "inertial", mass="1.0", pos="0 0 0", diaginertia="0.1 0.1 0.1")
    _add_hinge_arm(base, "arm", "0.2 0.1 0", joint_pos="-0.1 0 0", stiffness="2.0")
    _add_hinge_arm(worldbody, "arm_root", "-0.2 0.1 0", joint_pos="-0.1 0 0", stiffness="2.0")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def grad_revolute_free_frictionloss():
    mjcf = ET.Element("mujoco", model="revolute_free_frictionloss")
    worldbody = ET.SubElement(mjcf, "worldbody")
    _add_hinge_arm(worldbody, "arm", "0 0 0", frictionloss="0.5")
    # A free body away from the arm, whose midpoint integration reads the frictionloss force of its free joint
    body = ET.SubElement(worldbody, "body", name="box", pos="0.5 0 0")
    ET.SubElement(body, "joint", type="free", frictionloss="1.0")
    ET.SubElement(body, "inertial", mass="0.05", pos="0 0 0", diaginertia="0.005 0.01 0.015")
    ET.SubElement(body, "geom", type="box", size="0.04 0.04 0.04", contype="0", conaffinity="0")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def grad_prismatic():
    mjcf = ET.Element("mujoco", model="prismatic")
    worldbody = ET.SubElement(mjcf, "worldbody")
    body = ET.SubElement(worldbody, "body", name="slider", pos="0 0 0")
    ET.SubElement(body, "joint", type="slide", axis="1 0 0")
    ET.SubElement(body, "inertial", mass="0.5", pos="0 0 0", diaginertia="0.01 0.01 0.01")
    ET.SubElement(body, "geom", type="box", size="0.05 0.05 0.05", contype="0", conaffinity="0")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def grad_spherical():
    mjcf = ET.Element("mujoco", model="spherical")
    worldbody = ET.SubElement(mjcf, "worldbody")
    body = ET.SubElement(worldbody, "body", name="ball", pos="0 0 0")
    ET.SubElement(body, "joint", type="ball", stiffness="2.0")
    ET.SubElement(body, "inertial", mass="0.5", pos="0.1 0 0", diaginertia="0.01 0.01 0.01")
    ET.SubElement(body, "geom", type="capsule", fromto="0 0 0 0.2 0 0", size="0.02", contype="0", conaffinity="0")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def grad_slide_ball(grad_spherical):
    mjcf = ET.fromstring(grad_spherical)
    body = mjcf.find("worldbody/body")
    body.insert(0, ET.Element("joint", type="slide", axis="0 0 1"))
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def grad_free_with_revolute():
    mjcf = ET.Element("mujoco", model="free_with_child")
    worldbody = ET.SubElement(mjcf, "worldbody")
    chassis = ET.SubElement(worldbody, "body", name="chassis", pos="0 0 0")
    ET.SubElement(chassis, "freejoint")
    ET.SubElement(chassis, "inertial", mass="1.0", pos="0 0 0", diaginertia="0.1 0.1 0.1")
    ET.SubElement(chassis, "geom", type="box", size="0.1 0.1 0.1", contype="0", conaffinity="0")
    arm = ET.SubElement(chassis, "body", name="arm", pos="0.2 0 0")
    ET.SubElement(arm, "joint", type="hinge", axis="0 1 0")
    ET.SubElement(arm, "inertial", mass="0.5", pos="0.1 0 0", diaginertia="0.01 0.01 0.01")
    ET.SubElement(arm, "geom", type="capsule", fromto="0 0 0 0.2 0 0", size="0.02", contype="0", conaffinity="0")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def grad_free_with_hinge_ball_slide():
    # A free chassis carrying one arm per other joint type, so that every way of deriving dof positions from the
    # configuration is exercised: a coordinate, a coordinate offset by the neutral configuration, and Euler angles.
    mjcf = ET.Element("mujoco", model="free_with_hinge_ball_slide")
    worldbody = ET.SubElement(mjcf, "worldbody")
    chassis = ET.SubElement(worldbody, "body", name="chassis", pos="0 0 0.5")
    ET.SubElement(chassis, "freejoint")
    ET.SubElement(chassis, "inertial", mass="1.0", pos="0 0 0", diaginertia="0.1 0.1 0.1")
    ET.SubElement(chassis, "geom", type="box", size="0.1 0.1 0.1", contype="0", conaffinity="0")
    _add_hinge_arm(chassis, "hinge_arm", "0.1 0 0")
    for name, pos, joint_kwargs in (
        ("ball_arm", "-0.1 0 0", {"type": "ball"}),
        ("slide_arm", "0 0.1 0", {"type": "slide", "axis": "0 1 0"}),
    ):
        arm = ET.SubElement(chassis, "body", name=name, pos=pos)
        ET.SubElement(arm, "joint", **joint_kwargs)
        ET.SubElement(arm, "inertial", mass="0.5", pos="0.1 0 0", diaginertia="0.01 0.01 0.01")
        ET.SubElement(arm, "geom", type="capsule", fromto="0 0 0 0.2 0 0", size="0.02")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def grad_chain3():
    # Hinge -> offset slide -> hinge: the middle slide joint carries a position offset so its anchor depends on the
    # moving parent orientation, and the chain mixes joint types within one entity.
    mjcf = ET.Element("mujoco", model="chain3")
    worldbody = ET.SubElement(mjcf, "worldbody")
    parent = worldbody
    for name in ("l1", "l2", "l3"):
        body = ET.SubElement(parent, "body", name=name, pos="0 0 0" if name == "l1" else "0.2 0 0")
        if name == "l2":
            ET.SubElement(body, "joint", type="slide", axis="1 0 0", pos="0.05 0.02 0.03")
        else:
            ET.SubElement(body, "joint", type="hinge", axis="0 1 0")
        ET.SubElement(body, "inertial", mass="0.3", pos="0.1 0 0", diaginertia="0.005 0.005 0.005")
        ET.SubElement(body, "geom", type="capsule", fromto="0 0 0 0.2 0 0", size="0.02", contype="0", conaffinity="0")
        parent = body
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def grad_slider_limit():
    mjcf = ET.Element("mujoco", model="slider_limit")
    worldbody = ET.SubElement(mjcf, "worldbody")
    body = ET.SubElement(worldbody, "body", name="cart", pos="0 0 0")
    # A limit close to the origin keeps the rounding of the position under a finite difference small, and a soft one
    # keeps the final position sensitive to a force applied at any step of a rollout that ends on it.
    ET.SubElement(
        body, "joint", name="slider", type="slide", axis="1 0 0", range="-0.5 0.5", damping="0.0", solreflimit="0.15 1"
    )
    ET.SubElement(body, "inertial", pos="0 0 0", mass="1.0", diaginertia="1.0 1.0 1.0")
    ET.SubElement(body, "geom", type="box", size="0.25 0.25 0.1", contype="0", conaffinity="0")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def grad_hinge_pair_joint_eq_linear():
    mjcf = ET.Element("mujoco", model="hinge_pair_joint_eq_linear")
    worldbody = ET.SubElement(mjcf, "worldbody")
    arm1 = _add_hinge_arm(worldbody, "arm1", "0 0 0", name="j1")
    _add_hinge_arm(arm1, "arm2", "0.2 0 0", name="j2")
    equality = ET.SubElement(mjcf, "equality")
    ET.SubElement(
        equality, "joint", joint1="j1", joint2="j2", polycoef="0 1 0 0 0", solimp="0.95 0.99 0.001", solref="0.005 1"
    )
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def grad_hinge_pair_joint_eq_quadratic():
    mjcf = ET.Element("mujoco", model="hinge_pair_joint_eq_quadratic")
    worldbody = ET.SubElement(mjcf, "worldbody")
    arm1 = _add_hinge_arm(worldbody, "arm1", "0 0 0", name="j1")
    _add_hinge_arm(arm1, "arm2", "0.2 0 0", name="j2")
    equality = ET.SubElement(mjcf, "equality")
    ET.SubElement(
        equality, "joint", joint1="j1", joint2="j2", polycoef="0 1 0.5 0 0", solimp="0.95 0.99 0.001", solref="0.005 1"
    )
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def grad_hinge_joint_eq_constant():
    mjcf = ET.Element("mujoco", model="hinge_joint_eq_constant")
    worldbody = ET.SubElement(mjcf, "worldbody")
    _add_hinge_arm(worldbody, "arm1", "0 0 0", name="j1")
    _add_hinge_arm(worldbody, "arm2", "0.4 0 0", name="j2")
    equality = ET.SubElement(mjcf, "equality")
    ET.SubElement(equality, "joint", joint1="j1", polycoef="0.25 1 0 0 0", solimp="0.95 0.99 0.001", solref="0.005 1")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def grad_connect_loop():
    # arm2 hangs off arm1 and the connect closes the loop within one kinematic tree: the constraint rows then share
    # arm1's dof across both chains (dedup path) and both anchors move with the chain (velocity-product bias).
    mjcf = ET.Element("mujoco", model="connect_loop")
    worldbody = ET.SubElement(mjcf, "worldbody")
    arm1 = _add_hinge_arm(worldbody, "arm1", "0 0 0", name="j1")
    _add_hinge_arm(arm1, "arm2", "0.2 0 0", name="j2")
    equality = ET.SubElement(mjcf, "equality")
    ET.SubElement(
        equality, "connect", body1="arm2", body2="arm1", anchor="0.2 0 0", solimp="0.95 0.99 0.001", solref="0.005 1"
    )
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def grad_weld_pair():
    # arm2 hangs off arm1 about a skew axis and the weld ties it back to arm1: the constraint rows share arm1's dof
    # across both chains (dedup path), and the nested hinge's angular velocity-product bias (parent angular velocity
    # cross child axis) is nonzero. A weld between parallel-axis or single-hinge chains would leave the rotation
    # rows' velocity bias identically zero and its adjoint untested.
    mjcf = ET.Element("mujoco", model="weld_pair")
    worldbody = ET.SubElement(mjcf, "worldbody")
    arm1 = _add_hinge_arm(worldbody, "arm1", "0 0 0", name="j1")
    _add_hinge_arm(arm1, "arm2", "0.2 0 0", name="j2", axis="1 0 0")
    equality = ET.SubElement(mjcf, "equality")
    # relpose is the pose of body2 in body1's frame at the welded configuration; a wrong sign leaves the weld
    # violated at rest and turns the scenario into a violent snap instead of a hold.
    ET.SubElement(
        equality,
        "weld",
        body1="arm2",
        body2="arm1",
        relpose="-0.2 0 0 1 0 0 0",
        solimp="0.95 0.99 0.001",
        solref="0.005 1",
    )
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def grad_all_eq_fric():
    # Integration scene exercising every differentiated constraint group: frictionloss on j1, equality JOINT between
    # j1 and j2, equality CONNECT between arm3 and arm4, equality WELD between arm6's nested child and arm5. Each
    # group acts on a disjoint pair of links so the constraint solver faces a well-posed system within every pair.
    # The weld chain nests a skew-axis hinge (see grad_weld_pair) so its rotation rows carry a nonzero velocity bias
    # across two separate trees.
    mjcf = ET.Element("mujoco", model="all_eq_fric")
    worldbody = ET.SubElement(mjcf, "worldbody")
    _add_hinge_arm(worldbody, "arm1", "0 0 0", name="j1", frictionloss="0.5")
    for i_arm in range(2, 7):
        arm = _add_hinge_arm(worldbody, f"arm{i_arm}", f"0 {0.2 * (i_arm - 1):.1f} 0", name=f"j{i_arm}")
        if i_arm == 6:
            # Skew axis for a nonzero rotation-row velocity bias; the joint position offset keeps the hinge axis
            # off the welded point so the weld position rows engage (an axis through it leaves the spin resisted
            # only by the weak rotation rows and the chain winds up).
            _add_hinge_arm(arm, "arm6b", "0.2 0 0", name="j6b", axis="1 0 0", joint_pos="0.05 0.02 0.06")
    equality = ET.SubElement(mjcf, "equality")
    ET.SubElement(
        equality, "joint", joint1="j1", joint2="j2", polycoef="0 1 0 0 0", solimp="0.95 0.99 0.001", solref="0.005 1"
    )
    ET.SubElement(
        equality, "connect", body1="arm3", body2="arm4", anchor="0.2 0 0", solimp="0.95 0.99 0.001", solref="0.005 1"
    )
    # The softer solref keeps the 6-row weld on this three-dof chain clear of the stabilization stability
    # boundary (the shared 0.005 timeconst is clamped to 2 * substep_dt, which is marginal here).
    ET.SubElement(
        equality,
        "weld",
        body1="arm6b",
        body2="arm5",
        relpose="-0.2 -0.2 0 1 0 0 0",
        solimp="0.95 0.99 0.001",
        solref="0.02 1",
    )
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def grad_cartpole():
    mjcf = ET.Element("mujoco", model="cartpole")
    worldbody = ET.SubElement(mjcf, "worldbody")
    cart = ET.SubElement(worldbody, "body", name="cart", pos="0 0 0")
    # Same limit as grad_slider_limit, for the same reasons.
    ET.SubElement(
        cart, "joint", name="slider", type="slide", axis="1 0 0", range="-0.5 0.5", damping="0.0", solreflimit="0.15 1"
    )
    ET.SubElement(cart, "inertial", pos="0 0 0", mass="1.0", diaginertia="1.0 1.0 1.0")
    ET.SubElement(cart, "geom", type="box", size="0.25 0.25 0.1", contype="0", conaffinity="0", rgba="0 0 0.8 1")
    pole = ET.SubElement(cart, "body", name="pole", pos="0 0 0")
    ET.SubElement(pole, "joint", name="hinge", type="hinge", axis="0 1 0", damping="0.0")
    ET.SubElement(pole, "inertial", pos="0 0 0.5", mass="10.0", diaginertia="1.0 1.0 1.0")
    ET.SubElement(
        pole, "geom", type="box", pos="0 0 0.5", size="0.025 0.025 0.5", contype="0", conaffinity="0", rgba="1 1 1 1"
    )
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def grad_hopper():
    mjcf = ET.Element("mujoco", model="hopper")
    ET.SubElement(mjcf, "compiler", angle="radian")
    default = ET.SubElement(mjcf, "default")
    ET.SubElement(default, "joint", limited="true", armature="1", damping="1")
    ET.SubElement(default, "geom", condim="3", friction="0.9 0.005 0.0001")
    worldbody = ET.SubElement(mjcf, "worldbody")
    torso = ET.SubElement(worldbody, "body", name="torso", pos="0 0 1.25")
    root_kwargs = {"pos": "0 0 0", "limited": "false", "armature": "0", "damping": "0"}
    ET.SubElement(torso, "joint", name="rootx", axis="1 0 0", type="slide", **root_kwargs)
    ET.SubElement(torso, "joint", name="rootz", axis="0 0 1", type="slide", **root_kwargs)
    ET.SubElement(torso, "joint", name="rooty", axis="0 1 0", type="hinge", **root_kwargs)
    ET.SubElement(torso, "geom", name="torso_geom", type="capsule", size="0.05 0.2")
    thigh = ET.SubElement(torso, "body", name="thigh", pos="0 0 -0.2")
    ET.SubElement(thigh, "joint", name="thigh_joint", pos="0 0 0", axis="0 -1 0", type="hinge", range="-2.61799 0")
    ET.SubElement(thigh, "geom", name="thigh_geom", type="capsule", size="0.05 0.225", pos="0 0 -0.225")
    leg = ET.SubElement(thigh, "body", name="leg", pos="0 0 -0.7")
    ET.SubElement(leg, "joint", name="leg_joint", pos="0 0 0.25", axis="0 -1 0", type="hinge", range="-2.61799 0")
    ET.SubElement(leg, "geom", name="leg_geom", type="capsule", size="0.04 0.25")
    foot = ET.SubElement(leg, "body", name="foot", pos="0 0 -0.25")
    ET.SubElement(
        foot, "joint", name="foot_joint", pos="0 0 0", axis="0 -1 0", type="hinge", range="-0.785398 0.785398"
    )
    ET.SubElement(
        foot,
        "geom",
        name="foot_geom",
        type="capsule",
        size="0.06 0.195",
        pos="0.06 0 0",
        quat="0.707107 0 -0.707107 0",
        friction="2 0.005 0.0001",
    )
    return ET.tostring(mjcf, encoding="unicode")
