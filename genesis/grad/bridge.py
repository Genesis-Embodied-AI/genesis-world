"""
Torch autograd graph of a differentiable scene.

While torch records gradients, every operation on the state of a differentiable scene is one node of the torch autograd
graph. The adjoint of the state lives in the `.grad` fields of the solvers. Each node saves what its backward needs, so
a backward pass reaching part of a rollout runs the backward of that part alone.

A step saves the state it starts from, and its backward pass replays it from there while recording the kernels it
launches, then reverses them (see LaunchRecorder). The calls of the methods writing the state between two steps (see
'mutates') record the kernels they launch as they run, which their backward pass reverses (see 'RolloutGraph.run_call').
The queries of the state are nodes whose outputs track gradients, which the backward pass adds to the adjoint of what
they read.

The nodes are ordered by the state handle, a zero-dim tensor standing for the state of the scene: each operation takes
the current one and outputs the next, so autograd runs their backward passes in the reverse order of the operations.
Without gradient recording, a change of the state bumps the version of the current state handle instead, and a change
of the model or a reset bumps the version of the model handle every node saved, so a later backward through a node
they invalidate raises. Both handles live on `gs.device`: autograd runs a node on the worker thread of the device of
the gradients it receives, which is then the thread issuing the torch operations around it.
"""

import contextlib
import contextvars
import dataclasses
import functools
import inspect
import warnings
import weakref
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch.autograd.function import once_differentiable
from torch.autograd.graph import increment_version

import quadrants as qd
from quadrants.lang import impl
from quadrants.lang._quadrants_callable import QuadrantsCallable

import genesis as gs
from genesis.engine.state_change import has_tracked_tensor, no_read_guard, recorded_state_refreshes, untracked_launches
from genesis.utils.cache import OwnedCache
from genesis.utils.data import iter_state_arrays
from genesis.utils.kernel_access import get_accessed_paths
from genesis.utils.misc import _qd_bind_torch_view, qd_from_torch, qd_to_torch

if TYPE_CHECKING:
    from genesis.engine.solvers.base_solver import Solver


class Operation:
    """
    An operation on the state of a differentiable scene, recorded as one node of its autograd graph.

    `forward` runs the operation on the inputs of the node, which track no gradient inside it, and returns its outputs.
    `backward` receives the gradients of the outputs, None for those the loss does not reach, and returns those of the
    inputs, in order, the adjoint of the state flowing through the `.grad` fields of the solvers.
    """

    def forward(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        raise NotImplementedError

    def backward(self, *outputs_grad: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        raise NotImplementedError


class OperationNode(torch.autograd.Function):
    @staticmethod
    def forward(ctx, graph: "RolloutGraph", operation: Operation, state_handle, model_handle, *inputs: torch.Tensor):
        # The simulator owns the graph, so a strong reference would make a cycle that crosses the C++ autograd graph,
        # which the garbage collector cannot traverse: the scene would never be freed.
        ctx.graph = weakref.ref(graph)
        ctx.operation = operation
        ctx.set_materialize_grads(False)
        outputs = graph._run(operation.forward, *inputs)
        next_state_handle = state_handle.detach().clone()
        ctx.save_for_backward(next_state_handle, model_handle)
        return next_state_handle, *outputs

    @staticmethod
    @once_differentiable
    def backward(ctx, state_handle_grad: torch.Tensor | None, *outputs_grad: torch.Tensor | None):
        graph = ctx.graph()
        if graph is None:
            gs.raise_exception("Calling backward on a scene that has been destroyed since the rollout.")
        try:
            _ = ctx.saved_tensors
        except RuntimeError as e:
            gs.raise_exception_from(
                "The scene changed since this operation was recorded: its state was set while torch recorded no "
                "gradient, its model was modified, or it was reset. Call backward before any of them.",
                e,
            )
        graph._enter_pass()
        token = _LIVE_GRADS.set(graph._live_grads)
        try:
            inputs_grad = graph._run(ctx.operation.backward, *outputs_grad)
        finally:
            _LIVE_GRADS.reset(token)
        # The previous node runs its backward only if it receives a gradient for the state handle it returned
        if state_handle_grad is None:
            state_handle_grad = torch.zeros((), dtype=gs.tc_float, device=gs.device)
        return None, None, state_handle_grad, None, *inputs_grad


class RolloutGraph:
    """
    The autograd graph of the rollout of a differentiable scene.

    It holds the state handle the last recorded operation returned and the model handle every operation of the rollout
    saved, and bounds the backward passes through them: the first node a pass reaches calls `on_pass_start`, and
    `on_pass_end` runs once the pass is over.
    """

    def __init__(self, requires_grad: bool, on_pass_start: Callable[[], None], on_pass_end: Callable[[], None]):
        self._requires_grad = requires_grad
        self._on_pass_start = on_pass_start
        self._on_pass_end = on_pass_end
        self._state_handle: torch.Tensor | None = None
        self._model_handle: torch.Tensor | None = None
        # The backward pass running, identified by the graph task of the autograd engine executing it, and the
        # identities of the differentiable arrays whose adjoints may be non-zero during it
        self._pass_id = -1
        self._live_grads: set[int | object] = set()
        self._is_running_operation = False
        # The recorder of the calls since the last step, whether one of them is running, and the first entry of the
        # segment of it being recorded (see 'run_call')
        self._recorder: LaunchRecorder | None = None
        self._is_calling = False
        self._segment_start = 0
        self.restart()

    def restart(self):
        """Begin a new rollout, invalidating every operation of the previous one."""
        if self._requires_grad:
            if self._model_handle is not None:
                increment_version(self._model_handle)
            self._state_handle = torch.zeros((), dtype=gs.tc_float, device=gs.device, requires_grad=True)
            self._model_handle = torch.zeros((), dtype=gs.tc_float, device=gs.device)
            self._recorder = None

    @property
    def is_recording(self) -> bool:
        """
        Whether the operations on the state are recorded.

        A differentiable scene records them while torch records gradients, except those an operation being recorded
        runs itself, which it reverses as part of its own.
        """
        return self._requires_grad and torch.is_grad_enabled() and not self._is_running_operation

    def record(self, operation: Operation, *inputs: torch.Tensor) -> list[torch.Tensor]:
        """Run an operation on the state as one node of the graph, and return its outputs."""
        state_handle, *outputs = OperationNode.apply(self, operation, self._state_handle, self._model_handle, *inputs)
        self._state_handle = state_handle
        return outputs

    def record_step(self, operation: Operation) -> None:
        """Run a step as one node of the graph, which starts the recording of the calls after it anew."""
        self._recorder = None
        self.record(operation)

    def run_call(self, owner, method: Callable, args: tuple, kwargs: dict, *, differentiable: bool = True):
        """
        Run a call of a method writing the state, recording the kernels it launches for the backward pass.

        One recorder spans the calls between two steps, so that the arrays a call overwrites that an earlier one used
        are saved (see LaunchRecorder). The queries of the state the call makes cut it into segments, each one node of
        the graph between the nodes of the queries, which takes the torch tensors its launches used as inputs. An input
        tracking gradients that is not `differentiable` is refused. A call made by another one is part of it.
        """
        if not differentiable and has_tracked_tensor((*args, *kwargs.values())):
            gs.raise_exception("Gradients with respect to this input are not supported.")
        if self._is_calling:
            return method(owner, *args, **kwargs)
        if self._recorder is None:
            self._recorder = LaunchRecorder()
        self._is_calling = True
        self._segment_start = len(self._recorder.entries)
        try:
            with self._recorder:
                result = method(owner, *args, **kwargs)
        finally:
            self._is_calling = False
        self._record_segment()
        return result

    def record_read(self, solver: "Solver", tensors: tuple[torch.Tensor, ...], selection) -> None:
        """Record a query of the state as one node of the graph, which ends the segment of the call making it."""
        if self._is_calling:
            self._record_segment()
        self.record(ReadOperation(solver, tensors, selection))

    def _record_segment(self) -> None:
        """Record the launches of the call running since its last query of the state as one node of the graph."""
        start, stop = self._segment_start, len(self._recorder.entries)
        operation = SegmentOperation(self._recorder, start, stop)
        self.record(operation, *operation.inputs)
        self._segment_start = stop

    def mark_state_changed(self):
        """Invalidate the last operation recorded, for a change of the state torch records no gradient of."""
        if self._requires_grad and not self._is_running_operation:
            increment_version(self._state_handle)

    def invalidate(self) -> None:
        """Invalidate the whole rollout when a solver edits the model that every step would replay with.

        The change log calls this during the write. Backward may follow immediately, and Torch checks a node's
        saved tensors before its code runs.
        """
        if self._requires_grad and not self._is_running_operation:
            increment_version(self._model_handle)

    def _enter_pass(self):
        """Start a backward pass from zero adjoints the first time one of its nodes runs."""
        # The identity of the graph task running the pass, private torch API on which 'register_multi_grad_hook' relies
        pass_id = torch._C._current_graph_task_id()
        if pass_id != self._pass_id:
            self._pass_id = pass_id
            self._live_grads = set()
            self._on_pass_start()
            # FIXME: torch - 'torch.autograd.graph.queue_callback', the public alias of this call, is missing from the
            # releases of torch Genesis supports.
            torch.autograd.Variable._execution_engine.queue_callback(self._on_pass_end)

    def _run(self, operation_method, *args):
        """Run the forward or backward pass of a recorded operation, inside which no operation is recorded."""
        self._is_running_operation = True
        try:
            return operation_method(*args)
        finally:
            self._is_running_operation = False


class _CustomBackward(NamedTuple):
    """A custom backward registered for a Quadrants kernel (see 'register_custom_backward')."""

    call: Callable[..., None]
    """Invoker forwarding the forward launch arguments to the backward by parameter name."""
    kernel: QuadrantsCallable | None
    """Underlying backward kernel when registered directly, whose compiled paths narrow liveness and snapshots."""
    positions: tuple[int, ...]
    """Forward argument positions matching the backward kernel's parameters, in order."""


# The backward reversing the launches of a kernel, None for a kernel whose launches carry no gradient, by the Python
# function of the kernel (see 'no_grad' and 'register_custom_backward')
_KERNELS_BACKWARD: dict[Callable, _CustomBackward | None] = {}
# Argument overrides still use autodiff, including its collection of gradients for torch inputs.
_REVERSE_ARGUMENTS: dict[Callable, dict[int, bool | int | float]] = {}


def no_grad(kernel: Callable) -> Callable:
    """
    Declare that the launches of a kernel carry no gradient, such as the reset of a warm start or of error flags.

    A recorded launch of it is reversed by nothing, its overwrites being restored all the same (see LaunchRecorder). The
    tag goes above the kernel decorator.
    """
    _KERNELS_BACKWARD[kernel.fn] = None
    return kernel


def register_custom_backward(backward: Callable[..., None]) -> Callable[[Callable], Callable]:
    """
    Declare the backward reversing a kernel or a Python function launching kernels, which autodiff cannot derive.

    The backward takes the arguments of the call it needs, named as the parameters of the target, from the values the
    call left (see LaunchRecorder). On a kernel, the tag goes above the kernel decorator. On a Python function or
    method, the kernels launched during its call are grouped as one recorded entry.
    """
    backward_params = tuple(inspect.signature(backward).parameters)

    def decorator(target: Callable) -> Callable:
        if isinstance(target, QuadrantsCallable):
            # The position of each argument the backward takes among the parameters of the kernel
            names = list(inspect.signature(target.fn).parameters)
            positions = {name: names.index(name) for name in backward_params}

            def backward_by_name(*args):
                backward(**{name: args[i] for name, i in positions.items()})

            _KERNELS_BACKWARD[target.fn] = _CustomBackward(
                call=backward_by_name,
                kernel=backward if isinstance(backward, QuadrantsCallable) else None,
                positions=tuple(positions.values()),
            )
            return target

        signature = inspect.signature(target)
        assert all(name in signature.parameters for name in backward_params)

        @functools.wraps(target)
        def wrapper(*args, **kwargs):
            recorder = impl.get_runtime().target_tape
            if isinstance(recorder, LaunchRecorder):
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                backward_kwargs = {name: bound.arguments[name] for name in backward_params}
                with recorder.entry(functools.partial(backward, **backward_kwargs)):
                    return target(*args, **kwargs)
            return target(*args, **kwargs)

        return wrapper

    return decorator


def reversed_with(**overwrites: bool | int | float) -> Callable[[Callable], Callable]:
    """
    Declare that the launches of a kernel are reversed by its own autodiff, with some of their arguments overwritten.

    The arguments named in `overwrites` select an equivalent variant that autodiff can reverse. It may use different
    scratch space, so the recorder tracks the writes of the forward kernel and the reads of the reverse variant.
    The values are native Python scalars, as static arguments take. The tag goes above the kernel decorator.
    """
    assert all(isinstance(value, (bool, int, float)) for value in overwrites.values())

    def decorator(kernel: Callable) -> Callable:
        names = list(inspect.signature(kernel.fn).parameters)
        _REVERSE_ARGUMENTS[kernel.fn] = {names.index(name): value for name, value in overwrites.items()}
        return kernel

    return decorator


def _get_reverse_args(func: Callable, args: tuple) -> tuple:
    overrides = _REVERSE_ARGUMENTS.get(func)
    if overrides is None:
        return args
    reverse_args = list(args)
    for i, value in overrides.items():
        reverse_args[i] = value
    return tuple(reverse_args)


# The identities of the differentiable arrays whose adjoints may be non-zero in the running backward pass, None outside
# a RolloutGraph pass. `_ALL_LIVE` disables skipping conservatively if a custom solver seeds grads via a non-array key.
_LIVE_GRADS: contextvars.ContextVar[set[int | object] | None] = contextvars.ContextVar("live_grads", default=None)
_ALL_LIVE = object()

# The arrays of the state each launch uses and those it may write, by compiled kernel and struct arguments, each entry
# living as long as the structs
_LAUNCH_ARRAYS_CACHE = OwnedCache()


class _WriteTarget(NamedTuple):
    array_id: int
    """Identity of the underlying Quadrants array, shared by every view of its storage."""
    storage: qd.Tensor | qd.Field | qd.Ndarray | torch.Tensor
    """Torch view for a batched copy, or the Quadrants array for an individual copy."""


class LaunchRecorder:
    """
    Record the kernels launched in its context as entries it can reverse, a step or the calls between two steps.

    It stands for the autodiff tape of Quadrants, whose kernels hand it every forward launch before running it.
    Every launch is one entry, reversed by the autodiff of its kernel, unless it runs in a block opened by 'entry',
    whose launches form one entry. An entry is reversed at the values it left, as the autodiff of Quadrants expects,
    then the recorder restores the values needed to reverse the preceding entries.
    Before each launch, the recorder saves the arrays it writes that an earlier entry needs for its reversal. Writes
    come from the source of the kernel (see 'get_accessed_paths'), narrowed to the members its compiled form uses.
    For a kernel declared with 'reversed_with', the compiled reverse variant determines which members to preserve.
    A backward pass follows the autodiff convention of consuming and clearing the adjoints of the values a launch
    wrote. In the recorder's context, accessors take their kernel path, equivalent by contract to their view path,
    whose writes the recorder cannot see (see 'ZeroCopyMode').
    """

    # The autodiff tape of Quadrants reads it at every launch, and refuses the kernels captured as graphs when it holds
    validation = False

    def __init__(self):
        self.entries: list[RecordedEntry] = []
        self._previous_tape = None
        # The contexts the recorder enters with it
        self._contexts: contextlib.ExitStack | None = None
        # The torch tensors the launches took that tracked gradients without holding any (see '__enter__')
        self._tensors_without_grad: list[torch.Tensor] = []
        self._is_grouping = False
        # Whether the recorder is saving arrays, whose copy is a kernel launch of its own without zero-copy views
        self._is_saving = False
        # Arrays needed by earlier backward kernels, to save on their first overwrite in the open entry.
        self._arrays_to_save: set[int] = set()
        self._arrays_used_by_entry: set[int] = set()

    def __enter__(self) -> "LaunchRecorder":
        # The recorder of the calls between two steps is entered once per call, which a context allows once
        self._contexts = contextlib.ExitStack()
        self._contexts.enter_context(gs.use_zerocopy.disabled())
        self._contexts.enter_context(warnings.catch_warnings())
        # FIXME: quadrants#997 - a forward launch allocates the gradient of a torch tensor tracking gradients, which
        # torch warns about for a tensor derived from another one. The warning is silenced, the gradients taken back.
        warnings.filterwarnings("ignore", message="The .grad attribute of a Tensor that is not a leaf Tensor")
        # FIXME: quadrants#1000 - the launch hook of Quadrants is reachable only through this private runtime slot
        runtime = impl.get_runtime()
        self._previous_tape, runtime.target_tape = runtime.target_tape, self
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        impl.get_runtime().target_tape = self._previous_tape
        for tensor in self._tensors_without_grad:
            tensor.grad = None
        self._tensors_without_grad.clear()
        self._contexts.__exit__(exc_type, exc_value, traceback)

    def insert(self, kernel: Callable, args: tuple) -> None:
        """Record the launch of a kernel, before it runs (the hook of the autodiff tape of Quadrants)."""
        # The tape this recorder stands in for, such as the tracker of the change logs, sees every launch too
        if self._previous_tape is not None:
            self._previous_tape.insert(kernel, args)
        if self._is_saving:
            return
        for arg in args:
            if isinstance(arg, torch.Tensor) and arg.requires_grad and arg.grad is None:
                self._tensors_without_grad.append(arg)
        if not self._is_grouping:
            self._arrays_to_save |= self._arrays_used_by_entry
            self._arrays_used_by_entry.clear()
            # An explicit None skips reversal. Only an unregistered kernel defaults to autodiff.
            if kernel.func in _KERNELS_BACKWARD:
                custom_bw = _KERNELS_BACKWARD[kernel.func]
                entry = RecordedEntry(
                    is_autodiff=False, backward=None if custom_bw is None else custom_bw.call, backward_args=args
                )
            else:
                entry = RecordedEntry(is_autodiff=True)
            self.entries.append(entry)
        entry = self.entries[-1]
        entry.launches.append((kernel, args))
        # The arrays of the state the launch uses and those it may write are those its struct arguments hold, INFO and
        # CONSTANT apart, which a step never writes (see 'DataKind'). They depend on the compiled form of the kernel and
        # on the structs alone.
        key = kernel.ensure_compiled(*args)
        structs = [arg for arg in args if dataclasses.is_dataclass(arg)]
        # A rebuilt scene can reuse the old structs' ids while their cached entries still exist.
        launch_key = (key, entry.is_autodiff, *(weakref.ref(struct) for struct in structs))
        launch_arrays = _LAUNCH_ARRAYS_CACHE.find(launch_key)
        if launch_arrays is None:
            used_argument_paths = kernel._used_py_dataclass_parameters_by_key_enforcing.get(key)
            # Only save values the reversal can read. Restoring forward-only scratch can undo a kernel's
            # final clear and carry its partial sums into the next replay.
            reverse_paths = used_argument_paths
            custom_bw = _KERNELS_BACKWARD.get(kernel.func)
            if entry.is_autodiff and kernel.func in _REVERSE_ARGUMENTS:
                reverse_key = kernel.grad.ensure_compiled(*_get_reverse_args(kernel.func, args))
                reverse_paths = kernel.grad._used_py_dataclass_parameters_by_key_enforcing.get(reverse_key)
            elif custom_bw is not None and custom_bw.kernel is not None:
                bw_kernel = custom_bw.kernel._primal
                bw_args = tuple(args[i] for i in custom_bw.positions)
                bw_key = bw_kernel.ensure_compiled(*bw_args)
                reverse_paths = bw_kernel._used_py_dataclass_parameters_by_key_enforcing.get(bw_key)
            access = get_accessed_paths(kernel.func, args[0] if kernel.is_classkernel else None)
            paths_used, paths_written = access.paths_used, access.paths_written
            # A Python-function custom backward has no single compiled kernel, so fall back to the forward AST paths.
            is_custom_python = custom_bw is not None and custom_bw.kernel is None
            arrays_used, arrays_written, grad_arrays_used, grad_arrays_written = set(), [], set(), set()
            for arg_meta, arg in zip(kernel._declared_arg_metas, args):
                if dataclasses.is_dataclass(arg):
                    for path, array in iter_state_arrays(arg):
                        path = (arg_meta.name, *path)
                        array_id = id(array._impl if isinstance(array, qd.Tensor) else array)
                        # FIXME: quadrants#1001 - See the private-path workaround in state_change._resolve_paths.
                        used_in_reverse = reverse_paths is None or path in reverse_paths
                        if used_in_reverse:
                            arrays_used.add(array_id)
                        if path in paths_written and (used_argument_paths is None or path in used_argument_paths):
                            # Bind storage once without refreshing the array or recording another launch.
                            view = _qd_bind_torch_view(array)
                            arrays_written.append(_WriteTarget(array_id, storage=array if view is None else view))
                        if array.has_grad() and (
                            used_in_reverse
                            or (is_custom_python and any(path[:k] in paths_used for k in range(1, len(path) + 1)))
                        ):
                            grad_arrays_used.add(array_id)
                            if path in paths_written:
                                grad_arrays_written.add(array_id)
            launch_arrays = (arrays_used, arrays_written, grad_arrays_used, grad_arrays_written, paths_written)
            for struct in structs:
                _LAUNCH_ARRAYS_CACHE.own(struct, launch_key, launch_arrays)
        arrays_used, arrays_written, grad_arrays_used, grad_arrays_written, paths_written = launch_arrays
        entry.grad_arrays_used.update(grad_arrays_used)
        entry.grad_arrays_written.update(grad_arrays_written)
        # A bare array argument may change on every launch with the same compiled key. Track it here without
        # modifying the cached lists of struct members.
        is_reversible = entry.is_autodiff or entry.backward is not None
        for arg_meta, arg in zip(kernel._declared_arg_metas, args):
            if isinstance(arg, (qd.Tensor, qd.Field, qd.Ndarray)):
                array_id = id(arg._impl if isinstance(arg, qd.Tensor) else arg)
                if is_reversible:
                    self._arrays_used_by_entry.add(array_id)
                is_written = (arg_meta.name,) in paths_written
                if is_written:
                    arrays_written = [*arrays_written, _WriteTarget(array_id, arg)]
                if arg.has_grad():
                    entry.grad_arrays_used.add(array_id)
                    if is_written:
                        entry.grad_arrays_written.add(array_id)
        # Save the value before the first write, even if several launches in this entry overwrite the same array.
        # A partial write needs the original array as it stands (see 'no_read_guard').
        if arrays_written and self._arrays_to_save:
            views = []
            arrays = []
            for array_id, target in arrays_written:
                if array_id in self._arrays_to_save:
                    self._arrays_to_save.remove(array_id)
                    if isinstance(target, torch.Tensor):
                        entry.views[array_id] = target
                        views.append(target)
                    else:
                        arrays.append(target)
            if arrays:
                with self.paused(), no_read_guard():
                    for array in arrays:
                        entry.arrays_saved.append((array, qd_to_torch(array, copy=True)))
            if views:
                copies = [torch.empty_like(view) for view in views]
                if gs.backend == gs.metal:
                    qd.sync()
                torch._foreach_copy_(copies, views)
                if gs.backend == gs.metal:
                    torch.mps.synchronize()
                entry.copies.extend(copies)
        if is_reversible:
            self._arrays_used_by_entry |= arrays_used

    @contextlib.contextmanager
    def paused(self) -> Iterator[None]:
        """Leave the kernels launched in the block out of the recording, such as the copies of arrays it makes."""
        self._is_saving = True
        try:
            yield
        finally:
            self._is_saving = False

    @contextlib.contextmanager
    def entry(self, backward: Callable[..., None] | None, *args) -> Iterator[None]:
        """
        Record the kernels launched in the block as one entry, reversed by `backward` called with `args`.

        `backward` is None for launches without gradient.
        """
        assert not self._is_grouping, "A block recording one entry cannot open inside another."
        self._arrays_to_save |= self._arrays_used_by_entry
        self._arrays_used_by_entry.clear()
        self.entries.append(RecordedEntry(is_autodiff=False, backward=backward, backward_args=args))
        self._is_grouping = True
        try:
            yield
        finally:
            self._is_grouping = False

    # The reversal puts the arrays back as the recorded launches found them. A launch the change log tracked would take
    # a restore for a write, then refresh the derived arrays the next launch reads, overwriting the values the reversal
    # put back with values computed from a state restored halfway.
    @untracked_launches()
    def reverse(self, start: int = 0, stop: int | None = None) -> dict[int, torch.Tensor]:
        """
        Run the entries in reverse order, restoring the arrays each backward pass needs.

        `start` and `stop` bound the entries reversed, all of them by default. Returns the gradients the reversal gives
        the torch tensors tracking gradients the launches take, by identity of the tensor.
        """
        live_grads = _LIVE_GRADS.get()
        tensors_grad = {}
        # The zero-copy restores of consecutive entries flush once, before the next launch reading them
        is_sync_pending = False
        for entry in reversed(self.entries[start:stop]):
            is_live = (
                live_grads is None or _ALL_LIVE in live_grads or not live_grads.isdisjoint(entry.grad_arrays_written)
            )
            has_backward = is_live and (entry.is_autodiff or entry.backward is not None)
            # Restoring an array without a view may launch a Quadrants copy too.
            if is_sync_pending and (has_backward or entry.arrays_saved):
                torch.mps.synchronize()
                is_sync_pending = False
            if has_backward:
                if entry.is_autodiff:
                    for kernel, args in reversed(entry.launches):
                        # A torch tensor tracking gradients is reversed through a leaf standing for it, which collects
                        # its gradient
                        leaves = {
                            id(arg): arg.detach().requires_grad_()
                            for arg in args
                            if isinstance(arg, torch.Tensor) and arg.requires_grad
                        }
                        args = _get_reverse_args(kernel.func, args)
                        if leaves:
                            args = tuple(leaves.get(id(arg), arg) for arg in args)
                        kernel.grad(*args)
                        for tensor_id, leaf in leaves.items():
                            if tensor_id in tensors_grad:
                                tensors_grad[tensor_id] = tensors_grad[tensor_id] + leaf.grad
                            else:
                                tensors_grad[tensor_id] = leaf.grad
                else:
                    entry.backward(*entry.backward_args)
                if live_grads is not None:
                    live_grads.update(entry.grad_arrays_used)
            for array, value in entry.arrays_saved:
                qd_from_torch(array, value)
            if entry.views:
                if gs.backend == gs.metal and not is_sync_pending:
                    qd.sync()
                torch._foreach_copy_(list(entry.views.values()), entry.copies)
            if entry.views or (entry.arrays_saved and gs.use_zerocopy.is_supported):
                is_sync_pending = gs.backend == gs.metal
        if is_sync_pending:
            torch.mps.synchronize()
        return tensors_grad


@dataclasses.dataclass(slots=True, eq=False)
class RecordedEntry:
    """
    An entry of a recorded step: its launches, whether autodiff reverses them, the backward reversing them otherwise
    (None without gradient) with its arguments, the arrays it overwrites with their values before it, and the
    identities of the differentiable arrays its launches use and write.
    """

    is_autodiff: bool
    backward: Callable[..., None] | None = None
    backward_args: tuple = ()
    launches: list[tuple[Callable, tuple]] = dataclasses.field(default_factory=list)
    views: dict[int, torch.Tensor] = dataclasses.field(default_factory=dict)
    """Writable Torch views keyed by array identity, in the order of the first write to each array."""
    copies: list[torch.Tensor] = dataclasses.field(default_factory=list)
    """Values before the first write, in the insertion order of `views` for the batched restore."""
    arrays_saved: list[tuple[qd.Tensor | qd.Field | qd.Ndarray, torch.Tensor]] = dataclasses.field(default_factory=list)
    grad_arrays_used: set[int] = dataclasses.field(default_factory=set)
    grad_arrays_written: set[int] = dataclasses.field(default_factory=set)


def is_recording_launches() -> bool:
    """Whether the kernels being launched are recorded for the backward pass of a step (see LaunchRecorder)."""
    return isinstance(impl.get_runtime().target_tape, LaunchRecorder)


# The record of the step being recorded or replayed, None outside of them (see 'ReplayRecord')
_REPLAY_RECORD: contextvars.ContextVar["ReplayRecord | None"] = contextvars.ContextVar("replay_record", default=None)


class ReplayRecord:
    """
    The outputs of the calls of the functions declared 'replayed_by' during a step, substep by substep, in call order.

    The step saves them as it runs (see 'saving'), and its backward pass writes them back as it replays the step, each
    call of such a function running its shortcut instead (see 'replaying').
    """

    def __init__(self, n_substeps: int):
        self._substeps_outputs: list[list[list[torch.Tensor]]] = [[] for _ in range(n_substeps)]
        # The refreshes of the state each substep ran and their environments, which its replay runs again (see
        # 'recorded_state_refreshes')
        self._substeps_state_refreshes: list[dict] = [{} for _ in range(n_substeps)]
        # The outputs of the calls of the substep being run, and the index of the next call while it is replayed
        self._outputs: list[list[torch.Tensor]] = []
        self._i_call: int | None = None

    @contextlib.contextmanager
    def saving(self, i_substep: int) -> Iterator[None]:
        """Save the outputs of every call of a function declared 'replayed_by' in the block, the given substep."""
        self._outputs = self._substeps_outputs[i_substep]
        self._outputs.clear()
        self._i_call = None
        args_by_refresh = self._substeps_state_refreshes[i_substep]
        args_by_refresh.clear()
        token = _REPLAY_RECORD.set(self)
        try:
            with recorded_state_refreshes(args_by_refresh):
                yield
        finally:
            _REPLAY_RECORD.reset(token)

    @contextlib.contextmanager
    def replaying(self, i_substep: int) -> Iterator[None]:
        """Replay the given substep in the block, from the outputs 'saving' saved for it."""
        self._outputs = self._substeps_outputs[i_substep]
        self._i_call = 0
        token = _REPLAY_RECORD.set(self)
        try:
            # A replay consumes the refreshes of the state it runs, and the backward pass replays a substep twice
            with recorded_state_refreshes(
                dict(self._substeps_state_refreshes[i_substep]), run_replayed=_run_unrecorded
            ):
                yield
        finally:
            _REPLAY_RECORD.reset(token)

    @property
    def is_replaying(self) -> bool:
        """Whether the substep being run is replayed."""
        return self._i_call is not None

    def save_outputs(self, arrays: list) -> None:
        """Copy the outputs of a call, as it left them, on the device."""
        self._outputs.append([qd_to_torch(array, copy=True) for array in arrays])

    def load_outputs(self, arrays: list) -> None:
        """Write back the outputs the next call of the substep left, as its replay starts."""
        values = self._outputs[self._i_call]
        self._i_call += 1
        # A write is a kernel launch without zero-copy views, which the replay of the step reverses nothing of
        recorder = impl.get_runtime().target_tape
        with recorder.paused() if isinstance(recorder, LaunchRecorder) else contextlib.nullcontext():
            for array, value in zip(arrays, values):
                qd_from_torch(array, value)
        if gs.use_zerocopy.is_supported and gs.backend == gs.metal:
            torch.mps.synchronize()


def _run_unrecorded(refresh: Callable[..., None], args: tuple) -> None:
    """Run a refresh of the state the replay of a step runs again, as the forward pass of the step left the state.

    It writes what the replay restores, which its reversal leaves alone: the adjoints of the arrays it writes are those
    the backward pass of the step before cleared, as its forward pass ended (see 'Simulator._reverse'). Its launches go
    untracked, so that no refresh they would trigger escapes the recording.
    """
    recorder = impl.get_runtime().target_tape
    with recorder.paused() if isinstance(recorder, LaunchRecorder) else contextlib.nullcontext(), untracked_launches():
        refresh(*args)


class ReplayedFunction:
    """
    A function declared 'replayed_by', which it stands for: every attribute other than the call is the function's own,
    such as the registration of the arms of a dispatcher.
    """

    def __init__(self, func: Callable, shortcut: Callable, outputs: tuple[str, ...]):
        # The attributes of the function are read through it rather than copied, which would leave the copies of those
        # it reassigns stale
        functools.update_wrapper(self, func, updated=())
        # The shortcut takes the arguments of the function, whose own signature a dispatcher hides behind its call
        self._signature = inspect.signature(shortcut)
        self._shortcut = shortcut
        self._paths = [path.split(".") for path in outputs]

    def __call__(self, *args, **kwargs):
        record = _REPLAY_RECORD.get()
        if record is None:
            return self.__wrapped__(*args, **kwargs)
        arguments = self._signature.bind(*args, **kwargs).arguments
        arrays = [functools.reduce(getattr, path[1:], arguments[path[0]]) for path in self._paths]
        if record.is_replaying:
            record.load_outputs(arrays)
            return self._shortcut(*args, **kwargs)
        result = self.__wrapped__(*args, **kwargs)
        record.save_outputs(arrays)
        return result

    def __getattr__(self, name: str):
        return getattr(self.__wrapped__, name)


def replayed_by(shortcut: Callable, *, outputs: tuple[str, ...]) -> Callable[[Callable], ReplayedFunction]:
    """
    Declare the shortcut replaying a function in the backward pass of a step, from the outputs the function left.

    While a step is recorded, the arrays `outputs` names are saved as each call of the function leaves them. As the
    backward pass replays the step, each call writes them back and runs the shortcut instead, which takes the same
    arguments and recomputes from them whatever else of the function the step reads (see 'ReplayRecord'). Each output
    is named by its path from an argument, such as 'constraint_state.qacc'. The tag goes above the other tags of the
    function.
    """
    return functools.partial(ReplayedFunction, shortcut=shortcut, outputs=outputs)


class SegmentOperation(Operation):
    """
    The launches of a call between two of its queries of the state, as one operation of the graph (see 'run_call').

    The launches ran as they were recorded, so the forward pass does nothing. The inputs are the torch tensors tracking
    gradients the launches took, whose gradients the backward pass returns, torch carrying them back to the values of
    the call and to the queries the tensors derive from.
    """

    def __init__(self, recorder: LaunchRecorder, start: int, stop: int):
        self._recorder = recorder
        self._start = start
        self._stop = stop
        self.inputs = tuple(
            {
                id(arg): arg
                for entry in recorder.entries[start:stop]
                for _, args in entry.launches
                for arg in args
                if isinstance(arg, torch.Tensor) and arg.requires_grad
            }.values()
        )

    def forward(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return ()

    def backward(self) -> tuple[torch.Tensor | None, ...]:
        tensors_grad = self._recorder.reverse(self._start, self._stop)
        return tuple([tensors_grad.get(id(tensor)) for tensor in self.inputs])


class ReadOperation(Operation):
    """
    A query of the state, whose outputs are its tensors tracking gradients.

    The backward pass hands their gradients, None for those the loss does not reach, to the `add_grad_from_state` of the
    solver that read them, with the selection of the state they cover, which only the solver interprets.
    """

    def __init__(self, solver: "Solver", tensors: tuple[torch.Tensor, ...], selection):
        # See OperationNode for the weak reference
        self._solver = weakref.proxy(solver)
        self._tensors = tensors
        self._selection = selection

    def forward(self) -> tuple[torch.Tensor, ...]:
        # A tensor a node returns without taking it as input becomes an output of the node itself, through which torch
        # routes the gradient of the loss. The node keeps no reference to it, which would outlive the rollout.
        tensors, self._tensors = self._tensors, None
        return tensors

    def backward(self, *outputs_grad: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        if all([grad is None for grad in outputs_grad]):
            return ()
        grads = tuple([None if grad is None else grad.contiguous() for grad in outputs_grad])
        self._solver.add_grad_from_state(grads, self._selection)
        live_grads = _LIVE_GRADS.get()
        if live_grads is not None:
            if isinstance(self._selection, tuple):
                for item, grad in zip(self._selection, grads):
                    if grad is not None and grad.numel() > 0:
                        if isinstance(item, (qd.Tensor, qd.Field, qd.Ndarray)):
                            live_grads.add(id(item._impl if isinstance(item, qd.Tensor) else item))
                        else:
                            live_grads.add(_ALL_LIVE)
                            break
            else:
                live_grads.add(_ALL_LIVE)
        return ()
