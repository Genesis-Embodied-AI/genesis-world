import dataclasses
import functools
import weakref
from collections.abc import Callable, Iterator, Sequence
from enum import IntFlag
from typing import TYPE_CHECKING, ClassVar, Generic, TypeVar, overload

import numpy as np
import torch

import quadrants as qd

import genesis as gs
from genesis.engine.entities.base_entity import Entity, EntityDescription
from genesis.engine.force_fields import ForceField, ForceFields
from genesis.engine.state_change import (
    REFRESH_POLICY,
    ChangeLog,
    ItemsMask,
    TrackableMixin,
    check_state_refreshes,
    maybe_refresh,
    mutates,
    no_read_guard,
    untracked_launches,
)
from genesis.engine.states import SystemCheckpoint
from genesis.grad.bridge import RolloutGraph, no_grad
from genesis.options.solvers import SolverOptions
from genesis.repr_base import RBC
from genesis.utils.cache import OwnedCache
from genesis.utils.data import (
    CHECKPOINT_KINDS,
    ENVS,
    ArrayItem,
    ConfigItem,
    Data,
    DataItem,
    DataKind,
    copy_data,
    eoa,
    field,
    fill_data,
)
from genesis.utils.misc import (
    BatchedMixin,
    BuildableMixin,
    _qd_bind_torch_view,
    assign_indexed_tensor,
    broadcast_tensor,
    data_to_array,
    drop_repeated_index,
    indices_to_mask,
    qd_add_grad,
    qd_from_torch,
    qd_to_numpy,
    qd_to_torch,
    read_indexed_tensor,
    sanitize_index,
)
from genesis.utils.registry import Registry

if TYPE_CHECKING:
    from genesis.engine.render_context import ScopedRenderContext
    from genesis.engine.simulator import Simulator


OptionsT = TypeVar("OptionsT", bound=SolverOptions)

# The bits of an errno: those of an int32 without its sign bit, the flags being int32 kernel literals
ERRNO_BITS = 31


class BACKWARD_ERROR_CODE(IntFlag):
    """The error flags every solver tracking gradients holds in its errno beside its own, which the backward pass writes.

    They take the lowest bits, those of each solver starting above them (see ERROR_CODE).
    """

    INVALID_GRAD_NAN = 0b00000000000000000000000000000001


class ERROR_CODE(IntFlag):
    """Base of the error flags of one solver, whose members take successive bits above those of BACKWARD_ERROR_CODE.

    Each solver declares its own flags in a subclass with auto(), in declaration order, the subclass raising at
    creation past the bits of an errno (see ERRNO_BITS). Python refuses to subclass an enum that holds members, so the
    flags of the backward pass stay apart in BACKWARD_ERROR_CODE rather than in this base.
    """

    @staticmethod
    def _generate_next_value_(name: str, start: int, count: int, last_values: list[int]) -> int:
        bit = max(BACKWARD_ERROR_CODE).bit_length() + count
        if bit >= ERRNO_BITS:
            raise TypeError(f"'{name}' exceeds the {ERRNO_BITS} bits of an errno.")
        return 1 << bit


class SimulatorState(Data, kind=DataKind.SCRATCH):
    """
    Runtime state of the simulator that the kernels of the solvers read.

    `t` is the time of the substep being run in each environment, in seconds, written at the start of every substep from
    the steps the environment counted (see 'Simulator.get_time'), since the environments step and reset independently.
    """

    t: qd.Tensor = field(float, shape=(ENVS,))


@dataclasses.dataclass(frozen=True)
class Coupling:
    """What the coupler of a scene does to the solvers it couples, which every solver knows before it builds.

    A coupler class states it for a scene from its options and the entities of the scene (see
    'Coupler.resolve_coupling'), so that a solver adapts to any coupler without knowing its class.
    """

    is_lone_solver_coupled: bool = True
    """Whether the coupler takes part in a scene with a single active solver able to step alone.

    The steps of such a scene skip the coupler otherwise (see 'Solver.is_standalone').
    """
    has_rigid_coupling_forces: bool = False
    """Whether coupling forces act on the rigid links, waking the links they reach from hibernation."""
    is_rigid_constraint_solve_deferred: bool = False
    """Whether the coupler solves the constraints the rigid solver assembled together with its own coupling.

    The rigid solver runs its substep up to the assembly of the constraints before the coupling. 'Coupler.couple' then
    writes the solution into the state of the constraint solver (`qacc` and `qfrc_constraint`), or into the
    acceleration and the force of the dofs in a scene with `disable_constraint`. The rigid solver integrates it once the
    coupling is done.
    """
    is_fem_simulated: bool = False
    """Whether the coupler simulates the FEM entities itself, in place of the FEM solver.

    'Coupler.couple' then writes the velocity of every FEM vertex at the end of the substep (`vertices.vel_next`), which
    the FEM solver advances the positions with.
    """
    is_vertex_constraint_supported: bool = True
    """Whether the coupler supports constraining the vertices of the FEM entities."""

    # FIXME: The couplers of Genesis alone set the fields below, which take over part of the rigid solver itself instead
    # of coupling it with others. They go away with 'IPCCoupler' and once 'SAPCoupler' leaves the rigid contacts and
    # constraints to the rigid solver.
    # Whether the coupler solves the contacts and the constraints of the rigid entities, in place of the rigid solver,
    # which then neither detects collisions nor assembles constraints.
    _is_rigid_constraint_solved: bool = False
    # Whether the coupler moves the rigid bodies it couples before the rigid solver integrates its substep, which the
    # rigid solver then runs once the coupling is done.
    _is_rigid_substep_deferred: bool = False
    # Whether the coupler couples each rigid entity by the coupling type of its material ('RigidMaterial.coup_type'),
    # taking over the contacts of the links it couples.
    _is_coup_type_honored: bool = False
    # Whether the coupler solves the motion of the FEM vertices from their momentum residual, which spares the free
    # solve of the implicit FEM solver.
    _is_fem_free_solve_skipped: bool = False


class TimeBasedMixin:
    """Integration interval of one solver, and the number of substeps it implies per scene step.

    Mixed into every solver whose options carry a `dt`.
    """

    _substeps: int
    _substep_dt: float

    def __init__(self, sim, options):
        """Compute how many substeps this solver runs per scene step, from the interval it integrates over.

        The count is `SimOptions.dt` divided by the interval the options of this solver ask for. A solver whose `dt`
        was left unset takes `SimOptions.substeps` instead. Since the substep loop advances every solver together,
        `Simulator.build` then checks that the active solvers all end up on the same count.
        """
        super().__init__(sim, options)
        self._substeps = max(1, round(sim.dt / options.dt)) if "dt" in options.model_fields_set else sim.substeps
        self._substep_dt = sim.dt / self._substeps
        self._sim_state: SimulatorState | None = None

    @property
    def substep_dt(self):
        return self._substep_dt

    @property
    def substeps(self):
        """The number of times this solver integrates per scene step."""
        return self._substeps


def _or_errno(errno: qd.Tensor, flags: torch.Tensor) -> None:
    errno_t = qd_to_torch(errno, copy=not gs.use_zerocopy)
    errno_t |= flags
    if not gs.use_zerocopy:
        qd_from_torch(errno, errno_t)
    elif gs.backend == gs.metal:
        torch.mps.synchronize()


class _AsyncErrno:
    """Page-locked host copy and synchronization state for non-blocking CUDA error checks."""

    __slots__ = ("host", "host_np", "device", "event", "context")

    def __init__(self, errno: qd.Tensor) -> None:
        self.host = torch.zeros((errno.shape[0],), dtype=gs.tc_int, pin_memory=True)
        self.host_np = self.host.numpy()
        self.device = qd_to_torch(errno, copy=False) if gs.use_zerocopy else None
        self.event = torch.cuda.Event()
        self.context: str | None = None


class ErrnoMixin:
    """The error flags a component writes per env from its kernels, raised at the beginning of the next step.

    Mixed into every solver, and into the couplers whose kernels flag errors of their own.
    """

    # The error flags the kernels write (sticky bitwise-OR per env, saved with DataKind.STATE), the report building
    # the message raised for each, and the CUDA-only async host-readout state (see 'register_errors').
    _errno: "qd.Tensor | None" = None
    _error_reports: dict[int, Callable[[], str]] = {}
    _errno_async: _AsyncErrno | None = None

    def register_errors(self, errno: qd.Tensor | None, reports: dict[int, Callable[[], str]]) -> None:
        """
        Declare the error flags the kernels of the component write per env, one bit per error, and the report of each.

        `errno` is a sticky `DataKind.STATE` array of the component (kernels bitwise-OR into it, and checkpoints save
        and restore it directly), or `None` when the component is unused and has no flags so its `reports` are not
        registered. 'check_errno' raises the message returned by the report of the first flagged error, in
        the order of `reports`. A report runs when its error raises, so that its message can name what the flags alone
        cannot tell apart, such as the environment past a capacity. The flags of the backward pass come after those of
        `reports`, as 'StepOperation.backward' sets them.
        """
        # Each error owns its bit, those of the backward pass included
        assert not reports.keys() & self._error_reports.keys(), f"{type(self).__name__} reuses a reserved error bit."
        if errno is None:
            return
        self._errno = errno
        self._error_reports = {**reports, **self._error_reports}
        if gs.device.type == "cuda" and self._error_reports and self._errno_async is None:
            self._errno_async = _AsyncErrno(errno)

    def get_error_envs_mask(self) -> torch.Tensor:
        """Return whether each env flagged an error since its last reset (see 'register_errors')."""
        if not self._error_reports or self._errno is None:
            return torch.zeros((self.n_envs_,), dtype=torch.bool, device=gs.device)
        return qd_to_torch(self._errno) > 0

    def flag_errno(self, code: int, envs_idx=None) -> None:
        """Flag the given error for the given envs, all of them if None, which 'check_errno' then raises."""
        # Update every env through a mask so indexing by a boolean mask avoids counting selected envs on the host
        if isinstance(envs_idx, torch.Tensor) and envs_idx.dtype == torch.bool:
            envs_is_flagged = envs_idx
        else:
            envs_is_flagged = torch.zeros((self.n_envs_,), dtype=torch.bool, device=gs.device)
            assign_indexed_tensor(envs_is_flagged, indices_to_mask(envs_idx), True)
        _or_errno(self._errno, torch.where(envs_is_flagged, code, 0))

    def clear_errno(self, envs_idx=None) -> None:
        """Clear the errors the component flagged for the given envs, all of them if None (see 'register_errors')."""
        if not self._error_reports or self._errno is None:
            return
        errno = qd_to_torch(self._errno, copy=not gs.use_zerocopy)
        if envs_idx is None:
            errno.zero_()
        else:
            assign_indexed_tensor(errno, indices_to_mask(envs_idx), 0)
        if not gs.use_zerocopy:
            qd_from_torch(self._errno, errno)
        elif gs.backend == gs.metal:
            torch.mps.synchronize()
        if self._errno_async is not None:
            self._errno_async.context = None

    def check_errno(self, blocking: bool = True, *, context: str | None = None) -> None:
        """
        Raise on the first error the component flagged since the last reset of each env (see 'register_errors').

        Without `blocking` on CUDA, the flags are copied to page-locked host memory without waiting for the device, and
        the copy the previous call enqueued is checked instead: an error raises one call later, with the context of the
        call that enqueued it, and the host only waits for the device when it runs ahead of it by more than the interval
        between two calls. A blocking check raises what no copy has reported yet with the context of the last one.
        `context` says where the check runs, ahead of the message. In a scene with parallel environments, the message
        ends with the environments flagged with the error it reports, summarized as numpy does beyond six of them.
        """
        if not self._error_reports or self._errno is None:
            return
        async_state = self._errno_async
        if not blocking and async_state is not None:
            async_state.event.synchronize()
            errno_envs = async_state.host_np
            has_error = bool(errno_envs.any())
            # A restore or clear since this copy was enqueued may have cleared the flagged envs on the device, while
            # other envs may still be flagged: confirm forward errors against the device right before raising, so
            # healthy runs pay no sync and restores/clears need no invalidation flag. Backward copies keep their
            # snapshot since the next reversed step restores '_errno'.
            if has_error and async_state.context is None:
                errno_envs = qd_to_numpy(self._errno)
                has_error = bool(errno_envs.any())
            context, async_state.context = async_state.context, context
            if not has_error:
                src = async_state.device if async_state.device is not None else qd_to_torch(self._errno)
                async_state.host.copy_(src, non_blocking=True)
                async_state.event.record()
                return
            # The flags stay raised on the device until a reset, so a copy that raises is cleared rather than renewed,
            # which spares raising it again once a valid state is set. The message reads the flags of the copy, which
            # its clearing overwrites.
            errno_envs = errno_envs.copy()
            async_state.host.zero_()
            async_state.context = None
            # During a backward pass, the next reversed step may have restored '_errno' since this copy was enqueued:
            # OR the deferred flags back so 'get_error_envs_mask' still reports the failing envs.
            if context is not None:
                _or_errno(self._errno, torch.as_tensor(errno_envs, dtype=gs.tc_int, device=gs.device))
        else:
            errno_envs = qd_to_numpy(self._errno)
            if async_state is not None:
                if context is None:
                    context = async_state.context
                async_state.context = None
            if not errno_envs.any():
                return
        errno = int(np.bitwise_or.reduce(errno_envs))
        for code, report in self._error_reports.items():
            if errno & code:
                message = report()
                if self.n_envs > 0:
                    envs_idx = np.flatnonzero(errno_envs & code)
                    envs_idx_str = np.array2string(envs_idx, separator=", ", threshold=6, edgeitems=3)
                    if envs_idx.size > 6:
                        envs_idx_str = f"({envs_idx.size}): {envs_idx_str}"
                    else:
                        envs_idx_str = f": {envs_idx_str}"
                    message = f"{message} Failing environments{envs_idx_str}."
                gs.raise_exception(message if context is None else f"{context}: {message}")


@dataclasses.dataclass(slots=True)
class _StateArrays:
    """The arrays in a snapshot, grouped by how to copy them."""

    items: list[DataItem] = dataclasses.field(default_factory=list)
    items_batched: list[ArrayItem] = dataclasses.field(default_factory=list)
    # A mask broadcasts over leading dimensions. Arrays with the same number of trailing dimensions share it.
    views_batched: dict[int, dict[str, torch.Tensor]] = dataclasses.field(default_factory=dict)
    # Copy all device views in one operation. Scalars and arrays without a view require individual copies.
    views: dict[str, torch.Tensor] = dataclasses.field(default_factory=dict)
    items_copied: list[DataItem] = dataclasses.field(default_factory=list)


class BoundaryItems:
    """Bind the views once after build. A fresh reset and a replay share the views of the state."""

    def __init__(self, data: Iterator[DataItem | ConfigItem]) -> None:
        self.initial = _StateArrays()
        self.replay = _StateArrays()
        # The backward pass checks gradients at each step. Its reductions need the environment first and at least
        # one trailing axis. A gradient without a zero-copy view is copied for each check.
        self.grads: list[torch.Tensor] = []
        self.items_grad_copied: list[ArrayItem] = []

        # 'iter_data' yields each gradient after its array. A step replay reads the array alone
        grad_names = set()
        for item in data:
            if isinstance(item, ConfigItem) or item.kind not in (DataKind.STATE, DataKind.WARM_START):
                continue
            view = None
            if isinstance(item, ArrayItem):
                if item.name in grad_names:
                    continue
                if isinstance(item.array, torch.Tensor):
                    if gs.use_zerocopy.is_supported and item.array.device == gs.device:
                        view = item.array
                else:
                    view = _qd_bind_torch_view(item.array)
                    if item.array.has_grad():
                        grad_names.add(f"{item.name}.grad")
                        grad = _qd_bind_torch_view(item.array.grad, transpose=True)
                        if grad is None:
                            self.items_grad_copied.append(item)
                        else:
                            self.grads.append(grad[..., None])
            for group in (self.initial, self.replay) if item.kind == DataKind.STATE else (self.replay,):
                group.items.append(item)
                if view is None:
                    group.items_copied.append(item)
                else:
                    group.views[item.name] = view
                if isinstance(item, ArrayItem) and item.envs_axis is not None:
                    group.items_batched.append(item)
                    if view is not None:
                        n_trailing = view.ndim - item.envs_axis - 1
                        group.views_batched.setdefault(n_trailing, {})[item.name] = view
        check_state_refreshes(self.replay.items)

    def save(self, *, initial: bool = False) -> SystemCheckpoint:
        """Copy the state on the device. Only the private build snapshot omits warm starts and may share storage."""
        kinds = frozenset((DataKind.STATE,)) if initial else frozenset((DataKind.STATE, DataKind.WARM_START))
        group = self.initial if initial else self.replay
        views = group.views
        arrays = {}
        if views:
            # The views read the arrays as the last kernel left them once it is done (see qd_to_torch)
            if gs.backend == gs.metal:
                qd.sync()
            if initial:
                # Only the private reset snapshot is read-only. Broadcasting small arrays costs more in lost
                # copy fusion than it saves on reset. Compare integer words so even signed zeros stay distinct.
                MIN_BYTES = 4 * 1024**2
                words = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
                views = views.copy()
                for item in group.items_batched:
                    view = views.get(item.name)
                    if view is None or view.nbytes <= MIN_BYTES or view.element_size() not in words:
                        continue
                    axis = item.envs_axis
                    if view.shape[axis] < 2:
                        continue
                    bits = view.view(words[view.element_size()])
                    first = bits.narrow(axis, start=0, length=1)
                    # CUDA compares through a byte per element. Limit that temporary to 4 MiB or one environment
                    chunk = max(1, MIN_BYTES // first.numel())
                    if all(torch.equal(part, first.expand_as(part)) for part in bits.split(chunk, dim=axis)):
                        views[item.name] = first.view(view.dtype)
            arrays = {name: torch.empty_like(view) for name, view in views.items()}
            torch._foreach_copy_(list(arrays.values()), list(views.values()))
            # The copy reads the arrays on the torch stream, before the next kernel writes them (see qd_zero_grad)
            if gs.backend == gs.metal:
                torch.mps.synchronize()
            if initial:
                for name, view in group.views.items():
                    if views[name] is not view:
                        arrays[name] = arrays[name].expand_as(view)
        arrays.update(copy_data(group.items_copied, to_torch=True))
        return SystemCheckpoint(arrays=arrays, configs={}, kinds=kinds)


class CheckpointMixin:
    """The checkpoint of a component whose whole state lives in its declared data, which it walks through 'data'.

    A component sets `is_checkpointable` to declare that its 'data' holds its whole state, every entry point of the
    protocol raising otherwise. Solvers, couplers and sensor arrays use this protocol. The scene controls which
    force fields are active across all solvers.
    """

    # Whether the arrays 'data' yields hold the whole state of the component, which a checkpoint then restores exactly
    is_checkpointable: bool = False
    _boundary_items: BoundaryItems | None = None

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield every array, scalar and static config the component holds, under the dotted name a checkpoint and a
        trajectory frame use for it (see 'iter_data').
        """
        gs.raise_exception(f"{type(self).__name__} cannot be checkpointed yet: its state lives outside its data.")

    def save_checkpoint(self, *, boundary_only: bool = False) -> SystemCheckpoint:
        """Return a checkpoint of the arrays this component holds, for 'load_checkpoint' to restore.

        A full checkpoint holds the arrays of every kind a step reads (see 'CHECKPOINT_KINDS'), including gradients.
        It keeps them on the device as Torch tensors when zero-copy views exist, so a save and a restore within one
        process stay off the host. Otherwise it copies them to NumPy arrays. Static configs record the build.

        A boundary checkpoint holds the state and warm starts between two steps, from which the backward pass
        replays a recorded step. It omits gradients and stays on the device on every backend.
        """
        if not self.is_checkpointable:
            gs.raise_exception(f"{type(self).__name__} cannot be checkpointed yet: its state lives outside its data.")
        if boundary_only:
            return self._boundary_items.save()

        configs = {}
        items = []
        for item in self.data:
            if isinstance(item, ConfigItem):
                configs[item.name] = item.config
            elif item.kind in CHECKPOINT_KINDS:
                items.append(item)
        arrays = copy_data(items, to_torch=gs.use_zerocopy.is_supported)
        return SystemCheckpoint(arrays=arrays, configs=configs, kinds=CHECKPOINT_KINDS)

    def load_checkpoint(
        self,
        checkpoint: SystemCheckpoint,
        *,
        boundary_only: bool = False,
        envs_idx: int | Sequence[int] | np.ndarray | torch.Tensor | None = None,
    ) -> list[DataItem]:
        """Write back the arrays of a checkpoint 'save_checkpoint' returned, rejecting a record read from another build.

        Nothing is notified to the subscribers (see 'mutates'). A component whose step reads a DERIVED array before
        recomputing it overrides this to recompute or invalidate that array when the record lacks DERIVED (see
        'DataKind'). On Metal, the caller synchronizes the torch stream before the next kernel (see 'fill_data').

        Parameters
        ----------
        checkpoint : SystemCheckpoint
            The checkpoint to write back.
        boundary_only : bool, optional
            Whether 'save_checkpoint' saved a boundary checkpoint. Defaults to False.
        envs_idx : None | int | array_like, optional
            The environments of a boundary checkpoint to write back, along the last index of every array of the state,
            all of them if None. Defaults to None.

        Returns
        -------
        items : list[DataItem]
            The items written back.
        """
        if not self.is_checkpointable:
            gs.raise_exception(f"{type(self).__name__} cannot be checkpointed yet: its state lives outside its data.")
        if not boundary_only:
            assert envs_idx is None
            items = [item for item in self.data if not isinstance(item, ConfigItem) and item.kind in checkpoint.kinds]
            fill_data(items, checkpoint.arrays)
            return items

        boundary = self._boundary_items
        group = boundary.replay if DataKind.WARM_START in checkpoint.kinds else boundary.initial
        if group.views and gs.backend == gs.metal:
            qd.sync()

        if envs_idx is None:
            # A boundary snapshot comes from this build, so the views can be written back in one fused copy.
            if group.views:
                torch._foreach_copy_(list(group.views.values()), [checkpoint.arrays[name] for name in group.views])
            if group.items_copied:
                arrays = {item.name: checkpoint.arrays[item.name] for item in group.items_copied}
                fill_data(group.items_copied, arrays)
            return group.items

        # Use the same mask on the source and destination, without reading the number of selected rows from the device.
        (index,) = indices_to_mask(envs_idx)
        if isinstance(index, torch.Tensor) and index.dtype == torch.bool:
            envs_mask = index
        else:
            envs_mask = torch.zeros(self.n_envs_, dtype=torch.bool, device=gs.device)
            assign_indexed_tensor(envs_mask, (index,), value=True)

        # Both sides of a boundary copy have the same shape, including a broadcast initial state.
        for n_trailing, views in group.views_batched.items():
            mask = envs_mask.view(-1, *(1,) * n_trailing)
            for name, view in views.items():
                torch.where(mask, checkpoint.arrays[name], view, out=view)

        # A field without a view is copied back whole, its other environments as they stand.
        if group.items_copied:
            items_copied = []
            arrays = {}
            for item in group.items_copied:
                if isinstance(item, ArrayItem) and item.envs_axis is not None:
                    target = data_to_array(item.array, to_torch=True, copy=True)
                    mask = (slice(None),) * item.envs_axis + (envs_mask,)
                    assign_indexed_tensor(target, mask, checkpoint.arrays[item.name])
                    items_copied.append(item)
                    arrays[item.name] = target
            if items_copied:
                fill_data(items_copied, arrays)
        # Shared arrays and scalars keep their values. Only report writes to the batched arrays.
        return group.items_batched

    def get_state(self) -> SystemCheckpoint:
        """Return the state the component holds between two steps, for 'set_state' to restore."""
        return self.save_checkpoint(boundary_only=True)

    def set_state(
        self, state: SystemCheckpoint, envs_idx: int | Sequence[int] | np.ndarray | torch.Tensor | None = None
    ) -> None:
        """
        Write back the state 'get_state' returned, for the given environments, all of them if None.

        The state is restored exactly as saved, the errors the component flagged for these environments included.
        """
        # The selection reaches the zero-copy views of the state as it came (see 'load_checkpoint')
        self._check_envs_idx(envs_idx)
        self.load_checkpoint(state, boundary_only=True, envs_idx=envs_idx)
        if gs.use_zerocopy.is_supported and gs.backend == gs.metal:
            torch.mps.synchronize()

    def __getstate__(self) -> SystemCheckpoint:
        """Return a SystemCheckpoint of this component, for '__setstate__' to restore (see 'CHECKPOINT_KINDS')."""
        return self.save_checkpoint()

    def __setstate__(self, state: SystemCheckpoint) -> None:
        """Write back the arrays of the kinds a record holds, rejecting a record read from another build."""
        self.load_checkpoint(state)


class GravityMixin(BuildableMixin):
    """Gravity of one solver: the buffer storing it, and the accessors reading and writing it.

    Mixed into every solver whose options carry a gravity vector.
    """

    _gravity: "qd.Tensor | None" = None

    def _build_gravity(self, gravity: qd.Tensor) -> None:
        """Fill the gravity buffer that the solver declares with the gravity of its options, in every environment.

        A solver holding no entity keeps no buffer, and its accessors then raise.
        """
        if not self.is_active:
            return
        self._gravity = gravity
        self._gravity.from_numpy(np.tile(np.array(self._options.gravity, dtype=gs.np_float), (self.n_envs_, 1)))

    @gs.assert_built
    @mutates
    def set_gravity(self, gravity, envs_idx=None):
        """
        Set the gravity acting on the entities of this solver, in m/s^2.

        Parameters
        ----------
        gravity : array_like, shape (3,) or (n_envs, 3)
            The gravity vector, one per environment when several are named.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        if self._gravity is None:
            gs.raise_exception(f"{type(self).__name__} holds no entity for a gravity to act on.")
        # Indices are not checked on purpose: deciding to raise means reading a comparison back from the device, which
        # syncs, and this may run every step.
        if gs.use_zerocopy:
            envs_mask = indices_to_mask(envs_idx)
            gravity_t = qd_to_torch(self._gravity, transpose=True, copy=False)
            assign_indexed_tensor(gravity_t, envs_mask, gravity)
            if gs.backend == gs.metal:
                torch.mps.synchronize()
            return

        envs_idx = self._sim.sanitize_envs_idx(envs_idx)
        gravity = broadcast_tensor(gravity, gs.tc_float, (len(envs_idx), 3), ("envs_idx", ""))
        kernel_set_gravity(gravity.contiguous(), envs_idx, self._gravity)

    def get_gravity(self, envs_idx=None, *, copy: bool | None = True):
        """
        Get the gravity acting on the entities of this solver, in m/s^2.

        Parameters
        ----------
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments are returned. Defaults to None.

        Returns
        -------
        gravity : torch.Tensor, shape (3,) or (n_envs, 3)
            The gravity vector of each environment.
        """
        if self._gravity is None:
            gs.raise_exception(f"{type(self).__name__} holds no entity for a gravity to act on.")
        gravity = qd_to_torch(self._gravity, envs_idx, transpose=True, copy=copy)
        return gravity[0] if self.n_envs == 0 else gravity


# FIXME: quadrants#1222 - Quadrants keys @qd.data_oriented template arguments on weakref rather than value equality, so
# ForceFields containers are shared via OwnedCache to keep the in-process kernel cache hot across interactive rebuilds.
_FORCE_FIELDS_CACHE = OwnedCache()


# The solver class of each class of solver options, as 'Solver.__init_subclass__' records it
SOLVERS_MAP: Registry[SolverOptions, "Solver"] = Registry()


class Solver(TrackableMixin, BuildableMixin, BatchedMixin, ErrnoMixin, CheckpointMixin, RBC, Generic[OptionsT]):
    """The solver simulating the entities of one kind in a scene.

    A solver class states the class of the options configuring it as its generic argument, such as
    ``class SPHSolver(ParticleSolver, Solver[SPHOptions])``. The simulator creates the solver registered for each of the
    solver options of the scene. A scene given a subclass of these options, which another solver class states, is
    simulated by that solver instead. Declaring such a solver changes nothing in the other scenes.
    """

    # Whether the solver supports a scene with `requires_grad`, which every active solver of such a scene must
    is_differentiable: bool = False
    # Whether the solver defines 'substep', advancing its entities over a whole substep without a coupler. The simulator
    # then runs nothing else in a scene where it is the only active solver, if the coupler has no part in such a scene
    # (see 'Coupling.is_lone_solver_coupled').
    is_standalone: ClassVar[bool] = False
    # The entity spec class whose entities the solver simulates, which the simulator dispatches on
    entity_spec_cls: ClassVar[type[gs.entities.Spec]]
    # The selector of the entities the solver simulates, which the entity selectors check and cast into as they resolve
    entity_selector_cls: ClassVar[type[gs.indices.Entity]] = gs.indices.Entity
    # Argument names of '@mutates' methods holding written item indices (see 'ChangeLog')
    items_args: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        SOLVERS_MAP.record(cls, Solver)

    def __init__(self, sim: "Simulator", options: OptionsT):
        self._uid = gs.UID()
        self._sim = sim
        self._options = options
        self._entities: list[Entity] = gs.List()

        # Whether the state of the solver tracks gradients, and the autograd graph of the simulator recording them
        self._requires_grad: bool = sim.options.requires_grad
        self._rollout_graph: RolloutGraph = sim._rollout_graph

        # Force fields added before build, frozen into a ForceFields container at build time for kernels to take as a
        # template. Shared via OwnedCache across live solvers and interactive rebuilds.
        self._added_force_fields: list[ForceField] = []
        self._force_fields: ForceFields | None = None

        # Set by the simulator right before the solver builds, every entity being known
        self._coupling: Coupling | None = None
        # 'Coupler.check_entity', which the simulator sets once it created the coupler, before any entity
        self._check_entity: Callable[[EntityDescription], None] | None = None

        # The part of the render context the solver draws, set as it builds
        self.render_context: "ScopedRenderContext | None" = None

    def load_checkpoint(
        self,
        checkpoint: SystemCheckpoint,
        *,
        boundary_only: bool = False,
        envs_idx: int | Sequence[int] | np.ndarray | torch.Tensor | None = None,
    ) -> list[DataItem]:
        # The restore is recorded once in the environments it reaches, the derived arrays restored with the state being
        # fresh (see 'ChangeLog.add'). The copies it launches for the arrays without a zero-copy view write them whole.
        with untracked_launches():
            items = super().load_checkpoint(checkpoint, boundary_only=boundary_only, envs_idx=envs_idx)
        self.changelog.add(*[item.array for item in items if isinstance(item, ArrayItem)], envs_idx=envs_idx)
        return items

    @property
    def coupling(self) -> Coupling | None:
        """What the coupler of the scene does to the solvers it couples, None until the scene builds."""
        return self._coupling

    def check_entity(self, desc: EntityDescription) -> None:
        """Raise if the coupler of the scene does not support an entity, before it is created."""
        self._check_entity(desc)

    @gs.assert_unbuilt
    def _add_force_field(self, force_field: ForceField) -> None:
        self._added_force_fields.append(force_field)

    def _sanitize_io_variables(
        self,
        tensor,
        inputs_idx,
        input_size,
        idx_name,
        envs_idx=None,
        element_shape=(),
        *,
        dtype=None,
        is_batched=True,
        batched_idx=False,
        skip_allocation=False,
        accumulate=False,
    ):
        """
        Sanitize the indices of the entries of a state a getter reads or a setter writes, and the values written.

        The values are floating unless `dtype` says otherwise. `inputs_idx` is shared by every env. With `batched_idx`,
        for kernels indexing them per env, the indices are returned with a leading env dimension, whatever the number
        of envs: indices shared by every env are repeated for each of them (`[3, 7]` becomes `[[3, 7], [3, 7]]` for two
        envs, `3` becomes `[[3], [3]]`), while a nested sequence holds one row of indices per env (`[[3, 7], [1, 2]]`
        selects the entries 3 and 7 in the first env, 1 and 2 in the second). The values are returned the same way.

        A write keeps the last occurrence of an index given several times and its values, which is the state writing
        them in turn leaves (see 'drop_repeated_index'): in a row of indices per env, an earlier occurrence becomes -1,
        which the kernels skip. A write adding its values to the state (`accumulate`) keeps every occurrence, so that
        the values of a repeated index add up.
        """
        if dtype is None:
            dtype = gs.tc_float
        n_envs = self.n_envs
        is_overwrite = tensor is not None and not accumulate
        # Sanitize the environments once. The change log recognizes the full index tensor by identity so an
        # explicit permutation of every environment stays paired with its rows of item indices.
        envs_idx_ = self._sim.sanitize_envs_idx(envs_idx) if is_batched else self._envs_idx[:0]
        n_rows = len(envs_idx_)

        is_per_env = is_batched and batched_idx and np.ndim(inputs_idx) == 2
        axis = 1 if is_batched and (n_envs > 0 or is_per_env) else 0
        if is_per_env:
            inputs_idx_ = broadcast_tensor(inputs_idx, gs.tc_int, (n_rows, -1), ("envs_idx", idx_name)).contiguous()
            # Negative indices wrap as in sanitize_index, before the repeated ones are dropped
            is_valid_negative = (-input_size <= inputs_idx_) & (inputs_idx_ < 0)
            inputs_idx_ = torch.where(is_valid_negative, inputs_idx_ + input_size, inputs_idx_)
        else:
            inputs_idx_ = sanitize_index(inputs_idx, -1, input_size, axis, idx_name)

        tensor_ = None
        if tensor is not None or not skip_allocation:
            tensor_shape = (inputs_idx_.shape[-1], *element_shape)
            dim_names = (idx_name,) + ("",) * len(element_shape)
            if axis == 1:
                tensor_shape = (n_rows, *tensor_shape)
                dim_names = ("envs_idx", *dim_names)
            tensor_ = broadcast_tensor(tensor, dtype, tensor_shape, dim_names).contiguous()

        if is_overwrite:
            if axis == 1:
                envs_idx_, (tensor_, rows) = drop_repeated_index(
                    envs_idx, envs_idx_, (tensor_, inputs_idx_ if is_per_env else None), axis=0, max_size=n_envs
                )
                if rows is not None:
                    inputs_idx_ = rows
                # Only the last row of a repeated environment takes effect. Keep its indices with it, before
                # duplicate items within a row become the kernel's -1 sentinel.
                if len(envs_idx_) < n_rows and (mask := self.changelog._write_mask) is not None:
                    items = mask.items if rows is None or mask.items is None else ((idx_name, rows),)
                    self.changelog._write_mask = ItemsMask(envs_idx_, items)
            inputs_idx_, (tensor_,) = drop_repeated_index(inputs_idx, inputs_idx_, (tensor_,), axis, input_size)

        if batched_idx and not is_per_env:
            inputs_idx_ = inputs_idx_.expand(len(envs_idx_), -1).contiguous()
            if tensor_ is not None and n_envs == 0:
                tensor_ = tensor_[None]
        return tensor_, inputs_idx_, envs_idx_

    @gs.assert_unbuilt
    def build(self, n_envs: int) -> None:
        """Settle the parallel environments the solver simulates and allocate its error flags.

        'n_envs' is the number of parallel environments, 0 for a scene without them. The build of a derived solver
        calls it first, then sets `_is_built` once its own data is valid, and registers its arrays in its change log.
        """
        super().build(n_envs)

        fields = tuple(self._added_force_fields)
        self._force_fields = _FORCE_FIELDS_CACHE.get(self, fields, functools.partial(ForceFields, fields))

        solver_ref = weakref.ref(self)

        # A refresh running while a differentiable rollout records is one operation of its graph, as the call of a
        # setter is (see 'mutates'), and leaves the state as it stands. The change log holds the solver weakly, so that
        # it keeps no scene alive.
        def run_refresh(refresh: Callable[[torch.Tensor | None], None], envs_idx: torch.Tensor | None) -> None:
            solver = solver_ref()
            if solver.is_recording:
                solver._rollout_graph.run_call(solver, lambda solver, envs_idx: refresh(envs_idx), (envs_idx,), {})
            else:
                refresh(envs_idx)

        envs_idx_all = (self._envs_idx, self._sim.sanitize_envs_idx(None))
        self.changelog = ChangeLog(
            self.n_envs_,
            envs_idx=envs_idx_all,
            run_refresh=run_refresh,
            on_model_change=self._rollout_graph.invalidate if self.requires_grad else None,
            items_args=self.items_args,
        )
        if self.requires_grad and self.is_active:
            self._error_reports = {
                **self._error_reports,
                BACKWARD_ERROR_CODE.INVALID_GRAD_NAN: lambda: (
                    "The backward pass produced a 'nan' or 'inf' gradient of the state. The rollout is likely too stiff "
                    "to differentiate over this horizon: shorten it, or decrease the simulation timestep."
                ),
            }
        self.render_context = self._sim.render_context.register(self, is_empty=not self.is_active)
        for entity in self._entities:
            if entity.spec.vis.debug is not None:
                self.render_context.set_debug(entity, entity.spec.vis.debug)

    def destroy(self) -> None:
        for entity in self._entities:
            entity._destroy()
        self._is_built = False

    # ------------------------------------------------------------------------------------
    # ------------------------------ differentiable simulation ---------------------------
    # ------------------------------------------------------------------------------------

    # The protocol a solver implements to take part in a differentiable scene. The simulator calls it on every active
    # solver alone, so a solver of any origin becomes differentiable by implementing it, and the defaults below fit a
    # solver holding no differentiable state.

    def flush_external_wrenches(self) -> None:
        """Apply the wrenches the other solvers exerted within the substep that is ending. Does nothing by default."""

    def clear_external_force(self) -> None:
        """Clear the forces applied for the duration of a step, once it is over. Does nothing by default."""

    @property
    def requires_grad(self) -> bool:
        """
        Whether the state of the solver tracks gradients.

        In a scene with `requires_grad`, the state of every solver does, but those whose state stays outside the
        autograd graph (see 'KinematicSolver').
        """
        return self._requires_grad

    @property
    def is_recording(self) -> bool:
        """
        Whether the operations on the state of the solver are recorded in the autograd graph of the rollout right now.

        They are while the solver tracks gradients ('requires_grad') and the graph records, which it stops doing under
        `torch.no_grad` and while a step replays its kernels for its backward pass (see 'RolloutGraph.is_recording').
        """
        return self._requires_grad and self._rollout_graph.is_recording

    def record_read(self, tensors: tuple[torch.Tensor, ...], selection) -> None:
        """
        Record the query of the given tensors of a state as one operation of the rollout, while it is recorded (see
        ReadOperation).

        `selection` names the state the tensors cover, which 'add_grad_from_state' interprets.
        """
        if self.is_recording:
            self._rollout_graph.record_read(self, tensors, selection)

    @overload
    def _read_data(
        self,
        data: qd.Tensor | qd.Field | qd.Ndarray,
        envs_idx,
        idx,
        *,
        copy: bool | None = None,
        is_batched: bool = True,
    ) -> torch.Tensor | None: ...

    @overload
    def _read_data(
        self,
        data: Sequence[qd.Tensor | qd.Field | qd.Ndarray],
        envs_idx,
        idx,
        *,
        copy: bool | None = None,
        is_batched: bool = True,
    ) -> list[torch.Tensor] | None: ...

    def _read_data(self, data, envs_idx, idx, *, copy=None, is_batched=True):
        """
        Read the given slots of one array of the solver, or of several, in the layout of the getters ('qd_to_torch').

        `data` is one array, read as one tensor, or a sequence of them, read as a list of tensors, whatever their kind
        (state, info). `is_batched` states that the arrays hold the environments as their last axis. `idx` selects the
        items once for every environment, or one row per environment (see '_sanitize_io_variables'). `copy` is passed on
        to 'qd_to_torch': a getter returning what it reads asks for a copy, since a getter returns by value. While the
        operations of the solver are recorded, the read is one operation of the rollout whose outputs are copies of the
        whole arrays, which a later step leaves untouched, and from which torch selects the slots (see 'record_read').
        None when an array is neither fresh nor refreshable in the environments read (see 'ChangeLog.is_fresh').
        """
        is_single = isinstance(data, (qd.Tensor, qd.Field, qd.Ndarray))
        fields = (data,) if is_single else tuple(data)
        indices = (envs_idx, idx) if is_batched else (idx,)
        if is_single and not self.is_recording:
            return qd_to_torch(data, *indices, transpose=is_batched, copy=copy)

        # The rollout needs the whole arrays, and several arrays share one conversion of the indices, which may transfer
        # them to the device or synchronize it. Only the environments read must be fresh.
        row_mask = envs_idx if is_batched else None
        if not all([maybe_refresh(field, row_mask, transpose=is_batched) for field in fields]):
            return None
        with no_read_guard():
            tensors = [qd_to_torch(field, transpose=is_batched, copy=self.is_recording or copy) for field in fields]
        if self.is_recording:
            self.record_read(tuple(tensors), fields)
        # A selection that only advanced indexing reaches is a copy, which 'copy=False' refuses as 'qd_to_torch' does
        allow_fancy = copy is not False
        mask = indices_to_mask(*indices, boolean_mask=False, allow_fancy=allow_fancy, pair_rows=is_batched)
        tensors = [read_indexed_tensor(tensor, mask) for tensor in tensors]
        return tensors[0] if is_single else tensors

    def _write_data(
        self,
        data: qd.Tensor | qd.Field | qd.Ndarray,
        values: float | Sequence | np.ndarray | torch.Tensor,
        idx: int | Sequence | np.ndarray | torch.Tensor | None,
        n_items: int,
        idx_name: str,
        envs_idx: int | Sequence[int] | np.ndarray | torch.Tensor | None = None,
        *,
        element_shape: tuple[int, ...] = (),
        dtype: torch.dtype | None = None,
        is_batched: bool = True,
    ) -> None:
        """
        Write the given slots of one array of the items of the solver, from values in the layout of the setters.

        `data` holds the items as its first index, followed by the environments where `is_batched`, and by nothing for a
        parameter shared by every environment, which `envs_idx` then leaves as None. `idx` selects the items once for
        every environment, or one row per environment (see '_sanitize_io_variables'). On Metal, the caller synchronizes
        the torch stream before the next kernel.
        """
        n_envs = self.n_envs
        if gs.use_zerocopy:
            if n_envs == 0 and envs_idx is not None:
                gs.raise_exception("`envs_idx` is not supported for non-parallelized scene.")
            if isinstance(envs_idx, (int, np.integer)) and not -n_envs <= envs_idx < n_envs:
                gs.raise_exception(f"`envs_idx` out of range: {envs_idx} not in [{-n_envs}, {n_envs}).")
            view = qd_to_torch(data, transpose=is_batched, copy=False)
            if not is_batched:
                mask = indices_to_mask(idx)
            elif n_envs == 0:
                mask = (0, *indices_to_mask(idx))
            else:
                mask = indices_to_mask(envs_idx, idx, pair_rows=True)
            assign_indexed_tensor(view, mask, values)
            # A write through a view launches no kernel, whose write set would stand for it in a tagged setter
            self.changelog.add(data, envs_idx=envs_idx if is_batched else None)
            return
        values, idx, envs_idx = self._sanitize_io_variables(
            values,
            idx,
            n_items,
            idx_name,
            envs_idx,
            element_shape,
            dtype=dtype,
            is_batched=is_batched,
            batched_idx=is_batched,
        )
        if is_batched:
            kernel_set_values(idx, envs_idx, values, data)
        else:
            kernel_set_info(idx, values, data)

    def add_grad_from_state(self, grads, selection) -> None:
        """
        Add the gradients of the tensors of a queried state to the adjoint of the state of the solver.

        By default, `selection` holds the fields the tensors are, each read whole in the layout of the getters (see
        '_read_data').
        """
        for array, grad in zip(selection, grads):
            # A field with no entry keeps one padding slot, to which no gradient goes
            if grad is not None and grad.numel() > 0:
                qd_add_grad(array, grad)
        if gs.use_zerocopy.is_supported and gs.backend == gs.metal:
            torch.mps.synchronize()

    def get_state(self) -> SystemCheckpoint:
        # A reset restores just the arrays. Resolve invalidated guesses and expired inputs before copying them
        self.changelog.refresh_states()
        return super().get_state()

    @mutates
    def set_state(
        self, state: SystemCheckpoint, envs_idx: int | Sequence[int] | np.ndarray | torch.Tensor | None = None
    ) -> None:
        """Write back the state 'get_state' returned, notifying the subscribers (see 'CheckpointMixin.set_state')."""
        # Expire old commands before copying saved ones. A partial write of warm starts also needs to resolve
        # pending edits to individual items in the other environments.
        if envs_idx is not None and DataKind.WARM_START in state.kinds:
            self.changelog.refresh_states(before_partial_write=True)
        else:
            self.changelog.refresh_states(policy=REFRESH_POLICY.EXPLICIT)
        super().set_state(state, envs_idx)

    @mutates
    def __setstate__(self, state: SystemCheckpoint) -> None:
        """Write back a checkpoint record, notifying the subscribers (see 'CheckpointMixin.__setstate__')."""
        super().__setstate__(state)

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def uid(self):
        return self._uid

    @property
    def sim(self):
        return self._sim

    @property
    def options(self) -> SolverOptions:
        """The options the solver was created with."""
        return self._options

    @property
    def entities(self) -> list[Entity]:
        return self._entities

    @property
    def n_entities(self):
        return len(self._entities)

    @gs.assert_built
    @property
    def force_fields(self) -> ForceFields:
        """The force fields acting on the entities of the solver, in the container its kernels take as a template."""
        return self._force_fields

    def _repr_brief(self):
        repr_str = f"{self.__repr_name__()}: {self._uid}, n_entities: {self.n_entities}"
        return repr_str


@qd.kernel(fastcache=True)
def kernel_set_gravity(values: qd.types.ndarray(), envs_idx: qd.types.ndarray(), gravity: qd.Tensor):
    # The qd.Tensor annotation accepts both forms the buffer is allocated in: a field, for a solver whose kernels
    # reach gravity through the solver itself, and an ndarray for every other one (see _build_gravity).
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        for i in qd.static(range(3)):
            gravity[i_b][i] = values[i_b_, i]


# The accessors of a solver tell a vector from a scalar by 'is_tensor', a compile-time query of the element type of the
# array they access, which quadrants exposes alike for fields and ndarrays only on an entry.


@qd.kernel(fastcache=True)
def kernel_set_values(
    items_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    values: qd.types.ndarray(),
    items_values: qd.Tensor,
):
    """Set a 3D vector or a scalar of some items of a solver, such as the velocity of its particles or vertices."""
    for i_item_, i_b_ in qd.ndrange(items_idx.shape[1], envs_idx.shape[0], axes=qd.static(eoa(items_values))):
        i_item = items_idx[i_b_, i_item_]
        i_b = envs_idx[i_b_]
        # The earlier occurrences of a repeated item are -1 (see 'drop_repeated_index')
        if i_item >= 0:
            if qd.static(items_values[i_item, i_b].is_tensor()):
                items_values[i_item, i_b] = qd.Vector(
                    [values[i_b_, i_item_, 0], values[i_b_, i_item_, 1], values[i_b_, i_item_, 2]]
                )
            else:
                items_values[i_item, i_b] = values[i_b_, i_item_]


@qd.kernel(fastcache=True)
def kernel_get_values(
    items_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    values: qd.types.ndarray(),
    items_values: qd.Tensor,
):
    """Get a 3D vector or a scalar of some items of a solver (see 'kernel_set_values')."""
    for i_item_, i_b_ in qd.ndrange(items_idx.shape[1], envs_idx.shape[0], axes=qd.static(eoa(items_values))):
        i_item = items_idx[i_b_, i_item_]
        i_b = envs_idx[i_b_]
        if qd.static(items_values[i_item, i_b].is_tensor()):
            for i in qd.static(range(3)):
                values[i_b_, i_item_, i] = items_values[i_item, i_b][i]
        else:
            values[i_b_, i_item_] = items_values[i_item, i_b]


@qd.kernel(fastcache=True)
def kernel_set_actu(
    items_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    actus: qd.types.ndarray(),
    items_muscle_group: qd.Tensor,
    items_actu: qd.Tensor,
):
    """Set the actuation of some items of a solver between two steps, each one taking that of its muscle group."""
    for i_item_, i_group, i_b_ in qd.ndrange(items_idx.shape[1], actus.shape[2], envs_idx.shape[0]):
        i_item = items_idx[i_b_, i_item_]
        i_b = envs_idx[i_b_]
        # See 'kernel_set_values'
        if i_item >= 0:
            if items_muscle_group[i_item] == i_group:
                items_actu[i_item, i_b] = actus[i_b_, i_item_, i_group]


@qd.kernel(fastcache=True)
def kernel_set_info(items_idx: qd.types.ndarray(), values: qd.types.ndarray(), items_values: qd.Tensor):
    """Set a 3D vector or a scalar parameter of some items of a solver, shared by every environment."""
    for i_item_ in range(items_idx.shape[0]):
        i_item = items_idx[i_item_]
        # See 'kernel_set_values'
        if i_item >= 0:
            if qd.static(items_values[i_item].is_tensor()):
                items_values[i_item] = qd.Vector([values[i_item_, 0], values[i_item_, 1], values[i_item_, 2]])
            else:
                items_values[i_item] = values[i_item_]


@qd.kernel(fastcache=True)
def kernel_get_info(items_idx: qd.types.ndarray(), values: qd.types.ndarray(), items_values: qd.Tensor):
    """Get a 3D vector or a scalar parameter of some items of a solver (see 'kernel_set_info')."""
    for i_item_ in range(items_idx.shape[0]):
        i_item = items_idx[i_item_]
        if qd.static(items_values[i_item].is_tensor()):
            for i in qd.static(range(3)):
                values[i_item_, i] = items_values[i_item][i]
        else:
            values[i_item_] = items_values[i_item]


@no_grad
@qd.kernel(fastcache=True)
def kernel_set_time(
    i_substep: int, n_steps: qd.types.ndarray(), sim_state: SimulatorState, n_substeps: int, substep_dt: float
):
    """Set the time of the given substep of the step being run in each environment, from the steps it counted.

    `n_substeps` is the number of substeps of a step and `substep_dt` their interval.
    """
    for i_b in range(n_steps.shape[0]):
        sim_state.t[i_b] = ((n_steps[i_b] - 1) * n_substeps + i_substep) * substep_dt
