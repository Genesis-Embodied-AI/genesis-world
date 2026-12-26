import contextlib
import math
import os
import weakref
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

import quadrants as qd
from quadrants.lang.util import to_numpy_type

import genesis as gs
from genesis.engine.solvers.base_solver import BACKWARD_ERROR_CODE
from genesis.grad.bridge import LaunchRecorder, Operation, ReplayRecord, RolloutGraph
from genesis.options.solvers import IPCCouplerOptions, LegacyCouplerOptions, SAPCouplerOptions
from genesis.repr_base import RBC
from genesis.typing import IndexType
from genesis.utils.data import ArrayItem, DataItem, DataKind, ScalarItem, check_data, iter_data
from genesis.utils.misc import (
    BatchedMixin,
    BuildableMixin,
    GradBuffers,
    assign_indexed_tensor,
    indices_to_mask,
    qd_destroy_data,
    qd_to_numpy,
    qd_to_torch,
    qd_zero_grad,
    sanitize_index,
)
from genesis.utils.tools import StepTimer
from genesis.utils.warnings import warn_once

from .couplers import IPCCoupler, LegacyCoupler, SAPCoupler
from .couplers.rigid_mpm_hybrid import RigidMPMHybrid
from .entities import HybridEntity
from .entities.hybrid_entity import HybridEntityDescription
from .render_context import RenderContext
from .sensors import SensorManager
from .solvers import FEMSolver, KinematicSolver, MPMSolver, PBDSolver, RigidSolver, SPHSolver
from .solvers.base_solver import (
    BoundaryItems,
    CheckpointMixin,
    ErrnoMixin,
    GravityMixin,
    SimulatorState,
    Solver,
    TimeBasedMixin,
    kernel_set_time,
)
from .state_change import REFRESH_POLICY, StateChange, mutation_scope, untracked_launches
from .states.solvers import ChangeLogCheckpoint, SimState, SimulatorCheckpoint, SystemCheckpoint

if TYPE_CHECKING:
    from genesis.engine.entities.base_entity import Entity, EntityDescription
    from genesis.engine.entities.rigid_entity.rigid_link import KinematicLink
    from genesis.engine.scene import Scene
    from genesis.engine.sensors.base_sensor import Sensor
    from genesis.options.scene import SceneOptions
    from genesis.options.sensors.options import SensorOptions
    from genesis.options.surfaces import Surface


# Cap the extra substep boundary checkpoints retained across a rollout for non-rigid (e.g., MPM/FEM) scenes so long
# high-substep deformable rollouts fall back to pre-replaying substep starts instead of exhausting memory.
_MAX_NON_RIGID_SUBSTEP_CHECKPOINT_BYTES = 256 * 1024**2


def _boundary_checkpoint_nbytes(solver: "Solver") -> int:
    """Exact byte footprint of one `save_checkpoint(boundary_only=True)` snapshot for `solver`."""
    group = solver._boundary_items.replay
    nbytes = sum(view.nbytes for view in group.views.values())
    for item in group.items_copied:
        if isinstance(item, ScalarItem):
            nbytes += 8
            continue
        array = item.array
        if isinstance(array, torch.Tensor):
            nbytes += array.nbytes
            continue
        if isinstance(array, (qd.VectorTensor, qd.MatrixTensor)):
            element_shape = array.element_shape
        elif isinstance(array, qd.MatrixField):
            element_shape = (array.n, array.m)[: array.ndim]
        else:
            element_shape = ()
        nbytes += math.prod((*array.shape, *element_shape)) * np.dtype(to_numpy_type(array.dtype)).itemsize
    return nbytes


def restore_checkpoints(solvers_checkpoints: Iterable[tuple["Solver", SystemCheckpoint]]) -> None:
    """Write back the boundary checkpoint of every given solver, then flush the zero-copy writes of the restore on
    Metal."""
    for solver, checkpoint in solvers_checkpoints:
        solver.load_checkpoint(checkpoint, boundary_only=True)
    if gs.use_zerocopy.is_supported and gs.backend == gs.metal:
        torch.mps.synchronize()


class Simulator(BatchedMixin, BuildableMixin, RBC):
    """
    A simulator is a scene-level simulation manager, which manages all simulation-related operations in the scene, including multiple solvers and the inter-solver coupler.

    Parameters
    ----------
    scene : gs.Scene
        The scene object that the simulator is associated with.
    options : SceneOptions
        Every option the scene was created with. The simulator keeps the one that configures itself and hands each
        solver, the coupler and the visualizer the one that configures it. All of them stay reachable as
        ``sim.scene.options``.
    """

    def __init__(self, scene: "Scene", options: "SceneOptions"):
        self._scene = scene
        self._step_timer = StepTimer()

        # options
        self.options = options.sim

        self._dt: float = self.options.dt
        self._substep_dt: float = self.options.dt / self.options.substeps
        self._substeps: int = self.options.substeps
        self._requires_grad: bool = self.options.requires_grad

        self._cur_substep_global = 0
        self.sim_state: SimulatorState | None = None

        # Autograd graph of the rollout (see genesis.grad.bridge), which a reset starts anew (see 'is_forward_ready' for
        # the steps a backward pass forbids)
        def begin_backward_pass():
            # The pass rewinds the state of the simulation, so stepping forward stays forbidden until the next reset,
            # even after a pass that raises. The errors the rollout flagged raise before any step is reversed, rather
            # than with the context of the step being reversed when a deferred check reads them. Zero every adjoint
            # before the pass: reversing entries consumes overwritten intermediates, while the initial state of the
            # rollout retains adjoints accumulated by any previous pass.
            self._is_forward_ready = False
            for component in self._active_systems:
                component.check_errno()
            qd_zero_grad(self._grad_buffers)
            # One flush for the zero-copy writes of every solver (see qd_zero_grad in misc.py)
            if self._grad_buffers.views and gs.backend == gs.metal:
                torch.mps.synchronize()

        def end_backward_pass():
            # The errors the solvers flagged while replaying the rollout are raised once the pass is over
            for component in self._active_systems:
                component.check_errno()

        self._rollout_graph = RolloutGraph(
            self._requires_grad, on_pass_start=begin_backward_pass, on_pass_end=end_backward_pass
        )
        self._is_forward_ready = True

        # solvers
        self.rigid_solver = RigidSolver(self, options.rigid)
        self.kinematic_solver = KinematicSolver(self, options.kinematic)
        self.mpm_solver = MPMSolver(self, options.mpm)
        self.sph_solver = SPHSolver(self, options.sph)
        self.pbd_solver = PBDSolver(self, options.pbd)
        self.fem_solver = FEMSolver(self, options.fem)

        self._solvers: list["Solver"] = gs.List(
            [
                self.rigid_solver,
                self.kinematic_solver,
                self.mpm_solver,
                self.sph_solver,
                self.pbd_solver,
                self.fem_solver,
            ]
        )
        # The solver simulating the entities of each entity spec class, a subclass going where its base goes
        self._solvers_by_spec_cls: dict[type[gs.entities.Spec], "Solver"] = {
            solver.entity_spec_cls: solver for solver in self._solvers
        }
        assert len(self._solvers_by_spec_cls) == len(self._solvers)

        self._active_solvers: list["Solver"] = gs.List()
        self._differentiable_solvers: tuple["Solver", ...] = ()
        self._substep_checkpoint_bytes: int = 0
        self._rollout_substep_checkpoint_bytes: int = 0
        # What runs in the scene in its own right: the active solvers, then the coupler when one is active
        self._active_systems: list["ErrnoMixin | CheckpointMixin"] = []
        # The soft parts of the hybrid entities following their rigid links, updated after the coupling of every substep
        self._rigid_mpm_hybrid: RigidMPMHybrid | None = None

        # coupler
        if isinstance(options.coupler, SAPCouplerOptions):
            self._coupler = SAPCoupler(self, options.coupler)
        elif isinstance(options.coupler, LegacyCouplerOptions):
            self._coupler = LegacyCoupler(self, options.coupler)
        elif isinstance(options.coupler, IPCCouplerOptions):
            self._coupler = IPCCoupler(self, options.coupler)
        else:
            gs.raise_exception(
                f"Coupler options {options.coupler} not supported. Please use SAPCouplerOptions, "
                "LegacyCouplerOptions, or IPCCouplerOptions."
            )

        # entities
        self._entities: list["Entity"] = gs.List()

        # sensors
        self._sensor_manager = SensorManager(self)

        # The visual data of the scene, to which the components of the scene add their scoped context as they build
        self._render_context = RenderContext(options.vis.debug)

    def add_entity(
        self,
        surface: "Surface | None" = None,
        spec: "gs.entities.Spec | None" = None,
        desc: "EntityDescription | None" = None,
    ) -> "Entity":
        if desc is not None:
            spec = desc.spec
        # FIXME: Kill this please >:( need to rework how we define HybridEntity.
        if isinstance(spec, gs.entities.Hybrid):
            # A hybrid entity adds its parts to the scene as entities of their own, before itself
            if desc is None:
                desc = HybridEntityDescription.resolve(spec, surface, self.scene.add_entity)
            entity = HybridEntity(self.n_entities, self.scene, desc, self.get_entity)
        else:
            solver = next(
                (
                    self._solvers_by_spec_cls[spec_cls]
                    for spec_cls in type(spec).__mro__
                    if spec_cls in self._solvers_by_spec_cls
                ),
                None,
            )
            assert solver is not None
            entity = solver.add_entity(self.n_entities, surface, spec, desc)
        self._entities.append(entity)
        self.scene._desc.entities.append(entity.desc)
        return entity

    def add_sensor(self, sensor_options: "SensorOptions", anchor: "Entity | KinematicLink | None") -> "Sensor":
        sensor = self._sensor_manager.create_sensor(sensor_options, anchor)
        self.scene._desc.sensors.append(sensor.desc)
        return sensor

    def read_sensors(
        self, envs_idx=None, entity_idx: int | None = None, is_ground_truth: bool = False
    ) -> "dict[int, NamedTuple | torch.Tensor]":
        """Read the sensors of an entity, or of the whole scene, as one structured value per sensor type.

        Parameters
        ----------
        envs_idx : array-like | int | slice | None
            Environment selection. Defaults to all environments.
        entity_idx : int | None
            The index of the entity whose sensors are read, -1 for the static sensors. Defaults to None, for every
            sensor of the scene.
        is_ground_truth : bool
            When True, return ground-truth readings instead of measured readings.
        """
        return self._sensor_manager.read_sensors(
            entity_idx=entity_idx, envs_idx=envs_idx, is_ground_truth=is_ground_truth
        )

    def add_force_field(self, force_field):
        for solver in self._solvers:
            solver._add_force_field(force_field)

    @gs.assert_unbuilt
    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        # On CPU every loop is serialized, parallelization only paying off for n_envs >= number of threads, so it is
        # left to the user to enforce it through the environment variable 'GS_PARA_LEVEL'. On GPU, every loop of a
        # batched scene is parallelized, and only the loops large enough to pay off otherwise.
        if gs.backend == gs.cpu:
            para_level = gs.PARA_LEVEL.NEVER
        elif n_envs <= 1:
            para_level = gs.PARA_LEVEL.PARTIAL
        else:
            para_level = gs.PARA_LEVEL.ALL
        self._para_level = int(os.environ.get("GS_PARA_LEVEL", para_level))

        # Settled before any solver builds: a solver fills its own buffers with the interval it holds, so a rate
        # settled afterwards would leave those buffers describing an interval the loop does not run at. Whether a
        # solver is active follows from the entities added to it, which is already known at this point. A solver that
        # integrates over no interval of its own has no rate to agree on.
        integrating_solvers = [
            solver for solver in self._solvers if isinstance(solver, TimeBasedMixin) and solver.is_active
        ]
        # A solver given an interval asks for a rate of its own, whatever that interval works out to. A solver left
        # unset takes the rate the shorthand of SimOptions decides, and has nothing to reconcile.
        asking_solvers = [solver for solver in integrating_solvers if "dt" in solver.options.model_fields_set]
        for solver in asking_solvers:
            interval = solver.options.dt
            n_substeps = solver.substeps
            if abs(n_substeps * interval - self._dt) > gs.EPS * self._dt:
                gs.raise_exception(
                    f"{type(solver).__name__} dt={interval} does not divide the step dt={self._dt} an integer number "
                    "of times."
                )
            # Asked for, rather than left at its default, which is what tells a count of one from no count at all.
            if "substeps" in self.options.model_fields_set and n_substeps != self._substeps:
                gs.raise_exception(
                    f"{type(solver).__name__} dt={interval} implies {n_substeps} substep(s) per step, conflicting with "
                    f"the requested substeps={self._substeps}. Set one or the other."
                )
        rates = {solver.substeps for solver in asking_solvers}
        if len(rates) > 1:
            gs.raise_exception(
                "Solvers integrating at different rates are not supported yet, got "
                + ", ".join(f"{type(solver).__name__} at dt={solver.options.dt}" for solver in asking_solvers)
                + "."
            )
        substeps = next(iter(rates), self._substeps)
        self._substeps = substeps
        self._substep_dt = self._dt / self._substeps

        # Counted per environment to support per-env reset, as steps rather than seconds to avoid drifting over time
        self._steps = torch.zeros((self.n_envs_,), dtype=gs.tc_int, device=gs.device)
        self.sim_state = SimulatorState(sizes=dict(envs=self.n_envs_))

        # The substep loop advances every active solver once per iteration, so the rate one of them asks for is the
        # rate they all take, the ones asking for nothing included.
        for solver in integrating_solvers:
            solver._substeps = self._substeps
            solver._substep_dt = self._substep_dt
            solver._sim_state = self.sim_state

        # solvers
        # IPCCoupler needs full substep flow for pre/post coupling phases
        self._rigid_only = self.rigid_solver.is_active and not isinstance(self._coupler, (SAPCoupler, IPCCoupler))
        # The SAP coupler solves every FEM vertex from its momentum residual, which the quadratic energy of the models
        # of the implicit solver makes exact (see grad_ref in kernel_init_sap_solve of sap_coupler.py).
        self.fem_solver._is_free_solve_skipped = isinstance(self._coupler, SAPCoupler)
        for solver in self._solvers:
            solver.build(n_envs)
            if solver.is_active:
                self._active_solvers.append(solver)
                self._active_systems.append(solver)
                if not isinstance(solver, RigidSolver):
                    self._rigid_only = False

        # A coupler exchanges state once per substep, so it is built once the rate that loop runs at is known.
        # The systems are listed as they are built, so that a scene whose build fails frees those built (see 'destroy')
        self._active_systems.append(self._coupler)
        self._coupler.build(n_envs)
        # The errors and the checkpoints of every system are handled at each step without further checks
        for system in self._active_systems:
            if not isinstance(system, ErrnoMixin):
                gs.raise_exception(
                    f"{type(system).__name__} does not support errno: solvers and couplers must report their errors "
                    "through ErrnoMixin."
                )
            if not isinstance(system, CheckpointMixin):
                gs.raise_exception(
                    f"{type(system).__name__} does not support checkpoints: solvers and couplers must declare them "
                    "through CheckpointMixin."
                )

        # Every active solver and the coupler of a differentiable scene support gradients, which they declare. The
        # coupler declares it for the couplings it activated at build.
        if self._requires_grad:
            unsupported_names = [
                type(solver).__name__ for solver in self._active_solvers if not solver.is_differentiable
            ]
            if not self._coupler.is_differentiable:
                unsupported_names.append(type(self._coupler).__name__)
            if unsupported_names:
                gs.raise_exception(
                    f"Differentiable simulation ('requires_grad=True') is not supported by {unsupported_names}."
                )

        # hybrid
        hybrid_entities = [
            entity
            for entity in self._entities
            if isinstance(entity, HybridEntity) and entity.mpm_hybrid_part is not None
        ]
        if hybrid_entities:
            self._rigid_mpm_hybrid = RigidMPMHybrid(hybrid_entities, self.mpm_solver, self.rigid_solver)
            self._rigid_mpm_hybrid.build()

        # Differentiable arrays of active gradient-tracking solvers, gathered once (never reallocated) and deduplicated
        # by identity in case an array is bound into multiple structs (see 'destroy').
        self._grad_buffers = GradBuffers(
            {
                id(item.array): item.array
                for solver in self._active_solvers
                if solver.requires_grad
                for item in solver.data
                if isinstance(item, ArrayItem) and not isinstance(item.array, torch.Tensor)
            }.values()
        )

        # Active systems that actually report errors, and on CPU their zero-copy numpy views so 'step' skips
        # 'check_errno' while every env is clean.
        self._errno_systems = tuple(component for component in self._active_systems if component._error_reports)
        self._errno_views = None
        if gs.backend == gs.cpu and gs.use_zerocopy.is_supported:
            self._errno_views = tuple(qd_to_numpy(component._errno, copy=False) for component in self._errno_systems)

        self._step_timer.add_phases("physics", "sensors")

        # The sensors build after the render context, since some of them read it as they build
        self._render_context.build(n_envs, self._active_solvers, self.sanitize_envs_idx)
        self._sensor_manager.build(n_envs)

        # Arrays keep their storage after build. A fresh scene may restore a sensor before its first save
        for system in self.checkpoint_systems.values():
            if system.is_checkpointable:
                system._boundary_items = BoundaryItems(system.data)

        self._differentiable_solvers = tuple(solver for solver in self._active_solvers if solver.requires_grad)
        self._substep_checkpoint_bytes = (
            (self._substeps - 1) * sum(_boundary_checkpoint_nbytes(solver) for solver in self._differentiable_solvers)
            if self._substeps > 1
            else 0
        )
        self._rollout_substep_checkpoint_bytes = 0

        self._is_built = True

    def destroy(self):
        self._is_built = False
        self._grad_buffers = None
        self._sensor_manager.destroy()
        self._render_context.destroy()
        for solver in self._solvers:
            solver.destroy()
        self._coupler.destroy()
        if self._rigid_mpm_hybrid is not None:
            self._rigid_mpm_hybrid.destroy()

        # The ndarrays of a solver are freed with its scene, whatever still references them, or else by 'qd.reset'.
        # They are gathered first, since 'data' reads the gradient of an array after yielding it, and once each, since
        # an array bound into another struct is yielded under both names (see nt_H in ConstraintState).
        for system in self.checkpoint_systems.values():
            if system.is_checkpointable:
                arrays = {
                    id(item.array): item.array
                    for item in system.data
                    if isinstance(item, ArrayItem) and not isinstance(item.array, torch.Tensor)
                }
                for array in arrays.values():
                    qd_destroy_data(array)
        # A scene destroyed again after a failed build frees nothing twice
        self._active_systems.clear()

    def reset(self, state: SimState, envs_idx=None):
        """Put the given environments back in a state 'get_state' returned, all of them if None.

        The states precede the restart, which starts the rollout of the autograd graph anew after them. A system holding
        state outside its data, absent from the state, restarts alone (see 'CheckpointMixin').
        """
        with mutation_scope(*self._active_solvers, envs_idx=envs_idx):
            for system in self._active_systems:
                if system.is_checkpointable:
                    system.set_state(state.solvers[type(system).__name__], envs_idx)
            assign_indexed_tensor(self._steps, indices_to_mask(envs_idx), 0)
            self._sensor_manager.reset(envs_idx=envs_idx, state=state.sensors)
            self._restart(envs_idx)
            # The appearance the render context holds, such as the variant of DynamicVertices shown, returns to its start
            self._render_context.reset(envs_idx)

    def _restart(self, envs_idx=None):
        """Restart the coupler and the autograd graph of the rollout."""
        self._coupler.reset(envs_idx=envs_idx)

        # The adjoints of the state start from zero, and a new rollout of the autograd graph begins
        qd_zero_grad(self._grad_buffers)
        # One flush for the zero-copy writes of every solver (see qd_zero_grad in misc.py)
        if self._grad_buffers.views and gs.backend == gs.metal:
            torch.mps.synchronize()
        self._rollout_graph.restart()
        self._rollout_substep_checkpoint_bytes = 0
        self._is_forward_ready = True
        # The cursor counts the substeps since the last restart, the clock of each environment being its step count
        self._cur_substep_global = 0

        self._render_context.invalidate()

    @property
    def checkpoint_systems(self) -> dict[str, "CheckpointMixin"]:
        """Active solvers, coupler, and sensor arrays keyed by their checkpoint owner name."""
        return {
            **{type(system).__name__: system for system in self._active_systems},
            **self._sensor_manager.arrays,
        }

    def data(self, kinds: frozenset[DataKind]) -> Iterator[DataItem]:
        """Yield every item of the requested kinds that the simulator, its active systems and its sensors hold.

        The items of the simulator are named under 'Simulator', those of a solver or the coupler under its class name,
        and those of a sensor array under the class name of the sensor type it owns.
        """
        for item in iter_data(self, "steps", DataKind.STATE, envs_axis=0):
            if item.kind in kinds:
                yield item._replace(name=f"Simulator.{item.name}")
        for prefix, system in self.checkpoint_systems.items():
            for item in system.data:
                if isinstance(item, DataItem) and item.kind in kinds:
                    yield item._replace(name=f"{prefix}.{item.name}")
        if DataKind.DERIVED in kinds:
            for solver in self._active_solvers:
                yield ScalarItem(
                    f"Simulator.{type(solver).__name__}.is_modified",
                    DataKind.DERIVED,
                    solver,
                    lambda solver: solver.changelog.is_modified(),
                )
        # The inputs a step held are part of the state until the next step reads them (see 'ChangeLog.mark_stale')
        if DataKind.STATE in kinds:
            for solver in self._active_solvers:
                yield ScalarItem(
                    f"Simulator.{type(solver).__name__}.is_input_stale",
                    DataKind.STATE,
                    solver,
                    lambda solver: solver.changelog.is_stale(StateChange.INPUT),
                )

    def __getstate__(self) -> SimulatorCheckpoint:
        """Return a SimulatorCheckpoint of the simulation, for '__setstate__' to restore."""
        logs = {}
        for solver in self._active_solvers:
            log = solver.changelog
            log.refresh_states(policy=REFRESH_POLICY.INVALIDATION)
            logs[type(solver).__name__] = ChangeLogCheckpoint(
                is_modified=log.is_modified(),
                is_input_stale=log.is_stale(StateChange.INPUT),
            )
        return SimulatorCheckpoint(
            steps=self._steps.clone(),
            systems={name: system.__getstate__() for name, system in self.checkpoint_systems.items()},
            logs=logs,
        )

    def check_checkpoint(self, state: SimulatorCheckpoint) -> None:
        """Raise unless a record holds the arrays of every active system and sensor array as this simulation lays them out.

        Every component checks its record before anything is touched, so a record from another scene leaves the
        simulation as it was.
        """
        systems = self.checkpoint_systems
        if state.systems.keys() != systems.keys():
            gs.raise_exception(
                f"The checkpoint holds {sorted(state.systems)} where this scene simulates {sorted(systems)}."
            )
        logs = {type(solver).__name__ for solver in self._active_solvers}
        if state.logs.keys() != logs:
            gs.raise_exception(f"The checkpoint holds change logs for {sorted(state.logs)}, expected {sorted(logs)}.")
        for name, system in systems.items():
            record = state.systems[name]
            items = (item for item in system.data if isinstance(item, DataItem) and item.kind in record.kinds)
            check_data(items, record.arrays)

    def __setstate__(self, state: SimulatorCheckpoint) -> None:
        """Put the built simulation back in a state '__getstate__' read.

        The clock of each environment and every sensor array come back as recorded, since both are state. Everything
        else around the state restarts as under a reset: the autograd graph of the rollout, the gradients and the
        coupler describe the run that led here.
        """
        # The record was checked against every component by the scene (see 'Scene.__setstate__'). The restart precedes
        # the state, whose gradients it would zero otherwise.
        with mutation_scope(*self._active_solvers):
            self._restart()
            for name, system in self.checkpoint_systems.items():
                system.__setstate__(state.systems[name])
            self._steps[:] = torch.as_tensor(state.steps, device=gs.device)
            for solver in self._active_solvers:
                name = type(solver).__name__
                saved = state.logs[name]
                solver.changelog.restore(
                    saved.is_modified, invalidations_applied=DataKind.DERIVED in state.systems[name].kinds
                )
                if saved.is_input_stale:
                    solver.changelog.mark_stale(StateChange.INPUT)
        # Flush the zero-copy writes of fill_data on Metal.
        if gs.use_zerocopy.is_supported and gs.backend == gs.metal:
            torch.mps.synchronize()

    def check_errno(self, blocking: bool = True):
        """Raise on the first error a solver or the coupler flagged since the last reset of each env.

        See 'ErrnoMixin.check_errno'.
        """
        for component in self._errno_systems:
            component.check_errno(blocking)

    def get_error_envs_mask(self) -> torch.Tensor:
        """Return whether each env flagged an error in any solver or the coupler since its last reset."""
        if not self._errno_systems:
            return torch.zeros((self.n_envs_,), dtype=torch.bool, device=gs.device)
        envs_mask = self._errno_systems[0].get_error_envs_mask()
        for component in self._errno_systems[1:]:
            envs_mask |= component.get_error_envs_mask()
        return envs_mask

    def clear_errno(self, envs_idx=None):
        """Clear the errors every solver and the coupler flagged for the given envs, all of them if None."""
        for component in self._errno_systems:
            component.clear_errno(envs_idx)

    # ------------------------------------------------------------------------------------
    # ------------------------------------ stepping --------------------------------------
    # ------------------------------------------------------------------------------------

    def step(self):
        # The errors the solvers flagged are raised at the beginning of a step, never between substeps, so that the envs
        # reset between two steps carry on (see 'Scene.get_error_envs_mask'). The check does not block where the device
        # allows it (see 'Solver.check_errno').
        if self._errno_views is None:
            self.check_errno(blocking=False)
        elif any(view.any() for view in self._errno_views):
            self.check_errno()

        with self._step_timer.phase("physics"):
            if self._rigid_only and not self._requires_grad:  # "Only Advance!" --Thomas Wade :P
                self._steps += 1
                # The rigid solver records what each substep writes at once (see 'RigidSolver.substep'), which spares
                # tracking each of its launches.
                with untracked_launches():
                    for _ in range(self._substeps):
                        # See 'substep'
                        self.rigid_solver.changelog.refresh_states()
                        self.rigid_solver.substep()
                        self._cur_substep_global += 1
                self.rigid_solver.changelog.mark_stale(StateChange.INPUT)
            elif self._rollout_graph.is_recording:
                self._rollout_graph.record_step(StepOperation(self))
            else:
                # A step the graph does not record overwrites the state the last recorded operation returned
                self._rollout_graph.mark_state_changed()
                self._step()

        # The sensors read the state for themselves, outside of the autograd graph of a differentiable rollout
        with self._step_timer.phase("sensors"), torch.no_grad():
            self._sensor_manager.step()

    def _reserve_substep_checkpoints(self) -> bool:
        """Whether the next recorded step should save substep `1 .. substeps - 1` boundary checkpoints during forward.

        Returns False for `substeps == 1` (nothing to pre-replay). Rigid-only scenes always capture substep starts in
        forward so `_reverse` replays each substep once instead of twice. Non-rigid / hybrid scenes do so while the
        rollout's extra substep checkpoint footprint stays within `_MAX_NON_RIGID_SUBSTEP_CHECKPOINT_BYTES`, and fall
        back to pre-replaying substep starts during `_reverse` beyond that budget.
        """
        if self._substeps <= 1 or not self._differentiable_solvers:
            return False
        if self._rigid_only:
            return True
        if (
            self._rollout_substep_checkpoint_bytes + self._substep_checkpoint_bytes
            > _MAX_NON_RIGID_SUBSTEP_CHECKPOINT_BYTES
        ):
            return False
        self._rollout_substep_checkpoint_bytes += self._substep_checkpoint_bytes
        return True

    def _step(
        self,
        record: ReplayRecord | None = None,
        substep_checkpoints: list[list[SystemCheckpoint]] | None = None,
    ):
        """Run the substeps of a step, saving in `record` the outputs its replays read (see 'ReplayRecord').

        When `substep_checkpoints` is provided, also appends the boundary checkpoints at the start of substeps
        `1 .. substeps - 1` so `_reverse` can replay each substep once without a pre-replay pass.
        """
        self._steps += 1
        # The solvers record what their substeps write at once (see 'ChangeLog.commit'), the couplers and the
        # solvers reading the derived arrays of another one refreshing them first as the step starts.
        with untracked_launches(refresh=True):
            for i_substep in range(self._substeps):
                with record.saving(i_substep) if record is not None else contextlib.nullcontext():
                    self.substep()
                self._cur_substep_global += 1
                if substep_checkpoints is not None and i_substep < self._substeps - 1:
                    substep_checkpoints.append(
                        [solver.save_checkpoint(boundary_only=True) for solver in self._differentiable_solvers]
                    )
        # The inputs held over the step, which the next write or read of them puts back first
        for solver in self._active_solvers:
            solver.changelog.mark_stale(StateChange.INPUT)

    def _reverse(
        self,
        substep_start: int,
        steps_start: torch.Tensor,
        checkpoints: list[list[SystemCheckpoint]],
        record: ReplayRecord,
    ) -> None:
        """
        Run the backward pass of the step starting at the given global substep, from the boundary checkpoints of the
        differentiable solvers and the outputs the step saved for its replays (see 'ReplayRecord').

        Each substep, last first, is replayed from its start while its kernels are recorded, and the recorded kernels
        reversed (see LaunchRecorder), the end of the step with the last one. When `checkpoints` already holds the
        start of every substep (captured during `_step`), each substep is replayed once; otherwise substeps
        `0 .. substeps - 2` are pre-replayed once beforehand to save their starts. The clocks of the environments go
        back to `steps_start`, the steps they counted before it.
        """
        differentiable_solvers = self._differentiable_solvers
        substeps_checkpoints = [list(zip(differentiable_solvers, ckpts)) for ckpts in checkpoints]
        self._cur_substep_global = substep_start
        # The replay runs at the time of the step, which the clocks counted once it started
        self._steps.copy_(steps_start)
        self._steps += 1
        has_substep_checkpoints = len(substeps_checkpoints) == self._substeps
        if not has_substep_checkpoints:
            restore_checkpoints(substeps_checkpoints[0])
            for i_substep in range(self._substeps - 1):
                with record.replaying(i_substep):
                    self.substep()
                self._cur_substep_global += 1
                substeps_checkpoints.append(
                    [(solver, solver.save_checkpoint(boundary_only=True)) for solver in differentiable_solvers]
                )
        for i_substep in reversed(range(self._substeps)):
            self._cur_substep_global = substep_start + i_substep
            is_last_substep = i_substep == self._substeps - 1
            if has_substep_checkpoints or not is_last_substep:
                restore_checkpoints(substeps_checkpoints[i_substep])
            with record.replaying(i_substep), LaunchRecorder() as recorder:
                self.substep()
                if is_last_substep and self.rigid_solver.is_active:
                    self.rigid_solver.clear_external_force()
            recorder.reverse()
        self._cur_substep_global = substep_start
        self._steps.copy_(steps_start)

    def substep(self):
        # The launches of the substep go untracked, which run no refresh first (see 'ChangeLog.refresh_states')
        for solver in self._active_solvers:
            solver.changelog.refresh_states()
        # The kernels read the time of each environment from the simulator state, which keeps their launch context
        # cacheable
        i_substep = self._cur_substep_global % self._substeps
        kernel_set_time(i_substep, self._steps, self.sim_state, self._substeps, self._substep_dt)
        self._coupler.preprocess()
        self.substep_pre_coupling()
        self._coupler.couple()
        self.substep_post_coupling()
        # The soft parts of the hybrid entities follow their rigid links once the soft particles left the grid
        if self._rigid_mpm_hybrid is not None:
            self._rigid_mpm_hybrid.update_soft_parts()
        if self.rigid_solver.is_active:
            self.rigid_solver.flush_external_wrenches()
        # The substep wrote the state of every solver and computed every array derived from it, which each solver
        # records at once (see 'ChangeLog.commit'). A solver whose arrays the others read within the substep commits as
        # soon as its own part is over as well (see 'RigidSolver.substep').
        for solver in self._active_solvers:
            solver.changelog.commit()

    # -------------- pre coupling --------------
    def substep_pre_coupling(self):
        for solver in self._active_solvers:
            solver.substep_pre_coupling()

    # -------------- post coupling --------------
    def substep_post_coupling(self):
        for solver in self._active_solvers:
            solver.substep_post_coupling()

    # ------------------------------------------------------------------------------------
    # --------------------------------------- io -----------------------------------------
    # ------------------------------------------------------------------------------------

    def get_state(self) -> SimState:
        """Save the state of all checkpointable systems between steps."""
        solvers = {
            type(system).__name__: system.get_state() for system in self._active_systems if system.is_checkpointable
        }
        sensors = {
            name: array.get_state() for name, array in self._sensor_manager.arrays.items() if array.is_checkpointable
        }
        return SimState(self.scene, self.cur_step_global, solvers, sensors)

    def get_entity(self, name: str | None = None, *, uid: str | None = None) -> "Entity":
        """Return the entity of the given name or short UID (see 'Scene.get_entity')."""
        if not ((name is None) ^ (uid is None)):
            gs.raise_exception("Please specify either one argument between `name` or `uid`.")

        if name is not None:
            try:
                return next(entity for entity in self._entities if entity.name == name)
            except StopIteration as e:
                gs.raise_exception_from(f"Entity not found for name: '{name}'.", e)
        else:  # uid is not None
            matches = [entity for entity in self._entities if entity.uid.match(uid, short_only=True)]
            if matches:
                (match,) = matches
                return match
            gs.raise_exception(f"Entity not found for uid: '{uid}'.")

    def set_gravity(self, gravity, envs_idx=None):
        with mutation_scope(*self._active_solvers, envs_idx=envs_idx):
            for solver in self._solvers:
                if solver.is_active and isinstance(solver, GravityMixin):
                    solver.set_gravity(gravity, envs_idx)

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def para_level(self) -> int:
        """The level of parallelization of the loops of the kernels (see gs.PARA_LEVEL)."""
        return self._para_level

    @property
    def _B(self) -> int:
        warn_once(self, "'Simulator._B' is deprecated. Please use 'Simulator.n_envs_' instead.")
        return self.n_envs_

    @property
    def rigid_only(self) -> bool:
        """Whether the rigid solver alone advances the physics, which lets a step skip the coupling."""
        return self._rigid_only

    def sanitize_envs_idx(self, envs_idx: IndexType | None, *, boolean_mask: bool = False) -> torch.Tensor:
        """Return the indices of the given parallel environments as a tensor, all of them if None.

        A unit-step slice, an integer or a list of consecutive indices returns a view of the environment indices.
        A kernel that accepts a boolean mask can keep it with 'boolean_mask=True' to avoid a device synchronization.
        A scene without parallel environments takes no selection.
        """
        # FIXME: quadrants#1176 - a func cannot test an optional tensor for None, so the kernels sharing funcs over a
        # selection of environments take the indices of all of them, where None would spare the n_envs=0 corner cases.
        if envs_idx is None:
            return self._envs_idx

        if self.n_envs == 0:
            gs.raise_exception("`envs_idx` is not supported for non-parallelized scene.")

        if (
            isinstance(envs_idx, torch.Tensor)
            and envs_idx.ndim == 1
            and envs_idx.dtype in (torch.int32, torch.int64)
            and envs_idx.device == gs.device
        ):
            # Gathering the environment numbers wraps negative indices and produces contiguous indices in one launch
            return self._envs_idx[envs_idx]
        if isinstance(envs_idx, (slice, range)) and (envs_idx.step is None or envs_idx.step > 0):
            # A stepped slice creates a strided Torch view, but Quadrants kernels require contiguous indices
            return self._envs_idx[envs_idx].contiguous()
        if isinstance(envs_idx, (int, np.integer)):
            if not -self.n_envs <= envs_idx < self.n_envs:
                gs.raise_exception(f"`envs_idx` out of range: {envs_idx} not in [{-self.n_envs}, {self.n_envs}).")
            if envs_idx < 0:
                envs_idx = envs_idx + self.n_envs
            return self._envs_idx[envs_idx : envs_idx + 1]
        if isinstance(envs_idx, (list, tuple)) and envs_idx and not isinstance(envs_idx[0], bool):
            # A contiguous run of indices given on the host, such as the environments a renderer draws, takes the view
            # of a slice rather than a copy of the indices on the device. A list of booleans is a mask.
            start, n_envs = envs_idx[0], len(envs_idx)
            if (
                isinstance(start, (int, np.integer))
                and 0 <= start
                and start + n_envs <= self.n_envs
                and list(envs_idx) == list(range(start, start + n_envs))
            ):
                return self._envs_idx if n_envs == self.n_envs else self._envs_idx[start : start + n_envs]

        return sanitize_index(envs_idx, -1, self.n_envs, 0, "envs_idx", boolean_mask=boolean_mask)

    @property
    def render_context(self) -> RenderContext:
        """The visual data of the scene, which the renderers and the ray casting on visual geoms read."""
        return self._render_context

    @property
    def sensors(self) -> "gs.List[Sensor]":
        """All the sensors of the scene."""
        return self._sensor_manager.sensors

    @property
    def steps(self) -> torch.Tensor:
        """The number of steps each environment has run since its last reset, of shape [B]."""
        return self._steps

    @property
    def dt(self) -> float:
        """The time duration for each simulation step."""
        return self._dt

    @property
    def substeps(self):
        """The number of substeps per simulation step."""
        return self._substeps

    @property
    def substep_dt(self) -> float:
        """Duration of one substep, in seconds, which is the interval every solver integrates over."""
        return self._substep_dt

    @property
    def scene(self):
        """The scene object that the simulator is associated with."""
        return self._scene

    @property
    def requires_grad(self):
        """Whether the simulator requires gradients."""
        return self._requires_grad

    @property
    def is_forward_ready(self) -> bool:
        """Whether the simulation may step forward, which a backward pass rewinding it forbids until the next reset."""
        return self._is_forward_ready

    @property
    def n_entities(self) -> int:
        """The number of entities in the simulator."""
        return len(self._entities)

    @property
    def entities(self):
        """The list of entities in the simulator."""
        return self._entities

    @property
    def cur_substep_global(self):
        """The current substep of the simulation."""
        return self._cur_substep_global

    @property
    def cur_substep_local(self) -> int:
        """The current substep within the step."""
        warn_once(
            self, "'Simulator.cur_substep_local' is deprecated. Please use 'cur_substep_global % substeps' instead."
        )
        return self._cur_substep_global % self._substeps

    @property
    def step_timer(self) -> StepTimer:
        """The timer of the phases of the steps."""
        return self._step_timer

    @property
    def cur_step_global(self):
        """Number of `scene.step()` calls, counted for the whole batch.

        Use it to tell that the simulation moved on, for instance to invalidate a cache. For the simulated time of an
        environment, use `get_time`.
        """
        return self._cur_substep_global // self._substeps

    def get_time(self, envs_idx=None):
        """The simulated time of each environment, in seconds.

        Environments are stepped and reset independently, so simulated time is per environment, and this is where it
        is read from.
        """
        time = self._steps[indices_to_mask(envs_idx)].to(dtype=gs.tc_float) * self._dt
        return time[0] if self.n_envs == 0 else time

    @property
    def cur_t(self):
        """How far the substep loop has advanced, in seconds: the number of substeps run times the substep interval.

        Shared by every environment, so it tells that the simulation moved on rather than what one environment has
        simulated, which is `get_time`.
        """
        return self._cur_substep_global * self._substep_dt

    @property
    def coupler(self):
        """The coupler object that manages the inter-solver coupling."""
        return self._coupler

    @property
    def solvers(self):
        """The list of solvers in the simulator."""
        return self._solvers

    @property
    def active_solvers(self):
        """The list of active solvers in the simulator."""
        return self._active_solvers


class StepOperation(Operation):
    """A step of a differentiable scene, as one operation of its autograd graph (see genesis.grad.bridge)."""

    def __init__(self, sim: Simulator):
        # See OperationNode in genesis.grad.bridge for the weak reference
        self._sim = weakref.proxy(sim)
        self._substep_start = sim.cur_substep_global
        self._steps_start = sim.steps.clone()
        # The state each differentiable solver holds at the start of the step, from which its backward pass replays it,
        # and the outputs the replays read
        self._checkpoints = None
        self._record = ReplayRecord(sim.substeps)

    def forward(self) -> tuple[torch.Tensor, ...]:
        self._checkpoints = [
            [solver.save_checkpoint(boundary_only=True) for solver in self._sim._differentiable_solvers]
        ]
        save_substeps = self._sim._reserve_substep_checkpoints()
        self._sim._step(self._record, self._checkpoints if save_substeps else None)
        return ()

    def backward(self) -> tuple[torch.Tensor | None, ...]:
        self._sim._reverse(self._substep_start, self._steps_start, self._checkpoints, self._record)
        # The adjoint of every earlier step derives from this one, so an adjoint that is not finite raises during the
        # pass, naming the step a shorter horizon would have to stop before. It is read from every array of the state
        # that carries one, so every differentiable solver is covered. The arrays are those the boundary checkpoint of
        # the step holds, whose gradients the solver lists once (see 'BoundaryItems'). The check does not block where
        # the device allows it, so an error raises one step later, and at the end of the pass for the first step.
        for solver in self._sim._active_solvers:
            if not solver.requires_grad:
                continue
            boundary = solver._boundary_items
            grads = boundary.grads
            if boundary.items_grad_copied:
                grads = grads + [
                    qd_to_torch(item.array.grad, transpose=True)[..., None] for item in boundary.items_grad_copied
                ]
            if grads:
                # The maximum absolute value propagates NaN and both signs of infinity without overflowing.
                # Reduce each gradient first so a single finiteness check covers every array of the step.
                peaks = torch.stack([grad.abs().amax(dim=tuple(range(1, grad.ndim))) for grad in grads])
                solver.flag_errno(BACKWARD_ERROR_CODE.INVALID_GRAD_NAN, ~peaks.isfinite().all(dim=0))
            solver.check_errno(
                blocking=False, context=f"Backward pass of step {self._substep_start // self._sim._substeps}"
            )
        return ()
