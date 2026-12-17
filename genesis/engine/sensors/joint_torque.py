from dataclasses import dataclass
from typing import ClassVar

import torch

import genesis as gs
from genesis.engine.entities.rigid_entity import RigidEntity
from genesis.options.sensors import JointTorque as JointTorqueOptions
from genesis.utils.misc import concat_with_tensor, make_tensor_field

from .base_sensor import SimpleSensor, SimpleSensorMetadata


@dataclass
class JointTorqueSensorMetadata(SimpleSensorMetadata):
    """Shared state for all JointTorqueSensor instances in a scene."""

    solver: "gs.RigidSolver | None" = None
    # Global DOF indices concatenated across all sensor instances in scene order.
    dofs_idx: torch.Tensor = make_tensor_field((0,), dtype_factory=lambda: gs.tc_int)


class JointTorqueSensor(SimpleSensor[JointTorqueOptions, None, JointTorqueSensorMetadata]):
    """
    Measures the generalized effort transmitted from each actuator to its joint output shaft (torque for revolute
    DOFs, force for prismatic DOFs).

    The reading is the commanded actuator effort minus the gearbox losses, derived from Newton's 3rd law at the
    gearbox interface:

        actuator_force = tau_control - armature * qacc + tau_frictionloss + tau_damping

    where ``tau_damping = -damping * vel`` is the viscous passive effort. Gravity, Coriolis and contact loads are
    captured implicitly through the constraint-solved acceleration ``qacc``.
    """

    _anchor_entity_cls = frozenset({RigidEntity})

    def _get_return_format(self) -> tuple[int, ...]:
        # The base constructor asks for the format first, so the DOFs resolve here, every DOF of the entity by default.
        # They are kept local to the entity, whose first DOF may move until the scene builds.
        dofs_selector = gs.indices.Dof.all() if self._options.dofs_idx_local is None else self._options.dofs_idx_local
        with gs.indices.scope(self._manager.sim.rigid_solver), gs.indices.scope(self.entity):
            dofs_idx = dofs_selector.resolve()
        if not dofs_idx:
            gs.raise_exception(f"{type(self).__name__} selects no DOF of entity '{self.entity.name}'.")
        self._dofs_idx_local: tuple[int, ...] = tuple(i_d - self.entity.dof_start for i_d in dofs_idx)
        return (len(self._dofs_idx_local),)

    @classmethod
    def _get_cache_dtype(cls) -> torch.dtype:
        return gs.tc_float

    @gs.assert_unbuilt
    def build(self):
        super().build()

        if self._shared_metadata.solver is None:
            self._shared_metadata.solver = self._manager.sim.rigid_solver

        dofs_idx = torch.tensor(
            [self.entity.dof_start + i_d for i_d in self._dofs_idx_local], dtype=gs.tc_int, device=gs.device
        )
        self._shared_metadata.dofs_idx = concat_with_tensor(self._shared_metadata.dofs_idx, dofs_idx, dim=0)

    @classmethod
    def _update_raw_data(
        cls,
        shared_context: None,
        shared_metadata: JointTorqueSensorMetadata,
        raw_data_T: torch.Tensor,  # shape (n_sensor_dofs, B)
    ):
        solver = shared_metadata.solver
        actuator_force = solver.get_dofs_actuator_force(shared_metadata.dofs_idx)
        if solver.n_envs == 0:
            actuator_force = actuator_force[None]
        raw_data_T.copy_(actuator_force.T)
