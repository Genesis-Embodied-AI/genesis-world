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

    def __init__(self, options: JointTorqueOptions):
        super().__init__(options)
        n_dofs = self.entity.n_dofs
        if n_dofs == 0:
            gs.raise_exception(f"JointTorque: entity '{self.entity.name}' has no DOFs.")
        # Every joint of the entity by default
        if self._options.dofs_idx_local is None:
            self._options.dofs_idx_local = tuple(range(n_dofs))
        elif any(not 0 <= i < n_dofs for i in self._options.dofs_idx_local):
            gs.raise_exception(f"JointTorque: dofs_idx_local contains out-of-range indices for {n_dofs} DOFs.")

    def _get_return_format(self) -> tuple[int, ...]:
        # The base constructor asks for it before the default joints are set
        dofs_idx_local = self._options.dofs_idx_local
        return (self.entity.n_dofs if dofs_idx_local is None else len(dofs_idx_local),)

    @classmethod
    def _get_cache_dtype(cls) -> torch.dtype:
        return gs.tc_float

    @gs.assert_unbuilt
    def build(self):
        super().build()

        if self._shared_metadata.solver is None:
            self._shared_metadata.solver = self._manager.sim.rigid_solver

        dofs_idx = torch.tensor(
            [self.entity.dof_start + i for i in self._options.dofs_idx_local],
            dtype=gs.tc_int,
            device=gs.device,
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
