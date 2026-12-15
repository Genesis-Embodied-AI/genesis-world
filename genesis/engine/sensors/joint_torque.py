import torch

import genesis as gs
from genesis.engine.entities.rigid_entity import RigidEntity
from genesis.options.sensors import JointTorque as JointTorqueOptions

from .base_sensor import Sensor, SimpleSensor, SimpleSensorArray


class JointTorqueSensorArray(SimpleSensorArray[JointTorqueOptions, torch.Tensor]):
    """Array of all JointTorqueSensor instances in a scene."""

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        self.solver = self._sim.rigid_solver
        dofs_idx = [sensor.entity.dof_start + i_d for sensor in self._sensors for i_d in sensor._dofs_idx_local]
        self.dofs_idx = torch.tensor(dofs_idx, dtype=gs.tc_int, device=gs.device)

    def _get_return_format(self, sensor: Sensor) -> tuple[int, ...]:
        return (len(sensor._dofs_idx_local),)

    def _get_cache_dtype(self) -> torch.dtype:
        return gs.tc_float

    def _update_raw_data(self, raw_data: torch.Tensor) -> None:
        actuator_force = self.solver.get_dofs_actuator_force(self.dofs_idx)
        if self.solver.n_envs == 0:
            actuator_force = actuator_force[None]
        raw_data.copy_(actuator_force)


class JointTorqueSensor(SimpleSensor[JointTorqueOptions, JointTorqueSensorArray]):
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
        # Resolve the DOFs here, every DOF of the entity by default, and keep them local to the entity whose first DOF
        # may move until the scene builds.
        dofs_selector = gs.indices.Dof.all() if self._options.dofs_idx_local is None else self._options.dofs_idx_local
        with gs.indices.scope(self._manager.sim.rigid_solver), gs.indices.scope(self.entity):
            dofs_idx = dofs_selector.resolve()
        if not dofs_idx:
            gs.raise_exception(f"{type(self).__name__} selects no DOF of entity '{self.entity.name}'.")
        self._dofs_idx_local: tuple[int, ...] = tuple(i_d - self.entity.dof_start for i_d in dofs_idx)
