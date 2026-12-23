from typing import TYPE_CHECKING

import quadrants as qd

from .base_entity import EntityHooks
from .particle_entity import ParticleEntity, ParticleEntityDescription

if TYPE_CHECKING:
    from genesis.engine.solvers.sph_solver import SPHSolver


class SPHEntityDescription(ParticleEntityDescription):
    """Describe one SPH entity as its resolution left it: its sampled particles."""


@qd.data_oriented
class SPHEntity(ParticleEntity):
    """
    SPH-based particle entity.

    Parameters
    ----------
    hooks : EntityHooks
        The identifier of the entity and the calls of the scene adding and reading its sensors.
    solver : Solver
        The solver handling the simulation logic.
    desc : SPHEntityDescription
        The description the entity is created from, holding its spec, its surface and its sampled particles.
    particle_size : float
        The size of each particle.
    idx : int
        Index of this entity in the scene.
    particle_start : int
        Start index for the particles belonging to this entity.
    """

    _description_cls = SPHEntityDescription

    def __init__(
        self,
        hooks: EntityHooks,
        solver: "SPHSolver",
        desc: SPHEntityDescription,
        particle_size: float,
        idx: int,
        particle_start: int,
    ) -> None:
        super().__init__(hooks, solver, desc, particle_size, idx, particle_start, need_skinning=False)

    def _add_particles_to_solver(self):
        self._solver.add_particles(self.active, self._particle_start, self.material, self._particles)

    # ------------------------------------------------------------------------------------
    # ---------------------------------- io & control ------------------------------------
    # ------------------------------------------------------------------------------------

    def get_position(self, envs_idx=None):
        return self.get_particles_pos(envs_idx)

    # ------------------------------------------------------------------------------------
    # --------------------------------- naming methods -----------------------------------
    # ------------------------------------------------------------------------------------

    def _get_morph_identifier(self) -> str:
        return f"sph_{super()._get_morph_identifier()}"
