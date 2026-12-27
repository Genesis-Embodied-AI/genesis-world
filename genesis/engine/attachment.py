"""Describe what a sensor or a light is attached to, and read the poses of the links they follow."""

from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

import genesis as gs
from genesis.engine.entities.base_entity import Entity

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity.rigid_link import KinematicLink
    from genesis.engine.scene import Scene
    from genesis.engine.solvers.kinematic_solver import KinematicSolver
    from genesis.typing import IndexType


@dataclass
class SensorAnchor(ABC):
    """Describe what a sensor or a light is attached to, so a scene recreated from its description can re-attach it.

    Subclass this to describe a new attachment target (such as a joint, a deformable vertex, or a surface point);
    the scene resolves each anchor back to its runtime object via ``resolve``.
    """

    @abstractmethod
    def resolve(self, scene: "Scene") -> Any:
        """Return the runtime anchor object in ``scene`` that this description names."""

    @staticmethod
    def from_target(anchor: "Entity | KinematicLink | None") -> "SensorAnchor | None":
        """Build the serializable ``SensorAnchor`` for a runtime anchor target."""
        if anchor is None:
            return None
        if isinstance(anchor, Entity):
            return EntityAnchor(entity_name=anchor.name)
        return LinkAnchor(entity_name=anchor.entity.name, link_idx_local=anchor.idx_local)


@dataclass
class EntityAnchor(SensorAnchor):
    """Attach a sensor to an entity as a whole, identified by its scene name."""

    entity_name: str

    def resolve(self, scene: "Scene") -> Entity:
        return scene.get_entity(name=self.entity_name)


@dataclass
class LinkAnchor(SensorAnchor):
    """Attach a sensor or a light to one link of a kinematic entity, identified by entity name and local link index."""

    entity_name: str
    link_idx_local: int

    def resolve(self, scene: "Scene") -> "KinematicLink":
        return scene.get_entity(name=self.entity_name).links[self.link_idx_local]


class SolverLinkGroup(NamedTuple):
    """The links of one solver that some items are attached to, such as sensors or lights."""

    solver: "KinematicSolver"
    links_idx: torch.Tensor
    """The index of the link of each item among those of the solver."""
    cols: torch.Tensor
    """The index of each item among all of them."""

    def get_links_pose(self, envs_idx: "IndexType | None" = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the world position and orientation of the link of each item, one row per environment.

        They have one row without parallel environments, and may be views of the state of the solver.
        """
        pos = self.solver.get_links_pos(self.links_idx, envs_idx, relative=False, copy=None)
        quat = self.solver.get_links_quat(self.links_idx, envs_idx, relative=False, copy=None)
        return (pos[None], quat[None]) if self.solver.n_envs == 0 else (pos, quat)


def group_links_by_solver(links: Sequence["KinematicLink | None"]) -> list[SolverLinkGroup]:
    """Group items by the solver of the link they are attached to, whose poses are then read at once.

    Parameters
    ----------
    links : Sequence[KinematicLink | None]
        The link of each item, None for an item attached to no link, which no group holds.
    """
    solvers_cols = defaultdict(list)
    for i, link in enumerate(links):
        if link is not None:
            solvers_cols[link.entity.solver].append(i)
    return [
        SolverLinkGroup(
            solver,
            links_idx=torch.tensor([links[i].idx for i in cols], dtype=gs.tc_int, device=gs.device),
            cols=torch.tensor(cols, dtype=gs.tc_int, device=gs.device),
        )
        for solver, cols in solvers_cols.items()
    ]
