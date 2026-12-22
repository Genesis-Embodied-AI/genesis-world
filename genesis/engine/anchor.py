"""The descriptions of what a sensor or a light is attached to, which a scene created from its description resolves."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from genesis.engine.entities.base_entity import Entity

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity import KinematicLink
    from genesis.engine.scene import Scene


@dataclass
class SensorAnchor(ABC):
    """Describe what a sensor is attached to, so a scene recreated from its description can re-attach it.

    Subclass this to describe a new attachment target (such as a joint, a deformable vertex, or a surface point);
    ``Scene._from_description`` resolves each anchor back to its runtime object via ``resolve``.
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
    """Attach a sensor or a light to one link of a kinematic entity, by entity name and local link index."""

    entity_name: str
    link_idx_local: int

    def resolve(self, scene: "Scene") -> "KinematicLink":
        return scene.get_entity(name=self.entity_name).links[self.link_idx_local]
