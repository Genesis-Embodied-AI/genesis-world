"""Selectors of the entities of a scene and of their links, geoms and vertices, which entity specs and sensors take."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from enum import IntEnum
from fnmatch import fnmatchcase
from functools import reduce
from typing import TYPE_CHECKING, Annotated, Any, Self

import numpy as np

from pydantic import ConfigDict, Field, StrictBool, model_validator

import genesis as gs
from genesis.repr_base import get_public_name
from genesis.typing import IArrayType, PositiveFloat, StrArrayType, StrictInt, Vec3FType

from .options import Options

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity.rigid_link import KinematicLink
    from genesis.engine.scene import Scene
    from genesis.engine.solvers.base_solver import Solver


# The scenes, solvers and entities that narrow the selectors resolved within the block, outermost first
_ACTIVE_SCOPES: ContextVar[tuple["Scene | Solver | gs.engine.entities.Entity", ...]] = ContextVar(
    "indices_scopes", default=()
)


class _ScopeLevel(IntEnum):
    SCENE = 0
    SOLVER = 1
    ENTITY = 2


def _get_scope_level(owner: "Scene | Solver | gs.engine.entities.Entity") -> _ScopeLevel:
    if isinstance(owner, gs.engine.scene.Scene):
        return _ScopeLevel.SCENE
    if isinstance(owner, gs.engine.solvers.base_solver.Solver):
        return _ScopeLevel.SOLVER
    if isinstance(owner, gs.engine.entities.Entity):
        return _ScopeLevel.ENTITY
    gs.raise_exception(f"A scope is a scene, a solver or an entity, got {type(owner).__name__}.")


def _get_scope_owner(*levels: _ScopeLevel) -> "Scene | Solver | gs.engine.entities.Entity | None":
    return next((owner for owner in reversed(_ACTIVE_SCOPES.get()) if _get_scope_level(owner) in levels), None)


@contextmanager
def scope(owner: "Scene | Solver | gs.engine.entities.Entity | None") -> Iterator[None]:
    """Narrow the selectors resolved within the block to a scene, a solver or an entity.

    A scope narrows the selectors of a lower level than its own and leaves the others: a ``gs.indices.Entity`` selects
    among the entities of the innermost scene or solver scope, and a ``gs.indices.Link`` among the links of the
    innermost entity scope. A nested scope narrows the one enclosing it, a solver of its scene or an entity of its
    solver. A scene gives its scope to the selectors resolved as it builds.

    Parameters
    ----------
    owner : Scene | Solver | Entity | None
        The scene, the solver or the entity to narrow to, None for no scope.
    """
    scopes = _ACTIVE_SCOPES.get()
    if owner is not None:
        if scopes:
            parent = scopes[-1]
            level, parent_level = _get_scope_level(owner), _get_scope_level(parent)
            if parent_level >= level:
                gs.raise_exception(
                    "A nested scope narrows the one enclosing it: a scene, then a solver, then an entity."
                )
            if parent_level == _ScopeLevel.SCENE:
                is_inside = owner in parent.entities if level == _ScopeLevel.ENTITY else owner in parent.sim.solvers
            else:
                is_inside = owner.solver is parent
            if not is_inside:
                owner_str = f"entity '{owner.name}'" if level == _ScopeLevel.ENTITY else type(owner).__name__
                gs.raise_exception(f"The {owner_str} lies outside of the {type(parent).__name__} in scope.")
        scopes = (*scopes, owner)
    token = _ACTIVE_SCOPES.set(scopes)
    try:
        yield
    finally:
        _ACTIVE_SCOPES.reset(token)


class _Selection(Options):
    """A selector of the entities of a scene or of the parts of an entity, which entity specs and sensors take.

    Selectors of one type combine with ``|``, holding what either holds, and with ``&``, holding what both hold. A
    combination keeps its members as given and resolves them as it resolves (see ``gs.entities.Rigid.select``). Given
    to the constructor of another type of selector, a selector converts into it, such as
    ``gs.indices.Link(gs.indices.Entity.named("floor"))``: it resolves first, and its result converts one step as the
    selector holding it resolves.
    """

    model_config = ConfigDict(frozen=True)

    members: Annotated[tuple[Self, ...], Field(min_length=2, strict=False)] | None = None
    is_intersection: StrictBool = False
    source: "_Selection | None" = None

    def __init__(self, source: "_Selection | None" = None, /, **data: Any) -> None:
        if source is not None:
            data["source"] = source
        super().__init__(**data)

    @model_validator(mode="after")
    def _check_members(self) -> Self:
        if self.is_intersection and self.members is None:
            gs.raise_exception("An intersection of selectors takes members.")
        if self.source is not None and not isinstance(self.source, self._get_source_types()):
            gs.raise_exception(f"gs.{get_public_name(type(self))} converts no gs.{get_public_name(type(self.source))}.")
        return self

    @staticmethod
    def _get_source_types() -> "tuple[type[_Selection], ...]":
        # The types of selector a selector of this type converts, which it resolves one step further
        return ()

    def __or__(self, other: Self) -> Self:
        return self._combine(other, is_intersection=False)

    def __and__(self, other: Self) -> Self:
        return self._combine(other, is_intersection=True)

    def _combine(self, other: Self, is_intersection: bool) -> Self:
        if type(other) is not type(self):
            return NotImplemented
        # A combination of the same operator flattens, so that 'a | b | c' holds three members, unless it converts
        # another selector that its members resolve in
        members = [
            member
            for selector in (self, other)
            for member in (
                selector.members
                if selector.members is not None
                and selector.is_intersection == is_intersection
                and selector.source is None
                else (selector,)
            )
        ]
        return type(self)(members=tuple(members), is_intersection=is_intersection)

    def _resolve_members(self, parts_idx: list[np.ndarray]) -> np.ndarray:
        """Combine the indices of the parts each member holds, as the operator of the combination does."""
        return reduce(np.intersect1d if self.is_intersection else np.union1d, parts_idx)


class Link(_Selection):
    """Select the links of an entity by name, or the links of the subtrees under some links (see ``named``).

    It resolves among the links of the entity in scope (see ``gs.indices.scope``). Given an entity selector, it selects
    the link of each of its entities, and raises as it resolves on an entity holding several links or none, while
    ``gs.indices.KinematicEntity.select`` selects some links of each entity. Combined with an entity selector, it
    selects links, the entity selector converting into a link selector.
    """

    names: Annotated[StrArrayType, Field(min_length=1)] | None = None
    is_subtree: StrictBool = False

    @model_validator(mode="after")
    def _check_single_selection(self) -> Self:
        if (self.names is None) == (self.members is None) and (self.names is not None or self.source is None):
            gs.raise_exception(
                "gs.indices.Link takes names, members combined with '|' or '&', or the selector it converts."
            )
        return self

    @classmethod
    def named(cls, *names: str) -> Self:
        """Select the links of the given names.

        A name is an exact link name or a glob pattern such as 'finger*', matched case-sensitively whatever the
        platform. A literal '*', '?' or '[' in a link name is matched by enclosing it in brackets, so 'arm[[]1]' selects
        the link 'arm[1]'. A name matching no link raises in ``add_entity``. A link the asset parser merges into its
        parent loses its name, so keep it with the 'links_to_keep' option of the morph to select it.
        """
        return cls(names=names)

    @classmethod
    def subtree(cls, *names: str) -> Self:
        """Select the links of the given names and every link below them in the kinematic tree, such as a gripper.

        The names match as for ``named``. Of a subtree and a selection inside it setting one field of one geom, the
        finer level applies, then the later call (see ``gs.entities.Rigid.select``).
        """
        return cls(names=names, is_subtree=True)

    @staticmethod
    def _get_source_types() -> "tuple[type[_Selection], ...]":
        return (Entity,)

    def _combine(self, other: "_Selection", is_intersection: bool) -> Self:
        # A combination narrows, an entity selector converting into a link selector
        return super()._combine(Link(other) if isinstance(other, Entity) else other, is_intersection)

    def __ror__(self, other: "_Selection") -> Self:
        return Link(other)._combine(self, is_intersection=False) if isinstance(other, Entity) else NotImplemented

    def __rand__(self, other: "_Selection") -> Self:
        return Link(other)._combine(self, is_intersection=True) if isinstance(other, Entity) else NotImplemented

    def resolve(self) -> "list[KinematicLink]":
        """Return the links that this selector selects.

        Without a selector to convert, it selects among the links of the entity in scope (see ``gs.indices.scope``), a
        link name meaning nothing outside of an entity, so resolving with no entity in scope raises.

        Returns
        -------
        links : list[KinematicLink]
            The selected links, entity after entity, each in the order of its links.
        """
        if self.source is not None:
            links = []
            for item in self.source.resolve():
                # A link converts into itself
                if not isinstance(item, gs.engine.entities.Entity):
                    links.append(item)
                elif not issubclass(item.solver.entity_selector_cls, KinematicEntity):
                    gs.raise_exception(f"Entity '{item.name}' holds no links.")
                elif self.names is not None or self.members is not None:
                    links.extend(item.links[i_l] for i_l in self._resolve_in(item))
                elif item.n_links != 1:
                    gs.raise_exception(
                        f"Entity '{item.name}' holds {item.n_links} links, so it converts into no single link. Select "
                        "some with gs.indices.KinematicEntity.named(...).select(...)."
                    )
                else:
                    links.extend(item.links)
            return links
        if self.members is not None:
            members_links = [member.resolve() for member in self.members]
            links_by_idx = {link.idx: link for member_links in members_links for link in member_links}
            if self.is_intersection:
                links_idx = set.intersection(*({link.idx for link in member_links} for member_links in members_links))
                return [link for i_l, link in links_by_idx.items() if i_l in links_idx]
            return list(links_by_idx.values())
        entity = _get_scope_owner(_ScopeLevel.ENTITY)
        if entity is None:
            gs.raise_exception(
                "gs.indices.Link selects links within an entity, and none is in scope. Select the links of an entity "
                "with gs.indices.KinematicEntity.named(...).select(...)."
            )
        return [entity.links[i_l] for i_l in self._resolve_in(entity)]

    def _resolve(self, links_path: list[tuple[str, ...]]) -> np.ndarray:
        # The links of the entity the caller resolves in, which a selector converting another one never selects
        if self.source is not None:
            gs.raise_exception("A gs.indices.Link converting another selector selects the links of other entities.")
        return self._resolve_paths(links_path)

    def _resolve_paths(self, links_path: list[tuple[str, ...]]) -> np.ndarray:
        if self.names is None:
            assert self.members is not None
            return self._resolve_members([member._resolve(links_path) for member in self.members])
        links_name = [link_path[-1] for link_path in links_path]
        unknown_names = [name for name in self.names if not any(fnmatchcase(l_name, name) for l_name in links_name)]
        if unknown_names:
            gs.raise_exception(
                f"No link matches {unknown_names}. Existing links: {links_name}. A link the asset parser merges into "
                "its parent keeps its name with the 'links_to_keep' option of the morph."
            )
        # A subtree holds every link whose path from the root of its tree passes through one of its roots
        links_name_checked = links_path if self.is_subtree else [(link_name,) for link_name in links_name]
        is_selected = [
            any(fnmatchcase(link_name, name) for link_name in link_names for name in self.names)
            for link_names in links_name_checked
        ]
        return np.flatnonzero(is_selected)

    def _resolve_in(self, entity: "gs.engine.entities.rigid_entity.KinematicEntity") -> np.ndarray:
        # The path of a link holds the names from the root of its tree down to it, parents preceding children. The
        # parent of the base link of an entity attached to another one lies outside of the entity, which roots the path.
        links_path: list[tuple[str, ...]] = []
        for link in entity.links:
            i_p = link.parent_idx - entity.link_start
            links_path.append((*(links_path[i_p] if 0 <= i_p < len(links_path) else ()), link.name))
        return self._resolve_paths(links_path)


class Entity(_Selection):
    """Select the entities of a scene by name.

    It resolves among the entities of the scene or solver in scope (see ``gs.indices.scope``), so the entities it
    selects may be added after the selector is written. Given a selector of links or of other entities, it selects the
    entities holding them. A sequence of selectors selects the union of its items, in the order its items select them.
    """

    names: Annotated[StrArrayType, Field(min_length=1)] | None = None

    @model_validator(mode="after")
    def _check_single_selection(self) -> Self:
        if sum(value is not None for value in (self.names, self.members, self.source)) != 1:
            gs.raise_exception(
                f"gs.{get_public_name(type(self))} takes names, members combined with '|' or '&', or the selector it "
                "converts."
            )
        return self

    @classmethod
    def named(cls, *names: str) -> Self:
        """Select the entities of the given names.

        A name is an exact entity name or a glob pattern such as 'box*', matched case-sensitively. A name matching no
        entity raises as the selector resolves.
        """
        return cls(names=names)

    @staticmethod
    def _get_source_types() -> "tuple[type[_Selection], ...]":
        return (Entity, Link)

    def resolve(self) -> "list[gs.engine.entities.Entity]":
        """Return the entities that this selector selects among those in scope (see ``gs.indices.scope``).

        Returns
        -------
        entities : list[Entity]
            The selected entities, in the order of the entities in scope.
        """
        entities = self._get_scope_entities()
        return [entities[i_e] for i_e in self._resolve(entities)]

    @staticmethod
    def _get_scope_entities() -> "Sequence[gs.engine.entities.Entity]":
        owner = _get_scope_owner(_ScopeLevel.SCENE, _ScopeLevel.SOLVER)
        if owner is None:
            gs.raise_exception(
                "gs.indices.Entity selects among the entities of a scene or a solver, and none is in scope."
            )
        return owner.entities

    def _get_selected_mask(self, entities: "Sequence[gs.engine.entities.Entity]") -> list[bool]:
        if self.source is not None:
            # A selector converting another one selects the entities holding what the other one selects
            entities_selected = {
                item if isinstance(item, gs.engine.entities.Entity) else item.entity for item in self.source.resolve()
            }
            entities_is_selected = [entity in entities_selected for entity in entities]
        else:
            unknown_names = [name for name in self.names if not any(fnmatchcase(e.name, name) for e in entities)]
            if unknown_names:
                gs.raise_exception(
                    f"No entity matches {unknown_names}. Existing entities: {[e.name for e in entities]}."
                )
            entities_is_selected = [any(fnmatchcase(e.name, name) for name in self.names) for e in entities]
        # A selector selects the entities of the solvers declaring it or one of its subclasses (see 'Solver')
        for entity, is_selected in zip(entities, entities_is_selected):
            entity_selector_cls = entity.solver.entity_selector_cls
            if is_selected and not issubclass(entity_selector_cls, type(self)):
                gs.raise_exception(
                    f"Entity '{entity.name}' belongs to the {type(entity.solver).__name__}, whose entities "
                    f"gs.indices.{entity_selector_cls.__name__} selects, and gs.indices.{type(self).__name__} excludes."
                )
        return entities_is_selected

    def _resolve(self, entities: "Sequence[gs.engine.entities.Entity]") -> np.ndarray:
        # The indices of the selected entities among the entities
        if self.members is not None:
            return self._resolve_members([member._resolve(entities) for member in self.members])
        return np.flatnonzero(self._get_selected_mask(entities))


class KinematicEntity(Entity):
    """Select the entities of a kinematic or rigid solver by name, or some of their links (see ``select``)."""

    def select(self, selector: Link) -> Link:
        """Select the given links of each selected entity, combined with '|' or '&' to select several."""
        if selector.source is not None:
            gs.raise_exception("gs.indices.KinematicEntity selects links by name, which select no other entity.")
        return selector.model_copy(update={"source": self})


class RigidEntity(KinematicEntity):
    """Select the entities of a rigid solver by name, or some of their links (see ``gs.indices.KinematicEntity``).

    Given a selector of other entities, it raises as it resolves on an entity of another solver.
    """


class _SolverLink(_Selection):
    """The link of a raw index among the links of the solver in scope, which deprecated sensor options take."""

    idx: Annotated[StrictInt, Field(ge=0)]

    def resolve(self) -> "list[KinematicLink]":
        solver = _get_scope_owner(_ScopeLevel.SOLVER)
        if solver is None:
            gs.raise_exception("A raw link index designates a link of a solver, and none is in scope.")
        if self.idx >= solver.n_links:
            gs.raise_exception(f"Link index {self.idx} is out of range [0, {solver.n_links}).")
        return [solver.links[self.idx]]


class _OrdinalIndex(_Selection):
    """Select elements by their ordinal, as numpy indexes a range of the number of elements.

    The selection is ordinals or a span (a slice). Each subclass checks that a selection states exactly one.
    """

    ordinals: IArrayType | None = None
    span: tuple[StrictInt | None, StrictInt | None, StrictInt | None] | None = None

    @classmethod
    def at(cls, idx: "int | slice | np.typing.ArrayLike") -> Self:
        """Select the elements a numpy index picks: an ordinal, ordinals or a slice.

        The index is local to the selection it is selected in, as the ``*_idx_local`` arguments of the entity getters
        are local to the entity. Selected on the entity spec, it counts the elements of the whole entity. Selected on
        a link selection, it counts the geoms of each selected link apart, so
        ``spec.select(fingers).select(gs.indices.Geom.at(0))`` selects the first geom of every finger. The elements
        count in the order the entity lists them: its collision geoms link after link in the order of ``entity.links``,
        as the asset states them before post-processing (see ``Geom``), its visual geoms link after link as the asset
        splits them (see ``VGeom``), or the vertices of its volume mesh.
        """
        if isinstance(idx, slice):
            return cls(span=(idx.start, idx.stop, idx.step))
        idx = np.atleast_1d(idx)
        if not np.issubdtype(idx.dtype, np.integer):
            gs.raise_exception(
                f"gs.{get_public_name(cls)}.at takes integer ordinals or a slice, not {idx.dtype}. Convert a boolean "
                "mask with 'np.flatnonzero'."
            )
        return cls(ordinals=tuple(idx.tolist()))

    def _resolve_ordinals(self, n: int, domain: str) -> np.ndarray:
        """Return the sorted ordinals selected among 'n' elements, raising on an ordinal out of range."""
        if self.span is not None:
            idx = slice(*self.span)
        else:
            idx = np.array(self.ordinals)
        try:
            ordinals = np.unique(np.arange(n, dtype=gs.np_int)[idx])
        except (IndexError, ValueError) as e:
            gs.raise_exception_from(f"gs.{get_public_name(type(self))} selects no valid {domain} among {n}: {self}.", e)
        return ordinals


class _NamedOrdinalIndex(_OrdinalIndex):
    """Select geoms by their ordinal in the asset or by name (see ``named``)."""

    names: Annotated[StrArrayType, Field(min_length=1)] | None = None

    @model_validator(mode="after")
    def _check_single_selection(self) -> Self:
        if sum(selection is not None for selection in (self.ordinals, self.span, self.names, self.members)) != 1:
            gs.raise_exception(
                f"gs.{get_public_name(type(self))} takes one of ordinals, a span, names and members combined with "
                "'|' or '&'."
            )
        return self

    @classmethod
    def named(cls, *names: str) -> Self:
        """Select the geoms of the given names.

        A name is matched against the names the asset gives its geoms, as an exact name or a glob pattern such as
        'pad*', case-sensitively whatever the platform. A literal '*', '?' or '[' in a geom name is matched by enclosing
        it in brackets, so 'pad[[]1]' selects the geom 'pad[1]'. A geom the asset leaves unnamed, such as an MJCF geom
        stating a class alone or any URDF geom, cannot be selected by name, so select it by ordinal (see ``at``). USD
        names a geom by its full prim path, so a pattern such as '*/collision' selects it. A name matching no geom of
        the entity raises in ``add_entity``.
        """
        return cls(names=names)

    def _resolve(self, geoms_name: list[str], geoms_scope: np.ndarray) -> np.ndarray:
        if self.members is not None:
            return self._resolve_members([member._resolve(geoms_name, geoms_scope) for member in self.members])
        if self.names is None:
            scopes_geoms_idx = [np.flatnonzero(geoms_scope == scope) for scope in np.unique(geoms_scope)]
            return np.sort(
                np.concatenate(
                    [
                        scope_geoms_idx[self._resolve_ordinals(len(scope_geoms_idx), "geom")]
                        for scope_geoms_idx in scopes_geoms_idx
                    ]
                )
            )
        # An unnamed geom, whose name is empty, matches no pattern, not even '*'
        unknown_names = [
            name for name in self.names if not any(g_name and fnmatchcase(g_name, name) for g_name in geoms_name)
        ]
        if unknown_names:
            gs.raise_exception(f"No geom matches {unknown_names}. Existing geoms: {geoms_name}.")
        is_selected = [
            bool(geom_name) and any(fnmatchcase(geom_name, name) for name in self.names) for geom_name in geoms_name
        ]
        return np.flatnonzero(is_selected)


class Geom(_NamedOrdinalIndex):
    """Select collision geoms by their ordinal in the asset or by name.

    An ordinal counts the collision geoms of the selection it is selected in (see ``at``). Post-processing splits a geom
    into convex pieces and fuses geoms with identical properties, which renumbers ``entity.geoms``, so an ordinal counts
    the geoms as the asset states them, and selecting one selects every piece of it. Geoms whose values differ never
    fuse, so a value set on a selection never reaches a geom it does not hold.

    Names match as ``named`` states.
    """


class VGeom(_NamedOrdinalIndex):
    """Select visual geoms by their ordinal in the asset or by name.

    An ordinal counts the visual geoms of the selection it is selected in (see ``at``), as the asset splits them: a
    mesh holding several materials loads as one visual geom per material.

    Names match as ``named`` states.
    """


class Vertex(_OrdinalIndex):
    """Select vertices of an entity, by ordinal or by position in the frame of its morph.

    A selection resolves once, as the entity is added, on the vertices of its simulation mesh. The frame of the morph
    holds the vertices as the morph states them once scaled, relative to its 'pos' and before its 'quat' and its
    offset place them, so a selection keeps its vertices wherever the entity starts.
    """

    box: tuple[Vec3FType, Vec3FType] | None = None
    closest_pos: Vec3FType | None = None
    max_distance: PositiveFloat | None = None

    @model_validator(mode="after")
    def _check_single_selection(self) -> Self:
        selections = (self.ordinals, self.span, self.box, self.closest_pos, self.members)
        if sum(selection is not None for selection in selections) != 1:
            gs.raise_exception(
                "Select vertices with one of 'Vertex.at', 'in_box' and 'closest_to', combined with '|' or '&'."
            )
        if (self.closest_pos is None) != (self.max_distance is None):
            gs.raise_exception("'Vertex.closest_to' takes a position and a max distance together.")
        if self.box is not None and any(lower > upper for lower, upper in zip(*self.box)):
            gs.raise_exception(f"The lower corner {self.box[0]} of a box exceeds its upper corner {self.box[1]}.")
        return self

    @classmethod
    def in_box(cls, lower: Vec3FType, upper: Vec3FType) -> Self:
        """Select the vertices inside an axis-aligned box of the frame of the morph, bounds included."""
        return cls(box=(lower, upper))

    @classmethod
    def closest_to(cls, pos: Vec3FType, max_distance: float) -> Self:
        """Select the vertex closest to a point of the frame of the morph, which must lie within 'max_distance'."""
        return cls(closest_pos=pos, max_distance=max_distance)

    def _resolve(self, verts_pos: np.ndarray) -> np.ndarray:
        if self.members is not None:
            return self._resolve_members([member._resolve(verts_pos) for member in self.members])
        if self.box is not None:
            # A vertex on a bound counts as inside, within a rounding error of its position that scales with the mesh
            tol = 1e-6 * max(np.ptp(verts_pos, axis=0).max(), 1.0)
            lower, upper = np.array(self.box[0]) - tol, np.array(self.box[1]) + tol
            is_inside = np.all((lower <= verts_pos) & (verts_pos <= upper), axis=-1)
            if not is_inside.any():
                gs.raise_exception(f"No vertex lies inside the box from {self.box[0]} to {self.box[1]}.")
            return np.flatnonzero(is_inside)
        if self.closest_pos is not None:
            distances = np.linalg.norm(verts_pos - np.array(self.closest_pos), axis=-1)
            i_v = np.argmin(distances)
            if distances[i_v] > self.max_distance:
                gs.raise_exception(
                    f"The vertex closest to {self.closest_pos} lies {distances[i_v]:.4g} m away, beyond max_distance "
                    f"{self.max_distance}."
                )
            if np.count_nonzero(distances <= distances[i_v] + gs.EPS) > 1:
                gs.raise_exception(
                    f"Several vertices are the closest to {self.closest_pos}. Move the point to pick one."
                )
            return np.array([i_v], dtype=gs.np_int)
        return self._resolve_ordinals(len(verts_pos), "vertex")
