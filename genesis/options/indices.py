"""Selectors of the entities of a scene and of their links, joints, DOFs, geoms and vertices, for specs and sensors."""

import operator
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from enum import IntEnum
from fnmatch import fnmatchcase
from functools import reduce
from typing import TYPE_CHECKING, Annotated, Any, Self

import numpy as np

import igl
from pydantic import BeforeValidator, ConfigDict, Field, StrictBool, model_validator

import genesis as gs
from genesis.repr_base import get_public_name
from genesis.typing import IArrayType, PositiveFloat, StrArrayType, StrictInt, Vec3FType

from .options import Options

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity.rigid_joint import RigidJoint
    from genesis.engine.entities.rigid_entity.rigid_link import KinematicLink, RigidLink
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
    solver, and entering the innermost scope again changes nothing. A scene gives its scope to the selectors resolved as
    it builds and as entities are added.

    Parameters
    ----------
    owner : Scene | Solver | Entity | None
        The scene, the solver or the entity to narrow to, None for no scope.
    """
    scopes = _ACTIVE_SCOPES.get()
    if owner is not None and not (scopes and scopes[-1] is owner):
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

    Through ``select``, a selector selects some parts of each element another selector selects, such as some links of
    some entities. Given to the constructor of another type of selector, a selector converts each of its elements into
    the single element of that type it holds, such as ``gs.indices.Link(gs.indices.Entity.named("floor"))``, raising as
    it resolves on an element holding several or none. Either way the other selector resolves first, and its result
    converts one step as the selector holding it resolves. Selectors combine with ``|``, holding what either holds, and
    with ``&``, holding what both hold. A combination of selectors of different types narrows, the selector of the
    broader type converting into the narrower one, such as an entity selector combined with a link selector.
    """

    model_config = ConfigDict(frozen=True)

    members: Annotated[tuple[Self, ...], Field(min_length=2, strict=False)] | None = None
    is_intersection: StrictBool = False
    source: "_Selection | None" = None
    parent: "_Selection | None" = None
    is_per_item: StrictBool = False

    def __init__(self, source: "_Selection | None" = None, /, **data: Any) -> None:
        if source is not None:
            data["source"] = source
        super().__init__(**data)

    @model_validator(mode="after")
    def _check_selection(self) -> Self:
        name = f"gs.{get_public_name(type(self))}"
        if self.is_intersection and self.members is None:
            gs.raise_exception("An intersection of selectors takes members.")
        if self.source is not None:
            if not isinstance(self.source, self._get_source_types()):
                gs.raise_exception(f"{name} converts no gs.{get_public_name(type(self.source))}.")
            if self.parent is not None:
                gs.raise_exception(f"{name} converts a selector or selects parts of the elements of one.")
        if self.parent is not None and not isinstance(self.parent, self._get_parent_types()):
            gs.raise_exception(f"gs.{get_public_name(type(self.parent))} holds no elements of {name}.")
        if sum(selection is not None for selection in self._get_selections()) != (self.source is None):
            gs.raise_exception(
                f"{name} takes one selection, members combined with '|' or '&', or the selector it converts alone."
            )
        return self

    def _get_selections(self) -> tuple[Any, ...]:
        # The ways of selecting of the type of selector, exactly one of which a selector converting none states
        return (self.members,)

    @staticmethod
    def _get_source_types() -> "tuple[type[_Selection], ...]":
        # The types of selector whose elements a selector of this type converts, one element each
        return ()

    @staticmethod
    def _get_parent_types() -> "tuple[type[_Selection], ...]":
        # The types of selector whose elements hold the elements of this type (see 'select')
        return ()

    @classmethod
    def _get_depth(cls) -> int:
        # The number of levels of elements holding the elements of this type, the entities standing at the top
        depth, parent_types = 0, cls._get_parent_types()
        while parent_types:
            depth, parent_types = depth + 1, parent_types[0]._get_parent_types()
        return depth

    @classmethod
    def _coerce(cls, selector: "_Selection", *, is_strict: bool = False) -> Self:
        # A selector of the elements holding elements of this type stands for all of these, level after level, or for
        # the single one each of them holds when strict
        levels = [cls]
        while not isinstance(selector, levels[-1]):
            parent_types = levels[-1]._get_parent_types()
            if not parent_types:
                gs.raise_exception(f"gs.{get_public_name(cls)} takes no gs.{get_public_name(type(selector))}.")
            levels.append(parent_types[0])
        for level in reversed(levels[:-1]):
            selector = level(selector) if is_strict else selector.select(level.all())
        return selector

    def select(self, selector: "_Selection", *, per_item: bool = False) -> "_Selection":
        """Select some parts of each element this selector selects, such as some links of some entities.

        Parameters
        ----------
        selector : gs.indices.Link | gs.indices.Joint | gs.indices.Dof
            The parts to select, of a type whose elements the elements of this selector hold.
        per_item : bool, optional
            Whether the selector resolves among the parts of each element apart, an ordinal counting the parts of each
            element, rather than among the parts of all of them together, in their order. Defaults to False.

        Returns
        -------
        selector : gs.indices.Link | gs.indices.Joint | gs.indices.Dof
            The selector of the selected parts.
        """
        if selector.source is not None or selector.parent is not None:
            gs.raise_exception("A selector converting or selecting parts of another one selects no parts of a third.")
        if not isinstance(self, selector._get_parent_types()):
            gs.raise_exception(
                f"gs.{get_public_name(type(self))} holds no elements of gs.{get_public_name(type(selector))}."
            )
        return selector.model_copy(update={"parent": self, "is_per_item": per_item})

    def resolve(self) -> list[Any]:
        """Return the elements that this selector selects, in the order of the elements holding them.

        Without a selector to convert or to select parts of, it selects among the elements of the scope (see
        ``gs.indices.scope``), and raises with nothing in scope that holds them.
        """
        if self.members is not None and any(m.source is not None or m.parent is not None for m in self.members):
            # Members resolving each against elements of their own combine as their elements do
            members_parts = [member.resolve() for member in self.members]
            parts = list(dict.fromkeys(part for member_parts in members_parts for part in member_parts))
            parts_pos = {part: i for i, part in enumerate(parts)}
            members_parts_pos = [np.array([parts_pos[p] for p in ps], dtype=gs.np_int) for ps in members_parts]
            return [parts[i] for i in self._resolve_members(members_parts_pos)]
        if self.source is not None:
            return [self._get_single_part(element) for element in self.source.resolve()]
        elements = self.parent.resolve() if self.parent is not None else [self._get_scope_element()]
        groups = [self._get_parts(element) for element in elements]
        # The parts of all the elements together in their order, or those of each element apart
        if self.is_per_item:
            return [parts[i] for parts, keys in groups for i in self._resolve_keys(keys)]
        parts = [part for parts, _ in groups for part in parts]
        return [parts[i] for i in self._resolve_keys([key for _, keys in groups for key in keys])]

    def _get_scope_element(self) -> Any:
        entity = _get_scope_owner(_ScopeLevel.ENTITY)
        if entity is None:
            gs.raise_exception(
                f"gs.{get_public_name(type(self))} selects within an entity, and none is in scope. Select within some "
                "entities with select(...) of an entity selector."
            )
        return entity

    def _get_parts(self, element: Any) -> tuple[Sequence[Any], list[Any]]:
        # The parts of an element and the keys that the selections of this type resolve among
        gs.raise_exception(f"gs.{get_public_name(type(self))} resolves within an entity spec alone.")

    def _get_single_part(self, element: Any) -> Any:
        parts, _ = self._get_parts(element)
        if len(parts) != 1:
            domain = type(self).__name__.lower()
            msg = (
                f"{type(element).__name__} '{element.name}' holds {len(parts)} {domain}s, so it converts into no "
                f"single {domain}. Select some with select(...)."
            )
            gs.raise_exception(msg)
        return parts[0]

    def _resolve_keys(self, keys: list[Any]) -> np.ndarray:
        # The indices of the selected parts among the parts of the given keys
        return self._resolve_members([member._resolve_keys(keys) for member in self.members])

    def __or__(self, other: "_Selection") -> Self:
        return self._combine(other, is_intersection=False)

    def __ror__(self, other: "_Selection") -> Self:
        return self._combine(other, is_intersection=False, is_reflected=True)

    def __and__(self, other: "_Selection") -> Self:
        return self._combine(other, is_intersection=True)

    def __rand__(self, other: "_Selection") -> Self:
        return self._combine(other, is_intersection=True, is_reflected=True)

    def _combine(self, other: "_Selection", is_intersection: bool, is_reflected: bool = False) -> Self:
        # The operand of the broader type converts into the narrower type, the other operand handling the operator when
        # its type is the narrower one. A selector of the parts of the elements of another one is narrower, as is one of
        # a derived type.
        if type(other) is not type(self):
            depth, other_depth = self._get_depth(), other._get_depth()
            if not (depth > other_depth or (depth == other_depth and isinstance(self, type(other)))):
                return NotImplemented
            if isinstance(other, self._get_source_types()):
                other = type(self)(other)
            else:
                other = self._coerce(other, is_strict=True)
        # A combination of the same operator flattens, so that 'a | b | c' holds three members, unless it converts or
        # selects parts of another selector that its members resolve against
        members = [
            member
            for selector in ((other, self) if is_reflected else (self, other))
            for member in (
                selector.members
                if selector.members is not None
                and selector.is_intersection == is_intersection
                and selector.source is None
                and selector.parent is None
                else (selector,)
            )
        ]
        return type(self)(members=tuple(members), is_intersection=is_intersection)

    def _resolve_members(self, parts_idx: list[np.ndarray]) -> np.ndarray:
        """Combine the indices of the parts each member holds, as the operator of the combination does."""
        return reduce(np.intersect1d if self.is_intersection else np.union1d, parts_idx)


class _OrdinalIndex(_Selection):
    """Select elements by their ordinal, as numpy indexes a range of the number of elements."""

    ordinals: IArrayType | None = None
    span: tuple[StrictInt | None, StrictInt | None, StrictInt | None] | None = None

    def _get_selections(self) -> tuple[Any, ...]:
        return (self.ordinals, self.span, self.members)

    @classmethod
    def at(cls, idx: "int | slice | np.typing.ArrayLike") -> Self:
        """Select the elements a numpy index picks: an ordinal, ordinals or a slice.

        The elements count in the order of the elements the selector resolves among: those of the entity it resolves
        in, or the parts of all the elements of the selector it selects parts of, together in their order, or of each
        of them apart (see ``select``).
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

    @classmethod
    def all(cls) -> Self:
        """Select every element."""
        return cls(span=(None, None, None))

    def _resolve_ordinals(self, n: int, domain: str) -> np.ndarray:
        """Return the ordinals selected among 'n' elements in the order of the index, raising on one out of range."""
        if self.span is not None:
            idx = slice(*self.span)
        else:
            idx = np.array(self.ordinals)
        try:
            ordinals = np.arange(n, dtype=gs.np_int)[idx]
        except (IndexError, ValueError) as e:
            gs.raise_exception_from(f"gs.{get_public_name(type(self))} selects no valid {domain} among {n}: {self}.", e)
        return ordinals

    def _resolve_keys(self, keys: list[Any]) -> np.ndarray:
        if self.members is not None:
            return super()._resolve_keys(keys)
        return self._resolve_ordinals(len(keys), type(self).__name__.lower())


def _coerce_link(value: Any) -> Any:
    # A name stands for the links of that name, and an ordinal for the link of that ordinal
    if isinstance(value, str):
        return Link.named(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return Link.at(int(value))
    return value


def _coerce_links(value: Any) -> Any:
    # On top of '_coerce_link', a selector of entities stands for all their links, a link of an entity for the link of
    # its name in the entity of its name, and a sequence for the links of all its items. The fields naming a link of the
    # entity in scope ('roots', 'between_start') take '_coerce_link' alone, since these selectors name other entities.
    if isinstance(value, (list, tuple)):
        if not value:
            gs.raise_exception("Expecting at least one link.")
        return reduce(operator.or_, map(_coerce_links, value))
    if isinstance(value, gs.engine.entities.rigid_entity.rigid_link.KinematicLink):
        # Brackets match a literal glob character of a name (see 'Link.named')
        entity_name, link_name = (re.sub(r"[*?[]", r"[\g<0>]", name) for name in (value.entity.name, value.name))
        return Entity.named(entity_name).select(Link.named(link_name))
    if isinstance(value, _Selection) and not isinstance(value, _SolverLink):
        return Link._coerce(value)
    return _coerce_link(value)


def _match_names(names: Sequence[str], keys_name: list[str], domain: str, *, hint: str = "") -> np.ndarray:
    # The indices of the keys whose name matches one of the names, raising on a name matching none
    unknown_names = [name for name in names if not any(fnmatchcase(key_name, name) for key_name in keys_name)]
    if unknown_names:
        gs.raise_exception(f"No {domain} matches {unknown_names}. Existing {domain}s: {keys_name}.{hint}")
    return np.flatnonzero([any(fnmatchcase(key_name, name) for name in names) for key_name in keys_name])


class Entity(_Selection):
    """Select the entities of a scene by name.

    It resolves among the entities of the scene or solver in scope (see ``gs.indices.scope``), so the entities it
    selects may be added after the selector is written. Given a selector of links, joints or other entities, it selects
    the entities holding them.
    """

    names: Annotated[StrArrayType, Field(min_length=1)] | None = None

    def _get_selections(self) -> tuple[Any, ...]:
        return (self.names, self.members)

    @staticmethod
    def _get_source_types() -> "tuple[type[_Selection], ...]":
        return (Entity, Link, Joint)

    @classmethod
    def named(cls, *names: str) -> Self:
        """Select the entities of the given names.

        A name is an exact entity name or a glob pattern such as 'box*', matched case-sensitively. A name matching no
        entity raises as the selector resolves.
        """
        return cls(names=names)

    @classmethod
    def all(cls) -> Self:
        """Select every entity."""
        return cls(names=("*",))

    def resolve(self) -> "list[gs.engine.entities.Entity]":
        """Return the entities that this selector selects among those in scope (see ``gs.indices.scope``).

        Returns
        -------
        entities : list[Entity]
            The selected entities, in the order of the entities in scope.
        """
        owner = _get_scope_owner(_ScopeLevel.SCENE, _ScopeLevel.SOLVER)
        if owner is None:
            gs.raise_exception(
                "gs.indices.Entity selects among the entities of a scene or a solver, and none is in scope."
            )
        entities = owner.entities
        return [entities[i_e] for i_e in self._resolve_keys(entities)]

    def _resolve_keys(self, entities: "Sequence[gs.engine.entities.Entity]") -> np.ndarray:
        if self.members is not None:
            return super()._resolve_keys(entities)
        if self.source is not None:
            # A selector converting another one selects the entities holding what the other one selects
            entities_selected = {
                item if isinstance(item, gs.engine.entities.Entity) else item.entity for item in self.source.resolve()
            }
            entities_is_selected = [entity in entities_selected for entity in entities]
        else:
            entities_is_selected = np.isin(
                np.arange(len(entities)), _match_names(self.names, [e.name for e in entities], "entity")
            )
        # A selector selects the entities of the solvers declaring it or one of its subclasses (see 'Solver')
        for entity, is_selected in zip(entities, entities_is_selected):
            if is_selected and not issubclass(entity.solver.entity_selector_cls, type(self)):
                gs.raise_exception(
                    f"Entity '{entity.name}' is a {type(entity).__name__}, which gs.indices.{type(self).__name__} "
                    "excludes."
                )
        return np.flatnonzero(entities_is_selected)


class KinematicEntity(Entity):
    """Select the entities of a kinematic or rigid solver by name."""


class RigidEntity(KinematicEntity):
    """Select the entities of a rigid solver by name.

    Given a selector of other entities, it raises as it resolves on an entity other than a rigid one.
    """


def _check_kinematic(entity: "gs.engine.entities.Entity") -> None:
    if not issubclass(entity.solver.entity_selector_cls, KinematicEntity):
        gs.raise_exception(f"Entity '{entity.name}' holds no links nor joints.")


class Link(_OrdinalIndex):
    """Select links of an entity by name or ordinal, or the subtrees or the leaves under some links.

    It resolves among the links of the entity in scope (see ``gs.indices.scope``), or among those of the entities of
    the selector it selects links of (see ``select``). A name or an ordinal given where a link selector is expected
    stands for ``named`` or ``at`` of it.
    """

    names: Annotated[StrArrayType, Field(min_length=1)] | None = None
    roots: Annotated["Link | None", BeforeValidator(_coerce_link)] = None
    is_leaves: StrictBool = False

    def _get_selections(self) -> tuple[Any, ...]:
        return (self.names, self.ordinals, self.span, self.roots, self.members)

    @model_validator(mode="after")
    def _check_roots(self) -> Self:
        if self.is_leaves and self.roots is None:
            gs.raise_exception("gs.indices.Link selects the leaves under some links, which it takes.")
        if self.roots is not None and (self.roots.source is not None or self.roots.parent is not None):
            gs.raise_exception("gs.indices.Link selects the subtrees under some links of the entity it resolves in.")
        return self

    @staticmethod
    def _get_source_types() -> "tuple[type[_Selection], ...]":
        return (Entity,)

    @staticmethod
    def _get_parent_types() -> "tuple[type[_Selection], ...]":
        return (Entity,)

    @classmethod
    def named(cls, *names: str) -> Self:
        """Select the links of the given names.

        A name is an exact link name or a glob pattern such as 'finger*', matched case-sensitively whatever the
        platform. A literal '*', '?' or '[' in a link name is matched by enclosing it in brackets, so 'arm[[]1]' selects
        the link 'arm[1]'. A name matching no link raises as the selector resolves. A link the asset parser merges into
        its parent loses its name, so keep it with the 'links_to_keep' option of the morph to select it.
        """
        return cls(names=names)

    @classmethod
    def subtree(cls, roots: "Link | str | int") -> Self:
        """Select the given links and every link below them in the kinematic tree, such as a gripper.

        Of a subtree and a selection inside it setting one field of one geom, the finer level applies, then the later
        call (see ``gs.entities.Rigid.select``).
        """
        return cls(roots=roots)

    @classmethod
    def leaves(cls, roots: "Link | str | int") -> Self:
        """Select the links of the subtrees under the given links that have no child, such as the fingertips."""
        return cls(roots=roots, is_leaves=True)

    def _get_parts(self, entity: "gs.engine.entities.Entity") -> tuple[Sequence[Any], list[Any]]:
        _check_kinematic(entity)
        return entity.links, [(entity.idx, *link_path) for link_path in self._get_links_path(entity)]

    @staticmethod
    def _get_links_path(entity: "gs.engine.entities.rigid_entity.KinematicEntity") -> list[tuple[str, ...]]:
        # The path of a link holds the names from the root of its tree down to it, parents preceding children. The
        # parent of the base link of an entity attached to another one lies outside of the entity, which roots the path.
        links_path: list[tuple[str, ...]] = []
        for link in entity.links:
            i_p = link.parent_idx - entity.link_start
            links_path.append((*(links_path[i_p] if 0 <= i_p < len(links_path) else ()), link.name))
        return links_path

    def match(self, links_path: list[tuple[str, ...]]) -> np.ndarray:
        """Return the links this selector selects among parsed links, before an entity is built from them.

        Entity specs resolve their selections this way as an entity is added. Its links have no identity yet, so the
        result is their positions in the given list, where ``resolve`` returns the links of a built entity.

        Parameters
        ----------
        links_path : list[tuple[str, ...]]
            The names from the root of its tree down to each link, parents preceding children.

        Returns
        -------
        links_idx : np.ndarray
            The positions of the selected links in 'links_path', in their order.
        """
        # A selector converting or selecting parts of another one names the links of other entities
        if self.source is not None or self.parent is not None:
            gs.raise_exception(
                "A gs.indices.Link converting or selecting within another selector selects links of other entities."
            )
        return self._resolve_keys(links_path)

    def _resolve_keys(self, links_path: list[tuple[str, ...]]) -> np.ndarray:
        if self.names is not None:
            hint = " A link the asset parser merges into its parent keeps its name with the 'links_to_keep' option."
            return _match_names(self.names, [link_path[-1] for link_path in links_path], "link", hint=hint)
        if self.roots is None:
            return super()._resolve_keys(links_path)
        # A subtree holds every link whose path from the root of its tree passes through one of its roots
        roots_path = [links_path[i_l] for i_l in self.roots._resolve_keys(links_path)]
        is_selected = [
            any(link_path[: len(root_path)] == root_path for root_path in roots_path) for link_path in links_path
        ]
        if self.is_leaves:
            parents_path = {link_path[:-1] for link_path in links_path}
            is_selected = [
                is_kept and link_path not in parents_path for is_kept, link_path in zip(is_selected, links_path)
            ]
        return np.flatnonzero(is_selected)


class Joint(_OrdinalIndex):
    """Select joints of an entity by name or ordinal, or the joints along the kinematic paths between some links.

    It resolves among the joints of the entity in scope (see ``gs.indices.scope``), or among those of the entities of
    the selector it selects joints of (see ``select``).
    """

    names: Annotated[StrArrayType, Field(min_length=1)] | None = None
    is_between: StrictBool = False
    between_start: Annotated[Link | None, BeforeValidator(_coerce_link)] = None
    between_end: Annotated[Link | None, BeforeValidator(_coerce_link)] = None

    def _get_selections(self) -> tuple[Any, ...]:
        return (self.names, self.ordinals, self.span, True if self.is_between else None, self.members)

    @model_validator(mode="after")
    def _check_between(self) -> Self:
        if not self.is_between and (self.between_start is not None or self.between_end is not None):
            gs.raise_exception("gs.indices.Joint takes the links of a path along with the path, through 'between'.")
        for link in (self.between_start, self.between_end):
            if link is not None and (link.source is not None or link.parent is not None):
                gs.raise_exception("gs.indices.Joint.between takes links of the entity it resolves in.")
        return self

    @staticmethod
    def _get_source_types() -> "tuple[type[_Selection], ...]":
        return (Entity,)

    @staticmethod
    def _get_parent_types() -> "tuple[type[_Selection], ...]":
        return (Entity,)

    @classmethod
    def named(cls, *names: str) -> Self:
        """Select the joints of the given names.

        The names match as for ``gs.indices.Link.named``, against the names the asset gives the joints. A name matching
        no joint raises as the selector resolves.
        """
        return cls(names=names)

    @classmethod
    def between(cls, start: "Link | str | int | None", end: "Link | str | int | None") -> Self:
        """Select the joints along every kinematic path going down from a start link to an end link.

        A joint stands right before the link it moves, so a path holds the joints of the links after its start, its end
        included. A path never crosses a free joint, which starts a tree of its own. A start link that starts no path,
        or an end link that ends none, raises as the selector resolves.

        Parameters
        ----------
        start : gs.indices.Link | str | int | None
            The links the paths start from. None starts them right before the root of each tree, its joint included.
        end : gs.indices.Link | str | int | None
            The links the paths end at. None ends them at every leaf below their start.
        """
        return cls(is_between=True, between_start=start, between_end=end)

    def _get_parts(self, entity: "gs.engine.entities.Entity") -> tuple[Sequence[Any], list[Any]]:
        _check_kinematic(entity)
        return entity.joints, list(entity.joints)

    def _resolve_keys(self, joints: "list[RigidJoint]") -> np.ndarray:
        if self.names is not None:
            return _match_names(self.names, [joint.name for joint in joints], "joint")
        if not self.is_between:
            return super()._resolve_keys(joints)
        # The links along the paths, whose joints the paths hold, a tree root having no parent along a path
        links_idx_selected = set()
        for entity in dict.fromkeys(joint.entity for joint in joints):
            links = entity.links
            links_ancestors: list[set[int]] = []
            for i_l, link in enumerate(links):
                i_pl = link.parent_idx - entity.link_start if link.idx != link.root_idx else -1
                links_ancestors.append({i_pl, *links_ancestors[i_pl]} if 0 <= i_pl < i_l else set())
            links_path = Link._get_links_path(entity)
            starts = None if self.between_start is None else set(self.between_start._resolve_keys(links_path).tolist())
            ends = (
                range(len(links)) if self.between_end is None else self.between_end._resolve_keys(links_path).tolist()
            )
            for i_l_start in starts or ():
                if not any(i_l_start in links_ancestors[i_l_end] for i_l_end in ends):
                    gs.raise_exception(f"Link '{links[i_l_start].name}' starts no path down to an end link.")
            if self.between_end is not None and starts is not None:
                for i_l_end in ends:
                    if not links_ancestors[i_l_end] & starts:
                        gs.raise_exception(f"Link '{links[i_l_end].name}' ends no path down from a start link.")
            for i_l in {i_l for i_l_end in ends for i_l in (i_l_end, *links_ancestors[i_l_end])}:
                if starts is None or links_ancestors[i_l] & starts:
                    links_idx_selected.add(links[i_l].idx)
        return np.flatnonzero([joint.link.idx in links_idx_selected for joint in joints])


class Dof(_OrdinalIndex):
    """Select degrees of freedom (DOFs) of an entity by ordinal.

    It resolves among the DOFs of the entity in scope (see ``gs.indices.scope``), or among those of the joints of the
    selector it selects DOFs of (see ``select``), which a joint selector converts into the single DOF of each joint
    (see ``gs.indices.Dof``). It resolves into the indices of the DOFs in their solver.
    """

    @staticmethod
    def _get_source_types() -> "tuple[type[_Selection], ...]":
        return (Joint,)

    @staticmethod
    def _get_parent_types() -> "tuple[type[_Selection], ...]":
        return (Joint,)

    def _get_parts(self, element: Any) -> tuple[Sequence[Any], list[Any]]:
        # The DOFs of a joint, or of the entity in scope
        if isinstance(element, gs.engine.entities.Entity):
            _check_kinematic(element)
        dofs_idx = list(range(element.dof_start, element.dof_end))
        return dofs_idx, dofs_idx


class _SolverLink(_Selection):
    """The link of a raw index among the links of the solver in scope, which deprecated sensor options take."""

    idx: Annotated[StrictInt, Field(ge=0)]

    def _get_selections(self) -> tuple[Any, ...]:
        return (self.idx,)

    def resolve(self) -> "list[KinematicLink]":
        solver = _get_scope_owner(_ScopeLevel.SOLVER)
        if solver is None:
            gs.raise_exception("A raw link index designates a link of a solver, and none is in scope.")
        if self.idx >= solver.n_links:
            gs.raise_exception(f"Link index {self.idx} is out of range [0, {solver.n_links}).")
        return [solver.links[self.idx]]


class _NamedOrdinalIndex(_OrdinalIndex):
    """Select geoms by their ordinal in the asset or by name (see ``named``)."""

    names: Annotated[StrArrayType, Field(min_length=1)] | None = None

    def _get_selections(self) -> tuple[Any, ...]:
        return (self.ordinals, self.span, self.names, self.members)

    @staticmethod
    def _get_source_types() -> "tuple[type[_Selection], ...]":
        return (Link,)

    @staticmethod
    def _get_parent_types() -> "tuple[type[_Selection], ...]":
        return (Link,)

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

    def match(
        self,
        geoms_name: list[str],
        geoms_scope: np.ndarray,
        geoms_link_idx: np.ndarray | None,
        links_path: list[tuple[str, ...]] | None,
    ) -> np.ndarray:
        """Return the geoms this selector selects among parsed geoms, before an entity is built from them.

        Entity specs resolve their selections this way as an entity is added. Its geoms have no identity yet, so the
        result is their positions in the given lists.

        Parameters
        ----------
        geoms_name : list[str]
            The name the asset gives each geom, empty for an unnamed one.
        geoms_scope : np.ndarray
            The group within which an ordinal counts each geom, such as its link (see ``at``).
        geoms_link_idx : np.ndarray | None
            The link of each geom, as its position in 'links_path', None for an entity without links.
        links_path : list[tuple[str, ...]] | None
            The names from the root of its tree down to each link, None for an entity without links.

        Returns
        -------
        geoms_idx : np.ndarray
            The positions of the selected geoms in the given lists, in their order.
        """
        if self.members is not None:
            members_geoms_idx = [
                member.match(geoms_name, geoms_scope, geoms_link_idx, links_path) for member in self.members
            ]
            return self._resolve_members(members_geoms_idx)
        if self.source is not None:
            # The single geom of each link the converted selector selects
            if links_path is None:
                gs.raise_exception(f"gs.{get_public_name(type(self))} converts links, and the entity holds none.")
            geoms_idx = []
            for i_l in self.source.match(links_path):
                link_geoms_idx = np.flatnonzero(geoms_link_idx == i_l)
                if link_geoms_idx.size != 1:
                    gs.raise_exception(
                        f"Link '{links_path[i_l][-1]}' holds {link_geoms_idx.size} of the selected geoms, so it "
                        "converts into no single one."
                    )
                geoms_idx.append(link_geoms_idx[0])
            return np.array(geoms_idx, dtype=gs.np_int)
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

    def _get_selections(self) -> tuple[Any, ...]:
        return (self.ordinals, self.span, self.box, self.closest_pos, self.members)

    @model_validator(mode="after")
    def _check_vertex_selection(self) -> Self:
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

    def match(self, verts_pos: np.ndarray) -> np.ndarray:
        """Return the vertices this selector selects among those of a morph, before an entity is built from them.

        Entity specs resolve their selections this way as an entity is added. Its vertices have no identity yet, so the
        result is their positions in the given array.

        Parameters
        ----------
        verts_pos : np.ndarray
            The positions of the vertices in the frame of the morph (see ``gs.indices.Vertex``).

        Returns
        -------
        verts_idx : np.ndarray
            The positions of the selected vertices in 'verts_pos'.
        """
        if self.members is not None:
            return self._resolve_members([member.match(verts_pos) for member in self.members])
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


class Particle(_OrdinalIndex):
    """Select particles of a particle entity by ordinal, or by the rigid link nearest to them.

    A selection resolves once, as the entity is added, on the particles its morph samples, in world coordinates, the
    links standing at the neutral configuration of their entities. The distance of a particle to a link is its signed
    distance to the nearest collision geom of the link, a particle inside a geom being nearer to it than to any geom it
    lies outside of.
    """

    links: Annotated[Link | None, BeforeValidator(_coerce_links)] = None
    link: Annotated[Link | None, BeforeValidator(_coerce_links)] = None

    def _get_selections(self) -> tuple[Any, ...]:
        return (self.ordinals, self.span, self.link, self.members)

    @model_validator(mode="after")
    def _check_nearest(self) -> Self:
        if (self.links is None) != (self.link is None):
            gs.raise_exception("'Particle.nearest' takes the links to share the particles among and the link together.")
        return self

    @classmethod
    def nearest(
        cls, links: "Link | Entity | RigidLink | Sequence[RigidLink]", link: "Link | RigidLink | Sequence[RigidLink]"
    ) -> Self:
        """Select the particles nearest to some links among others, such as the piece of a skin covering one link.

        Parameters
        ----------
        links : gs.indices.Link | gs.indices.Entity | RigidLink | Sequence[RigidLink]
            The rigid links that share the particles, each particle going to the link nearest to it. An entity selector
            stands for all the links of its entities.
        link : gs.indices.Link | RigidLink | Sequence[RigidLink]
            The links of 'links' whose particles to select.
        """
        return cls(links=links, link=link)

    def match(self, particles_pos: np.ndarray) -> np.ndarray:
        """Return the particles this selector selects among those of a particle entity, as it is added.

        Entity specs resolve their selections this way. The links resolve among those of the scene in scope (see
        ``gs.indices.scope``).

        Parameters
        ----------
        particles_pos : np.ndarray
            The positions of the particles in world coordinates (see ``gs.indices.Particle``).

        Returns
        -------
        particles_idx : np.ndarray
            The positions of the selected particles in 'particles_pos'.
        """
        if self.members is not None:
            return self._resolve_members([member.match(particles_pos) for member in self.members])
        if self.links is None:
            return self._resolve_ordinals(len(particles_pos), "particle")
        links_shared, links_selected = self.links.resolve(), self.link.resolve()
        if not links_shared:
            gs.raise_exception("The links that share the particles select no link.")
        if not all(isinstance(link.entity, gs.engine.entities.RigidEntity) for link in links_shared):
            gs.raise_exception("The links that share the particles take links of rigid entities alone.")
        links_unshared = [link.name for link in links_selected if link not in links_shared]
        if links_unshared:
            gs.raise_exception(f"The links {links_unshared} are none of the links that share the particles.")
        # The distance to a link is the one to its nearest collision geom, infinite to a link holding none
        links_geoms_mesh = links_shared[0].entity.solver.get_links_neutral_geometry(links_shared)
        if not any(links_geoms_mesh):
            gs.raise_exception("The links that share the particles hold no collision geom.")
        links_dist = np.stack(
            [
                np.min([igl.signed_distance(particles_pos, verts, faces)[0] for verts, faces in geoms_mesh], axis=0)
                if geoms_mesh
                else np.full(len(particles_pos), np.inf)
                for geoms_mesh in links_geoms_mesh
            ]
        )
        is_selected = np.isin(links_dist.argmin(axis=0), [links_shared.index(link) for link in links_selected])
        return np.flatnonzero(is_selected)
