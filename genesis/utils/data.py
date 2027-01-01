"""Declarative solver data: the structs kernels take as arguments, their sizes, and the records of their arrays."""

import contextlib
import dataclasses
import functools
import math
import operator
import sys
import types
import typing
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextvars import ContextVar
from enum import IntEnum, StrEnum
from typing import Annotated, Any, ClassVar, NamedTuple, dataclass_transform

import numpy as np
import torch

import pydantic
from pydantic import TypeAdapter

import quadrants as qd
from quadrants.lang.util import to_numpy_type

import genesis as gs
from genesis.typing import StrictBool, StrictInt, ValidFloat
from genesis.utils.cache import OwnedCache
from genesis.utils.misc import data_to_array, get_own_annotations


def eoa(tensor):
    """Return the axes of a loop over a data index then the environment that follow the memory order of tensor.

    On CPU, the axes are (1, 0), visiting the environments in the outer loop, when the environment, the last index of
    tensor, is outermost in its memory, so that each thread runs over the contiguous memory of its own environments.
    They are None otherwise, the order of the indices. Evaluated in `qd.static` on a kernel argument, whose memory order
    the kernel cache key holds.
    """
    # FIXME: quadrants#934 - a kernel reads the axis permutation of an ndarray argument through the private _qd_layout
    # alone, its public layout() being the storage order of the elements.
    # FIXME: quadrants#1082 - a struct-for over a field ignores serialize on GPU, so loops over a whole tensor run over
    # its shape along these axes instead of a struct-for over the tensor itself, which would follow its memory order.
    layout = tensor.layout if isinstance(tensor, qd.Field) else tensor._qd_layout
    return (1, 0) if gs.backend == gs.cpu and layout is not None and layout[0] == len(layout) - 1 else None


# FIXME: quadrants#1081 - qd.ndarray takes no memory layout, so the ndarrays are allocated through the qd.tensor wrapper
# like the fields, which stores them at the permuted shape.
def V(*args, **kwargs):
    return qd.tensor(*args, backend=qd.Backend.NDARRAY if gs.use_ndarray else qd.Backend.FIELD, **kwargs)


# FIXME: quadrants#1222 - Quadrants keys @qd.data_oriented template arguments on weakref rather than value equality, so
# rebuilding a scene drops the in-process kernel cache unless Config instances are shared via OwnedCache.
_CONFIGS_CACHE = OwnedCache()


class _ConfigMeta(type):
    def __call__(cls, *args, **kwargs):
        instance = super().__call__(*args, **kwargs)
        owner = _ACTIVE_NAMESPACE.get()
        if owner is None:
            return instance
        while owner.parent is not None:
            owner = owner.parent
        return _CONFIGS_CACHE.own(owner, instance, instance)


@qd.data_oriented
@dataclass_transform(eq_default=True, kw_only_default=True, frozen_default=True)
class Config(metaclass=_ConfigMeta):
    """
    Base of the static configs, the compile-time switches kernels take as `qd.template()`.

    A subclass declares its fields as annotations of type bool, int, IntEnum, StrEnum or another static config, an
    optional default as their value. Kernels key their compiled instances on the configs they take, by equality, so a
    rebuilt scene with the same values reuses its kernels. A config is immutable, since a write would change the key
    under which its kernels are stored and leave them unreachable.
    """

    def __init_subclass__(cls, **kwargs):
        """Generate the keyword-only constructor, equality and hash of the config from its annotations.

        A frozen dataclass would generate them, but Quadrants expands a dataclass passed as a template into its fields.
        """
        super().__init_subclass__(**kwargs)
        name = cls.__name__
        annotations = get_own_annotations(cls)
        validators = {}
        for key, annotation in annotations.items():
            annotation = _resolve_type(annotation, cls)
            if annotation is bool:
                validators[key] = TypeAdapter(StrictBool)
            elif annotation is int:
                validators[key] = TypeAdapter(StrictInt)
            elif isinstance(annotation, type) and issubclass(annotation, (IntEnum, StrEnum)):
                validators[key] = TypeAdapter(annotation)
            elif isinstance(annotation, type) and issubclass(annotation, Config):
                validators[key] = TypeAdapter(annotation, config=pydantic.ConfigDict(arbitrary_types_allowed=True))
            else:
                raise TypeError(f"{name}.{key}: a static config holds bool, int, IntEnum, StrEnum or static configs.")
        defaults = {key: cls.__dict__[key] for key in annotations if key in cls.__dict__}

        def __init__(self, **kwargs):
            unexpected = kwargs.keys() - validators.keys()
            missing = validators.keys() - kwargs.keys() - defaults.keys()
            if unexpected or missing:
                raise TypeError(f"{name}() got unexpected {sorted(unexpected)} and misses {sorted(missing)}.")
            for key, validator in validators.items():
                # Native types alone, since the configs key the compiled kernels by value
                object.__setattr__(self, key, validator.validate_python(kwargs.get(key, defaults.get(key))))

        def __setattr__(self, key, value):
            raise AttributeError(f"{name} is immutable.")

        def __eq__(self, other):
            # Compare declared fields alone: Quadrants caches private metadata (e.g. _qd_nd_paths) in __dict__
            return type(other) is type(self) and all(vars(other)[key] == vars(self)[key] for key in validators)

        def __hash__(self):
            return hash((type(self), *[vars(self)[key] for key in validators]))

        def __copy__(self):
            return self

        def __deepcopy__(self, memo):
            return self

        def __reduce__(self):
            return (functools.partial(type(self), **{key: vars(self)[key] for key in validators}), ())

        if annotations:
            for method in (__init__, __setattr__, __eq__, __hash__, __copy__, __deepcopy__, __reduce__):
                setattr(cls, method.__name__, method)


# FIXME: quadrants#1040 - a tuple argument hides the ndarrays of its items, so store each item in a named
# attribute until tuple ndarray collection works. Attribute names include the class name so fastcache
# distinguishes distinct types at the same slot.
class HandlerGroup:
    """Base for `@qd.data_oriented` groups of polymorphic handlers passed as a single Quadrants template."""

    def __init__(self, *items) -> None:
        for item in items:
            if item is not None:
                self.add(item)

    def add(self, item) -> int:
        """Register a handler at build time (before first kernel launch) and return its slot index."""
        idx = len(self.items)
        setattr(self, f"slot_{idx}_{type(item).__name__}", item)
        return idx

    @property
    def items(self) -> tuple:
        return tuple(v for k, v in self.__dict__.items() if k.startswith("slot_"))

    @property
    def is_active(self) -> bool:
        return len(self.items) > 0


class _SizeArithmetic:
    __slots__ = ()

    def __add__(self, other):
        return SizeExpr(operator.add, "+", self, other)

    def __radd__(self, other):
        return SizeExpr(operator.add, "+", other, self)

    def __sub__(self, other):
        return SizeExpr(operator.sub, "-", self, other)

    def __rsub__(self, other):
        return SizeExpr(operator.sub, "-", other, self)

    def __mul__(self, other):
        return SizeExpr(operator.mul, "*", self, other)

    def __rmul__(self, other):
        return SizeExpr(operator.mul, "*", other, self)

    def __floordiv__(self, other):
        return SizeExpr(operator.floordiv, "//", self, other)

    def __rfloordiv__(self, other):
        return SizeExpr(operator.floordiv, "//", other, self)


class Size(_SizeArithmetic):
    """
    A named size of solver data, given under its name in the `sizes` of the constructor of a struct (see Data).

    It is padded to one, or `()` to drop the dimension it stands for. Sizes combine with each other and with integers
    through `+`, `-`, `*` and `//`, into the size of a dimension.
    """

    __slots__ = ("_name",)

    def __init__(self, name: str):
        self._name = name

    def size(self, sizes: Mapping[str, Any]) -> int:
        """Return the size, padded to one."""
        size = sizes.get(self._name)
        if size is None or isinstance(size, tuple):
            raise TypeError(f"The size '{self._name}' is missing.")
        return max(int(size), 1)

    def __str__(self):
        return self._name

    def __repr__(self):
        return f"Size({self._name!r})"


class SizeExpr(_SizeArithmetic):
    """An arithmetic of sizes and integers, the size of a dimension computed from them (see Size)."""

    __slots__ = ("_function", "_symbol", "_operands")

    def __init__(self, function, symbol: str, *operands):
        self._function, self._symbol, self._operands = function, symbol, operands

    def size(self, sizes: Mapping[str, Any]) -> int:
        """Return the size of the dimension, padded to one."""
        values = [
            operand.size(sizes) if isinstance(operand, _SizeArithmetic) else operand for operand in self._operands
        ]
        return max(self._function(*values), 1)

    def __str__(self):
        return f"({self._operands[0]} {self._symbol} {self._operands[1]})"

    def __repr__(self):
        return f"SizeExpr{self}"


# The environments, the last axis of every per-environment array in canonical order
ENVS = Size("envs")
# The workers of a detection scratch: one per environment, or one per thread of a pass draining a queue of pairs. They
# stand for the environments in the memory order of the arrays (see 'env_first' in Data).
WORKERS = Size("workers")


class FieldRef:
    """
    A reference to a field of a struct, through the class attribute of the same name (see Data).

    A reference to a member reaches its fields as attributes in turn, `ConstraintState.island.rows_idx`, and selects
    every array of the member in the property tables of the constructor.
    """

    __slots__ = ("_owner", "_path", "_root")

    def __init__(self, owner: type, path: tuple[str, ...], root: "type | None" = None):
        # The struct holding the last field of the path, and the one the path starts from
        self._owner, self._path, self._root = owner, path, owner if root is None else root

    def __getattr__(self, name):
        member_cls = {data_field.name: data_field for data_field in _data_fields(self._owner)}[self._path[-1]].type
        if (
            not (isinstance(member_cls, type) and issubclass(member_cls, Data))
            or name not in member_cls.__dataclass_fields__
        ):
            raise AttributeError(f"'{'.'.join(self._path)}' has no field '{name}'.")
        return FieldRef(member_cls, (*self._path, name), self._root)

    def __repr__(self):
        return f"FieldRef({'.'.join(self._path)})"


# Metadata key under which 'field' stores its spec
_SPEC = "spec"


class _FieldSpec(NamedTuple):
    dtype: Any = None
    shape: tuple | None = None
    kind: "DataKind | None" = None
    labels: tuple[str, ...] = ()
    has_grad: bool = False
    is_ndarray: bool = False
    opt_in: bool = False
    oversize_hint: str = ""
    change: IntEnum | None = None
    invalidated_by: tuple[IntEnum, ...] | None = None


def field(
    dtype: Any = None,
    *,
    shape: "tuple[Size | int, ...] | None" = None,
    kind: "DataKind | None" = None,
    labels: str | tuple[str, ...] = (),
    grad: bool = False,
    ndarray: bool = False,
    opt_in: bool = False,
    oversize_hint: str = "",
    change: IntEnum | None = None,
    invalidated_by: tuple[IntEnum, ...] | None = None,
):
    """
    Declare a field of a struct (see Data).

    `kind`, `shape`, `change` and `invalidated_by` replace the defaults of the struct, for every array of a member.

    Parameters
    ----------
    dtype : Any, optional
        The element type of an array: `float`, `int` or `bool` in the precision of the simulation, a Quadrants type, a
        function returning one, or such a type paired with an element shape, `(float, 3)` for a vector and
        `(float, (3, 3))` for a matrix, whose dimensions may be sizes. None for a member struct. Defaults to None.
    shape : tuple[Size | int, ...] | None, optional
        The sizes of the dimensions of the array (see Size). A field of shape () and kind CONSTANT or INFO is a constant
        the constructor fills from its values, a vector constant from any sequence of its length. Defaults to None.
    kind : DataKind | None, optional
        The kind of the array. Defaults to None.
    labels : str | tuple[str, ...], optional
        The labels selecting the array, or every array of a member, in the property tables of the constructor.
        Defaults to ().
    grad : bool, optional
        Whether the array has gradients when the constructor requires them. Defaults to False.
    ndarray : bool, optional
        Whether the array is an ndarray on every backend. Defaults to False.
    opt_in : bool, optional
        Whether the array or member is unused until another component opts it in (see 'opt_in'). Defaults to False.
    oversize_hint : str, optional
        The end of the message raised when the array is too large for a backend to address, such as the options
        shrinking it. Defaults to "".
    change : IntEnum | None, optional
        The category of change a write of the array records, such as `StateChange.GEOMETRY` (see
        'genesis.engine.state_change'). None records none for a STATE array, and a change of the model for an INFO
        array, whose field states `StateChange.GEOMETRY` where it places or shapes the surface. Defaults to None.
    invalidated_by : tuple[IntEnum, ...] | None, optional
        The categories of change whose writes end the freshness of the array, such as `(StateChange.GEOMETRY,
        StateChange.MODEL)` for contact points, a copy of it returning None once it is not fresh (see
        'ChangeLog.is_fresh'). None for every category. Defaults to None.
    """
    labels = labels if isinstance(labels, tuple) else (labels,)
    spec = _FieldSpec(dtype, shape, kind, labels, grad, ndarray, opt_in, oversize_hint, change, invalidated_by)
    return dataclasses.field(metadata={_SPEC: spec})


def opt_in(target: "FieldRef | type[Data]", *, cond: "Callable[[], bool] | None" = None, **sizes: Any) -> None:
    """Opt in a field declared `opt_in` (see 'field'), or a whole struct, for those built in the entered namespace.

    The target is a field by reference from the struct holding it, `opt_in(GJKScratch.contact_0, workers=n_threads)`,
    with the sizes of its arrays, which add to those its struct is built with, or a struct class, which its builder
    checks with 'is_opted_in'. `cond` defers the decision to the moment the struct is built, the opt-in holding if it
    returns true then, so that a component asks before it knows. It holds in the children of the namespace too, and must
    come before the first instance of the struct is built in that namespace.
    """
    root_cls, path = (target._root, target._path) if isinstance(target, FieldRef) else (target, ())
    entered_namespace = _ACTIVE_NAMESPACE.get()
    if entered_namespace is None:
        raise TypeError(f"opt_in({target!r}) needs an entered namespace (see 'namespace').")
    if entered_namespace._structs.get(root_cls):
        raise TypeError(
            f"opt_in({target!r}) comes too late: a {root_cls.__name__} is already built in {entered_namespace!r}."
        )
    entered_namespace._opt_ins.setdefault((root_cls, path), []).append((cond, sizes))


def is_opted_in(target: "FieldRef | type[Data]") -> bool:
    """Return whether a field or a struct is opted in for those built in the entered namespace (see 'opt_in')."""
    root_cls, path = (target._root, target._path) if isinstance(target, FieldRef) else (target, ())
    return path in _opt_in_sizes(root_cls)


def _opt_in_sizes(cls: type) -> dict[tuple[str, ...], dict[str, Any]]:
    """Return the sizes of the fields of a struct opted in within the entered namespace or its ancestors, by path."""
    opted_in = {}
    opting_namespace = _ACTIVE_NAMESPACE.get()
    while opting_namespace is not None:
        for (root_cls, path), requests in opting_namespace._opt_ins.items():
            if root_cls is not cls or path in opted_in:
                continue
            for cond, sizes in requests:
                if cond is None or cond():
                    if opted_in.setdefault(path, sizes) != sizes:
                        raise TypeError(f"{cls.__name__}.{'.'.join(path)} is opted in with different sizes.")
        opting_namespace = opting_namespace.parent
    return opted_in


# The namespace structs register in and read their opt-ins from, set while one is entered (see Namespace)
_ACTIVE_NAMESPACE: ContextVar["Namespace | None"] = ContextVar("data_namespace", default=None)


class Namespace:
    """
    A named namespace of the structs built within it and of the opt-ins they read (see Data and 'namespace').

    Namespaces form a tree, each child named under its parent and kept, so that an opt-in made once holds for every
    struct built later in it or in its children. The structs built within a namespace register in it, so that an opt-in
    coming after them raises.
    """

    def __init__(self, name: str, parent: "Namespace | None" = None):
        self.name, self.parent = name, parent
        self._structs: dict[type, weakref.WeakSet] = {}
        self._children: dict[str, Namespace] = {}
        # The requests opting in fields or structs, by the struct they start from and their path (see 'opt_in')
        self._opt_ins: dict[tuple[type, tuple[str, ...]], list[tuple[Callable[[], bool] | None, dict[str, Any]]]] = {}

    def __repr__(self):
        return self.name if self.parent is None else f"{self.parent!r}.{self.name}"


@contextlib.contextmanager
def namespace(name: "str | Namespace", *, root: bool = False):
    """Enter a namespace for the structs built within the block (see Namespace).

    The namespace is the child of the given name of the namespace entered, created the first time it is asked for, with
    `root` a new namespace, whatever namespace is entered, or a namespace given itself, kept by its owner to enter it
    again. The namespace entered is local to the thread.
    """
    parent = _ACTIVE_NAMESPACE.get()
    if isinstance(name, Namespace):
        entered_namespace = name
    elif root:
        entered_namespace = Namespace(name)
    elif parent is None:
        raise TypeError(f"namespace({name!r}) opens a child of the entered namespace, but none is entered.")
    else:
        if name not in parent._children:
            parent._children[name] = Namespace(name, parent)
        entered_namespace = parent._children[name]
    token = _ACTIVE_NAMESPACE.set(entered_namespace)
    try:
        yield
    finally:
        _ACTIVE_NAMESPACE.reset(token)


class _Node(NamedTuple):
    """A field of a struct tree: an array, or a member struct when 'member' is set."""

    path: tuple[str, ...]
    member: "type[Data] | None"
    spec: _FieldSpec
    kind: "DataKind"
    shape: tuple
    labels: tuple[str, ...]

    @property
    def is_constant(self) -> bool:
        return self.member is None and self.shape == () and self.kind in (DataKind.CONSTANT, DataKind.INFO)


# FIXME: quadrants#XXXX - the all-Field launch shortcut ignores nested structs, so a kernel taking an aggregate in
# performance mode pays one Python call per leaf it reads at every launch whose context cannot be cached.
class Data:
    """
    Base of the structs of solver data, which kernels take as arguments.

    A subclass declares its arrays as fields annotated `qd.Tensor` (see 'field'), its members as fields annotated with
    another struct. The class keywords `kind`, `shape` and `invalidated_by` set the defaults of its fields.

    The constructor allocates every array of the tree. `sizes` maps each size (see Size) to its value and `values` each
    constant to its value, either one also keyed by a field (see FieldRef) for the arrays of that field alone.
    `requires_grad` gives gradients to the arrays declared with `grad`. The property tables `env_first`, `layout` and
    `unused` map a selection of arrays (a label, a field reference, a tuple of them, or None for all) to whether the
    environment dimension comes first in memory (by default on CPU alone), the order the dimensions are stored in, and
    whether the array is left absent (None) because no kernel reads it.
    """

    kind: ClassVar["DataKind | None"] = None
    invalidated_by: ClassVar[tuple[IntEnum, ...] | None] = None
    """The categories of change whose writes end the freshness of the arrays of the struct by default (see 'field')."""
    _shape: ClassVar[tuple | None] = None
    # The pydantic model validating the values of the struct, by the paths of its unused constants
    _values_models: ClassVar[dict[frozenset, type]] = {}
    # The names of the sizes of the struct tree, listed once (see '_size_names')
    _tree_size_names: ClassVar[frozenset[str] | None] = None

    def __init_subclass__(
        cls,
        kind: "DataKind | None" = None,
        shape: tuple | None = None,
        invalidated_by: tuple[IntEnum, ...] | None = None,
        **kwargs,
    ):
        super().__init_subclass__(**kwargs)
        if kind is not None:
            cls.kind = kind
        if invalidated_by is not None:
            cls.invalidated_by = invalidated_by
        if shape is not None:
            cls._shape = shape
        cls._values_models = {}
        cls._tree_size_names = None
        dataclasses.dataclass(init=False, eq=True, frozen=True)(cls)
        for data_field in dataclasses.fields(cls):
            # An instance shadows them with its arrays and members
            setattr(cls, data_field.name, FieldRef(cls, (data_field.name,)))

    def __init__(
        self,
        *,
        sizes: Mapping[str, Any] | None = None,
        values: Mapping[str, Any] | None = None,
        env_first: Mapping[Any, bool] | bool | None = None,
        layout: "Mapping[Any, tuple[int, ...] | None] | tuple[int, ...] | None" = None,
        unused: Mapping[Any, bool] | bool | None = None,
        requires_grad: bool = False,
        _binds: "Mapping[FieldRef, qd.Tensor] | None" = None,
    ):
        cls = type(self)
        name = cls.__name__
        # The fields opted in within the entered namespace or its ancestors (see 'opt_in'), the struct itself aside
        opted_in = {path: path_sizes for path, path_sizes in _opt_in_sizes(cls).items() if path}
        # The fields of the tree in declaration order, a member before its own fields, walking the holders with the
        # fields each has left
        nodes = []
        pending = [((), (), None, cls.kind, () if cls._shape is None else cls._shape, iter(_data_fields(cls)))]
        while pending:
            path, labels, kind, default_kind, shape, data_fields = pending[-1]
            data_field = next(data_fields, None)
            if data_field is None:
                pending.pop()
                continue
            spec = data_field.metadata.get(_SPEC, _FieldSpec())
            node_path, node_labels = (*path, data_field.name), labels + spec.labels
            node_kind = spec.kind if spec.kind is not None else kind
            member = data_field.type
            if not (isinstance(member, type) and issubclass(member, Data)):
                node_shape = spec.shape if spec.shape is not None else shape
                leaf_kind = default_kind if node_kind is None else node_kind
                nodes.append(_Node(node_path, None, spec, leaf_kind, node_shape, node_labels))
                continue
            # A member takes the shape of its field, else the default of its class, else that of its holder. Its arrays
            # take the kind of its field (or of a field holding it), else the default of its class, else that of its
            # holder.
            node_shape = next(iter([s for s in (spec.shape, member._shape) if s is not None]), shape)
            member_default_kind = member.kind if member.kind is not None else default_kind
            nodes.append(_Node(node_path, member, spec, node_kind, node_shape, node_labels))
            pending.append(
                (node_path, node_labels, node_kind, member_default_kind, node_shape, iter(_data_fields(member)))
            )
        paths = {node.path for node in nodes}
        leaves = [node for node in nodes if node.member is None]

        # No kernel may access a bound array under both names: Quadrants assumes distinct kernel arguments never alias
        binds = {key._path: array for key, array in (_binds or {}).items()}
        if paths_unknown := sorted(binds.keys() - {leaf.path for leaf in leaves}):
            names_unknown = [".".join(path) for path in paths_unknown]
            raise TypeError(f"{name}() '_binds' names {names_unknown}, which no array of it is.")
        sizes = _by_path(name, "sizes", sizes or {}, paths)
        if paths_unknown := sorted(opted_in.keys() - {node.path for node in nodes if node.spec.opt_in}):
            raise TypeError(f"{name}() is opted in at {paths_unknown}, which no field declares opt_in.")
        for path, path_sizes in opted_in.items():
            sizes.setdefault(path, {}).update(path_sizes)
        for entries in sizes.values():
            if sizes_unknown := sorted(entries.keys() - _size_names(cls)):
                raise TypeError(f"{name}() 'sizes' gives {sizes_unknown}, which size no array of it.")
        properties = {leaf.path: {} for leaf in leaves}
        for table_name, table in (("env_first", env_first), ("layout", layout), ("unused", unused)):
            # The entries of the table with the path of the member they apply to, a member taking a nested table that
            # selects within it as in its own constructor, and a plain value applying to every array
            entries = []
            pending = [((), table if isinstance(table, Mapping) else {} if table is None else {None: table})]
            while pending:
                scope, level = pending.pop()
                for key, value in level.items():
                    items = key if isinstance(key, tuple) else (key,)
                    for item in items:
                        if isinstance(item, FieldRef):
                            if (*scope, *item._path) not in paths:
                                raise TypeError(f"{name}() '{table_name}' selects {item}, which is no field of it.")
                        elif item is not None and not any(
                            [item in leaf.labels for leaf in leaves if leaf.path[: len(scope)] == scope]
                        ):
                            raise TypeError(
                                f"{name}() '{table_name}' selects the label {item}, which no array carries."
                            )
                    if isinstance(value, Mapping):
                        key_path = (*scope, *key._path) if isinstance(key, FieldRef) else (*scope, key)
                        if key_path not in paths:
                            raise TypeError(f"{name}() '{table_name}' names {key}, which is no field of it.")
                        pending.append((key_path, value))
                    else:
                        entries.append((scope, items, value))
            # The depth of the key setting the property of each array, the deepest field reference winning, None
            # selecting the struct or member it applies to, and a tie or a label selecting it twice raising
            selected_depths = {}
            for scope, items, value in entries:
                for leaf in leaves:
                    depth = _selection_depth(scope, items, leaf)
                    if depth is None:
                        continue
                    depth_prev = selected_depths.get(leaf.path)
                    if depth_prev is not None:
                        if depth == depth_prev or min(depth, depth_prev) < 0:
                            raise TypeError(f"{name}() '{table_name}' selects {'.'.join(leaf.path)} twice.")
                        if depth < depth_prev:
                            continue
                    if table_name == "layout" and "env_first" in properties[leaf.path]:
                        raise TypeError(f"{name}() sets both 'env_first' and 'layout' of {'.'.join(leaf.path)}.")
                    selected_depths[leaf.path] = depth
                    properties[leaf.path][table_name] = value

        # An opt-in field nobody opted in is unused
        for node in nodes:
            if node.spec.opt_in and node.path not in opted_in:
                for leaf in leaves:
                    if leaf.path[: len(node.path)] == node.path:
                        properties[leaf.path]["unused"] = True

        constants = [leaf for leaf in leaves if leaf.is_constant]
        unused_paths = frozenset([leaf.path for leaf in constants if properties[leaf.path].get("unused")])
        values_model = cls._values_models.get(unused_paths)
        if values_model is None:
            # The pydantic model validating the constants, nested like the struct, the unused ones optional. The fields
            # of the model of each struct holding constants, by path.
            structs_fields = {(): {}}
            for leaf in constants:
                for depth in range(1, len(leaf.path)):
                    structs_fields.setdefault(leaf.path[:depth], {})
                base = leaf.spec.dtype[0] if isinstance(leaf.spec.dtype, tuple) else leaf.spec.dtype
                if base is bool or base == qd.u1:
                    value_type = StrictBool
                elif base is int or (not isinstance(base, type) and base in qd.types.primitive_types.integer_types):
                    value_type = StrictInt
                else:
                    value_type = ValidFloat
                # A vector constant takes any sequence of its length
                if isinstance(leaf.spec.dtype, tuple):
                    value_type = Annotated[tuple[(value_type,) * leaf.spec.dtype[1]], pydantic.Field(strict=False)]
                field_type = (value_type | None, None) if leaf.path in unused_paths else (value_type, ...)
                structs_fields[leaf.path[:-1]][leaf.path[-1]] = field_type
            # The members before their holders, so that each model nests the models of its members
            for path in sorted(structs_fields, key=len, reverse=True):
                values_model = pydantic.create_model(
                    ".".join((name, *path)) + "Values",
                    __config__=pydantic.ConfigDict(extra="forbid"),
                    **structs_fields[path],
                )
                if path:
                    is_required = any([info.is_required() for info in values_model.model_fields.values()])
                    structs_fields[path[:-1]][path[-1]] = (
                        (values_model, ...) if is_required else (values_model, values_model())
                    )
            cls._values_models[unused_paths] = values_model
        values_nested = {}
        for path, path_values in _by_path(name, "values", values or {}, paths).items():
            level = values_nested
            for path_name in path:
                level = level.setdefault(path_name, {})
            level.update(path_values)
        values = values_model.model_validate(values_nested).model_dump()

        # The members first, then the arrays in declaration order, under the struct holding each
        structs = {(): self}
        for node in nodes:
            if node.member is not None:
                structs[node.path] = object.__new__(node.member)
        metal_bytes_left = 0
        for node in nodes:
            holder = structs[node.path[:-1]]
            if node.path in binds:
                value = binds[node.path]
            elif node.member is not None:
                value = structs[node.path]
            else:
                # The sizes given to the fields holding the array, or to the array itself, override those of the struct
                node_sizes = {}
                for depth in range(len(node.path) + 1):
                    node_sizes.update(sizes.get(node.path[:depth], {}))
                value, metal_bytes_left = _allocate(
                    name, node, properties[node.path], node_sizes, values, requires_grad, metal_bytes_left
                )
            object.__setattr__(holder, node.path[-1], value)

        # Quadrants assumes the arrays of a kernel argument distinct, so the structs and arrays bound may share none
        held, pending = set(), [((), self)]
        while pending:
            path, struct = pending.pop()
            for data_field in dataclasses.fields(struct):
                value = getattr(struct, data_field.name)
                if value is None:
                    continue
                if id(value) in held:
                    raise TypeError(f"{name}() holds {'.'.join((*path, data_field.name))} twice.")
                held.add(id(value))
                if isinstance(value, Data):
                    pending.append(((*path, data_field.name), value))

        entered_namespace = _ACTIVE_NAMESPACE.get()
        if entered_namespace is not None:
            entered_namespace._structs.setdefault(cls, weakref.WeakSet()).add(self)


def _resolve_type(annotation: Any, owner: type) -> Any:
    """Return what an annotation of a class names, a string or a forward reference evaluated where the class lives.

    A string comes from a quoted annotation or from `from __future__ import annotations`, and resolves in the namespace
    of the module of the class alone. A forward reference comes from Python 3.14, which records a name not defined yet
    as one, and resolves within the scope defining the class, functions included.
    """
    try:
        if isinstance(annotation, str):
            return eval(annotation, vars(sys.modules[owner.__module__]))
        if isinstance(annotation, typing.ForwardRef):
            return annotation.evaluate()
    except NameError as err:
        raise TypeError(f"{owner.__qualname__}: the annotation {annotation!r} names nothing defined.") from err
    return annotation


def _data_fields(cls: type) -> tuple[dataclasses.Field, ...]:
    """Return the fields of a struct, the annotations naming a struct defined later resolved in place (see Data)."""
    data_fields = dataclasses.fields(cls)
    for data_field in data_fields:
        data_field.type = _resolve_type(data_field.type, cls)
    return data_fields


def _size_names(cls: type) -> frozenset[str]:
    """Return the names of the sizes of a struct tree."""
    if cls._tree_size_names is None:
        size_names, dims, holders = set(), [], [cls]
        while holders:
            holder = holders.pop()
            dims += holder._shape or ()
            for data_field in _data_fields(holder):
                if isinstance(data_field.type, type) and issubclass(data_field.type, Data):
                    holders.append(data_field.type)
                spec = data_field.metadata.get(_SPEC, _FieldSpec())
                element_shape = spec.dtype[1] if isinstance(spec.dtype, tuple) else ()
                dims += spec.shape or ()
                dims += element_shape if isinstance(element_shape, tuple) else (element_shape,)
        while dims:
            dim = dims.pop()
            if isinstance(dim, Size):
                size_names.add(str(dim))
            elif isinstance(dim, SizeExpr):
                dims += dim._operands
        cls._tree_size_names = frozenset(size_names)
    return cls._tree_size_names


def _by_path(struct_name, arg_name, table, paths):
    """Return the entries of a nested table of a struct constructor by the path of the field they belong to.

    A key is the name of an entry, the name of a member whose nested table follows, or a reference to a field (see
    FieldRef) from the member the table applies to, whose value is its own entry or its nested table.
    """
    entries = {}
    pending = [((), table)]
    while pending:
        path, level = pending.pop()
        for key, item in level.items():
            key_path = (*path, *key._path) if isinstance(key, FieldRef) else (*path, str(key))
            if isinstance(key, FieldRef) and key_path not in paths:
                raise TypeError(f"{struct_name}() '{arg_name}' names {key}, which is no field of it.")
            if isinstance(item, Mapping):
                pending.append((key_path, item))
                continue
            path_entries = entries.setdefault(key_path[:-1], {})
            if key_path[-1] in path_entries:
                raise TypeError(f"{struct_name}() '{arg_name}' gives {'.'.join(key_path)} twice.")
            path_entries[key_path[-1]] = item
    return entries


def _selection_depth(scope, items, leaf) -> int | None:
    """Return the depth of the field the items of a key of a property table select an array by (see Data).

    The key applies to the member at the path 'scope'. None is that member, and a label is of depth -1. It is None when
    the key leaves the array out.
    """
    if leaf.path[: len(scope)] != scope:
        return None
    depths = []
    for item in items:
        if item is None:
            depths.append(len(scope))
        elif isinstance(item, FieldRef):
            if leaf.path[len(scope) : len(scope) + len(item._path)] == item._path:
                depths.append(len(scope) + len(item._path))
        elif item in leaf.labels:
            depths.append(-1)
    return max(depths, default=None)


def _allocate(struct_name, leaf, properties, sizes, values, requires_grad, metal_bytes_left):
    if properties.get("unused"):
        return None, metal_bytes_left
    # The element type, its base resolved to the precision of the simulation and its element shape to the sizes
    dtype, element_shape = leaf.spec.dtype if isinstance(leaf.spec.dtype, tuple) else (leaf.spec.dtype, ())
    if isinstance(dtype, types.FunctionType):
        dtype = dtype()
    dtype = base_dtype = {float: gs.qd_float, int: gs.qd_int, bool: gs.qd_bool}.get(dtype, dtype)
    element_dims = element_shape if isinstance(element_shape, tuple) else (element_shape,)
    element_dims = [dim.size(sizes) if isinstance(dim, _SizeArithmetic) else dim for dim in element_dims]
    if len(element_dims) == 1:
        dtype = qd.types.vector(*element_dims, dtype)
    elif len(element_dims) == 2:
        dtype = qd.types.matrix(*element_dims, dtype)
    dims, axes = [], []
    for dim in leaf.shape:
        # A size given as () drops its dimension
        if isinstance(dim, Size) and isinstance(sizes.get(str(dim)), tuple):
            continue
        try:
            dims.append(dim.size(sizes) if isinstance(dim, _SizeArithmetic) else dim)
        except TypeError as err:
            raise TypeError(f"{struct_name}.{'.'.join(leaf.path)}: {err}") from None
        axes.append(dim)

    METAL_BYTE_LIMIT = 2**31
    # A tensor holds at most 2^31 - 1 elements, and at most 2 GiB on Metal
    # FIXME: quadrants#963 - Metal silently mis-addresses the tensors above 2 GiB instead of raising.
    n_elements = math.prod([*dims, *[dim for dim in element_dims if isinstance(dim, int)]])
    if gs.backend == gs.metal:
        n_bytes = n_elements * np.dtype(to_numpy_type(base_dtype)).itemsize
        is_addressable = n_bytes <= METAL_BYTE_LIMIT
    else:
        is_addressable = n_elements <= np.iinfo(np.int32).max
    if not is_addressable:
        gs.raise_exception(
            f"{struct_name}.{'.'.join(leaf.path)} shape {tuple(dims)} is too large. {leaf.spec.oversize_hint}".rstrip()
        )
    needs_grad = leaf.spec.has_grad and requires_grad
    if gs.backend == gs.metal and not (gs.use_ndarray or leaf.spec.is_ndarray):
        # FIXME: quadrants#1295 - Splitting Metal field groups costs an extra sync per group at build time.
        # Reserve half the buffer for alignment padding. A field and its gradient need no padding between them.
        payload = n_bytes * (2 if needs_grad else 1)
        if payload > metal_bytes_left:
            qd.sync()
            metal_bytes_left = METAL_BYTE_LIMIT
        metal_bytes_left -= payload
    if leaf.is_constant:
        value = values
        for name in leaf.path:
            value = value[name]
        if isinstance(value, tuple):
            value = qd.Vector(value, dt=dtype.dtype)
        return V(dtype=dtype, shape=(), fill=value), metal_bytes_left

    layout, env_first = properties.get("layout"), properties.get("env_first")
    i_env = next((i for i, dim in enumerate(axes) if dim is ENVS or dim is WORKERS), None)
    # A CPU thread runs a contiguous range of environments, which the environment-first order keeps apart in memory
    if env_first is None and layout is None and i_env is not None and gs.backend == gs.cpu:
        env_first = True
    if env_first is not None:
        if i_env is None:
            raise TypeError(f"'env_first' selects {'.'.join(leaf.path)}, which spans no environment dimension.")
        order = [i for i in range(len(axes)) if i != i_env]
        order = [i_env, *order] if env_first else [*order, i_env]
        layout = tuple(order) if order != list(range(len(axes))) else None
    if leaf.spec.is_ndarray:
        return qd.tensor(dtype, shape=tuple(dims), backend=qd.Backend.NDARRAY), metal_bytes_left
    return V(dtype=dtype, shape=tuple(dims), layout=layout, needs_grad=needs_grad), metal_bytes_left


class DataKind(IntEnum):
    """Checkpoints and trajectories select the arrays and scalars yielded by 'data' by their kind.

    The values a step reads before writing them must be available on entry or recomputed before use. A fresh
    start and a resumed step differ in how they obtain warm starts.
    """

    CONSTANT = 0
    """Computed once from the scene description at build time."""

    INFO = 1
    """A model parameter that can change after build."""

    STATE = 2
    """Initial conditions and inputs of a step. A change of geometry or dynamics leaves these values valid."""

    DERIVED = 3
    """Recomputed from the model and state before use if omitted from a recording, up to rounding error."""

    SCRATCH = 4
    """Written before it is read within a step."""

    WARM_START = 5
    """Values carried over from a previous step, invalidated by changes in geometry, dynamics or both. A fresh start
    obtains them from their registered refresh. Resuming a saved step restores them exactly.
    """


CHECKPOINT_KINDS = frozenset((DataKind.INFO, DataKind.STATE, DataKind.WARM_START, DataKind.DERIVED))


class ArrayItem(NamedTuple):
    """An array of a solver or of the simulator, under the dotted name of the slot and fields reaching it.

    It is a quadrants array, or a torch tensor such as the sensor buffers, filled in place by 'fill_data' on restore.
    """

    name: str
    kind: DataKind
    array: qd.Tensor | qd.Field | qd.Ndarray | torch.Tensor
    change: IntEnum | None = None
    """The category of change a write of the array records (see 'field')."""
    invalidated_by: tuple[IntEnum, ...] | None = None
    """The categories of change whose writes end the freshness of the array (see 'field')."""
    envs_axis: int | None = None
    """The index of the array selecting its environment, as its field declares it, None if no index does."""


class ScalarItem(NamedTuple):
    """A Python native scalar of a solver, such as a flag, under the name of its attribute (see 'iter_data').

    It is the attribute 'attr' of 'owner', a property with a setter included, which a restore sets back, or the value a
    function of 'owner' computes, read-only, which its owner restores itself.
    """

    name: str
    kind: DataKind
    owner: object
    attr: str | Callable[[Any], bool | int | float]

    @property
    def value(self) -> bool | int | float:
        """The current value of the scalar."""
        return getattr(self.owner, self.attr) if isinstance(self.attr, str) else self.attr(self.owner)


# What a solver yields among its data, which a checkpoint or a trajectory reads and writes back (see 'iter_data')
DataItem = ArrayItem | ScalarItem


class ConfigItem(NamedTuple):
    """A static config of plain Python natives that keys the compiled kernels of a solver, under its name.

    A checkpoint and a trajectory record it as provenance alone, and never write it back.
    """

    name: str
    config: object


def iter_data(
    owner: object, attr: str, kind: DataKind | None = None, *, envs_axis: int | None = None
) -> Iterator[DataItem | ConfigItem]:
    """Yield the data of an attribute, one item per array if it is a struct, named by the fields reaching it.

    The attribute is 'attr' of 'owner', and an item of a struct is named by 'attr' and the fields reaching it, joined
    with dots. Structs are dataclasses and named tuples, nested to any depth, whose arrays take the kind of their field
    (see 'field') else the default of their struct or of an enclosing struct. A quadrants array carrying gradients
    yields them as one more item named 'grad'. A Python native scalar of an object outside any struct, such as a flag,
    yields an item of the given kind, which a restore sets back. A static config yields a ConfigItem. `envs_axis` gives
    the environment axis of a bare array outside any struct. Anything else raises.
    """
    # The attributes left to walk, depth first in declaration order, each with the field-override and class-default
    # kind, its name, the category of its field, the invalidation categories it inherits, and its shape.
    pending = [(owner, attr, kind, None, attr, None, None, None)]
    while pending:
        owner, attr, kind, default_kind, name, change, invalidated_by, shape = pending.pop()
        value = getattr(owner, attr)
        is_owner_struct = dataclasses.is_dataclass(owner) or isinstance(owner, tuple)
        if value is None and is_owner_struct:
            continue
        if isinstance(value, Config):
            yield ConfigItem(name, value)
        elif isinstance(value, (qd.Tensor, qd.Field, qd.Ndarray, torch.Tensor)):
            item_kind = default_kind if kind is None else kind
            if item_kind is None:
                gs.raise_exception(f"'{attr}' holds an array that no struct or annotation gives a kind.")
            # A placeholder holds none of the dimensions of its field, and a size given as () drops its own (see 'Data')
            item_envs_axis = envs_axis
            if shape is not None:
                item_envs_axis = (
                    next((i for i, dim in enumerate(shape) if dim is ENVS), None)
                    if len(shape) == len(value.shape)
                    else None
                )
            yield ArrayItem(name, item_kind, value, change, invalidated_by, item_envs_axis)
            if not isinstance(value, torch.Tensor) and value.has_grad():
                yield ArrayItem(f"{name}.grad", item_kind, value.grad, envs_axis=item_envs_axis)
        elif dataclasses.is_dataclass(value) or isinstance(value, tuple):
            if isinstance(value, Data):
                if type(value).kind is not None:
                    default_kind = type(value).kind
                if shape is None:
                    shape = type(value)._shape
            if dataclasses.is_dataclass(value):
                members = [(field.name, field.metadata.get(_SPEC, _FieldSpec())) for field in dataclasses.fields(value)]
            else:
                members = [(member, _FieldSpec()) for member in value._fields]
            for member, member_spec in reversed(members):
                member_value = getattr(value, member)
                is_member_array = isinstance(member_value, (qd.Tensor, qd.Field, qd.Ndarray, torch.Tensor))
                member_kind = kind if member_spec.kind is None else member_spec.kind
                member_change = change if member_spec.change is None else member_spec.change
                member_invalidated_by = (
                    invalidated_by if member_spec.invalidated_by is None else member_spec.invalidated_by
                )
                if member_invalidated_by is None and is_member_array and isinstance(value, Data):
                    member_invalidated_by = type(value).invalidated_by
                # A member takes the shape of its field, else the default of its class, else that of its holder
                member_shape = member_spec.shape
                if member_shape is None and isinstance(member_value, Data):
                    member_shape = type(member_value)._shape
                if member_shape is None:
                    member_shape = shape
                pending.append(
                    (
                        value,
                        member,
                        member_kind,
                        default_kind,
                        f"{name}.{member}",
                        member_change,
                        member_invalidated_by,
                        member_shape,
                    )
                )
        elif isinstance(value, (bool, int, float)) and not is_owner_struct:
            if kind is None:
                gs.raise_exception(f"'{attr}' holds a {type(value).__name__} that no annotation gives a kind.")
            yield ScalarItem(name, kind, owner, attr)
        else:
            gs.raise_exception(f"'{attr}' holds a {type(value).__name__} where an array, a struct or a scalar stands.")


def iter_state_arrays(struct) -> Iterator[tuple[tuple[str, ...], qd.Tensor | qd.Field | qd.Ndarray]]:
    """Yield the quadrants arrays of a struct a step may write, those of no kind INFO or CONSTANT, with their paths.

    A path is the fields reaching the array from the struct. Kinds resolve as in 'iter_data'.
    """
    # The structs being walked, each with its path, the field-override and class-default kinds its arrays inherit, and
    # its fields left in declaration order
    default_kind = type(struct).kind if isinstance(struct, Data) else None
    pending = [(struct, (), None, default_kind, iter(dataclasses.fields(struct)))]
    while pending:
        holder, path, kind, default_kind, fields_left = pending[-1]
        field = next(fields_left, None)
        if field is None:
            pending.pop()
            continue
        value = getattr(holder, field.name)
        field_kind = field.metadata.get(_SPEC, _FieldSpec()).kind
        field_kind = kind if field_kind is None else field_kind
        if isinstance(value, (qd.Tensor, qd.Field, qd.Ndarray)):
            item_kind = default_kind if field_kind is None else field_kind
            if item_kind not in (DataKind.INFO, DataKind.CONSTANT):
                yield (*path, field.name), value
        elif dataclasses.is_dataclass(value):
            member_default_kind = (
                type(value).kind if isinstance(value, Data) and type(value).kind is not None else default_kind
            )
            pending.append(
                (value, (*path, field.name), field_kind, member_default_kind, iter(dataclasses.fields(value)))
            )


def check_data(items: Iterable[DataItem], values: Mapping[str, np.ndarray | torch.Tensor]) -> list[DataItem]:
    """Return the items 'fill_data' writes, rejecting a record made for another scene.

    A value read from a record has the shape of its item, and is floating exactly when its item is. Its dtype may differ
    otherwise, as it is cast when written: a one-byte boolean fills an int32 flag. Any other mismatch raises, and so
    does a name on one side only, since the record comes from another build or version.
    """
    items = tuple(items)
    unshared = sorted({item.name for item in items} ^ set(values))
    if unshared:
        gs.raise_exception(f"The record and this scene do not share {unshared}: another build or version wrote it.")
    writes = []
    for item in items:
        value = values[item.name]
        if isinstance(item, ArrayItem) and isinstance(item.array, torch.Tensor):
            shape, dtype = tuple(item.array.shape), item.array.dtype
            is_item_real = dtype.is_floating_point
        elif isinstance(item, ArrayItem):
            array = item.array
            if isinstance(array, (qd.VectorTensor, qd.MatrixTensor)):
                element_shape = array.element_shape
            elif isinstance(array, qd.MatrixField):
                element_shape = (array.n, array.m)[: array.ndim]
            else:
                element_shape = ()
            shape, dtype = (*array.shape, *element_shape), array.dtype
            is_item_real = dtype in qd.types.primitive_types.real_types
        else:
            scalar = item.value
            shape, dtype = (), type(scalar).__name__
            is_item_real = isinstance(scalar, float)
        if tuple(value.shape) != shape:
            gs.raise_exception(f"'{item.name}' is shaped {shape} here and {value.shape} in the record: another build.")
        if isinstance(value, torch.Tensor):
            is_real = value.dtype.is_floating_point
        else:
            is_real = np.issubdtype(value.dtype, np.floating)
        if is_real != is_item_real:
            gs.raise_exception(f"'{item.name}' holds {dtype} values here where {value.dtype} ones were recorded.")
        writes.append(item)
    return writes


def copy_data(items: Iterable[DataItem], *, to_torch: bool) -> dict[str, np.ndarray | torch.Tensor]:
    """Copy the value of every item under its name, for 'fill_data' to write back.

    An array is copied where it lives as a torch tensor with `to_torch`, else to a numpy array. A scalar is copied to a
    0-d numpy array.
    """
    values = {}
    for item in items:
        if isinstance(item, ScalarItem):
            values[item.name] = np.array(item.value)
        else:
            values[item.name] = data_to_array(item.array, to_torch=to_torch, copy=True)
    return values


def fill_data(items: Iterable[DataItem], values: Mapping[str, np.ndarray | torch.Tensor]) -> None:
    """Write back into each item the value recorded under its name, once every value passed 'check_data', so that a
    record made for another scene leaves the scene as it was.

    An array is filled in place, through its zero-copy view where one exists, so that a device-resident record stays on
    the device. On Metal these writes stay on the torch stream, so the caller must call 'torch.mps.synchronize' once
    before the next kernel. A scalar is set back as the Python native the host code reading it expects.
    """
    for item in check_data(items, values):
        value = values[item.name]
        if isinstance(item, ScalarItem):
            assert isinstance(item.attr, str), f"'{item.name}' is read-only: its owner restores it."
            # 'check_data' admits a boolean record for an integer, so the value takes the native type of the attribute
            setattr(item.owner, item.attr, type(item.value)(value.item()))
            continue
        view = None
        if isinstance(item.array, torch.Tensor):
            view = item.array
        elif gs.use_zerocopy.is_supported:
            try:
                view = data_to_array(item.array, to_torch=True, copy=False)
            except ValueError:
                # A member of an AOS struct field has no zero-copy view (see 'qd_zero_grad' in genesis/utils/misc.py)
                pass
        if view is not None:
            # A value is cast to the dtype of its array as it reaches the device, which may support no other precision
            view.copy_(torch.as_tensor(value, dtype=view.dtype, device=view.device))
        elif isinstance(value, torch.Tensor):
            item.array.from_torch(value)
        else:
            item.array.from_numpy(value)
