from typing import Any, ClassVar, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator
from pydantic.fields import FieldInfo

import genesis as gs
from genesis.repr_base import RBC, brief
from genesis.styles import colors, formats


class _BindingTarget(NamedTuple):
    options_cls: type["Options"]
    name: str | None


def Bind(options_cls: type["Options"], name: str | None = None) -> Any:
    """Declare an options field as an alias of a field of the options another field of its class holds.

    The value given to the alias goes to the field it binds as the options are created, and reading the alias returns
    the value of that field. The alias holds no value, default or documentation of its own, and serializes nowhere.

    Parameters
    ----------
    options_cls : type[Options]
        The options class holding the target field, e.g. ``ColliderOptions``.
    name : str or None, optional
        The name of the field on ``options_cls``, defaulting to the name of the alias itself. Defaults to None.
    """
    field_info = FieldInfo(default=None, exclude=True, repr=False, frozen=True, validate_default=False)
    field_info.metadata.append(_BindingTarget(options_cls, name))
    return field_info


class Options(RBC, BaseModel):
    """
    This is the base class for all `gs.options.*` classes. An `Options` object is a group of parameters for setting a
    specific component in the scene.

    Note
    ----
    This class should *not* be instantiated directly.

    Tip
    ----
    We build multiple classes based on this concept throughout Genesis, such as `gs.options.morphs`, `gs.renderers`,
    `gs.surfaces`, and `gs.textures`. Note that some of them, although inheriting from `Options`, are accessible
    directly under the `gs` namespace for convenience.
    """

    model_config = ConfigDict(strict=True, extra="forbid", validate_default=True)

    # Each field declared with 'Bind', with the field holding the options it binds into and the field it binds there
    _bindings: ClassVar[dict[str, tuple[str, str]]] = {}

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        bindings = {}
        for name, field_info in cls.model_fields.items():
            for target in field_info.metadata:
                if isinstance(target, _BindingTarget):
                    target_name = name if target.name is None else target.name
                    assert target_name in target.options_cls.model_fields, (
                        f"'{target.options_cls.__name__}' has no field '{target_name}'."
                    )
                    (holder_name,) = (
                        holder_name
                        for holder_name, holder_info in cls.model_fields.items()
                        if holder_info.annotation is target.options_cls
                    )
                    bindings[name] = (holder_name, target_name)
        cls._bindings = bindings

    def __init__(self, /, *members: "Options", **data: Any) -> None:
        # An options object given positionally goes to the one field holding its class
        for member in members:
            holders_name = [
                name
                for name, info in type(self).model_fields.items()
                if isinstance(info.annotation, type) and isinstance(member, info.annotation)
            ]
            if not holders_name:
                gs.raise_exception(f"{RBC.__repr_name__(self)} holds no '{type(member).__name__}'.")
            (holder_name,) = holders_name
            if holder_name in data:
                gs.raise_exception(f"'{type(member).__name__}' is given twice.")
            data[holder_name] = member
        # format pydantic error message to be more informative yet concise
        try:
            super().__init__(**data)
        except ValidationError as e:
            self._validation_error(e)

    @model_validator(mode="before")
    @classmethod
    def _bind_aliases(cls, data: Any) -> Any:
        # The value of each alias goes to the options holding the field it binds, which are rebuilt with it
        if not cls._bindings or not isinstance(data, dict):
            return data
        data = dict(data)
        holders_values: dict[str, dict[str, Any]] = {}
        for name, (holder_name, target_name) in cls._bindings.items():
            if name in data:
                holders_values.setdefault(holder_name, {})[target_name] = data.pop(name)
        for holder_name, values in holders_values.items():
            # The holder takes options or the dict of their fields, any other value being left for validation to refuse
            holder = data.get(holder_name, {})
            holder_cls = cls.model_fields[holder_name].annotation
            if isinstance(holder, Options):
                holder_cls = type(holder)
                holder = {name: value for name, value in dict(holder).items() if name in holder.model_fields_set}
            if isinstance(holder, dict):
                names_both = sorted(holder.keys() & values.keys())
                if names_both:
                    gs.raise_exception(
                        f"Options {names_both} are given both by keyword and through '{holder_cls.__name__}'."
                    )
                data[holder_name] = holder_cls(**holder, **values)
        return data

    def model_copy(self, *, update: dict[str, Any] | None = None, deep: bool = False) -> Self:
        # Route updates naming a bound alias into the holder options so alias and holder never diverge
        if update and self._bindings:
            update = dict(update)
            holders_updates: dict[str, dict[str, Any]] = {}
            for name, (holder_name, target_name) in self._bindings.items():
                if name in update:
                    holders_updates.setdefault(holder_name, {})[target_name] = update.pop(name)
            for holder_name, values in holders_updates.items():
                holder = update.get(holder_name, self.__dict__[holder_name])
                update[holder_name] = holder.model_copy(update=values, deep=deep)
        return super().model_copy(update=update, deep=deep)

    def model_post_init(self, context: Any) -> None:
        # An alias holds no value: reading it returns the field it binds (see '__getattr__')
        for name in self._bindings:
            self.__dict__.pop(name, None)
        super().model_post_init(context)

    def __getattr__(self, name: str) -> Any:
        binding = type(self)._bindings.get(name)
        if binding is None:
            return super().__getattr__(name)
        holder_name, target_name = binding
        return getattr(self.__dict__[holder_name], target_name)

    def __setattr__(self, name: str, value) -> None:
        try:
            super().__setattr__(name, value)
        except ValidationError as e:
            self._validation_error(e)

    def _validation_error(self, exception: ValidationError) -> None:
        traces = [f"Validation error for {RBC.__repr_name__(self)}:"]

        # Aggregate invalid type errors
        err_invalid_infos = {}
        # Track the required length of fixed-size sequences reported as too short. Pydantic emits one 'missing'
        # error per absent element (e.g. loc ['pos', 2] for a 2-tuple given a 3-tuple field), so the maximum
        # missing index plus one yields the expected length.
        err_too_short_lengths = {}
        for err in exception.errors():
            err_type, (attr, *index), msg, value = err["type"], err["loc"], err["msg"], err.get("input")
            if msg.startswith("Input should be a valid "):
                info = err_invalid_infos.setdefault(attr, {"type": {}})
                info["type"].setdefault(tuple(index), []).append(msg[24:])
            elif attr in err_invalid_infos and err_type == "too_short":
                err_invalid_infos[attr]["value"] = value
            elif err_type == "missing" and index:
                err_too_short_lengths[attr] = max(err_too_short_lengths.get(attr, 0), index[0] + 1)

        # Format all errors without early stopping
        filtered_attrs = set()
        for err in exception.errors():
            err_type, (attr, *index), msg, value = err["type"], err["loc"], err["msg"], err.get("input")
            attr_indexed = f"{attr}{index}" if index else attr

            if attr in filtered_attrs:
                continue
            if err_type == "extra_forbidden":
                trace = f"Unrecognized attribute '{attr}'."
            elif err_type in ("frozen_field", "frozen_instance"):
                trace = f"Attribute '{attr}' is frozen."
            elif err_type == "missing" and attr in err_too_short_lengths:
                filtered_attrs.add(attr)
                trace = (
                    f"Invalid attribute '{attr}': should be a sequence of length "
                    f"{err_too_short_lengths[attr]}. Got {repr(value)}."
                )
            elif err_type == "missing":
                trace = f"Missing attribute '{attr}'."
            elif attr in err_invalid_infos:
                filtered_attrs.add(attr)
                info = err_invalid_infos[attr]
                value = info.get("value", value)
                if len(info["type"]) == 1:
                    ((indices, (candidate_type_msg,)),) = info["type"].items()
                    if indices:
                        attr = f"{attr}{list(indices)}"
                    trace = f"Invalid attribute '{attr}': should be a valid {candidate_type_msg}. Got {repr(value)}."
                else:
                    indices, candidate_types = zip(*info["type"].items())
                    (*candidate_types, last_candidate_type) = set(e for types in candidate_types for e in types)
                    attr = f"{attr}{{{'|'.join(map(str, map(list, indices)))}}}"
                    if candidate_types:
                        candidate_type_msg = f"{', '.join(candidate_types)}, or {last_candidate_type}"
                    else:
                        candidate_type_msg = last_candidate_type
                    trace = f"Invalid attribute '{attr}': should be valid {candidate_type_msg}s. Got {repr(value)}."
            else:
                trace = f"Invalid attribute '{attr_indexed}': {msg[0].lower()}{msg[1:]}. Got {repr(value)}."
            traces.append(trace)

        # Gather all error messages as once
        if len(traces) > 2:
            trace_msg = "\n".join(f"* {msg}" for msg in traces)
        else:
            trace_msg = " ".join(traces)

        gs.raise_exception_from(trace_msg, None)

    def model_copy_from(self, other: BaseModel, override: bool = False) -> Self:
        # 'dict(self)' keeps a nested option object intact, where 'model_dump' recurses it into a plain dict. The
        # construction below performs no validation, so it would keep such a dict as a dict.
        self_fields = set(self.__class__.model_fields)
        other_dump = {k: v for k, v in dict(other).items() if k in self_fields}
        self_dump = dict(self)
        # Do not include default None
        for field, value in tuple(self_dump.items()):
            if value is None and field not in self.model_fields_set:
                del self_dump[field]
        merged = {**self_dump, **other_dump} if override else {**other_dump, **self_dump}
        # Constructing the copy would mark every merged field as set, including the ones filled in from 'other',
        # while 'model_fields_set' tells a value the user gave from a default. 'model_construct' takes that set
        # explicitly and still runs 'model_post_init'. It performs no validation, which the merged values have no need
        # of: they were validated, and the defaults among them resolved, as 'self' and 'other' were built.
        return self.__class__.model_construct(_fields_set=set(self.model_fields_set), **merged)

    def __repr__colorized__(self) -> str:
        repr_items = tuple(self.__repr_args__())
        max_attr_len = max((len(attr) for attr, _value in repr_items if attr is not None), default=0)

        repr_str = f"{colors.CORN}{'─' * (max_attr_len + 3)} {formats.BOLD}{formats.ITALIC}{self.__repr_name__()}{formats.RESET} {colors.CORN}{'─' * (max_attr_len + 3)}\n"

        for attr, value in repr_items:
            # A field left at its default is grayed out, so that it reads apart from a value given equal to it
            name_color, value_color = (
                (colors.BLUE, colors.MINT) if attr in self.model_fields_set else (colors.GRAY,) * 2
            )
            formatted_str = f"{name_color}'{attr}'{formats.RESET}"

            content = brief(value)
            idx = content.find(">")
            formatted_content = (
                f"{value_color}{formats.ITALIC}{content[: idx + 1]}{formats.RESET}"
                f"{value_color}{content[idx + 1 :]}{formats.RESET}"
            )
            # in case it's multi-line
            formatted_content = formatted_content.replace("\n", "\n" + " " * (max_attr_len + 4))

            repr_str += f"{formatted_str:>{max_attr_len + 17}}{colors.GRAY}:{formats.RESET} {formatted_content}\n"

        return repr_str
