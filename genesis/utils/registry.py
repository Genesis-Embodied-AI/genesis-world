"""Registries of classes, each one recorded for the class configuring it, such as the sensor of a class of options."""

import importlib
import pkgutil
import sys
import traceback
import types
from typing import Any, ForwardRef, TypeVar, get_args, get_origin

import genesis as gs
from genesis.options.options import Options


def get_stated_args(cls: type, base_cls: type) -> tuple[object, ...]:
    """Return the generic arguments a class states itself for a generic base class, empty if it states none.

    Parameters
    ----------
    cls : type
        The class whose bases are searched.
    base_cls : type
        The generic class the arguments are stated for, directly or through a generic subclass.
    """
    # '__orig_bases__' is inherited, so reading it from a class stating no argument returns those of its base
    for base in types.get_original_bases(cls):
        origin = get_origin(base)
        if origin is not None and issubclass(origin, base_cls):
            return get_args(base)
    return ()


class Registry[KeyT, ValueT](dict[type[KeyT], type[ValueT]]):
    """The classes of one kind, each recorded for the class configuring it.

    A class is recorded as Python creates it, from the generic argument it states for the base class of its kind (see
    'record'). It is found through the class hierarchy of the key (see 'lookup'), so that a subclass of an options class
    goes where its base goes.
    """

    def __setitem__(self, key: type[KeyT], cls: type[ValueT]) -> None:
        """Record a class for a key, raising if another class is recorded for it.

        A class declared again under the same qualified name replaces the previous one, as when its module is reloaded.
        """
        registered_cls = self.get(key)
        if registered_cls is not None:
            names = [f"{value_cls.__module__}.{value_cls.__qualname__}" for value_cls in (cls, registered_cls)]
            if names[0] != names[1]:
                gs.raise_exception(f"'{names[0]}' and '{names[1]}' are both registered for {key.__name__}.")
        super().__setitem__(key, cls)

    def record(self, cls: type[ValueT], base_cls: type) -> None:
        """Record a class for the first generic argument it states for the base class of its kind.

        A class stating no argument is not recorded, its base staying registered, and neither is one stating a type
        variable, which is a generic base of others.
        """
        args = get_stated_args(cls, base_cls)
        if args and not isinstance(args[0], TypeVar):
            self[args[0]] = cls

    def lookup(self, key: KeyT | type[KeyT]) -> type[ValueT] | None:
        """Return the class recorded for the nearest class in the hierarchy of a key, None if there is none.

        The key is a class or an instance of it, such as the options a user passes.

        An options class may name the class it configures as its generic argument, such as
        ``class MySensorOptions(SensorOptions["MySensor"])``. If that class is not recorded yet, the modules sitting
        next to the one declaring the options are imported to find it, and it raises if none of them records it.
        """
        for key_cls in (key if isinstance(key, type) else type(key)).__mro__:
            if key_cls not in self and issubclass(key_cls, Options):
                self._discover(key_cls)
            if key_cls in self:
                return self[key_cls]
        return None

    def create(self, options: KeyT, *args: Any, **kwargs: Any) -> ValueT:
        """Create an instance of the class recorded for some options, raising if there is none.

        The constructor of the class takes the options as its argument named 'options', and the other arguments as they
        are given here.
        """
        cls = self.lookup(options)
        if cls is None:
            gs.raise_exception(f"No class is registered for {type(options).__name__}. Import the module declaring it.")
        return cls(*args, options=options, **kwargs)

    def _discover(self, options_cls: type[Options]) -> None:
        # An options class naming nothing is left to its bases: importing the modules next to it would run code the
        # user never asked for, such as the scripts sitting in the same folder.
        name = None
        for base in options_cls.__bases__:
            if issubclass(base, Options):
                args = base.__pydantic_generic_metadata__["args"]
                if args and isinstance(args[0], (str, ForwardRef)):
                    name = args[0] if isinstance(args[0], str) else args[0].__forward_arg__
        if name is None:
            return

        # A module lacking an optional dependency is skipped, and reported if no other one records the class. Any other
        # import error is logged and skipped as well, so that a broken extension never stops Genesis.
        skipped_errors = []
        options_module = sys.modules.get(options_cls.__module__)
        package = (
            sys.modules.get(options_module.__package__)
            if options_module is not None and options_module.__package__
            else None
        )
        package_path = package.__dict__.get("__path__") if package is not None else None
        if package_path is not None:
            for _, module_name, _ in pkgutil.iter_modules(package_path, f"{package.__name__}."):
                if module_name not in sys.modules:
                    try:
                        importlib.import_module(module_name)
                    except ModuleNotFoundError as e:
                        skipped_errors.append(f"{module_name}: {e}")
                    except Exception:
                        gs.logger.warning(f"Failed to import module '{module_name}':\n{traceback.format_exc()}")
                if options_cls in self:
                    return
        gs.raise_exception(
            f"No class '{name}' is registered for {options_cls.__name__}. Ensure that the module declaring it is in the "
            "same package as the options, or import it beforehand."
            + "".join(f"\nSkipped for a missing dependency: {error}" for error in skipped_errors)
        )
