import inspect
from typing import Any

import numpy as np
import torch

import genesis as gs
from genesis.styles import colors, formats, styless


def get_public_name(cls: type) -> str:
    """Return the path of a class under ``gs``, such as 'entities.Rigid', unique among the classes of Genesis.

    The path is the shortest alias of the class that ``gs`` exposes, so it follows the public API rather than the module
    defining the class. A class that ``gs`` does not expose keeps the path of its module, without the 'genesis' prefix
    for built-in classes and with its package prefix for external plugin classes.
    """
    class_name = cls.__qualname__
    if getattr(gs, class_name, None) is cls:
        return class_name
    module, *submodule = cls.__module__.split(".")
    if module != "genesis":
        return f"{cls.__module__}.{class_name}"
    # Greedily strip redundant submodule segments (front first, then back)
    for strip_end in (False, True):
        while submodule:
            shorter = submodule[:-1] if strip_end else submodule[1:]
            obj = gs
            try:
                for seg in shorter:
                    obj = getattr(obj, seg)
                if getattr(obj, class_name, None) is cls:
                    submodule = shorter
                    continue
            except AttributeError:
                pass
            break
    return ".".join((*submodule, class_name))


class RBC:
    """
    REPR Base Class.

    All class that inherits this class will have an artist-level __repr__ method that prints out all the properties
    (decorated by @property) of the class, ordered by length of the property name.
    """

    def __repr_name__(self):
        return f"<gs.{get_public_name(type(self))}>"

    def _repr_briefer(self):
        return self.__repr_name__()

    def _repr_brief(self):
        # Subclasses carrying brief-worthy state (entities, indexed sub-objects) override this to append their own
        # fields. The base rendering is just the class name.
        return self.__repr_name__()

    def __repr__(self) -> str:
        # Detect if running under a debugger (VSCode or PyCharm)
        for frame in inspect.stack():
            if any(module in frame.filename for module in ("debugpy", "ptvsd", "pydevd")):
                return super().__repr__()
        return self.__repr__colorized__()

    def __repr__colorized__(self) -> str:
        all_attrs = self.__dir__()
        property_attrs = []

        for attr in all_attrs:
            if isinstance(getattr(self.__class__, attr, None), property):
                property_attrs.append(attr)

        max_attr_len = max((len(attr) for attr in property_attrs), default=0)

        repr_str = ""
        # sort property attrs
        property_attrs = sorted(property_attrs, key=lambda x: (len(x.split("_")[0]), x.split("_")[0], len(x)))

        for attr in property_attrs:
            formatted_str = f"{colors.BLUE}'{attr}'{formats.RESET}"

            # content example: <gs.List>(len=0, [])
            try:
                content = brief(getattr(self, attr))
            except Exception:
                continue
            idx = content.find(">")
            # format with italic and color
            formatted_content = f"{colors.MINT}{formats.ITALIC}{content[: idx + 1]}{formats.RESET}{colors.MINT}{content[idx + 1 :]}{formats.RESET}"
            # in case it's multi-line
            if isinstance(getattr(self, attr), gs.List):
                # 4 = 2 x ' + : + space
                offset = max_attr_len + 4
            else:
                # offset by class name length
                offset = max_attr_len + idx + 7

            formatted_content = formatted_content.replace("\n", "\n" + " " * offset)

            repr_str += f"{formatted_str:>{max_attr_len + 17}}{colors.GRAY}:{formats.RESET} {formatted_content}\n"

        # length of the first line
        first_line = styless(repr_str.split("\n")[0])
        header_len = len(first_line)
        line_len = header_len - len(self.__repr_name__()) - 2
        left_line_len = line_len // 2
        right_line_len = line_len - left_line_len

        # minimum length need to match the first colon
        min_line_len = len(first_line.split(":")[0])
        left_line_len = max(left_line_len, min_line_len)
        right_line_len = max(right_line_len, min_line_len)

        repr_str = (
            f"{colors.CORN}{'─' * left_line_len} {formats.BOLD}{formats.ITALIC}{self.__repr_name__()}{formats.RESET} {colors.CORN}{'─' * right_line_len}\n"
            + repr_str
        )

        return repr_str

    def __format__(self, format_spec):
        return self.__repr_name__()


def brief(x: Any) -> str:
    """Describe a value briefly, for the repr of genesis objects."""
    if isinstance(x, RBC):
        return x._repr_brief()
    # The type renders as "<class 'module.name'>", or "<enum 'name'>" for an enumeration
    repr_name = f"<{str(x if isinstance(x, type) else type(x)).split(' ', 1)[1][1:-2]}>"
    if isinstance(x, (int, float, dict, bool, list, tuple, np.integer, np.floating)):
        return f"{repr_name}: {x}"
    if isinstance(x, str):
        return f"{repr_name}: '{x}'"
    if isinstance(x, (np.ndarray, torch.Tensor)):
        if np.prod(x.shape) <= 20:
            return f"{repr_name}: {x!r}"
        return f"{repr_name}, shape: {x.shape}"
    if x is None:
        return "None"
    return repr_name
