import sys

from .camera import *
from .options import *
from .options import Raycaster as Lidar
from .raycaster import *
from .tactile import *

from .options import SensorOptions


class _SensorTypesNamespace:
    """Lazy mapping from sensor-options classes to opaque integer tags. Use the tag returned by
    `gs.sensors.types.<Name>` as the key into `scene.read_sensors()` / `entity.read_sensors()`."""

    def __init__(self):
        self._ids: dict[type[SensorOptions], int] = {}
        self._by_name: dict[str, int] = {}

    def get_id(self, options_cls: type[SensorOptions]) -> int:
        cached = self._ids.get(options_cls)
        if cached is not None:
            return cached
        tid = len(self._ids)
        self._ids[options_cls] = tid
        self._by_name[options_cls.__name__] = tid
        return tid

    def __getattr__(self, name: str) -> int:
        if name.startswith("_"):
            raise AttributeError(name)
        obj = vars(sys.modules[__name__]).get(name)
        if isinstance(obj, type) and issubclass(obj, SensorOptions):
            return self.get_id(obj)
        cached = self._by_name.get(name)
        if cached is not None:
            return cached
        raise AttributeError(name)


types = _SensorTypesNamespace()
