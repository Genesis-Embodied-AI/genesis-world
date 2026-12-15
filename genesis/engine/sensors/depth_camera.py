import torch

from genesis.options.sensors import DepthCamera as DepthCameraOptions
from genesis.typing import IndexType

from .base_sensor import SimpleSensor
from .raycaster import RaycasterSensor, RaycasterSensorArray


class DepthCameraSensor(RaycasterSensor, SimpleSensor[DepthCameraOptions, RaycasterSensorArray]):
    """Handle of a depth camera sensor, reshaping raycast distances into a depth image."""

    def read_image(self, envs_idx: IndexType | None = None) -> torch.Tensor:
        """
        Read the depth image from the sensor.

        This method uses the hit distances from the underlying RaycasterSensor.read() method and reshapes into image.

        Returns
        -------
        torch.Tensor
            The depth image with shape ([B,] [history,] height, width).
        """
        distances = self.read(envs_idx).distances
        height, width = self._options.pattern.height, self._options.pattern.width
        return distances.reshape((*distances.shape[:-2], height, width))
