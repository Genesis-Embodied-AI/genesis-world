import xml.etree.ElementTree as ET

import pytest


@pytest.fixture(scope="session")
def free_box():
    """Build an MJCF holding one free box, whose density decides the mass as a primitive's material would.

    A model file rather than a primitive morph, because a primitive is anchored on its own center of mass and the
    solver keeps that frame, which leaves no room to move the center of mass afterwards. Loading this with
    `align=False` keeps the authored frame and allows the write.
    """

    def build(half_size, density):
        mjcf = ET.Element("mujoco", model="free_box")
        worldbody = ET.SubElement(mjcf, "worldbody")
        body = ET.SubElement(worldbody, "body", name="box")
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "geom", type="box", size=" ".join(map(str, half_size)), density=str(density))
        return ET.tostring(mjcf, encoding="unicode")

    return build


@pytest.fixture
def counting_sensor_array():
    """A raw sample per step, starting at one. Keep each test's sensor types local to that test."""
    # Genesis is imported once the environment of the test worker is set (see pytest_sessionstart)
    from genesis.engine.sensors.base_sensor import DataT, OptionsT, SimpleSensorArray
    from genesis.engine.sensors.sensor_manager import SensorManager

    registry = dict(SensorManager.SENSOR_TYPES_MAP)

    class CountingSensorArray(SimpleSensorArray[OptionsT, DataT]):
        def build(self, n_envs):
            super().build(n_envs)
            self.step_counter = 0

        def reset(self, envs_idx=None):
            super().reset(envs_idx)
            self.step_counter = 0

        def _update_raw_data(self, raw_data):
            # All components and environments receive the same input before the sensor-specific transforms.
            self.step_counter += 1
            raw_data.fill_(self.step_counter)

    yield CountingSensorArray
    SensorManager.SENSOR_TYPES_MAP.clear()
    SensorManager.SENSOR_TYPES_MAP.update(registry)
