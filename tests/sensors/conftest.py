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
def sensor_types_registry():
    """Restore the registry of sensor types after a test defining sensor types of its own, so they stay its own."""
    # Genesis is imported once the environment of the test worker is set (see pytest_sessionstart)
    from genesis.engine.sensors.sensor_manager import SensorManager

    registry = dict(SensorManager.SENSOR_TYPES_MAP)
    yield
    SensorManager.SENSOR_TYPES_MAP.clear()
    SensorManager.SENSOR_TYPES_MAP.update(registry)


@pytest.fixture
def opengl_device():
    """Name of the device that renders offscreen, which is the CPU for a software renderer."""
    # Genesis is imported once the environment of the test worker is set (see pytest_sessionstart)
    from OpenGL.GL import GL_RENDERER, glGetString

    from genesis.vis.rasterizer import OffscreenRenderer

    renderer = OffscreenRenderer()
    renderer.make_current()
    name = glGetString(GL_RENDERER).decode()
    renderer.make_uncurrent()
    renderer.delete()
    return name
