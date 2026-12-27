import xml.etree.ElementTree as ET

import pytest


@pytest.fixture
def boundary_variants():
    # The supports share a local pose. Only the third variant places a plane at the origin.
    models = []
    for height, shape in ((-0.075, "plane"), (0.145, "box"), (0.025, "plane"), (0.05, "plane")):
        mjcf = ET.Element("mujoco")
        world = ET.SubElement(mjcf, "worldbody")
        base = ET.SubElement(world, "body", name="base", pos=f"0 0 {height}")
        support = ET.SubElement(base, "body", name="support", pos="0 0 -0.025")
        size = "0.1 0.1 0.01" if shape == "plane" else "0.03 0.03 0.03"
        ET.SubElement(support, "geom", type=shape, size=size)
        models.append(ET.tostring(mjcf, encoding="unicode"))
    return models
