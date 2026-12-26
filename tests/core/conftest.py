import xml.etree.ElementTree as ET

import pytest


@pytest.fixture(scope="session")
def chain_with_tip():
    mjcf = ET.Element("mujoco")
    body = ET.SubElement(mjcf, "worldbody")
    for _ in range(3):
        body = ET.SubElement(body, "body", pos="0.3 0 0")
        ET.SubElement(body, "geom", type="box", size="0.05 0.05 0.05")
        ET.SubElement(body, "joint", type="hinge", axis="0 0 1")
    body.set("name", "tip[0]")
    return mjcf
