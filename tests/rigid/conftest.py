import os
import xml.etree.ElementTree as ET

import pytest
from PIL import Image

from ..conftest import lazy_imports

# Imported on first use (see pytest_sessionstart in tests/conftest.py)
with lazy_imports():
    import numpy as np
    import trimesh

    import genesis.utils.geom as gu
    from genesis.utils.assets import get_asset_path


def _build_plane_contact_model(model_name, condim, friction, plane_size):
    """Generate the shared skeleton of the plane-contact MJCF models: one contact default applying to every geom and
    a plane floor, with the free bodies appended by _add_free_body."""
    mjcf = ET.Element("mujoco", model=model_name)
    ET.SubElement(mjcf, "option", timestep="0.01")
    default = ET.SubElement(mjcf, "default")
    ET.SubElement(default, "geom", contype="1", conaffinity="1", condim=condim, friction=friction)
    worldbody = ET.SubElement(mjcf, "worldbody")
    ET.SubElement(worldbody, "geom", type="plane", name="floor", pos="0. 0. 0.", size=plane_size)
    return mjcf


def _add_free_body(mjcf, name, geom_type, geom_size, pos, rgba=None):
    """Append a free-floating body with a single geom to a plane-contact MJCF model."""
    body = ET.SubElement(mjcf.find("worldbody"), "body", name=name, pos=pos)
    geom_kwargs = {} if rgba is None else {"rgba": rgba}
    ET.SubElement(body, "geom", type=geom_type, size=geom_size, pos="0. 0. 0.", **geom_kwargs)
    ET.SubElement(body, "joint", name=f"{name}_root", type="free")


def _build_fixed_base_dual_arm(shoulder_damping, right_arm_parent):
    """Generate a URDF of a torso the world carries and two one-link arms hanging from it by damped shoulders.

    The arms are mounted close enough that they overlap once they hang at rest, so that they touch when they fall under
    gravity.

    'right_arm_parent' names the link the right shoulder hangs from. Both shoulders sit at the same offset from the
    frame of their parent, so hanging the right arm from the left one changes the kinematic tree alone.
    """
    robot = ET.Element("robot", name="dual_arm")
    torso = ET.SubElement(robot, "link", name="torso")
    inertial = ET.SubElement(torso, "inertial")
    ET.SubElement(inertial, "mass", value="5.0")
    ET.SubElement(inertial, "inertia", ixx="0.1", iyy="0.1", izz="0.1", ixy="0", ixz="0", iyz="0")
    for tag in ("visual", "collision"):
        ET.SubElement(ET.SubElement(ET.SubElement(torso, tag), "geometry"), "box", size="0.1 0.3 0.1")
    for side, sign in (("left", 1.0), ("right", -1.0)):
        link = ET.SubElement(robot, "link", name=f"{side}_arm")
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", xyz=f"{sign * 0.15} 0 0")
        ET.SubElement(inertial, "mass", value="1.0")
        ET.SubElement(inertial, "inertia", ixx="0.001", iyy="0.01", izz="0.01", ixy="0", ixz="0", iyz="0")
        for tag in ("visual", "collision"):
            geom_prop = ET.SubElement(link, tag)
            ET.SubElement(geom_prop, "origin", xyz=f"{sign * 0.15} 0 0")
            ET.SubElement(ET.SubElement(geom_prop, "geometry"), "box", size="0.3 0.12 0.12")
        joint = ET.SubElement(robot, "joint", name=f"{side}_shoulder", type="revolute")
        ET.SubElement(joint, "parent", link="torso" if side == "left" else right_arm_parent)
        ET.SubElement(joint, "child", link=f"{side}_arm")
        ET.SubElement(joint, "origin", xyz=f"{sign * 0.05} 0 0")
        ET.SubElement(joint, "axis", xyz="0 1 0")
        ET.SubElement(joint, "limit", lower="-3.14", upper="3.14", effort="100", velocity="10")
        ET.SubElement(joint, "dynamics", damping=str(shoulder_damping))
    return ET.tostring(robot, encoding="unicode")


@pytest.fixture(scope="session")
def fixed_base_dual_arm():
    return _build_fixed_base_dual_arm(shoulder_damping=0.5, right_arm_parent="torso")


@pytest.fixture(scope="session")
def fixed_base_dual_arm_high_damping():
    return _build_fixed_base_dual_arm(shoulder_damping=1.0, right_arm_parent="torso")


@pytest.fixture(scope="session")
def fixed_base_dual_arm_chained():
    return _build_fixed_base_dual_arm(shoulder_damping=0.5, right_arm_parent="left_arm")


@pytest.fixture(scope="session")
def box_plan():
    """Generate an MJCF model for a box on a plane."""
    mjcf = _build_plane_contact_model("box_plan", condim="3", friction="1. 0.5 0.5", plane_size="40. 40. 40.")
    _add_free_body(mjcf, name="box", geom_type="box", geom_size="0.2 0.2 0.2", pos="0. 0. 0.3")
    return mjcf


@pytest.fixture(scope="session")
def free_boxes_and_slider():
    """Generate an MJCF model for two free boxes a thousandfold apart in mass resting on a plane, each with an off-
    center inertial frame, and a box sliding on the world along one axis with a rotor armature.
    """
    mjcf = _build_plane_contact_model(
        "free_boxes_and_slider", condim="3", friction="1. 0.5 0.5", plane_size="40. 40. 40."
    )
    worldbody = mjcf.find("worldbody")
    # A yaw of its own per box spreads the corner contacts along x, which is what pairs them with MuJoCo's
    for name, pos, euler, mass, inertia in (
        ("box_left", "-0.5 0. 0.1999", "0. 0. 20.", "64.", "1.7 1.7 1.7"),
        ("box_right", "0.5 0. 0.1999", "0. 0. -35.", "0.064", "0.0017 0.0017 0.0017"),
    ):
        body = ET.SubElement(worldbody, "body", name=name, pos=pos, euler=euler)
        ET.SubElement(body, "geom", type="box", size="0.2 0.2 0.2", pos="0. 0. 0.")
        ET.SubElement(body, "inertial", pos="0.01 -0.02 0.03", mass=mass, diaginertia=inertia)
        ET.SubElement(body, "joint", name=f"{name}_root", type="free")
    body = ET.SubElement(worldbody, "body", name="box_slider", pos="0. 1. 1.")
    ET.SubElement(body, "geom", type="box", size="0.2 0.2 0.2", pos="0. 0. 0.")
    ET.SubElement(body, "joint", name="box_slider_root", type="slide", axis="1 0 0", armature="0.1")
    return mjcf


@pytest.fixture(scope="session")
def sphere_plane_roll():
    """Generate an MJCF model for a sphere rolling on a plane, with torsional and rolling friction (condim=6)."""
    mjcf = _build_plane_contact_model(
        "sphere_plane_roll", condim="6", friction="1. 0.005 0.002", plane_size="10. 10. 10."
    )
    _add_free_body(mjcf, name="sphere", geom_type="sphere", geom_size="0.1", pos="0. 0. 0.1")
    return mjcf


@pytest.fixture(scope="session")
def sphere_plane_spin():
    """Generate an MJCF model for a sphere spinning in place on a plane, with torsional friction (condim=4)."""
    mjcf = _build_plane_contact_model("sphere_plane_spin", condim="4", friction="1. 0.005 0.", plane_size="10. 10. 10.")
    _add_free_body(mjcf, name="sphere", geom_type="sphere", geom_size="0.1", pos="0. 0. 0.1")
    return mjcf


@pytest.fixture(scope="session")
def finite_plane():
    """Generate an MJCF model holding a plane alone, drawn 1 m wide."""
    return _build_plane_contact_model("finite_plane", condim="3", friction="1. 0.5 0.5", plane_size="0.5 0.5 0.1")


@pytest.fixture(scope="session")
def humanoid_ball_floor():
    """The humanoid model with its floor plane swapped for a large sphere. The reference engine resolves plane-capsule
    pairs with a dedicated primitive whose analytic second cap contact the perturbation-based multi-contact cannot
    place exactly, and any flat floor leaves a lying capsule's contact position degenerate along its axis; the
    sphere-capsule pair is a single-contact analytic primitive in both engines and its curvature keeps the closest
    point unique."""
    mjcf = ET.parse(get_asset_path("xml/humanoid.xml")).getroot()
    floor = mjcf.find(".//worldbody/geom[@name='floor']")
    # The sphere top sits a hair above the plane it replaces, turning the model's exact-touch rest pose into a real
    # penetration that both engines detect from the first step. The radius keeps the floor locally flat while holding
    # the contact coordinates near unit magnitude, where single precision still resolves them finely.
    floor.attrib.update(type="sphere", size="5", pos="0 0 -4.9999999")
    return mjcf


@pytest.fixture(scope="session")
def tet_meshball():
    """Generate an MJCF model of three icosphere meshes falling onto a fixed tetrahedron mesh, with both meshes
    embedded as procedural vertex lists so the two engines consume identical geometry."""
    ball = trimesh.creation.icosphere(subdivisions=1, radius=0.1)
    mjcf = ET.Element("mujoco", model="tet_meshball")
    ET.SubElement(mjcf, "option", gravity="0 0 -9.81")
    default = ET.SubElement(mjcf, "default")
    ET.SubElement(default, "joint", damping="0.05")
    ET.SubElement(default, "geom", friction="1 0.005 0.0001", density="500")
    asset = ET.SubElement(mjcf, "asset")
    ET.SubElement(asset, "mesh", name="tet", vertex="1 1 1 -1 1 -1 -1 -1 1 1 -1 -1")
    ET.SubElement(asset, "mesh", name="icosphere", vertex=" ".join(str(c) for v in ball.vertices for c in v))
    worldbody = ET.SubElement(mjcf, "worldbody")
    ET.SubElement(worldbody, "geom", name="tet", type="mesh", mesh="tet")
    # The first ball lands off the tetrahedron's symmetry plane: a centered drop leaves the deepest face an exact
    # tie between two mirror faces, whose resolution is platform rounding in both engines.
    for i, pos in enumerate(("0.03 0 1.2", "0.3 0 1.2", "0.3 0.29 1.2")):
        body = ET.SubElement(worldbody, "body", name=f"ball{i + 1}", pos=pos)
        ET.SubElement(body, "joint", name=f"root{i + 1}", type="free")
        ET.SubElement(body, "geom", name=f"ball{i + 1}_geom", type="mesh", mesh="icosphere")
    return mjcf


@pytest.fixture(scope="session")
def urdf_with_external_assets(asset_tmp_path):
    """Generate a URDF naming a mesh and a texture by absolute paths outside the directory the model itself sits in.

    Its material carries both a color and an image texture, shared by a sphere visual without texture coordinates and
    a quad visual with them.
    """
    assets = asset_tmp_path / "external_assets"
    assets.mkdir(exist_ok=True)
    sphere_path = assets / "sphere.obj"
    if not sphere_path.exists():
        sphere_path.symlink_to(get_asset_path("meshes/sphere.obj"))
    quad_path = assets / "textured_quad.obj"
    quad_lines = (
        "v 0 0 0",
        "v 1 0 0",
        "v 1 1 0",
        "v 0 1 0",
        "vt 0 0",
        "vt 1 0",
        "vt 1 1",
        "vt 0 1",
        "f 1/1 2/2 3/3",
        "f 1/1 3/3 4/4",
    )
    quad_path.write_text("\n".join(quad_lines))
    texture_path = assets / "texture.png"
    texture = np.array(
        [
            [[100, 0, 255], [100, 0, 255]],
            [[200, 0, 255], [200, 0, 255]],
        ],
        dtype=np.uint8,
    )
    Image.fromarray(texture).convert("P", palette=Image.Palette.ADAPTIVE).save(texture_path)
    robot = ET.Element("robot", name="external_mesh_and_texture")
    material = ET.SubElement(robot, "material", name="textured")
    ET.SubElement(material, "color", rgba="0 1 0 1")
    ET.SubElement(material, "texture", filename=str(texture_path))
    link = ET.SubElement(robot, "link", name="base_link")
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "mass", value="1.0")
    ET.SubElement(inertial, "inertia", ixx="0.01", ixy="0", ixz="0", iyy="0.01", iyz="0", izz="0.01")
    for tag in ("visual", "collision"):
        geometry = ET.SubElement(ET.SubElement(link, tag), "geometry")
        ET.SubElement(geometry, "mesh", filename=str(sphere_path), scale="0.05 0.05 0.05")
    ET.SubElement(link.find("visual"), "material", name="textured")
    quad_visual = ET.SubElement(link, "visual")
    ET.SubElement(ET.SubElement(quad_visual, "geometry"), "mesh", filename=str(quad_path))
    ET.SubElement(quad_visual, "material", name="textured")
    return ET.tostring(robot, encoding="unicode")


@pytest.fixture(scope="session")
def urdf_with_legacy_parsed_primitives(asset_tmp_path):
    """Generate a URDF that falls back to the legacy parser while holding a primitive collision geometry.

    Its GLB collision mesh makes MuJoCo reject the model, so the legacy parser builds every collision geometry, the
    box included. The link authors no inertial element, so its mass and inertia derive from these geometries.
    """
    assets = asset_tmp_path / "urdf_with_legacy_parsed_primitives"
    assets.mkdir(exist_ok=True)
    mesh_path = str(assets / "cube.glb")
    trimesh.creation.box(extents=(0.05, 0.05, 0.05)).export(mesh_path)
    urdf = ET.Element("robot", name="urdf_with_legacy_parsed_primitives")
    link = ET.SubElement(urdf, "link", name="base_link")
    collision = ET.SubElement(link, "collision")
    ET.SubElement(ET.SubElement(collision, "geometry"), "box", size="0.1 0.2 0.3")
    collision = ET.SubElement(link, "collision")
    ET.SubElement(collision, "origin", xyz="0.5 0 0")
    ET.SubElement(ET.SubElement(collision, "geometry"), "mesh", filename=mesh_path)
    return urdf


@pytest.fixture(scope="session")
def mimic_hinges():
    mjcf = ET.Element("mujoco", model="mimic_hinges")
    ET.SubElement(mjcf, "compiler", angle="degree")
    ET.SubElement(mjcf, "option", timestep="0.01")
    worldbody = ET.SubElement(mjcf, "worldbody")
    parent = ET.SubElement(worldbody, "body", name="parent", pos="0 0 1.0")
    child1 = ET.SubElement(parent, "body", name="child1", pos="0.5 0 0")
    ET.SubElement(child1, "geom", type="capsule", size="0.05 0.2", rgba="0.9 0.1 0.1 1")
    ET.SubElement(child1, "joint", type="hinge", name="joint1", axis="0 1 0", range="-45 45")
    child2 = ET.SubElement(parent, "body", name="child2", pos="0 0.5 0")
    ET.SubElement(child2, "geom", type="capsule", size="0.05 0.2", rgba="0.1 0.1 0.9 1")
    ET.SubElement(child2, "joint", type="hinge", name="joint2", axis="0 1 0", range="-45 45")
    equality = ET.SubElement(mjcf, "equality")
    ET.SubElement(equality, "joint", name="joint_equality", joint1="joint1", joint2="joint2")
    return mjcf


@pytest.fixture(scope="session")
def connected_boxes():
    # The hung box starts lifted away from the fixed box by a rotation about its pivot, the top edge of the 5 mm gap
    # between their facing sides. The welded box is held beside the fixed box by a weld between two sites at its
    # center, which gravity leaves without torque. The frame of both free boxes stands off their center of mass.
    fixed_pos = np.array((0.0, 0.0, 0.3))
    pivot_pos = np.array((0.0225, 0.0, 0.02))
    hung_angle = -1.2
    hung_quat = gu.xyz_to_quat(np.array((0.0, hung_angle, 0.0)))
    hung_geom_pos = np.array((0.01, 0.0, -0.015))
    hung_pos = fixed_pos + pivot_pos - gu.transform_by_quat(np.array((-0.0225, 0.0, 0.02)) + hung_geom_pos, hung_quat)
    welded_pos = fixed_pos + np.array((0.02, 0.12, 0.01))
    welded_quat = gu.xyz_to_quat(np.array((0.4, -0.2, 0.7)))
    welded_geom_pos = np.array((0.02, 0.01, 0.0))
    site_fixed_pos = welded_pos + gu.transform_by_quat(welded_geom_pos, welded_quat) - fixed_pos
    site_fixed_quat = gu.xyz_to_quat(np.array((0.3, 0.5, 0.0)))
    site_welded_quat = gu.transform_quat_by_quat(site_fixed_quat, gu.inv_quat(welded_quat))
    mjcf = ET.Element("mujoco", model="connected_boxes")
    ET.SubElement(mjcf, "compiler", angle="radian")
    worldbody = ET.SubElement(mjcf, "worldbody")
    box_fixed = ET.SubElement(worldbody, "body", name="box_fixed", pos=" ".join(map(str, fixed_pos)))
    ET.SubElement(box_fixed, "geom", type="box", size="0.02 0.02 0.02")
    ET.SubElement(
        box_fixed,
        "site",
        name="site_fixed",
        pos=" ".join(map(str, site_fixed_pos)),
        quat=" ".join(map(str, site_fixed_quat)),
    )
    box_hung = ET.SubElement(
        worldbody, "body", name="box_hung", pos=" ".join(map(str, hung_pos)), axisangle=f"0 1 0 {hung_angle}"
    )
    ET.SubElement(box_hung, "freejoint")
    ET.SubElement(box_hung, "geom", type="box", size="0.02 0.02 0.02", pos=" ".join(map(str, hung_geom_pos)))
    box_welded = ET.SubElement(
        worldbody, "body", name="box_welded", pos=" ".join(map(str, welded_pos)), quat=" ".join(map(str, welded_quat))
    )
    ET.SubElement(box_welded, "freejoint")
    ET.SubElement(
        box_welded, "geom", type="box", size="0.03 0.015 0.01", pos=" ".join(map(str, welded_geom_pos)), euler="0 0 0.4"
    )
    ET.SubElement(
        box_welded,
        "site",
        name="site_welded",
        pos=" ".join(map(str, welded_geom_pos)),
        quat=" ".join(map(str, site_welded_quat)),
    )
    equality = ET.SubElement(mjcf, "equality")
    ET.SubElement(equality, "connect", body1="box_fixed", body2="box_hung", anchor=" ".join(map(str, pivot_pos)))
    ET.SubElement(equality, "weld", site1="site_welded", site2="site_fixed")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def swinging_spindle():
    mjcf = ET.Element("mujoco", model="swinging_spindle")
    worldbody = ET.SubElement(mjcf, "worldbody")
    spindle = ET.SubElement(worldbody, "body", name="spindle", pos="0 0 1.0")
    ET.SubElement(spindle, "joint", name="swing", type="hinge", axis="1 0 0")
    ET.SubElement(spindle, "geom", type="box", size="0.01 0.01 0.3", pos="0 0 -0.3")
    nut = ET.SubElement(spindle, "body", name="nut", pos="0 0 -0.3")
    ET.SubElement(nut, "joint", name="travel", type="slide", axis="0 0 1")
    ET.SubElement(nut, "joint", name="turn", type="hinge", axis="0 0 1")
    ET.SubElement(nut, "geom", type="box", size="0.05 0.05 0.01")
    # The spindle passes through the solid free nuts, which only stay on it because the screw stops their collision.
    # The frame of the eccentric nut stands off its center of mass.
    free_nut = ET.SubElement(worldbody, "body", name="free_nut", pos="0 0 0.5")
    ET.SubElement(free_nut, "freejoint")
    ET.SubElement(free_nut, "geom", type="box", size="0.05 0.05 0.01")
    eccentric_nut = ET.SubElement(worldbody, "body", name="eccentric_nut", pos="0 0 0.85")
    ET.SubElement(eccentric_nut, "freejoint")
    ET.SubElement(eccentric_nut, "geom", type="box", size="0.05 0.05 0.01", pos="0.02 0.01 0", euler="20 0 0")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def scaled_urdf_mimic():
    robot = ET.Element("robot", name="scaled_urdf_mimic")
    ET.SubElement(robot, "link", name="base")
    joint_type_pairs = (
        ("revolute", "revolute"),
        ("prismatic", "prismatic"),
        ("prismatic", "revolute"),
        ("revolute", "prismatic"),
    )
    for driver_type, follower_type in joint_type_pairs:
        pair_name = f"{driver_type}_{follower_type}"
        for role in ("driver", "follower"):
            link = ET.SubElement(robot, "link", name=f"{pair_name}_{role}_link")
            inertial = ET.SubElement(link, "inertial")
            ET.SubElement(inertial, "mass", value="1.0")
            ET.SubElement(inertial, "inertia", ixx="0.01", ixy="0.0", ixz="0.0", iyy="0.01", iyz="0.0", izz="0.01")

        driver = ET.SubElement(robot, "joint", name=f"{pair_name}_driver_joint", type=driver_type)
        ET.SubElement(driver, "parent", link="base")
        ET.SubElement(driver, "child", link=f"{pair_name}_driver_link")
        ET.SubElement(driver, "axis", xyz="0 0 1")
        ET.SubElement(driver, "limit", lower="-10", upper="10", effort="100", velocity="100")

        follower = ET.SubElement(robot, "joint", name=f"{pair_name}_follower_joint", type=follower_type)
        ET.SubElement(follower, "parent", link=f"{pair_name}_driver_link")
        ET.SubElement(follower, "child", link=f"{pair_name}_follower_link")
        ET.SubElement(follower, "axis", xyz="0 0 1")
        ET.SubElement(follower, "limit", lower="-10", upper="10", effort="100", velocity="100")
        ET.SubElement(follower, "mimic", joint=f"{pair_name}_driver_joint", multiplier="2.0", offset="0.25")
    return ET.tostring(robot, encoding="unicode")


@pytest.fixture(scope="session")
def box_box():
    """Generate an MJCF model for two boxes stacked on a plane."""
    mjcf = _build_plane_contact_model("box_box", condim="3", friction="1. 0.5 0.5", plane_size="40. 40. 40.")
    _add_free_body(mjcf, name="box1", geom_type="box", geom_size="0.2 0.2 0.2", pos="0. 0. 0.2", rgba="0 1 0 0.4")
    _add_free_body(mjcf, name="box2", geom_type="box", geom_size="0.2 0.2 0.2", pos="0. 0. 0.8", rgba="0 0 1 0.4")
    return mjcf


@pytest.fixture(scope="session")
def ridged_pads():
    """Generate an MJCF model of the two pads of a parallel gripper, ridged with box nubs, sliding along y.

    Each pad carries two rows of narrow box nubs along x, 5 mm apart either side of a groove, on a backing plate. The
    faces of the nubs of both pads stand 7 mm away from the x axis at height 0.5 m, and each pad slides towards it.
    """
    N_COLUMNS = 160
    PITCH = 5e-4
    nub_size = f"{0.25 * PITCH} 0.002 0.003"
    plate_size = f"{0.5 * N_COLUMNS * PITCH} 0.004 0.0085"
    mjcf = ET.Element("mujoco", model="ridged_pads")
    base = ET.SubElement(ET.SubElement(mjcf, "worldbody"), "body", name="base", pos="0 0 0.5")
    for side, sign in (("left", 1.0), ("right", -1.0)):
        pad = ET.SubElement(base, "body", name=side, pos=f"0 {sign * 0.007} 0")
        ET.SubElement(pad, "joint", name=f"{side}_slide", type="slide", axis=f"0 {-sign} 0", damping="100")
        ET.SubElement(pad, "inertial", pos="0 0 0", mass="0.1", diaginertia="1e-5 1e-5 1e-5")
        for x in (np.arange(N_COLUMNS) - 0.5 * (N_COLUMNS - 1)) * PITCH:
            for z in (0.0055, -0.0055):
                ET.SubElement(pad, "geom", type="box", size=nub_size, pos=f"{x} {sign * 0.002} {z}")
        ET.SubElement(pad, "geom", type="box", size=plate_size, pos=f"0 {sign * 0.0055} 0")
    return mjcf


@pytest.fixture(scope="session")
def rim_entry_rods():
    """Two vertical-slide rods (a 60-deg rotated square box rod and a cylindrical rod) positioned 0.2 mm above
    x=0.005 walls with 0.1226 mm lateral overhang."""
    OVERHANG = 0.00375 * (np.cos(np.pi / 3) + np.sin(np.pi / 3)) - 0.005
    ROD_RADIUS = 0.005 + OVERHANG
    QUAT_60 = f"{np.cos(np.pi / 6):.16g} 0 0 {np.sin(np.pi / 6):.16g}"
    mjcf = ET.Element("mujoco", model="rim_entry_rods")
    ET.SubElement(mjcf, "compiler", angle="radian")
    worldbody = ET.SubElement(mjcf, "worldbody")
    for name, y_offset, geom_attrs, quat in (
        ("box", 0.0, {"type": "box", "size": "0.00375 0.00375 0.08625"}, QUAT_60),
        ("cyl", 0.025, {"type": "cylinder", "size": f"{ROD_RADIUS:.16g} 0.08625"}, "1 0 0 0"),
    ):
        rod = ET.SubElement(worldbody, "body", name=f"{name}_rod", pos=f"0 {y_offset} 0.23645", quat=quat)
        ET.SubElement(rod, "joint", name=f"{name}_slide_z", type="slide", axis="0 0 1")
        ET.SubElement(rod, "geom", name=f"{name}_rod_geom", density="500", friction="1 0.005 0.0001", **geom_attrs)
    return mjcf


@pytest.fixture
def collision_edge_cases(asset_tmp_path, mode):
    assets = {}
    for i, box_size in enumerate(((0.8, 0.8, 0.04), (0.04, 0.04, 0.005))):
        tmesh = trimesh.creation.box(extents=np.array(box_size) * 2)
        mesh_path = str(asset_tmp_path / f"box{i}.obj")
        tmesh.export(mesh_path, file_type="obj")
        assets[f"box{i}"] = mesh_path

    mjcf = ET.Element("mujoco", model="one_box")
    ET.SubElement(mjcf, "option", timestep="0.005")
    default = ET.SubElement(mjcf, "default")
    ET.SubElement(default, "geom", contype="1", conaffinity="1", condim="3", friction="1. 0.5 0.5")

    asset = ET.SubElement(mjcf, "asset")
    for name, mesh_path in assets.items():
        ET.SubElement(asset, "mesh", name=name, refpos="0 0 0", refquat="1 0 0 0", file=mesh_path)

    worldbody = ET.SubElement(mjcf, "worldbody")

    if mode == 0:
        ET.SubElement(worldbody, "geom", type="box", size="0.8 0.8 0.04", pos="0. 0. 0.", rgba="0 1 0 0.4")
        box1_body = ET.SubElement(worldbody, "body", name="box1", pos="0.0 0.0 0.7")
        ET.SubElement(box1_body, "geom", type="box", size="0.04 0.04 0.005", pos="-0.758 -0.758 0.", rgba="0 0 1 0.4")
    elif mode == 1:
        ET.SubElement(worldbody, "geom", type="box", size="0.8 0.8 0.04", pos="0. 0. 0.", rgba="0 1 0 0.4")
        box1_body = ET.SubElement(worldbody, "body", name="box1", pos="-0.758 -0.758 0.7")
        ET.SubElement(box1_body, "geom", type="box", size="0.04 0.04 0.005", pos="0. 0. 0.", rgba="0 0 1 0.4")
    elif mode == 2:
        ET.SubElement(worldbody, "geom", type="box", size="0.8 0.8 0.04", pos="0. 0. 0.", rgba="0 1 0 0.4")
        box1_body = ET.SubElement(worldbody, "body", name="box1", pos="-0.758 -0.758 1.1")
        ET.SubElement(box1_body, "geom", type="box", size="0.04 0.04 0.005", pos="0. 0. 0.", rgba="0 0 1 0.4")
    elif mode == 3:
        ET.SubElement(worldbody, "geom", type="box", size="0.8 0.8 0.04", pos="0. 0. 0.", rgba="0 1 0 0.4")
        box1_body = ET.SubElement(worldbody, "body", name="box1", pos="0.0 0.0 0.7")
        ET.SubElement(box1_body, "geom", type="mesh", mesh="box1", pos="-0.758 -0.758 0.", rgba="0 0 1 0.4")
    elif mode == 4:
        ET.SubElement(worldbody, "geom", type="mesh", mesh="box0", pos="0. 0. 0.", rgba="0 1 0 0.4")
        box1_body = ET.SubElement(worldbody, "body", name="box1", pos="0.0 0.0 0.7")
        ET.SubElement(box1_body, "geom", type="mesh", mesh="box1", pos="-0.758 -0.758 0.", rgba="0 0 1 0.4")
    elif mode == 5:
        ET.SubElement(worldbody, "geom", type="mesh", mesh="box0", pos="0. 0. 0.", rgba="0 1 0 0.4")
        box1_body = ET.SubElement(worldbody, "body", name="box1", pos="-0.758 -0.758 0.7")
        ET.SubElement(box1_body, "geom", type="mesh", mesh="box1", pos="0. 0. 0.", rgba="0 0 1 0.4")
    elif mode == 6:
        ET.SubElement(worldbody, "geom", type="mesh", mesh="box0", pos="0. 0. 0.", rgba="0 1 0 0.4")
        box1_body = ET.SubElement(worldbody, "body", name="box1", pos="-0.758 -0.758 1.1")
        ET.SubElement(box1_body, "geom", type="mesh", mesh="box1", pos="0. 0. 0.", rgba="0 0 1 0.4")
    elif mode == 7:
        ET.SubElement(worldbody, "geom", type="mesh", mesh="box1", pos=" 0.758  0.758 0.", rgba="0 1 0 0.4")
        ET.SubElement(worldbody, "geom", type="mesh", mesh="box1", pos="-0.758 -0.758 0.", rgba="0 1 0 0.4")
        ET.SubElement(worldbody, "geom", type="mesh", mesh="box1", pos=" 0.758 -0.758 0.", rgba="0 1 0 0.4")
        ET.SubElement(worldbody, "geom", type="mesh", mesh="box1", pos="-0.758  0.758 0.", rgba="0 1 0 0.4")
        box1_body = ET.SubElement(worldbody, "body", name="box1", pos="0. 0. 0.7")
        ET.SubElement(box1_body, "geom", type="mesh", mesh="box0", pos="0. 0. 0.", rgba="0 0 1 0.4")
    elif mode == 8:
        ET.SubElement(worldbody, "geom", type="mesh", mesh="box1", pos=" 0.762  0.762 0.", rgba="0 1 0 0.4")
        ET.SubElement(worldbody, "geom", type="mesh", mesh="box1", pos="-0.762 -0.762 0.", rgba="0 1 0 0.4")
        ET.SubElement(worldbody, "geom", type="mesh", mesh="box1", pos=" 0.762 -0.762 0.", rgba="0 1 0 0.4")
        ET.SubElement(worldbody, "geom", type="mesh", mesh="box1", pos="-0.762  0.762 0.", rgba="0 1 0 0.4")
        box1_body = ET.SubElement(worldbody, "body", name="box1", pos="0. 0. 0.7")
        ET.SubElement(box1_body, "geom", type="mesh", mesh="box0", pos="0. 0. 0.", rgba="0 0 1 0.4")
    else:
        raise ValueError("Invalid mode")

    ET.SubElement(box1_body, "joint", name="root", type="free")

    return mjcf


@pytest.fixture(scope="session")
def decompose_fusion_groups(asset_tmp_path):
    """Generate an MJCF model of a single static link mixing several contact-parameter sub-groups: a plane, a
    nonconvex L-shaped mesh (hull error ~0.3, above the 0.15 threshold) with a small primitive box touching its inner
    corner, two disjoint convex mesh boxes (0.01 gap along x) with a different friction, two disjoint primitive boxes
    with yet another friction, and two mesh boxes with adjacent large collision masks that must never be grouped
    together."""
    lshape = trimesh.util.concatenate(
        [
            trimesh.creation.box(extents=(0.2, 0.1, 0.1)),
            trimesh.creation.box(
                extents=(0.1, 0.1, 0.3), transform=trimesh.transformations.translation_matrix((0.05, 0.0, 0.2))
            ),
        ]
    )
    lshape.export(asset_tmp_path / "lshape.obj")
    trimesh.creation.box(extents=(0.1, 0.1, 0.1)).export(asset_tmp_path / "small_box.obj")

    mjcf = ET.Element("mujoco", model="decompose_fusion_groups")
    asset = ET.SubElement(mjcf, "asset")
    ET.SubElement(asset, "mesh", name="lshape", file=str(asset_tmp_path / "lshape.obj"))
    ET.SubElement(asset, "mesh", name="small_box", file=str(asset_tmp_path / "small_box.obj"))
    worldbody = ET.SubElement(mjcf, "worldbody")
    ET.SubElement(worldbody, "geom", type="plane", size="5 5 0.1")
    ET.SubElement(worldbody, "geom", type="mesh", mesh="lshape", pos="0 0.5 1")
    ET.SubElement(worldbody, "geom", type="box", size="0.05 0.05 0.05", pos="-0.15 0.5 1.0")
    # Disjoint box sitting inside the union AABB of lshape + bottom extension above, outside either individual AABB.
    ET.SubElement(worldbody, "geom", type="box", size="0.02 0.02 0.02", pos="-0.16 0.5 1.25")
    ET.SubElement(worldbody, "geom", type="mesh", mesh="small_box", pos="-0.055 0 1", friction="0.5")
    ET.SubElement(worldbody, "geom", type="mesh", mesh="small_box", pos="0.055 0 1", friction="0.5")
    ET.SubElement(worldbody, "geom", type="box", size="0.02 0.02 0.02", pos="0.3 0 1", friction="0.8")
    ET.SubElement(worldbody, "geom", type="box", size="0.02 0.02 0.02", pos="0.37 0 1", friction="0.8")
    ET.SubElement(worldbody, "geom", type="mesh", mesh="small_box", pos="0 -0.5 1", contype="16777216")
    ET.SubElement(worldbody, "geom", type="mesh", mesh="small_box", pos="0.15 -0.5 1", contype="16777217")
    return mjcf


@pytest.fixture(scope="session")
def disjoint_concave_supports(asset_tmp_path):
    """Generate an MJCF model with four spatially disjoint supports on worldbody (one convex pyramid and three concave
    surfaces: V-crack, square hole, saddle) and four prismatic-guided pyramid probes released above them."""
    width = 0.04
    height = 3.0 * width
    slope = height / (0.5 * width)
    half = 0.8 * width
    perimeter = half * np.array(((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)))
    xy = np.vstack((np.zeros((1, 2)), perimeter))
    n = len(xy)
    top = np.array([(0, i, (i % 8) + 1) for i in range(1, n)], dtype=np.int32)
    faces = [tuple(f) for f in top] + [tuple(f[::-1] + n) for f in top]
    for _, i, j in top:
        faces.extend(((i, i + n, j + n), (i, j + n, j)))
    faces_arr = np.array(faces, dtype=np.int32)

    features = (
        ("spike_on_spike", lambda x, y: -slope * max(abs(x), abs(y))),
        ("spike_in_crack", lambda x, y: abs(x)),
        ("spike_in_hole", lambda x, y: max(abs(x), abs(y))),
        ("spike_on_saddle", lambda x, y: abs(x) - abs(y)),
    )

    probe_verts = np.array(
        [
            (-0.5 * width, -0.5 * width, 0.25 * height),
            (0.5 * width, -0.5 * width, 0.25 * height),
            (0.5 * width, 0.5 * width, 0.25 * height),
            (-0.5 * width, 0.5 * width, 0.25 * height),
            (0.0, 0.0, -0.75 * height),
        ],
        dtype=np.float64,
    )
    probe_mesh = trimesh.Trimesh(vertices=probe_verts).convex_hull
    probe_path = asset_tmp_path / "feature_probe.obj"
    if not probe_path.exists():
        probe_mesh.export(probe_path)

    mjcf = ET.Element("mujoco", model="disjoint_concave_supports")
    asset = ET.SubElement(mjcf, "asset")
    ET.SubElement(asset, "mesh", name="probe", file=str(probe_path))
    worldbody = ET.SubElement(mjcf, "worldbody")
    release_gap = 0.012
    tip_offset = 0.75 * height
    for idx, (name, height_fn) in enumerate(features):
        upper = np.column_stack((xy, [height_fn(x, y) for x, y in xy]))
        lower = np.column_stack((xy, np.full(n, np.min(upper[:, 2]) - 0.25 * width)))
        support_path = asset_tmp_path / f"feature_support_{name}.obj"
        if not support_path.exists():
            trimesh.Trimesh(np.vstack((upper, lower)), faces_arr, process=False).export(support_path)
        ET.SubElement(asset, "mesh", name=name, file=str(support_path))
        y = 0.4 * idx
        ET.SubElement(worldbody, "geom", type="mesh", mesh=name, pos=f"0 {y} 0", friction="0 0 0")
        body = ET.SubElement(worldbody, "body", name=f"probe_{name}", pos=f"0 {y} {tip_offset + release_gap}")
        ET.SubElement(body, "joint", name=f"guide_{name}", type="slide", axis="0 0 1")
        ET.SubElement(body, "geom", type="mesh", mesh="probe", density="1000", friction="0 0 0")
    return mjcf


@pytest.fixture(scope="session")
def mjcf_include_default_and_asset_mesh(asset_tmp_path):
    """Scene MJCF that <include>s a subdirectory model mixing a file-less <default> mesh class with a real <asset>
    mesh, so the include preprocessing must rewrite only the asset mesh path (relative to the included file). Returns
    the scene file path and the authored box extents."""
    extents = (0.2, 0.4, 0.6)
    include_dir = asset_tmp_path / "mjcf_include"
    include_dir.mkdir(exist_ok=True)
    trimesh.creation.box(extents=extents).export(include_dir / "box.obj")

    robot = ET.Element("mujoco", model="robot")
    default = ET.SubElement(robot, "default")
    ET.SubElement(default, "mesh", maxhullvert="64")
    asset = ET.SubElement(robot, "asset")
    ET.SubElement(asset, "mesh", name="box", file="box.obj")
    worldbody = ET.SubElement(robot, "worldbody")
    ET.SubElement(worldbody, "geom", type="mesh", mesh="box")
    ET.ElementTree(robot).write(include_dir / "robot.xml", encoding="utf-8", xml_declaration=True)

    scene_mjcf = ET.Element("mujoco", model="scene")
    ET.SubElement(scene_mjcf, "include", file="mjcf_include/robot.xml")
    scene_path = str(asset_tmp_path / "mjcf_include_scene.xml")
    ET.ElementTree(scene_mjcf).write(scene_path, encoding="utf-8", xml_declaration=True)
    return scene_path, extents


@pytest.fixture(scope="session")
def two_aligned_hinges():
    mjcf = ET.Element("mujoco", model="two_aligned_hinges")
    ET.SubElement(mjcf, "option", timestep="0.05")
    default = ET.SubElement(mjcf, "default")
    ET.SubElement(default, "geom", contype="1", conaffinity="1", condim="3")
    worldbody = ET.SubElement(mjcf, "worldbody")
    link0 = ET.SubElement(worldbody, "body", name="body0")
    ET.SubElement(link0, "geom", type="capsule", fromto="0 0 0 0.5 0 0", size="0.05")
    ET.SubElement(link0, "joint", type="hinge", name="joint0", axis="0 0 1")
    link1 = ET.SubElement(link0, "body", name="body1", pos="0.5 0 0")
    ET.SubElement(link1, "geom", type="capsule", fromto="0 0 0 0.5 0 0", size="0.05")
    ET.SubElement(link1, "joint", type="hinge", name="joint1", axis="0 0 1")
    return mjcf


@pytest.fixture(scope="session")
def offset_hinge_box():
    """Generate an MJCF of a box of half extents (0.05, 0.02, 0.03) turning about a hinge along y at x = 0.1."""
    mjcf = ET.Element("mujoco", model="offset_hinge_box")
    body = ET.SubElement(ET.SubElement(mjcf, "worldbody"), "body", name="box", pos="0 0 1")
    ET.SubElement(body, "joint", type="hinge", name="hinge", pos="0.1 0 0", axis="0 1 0")
    ET.SubElement(body, "geom", type="box", size="0.05 0.02 0.03")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def fixed_tower():
    """Generate a URDF of a 0.3 x 0.3 x 0.1 slab held 0.1 above a base link without geometry by a fixed joint."""
    robot = ET.Element("robot", name="fixed_tower")
    ET.SubElement(robot, "link", name="base")
    slab = ET.SubElement(robot, "link", name="slab")
    ET.SubElement(ET.SubElement(ET.SubElement(slab, "collision"), "geometry"), "box", size="0.3 0.3 0.1")
    joint = ET.SubElement(robot, "joint", name="weld", type="fixed")
    ET.SubElement(joint, "parent", link="base")
    ET.SubElement(joint, "child", link="slab")
    ET.SubElement(joint, "origin", xyz="0 0 0.1")
    return ET.tostring(robot, encoding="unicode")


def _build_chain_capsule_hinge(asset_tmp_path, enable_mesh):
    if enable_mesh:
        mesh_path = str(asset_tmp_path / "capsule.obj")
        tmesh = trimesh.creation.icosphere(radius=1.0, subdivisions=1)
        tmesh.apply_transform(np.diag([0.05, 0.05, 0.25, 1]))
        tmesh.export(mesh_path, file_type="obj")

    mjcf = ET.Element("mujoco", model="two_stick_robot")
    ET.SubElement(mjcf, "option", timestep="0.05")
    default = ET.SubElement(mjcf, "default")
    ET.SubElement(default, "geom", contype="1", conaffinity="1", condim="3")
    if enable_mesh:
        asset = ET.SubElement(mjcf, "asset")
        ET.SubElement(asset, "mesh", name="capsule", refpos="0 0 -0.25", refquat="0.707 0 -0.707 0", file=mesh_path)
    worldbody = ET.SubElement(mjcf, "worldbody")
    link0 = ET.SubElement(worldbody, "body", name="body1", pos="0.1 0.2 0.0", quat="0.707 0 0.707 0")
    if enable_mesh:
        ET.SubElement(link0, "geom", type="mesh", mesh="capsule", rgba="0 0 1 0.3")
    else:
        ET.SubElement(link0, "geom", type="capsule", fromto="0 0 0 0.5 0 0", size="0.05", rgba="0 0 1 0.3")
    link1 = ET.SubElement(link0, "body", name="body2", pos="0.5 0.2 0.0", quat="0.92388 0 0 0.38268")
    if enable_mesh:
        ET.SubElement(link1, "geom", type="mesh", mesh="capsule")
    else:
        ET.SubElement(link1, "geom", type="capsule", fromto="0 0 0 0.5 0 0", size="0.05")
    ET.SubElement(link1, "joint", type="hinge", name="joint1", axis="0 0 1", pos="0.0 0.0 0.0")
    link2 = ET.SubElement(link1, "body", name="body3", pos="0.5 0.2 0.0", quat="0.92388 0 0.38268 0.0")
    if enable_mesh:
        ET.SubElement(link2, "geom", type="mesh", mesh="capsule")
    else:
        ET.SubElement(link2, "geom", type="capsule", fromto="0 0 0 0.5 0 0", size="0.05")
    ET.SubElement(link2, "joint", type="hinge", name="joint2", axis="0 1 0")
    return mjcf


@pytest.fixture(scope="session")
def chain_capsule_hinge_mesh(asset_tmp_path):
    return _build_chain_capsule_hinge(asset_tmp_path, enable_mesh=True)


@pytest.fixture(scope="session")
def chain_capsule_hinge_capsule(asset_tmp_path):
    return _build_chain_capsule_hinge(asset_tmp_path, enable_mesh=False)


def _build_multi_pendulum(n, joint_damping, joint_friction):
    """Generate an URDF model of a multi-link pendulum with n segments."""
    urdf = ET.Element("robot", name="multi_pendulum")

    # Base link
    ET.SubElement(urdf, "link", name="base")

    parent_link = "base"
    if joint_damping is not None:
        joints_damping = np.broadcast_to(joint_damping, (n,))
    for i in range(n):
        # Continuous joint between parent and this arm
        joint = ET.SubElement(urdf, "joint", name=f"PendulumJoint_{i}", type="continuous")
        ET.SubElement(joint, "origin", xyz="0.0 0.0 0.0", rpy="0.0 0.0 0.0")
        ET.SubElement(joint, "axis", xyz="1 0 0")
        ET.SubElement(joint, "parent", link=parent_link)
        ET.SubElement(joint, "child", link=f"PendulumArm_{i}")
        ET.SubElement(joint, "limit", effort=str(100.0 * (n - i)), velocity="30.0")
        dynamics = ET.SubElement(joint, "dynamics")
        if joint_damping is not None:
            dynamics.set("damping", str(joints_damping[i]))
        if joint_friction is not None:
            dynamics.set("friction", str(joint_friction))

        # Arm link
        arm = ET.SubElement(urdf, "link", name=f"PendulumArm_{i}")
        visual = ET.SubElement(arm, "visual")
        ET.SubElement(visual, "origin", xyz="0.0 0.0 0.5", rpy="0.0 0.0 0.0")
        geometry = ET.SubElement(visual, "geometry")
        ET.SubElement(geometry, "box", size="0.01 0.01 1.0")
        material = ET.SubElement(visual, "material", name="")
        ET.SubElement(material, "color", rgba="0.0 0.0 1.0 1.0")
        inertial = ET.SubElement(arm, "inertial")
        ET.SubElement(inertial, "origin", xyz="0.0 0.0 0.0", rpy="0.0 0.0 0.0")
        ET.SubElement(inertial, "mass", value="0.0")
        ET.SubElement(inertial, "inertia", ixx="0.0", ixy="0.0", ixz="0.0", iyy="0.0", iyz="0.0", izz="0.0")

        # Fixed joint to the mass
        joint2 = ET.SubElement(urdf, "joint", name=f"PendulumMassJoint_{i}", type="fixed")
        ET.SubElement(joint2, "origin", xyz="0.0 0.0 1.0", rpy="0.0 0.0 0.0")
        ET.SubElement(joint2, "parent", link=f"PendulumArm_{i}")
        ET.SubElement(joint2, "child", link=f"PendulumMass_{i}")

        # Mass link
        mass = ET.SubElement(urdf, "link", name=f"PendulumMass_{i}")
        visual = ET.SubElement(mass, "visual")
        ET.SubElement(visual, "origin", xyz="0.0 0.0 0.0", rpy="0.0 0.0 0.0")
        geometry = ET.SubElement(visual, "geometry")
        ET.SubElement(geometry, "sphere", radius="0.06")
        material = ET.SubElement(visual, "material", name="")
        ET.SubElement(material, "color", rgba="0.0 0.0 1.0 1.0")
        inertial = ET.SubElement(mass, "inertial")
        ET.SubElement(inertial, "origin", xyz="0.0 0.0 0.0", rpy="0.0 0.0 0.0")
        ET.SubElement(inertial, "mass", value="1.0")
        ET.SubElement(inertial, "inertia", ixx="1e-12", ixy="0.0", ixz="0.0", iyy="1e-12", iyz="0.0", izz="1e-12")

        parent_link = f"PendulumMass_{i}"

    return urdf


@pytest.fixture
def pendulum_with_joint_dynamics(joint_damping, joint_friction):
    return _build_multi_pendulum(n=1, joint_damping=joint_damping, joint_friction=joint_friction)


@pytest.fixture(scope="session")
def pendulum():
    return _build_multi_pendulum(n=1, joint_damping=0.0, joint_friction=0.0)


@pytest.fixture(scope="session")
def double_pendulum():
    return _build_multi_pendulum(n=2, joint_damping=0.0, joint_friction=0.0)


def _add_sphere_link(urdf, link_name, geom_pos, mass=None, inertia=None, inertial_pos=None):
    """Append a link carrying a single sphere geometry offset by 'geom_pos' from the link frame, optionally authoring
    an inertial element, whose origin is left omitted unless 'inertial_pos' is given."""
    link = ET.SubElement(urdf, "link", name=link_name)
    if mass is not None:
        inertial = ET.SubElement(link, "inertial")
        if inertial_pos is not None:
            ET.SubElement(inertial, "origin", xyz=inertial_pos, rpy="0.0 0.0 0.0")
        ET.SubElement(inertial, "mass", value=str(mass))
        ixx, ixy, ixz, iyy, iyz, izz = (str(value) for value in inertia)
        ET.SubElement(inertial, "inertia", ixx=ixx, ixy=ixy, ixz=ixz, iyy=iyy, iyz=iyz, izz=izz)
    for tag in ("visual", "collision"):
        geom_prop = ET.SubElement(link, tag)
        ET.SubElement(geom_prop, "origin", xyz=geom_pos, rpy="0.0 0.0 0.0")
        ET.SubElement(ET.SubElement(geom_prop, "geometry"), "sphere", radius="0.06")


@pytest.fixture
def joint_with_partial_dynamics(joint_damping, joint_friction):
    # Inertia is deliberately left undefined: recomputing it from geometry is the path along which an unset
    # <dynamics> attribute reaches the solver instead of being replaced beforehand. The <limit> tags author no effort,
    # a zero effort and a negative effort respectively.
    urdf = ET.Element("robot", name="joint_with_partial_dynamics")
    _add_sphere_link(urdf, "base_link", "0.0 0.0 0.0")
    for i, effort in enumerate((None, "0.0", "-50.0")):
        _add_sphere_link(urdf, f"PendulumArm_{i}", "0.0 0.0 0.09")
        joint = ET.SubElement(urdf, "joint", name=f"PendulumJoint_{i}", type="continuous")
        ET.SubElement(joint, "origin", xyz="0.0 0.0 0.0", rpy="0.0 0.0 0.0")
        ET.SubElement(joint, "axis", xyz="1 0 0")
        ET.SubElement(joint, "parent", link="base_link")
        ET.SubElement(joint, "child", link=f"PendulumArm_{i}")
        limit = ET.SubElement(joint, "limit", velocity="30.0")
        if effort is not None:
            limit.set("effort", effort)
        dynamics = ET.SubElement(joint, "dynamics")
        if joint_damping is not None:
            dynamics.set("damping", str(joint_damping))
        if joint_friction is not None:
            dynamics.set("friction", str(joint_friction))
    return urdf


@pytest.fixture(scope="session")
def undefined_inertia():
    """Generate a URDF with a single link that has no inertial element."""
    urdf = ET.Element("robot", name="undefined_inertia")
    _add_sphere_link(urdf, "base_link", "0.0 0.0 0.09")
    return ET.tostring(urdf, encoding="unicode")


@pytest.fixture(scope="session")
def undefined_inertia_arm():
    """Generate a URDF of two links joined by a revolute joint, neither authoring an inertial element."""
    urdf = ET.Element("robot", name="undefined_inertia_arm")
    _add_sphere_link(urdf, "base_link", "0.0 0.0 0.0")
    _add_sphere_link(urdf, "tip_link", "0.0 0.0 0.09")
    joint = ET.SubElement(urdf, "joint", name="elbow", type="continuous")
    ET.SubElement(joint, "origin", xyz="0.0 0.0 0.2", rpy="0.0 0.0 0.0")
    ET.SubElement(joint, "axis", xyz="1 0 0")
    ET.SubElement(joint, "parent", link="base_link")
    ET.SubElement(joint, "child", link="tip_link")
    ET.SubElement(joint, "limit", effort="100.0", velocity="30.0")
    return ET.tostring(urdf, encoding="unicode")


@pytest.fixture(scope="session")
def implicit_inertial_origin():
    """Generate a URDF with an authored inertia whose origin is omitted. Its geometry is offset far enough from the
    link frame that the resolved center of mass falls outside the geometry bounding box."""
    urdf = ET.Element("robot", name="implicit_inertial_origin")
    _add_sphere_link(urdf, "base_link", "0.0 0.0 0.09", mass=2.5, inertia=(0.11, 0.01, 0.02, 0.22, 0.03, 0.30))
    return ET.tostring(urdf, encoding="unicode")


@pytest.fixture(scope="session")
def sliding_ball_pair():
    """Build a URDF of two spheres joined by a prismatic joint, each carrying the requested mass and the inertia of a
    sphere of that mass, so a pair authored at one set of masses can be compared against a pair brought to it."""

    def build(base_mass, tip_mass):
        radius = 0.06
        urdf = ET.Element("robot", name="sliding_ball_pair")
        for name, mass in (("base_link", base_mass), ("tip_link", tip_mass)):
            inertia = 0.4 * mass * radius**2
            _add_sphere_link(urdf, name, "0.0 0.0 0.0", mass=mass, inertia=(inertia, 0.0, 0.0, inertia, 0.0, inertia))
        joint = ET.SubElement(urdf, "joint", name="slide", type="prismatic")
        ET.SubElement(joint, "parent", link="base_link")
        ET.SubElement(joint, "child", link="tip_link")
        ET.SubElement(joint, "origin", xyz="0.0 0.0 0.2", rpy="0.0 0.0 0.0")
        ET.SubElement(joint, "axis", xyz="0.0 0.0 1.0")
        ET.SubElement(joint, "limit", lower="-0.1", upper="0.1", effort="100.0", velocity="10.0")
        return ET.tostring(urdf, encoding="unicode")

    return build


@pytest.fixture(scope="session")
def free_bodies_in_one_model():
    """Generate an MJCF holding two free bodies, i.e. one entity of two kinematic trees sharing its mass blocks. Every
    geom states its collision bitmasks, and the first body reaches into the second through a massless geom, the pair
    of bodies being excluded from collision."""
    mjcf = ET.Element("mujoco")
    worldbody = ET.SubElement(mjcf, "worldbody")
    for i_body, mass in enumerate((1.0, 3.0)):
        body = ET.SubElement(worldbody, "body", name=f"free_{i_body}", pos=f"{i_body} 4.0 0.4")
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "geom", type="box", size="0.05 0.05 0.05", mass=str(mass), contype="3", conaffinity="5")
    ET.SubElement(
        worldbody[0],
        "geom",
        type="box",
        size="0.05 0.05 0.05",
        pos="0.95 0.0 0.0",
        mass="0",
        contype="3",
        conaffinity="5",
    )
    contact = ET.SubElement(mjcf, "contact")
    ET.SubElement(contact, "exclude", body1="free_0", body2="free_1")
    return mjcf


@pytest.fixture(scope="session")
def degenerate_inertials():
    """Generate a URDF stating a degenerate inertial on several of its links: a zero mass on the root, a zero
    mass beside geometry and an authored center of mass on a fixed child, a zero mass above a fixed child that carries
    all of it, a zero inertia beside an authored center of mass, and a zero inertia on a fixed child. MuJoCo rejects a
    moving body whose rigid subtree carries no inertia, so each degenerate branch either roots the robot or holds a
    fixed child that authors one."""
    urdf = ET.Element("robot", name="degenerate_inertials")
    _add_sphere_link(urdf, "base_link", "0.0 0.0 0.09", mass=0.0, inertia=(0.11, 0.01, 0.02, 0.22, 0.03, 0.30))
    _add_sphere_link(urdf, "massless_marker", "0.0 0.0 0.09", mass=0.0, inertia=(0.0,) * 6, inertial_pos="0.0 0.0 0.11")
    _add_sphere_link(urdf, "implicit_origin", "0.0 0.0 0.09", mass=2.5, inertia=(0.11, 0.01, 0.02, 0.22, 0.03, 0.30))
    _add_sphere_link(urdf, "no_inertial", "0.0 0.0 0.09")
    _add_sphere_link(urdf, "connector", "0.0 0.0 0.09", mass=0.0, inertia=(0.0,) * 6)
    _add_sphere_link(
        urdf, "bob", "0.0 0.0 0.09", mass=1.0, inertia=(1e-3, 0.0, 0.0, 1e-3, 0.0, 1e-3), inertial_pos="0.0 0.0 0.09"
    )
    _add_sphere_link(urdf, "zero_inertia", "0.0 0.0 0.09", mass=2.5, inertia=(0.0,) * 6, inertial_pos="0.0 0.0 0.11")
    _add_sphere_link(urdf, "tip", "0.0 0.0 0.09", mass=1e-5, inertia=(0.0,) * 6)
    # Every sphere sits at the same offset from its own link frame, so that the whole robot rests flat.
    # The revolute axis is aligned with gravity so that neither branch swings on the way down.
    for name, origin in (("implicit_origin", "0.4 0.0 0.0"), ("connector", "-0.4 0.0 0.0")):
        joint = ET.SubElement(urdf, "joint", name=f"{name}_joint", type="continuous")
        ET.SubElement(joint, "origin", xyz=origin, rpy="0.0 0.0 0.0")
        ET.SubElement(joint, "axis", xyz="0.0 0.0 1.0")
        ET.SubElement(joint, "parent", link="base_link")
        ET.SubElement(joint, "child", link=name)
    # Only the four links whose sphere is left at ground level touch it, as a triangle wide enough to stand on.
    for name, parent, origin in (
        ("massless_marker", "base_link", "0.0 0.0 0.3"),
        ("no_inertial", "implicit_origin", "0.0 0.0 0.3"),
        ("bob", "connector", "0.0 0.0 0.3"),
        ("zero_inertia", "connector", "0.0 0.4 0.0"),
        ("tip", "zero_inertia", "0.0 0.0 0.3"),
    ):
        joint = ET.SubElement(urdf, "joint", name=f"{name}_joint", type="fixed")
        ET.SubElement(joint, "origin", xyz=origin, rpy="0.0 0.0 0.0")
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=name)
    return ET.tostring(urdf, encoding="unicode")


@pytest.fixture(scope="session")
def zero_density_marker_mjcf():
    """Generate an MJCF with a free body holding a jointless child body whose geom has a zero density. The two bodies
    share one frame, so the center of mass of the child lies inside its own geometry."""
    mjcf = ET.Element("mujoco", model="zero_density_marker")
    worldbody = ET.SubElement(mjcf, "worldbody")
    hull = ET.SubElement(worldbody, "body", name="hull", pos="0.0 -2.0 0.5")
    ET.SubElement(hull, "freejoint")
    ET.SubElement(hull, "geom", type="box", size="0.1 0.1 0.1")
    marker = ET.SubElement(hull, "body", name="marker")
    ET.SubElement(marker, "geom", type="sphere", size="0.05", density="0")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def implicit_inertial_origin_chain():
    """Generate a URDF with two fixed-jointed links, each authoring an inertia whose origin is omitted."""
    urdf = ET.Element("robot", name="implicit_inertial_origin_chain")
    _add_sphere_link(urdf, "base_link", "0.0 0.0 0.0", mass=2.5, inertia=(0.11, 0.01, 0.02, 0.22, 0.03, 0.30))
    _add_sphere_link(urdf, "tip_link", "0.0 0.0 0.0", mass=1.5, inertia=(0.05, 0.0, 0.01, 0.07, 0.0, 0.09))
    joint = ET.SubElement(urdf, "joint", name="weld", type="fixed")
    ET.SubElement(joint, "parent", link="base_link")
    ET.SubElement(joint, "child", link="tip_link")
    ET.SubElement(joint, "origin", xyz="0.0 0.0 0.3", rpy="0.0 0.0 0.0")
    return ET.tostring(urdf, encoding="unicode")


@pytest.fixture(scope="session")
def aligned_link_frame_urdfs():
    """Generate two fixed-child URDF variants with nontrivial link-local frames, each mounting its child its own way."""
    variants_joint_origin = (((0.31, -0.09, 0.11), (-0.2, 0.15, 0.35)), ((0.27, -0.05, 0.14), (0.1, -0.25, 0.2)))
    variants_inertial = (
        (
            (1.0, (0.1, -0.05, 0.02), (0.0, 0.0, 0.0), (0.04, 0.05, 0.06)),
            (0.5, (0.04, 0.02, -0.03), (0.2, -0.1, 0.3), (0.01, 0.015, 0.02)),
        ),
        (
            (0.8, (-0.06, 0.04, 0.03), (0.0, 0.0, 0.0), (0.03, 0.04, 0.05)),
            (0.4, (-0.03, 0.05, 0.02), (-0.1, 0.25, -0.2), (0.012, 0.016, 0.021)),
        ),
    )
    links_geoms = (
        ("base", ("0.04 -0.02 0.03", "0.2 -0.1 0.3"), ("-0.05 0.03 0.06", "0.4 0.1 -0.2")),
        ("child", ("0.08 0.01 -0.02", "-0.3 0.2 0.1"), ("0.02 -0.06 0.05", "0.1 -0.4 0.3")),
    )
    urdfs = []
    for i_variant, (links_inertial, (joint_pos, joint_rpy)) in enumerate(zip(variants_inertial, variants_joint_origin)):
        urdf = ET.Element("robot", name=f"fixed_child_inertial_frame_{i_variant}")
        for i_link, (link_name, geom_origin, vgeom_origin) in enumerate(links_geoms):
            link = ET.SubElement(urdf, "link", name=link_name)
            for group_tag, (origin_xyz, origin_rpy) in (("collision", geom_origin), ("visual", vgeom_origin)):
                group = ET.SubElement(link, group_tag)
                geometry = ET.SubElement(group, "geometry")
                ET.SubElement(geometry, "box", size="0.3 0.2 0.15")
                ET.SubElement(group, "origin", xyz=origin_xyz, rpy=origin_rpy)

            mass, com, inertial_rpy, inertia = links_inertial[i_link]
            inertial = ET.SubElement(link, "inertial")
            ET.SubElement(inertial, "mass", value=str(mass))
            ET.SubElement(inertial, "origin", xyz=" ".join(map(str, com)), rpy=" ".join(map(str, inertial_rpy)))
            ixx, iyy, izz = inertia
            ET.SubElement(inertial, "inertia", ixx=str(ixx), ixy="0", ixz="0", iyy=str(iyy), iyz="0", izz=str(izz))

        joint = ET.SubElement(urdf, "joint", name="fixed_joint", type="fixed")
        ET.SubElement(joint, "parent", link="base")
        ET.SubElement(joint, "child", link="child")
        ET.SubElement(joint, "origin", xyz=" ".join(map(str, joint_pos)), rpy=" ".join(map(str, joint_rpy)))
        urdfs.append(ET.tostring(urdf, encoding="unicode"))

    return tuple(urdfs)


@pytest.fixture(scope="session")
def double_ball_pendulum():
    mjcf = ET.Element("mujoco", model="double_ball_pendulum")

    default = ET.SubElement(mjcf, "default")
    ET.SubElement(default, "joint", armature="0.1", damping="0.5")

    worldbody = ET.SubElement(mjcf, "worldbody")
    base = ET.SubElement(worldbody, "body", name="base", pos="-0.02 0.0 0.0")
    ET.SubElement(base, "joint", name="joint1", type="ball")
    ET.SubElement(
        base, "geom", name="link1_geom", type="capsule", size="0.02", fromto="0 0 0 0 0 0.5", rgba="0.8 0.2 0.2 1.0"
    )
    link2 = ET.SubElement(base, "body", name="link2", pos="0 0 0.5")
    ET.SubElement(link2, "joint", name="joint2", type="ball")
    ET.SubElement(
        link2, "geom", name="link2_geom", type="capsule", size="0.02", fromto="0 0 0 0 0 0.3", rgba="0.2 0.8 0.2 1.0"
    )
    ee = ET.SubElement(link2, "body", name="end_effector", pos="0 0 0.3")
    ET.SubElement(ee, "geom", name="ee_geom", type="sphere", size="0.02", density="200", rgba="1.0 0.8 0.2 1.0")
    ET.SubElement(
        ee,
        "geom",
        name="marker",
        type="sphere",
        contype="0",
        conaffinity="0",
        size="0.01",
        density="0",
        pos="0 -0.02 0",
        rgba="0.0 0.0 0.0 1.0",
    )

    return mjcf


def _build_hinge_tree(model_name, n_trunk_links, n_branches, n_branch_links):
    mjcf = ET.Element("mujoco", model=model_name)
    ET.SubElement(mjcf, "compiler", angle="radian")
    worldbody = ET.SubElement(mjcf, "worldbody")
    trunk = ET.SubElement(worldbody, "body", name="root", pos="0 0 2")
    ET.SubElement(trunk, "geom", type="sphere", size="0.03", density="500")
    for i_branch in range(-1, n_branches):
        body = trunk
        for i in range(n_trunk_links if i_branch < 0 else n_branch_links):
            pos = f"{0.05 * i_branch} 0 0.1" if i == 0 and i_branch > 0 else "0 0 0.1"
            body = ET.SubElement(body, "body", name=f"l{i_branch}_{i}", pos=pos)
            axis = ("1 0 0", "0 1 0", "0 0 1")[i % 3]
            ET.SubElement(body, "joint", name=f"j{i_branch}_{i}", type="hinge", axis=axis, damping="0.1")
            ET.SubElement(body, "geom", type="capsule", fromto="0 0 0 0 0 0.1", size="0.02", density="500")
        if i_branch < 0:
            trunk = body
    return mjcf


@pytest.fixture(scope="session")
def branched_arm():
    return _build_hinge_tree("branched_arm", n_trunk_links=3, n_branches=4, n_branch_links=8)


@pytest.fixture(scope="session")
def long_branched_chain():
    # Chains of 96 dofs, along which the mass matrix is factored, the branches sharing their first 64 dofs
    return _build_hinge_tree("long_branched_chain", n_trunk_links=64, n_branches=2, n_branch_links=32)


@pytest.fixture(scope="session")
def wide_tree():
    # Single kinematic tree of short chains with enough DOFs that its mass submatrix exceeds GPU shared memory, so the
    # cooperative >shared-cap mass assemble runs - the path whose lower-triangular linear-index inversion must stay
    # exact on GPUs with an imprecise sqrt.
    return _build_hinge_tree("wide_tree", n_trunk_links=8, n_branches=10, n_branch_links=12)


def _build_chains_on_ground(model_name, n_ball_links):
    LENGTH = 0.05
    RADIUS = 0.005
    mjcf = ET.Element("mujoco", model=model_name)
    ET.SubElement(mjcf, "compiler", angle="radian")
    worldbody = ET.SubElement(mjcf, "worldbody")
    ET.SubElement(worldbody, "geom", type="plane", size="0 0 1")
    for name, n_links, pos_y, turn, joint_kwargs in (
        ("ball", n_ball_links, 0.0, 0.0, {"type": "ball"}),
        ("limited", 60, -0.2, 0.0, {"type": "hinge", "axis": "0 0 1", "range": "-0.002 0.002", "frictionloss": "1e-3"}),
        ("ring", 60, 0.2, 2.0 * np.pi / 60, {"type": "hinge", "axis": "0 0 1"}),
    ):
        body = worldbody
        for i in range(n_links):
            pos = f"0 {pos_y} {RADIUS}" if i == 0 else f"{LENGTH} 0 0"
            body = ET.SubElement(body, "body", name=f"{name}_{i}", pos=pos, euler=f"0 0 {turn if i > 0 else 0.0}")
            if i == 0:
                ET.SubElement(body, "freejoint")
            else:
                ET.SubElement(body, "joint", name=f"{name}_joint_{i}", damping="0.001", **joint_kwargs)
            ET.SubElement(body, "geom", type="capsule", fromto=f"0 0 0 {LENGTH} 0 0", size=f"{RADIUS}", mass="0.01")
    equality = ET.SubElement(mjcf, "equality")
    ET.SubElement(equality, "connect", body1="ring_59", body2="ring_0", anchor=f"{LENGTH} 0 0")
    ET.SubElement(equality, "joint", joint1="limited_joint_45", joint2="limited_joint_59", polycoef="0 -1 0 0 0")
    return mjcf


@pytest.fixture(scope="session")
def chains_on_ground():
    # The two chains that the plate couples exceed every bound under which an island uses the dense factor on GPU, while
    # the chain with a joint equality fits all those that are not zero (see coupled_dense_dofs_max)
    return _build_chains_on_ground("chains_on_ground", n_ball_links=100)


@pytest.fixture(scope="session")
def longer_chains_on_ground():
    # A chain of 903 dofs, whose joint-space products do not resolve the links in fp32
    return _build_chains_on_ground("longer_chains_on_ground", n_ball_links=300)


@pytest.fixture(scope="session")
def two_fixed_branches():
    # One entity whose worldbody holds two independent chains, each rigidly attached to the (fixed) world. Their DOFs
    # are kinematically decoupled, so the mass matrix is block-diagonal and must partition into one block per branch.
    mjcf = ET.Element("mujoco", model="two_fixed_branches")
    ET.SubElement(mjcf, "compiler", angle="radian")
    worldbody = ET.SubElement(mjcf, "worldbody")
    for name, x in (("a", 0.0), ("b", 1.0)):
        body = ET.SubElement(worldbody, "body", name=f"{name}root", pos=f"{x} 0 1")
        ET.SubElement(body, "geom", type="capsule", fromto="0 0 0 0 0 0.06", size="0.02", density="500")
        for i in range(4):
            body = ET.SubElement(body, "body", name=f"{name}{i}", pos="0 0 0.06")
            ET.SubElement(body, "joint", name=f"j{name}{i}", type="hinge", axis="0 1 0", damping="0.1")
            ET.SubElement(body, "geom", type="capsule", fromto="0 0 0 0 0 0.06", size="0.02", density="500")
    return mjcf


@pytest.fixture(scope="session")
def hinge_slide():
    mjcf = ET.Element("mujoco", model="hinge_slide")

    default = ET.SubElement(mjcf, "default")
    ET.SubElement(default, "joint", damping="0.01")

    worldbody = ET.SubElement(mjcf, "worldbody")
    base = ET.SubElement(worldbody, "body", name="pendulum", pos="0.15 0.0 0.0")
    ET.SubElement(base, "joint", name="hinge", type="hinge", axis="0 1 0", frictionloss="0.08")
    ET.SubElement(base, "geom", name="geom1", type="capsule", size="0.02", fromto="0.0 0.0 0.0 0.1 0.0 0.0")
    link1 = ET.SubElement(base, "body", name="link1", pos="0.1 0.0 0.0")
    ET.SubElement(link1, "joint", name="slide", type="slide", axis="1 0 0", frictionloss="0.3", stiffness="200.0")
    ET.SubElement(link1, "geom", name="geom2", type="capsule", size="0.015", fromto="-0.1 0.0 0.0 0.1 0.0 0.0")

    return mjcf


@pytest.fixture(scope="session")
def general_actuator():
    """Generate an MJCF model with mixed actuator types: PD, general, motor, and geared PD."""
    mjcf = ET.Element("mujoco", model="general_actuator")
    ET.SubElement(mjcf, "option", timestep="0.01")
    worldbody = ET.SubElement(mjcf, "worldbody")
    body1 = ET.SubElement(worldbody, "body", name="link1", pos="0 0 1")
    ET.SubElement(body1, "joint", name="hinge_pd", type="hinge", axis="0 1 0", damping="0.5")
    ET.SubElement(body1, "geom", type="capsule", size="0.05 0.3", mass="1.0")
    body2 = ET.SubElement(body1, "body", name="link2", pos="0 0 -0.6")
    ET.SubElement(body2, "joint", name="hinge_general", type="hinge", axis="0 1 0", damping="0.3")
    ET.SubElement(body2, "geom", type="capsule", size="0.04 0.2", mass="0.5")
    body3 = ET.SubElement(body2, "body", name="link3", pos="0 0 -0.4")
    ET.SubElement(
        body3, "joint", name="hinge_motor", type="hinge", axis="0 1 0", damping="0.2", actuatorfrcrange="-4 4"
    )
    ET.SubElement(body3, "geom", type="capsule", size="0.03 0.15", mass="0.3")
    body4 = ET.SubElement(body3, "body", name="link4", pos="0 0 -0.3")
    ET.SubElement(body4, "joint", name="hinge_geared", type="hinge", axis="0 1 0", armature="0.05")
    ET.SubElement(body4, "geom", type="capsule", size="0.02 0.1", mass="0.2")
    actuator = ET.SubElement(mjcf, "actuator")
    ET.SubElement(actuator, "position", name="act_pd", joint="hinge_pd", kp="100", kv="2", forcerange="-20 20")
    ET.SubElement(
        actuator,
        "general",
        name="act_general",
        joint="hinge_general",
        gainprm="20 0 0",
        biastype="affine",
        biasprm="0.5 -10 -1",
        forcerange="-3 3",
    )
    ET.SubElement(
        actuator, "motor", name="act_motor", joint="hinge_motor", gear="5", ctrlrange="-1 1", forcerange="6 8"
    )
    ET.SubElement(actuator, "position", name="act_geared", joint="hinge_geared", gear="-2", kp="5", kv="0.2")
    return mjcf


@pytest.fixture(scope="session")
def tendon_actuators():
    """Generate an MJCF model of sliders driven through fixed tendons: one alone, two opposite fingers, and a motor."""
    mjcf = ET.Element("mujoco", model="tendon_actuators")
    ET.SubElement(mjcf, "option", timestep="0.002", gravity="0 0 0")
    worldbody = ET.SubElement(mjcf, "worldbody")
    for i, name in enumerate(("single", "finger_left", "finger_right", "motor")):
        body = ET.SubElement(worldbody, "body", name=name, pos=f"0 {i} 0")
        ET.SubElement(body, "joint", name=name, type="slide", axis="1 0 0")
        ET.SubElement(body, "geom", type="box", size="0.05 0.05 0.05", mass="1.0")
    tendon = ET.SubElement(mjcf, "tendon")
    for name, coefs in (
        ("tendon_single", {"single": "-0.5"}),
        ("tendon_fingers", {"finger_left": "0.5", "finger_right": "-0.5"}),
        ("tendon_motor", {"motor": "-2"}),
    ):
        fixed = ET.SubElement(tendon, "fixed", name=name)
        for joint_name, coef in coefs.items():
            ET.SubElement(fixed, "joint", joint=joint_name, coef=coef)
    actuator = ET.SubElement(mjcf, "actuator")
    ET.SubElement(actuator, "position", tendon="tendon_single", gear="3", kp="100", kv="10")
    ET.SubElement(
        actuator,
        "general",
        tendon="tendon_fingers",
        gear="3",
        gainprm="80",
        biastype="affine",
        biasprm="0.5 -100 -10",
        forcerange="-4 1",
    )
    ET.SubElement(actuator, "motor", tendon="tendon_motor", ctrlrange="-1 2")
    return mjcf


@pytest.fixture(scope="session")
def compound_joint():
    mjcf = ET.Element("mujoco", model="compound_joint")
    ET.SubElement(mjcf, "compiler", angle="radian")
    ET.SubElement(mjcf, "option", gravity="0 0 0")
    worldbody = ET.SubElement(mjcf, "worldbody")
    seg1 = ET.SubElement(worldbody, "body", name="seg1", pos="0 0 0")
    ET.SubElement(seg1, "joint", name="j_x", type="hinge", axis="1 0 0")
    ET.SubElement(seg1, "joint", name="j_y", type="hinge", axis="0 1 0")
    ET.SubElement(seg1, "geom", type="capsule", size="0.02", fromto="0 0 0 0 0 0.4")
    seg2 = ET.SubElement(seg1, "body", name="seg2", pos="0 0 0.4")
    ET.SubElement(seg2, "joint", name="j_z", type="hinge", axis="0 0 1")
    ET.SubElement(seg2, "geom", type="capsule", size="0.02", fromto="0 0 0 0 0 0.4")
    return mjcf


@pytest.fixture(scope="session")
def slide_and_ball_joints():
    """Generate an MJCF model of two pendulums moving through a slide and a ball joint each, in either order.

    Every joint carries a spring.
    """
    mjcf = ET.Element("mujoco", model="slide_and_ball_joints")
    worldbody = ET.SubElement(mjcf, "worldbody")
    for name, pos, joints_type in (
        ("slide_ball", "0 0 1", ("slide", "ball")),
        ("ball_slide", "1 0 1", ("ball", "slide")),
    ):
        body = ET.SubElement(worldbody, "body", name=name, pos=pos)
        for joint_type in joints_type:
            stiffness = {"slide": "30", "ball": "1"}[joint_type]
            ET.SubElement(
                body, "joint", name=f"{name}_{joint_type}", type=joint_type, axis="0.3 -0.2 1", stiffness=stiffness
            )
        ET.SubElement(
            body, "geom", type="capsule", size="0.02", fromto="0 0 0 0.1 0.05 -0.3", contype="0", conaffinity="0"
        )
    return mjcf


@pytest.fixture(scope="session")
def depth_first_tree_mjcf():
    # A kinematic tree where breadth-first and depth-first orderings differ: root A has a child A1, and a sibling root
    # B has none, so depth-first visits A, A1, B (A's subtree contiguous) while breadth-first would give A, B, A1.
    mjcf = ET.Element("mujoco", model="depth_first_tree")
    worldbody = ET.SubElement(mjcf, "worldbody")
    a = ET.SubElement(worldbody, "body", name="A", pos="0 0 1")
    ET.SubElement(a, "freejoint")
    ET.SubElement(a, "geom", type="box", size="0.05 0.05 0.05")
    a1 = ET.SubElement(a, "body", name="A1", pos="0.15 0 0")
    ET.SubElement(a1, "joint", type="hinge", axis="0 0 1")
    ET.SubElement(a1, "geom", type="box", size="0.05 0.05 0.05")
    b = ET.SubElement(worldbody, "body", name="B", pos="1 0 1")
    ET.SubElement(b, "freejoint")
    ET.SubElement(b, "geom", type="box", size="0.05 0.05 0.05")
    return mjcf


@pytest.fixture(scope="session")
def depth_first_tree_urdf():
    # Same shape as depth_first_tree_mjcf but single-rooted (URDF): base -> {A, B}, A -> A1.
    robot = ET.Element("robot", name="depth_first_tree")
    for name in ("base", "A", "A1", "B"):
        link = ET.SubElement(robot, "link", name=name)
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "mass", value="1.0")
        ET.SubElement(inertial, "inertia", ixx="0.01", iyy="0.01", izz="0.01", ixy="0", ixz="0", iyz="0")
        collision = ET.SubElement(link, "collision")
        ET.SubElement(ET.SubElement(collision, "geometry"), "box", size="0.1 0.1 0.1")
    for joint_name, parent, child in (("j_A", "base", "A"), ("j_A1", "A", "A1"), ("j_B", "base", "B")):
        joint = ET.SubElement(robot, "joint", name=joint_name, type="revolute")
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=child)
        ET.SubElement(joint, "origin", xyz="0 0 0.2")
        ET.SubElement(joint, "axis", xyz="0 0 1")
        ET.SubElement(joint, "limit", lower="-1", upper="1", effort="10", velocity="10")
    return robot


def _build_primitive_pair_mjcf(prim_type, radius, length, offset, name=None):
    """Generate an MJCF model of two primitives attached to a single free body."""
    mjcf = ET.Element("mujoco", model=name or f"{prim_type}_pair")
    body = ET.SubElement(ET.SubElement(mjcf, "worldbody"), "body")
    for sign in (-0.5, 0.5):
        cx, cy, cz = sign * offset[0], sign * offset[1], sign * offset[2]
        if prim_type == "sphere":
            ET.SubElement(
                body,
                "geom",
                type="sphere",
                pos=f"{cx} {cy} {cz}",
                size=str(radius),
            )
        else:
            ET.SubElement(
                body,
                "geom",
                type=prim_type,
                fromto=f"{cx - 0.5 * length} {cy} {cz} {cx + 0.5 * length} {cy} {cz}",
                size=str(radius),
            )
    ET.SubElement(body, "joint", type="free")
    return mjcf


@pytest.fixture(scope="session")
def side_by_side_capsules():
    return _build_primitive_pair_mjcf("capsule", radius=0.0025, length=0.02, offset=(0.0, 0.0025, 0.0))


@pytest.fixture(scope="session")
def collinear_capsules():
    return _build_primitive_pair_mjcf("capsule", radius=0.0025, length=0.02, offset=(0.02, 0.0, 0.0))


@pytest.fixture(scope="session")
def side_by_side_cylinders():
    return _build_primitive_pair_mjcf("cylinder", radius=0.0025, length=0.02, offset=(0.0, 0.0025, 0.0))


@pytest.fixture(scope="session")
def collinear_cylinders():
    return _build_primitive_pair_mjcf("cylinder", radius=0.0025, length=0.02, offset=(0.02, 0.0, 0.0))


@pytest.fixture(scope="session")
def collinear_spheres():
    return _build_primitive_pair_mjcf("sphere", radius=0.0025, length=0.0, offset=(0.005, 0.0, 0.0))


@pytest.fixture(scope="session")
def box_freejoint_offset():
    mjcf = ET.Element("mujoco", model="test_freejoint")
    worldbody = ET.SubElement(mjcf, "worldbody")

    base_body = ET.SubElement(worldbody, "body", name="base", pos="0 0 1.0", quat="1.0 0 0 1.0")
    ET.SubElement(base_body, "freejoint", name="root")
    ET.SubElement(base_body, "inertial", pos="0 0 0", mass="1.0", diaginertia="0.01 0.01 0.01")
    ET.SubElement(base_body, "geom", type="box", size="0.05 0.05 0.05")

    child_body = ET.SubElement(base_body, "body", name="child", pos="0 0 0.1")
    ET.SubElement(child_body, "inertial", pos="0 0 0", mass="0.5", diaginertia="0.001 0.001 0.001")
    ET.SubElement(child_body, "joint", name="joint1", type="hinge", axis="0 1 0")
    ET.SubElement(child_body, "geom", type="box", size="0.03 0.03 0.05")

    return mjcf


@pytest.fixture(scope="session")
def freeflyer_mjcf():
    mjcf = ET.Element("mujoco", model="freeflyer")
    default = ET.SubElement(mjcf, "default")
    default_authored = ET.SubElement(default, "default", {"class": "authored"})
    ET.SubElement(default_authored, "joint", armature="0.0002")
    worldbody = ET.SubElement(mjcf, "worldbody")
    body = ET.SubElement(worldbody, "body", name="base", pos="0 0 1")
    ET.SubElement(body, "joint", type="free")
    ET.SubElement(body, "inertial", pos="0 0 0", mass="1.0", diaginertia="0.01 0.01 0.01")
    ET.SubElement(body, "geom", type="sphere", size="0.05")
    child = ET.SubElement(body, "body", name="child", pos="0 0 0.1")
    ET.SubElement(child, "joint", type="hinge", axis="0 1 0")
    ET.SubElement(child, "inertial", pos="0 0 0", mass="0.5", diaginertia="0.001 0.001 0.001")
    ET.SubElement(child, "geom", type="sphere", size="0.02")
    grandchild = ET.SubElement(child, "body", name="grandchild", pos="0 0 0.1")
    ET.SubElement(grandchild, "joint", type="slide", axis="1 0 0", armature="42.0")
    ET.SubElement(grandchild, "inertial", pos="0 0 0", mass="0.1", diaginertia="0.0001 0.0001 0.0001")
    ET.SubElement(grandchild, "geom", type="sphere", size="0.01")
    greatgrandchild = ET.SubElement(grandchild, "body", name="greatgrandchild", pos="0 0 0.1")
    ET.SubElement(greatgrandchild, "joint", {"type": "slide", "axis": "0 1 0", "class": "authored"})
    ET.SubElement(greatgrandchild, "inertial", pos="0 0 0", mass="0.1", diaginertia="0.0001 0.0001 0.0001")
    ET.SubElement(greatgrandchild, "geom", type="sphere", size="0.01")
    return mjcf


@pytest.fixture(scope="session")
def trees_and_slider_mjcf():
    """Generate an MJCF model of four kinematic trees, none of whose poses, anchors, axes or references is a default.

    The first two trees are a free body with a hinged child, the second hinge with an authored armature. The third is a
    body sliding on the world with an authored armature. The fourth chains every other joint type from a free body: a
    ball joint, then a body moving through a hinge and a slide together, then a welded body, then a hinge, the free body
    branching into a sliding body too. Its hinge and slide moving a body alone carry an authored armature.
    """
    mjcf = ET.Element("mujoco", model="trees_and_slider")
    ET.SubElement(mjcf, "compiler", angle="degree")
    worldbody = ET.SubElement(mjcf, "worldbody")
    for name, pos, joint_attrs in (("tree_a", "0.1 -0.1 1", {}), ("tree_b", "1 0.1 1.1", {"armature": "0.3"})):
        body = ET.SubElement(worldbody, "body", name=name, pos=pos, euler="10 -20 30")
        ET.SubElement(body, "joint", type="free")
        ET.SubElement(body, "inertial", pos="0 0 0", mass="1.0", diaginertia="0.01 0.01 0.01")
        ET.SubElement(body, "geom", type="sphere", size="0.05", pos="0.01 -0.02 0.01")
        child = ET.SubElement(body, "body", name=f"{name}_child", pos="0.02 0.01 0.1", euler="-15 5 25")
        ET.SubElement(child, "joint", type="hinge", axis="0.2 1 0.3", pos="0.01 0.02 -0.01", ref="20", **joint_attrs)
        ET.SubElement(child, "inertial", pos="0 0 0", mass="0.5", diaginertia="0.001 0.001 0.001")
        ET.SubElement(child, "geom", type="sphere", size="0.02", pos="0.02 0.01 -0.01")
    slider = ET.SubElement(worldbody, "body", name="slider", pos="2 0.1 1", euler="5 -8 12")
    ET.SubElement(slider, "joint", type="slide", axis="1 0.2 -0.3", pos="0.01 0.02 0.03", ref="0.05", armature="0.3")
    ET.SubElement(slider, "inertial", pos="0 0 0", mass="1.0", diaginertia="0.01 0.01 0.01")
    ET.SubElement(slider, "geom", type="sphere", size="0.05", pos="-0.01 0.02 0.01")
    base = ET.SubElement(worldbody, "body", name="chain_base", pos="3 -0.2 0.8", euler="10 -20 30")
    ET.SubElement(base, "freejoint")
    ET.SubElement(base, "geom", type="box", size="0.1 0.05 0.03", pos="0.02 0.01 -0.03", euler="5 -8 15")
    ball = ET.SubElement(base, "body", name="chain_ball", pos="0.15 0.02 0.05", euler="-12 30 7")
    ET.SubElement(ball, "joint", type="ball", axis="0.2 0.3 0.9", pos="-0.03 0.01 0.02")
    ET.SubElement(ball, "geom", type="capsule", size="0.02 0.05", pos="0.06 -0.01 0.02", euler="3 90 -6")
    multi = ET.SubElement(ball, "body", name="chain_multi", pos="0.12 -0.03 0.01", euler="15 9 -10")
    ET.SubElement(multi, "joint", type="hinge", axis="0.3 -0.5 0.8", pos="0.02 0.03 -0.01", ref="25")
    ET.SubElement(multi, "joint", type="slide", axis="-0.6 0.2 0.4", pos="0.01 -0.02 0.03", ref="0.07")
    ET.SubElement(multi, "geom", type="sphere", size="0.03", pos="0.04 -0.02 0.01", euler="20 -15 35")
    welded = ET.SubElement(multi, "body", name="chain_welded", pos="0.08 0.02 -0.01", euler="6 -40 20")
    ET.SubElement(welded, "geom", type="box", size="0.02 0.02 0.02", pos="0.01 0.03 -0.02", euler="-25 10 5")
    tip = ET.SubElement(welded, "body", name="chain_tip", pos="0.05 -0.01 0.02", euler="-18 4 27")
    ET.SubElement(tip, "joint", type="hinge", axis="1 1 0.3", pos="0.01 0.02 -0.02", ref="-35", armature="0.3")
    ET.SubElement(tip, "geom", type="cylinder", size="0.01 0.04", pos="0.01 0.02 0.03", euler="90 -12 8")
    side = ET.SubElement(base, "body", name="chain_side", pos="-0.12 0.04 0.02", euler="7 -11 45")
    ET.SubElement(side, "joint", type="slide", axis="0.1 0.6 0.8", pos="0.02 0.01 -0.01", ref="-0.05", armature="0.3")
    ET.SubElement(side, "geom", type="box", size="0.03 0.02 0.01", pos="0.01 0.02 -0.01", euler="12 -9 4")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def welded_to_world_mjcf():
    """Generate an MJCF model of bodies welded to the world, which stays a link: a body, and a body carrying another."""
    mjcf = ET.Element("mujoco", model="welded_to_world")
    ET.SubElement(mjcf, "compiler", angle="degree")
    worldbody = ET.SubElement(mjcf, "worldbody")
    welded = ET.SubElement(worldbody, "body", name="welded", pos="-1 0.5 0.4", euler="15 -25 40")
    ET.SubElement(welded, "geom", type="box", size="0.03 0.02 0.04", pos="0.01 -0.02 0.01")
    base = ET.SubElement(worldbody, "body", name="welded_base", pos="-0.8 0.9 0.3", euler="5 30 -15")
    ET.SubElement(base, "geom", type="box", size="0.02 0.02 0.02", pos="0.01 0.01 0.01")
    child = ET.SubElement(base, "body", name="welded_child", pos="0.05 -0.02 0.03", euler="-20 10 35")
    ET.SubElement(child, "geom", type="capsule", size="0.01 0.03", pos="0.01 0.02 -0.01", euler="90 0 0")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def freeflyer_urdf():
    robot = ET.Element("robot", name="freeflyer")
    ET.SubElement(robot, "link", name="world")
    base_link = ET.SubElement(robot, "link", name="base_link")
    inertial = ET.SubElement(base_link, "inertial")
    ET.SubElement(inertial, "origin", rpy="0 0 0", xyz="0 0 0")
    ET.SubElement(inertial, "mass", value="1.0")
    ET.SubElement(inertial, "inertia", ixx="0.01", ixy="0", ixz="0", iyy="0.01", iyz="0", izz="0.01")
    collision = ET.SubElement(base_link, "collision")
    ET.SubElement(ET.SubElement(collision, "geometry"), "sphere", radius="0.05")
    root_joint = ET.SubElement(robot, "joint", name="root", type="floating")
    ET.SubElement(root_joint, "parent", link="world")
    ET.SubElement(root_joint, "child", link="base_link")
    child_link = ET.SubElement(robot, "link", name="child_link")
    child_inertial = ET.SubElement(child_link, "inertial")
    ET.SubElement(child_inertial, "origin", rpy="0 0 0", xyz="0 0 0")
    ET.SubElement(child_inertial, "mass", value="0.5")
    ET.SubElement(child_inertial, "inertia", ixx="0.001", ixy="0", ixz="0", iyy="0.001", iyz="0", izz="0.001")
    child_collision = ET.SubElement(child_link, "collision")
    ET.SubElement(ET.SubElement(child_collision, "geometry"), "sphere", radius="0.02")
    arm_joint = ET.SubElement(robot, "joint", name="arm", type="revolute")
    ET.SubElement(arm_joint, "parent", link="base_link")
    ET.SubElement(arm_joint, "child", link="child_link")
    ET.SubElement(arm_joint, "origin", rpy="0 0 0", xyz="0 0 0.1")
    ET.SubElement(arm_joint, "axis", xyz="0 1 0")
    ET.SubElement(arm_joint, "limit", lower="-3.14", upper="3.14", effort="10", velocity="10")
    return robot


@pytest.fixture
def xacro_robot(tmp_path):
    """Generate a XACRO file with a two-link chain using macros, properties, overridable args, and a mesh geometry."""
    XACRO_NS = "http://www.ros.org/wiki/xacro"
    ET.register_namespace("xacro", XACRO_NS)

    # Symlink a mesh file into the tmp directory so the xacro can reference it with a relative path
    mesh_src = get_asset_path("meshes/sphere.obj")
    mesh_dir = tmp_path / "meshes"
    mesh_dir.mkdir()
    (mesh_dir / "sphere.obj").symlink_to(mesh_src)

    robot = ET.Element("robot", name="xacro_chain")

    # Overridable args with defaults
    ET.SubElement(robot, f"{{{XACRO_NS}}}arg", name="link_mass", default="1.0")
    ET.SubElement(robot, f"{{{XACRO_NS}}}arg", name="link_length", default="0.4")

    # Properties derived from args
    ET.SubElement(robot, f"{{{XACRO_NS}}}property", name="mass", value="$(arg link_mass)")
    ET.SubElement(robot, f"{{{XACRO_NS}}}property", name="length", value="$(arg link_length)")
    ET.SubElement(robot, f"{{{XACRO_NS}}}property", name="radius", value="0.05")

    # Macro for a cylindrical link with inertial
    macro = ET.SubElement(robot, f"{{{XACRO_NS}}}macro", name="cyl_link", params="name")
    link = ET.SubElement(macro, "link", name="${name}")
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "mass", value="${mass}")
    ET.SubElement(inertial, "inertia", ixx="0.01", ixy="0", ixz="0", iyy="0.01", iyz="0", izz="0.001")
    visual = ET.SubElement(link, "visual")
    ET.SubElement(ET.SubElement(visual, "geometry"), "cylinder", radius="${radius}", length="${length}")
    collision = ET.SubElement(link, "collision")
    ET.SubElement(ET.SubElement(collision, "geometry"), "cylinder", radius="${radius}", length="${length}")

    # Macro for a mesh link (uses relative path)
    mesh_macro = ET.SubElement(robot, f"{{{XACRO_NS}}}macro", name="mesh_link", params="name")
    mesh_link = ET.SubElement(mesh_macro, "link", name="${name}")
    mesh_inertial = ET.SubElement(mesh_link, "inertial")
    ET.SubElement(mesh_inertial, "mass", value="${mass}")
    ET.SubElement(mesh_inertial, "inertia", ixx="0.01", ixy="0", ixz="0", iyy="0.01", iyz="0", izz="0.001")
    for tag in ("visual", "collision"):
        group = ET.SubElement(mesh_link, tag)
        ET.SubElement(ET.SubElement(group, "geometry"), "mesh", filename="meshes/sphere.obj", scale="0.05 0.05 0.05")

    # Instantiate: two cylinder links + one mesh link
    ET.SubElement(robot, f"{{{XACRO_NS}}}cyl_link", name="base_link")
    ET.SubElement(robot, f"{{{XACRO_NS}}}cyl_link", name="child_link")
    ET.SubElement(robot, f"{{{XACRO_NS}}}mesh_link", name="mesh_link")

    # Revolute joint: base_link -> child_link
    joint = ET.SubElement(robot, "joint", name="joint_0", type="revolute")
    ET.SubElement(joint, "parent", link="base_link")
    ET.SubElement(joint, "child", link="child_link")
    ET.SubElement(joint, "origin", xyz="0 0 ${length}")
    ET.SubElement(joint, "axis", xyz="0 1 0")
    ET.SubElement(joint, "limit", lower="-1.57", upper="1.57", effort="100", velocity="1")

    # Fixed joint: child_link -> mesh_link
    joint2 = ET.SubElement(robot, "joint", name="joint_1", type="fixed")
    ET.SubElement(joint2, "parent", link="child_link")
    ET.SubElement(joint2, "child", link="mesh_link")
    ET.SubElement(joint2, "origin", xyz="0 0 ${length}")

    file_path = str(tmp_path / "two_link.urdf.xacro")
    ET.ElementTree(robot).write(file_path, encoding="utf-8", xml_declaration=True)
    return file_path


@pytest.fixture(scope="session")
def merged_arm_hand_models():
    """MJCF models built from shared fragments so the merged entities are kinematically identical to the single
    equivalent entity by construction: an arm (fixed base -> a1 -> a2 -> tip, hinges about z, links along +x so the
    neutral tip frame is identity) and a branching hand (palm + 4 fingers x 3 hinges = 12 DOFs).

    Returns (monolith, arm_only, arm_free_box_last, arm_free_box_first, hand_only): the monolith splices three hands
    rigidly - one under the tip, one chained under the first hand's palm, and one under a2 (a second branch of the
    same tree) - declared in that depth-first order so its DOF layout matches attaching three hand entities in the
    same creation order, each with an identity offset (child morph pos 0 == coincident with the parent link). The
    arm_free_box variants additionally declare a free body after or before the arm, making it a two-tree entity.
    """

    def _finger(parent, name, y):
        b0 = ET.SubElement(parent, "body", name=f"{name}_0", pos=f"0.05 {y} 0")
        ET.SubElement(b0, "joint", name=f"{name}_j0", type="hinge", axis="0 1 0", pos="0 0 0")
        ET.SubElement(b0, "geom", type="box", size="0.02 0.008 0.008", mass="0.05")
        b1 = ET.SubElement(b0, "body", name=f"{name}_1", pos="0.04 0 0")
        ET.SubElement(b1, "joint", name=f"{name}_j1", type="hinge", axis="0 1 0", pos="0 0 0")
        ET.SubElement(b1, "geom", type="box", size="0.02 0.008 0.008", mass="0.04")
        b2 = ET.SubElement(b1, "body", name=f"{name}_2", pos="0.04 0 0")
        ET.SubElement(b2, "joint", name=f"{name}_j2", type="hinge", axis="0 1 0", pos="0 0 0")
        ET.SubElement(b2, "geom", type="box", size="0.02 0.008 0.008", mass="0.03")

    def _palm(parent, is_root, prefix=""):
        palm = ET.SubElement(parent, "body", name=f"{prefix}palm", pos="0 0 0")
        if is_root:
            ET.SubElement(palm, "freejoint")
        ET.SubElement(palm, "geom", type="box", size="0.03 0.05 0.02", mass="0.2")
        for i, y in enumerate((-0.03, -0.01, 0.01, 0.03)):
            _finger(palm, f"{prefix}f{i}", y)
        return palm

    def _arm_tip(worldbody):
        base = ET.SubElement(worldbody, "body", name="base", pos="0 0 0.5")
        ET.SubElement(base, "geom", type="capsule", fromto="0 0 0 0.2 0 0", size="0.03", mass="1.0")
        a2 = ET.SubElement(base, "body", name="a2", pos="0.2 0 0")
        ET.SubElement(a2, "joint", name="a1", type="hinge", axis="0 0 1", pos="0 0 0")
        ET.SubElement(a2, "geom", type="capsule", fromto="0 0 0 0.2 0 0", size="0.03", mass="1.0")
        tip = ET.SubElement(a2, "body", name="tip", pos="0.2 0 0")
        ET.SubElement(tip, "joint", name="a2", type="hinge", axis="0 0 1", pos="0 0 0")
        ET.SubElement(tip, "geom", type="capsule", fromto="0 0 0 0.02 0 0", size="0.02", mass="0.2")
        return a2, tip

    def _free_box(worldbody):
        box = ET.SubElement(worldbody, "body", name="freebox", pos="0 2 1")
        ET.SubElement(box, "freejoint")
        ET.SubElement(box, "geom", type="box", size="0.05 0.05 0.05", mass="0.2")

    def _arm_model(free_box_position):
        mjcf = ET.Element("mujoco")
        wb = ET.SubElement(mjcf, "worldbody")
        if free_box_position == "first":
            _free_box(wb)
        _arm_tip(wb)
        if free_box_position == "last":
            _free_box(wb)
        return ET.tostring(mjcf, encoding="unicode")

    mono_mjcf = ET.Element("mujoco")
    mono_a2, mono_tip = _arm_tip(ET.SubElement(mono_mjcf, "worldbody"))
    mono_h1_palm = _palm(mono_tip, is_root=False, prefix="h1_")
    _palm(mono_h1_palm, is_root=False, prefix="h3_")
    _palm(mono_a2, is_root=False, prefix="h2_")

    hand_mjcf = ET.Element("mujoco")
    _palm(ET.SubElement(hand_mjcf, "worldbody"), is_root=True)
    return (
        ET.tostring(mono_mjcf, encoding="unicode"),
        _arm_model(free_box_position=None),
        _arm_model(free_box_position="last"),
        _arm_model(free_box_position="first"),
        ET.tostring(hand_mjcf, encoding="unicode"),
    )


@pytest.fixture(scope="session")
def merged_overlapping_models():
    """An arm (fixed base -> a2 -> tip) and a floating-base hand whose palm geom, once attached to the tip, overlaps
    the arm's a2 link (which is NOT adjacent to the palm) in the neutral configuration.

    Returns (arm, hand). Used to check that self-collision / neutral-overlap masking spans the attach merge boundary.
    """
    arm = ET.Element("mujoco")
    wb = ET.SubElement(arm, "worldbody")
    base = ET.SubElement(wb, "body", name="base", pos="0 0 0.5")
    ET.SubElement(base, "geom", type="capsule", fromto="0 0 0 0.2 0 0", size="0.03", mass="1.0")
    a2 = ET.SubElement(base, "body", name="a2", pos="0.2 0 0")
    ET.SubElement(a2, "joint", name="a1", type="hinge", axis="0 0 1")
    ET.SubElement(a2, "geom", type="capsule", fromto="0 0 0 0.2 0 0", size="0.03", mass="1.0")
    tip = ET.SubElement(a2, "body", name="tip", pos="0.2 0 0")
    ET.SubElement(tip, "joint", name="a2", type="hinge", axis="0 0 1")
    ET.SubElement(tip, "geom", type="capsule", fromto="0 0 0 0.02 0 0", size="0.02", mass="0.2")

    hand = ET.Element("mujoco")
    palm = ET.SubElement(ET.SubElement(hand, "worldbody"), "body", name="palm", pos="0 0 0")
    ET.SubElement(palm, "freejoint")
    # Long box reaching back from the tip over the (non-adjacent) a2 link.
    ET.SubElement(palm, "geom", type="box", size="0.15 0.03 0.03", pos="-0.1 0 0", mass="0.2")
    return ET.tostring(arm, encoding="unicode"), ET.tostring(hand, encoding="unicode")


@pytest.fixture(scope="session")
def spring_double_pendulum():
    """Generate an MJCF model for an undamped two-link arm whose hinges are held by stiff springs.

    Its mass matrix depends on the elbow angle, so the arm only conserves energy if the kinetic term is evaluated at
    the current configuration, and the springs store a share of the energy large enough to dominate rounding.
    """
    mjcf = ET.Element("mujoco")
    upper = ET.SubElement(ET.SubElement(mjcf, "worldbody"), "body", name="arm_upper", pos="0.25 0.5 0.8")
    ET.SubElement(upper, "joint", name="shoulder", type="hinge", axis="0 1 0", stiffness="20.0", damping="0")
    ET.SubElement(upper, "geom", type="capsule", fromto="0 0 0 0.2 0 0", size="0.02", density="1000")
    lower = ET.SubElement(upper, "body", name="arm_lower", pos="0.2 0 0")
    ET.SubElement(lower, "joint", name="elbow", type="hinge", axis="0 1 0", stiffness="20.0", damping="0")
    ET.SubElement(lower, "geom", type="capsule", fromto="0 0 0 0.2 0 0", size="0.02", density="1000")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture(scope="session")
def damped_flap():
    """Generate an MJCF model holding a 10 g flap of 1e-6 kg m^2 inertia on a damped hinge, 2 cm above the ground
    plane, so that a light body hits the ground from inside a kinematic tree going through the implicit damping pass."""
    mjcf = ET.Element("mujoco")
    worldbody = ET.SubElement(mjcf, "worldbody")
    ET.SubElement(worldbody, "geom", type="plane", size="2 2 0.1")
    flap = ET.SubElement(worldbody, "body", name="flap", pos="0 0 0.03")
    ET.SubElement(flap, "joint", name="hinge", type="hinge", axis="0 1 0", damping="1e-3")
    ET.SubElement(flap, "inertial", pos="0.05 0 0", mass="0.01", diaginertia="1e-6 1e-6 1e-6")
    ET.SubElement(flap, "geom", type="box", pos="0.05 0 0", size="0.04 0.01 0.01", condim="6", friction="1 0.01 0.01")
    return mjcf


@pytest.fixture(scope="session")
def resting_light_stick():
    """Generate an MJCF model of a 10 g flat stick of 1e-6 kg m^2 inertia lying at ground level, with torsional and
    rolling friction."""
    mjcf = ET.Element("mujoco")
    stick = ET.SubElement(ET.SubElement(mjcf, "worldbody"), "body", name="stick", pos="0 0 0.0071")
    ET.SubElement(stick, "freejoint")
    ET.SubElement(stick, "inertial", pos="0 0 0", mass="0.01", diaginertia="1.4e-6 2.0e-6 1.7e-6")
    ET.SubElement(stick, "geom", type="box", size="0.04 0.0116 0.007", condim="6", friction="1 0.01 0.01")
    return mjcf


@pytest.fixture(scope="session")
def damped_pendulum_and_tilted_light_capsule():
    """Generate an MJCF model holding a damped pendulum and a 10 g capsule of 1e-6 kg m^2 inertia lying on the ground
    with a slight tilt, so that it touches at one end first and rocks onto its length.

    The capsule carries torsional and rolling friction and a stiff contact, and the joint damping puts the whole entity,
    capsule included, through the implicit damping pass."""
    mjcf = ET.Element("mujoco")
    worldbody = ET.SubElement(mjcf, "worldbody")
    arm = ET.SubElement(worldbody, "body", name="arm", pos="1.0 0 0.5")
    ET.SubElement(arm, "joint", name="shoulder", type="hinge", axis="0 1 0", damping="0.5")
    ET.SubElement(arm, "geom", type="capsule", fromto="0 0 0 0.3 0 0", size="0.02", density="1000")
    capsule = ET.SubElement(worldbody, "body", name="capsule", pos="0 0 0.00701", quat="0.9939 -0.0052 0.0033 0.1102")
    ET.SubElement(capsule, "freejoint")
    ET.SubElement(capsule, "inertial", pos="0 0 0", mass="0.01", diaginertia="1.7e-6 1.6e-6 1.0e-6")
    ET.SubElement(
        capsule,
        "geom",
        type="capsule",
        fromto="-0.033 0 0 0.033 0 0",
        size="0.007",
        condim="6",
        friction="1.0 0.01 0.01",
        solref="0.004 1",
    )
    return mjcf


@pytest.fixture(scope="session")
def stiff_contact_chain():
    """Generate an MJCF model of a 16-DOF hinge chain carrying a heavy flat tip box over a stiff-contact plane."""
    N_JOINTS = 16
    mjcf = ET.Element("mujoco")
    parent = ET.SubElement(mjcf, "worldbody")
    ET.SubElement(
        parent,
        "geom",
        type="plane",
        size="6 6 0.1",
        condim="4",
        friction="0.4 0.005 0.0001",
        solref="0.002 1.0",
        solimp="0.95 0.99 0.001 0.5 2.0",
    )
    for i in range(N_JOINTS):
        axis = ("0 1 0", "1 0 0", "0 0 1")[i % 3]
        pos = "0 0 0.03" if i == 0 else "0.3 0 0"
        mass = 10.0 if i == N_JOINTS - 1 else 0.1
        inertia = mass * 0.0075
        body = ET.SubElement(parent, "body", name=f"link_{i}", pos=pos)
        ET.SubElement(body, "joint", name=f"joint_{i}", type="hinge", axis=axis)
        if i < N_JOINTS - 1:
            ET.SubElement(
                body, "inertial", pos="0.15 0 0", mass=f"{mass}", diaginertia=f"{inertia} {inertia} {inertia}"
            )
            ET.SubElement(
                body, "geom", type="capsule", fromto="0 0 0 0.3 0 0", size="0.02", contype="0", conaffinity="0"
            )
        else:
            ET.SubElement(body, "inertial", pos="0 0 0", mass=f"{mass}", diaginertia=f"{inertia} {inertia} {inertia}")
            ET.SubElement(
                body,
                "geom",
                type="box",
                pos="0 0 0",
                size="0.15 0.15 0.032",
                condim="4",
                friction="0.4 0.005 0.0001",
                solref="0.002 1.0",
                solimp="0.95 0.99 0.001 0.5 2.0",
            )
        parent = body
    return mjcf


def _build_chain_impact(n_lower, n_upper, *, is_forked=False):
    mjcf = ET.Element("mujoco")
    defaults = ET.SubElement(mjcf, "default")
    ET.SubElement(defaults, "geom", friction="1 0 0", condim="3", solimp="0.9999 0.9999 0.001 0.5 2")
    world = ET.SubElement(mjcf, "worldbody")
    ET.SubElement(world, "geom", type="plane", size="0 0 1")
    # Either two chains cross or a single free bar lands across the two tips of a fork
    x = -0.02 * n_lower - (0.08 if is_forked else 0.0)
    lower = (f"{x} -0.075 0.0055", "0.02 0 0", n_lower)
    if is_forked:
        upper = ("-0.075 -0.105 0.0165", "0 0.06 0", n_upper)
    else:
        upper = (f"-0.075 {-0.02 * n_upper} 0.0165", "0 0.02 0", n_upper)
    for root, offset, n_links in (lower, upper):
        body = world
        for i in range(n_links):
            body = ET.SubElement(body, "body", pos=root if i == 0 else offset)
            if i == 0:
                ET.SubElement(body, "freejoint")
            else:
                ET.SubElement(body, "joint", type="ball", damping="0.001")
            ET.SubElement(body, "geom", type="capsule", fromto=f"0 0 0 {offset}", size="0.005", mass="0.004")
        if is_forked and n_links > 1:
            for y in (-0.015, 0.015):
                tip = ET.SubElement(body, "body", pos=f"0.02 {y} 0")
                ET.SubElement(tip, "joint", type="ball", damping="0.001")
                ET.SubElement(tip, "geom", type="capsule", fromto="0 0 0 0.02 0 0", size="0.005", mass="0.004")
    return mjcf


@pytest.fixture(scope="session")
def crossed_chains():
    return _build_chain_impact(12, 12)


@pytest.fixture(scope="session")
def long_crossed_chains():
    # A 60-dof chain and a 36-dof chain put the impact at the former 96-dof dense fallback boundary
    return _build_chain_impact(19, 11)


@pytest.fixture(scope="session")
def forked_chain():
    return _build_chain_impact(18, 1, is_forked=True)


@pytest.fixture(scope="session")
def neutral_self_collision_cases(asset_tmp_path):
    outer_mesh = trimesh.creation.box(extents=(0.4, 0.4, 0.4))
    inner_mesh = trimesh.creation.box(extents=(0.24, 0.24, 0.24))
    inner_mesh.invert()
    hollow_path = asset_tmp_path / "neutral_hollow.obj"
    trimesh.util.concatenate([outer_mesh, inner_mesh]).export(hollow_path)

    multi_path = asset_tmp_path / "neutral_multi.obj"
    shell_a = trimesh.creation.box(extents=(0.06, 0.06, 0.06))
    shell_b = trimesh.creation.box(extents=(0.06, 0.06, 0.06)).apply_translation([0.5, 0.0, 0.0])
    trimesh.util.concatenate([shell_a, shell_b]).export(multi_path)

    mjcf = ET.Element("mujoco", model="neutral_self_collision_cases")
    asset = ET.SubElement(mjcf, "asset")
    ET.SubElement(asset, "mesh", name="hollow", file=str(hollow_path))
    ET.SubElement(asset, "mesh", name="multi", file=str(multi_path))
    worldbody = ET.SubElement(mjcf, "worldbody")

    cases = (
        ("hollow", "2.0 0 0.5", {"type": "mesh", "mesh": "hollow"}, "0 0 1", {"type": "sphere", "size": "0.05"}),
        ("solid", "3.5 0 0.5", {"type": "box", "size": "0.2 0.2 0.2"}, "0 0 1", {"type": "sphere", "size": "0.05"}),
        ("enclosing", "5.0 0 0.5", {"type": "box", "size": "0.2 0.2 0.2"}, "0 0 1", {"type": "mesh", "mesh": "multi"}),
        (
            "grazing",
            "6.5 0 0.5",
            {"type": "box", "size": "0.2 0.2 0.2"},
            "0.25 0 1",
            {"type": "box", "size": "0.05 0.05 0.05"},
        ),
    )
    for prefix, base_pos, base_geom, mid_pos, tip_geom in cases:
        body_base = ET.SubElement(worldbody, "body", name=f"{prefix}_box", pos=base_pos)
        ET.SubElement(body_base, "geom", **base_geom)
        body_mid = ET.SubElement(body_base, "body", name=f"{prefix}_mid", pos=mid_pos)
        ET.SubElement(body_mid, "joint", name=f"{prefix}_j1", type="hinge", axis="0 0 1")
        ET.SubElement(body_mid, "geom", type="sphere", size="0.01")
        body_tip = ET.SubElement(body_mid, "body", name=f"{prefix}_tip", pos="0 0 -1")
        ET.SubElement(body_tip, "joint", name=f"{prefix}_j2", type="slide", axis="1 0 0")
        ET.SubElement(body_tip, "geom", **tip_geom)

    return mjcf


@pytest.fixture(scope="session")
def urdf_reordered_sibling_joints():
    """Return canonical and sibling-reordered URDF XML strings representing the same articulated robot."""
    j_arm_a = ("j_arm_a", "revolute", "base", "arm_a", "0 -0.1 0.2", "0 1 0")
    j_arm_b = ("j_arm_b", "revolute", "base", "arm_b", "0 0.1 0.2", "0 1 0")
    j_socket = ("j_socket", "fixed", "arm_a", "socket", "0.2 0 0", None)
    j_tool = ("j_tool", "fixed", "socket", "tool", "0.1 0 0", None)
    j_camera = ("j_camera", "fixed", "arm_a", "camera", "0 0 0.15", None)
    xmls = []
    for joints_spec in (
        (j_arm_a, j_arm_b, j_socket, j_tool, j_camera),
        (j_arm_b, j_arm_a, j_camera, j_socket, j_tool),
    ):
        robot = ET.Element("robot", name="reordered_siblings")
        for name, mass, inertia, col_size, vis_size, vis_pos in (
            ("base", "1.0", "0.01", "0.1 0.1 0.1", "0.1 0.1 0.1", "0 0 0"),
            ("arm_a", "1.0", "0.01", "0.08 0.08 0.08", "0.2 0.04 0.04", "0.1 0 0"),
            ("arm_b", "1.5", "0.02", "0.08 0.08 0.08", "0.04 0.24 0.04", "0 0.12 0"),
        ):
            link = ET.SubElement(robot, "link", name=name)
            inertial = ET.SubElement(link, "inertial")
            ET.SubElement(inertial, "mass", value=mass)
            ET.SubElement(inertial, "inertia", ixx=inertia, iyy=inertia, izz=inertia, ixy="0", ixz="0", iyz="0")
            collision = ET.SubElement(link, "collision")
            ET.SubElement(ET.SubElement(collision, "geometry"), "box", size=col_size)
            visual = ET.SubElement(link, "visual")
            ET.SubElement(visual, "origin", xyz=vis_pos)
            ET.SubElement(ET.SubElement(visual, "geometry"), "box", size=vis_size)
        ET.SubElement(robot, "link", name="socket")
        _add_sphere_link(robot, "tool", "0.05 0 0", mass=0.5, inertia=(0.005, 0.0, 0.0, 0.005, 0.0, 0.005))
        ET.SubElement(robot, "link", name="camera")
        for name, joint_type, parent, child, xyz, axis in joints_spec:
            joint = ET.SubElement(robot, "joint", name=name, type=joint_type)
            ET.SubElement(joint, "parent", link=parent)
            ET.SubElement(joint, "child", link=child)
            ET.SubElement(joint, "origin", xyz=xyz)
            if axis is not None:
                ET.SubElement(joint, "axis", xyz=axis)
                ET.SubElement(joint, "limit", lower="-1", upper="1", effort="10", velocity="10")
        xmls.append(ET.tostring(robot, encoding="unicode"))
    return tuple(xmls)


@pytest.fixture(scope="session")
def spatial_inertia_inv_bodies():
    """Generate an MJCF model containing a free anisotropic rod, a hinged wheel, a prismatic slider, a spherical-joint
    pendulum, a coupled free-base and hinged-lid tree, and a fixed link."""
    mjcf = ET.Element("mujoco", model="spatial_inertia_inv_bodies")
    worldbody = ET.SubElement(mjcf, "worldbody")
    rod = ET.SubElement(worldbody, "body", name="rod", pos="0 0 1")
    ET.SubElement(rod, "freejoint")
    ET.SubElement(rod, "geom", type="box", size="0.3 0.02 0.02", density="1000")
    wheel = ET.SubElement(worldbody, "body", name="wheel", pos="2 0 1")
    ET.SubElement(wheel, "joint", type="hinge", axis="0 1 0")
    ET.SubElement(wheel, "geom", type="box", size="0.15 0.03 0.01", density="500")
    ET.SubElement(wheel, "geom", type="box", size="0.01 0.03 0.15", density="500")
    slider = ET.SubElement(worldbody, "body", name="slider", pos="4 0 1")
    ET.SubElement(slider, "joint", type="slide", axis="0 0 1")
    ET.SubElement(slider, "geom", type="box", size="0.05 0.05 0.05", mass="2.0")
    ball = ET.SubElement(worldbody, "body", name="ball", pos="6 0 1")
    ET.SubElement(ball, "joint", type="ball")
    ET.SubElement(ball, "geom", type="capsule", fromto="0 0 0 0 0 -0.4", size="0.03", mass="1.5")
    base = ET.SubElement(worldbody, "body", name="base", pos="8 0 1")
    ET.SubElement(base, "freejoint")
    ET.SubElement(base, "geom", type="box", size="0.1 0.1 0.09", mass="99")
    lid = ET.SubElement(base, "body", name="lid", pos="0 0 0.1")
    ET.SubElement(lid, "joint", type="hinge", axis="0 0 1")
    ET.SubElement(lid, "geom", type="box", size="0.1 0.1 0.01", mass="1")
    fixed = ET.SubElement(worldbody, "body", name="fixed", pos="10 0 1")
    ET.SubElement(fixed, "geom", type="box", size="0.1 0.1 0.1", mass="1")
    return mjcf


@pytest.fixture(scope="session")
def three_sliding_boxes():
    """Generate an MJCF model with three free boxes spaced along y."""
    mjcf = ET.Element("mujoco", model="three_sliding_boxes")
    worldbody = ET.SubElement(mjcf, "worldbody")
    for i_box in range(3):
        body = ET.SubElement(worldbody, "body", name=f"box_{i_box}", pos=f"0 {0.4 * i_box} 0.02")
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "geom", type="box", size="0.1 0.1 0.02", friction="0.8 0.005 0.0001")
    return mjcf


@pytest.fixture
def max_true_penetration():
    """Return a helper measuring the deepest real contact penetration against obstacles over a waypoint sequence.

    Queries the collider directly as ground truth independent of any proxy geometry. The returned callable updates
    the entity pose across waypoints so it also replays the trajectory when the viewer is enabled.
    """

    def measure(scene, entity, qpos_waypoints, obstacles, show_viewer):
        penetration_max = 0.0
        for waypoint in qpos_waypoints:
            entity.set_qpos(waypoint, zero_velocity=False)
            if show_viewer:
                scene.visualizer.update()
            scene.rigid_solver.detect_collision()
            for obstacle in obstacles:
                contacts = entity.get_contacts(with_entity=obstacle)
                penetration = contacts["penetration"]
                if scene.n_envs > 0:
                    penetration = penetration[contacts["valid_mask"]]
                if penetration.numel() > 0:
                    penetration_max = max(penetration_max, float(penetration.max()))
        return penetration_max

    return measure
