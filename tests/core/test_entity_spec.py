import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch
import trimesh

import genesis as gs
from genesis.engine.scene import SCENE_FORMAT
from genesis.utils import serialization

from ..utils.assertions import assert_allclose


@pytest.fixture
def two_box_free_mjcf():
    mjcf = ET.Element("mujoco", model="two_box_free")
    worldbody = ET.SubElement(mjcf, "worldbody")
    body = ET.SubElement(worldbody, "body", name="body", pos="0 0 0")
    ET.SubElement(body, "freejoint")
    for x in (-0.2, 0.2):
        ET.SubElement(body, "geom", type="box", size="0.1 0.1 0.1", pos=f"{x} 0 0")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture
def sphere_free_mjcf():
    mjcf = ET.Element("mujoco", model="sphere_free")
    worldbody = ET.SubElement(mjcf, "worldbody")
    body = ET.SubElement(worldbody, "body", name="body", pos="0 0 0")
    ET.SubElement(body, "freejoint")
    ET.SubElement(body, "geom", type="sphere", size="0.1")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture
def torus_box_sphere_mjcf(asset_tmp_path):
    torus_path = asset_tmp_path / "torus.obj"
    trimesh.creation.torus(major_radius=0.1, minor_radius=0.03).export(torus_path)
    mjcf = ET.Element("mujoco", model="torus_box_sphere")
    asset = ET.SubElement(mjcf, "asset")
    ET.SubElement(asset, "mesh", name="torus", file=str(torus_path))
    worldbody = ET.SubElement(mjcf, "worldbody")
    body = ET.SubElement(worldbody, "body", name="body", pos="0 0 0")
    ET.SubElement(body, "freejoint")
    ET.SubElement(body, "geom", name="torus", type="mesh", mesh="torus")
    ET.SubElement(body, "geom", name="top_cap", type="box", size="0.03 0.03 0.03", pos="0 0 0.1")
    ET.SubElement(body, "geom", name="bottom_cap[1]", type="sphere", size="0.03", pos="0 0 -0.1", friction="0.8")
    ET.SubElement(body, "geom", name="ring", type="mesh", mesh="torus", pos="0 0.3 0")
    tip = ET.SubElement(body, "body", name="tip", pos="0 0 0.2")
    ET.SubElement(tip, "joint", type="hinge")
    ET.SubElement(tip, "geom", name="tip", type="capsule", size="0.02 0.03")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.fixture
def hand_arm_mjcf():
    mjcf = ET.Element("mujoco", model="hand_arm")
    worldbody = ET.SubElement(mjcf, "worldbody")
    base = ET.SubElement(worldbody, "body", name="base")
    ET.SubElement(base, "freejoint", name="root")
    ET.SubElement(base, "geom", type="box", size="0.1 0.1 0.1")
    arm = ET.SubElement(base, "body", name="arm", pos="0 0 0.2")
    ET.SubElement(arm, "joint", name="shoulder", type="hinge")
    ET.SubElement(arm, "geom", type="capsule", size="0.02 0.05")
    hand = ET.SubElement(arm, "body", name="hand", pos="0 0 0.2")
    ET.SubElement(hand, "joint", name="wrist", type="ball")
    ET.SubElement(hand, "geom", type="box", size="0.03 0.03 0.03")
    for side in ("left", "right"):
        finger = ET.SubElement(hand, "body", name=f"{side}_finger", pos="0 0 0.05")
        ET.SubElement(finger, "joint", name=f"{side}_slide", type="slide")
        ET.SubElement(finger, "geom", type="box", size="0.01 0.01 0.02")
    return ET.tostring(mjcf, encoding="unicode")


@pytest.mark.required
def test_entity_spec(tmp_path, show_viewer, tol, two_box_free_mjcf, sphere_free_mjcf, torus_box_sphere_mjcf):
    DT = 1e-2
    N_STEPS = 10
    PUSH_FORCE = 50.0

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, -4.0, 2.0),
            camera_lookat=(2.0, 0.0, 0.6),
        ),
        show_viewer=show_viewer,
    )
    # The root link holds no collision geom, so the geom of 'arm2' is the second one of the entity
    arm_spec = gs.entities.Rigid(
        morph=gs.morphs.URDF(
            file="urdf/simple/two_link_arm.urdf",
            pos=(0.0, -1.0, 0.6),
            fixed=True,
            recompute_inertia=True,
        ),
        material=gs.materials.Rigid(
            rho=500.0,
            friction=0.5,
        ),
    )
    arm_spec.select(gs.indices.Geom.at(1)).set_material(
        gs.materials.Rigid(rho=2000.0, friction=1.5, friction_torsional=0.02, friction_rolling=0.003)
    )
    arm_spec.select(gs.indices.Link.subtree("arm1")).set_material(gs.materials.Rigid(rho=500.0, friction=0.9))
    arm_spec.select(gs.indices.Link.subtree("arm1") & gs.indices.Link.named("arm2")).set(
        gs.options.Geom(material=gs.materials.Rigid(rho=2000.0, friction=0.8))
    )
    arm_spec.select(gs.indices.Link.named("arm1")).set_material(
        gs.materials.Rigid(rho=500.0, friction=0.6, friction_torsional=0.05)
    )
    # Nesting a link selection in another keeps it at the link level, so the later selection of the subtree applies
    arm_spec.select(gs.indices.Link.subtree("arm1")).select(gs.indices.Link.named("arm1")).set_material(
        gs.materials.Rigid(rho=500.0, friction=0.6, friction_torsional=0.05, friction_rolling=0.003)
    )
    arm_spec.select(gs.indices.Link.subtree("base")).set_material(
        gs.materials.Rigid(rho=500.0, friction=0.6, friction_torsional=0.02, friction_rolling=0.003)
    )
    arm = scene.add_entity(spec=arm_spec)
    spheres = []
    for i, friction in enumerate((0.5, 1.5)):
        sphere_spec = gs.entities.Rigid(
            morph=gs.morphs.Mesh(
                file="meshes/sphere.obj",
                pos=(1.0 + i, -1.0, 0.6),
                scale=0.1,
                fixed=True,
            ),
        )
        sphere_spec.select(gs.indices.Geom.at(slice(None))).set_material(gs.materials.Rigid(friction=friction))
        spheres.append(scene.add_entity(spec=sphere_spec))
    # The torus is decomposed into convex pieces
    mixed_geoms_spec = gs.entities.Rigid(
        morph=gs.morphs.MJCF(
            file=torus_box_sphere_mjcf,
            pos=(4.0, 1.0, 0.6),
            decompose_robot_error_threshold=0.0,
        ),
        material=gs.materials.Rigid(
            friction=0.3,
            friction_torsional=0.01,
            friction_rolling=0.0005,
        ),
    )
    caps = gs.indices.Geom.named("top_cap") | gs.indices.Geom.named("bottom_cap[[]1]")
    mixed_geoms_spec.select(caps).set(
        gs.options.Geom(material=gs.materials.Rigid(friction=1.5, friction_torsional=0.03, friction_rolling=0.002))
    )
    # A nested ordinal counts the geoms of the selection alone, so this selects the second cap; friction=None keeps the
    # asset value, overriding the entity material
    mixed_geoms_spec.select(caps).select(gs.indices.Geom.at(1)).set_material(
        gs.materials.Rigid(friction_torsional=0.03, friction_rolling=0.004)
    )
    # With 'per_item', an ordinal under links counts the geoms of each link apart, here the torus and the capsule
    body_subtree_selection = mixed_geoms_spec.select(gs.indices.Link.subtree("body"))
    body_subtree_selection.select(gs.indices.Geom.at(0), per_item=True).set_material(
        gs.materials.Rigid(friction=1.2, friction_torsional=0.01, friction_rolling=0.001)
    )
    with mixed_geoms_spec.select(gs.indices.Link.named("body")) as body:
        body.select(gs.indices.Geom.named("tor*")).set_material(
            gs.materials.Rigid(friction=0.7, friction_torsional=0.01, friction_rolling=0.0005)
        )
        body.select(gs.indices.Geom.at(1)).set_material(
            gs.materials.Rigid(friction=1.5, friction_torsional=0.03, friction_rolling=0.002)
        )
        # A visual geom selection overrides the surface of its link, whichever is set first
        body.select(gs.indices.VGeom.named("top_cap")).set_surface(
            gs.surfaces.Default(
                color=(0.0, 1.0, 0.0),
            )
        )
        body.set_surface(
            gs.surfaces.Default(
                color=(1.0, 0.0, 0.0),
            )
        )
    # The fifth collision geom of the entity is the capsule of the second link; a str renames without overwriting fields
    mixed_geoms_spec.select(gs.indices.Geom.at(4)).set_material("capsule_tip")
    mixed_geoms_body = scene.add_entity(spec=mixed_geoms_spec)
    # Geom densities weigh in the mass of an aligned body alone, whose frame stays where its kinematic ghost puts it
    dense_body_spec = gs.entities.Rigid(
        morph=gs.morphs.MJCF(
            file=two_box_free_mjcf,
            pos=(3.0, 1.0, 0.6),
            align=True,
            recompute_inertia=True,
        ),
    )
    with dense_body_spec.select(gs.indices.Link.named("body")) as body:
        body.select(gs.indices.Geom.at(0)).set_material(gs.materials.Rigid(rho=8000.0))
        body.select(gs.indices.Geom.at(1)).set_material(gs.materials.Rigid(rho=1000.0))
    dense_body = scene.add_entity(spec=dense_body_spec)
    # A density set on a body whose asset gives its mass changes nothing, so the body stays aligned
    stated_mass_body_spec = gs.entities.Rigid(
        morph=gs.morphs.MJCF(
            file=two_box_free_mjcf,
            pos=(3.0, 2.0, 0.6),
            align=True,
        ),
    )
    stated_mass_body_spec.select(gs.indices.Geom.at(0)).set_material(gs.materials.Rigid(rho=8000.0))
    stated_mass_body = scene.add_entity(spec=stated_mass_body_spec)
    dense_body_ghost = scene.add_entity(
        spec=gs.entities.Kinematic(
            morph=gs.morphs.MJCF(
                file=two_box_free_mjcf,
                pos=(3.0, 1.0, 0.6),
                align=True,
            ),
        ),
    )
    box_spec = gs.entities.Rigid(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(5.0, 0.0, 0.0),
        ),
        material=gs.materials.Rigid(
            rho=500.0,
        ),
    )
    # A material leaving rho unset clears the entity rho, falling back to the asset or the default density
    (
        box_spec.select(gs.indices.Geom.at(0))
        .set_material(gs.materials.Rigid(friction=2.0))
        .end()
        .select(gs.indices.Geom.at([0]))
        .set_material(gs.materials.Rigid(friction=1.0))
    )
    box = scene.add_entity(spec=box_spec)
    # A fixed link estimates its inertia once a moving parent carries it, with the density its geoms resolved to
    fixed_box_spec = gs.entities.Rigid(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(5.0, 0.0, 0.2),
            fixed=True,
        ),
        material=gs.materials.Rigid(
            rho=500.0,
        ),
    )
    fixed_box_spec.select(gs.indices.Geom.at(0)).set_material(gs.materials.Rigid())
    fixed_box = scene.add_entity(spec=fixed_box_spec)
    fixed_box.attach(box, box.base_link.name, pos=(0.0, 0.0, 0.2))
    box_spec.select(gs.indices.Geom.at(0)).set_material(gs.materials.Rigid(friction=3.0))
    with pytest.raises(gs.GenesisException, match="records no more patches"):
        box.spec.select(gs.indices.Geom.at(0)).set_material(gs.materials.Rigid(friction=3.0))

    exported = tmp_path / f"selections{SCENE_FORMAT}"
    rigid_spec = gs.entities.Rigid(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
        ),
    )
    rigid_spec.select(gs.indices.Link.subtree("box_*")).set_material(gs.materials.Rigid(friction=1.0))
    rigid_spec.select(gs.indices.Link.named("box_baselink")).set_material(
        gs.materials.Rigid(name="steel", friction=0.4)
    )
    with rigid_spec.select(gs.indices.Link.named("box_baselink")) as box_link:
        box_link.select(gs.indices.Geom.at([0])).set_material("pad")
        box_link.select(gs.indices.Geom.at(slice(0, 1))).set_visualize_contact(True)
    rigid_spec.select(gs.indices.Geom.named("box*") | gs.indices.Geom.named("*")).set_material(
        gs.materials.Rigid(friction=2.0)
    )
    rigid_spec.select(gs.indices.Link.named("box_baselink")).set_surface(
        gs.surfaces.Default(
            color=(1.0, 0.0, 0.0),
        )
    )
    rigid_spec.select(gs.indices.VGeom.at(0)).set(
        gs.options.VGeom(
            surface=gs.surfaces.Emission(
                emissive=(0.0, 1.0, 0.0),
            ),
        )
    )
    fem_spec = gs.entities.FEM(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
        ),
        material=gs.materials.FEM.Elastic(),
    )
    corners = gs.indices.Vertex.at(0) | gs.indices.Vertex.closest_to(pos=(0.05, 0.05, 0.05), max_distance=0.01)
    fem_spec.select(corners).set_is_fixed(True)
    fem_spec.select(gs.indices.Vertex.at(slice(0, 4)) & (gs.indices.Vertex.at(0) | gs.indices.Vertex.at(1))).set(
        gs.options.Vertex(is_fixed=False)
    )
    fem_spec.select(gs.indices.Vertex.in_box(lower=(0.0, 0.0, 0.0), upper=(0.1, 0.1, 0.1))).select(
        gs.indices.Vertex.at(0)
    ).set_is_fixed(True)
    serialization.export(exported, {"rigid": rigid_spec, "fem": fem_spec})
    loaded = serialization.load(exported, {"rigid": gs.entities.Rigid, "fem": gs.entities.FEM})
    assert loaded["rigid"].model_dump() == rigid_spec.model_dump()
    assert loaded["fem"].model_dump() == fem_spec.model_dump()

    with pytest.raises(gs.GenesisException, match="gs.entities.FEM"):
        gs.entities.MPM(morph=gs.morphs.Sphere(), material=gs.materials.FEM.Elastic())
    with pytest.raises(gs.GenesisException, match="gs.entities.Rigid"):
        gs.entities.Kinematic(morph=gs.morphs.Sphere(), material=gs.materials.Rigid())

    # A subclass a user declares admits the materials of its base, which the shorthand keeps giving to the base
    class UserRigid(gs.entities.Rigid):
        pass

    with pytest.raises(gs.GenesisException, match="gs.entities.Kinematic"):
        UserRigid(morph=gs.morphs.Sphere(), material=gs.materials.Kinematic())
    assert type(gs.Scene().add_entity(gs.morphs.Sphere()).spec) is gs.entities.Rigid
    with pytest.raises(gs.GenesisException, match="either an entity spec"):
        scene.add_entity(morph=gs.morphs.Sphere(), spec=gs.entities.Rigid(morph=gs.morphs.Sphere()))
    sample_material = gs.materials.Rigid(friction=1.0)
    with pytest.raises(gs.GenesisException, match="got gs.indices.Vertex"):
        gs.entities.Rigid(morph=gs.morphs.Box(size=(0.1, 0.1, 0.1))).select(gs.indices.Vertex.at(0)).set_material(
            sample_material
        )
    with pytest.raises(gs.GenesisException, match="got gs.indices.Link"):
        box_spec.select(gs.indices.Geom.at(0)).select(gs.indices.Link.named("box_baselink"))
    with pytest.raises(gs.GenesisException, match="on parts selected with gs.indices.VGeom"):
        box_spec.select(gs.indices.VGeom.at(0)).set(gs.options.Geom(material=sample_material))
    with pytest.raises(gs.GenesisException, match="sets no gs.options.Geom"):
        dense_body_ghost.spec.model_copy().select(gs.indices.Link.named("body")).set_material(sample_material)
    # A copy records again, deep or not
    box.spec.model_copy(deep=True).select(gs.indices.Geom.at(0)).set_material(gs.materials.Rigid(friction=3.0))
    with pytest.raises(gs.GenesisException, match="at least 1"):
        gs.entities.Rigid(morph=())
    with pytest.raises(gs.GenesisException, match="sets no field"):
        box_spec.select(gs.indices.Geom.at(0)).set(gs.options.Geom())
    with pytest.raises(gs.GenesisException, match="gravity_compensation"):
        gs.options.Geom(material=gs.materials.Rigid(gravity_compensation=1.0))
    out_of_range_spec = box_spec.model_copy()
    out_of_range_spec.select(gs.indices.Link.named("box_baselink")).select(gs.indices.Geom.at(1)).set_material(
        sample_material
    )
    with pytest.raises(gs.GenesisException, match="selects no valid geom among 1"):
        scene.add_entity(spec=out_of_range_spec)
    disjoint_spec = arm.spec.model_copy()
    disjoint_spec.select(gs.indices.Link.named("arm1") & gs.indices.Link.named("arm2")).set_material(sample_material)
    with pytest.raises(gs.GenesisException, match="holds no collision geom"):
        scene.add_entity(spec=disjoint_spec)
    unknown_link_spec = arm.spec.model_copy()
    unknown_link_spec.select(gs.indices.Link.named("arm3")).set_material(sample_material)
    with pytest.raises(gs.GenesisException, match="links_to_keep"):
        scene.add_entity(spec=unknown_link_spec)
    out_of_range_vgeom_spec = arm.spec.model_copy()
    out_of_range_vgeom_spec.select(gs.indices.VGeom.at(2)).set_surface(gs.surfaces.Default())
    with pytest.raises(gs.GenesisException, match="selects no valid geom among 2"):
        scene.add_entity(spec=out_of_range_vgeom_spec)
    rootless_spec = arm.spec.model_copy()
    rootless_spec.select(gs.indices.Link.named("base")).select(gs.indices.Geom.at(0)).set_material(sample_material)
    with pytest.raises(gs.GenesisException, match="holds no collision geom"):
        scene.add_entity(spec=rootless_spec)
    # Every heterogeneous variant holds what the entity selects
    variants_spec = gs.entities.Rigid(
        morph=(gs.morphs.MJCF(file=two_box_free_mjcf), gs.morphs.MJCF(file=sphere_free_mjcf))
    )
    variants_spec.select(gs.indices.Geom.at(1)).set_material(sample_material)
    with pytest.raises(gs.GenesisException, match="selects no valid geom among 1"):
        scene.add_entity(spec=variants_spec)
    # Only rigid entities draw contacts, which every kind may decline
    gs.Scene().add_entity(gs.morphs.Sphere(), material=gs.materials.Kinematic(), visualize_contact=False)
    with pytest.raises(gs.GenesisException, match="only applies to rigid entities"):
        gs.Scene().add_entity(gs.morphs.Sphere(), material=gs.materials.FEM.Elastic(), visualize_contact=True)

    with pytest.raises(gs.GenesisException, match="in the debug view as one of"):
        gs.entities.SPH(morph=gs.morphs.Sphere(), vis=gs.options.EntityVisOptions(debug_vis_mode="collision"))
    # Only the user places the vertices of a rigid or kinematic entity, a solver placing the others
    fem_vertices_spec = gs.entities.FEM(morph=gs.morphs.Sphere(), material=gs.materials.FEM.Elastic())
    with pytest.raises(gs.GenesisException, match="cannot show DynamicVertices"):
        fem_vertices_spec.select(gs.indices.VGeom.at(0)).set(
            gs.options.VGeom(dynamic_vertices=gs.surfaces.DynamicVertices())
        )

    scene.build(n_envs=2)

    # The mass of each box is its volume, 0.2^3 m^3, times the density set on its geom
    assert_allclose(dense_body.get_mass(), (8000.0 + 1000.0) * 0.2**3, tol=tol)
    assert stated_mass_body.base_link.aligned
    assert_allclose(stated_mass_body.get_mass(), 2 * 1000.0 * 0.2**3, tol=tol)
    assert_allclose(dense_body.get_qpos(), dense_body_ghost.get_qpos(), tol=tol)
    # A force on the translation of the body acts at its frame, off its center of mass, so it spins the body
    dense_body.control_dofs_force([0.0, 0.0, PUSH_FORCE, 0.0, 0.0, 0.0])
    for _ in range(N_STEPS):
        scene.step()

    # The mass of each link is the volume of its box, 1 x 0.1 x 0.1 m^3, times the density set on it
    assert_allclose(arm.get_link("arm1").get_mass(), 500.0 * 0.01, tol=tol)
    assert_allclose(arm.get_link("arm2").get_mass(), 2000.0 * 0.01, tol=tol)
    assert_allclose(arm.get_link("arm1").geoms[0].get_friction(), 0.6, tol=gs.EPS)
    assert_allclose(arm.get_link("arm2").geoms[0].get_friction(), 1.5, tol=gs.EPS)
    assert_allclose(box.geoms[0].get_friction(), 1.0, tol=gs.EPS)
    # The default density of an object, 600 kg/m^3, times the volume of the box, 0.1^3 m^3
    assert_allclose(box.get_mass(), 600.0 * 0.1**3, tol=tol)
    assert_allclose(fixed_box.get_mass(), 600.0 * 0.1**3, tol=tol)
    for geom in arm.geoms:
        assert_allclose(geom.get_friction_torsional(), 0.02, tol=gs.EPS)
        assert_allclose(geom.get_friction_rolling(), 0.003, tol=gs.EPS)
    for sphere, friction in zip(spheres, (0.5, 1.5)):
        for geom in sphere.geoms:
            assert_allclose(geom.get_friction(), friction, tol=gs.EPS)
    # The frame of the body sits at the centroid of its two boxes, 0.2 m on either side
    boxes_mass, boxes_x = np.array([8000.0, 1000.0]) * 0.2**3, np.array([-0.2, 0.2])
    com_x = boxes_mass @ boxes_x / boxes_mass.sum()
    inertia_yy = boxes_mass @ ((boxes_x - com_x) ** 2 + 2.0 * 0.2**2 / 12.0)
    assert_allclose(dense_body.get_dofs_velocity()[..., 4], com_x * PUSH_FORCE / inertia_yy * N_STEPS * DT, tol=5e-2)
    # The ring, given no options of its own, keeps the friction of the entity, its pieces fusing with none of the torus
    meshes_friction = torch.stack(
        [geom.get_friction() for geom in mixed_geoms_body.geoms if geom.type == gs.GEOM_TYPE.MESH]
    )
    assert len(meshes_friction) > 2
    assert_allclose(meshes_friction.unique(), (0.3, 0.7), tol=gs.EPS)
    geoms_friction = {
        gs.GEOM_TYPE.MESH: (None, 0.01, 0.0005),
        gs.GEOM_TYPE.BOX: (1.5, 0.03, 0.002),
        gs.GEOM_TYPE.SPHERE: (0.8, 0.03, 0.004),
        gs.GEOM_TYPE.CAPSULE: (1.2, 0.01, 0.001),
    }
    for geom in mixed_geoms_body.geoms:
        friction, friction_torsional, friction_rolling = geoms_friction[geom.type]
        if friction is not None:
            assert_allclose(geom.get_friction(), friction, tol=gs.EPS)
        assert_allclose(geom.get_friction_torsional(), friction_torsional, tol=gs.EPS)
        assert_allclose(geom.get_friction_rolling(), friction_rolling, tol=gs.EPS)
        if geom.type == gs.GEOM_TYPE.CAPSULE:
            assert geom.material.name == "capsule_tip"
    # The link surface colors the visual geoms of the body, and the visual geom selection the cap it names over it
    for vgeom in mixed_geoms_body.get_link("body").vgeoms:
        vgeom_color = (0.0, 1.0, 0.0) if vgeom.metadata["name"] == "top_cap" else (1.0, 0.0, 0.0)
        assert_allclose(vgeom.surface.get_rgba().color[:3], vgeom_color, tol=gs.EPS)


@pytest.mark.required
def test_selector_conversion(torus_box_sphere_mjcf, hand_arm_mjcf):
    scene = gs.Scene()
    floor = scene.add_entity(
        morph=gs.morphs.Plane(),
        name="floor",
    )
    robot = scene.add_entity(
        morph=gs.morphs.MJCF(
            file=torus_box_sphere_mjcf,
        ),
        name="robot",
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
        ),
        material=gs.materials.Kinematic(),
        name="marker",
    )
    hand_arm = scene.add_entity(
        morph=gs.morphs.MJCF(
            file=hand_arm_mjcf,
        ),
        name="hand_arm",
    )
    scene.build()

    floor_selector = gs.indices.Entity.named("floor")
    tip_selector = gs.indices.KinematicEntity.named("robot").select(gs.indices.Link.named("tip"))
    with gs.indices.scope(scene):
        assert gs.indices.Link(floor_selector).resolve() == floor.links
        assert tip_selector.resolve() == [robot.get_link("tip")]
        robot_links = gs.indices.KinematicEntity.named("robot").select(
            gs.indices.Link.named("body") | gs.indices.Link.named("tip")
        )
        assert robot_links.resolve() == robot.links
        assert gs.indices.Entity(tip_selector).resolve() == [robot]
        assert isinstance(floor_selector | robot_links, gs.indices.Link)
        assert (floor_selector | robot_links).resolve() == [*floor.links, *robot.links]
        assert ((floor_selector | robot_links) & floor_selector).resolve() == floor.links
        assert gs.indices.RigidEntity(gs.indices.Entity.named("robot")).resolve() == [robot]
        assert isinstance(floor_selector | gs.indices.RigidEntity.named("robot"), gs.indices.RigidEntity)
        assert (floor_selector | gs.indices.RigidEntity.named("robot")).resolve() == [floor, robot]
        with pytest.raises(gs.GenesisException, match="converts into no single link"):
            gs.indices.Link(gs.indices.Entity.named("robot")).resolve()
        with pytest.raises(gs.GenesisException, match="gs.indices.RigidEntity excludes"):
            gs.indices.RigidEntity(gs.indices.Entity.named("marker")).resolve()
        with gs.indices.scope(robot):
            assert gs.indices.Link.named("tip").resolve() == [robot.get_link("tip")]
        with gs.indices.scope(hand_arm):
            base, arm, hand, left_finger, right_finger = hand_arm.links
            root, shoulder, wrist, left_slide, right_slide = hand_arm.joints
            assert gs.indices.Link.at(0).resolve() == [base]
            assert gs.indices.Link.subtree("hand").resolve() == [hand, left_finger, right_finger]
            assert gs.indices.Link.leaves(gs.indices.Link.at(0)).resolve() == [left_finger, right_finger]
            assert gs.indices.Joint.between(None, "hand").resolve() == [root, shoulder, wrist]
            assert gs.indices.Joint.between("arm", None).resolve() == [wrist, left_slide, right_slide]
            base_to_leaves = gs.indices.Joint.between(
                gs.indices.Link.at(0), gs.indices.Link.leaves(gs.indices.Link.at(0))
            )
            assert base_to_leaves.resolve() == [shoulder, wrist, left_slide, right_slide]
            chain_first_dofs = gs.indices.Joint.between(None, "hand").select(gs.indices.Dof.at(slice(0, 2)))
            assert chain_first_dofs.resolve() == root.dofs_idx[:2]
            joints_first_dof = gs.indices.Joint.named("shoulder", "wrist").select(gs.indices.Dof.at(0), per_item=True)
            assert joints_first_dof.resolve() == [shoulder.dof_start, wrist.dof_start]
            assert gs.indices.Dof(gs.indices.Joint.named("shoulder")).resolve() == [shoulder.dof_start]
            assert gs.indices.Dof.at([7, 6]).resolve() == [hand_arm.dof_start + 7, hand_arm.dof_start + 6]
            with pytest.raises(gs.GenesisException, match="converts into no single dof"):
                gs.indices.Dof(gs.indices.Joint.named("wrist")).resolve()
            with pytest.raises(gs.GenesisException, match="starts no path"):
                gs.indices.Joint.between("left_finger", "hand").resolve()
