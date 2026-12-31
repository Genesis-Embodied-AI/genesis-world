import dataclasses
import json
import pickle
import sys
import xml.etree.ElementTree as ET
import zipfile
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

import trimesh

import genesis as gs
from genesis.engine.attachment import EntityAnchor, LinkAnchor
from genesis.engine.scene import SCENE_FORMAT, description_digest
from genesis.engine.sensors.base_sensor import FieldSpec, Sensor, SensorArray
from genesis.ext import urdfpy
from genesis.recorders.trajectory import CHUNK_MAGIC, INFO_KEYFRAME_INTERVAL, TRAJECTORY_FORMAT, Trajectory
from genesis.utils.assets import get_asset_path
from genesis.utils.data import DataKind
from genesis.utils.misc import get_assets_dir
from genesis.utils.serialization import ARRAY_MEMBER, MANIFEST_NAME

from ..utils.assertions import assert_allclose, assert_equal


@pytest.fixture
def requires_grad():
    return False


@pytest.fixture
def checkpoint_scene(mimic_hinges, requires_grad, show_viewer):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            requires_grad=requires_grad,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, 1.5, 1.0),
            camera_lookat=(0.0, 0.0, 0.3),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    # Lands on the plane within the first steps, so contacts and their warm start are part of the state
    scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, 0.0, 0.15),
        ),
    )
    # Articulated, driven, and tied by an equality, so joints, control targets and constraints are all part of it
    scene.add_entity(
        gs.morphs.MJCF(
            file=ET.tostring(mimic_hinges, encoding="unicode"),
            pos=(0.6, 0.0, 0.5),
        ),
    )
    # A convex mesh, whose contacts with the plane go through the general narrowphase
    scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/duck.obj",
            scale=0.05,
            pos=(0.0, 0.6, 0.1),
        ),
    )
    # A kinematic entity, whose solver holds state of its own. The runtime crashes when it builds one with gradients
    # after another scene in the same process, so a gradient scene holds a rigid box there.
    scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, -0.6, 0.5),
            quat=(1.0, 0.0, 0.0, 1.0),
        ),
        material=gs.materials.Rigid() if requires_grad else gs.materials.Kinematic(),
    )
    light = scene.add_light(
        gs.lights.PointLight(
            dimmer=0.25,
        ),
    )
    scene.entities[1].base_link.attach_light(light, pos=(0.0, 0.0, 0.2))
    return scene


@pytest.mark.parametrize("model_name", ["free_boxes_and_slider"])
@pytest.mark.parametrize("n_envs", [0, pytest.param(2, marks=pytest.mark.required)])
def test_export_and_load(
    n_envs, xml_path, mimic_hinges, urdf_with_external_assets, xacro_robot, tmp_path, show_viewer, caplog, tol
):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.005,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, 1.0, 1.0),
            camera_lookat=(0.0, 0.0, 0.3),
        ),
        show_viewer=show_viewer,
    )
    light = scene.add_light(
        gs.lights.DirectionalLight(
            color=gs.lights.Kelvin(2700.0),
            dimmer=0.25,
        ),
    )
    scene.add_light(
        gs.lights.AreaLight(
            intensity=gs.lights.Lumen(100.0),
            pos=(0.5, 0.0, 1.0),
            quat=(0.0, 1.0, 0.0, 0.0),
            shape=gs.lights.Disc(
                radii=0.2,
            ),
        ),
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, 0.0, 0.5),
        ),
        material=gs.materials.Rigid(
            name="box",
            friction=0.7,
        ),
        surface=gs.surfaces.Default(
            diffuse_texture=gs.textures.ImageTexture(
                image_path="textures/checker.png",
            ),
        ),
    )
    payload = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.9),
            fixed=True,
            batch_fixed_verts=True,
        ),
        surface=gs.surfaces.Default(
            diffuse_texture=gs.textures.BatchTexture.from_images(
                image_paths=["textures/indoor_bright.png"],
            ),
        ),
    )
    payload.attach(
        box,
        parent_link_name=box.base_link.name,
        pos=(0.0, 0.0, 0.2),
    )
    brick = scene.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
        ),
    )
    # Articulated and tied by an equality, so the per-degree-of-freedom arrays and the constraints both travel
    # non-trivially.
    articulated = scene.add_entity(
        gs.morphs.MJCF(
            file=ET.tostring(mimic_hinges, encoding="unicode"),
            pos=(-0.5, 0.0, 0.5),
        ),
    )
    # Several meshes as one entity, which carries its geometry and no file at all
    pieces = [trimesh.creation.box(extents=(0.08, 0.08, 0.08)) for _ in range(2)]
    pieces[1].apply_translation((0.1, 0.0, 0.0))
    mesh_set = scene.add_entity(
        gs.morphs.MeshSet(
            files=pieces,
            pos=(0.0, 0.5, 0.5),
        ),
    )
    # A link whose frame is anchored on the geometry it holds, given a pose offset as well
    anchored = scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/duck.obj",
            scale=0.05,
            pos=(0.0, -0.6, 0.7),
            euler=(0.0, 0.0, 30.0),
            align=True,
        ),
        surface=gs.surfaces.Default(
            diffuse_texture=gs.textures.ImageTexture(
                image_path="textures/checker.png",
            ),
            emissive_texture=gs.textures.DynamicTexture(
                resolution=(4, 2),
                variants=(
                    gs.textures.ColorTexture(
                        color=(0.0, 0.5, 0.0),
                    ),
                    gs.textures.ImageTexture(
                        image_path="textures/checker.png",
                    ),
                ),
                is_batched=True,
            ),
        ),
    )
    # A height field, coefficients only the asset states, and a variant per environment, none of it held by a link.
    # Placed away from the rest so none of them ever meets another.
    terrain = scene.add_entity(
        gs.morphs.Terrain(
            horizontal_scale=1.0,
            vertical_scale=0.2,
            height_field=torch.zeros((8, 8)),
            pos=(10.0, 10.0, 0.0),
        ),
    )
    drone = scene.add_entity(
        gs.morphs.Drone(
            file="urdf/drones/cf2x.urdf",
            pos=(20.0, 20.0, 1.0),
        ),
    )
    heterogeneous = scene.add_entity(
        (
            gs.morphs.Box(
                size=(0.2, 0.2, 0.2),
                pos=(30.0, 30.0, 1.0),
            ),
            gs.morphs.Box(
                size=(0.3, 0.1, 0.2),
                pos=(30.0, 30.0, 1.0),
            ),
        ),
    )
    kinematic_arm = scene.add_entity(
        morph=gs.morphs.MJCF(
            file=ET.tostring(mimic_hinges, encoding="unicode"),
            pos=(40.0, 40.0, 1.0),
        ),
        material=gs.materials.Kinematic(),
    )
    # A second entity from the same asset as 'anchored', so both share its geometry in the written file
    twin = scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/duck.obj",
            scale=0.05,
            pos=(0.0, -1.4, 0.7),
            euler=(0.0, 0.0, 30.0),
            align=True,
        ),
    )
    # An entity attached to another is simulated as one tree with it, so a restored scene must hold the pair
    holder = scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(50.0, 50.0, 1.0),
            quat=(1.0, 0.0, 0.0, 1.0),
            fixed=True,
        ),
    )
    mounted = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(50.0, 50.0, 1.3),
        ),
    )
    mounted.attach(
        holder,
        parent_link_name=holder.base_link.name,
        pos=(0.0, 0.0, 0.15),
    )
    # A scale stated per axis, which its declaration accepts beside a single factor. Its surface holds a texture
    # read from an HDR file. Such a texture keeps a path rather than pixels, so no file can carry it.
    hdr_path = tmp_path / "sky.hdr"
    hdr_path.touch()
    stretched = scene.add_entity(
        spec=gs.entities.Rigid(
            morph=gs.morphs.Mesh(
                file=Path(get_asset_path("meshes/sphere.obj")),
                scale=(0.05, 0.1, 0.15),
                pos=(60.0, 60.0, 1.0),
            ),
            surface=gs.surfaces.Default(
                normal_texture=gs.textures.ImageTexture(
                    image_path=str(hdr_path),
                    encoding="linear",
                ),
            ),
            dynamic_vertices=gs.surfaces.DynamicVertices(
                is_batched=True,
            ),
        ),
    )
    # A XACRO is expanded at creation, so this morph holds the model its file was parsed into
    expanded = scene.add_entity(
        gs.morphs.URDF(
            file=xacro_robot,
            pos=(70.0, 70.0, 1.0),
        ),
    )
    # An asset may name a mesh outside its own directory, which the mesh states as an absolute path of its own
    urdf_node = ET.fromstring(urdf_with_external_assets)
    far_mesh = scene.add_entity(
        gs.morphs.URDF(
            file=urdfpy.URDF._from_xml(urdf_node, urdf_node, path=str(tmp_path)),
            pos=(80.0, 80.0, 1.0),
        ),
    )
    # A GLTF file is Y-up, so a Z-up claim on it is held as a compensating offset orientation. Its surface holds a
    # dynamic texture showing the textures of the asset.
    gltf_camera = scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/camera/camera.glb",
            pos=(90.0, 90.0, 1.0),
            file_meshes_are_zup=True,
        ),
        surface=gs.surfaces.Default(
            diffuse_texture=gs.textures.DynamicTexture(
                resolution=(4, 4),
            ),
        ),
    )
    # The same document given inline rather than as a model built in memory
    inline_urdf = scene.add_entity(
        gs.morphs.URDF(
            file=urdf_with_external_assets,
            pos=(100.0, 100.0, 1.0),
        ),
    )
    # A sensor travels in SceneDescription; a recorder observes the scene without participating in it, and a file holds
    # no code to run, so only the callback is written without.
    box.add_sensor(gs.sensors.IMU())
    scene.add_recorder(
        data_func=box.get_pos,
        rec_options=gs.recorders.CSVFile(
            filename=str(tmp_path / "recorded.csv"),
        ),
    )
    kinematic_arm.links[-1].attach_light(light, quat=(0.0, 1.0, 0.0, 0.0))
    scene.register_pre_step_callback(lambda: None)

    class Elastic(gs.materials.Rigid):
        pass

    scene.set_material_pair(
        box.material,
        gs.materials.Rigid,
        gs.options.RigidContact(
            friction=0.2,
        ),
    )
    scene.set_material_pair(
        Elastic,
        gs.materials.Rigid,
        gs.options.RigidContact(
            friction=0.3,
        ),
    )
    scene.build(n_envs=n_envs)

    # Where the driven entity stands before it is driven anywhere, which is the configuration a file carries.
    driven_rest = kinematic_arm.get_links_pos()
    light_quat = light.get_quat()
    assert_allclose(light.get_dir(), (0.0, 0.0, 1.0), tol=tol)
    kinematic_arm.set_dofs_position(0.2)
    # An anchored link reports the pose it received, not its geometry's anchor frame. A restored entity must report
    # the same.
    anchored_pos = anchored.get_pos()
    anchored_quat = anchored.get_quat()
    stretched.set_vverts(stretched.vgeoms[0].init_vverts + 0.01)
    light.set_dimmer(0.5)
    anchored.set_texture(variant=1)
    for _ in range(20):
        scene.step()

    exported = tmp_path / f"authored{SCENE_FORMAT}"
    caplog.clear()
    with caplog.at_level("WARNING"):
        scene.export(exported)
    # Vertices written at runtime and callbacks take no part in the description; the sensor travels with it.
    left_out = " ".join(record.getMessage() for record in caplog.records)
    assert "IMUSensor" not in left_out
    assert "normal_texture" in left_out
    assert "CSVFileWriter" not in left_out
    assert "pre_step_callback" in left_out
    assert "visual vertices" in left_out
    assert "1 light(s) changed" in left_out
    assert "dynamic textures" in left_out
    # The manifest records each asset by bare filename, so the archive reads the same on any machine.
    with zipfile.ZipFile(exported) as archive:
        stored = archive.read(MANIFEST_NAME).decode()
    assert str(tmp_path) not in stored
    assert str(get_assets_dir()) not in stored
    assert str(Path(get_asset_path("meshes/sphere.obj")).parent) not in stored
    assert '"free_boxes_and_slider.xml"' in stored
    # An entity's creation uses the description its build resolved, and that description carries the geometry.
    # Genesis therefore reads the asset file once and never again.
    Path(xml_path).unlink()

    restored = gs.Scene.load(exported)
    assert not restored.is_built
    restored.build(n_envs=n_envs)
    assert restored.n_envs == scene.n_envs
    assert_equal(restored.options.sim.dt, scene.options.sim.dt)
    assert_equal(restored.options.rigid.dt, scene.options.rigid.dt)
    assert [entity.name for entity in restored.entities] == [entity.name for entity in scene.entities]
    assert [type(sensor) for sensor in restored.sensors] == [type(sensor) for sensor in scene.sensors]
    assert [light.is_attached for light in restored.lights] == [True, False]
    restored_lights = restored.read_lights()
    assert_equal(restored_lights.dimmer[:, 0], 0.25)
    assert_equal(restored_lights.color, scene.read_lights().color)
    assert_allclose(restored_lights.color[:, 0], gs.lights.Kelvin(2700.0).rgb, tol=tol)
    assert isinstance(restored_lights.options[1], gs.lights.AreaLight)
    assert isinstance(restored_lights.options[1].shape, gs.lights.Disc)
    assert_equal(restored_lights.options[1].emission, scene.read_lights().options[1].emission)
    assert_equal(restored_lights.quat[:, 0], light_quat)
    assert_equal(restored_lights.pos[:, 1], (0.5, 0.0, 1.0))
    assert_equal(restored_lights.quat[:, 1], (0.0, 1.0, 0.0, 0.0))
    assert_equal(restored.entities[1].material.friction, box.material.friction)
    assert restored.desc.material_pairs == scene.desc.material_pairs
    # A texture is drawn from its pixels, which travel, and the name of the image is all that is kept of its path.
    assert_equal(restored.entities[1].surface.diffuse_texture.image_array, box.surface.diffuse_texture.image_array)
    assert restored.entities[1].surface.diffuse_texture.image_path == "checker.png"
    # A batch holds textures of its own, and each keeps the name of the image it was read from, as a variant does
    assert restored.entities[2].surface.diffuse_texture.textures[0].image_path == "indoor_bright.png"
    assert restored.entities[6].surface.emissive_texture.variants[1].image_path == "checker.png"
    # A texture holding a path rather than pixels stands for nothing, in the surface and in the meshes drawn with it
    assert restored.entities[14].surface.normal_texture is None
    assert restored.entities[14].vgeoms[0].vmesh.surface.normal_texture is None
    # A mesh holding uvs is drawn with its texture, laid out as the authored one
    restored_visual = restored.entities[6].vgeoms[0].trimesh.visual
    assert restored_visual.kind == "texture"
    assert_equal(restored_visual.uv, anchored.vgeoms[0].trimesh.visual.uv)
    restored_texture = restored.entities[6].vgeoms[0].vmesh.surface.emissive_texture
    anchored_texture = anchored.vgeoms[0].vmesh.surface.emissive_texture
    assert_equal(restored_texture.variants[0].color, anchored_texture.variants[0].color)
    assert_equal(restored_texture.variants[1].image_array, anchored_texture.variants[1].image_array)
    # The textures of the asset travel with the meshes showing a dynamic texture
    for vgeom, restored_vgeom in zip(gltf_camera.vgeoms, restored.entities[gltf_camera.idx].vgeoms):
        assert_equal(restored_vgeom.get_texture(), vgeom.get_texture())
    # A morph names the asset it was created from, since the description stands for what was parsed out of it
    assert restored.entities[15].morph.file == "two_link.urdf.xacro"
    # A mesh states the asset it was read from by name, wherever that asset stood
    assert restored.entities[16].geoms[0].mesh.metadata["mesh_path"] == "sphere.obj"
    # A model built in memory travels as the document it stands for, which names that mesh without its directory.
    # The entity it was given to keeps it.
    assert isinstance(far_mesh.morph.file, urdfpy.URDF)
    assert "external_assets" not in restored.entities[16].morph.file
    assert 'filename="sphere.obj"' in restored.entities[16].morph.file
    # A scale per axis comes back as the three factors it was given, and the geometry it produced with them
    assert_equal(restored.entities[14].morph.scale, stretched.morph.scale)
    assert_equal(restored.entities[14].geoms[0].mesh.verts, stretched.geoms[0].mesh.verts)
    authored_by_index = dict(
        enumerate((brick, articulated, mesh_set, anchored, terrain, drone, heterogeneous), start=3)
    )
    authored_by_index.update({14: stretched, 15: expanded, 16: far_mesh, 18: inline_urdf})
    for index, authored in authored_by_index.items():
        assert restored.entities[index].n_links == authored.n_links
        assert restored.entities[index].n_geoms == authored.n_geoms
        assert_equal(restored.entities[index].get_mass(), authored.get_mass())

    # A kinematic entity's description holds its frames, the geoms that render it, and no dynamics. The restored
    # entity keeps the same links and degrees of freedom, with nothing simulated behind them.
    ghost = restored.entities[10]
    assert isinstance(ghost.material, gs.materials.Kinematic)
    assert (ghost.n_links, ghost.n_dofs) == (kinematic_arm.n_links, kinematic_arm.n_dofs)
    # At the configuration it was authored at rather than the one it was driven to, as every restored entity is.
    assert_equal(ghost.get_dofs_position(), 0.0)
    assert_equal(ghost.get_links_pos(), driven_rest)

    # An articulated entity travels as its degrees of freedom and the constraint tying two of them together, which
    # only the joint and equality descriptions carry.
    arm = restored.entities[4]
    assert (arm.n_dofs, arm.n_qs) == (articulated.n_dofs, articulated.n_qs)
    assert [joint.name for joint in arm.joints] == [joint.name for joint in articulated.joints]
    assert [equality.name for equality in arm.equalities] == ["joint_equality"]
    assert_equal(arm.get_dofs_limit(), articulated.get_dofs_limit())
    assert_equal(arm.get_dofs_armature(), articulated.get_dofs_armature())

    # An anchored link reports the pose it was given, not the frame its geometry was anchored on. That holds only
    # because the offset the anchoring left behind travels in the description.
    assert_equal(restored.entities[6].get_pos(), anchored_pos)
    assert_equal(restored.entities[6].get_quat(), anchored_quat)
    assert_allclose(anchored_pos[..., 2], 0.7, tol=gs.EPS)
    # A terrain is a height field, and no link describes it
    assert_equal(restored.entities[7].terrain_hf, terrain.terrain_hf)
    assert_equal(restored.entities[7].terrain_scale, terrain.terrain_scale)
    # The thrust and torque coefficients are stated by the asset and read nowhere else
    assert_equal(restored.entities[8].KF, drone.KF)
    assert_equal(restored.entities[8].KM, drone.KM)
    # A variant is dispatched per environment, the primary standing first
    assert len(restored.entities[9].desc.variants) == len(heterogeneous.desc.variants)

    # A fixed-base entity attached onto a moving one is no longer carried by the world, so its inertial comes from
    # its geoms. That mass is resolved when the entity is created, so it travels.
    assert_equal(restored.entities[2].get_mass(), payload.get_mass())

    # An attached entity hangs from the link it names, so the pair comes back as one tree standing at its mount
    mounted_again = restored.entities[13]
    assert mounted_again.is_attached
    assert mounted_again.base_link.parent_idx == restored.entities[12].base_link.idx
    assert_allclose(mounted_again.get_pos(), (50.0, 50.0, 1.15), tol=gs.EPS)

    # The file carries the authored scene and none of its simulated state. The box therefore stands where the scene
    # placed it, not where it fell, and falls again from there.
    assert_equal(restored.entities[1].get_pos()[..., 2], 0.5)
    assert (box.get_pos()[..., 2] < 0.5 - gs.EPS).all()
    for _ in range(20):
        restored.step()
    assert_equal(restored.entities[1].get_pos(), box.get_pos())

    # Entities built from one asset share the geometry post-processing gives them. A file holds one copy of it, so
    # a restored pile of one asset costs the memory of one.
    for scene_geoms, twin_geoms in (
        (anchored.geoms, twin.geoms),
        (restored.entities[6].geoms, restored.entities[11].geoms),
    ):
        for geom, twin_geom in zip(scene_geoms, twin_geoms):
            assert np.shares_memory(geom.mesh.verts, twin_geom.mesh.verts)
            assert np.shares_memory(geom.mesh.faces, twin_geom.mesh.faces)
            assert np.shares_memory(geom.mesh.get_unique_edges(), twin_geom.mesh.get_unique_edges())
            assert geom.mesh.inertial is twin_geom.mesh.inertial

    # A restored scene keeps exactly the description it loaded, orientations included to the last bit, so a second
    # export produces the same file and a state saved by either scene restores into the other
    assert description_digest(restored.desc) == description_digest(scene.desc)
    again = tmp_path / f"again{SCENE_FORMAT}"
    restored.export(again)
    with zipfile.ZipFile(exported) as first, zipfile.ZipFile(again) as second:
        assert first.namelist() == second.namelist()
        assert json.loads(first.read(MANIFEST_NAME)) == json.loads(second.read(MANIFEST_NAME))
        assert first.read(ARRAY_MEMBER) == second.read(ARRAY_MEMBER)

    # A reset of every environment shows the authored appearance again, which a file then carries in full
    scene.reset()
    assert_equal(light.get_dimmer(), 0.25)
    caplog.clear()
    with caplog.at_level("WARNING"):
        scene.export(tmp_path / f"reset{SCENE_FORMAT}")
    left_out = " ".join(record.getMessage() for record in caplog.records)
    assert (
        "visual vertices" not in left_out and "dynamic textures" not in left_out and "light(s) changed" not in left_out
    )

    # Particle, finite element and hybrid entities need substeps far below the time step of the rigid scene, so they
    # stand in a scene of their own
    deformable_scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=2e-3,
            substeps=10,
        ),
        show_viewer=show_viewer,
    )
    # A random sampler draws other particles at every resolution, so only the particles of the file reproduce them
    mpm_cube = deformable_scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(-0.5, -0.5, 0.2),
        ),
        material=gs.materials.MPM.Elastic(
            sampler="random",
        ),
    )
    sph_liquid = deformable_scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(-0.5, 0.5, 0.2),
        ),
        material=gs.materials.SPH.Liquid(),
    )
    pbd_liquid = deformable_scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.5, -0.5, 0.2),
        ),
        material=gs.materials.PBD.Liquid(),
    )
    pbd_cloth = deformable_scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/cloth.obj",
            pos=(0.5, 0.5, 0.5),
            scale=0.3,
        ),
        material=gs.materials.PBD.Cloth(),
    )
    pbd_elastic = deformable_scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.5, 0.2),
        ),
        material=gs.materials.PBD.Elastic(),
    )
    fem_spec = gs.entities.FEM(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, -0.5, 0.2),
        ),
        material=gs.materials.FEM.Elastic(),
    )
    fem_spec.select(gs.indices.Vertex.at(0)).set_is_fixed(True)
    fem_cube = deformable_scene.add_entity(spec=fem_spec)
    hybrid_arm = deformable_scene.add_entity(
        morph=gs.morphs.URDF(
            file="urdf/simple/two_link_arm.urdf",
            pos=(0.0, 0.0, 0.3),
            scale=0.2,
            fixed=True,
        ),
        material=gs.materials.Hybrid(
            material_rigid=gs.materials.Rigid(
                gravity_compensation=1.0,
            ),
            material_soft=gs.materials.MPM.Muscle(),
        ),
    )
    deformable_path = tmp_path / f"deformable{SCENE_FORMAT}"
    deformable_scene.export(deformable_path)
    restored_deformable = gs.Scene.load(deformable_path)
    # The loaded scene holds the description it was exported from, and simulates as the original one does
    assert description_digest(restored_deformable.desc) == description_digest(deformable_scene.desc)
    deformable_scene.build(n_envs=n_envs)
    restored_deformable.build(n_envs=n_envs)
    for _ in range(10):
        deformable_scene.step()
        restored_deformable.step()
    for entity in (mpm_cube, sph_liquid, pbd_liquid, pbd_cloth, hybrid_arm.part_soft):
        assert_equal(restored_deformable.get_entity(entity.name).get_particles_pos(), entity.get_particles_pos())
    # The elements of a PBD elastic entity sum their corrections on the shared vertices atomically, in an order that
    # varies between runs on CPU
    restored_elastic_pos = restored_deformable.get_entity(pbd_elastic.name).get_particles_pos()
    assert_allclose(restored_elastic_pos, pbd_elastic.get_particles_pos(), tol=gs.EPS)
    assert_equal(restored_deformable.get_entity(fem_cube.name).get_verts_pos(), fem_cube.get_verts_pos())
    restored_arm_rigid = restored_deformable.get_entity(hybrid_arm.part_rigid.name)
    assert_equal(restored_arm_rigid.get_qpos(), hybrid_arm.part_rigid.get_qpos())


@pytest.mark.parametrize("n_envs", [0, pytest.param(2, marks=pytest.mark.required)])
def test_export_unbuilt_scene(n_envs, checkpoint_scene, tmp_path, caplog):
    scene = checkpoint_scene
    box = scene.entities[1]
    # Adding an entity resolves its description, so a scene is written before its build as readily as after. The scene
    # holds nothing a file leaves out, so the export warns of nothing.
    exported = tmp_path / f"authored{SCENE_FORMAT}"
    caplog.clear()
    with caplog.at_level("WARNING"):
        scene.export(exported)
    assert not caplog.records
    # The options of a scene are merged copies of the ones given, and pickle as any option does
    assert pickle.loads(pickle.dumps(scene.options.rigid)) == scene.options.rigid
    scene.build(n_envs=n_envs)

    # A file states no environment layout, so whoever opens one builds it with the layout they ask for. The viewer and
    # visualizer options given at load override the recorded ones for the fields they set, and the physics options
    # stand as recorded.
    restored = gs.Scene.load(
        exported,
        viewer_options=gs.options.ViewerOptions(
            camera_fov=60,
        ),
        vis_options=gs.options.VisOptions(
            show_world_frame=False,
        ),
    )
    assert not restored.is_built
    assert not restored.options.vis.show_world_frame
    assert_equal(restored.options.viewer.camera_fov, 60)
    assert_equal(restored.options.viewer.camera_pos, scene.options.viewer.camera_pos)
    # The viewer options are recorded as authored, whatever display and platform the scene was viewed with
    assert restored.options.viewer.res is None
    assert restored.options.viewer.run_in_thread is None
    assert restored.options.sim.dt == scene.options.sim.dt
    assert [entity.name for entity in restored.entities] == [entity.name for entity in scene.entities]
    assert [type(sensor) for sensor in restored.sensors] == [type(sensor) for sensor in scene.sensors]
    # A scene destroyed while it records closes its log on the state it stopped at
    destroyed_path = tmp_path / f"destroyed{TRAJECTORY_FORMAT}"
    restored.start_recording(gs.recorders.TrajectoryFile(filename=str(destroyed_path)))
    restored.build(n_envs=n_envs)
    assert restored.n_envs == scene.n_envs
    assert_equal(restored.entities[1].get_mass(), box.get_mass())
    for _ in range(20):
        restored.step()
    box_pos = restored.entities[1].get_pos()
    assert_equal(box_pos[..., 2] > 0.0, True)
    restored.destroy()
    destroyed_trajectory = Trajectory(destroyed_path, scene=scene)
    assert len(destroyed_trajectory) == 21
    destroyed_trajectory.seek(20)
    assert_equal(scene.entities[1].get_pos(), box_pos)

    # A build resolves the options it sizes its buffers from, so a file written after one states those
    built = tmp_path / f"built{SCENE_FORMAT}"
    scene.export(built)
    assert scene.options.rigid.max_contacts is not None
    assert gs.Scene.load(built).options.rigid.max_contacts == scene.options.rigid.max_contacts

    # A file asking for a viewer thread opens on every platform, in the main thread where that is the only one
    threaded_scene = gs.Scene(viewer_options=gs.options.ViewerOptions(run_in_thread=True))
    threaded = tmp_path / f"threaded{SCENE_FORMAT}"
    threaded_scene.export(threaded)
    assert gs.Scene.load(threaded).options.viewer.run_in_thread is (None if sys.platform == "darwin" else True)


@pytest.mark.required
def test_load_damaged_file_rejection(checkpoint_scene, tmp_path):
    exported = tmp_path / f"authored{SCENE_FORMAT}"
    checkpoint_scene.export(exported)

    # A file records what the classes its values load against are made of. A field it holds that Genesis no longer
    # declares means its values say something else, so the file is rejected by the name of what moved.
    with zipfile.ZipFile(exported) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    original = json.loads(members[MANIFEST_NAME])
    manifest = deepcopy(original)
    manifest["schema"]["engine.entities.rigid_entity.description.RigidLinkDescription"].append("inertial_frame")
    members[MANIFEST_NAME] = json.dumps(manifest).encode()
    with zipfile.ZipFile(exported, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    with pytest.raises(gs.GenesisException, match="inertial_frame.*RigidLinkDescription"):
        gs.Scene.load(exported)

    # An enumeration member whose value moved means every value written under it names something else.
    manifest = deepcopy(original)
    manifest["schema"]["JOINT_TYPE"]["REVOLUTE"] = 7
    members[MANIFEST_NAME] = json.dumps(manifest).encode()
    with zipfile.ZipFile(exported, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    with pytest.raises(gs.GenesisException, match="REVOLUTE=7"):
        gs.Scene.load(exported)

    # A field a class gained since is not a mismatch: an option states which of its fields were given, and a
    # description field a file leaves out stands at the default it declares.
    manifest = deepcopy(original)
    manifest["schema"]["engine.entities.rigid_entity.description.RigidLinkDescription"].remove("invweight")
    members[MANIFEST_NAME] = json.dumps(manifest).encode()
    with zipfile.ZipFile(exported, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    gs.Scene.load(exported)

    # A file states a layout under each class name it holds. Anything else standing there is rejected before it is
    # read.
    manifest = deepcopy(original)
    manifest["schema"] = []
    members[MANIFEST_NAME] = json.dumps(manifest).encode()
    with zipfile.ZipFile(exported, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    with pytest.raises(gs.GenesisException, match="not the manifest Genesis writes"):
        gs.Scene.load(exported)

    # A value shaped like a container is rejected where a field states one number.
    manifest = deepcopy(original)
    manifest["held"]["scene"]["entities"][0]["links"][0]["mass"] = []
    members[MANIFEST_NAME] = json.dumps(manifest).encode()
    with zipfile.ZipFile(exported, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    with pytest.raises(gs.GenesisException, match="holds a list where"):
        gs.Scene.load(exported)

    # A file arrives from wherever it was written, so a value contradicting its declaration is rejected rather than
    # reaching a constructor.
    manifest = deepcopy(original)
    manifest["held"]["scene"] = 3
    members[MANIFEST_NAME] = json.dumps(manifest).encode()
    with zipfile.ZipFile(exported, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    with pytest.raises(gs.GenesisException, match="values a Genesis scene is not made of"):
        gs.Scene.load(exported)

    # A value standing where another kind is declared is rejected as well, and so is one its field does not admit.
    manifest = deepcopy(original)
    manifest["held"]["scene"]["options"]["values"]["sim"]["values"]["dt"] = -1.0
    members[MANIFEST_NAME] = json.dumps(manifest).encode()
    with zipfile.ZipFile(exported, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    with pytest.raises(gs.GenesisException, match="states a 'dt' that SimOptions rejects"):
        gs.Scene.load(exported)

    manifest = deepcopy(original)
    manifest["held"]["scene"]["options"]["values"]["sim"]["values"]["dt"] = "oops"
    members[MANIFEST_NAME] = json.dumps(manifest).encode()
    with zipfile.ZipFile(exported, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    with pytest.raises(gs.GenesisException, match="holds a str where a float was declared"):
        gs.Scene.load(exported)

    # An entity stands for its solver by the class of its description, so a description another solver writes is
    # rejected by the solver of its spec, even where the fields of both classes agree.
    deformable_scene = gs.Scene()
    for i_e, material in enumerate(
        (gs.materials.SPH.Liquid(), gs.materials.MPM.Elastic(), gs.materials.PBD.Liquid(), gs.materials.FEM.Elastic())
    ):
        deformable_scene.add_entity(
            morph=gs.morphs.Box(
                size=(0.1, 0.1, 0.1),
                pos=(0.3 * i_e, 0.0, 0.2),
            ),
            material=material,
        )
    deformable_scene.add_entity(
        morph=gs.morphs.Mesh(
            file="meshes/duck.obj",
            scale=0.1,
            pos=(-0.3, 0.0, 0.3),
        ),
        material=gs.materials.Hybrid(
            material_rigid=gs.materials.Rigid(),
            material_soft=gs.materials.MPM.Muscle(),
        ),
    )
    exported = tmp_path / f"deformable{SCENE_FORMAT}"
    deformable_scene.export(exported)
    with zipfile.ZipFile(exported) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    original = json.loads(members[MANIFEST_NAME])
    for desc_cls_name, swapped_cls_name, refusal in (
        ("SPHEntityDescription", "MPMEntityDescription", "SPHEntity cannot be described by MPM"),
        ("MPMEntityDescription", "SPHEntityDescription", "MPMEntity cannot be described by SPH"),
        ("PBDEntityDescription", "SPHEntityDescription", "PBDParticleEntity cannot be described by SPH"),
        ("FEMEntityDescription", "RigidEntityDescription", "FEMEntity cannot be described by Rigid"),
        ("HybridEntityDescription", "RigidEntityDescription", "HybridEntity cannot be described by Rigid"),
    ):
        manifest = deepcopy(original)
        entities = manifest["held"]["scene"]["entities"]
        next(entity for entity in entities if entity["@"] == desc_cls_name)["@"] = swapped_cls_name
        members[MANIFEST_NAME] = json.dumps(manifest).encode()
        with zipfile.ZipFile(exported, "w") as archive:
            for name, content in members.items():
                archive.writestr(name, content)
        with pytest.raises(gs.GenesisException, match=refusal):
            gs.Scene.load(exported)


@pytest.mark.required
def test_export_unsupported_physics_rejection(checkpoint_scene, tmp_path):
    # A scene holding what alters the simulation is rejected by name, since a file leaving it out would restore
    # other physics.
    checkpoint_scene.add_force_field(gs.force_fields.Wind(direction=(1.0, 0.0, 0.0)))
    with pytest.raises(gs.GenesisException, match="1 Wind cannot be exported"):
        checkpoint_scene.export(tmp_path / f"wind{SCENE_FORMAT}")


@pytest.mark.required("sparse")
@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_pickle_resume(n_envs, requires_grad, checkpoint_scene, tmp_path, show_viewer):
    ARRAYS_NAMES = ("rigid_info.qpos", "dyn_state.dofs.vel", "dyn_state.fixed_roots.pos")
    scene = checkpoint_scene
    box, arm, ghost = scene.entities[1], scene.entities[2], scene.entities[4]
    scene.build(n_envs=n_envs)
    arm.control_dofs_position([0.3, -0.3])
    for _ in range(20):
        scene.step()
    # 'set_dofs_position' runs right before the state read and leaves the kinematic solver's forward-kinematics flags
    # False. The record therefore carries False flags for that solver.
    ghost.set_dofs_position([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    if requires_grad:
        # A backward pass leaves gradients on the arrays, which the state carries. It also closes the forward run, so the
        # scene continues from its own state as the copies do.
        (scene.rigid_solver.get_qpos() ** 2).sum().backward()

    checkpoint = scene.__getstate__()
    # A record of another scene is rejected on its description, however its arrays compare
    other_desc = dataclasses.replace(checkpoint.scene, entities=checkpoint.scene.entities[:-1])
    other_checkpoint = dataclasses.replace(checkpoint, scene=other_desc, digest=description_digest(other_desc))
    with pytest.raises(gs.GenesisException, match="another scene"):
        scene.__setstate__(other_checkpoint)
    scene_bytes = pickle.dumps(scene)
    checkpoint_path = tmp_path / f"state{TRAJECTORY_FORMAT}"
    scene.save_checkpoint(checkpoint_path)
    read_time = scene.get_time()
    read_box_pos = box.get_pos()
    read_arm_qpos = arm.get_qpos()
    if requires_grad:
        qpos_grad = checkpoint.sim.systems["RigidSolver"].arrays["rigid_info.qpos.grad"]
        assert_equal((qpos_grad != 0.0).any(), True)
        scene.__setstate__(checkpoint)
    for _ in range(10):
        scene.step()
    landing_state = scene.rigid_solver.get_state()
    landing_dofs_acc = scene.rigid_solver.get_dofs_acc()
    landing_links_pos, landing_links_quat = scene.rigid_solver.get_links_pos(), scene.rigid_solver.get_links_quat()
    landing_ghost_pos = ghost.get_links_pos()
    landing_light_pos = scene.read_lights().pos.clone()
    landing_contacts = box.get_contacts()

    twin_scene = pickle.loads(scene_bytes)
    assert_equal(twin_scene.get_time(), read_time)
    assert_equal(twin_scene.entities[1].get_pos(), read_box_pos)
    assert_equal(twin_scene.entities[2].get_qpos(), read_arm_qpos)
    twin_checkpoint = twin_scene.__getstate__()
    assert_equal(twin_checkpoint.sim.steps, checkpoint.sim.steps)
    assert twin_checkpoint.sim.logs == checkpoint.sim.logs
    for name, record in checkpoint.sim.systems.items():
        for array_name, array in record.arrays.items():
            assert_equal(twin_checkpoint.sim.systems[name].arrays[array_name], array)
    for _ in range(10):
        twin_scene.step()
    resumed_state = twin_scene.rigid_solver.get_state()
    twin_lights = twin_scene.read_lights()
    assert_equal(twin_lights.dimmer, 0.25)
    assert_equal(twin_lights.pos, landing_light_pos)
    for name in ("rigid_info.qpos", "dyn_state.dofs.vel", "dyn_state.fixed_roots.pos", "dyn_state.fixed_roots.quat"):
        assert_equal(resumed_state.arrays[name], landing_state.arrays[name])
    assert_equal(twin_scene.rigid_solver.get_dofs_acc(), landing_dofs_acc)
    assert_equal(twin_scene.rigid_solver.get_links_pos(), landing_links_pos)
    assert_equal(twin_scene.rigid_solver.get_links_quat(), landing_links_quat)
    assert_equal(twin_scene.entities[4].get_links_pos(), landing_ghost_pos)
    assert_equal(twin_scene.entities[1].get_contacts()["force_a"], landing_contacts["force_a"])

    scene.__setstate__(checkpoint)
    assert_equal(scene.get_time(), read_time)
    for _ in range(10):
        scene.step()
    reloaded_state = scene.rigid_solver.get_state()
    for name in ARRAYS_NAMES:
        assert_equal(reloaded_state.arrays[name], landing_state.arrays[name])
    assert_equal(scene.rigid_solver.get_links_pos(), landing_links_pos)
    assert_equal(ghost.get_links_pos(), landing_ghost_pos)
    assert_equal(box.get_contacts()["force_a"], landing_contacts["force_a"])

    # A checkpoint file restores into the very scene that wrote it
    Trajectory(checkpoint_path, scene=scene).seek(-1)
    assert_equal(scene.get_time(), read_time)
    assert_equal(arm.get_qpos(), read_arm_qpos)

    # A checkpoint file holds the whole state, so a scene loaded from it steps on where the original went
    loaded_scene = gs.Scene.load_checkpoint(checkpoint_path, show_viewer=show_viewer)
    assert_equal(loaded_scene.get_time(), read_time)
    for _ in range(10):
        loaded_scene.step()
    resumed_state = loaded_scene.rigid_solver.get_state()
    for name in ARRAYS_NAMES:
        assert_equal(resumed_state.arrays[name], landing_state.arrays[name])
    assert_equal(loaded_scene.entities[1].get_contacts()["force_a"], landing_contacts["force_a"])
    loaded_lights = loaded_scene.read_lights()
    assert_equal(loaded_lights.dimmer, 0.25)
    assert_equal(loaded_lights.pos, landing_light_pos)

    # A record names every array, so a restore raises on a missing or extra array and names the difference. A restore
    # of a record with another 'n_envs' raises and names both counts.
    without_logs = dataclasses.replace(checkpoint.sim, logs={})
    with pytest.raises(gs.GenesisException, match="change logs"):
        scene.__setstate__(dataclasses.replace(checkpoint, sim=without_logs))
    rigid = checkpoint.sim.systems["RigidSolver"]
    dropped_name, *_ = rigid.arrays
    arrays = {name: array for name, array in rigid.arrays.items() if name != dropped_name}
    systems = {**checkpoint.sim.systems, "RigidSolver": dataclasses.replace(rigid, arrays=arrays)}
    with pytest.raises(gs.GenesisException, match=f"do not share \\['{dropped_name}'\\]"):
        scene.__setstate__(dataclasses.replace(checkpoint, sim=dataclasses.replace(checkpoint.sim, systems=systems)))
    with pytest.raises(gs.GenesisException, match="built with EnvironmentLayout\\(n_envs=3"):
        scene.__setstate__(dataclasses.replace(checkpoint, layout=dataclasses.replace(checkpoint.layout, n_envs=3)))


@pytest.mark.required
# Eight environments make the exact frames large enough for a CUDA device to encode them, while the minimal frames still
# share their slots
@pytest.mark.parametrize("n_envs", [0, 8])
def test_trajectory_replay(n_envs, checkpoint_scene, tmp_path, show_viewer, tol):
    scene = checkpoint_scene
    box, arm, ghost = scene.entities[1], scene.entities[2], scene.entities[4]
    # Every mode logged from one run. Short chunks, so the frames span several chunks and a chunk can be cut off. The
    # run ends with a reset, which every log records the state before, and goes on in the same file.
    N_STEPS, CHUNK_SIZE = 30, 8
    DOFS_NAMES = ("rigid_info.qpos", "dyn_state.dofs.vel")
    exact_path = tmp_path / f"exact{TRAJECTORY_FORMAT}"
    minimal_path = tmp_path / f"minimal{TRAJECTORY_FORMAT}"
    scene.start_recording(
        gs.recorders.TrajectoryFile(
            filename=str(exact_path),
            mode="exact",
            chunk_size=CHUNK_SIZE,
        ),
    )
    scene.start_recording(
        gs.recorders.TrajectoryFile(
            filename=str(minimal_path),
            mode="minimal",
            chunk_size=CHUNK_SIZE,
        ),
    )
    # Another log samples every fourth step, a rate the run length is off. Its frames are small, so it records in exact
    # mode unless told otherwise.
    sparse_path = tmp_path / f"sparse{TRAJECTORY_FORMAT}"
    scene.start_recording(
        gs.recorders.TrajectoryFile(
            filename=str(sparse_path),
            hz=0.25 / scene.sim.dt,
            chunk_size=CHUNK_SIZE,
        ),
    )
    # The last log has a size limit below its header, so its first write at the stop fails and is reported there
    capped_path = tmp_path / f"capped{TRAJECTORY_FORMAT}"
    scene.start_recording(
        gs.recorders.TrajectoryFile(
            filename=str(capped_path),
            mode="exact",
            chunk_size=2 * N_STEPS,
            max_size=1,
        ),
    )
    # A sensor with history, delay, jitter, noise and random walk so its rings, RNG counter and INFO setters are part
    # of the recorded trajectory
    imu = box.add_sensor(
        gs.sensors.IMU(
            history_length=3,
            delay=0.02,
            jitter=0.005,
            acc_noise=(0.1, 0.1, 0.1),
            acc_random_walk=(0.05, 0.05, 0.05),
        )
    )
    scene.build(n_envs=n_envs)
    # The inputs of a step are recorded whether a setter or a pre-step callback writes them
    # The target follows the count of steps the loop below completed, which a vetoed step leaves as it is
    steps_count = [0]
    scene.register_pre_step_callback(lambda: arm.control_dofs_position([0.3 + 0.001 * steps_count[0], -0.3]))
    # A step a pre-step callback vetoes records no frame
    VETO_STEP = N_STEPS // 3
    is_paused = False
    scene.register_pre_step_callback(lambda: is_paused)
    # A frame is the state a step starts from, so the record of frame i is read right before step i. A model parameter
    # changed by a setter halfway is recorded with the frames from there on.
    states, links_poses, ghosts_pos, times, kps, contacts, dofs_accs, imu_reads = [], [], [], [], [], [], [], []
    for i_step in range(N_STEPS):
        steps_count[0] = i_step
        if i_step == VETO_STEP:
            is_paused = True
            scene.step()
            is_paused = False
        ghost.set_dofs_position([0.01 * i_step, 0.0, 0.0, 0.0, 0.0, 0.0])
        if i_step == N_STEPS // 2:
            arm.set_dofs_kp(2.0 * arm.get_dofs_kp())
            imu.set_bias((1.5, -2.0, 0.5, 0.0, 0.0, 0.0, 0.25, -0.5, 0.75))
        states.append(scene.rigid_solver.get_state())
        links_poses.append((scene.rigid_solver.get_links_pos(), scene.rigid_solver.get_links_quat()))
        kps.append(arm.get_dofs_kp())
        ghosts_pos.append(ghost.get_links_pos())
        times.append(scene.get_time())
        contacts.append(box.get_contacts())
        dofs_accs.append(scene.rigid_solver.get_dofs_acc())
        imu_reads.append((imu.read(), imu.read_ground_truth()))
        # The last frame follows the step consuming this wrench, so a replay from it steps without
        if i_step == N_STEPS - 2:
            box.base_link.apply_external_force((0.0, 0.0, 5.0))
        scene.step()
    final_imu_measured = imu.read()
    final_imu_gt = imu.read_ground_truth()
    final_state = scene.rigid_solver.get_state()
    final_force = box.get_contacts()["force_a"]
    scene.reset()
    reset_state = scene.rigid_solver.get_state()
    # Every recorder is stopped, then the failure of the capped one is raised, and it leaves no file behind
    with pytest.raises(gs.GenesisException, match="cannot hold the header"):
        scene.stop_recording()
    assert not capped_path.exists()

    # Each file holds the frame before each step, the state the reset left behind and the state the recording stopped
    # at. Both trajectories play in the same scene.
    exact_trajectory = gs.Scene.load_trajectory(exact_path, show_viewer=show_viewer)
    replay_scene = exact_trajectory.scene
    minimal_trajectory = Trajectory(minimal_path, scene=replay_scene)
    trajectories = (exact_trajectory, minimal_trajectory)
    assert len(exact_trajectory) == len(minimal_trajectory) == N_STEPS + 2
    assert [trajectory.mode for trajectory in trajectories] == ["exact", "minimal"]
    # A frame holds the wall time of every phase of the step that reached its state, which a vetoed step in between
    # leaves as it is. No step led to the first frame, and no step ran between the reset and the stop, which leave the
    # timings as they were.
    expected_phases = {
        "step",
        "period",
        "physics",
        "sensors",
        "sensors/IMUSensor",
        "recorders",
        "rendering",
        "video",
    }
    for trajectory in trajectories:
        assert set(trajectory.timings(0)) == expected_phases
        assert np.isnan(list(trajectory.timings(0).values())).all()
        assert_equal(list(trajectory.timings(-1).values()), list(trajectory.timings(-2).values()))
        for index in range(1, N_STEPS + 1):
            timings = trajectory.timings(index)
            assert set(timings) == expected_phases
            assert (
                timings["step"]
                >= sum(time for phase, time in timings.items() if phase not in ("step", "period") and "/" not in phase)
                > 0
            )
            # The first step has no previous one to measure its period from
            assert np.isnan(timings["period"]) == (index == 1)
    for index, (state, (links_pos, links_quat), ghost_pos, time, kp, box_contacts, dofs_acc) in enumerate(
        zip(states, links_poses, ghosts_pos, times, kps, contacts, dofs_accs)
    ):
        # An exact frame puts back everything a step reads or writes, so the scene stands exactly where it stood
        exact_trajectory.seek(index)
        replayed_state = replay_scene.rigid_solver.get_state()
        for name in (
            "rigid_info.qpos",
            "dyn_state.dofs.vel",
            "dyn_state.fixed_roots.pos",
            "dyn_state.fixed_roots.quat",
        ):
            assert_equal(replayed_state.arrays[name], state.arrays[name])
        assert_equal(replay_scene.rigid_solver.get_links_pos(), links_pos)
        assert_equal(replay_scene.rigid_solver.get_links_quat(), links_quat)
        assert_equal(replay_scene.entities[4].get_links_pos(), ghost_pos)
        # An exact frame holds the results of the step that reached it, which hold as long as nothing changed the rigid
        # solver since: before the first step, and after the setter of the model halfway, they are declined whole.
        replayed_contacts = replay_scene.entities[1].get_contacts()
        if box_contacts is None or box_contacts["force_a"] is None:
            assert replayed_contacts is None
        else:
            assert replayed_contacts.keys() == box_contacts.keys()
            for name, value in box_contacts.items():
                assert_equal(replayed_contacts[name], value)
        # So are the other results of that step, such as the accelerations
        replayed_dofs_acc = replay_scene.rigid_solver.get_dofs_acc()
        assert (replayed_dofs_acc is None) == (replayed_contacts is None)
        if dofs_acc is None:
            assert replayed_dofs_acc is None
        else:
            assert_equal(replayed_dofs_acc, dofs_acc)
        assert_equal(replay_scene.get_time(), time)
        assert_equal(exact_trajectory.time(index), time)
        ctrl_pos = exact_trajectory.frame(index)["RigidSolver.dyn_state.dofs.ctrl_pos"]
        assert_allclose(ctrl_pos[arm.dof_start], 0.3 + 0.001 * index, tol=gs.EPS)
        assert_equal(replay_scene.entities[2].get_dofs_kp(), kp)
        # A minimal frame puts back the state and the model parameters, and leaves the poses to forward kinematics,
        # which the mode documents as lossy at the last bits
        minimal_trajectory.seek(index)
        replayed_state = replay_scene.rigid_solver.get_state()
        for name in ("rigid_info.qpos", "dyn_state.dofs.vel"):
            assert_equal(replayed_state.arrays[name], state.arrays[name])
        assert_allclose(replay_scene.rigid_solver.get_links_pos(), links_pos, tol=tol)
        assert_allclose(replay_scene.rigid_solver.get_links_quat(), links_quat, tol=tol)
        assert_allclose(replay_scene.entities[4].get_links_pos(), ghost_pos, tol=tol)
        assert_equal(replay_scene.entities[2].get_dofs_kp(), kp)

    # A step from a minimal frame recomputes the derived arrays before reading them, so it lands on the same state to
    # the bit whatever the scene held before the seek, and on the recorded run up to the last bits of the poses
    steps_states, steps_forces = [], []
    for index in (0, N_STEPS // 2):
        exact_trajectory.seek(index)
        minimal_trajectory.seek(N_STEPS - 1)
        replay_scene.step()
        steps_states.append(replay_scene.rigid_solver.get_state())
        steps_forces.append(replay_scene.entities[1].get_contacts()["force_a"])
    for name in DOFS_NAMES:
        assert_equal(steps_states[0].arrays[name], steps_states[1].arrays[name])
    assert_equal(steps_forces[0], steps_forces[1])
    assert steps_forces[0].shape[-2] > 0
    assert_allclose(steps_states[0].arrays["rigid_info.qpos"], final_state.arrays["rigid_info.qpos"], tol=tol)

    exact_trajectory.seek(N_STEPS - 1)
    replay_scene.step()
    replayed_state = replay_scene.rigid_solver.get_state()
    for name in DOFS_NAMES:
        assert_equal(replayed_state.arrays[name], final_state.arrays[name])
    assert_equal(replay_scene.entities[1].get_contacts()["force_a"], final_force)
    # Seeking frames in the scene recreated from the trajectory restores sensor rings, RNG counters and INFO mutations
    # (including rollback before the halfway bias edit) in both exact and minimal modes.
    assert [type(sensor) for sensor in replay_scene.sensors] == [type(sensor) for sensor in scene.sensors]
    replay_imu = replay_scene.sensors[0]
    for trajectory in (exact_trajectory, minimal_trajectory):
        for index, (measured, ground_truth) in enumerate(imu_reads):
            trajectory.seek(index)
            for replayed, recorded in zip(
                (*replay_imu.read(), *replay_imu.read_ground_truth()), (*measured, *ground_truth)
            ):
                assert_equal(replayed, recorded)
        # Clear bias explicitly before seeking back so the restored bias cannot pass by accident
        replay_imu.set_bias(0.0)
        trajectory.seek(N_STEPS - 1)
        replay_scene.step()
        for replayed, recorded in zip(
            (*replay_imu.read(), *replay_imu.read_ground_truth()), (*final_imu_measured, *final_imu_gt)
        ):
            if trajectory.mode == "exact":
                assert_equal(replayed, recorded)
            else:
                assert_allclose(replayed, recorded, tol=tol)
        # Roll back to frame 0 (before set_bias) and verify the bias INFO mutation was rolled back too
        trajectory.seek(0)
        replay_scene.step()
        assert_allclose(replay_imu.read().mag[..., 0, :] - replay_imu.read_ground_truth().mag[..., 0, :], 0.0, tol=tol)
    # A minimal frame derives the poses of every environment from the state it restores, whichever environments a
    # setter changed before.
    replay_scene.entities[1].set_pos((0.0, 0.0, 5.0), envs_idx=[0] if n_envs else None)
    minimal_trajectory.seek(0)
    assert_allclose(replay_scene.rigid_solver.get_links_pos(), links_poses[0][0], tol=tol)

    # The frame after the run is the state the reset left behind, and seeking it puts the scene where the run ended
    assert_equal(exact_trajectory.frame(N_STEPS)["RigidSolver.rigid_info.qpos"], final_state.arrays["rigid_info.qpos"])
    minimal_trajectory.seek(N_STEPS)
    replayed_qpos = replay_scene.rigid_solver.get_state().arrays["rigid_info.qpos"]
    assert_equal(replayed_qpos, final_state.arrays["rigid_info.qpos"])
    # The last frame of each file, reached from the end as well, is the state the recording stopped at, whole: the
    # scratch of the solvers comes beside the kinds the other frames hold
    for trajectory in trajectories:
        assert set(trajectory.frame(-1)) > set(trajectory.frame(-2))
        assert_equal(trajectory.frame(-1)["RigidSolver.rigid_info.qpos"], reset_state.arrays["rigid_info.qpos"])
    exact_trajectory.seek(-1)
    replayed_qpos = replay_scene.rigid_solver.get_state().arrays["rigid_info.qpos"]
    assert_equal(replayed_qpos, reset_state.arrays["rigid_info.qpos"])
    assert_equal(replay_scene.get_time(), 0.0)

    # A run cut off inside a chunk keeps every complete chunk and loses the final state
    with open(exact_path, "rb") as file:
        data = file.read()
    cut_path = tmp_path / f"cut_trajectory{TRAJECTORY_FORMAT}"
    with open(cut_path, "wb") as file:
        file.write(data[: data.rfind(CHUNK_MAGIC) + len(CHUNK_MAGIC)])
    cut_trajectory = Trajectory(cut_path, scene=replay_scene)
    n_kept = N_STEPS // CHUNK_SIZE * CHUNK_SIZE
    assert len(cut_trajectory) == n_kept
    cut_trajectory.seek(n_kept - 1)
    replayed_qpos = replay_scene.rigid_solver.get_state().arrays["rigid_info.qpos"]
    assert_equal(replayed_qpos, states[n_kept - 1].arrays["rigid_info.qpos"])
    # The sparse log holds the frame of every fourth step, then the states before and after the reset, recorded off
    # its sampling grid. Both carry the same step count, since the log keeps recording across the reset.
    sparse_trajectory = Trajectory(sparse_path, scene=replay_scene)
    assert sparse_trajectory.mode == "exact"
    n_sampled = len(range(0, N_STEPS, 4))
    assert len(sparse_trajectory) == n_sampled + 2
    for index in range(n_sampled):
        sparse_trajectory.seek(index)
        replayed_qpos = replay_scene.rigid_solver.get_state().arrays["rigid_info.qpos"]
        assert_equal(replayed_qpos, states[4 * index].arrays["rigid_info.qpos"])
    sparse_trajectory.seek(n_sampled)
    replayed_qpos = replay_scene.rigid_solver.get_state().arrays["rigid_info.qpos"]
    assert_equal(replayed_qpos, final_state.arrays["rigid_info.qpos"])

    # A file cut off before its first chunk holds no frame, and is rejected as a trajectory
    with open(cut_path, "wb") as file:
        file.write(data[: data.find(CHUNK_MAGIC)])
    with pytest.raises(gs.GenesisException, match="holds no frame"):
        Trajectory(cut_path, scene=replay_scene)
    # A file written in another version of the format is rejected by that version
    with open(cut_path, "wb") as file:
        file.write(b"GSTRAJ3\n" + data[len(b"GSTRAJ3\n") :])
    with pytest.raises(gs.GenesisException, match="version 3 of the trajectory format"):
        Trajectory(cut_path, scene=replay_scene)

    # The particle and finite element solvers log their state as well. They need substeps the rigid scene runs
    # without, so they fall in a scene of their own.
    deformable_scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=2e-3,
            substeps=10,
        ),
        show_viewer=show_viewer,
    )
    plane = deformable_scene.add_entity(
        gs.morphs.Plane(),
    )
    mpm_cube = deformable_scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(-0.3, 0.0, 0.2),
        ),
        material=gs.materials.MPM.Elastic(),
    )
    fem_cube = deformable_scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.3, 0.0, 0.2),
        ),
        material=gs.materials.FEM.Elastic(),
    )
    deformable_path = tmp_path / f"deformable{TRAJECTORY_FORMAT}"
    deformable_scene.start_recording(
        gs.recorders.TrajectoryFile(
            filename=str(deformable_path),
            mode="minimal",
        ),
    )
    deformable_scene.build(n_envs=n_envs)
    deformables_pos = []
    for i_step in range(N_STEPS):
        # Particles attached halfway are recorded with the frames from there on
        if i_step == N_STEPS // 2:
            mpm_cube.set_particle_constraints(True, plane.links[0].idx, stiffness=1e5)
        deformables_pos.append((mpm_cube.get_particles_pos(), fem_cube.get_verts_pos()))
        deformable_scene.step()
    final_mpm_pos = mpm_cube.get_particles_pos()
    deformable_scene.stop_recording()
    deformable_trajectory = gs.Scene.load_trajectory(deformable_path, show_viewer=show_viewer)
    replay_mpm_cube, replay_fem_cube = deformable_trajectory.scene.entities[1:]
    for index, (mpm_pos, fem_pos) in enumerate(deformables_pos):
        deformable_trajectory.seek(index)
        assert_equal(replay_mpm_cube.get_particles_pos(), mpm_pos)
        assert_equal(replay_fem_cube.get_verts_pos(), fem_pos)
    # A step from the last frame holds the particles attached as the recorded run did
    deformable_trajectory.scene.step()
    assert_equal(replay_mpm_cube.get_particles_pos(), final_mpm_pos)


@pytest.mark.required
@pytest.mark.parametrize("disable_zerocopy", [False, True])
def test_sap_lagged_friction_replay(disable_zerocopy, tmp_path, show_viewer):
    scene = gs.Scene(
        coupler_options=gs.options.SAPCouplerOptions(),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(-0.2, -0.06, 0.105),
            camera_lookat=(0.01, -0.01, 0.02),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            pos=(0.0, 0.0, 0.025),
            size=(0.05, 0.05, 0.05),
        ),
    )
    path = tmp_path / f"sap{TRAJECTORY_FORMAT}"
    scene.start_recording(
        gs.recorders.TrajectoryFile(
            filename=str(path),
        ),
    )
    # The recorder must keep its build-time choice when the context ends
    with gs.use_zerocopy.disabled() if disable_zerocopy else nullcontext():
        scene.build(n_envs=2, env_spacing=(0.1, 0.1))
    box.set_dofs_velocity(((1.0, 0.0, 0.0, 0.0, 0.0, 0.0), (0.0, -1.5, 0.0, 0.0, 0.0, 0.0)))
    # The second step scales sliding friction by the first step's normal impulses
    scene.step()
    speed = box.get_vel()[:, :2].norm(dim=-1)
    scene.step()
    assert (box.get_vel()[:, :2].norm(dim=-1) < speed).all()
    scene.stop_recording()

    trajectory = gs.Scene.load_trajectory(path, show_viewer=show_viewer)
    trajectory.seek(-2)
    trajectory.scene.step()
    replay_box = trajectory.scene.entities[1]
    assert_equal(replay_box.get_qpos(), box.get_qpos())
    assert_equal(replay_box.get_dofs_velocity(), box.get_dofs_velocity())


@pytest.mark.required
def test_trajectory_sparse_model_updates(mimic_hinges, tmp_path, show_viewer):
    N_ENVS = 64
    # Cross INFO_KEYFRAME_INTERVAL so both sparse IPAT patches and periodic INFO keyframe rollover are validated
    N_STEPS = INFO_KEYFRAME_INTERVAL + 6

    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            batch_dofs_info=True,
            batch_links_info=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, -1.5, 1.0),
            camera_lookat=(0.0, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            pos=(0.0, 0.0, 0.5),
            size=(0.1, 0.1, 0.1),
        ),
    )
    arm = scene.add_entity(
        gs.morphs.MJCF(
            file=ET.tostring(mimic_hinges, encoding="unicode"),
            pos=(0.5, 0.0, 0.0),
        ),
    )
    path = tmp_path / f"sparse_info{TRAJECTORY_FORMAT}"
    scene.start_recording(
        gs.recorders.TrajectoryFile(
            filename=str(path),
            mode="minimal",
        ),
    )
    scene.build(n_envs=N_ENVS)
    rigid = scene.rigid_solver

    # Record per-step sparse domain randomization on 2 environments plus an unbatched edit and a no-op edit
    masses, friction_ratios, kps, geom_frictions = [], [], [], []
    box_link = box.base_link.idx
    box_geom = box.geoms[0].idx
    arm_dofs = [arm.dof_start, arm.dof_start + 1]
    for i_step in range(N_STEPS):
        if i_step == 20:
            rigid.set_geoms_friction(0.42, geoms_idx=[box_geom])
        elif i_step == 35:
            # No-op rewrite of existing values must produce identical replay without corrupting patch chaining
            rigid.set_links_mass(rigid.get_links_mass([box_link], [0]), links_idx=[box_link], envs_idx=[0])
        elif i_step == 36:
            rigid.set_dofs_kp([[0.0, 0.0]], dofs_idx=arm_dofs, envs_idx=[0])
        elif i_step == 37:
            # Signed-zero sparse update (+0.0 -> -0.0) must be preserved bit-for-bit
            rigid.set_dofs_kp([[-0.0, 0.0]], dofs_idx=arm_dofs, envs_idx=[0])
        else:
            envs = [i_step % N_ENVS, (i_step + 7) % N_ENVS]
            rigid.set_links_mass([[1.0 + 0.05 * i_step], [2.0 + 0.05 * i_step]], links_idx=[box_link], envs_idx=envs)
            rigid.set_geoms_friction_ratio(
                [[0.5 + 0.01 * i_step], [0.8 + 0.01 * i_step]], geoms_idx=[box_geom], envs_idx=envs
            )
            rigid.set_dofs_kp(
                [[100.0 + i_step, 200.0 + i_step], [150.0 + i_step, 250.0 + i_step]],
                dofs_idx=arm_dofs,
                envs_idx=envs,
            )
        masses.append(rigid.get_links_mass())
        friction_ratios.append(rigid.get_geoms_friction_ratio())
        kps.append(rigid.get_dofs_kp(arm_dofs))
        geom_frictions.append(rigid.get_geoms_friction())
        scene.step()
    scene.stop_recording()

    trajectory = Trajectory(path, scene=scene)
    # Holding or mutating earlier frame() outputs must not alias or corrupt subsequent incremental patches
    frame_a = trajectory.frame(5)
    mass_a_copy = frame_a["RigidSolver.dyn_info.links.inertial_mass"].copy()
    frame_a["RigidSolver.dyn_info.links.inertial_mass"][:] = -999.0
    frame_b = trajectory.frame(6)
    assert_equal(frame_b["RigidSolver.dyn_info.links.inertial_mass"], masses[6].T)
    assert_equal(trajectory.frame(5)["RigidSolver.dyn_info.links.inertial_mass"], mass_a_copy)

    # Forward playback, backward seek, and random seek across the keyframe boundary all restore exact model parameters
    check_indices = list(range(N_STEPS)) + [
        N_STEPS - 1,
        INFO_KEYFRAME_INTERVAL,
        INFO_KEYFRAME_INTERVAL - 1,
        35,
        20,
        19,
        0,
        N_STEPS - 2,
        10,
    ]
    for index in check_indices:
        trajectory.seek(index)
        assert_equal(rigid.get_links_mass(), masses[index])
        assert_equal(rigid.get_geoms_friction_ratio(), friction_ratios[index])
        assert_equal(rigid.get_dofs_kp(arm_dofs), kps[index])
        if index == 37:
            assert torch.signbit(kps[37])[0, 0]
            assert_equal(torch.signbit(rigid.get_dofs_kp(arm_dofs)), torch.signbit(kps[37]))
        assert_equal(rigid.get_geoms_friction(), geom_frictions[index])

    # File size check: 70 sparse per-env edits must stay far smaller than storing 70 full INFO snapshots
    initial_info = trajectory.frame(0, frozenset((DataKind.INFO,)))
    full_info_bytes = sum(arr.nbytes for arr in initial_info.values())
    assert path.stat().st_size < 0.05 * N_STEPS * full_info_bytes


@pytest.mark.precision("32")
@pytest.mark.parametrize("n_envs", [0, pytest.param(2, marks=pytest.mark.required)])
def test_trajectory_replay_across_backends(n_envs, checkpoint_scene, load_trajectory_snapshot, show_viewer, tol):
    # The snapshot is a log recorded on CPU in single precision, replayed here on whatever backend the session runs
    trajectory = load_trajectory_snapshot(checkpoint_scene, n_envs=n_envs, n_steps=10, show_viewer=show_viewer)
    assert trajectory.n_envs == n_envs
    replay_scene = trajectory.scene
    for index in range(len(trajectory)):
        # The state read back is the one the file holds, whatever this backend stores its flags and floats as
        trajectory.seek(index)
        frame = trajectory.frame(index)
        state = replay_scene.rigid_solver.get_state()
        for name in (
            "rigid_info.qpos",
            "dyn_state.dofs.vel",
            "dyn_state.fixed_roots.pos",
            "dyn_state.fixed_roots.quat",
        ):
            assert_equal(state.arrays[name], frame[f"RigidSolver.{name}"])
        # This log comes from a CPU fp32 run. One step after a seek, on the current backend and precision, matches the
        # next recorded frame within the suite's tolerance.
        if index + 1 < len(trajectory):
            replay_scene.step()
            following_frame = trajectory.frame(index + 1)
            state = replay_scene.rigid_solver.get_state()
            for name in ("rigid_info.qpos", "dyn_state.dofs.vel"):
                assert_allclose(state.arrays[name], following_frame[f"RigidSolver.{name}"], tol=tol)


@pytest.mark.parametrize("n_envs", [0, pytest.param(2, marks=pytest.mark.required)])
def test_sensor_checkpoint_roundtrip(n_envs, tmp_path, show_viewer, tol):
    # Checkpointing a scene with stateful sensors (noisy/delayed IMU, resampled tactile probe, thermal grid with RC
    # filter and per-link temperatures) reproduces measured readings bit-for-bit, survives cross-zerocopy round trips,
    # supports partial-env set_state across differing ring cursors, and rejects non-checkpointable plugin arrays.
    scene = gs.Scene(show_viewer=show_viewer)
    scene.add_entity(gs.morphs.Plane())
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.045),
        ),
        name="box",
    )
    imu = box.add_sensor(
        gs.sensors.IMU(
            history_length=3,
            delay=0.02,
            jitter=0.005,
            acc_noise=(0.1, 0.1, 0.1),
            acc_random_walk=(0.05, 0.05, 0.05),
        )
    )
    probe = box.add_sensor(
        gs.sensors.ContactDepthProbe(
            probe_local_pos=((0.0, 0.0, -0.05), (0.0, 0.0, 0.05)),
            probe_radius=0.02,
            probe_radius_noise=0.003,
            probe_gain_resample_range=(0.8, 1.2),
            dead_taxel_probability=0.5,
            dead_taxel_value_range=(0.0, 0.01),
            history_length=2,
        )
    )
    temp = box.add_sensor(
        gs.sensors.TemperatureGrid(
            grid_size=(2, 2, 1),
            ambient_temperature=20.0,
            sensor_time_constant=0.05,
            simulate_all_link_temperatures=True,
            default_properties=gs.sensors.TemperatureProperties(
                base_temperature=20.0,
                conductivity=200.0,
                density=2000.0,
                specific_heat=1.0,
                emissivity=0.5,
            ),
            properties_dict={
                gs.indices.Entity.named("box"): gs.sensors.TemperatureProperties(
                    base_temperature=80.0,
                    conductivity=200.0,
                    density=2000.0,
                    specific_heat=1.0,
                    emissivity=0.5,
                ),
            },
        )
    )
    scene.build(n_envs=n_envs)

    for _ in range(4):
        scene.step()
    checkpoint = scene.__getstate__()
    for sensor in (imu, probe, temp):
        name = type(sensor).__name__
        assert name in checkpoint.sim.systems
        assert name not in checkpoint.sim.logs
    scene_bytes = pickle.dumps(scene)
    checkpoint_path = tmp_path / f"sensors{TRAJECTORY_FORMAT}"
    scene.save_checkpoint(checkpoint_path)
    imu_state_4 = imu._array.get_state()
    imu_read_4 = imu.read()

    for _ in range(3):
        scene.step()
    expected_imu = imu.read()
    expected_probe = probe.read()
    expected_temp = temp.read()
    expected_links_temp = temp.link_temperatures

    # Restore via __setstate__ after mutating INFO and resetting, then step 3 times: measured readings match bit-for-bit
    imu.set_bias(5.0)
    scene.reset()
    scene.__setstate__(checkpoint)
    for _ in range(3):
        scene.step()
    for actual, expected in zip(imu.read(), expected_imu):
        assert_equal(actual, expected)
    assert_equal(probe.read(), expected_probe)
    assert_equal(temp.read(), expected_temp)
    assert_equal(temp.link_temperatures, expected_links_temp)

    # Pickle and file checkpoint both recreate sensors from SceneDescription and resume bit-for-bit
    for resumed in (pickle.loads(scene_bytes), gs.Scene.load_checkpoint(checkpoint_path, show_viewer=show_viewer)):
        assert [type(s) for s in resumed.sensors] == [type(s) for s in scene.sensors]
        for _ in range(3):
            resumed.step()
        resumed_imu, resumed_probe, resumed_temp = resumed.sensors
        for actual, expected in zip(resumed_imu.read(), expected_imu):
            assert_equal(actual, expected)
        assert_equal(resumed_probe.read(), expected_probe)
        assert_equal(resumed_temp.read(), expected_temp)
        assert_equal(resumed_temp.link_temperatures, expected_links_temp)

    # Cross-mode zero-copy round-trip: a checkpoint saved with zero-copy disabled restores cleanly with zero-copy on
    with gs.use_zerocopy.disabled():
        scene.__setstate__(checkpoint)
        no_zc_checkpoint = scene.__getstate__()
    scene.reset()
    scene.__setstate__(no_zc_checkpoint)
    for _ in range(3):
        scene.step()
    for actual, expected in zip(imu.read(), expected_imu):
        assert_equal(actual, expected)
    assert_equal(probe.read(), expected_probe)
    assert_equal(temp.read(), expected_temp)

    # Partial-env set_state across differing ring cursors restores env 0's history while preserving env 1 untouched
    if n_envs > 1:
        imu_read_7 = imu.read()
        imu._array.set_state(imu_state_4, envs_idx=[0])
        restored = imu.read()
        for leaf_restored, leaf_4, leaf_7 in zip(restored, imu_read_4, imu_read_7):
            assert_equal(leaf_restored[0], leaf_4[0])
            assert_equal(leaf_restored[1], leaf_7[1])


@pytest.mark.required
def test_uncheckpointable_custom_sensor_rejected(show_viewer):
    # External SensorArray subclasses inherit is_checkpointable=False and must fail explicitly instead of silently
    # dropping private state during a checkpoint.
    class CustomOptions(gs.options.sensors.SensorOptions):
        pass

    class CustomArray(SensorArray[CustomOptions, torch.Tensor]):
        def _get_field_specs(self, sensor):
            return FieldSpec((1,))

        def _update_cache(self):
            pass

    class CustomSensor(Sensor[CustomOptions, CustomArray]):
        pass

    scene = gs.Scene(show_viewer=show_viewer)
    scene.add_entity(gs.morphs.Plane())
    scene.add_sensor(CustomOptions())
    scene.build()
    with pytest.raises(gs.GenesisException, match="cannot be checkpointed yet"):
        scene.__getstate__()


@pytest.mark.required
def test_sensors_export_and_load(mimic_hinges, tmp_path, show_viewer):
    # Every built-in sensor family and option type (patterns, nested probe grids, crosstalk kernels, temperature
    # material tables, lens/lights cameras, static/entity/link anchors) round-trips through Scene.export/Scene.load
    # with an unchanged description digest and bit-identical readings.
    scene = gs.Scene(show_viewer=show_viewer)
    scene.add_entity(
        gs.morphs.Plane(),
        name="ground",
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.045),
        ),
        name="box",
    )
    arm = scene.add_entity(
        gs.morphs.MJCF(
            file=ET.tostring(mimic_hinges, encoding="unicode"),
            pos=(0.5, 0.0, 0.4),
        ),
        name="arm",
    )

    grid_pos = (
        ((-0.02, -0.02, -0.05), (0.02, -0.02, -0.05)),
        ((-0.02, 0.02, -0.05), (0.02, 0.02, -0.05)),
    )
    grid_normals = (((0.0, 0.0, -1.0), (0.0, 0.0, -1.0)), ((0.0, 0.0, -1.0), (0.0, 0.0, -1.0)))
    crosstalk = np.array([[0.05, 0.1, 0.05], [0.1, 0.4, 0.1], [0.05, 0.1, 0.05]], dtype=np.float64)

    # Static, entity-attached, and link-attached anchors across all built-in sensor types
    scene.add_sensor(
        gs.sensors.IMU(
            pos_offset=(0.0, 0.0, 0.2),
            acc_cross_axis_coupling=((1.0, 0.01, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            gyro_cross_axis_coupling=(0.01, 0.02, 0.03),
            mag_cross_axis_coupling=0.02,
        )
    )
    arm.links[1].add_sensor(
        gs.sensors.IMU(
            pos_offset=(0.01, 0.0, 0.0),
            euler_offset=(0.0, 0.0, 90.0),
        )
    )
    box.add_sensor(gs.sensors.Contact(filter_link_idx=gs.indices.Entity.named("arm")))
    box.add_sensor(gs.sensors.ContactForce(filter_link_idx=(gs.indices.Entity.named("arm"),)))
    arm.add_sensor(gs.sensors.JointTorque(dofs_idx_local=gs.indices.Dof.at([0])))
    scene.add_sensor(
        gs.sensors.Raycaster(
            pattern=gs.sensors.GridPattern(resolution=0.2, size=(0.4, 0.4), direction=(0.0, 0.0, -1.0)),
            pos_offset=(0.0, 0.0, 0.5),
            return_world_frame=True,
        )
    )
    box.add_sensor(
        gs.sensors.Raycaster(
            pattern=gs.sensors.SphericalPattern(fov=(90.0, (-15.0, 15.0)), n_points=(4, 3)),
            return_points=False,
        )
    )
    box.add_sensor(
        gs.sensors.Raycaster(
            pattern=gs.sensors.SphericalPattern(angles=((-30.0, 0.0, 30.0), (-10.0, 10.0))),
        )
    )
    box.add_sensor(
        gs.sensors.DepthCamera(
            pattern=gs.sensors.DepthCameraPattern(res=(8, 6), fov_horizontal=60.0),
        )
    )
    box.add_sensor(
        gs.sensors.ContactProbe(
            probe_local_pos=grid_pos,
            probe_radius=((0.02, 0.02), (0.02, 0.0)),
            contact_depth_query="raycast",
        )
    )
    box.add_sensor(
        gs.sensors.ContactDepthProbe(
            probe_local_pos=((0.0, 0.0, -0.05), (0.0, 0.0, 0.05)),
            probe_radius=(0.02, 0.015),
        )
    )
    box.add_sensor(
        gs.sensors.KinematicTaxel(
            probe_local_pos=grid_pos,
            probe_radius=0.02,
            crosstalk_kernel=crosstalk,
        )
    )
    box.add_sensor(
        gs.sensors.SurfaceDistanceProbe(
            probe_local_pos=((0.0, 0.0, -0.05),),
            probe_radius=0.3,
            track_link_idx=gs.indices.Entity.named("ground"),
        )
    )
    box.add_sensor(
        gs.sensors.ElastomerTaxel(
            probe_local_pos=grid_pos,
            probe_local_normal=grid_normals,
            probe_radius=0.02,
            track_link_idx=gs.indices.Entity.named("ground"),
            n_sample_points=16,
            compressibility=0.5,
        )
    )
    box.add_sensor(
        gs.sensors.ProximityTaxel(
            probe_local_pos=((0.0, 0.0, -0.05), (0.01, 0.0, -0.05)),
            probe_local_normal=((0.0, 0.0, -1.0), (0.0, 0.0, -1.0)),
            probe_radius=0.02,
            track_link_idx=gs.indices.Entity.named("ground"),
            n_sample_points=16,
        )
    )
    box.add_sensor(
        gs.sensors.TemperatureGrid(
            grid_size=(2, 1, 1),
            heat_generation=(((1.0,),), ((2.0,),)),
            default_properties=gs.sensors.TemperatureProperties(base_temperature=22.0),
            properties_dict={
                gs.indices.Entity.named("box"): gs.sensors.TemperatureProperties(base_temperature=60.0),
                gs.indices.Entity.named("arm").select(gs.indices.Link.named(arm.links[1].name)): (
                    gs.sensors.TemperatureProperties(base_temperature=35.0)
                ),
            },
        )
    )
    box.add_sensor(
        gs.sensors.RasterizerCameraOptions(
            res=(16, 16),
            model="fisheye",
            lens=gs.options.FisheyeLens.equidistant((16, 16), 180.0),
        )
    )

    exported = tmp_path / f"all_sensors{SCENE_FORMAT}"
    scene.export(exported)
    restored = gs.Scene.load(exported, show_viewer=show_viewer)
    assert description_digest(restored._desc) == description_digest(scene._desc)
    assert [type(s) for s in restored.sensors] == [type(s) for s in scene.sensors]
    assert [s.desc.anchor for s in restored.sensors] == [s.desc.anchor for s in scene.sensors]
    assert restored.sensors[0].desc.anchor is None
    assert restored.sensors[1].desc.anchor == LinkAnchor(entity_name="arm", link_idx_local=1)
    assert restored.sensors[2].desc.anchor == EntityAnchor(entity_name="box")

    scene.build(n_envs=2)
    restored.build(n_envs=2)
    for _ in range(3):
        scene.step()
        restored.step()
    for orig, loaded in zip(scene.sensors[:-1], restored.sensors[:-1]):
        orig_data, loaded_data = orig.read(), loaded.read()
        if isinstance(orig_data, tuple):
            for a, b in zip(orig_data, loaded_data):
                if a is not None:
                    assert_equal(b, a)
        else:
            assert_equal(loaded_data, orig_data)


@pytest.mark.required
def test_scene_state_replay(tmp_path, show_viewer, tol):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.01,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.8, -1.0, 0.7),
            camera_lookat=(0.15, 0.0, 0.2),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.099),
            size=(0.2, 0.2, 0.2),
        ),
    )
    # A second box in free fall isolates the one-step force and its delayed measurement from the contact
    free_box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.3, 0.0, 0.4),
            size=(0.1, 0.1, 0.1),
        ),
        material=gs.materials.Rigid(
            rho=1000.0,
        ),
    )
    imu = free_box.add_sensor(
        options=gs.sensors.IMU(
            history_length=4,
            delay=0.01,
            jitter=0.005,
            acc_noise=(0.1, 0.1, 0.1),
            acc_random_walk=(0.05, 0.05, 0.05),
        ),
    )
    path = tmp_path / f"warm{TRAJECTORY_FORMAT}"
    scene.start_recording(
        rec_options=gs.recorders.TrajectoryFile(
            filename=str(path),
            mode="exact",
        ),
    )
    scene.build(n_envs=2)
    scene.step()
    state = scene.get_state()
    imu_before = imu.read()

    # A fresh reset must reproduce first contact while the other environment continues to settle
    envs_mask = torch.tensor([True, False], device=gs.device)
    first_velocity = box.get_dofs_velocity(envs_idx=0)
    scene.reset(envs_idx=envs_mask)
    scene.step()
    assert_equal(box.get_dofs_velocity(envs_idx=0), first_velocity)
    second_velocity = box.get_dofs_velocity(envs_idx=1)

    # Even a long sequence of edits in one environment must preserve the other's contact warm starts
    scene.reset(state)
    for _ in range(40):
        box.set_pos(pos=(0.0, 0.0, 0.0995), envs_idx=1)
    free_box.apply_links_external_wrench(force=(1.0, 0.0, 0.0))
    scene.step()
    scene.stop_recording()
    qpos = box.get_qpos()
    velocity = box.get_dofs_velocity()
    assert_equal(velocity[0], second_velocity[0])
    # A force of 1 N on the 1 kg box acts for one step
    speed = free_box.get_vel()[:, 0]
    assert_allclose(speed, scene.dt, tol=tol)
    imu_after = imu.read()
    consumed = scene.get_state()
    scene.step()
    imu_next = imu.read()

    # Capture the same edit before the force is consumed, then restore it after it has expired
    scene.reset(state)
    box.set_pos(pos=(0.0, 0.0, 0.0995), envs_idx=1)
    free_box.apply_links_external_wrench(force=(1.0, 0.0, 0.0))
    pending = scene.get_state()
    scene.step()
    scene.reset(pending)
    scene.step()
    assert_equal(box.get_qpos(), qpos)
    assert_equal(box.get_dofs_velocity(), velocity)
    assert_equal(free_box.get_vel()[:, 0], speed)

    # Rewind only the first environment. Its delayed samples and noise stream must follow its own clock
    scene.reset(pending, envs_idx=envs_mask)
    for actual, saved, live in zip(imu.read(), imu_before, imu_after, strict=True):
        assert_equal(actual[0], saved[0])
        assert_equal(actual[1], live[1])
    scene.step()
    for actual, saved, live in zip(imu.read(), imu_after, imu_next, strict=True):
        assert_equal(actual[0], saved[0])
        assert_equal(actual[1], live[1])
    assert_equal(free_box.get_vel()[:, 0], speed)

    # The saved force has expired. Only the environment left untouched keeps the new force
    free_box.apply_links_external_wrench(force=(1.0, 0.0, 0.0))
    scene.reset(consumed, envs_idx=envs_mask)
    scene.step()
    assert_equal(free_box.get_vel()[:, 0], desired=torch.stack((speed[0], 2 * speed[1])))

    # Rewinding the first environment must leave the edit in the second pending in the checkpoint.
    scene.reset(state)
    box.set_pos(pos=(0.0, 0.0, 0.0995), envs_idx=1)
    scene.reset(state, envs_idx=envs_mask)
    checkpoint = scene.__getstate__()
    scene.__setstate__(checkpoint)
    scene.step()
    assert_equal(box.get_qpos(), qpos)
    assert_equal(box.get_dofs_velocity(), velocity)

    # An exact frame with a missing flag must fail before replay alters the scene.
    data = path.read_bytes()
    field = b"Simulator.RigidSolver.is_modified"
    assert field in data
    damaged = tmp_path / f"damaged{TRAJECTORY_FORMAT}"
    damaged.write_bytes(data.replace(field, field[:-1] + b"_", 1))
    with pytest.raises(gs.GenesisException, match="is_modified"):
        Trajectory(damaged, scene=scene).seek(-2)

    trajectory = gs.Scene.load_trajectory(path, show_viewer=show_viewer)
    trajectory.seek(-2)
    trajectory.scene.step()
    replay_box = trajectory.scene.entities[1]
    assert_equal(replay_box.get_qpos(), qpos)
    assert_equal(replay_box.get_dofs_velocity(), velocity)

    # The rebuilt scene has its own sensor storage
    trajectory.scene.reset(state)
    for actual, expected in zip(trajectory.scene.sensors[0].read(), imu_before, strict=True):
        assert_equal(actual, expected)
