import importlib.metadata
import io
import os
import sys
from contextlib import nullcontext

import numpy as np
import pygltflib
import pytest
import trimesh
from PIL import Image

import coacd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.gltf as gltf_utils
import genesis.utils.mesh as mu
from genesis.engine.render_context import DynamicMesh
from genesis.utils.assets import get_asset_path
from genesis.utils.mesh import MjcfAsset, PrimitiveAsset
from genesis.utils.misc import tensor_to_array

from ..utils.assertions import assert_allclose, assert_equal
from .conftest import (
    check_gs_textures,
    check_gs_tm_meshes,
    check_gs_tm_textures,
)

# ==================== Scale Tests ====================


@pytest.mark.required
@pytest.mark.parametrize("scale", [(0.5, 2.0, 8.0), (2.0, 2.0, 2.0)])
@pytest.mark.parametrize("mesh_file", ["meshes/camera/camera.glb", "meshes/axis.obj"])
def test_morph_scale(scale, mesh_file, mesh_urdf):
    scene = gs.Scene(show_viewer=False)
    obj_orig = scene.add_entity(
        morph=gs.morphs.Mesh(
            file=mesh_file,
            file_meshes_are_zup=False,
            pos=(0, 0, 1.0),
            scale=1.0,
            convexify=False,
            fixed=True,
        ),
        surface=gs.surfaces.Default(
            color=(1.0, 0.0, 0.0, 1.0),
        ),
    )
    for vgeom in obj_orig.vgeoms:
        mesh_orig = vgeom.vmesh.trimesh
        mesh_orig.apply_transform(mu.Y_UP_TRANSFORM)
        mesh_orig.apply_scale(scale)

    obj_scaled = scene.add_entity(
        morph=gs.morphs.Mesh(
            file=mesh_file,
            file_meshes_are_zup=True,
            pos=(0, 0, 1.0),
            scale=scale,
            convexify=False,
            fixed=True,
        ),
        surface=gs.surfaces.Default(
            color=(0.0, 1.0, 0.0, 1.0),
        ),
    )
    assert obj_orig.n_vgeoms == obj_scaled.n_vgeoms

    is_isotropic = np.unique(scale).size == 1
    with nullcontext() if is_isotropic else pytest.raises(gs.GenesisException):
        robot_scaled = scene.add_entity(
            gs.morphs.URDF(
                file=mesh_urdf,
                file_meshes_are_zup=True,
                pos=(0, 0, 1.0),
                scale=scale,
                convexify=False,
                fixed=True,
            ),
            surface=gs.surfaces.Default(
                color=(0.0, 0.0, 1.0, 1.0),
            ),
        )
        assert robot_scaled.n_vgeoms == obj_scaled.n_vgeoms

    for i_vg in range(obj_orig.n_vgeoms):
        vgeom_orig = obj_orig.vgeoms[i_vg]
        mesh_orig = vgeom_orig.vmesh.trimesh.copy()
        w_pos_orig, w_quat_orig = gu.transform_pos_quat_by_trans_quat(
            vgeom_orig.init_pos, vgeom_orig.init_quat, obj_orig.base_link.desc.pos, obj_orig.base_link.desc.quat
        )
        mesh_orig.apply_transform(gu.trans_quat_to_T(w_pos_orig, w_quat_orig))

        vgeom_scaled = obj_scaled.vgeoms[i_vg]
        mesh_scaled = vgeom_scaled.vmesh.trimesh.copy()
        w_pos_scaled, w_quat_scaled = gu.transform_pos_quat_by_trans_quat(
            vgeom_scaled.init_pos, vgeom_scaled.init_quat, obj_scaled.base_link.desc.pos, obj_scaled.base_link.desc.quat
        )
        mesh_scaled.apply_transform(gu.trans_quat_to_T(w_pos_scaled, w_quat_scaled))
        assert_allclose(mesh_orig.vertices, mesh_scaled.vertices, tol=gs.EPS)

        if is_isotropic:
            vgeom_robot = robot_scaled.vgeoms[i_vg]
            mesh_robot_scaled = vgeom_robot.vmesh.trimesh.copy()
            w_pos_robot, w_quat_robot = gu.transform_pos_quat_by_trans_quat(
                vgeom_robot.init_pos,
                vgeom_robot.init_quat,
                robot_scaled.base_link.desc.pos,
                robot_scaled.base_link.desc.quat,
            )
            mesh_robot_scaled.apply_transform(gu.trans_quat_to_T(w_pos_robot, w_quat_robot))
            assert_allclose(mesh_robot_scaled.vertices, mesh_scaled.vertices, tol=gs.EPS)


@pytest.mark.required
@pytest.mark.parametrize("mesh_file", ["meshes/glb/combined_transform.glb", "meshes/yup_zup_coverage/cannon_y_-z.stl"])
def test_urdf_scale(mesh_urdf, show_viewer):
    SCALE_FACTOR = 2.0

    scene = gs.Scene(
        show_viewer=show_viewer,
        show_FPS=False,
    )
    obj_1 = scene.add_entity(
        gs.morphs.URDF(
            file=mesh_urdf,
            convexify=False,
            fixed=True,
        ),
    )
    mesh_1 = obj_1.vgeoms[0].vmesh.trimesh
    obj_2 = scene.add_entity(
        gs.morphs.URDF(
            file=mesh_urdf,
            scale=SCALE_FACTOR,
            convexify=False,
            fixed=True,
        ),
    )
    mesh_2 = obj_2.vgeoms[0].vmesh.trimesh

    assert_allclose(SCALE_FACTOR * mesh_1.extents, mesh_2.extents, tol=gs.EPS)


@pytest.mark.required
def test_collada_length_units(collada_unit_assets, monkeypatch):
    # pycollada parses COLLADA float_array sources as float32, bounding vertex and derived-mass precision.
    COLLADA_TOL = 5e-7
    unit_urdfs, scaled_mm_urdf, multi_mm_urdf, dae_paths, zero_unit_dae = collada_unit_assets

    scene = gs.Scene()
    urdf_entities = [
        (
            label,
            scene.add_entity(
                morph=gs.morphs.URDF(
                    file=urdf_xml,
                    fixed=True,
                ),
            ),
        )
        for label, urdf_xml in unit_urdfs
    ]
    scaled_entity = scene.add_entity(
        morph=gs.morphs.URDF(
            file=scaled_mm_urdf,
            scale=0.5,
            fixed=True,
        ),
    )
    multi_entity = scene.add_entity(
        morph=gs.morphs.URDF(
            file=multi_mm_urdf,
            convexify=False,
            fixed=True,
        ),
    )
    mesh_entities = [
        (
            label,
            scene.add_entity(
                morph=gs.morphs.Mesh(
                    file=dae_path,
                    fixed=True,
                ),
            ),
        )
        for label, dae_path in dae_paths
    ]
    scene.build()

    for label, entity in urdf_entities:
        base_vmesh = entity.links[0].vgeoms[0].vmesh.trimesh
        base_cmesh = entity.links[0].geoms[0].mesh.trimesh
        tip_vmesh = entity.links[1].vgeoms[0].vmesh.trimesh
        assert_allclose(base_vmesh.extents, (0.1, 0.1, 0.1), tol=COLLADA_TOL, err_msg=label)
        assert_allclose(base_cmesh.extents, (0.1, 0.1, 0.1), tol=COLLADA_TOL, err_msg=label)
        assert_allclose(tip_vmesh.extents, (0.1, 0.1, 0.1), tol=COLLADA_TOL, err_msg=label)
        assert_allclose(entity.links[0].get_mass(), 1.0, tol=COLLADA_TOL, err_msg=label)
        assert_allclose(entity.links[1].get_mass(), 1.5, tol=COLLADA_TOL, err_msg=label)
        # Non-geometric authored normal catches loss of cached vertex normals on unit scaling.
        assert_allclose(base_vmesh.vertex_normals, (0.0, 0.6, 0.8), tol=COLLADA_TOL, err_msg=label)

    assert_allclose(scaled_entity.vgeoms[0].vmesh.trimesh.extents, (0.1, 0.15, 0.2), tol=COLLADA_TOL)
    assert_allclose(scaled_entity.geoms[0].mesh.trimesh.extents, (0.1, 0.15, 0.2), tol=COLLADA_TOL)

    assert len(multi_entity.vgeoms) == 2
    assert_allclose(multi_entity.vgeoms[0].vmesh.trimesh.centroid, (0.2, 0.0, 0.0), tol=COLLADA_TOL)
    assert_allclose(multi_entity.vgeoms[1].vmesh.trimesh.centroid, (0.1, 0.3, 0.0), tol=COLLADA_TOL)
    for vgeom in multi_entity.vgeoms:
        assert_allclose(vgeom.vmesh.trimesh.extents, (0.1, 0.1, 0.1), tol=COLLADA_TOL)
    assert_allclose(
        multi_entity.geoms[0].mesh.trimesh.bounds, ((0.05, -0.05, -0.05), (0.25, 0.35, 0.05)), tol=COLLADA_TOL
    )

    for label, entity in mesh_entities:
        assert_allclose(entity.vgeoms[0].vmesh.trimesh.extents, (0.1, 0.1, 0.1), tol=COLLADA_TOL, err_msg=label)
        assert_allclose(entity.geoms[0].mesh.trimesh.extents, (0.1, 0.1, 0.1), tol=COLLADA_TOL, err_msg=label)

    with pytest.raises(gs.GenesisException):
        gs.Scene().add_entity(morph=gs.morphs.Mesh(file=zero_unit_dae))

    for invalid_unit in ("bogus", 42):
        invalid_mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        invalid_mesh.metadata["units"] = invalid_unit
        monkeypatch.setattr(trimesh, "load", lambda file_obj, *_args, _m=invalid_mesh, **_kwargs: _m)
        with pytest.raises(gs.GenesisException):
            mu.load_trimesh("invalid_unit.dae")

    mm_box = trimesh.creation.box(extents=(100.0, 100.0, 100.0))
    mm_box.metadata["units"] = "millimeters"
    mm_scene = trimesh.Scene(mm_box, metadata={"units": "millimeters"})
    monkeypatch.setattr(trimesh, "load", lambda file_obj, *_args, **_kwargs: mm_scene)
    loaded_scene = mu.load_trimesh("scene_meta.3mf")
    assert loaded_scene.units == "meters"
    assert loaded_scene.metadata["units"] == "meters"
    assert_allclose(loaded_scene.extents, (0.1, 0.1, 0.1), tol=COLLADA_TOL)


# ==================== Y-Up Coordinate Tests ====================


@pytest.mark.slow  # ~200s
@pytest.mark.required
def test_mesh_yup(show_viewer):
    scene = gs.Scene(show_viewer=show_viewer)

    glb_y = scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/yup_zup_coverage/cannon_y.glb",
            convexify=False,
            fixed=True,
            file_meshes_are_zup=False,
        ),
    )
    glb_z = scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/yup_zup_coverage/cannon_z.glb",
            convexify=False,
            fixed=True,
            file_meshes_are_zup=True,
        ),
    )
    stl_y = scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/yup_zup_coverage/cannon_y_-z.stl",
            convexify=False,
            fixed=True,
            file_meshes_are_zup=False,
        ),
    )
    stl_z = scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/yup_zup_coverage/cannon_z_y.stl",
            convexify=False,
            fixed=True,
        ),
    )
    obj_y = scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/yup_zup_coverage/cannon_y_-z.obj",
            convexify=False,
            fixed=True,
            file_meshes_are_zup=False,
        ),
    )
    obj_z = scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/yup_zup_coverage/cannon_z_y.obj",
            convexify=False,
            fixed=True,
        ),
    )

    if show_viewer:
        scene.build()

    assert not glb_y.vgeoms[0].vmesh.metadata["imported_as_zup"]
    assert not glb_z.vgeoms[0].vmesh.metadata["imported_as_zup"]
    assert not stl_y.vgeoms[0].vmesh.metadata["imported_as_zup"]
    assert stl_z.vgeoms[0].vmesh.metadata["imported_as_zup"]
    assert not obj_y.vgeoms[0].vmesh.metadata["imported_as_zup"]
    assert obj_z.vgeoms[0].vmesh.metadata["imported_as_zup"]

    bounding_boxes = []
    for entity in (glb_y, glb_z, stl_y, stl_z, obj_y, obj_z):
        tmeshes = []
        for vgeom in entity.vgeoms:
            tmesh = vgeom.vmesh.trimesh.copy()
            w_pos, w_quat = gu.transform_pos_quat_by_trans_quat(
                vgeom.init_pos, vgeom.init_quat, vgeom.link.desc.pos, vgeom.link.desc.quat
            )
            tmesh.apply_transform(gu.trans_quat_to_T(w_pos, w_quat))
            tmeshes.append(tmesh)
        combined = trimesh.util.concatenate(tmeshes)
        assert_allclose(combined.centroid, (-0.0138, -0.1968, 0.3812), tol=2e-3)
        bounding_boxes.append(combined.bounding_box.bounds)
    # FIXME: The STL files are actually different from the glTF...
    # assert_allclose(np.diff(bounding_boxes, axis=0), 0.0, tol=0.001)


@pytest.mark.required
@pytest.mark.parametrize(
    "mesh_file, file_meshes_are_zup",
    [("meshes/yup_zup_coverage/cannon_z.glb", True), ("meshes/yup_zup_coverage/cannon_y_-z.stl", False)],
)
def test_urdf_yup(file_meshes_are_zup, mesh_urdf, show_viewer):
    scene = gs.Scene(show_viewer=show_viewer)
    robot = scene.add_entity(
        gs.morphs.URDF(
            file=mesh_urdf,
            convexify=False,
            fixed=True,
            file_meshes_are_zup=file_meshes_are_zup,
        ),
    )

    if show_viewer:
        scene.build()

    tmeshes = []
    for vgeom in robot.vgeoms:
        tmesh = vgeom.vmesh.trimesh.copy()
        tmesh.apply_transform(gu.trans_quat_to_T(vgeom.link.desc.pos, vgeom.link.desc.quat))
        tmeshes.append(tmesh)
    combined = trimesh.util.concatenate(tmeshes)
    assert_allclose(combined.centroid, (-0.0138, -0.1968, 0.3812), tol=2e-3)


# ==================== Geometry Parsing Tests ====================


@pytest.mark.required
@pytest.mark.parametrize(
    "mesh_file, color",
    [
        ("meshes/1707/base_link.stl", (255, 255, 255, 255)),
        ("urdf/allegro_hand/meshes/visual/link_3.0.obj", (1, 1, 1, 255)),
    ],
)
def test_urdf_mesh_processing(mesh_path, mesh_urdf, color, show_viewer):
    scene = gs.Scene(
        show_viewer=show_viewer,
        show_FPS=False,
    )
    obj = scene.add_entity(
        gs.morphs.Mesh(
            file=mesh_path,
        ),
    )
    robot = scene.add_entity(
        gs.morphs.URDF(
            file=mesh_urdf,
        ),
    )

    tmesh_obj_col = obj.geoms[0].mesh.trimesh
    tmesh_obj_vis = obj.vgeoms[0].vmesh.trimesh
    tmesh_robot_vis = robot.vgeoms[0].vmesh.trimesh

    assert len(tmesh_obj_col.vertices) != len(tmesh_obj_vis.vertices)
    assert len(tmesh_obj_vis.vertices) == len(tmesh_robot_vis.vertices)
    assert len(tmesh_obj_vis.faces) == len(tmesh_robot_vis.faces)

    tmesh = trimesh.Trimesh(vertices=tmesh_obj_vis.vertices, faces=tmesh_obj_vis.faces, process=True)
    assert len(tmesh.vertices) != len(tmesh_obj_vis.vertices)

    # An OBJ takes its color from its material library, reached through a symlink of the Hugging Face cache, and an STL
    # takes the default color
    for vgeom in (obj.vgeoms[0], robot.vgeoms[0]):
        assert_equal(vgeom.vmesh.trimesh.visual.vertex_colors, color)


@pytest.mark.required
@pytest.mark.parametrize("precision", ["32"])
@pytest.mark.parametrize(
    "glb_file",
    [
        "meshes/glb/combined_srt.glb",
        "meshes/glb/combined_transform.glb",
        "normal_accessor_zero_glb",
        "texcoord_0_accessor_zero_glb",
        "texcoord_1_accessor_zero_glb",
        "triangle_strip_nodes_glb",
        "non_uniform_node_scale_glb",
    ],
)
def test_glb_parse_geometry(request, glb_file, tol):
    # An asset-relative path resolves through the dataset. A bare name is the fixture generating the file.
    if "/" in glb_file:
        glb_path = get_asset_path(glb_file)
    else:
        glb_path = request.getfixturevalue(glb_file)
    gs_meshes = gltf_utils.parse_mesh_glb(
        glb_path,
        group_by_material=False,
        scale=None,
        is_mesh_zup=True,
        surface=gs.surfaces.Default(),
    )

    tm_scene = trimesh.load(glb_path, process=False)
    # A mesh whose primitives all declare NORMAL carries authored normals, which map through the inverse transpose
    # of the node transform's linear part. 'apply_transform' maps the normals it holds through the linear part
    # itself, so the authored ones are mapped here and written back over its result. A mesh declaring none leaves
    # its normals to be derived from the geometry, which both parsers do once the node transform is applied.
    glb = pygltflib.GLTF2().load(glb_path)
    authored_normals_names = {
        mesh.name for mesh in glb.meshes if all(prim.attributes.NORMAL is not None for prim in mesh.primitives)
    }
    tm_meshes = {}
    for node_name in tm_scene.graph.nodes_geometry:
        transform, geometry_name = tm_scene.graph[node_name]
        ts_mesh = tm_scene.geometry[geometry_name].copy(include_cache=True)
        normals = None
        if geometry_name in authored_normals_names:
            normals = ts_mesh.vertex_normals @ np.linalg.inv(transform[:3, :3])
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        ts_mesh = ts_mesh.apply_transform(transform)
        if normals is not None:
            ts_mesh.vertex_normals = normals
        tm_meshes[geometry_name] = ts_mesh
    assert len(tm_meshes) == len(gs_meshes)

    for gs_mesh in gs_meshes:
        mesh_name = gs_mesh.metadata["name"]
        tm_mesh = tm_meshes[mesh_name]
        check_gs_tm_meshes(gs_mesh, tm_mesh, mesh_name, tol, tol)


@pytest.mark.required
@pytest.mark.parametrize(
    "glb_file", ["meshes/glb/tycoon_draco_no_normal.glb", "meshes/glb/tycoon_with_normal_draco.glb"]
)
def test_glb_draco_missing_normals_texcoord(glb_file):
    # Normals and tex_coord are not always present in GLB files, typically for Draco-compressed ones.
    glb_path = get_asset_path(glb_file)
    gs_meshes = gltf_utils.parse_mesh_glb(
        glb_path,
        group_by_material=False,
        scale=None,
        is_mesh_zup=True,
        surface=gs.surfaces.Default(),
    )

    assert len(gs_meshes) > 0, "Expected at least one mesh"
    for gs_mesh in gs_meshes:
        verts = gs_mesh.trimesh.vertices
        faces = gs_mesh.trimesh.faces
        assert verts.shape[0] > 0, "Mesh has no vertices"
        assert verts.shape[1] == 3, "Vertices should be 3D"
        assert faces.shape[0] > 0, "Mesh has no faces"
        assert faces.shape[1] == 3, "Faces should be triangles"


@pytest.mark.required
def test_glb_material_variants(material_variants_glb):
    gs_meshes = gltf_utils.parse_mesh_glb(
        material_variants_glb,
        group_by_material=True,
        scale=None,
        is_mesh_zup=True,
        surface=gs.surfaces.Default(),
    )
    assert len(gs_meshes) == 6

    # Material 0 reads the float set 0 and material 1 the normalized set 1, so every mesh carries the authored UVs,
    # with V flipped to the image-space convention
    expected_uvs = np.array([[0.125, 0.75], [0.375, 0.5], [0.625, 0.25]], dtype=np.float32)
    for gs_mesh in gs_meshes:
        assert_allclose(gs_mesh.trimesh.visual.uv, expected_uvs, tol=1.0 / np.iinfo(np.uint16).max)

    # A masked material splits the alpha ramp at its cutoff, taken after the alpha factor: 0.6 of full opacity is
    # 153, between the third and the fourth texel, and a factor of 0.6 leaves only the last texel at 0.5 or above.
    # A blended material keeps the ramp and an opaque one discards it.
    expected_opacities = {
        "masked": [0, 0, 0, 255, 255],
        "masked_factor": [0, 0, 0, 0, 255],
        "blended": [0, 64, 128, 192, 255],
        "opaque": [255, 255, 255, 255, 255],
    }
    opacities = {
        gs_mesh.metadata["name"]: gs_mesh.surface.opacity_texture.image_array[0]
        for gs_mesh in gs_meshes
        if gs_mesh.metadata["name"] in expected_opacities
    }
    assert opacities.keys() == expected_opacities.keys()
    for material_name, expected in expected_opacities.items():
        assert_equal(opacities[material_name], expected, err_msg=material_name)


# ==================== Material/Texture Parsing Tests ====================


@pytest.mark.required
@pytest.mark.parametrize("glb_file", ["meshes/glb/chopper.glb"])
def test_glb_parse_material(glb_file):
    glb_file = get_asset_path(glb_file)
    gs_meshes = gltf_utils.parse_mesh_glb(
        glb_file,
        group_by_material=True,
        scale=None,
        is_mesh_zup=True,
        surface=gs.surfaces.Default(),
    )

    tm_scene = trimesh.load(glb_file, process=False)
    tm_materials = {}
    for geometry_name in tm_scene.geometry:
        ts_mesh = tm_scene.geometry[geometry_name]
        ts_material = ts_mesh.visual.material.copy()
        tm_materials[ts_material.name] = ts_material

    assert len(tm_materials) == len(gs_meshes)
    for gs_mesh in gs_meshes:
        material_name = gs_mesh.metadata["name"]
        tm_material = tm_materials[material_name]
        gs_material = gs_mesh.surface

        assert isinstance(tm_material, trimesh.visual.material.PBRMaterial)
        check_gs_tm_textures(
            gs_material.texture,
            tm_material.baseColorFactor,
            np.array(tm_material.baseColorTexture),
            1.0,
            3,
            material_name,
            "color",
        )

        if tm_material.metallicRoughnessTexture is not None:
            tm_mr_image = np.array(tm_material.metallicRoughnessTexture)
            tm_roughness_image = tm_mr_image[:, :, 1]
            tm_metallic_image = tm_mr_image[:, :, 2]
        else:
            tm_roughness_image, tm_metallic_image = None, None
        check_gs_tm_textures(
            gs_material.roughness_texture,
            tm_material.roughnessFactor,
            tm_roughness_image,
            1.0,
            1,
            material_name,
            "roughness",
        )
        check_gs_tm_textures(
            gs_material.metallic_texture,
            tm_material.metallicFactor,
            tm_metallic_image,
            0.0,
            1,
            material_name,
            "metallic",
        )

        if tm_material.emissiveFactor is None and tm_material.emissiveFactor is None:
            assert gs_material.emissive_texture is None
        else:
            check_gs_tm_textures(
                gs_material.emissive_texture,
                tm_material.emissiveFactor,
                np.array(tm_material.emissiveTexture),
                0.0,
                3,
                material_name,
                "emissive",
            )


@pytest.mark.required
def test_glb_shared_texture_deduplication(tmp_path):
    from genesis.vis.batch_renderer import GenesisGeomRetriever

    n_submeshes = 16
    texture_size = 64

    yy, xx = np.mgrid[0:texture_size, 0:texture_size]
    checker = (((xx // 8) % 2) ^ ((yy // 8) % 2)).astype(np.uint8) * 255
    texture = Image.fromarray(np.stack([checker, checker, checker], axis=-1))
    mesh = trimesh.Trimesh(
        vertices=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        faces=[[0, 1, 2]],
        visual=trimesh.visual.TextureVisuals(
            uv=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            material=trimesh.visual.material.PBRMaterial(baseColorTexture=texture, doubleSided=True),
        ),
        process=False,
    )

    # Many nodes referencing a single shared geometry/material - the case that used to blow up host memory.
    tm_scene = trimesh.Scene()
    for i in range(n_submeshes):
        transform = np.eye(4)
        transform[:3, 3] = (2.0 * i, 0.0, 0.0)
        tm_scene.add_geometry(
            mesh,
            node_name=f"instance_{i:02d}",
            geom_name="shared_mesh",
            transform=transform,
        )
    glb_path = tmp_path / "shared_texture.glb"
    tm_scene.export(glb_path)

    scene = gs.Scene(show_viewer=False)
    entities = [
        scene.add_entity(
            gs.morphs.Mesh(
                file=str(glb_path),
                pos=(0.0, 2.0 * i, 0.0),
                collision=False,
                fixed=True,
                file_meshes_are_zup=False,
            ),
        )
        for i in range(2)
    ]

    # Submeshes are kept separate (group_by_material defaults to False to preserve baked convex decompositions), but
    # they share one Surface whose resolved RGBA texture is memoized on its content, so a single image array backs all
    # of them, and those of every other entity loaded from the file, rather than one full-resolution copy per submesh.
    for entity in entities:
        assert len(entity.vgeoms) == n_submeshes
        assert len({id(geom.surface) for geom in entity.vgeoms}) == 1
    rgba_arrays = [geom.surface.get_rgba().image_array for entity in entities for geom in entity.vgeoms]
    assert all([array is rgba_arrays[0] for array in rgba_arrays])

    scene.build()
    retriever = GenesisGeomRetriever(scene.rigid_solver, seg_level="entity")
    retriever.build()
    static_args = retriever.retrieve_rigid_meshes_static()
    assert len(static_args["tex_widths"]) == 1


@pytest.mark.required
def test_glb_uv_set_and_unlit_albedo(material_variants_glb):
    # A single UV set is baked per mesh, following whichever texture actually samples it, and unlit imagery must not be
    # hidden by the white base that a missing color installs. parse_glb_material returns the chosen texCoord and surface.
    glb = pygltflib.GLTF2().load(material_variants_glb)

    # A base-color atlas owns the UV set; an emissive on a different texCoord does not replace it.
    _, base_atlas_uvs, _, _ = gltf_utils.parse_glb_material(glb, 0, gs.surfaces.Default())
    assert base_atlas_uvs == 0
    # A flat base color needs no UVs, so the emissive atlas' texCoord is baked instead of the unused base one.
    _, factor_base_uvs, _, _ = gltf_utils.parse_glb_material(glb, 1, gs.surfaces.Default())
    assert factor_base_uvs == 1
    # An unlit material renders its imagery (mapped to emissive) as the albedo, not the default white base.
    unlit_surface, _, _, _ = gltf_utils.parse_glb_material(glb, 2, gs.surfaces.Default())
    assert_equal(
        unlit_surface.get_rgba().image_array[..., :3], np.broadcast_to(np.array([220, 30, 30], np.uint8), (8, 8, 3))
    )


@pytest.mark.required
def test_glb_multi_primitive_distinct_materials(tmp_path):
    # A single glTF mesh node may hold several primitives with distinct materials/textures. With the default
    # group_by_material=False, each primitive becomes its own visual mesh so all its textures render (merging them
    # under the first primitive's material would silently drop the others), but the node is one physical body, so
    # its primitives are merged into a single collision geom. Separately colliding pieces are authored as nodes.
    texture_size = 16
    prim_colors = np.array([[220, 30, 30], [30, 50, 220]], dtype=np.uint8)
    n_prims = len(prim_colors)

    # One axis-aligned box per primitive plus one solid-color PNG per primitive, packed into a single glTF mesh
    # (one node) with one primitive per material. The boxes share a face so their union is convex, so merging them
    # per node yields a single convex collision geom.
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    parts = []
    accessors = []
    for i in range(n_prims):
        positions = (box.vertices + np.array([0.5 + i, 0.0, 0.0])).astype(np.float32)
        uvs = np.zeros((len(positions), 2), dtype=np.float32)
        indices = box.faces.astype(np.uint32)
        parts.append((positions.tobytes(), 34962))
        parts.append((uvs.tobytes(), 34962))
        parts.append((indices.tobytes(), 34963))
        accessors.append(
            pygltflib.Accessor(
                bufferView=3 * i,
                componentType=5126,
                count=len(positions),
                type="VEC3",
                min=positions.min(axis=0).tolist(),
                max=positions.max(axis=0).tolist(),
            )
        )
        accessors.append(pygltflib.Accessor(bufferView=3 * i + 1, componentType=5126, count=len(uvs), type="VEC2"))
        accessors.append(
            pygltflib.Accessor(bufferView=3 * i + 2, componentType=5125, count=indices.size, type="SCALAR")
        )
    for color in prim_colors:
        image = Image.fromarray(np.broadcast_to(color, (texture_size, texture_size, 3)).copy())
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        parts.append((buffer.getvalue(), None))

    blob = b""
    buffer_views = []
    for data, target in parts:
        blob += b"\x00" * ((4 - len(blob) % 4) % 4)
        buffer_views.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(data), target=target))
        blob += data

    gltf = pygltflib.GLTF2(
        scenes=[pygltflib.Scene(nodes=[0])],
        nodes=[pygltflib.Node(mesh=0)],
        meshes=[
            pygltflib.Mesh(
                primitives=[
                    pygltflib.Primitive(
                        attributes=pygltflib.Attributes(POSITION=3 * i, TEXCOORD_0=3 * i + 1),
                        indices=3 * i + 2,
                        material=i,
                    )
                    for i in range(n_prims)
                ]
            )
        ],
        materials=[
            pygltflib.Material(
                pbrMetallicRoughness=pygltflib.PbrMetallicRoughness(
                    baseColorTexture=pygltflib.TextureInfo(index=i, texCoord=0)
                )
            )
            for i in range(n_prims)
        ],
        textures=[pygltflib.Texture(source=i) for i in range(n_prims)],
        images=[pygltflib.Image(bufferView=3 * n_prims + i, mimeType="image/png") for i in range(n_prims)],
        accessors=accessors,
        bufferViews=buffer_views,
        buffers=[pygltflib.Buffer(byteLength=len(blob))],
    )
    gltf.set_binary_blob(blob)
    glb_path = tmp_path / "multi_primitive.glb"
    gltf.save_binary(str(glb_path))

    gs_meshes = gltf_utils.parse_mesh_glb(
        str(glb_path),
        group_by_material=False,
        scale=None,
        is_mesh_zup=False,
        surface=gs.surfaces.Default(),
    )

    # One visual mesh per material rather than a single merged mesh, each keeping its own distinct base-color texture.
    assert len(gs_meshes) == n_prims
    dominant_channels = []
    for gs_mesh in gs_meshes:
        texture = gs_mesh.surface.texture
        assert isinstance(texture, gs.textures.ImageTexture)
        dominant_channels.append(int(np.argmax(texture.image_array[..., :3].mean(axis=(0, 1)))))
    assert sorted(dominant_channels) == [0, 2]

    scene = gs.Scene(show_viewer=False)
    entity = scene.add_entity(
        gs.morphs.Mesh(
            file=str(glb_path),
            file_meshes_are_zup=False,
        ),
    )
    scene.build()
    # Textures render per material (one visual geom each), but the node is a single physical body, so its
    # primitives are merged into one collision geom rather than split by material.
    assert len(entity.vgeoms) == n_prims
    assert len(entity.geoms) == 1


@pytest.mark.required
@pytest.mark.parametrize(
    "n_channels, float_type",
    [
        (1, np.float32),  # grayscale -> HxW
        (2, np.float64),  # L+A       -> HxWx2
    ],
)
def test_float_texture_conversion(show_viewer, n_channels, float_type):
    vertices = np.array(
        [[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    mesh = trimesh.Trimesh(vertices, faces, process=False)

    H = W = 16
    if n_channels == 1:
        img = np.random.rand(H, W).astype(float_type)
    else:
        img = np.random.rand(H, W, n_channels).astype(float_type)
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32),
        material=trimesh.visual.material.SimpleMaterial(image=img),
    )

    # Feed the in-memory mesh directly: a glTF export would drop the float image entirely, as the format only
    # supports 8-bit images.
    scene = gs.Scene(
        show_viewer=show_viewer,
        show_FPS=False,
    )
    entity = scene.add_entity(
        gs.morphs.MeshSet(
            files=(mesh,),
        ),
    )

    texture = entity.vgeoms[0].vmesh.surface.diffuse_texture
    assert isinstance(texture, gs.textures.ImageTexture)
    image = np.asarray(texture.image_array)
    assert image.dtype == np.uint8
    assert image.shape == img.shape
    assert_allclose(image, 255.0 * img, atol=0.5)


@pytest.mark.required
def test_2_channels_luminance_alpha_textures(show_viewer):
    scene = gs.Scene(
        show_viewer=show_viewer,
        show_FPS=False,
    )
    fridge = scene.add_entity(
        gs.morphs.URDF(
            file="urdf/fridge/fridge.urdf",
            fixed=True,
        )
    )


@pytest.mark.required
def test_plane_texture_path_metadata(show_viewer):
    scene = gs.Scene(
        show_viewer=show_viewer,
        show_FPS=False,
    )
    plane = scene.add_entity(gs.morphs.Plane())

    # The texture path should be stored in metadata
    assert plane.vgeoms[0].vmesh.metadata["texture_path"] == "textures/checker.png"


@pytest.mark.parametrize("precision", ["32"])
def test_mjcf_parse_material(material_mjcf, tol):
    scene = gs.Scene()
    entity = scene.add_entity(
        gs.morphs.MJCF(
            file=material_mjcf,
            scale=1.0,
            convexify=False,
        ),
        material=gs.materials.Rigid(
            rho=1000.0,
        ),
    )
    scene.build()

    # Find boxes by their names
    box1_vgeom = None
    box2_vgeom = None
    for link in entity.links:
        if link.name == "/worldbody/box1":
            box1_vgeom = link.vgeoms[0]
        elif link.name == "/worldbody/box2":
            box2_vgeom = link.vgeoms[0]
    assert box1_vgeom is not None, "box1 not found"
    assert box2_vgeom is not None, "box2 not found"

    # Check red material (box1) - material-level rgba
    box1_surface = box1_vgeom.vmesh.surface
    box1_roughness = mu.glossiness_to_roughness(0.3 * 128.0)
    check_gs_textures(
        box1_surface.diffuse_texture, gs.textures.ColorTexture(color=(1.0, 0.0, 0.0)), 1.0, "box1", "color"
    )
    check_gs_textures(box1_surface.roughness_texture, None, box1_roughness, "box1", "roughness")
    check_gs_textures(box1_surface.opacity_texture, None, 0.6, "box1", "opacity")

    box2_surface = box2_vgeom.vmesh.surface
    check_gs_textures(
        box2_surface.diffuse_texture, gs.textures.ColorTexture(color=(0.0, 1.0, 0.0)), 1.0, "box2", "color"
    )
    check_gs_textures(box2_surface.opacity_texture, None, 1.0, "box2", "opacity")


def test_mjcf_parse_mesh_normals(normals_mjcf):
    mjcf_path, ico_path = normals_mjcf

    scene = gs.Scene()
    entity = scene.add_entity(
        gs.morphs.MJCF(
            file=mjcf_path,
            convexify=False,
        ),
    )
    scene.build()

    # The icosphere is the second geom, so its normal block starts at a different offset than its vertex block.
    ico_vgeom = entity.links[0].vgeoms[1]
    parsed = ico_vgeom.vmesh.trimesh
    raw = trimesh.load(ico_path, process=False)

    # MuJoCo reorders and splits vertices, so sort both meshes into a canonical order before comparing.
    parsed_order = np.lexsort((parsed.vertices[:, 2], parsed.vertices[:, 1], parsed.vertices[:, 0]))
    raw_order = np.lexsort((raw.vertices[:, 2], raw.vertices[:, 1], raw.vertices[:, 0]))

    assert_allclose(parsed.vertices[parsed_order], raw.vertices[raw_order], atol=1e-4)
    assert_allclose(parsed.vertex_normals[parsed_order], raw.vertex_normals[raw_order], atol=1e-3)


@pytest.mark.required
def test_mjcf_2d_texture_mapping(textured_mjcf):
    SCALE = 2.0
    OBJECT_RELATIVE_GEOMS = (
        ("plane_repeated", (3.0, 5.0)),
        ("sphere_repeated", (2.0, 2.0)),
        ("capsule_repeated", (2.0, 2.0)),
        ("cylinder_repeated", (2.0, 2.0)),
        ("mesh_generated", (1.0, 2.0)),
        ("mesh_generated_scaled", (3.0, 6.0)),
    )
    FITTED_GEOMS = (
        ("box_fitted_repeated", (1.0, 2.0)),
        ("box_fitted_repeated_scaled", (3.0, 6.0)),
    )
    SPATIAL_GEOM_NAMES = (
        "plane_uniform",
        "plane_infinite",
        "ellipsoid_uniform",
        "box_uniform",
        "box_uniform_collision",
    )
    EXPECTED_EXPLICIT_UVS = ((0.125, 0.25), (0.5, 0.875), (0.625, 0.75), (0.75, 0.25))

    scene = gs.Scene()
    entity = scene.add_entity(
        gs.morphs.MJCF(
            file=textured_mjcf,
            scale=SCALE,
        ),
    )
    scene.build()

    vgeoms = {vgeom.metadata["name"]: vgeom for vgeom in entity.vgeoms}

    object_relative_uvs = []
    expected_object_relative_uvs = []
    for name, render_size in OBJECT_RELATIVE_GEOMS:
        vgeom = vgeoms[name]
        object_xy = vgeom.init_vverts[:, :2] / np.multiply(SCALE, render_size)
        object_relative_uvs.append(vgeom.uvs)
        expected_object_relative_uvs.append(np.column_stack((object_xy[:, 0] - 0.5, -1.25 * object_xy[:, 1] - 0.5)))
    assert_allclose(np.concatenate(object_relative_uvs), np.concatenate(expected_object_relative_uvs), tol=gs.EPS)

    fitted_uvs = []
    expected_fitted_uvs = []
    for name, render_size in FITTED_GEOMS:
        vgeom = vgeoms[name]
        object_xy = vgeom.init_vverts[:, :2] / np.multiply(SCALE, render_size)
        repeat = np.divide((2.0, 2.5), render_size)
        fitted_uvs.append(vgeom.uvs)
        expected_fitted_uvs.append(
            np.column_stack((0.5 * repeat[0] * object_xy[:, 0] - 0.5, -0.5 * repeat[1] * object_xy[:, 1] - 0.5))
        )
    assert_allclose(np.concatenate(fitted_uvs), np.concatenate(expected_fitted_uvs), tol=5e-8)

    spatial_xy = np.concatenate([vgeoms[name].init_vverts[:, :2] for name in SPATIAL_GEOM_NAMES], axis=0)
    spatial_uvs = np.concatenate([vgeoms[name].uvs for name in SPATIAL_GEOM_NAMES], axis=0)
    expected_spatial_uvs = np.column_stack((spatial_xy[:, 0] - 0.5, -1.25 * spatial_xy[:, 1] - 0.5))
    assert_allclose(spatial_uvs, expected_spatial_uvs, tol=gs.EPS)

    collision_texture = vgeoms["box_uniform_collision"].vmesh.surface.diffuse_texture
    assert isinstance(collision_texture, gs.textures.ImageTexture)
    assert_equal(collision_texture.image_array, vgeoms["box_uniform"].vmesh.surface.diffuse_texture.image_array)

    fitted_uniform = vgeoms["box_fitted"]
    fitted_uniform_xy = fitted_uniform.init_vverts[:, :2] / np.multiply(SCALE, (1.0, 2.0))
    expected_fitted_uniform_uvs = np.column_stack(
        (SCALE * fitted_uniform_xy[:, 0] - 0.5, -1.25 * SCALE * fitted_uniform_xy[:, 1] - 0.5)
    )
    assert_allclose(fitted_uniform.uvs, expected_fitted_uniform_uvs, tol=gs.EPS)

    explicit_uvs = [np.unique(vgeoms["mesh_explicit_a"].uvs, axis=0), np.unique(vgeoms["mesh_explicit_b"].uvs, axis=0)]
    assert_allclose(explicit_uvs, EXPECTED_EXPLICIT_UVS, tol=gs.EPS)

    rgba_arrays = [vgeom.vmesh.surface.get_rgba().image_array for vgeom in vgeoms.values()]
    assert all([array is rgba_arrays[0] for array in rgba_arrays])
    nodes_by_seg_keys = scene.visualizer.context.nodes_by_seg_keys
    base_color_textures = [
        nodes_by_seg_keys[vgeom.seg_keys][0].mesh.primitives[0].material.base_color_texture for vgeom in vgeoms.values()
    ]
    assert base_color_textures[0] is not None
    assert all([texture is base_color_textures[0] for texture in base_color_textures])
    with pytest.raises(ValueError, match="read-only"):
        vgeoms["box_uniform"].vmesh.surface.diffuse_texture.image_array[0, 0] = 0


# ==================== Surface Reconstruction Tests ====================


@pytest.mark.required
@pytest.mark.parametrize("recon_backend", ["splashsurf", "levelset", "surface_nets"])
def test_surface_reconstruction(recon_backend, show_viewer, tol):
    CAMERA_POS = (3.5, 0.0, 0.2)
    LOOKAT = (0.0, 0.0, 0.2)
    CENTERS = ((0.0, -0.2, 0.2), (0.0, 0.2, 0.2))
    # The particle size differs from the one of MPM, so that each solver must reconstruct its liquid at its own size
    PARTICLE_SIZE = 0.04

    sph_options = gs.options.SPHOptions(
        particle_size=PARTICLE_SIZE,
    )
    pbd_options = gs.options.PBDOptions(
        particle_size=PARTICLE_SIZE,
    )
    # Exercise each solver's default on the same scene as the explicit choice for the other solver.
    if recon_backend != "surface_nets":
        sph_options.vis = gs.options.ParticleVisOptions(
            recon_backend=recon_backend,
        )
    if recon_backend != "splashsurf":
        pbd_options.vis = gs.options.PBDVisOptions(
            recon_backend=recon_backend,
        )
    scene = gs.Scene(
        sph_options=sph_options,
        pbd_options=pbd_options,
        viewer_options=gs.options.ViewerOptions(
            camera_pos=CAMERA_POS,
            camera_lookat=LOOKAT,
        ),
        show_viewer=show_viewer,
    )
    # The liquids of both solvers are placed symmetrically with respect to the camera, so that they look the same
    liquids = []
    for material, center in zip((gs.materials.SPH.Liquid(), gs.materials.PBD.Liquid()), CENTERS):
        liquids.append(
            scene.add_entity(
                morph=gs.morphs.Box(
                    size=(0.25, 0.25, 0.4),
                    pos=center,
                ),
                material=material,
                surface=gs.surfaces.Default(
                    color=(0.2, 0.6, 1.0, 1.0),
                ),
            )
        )
    cam = scene.add_camera(
        pos=CAMERA_POS,
        lookat=LOOKAT,
        GUI=show_viewer,
    )
    scene.build()
    if recon_backend == "surface_nets":
        assert scene.sph_solver.options.vis.recon_backend == "surface_nets"
    elif recon_backend == "splashsurf":
        assert scene.pbd_solver.options.vis.recon_backend == "splashsurf"

    # Both liquids fill the same box, so their surfaces cover the same area of the image
    _, _, seg, _ = cam.render(rgb=False, segmentation=True, colorize_seg=False)
    seg_idx = {seg_key: idx for idx, seg_key in scene.segmentation_idx_dict.items()}
    liquids_n_pixels = np.array([(seg == seg_idx[liquid.idx]).sum() for liquid in liquids])
    assert (liquids_n_pixels > 0).all()
    assert_allclose(liquids_n_pixels[1], liquids_n_pixels[0], rtol=0.15)

    # The debug views draw the liquids as particles while in debug, the surfaces being reconstructed only while drawn
    render_context = scene.sim.render_context
    for debug in (True, False):
        render_context.set_debug(debug)
        liquids_surfaces = [shape for shape in render_context.get_shapes(debug=True) if isinstance(shape, DynamicMesh)]
        assert len(liquids_surfaces) == (0 if debug else len(liquids))

    # Particles that the boundary clamps onto one of its corners pile up there, and are left out of the surfaces
    for liquid in liquids:
        particles_pos = liquid.get_particles_pos()
        particles_pos[:100] = -1000.0
        liquid.set_particles_pos(particles_pos)
    scene.step()
    for shape in render_context.get_shapes(debug=False):
        if isinstance(shape, DynamicMesh):
            assert (shape.verts[..., :2] > -1.0).all()

    if recon_backend == "surface_nets":
        # A detached drop remains visible even when there are no other particles to reconstruct a surface from.
        liquid = liquids[0]
        liquid.set_particles_active(actives=False)
        liquid.set_particles_pos(LOOKAT, particles_idx_local=0)
        liquid.set_particles_active(actives=True, particles_idx_local=0)
        _, _, seg, _ = cam.render(rgb=False, segmentation=True, colorize_seg=False)
        assert seg[seg.shape[0] // 2, seg.shape[1] // 2] == seg_idx[liquid.idx]

        # One drop touches the center of the face of a small cube of liquid, between four particles.
        # Only the drop farther out should have a surface of its own.
        cube = np.indices((2, 2, 2)).reshape(3, -1).T - (1.0, 0.5, 0.5)
        positions = PARTICLE_SIZE * np.vstack((cube, (1.05, 0.0, 0.0), (3.0, 0.0, 0.0)))
        particles_idx_local = slice(len(positions))
        for liquid, center in zip(liquids, CENTERS):
            liquid.set_particles_active(actives=False)
            liquid.set_particles_pos(poss=positions + center, particles_idx_local=particles_idx_local)
            liquid.set_particles_active(actives=True, particles_idx_local=particles_idx_local)
        surfaces = [shape for shape in render_context.get_shapes(debug=False) if isinstance(shape, DynamicMesh)]
        assert len(surfaces) == len(liquids)
        for shape in surfaces:
            mesh = trimesh.Trimesh(tensor_to_array(shape.verts[0]), tensor_to_array(shape.faces), process=False)
            assert mesh.is_volume
            assert mesh.body_count == 2
            assert_allclose(min(part.volume for part in mesh.split()) / PARTICLE_SIZE**3, 1.0, tol=tol)


# ==================== Mesh Processing/Caching Tests ====================


@pytest.mark.required
def test_convex_decompose_cache(monkeypatch, tmp_path, asset_tmp_path):
    # Counting the decompositions requires an on-disk cache that no earlier run has populated.
    monkeypatch.setenv("GS_CACHE_FILE_PATH", str(tmp_path))
    # A single decomposition must serve every mesh describing the same shape, whatever its placement: rescaled copies,
    # and re-exports of the model whose coordinates differ only in their last significant digits.
    n_coacd_runs = 0
    real_run_coacd = coacd.run_coacd

    def counted_run_coacd(*args, **kwargs):
        nonlocal n_coacd_runs
        n_coacd_runs += 1
        return real_run_coacd(*args, **kwargs)

    monkeypatch.setattr(coacd, "run_coacd", counted_run_coacd)

    # Monkeypatch the convex_decompose function to track its inputs and the convex decomposition result
    seen_args, seen_results = [], []
    real_convex_decompose = mu.convex_decompose

    def wrapped_convex_decompose(mesh, opts):
        result = real_convex_decompose(mesh, opts)
        seen_args.append((mesh, opts))
        seen_results.append(result)
        return result

    monkeypatch.setattr(mu, "convex_decompose", wrapped_convex_decompose)

    # Stretching the duck along one axis gives a shape the rest of the suite never builds, so the decomposition
    # counted here cannot be one the in-process cache already holds. Perturbing by a fraction of the coordinate
    # resolution of the file format then reproduces what re-exporting the model from an authoring tool does to it,
    # while leaving the vertices welded exactly as the original ones are.
    authored = trimesh.load_mesh(mu.get_asset_path("meshes/duck.obj"), force="mesh")
    authored.vertices *= (1.0, 1.0, 1.37)
    authored_path = str(asset_tmp_path / "duck_stretched.obj")
    authored.export(authored_path)
    reexported = authored.copy()
    reexported.vertices += np.random.uniform(-1e-7, 1e-7, reexported.vertices.shape)
    reexported_path = str(asset_tmp_path / "duck_stretched_reexported.obj")
    reexported.export(reexported_path)

    SCALES = (2.0, 4.0, 8.0)
    files = (authored_path, authored_path, reexported_path)
    POSES = ((0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0))
    QUATS = ((0.0, 0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0))
    for file, scale, pos, quat in zip(files, SCALES, POSES, QUATS):
        scene = gs.Scene(show_viewer=False)
        scene.add_entity(
            gs.morphs.Mesh(
                file=file,
                scale=scale,
                pos=pos,
                quat=quat,
            ),
        )
        scene.build()

    assert n_coacd_runs == 1
    assert len(seen_results) == len(SCALES)

    # check if the parts of every reused decomposition match the scaled version of the original parts
    cached_parts = seen_results[0]
    for scale, parts in zip(SCALES[1:], seen_results[1:]):
        assert len(parts) == len(cached_parts)
        for part, cached_part in zip(parts, cached_parts):
            assert_allclose(part.vertices, cached_part.vertices * (scale / SCALES[0]), rtol=1e-6)
            assert_equal(part.faces, cached_part.faces)
            # Native code reading a cached array, such as the IPC backend, requires the alignment of any NumPy array.
            assert part.vertices.ctypes.data % 16 == 0 and part.faces.ctypes.data % 16 == 0

    # A decomposition computed by another coacd release is never reused.
    real_version = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.0.0" if name == "coacd" else real_version(name))
    real_convex_decompose(*seen_args[0])
    assert n_coacd_runs == 2

    # An entry loads in an environment lacking the ray helper of the one that wrote it, as when the writer has embreex.
    monkeypatch.setitem(sys.modules, "trimesh.ray.ray_triangle", None)
    real_convex_decompose(*seen_args[0])
    assert n_coacd_runs == 2


@pytest.mark.required
@pytest.mark.parametrize("mesh_file", ["urdf/../meshes/axis.obj"])
def test_geom_provenance(two_tori_mjcfs, mesh_urdf, asset_tmp_path):
    scene = gs.Scene()
    tori = [
        scene.add_entity(
            gs.morphs.MJCF(
                file=mjcf,
            ),
        )
        for mjcf in two_tori_mjcfs
    ]
    axis_path = get_asset_path("meshes/axis.obj")
    axis_urdf = mesh_urdf.replace(axis_path, os.path.join(os.path.dirname(axis_path), "..", "meshes", "axis.obj"))
    axis = scene.add_entity(
        gs.morphs.URDF(
            file=axis_urdf,
        ),
    )
    scene.build()

    assert {vgeom.asset.file for vgeom in axis.vgeoms} == {axis_path}

    cap = PrimitiveAsset(gs.GEOM_TYPE.BOX, (0.04, 0.04, 0.04))
    for entity, mjcf, suffix in zip(tori, two_tori_mjcfs, ("a", "b", "c")):
        torus_path = str(asset_tmp_path / f"torus_{suffix}.obj")
        torus_a, torus_b = ((torus_path, mesh_name) for mesh_name in ("torus_a", "torus_b"))
        tet = (mjcf, "tet") if os.path.isfile(mjcf) else None
        # The overlapping tori share their values, so post-processing merges them before decomposing the union into
        # pieces coming from both, while the cap and inline tetrahedron differ in friction and stay apart. Later
        # entities reuse the first entity's post-processing, and their geoms still come from their own files.
        geoms_assets = [
            tuple((asset.file, asset.mesh) if isinstance(asset, MjcfAsset) else asset for asset in geom.assets)
            for geom in entity.geoms
        ]
        assert len(geoms_assets) > 3
        assert set(geoms_assets) == {(torus_a, torus_b), (cap,), () if tet is None else (tet,)}
        vgeoms_asset = [
            (vgeom.asset.file, vgeom.asset.mesh) if isinstance(vgeom.asset, MjcfAsset) else vgeom.asset
            for vgeom in entity.vgeoms
        ]
        assert vgeoms_asset == [torus_a, torus_b, cap, tet]


# ==================== Decimation Tests ====================


@pytest.mark.required
def test_duplicate_face_mesh_decimation():
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    tmesh = trimesh.Trimesh(verts, np.vstack((faces, faces)), process=False)

    # A non-zero aggressiveness selects the lossy path, the only one on which the target face count is checked
    gmesh = gs.Mesh.from_trimesh(mesh=tmesh, decimate=True, decimate_face_num=5, decimate_aggressiveness=2)
    assert "decimated" not in gmesh.metadata
    assert len(gmesh.trimesh.faces) == 4
    assert gmesh.trimesh.is_watertight
    assert_allclose(gmesh.trimesh.volume, 1.0 / 6.0, tol=gs.EPS)
