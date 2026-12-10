import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import trimesh

import genesis as gs
import genesis.utils.geom as gu

from ..utils.assertions import assert_allclose


@pytest.mark.required
@pytest.mark.parametrize(
    ("morph_options", "axes", "signs", "translation"),
    [
        pytest.param({}, (2, 0, 1), (1, 1, 1), (4, 5, 6), id="y-up"),
        pytest.param(
            {"offset_pos": (1.0, 2.0, 3.0), "offset_euler": (0.0, 90.0, 0.0)},
            (2, 1, 0),
            (1, 1, -1),
            (2, 6, 9),
            id="local-offset",
        ),
        pytest.param({"file_meshes_are_zup": True}, (1, 0, 2), (-1, 1, 1), (4, 5, 6), id="z-up"),
    ],
)
def test_mesh_light_pose(tmp_path, monkeypatch, morph_options, axes, signs, translation):
    vertices = np.array([(0.0, 0.1, 0.2), (1.1, 0.2, 0.65), (0.25, 1.35, 0.1), (0.15, 0.25, 1.25)])
    faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    path = tmp_path / "mesh_light_pose.glb"
    trimesh.Trimesh(vertices=vertices, faces=faces, process=False).export(path)

    # Capture the geometry and pose at the ray tracer boundary without requiring LuisaRender or a GPU.
    raytracer = Mock()
    monkeypatch.setitem(sys.modules, "genesis.vis.raytracer", SimpleNamespace(Raytracer=Mock(return_value=raytracer)))
    scene = gs.Scene(renderer=gs.renderers.RayTracer(), show_viewer=False)
    scene.add_mesh_light(gs.morphs.Mesh(file=str(path), pos=(4.0, 5.0, 6.0), euler=(0.0, 0.0, 90.0), **morph_options))

    raytracer.add_mesh_light.assert_called_once()
    mesh, _, _, pos, quat, *_ = raytracer.add_mesh_light.call_args.args
    actual = gu.transform_by_trans_quat(mesh.verts, np.array(pos), np.array(quat))
    expected = vertices[:, axes] * signs + translation
    assert_allclose(actual[actual[:, 0].argsort()], expected[expected[:, 0].argsort()], tol=1e-5)
