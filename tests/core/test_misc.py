"""Tests for the entity naming system."""

import dataclasses
import functools
import gc
import itertools
import tracemalloc
import weakref
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import trimesh

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.point_cloud as pc
from genesis.engine.interactive_scene import InteractiveScene
from genesis.engine.sensors.camera import RasterizerCameraSensorArray
from genesis.engine.solvers.rigid.collider.collider import kernel_detection
from genesis.engine.solvers.rigid.rigid_solver import kernel_substep_dynamics
from genesis.engine.state_change import REFRESH_POLICY, ChangeLog, StateChange, Subscriber, Tracker, mutates
from genesis.utils.cache import disable_owned_cache_release, enable_owned_cache_release
from genesis.utils.data import ENVS, Data, DataKind, Size, field, iter_data, iter_state_arrays
from genesis.utils.misc import (
    assign_indexed_tensor,
    broadcast_tensor,
    indices_to_mask,
    qd_from_torch,
    qd_to_torch,
    sanitize_index,
)

from ..utils.assertions import assert_allclose, assert_equal
from ..utils.misc import no_cuda_sync


@pytest.mark.required
def test_scene_destroy_simulator_cleanup():
    scene = gs.Scene(show_viewer=False)
    scene.add_entity(
        gs.morphs.Plane(),
    )
    scene.build()
    scene.step()

    assert scene.is_built

    scene.destroy()

    assert not scene.is_built
    assert scene.visualizer is None


@pytest.mark.required
def test_scene_destroy_idempotent():
    scene = gs.Scene(show_viewer=False)
    scene.add_entity(
        gs.morphs.Plane(),
    )
    scene.build()
    scene.step()

    scene.destroy()
    assert not scene.is_built

    scene.destroy()
    assert not scene.is_built


@pytest.mark.required
def test_rebuild_cache_persistence():
    force_field = gs.force_fields.Constant()
    scene = gs.Scene(show_viewer=False)
    scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/duck/duck.obj",
            scale=0.001,
        ),
    )
    scene.add_force_field(force_field)
    scene.build()
    scene.step()
    duck_verts = scene.entities[0].vgeoms[0].trimesh.vertices
    kernels = (kernel_substep_dynamics._primal, kernel_detection._primal)
    kernels_n_materialized = {kernel: len(kernel._materialized_kernels) for kernel in kernels}

    # A rebuilt scene shares the cached mesh data and already-materialized kernels while release is disabled, and loads
    # meshes anew otherwise. The destroyed scene sits in reference cycles, which only a garbage collection frees.
    for is_release_disabled in (True, False):
        if is_release_disabled:
            disable_owned_cache_release()
        scene.destroy()
        scene = gs.Scene(show_viewer=False)
        gc.collect()
        scene.add_entity(
            gs.morphs.Mesh(
                file="meshes/duck/duck.obj",
                scale=0.001,
            ),
        )
        scene.add_force_field(force_field)
        scene.build()
        scene.step()
        enable_owned_cache_release()
        assert np.shares_memory(scene.entities[0].vgeoms[0].trimesh.vertices, duck_verts) == is_release_disabled
        if is_release_disabled and gs.use_ndarray:
            for kernel in kernels:
                assert len(kernel._materialized_kernels) == kernels_n_materialized[kernel]

    # Dropping a scene with a force field without calling destroy() must still release the cached container
    scene_ref = weakref.ref(scene)
    del scene
    gc.collect()
    assert scene_ref() is None


@pytest.mark.required
@pytest.mark.parametrize("model_name", ["chain_with_tip"])
@pytest.mark.parametrize("performance_mode", [False])
def test_interactive_scene_rebuild(xml_path, show_viewer, tol, caplog):
    scene = gs.Scene(
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, 2.0, 1.5),
            camera_lookat=(0.5, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
    )
    scene.add_light(
        gs.lights.DirectionalLight(
            intensity=20.0,
            color=(1.0, 0.0, 0.0),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Plane(
            pos=(0.0, 1.0, 0.0),
            plane_size=(3.0, 3.0),
        ),
        name="plane",
    )
    parent_a = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, 0.0, 0.5),
        ),
        name="parent_a",
    )
    child_a1 = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.8),
        ),
        name="child_a1",
    )
    child_a1.attach(parent_a, parent_a.base_link.name)
    child_a2 = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.3, 0.8),
        ),
        name="child_a2",
    )
    child_a2.attach(parent_a, parent_a.base_link.name)
    parent_b = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, 1.0, 0.5),
        ),
        material=gs.materials.Rigid(
            name="ice",
        ),
        name="parent_b",
    )
    child_b = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 1.0, 0.8),
        ),
        name="child_b",
    )
    child_b.attach(parent_b, parent_b.base_link.name)
    parent_b.base_link.attach_light(
        scene.add_light(
            gs.lights.PointLight(
                dimmer=0.0,
                pos=(0.0, 0.0, 0.2),
            ),
        )
    )
    parent_c = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, 2.0, 0.5),
        ),
        name="parent_c",
    )
    child_c = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 2.0, 0.8),
        ),
        name="child_c",
    )
    child_c.attach(parent_c, parent_c.base_link.name)
    linkage = scene.add_entity(
        morph=gs.morphs.MJCF(
            file=xml_path,
            pos=(0.0, 4.0, 0.5),
        ),
        name="linkage",
    )
    lamp = scene.add_light(
        gs.lights.PointLight(
            dimmer=0.0,
        ),
    )
    linkage.get_link("tip[0]").attach_light(lamp, pos=(0.0, 0.0, 0.1))
    scene.set_material_pair(
        gs.materials.Rigid,
        gs.materials.Rigid,
        gs.options.RigidContact(
            friction=0.5,
        ),
    )
    scene.set_material_pair(
        parent_b.material,
        gs.materials.Rigid,
        gs.options.RigidContact(
            friction=0.1,
        ),
    )
    material_pairs = list(scene.desc.material_pairs)
    scene.build()
    assert_allclose(lamp.get_pos(), (0.9, 4.0, 0.6), tol=tol)
    interactive_scene = InteractiveScene(scene)
    scene.step()
    # Changes made since the scene was built, which a rebuild leaves out
    scene.lights[0].set_color((0.0, 1.0, 0.0))
    lamp.detach()
    kernels = (kernel_substep_dynamics._primal, kernel_detection._primal)
    kernels_n_materialized = {kernel: len(kernel._materialized_kernels) for kernel in kernels}

    # Rebuilding without entities_kwargs preserves the existing entities, attachments, lights, and materialized kernels
    interactive_scene.rebuild(
        sensors_kwargs=[
            gs.sensors.RasterizerCameraOptions(
                res=(128, 128),
                pos=(2.0, 1.0, 3.5),
                lookat=(0.0, 1.0, 0.0),
            ),
        ],
    )
    with caplog.at_level("WARNING"):
        scene.step()
    assert any("2 light(s) changed" in record.getMessage() for record in caplog.records)
    assert_allclose(
        scene.read_lights().pos[0, 1],
        scene.get_entity("parent_b").get_pos() + torch.tensor((0.0, 0.0, 0.2), dtype=gs.tc_float, device=gs.device),
        tol=tol,
    )
    assert_allclose(scene.read_lights().pos[0, 2], (0.9, 4.0, 0.6), tol=tol)
    rgb = scene.sensors[0].read().rgb
    assert ((rgb[..., 0] > 60) & (rgb[..., 1] < 30) & (rgb[..., 2] < 40)).float().mean() > 0.25
    if gs.use_ndarray:
        for kernel in kernels:
            assert len(kernel._materialized_kernels) == kernels_n_materialized[kernel]
    assert scene.desc.material_pairs == material_pairs
    assert [entity.name for entity in scene.entities] == [
        "plane",
        "parent_a",
        "child_a1",
        "child_a2",
        "parent_b",
        "child_b",
        "parent_c",
        "child_c",
        "linkage",
    ]

    # Stepping with lateral velocity on parent_a carries attached children along at a constant relative offset
    parent_a_rebuilt = scene.get_entity("parent_a")
    child_a1_rebuilt = scene.get_entity("child_a1")
    child_a2_rebuilt = scene.get_entity("child_a2")
    rel_offset_a1 = child_a1_rebuilt.get_pos() - parent_a_rebuilt.get_pos()
    rel_offset_a2 = child_a2_rebuilt.get_pos() - parent_a_rebuilt.get_pos()
    parent_a_rebuilt.set_dofs_velocity([0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    for _ in range(5):
        scene.step()
    assert parent_a_rebuilt.get_pos()[0] > 0.01
    assert_allclose(child_a1_rebuilt.get_pos() - parent_a_rebuilt.get_pos(), rel_offset_a1, tol=tol)
    assert_allclose(child_a2_rebuilt.get_pos() - parent_a_rebuilt.get_pos(), rel_offset_a2, tol=tol)

    # Removing child_a1 preserves the surviving child_a2 attachment on parent_a, while removing parent_b and child_c
    # leaves child_b and parent_c as independent free entities and adding parent_copy places it at the requested pose.
    # The material pair of parent_b leaves with it.
    kernels_n_materialized = {kernel: len(kernel._materialized_kernels) for kernel in kernels}
    mjcf = ET.parse(xml_path).getroot()
    mjcf.find("worldbody/body/geom").set("size", "0.04 0.04 0.04")
    interactive_scene.rebuild(
        entities_kwargs={
            "plane": {"spec": scene.get_entity("plane").spec},
            "parent_a": {"spec": parent_a_rebuilt.spec},
            "child_a2": {"spec": child_a2_rebuilt.spec},
            "child_b": {"spec": scene.get_entity("child_b").spec},
            "parent_c": {"spec": scene.get_entity("parent_c").spec},
            "parent_copy": {
                "morph": gs.morphs.Box(
                    size=(0.2, 0.2, 0.2),
                    pos=(1.0, 0.0, 0.5),
                ),
            },
            "linkage": {
                "morph": gs.morphs.MJCF(
                    file=ET.tostring(mjcf, encoding="unicode"),
                    pos=(0.0, 4.0, 0.5),
                ),
            },
        }
    )
    scene.step()
    if gs.use_ndarray:
        for kernel in kernels:
            assert len(kernel._materialized_kernels) == kernels_n_materialized[kernel]
    assert [entity.name for entity in scene.entities] == [
        "plane",
        "parent_a",
        "child_a2",
        "child_b",
        "parent_c",
        "parent_copy",
        "linkage",
    ]
    assert scene.desc.material_pairs == material_pairs[:1]
    # The light of the removed parent_b stands where its options place it, and that of the edited linkage follows its tip
    assert_allclose(scene.read_lights().pos[0, 1:], ((0.0, 0.0, 0.2), (0.9, 4.0, 0.6)), tol=tol)
    parent_a_kept = scene.get_entity("parent_a")
    child_a2_kept = scene.get_entity("child_a2")
    child_b_solo = scene.get_entity("child_b")
    parent_c_solo = scene.get_entity("parent_c")
    parent_copy = scene.get_entity("parent_copy")
    assert child_b_solo.n_dofs == 6
    assert parent_c_solo.n_dofs == 6
    assert_allclose(parent_copy.get_pos(), (1.0, 0.0, 0.5), tol=tol)
    rel_offset_kept = child_a2_kept.get_pos() - parent_a_kept.get_pos()
    parent_a_kept.set_dofs_velocity([0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    for _ in range(5):
        scene.step()
    assert parent_a_kept.get_pos()[0] > 0.01
    assert_allclose(child_a2_kept.get_pos() - parent_a_kept.get_pos(), rel_offset_kept, tol=tol)
    assert child_b_solo.get_pos()[2] < 0.8
    assert parent_c_solo.get_pos()[2] < 0.5
    assert parent_copy.get_pos()[2] < 0.5


@pytest.mark.required
@pytest.mark.parametrize("raise_before_build", [True, False])
def test_destroy_aborted_camera_build(monkeypatch, raise_before_build):
    scene = gs.Scene(show_viewer=False)
    camera = scene.add_sensor(
        gs.sensors.RasterizerCameraOptions(
            res=(64, 64),
        )
    )

    # The array outlives its entry in the sensor manager through this reference, so its fields stay readable
    array = camera._array

    # Inject a bug either at build entry (no renderer yet) or after the original build populated renderer and context.
    original_build = RasterizerCameraSensorArray.build

    def buggy_build(self, n_envs):
        if not raise_before_build:
            original_build(self, n_envs)
        raise RuntimeError("injected camera build failure")

    monkeypatch.setattr(RasterizerCameraSensorArray, "build", buggy_build)

    # Count the teardowns of the array through an instance-level shadow, which leaves the class and every other array
    # untouched, and is removed before any finalizer can fire.
    original_destroy = array.destroy
    destroy_call_count = [0]

    def tracked_destroy():
        destroy_call_count[0] += 1
        original_destroy()

    array.destroy = tracked_destroy
    try:
        # The aborted build is torn down at once, from whatever state it reached
        with pytest.raises(RuntimeError, match="injected camera build failure"):
            scene.build()
        assert destroy_call_count[0] == 1
        assert array.renderer is None
        assert array.context is None
        assert not array.images

        # Destroying the scene afterwards tears nothing down twice
        scene.destroy()
    finally:
        del array.destroy
    assert destroy_call_count[0] == 1


@pytest.mark.required
def test_auto_and_user_names():
    scene = gs.Scene()

    # Auto-generated name
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
        )
    )
    assert box.name.startswith("box_")

    # Multiple identical entities should have unique names
    box2 = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
        )
    )
    assert box2.name.startswith("box_")
    assert box.name != box2.name

    # User-specified name
    sphere = scene.add_entity(
        gs.morphs.Sphere(
            radius=0.1,
        ),
        name="my_sphere",
    )
    assert sphere.name == "my_sphere"

    # Duplicate name raises error
    with pytest.raises(Exception, match="already exists"):
        scene.add_entity(
            gs.morphs.Cylinder(
                radius=0.1,
                height=0.2,
            ),
            name="my_sphere",
        )


@pytest.mark.required
def test_entity_lookup_name():
    scene = gs.Scene()

    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
        ),
        name="test_box",
    )
    assert scene.get_entity(name="test_box") is box

    # Non-existent name raises error
    with pytest.raises(Exception, match="not found"):
        scene.get_entity(name="nonexistent")


@pytest.mark.required
def test_entity_lookup_uid():
    scene = gs.Scene()

    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
        )
    )

    # Short UID lookup (7-character prefix shown in terminal)
    assert scene.get_entity(uid=box.uid.short()) is box

    # Non-existent UID raises error
    with pytest.raises(Exception, match="not found"):
        scene.get_entity(uid=gs.UID().short())


@pytest.mark.required
def test_entity_names_property():
    scene = gs.Scene()

    # Use "B" then "A" to confirm insertion order (not sorted)
    scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
        ),
        name="B",
    )
    scene.add_entity(
        gs.morphs.Sphere(
            radius=0.1,
        ),
        name="A",
    )
    assert tuple(scene.entity_names) == ("B", "A")


@pytest.mark.required
def test_urdf_mjcf_names_from_file():
    scene = gs.Scene()

    # URDF: plane.urdf has <robot name="plane">
    urdf_entity = scene.add_entity(
        gs.morphs.URDF(
            file="urdf/plane/plane.urdf",
        )
    )
    assert urdf_entity.name.startswith("plane_")

    # MJCF: panda.xml has <mujoco model="panda">
    mjcf_entity = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
        )
    )
    assert mjcf_entity.name.startswith("panda_")

    # Multiple URDF entities should have unique names
    urdf_entity2 = scene.add_entity(
        gs.morphs.URDF(
            file="urdf/plane/plane.urdf",
        )
    )
    assert urdf_entity2.name.startswith("plane_")
    assert urdf_entity.name != urdf_entity2.name


@pytest.mark.required
def test_morph_orientation_offset_resolution():
    quat_90z = gu.xyz_to_quat(np.array((0.0, 0.0, 90.0)), rpy=True, degrees=True)

    # An unset offset resolves to identity, whether omitted or passed as the None unset sentinel.
    assert_equal(gs.morphs.Box(size=(0.1, 0.1, 0.1)).offset_quat, (1.0, 0.0, 0.0, 0.0))
    assert_equal(gs.morphs.Box(size=(0.1, 0.1, 0.1), offset_quat=None).offset_quat, (1.0, 0.0, 0.0, 0.0))

    # 'offset_euler' resolves into 'offset_quat'.
    assert_allclose(
        gs.morphs.Box(size=(0.1, 0.1, 0.1), offset_euler=(0.0, 0.0, 90.0)).offset_quat, quat_90z, tol=gs.EPS
    )

    # An explicit 'offset_quat' is kept verbatim.
    assert_equal(
        gs.morphs.Box(size=(0.1, 0.1, 0.1), offset_quat=(0.0, 1.0, 0.0, 0.0)).offset_quat, (0.0, 1.0, 0.0, 0.0)
    )

    # A None 'offset_quat' means unset, so a serializer can forward it unconditionally alongside 'offset_euler';
    # it resolves to 'offset_euler'.
    assert_allclose(
        gs.morphs.Box(size=(0.1, 0.1, 0.1), offset_euler=(0.0, 0.0, 90.0), offset_quat=None).offset_quat,
        quat_90z,
        tol=gs.EPS,
    )

    # 'offset_euler' and 'offset_quat' are mutually exclusive.
    with pytest.raises(Exception, match="'offset_euler' and 'offset_quat' cannot both be set"):
        gs.morphs.Box(size=(0.1, 0.1, 0.1), offset_euler=(0.0, 0.0, 90.0), offset_quat=(0.0, 1.0, 0.0, 0.0))


@pytest.mark.required
@pytest.mark.parametrize(
    ("index", "expected"),
    (
        (-1, (3,)),
        (-5, (-5,)),
        ([-5, -4, -1], (-5, 0, 3)),
        ([-4, -2], (0, 2)),
        ((-3, -1), (1, 3)),
        (np.array((-2, -1), dtype=np.int32), (2, 3)),
        (np.array((-5, -1), dtype=np.int32), (-5, 3)),
        (np.array((1, 3), dtype=np.uint32), (1, 3)),
        (np.array((-2.0, -1.0), dtype=np.float64), (2, 3)),
        (np.arange(4)[::-2], (3, 1)),
        (torch.tensor((-2, -1), dtype=torch.int32), (2, 3)),
        (torch.tensor((-5, -1), dtype=torch.int32), (-5, 3)),
        (torch.tensor((0, 3), dtype=torch.uint8), (0, 3)),
        (torch.tensor((-2.0, -1.0)), (2, 3)),
        (range(-4, 0), (0, 1, 2, 3)),
        (range(-5, 0), (-5, 0, 1, 2, 3)),
        (range(-2, 1), (2, 3, 0)),
        (slice(-2, None), (2, 3)),
        (slice(-1, None, -1), (3, 2, 1, 0)),
        ([False, True, False, True], (1, 3)),
        (np.array((False, True, False, True)), (1, 3)),
        (torch.tensor((False, True, False, True)), (1, 3)),
    ),
)
def test_sanitize_index(index, expected):
    assert_equal(sanitize_index(index, -1, 4, 0, "index"), expected)


@pytest.mark.required
@pytest.mark.parametrize(
    "index",
    (
        {0, 1},
        [[0, 1]],
        ["a"],
        [True],
        np.array((True,), dtype=bool),
        torch.tensor((True,), dtype=torch.bool),
    ),
)
def test_sanitize_index_invalid_collections_rejection(index):
    with pytest.raises(gs.GenesisException):
        sanitize_index(index, -1, 4, 0, "index")


@pytest.mark.required
def test_tensor_read_write_mixed_selection(monkeypatch):
    # See 'get_last_occurrence' in genesis/utils/misc.py.
    def checked_scatter_reduce(fn):
        def wrapped(*args, **kwargs):
            tensor = args[0] if args else kwargs["input"]
            reduce = args[4] if len(args) > 4 else kwargs.get("reduce")
            if tensor.dtype == torch.int64 and reduce in ("amin", "amax"):
                raise RuntimeError("64-bit integer atomic scatter_reduce is unsupported on Apple M1 / macOS 14.")
            return fn(*args, **kwargs)

        return wrapped

    for obj, name, fn in (
        (torch.Tensor, "scatter_reduce_", torch.Tensor.scatter_reduce_),
        (torch.Tensor, "scatter_reduce", torch.Tensor.scatter_reduce),
        (torch, "scatter_reduce", torch.scatter_reduce),
    ):
        monkeypatch.setattr(obj, name, checked_scatter_reduce(fn))

    tensor_ref = np.arange(20).reshape((4, 5))
    # Every form a selection of one axis takes, with the entries it selects. A trailing None leaves a single axis.
    selections = [
        (
            (None, np.arange(size)),
            (1, np.array((1,))),
            (slice(1, 4), np.arange(1, 4)),
            (range(0, size, 2), np.arange(0, size, 2)),
            ([3, 0, 2], np.array((3, 0, 2))),
            (np.array((3, 0, 2)), np.array((3, 0, 2))),
            (torch.tensor((3, 0, 2), device=gs.device), np.array((3, 0, 2))),
            (torch.tensor((True, False, True, True, False)[:size], device=gs.device), np.array((0, 2, 3))),
        )
        for size in tensor_ref.shape
    ]
    for (selection_0, idx_0), (selection_1, idx_1) in itertools.product(*selections):
        idx = np.ix_(idx_0, idx_1)
        tensor = torch.as_tensor(tensor_ref, dtype=gs.tc_float, device=gs.device)
        assert_equal(tensor[indices_to_mask(selection_0, selection_1, boolean_mask=False)], tensor_ref[idx])

        # A value is a scalar, broadcast along either axis, holds the selected entries, or holds every entry of the
        # axes selected by a mask, the selected entries being written in the order of the selection.
        n_0, n_1 = len(idx_0), len(idx_1)
        blocks = (np.arange(n_1), np.arange(n_0)[:, None], np.arange(n_0 * n_1).reshape((n_0, n_1)))
        values_and_blocks = [(7, 7), *[(block, block) for block in blocks]]
        is_mask = []
        for selection in (selection_0, selection_1):
            is_mask.append(isinstance(selection, torch.Tensor) and selection.dtype == torch.bool)
        if any(is_mask):
            full_value_shape, full_value_idx = [], []
            for size, axis_idx, is_axis_mask in zip(tensor_ref.shape, (idx_0, idx_1), is_mask):
                full_value_shape.append(size if is_axis_mask else len(axis_idx))
                full_value_idx.append(axis_idx if is_axis_mask else np.arange(len(axis_idx)))
            full_value = np.arange(np.prod(full_value_shape)).reshape(full_value_shape)
            values_and_blocks.append((full_value, full_value[np.ix_(*full_value_idx)]))
        mask = indices_to_mask(selection_0, selection_1)
        for dtype in (gs.tc_float, torch.uint32):
            for value, block in values_and_blocks:
                if isinstance(value, int):
                    value_tensor = value
                else:
                    value_tensor = torch.as_tensor(value, dtype=dtype, device=gs.device)
                if value is block:
                    assert_equal(broadcast_tensor(value_tensor, dtype, (n_0, n_1)), np.broadcast_to(block, (n_0, n_1)))
                tensor_written = torch.as_tensor(tensor_ref, dtype=dtype, device=gs.device)
                assign_indexed_tensor(tensor_written, mask, value_tensor)
                expected = tensor_ref.copy()
                expected[idx] = block
                assert_equal(tensor_written, expected)

    # A selection of two dimensions takes one row of entries per selected environment, or a row shared by all of them.
    # A write keeps the last occurrence of an entry repeated in a row, and the last row of a repeated environment.
    for selection_0, idx_0 in (*selections[0], (torch.tensor((3, 0, 3), device=gs.device), np.array((3, 0, 3)))):
        rows = (np.arange(len(idx_0))[:, None] + (4, 1, 4)) % 5
        for rows_idx in (rows, rows[:1]):
            idx_0_block, rows_block = np.broadcast_arrays(idx_0[:, None], rows_idx)
            mask = indices_to_mask(selection_0, rows_idx, boolean_mask=False, pair_rows=True)
            tensor = torch.as_tensor(tensor_ref, dtype=gs.tc_float, device=gs.device)
            assert_equal(tensor[mask], tensor_ref[idx_0_block, rows_block])
            for value in (7, np.arange(rows_block.size).reshape(rows_block.shape)):
                tensor = torch.as_tensor(tensor_ref, dtype=gs.tc_float, device=gs.device)
                value_tensor = value if isinstance(value, int) else torch.as_tensor(value, device=gs.device)
                assign_indexed_tensor(tensor, mask, value_tensor)
                expected = tensor_ref.copy()
                values_block = np.broadcast_to(value, rows_block.shape)
                for i in {i_0: i for i, i_0 in enumerate(idx_0)}.values():
                    for i_0, i_1, entry in zip(idx_0_block[i], rows_block[i], values_block[i]):
                        expected[i_0, i_1] = entry
                assert_equal(tensor, expected)

    # Device index tensors of one or several entries stay on the device for reads and writes unless 'allow_fancy=False'.
    device_selections = (
        (torch.tensor((2,), dtype=torch.int32, device=gs.device), np.array((2,))),
        (torch.tensor((-1,), dtype=torch.int64, device=gs.device), np.array((3,))),
        (torch.tensor(2, dtype=torch.int32, device=gs.device), np.array((2,))),
        (torch.tensor((3, 0), dtype=torch.int32, device=gs.device), np.array((3, 0))),
    )
    col_int32 = torch.tensor((1, 4), dtype=torch.int32, device=gs.device)
    col_bool = torch.tensor((True, False, True, False, False), dtype=torch.bool, device=gs.device)
    for selection_0, idx_0 in device_selections:
        for selection_1, idx_1, is_bool_col in (
            (None, np.arange(5), False),
            (col_int32, np.array((1, 4)), False),
            (col_bool, np.array((0, 2)), True),
        ):
            idx = np.ix_(idx_0, idx_1)
            if not is_bool_col:
                tensor_read = torch.as_tensor(tensor_ref, dtype=gs.tc_float, device=gs.device)
                with no_cuda_sync():
                    read_out = tensor_read[indices_to_mask(selection_0, selection_1, boolean_mask=False)]
                assert_equal(read_out, tensor_ref[idx])
            for dtype in (gs.tc_float, torch.uint32):
                tensor_scalar = torch.as_tensor(tensor_ref, dtype=dtype, device=gs.device)
                tensor_block = torch.as_tensor(tensor_ref, dtype=dtype, device=gs.device)
                block_np = np.arange(len(idx_0) * len(idx_1)).reshape((len(idx_0), len(idx_1)))
                block = torch.as_tensor(block_np, dtype=dtype, device=gs.device)
                with no_cuda_sync():
                    mask = indices_to_mask(selection_0, selection_1)
                    assign_indexed_tensor(tensor_scalar, mask, 7)
                    assign_indexed_tensor(tensor_block, mask, block)
                expected_scalar = tensor_ref.copy()
                expected_scalar[idx] = 7
                assert_equal(tensor_scalar, expected_scalar)
                expected_block = tensor_ref.copy()
                expected_block[idx] = block_np
                assert_equal(tensor_block, expected_block)

    # 'allow_fancy=False' turns a single-element device tensor into a slice view and rejects multi-element selections.
    single_idx = torch.tensor((2,), dtype=torch.int32, device=gs.device)
    assert isinstance(indices_to_mask(single_idx)[0], slice if gs.device.type == "cpu" else torch.Tensor)
    tensor_view_src = torch.as_tensor(tensor_ref, dtype=gs.tc_float, device=gs.device)
    view_mask = indices_to_mask(single_idx, allow_fancy=False)
    assert isinstance(view_mask[0], slice)
    view = tensor_view_src[view_mask]
    view.fill_(99)
    expected_view = tensor_ref.copy()
    expected_view[2:3] = 99
    assert_equal(tensor_view_src, expected_view)
    assert_equal(tensor_ref[indices_to_mask(single_idx, to_torch=False)], tensor_ref[2:3])
    for fancy_selection in (col_int32, col_bool):
        with pytest.raises(gs.GenesisException):
            indices_to_mask(fancy_selection, allow_fancy=False)

    # Uploading numpy arrays casts, handles non-contiguous / negative-stride / 0-D inputs, avoids synchronizing CUDA,
    # and on GPU decouples the uploaded tensor from later caller mutations.
    for src, dtype, shape in (
        (np.arange(12, dtype=np.float64).reshape((3, 4)), gs.tc_float, (3, 4)),
        (np.arange(24, dtype=np.float64).reshape((6, 4))[::2], gs.tc_float, (3, 4)),
        (np.arange(12, dtype=np.int64).reshape((3, 4))[::-1, ::-1], gs.tc_int, (3, 4)),
        (np.array(3.5, dtype=np.float64), gs.tc_float, (3, 4)),
    ):
        expected = np.broadcast_to(src, shape).copy()
        with no_cuda_sync():
            uploaded = broadcast_tensor(src, dtype, shape)
        if gs.device.type != "cpu":
            src[...] = -1
        assert_equal(uploaded, expected)


@pytest.mark.required
@pytest.mark.parametrize("backend", [None])
def test_init_no_torch_set_defaults(monkeypatch):
    def torch_set_default(*args, **kwargs):
        raise AssertionError("Genesis must leave the global defaults of torch alone.")

    for name in ("set_default_device", "set_default_dtype", "set_default_tensor_type"):
        monkeypatch.setattr(torch, name, torch_set_default)
    gs.init(backend=gs.cpu)
    gs.destroy()


@pytest.mark.required
def test_fps_algorithm_core():
    # Shape, dtype, determinism, anchor-on-no-seed, and invalid n_samples all in one test.
    points = np.random.default_rng(1).random((50, 3))
    out_a = pc.furthest_point_sample(points, 10, seed=42)
    out_b = pc.furthest_point_sample(points, 10, seed=42)
    assert out_a.shape == (10, 3)
    assert out_a.dtype == gs.np_float
    assert_equal(out_a, out_b)

    # With seed=None the first sample is the first input point (deterministic anchor).
    anchor = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    out_anchor = pc.furthest_point_sample(anchor, 3, seed=None)
    assert_allclose(out_anchor[0], anchor[0], tol=1e-5)

    with pytest.raises(gs.GenesisException):
        pc.furthest_point_sample(np.zeros((5, 3)), 10, seed=None)


@pytest.mark.cache(False)
@pytest.mark.required
def test_fps_mesh_sampling_end_to_end(monkeypatch, tmp_path):
    # Shape/dtype/determinism, on-surface points, minimum separation, and box-aligned normals all in one scene.
    mesh = trimesh.creation.box((1.0, 1.0, 1.0))
    points_a = pc.sample_mesh_point_cloud(mesh.vertices, mesh.faces, 16, n_candidates=400, seed=7)
    # An empty cache directory makes the second call sample from scratch
    monkeypatch.setenv("GS_CACHE_FILE_PATH", str(tmp_path / "empty_cache"))
    points_b = pc.sample_mesh_point_cloud(mesh.vertices, mesh.faces, 16, n_candidates=400, seed=7)
    assert points_a.shape == (16, 3)
    assert points_a.dtype == gs.np_float
    assert_equal(points_a, points_b)

    _, dist, _ = mesh.nearest.on_surface(points_a)
    assert dist.max() < 1e-5

    pairwise = np.linalg.norm(points_a[:, None, :] - points_a[None, :, :], axis=-1)
    np.fill_diagonal(pairwise, np.inf)
    assert pairwise.min() > 0.2

    # Box face normals are axis-aligned unit vectors. Unit-length + `max(|n|) == 1` is sufficient: by Pythagoras the
    # other two components must be ~0.
    _, normals = pc.sample_mesh_point_cloud(
        mesh.vertices, mesh.faces, 32, n_candidates=800, seed=0, return_normals=True
    )
    assert_allclose(np.linalg.norm(normals, axis=1), 1.0, tol=1e-5)
    assert_allclose(np.abs(normals).max(axis=1), 1.0, tol=1e-4)


@pytest.mark.cache(False)
@pytest.mark.required
def test_fps_cache_round_trip():
    mesh = trimesh.creation.box((1.0, 1.0, 1.0))
    # Samples lie on the surface, so they follow any move of the vertices. Perturbing the mesh the way re-exporting it
    # would, then getting the very samples of the original back, is what proves they were read from the cache.
    reexported_verts = mesh.vertices + np.random.uniform(-1e-7, 1e-7, mesh.vertices.shape)
    # Run both `return_normals` paths: first call writes the cache; the others hit it; outputs identical.
    for return_normals in (True, False):
        kwargs = dict(
            faces=mesh.faces,
            n_points=5,
            n_candidates=10,
            return_normals=return_normals,
            seed=7,
        )
        first = pc.sample_mesh_point_cloud(verts=mesh.vertices, **kwargs)
        assert_equal(first, pc.sample_mesh_point_cloud(verts=mesh.vertices, **kwargs))
        assert_equal(first, pc.sample_mesh_point_cloud(verts=reexported_verts, **kwargs))


@pytest.mark.cache(False)
@pytest.mark.required
def test_mesh_particle_sampling_cache():
    # A change smaller than the noise of a mesh re-export can round the fitted grid up by a whole layer.
    for width, n_layers in ((0.10499998, 10), (0.10500002, 11), (0.10499998, 10)):
        mesh = gs.Mesh.from_trimesh(trimesh.creation.box((width, 0.04, 0.03)))
        particles = mesh.particlize(p_size=0.01, sampler="regular")
        assert particles.shape == (n_layers * 4 * 3, 3)


@pytest.mark.cache(False)
@pytest.mark.required
def test_gs_mesh_sample_point_cloud_wrapper():
    mesh = trimesh.creation.box((0.2, 0.4, 0.6))
    gmesh = gs.Mesh.from_trimesh(mesh)
    points, normals = gmesh.sample_point_cloud(10, n_candidates=300, seed=67, return_normals=True)
    assert points.shape == (10, 3)
    assert normals.shape == (10, 3)
    _, dist, _ = mesh.nearest.on_surface(points)
    assert dist.max() < 1e-5
    assert_allclose(np.linalg.norm(normals, axis=1), 1.0, tol=1e-5)


@pytest.mark.required
def test_solver_state_change_trackers(show_viewer):
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, -2.0, 1.5),
            camera_lookat=(0.0, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    cube = scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, 0.0, 0.5),
        ),
    )
    scene.build(n_envs=2)

    solver = scene.rigid_solver

    # An eager subscriber is called back once per setter, whatever the setters this one calls, with the categories that
    # changed among its own and the environments given
    eager_events = []
    solver.changelog.subscribe(
        Subscriber(
            to=frozenset({StateChange.GEOMETRY, StateChange.DYNAMICS}),
            callback=lambda changes, **indices: eager_events.append((changes, indices["envs_idx"])),
        )
    )
    # A tracker reports every environment modified until its first pull, then the changes of its categories since its
    # last pull and the environments they reached
    geometry_tracker = solver.changelog.track(StateChange.GEOMETRY)
    dynamics_tracker = solver.changelog.track(StateChange.DYNAMICS)
    assert geometry_tracker.is_modified()
    assert geometry_tracker.pull().envs is None
    dynamics_tracker.pull()
    assert not geometry_tracker.is_modified()
    assert geometry_tracker.pull() is None

    cube.set_pos([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]], zero_velocity=False)
    assert eager_events == [(frozenset({StateChange.GEOMETRY}), None)]
    assert not dynamics_tracker.is_modified()
    record = geometry_tracker.pull()
    assert record.changes == frozenset({StateChange.GEOMETRY})
    assert record.envs is None
    assert dynamics_tracker.pull() is None
    assert geometry_tracker.pull() is None

    # A setter targeting some environments reports them alone
    cube.set_pos([[0.0, 0.0, 3.0]], envs_idx=[1], zero_velocity=False)
    assert eager_events[1:] == [(frozenset({StateChange.GEOMETRY}), [1])]
    assert_equal(geometry_tracker.pull().envs, [False, True])

    # A velocity setter changes DYNAMICS alone, and a default set_pos both categories
    cube.set_dofs_velocity(0.0)
    assert geometry_tracker.pull() is None
    assert dynamics_tracker.pull().changes == frozenset({StateChange.DYNAMICS})

    # Reads record nothing
    solver.get_links_pos()
    assert geometry_tracker.pull() is None

    geometry_dynamics_tracker = solver.changelog.track(StateChange.GEOMETRY, StateChange.DYNAMICS)
    geometry_dynamics_tracker.pull()
    cube.set_pos([[0.0, 0.0, 4.0], [0.0, 0.0, 5.0]])
    assert geometry_dynamics_tracker.is_modified(StateChange.DYNAMICS)
    assert geometry_dynamics_tracker.pull().changes == frozenset({StateChange.GEOMETRY, StateChange.DYNAMICS})
    eager_events.clear()
    cube.set_pos([[0.0, 0.0, 6.0]], envs_idx=[1], zero_velocity=True)
    assert eager_events == [(frozenset({StateChange.GEOMETRY, StateChange.DYNAMICS}), [1])]

    # A setter that raises still calls back for the setters it called
    eager_events.clear()
    with pytest.raises(gs.GenesisException):
        cube.set_pos([[0.0, 0.0, 4.0]] * 3, zero_velocity=True)
    assert eager_events == [(frozenset({StateChange.DYNAMICS}), None)]

    # A setter modifies the solver until the next step commits it, which reports every environment modified
    assert solver.changelog.is_modified(StateChange.GEOMETRY)
    scene.step()
    assert not solver.changelog.is_modified()
    assert geometry_tracker.pull().envs is None
    dynamics_tracker.pull()

    # The external wrench changes INPUT alone, and leaves the quantities derived from the state as they were
    links_acc = cube.get_links_acc()
    input_tracker = solver.changelog.track(StateChange.INPUT)
    input_tracker.pull()
    cube.base_link.apply_external_wrench(force=[0.0, 0.0, 1.0], torque=[0.0, 0.0, 1.0])
    assert input_tracker.pull().changes == frozenset({StateChange.INPUT})
    assert geometry_tracker.pull() is None
    assert dynamics_tracker.pull() is None
    assert_equal(cube.get_links_acc(), links_acc)
    assert not solver.changelog.is_modified()

    # Empty selections modify no state, so they neither record changes nor notify eager subscribers
    model_tracker = solver.changelog.track(StateChange.MODEL)
    model_tracker.pull()
    eager_events.clear()
    solver.apply_links_external_wrench(force=(0.0, 0.0, 0.0), torque=(0.0, 0.0, 0.0), links_idx=(), envs_idx=0)
    solver.set_base_links_pos(pos=(0.0, 0.0, 0.0), links_idx=(), envs_idx=0)
    solver.set_dofs_velocity(velocity=None, dofs_idx=slice(0, 0), envs_idx=0)
    solver.set_dofs_kp(kp=(), dofs_idx=())
    cube.set_pos(pos=(0.0, 0.0, 0.0), envs_idx=[])
    assert not eager_events
    assert input_tracker.pull() is None
    assert geometry_tracker.pull() is None
    assert dynamics_tracker.pull() is None
    assert model_tracker.pull() is None

    # A shared (non-batched) model setter ignores envs_idx and still mutates the model when envs_idx is empty
    solver.set_dofs_damping(damping=0.0, envs_idx=[])
    assert model_tracker.pull().changes == frozenset({StateChange.MODEL})

    # A tracker of the items reports the environments and the items each write names, as given, a step reaching every
    # one of them
    items_tracker = Tracker(solver.changelog, StateChange.GEOMETRY, track_item_indices=True)
    assert items_tracker.pull().masks is None
    cube.set_dofs_position([0.5], dofs_idx_local=[2], envs_idx=[1])
    ((envs_idx, ((name, dofs_idx),)),) = items_tracker.pull().masks
    assert name == "dofs_idx"
    assert_equal(envs_idx, [1])
    assert_equal(dofs_idx, [cube.dof_start + 2])
    scene.step()
    assert items_tracker.pull().masks is None

    # A whole-state restore reaches every environment and leaves the model untouched when no dynamic constraints exist
    scene.reset()
    assert geometry_tracker.pull().envs is None
    assert model_tracker.pull() is None


@pytest.mark.required
def test_changelog_refresh():
    ENVS = Size("envs")

    class _DummyData(Data):
        pos: qd.Tensor = field(float, shape=(ENVS,), kind=DataKind.STATE, change=StateChange.GEOMETRY)
        vel: qd.Tensor = field(float, shape=(ENVS,), kind=DataKind.STATE, change=StateChange.DYNAMICS)
        warm_start: qd.Tensor = field(
            float, shape=(ENVS,), kind=DataKind.WARM_START, invalidated_by=(StateChange.GEOMETRY,)
        )
        derived: qd.Tensor = field(float, shape=(ENVS,), kind=DataKind.DERIVED, invalidated_by=(StateChange.GEOMETRY,))
        scratch: qd.Tensor = field(float, shape=(ENVS,), kind=DataKind.SCRATCH)
        chained: qd.Tensor = field(float, shape=(ENVS,), kind=DataKind.DERIVED)
        command: qd.Tensor = field(float, shape=(ENVS,), kind=DataKind.STATE, change=StateChange.INPUT)

    @qd.kernel
    def kernel_optional_write(envs_idx: qd.Tensor, data: _DummyData, write_geom: qd.template()):
        for i_b_ in range(envs_idx.shape[0]):
            i_b = envs_idx[i_b_]
            data.vel[i_b] = 1.0
            if qd.static(write_geom):
                data.pos[i_b] = 2.0
                data.warm_start[i_b] = 3.0

    @qd.kernel
    def kernel_clear_warm_start(envs_idx: qd.Tensor, data: _DummyData, reset_warm_start: qd.template()):
        for i_b_ in range(envs_idx.shape[0]):
            i_b = envs_idx[i_b_]
            data.derived[i_b] = 0.0
            if qd.static(reset_warm_start):
                data.warm_start[i_b] = 0.0

    @qd.kernel
    def kernel_masked_clear_warm_start(envs_mask: qd.Tensor, data: _DummyData):
        for i_b in range(envs_mask.shape[0]):
            if envs_mask[i_b]:
                data.warm_start[i_b] = 0.0

    @qd.kernel
    def kernel_clear_command(data: _DummyData):
        for i_b in range(data.command.shape[0]):
            data.command[i_b] = 0.0

    @qd.kernel
    def kernel_refresh_derived(envs_mask: qd.Tensor, data: _DummyData):
        for i_b in range(envs_mask.shape[0]):
            if envs_mask[i_b]:
                data.derived[i_b] = data.vel[i_b]

    @qd.kernel
    def kernel_chain(data: _DummyData):
        for i_b in range(data.chained.shape[0]):
            data.chained[i_b] = 2.0 * data.derived[i_b]

    N_ENVS = 3
    data = _DummyData(sizes={ENVS: N_ENVS})
    changelog = ChangeLog(N_ENVS)
    changelog.register_arrays(iter_data(SimpleNamespace(data=data), "data"))

    all_envs_mask = torch.ones(N_ENVS, dtype=torch.bool, device=gs.device)
    sentinel = torch.tensor([1.0, 2.0, 3.0], dtype=gs.tc_float, device=gs.device)

    def write_array(array, values):
        qd_from_torch(array, values)
        if gs.backend == gs.metal:
            torch.mps.synchronize()

    def refresh_warm_start(envs_mask=None):
        kernel_masked_clear_warm_start(all_envs_mask if envs_mask is None else envs_mask, data)

    def refresh_derived(envs_mask=None):
        kernel_refresh_derived(all_envs_mask if envs_mask is None else envs_mask, data)

    def clear_command():
        kernel_clear_command(data)

    changelog.register_refresh(refresh_warm_start)
    changelog.register_refresh(clear_command)
    write_array(data.warm_start, sentinel)
    changelog.commit()

    env_0 = torch.tensor([0], dtype=gs.tc_int, device=gs.device)
    geom_tracker = changelog.track(StateChange.GEOMETRY)
    dyn_tracker = changelog.track(StateChange.DYNAMICS)
    geom_tracker.pull()
    dyn_tracker.pull()

    # Inactive qd.static(False) branches leave GEOMETRY and warm-start tracking untouched
    kernel_optional_write(env_0, data, write_geom=False)
    assert geom_tracker.pull() is None
    assert dyn_tracker.pull().changes == frozenset({StateChange.DYNAMICS})
    changelog.refresh_states()
    assert_equal(qd_to_torch(data.warm_start), sentinel)

    # Enabling the static branch on the same kernel records the GEOMETRY write and warm-start update
    kernel_optional_write(env_0, data, write_geom=True)
    assert_equal(geom_tracker.pull().envs, [True, False, False])
    changelog.refresh_states()
    assert_equal(qd_to_torch(data.warm_start), [3.0, 2.0, 3.0])

    # Re-invoking with False hits the False specialization and records DYNAMICS alone
    kernel_optional_write(env_0, data, write_geom=False)
    assert geom_tracker.pull() is None
    assert dyn_tracker.pull().changes == frozenset({StateChange.DYNAMICS})

    # An unrelated DYNAMICS change in env 1 followed by a partial warm-start restore in env 0 keeps env 1 warm
    write_array(data.warm_start, sentinel)
    changelog.commit()
    changelog.add(data.vel, envs_idx=[1])
    changelog.add(data.pos, data.warm_start, envs_idx=[0])
    changelog.refresh_states()
    assert_equal(qd_to_torch(data.warm_start), sentinel)

    # A GEOMETRY change in env 2 followed by a partial warm-start restore in env 0 refreshes env 2 alone
    changelog.add(data.pos, envs_idx=[2])
    changelog.add(data.pos, data.warm_start, envs_idx=[0])
    changelog.refresh_states()
    assert_equal(qd_to_torch(data.warm_start), [1.0, 2.0, 0.0])

    # A warm-start write reading no sources stays invalidated by a subsequent GEOMETRY change
    write_array(data.warm_start, sentinel)
    kernel_clear_warm_start(env_0, data, reset_warm_start=True)
    assert_equal(qd_to_torch(data.warm_start), [0.0, 2.0, 3.0])
    write_array(data.warm_start, sentinel)
    changelog.add(data.pos, envs_idx=[0])
    changelog.refresh_states()
    assert_equal(qd_to_torch(data.warm_start), [0.0, 2.0, 3.0])

    # A clear kernel with reset_warm_start=False leaves warm-start staleness intact in other environments
    write_array(data.warm_start, sentinel)
    changelog.add(data.pos, envs_idx=[1])
    kernel_clear_warm_start(env_0, data, reset_warm_start=False)
    changelog.refresh_states()
    assert_equal(qd_to_torch(data.warm_start), [1.0, 0.0, 3.0])

    # Restoring a modified checkpoint invalidates warm starts in every env, while an unmodified restore keeps them fresh
    write_array(data.warm_start, sentinel)
    changelog.restore(is_modified=True)
    changelog.refresh_states()
    assert_equal(qd_to_torch(data.warm_start), [0.0, 0.0, 0.0])

    write_array(data.warm_start, sentinel)
    changelog.restore(is_modified=False)
    changelog.refresh_states()
    assert_equal(qd_to_torch(data.warm_start), sentinel)

    # Saving an exact frame applies per-environment invalidations and leaves expired inputs available for inspection.
    write_array(data.command, sentinel)
    changelog.mark_stale(StateChange.INPUT)
    changelog.add(data.pos, envs_idx=[1])
    changelog.refresh_states(policy=REFRESH_POLICY.INVALIDATION)
    assert not changelog.is_stale(data.warm_start)
    assert_equal(qd_to_torch(data.warm_start), [1.0, 0.0, 3.0])
    assert changelog.is_stale(StateChange.INPUT)
    assert_equal(qd_to_torch(data.command), sentinel)

    # Clearing the input must leave later invalidations pending for the next unfiltered refresh.
    changelog.add(data.pos, envs_idx=[2])
    changelog.refresh_states(policy=REFRESH_POLICY.EXPLICIT)
    assert not changelog.is_stale(StateChange.INPUT)
    assert_equal(qd_to_torch(data.command), 0.0)
    assert changelog.is_stale(data.warm_start)
    changelog.refresh_states()
    assert not changelog.is_stale(data.warm_start)
    assert_equal(qd_to_torch(data.warm_start), [1.0, 0.0, 0.0])

    # Marking an array explicitly selects every environment and preserves its registered policy.
    changelog.mark_stale(data.warm_start)
    changelog.refresh_states(policy=REFRESH_POLICY.EXPLICIT)
    assert changelog.is_stale(data.warm_start)
    changelog.refresh_states(policy=REFRESH_POLICY.INVALIDATION)
    assert_equal(qd_to_torch(data.warm_start), 0.0)

    # Partial is_fresh checks follow invalidated_by categories and excluded arrays
    changelog.commit()
    changelog.add(data.vel, envs_idx=[0])
    assert changelog.is_fresh(data.derived, excluded=(data.pos,))
    changelog.add(data.pos, envs_idx=[1])
    assert not changelog.is_fresh(data.derived)
    assert changelog.is_fresh(data.derived, envs_idx=[0])
    assert not changelog.is_fresh(data.derived, envs_idx=[1])
    assert changelog.is_fresh(data.derived, excluded=(data.pos,))
    changelog.add(data.vel, envs_idx=[2])
    assert changelog.is_fresh(data.derived, excluded=(data.pos,))

    # Registering a derived refresh makes subsequent reads and chained kernels follow its sources
    kernel_chain(data)
    changelog.register_refresh(refresh_derived)
    changelog.commit()
    write_array(data.vel, torch.tensor([4.0, 5.0, 6.0], dtype=gs.tc_float, device=gs.device))
    changelog.add(data.vel)
    assert not changelog.is_fresh(data.derived)
    kernel_chain(data)
    assert_equal(qd_to_torch(data.chained), [8.0, 10.0, 12.0])
    changelog.add(data.vel, envs_idx=[1])
    assert not changelog.is_fresh(data.chained)

    # A partial launch leaves the skipped environments pending. Applying the remaining mask refreshes them.
    manual_data = _DummyData(sizes={ENVS: N_ENVS})
    manual_log = ChangeLog(N_ENVS)
    manual_log.register_arrays(iter_data(SimpleNamespace(data=manual_data), "data"))
    write_array(manual_data.vel, torch.tensor([1.0, 2.0, 3.0], dtype=gs.tc_float, device=gs.device))
    write_array(manual_data.derived, torch.tensor([1.0, 2.0, 3.0], dtype=gs.tc_float, device=gs.device))
    manual_log.commit()
    write_array(manual_data.vel, torch.tensor([10.0, 20.0, 30.0], dtype=gs.tc_float, device=gs.device))
    manual_log.add(manual_data.pos, envs_idx=[0, 2])
    assert qd_to_torch(manual_data.derived) is None
    stale_envs_mask = manual_log.get_stale_envs_mask(manual_data.derived)
    assert_equal(stale_envs_mask, [True, False, True])
    env_0_mask = torch.tensor([True, False, False], dtype=torch.bool, device=gs.device)
    if gs.backend == gs.metal:
        torch.mps.synchronize()
    kernel_refresh_derived(env_0_mask, manual_data)
    assert manual_log.is_fresh(manual_data.derived, envs_idx=[0, 1])
    assert not manual_log.is_fresh(manual_data.derived, envs_idx=[2])
    remaining_envs_mask = manual_log.get_stale_envs_mask(manual_data.derived)
    assert_equal(remaining_envs_mask, [False, False, True])
    if gs.backend == gs.metal:
        torch.mps.synchronize()
    kernel_refresh_derived(remaining_envs_mask, manual_data)
    assert manual_log.is_fresh(manual_data.derived)
    assert_equal(qd_to_torch(manual_data.derived), [10.0, 2.0, 30.0])

    manual_log.add(manual_data.pos, envs_idx=[1])
    env_1_mask = manual_log.get_stale_envs_mask(manual_data.derived)
    assert_equal(env_1_mask, [False, True, False])
    if gs.backend == gs.metal:
        torch.mps.synchronize()
    kernel_refresh_derived(env_1_mask, manual_data)
    assert manual_log.is_fresh(manual_data.derived)
    assert_equal(qd_to_torch(manual_data.derived), [10.0, 20.0, 30.0])

    # Independent derived writes must keep separate dependency clocks, even across a checkpoint restore.
    manual_log.add(manual_data.chained)
    manual_log.add(manual_data.pos, envs_idx=[0])
    manual_log.add(manual_data.vel, envs_idx=[1])
    assert manual_log.is_fresh(manual_data.chained, excluded=(manual_data.pos,), envs_idx=[0])
    assert not manual_log.is_fresh(manual_data.chained, excluded=(manual_data.pos,), envs_idx=[1])
    manual_log.add(manual_data.derived)
    assert not manual_log.is_fresh(manual_data.chained)
    manual_log.add(manual_data.derived, manual_data.chained, envs_idx=[0])
    assert manual_log.is_fresh(manual_data.derived, envs_idx=[1])
    assert not manual_log.is_fresh(manual_data.chained, envs_idx=[1])
    assert manual_log.is_fresh(manual_data.chained, excluded=(manual_data.vel,), envs_idx=[1])
    manual_log.restore(is_modified=False)
    assert manual_log.is_fresh(manual_data.chained)

    # Restoring a state records scratch writes and drops pending item-tracking refreshes, while later writes fire them
    item_data = _DummyData(sizes={ENVS: N_ENVS})
    item_log = ChangeLog(N_ENVS)
    item_log.register_arrays(iter_data(SimpleNamespace(data=item_data), "data"))
    item_log.commit()

    refreshed = []

    def refresh_item_warm_start(record):
        refreshed.append(record)
        kernel_masked_clear_warm_start(all_envs_mask, item_data)

    items_refresh_tracker = Tracker(
        item_log, StateChange.GEOMETRY, item_data.scratch, follow_commits=False, track_item_indices=True
    )
    item_log.register_refresh(refresh_item_warm_start, tracker=items_refresh_tracker)
    scratch_tracker = item_log.track(item_data.scratch)
    scratch_tracker.pull()
    item_log.add(item_data.pos, envs_idx=[0])
    item_log.restore(is_modified=False)
    assert scratch_tracker.pull().envs is None
    item_log.refresh_states()
    assert not refreshed
    item_log.add(item_data.pos, envs_idx=[1])
    item_log.refresh_states(policy=REFRESH_POLICY.INVALIDATION)
    assert not refreshed
    item_log.refresh_states(policy=REFRESH_POLICY.TRACKED)
    assert len(refreshed) == 1
    assert_equal(refreshed[0].envs, [False, True, False])

    # Empty 2D per-environment item selections suppress explicit ChangeLog.add writes inside @mutates methods
    item_data_2d = _DummyData(sizes={ENVS: N_ENVS})

    class _DummySolver:
        is_recording = False
        requires_grad = False

        def __init__(self, changelog: ChangeLog):
            self.changelog = changelog

        @mutates
        def write_items(self, items_idx, envs_idx=None):
            self.changelog.add(item_data_2d.pos, envs_idx=envs_idx)

    item_log_2d = ChangeLog(N_ENVS, items_args=("items_idx",))
    item_log_2d.register_arrays(iter_data(SimpleNamespace(data=item_data_2d), "data"))
    item_log_2d.commit()
    dummy_solver = _DummySolver(item_log_2d)
    item_tracker_2d = item_log_2d.track(StateChange.GEOMETRY)
    item_tracker_2d.pull()
    dummy_solver.write_items(items_idx=torch.empty((N_ENVS, 0), dtype=gs.tc_int, device=gs.device))
    assert item_tracker_2d.pull() is None
    dummy_solver.write_items(items_idx=torch.zeros((N_ENVS, 1), dtype=gs.tc_int, device=gs.device))
    assert item_tracker_2d.pull().changes == frozenset({StateChange.GEOMETRY})


@pytest.mark.required
def test_changelog_trackable_release():
    ENVS = Size("envs")

    class _DummyData(Data):
        warm_start: qd.Tensor = field(
            float, shape=(ENVS,), kind=DataKind.WARM_START, invalidated_by=(StateChange.GEOMETRY,)
        )

    @qd.kernel
    def kernel_write_warm_start(envs_idx: qd.Tensor, data: _DummyData):
        for i_b_ in range(envs_idx.shape[0]):
            i_b = envs_idx[i_b_]
            data.warm_start[i_b] = 3.0

    @qd.kernel
    def kernel_masked_clear_warm_start(envs_mask: qd.Tensor, data: _DummyData):
        for i_b in range(envs_mask.shape[0]):
            if envs_mask[i_b]:
                data.warm_start[i_b] = 0.0

    N_ENVS = 2
    all_envs_mask = torch.ones(N_ENVS, dtype=torch.bool, device=gs.device)
    env_0 = torch.tensor([0], dtype=gs.tc_int, device=gs.device)

    def refresh_owner_warm_start(owner, envs_mask=None):
        kernel_masked_clear_warm_start(all_envs_mask if envs_mask is None else envs_mask, owner.data)

    # A partial state refresh binding its owner allows the trackable and its data to be collected after kernel launches
    owner = SimpleNamespace(data=_DummyData(sizes={ENVS: N_ENVS}), changelog=ChangeLog(N_ENVS))
    owner.changelog.register_arrays(iter_data(owner, "data"))
    owner.changelog.register_refresh(functools.partial(refresh_owner_warm_start, owner))
    kernel_write_warm_start(env_0, owner.data)
    owner_data_ref = weakref.ref(owner.data)
    del owner
    gc.collect()
    assert owner_data_ref() is None

    # A transient struct argument past position 0 evicts its cached launch effect when collected
    @dataclasses.dataclass(frozen=True)
    class _TransientWrapper:
        data: _DummyData

    @qd.kernel
    def kernel_write_wrapped(data: _DummyData, wrapper: _TransientWrapper):
        for i_b in range(data.warm_start.shape[0]):
            wrapper.data.warm_start[i_b] = 1.0

    persistent_data = _DummyData(sizes={ENVS: N_ENVS})
    persistent_log = ChangeLog(N_ENVS)
    persistent_log.register_arrays(iter_data(SimpleNamespace(data=persistent_data), "data"))
    for _ in range(5):
        kernel_write_wrapped(persistent_data, wrapper=_TransientWrapper(persistent_data))
    gc.collect()
    tracemalloc.start()
    try:
        mem_before, _ = tracemalloc.get_traced_memory()
        for _ in range(500):
            kernel_write_wrapped(persistent_data, wrapper=_TransientWrapper(persistent_data))
        gc.collect()
        mem_after, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert mem_after - mem_before < 10_000


def test_per_solver_gravity():
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, -9.81),
        ),
    )
    scene.add_entity(gs.morphs.Plane())
    scene.add_entity(
        gs.morphs.Box(
            size=(0.4, 0.4, 0.4),
            pos=(0.0, 0.0, 0.5),
        )
    )
    scene.add_entity(
        gs.morphs.Sphere(
            radius=0.1,
            pos=(0.0, 0.0, 0.5),
        ),
        material=gs.materials.MPM.Liquid(),
    )
    scene.build(n_envs=2)

    new_gravity = [0.0, 0.0, -5.0]

    rigid = scene.rigid_solver
    rigid.set_gravity(new_gravity)
    assert_allclose(rigid.get_gravity(), new_gravity, atol=1e-6)

    mpm = scene.mpm_solver
    mpm.set_gravity(new_gravity)
    assert_allclose(mpm.get_gravity(), new_gravity, atol=1e-6)

    # Gravity is per solver, so setting one leaves the other where it was.
    rigid.set_gravity(0.0)
    assert_allclose(rigid.get_gravity(), 0.0, atol=1e-6)
    assert_allclose(mpm.get_gravity(), new_gravity, atol=1e-6)

    # It is per environment too, so naming one leaves the others where they were.
    rigid.set_gravity([0.0, 0.0, -1.0], envs_idx=1)
    assert_allclose(rigid.get_gravity(envs_idx=0), 0.0, atol=1e-6)
    assert_allclose(rigid.get_gravity(envs_idx=1), [0.0, 0.0, -1.0], atol=1e-6)


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 3])
def test_per_env_time(show_viewer, n_envs, tol):
    DT = 0.01
    N_STEPS = 10
    N_MORE_STEPS = 5

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, 0.0, 1.0),
            camera_lookat=(0.0, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Sphere(
            pos=(0.0, 0.0, 1.0),
        ),
    )
    scene.build(n_envs=n_envs)

    for _ in range(N_STEPS):
        scene.step()

    # A scene of no parallel environments has one clock, reported as the scalar the whole scene runs on.
    if n_envs == 0:
        assert_equal(scene.get_time().ndim, 0)
        assert_allclose(scene.get_time(), N_STEPS * DT, tol=tol)
        scene.reset()
        assert_allclose(scene.get_time(), 0.0, tol=tol)
        return

    # Environments reset independently, so resetting one rewinds its clock alone while the others keep theirs, whether
    # it is named by an index counted from either end, by a selection of several, or by a mask.
    scene.reset(envs_idx=-2)
    assert_allclose(scene.get_time(), [N_STEPS * DT, 0.0, N_STEPS * DT], tol=tol)

    for _ in range(N_MORE_STEPS):
        scene.step()
    times_expected = [(N_STEPS + N_MORE_STEPS) * DT, N_MORE_STEPS * DT, (N_STEPS + N_MORE_STEPS) * DT]
    assert_allclose(scene.get_time(), times_expected, tol=tol)
    assert_allclose(scene.get_time(envs_idx=1), N_MORE_STEPS * DT, tol=tol)

    scene.reset(envs_idx=(0, 2))
    assert_allclose(scene.get_time(), [0.0, N_MORE_STEPS * DT, 0.0], tol=tol)

    for _ in range(N_MORE_STEPS):
        scene.step()
    scene.reset(envs_idx=torch.tensor((False, True, False), device=gs.device))
    assert_allclose(scene.get_time(), [N_MORE_STEPS * DT, 0.0, N_MORE_STEPS * DT], tol=tol)


@pytest.mark.required
def test_derived_substeps(show_viewer, tol):
    GRAVITY = -9.81
    N_STEPS = 10
    SUBSTEPS = 5

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.01,
            gravity=(0.0, 0.0, GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            dt=0.01 / SUBSTEPS,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, 0.0, 1.0),
            camera_lookat=(0.0, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
    )
    ball = scene.add_entity(
        gs.morphs.Sphere(
            pos=(0.0, 0.0, 1.0),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.02, 0.02, 0.02),
            pos=(1.0, 0.0, 1.0),
        ),
        material=gs.materials.PBD.Particle(),
    )
    scene.build()

    # A solver integrates at the interval it was given, as many times per scene step as that interval divides the
    # step dt, and every solver reads the same resolution.
    solver = scene.rigid_solver
    assert_equal(solver.substeps, SUBSTEPS)
    assert_allclose(solver.substep_dt, 0.01 / SUBSTEPS, tol=gs.EPS)

    # A step advances the step dt whatever the rate: the fall accumulates once per substep, at the solver dt, for as
    # many substeps as the ratio gives.
    for _ in range(N_STEPS):
        scene.step()
    n_substeps = N_STEPS * solver.substeps
    expected_z = 1.0 + GRAVITY * solver.substep_dt**2 * n_substeps * (n_substeps + 1) / 2
    assert_allclose(ball.get_pos()[2], expected_z, tol=tol)

    # The substep loop advances every active solver once per iteration, so the interval one of them asks for is the
    # rate they all take, whether they asked for one or not.
    assert_equal(scene.pbd_solver.substeps, SUBSTEPS)

    # The substeps shorthand decides the rate of every solver when none asks for one of its own
    scene_from_substeps = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.01,
            gravity=(0.0, 0.0, GRAVITY),
            substeps=SUBSTEPS,
        ),
        show_viewer=False,
    )
    ball_from_substeps = scene_from_substeps.add_entity(
        gs.morphs.Sphere(
            pos=(0.0, 0.0, 1.0),
        ),
    )
    scene_from_substeps.add_entity(
        morph=gs.morphs.Box(
            size=(0.02, 0.02, 0.02),
            pos=(1.0, 0.0, 1.0),
        ),
        material=gs.materials.PBD.Particle(),
    )
    scene_from_substeps.build()
    assert_equal(scene_from_substeps.rigid_solver.substeps, SUBSTEPS)
    assert_allclose(scene_from_substeps.rigid_solver.substep_dt, 0.01 / SUBSTEPS, tol=gs.EPS)

    # The constraint time constant is floored against the substep the rigid solver integrates at, so the contacts are
    # as stiff as in a scene whose rigid solver asks for that rate itself.
    timeconst, *_ = ball_from_substeps.geoms[0].get_sol_params()
    timeconst_ref, *_ = ball.geoms[0].get_sol_params()
    assert timeconst + gs.EPS >= 2.0 * scene_from_substeps.rigid_solver.substep_dt
    assert_allclose(timeconst, timeconst_ref, tol=gs.EPS)

    # The rate reaches what integrates, not only what reports it: a solver settles its buffers as it builds, so a rate
    # settled afterwards would leave it stepping the scene interval as many times as the shorter one.
    for _ in range(N_STEPS):
        scene_from_substeps.step()
    n_substeps = N_STEPS * SUBSTEPS
    expected_z = 1.0 + GRAVITY * scene_from_substeps.rigid_solver.substep_dt**2 * n_substeps * (n_substeps + 1) / 2
    assert_allclose(ball_from_substeps.get_pos()[2], expected_z, tol=tol)

    # A differentiable scene replays the substeps of a step, as many as the rate a solver dt derives: the gradient of
    # the position over one step reaches the velocity it started from through every one of them.
    scene_differentiable = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.01,
            gravity=(0.0, 0.0, GRAVITY),
            requires_grad=True,
        ),
        rigid_options=gs.options.RigidOptions(
            dt=0.01 / SUBSTEPS,
        ),
        show_viewer=False,
    )
    ball_differentiable = scene_differentiable.add_entity(
        gs.morphs.Sphere(
            pos=(0.0, 0.0, 1.0),
        ),
    )
    scene_differentiable.build()
    assert_equal(scene_differentiable.rigid_solver.substeps, SUBSTEPS)
    velocity = torch.tensor([0.0, 0.0, 0.5], dtype=gs.tc_float, device=gs.device, requires_grad=True)
    ball_differentiable.set_dofs_velocity(velocity, dofs_idx_local=slice(0, 3))
    scene_differentiable.step()
    ball_differentiable.get_pos()[2].backward()
    assert_allclose(velocity.grad, (0.0, 0.0, 0.01), tol=tol)

    # Two solvers asking for intervals that imply different counts have no one rate to advance at, and are rejected.
    with pytest.raises(gs.GenesisException, match="Solvers integrating at different rates"):
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=0.01),
            rigid_options=gs.options.RigidOptions(dt=0.005),
            pbd_options=gs.options.PBDOptions(dt=0.0025),
            show_viewer=False,
        )
        scene.add_entity(gs.morphs.Sphere(pos=(0.0, 0.0, 1.0)))
        scene.add_entity(gs.morphs.Box(size=(0.02, 0.02, 0.02), pos=(1.0, 0.0, 1.0)), gs.materials.PBD.Particle())
        scene.build()

    # A rate is settled for the solvers the entities made active, and only for those: what an interval would imply for
    # a solver nothing is simulated with is no reason to refuse the scene it sits in.
    scene_inactive = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.01,
        ),
        rigid_options=gs.options.RigidOptions(
            dt=0.003,
        ),
        show_viewer=False,
    )
    scene_inactive.build()
    assert_equal(scene_inactive.sim.substeps, 1)
    assert_allclose(scene_inactive.sim.substep_dt, 0.01, tol=gs.EPS)
    # A scene holding no active solver steps and reports no env in error
    scene_inactive.step()
    assert_equal(scene_inactive.get_error_envs_mask(), False)

    for interval in (0.003, 0.02):
        with pytest.raises(gs.GenesisException, match="does not divide the step dt"):
            scene = gs.Scene(
                sim_options=gs.options.SimOptions(dt=0.01),
                rigid_options=gs.options.RigidOptions(dt=interval),
                show_viewer=False,
            )
            scene.add_entity(gs.morphs.Sphere(pos=(0.0, 0.0, 1.0)))
            scene.build()

    with pytest.raises(gs.GenesisException, match="conflicting with the requested substeps"):
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=0.01, substeps=4),
            rigid_options=gs.options.RigidOptions(dt=0.002),
            show_viewer=False,
        )
        scene.add_entity(gs.morphs.Sphere(pos=(0.0, 0.0, 1.0)))
        scene.build()


@pytest.mark.required
@pytest.mark.parametrize(
    "boxes_size",
    [
        # A light body under a heavy scene aggregate, below the floor quoted on the solver tolerance.
        [1.0, 0.001],
        # A uniformly tiny scene, below the absolute floor the working precision resolves at all.
        pytest.param([0.0002], marks=pytest.mark.precision("32")),
    ],
)
def test_warn_solver_numerical_stability(boxes_size, caplog):
    scene = gs.Scene(show_viewer=False)
    for i, size in enumerate(boxes_size):
        scene.add_entity(
            gs.morphs.Box(
                size=(size, size, size),
                pos=(float(i), 0.0, 0.5 * size),
            ),
        )
    with caplog.at_level("WARNING"):
        scene.build()
    assert any("too small for the constraint solver" in record.message for record in caplog.records)


@pytest.mark.required
def test_data_kind_inheritance():
    ITEMS = Size("items")

    class _Leaf(Data):
        x: qd.Tensor = field(float)

    class _Mid(Data):
        leaf: _Leaf

    class _OwnKind(Data, kind=DataKind.SCRATCH):
        val: qd.Tensor = field(float)
        override_leaf: qd.Tensor = field(float, kind=DataKind.DERIVED)

    class _ConstLeaf(Data):
        eps: qd.Tensor = field(float, shape=())
        arr: qd.Tensor = field(float, shape=(ITEMS,))

    class _ConstRoot(Data, kind=DataKind.CONSTANT):
        sub: _ConstLeaf

    class _Root(Data, kind=DataKind.STATE, invalidated_by=(StateChange.GEOMETRY,)):
        inherited: _Mid = field(shape=(ITEMS, ENVS))
        own_kind: _OwnKind = field(shape=(ITEMS, ENVS))
        field_override: _OwnKind = field(shape=(ITEMS, ENVS), kind=DataKind.INFO, invalidated_by=(StateChange.MODEL,))
        direct: qd.Tensor = field(float, shape=(ENVS,), kind=DataKind.DERIVED)

    root = _Root(sizes={"items": 2, "envs": 3})
    items = {item.name: item for item in iter_data(SimpleNamespace(root=root), "root")}

    # Kind and shape propagate into nested Data structs whose own kind is None, while class-level invalidated_by stays
    # scoped to direct arrays of the struct.
    assert items["root.inherited.leaf.x"].kind == DataKind.STATE
    assert items["root.inherited.leaf.x"].invalidated_by is None
    assert items["root.inherited.leaf.x"].envs_axis == 1

    # A nested Data struct declaring its own kind overrides the enclosing default.
    assert items["root.own_kind.val"].kind == DataKind.SCRATCH
    assert items["root.own_kind.val"].invalidated_by is None
    assert items["root.own_kind.override_leaf"].kind == DataKind.DERIVED

    # Field-level kind/invalidated_by override a member's class defaults, while deeper leaf specs still take precedence.
    assert items["root.field_override.val"].kind == DataKind.INFO
    assert items["root.field_override.val"].invalidated_by == (StateChange.MODEL,)
    assert items["root.field_override.override_leaf"].kind == DataKind.DERIVED
    assert items["root.field_override.override_leaf"].invalidated_by == (StateChange.MODEL,)

    assert items["root.direct"].kind == DataKind.DERIVED
    assert items["root.direct"].invalidated_by == (StateChange.GEOMETRY,)
    assert items["root.direct"].envs_axis == 0

    # iter_state_arrays resolves kinds identically to iter_data (excluding INFO and CONSTANT).
    state_paths = {path for path, _ in iter_state_arrays(root)}
    assert state_paths == {
        ("inherited", "leaf", "x"),
        ("own_kind", "val"),
        ("own_kind", "override_leaf"),
        ("field_override", "override_leaf"),
        ("direct",),
    }

    # Nested Data with kind=None inside a CONSTANT root recognizes scalar constants and yields no state arrays.
    const_root = _ConstRoot(sizes={"items": 2}, values={"sub": {"eps": 1e-4}})
    const_items = {item.name: item for item in iter_data(SimpleNamespace(c=const_root), "c")}
    assert const_items["c.sub.eps"].kind == DataKind.CONSTANT
    assert const_items["c.sub.arr"].kind == DataKind.CONSTANT
    assert list(iter_state_arrays(const_root)) == []

    # Bare per-env array preserves explicit envs_axis; untyped nested Data raises when no kind is given anywhere.
    bare = torch.zeros(3, dtype=gs.tc_int, device=gs.device)
    (bare_item,) = list(iter_data(SimpleNamespace(bare=bare), "bare", DataKind.STATE, envs_axis=0))
    assert bare_item.envs_axis == 0

    untyped = _Leaf()
    with pytest.raises(gs.GenesisException, match="gives a kind"):
        list(iter_data(SimpleNamespace(u=untyped), "u"))
