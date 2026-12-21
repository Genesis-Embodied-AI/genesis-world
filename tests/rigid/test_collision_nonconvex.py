import math
import sys

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
import trimesh

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from genesis.utils import sdf
from genesis.utils.misc import tensor_to_array
from genesis.utils.sdf import SDFInfo

from ..utils.assertions import assert_allclose
from ..utils.assets import get_hf_dataset
from ..utils.collision import display_collision_pairs, get_genuine_interpenetration


# Force CPU because it would be too slow otherwise
@pytest.mark.required
@pytest.mark.parametrize("backend", [gs.cpu])
def test_collision(show_viewer):
    scene = gs.Scene(
        # vis_options=gs.options.VisOptions(
        #     debug=True,
        # ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    tank = scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/tank.obj",
            scale=5.0,
            euler=(100, -10, 0),
            fixed=True,
            convexify=False,
        ),
    )
    ball = scene.add_entity(
        gs.morphs.Sphere(
            radius=0.05,
            pos=(0.0, 0.0, 0.75),
        ),
        surface=gs.surfaces.Default(
            color=(0.5, 0.7, 0.9, 1.0),
        ),
        visualize_contact=True,
    )
    scene.build()

    # Force numpy seed because this test is very sensitive to the initial condition
    np.random.seed(0)
    ball.set_dofs_velocity(np.random.rand(ball.n_dofs) * 0.8)
    for i in range(500):
        scene.step()
        if i > 450:
            qvel = ball.get_dofs_velocity()
            assert_allclose(qvel, 0, atol=0.05)


# Force CPU because it would be too slow otherwise
@pytest.mark.parametrize("backend", [gs.cpu])
def test_nonwatertight_collision(show_viewer):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.002,
        ),
        rigid_options=gs.options.RigidOptions(
            max_collision_pairs=20,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, 15.0, 3.0),
            camera_lookat=(2.0, 0.0, -2.0),
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    asset_path = get_hf_dataset(pattern="spacecraft.obj")
    scene.add_entity(
        gs.morphs.Mesh(
            file=f"{asset_path}/spacecraft.obj",
            pos=(-0.4, 0.0, -4.0),
            euler=(90.0, 0.0, 0.0),
            scale=3.0,
            convexify=False,
            fixed=True,
        ),
    )
    obj = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
        ),
        surface=gs.surfaces.Default(
            color=(0.5, 0.7, 0.9, 1.0),
        ),
        visualize_contact=True,
    )
    scene.build(n_envs=64)

    obj.set_pos(
        torch.cartesian_prod(
            torch.linspace(-6.25, 9.05, 8),
            torch.linspace(-5.2, 5.5, 8),
            torch.tensor((0.39,)),
        )
    )
    for _ in range(750):
        scene.step()

    # The velocity is fairly large for boxes whose contact set is stable at keep changing (border of a cliff)
    assert_allclose(obj.get_dofs_velocity(), 0.0, tol=0.08)


@pytest.mark.parametrize("obj_shape", ["box", "sphere_mesh"])
@pytest.mark.parametrize("backend", [gs.cpu])
def test_inner_corner_multi_contact(obj_shape, show_viewer, tmp_path):
    INIT_GAP = 1e-4  # initial gap between the body and the L-mesh surfaces (no overlap)
    # An object wedged at the inner corner of a non-convex L-shaped mesh under gravity tilted into both surfaces.
    # The object must settle in the corner with at least one contact on each surface (floor and wall). A single
    # contact with a mixed floor+wall normal is what the perturbation-only path returned, and it lets the object
    # squirt out of the corner along the tilted normal instead of staying wedged.
    # Parametrised over a primitive BOX and a generic mesh (tessellated icosphere via MeshSet, so it is *not*
    # classified as a SPHERE primitive) to exercise both the primitive-geom and generic-mesh dispatch paths.
    floor = trimesh.creation.box(extents=(4.0, 4.0, 0.2))
    floor.apply_translation((0.0, 0.0, -0.1))
    wall = trimesh.creation.box(extents=(0.2, 4.0, 2.0))
    wall.apply_translation((1.0, 0.0, 1.0))
    mesh_path = tmp_path / "L.obj"
    trimesh.util.concatenate([floor, wall]).export(mesh_path)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.002,
            gravity=(5.0, 0.0, -9.81),
        ),
        rigid_options=gs.options.RigidOptions(
            max_collision_pairs=20,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            # Frame the L-corner (wall at x=0.9, floor at z=0) where the object settles.
            camera_pos=(0.6, -2.2, 0.55),
            camera_lookat=(0.85, 0.0, 0.15),
            camera_fov=35,
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    world = scene.add_entity(
        gs.morphs.Mesh(
            file=str(mesh_path),
            pos=(0.0, 0.0, 0.0),
            convexify=False,
            fixed=True,
        ),
        visualize_contact=True,
    )
    obj_surface = gs.surfaces.Default(color=(0.5, 0.7, 0.9, 1.0))
    if obj_shape == "box":
        obj = scene.add_entity(
            gs.morphs.Box(
                size=(0.2, 0.2, 0.2),
                pos=(0.8 - INIT_GAP, 0.0, 0.1 + INIT_GAP),
            ),
            surface=obj_surface,
        )
    else:
        sphere_radius = 0.1
        obj = scene.add_entity(
            morph=gs.morphs.MeshSet(
                files=(trimesh.creation.icosphere(radius=sphere_radius, subdivisions=3),),
                pos=(0.8 - INIT_GAP, 0.0, sphere_radius + INIT_GAP),
                decimate=False,
                convexify=False,
            ),
            surface=obj_surface,
        )
    scene.build()

    # Run 10 warm-up steps so the body resolves its initial fall/impact transient, then monitor the velocity at every
    # subsequent step: a wedged body must never spike (detect simulation blow-up). Final velocity must be near zero
    # (body must actually settle).
    for _ in range(10):
        scene.step()
    max_v_seen = 0.0
    for _ in range(200):
        scene.step()
        v = obj.get_dofs_velocity()
        max_v_seen = max(max_v_seen, float(v.abs().max()))
    assert max_v_seen < 0.05, f"velocity spike during settling: max |v| = {max_v_seen:.4f}"

    contacts = scene.rigid_solver.collider.get_contacts(as_tensor=True, to_torch=False, keep_batch_dim=True)
    normals = contacts["normal"]
    positions = contacts["position"]
    ga = contacts["geom_a"]
    n_contacts = ga.shape[1]
    obj_idx = obj.geoms[0].idx
    floor_contacts = []
    wall_contacts = []
    for k in range(n_contacts):
        sign = +1 if ga[0, k] == obj_idx else -1
        n = sign * normals[0, k]
        p = positions[0, k]
        if n[2] > 0.7:
            floor_contacts.append((p, n))
        elif n[0] < -0.7:
            wall_contacts.append((p, n))
    # Both shapes settle wedged in the L-corner with zero residual velocity. Equilibrium has the body centred at
    # (0.8, 0, 0.1): bottom touching the floor (z=0) and right touching the wall (x=0.9). Any drift means a spurious
    # tangential force from a non-axis-aligned contact normal.
    assert_allclose(obj.get_pos(), (0.8, 0.0, 0.1), tol=1e-3)
    assert_allclose(obj.get_dofs_velocity(), 0.0, tol=0.05)
    if obj_shape == "sphere_mesh":
        # The icosphere touches the floor at its bottom and the wall at its right; expect a single contact on each
        # surface with pure axis-aligned normal direction.
        assert n_contacts == 2, f"expected exactly 2 contacts (1 floor, 1 wall), got {n_contacts}"
        assert len(floor_contacts) == 1
        assert len(wall_contacts) == 1
        floor_pos, floor_normal = floor_contacts[0]
        wall_pos, wall_normal = wall_contacts[0]
        assert_allclose(floor_pos, (0.8, 0.0, 0.0), tol=5e-3)
        assert_allclose(floor_normal, (0.0, 0.0, 1.0), tol=1e-2)
        assert_allclose(wall_pos, (0.9, 0.0, 0.1), tol=5e-3)
        assert_allclose(wall_normal, (-1.0, 0.0, 0.0), tol=1e-2)
    # FIXME: The box test only checks that the body wedges at the L-corner equilibrium (position + zero velocity).
    # The detailed contact set is not asserted because the grid SDF emits an edge-regime contact at the bottom-right
    # corners with a non-axis-aligned normal; the resulting contact pattern works physically (the body wedges and stays
    # put) but does not match the clean 2-floor + 2-wall configuration the sphere case enforces.


@pytest.mark.required
@pytest.mark.parametrize("speculative", [False, True])
def test_box_corner_planar_mesh(show_viewer, speculative):
    DT = 0.0005
    HALF_SIZE = 0.01
    # The radial triangles of the base share a plane. No edge in the contact patch can
    # support a lateral force, even when the box corner straddles several triangles.
    basin = trimesh.creation.revolve(
        [[0.0, -0.003], [0.04, -0.003], [0.04, 0.05], [0.037, 0.05], [0.037, 0.0], [0.0, 0.0]],
        sections=96,
    )
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
        ),
        rigid_options=gs.options.RigidOptions(
            enable_speculative_box_mesh_contact=speculative,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.05, -0.06, 0.14),
            camera_lookat=(0.0, 0.0, 0.01),
        ),
        show_viewer=show_viewer,
    )
    floor = scene.add_entity(
        gs.morphs.MeshSet(
            decimate=False,
            convexify=False,
            fixed=True,
            files=(basin,),
        ),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=(2 * HALF_SIZE,) * 3,
        ),
    )
    scene.build()

    for x, y, depth, roll, pitch in (
        (0.0, 0.0, 0.00035, 30.0, -15.0),
        (0.005, 0.0, 0.00005, 30.0, -15.0),
        (0.005, 0.0, 0.00035, 30.0, -15.0),
        (0.010, 0.0015, 0.00021, -2.0, -1.0),
    ):
        quat = gu.xyz_to_quat(np.array([roll, pitch, 0.0]), degrees=True)
        extent = HALF_SIZE * np.abs(gu.quat_to_R(quat)[2]).sum()
        box.set_qpos((x, y, extent - depth, *quat))
        contacts = box.get_contacts(with_entity=floor, force_update=True)
        assert len(contacts["normal"]) > 0
        sign = torch.where(contacts["link_a"] == box.links[0].idx, 1, -1)
        assert_allclose(sign * contacts["normal"][:, 2], 1.0, atol=1e-6)
        assert_allclose(contacts["penetration"].max(), depth, atol=1e-7)

    # Resolve a crossing in the first step, including free fall from rest. A separated corner
    # moving away or too far to reach the plane must receive no impulse.
    for angle in ((0.0, 0.0, 0.0), (29.0, 17.0, 0.0)):
        quat = gu.xyz_to_quat(np.array(angle), degrees=True)
        extent = HALF_SIZE * np.abs(gu.quat_to_R(quat)[2]).sum()
        for gap, speed in ((13e-6, -0.08), (60e-6, -0.08), (13e-6, 0.08), (1e-6, 0.0)):
            scene.reset()
            box.set_qpos((0.0, 0.0, extent + gap, *quat))
            box.set_dofs_velocity((0.0, 0.0, speed, 0.0, 0.0, 0.0))
            scene.step()
            pose = tensor_to_array(box.get_qpos())
            clearance = pose[2] - HALF_SIZE * np.abs(gu.quat_to_R(pose[3:])[2]).sum()
            free_speed = speed - 9.81 * DT
            free_gap = gap + DT * free_speed
            force = box.get_links_net_contact_force()[0, 2]
            if speculative and free_gap < 0:
                assert abs(clearance) < 1e-7
                assert force > 0
                impulse = box.get_mass() * (box.get_dofs_velocity()[2] - free_speed)
                assert_allclose(force * DT, impulse, rtol=0.005, atol=1e-9)
            else:
                assert abs(clearance - free_gap) < 1e-7
                assert force == 0

    if speculative:
        # A first step just inside the plane switches to compliant contact and
        # lets gravity drive the corners farther into the floor on later steps.
        scene.reset()
        box.set_qpos((0.0, 0.0, HALF_SIZE + 13e-6, 1.0, 0.0, 0.0, 0.0))
        box.set_dofs_velocity((0.0, 0.0, -0.12, 0.0, 0.0, 0.0))
        for _ in range(6):
            scene.step()
            pose = tensor_to_array(box.get_qpos())
            clearance = pose[2] - HALF_SIZE * np.abs(gu.quat_to_R(pose[3:])[2]).sum()
            assert abs(clearance) < 1e-7

        # The near edge strikes first. Its impulse can rotate the opposite
        # edge into the plane even though its free trajectory would clear it.
        scene.reset()
        quat = gu.xyz_to_quat(np.array([0.5, 0.0, 0.0]), degrees=True)
        extent = HALF_SIZE * np.abs(gu.quat_to_R(quat)[2]).sum()
        box.set_qpos((0.0, 0.0, extent + 130e-6, *quat))
        box.set_dofs_velocity((0.0, 0.0, -0.572, 0.0, 0.0, 0.0))
        scene.step()
        pose = tensor_to_array(box.get_qpos())
        clearance = pose[2] - HALF_SIZE * np.abs(gu.quat_to_R(pose[3:])[2]).sum()
        assert 0.0 <= clearance < 1e-6

        # A loaded face must resist sliding without converting slip into lift.
        # The first step crosses the gap and only exerts a normal impulse.
        scene.reset()
        box.set_qpos((0.0, 0.0, HALF_SIZE + 13e-6, 1.0, 0.0, 0.0, 0.0))
        box.set_dofs_velocity((0.4, 0.0, -0.12, 0.0, 0.0, 0.0))
        scene.step()
        assert_allclose(box.get_dofs_velocity()[0], 0.4, atol=1e-6)
        for _ in range(16):
            scene.step()
            assert abs(box.get_pos()[2].item() - HALF_SIZE) < 1e-6
        assert 0.3 < box.get_dofs_velocity()[0].item() < 0.36


def test_smooth_primitive_rest_depth(show_viewer):
    FLOOR_Z = 0.5
    N_STEPS = 50

    # A bump far from the geoms makes the floor non-convex. Each smooth primitive rests on it turned so that no vertex
    # of its tessellation lies at its lowest point, the cylinder rolled about its axis, and a copy rests on the plane
    # under the floor, close enough to the origin that single precision resolves their heights alike.
    floor = trimesh.creation.box(extents=(4.0, 4.0, 0.2))
    floor.apply_translation((0.0, 0.0, FLOOR_Z - 0.1))
    bump = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    bump.apply_translation((1.5, 1.5, FLOOR_Z + 0.05))
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -2.0, 1.2),
            camera_lookat=(0.0, 0.0, 0.3),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    scene.add_entity(
        gs.morphs.MeshSet(
            files=(trimesh.util.concatenate([floor, bump]),),
            decimate=False,
            convexify=False,
            fixed=True,
        ),
    )
    entities = []
    for z in (FLOOR_Z, 0.0):
        sphere = scene.add_entity(
            gs.morphs.Sphere(
                radius=0.1,
                pos=(0.0, 0.0, z + 0.1),
                euler=(17.0, 23.0, 31.0),
            ),
        )
        capsule = scene.add_entity(
            gs.morphs.Capsule(
                pos=(-0.8, 0.0, z + 0.03),
                euler=(90.0, 77.0, 107.0),
                height=0.2,
                radius=0.03,
            ),
        )
        cylinder = scene.add_entity(
            gs.morphs.Cylinder(
                radius=0.05,
                height=0.2,
                pos=(0.8, 0.0, z + 0.05),
                euler=(90.0, 11.0, 17.0),
            ),
        )
        entities.append((sphere, capsule, cylinder))
    scene.build(n_envs=2)

    for _ in range(N_STEPS):
        scene.step()

    # Each geom sinks into the floor as deep as into the plane, where its contact is exact
    for entity_mesh, entity_plane in zip(*entities):
        assert_allclose(entity_mesh.get_pos()[..., 2] - FLOOR_Z, entity_plane.get_pos()[..., 2], atol=2e-7)


def test_tunneling(show_viewer):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.002,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.2, 0.2, 1.0),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/tank.obj",
            euler=(95, 0, 0),
            scale=5.0,
            fixed=True,
            convexify=False,
        ),
    )
    rod = scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/stirrer.obj",
            pos=(0.0, 0.0, 0.2),
            convexify=False,
        ),
        visualize_contact=True,
    )
    scene.build()

    # It collides with the tank bottom at step 200
    for step in range(250):
        scene.step()
    assert rod.get_pos()[..., 2] > -0.05
    assert_allclose(rod.get_dofs_velocity(dofs_idx_local=slice(None, 3)), 0, atol=0.08)


def test_overlap(show_viewer, tol):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.001,
            gravity=(0, 0, 0),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, 0.3, 0.15),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    a = scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/stirrer.obj",
            pos=(-0.051, 0.0, 0.0),
            convexify=False,
        ),
    )
    b = scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/stirrer.obj",
            pos=(+0.05, 0.0, 0.0),
            euler=(0, 0, 90),
            convexify=False,
        ),
        visualize_contact=True,
    )
    # Two compact solid meshes barely touching along their local OBB diagonal, away from the stirrers. The
    # closing-direction penetration floor must read the true submillimetric overlap along the axis; an OBB-projection
    # bound overestimates it by up to sqrt(3) off-axis and catapults the pair apart.
    asset_path = get_hf_dataset(pattern="apple_15/*")
    apples = []
    for i_apple in range(2):
        apples.append(
            scene.add_entity(
                gs.morphs.MJCF(
                    file=f"{asset_path}/apple_15/model.xml",
                    pos=(0.0, 0.5 + 0.2 * i_apple, 0.0),
                    convexify=False,
                ),
            )
        )
    scene.build()
    a.set_dofs_velocity(+1.0, dofs_idx_local=0)
    b.set_dofs_velocity(-1.0, dofs_idx_local=0)

    geom = apples[0].geoms[0]
    apples_overlap = 1e-3
    u_local = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    proj = (geom.init_verts - geom.init_verts.mean(axis=0)) @ u_local
    u_world = gu.quat_to_R(tensor_to_array(geom.get_quat())) @ u_local
    apples_offset = (proj.max() - proj.min() - apples_overlap) * u_world
    apples_pos_ref = [tensor_to_array(apple.get_pos()) for apple in apples]
    apples_pos_ref[1] = apples_pos_ref[0] + apples_offset
    apples[1].set_pos(apples_pos_ref[1])

    total_energy_history = []
    for _ in range(200):
        total_energy = tensor_to_array(a.get_total_energy() + b.get_total_energy())
        total_energy_history.append(total_energy)
        scene.step()

    # FIXME: The total energy should be not strictly decreasing but is not... relaxing the condition
    # assert (np.diff(total_energy_history, axis=0) < 0.0)
    assert total_energy_history[0] > 3.0 * total_energy_history[-1]

    # Constraint stabilization alone resolves the overlap, so it cannot separate the apples faster than
    # overlap / timeconst; a spurious deep contact catapults them an order of magnitude above that ceiling.
    # Contact impulses being internal to the pair, its total COM linear momentum must stay zero (curved-surface
    # contacts induce spin, so authored link-origin velocities differ by omega x offset).
    v_sep_max = apples_overlap / float(geom.desc.sol_params[0])
    assert torch.linalg.norm(apples[1].get_vel() - apples[0].get_vel()) < v_sep_max
    assert_allclose(apples[0].get_vel(relative=False) + apples[1].get_vel(relative=False), 0, tol=tol)
    # The apples must separate by at least the overlap, but no more than the stabilization drift accumulates
    # over the simulated horizon.
    apples_dist = torch.linalg.norm(apples[1].get_pos() - apples[0].get_pos())
    assert 0.5 * apples_overlap < apples_dist - np.linalg.norm(apples_offset) < v_sep_max * 200 * 0.001


@pytest.mark.parametrize("backend", [gs.cpu])
@pytest.mark.xfail(reason="Recovery is too slow: the separating push is creep-rate-bound by the thin-shell pen cap.")
def test_shell_crossing_recovery(show_viewer):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.004,
            gravity=(0, 0, 0),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.17, 0.21, 0.6),
            camera_lookat=(0.04, -0.02, 0.5),
        ),
        show_viewer=show_viewer,
    )
    asset_path = get_hf_dataset(pattern="cup_2/*")
    cups = []
    for i_cup in range(2):
        cups.append(
            scene.add_entity(
                gs.morphs.MJCF(
                    file=f"{asset_path}/cup_2/model.xml",
                    pos=(0.0, 0.0, 0.5 * i_cup),
                    convexify=False,
                ),
                # visualize_contact=True,
            )
        )
    scene.build()

    # Spawn the pair deeply crossed: cup B perpendicular to cup A with its mouth rim 45mm past A's side wall, the
    # thin-shell equivalent of an overlapping spawn. The solver must recover by pushing the shells apart until they
    # separate; the failure mode is a wedged equilibrium where contacts on both sides of the crossing curve cancel
    # and hold the crossed pose forever.
    geom = cups[0].geoms[0]
    verts = torch.as_tensor(geom.init_verts, dtype=gs.tc_float)
    ext = verts.max(dim=0).values - verts.min(dim=0).values
    mesh_center = 0.5 * (verts.max(dim=0).values + verts.min(dim=0).values)
    i_axis = int(torch.argmax(ext))
    quat_a = geom.get_quat()
    rot_a = gu.quat_to_R(quat_a)
    radial_dir = rot_a[:, (i_axis + 1) % 3]
    euler_rot = torch.zeros(3, dtype=gs.tc_float)
    euler_rot[(i_axis + 2) % 3] = 0.5 * math.pi
    quat_b = gu.transform_quat_by_quat(gu.xyz_to_quat(euler_rot), quat_a)
    mesh_center_a = torch.tensor([0.0, 0.0, 0.5], dtype=gs.tc_float) + gu.transform_by_quat(mesh_center, quat_a)
    mesh_center_b = mesh_center_a + radial_dir * (0.5 * (ext[(i_axis + 1) % 3] + ext[i_axis]) - 0.045)
    for cup, quat_target, mesh_center_target in ((cups[0], quat_a, mesh_center_a), (cups[1], quat_b, mesh_center_b)):
        cup_geom = cup.geoms[0]
        corr_quat = gu.transform_quat_by_quat(gu.inv_quat(cup_geom.get_quat()), quat_target)
        cup.set_quat(gu.transform_quat_by_quat(cup.get_quat(), corr_quat))
        cup.set_pos(
            cup.get_pos() + mesh_center_target - cup_geom.get_pos() - gu.transform_by_quat(mesh_center, quat_target)
        )

    centers_dist_init = torch.linalg.norm(cups[1].get_pos() - cups[0].get_pos())
    for _ in range(200):
        scene.step()

    # Separation requires the centers to move apart by at least the spawn crossing depth; a wedged pair stays put
    # (residual velocities below 1e-2 m/s and unchanged distance)
    centers_dist = torch.linalg.norm(cups[1].get_pos() - cups[0].get_pos())
    assert centers_dist - centers_dist_init > 0.02


@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
@pytest.mark.parametrize("direction, sdf_cell_size", [("down", None), ("up", None), ("down", 5e-4)])
def test_concentric_contact(direction, sdf_cell_size, show_viewer):
    PITCH = 3.0e-3  # matches genesis/assets/meshes/bolt_nut/generate_bolt_nut.py
    PITCH_RATE = PITCH / (2.0 * np.pi)  # axial advance per radian of rotation
    # Head top is at z = 11 mm, so the 18 mm nut seats with its center at z ~ 20 mm. Driving down, release just above
    # that so the nut coasts onto the head rather than being driven into it. Driving up, release once the nut reaches
    # the last thread at z = 50 mm (or tips off the 43 mm shaft) so it spins off and settles flat on the ground.
    SEAT_RELEASE_Z = 0.0202
    TIP_RELEASE_Z = 0.050
    NUT_HEIGHT = 0.018
    SHAFT_TIP_Z = 0.043

    is_fine_sdf = sdf_cell_size is not None
    dt = 5e-3 if is_fine_sdf else 1e-2
    timeconst = 1.1e-2 if is_fine_sdf else 2.2e-2
    # Torque-limited velocity wrench (set_dofs_kv + set_dofs_force_range + control_dofs_velocity): delivers steady
    # wrench torque while engaged on the thread and naturally caps free-spin speed as the nut clears the last thread.
    torque_cap = 0.05 if is_fine_sdf else (1.2 if direction == "down" else 1.4)
    wrench_kv = 0.01 if is_fine_sdf else 0.1
    target_wz = -25.0 if direction == "down" else 35.0
    # Measured worst-case coaxial, tilt, pitch-coupling, and settle-height jitter across CPU/GPU:
    # default SDF (dt = 10 ms): xy <= 2.9e-4 m, rpy <= 2.0e-2 rad, coupling <= 1.1e-2 m/s, z_span <= 3.0e-5 m.
    # fine SDF (0.5 mm, resolving the 0.30 mm radial / 0.60 mm axial thread clearance): xy <= 8.6e-4 m,
    # rpy <= 6.5e-2 rad, z_span <= 1.4e-4 m (single-step dip along the sharp hex-head rim).
    xy_atol = 2e-3 if is_fine_sdf else 5e-4
    rpy_atol = 2e-1 if is_fine_sdf else 5e-2
    coupling_atol = 5e-1 if is_fine_sdf else 2e-2
    z_atol = 5e-4 if is_fine_sdf else 1e-4

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=dt,
        ),
        rigid_options=gs.options.RigidOptions(
            constraint_timeconst=timeconst,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -0.2, 0.1),
            camera_lookat=(0.0, 0.0, 0.03),
            camera_fov=35,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    # Realistic steel density so the nut carries a real fastener's mass and inertia.
    steel = (
        gs.materials.Rigid(
            rho=7850.0,
            friction=0.15,
            sdf_cell_size=sdf_cell_size,
            sdf_max_res=256,
        )
        if is_fine_sdf
        else gs.materials.Rigid(
            rho=7850.0,
        )
    )
    scene.add_entity(
        gs.morphs.Mesh(
            # Head bottom rests on the plane (z = 0), head top at z = 11 mm, shaft tip at z = 43 mm.
            file="meshes/bolt_nut/bolt.stl",
            pos=(0.0, 0.0, 0.011),
            decimate=False,
            convexify=False,
            fixed=True,
        ),
        material=steel,
    )
    nut = scene.add_entity(
        gs.morphs.Mesh(
            # Pre-engaged near the top of the shaft (base ~24 mm) so it has the whole thread to travel.
            file="meshes/bolt_nut/nut.stl",
            pos=(0.0, 0.0, 0.024),
            decimate=False,
            convexify=False,
        ),
        material=steel,
        visualize_contact=True,
    )
    scene.build()
    nut.set_dofs_kv(wrench_kv, dofs_idx_local=(5,))
    nut.set_dofs_force_range(-torque_cap, torque_cap, dofs_idx_local=(5,))

    # A fine SDF resolves the 0.3 mm physical thread clearance, so let gravity seat the nut onto the flank first.
    if is_fine_sdf:
        for _ in range(int(round(0.05 / dt))):
            scene.step()

    # Drive a torque-limited velocity wrench about z until the nut reaches its release height, then let go: negative
    # spin screws it down onto the head, positive spin unscrews it up and off the shaft tip. Horizons cover ~6 thread
    # revolutions plus post-release settle (80 steps seated on head, 220 steps falling off tip and settling on plane).
    z0 = nut.get_pos(relative=False)[..., 2]
    prev_yaw = gu.quat_to_xyz(nut.get_quat(relative=False))[..., 2]
    total_turn = 0.0
    released_step = None
    past_tip = False
    z_engaged = z0
    turn_engaged = total_turn
    z_history = []
    horizon = 400 if is_fine_sdf else (380 if direction == "down" else 580)
    spinup_steps = int(round(0.1 / dt))
    for step in range(horizon):
        pos_cur = nut.get_pos(relative=False)
        z = pos_cur[..., 2]
        if released_step is None:
            reached = (
                (z < SEAT_RELEASE_Z).all()
                if direction == "down"
                else ((z > TIP_RELEASE_Z) | (past_tip & (z < SHAFT_TIP_Z - 1e-3))).all()
            )
            if reached:
                released_step = step
        driving = released_step is None
        if driving:
            nut.control_dofs_velocity(target_wz, dofs_idx_local=(5,))
        else:
            nut.control_dofs_force(0.0, dofs_idx_local=(5,))
        scene.step()

        pos = nut.get_pos(relative=False)
        rpy = gu.quat_to_xyz(nut.get_quat(relative=False))
        vel = nut.get_dofs_velocity()
        z_history.append(pos[..., 2])
        yaw = rpy[..., 2]
        total_turn = total_turn + ((yaw - prev_yaw + np.pi) % (2.0 * np.pi) - np.pi)
        prev_yaw = yaw
        if (pos[..., 2] >= SHAFT_TIP_Z).all():
            past_tip = True
        # Advance-per-revolution is only meaningful while enough of the nut is still threaded. Past ~2/3 unscrewed
        # (less than half of the 18 mm nut gripping below the 43 mm shaft tip) remaining threads slip, so pitch is
        # accumulated only while engaged > 0.5.
        engaged = torch.clamp((SHAFT_TIP_Z - (pos[..., 2] - NUT_HEIGHT / 2.0)) / NUT_HEIGHT, max=1.0)
        if driving and (engaged > 0.5).all() and not past_tip:
            z_engaged = pos[..., 2]
            turn_engaged = total_turn
        # While steadily screwing through the middle of the thread, the nut stays coaxial and upright and its axial
        # speed stays locked to its rotation by the pitch (vz = wz * pitch / 2pi).
        if (
            driving
            and not past_tip
            and step > spinup_steps
            and (0.025 < pos[..., 2]).all()
            and (pos[..., 2] < SHAFT_TIP_Z).all()
        ):
            assert (torch.linalg.norm(pos[..., :2], dim=-1) < xy_atol).all()
            assert_allclose(rpy[..., :2], 0.0, atol=rpy_atol)
            assert_allclose(vel[..., 2], vel[..., 5] * PITCH_RATE, atol=coupling_atol)

        if released_step is not None and step >= released_step + (80 if direction == "down" else 220):
            break

    # The nut travelled the thread and reached its release height.
    assert released_step is not None
    # Over the well-engaged phase the axial advance per revolution tracks the thread pitch.
    travel = torch.abs(z_engaged - z0)
    revolutions = torch.abs(turn_engaged) / (2.0 * np.pi)
    assert_allclose(travel / revolutions, PITCH, rtol=0.1)

    if direction == "down":
        # Comes to a clean rest seated on the head with no bounce or drift: over the final settle window the nut height
        # holds within a tight band.
        z_window = torch.stack(z_history[-50:], dim=0)
        assert ((z_window.amax(dim=0) - z_window.amin(dim=0)) < z_atol).all()
        z_final = nut.get_pos(relative=False)[..., 2]
        assert ((0.019 < z_final) & (z_final < 0.021)).all()
    else:
        # Spun off the tip, fell, and came to rest flat on the ground.
        aabb = nut.get_AABB()
        assert (aabb[..., 0, 2] < 1.0e-3).all()
        vel = nut.get_dofs_velocity()
        assert_allclose(vel[..., :3], 0.0, atol=1e-3)
        assert_allclose(vel[..., 3:], 0.0, atol=0.08)


@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_edge_edge_contact(show_viewer):
    BAR_Z = 0.12
    BAR_HALF_Z = 0.02
    FRAME_HALF_Z = 0.02
    TUBE_Z = 0.08
    TUBE_HEIGHT = 0.16
    PLANK_HALF_Z = 0.015
    TUBE_X = 1.5
    RIDGE_X = -1.5
    RIDGE_Z = 0.14
    BOX_HALF = 0.05
    N_STEPS = 100

    # Pair 1: a watertight hollow square frame dropped onto a fixed H-shaped crossbar where every vertex of each body
    # lies outside the other, so only interior edge-edge contacts support the frame. Env 1 offsets the COM by 8 mm
    # inside the 20 mm bar half-width, which tips off unless the full 2D 4-corner support polygon is captured.
    outer = trimesh.creation.box(extents=(0.50, 0.50, 2.0 * FRAME_HALF_Z))
    inner = trimesh.creation.box(extents=(0.42, 0.42, 0.10))
    frame_mesh = trimesh.boolean.difference([outer, inner])

    bar_mid = trimesh.creation.box(extents=(0.70, 0.04, 2.0 * BAR_HALF_Z))
    bar_left = trimesh.creation.box(extents=(0.04, 0.30, 2.0 * BAR_HALF_Z)).apply_translation((-0.33, 0.0, 0.0))
    bar_right = trimesh.creation.box(extents=(0.04, 0.30, 2.0 * BAR_HALF_Z)).apply_translation((0.33, 0.0, 0.0))
    hbar_mesh = trimesh.boolean.union([bar_mid, bar_left, bar_right])

    # Pair 2: a flat rectangular plank dropped across a fixed 16-corner hollow polygonal tube whose rim chords meet
    # the plank's bottom face between its vertices.
    tube_outer = trimesh.creation.cylinder(radius=0.14, height=TUBE_HEIGHT, sections=16)
    tube_inner = trimesh.creation.cylinder(radius=0.11, height=TUBE_HEIGHT + 0.04, sections=16)
    tube_mesh = trimesh.boolean.difference([tube_outer, tube_inner])

    # Pair 3: a box dropped onto the long top strip of a curved-classified non-convex capsule whose ridge vertices lie
    # far outside the box, so edge-edge tracing must capture both ridge-box endpoints regardless of mesh classification.
    barrel = trimesh.creation.capsule(height=1.40, radius=0.14, count=(8, 24))
    barrel.apply_transform(trimesh.transformations.rotation_matrix(0.5 * math.pi, (1.0, 0.0, 0.0)))
    barrel.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 24.0, (0.0, 1.0, 0.0)))
    notch = trimesh.creation.box(extents=(0.12, 0.30, 0.10)).apply_translation((0.0, 0.0, -0.11))
    ridge_mesh = trimesh.boolean.difference([barrel, notch])
    ridge_top_z = RIDGE_Z + float(ridge_mesh.vertices[:, 2].max())

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-2,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -3.2, 1.0),
            camera_lookat=(0.0, 0.0, 0.14),
            camera_fov=38,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    scene.add_entity(
        gs.morphs.MeshSet(
            files=(hbar_mesh,),
            pos=(0.0, 0.0, BAR_Z),
            decimate=False,
            convexify=False,
            fixed=True,
        ),
    )
    frame = scene.add_entity(
        gs.morphs.MeshSet(
            files=(frame_mesh,),
            pos=(0.0, 0.0, BAR_Z + 0.10),
            decimate=False,
            convexify=False,
        ),
        visualize_contact=True,
    )
    scene.add_entity(
        gs.morphs.MeshSet(
            files=(tube_mesh,),
            pos=(TUBE_X, 0.0, TUBE_Z),
            decimate=False,
            convexify=False,
            fixed=True,
        ),
    )
    plank = scene.add_entity(
        gs.morphs.Box(
            size=(0.45, 0.06, 2.0 * PLANK_HALF_Z),
            pos=(TUBE_X, 0.0, TUBE_Z + 0.5 * TUBE_HEIGHT + PLANK_HALF_Z + 0.06),
        ),
        visualize_contact=True,
    )
    scene.add_entity(
        gs.morphs.MeshSet(
            files=(ridge_mesh,),
            pos=(RIDGE_X, 0.0, RIDGE_Z),
            decimate=False,
            convexify=False,
            fixed=True,
        ),
    )
    ridge_box = scene.add_entity(
        gs.morphs.Box(
            size=(2.0 * BOX_HALF, 2.0 * BOX_HALF, 2.0 * BOX_HALF),
            pos=(RIDGE_X, 0.0, ridge_top_z + BOX_HALF + 0.02),
        ),
        visualize_contact=True,
    )
    scene.build(n_envs=2)
    frame.set_pos((0.0, 0.008, BAR_Z + 0.10), envs_idx=1)
    ridge_box.set_pos((RIDGE_X + 0.005, 0.0, ridge_top_z + BOX_HALF + 0.02), envs_idx=1)
    ridge_box.set_quat(gu.xyz_to_quat(torch.tensor((0.05, 0.0, 0.0), dtype=gs.tc_float)), envs_idx=1)

    tube_top_z = TUBE_Z + 0.5 * TUBE_HEIGHT
    for _ in range(N_STEPS):
        scene.step()
        # No body may tunnel below its supporting surface at any step
        assert (frame.get_AABB()[..., 0, 2] > BAR_Z).all()
        assert (plank.get_AABB()[..., 0, 2] > tube_top_z - 5e-3).all()
        assert (ridge_box.get_AABB()[..., 0, 2] > ridge_top_z - 5e-3).all()

    # Measured settle residuals across CPU/GPU: z <= 7.4e-4, rpy <= 2.4e-3, vel <= 1.1e-5.
    assert_allclose(frame.get_AABB()[..., 0, 2], BAR_Z + BAR_HALF_Z, atol=2e-3)
    assert_allclose(gu.quat_to_xyz(frame.get_quat()), 0.0, atol=1e-2)
    assert_allclose(frame.get_dofs_velocity(), 0.0, atol=5e-5)

    assert_allclose(plank.get_AABB()[..., 0, 2], tube_top_z, atol=2e-3)
    assert_allclose(gu.quat_to_xyz(plank.get_quat()), 0.0, atol=1e-2)
    assert_allclose(plank.get_dofs_velocity(), 0.0, atol=5e-5)

    assert_allclose(ridge_box.get_AABB()[..., 0, 2], ridge_top_z, atol=2e-3)
    assert_allclose(gu.quat_to_xyz(ridge_box.get_quat()), 0.0, atol=1e-2)
    assert_allclose(ridge_box.get_dofs_velocity(), 0.0, atol=5e-5)


@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_sdf_analytic_far_field_and_single_contact(show_viewer, tol):
    @qd.kernel
    def _kernel_eval_sdf_points(
        i_g: int,
        points: qd.types.ndarray(dtype=qd.types.vector(3), ndim=1),
        out_sd: qd.types.ndarray(ndim=1),
        out_nrm: qd.types.ndarray(dtype=qd.types.vector(3), ndim=1),
        dyn_state: DynState,
        dyn_info: DynInfo,
        rigid_info: RigidInfo,
        sdf_info: SDFInfo,
    ):
        for i_p in range(points.shape[0]):
            pos_w = points[i_p]
            out_sd[i_p] = sdf.func_world(i_g, 0, pos_w, dyn_state.geoms, dyn_info.geoms, sdf_info)
            out_nrm[i_p] = sdf.func_normal_world(i_g, 0, pos_w, dyn_state.geoms, dyn_info.geoms, rigid_info, sdf_info)

    outer = trimesh.creation.box(extents=(0.24, 0.24, 0.06))
    inner = trimesh.creation.box(extents=(0.16, 0.16, 0.10))
    frame_mesh = trimesh.boolean.difference([outer, inner])

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-2,
        ),
        rigid_options=gs.options.RigidOptions(
            enable_multi_contact=False,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -1.6, 0.8),
            camera_lookat=(0.0, 0.0, 0.15),
            camera_fov=40,
        ),
        show_viewer=show_viewer,
    )
    plane = scene.add_entity(gs.morphs.Plane())
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.20, 0.30, 0.40),
            pos=(1.0, 0.0, 0.5),
            fixed=True,
        ),
    )
    capsule = scene.add_entity(
        gs.morphs.Capsule(
            radius=0.10,
            height=0.30,
            pos=(2.0, 0.0, 0.5),
            fixed=True,
        ),
    )
    cylinder = scene.add_entity(
        gs.morphs.Cylinder(
            radius=0.12,
            height=0.30,
            pos=(3.0, 0.0, 0.5),
            fixed=True,
        ),
    )
    sphere = scene.add_entity(
        gs.morphs.Sphere(
            radius=0.15,
            pos=(4.0, 0.0, 0.5),
            fixed=True,
        ),
    )
    # Non-convex frame dropped onto the ground plane under enable_multi_contact=False, and queried in narrow band,
    # coarse far-field (> 4 cells inside grid), and out-of-grid proxy regions.
    frame = scene.add_entity(
        gs.morphs.MeshSet(
            files=(frame_mesh,),
            pos=(0.0, 0.0, 0.10),
            decimate=False,
            convexify=False,
        ),
        material=gs.materials.Rigid(
            sdf_cell_size=0.005,
        ),
    )
    scene.build(n_envs=2)

    solver = scene.rigid_solver
    cases = (
        (
            plane,
            [[0.0, 0.0, 0.25], [0.0, 0.0, -0.05]],
            [0.25, -0.05],
            [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        ),
        (
            box,
            [[1.15, 0.0, 0.5], [1.05, 0.0, 0.5], [1.20, 0.25, 0.5]],
            [0.05, -0.05, math.hypot(0.10, 0.10)],
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [math.sqrt(0.5), math.sqrt(0.5), 0.0]],
        ),
        (
            capsule,
            [[2.15, 0.0, 0.5], [2.05, 0.0, 0.5], [2.0, 0.0, 0.80]],
            [0.05, -0.05, 0.05],
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        ),
        (
            cylinder,
            [[3.17, 0.0, 0.5], [3.08, 0.0, 0.5], [3.0, 0.0, 0.70]],
            [0.05, -0.04, 0.05],
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        ),
        (
            sphere,
            [[4.20, 0.0, 0.5], [4.10, 0.0, 0.5]],
            [0.05, -0.05],
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        ),
    )
    for entity, pts, sd_ref, nrm_ref in cases:
        pts_arr = np.array(pts, dtype=gs.np_float)
        sd_out = np.zeros((len(pts_arr),), dtype=gs.np_float)
        nrm_out = np.zeros((len(pts_arr), 3), dtype=gs.np_float)
        _kernel_eval_sdf_points(
            entity.geoms[0].idx,
            pts_arr,
            sd_out,
            nrm_out,
            solver.dyn_state,
            solver.dyn_info,
            solver.rigid_info,
            solver.collider.sdf.sdf_info,
        )
        assert_allclose(sd_out, sd_ref, tol=tol)
        assert_allclose(nrm_out, nrm_ref, tol=tol)

    # Non-convex mesh SDF across narrow band (0.01 m above top face), coarse far-field (inside the central cavity
    # 0.04 m from the +X inner wall, beyond the 4 * 0.005 m narrow band but inside the grid), and out-of-grid proxy.
    pts_mesh = np.array([[0.10, 0.0, 0.14], [0.04, 0.0, 0.10], [0.0, 0.0, 0.60]], dtype=gs.np_float)
    sd_m = np.zeros((3,), dtype=gs.np_float)
    nrm_m = np.zeros((3, 3), dtype=gs.np_float)
    _kernel_eval_sdf_points(
        frame.geoms[0].idx,
        pts_mesh,
        sd_m,
        nrm_m,
        solver.dyn_state,
        solver.dyn_info,
        solver.rigid_info,
        solver.collider.sdf.sdf_info,
    )
    assert_allclose(sd_m[0], 0.01, atol=2e-3)
    assert_allclose(sd_m[1], 0.04, atol=5e-3)
    assert sd_m[2] > sd_m[1]
    assert nrm_m[0, 2] > 0.95
    assert nrm_m[1, 0] < -0.90
    assert nrm_m[2, 2] > 0.95

    # Single-contact mode (enable_multi_contact=False) must still emit 1 contact per env and stop the frame on the plane
    for _ in range(80):
        scene.step()
    assert_allclose(frame.get_AABB()[..., 0, 2], 0.0, atol=2e-2)
    assert_allclose(frame.get_dofs_velocity()[..., :3], 0.0, atol=1e-1)
    assert_allclose(solver.collider.collider_state.n_contacts, 1, atol=0)


@pytest.mark.debug(False)  # Disable debug for speedup
@pytest.mark.parametrize("backend", [gs.cpu])
@pytest.mark.parametrize(
    "timestep, decimate",
    [
        pytest.param(0.01, True, marks=pytest.mark.required),
        (0.001, False),
    ],
)
def test_concave_slanted_wall(timestep, decimate, show_viewer):
    BOWL_THICKNESS = 0.013
    NUM_BOWLS = 32

    timeconst = max(0.005, 2 * timestep)
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=timestep,
        ),
        rigid_options=gs.options.RigidOptions(
            # The pyramidal cone cannot hold the pile: its regularized friction creeps tangentially under the
            # sustained shear of the nested stack, and the tower topples within a few thousand steps.
            friction_cone=gs.friction_cone.elliptic,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(-0.6, 0.6, 0.5),
            camera_lookat=(-0.25, 0.0, 0.3),
        ),
        renderer=gs.renderers.Rasterizer(),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    asset_path = get_hf_dataset(pattern="glb/orange_plastic_bowl.glb")
    for i in range(NUM_BOWLS):
        # Independent yaws: the collision mesh seats on a few vertices, so under one shared orientation every nested
        # pair tilts by the same small angle in the same direction and the pile arcs by the sum of those tilts.
        # Independent orientations let the tilts average out, as in a real pile of bowls.
        scene.add_entity(
            gs.morphs.Mesh(
                file=f"{asset_path}/glb/orange_plastic_bowl.glb",
                pos=(0, 0, 0.0 + i * (BOWL_THICKNESS - 0.15 * timeconst)),
                euler=(90, 0, np.random.uniform(0.0, 360.0)),
                convexify=False,
                decimate=decimate,
                file_meshes_are_zup=True,
            ),
            # visualize_contact=(i in (0, NUM_BOWLS - 1)),
        )
    scene.build()

    # Make sure that the pile stays upright, with bowls stay tightly packed together during the entire motion
    bowls_link_idx = [entity.base_link_idx for entity in scene.entities[-NUM_BOWLS:]]
    # The spawn drop sways the stack laterally before it settles; assert once the transient has decayed.
    for _ in range(700):
        scene.step()
    for _ in range(1000):
        scene.step()
        bowls_pos = tensor_to_array(scene.rigid_solver.get_links_pos(bowls_link_idx, relative=True))
        bowls_dist_abs = np.linalg.norm(bowls_pos[:, :2] - bowls_pos[0, :2], axis=-1)
        assert (bowls_dist_abs < 0.025).all()
        bowls_dist_rel = np.linalg.norm(np.diff(bowls_pos, axis=0), axis=-1)
        assert ((BOWL_THICKNESS - 0.5 * timeconst) < bowls_dist_rel).all()
        assert (bowls_dist_rel < BOWL_THICKNESS + 1e-3).all()


@pytest.mark.parametrize(
    "gjk_collision, convexify",
    [
        pytest.param(True, True, marks=pytest.mark.required),
        (True, False),
        pytest.param(False, True, marks=pytest.mark.required),
        pytest.param(False, False, marks=pytest.mark.required),
    ],
)
def test_mesh_repair(convexify, show_viewer, gjk_collision):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.004,
        ),
        rigid_options=gs.options.RigidOptions(
            use_gjk_collision=gjk_collision,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.3, 0.4, 0.01),
            camera_lookat=(0.3, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    asset_path = get_hf_dataset(pattern="work_table.glb")
    scene.add_entity(
        gs.morphs.Mesh(
            file=f"{asset_path}/work_table.glb",
            pos=(0.4, 0.0, -0.54),
            fixed=True,
        ),
    )
    asset_path = get_hf_dataset(pattern="spoon.glb")
    obj = scene.add_entity(
        gs.morphs.Mesh(
            file=f"{asset_path}/spoon.glb",
            pos=(0.3, 0, 0.009),
            euler=(0.0, -2.5 if convexify else 0.0, 0.0),
            convexify=convexify,
            scale=1.0,
        ),
        visualize_contact=True,
    )
    scene.build()

    if show_viewer:
        obj_com = obj.get_links_pos(ref=gs.link_ref_frame.link_COM)[0]
        scene.draw_debug_sphere(pos=obj_com, radius=0.003, color=(1, 1, 1, 1))
        scene.visualizer.update(force=True)

    for geom in obj.geoms:
        assert ("decomposed" in geom.metadata) ^ (not convexify)
        max_faces = obj._morph.decimate_face_num if convexify else 5000
        num_faces = geom.face_end - geom.face_start
        assert num_faces <= max_faces
        assert ("convexified" in geom.metadata) ^ (not convexify)

    # MPR collision detection is less reliable than SDF and GJK in terms of penetration depth estimation
    is_mpr = convexify and not gjk_collision
    tol_pos = 0.05 if is_mpr else 0.005
    tol_rot = 1.25 if is_mpr else 0.5
    init_pos = obj.geoms[0].get_pos()
    for _ in range(50):
        scene.step()
    for _ in range(100):
        scene.step()
        qvel = obj.get_dofs_velocity()
        assert_allclose(qvel[:3], 0, atol=tol_pos)
        assert_allclose(qvel[3:], 0, atol=tol_rot)
    assert_allclose(obj.geoms[0].get_pos()[:2], init_pos[:2], atol=2e-3)


@pytest.mark.parametrize(
    "gjk_collision, euler",
    [
        pytest.param(True, (90, 0, 90), marks=pytest.mark.required),
        (True, (74, 15, 90)),
        pytest.param(False, (90, 0, 90), marks=pytest.mark.required),
        pytest.param(False, (74, 15, 90), marks=pytest.mark.required),
    ],
)
@pytest.mark.parametrize("backend", [gs.cpu, gs.gpu])
def test_convexify(euler, show_viewer, gjk_collision):
    OBJ_OFFSET_X = 0.0  # 0.02
    OBJ_OFFSET_Y = 0.15
    N_SETTLE = 1200

    # The test check that the volume difference is under a given threshold and that convex decomposition is only used
    # whenever it is necessary. Then run a simulation to see if it explodes, i.e. objects are at reset inside tank.
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.004,
        ),
        rigid_options=gs.options.RigidOptions(
            use_gjk_collision=gjk_collision,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, 0.5, 2.5),
            camera_lookat=(0.0, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
        show_FPS=False,
    )
    box = scene.add_entity(
        gs.morphs.URDF(
            file="urdf/blue_box/model.urdf",
            pos=(0.0, 1.0, 0.0),
            fixed=True,
        ),
    )
    scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/tank.obj",
            scale=5.0,
            pos=(0.05, -0.05, 0.0),
            euler=euler,
            fixed=True,
            # coacd_options=gs.options.CoacdOptions(
            #     threshold=0.08,
            # ),
        ),
    )
    objs = []
    for i, (asset_name, xml_file) in enumerate(
        (("mug_1", "output.xml"), ("donut_0", "output.xml"), ("cup_2", "model.xml"), ("apple_15", "model.xml"))
    ):
        asset_path = get_hf_dataset(pattern=f"{asset_name}/*")
        obj = scene.add_entity(
            gs.morphs.MJCF(
                file=f"{asset_path}/{asset_name}/{xml_file}",
                pos=(OBJ_OFFSET_X * (1.5 - i), OBJ_OFFSET_Y * (i - 1.5), 0.1 if euler == (90, 0, 90) else 0.4),
            ),
            visualize_contact=True,
        )
        objs.append(obj)
    # cam = scene.add_camera(
    #     pos=(0.5, 0.0, 1.0),
    #     lookat=(0.0, 0.0, 0.0),
    #     res=(500, 500),
    #     fov=60,
    #     spp=512,
    #     GUI=False,
    # )
    scene.build()

    # Make sure that all the geometries in the scene are convex
    assert scene.rigid_solver.dyn_info.geoms.is_convex.to_numpy().all()
    assert not scene.rigid_solver.collider.collider_config.has_nonconvex_nonterrain

    # There should be only one geometry for the apple as it can be convexify without decomposition,
    # but for the others it is hard to tell... Let's use some reasonable guess.
    mug, donut, cup, apple = objs
    assert not any(geom.metadata.get("decomposed", False) for geom in apple.geoms)
    assert not any(geom.metadata.get("decomposed", False) for geom in cup.geoms)
    assert all(geom.metadata["decomposed"] for geom in donut.geoms) and 5 <= len(donut.geoms) <= 10
    assert all(geom.metadata["decomposed"] for geom in mug.geoms) and 5 <= len(mug.geoms) <= 40
    assert all(geom.metadata["decomposed"] for geom in box.geoms) and 5 <= len(box.geoms) <= 20

    # Check that all the objects settle at rest after a while, without spurious jumps
    # cam.start_recording()
    vel_lin_all, vel_ang_all = [], []
    for i in range(N_SETTLE + 100):
        scene.step()
        # cam.render()
        if i > N_SETTLE:
            vel_lin_all.append(scene.rigid_solver.get_links_vel(ref=gs.link_ref_frame.link_COM))
            vel_ang_all.append(scene.rigid_solver.get_links_ang())
    # cam.stop_recording(save_to_filename="video.mp4", fps=60)
    # FIXME: There is spurious residual motion on both paths that prevents the objects from truly settling
    assert_allclose(torch.quantile(torch.stack(vel_lin_all, dim=0), 0.5, dim=0), 0.0, tol=0.01)
    assert_allclose(torch.quantile(torch.stack(vel_ang_all, dim=0), 0.5, dim=0), 0.0, tol=0.1)

    for obj in objs:
        obj_pos = tensor_to_array(obj.get_pos())
        np.testing.assert_array_less(-0.1, obj_pos[2])
        np.testing.assert_array_less(obj_pos[2], 0.15)
        np.testing.assert_array_less(np.linalg.norm(obj_pos[:2]), 0.5)

    # Check that the mug, donut and cup are landing straight if the tank is horizontal.
    # FIXME: The cup is falling on Windows OS because the convex decomposition provided by CoACD is different than
    # other platform, and much worst in practice, with the bottom of the tank that is not planar (even discontinuous).
    if euler == (90, 0, 90):
        for i, obj in enumerate((mug, donut, *(() if sys.platform == "win32" else (cup,)))):
            obj_pos = obj.get_pos()
            assert_allclose(obj_pos[:2], (OBJ_OFFSET_X * (1.5 - i), OBJ_OFFSET_Y * (i - 1.5)), atol=6e-3)


def test_mesh_parts_union():
    # Unit boxes, so that the widest gap bridged between the parts of a mesh is 1 mm
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    cavity = trimesh.creation.box(extents=(0.5, 0.5, 0.5))
    cavity.invert()
    parts_by_mesh = (
        (box, box.copy().apply_translation((0.5, 0.0, 0.0))),
        (box, box.copy().apply_translation((1.0005, 0.0, 0.0))),
        (box, box.copy().apply_translation((1.002, 0.0, 0.0))),
        (box, cavity),
    )
    # A box whose corner is pushed through its opposite faces, a single closed shell whose faces cross each other
    verts_crossed = box.vertices.copy()
    verts_crossed[np.argmin(verts_crossed.sum(axis=1))] = (0.9, 0.9, 0.9)
    box_crossed = trimesh.Trimesh(verts_crossed, box.faces)
    dense_box = box.subdivide().subdivide().subdivide()

    scene = gs.Scene()
    entities = [
        scene.add_entity(
            gs.morphs.MeshSet(
                files=(trimesh.util.concatenate(parts),),
                pos=(3.0 * i, 0.0, 0.0),
                convexify=False,
                fixed=True,
            ),
        )
        for i, parts in enumerate(parts_by_mesh)
    ]
    # The build refuses any non-convex collision mesh that is not the surface of solids, so building these proves
    # that the wrap and manifold-preserving decimation both produce valid solid surfaces
    scene.add_entity(
        gs.morphs.MeshSet(
            files=(box_crossed,),
            pos=(3.0 * len(parts_by_mesh), 0.0, 0.0),
            convexify=False,
            fixed=True,
        ),
    )
    decimated = scene.add_entity(
        gs.morphs.MeshSet(
            files=(dense_box,),
            pos=(3.0 * (len(parts_by_mesh) + 1), 0.0, 0.0),
            decimate=True,
            convexify=False,
            fixed=True,
        ),
    )
    scene.add_entity(
        gs.morphs.Mesh(
            pos=(3.0 * (len(parts_by_mesh) + 2), 0.0, 0.0),
            file="urdf/wheel/fancy_wheel.obj",
            convexify=False,
            fixed=True,
        ),
    )
    scene.build()

    tmeshes = [trimesh.Trimesh(entity.geoms[0].init_verts, entity.geoms[0].init_faces) for entity in entities]
    # Overlapping parts fuse into one box, whose faces cut by the union are merged back
    assert len(tmeshes[0].faces) == 12
    # The cracks narrower than 1 mm are bridged, the wider ones kept, and so are the cavities of the parts
    assert_allclose([tmesh.volume for tmesh in tmeshes], (1.5, 2.0005, 2.0, 0.875), tol=1e-6)
    assert [len(tmesh.split(only_watertight=False)) for tmesh in tmeshes] == [1, 1, 2, 2]
    # The authored surfaces stay within the resolution of the union, the bridges ending on them
    for tmesh, parts in zip(tmeshes, parts_by_mesh):
        _, dists, _ = trimesh.proximity.closest_point(trimesh.util.concatenate(parts), tmesh.vertices)
        assert dists.max() < 1e-6
    decimated_tmesh = trimesh.Trimesh(decimated.geoms[0].init_verts, decimated.geoms[0].init_faces)
    assert len(decimated_tmesh.faces) < len(dense_box.faces)
    assert decimated_tmesh.is_watertight
    assert_allclose(decimated_tmesh.volume, 1.0, tol=1e-6)

    # An open mesh bounds no solid, and faces crossing each other leave no consistent inside, which collision
    # detection cannot handle unrepaired. When collision detection is disabled, unrepaired meshes are accepted.
    invalid_tmeshes = (trimesh.Trimesh(box.vertices, box.faces[1:]), box_crossed)
    for tmesh in invalid_tmeshes:
        scene = gs.Scene()
        scene.add_entity(gs.morphs.MeshSet(files=(tmesh,), convexify=False, watertighten=None))
        with pytest.raises(gs.GenesisException, match="not the surface of solids"):
            scene.build()

    scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            enable_collision=False,
        ),
    )
    for i, tmesh in enumerate(invalid_tmeshes):
        scene.add_entity(
            gs.morphs.MeshSet(
                files=(tmesh,),
                pos=(3.0 * i, 0.0, 0.0),
                watertighten=None,
                convexify=False,
                fixed=True,
            ),
        )
    scene.build()


@pytest.mark.required
@pytest.mark.parametrize("convexify, watertighten", [(True, 5), (False, 5), (False, None)])
@pytest.mark.parametrize("model_name", ["decompose_fusion_groups"])
def test_convexify_fusion_groups(convexify, watertighten, xml_path):
    scene = gs.Scene()
    entity = scene.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
            convexify=convexify,
            watertighten=watertighten,
        ),
    )
    scene.build()

    # The plane can never be merged nor watertightened.
    (geom_plane,) = [geom for geom in entity.geoms if geom.type == gs.GEOM_TYPE.PLANE]
    assert len(geom_plane.init_verts) == 4
    assert not geom_plane.metadata.get("watertightened", False)

    if convexify:
        # Only the L-shape and its touching primitive box may be fused and decomposed: the disjoint box sitting inside
        # their union AABB must survive untouched alongside the other two primitive boxes, and the four convex mesh
        # boxes must survive as separate convex geoms.
        geoms_decomposed = [geom for geom in entity.geoms if geom.metadata.get("decomposed", False)]
        geoms_box = [
            geom
            for geom in entity.geoms
            if geom.type == gs.GEOM_TYPE.MESH and not geom.metadata.get("decomposed", False)
        ]
        assert len(geoms_decomposed) >= 2
        assert len(geoms_box) == 4
        for geom in geoms_box:
            assert geom.is_convex
            assert not geom.metadata.get("merged", False)
            assert_allclose(geom.init_verts.max(axis=0) - geom.init_verts.min(axis=0), 0.1, tol=5e-9)
        assert len([geom for geom in entity.geoms if geom.type == gs.GEOM_TYPE.BOX]) == 3
    elif watertighten is not None:
        # All multi-geom sub-groups are fused systematically, including bare primitives. The mesh boxes with adjacent
        # collision masks belong to distinct sub-groups and must survive as two separate geoms.
        assert all(geom.type in (gs.GEOM_TYPE.PLANE, gs.GEOM_TYPE.MESH) for geom in entity.geoms)
        assert len([geom for geom in entity.geoms if geom.metadata.get("merged", False)]) == 3
        assert len(entity.geoms) == 6
    else:
        # Disabling watertightening on the nonconvex path opts out of fusion entirely: every geom passes through.
        assert len(entity.geoms) == 10
        assert not any(geom.metadata.get("merged", False) for geom in entity.geoms)
        assert len([geom for geom in entity.geoms if geom.type == gs.GEOM_TYPE.BOX]) == 4


@pytest.mark.required
@pytest.mark.parametrize("model_name", ["disjoint_concave_supports"])
def test_convexify_disjoint_concave_geoms(xml_path, show_viewer):
    GRAVITY = 9.81
    DT = 0.002
    N_STEPS = 120
    RELEASE_GAP = 0.012

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        rigid_options=gs.options.RigidOptions(
            constraint_timeconst=None,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.9, 0.6, 0.35),
            camera_lookat=(0.0, 0.6, 0.05),
        ),
        show_viewer=show_viewer,
    )
    entity = scene.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
            decimate=False,
            decompose_robot_error_threshold=0.0,
            coacd_options=gs.options.CoacdOptions(
                threshold=0.05,
            ),
            recompute_inertia=True,
        ),
    )
    scene.build(n_envs=2)

    for _ in range(N_STEPS):
        scene.step()

    # Every probe starts RELEASE_GAP above z=0 on its support's center feature (pyramid tip, V-crack bottom,
    # square-hole bottom, saddle origin) and must settle at q = -RELEASE_GAP rather than catching on a convexified lid.
    # CoACD's 0.05 concavity threshold approximates the square-hole bottom to ~1e-4 m on CPU/Metal/CUDA.
    assert_allclose(entity.get_dofs_position(), -RELEASE_GAP, atol=2e-4)
    assert_allclose(entity.get_dofs_velocity(), 0.0, atol=2e-3)


@pytest.mark.debug(False)  # Disable debug for speedup
@pytest.mark.slow
@pytest.mark.precision("32")
@pytest.mark.parametrize("convexify", [False, True])
def test_many_objects_collision(convexify, show_viewer, tol):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.004,
        ),
        rigid_options=gs.options.RigidOptions(
            max_collision_pairs=8000,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.5, 0.2, 1.6),
            camera_lookat=(0.0, 0.0, 0.3),
        ),
        show_viewer=show_viewer,
    )
    tank = scene.add_entity(
        gs.morphs.Mesh(
            file="meshes/tank.obj",
            scale=5.0,
            euler=(90, 0, 90),
            fixed=True,
            convexify=convexify,
        ),
    )
    assets = (("mug_1", "output.xml"), ("donut_0", "output.xml"), ("cup_2", "model.xml"), ("apple_15", "model.xml"))
    asset_files = {name: f"{get_hf_dataset(pattern=f'{name}/*')}/{name}/{xml}" for name, xml in assets}
    objs = []
    obj_names = []
    for i in range(80):
        gx, gy, gz = i % 4, (i // 4) % 4, i // 16
        name = assets[(gx + gy + gz) % len(assets)][0]
        obj_names.append(name)
        base_pos = ((gx + 0.5 * (gz % 2)) * 0.1 - 0.18, (gy + 0.5 * (gz % 2)) * 0.145 - 0.265, 0.11 + gz * 0.08)
        objs.append(
            scene.add_entity(
                gs.morphs.MJCF(
                    file=asset_files[name],
                    pos=base_pos + np.random.uniform(-2e-4, 2e-4, 3),
                    euler=(90.0, 0.0, 0.0) + np.random.uniform(-0.2, 0.2, 3),
                    convexify=convexify,
                ),
            )
        )
    scene.build()

    # Wait for the pile to collapse and settle at rest
    vmax_trace, wmax_trace, energy_trace = [], [], []
    for i in range(1600):
        # Slowing down the fall to ensure the first contact between thin pieces is shallow enough to avoid interlock
        ratio = math.exp(-0.012 * i)
        scene.rigid_solver.set_dofs_damping(
            (*((0.5 * ratio,) * 3), *((0.02 * ratio,) * 3)) * len(objs),
            dofs_idx=slice(objs[0].dof_start, objs[-1].dof_end),
        )
        scene.step()
        energy_trace.append(tensor_to_array(scene.rigid_solver.get_total_energy()))
        if show_viewer:
            vmax_trace.append(scene.rigid_solver.get_links_vel(ref=gs.link_ref_frame.link_COM).norm(dim=-1).max())
            wmax_trace.append(scene.rigid_solver.get_links_ang().norm(dim=-1).max())

    # The pile has settled at rest, fully contained in the tank (no ground/tank penetration, no ejection)
    for obj in objs:
        obj_pos = tensor_to_array(obj.get_pos())
        np.testing.assert_array_less(-0.1, obj_pos[2])
        np.testing.assert_array_less(obj_pos[2], 0.6)
        np.testing.assert_array_less(np.linalg.norm(obj_pos[:2]), 0.5)

    # Make sure that there is no interpenetration among the settled objects
    links, link_names, link_to_obj = [], [], []
    for i_obj, (obj, name) in enumerate(zip(objs, obj_names)):
        for link in obj.links:
            links.append([(geom.get_verts(), geom.trimesh.faces) for geom in link.geoms])
            link_names.append(name)
            link_to_obj.append(i_obj)
    max_penetration, crossings = get_genuine_interpenetration(links)
    # FIXME: Rare thin-shell stem/rim traps exceed 1 mm on 1-2 pairs (measured worst case 8.2 mm across CPU/Metal/CUDA),
    # a known nonconvex detection limitation. Bound both the pile-wide 90th-percentile depth and the worst case.
    assert max_penetration < (1e-3 if convexify else 2e-2)
    if not convexify:
        obj_depth = np.zeros(len(objs))
        for crossing in crossings:
            i_obj_a, i_obj_b = link_to_obj[crossing.link_a], link_to_obj[crossing.link_b]
            obj_depth[i_obj_a] = max(obj_depth[i_obj_a], crossing.depth)
            obj_depth[i_obj_b] = max(obj_depth[i_obj_b], crossing.depth)
        assert np.quantile(obj_depth, 0.9) < 1e-3

    # Over a 100-step window, record the residual velocities and the net energy produced per contact
    vel_lin_all, vel_ang_all = [], []
    contact_energy = {}
    for i in range(100):
        scene.step()
        com_pos = scene.rigid_solver.get_links_pos(ref=gs.link_ref_frame.link_COM)
        com_vel = scene.rigid_solver.get_links_vel(ref=gs.link_ref_frame.link_COM)
        ang = scene.rigid_solver.get_links_ang()
        vel_lin_all.append(com_vel.norm(dim=-1))
        vel_ang_all.append(ang.norm(dim=-1))
        contacts = scene.rigid_solver.collider.get_contacts(as_tensor=True)
        link_a, link_b = contacts["link_a"], contacts["link_b"]
        pos, force = contacts["position"], contacts["force"]
        v_rel = (
            com_vel[link_b]
            + torch.linalg.cross(ang[link_b], pos - com_pos[link_b])
            - com_vel[link_a]
            - torch.linalg.cross(ang[link_a], pos - com_pos[link_a])
        )
        power = (force * v_rel).sum(dim=-1)
        keys = zip(link_a.tolist(), link_b.tolist(), map(tuple, (pos / 2e-3).round().tolist()))
        for key, contact_power in zip(keys, power.tolist()):
            contact_energy[key] = contact_energy.get(key, 0.0) + contact_power * scene.options.sim.dt
        energy_trace.append(tensor_to_array(scene.rigid_solver.get_total_energy()))
        if show_viewer:
            vmax_trace.append(com_vel.norm(dim=-1).max())
            wmax_trace.append(ang.norm(dim=-1).max())

    # Make sure that all objects are settling at rest.
    # Note that it is not possible to be stricter than quantile because there is legitimate residual motion.
    # FIXME: Why the angular velocity threshold has to be so large without any visual effect?!
    assert_allclose(torch.quantile(torch.stack(vel_lin_all, dim=0), 0.65, dim=0), 0.0, tol=0.2 if convexify else 0.25)
    assert_allclose(torch.quantile(torch.stack(vel_ang_all, dim=0), 0.65, dim=0), 0.0, tol=5.0 if convexify else 8.0)

    # Contacts at zero restitution must dissipate over their lifetime, so net positive contact energy is the
    # solver pumping; contact_data.force acts as -F on link_a and +F on link_b.
    # FIXME: Both paths pump net positive contact energy over this window, and a single wedged thin-shell pair can
    # dominate the sum under convexify=False (measured worst case 11.1 J total, 7.3 mJ per-object q90 across
    # CPU/Metal/CUDA), so bound both the per-object 90th percentile and the total.
    link_contact_energy = np.zeros(scene.rigid_solver.n_links)
    for (i_la, i_lb, _), energy in contact_energy.items():
        if energy > 0.0:
            link_contact_energy[i_la] += energy
            link_contact_energy[i_lb] += energy
    obj_contact_energy = [sum(link_contact_energy[link.idx] for link in obj.links) for obj in objs]
    assert np.quantile(obj_contact_energy, 0.9) < (5e-3 if convexify else 2e-2)
    assert sum(max(energy, 0.0) for energy in contact_energy.values()) < (0.1 if convexify else 20.0)
    # Total mechanical energy (KE+PE) is a state function, so its per-step rise isolates fictitious energy the
    # solver injected at contacts (a strictly dissipative pile can only lose energy).
    # FIXME: Both paths suffer from fictitious energy injection.
    energy_rise = np.maximum(np.diff(energy_trace), 0.0)
    assert np.quantile(energy_rise, 0.9 if convexify else 0.5) < tol
    if not convexify:
        assert np.quantile(energy_rise, 0.9) < 2e-2

    if show_viewer:
        _fig, (ax_v, ax_w, ax_e) = plt.subplots(3, 1, sharex=True, figsize=(8, 8))
        ax_v.semilogy(vmax_trace)
        ax_v.set_ylabel("max |linear velocity| [m/s]")
        ax_w.semilogy(wmax_trace)
        ax_w.set_ylabel("max |angular velocity| [rad/s]")
        ax_w.set_ylim(bottom=1e-3)
        ax_e.plot(np.maximum(np.diff(energy_trace), 0.0))
        ax_e.set_ylabel("energy injected dE+ [J]")
        ax_e.set_xlabel("step")
        for ax in (ax_v, ax_w, ax_e):
            ax.set_xlim(0, len(vmax_trace) - 1)
            ax.grid(True)
        plt.tight_layout()
        plt.show(block=True)

        pairs = []
        for crossing in crossings:
            a, b = crossing.link_a, crossing.link_b
            label = f"{link_names[a]}#{a} vs {link_names[b]}#{b} ({crossing.depth * 1e3:.1f}mm)"
            pairs.append((links[a], links[b], label))
        if pairs:
            display_collision_pairs(pairs)
