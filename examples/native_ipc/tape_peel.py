"""Peel an adhesive tape off a table with the native IPC coupler.

A 300 x 19 mm tape strip starts bonded to a fixed table through a contact tabular whose tape-table row carries a
releasable adhesion. Springs pull its free end back over the strip at 6 mm/s, a 180-degree peel: the front travels along
the strip one row of contact pairs at a time, the pull rising until a row releases. With --record, a side view of the
fold is saved to video with the step rate of the physics and the pull force charted in a corner.
"""

import argparse
import os
import tempfile

import numpy as np
import trimesh

import genesis as gs
from recording import StepRateRecording

DT = 0.01
D_HAT = 1.8e-4
THICKNESS = 9e-5
LENGTH = 0.3
WIDTH = 0.019
TABLE_HEIGHT = 0.05
SPEED = 6e-3
LIFT = 3e-3
LIFT_TIME = 0.5
STIFFNESS = 2e3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Show the interactive viewer")
    parser.add_argument("-g", "--gpu", action="store_true", help="Run on GPU instead of CPU")
    parser.add_argument("-n", "--n_envs", type=int, default=2, help="Number of parallel environments")
    parser.add_argument("-s", "--steps", type=int, default=1500, help="Number of simulation steps")
    parser.add_argument("-r", "--record", type=str, default=None, help="Record the scene to this video file (.mp4)")
    args = parser.parse_args()
    n_steps = args.steps if "PYTEST_VERSION" not in os.environ else 5

    gs.init(backend=gs.gpu if args.gpu else gs.cpu, precision="64")

    # The strip: 151 x 7 vertices, 2 mm along it, its triangles facing up
    xs = np.linspace(-0.5 * LENGTH, 0.5 * LENGTH, 151)
    ys = np.linspace(-0.5 * WIDTH, 0.5 * WIDTH, 7)
    verts = np.array([(x, y, 0.0) for x in xs for y in ys])
    faces = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            v00, v10, v01, v11 = i * len(ys) + j, (i + 1) * len(ys) + j, i * len(ys) + j + 1, (i + 1) * len(ys) + j + 1
            faces += [(v00, v10, v01), (v10, v11, v01)]
    tape_file = os.path.join(tempfile.mkdtemp(), "tape.obj")
    trimesh.Trimesh(verts, np.array(faces), process=False).export(tape_file)

    # The tape sticks to the table with intensity 1 from the start, a pre-applied tape
    tabular = gs.options.ContactTabular()
    tape, table = tabular.create("tape"), tabular.create("table")
    tabular.insert(
        tape,
        table,
        friction_rate=0.5,
        resistance=1e7,
        adhesion=gs.options.Adhesion(
            Cn=0.675,
            Ct=0.675,
            W=1.0,
            eta=100.0,
            bonding_rate=1.0,
            beta0=1.0,
        ),
    )

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -9.81),
        ),
        coupler_options=gs.options.NativeIPCCouplerOptions(
            d_hat=D_HAT,
            contact_tabular=tabular,
        ),
        vis_options=gs.options.VisOptions(
            rendered_envs_idx=[0],
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.14, -0.2, TABLE_HEIGHT + 0.01),
            camera_lookat=(0.14, 0.0, TABLE_HEIGHT + 0.003),
        ),
        show_viewer=args.vis,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.5 * TABLE_HEIGHT),
            size=(0.4, 0.06, TABLE_HEIGHT),
            fixed=True,
        ),
        material=gs.materials.Rigid(
            contact_element=table,
        ),
        surface=gs.surfaces.Default(
            color=(0.55, 0.55, 0.6),
        ),
    )
    strip = scene.add_entity(
        morph=gs.morphs.Mesh(
            file=tape_file,
            # At the rest gap of the bond above the table: its contact thickness plus half the activation distance
            pos=(0.0, 0.0, TABLE_HEIGHT + THICKNESS + 0.5 * D_HAT),
        ),
        material=gs.materials.FEM.Cloth(
            E=50e6,
            shear_modulus=50e6 / (2.0 * 1.45),
            rho=1300.0,
            thickness=THICKNESS,
            bending="hinge",
            contact_element=tape,
        ),
        surface=gs.surfaces.Default(
            color=(0.95, 0.75, 0.25),
        ),
    )
    # A side view of the fold, from far enough to keep the table beyond the near clipping plane, zoomed in
    camera = scene.add_camera(
        res=(1280, 720),
        pos=(0.14, -0.2, TABLE_HEIGHT + 0.01),
        lookat=(0.14, 0.0, TABLE_HEIGHT + 0.003),
        fov=12,
        GUI=False,
    )
    pull = {"value": 0.0}
    recording = StepRateRecording(
        scene, camera, args.n_envs, DT, filename=args.record, charts={"pull (N)": lambda: pull["value"]}
    )
    scene.build(n_envs=args.n_envs)

    # The free end of the strip, pulled by springs whose stretch measures the pull
    grip = np.arange((len(xs) - 1) * len(ys), len(xs) * len(ys))
    grip_rest = strip.get_verts_pos()[..., grip, :].clone()
    strip.set_vertex_constraints(
        verts_idx_local=grip,
        target_poss=grip_rest,
        is_soft_constraint=True,
        stiffness=STIFFNESS,
    )

    for i_step in range(n_steps):
        t = (i_step + 1) * DT
        target = grip_rest.clone()
        target[..., 2] += min(t / LIFT_TIME, 1.0) * LIFT
        target[..., 0] -= SPEED * t
        strip.update_constraint_targets(verts_idx_local=grip, target_poss=target)
        # The camera follows the peel front, the last vertex still within the contact distance of the table
        pos = strip.get_verts_pos()
        pos_env = (pos[0] if pos.ndim == 3 else pos).cpu().numpy()
        is_attached = pos_env[:, 2] < TABLE_HEIGHT + THICKNESS + D_HAT
        front = pos_env[is_attached, 0].max() if is_attached.any() else 0.0
        camera.set_pose(
            pos=(front + 0.003, -0.2, TABLE_HEIGHT + 0.01), lookat=(front + 0.003, 0.0, TABLE_HEIGHT + 0.003)
        )
        recording.step()
        pos = strip.get_verts_pos()
        pull_envs = -(STIFFNESS * (target - pos[..., grip, :]))[..., 0].sum(dim=-1)
        pull["value"] = float(pull_envs[0] if pull_envs.ndim else pull_envs)

    rate_mean, rate_median = recording.summary()
    gs.logger.info(
        f"Peel front at x = {front:.3f} m after {n_steps * DT:.1f} s; physics {rate_mean:.1f} steps/s mean, "
        f"{rate_median:.1f} median, {rate_mean * args.n_envs:.1f} env-steps/s."
    )


if __name__ == "__main__":
    main()
