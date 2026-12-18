"""Hang an adhesive tape under a box with the native IPC coupler, next to a plain one that falls.

Two identical strips start just under two fixed boxes, within the contact distance. The contact tabular gives the first
strip a releasable adhesion to the boxes, bonded from the start, and none to the second: under gravity the adhesive strip
hangs while the plain one falls to the ground. With --record, the scene is saved to video in slow motion with the step
rate of the physics charted in a corner.
"""

import argparse
import os
import tempfile

import numpy as np
import trimesh

import genesis as gs
from recording import StepRateRecording

DT = 0.01
D_HAT = 1e-3
THICKNESS = 1e-3
BOX_BOTTOM = 0.3
SPACING = 0.2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Show the interactive viewer")
    parser.add_argument("-g", "--gpu", action="store_true", help="Run on GPU instead of CPU")
    parser.add_argument("-n", "--n_envs", type=int, default=2, help="Number of parallel environments")
    parser.add_argument("-s", "--steps", type=int, default=150, help="Number of simulation steps")
    parser.add_argument("-r", "--record", type=str, default=None, help="Record the scene to this video file (.mp4)")
    args = parser.parse_args()
    n_steps = args.steps if "PYTEST_VERSION" not in os.environ else 5

    gs.init(backend=gs.gpu if args.gpu else gs.cpu, precision="64")

    # A 10 x 2 cm strip of 11 x 3 vertices, its triangles facing up
    xs = np.linspace(-0.05, 0.05, 11)
    ys = np.linspace(-0.01, 0.01, 3)
    verts = np.array([(x, y, 0.0) for y in ys for x in xs])
    faces = []
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            v00 = j * len(xs) + i
            faces += [(v00, v00 + 1, v00 + len(xs) + 1), (v00, v00 + len(xs) + 1, v00 + len(xs))]
    strip_file = os.path.join(tempfile.mkdtemp(), "strip.obj")
    trimesh.Trimesh(verts, np.array(faces), process=False).export(strip_file)

    tabular = gs.options.ContactTabular()
    sticky_tape, plain_tape, ceiling = (tabular.create(name) for name in ("sticky_tape", "plain_tape", "ceiling"))
    tabular.insert(
        sticky_tape,
        ceiling,
        friction_rate=0.1,
        resistance=1e4,
        adhesion=gs.options.Adhesion(
            Cn=0.5,
            Ct=0.5,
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
            camera_pos=(0.25, -0.8, 0.12),
            camera_lookat=(0.2, 0.0, 0.22),
        ),
        show_viewer=args.vis,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    for x, element, color in ((0.0, sticky_tape, (0.95, 0.75, 0.25)), (SPACING, plain_tape, (0.35, 0.6, 0.9))):
        scene.add_entity(
            morph=gs.morphs.Box(
                pos=(x, 0.0, BOX_BOTTOM + 0.025),
                size=(0.14, 0.04, 0.05),
                fixed=True,
            ),
            material=gs.materials.Rigid(
                contact_element=ceiling,
            ),
            surface=gs.surfaces.Default(
                color=(0.55, 0.55, 0.6),
            ),
        )
        scene.add_entity(
            morph=gs.morphs.Mesh(
                file=strip_file,
                # At the rest gap of the bond under the box: its contact thickness plus half the activation distance
                pos=(x, 0.0, BOX_BOTTOM - THICKNESS - 0.5 * D_HAT),
            ),
            material=gs.materials.FEM.Cloth(
                thickness=THICKNESS,
                contact_element=element,
            ),
            surface=gs.surfaces.Default(
                color=color,
            ),
        )
    camera = scene.add_camera(
        res=(1280, 720),
        # Seen from below the boxes, so that the strip bonded to the bottom of the first one shows, and in the left half
        # of the frame, clear of the charts in the top right corner
        pos=(0.25, -0.8, 0.12),
        lookat=(0.2, 0.0, 0.22),
        fov=35,
        GUI=False,
    )
    # Every step is a frame: the fall lasts a quarter of a second, shown in slow motion
    recording = StepRateRecording(scene, camera, args.n_envs, DT, filename=args.record, hz=1.0 / DT)
    scene.build(n_envs=args.n_envs)

    for _ in range(n_steps):
        recording.step()

    rate_mean, rate_median = recording.summary()
    gs.logger.info(
        f"Physics {rate_mean:.1f} steps/s mean, {rate_median:.1f} median, {rate_mean * args.n_envs:.1f} env-steps/s."
    )


if __name__ == "__main__":
    main()
