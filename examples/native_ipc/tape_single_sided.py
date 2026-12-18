"""Single-sided adhesive tapes on an incline with the native IPC coupler: one sticks, the other slides.

Two identical strips lie on a frictionless incline, their triangles facing up, away from it, so that the face they press
against it is their negative one. The adhesion of the first strip sticks on that face alone, sticky table (0, 0, 1, 1),
and the adhesion of the second on its other face alone, (1, 1, 0, 0): the first strip holds while the second slides
down. With --record, the scene is saved to video in slow motion with the step rate of the physics charted in a corner.
"""

import argparse
import math
import os
import tempfile

import numpy as np
import trimesh

import genesis as gs
from recording import StepRateRecording

DT = 0.01
SLOPE = math.radians(30.0)
BOX_HALF_HEIGHT = 0.025
D_HAT = 1e-3
THICKNESS = 1e-3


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

    # The first sign of a sticky case is the face of the strip, the first element of the pair
    tabular = gs.options.ContactTabular()
    strip_down, strip_up, incline = (tabular.create(name) for name in ("strip_down", "strip_up", "incline"))
    for element, sticky in ((strip_down, (0, 0, 1, 1)), (strip_up, (1, 1, 0, 0))):
        tabular.insert(
            element,
            incline,
            friction_rate=0.0,
            resistance=1e4,
            adhesion=gs.options.Adhesion(
                Cn=0.5,
                Ct=0.5,
                W=1.0,
                eta=100.0,
                bonding_rate=1.0,
                beta0=1.0,
                sticky=sticky,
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
            camera_pos=(0.3, -0.75, 0.4),
            camera_lookat=(0.12, 0.0, 0.12),
        ),
        show_viewer=args.vis,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    # The incline descends toward +x, its top face of normal (sin, 0, cos)
    center = np.array([0.0, 0.0, 0.2])
    normal = np.array([math.sin(SLOPE), 0.0, math.cos(SLOPE)])
    downhill = np.array([math.cos(SLOPE), 0.0, -math.sin(SLOPE)])
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=center,
            euler=(0.0, math.degrees(SLOPE), 0.0),
            size=(0.4, 0.2, 2.0 * BOX_HALF_HEIGHT),
            fixed=True,
        ),
        material=gs.materials.Rigid(
            contact_element=incline,
        ),
        surface=gs.surfaces.Default(
            color=(0.55, 0.55, 0.6),
        ),
    )
    for y, element, color in ((-0.05, strip_down, (0.95, 0.75, 0.25)), (0.05, strip_up, (0.35, 0.6, 0.9))):
        scene.add_entity(
            morph=gs.morphs.Mesh(
                file=strip_file,
                # At the rest gap of the bond above the incline: its contact thickness plus half the activation distance
                pos=center + (BOX_HALF_HEIGHT + THICKNESS + 0.5 * D_HAT) * normal - 0.1 * downhill + (0.0, y, 0.0),
                euler=(0.0, math.degrees(SLOPE), 0.0),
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
        # The incline and the ground at its lower end, where the sliding strip lands
        pos=(0.3, -0.75, 0.4),
        lookat=(0.12, 0.0, 0.12),
        fov=45,
        GUI=False,
    )
    # Every step is a frame: the slide lasts about a second, shown in slow motion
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
