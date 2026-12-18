"""Single-sided adhesive tapes on an incline with the native IPC coupler: one sticks, the other slides.

Two identical strips lie on a frictionless incline, their triangles facing up, away from it, so that the face they press
against it is their negative one. The adhesion of the first strip sticks on that face alone, sticky table (0, 0, 1, 1),
and the adhesion of the second on its other face alone, (1, 1, 0, 0): the first strip holds while the second slides
down. Each environment tilts the incline at its own slope. The script prints how far each strip traveled down the
incline in each environment.
"""

import argparse
import math
import os
import tempfile

import numpy as np
import trimesh

import genesis as gs
import genesis.utils.geom as gu
from genesis.utils.misc import tensor_to_array

DT = 0.01
# The slope of the incline in each environment, in degrees
SLOPES = (30.0, 60.0)
BOX_HALF_HEIGHT = 0.025
D_HAT = 1e-3
THICKNESS = 1e-3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Show the interactive viewer")
    parser.add_argument("-g", "--gpu", action="store_true", help="Run on GPU instead of CPU")
    parser.add_argument("-s", "--steps", type=int, default=150, help="Number of simulation steps")
    args = parser.parse_args()
    n_steps = args.steps if "PYTEST_VERSION" not in os.environ else 5
    n_envs = len(SLOPES)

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
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.3, -0.75, 0.4),
            camera_lookat=(0.12, 0.0, 0.12),
        ),
        show_viewer=args.vis,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    # The incline descends toward +x, its top face of normal (sin, 0, cos), at the slope of the first environment, the
    # other ones being tilted once the scene is built
    slope = math.radians(SLOPES[0])
    center = np.array([0.0, 0.0, 0.2])
    normal = np.array([math.sin(slope), 0.0, math.cos(slope)])
    downhill = np.array([math.cos(slope), 0.0, -math.sin(slope)])
    incline_box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=center,
            euler=(0.0, SLOPES[0], 0.0),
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
    strips = []
    for y, element, color in ((-0.05, strip_down, (0.95, 0.75, 0.25)), (0.05, strip_up, (0.35, 0.6, 0.9))):
        strip = scene.add_entity(
            morph=gs.morphs.Mesh(
                file=strip_file,
                # At the rest gap of the bond above the incline: its contact thickness plus half the activation distance
                pos=center + (BOX_HALF_HEIGHT + THICKNESS + 0.5 * D_HAT) * normal - 0.1 * downhill + (0.0, y, 0.0),
                euler=(0.0, SLOPES[0], 0.0),
            ),
            material=gs.materials.FEM.Cloth(
                thickness=THICKNESS,
                contact_element=element,
            ),
            surface=gs.surfaces.Default(
                color=color,
            ),
        )
        strips.append(strip)
    # The environments side by side in the viewer
    scene.build(n_envs=n_envs, env_spacing=(0.0, 0.5), n_envs_per_row=n_envs)
    # Each environment tilts the incline and the strips on it about the center of the incline, from the slope of the
    # first one to its own
    tilts = np.radians(np.array(SLOPES) - SLOPES[0])
    rotations = np.zeros((n_envs, 3, 3))
    rotations[:, 0, 0] = rotations[:, 2, 2] = np.cos(tilts)
    rotations[:, 0, 2] = np.sin(tilts)
    rotations[:, 2, 0] = -np.sin(tilts)
    rotations[:, 1, 1] = 1.0
    incline_box.set_quat(gu.xyz_to_quat(np.array([(0.0, slope, 0.0) for slope in SLOPES]), degrees=True))
    for strip in strips:
        strip.set_verts_pos(center + (tensor_to_array(strip.get_verts_pos()) - center) @ rotations.transpose(0, 2, 1))

    strips_start = [tensor_to_array(strip.get_verts_pos()) for strip in strips]
    for _ in range(n_steps):
        scene.step()

    # How far each strip traveled down the incline, its mean displacement along the slope of its environment
    downhills = np.stack([np.cos(np.radians(SLOPES)), np.zeros(n_envs), -np.sin(np.radians(SLOPES))], axis=-1)
    for strip, strip_start, name in zip(strips, strips_start, ("sticky down", "sticky up")):
        travels = ((tensor_to_array(strip.get_verts_pos()) - strip_start) @ downhills[..., None])[..., 0]
        for slope, travel in zip(SLOPES, travels.mean(axis=-1)):
            gs.logger.info(f"Strip {name}, {slope:g} deg incline: traveled {travel:.3f} m down the incline.")


if __name__ == "__main__":
    main()
