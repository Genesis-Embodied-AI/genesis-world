"""Hang an adhesive tape under a box with the native IPC coupler, next to a plain one that falls, loaded or not.

Two identical strips start just under two fixed boxes, within the contact distance. The contact tabular gives the first
strip a releasable adhesion to the boxes, bonded from the start, and none to the second: under gravity the adhesive
strip hangs while the plain one falls to the ground. In each environment, springs pull the free end of the adhesive
strip straight down at its own speed, peeling it off the box, or leave it hanging free at zero speed. The script prints
the share of the adhesive strip still bonded in each environment.
"""

import argparse
import os
import tempfile

import numpy as np
import trimesh

import genesis as gs
from genesis.utils.misc import tensor_to_array

DT = 0.01
D_HAT = 1e-3
THICKNESS = 1e-3
BOX_BOTTOM = 0.3
SPACING = 0.2
# The speed at which the free end of the adhesive strip is pulled down in each environment, zero leaving it free
PULL_SPEEDS = (0.0, 0.04)
STIFFNESS = 500.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Show the interactive viewer")
    parser.add_argument("-g", "--gpu", action="store_true", help="Run on GPU instead of CPU")
    parser.add_argument("-s", "--steps", type=int, default=150, help="Number of simulation steps")
    args = parser.parse_args()
    n_steps = args.steps if "PYTEST_VERSION" not in os.environ else 5
    n_envs = len(PULL_SPEEDS)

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
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.1, -0.9, 0.2),
            camera_lookat=(0.1, 0.0, 0.2),
        ),
        show_viewer=args.vis,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    strips = []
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
        strip = scene.add_entity(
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
        strips.append(strip)
    # The environments one behind the other in the viewer
    scene.build(n_envs=n_envs, env_spacing=(0.0, 0.3), n_envs_per_row=n_envs)

    # The free end of the adhesive strip, its last column of vertices, held by springs where its environment pulls it
    pos = tensor_to_array(strips[0].get_verts_pos())
    grip = np.flatnonzero(pos[0, :, 0] > pos[0, :, 0].max() - 1e-6)
    pulled_envs_idx = np.flatnonzero(np.array(PULL_SPEEDS) > 0.0)
    grip_rest = pos[pulled_envs_idx][:, grip]
    strips[0].set_vertex_constraints(
        verts_idx_local=grip,
        target_poss=grip_rest,
        is_soft_constraint=True,
        stiffness=STIFFNESS,
        envs_idx=pulled_envs_idx,
    )

    for i_step in range(n_steps):
        target = grip_rest.copy()
        target[..., 2] -= np.array(PULL_SPEEDS)[pulled_envs_idx, None] * (i_step + 1) * DT
        strips[0].update_constraint_targets(verts_idx_local=grip, target_poss=target, envs_idx=pulled_envs_idx)
        scene.step()

    # The share of the adhesive strip still bonded, within the contact distance of the bottom of its box
    heights = tensor_to_array(strips[0].get_verts_pos())[..., 2]
    for speed, heights_env in zip(PULL_SPEEDS, heights):
        bonded = np.mean(heights_env > BOX_BOTTOM - THICKNESS - D_HAT)
        gs.logger.info(f"End pulled down at {1e3 * speed:g} mm/s: {100.0 * bonded:.0f}% of the adhesive strip bonded.")


if __name__ == "__main__":
    main()
