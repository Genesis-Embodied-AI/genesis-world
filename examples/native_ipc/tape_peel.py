"""Peel an adhesive tape off a table with the native IPC coupler, at two pull speeds.

A 300 x 19 mm tape strip starts bonded to a fixed table through a contact tabular whose tape-table row carries a
releasable adhesion. Springs pull its free end back over the strip, a 180-degree peel: the front travels along the strip
one row of contact pairs at a time, the pull rising until a row releases. Each environment pulls at its own speed. The
script prints the pull force of each environment, its mean and median over the second half of the run, and how far
its peel front traveled.
"""

import argparse
import os
import tempfile

import numpy as np
import trimesh

import genesis as gs
from genesis.utils.misc import tensor_to_array

DT = 0.01
D_HAT = 1.8e-4
THICKNESS = 9e-5
LENGTH = 0.3
WIDTH = 0.019
TABLE_HEIGHT = 0.05
# The pull speed of the free end in each environment
SPEEDS = (6e-3, 12e-3)
LIFT = 3e-3
LIFT_TIME = 0.5
STIFFNESS = 2e3
# The adhesion coefficients apply per contact pair, so the 1 mm mesh takes lower ones for the same peel force
ADHESION_C = 0.375


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Show the interactive viewer")
    parser.add_argument("-g", "--gpu", action="store_true", help="Run on GPU instead of CPU")
    parser.add_argument("-s", "--steps", type=int, default=1500, help="Number of simulation steps")
    args = parser.parse_args()
    n_steps = args.steps if "PYTEST_VERSION" not in os.environ else 5
    n_envs = len(SPEEDS)

    gs.init(backend=gs.gpu if args.gpu else gs.cpu, precision="64")

    # The strip: 301 x 20 vertices, 1 mm apart along it and across it, its triangles facing up
    xs = np.linspace(-0.5 * LENGTH, 0.5 * LENGTH, 301)
    ys = np.linspace(-0.5 * WIDTH, 0.5 * WIDTH, 20)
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
            Cn=ADHESION_C,
            Ct=ADHESION_C,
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
            camera_pos=(0.2, -0.4, 0.25),
            camera_lookat=(0.05, 0.0, TABLE_HEIGHT),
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
    # The environments side by side across the strip in the viewer
    scene.build(n_envs=n_envs, env_spacing=(0.0, 0.1), n_envs_per_row=n_envs)

    # The free end of the strip, pulled by springs whose stretch measures the pull
    grip = np.arange((len(xs) - 1) * len(ys), len(xs) * len(ys))
    grip_rest = tensor_to_array(strip.get_verts_pos()[:, grip])
    strip.set_vertex_constraints(
        verts_idx_local=grip,
        target_poss=grip_rest,
        is_soft_constraint=True,
        stiffness=STIFFNESS,
    )

    # The pull of every environment at every step
    pulls = []
    for i_step in range(n_steps):
        t = (i_step + 1) * DT
        target = grip_rest.copy()
        target[..., 2] += min(t / LIFT_TIME, 1.0) * LIFT
        target[..., 0] -= np.array(SPEEDS)[:, None] * t
        strip.update_constraint_targets(verts_idx_local=grip, target_poss=target)
        scene.step()
        pos = tensor_to_array(strip.get_verts_pos())
        pulls.append(-(STIFFNESS * (target - pos[:, grip]))[..., 0].sum(axis=-1))

    # The peel front of each environment, the last vertex still within the contact distance of the table, and its pull
    # over the second half of the run, the steady peel
    pos = tensor_to_array(strip.get_verts_pos())
    is_attached = pos[..., 2] < TABLE_HEIGHT + THICKNESS + D_HAT
    fronts = np.where(is_attached, pos[..., 0], -np.inf).max(axis=1)
    steady_pulls = np.array(pulls[n_steps // 2 :])
    for speed, front, pulls_env in zip(SPEEDS, fronts, steady_pulls.T):
        gs.logger.info(
            f"Pull at {1e3 * speed:g} mm/s: peel front traveled {1e3 * (xs[-1] - front):.1f} mm in "
            f"{n_steps * DT:.1f} s, pull {pulls_env.mean():.3f} N mean, {np.median(pulls_env):.3f} N median over the "
            "second half."
        )


if __name__ == "__main__":
    main()
