"""Record elastic Cauchy stress and derive von Mises stress during a box drop.

Run `python examples/tutorials/mpm_stress.py --output` to save the trajectory to `out/mpm_stress.npz`. Each frame
pairs particle positions in meters with world-frame stress tensors in pascals at the recorded time in seconds.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

import genesis as gs
from genesis.utils.misc import tensor_to_array


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Show visualization GUI")
    parser.add_argument("-g", "--gpu", action="store_true", help="Run on GPU instead of CPU")
    parser.add_argument("--output", nargs="?", type=Path, const=Path("out/mpm_stress.npz"), help="Save the trajectory")
    args = parser.parse_args()

    gs.init(backend=gs.gpu if args.gpu else gs.cpu)
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.004,
            substeps=10,
        ),
        mpm_options=gs.options.MPMOptions(
            grid_density=32,
            lower_bound=(-0.3, -0.3, -0.2),
            upper_bound=(0.3, 0.3, 0.6),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.55, -0.55, 0.38),
            camera_lookat=(0.0, 0.0, 0.15),
            camera_fov=35,
        ),
        show_viewer=args.vis,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    elastic = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.25),
            size=(0.12, 0.12, 0.12),
        ),
        material=gs.materials.MPM.Elastic(
            E=1e4,
            nu=0.3,
            sampler="regular",
        ),
    )
    scene.build()

    n_steps = 5 if "PYTEST_VERSION" in os.environ else 100
    stresses = torch.empty((n_steps, elastic.n_particles, 3, 3), dtype=gs.tc_float, device=gs.device)
    if args.output:
        positions = torch.empty((n_steps, elastic.n_particles, 3), dtype=gs.tc_float, device=gs.device)
    for i_step in range(n_steps):
        scene.step()
        stresses[i_step] = elastic.get_particles_stress()
        if args.output:
            positions[i_step] = elastic.get_particles_pos()

    identity = torch.eye(3, dtype=gs.tc_float, device=gs.device)
    mean_stress = stresses.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    deviatoric_stress = stresses - mean_stress[..., None, None] * identity
    von_mises = (1.5 * deviatoric_stress.square().sum(dim=(-2, -1))).sqrt()
    print(f"Peak von Mises stress: {von_mises.max():.2f} Pa")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.output,
            time_s=np.arange(1, n_steps + 1) * scene.dt,
            positions_m=tensor_to_array(positions),
            stress_pa=tensor_to_array(stresses),
            von_mises_pa=tensor_to_array(von_mises),
        )


if __name__ == "__main__":
    main()
