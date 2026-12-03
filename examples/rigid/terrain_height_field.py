import argparse

import numpy as np
import torch

import genesis as gs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Show visualization GUI")
    parser.add_argument("-g", "--gpu", action="store_true", help="Run on GPU instead of CPU")
    args = parser.parse_args()

    gs.init(backend=gs.gpu if args.gpu else gs.cpu)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.01,
        ),
        rigid_options=gs.options.RigidOptions(
            constraint_solver=gs.constraint_solver.Newton,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(-5.0, -5.0, 10.0),
            camera_lookat=(5.0, 5.0, 0.0),
            camera_fov=40,
        ),
        show_viewer=args.vis,
    )

    horizontal_scale = 0.25
    heights = np.zeros((40, 40))
    heights[5:35, 5:35] = 1.0 + np.random.choice((-0.05, 0.0, 0.05), (30, 30))
    terrain = scene.add_entity(
        morph=gs.morphs.Terrain(
            horizontal_scale=horizontal_scale,
            height_field=gs.options.terrain.SampledHeightField(
                heights=heights,
            ),
        ),
    )
    scene.build(n_envs=1)

    heights = torch.tensor(terrain.heights, dtype=gs.tc_float, device=gs.device)
    rows = horizontal_scale * torch.arange(0, heights.shape[0], 1, dtype=gs.tc_float, device=gs.device)
    rows = rows.unsqueeze(1).repeat((1, heights.shape[1]))
    cols = horizontal_scale * torch.arange(0, heights.shape[1], 1, dtype=gs.tc_float, device=gs.device)
    cols = cols.unsqueeze(0).repeat((heights.shape[0], 1))

    poss = torch.stack([rows, cols, heights], dim=-1).reshape((-1, 3))
    scene.draw_debug_spheres(poss=poss, radius=0.05, color=(0, 0, 1, 0.7))
    for _ in range(1000):
        scene.step()


if __name__ == "__main__":
    main()
