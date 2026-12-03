import argparse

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
    terrain = scene.add_entity(
        morph=gs.morphs.Terrain(
            size=(12.0, 12.0),
            horizontal_scale=horizontal_scale,
            height_field=gs.options.terrain.TiledHeightField(
                (
                    (gs.options.terrain.Flat(), gs.options.terrain.RandomUniform()),
                    (gs.options.terrain.PyramidSloped(), gs.options.terrain.DiscreteObstacles()),
                )
            ),
        ),
    )
    ball = scene.add_entity(
        morph=gs.morphs.Sphere(
            pos=(1.0, 1.0, 1.0),
            radius=0.1,
        ),
    )
    scene.build(n_envs=100)

    ball.set_pos(torch.cartesian_prod(*(torch.arange(1, 11),) * 2, torch.tensor((1,))))

    heights = torch.as_tensor(terrain.heights)
    rows = (horizontal_scale * torch.arange(heights.shape[0])).reshape((-1, 1)).expand(heights.shape)
    cols = (horizontal_scale * torch.arange(heights.shape[1])).reshape((1, -1)).expand(heights.shape)
    poss = torch.stack((rows, cols, heights), dim=-1).reshape((-1, 3))

    scene.draw_debug_spheres(poss=poss, radius=0.05, color=(0.0, 0.0, 1.0, 0.7))
    for _ in range(1000):
        scene.step()


if __name__ == "__main__":
    main()
