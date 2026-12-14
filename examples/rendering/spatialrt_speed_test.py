import argparse
import importlib
import os
from time import perf_counter

import numpy as np

import genesis as gs
from genesis.vis.spatialrt_adapter import SpatialRTBatchRendererAdapter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-g", "--gpu", action="store_true", help="Run Genesis and SpatialRT on GPU")
    parser.add_argument("-b", "--num-envs", type=int, default=1024, help="Number of parallel environments")
    parser.add_argument("-s", "--steps", type=int, default=100, help="Number of benchmark render iterations")
    args = parser.parse_args()

    in_pytest = "PYTEST_VERSION" in os.environ
    num_envs = 4 if in_pytest else args.num_envs
    steps = 2 if in_pytest else args.steps

    gs.init(backend=gs.gpu if (args.gpu and not in_pytest) else gs.cpu)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=0.01),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane())
    scene.add_entity(gs.morphs.Box(size=(0.2, 0.2, 0.2), pos=(0.6, 0.0, 0.1)))
    scene.build(n_envs=num_envs)

    if in_pytest and importlib.util.find_spec("spatialrt") is None:
        return

    adapter = SpatialRTBatchRendererAdapter(
        n_envs=num_envs,
        width=128,
        height=128,
        device="cuda:0" if args.gpu else "auto",
    )
    cam_pos = np.tile(np.array([[0.0, 0.0, 0.65]], dtype=np.float32), (num_envs, 1))
    cam_quat = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (num_envs, 1))

    for _ in range(3):
        scene.step()
        adapter.render(cam_pos, cam_quat)

    t0 = perf_counter()
    for _ in range(steps):
        scene.step()
        adapter.render(cam_pos, cam_quat)
    elapsed = max(perf_counter() - t0, 1e-9)
    print(f"[Genesis x SpatialRT] {num_envs} envs @ 128x128 RGB-D: {(num_envs * steps) / elapsed:,.1f} FPS")
    adapter.close()


if __name__ == "__main__":
    main()
