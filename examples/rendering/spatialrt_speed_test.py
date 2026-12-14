import argparse
import os
from importlib.util import find_spec
from time import perf_counter

import torch

import quadrants as qd

import genesis as gs
from genesis.vis.spatialrt_adapter import SpatialRTBatchRendererAdapter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-g", "--gpu", action="store_true", help="Run Genesis and SpatialRT on GPU")
    parser.add_argument("-b", "--num-envs", type=int, default=1024, help="Number of parallel environments")
    parser.add_argument("-s", "--steps", type=int, default=100, help="Number of benchmark render iterations")
    args = parser.parse_args()

    is_in_pytest = "PYTEST_VERSION" in os.environ
    num_envs = 4 if is_in_pytest else args.num_envs
    steps = 2 if is_in_pytest else args.steps

    gs.init(backend=gs.gpu if (args.gpu and not is_in_pytest) else gs.cpu)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.01,
        ),
        show_viewer=False,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(
            plane_size=(8.0, 8.0),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.9, 0.0, 0.45),
            size=(0.2, 0.2, 0.2),
        ),
    )
    scene.build(n_envs=num_envs)

    if is_in_pytest and (find_spec("spatialrt") is None or gs.backend == gs.cpu):
        for _ in range(steps):
            scene.step()
        return

    adapter = SpatialRTBatchRendererAdapter(
        n_envs=num_envs,
        width=128,
        height=128,
        entities=scene.entities,
    )
    cam_pos = torch.tensor([[0.0, 0.0, 0.45]], dtype=torch.float32, device=adapter.device).expand(num_envs, -1)
    cam_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=adapter.device).expand(num_envs, -1)

    for _ in range(3):
        scene.step()
        adapter.render(cam_pos, cam_quat)
    qd.sync()
    if adapter.device.type == "cuda":
        torch.cuda.synchronize(adapter.device)
    elif adapter.device.type == "mps":
        torch.mps.synchronize()

    t0 = perf_counter()
    for _ in range(steps):
        scene.step()
        adapter.render(cam_pos, cam_quat)
    qd.sync()
    if adapter.device.type == "cuda":
        torch.cuda.synchronize(adapter.device)
    elif adapter.device.type == "mps":
        torch.mps.synchronize()
    elapsed = max(perf_counter() - t0, 1e-9)
    print(f"[Genesis x SpatialRT] {num_envs} envs @ 128x128 RGB-D: {(num_envs * steps) / elapsed:,.1f} FPS")
    adapter.close()


if __name__ == "__main__":
    main()
