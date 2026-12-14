import argparse
import os
from time import perf_counter

import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.vis.spatialrt_adapter import SpatialRTBatchRendererAdapter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-b", "--num-envs", type=int, default=1024, help="Number of parallel environments")
    parser.add_argument("-s", "--steps", type=int, default=100, help="Number of benchmark render iterations")
    args = parser.parse_args()

    is_in_pytest = "PYTEST_VERSION" in os.environ
    num_envs = 4 if is_in_pytest else args.num_envs
    steps = 2 if is_in_pytest else args.steps

    # SpatialRT renders on GPU (CUDA or Metal), and this script benchmarks batched parallel environments
    gs.init(backend=gs.gpu)

    scene = gs.Scene(
        renderer=gs.renderers.SpatialRT(),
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

    adapter = SpatialRTBatchRendererAdapter(n_envs=num_envs, entities=scene.entities)
    base_pos = torch.tensor(data=[[0.0, 0.0, 0.45]], dtype=torch.float32, device=adapter.device)
    zero_euler = torch.zeros(size=(1, 3), dtype=torch.float32, device=adapter.device)
    cam_pos = torch.broadcast_to(base_pos, size=(num_envs, 3))
    cam_quat = torch.broadcast_to(gu.xyz_to_quat(zero_euler), size=(num_envs, 4))

    t0 = 0.0
    for n_phase_steps, is_timed in ((3, False), (steps, True)):
        if is_timed:
            t0 = perf_counter()
        for _ in range(n_phase_steps):
            scene.step()
            adapter.render(cam_pos, cam_quat)
        qd.sync()
        if adapter.device.type == "cuda":
            torch.cuda.synchronize(adapter.device)
        elif adapter.device.type == "mps":
            torch.mps.synchronize()
    elapsed = max(perf_counter() - t0, 1e-9)
    fps = (num_envs * steps) / elapsed
    print(f"[Genesis x SpatialRT] {num_envs} envs @ {adapter.width}x{adapter.height} RGB-D: {fps:,.1f} FPS")
    adapter.close()


if __name__ == "__main__":
    main()
