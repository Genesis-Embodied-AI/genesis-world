import pathlib
import types

import numpy as np
import pytest
import torch

import genesis as gs
from genesis.vis.spatialrt_adapter import SpatialRTBatchRendererAdapter


def _make_stub_spatialrt() -> types.SimpleNamespace:
    mod = types.SimpleNamespace()

    def _build(path: pathlib.Path, device: str = "cpu", face_res: int = 160) -> None:
        del device, face_res
        path.write_bytes(b"stub")

    class _Cfg:
        def __init__(self, capsule_path: str, width: int, height: int) -> None:
            self.capsule_path = capsule_path
            self.width = width
            self.height = height

    class _Sensor:
        def __init__(self, cfg: _Cfg, num_envs: int, device: str) -> None:
            del device
            self.cfg = cfg
            self.num_envs = num_envs

        def render_poses(self, pos: np.ndarray, quat: np.ndarray) -> torch.Tensor:
            del quat
            return torch.ones((pos.shape[0], self.cfg.height, self.cfg.width, 4), dtype=torch.float16)

    mod.build_demo_arena_capsule = _build
    mod.SplitSpaceCameraCfg = _Cfg
    mod.SplitSpaceSensor = _Sensor
    return mod


def test_spatialrt_adapter_render_shapes():
    if not getattr(gs, "_initialized", False):
        gs.init(backend=gs.cpu)

    stub = _make_stub_spatialrt()
    adapter = SpatialRTBatchRendererAdapter(n_envs=4, width=64, height=48, device="cpu", spatialrt_module=stub)
    pos = np.zeros((4, 3), dtype=np.float32)
    quat = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (4, 1))

    rgb, depth = adapter.render(pos, quat, depth=True)
    assert rgb.shape == (4, 48, 64, 3)
    assert depth is not None and depth.shape == (4, 48, 64)
    adapter.close()
