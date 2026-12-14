import importlib
import pathlib
import tempfile
from typing import Any

import numpy as np
import torch

import genesis as gs

try:
    import spatialrt as _spatialrt_pkg

    _SPATIALRT_AVAILABLE = True
except ImportError:
    _spatialrt_pkg = None
    _SPATIALRT_AVAILABLE = False


class SpatialRTBatchRendererAdapter:
    """Optional pure-CUDA and Metal batched RGB-D adapter backed by SpatialRT ``SplitSpace``.

    Mirrors ``MadronaBatchRendererAdapter`` by decoupling static global-illumination
    architecture into one shared read-only Scene Capsule while synthesizing batched
    ``(n_envs, H, W, 3)`` RGB and ``(n_envs, H, W)`` metric depth tensors without
    Vulkan, OpenGL, or hardware RT cores.
    """

    def __init__(
        self,
        n_envs: int,
        width: int = 128,
        height: int = 128,
        capsule_path: str | pathlib.Path | None = None,
        face_res: int = 160,
        device: str | torch.device | None = None,
        spatialrt_module: Any | None = None,
    ) -> None:
        if width <= 0 or height <= 0:
            gs.raise_exception(f"SpatialRT resolution must be positive, got ({width}, {height}).")
        if n_envs <= 0:
            gs.raise_exception(f"n_envs must be positive, got {n_envs}.")

        if spatialrt_module is not None:
            srt = spatialrt_module
        elif _SPATIALRT_AVAILABLE:
            srt = _spatialrt_pkg
        else:
            try:
                srt = importlib.import_module("spatialrt")
            except ModuleNotFoundError:
                gs.raise_exception(
                    "SpatialRTBatchRendererAdapter requires the optional 'spatialrt' package. "
                    "Install via: pip install git+https://github.com/xkqin/SpatialRT.git"
                )

        self.n_envs = n_envs
        self.width = width
        self.height = height
        resolved_device = str(device if device is not None else getattr(gs, "device", "cpu"))
        self.device = resolved_device
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None

        if capsule_path is None:
            self._tmp_dir = tempfile.TemporaryDirectory()
            auto_cap = pathlib.Path(self._tmp_dir.name) / "genesis_spatialrt_capsule.npz"
            srt.build_demo_arena_capsule(auto_cap, device=resolved_device, face_res=face_res)
            resolved_cap = str(auto_cap)
        else:
            resolved_cap = str(capsule_path)

        cfg = srt.SplitSpaceCameraCfg(capsule_path=resolved_cap, width=width, height=height)
        self._sensor = srt.SplitSpaceSensor(cfg=cfg, num_envs=n_envs, device=resolved_device)

    def render(
        self,
        cam_pos: torch.Tensor | np.ndarray,
        cam_quat_wxyz: torch.Tensor | np.ndarray,
        depth: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Synthesizes batched RGB ``(N, H, W, 3)`` and optional metric depth ``(N, H, W)``."""
        pos_np = cam_pos.detach().cpu().numpy() if isinstance(cam_pos, torch.Tensor) else np.asarray(cam_pos)
        quat_np = (
            cam_quat_wxyz.detach().cpu().numpy()
            if isinstance(cam_quat_wxyz, torch.Tensor)
            else np.asarray(cam_quat_wxyz)
        )
        if pos_np.shape != (self.n_envs, 3):
            gs.raise_exception(f"Expected cam_pos shape ({self.n_envs}, 3), got {pos_np.shape}.")
        if quat_np.shape != (self.n_envs, 4):
            gs.raise_exception(f"Expected cam_quat_wxyz shape ({self.n_envs}, 4), got {quat_np.shape}.")

        rgbd = self._sensor.render_poses(pos_np.astype(np.float32), quat_np.astype(np.float32))
        if not isinstance(rgbd, torch.Tensor):
            rgbd = torch.as_tensor(rgbd)
        rgb = rgbd[..., :3]
        depth_out = rgbd[..., 3] if depth else None
        return rgb, depth_out

    def close(self) -> None:
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None
