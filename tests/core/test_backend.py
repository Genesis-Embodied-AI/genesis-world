import argparse
import gc
import os
import pathlib
import signal
import subprocess
import sys
import time
import weakref

import numpy as np
import torch

import pytest

import quadrants as qd

import genesis as gs
from genesis.utils.data import ArrayItem, V

RET_SUCCESS = 42
RET_SKIP = 43

FILE_PATH = pathlib.Path(__file__)
MODULE_ROOT_DIR = FILE_PATH.parents[2]
MODULE = ".".join((FILE_PATH.parents[1].name, FILE_PATH.parent.name, FILE_PATH.stem))


@pytest.mark.parametrize("backend", [None])  # Disable genesis initialization at worker level
@pytest.mark.parametrize(
    "order",
    [
        (True, False, True),
        (False, True, False),
    ],
)
def test_switching(backend, order, monkeypatch):
    # Each cycle rebuilds a box-on-plane scene and verifies the quadrants type wrappers re-resolve for the
    # newly selected backend.
    @qd.kernel
    def write_ndarray(x: qd.types.ndarray()):
        x[0] = 0

    for cycle_idx, use_nd in enumerate(order):
        # Cycle 0 resolves from GS_ENABLE_NDARRAY. Later cycles set the opposite env var and override via performance_mode
        if cycle_idx == 0:
            monkeypatch.setenv("GS_ENABLE_NDARRAY", "1" if use_nd else "0")
            performance_mode = None
        else:
            monkeypatch.setenv("GS_ENABLE_NDARRAY", "0" if use_nd else "1")
            performance_mode = not use_nd

        try:
            # Debug mode alternates too, as its settings of torch are global to the process
            is_debug = cycle_idx % 2 == 0
            gs.init(backend=gs.cpu, seed=0, debug=is_debug, performance_mode=performance_mode)

            assert gs.use_ndarray == use_nd, f"Cycle {cycle_idx}: expected use_ndarray={use_nd}, got {gs.use_ndarray}"
            assert torch.are_deterministic_algorithms_enabled() == is_debug

            # A kernel taking an ndarray accepts the tensor on the ndarray backend alone
            t = V(qd.i32, (4,))
            if use_nd:
                write_ndarray(t)
            else:
                with pytest.raises(qd.QuadrantsRuntimeTypeError):
                    write_ndarray(t)
            t.fill(cycle_idx + 1)
            arr = t.to_numpy()
            np.testing.assert_array_equal(arr, np.full(4, cycle_idx + 1))

            v = V(qd.types.vector(3, qd.f32), (2,))
            assert v.to_numpy().shape == (2, 3), (
                f"Cycle {cycle_idx}: unexpected vector tensor shape {v.to_numpy().shape}"
            )

            scene = gs.Scene(show_viewer=False)
            scene.add_entity(gs.morphs.Plane())
            scene.add_entity(
                morph=gs.morphs.Box(
                    size=(0.4, 0.4, 0.4),
                    pos=(0.0, 0.0, 0.5),
                ),
            )
            scene.build()
            for _ in range(10):
                scene.step()

            rigid_solver = scene.rigid_solver
            data_refs = {
                item.name: weakref.ref(item.array._unwrap() if isinstance(item.array, qd.Tensor) else item.array)
                for item in rigid_solver.data
                if isinstance(item, ArrayItem)
            }
            data_refs["constraint_state"] = weakref.ref(rigid_solver.constraint_solver.constraint_state)
            del rigid_solver

        finally:
            gs.destroy()

        # Destroying Genesis releases the data of its scenes, which a process running scenes in turn relies on
        gc.collect()
        data_names = [name for name, ref in data_refs.items() if ref() is not None]
        assert not data_names, f"Cycle {cycle_idx}: the data of the scene outlives Genesis: {data_names}"


def _basic_sim_child(args: list[str]):
    """Child process: init genesis, build a scene, step, destroy."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", type=str, choices=["cpu", "gpu"], default="cpu")
    args = parser.parse_args(args)

    backend = getattr(gs.constants.backend, args.backend)
    try:
        gs.utils.get_device(backend)
    except gs.GenesisException:
        print(f"Backend '{backend}' not available on this machine", file=sys.stderr)
        sys.exit(RET_SKIP)

    gs.init(backend=backend, precision="32")

    scene = gs.Scene(show_viewer=False)
    scene.add_entity(gs.morphs.Plane())
    scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.4, 0.4, 0.4),
            pos=(0.0, 0.0, 0.5),
        ),
    )
    scene.build()
    for _ in range(10):
        scene.step()

    sys.exit(RET_SUCCESS)


@pytest.mark.parametrize("backend", [None])
@pytest.mark.parametrize("test_backend", ["cpu"])
@pytest.mark.parametrize("use_ndarray", [False, True])
def test_basic_sim_subprocess(test_backend: str, use_ndarray: bool):
    cmd_line = [
        sys.executable,
        "-m",
        MODULE,
        _basic_sim_child.__name__,
        "--backend",
        test_backend,
    ]
    env = dict(os.environ)
    env["GS_ENABLE_NDARRAY"] = "1" if use_ndarray else "0"

    proc = subprocess.run(cmd_line, capture_output=True, text=True, encoding="utf-8", env=env, cwd=MODULE_ROOT_DIR)
    if proc.returncode == RET_SKIP:
        pytest.skip(proc.stderr)
    elif proc.returncode != RET_SUCCESS:
        print(proc.stdout)
        print("-" * 100)
        print(proc.stderr)
    assert proc.returncode == RET_SUCCESS


def _termination_signal_child(args: list[str]):
    """Child process: build a scene, then ask the operating system to terminate itself."""
    gs.init(backend=gs.constants.backend.cpu, precision="32")

    scene = gs.Scene(show_viewer=False)
    scene.add_entity(gs.morphs.Plane())
    scene.build()

    os.kill(os.getpid(), signal.SIGTERM)

    # Getting here means something intercepted the signal instead of letting it through.
    time.sleep(10.0)
    sys.exit(RET_SUCCESS)


@pytest.mark.parametrize("backend", [None])
@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no signal-based process termination status.")
def test_process_signal_termination():
    cmd_line = [sys.executable, "-m", MODULE, _termination_signal_child.__name__]

    proc = subprocess.run(cmd_line, capture_output=True, text=True, encoding="utf-8", cwd=MODULE_ROOT_DIR)
    if proc.returncode != -signal.SIGTERM:
        print(proc.stdout)
        print("-" * 100)
        print(proc.stderr)
    assert proc.returncode == -signal.SIGTERM


if __name__ == "__main__":
    globals()[sys.argv[1]](sys.argv[2:])
