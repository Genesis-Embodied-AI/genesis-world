"""Video recording of the native IPC examples, with live charts of the physics step rate overlaid in a corner.

The charts are Genesis line plots and the video a Genesis video file, whose frames are the camera image with the images
of the charts blended in its top right corner. The step rate is measured on 'scene.step' alone: the device is
synchronized before and after the step, and the time the step spends on the recorders (the charts and the video frame)
is subtracted, so rendering never counts.
"""

import math
import time

import numpy as np
import torch

import genesis as gs
from genesis.utils.tools import RunningMean

CHART_SIZE = (440, 220)
CHART_MARGIN = 16
CHART_ALPHA = 0.85


class StepRateRecording:
    """Times the physics of every step and, given a filename, records the camera with the charts overlaid.

    'charts' maps the title of each extra chart to a function returning its current value, charted below the step rate.
    It must be created before the scene is built.
    """

    def __init__(self, scene, camera, n_envs, dt, filename=None, hz=30.0, fps=30, charts=None):
        self._scene = scene
        self._camera = camera
        self._n_envs = max(n_envs, 1)
        self._dt = dt
        # The step rate averages the physics time over a fifth of a simulated second
        self._physics_time = RunningMean(window=max(round(0.2 / dt), 1))
        self.physics_times = []
        self._step_rate = math.nan
        self._plots = []
        if filename is not None:
            history_length = round(15.0 * hz)
            self._plots.append(
                scene.add_recorder(
                    lambda: {"physics step rate": [self._step_rate, self._step_rate * self._n_envs]},
                    gs.recorders.MPLLinePlot(
                        labels={"physics step rate": ("steps/s", "env-steps/s")},
                        history_length=history_length,
                        window_size=CHART_SIZE,
                        show_window=False,
                        hz=hz,
                    ),
                )
            )
            for title, value in (charts or {}).items():
                self._plots.append(
                    scene.add_recorder(
                        lambda value=value, title=title: {title: [value()]},
                        gs.recorders.MPLLinePlot(
                            labels={title: (title,)},
                            history_length=history_length,
                            window_size=CHART_SIZE,
                            show_window=False,
                            hz=hz,
                        ),
                    )
                )
            scene.add_recorder(self._frame, gs.recorders.VideoFile(filename=filename, fps=fps, hz=hz, bitrate=4.0))

    def step(self):
        """Step the scene, and record the step rate of its physics."""
        is_cuda = gs.device.type == "cuda"
        if is_cuda:
            torch.cuda.synchronize()
        time_start = time.perf_counter()
        self._scene.step()
        if is_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - time_start
        timings = self._scene.timings
        elapsed -= timings.get("recorders", 0.0) + timings.get("video", 0.0) + timings.get("rendering", 0.0)
        self._physics_time.update(elapsed)
        self.physics_times.append(elapsed)
        self._step_rate = 1.0 / self._physics_time.value

    def _frame(self):
        frame = self._camera.render()[0]
        frame = np.array(frame[0] if frame.ndim == 4 else frame, dtype=np.uint8)
        y = CHART_MARGIN
        for plot in self._plots:
            chart = plot.get_image_array()
            if chart is None:
                continue
            chart = chart[..., :3]
            h, w = chart.shape[:2]
            x = frame.shape[1] - w - CHART_MARGIN
            region = frame[y : y + h, x : x + w].astype(np.float32)
            frame[y : y + h, x : x + w] = (CHART_ALPHA * chart + (1.0 - CHART_ALPHA) * region).astype(np.uint8)
            y += h + CHART_MARGIN // 2
        return frame

    def summary(self):
        """The step rate of the physics over the run from its mean and its median step time, compilation left out.

        The first simulated second, or the first half of a shorter run, is left out.
        """
        times = np.array(self.physics_times[min(round(1.0 / self._dt), len(self.physics_times) // 2) :])
        if len(times) == 0:
            return math.nan, math.nan
        return float(1.0 / times.mean()), float(1.0 / np.median(times))
