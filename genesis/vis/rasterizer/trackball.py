"""Orbit, pan, and zoom camera controller for the interactive viewer."""

from enum import IntEnum

import numpy as np


_EPS = float(np.finfo(np.float32).eps)
_MAX_ELEVATION = float(np.radians(89.0))


def _rotation_about_point(angle: float, axis: np.ndarray, pivot: np.ndarray) -> np.ndarray:
    """Build a 4x4 homogeneous rotation matrix around an axis passing through a pivot point."""
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < _EPS:
        return np.eye(4)
    ux, uy, uz = axis / axis_norm
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    one_c = 1.0 - c
    rot = np.array(
        [
            [c + ux * ux * one_c, ux * uy * one_c - uz * s, ux * uz * one_c + uy * s],
            [uy * ux * one_c + uz * s, c + uy * uy * one_c, uy * uz * one_c - ux * s],
            [uz * ux * one_c - uy * s, uz * uy * one_c + ux * s, c + uz * uz * one_c],
        ],
        dtype=np.float64,
    )
    tf = np.eye(4, dtype=np.float64)
    tf[:3, :3] = rot
    tf[:3, 3] = pivot - rot @ pivot
    return tf


class TrackballMode(IntEnum):
    """Pointer drag interaction mode."""

    ROTATE = 0
    PAN = 1
    ZOOM = 2


class Trackball:
    """Z-up orbit camera controller driven by pointer drags and scroll events."""

    def __init__(self, pose: np.ndarray, size: tuple[int, int] | np.ndarray, scale: float, target: np.ndarray):
        self._viewport = np.array(size, dtype=np.float32)
        self._pan_scale = float(scale)
        self._drag_origin_pose = pose.copy()
        self._current_pose = pose.copy()
        self._drag_origin_target = np.array(target, dtype=np.float64)
        self._current_target = self._drag_origin_target.copy()
        self._mode = TrackballMode.ROTATE
        self._press_xy = np.zeros(2, dtype=np.float32)

    @property
    def pose(self) -> np.ndarray:
        return self._current_pose

    @property
    def target(self) -> np.ndarray:
        return self._current_target

    def set_mode(self, mode: TrackballMode) -> None:
        self._mode = mode

    def resize(self, size: tuple[int, int] | np.ndarray) -> None:
        self._viewport = np.array(size, dtype=np.float32)

    def down(self, point: np.ndarray | tuple[float, float]) -> None:
        self._press_xy = np.array(point, dtype=np.float32)
        self._drag_origin_pose = self._current_pose.copy()
        self._drag_origin_target = self._current_target.copy()

    def drag(self, point: np.ndarray | tuple[float, float]) -> None:
        dx, dy = np.array(point, dtype=np.float32) - self._press_xy
        span = 0.3 * float(np.min(self._viewport))
        pivot = self._drag_origin_target
        base_pose = self._drag_origin_pose

        if self._mode == TrackballMode.ROTATE:
            # Flip world Z when the camera starts inverted so horizontal drag remains intuitive.
            roll = float(np.arctan2(base_pose[2, 1], base_pose[2, 2]))
            up_axis = np.array([0.0, 0.0, -1.0 if roll < 0.0 else 1.0], dtype=np.float64)
            yaw_pose = _rotation_about_point(-float(dx) / span, up_axis, pivot) @ base_pose

            to_target = pivot - yaw_pose[:3, 3]
            dist = float(np.linalg.norm(to_target))
            cur_elev = -float(np.arctan2(to_target[2], np.linalg.norm(to_target[:2])))
            wanted_elev = cur_elev - float(dy) / span
            clamped_elev = float(np.clip(wanted_elev, -_MAX_ELEVATION, _MAX_ELEVATION))

            if dist < _EPS:
                elev_axis = yaw_pose[:3, 0]
                d_elev = 0.0
            else:
                elev_axis = np.cross(up_axis, to_target / dist)
                if np.linalg.norm(elev_axis) < _EPS:
                    elev_axis = yaw_pose[:3, 0]
                d_elev = clamped_elev - cur_elev

            self._current_pose = _rotation_about_point(d_elev, elev_axis, pivot) @ yaw_pose
            # Absorb clamped pitch overshoot into press_xy so the camera never sticks at the pole.
            self._press_xy[1] -= (wanted_elev - clamped_elev) * span

        elif self._mode == TrackballMode.PAN:
            step = self._pan_scale / (5.0 * span)
            shift = (-float(dx) * step) * base_pose[:3, 0] + (-float(dy) * step) * base_pose[:3, 1]
            self._current_target = pivot + shift
            moved = base_pose.copy()
            moved[:3, 3] += shift
            self._current_pose = moved

        elif self._mode == TrackballMode.ZOOM:
            radius = float(np.linalg.norm(base_pose[:3, 3] - pivot))
            half_h = 0.5 * float(self._viewport[1])
            if dy > 0:
                factor = -(float(np.exp(abs(dy) / half_h)) - 1.0)
            elif dy < 0:
                factor = 1.0 - float(np.exp(float(dy) / half_h))
            else:
                factor = 0.0
            moved = base_pose.copy()
            moved[:3, 3] += factor * radius * base_pose[:3, 2]
            self._current_pose = moved

    def scroll(self, clicks: float) -> None:
        scale = 0.9 ** float(clicks) - 1.0
        updated = []
        for pose in (self._current_pose, self._drag_origin_pose):
            radius = float(np.linalg.norm(pose[:3, 3] - self._drag_origin_target))
            moved = pose.copy()
            moved[:3, 3] += scale * radius * moved[:3, 2]
            updated.append(moved)
        self._current_pose, self._drag_origin_pose = updated

    def rotate(self, azimuth: float, axis: np.ndarray | tuple[float, float, float]) -> None:
        rot = _rotation_about_point(float(azimuth), np.asarray(axis, dtype=np.float64), self._drag_origin_target)
        self._current_pose = rot @ self._current_pose
        self._drag_origin_pose = rot @ self._drag_origin_pose

    def set_camera_pose(self, pose: np.ndarray, target: np.ndarray | None = None) -> None:
        if target is None:
            radius = float(np.linalg.norm(self._current_pose[:3, 3] - self._current_target))
            new_target = pose[:3, 3] - radius * pose[:3, 2]
        else:
            new_target = np.array(target, dtype=np.float64, copy=True)
        self._drag_origin_pose = pose.copy()
        self._current_pose = pose.copy()
        self._drag_origin_target = new_target
        self._current_target = new_target.copy()
