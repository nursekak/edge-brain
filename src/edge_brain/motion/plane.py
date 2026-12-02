"""Road-plane homography and a constant-velocity Kalman smoother.

Metres are produced only when a camera calibration is supplied. The
VisDrone VID recordings used in EXP-010 have no such calibration.
"""

from __future__ import annotations

import cv2
import numpy as np


def homography(image_points: np.ndarray, world_points: np.ndarray) -> np.ndarray:
    """3x3 matrix from at least four image/world correspondences."""
    if len(image_points) < 4 or len(world_points) < 4:
        raise ValueError("homography needs four correspondences")
    matrix, _status = cv2.findHomography(image_points, world_points, 0)
    if matrix is None:
        raise ValueError("homography was not determined")
    return matrix


def apply_homography(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Map Nx2 image points to Nx2 world points."""
    shaped = points.reshape(-1, 1, 2).astype(np.float64)
    mapped = cv2.perspectiveTransform(shaped, matrix)
    return mapped.reshape(-1, 2)


def bottom_center(boxes_xywh: np.ndarray) -> np.ndarray:
    """Midpoint of the bottom edge of each xywh box."""
    points = np.empty((len(boxes_xywh), 2), dtype=np.float64)
    points[:, 0] = boxes_xywh[:, 0] + boxes_xywh[:, 2] * 0.5
    points[:, 1] = boxes_xywh[:, 1] + boxes_xywh[:, 3]
    return points


def kalman_smooth(
    times: np.ndarray, positions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Constant-velocity Kalman filter. Returns smoothed positions and velocities."""
    if len(times) == 0:
        empty = np.zeros((0, 2), dtype=np.float64)
        return empty, empty
    state = np.zeros(4, dtype=np.float64)
    state[:2] = positions[0]
    covariance = np.eye(4, dtype=np.float64) * 10.0
    measurement = np.eye(2, 4, dtype=np.float64)
    measure_noise = np.eye(2, dtype=np.float64)
    process_scale = 1.0
    smoothed = np.empty_like(positions, dtype=np.float64)
    velocities = np.empty_like(positions, dtype=np.float64)
    for index, (time, position) in enumerate(zip(times, positions, strict=True)):
        if index == 0:
            smoothed[0] = position
            velocities[0] = 0.0
            continue
        dt = float(time - times[index - 1])
        if dt <= 0:
            raise ValueError("timestamps must increase")
        transition = np.eye(4, dtype=np.float64)
        transition[0, 2] = dt
        transition[1, 3] = dt
        process = np.eye(4, dtype=np.float64) * process_scale * dt
        state = transition @ state
        covariance = transition @ covariance @ transition.T + process
        innovation = position - measurement @ state
        gain_scale = measurement @ covariance @ measurement.T + measure_noise
        gain = covariance @ measurement.T @ np.linalg.inv(gain_scale)
        state = state + gain @ innovation
        covariance = (np.eye(4) - gain @ measurement) @ covariance
        smoothed[index] = state[:2]
        velocities[index] = state[2:]
    return smoothed, velocities
