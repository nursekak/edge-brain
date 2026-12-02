"""Homography, the Kalman smoother, and the two kinematic forecasts."""

import numpy as np

from edge_brain.forecasting.baselines import (
    ade,
    constant_acceleration,
    constant_velocity,
    fde,
)
from edge_brain.motion.plane import (
    apply_homography,
    bottom_center,
    homography,
    kalman_smooth,
)


def test_homography_maps_the_control_points() -> None:
    image = np.array([[0, 0], [10, 0], [10, 5], [0, 5]], dtype=np.float64)
    world = image * 2.0
    matrix = homography(image, world)
    mapped = apply_homography(matrix, image)
    assert np.allclose(mapped, world, atol=1e-6)


def test_bottom_center_is_the_lower_edge_midpoint() -> None:
    boxes = np.array([[0.0, 0.0, 10.0, 4.0]])
    point = bottom_center(boxes)
    assert np.allclose(point, [[5.0, 4.0]])


def test_kalman_follows_a_constant_velocity() -> None:
    times = np.arange(0.0, 5.0, 1.0)
    positions = np.column_stack((2.0 * times, 3.0 * times))
    smoothed, velocities = kalman_smooth(times, positions)
    assert np.allclose(smoothed[-1], positions[-1], atol=0.5)
    assert velocities[-1, 0] > 1.0
    assert velocities[-1, 1] > 1.0


def test_constant_velocity_matches_a_line() -> None:
    history_t = np.array([0.0, 1.0, 2.0])
    history = np.column_stack((history_t, 2.0 * history_t))
    future_t = np.array([3.0, 4.0, 5.0])
    forecast = constant_velocity(history, history_t, future_t)
    truth = np.column_stack((future_t, 2.0 * future_t))
    assert np.allclose(forecast, truth)
    assert ade(forecast, truth) == 0.0
    assert fde(forecast, truth) == 0.0


def test_constant_acceleration_matches_a_parabola() -> None:
    history_t = np.array([0.0, 1.0, 2.0])
    history = np.column_stack((0.5 * history_t**2, np.zeros(3)))
    future_t = np.array([3.0])
    forecast = constant_acceleration(history, history_t, future_t)
    assert np.allclose(forecast, [[4.5, 0.0]], atol=1e-6)
