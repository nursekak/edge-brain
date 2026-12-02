"""Constant-velocity and constant-acceleration forecasts.

ADE is the mean Euclidean error along a horizon. FDE is the error at the
horizon's last time. Neither model is fit on highD in this repository:
that download is gated by the publisher's application form.
"""

from __future__ import annotations

import numpy as np


def constant_velocity(
    history: np.ndarray, history_t: np.ndarray, future_t: np.ndarray
) -> np.ndarray:
    """Straight line at the mean velocity of the history."""
    duration = float(history_t[-1] - history_t[0])
    if duration <= 0:
        raise ValueError("history timestamps must increase")
    velocity = (history[-1] - history[0]) / duration
    return history[-1] + velocity * (future_t - history_t[-1])[:, None]


def constant_acceleration(
    history: np.ndarray, history_t: np.ndarray, future_t: np.ndarray
) -> np.ndarray:
    """Quadratic fit of the history, evaluated at future times."""
    if len(history_t) < 3:
        raise ValueError("constant acceleration needs three history points")
    coefficients = [
        np.polyfit(history_t, history[:, axis], deg=2)
        for axis in range(history.shape[1])
    ]
    return np.column_stack(
        [np.polyval(coeff, future_t) for coeff in coefficients]
    )


def ade(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.linalg.norm(prediction - truth, axis=1).mean())


def fde(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.linalg.norm(prediction[-1] - truth[-1]))
