"""Known scores for the tracking metrics."""

import numpy as np

from edge_brain.tracking.metrics import Frame, hota, mota_idf1


def _box(x: float, y: float, w: float = 10.0, h: float = 10.0) -> np.ndarray:
    return np.array([[x, y, w, h]], dtype=np.float64)


def test_perfect_track_scores_one() -> None:
    frames = [
        Frame(
            np.array([1]),
            _box(0, 0),
            np.array([7]),
            _box(0, 0),
        ),
        Frame(
            np.array([1]),
            _box(2, 0),
            np.array([7]),
            _box(2, 0),
        ),
    ]
    clear = mota_idf1(frames)
    assert clear["mota"] == 1.0
    assert clear["idf1"] == 1.0
    assert clear["idsw"] == 0
    assert hota(frames) == 1.0


def test_one_identity_switch() -> None:
    frames = [
        Frame(np.array([1]), _box(0, 0), np.array([7]), _box(0, 0)),
        Frame(np.array([1]), _box(2, 0), np.array([8]), _box(2, 0)),
    ]
    clear = mota_idf1(frames)
    assert clear["idsw"] == 1
    assert clear["mota"] == 0.5
    assert clear["idf1"] == 0.5
