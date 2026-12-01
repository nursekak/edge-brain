"""Box format conversions shared by the three metrics.

Each metric keeps its own overlap formula: the standards disagree on dtype,
eps, and the overlap used for ignored boxes.
"""

from __future__ import annotations

import numpy as np


def xyxy_to_ltwh(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.column_stack(
        (boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    )


def ltwh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.column_stack(
        (boxes[:, 0], boxes[:, 1], boxes[:, 0] + boxes[:, 2], boxes[:, 1] + boxes[:, 3])
    )


def clip_ltwh(
    boxes: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """Clip to the frame like edge_brain.data.convert; return boxes and kept mask."""
    xyxy = ltwh_to_xyxy(boxes)
    x1 = np.maximum(0, xyxy[:, 0])
    y1 = np.maximum(0, xyxy[:, 1])
    x2 = np.minimum(width, xyxy[:, 2])
    y2 = np.minimum(height, xyxy[:, 3])
    keep = (boxes[:, 2] > 0) & (boxes[:, 3] > 0) & (x2 > x1) & (y2 > y1)
    clipped = np.column_stack((x1, y1, x2 - x1, y2 - y1))
    return clipped[keep], keep
