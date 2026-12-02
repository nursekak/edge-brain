"""VisDrone2019-VID val sequences and the tracking CSV."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from edge_brain.data.constants import VISDRONE_TO_YOLO

IGNORED_CATEGORIES = {0, 11}


def load_ground_truth(
    annotation_path: Path,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Frames that count: score 1 and category mapped into the detector classes."""
    grouped: dict[int, list[tuple[int, list[float]]]] = {}
    text = annotation_path.read_text(encoding="utf-8")
    for line in text.splitlines():
        raw = line.strip().strip(",")
        if not raw:
            continue
        values = [int(part) for part in raw.split(",")]
        if len(values) != 10:
            raise ValueError(f"Invalid VID row: {annotation_path}: {raw}")
        frame, target_id, x, y, width, height, score, category, _trunc, _occ = values
        counted = (
            score == 1
            and category not in IGNORED_CATEGORIES
            and category in VISDRONE_TO_YOLO
        )
        if not counted:
            continue
        if width <= 0 or height <= 0:
            continue
        grouped.setdefault(frame, []).append(
            (target_id, [float(x), float(y), float(width), float(height)])
        )
    parsed: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for frame, rows in grouped.items():
        ids = np.array([row[0] for row in rows], dtype=np.int64)
        boxes = np.array([row[1] for row in rows], dtype=np.float64)
        parsed[frame] = (ids, boxes)
    return parsed


def write_track_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sequence",
        "track_id",
        "frame",
        "time",
        "class_id",
        "x",
        "y",
        "w",
        "h",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
