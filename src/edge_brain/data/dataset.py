"""Helpers around the processed YOLO dataset layout."""

from __future__ import annotations

from pathlib import Path

from edge_brain.data.constants import SPLITS
from edge_brain.paths import PROCESSED_YOLO


def split_image_dir(root: Path | None, split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    root = root or PROCESSED_YOLO
    return root / "images" / split


def split_label_dir(root: Path | None, split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    root = root or PROCESSED_YOLO
    return root / "labels" / split
