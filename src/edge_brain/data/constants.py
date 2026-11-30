"""VisDrone-DET class mapping.

VisDrone uses 1-based category IDs. YOLO uses 0-based class indices.
Category 0 (ignored region) and 11 (others) are excluded from training.
"""

from __future__ import annotations

CLASS_NAMES: list[str] = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]

# VisDrone category_id -> YOLO class_id
VISDRONE_TO_YOLO: dict[int, int] = {
    category_id: category_id - 1 for category_id in range(1, 11)
}

NUM_CLASSES = len(CLASS_NAMES)
SPLITS = ("train", "val", "test-dev")
RAW_SPLIT_DIRS = {
    "train": "VisDrone2019-DET-train",
    "val": "VisDrone2019-DET-val",
    "test-dev": "VisDrone2019-DET-test-dev",
}
