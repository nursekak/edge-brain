"""Draw a handful of train images with YOLO boxes for visual QA."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from edge_brain.data.constants import CLASS_NAMES
from edge_brain.paths import PROCESSED_YOLO, REPORTS_DIR

# Distinct enough for a 10-class aerial overlay.
_COLORS = [
    (255, 56, 56),
    (255, 157, 151),
    (255, 112, 31),
    (255, 178, 29),
    (207, 210, 49),
    (72, 249, 10),
    (146, 204, 23),
    (61, 219, 134),
    (26, 147, 240),
    (168, 153, 44),
]


def _draw_yolo_boxes(image: np.ndarray, label_path: Path) -> np.ndarray:
    height, width = image.shape[:2]
    canvas = image.copy()
    if not label_path.exists():
        return canvas

    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        class_id_f, x, y, w, h = map(float, line.split())
        class_id = int(class_id_f)
        x1 = int((x - w / 2) * width)
        y1 = int((y - h / 2) * height)
        x2 = int((x + w / 2) * width)
        y2 = int((y + h / 2) * height)
        color = _COLORS[class_id % len(_COLORS)]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        caption = CLASS_NAMES[class_id]
        cv2.putText(
            canvas,
            caption,
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def save_annotated_samples(
    dataset_root: Path | None = None,
    reports_dir: Path | None = None,
    split: str = "train",
    count: int = 8,
) -> None:
    dataset_root = dataset_root or PROCESSED_YOLO
    reports_dir = reports_dir or REPORTS_DIR
    sample_dir = reports_dir / "annotated_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    images = sorted((dataset_root / "images" / split).glob("*.jpg"))
    if not images:
        raise RuntimeError(f"No images in {dataset_root / 'images' / split}")

    step = max(1, len(images) // count)
    chosen = images[::step][:count]

    for image_path in chosen:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        labels = dataset_root / "labels" / split / f"{image_path.stem}.txt"
        annotated = _draw_yolo_boxes(image, labels)
        cv2.imwrite(str(sample_dir / image_path.name), annotated)

    print("Annotated samples saved:", sample_dir)


def main() -> None:
    save_annotated_samples()


if __name__ == "__main__":
    main()
