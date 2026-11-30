"""Validate the converted YOLO dataset before any training.

Counts annotation rows, not just images: one aerial frame can hold
dozens of objects. Fail the run if any split is malformed.
"""

from __future__ import annotations

from pathlib import Path

import cv2

from edge_brain.data.constants import NUM_CLASSES, SPLITS
from edge_brain.paths import PROCESSED_YOLO


def validate_dataset(root: Path | None = None) -> dict[str, int]:
    root = root or PROCESSED_YOLO
    errors: list[str] = []
    total_images = 0
    total_boxes = 0

    for split in SPLITS:
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        images = sorted(image_dir.glob("*.jpg"))
        if not images:
            errors.append(f"Empty split: {image_dir}")
            continue

        for image_path in images:
            total_images += 1
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                errors.append(f"Missing label: {label_path}")
                continue

            image = cv2.imread(str(image_path))
            if image is None:
                errors.append(f"Corrupted image: {image_path}")
                continue

            for line_number, line in enumerate(
                label_path.read_text(encoding="utf-8").splitlines(),
                start=1,
            ):
                if not line.strip():
                    continue

                values = line.split()
                if len(values) != 5:
                    errors.append(f"Invalid format: {label_path}:{line_number}")
                    continue

                try:
                    class_id = int(values[0])
                    x, y, w, h = map(float, values[1:])
                except ValueError:
                    errors.append(f"Invalid numbers: {label_path}:{line_number}")
                    continue

                if not 0 <= class_id < NUM_CLASSES:
                    errors.append(f"Invalid class: {label_path}:{line_number}")
                if any(v != v or v in (float("inf"), float("-inf")) for v in (x, y, w, h)):
                    errors.append(f"NaN/Inf: {label_path}:{line_number}")
                if not all(0.0 <= v <= 1.0 for v in (x, y, w, h)):
                    errors.append(f"Out of range: {label_path}:{line_number}")
                if w <= 0 or h <= 0:
                    errors.append(f"Invalid box size: {label_path}:{line_number}")
                if x - w / 2 < -1e-6 or x + w / 2 > 1 + 1e-6:
                    errors.append(f"Box outside image: {label_path}:{line_number}")
                if y - h / 2 < -1e-6 or y + h / 2 > 1 + 1e-6:
                    errors.append(f"Box outside image: {label_path}:{line_number}")

                total_boxes += 1

    print("Images:", total_images)
    print("Valid annotation rows:", total_boxes)
    print("Errors:", len(errors))
    for error in errors[:50]:
        print(error)

    if errors:
        raise RuntimeError("Dataset validation failed")

    print("Dataset validation passed!")
    return {"images": total_images, "boxes": total_boxes, "errors": 0}


def main() -> None:
    validate_dataset()


if __name__ == "__main__":
    main()
