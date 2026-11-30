"""Convert VisDrone-DET annotations to YOLO txt labels.

Original VisDrone row:
    bbox_left, bbox_top, bbox_width, bbox_height, score, category, truncation, occlusion

YOLO row (normalized to image size):
    class_id x_center y_center width height

Engineering choices:
- Keep images that have zero valid objects. Empty scenes are real data.
- Clip boxes to image bounds instead of dropping slightly overflowing ones.
- Skip category 0 (ignored) and 11 (others).
- Never modify raw images or original splits.
- No augmentations here. Baseline dataset stays clean.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
from tqdm import tqdm

from edge_brain.data.constants import RAW_SPLIT_DIRS, SPLITS, VISDRONE_TO_YOLO
from edge_brain.paths import PROCESSED_YOLO, RAW_VISDRONE


def convert_annotation(
    annotation_path: Path,
    image_width: int,
    image_height: int,
) -> list[str]:
    labels: list[str] = []

    with annotation_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            # Official DET files end each row with a trailing comma.
            raw = line.strip().strip(",")
            if not raw:
                continue
            values = raw.split(",")
            if len(values) != 8:
                raise ValueError(
                    f"Invalid annotation: {annotation_path}:{line_number}"
                )

            x, y, w, h, _score, category, _truncation, _occlusion = map(
                int, values
            )

            if category not in VISDRONE_TO_YOLO:
                continue
            if w <= 0 or h <= 0:
                continue

            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(image_width, x + w)
            y2 = min(image_height, y + h)

            clipped_w = x2 - x1
            clipped_h = y2 - y1
            if clipped_w <= 0 or clipped_h <= 0:
                continue

            x_center = (x1 + x2) / 2 / image_width
            y_center = (y1 + y2) / 2 / image_height
            width = clipped_w / image_width
            height = clipped_h / image_height
            class_id = VISDRONE_TO_YOLO[category]

            labels.append(
                f"{class_id} {x_center:.8f} {y_center:.8f} {width:.8f} {height:.8f}"
            )

    return labels


def convert_split(
    dataset_root: Path,
    split_name: str,
    output_root: Path,
) -> int:
    source_dir = dataset_root / RAW_SPLIT_DIRS[split_name]
    image_dir = source_dir / "images"
    annotation_dir = source_dir / "annotations"

    output_images = output_root / "images" / split_name
    output_labels = output_root / "labels" / split_name
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    images = sorted(image_dir.glob("*.jpg"))
    if not images:
        raise RuntimeError(f"No images found in {image_dir}")

    converted = 0
    for image_path in tqdm(images, desc=f"Converting {split_name}"):
        annotation_path = annotation_dir / f"{image_path.stem}.txt"
        if not annotation_path.exists():
            raise FileNotFoundError(annotation_path)

        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")

        height, width = image.shape[:2]
        labels = convert_annotation(annotation_path, width, height)

        shutil.copy2(image_path, output_images / image_path.name)
        (output_labels / f"{image_path.stem}.txt").write_text(
            "\n".join(labels),
            encoding="utf-8",
        )
        converted += 1

    print(f"{split_name}: converted {converted} images")
    return converted


def convert_visdrone(
    dataset_root: Path | None = None,
    output_root: Path | None = None,
) -> None:
    dataset_root = dataset_root or RAW_VISDRONE
    output_root = output_root or PROCESSED_YOLO
    for split in SPLITS:
        convert_split(dataset_root, split, output_root)


def main() -> None:
    convert_visdrone()


if __name__ == "__main__":
    main()
