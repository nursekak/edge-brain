"""Turn a synthetic case into the input of each metric and of each reference."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from edge_brain.eval import coco_eval, ultralytics_parity, visdrone_eval
from edge_brain.eval.references import pycocotools_eval
from tests.eval.cases import Case, Image

EVAL_CATEGORIES = range(1, 11)


def _clipped_gt(image: Image) -> list[tuple[float, float, float, float, int]]:
    boxes = []
    for left, top, width, height, _score, category in image.gt:
        if category not in EVAL_CATEGORIES:
            continue
        x1, y1 = max(0, left), max(0, top)
        x2, y2 = min(image.width, left + width), min(image.height, top + height)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2 - x1, y2 - y1, category))
    return boxes


def m1_images(case: Case) -> list[ultralytics_parity.ImageInput]:
    images = []
    for image in case.images:
        gt = _clipped_gt(image)
        dets = sorted(image.det, key=lambda row: -row[4])
        images.append(
            ultralytics_parity.ImageInput(
                gt_xyxy=np.array(
                    [(x, y, x + w, y + h) for x, y, w, h, _ in gt], dtype=np.float32
                ).reshape(-1, 4),
                gt_cls=np.array([c - 1 for *_, c in gt], dtype=np.int64),
                pred_xyxy=np.array(
                    [(x, y, x + w, y + h) for x, y, w, h, _, _ in dets],
                    dtype=np.float32,
                ).reshape(-1, 4),
                conf=np.array([row[4] for row in dets], dtype=np.float32),
                pred_cls=np.array([row[5] - 1 for row in dets], dtype=np.int64),
            )
        )
    return images


def m2_images(case: Case) -> list[coco_eval.ImageInput]:
    images = []
    for image in case.images:
        gt = _clipped_gt(image)
        images.append(
            coco_eval.ImageInput(
                gt_ltwh=np.array([g[:4] for g in gt], dtype=np.float64).reshape(-1, 4),
                gt_category=np.array([g[4] for g in gt], dtype=np.int64),
                dt_ltwh=np.array([d[:4] for d in image.det], dtype=np.float64).reshape(
                    -1, 4
                ),
                dt_score=np.array([d[4] for d in image.det], dtype=np.float64),
                dt_category=np.array([d[5] for d in image.det], dtype=np.int64),
            )
        )
    return images


def pycocotools_ap(
    case: Case, area: str, max_det: int = 500, iou: float | None = None
) -> float:
    precision, recall = pycocotools_eval(
        m2_images(case), [(image.width, image.height) for image in case.images]
    )
    result = coco_eval.CocoResult(precision=precision, recall=recall, excluded={})
    return result.ap(area, max_det=max_det, iou=iou)


def write_toolkit_inputs(case: Case, root: Path) -> tuple[Path, Path]:
    dataset, results = root / "dataset", root / "results"
    for folder in (dataset / "annotations", dataset / "images", results):
        folder.mkdir(parents=True, exist_ok=True)
    for image in case.images:
        cv2.imwrite(
            str(dataset / "images" / f"{image.name}.jpg"),
            np.zeros((image.height, image.width, 3), dtype=np.uint8),
        )
        gt_lines = [",".join(map(str, (*row, 0, 0))) for row in image.gt]
        (dataset / "annotations" / f"{image.name}.txt").write_text(
            "\n".join(gt_lines), encoding="utf-8"
        )
        (results / f"{image.name}.txt").write_text(
            visdrone_eval.format_detection_rows(
                np.array([d[:4] for d in image.det], dtype=np.float64).reshape(-1, 4),
                np.array([d[4] for d in image.det], dtype=np.float64),
                np.array([d[5] for d in image.det], dtype=np.int64),
            ),
            encoding="utf-8",
        )
    return dataset, results
