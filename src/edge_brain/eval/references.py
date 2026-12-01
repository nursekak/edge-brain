"""pycocotools as the M2 reference. Used by tests and the parity check only."""

from __future__ import annotations

import contextlib
import io

import numpy as np

from edge_brain.eval import coco_eval


def pycocotools_eval(
    images: list[coco_eval.ImageInput], sizes: list[tuple[int, int]]
) -> tuple[np.ndarray, np.ndarray]:
    """Return pycocotools precision (T, R, K, A, M) and recall (T, K, A, M).

    Image ids follow list order, so ties rank the same way as in coco_eval.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt_anns, dt_anns, entries = [], [], []
    for image_id, (image, (width, height)) in enumerate(zip(images, sizes), start=1):
        entries.append({"id": image_id, "width": width, "height": height})
        for box, category in zip(image.gt_ltwh, image.gt_category):
            gt_anns.append(
                {
                    "id": len(gt_anns) + 1,
                    "image_id": image_id,
                    "category_id": int(category),
                    "bbox": [float(v) for v in box],
                    "area": float(box[2] * box[3]),
                    "iscrowd": 0,
                }
            )
        for box, score, category in zip(
            image.dt_ltwh, image.dt_score, image.dt_category
        ):
            dt_anns.append(
                {
                    "image_id": image_id,
                    "category_id": int(category),
                    "bbox": [float(v) for v in box],
                    "score": float(score),
                }
            )
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = {
            "images": entries,
            "annotations": gt_anns,
            "categories": [{"id": c} for c in coco_eval.CATEGORIES],
        }
        gt.createIndex()
        evaluator = COCOeval(gt, gt.loadRes(dt_anns), "bbox")
        evaluator.params.areaRng = [list(r) for r in coco_eval.AREA_RANGES.values()]
        evaluator.params.areaRngLbl = list(coco_eval.AREA_RANGES)
        evaluator.params.maxDets = list(coco_eval.MAX_DETS)
        evaluator.evaluate()
        evaluator.accumulate()
    return evaluator.eval["precision"], evaluator.eval["recall"]
