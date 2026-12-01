"""False positives and false negatives at one operating point.

Matching follows the COCO rules of M2 at IoU 0.5 over all areas: detections
in score order, same class, best IoU, last one on ties. Every unmatched
detection gets one type, checked in this order:

1. duplicate: a same-class GT with IoU >= 0.5 is already taken
2. class: a GT of another class has IoU >= 0.5
3. localization: the best same-class IoU is in [0.1, 0.5)
4. background: nothing above

Size bins use GT area in original pixels for FN and detection area for FP.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from edge_brain.eval import coco_eval, visdrone_eval

SIZE_BINS = (
    ("tiny", 0.0, 16.0**2),
    ("small", 16.0**2, 32.0**2),
    ("medium", 32.0**2, 96.0**2),
)
FP_TYPES = ("duplicate", "class", "localization", "background")


def size_bin(area: np.ndarray) -> np.ndarray:
    out = np.full(area.shape, "large", dtype=object)
    for name, lo, hi in reversed(SIZE_BINS):
        out[(area >= lo) & (area < hi)] = name
    return out


@dataclass
class Errors:
    fp_image: np.ndarray
    fp_box: np.ndarray
    fp_score: np.ndarray
    fp_category: np.ndarray
    fp_type: np.ndarray
    fp_dropped_by_visdrone: np.ndarray
    fn_image: np.ndarray
    fn_box: np.ndarray
    fn_category: np.ndarray
    gt_category: np.ndarray
    gt_bin: np.ndarray
    gt_matched: np.ndarray
    tp_count: int


def analyze(
    images: list[coco_eval.ImageInput],
    raw: list[visdrone_eval.ImageInput],
    conf_threshold: float,
) -> Errors:
    fp: dict[str, list] = {
        k: [] for k in ("image", "box", "score", "cat", "type", "drop")
    }
    fn: dict[str, list] = {k: [] for k in ("image", "box", "cat")}
    gt_cat, gt_bin, gt_hit = [], [], []
    tp_count = 0
    for index, (image, raw_image) in enumerate(zip(images, raw, strict=True)):
        keep = image.dt_score >= conf_threshold
        order = np.flatnonzero(keep)[
            np.argsort(-image.dt_score[keep], kind="mergesort")
        ]
        dt, score, dcat = (
            image.dt_ltwh[order],
            image.dt_score[order],
            image.dt_category[order],
        )
        gt, gcat = image.gt_ltwh, image.gt_category
        iou = (
            coco_eval.bbox_iou(dt, gt)
            if len(dt) and len(gt)
            else np.zeros((len(dt), len(gt)))
        )
        same = dcat[:, None] == gcat[None, :]
        taken = np.zeros(len(gt), dtype=bool)
        matched = np.zeros(len(dt), dtype=bool)
        for d in range(len(dt)):
            candidates = same[d] & ~taken & (iou[d] >= 0.5)
            if candidates.any():
                values = np.where(candidates, iou[d], -np.inf)
                g = len(gt) - 1 - int(np.argmax(values[::-1]))
                taken[g] = matched[d] = True
        tp_count += int(matched.sum())
        unmatched = np.flatnonzero(~matched)
        if len(unmatched):
            iou_u, same_u = iou[unmatched], same[unmatched]
            dup = (same_u & (iou_u >= 0.5)).any(axis=1)
            cls = (~same_u & (iou_u >= 0.5)).any(axis=1)
            best_same = (
                np.where(same_u, iou_u, 0).max(axis=1)
                if len(gt)
                else np.zeros(len(unmatched))
            )
            loc = best_same >= 0.1
            kind = np.where(
                dup,
                "duplicate",
                np.where(cls, "class", np.where(loc, "localization", "background")),
            )
            rows = np.column_stack((dt[unmatched], score[unmatched], dcat[unmatched]))
            regions = raw_image.gt[raw_image.gt[:, 5] == 0]
            probe = visdrone_eval.ImageInput(
                raw_image.name, raw_image.width, raw_image.height, regions, rows
            )
            dropped = ~visdrone_eval.region_keep_masks(probe)[1]
            fp["image"] += [index] * len(unmatched)
            fp["box"].append(dt[unmatched])
            fp["score"].append(score[unmatched])
            fp["cat"].append(dcat[unmatched])
            fp["type"].append(kind)
            fp["drop"].append(dropped)
        missed = np.flatnonzero(~taken)
        fn["image"] += [index] * len(missed)
        fn["box"].append(gt[missed])
        fn["cat"].append(gcat[missed])
        gt_cat.append(gcat)
        gt_bin.append(size_bin(gt[:, 2] * gt[:, 3]))
        gt_hit.append(taken)

    def cat(values, width=None):
        if not values:
            return np.zeros((0, width)) if width else np.zeros(0)
        return np.concatenate(values)

    return Errors(
        fp_image=np.asarray(fp["image"]),
        fp_box=cat(fp["box"], 4),
        fp_score=cat(fp["score"]),
        fp_category=cat(fp["cat"]).astype(int),
        fp_type=cat(fp["type"]),
        fp_dropped_by_visdrone=cat(fp["drop"]).astype(bool),
        fn_image=np.asarray(fn["image"]),
        fn_box=cat(fn["box"], 4),
        fn_category=cat(fn["cat"]).astype(int),
        gt_category=cat(gt_cat).astype(int),
        gt_bin=cat(gt_bin),
        gt_matched=cat(gt_hit).astype(bool),
        tp_count=tp_count,
    )


def crop_grid(
    image_paths: list[str],
    entries: list[tuple[int, np.ndarray, str]],
    color: tuple[int, int, int],
    columns: int = 8,
    tile: int = 128,
) -> np.ndarray:
    """Tiles of `entries` (image index, ltwh box, caption) with context around boxes."""
    rows = int(np.ceil(len(entries) / columns))
    grid = np.full((rows * (tile + 18), columns * tile, 3), 255, dtype=np.uint8)
    cache: dict[int, np.ndarray] = {}
    for n, (image_index, box, caption) in enumerate(entries):
        if image_index not in cache:
            cache[image_index] = cv2.imread(image_paths[image_index])
        frame = cache[image_index]
        x, y, w, h = box
        side = max(48.0, 3 * max(w, h))
        cx, cy = x + w / 2, y + h / 2
        x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        x1 = int(min(frame.shape[1], cx + side / 2))
        y1 = int(min(frame.shape[0], cy + side / 2))
        crop = frame[y0:y1, x0:x1].copy()
        scale = tile / max(crop.shape[:2])
        cv2.rectangle(
            crop,
            (int(x - x0), int(y - y0)),
            (int(x + w - x0), int(y + h - y0)),
            color,
            max(1, int(round(1 / scale))),
        )
        crop = cv2.resize(
            crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale))
        )
        r, c = divmod(n, columns)
        top, left = r * (tile + 18), c * tile
        grid[top : top + crop.shape[0], left : left + crop.shape[1]] = crop
        cv2.putText(
            grid,
            caption,
            (left + 2, top + tile + 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (0, 0, 0),
            1,
        )
    return grid
