"""CLEAR MOT, IDF1, and HOTA for one set of recordings.

Matching is Hungarian at a fixed IoU. Class is not used. The definitions
follow Bernardin and Stiefelhagen (MOTA, ID switches), Ristani et al. (IDF1),
and Luiten et al. (HOTA).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """IoU of xywh boxes. gt is (G, 4), pred is (P, 4)."""
    if len(gt) == 0 or len(pred) == 0:
        return np.zeros((len(gt), len(pred)), dtype=np.float64)
    gt_xyxy = _xywh_to_xyxy(gt)
    pred_xyxy = _xywh_to_xyxy(pred)
    area_g = np.maximum(gt[:, 2], 0) * np.maximum(gt[:, 3], 0)
    area_p = np.maximum(pred[:, 2], 0) * np.maximum(pred[:, 3], 0)
    left = np.maximum(gt_xyxy[:, None, 0], pred_xyxy[None, :, 0])
    top = np.maximum(gt_xyxy[:, None, 1], pred_xyxy[None, :, 1])
    right = np.minimum(gt_xyxy[:, None, 2], pred_xyxy[None, :, 2])
    bottom = np.minimum(gt_xyxy[:, None, 3], pred_xyxy[None, :, 3])
    inter = np.maximum(right - left, 0) * np.maximum(bottom - top, 0)
    union = area_g[:, None] + area_p[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def match_pairs(
    gt: np.ndarray, pred: np.ndarray, threshold: float
) -> list[tuple[int, int]]:
    """Index pairs with IoU at or above the threshold."""
    if len(gt) == 0 or len(pred) == 0:
        return []
    scores = iou_matrix(gt, pred)
    rows, cols = linear_sum_assignment(-scores)
    return [
        (int(row), int(col))
        for row, col in zip(rows, cols, strict=True)
        if scores[row, col] >= threshold
    ]


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = np.empty_like(boxes, dtype=np.float64)
    out[:, 0] = boxes[:, 0]
    out[:, 1] = boxes[:, 1]
    out[:, 2] = boxes[:, 0] + boxes[:, 2]
    out[:, 3] = boxes[:, 1] + boxes[:, 3]
    return out


@dataclass(frozen=True)
class Frame:
    gt_ids: np.ndarray
    gt_boxes: np.ndarray
    pred_ids: np.ndarray
    pred_boxes: np.ndarray


def mota_idf1(frames: list[Frame], threshold: float = 0.5) -> dict[str, float]:
    """MOTA and IDF1 at one IoU threshold."""
    gt_count = 0
    pred_count = 0
    fp = 0
    fn = 0
    switches = 0
    last_pred_for_gt: dict[int, int] = {}
    overlap: dict[tuple[int, int], int] = {}
    for frame in frames:
        gt_count += len(frame.gt_ids)
        pred_count += len(frame.pred_ids)
        pairs = match_pairs(frame.gt_boxes, frame.pred_boxes, threshold)
        matched_gt = {pair[0] for pair in pairs}
        matched_pred = {pair[1] for pair in pairs}
        fn += len(frame.gt_ids) - len(matched_gt)
        fp += len(frame.pred_ids) - len(matched_pred)
        for gt_index, pred_index in pairs:
            gt_id = int(frame.gt_ids[gt_index])
            pred_id = int(frame.pred_ids[pred_index])
            previous = last_pred_for_gt.get(gt_id)
            if previous is not None and previous != pred_id:
                switches += 1
            last_pred_for_gt[gt_id] = pred_id
            overlap[(gt_id, pred_id)] = overlap.get((gt_id, pred_id), 0) + 1
    idtp = _best_identity_overlap(overlap)
    denom = gt_count
    mota = 1.0 if denom == 0 and fp == 0 else 1.0 - (fp + fn + switches) / max(denom, 1)
    id_denom = 2 * idtp + (pred_count - idtp) + (gt_count - idtp)
    idf1 = 1.0 if id_denom == 0 else 2 * idtp / id_denom
    return {
        "mota": float(mota),
        "idf1": float(idf1),
        "gt": float(gt_count),
        "fp": float(fp),
        "fn": float(fn),
        "idsw": float(switches),
    }


def hota(frames: list[Frame]) -> float:
    """Mean HOTA over localization thresholds 0.05 through 0.95."""
    thresholds = [round(0.05 * step, 2) for step in range(1, 20)]
    scores = [_hota_at(frames, threshold) for threshold in thresholds]
    return float(np.mean(scores))


def _hota_at(frames: list[Frame], threshold: float) -> float:
    tp = 0
    fp = 0
    fn = 0
    together: dict[tuple[int, int], int] = {}
    pred_frames: dict[int, int] = {}
    gt_frames: dict[int, int] = {}
    for frame in frames:
        for gt_id in frame.gt_ids:
            key = int(gt_id)
            gt_frames[key] = gt_frames.get(key, 0) + 1
        for pred_id in frame.pred_ids:
            key = int(pred_id)
            pred_frames[key] = pred_frames.get(key, 0) + 1
        pairs = match_pairs(frame.gt_boxes, frame.pred_boxes, threshold)
        tp += len(pairs)
        fn += len(frame.gt_ids) - len(pairs)
        fp += len(frame.pred_ids) - len(pairs)
        for gt_index, pred_index in pairs:
            key = (int(frame.gt_ids[gt_index]), int(frame.pred_ids[pred_index]))
            together[key] = together.get(key, 0) + 1
    if tp == 0:
        return 0.0 if fp or fn else 1.0
    det_a = tp / (tp + fp + fn)
    associations = []
    for (gt_id, pred_id), tpa in together.items():
        fpa = pred_frames[pred_id] - tpa
        fna = gt_frames[gt_id] - tpa
        associations.append(tpa / (tpa + fpa + fna))
    ass_a = float(np.mean(associations))
    return float(np.sqrt(det_a * ass_a))


def _best_identity_overlap(overlap: dict[tuple[int, int], int]) -> int:
    if not overlap:
        return 0
    gt_ids = sorted({gt_id for gt_id, _pred_id in overlap})
    pred_ids = sorted({pred_id for _gt_id, pred_id in overlap})
    matrix = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
    gt_index = {gt_id: index for index, gt_id in enumerate(gt_ids)}
    pred_index = {pred_id: index for index, pred_id in enumerate(pred_ids)}
    for (gt_id, pred_id), count in overlap.items():
        matrix[gt_index[gt_id], pred_index[pred_id]] = count
    rows, cols = linear_sum_assignment(-matrix)
    return int(matrix[rows, cols].sum())
