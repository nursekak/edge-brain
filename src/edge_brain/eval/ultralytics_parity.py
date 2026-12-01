"""M1: the Ultralytics 8.4.223 detection metric, reproduced on captured boxes.

Sources: ultralytics/utils/metrics.py (`box_iou`, `_match_iou`, `compute_ap`,
`ap_per_class`, `smooth`) and ultralytics/engine/validator.py
(`match_predictions`). Boxes are in network-input space, as the validator
matches them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

# torch.linspace in float32, exactly as DetectionValidator.iouv
IOU_THRESHOLDS = torch.linspace(0.5, 0.95, 10).numpy()
AP_X = np.linspace(0, 1, 101)
CURVE_X = np.linspace(0, 1, 1000)


@dataclass
class ImageInput:
    gt_xyxy: np.ndarray
    gt_cls: np.ndarray
    pred_xyxy: np.ndarray
    conf: np.ndarray
    pred_cls: np.ndarray


def box_iou(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """IoU (G, D) in float32 with the same operation order as Ultralytics."""
    gt = np.asarray(gt, dtype=np.float32).reshape(-1, 4)
    pred = np.asarray(pred, dtype=np.float32).reshape(-1, 4)
    a1, a2 = gt[:, None, :2], gt[:, None, 2:]
    b1, b2 = pred[None, :, :2], pred[None, :, 2:]
    wh = np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), 0, None)
    inter = wh[..., 0] * wh[..., 1]
    wh1, wh2 = a2 - a1, b2 - b1
    union = (
        wh1[..., 0] * wh1[..., 1] + wh2[..., 0] * wh2[..., 1] - inter + np.float32(1e-7)
    )
    return inter / union


def match_image(
    image: ImageInput, thresholds: np.ndarray = IOU_THRESHOLDS
) -> np.ndarray:
    """Boolean TP matrix (D, T); detections must be in NMS (confidence) order."""
    n_pred = len(image.pred_cls)
    result = np.zeros((n_pred, len(thresholds)), dtype=bool)
    if len(image.gt_cls) == 0 or n_pred == 0:
        return result
    iou = box_iou(image.gt_xyxy, image.pred_xyxy)
    iou = iou * (image.gt_cls[:, None] == image.pred_cls[None, :])
    matched = np.zeros((iou.shape[0], len(thresholds)), dtype=bool)
    cols = np.arange(len(thresholds))
    for j in np.flatnonzero((iou >= thresholds.min()).any(0)):
        available = np.where(matched, 0, iou[:, j, None])
        k = available.argmax(0)
        hits = available[k, cols] >= thresholds
        result[j] = hits
        matched[k, cols] |= hits
    return result


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    np.maximum.accumulate(mpre[::-1], out=mpre[::-1])
    return float(mpre[1 + np.searchsorted(recall, AP_X)].mean())


def smooth(y: np.ndarray, f: float = 0.05) -> np.ndarray:
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")


def class_ap(
    tp: np.ndarray,
    conf: np.ndarray,
    pred_cls: np.ndarray,
    target_cls: np.ndarray,
    det_weight: np.ndarray | None = None,
    target_weight: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Per-class AP at each IoU threshold, as `ap_per_class`.

    Weights repeat whole images for the bootstrap; all ones reproduce Ultralytics.
    """
    if target_weight is None:
        classes = np.unique(target_cls)
        nt = np.array([(target_cls == c).sum() for c in classes], dtype=np.int64)
    else:
        classes = np.unique(target_cls[target_weight > 0])
        nt = np.array([target_weight[target_cls == c].sum() for c in classes])
    ap = np.zeros((len(classes), tp.shape[1]))
    p_curve = np.zeros((len(classes), CURVE_X.size))
    r_curve = np.zeros((len(classes), CURVE_X.size))
    order = np.argsort(pred_cls, kind="stable")
    starts = np.searchsorted(pred_cls, classes, sorter=order)
    ends = np.searchsorted(pred_cls, classes, side="right", sorter=order)
    for ci, (start, end) in enumerate(zip(starts, ends)):
        idx = order[start:end]
        if not idx.size:
            continue
        idx = idx[np.argsort(-conf[idx], kind="stable")]
        weight = None if det_weight is None else det_weight[idx]
        for j, correct in enumerate(tp[idx].T):
            if weight is None:
                if j == 0:
                    ranks = np.arange(1, correct.size + 1)
                    tpc = correct.cumsum()
                else:
                    ranks = np.flatnonzero(correct) + 1
                    tpc = np.arange(1, ranks.size + 1)
            else:
                cum_weight = weight.cumsum()
                if j == 0:
                    ranks, tpc = cum_weight, (weight * correct).cumsum()
                else:
                    ranks, tpc = cum_weight[correct], weight[correct].cumsum()
            recall, precision = tpc / nt[ci], tpc / ranks
            ap[ci, j] = compute_ap(recall, precision)
            if j == 0 and correct.size:
                neg_conf = -conf[idx]
                r_curve[ci] = np.interp(-CURVE_X, neg_conf, recall, left=0)
                p_curve[ci] = np.interp(-CURVE_X, neg_conf, precision, left=1)
    return {"classes": classes, "ap": ap, "p_curve": p_curve, "r_curve": r_curve}


def max_f1_confidence(result: dict[str, np.ndarray], eps: float = 1e-16) -> float:
    p, r = result["p_curve"], result["r_curve"]
    f1 = 2 * p * r / (p + r + eps)
    return float(CURVE_X[smooth(f1.mean(0), 0.1).argmax()])


def stack(images: list[ImageInput], tps: list[np.ndarray]) -> dict[str, np.ndarray]:
    return {
        "tp": np.concatenate(tps).reshape(-1, len(IOU_THRESHOLDS)),
        "conf": np.concatenate([image.conf for image in images]),
        "pred_cls": np.concatenate([image.pred_cls for image in images]),
        "target_cls": np.concatenate([image.gt_cls for image in images]),
        "pred_img": np.concatenate(
            [np.full(len(image.pred_cls), i) for i, image in enumerate(images)]
        ).astype(np.int64),
        "target_img": np.concatenate(
            [np.full(len(image.gt_cls), i) for i, image in enumerate(images)]
        ).astype(np.int64),
    }


def summarize(result: dict[str, np.ndarray]) -> dict[str, float]:
    ap = result["ap"]
    return {"map": float(ap.mean()), "map50": float(ap[:, 0].mean())}


def evaluate(
    images: list[ImageInput], tps: list[np.ndarray] | None = None
) -> dict[str, float]:
    tps = tps if tps is not None else [match_image(image) for image in images]
    data = stack(images, tps)
    result = class_ap(data["tp"], data["conf"], data["pred_cls"], data["target_cls"])
    return summarize(result)
