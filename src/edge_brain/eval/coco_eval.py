"""M2: COCO-style evaluation with area ranges, following pycocotools 2.0.11.

Sources: pycocotools/cocoeval.py (`computeIoU`, `evaluateImg`, `accumulate`)
and maskApi.c (`bbIou`). Boxes are `[x, y, w, h]` in original-image pixels.
The matching loop is vectorized over IoU thresholds; the decision rules are
the ones in `evaluateImg`, including the last-wins tie rule.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

AREA_RANGES: dict[str, tuple[float, float]] = {
    "all": (0.0, 1e5**2),
    "tiny": (0.0, 16.0**2),
    "small": (16.0**2, 32.0**2),
    "medium": (32.0**2, 96.0**2),
    "large": (96.0**2, 1e5**2),
    "coco_small": (0.0, 32.0**2),
}
IOU_THRESHOLDS = np.linspace(
    0.5, 0.95, int(np.round((0.95 - 0.5) / 0.05)) + 1, endpoint=True
)
REC_THRESHOLDS = np.linspace(
    0.0, 1.00, int(np.round((1.00 - 0.0) / 0.01)) + 1, endpoint=True
)
CATEGORIES = tuple(range(1, 11))
MAX_DETS = (100, 500)


@dataclass
class ImageInput:
    gt_ltwh: np.ndarray
    gt_category: np.ndarray
    dt_ltwh: np.ndarray
    dt_score: np.ndarray
    dt_category: np.ndarray


def bbox_iou(dt: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """IoU (D, G) in float64 with the operation order of maskApi.c `bbIou`."""
    dx, dy, dw, dh = (dt[:, i, None] for i in range(4))
    gx, gy, gw, gh = (gt[None, :, i] for i in range(4))
    w = np.minimum(dw + dx, gw + gx) - np.maximum(dx, gx)
    h = np.minimum(dh + dy, gh + gy) - np.maximum(dy, gy)
    inter = w * h
    union = dw * dh + gw * gh - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = inter / union
    return np.where((w > 0) & (h > 0), iou, 0.0)


@dataclass
class ImageCategoryEval:
    scores: np.ndarray
    matched: np.ndarray
    ignored: np.ndarray
    gt_regular: int
    excluded_by_area: int


def evaluate_image(
    ious: np.ndarray,
    gt_area: np.ndarray,
    dt_area: np.ndarray,
    scores: np.ndarray,
    area: tuple,
) -> ImageCategoryEval:
    """`evaluateImg` for one image, category and area range; dets already sorted."""
    lo, hi = area
    n_thr, n_dt, n_gt = len(IOU_THRESHOLDS), len(scores), len(gt_area)
    gt_ignore_raw = (gt_area < lo) | (gt_area > hi)
    order = np.argsort(gt_ignore_raw, kind="mergesort")
    gt_ignore = gt_ignore_raw[order]
    matched = np.zeros((n_thr, n_dt), dtype=bool)
    ignored = np.zeros((n_thr, n_dt), dtype=bool)
    if n_dt and n_gt:
        ious = ious[:, order]
        gt_matched = np.zeros((n_thr, n_gt), dtype=bool)
        thresholds = np.minimum(IOU_THRESHOLDS, 1 - 1e-10)[:, None]
        rows = np.flatnonzero(ious.max(axis=1) >= thresholds.min())
        for d in rows:
            row = ious[d]
            available = ~gt_matched & (row[None, :] >= thresholds)
            regular = available & ~gt_ignore[None, :]
            use = np.where(
                regular.any(axis=1, keepdims=True), regular, available & gt_ignore
            )
            hit = use.any(axis=1)
            if not hit.any():
                continue
            values = np.where(use, row[None, :], -np.inf)
            best = n_gt - 1 - np.argmax(values[:, ::-1], axis=1)
            t = np.flatnonzero(hit)
            matched[t, d] = True
            gt_matched[t, best[t]] = True
            ignored[t, d] = gt_ignore[best[t]]
    out_of_range = (dt_area < lo) | (dt_area > hi)
    area_rule = ~matched & out_of_range[None, :]
    return ImageCategoryEval(
        scores=scores,
        matched=matched,
        ignored=ignored | area_rule,
        gt_regular=int((~gt_ignore_raw).sum()),
        excluded_by_area=int(area_rule[0].sum()),
    )


@dataclass
class Prepared:
    """Per (category, area) detections of all images in accumulate() order."""

    scores: np.ndarray
    image: np.ndarray
    rank: np.ndarray
    tp: np.ndarray
    fp: np.ndarray
    gt_regular: np.ndarray
    excluded_by_area: int


def prepare(
    images: list[ImageInput], max_det: int = max(MAX_DETS)
) -> dict[tuple, Prepared]:
    per_key: dict[tuple, list] = {}
    for image_index, image in enumerate(images):
        gt_area = image.gt_ltwh[:, 2] * image.gt_ltwh[:, 3]
        for category in CATEGORIES:
            gt_sel = image.gt_category == category
            dt_sel = np.flatnonzero(image.dt_category == category)
            if not gt_sel.any() and not dt_sel.size:
                continue
            dt_sel = dt_sel[np.argsort(-image.dt_score[dt_sel], kind="mergesort")][
                :max_det
            ]
            dt = image.dt_ltwh[dt_sel]
            gt = image.gt_ltwh[gt_sel]
            ious = (
                bbox_iou(dt, gt)
                if len(dt) and len(gt)
                else np.zeros((len(dt), len(gt)))
            )
            scores = image.dt_score[dt_sel]
            dt_area = dt[:, 2] * dt[:, 3]
            for area_name, area in AREA_RANGES.items():
                result = evaluate_image(ious, gt_area[gt_sel], dt_area, scores, area)
                per_key.setdefault((category, area_name), []).append(
                    (image_index, result)
                )
    prepared: dict[tuple, Prepared] = {}
    for key, entries in per_key.items():
        scores = np.concatenate([r.scores for _, r in entries])
        order = np.argsort(-scores, kind="mergesort")
        matched = np.concatenate([r.matched for _, r in entries], axis=1)[:, order]
        ignored = np.concatenate([r.ignored for _, r in entries], axis=1)[:, order]
        image_of = np.concatenate([np.full(len(r.scores), i) for i, r in entries])[
            order
        ]
        rank = np.concatenate([np.arange(len(r.scores)) for _, r in entries])[order]
        gt_regular = np.zeros(len(images))
        for image_index, r in entries:
            gt_regular[image_index] = r.gt_regular
        prepared[key] = Prepared(
            scores=scores[order],
            image=image_of,
            rank=rank,
            tp=matched & ~ignored,
            fp=~matched & ~ignored,
            gt_regular=gt_regular,
            excluded_by_area=sum(r.excluded_by_area for _, r in entries),
        )
    return prepared


def _precision_recall(
    tp: np.ndarray, fp: np.ndarray, npig: float
) -> tuple[np.ndarray, float]:
    tp_sum = np.cumsum(tp, dtype=np.float64)
    fp_sum = np.cumsum(fp, dtype=np.float64)
    nd = len(tp_sum)
    rc = tp_sum / npig
    pr = tp_sum / (fp_sum + tp_sum + np.spacing(1))
    recall = float(rc[-1]) if nd else 0.0
    q = np.zeros(len(REC_THRESHOLDS))
    if nd:
        pr = np.maximum.accumulate(pr[::-1])[::-1]
        inds = np.searchsorted(rc, REC_THRESHOLDS, side="left")
        valid = inds < nd
        q[valid] = pr[inds[valid]]
    return q, recall


@dataclass
class CocoResult:
    precision: np.ndarray  # (T, R, K, A, M), -1 where a category has no regular GT
    recall: np.ndarray  # (T, K, A, M)
    excluded: dict[str, int]

    def _select(self, array: np.ndarray, area: str, max_det: int) -> np.ndarray:
        a = list(AREA_RANGES).index(area)
        m = MAX_DETS.index(max_det)
        return array[..., a, m]

    def ap(
        self, area: str = "all", max_det: int = 500, iou: float | None = None
    ) -> float:
        s = self._select(self.precision, area, max_det)
        if iou is not None:
            s = s[[int(np.argmin(np.abs(IOU_THRESHOLDS - iou)))]]
        valid = s[s > -1]
        return float(valid.mean()) if valid.size else -1.0

    def ar(self, area: str = "all", max_det: int = 500) -> float:
        s = self._select(self.recall, area, max_det)
        valid = s[s > -1]
        return float(valid.mean()) if valid.size else -1.0

    def class_ap(self, area: str = "all", max_det: int = 500) -> np.ndarray:
        s = self._select(self.precision, area, max_det)
        out = s.mean(axis=(0, 1))
        out[(s <= -1).all(axis=(0, 1))] = -1.0
        return out

    def excluded_by_area(self, area: str) -> int:
        return self.excluded[area]


def accumulate(
    prepared: dict[tuple, Prepared],
    weights: np.ndarray | None = None,
    areas: tuple[str, ...] = tuple(AREA_RANGES),
    max_dets: tuple[int, ...] = MAX_DETS,
) -> CocoResult:
    n_thr, n_rec = len(IOU_THRESHOLDS), len(REC_THRESHOLDS)
    shape = (len(CATEGORIES), len(AREA_RANGES), len(MAX_DETS))
    precision = -np.ones((n_thr, n_rec, *shape))
    recall = -np.ones((n_thr, *shape))
    for (category, area_name), p in prepared.items():
        if area_name not in areas:
            continue
        k, a = CATEGORIES.index(category), list(AREA_RANGES).index(area_name)
        npig = p.gt_regular.sum() if weights is None else (p.gt_regular * weights).sum()
        if npig == 0:
            continue
        det_weight = None if weights is None else weights[p.image]
        for max_det in max_dets:
            m = MAX_DETS.index(max_det)
            keep = p.rank < max_det
            for t in range(n_thr):
                tp, fp = p.tp[t, keep], p.fp[t, keep]
                if det_weight is not None:
                    tp, fp = tp * det_weight[keep], fp * det_weight[keep]
                q, r = _precision_recall(tp, fp, npig)
                precision[t, :, k, a, m] = q
                recall[t, k, a, m] = r
    excluded = {
        area: sum(p.excluded_by_area for (c, a), p in prepared.items() if a == area)
        for area in AREA_RANGES
    }
    return CocoResult(precision=precision, recall=recall, excluded=excluded)


def evaluate(images: list[ImageInput]) -> CocoResult:
    return accumulate(prepare(images))
