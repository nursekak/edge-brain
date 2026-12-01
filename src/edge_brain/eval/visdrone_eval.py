"""M3: port of the official VisDrone2018-DET MATLAB toolkit.

Sources, commit 005445782213e20cb91bc50a597db3dd949e749a of
github.com/VisDrone/VisDrone2018-DET-toolkit: saveAnnoRes.m,
dropObjectsInIgr.m, createIntImg.m, calcAccuracy.m, evalRes.m, compOas.m,
VOCap.m. MATLAB indices are 1-based; the port keeps them 1-based until the
final array lookup. Results are in percent, like the toolkit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

THRESHOLDS = np.array([0.5 + 0.05 * i for i in range(10)])
MAX_DETS = (1, 10, 100, 500)
CLASSES = tuple(range(1, 11))


@dataclass
class ImageInput:
    name: str
    width: int
    height: int
    gt: np.ndarray  # (N, 8) VisDrone rows
    det: np.ndarray  # (M, >=6) rows in file order


def matlab_round(values: np.ndarray) -> np.ndarray:
    """MATLAB `round`: halves go away from zero (numpy rounds half to even)."""
    return np.sign(values) * np.floor(np.abs(values) + 0.5)


def _kept_outside_regions(
    boxes: np.ndarray, integral: np.ndarray, height: int, width: int
):
    if not len(boxes):
        return np.zeros(0, dtype=bool)
    pos = np.maximum(1, matlab_round(boxes[:, :4])).astype(np.int64)
    x = np.clip(pos[:, 0], 1, width)
    y = np.clip(pos[:, 1], 1, height)
    w, h = pos[:, 2], pos[:, 3]
    right = np.minimum(width, x + w)
    bottom = np.maximum(1, np.minimum(height, y + h))
    tl = integral[y - 1, x - 1]
    tr = integral[y - 1, right - 1]
    bl = integral[bottom - 1, x - 1]
    br = integral[bottom - 1, right - 1]
    return (tl + br - tr - bl) / (h * w) < 0.5


def region_keep_masks(image: ImageInput) -> tuple[np.ndarray, np.ndarray]:
    """dropObjectsInIgr.m keep masks for non-region GT rows and for detections."""
    gt, det = image.gt, image.det
    objects = gt[gt[:, 5] != 0]
    regions = np.maximum(1, gt[gt[:, 5] == 0, :4])
    if not len(regions):
        return np.ones(len(objects), dtype=bool), np.ones(len(det), dtype=bool)
    if not np.all(regions == np.round(regions)):
        raise ValueError(
            f"{image.name}: non-integer ignored region breaks MATLAB indexing"
        )
    mask = np.zeros((image.height, image.width))
    for x, y, w, h in regions.astype(np.int64):
        mask[y - 1 : min(image.height, y + h), x - 1 : min(image.width, x + w)] = 1
    integral = mask.cumsum(axis=0).cumsum(axis=1)
    return (
        _kept_outside_regions(objects, integral, image.height, image.width),
        _kept_outside_regions(det, integral, image.height, image.width),
    )


def drop_objects_in_ignored(image: ImageInput) -> tuple[np.ndarray, np.ndarray]:
    """dropObjectsInIgr.m: remove boxes at least half inside category-0 regions."""
    keep_gt, keep_det = region_keep_masks(image)
    return image.gt[image.gt[:, 5] != 0][keep_gt], image.det[keep_det]


def prepare_image(image: ImageInput) -> tuple[np.ndarray, np.ndarray]:
    """saveAnnoRes.m: drop, then turn the GT score column into an ignore flag."""
    gt, det = drop_objects_in_ignored(image)
    gt = gt.copy()
    score = gt[:, 4].copy()
    gt[score == 0, 4] = 1
    gt[score == 1, 4] = 0
    return gt, det


def comp_oas(dt: np.ndarray, gt: np.ndarray, ignore: np.ndarray) -> np.ndarray:
    """compOas.m: IoU, or intersection over detection area for ignored GT."""
    de = dt[:, :2] + dt[:, 2:4]
    ge = gt[:, :2] + gt[:, 2:4]
    da = dt[:, 2] * dt[:, 3]
    ga = gt[:, 2] * gt[:, 3]
    w = np.minimum(de[:, None, 0], ge[None, :, 0]) - np.maximum(
        dt[:, None, 0], gt[None, :, 0]
    )
    h = np.minimum(de[:, None, 1], ge[None, :, 1]) - np.maximum(
        dt[:, None, 1], gt[None, :, 1]
    )
    t = w * h
    u = np.where(ignore[None, :], da[:, None], da[:, None] + ga[None, :] - t)
    with np.errstate(divide="ignore", invalid="ignore"):
        oa = t / u
    return np.where((w > 0) & (h > 0), oa, 0.0)


def eval_res(gt0: np.ndarray, dt0: np.ndarray, thresholds: np.ndarray = THRESHOLDS):
    """evalRes.m for every threshold at once.

    Returns GT flags (T, G) with -1 ignore / 0 FN / 1 TP, detection flags
    (T, D) with -1 ignore / 0 FP / 1 TP, and detection scores, all in the
    toolkit's sorted order.
    """
    dt0 = dt0[np.argsort(-dt0[:, 4], kind="stable")]
    gt0 = gt0[np.argsort(gt0[:, 4], kind="stable")]
    n_thr, n_dt, n_gt = len(thresholds), len(dt0), len(gt0)
    ignore = gt0[:, 4] == 1
    gt_flag = np.tile(np.where(ignore, -1, 0), (n_thr, 1))
    dt_flag = np.zeros((n_thr, n_dt), dtype=np.int8)
    if n_dt and n_gt:
        oa = comp_oas(dt0[:, :4], gt0[:, :4], ignore)
        thr = thresholds[:, None]
        for d in np.flatnonzero(oa.max(axis=1) >= thresholds.min()):
            row = oa[d][None, :]
            regular = (gt_flag == 0) & (row >= thr)
            has_regular = regular.any(axis=1)
            values = np.where(regular, row, -np.inf)
            best = n_gt - 1 - np.argmax(values[:, ::-1], axis=1)
            on_ignore = ~has_regular & ((gt_flag == -1) & (row >= thr)).any(axis=1)
            t = np.flatnonzero(has_regular)
            gt_flag[t, best[t]] = 1
            dt_flag[t, d] = 1
            dt_flag[on_ignore, d] = -1
    return gt_flag, dt_flag, dt0[:, 4]


def voc_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    """VOCap.m: all-point interpolated AP."""
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.flatnonzero(mrec[1:] != mrec[:-1]) + 1
    return float(np.sum((mrec[i] - mrec[i - 1]) * mpre[i]))


@dataclass
class ClassMatches:
    """One class: per (threshold, maxDets) arrays ordered as calcAccuracy ranks them."""

    gt_count: np.ndarray  # (images,) GT rows of the class per image
    det_image: dict[int, np.ndarray]
    det_flag: dict[int, np.ndarray]  # maxDets -> (T, D)


def prepare(images: list[ImageInput]) -> tuple[dict[int, ClassMatches], np.ndarray]:
    prepared = [prepare_image(image) for image in images]
    image_has_class = np.zeros((len(CLASSES), len(images)), dtype=bool)
    matches: dict[int, ClassMatches] = {}
    for ci, cls in enumerate(CLASSES):
        gt_count = np.zeros(len(images))
        per_md: dict[int, list] = {md: [] for md in MAX_DETS}
        for i, (gt, det) in enumerate(prepared):
            gt0 = gt[gt[:, 5] == cls, :5]
            image_has_class[ci, i] = len(gt0) > 0
            gt_count[i] = len(gt0)
            for md in MAX_DETS:
                head = det[: min(len(det), md)]
                dt0 = head[head[:, 5] == cls, :5]
                _, dt_flag, scores = eval_res(gt0, dt0)
                per_md[md].append((i, scores, dt_flag))
        det_image, det_flag = {}, {}
        for md, entries in per_md.items():
            scores = np.concatenate([s for _, s, _ in entries])
            order = np.argsort(-scores, kind="stable")
            det_image[md] = np.concatenate([np.full(len(s), i) for i, s, _ in entries])[
                order
            ]
            det_flag[md] = np.concatenate([f for _, _, f in entries], axis=1)[:, order]
        matches[cls] = ClassMatches(
            gt_count=gt_count, det_image=det_image, det_flag=det_flag
        )
    return matches, image_has_class


def accumulate(
    matches: dict[int, ClassMatches],
    image_has_class: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """calcAccuracy.m, with optional whole-image weights for the bootstrap."""
    n_images = image_has_class.shape[1]
    w = np.ones(n_images) if weights is None else weights
    ap = np.zeros((len(CLASSES), len(THRESHOLDS)))
    ar = np.zeros((len(CLASSES), len(THRESHOLDS), len(MAX_DETS)))
    for ci, cls in enumerate(CLASSES):
        m = matches[cls]
        n_gt = max(1.0, float((m.gt_count * w).sum()))
        for y, md in enumerate(MAX_DETS):
            det_w = w[m.det_image[md]]
            for x in range(len(THRESHOLDS)):
                flag = m.det_flag[md][x]
                tp = np.cumsum((flag == 1) * det_w)
                rec = tp / n_gt
                if rec.size:
                    ar[ci, x, y] = rec.max() * 100
                if md == MAX_DETS[-1]:
                    fp = np.cumsum((flag == 0) * det_w)
                    prec = tp / np.maximum(1, fp + tp)
                    ap[ci, x] = voc_ap(rec, prec) * 100
    class_weight = (image_has_class * w[None, :]).sum(axis=1)
    total = class_weight.sum()

    def weighted(values: np.ndarray) -> float:
        return float((class_weight * values).sum() / total) if total else float("nan")

    return {
        "AP_all": weighted(ap.mean(axis=1)),
        "AP_50": weighted(ap[:, 0]),
        "AP_75": weighted(ap[:, 5]),
        **{
            f"AR_{md}": weighted(ar[:, :, y].mean(axis=1))
            for y, md in enumerate(MAX_DETS)
        },
        "class_ap": {cls: float(ap[ci].mean()) for ci, cls in enumerate(CLASSES)},
        "class_images": {
            cls: float(class_weight[ci]) for ci, cls in enumerate(CLASSES)
        },
    }


def evaluate(images: list[ImageInput]) -> dict[str, float]:
    return accumulate(*prepare(images))


def read_rows(path: Path, columns: int = 8) -> np.ndarray:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip().rstrip(",")
        if line:
            rows.append([float(v) for v in line.split(",")])
    return np.array(rows, dtype=np.float64).reshape(-1, columns)


def format_detection_rows(
    ltwh: np.ndarray, score: np.ndarray, category: np.ndarray
) -> str:
    return "\n".join(
        f"{left:.4f},{top:.4f},{w:.4f},{h:.4f},{s:.6f},{int(c)},-1,-1"
        for (left, top, w, h), s, c in zip(ltwh, score, category)
    )


def load_toolkit_inputs(dataset: Path, results: Path) -> list[ImageInput]:
    """Read the files the toolkit reads, in findImageList order."""
    images = []
    for annotation in sorted((dataset / "annotations").glob("*.txt")):
        with PILImage.open(dataset / "images" / f"{annotation.stem}.jpg") as frame:
            width, height = frame.size
        images.append(
            ImageInput(
                name=annotation.stem,
                width=width,
                height=height,
                gt=read_rows(annotation),
                det=read_rows(results / annotation.name),
            )
        )
    return images
