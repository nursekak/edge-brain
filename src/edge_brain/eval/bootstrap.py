"""Paired image bootstrap over the validation split.

Resampling only reweights whole images: matching is per image, so it is done
once and reused. The same seed and image order give the same weights for any
model, which makes differences between two models paired.

Weighted accumulation puts copies of an image at one position in the ranking
instead of interleaving them by score ties. That approximation is used for
intervals only; point estimates always use unit weights.
"""

from __future__ import annotations

import numpy as np

from edge_brain.eval import coco_eval, visdrone_eval

SEED = 20261201
N_BOOT = 1000


def resample_weights(
    n_images: int, n_boot: int = N_BOOT, seed: int = SEED
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    weights = np.empty((n_boot, n_images))
    for b in range(n_boot):
        weights[b] = np.bincount(
            rng.integers(0, n_images, n_images), minlength=n_images
        )
    return weights


COCO_AREAS = ("all", "tiny", "small", "medium", "large", "coco_small")


def coco_metrics(result: coco_eval.CocoResult) -> dict[str, float]:
    metrics = {f"m2_ap_{area}": result.ap(area, max_det=500) for area in COCO_AREAS}
    metrics["m2_ap50_all"] = result.ap("all", max_det=500, iou=0.5)
    metrics["m2_ar_tiny"] = result.ar("tiny", max_det=500)
    return metrics


def sample(
    coco_prepared: dict,
    visdrone_prepared: tuple,
    weights: np.ndarray,
) -> dict[str, np.ndarray]:
    samples: dict[str, list[float]] = {}
    for w in weights:
        result = coco_eval.accumulate(coco_prepared, weights=w, max_dets=(500,))
        values = coco_metrics(result)
        values["m3_ap_all"] = visdrone_eval.accumulate(*visdrone_prepared, weights=w)[
            "AP_all"
        ]
        for key, value in values.items():
            samples.setdefault(key, []).append(value)
    return {key: np.asarray(value) for key, value in samples.items()}


def percentile_interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    alpha = (1 - level) / 2
    return float(np.quantile(values, alpha)), float(np.quantile(values, 1 - alpha))


def paired_difference(
    a: np.ndarray, b: np.ndarray, level: float = 0.95
) -> dict[str, float]:
    """Interval for b - a on the same resamples."""
    low, high = percentile_interval(b - a, level)
    if low > 0:
        verdict = "increase"
    elif high < 0:
        verdict = "decrease"
    else:
        verdict = "within noise"
    return {"mean": float((b - a).mean()), "low": low, "high": high, "verdict": verdict}
