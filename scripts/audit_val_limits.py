"""Audit the detection limits applied during baseline validation.

Measures what Ultralytics actually did rather than what the config says:
effective max_det, candidates before the max_nms cut, boxes that entered NMS,
images at the max_det cap, and NMS time-limit warnings. Writes the canonical
capture used by M1, M2 and M3.

Usage:
    python scripts/audit_val_limits.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", r"D:\dev-cache\ultralytics")

import numpy as np
import ultralytics

from edge_brain.data.dataset_yaml import resolved_data_yaml
from edge_brain.eval.capture import (
    detect_head_end2end,
    run_trainer_style_validation,
    run_validation,
    save_capture,
)
from edge_brain.eval.report import refuse_control_overwrite
from edge_brain.paths import EXPERIMENTS_DIR, PROJECT_ROOT

GRID = (100, 300, 301, 500, 902, 2000)
BASELINE_MAX_DET = 902
# Above the largest candidate count seen on val at 640 (6928), so NMS output is
# never cut. M2 and M3 then apply their own caps to the same predictions. At a
# larger imgsz the candidate count grows; pass a cap above it.
CANONICAL_MAX_DET = 10000
METRIC_KEYS = {
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "mAP50": "metrics/mAP50(B)",
    "mAP50_95": "metrics/mAP50-95(B)",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def results_csv_best(run: Path) -> dict:
    """Best epoch of this run by mAP50-95, read from its own results.csv."""
    with (run / "results.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    best = max(rows, key=lambda row: float(row["metrics/mAP50-95(B)"]))
    last = rows[-1]
    return {
        "epochs_logged": len(rows),
        "last_epoch": int(float(last["epoch"])),
        "last_time_s": float(last["time"]),
        "best_epoch": int(float(best["epoch"])),
        "precision": float(best["metrics/precision(B)"]),
        "recall": float(best["metrics/recall(B)"]),
        "mAP50": float(best["metrics/mAP50(B)"]),
        "mAP50_95": float(best["metrics/mAP50-95(B)"]),
    }


def summarize(requested: int, validator, stats: dict, warnings: int) -> dict:
    images = validator.images
    n_pred = np.array([record["n_pred"] for record in images])
    candidates = np.array([record["candidates"] for record in images])
    entered = np.array([record["entered_nms"] for record in images])
    labels = validator.dataloader.dataset.labels
    return {
        "requested_max_det": requested,
        "effective_max_det": validator.effective_max_det,
        "val_max_gt": max(len(label["cls"]) for label in labels),
        **{name: stats[key] for name, key in METRIC_KEYS.items()},
        "max_preds_per_image": int(n_pred.max()),
        "images_at_cap": int((n_pred >= validator.effective_max_det).sum()),
        "max_candidates_before_truncation": int(candidates.max()),
        "max_entered_nms": int(entered.max()),
        "images_truncated_by_max_nms": int(
            ((entered >= 0) & (entered < candidates)).sum()
        ),
        "images_skipped_by_time_limit": int((entered < 0).sum()),
        "nms_time_limit_warnings": warnings,
        "images": len(images),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        default=EXPERIMENTS_DIR / "detection" / "visdrone_yolo11n_baseline",
    )
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "docs" / "baseline")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--canonical-max-det", type=int, default=CANONICAL_MAX_DET)
    args = parser.parse_args()
    args.run = args.run.resolve()
    refuse_control_overwrite(
        args.run,
        args.out,
        EXPERIMENTS_DIR / "detection" / "visdrone_yolo11n_baseline",
        PROJECT_ROOT / "docs" / "baseline",
    )

    weights = (args.run / "weights" / "best.pt").resolve()
    data_yaml = resolved_data_yaml()
    work = args.run / "eval"
    rows = []
    canonical = None
    for requested in (*GRID, args.canonical_max_det):
        keep = requested == args.canonical_max_det
        validator, stats, warnings = run_validation(
            weights,
            data_yaml,
            work / "val_tmp",
            max_det=requested,
            keep_predictions=keep,
            imgsz=args.imgsz,
        )
        rows.append(summarize(requested, validator, stats, warnings))
        print(rows[-1])
        if keep:
            canonical = (validator, stats, warnings)

    _, control_stats, _ = run_validation(
        weights,
        data_yaml,
        work / "val_tmp",
        max_det=args.canonical_max_det,
        hooks=False,
        imgsz=args.imgsz,
    )
    hooked_stats = canonical[1]
    hooks_neutral = all(
        control_stats[key] == hooked_stats[key] for key in METRIC_KEYS.values()
    )

    trainer_stats = run_trainer_style_validation(
        weights, data_yaml, work / "val_tmp", max_det=BASELINE_MAX_DET, imgsz=args.imgsz
    )
    by_max_det = {row["requested_max_det"]: row for row in rows}
    baseline_row, canonical_row = (
        by_max_det[BASELINE_MAX_DET],
        by_max_det[args.canonical_max_det],
    )
    if canonical_row["images_at_cap"]:
        raise SystemExit(
            "canonical max_det still cuts NMS output; raise --canonical-max-det"
        )
    truncation_free = (
        baseline_row["images_at_cap"] == 0
        and baseline_row["images_truncated_by_max_nms"] == 0
        and baseline_row["nms_time_limit_warnings"] == 0
        and baseline_row["mAP50_95"] == canonical_row["mAP50_95"]
    )

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "max_det_sensitivity.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    validator = canonical[0]
    facts = {
        "ultralytics": ultralytics.__version__,
        "weights": str(weights.relative_to(PROJECT_ROOT)),
        "weights_sha256": sha256(weights),
        "checkpoint_head": detect_head_end2end(weights),
        "validator_end2end": validator.end2end_flag,
        "settings": {
            "imgsz": args.imgsz,
            "batch": 8,
            "quantize": 16,
            "conf": float(validator.args.conf),
            "iou": float(validator.args.iou),
            "max_det": args.canonical_max_det,
            "max_nms": 30000,
            "rect": True,
        },
        "baseline_max_det": BASELINE_MAX_DET,
        "baseline_truncation_free": truncation_free,
        "hooks_change_metrics": not hooks_neutral,
        "control_without_hooks": {
            name: control_stats[key] for name, key in METRIC_KEYS.items()
        },
        "with_hooks": {name: hooked_stats[key] for name, key in METRIC_KEYS.items()},
        "trainer_style": {
            name: trainer_stats[key] for name, key in METRIC_KEYS.items()
        },
        "results_csv_best": results_csv_best(args.run),
    }
    (args.out / "max_det_audit.json").write_text(
        json.dumps(facts, indent=2), encoding="utf-8"
    )
    print(json.dumps(facts, indent=2))

    box = validator.metrics.box
    meta = {
        **facts,
        "names": {int(k): v for k, v in validator.names.items()},
        "validator_results": {
            name: hooked_stats[key] for name, key in METRIC_KEYS.items()
        },
        "validator_all_ap": np.asarray(box.all_ap).tolist(),
        "validator_ap_class_index": np.asarray(box.ap_class_index).tolist(),
        "nms_time_limit_warnings": canonical[2],
    }
    save_capture(work / "val_capture.npz", validator, meta)
    print("capture:", work / "val_capture.npz")


if __name__ == "__main__":
    main()
