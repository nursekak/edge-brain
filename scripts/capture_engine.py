"""Uncut val capture through a static TensorRT engine.

The validator takes batch and input shape from the engine. NMS, conf and
max_det stay in CaptureValidator. The run stops if any image hits max_det.

Usage:
    python scripts/capture_engine.py --engine <best.engine> --max-det 10000
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", r"D:\dev-cache\ultralytics")

import numpy as np

from edge_brain.data.dataset_yaml import resolved_data_yaml
from edge_brain.eval.capture import run_validation, save_capture
from edge_brain.paths import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--max-det", type=int, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    engine = args.engine.resolve()
    run = engine.parents[1]
    work = run / "eval"

    validator, stats, warnings = run_validation(
        engine,
        resolved_data_yaml(),
        work / "val_tmp",
        max_det=args.max_det,
        imgsz=args.imgsz,
        quantize=None,
    )
    images = validator.images
    shapes = sorted({tuple(row["input_shape"]) for row in images})
    n_pred = np.array([row["n_pred"] for row in images])
    at_cap = int((n_pred >= validator.effective_max_det).sum())
    print(
        "images",
        len(images),
        "shapes",
        shapes,
        "end2end",
        validator.end2end_flag,
        "images_at_cap",
        at_cap,
        "max_n_pred",
        int(n_pred.max()),
        "map",
        stats.get("metrics/mAP50-95(B)"),
    )
    if at_cap:
        raise SystemExit("max_det cuts NMS output; the capture is not uncut")
    if warnings:
        raise SystemExit(f"NMS time limit fired {warnings} times")
    if len(shapes) != 1:
        raise SystemExit(f"val produced more than one input shape: {shapes}")

    box = validator.metrics.box
    meta = {
        "weights": str(engine.relative_to(PROJECT_ROOT)),
        "validator_end2end": validator.end2end_flag,
        "validator_results": {
            "precision": stats["metrics/precision(B)"],
            "recall": stats["metrics/recall(B)"],
            "mAP50": stats["metrics/mAP50(B)"],
            "mAP50_95": stats["metrics/mAP50-95(B)"],
        },
        "validator_all_ap": np.asarray(box.all_ap).tolist(),
        "validator_ap_class_index": np.asarray(box.ap_class_index).tolist(),
        "settings": {
            "imgsz": list(shapes[0]),
            "batch": int(validator.args.batch),
            "quantize": validator.args.quantize,
            "conf": float(validator.args.conf),
            "iou": float(validator.args.iou),
            "max_det": int(validator.effective_max_det),
            "max_nms": 30000,
            "rect": bool(validator.args.rect),
            "nms_in_graph": False,
        },
        "images_at_cap": at_cap,
        "nms_time_limit_warnings": warnings,
        "names": {int(k): v for k, v in validator.names.items()},
    }
    save_capture(work / "val_capture.npz", validator, meta)
    print("capture:", work / "val_capture.npz")


if __name__ == "__main__":
    main()
