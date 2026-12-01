"""Inference cost on this GPU: batch 1, fp16, per-stage latency, peak VRAM.

Stage times are Ultralytics' own `Results.speed` (CUDA-synchronized). Wall
time per call also includes JPEG decode and Python overhead. Settings are
predict defaults for deployment (conf 0.25, iou 0.7, max_det 300), not the
validation thresholds.

Usage:
    python scripts/benchmark_inference.py
    python scripts/benchmark_inference.py --weights <best.pt> --imgsz 960 --name <run>
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", r"D:\dev-cache\ultralytics")

import numpy as np
import torch
from ultralytics import YOLO

from edge_brain.eval.report import write_json
from edge_brain.paths import EXPERIMENTS_DIR, PROCESSED_YOLO, PROJECT_ROOT

WARMUP = 50
PASSES = 2


def percentiles(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        default=EXPERIMENTS_DIR
        / "detection"
        / "visdrone_yolo11n_baseline"
        / "weights"
        / "best.pt",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--name", default="visdrone_yolo11n_baseline")
    parser.add_argument(
        "--out", type=Path, default=PROJECT_ROOT / "docs" / "experiments"
    )
    args = parser.parse_args()
    args.weights = args.weights.resolve()

    images = sorted(str(p) for p in (PROCESSED_YOLO / "images" / "val").glob("*.jpg"))
    model = YOLO(str(args.weights))
    settings = {
        "imgsz": args.imgsz,
        "quantize": 16,
        "conf": 0.25,
        "iou": 0.7,
        "max_det": 300,
    }

    def run(path: str):
        return model.predict(path, device=0, verbose=False, **settings)[0]

    for path in images[:WARMUP]:
        run(path)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    stages, wall = [], []
    for _ in range(PASSES):
        for path in images:
            started = time.perf_counter()
            result = run(path)
            torch.cuda.synchronize()
            wall.append((time.perf_counter() - started) * 1e3)
            speed = result.speed
            stages.append(
                (speed["preprocess"], speed["inference"], speed["postprocess"])
            )
    stages = np.asarray(stages)
    total = stages.sum(axis=1)
    wall = np.asarray(wall)
    report = {
        "name": args.name,
        "weights": str(args.weights.relative_to(PROJECT_ROOT)),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "settings": {**settings, "batch": 1, "warmup": WARMUP, "passes": PASSES},
        "images": len(images),
        "samples": int(len(total)),
        "preprocess_ms": percentiles(stages[:, 0]),
        "inference_ms": percentiles(stages[:, 1]),
        "postprocess_ms": percentiles(stages[:, 2]),
        "stages_total_ms": percentiles(total),
        "wall_ms": percentiles(wall),
        "fps_stages": float(1e3 / total.mean()),
        "fps_wall": float(1e3 / wall.mean()),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }
    write_json(args.out / f"benchmark_{args.name}.json", report)
    print(report)


if __name__ == "__main__":
    main()
