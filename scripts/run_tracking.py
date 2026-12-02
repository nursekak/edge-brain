"""ByteTrack on VisDrone2019-VID-val with the frozen imgsz-960 weights.

Usage:
    python scripts/run_tracking.py --data data/raw/VisDrone2019-VID-val
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

# Caches stay on D: before Ultralytics is imported.
_CACHE_ENV = {
    "TEMP": r"D:\dev-cache\temp",
    "TMP": r"D:\dev-cache\temp",
    "PIP_CACHE_DIR": r"D:\dev-cache\pip",
    "TORCH_HOME": r"D:\dev-cache\torch",
    "HF_HOME": r"D:\dev-cache\huggingface",
    "ULTRALYTICS_CACHE_DIR": r"D:\dev-cache\ultralytics",
    "YOLO_CONFIG_DIR": r"D:\dev-cache\ultralytics",
}
for _key, _value in _CACHE_ENV.items():
    os.environ[_key] = _value
    Path(_value).mkdir(parents=True, exist_ok=True)

from ultralytics import YOLO  # noqa: E402

from edge_brain.paths import EXPERIMENTS_DIR, PROJECT_ROOT  # noqa: E402
from edge_brain.tracking.metrics import Frame, hota, mota_idf1  # noqa: E402
from edge_brain.tracking.sequences import load_ground_truth, write_track_csv  # noqa: E402

WEIGHTS = (
    EXPERIMENTS_DIR
    / "detection"
    / "visdrone_yolo11n_imgsz960-2"
    / "weights"
    / "best.pt"
)
REPORT = PROJECT_ROOT / "docs" / "experiments" / "exp010"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.1)
    return parser.parse_args()


def sequence_dirs(root: Path) -> list[tuple[str, Path, Path]]:
    sequences = root / "sequences"
    annotations = root / "annotations"
    found = []
    for sequence in sorted(path for path in sequences.iterdir() if path.is_dir()):
        annotation = annotations / f"{sequence.name}.txt"
        if not annotation.is_file():
            raise FileNotFoundError(annotation)
        found.append((sequence.name, sequence, annotation))
    if not found:
        raise FileNotFoundError(sequences)
    return found


def track_sequence(model: YOLO, image_dir: Path, imgsz: int, conf: float) -> list[dict]:
    model.predictor = None
    rows = []
    frames = sorted(image_dir.glob("*.jpg"))
    for frame_number, image_path in enumerate(frames, start=1):
        result = model.track(
            source=str(image_path),
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=imgsz,
            conf=conf,
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            continue
        identities = boxes.id.cpu().numpy().astype(int)
        classes = boxes.cls.cpu().numpy().astype(int)
        xyxy = boxes.xyxy.cpu().numpy()
        for track_id, class_id, box in zip(identities, classes, xyxy, strict=True):
            x1, y1, x2, y2 = (float(value) for value in box)
            rows.append(
                {
                    "track_id": int(track_id),
                    "frame": frame_number,
                    "time": frame_number,
                    "class_id": int(class_id),
                    "x": x1,
                    "y": y1,
                    "w": max(0.0, x2 - x1),
                    "h": max(0.0, y2 - y1),
                }
            )
    return rows


def frames_for(
    ground_truth: dict[int, tuple],
    predictions: list[dict],
    frame_count: int,
) -> list[Frame]:
    by_frame: dict[int, list[dict]] = {}
    for row in predictions:
        by_frame.setdefault(int(row["frame"]), []).append(row)
    built = []
    for frame_number in range(1, frame_count + 1):
        if frame_number in ground_truth:
            gt_ids, gt_boxes = ground_truth[frame_number]
        else:
            gt_ids = np.zeros(0, dtype=np.int64)
            gt_boxes = np.zeros((0, 4), dtype=np.float64)
        rows = by_frame.get(frame_number, [])
        if rows:
            pred_ids = np.array([row["track_id"] for row in rows], dtype=np.int64)
            pred_boxes = np.array(
                [[row["x"], row["y"], row["w"], row["h"]] for row in rows],
                dtype=np.float64,
            )
        else:
            pred_ids = np.zeros(0, dtype=np.int64)
            pred_boxes = np.zeros((0, 4), dtype=np.float64)
        built.append(Frame(gt_ids, gt_boxes, pred_ids, pred_boxes))
    return built


def _offset_ids(reports: list[dict]) -> list[Frame]:
    """Keep identities from different recordings from colliding in the pool."""
    pooled: list[Frame] = []
    offset = 0
    for report in reports:
        frames = report["frames"]
        for frame in frames:
            pooled.append(
                Frame(
                    frame.gt_ids + offset,
                    frame.gt_boxes,
                    frame.pred_ids + offset,
                    frame.pred_boxes,
                )
            )
        offset += 1_000_000
    return pooled


def main() -> None:
    args = parse_args()
    data = args.data if args.data.is_absolute() else PROJECT_ROOT / args.data
    if not WEIGHTS.is_file():
        raise SystemExit(f"missing frozen weights: {WEIGHTS}")
    model = YOLO(str(WEIGHTS))
    csv_rows: list[dict] = []
    sequence_reports = []
    for name, image_dir, annotation in sequence_dirs(data):
        print("sequence", name, flush=True)
        predictions = track_sequence(model, image_dir, args.imgsz, args.conf)
        for row in predictions:
            row["sequence"] = name
        csv_rows.extend(predictions)
        ground_truth = load_ground_truth(annotation)
        frame_count = len(list(image_dir.glob("*.jpg")))
        frames = frames_for(ground_truth, predictions, frame_count)
        clear = mota_idf1(frames)
        sequence_reports.append(
            {"sequence": name, "frames": frames, "hota": hota(frames), **clear}
        )
        print(
            name,
            "HOTA",
            round(sequence_reports[-1]["hota"], 4),
            "IDF1",
            round(clear["idf1"], 4),
            "MOTA",
            round(clear["mota"], 4),
            flush=True,
        )
    all_frames = _offset_ids(sequence_reports)
    clear = mota_idf1(all_frames)
    summary = {
        "weights": str(WEIGHTS.relative_to(PROJECT_ROOT)),
        "data": str(data),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "tracker": "bytetrack.yaml",
        "sequences": len(sequence_reports),
        "hota": hota(all_frames),
        **clear,
        "per_sequence": [
            {key: value for key, value in row.items() if key != "frames"}
            for row in sequence_reports
        ],
    }
    out_dir = EXPERIMENTS_DIR / "tracking" / "visdrone2019_vid_val"
    write_track_csv(out_dir / "tracks.csv", csv_rows)
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print("HOTA", summary["hota"], "IDF1", summary["idf1"], "MOTA", summary["mota"])


if __name__ == "__main__":
    main()
