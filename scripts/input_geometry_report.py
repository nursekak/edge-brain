"""Object size and tensor shape at the network input, read from Ultralytics.

Builds the validation dataset the validator builds (rect batches, pad 0.5,
stride 32, batch 8) at several imgsz and records, per image, the gain and the
letterboxed tensor shape that `__getitem__` actually returns. Object sizes are
the clipped GT boxes multiplied by that gain.

Usage:
    python scripts/input_geometry_report.py
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", r"D:\dev-cache\ultralytics")

import matplotlib.pyplot as plt
import numpy as np
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.utils import check_det_dataset

from edge_brain.data.constants import CLASS_NAMES
from edge_brain.data.dataset_yaml import resolved_data_yaml
from edge_brain.eval.report import write_csv, write_json
from edge_brain.paths import PROJECT_ROOT

SIZES = (640, 960, 1280)
THRESHOLDS = (4, 8, 16)
VAL_BATCH = 8


def measure(imgsz: int, data_yaml: Path) -> dict:
    cfg = get_cfg(
        overrides={
            "task": "detect",
            "mode": "val",
            "imgsz": imgsz,
            "rect": True,
            "data": str(data_yaml),
        }
    )
    data = check_det_dataset(str(data_yaml))
    dataset = build_yolo_dataset(
        cfg, data["val"], VAL_BATCH, data, mode="val", rect=True, stride=32
    )
    gains, shapes, names, boxes, classes = [], [], [], [], []
    for i in range(len(dataset)):
        sample = dataset[i]
        (gain_h, gain_w), _ = sample["ratio_pad"]
        h0, w0 = sample["ori_shape"]
        label = dataset.labels[i]
        xywh = label["bboxes"].reshape(-1, 4)
        boxes.append(
            np.column_stack((xywh[:, 2] * w0 * gain_w, xywh[:, 3] * h0 * gain_h))
        )
        classes.append(label["cls"].reshape(-1).astype(int))
        gains.append((gain_h, gain_w))
        shapes.append(tuple(int(v) for v in sample["img"].shape[1:]))
        names.append(Path(dataset.im_files[i]).stem)
    order = np.argsort(names)
    return {
        "names": np.asarray(names)[order],
        "gain": np.asarray(gains)[order],
        "tensor": np.asarray(shapes)[order],
        "wh": [boxes[i] for i in order],
        "cls": [classes[i] for i in order],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "docs" / "analysis")
    args = parser.parse_args()
    data_yaml = resolved_data_yaml()
    results = {imgsz: measure(imgsz, data_yaml) for imgsz in SIZES}
    base = results[SIZES[0]]

    summary_rows, class_rows, facts = [], [], {}
    for imgsz, r in results.items():
        assert (r["names"] == base["names"]).all()
        wh = np.concatenate(r["wh"])
        cls = np.concatenate(r["cls"])
        short, long = wh.min(axis=1), wh.max(axis=1)
        area = wh[:, 0] * wh[:, 1]
        tensor_area = r["tensor"][:, 0] * r["tensor"][:, 1]
        object_area_gain = (r["gain"][:, 0] * r["gain"][:, 1]) / (
            base["gain"][:, 0] * base["gain"][:, 1]
        )
        tensor_counts = Counter(map(tuple, r["tensor"]))
        row = {
            "imgsz": imgsz,
            "boxes": len(wh),
            "median_short_px": float(np.median(short)),
            "median_long_px": float(np.median(long)),
            "median_area_px": float(np.median(area)),
            **{f"short_lt_{t}px": float((short < t).mean()) for t in THRESHOLDS},
            "mean_gain": float(r["gain"].mean()),
            "unique_tensor_shapes": len(tensor_counts),
            "mean_tensor_area": float(tensor_area.mean()),
            "tensor_area_vs_640": float(
                tensor_area.mean()
                / (base["tensor"][:, 0] * base["tensor"][:, 1]).mean()
            ),
            "object_area_vs_640_min": float(object_area_gain.min()),
            "object_area_vs_640_max": float(object_area_gain.max()),
        }
        summary_rows.append(row)
        facts[imgsz] = {
            "tensor_shapes": {
                f"{h}x{w}": n for (h, w), n in tensor_counts.most_common()
            },
        }
        for k, name in enumerate(CLASS_NAMES):
            sel = cls == k
            class_rows.append(
                {
                    "imgsz": imgsz,
                    "class": name,
                    "boxes": int(sel.sum()),
                    "median_short_px": float(np.median(short[sel])),
                    **{
                        f"short_lt_{t}px": float((short[sel] < t).mean())
                        for t in THRESHOLDS
                    },
                }
            )

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "input_geometry_summary.csv", summary_rows)
    write_csv(args.out / "input_geometry_by_class.csv", class_rows)
    write_json(args.out / "input_geometry_shapes.json", facts)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.logspace(0, np.log10(400), 80)
    for imgsz, r in results.items():
        short = np.concatenate(r["wh"]).min(axis=1)
        ax.hist(
            short, bins=bins, histtype="step", linewidth=1.6, label=f"imgsz={imgsz}"
        )
    for t in THRESHOLDS:
        ax.axvline(t, color="grey", linestyle=":", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("Short side of GT box at network input, px (log)")
    ax.set_ylabel("Boxes")
    ax.set_title("VisDrone val: object size after resize")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "input_geometry_short_side.png", dpi=150)
    for row in summary_rows:
        print(row)


if __name__ == "__main__":
    main()
