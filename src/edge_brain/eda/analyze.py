"""Exploratory analysis of the converted YOLO labels.

Plots:
1. Class histogram — imbalance drives later loss / sampling choices.
2. Box area on a log x-axis — aerial imagery is dominated by small objects.
3. Object-center heatmap — spatial bias in the camera/scene distribution.

`area < 0.01` is an analytical threshold for this report, not the COCO
definition of a small object. Later sprints will add multiple cutoffs.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from edge_brain.data.constants import CLASS_NAMES
from edge_brain.paths import PROCESSED_YOLO, REPORTS_DIR


def analyze_split(
    dataset_root: Path,
    split: str,
) -> tuple[pd.DataFrame, Counter[int]]:
    label_dir = dataset_root / "labels" / split
    records: list[dict[str, float | int | str]] = []
    class_counts: Counter[int] = Counter()

    for label_path in label_dir.glob("*.txt"):
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            class_id_f, x, y, w, h = map(float, line.split())
            class_id = int(class_id_f)
            class_counts[class_id] += 1
            records.append(
                {
                    "class_id": class_id,
                    "class_name": CLASS_NAMES[class_id],
                    "x_center": x,
                    "y_center": y,
                    "width": w,
                    "height": h,
                    "area": w * h,
                    "aspect_ratio": w / h if h else 0.0,
                }
            )

    return pd.DataFrame(records), class_counts


def run_eda(dataset_root: Path | None = None, reports_dir: Path | None = None) -> None:
    dataset_root = dataset_root or PROCESSED_YOLO
    reports_dir = reports_dir or REPORTS_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)

    df, counts = analyze_split(dataset_root, "train")
    if df.empty:
        raise RuntimeError("No annotations found")

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(12, 5))
    sns.barplot(x=list(CLASS_NAMES), y=[counts[i] for i in range(len(CLASS_NAMES))])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Number of objects")
    plt.title("VisDrone Train: Class Distribution")
    plt.tight_layout()
    plt.savefig(reports_dir / "class_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    sns.histplot(df["area"], bins=80, log_scale=(True, False))
    plt.xlabel("Normalized bounding box area (log scale)")
    plt.title("Bounding Box Area Distribution")
    plt.tight_layout()
    plt.savefig(reports_dir / "box_area.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 7))
    sns.histplot(data=df, x="x_center", y="y_center", bins=50, cbar=True)
    plt.title("Object Center Distribution")
    plt.tight_layout()
    plt.savefig(reports_dir / "spatial_distribution.png", dpi=150)
    plt.close()

    summary = {
        "objects": int(len(df)),
        "classes": int(df["class_id"].nunique()),
        "mean_area": float(df["area"].mean()),
        "median_area": float(df["area"].median()),
        "small_objects_under_1pct": float((df["area"] < 0.01).mean()),
    }
    pd.Series(summary).to_csv(reports_dir / "summary.csv")
    print(pd.Series(summary))
    print("EDA reports saved:", reports_dir)


def main() -> None:
    run_eda()


if __name__ == "__main__":
    main()
