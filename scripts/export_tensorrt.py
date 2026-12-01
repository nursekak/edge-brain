"""Export a static TensorRT engine. NMS stays out of the graph.

INT8 calibration uses train only (`split=train`, `fraction=400`). The script
stops if that list contains a val or test-dev frame, and writes the list
next to the engine.

The checkpoint is copied into `--out` first, so the source run is untouched.

Usage:
    python scripts/export_tensorrt.py --weights <best.pt> --out <dir> \\
        --imgsz 384 672 --batch 8 --quantize 16
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", r"D:\dev-cache\ultralytics")

from ultralytics import YOLO
from ultralytics.engine.exporter import Exporter

from edge_brain.data.dataset_yaml import resolved_data_yaml
from edge_brain.data.label_cache import preserve_train_label_cache
from edge_brain.eval.report import write_json
from edge_brain.paths import PROCESSED_YOLO

CALIBRATION_COUNT = 400
MIN_CALIBRATION = 300
WORKSPACE_GIB = 2


def image_split(path: str) -> str | None:
    parts = Path(path).parts
    if "images" not in parts:
        return None
    index = parts.index("images")
    if index + 1 >= len(parts):
        return None
    return parts[index + 1]


def install_calibration_guard(list_path: Path) -> dict:
    """Record the calibration files and abort on a val or test-dev frame."""
    original = Exporter.get_int8_calibration_dataloader
    state = {"called": False}

    def wrapped(self, prefix=""):
        state["called"] = True
        if self.args.split != "train":
            raise SystemExit(
                f"INT8 calibration split is {self.args.split!r}; expected 'train'."
            )
        loader = original(self, prefix)
        files = [str(Path(path)) for path in loader.dataset.im_files]
        leaked = [path for path in files if image_split(path) != "train"]
        if leaked:
            preview = "\n".join(leaked[:5])
            raise SystemExit(
                f"INT8 calibration contains {len(leaked)} non-train frames:\n{preview}"
            )
        if len(files) < MIN_CALIBRATION:
            raise SystemExit(
                f"INT8 calibration has {len(files)} images; "
                f"need at least {MIN_CALIBRATION}."
            )
        list_path.parent.mkdir(parents=True, exist_ok=True)
        list_path.write_text("\n".join(files) + "\n", encoding="utf-8")
        return loader

    Exporter.get_int8_calibration_dataloader = wrapped
    state["restore"] = original  # type: ignore[assignment]
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, nargs=2, metavar=("H", "W"), required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--quantize", type=int, choices=(8, 16), required=True)
    args = parser.parse_args()
    args.weights = args.weights.resolve()
    args.out = args.out.resolve()

    if not args.weights.is_file():
        raise SystemExit(f"weights not found: {args.weights}")
    weights_out = args.out / "weights"
    weights_out.mkdir(parents=True, exist_ok=True)
    copied = weights_out / "best.pt"
    if args.weights != copied:
        shutil.copy2(args.weights, copied)
    engine_path = copied.with_suffix(".engine")
    if engine_path.exists():
        raise SystemExit(f"engine already exists: {engine_path}")

    data_yaml = resolved_data_yaml() if args.quantize == 8 else None
    list_path = weights_out / "calibration_images.txt"
    guard = None
    if args.quantize == 8:
        train_dir = PROCESSED_YOLO / "images" / "train"
        if not train_dir.is_dir():
            raise SystemExit(f"train images not found: {train_dir}")
        guard = install_calibration_guard(list_path)

    model = YOLO(str(copied))
    export_kwargs = {
        "format": "engine",
        "imgsz": list(args.imgsz),
        "batch": args.batch,
        "quantize": args.quantize,
        "dynamic": False,
        "nms": False,
        "simplify": False,
        "workspace": WORKSPACE_GIB,
        "device": 0,
    }
    if args.quantize == 8:
        export_kwargs["data"] = str(data_yaml)
        export_kwargs["split"] = "train"
        export_kwargs["fraction"] = CALIBRATION_COUNT
    try:
        if args.quantize == 8:
            with preserve_train_label_cache():
                exported = model.export(**export_kwargs)
        else:
            exported = model.export(**export_kwargs)
    finally:
        if guard is not None:
            Exporter.get_int8_calibration_dataloader = guard["restore"]
    if guard is not None:
        if not guard["called"]:
            raise SystemExit("INT8 export finished without a calibration dataloader.")
        if not list_path.is_file():
            raise SystemExit(f"calibration list was not written: {list_path}")

    engine = Path(exported).resolve()
    manifest = {
        "weights": str(copied),
        "engine": str(engine),
        "imgsz": list(args.imgsz),
        "batch": args.batch,
        "quantize": args.quantize,
        "dynamic": False,
        "nms": False,
        "simplify": False,
        "workspace_gib": WORKSPACE_GIB,
        "calibration_images": str(list_path) if args.quantize == 8 else None,
    }
    write_json(weights_out / "export_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
