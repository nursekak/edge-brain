"""Train a YOLO detector from a YAML experiment config.

Ultralytics is the detector implementation for Sprint 01.
Preprocessing, validation, EDA, and experiment configs stay ours.

Usage:
    python scripts/train_baseline.py
    python scripts/train_baseline.py --config configs/train/smoke.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

from edge_brain.paths import PROJECT_ROOT
from edge_brain.training.seed import set_seed


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EDGE BRAIN detector training")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "train" / "baseline.yaml",
        help="Training YAML. Use configs/train/smoke.yaml for a 2-epoch plumbing test.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    config = load_config(config_path)
    set_seed(config["experiment"]["seed"])

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected")

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA runtime:", torch.version.cuda)
    print("Config:", config_path)

    data_yaml = PROJECT_ROOT / "configs" / "data" / "visdrone.yaml"
    model = YOLO(config["model"]["architecture"])
    results = model.train(
        data=str(data_yaml),
        epochs=config["training"]["epochs"],
        imgsz=config["training"]["image_size"],
        batch=config["training"]["batch_size"],
        workers=config["training"]["workers"],
        device=config["training"]["device"],
        optimizer=config["training"]["optimizer"],
        lr0=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        amp=config["training"]["amp"],
        patience=config["training"]["patience"],
        project=str(PROJECT_ROOT / config["output"]["project"]),
        name=config["experiment"]["name"],
        seed=config["experiment"]["seed"],
        deterministic=True,
        pretrained=config["model"]["pretrained"],
        save_period=config["output"]["save_period"],
        plots=True,
        exist_ok=False,
    )
    print("Training completed!")
    print(results)


if __name__ == "__main__":
    main()
