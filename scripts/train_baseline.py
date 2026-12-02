"""Train a YOLO detector from a YAML experiment config.

Ultralytics is the detector implementation for Sprint 01.
Preprocessing, validation, EDA, and experiment configs stay ours.

Usage:
    python scripts/train_baseline.py
    python scripts/train_baseline.py --config configs/train/smoke.yaml
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# Before Ultralytics import: keep caches on D:. C: is nearly full, and a
# foreign YOLO_CONFIG_DIR must not leak into this run.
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

import torch  # noqa: E402
import yaml  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from edge_brain.paths import PROCESSED_YOLO, PROJECT_ROOT  # noqa: E402
from edge_brain.training.nwd import install_nwd_box_loss  # noqa: E402
from edge_brain.training.seed import set_seed  # noqa: E402


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolved_data_yaml() -> Path:
    """Point Ultralytics at this repo's processed set.

    A relative `path:` is resolved from the process cwd, then from the
    global Ultralytics datasets dir. Either miss starts their downloader
    and their converter. The absolute path removes that branch.
    """
    source = PROJECT_ROOT / "configs" / "data" / "visdrone.yaml"
    data = load_config(source)
    data["path"] = str(PROCESSED_YOLO.resolve())
    output = PROJECT_ROOT / "experiments" / "visdrone.resolved.yaml"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EDGE BRAIN detector training")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "train" / "baseline.yaml",
        help="Training YAML. Use configs/train/smoke.yaml for a 2-epoch plumbing test.",
    )
    return parser.parse_args()


def extra_train_args(training: dict) -> dict:
    """Forward a factor only when the YAML sets it.

    Missing keys stay at the Ultralytics default. Runs that do not set
    ``scale`` keep 0.5. Runs that do not set ``mosaic`` keep 1.0.
    """
    extra = {}
    if "scale" in training:
        extra["scale"] = training["scale"]
    if "mosaic" in training:
        extra["mosaic"] = training["mosaic"]
    return extra


def nwd_settings(training: dict) -> tuple[bool, float]:
    """Return whether this run replaces CIoU, and the frozen constant."""
    enabled = bool(training.get("nwd", False))
    if not enabled:
        return False, 0.0
    if "nwd_constant" not in training:
        raise SystemExit("nwd is set but nwd_constant is missing")
    return True, float(training["nwd_constant"])


def main() -> None:
    args = parse_args()
    config_path = args.config
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config = load_config(config_path)
    set_seed(config["experiment"]["seed"])

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected")

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA runtime:", torch.version.cuda)
    print("Config:", config_path)

    data_yaml = resolved_data_yaml()
    print("Data:", data_yaml)
    model = YOLO(config["model"]["architecture"])
    use_nwd, nwd_constant = nwd_settings(config["training"])
    if use_nwd:
        install_nwd_box_loss(nwd_constant)
        print("NWD box loss constant:", nwd_constant)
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
        max_det=config["training"]["max_det"],
        project=str(PROJECT_ROOT / config["output"]["project"]),
        name=config["experiment"]["name"],
        seed=config["experiment"]["seed"],
        deterministic=True,
        pretrained=config["model"]["pretrained"],
        save_period=config["output"]["save_period"],
        plots=True,
        exist_ok=False,
        **extra_train_args(config["training"]),
    )
    if use_nwd:
        save_dir = Path(getattr(results, "save_dir", ""))
        args_path = save_dir / "args.yaml"
        if args_path.is_file():
            with args_path.open("a", encoding="utf-8") as handle:
                handle.write(f"nwd: true\nnwd_constant: {nwd_constant}\n")
    print("Training completed!")
    print(results)


if __name__ == "__main__":
    main()
