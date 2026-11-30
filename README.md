# EDGE BRAIN

Aerial object detection research stack. Sprint 01: dataset engineering and a reproducible YOLO baseline.

## Hardware pin

Training GPU on this machine is **NVIDIA P106-100** (Pascal, 6 GB). PyTorch is pinned to **2.14.1 + CUDA 12.6**. See [docs/gpu.md](docs/gpu.md).

## Setup

```powershell
cd D:\projects\edge-brain
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
. .\scripts\use_d_drive_cache.ps1

# Local Clash/v2rayN HTTP proxy is 10809. SOCKS 10808 needs PySocks; skip it.
$py = ".\.venv\Scripts\python.exe"
$proxy = "http://127.0.0.1:10809"
& $py -m pip install --proxy $proxy --upgrade pip setuptools wheel
& $py -m pip install --proxy $proxy -r requirements-torch.txt
& $py -m pip install --proxy $proxy -r requirements.txt
& $py -m pip install --proxy $proxy -e .
& $py scripts\check_gpu.py
```

If CUDA is not available, stop. Do not download VisDrone or start training.

## Data

Place official VisDrone2019-DET train/val/test-dev zips into `data/raw/VisDrone/`.
Source: https://github.com/VisDrone/VisDrone-Dataset

Do not rename extracted folders and do not edit raw annotations.

```powershell
$env:PYTHONPATH = "src"
python -m edge_brain.data.download
python -m edge_brain.data.convert
python -m edge_brain.data.validate
python scripts\run_eda.py
explorer data\reports
```

## Training

Smoke test first (2 epochs), then the real baseline:

```powershell
python scripts\train_baseline.py --config configs\train\smoke.yaml
python scripts\train_baseline.py --config configs\train\baseline.yaml
```

Ultralytics is the Sprint 01 detector implementation. Preprocessing, validation, EDA, and experiment configs are ours. Ultralytics AGPL-3.0 applies to that dependency.

## Layout

```
configs/          experiment YAML, not code
data/raw/         immutable originals
data/processed/   YOLO-format dataset
src/edge_brain/   library code
scripts/          CLI entrypoints
experiments/      run artifacts (gitignored)
```
