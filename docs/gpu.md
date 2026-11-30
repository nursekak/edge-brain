# GPU and PyTorch pin

This workstation trains on **NVIDIA GeForce RTX 3070** (Ampere GA104, sm_86, 8 GB).

Measured on 2026-11-30:

- OS: Windows 10 22H2 (build 19045), 16 GB RAM
- Driver: 621.01, CUDA UMD 13.5
- Python: 3.12.10 from `D:\Python312`
- Desktop processes already hold about 1 GB of VRAM before training

Orange Pi 5 Pro is the future deployment target, not the training box.

## Why `torch==2.14.1+cu130`

- The driver CUDA version is an upper bound. A cu130 wheel is inside CUDA UMD 13.5. A cu134/2.15 wheel exists, but it has no matching Windows torchvision build yet, so it is not the pin.
- RTX 3070 is sm_86. CUDA 13 wheels dropped Pascal (sm_61) and still include Ampere. The P106-100 pin `2.14.1+cu126` was a Pascal workaround and is the wrong wheel on this machine.
- `scripts/check_gpu.py` must show `sm_80` or `sm_86` in the arch list and a real matmul on `cuda:0`. `torch.cuda.is_available()` alone does not prove the cubin matches the GPU.
- Do not `pip install torch` from default PyPI.

Install:

```powershell
. .\scripts\use_d_drive_cache.ps1
.\.venv\Scripts\python.exe -m pip install --proxy http://127.0.0.1:10809 -r requirements-torch.txt
.\.venv\Scripts\python.exe scripts\check_gpu.py
```

Expected:

- `CUDA runtime: 13.0`
- `Compute capability: (8, 6)`
- `Arch list` contains `sm_80` or `sm_86`
- matrix multiply on `cuda:0` succeeds

## Training constraints

- 8 GB VRAM, with about 1 GB already used by the Windows desktop: baseline `batch_size=4`, `imgsz=640`
- Tensor Cores are present, so AMP is a real speedup, not just a flag
- System RAM is 16 GB, so DataLoader `workers=2` on Windows. More workers are a measured change, not a default.

