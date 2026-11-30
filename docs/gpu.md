# GPU and PyTorch pin

This workstation trains on **NVIDIA P106-100** (Pascal GP106, sm_61, 6 GB).

## Why `torch==2.14.1+cu126`

- Driver reports CUDA 13.0. That is the *driver* capability, not the wheel we should install.
- CUDA 13 PyTorch wheels start at Turing (`sm_75`) and will raise `no kernel image is available`.
- PyTorch 2.14.1 + CUDA 12.6 is the last official prebuilt wheel that still ships Pascal cubins (`sm_60`, which covers sm_61).
- Do not `pip install torch` from default PyPI. That currently pulls a CUDA 13 build.

Install:

```powershell
. .\scripts\use_d_drive_cache.ps1
.\.venv\Scripts\python.exe -m pip install --proxy http://127.0.0.1:10809 -r requirements-torch.txt
python scripts/check_gpu.py
```

Expected:

- `CUDA runtime: 12.6`
- `Compute capability: (6, 1)`
- `Arch list` contains `sm_60`
- matrix multiply on `cuda:0` succeeds

## Training constraints

- 6 GB VRAM: baseline `batch_size=2`, `imgsz=640`
- No Tensor Cores: AMP still runs FP16, but speedup is modest
- Orange Pi 5 Pro is the future deployment target, not the training box
