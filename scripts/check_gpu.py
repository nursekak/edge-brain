"""Verify that this PyTorch wheel can actually run on the local GPU.

`torch.cuda.is_available()` only means the driver loaded. The matrix
multiply below fails with "no kernel image" if the wheel has no cubin
for this architecture (Pascal sm_61 on P106-100).
"""

from __future__ import annotations

import torch


def main() -> None:
    print("PyTorch:", torch.__version__)
    print("CUDA runtime:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())
    print("Arch list:", torch.cuda.get_arch_list())

    if not torch.cuda.is_available():
        print("GPU test: FAILED (CUDA not available)")
        raise SystemExit(1)

    props = torch.cuda.get_device_properties(0)
    capability = torch.cuda.get_device_capability(0)
    vram_gb = props.total_memory / 1024**3

    print("GPU:", torch.cuda.get_device_name(0))
    print("Compute capability:", capability)
    print("VRAM:", round(vram_gb, 2), "GB")

    if capability[0] < 6:
        print("GPU test: FAILED (compute capability below Pascal)")
        raise SystemExit(1)

    x = torch.randn(2048, 2048, device="cuda")
    y = torch.randn(2048, 2048, device="cuda")
    z = x @ y
    torch.cuda.synchronize()

    print("Matrix multiplication:", tuple(z.shape))
    print("Device:", z.device)
    print("GPU test: SUCCESS")


if __name__ == "__main__":
    main()
