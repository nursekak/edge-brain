"""Verify that this PyTorch wheel can actually run on the local GPU.

`torch.cuda.is_available()` only means the driver loaded. The matrix
multiply below fails with "no kernel image" if the wheel has no cubin
for this architecture. On the RTX 3070 that means the arch list must
cover Ampere (sm_80 or sm_86), not merely report CUDA as available.
"""

from __future__ import annotations

import torch


def _wheel_covers(capability: tuple[int, int], arch_list: list[str]) -> bool:
    """True when the wheel ships SASS or PTX this GPU can execute.

    A cubin or PTX image for sm_80 runs on sm_86. An image for a newer
    major (sm_90, sm_100) does not run on Ampere.
    """
    major, minor = capability
    for arch in arch_list:
        for prefix in ("sm_", "compute_"):
            if not arch.startswith(prefix):
                continue
            digits = arch[len(prefix) :]
            if not digits.isdigit() or len(digits) < 2:
                continue
            # sm_86 -> 8.6, sm_100 -> 10.0. Minor is always one digit.
            arch_major, arch_minor = divmod(int(digits), 10)
            if arch_major == major and arch_minor <= minor:
                return True
    return False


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

    if not _wheel_covers(capability, torch.cuda.get_arch_list()):
        print("GPU test: FAILED (wheel arch list has no cubin for this GPU)")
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
