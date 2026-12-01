"""Run the official VisDrone toolkit under GNU Octave as the M3 reference."""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
from pathlib import Path

from edge_brain.paths import PROJECT_ROOT

DRIVER_DIR = PROJECT_ROOT / "tools" / "visdrone_oracle"
DEFAULT_OCTAVE = Path(r"D:\dev-cache\octave\mingw64\bin\octave-cli.exe")
DEFAULT_TOOLKIT = Path(r"D:\dev-cache\visdrone-toolkit")


def find_octave() -> Path | None:
    configured = os.environ.get("EDGE_BRAIN_OCTAVE")
    for candidate in (configured, DEFAULT_OCTAVE, shutil.which("octave-cli")):
        if candidate and Path(candidate).exists():
            return Path(candidate)
    return None


def toolkit_dir() -> Path:
    return Path(os.environ.get("EDGE_BRAIN_VISDRONE_TOOLKIT", DEFAULT_TOOLKIT))


def _octave_path(path: Path) -> str:
    return path.resolve().as_posix()


def run_toolkit(
    dataset: Path, results: Path, out_csv: Path, timeout: float | None = None
):
    octave = find_octave()
    if octave is None:
        raise FileNotFoundError("GNU Octave not found; set EDGE_BRAIN_OCTAVE")
    script = (
        f"addpath('{_octave_path(DRIVER_DIR)}'); "
        f"run_toolkit('{_octave_path(toolkit_dir())}', '{_octave_path(dataset)}', "
        f"'{_octave_path(results)}', '{_octave_path(out_csv)}');"
    )
    out_csv.unlink(missing_ok=True)
    proc = subprocess.run(
        [str(octave), "--no-gui", "--quiet", "--no-window-system", "--eval", script],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0 or not out_csv.exists():
        raise RuntimeError(f"toolkit failed ({proc.returncode}): {proc.stderr[-2000:]}")
    with out_csv.open(encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    return {key: float(value) for key, value in row.items()}
