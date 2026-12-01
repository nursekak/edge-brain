"""Paired comparison of two evaluated runs.

Both runs must be evaluated by scripts/evaluate.py on the same val image list
with the same bootstrap seed. Differences are run_b - run_a on identical
resamples. The default report is the intervals only. `--rules exp002` adds
the EXP-002 decision from docs/experiments/EXP-002-imgsz960.md, section 5.

Usage:
    python scripts/compare_runs.py \\
        --a experiments/detection/visdrone_yolo11n_baseline \\
        --b experiments/detection/visdrone_yolo11n_imgsz960-2 \\
        --rules exp002 \\
        --out docs/experiments/EXP-002-result.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from edge_brain.eval.bootstrap import paired_difference
from edge_brain.eval.report import write_json

PRIMARY = ("m2_ap_tiny", "m2_ap_small")
CONTROL = "m2_ap_all"


def load(run: Path) -> dict[str, np.ndarray]:
    with np.load(run / "eval" / "bootstrap_samples.npz") as saved:
        return {key: saved[key] for key in saved.files}


def decide(diffs: dict[str, dict]) -> str:
    """Rules are checked in order; the first that applies is the decision."""
    tiny, small, control = (diffs[k]["verdict"] for k in (*PRIMARY, CONTROL))
    if tiny == "decrease":
        return "hypothesis not supported"
    if tiny != "increase":
        return "insufficient evidence"
    if control == "decrease":
        return "resolution trade-off"
    if small == "increase":
        return "hypothesis supported"
    return "partial support"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True, help="Control run directory.")
    parser.add_argument(
        "--b", type=Path, required=True, help="Experiment run directory."
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--rules",
        choices=("none", "exp002"),
        default="none",
        help="none writes intervals only. exp002 adds the resolution decision.",
    )
    args = parser.parse_args()

    a, b = load(args.a), load(args.b)
    if not (a["stems"] == b["stems"]).all():
        raise SystemExit("the runs were bootstrapped on different image lists")
    metrics = sorted(k for k in a if k != "stems")
    diffs = {k: paired_difference(a[k], b[k]) for k in metrics}
    report = {"control": str(args.a), "experiment": str(args.b), "differences": diffs}
    if args.rules == "exp002":
        report["rules"] = "docs/experiments/EXP-002-imgsz960.md section 5"
        report["decision"] = decide(diffs)
    write_json(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
