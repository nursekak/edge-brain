"""Project-root resolution.

Scripts live in different depths, so every module should import PROJECT_ROOT
instead of counting `.parents[N]` by hand.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data"
RAW_VISDRONE = DATA_ROOT / "raw" / "VisDrone"
PROCESSED_YOLO = DATA_ROOT / "processed" / "visdrone_yolo"
REPORTS_DIR = DATA_ROOT / "reports"
CONFIGS_DIR = PROJECT_ROOT / "configs"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
