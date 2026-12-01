"""Absolute-path dataset YAML for Ultralytics.

A relative `path:` is resolved from the process cwd, then from the global
Ultralytics datasets dir. Either miss starts their downloader and converter.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from edge_brain.paths import CONFIGS_DIR, EXPERIMENTS_DIR, PROCESSED_YOLO


def resolved_data_yaml() -> Path:
    source = CONFIGS_DIR / "data" / "visdrone.yaml"
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    data["path"] = str(PROCESSED_YOLO.resolve())
    output = EXPERIMENTS_DIR / "visdrone.resolved.yaml"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return output
