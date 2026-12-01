"""Keep a short INT8 calibration from replacing the full train label cache.

Ultralytics writes `labels/train.cache` for whatever image list it just
scanned. An INT8 export that scans 400 train frames would otherwise leave
that short list on disk.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from edge_brain.paths import PROCESSED_YOLO

TRAIN_LABEL_CACHE = PROCESSED_YOLO / "labels" / "train.cache"


@contextmanager
def preserve_train_label_cache(cache: Path = TRAIN_LABEL_CACHE) -> Iterator[Path]:
    backup = cache.read_bytes() if cache.is_file() else None
    try:
        yield cache
    finally:
        if backup is None:
            cache.unlink(missing_ok=True)
        else:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(backup)
