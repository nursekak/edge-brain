"""Guards that keep a later run from damaging the published control."""

from pathlib import Path

import pytest

from edge_brain.data.label_cache import preserve_train_label_cache
from edge_brain.eval.report import refuse_control_overwrite

CONTROL_RUN = Path("experiments/detection/visdrone_yolo11n_baseline")
CONTROL_OUT = Path("docs/baseline/eval")


def test_other_run_cannot_write_the_control_report(tmp_path: Path) -> None:
    other = tmp_path / "other"
    with pytest.raises(SystemExit):
        refuse_control_overwrite(other, CONTROL_OUT, CONTROL_RUN, CONTROL_OUT)


def test_baseline_run_can_write_the_control_report() -> None:
    refuse_control_overwrite(CONTROL_RUN, CONTROL_OUT, CONTROL_RUN, CONTROL_OUT)


def test_preserve_train_label_cache_restores_bytes(tmp_path: Path) -> None:
    cache = tmp_path / "labels" / "train.cache"
    cache.parent.mkdir()
    cache.write_bytes(b"full-train")
    with preserve_train_label_cache(cache):
        cache.write_bytes(b"only-400")
    assert cache.read_bytes() == b"full-train"


def test_preserve_train_label_cache_removes_a_cache_it_created(tmp_path: Path) -> None:
    cache = tmp_path / "labels" / "train.cache"
    with preserve_train_label_cache(cache):
        cache.parent.mkdir(parents=True)
        cache.write_bytes(b"only-400")
    assert not cache.exists()
