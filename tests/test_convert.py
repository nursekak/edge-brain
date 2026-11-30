"""Unit tests for VisDrone -> YOLO conversion. No dataset download required."""

from __future__ import annotations

from pathlib import Path

from edge_brain.data.convert import convert_annotation


def test_convert_car_box(tmp_path: Path) -> None:
    annotation = tmp_path / "sample.txt"
    # x=120, y=80, w=45, h=60, score=1, category=4 (car), trunc=0, occ=0
    annotation.write_text("120,80,45,60,1,4,0,0\n", encoding="utf-8")

    labels = convert_annotation(annotation, image_width=640, image_height=480)
    assert len(labels) == 1

    class_id, x, y, w, h = labels[0].split()
    assert class_id == "3"
    assert abs(float(x) - (120 + 45 / 2) / 640) < 1e-8
    assert abs(float(y) - (80 + 60 / 2) / 480) < 1e-8
    assert abs(float(w) - 45 / 640) < 1e-8
    assert abs(float(h) - 60 / 480) < 1e-8


def test_skips_ignored_and_others(tmp_path: Path) -> None:
    annotation = tmp_path / "sample.txt"
    annotation.write_text(
        "\n".join(
            [
                "0,0,10,10,0,0,0,0",  # ignored region
                "0,0,10,10,1,11,0,0",  # others
                "10,10,20,20,1,1,0,0",  # pedestrian
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    labels = convert_annotation(annotation, 100, 100)
    assert len(labels) == 1
    assert labels[0].startswith("0 ")


def test_trailing_comma(tmp_path: Path) -> None:
    annotation = tmp_path / "sample.txt"
    annotation.write_text("120,80,45,60,1,4,0,0,\n", encoding="utf-8")
    labels = convert_annotation(annotation, image_width=640, image_height=480)
    assert len(labels) == 1
    assert labels[0].startswith("3 ")


def test_clips_overflowing_box(tmp_path: Path) -> None:
    annotation = tmp_path / "sample.txt"
    annotation.write_text("90,90,30,30,1,4,0,0\n", encoding="utf-8")
    labels = convert_annotation(annotation, 100, 100)
    _, x, y, w, h = labels[0].split()
    assert abs(float(w) - 0.10) < 1e-8
    assert abs(float(h) - 0.10) < 1e-8
    assert abs(float(x) - 0.95) < 1e-8
    assert abs(float(y) - 0.95) < 1e-8
