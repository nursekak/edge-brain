"""Unpack VisDrone if needed, convert to YOLO, then validate."""

from __future__ import annotations

from edge_brain.data.convert import convert_visdrone
from edge_brain.data.download import prepare_raw
from edge_brain.data.validate import validate_dataset


def main() -> None:
    prepare_raw()
    convert_visdrone()
    validate_dataset()


if __name__ == "__main__":
    main()
