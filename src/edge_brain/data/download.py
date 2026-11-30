"""Check / unpack VisDrone2019-DET without mutating official names.

We do not auto-download the archives. VisDrone is distributed via the
official GitHub page and third-party mirrors; the user places zip files
in data/raw/VisDrone/ and this module unpacks + verifies the layout.

Expected after unpack:
    VisDrone2019-DET-train/{images,annotations}
    VisDrone2019-DET-val/{images,annotations}
    VisDrone2019-DET-test-dev/{images,annotations}
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from edge_brain.data.constants import RAW_SPLIT_DIRS, SPLITS
from edge_brain.paths import RAW_VISDRONE

OFFICIAL_PAGE = "https://github.com/VisDrone/VisDrone-Dataset"

ARCHIVE_HINTS = {
    "train": ("VisDrone2019-DET-train.zip", "VisDrone2019-DET-train"),
    "val": ("VisDrone2019-DET-val.zip", "VisDrone2019-DET-val"),
    "test-dev": ("VisDrone2019-DET-test-dev.zip", "VisDrone2019-DET-test-dev"),
}


def split_is_present(dataset_root: Path, split_name: str) -> bool:
    source = dataset_root / RAW_SPLIT_DIRS[split_name]
    images = source / "images"
    annotations = source / "annotations"
    return images.is_dir() and annotations.is_dir() and any(images.glob("*.jpg"))


def find_archive(dataset_root: Path, split_name: str) -> Path | None:
    hint_zip, hint_stem = ARCHIVE_HINTS[split_name]
    candidates = [
        dataset_root / hint_zip,
        *dataset_root.glob(f"*{hint_stem}*.zip"),
        *dataset_root.glob(f"*{split_name}*.zip"),
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def unpack_archive(archive: Path, dataset_root: Path) -> None:
    print(f"Unpacking {archive.name} ...")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dataset_root)


def describe_missing(dataset_root: Path) -> None:
    print("VisDrone2019-DET is not fully present.")
    print(f"Official source: {OFFICIAL_PAGE}")
    print(f"Put train/val/test-dev zip archives into: {dataset_root}")
    print("Do not rename extracted folders.")
    for split in SPLITS:
        archive = find_archive(dataset_root, split)
        present = split_is_present(dataset_root, split)
        print(
            f"  {split:8} present={present} archive={archive.name if archive else 'missing'}"
        )


def prepare_raw(dataset_root: Path | None = None) -> None:
    dataset_root = dataset_root or RAW_VISDRONE
    dataset_root.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        if split_is_present(dataset_root, split):
            print(f"{split}: already unpacked")
            continue
        archive = find_archive(dataset_root, split)
        if archive is None:
            describe_missing(dataset_root)
            raise FileNotFoundError(
                f"Missing VisDrone {split}. Download it, then re-run."
            )
        unpack_archive(archive, dataset_root)
        if not split_is_present(dataset_root, split):
            raise RuntimeError(
                f"Unpacked {archive.name} but did not find {RAW_SPLIT_DIRS[split]}"
            )
        print(f"{split}: ready")

    print("Raw VisDrone layout OK")


def main() -> None:
    prepare_raw()


if __name__ == "__main__":
    main()
