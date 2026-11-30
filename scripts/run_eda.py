"""Build EDA plots and annotated sample overlays."""

from __future__ import annotations

from edge_brain.eda.analyze import run_eda
from edge_brain.eda.visualize import save_annotated_samples


def main() -> None:
    run_eda()
    save_annotated_samples()


if __name__ == "__main__":
    main()
