"""Synthetic cases from docs/eval/metrics-spec.md, section 6.

Every box is VisDrone `[left, top, width, height]` in pixels. Ground-truth rows
carry the VisDrone score field: 1 for classes 1-10, 0 for categories 0 and 11.
Detection rows are in file order; M3 reads them in that order.
"""

from __future__ import annotations

from dataclasses import dataclass, field

PEDESTRIAN, CAR, BUS, IGNORED, OTHERS = 1, 4, 9, 0, 11

GT2 = (120, 120, 40, 40, 1, CAR)
DET2 = (120, 120, 40, 40, 0.8, CAR)


@dataclass(frozen=True)
class Image:
    name: str
    gt: tuple[tuple, ...]
    det: tuple[tuple, ...]
    width: int = 200
    height: int = 200


@dataclass(frozen=True)
class Case:
    id: str
    images: tuple[Image, ...]
    m1: dict[str, float]
    m2: dict[str, float]
    m3: dict[str, float]
    m2_excluded: dict[str, int] = field(default_factory=dict)
    m3_oracle: bool = True


def _single(case_id, gt, det, m1, m2, m3, **kwargs) -> Case:
    return Case(case_id, (Image("img0", tuple(gt), tuple(det)),), m1, m2, m3, **kwargs)


def _conflict(case_id: str, region_x: int, det1: tuple, m3_ap: float) -> Case:
    return _single(
        case_id,
        [(10, 10, 40, 40, 1, CAR), (region_x, 10, 60, 60, 0, IGNORED), GT2],
        [det1, DET2],
        m1={"map": 25.5 / 101},
        m2={"all": 25.5 / 101},
        m3={"AP_all": m3_ap},
    )


CASES: tuple[Case, ...] = (
    _single(
        "C1",
        [(10, 10, 40, 40, 1, CAR), (52, 10, 60, 60, 0, IGNORED), GT2],
        [(24, 10, 56, 40, 0.9, CAR), DET2],
        m1={"map": 25.5 / 101},
        m2={"all": 25.5 / 101},
        m3={"AP_all": 50.0, "AR_1": 50.0, "AR_500": 50.0},
    ),
    _conflict("C2a", 53, (24, 10, 56, 40, 0.9, CAR), 50.0),
    _conflict("C2b", 54, (24, 10, 56, 40, 0.9, CAR), 25.0),
    _conflict("C2c", 54, (24.5, 10, 55.5, 40, 0.9, CAR), 50.0),
    _single(
        "C3",
        [(60, 20, 20, 20, 1, CAR), (52, 10, 60, 60, 0, IGNORED), GT2],
        [DET2],
        m1={"map": 51 / 101},
        m2={"all": 51 / 101},
        m3={"AP_all": 100.0},
    ),
    _single(
        "C4",
        [(120, 20, 30, 30, 0, OTHERS), GT2],
        [(120, 20, 30, 30, 0.95, CAR), DET2],
        m1={"map": 0.5},
        m2={"all": 0.5},
        m3={"AP_all": 50.0},
    ),
    _single(
        "C5",
        [(10, 10, 40, 40, 1, CAR)],
        [*[(150, 150, 10, 10, 0.5, PEDESTRIAN)] * 500, (10, 10, 40, 40, 0.9, CAR)],
        m1={"map": 1.0},
        m2={"all": 1.0, "all@100": 1.0},
        m3={"AP_all": 0.0, "AR_500": 0.0},
    ),
    _single(
        "C6",
        [(10, 10, 32, 32, 1, CAR)],
        [(10, 10, 32, 32, 0.9, CAR)],
        m1={"map": 1.0},
        m2={
            "small": 1.0,
            "medium": 1.0,
            "coco_small": 1.0,
            "tiny": -1.0,
            "large": -1.0,
        },
        m3={"AP_all": 100.0},
    ),
    _single(
        "C7",
        [(10, 10, 10, 10, 1, CAR)],
        [(10, 10, 10, 10, 0.6, CAR), (100, 100, 50, 50, 0.9, CAR)],
        m1={"map": 0.5},
        m2={"tiny": 1.0, "all": 0.5, "medium": -1.0},
        m3={"AP_all": 50.0},
        m2_excluded={"tiny": 1},
    ),
    _single(
        "C8a",
        [(10, 10, 40, 40, 1, CAR), (10, 10, 40, 40, 1, CAR)],
        [(10, 10, 40, 40, 0.9, CAR)],
        m1={"map": 51 / 101},
        m2={"all": 51 / 101},
        m3={"AP_all": 50.0},
    ),
    _single(
        "C8b",
        [(10, 10, 40, 40, 1, CAR)],
        [(10, 10, 40, 40, 0.9, CAR), (12, 10, 40, 40, 0.8, CAR)],
        m1={"map": 1.0},
        m2={"all": 1.0},
        m3={"AP_all": 100.0},
    ),
    _single(
        "C9",
        [(10, 10, 40, 40, 1, CAR)],
        [(10, 10, 40, 20, 0.9, CAR)],
        m1={"map": 0.1, "map50": 1.0},
        m2={"all": 0.1, "all@50": 1.0},
        m3={"AP_all": 10.0, "AP_50": 100.0},
    ),
    _single(
        "C10a",
        [(10, 10, 10, 10, 1, CAR), (50, 50, 100, 100, 1, BUS)],
        [(10, 10, 10, 10, 0.9, CAR), (50, 50, 100, 100, 0.8, BUS)],
        m1={"map": 1.0},
        m2={"tiny": 1.0, "large": 1.0, "all": 1.0},
        m3={"AP_all": 100.0},
    ),
    Case(
        "C10b",
        (
            Image(
                "img0", ((150, 150, 10, 10, 0, OTHERS),), ((50, 50, 20, 20, 0.9, CAR),)
            ),
            Image("img1", ((10, 10, 40, 40, 1, CAR),), ((10, 10, 40, 40, 0.8, CAR),)),
        ),
        m1={"map": 0.5},
        m2={"all": 0.5},
        m3={"AP_all": 50.0},
    ),
    Case(
        "C10c",
        (
            Image("img0", ((10, 10, 40, 40, 1, CAR),), ()),
            Image("img1", ((10, 10, 40, 40, 1, CAR),), ((10, 10, 40, 40, 0.9, CAR),)),
        ),
        m1={"map": 51 / 101},
        m2={"all": 51 / 101},
        m3={"AP_all": 50.0},
        m3_oracle=False,
    ),
    Case(
        "C11",
        (
            Image("img0", ((10, 10, 40, 40, 1, CAR),), ((10, 10, 40, 40, 0.9, CAR),)),
            *(
                Image(
                    f"img{i}",
                    ((50, 50, 10, 20, 1, PEDESTRIAN),),
                    ((150, 150, 20, 20, 0.3, BUS),),
                )
                for i in (1, 2, 3)
            ),
        ),
        m1={"map": 0.5},
        m2={"all": 0.5},
        m3={"AP_all": 25.0},
    ),
    _single(
        "C12",
        [(10, 10, 20, 20, 1, CAR), (50, 10, 20, 20, 1, CAR), (90, 10, 20, 20, 1, CAR)],
        [
            (10, 10, 20, 20, 0.9, CAR),
            (150, 150, 20, 20, 0.8, CAR),
            (50, 10, 20, 20, 0.7, CAR),
        ],
        m1={"map": 56 / 101},
        m2={"all": 56 / 101},
        m3={"AP_all": 500 / 9},
    ),
)
