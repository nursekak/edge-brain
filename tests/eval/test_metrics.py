"""Synthetic cases against hand-derived values and against each reference.

M1 is checked against Ultralytics, M2 against pycocotools, M3 against the
official VisDrone toolkit run under GNU Octave.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ultralytics.utils.metrics import _match_iou, ap_per_class, box_iou, compute_ap

from edge_brain.eval import coco_eval, ultralytics_parity, visdrone_eval
from edge_brain.eval.octave import find_octave, run_toolkit
from tests.eval.adapters import (
    m1_images,
    m2_images,
    pycocotools_ap,
    write_toolkit_inputs,
)
from tests.eval.cases import CASES

TOL = 1e-6
CASE_IDS = [case.id for case in CASES]


def _ultralytics_reference(case) -> dict[str, float]:
    thresholds = torch.linspace(0.5, 0.95, 10).numpy()
    tps, confs, pred_cls, target_cls = [], [], [], []
    for image in m1_images(case):
        iou = box_iou(
            torch.from_numpy(image.gt_xyxy), torch.from_numpy(image.pred_xyxy)
        )
        same = torch.from_numpy(image.gt_cls)[:, None] == torch.from_numpy(
            image.pred_cls
        )
        tps.append(_match_iou((iou * same).numpy(), thresholds))
        confs.append(image.conf)
        pred_cls.append(image.pred_cls)
        target_cls.append(image.gt_cls)
    ap = ap_per_class(
        np.concatenate(tps),
        np.concatenate(confs),
        np.concatenate(pred_cls),
        np.concatenate(target_cls),
    )[5]
    return {"map": float(ap.mean()), "map50": float(ap[:, 0].mean())}


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_m1_matches_spec_and_ultralytics(case):
    ours = ultralytics_parity.evaluate(m1_images(case))
    reference = _ultralytics_reference(case)
    for key, expected in case.m1.items():
        assert ours[key] == pytest.approx(expected, abs=TOL)
        assert reference[key] == pytest.approx(expected, abs=TOL)


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_m2_matches_spec_and_pycocotools(case):
    result = coco_eval.evaluate(m2_images(case))
    for key, expected in case.m2.items():
        area, _, suffix = key.partition("@")
        max_det = int(suffix) if suffix == "100" else 500
        iou = 0.5 if suffix == "50" else None
        assert result.ap(area, max_det=max_det, iou=iou) == pytest.approx(
            expected, abs=TOL
        )
        assert pycocotools_ap(case, area, max_det=max_det, iou=iou) == pytest.approx(
            expected, abs=TOL
        )
    for area, expected in case.m2_excluded.items():
        assert result.excluded_by_area(area) == expected


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_m3_port_matches_spec(case, tmp_path):
    dataset, results = write_toolkit_inputs(case, tmp_path)
    metrics = visdrone_eval.evaluate(
        visdrone_eval.load_toolkit_inputs(dataset, results)
    )
    for key, expected in case.m3.items():
        assert metrics[key] == pytest.approx(expected, abs=1e-4)


octave = pytest.mark.skipif(find_octave() is None, reason="GNU Octave not found")


@octave
@pytest.mark.parametrize("case", [c for c in CASES if c.m3_oracle], ids=lambda c: c.id)
def test_m3_toolkit_matches_spec(case, tmp_path):
    dataset, results = write_toolkit_inputs(case, tmp_path)
    metrics = run_toolkit(dataset, results, tmp_path / "toolkit.csv")
    for key, expected in case.m3.items():
        assert metrics[key] == pytest.approx(expected, abs=1e-4)


@octave
def test_toolkit_fails_on_empty_detection_file(tmp_path):
    case = next(c for c in CASES if c.id == "C10c")
    dataset, results = write_toolkit_inputs(case, tmp_path)
    with pytest.raises(RuntimeError):
        run_toolkit(dataset, results, tmp_path / "toolkit.csv")


def test_m1_ap_matches_compute_ap_on_random_curves():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(1, 40))
        tpc = np.cumsum(rng.random(n) < 0.6)
        ranks = np.arange(1, n + 1)
        recall, precision = tpc / (tpc[-1] + rng.integers(0, 5) + 1e-9), tpc / ranks
        assert (
            ultralytics_parity.compute_ap(recall, precision)
            == compute_ap(recall, precision)[0]
        )


def test_m2_area_rule_counts_only_unmatched_out_of_range():
    case = next(c for c in CASES if c.id == "C7")
    result = coco_eval.evaluate(m2_images(case))
    assert result.excluded_by_area("all") == 0
    assert result.excluded_by_area("tiny") == 1
