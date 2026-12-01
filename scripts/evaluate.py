"""Evaluate a captured run with M1, M2 and M3; check parity; bootstrap; errors.

Reads experiments/detection/<run>/eval/val_capture.npz written by
scripts/audit_val_limits.py. See docs/eval/metrics-spec.md.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --run experiments/detection/<run> --out docs/<run>/eval
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", r"D:\dev-cache\ultralytics")

import cv2
import numpy as np

from edge_brain.data.constants import CLASS_NAMES, RAW_SPLIT_DIRS
from edge_brain.eval import (
    bootstrap,
    coco_eval,
    error_analysis,
    ultralytics_parity,
    visdrone_eval,
)
from edge_brain.eval.boxes import clip_ltwh, xyxy_to_ltwh
from edge_brain.eval.capture import load_capture
from edge_brain.eval.octave import find_octave, run_toolkit
from edge_brain.eval.references import pycocotools_eval
from edge_brain.eval.report import refuse_control_overwrite, write_csv, write_json
from edge_brain.paths import EXPERIMENTS_DIR, PROJECT_ROOT, RAW_VISDRONE

PARITY_SEED = 0


def parity_subset(n_images: int, size: int) -> np.ndarray:
    rng = np.random.default_rng(PARITY_SEED)
    return np.sort(rng.choice(n_images, size=size, replace=False))


def slices(index: np.ndarray, n: int) -> list[slice]:
    bounds = np.searchsorted(index, np.arange(n + 1))
    return [slice(bounds[i], bounds[i + 1]) for i in range(n)]


def m1_inputs(arrays: dict) -> list[ultralytics_parity.ImageInput]:
    n = len(arrays["im_file"])
    pred, gt = slices(arrays["pred_img"], n), slices(arrays["gt_img"], n)
    return [
        ultralytics_parity.ImageInput(
            gt_xyxy=arrays["gt_in"][gt[i]],
            gt_cls=arrays["gt_cls"][gt[i]].astype(np.int64),
            pred_xyxy=arrays["pred_in"][pred[i]],
            conf=arrays["conf"][pred[i]],
            pred_cls=arrays["cls"][pred[i]].astype(np.int64),
        )
        for i in range(n)
    ]


def evaluate_m1(arrays: dict, meta: dict) -> tuple[dict, dict]:
    images = m1_inputs(arrays)
    tps = [ultralytics_parity.match_image(image) for image in images]
    ours = np.concatenate(tps)
    mismatched = int((ours != arrays["tp"]).any(axis=1).sum())
    data = ultralytics_parity.stack(images, tps)
    result = ultralytics_parity.class_ap(
        data["tp"], data["conf"], data["pred_cls"], data["target_cls"]
    )
    reference = np.asarray(meta["validator_all_ap"])
    summary = ultralytics_parity.summarize(result)
    parity = {
        "detections": int(len(ours)),
        "mismatched_detections": mismatched,
        "max_class_ap_diff": float(np.abs(result["ap"] - reference).max()),
        "map_diff": abs(summary["map"] - meta["validator_results"]["mAP50_95"]),
        "map50_diff": abs(summary["map50"] - meta["validator_results"]["mAP50"]),
    }
    metrics = {
        **summary,
        "operating_confidence": ultralytics_parity.max_f1_confidence(result),
        "class_ap50": dict(zip(CLASS_NAMES, result["ap"][:, 0])),
        "class_ap50_95": dict(zip(CLASS_NAMES, result["ap"].mean(axis=1))),
    }
    return metrics, parity


def build_sorted_inputs(arrays: dict, raw_dir: Path):
    """M2 inputs and raw VisDrone rows, in file-name order."""
    stems = np.array([Path(f).stem for f in arrays["im_file"]])
    order = np.argsort(stems, kind="stable")
    n = len(stems)
    pred, gt = slices(arrays["pred_img"], n), slices(arrays["gt_img"], n)
    coco_images, raw_images, paths, sizes, gt_count_mismatch = [], [], [], [], 0
    for i in order:
        height, width = (int(v) for v in arrays["ori_shape"][i])
        rows = visdrone_eval.read_rows(raw_dir / "annotations" / f"{stems[i]}.txt")
        objects = rows[(rows[:, 5] >= 1) & (rows[:, 5] <= 10)]
        boxes, keep = clip_ltwh(objects[:, :4], width, height)
        gt_count_mismatch += int(len(boxes) != gt[i].stop - gt[i].start)
        p = pred[i]
        coco_images.append(
            coco_eval.ImageInput(
                gt_ltwh=boxes,
                gt_category=objects[keep, 5].astype(np.int64),
                dt_ltwh=xyxy_to_ltwh(arrays["pred_orig"][p]),
                dt_score=arrays["conf"][p].astype(np.float64),
                dt_category=arrays["cls"][p].astype(np.int64) + 1,
            )
        )
        raw_images.append(
            visdrone_eval.ImageInput(stems[i], width, height, rows, np.zeros((0, 8)))
        )
        paths.append(str(arrays["im_file"][i]))
        sizes.append((width, height))
    return stems[order], coco_images, raw_images, paths, sizes, gt_count_mismatch


def write_visdrone_results(stems, coco_images, results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    for stem, image in zip(stems, coco_images):
        (results_dir / f"{stem}.txt").write_text(
            visdrone_eval.format_detection_rows(
                image.dt_ltwh, image.dt_score, image.dt_category
            ),
            encoding="utf-8",
        )


def coco_summary(result: coco_eval.CocoResult) -> list[dict]:
    rows = []
    for area in coco_eval.AREA_RANGES:
        rows.append(
            {
                "area": area,
                "AP@500": result.ap(area, 500),
                "AP50@500": result.ap(area, 500, iou=0.5),
                "AP75@500": result.ap(area, 500, iou=0.75),
                "AR@500": result.ar(area, 500),
                "AP@100": result.ap(area, 100),
                "AR@100": result.ar(area, 100),
                "excluded_by_area_rule": result.excluded_by_area(area),
            }
        )
    return rows


def m2_parity(coco_images, sizes, subset) -> dict:
    images = [coco_images[i] for i in subset]
    started = time.perf_counter()
    ours = coco_eval.evaluate(images)
    ours_seconds = time.perf_counter() - started
    started = time.perf_counter()
    precision, recall = pycocotools_eval(images, [sizes[i] for i in subset])
    reference_seconds = time.perf_counter() - started
    return {
        "images": len(subset),
        "max_precision_diff": float(np.abs(ours.precision - precision).max()),
        "max_recall_diff": float(np.abs(ours.recall - recall).max()),
        "sentinel_mismatch": int(((ours.precision == -1) != (precision == -1)).sum()),
        "ours_seconds": round(ours_seconds, 1),
        "pycocotools_seconds": round(reference_seconds, 1),
        "ap_all_ours": ours.ap("all"),
        "ap_tiny_ours": ours.ap("tiny"),
    }


def m3_parity(stems, raw_dir: Path, results_dir: Path, subset, work: Path) -> dict:
    root = work / "parity_m3"
    shutil.rmtree(root, ignore_errors=True)
    dataset, results = root / "dataset", root / "results"
    for folder in (dataset / "annotations", dataset / "images", results):
        folder.mkdir(parents=True)
    for i in subset:
        stem = stems[i]
        shutil.copy2(raw_dir / "annotations" / f"{stem}.txt", dataset / "annotations")
        shutil.copy2(raw_dir / "images" / f"{stem}.jpg", dataset / "images")
        shutil.copy2(results_dir / f"{stem}.txt", results)
    ours = visdrone_eval.evaluate(visdrone_eval.load_toolkit_inputs(dataset, results))
    if find_octave() is None:
        return {"images": len(subset), "skipped": "GNU Octave not found"}
    started = time.perf_counter()
    toolkit = run_toolkit(dataset, results, root / "toolkit.csv")
    seconds = time.perf_counter() - started
    keys = ("AP_all", "AP_50", "AP_75", "AR_1", "AR_10", "AR_100", "AR_500")
    return {
        "images": len(subset),
        "toolkit": toolkit,
        "ours": {k: ours[k] for k in keys},
        "max_abs_diff": max(abs(toolkit[k] - ours[k]) for k in keys),
        "toolkit_seconds": round(seconds, 1),
    }


def error_outputs(errors, coco_images, paths, out: Path) -> dict:
    names = {i + 1: name for i, name in enumerate(CLASS_NAMES)}
    fn_rows = []
    for cat, name in names.items():
        for bin_name in ("tiny", "small", "medium", "large"):
            sel = (errors.gt_category == cat) & (errors.gt_bin == bin_name)
            total = int(sel.sum())
            missed = int((sel & ~errors.gt_matched).sum())
            fn_rows.append(
                {
                    "category": name,
                    "size": bin_name,
                    "gt": total,
                    "fn": missed,
                    "recall": (total - missed) / total if total else None,
                }
            )
    fp_area = errors.fp_box[:, 2] * errors.fp_box[:, 3]
    fp_bins = error_analysis.size_bin(fp_area)
    fp_rows = []
    for cat, name in names.items():
        row = {"category": name}
        for kind in error_analysis.FP_TYPES:
            row[kind] = int(
                ((errors.fp_category == cat) & (errors.fp_type == kind)).sum()
            )
        row["dropped_by_visdrone_regions"] = int(
            ((errors.fp_category == cat) & errors.fp_dropped_by_visdrone).sum()
        )
        fp_rows.append(row)
    fp_size_rows = [
        {
            "size": bin_name,
            **{
                kind: int(((fp_bins == bin_name) & (errors.fp_type == kind)).sum())
                for kind in error_analysis.FP_TYPES
            },
        }
        for bin_name in ("tiny", "small", "medium", "large")
    ]
    write_csv(out / "fn_by_class_size.csv", fn_rows)
    write_csv(out / "fp_by_class_type.csv", fp_rows)
    write_csv(out / "fp_by_size_type.csv", fp_size_rows)

    rng = np.random.default_rng(0)
    small = np.flatnonzero(
        np.isin(
            error_analysis.size_bin(errors.fn_box[:, 2] * errors.fn_box[:, 3]),
            ("tiny", "small"),
        )
    )
    picks = rng.choice(small, size=min(32, len(small)), replace=False)
    fn_entries = [
        (
            int(errors.fn_image[k]),
            errors.fn_box[k],
            f"FN {names[int(errors.fn_category[k])]}",
        )
        for k in picks
    ]
    top = np.argsort(-errors.fp_score, kind="stable")[:32]
    fp_entries = [
        (
            int(errors.fp_image[k]),
            errors.fp_box[k],
            f"{errors.fp_type[k][:5]} {names[int(errors.fp_category[k])][:7]} "
            f"{errors.fp_score[k]:.2f}",
        )
        for k in top
    ]
    cv2.imwrite(
        str(out / "fn_tiny_small.jpg"),
        error_analysis.crop_grid(paths, fn_entries, (0, 200, 0)),
    )
    cv2.imwrite(
        str(out / "fp_most_confident.jpg"),
        error_analysis.crop_grid(paths, fp_entries, (0, 0, 230)),
    )
    fp_types = {
        kind: int((errors.fp_type == kind).sum()) for kind in error_analysis.FP_TYPES
    }
    return {
        "tp": errors.tp_count,
        "fp": int(len(errors.fp_type)),
        "fn": int((~errors.gt_matched).sum()),
        "fp_types": fp_types,
        "fp_dropped_by_visdrone_regions": int(errors.fp_dropped_by_visdrone.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        default=EXPERIMENTS_DIR / "detection" / "visdrone_yolo11n_baseline",
    )
    parser.add_argument(
        "--out", type=Path, default=PROJECT_ROOT / "docs" / "baseline" / "eval"
    )
    parser.add_argument("--split", default="val", choices=("val", "test-dev"))
    parser.add_argument(
        "--final-holdout", action="store_true", help="Allow test-dev. Once, at the end."
    )
    parser.add_argument(
        "--m2-parity-images", type=int, default=0, help="0 means every image."
    )
    parser.add_argument(
        "--m3-parity-images",
        type=int,
        default=50,
        help="The toolkit runs interpreted loops: about 10 s per image under Octave.",
    )
    parser.add_argument(
        "--skip-m3-parity", action="store_true", help="Keep the stored M3 parity."
    )
    parser.add_argument("--bootstrap", type=int, default=bootstrap.N_BOOT)
    parser.add_argument(
        "--skip-parity", action="store_true", help="Keep the existing parity.json."
    )
    parser.add_argument(
        "--reuse-bootstrap",
        action="store_true",
        help="Load bootstrap_samples.npz instead of resampling.",
    )
    args = parser.parse_args()
    args.run = args.run.resolve()
    baseline_run = EXPERIMENTS_DIR / "detection" / "visdrone_yolo11n_baseline"
    refuse_control_overwrite(
        args.run,
        args.out,
        baseline_run,
        PROJECT_ROOT / "docs" / "baseline" / "eval",
    )
    if args.split == "test-dev" and not args.final_holdout:
        raise SystemExit(
            "test-dev is the held-out split; pass --final-holdout to evaluate it"
        )

    work = args.run / "eval"
    arrays, meta = load_capture(work / f"{args.split}_capture.npz")
    raw_dir = RAW_VISDRONE / RAW_SPLIT_DIRS[args.split]
    args.out.mkdir(parents=True, exist_ok=True)
    timings = {}

    started = time.perf_counter()
    m1, m1_parity = evaluate_m1(arrays, meta)
    timings["m1"] = time.perf_counter() - started
    print("M1", m1["map"], m1["map50"], m1_parity)

    stems, coco_images, raw_images, paths, sizes, gt_mismatch = build_sorted_inputs(
        arrays, raw_dir
    )
    started = time.perf_counter()
    coco_prepared = coco_eval.prepare(coco_images)
    coco_result = coco_eval.accumulate(coco_prepared)
    timings["m2"] = time.perf_counter() - started
    m2_rows = coco_summary(coco_result)
    print("M2", m2_rows[0])

    results_dir = work / "visdrone_results"
    write_visdrone_results(stems, coco_images, results_dir)
    started = time.perf_counter()
    visdrone_images = visdrone_eval.load_toolkit_inputs(raw_dir, results_dir)
    visdrone_prepared = visdrone_eval.prepare(visdrone_images)
    m3 = visdrone_eval.accumulate(*visdrone_prepared)
    timings["m3"] = time.perf_counter() - started
    print("M3", {k: v for k, v in m3.items() if not isinstance(v, dict)})

    parity_path = args.out / "parity.json"
    parity = (
        json.loads(parity_path.read_text(encoding="utf-8"))
        if parity_path.exists()
        else {}
    )
    parity.update({"m1": m1_parity, "gt_count_mismatched_images": gt_mismatch})
    if not args.skip_parity:
        n = len(stems)
        m2_subset = (
            np.arange(n)
            if args.m2_parity_images in (0, n)
            else parity_subset(n, args.m2_parity_images)
        )
        parity["m2"] = {
            "subset_seed": PARITY_SEED,
            **m2_parity(coco_images, sizes, m2_subset),
        }
        print("M2 parity", parity["m2"])
        if not args.skip_m3_parity:
            m3_subset = parity_subset(n, args.m3_parity_images)
            parity["m3"] = {
                "subset_seed": PARITY_SEED,
                "subset": [str(stems[i]) for i in m3_subset],
                **m3_parity(stems, raw_dir, results_dir, m3_subset, work),
            }
            print("M3 parity", parity["m3"])
    write_json(parity_path, parity)

    samples_path = work / "bootstrap_samples.npz"
    started = time.perf_counter()
    if args.reuse_bootstrap and samples_path.exists():
        with np.load(samples_path) as saved:
            if not (saved["stems"] == stems).all():
                raise SystemExit(
                    "bootstrap_samples.npz was made on a different image list"
                )
            samples = {k: saved[k] for k in saved.files if k != "stems"}
    else:
        weights = bootstrap.resample_weights(len(stems), args.bootstrap)
        samples = bootstrap.sample(coco_prepared, visdrone_prepared, weights)
        np.savez_compressed(samples_path, stems=stems, **samples)
    timings["bootstrap"] = time.perf_counter() - started
    intervals = {
        key: {"low": low, "high": high}
        for key, values in samples.items()
        for low, high in [bootstrap.percentile_interval(values)]
    }

    errors = error_analysis.analyze(coco_images, raw_images, m1["operating_confidence"])
    error_summary = error_outputs(errors, coco_images, paths, args.out)

    write_json(args.out / "m1.json", m1)
    write_csv(args.out / "m2_by_area.csv", m2_rows)
    write_csv(
        args.out / "m2_class_ap.csv",
        [
            {
                "class": name,
                **{
                    area: coco_result.class_ap(area)[k]
                    for area in coco_eval.AREA_RANGES
                },
            }
            for k, name in enumerate(CLASS_NAMES)
        ],
    )
    write_json(args.out / "m3.json", m3)
    write_json(
        args.out / "summary.json",
        {
            "run": str(args.run.relative_to(PROJECT_ROOT)),
            "capture_settings": meta["settings"],
            "m1": {"mAP50_95": m1["map"], "mAP50": m1["map50"]},
            "m2": {row["area"]: row for row in m2_rows},
            "m3": {k: v for k, v in m3.items() if not isinstance(v, dict)},
            "bootstrap": {
                "seed": bootstrap.SEED,
                "resamples": args.bootstrap,
                "intervals": intervals,
            },
            "operating_confidence": m1["operating_confidence"],
            "errors": error_summary,
            "timings_seconds": {k: round(v, 1) for k, v in timings.items()},
        },
    )
    print("done", timings)


if __name__ == "__main__":
    main()
