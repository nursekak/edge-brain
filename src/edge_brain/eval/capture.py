"""Capture predictions from inside the Ultralytics detection validator.

M1, M2 and M3 all read this capture. Letterbox, NMS, thresholds and class ids
are the validator's own, so no metric depends on a second inference path.
Callers must set YOLO_CONFIG_DIR before the first Ultralytics import.
"""

from __future__ import annotations

import contextlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import LOGGER, ops
from ultralytics.utils import nms as nms_module

_NMS_INPUTS: list[int] = []


@contextlib.contextmanager
def traced_nms():
    """Record how many boxes reach `nms_boxes`, after the `max_nms` cut.

    The wrapper returns the original result untouched.
    """
    original = nms_module.nms_boxes

    def traced(boxes, scores, iou, rotated=False):
        _NMS_INPUTS.append(int(boxes.shape[0]))
        return original(boxes, scores, iou, rotated=rotated)

    nms_module.nms_boxes = traced
    try:
        yield
    finally:
        nms_module.nms_boxes = original


class _NmsWarningCounter(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.time_limit = 0

    def emit(self, record: logging.LogRecord) -> None:
        if "NMS time limit" in record.getMessage():
            self.time_limit += 1


class CaptureValidator(DetectionValidator):
    """DetectionValidator that records counts and, optionally, every prediction."""

    def __init__(self, *args: Any, keep_predictions: bool = True, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.keep_predictions = keep_predictions
        self.images: list[dict[str, Any]] = []
        self.effective_max_det: int | None = None
        self.end2end_flag: bool | None = None
        self._batch_counts: list[tuple[int, int]] = []
        self._si = 0

    def init_metrics(self, model: nn.Module) -> None:
        super().init_metrics(model)
        self.effective_max_det = int(self.args.max_det)
        self.end2end_flag = bool(self.end2end)
        self.images = []

    def postprocess(self, preds):
        raw = preds[0] if isinstance(preds, (list, tuple)) else preds
        nc = raw.shape[1] - 4
        # Same test as non_max_suppression with multi_label: every (box, class)
        # pair whose score exceeds conf becomes a candidate.
        candidates = (raw[:, 4 : 4 + nc, :] > self.args.conf).sum(dim=(1, 2)).tolist()
        _NMS_INPUTS.clear()
        outputs = super().postprocess(preds)
        fed = iter(list(_NMS_INPUTS))
        # Images without candidates never call nms_boxes; -1 marks an image the
        # NMS time limit skipped.
        entered = [next(fed, -1) if count > 0 else 0 for count in candidates]
        self._batch_counts = list(zip(candidates, entered, strict=True))
        return outputs

    def _prepare_batch(self, si: int, batch: dict[str, Any]) -> dict[str, Any]:
        self._si = si
        return super()._prepare_batch(si, batch)

    def _process_batch(self, preds, batch):
        result = super()._process_batch(preds, batch)
        candidates, entered = self._batch_counts[self._si]
        (ratio_h, ratio_w), (pad_w, pad_h) = batch["ratio_pad"]
        record: dict[str, Any] = {
            "im_file": str(batch["im_file"]),
            "ori_shape": [int(v) for v in batch["ori_shape"]],
            "input_shape": [int(v) for v in batch["imgsz"]],
            "ratio_pad": [float(ratio_h), float(ratio_w), float(pad_w), float(pad_h)],
            "candidates": int(candidates),
            "entered_nms": int(entered),
            "n_pred": int(preds["cls"].shape[0]),
        }
        if self.keep_predictions:
            # Boxes leave NMS in fp16 under quantize=16. Scaling in fp32 keeps
            # sub-pixel precision on 2000-pixel frames.
            original = ops.scale_boxes(
                batch["imgsz"],
                preds["bboxes"].float().clone(),
                batch["ori_shape"],
                ratio_pad=batch["ratio_pad"],
            )
            record.update(
                pred_in=preds["bboxes"].float().cpu().numpy(),
                pred_orig=original.float().cpu().numpy(),
                conf=preds["conf"].float().cpu().numpy(),
                cls=preds["cls"].cpu().numpy().astype(np.int16),
                gt_in=batch["bboxes"].float().cpu().numpy(),
                gt_cls=batch["cls"].cpu().numpy().astype(np.int16),
                tp=np.asarray(result["tp"], dtype=bool),
            )
        self.images.append(record)
        return result


def validation_args(
    weights: Path,
    data_yaml: Path,
    *,
    max_det: int,
    imgsz: int = 640,
    batch: int = 8,
    quantize: int | None = 16,
) -> dict[str, Any]:
    return {
        "task": "detect",
        "mode": "val",
        "model": str(weights),
        "data": str(data_yaml),
        "imgsz": imgsz,
        "batch": batch,
        "quantize": quantize,
        "max_det": max_det,
        "rect": True,
        "workers": 0,
        "device": 0,
        "plots": False,
        "save_json": False,
        "split": "val",
        "verbose": False,
    }


def run_validation(
    weights: Path,
    data_yaml: Path,
    save_dir: Path,
    *,
    max_det: int,
    keep_predictions: bool = True,
    hooks: bool = True,
    imgsz: int = 640,
    batch: int = 8,
    quantize: int | None = 16,
) -> tuple[DetectionValidator, dict[str, float], int]:
    """Standalone validation as `YOLO.val` runs it, with optional hooks."""
    args = validation_args(
        weights, data_yaml, max_det=max_det, imgsz=imgsz, batch=batch, quantize=quantize
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    validator_cls = CaptureValidator if hooks else DetectionValidator
    kwargs = {"keep_predictions": keep_predictions} if hooks else {}
    validator = validator_cls(args=args, save_dir=save_dir, **kwargs)
    counter = _NmsWarningCounter()
    LOGGER.addHandler(counter)
    try:
        trace = traced_nms() if hooks else contextlib.nullcontext()
        with trace:
            stats = validator(model=YOLO(str(weights)).model)
    finally:
        LOGGER.removeHandler(counter)
    return validator, stats, counter.time_limit


class _LossFreeModel(nn.Module):
    """Training-time validation calls `model.loss`; the audit needs no loss."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.names = model.names
        self.stride = model.stride

    def forward(self, x, augment: bool = False):
        return self.model(x)

    def loss(self, batch, preds):
        zero = torch.zeros((), device=batch["img"].device)
        return None, {"box": zero, "cls": zero, "dfl": zero}


def run_trainer_style_validation(
    weights: Path,
    data_yaml: Path,
    save_dir: Path,
    *,
    max_det: int,
    batch: int = 8,
    imgsz: int = 640,
) -> dict[str, float]:
    """Validate the way the trainer does after each epoch.

    The trainer passes its EMA model: fp32 weights, Conv and BatchNorm not
    fused, fp16 inputs under autocast. Standalone validation fuses layers and
    casts weights to fp16 instead.
    """
    device = torch.device("cuda:0")
    model = _LossFreeModel(YOLO(str(weights)).model.float()).to(device)
    data = check_det_dataset(str(data_yaml))
    zero = torch.zeros((), device=device)
    trainer = SimpleNamespace(
        ema=SimpleNamespace(ema=model),
        device=device,
        data=data,
        amp=True,
        loss_items={"box": zero, "cls": zero, "dfl": zero},
        stopper=SimpleNamespace(possible_stop=False),
        epoch=0,
        epochs=2,
        world_size=1,
        label_loss_items=lambda loss, prefix="val": {},
    )
    args = validation_args(
        weights, data_yaml, max_det=max_det, imgsz=imgsz, batch=batch, quantize=None
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    validator = DetectionValidator(args=args, save_dir=save_dir)
    validator.training = True
    validator.data = data
    validator.device = device
    validator.stride = max(int(model.stride.max()), 32)
    validator.names = model.names
    validator.dataloader = validator.get_dataloader(data["val"], batch)
    return validator(trainer=trainer)


def save_capture(path: Path, validator: CaptureValidator, meta: dict[str, Any]) -> None:
    images = validator.images
    image_fields = (
        "ori_shape",
        "input_shape",
        "ratio_pad",
        "candidates",
        "entered_nms",
        "n_pred",
    )
    arrays: dict[str, np.ndarray] = {
        "im_file": np.array([record["im_file"] for record in images]),
        **{
            name: np.array([record[name] for record in images]) for name in image_fields
        },
    }
    for prefix, fields in (
        ("pred", ("pred_in", "pred_orig", "conf", "cls", "tp")),
        ("gt", ("gt_in", "gt_cls")),
    ):
        sizes = [len(record[fields[0]]) for record in images]
        arrays[f"{prefix}_img"] = np.repeat(
            np.arange(len(images), dtype=np.int32), sizes
        )
        for name in fields:
            arrays[name] = np.concatenate([record[name] for record in images], axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_capture(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as handle:
        arrays = {name: handle[name] for name in handle.files}
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return arrays, meta


def detect_head_end2end(weights: Path) -> dict[str, Any]:
    head = YOLO(str(weights)).model.model[-1]
    return {
        "head": type(head).__name__,
        "end2end": bool(getattr(head, "end2end", False)),
    }
