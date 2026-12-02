"""Normalized Wasserstein distance as a drop-in for the CIoU box term.

Xu, Wang, Yang et al., ISPRS Journal of Photogrammetry and Remote Sensing,
2022, arXiv:2206.13996. Equation (6) and the exponential normalization that
follows it. Assignment and the DFL term stay with Ultralytics.
"""

from __future__ import annotations

import torch
from ultralytics.utils.loss import BboxLoss

NWD_CONSTANT = 12.7


def nwd_similarity(
    box1: torch.Tensor, box2: torch.Tensor, constant: float
) -> torch.Tensor:
    """Similarity in (0, 1] for paired xyxy boxes. Identical boxes give 1."""
    wh1 = box1[..., 2:] - box1[..., :2]
    wh2 = box2[..., 2:] - box2[..., :2]
    center1 = (box1[..., :2] + box1[..., 2:]) * 0.5
    center2 = (box2[..., :2] + box2[..., 2:]) * 0.5
    delta = torch.cat((center1 - center2, (wh1 - wh2) * 0.5), dim=-1)
    distance = delta.square().sum(dim=-1, keepdim=True).clamp_min(0).sqrt()
    return torch.exp(-distance / constant)


def install_nwd_box_loss(constant: float = NWD_CONSTANT) -> None:
    """Replace the CIoU term. DFL still comes from the original forward."""
    original = BboxLoss.forward

    def forward(
        self,
        pred_dist,
        pred_bboxes,
        anchor_points,
        target_bboxes,
        target_scores,
        target_scores_sum,
        fg_mask,
        imgsz,
        stride,
    ):
        _loss_iou, loss_dfl = original(
            self,
            pred_dist,
            pred_bboxes,
            anchor_points,
            target_bboxes,
            target_scores,
            target_scores_sum,
            fg_mask,
            imgsz,
            stride,
        )
        del _loss_iou
        fg = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[fg].sum(-1, keepdim=True)
        similarity = nwd_similarity(pred_bboxes[fg], target_bboxes[fg], constant)
        loss_box = ((1.0 - similarity) * weight).sum() / target_scores_sum
        return loss_box, loss_dfl

    BboxLoss.forward = forward
