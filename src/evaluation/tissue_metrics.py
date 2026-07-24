"""Tissue-specific MAE / Dice / edge metrics."""

from __future__ import annotations

from typing import Dict, Optional

import torch

from src.evaluation.hallucination_metrics import bone_hallucination_metrics
from src.losses.edge_loss import EdgeLoss


def _safe_mae(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> float:
    m = mask > 0.5
    if m.sum() == 0:
        return float("nan")
    return float(torch.abs(pred[m] - gt[m]).mean().item())


def _dice(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a > 0.5
    b = b > 0.5
    inter = (a & b).sum().float()
    denom = a.sum().float() + b.sum().float()
    if denom == 0:
        return float("nan")
    return float((2 * inter / denom).item())


def _precision_recall(pred: torch.Tensor, gt: torch.Tensor) -> tuple[float, float]:
    p = pred > 0.5
    g = gt > 0.5
    tp = (p & g).sum().float()
    fp = (p & ~g).sum().float()
    fn = (~p & g).sum().float()
    prec = float((tp / (tp + fp + 1e-8)).item())
    rec = float((tp / (tp + fn + 1e-8)).item())
    return prec, rec


def tissue_region_metrics(
    pred_hu: torch.Tensor,
    gt_hu: torch.Tensor,
    foreground: torch.Tensor,
    air_hu: float = -500.0,
    soft_max_hu: float = 300.0,
    bone_hu: float = 300.0,
    internal_air: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    fg = foreground > 0.5
    if internal_air is not None:
        air_m = (internal_air > 0.5) & fg
    else:
        air_m = (gt_hu < air_hu) & fg
    bone_m = (gt_hu > bone_hu) & fg
    soft_m = (gt_hu >= air_hu) & (gt_hu <= soft_max_hu) & fg

    pred_air = pred_hu < air_hu
    gt_air = air_m
    pred_bone = pred_hu > bone_hu
    gt_bone = gt_hu > bone_hu

    bone_prec, bone_rec = _precision_recall(pred_bone & fg, gt_bone & fg)

    edge = EdgeLoss(use_official=True)
    with torch.no_grad():
        edge_err = float(edge(pred_hu / 1000.0, gt_hu / 1000.0).item())

    out: Dict[str, float] = {
        "air_mae_hu": _safe_mae(pred_hu, gt_hu, air_m.float()),
        "soft_mae_hu": _safe_mae(pred_hu, gt_hu, soft_m.float()),
        "bone_mae_hu": _safe_mae(pred_hu, gt_hu, bone_m.float()),
        "air_dice": _dice(pred_air & fg, gt_air),
        "bone_dice": _dice(pred_bone & fg, gt_bone & fg),
        "bone_precision": bone_prec,
        "bone_recall": bone_rec,
        "edge_mae": edge_err,
    }
    out.update(bone_hallucination_metrics(pred_hu, gt_hu, foreground, bone_hu=bone_hu))
    return out
