"""Hallucination and union-region tissue metrics (bone / air)."""

from __future__ import annotations

from typing import Dict, Optional

import torch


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


def _volume_voxels(mask: torch.Tensor) -> float:
    return float(mask.to(dtype=torch.float32).sum().item())


def bone_hallucination_metrics(
    pred_hu: torch.Tensor,
    gt_hu: torch.Tensor,
    foreground: torch.Tensor,
    bone_hu: float = 300.0,
    voxel_volume_mm3: float = 1.0,
) -> Dict[str, float]:
    """GT / predicted / union bone MAE plus FP/FN volumes and ratios."""
    if pred_hu.ndim == 4:
        pred_hu = pred_hu.unsqueeze(0)
        gt_hu = gt_hu.unsqueeze(0)
        foreground = foreground.unsqueeze(0)

    fg = foreground > 0.5
    gt_bone = (gt_hu > bone_hu) & fg
    pred_bone = (pred_hu > bone_hu) & fg
    union = gt_bone | pred_bone
    fp = pred_bone & ~gt_bone & fg
    fn = ~pred_bone & gt_bone & fg

    prec, rec = _precision_recall(pred_bone, gt_bone)
    gt_vol = _volume_voxels(gt_bone)
    pred_vol = _volume_voxels(pred_bone)
    ratio = float(pred_vol / (gt_vol + 1e-8))

    return {
        "bone_mae_hu": _safe_mae(pred_hu, gt_hu, gt_bone.float()),
        "gt_bone_mae_hu": _safe_mae(pred_hu, gt_hu, gt_bone.float()),
        "pred_bone_mae_hu": _safe_mae(pred_hu, gt_hu, pred_bone.float()),
        "union_bone_mae_hu": _safe_mae(pred_hu, gt_hu, union.float()),
        "bone_dice": _dice(pred_bone, gt_bone),
        "bone_precision": prec,
        "bone_recall": rec,
        "bone_fp_volume": _volume_voxels(fp) * float(voxel_volume_mm3),
        "bone_fn_volume": _volume_voxels(fn) * float(voxel_volume_mm3),
        "bone_volume_ratio": ratio,
    }


def air_hallucination_metrics(
    pred_hu: torch.Tensor,
    gt_hu: torch.Tensor,
    internal_air_gt: torch.Tensor,
    foreground: Optional[torch.Tensor] = None,
    air_hu: float = -500.0,
    voxel_volume_mm3: float = 1.0,
) -> Dict[str, float]:
    """Internal-air GT / pred / union metrics. ``internal_air_gt`` must exclude external air."""
    if pred_hu.ndim == 4:
        pred_hu = pred_hu.unsqueeze(0)
        gt_hu = gt_hu.unsqueeze(0)
        internal_air_gt = internal_air_gt.unsqueeze(0)
        if foreground is not None and foreground.ndim == 4:
            foreground = foreground.unsqueeze(0)

    gt_air = internal_air_gt > 0.5
    if foreground is not None:
        fg = foreground > 0.5
        pred_air = (pred_hu < air_hu) & fg
    else:
        pred_air = pred_hu < air_hu
    union = gt_air | pred_air
    fp = pred_air & ~gt_air
    fn = ~pred_air & gt_air
    prec, rec = _precision_recall(pred_air, gt_air)
    gt_vol = _volume_voxels(gt_air)
    pred_vol = _volume_voxels(pred_air)
    return {
        "air_mae_hu": _safe_mae(pred_hu, gt_hu, gt_air.float()),
        "gt_air_mae_hu": _safe_mae(pred_hu, gt_hu, gt_air.float()),
        "pred_air_mae_hu": _safe_mae(pred_hu, gt_hu, pred_air.float()),
        "union_air_mae_hu": _safe_mae(pred_hu, gt_hu, union.float()),
        "air_dice": _dice(pred_air, gt_air),
        "air_precision": prec,
        "air_recall": rec,
        "air_fp_volume": _volume_voxels(fp) * float(voxel_volume_mm3),
        "air_fn_volume": _volume_voxels(fn) * float(voxel_volume_mm3),
        "air_volume_ratio": float(pred_vol / (gt_vol + 1e-8)),
    }
