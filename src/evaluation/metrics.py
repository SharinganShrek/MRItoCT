"""Global image similarity metrics in HU space."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from src.evaluation.tissue_metrics import tissue_region_metrics
from src.losses.ssim_loss import SSIM3D


def _masked_mae(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> float:
    m = mask > 0.5
    if m.sum() == 0:
        return float("nan")
    return float(torch.abs(pred[m] - gt[m]).mean().item())


def _masked_rmse(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> float:
    m = mask > 0.5
    if m.sum() == 0:
        return float("nan")
    return float(torch.sqrt(((pred[m] - gt[m]) ** 2).mean()).item())


def _psnr(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor, data_range: float) -> float:
    m = mask > 0.5
    if m.sum() == 0:
        return float("nan")
    mse = float(((pred[m] - gt[m]) ** 2).mean().item())
    if mse <= 0:
        return 99.0
    return float(10.0 * np.log10((data_range**2) / mse))


def _pearson(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> float:
    m = mask > 0.5
    if int(m.sum().item()) < 3:
        return float("nan")
    p = pred[m].float()
    g = gt[m].float()
    p = p - p.mean()
    g = g - g.mean()
    den = torch.sqrt((p**2).sum() * (g**2).sum()) + 1e-8
    return float((p * g).sum().item() / den.item())


def compute_volume_metrics(
    pred_hu: torch.Tensor,
    gt_hu: torch.Tensor,
    foreground: Optional[torch.Tensor] = None,
    air_hu: float = -500.0,
    soft_max_hu: float = 300.0,
    bone_hu: float = 300.0,
) -> Dict[str, float]:
    """Compute patient-level metrics. Inputs are HU tensors ``[B,C,D,H,W]`` or ``[C,D,H,W]``."""
    if pred_hu.ndim == 4:
        pred_hu = pred_hu.unsqueeze(0)
        gt_hu = gt_hu.unsqueeze(0)
        if foreground is not None and foreground.ndim == 4:
            foreground = foreground.unsqueeze(0)
    pred = pred_hu.float()
    gt = gt_hu.float()
    if foreground is None:
        mask = torch.ones_like(gt)
    else:
        mask = foreground.float()

    # normalize CT to [-1,1]-like for SSIM using a wide HU window
    hu_min, hu_max = -1000.0, 2000.0
    pred_n = 2 * (pred.clamp(hu_min, hu_max) - hu_min) / (hu_max - hu_min) - 1
    gt_n = 2 * (gt.clamp(hu_min, hu_max) - hu_min) / (hu_max - hu_min) - 1
    ssim_mod = SSIM3D(window_size=7, data_range=2.0)
    ssim_val = float(ssim_mod(pred_n, gt_n).item())

    metrics: Dict[str, float] = {
        "mae_hu": _masked_mae(pred, gt, mask),
        "rmse_hu": _masked_rmse(pred, gt, mask),
        "psnr": _psnr(pred, gt, mask, data_range=hu_max - hu_min),
        "ssim": ssim_val,
        "pearson": _pearson(pred, gt, mask),
    }
    metrics.update(
        tissue_region_metrics(
            pred, gt, mask, air_hu=air_hu, soft_max_hu=soft_max_hu, bone_hu=bone_hu
        )
    )
    return metrics


def aggregate_metric_dicts(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = sorted({k for r in rows for k in r.keys()})
    out: Dict[str, float] = {}
    for k in keys:
        vals = np.array([r[k] for r in rows if k in r and np.isfinite(r[k])], dtype=np.float64)
        if vals.size == 0:
            continue
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
        out[f"{k}_median"] = float(np.median(vals))
        q1, q3 = np.percentile(vals, [25, 75])
        out[f"{k}_iqr"] = float(q3 - q1)
    return out
