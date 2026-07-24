"""Gating quality metrics."""

from __future__ import annotations

from typing import Dict

import torch


def gating_metrics(p_pred: torch.Tensor, p_true: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    """Binary gate metrics from soft maps."""
    pred = p_pred > threshold
    true = p_true > threshold
    tp = (pred & true).sum().float()
    fp = (pred & ~true).sum().float()
    fn = (~pred & true).sum().float()
    tn = (~pred & ~true).sum().float()
    prec = float((tp / (tp + fp + 1e-8)).item())
    rec = float((tp / (tp + fn + 1e-8)).item())
    dice = float((2 * tp / (2 * tp + fp + fn + 1e-8)).item())
    # entropy of predicted gate
    p = p_pred.clamp(1e-6, 1 - 1e-6)
    ent = float((-(p * p.log() + (1 - p) * (1 - p).log())).mean().item())
    return {
        "gate_precision": prec,
        "gate_recall": rec,
        "gate_dice": dice,
        "gate_mean_p": float(p_pred.mean().item()),
        "gate_entropy": ent,
        "gate_tp": float(tp.item()),
        "gate_fp": float(fp.item()),
        "gate_fn": float(fn.item()),
        "gate_tn": float(tn.item()),
    }
