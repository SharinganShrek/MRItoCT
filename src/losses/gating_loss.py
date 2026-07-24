"""Gating supervision losses."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatingBCELoss(nn.Module):
    """Binary soft gating supervision (bone-first)."""

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        p_pred: torch.Tensor,
        p_true: torch.Tensor,
        foreground: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Gate outputs probabilities (post-sigmoid); BCE is not AMP-safe.
        p_pred_f = p_pred.float()
        p_true_f = p_true.float()
        device_type = "cuda" if p_pred_f.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            if foreground is not None:
                m = foreground > 0.5
                if m.sum() == 0:
                    return p_pred_f.new_zeros(())
                return F.binary_cross_entropy(p_pred_f[m], p_true_f[m])
            return F.binary_cross_entropy(p_pred_f, p_true_f)


class GatingTVLoss(nn.Module):
    """Spatial total-variation smoothness on gate maps."""

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        # p: [B,1,D,H,W]
        dz = (p[:, :, 1:] - p[:, :, :-1]).abs().mean()
        dy = (p[:, :, :, 1:] - p[:, :, :, :-1]).abs().mean()
        dx = (p[:, :, :, :, 1:] - p[:, :, :, :, :-1]).abs().mean()
        return (dx + dy + dz) / 3.0


class GatingSoftDiceLoss(nn.Module):
    """Soft Dice on bone gate probabilities (1 - Dice)."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(
        self,
        p_pred: torch.Tensor,
        p_true: torch.Tensor,
        foreground: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p = p_pred.float()
        t = p_true.float()
        if foreground is not None:
            m = (foreground > 0.5).float()
            p = p * m
            t = t * m
        inter = (p * t).sum()
        denom = p.sum() + t.sum()
        dice = (2.0 * inter + self.eps) / (denom + self.eps)
        return 1.0 - dice
