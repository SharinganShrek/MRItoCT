"""Differentiable union-region regression loss (normalized CT space)."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.data.tissue_masks import soft_bone_probability, union_probability


class UnionRegionLoss(nn.Module):
    """Weighted L1 with soft union weights from true and predicted tissue probs."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(
        self,
        pred_norm: torch.Tensor,
        target_norm: torch.Tensor,
        p_true: torch.Tensor,
        p_pred: torch.Tensor,
        foreground: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w = union_probability(p_true, p_pred)
        if foreground is not None:
            w = w * foreground
        denom = w.sum()
        if float(denom.detach().item()) < self.eps:
            return pred_norm.new_zeros(())
        return (torch.abs(pred_norm - target_norm) * w).sum() / (denom + self.eps)


class SoftBoneUnionLoss(nn.Module):
    """Convenience wrapper: build soft bone probs from HU then apply union L1 in norm space."""

    def __init__(
        self,
        bone_threshold_hu: float = 300.0,
        temperature_hu: float = 50.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.bone_threshold_hu = float(bone_threshold_hu)
        self.temperature_hu = float(temperature_hu)
        self.union = UnionRegionLoss(eps=eps)

    def forward(
        self,
        pred_norm: torch.Tensor,
        target_norm: torch.Tensor,
        pred_hu: torch.Tensor,
        target_hu: torch.Tensor,
        foreground: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p_true = soft_bone_probability(target_hu, self.bone_threshold_hu, self.temperature_hu)
        p_pred = soft_bone_probability(pred_hu, self.bone_threshold_hu, self.temperature_hu)
        return self.union(pred_norm, target_norm, p_true, p_pred, foreground)
