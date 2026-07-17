"""Voxel-wise reconstruction losses."""

from __future__ import annotations

import torch
import torch.nn as nn


class L1ReconstructionLoss(nn.Module):
    """Mean absolute error on normalized CT or HU space."""

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = reduction
        self.loss = nn.L1Loss(reduction=reduction)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}")
        return self.loss(pred, target)
