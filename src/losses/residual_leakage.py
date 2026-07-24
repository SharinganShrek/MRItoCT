"""Penalize residual corrections outside the expert's tissue region."""

from __future__ import annotations

import torch
import torch.nn as nn


class ResidualLeakageLoss(nn.Module):
    """``mean(|delta| * (1 - p_true) * foreground)``."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(
        self,
        delta: torch.Tensor,
        p_true: torch.Tensor,
        foreground: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w = 1.0 - p_true
        if foreground is not None:
            w = w * foreground
            denom = foreground.sum().clamp_min(self.eps)
            return (torch.abs(delta) * w).sum() / denom
        return (torch.abs(delta) * w).mean()
