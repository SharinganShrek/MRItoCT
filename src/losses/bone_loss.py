"""Bone-aware reconstruction loss in HU space."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BoneAwareLoss(nn.Module):
    """Masked L1 over bone voxels; empty masks return 0 (no NaN).

    Modes:
      - ``hard``: binary mask ``CT_HU > threshold``
      - ``soft``: ``sigmoid((CT_HU - threshold) / temperature)``
    """

    def __init__(
        self,
        threshold_hu: float = 300.0,
        mode: str = "hard",
        temperature: float = 50.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.threshold_hu = float(threshold_hu)
        self.mode = mode
        self.temperature = float(temperature)
        self.eps = float(eps)

    def make_bone_weight(self, target_hu: torch.Tensor) -> torch.Tensor:
        if self.mode == "hard":
            return (target_hu > self.threshold_hu).to(dtype=target_hu.dtype)
        if self.mode == "soft":
            return torch.sigmoid((target_hu - self.threshold_hu) / self.temperature)
        raise ValueError(f"Unknown bone loss mode: {self.mode}")

    def forward(self, pred_hu: torch.Tensor, target_hu: torch.Tensor) -> torch.Tensor:
        if pred_hu.shape != target_hu.shape:
            raise ValueError(
                f"Shape mismatch: pred {tuple(pred_hu.shape)} vs target {tuple(target_hu.shape)}"
            )
        weight = self.make_bone_weight(target_hu)
        denom = weight.sum()
        if float(denom.item()) < self.eps:
            return pred_hu.new_zeros(())
        abs_err = torch.abs(pred_hu - target_hu) * weight
        return abs_err.sum() / (denom + self.eps)
