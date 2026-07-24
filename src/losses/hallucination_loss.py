"""False-positive / hallucination penalties for tissue experts."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.data.tissue_masks import soft_air_probability, soft_bone_probability


class HallucinationLoss(nn.Module):
    """``mean((1 - p_true) * p_pred)`` optionally intensity-weighted."""

    def __init__(self, intensity_weighted: bool = False, eps: float = 1e-6) -> None:
        super().__init__()
        self.intensity_weighted = bool(intensity_weighted)
        self.eps = float(eps)

    def forward(
        self,
        p_true: torch.Tensor,
        p_pred: torch.Tensor,
        pred_norm: torch.Tensor | None = None,
        target_norm: torch.Tensor | None = None,
        foreground: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w = (1.0 - p_true) * p_pred
        if foreground is not None:
            w = w * foreground
        if self.intensity_weighted:
            if pred_norm is None or target_norm is None:
                raise ValueError("intensity_weighted requires pred_norm and target_norm")
            abs_err = torch.abs(pred_norm - target_norm)
            denom = w.sum()
            if float(denom.detach().item()) < self.eps:
                return p_pred.new_zeros(())
            return (abs_err * w).sum() / (denom + self.eps)
        if foreground is not None:
            denom = foreground.sum().clamp_min(self.eps)
            return w.sum() / denom
        return w.mean()


class BoneFalsePositiveLoss(nn.Module):
    def __init__(
        self,
        bone_threshold_hu: float = 300.0,
        temperature_hu: float = 50.0,
        intensity_weighted: bool = False,
    ) -> None:
        super().__init__()
        self.bone_threshold_hu = float(bone_threshold_hu)
        self.temperature_hu = float(temperature_hu)
        self.core = HallucinationLoss(intensity_weighted=intensity_weighted)

    def forward(
        self,
        pred_hu: torch.Tensor,
        target_hu: torch.Tensor,
        pred_norm: torch.Tensor | None = None,
        target_norm: torch.Tensor | None = None,
        foreground: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p_true = soft_bone_probability(target_hu, self.bone_threshold_hu, self.temperature_hu)
        p_pred = soft_bone_probability(pred_hu, self.bone_threshold_hu, self.temperature_hu)
        return self.core(p_true, p_pred, pred_norm, target_norm, foreground)


class AirFalsePositiveLoss(nn.Module):
    def __init__(
        self,
        air_threshold_hu: float = -500.0,
        temperature_hu: float = 50.0,
        intensity_weighted: bool = False,
    ) -> None:
        super().__init__()
        self.air_threshold_hu = float(air_threshold_hu)
        self.temperature_hu = float(temperature_hu)
        self.core = HallucinationLoss(intensity_weighted=intensity_weighted)

    def forward(
        self,
        pred_hu: torch.Tensor,
        target_hu: torch.Tensor,
        pred_norm: torch.Tensor | None = None,
        target_norm: torch.Tensor | None = None,
        foreground: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p_true = soft_air_probability(target_hu, self.air_threshold_hu, self.temperature_hu)
        p_pred = soft_air_probability(pred_hu, self.air_threshold_hu, self.temperature_hu)
        return self.core(p_true, p_pred, pred_norm, target_norm, foreground)
