"""Soft tissue probability maps and hard HU tissue masks."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def soft_bone_probability(
    ct_hu: torch.Tensor,
    bone_threshold_hu: float = 300.0,
    temperature_hu: float = 50.0,
) -> torch.Tensor:
    return torch.sigmoid((ct_hu - bone_threshold_hu) / temperature_hu)


def soft_air_probability(
    ct_hu: torch.Tensor,
    air_threshold_hu: float = -500.0,
    temperature_hu: float = 50.0,
) -> torch.Tensor:
    return torch.sigmoid((air_threshold_hu - ct_hu) / temperature_hu)


def soft_tissue_probabilities(
    ct_hu: torch.Tensor,
    air_threshold_hu: float = -500.0,
    bone_threshold_hu: float = 300.0,
    temperature_hu: float = 50.0,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(p_air, p_soft, p_bone)`` summing to 1 along channel dim after stack."""
    t = temperature_hu
    p_bone = soft_bone_probability(ct_hu, bone_threshold_hu, t)
    p_air = soft_air_probability(ct_hu, air_threshold_hu, t)
    p_soft_raw = torch.sigmoid((ct_hu - air_threshold_hu) / t) * torch.sigmoid(
        (bone_threshold_hu - ct_hu) / t
    )
    stack = torch.stack([p_air, p_soft_raw, p_bone], dim=1)
    denom = stack.sum(dim=1, keepdim=True).clamp_min(eps)
    stack = stack / denom
    return stack[:, 0:1], stack[:, 1:2], stack[:, 2:3]


def hard_tissue_masks(
    ct_hu: torch.Tensor,
    foreground: Optional[torch.Tensor] = None,
    air_threshold_hu: float = -500.0,
    bone_threshold_hu: float = 300.0,
) -> Dict[str, torch.Tensor]:
    if foreground is None:
        fg = torch.ones_like(ct_hu, dtype=torch.bool)
    else:
        fg = foreground > 0.5
    air = (ct_hu < air_threshold_hu) & fg
    bone = (ct_hu > bone_threshold_hu) & fg
    soft = (ct_hu >= air_threshold_hu) & (ct_hu <= bone_threshold_hu) & fg
    return {
        "air": air.to(dtype=ct_hu.dtype),
        "soft": soft.to(dtype=ct_hu.dtype),
        "bone": bone.to(dtype=ct_hu.dtype),
        "foreground": fg.to(dtype=ct_hu.dtype),
    }


def union_probability(p_true: torch.Tensor, p_pred: torch.Tensor) -> torch.Tensor:
    """Differentiable union: ``1 - (1-p_true)*(1-p_pred)``."""
    return 1.0 - (1.0 - p_true) * (1.0 - p_pred)


def hu_delta_to_norm(delta_hu: float, hu_min: float = -1024.0, hu_max: float = 3071.0) -> float:
    """Convert HU residual magnitude to normalized ``[-1,1]`` CT scale."""
    return float(delta_hu) / (0.5 * (hu_max - hu_min))
