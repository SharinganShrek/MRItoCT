"""Penalize joint deviation from base outside dilated GT bone."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def dilate_mask(mask: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Binary morphological dilation via max-pool (odd kernel)."""
    k = int(kernel_size)
    if k <= 1:
        return mask
    if k % 2 == 0:
        k += 1
    pad = k // 2
    return F.max_pool3d(mask, kernel_size=k, stride=1, padding=pad)


class SoftTissuePreserveLoss(nn.Module):
    """``mean(|pred - base| * (1 - dilated_gt_bone) * foreground)``.

    Uses GT bone (hard or soft) so training can keep soft tissue near the base
    while still allowing corrections near the bone boundary via dilation.
    """

    def __init__(self, dilate_kernel: int = 3, eps: float = 1e-6) -> None:
        super().__init__()
        self.dilate_kernel = int(dilate_kernel)
        self.eps = float(eps)

    def forward(
        self,
        pred: torch.Tensor,
        base: torch.Tensor,
        p_true_bone: torch.Tensor,
        foreground: torch.Tensor | None = None,
        hard_threshold: float = 0.5,
    ) -> torch.Tensor:
        bone = (p_true_bone >= float(hard_threshold)).float()
        dilated = dilate_mask(bone, self.dilate_kernel)
        w = 1.0 - dilated
        if foreground is not None:
            w = w * foreground
            denom = w.sum().clamp_min(self.eps)
            return (torch.abs(pred - base) * w).sum() / denom
        denom = w.sum().clamp_min(self.eps)
        return (torch.abs(pred - base) * w).sum() / denom
