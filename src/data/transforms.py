"""Light training-time intensity augmentations on MRI patches."""

from __future__ import annotations

from typing import Dict

import torch


def random_intensity_shift(mr: torch.Tensor, max_offset: float = 0.1, p: float = 0.2) -> torch.Tensor:
    if float(torch.rand(1).item()) > p:
        return mr
    offset = (torch.rand(1).item() * 2 - 1) * max_offset
    return mr + float(offset)


def random_gamma(mr: torch.Tensor, gamma_range=(0.8, 1.2), p: float = 0.2) -> torch.Tensor:
    if float(torch.rand(1).item()) > p:
        return mr
    g_lo, g_hi = gamma_range
    gamma = g_lo + (g_hi - g_lo) * float(torch.rand(1).item())
    # map [-1,1] -> [0,1], gamma, back
    x = (mr.clamp(-1, 1) + 1.0) * 0.5
    x = x.clamp(0, 1).pow(gamma)
    return x * 2.0 - 1.0


def augment_mri(mr: torch.Tensor, enabled: bool = True) -> torch.Tensor:
    if not enabled:
        return mr
    mr = random_intensity_shift(mr)
    mr = random_gamma(mr)
    return mr


def maybe_flip_pair(
    mr: torch.Tensor,
    ct_norm: torch.Tensor,
    ct_hu: torch.Tensor,
    foreground: torch.Tensor,
    p: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """Random flips along spatial dims (shared for all modalities)."""
    out = {"mr": mr, "ct_norm": ct_norm, "ct_hu": ct_hu, "foreground": foreground}
    for dim in (-1, -2, -3):
        if float(torch.rand(1).item()) < p:
            for k in out:
                out[k] = torch.flip(out[k], dims=(dim,))
    return out
