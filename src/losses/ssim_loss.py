"""3D SSIM loss with safe window sizing for small patches."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_kernel_1d(window_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    return g / g.sum()


def _gaussian_kernel_3d(window_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    g = _gaussian_kernel_1d(window_size, sigma, device, dtype)
    kernel = g[:, None, None] * g[None, :, None] * g[None, None, :]
    kernel = kernel / kernel.sum()
    return kernel.view(1, 1, window_size, window_size, window_size)


class SSIM3D(nn.Module):
    """Differentiable 3D SSIM. Returns SSIM in ``[0, 1]`` (higher is better)."""

    def __init__(self, window_size: int = 7, sigma: float = 1.5, data_range: float = 2.0) -> None:
        super().__init__()
        self.window_size = int(window_size)
        self.sigma = float(sigma)
        self.data_range = float(data_range)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}")
        # Adapt window to spatial size
        spatial = pred.shape[-3:]
        win = min(self.window_size, *[int(s) for s in spatial])
        if win % 2 == 0:
            win -= 1
        if win < 3:
            # Degenerate: fall back to correlation-like proxy
            pred_f = pred.float().reshape(pred.shape[0], -1)
            tgt_f = target.float().reshape(target.shape[0], -1)
            pred_f = pred_f - pred_f.mean(dim=1, keepdim=True)
            tgt_f = tgt_f - tgt_f.mean(dim=1, keepdim=True)
            num = (pred_f * tgt_f).sum(dim=1)
            den = torch.sqrt((pred_f**2).sum(dim=1) * (tgt_f**2).sum(dim=1) + 1e-8)
            return (num / den).mean().clamp(-1, 1) * 0.5 + 0.5

        pred_f = pred.float()
        target_f = target.float()
        channel = pred_f.shape[1]
        kernel = _gaussian_kernel_3d(win, self.sigma, pred_f.device, pred_f.dtype)
        kernel = kernel.repeat(channel, 1, 1, 1, 1)
        pad = win // 2

        mu1 = F.conv3d(pred_f, kernel, padding=pad, groups=channel)
        mu2 = F.conv3d(target_f, kernel, padding=pad, groups=channel)
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        sigma1_sq = F.conv3d(pred_f * pred_f, kernel, padding=pad, groups=channel) - mu1_sq
        sigma2_sq = F.conv3d(target_f * target_f, kernel, padding=pad, groups=channel) - mu2_sq
        sigma12 = F.conv3d(pred_f * target_f, kernel, padding=pad, groups=channel) - mu1_mu2

        C1 = (0.01 * self.data_range) ** 2
        C2 = (0.03 * self.data_range) ** 2
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2) + 1e-8
        )
        return ssim_map.mean()


class SSIMLoss(nn.Module):
    """``L_ssim = 1 - SSIM``."""

    def __init__(self, window_size: int = 7, sigma: float = 1.5, data_range: float = 2.0) -> None:
        super().__init__()
        self.ssim = SSIM3D(window_size=window_size, sigma=sigma, data_range=data_range)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1.0 - self.ssim(pred, target)
