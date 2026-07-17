"""3D FFT-based frequency-aware loss with radial weighting."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrequencyLoss(nn.Module):
    """L1 on weighted log-amplitude spectra.

    Config:
      - frequency_mode: full | high_pass | radial_weighted
      - high_frequency_cutoff: fraction of Nyquist for high-pass (0-1)
      - frequency_power: exponent for radial weight ``r ** power``
    """

    def __init__(
        self,
        frequency_mode: str = "radial_weighted",
        high_frequency_cutoff: float = 0.25,
        frequency_power: float = 1.0,
    ) -> None:
        super().__init__()
        self.frequency_mode = frequency_mode
        self.high_frequency_cutoff = float(high_frequency_cutoff)
        self.frequency_power = float(frequency_power)
        self._mask_cache: Dict[Tuple[int, ...], torch.Tensor] = {}

    def _radial_coords(self, shape: Tuple[int, int, int], device: torch.device) -> torch.Tensor:
        d, h, w = shape
        zz = torch.fft.fftfreq(d, d=1.0, device=device).abs()
        yy = torch.fft.fftfreq(h, d=1.0, device=device).abs()
        xx = torch.fft.fftfreq(w, d=1.0, device=device).abs()
        # normalize so Nyquist ~ 0.5
        z, y, x = torch.meshgrid(zz, yy, xx, indexing="ij")
        return torch.sqrt(z**2 + y**2 + x**2)

    def _get_weight_mask(self, spatial: Tuple[int, int, int], device: torch.device) -> torch.Tensor:
        key = spatial
        if key in self._mask_cache and self._mask_cache[key].device == device:
            return self._mask_cache[key]
        r = self._radial_coords(spatial, device)
        if self.frequency_mode == "full":
            mask = torch.ones_like(r)
        elif self.frequency_mode == "high_pass":
            mask = (r >= self.high_frequency_cutoff).to(r.dtype)
        elif self.frequency_mode == "radial_weighted":
            # emphasize high frequencies; add small floor so DC not ignored completely
            mask = (r + 1e-3) ** self.frequency_power
            mask = mask / (mask.mean() + 1e-8)
        else:
            raise ValueError(f"Unknown frequency_mode: {self.frequency_mode}")
        self._mask_cache[key] = mask
        return mask

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}")
        # Numerically stable under AMP: compute in float32
        pred_f = pred.float()
        target_f = target.float()
        # fft over D,H,W
        dims = (-3, -2, -1)
        pred_fft = torch.fft.fftn(pred_f, dim=dims)
        tgt_fft = torch.fft.fftn(target_f, dim=dims)
        pred_amp = torch.log1p(torch.abs(pred_fft))
        tgt_amp = torch.log1p(torch.abs(tgt_fft))
        spatial = (pred_f.shape[-3], pred_f.shape[-2], pred_f.shape[-1])
        mask = self._get_weight_mask(spatial, pred_f.device)
        # broadcast over B,C
        while mask.ndim < pred_amp.ndim:
            mask = mask.unsqueeze(0)
        diff = torch.abs(pred_amp - tgt_amp) * mask
        return diff.mean()


class MultiScaleLaplacianLoss(nn.Module):
    """Optional alternative to FFT frequency loss."""

    def __init__(self, levels: int = 3) -> None:
        super().__init__()
        self.levels = levels
        kernel = torch.tensor(
            [
                [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                [[0, 1, 0], [1, -6, 1], [0, 1, 0]],
                [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("lap_kernel", kernel.view(1, 1, 3, 3, 3))

    def _laplacian(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv3d(F.pad(x, (1, 1, 1, 1, 1, 1), mode="replicate"), self.lap_kernel)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = pred.new_zeros(())
        p, t = pred.float(), target.float()
        for _ in range(self.levels):
            loss = loss + F.l1_loss(self._laplacian(p), self._laplacian(t))
            if min(p.shape[-3:]) < 4:
                break
            p = F.avg_pool3d(p, kernel_size=2, stride=2)
            t = F.avg_pool3d(t, kernel_size=2, stride=2)
        return loss / float(self.levels)
