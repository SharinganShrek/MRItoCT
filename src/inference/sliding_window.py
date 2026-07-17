"""Memory-efficient 3D sliding-window inference with Gaussian blending."""

from __future__ import annotations

from typing import Callable, Sequence, Tuple, Union

import torch
import torch.nn.functional as F


def _gaussian_kernel_1d(size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2.0
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.max()
    return g


def _gaussian_importance_map(
    roi_size: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    d, h, w = [int(x) for x in roi_size]
    sig_d = max(d * 0.125, 1.0)
    sig_h = max(h * 0.125, 1.0)
    sig_w = max(w * 0.125, 1.0)
    gd = _gaussian_kernel_1d(d, sig_d, device, dtype)
    gh = _gaussian_kernel_1d(h, sig_h, device, dtype)
    gw = _gaussian_kernel_1d(w, sig_w, device, dtype)
    importance = gd[:, None, None] * gh[None, :, None] * gw[None, None, :]
    return importance.clamp_min(1e-3)


def _compute_steps(dim: int, roi: int, overlap: float) -> list[int]:
    if dim <= roi:
        return [0]
    stride = max(1, int(roi * (1.0 - overlap)))
    steps = list(range(0, dim - roi + 1, stride))
    if steps[-1] != dim - roi:
        steps.append(dim - roi)
    return steps


def sliding_window_inference(
    inputs: torch.Tensor,
    roi_size: Sequence[int],
    sw_batch_size: int,
    predictor: Callable[[torch.Tensor], torch.Tensor],
    overlap: float = 0.5,
    mode: str = "gaussian",
) -> torch.Tensor:
    """Run sliding-window inference.

    Args:
        inputs: ``[B, C, D, H, W]``
        roi_size: ``(D, H, W)``
        predictor: callable mapping batch patches -> predictions
        overlap: fractional overlap in ``[0, 1)``
        mode: ``gaussian`` or ``constant`` blending
    """
    if inputs.ndim != 5:
        raise ValueError(f"Expected [B,C,D,H,W], got {tuple(inputs.shape)}")
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must be in [0,1), got {overlap}")

    b, c, d, h, w = inputs.shape
    rd, rh, rw = [int(x) for x in roi_size]

    # pad if needed
    pad_d = max(rd - d, 0)
    pad_h = max(rh - h, 0)
    pad_w = max(rw - w, 0)
    # F.pad order: W_l,W_r,H_l,H_r,D_l,D_r
    padded = F.pad(inputs, (0, pad_w, 0, pad_h, 0, pad_d), mode="constant", value=0.0)
    _, _, pd, ph, pw = padded.shape

    z_steps = _compute_steps(pd, rd, overlap)
    y_steps = _compute_steps(ph, rh, overlap)
    x_steps = _compute_steps(pw, rw, overlap)

    output = torch.zeros((b, c, pd, ph, pw), device=inputs.device, dtype=torch.float32)
    count = torch.zeros((1, 1, pd, ph, pw), device=inputs.device, dtype=torch.float32)

    if mode == "gaussian":
        importance = _gaussian_importance_map((rd, rh, rw), inputs.device, torch.float32)
    else:
        importance = torch.ones((rd, rh, rw), device=inputs.device, dtype=torch.float32)
    importance = importance.view(1, 1, rd, rh, rw)

    windows = [(z, y, x) for z in z_steps for y in y_steps for x in x_steps]
    for start in range(0, len(windows), sw_batch_size):
        batch_origins = windows[start : start + sw_batch_size]
        patches = []
        for z0, y0, x0 in batch_origins:
            # replicate each batch item's patch — assume B=1 typically
            patch = padded[:, :, z0 : z0 + rd, y0 : y0 + rh, x0 : x0 + rw]
            patches.append(patch)
        patch_batch = torch.cat(patches, dim=0)  # [swB*B, C, ...]
        preds = predictor(patch_batch).float()
        # split back
        for i, (z0, y0, x0) in enumerate(batch_origins):
            pred_i = preds[i * b : (i + 1) * b]
            output[:, :, z0 : z0 + rd, y0 : y0 + rh, x0 : x0 + rw] += pred_i * importance
            count[:, :, z0 : z0 + rd, y0 : y0 + rh, x0 : x0 + rw] += importance

    output = output / count.clamp_min(1e-8)
    output = output[:, :, :d, :h, :w]
    return output
