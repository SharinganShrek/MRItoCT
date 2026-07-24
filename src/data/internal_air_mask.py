"""Internal air masks: exclude external background air outside the head envelope."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
from scipy import ndimage


def head_envelope_from_foreground(foreground: np.ndarray, dilate_iters: int = 2) -> np.ndarray:
    """Binary head/body envelope from an MRI/CT foreground mask."""
    fg = foreground.astype(bool)
    if not fg.any():
        return fg.astype(np.uint8)
    filled = ndimage.binary_fill_holes(fg)
    if dilate_iters > 0:
        filled = ndimage.binary_dilation(filled, iterations=int(dilate_iters))
    return filled.astype(np.uint8)


def external_background_air(
    ct_hu: np.ndarray,
    air_threshold_hu: float = -500.0,
    envelope: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Largest connected component of air that touches the volume border (outside air)."""
    air = ct_hu < air_threshold_hu
    if envelope is not None:
        # Outside envelope is always background candidate
        outside = ~envelope.astype(bool)
        air = air | outside
    labeled, n = ndimage.label(air)
    if n == 0:
        return np.zeros_like(air, dtype=np.uint8)

    # Border-touching labels
    border = np.zeros_like(air, dtype=bool)
    border[0, :, :] = True
    border[-1, :, :] = True
    border[:, 0, :] = True
    border[:, -1, :] = True
    border[:, :, 0] = True
    border[:, :, -1] = True
    border_labels = set(np.unique(labeled[border]).tolist()) - {0}
    external = np.isin(labeled, list(border_labels))
    return external.astype(np.uint8)


def internal_air_mask(
    ct_hu: np.ndarray,
    foreground: Optional[np.ndarray] = None,
    air_threshold_hu: float = -500.0,
    dilate_iters: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(internal_air, envelope, external_air)`` as uint8 arrays.

    Internal air = voxels below air threshold inside the head envelope and
    not part of the border-connected external background component.
    """
    if foreground is None:
        # Approximate body from non-air CT
        foreground = (ct_hu > air_threshold_hu).astype(np.uint8)
    envelope = head_envelope_from_foreground(foreground, dilate_iters=dilate_iters)
    external = external_background_air(ct_hu, air_threshold_hu=air_threshold_hu, envelope=envelope)
    air = (ct_hu < air_threshold_hu) & (envelope > 0) & (external == 0)
    return air.astype(np.uint8), envelope.astype(np.uint8), external.astype(np.uint8)


def internal_air_mask_torch(
    ct_hu: torch.Tensor,
    foreground: Optional[torch.Tensor] = None,
    air_threshold_hu: float = -500.0,
    dilate_iters: int = 2,
) -> torch.Tensor:
    """Torch wrapper; supports ``[D,H,W]`` or ``[B,1,D,H,W]`` (processes batch item-wise)."""
    if ct_hu.ndim == 5:
        outs = []
        for b in range(ct_hu.shape[0]):
            ct_np = ct_hu[b, 0].detach().cpu().numpy()
            fg_np = None
            if foreground is not None:
                fg_np = foreground[b, 0].detach().cpu().numpy()
            air, _, _ = internal_air_mask(
                ct_np, fg_np, air_threshold_hu=air_threshold_hu, dilate_iters=dilate_iters
            )
            outs.append(torch.from_numpy(air).to(device=ct_hu.device, dtype=ct_hu.dtype))
        return torch.stack(outs, dim=0).unsqueeze(1)
    ct_np = ct_hu.detach().cpu().numpy()
    fg_np = foreground.detach().cpu().numpy() if foreground is not None else None
    air, _, _ = internal_air_mask(ct_np, fg_np, air_threshold_hu=air_threshold_hu, dilate_iters=dilate_iters)
    return torch.from_numpy(air).to(device=ct_hu.device, dtype=ct_hu.dtype)
