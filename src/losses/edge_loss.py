"""3D edge / gradient loss (official SynCT Sobel implementation)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _import_synct_edge():
    root = Path(__file__).resolve().parents[2]
    synct_src = root / "third_party" / "SynCT_TcMRgFUS" / "src"
    if str(synct_src) not in sys.path:
        sys.path.insert(0, str(synct_src))
    from models.edge_loss import cal_gradient_loss, spacialGradient_3d  # type: ignore

    return cal_gradient_loss, spacialGradient_3d


class EdgeLoss(nn.Module):
    """L1 between 3D Sobel gradients of prediction and target.

    Uses the official SynCT ``cal_gradient_loss`` by default. Optional voxel
    spacing scaling divides each axis gradient by spacing.
    """

    def __init__(
        self,
        spacing: Optional[Sequence[float]] = None,
        use_official: bool = True,
    ) -> None:
        super().__init__()
        self.spacing = tuple(float(s) for s in spacing) if spacing is not None else None
        self.use_official = use_official
        if use_official:
            self._cal_gradient_loss, self._spacial_grad = _import_synct_edge()
        else:
            self._cal_gradient_loss, self._spacial_grad = None, None

    def _finite_difference(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,1,D,H,W] -> grads stacked on channel [B,3,D,H,W]
        dx = x[:, :, :, :, 1:] - x[:, :, :, :, :-1]
        dy = x[:, :, :, 1:, :] - x[:, :, :, :-1, :]
        dz = x[:, :, 1:, :, :] - x[:, :, :-1, :, :]
        # pad back
        dx = F.pad(dx, (0, 1, 0, 0, 0, 0))
        dy = F.pad(dy, (0, 0, 0, 1, 0, 0))
        dz = F.pad(dz, (0, 0, 0, 0, 0, 1))
        if self.spacing is not None:
            # spacing order (D,H,W) = (z,y,x)
            dz = dz / self.spacing[0]
            dy = dy / self.spacing[1]
            dx = dx / self.spacing[2]
        return torch.cat([dx, dy, dz], dim=1)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}")
        if self.use_official and self.spacing is None:
            return self._cal_gradient_loss(pred, target)
        g_pred = self._finite_difference(pred)
        g_tgt = self._finite_difference(target)
        return F.l1_loss(g_pred, g_tgt)
