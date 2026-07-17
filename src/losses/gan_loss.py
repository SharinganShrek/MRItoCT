"""Adversarial losses matching official SynCT / pix2pix."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn


def _import_synct_gan():
    root = Path(__file__).resolve().parents[2]
    synct_src = root / "third_party" / "SynCT_TcMRgFUS" / "src"
    if str(synct_src) not in sys.path:
        sys.path.insert(0, str(synct_src))
    from models.han_networks import GANLoss as SynCTGANLoss  # type: ignore

    return SynCTGANLoss


class GANLoss(nn.Module):
    """Wrapper around SynCT ``GANLoss`` (vanilla / lsgan / wgangp)."""

    def __init__(self, gan_mode: str = "vanilla") -> None:
        super().__init__()
        SynCTGANLoss = _import_synct_gan()
        self.criterion = SynCTGANLoss(gan_mode)

    def forward(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        return self.criterion(prediction, target_is_real)


def discriminator_loss(
    criterion: GANLoss,
    pred_real: torch.Tensor,
    pred_fake: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(loss_D, loss_D_real, loss_D_fake)`` as in SynCT."""
    loss_d_real = criterion(pred_real, True)
    loss_d_fake = criterion(pred_fake, False)
    loss_d = 0.5 * (loss_d_real + loss_d_fake)
    return loss_d, loss_d_real, loss_d_fake


def generator_gan_loss(criterion: GANLoss, pred_fake: torch.Tensor) -> torch.Tensor:
    """Generator tries to make discriminator classify fakes as real."""
    return criterion(pred_fake, True)
