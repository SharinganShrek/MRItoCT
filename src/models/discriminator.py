"""3D PatchGAN discriminator — thin wrapper around official SynCT ``han_networks``."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn


def _ensure_synct_on_path() -> None:
    root = Path(__file__).resolve().parents[2]
    synct_src = root / "third_party" / "SynCT_TcMRgFUS" / "src"
    if not synct_src.is_dir():
        raise FileNotFoundError(
            f"Official SynCT sources not found at {synct_src}. "
            "Clone https://github.com/han-liu/SynCT_TcMRgFUS into third_party/SynCT_TcMRgFUS"
        )
    synct_str = str(synct_src)
    if synct_str not in sys.path:
        sys.path.insert(0, synct_str)


class SynCTDiscriminator(nn.Module):
    """Conditional 3D PatchGAN. Input channels = MRI + CT (= 2 for cGAN)."""

    def __init__(
        self,
        input_nc: int = 2,
        ndf: int = 64,
        n_layers: int = 3,
        norm: str = "instance",
    ) -> None:
        super().__init__()
        _ensure_synct_on_path()
        from models import han_networks  # type: ignore  # noqa: WPS433

        norm_layer = han_networks.get_norm_layer(norm_type=norm)
        self.net = han_networks.NLayerDiscriminator(
            input_nc=input_nc,
            ndf=ndf,
            n_layers=n_layers,
            norm_layer=norm_layer,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Discriminator expects [B,C,D,H,W], got {tuple(x.shape)}")
        return self.net(x)


def build_discriminator(config: dict) -> SynCTDiscriminator:
    model_cfg = config.get("model", {})
    input_nc = int(model_cfg.get("input_nc", 1)) + int(model_cfg.get("output_nc", 1))
    return SynCTDiscriminator(
        input_nc=input_nc,
        ndf=int(model_cfg.get("ndf", 64)),
        n_layers=int(model_cfg.get("n_layers_D", 3)),
        norm=str(model_cfg.get("norm", "instance")),
    )
