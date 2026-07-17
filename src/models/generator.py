"""3D ResNet generator — thin wrapper around official SynCT ``han_networks``."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint


def _ensure_synct_on_path() -> Path:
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
    return synct_src


class SynCTGenerator(nn.Module):
    """3D ResNet-9 generator compatible with SynCT pretrained weights.

    Tensor format: ``[B, C, D, H, W]`` with ``C=1``. Output is tanh in ``[-1, 1]``
    (JMI / ``han_networks.ResnetGenerator`` — no internal HU scaling).
    """

    def __init__(
        self,
        input_nc: int = 1,
        output_nc: int = 1,
        ngf: int = 64,
        n_blocks: int = 9,
        norm: str = "instance",
        use_dropout: bool = False,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        _ensure_synct_on_path()
        from models import han_networks  # type: ignore  # noqa: WPS433

        if ngf != 64:
            # Allow override but warn via attribute; caller should not change for pretrained.
            pass
        self.ngf = ngf
        self.gradient_checkpointing = gradient_checkpointing
        norm_layer = han_networks.get_norm_layer(norm_type=norm)
        self.net = han_networks.ResnetGenerator(
            input_nc=input_nc,
            output_nc=output_nc,
            ngf=ngf,
            norm_layer=norm_layer,
            use_dropout=use_dropout,
            n_blocks=n_blocks,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Generator expects [B,C,D,H,W], got {tuple(x.shape)}")
        if self.gradient_checkpointing and self.training:
            return checkpoint.checkpoint(self.net, x, use_reentrant=False)
        return self.net(x)

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = enabled


def build_generator(config: dict) -> SynCTGenerator:
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    return SynCTGenerator(
        input_nc=int(model_cfg.get("input_nc", 1)),
        output_nc=int(model_cfg.get("output_nc", 1)),
        ngf=int(model_cfg.get("ngf", 64)),
        n_blocks=int(model_cfg.get("n_blocks", 9)),
        norm=str(model_cfg.get("norm", "instance")),
        use_dropout=bool(model_cfg.get("use_dropout", False)),
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", False)),
    )
