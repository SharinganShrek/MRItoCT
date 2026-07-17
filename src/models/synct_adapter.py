"""High-level adapter for building SynCT cGAN components from config."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from src.models.checkpoint_loader import LoadReport, load_pretrained_synct
from src.models.discriminator import SynCTDiscriminator, build_discriminator
from src.models.generator import SynCTGenerator, build_generator


@dataclass
class SynCTBundle:
    generator: SynCTGenerator
    discriminator: Optional[SynCTDiscriminator]
    load_report: Optional[LoadReport] = None


def build_synct_models(
    config: Dict[str, Any],
    device: torch.device,
    load_pretrained: bool = False,
    build_discriminator_flag: bool = True,
) -> SynCTBundle:
    """Construct generator (+ optional discriminator) and optionally load SynCT weights."""
    generator = build_generator(config).to(device)
    discriminator: Optional[SynCTDiscriminator] = None
    if build_discriminator_flag:
        discriminator = build_discriminator(config).to(device)

    report: Optional[LoadReport] = None
    method = str(config.get("experiment", {}).get("method", ""))
    ckpt = config.get("model", {}).get("pretrained_checkpoint")
    should_load = load_pretrained or method in {
        "zero_shot",
        "standard_finetune",
        "bone_frequency_finetune",
    }
    if should_load and ckpt:
        report = load_pretrained_synct(
            generator,
            ckpt,
            strict=bool(config.get("model", {}).get("strict_load", False)),
            map_location=device,
        )
    elif should_load and not ckpt:
        raise FileNotFoundError(
            "Method requires a pretrained checkpoint but model.pretrained_checkpoint is empty. "
            "Set it to the path of official best_net_G.pth."
        )

    return SynCTBundle(generator=generator, discriminator=discriminator, load_report=report)


def init_weights_scratch(module: nn.Module, init_type: str = "normal", gain: float = 0.02) -> None:
    """Apply SynCT-style weight init for scratch training."""
    import sys
    from pathlib import Path

    synct_src = Path(__file__).resolve().parents[2] / "third_party" / "SynCT_TcMRgFUS" / "src"
    if str(synct_src) not in sys.path:
        sys.path.insert(0, str(synct_src))
    from models import han_networks  # type: ignore

    han_networks.init_weights(module, init_type=init_type, init_gain=gain)


def count_parameters(module: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable
