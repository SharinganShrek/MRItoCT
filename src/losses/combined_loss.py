"""Combined generator loss for standard and bone/frequency-aware training."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from src.losses.bone_loss import BoneAwareLoss
from src.losses.edge_loss import EdgeLoss
from src.losses.frequency_loss import FrequencyLoss
from src.losses.gan_loss import GANLoss, generator_gan_loss
from src.losses.reconstruction import L1ReconstructionLoss
from src.losses.ssim_loss import SSIMLoss
from src.utils.nifti import SYNCT_HU_MAX, SYNCT_HU_MIN, ct_normalized_to_hu


@dataclass
class LossOutputs:
    total: torch.Tensor
    components: Dict[str, float] = field(default_factory=dict)


class CombinedGeneratorLoss(nn.Module):
    """Configurable weighted sum of reconstruction / structural / adversarial terms."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__()
        loss_cfg = config.get("loss", {})
        self.lambda_l1 = float(loss_cfg.get("lambda_l1", 100.0))
        self.lambda_bone = float(loss_cfg.get("lambda_bone", 0.0))
        self.lambda_edge = float(loss_cfg.get("lambda_edge", 10.0))
        self.lambda_freq = float(loss_cfg.get("lambda_freq", 0.0))
        self.lambda_ssim = float(loss_cfg.get("lambda_ssim", 0.0))
        self.lambda_gan = float(loss_cfg.get("lambda_gan", 1.0))

        self.l1_space = str(loss_cfg.get("l1_space", "normalized"))  # normalized | hu
        ct_cfg = config.get("preprocessing", {}).get("ct", {})
        self.hu_min = float(ct_cfg.get("hu_min", SYNCT_HU_MIN))
        self.hu_max = float(ct_cfg.get("hu_max", SYNCT_HU_MAX))

        self.l1 = L1ReconstructionLoss()
        bone_cfg = loss_cfg.get("bone", {})
        self.bone = BoneAwareLoss(
            threshold_hu=float(bone_cfg.get("threshold_hu", 300.0)),
            mode=str(bone_cfg.get("mode", "hard")),
            temperature=float(bone_cfg.get("temperature", 50.0)),
        )
        self.edge = EdgeLoss(use_official=True)
        freq_cfg = loss_cfg.get("frequency", {})
        self.freq = FrequencyLoss(
            frequency_mode=str(freq_cfg.get("frequency_mode", "radial_weighted")),
            high_frequency_cutoff=float(freq_cfg.get("high_frequency_cutoff", 0.25)),
            frequency_power=float(freq_cfg.get("frequency_power", 1.0)),
        )
        ssim_cfg = loss_cfg.get("ssim", {})
        self.ssim = SSIMLoss(
            window_size=int(ssim_cfg.get("window_size", 7)),
            data_range=float(ssim_cfg.get("data_range", 2.0)),
        )
        self.gan = GANLoss(gan_mode=str(config.get("model", {}).get("gan_mode", "vanilla")))

    def _to_hu(self, x_norm: torch.Tensor) -> torch.Tensor:
        return ct_normalized_to_hu(x_norm, self.hu_min, self.hu_max)

    def forward(
        self,
        pred_norm: torch.Tensor,
        target_norm: torch.Tensor,
        pred_fake_d: Optional[torch.Tensor] = None,
        use_gan: bool = True,
    ) -> LossOutputs:
        components: Dict[str, float] = {}
        total = pred_norm.new_zeros(())

        if self.l1_space == "hu":
            l1 = self.l1(self._to_hu(pred_norm), self._to_hu(target_norm))
        else:
            l1 = self.l1(pred_norm, target_norm)
        total = total + self.lambda_l1 * l1
        components["l1"] = float(l1.detach().item())

        if self.lambda_bone != 0.0:
            bone = self.bone(self._to_hu(pred_norm), self._to_hu(target_norm))
            total = total + self.lambda_bone * bone
            components["bone"] = float(bone.detach().item())
        else:
            components["bone"] = 0.0

        if self.lambda_edge != 0.0:
            edge = self.edge(pred_norm, target_norm)
            total = total + self.lambda_edge * edge
            components["edge"] = float(edge.detach().item())
        else:
            components["edge"] = 0.0

        if self.lambda_freq != 0.0:
            freq = self.freq(pred_norm, target_norm)
            total = total + self.lambda_freq * freq
            components["freq"] = float(freq.detach().item())
        else:
            components["freq"] = 0.0

        if self.lambda_ssim != 0.0:
            ssim = self.ssim(pred_norm, target_norm)
            total = total + self.lambda_ssim * ssim
            components["ssim"] = float(ssim.detach().item())
        else:
            components["ssim"] = 0.0

        if use_gan and self.lambda_gan != 0.0 and pred_fake_d is not None:
            gan = generator_gan_loss(self.gan, pred_fake_d)
            total = total + self.lambda_gan * gan
            components["gan"] = float(gan.detach().item())
        else:
            components["gan"] = 0.0

        components["total"] = float(total.detach().item())
        return LossOutputs(total=total, components=components)
