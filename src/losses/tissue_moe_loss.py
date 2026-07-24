"""Combined tissue MoE loss with raw / weighted contribution logging."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.tissue_masks import soft_air_probability, soft_bone_probability
from src.losses.gating_loss import GatingBCELoss, GatingSoftDiceLoss, GatingTVLoss
from src.losses.hallucination_loss import AirFalsePositiveLoss, BoneFalsePositiveLoss
from src.losses.reconstruction import L1ReconstructionLoss
from src.losses.residual_leakage import ResidualLeakageLoss
from src.losses.soft_preserve import SoftTissuePreserveLoss, dilate_mask
from src.losses.ssim_loss import SSIMLoss
from src.losses.union_region_loss import SoftBoneUnionLoss
from src.models.tissue_moe import MoEOutputs
from src.utils.nifti import SYNCT_HU_MAX, SYNCT_HU_MIN, ct_normalized_to_hu


@dataclass
class MoELossOutputs:
    total: torch.Tensor
    components: Dict[str, float] = field(default_factory=dict)
    weighted: Dict[str, float] = field(default_factory=dict)


class TissueMoELoss(nn.Module):
    """Core losses: global L1 + SSIM + union-bone + FP + leakage + gating."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__()
        loss_cfg = config.get("loss", {})
        moe_loss = loss_cfg.get("moe", loss_cfg)
        self.lambda_global_l1 = float(moe_loss.get("global_l1", loss_cfg.get("lambda_l1", 1.0)))
        if "global_l1" not in moe_loss and "lambda_l1" in loss_cfg:
            self.lambda_global_l1 = float(moe_loss.get("global_l1", 1.0))
        self.lambda_ssim = float(moe_loss.get("global_ssim", loss_cfg.get("lambda_ssim", 0.2)))
        self.lambda_union = float(moe_loss.get("bone_union", 0.5))
        self.lambda_fp = float(moe_loss.get("bone_fp", 0.3))
        self.lambda_fp_intensity = float(moe_loss.get("bone_fp_intensity", 0.0))
        self.lambda_leakage = float(moe_loss.get("residual_leakage", 0.1))
        self.lambda_soft_preserve = float(moe_loss.get("soft_preserve", 0.0))
        self.soft_preserve_dilate = int(moe_loss.get("soft_preserve_dilate", 3))
        self.lambda_gate = float(moe_loss.get("gating", 0.2))
        self.lambda_gate_dice = float(moe_loss.get("gating_dice", 0.0))
        self.lambda_gate_tv = float(moe_loss.get("gating_tv", 0.0))
        self.lambda_gate_hn = float(moe_loss.get("gating_hard_neg", 0.0))
        self.gate_hn_dilate = int(moe_loss.get("gating_hard_neg_dilate", 5))
        self.lambda_air_union = float(moe_loss.get("air_union", 0.0))
        self.lambda_air_fp = float(moe_loss.get("air_fp", 0.0))
        self.lambda_air_leakage = float(moe_loss.get("air_leakage", 0.0))
        self.warn_ratio = float(moe_loss.get("expert_warn_ratio", 5.0))

        eval_cfg = config.get("evaluation", {})
        bone_hu = float(eval_cfg.get("bone_hu", 300.0))
        air_hu = float(eval_cfg.get("air_hu", -500.0))
        temp = float(eval_cfg.get("temperature_hu", 50.0))
        prep = config.get("preprocessing", {}).get("ct", {})
        self.hu_min = float(prep.get("hu_min", SYNCT_HU_MIN))
        self.hu_max = float(prep.get("hu_max", SYNCT_HU_MAX))

        self.l1 = L1ReconstructionLoss()
        self.ssim = SSIMLoss(window_size=7, data_range=2.0)
        self.union_bone = SoftBoneUnionLoss(bone_threshold_hu=bone_hu, temperature_hu=temp)
        self.fp_bone = BoneFalsePositiveLoss(
            bone_threshold_hu=bone_hu, temperature_hu=temp, intensity_weighted=False
        )
        self.fp_bone_intensity = BoneFalsePositiveLoss(
            bone_threshold_hu=bone_hu, temperature_hu=temp, intensity_weighted=True
        )
        self.leakage = ResidualLeakageLoss()
        self.soft_preserve = SoftTissuePreserveLoss(dilate_kernel=self.soft_preserve_dilate)
        self.gate_bce = GatingBCELoss()
        self.gate_dice = GatingSoftDiceLoss()
        self.gate_tv = GatingTVLoss()
        self.fp_air = AirFalsePositiveLoss(air_threshold_hu=air_hu, temperature_hu=temp)
        self.bone_hu = bone_hu
        self.air_hu = air_hu
        self.temp = temp

    def _to_hu(self, x: torch.Tensor) -> torch.Tensor:
        return ct_normalized_to_hu(x, self.hu_min, self.hu_max)

    def forward(
        self,
        outputs: MoEOutputs,
        target_norm: torch.Tensor,
        foreground: Optional[torch.Tensor] = None,
        supervise_gate: bool = True,
    ) -> MoELossOutputs:
        pred = outputs.final
        components: Dict[str, float] = {}
        weighted: Dict[str, float] = {}
        total = pred.new_zeros(())

        # Global L1 on foreground
        if foreground is not None:
            m = foreground
            denom = m.sum().clamp_min(1e-6)
            l1 = (torch.abs(pred - target_norm) * m).sum() / denom
        else:
            l1 = self.l1(pred, target_norm)
        total = total + self.lambda_global_l1 * l1
        components["global_l1_raw"] = float(l1.detach().item())
        weighted["global_l1_weighted"] = float((self.lambda_global_l1 * l1).detach().item())

        if self.lambda_ssim != 0.0:
            ssim = self.ssim(pred, target_norm)
            total = total + self.lambda_ssim * ssim
            components["global_ssim_raw"] = float(ssim.detach().item())
            weighted["global_ssim_weighted"] = float((self.lambda_ssim * ssim).detach().item())
        else:
            components["global_ssim_raw"] = 0.0
            weighted["global_ssim_weighted"] = 0.0

        pred_hu = self._to_hu(pred)
        target_hu = self._to_hu(target_norm)
        p_true_bone = soft_bone_probability(target_hu, self.bone_hu, self.temp)

        if self.lambda_union != 0.0:
            union = self.union_bone(pred, target_norm, pred_hu, target_hu, foreground)
            total = total + self.lambda_union * union
            components["bone_union_raw"] = float(union.detach().item())
            weighted["bone_union_weighted"] = float((self.lambda_union * union).detach().item())
        else:
            components["bone_union_raw"] = 0.0
            weighted["bone_union_weighted"] = 0.0

        if self.lambda_fp != 0.0:
            fp = self.fp_bone(pred_hu, target_hu, pred, target_norm, foreground)
            total = total + self.lambda_fp * fp
            components["bone_fp_raw"] = float(fp.detach().item())
            weighted["bone_fp_weighted"] = float((self.lambda_fp * fp).detach().item())
        else:
            components["bone_fp_raw"] = 0.0
            weighted["bone_fp_weighted"] = 0.0

        if self.lambda_fp_intensity != 0.0:
            fpi = self.fp_bone_intensity(pred_hu, target_hu, pred, target_norm, foreground)
            total = total + self.lambda_fp_intensity * fpi
            components["bone_fp_intensity_raw"] = float(fpi.detach().item())
            weighted["bone_fp_intensity_weighted"] = float(
                (self.lambda_fp_intensity * fpi).detach().item()
            )
        else:
            components["bone_fp_intensity_raw"] = 0.0
            weighted["bone_fp_intensity_weighted"] = 0.0

        if self.lambda_leakage != 0.0 and outputs.delta_bone is not None:
            leak = self.leakage(outputs.delta_bone, p_true_bone, foreground)
            total = total + self.lambda_leakage * leak
            components["residual_leakage_raw"] = float(leak.detach().item())
            weighted["residual_leakage_weighted"] = float((self.lambda_leakage * leak).detach().item())
        else:
            components["residual_leakage_raw"] = 0.0
            weighted["residual_leakage_weighted"] = 0.0

        if self.lambda_soft_preserve != 0.0:
            preserve = self.soft_preserve(
                pred, outputs.base, p_true_bone, foreground=foreground
            )
            total = total + self.lambda_soft_preserve * preserve
            components["soft_preserve_raw"] = float(preserve.detach().item())
            weighted["soft_preserve_weighted"] = float(
                (self.lambda_soft_preserve * preserve).detach().item()
            )
        else:
            components["soft_preserve_raw"] = 0.0
            weighted["soft_preserve_weighted"] = 0.0

        if supervise_gate and outputs.p_bone is not None and not (outputs.p_bone is p_true_bone):
            if self.lambda_gate != 0.0:
                gate = self.gate_bce(outputs.p_bone, p_true_bone, foreground)
                total = total + self.lambda_gate * gate
                components["gating_raw"] = float(gate.detach().item())
                weighted["gating_weighted"] = float((self.lambda_gate * gate).detach().item())
            else:
                components["gating_raw"] = 0.0
                weighted["gating_weighted"] = 0.0
            if self.lambda_gate_dice != 0.0:
                gd = self.gate_dice(outputs.p_bone, p_true_bone, foreground)
                total = total + self.lambda_gate_dice * gd
                components["gating_dice_raw"] = float(gd.detach().item())
                weighted["gating_dice_weighted"] = float((self.lambda_gate_dice * gd).detach().item())
            else:
                components["gating_dice_raw"] = 0.0
                weighted["gating_dice_weighted"] = 0.0
            if self.lambda_gate_tv != 0.0:
                tv = self.gate_tv(outputs.p_bone)
                total = total + self.lambda_gate_tv * tv
                components["gating_tv_raw"] = float(tv.detach().item())
                weighted["gating_tv_weighted"] = float((self.lambda_gate_tv * tv).detach().item())
            if self.lambda_gate_hn != 0.0:
                bone_hard = (p_true_bone >= 0.5).float()
                ring = dilate_mask(bone_hard, self.gate_hn_dilate) * (1.0 - bone_hard)
                if foreground is not None:
                    ring = ring * foreground
                p = outputs.p_bone.float()
                with torch.autocast(device_type="cuda" if p.is_cuda else "cpu", enabled=False):
                    m = ring > 0.5
                    if m.any():
                        hn = F.binary_cross_entropy(p[m], torch.zeros_like(p[m]))
                    else:
                        hn = p.new_zeros(())
                total = total + self.lambda_gate_hn * hn
                components["gating_hard_neg_raw"] = float(hn.detach().item())
                weighted["gating_hard_neg_weighted"] = float(
                    (self.lambda_gate_hn * hn).detach().item()
                )
            else:
                components["gating_hard_neg_raw"] = 0.0
                weighted["gating_hard_neg_weighted"] = 0.0
        else:
            components["gating_raw"] = 0.0
            weighted["gating_weighted"] = 0.0
            components["gating_dice_raw"] = 0.0
            weighted["gating_dice_weighted"] = 0.0
            components["gating_hard_neg_raw"] = 0.0
            weighted["gating_hard_neg_weighted"] = 0.0

        # Optional air terms
        if outputs.delta_air is not None and (self.lambda_air_union > 0 or self.lambda_air_fp > 0):
            p_true_air = soft_air_probability(target_hu, self.air_hu, self.temp)
            if self.lambda_air_fp > 0:
                afp = self.fp_air(pred_hu, target_hu, pred, target_norm, foreground)
                total = total + self.lambda_air_fp * afp
                components["air_fp_raw"] = float(afp.detach().item())
                weighted["air_fp_weighted"] = float((self.lambda_air_fp * afp).detach().item())
            if self.lambda_air_leakage > 0:
                aleak = self.leakage(outputs.delta_air, p_true_air, foreground)
                total = total + self.lambda_air_leakage * aleak
                components["air_leakage_raw"] = float(aleak.detach().item())
                weighted["air_leakage_weighted"] = float((self.lambda_air_leakage * aleak).detach().item())

        components["total"] = float(total.detach().item())
        # Balance warning flag (logged as float 0/1)
        g = weighted.get("global_l1_weighted", 0.0) + 1e-8
        expert_sum = (
            weighted.get("bone_union_weighted", 0.0)
            + weighted.get("bone_fp_weighted", 0.0)
            + weighted.get("residual_leakage_weighted", 0.0)
        )
        components["expert_over_global_ratio"] = float(expert_sum / g)
        components["expert_balance_warn"] = 1.0 if expert_sum > self.warn_ratio * g else 0.0

        # Gate usage stats
        if outputs.p_bone is not None:
            components["mean_p_bone"] = float(outputs.p_bone.detach().mean().item())
        if outputs.delta_bone is not None:
            components["mean_abs_delta_bone"] = float(outputs.delta_bone.detach().abs().mean().item())

        out = MoELossOutputs(total=total, components=components, weighted=weighted)
        out.components.update({f"w_{k}": v for k, v in weighted.items()})
        return out
