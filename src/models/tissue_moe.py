"""Tissue residual MoE wrapping a frozen SynCT generator (black-box)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.tissue_experts import ResidualExpert3D, build_air_expert, build_bone_expert
from src.models.tissue_gating import SoftBoneGate, build_bone_gate


def match_spatial_size(tensor: torch.Tensor, spatial: Sequence[int]) -> torch.Tensor:
    """Center-crop or zero-pad ``tensor`` so spatial dims match ``(D, H, W)``.

    SynCT ResNet can change size when a volume dim is not divisible by 4
    (two stride-2 downsamples). Experts/gates need ``concat(mr, base)`` aligned.
    """
    if tensor.ndim < 3:
        raise ValueError(f"Expected at least 3D tensor, got shape {tuple(tensor.shape)}")
    td, th, tw = (int(x) for x in tensor.shape[-3:])
    rd, rh, rw = (int(x) for x in spatial)
    if (td, th, tw) == (rd, rh, rw):
        return tensor

    d0 = max((td - rd) // 2, 0)
    h0 = max((th - rh) // 2, 0)
    w0 = max((tw - rw) // 2, 0)
    tensor = tensor[..., d0 : d0 + min(td, rd), h0 : h0 + min(th, rh), w0 : w0 + min(tw, rw)]
    td, th, tw = (int(x) for x in tensor.shape[-3:])
    pd, ph, pw = rd - td, rh - th, rw - tw
    if pd or ph or pw:
        # F.pad order: W_l, W_r, H_l, H_r, D_l, D_r
        tensor = F.pad(
            tensor,
            (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2, pd // 2, pd - pd // 2),
        )
    return tensor


@dataclass
class MoEOutputs:
    final: torch.Tensor
    base: torch.Tensor
    delta_bone: Optional[torch.Tensor] = None
    delta_air: Optional[torch.Tensor] = None
    p_bone: Optional[torch.Tensor] = None
    p_air: Optional[torch.Tensor] = None
    extras: Optional[Dict[str, torch.Tensor]] = None


class TissueResidualMoE(nn.Module):
    """``final = base + P_bone * Δ_bone [+ P_air * Δ_air]``.

    SynCT ``base_generator`` is treated as a black box. Expert/gate inputs are
    ``concat(MRI, base_sCT)``.
    """

    def __init__(
        self,
        base_generator: nn.Module,
        bone_expert: Optional[ResidualExpert3D] = None,
        bone_gate: Optional[SoftBoneGate] = None,
        air_expert: Optional[ResidualExpert3D] = None,
        air_gate: Optional[SoftBoneGate] = None,
        freeze_base: bool = True,
        use_oracle_bone: bool = False,
        use_oracle_air: bool = False,
    ) -> None:
        super().__init__()
        self.base_generator = base_generator
        self.bone_expert = bone_expert
        self.bone_gate = bone_gate
        self.air_expert = air_expert
        self.air_gate = air_gate
        self.use_oracle_bone = use_oracle_bone
        self.use_oracle_air = use_oracle_air
        # Optional hard gate for calibration / inference (None = soft gate)
        self.gate_threshold: float | None = None
        # Soft calibration: P_eff = sigmoid((logit - gate_logit_threshold) / gate_temperature)
        self.gate_logit_threshold: float = 0.0
        self.gate_temperature: float = 1.0
        if freeze_base:
            self.freeze_base()

    def freeze_base(self) -> None:
        self.base_generator.eval()
        for p in self.base_generator.parameters():
            p.requires_grad = False

    def unfreeze_base(self) -> None:
        for p in self.base_generator.parameters():
            p.requires_grad = True

    def trainable_parameters(self):
        for module in (self.bone_expert, self.bone_gate, self.air_expert, self.air_gate):
            if module is None:
                continue
            yield from module.parameters()

    def forward(
        self,
        mr: torch.Tensor,
        oracle_p_bone: Optional[torch.Tensor] = None,
        oracle_p_air: Optional[torch.Tensor] = None,
        base_override: Optional[torch.Tensor] = None,
    ) -> MoEOutputs:
        if base_override is not None:
            base = base_override
        else:
            with torch.set_grad_enabled(any(p.requires_grad for p in self.base_generator.parameters())):
                base = self.base_generator(mr)

        # Align to MRI grid (SynCT can expand dims that are not divisible by 4).
        target_spatial = mr.shape[-3:]
        base = match_spatial_size(base, target_spatial)

        final = base
        delta_bone = None
        delta_air = None
        p_bone = None
        p_air = None
        concat = torch.cat([mr, base], dim=1)

        if self.bone_expert is not None:
            delta_bone = self.bone_expert(concat)
            if self.use_oracle_bone:
                if oracle_p_bone is None:
                    raise ValueError("oracle_p_bone required when use_oracle_bone=True")
                p_bone = match_spatial_size(oracle_p_bone, target_spatial)
                p_apply = p_bone
            else:
                if self.bone_gate is None:
                    raise ValueError("bone_gate required unless use_oracle_bone=True")
                logits = self.bone_gate.logits(concat)
                p_bone = torch.sigmoid(logits)
                temp = float(self.gate_temperature) if float(self.gate_temperature) > 0 else 1.0
                p_apply = torch.sigmoid((logits - float(self.gate_logit_threshold)) / temp)
            if self.gate_threshold is not None:
                p_apply = p_apply * (p_apply >= float(self.gate_threshold)).float()
            final = final + p_apply * delta_bone

        if self.air_expert is not None:
            delta_air = self.air_expert(concat)
            if self.use_oracle_air:
                if oracle_p_air is None:
                    raise ValueError("oracle_p_air required when use_oracle_air=True")
                p_air = match_spatial_size(oracle_p_air, target_spatial)
            else:
                if self.air_gate is None:
                    raise ValueError("air_gate required unless use_oracle_air=True")
                p_air = self.air_gate(concat)
            final = final + p_air * delta_air

        return MoEOutputs(
            final=final,
            base=base,
            delta_bone=delta_bone,
            delta_air=delta_air,
            p_bone=p_bone,
            p_air=p_air,
        )


def build_tissue_moe(
    base_generator: nn.Module,
    config: dict,
    include_bone: bool = True,
    include_air: bool = False,
    freeze_base: bool = True,
) -> TissueResidualMoE:
    bone_expert = build_bone_expert(config) if include_bone else None
    bone_gate = build_bone_gate(config) if include_bone else None
    air_expert = build_air_expert(config) if include_air else None
    air_gate = build_bone_gate(config) if include_air else None  # same architecture, separate weights
    if include_air:
        air_gate = SoftBoneGate(
            in_channels=int(config.get("moe", {}).get("gate", {}).get("in_channels", 2)),
            ngf=int(config.get("moe", {}).get("gate", {}).get("ngf", 16)),
            n_blocks=int(config.get("moe", {}).get("gate", {}).get("n_blocks", 3)),
        )
    moe_cfg = config.get("moe", {})
    model = TissueResidualMoE(
        base_generator=base_generator,
        bone_expert=bone_expert,
        bone_gate=bone_gate,
        air_expert=air_expert,
        air_gate=air_gate,
        freeze_base=freeze_base,
        use_oracle_bone=bool(moe_cfg.get("use_oracle_bone", False)),
        use_oracle_air=bool(moe_cfg.get("use_oracle_air", False)),
    )
    model.gate_logit_threshold = float(moe_cfg.get("gate_logit_threshold", 0.0))
    model.gate_temperature = float(moe_cfg.get("gate_temperature", 1.0))
    hard_th = moe_cfg.get("gate_threshold", None)
    model.gate_threshold = None if hard_th is None else float(hard_th)
    return model
