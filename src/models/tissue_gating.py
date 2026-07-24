"""Soft tissue gating heads (bone-first binary, optional multi-class)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftBoneGate(nn.Module):
    """Predict ``P_bone ∈ (0,1)`` from ``concat(MRI, base_sCT)``."""

    def __init__(
        self,
        in_channels: int = 2,
        ngf: int = 16,
        n_blocks: int = 3,
        logit_bias: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv3d(in_channels, ngf, kernel_size=3, padding=1),
            nn.InstanceNorm3d(ngf, affine=True),
            nn.ReLU(inplace=True),
        ]
        for _ in range(max(0, n_blocks - 1)):
            layers.extend(
                [
                    nn.Conv3d(ngf, ngf, kernel_size=3, padding=1),
                    nn.InstanceNorm3d(ngf, affine=True),
                    nn.ReLU(inplace=True),
                ]
            )
        out = nn.Conv3d(ngf, 1, kernel_size=1)
        # Closed-gate prior: start near baseline (p≈sigmoid(logit_bias))
        nn.init.zeros_(out.weight)
        if out.bias is not None:
            nn.init.constant_(out.bias, float(logit_bias))
        layers.append(out)
        self.net = nn.Sequential(*layers)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(x))


class SoftTissueGate3(nn.Module):
    """Optional 3-class softmax gate ``(P_air, P_soft, P_bone)`` for later stages."""

    def __init__(self, in_channels: int = 2, ngf: int = 16, n_blocks: int = 3) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv3d(in_channels, ngf, kernel_size=3, padding=1),
            nn.InstanceNorm3d(ngf, affine=True),
            nn.ReLU(inplace=True),
        ]
        for _ in range(max(0, n_blocks - 1)):
            layers.extend(
                [
                    nn.Conv3d(ngf, ngf, kernel_size=3, padding=1),
                    nn.InstanceNorm3d(ngf, affine=True),
                    nn.ReLU(inplace=True),
                ]
            )
        layers.append(nn.Conv3d(ngf, 3, kernel_size=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.net(x)
        return F.softmax(logits, dim=1)


def build_bone_gate(config: dict) -> SoftBoneGate:
    gate = config.get("moe", {}).get("gate", {})
    return SoftBoneGate(
        in_channels=int(gate.get("in_channels", 2)),
        ngf=int(gate.get("ngf", 16)),
        n_blocks=int(gate.get("n_blocks", 3)),
        logit_bias=float(gate.get("logit_bias", -2.5)),
    )
