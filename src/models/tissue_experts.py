"""Lightweight 3D residual tissue experts."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class ResidualExpert3D(nn.Module):
    """Small residual CNN producing bounded ``delta`` corrections in normalized CT space.

    Input: ``concat(MRI, base_sCT)`` with ``in_channels=2``.
    Output: ``max_delta_norm * tanh(raw)``.
    """

    def __init__(
        self,
        in_channels: int = 2,
        ngf: int = 32,
        n_blocks: int = 4,
        max_delta_norm: float = 0.244,  # ~500 HU for SynCT HU range
    ) -> None:
        super().__init__()
        self.max_delta_norm = float(max_delta_norm)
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
        layers.append(nn.Conv3d(ngf, 1, kernel_size=3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected [B,C,D,H,W], got {tuple(x.shape)}")
        raw = self.net(x)
        return self.max_delta_norm * torch.tanh(raw)


def build_bone_expert(config: dict) -> ResidualExpert3D:
    moe = config.get("moe", {})
    expert = moe.get("bone_expert", {})
    from src.data.tissue_masks import hu_delta_to_norm
    from src.utils.nifti import SYNCT_HU_MAX, SYNCT_HU_MIN

    prep = config.get("preprocessing", {}).get("ct", {})
    hu_min = float(prep.get("hu_min", SYNCT_HU_MIN))
    hu_max = float(prep.get("hu_max", SYNCT_HU_MAX))
    max_delta_hu = float(expert.get("max_delta_hu", 500.0))
    max_delta_norm = float(expert.get("max_delta_norm", hu_delta_to_norm(max_delta_hu, hu_min, hu_max)))
    return ResidualExpert3D(
        in_channels=int(expert.get("in_channels", 2)),
        ngf=int(expert.get("ngf", 32)),
        n_blocks=int(expert.get("n_blocks", 4)),
        max_delta_norm=max_delta_norm,
    )


def build_air_expert(config: dict) -> ResidualExpert3D:
    moe = config.get("moe", {})
    expert = moe.get("air_expert", {})
    from src.data.tissue_masks import hu_delta_to_norm
    from src.utils.nifti import SYNCT_HU_MAX, SYNCT_HU_MIN

    prep = config.get("preprocessing", {}).get("ct", {})
    hu_min = float(prep.get("hu_min", SYNCT_HU_MIN))
    hu_max = float(prep.get("hu_max", SYNCT_HU_MAX))
    max_delta_hu = float(expert.get("max_delta_hu", 500.0))
    max_delta_norm = float(expert.get("max_delta_norm", hu_delta_to_norm(max_delta_hu, hu_min, hu_max)))
    return ResidualExpert3D(
        in_channels=int(expert.get("in_channels", 2)),
        ngf=int(expert.get("ngf", 24)),
        n_blocks=int(expert.get("n_blocks", 4)),
        max_delta_norm=max_delta_norm,
    )
