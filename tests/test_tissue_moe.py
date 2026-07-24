"""Unit tests for tissue MoE building blocks."""

from __future__ import annotations

import numpy as np
import torch

from src.data.internal_air_mask import internal_air_mask
from src.data.tissue_masks import soft_tissue_probabilities, union_probability
from src.losses.hallucination_loss import BoneFalsePositiveLoss
from src.losses.residual_leakage import ResidualLeakageLoss
from src.losses.tissue_moe_loss import TissueMoELoss
from src.losses.union_region_loss import UnionRegionLoss
from src.models.tissue_experts import ResidualExpert3D
from src.models.tissue_gating import SoftBoneGate
from src.models.tissue_moe import MoEOutputs, TissueResidualMoE, match_spatial_size


def test_internal_air_excludes_external_background():
    # Volume with external air everywhere and a cavity inside a solid head
    ct = np.full((32, 32, 32), -1000.0, dtype=np.float32)  # air
    ct[8:24, 8:24, 8:24] = 50.0  # soft tissue ball
    ct[12:16, 12:16, 12:16] = -1000.0  # internal cavity
    fg = (ct > -500).astype(np.uint8)
    air, envelope, external = internal_air_mask(ct, fg, air_threshold_hu=-500.0)
    assert external[0, 0, 0] == 1
    assert air[0, 0, 0] == 0
    assert air[14, 14, 14] == 1
    assert envelope[14, 14, 14] == 1


def test_tissue_probabilities_sum_to_one():
    ct = torch.linspace(-1000, 1500, 64).view(1, 1, 4, 4, 4)
    p_air, p_soft, p_bone = soft_tissue_probabilities(ct, temperature_hu=50.0)
    s = p_air + p_soft + p_bone
    assert torch.allclose(s, torch.ones_like(s), atol=1e-5)


def test_union_probability():
    p_t = torch.tensor([0.0, 1.0, 0.5])
    p_p = torch.tensor([0.0, 0.0, 0.5])
    u = union_probability(p_t, p_p)
    assert float(u[0]) == 0.0
    assert float(u[1]) == 1.0
    assert abs(float(u[2]) - 0.75) < 1e-6


def test_losses_zero_when_equal():
    x = torch.randn(1, 1, 8, 8, 8)
    union = UnionRegionLoss()
    p = torch.ones_like(x) * 0.5
    assert float(union(x, x, p, p).item()) < 1e-6


def test_empty_mask_no_nan():
    pred = torch.zeros(1, 1, 8, 8, 8)
    target = torch.zeros_like(pred)
    p0 = torch.zeros_like(pred)
    loss = UnionRegionLoss()
    v = loss(pred, target, p0, p0)
    assert torch.isfinite(v)
    assert float(v.item()) == 0.0


def test_fp_bone_loss_increases_with_false_bone():
    loss = BoneFalsePositiveLoss(bone_threshold_hu=300.0, temperature_hu=50.0)
    target_hu = torch.full((1, 1, 8, 8, 8), 0.0)  # soft
    pred_ok = target_hu.clone()
    pred_bad = torch.full_like(target_hu, 800.0)
    v_ok = float(loss(pred_ok, target_hu).item())
    v_bad = float(loss(pred_bad, target_hu).item())
    assert v_bad > v_ok


def test_residual_leakage_penalizes_outside_region():
    leak = ResidualLeakageLoss()
    delta = torch.ones(1, 1, 4, 4, 4)
    p_true = torch.zeros_like(delta)
    p_true[..., :2, :, :] = 1.0
    v = float(leak(delta, p_true).item())
    assert v > 0.4  # roughly half the volume


def test_match_spatial_size_crop_and_pad():
    x = torch.zeros(1, 1, 10, 10, 10)
    cropped = match_spatial_size(x, (8, 8, 8))
    assert cropped.shape[-3:] == (8, 8, 8)
    padded = match_spatial_size(cropped, (10, 9, 8))
    assert padded.shape[-3:] == (10, 9, 8)


def test_moe_aligns_mismatched_base_override():
    class _Identity(torch.nn.Module):
        def forward(self, x):
            return x

    expert = ResidualExpert3D(in_channels=2, ngf=8, n_blocks=2, max_delta_norm=0.25)
    moe = TissueResidualMoE(
        _Identity(), bone_expert=expert, bone_gate=None, freeze_base=True, use_oracle_bone=True
    )
    mr = torch.randn(1, 1, 16, 16, 16)
    base = torch.randn(1, 1, 18, 16, 16)  # SynCT-like size drift on one axis
    p_bone = torch.ones(1, 1, 16, 16, 16) * 0.5
    out = moe(mr, oracle_p_bone=p_bone, base_override=base)
    assert out.final.shape == mr.shape
    assert out.base.shape == mr.shape


def test_moe_shapes_and_residual_limits():
    class _Identity(torch.nn.Module):
        def forward(self, x):
            return x

    expert = ResidualExpert3D(in_channels=2, ngf=8, n_blocks=2, max_delta_norm=0.25)
    gate = SoftBoneGate(in_channels=2, ngf=8, n_blocks=2)
    moe = TissueResidualMoE(_Identity(), bone_expert=expert, bone_gate=gate, freeze_base=True)
    mr = torch.randn(1, 1, 16, 16, 16)
    out = moe(mr)
    assert out.final.shape == mr.shape
    assert out.delta_bone is not None
    assert float(out.delta_bone.detach().abs().max()) <= 0.25 + 1e-5
    assert out.p_bone is not None
    assert out.p_bone.min() >= 0 and out.p_bone.max() <= 1


def test_moe_loss_backward_finite():
    class _Identity(torch.nn.Module):
        def forward(self, x):
            return 0.1 * x

    expert = ResidualExpert3D(in_channels=2, ngf=8, n_blocks=2, max_delta_norm=0.2)
    gate = SoftBoneGate(in_channels=2, ngf=8, n_blocks=2)
    moe = TissueResidualMoE(_Identity(), bone_expert=expert, bone_gate=gate, freeze_base=True)
    mr = torch.randn(1, 1, 16, 16, 16, requires_grad=False)
    target = torch.randn(1, 1, 16, 16, 16)
    fg = torch.ones_like(target)
    out = moe(mr)
    cfg = {
        "loss": {"moe": {"global_l1": 1.0, "global_ssim": 0.1, "bone_union": 0.2, "bone_fp": 0.1, "residual_leakage": 0.1, "gating": 0.1}},
        "evaluation": {"bone_hu": 300.0, "temperature_hu": 50.0},
        "preprocessing": {"ct": {"hu_min": -1024.0, "hu_max": 3071.0}},
    }
    loss_fn = TissueMoELoss(cfg)
    loss = loss_fn(out, target, foreground=fg, supervise_gate=True)
    loss.total.backward()
    for p in moe.trainable_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
