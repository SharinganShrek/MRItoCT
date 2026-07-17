from __future__ import annotations

import torch

from src.losses.bone_loss import BoneAwareLoss
from src.losses.edge_loss import EdgeLoss
from src.losses.frequency_loss import FrequencyLoss


def test_bone_mask_and_empty_safe():
    loss = BoneAwareLoss(threshold_hu=300.0, mode="hard")
    target = torch.full((1, 1, 8, 8, 8), 100.0)  # no bone
    pred = target + 10
    w = loss.make_bone_weight(target)
    assert float(w.sum()) == 0.0
    val = loss(pred, target)
    assert torch.isfinite(val)
    assert float(val.item()) == 0.0

    target2 = target.clone()
    target2[..., 2:4, 2:4, 2:4] = 800.0
    pred2 = torch.zeros_like(target2)
    val2 = loss(pred2, target2)
    assert float(val2.item()) > 0


def test_frequency_and_edge_zero_when_equal():
    x = torch.randn(1, 1, 16, 16, 16)
    freq = FrequencyLoss(frequency_mode="radial_weighted")
    edge = EdgeLoss(use_official=True)
    assert float(freq(x, x).item()) < 1e-5
    assert float(edge(x, x).item()) < 1e-6
