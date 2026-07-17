from __future__ import annotations

import torch

from src.inference.sliding_window import sliding_window_inference
from src.models.checkpoint_loader import extract_state_dict, load_state_dict_with_report, strip_module_prefix
from src.models.generator import SynCTGenerator
from src.evaluation.metrics import compute_volume_metrics


def test_generator_forward_small():
    g = SynCTGenerator(ngf=64, n_blocks=9, gradient_checkpointing=False)
    g.eval()
    # dims divisible by 4
    x = torch.randn(1, 1, 24, 32, 32)
    with torch.no_grad():
        y = g(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_sliding_window_shape():
    def pred(x):
        return x * 0.5

    x = torch.randn(1, 1, 40, 50, 60)
    out = sliding_window_inference(x, roi_size=(24, 32, 32), sw_batch_size=1, predictor=pred, overlap=0.5)
    assert out.shape == x.shape


def test_checkpoint_key_mapping():
    g = SynCTGenerator()
    sd = g.state_dict()
    # simulate official keys without net. prefix
    official = {k.replace("net.", "", 1) if k.startswith("net.") else k: v for k, v in sd.items()}
    # strip to model.*
    official2 = {k[len("net.") :] if k.startswith("net.") else k: v.clone() for k, v in sd.items()}
    # DataParallel style
    dp = {f"module.{k}": v for k, v in official2.items()}
    stripped = strip_module_prefix(dp)
    mapped, report = extract_state_dict(stripped, prefer="generator")
    # if keys are model.*, unwrap adds net.
    assert any(k.startswith("net.") for k in mapped) or any(k.startswith("model.") for k in mapped)
    # load via report helper after unwrap
    from src.models.checkpoint_loader import _maybe_unwrap_generator_keys

    mapped = _maybe_unwrap_generator_keys(strip_module_prefix(official2))
    rep = load_state_dict_with_report(g, mapped, strict=False)
    assert rep.loaded_keys > 0


def test_metrics_synthetic():
    gt = torch.zeros(1, 1, 16, 16, 16)
    gt[..., 4:12, 4:12, 4:12] = 800.0  # bone blob
    pred = gt + 10.0
    fg = torch.ones_like(gt)
    m = compute_volume_metrics(pred, gt, foreground=fg)
    assert abs(m["mae_hu"] - 10.0) < 1e-3
    assert m["bone_mae_hu"] > 0
