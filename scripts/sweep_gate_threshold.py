#!/usr/bin/env python
"""Sweep bone gate threshold on development_val (calibration, not locked test)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import build_full_volume_dataset
from src.evaluation.metrics import aggregate_metric_dicts, compute_volume_metrics
from src.inference.predictor import _load_moe_for_inference, _resolve_inference_checkpoint
from src.inference.sliding_window import sliding_window_inference
from src.utils.config import load_config
from src.utils.hardware import dataloader_kwargs
from src.utils.nifti import ct_normalized_to_hu


@torch.inference_mode()
def _eval_threshold(cfg: Dict[str, Any], threshold: float | None) -> Dict[str, float]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = _resolve_inference_checkpoint(cfg, str(cfg.get("experiment", {}).get("method", "bone_residual")))
    if ckpt is None or not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    wrapper = _load_moe_for_inference(cfg, device, ckpt)
    moe = wrapper.moe  # type: ignore[attr-defined]
    moe.gate_threshold = threshold
    moe.eval()

    ds = build_full_volume_dataset(cfg, split="val")
    loader = DataLoader(ds, batch_size=1, shuffle=False, **dataloader_kwargs(cfg, is_train=False))
    prep = cfg.get("preprocessing", {}).get("ct", {})
    hu_min = float(prep.get("hu_min", -1024.0))
    hu_max = float(prep.get("hu_max", 3071.0))
    inf = cfg.get("inference", {})
    from src.data.dataset import _interpret_patch_size

    roi = _interpret_patch_size(inf.get("roi_size", cfg.get("data", {}).get("patch_size")))
    rows: List[Dict[str, float]] = []
    for batch in loader:
        mr = batch["mr"].to(device)
        ct = batch["ct_norm"].to(device)
        fg = batch.get("foreground")
        if fg is not None:
            fg = fg.to(device)

        def _pred(x: torch.Tensor) -> torch.Tensor:
            return moe(x).final

        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            pred = sliding_window_inference(
                inputs=mr,
                roi_size=roi,
                sw_batch_size=1,
                predictor=_pred,
                overlap=float(inf.get("overlap", 0.5)),
                mode=str(inf.get("blending", "gaussian")),
            )
        metrics = compute_volume_metrics(
            ct_normalized_to_hu(pred.float(), hu_min, hu_max),
            ct_normalized_to_hu(ct.float(), hu_min, hu_max),
            foreground=fg,
            air_hu=float(cfg.get("evaluation", {}).get("air_hu", -500)),
            soft_max_hu=float(cfg.get("evaluation", {}).get("soft_max_hu", 300)),
            bone_hu=float(cfg.get("evaluation", {}).get("bone_hu", 300)),
        )
        rows.append(metrics)
    summary = aggregate_metric_dicts(rows)
    return {
        "mae_hu": float(summary.get("mae_hu_mean", float("nan"))),
        "ssim": float(summary.get("ssim_mean", float("nan"))),
        "union_bone_mae_hu": float(summary.get("union_bone_mae_hu_mean", float("nan"))),
        "bone_dice": float(summary.get("bone_dice_mean", float("nan"))),
        "bone_precision": float(summary.get("bone_precision_mean", float("nan"))),
        "bone_fp_volume": float(summary.get("bone_fp_volume_mean", float("nan"))),
        "soft_mae_hu": float(summary.get("soft_mae_hu_mean", float("nan"))),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--thresholds", default="0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7")
    p.add_argument("--baseline-fp", type=float, default=89298.65)
    p.add_argument("--baseline-union", type=float, default=338.946)
    p.add_argument("--baseline-mae", type=float, default=105.343)
    p.add_argument("--baseline-dice", type=float, default=0.80916)
    p.add_argument("--baseline-ssim", type=float, default=0.85716)
    p.add_argument("--baseline-soft", type=float, default=86.976)
    p.add_argument("--output", default="results/gate_threshold_sweep_v4.json")
    args = p.parse_args()

    cfg = load_config(args.config)
    cfg["data"]["val_split"] = "splits/development_val.txt"
    ths = [None if t.strip().lower() == "none" else float(t) for t in args.thresholds.split(",")]
    # 0.0 means soft (no hard threshold) when we pass None separately
    results = []
    for th in ths:
        print(f"Evaluating threshold={th}")
        m = _eval_threshold(cfg, None if th == 0.0 else th)
        union_rel = (args.baseline_union - m["union_bone_mae_hu"]) / args.baseline_union
        mae_imp = args.baseline_mae - m["mae_hu"]
        row = {
            "threshold": th,
            **m,
            "union_rel_improvement": union_rel,
            "mae_improvement": mae_imp,
            "dice_gain": m["bone_dice"] - args.baseline_dice,
            "fp_ratio_vs_baseline": m["bone_fp_volume"] / args.baseline_fp,
            "fp_ok": m["bone_fp_volume"] <= args.baseline_fp * 1.05,
            "union_ok": union_rel >= 0.05,
            "mae_ok": mae_imp >= 5 or (mae_imp / args.baseline_mae) >= 0.05,
            "dice_ok": (m["bone_dice"] - args.baseline_dice) >= 0.02,
            "ssim_ok": m["ssim"] >= args.baseline_ssim - 0.02,
            "soft_ok": m["soft_mae_hu"] <= args.baseline_soft * 1.03,
        }
        row["pareto_candidate"] = bool(row["fp_ok"] and row["union_ok"] and row["ssim_ok"] and row["soft_ok"])
        results.append(row)
        print(json.dumps(row, indent=2))

    out = Path(args.output)
    out.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
