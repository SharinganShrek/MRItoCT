#!/usr/bin/env python
"""Sweep soft gate logit-threshold × temperature on development_val.

P_eff = sigmoid((logit - threshold) / temperature)

Loads the MoE once, then re-evaluates each (threshold, temperature) pair.
Uses the existing joint checkpoint (no training). Not for locked-test tuning.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from src.data.dataset import _interpret_patch_size, build_full_volume_dataset
from src.evaluation.metrics import aggregate_metric_dicts, compute_volume_metrics
from src.inference.predictor import _load_moe_for_inference, _resolve_inference_checkpoint
from src.inference.sliding_window import sliding_window_inference
from src.utils.config import load_config
from src.utils.hardware import dataloader_kwargs
from src.utils.nifti import ct_normalized_to_hu


@torch.inference_mode()
def _eval_loaded(
    moe: torch.nn.Module,
    loader: DataLoader,
    cfg: Dict[str, Any],
    device: torch.device,
    logit_threshold: float,
    temperature: float,
) -> Dict[str, float]:
    moe.gate_logit_threshold = float(logit_threshold)
    moe.gate_temperature = float(temperature)
    moe.gate_threshold = None
    moe.eval()

    prep = cfg.get("preprocessing", {}).get("ct", {})
    hu_min = float(prep.get("hu_min", -1024.0))
    hu_max = float(prep.get("hu_max", 3071.0))
    inf = cfg.get("inference", {})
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
        "bone_mae_hu": float(summary.get("bone_mae_hu_mean", float("nan"))),
        "bone_dice": float(summary.get("bone_dice_mean", float("nan"))),
        "bone_precision": float(summary.get("bone_precision_mean", float("nan"))),
        "bone_recall": float(summary.get("bone_recall_mean", float("nan"))),
        "bone_fp_volume": float(summary.get("bone_fp_volume_mean", float("nan"))),
        "soft_mae_hu": float(summary.get("soft_mae_hu_mean", float("nan"))),
        "bone_volume_ratio": float(summary.get("bone_volume_ratio_mean", float("nan"))),
    }


def _score_row(m: Dict[str, float], args: argparse.Namespace) -> Dict[str, Any]:
    union_rel = (args.baseline_union - m["union_bone_mae_hu"]) / args.baseline_union
    bone_rel = (args.baseline_bone - m["bone_mae_hu"]) / args.baseline_bone
    mae_imp = args.baseline_mae - m["mae_hu"]
    dice_gain = m["bone_dice"] - args.baseline_dice
    prec_drop = args.baseline_precision - m["bone_precision"]
    soft_delta = m["soft_mae_hu"] - args.baseline_soft
    fp_ratio = m["bone_fp_volume"] / args.baseline_fp
    row = {
        **m,
        "union_rel_improvement": union_rel,
        "bone_rel_improvement": bone_rel,
        "mae_improvement": mae_imp,
        "dice_gain": dice_gain,
        "precision_drop": prec_drop,
        "soft_delta": soft_delta,
        "fp_ratio_vs_baseline": fp_ratio,
        "bone_mae_ok": bone_rel >= 0.07,
        "union_ok": union_rel >= 0.05,
        "dice_ok": dice_gain >= 0.01,
        "fp_ok": fp_ratio <= 1.05,
        "precision_ok": prec_drop <= 0.005,
        "soft_ok": soft_delta <= 0.5,
        "ssim_ok": m["ssim"] >= args.baseline_ssim - 0.02,
        "mae_noninferior": m["mae_hu"] <= args.baseline_mae * 1.02,
    }
    row["pareto_candidate"] = bool(
        row["union_ok"]
        and row["fp_ok"]
        and row["precision_ok"]
        and row["soft_ok"]
        and row["ssim_ok"]
        and row["mae_noninferior"]
        and (row["bone_mae_ok"] or row["dice_ok"])
    )
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--thresholds", default="0.0,0.5,1.0,1.5,2.0")
    p.add_argument("--temperatures", default="1.0,0.5,0.25")
    p.add_argument("--baseline-fp", type=float, default=89298.65)
    p.add_argument("--baseline-union", type=float, default=338.946)
    p.add_argument("--baseline-bone", type=float, default=315.43)
    p.add_argument("--baseline-mae", type=float, default=105.343)
    p.add_argument("--baseline-dice", type=float, default=0.80916)
    p.add_argument("--baseline-precision", type=float, default=0.82517)
    p.add_argument("--baseline-ssim", type=float, default=0.85716)
    p.add_argument("--baseline-soft", type=float, default=86.976)
    p.add_argument("--output", default="results/gate_temp_threshold_sweep_joint.json")
    args = p.parse_args()

    cfg = load_config(args.config)
    cfg["data"]["val_split"] = "splits/development_val.txt"
    thresholds = [float(t) for t in args.thresholds.split(",") if t.strip()]
    temperatures = [float(t) for t in args.temperatures.split(",") if t.strip()]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = _resolve_inference_checkpoint(
        cfg, str(cfg.get("experiment", {}).get("method", "bone_residual"))
    )
    if ckpt is None or not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    print(f"Loading checkpoint once: {ckpt}", flush=True)
    wrapper = _load_moe_for_inference(cfg, device, ckpt)
    moe = wrapper.moe  # type: ignore[attr-defined]

    ds = build_full_volume_dataset(cfg, split="val")
    loader = DataLoader(ds, batch_size=1, shuffle=False, **dataloader_kwargs(cfg, is_train=False))

    results = []
    for th in thresholds:
        for temp in temperatures:
            print(f"Evaluating logit_threshold={th} temperature={temp}", flush=True)
            m = _eval_loaded(moe, loader, cfg, device, th, temp)
            row = {
                "gate_logit_threshold": th,
                "gate_temperature": temp,
                **_score_row(m, args),
            }
            results.append(row)
            print(
                json.dumps(
                    {
                        k: row[k]
                        for k in (
                            "gate_logit_threshold",
                            "gate_temperature",
                            "mae_hu",
                            "union_bone_mae_hu",
                            "bone_mae_hu",
                            "bone_fp_volume",
                            "bone_precision",
                            "soft_mae_hu",
                            "union_rel_improvement",
                            "bone_rel_improvement",
                            "fp_ok",
                            "pareto_candidate",
                        )
                    },
                    indent=2,
                ),
                flush=True,
            )

    def rank_key(r: Dict[str, Any]) -> Tuple:
        return (
            0 if r["pareto_candidate"] else 1,
            0 if r["fp_ok"] and r["union_ok"] else 1,
            -float(r["union_rel_improvement"]),
            float(r["fp_ratio_vs_baseline"]),
            float(r.get("soft_delta", 0.0)),
        )

    ranked = sorted(results, key=rank_key)
    best = ranked[0] if ranked else None
    out = Path(args.output)
    payload = {
        "baseline": {
            "fp": args.baseline_fp,
            "union": args.baseline_union,
            "bone": args.baseline_bone,
            "mae": args.baseline_mae,
            "dice": args.baseline_dice,
            "precision": args.baseline_precision,
            "ssim": args.baseline_ssim,
            "soft": args.baseline_soft,
        },
        "results": results,
        "best": best,
        "n_pareto": sum(1 for r in results if r["pareto_candidate"]),
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out}", flush=True)
    if best:
        print(
            "BEST:",
            json.dumps(
                {
                    "gate_logit_threshold": best["gate_logit_threshold"],
                    "gate_temperature": best["gate_temperature"],
                    "union_rel": best["union_rel_improvement"],
                    "bone_rel": best["bone_rel_improvement"],
                    "fp_ratio": best["fp_ratio_vs_baseline"],
                    "soft_delta": best["soft_delta"],
                    "pareto": best["pareto_candidate"],
                },
                indent=2,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
