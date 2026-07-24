#!/usr/bin/env python
"""Evaluate a model on development_val and compare to frozen baseline (no locked test)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.statistics import bootstrap_ci, paired_compare
from src.inference.predictor import run_inference
from src.utils.config import load_config


def _load_metrics(root: Path) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        mj = d / "metrics.json"
        if mj.is_file():
            m = json.loads(mj.read_text(encoding="utf-8"))
            out[d.name] = {k: float(v) for k, v in m.items() if isinstance(v, (int, float))}
    return out


def _mean(vals: List[float]) -> float:
    a = np.asarray(vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float("nan")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Candidate MoE/baseline config")
    p.add_argument("--name", required=True, help="Output folder name under outputs/")
    p.add_argument("--baseline-dir", default="outputs/global_baseline_ft_40_dev_val")
    p.add_argument("--run-baseline", action="store_true")
    p.add_argument("--skip-candidate-inference", action="store_true")
    p.add_argument("--output", default=None)
    args = p.parse_args()

    cand_dir = Path("outputs") / args.name
    base_dir = Path(args.baseline_dir)

    if args.run_baseline or not any(base_dir.glob("*/metrics.json")):
        cfg = load_config("configs/moe/global_baseline_ft_40.yaml")
        cfg["experiment"]["name"] = base_dir.name
        cfg["experiment"]["output_dir"] = str(base_dir)
        cfg["data"]["test_split"] = "splits/development_val.txt"
        # build_full_volume_dataset uses val_split for split=val
        print(f"Running baseline on development_val -> {base_dir}")
        run_inference(cfg, split="val")

    if not args.skip_candidate_inference:
        cfg = load_config(args.config)
        cfg["experiment"]["name"] = args.name
        cfg["experiment"]["output_dir"] = str(cand_dir)
        cfg["data"]["val_split"] = "splits/development_val.txt"
        print(f"Running candidate on development_val -> {cand_dir}")
        run_inference(cfg, split="val")

    base = _load_metrics(base_dir)
    cand = _load_metrics(cand_dir)
    common = sorted(set(base) & set(cand))
    if len(common) < 2:
        raise SystemExit(f"Need paired val patients, got {len(common)}")

    metrics = [
        "mae_hu",
        "ssim",
        "union_bone_mae_hu",
        "bone_mae_hu",
        "bone_dice",
        "bone_precision",
        "bone_recall",
        "bone_fp_volume",
        "soft_mae_hu",
    ]
    report: Dict[str, Any] = {"n": len(common), "patients": common, "paired": {}}
    summary_b, summary_c = {}, {}
    for m in metrics:
        bv = [base[pid].get(m, float("nan")) for pid in common]
        cv = [cand[pid].get(m, float("nan")) for pid in common]
        summary_b[m] = _mean(bv)
        summary_c[m] = _mean(cv)
        pc = paired_compare(bv, cv, "baseline", "candidate", m)
        diffs = np.asarray(bv) - np.asarray(cv)
        lo, hi = bootstrap_ci(diffs[np.isfinite(diffs)], n_boot=4000, seed=42)
        pc["ci_low"], pc["ci_high"] = lo, hi
        report["paired"][m] = pc

    b_mae, c_mae = summary_b["mae_hu"], summary_c["mae_hu"]
    b_union, c_union = summary_b["union_bone_mae_hu"], summary_c["union_bone_mae_hu"]
    b_bone, c_bone = summary_b["bone_mae_hu"], summary_c["bone_mae_hu"]
    b_dice, c_dice = summary_b["bone_dice"], summary_c["bone_dice"]
    b_fp, c_fp = summary_b["bone_fp_volume"], summary_c["bone_fp_volume"]
    b_prec, c_prec = summary_b["bone_precision"], summary_c["bone_precision"]
    b_ssim, c_ssim = summary_b["ssim"], summary_c["ssim"]
    b_soft, c_soft = summary_b["soft_mae_hu"], summary_c["soft_mae_hu"]

    mae_imp = b_mae - c_mae
    union_rel = (b_union - c_union) / b_union if b_union else float("nan")
    bone_rel = (b_bone - c_bone) / b_bone if b_bone else float("nan")
    dice_gain = c_dice - b_dice
    prec_drop = b_prec - c_prec
    soft_delta = c_soft - b_soft
    # Revised success criteria (gate/FP/preserve revision)
    gates = {
        "bone_mae_rel_ge_7pct": bone_rel >= 0.07,
        "union_rel_ge_5pct": union_rel >= 0.05,
        "dice_gain_ge_0p01": dice_gain >= 0.01,
        "dice_gain_ge_0p02": dice_gain >= 0.02,
        "fp_increase_le_5pct": c_fp <= b_fp * 1.05,
        "precision_drop_le_0p005": prec_drop <= 0.005,
        "soft_worse_le_0p5_hu": soft_delta <= 0.5,
        "mae_noninferior": c_mae <= b_mae * 1.02,
        "ssim_noninferior": c_ssim >= b_ssim - 0.02,
        "mae_ci_supports": report["paired"]["mae_hu"]["ci_low"] > 0,
        # legacy aliases
        "mae_abs_ge_5": mae_imp >= 5,
        "mae_rel_ge_5pct": (mae_imp / b_mae) >= 0.05 if b_mae else False,
        "fp_not_worse": c_fp <= b_fp * 1.05,
        "soft_noninferior": soft_delta <= 0.5,
    }
    recommend = (
        gates["bone_mae_rel_ge_7pct"]
        and gates["union_rel_ge_5pct"]
        and gates["dice_gain_ge_0p01"]
        and gates["fp_increase_le_5pct"]
        and gates["precision_drop_le_0p005"]
        and gates["soft_worse_le_0p5_hu"]
        and gates["mae_noninferior"]
        and gates["ssim_noninferior"]
    )
    report.update(
        {
            "summary_baseline": summary_b,
            "summary_candidate": summary_c,
            "deltas": {
                "mae_improvement": mae_imp,
                "bone_rel_improvement": bone_rel,
                "union_rel_improvement": union_rel,
                "dice_gain": dice_gain,
                "fp_delta": c_fp - b_fp,
                "precision_drop": prec_drop,
                "ssim_delta": c_ssim - b_ssim,
                "soft_delta": soft_delta,
            },
            "gates": gates,
            "recommend_three_seeds": recommend,
            "criteria": "revised_gate_fp_preserve_v1",
        }
    )
    out = Path(args.output or f"results/devval_{args.name}_vs_baseline.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"summary_baseline": summary_b, "summary_candidate": summary_c, "deltas": report["deltas"], "gates": gates, "recommend_three_seeds": recommend}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
