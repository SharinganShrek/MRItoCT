#!/usr/bin/env python
"""Paired locked-test comparison: frozen baseline vs bone_joint (no training)."""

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


def _load_patient_metrics(pred_root: Path) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for d in sorted(pred_root.iterdir()):
        if not d.is_dir():
            continue
        mj = d / "metrics.json"
        if not mj.is_file():
            continue
        m = json.loads(mj.read_text(encoding="utf-8"))
        out[d.name] = {k: float(v) for k, v in m.items() if isinstance(v, (int, float))}
    return out


def _mean_std(vals: List[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0.0}
    return {
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "n": float(a.size),
    }


def evaluate_gates(baseline: Dict[str, float], joint: Dict[str, float], stats: Dict[str, Any]) -> Dict[str, Any]:
    """Decision tree from user (joint better when lower error / higher structure metrics)."""
    b_mae, j_mae = baseline["mae_hu"], joint["mae_hu"]
    b_ssim, j_ssim = baseline["ssim"], joint["ssim"]
    b_union = baseline.get("union_bone_mae_hu", float("nan"))
    j_union = joint.get("union_bone_mae_hu", float("nan"))
    b_dice, j_dice = baseline["bone_dice"], joint["bone_dice"]
    b_fp, j_fp = baseline.get("bone_fp_volume", float("nan")), joint.get("bone_fp_volume", float("nan"))
    b_soft, j_soft = baseline.get("soft_mae_hu", float("nan")), joint.get("soft_mae_hu", float("nan"))

    mae_abs = b_mae - j_mae  # positive => joint better
    mae_rel = mae_abs / b_mae if b_mae > 0 else float("nan")
    union_rel = (b_union - j_union) / b_union if b_union > 0 else float("nan")
    dice_gain = j_dice - b_dice
    fp_ok = not (j_fp > b_fp * 1.05)  # no meaningful FP worsening (>5%)
    ssim_ok = j_ssim >= b_ssim - 0.02
    soft_ok = j_soft <= b_soft * 1.03 if np.isfinite(b_soft) else True

    mae_ci = stats["mae_hu"]["ci_low"], stats["mae_hu"]["ci_high"]
    # For MAE, diff = baseline - joint in paired_compare if we pass a=baseline, b=joint
    # Positive mean_diff means baseline higher error => joint better. CI should be >0 for improvement.
    mae_ci_supports = mae_ci[0] > 0

    gates = {
        "mae_abs_ge_5": bool(mae_abs >= 5.0),
        "mae_rel_ge_5pct": bool(mae_rel >= 0.05),
        "mae_improved_enough": bool(mae_abs >= 5.0 or mae_rel >= 0.05),
        "union_rel_ge_5pct": bool(union_rel >= 0.05),
        "union_rel_ge_10pct": bool(union_rel >= 0.10),
        "dice_gain_ge_0p02": bool(dice_gain >= 0.02),
        "fp_not_meaningfully_worse": bool(fp_ok),
        "ssim_noninferior": bool(ssim_ok),
        "soft_noninferior": bool(soft_ok),
        "mae_bootstrap_ci_supports_improvement": bool(mae_ci_supports),
    }
    # Recommend multi-seed if core gains hold and safety holds
    recommend = (
        gates["mae_improved_enough"]
        and gates["union_rel_ge_5pct"]
        and gates["dice_gain_ge_0p02"]
        and gates["fp_not_meaningfully_worse"]
        and gates["ssim_noninferior"]
        and gates["soft_noninferior"]
        and gates["mae_bootstrap_ci_supports_improvement"]
    )
    weak = (0 < mae_abs < 2.0) and (dice_gain < 0.01)
    return {
        "deltas": {
            "mae_hu_improvement": mae_abs,
            "mae_hu_rel_improvement": mae_rel,
            "union_bone_mae_rel_improvement": union_rel,
            "bone_dice_gain": dice_gain,
            "ssim_delta": j_ssim - b_ssim,
            "soft_mae_delta": j_soft - b_soft,
            "fp_volume_delta": j_fp - b_fp,
        },
        "gates": gates,
        "recommend_three_seeds": recommend,
        "improvement_too_small_for_strong_paper": weak,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-baseline-inference", action="store_true")
    p.add_argument(
        "--baseline-out",
        default="outputs/global_baseline_ft_40_locked_test",
        help="Where to write / read baseline locked-test predictions",
    )
    p.add_argument("--joint-out", default="outputs/bone_joint_ft_40")
    p.add_argument("--output", default="results/locked_test_baseline_vs_joint.json")
    args = p.parse_args()

    baseline_out = Path(args.baseline_out)
    joint_out = Path(args.joint_out)

    if args.run_baseline_inference:
        config = load_config("configs/moe/global_baseline_ft_40.yaml")
        config["experiment"]["name"] = "global_baseline_ft_40_locked_test"
        config["experiment"]["output_dir"] = str(baseline_out)
        config["data"]["test_split"] = "splits/final_locked_test.txt"
        config["inference"]["checkpoint"] = "checkpoints/global_baseline_ft_40/best_global_mae.pt"
        print(f"Running baseline inference -> {baseline_out}")
        run_inference(config, split="test")

    base_m = _load_patient_metrics(baseline_out)
    joint_m = _load_patient_metrics(joint_out)
    common = sorted(set(base_m) & set(joint_m))
    if len(common) < 30:
        missing_b = sorted(set(joint_m) - set(base_m))
        missing_j = sorted(set(base_m) - set(joint_m))
        raise SystemExit(
            f"Need paired patients; got {len(common)}. "
            f"Missing baseline for {missing_b[:5]}... Missing joint for {missing_j[:5]}..."
        )

    metrics = [
        "mae_hu",
        "ssim",
        "bone_mae_hu",
        "union_bone_mae_hu",
        "bone_dice",
        "bone_precision",
        "bone_recall",
        "bone_fp_volume",
        "soft_mae_hu",
    ]
    summary_base: Dict[str, Any] = {}
    summary_joint: Dict[str, Any] = {}
    paired: Dict[str, Any] = {}
    for metric in metrics:
        bv = [base_m[pid].get(metric, float("nan")) for pid in common]
        jv = [joint_m[pid].get(metric, float("nan")) for pid in common]
        summary_base[metric] = _mean_std(bv)
        summary_joint[metric] = _mean_std(jv)
        # paired_compare(a,b): mean_diff = mean(a-b). For errors, a=baseline b=joint => + means joint better
        # For ssim/dice/precision/recall, + means baseline higher (joint worse) — we'll interpret in report
        pc = paired_compare(bv, jv, "baseline", "joint", metric)
        diffs = np.asarray(bv, dtype=np.float64) - np.asarray(jv, dtype=np.float64)
        mask = np.isfinite(diffs)
        lo, hi = bootstrap_ci(diffs[mask], n_boot=5000, seed=42)
        pc["ci_low"] = lo
        pc["ci_high"] = hi
        # wins: for error metrics lower is better
        if metric in {"ssim", "bone_dice", "bone_precision", "bone_recall"}:
            wins_joint = int(np.sum(np.asarray(jv) > np.asarray(bv)))
        else:
            wins_joint = int(np.sum(np.asarray(jv) < np.asarray(bv)))
        pc["wins_joint"] = wins_joint
        pc["wins_baseline"] = len(common) - wins_joint
        paired[metric] = pc

    decision = evaluate_gates(
        {k: summary_base[k]["mean"] for k in metrics},
        {k: summary_joint[k]["mean"] for k in metrics},
        paired,
    )

    report = {
        "n_patients": len(common),
        "patient_ids": common,
        "baseline_dir": str(baseline_out),
        "joint_dir": str(joint_out),
        "baseline_checkpoint": "checkpoints/global_baseline_ft_40/best_global_mae.pt",
        "joint_checkpoint": "checkpoints/bone_joint_ft_40/best_feasible_bone.pt",
        "note": (
            "Post-hoc paired comparison on already-opened locked final test. "
            "Do not use for further hyperparameter tuning. No multi-seed training in this script."
        ),
        "summary_baseline": summary_base,
        "summary_joint": summary_joint,
        "paired": paired,
        "decision": decision,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Locked test paired comparison (n={}) ===".format(len(common)))
    for metric in metrics:
        b, j = summary_base[metric], summary_joint[metric]
        pc = paired[metric]
        print(
            f"{metric}: baseline {b['mean']:.4f} -> joint {j['mean']:.4f} | "
            f"diff(base-joint)={pc['mean_diff']:.4f} CI95=[{pc['ci_low']:.4f},{pc['ci_high']:.4f}] "
            f"wilcoxon_p={pc['wilcoxon_p']:.4g} wins_joint={pc['wins_joint']}/{len(common)}"
        )
    print("\n=== Decision gates ===")
    print(json.dumps(decision, indent=2))
    print(f"\nWrote {out}")
    if decision["recommend_three_seeds"]:
        print("RECOMMENDATION: thresholds met — ask user before starting three-seed training.")
    else:
        print("RECOMMENDATION: thresholds NOT met — do NOT start three-seed training; consider method changes.")


if __name__ == "__main__":
    main()
