#!/usr/bin/env python
"""Recompute union-bone / FP metrics on existing exploratory predictions (audit only)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.hallucination_metrics import bone_hallucination_metrics
from src.evaluation.metrics import aggregate_metric_dicts
from src.utils.nifti import load_nifti, nifti_xyz_to_tensor_dhw


def _load_hu(path: Path) -> torch.Tensor:
    vol = load_nifti(path)
    t = nifti_xyz_to_tensor_dhw(vol.data)
    return t.unsqueeze(0).unsqueeze(0).float()  # [1,1,D,H,W]


def evaluate_prediction_dir(
    pred_dir: Path,
    ct_filename: str = "ground_truth_ct.nii.gz",
    pred_filename: str = "synthetic_ct.nii.gz",
    bone_hu: float = 300.0,
) -> Dict[str, Any]:
    """Recompute union-bone / FP metrics on existing exploratory predictions (audit only)."""
    rows: List[Dict[str, float]] = []
    patients = sorted([p for p in pred_dir.iterdir() if p.is_dir()])
    for pdir in patients:
        pred_path = pdir / pred_filename
        if not pred_path.is_file():
            for alt in ("sct.nii.gz", "pred_ct.nii.gz", "ct_pred.nii.gz", "synthetic_ct.nii.gz"):
                if (pdir / alt).is_file():
                    pred_path = pdir / alt
                    break
        gt_path = pdir / ct_filename
        if not gt_path.is_file():
            for alt in ("ct.nii.gz", "ground_truth_ct.nii.gz"):
                if (pdir / alt).is_file():
                    gt_path = pdir / alt
                    break
        if not pred_path.is_file() or not gt_path.is_file():
            metrics_json = pdir / "metrics.json"
            if metrics_json.is_file():
                data = json.loads(metrics_json.read_text(encoding="utf-8"))
                rows.append({k: float(v) for k, v in data.items() if isinstance(v, (int, float))})
            continue
        pred = _load_hu(pred_path)
        gt = _load_hu(gt_path)
        fg = (gt > -900).float()
        metrics = bone_hallucination_metrics(pred, gt, fg, bone_hu=bone_hu)
        rows.append(metrics)

    summary = aggregate_metric_dicts(
        [{k: v for k, v in r.items() if np.isfinite(v)} for r in rows]
    )
    return {"n_patients": len(rows), "summary": summary, "per_patient": rows}


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate existing bone model outputs with union/FP metrics")
    p.add_argument(
        "--pred-dirs",
        nargs="+",
        default=[
            "outputs/bone_frequency_finetune_40",
            "outputs/standard_finetune_20",
        ],
    )
    p.add_argument("--output", default="results/bone_model_hallucination_audit.json")
    p.add_argument("--bone-hu", type=float, default=300.0)
    args = p.parse_args()

    report: Dict[str, Any] = {"note": "Exploratory audit only — not confirmatory test."}
    for d in args.pred_dirs:
        path = Path(d)
        if not path.is_dir():
            report[d] = {"error": "missing"}
            continue
        report[d] = evaluate_prediction_dir(path, bone_hu=args.bone_hu)
        s = report[d].get("summary", {})
        print(f"== {d} ==")
        for key in (
            "bone_mae_hu_mean",
            "union_bone_mae_hu_mean",
            "pred_bone_mae_hu_mean",
            "bone_precision_mean",
            "bone_fp_volume_mean",
            "bone_dice_mean",
        ):
            if key in s:
                print(f"  {key}: {s[key]:.4f}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
