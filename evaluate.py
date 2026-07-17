#!/usr/bin/env python
"""Aggregate per-patient metrics from an inference output directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.split_manager import read_split_file
from src.evaluation.metrics import aggregate_metric_dicts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prediction-dir", required=True)
    p.add_argument("--split-file", default=None)
    p.add_argument("--results-dir", default="results")
    args = p.parse_args()

    pred_dir = Path(args.prediction_dir)
    if not pred_dir.is_dir():
        raise FileNotFoundError(pred_dir)

    patient_ids = None
    if args.split_file:
        patient_ids = set(read_split_file(args.split_file))

    rows = []
    for metrics_path in sorted(pred_dir.glob("*/metrics.json")):
        pid = metrics_path.parent.name
        if patient_ids is not None and pid not in patient_ids:
            continue
        with metrics_path.open("r", encoding="utf-8") as f:
            m = json.load(f)
        m["patient_id"] = pid
        rows.append(m)

    if not rows:
        raise RuntimeError(f"No metrics.json found under {pred_dir}")

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    exp_name = pred_dir.name
    per_patient = pd.DataFrame(rows)
    per_path = results_dir / f"{exp_name}_per_patient_metrics.csv"
    per_patient.to_csv(per_path, index=False)

    summary = aggregate_metric_dicts([{k: v for k, v in r.items() if k != "patient_id"} for r in rows])
    summary_df = pd.DataFrame([summary])
    sum_path = results_dir / f"{exp_name}_summary_metrics.csv"
    summary_df.to_csv(sum_path, index=False)

    # also write canonical names used by compare_experiments
    per_patient.to_csv(results_dir / "per_patient_metrics.csv", index=False)
    summary_df.to_csv(results_dir / "summary_metrics.csv", index=False)
    print(f"Wrote {per_path}")
    print(f"Wrote {sum_path}")


if __name__ == "__main__":
    main()
