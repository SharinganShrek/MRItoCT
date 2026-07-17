#!/usr/bin/env python
"""Paired statistical comparison across experiment result CSVs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.statistics import compare_experiments


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--experiments",
        nargs="+",
        required=True,
        help="Experiment names (looks for results/<name>_per_patient_metrics.csv)",
    )
    p.add_argument("--results-dir", default="results")
    p.add_argument("--metric", default="mae_hu")
    p.add_argument("--output", default=None)
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    mapping = {}
    for name in args.experiments:
        path = results_dir / f"{name}_per_patient_metrics.csv"
        if not path.is_file():
            # allow directory of predictions evaluated into results/per_patient under name
            alt = results_dir / name / "per_patient_metrics.csv"
            if alt.is_file():
                path = alt
            else:
                raise FileNotFoundError(f"Missing metrics CSV for {name}: tried {path}")
        mapping[name] = str(path)

    df = compare_experiments(mapping, metric=args.metric)
    out = Path(args.output or results_dir / "statistical_comparisons.csv")
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
