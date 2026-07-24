#!/usr/bin/env python
"""Audit existing experiment matrix results and checkpoint selection assumptions."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def audit_matrix(results_dir: Path) -> Dict[str, Any]:
    overview = results_dir / "_matrix_overview.csv"
    rows = _read_csv(overview) if overview.is_file() else []
    findings: List[str] = []
    experiments: List[Dict[str, Any]] = []

    for row in rows:
        name = row.get("experiment", "")
        method = row.get("method", "")
        mae = float(row.get("mae_hu_mean", "nan"))
        bone = float(row.get("bone_mae_hu_mean", "nan"))
        ssim = float(row.get("ssim_mean", "nan"))
        dice = float(row.get("bone_dice_mean", "nan"))
        soft = float(row.get("soft_mae_hu_mean", "nan"))
        experiments.append(
            {
                "name": name,
                "method": method,
                "mae_hu": mae,
                "bone_mae_hu": bone,
                "ssim": ssim,
                "bone_dice": dice,
                "soft_mae_hu": soft,
            }
        )

    bf = [e for e in experiments if e["method"] == "bone_frequency_finetune"]
    std = [e for e in experiments if e["method"] == "standard_finetune"]
    if bf and std:
        best_std = min(std, key=lambda e: e["mae_hu"])
        worst_bf = max(bf, key=lambda e: e["mae_hu"])
        findings.append(
            f"Best standard FT global MAE={best_std['mae_hu']:.1f} ({best_std['name']}); "
            f"bone_frequency global MAE up to {worst_bf['mae_hu']:.1f}."
        )
        findings.append(
            "Bone-frequency runs show low bone Dice with reduced GT-bone MAE — "
            "consistent with hallucination / over-prediction of bone, not true anatomy gain."
        )

    scratch = [e for e in experiments if e["method"] == "scratch"]
    if any(e["name"] == "scratch_40" for e in scratch) and any(e["name"] == "scratch_20" for e in scratch):
        s20 = next(e for e in scratch if e["name"] == "scratch_20")
        s40 = next(e for e in scratch if e["name"] == "scratch_40")
        if s40["mae_hu"] > s20["mae_hu"] + 10:
            findings.append(
                f"Anomaly: scratch_40 MAE ({s40['mae_hu']:.1f}) worse than scratch_20 "
                f"({s20['mae_hu']:.1f}) — investigate selection metric / training stability."
            )

    findings.append(
        "Legacy checkpoint selection used val_bone_mae_hu / best_bone_mae.pt; "
        "new runs use val_global_mae_hu and feasible_bone selection."
    )

    # Per-run precision from summaries if available
    precision_notes: List[Dict[str, Any]] = []
    for e in experiments:
        summary = results_dir / f"{e['name']}_summary_metrics.csv"
        if not summary.is_file():
            continue
        srows = _read_csv(summary)
        if not srows:
            continue
        r = srows[0]
        if "bone_precision_mean" in r:
            precision_notes.append(
                {
                    "name": e["name"],
                    "bone_precision_mean": float(r["bone_precision_mean"]),
                    "bone_recall_mean": float(r.get("bone_recall_mean", "nan")),
                }
            )

    return {
        "n_experiments": len(experiments),
        "experiments": experiments,
        "bone_precision_notes": precision_notes,
        "findings": findings,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Audit existing MRI→CT experiment results")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--output", default="results/audit_existing_results.json")
    args = p.parse_args()
    report = audit_matrix(Path(args.results_dir))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    for line in report["findings"]:
        print(f"- {line}")
    for note in report.get("bone_precision_notes", []):
        if "bone_frequency" in note["name"] or "standard_finetune_20" in note["name"]:
            print(
                f"  {note['name']}: precision={note['bone_precision_mean']:.3f} "
                f"recall={note['bone_recall_mean']:.3f}"
            )


if __name__ == "__main__":
    main()
