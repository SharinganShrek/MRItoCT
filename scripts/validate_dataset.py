#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.quality_control import validate_dataset
from src.utils.config import load_config


def main() -> None:
    p = argparse.ArgumentParser(description="Validate paired MRI–CT dataset")
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--output-dir", default="results/qc")
    args = p.parse_args()
    config = load_config(args.config)
    report = validate_dataset(config, output_dir=args.output_dir)
    print(
        f"Patients={report['n_patients']} ok={report['n_ok']} "
        f"warnings={report['n_with_warnings']} errors={report['n_errors']}"
    )
    print(f"QC report: {Path(args.output_dir) / 'qc_report.json'}")
    if report["n_errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
