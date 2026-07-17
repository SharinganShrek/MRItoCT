#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.split_manager import assert_no_leakage, create_nested_splits
from src.utils.config import load_config


def main() -> None:
    p = argparse.ArgumentParser(description="Create nested patient-level splits")
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="splits")
    args = p.parse_args()
    config = load_config(args.config)
    meta = create_nested_splits(config, seed=args.seed, output_dir=args.output_dir)
    assert_no_leakage(args.output_dir)
    print(f"Created splits with seed={meta['seed']} fingerprint={meta['dataset_fingerprint'][:12]}...")
    for k, v in meta["train_splits"].items():
        print(f"  {k}: {len(v)} patients")
    print(f"  val: {len(meta['val'])} | test: {len(meta['test'])}")


if __name__ == "__main__":
    main()
