#!/usr/bin/env python
"""Create confirmatory development / locked-final patient splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.split_manager import assert_no_leakage, create_confirmatory_splits
from src.utils.config import load_config


def main() -> None:
    p = argparse.ArgumentParser(description="Create confirmatory stratified splits")
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-final-test", type=int, default=30)
    p.add_argument("--n-val", type=int, default=20)
    p.add_argument("--legacy-metadata", default="splits/splits_metadata.json")
    p.add_argument("--output-dir", default="splits")
    args = p.parse_args()
    config = load_config(args.config)
    meta = create_confirmatory_splits(
        config,
        legacy_metadata_path=args.legacy_metadata,
        seed=args.seed,
        n_final_test=args.n_final_test,
        n_val=args.n_val,
        output_dir=args.output_dir,
    )
    assert_no_leakage(args.output_dir)
    print(f"Confirmatory splits seed={meta['seed']} fingerprint={meta['dataset_fingerprint'][:12]}...")
    print(f"  previously_seen: {len(meta['previously_seen'])}")
    print(f"  final_locked_test: {len(meta['final_locked_test'])} {meta['stratification']['final_test']}")
    print(f"  development_val: {len(meta['development_val'])} {meta['stratification']['val']}")
    print(f"  development_train_full: {len(meta['development_train_full'])}")
    for k, v in meta["train_splits"].items():
        if k != "development_train_full":
            print(f"  {k}: {len(v)}")


if __name__ == "__main__":
    main()
