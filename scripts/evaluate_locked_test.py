#!/usr/bin/env python
"""One-shot evaluation on the locked confirmatory final test set."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference.predictor import run_inference
from src.utils.config import load_config

LOCK_FILE = Path("splits/final_test_evaluation_lock.json")


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate locked final test (one-shot)")
    p.add_argument("--config", required=True)
    p.add_argument("--force", action="store_true", help="Allow re-run (discouraged)")
    p.add_argument(
        "--confirm-frozen",
        action="store_true",
        help="Confirm architecture/HPs are frozen before opening final test",
    )
    args = p.parse_args()

    if not args.confirm_frozen:
        print("Pass --confirm-frozen after architecture and hyperparameters are locked.")
        sys.exit(1)

    if LOCK_FILE.is_file() and not args.force:
        prev = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
        print(f"Final test already evaluated: {prev}")
        print("Refusing to re-run. Pass --force only if you understand this breaks confirmatory protocol.")
        sys.exit(1)

    config = load_config(args.config)
    config.setdefault("data", {})["test_split"] = "splits/final_locked_test.txt"
    out = run_inference(config, split="test")
    lock = {
        "config": args.config,
        "output_dir": str(out),
        "split": "splits/final_locked_test.txt",
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Confirmatory one-shot evaluation",
    }
    LOCK_FILE.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print(f"Locked evaluation recorded in {LOCK_FILE}")
    print(f"Predictions: {out}")


if __name__ == "__main__":
    main()
