#!/usr/bin/env python
"""Thin wrapper: train global baseline on development_train_40."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/moe/global_baseline_ft_40.yaml")
    p.add_argument("--scratch", action="store_true")
    args = p.parse_args()
    cfg = "configs/moe/global_baseline_scratch_40.yaml" if args.scratch else args.config
    cmd = [sys.executable, str(ROOT / "train.py"), "--config", cfg]
    raise SystemExit(subprocess.call(cmd, cwd=str(ROOT)))


if __name__ == "__main__":
    main()
