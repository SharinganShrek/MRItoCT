#!/usr/bin/env python
"""Run sliding-window inference for a configured experiment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.predictor import run_inference
from src.utils.config import load_config


def main() -> None:
    p = argparse.ArgumentParser(description="MRI→CT sliding-window inference")
    p.add_argument("--config", required=True)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--checkpoint", default=None, help="Override inference.checkpoint")
    args = p.parse_args()
    overrides = {}
    if args.checkpoint:
        overrides = {"inference": {"checkpoint": args.checkpoint}}
    config = load_config(args.config, overrides=overrides)
    # map split names like train_5 via --split train and data.train_split in config
    out = run_inference(config, split=args.split)
    print(f"Wrote predictions under: {out}")


if __name__ == "__main__":
    main()
