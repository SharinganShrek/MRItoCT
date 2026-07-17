#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.preprocessing import run_preprocessing
from src.utils.config import load_config


def main() -> None:
    p = argparse.ArgumentParser(description="Preprocess MRI–CT pairs into cache")
    p.add_argument("--config", default="configs/preprocess.yaml")
    args = p.parse_args()
    config = load_config(args.config)
    summary = run_preprocessing(config)
    print(f"Processed {summary['n_processed']} patients -> {summary['cache_dir']}")


if __name__ == "__main__":
    main()
