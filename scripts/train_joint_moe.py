#!/usr/bin/env python
"""Joint light fine-tune of expert + gate."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/moe/bone_joint_ft_40.yaml")
    args = p.parse_args()
    cmd = [sys.executable, str(ROOT / "train.py"), "--config", args.config]
    raise SystemExit(subprocess.call(cmd, cwd=str(ROOT)))


if __name__ == "__main__":
    main()
