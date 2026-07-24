#!/usr/bin/env python
"""Train scratch / standard fine-tune / bone-frequency fine-tune experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root on path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.trainer import run_training
from src.utils.config import load_config


EXPERT_METHODS = {
    "bone_residual",
    "air_residual",
    "tissue_moe",
    "bone_oracle",
    "joint_moe",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MRI→CT cGAN training")
    p.add_argument("--config", required=True, help="Path to YAML config")
    p.add_argument("--override", nargs="*", default=[], help="key=value overrides (dotted keys)")
    return p.parse_args()


def _parse_overrides(items: list[str]) -> dict:
    out: dict = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item}")
        key, raw = item.split("=", 1)
        # nested assign
        parts = key.split(".")
        cur = out
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        # cast
        if raw.lower() in {"true", "false"}:
            val: object = raw.lower() == "true"
        else:
            try:
                val = int(raw)
            except ValueError:
                try:
                    val = float(raw)
                except ValueError:
                    val = raw
        cur[parts[-1]] = val
    return out


def main() -> None:
    args = parse_args()
    config = load_config(args.config, overrides=_parse_overrides(args.override))
    method = str(config.get("experiment", {}).get("method", ""))
    if method in EXPERT_METHODS:
        from src.training.expert_trainer import run_expert_training

        run_expert_training(config)
    else:
        run_training(config)


if __name__ == "__main__":
    main()
