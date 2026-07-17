#!/usr/bin/env python
"""Launch the data-size × method experiment matrix (PowerShell/Python friendly)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-sizes", nargs="+", type=int, default=[5, 10, 20, 40])
    p.add_argument(
        "--methods",
        nargs="+",
        default=["scratch", "standard_finetune", "bone_frequency_finetune"],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-inference", action="store_true")
    args = p.parse_args()

    method_to_prefix = {
        "scratch": "scratch",
        "standard_finetune": "standard_finetune",
        "bone_frequency_finetune": "bone_frequency_finetune",
    }

    for seed in args.seeds:
        for n in args.data_sizes:
            for method in args.methods:
                prefix = method_to_prefix[method]
                cfg = ROOT / "configs" / f"{prefix}_{n}.yaml"
                if not cfg.is_file():
                    raise FileNotFoundError(cfg)
                print(f"=== {method} n={n} seed={seed} ===")
                if not args.skip_train:
                    cmd = [
                        sys.executable,
                        str(ROOT / "train.py"),
                        "--config",
                        str(cfg),
                        "--override",
                        f"reproducibility.seed={seed}",
                        f"experiment.name={prefix}_{n}_seed{seed}",
                    ]
                    subprocess.run(cmd, cwd=str(ROOT), check=True)
                if not args.skip_inference:
                    cmd = [
                        sys.executable,
                        str(ROOT / "inference.py"),
                        "--config",
                        str(cfg),
                        "--split",
                        "test",
                    ]
                    subprocess.run(cmd, cwd=str(ROOT), check=True)
                    subprocess.run(
                        [
                            sys.executable,
                            str(ROOT / "evaluate.py"),
                            "--prediction-dir",
                            str(ROOT / "outputs" / f"{prefix}_{n}_seed{seed}"),
                            "--split-file",
                            str(ROOT / "splits" / "test.txt"),
                        ],
                        cwd=str(ROOT),
                        check=True,
                    )
    print("Experiment matrix finished.")


if __name__ == "__main__":
    main()
