"""Logging, TensorBoard, and optional W&B helpers."""

from __future__ import annotations

import csv
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # tensorboard optional at install time
    SummaryWriter = None  # type: ignore[misc, assignment]


def setup_logging(
    log_dir: Union[str, Path],
    name: str = "mri_ct",
    level: int = logging.INFO,
) -> logging.Logger:
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(log_dir / "run.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.propagate = False
    return logger


class CSVLogger:
    """Append scalar metrics to a CSV history file."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fieldnames: Optional[list[str]] = None

    def log(self, row: Mapping[str, Any]) -> None:
        write_header = not self.path.exists()
        if self._fieldnames is None:
            self._fieldnames = list(row.keys())
        with self.path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow({k: row.get(k) for k in self._fieldnames})


class ExperimentLogger:
    """Unified logger for console, TensorBoard, CSV, and optional W&B."""

    def __init__(
        self,
        output_dir: Union[str, Path],
        experiment_name: str,
        use_tensorboard: bool = True,
        use_wandb: bool = False,
        wandb_project: str = "mri-ct-synthesis",
        config: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = setup_logging(self.output_dir / "logs", name=experiment_name)
        self.csv = CSVLogger(self.output_dir / "history.csv")
        self.tb = None
        if use_tensorboard:
            if SummaryWriter is None:
                self.logger.warning(
                    "TensorBoard requested but 'tensorboard' is not installed. "
                    "Install with: pip install tensorboard"
                )
            else:
                self.tb = SummaryWriter(log_dir=str(self.output_dir / "tensorboard"))
        self.wandb = None
        if use_wandb:
            try:
                import wandb

                wandb.init(project=wandb_project, name=experiment_name, config=dict(config or {}))
                self.wandb = wandb
            except Exception as exc:
                self.logger.warning("W&B init failed: %s", exc)

    def info(self, msg: str, *args: Any) -> None:
        self.logger.info(msg, *args)

    def warning(self, msg: str, *args: Any) -> None:
        self.logger.warning(msg, *args)

    def error(self, msg: str, *args: Any) -> None:
        self.logger.error(msg, *args)

    def log_scalars(self, scalars: Mapping[str, float], step: int, prefix: str = "") -> None:
        row: Dict[str, Any] = {"step": step}
        for k, v in scalars.items():
            key = f"{prefix}{k}" if prefix else k
            row[key] = float(v)
            if self.tb is not None:
                self.tb.add_scalar(key, float(v), step)
            if self.wandb is not None:
                self.wandb.log({key: float(v), "step": step})
        self.csv.log(row)

    def close(self) -> None:
        if self.tb is not None:
            self.tb.close()
        if self.wandb is not None:
            self.wandb.finish()
