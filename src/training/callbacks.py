"""Early stopping and learning-rate schedule helpers."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, ReduceLROnPlateau


class EarlyStopping:
    def __init__(
        self,
        metric: str = "val_global_mae_hu",
        mode: str = "min",
        patience: int = 20,
        min_delta: float = 0.5,
    ) -> None:
        self.metric = metric
        self.mode = mode
        self.patience = patience
        self.min_delta = min_delta
        self.best: Optional[float] = None
        self.num_bad = 0
        self.should_stop = False

    def step(self, metrics: Dict[str, float]) -> bool:
        if self.metric not in metrics:
            return False
        value = float(metrics[self.metric])
        if self.best is None:
            self.best = value
            self.num_bad = 0
            return True
        improved = (
            value < self.best - self.min_delta
            if self.mode == "min"
            else value > self.best + self.min_delta
        )
        if improved:
            self.best = value
            self.num_bad = 0
            return True
        self.num_bad += 1
        if self.num_bad >= self.patience:
            self.should_stop = True
        return False


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: Dict[str, Any],
    total_iterations: int,
) -> Any:
    sch_cfg = config.get("scheduler", {})
    name = str(sch_cfg.get("name", "cosine"))
    if name == "none" or name is None:
        return None
    if name == "linear":
        warmup = int(sch_cfg.get("warmup_iterations", 0))

        def lr_lambda(it: int) -> float:
            if it < warmup:
                return float(it + 1) / float(max(1, warmup))
            progress = (it - warmup) / float(max(1, total_iterations - warmup))
            return max(0.0, 1.0 - progress)

        return LambdaLR(optimizer, lr_lambda=lr_lambda)
    if name == "cosine":
        return CosineAnnealingLR(
            optimizer,
            T_max=max(1, total_iterations),
            eta_min=float(sch_cfg.get("eta_min", 0.0)),
        )
    if name == "plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode=str(sch_cfg.get("mode", "min")),
            factor=float(sch_cfg.get("factor", 0.5)),
            patience=int(sch_cfg.get("patience", 5)),
            threshold=float(sch_cfg.get("threshold", 0.5)),
        )
    raise ValueError(f"Unknown scheduler: {name}")
