"""Save / resume training checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch

from src.utils.reproducibility import get_git_commit, get_rng_states, set_rng_states


def save_checkpoint(
    path: Union[str, Path],
    generator: torch.nn.Module,
    discriminator: Optional[torch.nn.Module],
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: Optional[torch.optim.Optimizer],
    scheduler_g: Any,
    scheduler_d: Any,
    scaler: Optional[torch.cuda.amp.GradScaler],
    iteration: int,
    epoch: int,
    best_metrics: Dict[str, float],
    config: Dict[str, Any],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generator": generator.state_dict(),
        "discriminator": discriminator.state_dict() if discriminator is not None else None,
        "optimizer_g": optimizer_g.state_dict(),
        "optimizer_d": optimizer_d.state_dict() if optimizer_d is not None else None,
        "scheduler_g": scheduler_g.state_dict() if scheduler_g is not None else None,
        "scheduler_d": scheduler_d.state_dict() if scheduler_d is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "iteration": iteration,
        "epoch": epoch,
        "best_metrics": best_metrics,
        "config": config,
        "rng_states": get_rng_states(),
        "git_commit": get_git_commit(),
    }
    torch.save(payload, str(path))


def load_checkpoint(
    path: Union[str, Path],
    generator: torch.nn.Module,
    discriminator: Optional[torch.nn.Module],
    optimizer_g: Optional[torch.optim.Optimizer] = None,
    optimizer_d: Optional[torch.optim.Optimizer] = None,
    scheduler_g: Any = None,
    scheduler_d: Any = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    map_location: Union[str, torch.device] = "cpu",
    restore_rng: bool = True,
) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(str(path), map_location=map_location, weights_only=False)
    generator.load_state_dict(ckpt["generator"])
    if discriminator is not None and ckpt.get("discriminator") is not None:
        discriminator.load_state_dict(ckpt["discriminator"])
    if optimizer_g is not None and ckpt.get("optimizer_g") is not None:
        optimizer_g.load_state_dict(ckpt["optimizer_g"])
    if optimizer_d is not None and ckpt.get("optimizer_d") is not None:
        optimizer_d.load_state_dict(ckpt["optimizer_d"])
    if scheduler_g is not None and ckpt.get("scheduler_g") is not None:
        scheduler_g.load_state_dict(ckpt["scheduler_g"])
    if scheduler_d is not None and ckpt.get("scheduler_d") is not None:
        scheduler_d.load_state_dict(ckpt["scheduler_d"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    if restore_rng and ckpt.get("rng_states") is not None:
        set_rng_states(ckpt["rng_states"])
    return ckpt
