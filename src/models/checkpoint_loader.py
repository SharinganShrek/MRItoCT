"""Robust SynCT / research checkpoint loading with detailed mismatch reports."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Tuple, Union

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class LoadReport:
    path: str
    loaded_keys: int = 0
    missing_keys: List[str] = field(default_factory=list)
    unexpected_keys: List[str] = field(default_factory=list)
    shape_mismatches: List[str] = field(default_factory=list)
    param_norm_before: float = 0.0
    param_norm_after: float = 0.0
    contains_generator: bool = False
    contains_discriminator: bool = False
    raw_top_level_keys: List[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"Checkpoint: {self.path}",
            f"  Top-level keys: {self.raw_top_level_keys}",
            f"  Contains generator: {self.contains_generator}",
            f"  Contains discriminator: {self.contains_discriminator}",
            f"  Loaded parameters: {self.loaded_keys}",
            f"  Missing keys ({len(self.missing_keys)}): {self.missing_keys[:10]}",
            f"  Unexpected keys ({len(self.unexpected_keys)}): {self.unexpected_keys[:10]}",
            f"  Shape mismatches ({len(self.shape_mismatches)}): {self.shape_mismatches[:10]}",
            f"  Param L2 norm before -> after: {self.param_norm_before:.6f} -> {self.param_norm_after:.6f}",
        ]
        return "\n".join(lines)


def _param_l2_norm(module: nn.Module) -> float:
    total = 0.0
    with torch.no_grad():
        for p in module.parameters():
            total += float(p.detach().float().pow(2).sum().item())
    return total ** 0.5


def strip_module_prefix(state_dict: Mapping[str, Any]) -> Dict[str, Any]:
    """Remove ``module.`` prefix introduced by DataParallel."""
    if not state_dict:
        return {}
    keys = list(state_dict.keys())
    if all(k.startswith("module.") for k in keys):
        return {k[len("module.") :]: v for k, v in state_dict.items()}
    # Mixed: strip only where present
    out: Dict[str, Any] = {}
    for k, v in state_dict.items():
        out[k[len("module.") :] if k.startswith("module.") else k] = v
    return out


def _maybe_unwrap_generator_keys(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Map ``model.*`` (SynCT ResnetGenerator) or bare keys onto our ``net.*`` wrapper."""
    if not state_dict:
        return state_dict
    keys = list(state_dict.keys())
    # Official SynCT: keys like ``model.0.weight`` (ResnetGenerator.model)
    if all(k.startswith("model.") for k in keys):
        return {f"net.{k}": v for k, v in state_dict.items()}
    # Already wrapped
    if all(k.startswith("net.") for k in keys):
        return state_dict
    # Nested under generator / netG / G
    return state_dict


def extract_state_dict(
    checkpoint: Any,
    prefer: str = "generator",
) -> Tuple[Dict[str, Any], LoadReport]:
    """Extract a flat state_dict from various checkpoint layouts."""
    report = LoadReport(path="")
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint must be a dict, got {type(checkpoint)}")

    report.raw_top_level_keys = sorted(str(k) for k in checkpoint.keys())

    # Direct state_dict (tensor values)
    tensor_keys = [k for k, v in checkpoint.items() if torch.is_tensor(v)]
    if tensor_keys and len(tensor_keys) == len(checkpoint):
        sd = strip_module_prefix(checkpoint)
        report.contains_generator = True
        return _maybe_unwrap_generator_keys(sd), report

    candidates_g = [
        "generator",
        "netG",
        "G",
        "model_G",
        "state_dict_G",
        "generator_state_dict",
    ]
    candidates_d = [
        "discriminator",
        "netD",
        "D",
        "model_D",
        "state_dict_D",
        "discriminator_state_dict",
    ]

    report.contains_generator = any(k in checkpoint for k in candidates_g) or "state_dict" in checkpoint
    report.contains_discriminator = any(k in checkpoint for k in candidates_d)

    key_order = candidates_g if prefer == "generator" else candidates_d
    for key in key_order:
        if key in checkpoint and isinstance(checkpoint[key], dict):
            sd = strip_module_prefix(checkpoint[key])
            return _maybe_unwrap_generator_keys(sd) if prefer == "generator" else sd, report

    if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
        sd = strip_module_prefix(checkpoint["state_dict"])
        return _maybe_unwrap_generator_keys(sd), report

    # Fallback: treat whole dict as state_dict after filtering non-tensors
    filtered = {k: v for k, v in checkpoint.items() if torch.is_tensor(v)}
    if not filtered:
        raise KeyError(
            f"Could not find a generator state_dict in checkpoint. "
            f"Top-level keys: {report.raw_top_level_keys}"
        )
    sd = strip_module_prefix(filtered)
    report.contains_generator = True
    return _maybe_unwrap_generator_keys(sd), report


def load_state_dict_with_report(
    module: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    strict: bool = False,
) -> LoadReport:
    report = LoadReport(path="")
    report.param_norm_before = _param_l2_norm(module)
    model_sd = module.state_dict()

    filtered: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k not in model_sd:
            report.unexpected_keys.append(k)
            continue
        if model_sd[k].shape != v.shape:
            report.shape_mismatches.append(
                f"{k}: ckpt {tuple(v.shape)} vs model {tuple(model_sd[k].shape)}"
            )
            continue
        filtered[k] = v

    for k in model_sd:
        if k not in filtered:
            report.missing_keys.append(k)

    incompatible = module.load_state_dict(filtered, strict=strict)
    if hasattr(incompatible, "missing_keys"):
        # merge any extras from PyTorch
        for k in incompatible.missing_keys:
            if k not in report.missing_keys:
                report.missing_keys.append(k)
        for k in incompatible.unexpected_keys:
            if k not in report.unexpected_keys:
                report.unexpected_keys.append(k)

    report.loaded_keys = len(filtered)
    report.param_norm_after = _param_l2_norm(module)
    return report


def load_pretrained_synct(
    generator: nn.Module,
    checkpoint_path: Union[str, Path],
    strict: bool = False,
    map_location: Union[str, torch.device] = "cpu",
) -> LoadReport:
    """Load official SynCT generator weights (e.g. ``best_net_G.pth``)."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Pretrained SynCT checkpoint not found: {path}\n"
            "Download from the SynCT README Google Drive link and place it at the "
            "path configured under model.pretrained_checkpoint "
            "(expected official name: best_net_G.pth under checkpoints/jmi/)."
        )
    logger.info("Loading SynCT checkpoint from %s", path)
    obj = torch.load(str(path), map_location=map_location, weights_only=False)
    state_dict, report = extract_state_dict(obj, prefer="generator")
    report.path = str(path)
    logger.info("Checkpoint top-level keys: %s", report.raw_top_level_keys)
    logger.info("Generator model keys (sample): %s", list(generator.state_dict().keys())[:8])
    logger.info("Checkpoint keys (sample): %s", list(state_dict.keys())[:8])

    sub = load_state_dict_with_report(generator, state_dict, strict=strict)
    report.loaded_keys = sub.loaded_keys
    report.missing_keys = sub.missing_keys
    report.unexpected_keys = sub.unexpected_keys
    report.shape_mismatches = sub.shape_mismatches
    report.param_norm_before = sub.param_norm_before
    report.param_norm_after = sub.param_norm_after
    report.contains_generator = True

    if report.loaded_keys == 0:
        raise RuntimeError(
            "No parameters were loaded from the checkpoint. "
            f"Shape mismatches: {report.shape_mismatches}. "
            f"Unexpected: {report.unexpected_keys[:20]}"
        )
    if abs(report.param_norm_after - report.param_norm_before) < 1e-12:
        logger.warning(
            "Parameter norm unchanged after loading — weights may not have been applied."
        )
    logger.info("\n%s", report.summary())
    return report


def load_training_checkpoint(
    path: Union[str, Path],
    map_location: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Training checkpoint not found: {path}")
    return torch.load(str(path), map_location=map_location, weights_only=False)
