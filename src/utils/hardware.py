"""GPU memory helpers and OOM-friendly messaging for ~8 GB VRAM."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch


DEFAULT_PATCH_CANDIDATES: List[Tuple[int, int, int]] = [
    (192, 192, 24),
    (160, 160, 24),
    (160, 160, 32),
    (128, 128, 24),
]


def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def gpu_memory_stats(device: Optional[torch.device] = None) -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "reserved_gb": 0.0, "max_allocated_gb": 0.0}
    if device is None:
        device = torch.device("cuda:0")
    idx = device.index if device.index is not None else 0
    return {
        "allocated_gb": torch.cuda.memory_allocated(idx) / (1024**3),
        "reserved_gb": torch.cuda.memory_reserved(idx) / (1024**3),
        "max_allocated_gb": torch.cuda.max_memory_allocated(idx) / (1024**3),
    }


def reset_peak_memory_stats() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def format_oom_message(
    patch_size: Sequence[int],
    extra: Optional[str] = None,
) -> str:
    msg = (
        "CUDA out of memory on this GPU (~8 GB expected for RTX 4060).\n"
        f"  Current patch/roi size: {list(patch_size)}\n"
        "Suggested mitigations (in order):\n"
        "  1. Set data.patch_size / inference.roi_size to [160, 160, 24]\n"
        "  2. Enable training.amp: true and training.gradient_checkpointing: true\n"
        "  3. Increase training.grad_accum_steps and keep batch_size: 1\n"
        "  4. Reduce inference.sw_batch_size to 1 and overlap to 0.25\n"
        "  5. Close other GPU processes\n"
        "See README section 'RTX 4060 low-memory settings'."
    )
    if extra:
        msg = f"{msg}\nDetails: {extra}"
    return msg


def validate_patch_divisibility(
    patch_size: Sequence[int],
    downsample_factor: int = 4,
) -> None:
    """ResNet generator uses 2 stride-2 downsamples => spatial dims must be divisible by 4."""
    if len(patch_size) != 3:
        raise ValueError(f"patch_size must have 3 dims (D,H,W) or (H,W,D); got {patch_size}")
    bad = [int(p) for p in patch_size if int(p) % downsample_factor != 0]
    if bad:
        raise ValueError(
            f"Patch dims {list(patch_size)} are incompatible with downsample factor "
            f"{downsample_factor}. Each spatial size must be divisible by {downsample_factor}."
        )


def next_smaller_patch(
    current: Sequence[int],
    candidates: Optional[Sequence[Sequence[int]]] = None,
) -> Optional[Tuple[int, int, int]]:
    """Return the next smaller candidate patch after *current*, or None."""
    cands = [tuple(int(x) for x in c) for c in (candidates or DEFAULT_PATCH_CANDIDATES)]
    cur = tuple(int(x) for x in current)
    try:
        idx = cands.index(cur)  # type: ignore[arg-type]
    except ValueError:
        # fall back to any candidate with smaller volume
        vol = cur[0] * cur[1] * cur[2]
        smaller = [c for c in cands if c[0] * c[1] * c[2] < vol]
        return smaller[0] if smaller else None
    if idx + 1 < len(cands):
        return cands[idx + 1]
    return None


def dataloader_kwargs(config: Dict[str, Any], is_train: bool = True) -> Dict[str, Any]:
    """Sensible Windows-friendly DataLoader defaults."""
    data_cfg = config.get("data", {})
    num_workers = int(data_cfg.get("num_workers", 2 if is_train else 0))
    pin_memory = bool(data_cfg.get("pin_memory", torch.cuda.is_available()))
    persistent = bool(data_cfg.get("persistent_workers", num_workers > 0))
    kwargs: Dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = persistent
        kwargs["prefetch_factor"] = int(data_cfg.get("prefetch_factor", 2))
    return kwargs
