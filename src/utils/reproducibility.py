"""Seed and environment capture for reproducible experiments."""

from __future__ import annotations

import os
import platform
import random
import socket
import subprocess
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch (CPU/CUDA). Optionally enable deterministic mode."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            # Some ops may not support deterministic algorithms on all builds.
            pass
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    """DataLoader worker init function for reproducible augmentations."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_git_commit(repo_root: Optional[str] = None) -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


def collect_environment_info(repo_root: Optional[str] = None) -> Dict[str, Any]:
    """Collect runtime environment metadata for experiment logging."""
    info: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "git_commit": get_git_commit(repo_root),
    }
    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda
        info["cudnn_version"] = torch.backends.cudnn.version()
        info["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
        info["gpu_count"] = torch.cuda.device_count()
    else:
        info["cuda_version"] = None
        info["cudnn_version"] = None
        info["gpu_name"] = None
        info["gpu_vram_gb"] = None
        info["gpu_count"] = 0

    try:
        import monai

        info["monai_version"] = monai.__version__
    except Exception:
        info["monai_version"] = None

    return info


def get_rng_states() -> Dict[str, Any]:
    states: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda"] = torch.cuda.get_rng_state_all()
    return states


def _as_cpu_byte_tensor(state: Any) -> torch.Tensor:
    """Normalize RNG blobs for torch.set_rng_state after CUDA map_location loads."""
    if torch.is_tensor(state):
        state = state.detach().to("cpu").contiguous()
        if state.dtype != torch.uint8:
            state = state.to(torch.uint8)
        # map_location=cuda turns ByteTensor into a plain uint8 CUDA tensor;
        # set_rng_state requires a CPU torch.ByteTensor.
        return torch.ByteTensor(state.numpy())
    return torch.ByteTensor(np.asarray(state, dtype=np.uint8))


def set_rng_states(states: Dict[str, Any]) -> None:
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch" in states:
        torch.set_rng_state(_as_cpu_byte_tensor(states["torch"]))
    if "torch_cuda" in states and torch.cuda.is_available():
        cuda_states = states["torch_cuda"]
        if isinstance(cuda_states, (list, tuple)):
            torch.cuda.set_rng_state_all([_as_cpu_byte_tensor(s) for s in cuda_states])
        else:
            torch.cuda.set_rng_state(_as_cpu_byte_tensor(cuda_states))
