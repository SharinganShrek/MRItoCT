"""Comparison figure generation for synthetic CT outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_comparison_views(
    mr: np.ndarray,
    pred_hu: np.ndarray,
    gt_hu: np.ndarray,
    out_dir: Union[str, Path],
    patient_id: str,
) -> None:
    """Save axial/coronal/sagittal comparison PNGs. Arrays are ``(X,Y,Z)``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x, y, z = [s // 2 for s in mr.shape]
    views = {
        "axial": (mr[:, :, z], pred_hu[:, :, z], gt_hu[:, :, z]),
        "coronal": (mr[:, y, :], pred_hu[:, y, :], gt_hu[:, y, :]),
        "sagittal": (mr[x, :, :], pred_hu[x, :, :], gt_hu[x, :, :]),
    }
    for name, (m, p, g) in views.items():
        err = np.abs(p - g)
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
        axes[0].imshow(np.rot90(m), cmap="gray")
        axes[0].set_title("MRI")
        axes[1].imshow(np.rot90(p), cmap="gray")
        axes[1].set_title("Synthetic CT")
        axes[2].imshow(np.rot90(g), cmap="gray")
        axes[2].set_title("GT CT")
        im = axes[3].imshow(np.rot90(err), cmap="magma")
        axes[3].set_title("|Error| HU")
        fig.colorbar(im, ax=axes[3], fraction=0.046)
        for ax in axes:
            ax.axis("off")
        fig.suptitle(f"{patient_id} — {name}")
        fig.tight_layout()
        fig.savefig(out_dir / f"comparison_{name}.png", dpi=130)
        plt.close(fig)
