"""Validation with sliding-window inference and tissue metrics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from src.evaluation.metrics import aggregate_metric_dicts, compute_volume_metrics
from src.inference.sliding_window import sliding_window_inference
from src.utils.nifti import ct_normalized_to_hu


@torch.inference_mode()
def validate(
    generator: torch.nn.Module,
    dataloader: DataLoader,
    config: Dict[str, Any],
    device: torch.device,
) -> Dict[str, float]:
    generator.eval()
    inf_cfg = config.get("inference", {})
    prep_ct = config.get("preprocessing", {}).get("ct", {})
    hu_min = float(prep_ct.get("hu_min", -1024.0))
    hu_max = float(prep_ct.get("hu_max", 3071.0))
    roi = inf_cfg.get("roi_size", config.get("data", {}).get("patch_size", [192, 192, 24]))
    # interpret HWD vs DHW same as dataset
    from src.data.dataset import _interpret_patch_size

    roi_dhw = _interpret_patch_size(roi)

    per_patient: List[Dict[str, float]] = []
    for batch in dataloader:
        mr = batch["mr"].to(device)  # [B,C,D,H,W] with B=1
        ct_norm = batch["ct_norm"].to(device)
        fg = batch.get("foreground")
        if fg is not None:
            fg = fg.to(device)

        def _predict(x: torch.Tensor) -> torch.Tensor:
            return generator(x)

        amp = bool(config.get("training", {}).get("amp", True))
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            pred = sliding_window_inference(
                inputs=mr,
                roi_size=roi_dhw,
                sw_batch_size=int(inf_cfg.get("sw_batch_size", 1)),
                predictor=_predict,
                overlap=float(inf_cfg.get("overlap", 0.5)),
                mode=str(inf_cfg.get("blending", "gaussian")),
            )

        pred_hu = ct_normalized_to_hu(pred.float(), hu_min, hu_max)
        gt_hu = ct_normalized_to_hu(ct_norm.float(), hu_min, hu_max)
        metrics = compute_volume_metrics(
            pred_hu=pred_hu,
            gt_hu=gt_hu,
            foreground=fg,
            air_hu=float(config.get("evaluation", {}).get("air_hu", -500)),
            soft_max_hu=float(config.get("evaluation", {}).get("soft_max_hu", 300)),
            bone_hu=float(config.get("evaluation", {}).get("bone_hu", 300)),
        )
        per_patient.append(metrics)

    summary = aggregate_metric_dicts(per_patient)
    # expose common early-stopping aliases
    out = {f"val_{k}": float(v) for k, v in summary.items() if k.endswith("_mean") or True}
    # cleaner names
    rename = {
        "mae_hu_mean": "val_global_mae_hu",
        "bone_mae_hu_mean": "val_bone_mae_hu",
        "union_bone_mae_hu_mean": "val_union_bone_mae_hu",
        "bone_fp_volume_mean": "val_bone_fp_volume",
        "bone_precision_mean": "val_bone_precision",
        "soft_mae_hu_mean": "val_soft_mae_hu",
        "air_mae_hu_mean": "val_air_mae_hu",
        "ssim_mean": "val_ssim",
        "bone_dice_mean": "val_bone_dice",
        "bone_volume_ratio_mean": "val_bone_volume_ratio",
    }
    for src, dst in rename.items():
        if src in summary:
            out[dst] = float(summary[src])
    return out
