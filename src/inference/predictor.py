"""Full-volume inference pipeline writing NIfTI + per-patient metrics."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import build_full_volume_dataset
from src.evaluation.metrics import compute_volume_metrics
from src.evaluation.visualization import save_comparison_views
from src.inference.sliding_window import sliding_window_inference
from src.models.checkpoint_loader import load_pretrained_synct, load_training_checkpoint
from src.models.synct_adapter import build_synct_models
from src.models.tissue_moe import TissueResidualMoE, build_tissue_moe
from src.training.expert_trainer import load_moe_checkpoint
from src.utils.config import save_config
from src.utils.hardware import dataloader_kwargs, format_oom_message, gpu_memory_stats, reset_peak_memory_stats
from src.utils.nifti import ct_normalized_to_hu, save_nifti, synct_normalized_to_hu, tensor_dhw_to_nifti_xyz
from src.utils.reproducibility import set_seed

EXPERT_METHODS = frozenset(
    {
        "bone_residual",
        "air_residual",
        "tissue_moe",
        "bone_oracle",
        "joint_moe",
    }
)


class _MoEFinalWrapper(nn.Module):
    """Expose MoE ``final`` as a plain generator for sliding-window inference."""

    def __init__(self, moe: TissueResidualMoE) -> None:
        super().__init__()
        self.moe = moe

    def forward(self, mr: torch.Tensor) -> torch.Tensor:
        return self.moe(mr).final


def _resolve_inference_checkpoint(config: Dict[str, Any], method: str) -> Optional[Path]:
    ckpt = config.get("inference", {}).get("checkpoint") or config.get("training", {}).get("resume")
    if ckpt:
        return Path(str(ckpt))
    if method == "zero_shot":
        return None
    exp = config.get("experiment", {})
    ckpt_dir = Path(exp.get("checkpoint_dir", f"checkpoints/{exp.get('name', 'experiment')}"))
    for name in (
        "best_feasible_bone.pt",
        "best_global_mae.pt",
        "best_ssim.pt",
        "best_bone_mae.pt",
        "last.pt",
    ):
        cand = ckpt_dir / name
        if cand.is_file():
            return cand
    return ckpt_dir / "best_global_mae.pt"


def _is_moe_payload(data: Dict[str, Any]) -> bool:
    if data.get("kind") == "tissue_moe":
        return True
    return data.get("bone_expert") is not None or data.get("air_expert") is not None


def _load_moe_for_inference(
    config: Dict[str, Any],
    device: torch.device,
    path: Path,
) -> nn.Module:
    method = str(config.get("experiment", {}).get("method", "bone_residual"))
    moe_cfg = config.get("moe", {})
    include_air = method in {"air_residual", "tissue_moe"} or bool(moe_cfg.get("include_air", False))
    bundle = build_synct_models(config, device, load_pretrained=False, build_discriminator_flag=False)
    model = build_tissue_moe(
        bundle.generator,
        config,
        include_bone=True,
        include_air=include_air,
        freeze_base=True,
    ).to(device)
    model.use_oracle_bone = bool(moe_cfg.get("use_oracle_bone", False))
    model.use_oracle_air = bool(moe_cfg.get("use_oracle_air", False))
    load_moe_checkpoint(path, model, map_location=device)
    # Inference-time gate calibration (overrides checkpoint defaults from build)
    model.gate_logit_threshold = float(moe_cfg.get("gate_logit_threshold", model.gate_logit_threshold))
    model.gate_temperature = float(moe_cfg.get("gate_temperature", model.gate_temperature))
    hard_th = moe_cfg.get("gate_threshold", None)
    if hard_th is not None:
        model.gate_threshold = float(hard_th)
    model.eval()
    return _MoEFinalWrapper(model)


def _load_generator_for_inference(config: Dict[str, Any], device: torch.device) -> torch.nn.Module:
    method = str(config.get("experiment", {}).get("method", "zero_shot"))
    path = _resolve_inference_checkpoint(config, method)

    if method == "zero_shot":
        bundle = build_synct_models(
            config,
            device,
            load_pretrained=True,
            build_discriminator_flag=False,
        )
        generator = bundle.generator
        generator.eval()
        return generator

    if path is None or not path.is_file():
        raise FileNotFoundError(
            f"Inference checkpoint not found: {path}\n"
            "Set inference.checkpoint to a training checkpoint (.pt) or use method=zero_shot "
            "with model.pretrained_checkpoint=best_net_G.pth"
        )

    data = load_training_checkpoint(path, map_location=device)
    if method in EXPERT_METHODS or _is_moe_payload(data):
        return _load_moe_for_inference(config, device, path)

    bundle = build_synct_models(
        config,
        device,
        load_pretrained=False,
        build_discriminator_flag=False,
    )
    generator = bundle.generator
    if "generator" in data:
        generator.load_state_dict(data["generator"])
    elif "base_generator" in data:
        generator.load_state_dict(data["base_generator"])
    else:
        load_pretrained_synct(generator, path, map_location=device)
    generator.eval()
    return generator


@torch.inference_mode()
def run_inference(config: Dict[str, Any], split: str = "test") -> Path:
    set_seed(int(config.get("reproducibility", {}).get("seed", 42)))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    exp = config.get("experiment", {})
    out_root = Path(exp.get("output_dir", f"outputs/{exp.get('name', 'experiment')}"))
    out_root.mkdir(parents=True, exist_ok=True)
    save_config(config, out_root / "config_resolved.yaml")

    generator = _load_generator_for_inference(config, device)
    ds = build_full_volume_dataset(config, split=split)
    loader = DataLoader(ds, batch_size=1, shuffle=False, **dataloader_kwargs(config, is_train=False))

    inf_cfg = config.get("inference", {})
    from src.data.dataset import _interpret_patch_size

    roi = _interpret_patch_size(inf_cfg.get("roi_size", config.get("data", {}).get("patch_size", [192, 192, 24])))
    prep_ct = config.get("preprocessing", {}).get("ct", {})
    hu_min = float(prep_ct.get("hu_min", -1024.0))
    hu_max = float(prep_ct.get("hu_max", 3071.0))
    use_synct_denorm = bool(inf_cfg.get("use_synct_denorm", False))

    reset_peak_memory_stats()
    for batch in tqdm(loader, desc=f"inference[{split}]"):
        pid = batch["patient_id"][0] if isinstance(batch["patient_id"], (list, tuple)) else batch["patient_id"]
        # DataLoader may wrap strings
        if isinstance(pid, (list, tuple)):
            pid = pid[0]
        mr = batch["mr"].to(device)
        ct_norm = batch["ct_norm"].to(device)
        fg = batch.get("foreground")
        if fg is not None:
            fg = fg.to(device)
        affine = batch["affine"][0].cpu().numpy() if torch.is_tensor(batch["affine"]) else np.array(batch["affine"])

        t0 = time.time()
        try:
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda" and bool(config.get("training", {}).get("amp", True))):
                pred = sliding_window_inference(
                    inputs=mr,
                    roi_size=roi,
                    sw_batch_size=int(inf_cfg.get("sw_batch_size", 1)),
                    predictor=lambda x: generator(x),
                    overlap=float(inf_cfg.get("overlap", 0.5)),
                    mode=str(inf_cfg.get("blending", "gaussian")),
                )
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(format_oom_message(roi, str(exc))) from exc

        elapsed = time.time() - t0
        mem = gpu_memory_stats(device)

        pred_f = pred.float()
        if use_synct_denorm:
            pred_hu = synct_normalized_to_hu(pred_f)
            gt_hu = synct_normalized_to_hu(ct_norm.float())
        else:
            pred_hu = ct_normalized_to_hu(pred_f, hu_min, hu_max)
            gt_hu = ct_normalized_to_hu(ct_norm.float(), hu_min, hu_max)

        err = torch.abs(pred_hu - gt_hu)
        patient_dir = out_root / str(pid)
        patient_dir.mkdir(parents=True, exist_ok=True)

        pred_xyz = tensor_dhw_to_nifti_xyz(pred_hu[0])
        gt_xyz = tensor_dhw_to_nifti_xyz(gt_hu[0])
        err_xyz = tensor_dhw_to_nifti_xyz(err[0])
        mr_xyz = tensor_dhw_to_nifti_xyz(mr[0])

        save_nifti(pred_xyz, patient_dir / "synthetic_ct.nii.gz", affine)
        save_nifti(gt_xyz, patient_dir / "ground_truth_ct.nii.gz", affine)
        save_nifti(err_xyz, patient_dir / "error_map.nii.gz", affine)

        metrics = compute_volume_metrics(
            pred_hu=pred_hu,
            gt_hu=gt_hu,
            foreground=fg,
            air_hu=float(config.get("evaluation", {}).get("air_hu", -500)),
            soft_max_hu=float(config.get("evaluation", {}).get("soft_max_hu", 300)),
            bone_hu=float(config.get("evaluation", {}).get("bone_hu", 300)),
        )
        metrics["inference_seconds"] = elapsed
        metrics["peak_gpu_memory_gb"] = mem["max_allocated_gb"]
        with (patient_dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        save_comparison_views(mr_xyz, pred_xyz, gt_xyz, patient_dir, str(pid))

    return out_root
