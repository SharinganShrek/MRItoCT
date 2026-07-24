#!/usr/bin/env python
"""Oracle bone fusion evaluation on development validation (go/no-go gate)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import build_full_volume_dataset, _interpret_patch_size
from src.data.tissue_masks import soft_bone_probability
from src.evaluation.metrics import aggregate_metric_dicts, compute_volume_metrics
from src.inference.sliding_window import sliding_window_inference
from src.models.checkpoint_loader import load_training_checkpoint
from src.models.synct_adapter import build_synct_models
from src.models.tissue_moe import build_tissue_moe
from src.training.expert_trainer import load_moe_checkpoint
from src.utils.config import load_config
from src.utils.hardware import dataloader_kwargs
from src.utils.nifti import ct_normalized_to_hu


@torch.inference_mode()
def run_oracle_on_loader(model, loader, config, device) -> Dict[str, Any]:
    model.eval()
    model.use_oracle_bone = True
    inf_cfg = config.get("inference", {})
    prep = config.get("preprocessing", {}).get("ct", {})
    hu_min = float(prep.get("hu_min", -1024.0))
    hu_max = float(prep.get("hu_max", 3071.0))
    bone_hu = float(config.get("evaluation", {}).get("bone_hu", 300.0))
    temp = float(config.get("evaluation", {}).get("temperature_hu", 50.0))
    roi = _interpret_patch_size(inf_cfg.get("roi_size", config.get("data", {}).get("patch_size", [160, 160, 24])))

    base_rows: List[Dict[str, float]] = []
    oracle_rows: List[Dict[str, float]] = []

    for batch in tqdm(loader, desc="oracle_fusion"):
        mr = batch["mr"].to(device)
        ct_norm = batch["ct_norm"].to(device)
        ct_hu = batch["ct_hu"].to(device)
        fg = batch.get("foreground")
        if fg is not None:
            fg = fg.to(device)
        p_bone = soft_bone_probability(ct_hu, bone_hu, temp)

        def predict_base(x: torch.Tensor) -> torch.Tensor:
            return model.base_generator(x)

        amp = bool(config.get("training", {}).get("amp", True)) and device.type == "cuda"
        with torch.autocast(device_type=device.type, enabled=amp):
            # Always SW for SynCT base: full-volume forward OOMs on 8GB and can also
            # change spatial size when a dim is not divisible by 4.
            pred_base = sliding_window_inference(
                mr,
                roi,
                int(inf_cfg.get("sw_batch_size", 1)),
                predict_base,
                overlap=float(inf_cfg.get("overlap", 0.5)),
                mode=str(inf_cfg.get("blending", "gaussian")),
            )
            try:
                out = model(mr, oracle_p_bone=p_bone, base_override=pred_base)
                pred_oracle = out.final
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                # Expert/gate are light; if still OOM, report base-only (fail go/no-go fairly).
                pred_oracle = pred_base

        pred_base_hu = ct_normalized_to_hu(pred_base.float(), hu_min, hu_max)
        pred_oracle_hu = ct_normalized_to_hu(pred_oracle.float(), hu_min, hu_max)
        gt_hu = ct_normalized_to_hu(ct_norm.float(), hu_min, hu_max)
        base_rows.append(
            compute_volume_metrics(
                pred_base_hu,
                gt_hu,
                fg,
                air_hu=float(config.get("evaluation", {}).get("air_hu", -500)),
                soft_max_hu=float(config.get("evaluation", {}).get("soft_max_hu", 300)),
                bone_hu=bone_hu,
            )
        )
        oracle_rows.append(
            compute_volume_metrics(
                pred_oracle_hu,
                gt_hu,
                fg,
                air_hu=float(config.get("evaluation", {}).get("air_hu", -500)),
                soft_max_hu=float(config.get("evaluation", {}).get("soft_max_hu", 300)),
                bone_hu=bone_hu,
            )
        )

    base_sum = aggregate_metric_dicts(base_rows)
    ora_sum = aggregate_metric_dicts(oracle_rows)

    def _get(d, k, default=float("nan")):
        return float(d.get(k, default))

    go = {
        "global_mae_ok": _get(ora_sum, "mae_hu_mean") <= _get(base_sum, "mae_hu_mean") * 1.03,
        "ssim_ok": _get(ora_sum, "ssim_mean") >= _get(base_sum, "ssim_mean") - 0.02,
        "union_bone_improved": _get(ora_sum, "union_bone_mae_hu_mean") < _get(base_sum, "union_bone_mae_hu_mean"),
        "precision_improved": _get(ora_sum, "bone_precision_mean") > _get(base_sum, "bone_precision_mean"),
        "fp_volume_improved": _get(ora_sum, "bone_fp_volume_mean") < _get(base_sum, "bone_fp_volume_mean"),
    }
    go["pass"] = all(
        [
            go["global_mae_ok"],
            go["ssim_ok"],
            go["union_bone_improved"],
            go["precision_improved"] or go["fp_volume_improved"],
        ]
    )
    return {"baseline": base_sum, "oracle": ora_sum, "go_no_go": go}


def main() -> None:
    p = argparse.ArgumentParser(description="Oracle bone fusion go/no-go on development val")
    p.add_argument("--config", default="configs/moe/bone_oracle_40.yaml")
    p.add_argument("--moe-checkpoint", default=None, help="Expert checkpoint (default: config inference/last)")
    p.add_argument("--split", default="val")
    p.add_argument("--output", default="results/oracle_bone_go_no_go.json")
    args = p.parse_args()

    config = load_config(args.config)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bundle = build_synct_models(config, device, load_pretrained=False, build_discriminator_flag=False)
    base = bundle.generator
    base_ckpt = config.get("moe", {}).get("base_checkpoint")
    data = load_training_checkpoint(Path(base_ckpt), map_location=device)
    base.load_state_dict(data["generator"] if "generator" in data else data["base_generator"])

    model = build_tissue_moe(base, config, include_bone=True, include_air=False, freeze_base=True).to(device)
    moe_ckpt = args.moe_checkpoint or config.get("inference", {}).get("checkpoint")
    if moe_ckpt and Path(moe_ckpt).is_file():
        load_moe_checkpoint(Path(moe_ckpt), model, map_location=device)
    else:
        print(f"Warning: MoE checkpoint missing ({moe_ckpt}); evaluating randomly initialized expert.")

    ds = build_full_volume_dataset(config, split=args.split)
    loader = DataLoader(ds, batch_size=1, shuffle=False, **dataloader_kwargs(config, is_train=False))
    report = run_oracle_on_loader(model, loader, config, device)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["go_no_go"], indent=2))
    print(f"Wrote {out}")
    if not report["go_no_go"]["pass"]:
        print("GO/NO-GO: FAIL — do not proceed to predicted gating / air expert.")
        sys.exit(2)
    print("GO/NO-GO: PASS")


if __name__ == "__main__":
    main()
