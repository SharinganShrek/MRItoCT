"""Ensure synthetic CTs for 3 panel patients across presentation models, then build visual tables.

Patients: 1BA222, 1BA054, 1BA105 (same IDs for every method).
Outputs:
  presentation_pack/figures/visual_table_*.png
  presentation_pack/visual_panel/ (per-slice crops + index)
  outputs/presentation_panel/<model>/<patient>/ when inference is needed
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference.predictor import run_inference
from src.utils.config import load_config

PATIENTS = ["1BA222", "1BA054", "1BA105"]
SPLIT_FILE = ROOT / "splits" / "presentation_panel_3.txt"
PANEL_OUT = ROOT / "outputs" / "presentation_panel"
FIG_DIR = ROOT / "presentation_pack" / "figures"
VIS_DIR = ROOT / "presentation_pack" / "visual_panel"

# (key, plain Turkish label, config path or None, checkpoint or None, existing output dir name)
# Existing dirs are searched first; missing patients are generated under presentation_panel/<key>.
MODELS: List[Dict[str, Any]] = [
    {
        "key": "zero_shot",
        "label": "Zero-shot\n(no training)",
        "short": "Zero-shot",
        "config": "configs/zero_shot.yaml",
        "checkpoint": None,
        "existing": "zero_shot",
    },
    {
        "key": "scratch_20",
        "label": "Scratch\n(20 patients)",
        "short": "Scratch (20)",
        "config": "configs/scratch_20.yaml",
        "checkpoint": "checkpoints/scratch_20/best_global_mae.pt",
        "existing": "scratch_20",
    },
    {
        "key": "standard_finetune_20",
        "label": "Standard FT\n(20 patients)",
        "short": "Standard FT (20)",
        "config": "configs/standard_finetune_20.yaml",
        "checkpoint": "checkpoints/standard_finetune_20/best_global_mae.pt",
        "existing": "standard_finetune_20",
    },
    {
        "key": "bone_frequency_finetune_40",
        "label": "Bone-frequency FT\n(40 patients)",
        "short": "Bone-freq FT (40)",
        "config": "configs/bone_frequency_finetune_40.yaml",
        "checkpoint": "checkpoints/bone_frequency_finetune_40/best_global_mae.pt",
        "existing": "bone_frequency_finetune_40",
    },
    {
        "key": "global_baseline_ft_40",
        "label": "Baseline FT\n(40 patients)",
        "short": "Baseline FT",
        "config": "configs/moe/global_baseline_ft_40.yaml",
        "checkpoint": "checkpoints/global_baseline_ft_40/best_global_mae.pt",
        "existing": "global_baseline_ft_40_dev_val",
    },
    {
        "key": "bone_joint_ft_40",
        "label": "Joint MoE\n(bone residual)",
        "short": "Joint MoE",
        "config": "configs/moe/bone_joint_ft_40.yaml",
        "checkpoint": "checkpoints/bone_joint_ft_40/best_feasible_bone.pt",
        "existing": "bone_joint_ft_40",
    },
    {
        "key": "preserve_expert_42",
        "label": "Preserve + expert\n(seed 42)",
        "short": "Expert seed 42",
        "config": "configs/moe/bone_joint_preserve_v1_expert.yaml",
        "checkpoint": "checkpoints/bone_joint_preserve_v1_expert/best_feasible_bone.pt",
        "existing": "bone_joint_preserve_v1_expert",
    },
    {
        "key": "preserve_expert_2026",
        "label": "Preserve + expert\n(seed 2026)",
        "short": "Expert seed 2026",
        "config": "configs/moe/bone_joint_preserve_v1_expert_seed2026.yaml",
        "checkpoint": "checkpoints/bone_joint_preserve_v1_expert_seed2026/best_feasible_bone.pt",
        "existing": "bone_joint_preserve_v1_expert_seed2026",
    },
    {
        "key": "preserve_expert_1337",
        "label": "Preserve + expert\n(seed 1337)",
        "short": "Expert seed 1337",
        "config": "configs/moe/bone_joint_preserve_v1_expert_seed1337.yaml",
        "checkpoint": "checkpoints/bone_joint_preserve_v1_expert_seed1337/best_feasible_bone.pt",
        "existing": "bone_joint_preserve_v1_expert_seed1337",
    },
]

CT_VMIN, CT_VMAX = -200.0, 1000.0
MR_VMIN, MR_VMAX = 0.0, 1.0


def _sct_path(model: Dict[str, Any], patient: str) -> Optional[Path]:
    candidates = [
        PANEL_OUT / model["key"] / patient / "synthetic_ct.nii.gz",
        ROOT / "outputs" / model["existing"] / patient / "synthetic_ct.nii.gz",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def _missing_patients(model: Dict[str, Any]) -> List[str]:
    return [p for p in PATIENTS if _sct_path(model, p) is None]


def ensure_inferences(skip_infer: bool = False) -> None:
    SPLIT_FILE.write_text("\n".join(PATIENTS) + "\n", encoding="utf-8")
    for model in MODELS:
        missing = _missing_patients(model)
        if not missing:
            print(f"[ok] {model['key']}: all patients present")
            continue
        if skip_infer:
            print(f"[skip] {model['key']}: missing {missing}")
            continue
        print(f"[infer] {model['key']}: generating {missing}")
        cfg = load_config(str(ROOT / model["config"]))
        out_dir = PANEL_OUT / model["key"]
        cfg["experiment"]["name"] = f"presentation_panel_{model['key']}"
        cfg["experiment"]["output_dir"] = str(out_dir)
        cfg["data"]["val_split"] = str(SPLIT_FILE.relative_to(ROOT)).replace("\\", "/")
        cfg["data"]["test_split"] = str(SPLIT_FILE.relative_to(ROOT)).replace("\\", "/")
        # Keep data.root local if absolute OneDrive paths are stale
        cfg["data"]["root"] = "Task1/Task1/brain"
        if model["checkpoint"]:
            cfg.setdefault("inference", {})["checkpoint"] = model["checkpoint"]
        # Only predict missing patients: write a temp split
        tmp_split = ROOT / "splits" / f"_tmp_panel_{model['key']}.txt"
        tmp_split.write_text("\n".join(missing) + "\n", encoding="utf-8")
        cfg["data"]["val_split"] = str(tmp_split.relative_to(ROOT)).replace("\\", "/")
        run_inference(cfg, split="val")
        # Move any newly written patients already under out_dir; done by predictor
        still = _missing_patients(model)
        if still:
            raise RuntimeError(f"After inference, still missing for {model['key']}: {still}")


def dhw_to_xyz(vol: np.ndarray) -> np.ndarray:
    """Cache/tensors are (Z,Y,X); NIfTI outputs are (X,Y,Z)."""
    return np.ascontiguousarray(np.transpose(vol, (2, 1, 0)))


def load_volume_pair(patient: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return MRI (display-scaled) and CT HU in NIfTI (X,Y,Z) space."""
    path = ROOT / "cache" / "preprocessed" / patient / "volume.pt"
    data = torch.load(path, map_location="cpu", weights_only=False)
    mr = dhw_to_xyz(data["mr"].numpy())
    ct = dhw_to_xyz(data["ct_hu"].numpy())
    lo, hi = np.percentile(mr, [1, 99])
    mr_disp = np.clip((mr - lo) / max(hi - lo, 1e-6), 0, 1)
    return mr_disp.astype(np.float32), ct.astype(np.float32)


def load_sct(path: Path) -> np.ndarray:
    """Load synthetic CT already stored as NIfTI (X,Y,Z)."""
    return nib.load(str(path)).get_fdata(dtype=np.float32)


def mid_axial(vol_xyz: np.ndarray) -> np.ndarray:
    z = vol_xyz.shape[2] // 2
    return np.rot90(vol_xyz[:, :, z])


def show_ct(ax, img: np.ndarray, title: str, *, is_mr: bool = False) -> None:
    if is_mr:
        ax.imshow(img, cmap="gray", vmin=MR_VMIN, vmax=MR_VMAX)
    else:
        ax.imshow(img, cmap="gray", vmin=CT_VMIN, vmax=CT_VMAX)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def build_phase_a_table() -> Path:
    models = MODELS[:4]
    ncols = 2 + len(models)
    fig, axes = plt.subplots(len(PATIENTS), ncols, figsize=(2.1 * ncols, 2.35 * len(PATIENTS)))
    for r, patient in enumerate(PATIENTS):
        mr, ct = load_volume_pair(patient)
        show_ct(axes[r, 0], mid_axial(mr), "MRI" if r == 0 else "", is_mr=True)
        show_ct(axes[r, 1], mid_axial(ct), "Real CT" if r == 0 else "")
        axes[r, 0].set_ylabel(patient, fontsize=9, rotation=90, labelpad=8)
        for c, model in enumerate(models):
            path = _sct_path(model, patient)
            assert path is not None, f"missing {model['key']} {patient}"
            show_ct(axes[r, c + 2], mid_axial(load_sct(path)), model["label"] if r == 0 else "")
    fig.suptitle(
        "Same 3 patients — Phase 1 models (mid-slice, CT window −200…1000 HU)",
        fontsize=11,
        y=1.01,
    )
    fig.tight_layout()
    out = FIG_DIR / "visual_table_phaseA_3patients.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return out


def build_moe_table() -> Path:
    models = MODELS[4:]
    ncols = 2 + len(models)
    fig, axes = plt.subplots(len(PATIENTS), ncols, figsize=(2.0 * ncols, 2.35 * len(PATIENTS)))
    for r, patient in enumerate(PATIENTS):
        mr, ct = load_volume_pair(patient)
        show_ct(axes[r, 0], mid_axial(mr), "MRI" if r == 0 else "", is_mr=True)
        show_ct(axes[r, 1], mid_axial(ct), "Real CT" if r == 0 else "")
        axes[r, 0].set_ylabel(patient, fontsize=9, rotation=90, labelpad=8)
        for c, model in enumerate(models):
            path = _sct_path(model, patient)
            assert path is not None, f"missing {model['key']} {patient}"
            show_ct(axes[r, c + 2], mid_axial(load_sct(path)), model["label"] if r == 0 else "")
    fig.suptitle(
        "Same 3 patients — Phase 2 bone-residual MoE models (mid-slice, −200…1000 HU)",
        fontsize=11,
        y=1.01,
    )
    fig.tight_layout()
    out = FIG_DIR / "visual_table_moe_3patients.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return out


def build_full_table() -> Path:
    """Phase-1 methods + preserve/expert seeds (excludes Baseline FT and Joint MoE)."""
    skip = {"global_baseline_ft_40", "bone_joint_ft_40"}
    models = [m for m in MODELS if m["key"] not in skip]
    ncols = 2 + len(models)
    fig, axes = plt.subplots(len(PATIENTS), ncols, figsize=(1.65 * ncols, 2.2 * len(PATIENTS)))
    for r, patient in enumerate(PATIENTS):
        mr, ct = load_volume_pair(patient)
        show_ct(axes[r, 0], mid_axial(mr), "MRI" if r == 0 else "", is_mr=True)
        show_ct(axes[r, 1], mid_axial(ct), "Real\nCT" if r == 0 else "")
        axes[r, 0].set_ylabel(patient, fontsize=8, rotation=90, labelpad=6)
        for c, model in enumerate(models):
            path = _sct_path(model, patient)
            assert path is not None
            title = model["short"].replace(" ", "\n") if r == 0 else ""
            show_ct(axes[r, c + 2], mid_axial(load_sct(path)), title)
    fig.suptitle(
        "Visual comparison — 3 patients × Phase-1 + preserve/expert models (mid-axial slice)",
        fontsize=10,
        y=1.02,
    )
    fig.tight_layout()
    out = FIG_DIR / "visual_table_all_models_3patients.png"
    fig.savefig(out, dpi=280, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return out


def build_per_patient_strips() -> None:
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    for patient in PATIENTS:
        mr, ct = load_volume_pair(patient)
        n = 2 + len(MODELS)
        fig, axes = plt.subplots(1, n, figsize=(1.7 * n, 2.4))
        show_ct(axes[0], mid_axial(mr), "MRI", is_mr=True)
        show_ct(axes[1], mid_axial(ct), "Real CT")
        for i, model in enumerate(MODELS):
            path = _sct_path(model, patient)
            assert path is not None
            show_ct(axes[i + 2], mid_axial(load_sct(path)), model["short"])
        fig.suptitle(f"Patient {patient} — all models", fontsize=11)
        fig.tight_layout()
        out = VIS_DIR / f"strip_{patient}.png"
        fig.savefig(out, dpi=260, bbox_inches="tight")
        # also copy into figures for easy slide drop-in
        fig.savefig(FIG_DIR / f"visual_strip_{patient}.png", dpi=260, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {out}")


def write_metrics_sidecar() -> Path:
    """Per-patient MAE from metrics.json when available."""
    rows = []
    for patient in PATIENTS:
        row: Dict[str, Any] = {"patient": patient}
        _, ct = load_volume_pair(patient)
        for model in MODELS:
            path = _sct_path(model, patient)
            assert path is not None
            pred = load_sct(path)
            # align shapes if needed by center crop
            if pred.shape != ct.shape:
                # try match by simple truncate/pad to ct shape mid
                mae = float("nan")
            else:
                mae = float(np.mean(np.abs(pred - ct)))
            # prefer metrics.json
            mj = path.parent / "metrics.json"
            if mj.is_file():
                m = json.loads(mj.read_text(encoding="utf-8"))
                row[f"{model['key']}_mae"] = round(float(m.get("mae_hu", mae)), 2)
                row[f"{model['key']}_bone_mae"] = round(float(m.get("bone_mae_hu", float("nan"))), 2)
                row[f"{model['key']}_ssim"] = round(float(m.get("ssim", float("nan"))), 4)
            else:
                row[f"{model['key']}_mae"] = round(mae, 2) if mae == mae else None
        rows.append(row)
    out = ROOT / "presentation_pack" / "tables" / "table11_visual_panel_3patients_metrics.csv"
    import csv

    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")
    return out


def write_panel_readme() -> None:
    lines = [
        "# Visual comparison panel",
        "",
        "Patients (same for every method): **1BA222**, **1BA054**, **1BA105**",
        "",
        "Models:",
    ]
    for m in MODELS:
        lines.append(f"- `{m['key']}` — {m['short']}")
    lines += [
        "",
        "Main figures:",
        "- `figures/visual_table_phaseA_3patients.png`",
        "- `figures/visual_table_moe_3patients.png`",
        "- `figures/visual_table_all_models_3patients.png`",
        "- `figures/visual_strip_<patient>.png`",
        "",
        "CT display window: −200 … 1000 HU (mid-axial slice).",
        "Regenerate: `python scripts/build_presentation_visual_panel.py`",
    ]
    (VIS_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--skip-infer", action="store_true")
    p.add_argument("--figures-only", action="store_true", help="Only build figures (assume volumes exist)")
    args = p.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    if not args.figures_only:
        ensure_inferences(skip_infer=args.skip_infer)
    # verify
    for model in MODELS:
        miss = _missing_patients(model)
        if miss:
            raise SystemExit(f"Missing synthetic CT for {model['key']}: {miss}")
    build_phase_a_table()
    build_moe_table()
    build_full_table()
    build_per_patient_strips()
    write_metrics_sidecar()
    write_panel_readme()
    print("DONE")


if __name__ == "__main__":
    main()
