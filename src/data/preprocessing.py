"""Offline preprocessing with cache and QC visualizations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from src.data.quality_control import PatientPair, discover_patients, qc_patient
from src.utils.nifti import (
    NiftiVolume,
    ct_hu_to_normalized,
    load_nifti,
    nifti_xyz_to_tensor_dhw,
    reorient_to_ras,
    save_nifti,
    tensor_dhw_to_nifti_xyz,
)


@dataclass
class PreprocessConfig:
    orient_to_ras: bool = True
    resample_ct_to_mr: bool = True
    mr_norm: str = "robust_zscore"  # robust_zscore | minmax | synct
    mr_p_low: float = 0.5
    mr_p_high: float = 99.5
    ct_hu_min: float = -1024.0
    ct_hu_max: float = 3071.0
    foreground_percentile: float = 1.0


def _foreground_mask(mr: np.ndarray, percentile: float = 1.0) -> np.ndarray:
    thr = np.percentile(mr, percentile)
    mask = mr > thr
    mask = ndimage.binary_fill_holes(mask)
    return mask.astype(np.uint8)


def normalize_mri(
    mr: np.ndarray,
    mask: np.ndarray,
    method: str = "robust_zscore",
    p_low: float = 0.5,
    p_high: float = 99.5,
) -> np.ndarray:
    """Normalize MRI intensities; returns float32 roughly in a model-friendly range."""
    mr = mr.astype(np.float32, copy=False)
    fg = mask.astype(bool)
    if not fg.any():
        fg = np.ones_like(mr, dtype=bool)

    if method == "synct":
        # Match official: nonzero z-score then percentile to [-1, 1]
        vals = mr[mr != 0]
        if vals.size == 0:
            return np.zeros_like(mr, dtype=np.float32)
        mean = float(vals.mean())
        std = float(vals.std()) + 1e-8
        z = (mr - mean) / std
        lo = np.percentile(z[fg], 0.01)
        hi = np.percentile(z[fg], 99.9)
        z = np.clip(z, lo, hi)
        if hi > lo:
            z = 2.0 * (z - lo) / (hi - lo) - 1.0
        return z.astype(np.float32)

    if method == "minmax":
        lo = float(mr[fg].min())
        hi = float(mr[fg].max())
        out = (mr - lo) / (hi - lo + 1e-8)
        return (2.0 * out - 1.0).astype(np.float32)

    # robust z-score inside foreground + percentile clip, then map to [-1,1]
    vals = mr[fg]
    lo = np.percentile(vals, p_low)
    hi = np.percentile(vals, p_high)
    clipped = np.clip(mr, lo, hi)
    med = float(np.median(clipped[fg]))
    mad = float(np.median(np.abs(clipped[fg] - med))) + 1e-8
    z = (clipped - med) / (1.4826 * mad)
    # squash to approx [-1,1] via robust percentiles of z
    z_lo = np.percentile(z[fg], 0.5)
    z_hi = np.percentile(z[fg], 99.5)
    z = np.clip(z, z_lo, z_hi)
    if z_hi > z_lo:
        z = 2.0 * (z - z_lo) / (z_hi - z_lo) - 1.0
    return z.astype(np.float32)


def _resample_like(
    moving: NiftiVolume,
    target: NiftiVolume,
    order: int = 1,
) -> NiftiVolume:
    """Resample *moving* onto *target* grid using nibabel + scipy (affine-aware)."""
    import nibabel as nib
    from nibabel.processing import resample_from_to

    mov_img = nib.Nifti1Image(moving.data, moving.affine, header=moving.header)
    tgt_img = nib.Nifti1Image(target.data, target.affine, header=target.header)
    # order: 1 linear, 0 nearest
    resampled = resample_from_to(mov_img, tgt_img, order=order)
    return NiftiVolume(
        data=np.asanyarray(resampled.dataobj).astype(np.float32, copy=False),
        affine=np.array(resampled.affine),
        header=resampled.header.copy(),
        path=moving.path,
    )


def _save_qc_figure(
    mr: np.ndarray,
    ct: np.ndarray,
    out_path: Path,
    patient_id: str,
) -> None:
    """Save mid-slice axial/coronal/sagittal QC panels."""
    # arrays are (X,Y,Z)
    x, y, z = [s // 2 for s in mr.shape]
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    views = [
        ("Axial", mr[:, :, z], ct[:, :, z]),
        ("Coronal", mr[:, y, :], ct[:, y, :]),
        ("Sagittal", mr[x, :, :], ct[x, :, :]),
    ]
    for row, (name, m, c) in enumerate(views):
        axes[row, 0].imshow(np.rot90(m), cmap="gray")
        axes[row, 0].set_title(f"{name} MRI")
        axes[row, 1].imshow(np.rot90(c), cmap="gray")
        axes[row, 1].set_title(f"{name} CT")
        axes[row, 2].imshow(np.rot90(m), cmap="gray")
        axes[row, 2].imshow(np.rot90(c), cmap="hot", alpha=0.35)
        axes[row, 2].set_title("Overlay")
        # edge overlay via simple gradient magnitude on CT
        gy, gx = np.gradient(c.astype(np.float32))
        edge = np.sqrt(gx**2 + gy**2)
        axes[row, 3].imshow(np.rot90(m), cmap="gray")
        axes[row, 3].imshow(np.rot90(edge), cmap="magma", alpha=0.5)
        axes[row, 3].set_title("Edge overlay")
        for col in range(4):
            axes[row, col].axis("off")
    fig.suptitle(f"QC — {patient_id}")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def preprocess_patient(
    pair: PatientPair,
    cache_dir: Path,
    cfg: PreprocessConfig,
) -> Dict[str, Any]:
    """Preprocess one patient and write cached NIfTI + metadata."""
    out_dir = cache_dir / pair.patient_id
    out_dir.mkdir(parents=True, exist_ok=True)

    mr = load_nifti(pair.mr_path)
    ct = load_nifti(pair.ct_path)
    if cfg.orient_to_ras:
        mr = reorient_to_ras(mr)
        ct = reorient_to_ras(ct)

    if cfg.resample_ct_to_mr and (
        mr.shape != ct.shape or not np.allclose(mr.affine, ct.affine, atol=1e-2)
    ):
        ct = _resample_like(ct, mr, order=1)

    if mr.shape != ct.shape:
        raise ValueError(
            f"{pair.patient_id}: after resampling, MRI {mr.shape} != CT {ct.shape}"
        )

    fg = _foreground_mask(mr.data, cfg.foreground_percentile)
    mr_norm = normalize_mri(
        mr.data, fg, method=cfg.mr_norm, p_low=cfg.mr_p_low, p_high=cfg.mr_p_high
    )
    ct_hu = np.clip(ct.data, cfg.ct_hu_min, cfg.ct_hu_max).astype(np.float32)
    ct_norm = (
        2.0 * (ct_hu - cfg.ct_hu_min) / (cfg.ct_hu_max - cfg.ct_hu_min) - 1.0
    ).astype(np.float32)

    save_nifti(mr_norm, out_dir / "mr_norm.nii.gz", mr.affine, mr.header)
    save_nifti(ct_hu, out_dir / "ct_hu.nii.gz", mr.affine, mr.header)
    save_nifti(ct_norm, out_dir / "ct_norm.nii.gz", mr.affine, mr.header)
    save_nifti(fg.astype(np.float32), out_dir / "foreground.nii.gz", mr.affine, mr.header)

    # also save torch-friendly .pt
    import torch

    torch.save(
        {
            "mr": nifti_xyz_to_tensor_dhw(mr_norm).float(),
            "ct_hu": nifti_xyz_to_tensor_dhw(ct_hu).float(),
            "ct_norm": nifti_xyz_to_tensor_dhw(ct_norm).float(),
            "foreground": nifti_xyz_to_tensor_dhw(fg.astype(np.float32)).float(),
            "affine": mr.affine,
            "spacing": mr.spacing,
            "patient_id": pair.patient_id,
        },
        out_dir / "volume.pt",
    )

    _save_qc_figure(mr_norm, ct_hu, out_dir / "qc.png", pair.patient_id)

    meta = {
        "patient_id": pair.patient_id,
        "shape_xyz": list(mr.shape),
        "spacing": list(mr.spacing),
        "mr_norm": cfg.mr_norm,
        "ct_hu_min": cfg.ct_hu_min,
        "ct_hu_max": cfg.ct_hu_max,
        "source_mr": str(pair.mr_path),
        "source_ct": str(pair.ct_path),
    }
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def run_preprocessing(config: Dict[str, Any]) -> Dict[str, Any]:
    data_cfg = config.get("data", {})
    prep_cfg = config.get("preprocessing", {})
    cache_dir = Path(prep_cfg.get("cache_dir", "cache/preprocessed"))
    cache_dir.mkdir(parents=True, exist_ok=True)

    cfg = PreprocessConfig(
        orient_to_ras=bool(prep_cfg.get("orient_to_ras", True)),
        resample_ct_to_mr=bool(prep_cfg.get("resample_ct_to_mr", True)),
        mr_norm=str(prep_cfg.get("mr", {}).get("norm", "synct")),
        mr_p_low=float(prep_cfg.get("mr", {}).get("p_low", 0.5)),
        mr_p_high=float(prep_cfg.get("mr", {}).get("p_high", 99.5)),
        ct_hu_min=float(prep_cfg.get("ct", {}).get("hu_min", -1024.0)),
        ct_hu_max=float(prep_cfg.get("ct", {}).get("hu_max", 3071.0)),
        foreground_percentile=float(prep_cfg.get("mr", {}).get("foreground_percentile", 1.0)),
    )

    pairs = discover_patients(
        root=data_cfg.get("root", ""),
        mr_filename=data_cfg.get("mr_filename", "mr.nii.gz"),
        ct_filename=data_cfg.get("ct_filename", "ct.nii.gz"),
        manifest_csv=data_cfg.get("manifest_csv"),
    )
    metas = []
    for pair in pairs:
        qc = qc_patient(pair)
        if not qc.ok:
            raise RuntimeError(f"QC failed for {pair.patient_id}: {qc.issues}")
        metas.append(preprocess_patient(pair, cache_dir, cfg))

    summary = {"n_processed": len(metas), "cache_dir": str(cache_dir), "patients": metas}
    with (cache_dir / "preprocess_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
