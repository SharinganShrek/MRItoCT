"""Dataset discovery and paired MRI–CT quality control."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from src.utils.nifti import NiftiVolume, load_nifti, reorient_to_ras


@dataclass
class PatientPair:
    patient_id: str
    mr_path: Path
    ct_path: Path


@dataclass
class QCIssue:
    level: str  # error | warning | info
    code: str
    message: str


@dataclass
class PatientQCResult:
    patient_id: str
    mr_path: str
    ct_path: str
    ok: bool
    issues: List[QCIssue] = field(default_factory=list)
    mr_shape: Optional[Tuple[int, int, int]] = None
    ct_shape: Optional[Tuple[int, int, int]] = None
    mr_spacing: Optional[Tuple[float, float, float]] = None
    ct_spacing: Optional[Tuple[float, float, float]] = None
    ct_hu_min: Optional[float] = None
    ct_hu_max: Optional[float] = None
    ct_hu_mean: Optional[float] = None
    file_hash: Optional[str] = None


def discover_patients(
    root: Union[str, Path],
    mr_filename: str = "mr.nii.gz",
    ct_filename: str = "ct.nii.gz",
    manifest_csv: Optional[Union[str, Path]] = None,
) -> List[PatientPair]:
    """Discover patient pairs from folder layout or CSV manifest."""
    if manifest_csv is not None:
        return _from_manifest(manifest_csv)
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    pairs: List[PatientPair] = []
    for patient_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        mr = patient_dir / mr_filename
        ct = patient_dir / ct_filename
        if mr.is_file() and ct.is_file():
            pairs.append(PatientPair(patient_id=patient_dir.name, mr_path=mr, ct_path=ct))
    if not pairs:
        raise FileNotFoundError(
            f"No patient pairs found under {root} with "
            f"filenames '{mr_filename}' / '{ct_filename}'. "
            "Or provide data.manifest_csv."
        )
    return pairs


def _from_manifest(csv_path: Union[str, Path]) -> List[PatientPair]:
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Manifest CSV not found: {csv_path}")
    pairs: List[PatientPair] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"patient_id", "mr_path", "ct_path"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"Manifest must have columns {sorted(required)}")
        for row in reader:
            pairs.append(
                PatientPair(
                    patient_id=row["patient_id"].strip(),
                    mr_path=Path(row["mr_path"].strip()),
                    ct_path=Path(row["ct_path"].strip()),
                )
            )
    return pairs


def _file_fingerprint(paths: Sequence[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda x: str(x)):
        h.update(str(p).encode("utf-8"))
        h.update(str(p.stat().st_size).encode("utf-8"))
        h.update(str(int(p.stat().st_mtime)).encode("utf-8"))
    return h.hexdigest()


def _affine_close(a: np.ndarray, b: np.ndarray, atol: float = 1e-2) -> bool:
    return bool(np.allclose(a, b, atol=atol, rtol=1e-3))


def _spacing_close(a: Tuple[float, float, float], b: Tuple[float, float, float], atol: float = 0.05) -> bool:
    return all(abs(x - y) <= atol for x, y in zip(a, b))


def qc_patient(
    pair: PatientPair,
    check_reorient: bool = True,
    max_affine_diff: float = 1e-2,
    max_spacing_diff: float = 0.05,
    ct_hu_expected: Tuple[float, float] = (-1200.0, 3500.0),
) -> PatientQCResult:
    """Run QC checks for a single paired case. Does not assume registration."""
    issues: List[QCIssue] = []
    result = PatientQCResult(
        patient_id=pair.patient_id,
        mr_path=str(pair.mr_path),
        ct_path=str(pair.ct_path),
        ok=True,
    )

    if not pair.mr_path.is_file():
        issues.append(QCIssue("error", "missing_mr", f"MRI missing: {pair.mr_path}"))
        result.ok = False
        result.issues = issues
        return result
    if not pair.ct_path.is_file():
        issues.append(QCIssue("error", "missing_ct", f"CT missing: {pair.ct_path}"))
        result.ok = False
        result.issues = issues
        return result

    try:
        mr = load_nifti(pair.mr_path)
        ct = load_nifti(pair.ct_path)
    except Exception as exc:
        issues.append(QCIssue("error", "load_failed", str(exc)))
        result.ok = False
        result.issues = issues
        return result

    if check_reorient:
        mr = reorient_to_ras(mr)
        ct = reorient_to_ras(ct)

    result.mr_shape = mr.shape
    result.ct_shape = ct.shape
    result.mr_spacing = mr.spacing
    result.ct_spacing = ct.spacing
    result.file_hash = _file_fingerprint([pair.mr_path, pair.ct_path])

    if not np.isfinite(mr.data).all():
        issues.append(QCIssue("error", "mr_nan_inf", "MRI contains NaN/Inf"))
        result.ok = False
    if not np.isfinite(ct.data).all():
        issues.append(QCIssue("error", "ct_nan_inf", "CT contains NaN/Inf"))
        result.ok = False

    if mr.shape != ct.shape:
        issues.append(
            QCIssue(
                "warning",
                "shape_mismatch",
                f"MRI shape {mr.shape} != CT shape {ct.shape}; resampling may be required",
            )
        )

    if not _spacing_close(mr.spacing, ct.spacing, atol=max_spacing_diff):
        issues.append(
            QCIssue(
                "warning",
                "spacing_mismatch",
                f"MRI spacing {mr.spacing} vs CT spacing {ct.spacing}",
            )
        )

    if not _affine_close(mr.affine, ct.affine, atol=max_affine_diff):
        issues.append(
            QCIssue(
                "warning",
                "affine_mismatch",
                "MRI/CT affines differ beyond tolerance — volumes may not be registered",
            )
        )

    result.ct_hu_min = float(np.min(ct.data))
    result.ct_hu_max = float(np.max(ct.data))
    result.ct_hu_mean = float(np.mean(ct.data))
    if result.ct_hu_min < ct_hu_expected[0] or result.ct_hu_max > ct_hu_expected[1]:
        issues.append(
            QCIssue(
                "warning",
                "ct_hu_range",
                f"CT HU range [{result.ct_hu_min:.1f}, {result.ct_hu_max:.1f}] "
                f"outside expected [{ct_hu_expected[0]}, {ct_hu_expected[1]}]",
            )
        )

    # crude registration proxy: high-intensity CT bone vs MRI foreground overlap
    mr_fg = mr.data > np.percentile(mr.data, 10)
    ct_bone = ct.data > 300
    if mr_fg.shape == ct_bone.shape and mr_fg.any() and ct_bone.any():
        overlap = float((mr_fg & ct_bone).sum()) / float(ct_bone.sum() + 1e-6)
        if overlap < 0.05:
            issues.append(
                QCIssue(
                    "warning",
                    "possible_misregistration",
                    f"Bone voxels poorly overlap MRI foreground (overlap={overlap:.3f})",
                )
            )

    result.issues = issues
    if any(i.level == "error" for i in issues):
        result.ok = False
    return result


def validate_dataset(
    config: Dict[str, Any],
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Validate all patients and write a QC report."""
    data_cfg = config.get("data", {})
    pairs = discover_patients(
        root=data_cfg.get("root", ""),
        mr_filename=data_cfg.get("mr_filename", "mr.nii.gz"),
        ct_filename=data_cfg.get("ct_filename", "ct.nii.gz"),
        manifest_csv=data_cfg.get("manifest_csv"),
    )
    results = [qc_patient(p) for p in pairs]
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_patients": len(results),
        "n_ok": sum(1 for r in results if r.ok),
        "n_with_warnings": sum(1 for r in results if any(i.level == "warning" for i in r.issues)),
        "n_errors": sum(1 for r in results if not r.ok),
        "dataset_fingerprint": _file_fingerprint([p.mr_path for p in pairs] + [p.ct_path for p in pairs]),
        "patients": [
            {
                **{k: v for k, v in asdict(r).items() if k != "issues"},
                "issues": [asdict(i) for i in r.issues],
            }
            for r in results
        ],
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "qc_report.json").open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report
