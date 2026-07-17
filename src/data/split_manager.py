"""Patient-level nested train/val/test splits."""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from src.data.quality_control import discover_patients


def _write_list(path: Path, ids: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for pid in ids:
            f.write(f"{pid}\n")


def read_split_file(path: Union[str, Path]) -> List[str]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return ids


def create_nested_splits(
    config: Dict[str, Any],
    seed: int = 42,
    train_sizes: Optional[Sequence[int]] = None,
    n_val: Optional[int] = None,
    n_test: Optional[int] = None,
    output_dir: Union[str, Path] = "splits",
) -> Dict[str, Any]:
    """Create nested train subsets and fixed val/test patient lists.

    Nested property: train_5 ⊂ train_10 ⊂ train_20 ⊂ train_40.
    Patient IDs never appear in more than one of {train_pool, val, test}.
    """
    data_cfg = config.get("data", {})
    split_cfg = config.get("splits", {})
    train_sizes = list(train_sizes or split_cfg.get("train_sizes", [5, 10, 20, 40]))
    n_val = int(n_val if n_val is not None else split_cfg.get("n_val", 5))
    n_test = int(n_test if n_test is not None else split_cfg.get("n_test", 10))
    output_dir = Path(output_dir)

    pairs = discover_patients(
        root=data_cfg.get("root", ""),
        mr_filename=data_cfg.get("mr_filename", "mr.nii.gz"),
        ct_filename=data_cfg.get("ct_filename", "ct.nii.gz"),
        manifest_csv=data_cfg.get("manifest_csv"),
    )
    patient_ids = [p.patient_id for p in pairs]
    if len(set(patient_ids)) != len(patient_ids):
        raise ValueError("Duplicate patient IDs discovered")

    max_train = max(train_sizes)
    needed = max_train + n_val + n_test
    if len(patient_ids) < needed:
        raise ValueError(
            f"Need at least {needed} patients for max_train={max_train}, "
            f"n_val={n_val}, n_test={n_test}; found {len(patient_ids)}"
        )

    rng = random.Random(seed)
    shuffled = patient_ids[:]
    rng.shuffle(shuffled)

    test_ids = sorted(shuffled[:n_test])
    val_ids = sorted(shuffled[n_test : n_test + n_val])
    train_pool = shuffled[n_test + n_val :]
    # nested: take first max_train from remaining (already shuffled)
    train_max = train_pool[:max_train]

    train_splits: Dict[str, List[str]] = {}
    for n in sorted(train_sizes):
        subset = sorted(train_max[:n])
        train_splits[f"train_{n}"] = subset
        _write_list(output_dir / f"train_{n}.txt", subset)

    _write_list(output_dir / "val.txt", val_ids)
    _write_list(output_dir / "test.txt", test_ids)

    # nested verification
    ordered = sorted(train_sizes)
    for i in range(len(ordered) - 1):
        a = set(train_splits[f"train_{ordered[i]}"])
        b = set(train_splits[f"train_{ordered[i + 1]}"])
        if not a.issubset(b):
            raise RuntimeError(f"Nested split invariant failed: train_{ordered[i]} not subset of train_{ordered[i+1]}")

    # leakage checks
    all_sets = [set(train_max), set(val_ids), set(test_ids)]
    if set.intersection(*all_sets) or set(train_max) & set(val_ids) or set(train_max) & set(test_ids) or set(val_ids) & set(test_ids):
        raise RuntimeError("Patient leakage detected across train/val/test")

    fingerprint_src = "".join(sorted(patient_ids)).encode("utf-8")
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "train_sizes": train_sizes,
        "n_val": n_val,
        "n_test": n_test,
        "patient_ids_all": sorted(patient_ids),
        "train_pool": sorted(train_max),
        "val": val_ids,
        "test": test_ids,
        "train_splits": train_splits,
        "dataset_fingerprint": hashlib.sha256(fingerprint_src).hexdigest(),
        "nested": True,
    }
    with (output_dir / "splits_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def assert_no_leakage(split_dir: Union[str, Path] = "splits") -> None:
    split_dir = Path(split_dir)
    train_files = sorted(split_dir.glob("train_*.txt"))
    val = set(read_split_file(split_dir / "val.txt"))
    test = set(read_split_file(split_dir / "test.txt"))
    if val & test:
        raise RuntimeError(f"val/test leakage: {val & test}")
    for tf in train_files:
        tr = set(read_split_file(tf))
        if tr & val or tr & test:
            raise RuntimeError(f"Leakage in {tf.name}: train∩val={tr & val}, train∩test={tr & test}")
