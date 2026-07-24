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
    # Confirmatory layout: ignore legacy exploratory train_*.txt at root
    if (split_dir / "final_locked_test.txt").is_file():
        val = set(read_split_file(split_dir / "development_val.txt"))
        test = set(read_split_file(split_dir / "final_locked_test.txt"))
        if val & test:
            raise RuntimeError(f"val/test leakage: {val & test}")
        for name in (
            "development_train_40.txt",
            "development_train_80.txt",
            "development_train_full.txt",
        ):
            path = split_dir / name
            if not path.is_file():
                continue
            tr = set(read_split_file(path))
            if tr & val or tr & test:
                raise RuntimeError(f"Leakage in {name}: train∩val={tr & val}, train∩test={tr & test}")
        prev = split_dir / "previously_seen_patients.txt"
        if prev.is_file():
            seen = set(read_split_file(prev))
            if seen & test:
                raise RuntimeError(f"previously_seen intersects final test: {seen & test}")
        return

    train_files = sorted(split_dir.glob("train_*.txt"))
    val_path = split_dir / "val.txt"
    test_path = split_dir / "test.txt"
    val = set(read_split_file(val_path)) if val_path.is_file() else set()
    test = set(read_split_file(test_path)) if test_path.is_file() else set()
    if val & test:
        raise RuntimeError(f"val/test leakage: {val & test}")
    for tf in train_files:
        tr = set(read_split_file(tf))
        if tr & val or tr & test:
            raise RuntimeError(f"Leakage in {tf.name}: train∩val={tr & val}, train∩test={tr & test}")


def _patient_prefix(pid: str) -> str:
    return pid[:3] if len(pid) >= 3 else pid


def _stratified_sample(
    ids: Sequence[str],
    n: int,
    rng: random.Random,
    prefixes: Optional[Sequence[str]] = None,
) -> List[str]:
    """Sample ``n`` IDs with roughly equal counts per prefix (e.g. 1BA/1BB/1BC)."""
    by_pref: Dict[str, List[str]] = {}
    for pid in ids:
        by_pref.setdefault(_patient_prefix(pid), []).append(pid)
    for k in by_pref:
        rng.shuffle(by_pref[k])
    prefs = list(prefixes) if prefixes is not None else sorted(by_pref.keys())
    if not prefs:
        raise ValueError("No prefixes available for stratified sample")
    base = n // len(prefs)
    rem = n % len(prefs)
    chosen: List[str] = []
    for i, pref in enumerate(prefs):
        take = base + (1 if i < rem else 0)
        pool = by_pref.get(pref, [])
        if len(pool) < take:
            raise ValueError(
                f"Need {take} patients with prefix {pref}, found {len(pool)} in pool of size {len(ids)}"
            )
        chosen.extend(pool[:take])
    rng.shuffle(chosen)
    return chosen


def create_confirmatory_splits(
    config: Dict[str, Any],
    legacy_metadata_path: Union[str, Path] = "splits/splits_metadata.json",
    seed: int = 42,
    n_final_test: int = 30,
    n_val: int = 20,
    train_sizes: Optional[Sequence[int]] = None,
    output_dir: Union[str, Path] = "splits",
    archive_legacy_dir: Union[str, Path] = "splits/legacy_exploratory",
) -> Dict[str, Any]:
    """Create locked final test from untouched patients + development train/val.

    Previously seen patients (legacy train/val/test) stay in the development pool.
    Final test is drawn only from never-before-used patients, stratified by prefix.
    """
    train_sizes = list(train_sizes or [40, 80])
    output_dir = Path(output_dir)
    archive_legacy_dir = Path(archive_legacy_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = config.get("data", {})
    pairs = discover_patients(
        root=data_cfg.get("root", ""),
        mr_filename=data_cfg.get("mr_filename", "mr.nii.gz"),
        ct_filename=data_cfg.get("ct_filename", "ct.nii.gz"),
        manifest_csv=data_cfg.get("manifest_csv"),
    )
    patient_ids = sorted({p.patient_id for p in pairs})

    legacy_path = Path(legacy_metadata_path)
    if not legacy_path.is_file():
        raise FileNotFoundError(f"Legacy splits metadata required: {legacy_path}")
    legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
    previously_seen = sorted(
        set(legacy.get("train_pool", []))
        | set(legacy.get("val", []))
        | set(legacy.get("test", []))
    )
    previously_seen_set = set(previously_seen)
    untouched = sorted(set(patient_ids) - previously_seen_set)
    if len(untouched) < n_final_test:
        raise ValueError(
            f"Need {n_final_test} untouched patients for locked test; found {len(untouched)}"
        )

    # Archive legacy exploratory split files, then remove them from the active root
    archive_legacy_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train_5.txt", "train_10.txt", "train_20.txt", "train_40.txt", "val.txt", "test.txt", "splits_metadata.json"):
        src = output_dir / name
        if not src.is_file():
            continue
        dst = archive_legacy_dir / name
        if not dst.is_file():
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        if name != "splits_metadata.json":
            src.unlink()
    if not (archive_legacy_dir / "splits_metadata.json").is_file():
        (archive_legacy_dir / "splits_metadata.json").write_text(
            json.dumps(legacy, indent=2), encoding="utf-8"
        )

    rng = random.Random(seed)
    prefixes = sorted({_patient_prefix(p) for p in untouched})
    final_test = sorted(_stratified_sample(untouched, n_final_test, rng, prefixes=prefixes))
    remaining = sorted(set(patient_ids) - set(final_test))
    # Development pool = everything except locked final test
    if len(remaining) < n_val + max(train_sizes + [0]):
        raise ValueError(
            f"Not enough development patients: {len(remaining)} for val={n_val} + train"
        )

    # Stratify val from development pool
    val_ids = sorted(_stratified_sample(remaining, n_val, rng, prefixes=prefixes))
    train_pool = sorted(set(remaining) - set(val_ids))
    rng.shuffle(train_pool)
    # Nested train subsets from shuffled pool (preserve nesting by taking prefixes of a fixed order)
    nested_order = train_pool[:]  # already shuffled
    max_train = max(train_sizes) if train_sizes else len(nested_order)
    if len(nested_order) < max_train:
        max_train = len(nested_order)
        train_sizes = [n for n in train_sizes if n <= max_train]

    train_splits: Dict[str, List[str]] = {}
    for n in sorted(set(train_sizes)):
        subset = sorted(nested_order[:n])
        train_splits[f"development_train_{n}"] = subset
        _write_list(output_dir / f"development_train_{n}.txt", subset)
    full_train = sorted(nested_order)
    train_splits["development_train_full"] = full_train
    _write_list(output_dir / "development_train_full.txt", full_train)
    _write_list(output_dir / "development_val.txt", val_ids)
    _write_list(output_dir / "final_locked_test.txt", final_test)
    _write_list(output_dir / "previously_seen_patients.txt", previously_seen)

    # Nested checks
    ordered = sorted(train_sizes)
    for i in range(len(ordered) - 1):
        a = set(train_splits[f"development_train_{ordered[i]}"])
        b = set(train_splits[f"development_train_{ordered[i + 1]}"])
        if not a.issubset(b):
            raise RuntimeError("Nested development train invariant failed")
    if not set(train_splits[f"development_train_{ordered[-1]}"]).issubset(set(full_train)):
        raise RuntimeError("Max nested train not subset of full train")

    if set(final_test) & previously_seen_set:
        raise RuntimeError("Locked final test intersects previously seen patients")
    if set(final_test) & set(val_ids) or set(final_test) & set(full_train):
        raise RuntimeError("Locked final test leaks into development")
    if set(val_ids) & set(full_train):
        raise RuntimeError("Val/train leakage")

    # Stratification counts
    def _counts(ids: Sequence[str]) -> Dict[str, int]:
        c: Dict[str, int] = {}
        for pid in ids:
            c[_patient_prefix(pid)] = c.get(_patient_prefix(pid), 0) + 1
        return c

    fingerprint_src = "".join(sorted(patient_ids)).encode("utf-8")
    file_hashes = {}
    for fname in (
        "development_train_40.txt",
        "development_train_80.txt",
        "development_train_full.txt",
        "development_val.txt",
        "final_locked_test.txt",
        "previously_seen_patients.txt",
    ):
        path = output_dir / fname
        if path.is_file():
            file_hashes[fname] = hashlib.sha256(path.read_bytes()).hexdigest()

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "kind": "confirmatory",
        "n_final_test": n_final_test,
        "n_val": n_val,
        "train_sizes": train_sizes,
        "patient_ids_all": patient_ids,
        "previously_seen": previously_seen,
        "untouched_before_lock": untouched,
        "final_locked_test": final_test,
        "development_val": val_ids,
        "development_train_full": full_train,
        "train_splits": train_splits,
        "stratification": {
            "final_test": _counts(final_test),
            "val": _counts(val_ids),
            "train_full": _counts(full_train),
        },
        "file_hashes": file_hashes,
        "dataset_fingerprint": hashlib.sha256(fingerprint_src).hexdigest(),
        "legacy_exploratory_archived": str(archive_legacy_dir).replace("\\", "/"),
        "notes": [
            "Previous exploratory test is development-contaminated and must not be used as confirmatory.",
            "final_locked_test must remain untouched until architecture and HPs are frozen.",
        ],
    }
    with (output_dir / "split_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    # Keep a copy name requested by the plan
    with (output_dir / "splits_metadata_confirmatory.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    assert_no_leakage(output_dir)
    return meta
