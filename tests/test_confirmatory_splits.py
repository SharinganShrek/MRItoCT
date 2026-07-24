"""Tests for confirmatory stratified splits."""

from __future__ import annotations

import json

from src.data.split_manager import assert_no_leakage, create_confirmatory_splits, read_split_file


class _FakePair:
    def __init__(self, pid):
        self.patient_id = pid


def test_confirmatory_splits_stratified(tmp_path, monkeypatch):
    # 60 per prefix → 180
    ids = [f"1BA{i:03d}" for i in range(60)] + [f"1BB{i:03d}" for i in range(60)] + [f"1BC{i:03d}" for i in range(60)]
    pairs = [_FakePair(i) for i in ids]

    def fake_discover(**kwargs):
        return pairs

    monkeypatch.setattr("src.data.split_manager.discover_patients", fake_discover)

    # Legacy exploratory: spread previously-seen across prefixes (realistic)
    legacy = {
        "train_pool": [f"1BA{i:03d}" for i in range(14)]
        + [f"1BB{i:03d}" for i in range(13)]
        + [f"1BC{i:03d}" for i in range(13)],
        "val": ["1BA050", "1BA051", "1BB050", "1BC050", "1BC051"],
        "test": [f"1BA{i:03d}" for i in range(52, 56)]
        + [f"1BB{i:03d}" for i in range(52, 55)]
        + [f"1BC{i:03d}" for i in range(52, 55)],
    }
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    (split_dir / "test.txt").write_text("\n".join(legacy["test"]) + "\n", encoding="utf-8")

    config = {"data": {"root": str(tmp_path)}}
    meta = create_confirmatory_splits(
        config,
        legacy_metadata_path=legacy_path,
        seed=42,
        n_final_test=30,
        n_val=20,
        train_sizes=[40, 80],
        output_dir=split_dir,
        archive_legacy_dir=split_dir / "legacy_exploratory",
    )
    assert_no_leakage(split_dir)
    final = set(meta["final_locked_test"])
    seen = set(meta["previously_seen"])
    assert len(final) == 30
    assert final.isdisjoint(seen)
    assert meta["stratification"]["final_test"]["1BA"] == 10
    assert meta["stratification"]["final_test"]["1BB"] == 10
    assert meta["stratification"]["final_test"]["1BC"] == 10
    t40 = set(read_split_file(split_dir / "development_train_40.txt"))
    t80 = set(read_split_file(split_dir / "development_train_80.txt"))
    assert t40.issubset(t80)
