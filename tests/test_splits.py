from __future__ import annotations

from src.data.split_manager import create_nested_splits, assert_no_leakage, read_split_file


class _FakePair:
    def __init__(self, pid):
        self.patient_id = pid


def test_nested_splits_no_leakage(tmp_path, monkeypatch):
    ids = [f"patient_{i:03d}" for i in range(60)]
    pairs = [_FakePair(i) for i in ids]

    def fake_discover(**kwargs):
        return pairs

    monkeypatch.setattr("src.data.split_manager.discover_patients", fake_discover)
    config = {"data": {"root": str(tmp_path)}, "splits": {"train_sizes": [5, 10, 20, 40], "n_val": 5, "n_test": 10}}
    out = tmp_path / "splits"
    meta = create_nested_splits(config, seed=42, output_dir=out)
    assert_no_leakage(out)
    t5 = set(read_split_file(out / "train_5.txt"))
    t10 = set(read_split_file(out / "train_10.txt"))
    t20 = set(read_split_file(out / "train_20.txt"))
    t40 = set(read_split_file(out / "train_40.txt"))
    assert t5.issubset(t10) and t10.issubset(t20) and t20.issubset(t40)
    val = set(meta["val"])
    test = set(meta["test"])
    assert not (t40 & val) and not (t40 & test) and not (val & test)
