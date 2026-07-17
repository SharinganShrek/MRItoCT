"""Paired statistical comparisons with Holm correction."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def holm_correction(pvalues: Sequence[float]) -> List[float]:
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = [1.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        raw = pvalues[idx]
        adj = min(1.0, (m - rank) * raw)
        adj = max(adj, prev)
        adjusted[idx] = adj
        prev = adj
    return adjusted


def bootstrap_ci(
    diffs: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    if diffs.size == 0:
        return float("nan"), float("nan")
    boots = []
    for _ in range(n_boot):
        sample = rng.choice(diffs, size=diffs.size, replace=True)
        boots.append(sample.mean())
    lo = float(np.percentile(boots, 100 * alpha / 2))
    hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    return lo, hi


def paired_compare(
    values_a: Sequence[float],
    values_b: Sequence[float],
    method_a: str,
    method_b: str,
    metric: str,
) -> Dict[str, float]:
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size < 2:
        return {
            "method_a": method_a,
            "method_b": method_b,
            "metric": metric,
            "n": float(a.size),
            "mean_diff": float("nan"),
            "wilcoxon_p": float("nan"),
            "ttest_p": float("nan"),
            "cohen_d": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    diff = a - b
    # Wilcoxon: a vs b (positive means A larger)
    try:
        w = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        wil_p = float(w.pvalue)
    except Exception:
        wil_p = float("nan")
    try:
        t = stats.ttest_rel(a, b)
        t_p = float(t.pvalue)
    except Exception:
        t_p = float("nan")
    sd = float(diff.std(ddof=1)) if diff.size > 1 else float("nan")
    cohen = float(diff.mean() / sd) if sd and np.isfinite(sd) and sd > 0 else float("nan")
    ci_lo, ci_hi = bootstrap_ci(diff)
    return {
        "method_a": method_a,
        "method_b": method_b,
        "metric": metric,
        "n": float(a.size),
        "mean_diff": float(diff.mean()),
        "wilcoxon_p": wil_p,
        "ttest_p": t_p,
        "cohen_d": cohen,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
    }


def compare_experiments(
    per_patient_csv_paths: Dict[str, str],
    metric: str = "mae_hu",
    pairs: Optional[List[Tuple[str, str]]] = None,
) -> pd.DataFrame:
    """Compare methods on shared patient IDs.

    Args:
        per_patient_csv_paths: mapping method_name -> path to per_patient_metrics.csv
        pairs: list of (method_a, method_b); defaults to common research contrasts
    """
    frames = {}
    for name, path in per_patient_csv_paths.items():
        df = pd.read_csv(path)
        if "patient_id" not in df.columns or metric not in df.columns:
            raise ValueError(f"{path} must contain patient_id and {metric}")
        frames[name] = df.set_index("patient_id")[metric]

    methods = list(frames.keys())
    if pairs is None:
        pairs = []
        preferred = [
            ("zero_shot", "scratch"),
            ("zero_shot", "standard_finetune"),
            ("standard_finetune", "bone_frequency_finetune"),
            ("scratch", "bone_frequency_finetune"),
        ]
        for a, b in preferred:
            if a in frames and b in frames:
                pairs.append((a, b))
        if not pairs and len(methods) >= 2:
            pairs = [(methods[0], methods[1])]

    rows = []
    for a, b in pairs:
        common = frames[a].index.intersection(frames[b].index)
        row = paired_compare(
            frames[a].loc[common].tolist(),
            frames[b].loc[common].tolist(),
            a,
            b,
            metric,
        )
        rows.append(row)

    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out["wilcoxon_p_holm"] = holm_correction(out["wilcoxon_p"].fillna(1.0).tolist())
    return out
