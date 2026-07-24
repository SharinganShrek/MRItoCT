"""Export presentation/paper figures and tables from existing results.

Outputs under presentation_pack/:
  figures/*.png  (300 dpi, paper-ready)
  tables/*.csv
  CONTENT_PLAN.md
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation_pack"
FIG = OUT / "figures"
TAB = OUT / "tables"

# Publication style: colorblind-friendly, clean, no decorative fluff
COLORS = {
    "zero_shot": "#7a7a7a",
    "scratch": "#1f77b4",
    "standard_finetune": "#2ca02c",
    "bone_frequency_finetune": "#d62728",
    "baseline": "#4c72b0",
    "joint": "#c44e52",
    "oracle": "#55a868",
    "seed42": "#4c72b0",
    "seed2026": "#dd8452",
    "seed1337": "#55a868",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def savefig(fig: plt.Figure, name: str) -> Path:
    path = FIG / name
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")
    return path


def write_csv(name: str, rows: list[dict], fieldnames: list[str] | None = None) -> Path:
    path = TAB / name
    if not rows:
        raise ValueError(f"no rows for {name}")
    fields = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)}")
    return path


def load_json(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def load_patient_metrics(exp_dir: Path, patient: str) -> dict:
    return json.loads((exp_dir / patient / "metrics.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Phase A: fine-tuning matrix
# ---------------------------------------------------------------------------
def fig_phase_a_scaling() -> None:
    df = pd.read_csv(ROOT / "results" / "_matrix_overview.csv")
    df = df[df["method"] != "zero_shot"].copy()
    methods = ["scratch", "standard_finetune", "bone_frequency_finetune"]
    labels = {
        "scratch": "Scratch",
        "standard_finetune": "Standard FT",
        "bone_frequency_finetune": "Bone-frequency FT",
    }
    metrics = [
        ("mae_hu_mean", "Global MAE (HU)", "fig01_phaseA_global_mae_vs_n.png"),
        ("bone_mae_hu_mean", "Bone MAE (HU)", "fig02_phaseA_bone_mae_vs_n.png"),
        ("ssim_mean", "SSIM", "fig03_phaseA_ssim_vs_n.png"),
        ("bone_dice_mean", "Bone Dice", "fig04_phaseA_bone_dice_vs_n.png"),
    ]
    for col, ylabel, fname in metrics:
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        for m in methods:
            sub = df[df["method"] == m].sort_values("n")
            ax.errorbar(
                sub["n"],
                sub[col],
                yerr=sub[col.replace("_mean", "_std")] if col.replace("_mean", "_std") in sub else None,
                marker="o",
                label=labels[m],
                color=COLORS[m],
                capsize=3,
                linewidth=1.6,
            )
        # zero-shot reference
        zs = pd.read_csv(ROOT / "results" / "_matrix_overview.csv")
        zs = zs[zs["experiment"] == "zero_shot"].iloc[0]
        if col in ("mae_hu_mean", "bone_mae_hu_mean"):
            ax.axhline(zs[col], color=COLORS["zero_shot"], linestyle="--", linewidth=1.2, label="Zero-shot")
        ax.set_xlabel("Training patients (n)")
        ax.set_ylabel(ylabel)
        ax.set_xticks([5, 10, 20, 40])
        ax.set_title(f"Phase A — {ylabel} vs training size")
        ax.legend(frameon=False)
        savefig(fig, fname)

    # Combined 2x2 for slides
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.2))
    for ax, (col, ylabel, _) in zip(axes.ravel(), metrics):
        for m in methods:
            sub = df[df["method"] == m].sort_values("n")
            ax.plot(sub["n"], sub[col], marker="o", label=labels[m], color=COLORS[m], linewidth=1.6)
        ax.set_xlabel("n train")
        ax.set_ylabel(ylabel)
        ax.set_xticks([5, 10, 20, 40])
        ax.set_title(ylabel)
    handles, labs = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Phase A fine-tuning matrix (mean over eval set)", y=1.06)
    fig.tight_layout()
    savefig(fig, "fig05_phaseA_matrix_2x2.png")

    # Table
    rows = []
    full = pd.read_csv(ROOT / "results" / "_matrix_overview.csv")
    for _, r in full.iterrows():
        rows.append(
            {
                "experiment": r["experiment"],
                "method": r["method"],
                "n_train": int(r["n"]) if pd.notna(r["n"]) and r["n"] != 0 else 0,
                "mae_hu_mean": round(float(r["mae_hu_mean"]), 2),
                "mae_hu_std": round(float(r["mae_hu_std"]), 2),
                "bone_mae_hu_mean": round(float(r["bone_mae_hu_mean"]), 2),
                "ssim_mean": round(float(r["ssim_mean"]), 4),
                "psnr_mean": round(float(r["psnr_mean"]), 2),
                "bone_dice_mean": round(float(r["bone_dice_mean"]), 4),
                "soft_mae_hu_mean": round(float(r["soft_mae_hu_mean"]), 2),
            }
        )
    write_csv("table01_phaseA_matrix_overview.csv", rows)


def fig_hallucination() -> None:
    audit = load_json("results/bone_model_hallucination_audit.json")
    # Compare standard_finetune_20 vs bone_frequency_finetune_40 if present
    # Fall back to overview + bone_freq audit
    bf = audit["outputs/bone_frequency_finetune_40"]["summary"]
    # Use matrix for SF20 dice/precision/recall
    ov = pd.read_csv(ROOT / "results" / "_matrix_overview.csv")
    sf = ov[ov["experiment"] == "standard_finetune_20"].iloc[0]
    # Need precision/recall from summary metrics
    sf_sum = pd.read_csv(ROOT / "results" / "standard_finetune_20_summary_metrics.csv")
    # file may be long-form or wide — inspect
    sf_row = {c: sf_sum.iloc[0][c] for c in sf_sum.columns}

    labels = ["Bone Dice", "Precision", "Recall", "Vol. ratio"]
    # volume ratio for SF approximate from per-patient if available else skip
    bf_vals = [
        bf["bone_dice_mean"],
        bf["bone_precision_mean"],
        bf["bone_recall_mean"],
        bf["bone_volume_ratio_mean"],
    ]
    # SF from summary if columns exist
    prec = float(sf_row.get("bone_precision_mean", sf_row.get("bone_precision", np.nan)))
    rec = float(sf_row.get("bone_recall_mean", sf_row.get("bone_recall", np.nan)))
    # try alternate naming from summary file structure
    if np.isnan(prec) or "bone_precision" not in str(sf_sum.columns):
        # read per-patient mean
        pp = pd.read_csv(ROOT / "results" / "standard_finetune_20_per_patient_metrics.csv")
        prec = float(pp["bone_precision"].mean()) if "bone_precision" in pp else float("nan")
        rec = float(pp["bone_recall"].mean()) if "bone_recall" in pp else float("nan")
        vol = float(pp["bone_volume_ratio"].mean()) if "bone_volume_ratio" in pp else float("nan")
        dice = float(pp["bone_dice"].mean()) if "bone_dice" in pp else float(sf["bone_dice_mean"])
    else:
        dice = float(sf["bone_dice_mean"])
        vol = float(sf_row.get("bone_volume_ratio_mean", np.nan))
        if np.isnan(vol):
            pp = pd.read_csv(ROOT / "results" / "standard_finetune_20_per_patient_metrics.csv")
            vol = float(pp["bone_volume_ratio"].mean()) if "bone_volume_ratio" in pp else np.nan

    sf_vals = [dice, prec, rec, vol]

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
    x = np.arange(len(labels))
    w = 0.35
    axes[0].bar(x - w / 2, sf_vals, w, label="Standard FT-20", color=COLORS["standard_finetune"])
    axes[0].bar(x + w / 2, bf_vals, w, label="Bone-freq FT-40", color=COLORS["bone_frequency_finetune"])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15)
    axes[0].set_ylabel("Score / ratio")
    axes[0].set_title("Bone overlap vs hallucination")
    axes[0].legend(frameon=False)
    axes[0].axhline(1.0, color="#999", linestyle=":", linewidth=1)

    # FP volume comparison (log scale)
    bf_fp = bf["bone_fp_volume_mean"]
    pp = pd.read_csv(ROOT / "results" / "standard_finetune_20_per_patient_metrics.csv")
    sf_fp = float(pp["bone_fp_volume"].mean()) if "bone_fp_volume" in pp else np.nan
    axes[1].bar(
        ["Standard FT-20", "Bone-freq FT-40"],
        [sf_fp, bf_fp],
        color=[COLORS["standard_finetune"], COLORS["bone_frequency_finetune"]],
    )
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Mean bone FP volume (voxels, log)")
    axes[1].set_title("False-positive bone volume")
    fig.suptitle("Why bone-frequency FT fails clinically (exploratory audit)", y=1.02)
    fig.tight_layout()
    savefig(fig, "fig06_bone_frequency_hallucination.png")

    write_csv(
        "table02_hallucination_audit.csv",
        [
            {
                "method": "standard_finetune_20",
                "bone_dice": round(dice, 4),
                "bone_precision": round(prec, 4),
                "bone_recall": round(rec, 4),
                "bone_volume_ratio": round(vol, 3) if vol == vol else None,
                "bone_fp_volume_mean": round(sf_fp, 1) if sf_fp == sf_fp else None,
            },
            {
                "method": "bone_frequency_finetune_40",
                "bone_dice": round(bf["bone_dice_mean"], 4),
                "bone_precision": round(bf["bone_precision_mean"], 4),
                "bone_recall": round(bf["bone_recall_mean"], 4),
                "bone_volume_ratio": round(bf["bone_volume_ratio_mean"], 3),
                "bone_fp_volume_mean": round(bf["bone_fp_volume_mean"], 1),
            },
        ],
    )


def fig_four_method_case() -> None:
    rows = load_json("outputs/four_method_compare_1BA222/metrics_summary.json")
    order = ["zero_shot", "scratch_20", "standard_finetune_20", "bone_frequency_finetune_40"]
    pretty = {
        "zero_shot": "Zero-shot",
        "scratch_20": "Scratch-20",
        "standard_finetune_20": "Std FT-20",
        "bone_frequency_finetune_40": "Bone-freq-40",
    }
    by = {r["method"]: r for r in rows}
    metrics = [
        ("mae_hu", "Global MAE (HU)"),
        ("bone_mae_hu", "Bone MAE (HU)"),
        ("ssim", "SSIM"),
        ("bone_dice", "Bone Dice"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.8))
    for ax, (key, title) in zip(axes.ravel(), metrics):
        vals = [by[m][key] for m in order]
        cols = [
            COLORS["zero_shot"],
            COLORS["scratch"],
            COLORS["standard_finetune"],
            COLORS["bone_frequency_finetune"],
        ]
        ax.bar([pretty[m] for m in order], vals, color=cols)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("Case study patient 1BA222 — four-method comparison", y=1.01)
    fig.tight_layout()
    savefig(fig, "fig07_case_1BA222_four_method.png")

    table_rows = []
    for m in order:
        r = by[m]
        table_rows.append(
            {
                "patient": "1BA222",
                "method": m,
                "mae_hu": round(r["mae_hu"], 2),
                "ssim": round(r["ssim"], 4),
                "bone_mae_hu": round(r["bone_mae_hu"], 2),
                "bone_dice": round(r["bone_dice"], 4),
                "bone_precision": round(r["bone_precision"], 4),
                "bone_recall": round(r["bone_recall"], 4),
                "soft_mae_hu": round(r["soft_mae_hu"], 2),
                "psnr": round(r["psnr"], 2),
            }
        )
    write_csv("table03_case_1BA222_four_method.csv", table_rows)


# ---------------------------------------------------------------------------
# Phase B: MoE
# ---------------------------------------------------------------------------
def fig_oracle_go_nogo() -> None:
    d = load_json("results/oracle_bone_go_no_go.json")
    base, ora = d["baseline"], d["oracle"]
    pairs = [
        ("mae_hu_mean", "Global MAE (HU)", False),
        ("union_bone_mae_hu_mean", "Union bone MAE (HU)", False),
        ("bone_mae_hu_mean", "GT-bone MAE (HU)", False),
        ("bone_dice_mean", "Bone Dice", True),
        ("ssim_mean", "SSIM", True),
        ("bone_precision_mean", "Bone precision", True),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.8))
    for ax, (k, title, higher_better) in zip(axes.ravel(), pairs):
        b, o = base[k], ora[k]
        ax.bar(["Baseline", "Oracle residual"], [b, o], color=[COLORS["baseline"], COLORS["oracle"]])
        ax.set_title(title)
        delta = o - b
        rel = 100 * delta / b if b else 0
        note = f"Δ={delta:+.3g}" if higher_better else f"Δ={delta:+.2f} ({rel:+.1f}%)"
        ax.text(0.5, 0.92, note, transform=ax.transAxes, ha="center", fontsize=8, color="#333")
    fig.suptitle(
        f"Oracle bone residual go/no-go (dev-val) — pass={d['go_no_go']['pass']}",
        y=1.02,
    )
    fig.tight_layout()
    savefig(fig, "fig08_oracle_go_nogo.png")

    write_csv(
        "table04_oracle_vs_baseline.csv",
        [
            {
                "metric": k,
                "baseline": round(base[k], 4),
                "oracle": round(ora[k], 4),
                "delta": round(ora[k] - base[k], 4),
            }
            for k, _, _ in pairs
        ]
        + [
            {"metric": "go_no_go.pass", "baseline": "", "oracle": d["go_no_go"]["pass"], "delta": ""},
            {
                "metric": "fp_volume_improved",
                "baseline": "",
                "oracle": d["go_no_go"]["fp_volume_improved"],
                "delta": "",
            },
        ],
    )


def collect_locked_pairs() -> pd.DataFrame:
    locked = load_json("results/locked_test_baseline_vs_joint.json")
    base_dir = ROOT / locked["baseline_dir"].replace("\\", "/")
    joint_dir = ROOT / locked["joint_dir"].replace("\\", "/")
    rows = []
    for p in locked["patient_ids"]:
        b = load_patient_metrics(base_dir, p)
        j = load_patient_metrics(joint_dir, p)
        rows.append(
            {
                "patient": p,
                "base_mae_hu": b["mae_hu"],
                "joint_mae_hu": j["mae_hu"],
                "base_bone_mae_hu": b["bone_mae_hu"],
                "joint_bone_mae_hu": j["bone_mae_hu"],
                "base_union_bone_mae_hu": b.get("union_bone_mae_hu", np.nan),
                "joint_union_bone_mae_hu": j.get("union_bone_mae_hu", np.nan),
                "base_bone_dice": b["bone_dice"],
                "joint_bone_dice": j["bone_dice"],
                "base_bone_fp_volume": b["bone_fp_volume"],
                "joint_bone_fp_volume": j["bone_fp_volume"],
                "base_soft_mae_hu": b["soft_mae_hu"],
                "joint_soft_mae_hu": j["soft_mae_hu"],
                "base_ssim": b["ssim"],
                "joint_ssim": j["ssim"],
                "base_bone_precision": b["bone_precision"],
                "joint_bone_precision": j["bone_precision"],
                "base_bone_recall": b["bone_recall"],
                "joint_bone_recall": j["bone_recall"],
            }
        )
    return pd.DataFrame(rows)


def fig_locked_test() -> None:
    locked = load_json("results/locked_test_baseline_vs_joint.json")
    df = collect_locked_pairs()
    df.to_csv(TAB / "table05_locked_test_per_patient.csv", index=False)
    print(f"wrote tables/table05_locked_test_per_patient.csv")

    # Summary bar with paired deltas
    metrics = [
        ("mae_hu", "Global MAE (HU)", True),
        ("bone_mae_hu", "Bone MAE (HU)", True),
        ("union_bone_mae_hu", "Union bone MAE (HU)", True),
        ("bone_dice", "Bone Dice", False),
        ("bone_fp_volume", "Bone FP volume", True),
        ("soft_mae_hu", "Soft MAE (HU)", True),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    sb, sj = locked["summary_baseline"], locked["summary_joint"]
    for ax, (k, title, lower_better) in zip(axes.ravel(), metrics):
        b, j = sb[k]["mean"], sj[k]["mean"]
        be, je = sb[k]["std"], sj[k]["std"]
        ax.bar(
            ["Baseline FT-40", "Joint MoE"],
            [b, j],
            yerr=[be, je],
            color=[COLORS["baseline"], COLORS["joint"]],
            capsize=4,
            error_kw={"elinewidth": 1},
        )
        ax.set_title(title)
        pd_ = locked["paired"][k]
        ax.text(
            0.5,
            0.92,
            f"Δ={pd_['mean_diff']:+.3g}  p={pd_['wilcoxon_p']:.1e}\n"
            f"wins J/B={pd_['wins_joint']}/{pd_['wins_baseline']}",
            transform=ax.transAxes,
            ha="center",
            fontsize=7.5,
            color="#333",
        )
    fig.suptitle("Locked final test (n=30) — Baseline vs Joint MoE (mean±SD)", y=1.01)
    fig.tight_layout()
    savefig(fig, "fig09_locked_baseline_vs_joint_bars.png")

    # Paired scatter / before-after for bone MAE
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5))
    pairs = [
        ("base_bone_mae_hu", "joint_bone_mae_hu", "Bone MAE (HU)"),
        ("base_mae_hu", "joint_mae_hu", "Global MAE (HU)"),
        ("base_bone_fp_volume", "joint_bone_fp_volume", "Bone FP volume"),
    ]
    for ax, (xb, xj, title) in zip(axes, pairs):
        x = df[xb].values
        y = df[xj].values
        lims = [min(x.min(), y.min()) * 0.98, max(x.max(), y.max()) * 1.02]
        ax.plot(lims, lims, "--", color="#999", linewidth=1)
        ax.scatter(x, y, s=28, alpha=0.85, color=COLORS["joint"], edgecolors="white", linewidths=0.4)
        ax.set_xlabel("Baseline")
        ax.set_ylabel("Joint MoE")
        ax.set_title(title)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle("Locked test paired scatter (points below diagonal = Joint better for MAE/FP)", y=1.03)
    fig.tight_layout()
    savefig(fig, "fig10_locked_paired_scatter.png")

    # Waterfall / per-patient delta bone MAE
    delta = df["base_bone_mae_hu"] - df["joint_bone_mae_hu"]
    order = np.argsort(delta.values)[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.bar(
        np.arange(len(delta)),
        delta.values[order],
        color=[COLORS["joint"] if d > 0 else COLORS["baseline"] for d in delta.values[order]],
    )
    ax.axhline(0, color="#333", linewidth=0.8)
    ax.set_xlabel("Patients (sorted by bone-MAE improvement)")
    ax.set_ylabel("Baseline − Joint bone MAE (HU)")
    ax.set_title(f"Locked test: bone MAE improvement per patient (30/30 wins, mean={delta.mean():.1f} HU)")
    ax.set_xticks([])
    savefig(fig, "fig11_locked_bone_mae_waterfall.png")

    # Decision gates table
    dec = locked["decision"]
    gate_rows = [{"gate": k, "pass": v} for k, v in dec["gates"].items()]
    gate_rows.append({"gate": "recommend_three_seeds", "pass": dec["recommend_three_seeds"]})
    gate_rows.append(
        {"gate": "improvement_too_small_for_strong_paper", "pass": dec["improvement_too_small_for_strong_paper"]}
    )
    write_csv("table06_locked_decision_gates.csv", gate_rows)

    sum_rows = []
    for k in [
        "mae_hu",
        "ssim",
        "bone_mae_hu",
        "union_bone_mae_hu",
        "bone_dice",
        "bone_precision",
        "bone_recall",
        "bone_fp_volume",
        "soft_mae_hu",
    ]:
        pd_ = locked["paired"][k]
        sum_rows.append(
            {
                "metric": k,
                "baseline_mean": round(sb[k]["mean"], 4),
                "baseline_std": round(sb[k]["std"], 4),
                "joint_mean": round(sj[k]["mean"], 4),
                "joint_std": round(sj[k]["std"], 4),
                "mean_diff_B_minus_J": round(pd_["mean_diff"], 4),
                "wilcoxon_p": f"{pd_['wilcoxon_p']:.3e}",
                "cohen_d": round(pd_["cohen_d"], 3),
                "ci_low": round(pd_["ci_low"], 4),
                "ci_high": round(pd_["ci_high"], 4),
                "wins_joint": pd_["wins_joint"],
                "wins_baseline": pd_["wins_baseline"],
            }
        )
    write_csv("table07_locked_paired_stats.csv", sum_rows)


def fig_multiseed() -> None:
    ms = load_json("results/multi_seed_preserve_expert_summary.json")
    seeds = ["seed_42", "seed_2026", "seed_1337"]
    pretty = {"seed_42": "Seed 42", "seed_2026": "Seed 2026", "seed_1337": "Seed 1337"}
    cols = [COLORS["seed42"], COLORS["seed2026"], COLORS["seed1337"]]

    metrics = [
        ("mae_improvement_hu", "Δ Global MAE (HU) ↑"),
        ("bone_rel_pct", "Bone MAE rel. improv. (%)"),
        ("union_rel_pct", "Union bone MAE rel. (%)"),
        ("dice_gain", "Dice gain"),
        ("fp_increase_pct", "FP volume increase (%)"),
        ("precision_drop", "Precision drop"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.8))
    for ax, (key, title) in zip(axes.ravel(), metrics):
        vals = [ms["comparison_devval"][s][key] for s in seeds]
        bars = ax.bar([pretty[s] for s in seeds], vals, color=cols)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=15)
        # gate thresholds
        if key == "bone_rel_pct":
            ax.axhline(7, color="#999", linestyle="--", linewidth=1, label="gate ≥7%")
            ax.legend(frameon=False, fontsize=8)
        if key == "union_rel_pct":
            ax.axhline(5, color="#999", linestyle="--", linewidth=1, label="gate ≥5%")
            ax.legend(frameon=False, fontsize=8)
        if key == "dice_gain":
            ax.axhline(0.01, color="#999", linestyle="--", linewidth=1, label="gate ≥0.01")
            ax.legend(frameon=False, fontsize=8)
        if key == "fp_increase_pct":
            ax.axhline(5, color="#999", linestyle="--", linewidth=1, label="gate ≤5%")
            ax.legend(frameon=False, fontsize=8)
        if key == "precision_drop":
            ax.axhline(0.005, color="#999", linestyle="--", linewidth=1, label="gate ≤0.005")
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Multi-seed preserve→expert (dev-val) — same joint_ft_40 init",
        y=1.02,
    )
    fig.tight_layout()
    savefig(fig, "fig12_multiseed_preserve_expert.png")

    # Gate pass heatmap-like table figure
    all_gates = sorted(
        {
            g
            for s in seeds
            for g in ms["comparison_devval"][s]["gates_pass"] + ms["comparison_devval"][s]["gates_fail"]
        }
    )
    mat = np.zeros((len(seeds), len(all_gates)))
    for i, s in enumerate(seeds):
        passed = set(ms["comparison_devval"][s]["gates_pass"])
        for j, g in enumerate(all_gates):
            mat[i, j] = 1.0 if g in passed else 0.0

    fig, ax = plt.subplots(figsize=(8.5, 2.8))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(seeds)))
    ax.set_yticklabels([pretty[s] for s in seeds])
    ax.set_xticks(range(len(all_gates)))
    ax.set_xticklabels(all_gates, rotation=35, ha="right")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, "PASS" if mat[i, j] else "FAIL", ha="center", va="center", fontsize=8, color="#111")
    ax.set_title("Multi-seed gate checklist (dev-val)")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, ticks=[0, 1], label="pass")
    fig.tight_layout()
    savefig(fig, "fig13_multiseed_gate_heatmap.png")

    rows = []
    for s in seeds:
        r = ms["comparison_devval"][s]
        rows.append(
            {
                "seed": s.replace("seed_", ""),
                "mae_improvement_hu": r["mae_improvement_hu"],
                "bone_rel_pct": r["bone_rel_pct"],
                "union_rel_pct": r["union_rel_pct"],
                "dice_gain": r["dice_gain"],
                "fp_increase_pct": r["fp_increase_pct"],
                "precision_drop": r["precision_drop"],
                "soft_delta_hu": r["soft_delta_hu"],
                "gates_pass": ";".join(r["gates_pass"]),
                "gates_fail": ";".join(r["gates_fail"]),
                "recommend_three_seeds": r["recommend_three_seeds"],
            }
        )
    write_csv("table08_multiseed_preserve_expert.csv", rows)


def fig_pipeline_revision() -> None:
    """Narrative bar of key checkpoints on the MoE iteration path."""
    # curated from revision logs / reports
    stages = [
        ("Baseline FT-40", 0.0, 0.0, 0.0),
        ("Oracle residual", None, None, None),  # filled from oracle file
        ("Joint FT-40 (locked)", 0.09, 6.59, 0.51),  # from locked deltas approx
        ("Preserve+expert s42", 2.05, 6.39, 0.43),
        ("Preserve+expert s2026", 2.05, 6.73, 0.46),
        ("Preserve+expert s1337", 2.10, 6.76, 0.45),
    ]
    ora = load_json("results/oracle_bone_go_no_go.json")
    b, o = ora["baseline"], ora["oracle"]
    ora_mae = b["mae_hu_mean"] - o["mae_hu_mean"]
    ora_union = 100 * (b["union_bone_mae_hu_mean"] - o["union_bone_mae_hu_mean"]) / b["union_bone_mae_hu_mean"]
    ora_dice = 100 * (o["bone_dice_mean"] - b["bone_dice_mean"])  # *100 for display as Δ×100

    # Rebuild with consistent metrics: mae improv HU, union rel %, dice gain *100
    locked = load_json("results/locked_test_baseline_vs_joint.json")
    d = locked["decision"]["deltas"]
    data = [
        ("Oracle\n(dev-val)", ora_mae, ora_union, (o["bone_dice_mean"] - b["bone_dice_mean"]) * 100),
        (
            "Joint MoE\n(locked n=30)",
            d["mae_hu_improvement"],
            d["union_bone_mae_rel_improvement"] * 100,
            d["bone_dice_gain"] * 100,
        ),
        ("Preserve+exp\nseed 42", 2.05, 6.39, 0.43),
        ("Preserve+exp\nseed 2026", 2.05, 6.73, 0.46),
        ("Preserve+exp\nseed 1337", 2.10, 6.76, 0.45),
    ]
    labels = [x[0] for x in data]
    mae = [x[1] for x in data]
    uni = [x[2] for x in data]
    dice = [x[3] for x in data]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    ax.bar(x - w, mae, w, label="Δ Global MAE (HU)", color="#4c72b0")
    ax.bar(x, uni, w, label="Union bone MAE rel. (%)", color="#dd8452")
    ax.bar(x + w, dice, w, label="Dice gain ×100", color="#55a868")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Improvement vs baseline")
    ax.set_title("MoE roadmap: oracle ceiling → joint → multi-seed preserve/expert")
    ax.legend(frameon=False)
    ax.axhline(0, color="#333", linewidth=0.8)
    fig.tight_layout()
    savefig(fig, "fig14_moe_roadmap_improvements.png")

    write_csv(
        "table09_moe_roadmap.csv",
        [
            {
                "stage": labels[i].replace("\n", " "),
                "mae_improvement_hu": round(mae[i], 3),
                "union_rel_pct": round(uni[i], 3),
                "dice_gain_x100": round(dice[i], 3),
            }
            for i in range(len(labels))
        ],
    )


def fig_stats_key_comparisons() -> None:
    """Key Phase-A statistical comparisons for paper table."""
    sc = pd.read_csv(ROOT / "results" / "statistical_comparisons.csv")
    # Keep MAE comparisons among main methods at n=20 and n=40
    keep = sc[
        (sc["metric"] == "mae_hu")
        & (
            sc["method_a"].isin(
                [
                    "scratch_20",
                    "standard_finetune_20",
                    "bone_frequency_finetune_20",
                    "scratch_40",
                    "standard_finetune_40",
                    "bone_frequency_finetune_40",
                    "zero_shot",
                ]
            )
            | sc["method_b"].isin(
                [
                    "scratch_20",
                    "standard_finetune_20",
                    "bone_frequency_finetune_20",
                    "scratch_40",
                    "standard_finetune_40",
                    "bone_frequency_finetune_40",
                ]
            )
        )
    ].copy()
    keep.to_csv(TAB / "table10_phaseA_stats_mae.csv", index=False)
    print("wrote tables/table10_phaseA_stats_mae.csv")

    # Forest-like plot for selected pairs
    pairs = [
        ("standard_finetune_20", "scratch_20"),
        ("standard_finetune_20", "bone_frequency_finetune_20"),
        ("standard_finetune_40", "scratch_40"),
        ("zero_shot", "standard_finetune_20"),
    ]
    rows = []
    for a, b in pairs:
        hit = sc[(sc["method_a"] == a) & (sc["method_b"] == b) & (sc["metric"] == "mae_hu")]
        if hit.empty:
            hit = sc[(sc["method_a"] == b) & (sc["method_b"] == a) & (sc["metric"] == "mae_hu")]
            if not hit.empty:
                r = hit.iloc[0]
                # flip sign so positive = first better (lower MAE for a vs b means positive mean_diff if a is method_a)
                rows.append(
                    {
                        "label": f"{a} vs {b}",
                        "mean_diff": -float(r["mean_diff"]),
                        "ci_low": -float(r["ci_high"]),
                        "ci_high": -float(r["ci_low"]),
                        "p": float(r["wilcoxon_p_holm"]),
                    }
                )
            continue
        r = hit.iloc[0]
        rows.append(
            {
                "label": f"{a} vs {b}",
                "mean_diff": float(r["mean_diff"]),
                "ci_low": float(r["ci_low"]),
                "ci_high": float(r["ci_high"]),
                "p": float(r["wilcoxon_p_holm"]),
            }
        )

    if rows:
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        y = np.arange(len(rows))
        means = [r["mean_diff"] for r in rows]
        lo = [r["mean_diff"] - r["ci_low"] for r in rows]
        hi = [r["ci_high"] - r["mean_diff"] for r in rows]
        ax.errorbar(means, y, xerr=[lo, hi], fmt="o", color="#4c72b0", capsize=4)
        ax.axvline(0, color="#999", linestyle="--", linewidth=1)
        ax.set_yticks(y)
        ax.set_yticklabels([r["label"] for r in rows])
        ax.set_xlabel("Mean MAE difference (HU) with bootstrap CI\n(positive ≈ left method lower MAE)")
        ax.set_title("Phase A — selected pairwise MAE comparisons (Holm-adjusted Wilcoxon)")
        fig.tight_layout()
        savefig(fig, "fig15_phaseA_stats_forest.png")


def write_content_plan() -> None:
    text = """# Sunum İçerik Planı — EmreMRItoCT

**Konu:** Veri-kısıtlı beyin MRI→CT sentezi: SynCT ince ayar matrisi + kemik-öncelikli Tissue Residual MoE  
**Süre önerisi:** 20–25 dk konuşma + 5 dk soru  
**Hedef kitle:** tıbbi görüntüleme / derin öğrenme laboratuvarı veya konferans deneme sunumu  

Dosyalar: `presentation_pack/figures/*.png`, `presentation_pack/tables/*.csv`

---

## 0. Açılış (1–2 slayt)

1. **Başlık + motivasyon**  
   - Radyoterapi / nöronavigasyon için sCT ihtiyacı  
   - Paired MRI–CT kıt; domain shift (SynCT TcMRgFUS → SynthRAD Task1 brain)
2. **Araştırma soruları**  
   - Q1: Sıfırdan eğitim mi, SynCT fine-tune mu, kemik-frekans kaybı mı? (n=5→40)  
   - Q2: Kemik-öncelikli residual MoE, global MAE’yi bozmadan kemik hatasını düşürür mü?  
   - Q3: Bulgular seed’lere dayanıklı mı? (42 / 2026 / 1337)

**Görsel:** mimari diyagram (kendi slaytınızda çizin): `final = base + P_bone·Δ_bone`

---

## 1. Veri, split disiplini, metrikler (2 slayt)

3. **Veri ve confirmatory splits (seed 42)**  
   - Locked test 30 (stratified 1BA/1BB/1BC) · Devel val 20 · Train 40/80/full  
   - Kural: locked test’e HP ayarı yok
4. **Metrik paneli**  
   - Global: MAE, SSIM, PSNR  
   - Dokuya özel: bone/soft/air MAE, bone Dice/precision/recall, FP volume, union-bone MAE  
   - İstatistik: paired Wilcoxon + bootstrap CI + Cohen’s d + Holm

**Tablo:** splits özeti (runbook’tan)

---

## 2. Faz A — Fine-tuning matrisi (4–5 slayt)

5. **Deney tasarımı**  
   - Zero-shot · Scratch · Standard FT · Bone-frequency FT × {5,10,20,40}
6. **Ana sonuç — global kalite** → `fig01` / `fig05`  
   - En iyi global: **standard_finetune_20** (~105 HU MAE)  
   - Scratch_40 anomalisi (kötüleşme) — dürüstçe gösterin
7. **Kemik metrikleri** → `fig02`, `fig04`  
   - Bone-freq düşük GT-bone MAE ama **Dice çöküyor**
8. **Hallucination audit** → `fig06`, `table02`  
   - Recall≈1, precision≈0.16, volume ratio≈6, FP milyonlarca voxel  
   - Mesaj: “kemik kaybı ≠ klinik kemik sadakati”
9. **Olgu 1BA222** → `fig07` + mevcut `outputs/four_method_compare_1BA222/*.png`  
   - Nitel + nicel yan yana

**Tablo makale:** `table01_phaseA_matrix_overview.csv`, `table10_phaseA_stats_mae.csv`, `fig15`

---

## 3. Faz B — Tissue Residual MoE (5–6 slayt)

10. **Mimari ve eğitim aşamaları** (runbook akışı)  
    Baseline → Oracle residual → Predicted gate → Joint FT → Preserve/FP → (Air opsiyonel)
11. **Oracle go/no-go** → `fig08`, `table04`  
    - Pass=true: tavan/potansiyel kanıtı; predicted gate’e geçiş gerekçesi
12. **Bottleneck anlatımı**  
    - Predicted gate ≪ oracle (Dice/union vs FP trade-off)  
    - Revision kriterleri: bone≥7%, union≥5%, dice≥0.01, FP≤5%, prec drop≤0.005
13. **En iyi devel aday: preserve_v1_expert (seed 42)**  
    - ~+2 HU MAE, ~6.7% bone, FP +4.1%, dice +0.004 — gate’lerin çoğu geçiyor, dice/bone eşiği kaçıyor
14. **Locked final test (n=30)** → `fig09`–`fig11`, `table07`  
    - Bone MAE: **320.5 → 295.6 HU**, 30/30 win, p≪0.001, d≈2.5  
    - Global MAE: anlamsız (+0.09 HU)  
    - FP volume **kötüleşiyor**; soft MAE hafif kötü  
    - Karar: `improvement_too_small_for_strong_paper=true`
15. **Nitel locked olgu** → `outputs/locked_compare_baseline_vs_joint_1BA159/`

---

## 4. Multi-seed (2–3 slayt) — sizin “farklı seed” hikâyeniz

16. **Protokol** → `fig12`  
    - Aynı `joint_ft_40` init; sadece preserve→expert aşamaları seed 42/2026/1337  
    - Not: full joint retrain multi-seed **yapılmadı** (dürüst sınır)
17. **Gate heatmap** → `fig13`, `table08`  
    - Yalnızca seed 42 FP+precision içinde  
    - 2026/1337: bone ≥7% ama FP/prec eşiği aşıyor  
    - Dice tüm seed’lerde ~0.004 — **seed değil, mimari tavan**
18. **Roadmap özeti** → `fig14`

---

## 5. Tartışma, sınırlar, sonraki adımlar (2–3 slayt)

19. **Ne iddia edilebilir / edilemez**  
    - İddia: residual MoE, locked test’te kemik MAE’yi tutarlı düşürür  
    - İddia edilemez (şimdilik): klinik/publishable global sCT üstünlüğü; Dice≥0.01; FP-nötr kemik kazanımı
20. **Sınırlar**  
    - Tek split seed (42); multi-seed yalnızca son aşama  
    - 8GB GPU / sınırlı batch; SynCT siyah kutu  
    - Bone-freq negatif sonuç = metodolojik katkı
21. **Sonraki iş**  
    - Gate kalitesi (oracle gap kapatma)  
    - Full pipeline 3-seed (yalnızca gate’ler geçince)  
    - Air expert / daha büyük train (80/full) confirmatory

---

## 6. Kapanış

22. **Tek cümlelik takeaway**  
    “Kemik-öncelikli residual MoE locked test’te kemik hatasını güçlü ve tutarlı düşürür; ancak global MAE ve FP/Dice gate’leri güçlü bir makale iddiası için henüz yetmiyor — multi-seed de bunu doğruluyor.”
23. **Teşekkür / sorular**  
24. **Yedek slaytlar:** tüm `table0x`, istatistik forest, QC 180 hasta, ablations

---

## Makale figür önerisi (yayın paketi)

| Fig | Dosya | Rol |
|-----|-------|-----|
| Fig 1 | (diyagram) | Veri + MoE mimarisi |
| Fig 2 | `fig05_phaseA_matrix_2x2.png` | FT matrisi |
| Fig 3 | `fig06_...hallucination.png` | Negatif sonuç / bone-freq |
| Fig 4 | `fig08_oracle_go_nogo.png` | Oracle tavanı |
| Fig 5 | `fig09` + `fig10` | Locked test ana sonuç |
| Fig 6 | `fig12` + `fig13` | Multi-seed dayanıklılık |
| Supp | `fig07`, `fig11`, `fig14`, `fig15`, nitel PNG’ler | Olgu / istatistik / roadmap |

**Ana tablolar:** `table01`, `table07` (locked paired), `table08` (seeds)

---

## Anlatım ipuçları

- Önce **negatif sonucu** (bone-freq hallucination) anlatın; dinleyici metodolojik olgunluğu görür.  
- Locked testte “30/30 bone win” ile “global MAE ns” ikilisini **aynı slaytta** tutun — overclaim riskini keser.  
- Seed slaytında “sadece son aşama retrain” notunu küçük puntoyla yazın.  
- Karar kapılarını (`gates`) bir checklist olarak gösterin; bilimsel hikâye = metrik listesi değil, **karar süreci**.
"""
    path = OUT / "CONTENT_PLAN.md"
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}")


def write_readme() -> None:
    path = OUT / "README.md"
    path.write_text(
        """# Presentation / paper pack

Generated by `python scripts/export_presentation_figures.py`.

- `figures/` — 300 dpi PNGs for slides and manuscript
- `tables/` — CSV tables (Excel/Word/LaTeX import)
- `CONTENT_PLAN.md` — Turkish slide-by-slide outline

Qualitative montages already on disk (copy into slides):
- `outputs/four_method_compare_1BA222/`
- `outputs/locked_compare_baseline_vs_joint_1BA159/`
- Per-patient `comparison_*.png` under each `outputs/<exp>/<patient>/`
""",
        encoding="utf-8",
    )


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    setup_style()
    fig_phase_a_scaling()
    fig_hallucination()
    fig_four_method_case()
    fig_oracle_go_nogo()
    fig_locked_test()
    fig_multiseed()
    fig_pipeline_revision()
    fig_stats_key_comparisons()
    # Keep manually maintained CONTENT_PLAN.md / SPEAKING_SCRIPT.md intact.
    write_readme()
    print("DONE ->", OUT)


if __name__ == "__main__":
    main()
