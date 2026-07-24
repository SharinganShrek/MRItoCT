# Tissue Residual MoE (Bone-First) — Runbook

## Status of confirmatory splits

Created with seed **42**:

| Split | N | Notes |
|-------|---|--------|
| `splits/final_locked_test.txt` | 30 | Untouched only; stratified 10/10/10 (1BA/1BB/1BC) |
| `splits/development_val.txt` | 20 | Stratified |
| `splits/development_train_full.txt` | 130 | |
| `splits/development_train_40.txt` | 40 | Nested |
| `splits/development_train_80.txt` | 80 | Nested |
| `splits/previously_seen_patients.txt` | 55 | Exploratory contamination |

Legacy exploratory splits archived under `splits/legacy_exploratory/`.
Metadata: `splits/split_metadata.json`.

**Do not run inference on `final_locked_test` until architecture and HPs are frozen.**

## Checkpoint selection (changed)

- Default early stopping: `val_global_mae_hu`
- Baseline saves: `best_global_mae.pt`, `best_ssim.pt`
- Expert / MoE: among feasible global MAE/SSIM, save `best_feasible_bone.pt` (union-bone MAE + FP volume)
- Frequency loss is **not** used in MoE configs

## Staged commands

```powershell
# 0) Audit + splits (already done once)
python scripts/audit_existing_results.py
python scripts/create_confirmatory_splits.py --config configs/data.yaml --seed 42

# 1) Global baselines on development_train_40
python scripts/train_global_baseline.py
python scripts/train_global_baseline.py --scratch

# After baseline val metrics are known, set in expert configs:
#   checkpoint_selection.baseline_val_mae_hu
#   checkpoint_selection.baseline_val_ssim

# 2) Bone oracle residual (base frozen)
python train.py --config configs/moe/bone_oracle_40.yaml

# 3) Oracle go/no-go on development val
python scripts/run_oracle_fusion.py --config configs/moe/bone_oracle_40.yaml
# Exit code 2 = FAIL → stop; do not train predicted gate / air

# 4) Predicted gate
python scripts/train_gating.py --config configs/moe/bone_residual_gate_40.yaml

# 5) Light joint FT
python scripts/train_joint_moe.py --config configs/moe/bone_joint_ft_40.yaml

# 6) Ablations (optional)
python train.py --config configs/moe/bone_ablation_no_fp_40.yaml
python train.py --config configs/moe/bone_ablation_no_leakage_40.yaml

# 7) Air expert ONLY if bone oracle passed
python train.py --config configs/moe/air_residual_40.yaml

# 8) Scale data (after train-40 success)
python train.py --config configs/moe/global_baseline_ft_80.yaml
python train.py --config configs/moe/global_baseline_ft_full.yaml

# 9) Locked final test (once)
python scripts/evaluate_locked_test.py --config configs/moe/bone_joint_ft_40.yaml --confirm-frozen
```

## Architecture

```text
final_sCT = base_sCT + P_bone * Δ_bone   [+ P_air * Δ_air if unlocked]
```

SynCT generator is a frozen black box. Expert and gate take `concat(MRI, base_sCT)`.

## Unit tests

```powershell
python -m pytest tests/test_tissue_moe.py tests/test_confirmatory_splits.py -q
```
