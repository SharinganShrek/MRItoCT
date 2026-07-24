# Visual comparison panel

Patients (same for every method): **1BA222**, **1BA054**, **1BA105**

Models:
- `zero_shot` — Zero-shot
- `scratch_20` — Scratch (20)
- `standard_finetune_20` — Standard FT (20)
- `bone_frequency_finetune_40` — Bone-freq FT (40)
- `global_baseline_ft_40` — Baseline FT
- `bone_joint_ft_40` — Joint MoE
- `preserve_expert_42` — Expert seed 42
- `preserve_expert_2026` — Expert seed 2026
- `preserve_expert_1337` — Expert seed 1337

Main figures:
- `figures/visual_table_phaseA_3patients.png`
- `figures/visual_table_moe_3patients.png`
- `figures/visual_table_all_models_3patients.png`
- `figures/visual_strip_<patient>.png`

CT display window: −200 … 1000 HU (mid-axial slice).
Regenerate: `python scripts/build_presentation_visual_panel.py`
