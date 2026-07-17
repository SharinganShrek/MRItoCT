# Bone- and Frequency-Aware Fine-Tuning of a Pretrained 3D cGAN for Data-Efficient Brain MRI-to-CT Synthesis

Research codebase for comparing **zero-shot**, **scratch**, **standard fine-tuning**, and **bone/frequency-aware fine-tuning** of the official [SynCT_TcMRgFUS](https://github.com/han-liu/SynCT_TcMRgFUS) 3D cGAN on limited paired brain MRI–CT data, targeting a single **NVIDIA RTX 4060 (8 GB)** GPU on Windows.

## 1. Study goal

**Question:** Does fine-tuning a pretrained 3D MRI→CT model on limited paired data outperform training the same architecture from scratch, and do bone- and frequency-aware losses improve bone reconstruction?

Methods on a fixed val/test split:

| Method | Init | Losses |
|--------|------|--------|
| A Zero-shot | Official SynCT checkpoint | None (inference only) |
| B Scratch | Random | L1 + edge + GAN |
| C Standard FT | SynCT G | L1 + edge + GAN |
| D Bone-frequency FT | SynCT G | L1 + bone + edge + freq + SSIM + GAN |

Data regimes: **5 / 10 / 20 / 40** nested training patients.

## 2. Architecture summary

Reuses official SynCT networks (`third_party/SynCT_TcMRgFUS`):

- **Generator:** 3D ResNet-9 (`ngf=64`, InstanceNorm, Tanh) — output in `[-1, 1]`
- **Discriminator:** 3D PatchGAN (`ndf=64`), conditional on concat(MRI, CT)
- **Original losses:** vanilla GAN + λ_L1·L1 + λ_Edge·Sobel edge
- **Training:** 3D patches; **inference:** sliding window

Tensor layout in this project: **`[B, C, D, H, W]`**.

## 3. SynCT integration

Official sources live in `third_party/SynCT_TcMRgFUS` (BSD/MIT — see their `LICENSE`). This repo **does not rewrite** the ResNet/PatchGAN; `src/models/generator.py` and `discriminator.py` wrap `han_networks.py`. Edge and GAN losses call the official implementations.

**Checkpoint:** place the Google Drive weights as:

```text
checkpoints/jmi/best_net_G.pth
```

Download link is in the [SynCT README](https://github.com/han-liu/SynCT_TcMRgFUS). Loading prints key diffs, shape mismatches, and parameter-norm before/after.

**HU mapping (JMI / official inference):** `HU = norm * 2047.5 + 1023.5` (equivalent to clip range ≈ `[-1024, 3071]`). Zero-shot config sets `inference.use_synct_denorm: true`.

## 4–5. Installation (Windows PowerShell)

```powershell
cd C:\Users\emrea\Cursor\mri-ct-image-translation
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Install CUDA PyTorch matching your driver (example: CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

Verify:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

## 6. Dataset layout

```text
dataset_root/
  patient_001/
    mr.nii.gz
    ct.nii.gz
  patient_002/
    mr.nii.gz
    ct.nii.gz
```

Or CSV manifest:

```csv
patient_id,mr_path,ct_path
patient_001,D:/data/p1_mr.nii.gz,D:/data/p1_ct.nii.gz
```

Edit `configs/data.yaml`:

```yaml
data:
  root: "D:/SynthRAD"
  mr_filename: "mr.nii.gz"
  ct_filename: "ct.nii.gz"
```

## 7. Preprocessing

```powershell
python scripts/validate_dataset.py --config configs/data.yaml
python scripts/preprocess.py --config configs/preprocess.yaml
```

Pipeline: NIfTI load → RAS → affine/spacing checks → CT→MRI resampling → MRI foreground + SynCT-compatible intensity norm → CT HU clip → `[-1,1]` → cache (`cache/preprocessed/<id>/volume.pt`) + QC PNG.

## 8. Splits

```powershell
python scripts/create_splits.py --config configs/data.yaml --seed 42
```

Writes nested `splits/train_{5,10,20,40}.txt`, `val.txt`, `test.txt`, and `splits_metadata.json` (seed, IDs, fingerprint).

## 9. Pretrained checkpoint path

```yaml
model:
  pretrained_checkpoint: checkpoints/jmi/best_net_G.pth
```

If missing, loaders raise an explicit `FileNotFoundError` with the expected path.

## 10. Zero-shot inference

```powershell
python inference.py --config configs/zero_shot.yaml --split test
python evaluate.py --prediction-dir outputs/zero_shot --split-file splits/test.txt
```

## 11. Scratch training

```powershell
python train.py --config configs/scratch_5.yaml
```

## 12. Standard fine-tuning

```powershell
python train.py --config configs/standard_finetune_5.yaml
```

Warm-up: first `warmup_iterations` (default 3000) train **generator only** (no GAN); then adversarial FT with low LR (`generator_lr: 2e-5`).

## 13. Bone-frequency fine-tuning

```powershell
python train.py --config configs/bone_frequency_finetune_5.yaml
```

```text
L_total = λ_l1 L_l1 + λ_bone L_bone + λ_edge L_edge + λ_freq L_freq + λ_ssim L_ssim + λ_gan L_gan
```

**Starting lambdas only** (tune on val bone MAE): `100 / 20 / 10 / 5 / 1 / 1`.

## 14. Evaluation & comparison

```powershell
python inference.py --config configs/bone_frequency_finetune_5.yaml --split test
python evaluate.py --prediction-dir outputs/bone_frequency_finetune_5 --split-file splits/test.txt
python compare_experiments.py --experiments zero_shot scratch_5 standard_finetune_5 bone_frequency_finetune_5
```

Outputs: `results/*_per_patient_metrics.csv`, `*_summary_metrics.csv`, `statistical_comparisons.csv` (Wilcoxon, paired t-test, bootstrap CI, Holm).

## 15. Result files (per patient)

```text
outputs/<experiment>/<patient_id>/
  synthetic_ct.nii.gz
  ground_truth_ct.nii.gz
  error_map.nii.gz
  metrics.json
  comparison_axial.png
  comparison_coronal.png
  comparison_sagittal.png
```

## 16. TensorBoard

```powershell
tensorboard --logdir outputs
```

Open the printed URL; scalars under `train/` and `val_*`.

## 17. RTX 4060 low-memory settings

Default experiment configs use **`[160, 160, 24]`** patches + AMP + gradient checkpointing. Mix-in: `configs/low_memory.yaml`.

Primary / fallback patch sizes (each dim divisible by 4 for 2× stride-2):

| Role | H×W×D |
|------|-------|
| Primary | 192×192×24 |
| Low mem | 160×160×24 |
| Alt | 160×160×32 |

**Do not reduce `ngf`/`ndf` below 64** if you need pretrained weight compatibility.

## 18. OOM guide

1. Set `data.patch_size` / `inference.roi_size` to `[160, 160, 24]`
2. Keep `training.amp: true`, `gradient_checkpointing: true`
3. Increase `grad_accum_steps`, keep `batch_size=1`
4. Lower `inference.overlap` (e.g. 0.25), `sw_batch_size: 1`
5. Set `data.num_workers: 0` on Windows if RAM pressure
6. Close other GPU apps

## 19. Reproducing the matrix

**Pilot first** (do not launch the full matrix until pilots pass):

1. `python scripts/sanity_check.py --config configs/base.yaml`
2. Single-case overfit (sanity_check)
3. 5-patient standard FT for 1–3k iters; check VRAM
4. Add bone/frequency losses and compare

Full matrix:

```powershell
python scripts/run_experiment_matrix.py --data-sizes 5 10 20 40 --methods scratch standard_finetune bone_frequency_finetune --seeds 42
```

Later multi-seed: `--seeds 42 1337 2026`.

## 20. Known limitations

- Official pretrained checkpoint is **not** bundled; you must download it.
- SynCT was trained for **skull / TcMRgFUS**; brain soft-tissue domain shift may remain.
- Bone surface distance is optional and not always computed.
- Full determinism on CUDA is not guaranteed even with `deterministic: true`.
- Registration is **checked**, not automatically corrected beyond affine resampling to MRI space.
- `han_aligned_dataset` in SynCT is 2D PIL-based; this project uses the 3D MONAI-style path from their `train.py` as the scientific reference.

## Tests

```powershell
pytest -q
python scripts/sanity_check.py --config configs/base.yaml
```

## Citation (SynCT)

Please cite Liu et al. (JMI 2023 / SPIE 2022) when using the SynCT model — see `third_party/SynCT_TcMRgFUS/README.md`.

## License

- This research wrapper: use under the same terms as your institution requires for research code.
- SynCT third-party code: MIT (Han Liu, 2022) — see `third_party/SynCT_TcMRgFUS/LICENSE`.
