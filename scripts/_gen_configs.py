from pathlib import Path

root = Path(__file__).resolve().parents[1] / "configs"
sizes = [5, 10, 20, 40]
for n in sizes:
    (root / f"scratch_{n}.yaml").write_text(
        f"""_base_: [configs/base.yaml, configs/data.yaml]

experiment:
  name: scratch_{n}
  method: scratch
  output_dir: outputs/scratch_{n}
  checkpoint_dir: checkpoints/scratch_{n}

data:
  train_split: splits/train_{n}.txt
  patch_size: [160, 160, 24]

loss:
  lambda_l1: 100.0
  lambda_bone: 0.0
  lambda_edge: 10.0
  lambda_freq: 0.0
  lambda_ssim: 0.0
  lambda_gan: 1.0

training:
  warmup_iterations: 0
  max_iterations: 15000
  gradient_checkpointing: true
  amp: true

inference:
  roi_size: [160, 160, 24]
  checkpoint: checkpoints/scratch_{n}/best_bone_mae.pt
""",
        encoding="utf-8",
    )
    (root / f"standard_finetune_{n}.yaml").write_text(
        f"""_base_: [configs/base.yaml, configs/data.yaml]

experiment:
  name: standard_finetune_{n}
  method: standard_finetune
  output_dir: outputs/standard_finetune_{n}
  checkpoint_dir: checkpoints/standard_finetune_{n}

data:
  train_split: splits/train_{n}.txt
  patch_size: [160, 160, 24]

model:
  pretrained_checkpoint: checkpoints/jmi/best_net_G.pth

loss:
  lambda_l1: 100.0
  lambda_bone: 0.0
  lambda_edge: 10.0
  lambda_freq: 0.0
  lambda_ssim: 0.0
  lambda_gan: 1.0

training:
  warmup_iterations: 3000
  max_iterations: 10000
  gradient_checkpointing: true
  amp: true

inference:
  roi_size: [160, 160, 24]
  checkpoint: checkpoints/standard_finetune_{n}/best_bone_mae.pt
""",
        encoding="utf-8",
    )
    (root / f"bone_frequency_finetune_{n}.yaml").write_text(
        f"""_base_: [configs/base.yaml, configs/data.yaml]

experiment:
  name: bone_frequency_finetune_{n}
  method: bone_frequency_finetune
  output_dir: outputs/bone_frequency_finetune_{n}
  checkpoint_dir: checkpoints/bone_frequency_finetune_{n}

data:
  train_split: splits/train_{n}.txt
  patch_size: [160, 160, 24]

model:
  pretrained_checkpoint: checkpoints/jmi/best_net_G.pth

# Starting lambdas only — tune on validation bone MAE
loss:
  lambda_l1: 100.0
  lambda_bone: 20.0
  lambda_edge: 10.0
  lambda_freq: 5.0
  lambda_ssim: 1.0
  lambda_gan: 1.0

training:
  warmup_iterations: 3000
  max_iterations: 10000
  gradient_checkpointing: true
  amp: true
  bone_aware_sampling: true

inference:
  roi_size: [160, 160, 24]
  checkpoint: checkpoints/bone_frequency_finetune_{n}/best_bone_mae.pt
""",
        encoding="utf-8",
    )
print("Wrote experiment configs")
