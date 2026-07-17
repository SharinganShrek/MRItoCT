#!/usr/bin/env python
"""End-to-end sanity: forward, losses, backward, short overfit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import PatchTrainDataset, _interpret_patch_size
from src.data.split_manager import read_split_file
from src.losses.combined_loss import CombinedGeneratorLoss
from src.models.synct_adapter import build_synct_models
from src.utils.config import load_config
from src.utils.reproducibility import set_seed


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--output-dir", default="outputs/sanity_check")
    args = p.parse_args()

    config = load_config(args.config)
    set_seed(0)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = config.get("preprocessing", {}).get("cache_dir", "cache/preprocessed")
    split = config.get("data", {}).get("train_split", "splits/train_5.txt")
    if Path(split).is_file():
        ids = read_split_file(split)[:1]
    else:
        # fallback: any cached patient
        ids = [d.name for d in Path(cache).iterdir() if (d / "volume.pt").is_file()][:1]
    if not ids:
        raise FileNotFoundError(
            "No preprocessed volumes found. Run preprocess.py first or provide a train split."
        )

    patch = _interpret_patch_size(config.get("data", {}).get("patch_size", [32, 32, 24]))
    # Ensure patch fits the first cached volume
    vol0 = torch.load(Path(cache) / ids[0] / "volume.pt", weights_only=False)
    mr0 = vol0["mr"]
    if mr0.ndim == 3:
        shape = tuple(int(s) for s in mr0.shape)
    else:
        shape = tuple(int(s) for s in mr0.shape[-3:])
    patch = [min(patch[i], shape[i] - (shape[i] % 4)) for i in range(3)]
    patch = [max(4, p - (p % 4)) for p in patch]
    print(f"Using patch DHW={patch} for volume DHW={shape}")
    ds = PatchTrainDataset(
        patient_ids=ids,
        cache_dir=cache,
        patch_size=patch,
        patches_per_volume=1,
        augment=False,
        use_bone_aware_sampling=False,
    )
    sample = ds[0]
    mr = sample["mr"].unsqueeze(0).to(device)
    ct = sample["ct_norm"].unsqueeze(0).to(device)

    # avoid loading pretrained for sanity unless present
    config = dict(config)
    config.setdefault("experiment", {})
    config["experiment"]["method"] = "scratch"
    bundle = build_synct_models(config, device, load_pretrained=False, build_discriminator_flag=False)
    G = bundle.generator
    loss_fn = CombinedGeneratorLoss(config).to(device)
    # Enable research losses at moderate weights for the check
    loss_fn.lambda_bone = 5.0
    loss_fn.lambda_freq = 1.0
    loss_fn.lambda_ssim = 1.0
    loss_fn.lambda_edge = 1.0
    opt = torch.optim.Adam(G.parameters(), lr=2e-4)

    G.train()
    # Sanity overfit in float32 for numerical stability of FFT/edge terms
    amp = False
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    losses = []
    for i in range(args.iterations):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            pred = G(mr)
            out = loss_fn(pred, ct, pred_fake_d=None, use_gan=False)
        if not torch.isfinite(out.total):
            raise RuntimeError(f"Non-finite loss at iter {i}: {out.components}")
        scaler.scale(out.total).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(G.parameters(), 5.0)
        for p_ in G.parameters():
            if p_.grad is not None and not torch.isfinite(p_.grad).all():
                raise RuntimeError("Non-finite gradients detected")
        scaler.step(opt)
        scaler.update()
        losses.append(float(out.total.detach().item()))
        if i % 50 == 0:
            print(f"iter {i}: loss={losses[-1]:.4f} components={out.components}")

    if losses[-1] >= losses[0] * 0.95:
        raise RuntimeError(
            f"Overfit sanity failed: loss did not drop enough ({losses[0]:.4f} -> {losses[-1]:.4f})"
        )

    # save visuals
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with torch.no_grad():
        pred = G(mr).float().cpu()[0, 0]
    tgt = ct.float().cpu()[0, 0]
    z = pred.shape[0] // 2
    fig, ax = plt.subplots(1, 3, figsize=(9, 3))
    ax[0].imshow(pred[z].numpy(), cmap="gray")
    ax[0].set_title("pred")
    ax[1].imshow(tgt[z].numpy(), cmap="gray")
    ax[1].set_title("target")
    ax[2].imshow(torch.abs(pred - tgt)[z].numpy(), cmap="magma")
    ax[2].set_title("|err|")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "overfit_compare.png", dpi=120)
    plt.close(fig)
    print(f"Sanity check PASSED. Loss {losses[0]:.4f} -> {losses[-1]:.4f}. Figures in {out_dir}")


if __name__ == "__main__":
    main()
