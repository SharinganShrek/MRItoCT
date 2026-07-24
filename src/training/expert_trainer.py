"""Trainer for frozen-base tissue residual experts + gating."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import build_full_volume_dataset, build_train_dataset
from src.data.tissue_masks import soft_air_probability, soft_bone_probability
from src.losses.tissue_moe_loss import TissueMoELoss
from src.models.checkpoint_loader import load_training_checkpoint
from src.models.synct_adapter import build_synct_models, count_parameters
from src.models.tissue_moe import TissueResidualMoE, build_tissue_moe
from src.training.callbacks import EarlyStopping, build_scheduler
from src.training.validator import validate
from src.utils.config import save_config
from src.utils.hardware import (
    dataloader_kwargs,
    format_oom_message,
    gpu_memory_stats,
    next_smaller_patch,
    reset_peak_memory_stats,
    validate_patch_divisibility,
)
from src.utils.logging import ExperimentLogger
from src.utils.nifti import SYNCT_HU_MAX, SYNCT_HU_MIN, ct_normalized_to_hu
from src.utils.reproducibility import collect_environment_info, seed_worker, set_seed


def _save_moe_checkpoint(
    path: Path,
    model: TissueResidualMoE,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Optional[torch.amp.GradScaler],
    iteration: int,
    epoch: int,
    best_metrics: Dict[str, float],
    config: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_generator": model.base_generator.state_dict(),
        "bone_expert": model.bone_expert.state_dict() if model.bone_expert is not None else None,
        "bone_gate": model.bone_gate.state_dict() if model.bone_gate is not None else None,
        "air_expert": model.air_expert.state_dict() if model.air_expert is not None else None,
        "air_gate": model.air_gate.state_dict() if model.air_gate is not None else None,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "iteration": iteration,
        "epoch": epoch,
        "best_metrics": best_metrics,
        "config": config,
        "kind": "tissue_moe",
    }
    torch.save(payload, str(path))


def load_moe_checkpoint(
    path: Path,
    model: TissueResidualMoE,
    map_location="cpu",
    *,
    load_gate: bool = True,
    load_expert: bool = True,
) -> Dict[str, Any]:
    ckpt = torch.load(str(path), map_location=map_location, weights_only=False)
    if ckpt.get("base_generator") is not None:
        model.base_generator.load_state_dict(ckpt["base_generator"])
    if load_expert and model.bone_expert is not None and ckpt.get("bone_expert") is not None:
        model.bone_expert.load_state_dict(ckpt["bone_expert"])
    if load_gate and model.bone_gate is not None and ckpt.get("bone_gate") is not None:
        try:
            model.bone_gate.load_state_dict(ckpt["bone_gate"])
        except RuntimeError as exc:
            # Architecture mismatch (e.g. larger gate after reinit) — keep randomly init weights
            print(f"Warning: could not load bone_gate ({exc}); keeping current init")
    if model.air_expert is not None and ckpt.get("air_expert") is not None:
        model.air_expert.load_state_dict(ckpt["air_expert"])
    if model.air_gate is not None and ckpt.get("air_gate") is not None:
        try:
            model.air_gate.load_state_dict(ckpt["air_gate"])
        except RuntimeError as exc:
            print(f"Warning: could not load air_gate ({exc}); keeping current init")
    return ckpt


class ExpertTrainer:
    """Train residual experts / gates with frozen SynCT base (no GAN by default)."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        exp = config.get("experiment", {})
        self.experiment_name = str(exp.get("name", "bone_residual"))
        self.output_dir = Path(exp.get("output_dir", f"outputs/{self.experiment_name}"))
        self.ckpt_dir = Path(exp.get("checkpoint_dir", f"checkpoints/{self.experiment_name}"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        seed = int(config.get("reproducibility", {}).get("seed", 42))
        set_seed(seed, deterministic=bool(config.get("reproducibility", {}).get("deterministic", False)))
        save_config(config, self.output_dir / "config_resolved.yaml")
        import json

        with (self.output_dir / "environment.json").open("w", encoding="utf-8") as f:
            json.dump(collect_environment_info(), f, indent=2)

        self.logger = ExperimentLogger(
            self.output_dir,
            self.experiment_name,
            use_tensorboard=bool(config.get("logging", {}).get("tensorboard", True)),
            use_wandb=bool(config.get("logging", {}).get("wandb", False)),
            wandb_project=str(config.get("logging", {}).get("wandb_project", "mri-ct-synthesis")),
            config=config,
        )

        from src.data.dataset import _interpret_patch_size

        patch = config.get("data", {}).get("patch_size", [160, 160, 24])
        self.patch_dhw = _interpret_patch_size(patch)
        validate_patch_divisibility(self.patch_dhw)

        # Build base SynCT and load baseline checkpoint
        bundle = build_synct_models(config, self.device, load_pretrained=False, build_discriminator_flag=False)
        base = bundle.generator
        base_ckpt = config.get("moe", {}).get("base_checkpoint") or config.get("inference", {}).get("checkpoint")
        if not base_ckpt:
            raise ValueError("moe.base_checkpoint (frozen global baseline) is required")
        data = load_training_checkpoint(Path(base_ckpt), map_location=self.device)
        if "generator" in data:
            base.load_state_dict(data["generator"])
        elif "base_generator" in data:
            base.load_state_dict(data["base_generator"])
        else:
            raise KeyError(f"No generator weights in {base_ckpt}")

        moe_cfg = config.get("moe", {})
        method = str(exp.get("method", "bone_residual"))
        include_air = method in {"air_residual", "tissue_moe"} or bool(moe_cfg.get("include_air", False))
        freeze_base = bool(moe_cfg.get("freeze_base", True))
        self.model = build_tissue_moe(
            base,
            config,
            include_bone=True,
            include_air=include_air,
            freeze_base=freeze_base,
        ).to(self.device)
        self.model.use_oracle_bone = bool(moe_cfg.get("use_oracle_bone", False))
        self.model.use_oracle_air = bool(moe_cfg.get("use_oracle_air", False))

        # Optionally load prior expert weights
        resume_moe = moe_cfg.get("resume_moe")
        reinit_gate = bool(moe_cfg.get("reinit_gate", False))
        if resume_moe:
            load_moe_checkpoint(
                Path(resume_moe),
                self.model,
                map_location=self.device,
                load_gate=not reinit_gate,
            )
            if reinit_gate:
                self.logger.info("Skipped resume gate weights (reinit_gate=True)")

        # Allow tightening residual limit after resume (FP control)
        if self.model.bone_expert is not None:
            from src.data.tissue_masks import hu_delta_to_norm

            expert_cfg = moe_cfg.get("bone_expert", {})
            if "max_delta_hu" in expert_cfg:
                prep = config.get("preprocessing", {}).get("ct", {})
                hu_min = float(prep.get("hu_min", SYNCT_HU_MIN))
                hu_max = float(prep.get("hu_max", SYNCT_HU_MAX))
                new_max = hu_delta_to_norm(float(expert_cfg["max_delta_hu"]), hu_min, hu_max)
                old = self.model.bone_expert.max_delta_norm
                self.model.bone_expert.max_delta_norm = new_max
                self.logger.info("Updated bone max_delta_norm %.4f -> %.4f", old, new_max)

        # Optionally re-init gate (oracle stage never trained it)
        if bool(moe_cfg.get("reinit_gate", False)) and self.model.bone_gate is not None:
            logit_bias = float(moe_cfg.get("gate", {}).get("logit_bias", -2.5))
            for m in self.model.bone_gate.modules():
                if isinstance(m, torch.nn.Conv3d):
                    if m.out_channels == 1 and m.kernel_size == (1, 1, 1):
                        torch.nn.init.zeros_(m.weight)
                        if m.bias is not None:
                            torch.nn.init.constant_(m.bias, logit_bias)
                    else:
                        torch.nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                        if m.bias is not None:
                            torch.nn.init.zeros_(m.bias)
            self.logger.info("Re-initialized bone gate with logit_bias=%.2f", logit_bias)

        # Freeze expert for gate-only stage
        self.freeze_expert = bool(moe_cfg.get("freeze_expert", False)) or bool(
            moe_cfg.get("train_gate_only", False)
        )
        self.freeze_gate = bool(moe_cfg.get("freeze_gate", False))
        if self.freeze_expert and self.model.bone_expert is not None:
            self.model.bone_expert.eval()
            for p in self.model.bone_expert.parameters():
                p.requires_grad = False
            self.logger.info("Bone expert frozen (gate-only / freeze_expert=True)")
        if self.freeze_gate and self.model.bone_gate is not None:
            self.model.bone_gate.eval()
            for p in self.model.bone_gate.parameters():
                p.requires_grad = False
            self.logger.info("Bone gate frozen (freeze_gate=True)")

        if self.freeze_expert and self.model.bone_gate is not None and not self.freeze_gate:
            params = list(self.model.bone_gate.parameters())
        elif self.freeze_gate and self.model.bone_expert is not None:
            params = [p for p in self.model.bone_expert.parameters() if p.requires_grad]
        else:
            params = list(self.model.trainable_parameters())
        if not freeze_base:
            params = [p for p in self.model.parameters() if p.requires_grad]
        n_train = sum(p.numel() for p in params if p.requires_grad)
        n_base, _ = count_parameters(base)
        self.logger.info("Trainable expert params: %s | base params: %s", f"{n_train:,}", f"{n_base:,}")

        opt_cfg = config.get("optimizer", {})
        lr = float(opt_cfg.get("expert_lr", opt_cfg.get("generator_lr", 1e-4)))
        betas = tuple(opt_cfg.get("betas", [0.5, 0.999]))  # type: ignore
        self.optimizer = torch.optim.Adam(params, lr=lr, betas=betas)

        train_cfg = config.get("training", {})
        self.max_iterations = int(train_cfg.get("max_iterations", 5000))
        self.grad_accum = int(train_cfg.get("grad_accum_steps", 1))
        self.amp = bool(train_cfg.get("amp", True)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.log_every = int(train_cfg.get("log_every", 20))
        self.val_every = int(train_cfg.get("val_every", 500))
        self.save_every = int(train_cfg.get("save_every", 1000))
        self.scheduler = build_scheduler(self.optimizer, config, self.max_iterations)
        self.loss_fn = TissueMoELoss(config).to(self.device)

        prep = config.get("preprocessing", {}).get("ct", {})
        self.hu_min = float(prep.get("hu_min", SYNCT_HU_MIN))
        self.hu_max = float(prep.get("hu_max", SYNCT_HU_MAX))
        eval_cfg = config.get("evaluation", {})
        self.bone_hu = float(eval_cfg.get("bone_hu", 300.0))
        self.air_hu = float(eval_cfg.get("air_hu", -500.0))
        self.temp = float(eval_cfg.get("temperature_hu", 50.0))

        sel = config.get("checkpoint_selection", {})
        self.ckpt_mode = str(sel.get("mode", "feasible_bone"))
        self.mae_tol = float(sel.get("mae_tolerance_ratio", 1.03))
        self.ssim_tol = float(sel.get("ssim_tolerance_abs", 0.02))
        self.baseline_mae = float(sel.get("baseline_val_mae_hu", float("nan")))
        self.baseline_ssim = float(sel.get("baseline_val_ssim", float("nan")))
        # Penalize FP volume in feasible selection (units: HU-equivalent per 1e5 voxels)
        self.fp_score_weight = float(sel.get("fp_score_weight", 50.0))
        self.precision_bonus = float(sel.get("precision_bonus", 20.0))
        # Penalize |pred_bone_vol / GT_bone_vol - 1| to curb systematic expansion
        self.volume_ratio_weight = float(sel.get("volume_ratio_weight", 0.0))

        es_cfg = config.get("early_stopping", {})
        self.early_stopping: Optional[EarlyStopping] = None
        if bool(es_cfg.get("enabled", True)):
            self.early_stopping = EarlyStopping(
                metric=str(es_cfg.get("metric", "val_union_bone_mae_hu")),
                mode=str(es_cfg.get("mode", "min")),
                patience=int(es_cfg.get("patience", 15)),
                min_delta=float(es_cfg.get("min_delta", 0.5)),
            )

        self.best_metrics = {
            "val_global_mae_hu": float("inf"),
            "val_union_bone_mae_hu": float("inf"),
            "val_bone_fp_volume": float("inf"),
            "val_ssim": float("-inf"),
            "feasible_bone_score": float("inf"),
        }
        self.iteration = 0
        self.epoch = 0

    def _build_loaders(self) -> tuple[DataLoader, DataLoader]:
        train_ds = build_train_dataset(self.config)
        val_ds = build_full_volume_dataset(self.config, split="val")
        g = torch.Generator()
        g.manual_seed(int(self.config.get("reproducibility", {}).get("seed", 42)))
        train_loader = DataLoader(
            train_ds,
            batch_size=1,
            shuffle=True,
            generator=g,
            worker_init_fn=seed_worker,
            **dataloader_kwargs(self.config, is_train=True),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            **dataloader_kwargs(self.config, is_train=False),
        )
        return train_loader, val_loader

    def _oracle_probs(self, ct_hu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p_bone = soft_bone_probability(ct_hu, self.bone_hu, self.temp)
        p_air = soft_air_probability(ct_hu, self.air_hu, self.temp)
        return p_bone, p_air

    def _is_feasible(self, val_metrics: Dict[str, float]) -> bool:
        if not (self.baseline_mae == self.baseline_mae):
            return True
        mae = float(val_metrics.get("val_global_mae_hu", float("inf")))
        ssim = float(val_metrics.get("val_ssim", float("-inf")))
        mae_ok = mae <= self.baseline_mae * self.mae_tol
        ssim_ok = True
        if self.baseline_ssim == self.baseline_ssim:
            ssim_ok = ssim >= self.baseline_ssim - self.ssim_tol
        return bool(mae_ok and ssim_ok)

    def _maybe_save_best(self, val_metrics: Dict[str, float]) -> None:
        mae = float(val_metrics.get("val_global_mae_hu", float("inf")))
        ssim = float(val_metrics.get("val_ssim", float("-inf")))
        if mae < self.best_metrics["val_global_mae_hu"]:
            self.best_metrics["val_global_mae_hu"] = mae
            self._save("best_global_mae.pt")
        if ssim > self.best_metrics["val_ssim"]:
            self.best_metrics["val_ssim"] = ssim
            self._save("best_ssim.pt")
        union = float(val_metrics.get("val_union_bone_mae_hu", float("inf")))
        fp_vol = float(val_metrics.get("val_bone_fp_volume", 0.0))
        if self.ckpt_mode == "feasible_bone" and self._is_feasible(val_metrics):
            # Prefer low union MAE, low FP, high precision, volume ratio ~1
            prec = float(val_metrics.get("val_bone_precision", 0.0))
            vol_ratio = float(val_metrics.get("val_bone_volume_ratio", 1.0))
            if not (vol_ratio == vol_ratio):
                vol_ratio = 1.0
            score = (
                union
                + self.fp_score_weight * (fp_vol / 1e5)
                - self.precision_bonus * prec
                + self.volume_ratio_weight * abs(vol_ratio - 1.0)
            )
            if score < self.best_metrics["feasible_bone_score"]:
                self.best_metrics["feasible_bone_score"] = score
                self.best_metrics["val_union_bone_mae_hu"] = union
                self.best_metrics["val_bone_fp_volume"] = fp_vol
                self._save("best_feasible_bone.pt")
        # Always keep best union (even if infeasible) as fallback
        if union < self.best_metrics["val_union_bone_mae_hu"]:
            self.best_metrics["val_union_bone_mae_hu"] = union
            self.best_metrics["val_bone_fp_volume"] = fp_vol
            self._save("best_union_bone.pt")

    def _save(self, name: str) -> None:
        _save_moe_checkpoint(
            self.ckpt_dir / name,
            self.model,
            self.optimizer,
            self.scheduler,
            self.scaler,
            self.iteration,
            self.epoch,
            self.best_metrics,
            self.config,
        )
        self.logger.info("Saved %s", self.ckpt_dir / name)

    def _validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validate using MoE final output as the predictor."""
        self.model.eval()

        class _PredictWrapper(torch.nn.Module):
            def __init__(self, moe: TissueResidualMoE, trainer: "ExpertTrainer"):
                super().__init__()
                self.moe = moe
                self.trainer = trainer

            def forward(self, mr: torch.Tensor) -> torch.Tensor:
                oracle_bone = oracle_air = None
                # Oracle mode needs GT — not available at SW tile level without CT.
                # For oracle validation we run a dedicated path in run_oracle_fusion.py.
                out = self.moe(mr, oracle_p_bone=oracle_bone, oracle_p_air=oracle_air)
                return out.final

        wrapper = _PredictWrapper(self.model, self)
        return validate(wrapper, val_loader, self.config, self.device)

    def train(self) -> None:
        train_loader, val_loader = self._build_loaders()
        self.logger.info(
            "Expert training method=%s oracle_bone=%s max_iters=%d",
            self.config.get("experiment", {}).get("method"),
            self.model.use_oracle_bone,
            self.max_iterations,
        )
        reset_peak_memory_stats()
        data_iter = iter(train_loader)
        pbar = tqdm(total=self.max_iterations, initial=self.iteration, desc="expert")
        self.optimizer.zero_grad(set_to_none=True)

        while self.iteration < self.max_iterations:
            try:
                batch = next(data_iter)
            except StopIteration:
                self.epoch += 1
                data_iter = iter(train_loader)
                batch = next(data_iter)

            t0 = time.time()
            try:
                metrics = self._train_step(batch)
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                nxt = next_smaller_patch(self.patch_dhw)
                msg = format_oom_message(self.patch_dhw, extra=str(exc))
                if nxt is not None:
                    msg += f"\nNext candidate patch: {list(nxt)}"
                self.logger.error(msg)
                raise RuntimeError(msg) from exc

            self.iteration += 1
            pbar.update(1)

            if self.iteration % self.log_every == 0:
                mem = gpu_memory_stats(self.device)
                metrics.update(
                    {
                        "lr": self.optimizer.param_groups[0]["lr"],
                        "iter_time": time.time() - t0,
                        "gpu_allocated_gb": mem["allocated_gb"],
                    }
                )
                self.logger.log_scalars(metrics, step=self.iteration, prefix="train/")

            if self.iteration % self.val_every == 0 or self.iteration == self.max_iterations:
                if not self.model.use_oracle_bone:
                    val_metrics = self._validate(val_loader)
                    self.logger.log_scalars(val_metrics, step=self.iteration, prefix="")
                    feasible = self._is_feasible(val_metrics)
                    self.logger.info(
                        "Val@%d mae=%.3f ssim=%.4f union=%.2f fp=%.0f dice=%.4f prec=%.4f feasible=%s",
                        self.iteration,
                        float(val_metrics.get("val_global_mae_hu", float("nan"))),
                        float(val_metrics.get("val_ssim", float("nan"))),
                        float(val_metrics.get("val_union_bone_mae_hu", float("nan"))),
                        float(val_metrics.get("val_bone_fp_volume", float("nan"))),
                        float(val_metrics.get("val_bone_dice", float("nan"))),
                        float(val_metrics.get("val_bone_precision", float("nan"))),
                        feasible,
                    )
                    self._maybe_save_best(val_metrics)
                    if self.early_stopping is not None:
                        self.early_stopping.step(val_metrics)
                        if self.early_stopping.should_stop:
                            self.logger.info("Early stopping at %d", self.iteration)
                            break
                else:
                    # Oracle training: save periodically; full oracle eval via script
                    self._save("last.pt")

            if self.iteration % self.save_every == 0:
                self._save("last.pt")
            if self.scheduler is not None and not isinstance(
                self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                # stepped inside train_step on accum boundary; also ensure step here if needed
                pass

        self._save("last.pt")
        pbar.close()
        self.logger.info("Expert training finished at iteration %d", self.iteration)
        self.logger.close()

    def _train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        mr = batch["mr"].to(self.device, non_blocking=True)
        ct_norm = batch["ct_norm"].to(self.device, non_blocking=True)
        ct_hu = batch["ct_hu"].to(self.device, non_blocking=True)
        fg = batch.get("foreground")
        if fg is not None:
            fg = fg.to(self.device, non_blocking=True)

        oracle_bone = oracle_air = None
        if self.model.use_oracle_bone or self.model.use_oracle_air:
            oracle_bone, oracle_air = self._oracle_probs(ct_hu)

        self.model.train()
        # Keep base in eval if frozen
        if not any(p.requires_grad for p in self.model.base_generator.parameters()):
            self.model.base_generator.eval()
        if self.freeze_expert and self.model.bone_expert is not None:
            self.model.bone_expert.eval()
        if getattr(self, "freeze_gate", False) and self.model.bone_gate is not None:
            self.model.bone_gate.eval()

        with torch.autocast(device_type=self.device.type, enabled=self.amp):
            outputs = self.model(mr, oracle_p_bone=oracle_bone, oracle_p_air=oracle_air)
            loss_out = self.loss_fn(
                outputs,
                ct_norm,
                foreground=fg,
                supervise_gate=not self.model.use_oracle_bone,
            )
            loss = loss_out.total / self.grad_accum

        self.scaler.scale(loss).backward()
        logs = {**loss_out.components}
        if (self.iteration + 1) % self.grad_accum == 0:
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            if self.scheduler is not None and not isinstance(
                self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                self.scheduler.step()
        return logs


def run_expert_training(config: Dict[str, Any]) -> None:
    ExpertTrainer(config).train()
