"""AMP-enabled cGAN trainer with warm-up and resume support."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import build_full_volume_dataset, build_train_dataset
from src.losses.combined_loss import CombinedGeneratorLoss
from src.losses.gan_loss import GANLoss, discriminator_loss
from src.models.synct_adapter import build_synct_models, count_parameters, init_weights_scratch
from src.training.callbacks import EarlyStopping, build_scheduler
from src.training.checkpointing import load_checkpoint, save_checkpoint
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
from src.utils.reproducibility import collect_environment_info, seed_worker, set_seed


class Trainer:
    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        exp = config.get("experiment", {})
        self.experiment_name = str(exp.get("name", "experiment"))
        self.output_dir = Path(exp.get("output_dir", f"outputs/{self.experiment_name}"))
        self.ckpt_dir = Path(exp.get("checkpoint_dir", f"checkpoints/{self.experiment_name}"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        seed = int(config.get("reproducibility", {}).get("seed", 42))
        deterministic = bool(config.get("reproducibility", {}).get("deterministic", False))
        set_seed(seed, deterministic=deterministic)

        save_config(config, self.output_dir / "config_resolved.yaml")
        env = collect_environment_info()
        import json

        with (self.output_dir / "environment.json").open("w", encoding="utf-8") as f:
            json.dump(env, f, indent=2)

        self.logger = ExperimentLogger(
            self.output_dir,
            self.experiment_name,
            use_tensorboard=bool(config.get("logging", {}).get("tensorboard", True)),
            use_wandb=bool(config.get("logging", {}).get("wandb", False)),
            wandb_project=str(config.get("logging", {}).get("wandb_project", "mri-ct-synthesis")),
            config=config,
        )
        self.logger.info("Environment: %s", env)

        patch = config.get("data", {}).get("patch_size", [192, 192, 24])
        from src.data.dataset import _interpret_patch_size

        patch_dhw = _interpret_patch_size(patch)
        validate_patch_divisibility(patch_dhw)
        self.patch_dhw = patch_dhw

        method = str(exp.get("method", "standard_finetune"))
        load_pretrained = method in {"standard_finetune", "bone_frequency_finetune", "zero_shot"}
        bundle = build_synct_models(
            config,
            self.device,
            load_pretrained=load_pretrained and method != "scratch",
            build_discriminator_flag=True,
        )
        self.generator = bundle.generator
        self.discriminator = bundle.discriminator
        assert self.discriminator is not None

        if method == "scratch":
            init_weights_scratch(self.generator)
            init_weights_scratch(self.discriminator)

        n_g, _ = count_parameters(self.generator)
        n_d, _ = count_parameters(self.discriminator)
        self.logger.info("Generator params: %s | Discriminator params: %s", f"{n_g:,}", f"{n_d:,}")
        if bundle.load_report is not None:
            self.logger.info("Checkpoint load report:\n%s", bundle.load_report.summary())

        opt_cfg = config.get("optimizer", {})
        if method == "scratch":
            g_lr = float(opt_cfg.get("scratch_generator_lr", opt_cfg.get("generator_lr", 2e-4)))
            d_lr = float(opt_cfg.get("scratch_discriminator_lr", opt_cfg.get("discriminator_lr", 2e-4)))
        else:
            g_lr = float(opt_cfg.get("generator_lr", 2e-5))
            d_lr = float(opt_cfg.get("discriminator_lr", 1e-5))
        betas = tuple(opt_cfg.get("betas", [0.5, 0.999]))  # type: ignore
        self.optimizer_g = torch.optim.Adam(self.generator.parameters(), lr=g_lr, betas=betas)
        self.optimizer_d = torch.optim.Adam(self.discriminator.parameters(), lr=d_lr, betas=betas)

        train_cfg = config.get("training", {})
        self.max_iterations = int(train_cfg.get("max_iterations", 10000))
        self.grad_accum = int(train_cfg.get("grad_accum_steps", 1))
        self.warmup_iterations = int(train_cfg.get("warmup_iterations", 3000))
        self.amp = bool(train_cfg.get("amp", True)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.log_every = int(train_cfg.get("log_every", 20))
        self.val_every = int(train_cfg.get("val_every", 500))
        self.save_every = int(train_cfg.get("save_every", 1000))

        self.scheduler_g = build_scheduler(self.optimizer_g, config, self.max_iterations)
        self.scheduler_d = build_scheduler(self.optimizer_d, config, self.max_iterations)

        self.gen_loss_fn = CombinedGeneratorLoss(config).to(self.device)
        self.gan_criterion = GANLoss(gan_mode=str(config.get("model", {}).get("gan_mode", "vanilla"))).to(
            self.device
        )

        es_cfg = config.get("early_stopping", {})
        self.early_stopping: Optional[EarlyStopping] = None
        if bool(es_cfg.get("enabled", True)):
            self.early_stopping = EarlyStopping(
                metric=str(es_cfg.get("metric", "val_global_mae_hu")),
                mode=str(es_cfg.get("mode", "min")),
                patience=int(es_cfg.get("patience", 20)),
                min_delta=float(es_cfg.get("min_delta", 0.5)),
            )

        sel = config.get("checkpoint_selection", {})
        self.ckpt_mode = str(sel.get("mode", "global"))
        self.mae_tol = float(sel.get("mae_tolerance_ratio", 1.03))
        self.ssim_tol = float(sel.get("ssim_tolerance_abs", 0.02))
        self.baseline_mae = float(sel.get("baseline_val_mae_hu", float("nan")))
        self.baseline_ssim = float(sel.get("baseline_val_ssim", float("nan")))

        self.best_metrics = {
            "val_global_mae_hu": float("inf"),
            "val_bone_mae_hu": float("inf"),
            "val_union_bone_mae_hu": float("inf"),
            "val_bone_fp_volume": float("inf"),
            "val_ssim": float("-inf"),
            "feasible_bone_score": float("inf"),
        }
        self.iteration = 0
        self.epoch = 0

        resume = config.get("training", {}).get("resume")
        if resume:
            ckpt = load_checkpoint(
                resume,
                self.generator,
                self.discriminator,
                self.optimizer_g,
                self.optimizer_d,
                self.scheduler_g,
                self.scheduler_d,
                self.scaler,
                map_location=self.device,
            )
            self.iteration = int(ckpt.get("iteration", 0))
            self.epoch = int(ckpt.get("epoch", 0))
            self.best_metrics.update(ckpt.get("best_metrics", {}))
            self.logger.info("Resumed from %s at iteration %d", resume, self.iteration)

    def _build_loaders(self) -> tuple[DataLoader, DataLoader]:
        train_ds = build_train_dataset(self.config)
        val_ds = build_full_volume_dataset(self.config, split="val")
        g = torch.Generator()
        g.manual_seed(int(self.config.get("reproducibility", {}).get("seed", 42)))
        dl_kwargs = dataloader_kwargs(self.config, is_train=True)
        train_loader = DataLoader(
            train_ds,
            batch_size=1,
            shuffle=True,
            generator=g,
            worker_init_fn=seed_worker,
            **dl_kwargs,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            **dataloader_kwargs(self.config, is_train=False),
        )
        return train_loader, val_loader

    def _set_requires_grad(self, module: torch.nn.Module, flag: bool) -> None:
        for p in module.parameters():
            p.requires_grad = flag

    def train(self) -> None:
        train_loader, val_loader = self._build_loaders()
        self.logger.info(
            "Start training method=%s max_iters=%d warmup=%d amp=%s patch=%s",
            self.config.get("experiment", {}).get("method"),
            self.max_iterations,
            self.warmup_iterations,
            self.amp,
            self.patch_dhw,
        )
        reset_peak_memory_stats()
        data_iter = iter(train_loader)
        pbar = tqdm(total=self.max_iterations, initial=self.iteration, desc="train")

        self.optimizer_g.zero_grad(set_to_none=True)
        self.optimizer_d.zero_grad(set_to_none=True)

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
                    msg += f"\nNext candidate patch (D,H,W): {list(nxt)}"
                self.logger.error(msg)
                raise RuntimeError(msg) from exc

            self.iteration += 1
            pbar.update(1)

            if self.iteration % self.log_every == 0:
                mem = gpu_memory_stats(self.device)
                metrics.update(
                    {
                        "lr_g": self.optimizer_g.param_groups[0]["lr"],
                        "lr_d": self.optimizer_d.param_groups[0]["lr"],
                        "iter_time": time.time() - t0,
                        "gpu_allocated_gb": mem["allocated_gb"],
                        "gpu_reserved_gb": mem["reserved_gb"],
                    }
                )
                self.logger.log_scalars(metrics, step=self.iteration, prefix="train/")

            if self.iteration % self.val_every == 0 or self.iteration == self.max_iterations:
                val_metrics = validate(self.generator, val_loader, self.config, self.device)
                self.logger.log_scalars(val_metrics, step=self.iteration, prefix="")
                self._maybe_save_best(val_metrics)
                if self.early_stopping is not None:
                    self.early_stopping.step(val_metrics)
                    if isinstance(self.scheduler_g, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler_g.step(val_metrics.get(self.early_stopping.metric, 0.0))
                    if self.early_stopping.should_stop:
                        self.logger.info("Early stopping at iteration %d", self.iteration)
                        break

            if self.iteration % self.save_every == 0:
                self._save("last.pt")

        self._save("last.pt")
        pbar.close()
        self.logger.info("Training finished at iteration %d", self.iteration)
        self.logger.close()

    def _train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        mr = batch["mr"].to(self.device, non_blocking=True)
        ct = batch["ct_norm"].to(self.device, non_blocking=True)
        in_warmup = self.iteration < self.warmup_iterations
        use_gan = (not in_warmup) and float(self.config.get("loss", {}).get("lambda_gan", 1.0)) != 0.0

        logs: Dict[str, float] = {}

        # ---- Discriminator ----
        if use_gan:
            self._set_requires_grad(self.discriminator, True)
            self.generator.eval()  # avoid BN/IN noise; still differentiable via fake detach
            with torch.autocast(device_type=self.device.type, enabled=self.amp):
                with torch.no_grad():
                    fake = self.generator(mr)
                fake_ab = torch.cat([mr, fake], dim=1)
                real_ab = torch.cat([mr, ct], dim=1)
                pred_fake = self.discriminator(fake_ab.detach())
                pred_real = self.discriminator(real_ab)
                loss_d, loss_d_real, loss_d_fake = discriminator_loss(
                    self.gan_criterion, pred_real, pred_fake
                )
                loss_d = loss_d / self.grad_accum
            self.scaler.scale(loss_d).backward()
            logs["d_real"] = float(loss_d_real.detach().item())
            logs["d_fake"] = float(loss_d_fake.detach().item())
            logs["d_total"] = float(loss_d.detach().item() * self.grad_accum)
        else:
            logs["d_real"] = 0.0
            logs["d_fake"] = 0.0
            logs["d_total"] = 0.0

        # ---- Generator ----
        self.generator.train()
        self._set_requires_grad(self.discriminator, False)
        with torch.autocast(device_type=self.device.type, enabled=self.amp):
            fake = self.generator(mr)
            pred_fake_d = None
            if use_gan:
                fake_ab = torch.cat([mr, fake], dim=1)
                pred_fake_d = self.discriminator(fake_ab)
            loss_out = self.gen_loss_fn(fake, ct, pred_fake_d=pred_fake_d, use_gan=use_gan)
            loss_g = loss_out.total / self.grad_accum
        self.scaler.scale(loss_g).backward()
        logs.update({f"g_{k}": v for k, v in loss_out.components.items()})

        if (self.iteration + 1) % self.grad_accum == 0:
            if use_gan:
                self.scaler.step(self.optimizer_d)
                self.optimizer_d.zero_grad(set_to_none=True)
            self.scaler.step(self.optimizer_g)
            self.scaler.update()
            self.optimizer_g.zero_grad(set_to_none=True)
            if self.scheduler_g is not None and not isinstance(
                self.scheduler_g, torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                self.scheduler_g.step()
            if use_gan and self.scheduler_d is not None and not isinstance(
                self.scheduler_d, torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                self.scheduler_d.step()

        # free graphs
        del fake, loss_g
        if use_gan:
            del fake_ab, real_ab, pred_fake, pred_real, loss_d
        return logs

    def _is_feasible(self, val_metrics: Dict[str, float]) -> bool:
        """Global MAE/SSIM feasibility vs frozen baseline (expert / MoE stages)."""
        if not (self.baseline_mae == self.baseline_mae):  # NaN check
            return True
        mae = float(val_metrics.get("val_global_mae_hu", float("inf")))
        ssim = float(val_metrics.get("val_ssim", float("-inf")))
        mae_ok = mae <= self.baseline_mae * self.mae_tol
        if self.baseline_ssim == self.baseline_ssim:
            ssim_ok = ssim >= self.baseline_ssim - self.ssim_tol
        else:
            ssim_ok = True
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

        # Legacy GT-bone MAE still logged for audit, but not used as primary selection
        bone = float(val_metrics.get("val_bone_mae_hu", float("inf")))
        if bone < self.best_metrics["val_bone_mae_hu"]:
            self.best_metrics["val_bone_mae_hu"] = bone
            self._save("best_bone_mae.pt")

        if self.ckpt_mode == "feasible_bone":
            union = float(
                val_metrics.get(
                    "val_union_bone_mae_hu",
                    val_metrics.get("val_bone_mae_hu", float("inf")),
                )
            )
            fp_vol = float(val_metrics.get("val_bone_fp_volume", 0.0))
            if self._is_feasible(val_metrics):
                # Lexicographic: union MAE primary, FP volume secondary
                score = union + 1e-6 * fp_vol
                if score < self.best_metrics["feasible_bone_score"]:
                    self.best_metrics["feasible_bone_score"] = score
                    self.best_metrics["val_union_bone_mae_hu"] = union
                    self.best_metrics["val_bone_fp_volume"] = fp_vol
                    self._save("best_feasible_bone.pt")


    def _save(self, name: str) -> None:
        save_checkpoint(
            self.ckpt_dir / name,
            self.generator,
            self.discriminator,
            self.optimizer_g,
            self.optimizer_d,
            self.scheduler_g,
            self.scheduler_d,
            self.scaler,
            self.iteration,
            self.epoch,
            self.best_metrics,
            self.config,
        )
        self.logger.info("Saved checkpoint %s", self.ckpt_dir / name)


def run_training(config: Dict[str, Any]) -> None:
    method = str(config.get("experiment", {}).get("method", ""))
    if method == "zero_shot":
        raise ValueError("zero_shot does not train; use inference.py instead")
    Trainer(config).train()
