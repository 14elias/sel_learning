"""Pure supervised training from scratch for self-training rounds, ensembles, and controls.

Includes:
- Anchored dual-stream batching (32 real + 96 pseudo) so real labels never get drowned out.
- Cross-pool MixUp (Arazo et al., 2020) with primary-stream identity preserved (lam >= 0.5).
- Soft or hard cross-entropy with reliability weights.
- SGD + Nesterov + linear warmup + cosine LR decay + AMP (fp16 on CUDA) + EMA weights.
- Optional 5-fold out-of-fold (OOF) temperature calibration strictly on LabelledSeed.

Zero withheld labels ever enter this module. Zero semi-supervised libraries used.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs import DatasetConfig, ExperimentConfig, compute_step_budget
from data import (
    LabelledSeed,
    apply_randaugment_lite,
    augment_student_batch,
    normalize_batch_tensor,
)
from model import ModelEMA, build_model


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def _make_grad_scaler(device: torch.device, enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(device=device.type, enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


class CyclicStream:
    """In-memory cyclic shuffled batch iterator over uint8 image tensors.

    When running on CUDA (and RandAugment CPU ops are off), the entire stream stays
    resident in GPU VRAM (FMNIST = 47 MB) for zero host-device copies and zero sync stalls.
    Guarantees exact batch sizes (no size-1 BatchNorm crashes even when N=100).
    """

    def __init__(
        self,
        images_u8: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor,
        mean: Tuple[float, ...],
        std: Tuple[float, ...],
        ds_cfg: DatasetConfig,
        seed: int,
        device: torch.device,
    ) -> None:
        assert len(images_u8) > 0, "CyclicStream requires non-empty dataset"
        self.ds_cfg = ds_cfg
        self.n = len(images_u8)
        self.on_gpu = device.type == "cuda" and not ds_cfg.use_randaugment_lite
        stream_dev = device if self.on_gpu else torch.device("cpu")

        self.stream_dev = stream_dev
        self.images_u8 = images_u8.to(stream_dev, non_blocking=False).contiguous()
        self.targets = targets.to(stream_dev, non_blocking=False).contiguous()      # float32 [N, K]
        self.weights = weights.to(stream_dev, non_blocking=False).contiguous()      # float32 [N]
        self.mean_t = torch.tensor(mean, device=stream_dev, dtype=torch.float32).view(1, -1, 1, 1)
        self.std_t = torch.tensor(std, device=stream_dev, dtype=torch.float32).view(1, -1, 1, 1)
        self.rng = torch.Generator(device=stream_dev)
        self.rng.manual_seed(seed)
        self._perm = torch.randperm(self.n, device=stream_dev, generator=self.rng)
        self._pos = 0

    def next_indices(self, batch_size: int) -> torch.Tensor:
        out = []
        need = batch_size
        while need > 0:
            rem = self.n - self._pos
            if rem == 0:
                self._perm = torch.randperm(self.n, device=self.stream_dev, generator=self.rng)
                self._pos = 0
                rem = self.n
            take = min(need, rem)
            out.append(self._perm[self._pos : self._pos + take])
            self._pos += take
            need -= take
        return out[0] if len(out) == 1 else torch.cat(out, dim=0)

    def next_batch(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = self.next_indices(batch_size)
        x_u8 = self.images_u8[idx]
        if self.ds_cfg.use_randaugment_lite:
            x_f = x_u8.float() / 255.0
            x_aug = torch.stack([apply_randaugment_lite(x_f[i], self.rng) for i in range(len(x_f))], dim=0)
            x_norm = (x_aug - self.mean_t) / self.std_t
        else:
            x_norm = ((x_u8.float() / 255.0) - self.mean_t) / self.std_t

        x_norm = augment_student_batch(x_norm, self.ds_cfg, self.rng, apply_strong=True)
        y = self.targets[idx]
        w = self.weights[idx]
        if self.on_gpu:
            return x_norm, y, w
        return (
            x_norm.to(device, non_blocking=True),
            y.to(device, non_blocking=True),
            w.to(device, non_blocking=True),
        )


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    # Cosine decay to 1e-4 of peak LR
    return 1e-4 + (1.0 - 1e-4) * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_single_model(
    seed_obj: Optional[LabelledSeed],
    pseudo_images_u8: Optional[torch.Tensor],
    pseudo_targets: Optional[torch.Tensor],
    pseudo_weights: Optional[torch.Tensor],
    mean: Tuple[float, ...],
    std: Tuple[float, ...],
    num_classes: int,
    ds_cfg: DatasetConfig,
    exp_cfg: ExperimentConfig,
    device: torch.device,
    member_seed: int,
    total_steps: int,
    use_amp: bool = True,
    uniform_single_stream: bool = False,
) -> Tuple[nn.Module, Dict[str, float]]:
    """Train one fresh WideResNet from scratch and return the teacher model (EMA if enabled).

    Modes:
    - seed_only: pseudo_images_u8 is None or empty
    - anchored dual-stream: seed_obj is not None and pseudo non-empty and not uniform_single_stream
    - drop_real (E5 collapse demo): seed_obj is None and pseudo non-empty
    - uniform_single_stream (E3 oracle control): all real labels sampled uniformly in one stream
    """
    set_seed(member_seed)
    model = build_model(
        arch=ds_cfg.arch,
        in_channels=ds_cfg.in_channels,
        num_classes=num_classes,
        drop_rate=ds_cfg.drop_rate,
    ).to(device)

    ema = ModelEMA(model, decay=exp_cfg.ema_decay) if exp_cfg.use_ema else None
    amp_enabled = use_amp and device.type == "cuda"
    scaler = _make_grad_scaler(device, enabled=amp_enabled)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=ds_cfg.lr,
        momentum=0.9,
        nesterov=True,
        weight_decay=ds_cfg.weight_decay,
    )
    warmup_steps = max(1, int(0.05 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: _cosine_lr_multiplier(s, total_steps, warmup_steps)
    )

    has_pseudo = pseudo_images_u8 is not None and len(pseudo_images_u8) > 0
    has_real = seed_obj is not None and len(seed_obj.images) > 0

    if uniform_single_stream:
        assert has_real and has_pseudo
        y_real_oh = F.one_hot(seed_obj.labels, num_classes=num_classes).float()
        all_imgs = torch.cat([seed_obj.images, pseudo_images_u8], dim=0)
        all_tgts = torch.cat([y_real_oh, pseudo_targets], dim=0)
        all_w = torch.cat([torch.ones(len(seed_obj.images)), pseudo_weights], dim=0)
        real_stream = CyclicStream(all_imgs, all_tgts, all_w, mean, std, ds_cfg, seed=member_seed + 11, device=device)
        pseudo_stream = None
        bs_real = exp_cfg.batch_real + exp_cfg.batch_pseudo  # 256
        bs_pseudo = 0
    elif has_real and has_pseudo:
        y_real_oh = F.one_hot(seed_obj.labels, num_classes=num_classes).float()
        w_real = torch.ones((len(seed_obj.images),), dtype=torch.float32)
        real_stream = CyclicStream(seed_obj.images, y_real_oh, w_real, mean, std, ds_cfg, seed=member_seed + 11, device=device)
        pseudo_stream = CyclicStream(
            pseudo_images_u8, pseudo_targets, pseudo_weights, mean, std, ds_cfg, seed=member_seed + 29, device=device
        )
        bs_real = exp_cfg.batch_real
        bs_pseudo = exp_cfg.batch_pseudo
    elif has_real:
        y_real_oh = F.one_hot(seed_obj.labels, num_classes=num_classes).float()
        w_real = torch.ones((len(seed_obj.images),), dtype=torch.float32)
        real_stream = CyclicStream(seed_obj.images, y_real_oh, w_real, mean, std, ds_cfg, seed=member_seed + 11, device=device)
        pseudo_stream = None
        bs_real = exp_cfg.batch_real
        bs_pseudo = 0
    elif has_pseudo:
        # E5 drop_real collapse demo: real labels discarded after Round 0
        real_stream = None
        pseudo_stream = CyclicStream(
            pseudo_images_u8, pseudo_targets, pseudo_weights, mean, std, ds_cfg, seed=member_seed + 29, device=device
        )
        bs_real = 0
        bs_pseudo = exp_cfg.batch_pseudo
    else:
        raise ValueError("Neither real nor pseudo data provided to train_single_model")

    mix_rng = np.random.default_rng(member_seed + 53)
    model.train()
    running_loss_r = 0.0
    running_loss_p = 0.0
    count_log = 0
    tail_start = max(0, total_steps - 100)

    for step in range(total_steps):
        if real_stream is not None and pseudo_stream is not None:
            x_r, y_r, _w_r = real_stream.next_batch(bs_real, device)
            x_p, y_p, w_p = pseudo_stream.next_batch(bs_pseudo, device)
            x_all = torch.cat([x_r, x_p], dim=0)
            y_all = torch.cat([y_r, y_p], dim=0)
        elif real_stream is not None:
            x_all, y_all, _w_r = real_stream.next_batch(bs_real, device)
            w_p = None
        else:
            x_all, y_all, w_p = pseudo_stream.next_batch(bs_pseudo, device)

        # Cross-pool MixUp (Arazo et al., 2020) with lam >= 0.5 preserving primary stream identity
        if exp_cfg.mixup_alpha > 0.0 and x_all.shape[0] > 1:
            lam_raw = float(mix_rng.beta(exp_cfg.mixup_alpha, exp_cfg.mixup_alpha))
            lam = max(lam_raw, 1.0 - lam_raw)
            perm = torch.randperm(x_all.shape[0], device=device)
            x_in = lam * x_all + (1.0 - lam) * x_all[perm]
            y_in = lam * y_all + (1.0 - lam) * y_all[perm]
        else:
            x_in, y_in = x_all, y_all

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            logits = model(x_in)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        loss_vec = -(y_in * log_probs).sum(dim=-1)

        if real_stream is not None and pseudo_stream is not None:
            loss_r = loss_vec[:bs_real].mean()
            loss_p = (loss_vec[bs_real:] * w_p).mean()
            loss = loss_r + float(exp_cfg.lambda_u) * loss_p
        elif real_stream is not None:
            loss_r = loss_vec.mean()
            loss_p = logits.new_tensor(0.0, dtype=torch.float32)
            loss = loss_r
        else:
            loss_r = logits.new_tensor(0.0, dtype=torch.float32)
            loss_p = (loss_vec * w_p).mean()
            loss = loss_p

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if ema is not None:
            ema.update(model)

        if step >= tail_start:
            running_loss_r += float(loss_r.item())
            running_loss_p += float(loss_p.item())
            count_log += 1

    teacher = ema.ema if ema is not None else model
    teacher.eval()
    # Move back to CPU to keep GPU memory flat across ensemble members
    teacher = teacher.cpu()

    metrics = {
        "train_loss_real_tail": running_loss_r / max(1, count_log),
        "train_loss_pseudo_tail": running_loss_p / max(1, count_log),
        "total_steps": float(total_steps),
    }
    return teacher, metrics


def train_ensemble(
    seed_obj: Optional[LabelledSeed],
    pseudo_images_u8: Optional[torch.Tensor],
    pseudo_targets: Optional[torch.Tensor],
    pseudo_weights: Optional[torch.Tensor],
    mean: Tuple[float, ...],
    std: Tuple[float, ...],
    num_classes: int,
    ds_cfg: DatasetConfig,
    exp_cfg: ExperimentConfig,
    device: torch.device,
    round_seed: int,
    use_amp: bool = True,
    uniform_single_stream: bool = False,
) -> Tuple[List[nn.Module], Dict[str, float]]:
    """Train E independently initialized WideResNet models from scratch."""
    n_real = len(seed_obj.images) if seed_obj is not None else 0
    n_pseudo = len(pseudo_images_u8) if pseudo_images_u8 is not None else 0
    total_steps = compute_step_budget(n_real + n_pseudo, ds_cfg, batch_pseudo=exp_cfg.batch_pseudo)

    models: List[nn.Module] = []
    losses_r = []
    losses_p = []
    for m in range(exp_cfg.ensemble_size):
        m_seed = round_seed * 100 + m * 17 + 3
        teacher, m_stats = train_single_model(
            seed_obj=seed_obj,
            pseudo_images_u8=pseudo_images_u8,
            pseudo_targets=pseudo_targets,
            pseudo_weights=pseudo_weights,
            mean=mean,
            std=std,
            num_classes=num_classes,
            ds_cfg=ds_cfg,
            exp_cfg=exp_cfg,
            device=device,
            member_seed=m_seed,
            total_steps=total_steps,
            use_amp=use_amp,
            uniform_single_stream=uniform_single_stream,
        )
        models.append(teacher)
        losses_r.append(m_stats["train_loss_real_tail"])
        losses_p.append(m_stats["train_loss_pseudo_tail"])
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return models, {
        "train_loss_real_tail_mean": float(np.mean(losses_r)),
        "train_loss_pseudo_tail_mean": float(np.mean(losses_p)),
        "total_steps": float(total_steps),
    }


@torch.no_grad()
def fit_oof_temperature(
    seed_obj: LabelledSeed,
    ds_cfg: DatasetConfig,
    exp_cfg: ExperimentConfig,
    device: torch.device,
    run_seed: int,
    n_folds: int = 5,
    use_amp: bool = True,
) -> Tuple[float, Dict[str, float]]:
    """5-fold out-of-fold temperature calibration strictly on LabelledSeed (zero withheld labels).

    Returns (best_T, stats_dict).
    """
    n_l = len(seed_obj.images)
    k = seed_obj.num_classes
    y_np = seed_obj.labels.numpy()
    rng = np.random.default_rng(run_seed + 9999)

    fold_ids = np.zeros(n_l, dtype=np.int64)
    for c in range(k):
        cls_idx = np.where(y_np == c)[0].copy()
        rng.shuffle(cls_idx)
        for i, idx in enumerate(cls_idx):
            fold_ids[idx] = i % n_folds

    oof_logits = torch.zeros((n_l, k), dtype=torch.float32)
    amp_enabled = use_amp and device.type == "cuda"

    for f in range(n_folds):
        val_mask = fold_ids == f
        tr_idx = torch.from_numpy(np.where(~val_mask)[0]).long()
        va_idx = torch.from_numpy(np.where(val_mask)[0]).long()
        sub_seed = LabelledSeed(
            images=seed_obj.images[tr_idx],
            labels=seed_obj.labels[tr_idx],
            orig_indices=seed_obj.orig_indices[tr_idx],
            mean=seed_obj.mean,
            std=seed_obj.std,
            num_classes=k,
            class_names=seed_obj.class_names,
        )
        model, _ = train_single_model(
            seed_obj=sub_seed,
            pseudo_images_u8=None,
            pseudo_targets=None,
            pseudo_weights=None,
            mean=seed_obj.mean,
            std=seed_obj.std,
            num_classes=k,
            ds_cfg=ds_cfg,
            exp_cfg=exp_cfg,
            device=device,
            member_seed=run_seed * 1000 + 500 + f,
            total_steps=ds_cfg.oof_steps,
            use_amp=use_amp,
        )
        model.eval().to(device)
        x_va = normalize_batch_tensor(seed_obj.images[va_idx].to(device), seed_obj.mean, seed_obj.std)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            logits_va = model(x_va)
        oof_logits[va_idx] = logits_va.float().cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    y_t = seed_obj.labels
    nll_before = float(F.cross_entropy(oof_logits, y_t).item())
    oof_acc = float((oof_logits.argmax(dim=-1) == y_t).float().mean().item())

    grid = np.geomspace(0.5, 5.0, 200)
    best_t = 1.0
    best_nll = nll_before
    for t_cand in grid:
        nll = float(F.cross_entropy(oof_logits / float(t_cand), y_t).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t_cand)

    return best_t, {
        "T_cal": best_t,
        "oof_nll_before": nll_before,
        "oof_nll_after": best_nll,
        "oof_acc": oof_acc,
        "n_folds": float(n_folds),
    }
