"""The 4-step self-training loop (GENERATE -> VERIFY -> COMMIT -> DISTILL) & label-free stopper.

Strictly quarantined: this module ONLY accepts LabelledSeed and label-free UnlabelledPool.
It never imports `eval_oracle.py` or `load_split_only_for_oracle`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from configs import DatasetConfig, ExperimentConfig
from data import LabelledSeed, UnlabelledPool
from model import build_model
from train import fit_oof_temperature, train_ensemble
from verifiers import filter_predictions, generate_committee_probs


class LabelFreeStopper:
    """Stops based STRICTLY on model-visible signals (never test or pseudo-label accuracy).

    Triggers `t_stop` once (at r >= 2) when either:
    - Saturation: abs(growth) < 0.01 AND churn < 0.02 for `patience` consecutive rounds.
    - Collapse/instability guard:
        * predicted-class entropy < 0.50 * log(K), OR
        * any predicted class drops to 0 accepted examples, OR
        * mean committee BALD mutual information rises for `patience` consecutive rounds.
    """

    def __init__(self, patience: int = 2) -> None:
        self.patience = patience
        self.sat_streak = 0
        self.mi_rise_streak = 0
        self.prev_accepted_frac: Optional[float] = None
        self.prev_mi: Optional[float] = None
        self.t_stop: Optional[int] = None
        self.stop_reason: Optional[str] = None

    def to_state(self) -> Dict[str, object]:
        return {
            "patience": self.patience,
            "sat_streak": self.sat_streak,
            "mi_rise_streak": self.mi_rise_streak,
            "prev_accepted_frac": self.prev_accepted_frac,
            "prev_mi": self.prev_mi,
            "t_stop": self.t_stop,
            "stop_reason": self.stop_reason,
        }

    @classmethod
    def from_state(cls, state: Dict[str, object]) -> "LabelFreeStopper":
        obj = cls(patience=int(state["patience"]))
        obj.sat_streak = int(state["sat_streak"])
        obj.mi_rise_streak = int(state["mi_rise_streak"])
        obj.prev_accepted_frac = state["prev_accepted_frac"]
        obj.prev_mi = state["prev_mi"]
        obj.t_stop = state["t_stop"]
        obj.stop_reason = state["stop_reason"]
        return obj

    def update(self, round_idx: int, stats: Dict[str, object]) -> Tuple[Optional[int], Optional[str]]:
        acc_frac = float(stats["accepted_frac"])
        churn = stats.get("churn_on_prev_accepted")
        ent = float(stats["pred_entropy_norm"])
        min_cls = min(stats["pred_class_counts"])
        mi = float(stats["mean_bald_mi_all"])

        if self.prev_accepted_frac is not None and churn is not None:
            growth = acc_frac - self.prev_accepted_frac
            if abs(growth) < 0.01 and float(churn) < 0.02:
                self.sat_streak += 1
            else:
                self.sat_streak = 0
        if self.prev_mi is not None:
            if mi > self.prev_mi + 1e-4:
                self.mi_rise_streak += 1
            else:
                self.mi_rise_streak = 0

        self.prev_accepted_frac = acc_frac
        self.prev_mi = mi

        if self.t_stop is None and round_idx >= 2:
            if stats["accepted_count"] == 0:
                self.t_stop, self.stop_reason = round_idx, "empty_accepted_pool"
            elif min_cls == 0:
                self.t_stop, self.stop_reason = round_idx, "empty_predicted_class"
            elif ent < 0.50:
                self.t_stop, self.stop_reason = round_idx, f"low_pred_entropy({ent:.3f})"
            elif self.sat_streak >= self.patience:
                self.t_stop, self.stop_reason = round_idx, "pool_and_churn_saturation"
            elif self.mi_rise_streak >= self.patience:
                self.t_stop, self.stop_reason = round_idx, "rising_ensemble_disagreement"

        return self.t_stop, self.stop_reason


def _save_models(models: List[nn.Module], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save([m.state_dict() for m in models], path)


def _load_models(path: Path, ds_cfg: DatasetConfig, exp_cfg: ExperimentConfig) -> List[nn.Module]:
    states = torch.load(path, map_location="cpu", weights_only=True)
    models = []
    for sd in states:
        m = build_model(ds_cfg.arch, ds_cfg.in_channels, ds_cfg.num_classes, ds_cfg.drop_rate)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return models


def _r0_cache_key(ds_cfg: DatasetConfig, exp_cfg: ExperimentConfig, run_seed: int) -> str:
    return (
        f"{ds_cfg.name}_{ds_cfg.arch}_L{ds_cfg.n_labelled}_U{ds_cfg.n_unlabelled or 'all'}"
        f"_s{run_seed}_E{exp_cfg.ensemble_size}_ema{int(exp_cfg.use_ema)}"
        f"_mix{exp_cfg.mixup_alpha:.2f}_lr{ds_cfg.lr}_wd{ds_cfg.weight_decay}_min{ds_cfg.min_steps}"
    )


def _oof_cache_path(cache_dir: Path, ds_cfg: DatasetConfig, exp_cfg: ExperimentConfig, run_seed: int) -> Path:
    key = (
        f"oofT_{ds_cfg.name}_{ds_cfg.arch}_L{ds_cfg.n_labelled}_s{run_seed}"
        f"_ema{int(exp_cfg.use_ema)}_mix{exp_cfg.mixup_alpha:.2f}_st{ds_cfg.oof_steps}"
    )
    return cache_dir / f"{key}.json"


def _save_round_probs(
    path: Path,
    mean_probs: torch.Tensor,
    keep_idx: torch.Tensor,
    vote_agree: torch.Tensor,
    bald_mi: torch.Tensor,
    unanimous: torch.Tensor,
) -> None:
    """Save compact float16 NPZ (~1.5 MB/round for Fashion-MNIST)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        mean_probs=mean_probs.numpy().astype(np.float16),
        keep_idx=keep_idx.numpy().astype(np.int32),
        vote_agree=vote_agree.numpy().astype(np.float16),
        bald_mi=bald_mi.numpy().astype(np.float16),
        unanimous=unanimous.numpy().astype(np.bool_),
    )


def _write_json(path: Path, data: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(path)


def _read_json(path: Path) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_self_training_experiment(
    seed_obj: LabelledSeed,
    pool: UnlabelledPool,
    ds_cfg: DatasetConfig,
    exp_cfg: ExperimentConfig,
    run_seed: int,
    out_dir: Path,
    cache_dir: Path,
    device: torch.device,
    use_amp: bool = True,
    resume: bool = True,
    infer_batch_size: int = 1024,
    n_rounds_override: Optional[int] = None,
) -> Path:
    """Execute Round 0 + N self-training rounds for one (experiment, seed).

    Writes:
    - round_{r:02d}/meta.json
    - round_{r:02d}/probs.npz (for r >= 1, and raw teacher probs on r == 0 for gap baselines)
    - latest_models.pt (overwritten each round to save Drive space; retained for eval & resume)
    """
    exp_dir = out_dir / ds_cfg.name / exp_cfg.exp_id / f"seed_{run_seed}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    n_rounds = ds_cfg.n_rounds if n_rounds_override is None else n_rounds_override

    # Persist run manifest
    _write_json(
        exp_dir / "config.json",
        {
            "dataset": ds_cfg.name,
            "arch": ds_cfg.arch,
            "n_labelled": ds_cfg.n_labelled,
            "n_unlabelled": len(pool.images),
            "run_seed": run_seed,
            "exp_id": exp_cfg.exp_id,
            "description": exp_cfg.description,
            "kind": exp_cfg.kind,
            "ensemble_size": exp_cfg.ensemble_size,
            "tta_views": exp_cfg.tta_views,
            "verifier": exp_cfg.verifier,
            "threshold": exp_cfg.threshold,
            "cpl_floor": exp_cfg.cpl_floor,
            "target_mode": exp_cfg.target_mode,
            "weight_mode": exp_cfg.weight_mode,
            "mixup_alpha": exp_cfg.mixup_alpha,
            "use_ema": exp_cfg.use_ema,
            "use_oof_temp": exp_cfg.use_oof_temp,
            "drop_real_after_r0": exp_cfg.drop_real_after_r0,
            "n_rounds": n_rounds,
        },
    )

    # Check resume state
    r0_meta_path = exp_dir / "round_00" / "meta.json"
    r0_cache_file = cache_dir / f"r0_{_r0_cache_key(ds_cfg, exp_cfg, run_seed)}.pt"
    r0_cache_meta = cache_dir / f"r0_{_r0_cache_key(ds_cfg, exp_cfg, run_seed)}.json"
    latest_models_path = exp_dir / "latest_models.pt"

    # Optional 5-fold OOF temperature calibration strictly on LabelledSeed
    t_cal = 1.0
    oof_stats: Dict[str, float] = {}
    if exp_cfg.use_oof_temp:
        oof_path = _oof_cache_path(cache_dir, ds_cfg, exp_cfg, run_seed)
        if resume and oof_path.exists():
            saved = _read_json(oof_path)
            t_cal = float(saved["T_cal"])
            oof_stats = {k: float(v) for k, v in saved.items()}
        else:
            print(f"  [{exp_cfg.exp_id} s={run_seed}] Fitting 5-fold OOF temperature on LabelledSeed...")
            t_cal, oof_stats = fit_oof_temperature(
                seed_obj=seed_obj,
                ds_cfg=ds_cfg,
                exp_cfg=exp_cfg,
                device=device,
                run_seed=run_seed,
                use_amp=use_amp,
            )
            _write_json(oof_path, oof_stats)
            print(
                f"    OOF T={t_cal:.3f} (NLL {oof_stats['oof_nll_before']:.3f} -> "
                f"{oof_stats['oof_nll_after']:.3f}, OOF acc={oof_stats['oof_acc']:.3f})"
            )

    # ---- Round 0: Train from scratch on LabelledSeed ONLY ----
    if resume and r0_meta_path.exists() and (latest_models_path.exists() or r0_cache_file.exists()):
        print(f"  [{exp_cfg.exp_id} s={run_seed}] Round 0 cached/complete, resuming...")
    else:
        t0 = time.time()
        if r0_cache_file.exists() and r0_cache_meta.exists():
            models = _load_models(r0_cache_file, ds_cfg, exp_cfg)
            train_stats = _read_json(r0_cache_meta)
            elapsed = 0.0
            print(f"  [{exp_cfg.exp_id} s={run_seed}] Round 0 reused shared teacher cache.")
        else:
            print(f"  [{exp_cfg.exp_id} s={run_seed}] Training Round 0 (E={exp_cfg.ensemble_size}, L={len(seed_obj.images)})...")
            models, train_stats = train_ensemble(
                seed_obj=seed_obj,
                pseudo_images_u8=None,
                pseudo_targets=None,
                pseudo_weights=None,
                mean=pool.mean,
                std=pool.std,
                num_classes=pool.num_classes,
                ds_cfg=ds_cfg,
                exp_cfg=exp_cfg,
                device=device,
                round_seed=run_seed * 1000,
                use_amp=use_amp,
            )
            _save_models(models, r0_cache_file)
            _write_json(r0_cache_meta, train_stats)
            elapsed = time.time() - t0
            print(f"    Round 0 done in {elapsed:.1f}s (real_loss={train_stats['train_loss_real_tail_mean']:.4f})")

        _save_models(models, latest_models_path)
        _write_json(
            r0_meta_path,
            {
                "round": 0,
                "elapsed_sec": elapsed,
                "train_stats": train_stats,
                "T_cal": t_cal,
                "oof_stats": oof_stats,
                "t_stop": None,
                "stop_reason": None,
                "post_stop_observation": False,
            },
        )
        # Keep a dedicated copy of Round 0 weights for fast post-hoc oracle evaluation
        _save_models(models, exp_dir / "round_00" / "models.pt")

    if exp_cfg.kind == "baseline":
        return exp_dir

    # Restore stopper & previous round state for seamless resume
    stopper = LabelFreeStopper(patience=2)
    last_done = 0
    prev_keep_idx: Optional[torch.Tensor] = None
    prev_preds_all: Optional[torch.Tensor] = None

    for r in range(1, n_rounds + 1):
        rm = exp_dir / f"round_{r:02d}" / "meta.json"
        rp = exp_dir / f"round_{r:02d}" / "probs.npz"
        if resume and rm.exists() and rp.exists():
            meta = _read_json(rm)
            if "stopper_state" in meta:
                stopper = LabelFreeStopper.from_state(meta["stopper_state"])
            npz = np.load(rp)
            prev_keep_idx = torch.from_numpy(npz["keep_idx"]).long()
            prev_preds_all = torch.from_numpy(npz["mean_probs"].astype(np.float32)).argmax(dim=-1)
            last_done = r
        else:
            break

    if last_done == n_rounds:
        print(f"  [{exp_cfg.exp_id} s={run_seed}] All {n_rounds} rounds already complete.")
        return exp_dir

    # Load latest teacher checkpoint from `last_done`
    if (exp_dir / f"round_{last_done:02d}" / "models.pt").exists() and last_done == 0:
        models = _load_models(exp_dir / "round_00" / "models.pt", ds_cfg, exp_cfg)
    else:
        models = _load_models(latest_models_path, ds_cfg, exp_cfg)

    # ---- Self-Training Loop: Rounds (last_done + 1) .. n_rounds ----
    for r in range(last_done + 1, n_rounds + 1):
        t0 = time.time()
        r_dir = exp_dir / f"round_{r:02d}"
        r_dir.mkdir(parents=True, exist_ok=True)

        # 1. GENERATE — predict over FULL unlabelled pool with current teacher ensemble
        t_gen0 = time.time()
        gen = generate_committee_probs(
            models=models,
            pool=pool,
            ds_cfg=ds_cfg,
            tta_views=exp_cfg.tta_views,
            device=device,
            temperature=t_cal,
            batch_size=infer_batch_size,
            use_amp=use_amp,
        )
        gen_sec = time.time() - t_gen0

        # 2. VERIFY — decide which predictions to trust (zero ground truth!)
        filt = filter_predictions(
            gen=gen,
            exp_cfg=exp_cfg,
            num_classes=pool.num_classes,
            prev_keep_idx=prev_keep_idx,
            prev_preds_all=prev_preds_all,
        )

        # Record label-free stopping rule status BEFORE seeing anything else
        already_stopped = stopper.t_stop is not None
        t_stop, stop_reason = stopper.update(r, filt.stats)
        post_stop_obs = bool(already_stopped)

        # 3. COMMIT — keep real labels anchored in every round (except E5 collapse demo)
        keep_idx = filt.keep_idx
        pseudo_imgs = pool.images[keep_idx] if keep_idx.numel() > 0 else None
        pseudo_tgts = filt.keep_targets if keep_idx.numel() > 0 else None
        pseudo_w = filt.keep_weights if keep_idx.numel() > 0 else None
        train_seed_obj = None if exp_cfg.drop_real_after_r0 else seed_obj

        # 4. DISTILL — reinitialize from scratch and train fresh students
        t_tr0 = time.time()
        if train_seed_obj is None and pseudo_imgs is None:
            # E5 edge case: empty accepted pool with real labels dropped -> keep previous models
            train_stats = {"train_loss_real_tail_mean": 0.0, "train_loss_pseudo_tail_mean": 0.0, "total_steps": 0.0, "collapsed_empty_pool": 1.0}
        else:
            models, train_stats = train_ensemble(
                seed_obj=train_seed_obj,
                pseudo_images_u8=pseudo_imgs,
                pseudo_targets=pseudo_tgts,
                pseudo_weights=pseudo_w,
                mean=pool.mean,
                std=pool.std,
                num_classes=pool.num_classes,
                ds_cfg=ds_cfg,
                exp_cfg=exp_cfg,
                device=device,
                round_seed=run_seed * 1000 + r,
                use_amp=use_amp,
            )
        train_sec = time.time() - t_tr0

        elapsed = time.time() - t0
        total_opt_steps = max(1.0, float(train_stats.get("total_steps", 0.0)) * float(exp_cfg.ensemble_size))
        ms_per_step = 1000.0 * train_sec / total_opt_steps
        # Save compact prediction artifact + latest teacher checkpoint
        _save_round_probs(r_dir / "probs.npz", gen.mean_probs, keep_idx, gen.vote_agree, gen.bald_mi, gen.unanimous)
        _save_models(models, latest_models_path)

        meta = {
            "round": r,
            "elapsed_sec": elapsed,
            "gen_sec": gen_sec,
            "train_sec": train_sec,
            "ms_per_step": ms_per_step,
            "train_stats": train_stats,
            "verifier_stats": filt.stats,
            "T_cal": t_cal,
            "t_stop": t_stop,
            "stop_reason": stop_reason,
            "post_stop_observation": post_stop_obs,
            "stopper_state": stopper.to_state(),
        }
        _write_json(r_dir / "meta.json", meta)

        # Save lightweight post-hoc eval snapshot of student predictions on test set?
        # NO test set here! Instead eval_oracle.py uses round_{r}/probs.npz for pseudo-label metrics,
        # and to evaluate test accuracy per round WITHOUT storing 1.2k full model files (3.6 GB!),
        # save ONLY per-round teacher models right before overwriting? Wait:
        # Actually for WRN-16-2 E=5 fp16 state_dict is only ~6.9 MB/round -> 8 rounds = 55 MB/exp ->
        # let's save fp16 weights in round_{r}/models_eval.pt? Even simpler & cleaner: save fp16 state_dicts!
        # That guarantees exact post-hoc evaluation of test acc, macro-F1, test ECE, per-class recall for EVERY round!
        _save_models_fp16(models, r_dir / "models.pt")

        prev_keep_idx = keep_idx
        prev_preds_all = filt.preds_all

        print(
            f"  [{exp_cfg.exp_id} s={run_seed}] R{r}/{n_rounds} | "
            f"kept={filt.stats['accepted_count']} ({100*filt.stats['accepted_frac']:.1f}%) | "
            f"H_pred={filt.stats['pred_entropy_norm']:.3f} | "
            f"MI={filt.stats['mean_bald_mi_all']:.4f} | "
            f"t_stop={t_stop} | gen={gen_sec:.1f}s tr={train_sec:.1f}s ({ms_per_step:.1f}ms/st) tot={elapsed:.1f}s"
        )

    return exp_dir


def _save_models_fp16(models: List[nn.Module], path: Path) -> None:
    """Save compact fp16 state_dicts for post-hoc test-set evaluation (~7 MB per E=5 WRN-16-2)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    packed = []
    for m in models:
        sd = {}
        for k, v in m.state_dict().items():
            if v.is_floating_point():
                sd[k] = v.detach().cpu().half()
            else:
                sd[k] = v.detach().cpu()
        packed.append(sd)
    torch.save(packed, path)
