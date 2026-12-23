"""Committee prediction generator and pluggable trust() verifiers.

All functions in this module operate strictly on label-free unlabelled images and
model predictions. Zero withheld ground truth ever enters this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs import DatasetConfig, ExperimentConfig
from data import UnlabelledPool, make_tta_views, normalize_batch_tensor

EPS = 1e-8


@dataclass
class GenerationOutput:
    """Outputs of Step 1 (GENERATE), memory-efficient float32 arrays on CPU."""

    mean_probs: torch.Tensor    # float32 [N_U, K] averaged over E x M views
    vote_agree: torch.Tensor    # float32 [N_U] fraction of E x M views agreeing on plurality class
    bald_mi: torch.Tensor       # float32 [N_U] H(p_bar) - mean_{e,m} H(p_{e,m})
    unanimous: torch.Tensor     # bool [N_U] whether all E members (post-TTA) agree on argmax
    mean_max_prob: float
    mean_margin: float
    mean_entropy: float
    mean_bald_mi: float
    mean_vote_agree: float


@dataclass
class FilterResult:
    """Outputs of Step 2 (VERIFY), strictly derived from model-visible signals."""

    keep_idx: torch.Tensor          # int64 [N_keep] local indices into UnlabelledPool
    keep_targets: torch.Tensor      # float32 [N_keep, K] soft or one-hot targets
    keep_weights: torch.Tensor      # float32 [N_keep] reliability weights (mean ~ 1.0)
    preds_all: torch.Tensor         # int64 [N_U] argmax predicted class for every unlabelled item
    scores_all: torch.Tensor        # float32 [N_U] verifier score (max_prob or margin)
    per_class_thresholds: List[float]
    stats: Dict[str, object]


def _entropy(probs: torch.Tensor, dim: int = -1) -> torch.Tensor:
    p = probs.clamp_min(EPS)
    return -(p * p.log()).sum(dim=dim)


@torch.no_grad()
def generate_committee_probs(
    models: List[nn.Module],
    pool: UnlabelledPool,
    ds_cfg: DatasetConfig,
    tta_views: int,
    device: torch.device,
    temperature: float = 1.0,
    batch_size: int = 1024,
    use_amp: bool = True,
) -> GenerationOutput:
    """Step 1 (GENERATE): Stream through UnlabelledPool across E models x M TTA views.

    Accumulates probabilities, entropy, and votes in float32 without materializing
    the full [E, M, N_U, K] tensor. Keeps uint8 pool resident in GPU VRAM when small.
    """
    n = len(pool.images)
    k = pool.num_classes
    e_count = len(models)
    total_passes = e_count * tta_views

    mean_probs = torch.zeros((n, k), dtype=torch.float32)
    sum_entropy = torch.zeros((n,), dtype=torch.float32)
    vote_counts = torch.zeros((n, k), dtype=torch.float32)
    member_preds_ref = None
    unanimous = torch.ones((n,), dtype=torch.bool)

    amp_enabled = use_amp and device.type == "cuda"
    t_inv = 1.0 / max(float(temperature), 1e-4)

    pool_bytes = pool.images.numel() * pool.images.element_size()
    pool_on_gpu = device.type == "cuda" and pool_bytes < 256 * 1024 * 1024
    images_src = pool.images.to(device) if pool_on_gpu else pool.images
    mean_t = torch.tensor(pool.mean, device=device, dtype=torch.float32).view(1, -1, 1, 1)
    std_t = torch.tensor(pool.std, device=device, dtype=torch.float32).view(1, -1, 1, 1)

    for model in models:
        model.eval()
        model.to(device)
        member_probs = torch.zeros((n, k), dtype=torch.float32)

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            x_u8 = images_src[start:end] if pool_on_gpu else images_src[start:end].to(device, non_blocking=True)
            x_norm = ((x_u8.float() / 255.0) - mean_t) / std_t
            views = make_tta_views(x_norm, n_views=tta_views, shift=ds_cfg.tta_shift)

            batch_sum_p = torch.zeros((end - start, k), device=device, dtype=torch.float32)
            batch_sum_h = torch.zeros((end - start,), device=device, dtype=torch.float32)
            batch_votes = torch.zeros((end - start, k), device=device, dtype=torch.float32)

            for v in views:
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                    logits = model(v)
                probs = F.softmax(logits.float() * t_inv, dim=-1)
                batch_sum_p.add_(probs)
                batch_sum_h.add_(_entropy(probs, dim=-1))
                top1 = probs.argmax(dim=-1)
                batch_votes.scatter_add_(
                    1, top1.unsqueeze(1), torch.ones((end - start, 1), device=device, dtype=torch.float32)
                )

            member_probs[start:end] = (batch_sum_p / float(tta_views)).cpu()
            sum_entropy[start:end].add_(batch_sum_h.cpu())
            vote_counts[start:end].add_(batch_votes.cpu())

        mean_probs.add_(member_probs, alpha=1.0 / float(e_count))
        m_pred = member_probs.argmax(dim=-1)
        if member_preds_ref is None:
            member_preds_ref = m_pred
        else:
            unanimous.logical_and_(m_pred == member_preds_ref)

    mean_h_bar = _entropy(mean_probs, dim=-1)
    mean_h_indiv = sum_entropy / float(total_passes)
    bald_mi = (mean_h_bar - mean_h_indiv).clamp_min(0.0)
    vote_agree = vote_counts.max(dim=-1).values / float(total_passes)

    top2 = mean_probs.topk(2, dim=-1).values
    margins = top2[:, 0] - top2[:, 1]
    max_probs = top2[:, 0]

    return GenerationOutput(
        mean_probs=mean_probs,
        vote_agree=vote_agree,
        bald_mi=bald_mi,
        unanimous=unanimous,
        mean_max_prob=float(max_probs.mean().item()),
        mean_margin=float(margins.mean().item()),
        mean_entropy=float(mean_h_bar.mean().item()),
        mean_bald_mi=float(bald_mi.mean().item()),
        mean_vote_agree=float(vote_agree.mean().item()),
    )


def normalized_class_entropy(counts: List[int] | np.ndarray, num_classes: int) -> float:
    arr = np.asarray(counts, dtype=np.float64)
    total = arr.sum()
    if total <= 0.0:
        return 0.0
    p = arr / total
    p = p[p > 0.0]
    h = -float((p * np.log(p)).sum())
    return h / float(np.log(num_classes))


def gini_coefficient(counts: List[int] | np.ndarray) -> float:
    arr = np.asarray(counts, dtype=np.float64)
    total = arr.sum()
    if total <= 0.0:
        return 0.0
    sorted_a = np.sort(arr)
    n = len(sorted_a)
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * sorted_a)) / (n * total) - (n + 1.0) / n)


def filter_predictions(
    gen: GenerationOutput,
    exp_cfg: ExperimentConfig,
    num_classes: int,
    prev_keep_idx: torch.Tensor | None = None,
    prev_preds_all: torch.Tensor | None = None,
) -> FilterResult:
    """Step 2 (VERIFY): Apply pluggable trust() rule using zero ground truth."""
    probs = gen.mean_probs
    n = probs.shape[0]
    top2 = probs.topk(2, dim=-1)
    max_prob = top2.values[:, 0]
    margin = top2.values[:, 0] - top2.values[:, 1]
    preds = top2.indices[:, 0]

    if exp_cfg.verifier == "max_prob":
        scores = max_prob
        per_class_tau = [float(exp_cfg.threshold)] * num_classes
        accept_mask = scores >= exp_cfg.threshold
    elif exp_cfg.verifier == "margin":
        scores = margin
        per_class_tau = [float(exp_cfg.threshold)] * num_classes
        accept_mask = scores >= exp_cfg.threshold
    elif exp_cfg.verifier == "cpl_margin":
        # FlexMatch-style Curriculum Pseudo-Labeling (Zhang et al., NeurIPS 2021)
        # Counts ONLY predictions passing the FIXED base threshold so lowering tau_c
        # cannot artificially self-inflate beta_c in the same step.
        scores = margin
        base_mask = scores >= exp_cfg.threshold
        base_counts = torch.bincount(preds[base_mask], minlength=num_classes).float()
        max_count = float(base_counts.max().item())
        if max_count <= 0.0:
            per_class_tau = [float(exp_cfg.threshold)] * num_classes
        else:
            betas = base_counts / max_count
            tau_t = (betas / (2.0 - betas)) * float(exp_cfg.threshold)
            tau_t = tau_t.clamp_min(float(exp_cfg.cpl_floor))
            per_class_tau = [float(v) for v in tau_t.tolist()]
        tau_tensor = torch.tensor(per_class_tau, dtype=torch.float32)
        accept_mask = scores >= tau_tensor[preds]
    else:
        raise ValueError(f"Unknown verifier: {exp_cfg.verifier!r}")

    keep_idx = torch.nonzero(accept_mask, as_tuple=False).squeeze(1).long()
    n_keep = int(keep_idx.numel())

    if n_keep == 0:
        keep_targets = torch.zeros((0, num_classes), dtype=torch.float32)
        keep_weights = torch.zeros((0,), dtype=torch.float32)
    else:
        if exp_cfg.target_mode == "hard":
            keep_targets = F.one_hot(preds[keep_idx], num_classes=num_classes).float()
        elif exp_cfg.target_mode == "soft":
            keep_targets = probs[keep_idx].clone()
        else:
            raise ValueError(f"Unknown target_mode: {exp_cfg.target_mode!r}")

        if exp_cfg.weight_mode == "uniform":
            keep_weights = torch.ones((n_keep,), dtype=torch.float32)
        elif exp_cfg.weight_mode == "margin":
            raw_w = margin[keep_idx].clamp_min(0.05)
            # Normalize to mean 1.0 so effective lambda_u stays stable across thresholds
            keep_weights = raw_w / raw_w.mean().clamp_min(EPS)
        else:
            raise ValueError(f"Unknown weight_mode: {exp_cfg.weight_mode!r}")

    pred_counts = torch.bincount(preds[keep_idx], minlength=num_classes).tolist() if n_keep > 0 else [0] * num_classes
    all_pred_counts = torch.bincount(preds, minlength=num_classes).tolist()

    # Label-free churn on previously accepted examples
    churn = None
    if prev_keep_idx is not None and prev_preds_all is not None and prev_keep_idx.numel() > 0:
        changed = (preds[prev_keep_idx] != prev_preds_all[prev_keep_idx]).float().mean().item()
        churn = float(changed)

    stats: Dict[str, object] = {
        "accepted_count": n_keep,
        "accepted_frac": float(n_keep) / float(n),
        "pred_class_counts": [int(c) for c in pred_counts],
        "all_pred_class_counts": [int(c) for c in all_pred_counts],
        "pred_entropy_norm": normalized_class_entropy(pred_counts, num_classes),
        "pred_gini": gini_coefficient(pred_counts),
        "per_class_thresholds": per_class_tau,
        "mean_max_prob_all": gen.mean_max_prob,
        "mean_margin_all": gen.mean_margin,
        "mean_entropy_all": gen.mean_entropy,
        "mean_bald_mi_all": gen.mean_bald_mi,
        "mean_vote_agree_all": gen.mean_vote_agree,
        "mean_max_prob_accepted": float(max_prob[keep_idx].mean().item()) if n_keep > 0 else 0.0,
        "mean_margin_accepted": float(margin[keep_idx].mean().item()) if n_keep > 0 else 0.0,
        "mean_bald_mi_accepted": float(gen.bald_mi[keep_idx].mean().item()) if n_keep > 0 else 0.0,
        "mean_vote_agree_accepted": float(gen.vote_agree[keep_idx].mean().item()) if n_keep > 0 else 0.0,
        "unanimous_frac_accepted": float(gen.unanimous[keep_idx].float().mean().item()) if n_keep > 0 else 0.0,
        "churn_on_prev_accepted": churn,
    }

    return FilterResult(
        keep_idx=keep_idx,
        keep_targets=keep_targets,
        keep_weights=keep_weights,
        preds_all=preds,
        scores_all=scores,
        per_class_thresholds=per_class_tau,
        stats=stats,
    )
