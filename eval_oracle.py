"""POST-HOC ONLY oracle evaluation and isolated control runners (E3, E3b).

QUARANTINE RULE:
This module is the ONLY place where withheld unlabelled-pool ground truth (`y_U`)
and test-set labels (`y_test`) are loaded for measurement. Nothing returned by
`evaluate_experiment_dir()` ever feeds back into training, thresholding, or stopping.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs import DatasetConfig, ExperimentConfig
from data import (
    LabelledSeed,
    load_split_only_for_oracle,
    make_tta_views,
    normalize_batch_tensor,
)
from model import build_model
from train import train_ensemble
from verifiers import gini_coefficient, normalized_class_entropy


def _read_json(path: Path) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, data: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(path)


def _load_models_any_dtype(path: Path, ds_cfg: DatasetConfig) -> List[nn.Module]:
    states = torch.load(path, map_location="cpu", weights_only=True)
    models = []
    for sd in states:
        sd_f32 = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
        m = build_model(ds_cfg.arch, ds_cfg.in_channels, ds_cfg.num_classes, ds_cfg.drop_rate)
        m.load_state_dict(sd_f32)
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def predict_test_probs(
    models: List[nn.Module],
    x_test_u8: torch.Tensor,
    mean: Tuple[float, ...],
    std: Tuple[float, ...],
    ds_cfg: DatasetConfig,
    tta_views: int,
    temperature: float,
    device: torch.device,
    batch_size: int = 512,
    use_amp: bool = True,
) -> np.ndarray:
    """Compute ensemble test-set probabilities [N_test, K] strictly for evaluation."""
    n = len(x_test_u8)
    k = ds_cfg.num_classes
    e_count = len(models)
    sum_probs = torch.zeros((n, k), dtype=torch.float32)
    amp_enabled = use_amp and device.type == "cuda"
    t_inv = 1.0 / max(float(temperature), 1e-4)

    for model in models:
        model.eval().to(device)
        m_probs = torch.zeros((n, k), dtype=torch.float32)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            x_u8 = x_test_u8[start:end].to(device, non_blocking=True)
            x_norm = normalize_batch_tensor(x_u8, mean, std)
            views = make_tta_views(x_norm, n_views=tta_views, shift=ds_cfg.tta_shift)
            b_sum = torch.zeros((end - start, k), device=device, dtype=torch.float32)
            for v in views:
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                    logits = model(v)
                b_sum.add_(F.softmax(logits.float() * t_inv, dim=-1))
            m_probs[start:end] = (b_sum / float(tta_views)).cpu()
        sum_probs.add_(m_probs, alpha=1.0 / float(e_count))

    return sum_probs.numpy()


def compute_ece(
    probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15
) -> Tuple[float, List[float], List[float], List[int]]:
    """Expected Calibration Error + per-bin reliability stats."""
    conf = probs.max(axis=-1)
    pred = probs.argmax(axis=-1)
    correct = (pred == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_confs: List[float] = []
    bin_accs: List[float] = []
    bin_counts: List[int] = []
    n = max(1, len(y_true))

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        cnt = int(mask.sum())
        bin_counts.append(cnt)
        if cnt == 0:
            bin_confs.append(0.0)
            bin_accs.append(0.0)
        else:
            mc = float(conf[mask].mean())
            ma = float(correct[mask].mean())
            bin_confs.append(mc)
            bin_accs.append(ma)
            ece += (cnt / n) * abs(ma - mc)
    return float(ece), bin_confs, bin_accs, bin_counts


def compute_nll(probs: np.ndarray, y_true: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y_true)), y_true], 1e-8, 1.0)
    return float(-np.log(p).mean())


def compute_confusion_metrics(
    preds: np.ndarray, y_true: np.ndarray, num_classes: int
) -> Dict[str, object]:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, preds), 1)
    total = cm.sum()
    overall_acc = float(np.trace(cm) / total) if total > 0 else 0.0

    recalls = []
    precisions = []
    f1s = []
    for c in range(num_classes):
        tp = float(cm[c, c])
        row = float(cm[c].sum())
        col = float(cm[:, c].sum())
        rec = tp / row if row > 0 else 0.0
        prec = tp / col if col > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        recalls.append(rec)
        precisions.append(prec)
        f1s.append(f1)

    return {
        "accuracy": overall_acc,
        "macro_f1": float(np.mean(f1s)),
        "per_class_recall": recalls,
        "per_class_precision": precisions,
        "per_class_f1": f1s,
        "confusion_matrix": cm.tolist(),
    }


def _top_confusions(
    y_true: np.ndarray, preds: np.ndarray, class_names: Tuple[str, ...], top_k: int = 5
) -> List[Dict[str, object]]:
    wrong = y_true != preds
    if not np.any(wrong):
        return []
    pairs: Dict[Tuple[int, int], int] = {}
    for t, p in zip(y_true[wrong].tolist(), preds[wrong].tolist()):
        pairs[(t, p)] = pairs.get((t, p), 0) + 1
    ranked = sorted(pairs.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [
        {"true": class_names[t], "pred": class_names[p], "true_id": t, "pred_id": p, "count": cnt}
        for (t, p), cnt in ranked
    ]


def evaluate_experiment_dir(
    ds_cfg: DatasetConfig,
    exp_cfg: ExperimentConfig,
    run_seed: int,
    data_dir: Path,
    out_dir: Path,
    device: torch.device,
    use_amp: bool = True,
    prune_models: bool = False,
) -> Path:
    """Post-hoc evaluation of every completed round for one (exp, seed)."""
    if exp_cfg.alias_of is not None:
        return out_dir / ds_cfg.name / exp_cfg.alias_of / f"seed_{run_seed}" / "oracle_eval.json"

    exp_dir = out_dir / ds_cfg.name / exp_cfg.exp_id / f"seed_{run_seed}"
    if not exp_dir.exists():
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")

    if exp_cfg.kind in ("oracle_control", "unfiltered_control"):
        # Controls store their own eval json during control run
        return exp_dir / "oracle_eval.json"

    _x_u, y_u_t, x_test, y_test_t, mean, std = load_split_only_for_oracle(ds_cfg, data_dir, run_seed)
    y_u = y_u_t.numpy()
    y_test = y_test_t.numpy()

    round_dirs = sorted(p for p in exp_dir.iterdir() if p.is_dir() and p.name.startswith("round_"))
    rounds_report: List[Dict[str, object]] = []
    prev_keep: Optional[np.ndarray] = None
    prev_preds_all: Optional[np.ndarray] = None
    prev_max_prob: Optional[np.ndarray] = None

    for r_dir in round_dirs:
        meta = _read_json(r_dir / "meta.json")
        r = int(meta["round"])
        t_cal = float(meta.get("T_cal", 1.0))

        # Test-set metrics from saved model checkpoint (or cached test_probs.npz)
        test_probs_path = r_dir / "test_probs.npz"
        models_path = r_dir / "models.pt"
        if test_probs_path.exists():
            test_probs = np.load(test_probs_path)["test_probs"].astype(np.float32)
        elif models_path.exists():
            models = _load_models_any_dtype(models_path, ds_cfg)
            test_probs = predict_test_probs(
                models=models,
                x_test_u8=x_test,
                mean=mean,
                std=std,
                ds_cfg=ds_cfg,
                tta_views=exp_cfg.tta_views,
                temperature=t_cal,
                device=device,
                use_amp=use_amp,
            )
            np.savez_compressed(test_probs_path, test_probs=test_probs.astype(np.float16))
            if prune_models and r > 0:
                models_path.unlink(missing_ok=True)
        else:
            raise FileNotFoundError(f"Neither models.pt nor test_probs.npz found in {r_dir}")

        test_preds = test_probs.argmax(axis=-1)
        test_cm = compute_confusion_metrics(test_preds, y_test, ds_cfg.num_classes)
        test_ece, _, _, _ = compute_ece(test_probs, y_test, n_bins=15)
        test_nll = compute_nll(test_probs, y_test)

        entry: Dict[str, object] = {
            "round": r,
            "t_stop": meta.get("t_stop"),
            "stop_reason": meta.get("stop_reason"),
            "post_stop_observation": meta.get("post_stop_observation", False),
            "elapsed_sec": meta.get("elapsed_sec", 0.0),
            "T_cal": t_cal,
            "test_acc": test_cm["accuracy"],
            "test_macro_f1": test_cm["macro_f1"],
            "test_per_class_recall": test_cm["per_class_recall"],
            "test_per_class_f1": test_cm["per_class_f1"],
            "test_ece": test_ece,
            "test_nll": test_nll,
        }

        probs_path = r_dir / "probs.npz"
        if probs_path.exists():
            npz = np.load(probs_path)
            p_all = npz["mean_probs"].astype(np.float32)
            keep_idx = npz["keep_idx"].astype(np.int64)
            preds_all = p_all.argmax(axis=-1)

            part_sorted = np.sort(p_all, axis=-1)
            max_prob = part_sorted[:, -1]
            margin = part_sorted[:, -1] - part_sorted[:, -2]

            raw_u_acc = float((preds_all == y_u).mean())
            u_ece, u_bin_c, u_bin_a, u_bin_n = compute_ece(p_all, y_u, n_bins=15)
            n_keep = int(len(keep_idx))

            if n_keep > 0:
                p_keep = p_all[keep_idx]
                preds_keep = preds_all[keep_idx]
                y_keep = y_u[keep_idx]
                pseudo_acc = float((preds_keep == y_keep).mean())
                gap = pseudo_acc - raw_u_acc
                true_counts = np.bincount(y_keep, minlength=ds_cfg.num_classes).tolist()
                pred_counts = np.bincount(preds_keep, minlength=ds_cfg.num_classes).tolist()
                wrong_mask = preds_keep != y_keep
                wrong_count = int(wrong_mask.sum())
                wrong_mean_max_p = float(max_prob[keep_idx][wrong_mask].mean()) if wrong_count > 0 else 0.0
                wrong_mean_margin = float(margin[keep_idx][wrong_mask].mean()) if wrong_count > 0 else 0.0
                top_conf = _top_confusions(y_keep, preds_keep, ds_cfg.class_names, top_k=5)
            else:
                pseudo_acc = float("nan")
                gap = float("nan")
                true_counts = [0] * ds_cfg.num_classes
                pred_counts = [0] * ds_cfg.num_classes
                wrong_count = 0
                wrong_mean_max_p = 0.0
                wrong_mean_margin = 0.0
                top_conf = []

            # Confirmation bias tracking: stickiness & confidence delta on previous round's wrong labels
            error_stickiness = None
            sticky_conf_delta = None
            sticky_count = 0
            if prev_keep is not None and prev_preds_all is not None and prev_max_prob is not None and len(prev_keep) > 0:
                prev_wrong = prev_keep[prev_preds_all[prev_keep] != y_u[prev_keep]]
                if len(prev_wrong) > 0:
                    curr_mask = np.zeros(len(y_u), dtype=bool)
                    curr_mask[keep_idx] = True
                    sticky = prev_wrong[curr_mask[prev_wrong] & (preds_all[prev_wrong] == prev_preds_all[prev_wrong])]
                    sticky_count = int(len(sticky))
                    error_stickiness = float(sticky_count) / float(len(prev_wrong))
                    if sticky_count > 0:
                        sticky_conf_delta = float((max_prob[sticky] - prev_max_prob[sticky]).mean())

            v_stats = meta.get("verifier_stats", {})
            entry.update(
                {
                    "accepted_count": n_keep,
                    "accepted_frac": float(n_keep) / float(len(y_u)),
                    "unlabelled_raw_acc": raw_u_acc,
                    "pseudo_label_acc": None if np.isnan(pseudo_acc) else pseudo_acc,
                    "gv_gap": None if np.isnan(gap) else gap,
                    "unlabelled_ece": u_ece,
                    "unlabelled_rel_bins": {"conf": u_bin_c, "acc": u_bin_a, "count": u_bin_n},
                    "true_class_counts": [int(c) for c in true_counts],
                    "pred_class_counts": [int(c) for c in pred_counts],
                    "true_entropy_norm": normalized_class_entropy(true_counts, ds_cfg.num_classes),
                    "pred_entropy_norm": normalized_class_entropy(pred_counts, ds_cfg.num_classes),
                    "true_gini": gini_coefficient(true_counts),
                    "pred_gini": gini_coefficient(pred_counts),
                    "wrong_accepted_count": wrong_count,
                    "wrong_mean_max_prob": wrong_mean_max_p,
                    "wrong_mean_margin": wrong_mean_margin,
                    "error_stickiness": error_stickiness,
                    "sticky_error_count": sticky_count,
                    "sticky_conf_delta": sticky_conf_delta,
                    "top_confusions": top_conf,
                    "per_class_thresholds": v_stats.get("per_class_thresholds"),
                    "mean_bald_mi_all": v_stats.get("mean_bald_mi_all"),
                    "mean_vote_agree_accepted": v_stats.get("mean_vote_agree_accepted"),
                    "unanimous_frac_accepted": v_stats.get("unanimous_frac_accepted"),
                    "churn_on_prev_accepted": v_stats.get("churn_on_prev_accepted"),
                }
            )

            prev_keep = keep_idx
            prev_preds_all = preds_all
            prev_max_prob = max_prob

        rounds_report.append(entry)

    out_json = exp_dir / "oracle_eval.json"
    _write_json(
        out_json,
        {
            "dataset": ds_cfg.name,
            "exp_id": exp_cfg.exp_id,
            "description": exp_cfg.description,
            "run_seed": run_seed,
            "n_unlabelled": int(len(y_u)),
            "n_test": int(len(y_test)),
            "rounds": rounds_report,
        },
    )
    print(f"  [eval {exp_cfg.exp_id} s={run_seed}] Evaluated {len(rounds_report)} rounds -> {out_json.name}")
    return out_json


def run_control_experiment(
    seed_obj: LabelledSeed,
    ds_cfg: DatasetConfig,
    exp_cfg: ExperimentConfig,
    run_seed: int,
    data_dir: Path,
    out_dir: Path,
    device: torch.device,
    use_amp: bool = True,
    resume: bool = True,
) -> Path:
    """Isolated runner for E3 (matched-size random REAL labels) and E3b (unfiltered pseudo-labels).

    Reads ONLY the accepted count k_t (and for E3b, the teacher probs_all) from `exp_cfg.match_exp`.
    Never modifies or influences any self-training experiment.
    """
    ref_dir = out_dir / ds_cfg.name / exp_cfg.match_exp / f"seed_{run_seed}"
    if not ref_dir.exists():
        raise FileNotFoundError(
            f"Control {exp_cfg.exp_id} requires reference run {exp_cfg.match_exp} at {ref_dir}"
        )

    exp_dir = out_dir / ds_cfg.name / exp_cfg.exp_id / f"seed_{run_seed}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    out_json = exp_dir / "oracle_eval.json"
    if resume and out_json.exists():
        print(f"  [{exp_cfg.exp_id} s={run_seed}] Control already complete, skipping.")
        return out_json

    x_u, y_u_t, x_test, y_test_t, mean, std = load_split_only_for_oracle(ds_cfg, data_dir, run_seed)
    y_u = y_u_t.numpy()
    y_test = y_test_t.numpy()

    # Discover matched rounds & frozen t_stop strictly from reference meta.json
    ref_rounds = sorted(p for p in ref_dir.iterdir() if p.is_dir() and p.name.startswith("round_"))
    t_stop_ref = None
    ref_counts: Dict[int, int] = {}
    for rd in ref_rounds:
        m = _read_json(rd / "meta.json")
        r = int(m["round"])
        if r == 0:
            continue
        if t_stop_ref is None and m.get("t_stop") is not None:
            t_stop_ref = int(m["t_stop"])
        ref_counts[r] = int(m["verifier_stats"]["accepted_count"])

    last_r = max(ref_counts.keys()) if ref_counts else 0
    if exp_cfg.kind == "oracle_control":
        target_rounds = sorted({r for r in exp_cfg.control_rounds if r in ref_counts} | ({t_stop_ref} if t_stop_ref in ref_counts else set()) | ({last_r} if last_r > 0 else set()))
    else:
        # E3b unfiltered pseudo-label control matches t_stop (or final round if never stopped)
        chosen = t_stop_ref if (t_stop_ref in ref_counts) else last_r
        target_rounds = [chosen] if chosen > 0 else []

    rng = np.random.default_rng(run_seed + 314159)
    results: List[Dict[str, object]] = []

    for r in target_rounds:
        k_t = ref_counts[r]
        if k_t <= 0:
            continue
        t0 = time.time()
        idx_np = rng.choice(len(x_u), size=min(k_t, len(x_u)), replace=False)
        idx_t = torch.from_numpy(idx_np).long()

        if exp_cfg.kind == "oracle_control":
            # Random REAL labels — uniform supervised single-stream oracle upper bound (Slide 18)
            extra_imgs = x_u[idx_t]
            extra_tgts = F.one_hot(y_u_t[idx_t], num_classes=ds_cfg.num_classes).float()
            extra_w = torch.ones((len(idx_t),), dtype=torch.float32)
            models, tr_stats = train_ensemble(
                seed_obj=seed_obj,
                pseudo_images_u8=extra_imgs,
                pseudo_targets=extra_tgts,
                pseudo_weights=extra_w,
                mean=mean,
                std=std,
                num_classes=ds_cfg.num_classes,
                ds_cfg=ds_cfg,
                exp_cfg=exp_cfg,
                device=device,
                round_seed=run_seed * 2000 + r,
                use_amp=use_amp,
                uniform_single_stream=True,
            )
            label_acc = 1.0
        else:
            # E3b: random UNFILTERED soft predictions from E2+ teacher pool at round r
            probs_all = np.load(ref_dir / f"round_{r:02d}" / "probs.npz")["mean_probs"].astype(np.float32)
            p_sub = probs_all[idx_np]
            preds_sub = p_sub.argmax(axis=-1)
            label_acc = float((preds_sub == y_u[idx_np]).mean())
            extra_imgs = x_u[idx_t]
            extra_tgts = torch.from_numpy(p_sub).float()
            extra_w = torch.ones((len(idx_t),), dtype=torch.float32)
            models, tr_stats = train_ensemble(
                seed_obj=seed_obj,
                pseudo_images_u8=extra_imgs,
                pseudo_targets=extra_tgts,
                pseudo_weights=extra_w,
                mean=mean,
                std=std,
                num_classes=ds_cfg.num_classes,
                ds_cfg=ds_cfg,
                exp_cfg=exp_cfg,
                device=device,
                round_seed=run_seed * 3000 + r,
                use_amp=use_amp,
                uniform_single_stream=False,
            )

        test_probs = predict_test_probs(
            models=models,
            x_test_u8=x_test,
            mean=mean,
            std=std,
            ds_cfg=ds_cfg,
            tta_views=exp_cfg.tta_views,
            temperature=1.0,
            device=device,
            use_amp=use_amp,
        )
        cm = compute_confusion_metrics(test_probs.argmax(axis=-1), y_test, ds_cfg.num_classes)
        test_ece, _, _, _ = compute_ece(test_probs, y_test, n_bins=15)
        elapsed = time.time() - t0
        results.append(
            {
                "round": r,
                "is_t_stop_match": bool(t_stop_ref is not None and r == t_stop_ref),
                "matched_k": int(len(idx_t)),
                "extra_label_acc": label_acc,
                "test_acc": cm["accuracy"],
                "test_macro_f1": cm["macro_f1"],
                "test_per_class_recall": cm["per_class_recall"],
                "test_ece": test_ece,
                "elapsed_sec": elapsed,
                "train_stats": tr_stats,
            }
        )
        print(
            f"  [{exp_cfg.exp_id} s={run_seed}] matched R{r} (k={len(idx_t)}, "
            f"lbl_acc={label_acc:.3f}) -> test_acc={cm['accuracy']:.4f}, "
            f"macro_f1={cm['macro_f1']:.4f} ({elapsed:.1f}s)"
        )

    _write_json(
        out_json,
        {
            "dataset": ds_cfg.name,
            "exp_id": exp_cfg.exp_id,
            "description": exp_cfg.description,
            "run_seed": run_seed,
            "match_exp": exp_cfg.match_exp,
            "ref_t_stop": t_stop_ref,
            "rounds": results,
        },
    )
    return out_json
