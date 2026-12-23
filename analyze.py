"""3-seed aggregation, summary tables, and publication-quality matplotlib figures.

Reads strictly from post-hoc `oracle_eval.json` files produced by `eval_oracle.py`.
Every number reports mean +/- std and [min, max] across available seeds.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from configs import DATASET_PRESETS, SEEDS, build_experiments

# Colorblind-friendly editorial palette echoing the Teaching Itself deck
PALETTE = {
    "E0": "#5A5854",
    "E1": "#C83E2B",
    "E2a": "#D97A2B",
    "E2b": "#8E6BBF",
    "E2-noMix": "#4C7EA8",
    "E2": "#1D6F57",
    "E2+": "#0B4F3E",
    "E2+oofT": "#2CA58D",
    "E3": "#222222",
    "E3b": "#9E8F7B",
    "E4_tau005": "#C83E2B",
    "E4_tau050": "#1D6F57",
    "E4_tau090": "#3B6FB6",
    "E5": "#B22222",
}


def _style_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FAF9F6",
            "axes.facecolor": "#FAF9F6",
            "axes.edgecolor": "#CCCCCC",
            "axes.grid": True,
            "grid.color": "#E6E3DC",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": True,
            "legend.facecolor": "#FAF9F6",
            "legend.edgecolor": "#DDDDDD",
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


def _load_exp_seeds(
    out_dir: Path, dataset: str, exp_id: str, seeds: Tuple[int, ...] = SEEDS
) -> List[Dict[str, object]]:
    reg = build_experiments()
    actual_id = reg[exp_id].alias_of if (exp_id in reg and reg[exp_id].alias_of) else exp_id
    loaded = []
    for s in seeds:
        p = out_dir / dataset / actual_id / f"seed_{s}" / "oracle_eval.json"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                loaded.append(json.load(f))
    return loaded


def _agg(vals: List[float]) -> Tuple[float, float, float, float]:
    clean = [v for v in vals if v is not None and not np.isnan(v)]
    if not clean:
        return (float("nan"), float("nan"), float("nan"), float("nan"))
    arr = np.asarray(clean, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0)), float(arr.min()), float(arr.max())


def _round_series(
    seed_docs: List[Dict[str, object]], metric: str
) -> Tuple[List[int], np.ndarray, np.ndarray, np.ndarray]:
    """Return (rounds, mean, std, per_seed_matrix [S, R])."""
    if not seed_docs:
        return [], np.array([]), np.array([]), np.array([])
    all_rounds = sorted(
        {int(rd["round"]) for d in seed_docs for rd in d["rounds"] if rd.get(metric) is not None}
    )
    if not all_rounds:
        return [], np.array([]), np.array([]), np.array([])
    mat = np.full((len(seed_docs), len(all_rounds)), np.nan, dtype=np.float64)
    r_pos = {r: i for i, r in enumerate(all_rounds)}
    for si, d in enumerate(seed_docs):
        for rd in d["rounds"]:
            val = rd.get(metric)
            if val is not None and int(rd["round"]) in r_pos:
                mat[si, r_pos[int(rd["round"])]] = float(val)
    mean = np.nanmean(mat, axis=0)
    std = np.nanstd(mat, axis=0)
    return all_rounds, mean, std, mat


def _plot_with_band(
    ax: plt.Axes,
    xs: List[int],
    mean: np.ndarray,
    std: np.ndarray,
    color: str,
    label: str,
    ls: str = "-",
    marker: str = "o",
    scale: float = 100.0,
) -> None:
    if len(xs) == 0:
        return
    y = mean * scale
    s = std * scale
    ax.plot(xs, y, color=color, linestyle=ls, marker=marker, markersize=4.5, linewidth=2.0, label=label)
    ax.fill_between(xs, y - s, y + s, color=color, alpha=0.14)


def _median_t_stop(seed_docs: List[Dict[str, object]]) -> Optional[int]:
    ts = []
    for d in seed_docs:
        t_val = None
        for rd in d["rounds"]:
            if rd.get("t_stop") is not None:
                t_val = int(rd["t_stop"])
                break
        if t_val is not None:
            ts.append(t_val)
    return int(round(np.median(ts))) if ts else None


def _pick_summary_round(doc: Dict[str, object], prefer_t_stop: bool = True) -> Dict[str, object]:
    rds = doc["rounds"]
    if not rds:
        return {}
    if prefer_t_stop:
        for rd in rds:
            t_s = rd.get("t_stop")
            if t_s is not None and int(rd["round"]) == int(t_s):
                return rd
            if rd.get("is_t_stop_match"):
                return rd
    return max(rds, key=lambda x: int(x["round"]))


def _fmt_pct(vals: List[float]) -> str:
    m, s, lo, hi = _agg(vals)
    if np.isnan(m):
        return "—"
    return f"{100*m:.2f} ± {100*s:.2f}% [{100*lo:.1f}, {100*hi:.1f}]"


def _fmt_num(vals: List[float], digits: int = 3) -> str:
    m, s, lo, hi = _agg(vals)
    if np.isnan(m):
        return "—"
    return f"{m:.{digits}f} ± {s:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def generate_all_reports(
    out_dir: Path,
    dataset: str,
    seeds: Tuple[int, ...] = SEEDS,
) -> Path:
    """Create all summary tables & publication-ready PNG figures for one dataset."""
    _style_matplotlib()
    ds_cfg = DATASET_PRESETS[dataset]
    fig_dir = out_dir / dataset / "analysis"
    fig_dir.mkdir(parents=True, exist_ok=True)

    reg = build_experiments()
    data_map: Dict[str, List[Dict[str, object]]] = {}
    for eid in reg:
        docs = _load_exp_seeds(out_dir, dataset, eid, seeds)
        if docs:
            data_map[eid] = docs

    if not data_map:
        raise FileNotFoundError(f"No oracle_eval.json files found under {out_dir / dataset}")

    # ---------------- Figure 1: Dual Learning Curves (Slide 16) ----------------
    compare_ids = [e for e in ("E1", "E2", "E2+") if e in data_map]
    if compare_ids:
        fig, axes = plt.subplots(1, len(compare_ids), figsize=(5.2 * len(compare_ids), 4.4), sharey=True)
        if len(compare_ids) == 1:
            axes = [axes]
        for ax, eid in zip(axes, compare_ids):
            docs = data_map[eid]
            rx, tm, ts, _ = _round_series(docs, "test_acc")
            fx, fm, fs, _ = _round_series(docs, "test_macro_f1")
            px, pm, ps, _ = _round_series(docs, "pseudo_label_acc")
            _plot_with_band(ax, rx, tm, ts, "#1D6F57", "Test Accuracy", ls="-", marker="o")
            _plot_with_band(ax, fx, fm, fs, "#3B6FB6", "Test Macro-F1", ls="--", marker="s")
            _plot_with_band(ax, px, pm, ps, "#C83E2B", "Pseudo-Label Acc (oracle)", ls="-", marker="^")
            t_med = _median_t_stop(docs)
            if t_med is not None:
                ax.axvline(t_med, color="#333333", linestyle=":", linewidth=1.4, label=f"Median t_stop={t_med}")
            ax.set_title(f"{eid}: {reg[eid].verifier}")
            ax.set_xlabel("Round (0 = seed only)")
            ax.set_ylim(20, 102)
            ax.legend(fontsize=8, loc="lower right")
        axes[0].set_ylabel("Percent (%)")
        fig.suptitle(f"{dataset.upper()} — Dual Curves: Test Acc vs Pseudo-Label Acc (3 seeds)", fontweight="bold", y=1.03)
        fig.savefig(fig_dir / "fig1_dual_curves.png")
        plt.close(fig)

    # ---------------- Figure 2: Gen-Ver Gap, Acceptance, Calibration & Reliability ----------------
    if compare_ids:
        fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))
        ax_gap, ax_acc, ax_ece, ax_rel = axes.flatten()
        for eid in compare_ids:
            docs = data_map[eid]
            c = PALETTE.get(eid, "#333333")
            gx, gm, gs, _ = _round_series(docs, "gv_gap")
            _plot_with_band(ax_gap, gx, gm, gs, c, eid, scale=100.0)
            ax_x, ax_m, ax_s, _ = _round_series(docs, "accepted_frac")
            _plot_with_band(ax_acc, ax_x, ax_m, ax_s, c, eid, scale=100.0)
            ex, em, es, _ = _round_series(docs, "unlabelled_ece")
            _plot_with_band(ax_ece, ex, em, es, c, eid, scale=100.0)

        ax_gap.axhline(0.0, color="#000000", linewidth=1.0, linestyle="--")
        ax_gap.set_title("Generation–Verification Gap (Accepted − All)")
        ax_gap.set_ylabel("Gap (pp)")
        ax_gap.set_xlabel("Round")
        ax_gap.legend(fontsize=9)

        ax_acc.set_title("Accepted Unlabelled Pool Fraction")
        ax_acc.set_ylabel("Accepted (%)")
        ax_acc.set_xlabel("Round")
        ax_acc.legend(fontsize=9)

        ax_ece.set_title("Unlabelled-Pool ECE (15 bins, lower is better)")
        ax_ece.set_ylabel("ECE (%)")
        ax_ece.set_xlabel("Round")
        ax_ece.legend(fontsize=9)

        # Reliability diagram at Round 1 (first self-training teacher!)
        ax_rel.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect calibration")
        for eid in compare_ids:
            docs = data_map[eid]
            confs, accs = [], []
            for d in docs:
                for rd in d["rounds"]:
                    if int(rd["round"]) == 1 and "unlabelled_rel_bins" in rd:
                        rb = rd["unlabelled_rel_bins"]
                        cnt = np.asarray(rb["count"], dtype=np.float64)
                        ok = cnt > 0
                        if np.any(ok):
                            confs.append(np.asarray(rb["conf"])[ok])
                            accs.append(np.asarray(rb["acc"])[ok])
                        break
            if confs:
                # Aggregate bins via weighted average across seeds
                c_all = np.zeros(15)
                a_all = np.zeros(15)
                n_all = np.zeros(15)
                for d in docs:
                    for rd in d["rounds"]:
                        if int(rd["round"]) == 1 and "unlabelled_rel_bins" in rd:
                            rb = rd["unlabelled_rel_bins"]
                            cnt = np.asarray(rb["count"], dtype=np.float64)
                            c_all += np.asarray(rb["conf"]) * cnt
                            a_all += np.asarray(rb["acc"]) * cnt
                            n_all += cnt
                ok = n_all > 10
                if np.any(ok):
                    ax_rel.plot(c_all[ok] / n_all[ok], a_all[ok] / n_all[ok], marker="o", linewidth=2.0, color=PALETTE.get(eid, "#333"), label=f"{eid} (R1)")
        ax_rel.set_title("Reliability Diagram on Unlabelled Pool (Round 1 Teacher)")
        ax_rel.set_xlabel("Mean Confidence")
        ax_rel.set_ylabel("Empirical Accuracy")
        ax_rel.legend(fontsize=9)

        fig.suptitle(f"{dataset.upper()} — Verification Gap & Calibration", fontweight="bold", y=1.01)
        fig.savefig(fig_dir / "fig2_gap_and_calibration.png")
        plt.close(fig)

    # ---------------- Figure 3: Confirmation Bias Proof (Slide 12) ----------------
    bias_ids = [e for e in ("E1", "E2", "E2+", "E4_tau005") if e in data_map]
    if bias_ids:
        fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))
        ax_st, ax_wp, ax_dl = axes
        for eid in bias_ids:
            docs = data_map[eid]
            c = PALETTE.get(eid, "#333333")
            x1, m1, s1, _ = _round_series(docs, "error_stickiness")
            _plot_with_band(ax_st, x1, m1, s1, c, eid, scale=100.0)
            x2, m2, s2, _ = _round_series(docs, "wrong_mean_max_prob")
            _plot_with_band(ax_wp, x2, m2, s2, c, eid, scale=100.0)
            x3, m3, s3, _ = _round_series(docs, "sticky_conf_delta")
            _plot_with_band(ax_dl, x3, m3, s3, c, eid, scale=100.0)

        ax_st.set_title("Error Stickiness Across Rounds")
        ax_st.set_ylabel("Prev Errors Kept w/ Same Wrong Class (%)")
        ax_st.set_xlabel("Round")
        ax_st.legend(fontsize=8)

        ax_wp.set_title("Mean Confidence on Wrong Accepted Labels")
        ax_wp.set_ylabel("Mean max(p) on Errors (%)")
        ax_wp.set_xlabel("Round")
        ax_wp.legend(fontsize=8)

        ax_dl.axhline(0.0, color="#000000", linestyle="--", linewidth=1.0)
        ax_dl.set_title("Confidence Drift on Sticky Errors (Δ)")
        ax_dl.set_ylabel("Δ max(p) (pp, >0 = amplification)")
        ax_dl.set_xlabel("Round")
        ax_dl.legend(fontsize=8)

        fig.suptitle(f"{dataset.upper()} — Confirmation Bias Evidence (Slide 12)", fontweight="bold", y=1.03)
        fig.savefig(fig_dir / "fig3_confirmation_bias.png")
        plt.close(fig)

    # ---------------- Figure 4: Class Skew Proof (Slide 13) ----------------
    skew_ids = [e for e in ("E1", "E2", "E2+", "E4_tau090") if e in data_map]
    if skew_ids:
        fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6))
        ax_bar, ax_ent, ax_easy, ax_hard = axes.flatten()
        x = np.arange(ds_cfg.num_classes)
        w = 0.8 / max(1, len(skew_ids))
        for i, eid in enumerate(skew_ids):
            docs = data_map[eid]
            counts = []
            for d in docs:
                rd = _pick_summary_round(d, prefer_t_stop=True)
                if "true_class_counts" in rd:
                    counts.append(rd["true_class_counts"])
            if counts:
                arr = np.asarray(counts, dtype=np.float64)
                ax_bar.bar(x + (i - (len(skew_ids) - 1) / 2) * w, arr.mean(axis=0), width=w,
                           yerr=arr.std(axis=0), color=PALETTE.get(eid, "#333"), alpha=0.88, label=eid, capsize=2)
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels([n[:6] for n in ds_cfg.class_names], rotation=30, ha="right")
        ax_bar.set_title("True Accepted Counts per Class (at t_stop)")
        ax_bar.set_ylabel("Accepted Images")
        ax_bar.legend(fontsize=8)

        for eid in skew_ids:
            docs = data_map[eid]
            ex, em, es, _ = _round_series(docs, "true_entropy_norm")
            _plot_with_band(ax_ent, ex, em, es, PALETTE.get(eid, "#333"), eid, scale=1.0)
        ax_ent.axhline(1.0, color="#000", linestyle="--", linewidth=0.9, label="Perfect balance")
        ax_ent.set_title("Normalized True-Class Entropy (1.0 = balanced)")
        ax_ent.set_ylabel("H / log(K)")
        ax_ent.set_xlabel("Round")
        ax_ent.set_ylim(0.0, 1.05)
        ax_ent.legend(fontsize=8)

        # Easy vs Hard class recall (auto-selected from Round 0 test recall across seeds!)
        base_docs = data_map.get("E0", data_map.get("E2", []))
        if base_docs:
            r0_recs = np.asarray([d["rounds"][0]["test_per_class_recall"] for d in base_docs], dtype=np.float64).mean(axis=0)
            order = np.argsort(r0_recs)
            hard_cls = order[:2].tolist()
            easy_cls = order[-2:].tolist()
        else:
            hard_cls, easy_cls = [6, 0], [1, 5]

        for eid in skew_ids:
            docs = data_map[eid]
            all_r = sorted({int(rd["round"]) for d in docs for rd in d["rounds"]})
            easy_mat = np.full((len(docs), len(all_r)), np.nan)
            hard_mat = np.full((len(docs), len(all_r)), np.nan)
            rp = {r: idx for idx, r in enumerate(all_r)}
            for si, d in enumerate(docs):
                for rd in d["rounds"]:
                    rec = np.asarray(rd["test_per_class_recall"], dtype=np.float64)
                    easy_mat[si, rp[int(rd["round"])]] = rec[easy_cls].mean()
                    hard_mat[si, rp[int(rd["round"])]] = rec[hard_cls].mean()
            c = PALETTE.get(eid, "#333")
            _plot_with_band(ax_easy, all_r, np.nanmean(easy_mat, axis=0), np.nanstd(easy_mat, axis=0), c, eid)
            _plot_with_band(ax_hard, all_r, np.nanmean(hard_mat, axis=0), np.nanstd(hard_mat, axis=0), c, eid)

        easy_lbl = ", ".join(ds_cfg.class_names[i] for i in easy_cls)
        hard_lbl = ", ".join(ds_cfg.class_names[i] for i in hard_cls)
        ax_easy.set_title(f"Easiest Classes Recall ({easy_lbl})")
        ax_easy.set_ylabel("Recall (%)")
        ax_easy.set_xlabel("Round")
        ax_easy.legend(fontsize=8)
        ax_hard.set_title(f"Hardest Classes Recall ({hard_lbl})")
        ax_hard.set_ylabel("Recall (%)")
        ax_hard.set_xlabel("Round")
        ax_hard.legend(fontsize=8)

        fig.suptitle(f"{dataset.upper()} — Class Skew Evidence (Slide 13)", fontweight="bold", y=1.01)
        fig.savefig(fig_dir / "fig4_class_skew.png")
        plt.close(fig)

    # ---------------- Figure 5: Control & Ablation Ladder (Slide 18) ----------------
    ladder_order = ["E0", "E3b", "E1", "E2a", "E2b", "E2-noMix", "E2", "E2+", "E2+oofT", "E3"]
    present = [e for e in ladder_order if e in data_map]
    if present:
        fig, ax = plt.subplots(figsize=(max(9.5, 1.15 * len(present)), 5.0))
        means, stds, dot_vals = [], [], []
        labels = []
        colors = []
        for eid in present:
            docs = data_map[eid]
            vals = [float(_pick_summary_round(d, prefer_t_stop=True)["test_acc"]) * 100.0 for d in docs]
            means.append(np.mean(vals))
            stds.append(np.std(vals))
            dot_vals.append(vals)
            labels.append(eid)
            colors.append(PALETTE.get(eid, "#555"))

        xs = np.arange(len(present))
        bars = ax.bar(xs, means, yerr=stds, color=colors, alpha=0.88, capsize=4, edgecolor="#222", linewidth=0.6)
        for xi, dv in zip(xs, dot_vals):
            jitter = np.linspace(-0.12, 0.12, len(dv)) if len(dv) > 1 else [0.0]
            ax.scatter(xi + np.asarray(jitter), dv, color="#FFFFFF", edgecolor="#111111", s=26, zorder=4)
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, m + 1.0, f"{m:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Test Accuracy at t_stop (%)")
        ax.set_ylim(0, 106)
        # Annotate gap closed if E0, E2+, E3 present
        if all(k in data_map for k in ("E0", "E2+", "E3")):
            e0 = means[present.index("E0")]
            e2p = means[present.index("E2+")]
            e3 = means[present.index("E3")]
            if e3 > e0:
                closed = 100.0 * (e2p - e0) / (e3 - e0)
                ax.set_title(f"{dataset.upper()} — Control & Ablation Ladder (E2+ closes {closed:.1f}% of E0→E3 Oracle Gap)")
            else:
                ax.set_title(f"{dataset.upper()} — Control & Ablation Ladder (3 seeds)")
        else:
            ax.set_title(f"{dataset.upper()} — Control & Ablation Ladder (3 seeds)")
        fig.savefig(fig_dir / "fig5_control_and_ablation_ladder.png")
        plt.close(fig)

    # ---------------- Figure 6: Failure-Case Triptych (E4: tau in {0.05, 0.50, 0.90}) ----------------
    f_ids = [e for e in ("E4_tau005", "E4_tau050", "E4_tau090") if e in data_map]
    if len(f_ids) >= 2:
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
        ax_acc, ax_gap, ax_cls = axes
        for eid in f_ids:
            docs = data_map[eid]
            tau = reg[eid].threshold
            c = PALETTE.get(eid, "#333")
            rx, tm, ts, _ = _round_series(docs, "test_acc")
            _plot_with_band(ax_acc, rx, tm, ts, c, f"τ={tau:.2f} (Acc)", ls="-", marker="o")
            fx, fm, fs, _ = _round_series(docs, "test_macro_f1")
            _plot_with_band(ax_acc, fx, fm, fs, c, f"τ={tau:.2f} (F1)", ls="--", marker="x")
            px, pm, ps, _ = _round_series(docs, "pseudo_label_acc")
            _plot_with_band(ax_gap, px, pm, ps, c, f"τ={tau:.2f} Pseudo Acc", ls="-", marker="^")
            gx, gm, gs, _ = _round_series(docs, "accepted_frac")
            _plot_with_band(ax_cls, gx, gm, gs, c, f"τ={tau:.2f} Accepted %", ls="-", marker="s")

        ax_acc.set_title("(a) Test Accuracy & Macro-F1")
        ax_acc.set_xlabel("Round")
        ax_acc.set_ylabel("Percent (%)")
        ax_acc.legend(fontsize=7.5)

        ax_gap.set_title("(b) Pseudo-Label Accuracy")
        ax_gap.set_xlabel("Round")
        ax_gap.set_ylabel("Accuracy (%)")
        ax_gap.legend(fontsize=8)

        ax_cls.set_title("(c) Pool Acceptance Fraction")
        ax_cls.set_xlabel("Round")
        ax_cls.set_ylabel("Accepted (%)")
        ax_cls.legend(fontsize=8)

        fig.suptitle(f"{dataset.upper()} — E4 Failure-Case Sweep (1 Variable: τ_m ∈ {{0.05, 0.50, 0.90}})", fontweight="bold", y=1.03)
        fig.savefig(fig_dir / "fig6_failure_sweep_E4.png")
        plt.close(fig)

    # ---------------- Figure 7: Model Collapse Demo (E5 vs E2, Slide 14) ----------------
    if "E5" in data_map and "E2" in data_map:
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
        for eid, lbl in [("E2", "E2 (Real Labels Anchored)"), ("E5", "E5 (Real Labels Dropped After R0)")]:
            docs = data_map[eid]
            c = PALETTE.get(eid, "#333")
            rx, tm, ts, _ = _round_series(docs, "test_acc")
            _plot_with_band(axes[0], rx, tm, ts, c, lbl)
            ex, em, es, _ = _round_series(docs, "true_entropy_norm")
            _plot_with_band(axes[1], ex, em, es, c, lbl, scale=1.0)
        axes[0].set_title("Test Accuracy: Anchored vs Dropped Real Seed")
        axes[0].set_xlabel("Round")
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].legend(fontsize=8.5)
        axes[1].set_title("Accepted True-Class Entropy (Tail Collapse Check)")
        axes[1].set_xlabel("Round")
        axes[1].set_ylabel("H / log(K)")
        axes[1].set_ylim(0, 1.05)
        axes[1].legend(fontsize=8.5)
        fig.suptitle(f"{dataset.upper()} — Model Collapse Demo (Slide 14)", fontweight="bold", y=1.03)
        fig.savefig(fig_dir / "fig7_model_collapse_E5.png")
        plt.close(fig)

    # ---------------- Summary Markdown Table & CSV ----------------
    csv_rows: List[Dict[str, object]] = []
    md_lines = [
        f"# Summary Results — `{dataset}` ({len(seeds)} seeds: {list(seeds)})",
        "",
        "| Exp | Description | Eval Round (`t_stop`) | Test Acc (%) | Macro-F1 (%) | Pseudo Acc (%) | G–V Gap (pp) | Accepted (%) | True Ent | Test ECE (%) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    ordered_ids = [e for e in ("E0", "E1", "E2a", "E2b", "E2-noMix", "E2", "E2+", "E2+oofT", "E4_tau005", "E4_tau050", "E4_tau090", "E5", "E3", "E3b") if e in data_map]
    for eid in ordered_ids:
        docs = data_map[eid]
        rds = [_pick_summary_round(d, prefer_t_stop=True) for d in docs]
        t_list = [int(rd["round"]) for rd in rds if "round" in rd]
        t_acc = [float(rd["test_acc"]) for rd in rds if rd.get("test_acc") is not None]
        t_f1 = [float(rd["test_macro_f1"]) for rd in rds if rd.get("test_macro_f1") is not None]
        p_acc = [float(rd["pseudo_label_acc"]) for rd in rds if rd.get("pseudo_label_acc") is not None]
        gaps = [float(rd["gv_gap"]) for rd in rds if rd.get("gv_gap") is not None]
        ac_f = [float(rd["accepted_frac"]) for rd in rds if rd.get("accepted_frac") is not None]
        t_ent = [float(rd["true_entropy_norm"]) for rd in rds if rd.get("true_entropy_norm") is not None]
        ece = [float(rd["test_ece"]) for rd in rds if rd.get("test_ece") is not None]

        # Special display for E3 / E3b
        if eid in ("E3", "E3b"):
            p_acc = [float(rd["extra_label_acc"]) for rd in rds if rd.get("extra_label_acc") is not None]

        md_lines.append(
            f"| **{eid}** | {reg[eid].description} | {t_list} | {_fmt_pct(t_acc)} | {_fmt_pct(t_f1)} | "
            f"{_fmt_pct(p_acc)} | {_fmt_num([g*100 for g in gaps], 2)} | {_fmt_pct(ac_f)} | "
            f"{_fmt_num(t_ent, 3)} | {_fmt_pct(ece)} |"
        )
        m_acc, s_acc, lo_acc, hi_acc = _agg(t_acc)
        m_f1, s_f1, _, _ = _agg(t_f1)
        m_p, s_p, _, _ = _agg(p_acc)
        m_g, s_g, _, _ = _agg(gaps)
        csv_rows.append(
            {
                "exp_id": eid,
                "rounds_used": str(t_list),
                "test_acc_mean": m_acc,
                "test_acc_std": s_acc,
                "test_acc_min": lo_acc,
                "test_acc_max": hi_acc,
                "macro_f1_mean": m_f1,
                "macro_f1_std": s_f1,
                "pseudo_acc_mean": m_p,
                "pseudo_acc_std": s_p,
                "gv_gap_mean": m_g,
                "gv_gap_std": s_g,
            }
        )

    md_path = fig_dir / "summary_tables.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    csv_path = fig_dir / "summary_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"[analyze] Saved plots & tables to {fig_dir}")
    return fig_dir
