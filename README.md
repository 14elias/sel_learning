# Teaching Itself — Self-Training, Pseudo-Labelling, and the Generation–Verification Gap

A pure PyTorch implementation of the 4-step self-training loop (`GENERATE → VERIFY → COMMIT → DISTILL`) evaluated on **Fashion-MNIST** (`100` real labelled / `59,900` unlabelled / `10,000` test), with **strict structural ground-truth quarantine**, **zero pretrained weights**, and **zero semi-supervised libraries**.

> **Full narrative write-up & embedded figures:** See [`report.md`](report.md) and [`analysis/`](analysis/).

---

## Key Results (3 Seeds: `42`, `123`, `2026`, Mean ± Std)

| Experiment | Description | Test Acc (%) | Macro-F1 (%) | Pseudo Acc (%) | G–V Gap (pp) | Accepted (%) | True Ent | Test ECE (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`E0`** | Baseline (100 real labels only) | 70.85 ± 2.97 | 70.37 ± 3.08 | — | — | — | — | 2.10 ± 0.49 |
| **`E1`** | Weak naive (`E=1`, `max_prob ≥ 0.90`, hard, no MixUp/EMA) | 71.36 ± 1.14 | 71.30 ± 1.04 | 77.50 ± 1.55 | +6.03 ± 0.63 | 82.71 | 0.998 | 22.93 ± 1.32 |
| **`E2a`** | Ablation (`E=1`, `margin ≥ 0.50`, hard, no MixUp/EMA) | 71.24 ± 0.97 | 71.22 ± 0.88 | 74.52 ± 1.11 | +3.36 ± 0.39 | 90.46 | 1.000 | 22.59 ± 1.25 |
| **`E2b`** | Ablation (`E=1`, 4-view TTA, soft targets, EMA, no MixUp) | 70.90 ± 0.57 | 70.58 ± 0.81 | 75.90 ± 0.94 | +4.85 ± 0.58 | 86.68 | 0.999 | 20.69 ± 0.88 |
| **`E2-noMix`** | Ablation (`E=3`, 4-view TTA, soft, EMA, **MixUp OFF**) | 71.22 ± 1.10 | 70.83 ± 1.48 | 76.18 ± 1.00 | +4.98 ± 0.59 | 86.45 | 0.999 | 20.39 ± 1.17 |
| **`E2`** | **Main Committee** (`E=3 × M=4` margin `≥ 0.50`, EMA, MixUp, soft, anchored) | 70.94 ± 3.33 | 70.42 ± 3.62 | **84.61 ± 2.04** | **+13.02 ± 0.96** | 64.31 | 0.987 | **3.08 ± 1.94** |
| **`E2+`** | **Adaptive Committee** (`E2` + label-free CPL, floor `0.25`) | 70.95 ± 3.38 | 70.37 ± 3.64 | 80.64 ± 3.02 | +9.08 ± 0.37 | 78.26 | **0.996** | **2.70 ± 2.06** |
| **`E4_tau005`** | Failure sweep: under-filtering (`τ_m = 0.05`) | 70.41 ± 3.86 | 69.76 ± 4.25 | 72.51 ± 3.33 | +1.69 ± 0.03 | 95.57 | 1.000 | 2.78 ± 2.28 |
| **`E4_tau090`** | Failure sweep: over-filtering (`τ_m = 0.90`) | **68.34 ± 3.34** | **67.88 ± 3.74** | **93.00 ± 1.35** | +23.67 ± 2.53 | **14.36** | **0.726** | 2.38 ± 1.13 |
| **`E5`** | Model collapse (`E2`, real seed dropped after Round 0) | **60.78 ± 5.39** | **56.68 ± 7.79** | 79.74 ± 2.90 | +15.98 ± 1.54 | 58.13 | 0.971 | 9.20 ± 4.21 |
| **`E3`** | Control: 100 real + `~46,878` random **REAL** labels (matched to `E2+`) | **83.48 ± 0.14** | **82.90 ± 0.16** | 100.00 | — | — | — | 7.09 ± 0.23 |
| **`E3b`** | Control: 100 real + `~46,878` random **unfiltered** pseudo-labels | 70.82 ± 3.80 | 70.17 ± 4.22 | 71.63 ± 3.27 | — | — | — | 2.59 ± 2.09 |

### Main Takeaways
- **Filtering quality & calibration:** Our main committee (`E2`) outperformed the weak confidence baseline (`E1`) by **>2× on G–V gap (`+13.02` vs `+6.03 pp`)**, **+7.1 pp on pseudo-label accuracy (`84.61%` vs `77.50%`)**, and **~8× better calibration (`ECE: 3.08%` vs `22.93%`)**. MixUp (`E2-noMix → E2`) drove the largest single improvement.
- **Honest oracle comparison:** Adding matched random real labels (`E3`) reached **`83.48%`**, whereas self-training closed only **`0.8%`** of the gap — because easy-class recall gains (`Trouser`, `Sandal`: `+5 pp`) were offset by persistent errors on look-alike classes (`Shirt`, `Pullover`: `−2.5 pp`, **`93%` error stickiness**).
- **Failure modes & collapse proven:**
  - `τ_m = 0.05` collapsed the gap to `+1.69 pp` (under-filtering).
  - `τ_m = 0.90` produced deceptive `93.0%` pseudo-label accuracy while crashing test accuracy to **`68.34%`** (`Sandal` dominated, `True Ent = 0.726`).
  - Dropping the 100 real labels after Round 0 (`E5`) triggered steady collapse from **`70.85% → 57.5%`** (Macro-F1 **`56.68%`**, ECE tripled to **`9.20%`**).

![Control and Ablation Ladder](analysis/fig5_control_and_ablation_ladder.png)

---

## Method Summary

- **Backbone (from scratch):** `FastResNet` (`289,130` params, 2 pre-activation residual blocks, reinitialized fresh every round). Optional `--arch wrn16_2` (FMNIST) and `--arch wrn28_2` (CIFAR-10).
- **Committee Verifier (`GENERATE` + `VERIFY`):**
  - `E=3` independent models × `M=4` label-preserving TTA views (original, horizontal flip, `+1,+1` shift, flip + `-1,-1` shift) = `12` averaged predictions per image.
  - **Margin filter** (`top1 − top2 ≥ 0.50`) with normalized margin reliability weighting.
  - **EMA teacher weights** (`d = min(0.999, (1+step)/(10+step))`) updated per training step inside each round.
  - **Label-free CPL (`E2+`):** FlexMatch-style adaptive per-class margin threshold computed strictly from base-threshold *predicted* counts, clamped to a `0.25` safety floor.
- **Anti-Bias / Anti-Collapse Distillation (`COMMIT` + `DISTILL`):**
  - Soft probability targets $\bar{p}$, **cross-pool MixUp** (`Beta(0.75, 0.75)`, `λ ≥ 0.5`), Cutout + reflect-crop + hflip.
  - **Anchored dual-stream batches:** `64 real + 192 pseudo` (`25%` real / `75%` pseudo) in every update (`loss = loss_real + loss_pseudo`).
- **Label-Free Stopping Rule (`t_stop`):** Uses only model-visible signals (pool growth, prediction churn, predicted-class entropy, and BALD mutual information).

---

## Ground-Truth Quarantine

Withheld labels are **never** used in training, threshold selection, or stopping:
- `UnlabelledPool` in [`data.py`](data.py) holds **no label tensor**.
- [`tests/test_quarantine.py`](tests/test_quarantine.py) runs static AST checks confirming `model.py`, `verifiers.py`, `train.py`, and `loop.py` never import `eval_oracle.py`, never reference withheld labels, and never use banned SSL libraries or pretrained weights.
- All metrics in `analysis/` are computed **post-hoc** by [`eval_oracle.py`](eval_oracle.py).

---

## Repository Structure

```text
├── configs.py                 # Dataset presets (fmnist, cifar10) & E0..E5 experiment switches
├── data.py                    # Stratified seed split, label-free UnlabelledPool, GPU augs & TTA
├── model.py                   # FastResNet / WideResNet-16-2 / WideResNet-28-2 + ModelEMA
├── verifiers.py               # Committee generator, BALD MI, max_prob / margin / CPL filters
├── train.py                   # From-scratch anchored dual-stream trainer, MixUp, AMP, OOF temp
├── loop.py                    # 4-step self-training loop, label-free stopper, resume checkpoints
├── eval_oracle.py             # Post-hoc-only oracle metrics + E3 / E3b control runners
├── analyze.py                 # 3-seed aggregation & matplotlib figures
├── run.py                     # Unified CLI (--smoke, --bench, --tier, --resume, --eval, --analyze)
├── colab_runner.ipynb         # Turnkey Google Colab T4 notebook with Google Drive auto-resume
├── tests/test_quarantine.py   # Static AST quarantine & config invariant checks
├── report.md                  # Full written report with glossary & all 7 embedded figures
└── analysis/                  # Generated fig1..fig7 PNGs, summary_tables.md, summary_metrics.csv
```

---

## Reproducing the Results

### Local Verification
```bash
python3 tests/test_quarantine.py
```

### Google Colab (T4 GPU)
1. Open `colab_runner.ipynb` in Colab (`Runtime → Change runtime type → T4 GPU`).
2. Run Cells 1–8 to verify quarantine, run `--smoke` and `--bench`, execute the full 3-seed Fashion-MNIST suite (`~106 min` on T4, Drive auto-resume), and display all figures inline.

### CLI Examples
```bash
python run.py --dataset fmnist --smoke
python run.py --dataset fmnist --bench
python run.py --dataset fmnist --tier full --resume --eval --analyze --prune-models
python run.py --dataset cifar10 --tier transfer --resume --eval --analyze --prune-models
```
