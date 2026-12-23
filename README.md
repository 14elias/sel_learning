# Teaching Itself — Competition-Grade Self-Training Lab (Option A)

Pure PyTorch implementation of the 4-step self-training loop (`GENERATE -> VERIFY -> COMMIT -> DISTILL`) designed for **Google Colab GPU (T4+, AMP `fp16`)** with **strict structural ground-truth quarantine**, **zero pretrained weights**, and **zero semi-supervised libraries**.

## Quick Start on Google Colab

1. Upload **`self-training-lab.zip`** to your Google Drive root (or directly to Colab Files `/content/`).
2. Open **`colab_runner.ipynb`** in Google Colab (`Runtime -> Change runtime type -> T4 GPU`).
3. Run cells 1 through 8 in order:
   - Cell 4 runs `tests/test_quarantine.py` (must pass before training).
   - Cell 5 runs `--smoke` (~20s end-to-end check on a tiny pool).
   - Cell 6 runs `--bench` (prints exact T4 seconds/round & VRAM on the full `59,900` pool).
   - Cell 7 runs the full **Option A** suite on **Fashion-MNIST (`100` labelled / `59,900` unlabelled, `WRN-16-2`, `E=5`, 3 seeds)** with automatic Google Drive `--resume` checkpointing.
   - Cell 8 displays `summary_tables.md` and all 7 publication-ready PNG figures inline.
4. *(Optional bonus)* Uncomment Cell 9 to run the **CIFAR-10 (`400 / 49,600`, `WRN-28-2`)** transfer suite.

## What Makes Option A Strong (100% Rule-Compliant)

- **Backbone (from scratch):** `WideResNet-16-2` (~0.69M params, FMNIST) / `WideResNet-28-2` (~1.47M params, CIFAR-10), reinitialized fresh every round.
- **EMA Teachers:** Smoothed parameter copies (`decay = 0.999`) for lower-variance pseudo-labels.
- **Committee Verifier (`E=5` × `M=4` TTA Margin):** Fixes all four Slide 11 weaknesses of `max(p)` — exposes epistemic disagreement across 5 random initializations, checks invariance across 4 label-preserving views, and separates two-class confusion via margin. Also logs BALD mutual information.
- **Anti-Confirmation-Bias Distillation:** Cross-pool MixUp (`α = 0.75`, Arazo et al., 2020), soft committee targets `p̄`, normalized margin reliability weights, Cutout (plus pure-PyTorch RandAugment-lite on CIFAR-10), and anchored dual-stream batches (`64 real + 192 pseudo`, GPU-resident vectorized augmentations).
- **Anti-Class-Skew Filter (`E2+`):** FlexMatch-style label-free adaptive per-class margin threshold (`CPL`) using only base-threshold predicted counts, with safety floor `0.25`.
- **Optional Legal Calibration (`E2+oofT`):** 5-fold out-of-fold temperature scaling fit strictly on `LabelledSeed` (`--tier full_with_ooft`).

## Experiment Ladder

| ID | Description |
|---|---|
| `E0` | Round 0 baseline (`LabelledSeed` only) |
| `E1` | Weak Slide 11 baseline (`E=1`, single view, `max(p) >= 0.90`, hard labels, no MixUp) |
| `E2a` | Ablation: `E=1`, `margin >= 0.50` |
| `E2b` | Ablation: `E=1`, `M=4` TTA `margin >= 0.50`, soft targets, EMA |
| `E2-noMix` | Ablation: `E2` with MixUp disabled |
| `E2` | Main committee (`E=5 × M=4`, margin `>= 0.50`, EMA, MixUp, soft targets, anchored) |
| `E2+` | Competition best (`E2` + label-free CPL adaptive per-class thresholds) |
| `E2+oofT` | Optional toggle (`E2+` + 5-fold OOF temperature scaling strictly on `LabelledSeed`) |
| `E4_tau005` / `E4_tau050` / `E4_tau090` | **Required failure case:** 1 variable (`τ_m`), 3 settings (`0.50` reuses `E2`) |
| `E5` | **Bonus demo:** Slide 14 model collapse (`LabelledSeed` dropped after Round 0) |
| `E3` | **Required control:** Slide 18 matched-size random REAL labels (vs `E2+`) |
| `E3b` | **Bonus control:** matched-size random UNFILTERED pseudo-labels (isolates filter value) |

## Pre-Registered Predictions for Failure Sweep `E4` (Before Running)

- **`τ_m = 0.05` (under-filtering):** Near-total pool acceptance, `gap ≈ 0`, confirmation bias amplifies errors across rounds, accuracy stalls well below `0.50`.
- **`τ_m = 0.50` (balanced):** Strong positive `gap > 0` with broad class coverage; accuracy climbs smoothly toward `E3`.
- **`τ_m = 0.90` (over-filtering / skew):** Very high initial pseudo-label accuracy, **but** acceptance collapses onto easy classes (`Trouser`, `Bag`, `Sandal`), starving hard classes (`Shirt`, `Pullover`, `Coat`) and hurting macro-F1.

## Fast Colab Fallback

If free Colab throttles GPU time, pass `--ensemble 3` (~40% faster) or `--tier core`.
