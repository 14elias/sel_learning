"""Central experiment & dataset configuration for the Teaching Itself self-training lab.

No semi-supervised libraries, no pretrained weights, no hidden validation labels.
All default thresholds are chosen a priori before observing any withheld labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

SEEDS: Tuple[int, ...] = (42, 123, 2026)


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    in_channels: int
    image_size: int
    num_classes: int
    class_names: Tuple[str, ...]
    n_labelled: int
    n_unlabelled: Optional[int]  # None means use all remaining training examples
    arch: str                    # "wrn16_2" or "wrn28_2"
    drop_rate: float
    crop_pad: int
    cutout_size: int
    use_randaugment_lite: bool
    tta_shift: int
    lr: float
    weight_decay: float
    min_steps: int
    max_steps: int
    epochs_equiv: int
    n_rounds: int
    oof_steps: int


DATASET_PRESETS: Dict[str, DatasetConfig] = {
    "fmnist": DatasetConfig(
        name="fmnist",
        in_channels=1,
        image_size=28,
        num_classes=10,
        class_names=(
            "T-shirt/top",
            "Trouser",
            "Pullover",
            "Dress",
            "Coat",
            "Sandal",
            "Shirt",
            "Sneaker",
            "Bag",
            "Ankle boot",
        ),
        n_labelled=100,
        n_unlabelled=None,       # All 59,900 remaining images (matches Slide 2)
        arch="fast_resnet",      # ~289k params, ~3x faster on Colab T4 (override w/ --arch wrn16_2)
        drop_rate=0.2,
        crop_pad=3,
        cutout_size=6,
        use_randaugment_lite=False,
        tta_shift=1,
        lr=0.05,
        weight_decay=5e-4,
        min_steps=450,
        max_steps=1200,
        epochs_equiv=10,
        n_rounds=5,
        oof_steps=400,
    ),
    "cifar10": DatasetConfig(
        name="cifar10",
        in_channels=3,
        image_size=32,
        num_classes=10,
        class_names=(
            "airplane",
            "automobile",
            "bird",
            "cat",
            "deer",
            "dog",
            "frog",
            "horse",
            "ship",
            "truck",
        ),
        n_labelled=400,
        n_unlabelled=None,       # All 49,600 remaining images
        arch="wrn28_2",
        drop_rate=0.3,
        crop_pad=4,
        cutout_size=12,
        use_randaugment_lite=True,
        tta_shift=2,
        lr=0.05,
        weight_decay=5e-4,
        min_steps=800,
        max_steps=3000,
        epochs_equiv=15,
        n_rounds=6,
        oof_steps=600,
    ),
}


@dataclass(frozen=True)
class ExperimentConfig:
    exp_id: str
    description: str
    kind: str = "self_train"          # "baseline" | "self_train" | "oracle_control" | "unfiltered_control"
    ensemble_size: int = 5
    tta_views: int = 4                # 1 (orig only) or 4 (orig, hflip, shift+1, hflip+shift-1)
    verifier: str = "margin"          # "max_prob" | "margin" | "cpl_margin"
    threshold: float = 0.50           # A priori threshold (tau_c for max_prob, tau_m for margin)
    cpl_floor: float = 0.25           # Safety floor for CPL adaptive per-class margin threshold
    target_mode: str = "soft"         # "soft" | "hard"
    weight_mode: str = "margin"       # "uniform" | "margin"
    mixup_alpha: float = 0.75         # 0.0 disables MixUp
    use_ema: bool = True
    ema_decay: float = 0.999
    use_oof_temp: bool = False        # Optional 5-fold OOF temperature scaling on LabelledSeed ONLY
    lambda_u: float = 1.0
    batch_real: int = 64
    batch_pseudo: int = 192
    drop_real_after_r0: bool = False  # True ONLY for E5 model-collapse demonstration
    reinit_each_round: bool = True
    match_exp: str = "E2+"            # Reference run for E3/E3b accepted counts
    control_rounds: Tuple[int, ...] = (2, 4, 5)  # Plus t_stop dynamically
    alias_of: Optional[str] = None    # Reuses another identical experiment's outputs (e.g. E4_tau050 -> E2)
    tags: Tuple[str, ...] = field(default_factory=tuple)


def build_experiments(ensemble_override: Optional[int] = None) -> Dict[str, ExperimentConfig]:
    """Construct the full E0..E5 experiment registry."""
    e_main = 3 if ensemble_override is None else ensemble_override

    exps: List[ExperimentConfig] = [
        # Round 0 baseline (real seed only, identical WRN + aug + MixUp + EMA)
        ExperimentConfig(
            exp_id="E0",
            description="Round 0 baseline (real LabelledSeed only)",
            kind="baseline",
            ensemble_size=e_main,
            tta_views=4,
            verifier="margin",
            threshold=0.50,
            mixup_alpha=0.75,
            use_ema=True,
            tags=("core", "transfer"),
        ),
        # Weak Slide 11 confidence baseline
        ExperimentConfig(
            exp_id="E1",
            description="Weak verifier baseline: E=1, single view, max_prob >= 0.90, hard labels, no MixUp",
            kind="self_train",
            ensemble_size=1,
            tta_views=1,
            verifier="max_prob",
            threshold=0.90,
            target_mode="hard",
            weight_mode="uniform",
            mixup_alpha=0.0,
            use_ema=False,
            tags=("core", "transfer", "ablation"),
        ),
        # Ablation step 1: margin instead of max_prob
        ExperimentConfig(
            exp_id="E2a",
            description="Ablation: E=1, single view, margin >= 0.50, hard labels, no MixUp",
            kind="self_train",
            ensemble_size=1,
            tta_views=1,
            verifier="margin",
            threshold=0.50,
            target_mode="hard",
            weight_mode="uniform",
            mixup_alpha=0.0,
            use_ema=False,
            tags=("full", "ablation"),
        ),
        # Ablation step 2: add TTA consistency + soft targets
        ExperimentConfig(
            exp_id="E2b",
            description="Ablation: E=1, M=4 TTA margin >= 0.50, soft targets, no MixUp",
            kind="self_train",
            ensemble_size=1,
            tta_views=4,
            verifier="margin",
            threshold=0.50,
            target_mode="soft",
            weight_mode="uniform",
            mixup_alpha=0.0,
            use_ema=True,
            tags=("full", "ablation"),
        ),
        # Ablation: main committee without MixUp (isolates Arazo et al. 2020)
        ExperimentConfig(
            exp_id="E2-noMix",
            description="Ablation: Main committee E2 with MixUp disabled",
            kind="self_train",
            ensemble_size=e_main,
            tta_views=4,
            verifier="margin",
            threshold=0.50,
            target_mode="soft",
            weight_mode="margin",
            mixup_alpha=0.0,
            use_ema=True,
            tags=("full", "ablation"),
        ),
        # Primary committee method (fixed margin tau_m = 0.50)
        ExperimentConfig(
            exp_id="E2",
            description=f"Main committee: E={e_main}, M=4 TTA margin >= 0.50, EMA, MixUp, soft targets, anchored",
            kind="self_train",
            ensemble_size=e_main,
            tta_views=4,
            verifier="margin",
            threshold=0.50,
            target_mode="soft",
            weight_mode="margin",
            mixup_alpha=0.75,
            use_ema=True,
            tags=("core", "full", "transfer", "ablation"),
        ),
        # Competition best: E2 + FlexMatch-style label-free CPL adaptive per-class thresholds
        ExperimentConfig(
            exp_id="E2+",
            description=f"Competition best: E2 + label-free CPL adaptive per-class margin (floor=0.25)",
            kind="self_train",
            ensemble_size=e_main,
            tta_views=4,
            verifier="cpl_margin",
            threshold=0.50,
            cpl_floor=0.25,
            target_mode="soft",
            weight_mode="margin",
            mixup_alpha=0.75,
            use_ema=True,
            use_oof_temp=False,  # Toggle via CLI --oof-temp to ablate cleanly
            tags=("core", "full", "transfer", "ablation"),
        ),
        # Optional explicit ablation for OOF temperature scaling strictly on LabelledSeed
        ExperimentConfig(
            exp_id="E2+oofT",
            description=f"Ablation: E2+ with 5-fold OOF temperature scaling strictly on LabelledSeed",
            kind="self_train",
            ensemble_size=e_main,
            tta_views=4,
            verifier="cpl_margin",
            threshold=0.50,
            cpl_floor=0.25,
            target_mode="soft",
            weight_mode="margin",
            mixup_alpha=0.75,
            use_ema=True,
            use_oof_temp=True,
            tags=("optional",),
        ),
        # Required Control (Slide 18): matched-size random REAL labels
        ExperimentConfig(
            exp_id="E3",
            description="Control (Slide 18): LabelledSeed + k_t random REAL labels (matched to E2+)",
            kind="oracle_control",
            ensemble_size=e_main,
            tta_views=4,
            mixup_alpha=0.75,
            use_ema=True,
            match_exp="E2+",
            control_rounds=(2, 4, 5),
            tags=("core", "full", "transfer"),
        ),
        # Bonus Control: matched-size random UNFILTERED pseudo-labels (isolates filter value)
        ExperimentConfig(
            exp_id="E3b",
            description="Control (filter isolation): LabelledSeed + k_t random UNFILTERED pseudo-labels from E2+",
            kind="unfiltered_control",
            ensemble_size=e_main,
            tta_views=4,
            target_mode="soft",
            weight_mode="uniform",
            mixup_alpha=0.75,
            use_ema=True,
            match_exp="E2+",
            tags=("core", "full", "transfer"),
        ),
        # Required Failure Case (Slide 24): ONE variable = tau_m in {0.05, 0.50, 0.90}
        ExperimentConfig(
            exp_id="E4_tau005",
            description="Failure sweep (under-filtering): E2 with tau_m = 0.05",
            kind="self_train",
            ensemble_size=e_main,
            tta_views=4,
            verifier="margin",
            threshold=0.05,
            target_mode="soft",
            weight_mode="margin",
            mixup_alpha=0.75,
            use_ema=True,
            tags=("core", "full", "transfer", "failure"),
        ),
        ExperimentConfig(
            exp_id="E4_tau050",
            description="Failure sweep (balanced middle): identical to E2 (tau_m = 0.50)",
            kind="self_train",
            ensemble_size=e_main,
            tta_views=4,
            verifier="margin",
            threshold=0.50,
            target_mode="soft",
            weight_mode="margin",
            mixup_alpha=0.75,
            use_ema=True,
            alias_of="E2",
            tags=("core", "full", "transfer", "failure"),
        ),
        ExperimentConfig(
            exp_id="E4_tau090",
            description="Failure sweep (over-filtering / class skew): E2 with tau_m = 0.90",
            kind="self_train",
            ensemble_size=e_main,
            tta_views=4,
            verifier="margin",
            threshold=0.90,
            target_mode="soft",
            weight_mode="margin",
            mixup_alpha=0.75,
            use_ema=True,
            tags=("core", "full", "transfer", "failure"),
        ),
        # Bonus Demo (Slide 14): Drop LabelledSeed after Round 0 -> Model Collapse
        ExperimentConfig(
            exp_id="E5",
            description="Model collapse demo (Slide 14): E2 except LabelledSeed dropped after Round 0",
            kind="self_train",
            ensemble_size=e_main,
            tta_views=4,
            verifier="margin",
            threshold=0.50,
            target_mode="soft",
            weight_mode="margin",
            mixup_alpha=0.75,
            use_ema=True,
            drop_real_after_r0=True,
            tags=("full", "collapse"),
        ),
    ]
    return {e.exp_id: e for e in exps}


def select_tier(tier: str, ensemble_override: Optional[int] = None) -> List[ExperimentConfig]:
    """Return ordered list of ExperimentConfig objects for a tier or single experiment."""
    registry = build_experiments(ensemble_override=ensemble_override)
    if tier in registry:
        return [registry[tier]]
    if tier == "core":
        order = ["E0", "E1", "E2", "E2+", "E4_tau005", "E4_tau090", "E3", "E3b"]
    elif tier == "full":
        order = [
            "E0", "E1", "E2a", "E2b", "E2-noMix", "E2", "E2+",
            "E4_tau005", "E4_tau090", "E5", "E3", "E3b",
        ]
    elif tier == "full_with_ooft":
        order = [
            "E0", "E1", "E2a", "E2b", "E2-noMix", "E2", "E2+", "E2+oofT",
            "E4_tau005", "E4_tau090", "E5", "E3", "E3b",
        ]
    elif tier == "transfer":
        order = ["E0", "E1", "E2", "E2+", "E4_tau005", "E4_tau090", "E3", "E3b"]
    else:
        raise ValueError(f"Unknown tier or experiment id: {tier!r}")
    return [registry[k] for k in order]


def compute_step_budget(n_effective: int, ds_cfg: DatasetConfig, batch_pseudo: int = 192) -> int:
    """Fixed, label-free optimizer step budget shared identically across all experiments."""
    import math
    steps_per_epoch = max(1, math.ceil(n_effective / max(1, batch_pseudo)))
    return int(max(ds_cfg.min_steps, min(ds_cfg.max_steps, ds_cfg.epochs_equiv * steps_per_epoch)))
