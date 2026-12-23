"""Dataset loading, augmentations, and structurally quarantined data containers.

Quarantine design:
- `LabelledSeed` holds ONLY the small seed of real labelled examples.
- `UnlabelledPool` holds ONLY images and pool indices (NO label tensor exists).
- Withheld ground-truth labels (`y_U` and test set) are returned strictly via
  `load_quarantined_oracle_data()` which is imported ONLY by `eval_oracle.py` and
  `run.py`'s explicit post-hoc / oracle-control paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import datasets
from torchvision.transforms import functional as TF

from configs import DatasetConfig


@dataclass(frozen=True)
class LabelledSeed:
    images: torch.Tensor        # uint8 [N_L, C, H, W]
    labels: torch.Tensor        # int64 [N_L]
    orig_indices: torch.Tensor  # int64 [N_L] indices into full raw train split
    mean: Tuple[float, ...]
    std: Tuple[float, ...]
    num_classes: int
    class_names: Tuple[str, ...]


@dataclass(frozen=True)
class UnlabelledPool:
    """Label-free container: structurally impossible to read ground-truth labels from here."""

    images: torch.Tensor        # uint8 [N_U, C, H, W]
    indices: torch.Tensor       # int64 [N_U] local positions 0..N_U-1
    orig_indices: torch.Tensor  # int64 [N_U] indices into full raw train split
    mean: Tuple[float, ...]
    std: Tuple[float, ...]
    num_classes: int


def _load_raw_train_test(
    ds_cfg: DatasetConfig, data_dir: Path
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Download and return raw uint8 tensors (x_train, y_train, x_test, y_test)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    if ds_cfg.name == "fmnist":
        train_ds = datasets.FashionMNIST(root=str(data_dir), train=True, download=True)
        test_ds = datasets.FashionMNIST(root=str(data_dir), train=False, download=True)
        x_train = train_ds.data.unsqueeze(1).contiguous()           # uint8 [60000, 1, 28, 28]
        y_train = train_ds.targets.long().contiguous()
        x_test = test_ds.data.unsqueeze(1).contiguous()             # uint8 [10000, 1, 28, 28]
        y_test = test_ds.targets.long().contiguous()
    elif ds_cfg.name == "cifar10":
        train_ds = datasets.CIFAR10(root=str(data_dir), train=True, download=True)
        test_ds = datasets.CIFAR10(root=str(data_dir), train=False, download=True)
        x_train = torch.from_numpy(train_ds.data).permute(0, 3, 1, 2).contiguous()  # uint8 [50000, 3, 32, 32]
        y_train = torch.tensor(train_ds.targets, dtype=torch.long)
        x_test = torch.from_numpy(test_ds.data).permute(0, 3, 1, 2).contiguous()
        y_test = torch.tensor(test_ds.targets, dtype=torch.long)
    else:
        raise ValueError(f"Unsupported dataset: {ds_cfg.name!r}")
    return x_train, y_train, x_test, y_test


def compute_split_indices(
    y_train: torch.Tensor,
    ds_cfg: DatasetConfig,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic stratified split into labelled seed and unlabelled pool indices."""
    rng = np.random.default_rng(seed)
    k = ds_cfg.num_classes
    if ds_cfg.n_labelled % k != 0:
        raise ValueError(f"n_labelled={ds_cfg.n_labelled} must be divisible by num_classes={k}")
    per_class = ds_cfg.n_labelled // k

    y_np = y_train.numpy()
    labelled_parts = []
    unlabelled_parts = []
    for c in range(k):
        cls_idx = np.where(y_np == c)[0].copy()
        rng.shuffle(cls_idx)
        labelled_parts.append(cls_idx[:per_class])
        unlabelled_parts.append(cls_idx[per_class:])

    labelled_idx = np.concatenate(labelled_parts)
    unlabelled_idx = np.concatenate(unlabelled_parts)
    rng.shuffle(labelled_idx)
    rng.shuffle(unlabelled_idx)

    if ds_cfg.n_unlabelled is not None and ds_cfg.n_unlabelled < len(unlabelled_idx):
        # Stratified cap when user requests a smaller smoke/debug unlabelled pool
        rng_sub = np.random.default_rng(seed + 777)
        target_per_cls = ds_cfg.n_unlabelled // k
        capped = []
        for c in range(k):
            rem = unlabelled_idx[y_np[unlabelled_idx] == c]
            rng_sub.shuffle(rem)
            capped.append(rem[:target_per_cls])
        unlabelled_idx = np.concatenate(capped)
        rng_sub.shuffle(unlabelled_idx)

    return labelled_idx, unlabelled_idx


def _compute_pixel_stats(images_uint8: torch.Tensor) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Compute per-channel mean/std from pixels ONLY (zero label usage)."""
    x = images_uint8.float() / 255.0
    mean = x.mean(dim=(0, 2, 3)).tolist()
    std = x.std(dim=(0, 2, 3)).clamp_min(1e-6).tolist()
    return tuple(float(m) for m in mean), tuple(float(s) for s in std)


def load_training_data(
    ds_cfg: DatasetConfig,
    data_dir: Path,
    seed: int,
) -> Tuple[LabelledSeed, UnlabelledPool]:
    """Load ONLY LabelledSeed and label-free UnlabelledPool for the self-training loop.

    Withheld labels are dropped immediately inside this function before returning.
    """
    x_train, y_train, _x_test, _y_test = _load_raw_train_test(ds_cfg, data_dir)
    labelled_idx, unlabelled_idx = compute_split_indices(y_train, ds_cfg, seed)

    # Pixel stats use ALL available training images (labelled + unlabelled pixels only, zero labels)
    all_idx = np.concatenate([labelled_idx, unlabelled_idx])
    mean, std = _compute_pixel_stats(x_train[all_idx])

    seed_obj = LabelledSeed(
        images=x_train[labelled_idx].clone(),
        labels=y_train[labelled_idx].clone(),
        orig_indices=torch.from_numpy(labelled_idx.copy()).long(),
        mean=mean,
        std=std,
        num_classes=ds_cfg.num_classes,
        class_names=ds_cfg.class_names,
    )
    pool_obj = UnlabelledPool(
        images=x_train[unlabelled_idx].clone(),
        indices=torch.arange(len(unlabelled_idx), dtype=torch.long),
        orig_indices=torch.from_numpy(unlabelled_idx.copy()).long(),
        mean=mean,
        std=std,
        num_classes=ds_cfg.num_classes,
    )

    # Explicitly discard withheld labels from scope
    del y_train, _x_test, _y_test
    return seed_obj, pool_obj


def load_split_only_for_oracle(
    ds_cfg: DatasetConfig,
    data_dir: Path,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[float, ...], Tuple[float, ...]]:
    """Return (x_train_unlabelled, y_train_unlabelled, x_test, y_test, mean, std).

    RESTRICTED: Called ONLY by `eval_oracle.py` (post-hoc) and `run.py`'s explicit E3 control.
    Never imported by `train.py`, `verifiers.py`, `model.py`, or `loop.py`.
    """
    x_train, y_train, x_test, y_test = _load_raw_train_test(ds_cfg, data_dir)
    labelled_idx, unlabelled_idx = compute_split_indices(y_train, ds_cfg, seed)
    all_idx = np.concatenate([labelled_idx, unlabelled_idx])
    mean, std = _compute_pixel_stats(x_train[all_idx])
    return (
        x_train[unlabelled_idx].clone(),
        y_train[unlabelled_idx].clone(),
        x_test.clone(),
        y_test.clone(),
        mean,
        std,
    )


def apply_randaugment_lite(img_float: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """Lightweight pure-PyTorch RandAugment (2 random ops) for CIFAR-10 RGB student training.

    Expects float tensor [C, H, W] in [0, 1]. No external SSL library used.
    """
    ops = ("brightness", "contrast", "sharpness", "translate_x", "translate_y", "rotate", "autocontrast", "posterize")
    chosen = torch.randperm(len(ops), generator=rng)[:2].tolist()
    x = img_float
    for op_id in chosen:
        op = ops[op_id]
        mag = float(torch.rand(1, generator=rng).item())  # [0, 1]
        if op == "brightness":
            factor = 0.7 + 0.6 * mag  # [0.7, 1.3]
            x = TF.adjust_brightness(x, factor)
        elif op == "contrast":
            factor = 0.7 + 0.6 * mag
            x = TF.adjust_contrast(x, factor)
        elif op == "sharpness":
            factor = 0.4 + 1.4 * mag
            x = TF.adjust_sharpness(x, factor)
        elif op == "translate_x":
            dx = int(round((mag * 2.0 - 1.0) * 4.0))
            x = TF.affine(x, angle=0.0, translate=[dx, 0], scale=1.0, shear=[0.0, 0.0])
        elif op == "translate_y":
            dy = int(round((mag * 2.0 - 1.0) * 4.0))
            x = TF.affine(x, angle=0.0, translate=[0, dy], scale=1.0, shear=[0.0, 0.0])
        elif op == "rotate":
            angle = (mag * 2.0 - 1.0) * 15.0
            x = TF.rotate(x, angle=angle)
        elif op == "autocontrast":
            x = TF.autocontrast(x)
        elif op == "posterize":
            bits = int(4 + round(mag * 4))  # 4..8 bits
            x_u8 = (x.clamp(0.0, 1.0) * 255.0).to(torch.uint8)
            x = TF.posterize(x_u8, bits=bits).float() / 255.0
    return x.clamp(0.0, 1.0)


def normalize_batch_tensor(
    x_uint8_or_float: torch.Tensor,
    mean: Tuple[float, ...],
    std: Tuple[float, ...],
) -> torch.Tensor:
    """Normalize [B, C, H, W] or [C, H, W] tensor on its current device."""
    x = x_uint8_or_float
    if x.dtype == torch.uint8:
        x = x.float() / 255.0
    shape = (1, -1, 1, 1) if x.ndim == 4 else (-1, 1, 1)
    m = torch.tensor(mean, device=x.device, dtype=x.dtype).view(*shape)
    s = torch.tensor(std, device=x.device, dtype=x.dtype).view(*shape)
    return (x - m) / s


def random_crop_batch(x: torch.Tensor, pad: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """100% vectorized reflect-pad random crop (zero Python loops, CPU & CUDA fast)."""
    if pad <= 0:
        return x
    b, c, h, w = x.shape
    padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    wp = w + 2 * pad
    max_off = 2 * pad + 1
    gen = generator if (generator is not None and generator.device == x.device) else None
    oy = torch.randint(0, max_off, (b,), device=x.device, generator=gen)
    ox = torch.randint(0, max_off, (b,), device=x.device, generator=gen)
    ry = torch.arange(h, device=x.device).unsqueeze(0) + oy.unsqueeze(1)  # [B, H]
    rx = torch.arange(w, device=x.device).unsqueeze(0) + ox.unsqueeze(1)  # [B, W]
    idx_y = ry.view(b, 1, h, 1).expand(b, c, h, wp)
    crop_y = torch.gather(padded, dim=2, index=idx_y)
    idx_x = rx.view(b, 1, 1, w).expand(b, c, h, w)
    return torch.gather(crop_y, dim=3, index=idx_x)


def augment_student_batch(
    x_norm: torch.Tensor,
    ds_cfg: DatasetConfig,
    rng: Optional[torch.Generator] = None,
    apply_strong: bool = True,
) -> torch.Tensor:
    """Fully vectorized student augmentations (hflip + random crop + Cutout) on CPU or CUDA.

    Zero Python loops and zero host-device synchronization stalls.
    Cutout fills with 0.0 in normalized space (= per-channel dataset mean).
    """
    b, _c, h, w = x_norm.shape
    gen = rng if (rng is not None and rng.device == x_norm.device) else None

    # Vectorized horizontal flip without `if flips.any()` sync stall
    flips = (torch.rand((b,), device=x_norm.device, generator=gen) < 0.5).view(b, 1, 1, 1)
    x = torch.where(flips, torch.flip(x_norm, dims=[-1]), x_norm)

    # Vectorized reflect-pad random crop
    x = random_crop_batch(x, pad=ds_cfg.crop_pad, generator=gen)

    # Vectorized Cutout (Noisy Student regularization)
    if apply_strong and ds_cfg.cutout_size > 0:
        half = ds_cfg.cutout_size // 2
        cy = torch.randint(0, h, (b,), device=x.device, generator=gen).view(b, 1, 1)
        cx = torch.randint(0, w, (b,), device=x.device, generator=gen).view(b, 1, 1)
        yy = torch.arange(h, device=x.device).view(1, h, 1)
        xx = torch.arange(w, device=x.device).view(1, 1, w)
        mask = (yy >= (cy - half)) & (yy < (cy + half)) & (xx >= (cx - half)) & (xx < (cx + half))
        x = x.masked_fill(mask.unsqueeze(1), 0.0)

    return x


def make_tta_views(x_norm: torch.Tensor, n_views: int, shift: int) -> Tuple[torch.Tensor, ...]:
    """Generate M=1 or M=4 label-preserving TTA views on GPU tensor batch [B, C, H, W]."""
    if n_views == 1:
        return (x_norm,)
    if n_views != 4:
        raise ValueError(f"Supported tta_views are 1 or 4, got {n_views}")

    _b, _c, h, w = x_norm.shape
    padded = F.pad(x_norm, (shift, shift, shift, shift), mode="reflect")
    v0 = x_norm
    v1 = torch.flip(x_norm, dims=[-1])
    v2 = padded[:, :, 2 * shift : 2 * shift + h, 2 * shift : 2 * shift + w]  # (+shift, +shift)
    v3 = torch.flip(padded[:, :, 0:h, 0:w], dims=[-1])                       # hflip + (-shift, -shift)
    return (v0, v1, v2, v3)


class IndexedStreamDataset(Dataset):
    """Lightweight helper wrapping uint8 tensors + optional targets & weights."""

    def __init__(
        self,
        images: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor,
        mean: Tuple[float, ...],
        std: Tuple[float, ...],
        use_randaugment: bool = False,
        seed: int = 0,
    ) -> None:
        self.images = images
        self.targets = targets      # float32 [N, K] soft or one-hot
        self.weights = weights      # float32 [N]
        self.mean = mean
        self.std = std
        self.use_randaugment = use_randaugment
        self._rng = torch.Generator()
        self._rng.manual_seed(seed)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.images[idx].float() / 255.0
        if self.use_randaugment:
            x = apply_randaugment_lite(x, self._rng)
        x = normalize_batch_tensor(x, self.mean, self.std)
        return x, self.targets[idx], self.weights[idx]
