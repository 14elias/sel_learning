"""CLI entrypoint for the Teaching Itself self-training benchmark.

Examples:
  python run.py --dataset fmnist --smoke
  python run.py --dataset fmnist --bench
  python run.py --dataset fmnist --tier full --resume --eval --analyze
  python run.py --dataset cifar10 --tier transfer --resume --eval --analyze
"""

from __future__ import annotations

import argparse
import dataclasses
import time
from pathlib import Path
from typing import List, Tuple

import torch

from analyze import generate_all_reports
from configs import DATASET_PRESETS, SEEDS, DatasetConfig, ExperimentConfig, select_tier
from data import load_training_data
from eval_oracle import evaluate_experiment_dir, run_control_experiment
from loop import run_self_training_experiment
from model import build_model, count_parameters


def _parse_seeds(raw: str | None) -> Tuple[int, ...]:
    if not raw:
        return SEEDS
    return tuple(int(s.strip()) for s in raw.split(",") if s.strip())


def _resolve_device(force_cpu: bool) -> torch.device:
    if not force_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _print_env(device: torch.device, ds_cfg: DatasetConfig, ensemble_size: int) -> None:
    m = build_model(ds_cfg.arch, ds_cfg.in_channels, ds_cfg.num_classes, ds_cfg.drop_rate)
    n_params = count_parameters(m)
    print(f"Device      : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"PyTorch     : {torch.__version__}")
    print(f"Dataset     : {ds_cfg.name} (L={ds_cfg.n_labelled}, U={ds_cfg.n_unlabelled or 'all'}, K={ds_cfg.num_classes})")
    print(f"Model       : {ds_cfg.arch} ({n_params:,} params, from scratch, NO pretrained weights)")
    print(f"Ensemble    : E={ensemble_size}, Rounds={ds_cfg.n_rounds}")


def _run_bench(
    ds_cfg: DatasetConfig,
    ensemble_size: int,
    data_dir: Path,
    out_dir: Path,
    cache_dir: Path,
    device: torch.device,
    use_amp: bool,
) -> None:
    print("\n=== TIMING BENCHMARK (1 round of E2 on actual pool size) ===")
    bench_cfg = dataclasses.replace(ds_cfg, n_rounds=1)
    exp = select_tier("E2", ensemble_override=ensemble_size)[0]
    seed_obj, pool = load_training_data(bench_cfg, data_dir, seed=42)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    bench_out = out_dir / "_bench"
    run_self_training_experiment(
        seed_obj=seed_obj,
        pool=pool,
        ds_cfg=bench_cfg,
        exp_cfg=exp,
        run_seed=42,
        out_dir=bench_out,
        cache_dir=cache_dir / "_bench",
        device=device,
        use_amp=use_amp,
        resume=False,
        n_rounds_override=1,
    )
    dt = time.time() - t0
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0
    r0_meta = bench_out / ds_cfg.name / "E2" / "seed_42" / "round_00" / "meta.json"
    r1_meta = bench_out / ds_cfg.name / "E2" / "seed_42" / "round_01" / "meta.json"
    import json
    r0_sec = float(json.loads(r0_meta.read_text())["elapsed_sec"]) if r0_meta.exists() else 0.0
    r1_sec = float(json.loads(r1_meta.read_text())["elapsed_sec"]) if r1_meta.exists() else dt
    nr = ds_cfg.n_rounds
    # Accurate accounting:
    # - Full tier per seed: 6 runs at E=ensemble_size (E2, E2+, E2-noMix, E4_005, E4_090, E5)
    #   + 3 runs at E=1 (E1, E2a, E2b => ~0.2x each)
    #   + E3 (~3-4 rounds) + E3b (1 round)
    #   + ~2 unique R0 caches per seed (E=5 shared + E=1/noMix)
    e_equiv_per_seed = (6.0 * nr) + (3.0 * nr / max(1, ensemble_size)) + 3.5 + 1.0
    est_full_min = (r1_sec * e_equiv_per_seed * 3.0 + r0_sec * 2.0 * 3.0) / 60.0
    e_equiv_core = (4.0 * nr) + (1.0 * nr / max(1, ensemble_size)) + 3.5 + 1.0
    est_core_min = (r1_sec * e_equiv_core * 3.0 + r0_sec * 1.2 * 3.0) / 60.0
    print(f"\nBenchmark done: R0={r0_sec:.1f}s, R1={r1_sec:.1f}s, total={dt:.1f}s ({dt/60:.2f} min), peak VRAM = {peak_mb:.0f} MB")
    print(f"Accurate ETA (3 seeds, {nr} rounds, E={ensemble_size}): core tier ~{est_core_min:.0f} min | full tier ~{est_full_min:.0f} min")
    if est_full_min > 90 and ensemble_size > 3:
        print(f"Tip: pass `--ensemble 3` (~{est_full_min*0.62:.0f} min full) or `--tier core --ensemble 3` (~{est_core_min*0.62:.0f} min).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Teaching Itself — Self-Training Lab")
    parser.add_argument("--dataset", default="fmnist", choices=sorted(DATASET_PRESETS.keys()))
    parser.add_argument("--arch", default=None, choices=("fast_resnet", "wrn16_2", "wrn28_2"), help="Override backbone architecture")
    parser.add_argument("--tier", default="full", help="core | full | full_with_ooft | transfer | or single exp_id (e.g. E2)")
    parser.add_argument("--ensemble", type=int, default=None, help="Override E (default 3 for fast T4; use 5 on A100/L4)")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds (default 42,123,2026)")
    parser.add_argument("--rounds", type=int, default=None, help="Override number of self-training rounds")
    parser.add_argument("--data-dir", type=Path, default=Path("./data_cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("./results"))
    parser.add_argument("--cache-dir", type=Path, default=Path("./results/_cache"))
    parser.add_argument("--resume", action="store_true", help="Resume from saved per-round checkpoints")
    parser.add_argument("--eval", action="store_true", help="Run post-hoc oracle evaluation after training")
    parser.add_argument("--eval-only", action="store_true", help="Skip training; run post-hoc eval only")
    parser.add_argument("--analyze", action="store_true", help="Generate 3-seed summary tables and matplotlib figures")
    parser.add_argument("--prune-models", action="store_true", help="Delete round_XX/models.pt (>0) after caching test_probs.npz")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA fp16 AMP")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--bench", action="store_true", help="Run 1-round timing benchmark and exit")
    parser.add_argument("--smoke", action="store_true", help="Fast end-to-end smoke test (tiny pool, 2 rounds, 1 seed)")
    args = parser.parse_args()

    device = _resolve_device(args.cpu)
    use_amp = not args.no_amp
    ds_cfg: DatasetConfig = DATASET_PRESETS[args.dataset]
    seeds = _parse_seeds(args.seeds)
    ensemble_override = args.ensemble

    if args.arch is not None:
        ds_cfg = dataclasses.replace(ds_cfg, arch=args.arch)
    if args.rounds is not None:
        ds_cfg = dataclasses.replace(ds_cfg, n_rounds=args.rounds)

    if args.smoke:
        ds_cfg = dataclasses.replace(
            ds_cfg,
            n_unlabelled=1000,
            n_rounds=2,
            min_steps=80,
            max_steps=120,
            oof_steps=60,
        )
        seeds = (42,)
        ensemble_override = 2
        args.tier = "core"
        args.eval = True
        args.analyze = True
        args.out_dir = Path("./results_smoke")
        args.cache_dir = Path("./results_smoke/_cache")
        print("=== SMOKE TEST MODE (tiny pool, 2 rounds, 1 seed, E=2) ===")

    eff_e = 3 if ensemble_override is None else ensemble_override
    _print_env(device, ds_cfg, eff_e)

    if args.bench:
        _run_bench(ds_cfg, eff_e, args.data_dir, args.out_dir, args.cache_dir, device, use_amp)
        return

    exps: List[ExperimentConfig] = select_tier(args.tier, ensemble_override=ensemble_override)
    # Run non-control experiments first so E3 / E3b can read E2+ counts
    train_exps = [e for e in exps if e.kind in ("baseline", "self_train") and e.alias_of is None]
    ctrl_exps = [e for e in exps if e.kind in ("oracle_control", "unfiltered_control")]

    if not args.eval_only:
        print(f"\nRunning {len(train_exps)} train exp(s) + {len(ctrl_exps)} control exp(s) across {len(seeds)} seed(s): {list(seeds)}")
        for run_seed in seeds:
            seed_obj, pool = load_training_data(ds_cfg, args.data_dir, seed=run_seed)
            print(f"\n--- Seed {run_seed} (L={len(seed_obj.images)}, U={len(pool.images)}) ---")

            for exp in train_exps:
                run_self_training_experiment(
                    seed_obj=seed_obj,
                    pool=pool,
                    ds_cfg=ds_cfg,
                    exp_cfg=exp,
                    run_seed=run_seed,
                    out_dir=args.out_dir,
                    cache_dir=args.cache_dir,
                    device=device,
                    use_amp=use_amp,
                    resume=args.resume,
                )

            # Isolated control runs (E3 random REAL, E3b unfiltered pseudo)
            for exp in ctrl_exps:
                run_control_experiment(
                    seed_obj=seed_obj,
                    ds_cfg=ds_cfg,
                    exp_cfg=exp,
                    run_seed=run_seed,
                    data_dir=args.data_dir,
                    out_dir=args.out_dir,
                    device=device,
                    use_amp=use_amp,
                    resume=args.resume,
                )

    if args.eval or args.eval_only:
        print("\n=== POST-HOC ORACLE EVALUATION (Quarantined Ground Truth) ===")
        for run_seed in seeds:
            for exp in train_exps:
                evaluate_experiment_dir(
                    ds_cfg=ds_cfg,
                    exp_cfg=exp,
                    run_seed=run_seed,
                    data_dir=args.data_dir,
                    out_dir=args.out_dir,
                    device=device,
                    use_amp=use_amp,
                    prune_models=args.prune_models,
                )

    if args.analyze:
        print("\n=== AGGREGATING 3-SEED RESULTS & GENERATING PLOTS ===")
        generate_all_reports(out_dir=args.out_dir, dataset=ds_cfg.name, seeds=seeds)


if __name__ == "__main__":
    main()
