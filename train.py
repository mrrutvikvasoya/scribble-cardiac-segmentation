"""SmartScribble training entry point.

Round 0 picks `initial_pool` files at random, simulates centerline scribbles,
and trains a U-Net under partial-CE + masked-Dice supervision. Rounds 1..N
add new patients to the pool - ranked by BALD (`--mode bald`) or sampled
uniformly (`--mode random`).

Output paths are dataset/mode/seed-suffixed so runs never overwrite each other.
"""

import argparse
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

import h5py

from core.active_learning_loop import SUPPORTED_MODES, run_active_learning
from core.trainer import run_visualizations, train_one_round
from models.dropout_unet import DropoutUNet
from utils.constants import IGNORE_INDEX
from utils.metrics import evaluate_dice_per_class
from utils.paths import is_augmentation_enabled, run_suffix
from utils.scribble_generator import write_scribbles_to_h5
from utils.visualization import save_dice_progression


def _reset_scribbles(h5_paths):
    """Clear scribble arrays back to IGNORE_INDEX in every training h5.

    Train .h5 files are mutated in place during a run (write_scribbles_to_h5
    fills the picked subset). Without resetting, stale scribbles from a
    previous run remain on disk for files this run does not pick - a schema
    violation that confuses any consumer expecting the documented
    "all-255 initially" contract.
    """
    for path in h5_paths:
        with h5py.File(path, "r+") as f:
            f["scribble"][...] = IGNORE_INDEX


class _Tee:
    """Duplicate stdout/stderr writes into a log file."""

    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for s in self._streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self._streams:
            s.flush()


def _start_logging(log_dir, tag):
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"train_{tag}_{datetime.now():%Y%m%d_%H%M%S}.log"
    log_file = open(log_path, "w", buffering=1)
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)
    return log_path


def _parse_cli():
    parser = argparse.ArgumentParser(description="SmartScribble training entry point.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"),
                        help="YAML config (default: configs/config.yaml; use configs/config_mscmr.yaml for MSCMRseg).")
    parser.add_argument("--mode", choices=SUPPORTED_MODES, default=None,
                        help="Override active_learning.selection_mode.")
    parser.add_argument("--experiment", type=str, default=None,
                        help="Tag for output folders (replaces the mode suffix).")
    parser.add_argument("--seed", type=int, default=None,
                        help="Override training.seed; output folders include the resolved seed.")
    return parser.parse_args()


def _seed_everything(seed):
    """Seed torch/numpy/random and force deterministic cuDNN.

    When augmentation is enabled, `utils.dataset` reseeds each DataLoader
    worker through its `worker_init_fn` so per-worker NumPy state is mixed
    from the seed set here. cuDNN convolutions, however, are non-deterministic
    by default - without these two lines, two runs with the same seed can
    diverge on GPU even when every other RNG is fixed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _resolve_output_paths(base, suffix):
    ckpt_dir = base / f"checkpoints{suffix}"
    vis_root = base / f"visualization{suffix}"
    results_dir = base / f"results{suffix}"
    log_dir = base / "logs"
    for d in (ckpt_dir, vis_root, results_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    return ckpt_dir, vis_root, results_dir, log_dir


def _build_dice_progression(model, ckpt_dir, val_paths, device, num_rounds):
    """Reload each round's checkpoint and compute per-class Dice."""
    breakdowns = []
    for r in range(num_rounds + 1):
        ckpt = ckpt_dir / f"round{r}_best.pth"
        if not ckpt.exists():
            print(f"  [warn] missing checkpoint {ckpt} - skipping in progression chart")
            continue
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        breakdown = evaluate_dice_per_class(model, val_paths, device)
        breakdowns.append(breakdown)
        print(f"  Round {r}: " + "  ".join(f"{k}={v:.3f}" for k, v in breakdown.items()))
    return breakdowns


def main():
    base = Path(__file__).parent
    args = _parse_cli()
    cfg_path = args.config if args.config.is_absolute() else base / args.config
    with open(cfg_path) as fh:
        cfg = yaml.safe_load(fh)

    mode = args.mode or cfg["active_learning"].get("selection_mode", "bald")
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"selection_mode must be one of {SUPPORTED_MODES}, got {mode!r}")
    experiment = (args.experiment or cfg.get("experiment", "") or "").strip()
    dataset_tag = (cfg.get("dataset") or "").strip()
    seed = int(args.seed) if args.seed is not None else int(cfg["training"].get("seed", 42))
    seed_from_cli = args.seed is not None
    cfg["training"]["seed"] = seed   # resolved seed so AL selection sees the CLI override
    _seed_everything(seed)
    augment = is_augmentation_enabled(cfg)

    suffix = run_suffix(mode, experiment, seed, seed_from_cli, dataset_tag, augment=augment)
    ckpt_dir, vis_root, results_dir, log_dir = _resolve_output_paths(base, suffix)
    log_path = _start_logging(log_dir, suffix.lstrip("_") or mode)

    print(f"Config      : {cfg_path}")
    print(f"Dataset tag : {dataset_tag or '<acdc>'}")
    print(f"Mode        : {mode}")
    print(f"Experiment  : {experiment or '<none>'}")
    print(f"Augmentation: {augment}")
    print(f"Seed        : {seed}{' (from --seed)' if seed_from_cli else ''}")
    print(f"Checkpoints -> {ckpt_dir}")
    print(f"Visuals     -> {vis_root}")
    print(f"Results     -> {results_dir}")
    print(f"Logging to  -> {log_path}\n")

    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")
    num_classes = cfg["data"]["num_classes"]
    initial_pool = cfg["active_learning"]["initial_pool"]
    num_rounds = cfg["active_learning"]["num_rounds"]

    train_dir = base / cfg["data"]["train_dir"]
    val_dir = base / cfg["data"]["val_dir"]
    all_train = sorted(train_dir.glob("*.h5"))
    all_val = sorted(val_dir.glob("*.h5"))

    print(f"Resetting scribbles to IGNORE_INDEX in {len(all_train)} train files ...")
    _reset_scribbles(all_train)

    pool_paths = random.sample(all_train, min(initial_pool, len(all_train)))
    max_stroke_length = int((cfg.get("scribble") or {}).get("max_stroke_length", 25))

    print(f"Round 0 - annotating {len(pool_paths)} files with simulated scribbles ...")
    total_annotated = sum(
        write_scribbles_to_h5(p, max_stroke_length=max_stroke_length, run_seed=seed)
        for p in pool_paths
    )
    print(f"  Scribbled slices: {total_annotated}\n")

    model = DropoutUNet(
        in_channels=cfg["model"]["in_channels"],
        num_classes=num_classes,
        features=cfg["model"]["features"],
        dropout_p=cfg["model"]["dropout_p"],
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training on {device}\n")

    _, losses, val_dices = train_one_round(
        model=model,
        train_paths=pool_paths,
        val_paths=all_val,
        cfg=cfg,
        checkpoint_path=ckpt_dir / "round0_best.pth",
        round_idx=0,
    )
    run_visualizations(
        model=model,
        val_paths=all_val,
        pool_paths=pool_paths,
        cfg=cfg,
        device=device,
        round_idx=0,
        vis_root=vis_root,
        ckpt_dir=ckpt_dir,
        losses=losses,
        val_dices=val_dices,
    )

    run_active_learning(
        model=model,
        pool_paths=pool_paths,
        all_train_paths=all_train,
        all_val_paths=all_val,
        cfg=cfg,
        device=device,
        vis_root=vis_root,
        ckpt_dir=ckpt_dir,
        results_dir=results_dir,
        mode=mode,
    )

    print("\n=== Building dice progression summary ===")
    breakdowns = _build_dice_progression(model, ckpt_dir, all_val, device, num_rounds)
    if breakdowns:
        save_dice_progression(
            breakdowns=breakdowns,
            out_path=vis_root / "dice_per_round.png",
            csv_path=results_dir / "dice_per_round.csv",
            title=f"Dice progression - {mode} selection",
        )


if __name__ == "__main__":
    main()
