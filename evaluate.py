"""Evaluate a trained checkpoint on the held-out test set.

Writes two files under results[_<suffix>]/:
    test_metrics_<ckpt>.json     - per-patient + summary stats
    test_per_patient_<ckpt>.csv  - one row per patient x frame

Usage examples:
    python evaluate.py                                 # default config
    python evaluate.py --mode random
    python evaluate.py --seed 1
    python evaluate.py --round 2
    python evaluate.py --checkpoint <path>             # explicit checkpoint
"""

import argparse
import csv
import json
import math
import warnings
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from core.active_learning_loop import SUPPORTED_MODES
from models.dropout_unet import DropoutUNet
from utils.constants import CLASS_NAMES
from utils.paths import is_augmentation_enabled, run_suffix
from utils.visualization import save_test_prediction


try:
    from medpy.metric.binary import hd95 as _hd95
    HAS_MEDPY = True
except ImportError:
    HAS_MEDPY = False


def _dice(pred, target, smooth=1e-6):
    inter = float((pred & target).sum())
    denom = float(pred.sum() + target.sum())
    return (2 * inter + smooth) / (denom + smooth) if denom > 0 else 0.0


def _image_diagonal_mm(shape, voxel_spacing):
    """Worst-case HD95 penalty - physical diagonal of the volume in mm."""
    return float(np.sqrt(sum((s * sp) ** 2 for s, sp in zip(shape, voxel_spacing))))


def _hd95_safe(pred, target, voxel_spacing, patient_id=None, class_name=None):
    """HD95 with a deterministic penalty for empty predictions.

    Returning NaN here used to bias the summary: a model that predicted no
    pixels for a class was silently dropped from the HD95 average, so the
    worst failures vanished from the reported number. Pred-empty + target-
    present is now penalised with the image diagonal in mm - finite, large,
    and consistent across the dataset. Target-absent stays NaN since HD is
    undefined there. Other MedPy failures on non-empty masks are warned and
    penalised rather than silently removed from the aggregate.
    """
    if not target.any():
        return float("nan")
    if not pred.any():
        return _image_diagonal_mm(target.shape, voxel_spacing)
    try:
        return float(_hd95(pred, target, voxelspacing=voxel_spacing))
    except Exception as exc:
        context = " ".join(str(x) for x in (patient_id, class_name) if x)
        if context:
            context = f" for {context}"
        warnings.warn(
            f"HD95 failed{context}: {exc}; using image diagonal penalty.",
            RuntimeWarning,
        )
        return _image_diagonal_mm(target.shape, voxel_spacing)


@torch.no_grad()
def _predict_volume(model, image, device, batch_size=8):
    """Batched argmax inference over all Z slices of one volume."""
    chunks = []
    for start in range(0, image.shape[0], batch_size):
        chunk = image[start:start + batch_size]
        t = torch.from_numpy(chunk).unsqueeze(1).float().to(device)
        chunks.append(model(t).argmax(dim=1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def evaluate_test_set(model, test_dir, device,
                      default_voxel_spacing=(10.0, 1.367, 1.367),
                      vis_out_dir=None):
    """Per-class Dice + HD95 over every test patient's volume.

    Voxel spacing is read from each h5's `voxel_spacing` attribute (written
    by `preprocess.py` / `preprocess_mscmr.py`); falls back to
    `default_voxel_spacing` only if the attribute is missing.

    Spacing axis order is (sz, sy, sx) - same axis order as the stored
    (Z, H, W) volume - so MedPy reads it positionally without reinterpreting.
    The previous hardcoded `(1.367, 1.367, 10.0)` accidentally fed slice
    thickness in place of in-plane spacing and inflated HD95.

    If `vis_out_dir` is set, also writes one MRI / GT / Prediction / Error
    PNG per patient (mid-volume slice).
    """
    test_files = sorted(test_dir.glob("*.h5"))
    if not test_files:
        raise FileNotFoundError(f"No .h5 files in {test_dir}")

    dice_acc = {c: [] for c in CLASS_NAMES}
    hd95_acc = {c: [] for c in CLASS_NAMES}
    per_patient = {}

    model.eval()
    for path in test_files:
        with h5py.File(path, "r") as f:
            image = f["image"][:]
            label = f["label"][:]
            spacing = tuple(f.attrs["voxel_spacing"]) if "voxel_spacing" in f.attrs \
                else default_voxel_spacing

        pred = _predict_volume(model, image, device)

        if vis_out_dir is not None:
            mid = image.shape[0] // 2
            save_test_prediction(
                image=image[mid],
                label=label[mid].astype(np.int64),
                pred=pred[mid].astype(np.int64),
                patient_id=path.stem,
                out_dir=vis_out_dir,
            )

        entry = {}
        per_class_dice = []
        for c, name in CLASS_NAMES.items():
            p_mask = (pred == c)
            t_mask = (label == c)
            if not t_mask.any():
                entry[name] = {"dice": float("nan"), "hd95": float("nan")}
                continue
            d = _dice(p_mask, t_mask)
            h = (_hd95_safe(p_mask, t_mask, spacing,
                            patient_id=path.stem, class_name=name)
                 if HAS_MEDPY else float("nan"))
            entry[name] = {"dice": d, "hd95": h}
            dice_acc[c].append(d)
            per_class_dice.append(d)
            if not np.isnan(h):
                hd95_acc[c].append(h)

        entry["mean"] = float(np.mean(per_class_dice)) if per_class_dice else float("nan")
        per_patient[path.stem] = entry
        print(f"  {path.stem:<28}  " + "  ".join(
            f"{n}: dice={entry[n]['dice']:.3f}" for n in CLASS_NAMES.values()
        ) + f"   mean={entry['mean']:.3f}")

    summary = {
        name: {
            "dice_mean": float(np.mean(dice_acc[c])) if dice_acc[c] else float("nan"),
            "dice_std":  float(np.std(dice_acc[c])) if dice_acc[c] else float("nan"),
            "hd95_mean": float(np.mean(hd95_acc[c])) if hd95_acc[c] else float("nan"),
            "hd95_std":  float(np.std(hd95_acc[c])) if hd95_acc[c] else float("nan"),
        }
        for c, name in CLASS_NAMES.items()
    }
    # Mean is the average of per-patient macro Dice (each patient's own mean
    # across the FG classes present in its GT) - matches the per-patient
    # 'mean' field and stays consistent if any class is absent in some volume.
    patient_means = [
        e["mean"] for e in per_patient.values()
        if not math.isnan(e["mean"])
    ]
    summary["Mean"] = {
        "dice_mean": float(np.mean(patient_means)) if patient_means else float("nan"),
        "dice_std":  float(np.std(patient_means)) if patient_means else float("nan"),
    }
    return {"per_patient": per_patient, "summary": summary}


def _nan_to_none(obj):
    """Recursively replace NaN floats with None so the result serialises to valid JSON."""
    if isinstance(obj, float):
        return None if math.isnan(obj) else obj
    if isinstance(obj, dict):
        return {k: _nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_nan_to_none(v) for v in obj]
    return obj


def _fmt(v, prec=6):
    """Empty cell for NaN so downstream scripts can filter cleanly."""
    if isinstance(v, float) and math.isnan(v):
        return ""
    return f"{v:.{prec}f}"


def _write_per_patient_csv(result, csv_path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["patient_id", "RV", "MYO", "LV", "mean",
                         "RV_hd95", "MYO_hd95", "LV_hd95"])
        for pid, entry in result["per_patient"].items():
            writer.writerow([
                pid,
                _fmt(entry["RV"]["dice"]),
                _fmt(entry["MYO"]["dice"]),
                _fmt(entry["LV"]["dice"]),
                _fmt(entry["mean"]),
                _fmt(entry["RV"]["hd95"], prec=4),
                _fmt(entry["MYO"]["hd95"], prec=4),
                _fmt(entry["LV"]["hd95"], prec=4),
            ])


def _resolve_paths(args, cfg, base):
    """Return (checkpoint_path, results_dir) honouring dataset / mode / experiment / seed."""
    if args.checkpoint is not None:
        ckpt = Path(args.checkpoint).resolve()
        results_dir_name = ckpt.parent.name.replace("checkpoints", "results", 1)
        return ckpt, base / results_dir_name

    mode = args.mode or cfg["active_learning"].get("selection_mode", "bald")
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"--mode must be one of {SUPPORTED_MODES}, got {mode!r}")
    suffix = run_suffix(
        mode=mode,
        experiment=(args.experiment or cfg.get("experiment", "") or "").strip(),
        seed=args.seed if args.seed is not None else int(cfg["training"].get("seed", 42)),
        seed_from_cli=args.seed is not None,
        dataset_tag=(cfg.get("dataset") or "").strip(),
        augment=is_augmentation_enabled(cfg),
    )
    ckpt_dir = base / f"checkpoints{suffix}"
    results_dir = base / f"results{suffix}"
    r = args.round if args.round is not None else cfg["active_learning"]["num_rounds"]
    return ckpt_dir / f"round{r}_best.pth", results_dir


def main():
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on the held-out test set.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"),
                        help="YAML config (default: configs/config.yaml; use configs/config_mscmr.yaml for MSCMRseg).")
    parser.add_argument("--mode", choices=SUPPORTED_MODES, default=None)
    parser.add_argument("--experiment", type=str, default=None,
                        help="Match --experiment from train.py.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Match --seed from train.py.")
    parser.add_argument("--round", type=int, default=None,
                        help="Round index to evaluate (defaults to active_learning.num_rounds).")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Explicit checkpoint path (overrides every other flag).")
    parser.add_argument("--test_dir", type=Path, default=None,
                        help="h5 test directory (defaults to data.test_dir).")
    parser.add_argument("--save_visuals", action="store_true",
                        help="Also save per-patient MRI/GT/Pred/Error PNGs "
                             "under results*/test_predictions/. Off by default.")
    args = parser.parse_args()

    base = Path(__file__).parent
    cfg_path = args.config if args.config.is_absolute() else base / args.config
    with open(cfg_path) as fh:
        cfg = yaml.safe_load(fh)

    ckpt_path, results_dir = _resolve_paths(args, cfg, base)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    test_dir = args.test_dir or (base / cfg["data"]["test_dir"])
    if not test_dir.exists():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")
    model = DropoutUNet(
        in_channels=cfg["model"]["in_channels"],
        num_classes=cfg["data"]["num_classes"],
        features=cfg["model"]["features"],
        dropout_p=cfg["model"]["dropout_p"],
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    vis_out_dir = results_dir / "test_predictions" if args.save_visuals else None

    print(f"Evaluating {ckpt_path}")
    print(f"  test set    : {test_dir}")
    print(f"  results dir : {results_dir}")
    print(f"  vis dir     : {vis_out_dir if vis_out_dir is not None else '<off - pass --save_visuals to enable>'}")
    print(f"  HD95 enabled: {HAS_MEDPY}\n")
    result = evaluate_test_set(model, test_dir, device, vis_out_dir=vis_out_dir)

    print("\n=== Test-set summary ===")
    for name, stats in result["summary"].items():
        line = f"  {name:<5} dice={stats['dice_mean']:.4f}"
        if "dice_std" in stats:
            line += f" +/- {stats['dice_std']:.4f}"
        if "hd95_mean" in stats and not np.isnan(stats["hd95_mean"]):
            line += f"   HD95={stats['hd95_mean']:.2f} +/- {stats['hd95_std']:.2f} mm"
        print(line)

    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"test_metrics_{ckpt_path.stem}.json"
    csv_path = results_dir / f"test_per_patient_{ckpt_path.stem}.csv"
    with open(json_path, "w") as fh:
        json.dump(_nan_to_none(result), fh, indent=2, allow_nan=False)
    _write_per_patient_csv(result, csv_path)
    print("\nWritten:")
    print(f"  {json_path}")
    print(f"  {csv_path}")


if __name__ == "__main__":
    main()
