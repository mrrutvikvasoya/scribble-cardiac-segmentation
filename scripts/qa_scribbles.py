"""Pre-training QA for a SmartScribble h5 directory.

Simulates scribbles for every slice and checks the structural properties we
care about. Catches the bugs we found this week:
  - H/W transpose mismatch between image and label (alignment correlation).
  - Under-supervised classes (stroke < MIN_STROKE_PIXELS).
  - Hidden disconnected strokes (CC count > 1 per class per slice).
  - BG cap exceeded.
  - Stray scribble values outside {0, 1, 2, 3, IGNORE_INDEX}.

Run before kicking off a training pass - exits non-zero if anything is broken.

Example:
    python scripts/qa_scribbles.py data/h5_mscmr/train --run-seed 0
    python scripts/qa_scribbles.py data/h5_mscmr/train --mode guided-random
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import label as connected_components

# Allow running from the project root without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.constants import IGNORE_INDEX
from utils.scribble_generator import (
    BG_MAX_PIXELS,
    MIN_STROKE_PIXELS,
    _mix_seeds,
    _str_to_int,
    generate_guided_scribble,
    generate_scribble_from_gt,
)

CLASS_NAMES = {0: "BG", 1: "RV", 2: "MYO", 3: "LV"}
VALID_VALUES = {0, 1, 2, 3, int(IGNORE_INDEX)}


def _alignment_score(image, label):
    """Fraction of FG-mask pixels whose intensity is above the slice median.

    The heart blood pool + myocardium is mostly above-median bright in CMR.
    Aligned data -> score about 0.75-0.90. Misaligned (transposed) data ->
    FG samples brightness uniformly -> score about 0.5. The threshold below
    (0.60) distinguishes the two regimes without flagging hard slices.
    """
    fg = label > 0
    if fg.sum() < 10 or image.std() < 1e-6:
        return float("nan")
    median = float(np.median(image))
    return float((image[fg] > median).mean())


def _stroke_degree_one_count(stroke):
    """Count degree-1 pixels (endpoints) in an 8-connected stroke mask."""
    pts = list(zip(*np.where(stroke)))
    pt_set = set(pts)
    cnt = 0
    for (y, x) in pts:
        n = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dy or dx) and (y + dy, x + dx) in pt_set:
                    n += 1
        if n == 1:
            cnt += 1
    return cnt


def qa_file(h5_path, run_seed=0, mode="centerline"):
    """Return a dict of per-file QA stats. Raises on schema violations."""
    with h5py.File(h5_path, "r") as f:
        image = np.asarray(f["image"][:])
        label = np.asarray(f["label"][:])
        scribble = np.asarray(f["scribble"][:])
        spacing = f.attrs.get("voxel_spacing")

    if image.shape != label.shape or image.shape != scribble.shape:
        raise ValueError(f"{h5_path}: image/label/scribble shape mismatch "
                         f"{image.shape}/{label.shape}/{scribble.shape}")
    if spacing is None or len(spacing) != 3:
        raise ValueError(f"{h5_path}: voxel_spacing missing or wrong length")

    Z = label.shape[0]
    patient_seed = _mix_seeds(run_seed, _str_to_int(Path(h5_path).stem))

    stats = {
        "path": str(h5_path),
        "Z": Z,
        "lens": defaultdict(list),      # class -> [stroke length per present slice]
        "ccs": defaultdict(list),       # class -> [CC count per present slice]
        "endpoints": defaultdict(list), # class -> [endpoint count per present slice]
        "bg_counts": [],
        "alignment_score": [],
        "invalid_values": set(),
        "under_supervised": defaultdict(int),  # class -> count of slices with stroke < MIN_STROKE_PIXELS
        "disconnected": defaultdict(int),       # class -> count with CC>1
    }

    for z in range(Z):
        slice_seed = _mix_seeds(patient_seed, z)
        if mode == "guided-random":
            rng = np.random.default_rng(_mix_seeds(slice_seed, 9_973))
            score_map = rng.random(label[z].shape, dtype=np.float32)
            scr, _ = generate_guided_scribble(
                label[z], score_map, slice_seed=slice_seed,
                patient_tag=f"{Path(h5_path).stem}/z{z}",
            )
        else:
            scr = generate_scribble_from_gt(label[z], slice_seed=slice_seed)
        # Schema: only legal values
        uniq = set(int(v) for v in np.unique(scr).tolist())
        stats["invalid_values"].update(uniq - VALID_VALUES)
        # BG cap
        bg = int((scr == 0).sum())
        stats["bg_counts"].append(bg)
        # Per-class structure
        for c in (1, 2, 3):
            if not (label[z] == c).any():
                continue
            stroke = (scr == c)
            n = int(stroke.sum())
            stats["lens"][c].append(n)
            if n < MIN_STROKE_PIXELS:
                stats["under_supervised"][c] += 1
            if n == 0:
                continue
            _, n_cc = connected_components(stroke, structure=np.ones((3, 3), dtype=np.uint8))
            stats["ccs"][c].append(n_cc)
            if n_cc > 1:
                stats["disconnected"][c] += 1
            stats["endpoints"][c].append(_stroke_degree_one_count(stroke))
        # Alignment correlation (catches transpose bugs)
        if (label[z] > 0).any():
            stats["alignment_score"].append(_alignment_score(image[z], label[z]))

    return stats


def _summarise(per_file_stats):
    """Aggregate across files. Returns (summary_dict, pass_bool, errors)."""
    summary = {"n_files": len(per_file_stats), "classes": {}}
    errors = []

    if not per_file_stats:
        errors.append("No h5 files matched the input directory.")
        return summary, False, errors

    for c in (1, 2, 3):
        all_lens = [n for s in per_file_stats for n in s["lens"].get(c, [])]
        all_ccs = [n for s in per_file_stats for n in s["ccs"].get(c, [])]
        all_eps = [n for s in per_file_stats for n in s["endpoints"].get(c, [])]
        under = sum(s["under_supervised"].get(c, 0) for s in per_file_stats)
        disc = sum(s["disconnected"].get(c, 0) for s in per_file_stats)
        if not all_lens:
            summary["classes"][c] = None
            continue
        present = len(all_lens)
        summary["classes"][c] = {
            "present_slices": present,
            "len_min": int(min(all_lens)),
            "len_median": int(np.median(all_lens)),
            "len_max": int(max(all_lens)),
            "under_supervised_pct": 100 * under / present,
            "disconnected_pct": 100 * disc / present,
            "cc_median": int(np.median(all_ccs)) if all_ccs else None,
            "endpoint_median": int(np.median(all_eps)) if all_eps else None,
        }

    all_bg = [n for s in per_file_stats for n in s["bg_counts"]]
    summary["bg_median"] = int(np.median(all_bg)) if all_bg else 0
    summary["bg_max"] = int(max(all_bg)) if all_bg else 0
    summary["bg_over_cap"] = sum(1 for n in all_bg if n > BG_MAX_PIXELS)

    all_align = [c for s in per_file_stats for c in s["alignment_score"] if not np.isnan(c)]
    summary["alignment_score_median"] = float(np.median(all_align)) if all_align else float("nan")
    summary["alignment_score_min"] = float(min(all_align)) if all_align else float("nan")
    summary["alignment_low_count"] = sum(1 for c in all_align if c < 0.55)

    all_invalid = set()
    for s in per_file_stats:
        all_invalid.update(s["invalid_values"])
    summary["invalid_values"] = sorted(all_invalid)

    # Failure conditions: pick reasonable strict thresholds.
    for c, cname in [(1, "RV"), (2, "MYO"), (3, "LV")]:
        cs = summary["classes"][c]
        if cs is None:
            errors.append(f"class {c} ({cname}) never appears in any slice")
            continue
        if cs["under_supervised_pct"] > 5.0:
            errors.append(f"class {c} ({cname}) under-supervised on "
                          f"{cs['under_supervised_pct']:.1f}% of slices (>5%)")
        if cs["disconnected_pct"] > 1.0:
            errors.append(f"class {c} ({cname}) stroke is disconnected on "
                          f"{cs['disconnected_pct']:.1f}% of slices (>1%)")
    if summary["bg_over_cap"] > 0:
        errors.append(f"BG count exceeds cap ({BG_MAX_PIXELS}) on "
                      f"{summary['bg_over_cap']} slices")
    if summary["invalid_values"]:
        errors.append(f"scribble has values outside {{0,1,2,3,{int(IGNORE_INDEX)}}}: "
                      f"{summary['invalid_values']}")
    if np.isnan(summary["alignment_score_median"]):
        errors.append("alignment score undefined (no FG slices?)")
    elif summary["alignment_score_median"] < 0.65:
        errors.append(f"alignment score median is "
                      f"{summary['alignment_score_median']:.3f} - image/label may "
                      f"be transposed/flipped (expected >0.65; 0.50 = random)")

    return summary, len(errors) == 0, errors


def _print_report(input_dir, summary, ok, errors, mode):
    print(f"\n=== Scribble QA: {input_dir} ({mode}) ===")
    print(f"  files: {summary['n_files']}")
    print(f"  BG: median={summary['bg_median']}  max={summary['bg_max']}  "
          f"over_cap={summary['bg_over_cap']}")
    print(f"  alignment score: median={summary['alignment_score_median']:.3f}  "
          f"min={summary['alignment_score_min']:.3f}  "
          f"low(<0.55)={summary['alignment_low_count']}  (0.50=random, ~0.80=aligned)")
    print(f"  invalid scribble values: {summary['invalid_values'] or 'none'}")
    for c, cname in [(1, "RV"), (2, "MYO"), (3, "LV")]:
        cs = summary["classes"].get(c)
        if cs is None:
            print(f"  {cname:3s}: never present"); continue
        print(f"  {cname:3s}: present_slices={cs['present_slices']:4d}  "
              f"len(min/median/max)={cs['len_min']}/{cs['len_median']}/{cs['len_max']}  "
              f"under<{MIN_STROKE_PIXELS}={cs['under_supervised_pct']:.1f}%  "
              f"disconnected={cs['disconnected_pct']:.1f}%  "
              f"cc_med={cs['cc_median']}  endpoints_med={cs['endpoint_median']}")
    print()
    if ok:
        print("PASS  all structural checks within thresholds")
    else:
        print("FAIL  issues found:")
        for e in errors:
            print(f"   - {e}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input_dir", type=Path,
                   help="Directory of h5 files (e.g. data/h5_mscmr/train).")
    p.add_argument("--run-seed", type=int, default=0,
                   help="Seed to use when simulating scribbles (default: 0). "
                        "Should match the --seed you plan to train with.")
    p.add_argument("--mode", choices=("centerline", "guided-random"),
                   default="centerline",
                   help="Scribble path to QA. guided-random uses a deterministic "
                        "random score map to exercise guided placement.")
    args = p.parse_args()

    files = sorted(args.input_dir.glob("*.h5"))
    if not files:
        print(f"No *.h5 in {args.input_dir}", file=sys.stderr)
        sys.exit(2)

    per_file = []
    for f in files:
        try:
            per_file.append(qa_file(f, run_seed=args.run_seed, mode=args.mode))
        except (KeyError, ValueError) as e:
            print(f"  [error] {f.name}: {e}", file=sys.stderr)
            sys.exit(2)

    summary, ok, errors = _summarise(per_file)
    _print_report(args.input_dir, summary, ok, errors, args.mode)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
