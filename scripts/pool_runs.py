"""Paired Wilcoxon across multiple seeds, with two reportable statistics.

`compare_runs.py` handles a single (A, B) per-patient CSV pair. The pooled
numbers in an older README results section - `+0.069  282 / 300  p = 2.3e-48` - pool three A/B
pairs into one signed-rank test. Pooling that way *under-states* the
correlation across seeds (the same patient appears once per seed), so the
p-value is anti-conservative.

This script reports BOTH:

  1. Per-patient seed-averaged (primary, defensible). Each patient gets a
     single Dice = mean over the seeds in which it appears; the test is on
     n = unique patients. This is the right test for "BALD beats Random on
     the average patient."

  2. Pooled across seeds (secondary, more aggressive). Each (patient, seed)
     is one observation; n = seeds x patients. This is what older numbers
     used; keep it for backwards compatibility.

Usage:
    python scripts/pool_runs.py \\
        --pair seed0/A.csv seed0/B.csv \\
        --pair seed1/A.csv seed1/B.csv \\
        --pair seed2/A.csv seed2/B.csv \\
        [--output results/<ds>_<A>_vs_<B>_pooled.tsv]
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


DICE_CLASSES = ("RV", "MYO", "LV", "mean")
HD95_CLASSES = ("RV_hd95", "MYO_hd95", "LV_hd95")
CLASSES = DICE_CLASSES + HD95_CLASSES


def _lower_is_better(cls):
    """HD95 is a distance — lower is better. Dice — higher is better."""
    return cls.endswith("_hd95")


def _parse_cell(v):
    """Empty cells become NaN (HD95 absent or class missing in patient)."""
    if v is None or v == "":
        return float("nan")
    return float(v)


def _load(csv_path):
    rows = {}
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            rows[row["patient_id"]] = {
                c: _parse_cell(row[c]) if c in row else float("nan")
                for c in CLASSES
            }
    if not rows:
        raise ValueError(f"{csv_path} is empty")
    return rows


def _wilcoxon_summary(a_vals, b_vals, lower_better=False):
    diff = a_vals - b_vals
    diff = diff[~np.isnan(diff)]
    n = int(len(diff))
    # wins_A counts the direction that means "A is better": positive diff for
    # Dice (higher is better), negative diff for HD95 (lower is better).
    a_better = (diff < 0) if lower_better else (diff > 0)
    if n < 5 or np.all(diff == 0):
        return {"n": n, "wins_A": int(a_better.sum()),
                "mean_diff": float("nan"),
                "median_diff": float("nan"),
                "statistic": float("nan"),
                "p_value": float("nan")}
    stat, p = wilcoxon(diff, zero_method="wilcox")
    return {
        "n": n,
        "wins_A": int(a_better.sum()),
        "mean_diff": float(diff.mean()),
        "median_diff": float(np.median(diff)),
        "statistic": float(stat),
        "p_value": float(p),
    }


def _summarise(label, a_vals_by_class, b_vals_by_class):
    """Build {class: {mean_A, mean_B, n, wins_A, mean_diff, median_diff, statistic, p_value}}."""
    out = {}
    for c in CLASSES:
        a_arr = np.asarray(a_vals_by_class[c], dtype=float)
        b_arr = np.asarray(b_vals_by_class[c], dtype=float)
        out[c] = {
            "mean_A": float(np.nanmean(a_arr)) if a_arr.size else float("nan"),
            "mean_B": float(np.nanmean(b_arr)) if b_arr.size else float("nan"),
            **_wilcoxon_summary(a_arr, b_arr, lower_better=_lower_is_better(c)),
        }
    return label, out


def analyse(pairs):
    """Run both seed-averaged and pooled tests; return (averaged, pooled, n_seeds, total)."""
    per_patient_a = {}  # patient_id -> {class: [seed_values]}
    per_patient_b = {}
    pooled_a = {c: [] for c in CLASSES}
    pooled_b = {c: [] for c in CLASSES}
    seed_used = 0
    total_pairs = 0

    for csv_a, csv_b in pairs:
        a = _load(csv_a)
        b = _load(csv_b)
        common = sorted(set(a) & set(b))
        if not common:
            raise ValueError(f"No overlapping patient_ids between {csv_a} and {csv_b}")
        total_pairs += len(common)
        for pid in common:
            per_patient_a.setdefault(pid, {c: [] for c in CLASSES})
            per_patient_b.setdefault(pid, {c: [] for c in CLASSES})
            for c in CLASSES:
                per_patient_a[pid][c].append(a[pid][c])
                per_patient_b[pid][c].append(b[pid][c])
                pooled_a[c].append(a[pid][c])
                pooled_b[c].append(b[pid][c])
        seed_used += 1

    # Seed-averaged: one Dice per (patient, class), averaged across that
    # patient's seeds (typically all 3).
    avg_a = {c: [] for c in CLASSES}
    avg_b = {c: [] for c in CLASSES}
    for pid in sorted(per_patient_a):
        for c in CLASSES:
            avg_a[c].append(float(np.nanmean(per_patient_a[pid][c])))
            avg_b[c].append(float(np.nanmean(per_patient_b[pid][c])))

    _, averaged = _summarise("seed-averaged", avg_a, avg_b)
    _, pooled   = _summarise("pooled",        pooled_a, pooled_b)
    return averaged, pooled, seed_used, total_pairs


def _print_block(title, result, n_label):
    hdr = (f"{'class':<6} {'mean(A)':>9} {'mean(B)':>9} {'delta':>9} "
           f"{'median d':>10}  {'wins A':>10}  {'p-value':>10}  n")
    print(f"\n=== {title} ({n_label}) ===")
    print(hdr)
    print("-" * len(hdr))
    for c in CLASSES:
        r = result[c]
        d = r["mean_A"] - r["mean_B"]
        p = r["p_value"]
        p_str = f"{p:.4g}" if not np.isnan(p) else "n/a"
        star = "*" if (not np.isnan(p) and p < 0.05) else " "
        wins_str = f"{r['wins_A']} / {r['n']}"
        print(f"{c:<6} {r['mean_A']:>9.4f} {r['mean_B']:>9.4f} {d:>+9.4f} "
              f"{r['median_diff']:>+10.4f}  {wins_str:>10}  {p_str:>10}{star} {r['n']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pair", action="append", nargs=2, metavar=("CSV_A", "CSV_B"),
                        required=True, help="One per-seed pair; pass --pair multiple times.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Optional TSV with one row per (analysis, class).")
    args = parser.parse_args()

    pairs = [(Path(a), Path(b)) for a, b in args.pair]
    for a, b in pairs:
        for p in (a, b):
            if not p.exists():
                raise FileNotFoundError(p)

    averaged, pooled, n_seeds, total = analyse(pairs)
    print(f"Loaded {n_seeds} seed pair(s); total paired observations across seeds = {total}.")
    _print_block("Seed-averaged Wilcoxon", averaged,
                 "one row per patient - primary, defensible test")
    _print_block("Pooled-across-seeds Wilcoxon", pooled,
                 "one row per (patient, seed) - anti-conservative; secondary")
    print("\n  * marks p<0.05 (two-sided Wilcoxon signed-rank)")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["analysis", "class", "mean_A", "mean_B", "delta",
                        "median_diff", "wins_A", "n",
                        "wilcoxon_statistic", "p_value"])
            for label, block in (("seed_averaged", averaged), ("pooled", pooled)):
                for c in CLASSES:
                    r = block[c]
                    w.writerow([
                        label, c,
                        f"{r['mean_A']:.6f}", f"{r['mean_B']:.6f}",
                        f"{r['mean_A'] - r['mean_B']:+.6f}",
                        f"{r['median_diff']:+.6f}",
                        r["wins_A"], r["n"],
                        f"{r.get('statistic', float('nan')):.6g}",
                        f"{r['p_value']:.6g}",
                    ])
        print(f"\nWritten {args.output}")


if __name__ == "__main__":
    main()
