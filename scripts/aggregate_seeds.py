"""Cross-seed mean +/- std +/- 95% CI of per-patient Dice CSVs.

For each (class, seed) we compute the per-patient-mean Dice, then report the
mean / std / 95% CI across seeds. Inputs are the test_per_patient_*.csv files
written by evaluate.py.

Usage:
    python scripts/aggregate_seeds.py A_seed0.csv A_seed1.csv A_seed2.csv
"""

import argparse
import csv
from pathlib import Path

import numpy as np


DICE_CLASSES = ("RV", "MYO", "LV", "mean")
HD95_CLASSES = ("RV_hd95", "MYO_hd95", "LV_hd95")
CLASSES = DICE_CLASSES + HD95_CLASSES

# 95% CI t-multipliers for small n. n>=7 falls back to the normal approximation.
_T_MULTIPLIER = {1: 0.0, 2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57}


def _parse_cell(v):
    """Empty cells (MedPy absent / class missing in patient) become NaN."""
    if v is None or v == "":
        return float("nan")
    return float(v)


def _read_means(csv_path):
    """Per-class mean across all patients in one CSV.

    HD95 cells are allowed to be empty (NaN) — happens when MedPy is missing
    or a class is absent in a particular patient. Dice columns must be present
    in every row; missing Dice raises.
    """
    sums = {c: 0.0 for c in CLASSES}
    counts = {c: 0 for c in CLASSES}
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            for c in CLASSES:
                if c not in row:
                    continue  # back-compat: old CSVs lacked HD95 columns
                v = _parse_cell(row[c])
                if not np.isnan(v):
                    sums[c] += v
                    counts[c] += 1
    if any(counts[c] == 0 for c in DICE_CLASSES):
        raise ValueError(f"{csv_path} has no usable Dice rows")
    return {
        c: (sums[c] / counts[c]) if counts[c] > 0 else float("nan")
        for c in CLASSES
    }


def aggregate(paths):
    """Return {class: {seeds, mean, std, ci95, n}}.

    Seeds where a class has NaN (e.g. HD95 missing because MedPy wasn't
    installed for that run) are dropped from that class's aggregate only.
    """
    seed_means = [_read_means(p) for p in paths]
    out = {}
    for cls in CLASSES:
        vals = np.array([sm[cls] for sm in seed_means])
        finite = vals[~np.isnan(vals)]
        n = int(len(finite))
        if n == 0:
            out[cls] = {"seeds": [float(v) for v in vals],
                        "mean": float("nan"), "std": float("nan"),
                        "ci95": float("nan"), "n": 0}
            continue
        mean = float(finite.mean())
        std = float(finite.std(ddof=1)) if n > 1 else 0.0
        t_mult = _T_MULTIPLIER.get(n, 1.96)
        ci95 = float(t_mult * std / np.sqrt(n)) if n > 1 else 0.0
        out[cls] = {
            "seeds": [float(v) for v in vals],
            "mean": mean,
            "std": std,
            "ci95": ci95,
            "n": n,
        }
    return out


def _print_table(agg, paths):
    print(f"Aggregating {len(paths)} seed(s):")
    for p in paths:
        print(f"  - {p}")
    print()
    hdr = f"{'class':<6} {'mean':>9} {'+/- std':>9} {'+/- 95% CI':>10}  individual seeds"
    print(hdr)
    print("-" * len(hdr))
    for cls in CLASSES:
        r = agg[cls]
        seeds_str = "  ".join(f"{v:.4f}" for v in r["seeds"])
        print(f"{cls:<6} {r['mean']:>9.4f} {r['std']:>9.4f} {r['ci95']:>10.4f}  {seeds_str}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv_paths", nargs="+", type=Path,
                        help="One per-patient CSV per seed.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Optional TSV with one row per class.")
    args = parser.parse_args()

    for p in args.csv_paths:
        if not p.exists():
            raise FileNotFoundError(p)

    agg = aggregate(args.csv_paths)
    _print_table(agg, args.csv_paths)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["class", "n_seeds", "mean", "std", "ci95"] +
                       [f"seed_{i}" for i in range(len(args.csv_paths))])
            for cls in CLASSES:
                r = agg[cls]
                w.writerow([cls, r["n"], f"{r['mean']:.6f}", f"{r['std']:.6f}",
                            f"{r['ci95']:.6f}"] + [f"{v:.6f}" for v in r["seeds"]])
        print(f"\nWritten {args.output}")


if __name__ == "__main__":
    main()
