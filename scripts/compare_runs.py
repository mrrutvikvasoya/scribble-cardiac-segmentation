"""Paired-difference test between two per-patient Dice CSVs.

Wilcoxon signed-rank is the right choice here: paired (same patients x frames
evaluated by both methods), non-parametric (Dice is bounded, non-Gaussian),
low N (~100 paired samples).

Usage:
    python scripts/compare_runs.py A.csv B.csv [--output out.tsv]
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


CLASSES = ("RV", "MYO", "LV", "mean")


def _load(csv_path):
    """Read a per-patient CSV -> {patient_id: {RV, MYO, LV, mean}}."""
    rows = {}
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            rows[row["patient_id"]] = {c: float(row[c]) for c in CLASSES}
    if not rows:
        raise ValueError(f"{csv_path} is empty")
    return rows


def _wilcoxon_class(a_vals, b_vals):
    diff = a_vals - b_vals
    diff = diff[~np.isnan(diff)]
    if len(diff) < 5 or np.all(diff == 0):
        return {"n": int(len(diff)), "median_diff": float("nan"),
                "statistic": float("nan"), "p_value": float("nan")}
    stat, p = wilcoxon(diff, zero_method="wilcox")
    return {
        "n": int(len(diff)),
        "median_diff": float(np.median(diff)),
        "statistic": float(stat),
        "p_value": float(p),
    }


def compare(csv_a, csv_b):
    a = _load(csv_a)
    b = _load(csv_b)
    common = sorted(set(a) & set(b))
    if not common:
        raise ValueError(f"No overlapping patient_ids between {csv_a} and {csv_b}")
    if len(common) != len(a) or len(common) != len(b):
        print(f"  [warn] using {len(common)} overlapping patients "
              f"(A had {len(a)}, B had {len(b)})")

    result = {}
    for cls in CLASSES:
        a_vals = np.array([a[pid][cls] for pid in common])
        b_vals = np.array([b[pid][cls] for pid in common])
        result[cls] = {
            "mean_A": float(np.nanmean(a_vals)),
            "mean_B": float(np.nanmean(b_vals)),
            **_wilcoxon_class(a_vals, b_vals),
        }
    return result


def _print_table(result, name_a, name_b):
    hdr = f"{'class':<6} {'mean(A)':>9} {'mean(B)':>9} {'delta':>7}  {'median d':>10}  {'W':>10}  {'p-value':>10}  n"
    print(hdr)
    print("-" * len(hdr))
    for cls in CLASSES:
        r = result[cls]
        d = r["mean_A"] - r["mean_B"]
        p = r["p_value"]
        p_str = f"{p:.4g}" if not np.isnan(p) else "n/a"
        star = "*" if (not np.isnan(p) and p < 0.05) else " "
        print(f"{cls:<6} {r['mean_A']:>9.4f} {r['mean_B']:>9.4f} {d:>+7.4f}  "
              f"{r['median_diff']:>+10.4f}  {r['statistic']:>10.3g}  {p_str:>10}{star} {r['n']}")
    print(f"\n  A = {name_a}")
    print(f"  B = {name_b}")
    print("  * marks p<0.05 (two-sided Wilcoxon signed-rank)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv_a", type=Path, help="per-patient CSV for run A")
    parser.add_argument("csv_b", type=Path, help="per-patient CSV for run B")
    parser.add_argument("--output", type=Path, default=None,
                        help="Optional TSV with one row per class.")
    args = parser.parse_args()

    for p in (args.csv_a, args.csv_b):
        if not p.exists():
            raise FileNotFoundError(p)

    result = compare(args.csv_a, args.csv_b)
    _print_table(result, args.csv_a.name, args.csv_b.name)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["class", "mean_A", "mean_B", "delta", "median_diff",
                        "wilcoxon_statistic", "p_value", "n"])
            for cls in CLASSES:
                r = result[cls]
                w.writerow([
                    cls,
                    f"{r['mean_A']:.6f}", f"{r['mean_B']:.6f}",
                    f"{r['mean_A'] - r['mean_B']:+.6f}",
                    f"{r['median_diff']:+.6f}",
                    f"{r['statistic']:.6g}",
                    f"{r['p_value']:.6g}",
                    r["n"],
                ])
        print(f"\nWritten {args.output}")


if __name__ == "__main__":
    main()
