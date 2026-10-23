"""Build publication-style figures from finished experiment outputs.

Run *after* training/evaluation has finished. This is a manual, offline tool —
the training pipeline never invokes it. The figures it produces use only the
on-disk artefacts that `train.py` and `evaluate.py` already write
(`dice_per_round.csv`, per-round checkpoints, curated_examples/*.png).

Currently implemented:
    cross_method      cross-method active-learning curve from one or more
                      `dice_per_round.csv` files.

Stubs left in place for the figures the paper still needs:
    annotation_efficiency   dice-vs-annotated-slices curve.
    same_patient_rounds     same patient predicted across rounds, side-by-side.
    guided_scribble_explainer  4-panel explainer of the BALD-guided placement.

Usage:
    python scripts/make_paper_figures.py cross_method \\
        --csv results_bald_seed0/dice_per_round.csv \\
        --csv results_random_seed0/dice_per_round.csv \\
        --label BALD --label Random \\
        --output paper_figures/cross_method.png
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read_progression(csv_path):
    """Return (rounds, mean_dice) read from a dice_per_round.csv."""
    rounds, means = [], []
    with open(csv_path) as fh:
        for row in csv.DictReader(fh):
            rounds.append(int(row["round"]))
            means.append(float(row["Mean"]))
    return rounds, means


def cmd_cross_method(args):
    if len(args.csv) != len(args.label):
        raise ValueError("--csv and --label must be passed the same number of times")
    fig, ax = plt.subplots(figsize=(9, 5.5))

    series, all_vals = [], []
    for csv_path, label in zip(args.csv, args.label):
        rounds, means = _read_progression(csv_path)
        series.append((rounds, means, label))
        all_vals.extend(means)

    for i, (rounds, means, label) in enumerate(series):
        line, = ax.plot(rounds, means, marker="o", linewidth=2, markersize=5, label=label)
        # Value labels; alternate above/below per series so neighbouring curves
        # don't print their numbers on top of each other.
        dy = 7 if i % 2 == 0 else -12
        for r, v in zip(rounds, means):
            ax.annotate(f"{v:.3f}", (r, v), textcoords="offset points", xytext=(0, dy),
                        ha="center", fontsize=7, color=line.get_color())

    # Auto-zoom the y-axis to the data range (+padding) instead of a fixed 0..1
    # axis, so curves that sit in a narrow band separate and stay readable.
    lo, hi = min(all_vals), max(all_vals)
    pad = max(0.02, 0.12 * (hi - lo))
    ax.set_ylim(max(0.0, lo - pad), min(1.0, hi + pad))
    ax.set_xticks(sorted({r for rounds, _, _ in series for r in rounds}))

    ax.set_xlabel("Active-learning round")
    ax.set_ylabel("Mean Dice (val)")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.margins(x=0.06)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9, frameon=False)
    ax.set_title("Cross-method active-learning curve")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {args.output}")


def cmd_annotation_efficiency(args):
    raise NotImplementedError(
        "annotation_efficiency: derive per-round annotated-slice counts from "
        "selected_round*.csv (or recompute via h5 scribble counts) and plot "
        "Dice vs. cumulative annotated slices. Stub left for the paper pass."
    )


def cmd_same_patient_rounds(args):
    raise NotImplementedError(
        "same_patient_rounds: load one fixed test patient, run each round's "
        "checkpoint, and tile the predictions with the GT. Stub left for the "
        "paper pass."
    )


def cmd_guided_scribble_explainer(args):
    raise NotImplementedError(
        "guided_scribble_explainer: build the MRI → BALD → FG-masked BALD → "
        "guided scribble figure from one curated round/patient. Stub left for "
        "the paper pass."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("cross_method", help="Mean-Dice curves across methods.")
    p.add_argument("--csv", type=Path, action="append", required=True,
                   help="One dice_per_round.csv per method (repeat).")
    p.add_argument("--label", action="append", required=True,
                   help="Legend label for the matching --csv (repeat).")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=cmd_cross_method)

    p = sub.add_parser("annotation_efficiency", help="(stub)")
    p.set_defaults(func=cmd_annotation_efficiency)

    p = sub.add_parser("same_patient_rounds", help="(stub)")
    p.set_defaults(func=cmd_same_patient_rounds)

    p = sub.add_parser("guided_scribble_explainer", help="(stub)")
    p.set_defaults(func=cmd_guided_scribble_explainer)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
