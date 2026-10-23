"""Generate results figures from the seed-aggregated paper_stats TSVs.

Two figures, both built only from real 3-seed numbers:
  fig_effects.png   - isolated effect (Delta mean Dice) of each design choice,
                      ACDC + MSCMR, with Wilcoxon significance stars.
  fig_meandice.png  - per-method mean Dice with 95% CI, per dataset, with the
                      two all-volume ceilings drawn as reference lines.

No per-case data is used (it is not in this snapshot); everything comes from
paper_stats/agg_*.tsv and paper_stats/*_vs_*.tsv.
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

PS = os.path.join(os.path.dirname(__file__), "..", "paper_stats")
OUT = os.path.join(os.path.dirname(__file__), "..", "paper_figures")

ACDC_C = "#1f77b4"
MSCMR_C = "#d62728"


def read_pair(name):
    """seed-averaged 'mean' row -> (delta, p_value)."""
    with open(os.path.join(PS, name)) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["analysis"] == "seed_averaged" and row["class"] == "mean":
                return float(row["delta"]), float(row["p_value"])
    raise ValueError(f"no seed_averaged/mean row in {name}")


def read_agg(name):
    """'mean' class row -> (mean, ci95)."""
    with open(os.path.join(PS, name)) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["class"] == "mean":
                return float(row["mean"]), float(row["ci95"])
    raise ValueError(f"no mean row in {name}")


def stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 5e-2 else "n.s."


# ---------------------------------------------------------------- effects plot
CONTRASTS = [
    ("Augmentation: on vs off",
     "bald_aug_vs_bald_noaug.tsv", "mscmr_bald_aug_vs_bald_noaug.tsv"),
    ("Model-free vs centerline placement",
     "edge_distance_vs_random_aug.tsv", "mscmr_edge_distance_vs_random_aug.tsv"),
    ("BALD vs centerline placement (random sel.)",
     "random_bald_vs_random_aug.tsv", "mscmr_random_bald_vs_random_aug.tsv"),
    ("Guided vs centerline placement (BALD sel.)",
     "bald_vs_bald_centerline_aug.tsv", "mscmr_bald_vs_bald_centerline_aug.tsv"),
    ("Selection: BALD vs random ranking",
     "bald_vs_random_bald_aug.tsv", "mscmr_bald_vs_random_bald_aug.tsv"),
    ("Placement signal: uncertainty vs model-free",
     "random_bald_vs_edge_distance_aug.tsv", "mscmr_random_bald_vs_edge_distance_aug.tsv"),
    ("Uncertainty: epistemic (BALD) vs total (entropy)",
     "bald_vs_entropy_aug.tsv", "mscmr_bald_vs_entropy_aug.tsv"),
]


def effects_fig():
    n = len(CONTRASTS)
    ys = np.arange(n)[::-1]            # first contrast at the top
    off = 0.15
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    # shading: top 4 = choices that help, bottom 3 = choices with ~no effect
    ax.axhspan(2.5, n - 0.4, color="#e8f4ea", zorder=0)
    ax.axhspan(-0.6, 2.5, color="#f7ecec", zorder=0)
    for i, (label, fa, fb) in enumerate(CONTRASTS):
        y = ys[i]
        da, pa = read_pair(fa)
        db, pb = read_pair(fb)
        ax.plot(da, y + off, "o", color=ACDC_C, ms=7, zorder=3)
        ax.plot(db, y - off, "s", color=MSCMR_C, ms=7, zorder=3)
        ax.annotate(f"{da:+.3f} {stars(pa)}", (da, y + off),
                    textcoords="offset points", xytext=(8, 2),
                    fontsize=7.5, color=ACDC_C, va="center")
        ax.annotate(f"{db:+.3f} {stars(pb)}", (db, y - off),
                    textcoords="offset points", xytext=(8, -2),
                    fontsize=7.5, color=MSCMR_C, va="center")
    ax.axvline(0, color="0.35", lw=1, ls="--")
    ax.set_yticks(ys)
    ax.set_yticklabels([c[0] for c in CONTRASTS], fontsize=9)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(-0.035, 0.085)
    ax.set_xlabel(r"$\Delta$ mean Dice (A $-$ B), seed-averaged")
    ax.set_title("Isolated effect of each design choice on mean Dice")
    ax.legend([Line2D([], [], marker="o", color=ACDC_C, ls="", ms=7),
               Line2D([], [], marker="s", color=MSCMR_C, ls="", ms=7)],
              ["ACDC", "MS-CMRSeg"], loc="lower right", fontsize=9, frameon=True)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_effects.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


# --------------------------------------------------------------- mean-Dice bars
ACDC_METHODS = [
    ("Random (centerline)", "agg_random_aug.tsv"),
    ("BALD sel. + centerline", "agg_bald_centerline_aug.tsv"),
    ("Entropy", "agg_entropy_aug.tsv"),
    ("Random + boundary", "agg_edge_distance_aug.tsv"),
    ("Random + BALD-place", "agg_random_bald_aug.tsv"),
    ("BALD (sel. + place)", "agg_bald_aug.tsv"),
]
MSCMR_METHODS = [
    ("Random (centerline)", "agg_mscmr_random_aug.tsv"),
    ("BALD sel. + centerline", "agg_mscmr_bald_centerline_aug.tsv"),
    ("Entropy", "agg_mscmr_entropy_aug.tsv"),
    ("Random + boundary", "agg_mscmr_edge_distance_aug.tsv"),
    ("Random + BALD-place", "agg_mscmr_random_bald_aug.tsv"),
    ("BALD (sel. + place)", "agg_mscmr_bald_aug.tsv"),
]


def _bars(ax, methods, ceil_cl_file, ceil_bald_file, title, xlim):
    means, cis = [], []
    for _, fn in methods:
        m, c = read_agg(fn)
        means.append(m)
        cis.append(c)
    y = np.arange(len(methods))[::-1]
    ax.barh(y, means, xerr=cis, color="#4c72b0", alpha=0.85, height=0.6,
            capsize=3, zorder=3)
    ccl = read_agg(ceil_cl_file)[0]
    cba = read_agg(ceil_bald_file)[0]
    ax.axvline(ccl, color="0.3", ls="--", lw=1.1, zorder=2)
    ax.axvline(cba, color=MSCMR_C, ls=":", lw=1.3, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels([m[0] for m in methods], fontsize=9)
    ax.set_xlim(*xlim)
    ax.set_xlabel("Mean Dice (95% CI)")
    ax.set_title(title, fontsize=11)
    for yy, m in zip(y, means):
        ax.text(m + 0.0015, yy, f"{m:.3f}", va="center", fontsize=8)


def meandice_fig():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    _bars(axes[0], ACDC_METHODS, "agg_fullsup_random_aug.tsv",
          "agg_acdcfull_bald_aug.tsv", "ACDC (100/160 volumes)", (0.79, 0.905))
    _bars(axes[1], MSCMR_METHODS, "agg_mscmrfullsup_random_aug.tsv",
          "agg_mscmrfull_bald_aug.tsv", "MS-CMRSeg (15/25 volumes)", (0.74, 0.85))
    axes[1].legend([Line2D([], [], color="0.3", ls="--", lw=1.1),
                    Line2D([], [], color=MSCMR_C, ls=":", lw=1.3)],
                   ["all-vol. centerline", "all-vol. BALD"],
                   loc="lower right", fontsize=8, frameon=True)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_meandice.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    effects_fig()
    meandice_fig()
