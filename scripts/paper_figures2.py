"""Publication-quality figures for the SmartScribble paper / thesis.

Separate from scripts/make_paper_figures.py (which only draws the AL curve) and
from utils/visualization.py (training-time monitoring plots). Everything here is
styled for a document: consistent fonts, colour-blind-safe class colours, panel
letters, scale bars, significance brackets, 300 dpi, tight bounding boxes.

Subcommands
-----------
  placement     Qualitative placement comparison: Centerline | Boundary | BALD
                on curated slices. The BALD column needs --checkpoint; without
                it the model-free columns (centerline, boundary) still render.
                -> the figure that makes the "placement matters" point.

  explainer     Hero method figure: MRI | GT | BALD uncertainty | guided
                scribble, for curated cases. Needs --checkpoint.

  results_box   Per-patient Dice box plots per class + mean across methods,
                with paired-Wilcoxon significance brackets vs the proposed
                method. Reads test_per_patient_*.csv — works on any results set.

Examples
--------
  # model-free demo, available now:
  python scripts/paper_figures2.py placement --out paper_figures/fig_placement.png

  # after training, with a real checkpoint and the BALD column:
  python scripts/paper_figures2.py explainer \
      --checkpoint results_bald_aug_seed0/../checkpoints_bald_aug_seed0/round4_best.pth \
      --out paper_figures/fig_method.png

  # main results figure (after evaluation):
  python scripts/paper_figures2.py results_box \
      --csv results_random_aug_seed0/test_per_patient_round4_best.csv   --label Random \
      --csv results_edge_distance_aug_seed0/test_per_patient_round4_best.csv --label "Edge" \
      --csv results_random_bald_aug_seed0/test_per_patient_round4_best.csv  --label "Rand+BALD" \
      --csv results_bald_aug_seed0/test_per_patient_round4_best.csv     --label BALD \
      --proposed BALD --out paper_figures/fig_results.png
"""

import argparse
import csv
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.ndimage import binary_dilation

# ---- publication styling -----------------------------------------------------
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
})

BASE = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(BASE))

from utils.constants import CLASS_NAMES  # noqa: E402
from utils.scribble_generator import (  # noqa: E402
    _edge_distance_score,
    generate_guided_scribble,
    generate_scribble_from_gt,
)

CLASS_COLORS = np.array([[0, 0, 0], [220, 50, 47], [42, 161, 152], [38, 139, 210]], np.uint8)
PANEL = "abcdefghij"


def _legend(fig, y=0.0):
    handles = [Patch(facecolor=CLASS_COLORS[c] / 255.0, label=CLASS_NAMES[c]) for c in (1, 2, 3)]
    handles.append(Patch(facecolor=(1, 1, 1), edgecolor="0.5", label="BG scribble"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, y), fontsize=11)


def _scale_bar(ax, spacing_mm_per_px, mm=20, color="white"):
    """Draw a `mm`-millimetre scale bar in the lower-left of an image panel."""
    if spacing_mm_per_px is None or not np.isfinite(spacing_mm_per_px) or spacing_mm_per_px <= 0:
        return
    px = mm / spacing_mm_per_px
    H = ax.get_ylim()[0]  # image y axis is inverted -> ylim[0] is the bottom
    x0, y0 = 8, H - 10
    ax.plot([x0, x0 + px], [y0, y0], color=color, lw=3, solid_capstyle="butt")
    ax.text(x0 + px / 2, y0 - 6, f"{mm} mm", color=color, ha="center", va="bottom", fontsize=8)


def _panel_letter(ax, i, title):
    ax.set_title(f"({PANEL[i]}) {title}", fontsize=12)
    ax.axis("off")


def _overlay_scribble(ax, image, label, scribble, spacing=None):
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    gt = np.zeros((*image.shape, 4), np.float32)
    for c in (1, 2, 3):
        gt[label == c] = np.append(CLASS_COLORS[c] / 255.0, 0.12)
    ax.imshow(gt)
    bg = scribble == 0
    if bg.any():
        bgr = np.zeros((*image.shape, 4), np.float32)
        bgr[bg] = [1, 1, 1, 0.4]
        ax.imshow(bgr)
    fgr = np.zeros((*image.shape, 4), np.float32)
    for c in (1, 2, 3):
        fgr[binary_dilation(scribble == c)] = np.append(CLASS_COLORS[c] / 255.0, 0.97)
    ax.imshow(fgr)
    if spacing is not None:
        _scale_bar(ax, spacing)


# ---- curated slice picking ---------------------------------------------------
def _curated_slices(train_dir, n, want_all_classes=True):
    """Pick `n` slices with all 3 FG classes and large area, spread across patients."""
    cands = []
    for path in sorted(train_dir.glob("*.h5")):
        with h5py.File(path, "r") as f:
            label = f["label"][:]
            spacing = f.attrs.get("voxel_spacing")
        sx = float(spacing[2]) if spacing is not None and len(spacing) == 3 else None
        for z in range(label.shape[0]):
            classes = [c for c in (1, 2, 3) if (label[z] == c).any()]
            if want_all_classes and len(classes) < 3:
                continue
            cands.append((int((label[z] > 0).sum()), str(path), z, sx))
    if not cands:
        raise RuntimeError(f"No suitable slices in {train_dir}")
    cands.sort(key=lambda t: -t[0])                      # largest area first
    step = max(1, len(cands) // n)
    return cands[::step][:n]


def _bald_map(checkpoint, image, device="cuda"):
    """BALD uncertainty for one (H,W) slice from a trained checkpoint."""
    import torch
    from models.dropout_unet import DropoutUNet
    from utils.uncertainty import bald_from_samples, mc_dropout_samples
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model = DropoutUNet(1, 4, (64, 128, 256, 512), 0.5).to(dev)
    model.load_state_dict(torch.load(checkpoint, map_location=dev, weights_only=True))
    model.eval()
    t = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).float().to(dev)
    return bald_from_samples(mc_dropout_samples(model, t, T=20))


# ============================== subcommands ==================================
def cmd_placement(args):
    slices = _curated_slices(args.train_dir, args.n)
    cols = ["MRI + GT", "Centerline", "Boundary (edge-dist)"]
    if args.checkpoint:
        cols.append("BALD-guided")
    nrows, ncols = len(slices), len(cols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows), squeeze=False)

    for r, (_, path, z, sx) in enumerate(slices):
        with h5py.File(path, "r") as f:
            image = f["image"][z]; label = f["label"][z].astype(np.int64)
        center, _ = (generate_scribble_from_gt(label, slice_seed=0), None)
        edge, _ = generate_guided_scribble(label, _edge_distance_score(label[None])[0], slice_seed=0)

        ax = axes[r, 0]; ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        gt = np.zeros((*image.shape, 4), np.float32)
        for c in (1, 2, 3):
            gt[label == c] = np.append(CLASS_COLORS[c] / 255.0, 0.55)
        ax.imshow(gt); _scale_bar(ax, sx); ax.axis("off")
        _overlay_scribble(axes[r, 1], image, label, center, spacing=sx if r == 0 else None)
        _overlay_scribble(axes[r, 2], image, label, edge)
        if args.checkpoint:
            bald = _bald_map(args.checkpoint, image)
            bscr, _ = generate_guided_scribble(label, bald, slice_seed=0)
            _overlay_scribble(axes[r, 3], image, label, bscr)
        for c in range(ncols):
            axes[r, c].axis("off")
        axes[r, 0].set_ylabel(f"case {r + 1}", rotation=0, ha="right", va="center", fontsize=11)

    for c, name in enumerate(cols):
        axes[0, c].set_title(f"({PANEL[c]}) {name}")
    _legend(fig, y=-0.01)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out); plt.close(fig)
    print(f"wrote {args.out}  ({nrows}x{ncols})")


def cmd_explainer(args):
    if not args.checkpoint:
        raise SystemExit("explainer needs --checkpoint (BALD uncertainty column).")
    slices = _curated_slices(args.train_dir, args.n)
    cols = ["MRI", "Ground truth", "BALD uncertainty", "Guided scribble"]
    fig, axes = plt.subplots(len(slices), 4, figsize=(13, 3.2 * len(slices)), squeeze=False)
    for r, (_, path, z, sx) in enumerate(slices):
        with h5py.File(path, "r") as f:
            image = f["image"][z]; label = f["label"][z].astype(np.int64)
        bald = _bald_map(args.checkpoint, image)
        scr, _ = generate_guided_scribble(label, bald, slice_seed=0)

        axes[r, 0].imshow(image, cmap="gray", vmin=0, vmax=1); _scale_bar(axes[r, 0], sx)
        axes[r, 1].imshow(CLASS_COLORS[np.clip(label, 0, 3)])
        fg = label > 0
        masked = np.ma.masked_where(~fg, bald)
        vmax = float(bald[fg].max()) if fg.any() and bald[fg].max() > 0 else max(float(bald.max()), 1e-6)
        axes[r, 2].imshow(image, cmap="gray", vmin=0, vmax=1)
        im = axes[r, 2].imshow(masked, cmap="magma", alpha=0.9, vmin=0, vmax=vmax)
        fig.colorbar(im, ax=axes[r, 2], fraction=0.046, pad=0.04)
        _overlay_scribble(axes[r, 3], image, label, scr)
        for c in range(4):
            axes[r, c].axis("off")
    for c, name in enumerate(cols):
        axes[0, c].set_title(f"({PANEL[c]}) {name}")
    _legend(fig, y=-0.01)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out); plt.close(fig)
    print(f"wrote {args.out}")


def _read_dice(csv_path):
    rows = {}
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            rows[row["patient_id"]] = {k: (float(row[k]) if row[k] else np.nan)
                                       for k in ("RV", "MYO", "LV", "mean")}
    return rows


def _stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 5e-2 else "ns"


def cmd_results_box(args):
    from scipy.stats import wilcoxon
    if len(args.csv) != len(args.label):
        raise SystemExit("--csv and --label must be paired")
    data = [_read_dice(c) for c in args.csv]
    classes = ["RV", "MYO", "LV", "mean"]
    pidx = args.label.index(args.proposed) if args.proposed in args.label else len(args.label) - 1

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), sharey=True)
    palette = plt.cm.viridis(np.linspace(0.15, 0.85, len(args.label)))
    for ci, cls in enumerate(classes):
        ax = axes[ci]
        series = [np.array([d[p][cls] for p in d if not np.isnan(d[p][cls])]) for d in data]
        bp = ax.boxplot(series, patch_artist=True, widths=0.6, showfliers=False,
                        medianprops=dict(color="black", lw=1.4))
        for patch, col in zip(bp["boxes"], palette):
            patch.set_facecolor(col); patch.set_alpha(0.85)
        ax.set_title(("Mean" if cls == "mean" else cls))
        ax.set_xticks(range(1, len(args.label) + 1))
        ax.set_xticklabels(args.label, rotation=30, ha="right", fontsize=10)
        ax.set_ylim(0.4, 1.0); ax.grid(axis="y", ls=":", alpha=0.5)
        if ci == 0:
            ax.set_ylabel("Per-patient Dice")
        # significance brackets: proposed vs each other method
        prop = data[pidx]
        ytop = 1.0
        k = 0
        for mi, d in enumerate(data):
            if mi == pidx:
                continue
            common = [p for p in prop if p in d
                      and not np.isnan(prop[p][cls]) and not np.isnan(d[p][cls])]
            if len(common) < 5:
                continue
            a = np.array([prop[p][cls] for p in common]); b = np.array([d[p][cls] for p in common])
            if np.all(a - b == 0):
                continue
            _, pv = wilcoxon(a - b)
            x1, x2 = pidx + 1, mi + 1
            y = 0.92 + 0.02 * k
            ax.plot([x1, x1, x2, x2], [y, y + 0.008, y + 0.008, y], lw=1.0, c="0.3")
            ax.text((x1 + x2) / 2, y + 0.006, _stars(pv), ha="center", va="bottom", fontsize=9)
            k += 1
    fig.suptitle(f"Test Dice by method  (significance vs {args.proposed}; "
                 f"* p<.05  ** p<.01  *** p<.001)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out); plt.close(fig)
    print(f"wrote {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("placement", "explainer"):
        p = sub.add_parser(name)
        p.add_argument("--train_dir", type=Path, default=BASE / "data/h5/train")
        p.add_argument("--n", type=int, default=3)
        p.add_argument("--checkpoint", type=Path, default=None)
        p.add_argument("--out", type=Path, required=True)
    sub.choices["placement"].set_defaults(func=cmd_placement)
    sub.choices["explainer"].set_defaults(func=cmd_explainer)

    p = sub.add_parser("results_box")
    p.add_argument("--csv", type=Path, action="append", required=True)
    p.add_argument("--label", action="append", required=True)
    p.add_argument("--proposed", default="BALD")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_results_box)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
