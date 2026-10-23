"""Single-row placement-rules figure for the BVM paper (one clean slice).

Four panels on one slice: (a) MRI + GT, (b) Centerline, (c) Model-free,
(d) Uncertainty-guided (BALD). Panels (a)-(c) need no model; panel (d) needs a
trained checkpoint (same one used elsewhere) because it reads MC-dropout BALD.

Default slice is patient095_ED z=2, where the RV is compact so the centerline
stroke reads as central and the model-free stroke moves to the boundary -- the
contrast the figure is meant to show. Override with --slice/--z if desired.

Example:
  python scripts/fig_placement_rules.py \
      --checkpoint checkpoints_bald_aug_seed0/round4_best.pth \
      --out paper_figures/fig_placement_rules.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.ndimage import binary_dilation

from scripts.paper_figures2 import (
    CLASS_COLORS, CLASS_NAMES, _bald_map, _edge_distance_score, _overlay_scribble,
)
from utils.scribble_generator import generate_scribble_from_gt, generate_guided_scribble

BASE = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", type=Path, default=BASE / "data/h5/train/patient095_ED.h5")
    ap.add_argument("--z", type=int, default=2)
    ap.add_argument("--checkpoint", type=Path, default=None,
                    help="trained .pth for the uncertainty-guided (BALD) panel")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    with h5py.File(args.slice, "r") as f:
        image = f["image"][args.z]
        label = f["label"][args.z].astype(np.int64)
        spacing = f.attrs.get("voxel_spacing")
    sx = float(spacing[2]) if spacing is not None and len(spacing) == 3 else None

    center = generate_scribble_from_gt(label, slice_seed=args.seed)
    edge, _ = generate_guided_scribble(label, _edge_distance_score(label[None])[0],
                                       slice_seed=args.seed)

    titles = ["(a) MRI + GT", "(b) Centerline", "(c) Model-free"]
    scribbles = [None, center, edge]
    if args.checkpoint:
        bald = _bald_map(args.checkpoint, image)
        bscr, _ = generate_guided_scribble(label, bald, slice_seed=args.seed)
        titles.append("(d) Uncertainty-guided")
        scribbles.append(bscr)

    # crop around the heart so the structures are legible
    ys, xs = np.where(label > 0)
    pad = 45
    r0, r1 = max(int(ys.min()) - pad, 0), int(ys.max()) + pad
    c0, c1 = max(int(xs.min()) - pad, 0), int(xs.max()) + pad

    fig, axes = plt.subplots(1, len(titles), figsize=(3.05 * len(titles), 3.2))
    for ax, t, scr in zip(axes, titles, scribbles):
        if scr is None:
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            gt = np.zeros((*image.shape, 4), np.float32)
            for c in (1, 2, 3):
                gt[label == c] = np.append(CLASS_COLORS[c] / 255.0, 0.55)
            ax.imshow(gt)
        else:
            _overlay_scribble(ax, image, label, scr, spacing=sx if t.endswith("Centerline") else None)
        ax.set_title(t, fontsize=11)
        ax.set_xlim(c0, c1)
        ax.set_ylim(r1, r0)
        ax.set_axis_off()

    handles = [Patch(facecolor=CLASS_COLORS[c] / 255.0, label=CLASS_NAMES[c]) for c in (1, 2, 3)]
    handles.append(Patch(facecolor="white", edgecolor="0.5", label="BG scribble"))
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.1, wspace=0.04)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print("wrote", args.out, "with", len(titles), "panels",
          "(no checkpoint -> 3 panels)" if not args.checkpoint else "")


if __name__ == "__main__":
    main()
