"""Manual scribble QA — render every placement option side by side.

Standalone visual-inspection tool. For a spread of ACDC slices (apex→base, so
both tiny-FG fallback cases and large structures are covered) it generates the
scribble under each placement option and writes one PNG per slice:

    Row 0:  MRI | GT | BALD heat | Entropy heat | Edge-distance heat
    Row 1:  Centerline | BALD-guided | Entropy-guided | Edge-distance-guided | legend

Each scribble panel shows the MRI with a faint GT fill underneath and the
scribble strokes on top (foreground in class colours, background as faint dots),
with per-class pixel counts and a g/f tag (g = score-guided stroke, f = fell
back to the unguided centerline). That lets you check at a glance whether the
strokes sit inside the right structure, whether the length cap looks right, and
how often guided placement reverts to centerline.

This script imports the real generators from utils.scribble_generator and the
real model/uncertainty code — it does not reimplement anything, so what you see
is exactly what training would write. It does not modify any source file or any
data .h5 (scribbles are generated in memory only).

Usage:
    python scripts/inspect_scribbles.py
    python scripts/inspect_scribbles.py --n 20 --out scribble_inspection \
        --checkpoint results/010/checkpoints_bald_aug_seed0/round4_best.pth
"""

import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import binary_dilation

from models.dropout_unet import DropoutUNet
from utils.constants import CLASS_NAMES, IGNORE_INDEX
from utils.scribble_generator import (
    _edge_distance_score,
    generate_guided_scribble,
    generate_scribble_from_gt,
)
from utils.uncertainty import (
    bald_from_samples,
    entropy_from_samples,
    mc_dropout_samples,
)
from utils.visualization import CLASS_COLORS

T_MC = 20
SLICE_SEED = 0          # fixed seed so the rendered strokes are reproducible


def _select_slices(train_dir, n, max_patients=14):
    """Pick `n` (patient, z) slices spread from smallest to largest FG area.

    Spanning the FG-area range guarantees coverage of tiny apex slices (which
    exercise the centerline fallback) as well as large basal slices.
    """
    cands = []  # (fg_area, path, z)
    for path in sorted(train_dir.glob("*.h5"))[:max_patients]:
        with h5py.File(path, "r") as f:
            label = f["label"][:]
        for z in range(label.shape[0]):
            fg = int((label[z] > 0).sum())
            if fg > 0:
                cands.append((fg, str(path), z))
    if not cands:
        raise RuntimeError(f"No foreground slices found in {train_dir}")
    cands.sort(key=lambda t: t[0])
    idx = np.linspace(0, len(cands) - 1, min(n, len(cands))).round().astype(int)
    return [cands[i] for i in idx]


def _counts(scribble):
    """Per-class labelled-pixel counts for one scribble array."""
    return {c: int((scribble == c).sum()) for c in (1, 2, 3)}


def _status_str(counts, guided_status=None):
    """e.g. 'RV:14g MYO:9f LV:21g' — g=guided, f=centerline fallback."""
    parts = []
    for c in (1, 2, 3):
        if counts[c] == 0:
            continue
        tag = ""
        if guided_status is not None and c in guided_status:
            tag = "g" if guided_status[c] else "f"
        parts.append(f"{CLASS_NAMES[c]}:{counts[c]}{tag}")
    return "  ".join(parts) if parts else "(no FG)"


def _draw_scribble(ax, image, label, scribble, title):
    """MRI + faint GT fill + scribble strokes (FG dilated for visibility)."""
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)

    gt = np.zeros((*image.shape, 4), dtype=np.float32)
    for c in (1, 2, 3):
        gt[label == c] = np.append(CLASS_COLORS[c] / 255.0, 0.13)
    ax.imshow(gt)

    # Background scribble dots (faint), then foreground strokes (bold, dilated).
    bg = scribble == 0
    if bg.any():
        bg_rgba = np.zeros((*image.shape, 4), dtype=np.float32)
        bg_rgba[bg] = [1.0, 1.0, 1.0, 0.45]
        ax.imshow(bg_rgba)

    fg = np.zeros((*image.shape, 4), dtype=np.float32)
    for c in (1, 2, 3):
        stroke = binary_dilation(scribble == c)  # +1px so 1px lines are visible
        fg[stroke] = np.append(CLASS_COLORS[c] / 255.0, 0.95)
    ax.imshow(fg)

    ax.set_title(title, fontsize=9)
    ax.axis("off")


def _draw_heat(ax, image, score, label, title):
    """FG-masked uncertainty heatmap over the MRI (where guided placement looks)."""
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    fg = label > 0
    masked = np.ma.masked_where(~fg, score)
    vmax = float(score[fg].max()) if fg.any() and score[fg].max() > 0 else max(float(score.max()), 1e-6)
    im = ax.imshow(masked, cmap="hot", alpha=0.85, vmin=0, vmax=vmax)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(f"{title}\n(max={vmax:.3f})", fontsize=9)
    ax.axis("off")


@torch.no_grad()
def main():
    base = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train_dir", type=Path, default=base / "data/h5/train")
    parser.add_argument("--out", type=Path, default=base / "scribble_inspection")
    parser.add_argument("--n", type=int, default=20, help="Number of slices to render.")
    parser.add_argument("--checkpoint", type=Path,
                        default=base / "results/010/checkpoints_bald_aug_seed0/round4_best.pth",
                        help="Trained model for BALD/entropy score maps.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DropoutUNet(in_channels=1, num_classes=4,
                        features=(64, 128, 256, 512), dropout_p=0.5).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.eval()

    args.out.mkdir(parents=True, exist_ok=True)
    slices = _select_slices(args.train_dir, args.n)
    print(f"Rendering {len(slices)} slices -> {args.out}")
    print(f"Model (BALD/entropy maps): {args.checkpoint}")

    for k, (fg_area, path, z) in enumerate(slices):
        with h5py.File(path, "r") as f:
            image = f["image"][z]
            label = f["label"][z].astype(np.int64)
        stem = Path(path).stem

        # Uncertainty score maps from one shared set of MC-dropout samples.
        t = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).float().to(device)
        samples = mc_dropout_samples(model, t, T=T_MC)
        bald = bald_from_samples(samples)
        entropy = entropy_from_samples(samples)
        edge = _edge_distance_score(label[None, ...])[0]

        # Scribbles under every placement option.
        center = generate_scribble_from_gt(label, slice_seed=SLICE_SEED)
        bald_scr, bald_st = generate_guided_scribble(label, bald, slice_seed=SLICE_SEED)
        ent_scr, ent_st = generate_guided_scribble(label, entropy, slice_seed=SLICE_SEED)
        edge_scr, edge_st = generate_guided_scribble(label, edge, slice_seed=SLICE_SEED)

        fig, axes = plt.subplots(2, 5, figsize=(25, 10))

        axes[0, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[0, 0].set_title(f"{stem}  z={z}  (FG area={fg_area})", fontsize=9)
        axes[0, 0].axis("off")

        gt_rgb = CLASS_COLORS[np.clip(label, 0, 3)]
        axes[0, 1].imshow(gt_rgb)
        axes[0, 1].set_title("Ground truth", fontsize=9)
        axes[0, 1].axis("off")

        _draw_heat(axes[0, 2], image, bald, label, "BALD")
        _draw_heat(axes[0, 3], image, entropy, label, "Entropy")
        _draw_heat(axes[0, 4], image, edge, label, "Edge-distance")

        _draw_scribble(axes[1, 0], image, label, center,
                       f"Centerline\n{_status_str(_counts(center))}")
        _draw_scribble(axes[1, 1], image, label, bald_scr,
                       f"BALD-guided\n{_status_str(_counts(bald_scr), bald_st)}")
        _draw_scribble(axes[1, 2], image, label, ent_scr,
                       f"Entropy-guided\n{_status_str(_counts(ent_scr), ent_st)}")
        _draw_scribble(axes[1, 3], image, label, edge_scr,
                       f"Edge-distance-guided\n{_status_str(_counts(edge_scr), edge_st)}")

        axes[1, 4].axis("off")
        handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[c] / 255.0,
                                 label=CLASS_NAMES[c]) for c in (1, 2, 3)]
        handles.append(plt.Rectangle((0, 0), 1, 1, color=(1, 1, 1), ec="grey",
                                     label="BG scribble"))
        axes[1, 4].legend(handles=handles, loc="center", fontsize=11,
                          title="g = guided\nf = centerline fallback")

        fig.suptitle(f"Scribble placement comparison — {stem} z={z}", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        out = args.out / f"{k:02d}_{stem}_z{z}.png"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print(f"  [{k+1}/{len(slices)}] {out.name}  "
              f"center[{_status_str(_counts(center))}]  "
              f"bald[{_status_str(_counts(bald_scr), bald_st)}]")

    print(f"\nDone. Open the PNGs in {args.out} to inspect manually.")


if __name__ == "__main__":
    main()
