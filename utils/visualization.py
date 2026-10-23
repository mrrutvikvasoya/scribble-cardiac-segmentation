"""All plotting helpers for SmartScribble."""

from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from utils.constants import CLASS_NAMES, IGNORE_INDEX
from utils.uncertainty import bald_from_samples, mc_dropout_samples


CLASS_COLORS = np.array([
    [0,   0,   0  ],   # 0 background
    [220, 50,  47 ],   # 1 RV
    [42,  161, 152],   # 2 MYO
    [38,  139, 210],   # 3 LV
], dtype=np.uint8)

CLASS_HEX = ["#000000", "#dc322f", "#2aa198", "#268bd2"]
MEAN_HEX = "#6c71c4"


def _add_class_legend(fig):
    """Foreground class legend used by every overlay-style figure."""
    patches = [
        plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[c] / 255, label=CLASS_NAMES[c])
        for c in (1, 2, 3)
    ]
    fig.legend(handles=patches, loc="lower center", ncol=3,
               fontsize=9, bbox_to_anchor=(0.5, 0.0))


def _round_dir(vis_root, round_idx):
    d = vis_root / f"round_{round_idx}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _label_to_rgb(label):
    return CLASS_COLORS[np.clip(label, 0, 3)]


def _log_saved(out, vis_root, kind="vis"):
    try:
        rel = out.relative_to(vis_root.parent)
    except ValueError:
        rel = out
    print(f"  [{kind}] {rel}")


def save_training_curves(losses, val_dices, round_idx, vis_root):
    """Dual-axis plot: training loss (left) and validation Dice (right)."""
    d = _round_dir(vis_root, round_idx)
    epochs = range(1, len(losses) + 1)

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()

    ax1.plot(epochs, losses, color=CLASS_HEX[1], linewidth=1.5, label="Train loss")
    ax2.plot(epochs, val_dices, color=CLASS_HEX[3], linewidth=1.5, label="Val Dice")

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("pCE + masked Dice", color=CLASS_HEX[1])
    ax2.set_ylabel("Val Dice", color=CLASS_HEX[3])
    ax2.set_ylim(0, 1)
    ax1.set_title(f"Round {round_idx} — Training Curves")

    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper right")

    fig.tight_layout()
    out = d / "training_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    _log_saved(out, vis_root)


def save_prediction_grid(model, val_paths, device, round_idx, vis_root, n_rows=4, T=20):
    """Grid of `n_rows` val slices: MRI | GT | argmax pred | BALD."""
    d = _round_dir(vis_root, round_idx)
    rng = np.random.default_rng(seed=0)
    chosen = rng.choice(len(val_paths), size=min(n_rows, len(val_paths)), replace=False)

    fig, axes = plt.subplots(n_rows, 4, figsize=(16, 4 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["MRI Image", "Ground Truth", "Prediction (argmax)", "Uncertainty (BALD)"]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=11)

    for row, idx in enumerate(chosen):
        path = val_paths[int(idx)]
        with h5py.File(path, "r") as f:
            mid = f["image"].shape[0] // 2
            img = f["image"][mid]
            lbl = f["label"][mid]

        img_t = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float().to(device)
        samples = mc_dropout_samples(model, img_t, T=T)
        bald = bald_from_samples(samples)
        pred_cls = samples.mean(axis=0).argmax(axis=0)

        axes[row, 0].imshow(img, cmap="gray", vmin=0, vmax=1)
        axes[row, 1].imshow(_label_to_rgb(lbl))
        axes[row, 2].imshow(_label_to_rgb(pred_cls))
        im = axes[row, 3].imshow(bald, cmap="hot", vmin=0)
        plt.colorbar(im, ax=axes[row, 3], fraction=0.046, pad=0.04)
        axes[row, 0].text(
            0.02, 0.97, Path(path).stem,
            transform=axes[row, 0].transAxes,
            color="white", fontsize=7, va="top", ha="left",
            bbox=dict(facecolor="black", alpha=0.55, boxstyle="round,pad=0.2"),
        )

    for ax in axes.flat:
        ax.axis("off")

    _add_class_legend(fig)
    fig.suptitle(f"Round {round_idx} — Sample Predictions", fontsize=13)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    out = d / "sample_predictions.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    _log_saved(out, vis_root)


def save_dice_breakdown(dice_per_class, round_idx, vis_root):
    """Per-class Dice bar chart for one round."""
    d = _round_dir(vis_root, round_idx)

    labels = list(dice_per_class.keys())
    values = [float(v) for v in dice_per_class.values()]
    colors = [*CLASS_HEX[1:], MEAN_HEX][: len(labels)]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, values, color=colors, edgecolor="black", width=0.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Dice Score")
    ax.set_title(f"Round {round_idx} — Per-Class Dice")
    ax.axhline(y=np.mean(values), color="grey", linestyle="--",
               linewidth=1, label=f"Mean = {np.mean(values):.3f}")
    ax.legend(fontsize=9)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10)

    fig.tight_layout()
    out = d / "dice_breakdown.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    _log_saved(out, vis_root)


def save_dice_progression(breakdowns, out_path, csv_path=None,
                          title="Dice progression across active learning rounds"):
    """Line chart of per-class + mean Dice across rounds (and matching CSV)."""
    rounds = list(range(len(breakdowns)))
    palette = {"RV": CLASS_HEX[1], "MYO": CLASS_HEX[2],
               "LV": CLASS_HEX[3], "Mean": MEAN_HEX}

    fig, ax = plt.subplots(figsize=(9, 5))
    for name, color in palette.items():
        vals = [b[name] for b in breakdowns]
        ax.plot(rounds, vals, marker="o", linewidth=2, label=name, color=color)
        for r, v in zip(rounds, vals):
            ax.text(r, v + 0.015, f"{v:.3f}", ha="center", fontsize=8, color=color)

    ax.set_xticks(rounds)
    ax.set_xticklabels([f"Round {r}" for r in rounds])
    ax.set_ylabel("Dice Score")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=10)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  [vis] {out_path}")

    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w") as fh:
            fh.write("round,RV,MYO,LV,Mean\n")
            for r, b in enumerate(breakdowns):
                fh.write(f"{r},{b['RV']:.6f},{b['MYO']:.6f},{b['LV']:.6f},{b['Mean']:.6f}\n")
        print(f"  [csv] {csv_path}")


def save_uncertainty_overview(image, score, label, patient_id, round_idx,
                              vis_root, signal_name="BALD"):
    """Three-panel uncertainty diagnostic for one mid-volume slice.

    Panel 1: MRI image.
    Panel 2: per-pixel uncertainty heatmap (raw, full image).
    Panel 3: uncertainty masked to the GT foreground — the region the model
             actually needs more information about.

    `signal_name` is "BALD" for the bald/random_bald modes and "entropy" for
    the entropy mode; it controls the title text and the subdirectory name.
    """
    subdir = f"{signal_name.lower()}_maps"
    out_dir = _round_dir(vis_root, round_idx) / subdir
    out_dir.mkdir(exist_ok=True)

    fg_mask = label > 0
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("MRI Image", fontsize=11)

    score_max = max(float(score.max()), 1e-6)
    im1 = axes[1].imshow(score, cmap="hot", vmin=0, vmax=score_max)
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    axes[1].set_title(f"{signal_name} heatmap\n(max={score_max:.3f})", fontsize=11)

    score_fg = np.ma.masked_where(~fg_mask, score)
    if fg_mask.any() and score[fg_mask].max() > 0:
        fg_max = float(score[fg_mask].max())
    else:
        fg_max = score_max
    axes[2].imshow(image, cmap="gray", vmin=0, vmax=1)
    im2 = axes[2].imshow(score_fg, cmap="hot", alpha=0.85, vmin=0, vmax=fg_max)
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    axes[2].set_title(f"{signal_name} inside heart\n(MRI + foreground-masked)", fontsize=11)

    for ax in axes:
        ax.axis("off")

    fig.suptitle(f"{signal_name} diagnostic — {patient_id}  (Round {round_idx})", fontsize=12)
    fig.tight_layout()
    out = out_dir / f"{patient_id}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    _log_saved(out, vis_root)


def save_test_prediction(image, label, pred, patient_id, out_dir):
    """Per-patient test-set image: MRI | GT | Prediction | Errors."""
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("MRI", fontsize=11)

    axes[1].imshow(_label_to_rgb(label))
    axes[1].set_title("Ground Truth", fontsize=11)

    axes[2].imshow(_label_to_rgb(pred))
    axes[2].set_title("Prediction", fontsize=11)

    err = (pred != label)
    err_rgba = np.zeros((*err.shape, 4), dtype=np.float32)
    err_rgba[err] = [1.0, 0.0, 0.0, 0.7]
    axes[3].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[3].imshow(err_rgba)
    axes[3].set_title(f"Errors  ({int(err.sum())} px)", fontsize=11)

    _add_class_legend(fig)
    for ax in axes:
        ax.axis("off")

    fig.suptitle(f"Test prediction — {patient_id}", fontsize=12)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    out = out_dir / f"{patient_id}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)


def _pick_curated_slice(label_vol, scribble_vol, score_vol):
    """Choose one slice from a volume to render in a curated figure.

    With a per-pixel score volume: the slice whose mean score inside the GT
    foreground is highest (or whole-slice mean if no slice has FG). Without a
    score volume: the slice with the most foreground-scribble pixels. The
    middle slice is the final fallback.
    """
    n = label_vol.shape[0]
    if score_vol is not None:
        fg = label_vol > 0
        if fg.any():
            best_idx, best_val = -1, -1.0
            for i in range(n):
                if fg[i].any():
                    mean_unc = float(score_vol[i][fg[i]].mean())
                    if mean_unc > best_val:
                        best_val, best_idx = mean_unc, i
            if best_idx >= 0:
                return best_idx
        means = score_vol.reshape(n, -1).mean(axis=1)
        return int(np.argmax(means))
    fg_scribble = (scribble_vol != IGNORE_INDEX) & (scribble_vol != 0)
    counts = fg_scribble.reshape(n, -1).sum(axis=1)
    if counts.max() > 0:
        return int(np.argmax(counts))
    return n // 2


def save_curated_selection_figure(h5_path, score_vol, *, patient_id, round_idx,
                                  vis_root, filename_prefix, signal_name="BALD"):
    """One multi-panel qualitative figure for a curated example.

    Guided modes (`score_vol` provided): four panels —
        MRI | uncertainty heatmap | foreground-masked uncertainty | scribble overlay
    Centerline / no-score modes: two panels — MRI | scribble overlay.

    Output: visualization_<suffix>/round_<r>/curated_examples/<prefix>_<patient>.png
    """
    with h5py.File(h5_path, "r") as f:
        image_vol = f["image"][:]
        label_vol = f["label"][:]
        scribble_vol = f["scribble"][:]

    slice_idx = _pick_curated_slice(label_vol, scribble_vol, score_vol)
    image = image_vol[slice_idx]
    label = label_vol[slice_idx]
    scribble = scribble_vol[slice_idx]
    score = score_vol[slice_idx] if score_vol is not None else None

    out_dir = _round_dir(vis_root, round_idx) / "curated_examples"
    out_dir.mkdir(exist_ok=True, parents=True)

    n_panels = 4 if score is not None else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5))

    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"MRI (slice {slice_idx})", fontsize=11)

    if score is not None:
        score_max = max(float(score.max()), 1e-6)
        im1 = axes[1].imshow(score, cmap="hot", vmin=0, vmax=score_max)
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
        axes[1].set_title(f"{signal_name}\n(max={score_max:.3f})", fontsize=11)

        fg_mask = label > 0
        if fg_mask.any() and score[fg_mask].max() > 0:
            fg_max = float(score[fg_mask].max())
        else:
            fg_max = score_max
        score_fg = np.ma.masked_where(~fg_mask, score)
        axes[2].imshow(image, cmap="gray", vmin=0, vmax=1)
        im2 = axes[2].imshow(score_fg, cmap="hot", alpha=0.85, vmin=0, vmax=fg_max)
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
        axes[2].set_title(f"{signal_name} inside heart", fontsize=11)
        scribble_ax = axes[3]
    else:
        scribble_ax = axes[1]

    scribble_ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    overlay = np.zeros((*image.shape, 4), dtype=np.float32)
    for c in range(1, 4):
        rgba = np.append(CLASS_COLORS[c] / 255.0, 0.9)
        overlay[scribble == c] = rgba
    scribble_ax.imshow(overlay)
    scribble_ax.set_title("Scribble after placement", fontsize=11)

    _add_class_legend(fig)
    for ax in axes:
        ax.axis("off")

    fig.suptitle(f"{filename_prefix} — {patient_id}  (Round {round_idx})", fontsize=12)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    out = out_dir / f"{filename_prefix}_{patient_id}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    _log_saved(out, vis_root)


def save_scribble_overlay(h5_path, round_idx, vis_root):
    """MRI slice next to the same slice with foreground scribble strokes overlaid."""
    d = _round_dir(vis_root, round_idx)

    with h5py.File(h5_path, "r") as f:
        mid = f["image"].shape[0] // 2
        img = f["image"][mid]
        scr = f["scribble"][mid]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(img, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("MRI Slice")

    axes[1].imshow(img, cmap="gray", vmin=0, vmax=1)
    overlay = np.zeros((*img.shape, 4), dtype=np.float32)
    for c in range(1, 4):
        rgba = np.append(CLASS_COLORS[c] / 255.0, 0.9)
        overlay[scr == c] = rgba
    axes[1].imshow(overlay)
    axes[1].set_title("Simulated Scribble Overlay")

    _add_class_legend(fig)
    for ax in axes:
        ax.axis("off")

    stem = Path(h5_path).stem
    fig.suptitle(f"Scribble Simulation — {stem}", fontsize=12)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    out = d / f"scribble_overlay_{stem}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    _log_saved(out, vis_root)
