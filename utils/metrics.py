"""Per-volume macro Dice — the ACDC-standard metric.

For each .h5 file, predict the full volume, compute one Dice per class over
the whole volume, then average per-class Dices across volumes. Classes absent
in a given volume are skipped (NaN, ignored in the average). This is the same
metric `evaluate.py` reports on the test set, so val and test numbers are
directly comparable.
"""

import h5py
import numpy as np
import torch

from utils.constants import CLASS_NAMES


@torch.no_grad()
def evaluate_dice_per_class(model, h5_paths, device, num_classes=4,
                            smooth=1e-6, batch_size=8):
    """Return {"RV", "MYO", "LV", "Mean"} per-volume Dice averaged across volumes.

    "Mean" is the average of per-volume macro Dice (mean of present FG classes
    in each volume), then averaged across volumes — matches the per-patient
    'mean' written by evaluate.py and is robust if a class is absent in a
    volume. Each class column is the mean over volumes that contain that class.
    """
    per_class = {c: [] for c in range(1, num_classes)}
    per_volume_means = []

    model.eval()
    for path in h5_paths:
        with h5py.File(path, "r") as f:
            image = f["image"][:]
            label = f["label"][:]

        pred_chunks = []
        for start in range(0, image.shape[0], batch_size):
            chunk = image[start:start + batch_size]
            t = torch.from_numpy(chunk).unsqueeze(1).float().to(device)
            pred_chunks.append(model(t).argmax(dim=1).cpu().numpy())
        pred = np.concatenate(pred_chunks, axis=0)

        present = []
        for c in range(1, num_classes):
            target = (label == c)
            if not target.any():
                continue
            p = (pred == c)
            inter = float((p & target).sum())
            denom = float(p.sum() + target.sum())
            dice_c = (2 * inter + smooth) / (denom + smooth)
            per_class[c].append(dice_c)
            present.append(dice_c)

        if present:
            per_volume_means.append(float(np.mean(present)))

    result = {
        CLASS_NAMES[c]: float(np.mean(per_class[c])) if per_class[c] else 0.0
        for c in range(1, num_classes)
    }
    result["Mean"] = float(np.mean(per_volume_means)) if per_volume_means else 0.0
    return result
