"""Rank candidate patients by mean per-pixel uncertainty inside the predicted foreground.

Why inside the predicted foreground? Mean uncertainty over the full volume is
dominated by the ~95 % of pixels that are background, where the model is
confident and the score ≈ 0. Restricting to predicted-FG pixels keeps the
ranking on the region that actually carries uncertainty about cardiac structures.

`score_fn` selects which uncertainty signal to use:
    bald_from_samples     → epistemic-only (default, used by mode="bald")
    entropy_from_samples  → total predictive entropy (used by mode="entropy")
"""

import h5py
import numpy as np
import torch

from utils.uncertainty import bald_from_samples, mc_dropout_samples


@torch.no_grad()
def patient_mc_inference(model, h5_path, device, T=20, score_fn=bald_from_samples):
    """T MC-Dropout passes per slice. Returns (score, pred) volumes.

    score: (Z, H, W) float32 — per-pixel uncertainty from score_fn.
    pred : (Z, H, W) int8    — argmax of the mean MC prediction.
    """
    with h5py.File(h5_path, "r") as f:
        images = f["image"][:]

    score_slices, pred_slices = [], []
    for img in images:
        t = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float().to(device)
        samples = mc_dropout_samples(model, t, T=T)
        score_slices.append(score_fn(samples))
        pred_slices.append(samples.mean(axis=0).argmax(axis=0).astype(np.int8))

    return np.stack(score_slices), np.stack(pred_slices)


def score_candidates(model, candidate_paths, device, T=20, score_fn=bald_from_samples):
    """Rank by mean uncertainty inside the predicted foreground.

    Falls back to whole-volume mean if the model predicts no foreground at
    all (an early-round edge case).
    """
    if not candidate_paths:
        print("  [selector] No candidates available.")
        return []

    print(f"  [selector] Scoring {len(candidate_paths)} candidates ...")
    results = []
    for i, path in enumerate(candidate_paths, 1):
        score_vol, pred = patient_mc_inference(model, path, device, T=T, score_fn=score_fn)
        fg = pred > 0
        score = float(score_vol[fg].mean()) if fg.any() else float(score_vol.mean())
        results.append((path, score))
        if i % 10 == 0 or i == len(candidate_paths):
            print(f"    scored {i}/{len(candidate_paths)}")

    results.sort(key=lambda x: x[1], reverse=True)
    return results
