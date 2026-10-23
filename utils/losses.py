"""Scribble-supervised loss terms."""

import torch
import torch.nn.functional as F

from utils.constants import IGNORE_INDEX


def partial_cross_entropy(logits, scribble):
    """Cross-entropy on labelled pixels only (scribble != IGNORE_INDEX)."""
    valid = scribble != IGNORE_INDEX
    if not valid.any().item():
        return logits.sum() * 0.0

    return F.cross_entropy(
        logits, scribble,
        ignore_index=IGNORE_INDEX,
        reduction="mean",
    )


def masked_dice_loss(logits, scribble, num_classes=4, smooth=1e-6):
    """Foreground Dice (classes 1..C-1) over labelled pixels only."""
    probs = F.softmax(logits, dim=1)
    valid = scribble != IGNORE_INDEX

    per_class = []
    for c in range(1, num_classes):
        target = (scribble == c).float()[valid]
        if target.sum() == 0:
            continue
        pred = probs[:, c][valid]
        inter = (pred * target).sum()
        denom = pred.sum() + target.sum()
        per_class.append((2 * inter + smooth) / (denom + smooth))

    if not per_class:
        return logits.sum() * 0.0

    return 1.0 - torch.stack(per_class).mean()
