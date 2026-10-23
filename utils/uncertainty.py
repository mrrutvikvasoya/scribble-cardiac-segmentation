"""MC Dropout sampling and BALD."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


_EPS = 1e-8
T_DEFAULT = 20


def enable_dropout(model):
    """Eval mode for everything except Dropout layers.

    Train-mode BatchNorm at batch-size 1 corrupts predictions, so BN must
    stay in eval mode during MC inference even though Dropout is active.
    """
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()


def _entropy(p, axis):
    return -(p * np.log(p + _EPS)).sum(axis=axis)


@torch.no_grad()
def mc_dropout_samples(model, image_tensor, T=T_DEFAULT):
    """T MC-Dropout passes on one (1, 1, H, W) image. Returns (T, C, H, W)."""
    was_training = model.training
    enable_dropout(model)
    samples = [
        F.softmax(model(image_tensor), dim=1).cpu().numpy()[0]
        for _ in range(T)
    ]
    model.train(was_training)
    return np.stack(samples)


def bald_from_samples(samples):
    """Per-pixel BALD = H(p̄) − E_θ[H(p_θ)], clipped at 0."""
    p_mean = samples.mean(axis=0)
    return np.clip(
        _entropy(p_mean, axis=0) - _entropy(samples, axis=1).mean(axis=0),
        0.0, None,
    ).astype(np.float32)


def entropy_from_samples(samples):
    """Predictive entropy H(p̄) of the mean MC prediction (no aleatoric subtraction)."""
    return _entropy(samples.mean(axis=0), axis=0).astype(np.float32)
