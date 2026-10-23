"""Light data augmentation for scribble-supervised cardiac MRI training.

Six ops, each applied independently per sample with the per-op probability
defined below. Spatial ops (hflip, rotate, scale) act jointly on image and
scribble so the supervision stays pixel-aligned; intensity ops (brightness,
contrast, gamma) touch the image only. The label tensor is not augmented
because the training loop in `core/trainer.py` discards it — only the
scribble is consumed by the loss.

Cardiac MRI has a meaningful inferior/superior axis (apex points down in
real volumes), so vertical flip is intentionally omitted — including it
would train the model on anatomically impossible configurations. Hflip is
fine because the heart has rough left/right symmetry across the population.

Fill values outside the input frame after rotate / scale:
    image:    0.0           (consistent with the [0, 1] preprocessing range)
    scribble: IGNORE_INDEX  (never invent fake supervision for empty pixels)

The training loader in `core/trainer.py` is the only caller that flips
`augment=True`; validation and BALD MC inference stay deterministic.
"""

import numpy as np
from scipy.ndimage import rotate as _rotate, zoom as _zoom

from utils.constants import IGNORE_INDEX


HFLIP_P = 0.5

ROTATE_P = 0.5
ROTATE_MAX_DEG = 30.0

SCALE_P = 0.5
SCALE_RANGE = (0.85, 1.15)

BRIGHTNESS_P = 0.5
BRIGHTNESS_DELTA = 0.1

CONTRAST_P = 0.5
CONTRAST_RANGE = (0.75, 1.25)

GAMMA_P = 0.5
GAMMA_RANGE = (0.85, 1.15)


def _crop_or_pad(arr, size, fill):
    """Centre-crop or constant-pad a 2D array back to (size, size)."""
    h, w = arr.shape
    if h > size:
        s = (h - size) // 2
        arr = arr[s:s + size]
    elif h < size:
        pad = size - h
        arr = np.pad(arr, ((pad // 2, pad - pad // 2), (0, 0)),
                     constant_values=fill)
    if w > size:
        s = (arr.shape[1] - size) // 2
        arr = arr[:, s:s + size]
    elif w < size:
        pad = size - w
        arr = np.pad(arr, ((0, 0), (pad // 2, pad - pad // 2)),
                     constant_values=fill)
    return arr


def augment(image, scribble):
    """Apply the configured augmentations to a single (H, W) sample.

    Returns new ndarrays — input arrays are not mutated. Randomness uses
    the global NumPy RNG, so DataLoader workers must reseed it via a
    `worker_init_fn` (handled in `utils.dataset`).
    """
    size = image.shape[-1]

    if np.random.rand() < HFLIP_P:
        image = np.ascontiguousarray(image[:, ::-1])
        scribble = np.ascontiguousarray(scribble[:, ::-1])

    if np.random.rand() < ROTATE_P:
        angle = float(np.random.uniform(-ROTATE_MAX_DEG, ROTATE_MAX_DEG))
        image = _rotate(image, angle, order=1, reshape=False,
                        mode="constant", cval=0.0)
        scribble = _rotate(scribble, angle, order=0, reshape=False,
                           mode="constant", cval=IGNORE_INDEX)

    if np.random.rand() < SCALE_P:
        s = float(np.random.uniform(*SCALE_RANGE))
        image = _zoom(image, s, order=1)
        scribble = _zoom(scribble, s, order=0)
        image = _crop_or_pad(image, size, 0.0)
        scribble = _crop_or_pad(scribble, size, IGNORE_INDEX)

    if np.random.rand() < BRIGHTNESS_P:
        image = image + float(np.random.uniform(-BRIGHTNESS_DELTA, BRIGHTNESS_DELTA))

    if np.random.rand() < CONTRAST_P:
        mean = float(image.mean())
        image = (image - mean) * float(np.random.uniform(*CONTRAST_RANGE)) + mean

    if np.random.rand() < GAMMA_P:
        image = np.power(np.clip(image, 0.0, 1.0),
                         float(np.random.uniform(*GAMMA_RANGE)))

    image = np.clip(image, 0.0, 1.0).astype(np.float32, copy=False)
    return image, scribble
