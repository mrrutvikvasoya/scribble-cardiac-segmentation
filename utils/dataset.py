"""PyTorch Dataset / DataLoader for preprocessed .h5 slice files."""

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from utils.augmentation import augment as _augment
from utils.constants import IGNORE_INDEX


def _worker_init_fn(worker_id):
    """Per-worker NumPy reseed so augmentations don't replay across workers.

    `torch.initial_seed()` already mixes the base seed with the worker id;
    we just truncate it into NumPy's uint32 range.
    """
    np.random.seed(torch.initial_seed() % 2 ** 32)


class ScribbleDataset(Dataset):
    """2D slices read from .h5 files written by preprocess.py.

    Each file holds (Z, 256, 256) image / label / scribble arrays. When
    `scribbled_only=True`, slices without any annotated pixel are dropped —
    used for training. Set False for validation and BALD scoring.

    `augment=True` runs the joint/intensity augmentation pipeline from
    `utils.augmentation` on every sample; only the training loader should
    enable it, never validation or MC-dropout scoring.
    """

    def __init__(self, h5_paths, scribbled_only=True, augment=False):
        self.augment = augment
        self.index = []
        for path in h5_paths:
            with h5py.File(path, "r") as f:
                n = f["image"].shape[0]
                if not scribbled_only:
                    self.index.extend((str(path), i) for i in range(n))
                    continue
                scribble = f["scribble"]
                for i in range(n):
                    if (scribble[i] != IGNORE_INDEX).any():
                        self.index.append((str(path), i))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        path, sl = self.index[idx]
        with h5py.File(path, "r") as f:
            image = f["image"][sl]
            label = f["label"][sl]
            scribble = f["scribble"][sl]

        if self.augment:
            image, scribble = _augment(image, scribble)

        image = torch.from_numpy(image).unsqueeze(0).float()
        label = torch.from_numpy(label.astype(np.int64))
        scribble = torch.from_numpy(scribble.astype(np.int64))
        return image, label, scribble


def make_loader(h5_paths, scribbled_only, batch_size, shuffle=True,
                num_workers=4, augment=False):
    return DataLoader(
        ScribbleDataset(h5_paths, scribbled_only=scribbled_only, augment=augment),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        worker_init_fn=_worker_init_fn if augment else None,
    )
