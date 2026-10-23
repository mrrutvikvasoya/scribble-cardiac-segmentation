"""Preprocess ACDC NIfTI volumes into .h5 slice files.

Pipeline per patient frame:
    load -> z-normalise -> center-crop/pad to 256x256 -> save .h5

Output keys:
    image    (Z, 256, 256) float32
    label    (Z, 256, 256) int8     class in {0,1,2,3}
    scribble (Z, 256, 256) uint8    IGNORE_INDEX everywhere (filled in by train.py)
"""

import argparse
import configparser
import random
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np

from utils.constants import IGNORE_INDEX


SEED = 42
VAL_RATIO = 0.20
CROP_SIZE = 256
CLIP_STD = 3.0


def read_cfg(patient_dir):
    """Parse Info.cfg -> {"ED": frame_num, "ES": frame_num}."""
    text = "[s]\n" + (patient_dir / "Info.cfg").read_text()
    cp = configparser.ConfigParser()
    cp.read_string(text)
    return {"ED": int(cp["s"]["ed"]), "ES": int(cp["s"]["es"])}


def load_nii(path, dtype):
    return nib.load(str(path)).get_fdata().astype(dtype)


def read_voxel_spacing(path):
    """Voxel spacing in mm, ordered to match the stored `(Z, H, W)` array axes.
    """
    s_H, s_W, s_Z = (float(z) for z in nib.load(str(path)).header.get_zooms()[:3])
    return (s_Z, s_H, s_W)


def normalize(vol):
    """Z-score normalise, clip +/-3 sigma, rescale to [0, 1]."""
    std = vol.std()
    if std < 1e-8:
        return np.zeros_like(vol, dtype=np.float32)
    vol = (vol - vol.mean()) / std
    vol = np.clip(vol, -CLIP_STD, CLIP_STD)
    return ((vol + CLIP_STD) / (2 * CLIP_STD)).astype(np.float32)


def crop_pad(arr, size=CROP_SIZE):
    """Center-crop or zero-pad H and W axes to `size`."""
    for axis in (0, 1):
        n = arr.shape[axis]
        if n == size:
            continue
        if n < size:
            pad = size - n
            pw = [(0, 0), (0, 0), (0, 0)]
            pw[axis] = (pad // 2, pad - pad // 2)
            arr = np.pad(arr, pw, mode="constant", constant_values=0)
        else:
            start = (n - size) // 2
            sl = [slice(None), slice(None), slice(None)]
            sl[axis] = slice(start, start + size)
            arr = arr[tuple(sl)]
    return arr


def save_h5(path, image, label, voxel_spacing):
    """Write (Z, H, W) image + label + all-IGNORE scribble to .h5.

    `voxel_spacing` is `(sz, sy, sx)` - same axis order as the stored array -
    so MedPy's HD95 in evaluate.py reads it positionally without surprises.
    """
    img = np.transpose(image, (2, 0, 1)).astype(np.float32)
    lbl = np.transpose(label, (2, 0, 1)).astype(np.int8)
    scr = np.full(lbl.shape, IGNORE_INDEX, dtype=np.uint8)
    with h5py.File(path, "w") as f:
        f.create_dataset("image", data=img, compression="gzip")
        f.create_dataset("label", data=lbl, compression="gzip")
        f.create_dataset("scribble", data=scr, compression="gzip")
        f.attrs["voxel_spacing"] = np.asarray(voxel_spacing, dtype=np.float32)


def process_patient(patient_dir, out_dir, pid):
    """Write one .h5 per (ED, ES) frame. Requires ground-truth NIfTI to exist;
    fails loudly if not, because evaluate.py would silently produce garbage
    Dice scores against an all-zero label."""
    cfg = read_cfg(patient_dir)
    for frame_num, tag in [(cfg["ED"], "ED"), (cfg["ES"], "ES")]:
        stem = f"{pid}_frame{frame_num:02d}"
        image = load_nii(patient_dir / f"{stem}.nii.gz", np.float32)
        gt_path = patient_dir / f"{stem}_gt.nii.gz"
        if not gt_path.exists():
            raise FileNotFoundError(
                f"Ground truth missing for {stem}. Test patients require "
                f"GT for Dice/HD95; re-export with labels or move this patient "
                f"out of the input directory."
            )
        label = load_nii(gt_path, np.int8)
        spacing = read_voxel_spacing(patient_dir / f"{stem}.nii.gz")
        save_h5(
            out_dir / f"{pid}_{tag}.h5",
            crop_pad(normalize(image)),
            crop_pad(label),
            voxel_spacing=spacing,
        )


def train_val_split(patients, val_ratio, seed):
    """Patient-level split using a local RNG so global state is not mutated."""
    rng = random.Random(seed)
    pts = list(patients)
    rng.shuffle(pts)
    n_val = round(len(pts) * val_ratio)
    return pts[n_val:], pts[:n_val]


def main():
    parser = argparse.ArgumentParser(description="Preprocess ACDC .nii.gz -> .h5")
    parser.add_argument("--train_dir", type=Path,
                        default=Path("/home/a85d/solr-home/CV/database/training"))
    parser.add_argument("--test_dir", type=Path,
                        default=Path("/home/a85d/solr-home/CV/database/testing"))
    parser.add_argument("--out_dir", type=Path,
                        default=Path("/home/a85d/solr-home/CV/SmartScribble/data/h5"))
    args = parser.parse_args()

    train_out = args.out_dir / "train"
    val_out = args.out_dir / "val"
    test_out = args.out_dir / "test"
    for d in (train_out, val_out, test_out):
        d.mkdir(parents=True, exist_ok=True)
        # Clear stale .h5 files so a rerun never silently mixes new outputs
        # with leftovers from a previous input set.
        for old in d.glob("*.h5"):
            old.unlink()

    all_train = sorted(p for p in args.train_dir.iterdir() if p.name.startswith("patient"))
    train_pts, val_pts = train_val_split(all_train, VAL_RATIO, SEED)
    val_names = {p.name for p in val_pts}

    print(f"train={len(train_pts)}  val={len(val_pts)}")
    for p in all_train:
        out = val_out if p.name in val_names else train_out
        process_patient(p, out, p.name)
        print(f"  [{out.name}] {p.name} OK")

    all_test = sorted(p for p in args.test_dir.iterdir() if p.name.startswith("patient"))
    print(f"test={len(all_test)}")
    for p in all_test:
        process_patient(p, test_out, p.name)
        print(f"  [test] {p.name} OK")

    counts = {split: len(list((args.out_dir / split).glob("*.h5"))) for split in ("train", "val", "test")}
    print("\n" + "  ".join(f"{k}={v}" for k, v in counts.items()) + f"  total={sum(counts.values())}")


if __name__ == "__main__":
    main()
