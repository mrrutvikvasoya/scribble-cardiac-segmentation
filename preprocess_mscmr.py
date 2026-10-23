"""Preprocess MSCMR into the same h5 schema SmartScribble uses for ACDC.

Output layout (under --out_dir):
    train/<subject>.h5   25 files
    val/<subject>.h5      5 files
    test/<subject>.h5    15 files

Each h5 file contains:
    image    (Z, 256, 256) float32  in [0, 1]
    label    (Z, 256, 256) int8     dense GT, values in {0, 1, 2, 3}
    scribble (Z, 256, 256) uint8    all IGNORE_INDEX (train.py fills it per round)

Plus a `voxel_spacing` attribute on the file root: (sz, sy, sx) float32, in mm,
matching the stored array axis order so MedPy's HD95 in `evaluate.py` reads it
positionally without reinterpreting.

Two sources are merged today (today's INPUT ADAPTER):
    1. MSCMR_dataset/<split>/images/<subject>_DE.nii.gz
         -> raw image + per-case voxel spacing from the NIfTI header.
    2. MSCMR_preprocessed/MSCMR_<split>_<slices|volumes>/<...>.h5
         -> dense GT label (the new MSCMR_dataset/<split>/labels/ folder
            ships sparse scribbles only for train, dense manuals for val/test).

If MSCMR ever ships dense labels in NIfTI form alongside the images, swap the
body of `load_subject()` to read everything from MSCMR_dataset and keep the
TRANSFORM + WRITER below unchanged - the on-disk output remains byte-equivalent.

The current schema is identical to ACDC's preprocess.py output so the rest of
SmartScribble (loader, AL loop, training, evaluation) runs without modification.
"""

import argparse
import re
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
from skimage.transform import resize

from utils.constants import IGNORE_INDEX


CROP_SIZE = 256
CLIP_STD = 3.0

# (split  ->  NIfTI subdir under MSCMR_dataset,  label subdir under MSCMR_preprocessed)
SPLIT_LAYOUT = {
    "train": ("train",   "MSCMR_training_slices"),
    "val":   ("val",     "MSCMR_training_volumes"),
    "test":  ("TestSet", "MSCMR_testing_volumes"),
}

_SLICE_RE = re.compile(r"^(?P<subject>.+)_slice_(?P<idx>\d+)\.h5$")


# ----------------------------------------------------------------------
# INPUT ADAPTER - the only place that knows the current source layout.
# Swap the bodies of `load_subject()` and its helpers when MSCMR ships in
# a new format. The transform + writer below stay identical so the on-disk
# output is byte-equivalent across input sources.
# ----------------------------------------------------------------------

def _read_nifti_image_and_spacing(nifti_path):
    """Load NIfTI as (Z, H, W) float64 with array-axis-order spacing in mm.

    nibabel returns the array in (X, Y, Z) order. WSL4MIS produced the labels
    we read from MSCMR_preprocessed/ via SimpleITK, whose GetArrayFromImage
    yields (Z, Y, X). To match, we transpose nibabel's array to (Z, Y, X) and
    call that (Z, H, W); spacing is reordered the same way so `evaluate.py`'s
    MedPy call reads (sz, sy, sx) positionally.
    """
    nii = nib.load(str(nifti_path))
    arr = nii.get_fdata()
    if arr.ndim != 3:
        raise ValueError(f"{nifti_path}: expected 3D NIfTI, got shape {arr.shape}")
    sx, sy, sz = (float(z) for z in nii.header.get_zooms()[:3])
    return np.transpose(arr, (2, 1, 0)).astype(np.float64), (sz, sy, sx)


def _stack_train_slices(slice_root, subject):
    """Stack `<subject>_slice_<N>.h5` files into a (Z, H, W) dense-label volume.

    Only the dense `label` dataset is read - image comes from NIfTI, the
    real `scribble` dataset is ignored (output uses an all-IGNORE placeholder
    so SmartScribble simulates scribbles per round, matching ACDC behaviour).

    Filenames are sorted numerically by slice index, not lexically (otherwise
    slice_10 would sort before slice_2). The slice indices must be a contiguous
    0..N-1 sequence; gaps fail loudly rather than silently truncating volumes.
    """
    pairs = []
    for p in sorted(slice_root.glob(f"{subject}_slice_*.h5")):
        m = _SLICE_RE.match(p.name)
        if m is None:
            continue
        pairs.append((int(m["idx"]), p))
    if not pairs:
        raise FileNotFoundError(
            f"No slice files found for subject {subject!r} in {slice_root}")
    pairs.sort(key=lambda t: t[0])
    indices = [i for i, _ in pairs]
    if indices != list(range(len(pairs))):
        raise ValueError(
            f"{subject}: slice indices not contiguous from 0; got {indices}")
    slabs = []
    for _, p in pairs:
        with h5py.File(p, "r") as f:
            slabs.append(np.asarray(f["label"][:]))
    return np.stack(slabs)


def _load_volume_label(volume_path):
    with h5py.File(volume_path, "r") as f:
        return np.asarray(f["label"][:])


def load_subject(subject, split, mscmr_dataset_root, mscmr_preprocessed_root):
    """Adapter: load one MSCMR subject from the current source layout.

    Returns:
        image   (Z, H, W) float64, raw NIfTI intensities (normalisation later)
        label   (Z, H, W) int8, dense GT in {0, 1, 2, 3}
        spacing (sz, sy, sx) tuple of floats in mm, matching array axis order

    Raises:
        FileNotFoundError if either the NIfTI image or the dense label is
            missing for the requested subject.
        ValueError if image and label shapes disagree, label has unexpected
            classes, or the NIfTI spacing is non-positive / non-finite.

    Adapter-level invariants are checked here so a contract violation surfaces
    at the boundary, not five steps later inside the transform.
    """
    nifti_subdir, label_subdir = SPLIT_LAYOUT[split]
    nifti_path = mscmr_dataset_root / nifti_subdir / "images" / f"{subject}.nii.gz"
    if not nifti_path.exists():
        raise FileNotFoundError(
            f"Image NIfTI missing for {subject!r} (split={split}): {nifti_path}")

    image, spacing = _read_nifti_image_and_spacing(nifti_path)

    label_root = mscmr_preprocessed_root / label_subdir
    if split == "train":
        label = _stack_train_slices(label_root, subject)
    else:
        label_path = label_root / f"{subject}.h5"
        if not label_path.exists():
            raise FileNotFoundError(
                f"Dense label volume missing for {subject!r} (split={split}): "
                f"{label_path}")
        label = _load_volume_label(label_path)

    label = label.astype(np.int8)

    if image.shape != label.shape:
        raise ValueError(
            f"{subject}: image shape {image.shape} != label shape {label.shape}")
    uniq = set(int(v) for v in np.unique(label).tolist())
    if not uniq.issubset({0, 1, 2, 3}):
        raise ValueError(
            f"{subject}: label has unexpected classes {sorted(uniq)}; "
            f"expected subset of {{0, 1, 2, 3}}")
    if any(s <= 0 or not np.isfinite(s) for s in spacing):
        raise ValueError(f"{subject}: invalid spacing {spacing}")

    return image, label, spacing


def subjects_in_split(split, mscmr_dataset_root):
    """List subject IDs for one split, derived from the NIfTI image filenames."""
    nifti_subdir, _ = SPLIT_LAYOUT[split]
    img_dir = mscmr_dataset_root / nifti_subdir / "images"
    return sorted(p.name[:-len(".nii.gz")] for p in img_dir.glob("*.nii.gz"))


# ----------------------------------------------------------------------
# TRANSFORM - locked, never changes when the input source changes.
# ----------------------------------------------------------------------

def normalize(vol):
    """Z-score -> clip +/- CLIP_STD -> rescale to [0, 1]. Same as ACDC."""
    std = float(vol.std())
    if std < 1e-8:
        return np.zeros_like(vol, dtype=np.float32)
    v = (vol - vol.mean()) / std
    v = np.clip(v, -CLIP_STD, CLIP_STD)
    return ((v + CLIP_STD) / (2 * CLIP_STD)).astype(np.float32)


def _resize_image_slice(slc):
    out = resize(slc, (CROP_SIZE, CROP_SIZE), order=1,
                 mode="reflect", anti_aliasing=True, preserve_range=True)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _resize_label_slice(slc):
    out = resize(slc.astype(np.float32), (CROP_SIZE, CROP_SIZE), order=0,
                 mode="reflect", anti_aliasing=False, preserve_range=True)
    return np.round(out).astype(np.int8)


def resize_to_crop(image, label):
    """Resize each (H, W) slice of a (Z, H, W) volume to (Z, 256, 256).

    Image uses bilinear (order=1) + anti-aliasing; label uses nearest (order=0)
    so class IDs remain integer-valued. Returns the resized arrays plus the
    native pre-resize (H, W) so spacing can be adjusted per file.
    """
    Z = image.shape[0]
    img_r = np.stack([_resize_image_slice(image[i]) for i in range(Z)])
    lbl_r = np.stack([_resize_label_slice(label[i]) for i in range(Z)])
    return img_r, lbl_r, image.shape[1:]


def adjusted_spacing(spacing_native, native_hw):
    """Resize-adjusted spacing in (sz, sy, sx) mm.

    Resizing rescales the physical extent each pixel covers, so in-plane
    spacing scales by (native / target). Through-plane (sz) is unchanged.
    """
    sz, sy_n, sx_n = spacing_native
    H_n, W_n = native_hw
    return (sz, sy_n * H_n / CROP_SIZE, sx_n * W_n / CROP_SIZE)


# ----------------------------------------------------------------------
# WRITER - locked, never changes. The boundary contract is enforced here:
# any future adapter that violates this contract fails loudly before any
# file is written, so a partial / silently-wrong h5 cannot land on disk.
# ----------------------------------------------------------------------

def write_subject(out_path, image, label, spacing):
    """Write one subject's preprocessed volume with the ACDC-compatible schema."""
    if image.dtype != np.float32:
        raise ValueError(f"{out_path}: image dtype {image.dtype}, expected float32")
    if image.shape != label.shape:
        raise ValueError(
            f"{out_path}: image shape {image.shape} != label shape {label.shape}")
    if image.shape[1:] != (CROP_SIZE, CROP_SIZE):
        raise ValueError(
            f"{out_path}: in-plane shape {image.shape[1:]} != "
            f"({CROP_SIZE}, {CROP_SIZE})")
    if not np.isfinite(image).all():
        raise ValueError(f"{out_path}: image has non-finite values")
    if float(image.min()) < 0.0 or float(image.max()) > 1.0:
        raise ValueError(
            f"{out_path}: image range [{image.min()}, {image.max()}] "
            f"outside [0, 1]")
    uniq = set(int(v) for v in np.unique(label).tolist())
    if not uniq.issubset({0, 1, 2, 3}):
        raise ValueError(
            f"{out_path}: label has classes {sorted(uniq)} outside {{0,1,2,3}}")
    if len(spacing) != 3 or any(s <= 0 or not np.isfinite(s) for s in spacing):
        raise ValueError(
            f"{out_path}: spacing {spacing} - all three values must be positive "
            f"and finite")

    scribble = np.full(label.shape, IGNORE_INDEX, dtype=np.uint8)
    with h5py.File(out_path, "w") as f:
        f.create_dataset("image", data=image, compression="gzip")
        f.create_dataset("label", data=label.astype(np.int8), compression="gzip")
        f.create_dataset("scribble", data=scribble, compression="gzip")
        f.attrs["voxel_spacing"] = np.asarray(spacing, dtype=np.float32)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess MSCMR (NIfTI image + dense h5 label) into SmartScribble h5.")
    parser.add_argument(
        "--mscmr_dataset", type=Path,
        default=Path("/home/a85d/solr-home/CV/MSCMR_dataset"),
        help="Source root for NIfTI images (and authoritative voxel spacing).")
    parser.add_argument(
        "--mscmr_preprocessed", type=Path,
        default=Path("/home/a85d/solr-home/CV/MSCMR_preprocessed"),
        help="Source root for dense labels. (MSCMR_dataset/<split>/labels/ "
             "ships sparse scribbles for train and dense manuals for val/test; "
             "we read dense labels uniformly from here.)")
    parser.add_argument(
        "--out_dir", type=Path,
        default=Path(__file__).parent / "data/h5_mscmr",
        help="Output root. {train,val,test}/<subject>.h5 created underneath.")
    args = parser.parse_args()

    if not args.mscmr_dataset.exists():
        raise FileNotFoundError(f"MSCMR_dataset root missing: {args.mscmr_dataset}")
    if not args.mscmr_preprocessed.exists():
        raise FileNotFoundError(f"MSCMR_preprocessed root missing: {args.mscmr_preprocessed}")

    print(f"MSCMR_dataset      : {args.mscmr_dataset}")
    print(f"MSCMR_preprocessed : {args.mscmr_preprocessed}")
    print(f"out_dir            : {args.out_dir}\n")

    counts = {}
    for split in ("train", "val", "test"):
        out = args.out_dir / split
        out.mkdir(parents=True, exist_ok=True)
        # Clear stale h5 so a re-run never silently mixes new outputs with
        # leftovers from a previous input set.
        for stale in out.glob("*.h5"):
            stale.unlink()

        subjects = subjects_in_split(split, args.mscmr_dataset)
        print(f"=== {split} ({len(subjects)} subjects) ===")
        for subject in subjects:
            image, label, spacing = load_subject(
                subject, split, args.mscmr_dataset, args.mscmr_preprocessed)
            image_norm = normalize(image)
            image_r, label_r, native_hw = resize_to_crop(image_norm, label)
            spacing_r = adjusted_spacing(spacing, native_hw)
            write_subject(out / f"{subject}.h5", image_r, label_r, spacing_r)
            print(f"  [{split}] {subject} OK  native={image.shape}  "
                  f"native_spacing={tuple(round(s, 3) for s in spacing)}  "
                  f"final_spacing={tuple(round(s, 3) for s in spacing_r)}")
        counts[split] = len(subjects)

    print("\n" + "  ".join(f"{k}={v}" for k, v in counts.items())
          + f"  total={sum(counts.values())}")


if __name__ == "__main__":
    main()
