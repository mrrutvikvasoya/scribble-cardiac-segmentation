"""Add a `voxel_spacing` attribute to existing .h5 files that pre-date the
per-case spacing addition. Idempotent: skips files that already have the
attribute. The values written are array-axis order `(sz, sy, sx)`.

ACDC: spacing is read from the original NIfTI volume in the raw `database/`
directory (matched by `patient<NNN>_<frame>.nii.gz` → `patient<NNN>_<ED|ES>.h5`).
If the source NIfTI is unavailable, the CLI fallback is used instead — this
is also the default behaviour of `evaluate.py`, so impact is the same.

MSCMR: source archives do not expose spacing; the resize-adjusted MSCMR
default is written, matching what `preprocess_mscmr.py` produces today.

Usage:
    python scripts/patch_voxel_spacing.py --h5_root data/h5 --raw_nifti /path/to/database
    python scripts/patch_voxel_spacing.py --h5_root data/h5_mscmr --mode mscmr
"""

import argparse
import configparser
from pathlib import Path

import h5py
import numpy as np


ACDC_FALLBACK = (10.0, 1.367, 1.367)
# Keep these in sync with `preprocess_mscmr.py` so a re-patched volume matches
# what a fresh preprocess pass would have written.
MSCMR_NATIVE_IN_PLANE = 0.729
MSCMR_SLICE_THICKNESS = 5.0
CROP_SIZE = 256


def _read_acdc_spacing(nifti_path):
    """Read (sz, sy, sx) from a NIfTI volume — matches preprocess.read_voxel_spacing."""
    import nibabel as nib
    s_H, s_W, s_Z = (float(z) for z in nib.load(str(nifti_path)).header.get_zooms()[:3])
    return (s_Z, s_H, s_W)


def _frame_lookup(patient_dir):
    """Map "ED"/"ES" → frame number using Info.cfg."""
    text = "[s]\n" + (patient_dir / "Info.cfg").read_text()
    cp = configparser.ConfigParser()
    cp.read_string(text)
    return {"ED": int(cp["s"]["ed"]), "ES": int(cp["s"]["es"])}


def _patch_one(h5_path, spacing):
    with h5py.File(h5_path, "a") as f:
        if "voxel_spacing" in f.attrs:
            return False
        f.attrs["voxel_spacing"] = np.asarray(spacing, dtype=np.float32)
        return True


def _resize_adjusted_spacing(native_hw):
    h, w = native_hw
    return (
        MSCMR_SLICE_THICKNESS,
        MSCMR_NATIVE_IN_PLANE * (h / CROP_SIZE),
        MSCMR_NATIVE_IN_PLANE * (w / CROP_SIZE),
    )


def patch_acdc(h5_root, raw_root, fallback=ACDC_FALLBACK):
    patched, skipped, fell_back = 0, 0, 0
    for split in ("train", "val", "test"):
        d = h5_root / split
        if not d.exists():
            continue
        for h5_path in sorted(d.glob("*.h5")):
            stem = h5_path.stem
            pid, tag = stem.rsplit("_", 1)
            spacing = fallback
            if raw_root is not None:
                src_dir = raw_root / "training" / pid
                if not src_dir.exists():
                    src_dir = raw_root / "testing" / pid
                if src_dir.exists() and (src_dir / "Info.cfg").exists():
                    cfg = _frame_lookup(src_dir)
                    nifti = src_dir / f"{pid}_frame{cfg[tag]:02d}.nii.gz"
                    if nifti.exists():
                        spacing = _read_acdc_spacing(nifti)
                    else:
                        fell_back += 1
                else:
                    fell_back += 1
            if _patch_one(h5_path, spacing):
                patched += 1
            else:
                skipped += 1
    print(f"ACDC: patched={patched}  skipped (already tagged)={skipped}  fell back to default={fell_back}")


def patch_mscmr(h5_root, default_native_hw=(192, 192)):
    """MSCMR sources do not expose spacing; use the resize-adjusted default
    that matches `preprocess_mscmr.py`. `default_native_hw` is what
    preprocess_mscmr would have seen if rerun today — override only if you
    know the true native dimensions of your archive.
    """
    spacing = _resize_adjusted_spacing(default_native_hw)
    patched, skipped = 0, 0
    for split in ("train", "val", "test"):
        d = h5_root / split
        if not d.exists():
            continue
        for h5_path in sorted(d.glob("*.h5")):
            if _patch_one(h5_path, spacing):
                patched += 1
            else:
                skipped += 1
    print(f"MSCMR: patched={patched}  skipped (already tagged)={skipped}  spacing={spacing}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--h5_root", type=Path, required=True,
                        help="Root of preprocessed h5 splits (data/h5 or data/h5_mscmr).")
    parser.add_argument("--mode", choices=("acdc", "mscmr"), default="acdc")
    parser.add_argument("--raw_nifti", type=Path, default=None,
                        help="ACDC only: raw `database/` dir for per-case spacing. "
                             "Defaults to /home/a85d/solr-home/CV/database if it exists.")
    args = parser.parse_args()

    if args.mode == "acdc":
        raw = args.raw_nifti
        if raw is None:
            guess = Path("/home/a85d/solr-home/CV/database")
            raw = guess if guess.exists() else None
        patch_acdc(args.h5_root, raw)
    else:
        patch_mscmr(args.h5_root)


if __name__ == "__main__":
    main()
