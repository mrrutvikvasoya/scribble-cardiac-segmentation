"""Scribble simulation from ground-truth labels.

Output convention:
    scribble[i, j] in {0, 1, 2, 3}  →  pixel labelled with that class
    scribble[i, j] == IGNORE_INDEX  →  pixel is unannotated
"""

from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    distance_transform_edt,
    label as connected_components,
)
from skimage.morphology import skeletonize

from utils.constants import IGNORE_INDEX


MIN_CLASS_PIXELS = 10
MIN_STROKE_PIXELS = 5
MIN_VISIBLE_PIXELS = 20

# A real annotator draws a single short pen stroke, not the full medial axis.
MAX_STROKE_LENGTH = 25
STROKE_RNG_SEED = 0

# Background scribble: scatter random pixels across the chest cavity, at
# least BG_MARGIN px from any foreground. Skeletonising the BG region instead
# collapses to the image edges and leaves the donut around the heart
# unsupervised, which makes the model over-predict foreground there.
BG_MARGIN = 3
BG_MAX_PIXELS = 400
BG_RNG_SEED = 0


# ---------------------------------------------------------------------------
# Per-(patient, slice, class) seed derivation.
# Top-level entry points accept a `run_seed` and derive per-call seeds so the
# stroke RNG actually varies across slices/patients/classes (and across the
# three training seeds). Without this, all `--seed 0/1/2` runs would train on
# byte-identical scribbles within each subject — std bars would only reflect
# training-side noise, not annotator-side noise.
# ---------------------------------------------------------------------------

def _str_to_int(s):
    """Deterministic, PYTHONHASHSEED-independent hash of a string into uint32."""
    h = 2_166_136_261
    for ch in s:
        h = ((h ^ ord(ch)) * 16_777_619) & 0xFFFF_FFFF
    return h


def _mix_seeds(*ints):
    """Mix any number of ints into a single uint32 seed."""
    s = 0
    for x in ints:
        s = ((s * 1_000_003) + int(x)) & 0xFFFF_FFFF
    return s


def _erode_safe(mask, iterations):
    """Erode up to `iterations` times, stopping early if <3 pixels remain."""
    result = mask.copy().astype(bool)
    for _ in range(iterations):
        candidate = binary_erosion(result)
        if candidate.sum() < 3:
            break
        result = candidate
    return result


def _skeletonize_to_stroke(mask):
    """Thin to a 1px centerline; dilate by 1px if the skeleton is very sparse."""
    skeleton = skeletonize(mask)
    if skeleton.sum() < MIN_VISIBLE_PIXELS:
        skeleton = binary_dilation(skeleton) & mask # makes the skeleton a little wider and keeps it inside the original allowed region.
    return skeleton


def _walk_arc(path_mask, max_length=MAX_STROKE_LENGTH, weight_map=None,
              rng_seed=STROKE_RNG_SEED):
    """Walk one 8-connected path through an already-prepared stroke support.

    With `weight_map`: start at the highest-score pixel, then at each step pick
    the unvisited 8-neighbor with the highest score. Without it: start at a
    random degree-1 endpoint (or random pixel if the support is a closed loop),
    then pick the first unvisited neighbor in scan order.

    `rng_seed` seeds the stroke RNG for both branches; callers should derive it
    from (run_seed, patient, slice, class) so the stroke actually varies across
    slices, patients, classes, and seeds. In the guided branch it only breaks
    ties between equal-score pixels — many guided maps (e.g. edge-distance) have
    large ties at the max, so a plain argmax would be identical across seeds and
    leave the geometric baseline with zero stroke-level variance.
    """
    path_mask = path_mask.astype(bool)
    if not path_mask.any():
        return path_mask

    pts = list(zip(*np.where(path_mask)))
    pt_set = set(pts)
    rng = np.random.default_rng(rng_seed)

    def degree(y, x):
        n = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                if (y + dy, x + dx) in pt_set:
                    n += 1
        return n

    def _pick_max(candidates):
        """Uniformly pick one of the highest-score candidates (seeded tie-break)."""
        w = np.array([weight_map[y, x] for (y, x) in candidates])
        tied = np.flatnonzero(w >= w.max() - 1e-9)
        return candidates[int(tied[rng.integers(len(tied))])]

    if weight_map is not None:
        start = _pick_max(pts)
    else:
        endpoints = [p for p in pts if degree(*p) == 1]
        candidates = endpoints if endpoints else pts
        start = candidates[int(rng.integers(len(candidates)))]

    arc = np.zeros_like(path_mask, dtype=bool)
    arc[start] = True
    visited = {start}
    current = start
    while int(arc.sum()) < max_length:
        nbrs = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nb = (current[0] + dy, current[1] + dx)
                if nb in pt_set and nb not in visited:
                    nbrs.append(nb)
        if not nbrs:
            break
        if weight_map is not None:
            # Score-aware step: follow the uncertainty ridge instead of
            # drifting in fixed scan-order direction. Ties broken with the
            # seeded RNG so equal-score maps still vary across seeds.
            next_pt = _pick_max(nbrs)
        else:
            next_pt = nbrs[0]
        visited.add(next_pt)
        arc[next_pt] = True
        current = next_pt
    return arc


def _trim_skeleton_to_arc(skeleton, max_length=MAX_STROKE_LENGTH, weight_map=None,
                          rng_seed=STROKE_RNG_SEED):
    """Take a single contiguous arc of at most `max_length` pixels.

    Forces a 1-pixel-wide skeleton, then walks 8-connected neighbours starting
    from a chosen pixel until the budget is reached or the path runs out.

    Start-pixel choice (matches README §3.5):
      - With `weight_map` (guided strokes): the highest-score skeleton pixel —
        anchors BALD/entropy-guided strokes at the most uncertain location.
      - Without `weight_map` (unguided strokes): a random endpoint if any,
        else a random skeleton pixel; `rng_seed` keeps it deterministic.

    Always walks even when the whole skeleton fits within `max_length`, so the
    output is a single 8-connected path — the raw skeleton can branch on
    irregular shapes, and a branched stroke would supervise extra pixels the
    user never "drew".
    """
    skeleton = skeleton.astype(bool)
    if not skeleton.any():
        return skeleton

    skeleton = skeletonize(skeleton)
    if not skeleton.any():
        return skeleton

    return _walk_arc(skeleton, max_length=max_length, weight_map=weight_map,
                     rng_seed=rng_seed)


def _lv_major_axis_line(mask, max_length):
    """Major-axis chord through the LV blood pool, clipped to the mask.

    PCA on the in-mask pixel coordinates gives the principal axis; we walk
    from the centroid in both directions along it, stopping at the mask
    boundary on each side. Unlike skeletonising a near-circular disk (which
    collapses to a tiny medial cross), this returns a clean ~diameter-length
    line — closing the LV-vs-RV/MYO scribble-length gap.
    """
    ys, xs = np.where(mask)
    if ys.size == 0:
        return np.zeros_like(mask, dtype=bool)
    cy_f, cx_f = float(ys.mean()), float(xs.mean())
    centered = np.column_stack([ys - cy_f, xs - cx_f]).astype(np.float64)
    if centered.shape[0] < 2:
        out = np.zeros_like(mask, dtype=bool)
        out[ys[0], xs[0]] = True
        return out
    cov = (centered.T @ centered) / centered.shape[0]
    _, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, -1]  # (dy, dx) — direction of largest variance
    H, W = mask.shape
    cy, cx = int(round(cy_f)), int(round(cx_f))
    line = np.zeros_like(mask, dtype=bool)
    if mask[cy, cx]:
        line[cy, cx] = True
    half = max_length // 2
    for sign in (-1, 1):
        for k in range(1, half + 1):
            y = int(round(cy_f + sign * k * axis[0]))
            x = int(round(cx_f + sign * k * axis[1]))
            if not (0 <= y < H and 0 <= x < W):
                break
            if not mask[y, x]:
                break
            line[y, x] = True
    return line


def _myo_midline(myo_mask):
    """Distance-transform midline of the MYO wall.

    skeletonize() of an annular region produces a ring (visually
    indistinguishable from a boundary outline). The distance-transform
    midline is independent of wall thickness or curvature.
    """
    dist = distance_transform_edt(myo_mask) # computes distance from each MYO pixel to the nearest background pixel
    if dist.max() < 1.0:
        return myo_mask.astype(bool)
    midline = myo_mask & (dist >= dist.max() * 0.4) # Keep pixels that are inside MYO and have distance at least 40% of the maximum distance.
    thinned = binary_erosion(midline) # Try to make the midline band thinner.
    if thinned.sum() >= MIN_STROKE_PIXELS: # If the thinned midline still has enough pixels, use it.
        return thinned.astype(bool)
    return midline.astype(bool)


def _background_stroke(label, margin=BG_MARGIN, cap=BG_MAX_PIXELS, seed=BG_RNG_SEED):
    """Sample up to `cap` background pixels at distance >= `margin` from any FG.

    Every pixel outside the foreground that is at least `margin` px from any
    FG pixel is eligible — this includes the chest cavity (the bulk of the
    pool) as well as zero-padded corners outside the body. That is intentional
    and correct: those pixels really are background, so labelling them class 0
    gives the model true supervision; restricting to a body bounding box would
    only narrow the supervision without changing its sign.
    """
    fg = label > 0
    rng = np.random.default_rng(seed)
    stroke = np.zeros_like(label, dtype=bool).ravel()

    if not fg.any():
        idx = rng.choice(label.size, size=min(cap, label.size), replace=False)
        stroke[idx] = True
        return stroke.reshape(label.shape)

    dist = distance_transform_edt(~fg)
    pool = np.flatnonzero((dist >= margin).ravel())
    if pool.size == 0:
        return stroke.reshape(label.shape)

    sampled = rng.choice(pool, size=min(cap, pool.size), replace=False)
    stroke[sampled] = True
    return stroke.reshape(label.shape)


_FG_INTERIORS = {
    1: lambda mask: _erode_safe(mask, 3),   # RV  — crescent
    2: _myo_midline,                         # MYO — thin ring
    3: lambda mask: _erode_safe(mask, 5),   # LV  — solid disk
}


def _short_line_at_centroid(mask, length):
    """Short horizontal line of exactly `length` pixels through the centroid.

    Used as a last-resort fallback when skeleton-walk fails (e.g. small LV
    slices near the apex). The line is clipped to the mask; if the centroid
    row cannot provide enough pixels (common for ring/crescent shapes), tries
    nearby rows before falling back to a single pixel.
    """
    ys, xs = np.where(mask)
    if ys.size == 0:
        return np.zeros_like(mask, dtype=bool)
    cy = int(round(ys.mean())) # Calculate approximate center of the object
    cx = int(round(xs.mean())) # Calculate approximate center of the object
    min_len = min(MIN_STROKE_PIXELS, int(mask.sum()), length)

    def row_segment(row):
        row_xs = np.flatnonzero(mask[row])
        if row_xs.size == 0:
            return np.zeros_like(mask, dtype=bool)
        anchor = int(row_xs[np.argmin(np.abs(row_xs - cx))])
        left = anchor
        while left > 0 and mask[row, left - 1]:
            left -= 1
        right = anchor + 1
        while right < mask.shape[1] and mask[row, right]:
            right += 1
        if right - left > length:
            start = min(max(anchor - length // 2, left), right - length)
            end = start + length
        else:
            start, end = left, right
        out = np.zeros_like(mask, dtype=bool)
        out[row, start:end] = True
        return out & mask

    # Take the contiguous in-mask run on the centroid row (row_segment walks
    # left/right while still inside the mask), NOT a raw horizontal span clipped
    # to the mask. For ring shapes (MYO) the centroid row crosses both walls, so
    # a clipped span returns two disconnected pieces; row_segment keeps a single
    # connected arc, so the fallback is always one stroke.
    line = row_segment(cy)
    if line.sum() >= min_len:
        return line
    best = line
    for row in sorted(range(mask.shape[0]), key=lambda r: (abs(r - cy), r)):
        candidate = row_segment(row)
        if candidate.sum() > best.sum():
            best = candidate
        if candidate.sum() >= min_len:
            return candidate
    yy, xx = np.indices(mask.shape)
    centroid_weight = -((yy - cy) ** 2 + (xx - cx) ** 2)
    arc = _walk_arc(mask, max_length=min(length, int(mask.sum())),
                    weight_map=centroid_weight)
    if arc.sum() > best.sum():
        best = arc
    if best.sum() >= min_len:
        return best
    components, n_components = connected_components(
        mask, structure=np.ones((3, 3), dtype=np.uint8)
    )
    for component_id in range(1, n_components + 1):
        component = components == component_id
        if component.sum() <= best.sum():
            continue
        component_arc = _walk_arc(
            component,
            max_length=min(length, int(component.sum())),
        )
        if component_arc.sum() > best.sum():
            best = component_arc
        if best.sum() >= min_len:
            return best
    if best.any():
        return best
    out = np.zeros_like(mask, dtype=bool) # If the line is empty (e.g. the centroid row has no mask pixels), fall back to the topmost mask pixel
    out[ys[0], xs[0]] = True # Mark the topmost mask pixel as True in the output array
    return out


def _foreground_stroke(label, c, max_length=MAX_STROKE_LENGTH,
                       rng_seed=STROKE_RNG_SEED):
    """Centerline arc for one foreground class.

    Empty mask → empty stroke. Tiny mask (below MIN_CLASS_PIXELS, e.g. apex
    slices with <10 LV pixels) → short centroid line, matching the README
    fallback contract — *not* a silent drop.

    LV (c=3) uses a major-axis chord through the full mask instead of
    skeletonising the eroded disk — skeletonisation of a near-circular blob
    collapses to a tiny medial cross and previously left LV with ~10 px while
    RV/MYO got ~25 px.
    """
    mask = label == c
    if not mask.any():
        return np.zeros_like(label, dtype=bool)
    if mask.sum() < MIN_CLASS_PIXELS:
        return _short_line_at_centroid(mask, length=min(10, max_length))

    if c == 3:
        stroke = _lv_major_axis_line(mask, max_length=max_length)
        if stroke.sum() >= MIN_STROKE_PIXELS:
            return stroke.astype(bool)
        # Fall through to the original path on the rare cases where the
        # major-axis line collapses (e.g. degenerate masks).

    interior = _FG_INTERIORS[c](mask)
    if c == 2:
        stroke = _walk_arc(interior, max_length=max_length, rng_seed=rng_seed)
    else:
        skeleton = _skeletonize_to_stroke(interior)
        stroke = _trim_skeleton_to_arc(skeleton, max_length=max_length,
                                       rng_seed=rng_seed)

    if stroke.sum() >= MIN_STROKE_PIXELS:
        return stroke.astype(bool)
    return _short_line_at_centroid(mask, length=min(10, max_length))


def generate_scribble_from_gt(label, max_stroke_length=MAX_STROKE_LENGTH,
                              slice_seed=STROKE_RNG_SEED):
    """Simulated scribble for one slice: BG scatter + one short arc per FG class.

    `slice_seed` controls all stochastic choices in this slice. Class strokes
    derive a per-class seed `mix(slice_seed, class_id)` so RV/MYO/LV don't
    share an RNG draw, and BG sampling uses `slice_seed` directly.
    """
    scribble = np.full(label.shape, IGNORE_INDEX, dtype=np.uint8)

    for c in (3, 1, 2):
        class_seed = _mix_seeds(slice_seed, c)
        stroke = _foreground_stroke(label, c, max_length=max_stroke_length,
                                    rng_seed=class_seed)
        if stroke.any():
            scribble[stroke] = c

    bg = _background_stroke(label, seed=slice_seed)
    if bg.any():
        scribble[bg] = 0

    return scribble


def write_scribbles_to_h5(h5_path, max_stroke_length=MAX_STROKE_LENGTH, run_seed=0):
    """Simulate and write a centerline scribble for every slice.

    `run_seed` is mixed with the patient id (h5 stem) and slice index to
    derive a per-slice seed, so re-running with a different `--seed` produces
    different stroke realisations within each subject.

    Returns annotated-slice count.
    """
    patient_seed = _mix_seeds(run_seed, _str_to_int(Path(h5_path).stem))
    annotated = 0
    with h5py.File(h5_path, "r+") as f:
        n = f["label"].shape[0]
        for i in range(n):
            scribble = generate_scribble_from_gt(
                f["label"][i],
                max_stroke_length=max_stroke_length,
                slice_seed=_mix_seeds(patient_seed, i),
            )
            f["scribble"][i] = scribble
            if (scribble != IGNORE_INDEX).any():
                annotated += 1
    return annotated


def _guided_stroke(c, support, score_map, max_length, rng_seed):
    """One score-anchored arc over `support`.

    MYO (c==2) walks the band directly; RV/LV skeletonise first. Shared by the
    primary top-fraction placement and the full-interior retry below.
    """
    if c == 2:
        return _walk_arc(support, max_length=max_length,
                         weight_map=score_map, rng_seed=rng_seed)
    base = _skeletonize_to_stroke(support)
    return _trim_skeleton_to_arc(base, max_length=max_length,
                                 weight_map=score_map, rng_seed=rng_seed)


def generate_guided_scribble(label, score_map, top_fraction=0.30,
                             max_stroke_length=MAX_STROKE_LENGTH,
                             slice_seed=STROKE_RNG_SEED, patient_tag=""):
    """Place foreground strokes at the top-`top_fraction` of `score_map` inside
    each class interior; background scatter unchanged.

    Returns `(scribble, guided_status)`, where `guided_status[c]` is True if
    class `c` received a score-anchored (guided) stroke and False if it fell
    back to the unguided centerline. Callers aggregate this to report the
    centerline-fallback rate per mode instead of letting it stay silent.

    Class interiors are produced by `_FG_INTERIORS[c]` — the same erosion used
    by the centerline path (LV: erode 5 px, RV: erode 3 px, MYO: midline) so
    guided and unguided placement target the same structural region.

    Strokes are anchored at the highest-score pixel of each class, then
    `_walk_arc` follows the score ridge. If the top-fraction support is too thin
    to walk, the class retries on the FULL interior (still anchored at the
    max-score pixel) so the stroke stays guided; only a degenerate interior
    drops to the centerline. This keeps the centerline-fallback rate low and
    comparable across guided modes, so placement-isolation ablations (e.g.
    BALD-guided vs edge-distance-guided) are not silently contaminated by one
    mode reverting to centerline more often than the other.

    A flat-score warning fires when `score_map[interior].std()` is below 1e-9.
    """
    scribble = np.full(label.shape, IGNORE_INDEX, dtype=np.uint8)
    guided_status = {}

    for c in range(1, 4):
        class_seed = _mix_seeds(slice_seed, c)
        mask = label == c
        if not mask.any():
            continue
        if mask.sum() < MIN_CLASS_PIXELS:
            # Tiny classes get the short centroid line via _foreground_stroke —
            # the same contract as the centerline path (so this case does not
            # differ across modes), but it is not a *guided* stroke.
            stroke = _foreground_stroke(label, c, max_length=max_stroke_length,
                                        rng_seed=class_seed)
            guided_status[c] = False
            if stroke.any():
                scribble[stroke] = c
            continue

        interior = _FG_INTERIORS[c](mask)
        if interior.sum() < MIN_CLASS_PIXELS:
            stroke = _foreground_stroke(label, c, max_length=max_stroke_length,
                                        rng_seed=class_seed)
            guided_status[c] = False
        else:
            scores = score_map[interior]
            if float(scores.std()) < 1e-9:
                tag = f" [{patient_tag}]" if patient_tag else ""
                print(f"  [scribble] flat score map for class {c}{tag}: "
                      f"guided == centerline (std={float(scores.std()):.2e})")
            threshold = np.quantile(scores, 1.0 - top_fraction)
            top_mask = interior & (score_map >= threshold)
            stroke = _guided_stroke(c, top_mask, score_map,
                                    max_stroke_length, class_seed)
            if stroke.sum() < MIN_STROKE_PIXELS:
                # Top-fraction support too thin to walk: retry on the full
                # interior, still anchored at the max-score pixel, before
                # giving up to the unguided centerline.
                stroke = _guided_stroke(c, interior, score_map,
                                        max_stroke_length, class_seed)
            if stroke.sum() < MIN_STROKE_PIXELS:
                stroke = _foreground_stroke(label, c, max_length=max_stroke_length,
                                            rng_seed=class_seed)
                guided_status[c] = False
            else:
                guided_status[c] = True

        if stroke.any():
            scribble[stroke] = c

    bg = _background_stroke(label, seed=slice_seed)
    if bg.any():
        scribble[bg] = 0

    return scribble, guided_status


def _edge_distance_score(label_vol):
    """Per-pixel "closeness to GT class boundary" score for the edge_distance mode.

    For each slice and each foreground class c in {1, 2, 3}:
        mask     = (label == c)
        boundary = mask XOR erode(mask, 1)          # 1-pixel inner edge
        dist     = distance_transform_edt(~boundary) # dist to nearest edge pixel
        slc_score = 1 / (1 + dist) * mask           # high near edge, only inside class

    The returned (Z, H, W) float32 array slots straight into
    `write_guided_scribbles_to_h5` — the existing guided-placement code then
    anchors strokes at the highest-score pixel inside each class's eroded
    interior, which here is the pixel closest to the original class boundary.

    Why this mode exists: BALD-guided placement anchors strokes at high-
    uncertainty pixels, which tend to cluster near object boundaries because
    that's where the model is least certain. This mode produces boundary-
    proximal strokes *without* any learned uncertainty signal — a control
    that lets us disentangle "uncertainty signal carries information" from
    "BALD scores correlate with boundary proximity".
    """
    Z, H, W = label_vol.shape
    score = np.zeros((Z, H, W), dtype=np.float32)
    for i in range(Z):
        slc = label_vol[i]
        for c in (1, 2, 3):
            mask = slc == c
            if not mask.any():
                continue
            eroded = binary_erosion(mask)
            boundary = mask & ~eroded
            if not boundary.any():
                # Class too thin to erode (e.g. tiny apex slice) — treat the
                # whole mask as the boundary so the stroke still has something
                # to anchor on.
                boundary = mask
            dist = distance_transform_edt(~boundary).astype(np.float32)
            slc_score = (1.0 / (1.0 + dist)) * mask
            # FG classes are mutually exclusive, so np.maximum is just a union.
            np.maximum(score[i], slc_score, out=score[i])
    return score


def edge_distance_score_volume(h5_path):
    """Load the GT label from an h5 file and return its edge-distance score.

    Mirrors the (Z, H, W) shape and float32 dtype of the BALD score volume
    produced by `patient_mc_inference`, so the AL loop can pass it to
    `write_guided_scribbles_to_h5` unchanged.
    """
    with h5py.File(h5_path, "r") as f:
        label_vol = f["label"][:]
    return _edge_distance_score(label_vol)


def write_guided_scribbles_to_h5(h5_path, score_volume, top_fraction=0.30,
                                 max_stroke_length=MAX_STROKE_LENGTH, run_seed=0):
    """Write a score-guided scribble for every slice. `score_volume` is (Z, H, W).

    `run_seed` is mixed with patient id and slice index so different training
    seeds produce different stroke realisations.

    Returns annotated-slice count.
    """
    stem = Path(h5_path).stem
    patient_seed = _mix_seeds(run_seed, _str_to_int(stem))
    annotated = 0
    present = {1: 0, 2: 0, 3: 0}
    fellback = {1: 0, 2: 0, 3: 0}
    with h5py.File(h5_path, "r+") as f:
        n = f["label"].shape[0]
        for i in range(n):
            scribble, guided_status = generate_guided_scribble(
                f["label"][i],
                score_volume[i],
                top_fraction=top_fraction,
                max_stroke_length=max_stroke_length,
                slice_seed=_mix_seeds(patient_seed, i),
                patient_tag=f"{stem}/z{i}",
            )
            f["scribble"][i] = scribble
            if (scribble != IGNORE_INDEX).any():
                annotated += 1
            for c, guided in guided_status.items():
                present[c] += 1
                if not guided:
                    fellback[c] += 1
    # Make the centerline fallback visible (Finding 1): one line per volume so
    # per-mode fallback rates are greppable from the training log.
    if sum(fellback.values()):
        names = {1: "RV", 2: "MYO", 3: "LV"}
        parts = "  ".join(f"{names[c]}={fellback[c]}/{present[c]}"
                          for c in (1, 2, 3) if present[c])
        print(f"  [scribble] {stem}: centerline-fallback {parts}")
    return annotated
