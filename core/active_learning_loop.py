"""Active learning rounds 1..N.

Six selection modes:
    "bald"             — BALD ranking + BALD-guided placement (proposed method).
    "entropy"          — predictive-entropy ranking + entropy-guided placement
                         (max-entropy baseline; tests epistemic-vs-total uncertainty).
    "random"           — uniform-random sampling + centerline strokes (lower-bound baseline).
    "bald_centerline"  — BALD ranking + centerline placement (ablation that isolates
                         whether the gain comes from ranking or from placement).
    "random_bald"      — uniform-random sampling + BALD-guided placement (paired
                         ablation: holds placement at BALD-guided, varies only the
                         ranking — the deployment-realistic ranking ablation).
    "edge_distance"    — uniform-random sampling + edge-distance-guided placement
                         from the GT label (no model uncertainty). Boundary-vs-
                         uncertainty disentangler: BALD strokes cluster near
                         boundaries because that's where the model is uncertain;
                         this mode hits the same regions using only the GT, so
                         comparing `random_bald` vs `edge_distance` isolates the
                         uncertainty signal from the boundary-proximity effect.
"""

import csv
import random
from pathlib import Path

from core.image_selector import patient_mc_inference, score_candidates
from core.trainer import run_visualizations, train_one_round
from utils.scribble_generator import (
    edge_distance_score_volume,
    write_guided_scribbles_to_h5,
    write_scribbles_to_h5,
)
from utils.uncertainty import bald_from_samples, entropy_from_samples
from utils.visualization import save_curated_selection_figure


SUPPORTED_MODES = ("bald", "entropy", "random", "bald_centerline", "random_bald",
                   "edge_distance")
T_MC = 20
TOP_FRACTION = 0.30   # top-X% of score pixels used to anchor each FG stroke


# mode → (ranking score_fn, uncertainty-guided placement?)
_MODE_CONFIG = {
    "bald":            (bald_from_samples,    True),
    "entropy":         (entropy_from_samples, True),
    "bald_centerline": (bald_from_samples,    False),
}


def _save_selection_log(results_dir, round_idx, mode, selected, scores):
    """Write results_dir/selected_round{N}.csv. No-op if results_dir is None."""
    if results_dir is None:
        return
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"selected_round{round_idx}.csv"
    with open(out, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["rank", "patient_id", "score", "mode"])
        for rank, path in enumerate(selected, start=1):
            score = scores.get(str(path))
            score_str = "" if score is None else f"{score:.6f}"
            writer.writerow([rank, Path(path).stem, score_str, mode])
    print(f"  [csv] {out}")


def _write_placements(selected_paths, *, model, device,
                      max_stroke_length, guided_placement, score_fn=bald_from_samples,
                      run_seed=0):
    """Write scribbles for every selected patient.

    Returns `(total_slices, score_vols)`. `score_vols` is a `{str(path): score_vol}`
    dict that is only populated for `guided_placement=True` modes; centerline
    placement leaves it empty.

    `run_seed` is propagated down to the scribble RNG so different training
    seeds produce different stroke realisations within each patient.
    """
    score_vols = {}
    total = 0
    for path in selected_paths:
        if guided_placement:
            score_vol, _ = patient_mc_inference(model, path, device, T=T_MC, score_fn=score_fn)
            score_vols[str(path)] = score_vol
            total += write_guided_scribbles_to_h5(
                path, score_vol,
                top_fraction=TOP_FRACTION,
                max_stroke_length=max_stroke_length,
                run_seed=run_seed,
            )
        else:
            total += write_scribbles_to_h5(path, max_stroke_length=max_stroke_length,
                                           run_seed=run_seed)
    return total, score_vols


def _save_curated_examples(selected_paths, score_vols, scores, *,
                           round_idx, vis_root, signal_name):
    """Emit two qualitative figures per round for a deterministically curated pair.

    Selection rules:
      - If every selected patient has a numeric ranking score (uncertainty
        modes), pick the highest-score case and the median-score case.
      - Otherwise (random / random_bald), pick the first selected case and
        the middle of the selection list.

    Final-Dice is intentionally not used so the curated examples cannot drift
    into cherry-picked best-results illustrations across runs.
    """
    if not selected_paths:
        return

    score_vals = [scores.get(str(p)) for p in selected_paths]
    if all(s is not None for s in score_vals):
        order = sorted(range(len(selected_paths)), key=lambda i: -score_vals[i])
        examples = [(order[0], "top_uncertainty"),
                    (order[len(order) // 2], "median_uncertainty")]
    else:
        examples = [(0, "first_selected"),
                    (len(selected_paths) // 2, "middle_selected")]

    seen = set()
    for idx, prefix in examples:
        if idx in seen:
            continue
        seen.add(idx)
        path = selected_paths[idx]
        save_curated_selection_figure(
            h5_path=path,
            score_vol=score_vols.get(str(path)),
            patient_id=Path(path).stem,
            round_idx=round_idx,
            vis_root=vis_root,
            filename_prefix=prefix,
            signal_name=signal_name,
        )


def _select_by_uncertainty(model, candidates, k, device, vis_root, round_idx,
                           max_stroke_length, score_fn, guided_placement,
                           run_seed=0):
    """Rank candidates by FG-masked uncertainty; place guided or centerline strokes.

    Returns (selected_paths, scores_by_path, n_annotated_slices).
    """
    ranking_name = "BALD" if score_fn is bald_from_samples else "entropy"
    placement_name = "guided" if guided_placement else "centerline"

    ranked = score_candidates(model, candidates, device, T=T_MC, score_fn=score_fn)
    top_k = ranked[:k]

    print(f"\n  Selected {len(top_k)} patients ({ranking_name} ranking, {placement_name} placement):")
    for path, score in top_k:
        print(f"    {Path(path).stem:<30}  {ranking_name}={score:.4f}")

    selected = [path for path, _ in top_k]
    total, score_vols = _write_placements(
        selected, model=model, device=device,
        max_stroke_length=max_stroke_length,
        guided_placement=guided_placement, score_fn=score_fn,
        run_seed=run_seed,
    )
    scores = {str(path): float(score) for path, score in top_k}
    _save_curated_examples(
        selected, score_vols, scores,
        round_idx=round_idx, vis_root=vis_root, signal_name=ranking_name,
    )
    return selected, scores, total


def _select_random(candidates, k, round_idx, vis_root, max_stroke_length,
                   model=None, device=None, guided_placement=False, seed=0):
    """Pick K patients uniformly at random.

    `guided_placement=False` → centerline strokes (mode="random").
    `guided_placement=True`  → BALD-guided strokes (mode="random_bald"); the
    ranking-isolation ablation that holds placement at BALD-guided.

    The RNG is seeded from `(seed, round_idx)` so different training seeds
    pick different patient subsets — otherwise per-seed variance for the
    `random` baseline would come only from training stochasticity. `seed`
    also propagates into the scribble RNG so stroke realisations vary too.

    Returns (selected_paths, scores_by_path, n_annotated_slices).
    """
    rng = random.Random(seed * 1000 + round_idx)
    selected = rng.sample(candidates, min(k, len(candidates)))

    placement_name = "guided" if guided_placement else "centerline"
    print(f"\n  Selected {len(selected)} patients (random ranking, {placement_name} placement):")
    for path in selected:
        print(f"    {Path(path).stem}")

    total, score_vols = _write_placements(
        selected, model=model, device=device,
        max_stroke_length=max_stroke_length,
        guided_placement=guided_placement,
        run_seed=seed,
    )
    scores = {str(p): None for p in selected}
    _save_curated_examples(
        selected, score_vols, scores,
        round_idx=round_idx, vis_root=vis_root,
        signal_name="BALD" if guided_placement else "scribble",
    )
    return selected, scores, total


def _select_edge_distance(candidates, k, round_idx, vis_root, max_stroke_length, seed=0):
    """Random patient ranking + edge-distance-guided placement.

    Pure geometric placement: anchors strokes at the pixel closest to each
    class's GT boundary, using `_edge_distance_score(label)` — no MC dropout,
    no learned signal. Pair with `random_bald` to disentangle the uncertainty
    signal from boundary-proximity effects.

    Returns (selected_paths, scores_by_path, n_annotated_slices).
    """
    rng = random.Random(seed * 1000 + round_idx)
    selected = rng.sample(candidates, min(k, len(candidates)))

    print(f"\n  Selected {len(selected)} patients (random ranking, edge-distance placement):")
    for path in selected:
        print(f"    {Path(path).stem}")

    score_vols = {}
    total = 0
    for path in selected:
        score_vol = edge_distance_score_volume(path)
        score_vols[str(path)] = score_vol
        total += write_guided_scribbles_to_h5(
            path, score_vol,
            top_fraction=TOP_FRACTION,
            max_stroke_length=max_stroke_length,
            run_seed=seed,
        )

    scores = {str(p): None for p in selected}
    _save_curated_examples(
        selected, score_vols, scores,
        round_idx=round_idx, vis_root=vis_root, signal_name="edge_distance",
    )
    return selected, scores, total


def run_active_learning(model, pool_paths, all_train_paths, all_val_paths,
                        cfg, device, vis_root, ckpt_dir, results_dir=None, mode="bald"):
    """Run rounds 1..num_rounds. Returns (model, final_pool_paths)."""
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"selection_mode must be one of {SUPPORTED_MODES}, got {mode!r}")

    round_budgets = cfg["active_learning"]["round_budgets"]
    num_rounds = cfg["active_learning"]["num_rounds"]
    if len(round_budgets) < num_rounds:
        raise ValueError(
            "active_learning.round_budgets must contain at least "
            f"num_rounds entries: got {len(round_budgets)} budget(s) for "
            f"{num_rounds} round(s)."
        )
    max_stroke_length = int((cfg.get("scribble") or {}).get("max_stroke_length", 25))
    seed = int(cfg["training"].get("seed", 0))

    current_pool = list(pool_paths)

    for round_idx in range(1, num_rounds + 1):
        k = round_budgets[round_idx - 1]
        pool_set = {str(p) for p in current_pool}
        candidates = [p for p in all_train_paths if str(p) not in pool_set]

        print(f"\n{'=' * 60}")
        print(f"Round {round_idx}  |  mode={mode}  pool={len(current_pool)}  "
              f"candidates={len(candidates)}  budget={k}")
        print(f"{'=' * 60}")

        if mode == "random":
            selected, scores, total = _select_random(
                candidates, k, round_idx, vis_root, max_stroke_length, seed=seed,
            )
        elif mode == "random_bald":
            selected, scores, total = _select_random(
                candidates, k, round_idx, vis_root, max_stroke_length,
                model=model, device=device, guided_placement=True, seed=seed,
            )
        elif mode == "edge_distance":
            selected, scores, total = _select_edge_distance(
                candidates, k, round_idx, vis_root, max_stroke_length, seed=seed,
            )
        else:
            score_fn, guided = _MODE_CONFIG[mode]
            selected, scores, total = _select_by_uncertainty(
                model, candidates, k, device, vis_root, round_idx,
                max_stroke_length, score_fn=score_fn, guided_placement=guided,
                run_seed=seed,
            )

        print(f"\n  Annotated slices this round: {total}")
        _save_selection_log(results_dir, round_idx, mode, selected, scores)
        current_pool += selected

        ckpt_path = ckpt_dir / f"round{round_idx}_best.pth"
        _, losses, val_dices = train_one_round(
            model=model,
            train_paths=current_pool,
            val_paths=all_val_paths,
            cfg=cfg,
            checkpoint_path=ckpt_path,
            round_idx=round_idx,
        )

        run_visualizations(
            model=model,
            val_paths=all_val_paths,
            pool_paths=current_pool,
            cfg=cfg,
            device=device,
            round_idx=round_idx,
            vis_root=vis_root,
            ckpt_dir=ckpt_dir,
            losses=losses,
            val_dices=val_dices,
        )

    print("\nActive learning complete.")
    print(f"Final pool size: {len(current_pool)} / {len(all_train_paths)} patients")
    return model, current_pool
