<h1 align="center">SmartScribble</h1>

<p align="center">
  <b>Placement, Not Selection</b><br>
  A controlled study of uncertainty-guided active learning for<br>
  scribble-supervised cardiac MRI segmentation.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/datasets-ACDC%20%7C%20MS--CMRSeg-success.svg" alt="Datasets">
  <img src="https://img.shields.io/badge/paper-under%20review%20%40%20BVM%202026-orange.svg" alt="Paper status">
  <img src="https://img.shields.io/badge/license-TBD-lightgrey.svg" alt="License">
</p>

> [!NOTE]
> **Paper coming soon.** This code accompanies a manuscript currently under review at *Bildverarbeitung für die Medizin* (BVM 2026). The citation and link will be added here once it is public.

---

## TL;DR

When you can only afford a handful of scribbles to train a cardiac segmentation network, the common recipe is *active learning*: use model uncertainty (MC-dropout / BALD) to pick **which** image to annotate and **where** to draw the stroke. We separate those two decisions and test them head-to-head on ACDC and MS-CMRSeg over three seeds.

**The finding:** it is **where you draw the stroke, not which image you pick**, that matters — and the uncertainty machinery is not what delivers the gain.

- 🟢 **Placement helps.** Moving the stroke off the geometric centerline raises Dice on both datasets.
- ⚪ **Selection does not.** Ranking volumes by BALD is no better than random selection.
- 🟡 **A model-free control is enough.** A trivial boundary heuristic (shape only, no network) *matches or beats* MC-dropout uncertainty placement.
- ⚪ **Epistemic ≈ total.** BALD gives no edge over plain predictive entropy.
- 🔵 **Augmentation dominates.** Data augmentation outweighs every acquisition choice.

<p align="center">
  <img src="paper_figures/fig_effects.png" width="760" alt="Isolated effect of each design choice on mean Dice, for ACDC and MS-CMRSeg, with Wilcoxon significance. Placement and augmentation give large, significant gains; selection and the uncertainty signal stay near zero.">
</p>

<p align="center"><sub>Isolated effect (Δ mean Dice, seed-averaged) of each design choice. Green = helps, red = no effect. <code>***</code> p&lt;0.001, <code>**</code> p&lt;0.01, <code>*</code> p&lt;0.05.</sub></p>

---

## What this repo does

Train a U-Net for cardiac segmentation (RV, MYO, LV) from **sparse scribbles** instead of dense masks, inside an **active-learning loop** that chooses which volumes to label and simulates the scribble on each. The study crosses a **selection rule** with a **placement rule** to isolate the effect of each:

| Mode | Selection | Placement | What it isolates |
|---|---|---|---|
| `random` | uniform random | centerline | lower-bound baseline |
| `bald_centerline` | BALD | centerline | selection alone |
| `random_bald` | uniform random | BALD-guided | placement alone (uncertainty) |
| `edge_distance` | uniform random | model-free (boundary, shape only) | placement alone (geometric control) |
| `entropy` | predictive entropy | entropy-guided | total-uncertainty acquisition |
| `bald` | BALD | BALD-guided | full uncertainty pipeline |

---

## Results

Test-set mean per-volume Dice (± 95 % CI over 3 seeds) and mean HD95 (mm, over RV/MYO/LV). **Best per dataset in bold.** Full numbers and all controlled comparisons are in [`paper_stats/`](paper_stats/).

| Mode | Selection | Placement | ACDC Dice | ACDC HD95 | MS-CMRSeg Dice | MS-CMRSeg HD95 |
|---|---|---|:--:|:--:|:--:|:--:|
| Random      | random  | centerline  | .834 ± .005 | 9.1 | .796 ± .027 | 11.9 |
| BALD-select | BALD    | centerline  | .840 ± .019 | 7.5 | .798 ± .041 | 12.6 |
| Entropy     | entropy | entropy     | .865 ± .016 | 6.2 | .806 ± .016 | 10.0 |
| Model-free  | random  | model-free  | .865 ± .012 | 7.6 | **.812 ± .016** | 9.3 |
| BALD-place  | random  | BALD        | **.868 ± .009** | 6.6 | .796 ± .017 | 11.6 |
| BALD        | BALD    | BALD        | .865 ± .015 | 7.6 | .808 ± .032 | 9.5 |

---

## Method at a glance

- **Network** — 4-stage U-Net ([`models/dropout_unet.py`](models/dropout_unet.py)) with `Dropout2d` (p = 0.5) after every decoder block, reused for uncertainty.
- **Loss** — partial cross-entropy + masked foreground Dice, both over labelled pixels only ([`utils/losses.py`](utils/losses.py)).
- **Scribbles** — simulated from ground truth so placement is controlled and reproducible ([`utils/scribble_generator.py`](utils/scribble_generator.py)): one ≤ 25-px stroke per structure (centerline / uncertainty-guided / model-free) plus ~400 scattered background pixels.
- **Uncertainty** — MC-dropout, T = 20 passes, BatchNorm frozen ([`utils/uncertainty.py`](utils/uncertainty.py)). BALD = H(p̄) − mean H(pₜ), clipped at 0; entropy = H(p̄).
- **Active learning** — round 0 trains from scratch on a random pool with centerline scribbles; later rounds add volumes under the current mode and fine-tune from the previous best ([`core/active_learning_loop.py`](core/active_learning_loop.py)).

---

## Installation

```bash
git clone <your-repo-url> SmartScribble
cd SmartScribble
pip install -r requirements.txt
```

Python ≥ 3.10 and PyTorch ≥ 2.0 (CPU or CUDA). `medpy` is optional (enables HD95; the code falls back to Dice-only without it).

---

## Data

> [!IMPORTANT]
> **Datasets are not included in this repository.** ACDC and MS-CMRSeg both require registration and **forbid redistribution**, so `data/` is git-ignored. Download them from the official sources below and run the preprocessing scripts.

| Dataset | Source | Required citation(s) |
|---|---|---|
| **ACDC** | [Automated Cardiac Diagnosis Challenge](https://www.creatis.insa-lyon.fr/Challenge/acdc/) | Bernard et al., *IEEE TMI*, 2018 |
| **MS-CMRSeg** | [MS-CMRSeg 2019 challenge](https://zmiclab.github.io/zxh/0/mscmrseg19/) | Zhuang, *IEEE TPAMI* 2019 & *MICCAI* 2016 |

The scribble annotations for MS-CMRSeg originate from **CycleMix** (Zhang & Zhuang, *CVPR* 2022). After downloading, preprocess into the common 256×256 HDF5 format:

```bash
python preprocess.py        # ACDC  -> data/h5/{train,val,test}/
python preprocess_mscmr.py  # MSCMR -> data/h5_mscmr/{train,val,test}/
```

Each `.h5` holds `image` / `label` / `scribble` as `(Z, 256, 256)` plus a `voxel_spacing` attribute.

---

## Quickstart

Train and evaluate one mode / seed (outputs are tagged by dataset, mode, augmentation and seed):

```bash
python train.py    --config configs/config.yaml --mode bald --seed 0
python evaluate.py --config configs/config.yaml --mode bald --seed 0
```

Swap `--mode` for any of `random`, `entropy`, `bald_centerline`, `random_bald`, `edge_distance`, and use `configs/config_mscmr.yaml` for MS-CMRSeg. Repeat with `--seed 1 2` for three-seed tables.

> [!WARNING]
> Training rewrites the `scribble` arrays inside the shared `data/h5*` files, so **do not run two training jobs against the same data directory in parallel.** Sequential runs are safe.

---

## Reproduce the paper

Run every mode with three seeds (`--seed 0 1 2`), with and without augmentation, on both configs (`config.yaml` and `config_mscmr.yaml`), then evaluate each run. Aggregate the per-case CSVs and rebuild the figures with the scripts in [`scripts/`](scripts/):

```bash
# aggregate three seeds of one mode into paper_stats/
python scripts/aggregate_seeds.py \
    results_bald_aug_seed0/test_per_patient_round4_best.csv \
    results_bald_aug_seed1/test_per_patient_round4_best.csv \
    results_bald_aug_seed2/test_per_patient_round4_best.csv \
    --output paper_stats/agg_bald_aug.tsv

# rebuild the result figures from paper_stats/
python scripts/make_results_figs.py
```

Paired Wilcoxon comparisons between modes come from `compare_runs.py` (one seed) and `pool_runs.py` (multi-seed).

---

## Repository layout

```text
SmartScribble/
├── configs/            # YAML configs (ACDC, MS-CMRSeg, full-budget, full-sup)
├── core/               # active-learning loop, image selector, one-round trainer
├── models/             # DropoutUNet
├── utils/              # scribbles, losses, uncertainty, dataset, metrics, viz
├── scripts/            # seed aggregation, paired stats, figure generation
├── paper_stats/        # seed-aggregated results (TSV) — the numbers behind the tables
├── paper_figures/      # result figures
├── preprocess.py       # ACDC  NIfTI -> h5
├── preprocess_mscmr.py # MS-CMRSeg -> h5
├── train.py            # training entry point
└── evaluate.py         # evaluation entry point
```

---

## Citation

The paper is under review; a BibTeX entry will be added here on acceptance.

```bibtex
@inproceedings{smartscribble2026,
  title     = {Placement, Not Selection: A Controlled Study of Uncertainty-Guided
               Active Learning for Scribble-Supervised Cardiac MRI Segmentation},
  booktitle = {Bildverarbeitung f\"ur die Medizin (BVM)},
  year      = {2026},
  note      = {Under review}
}
```

If you use the datasets, please also cite ACDC (Bernard et al., 2018) and MS-CMRSeg (Zhuang 2019 & 2016) as listed under [Data](#data).

---

## License

Not yet licensed — code is shared for review and reproducibility. A license will be added before public release.
