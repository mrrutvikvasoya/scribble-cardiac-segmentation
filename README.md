<h1 align="center">SmartScribble</h1>

<p align="center">
  <b>Placement, Not Selection</b><br>
  A controlled study of uncertainty-guided active learning for scribble-supervised cardiac MRI segmentation.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/datasets-ACDC%20%7C%20MS--CMRSeg-success.svg" alt="Datasets">
  <img src="https://img.shields.io/badge/paper-under%20review%20%40%20BVM%202026-orange.svg" alt="Paper status">
</p>

> [!NOTE]
> Paper under review at *Bildverarbeitung für die Medizin* (BVM 2026). The citation and link will be added on acceptance.

---

## Overview

Scribble supervision replaces dense per-pixel masks with a few short strokes, making cardiac MRI segmentation cheap to annotate. Under a fixed scribble budget, active learning is used to decide **which volume to annotate** (selection) and **where to place the stroke** (placement), both driven by model uncertainty (MC-dropout / BALD). This repository contains the code and experiments for a controlled study that separates those two decisions and tests whether the uncertainty signal actually contributes.

We compare six acquisition modes on ACDC and MS-CMRSeg across three seeds, isolating each factor with a single paired comparison. Main findings:

- **Placement drives the gain; selection does not.** Moving the stroke off the geometric centerline improves mean Dice by up to +0.031 (ACDC) and +0.016 (MS-CMRSeg), whereas ranking volumes by BALD is statistically indistinguishable from random selection.
- **A model-free control matches uncertainty.** A shape-only heuristic that places the stroke near the structure boundary performs on par with — or better than — MC-dropout placement, suggesting the learned signal is not the source of the improvement.
- **Epistemic ≈ total uncertainty.** BALD offers no advantage over predictive entropy on either dataset.
- **Augmentation outweighs acquisition.** Light data augmentation improves Dice more than any selection or placement choice (+0.028 ACDC, +0.054 MS-CMRSeg).

<p align="center">
  <img src="paper_figures/fig_effects.png" width="760" alt="Isolated effect of each design choice on mean Dice for ACDC and MS-CMRSeg, with Wilcoxon significance. Placement and augmentation give large significant gains; selection and the uncertainty signal stay near zero.">
</p>

<p align="center"><sub>Isolated effect (Δ mean Dice, seed-averaged) of each design choice. Green = helps, red = no effect.</sub></p>

---

## Scribbles on cardiac MRI

Scribbles are **simulated from the ground truth** so placement is controlled across modes and seeds: one short stroke (≤ 25 px) per structure, plus a scatter of background pixels. The example below shows the same ACDC slices annotated by each placement rule.

<p align="center">
  <img src="paper_figures/fig_placement_acdc.png" width="820" alt="Three ACDC slices in four columns. (a) MRI with the ground-truth right ventricle, myocardium and left-ventricle cavity overlaid. (b) centerline scribbles running down the middle of each structure. (c) model-free scribbles placed near the structure boundary from shape alone. (d) uncertainty-guided scribbles on the most uncertain pixels. Scribbles are short colored strokes, with scattered white background pixels.">
</p>

<p align="center"><sub>(a) MRI + ground truth · (b) centerline · (c) model-free (labelled "Boundary") · (d) uncertainty-guided (labelled "BALD-guided"). RV red, MYO teal, LV blue; white dots are the background scribble.</sub></p>

---

## The six modes

Each mode crosses a **selection rule** (which volume to label) with a **placement rule** (where to draw the stroke), so a single comparison isolates one factor.

| Mode | Selection | Placement | Isolates |
|---|---|---|---|
| `random` | random | centerline | lower-bound baseline |
| `bald_centerline` | BALD | centerline | selection |
| `random_bald` | random | BALD-guided | placement (uncertainty) |
| `edge_distance` | random | model-free (shape only) | placement (geometric control) |
| `entropy` | entropy | entropy-guided | total-uncertainty acquisition |
| `bald` | BALD | BALD-guided | full uncertainty pipeline |

---

## Results

Test-set mean per-volume Dice (± 95 % CI over 3 seeds) and mean HD95 (mm). **Best per dataset in bold.** Full numbers and all paired comparisons are in [`paper_stats/`](paper_stats/).

| Mode | ACDC Dice | ACDC HD95 | MS-CMRSeg Dice | MS-CMRSeg HD95 |
|---|:--:|:--:|:--:|:--:|
| Random (centerline) | .834 ± .005 | 9.1 | .796 ± .027 | 11.9 |
| BALD-select | .840 ± .019 | 7.5 | .798 ± .041 | 12.6 |
| Entropy | .865 ± .016 | 6.2 | .806 ± .016 | 10.0 |
| Model-free | .865 ± .012 | 7.6 | **.812 ± .016** | 9.3 |
| BALD-place | **.868 ± .009** | 6.6 | .796 ± .017 | 11.6 |
| BALD | .865 ± .015 | 7.6 | .808 ± .032 | 9.5 |

---

## Method

- **Network** — 4-stage U-Net with `Dropout2d` (p = 0.5) after every decoder block, reused for uncertainty ([`models/dropout_unet.py`](models/dropout_unet.py)).
- **Loss** — partial cross-entropy + masked foreground Dice, over labelled pixels only ([`utils/losses.py`](utils/losses.py)).
- **Uncertainty** — MC-dropout, T = 20 passes, BatchNorm frozen. BALD = H(p̄) − mean H(pₜ); entropy = H(p̄) ([`utils/uncertainty.py`](utils/uncertainty.py)).
- **Active learning** — round 0 trains from scratch on a random pool; later rounds add volumes under the current mode and fine-tune from the previous best ([`core/active_learning_loop.py`](core/active_learning_loop.py)).

---

## Setup & usage

```bash
pip install -r requirements.txt   # Python ≥ 3.10, PyTorch ≥ 2.0 (medpy optional, for HD95)
```

Train and evaluate one mode / seed:

```bash
python train.py    --config configs/config.yaml --mode bald --seed 0
python evaluate.py --config configs/config.yaml --mode bald --seed 0
```

Swap `--mode` for any of `random`, `bald_centerline`, `random_bald`, `edge_distance`, `entropy`, `bald`; use `configs/config_mscmr.yaml` for MS-CMRSeg; repeat with `--seed 1 2` for three-seed tables. Aggregate seeds and rebuild figures with the scripts in [`scripts/`](scripts/) (`aggregate_seeds.py`, `compare_runs.py`, `pool_runs.py`, `make_results_figs.py`).

> [!WARNING]
> Training rewrites the `scribble` arrays inside the shared `data/h5*` files — do not run two training jobs against the same data directory in parallel.

---

## Data

> [!IMPORTANT]
> Datasets are **not included** — ACDC and MS-CMRSeg require registration and forbid redistribution, so `data/` is git-ignored.

| Dataset | Source | Cite |
|---|---|---|
| **ACDC** | [Challenge page](https://www.creatis.insa-lyon.fr/Challenge/acdc/) | Bernard et al., *IEEE TMI*, 2018 |
| **MS-CMRSeg** | [Challenge page](https://zmiclab.github.io/zxh/0/mscmrseg19/) | Zhuang, *IEEE TPAMI* 2019 & *MICCAI* 2016 |

Scribble annotations for MS-CMRSeg come from **CycleMix** (Zhang & Zhuang, *CVPR* 2022). After downloading, preprocess to the common 256×256 HDF5 format:

```bash
python preprocess.py        # ACDC  -> data/h5/{train,val,test}/
python preprocess_mscmr.py  # MSCMR -> data/h5_mscmr/{train,val,test}/
```

---

## Repository layout

```text
├── configs/        # YAML configs (ACDC, MS-CMRSeg, full-budget, full-sup)
├── core/           # active-learning loop, image selector, trainer
├── models/         # DropoutUNet
├── utils/          # scribbles, losses, uncertainty, dataset, metrics
├── scripts/        # seed aggregation, paired stats, figures
├── paper_stats/    # seed-aggregated results (the numbers behind the tables)
├── paper_figures/  # result figures
├── preprocess.py · preprocess_mscmr.py   # raw -> h5
├── train.py · evaluate.py                # entry points
```

---

## Citation

Under review; a BibTeX entry will be added on acceptance. Please also cite ACDC (Bernard et al., 2018) and MS-CMRSeg (Zhuang 2019 & 2016).

---

## License

Not yet licensed — code is shared for review and reproducibility. A license will be added before public release.
