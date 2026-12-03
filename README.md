# SmartScribble

A controlled study of **where** training scribbles should be drawn — and whether model
uncertainty helps decide — in weakly supervised cardiac MRI segmentation.

> **Accepted at BVM 2027** — *A Controlled Study of Uncertainty-guided Active Learning for
> Scribble-supervised Cardiac MRI Segmentation.*
> Rutvik Vasoya and Tatyana Ivanovska, Ostbayerische Technische Hochschule Amberg-Weiden.

Scribble supervision replaces dense masks with a few short strokes per structure. Most work
improves the training method and treats the strokes as a fixed input. We instead hold the
network, the loss and the annotation budget constant, and vary only two things: **which**
volume is annotated next and **where** each stroke is drawn.

![Scribble placement strategies on ACDC training slices](paper_figures/fig_placement_acdc.png)

*ACDC training slices: the ground-truth mask, then the strokes each placement rule draws.
Nothing else about the pipeline changes between panels. RV red, MYO teal, LV blue; the white
dots are the background scribble.*

## The idea

Under a fixed scribble budget, one uncertainty signal is usually asked to make two different
decisions: *which* volume to label next (**selection**) and *where* within each structure to
place the stroke (**placement**). We separate them and vary one at a time, so each effect can
be read on its own.

To test whether the learned uncertainty actually contributes, we add a **model-free control**
that places the stroke from shape alone — at the interior pixels nearest the structure
boundary, using the distance transform, with no network and no uncertainty. If
uncertainty-guided placement is no better than this control, the gain is geometric, not
learned.

| Mode | Selection | Placement | Isolates |
|---|---|---|---|
| `random` | random | centerline | lower-bound baseline |
| `bald_centerline` | BALD | centerline | selection |
| `random_bald` | random | BALD-guided | placement (uncertainty) |
| `edge_distance` | random | model-free (shape only) | placement (geometric control) |
| `entropy` | entropy | entropy-guided | total- vs. epistemic uncertainty |
| `bald` | BALD | BALD-guided | full uncertainty pipeline |

## Headline result

**Placement, not selection, drives the gain.** Test-set mean per-volume Dice (± 95 % CI over
three seeds) and mean HD95 (mm), with data augmentation. Best per dataset in bold.

| Mode | ACDC Dice | ACDC HD95 | MS-CMRSeg Dice | MS-CMRSeg HD95 |
|---|:--:|:--:|:--:|:--:|
| Random (centerline) | .834 ± .005 | 9.1 | .796 ± .027 | 11.9 |
| BALD-select | .840 ± .019 | 7.5 | .798 ± .041 | 12.6 |
| Entropy | .865 ± .016 | 6.2 | .806 ± .016 | 10.0 |
| Model-free | .865 ± .012 | 7.6 | **.812 ± .016** | 9.3 |
| BALD-place | **.868 ± .009** | 6.6 | .796 ± .017 | 11.6 |
| BALD | .865 ± .015 | 7.6 | .808 ± .032 | 9.5 |

Moving the stroke off the geometric centerline raises mean Dice by +0.031 on ACDC and +0.016
on MS-CMRSeg without labelling a single extra pixel. Ranking volumes by BALD, by contrast, is
statistically indistinguishable from random selection. The shape-only control matches
uncertainty-guided placement on ACDC and beats it on MS-CMRSeg, so the learned signal is not
the source of the improvement, and epistemic BALD gives no advantage over total entropy. Light
data augmentation outweighs every active-learning choice (+0.028 ACDC, +0.054 MS-CMRSeg).

Across the annotation budget the same picture holds: all modes plateau by about 60 of 160 ACDC
volumes, and uncertainty-based selection never separates from random at any budget. The budget
and augmentation sweeps, the full-supervision reference and the paired significance tests are
in the paper.

## Setup

Two public short-axis cardiac MRI datasets, split by patient:

- **ACDC** — 100 labelled training patients → 160 train / 40 validation volumes (end-diastole
  and end-systole per patient); 50 test patients (100 volumes).
- **MS-CMRSeg** — 45 patients, one late-gadolinium-enhancement volume each → 25 train / 5
  validation / 15 test.

A four-stage 2D U-Net is trained on scribbles alone with partial cross-entropy plus a
foreground soft-Dice term, over the labelled pixels only. Uncertainty is read with
Monte-Carlo dropout (T = 20 passes, BatchNorm in evaluation mode). Each of the six modes is
run over three seeds, with and without light augmentation, on both datasets.

## Installation

```bash
git clone https://github.com/mrrutvikvasoya/scribble-cardiac-segmentation.git
cd scribble-cardiac-segmentation
pip install -r requirements.txt   # Python >= 3.10, PyTorch >= 2.0 (medpy optional, for HD95)
```

Neither dataset is redistributed here. ACDC requires registration on the
[challenge site](https://www.creatis.insa-lyon.fr/Challenge/acdc/), and MS-CMRSeg on
[its challenge page](https://zmiclab.github.io/zxh/0/mscmrseg19/); scribble annotations for
MS-CMRSeg come from [CycleMix](https://github.com/BWGZK/CycleMix) (Zhang & Zhuang, CVPR 2022).
After downloading, build the common 256×256 HDF5 cache:

```bash
python preprocess.py        # ACDC   -> data/h5/{train,val,test}/
python preprocess_mscmr.py  # MSCMR  -> data/h5_mscmr/{train,val,test}/
```

## Running

```bash
python train.py    --config configs/config.yaml --mode bald --seed 0
python evaluate.py --config configs/config.yaml --mode bald --seed 0
```

`--mode` is any of `random`, `bald_centerline`, `random_bald`, `edge_distance`, `entropy`,
`bald`. Use `configs/config_mscmr.yaml` for MS-CMRSeg, the `*_noaug` configs to drop
augmentation, and `--seed 1 2` to fill in the three-seed tables.

The seed-aggregated metrics for every run of the paper live in `paper_stats/`, so every number
above is reproducible. Rebuild the tables, paired tests and figures from them with the scripts
in `scripts/` (`aggregate_seeds.py`, `compare_runs.py`, `pool_runs.py`, `make_results_figs.py`).

> [!WARNING]
> Training rewrites the `scribble` arrays inside the shared `data/h5*` files — do not run two
> training jobs against the same data directory in parallel.

## Contents

```text
scribble-cardiac-segmentation/
  core/            active-learning loop, image selector, trainer
  models/          DropoutUNet
  utils/           scribble generation, losses, uncertainty, dataset, metrics, augmentation
  scripts/         seed aggregation, paired stats, figures
  configs/         run defaults (ACDC, MS-CMRSeg, no-aug, full-budget, full-sup)
  paper_stats/     seed-aggregated metrics — the numbers behind the tables
  paper_figures/   result and method figures
  preprocess.py preprocess_mscmr.py   raw NIfTI -> HDF5
  train.py evaluate.py                entry points
```

Model checkpoints are not included — they are large and change nothing about reproducibility,
since the per-seed metrics and training histories in `paper_stats/` regenerate every result.

## Citation

```bibtex
@inproceedings{vasoya2027scribble,
  title     = {A Controlled Study of Uncertainty-guided Active Learning for
               Scribble-supervised Cardiac MRI Segmentation},
  author    = {Vasoya, Rutvik and Ivanovska, Tatyana},
  booktitle = {Bildverarbeitung f{\"u}r die Medizin (BVM)},
  year      = {2027}
}
```

Please also cite ACDC (Bernard et al., *IEEE TMI*, 2018) and MS-CMRSeg (Zhuang, *IEEE TPAMI*
2019 & *MICCAI* 2016).

## License

MIT — see [LICENSE](LICENSE). The ACDC and MS-CMRSeg datasets keep their own licenses and are
not redistributed here.
