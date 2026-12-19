# Do Extra Sentinel-2 Bands Help in Unseen Regions?

AID202 Foundations of Machine Learning (Hacettepe University, Fall 2026), Project 14: ML for Earth Observation.
Team: Semanur Teke, Yavuz Bahadır Taşkıran, Tuana Ceren Soylu.

**Question.** On EuroSAT MS, does adding Sentinel-2 bands to RGB improve land-cover classification, which band
groups drive the gain, and is the gain larger when the test region is geographically separate from the training
region?

- **Band conditions:** RGB, +NIR, +NIR+SWIR, All 13 bands (selected by band name).
- **Splits:** random split (`EuroSAT`, Neumann et al. 2019) and longitude split (`EuroSATSpatial`:
  train < 10.5°E, val 10.5–17.4°E, test > 17.4°E), both from TorchGeo, plus our class-balanced geographic
  block split (whole 1° × 1° cells assigned to train/val/test, 60/20/20, class shares within 1 pp of overall).
- **Models:** Random Forest on per-band mean/std features, ResNet-18 trained from scratch, and ResNet-18
  fine-tuned from SSL4EO-S12 MoCo weights (RGB and all-band); 5 seeds each.
- **Main metric:** test Macro-F1, with 95% CIs from a paired geographic block bootstrap (0.1° cells).

The final report is [`report/final/final_report.pdf`](report/final/final_report.pdf) (LaTeX source in `report/final/`).

## Key results

Test Macro-F1 (%, mean over 5 seeds):

| Model | Split | RGB | +NIR | +NIR+SWIR | All 13 |
|---|---|---|---|---|---|
| Random Forest | random | 75.3 | 82.5 | 86.0 | 89.0 |
| Random Forest | spatial | 55.3 | 64.9 | 68.2 | 70.7 |
| Random Forest | block | 66.7 | 77.1 | 79.5 | 83.3 |
| ResNet-18 (scratch) | random | 96.7 | 97.4 | 97.9 | 97.9 |
| ResNet-18 (scratch) | spatial | 84.5 | 87.7 | 88.6 | 87.9 |
| ResNet-18 (scratch) | block | 91.5 | 94.2 | 93.6 | 94.5 |
| SSL4EO-S12 fine-tuned | random | 98.7 | | | 99.1 |
| SSL4EO-S12 fine-tuned | spatial | 93.3 | | | 94.0 |

SSL4EO-S12 rows: RGB with the RGB-pretrained weights, All 13 with the all-band weights.

- Extra bands improve both models trained from scratch on every split.
- For the ResNet-18 from scratch, all 13 bands add 1.2 pp on the random split but 3.5 pp on the spatial and
  3.0 pp on the block split; the excess over the random split is significant on both geographic splits and on
  two re-drawn block splits. NIR provides most of the gain.
- For the Random Forest, whether the gain grows in unseen regions depends on which regions are held out.
- With SSL4EO-S12 pretraining, all 13 bands add only 0.7 pp over RGB on the spatial split (not significant).

## Setup

Tested on Windows 11, Python 3.13, NVIDIA RTX 4070 (CUDA 13.0 wheels of PyTorch).

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

`requirements.txt` pulls the CUDA 13.0 build of PyTorch. For another CUDA version or CPU only, install `torch` and
`torchvision` from pytorch.org first. The Random Forest notebooks run on CPU; ResNet training needs a GPU.

## Reproducing the results

Run everything from the project root, in this order. Each step writes its outputs to `results/`.

| Step | What it does | Outputs |
|---|---|---|
| `notebooks/00_env_check.ipynb` | Checks the GPU and package versions | — |
| `notebooks/01_data.ipynb` | Downloads EuroSAT MS and both split lists to `data/eurosat`, builds image metadata (coordinates, class, split), class distributions | `eurosat_metadata.csv`, `class_*.csv` |
| `src/build_cache.py` | Caches all 27,000 13-band images as one `uint16` array (`data/eurosat_13band_uint16.npy`) | — |
| `notebooks/02_proximity.ipynb` | Distance from each test image to its nearest training image | `proximity_*.csv` |
| `notebooks/03_random_forest.ipynb` | RF baseline: validation grid, 5 seeds, test metrics, per-class gains | `rf_*.csv`, `predictions/rf/` |
| `src/run_resnet_experiments.py` | ResNet-18: LR grid on validation (seed 0), then 5 seeds per split × band condition | `resnet/`, `predictions/resnet18*/` |
| `notebooks/04_resnet.ipynb` | Summarises the ResNet runs | `resnet18_*.csv` |
| `notebooks/05_bootstrap.ipynb` | Paired geographic block bootstrap for the band gains | `bootstrap_*.csv` |
| `src/run_resnet_control.py` | Exploratory control: 80 epochs, LR {3e-3, 1e-2}, seed 0, RGB and All 13 | `resnet/control_seed0.csv` |
| `notebooks/06_prior_shift.ipynb` | Class-prior shift diagnostics (Saerens correction, class-balanced test subsets) | `prior_shift_*.csv`, `class_balanced_test.csv` |
| `src/make_report_tables.py`, `src/make_report_figures.py` | LaTeX tables and figures of the interim report, generated from the CSVs | `report/interim/tables/`, `report/interim/figures/` |

Final-report experiments, run after the steps above in this order (commands from the project root,
prefixed with `.venv\Scripts\python`):

| # | Command | What it does | Outputs |
|---|---|---|---|
| 1 | `src/run_resnet_long.py` | ResNet-18 from scratch, 80 epochs: LR grid {1e-3, 3e-3, 1e-2, 2e-2, 5e-2} on validation (seed 0), then 5 seeds, random and spatial splits | `resnet/*ep80*`, `resnet18_ep80_metrics.csv`, `predictions/resnet18_ep80*/` |
| 2 | `src/finetune_ssl4eo.py` | Fine-tunes SSL4EO-S12 MoCo ResNet-18 weights (all-band weights for every band set via a channel subset of the first convolution; RGB weights for RGB); grid over input size {64, 112} and LR, then 5 seeds | `resnet/*ssl4eo*`, `ssl4eo_metrics.csv`, `predictions/ssl4eo_*/` |
| 3 | `src/run_resnet_size112.py` | Resolution control: ResNet-18 from scratch at 112 px (RGB, All 13), LRs from step 1 | `resnet18_ep80_s112_metrics.csv`, `predictions/resnet18_ep80_s112/` |
| 4 | `src/make_block_split.py --seed 0`, then `--seed 1` and `--seed 2` | Builds the class-balanced geographic block split (`block`) and the two repeat splits (`block_s1`, `block_s2`). The split files are committed, so this step only re-creates them | `split_block*.csv`, `split_block*_balance.csv` |
| 5 | `src/run_block_experiments.py --stages rf resnet ssl4eo` | RF, ResNet-18 (80 epochs, LR grid) and SSL4EO fine-tuning on the block split | `block_metrics.csv`, `predictions/*/block_*` |
| 6 | `src/run_robustness_checks.py --stages ssl lr blocks` | SSL4EO RGB at LR 3e-5, ResNet-18 at LR 5e-2 (seed 0), RF and ResNet-18 on the repeat block splits with their joint bootstrap | `robustness_*.csv`, `block_repeats_metrics.csv`, `bootstrap_block_repeats_<model>.csv` |
| 7 | `src/bootstrap_block.py --models rf resnet18_ep80 ssl4eo` | Block bootstrap over the random, spatial and block test sets jointly (Table 3) | `bootstrap_block_<model>.csv` |
| 8 | `src/bootstrap_pretrained.py` | Paired block bootstrap across models: pretrained vs scratch, 64 vs 112 px (Table 6) | `bootstrap_pretrained.csv` |
| 9 | `src/bootstrap_cell_sensitivity.py --models rf resnet18_ep80 ssl4eo_all_moco` | Block bootstrap with 0.05°, 0.1°, 0.2° and 0.5° cells (Table 8; the 0.1° results also feed Tables 6 and 7) | `bootstrap_cell_sensitivity_<model>.csv` |
| 10 | `src/confusion_analysis.py` | Confusion matrices and class-pair errors, RGB vs All 13, for all three model types (Figure 3) | `confusion_*.csv`, `report/final/figures/confusion_change_spatial.*` |
| 11 | `src/make_final_report.py` | All other tables and figures of the final report, generated from the CSVs | `report/final/tables/`, `report/final/figures/` |

`eurosat_data.load_metadata()` adds a `split_<name>` column for every `results/split_block*.csv`,
so every script can use `scheme='block'` (or `'block_s1'`, `'block_s2'`). The SSL4EO weights are downloaded by TorchGeo on first use.

ResNet runs that already have a result file are skipped, so an interrupted run can simply be restarted.
LR 5e-2 was added to the grid after the robustness check; the runs it replaced are kept as
`resnet18_ep80_prevlr` and `resnet18_ep80_s112_prevlr`.
Earlier runs kept because the reports use them: `resnet18` (40-epoch runs: all ResNet results of the interim
report, and the training-length check in Section 4.6 of the final report), `resnet18_ctrl_ep80_*` (80-epoch
control runs of the interim report, summarised in `resnet/control_seed0.csv`), and the two `_prevlr` folders
(learning-rate check in Section 4.6 of the final report).
Per-image test predictions of every run are kept in `results/predictions/`, so steps 05 and 06 can be re-run
without retraining.

## Repository layout

```
src/          shared code: data utilities, ResNet training, evaluation, bootstrap, report tables/figures
notebooks/    analysis notebooks, numbered in run order
results/      metrics, per-image predictions, bootstrap outputs, figures
report/       LaTeX source of the reports (interim/ = progress report, ICML 2023 template; final/ = final report)
logs/         not tracked; console output of long runs
data/         not tracked; created by notebooks/01_data.ipynb
```

## Data

EuroSAT MS (Helber et al., 2019): 27,000 Sentinel-2 L1C patches, 64 × 64 px, 13 bands, 10 classes,
34 European countries. Split lists from TorchGeo (`EuroSAT`, `EuroSATSpatial`).
