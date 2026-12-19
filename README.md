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

Final-report experiments (run after the steps above):

| Step | What it does | Outputs |
|---|---|---|
| `src/run_resnet_long.py` | ResNet-18, 80 epochs, LR grid {1e-3, 3e-3, 1e-2, 2e-2, 5e-2} on validation, then 5 seeds | `resnet/*ep80*`, `resnet18_ep80_metrics.csv`, `predictions/resnet18_ep80*/` |
| `src/bootstrap_cell_sensitivity.py` | Block bootstrap with 0.05°, 0.1°, 0.2° and 0.5° cells | `bootstrap_cell_sensitivity_<model>.csv` |
| `src/finetune_ssl4eo.py` | Fine-tunes SSL4EO-S12 MoCo ResNet-18 weights (all-band weights for every band set via a channel subset of the first convolution; RGB weights for RGB); grid over input size {64, 112} and LR, then 5 seeds | `resnet/*ssl4eo*`, `ssl4eo_metrics.csv`, `predictions/ssl4eo_*/` |
| `src/run_resnet_size112.py` | Resolution control: ResNet-18 from scratch at 112 px (RGB, All 13) | `resnet18_ep80_s112_metrics.csv`, `predictions/resnet18_ep80_s112/` |
| `src/bootstrap_pretrained.py` | Paired block bootstrap across models (pretrained vs scratch, 64 vs 112 px) | `bootstrap_pretrained.csv` |
| `src/confusion_analysis.py` | Confusion matrices and class-pair errors, RGB vs All 13, for all three model types | `confusion_*.csv`, `report/final/figures/confusion_change_spatial.*` |
| `src/make_block_split.py` | Builds the class-balanced geographic block split (`--seed 0` default; seeds 1 and 2 give the repeat splits `block_s1`, `block_s2`) | `split_block*.csv`, `split_block*_balance.csv` |
| `src/run_block_experiments.py` | RF, ResNet-18 (80 epochs, LR grid) and SSL4EO fine-tuning on the block split | `block_metrics.csv`, `predictions/*/block_*` |
| `src/bootstrap_block.py` | Block bootstrap over all three splits jointly (gain on block split minus gain on random split) | `bootstrap_block_<model>.csv` |
| `src/run_robustness_checks.py` | Robustness checks: SSL4EO RGB at LR 3e-5, ResNet-18 at LR 5e-2 (seed 0), RF and ResNet-18 on the repeat block splits | `robustness_*.csv`, `block_repeats_metrics.csv`, `bootstrap_block_repeats_<model>.csv` |
| `src/make_final_report.py` | LaTeX tables and figures of the final report, generated from the CSVs | `report/final/tables/`, `report/final/figures/` |

`eurosat_data.load_metadata()` adds a `split_<name>` column for every `results/split_block*.csv`,
so every script can use `scheme='block'` (or `'block_s1'`, `'block_s2'`). The SSL4EO weights are downloaded by TorchGeo on first use.

ResNet runs that already have a result file are skipped, so an interrupted run can simply be restarted.
LR 5e-2 was added to the grid after the robustness check; the runs it replaced are kept as
`resnet18_ep80_prevlr` and `resnet18_ep80_s112_prevlr`.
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
