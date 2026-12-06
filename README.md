# Do Extra Sentinel-2 Bands Help in Unseen Regions?

AID202 Foundations of Machine Learning (Hacettepe University, Fall 2026), Project 14: ML for Earth Observation.
Team: Semanur Teke, Yavuz Bahadır Taşkıran, Tuana Ceren Soylu.

**Question.** On EuroSAT MS, does adding Sentinel-2 bands to RGB improve land-cover classification, which band
groups drive the gain, and is the gain larger when the test region is geographically separate from the training
region?

- **Band conditions:** RGB, +NIR, +NIR+SWIR, All 13 bands (selected by band name).
- **Splits:** random split (`EuroSAT`, Neumann et al. 2019) and longitude split (`EuroSATSpatial`:
  train < 10.5°E, val 10.5–17.4°E, test > 17.4°E), both from TorchGeo.
- **Models:** Random Forest on per-band mean/std features, ResNet-18 trained from scratch; 5 seeds each.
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
| `src/make_report_tables.py`, `src/make_report_figures.py` | LaTeX tables and figures of the report, generated from the CSVs | `report/interim/tables/`, `report/interim/figures/` |

ResNet runs that already have a result file are skipped, so an interrupted run can simply be restarted.
Per-image test predictions of every run are kept in `results/predictions/`, so steps 05 and 06 can be re-run
without retraining.

## Repository layout

```
src/          shared code: data utilities, ResNet training, evaluation, bootstrap, report tables/figures
notebooks/    analysis notebooks, numbered in run order
results/      metrics, per-image predictions, bootstrap outputs, figures
report/       LaTeX source of the reports (interim/ = progress report, ICML 2023 template)
data/         not tracked; created by notebooks/01_data.ipynb
```

## Data

EuroSAT MS (Helber et al., 2019): 27,000 Sentinel-2 L1C patches, 64 × 64 px, 13 bands, 10 classes,
34 European countries. Split lists from TorchGeo (`EuroSAT`, `EuroSATSpatial`).
