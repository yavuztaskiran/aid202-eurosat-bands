"""Shared evaluation: metrics and prediction files, identical for every model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from eurosat_data import CLASSES, RESULTS

PRED_DIR = RESULTS / 'predictions'


def compute_metrics(y_true, y_pred) -> dict:
    """Macro-F1 (main), accuracy, balanced accuracy (mean per-class recall) and per-class F1."""
    per_class = f1_score(y_true, y_pred, labels=range(len(CLASSES)), average=None, zero_division=0)
    out = {
        'macro_f1': f1_score(y_true, y_pred, labels=range(len(CLASSES)), average='macro', zero_division=0),
        'accuracy': accuracy_score(y_true, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
    }
    out.update({f'f1_{c}': v for c, v in zip(CLASSES, per_class)})
    return out


def prediction_path(model: str, scheme: str, bands: str, seed: int, split: str = 'test') -> Path:
    return PRED_DIR / model / f'{scheme}_{bands}_{split}_seed{seed}.csv'


def save_predictions(path: Path, filenames, y_true, proba: np.ndarray) -> None:
    """Per-image predictions with class probabilities (needed for bootstrap and prior correction)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({'filename': filenames, 'y_true': y_true, 'y_pred': proba.argmax(1)})
    for k, c in enumerate(CLASSES):
        df[f'p_{c}'] = proba[:, k].astype(np.float32)
    df.to_csv(path, index=False)


def load_predictions(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def em_target_prior(proba: np.ndarray, train_prior: np.ndarray, n_iter: int = 1000, tol: float = 1e-8) -> np.ndarray:
    """Estimate the test-set class prior from unlabelled predictions with the EM procedure of
    Saerens et al. (2002); needs no test labels."""
    train_prior = np.asarray(train_prior, dtype=float)
    prior = train_prior.copy()
    for _ in range(n_iter):
        p = proba * (prior / train_prior)
        p /= p.sum(1, keepdims=True)
        new = p.mean(0)
        if np.abs(new - prior).max() < tol:
            return new
        prior = new
    return prior


def prior_corrected_predictions(proba: np.ndarray, train_prior: np.ndarray, target_prior: np.ndarray) -> np.ndarray:
    """Re-weight posteriors by target/train class priors (Saerens et al., 2002) and take the argmax."""
    w = np.asarray(target_prior, dtype=float) / np.asarray(train_prior, dtype=float)
    p = proba * w
    return (p / p.sum(1, keepdims=True)).argmax(1)
