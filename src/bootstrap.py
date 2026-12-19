"""Geographic block bootstrap for paired band-gain comparisons.

Design (from the proposal):
* Blocks are 0.1 x 0.1 degree grid cells (by image centre).
* One shared resampling per replicate: blocks are drawn with replacement from the UNION of the
  test blocks of both splits, so the random- and spatial-split estimates are resampled jointly
  (their test sets share images in the east).
* Within a split, every band condition is evaluated on the same resampled images (paired), and
  each metric is the mean over seeds, matching the point estimates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import eurosat_data as ed
import evaluation as ev

K = len(ed.CLASSES)


def block_labels(meta: pd.DataFrame, cell_deg: float = 0.1) -> pd.Series:
    """Grid-cell id per image, e.g. '123_-45' (lon index, lat index)."""
    ix = np.floor(meta['lon'] / cell_deg).astype(int)
    iy = np.floor(meta['lat'] / cell_deg).astype(int)
    return ix.astype(str) + '_' + iy.astype(str)


def weighted_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray) -> float:
    """Macro-F1 with integer sample weights (= bootstrap multiplicities); classes absent from both
    truth and prediction are skipped rather than counted as F1 = 0."""
    cm = np.bincount(y_true * K + y_pred, weights=w, minlength=K * K).reshape(K, K)
    tp = np.diag(cm)
    support, predicted = cm.sum(1), cm.sum(0)
    denom = support + predicted
    present = denom > 0
    f1 = np.where(present, 2 * tp / np.where(present, denom, 1), 0.0)
    return float(f1[present].mean())


def load_test_predictions(model: str, schemes, band_names, seeds, meta: pd.DataFrame) -> dict:
    """{(scheme, bands): (y_true, [y_pred per seed], meta row index)} on the test set, aligned by filename."""
    pos = pd.Series(np.arange(len(meta)), index=meta['filename'])
    out = {}
    for scheme in schemes:
        for bands in band_names:
            preds, ref = [], None
            for s in seeds:
                p = ev.load_predictions(ev.prediction_path(model, scheme, bands, s, 'test'))
                if ref is None:
                    ref = p['filename'].to_numpy()
                assert (p['filename'].to_numpy() == ref).all()
                preds.append(p['y_pred'].to_numpy())
            out[(scheme, bands)] = (p['y_true'].to_numpy(), preds, pos[ref].to_numpy())
    return out


def block_bootstrap(preds: dict, meta: pd.DataFrame, n_boot: int = 2000, seed: int = 0,
                    cell_deg: float = 0.1) -> tuple[pd.DataFrame, pd.Series]:
    """Returns (replicates, point): Macro-F1 (mean over seeds) per (scheme, bands) for each
    bootstrap replicate, and the point estimate on the full test sets."""
    blocks = block_labels(meta, cell_deg).to_numpy()
    union = np.unique(np.concatenate([blocks[rows] for (_, _, rows) in preds.values()]))
    block_index = {b: i for i, b in enumerate(union)}
    img_block = {k: np.array([block_index[b] for b in blocks[rows]]) for k, (_, _, rows) in preds.items()}

    def score(weights_for):
        return {k: np.mean([weighted_macro_f1(yt, yp, weights_for(k)) for yp in yps])
                for k, (yt, yps, _) in preds.items()}

    point = pd.Series(score(lambda k: np.ones(len(img_block[k]))))
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(union), len(union)), minlength=len(union)).astype(float)
        reps.append(score(lambda k: counts[img_block[k]]))
    reps = pd.DataFrame(reps)
    reps.columns = pd.MultiIndex.from_tuples(reps.columns, names=['scheme', 'bands'])
    point.index = pd.MultiIndex.from_tuples(point.index, names=['scheme', 'bands'])
    return reps, point


def summarize(reps: pd.DataFrame, point: pd.Series, baseline: str = 'RGB', alpha: float = 0.05) -> pd.DataFrame:
    """Point estimate and percentile CI (in percentage points) for Macro-F1, the gain of every band
    condition over `baseline` within each split, and the spatial-minus-random difference in gain."""
    lo, hi = alpha / 2, 1 - alpha / 2
    rows = []

    def add(quantity, scheme, bands, pt, rep):
        rows.append({'quantity': quantity, 'scheme': scheme, 'bands': bands, 'estimate': pt * 100,
                     'ci_low': np.quantile(rep, lo) * 100, 'ci_high': np.quantile(rep, hi) * 100,
                     'p_le_0': float((rep <= 0).mean())})

    schemes = list(dict.fromkeys(reps.columns.get_level_values(0)))
    band_names = list(dict.fromkeys(reps.columns.get_level_values(1)))
    for s in schemes:
        for b in band_names:
            add('macro_f1', s, b, point[(s, b)], reps[(s, b)])
    for s in schemes:
        for b in band_names:
            if b != baseline:
                add(f'gain_vs_{baseline}', s, b, point[(s, b)] - point[(s, baseline)],
                    reps[(s, b)] - reps[(s, baseline)])
    for other in [s for s in schemes if s != 'random' and 'random' in schemes]:
        for b in band_names:
            if b != baseline:
                g = lambda d, s: d[(s, b)] - d[(s, baseline)]
                add(f'gain_{other}_minus_random', f'{other}-random', b,
                    g(point, other) - g(point, 'random'), g(reps, other) - g(reps, 'random'))
    return pd.DataFrame(rows)
