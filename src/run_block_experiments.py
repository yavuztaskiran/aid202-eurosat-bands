"""All models on the class-balanced geographic block split (scheme 'block', see make_block_split.py).

Stages (same recipes as on the other splits, hyperparameters chosen on the block validation set):
  rf      RF grid (seed 0) + 5 seeds, 4 band sets                    -> model 'rf'
  resnet  ResNet-18 from scratch, 80 epochs, LR grid + 5 seeds        -> model 'resnet18_ep80'
  ssl4eo  SSL4EO fine-tuning, RGB (RGB weights) and All13 (all-band weights), 5 seeds, size and LR as
          selected on the spatial split                               -> 'ssl4eo_rgb_moco', 'ssl4eo_all_moco'
Finished ResNet runs are skipped on restart.

Usage (from the project root):  .venv\\Scripts\\python src\\run_block_experiments.py --stages rf resnet ssl4eo
Output: predictions under results/predictions/<model>/block_*, results/block_metrics.csv
"""

import argparse
import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

import eurosat_data as ed
import evaluation as ev
import finetune_ssl4eo as fs
import run_resnet_long as rl
import train_resnet as tr

SCHEME = 'block'
BANDS = list(ed.BAND_SETS)
SEEDS = range(5)
RF_GRID = [dict(max_features=mf, min_samples_leaf=msl) for mf, msl in itertools.product(['sqrt', 0.5], [1, 5])]
SSL = [('rgb_moco', 'RGB'), ('all_moco', 'All13')]
MODELS = [('rf', b) for b in BANDS] + [('resnet18_ep80', b) for b in BANDS] + [(f'ssl4eo_{i}', b) for i, b in SSL]


def split_idx(meta, split, scheme=SCHEME):
    return np.flatnonzero(meta[f'split_{scheme}'].to_numpy() == split)


def rf_features(n_chunk=2000):
    x = ed.load_images(mmap=True)
    parts = []
    for i in range(0, len(x), n_chunk):
        xf = np.asarray(x[i:i + n_chunk], dtype=np.float32).reshape(-1, len(ed.ALL_BANDS), 64 * 64)
        parts.append(np.concatenate([xf.mean(2), xf.std(2)], axis=1))
    return pd.DataFrame(np.concatenate(parts), columns=[f'{b}_mean' for b in ed.ALL_BANDS] +
                        [f'{b}_std' for b in ed.ALL_BANDS])


def run_rf(meta, scheme=SCHEME):
    feat, y = rf_features(), meta['label'].to_numpy()
    trn, val, tst = (split_idx(meta, s, scheme) for s in ('train', 'val', 'test'))
    rows = []
    for bands in BANDS:
        X = feat[[f'{b}_{s}' for s in ('mean', 'std') for b in ed.BAND_SETS[bands]]].to_numpy()
        for cfg in RF_GRID:
            rf = RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1, **cfg).fit(X[trn], y[trn])
            rows.append({'bands': bands, **cfg, 'val_macro_f1': f1_score(y[val], rf.predict(X[val]), average='macro')})
        g = pd.DataFrame(rows)
        cfg = g.loc[g[g.bands == bands].val_macro_f1.idxmax()]
        cfg = dict(max_features=cfg.max_features, min_samples_leaf=int(cfg.min_samples_leaf))
        for seed in SEEDS:
            rf = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1, **cfg).fit(X[trn], y[trn])
            for split, idx in (('val', val), ('test', tst)):
                ev.save_predictions(ev.prediction_path('rf', scheme, bands, seed, split),
                                    meta['filename'].to_numpy()[idx], y[idx], rf.predict_proba(X[idx]))
        print(f'rf {bands}: {cfg}', flush=True)
    pd.DataFrame(rows).to_csv(ed.RESULTS / f'rf_grid_val_{scheme}.csv', index=False)


def run_resnet(meta):
    rows = []
    for lr in rl.LRS:
        for bands in BANDS:
            rec = tr.run(SCHEME, bands, 0, rl.args_for(rl.grid_name(lr), lr), meta)
            rows.append({'scheme': SCHEME, 'bands': bands, 'lr': lr, 'best_epoch': rec['best_epoch'],
                         'val_macro_f1': rec['metrics']['val']['macro_f1']})
    grid = pd.DataFrame(rows)
    best = grid.loc[grid.groupby('bands', sort=False).val_macro_f1.idxmax()]
    grid.to_csv(rl.OUT / 'lr_grid_val_ep80_block.csv', index=False)
    best.to_csv(rl.OUT / 'lr_selected_ep80_block.csv', index=False)
    print(best.to_string(index=False), flush=True)
    for seed in SEEDS:
        for _, b in best.iterrows():
            if seed == 0:
                rl.copy_run(rl.grid_name(float(b.lr)), rl.FINAL, SCHEME, b.bands, 0)
            else:
                tr.run(SCHEME, b.bands, seed, rl.args_for(rl.FINAL, float(b.lr)), meta)


def run_ssl4eo(meta):
    sel = pd.read_csv(fs.OUT / 'selected_ssl4eo.csv')
    for init, bands in SSL:
        s = sel[(sel.init == init) & (sel.scheme == 'spatial') & (sel.bands == bands)].iloc[0]
        for seed in SEEDS:
            fs.train(init, SCHEME, bands, seed, f'ssl4eo_{init}', int(s['size']), float(s.lr), meta)


def summarize():
    rows = []
    for model, bands in MODELS:
        for seed in SEEDS:
            path = ev.prediction_path(model, SCHEME, bands, seed, 'test')
            if path.exists():
                p = ev.load_predictions(path)
                rows.append({'model': model, 'scheme': SCHEME, 'bands': bands, 'seed': seed,
                             **ev.compute_metrics(p.y_true, p.y_pred)})
    res = pd.DataFrame(rows)
    res.to_csv(ed.RESULTS / 'block_metrics.csv', index=False)
    pd.set_option('display.width', 200)
    print((res.groupby(['model', 'bands'], sort=False)[['macro_f1', 'accuracy']].agg(['mean', 'std']) * 100)
          .round(2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stages', nargs='+', default=['rf', 'resnet', 'ssl4eo'])
    args = p.parse_args()
    meta = ed.load_metadata()
    for stage in args.stages:
        print(f'=== {stage} ===', flush=True)
        {'rf': run_rf, 'resnet': run_resnet, 'ssl4eo': run_ssl4eo}[stage](meta)
    summarize()


if __name__ == '__main__':
    main()
