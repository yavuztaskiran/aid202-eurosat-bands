"""Full ResNet-18 design:
1. LR grid {3e-4, 1e-3, 3e-3} x 4 band conditions x 2 splits, seed 0.
2. Pick the LR with the best validation Macro-F1 separately for every split x band condition.
3. Final runs: 5 seeds per split x band condition with the selected LR (model name 'resnet18').
All other settings are the shared recipe from train_resnet.py. Finished runs are skipped on restart.

Usage (from the project root):  .venv\\Scripts\\python src\\run_resnet_experiments.py
"""

import argparse
import json

import pandas as pd

import eurosat_data as ed
import train_resnet as tr

LRS = [3e-4, 1e-3, 3e-3]
SCHEMES = ['random', 'spatial']
BANDS = list(ed.BAND_SETS)
SEEDS = range(5)
OUT = ed.RESULTS / 'resnet'


def make_args(model_name: str, lr: float) -> argparse.Namespace:
    return argparse.Namespace(model_name=model_name, lr=lr, epochs=40, wd=0.05, batch_size=256, warmup_epochs=2)


def lr_name(lr: float) -> str:
    return f'resnet18_lr{lr:g}'


def main():
    meta = ed.load_metadata()

    print('=== Stage 1: LR grid (seed 0) ===', flush=True)
    rows = []
    for lr in LRS:
        for scheme in SCHEMES:
            for bands in BANDS:
                rec = tr.run(scheme, bands, 0, make_args(lr_name(lr), lr), meta)
                rows.append({'scheme': scheme, 'bands': bands, 'lr': lr, 'best_epoch': rec['best_epoch'],
                             'val_macro_f1': rec['metrics']['val']['macro_f1']})
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / 'lr_grid_val.csv', index=False)
    best = grid.loc[grid.groupby(['scheme', 'bands'], sort=False).val_macro_f1.idxmax()]
    best.to_csv(OUT / 'lr_selected.csv', index=False)
    print(grid.pivot_table(index=['scheme', 'bands'], columns='lr', values='val_macro_f1', sort=False).round(4))
    print('selected:\n', best[['scheme', 'bands', 'lr', 'val_macro_f1']].to_string(index=False), flush=True)

    print('=== Stage 2: final runs (5 seeds) ===', flush=True)
    for seed in SEEDS:
        for _, b in best.iterrows():
            tr.run(b.scheme, b.bands, seed, make_args('resnet18', float(b.lr)), meta)

    recs = [json.loads(p.read_text()) for p in sorted((OUT / 'resnet18').glob('*.json'))]
    res = pd.DataFrame([{'model': 'ResNet18', 'scheme': r['scheme'], 'bands': r['bands'], 'seed': r['seed'],
                         'lr': r['config']['lr'], 'best_epoch': r['best_epoch'], 'split': s, **m}
                        for r in recs for s, m in r['metrics'].items()])
    res.to_csv(ed.RESULTS / 'resnet18_metrics.csv', index=False)
    summary = (res[res.split == 'test'].groupby(['scheme', 'bands'], sort=False)[['macro_f1', 'accuracy']]
               .agg(['mean', 'std']) * 100).round(2)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
