"""Final-report ResNet-18 design (longer schedule, wider learning-rate grid).

Addresses the two caveats of the 40-epoch design (selected LR at the edge of the grid; RGB validation
curve still rising at epoch 40):
1. LR grid {1e-3, 3e-3, 1e-2, 2e-2, 5e-2} x 4 band conditions x 2 splits, seed 0, 80 epochs.
2. Pick the LR with the best validation Macro-F1 separately for every split x band condition.
3. Final runs: 5 seeds per split x band condition with the selected LR (model name 'resnet18_ep80').
   Seed 0 is the grid run with the selected LR (same recipe and seed), copied rather than re-trained.
Everything else is the shared recipe of train_resnet.py (unchanged). Finished runs are skipped on restart.
The 40-epoch results (model 'resnet18') are kept untouched.

Usage (from the project root):  .venv\\Scripts\\python src\\run_resnet_long.py
"""

import json
import shutil

import pandas as pd

import eurosat_data as ed
import evaluation as ev
import train_resnet as tr
from run_resnet_experiments import make_args

EPOCHS = 80
LRS = [1e-3, 3e-3, 1e-2, 2e-2, 5e-2]
SCHEMES = ['random', 'spatial']
BANDS = list(ed.BAND_SETS)
SEEDS = range(5)
FINAL = f'resnet18_ep{EPOCHS}'
OUT = ed.RESULTS / 'resnet'


def grid_name(lr: float) -> str:
    return f'resnet18_ep{EPOCHS}_lr{lr:g}'


def args_for(model_name: str, lr: float):
    args = make_args(model_name, lr)
    args.epochs = EPOCHS
    return args


def copy_run(src_model: str, dst_model: str, scheme: str, bands: str, seed: int) -> None:
    """Re-use a finished run under another model name (JSON, history and val/test predictions)."""
    tag = f'{scheme}_{bands}_seed{seed}'
    src, dst = OUT / src_model / f'{tag}.json', OUT / dst_model / f'{tag}.json'
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    rec = json.loads(src.read_text())
    rec['model'] = dst_model
    rec['copied_from'] = src_model
    shutil.copy(src.with_suffix('.history.csv'), dst.with_suffix('.history.csv'))
    for split in ('val', 'test'):
        p = ev.prediction_path(dst_model, scheme, bands, seed, split)
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ev.prediction_path(src_model, scheme, bands, seed, split), p)
    dst.write_text(json.dumps(rec, indent=1))


def main():
    meta = ed.load_metadata()
    pd.set_option('display.width', 200)

    print(f'=== Stage 1: LR grid (seed 0, {EPOCHS} epochs) ===', flush=True)
    rows = []
    for lr in LRS:
        for scheme in SCHEMES:
            for bands in BANDS:
                rec = tr.run(scheme, bands, 0, args_for(grid_name(lr), lr), meta)
                rows.append({'scheme': scheme, 'bands': bands, 'lr': lr, 'best_epoch': rec['best_epoch'],
                             'val_macro_f1': rec['metrics']['val']['macro_f1']})
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / f'lr_grid_val_ep{EPOCHS}.csv', index=False)
    best = grid.loc[grid.groupby(['scheme', 'bands'], sort=False).val_macro_f1.idxmax()]
    best.to_csv(OUT / f'lr_selected_ep{EPOCHS}.csv', index=False)
    print(grid.pivot_table(index=['scheme', 'bands'], columns='lr', values='val_macro_f1', sort=False).round(4))
    print('selected:\n', best[['scheme', 'bands', 'lr', 'best_epoch', 'val_macro_f1']].to_string(index=False),
          flush=True)

    print('=== Stage 2: final runs (5 seeds) ===', flush=True)
    for seed in SEEDS:
        for _, b in best.iterrows():
            if seed == 0:
                copy_run(grid_name(float(b.lr)), FINAL, b.scheme, b.bands, 0)
            else:
                tr.run(b.scheme, b.bands, seed, args_for(FINAL, float(b.lr)), meta)

    recs = [json.loads(p.read_text()) for p in sorted((OUT / FINAL).glob('*.json'))]
    res = pd.DataFrame([{'model': 'ResNet18_ep80', 'scheme': r['scheme'], 'bands': r['bands'], 'seed': r['seed'],
                         'lr': r['config']['lr'], 'best_epoch': r['best_epoch'], 'split': s, **m}
                        for r in recs for s, m in r['metrics'].items()])
    res.to_csv(ed.RESULTS / f'{FINAL}_metrics.csv', index=False)
    summary = (res[res.split == 'test'].groupby(['scheme', 'bands'], sort=False)[['macro_f1', 'accuracy']]
               .agg(['mean', 'std']) * 100).round(2)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
