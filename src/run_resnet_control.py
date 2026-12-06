"""Control experiment: is RGB under-trained with the 40-epoch / LR-grid-edge recipe?

Seed 0 only. RGB and All13 (same recipe for both, for fairness), both splits,
LR {3e-3, 1e-2} x 80 epochs. Everything else is the shared recipe from train_resnet.py.
Compared against the 40-epoch final runs (model 'resnet18', seed 0) in results/resnet/control_seed0.csv.

Usage (from the project root):  .venv\\Scripts\\python src\\run_resnet_control.py
"""

import json

import pandas as pd

import eurosat_data as ed
import train_resnet as tr
from run_resnet_experiments import make_args

LRS = [3e-3, 1e-2]
EPOCHS = 80
SCHEMES = ['random', 'spatial']
BANDS = ['RGB', 'All13']
OUT = ed.RESULTS / 'resnet'


def row(rec: dict, recipe: str) -> dict:
    return {'recipe': recipe, 'scheme': rec['scheme'], 'bands': rec['bands'], 'lr': rec['config']['lr'],
            'epochs': rec['config']['epochs'], 'best_epoch': rec['best_epoch'],
            'val_macro_f1': rec['metrics']['val']['macro_f1'], 'test_macro_f1': rec['metrics']['test']['macro_f1']}


def main():
    meta = ed.load_metadata()
    rows = []
    for scheme in SCHEMES:
        for bands in BANDS:
            base = json.loads((OUT / 'resnet18' / f'{scheme}_{bands}_seed0.json').read_text())
            rows.append(row(base, 'final (40 ep)'))
    for lr in LRS:
        for scheme in SCHEMES:
            for bands in BANDS:
                args = make_args(f'resnet18_ctrl_ep{EPOCHS}_lr{lr:g}', lr)
                args.epochs = EPOCHS
                rows.append(row(tr.run(scheme, bands, 0, args, meta), f'control {EPOCHS} ep'))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'control_seed0.csv', index=False)
    pd.set_option('display.width', 200)
    print(df.round(4).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
