"""Sensitivity of the block-bootstrap CIs to the cell size.

Usage (from the project root):  .venv\\Scripts\\python src\\bootstrap_cell_sensitivity.py --models rf resnet18
Output: results/bootstrap_cell_sensitivity_<model>.csv
"""

import argparse
import time

import pandas as pd

import bootstrap as bs
import eurosat_data as ed

SCHEMES = ('random', 'spatial')
BANDS = list(ed.BAND_SETS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', default=['rf', 'resnet18'])
    p.add_argument('--cells', nargs='+', type=float, default=[0.05, 0.1, 0.2, 0.5])
    p.add_argument('--n-boot', type=int, default=2000)
    args = p.parse_args()

    meta = ed.load_metadata()
    test_rows = (meta.split_random == 'test') | (meta.split_spatial == 'test')
    pd.set_option('display.width', 200)
    for model in args.models:
        preds = bs.load_test_predictions(model, SCHEMES, BANDS, range(5), meta)
        out = []
        for cell in args.cells:
            t0 = time.time()
            reps, point = bs.block_bootstrap(preds, meta, n_boot=args.n_boot, seed=0, cell_deg=cell)
            summ = bs.summarize(reps, point)
            summ.insert(0, 'n_blocks', bs.block_labels(meta[test_rows], cell).nunique())
            summ.insert(0, 'cell_deg', cell)
            summ.insert(0, 'model', model)
            out.append(summ)
            print(f'{model} cell {cell}: {time.time() - t0:.0f} s', flush=True)
        df = pd.concat(out).round({'estimate': 2, 'ci_low': 2, 'ci_high': 2, 'p_le_0': 4})
        df.to_csv(ed.RESULTS / f'bootstrap_cell_sensitivity_{model}.csv', index=False)
        g = df[df.quantity != 'macro_f1'].copy()
        g['ci'] = g.apply(lambda r: f'{r.estimate:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]', axis=1)
        print(g.pivot_table(index=['quantity', 'scheme', 'bands'], columns='cell_deg', values='ci',
                            aggfunc='first', sort=False).to_string(), flush=True)


if __name__ == '__main__':
    main()
