"""Block bootstrap of the band gains on the block split, resampled jointly with the random and spatial
test sets (cells drawn from the union of all three), so that Delta_block - Delta_random is paired.

models: rf, resnet18_ep80, or ssl4eo (RGB with RGB weights vs All13 with all-band weights).

Usage (from the project root):  .venv\\Scripts\\python src\\bootstrap_block.py --models rf resnet18_ep80 ssl4eo
Output: results/bootstrap_block_<model>.csv
"""

import argparse

import pandas as pd

import bootstrap as bs
import eurosat_data as ed

SCHEMES = ('random', 'spatial', 'block')
SSL4EO = {'RGB': 'ssl4eo_rgb_moco', 'All13': 'ssl4eo_all_moco'}


def load(model, meta):
    if model != 'ssl4eo':
        return bs.load_test_predictions(model, SCHEMES, list(ed.BAND_SETS), range(5), meta)
    preds = {}
    for bands, m in SSL4EO.items():
        preds.update(bs.load_test_predictions(m, SCHEMES, [bands], range(5), meta))
    return preds


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', default=['rf', 'resnet18_ep80', 'ssl4eo'])
    p.add_argument('--n-boot', type=int, default=2000)
    args = p.parse_args()
    meta = ed.load_metadata()
    pd.set_option('display.width', 200)
    for model in args.models:
        preds = load(model, meta)
        reps, point = bs.block_bootstrap(preds, meta, n_boot=args.n_boot, seed=0)
        df = bs.summarize(reps, point).round({'estimate': 2, 'ci_low': 2, 'ci_high': 2, 'p_le_0': 4})
        df.insert(0, 'model', model)
        df.to_csv(ed.RESULTS / f'bootstrap_block_{model}.csv', index=False)
        g = df[df.quantity != 'macro_f1'].copy()
        g['ci'] = g.apply(lambda r: f'{r.estimate:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]', axis=1)
        print(model)
        print(g.pivot_table(index='bands', columns=['quantity', 'scheme'], values='ci', aggfunc='first',
                            sort=False).T.to_string(), flush=True)


if __name__ == '__main__':
    main()
