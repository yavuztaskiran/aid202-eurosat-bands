"""Paired block bootstrap across models: SSL4EO fine-tuning vs training from scratch (64 and 112 px).

Usage (from the project root):  .venv\\Scripts\\python src\\bootstrap_pretrained.py
Output: results/bootstrap_pretrained.csv
"""

import numpy as np
import pandas as pd

import bootstrap as bs
import eurosat_data as ed

SCHEMES = ('random', 'spatial')
BANDS = list(ed.BAND_SETS)
SCRATCH, S112, ALL, RGB = 'resnet18_ep80', 'resnet18_ep80_s112', 'ssl4eo_all_moco', 'ssl4eo_rgb_moco'
COMPARISONS = ([((ALL, b), (SCRATCH, b)) for b in BANDS]
               + [((RGB, 'RGB'), (SCRATCH, 'RGB')), ((RGB, 'RGB'), (ALL, 'RGB'))]
               + [((ALL, b), (RGB, 'RGB')) for b in BANDS if b != 'RGB']
               + [((S112, b), (SCRATCH, b)) for b in ('RGB', 'All13')]
               + [((S112, 'All13'), (S112, 'RGB')), ((RGB, 'RGB'), (S112, 'RGB')), ((ALL, 'All13'), (S112, 'All13'))])


def main():
    meta = ed.load_metadata()
    preds = {}
    for model, bands in sorted({k for c in COMPARISONS for k in c}):
        for (scheme, _), v in bs.load_test_predictions(model, SCHEMES, [bands], range(5), meta).items():
            preds[(scheme, f'{model}:{bands}')] = v
    reps, point = bs.block_bootstrap(preds, meta, n_boot=2000, seed=0)

    rows = []
    for a, b in COMPARISONS:
        a, b = ':'.join(a), ':'.join(b)
        diff = {s: (point[(s, a)] - point[(s, b)], reps[(s, a)] - reps[(s, b)]) for s in SCHEMES}
        diff['spatial-random'] = tuple(x - y for x, y in zip(diff['spatial'], diff['random']))
        for scheme, (pt, rep) in diff.items():
            rows.append({'scheme': scheme, 'a': a, 'b': b, 'estimate': pt * 100,
                         'ci_low': np.quantile(rep, 0.025) * 100, 'ci_high': np.quantile(rep, 0.975) * 100,
                         'p_le_0': float((rep <= 0).mean())})
    df = pd.DataFrame(rows).round({'estimate': 2, 'ci_low': 2, 'ci_high': 2, 'p_le_0': 4})
    df.to_csv(ed.RESULTS / 'bootstrap_pretrained.csv', index=False)
    df['ci'] = df.apply(lambda r: f'{r.estimate:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]', axis=1)
    pd.set_option('display.width', 200)
    print(df.pivot_table(index=['a', 'b'], columns='scheme', values='ci', aggfunc='first', sort=False).to_string())


if __name__ == '__main__':
    main()
