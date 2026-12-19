"""Resolution control: ResNet-18 from scratch at 112 px (inputs upsampled from 64 px).

Same recipe and per-condition LR as resnet18_ep80; only the input size changes, to separate the effect
of resolution from that of SSL4EO pretraining (fine-tuned at 112 px). Finished runs are skipped on restart.

Usage (from the project root):  .venv\\Scripts\\python src\\run_resnet_size112.py
Output: results/resnet18_ep80_s112_metrics.csv
"""

import json

import pandas as pd

import eurosat_data as ed
import train_resnet as tr
from run_resnet_long import OUT, args_for

MODEL = 'resnet18_ep80_s112'
BANDS = ['RGB', 'All13']


def main():
    meta = ed.load_metadata()
    sel = pd.read_csv(OUT / 'lr_selected_ep80.csv')
    sel = sel[sel.bands.isin(BANDS)]
    for seed in range(5):
        for _, b in sel.iterrows():
            args = args_for(MODEL, float(b.lr))
            args.size = 112
            tr.run(b.scheme, b.bands, seed, args, meta)

    recs = [json.loads(p.read_text()) for p in sorted((OUT / MODEL).glob('*.json'))]
    res = pd.DataFrame([{'model': MODEL, 'scheme': r['scheme'], 'bands': r['bands'], 'seed': r['seed'],
                         'lr': r['config']['lr'], 'best_epoch': r['best_epoch'], 'split': s, **m}
                        for r in recs for s, m in r['metrics'].items()])
    res.to_csv(ed.RESULTS / f'{MODEL}_metrics.csv', index=False)
    pd.set_option('display.width', 200)
    print((res[res.split == 'test'].groupby(['scheme', 'bands'], sort=False)[['macro_f1', 'accuracy']]
           .agg(['mean', 'std']) * 100).round(2), flush=True)


if __name__ == '__main__':
    main()
