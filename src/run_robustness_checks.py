"""Robustness checks for the final report.

  ssl     fine-tuning with RGB weights at LR 3e-5, below the grid edge (seed 0, size 112, random and spatial)
  lr      ResNet-18 from scratch (80 epochs, seed 0) at LR 0.05, beyond the grid edge, on all three splits
  blocks  two more block splits (make_block_split.py --seed 1/2): RF (4 band sets) and ResNet-18 (RGB, All13,
          LRs selected on the original block split), 5 seeds each, plus a joint block bootstrap

Usage (from the project root):  .venv\\Scripts\\python src\\run_robustness_checks.py --stages ssl lr blocks
Output: results/robustness_ssl_lr_edge.csv, results/robustness_lr_edge.csv,
        results/bootstrap_block_repeats_<model>.csv, results/block_repeats_metrics.csv
"""

import argparse

import pandas as pd

import bootstrap as bs
import eurosat_data as ed
import evaluation as ev
import finetune_ssl4eo as fs
import run_block_experiments as rb
import run_resnet_long as rl
import train_resnet as tr

REPEATS = ['block_s1', 'block_s2']
SEEDS = range(5)


def check_ssl(meta):
    grid = pd.read_csv(fs.OUT / 'grid_val_ssl4eo.csv')
    rows = []
    for scheme in ('random', 'spatial'):
        rec = fs.train('rgb_moco', scheme, 'RGB', 0, fs.grid_name('rgb_moco', 112, 3e-5), 112, 3e-5, meta)
        g = grid[(grid.init == 'rgb_moco') & (grid.scheme == scheme) & (grid['size'] == 112)]
        rows.append({'scheme': scheme, 'val_f1_lr3e-5': rec['metrics']['val']['macro_f1'],
                     **{f'val_f1_lr{lr:g}': f for lr, f in zip(g.lr, g.val_macro_f1)}})
    out = pd.DataFrame(rows)
    out.to_csv(ed.RESULTS / 'robustness_ssl_lr_edge.csv', index=False)
    print(out.round(4).to_string(index=False), flush=True)


def check_lr(meta):
    sel = pd.concat([pd.read_csv(rl.OUT / 'lr_selected_ep80.csv'), pd.read_csv(rl.OUT / 'lr_selected_ep80_block.csv')])
    rows = []
    for _, b in sel.iterrows():
        rec = tr.run(b.scheme, b.bands, 0, rl.args_for(rl.grid_name(0.05), 0.05), meta)
        rows.append({'scheme': b.scheme, 'bands': b.bands, 'selected_lr': b.lr, 'val_f1_selected': b.val_macro_f1,
                     'val_f1_lr0.05': rec['metrics']['val']['macro_f1'], 'best_epoch_lr0.05': rec['best_epoch']})
    out = pd.DataFrame(rows)
    out['lr0.05_better'] = out['val_f1_lr0.05'] > out.val_f1_selected
    out.to_csv(ed.RESULTS / 'robustness_lr_edge.csv', index=False)
    print(out.round(4).to_string(index=False), flush=True)


def check_blocks(meta):
    sel = pd.read_csv(rl.OUT / 'lr_selected_ep80_block.csv').set_index('bands').lr
    for scheme in REPEATS:
        rb.run_rf(meta, scheme)
        for seed in SEEDS:
            for bands in ('RGB', 'All13'):
                tr.run(scheme, bands, seed, rl.args_for(rl.FINAL, float(sel[bands])), meta)

    rows = []
    for model, bands_list in (('rf', list(ed.BAND_SETS)), (rl.FINAL, ['RGB', 'All13'])):
        for scheme in REPEATS:
            for bands in bands_list:
                for seed in SEEDS:
                    p = ev.load_predictions(ev.prediction_path(model, scheme, bands, seed, 'test'))
                    rows.append({'model': model, 'scheme': scheme, 'bands': bands, 'seed': seed,
                                 **ev.compute_metrics(p.y_true, p.y_pred)})
        preds = bs.load_test_predictions(model, ['random', 'block'] + REPEATS, bands_list, SEEDS, meta)
        reps, point = bs.block_bootstrap(preds, meta, n_boot=2000, seed=0)
        df = bs.summarize(reps, point).round({'estimate': 2, 'ci_low': 2, 'ci_high': 2, 'p_le_0': 4})
        df.insert(0, 'model', model)
        df.to_csv(ed.RESULTS / f'bootstrap_block_repeats_{model}.csv', index=False)
        g = df[df.quantity.str.startswith('gain')].copy()
        g['ci'] = g.apply(lambda r: f'{r.estimate:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]', axis=1)
        print(model)
        print(g.pivot_table(index=['quantity', 'scheme'], columns='bands', values='ci', aggfunc='first',
                            sort=False).to_string(), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(ed.RESULTS / 'block_repeats_metrics.csv', index=False)
    print((res.groupby(['model', 'scheme', 'bands'], sort=False).macro_f1.agg(['mean', 'std']) * 100).round(2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stages', nargs='+', default=['ssl', 'lr', 'blocks'])
    args = p.parse_args()
    meta = ed.load_metadata()
    for stage in args.stages:
        print(f'=== {stage} ===', flush=True)
        {'ssl': check_ssl, 'lr': check_lr, 'blocks': check_blocks}[stage](meta)


if __name__ == '__main__':
    main()
