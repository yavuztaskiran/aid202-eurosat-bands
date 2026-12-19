"""Tables and figures of the final report, generated from the result CSVs (single-column ICLR layout).

Usage (from the project root):  .venv\\Scripts\\python src\\make_final_report.py
Output: report/final/tables/*.tex, report/final/figures/*.pdf
"""

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

import eurosat_data as ed
from make_report_tables import BAND_TEX, SHORT, sg

R = ed.RESULTS
OUT = ed.PROJECT_ROOT / 'report' / 'final'
BANDS = list(ed.BAND_SETS)
SPLIT_TEX = {'random': 'Random', 'spatial': 'Spatial', 'block': 'Block', 'block_s1': 'Block, repeat 1',
             'block_s2': 'Block, repeat 2'}
MODEL_TEX = {'rf': 'RF', 'resnet': 'ResNet-18'}
STEPS = [('RGB+NIR', 'RGB', 'NIR'), ('RGB+NIR+SWIR', 'RGB+NIR', 'SWIR'), ('All13', 'RGB+NIR+SWIR', 'rest')]
TEXT_IN = 5.5
SUBSET_COLORS = {'train': '#0072B2', 'val': '#E69F00', 'test': '#009E73'}
MODEL_COLORS = {'rf': '#E69F00', 'resnet': '#0072B2'}

plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#9c9c9c', 'axes.labelcolor': '#333333', 'xtick.color': '#555555',
                     'ytick.color': '#555555', 'pdf.fonttype': 42})


def bound(v: float) -> str:
    s = f'{v:.1f}'
    return '0.0' if s in ('0.0', '-0.0') else s.replace('-', '$-$')


def ci(r) -> str:
    return f'{sg(r.estimate)} [{bound(r.ci_low)}, {bound(r.ci_high)}]'


def table(cols: str, header: list, rows: list) -> str:
    return '\n'.join([f'\\begin{{tabular}}{{{cols}}}', r'\toprule', *header, r'\midrule',
                      *[' & '.join(r) + r' \\' if isinstance(r, list) else r for r in rows],
                      r'\bottomrule', r'\end{tabular}'])


def scores() -> pd.DataFrame:
    rf = pd.read_csv(R / 'rf_metrics.csv').query("split == 'test'").assign(model='rf')
    rn = pd.read_csv(R / 'resnet18_ep80_metrics.csv').query("split == 'test'").assign(model='resnet')
    ssl = pd.read_csv(R / 'ssl4eo_metrics.csv').query("split == 'test'")
    ssl['model'] = ssl.model.map({'ssl4eo_all_moco': 'ssl_all', 'ssl4eo_rgb_moco': 'ssl_rgb'})
    s112 = pd.read_csv(R / 'resnet18_ep80_s112_metrics.csv').query("split == 'test'").assign(model='resnet112')
    blk = pd.read_csv(R / 'block_metrics.csv')
    blk['model'] = blk.model.map({'rf': 'rf', 'resnet18_ep80': 'resnet', 'ssl4eo_all_moco': 'ssl_all',
                                  'ssl4eo_rgb_moco': 'ssl_rgb'})
    rep = pd.read_csv(R / 'block_repeats_metrics.csv')
    rep['model'] = rep.model.map({'rf': 'rf', 'resnet18_ep80': 'resnet'})
    rn = rn[~rn.scheme.str.startswith('block')]
    t = pd.concat([rf, rn, ssl, s112, blk, rep], ignore_index=True)
    num = ['macro_f1', 'accuracy'] + [f'f1_{c}' for c in ed.CLASSES]
    t[num] = t[num] * 100
    return t


def split_stats(meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scheme in SPLIT_TEX:
        s = meta[f'split_{scheme}']
        tr, te = meta[s == 'train'], meta[s == 'test']
        p_tr = tr.label.value_counts(normalize=True).reindex(range(10), fill_value=0)
        p_te = te.label.value_counts(normalize=True).reindex(range(10), fill_value=0)
        tree = BallTree(np.radians(tr[['lat', 'lon']].to_numpy()), metric='haversine')
        d = tree.query(np.radians(te[['lat', 'lon']].to_numpy()), k=1)[0][:, 0] * 6371.0088
        rows.append({'scheme': scheme, 'n': '/'.join(f'{(s == k).sum():,}' for k in ('train', 'val', 'test')),
                     'tvd': 0.5 * (p_tr - p_te).abs().sum(), 'maxdiff': 100 * (p_tr - p_te).abs().max(),
                     'median_km': np.median(d), 'within1km': 100 * (d <= 1).mean()})
    return pd.DataFrame(rows).set_index('scheme')


def tab_splits(st: pd.DataFrame) -> str:
    rows = [[SPLIT_TEX[s], r.n.replace(',', '{,}'), f'{r.tvd:.2f}', f'{r.maxdiff:.1f}',
             f'{r.median_km:,.1f}'.replace(',', '{,}'), f'{r.within1km:.1f}'] for s, r in st.iterrows()]
    return table('lccccc', [r'Split & Train/val/test images & TVD & Max.\ diff.\ (pp) & Median dist.\ (km) & '
                            r'$\leq$1\,km (\%) \\'], rows)


def tab_main(t: pd.DataFrame) -> str:
    g = t.groupby(['model', 'scheme', 'bands']).macro_f1.agg(['mean', 'std'])
    schemes = ['random', 'spatial', 'block']
    rows = [[BAND_TEX[b]] + [f"{g.loc[(m, s, b), 'mean']:.1f}\\,$\\pm$\\,{g.loc[(m, s, b), 'std']:.1f}"
                              for m in MODEL_TEX for s in schemes] for b in BANDS]
    head = [r' & \multicolumn{3}{c}{RF} & \multicolumn{3}{c}{ResNet-18 (from scratch)} \\',
            r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}', 'Bands & ' + ' & '.join([SPLIT_TEX[s] for s in schemes] * 2) + r' \\']
    return table('lcccccc', head, rows)


def tab_gains() -> str:
    bs = pd.concat([pd.read_csv(R / f'bootstrap_block_{f}.csv').assign(m=m)
                    for m, f in (('rf', 'rf'), ('resnet', 'resnet18_ep80'))]).set_index(['m', 'quantity', 'scheme', 'bands'])
    rows = []
    for m, name in MODEL_TEX.items():
        if rows:
            rows.append(r'\midrule')
        for k, b in enumerate(BANDS[1:]):
            rows.append([name if k == 0 else '', BAND_TEX[b]] +
                        [ci(bs.loc[(m, 'gain_vs_RGB', s, b)]) for s in ('random', 'spatial', 'block')] +
                        [ci(bs.loc[(m, f'gain_{s}_minus_random', f'{s}-random', b)]) for s in ('spatial', 'block')])
    head = [r'Model & Bands & $\dr$ & $\ds$ & $\db$ & $\ds-\dr$ & $\db-\dr$ \\']
    return table('llccccc', head, rows)


def tab_repeats(meta: pd.DataFrame, st: pd.DataFrame) -> str:
    bs = pd.concat([pd.read_csv(R / f'bootstrap_block_repeats_{f}.csv').assign(m=m)
                    for m, f in (('rf', 'rf'), ('resnet', 'resnet18_ep80'))]).set_index(['m', 'quantity', 'scheme', 'bands'])
    test0 = set(meta.filename[meta.split_block == 'test'])
    rows = []
    for s in ('block', 'block_s1', 'block_s2'):
        bal = pd.read_csv(R / f'split_{s}_balance.csv', index_col=0)
        dev = (bal.drop(index=['n_images', 'n_cells'])[['train', 'val', 'test']]
               .sub(bal.drop(index=['n_images', 'n_cells'])['overall'], axis=0).abs().max().max())
        te = set(meta.filename[meta[f'split_{s}'] == 'test'])
        rows.append([SPLIT_TEX[s], f'{dev:.2f}', f'{st.loc[s, "median_km"]:.1f}', f'{100 * len(te & test0) / len(te):.0f}'] +
                    [ci(bs.loc[(m, f'gain_{s}_minus_random', f'{s}-random', b)])
                     for m, b in (('rf', 'RGB+NIR'), ('rf', 'All13'), ('resnet', 'All13'))])
    head = [r' & & & & \multicolumn{2}{c}{RF, $\db-\dr$} & ResNet-18, $\db-\dr$ \\',
            r'\cmidrule(lr){5-6}\cmidrule(lr){7-7}',
            r'Split & Max.\ dev.\ (pp) & Median dist.\ (km) & Shared test (\%) & +NIR & All 13 & All 13 \\']
    return table('lcccccc', head, rows)


def tab_pretrain(t: pd.DataFrame) -> str:
    g = t.groupby(['model', 'scheme', 'bands']).macro_f1.mean()
    cs = pd.read_csv(R / 'bootstrap_cell_sensitivity_resnet18_ep80.csv').query('cell_deg == 0.1')
    cs = cs.set_index(['quantity', 'scheme', 'bands'])
    bp = pd.read_csv(R / 'bootstrap_pretrained.csv').set_index(['scheme', 'a', 'b'])
    specs = [('From scratch, 64\\,px', 'resnet', 'resnet', None),
             ('From scratch, 112\\,px', 'resnet112', 'resnet112', ('resnet18_ep80_s112:All13', 'resnet18_ep80_s112:RGB')),
             ('SSL4EO-S12, 112\\,px', 'ssl_rgb', 'ssl_all', ('ssl4eo_all_moco:All13', 'ssl4eo_rgb_moco:RGB'))]
    rows = []
    for name, m_rgb, m_all, key in specs:
        if key is None:
            d_s, d_sr = cs.loc[('gain_vs_RGB', 'spatial', 'All13')], cs.loc[('gain_spatial_minus_random', 'spatial-random', 'All13')]
        else:
            d_s, d_sr = bp.loc[('spatial',) + key], bp.loc[('spatial-random',) + key]
        rows.append([name] + [f'{g.loc[(m, s, b)]:.1f}' for m, b in ((m_rgb, 'RGB'), (m_all, 'All13'))
                              for s in ('random', 'spatial')] + [ci(d_s), ci(d_sr)])
    head = [r' & \multicolumn{2}{c}{RGB} & \multicolumn{2}{c}{All 13} & & \\',
            r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
            r'Model & Random & Spatial & Random & Spatial & $\ds$ (All 13) & $\ds-\dr$ \\']
    return table('lcccccc', head, rows)


def tab_perclass(t: pd.DataFrame, schemes) -> str:
    f1 = t.groupby(['model', 'scheme', 'bands'])[[f'f1_{c}' for c in ed.CLASSES]].mean()
    cols = [(m, s) for s in schemes for m in MODEL_TEX]
    rows = []
    for c in ed.CLASSES:
        cells = []
        for m, s in cols:
            for hi, lo, _ in STEPS:
                v = f1.loc[(m, s, hi), f'f1_{c}'] - f1.loc[(m, s, lo), f'f1_{c}']
                cells.append(f'\\textbf{{{sg(v)}}}' if abs(v) >= 5 else sg(v))
        rows.append([SHORT[c]] + cells)
    head = [' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{MODEL_TEX[m]}, {s}}}' for m, s in cols) + r' \\',
            ''.join(f'\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(len(cols))),
            'Class & ' + ' & '.join(n for _ in cols for _, _, n in STEPS) + r' \\']
    return table('l' + 'rrr' * len(cols), head, rows)


def tab_lr_grid() -> str:
    grid = pd.concat([pd.read_csv(R / 'resnet' / 'lr_grid_val_ep80.csv'), pd.read_csv(R / 'resnet' / 'lr_grid_val_ep80_block.csv')])
    lrs = sorted(grid.lr.unique())
    rows = []
    for (s, b), g in grid.groupby(['scheme', 'bands'], sort=False):
        best = g.val_macro_f1.idxmax()
        v = g.set_index('lr').val_macro_f1 * 100
        cells = [f'{v[lr]:.1f}' for lr in lrs]
        cells[lrs.index(g.loc[best, 'lr'])] = f'\\textbf{{{cells[lrs.index(g.loc[best, "lr"])]}}}'
        rows.append([SPLIT_TEX[s] if b == 'RGB' else '', BAND_TEX[b]] + cells)
    head = [r'Split & Bands & ' + ' & '.join(f'{lr:g}' for lr in lrs) + r' \\']
    return table('ll' + 'c' * len(lrs), head, rows)


def tab_ssl_grid() -> str:
    grid = pd.read_csv(R / 'resnet' / 'grid_val_ssl4eo.csv')
    keys = [(sz, lr) for sz in (64, 112) for lr in (1e-4, 3e-4, 1e-3)]
    rows = []
    for (init, s, b), g in grid.groupby(['init', 'scheme', 'bands'], sort=False):
        v = g.set_index(['size', 'lr']).val_macro_f1 * 100
        best = v.idxmax()
        cells = [f'\\textbf{{{v[k]:.1f}}}' if k == best else f'{v[k]:.1f}' for k in keys]
        rows.append([{'all_moco': 'All-band', 'rgb_moco': 'RGB'}[init], SPLIT_TEX[s], BAND_TEX[b]] + cells)
    head = [r' & & & \multicolumn{3}{c}{64\,px} & \multicolumn{3}{c}{112\,px} \\',
            r'\cmidrule(lr){4-6}\cmidrule(lr){7-9}',
            r'Weights & Split & Bands & ' + ' & '.join(f'{lr:g}' for _, lr in keys) + r' \\']
    return table('lll' + 'c' * 6, head, rows)


def tab_cells() -> str:
    names = {'rf': 'RF', 'resnet18_ep80': 'ResNet-18', 'ssl4eo_all_moco': 'SSL4EO (all-band)'}
    cs = pd.concat([pd.read_csv(R / f'bootstrap_cell_sensitivity_{m}.csv') for m in names])
    cs = cs[cs.quantity == 'gain_spatial_minus_random']
    cells = sorted(cs.cell_deg.unique())
    n = cs.groupby('cell_deg').n_blocks.first()
    rows = []
    for m, name in names.items():
        if rows:
            rows.append(r'\midrule')
        for k, b in enumerate(BANDS[1:]):
            r = cs[(cs.model == m) & (cs.bands == b)].set_index('cell_deg')
            rows.append([name if k == 0 else '', BAND_TEX[b]] + [ci(r.loc[c]) for c in cells])
    head = [r'Model & Bands & ' + ' & '.join(f'{c:g}$^\\circ$ ({n[c]:,})'.replace(',', '{,}') for c in cells) + r' \\']
    return table('ll' + 'c' * len(cells), head, rows)


def tab_ssl_bands(t: pd.DataFrame) -> str:
    g = t[t.model.isin(['ssl_all', 'ssl_rgb'])].groupby(['model', 'scheme', 'bands']).macro_f1.agg(['mean', 'std'])
    cs = pd.read_csv(R / 'bootstrap_cell_sensitivity_ssl4eo_all_moco.csv').query('cell_deg == 0.1')
    cs = cs.set_index(['quantity', 'scheme', 'bands'])
    rows = []
    for m, b in [('ssl_rgb', 'RGB')] + [('ssl_all', b) for b in BANDS]:
        cells = [f"{g.loc[(m, s, b), 'mean']:.1f}\\,$\\pm$\\,{g.loc[(m, s, b), 'std']:.1f}" for s in ('random', 'spatial')]
        if m == 'ssl_all' and b != 'RGB':
            cells += [ci(cs.loc[('gain_vs_RGB', s, b)]) for s in ('random', 'spatial')]
        else:
            cells += ['--', '--']
        rows.append([{'ssl_rgb': 'RGB', 'ssl_all': 'All-band'}[m], BAND_TEX[b]] + cells)
    head = [r'Weights & Bands & Random & Spatial & $\dr$ & $\ds$ \\']
    return table('llcccc', head, rows)


def fig_split_maps(meta: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_IN, 1.95), sharex=True, sharey=True)
    for ax, s in zip(axes, ('random', 'spatial', 'block')):
        for k in ('train', 'val', 'test'):
            d = meta[meta[f'split_{s}'] == k]
            ax.scatter(d.lon, d.lat, s=0.15, c=SUBSET_COLORS[k], linewidths=0, rasterized=True, label=k)
        ax.set_title(f'{SPLIT_TEX[s]} split', fontsize=7.5, loc='left', color='#222222', pad=3)
        ax.set_aspect(1.5)
        ax.set_xlabel('Longitude (°E)')
        ax.tick_params(length=2)
    axes[0].set_ylabel('Latitude (°N)')
    h = [plt.Line2D([], [], marker='o', ls='', ms=4, color=SUBSET_COLORS[k], label=k) for k in SUBSET_COLORS]
    fig.legend(handles=h, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.4)
    save(fig, 'split_maps')


def fig_bands(t: pd.DataFrame):
    g = t.groupby(['model', 'scheme', 'bands']).macro_f1.agg(['mean', 'std'])
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_IN, 1.9))
    x = np.arange(len(BANDS))
    for ax, s in zip(axes, ('random', 'spatial', 'block')):
        for m, name in MODEL_TEX.items():
            mu = np.array([g.loc[(m, s, b), 'mean'] for b in BANDS])
            sd = np.array([g.loc[(m, s, b), 'std'] for b in BANDS])
            ax.errorbar(x, mu, yerr=sd, color=MODEL_COLORS[m], lw=1.6, marker='o', ms=3.5, capsize=0, label=name)
            ax.annotate(f'{mu[-1]:.1f}', (x[-1], mu[-1]), xytext=(4, 0), textcoords='offset points', va='center',
                        fontsize=6, color='#333333')
            ax.annotate(f'{mu[0]:.1f}', (x[0], mu[0]), xytext=(-4, 0), textcoords='offset points', va='center',
                        ha='right', fontsize=6, color='#333333')
        ax.set_title(f'{SPLIT_TEX[s]} split', fontsize=7.5, loc='left', color='#222222', pad=3)
        ax.set_xticks(x, [BAND_TEX[b] for b in BANDS], rotation=30, ha='right')
        ax.set_xlim(-0.8, len(BANDS) - 0.2)
        ax.set_ylim(50, 100)
        ax.grid(axis='y', color='#eeeeee', linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=2)
    axes[0].set_ylabel('Test Macro-F1 (%)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.6)
    save(fig, 'macro_f1_by_bands')


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / 'figures' / f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    (OUT / 'tables').mkdir(parents=True, exist_ok=True)
    (OUT / 'figures').mkdir(parents=True, exist_ok=True)
    meta = ed.load_metadata()
    t = scores()
    st = split_stats(meta)
    tables = {'splits': tab_splits(st), 'main_results': tab_main(t), 'gains': tab_gains(),
              'block_repeats': tab_repeats(meta, st), 'pretraining': tab_pretrain(t),
              'per_class_spatial': tab_perclass(t, ['spatial']), 'per_class_random_block': tab_perclass(t, ['random', 'block']),
              'lr_grid': tab_lr_grid(), 'ssl_grid': tab_ssl_grid(), 'cell_sensitivity': tab_cells(),
              'ssl_bands': tab_ssl_bands(t)}
    for name, tex in tables.items():
        (OUT / 'tables' / f'{name}.tex').write_text(tex + '\n', encoding='utf-8')
        print(f'--- {name}.tex\n{tex}\n')
    fig_split_maps(meta)
    fig_bands(t)
    print(st.round(2).to_string())


if __name__ == '__main__':
    main()
