"""Write the LaTeX tables of the report straight from the result CSVs, so every number in the
report matches the code output. Output: report/interim/tables/*.tex

Usage (from the project root):  .venv\\Scripts\\python src\\make_report_tables.py
"""

import pandas as pd

import eurosat_data as ed

OUT = ed.PROJECT_ROOT / 'report' / 'interim' / 'tables'
R = ed.RESULTS
BANDS = list(ed.BAND_SETS)
BAND_TEX = {'RGB': 'RGB', 'RGB+NIR': '+NIR', 'RGB+NIR+SWIR': '+NIR+SWIR', 'All13': 'All 13'}
MODELS = {'rf': 'RF', 'resnet18': 'ResNet-18'}
SHORT = {'AnnualCrop': 'Annual crop', 'Forest': 'Forest', 'HerbaceousVegetation': 'Herb. veg.', 'Highway': 'Highway',
         'Industrial': 'Industrial', 'Pasture': 'Pasture', 'PermanentCrop': 'Perm. crop', 'Residential': 'Residential',
         'River': 'River', 'SeaLake': 'Sea/lake'}


def sg(v: float) -> str:
    """Signed number with a proper minus sign; no '-0.0'."""
    s = f'{v:+.1f}'
    return '0.0' if s in ('+0.0', '-0.0') else s.replace('-', '$-$')


def test_metrics() -> pd.DataFrame:
    rf = pd.read_csv(R / 'rf_metrics.csv').assign(model='rf')
    rn = pd.read_csv(R / 'resnet18_metrics.csv').assign(model='resnet18')
    return pd.concat([rf, rn])[lambda d: d.split == 'test']


def main_results(t: pd.DataFrame) -> str:
    g = t.groupby(['model', 'scheme', 'bands'])[['macro_f1', 'accuracy']].agg(['mean', 'std']) * 100
    lines = [r'\begin{tabular}{lcccc}', r'\toprule',
             r' & \multicolumn{2}{c}{RF} & \multicolumn{2}{c}{ResNet-18} \\',
             r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
             r'Bands & Random & Spatial & Random & Spatial \\', r'\midrule']
    for b in BANDS:
        cells = [f"{g.loc[(m, s, b), ('macro_f1', 'mean')]:.1f}\\,$\\pm$\\,{g.loc[(m, s, b), ('macro_f1', 'std')]:.1f}"
                 for m in MODELS for s in ('random', 'spatial')]
        lines.append(f"{BAND_TEX[b]} & " + ' & '.join(cells) + r' \\')
    lines.append(r'\midrule')
    for b in ('RGB', 'All13'):
        cells = [f"{g.loc[(m, s, b), ('accuracy', 'mean')]:.1f}" for m in MODELS for s in ('random', 'spatial')]
        lines.append(f"Acc., {BAND_TEX[b]} & " + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


def gains() -> str:
    bs = pd.concat([pd.read_csv(R / f'bootstrap_{m}.csv') for m in MODELS])
    bal = pd.read_csv(R / 'class_balanced_test.csv')
    bs = bs.set_index(['model', 'quantity', 'scheme', 'bands'])
    bal = bal.set_index(['model', 'quantity', 'scheme', 'bands'])

    def ci(key):
        r = bs.loc[key]
        return f"{sg(r.estimate)} [{sg(r.ci_low)}, {sg(r.ci_high)}]"

    lines = [r'\begin{tabular}{llcccc}', r'\toprule',
             r'Model & Bands & $\Delta_{\text{random}}$ & $\Delta_{\text{spatial}}$ & '
             r'$\Delta_{\text{spatial}}-\Delta_{\text{random}}$ & Class-balanced test \\', r'\midrule']
    for m, mname in MODELS.items():
        for k, b in enumerate(BANDS[1:]):
            d = ('gain_spatial_minus_random', 'spatial-random', b)
            cb = bal.loc[(m,) + d]
            row = [mname if k == 0 else '', BAND_TEX[b],
                   ci((m, 'gain_vs_RGB', 'random', b)), ci((m, 'gain_vs_RGB', 'spatial', b)), ci((m,) + d),
                   f"{sg(cb.balanced_mean)} [{sg(cb['balanced_q2.5'])}, {sg(cb['balanced_q97.5'])}]"]
            lines.append(' & '.join(row) + r' \\')
        if m != list(MODELS)[-1]:
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


def per_class(t: pd.DataFrame) -> str:
    """Per-class F1 gain contributed by each band group (mean over seeds, pp)."""
    f1 = t.groupby(['model', 'scheme', 'bands'])[[f'f1_{c}' for c in ed.CLASSES]].mean() * 100
    steps = [('RGB+NIR', 'RGB', 'NIR'), ('RGB+NIR+SWIR', 'RGB+NIR', 'SWIR'), ('All13', 'RGB+NIR+SWIR', 'rest')]
    cols = [(m, s) for m in MODELS for s in ('random', 'spatial')]
    lines = [r'\begin{tabular}{l' + 'rrr' * len(cols) + '}', r'\toprule',
             ' & ' + ' & '.join(f"\\multicolumn{{3}}{{c}}{{{MODELS[m]}, {s}}}" for m, s in cols) + r' \\',
             ''.join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(cols))),
             'Class & ' + ' & '.join(name for _ in cols for _, _, name in steps) + r' \\', r'\midrule']
    for c in ed.CLASSES:
        cells = []
        for m, s in cols:
            for hi, lo, _ in steps:
                v = f1.loc[(m, s, hi), f'f1_{c}'] - f1.loc[(m, s, lo), f'f1_{c}']
                txt = sg(v)
                cells.append(f"\\textbf{{{txt}}}" if abs(v) >= 5 else txt)
        lines.append(f"{SHORT[c]} & " + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


def shift() -> str:
    dec = pd.read_csv(R / 'prior_shift_gap_decomposition.csv').set_index(['metric', 'model', 'bands'])
    bal = pd.read_csv(R / 'class_balanced_test.csv').set_index(['model', 'quantity', 'scheme', 'bands'])
    lines = [r'\begin{tabular}{llccc}', r'\toprule',
             r'Model & Bands & Gap & Gap, balanced test & Prior share (acc.) \\', r'\midrule']
    for m, mname in MODELS.items():
        for k, b in enumerate(('RGB', 'All13')):
            gap = dec.loc[('macro_f1', m, b), 'gap original (pp)']
            gap_bal = (bal.loc[(m, 'macro_f1', 'random', b), 'balanced_mean']
                       - bal.loc[(m, 'macro_f1', 'spatial', b), 'balanced_mean'])
            share = dec.loc[('accuracy', m, b), 'share explained by label shift (%)']
            lines.append(f"{mname if k == 0 else ''} & {BAND_TEX[b]} & {gap:.1f} & {gap_bal:.1f} & {share:.0f}\\% \\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = test_metrics()
    for name, tex in {'main_results': main_results(t), 'gains': gains(),
                      'per_class_gain': per_class(t), 'shift': shift()}.items():
        (OUT / f'{name}.tex').write_text(tex + '\n', encoding='utf-8')
        print(f'--- {name}.tex\n{tex}\n')


if __name__ == '__main__':
    main()
