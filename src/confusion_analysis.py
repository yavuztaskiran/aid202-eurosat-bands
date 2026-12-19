"""Which class confusions do the extra bands (and SSL4EO pretraining) remove?

Confusion counts are summed over the 5 seeds on the test set. Pair error = images of either class
predicted as the other, as % of both classes' test images.

Usage (from the project root):  .venv\\Scripts\\python src\\confusion_analysis.py
Output: results/confusion_matrices.csv, results/confusion_pairs.csv,
        report/final/figures/confusion_change_spatial.{pdf,png}
"""

from itertools import combinations

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import eurosat_data as ed
import evaluation as ev
from make_report_figures import SHORT

K = len(ed.CLASSES)
SCHEMES = ('random', 'spatial')
MODELS = {'RF': (('rf', 'RGB'), ('rf', 'All13')),
          'ResNet scratch': (('resnet18_ep80', 'RGB'), ('resnet18_ep80', 'All13')),
          'ResNet SSL4EO': (('ssl4eo_rgb_moco', 'RGB'), ('ssl4eo_all_moco', 'All13'))}
FIG = ed.PROJECT_ROOT / 'report' / 'final' / 'figures'
CMAP = LinearSegmentedColormap.from_list('change', ['#1f5fa8', '#f4f4f4', '#c0471b'])


def confusion(model, scheme, bands):
    cm = np.zeros((K, K))
    for s in range(5):
        p = ev.load_predictions(ev.prediction_path(model, scheme, bands, s, 'test'))
        cm += np.bincount(p.y_true * K + p.y_pred, minlength=K * K).reshape(K, K)
    return cm


def pair_error(cm):
    n = cm.sum(1)
    return {(ed.CLASSES[i], ed.CLASSES[j]): 100 * (cm[i, j] + cm[j, i]) / (n[i] + n[j])
            for i, j in combinations(range(K), 2)}


def main():
    mats, pairs, rates = [], [], {}
    for name, ((m_rgb, b_rgb), (m_all, b_all)) in MODELS.items():
        for scheme in SCHEMES:
            cms = {'RGB': confusion(m_rgb, scheme, b_rgb), 'All13': confusion(m_all, scheme, b_all)}
            for cond, cm in cms.items():
                rate = 100 * cm / cm.sum(1, keepdims=True)
                rates[(name, scheme, cond)] = rate
                mats += [{'model': name, 'scheme': scheme, 'bands': cond, 'true': ed.CLASSES[i],
                          'pred': ed.CLASSES[j], 'count': cm[i, j], 'pct_of_true': rate[i, j]}
                         for i in range(K) for j in range(K)]
            e_rgb, e_all = pair_error(cms['RGB']), pair_error(cms['All13'])
            pairs += [{'model': name, 'scheme': scheme, 'class_a': a, 'class_b': b, 'err_RGB': e_rgb[(a, b)],
                       'err_All13': e_all[(a, b)], 'change': e_all[(a, b)] - e_rgb[(a, b)]} for a, b in e_rgb]
    pd.DataFrame(mats).round(3).to_csv(ed.RESULTS / 'confusion_matrices.csv', index=False)
    pairs = pd.DataFrame(pairs).round(3)
    pairs.to_csv(ed.RESULTS / 'confusion_pairs.csv', index=False)

    pd.set_option('display.width', 200)
    for (name, scheme), g in pairs.groupby(['model', 'scheme'], sort=False):
        top = g.nlargest(5, 'err_RGB')
        print(f'\n{name} / {scheme}: total pair error RGB {g.err_RGB.sum():.1f}, All13 {g.err_All13.sum():.1f}')
        print(top[['class_a', 'class_b', 'err_RGB', 'err_All13', 'change']].round(2).to_string(index=False))

    plt.rcParams.update({'font.size': 6.5, 'pdf.fonttype': 42})
    labels = [SHORT[c] for c in ed.CLASSES]
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.55), sharey=True)
    lim = max(np.abs(rates[(n, 'spatial', 'All13')] - rates[(n, 'spatial', 'RGB')])[~np.eye(K, dtype=bool)].max()
              for n in MODELS)
    for ax, name in zip(axes, MODELS):
        d = rates[(name, 'spatial', 'All13')] - rates[(name, 'spatial', 'RGB')]
        np.fill_diagonal(d, np.nan)
        im = ax.imshow(d, cmap=CMAP, vmin=-lim, vmax=lim)
        for i in range(K):
            for j in range(K):
                if i != j and abs(d[i, j]) >= 1:
                    ax.text(j, i, f'{d[i, j]:+.0f}', ha='center', va='center', fontsize=5, color='#222222')
        ax.set_title(name, fontsize=7, loc='left', pad=3)
        ax.set_xticks(range(K), labels, rotation=90)
        ax.set_yticks(range(K), labels)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel('Predicted')
    axes[0].set_ylabel('True')
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.015)
    cb.set_label('All13 − RGB (% of true class)')
    cb.outline.set_visible(False)
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(FIG / f'confusion_change_spatial.{ext}', dpi=250, bbox_inches='tight')


if __name__ == '__main__':
    main()
