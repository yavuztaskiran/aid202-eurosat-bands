"""Report-sized figures (one column of the two-column template, 3.25 in wide), drawn from the
result CSVs. Output: report/interim/figures/*.pdf

Usage (from the project root):  .venv\\Scripts\\python src\\make_report_figures.py
"""

import matplotlib

matplotlib.use('Agg')  # file output only, no GUI window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import eurosat_data as ed

OUT = ed.PROJECT_ROOT / 'report' / 'interim' / 'figures'
COLUMN_IN = 3.25
SUBSET_COLORS = {'train': '#257de0', 'val': '#f47230', 'test': '#00b894'}
SHORT = {'AnnualCrop': 'Annual crop', 'Forest': 'Forest', 'HerbaceousVegetation': 'Herb. veg.',
         'Highway': 'Highway', 'Industrial': 'Industrial', 'Pasture': 'Pasture', 'PermanentCrop': 'Perm. crop',
         'Residential': 'Residential', 'River': 'River', 'SeaLake': 'Sea/lake'}

plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#9c9c9c', 'axes.labelcolor': '#333333', 'xtick.color': '#555555',
                     'ytick.color': '#555555', 'pdf.fonttype': 42})


def class_distribution():
    shares = pd.read_csv(ed.RESULTS / 'class_shares_pct.csv', header=[0, 1], index_col=0)
    classes = list(ed.CLASSES)
    y = np.arange(len(classes))
    h = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN_IN, 2.9), sharey=True)
    for ax, scheme, title in zip(axes, ('random', 'spatial'), ('Random split', 'Spatial split')):
        for k, subset in enumerate(('train', 'val', 'test')):
            ax.barh(y + (k - 1) * h, shares.loc[classes, (scheme, subset)], height=h * 0.92,
                    color=SUBSET_COLORS[subset], label=subset)
        ax.set_title(title, fontsize=7.5, loc='left', color='#222222', pad=3)
        ax.set_xlim(0, 25)
        ax.set_xticks([0, 10, 20])
        ax.grid(axis='x', color='#eeeeee', linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_xlabel('Share of subset (%)')
        ax.tick_params(length=2)
    axes[0].set_yticks(y, [SHORT[c] for c in classes])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.58, 1.02),
               handlelength=1.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.6)
    fig.savefig(OUT / 'class_distribution_column.pdf', bbox_inches='tight')
    fig.savefig(OUT / 'class_distribution_column.png', dpi=250, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    class_distribution()
    print('written to', OUT)
