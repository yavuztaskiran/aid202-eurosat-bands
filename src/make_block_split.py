"""Class-balanced geographic block split ('block').

Images are grouped into 1 x 1 degree cells; whole cells go to train/val/test (60/20/20 of images) so that
every subset has (nearly) the overall class distribution. Random assignments are scored by the largest
deviation (pp) of any class share or subset size from its target; the best one is refined by moving
single cells while the score improves.

Usage (from the project root):  .venv\\Scripts\\python src\\make_block_split.py [--seed 1]
Output: results/split_<name>.csv (filename, split_<name>), results/split_<name>_balance.csv,
        name = 'block' for seed 0, 'block_s<seed>' otherwise
"""

import argparse

import numpy as np
import pandas as pd

import eurosat_data as ed

CELL_DEG = 1.0
TARGET = np.array([0.6, 0.2, 0.2])
SUBSETS = np.array(['train', 'val', 'test'])
N_RANDOM = 20000


def score(counts, total, overall):
    size = counts.sum(1)
    share = counts / size[:, None]
    return 100 * max(np.abs(share - overall).max(), np.abs(size / total - TARGET).max())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    seed = p.parse_args().seed
    name = 'block' if seed == 0 else f'block_s{seed}'
    meta = ed.load_metadata()
    cell = np.floor(meta.lon / CELL_DEG).astype(int).astype(str) + '_' + np.floor(meta.lat / CELL_DEG).astype(int).astype(str)
    cells, inv = np.unique(cell, return_inverse=True)
    B = np.zeros((len(cells), len(ed.CLASSES)))
    np.add.at(B, (inv, meta.label.to_numpy()), 1)
    total, overall = B.sum(), B.sum(0) / B.sum()

    rng = np.random.default_rng(seed)
    best, best_s = None, np.inf
    for _ in range(N_RANDOM):
        a = rng.choice(3, len(cells), p=TARGET)
        counts = np.stack([B[a == k].sum(0) for k in range(3)])
        s = score(counts, total, overall)
        if s < best_s:
            best, best_s = a, s
    print(f'best random assignment: {best_s:.2f} pp')

    a = best.copy()
    counts = np.stack([B[a == k].sum(0) for k in range(3)])
    improved = True
    while improved:
        improved = False
        for i in rng.permutation(len(cells)):
            for k in range(3):
                if k == a[i]:
                    continue
                c = counts.copy()
                c[a[i]] -= B[i]
                c[k] += B[i]
                s = score(c, total, overall)
                if s < best_s - 1e-9:
                    a[i], counts, best_s, improved = k, c, s, True
                    break
    print(f'after refinement: {best_s:.2f} pp')

    split = SUBSETS[a[inv]]
    pd.DataFrame({'filename': meta.filename, f'split_{name}': split}).to_csv(ed.RESULTS / f'split_{name}.csv', index=False)
    shares = pd.crosstab(meta['class'], split, normalize='columns')[SUBSETS] * 100
    shares['overall'] = overall * 100
    shares.loc['n_images'] = list(counts.sum(1)) + [total]
    shares.loc['n_cells'] = [(a == k).sum() for k in range(3)] + [len(cells)]
    shares.round(2).to_csv(ed.RESULTS / f'split_{name}_balance.csv')
    print(shares.round(2).to_string())


if __name__ == '__main__':
    main()
