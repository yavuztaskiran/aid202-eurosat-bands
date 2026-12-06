"""One-off: cache all EuroSAT MS images as a single uint16 .npy (metadata order).

Usage (from the project root):  .venv\\Scripts\\python src\\build_cache.py
"""

import time

import numpy as np

import eurosat_data as ed

if __name__ == '__main__':
    t0 = time.time()
    meta = ed.load_metadata()
    if ed.IMAGE_CACHE.exists():
        print('cache already exists:', ed.IMAGE_CACHE)
    else:
        print(f'reading {len(meta)} GeoTIFFs ...', flush=True)
        ed.build_image_cache(meta)
    x = ed.load_images(mmap=True)
    print('shape', x.shape, x.dtype, f'| {ed.IMAGE_CACHE.stat().st_size / 1e9:.2f} GB')

    # Per-band means over a sample, as a band-order sanity check (B10 cirrus should be tiny)
    sample = np.asarray(x[::50], dtype=np.float64)
    means = sample.mean(axis=(0, 2, 3))
    print('band means:', dict(zip(ed.ALL_BANDS, means.round(0))))
    print(f'done in {time.time() - t0:.0f} s')
