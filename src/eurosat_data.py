"""Shared EuroSAT utilities: band sets, split lists and per-image metadata.

All band conditions are drawn from the same 13-band GeoTIFFs, selected by band
*name* (TorchGeo's band order puts B8A last, so indices are error-prone).
"""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as warp_transform

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / 'data' / 'eurosat'
RESULTS = PROJECT_ROOT / 'results'
METADATA_CSV = RESULTS / 'eurosat_metadata.csv'

# Same nesting TorchGeo uses inside EuroSATallBands.zip
IMAGE_DIR = DATA_ROOT / 'ds' / 'images' / 'remote_sensing' / 'otherDatasets' / 'sentinel_2' / 'tif'

# TorchGeo / ImageFolder class order (sorted folder names) -> label index
CLASSES = (
    'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
    'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake',
)

ALL_BANDS = ('B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07',
             'B08', 'B09', 'B10', 'B11', 'B12', 'B8A')

# The four band conditions of the study
BAND_SETS = {
    'RGB': ('B04', 'B03', 'B02'),
    'RGB+NIR': ('B04', 'B03', 'B02', 'B08'),
    'RGB+NIR+SWIR': ('B04', 'B03', 'B02', 'B08', 'B11', 'B12'),
    'All13': ALL_BANDS,
}

SPLIT_FILES = {
    'random': {s: f'eurosat-{s}.txt' for s in ('train', 'val', 'test')},
    'spatial': {s: f'eurosat-spatial-{s}.txt' for s in ('train', 'val', 'test')},
}


def read_split_lists(root: Path = DATA_ROOT) -> dict[str, dict[str, str]]:
    """Return {scheme: {tif_basename: split}} from TorchGeo's split files."""
    out: dict[str, dict[str, str]] = {}
    for scheme, files in SPLIT_FILES.items():
        mapping: dict[str, str] = {}
        for split, fname in files.items():
            with open(root / fname) as f:
                for line in f:
                    name = line.strip().replace('.jpg', '.tif')
                    if name:
                        if name in mapping:
                            raise ValueError(f'{name} appears twice in {scheme} split')
                        mapping[name] = split
        out[scheme] = mapping
    return out


def build_metadata(root: Path = DATA_ROOT, image_dir: Path = IMAGE_DIR) -> pd.DataFrame:
    """One row per image: class, label, centre coordinates (lon/lat) and both splits.

    Centre coordinates come from each GeoTIFF's georeferencing (UTM), reprojected
    to WGS84 per CRS group.
    """
    rows = []
    for label, cls in enumerate(CLASSES):
        for fname in sorted(os.listdir(image_dir / cls)):
            if not fname.endswith('.tif'):
                continue
            with rasterio.open(image_dir / cls / fname) as src:
                b = src.bounds
                rows.append({
                    'filename': fname,
                    'class': cls,
                    'label': label,
                    'crs': src.crs.to_string(),
                    'x': (b.left + b.right) / 2,
                    'y': (b.bottom + b.top) / 2,
                    'width': src.width,
                    'height': src.height,
                })
    df = pd.DataFrame(rows)

    # Reproject centres to lon/lat, grouped by source CRS
    df['lon'] = np.nan
    df['lat'] = np.nan
    for crs, idx in df.groupby('crs').groups.items():
        lon, lat = warp_transform(crs, 'EPSG:4326', df.loc[idx, 'x'].tolist(), df.loc[idx, 'y'].tolist())
        df.loc[idx, 'lon'] = lon
        df.loc[idx, 'lat'] = lat

    splits = read_split_lists(root)
    for scheme, mapping in splits.items():
        df[f'split_{scheme}'] = df['filename'].map(mapping)
    return df


IMAGE_CACHE = PROJECT_ROOT / 'data' / 'eurosat_13band_uint16.npy'


def build_image_cache(meta: pd.DataFrame, path: Path = IMAGE_CACHE, n_threads: int = 16) -> None:
    """Read every GeoTIFF once and store all images as one (N, 13, 64, 64) uint16 array.

    Row i of the array is row i of `meta` (metadata order), bands in ALL_BANDS order.
    """
    from concurrent.futures import ThreadPoolExecutor

    files = [IMAGE_DIR / c / f for c, f in zip(meta['class'], meta['filename'])]
    tmp = path.with_suffix('.tmp.npy')
    arr = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.uint16, shape=(len(files), len(ALL_BANDS), 64, 64))

    def read(i: int) -> None:
        with rasterio.open(files[i]) as src:
            arr[i] = src.read()

    with ThreadPoolExecutor(n_threads) as ex:
        for k, _ in enumerate(ex.map(read, range(len(files)))):
            if k % 3000 == 0:
                print(f'  {k}/{len(files)}', flush=True)
    arr.flush()
    del arr
    os.replace(tmp, path)


def load_images(bands=ALL_BANDS, mmap: bool = False) -> np.ndarray:
    """All images in metadata order, restricted to `bands` (selected by name)."""
    arr = np.load(IMAGE_CACHE, mmap_mode='r' if mmap else None)
    idx = [ALL_BANDS.index(b) for b in bands]
    return arr if list(idx) == list(range(len(ALL_BANDS))) else arr[:, idx]


def load_metadata(rebuild: bool = False) -> pd.DataFrame:
    """Load the cached metadata table, building it on first use."""
    if METADATA_CSV.exists() and not rebuild:
        df = pd.read_csv(METADATA_CSV)
    else:
        df = build_metadata()
        METADATA_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(METADATA_CSV, index=False)
    for path in sorted(RESULTS.glob('split_block*.csv')):
        if not path.stem.endswith('_balance'):
            df = df.merge(pd.read_csv(path), on='filename', how='left', validate='one_to_one')
    return df
