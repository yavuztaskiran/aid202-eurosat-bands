"""Fine-tune SSL4EO-S12 MoCo ResNet-18 weights (TorchGeo) on EuroSAT MS.

Conditions: SENTINEL2_ALL_MOCO for all four band sets (conv1 restricted to the bands used) and
SENTINEL2_RGB_MOCO for RGB. Full fine-tuning with a new 10-class head, inputs scaled as in pretraining
(per band, mean +- 2 std of the training set to [0, 1]). LR and input size chosen on validation (seed 0),
then 5 seeds. Training loop, augmentation and checkpoint selection are those of train_resnet.py.

Usage (from the project root):  .venv\\Scripts\\python src\\finetune_ssl4eo.py
"""

import json

import pandas as pd
import timm
from torchgeo.models import ResNet18_Weights

import eurosat_data as ed
import train_resnet as tr
from run_resnet_experiments import make_args
from run_resnet_long import copy_run

EPOCHS = 40
LRS = [1e-4, 3e-4, 1e-3]
SIZES = [64, 112]
SCHEMES = ['random', 'spatial']
SEEDS = range(5)
INITS = {'all_moco': ResNet18_Weights.SENTINEL2_ALL_MOCO, 'rgb_moco': ResNet18_Weights.SENTINEL2_RGB_MOCO}
CONDITIONS = [('all_moco', b) for b in ed.BAND_SETS] + [('rgb_moco', 'RGB')]
SSL_ORDER = ('B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B09', 'B10', 'B11', 'B12')
OUT = ed.RESULTS / 'resnet'


def ssl_band_name(b: str) -> str:
    return 'B8A' if b.upper() == 'B8A' else f'B{int(b[1:]):02d}'


def band_order(bands: str) -> tuple:
    return SSL_ORDER if bands == 'All13' else tuple(ed.BAND_SETS[bands])


def model_builder(init: str):
    weights = INITS[init]
    pre_bands = [ssl_band_name(b) for b in weights.meta['bands']]

    def build(band_names):
        sd = weights.get_state_dict(progress=False)
        sd['conv1.weight'] = sd['conv1.weight'][:, [pre_bands.index(b) for b in band_names]]
        model = timm.create_model('resnet18', pretrained=False, in_chans=len(band_names), num_classes=len(ed.CLASSES))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert set(missing) == {'fc.weight', 'fc.bias'} and not unexpected, (missing, unexpected)
        return model

    return build


def grid_name(init: str, size: int, lr: float) -> str:
    return f'ssl4eo_{init}_s{size}_lr{lr:g}'


def args_for(model_name: str, init: str, size: int, lr: float):
    args = make_args(model_name, lr)
    args.epochs, args.size, args.norm, args.init = EPOCHS, size, 'ssl4eo', init
    return args


def train(init, scheme, bands, seed, model_name, size, lr, meta):
    return tr.run(scheme, bands, seed, args_for(model_name, init, size, lr), meta,
                  band_names=band_order(bands), build_model=model_builder(init))


def main():
    meta = ed.load_metadata()
    pd.set_option('display.width', 200)

    print(f'=== Stage 1: LR x size grid (seed 0, {EPOCHS} epochs) ===', flush=True)
    rows = []
    for size in SIZES:
        for lr in LRS:
            for init, bands in CONDITIONS:
                for scheme in SCHEMES:
                    rec = train(init, scheme, bands, 0, grid_name(init, size, lr), size, lr, meta)
                    rows.append({'init': init, 'scheme': scheme, 'bands': bands, 'size': size, 'lr': lr,
                                 'best_epoch': rec['best_epoch'], 'val_macro_f1': rec['metrics']['val']['macro_f1']})
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / 'grid_val_ssl4eo.csv', index=False)
    best = grid.loc[grid.groupby(['init', 'scheme', 'bands'], sort=False).val_macro_f1.idxmax()]
    best.to_csv(OUT / 'selected_ssl4eo.csv', index=False)
    print(grid.pivot_table(index=['init', 'scheme', 'bands'], columns=['size', 'lr'], values='val_macro_f1',
                           sort=False).round(4))
    print('selected:\n', best.to_string(index=False), flush=True)

    print('=== Stage 2: final runs (5 seeds) ===', flush=True)
    for seed in SEEDS:
        for _, b in best.iterrows():
            final = f'ssl4eo_{b.init}'
            if seed == 0:
                copy_run(grid_name(b.init, int(b['size']), float(b.lr)), final, b.scheme, b.bands, 0)
            else:
                train(b.init, b.scheme, b.bands, seed, final, int(b['size']), float(b.lr), meta)

    recs = [json.loads(p.read_text()) for init in INITS for p in sorted((OUT / f'ssl4eo_{init}').glob('*.json'))]
    res = pd.DataFrame([{'model': r['model'], 'scheme': r['scheme'], 'bands': r['bands'], 'seed': r['seed'],
                         'lr': r['config']['lr'], 'size': r['config']['size'], 'best_epoch': r['best_epoch'],
                         'split': s, **m} for r in recs for s, m in r['metrics'].items()])
    res.to_csv(ed.RESULTS / 'ssl4eo_metrics.csv', index=False)
    summary = (res[res.split == 'test'].groupby(['model', 'scheme', 'bands'], sort=False)[['macro_f1', 'accuracy']]
               .agg(['mean', 'std']) * 100).round(2)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
