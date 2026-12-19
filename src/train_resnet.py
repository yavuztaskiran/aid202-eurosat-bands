"""Train ResNet-18 from scratch on EuroSAT MS for given split(s), band condition(s) and seed(s).

The whole split lives on the GPU (no DataLoader workers, so no Windows multiprocessing issues).
The training recipe is identical for every band condition; only `in_chans` changes.

Usage (from the project root), e.g.:
    .venv\\Scripts\\python src\\train_resnet.py --schemes random --bands RGB All13 --seeds 0 --model-name resnet18_trial
Finished runs (their JSON exists) are skipped, so an interrupted queue can simply be restarted.
"""

from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

import eurosat_data as ed
import evaluation as ev

DEV = torch.device('cuda')
CKPT_DIR = ed.PROJECT_ROOT / 'data' / 'checkpoints'


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random horizontal/vertical flips and 90-degree rotations, per sample (on GPU)."""
    n = x.shape[0]
    hflip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(hflip[:, None, None, None], x.flip(3), x)
    vflip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(vflip[:, None, None, None], x.flip(2), x)
    k = torch.randint(0, 2, (n,), device=x.device).bool()  # rot90 by 0/90 (+ flips gives all 8 symmetries)
    return torch.where(k[:, None, None, None], x.rot90(1, dims=(2, 3)), x)


def resize(x: torch.Tensor, size: int) -> torch.Tensor:
    if size == x.shape[-1]:
        return x
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


@torch.no_grad()
def predict(model, x: torch.Tensor, bs: int = 1024, size: int = 64) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out.append(model(resize(x[i:i + bs], size).contiguous(memory_format=torch.channels_last)).float())
    return torch.cat(out)


def run(scheme: str, bands: str, seed: int, args, meta: pd.DataFrame, band_names=None, build_model=None) -> dict:
    """`band_names` overrides the band order; `build_model(band_names)` replaces the random-init ResNet-18.
    Optional args: size (input resolution, default 64), norm ('zscore' or 'ssl4eo': mean +- 2 std to [0, 1])."""
    tag = f'{scheme}_{bands}_seed{seed}'
    out_json = ed.RESULTS / 'resnet' / args.model_name / f'{tag}.json'
    if out_json.exists():
        print(f'[skip] {tag} already done')
        return json.loads(out_json.read_text())
    out_json.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True

    band_names = tuple(band_names or ed.BAND_SETS[bands])
    size = getattr(args, 'size', 64)
    norm = getattr(args, 'norm', 'zscore')
    imgs = ed.load_images(band_names)  # (N, C, 64, 64) uint16, metadata order
    y_all = meta['label'].to_numpy()
    idx = {s: np.flatnonzero(meta[f'split_{scheme}'].to_numpy() == s) for s in ('train', 'val', 'test')}

    # Per-band normalisation from the TRAINING set only
    tr = imgs[idx['train']].astype(np.float32)
    mean = tr.mean(axis=(0, 2, 3), keepdims=True)
    std = tr.std(axis=(0, 2, 3), keepdims=True)
    del tr
    lo, scale = (mean, std) if norm == 'zscore' else (mean - 2 * std, 4 * std)

    def to_gpu(s):
        x = (imgs[idx[s]].astype(np.float32) - lo) / scale
        if norm == 'ssl4eo':
            x = np.clip(x, 0, 1)
        return torch.from_numpy(x).to(DEV, dtype=torch.bfloat16), torch.from_numpy(y_all[idx[s]]).to(DEV)

    x_tr, y_tr = to_gpu('train')
    x_va, y_va = to_gpu('val')
    x_te, y_te = to_gpu('test')
    del imgs

    if build_model is None:
        model = timm.create_model('resnet18', pretrained=False, in_chans=len(band_names), num_classes=len(ed.CLASSES))
    else:
        model = build_model(band_names)
    model = model.to(DEV, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = int(np.ceil(len(x_tr) / args.batch_size))
    total = steps_per_epoch * args.epochs
    warm = steps_per_epoch * args.warmup_epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))

    history, best_f1, best_state, best_epoch = [], -1.0, None, -1
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(x_tr), device=DEV)
        loss_sum = 0.0
        for i in range(0, len(x_tr), args.batch_size):
            b = perm[i:i + args.batch_size]
            xb = resize(augment(x_tr[b]), size).contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = F.cross_entropy(model(xb), y_tr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(b)
        logits = predict(model, x_va, size=size)
        val_loss = F.cross_entropy(logits, y_va).item()
        pred = logits.argmax(1).cpu().numpy()
        yv = y_va.cpu().numpy()
        val_f1 = f1_score(yv, pred, average='macro')
        history.append({'epoch': epoch, 'train_loss': loss_sum / len(x_tr), 'val_loss': val_loss,
                        'val_acc': float((pred == yv).mean()), 'val_macro_f1': val_f1,
                        'lr': sched.get_last_lr()[0], 'sec': time.time() - t0})
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            h = history[-1]
            print(f'  {tag} ep {epoch:3d} | train {h["train_loss"]:.3f} | val loss {val_loss:.3f} '
                  f'f1 {val_f1:.4f} | best {best_f1:.4f}@{best_epoch} | {h["sec"]:.1f}s', flush=True)

    # Evaluate the checkpoint with the best validation Macro-F1
    model.load_state_dict(best_state)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': best_state, 'mean': torch.from_numpy(mean.ravel()),
                'std': torch.from_numpy(std.ravel()), 'bands': list(band_names), 'norm': norm, 'size': size},
               CKPT_DIR / f'{args.model_name}_{tag}.pt')
    config_keys = ('epochs', 'lr', 'wd', 'batch_size', 'warmup_epochs', 'size', 'norm', 'init')
    record = {'model': args.model_name, 'scheme': scheme, 'bands': bands, 'seed': seed,
              'best_epoch': best_epoch, 'train_minutes': (time.time() - t_start) / 60,
              'config': {k: getattr(args, k) for k in config_keys if hasattr(args, k)},
              'band_order': list(band_names), 'metrics': {}}
    for split, (x, yy) in {'val': (x_va, y_va), 'test': (x_te, y_te)}.items():
        proba = torch.softmax(predict(model, x, size=size), 1).cpu().numpy()
        yt = yy.cpu().numpy()
        ev.save_predictions(ev.prediction_path(args.model_name, scheme, bands, seed, split),
                            meta['filename'].to_numpy()[idx[split]], yt, proba)
        record['metrics'][split] = ev.compute_metrics(yt, proba.argmax(1))
    pd.DataFrame(history).to_csv(out_json.with_suffix('.history.csv'), index=False)
    out_json.write_text(json.dumps(record, indent=1))
    m = record['metrics']['test']
    print(f'[done] {tag}: best epoch {best_epoch}, test macro-F1 {m["macro_f1"]:.4f}, '
          f'acc {m["accuracy"]:.4f}, {record["train_minutes"]:.1f} min', flush=True)
    del x_tr, x_va, x_te, model, opt
    torch.cuda.empty_cache()
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--schemes', nargs='+', default=['random', 'spatial'])
    p.add_argument('--bands', nargs='+', default=list(ed.BAND_SETS))
    p.add_argument('--seeds', nargs='+', type=int, default=[0])
    p.add_argument('--model-name', default='resnet18')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--wd', type=float, default=0.05)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--warmup-epochs', type=int, default=2)
    args = p.parse_args()

    meta = ed.load_metadata()
    print(f'GPU: {torch.cuda.get_device_name(0)} | runs: {len(args.schemes) * len(args.bands) * len(args.seeds)}', flush=True)
    for seed in args.seeds:
        for scheme in args.schemes:
            for bands in args.bands:
                run(scheme, bands, seed, args, meta)


if __name__ == '__main__':
    main()
