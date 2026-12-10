#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_client_batch(dataset_dir: Path, client_id: int, batch_size: int):
    p = dataset_dir / 'clients' / f'client_{client_id:05d}' / 'train.npz'
    arr = np.load(p)
    x = arr['x'].astype(np.float32)
    y = arr['y'].astype(np.int64)
    x = x.reshape(x.shape[0], -1)
    batch = min(batch_size, x.shape[0])
    return x[:batch], y[:batch]


def build_tiny_mlp(in_dim: int, hidden_dim: int, out_dim: int, seed: int):
    rng = np.random.RandomState(seed)
    scale1 = np.sqrt(2.0 / max(in_dim, 1))
    scale2 = np.sqrt(2.0 / max(hidden_dim, 1))
    w1 = (rng.randn(in_dim, hidden_dim) * scale1).astype(np.float32)
    b1 = np.zeros(hidden_dim, dtype=np.float32)
    w2 = (rng.randn(hidden_dim, out_dim) * scale2).astype(np.float32)
    b2 = np.zeros(out_dim, dtype=np.float32)
    return w1, b1, w2, b2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset-dir', default='datasets/fed_maternal_health_4c')
    ap.add_argument('--client-id', type=int, default=0)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--hidden-dim', type=int, default=32)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    x, y = load_client_batch(dataset_dir, args.client_id, args.batch_size)
    in_dim = int(x.shape[1])
    out_dim = int(np.max(y)) + 1
    w1, b1, w2, b2 = build_tiny_mlp(in_dim, args.hidden_dim, out_dim, args.seed)

    np.savez(out_dir / 'input_batch.npz', x=x, y=y)
    np.savez(out_dir / 'model_init.npz', w1=w1, b1=b1, w2=w2, b2=b2)
    meta = {
        'dataset': dataset_dir.name,
        'client_id': int(args.client_id),
        'batch_size': int(x.shape[0]),
        'input_dim': in_dim,
        'hidden_dim': int(args.hidden_dim),
        'num_classes': out_dim,
        'seed': int(args.seed),
        'model_name': 'AndroidTinyMLP',
        'note': 'Consumer-side Android edge feasibility asset pack',
    }
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    print(out_dir)


if __name__ == '__main__':
    main()
