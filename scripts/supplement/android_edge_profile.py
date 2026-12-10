#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import tracemalloc
from pathlib import Path

import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.clip(np.sum(e, axis=1, keepdims=True), 1e-12, None)


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    out = np.zeros((y.shape[0], num_classes), dtype=np.float32)
    out[np.arange(y.shape[0]), y] = 1.0
    return out


def quantize(arr: np.ndarray, scale: int = 1024) -> np.ndarray:
    return np.round(arr.astype(np.float64) * scale).astype(np.int64)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def rss_mb() -> float:
    status = Path('/proc/self/status')
    if status.exists():
        for line in status.read_text(errors='ignore').splitlines():
            if line.startswith('VmHWM:') or line.startswith('VmRSS:'):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return float(parts[1]) / 1024.0
    cur, peak = tracemalloc.get_traced_memory()
    return float(peak) / (1024.0 * 1024.0)


def save_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work-dir', default='.')
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--scale', type=int, default=1024)
    ap.add_argument('--run-id', default='')
    args = ap.parse_args()

    work_dir = Path(args.work_dir).resolve()
    out_root = work_dir / 'android_edge_output'
    run_suffix = str(args.run_id).strip()
    out_dir = out_root / f'run_{run_suffix}' if run_suffix else out_root
    out_dir.mkdir(parents=True, exist_ok=True)

    tracemalloc.start()
    t_all = time.time()

    batch = np.load(work_dir / 'input_batch.npz')
    model = np.load(work_dir / 'model_init.npz')
    meta = json.loads((work_dir / 'meta.json').read_text(encoding='utf-8')) if (work_dir / 'meta.json').exists() else {}

    x = batch['x'].astype(np.float32)
    y = batch['y'].astype(np.int64)
    w1 = model['w1'].astype(np.float32)
    b1 = model['b1'].astype(np.float32)
    w2 = model['w2'].astype(np.float32)
    b2 = model['b2'].astype(np.float32)

    weights_old = {
        'w1': w1.copy(), 'b1': b1.copy(), 'w2': w2.copy(), 'b2': b2.copy()
    }

    t_update = time.time()
    z1 = x @ w1 + b1
    a1 = np.maximum(z1, 0.0)
    logits = a1 @ w2 + b2
    probs = softmax(logits)
    y1 = one_hot(y, probs.shape[1])
    loss = -np.mean(np.sum(y1 * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))

    n = float(x.shape[0])
    dlogits = (probs - y1) / n
    gw2 = a1.T @ dlogits
    gb2 = np.sum(dlogits, axis=0)
    da1 = dlogits @ w2.T
    dz1 = da1 * (z1 > 0).astype(np.float32)
    gw1 = x.T @ dz1
    gb1 = np.sum(dz1, axis=0)

    w1_new = w1 - args.lr * gw1
    b1_new = b1 - args.lr * gb1
    w2_new = w2 - args.lr * gw2
    b2_new = b2 - args.lr * gb2
    update_s = time.time() - t_update

    weights_new = {
        'w1': w1_new, 'b1': b1_new, 'w2': w2_new, 'b2': b2_new
    }

    t_witness = time.time()
    q = lambda a: quantize(a, args.scale).reshape(-1).tolist()
    witness = {
        'version': 1,
        'device_role': 'android_consumer_edge',
        'model_name': meta.get('model_name', 'AndroidTinyMLP'),
        'dataset': meta.get('dataset', 'unknown'),
        'client_id': meta.get('client_id', 0),
        'batch_size': int(x.shape[0]),
        'input_dim': int(x.shape[1]),
        'num_classes': int(probs.shape[1]),
        'learning_rate': float(args.lr),
        'loss_ce': float(loss),
        'inputs_q': q(x),
        'labels': y.tolist(),
        'layer_states': {
            'z1_q': q(z1),
            'a1_q': q(a1),
            'logits_q': q(logits),
            'probs_q': q(probs),
        },
        'weights_before_q': {
            'w1': q(weights_old['w1']), 'b1': q(weights_old['b1']),
            'w2': q(weights_old['w2']), 'b2': q(weights_old['b2']),
        },
        'weights_after_q': {
            'w1': q(weights_new['w1']), 'b1': q(weights_new['b1']),
            'w2': q(weights_new['w2']), 'b2': q(weights_new['b2']),
        },
        'gradients_q': {
            'gw1': q(gw1), 'gb1': q(gb1), 'gw2': q(gw2), 'gb2': q(gb2),
        },
        'quant_scale': int(args.scale),
    }
    quant_meta = {
        'scale': int(args.scale),
        'precision_bits': int(math.ceil(math.log2(max(args.scale, 2)))) + 1,
        'tensor_shapes': {
            'x': list(x.shape), 'z1': list(z1.shape), 'a1': list(a1.shape), 'logits': list(logits.shape),
            'w1': list(w1.shape), 'b1': list(b1.shape), 'w2': list(w2.shape), 'b2': list(b2.shape),
        }
    }
    gradients_json = {
        'learning_rate': float(args.lr),
        'optimizer': 'sgd',
        'source': 'android_numpy_step',
        'gradients': {
            'gw1': gw1.reshape(-1).astype(np.float32).tolist(),
            'gb1': gb1.reshape(-1).astype(np.float32).tolist(),
            'gw2': gw2.reshape(-1).astype(np.float32).tolist(),
            'gb2': gb2.reshape(-1).astype(np.float32).tolist(),
        }
    }
    weights_old_json = {k: v.reshape(-1).astype(np.float32).tolist() for k, v in weights_old.items()}
    weights_new_json = {k: v.reshape(-1).astype(np.float32).tolist() for k, v in weights_new.items()}

    witness_path = out_dir / 'training_witness.json'
    quant_meta_path = out_dir / 'quant_meta.json'
    gradients_path = out_dir / 'gradients.json'
    weights_old_path = out_dir / 'weights_old.json'
    weights_new_path = out_dir / 'weights_new.json'

    save_json(witness_path, witness)
    save_json(quant_meta_path, quant_meta)
    save_json(gradients_path, gradients_json)
    save_json(weights_old_path, weights_old_json)
    save_json(weights_new_path, weights_new_json)
    witness_s = time.time() - t_witness

    t_hash = time.time()
    hashes = {
        'training_witness_sha256': sha256_file(witness_path),
        'quant_meta_sha256': sha256_file(quant_meta_path),
        'gradients_sha256': sha256_file(gradients_path),
        'weights_old_sha256': sha256_file(weights_old_path),
        'weights_new_sha256': sha256_file(weights_new_path),
    }
    hash_s = time.time() - t_hash

    sizes = {
        'training_witness_kb': witness_path.stat().st_size / 1024.0,
        'quant_meta_kb': quant_meta_path.stat().st_size / 1024.0,
        'gradients_kb': gradients_path.stat().st_size / 1024.0,
        'weights_old_kb': weights_old_path.stat().st_size / 1024.0,
        'weights_new_kb': weights_new_path.stat().st_size / 1024.0,
    }
    sizes['witness_bundle_kb'] = sizes['training_witness_kb'] + sizes['quant_meta_kb']
    sizes['update_bundle_kb'] = sizes['gradients_kb'] + sizes['weights_old_kb'] + sizes['weights_new_kb']

    summary = {
        'version': 1,
        'device_role': 'android_consumer_edge',
        'platform': 'android_termux',
        'run_id': run_suffix or 'single',
        'dataset': meta.get('dataset', 'unknown'),
        'client_id': meta.get('client_id', 0),
        'model_name': meta.get('model_name', 'AndroidTinyMLP'),
        'batch_size': int(x.shape[0]),
        'local_update_generation_s': float(update_s),
        'witness_construction_s': float(witness_s),
        'commitment_hash_ms': float(hash_s * 1000.0),
        'peak_memory_mb': float(rss_mb()),
        'loss_ce': float(loss),
        'total_wall_s': float(time.time() - t_all),
        'files_kb': sizes,
        'hashes': hashes,
    }
    save_json(out_dir / 'android_edge_profile_summary.json', summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
