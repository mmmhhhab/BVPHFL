#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare Fed-Heart-Disease style dataset (4 centers) and split each center by patient into clients.

Output (default):
  datasets/fed_heart_disease/
    manifest.json
    clients/client_00000/train.npz
    ...
    global/test.npz

This is designed to match the existing training pipeline in this repo:
- train_X/test_X are 4D NCHW arrays (float32)
- train_y/test_y are int64 labels
- tabular features are stored as (N, 1, 1, 13)
"""

import argparse
import json
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


UCI_BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease"

# UCI heart-disease processed files (each line = one patient)
CENTER_FILES = {
    "cleveland": "processed.cleveland.data",
    "hungarian": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va": "processed.va.data",
}


def download_if_missing(dst: Path, url: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return
    print(f"[download] {url} -> {dst}")
    urllib.request.urlretrieve(url, str(dst))


def parse_center_file(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (X, y) where:
      X shape = (N, 13), float32 with NaNs for missing
      y shape = (N,), int64 in {0,1}
    """
    rows: List[List[float]] = []
    labels: List[int] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 14:
                continue
            feats = []
            ok = True
            for x in parts[:13]:
                x = x.strip()
                if x == "?":
                    feats.append(np.nan)
                else:
                    try:
                        feats.append(float(x))
                    except Exception:
                        ok = False
                        break
            if not ok:
                continue
            target_raw = parts[13].strip()
            if target_raw == "?":
                continue
            try:
                t = int(float(target_raw))
            except Exception:
                continue
            y = 0 if t == 0 else 1
            rows.append(feats)
            labels.append(y)

    X = np.asarray(rows, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    if X.ndim != 2 or X.shape[1] != 13:
        raise ValueError(f"bad shape parsed from {path}: X={X.shape}")
    return X, y


def impute_nans_per_center(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Median-impute per column. Returns (X_filled, medians).
    """
    X = X.copy()
    med = np.nanmedian(X, axis=0)
    # Fallback if an entire column is NaN
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
    inds = np.where(~np.isfinite(X))
    if inds[0].size > 0:
        X[inds] = np.take(med, inds[1])
    return X, med


def standardize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    std_safe = np.where(std > 1e-8, std, 1.0).astype(np.float32)
    return ((X - mean.astype(np.float32)) / std_safe).astype(np.float32)


def split_patients(n: int, test_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.arange(n)
    rng = np.random.RandomState(seed)
    rng.shuffle(idx)
    n_test = int(round(n * max(0.0, min(1.0, test_ratio))))
    n_test = min(max(n_test, 1), max(n - 1, 1)) if n >= 2 else 0
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    return train_idx, test_idx


def chunk_list(values: List[int], n_chunks: int) -> List[List[int]]:
    if n_chunks <= 0:
        raise ValueError("n_chunks must be positive")
    chunks = [[] for _ in range(n_chunks)]
    for i, v in enumerate(values):
        chunks[i % n_chunks].append(v)
    return chunks


def write_npz(path: Path, X: np.ndarray, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), x=X.astype(np.float32), y=y.astype(np.int64))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="datasets", help="repo datasets/ root")
    ap.add_argument("--out-name", type=str, default="fed_heart_disease", help="output folder name")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--clients-per-center", type=int, default=10, help="number of clients created per center")
    ap.add_argument("--patient-as-client", action="store_true", help="each patient is its own client (very large n_clients)")
    args = ap.parse_args()

    out_root = Path(args.data_root) / args.out_name
    raw_dir = out_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    centers_data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for center_name, fname in CENTER_FILES.items():
        url = f"{UCI_BASE}/{fname}"
        local = raw_dir / fname
        download_if_missing(local, url)
        X, y = parse_center_file(local)
        X, _med = impute_nans_per_center(X)
        centers_data[center_name] = (X, y)
        print(f"[center] {center_name}: X={X.shape} y={y.shape} pos={(y==1).mean():.3f}")

    # patient id = row index within center
    # split train/test per center by patient
    train_blocks = []
    for center_id, center_name in enumerate(sorted(centers_data.keys())):
        X, y = centers_data[center_name]
        tr, _te = split_patients(len(y), args.test_ratio, seed=args.seed + 1000 + center_id)
        train_blocks.append(X[tr])
    train_all = np.concatenate(train_blocks, axis=0) if train_blocks else np.zeros((0, 13), np.float32)
    mean = train_all.mean(axis=0).astype(np.float32) if train_all.size else np.zeros((13,), np.float32)
    std = train_all.std(axis=0).astype(np.float32) if train_all.size else np.ones((13,), np.float32)

    clients = []
    client_id = 0
    global_test_X = []
    global_test_y = []

    for center_id, (center_name, (X, y)) in enumerate(sorted(centers_data.items(), key=lambda kv: kv[0])):
        tr_idx, te_idx = split_patients(len(y), args.test_ratio, seed=args.seed + 1000 + center_id)
        X_tr = standardize(X[tr_idx], mean, std)
        y_tr = y[tr_idx]
        X_te = standardize(X[te_idx], mean, std)
        y_te = y[te_idx]
        global_test_X.append(X_te)
        global_test_y.append(y_te)

        patient_ids = tr_idx.tolist()
        if args.patient_as_client:
            groups = [[pid] for pid in patient_ids]
        else:
            groups = chunk_list(patient_ids, int(args.clients_per_center))

        # Map patient_id -> row in center array
        pid_set = set(patient_ids)
        pid_to_row = {pid: pid for pid in pid_set}

        for grp in groups:
            if not grp:
                continue
            rows = [pid_to_row[pid] for pid in grp]
            # Build by selecting from original X using row ids then standardize
            X_sel = standardize(X[rows], mean, std)
            y_sel = y[rows]
            # reshape to NCHW
            X_sel = X_sel.reshape((X_sel.shape[0], 1, 1, 13)).astype(np.float32)
            out_rel = f"clients/client_{client_id:05d}/train.npz"
            write_npz(out_root / out_rel, X_sel, y_sel)
            clients.append(
                {
                    "client_id": client_id,
                    "center_id": center_id,
                    "center_name": center_name,
                    "patient_ids": grp,
                    "train_npz": out_rel,
                }
            )
            client_id += 1

    test_X = np.concatenate(global_test_X, axis=0) if global_test_X else np.zeros((0, 13), np.float32)
    test_y = np.concatenate(global_test_y, axis=0) if global_test_y else np.zeros((0,), np.int64)
    test_X = test_X.reshape((test_X.shape[0], 1, 1, 13)).astype(np.float32)
    write_npz(out_root / "global/test.npz", test_X, test_y)

    manifest = {
        "version": 1,
        "dataset": "fed_heart_disease",
        "n_centers": len(centers_data),
        "centers": [
            {"center_id": i, "center_name": name}
            for i, name in enumerate(sorted(centers_data.keys()))
        ],
        "n_clients": len(clients),
        "clients": clients,
        "num_classes": 2,
        "input_shape": [1, 1, 13],
        "global_test_npz": "global/test.npz",
        "scaler": {"mean": mean.tolist(), "std": std.tolist()},
        "split": {"test_ratio": float(args.test_ratio), "seed": int(args.seed)},
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[done] wrote {out_root}/manifest.json")
    print(f"[done] n_clients={len(clients)} (suggest: mpirun -np {len(clients)} python run_exp.py --dataset fed_heart_disease ...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
