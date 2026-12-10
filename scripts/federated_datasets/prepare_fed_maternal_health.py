#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare federated Maternal Health Risk dataset from the UCI repository.

Source:
  https://archive.ics.uci.edu/dataset/863/maternal+health+risk

Task:
  3-class maternal risk classification
    0 = low risk
    1 = mid risk
    2 = high risk

Design choice:
  The current repo already has a lightweight tabular model (`HeartMLP`) that
  expects 13 input features. This dataset has 6 numeric features, so we pad
  them to 13 dimensions and store each sample as (1, 1, 13), which matches the
  existing federated data loader and proof/training pipeline.
"""

from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/863/maternal+health+risk.zip"
CSV_NAME = "Maternal Health Risk Data Set.csv"
LABEL_MAP = {
    "low risk": 0,
    "mid risk": 1,
    "high risk": 2,
}
CLASS_NAMES = ["low_risk", "mid_risk", "high_risk"]


def download_if_missing(dst: Path, url: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return
    print(f"[download] {url} -> {dst}")
    urllib.request.urlretrieve(url, str(dst))


def ensure_csv(raw_root: Path, no_download: bool = False) -> Path:
    csv_path = raw_root / CSV_NAME
    if csv_path.exists() and csv_path.stat().st_size > 0:
        return csv_path

    zip_path = raw_root / "maternal_health_risk.zip"
    if not zip_path.exists():
        if no_download:
            raise FileNotFoundError(f"missing raw file: {zip_path}")
        download_if_missing(zip_path, UCI_ZIP_URL)

    with zipfile.ZipFile(zip_path) as zf:
        members = set(zf.namelist())
        if CSV_NAME not in members:
            raise RuntimeError(f"{zip_path} does not contain {CSV_NAME}; members={sorted(members)}")
        zf.extract(CSV_NAME, path=raw_root)
    if not csv_path.exists():
        raise FileNotFoundError(f"failed to extract {csv_path}")
    return csv_path


def stratified_split(y: np.ndarray, test_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    train_idx: List[int] = []
    test_idx: List[int] = []
    for cls in sorted(set(int(v) for v in y.tolist())):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * float(test_ratio))))
        if len(idx) >= 2:
            n_test = min(max(n_test, 1), len(idx) - 1)
        else:
            n_test = 0
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return np.asarray(train_idx, dtype=np.int64), np.asarray(test_idx, dtype=np.int64)


def split_clients_stratified(y_train: np.ndarray, n_clients: int, seed: int) -> List[np.ndarray]:
    rng = np.random.RandomState(seed)
    client_buckets: List[List[int]] = [[] for _ in range(n_clients)]
    for cls in sorted(set(int(v) for v in y_train.tolist())):
        idx = np.where(y_train == cls)[0]
        rng.shuffle(idx)
        for i, ridx in enumerate(idx.tolist()):
            client_buckets[i % n_clients].append(ridx)
    out: List[np.ndarray] = []
    for bucket in client_buckets:
        arr = np.asarray(bucket, dtype=np.int64)
        rng.shuffle(arr)
        out.append(arr)
    return out


def write_npz(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), x=x.astype(np.float32), y=y.astype(np.int64))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="datasets")
    ap.add_argument("--raw-subdir", type=str, default="Maternal_Health_Risk_raw")
    ap.add_argument("--out-name", type=str, default="fed_maternal_health_8c")
    ap.add_argument("--n-clients", type=int, default=8)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    raw_root = data_root / args.raw_subdir
    raw_root.mkdir(parents=True, exist_ok=True)
    csv_path = ensure_csv(raw_root, no_download=bool(args.no_download))

    df = pd.read_csv(csv_path)
    expected_cols = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate", "RiskLevel"]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns in maternal dataset: {missing}")

    x_raw = df[["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]].copy()
    x_num = x_raw.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    x_num = x_num.fillna(x_num.median(numeric_only=True)).astype(np.float32).values

    y = (
        df["RiskLevel"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(LABEL_MAP)
        .astype(np.int64)
        .values
    )

    train_idx, test_idx = stratified_split(y, test_ratio=float(args.test_ratio), seed=int(args.seed))
    x_train_raw = x_num[train_idx]
    y_train = y[train_idx]
    x_test_raw = x_num[test_idx]
    y_test = y[test_idx]

    mean = x_train_raw.mean(axis=0, keepdims=True).astype(np.float32)
    std = x_train_raw.std(axis=0, keepdims=True).astype(np.float32)
    std = np.where(std > 1e-8, std, 1.0).astype(np.float32)

    x_train_std = ((x_train_raw - mean) / std).astype(np.float32)
    x_test_std = ((x_test_raw - mean) / std).astype(np.float32)

    # Pad 6 features -> 13 features for HeartMLP compatibility
    def to_13d(x: np.ndarray) -> np.ndarray:
        out = np.zeros((x.shape[0], 13), dtype=np.float32)
        out[:, : x.shape[1]] = x
        return out.reshape(x.shape[0], 1, 1, 13).astype(np.float32)

    x_train = to_13d(x_train_std)
    x_test = to_13d(x_test_std)

    client_indices = split_clients_stratified(y_train=y_train, n_clients=int(args.n_clients), seed=int(args.seed))

    out_root = data_root / args.out_name
    if args.clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    clients = []
    for cid, local_idx in enumerate(client_indices):
        xx = x_train[local_idx]
        yy = y_train[local_idx]
        rel = f"clients/client_{cid:05d}/train.npz"
        write_npz(out_root / rel, xx, yy)
        counts = {CLASS_NAMES[int(k)]: int(v) for k, v in zip(*np.unique(yy, return_counts=True))}
        clients.append(
            {
                "client_id": cid,
                "center_id": 0,
                "center_name": "maternal_health",
                "train_npz": rel,
                "n_samples": int(len(local_idx)),
                "label_hist": counts,
            }
        )

    write_npz(out_root / "global" / "test.npz", x_test, y_test)

    manifest: Dict[str, object] = {
        "version": 1,
        "dataset": args.out_name,
        "source_dataset": "Maternal Health Risk (UCI 863)",
        "n_centers": 1,
        "centers": [{"center_id": 0, "center_name": "maternal_health"}],
        "n_clients": int(args.n_clients),
        "clients": clients,
        "num_classes": 3,
        "class_names": CLASS_NAMES,
        "input_shape": [1, 1, 13],
        "global_test_npz": "global/test.npz",
        "split": {
            "seed": int(args.seed),
            "test_ratio": float(args.test_ratio),
            "split_type": "global_stratified_test + train_stratified_clients",
        },
        "source": {
            "raw_csv": str(csv_path),
            "n_rows_total": int(len(df)),
            "n_rows_train": int(len(train_idx)),
            "n_rows_test": int(len(test_idx)),
            "n_features_raw": 6,
            "padded_features": 13,
            "label_mapping": LABEL_MAP,
        },
        "preprocess": {
            "numeric_impute": "median",
            "standardize": "train_mean_std",
            "layout": "(N,1,1,13)",
        },
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[done] wrote {out_root / 'manifest.json'}")
    print(f"[done] n_clients={len(clients)}")
    print(f"[done] train={x_train.shape}, test={x_test.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
