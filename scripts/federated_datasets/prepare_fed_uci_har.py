#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare federated UCI HAR dataset (Smartphone sensor, real-world).

Input:
  - Downloads UCI HAR zip automatically if missing

Output:
  datasets/fed_uci_har_xxx/
    manifest.json
    clients/client_00000/train.npz
    ...
    global/test.npz

Data format is aligned with this repo:
  - x: float32 NCHW
  - y: int64 class index
Default encoding:
  - 561-d feature vector -> pad/truncate to 784 -> reshape (1, 28, 28)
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


UCI_HAR_URLS = [
    # usually much faster mirror
    "https://d396qusza40orc.cloudfront.net/getdata%2Fprojectfiles%2FUCI%20HAR%20Dataset.zip",
    "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip",
]


def _is_valid_zip(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            bad = zf.testzip()
            return bad is None
    except Exception:
        return False


def download_if_missing(dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0 and _is_valid_zip(dst):
        return
    if dst.exists():
        try:
            dst.unlink()
        except Exception:
            pass
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for url in UCI_HAR_URLS:
        try:
            print(f"[download] {url} -> {dst}")
            urllib.request.urlretrieve(url, str(dst))
            if dst.exists() and dst.stat().st_size > 0 and _is_valid_zip(dst):
                return
        except Exception as e:
            last_err = e
            print(f"[warn] failed: {url} ({e})")
    raise RuntimeError(f"Failed to download UCI HAR zip: {last_err}")


def ensure_extracted(zip_path: Path, out_dir: Path) -> Path:
    marker = out_dir / "UCI HAR Dataset" / "train" / "X_train.txt"
    if marker.exists():
        return out_dir / "UCI HAR Dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    if not marker.exists():
        # Some archives may extract to a different top-level folder
        for p in out_dir.rglob("X_train.txt"):
            if p.name == "X_train.txt" and p.parent.name == "train":
                return p.parent.parent
        raise FileNotFoundError(f"Cannot locate extracted UCI HAR folder in {out_dir}")
    return out_dir / "UCI HAR Dataset"


def encode_to_image28(x: np.ndarray) -> np.ndarray:
    # x: (N, D)
    n, d = x.shape
    target = 28 * 28
    if d >= target:
        out = x[:, :target]
    else:
        out = np.zeros((n, target), dtype=np.float32)
        out[:, :d] = x
    return out.reshape(n, 1, 28, 28).astype(np.float32)


def write_npz(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), x=x.astype(np.float32), y=y.astype(np.int64))


def chunk_list(values: List[int], n_chunks: int) -> List[List[int]]:
    if n_chunks <= 0:
        raise ValueError("n_chunks must be positive")
    out = [[] for _ in range(n_chunks)]
    for i, v in enumerate(values):
        out[i % n_chunks].append(v)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="datasets")
    ap.add_argument("--out-name", type=str, default="fed_uci_har_8c")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-clients", type=int, default=8, help="0 表示每个 subject 一个 client")
    ap.add_argument("--clean", action="store_true", help="若存在则先删除输出目录")
    args = ap.parse_args()

    rng = np.random.RandomState(args.seed)

    data_root = Path(args.data_root)
    raw_root = data_root / "UCI_HAR_raw"
    zip_path = raw_root / "uci_har.zip"
    download_if_missing(zip_path)
    har_root = ensure_extracted(zip_path, raw_root)

    if (har_root / "train" / "X_train.txt").exists():
        # already correct
        pass
    elif (har_root / "UCI HAR Dataset" / "train" / "X_train.txt").exists():
        har_root = har_root / "UCI HAR Dataset"

    x_train = np.loadtxt(har_root / "train" / "X_train.txt", dtype=np.float32)
    y_train = np.loadtxt(har_root / "train" / "y_train.txt", dtype=np.int64) - 1
    s_train = np.loadtxt(har_root / "train" / "subject_train.txt", dtype=np.int64)

    x_test = np.loadtxt(har_root / "test" / "X_test.txt", dtype=np.float32)
    y_test = np.loadtxt(har_root / "test" / "y_test.txt", dtype=np.int64) - 1
    s_test = np.loadtxt(har_root / "test" / "subject_test.txt", dtype=np.int64)

    # Standardize by train stats
    mean = x_train.mean(axis=0, keepdims=True).astype(np.float32)
    std = x_train.std(axis=0, keepdims=True).astype(np.float32)
    std = np.where(std > 1e-8, std, 1.0).astype(np.float32)
    x_train = ((x_train - mean) / std).astype(np.float32)
    x_test = ((x_test - mean) / std).astype(np.float32)

    x_train_img = encode_to_image28(x_train)
    x_test_img = encode_to_image28(x_test)

    train_subjects = sorted(set(int(v) for v in s_train.tolist()))
    rng.shuffle(train_subjects)

    if int(args.n_clients) <= 0:
        subject_groups = [[s] for s in train_subjects]
    else:
        n_clients = min(int(args.n_clients), len(train_subjects))
        subject_groups = chunk_list(train_subjects, n_clients)
        subject_groups = [g for g in subject_groups if g]

    out_root = data_root / args.out_name
    if args.clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    clients = []
    cid = 0
    for grp in subject_groups:
        mask = np.isin(s_train, np.asarray(grp))
        xx = x_train_img[mask]
        yy = y_train[mask]
        if xx.shape[0] == 0:
            continue
        rel = f"clients/client_{cid:05d}/train.npz"
        write_npz(out_root / rel, xx, yy)
        clients.append(
            {
                "client_id": cid,
                "center_id": 0,
                "center_name": "uci_har",
                "subject_ids": [int(v) for v in grp],
                "train_npz": rel,
            }
        )
        cid += 1

    write_npz(out_root / "global" / "test.npz", x_test_img, y_test)

    class_names = {
        0: "WALKING",
        1: "WALKING_UPSTAIRS",
        2: "WALKING_DOWNSTAIRS",
        3: "SITTING",
        4: "STANDING",
        5: "LAYING",
    }
    manifest: Dict[str, object] = {
        "version": 1,
        "dataset": args.out_name,
        "source_dataset": "UCI_HAR",
        "n_centers": 1,
        "centers": [{"center_id": 0, "center_name": "uci_har"}],
        "n_clients": len(clients),
        "clients": clients,
        "num_classes": 6,
        "class_names": [class_names[i] for i in range(6)],
        "input_shape": [1, 28, 28],
        "global_test_npz": "global/test.npz",
        "split": {
            "train_subjects": [int(v) for v in train_subjects],
            "test_subjects": sorted(set(int(v) for v in s_test.tolist())),
        },
        "source": {
            "har_root": str(har_root),
            "x_train_shape": list(x_train.shape),
            "x_test_shape": list(x_test.shape),
        },
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[done] wrote {out_root}/manifest.json")
    print(f"[done] n_clients={len(clients)}, train={x_train_img.shape[0]}, test={x_test_img.shape[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
