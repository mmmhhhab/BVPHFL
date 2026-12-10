#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare federated BoT-IoT dataset (binary intrusion classification).

默认采用 Ground Truth 中较小的 HTTP 子集：
  - DoS_HTTP.csv
  - DDoS_HTTP.csv
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from sharepoint_utils import download_sharepoint_file


BOT_SHARE_URL = (
    "https://unsw-my.sharepoint.com/:f:/g/personal/"
    "z5131399_ad_unsw_edu_au/EjlBDf2KODxPgXmqbO3MxxsBBVARCKZxGUG47OiFHb_AnQ"
)
BOT_FILES = {
    "DoS_HTTP.csv": (
        "/personal/z5131399_ad_unsw_edu_au/Documents/Bot-IoT_Dataset/Ground Truth/DoS_HTTP.csv"
    ),
    "DDoS_HTTP.csv": (
        "/personal/z5131399_ad_unsw_edu_au/Documents/Bot-IoT_Dataset/Ground Truth/DDoS_HTTP.csv"
    ),
}


def encode_to_image28(x: np.ndarray) -> np.ndarray:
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


def stratified_split(
    y: np.ndarray, test_ratio: float, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    train_idx: List[int] = []
    test_idx: List[int] = []
    for cls in sorted(set(int(v) for v in y.tolist())):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = max(1, int(len(idx) * test_ratio))
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return np.asarray(train_idx, dtype=np.int64), np.asarray(test_idx, dtype=np.int64)


def split_clients_stratified(
    y_train: np.ndarray, n_clients: int, seed: int, per_client_cap: int
) -> List[np.ndarray]:
    rng = np.random.RandomState(seed)
    client_buckets: List[List[int]] = [[] for _ in range(n_clients)]
    for cls in sorted(set(int(v) for v in y_train.tolist())):
        idx = np.where(y_train == cls)[0]
        rng.shuffle(idx)
        for i, ridx in enumerate(idx.tolist()):
            client_buckets[i % n_clients].append(ridx)
    out: List[np.ndarray] = []
    for c in range(n_clients):
        arr = np.asarray(client_buckets[c], dtype=np.int64)
        rng.shuffle(arr)
        if per_client_cap > 0 and len(arr) > per_client_cap:
            arr = arr[:per_client_cap]
        out.append(arr)
    return out


def tabular_to_numeric(df: pd.DataFrame) -> pd.DataFrame:
    cols = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            cols.append(pd.to_numeric(s, errors="coerce"))
            continue
        numeric = pd.to_numeric(s, errors="coerce")
        valid_ratio = float(numeric.notna().mean())
        if valid_ratio >= 0.8:
            cols.append(numeric)
        else:
            cat_codes, _ = pd.factorize(s.astype(str), sort=True)
            cols.append(pd.Series(cat_codes, index=s.index))
    out = pd.concat(cols, axis=1)
    out.columns = list(df.columns)
    out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out.astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="datasets")
    ap.add_argument("--out-name", type=str, default="fed_bot_iot_4c")
    ap.add_argument("--n-clients", type=int, default=4)
    ap.add_argument("--per-client-train", type=int, default=1200)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raw-dir", type=str, default="")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    raw_dir = Path(args.raw_dir) if args.raw_dir else (data_root / "BoT_IoT_raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    local_files: List[Path] = []
    for name, server_path in BOT_FILES.items():
        fp = raw_dir / name
        if not fp.exists():
            if args.no_download:
                raise FileNotFoundError(
                    f"缺少源文件: {fp}\n可去掉 --no-download 自动下载，或手动放置后重试。"
                )
            print(f"[download] BoT-IoT -> {fp}")
            download_sharepoint_file(
                share_url=BOT_SHARE_URL,
                server_relative_path=server_path,
                output_path=str(fp),
            )
        local_files.append(fp)

    dfs: List[pd.DataFrame] = []
    for fp in local_files:
        print(f"[load] {fp}")
        dfi = pd.read_csv(fp, sep=";", quotechar='"', engine="python")
        dfs.append(dfi)
    df = pd.concat(dfs, axis=0, ignore_index=True, sort=False)

    if "attack" not in df.columns:
        raise ValueError("BoT-IoT 数据缺少 attack 列，无法构造标签。")
    y = pd.to_numeric(df["attack"], errors="coerce").fillna(0).astype(np.int64).values

    drop_cols = [c for c in ["attack", "category", "subsubcategory"] if c in df.columns]
    x_df = df.drop(columns=drop_cols)
    x_num = tabular_to_numeric(x_df).values.astype(np.float32)

    mean = x_num.mean(axis=0, keepdims=True).astype(np.float32)
    std = x_num.std(axis=0, keepdims=True).astype(np.float32)
    std = np.where(std > 1e-8, std, 1.0).astype(np.float32)
    x_std = ((x_num - mean) / std).astype(np.float32)
    x_img = encode_to_image28(x_std)

    train_idx, test_idx = stratified_split(y, test_ratio=float(args.test_ratio), seed=int(args.seed))
    x_train, y_train = x_img[train_idx], y[train_idx]
    x_test, y_test = x_img[test_idx], y[test_idx]

    client_indices = split_clients_stratified(
        y_train=y_train,
        n_clients=int(args.n_clients),
        seed=int(args.seed),
        per_client_cap=int(args.per_client_train),
    )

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
        clients.append(
            {
                "client_id": cid,
                "center_id": 0,
                "center_name": "bot_iot",
                "train_npz": rel,
                "n_samples": int(len(local_idx)),
            }
        )

    write_npz(out_root / "global" / "test.npz", x_test, y_test)

    manifest: Dict[str, object] = {
        "version": 1,
        "dataset": args.out_name,
        "source_dataset": "BoT-IoT(DoS_HTTP + DDoS_HTTP)",
        "n_centers": 1,
        "centers": [{"center_id": 0, "center_name": "bot_iot"}],
        "n_clients": int(args.n_clients),
        "clients": clients,
        "num_classes": 2,
        "class_names": ["normal", "attack"],
        "input_shape": [1, 28, 28],
        "global_test_npz": "global/test.npz",
        "source": {
            "raw_files": [str(p) for p in local_files],
            "n_rows_total": int(len(df)),
            "n_rows_train": int(len(train_idx)),
            "n_rows_test": int(len(test_idx)),
            "n_features_raw": int(x_num.shape[1]),
        },
    }
    (out_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"[done] wrote: {out_root / 'manifest.json'}")
    print(
        f"[done] n_clients={args.n_clients}, train={x_train.shape[0]}, test={x_test.shape[0]}, "
        f"label_dist_train={dict(pd.Series(y_train).value_counts().sort_index())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
