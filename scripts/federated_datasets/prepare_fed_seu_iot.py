#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare federated SEU-IoT dataset (non-security task), local-file-first.

说明：SEU-IoT 公网镜像经常不稳定，脚本默认读取本地 CSV。
如你有可直链下载地址，可用 --source-url。

Expected output:
  datasets/fed_seu_iot_4c/
    manifest.json
    clients/client_00000/train.npz
    ...
    global/test.npz
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests


def _encode_to_image28(x: np.ndarray) -> np.ndarray:
    n, d = x.shape
    target = 28 * 28
    if d >= target:
        out = x[:, :target]
    else:
        out = np.zeros((n, target), dtype=np.float32)
        out[:, :d] = x
    return out.reshape(n, 1, 28, 28).astype(np.float32)


def _write_npz(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), x=x.astype(np.float32), y=y.astype(np.int64))


def _stratified_split(y: np.ndarray, test_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    train_idx: List[int] = []
    test_idx: List[int] = []
    for cls in sorted(set(int(v) for v in y.tolist())):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_ratio)))
        n_test = min(n_test, max(len(idx) - 1, 1)) if len(idx) >= 2 else 0
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return np.asarray(train_idx, dtype=np.int64), np.asarray(test_idx, dtype=np.int64)


def _split_clients_stratified(y_train: np.ndarray, n_clients: int, seed: int, per_client_cap: int) -> List[np.ndarray]:
    rng = np.random.RandomState(seed)
    buckets: List[List[int]] = [[] for _ in range(n_clients)]
    for cls in sorted(set(int(v) for v in y_train.tolist())):
        idx = np.where(y_train == cls)[0]
        rng.shuffle(idx)
        for i, ridx in enumerate(idx.tolist()):
            buckets[i % n_clients].append(ridx)

    out: List[np.ndarray] = []
    for c in range(n_clients):
        arr = np.asarray(buckets[c], dtype=np.int64)
        rng.shuffle(arr)
        if per_client_cap > 0 and len(arr) > per_client_cap:
            arr = arr[:per_client_cap]
        out.append(arr)
    return out


def _detect_label_column(df: pd.DataFrame) -> str:
    cands = [
        "label",
        "Label",
        "activity",
        "Activity",
        "action",
        "Action",
        "target",
        "Target",
        "class",
        "Class",
    ]
    for c in cands:
        if c in df.columns:
            return c
    raise ValueError(f"未检测到标签列，请用 --label-col 指定。当前列: {df.columns.tolist()[:40]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="datasets")
    ap.add_argument("--out-name", type=str, default="fed_seu_iot_4c")
    ap.add_argument("--csv-path", type=str, default="")
    ap.add_argument("--source-url", type=str, default="")
    ap.add_argument("--label-col", type=str, default="")
    ap.add_argument("--n-clients", type=int, default=4)
    ap.add_argument("--per-client-train", type=int, default=1000)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    raw_dir = data_root / "SEU_IoT_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.csv_path) if args.csv_path else (raw_dir / "seu_iot.csv")

    if not csv_path.exists():
        if args.source_url:
            print(f"[download] {args.source_url} -> {csv_path}")
            with requests.get(args.source_url, stream=True, timeout=180) as r:
                r.raise_for_status()
                with open(csv_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
        else:
            raise FileNotFoundError(
                f"未找到 SEU-IoT 原始文件: {csv_path}\n"
                "请提供 --csv-path 或 --source-url（可直链下载）"
            )

    print(f"[load] {csv_path}")
    df = pd.read_csv(csv_path)
    label_col = args.label_col.strip() if args.label_col else _detect_label_column(df)
    if label_col not in df.columns:
        raise ValueError(f"label 列不存在: {label_col}")

    y_raw = df[label_col]
    x_df = df.drop(columns=[label_col])

    # 特征数值化
    for c in x_df.columns:
        x_df[c] = pd.to_numeric(x_df[c], errors="ignore")
    x_df = pd.get_dummies(x_df, dummy_na=True)
    x_df = x_df.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)

    # 标签编码
    if pd.api.types.is_numeric_dtype(y_raw):
        y_num = pd.to_numeric(y_raw, errors="coerce")
        keep = y_num.notna().values
        y_vals = y_num[keep].astype(int).values
        classes_sorted = sorted(set(int(v) for v in y_vals.tolist()))
        class_to_idx = {c: i for i, c in enumerate(classes_sorted)}
        y = np.asarray([class_to_idx[int(v)] for v in y_vals], dtype=np.int64)
        class_names = [str(c) for c in classes_sorted]
        x_vals = x_df.values[keep]
    else:
        y_str = y_raw.astype(str).fillna("unknown")
        keep = np.ones((len(y_str),), dtype=bool)
        x_vals = x_df.values[keep]
        classes_sorted = sorted(set(y_str.tolist()))
        class_to_idx = {c: i for i, c in enumerate(classes_sorted)}
        y = np.asarray([class_to_idx[v] for v in y_str.tolist()], dtype=np.int64)
        class_names = classes_sorted

    # 标准化
    mean = x_vals.mean(axis=0, keepdims=True).astype(np.float32)
    std = x_vals.std(axis=0, keepdims=True).astype(np.float32)
    std = np.where(std > 1e-8, std, 1.0).astype(np.float32)
    x_std = ((x_vals - mean) / std).astype(np.float32)
    x_img = _encode_to_image28(x_std)

    train_idx, test_idx = _stratified_split(y, float(args.test_ratio), int(args.seed))
    x_train, y_train = x_img[train_idx], y[train_idx]
    x_test, y_test = x_img[test_idx], y[test_idx]

    client_indices = _split_clients_stratified(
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
    for cid, idx in enumerate(client_indices):
        rel = f"clients/client_{cid:05d}/train.npz"
        _write_npz(out_root / rel, x_train[idx], y_train[idx])
        clients.append(
            {
                "client_id": cid,
                "center_id": 0,
                "center_name": "seu_iot",
                "train_npz": rel,
                "n_samples": int(len(idx)),
            }
        )

    _write_npz(out_root / "global" / "test.npz", x_test, y_test)

    manifest: Dict[str, object] = {
        "version": 1,
        "dataset": args.out_name,
        "source_dataset": "SEU-IoT",
        "n_centers": 1,
        "centers": [{"center_id": 0, "center_name": "seu_iot"}],
        "n_clients": int(args.n_clients),
        "clients": clients,
        "num_classes": int(len(class_names)),
        "class_names": class_names,
        "input_shape": [1, 28, 28],
        "global_test_npz": "global/test.npz",
        "source": {
            "csv_path": str(csv_path),
            "label_col": label_col,
            "n_rows_total": int(len(df)),
            "n_rows_keep": int(len(y)),
            "n_features_after_encode": int(x_vals.shape[1]),
            "n_rows_train": int(len(train_idx)),
            "n_rows_test": int(len(test_idx)),
        },
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[done] wrote: {out_root / 'manifest.json'}")
    print(f"[done] n_clients={args.n_clients}, train={x_train.shape[0]}, test={x_test.shape[0]}, classes={len(class_names)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
