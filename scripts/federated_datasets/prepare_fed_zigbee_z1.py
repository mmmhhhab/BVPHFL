#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare federated Zigbee Zolertia Z1 dataset (local-file-first).

由于该数据集公开镜像不稳定，本脚本默认读取本地 CSV。
可选：通过 --source-url 下载单个 CSV（若你已有可直链）。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import zipfile
import io
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests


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


def detect_label_column(df: pd.DataFrame) -> str:
    cands = [
        "label",
        "Label",
        "attack",
        "Attack",
        "class",
        "Class",
        "target",
        "Target",
        "is_attack",
        "NotNoisy/Noisy",
        "notnoisy/noisy",
        "noisy",
        "is_noisy",
    ]
    for c in cands:
        if c in df.columns:
            return c
    raise ValueError(
        f"未检测到标签列。请提供包含标签字段的 CSV，当前列示例: {df.columns.tolist()[:30]}"
    )


def to_binary_labels(series: pd.Series, label_col: str = "") -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        num = pd.to_numeric(series, errors="coerce").fillna(0)
        # Zigbee 论文数据列 "NotNoisy/Noisy" 中：1=NotNoisy(正常), 0=Noisy(异常)
        if "notnoisy/noisy" in label_col.lower():
            return (num <= 0).astype(np.int64).values
        return (num > 0).astype(np.int64).values
    s = series.astype(str).str.lower()
    normal_keys = {"normal", "benign", "0", "false", "legit"}
    return (~s.isin(normal_keys)).astype(np.int64).values


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="datasets")
    ap.add_argument("--out-name", type=str, default="fed_zigbee_z1_4c")
    ap.add_argument("--n-clients", type=int, default=4)
    ap.add_argument("--per-client-train", type=int, default=1200)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv-path", type=str, default="")
    ap.add_argument("--zip-path", type=str, default="")
    ap.add_argument("--zip-member-keyword", type=str, default="Processed & Randomized")
    ap.add_argument("--source-url", type=str, default="")
    ap.add_argument("--label-col", type=str, default="")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    raw_dir = data_root / "ZIGBEE_Z1_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.csv_path) if args.csv_path else (raw_dir / "zigbee_z1.csv")

    if not csv_path.exists() and not args.zip_path:
        if args.source_url:
            print(f"[download] {args.source_url} -> {csv_path}")
            with requests.get(args.source_url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(csv_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
        else:
            raise FileNotFoundError(
                f"未找到源文件: {csv_path}\n"
                "请提供 --csv-path 或 --source-url。"
            )

    if args.zip_path:
        zip_path = Path(args.zip_path)
        if not zip_path.exists():
            raise FileNotFoundError(f"--zip-path 不存在: {zip_path}")
        frames: List[pd.DataFrame] = []
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [
                n
                for n in zf.namelist()
                if n.lower().endswith(".csv")
                and (args.zip_member_keyword.lower() in n.lower())
            ]
            if not members:
                # 回退：取 zip 内全部 csv
                members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not members:
                raise ValueError(f"zip 内未发现 csv: {zip_path}")
            print(f"[zip] members={len(members)}")
            for m in members:
                with zf.open(m, "r") as fp:
                    frames.append(pd.read_csv(io.BytesIO(fp.read())))
        df = pd.concat(frames, axis=0, ignore_index=True)
    else:
        df = pd.read_csv(csv_path)

    label_col = args.label_col if args.label_col else detect_label_column(df)
    if label_col not in df.columns:
        raise ValueError(f"--label-col={label_col} 不在列中: {df.columns.tolist()}")
    y = to_binary_labels(df[label_col], label_col=label_col)
    x_df = df.drop(columns=[label_col])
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
        rel = f"clients/client_{cid:05d}/train.npz"
        write_npz(out_root / rel, x_train[local_idx], y_train[local_idx])
        clients.append(
            {
                "client_id": cid,
                "center_id": 0,
                "center_name": "zigbee_z1",
                "train_npz": rel,
                "n_samples": int(len(local_idx)),
            }
        )

    write_npz(out_root / "global" / "test.npz", x_test, y_test)

    manifest: Dict[str, object] = {
        "version": 1,
        "dataset": args.out_name,
        "source_dataset": "Zigbee Zolertia Z1",
        "n_centers": 1,
        "centers": [{"center_id": 0, "center_name": "zigbee_z1"}],
        "n_clients": int(args.n_clients),
        "clients": clients,
        "num_classes": 2,
        "class_names": ["normal", "attack"],
        "input_shape": [1, 28, 28],
        "global_test_npz": "global/test.npz",
        "source": {
            "csv_path": str(csv_path) if str(csv_path) else "",
            "zip_path": str(args.zip_path) if args.zip_path else "",
            "zip_member_keyword": str(args.zip_member_keyword) if args.zip_path else "",
            "label_col": label_col,
            "n_rows_total": int(len(df)),
            "n_features_raw": int(x_num.shape[1]),
        },
    }
    (out_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[done] wrote: {out_root / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
