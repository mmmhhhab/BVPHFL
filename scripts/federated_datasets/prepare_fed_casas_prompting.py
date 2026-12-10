#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare federated CASAS Prompting dataset (smart-home activity, non-security).

Source:
  datasets/CASAS_raw/prompting.zip

Output:
  datasets/fed_casas_prompting_4c/
    manifest.json
    clients/client_00000/train.npz
    ...
    global/test.npz

Default task:
  label = activityID (8-class activity recognition)
Optional:
  --label-col class  (binary prompt-needed prediction)
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def _extract_arff_schema_and_rows(arff_text: str) -> Tuple[List[str], List[List[str]]]:
    cols: List[str] = []
    in_data = False
    rows: List[List[str]] = []
    for raw in arff_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        low = line.lower()
        if low.startswith("@attribute"):
            # @attribute <name> <type>
            parts = line.split(None, 2)
            if len(parts) >= 3:
                cols.append(parts[1])
            continue
        if low.startswith("@data"):
            in_data = True
            continue
        if in_data:
            rows.append([x.strip() for x in line.split(",")])
    return cols, rows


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="datasets")
    ap.add_argument("--raw-zip", type=str, default="datasets/CASAS_raw/prompting.zip")
    ap.add_argument("--out-name", type=str, default="fed_casas_prompting_4c")
    ap.add_argument("--n-clients", type=int, default=4)
    ap.add_argument("--per-client-train", type=int, default=800)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label-col", type=str, default="activityID", choices=["activityID", "class"])
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    raw_zip = Path(args.raw_zip)
    if not raw_zip.exists():
        raise FileNotFoundError(f"找不到 CASAS prompting 压缩包: {raw_zip}")

    with zipfile.ZipFile(raw_zip, "r") as zf:
        arff_member = None
        for name in zf.namelist():
            if name.lower().endswith(".arff"):
                arff_member = name
                break
        if arff_member is None:
            raise FileNotFoundError(f"{raw_zip} 内未找到 .arff 文件")
        arff_text = zf.read(arff_member).decode("latin1", errors="ignore")

    cols, rows = _extract_arff_schema_and_rows(arff_text)
    if not cols or not rows:
        raise RuntimeError("CASAS prompting 解析失败：未读取到 schema 或数据")
    df = pd.DataFrame(rows, columns=cols)
    df = df.replace("?", np.nan)

    if args.label_col not in df.columns:
        raise ValueError(f"label 列不存在: {args.label_col}, 可用: {list(df.columns)}")

    y_raw = df[args.label_col]
    x_df = df.drop(columns=[args.label_col])

    # 数值化 + one-hot
    for c in x_df.columns:
        x_df[c] = pd.to_numeric(x_df[c], errors="ignore")
    x_df = pd.get_dummies(x_df, dummy_na=True)
    x_df = x_df.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)

    if args.label_col == "activityID":
        y_num = pd.to_numeric(y_raw, errors="coerce")
        keep = y_num.notna().values
        y_vals = y_num[keep].astype(int).values
        x_vals = x_df.values[keep]
        classes_sorted = sorted(set(int(v) for v in y_vals.tolist()))
        class_to_idx = {c: i for i, c in enumerate(classes_sorted)}
        y = np.asarray([class_to_idx[int(v)] for v in y_vals], dtype=np.int64)
        class_names = [f"activity_{c}" for c in classes_sorted]
    else:
        # binary class (0/1)
        y_num = pd.to_numeric(y_raw, errors="coerce").fillna(0).astype(int)
        keep = y_num.notna().values
        x_vals = x_df.values[keep]
        y = (y_num.values[keep] > 0).astype(np.int64)
        class_names = ["no_prompt", "prompt_needed"]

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

    out_root = Path(args.data_root) / args.out_name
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
                "center_name": "casas_prompting",
                "train_npz": rel,
                "n_samples": int(len(idx)),
            }
        )

    _write_npz(out_root / "global" / "test.npz", x_test, y_test)

    manifest: Dict[str, object] = {
        "version": 1,
        "dataset": args.out_name,
        "source_dataset": "CASAS Prompting",
        "task": f"label={args.label_col}",
        "n_centers": 1,
        "centers": [{"center_id": 0, "center_name": "casas_prompting"}],
        "n_clients": int(args.n_clients),
        "clients": clients,
        "num_classes": int(len(class_names)),
        "class_names": class_names,
        "input_shape": [1, 28, 28],
        "global_test_npz": "global/test.npz",
        "source": {
            "raw_zip": str(raw_zip),
            "arff_member": arff_member,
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
