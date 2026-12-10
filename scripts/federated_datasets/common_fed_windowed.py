#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Common helpers for federated wearable/physiology dataset preparation."""
from __future__ import annotations

import json
import pickle
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def encode_to_image28(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    n, d = x.shape
    tgt = 28 * 28
    out = np.zeros((n, tgt), dtype=np.float32)
    keep = min(d, tgt)
    out[:, :keep] = x[:, :keep]
    return out.reshape(n, 1, 28, 28)


def write_npz(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), x=x.astype(np.float32), y=y.astype(np.int64))


def chunk_list(values: Sequence[int], n_chunks: int) -> List[List[int]]:
    out = [[] for _ in range(n_chunks)]
    for i, v in enumerate(values):
        out[i % n_chunks].append(int(v))
    return out


def parse_drop_cols(raw: str) -> List[str]:
    if not raw.strip():
        return []
    return [p.strip() for p in raw.split(",") if p.strip()]


def normalize_with_train_stats(x_train: np.ndarray, x_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if x_train.size == 0:
        return x_train.astype(np.float32), x_test.astype(np.float32)
    mean = np.nanmean(x_train, axis=0, keepdims=True).astype(np.float32)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    x_train = np.where(np.isfinite(x_train), x_train, mean)
    x_test = np.where(np.isfinite(x_test), x_test, mean)
    std = np.nanstd(x_train, axis=0, keepdims=True).astype(np.float32)
    std = np.where(std > 1e-8, std, 1.0).astype(np.float32)
    return ((x_train - mean) / std).astype(np.float32), ((x_test - mean) / std).astype(np.float32)


def df_to_xy(df: pd.DataFrame, label_col: str, drop_cols: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    if label_col not in df.columns:
        raise KeyError(f"label column not found: {label_col}; columns={list(df.columns)}")
    labels = pd.Categorical(df[label_col].astype(str))
    y = labels.codes.astype(np.int64)
    ignore = set(drop_cols) | {label_col}
    feat_cols = [c for c in df.columns if c not in ignore and pd.api.types.is_numeric_dtype(df[c])]
    if not feat_cols:
        raise RuntimeError("no numeric feature columns found after filtering")
    x = df[feat_cols].to_numpy(dtype=np.float32)
    class_names = [str(v) for v in labels.categories.tolist()]
    return x, y, class_names


def try_load_subject_file(path: Path, label_col: str, drop_cols: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    suffix = path.suffix.lower()
    if suffix == ".npz":
        data = np.load(path, allow_pickle=True)
        x = data.get("x")
        if x is None:
            x = data.get("X")
        if x is None:
            x = data.get("features")
        y = data.get("y")
        if y is None:
            y = data.get("Y")
        if y is None:
            y = data.get("labels")
        if x is None or y is None:
            raise RuntimeError(f"npz file must contain x/y or features/labels: {path}")
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y)
        if y.dtype.kind not in {"i", "u"}:
            labels = pd.Categorical(y.astype(str))
            y = labels.codes.astype(np.int64)
            class_names = [str(v) for v in labels.categories.tolist()]
        else:
            y = y.astype(np.int64)
            class_names = [str(v) for v in sorted(np.unique(y).tolist())]
        if x.ndim > 2:
            x = x.reshape(x.shape[0], -1)
        return x, y, class_names
    if suffix in {".csv", ".tsv"}:
        sep = "\t" if suffix == ".tsv" else ","
        df = pd.read_csv(path, sep=sep)
        return df_to_xy(df, label_col=label_col, drop_cols=drop_cols)
    if suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(path)
        return df_to_xy(df, label_col=label_col, drop_cols=drop_cols)
    if suffix in {".pkl", ".pickle"}:
        with path.open("rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, pd.DataFrame):
            return df_to_xy(obj, label_col=label_col, drop_cols=drop_cols)
        if isinstance(obj, dict):
            if all(k in obj for k in ("x", "y")):
                x = np.asarray(obj["x"], dtype=np.float32)
                y = np.asarray(obj["y"], dtype=np.int64)
                if x.ndim > 2:
                    x = x.reshape(x.shape[0], -1)
                return x, y, [str(v) for v in sorted(np.unique(y).tolist())]
            if all(k in obj for k in ("features", "labels")):
                x = np.asarray(obj["features"], dtype=np.float32)
                y = np.asarray(obj["labels"])
                if y.dtype.kind not in {"i", "u"}:
                    labels = pd.Categorical(y.astype(str))
                    y = labels.codes.astype(np.int64)
                    class_names = [str(v) for v in labels.categories.tolist()]
                else:
                    y = y.astype(np.int64)
                    class_names = [str(v) for v in sorted(np.unique(y).tolist())]
                if x.ndim > 2:
                    x = x.reshape(x.shape[0], -1)
                return x, y, class_names
        raise RuntimeError(
            f"unsupported pickle payload for {path}; expected DataFrame or dict with x/y or features/labels"
        )
    raise RuntimeError(f"unsupported subject file type: {path}")


def discover_subject_files(raw_root: Path, patterns: Sequence[str]) -> List[Path]:
    files: List[Path] = []
    for pat in patterns:
        files.extend(sorted(raw_root.rglob(pat)))
    seen = set()
    uniq: List[Path] = []
    for p in files:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        uniq.append(p)
    return uniq


def split_subject_data(
    x: np.ndarray,
    y: np.ndarray,
    test_ratio: float,
    rng: np.random.RandomState,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = int(x.shape[0])
    idx = np.arange(n)
    rng.shuffle(idx)
    n_test = int(round(n * float(test_ratio)))
    if n >= 2:
        n_test = min(max(n_test, 1), n - 1)
    else:
        n_test = 0
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    if train_idx.size == 0:
        train_idx, test_idx = idx, np.asarray([], dtype=np.int64)
    return x[train_idx], y[train_idx], x[test_idx], y[test_idx]


def materialize_grouped_dataset(
    *,
    out_root: Path,
    dataset_name: str,
    source_dataset: str,
    center_name: str,
    class_names: Sequence[str],
    subject_records: List[Dict[str, object]],
    n_clients: int,
    seed: int,
    source_meta: Optional[Dict[str, object]] = None,
    clean: bool = False,
) -> Dict[str, object]:
    if clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    subjects = list(range(len(subject_records)))
    rng = np.random.RandomState(seed)
    rng.shuffle(subjects)
    n_clients = min(max(1, int(n_clients)), len(subjects))
    groups = [g for g in chunk_list(subjects, n_clients) if g]

    clients = []
    for cid, grp in enumerate(groups):
        xs, ys, subj_names = [], [], []
        for sid in grp:
            rec = subject_records[sid]
            xs.append(np.asarray(rec["x_train"], dtype=np.float32))
            ys.append(np.asarray(rec["y_train"], dtype=np.int64))
            subj_names.append(str(rec["subject_name"]))
        xx = np.concatenate(xs, axis=0)
        yy = np.concatenate(ys, axis=0)
        rel = f"clients/client_{cid:05d}/train.npz"
        write_npz(out_root / rel, xx, yy)
        clients.append({
            "client_id": cid,
            "center_id": 0,
            "center_name": center_name,
            "subject_names": subj_names,
            "train_npz": rel,
        })

    test_x = np.concatenate([np.asarray(r["x_test"], dtype=np.float32) for r in subject_records], axis=0)
    test_y = np.concatenate([np.asarray(r["y_test"], dtype=np.int64) for r in subject_records], axis=0)
    write_npz(out_root / "global" / "test.npz", test_x, test_y)

    manifest: Dict[str, object] = {
        "version": 1,
        "dataset": dataset_name,
        "source_dataset": source_dataset,
        "n_centers": 1,
        "centers": [{"center_id": 0, "center_name": center_name}],
        "n_clients": len(clients),
        "clients": clients,
        "num_classes": len(class_names),
        "class_names": list(class_names),
        "input_shape": [1, 28, 28],
        "global_test_npz": "global/test.npz",
        "split": {"seed": int(seed)},
        "source": source_meta or {},
    }
    with (out_root / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest
