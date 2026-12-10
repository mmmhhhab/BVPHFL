#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare federated PTB-XL dataset (real clinical ECG metadata/features).

We use PTB-XL+ engineered ECG features (ecgdeli) + PTB-XL metadata.
No raw waveform download is required.

Downloads:
  - PTB-XL metadata:
      https://physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv
  - PTB-XL+ features:
      https://physionet.org/files/ptb-xl-plus/1.0.1/features/ecgdeli_features.csv
  - PTB-XL+ labels:
      https://physionet.org/files/ptb-xl-plus/1.0.1/labels/12sl_statements.csv

Output:
  datasets/fed_ptbxl_8c/
    manifest.json
    clients/client_00000/train.npz
    ...
    global/test.npz

Encoding:
  feature vector -> pad/truncate to 784 -> (1, 28, 28)
"""

from __future__ import annotations

import argparse
import ast
import json
import shutil
import urllib.request
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


PTBXL_DB_URL = "https://physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv"
PTBXL_ECGDELI_URL = "https://physionet.org/files/ptb-xl-plus/1.0.1/features/ecgdeli_features.csv"
PTBXL_12SL_LABEL_URL = "https://physionet.org/files/ptb-xl-plus/1.0.1/labels/12sl_statements.csv"


def download_if_missing(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url} -> {dst}")
    urllib.request.urlretrieve(url, str(dst))
    if not dst.exists() or dst.stat().st_size <= 0:
        raise RuntimeError(f"Download failed: {url}")


def _first_label(statements_str: str) -> str:
    if not isinstance(statements_str, str) or not statements_str.strip():
        return ""
    try:
        vals = ast.literal_eval(statements_str)
        if isinstance(vals, list) and len(vals) > 0:
            return str(vals[0]).strip()
    except Exception:
        pass
    return ""


def encode_to_image28(x: np.ndarray) -> np.ndarray:
    # x: (N, D)
    n, d = x.shape
    tgt = 28 * 28
    if d >= tgt:
        out = x[:, :tgt]
    else:
        out = np.zeros((n, tgt), dtype=np.float32)
        out[:, :d] = x
    return out.reshape(n, 1, 28, 28).astype(np.float32)


def write_npz(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), x=x.astype(np.float32), y=y.astype(np.int64))


def chunk_list(values: List[int], n_chunks: int) -> List[List[int]]:
    out = [[] for _ in range(n_chunks)]
    for i, v in enumerate(values):
        out[i % n_chunks].append(v)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="datasets")
    ap.add_argument("--out-name", type=str, default="fed_ptbxl_8c")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-clients", type=int, default=8)
    ap.add_argument("--top-k-classes", type=int, default=6, help="按样本数保留前 K 个标签")
    ap.add_argument("--max-samples", type=int, default=30000, help="0=不限制")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    rng = np.random.RandomState(args.seed)
    data_root = Path(args.data_root)
    raw_root = data_root / "PTBXL_raw"
    raw_root.mkdir(parents=True, exist_ok=True)

    db_csv = raw_root / "ptbxl_database.csv"
    feat_csv = raw_root / "ecgdeli_features.csv"
    label_csv = raw_root / "12sl_statements.csv"

    download_if_missing(PTBXL_DB_URL, db_csv)
    download_if_missing(PTBXL_ECGDELI_URL, feat_csv)
    download_if_missing(PTBXL_12SL_LABEL_URL, label_csv)

    print("[load] csv files ...")
    db = pd.read_csv(db_csv)
    feat = pd.read_csv(feat_csv)
    lb = pd.read_csv(label_csv)

    if "ecg_id" not in feat.columns:
        raise ValueError("ecgdeli_features.csv missing ecg_id")
    if "ecg_id" not in lb.columns:
        raise ValueError("12sl_statements.csv missing ecg_id")
    if "ecg_id" not in db.columns:
        raise ValueError("ptbxl_database.csv missing ecg_id")

    lb["label_raw"] = lb["statements"].apply(_first_label)
    lb = lb[lb["label_raw"].astype(str) != ""]

    merged = feat.merge(lb[["ecg_id", "label_raw"]], on="ecg_id", how="inner")
    merged = merged.merge(db[["ecg_id", "patient_id"]], on="ecg_id", how="left")
    merged = merged.dropna(subset=["patient_id"])
    merged["patient_id"] = merged["patient_id"].astype(np.int64)

    # keep top-K labels for stable class distribution
    top_k = int(args.top_k_classes)
    vc = merged["label_raw"].value_counts()
    keep_labels = vc.head(top_k).index.tolist() if top_k > 0 else vc.index.tolist()
    merged = merged[merged["label_raw"].isin(keep_labels)].copy()
    if merged.empty:
        raise RuntimeError("No samples after top-k label filtering.")

    # optional sample cap
    max_samples = int(args.max_samples or 0)
    if max_samples > 0 and len(merged) > max_samples:
        merged = merged.sample(n=max_samples, random_state=args.seed)

    label_names = sorted(merged["label_raw"].unique().tolist())
    lab2idx = {k: i for i, k in enumerate(label_names)}
    merged["y"] = merged["label_raw"].map(lab2idx).astype(np.int64)

    # feature columns: numeric except ids/labels
    ignore = {"ecg_id", "patient_id", "label_raw", "y"}
    feat_cols = [c for c in merged.columns if c not in ignore]
    # keep numeric only
    feat_cols = [c for c in feat_cols if np.issubdtype(merged[c].dtype, np.number)]
    if not feat_cols:
        raise RuntimeError("No numeric features found in merged PTB-XL table.")

    df = merged[["patient_id", "y"] + feat_cols].copy()
    patients = sorted(df["patient_id"].unique().tolist())
    rng.shuffle(patients)

    # patient-level split: 80% train patients, 20% global test patients
    n_test_pat = int(round(len(patients) * 0.2))
    n_test_pat = min(max(n_test_pat, 1), max(len(patients) - 1, 1)) if len(patients) >= 2 else 0
    test_patients = set(patients[:n_test_pat])
    train_patients = [p for p in patients[n_test_pat:] if p not in test_patients]
    if not train_patients:
        train_patients = patients
        test_patients = set()

    train_df = df[df["patient_id"].isin(train_patients)].copy()
    test_df = df[df["patient_id"].isin(test_patients)].copy()

    # train stats for normalization
    x_train_raw = train_df[feat_cols].values.astype(np.float32)
    mean = np.nanmean(x_train_raw, axis=0, keepdims=True).astype(np.float32)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    x_train_raw = np.where(np.isfinite(x_train_raw), x_train_raw, mean)
    std = np.nanstd(x_train_raw, axis=0, keepdims=True).astype(np.float32)
    std = np.where(std > 1e-8, std, 1.0).astype(np.float32)
    x_train_raw = ((x_train_raw - mean) / std).astype(np.float32)

    x_test_raw = test_df[feat_cols].values.astype(np.float32) if not test_df.empty else np.zeros((0, len(feat_cols)), dtype=np.float32)
    if x_test_raw.size > 0:
        x_test_raw = np.where(np.isfinite(x_test_raw), x_test_raw, mean)
        x_test_raw = ((x_test_raw - mean) / std).astype(np.float32)

    y_train = train_df["y"].values.astype(np.int64)
    y_test = test_df["y"].values.astype(np.int64) if not test_df.empty else np.zeros((0,), dtype=np.int64)

    x_train_img = encode_to_image28(x_train_raw)
    x_test_img = encode_to_image28(x_test_raw) if x_test_raw.shape[0] > 0 else np.zeros((0, 1, 28, 28), dtype=np.float32)

    # group train patients to clients
    n_clients = min(max(1, int(args.n_clients)), len(train_patients))
    rng.shuffle(train_patients)
    patient_groups = [g for g in chunk_list(train_patients, n_clients) if g]

    out_root = data_root / args.out_name
    if args.clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # for fast patient -> row index lookup
    train_patient_series = train_df["patient_id"].values.astype(np.int64)

    clients = []
    cid = 0
    for grp in patient_groups:
        mask = np.isin(train_patient_series, np.asarray(grp, dtype=np.int64))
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
                "center_name": "ptbxl",
                "patient_ids": [int(v) for v in grp],
                "train_npz": rel,
            }
        )
        cid += 1

    write_npz(out_root / "global" / "test.npz", x_test_img, y_test)

    manifest: Dict[str, object] = {
        "version": 1,
        "dataset": args.out_name,
        "source_dataset": "PTB-XL(+features)",
        "n_centers": 1,
        "centers": [{"center_id": 0, "center_name": "ptbxl"}],
        "n_clients": len(clients),
        "clients": clients,
        "num_classes": len(label_names),
        "class_names": label_names,
        "input_shape": [1, 28, 28],
        "global_test_npz": "global/test.npz",
        "split": {
            "seed": int(args.seed),
            "top_k_classes": int(args.top_k_classes),
            "max_samples": int(args.max_samples),
            "train_patients": [int(v) for v in sorted(train_patients)],
            "test_patients": [int(v) for v in sorted(test_patients)],
        },
        "source": {
            "db_csv": str(db_csv),
            "feat_csv": str(feat_csv),
            "label_csv": str(label_csv),
            "n_rows_merged": int(merged.shape[0]),
            "n_features": int(len(feat_cols)),
        },
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    n_train = sum(int(np.load(out_root / c["train_npz"], allow_pickle=False)["x"].shape[0]) for c in clients)
    print(f"[done] wrote {out_root}/manifest.json")
    print(f"[done] n_clients={len(clients)}, train={n_train}, test={int(x_test_img.shape[0])}, classes={len(label_names)}")
    print(f"[done] class_names={label_names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
