#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare federated NF-UQ-NIDS dataset (binary intrusion classification).

说明：
- 默认尝试从 UQ RDM GraphQL 获取临时下载链接；
- 若当前网络无法访问其对象存储，请手动下载 zip 并用 --zip-path 指定。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import urllib.parse
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests


UQ_GRAPHQL = "https://api.rdm.uq.edu.au/graphql"
DEFAULT_UUID = "e2412450-ef9c-11ed-827d-e762de186848"  # NF-UQ-NIDS-v2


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


def fetch_download_url(dataset_uuid: str) -> str:
    q = """
    query DatasetFileDownloadQuery($uuid: String!) {
      datasetDownloadDetails(uuid: $uuid) {
        uuid
        accessType
        packagingStatus
        url
      }
    }
    """
    r = requests.post(
        UQ_GRAPHQL,
        json={"query": q, "variables": {"uuid": dataset_uuid}},
        timeout=60,
    )
    r.raise_for_status()
    payload = r.json()
    details = ((payload.get("data") or {}).get("datasetDownloadDetails") or {})
    url = str(details.get("url") or "").strip()
    if not url:
        raise RuntimeError(f"无法获取下载链接: uuid={dataset_uuid}, resp={payload}")
    return url


def download_zip(url: str, dst: Path, s3_resolve_ip: str = "") -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if s3_resolve_ip:
        host = urllib.parse.urlparse(url).hostname or ""
        if host:
            cmd = [
                "curl",
                "-L",
                "-C",
                "-",
                "--resolve",
                f"{host}:443:{s3_resolve_ip}",
                "-o",
                str(dst),
                url,
            ]
            subprocess.check_call(cmd)
            return
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def detect_label_column(df: pd.DataFrame) -> str:
    cands = [
        "label", "Label", "attack", "Attack", "class", "Class", "binary_label", "target", "Target"
    ]
    for c in cands:
        if c in df.columns:
            return c
    raise ValueError(f"未找到标签列，可用列: {df.columns.tolist()[:30]} ...")


def to_binary_labels(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        return (pd.to_numeric(series, errors="coerce").fillna(0) > 0).astype(np.int64).values
    s = series.astype(str).str.lower()
    normal_keys = {"normal", "benign", "0", "false", "legit"}
    return (~s.isin(normal_keys)).astype(np.int64).values


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="datasets")
    ap.add_argument("--out-name", type=str, default="fed_nfuq_nids_4c")
    ap.add_argument("--n-clients", type=int, default=4)
    ap.add_argument("--per-client-train", type=int, default=1200)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset-uuid", type=str, default=DEFAULT_UUID)
    ap.add_argument("--zip-path", type=str, default="")
    ap.add_argument("--csv-in-zip", type=str, default="")
    ap.add_argument("--s3-resolve-ip", type=str, default="", help="S3 域名解析异常时，手工指定 IPv4（配合 curl --resolve）")
    ap.add_argument("--read-nrows", type=int, default=0, help="仅读取前 N 行（0=全量）")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    raw_dir = data_root / "NF_UQ_NIDS_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = Path(args.zip_path) if args.zip_path else (raw_dir / f"{args.dataset_uuid}.zip")

    if not zip_path.exists():
        if args.no_download:
            raise FileNotFoundError(
                f"缺少 zip: {zip_path}\n请手动下载后重试，或去掉 --no-download 自动尝试。"
            )
        print(f"[download] fetching url for uuid={args.dataset_uuid}")
        url = fetch_download_url(args.dataset_uuid)
        print(f"[download] {url[:120]}...")
        try:
            download_zip(url, zip_path, s3_resolve_ip=str(args.s3_resolve_ip or ""))
        except Exception as e:
            raise RuntimeError(
                "自动下载失败（常见原因：当前网络无法访问 UQ 对象存储）。\n"
                f"请手动下载后放到: {zip_path}\n原始错误: {e}"
            )

    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_members:
            raise ValueError(f"zip 内未发现 csv: {zip_path}")
        if args.csv_in_zip:
            if args.csv_in_zip not in csv_members:
                raise ValueError(f"--csv-in-zip={args.csv_in_zip} 不存在，候选: {csv_members[:20]}")
            member = args.csv_in_zip
        else:
            member = sorted(csv_members, key=lambda x: (("nfuq" not in x.lower()), len(x)))[0]
        print(f"[extract] csv member: {member}")
        with zf.open(member, "r") as fp:
            if int(args.read_nrows) > 0:
                df = pd.read_csv(fp, nrows=int(args.read_nrows))
            else:
                df = pd.read_csv(fp)

    label_col = detect_label_column(df)
    y = to_binary_labels(df[label_col])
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
        xx = x_train[local_idx]
        yy = y_train[local_idx]
        rel = f"clients/client_{cid:05d}/train.npz"
        write_npz(out_root / rel, xx, yy)
        clients.append(
            {
                "client_id": cid,
                "center_id": 0,
                "center_name": "nfuq_nids",
                "train_npz": rel,
                "n_samples": int(len(local_idx)),
            }
        )

    write_npz(out_root / "global" / "test.npz", x_test, y_test)

    manifest: Dict[str, object] = {
        "version": 1,
        "dataset": args.out_name,
        "source_dataset": "NF-UQ-NIDS",
        "n_centers": 1,
        "centers": [{"center_id": 0, "center_name": "nfuq_nids"}],
        "n_clients": int(args.n_clients),
        "clients": clients,
        "num_classes": 2,
        "class_names": ["normal", "attack"],
        "input_shape": [1, 28, 28],
        "global_test_npz": "global/test.npz",
        "source": {
            "zip_path": str(zip_path),
            "zip_member_csv": member,
            "dataset_uuid": args.dataset_uuid,
            "label_col": label_col,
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
