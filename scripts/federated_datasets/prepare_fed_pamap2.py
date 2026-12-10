#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare federated PAMAP2 dataset (wearable sensor, real-world).

Source (auto-download if missing):
  https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip

Output:
  datasets/fed_pamap2_8c/
    manifest.json
    clients/client_00000/train.npz
    ...
    global/test.npz

Encoding:
  Sensor window (T, D) -> flatten -> pad/truncate to 784 -> (1, 28, 28)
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


PAMAP2_URLS = [
    "https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00231/PAMAP2_Dataset.zip",
]

ACTIVITY_NAME = {
    1: "lying",
    2: "sitting",
    3: "standing",
    4: "walking",
    5: "running",
    6: "cycling",
    7: "nordic_walking",
    9: "watching_tv",
    10: "computer_work",
    11: "car_driving",
    12: "ascending_stairs",
    13: "descending_stairs",
    16: "vacuum_cleaning",
    17: "ironing",
    18: "folding_laundry",
    19: "house_cleaning",
    20: "playing_soccer",
    24: "rope_jumping",
}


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
    for url in PAMAP2_URLS:
        try:
            print(f"[download] {url} -> {dst}")
            urllib.request.urlretrieve(url, str(dst))
            if dst.exists() and dst.stat().st_size > 0 and _is_valid_zip(dst):
                return
        except Exception as e:
            last_err = e
            print(f"[warn] failed: {url} ({e})")
    raise RuntimeError(f"Failed to download PAMAP2 zip: {last_err}")


def ensure_extracted(zip_path: Path, out_dir: Path) -> Path:
    marker = out_dir / "PAMAP2_Dataset" / "Protocol"
    if marker.exists():
        return marker
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    nested_zip = out_dir / "PAMAP2_Dataset.zip"
    if nested_zip.exists():
        nested_root = out_dir / "PAMAP2_Dataset"
        if not nested_root.exists():
            nested_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(nested_zip, "r") as zf:
            zf.extractall(out_dir)
    if marker.exists():
        return marker
    # fallback
    cands = list(out_dir.rglob("Protocol"))
    for p in cands:
        if p.is_dir():
            return p
    raise FileNotFoundError(f"Cannot find PAMAP2 Protocol dir in {out_dir}")


def encode_to_image28(win_td: np.ndarray) -> np.ndarray:
    flat = win_td.reshape(-1).astype(np.float32)
    target = 28 * 28
    if flat.shape[0] >= target:
        vec = flat[:target]
    else:
        vec = np.zeros((target,), dtype=np.float32)
        vec[: flat.shape[0]] = flat
    return vec.reshape(1, 28, 28)


def write_npz(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), x=x.astype(np.float32), y=y.astype(np.int64))


def chunk_list(values: List[int], n_chunks: int) -> List[List[int]]:
    out = [[] for _ in range(n_chunks)]
    for i, v in enumerate(values):
        out[i % n_chunks].append(v)
    return out


def split_list(values: List[Tuple[np.ndarray, int]], n_parts: int) -> List[List[Tuple[np.ndarray, int]]]:
    if n_parts <= 1:
        return [list(values)]
    n = len(values)
    if n == 0:
        return [[] for _ in range(n_parts)]
    idx_chunks = np.array_split(np.arange(n), n_parts)
    out: List[List[Tuple[np.ndarray, int]]] = []
    for idx in idx_chunks:
        if len(idx) == 0:
            out.append([])
        else:
            out.append([values[int(i)] for i in idx.tolist()])
    return out


def _impute_and_norm(feat: np.ndarray) -> np.ndarray:
    # feat: (N, D), may contain NaN
    col_mean = np.nanmean(feat, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
    inds = np.where(~np.isfinite(feat))
    if inds[0].size:
        feat = feat.copy()
        feat[inds] = np.take(col_mean, inds[1])
    mean = feat.mean(axis=0, keepdims=True).astype(np.float32)
    std = feat.std(axis=0, keepdims=True).astype(np.float32)
    std = np.where(std > 1e-8, std, 1.0).astype(np.float32)
    return ((feat - mean) / std).astype(np.float32)


def load_subject_windows(
    dat_path: Path,
    window_size: int,
    window_step: int,
    max_windows_per_subject: int,
    rng: np.random.RandomState,
) -> Tuple[List[np.ndarray], List[int]]:
    arr = np.genfromtxt(str(dat_path), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 4:
        return [], []
    labels = arr[:, 1].astype(np.int64)
    # use all sensor channels except timestamp(0) + activity_id(1)
    feat = arr[:, 2:].astype(np.float32)
    valid = labels > 0
    labels = labels[valid]
    feat = feat[valid]
    if labels.shape[0] < window_size:
        return [], []

    feat = _impute_and_norm(feat)

    # split into contiguous same-label segments
    windows: List[np.ndarray] = []
    y: List[int] = []
    start = 0
    n = labels.shape[0]
    while start < n:
        lab = int(labels[start])
        end = start + 1
        while end < n and int(labels[end]) == lab:
            end += 1
        seg = feat[start:end]
        if seg.shape[0] >= window_size:
            for i in range(0, seg.shape[0] - window_size + 1, window_step):
                w = seg[i:i + window_size]
                windows.append(encode_to_image28(w))
                y.append(lab)
        start = end

    if max_windows_per_subject > 0 and len(windows) > max_windows_per_subject:
        idx = np.arange(len(windows))
        rng.shuffle(idx)
        idx = idx[:max_windows_per_subject]
        windows = [windows[i] for i in idx]
        y = [y[i] for i in idx]

    return windows, y


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="datasets")
    ap.add_argument("--out-name", type=str, default="fed_pamap2_8c")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-clients", type=int, default=8, help="0 表示每个 subject 一个 client")
    ap.add_argument("--window-size", type=int, default=15)
    ap.add_argument("--window-step", type=int, default=7)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--max-windows-per-subject", type=int, default=4000, help="0=不限制")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    rng = np.random.RandomState(args.seed)
    data_root = Path(args.data_root)
    raw_root = data_root / "PAMAP2_raw"
    zip_path = raw_root / "pamap2.zip"
    download_if_missing(zip_path)
    protocol_dir = ensure_extracted(zip_path, raw_root)

    subject_files = sorted(protocol_dir.glob("subject*.dat"))
    if not subject_files:
        raise RuntimeError(f"No subject*.dat found under {protocol_dir}")

    subject_train: Dict[int, List[Tuple[np.ndarray, int]]] = {}
    subject_test: Dict[int, List[Tuple[np.ndarray, int]]] = {}
    label_ids = set()

    ws = int(args.window_size)
    st = int(args.window_step)
    max_win = int(args.max_windows_per_subject or 0)

    for sf in subject_files:
        # subject101.dat -> 101
        sid = int(sf.stem.replace("subject", ""))
        x_list, y_list = load_subject_windows(sf, ws, st, max_win, rng)
        if not x_list:
            continue
        idx = np.arange(len(x_list))
        rng.shuffle(idx)
        n_test = int(round(len(idx) * float(args.test_ratio)))
        n_test = min(max(n_test, 1), max(len(idx) - 1, 1)) if len(idx) >= 2 else 0
        test_idx = idx[:n_test]
        train_idx = idx[n_test:]
        if train_idx.size == 0:
            train_idx, test_idx = idx, np.asarray([], dtype=np.int64)
        subject_train[sid] = [(x_list[i], int(y_list[i])) for i in train_idx]
        subject_test[sid] = [(x_list[i], int(y_list[i])) for i in test_idx]
        label_ids.update(int(y_list[i]) for i in idx.tolist())

    subjects = sorted(subject_train.keys())
    if not subjects:
        raise RuntimeError("No usable subject windows produced.")

    requested_clients = int(args.n_clients)
    if requested_clients <= 0:
        groups = [[s] for s in subjects]
        shard_plan = None
    elif requested_clients <= len(subjects):
        n_clients = requested_clients
        rng.shuffle(subjects)
        groups = [g for g in chunk_list(subjects, n_clients) if g]
        shard_plan = None
    else:
        # 当请求客户端数大于 subject 数时，按 subject 内部窗口切分为多个 shard，
        # 以支持 16/32 client 的可扩展性实验。
        sample_counts = {sid: len(subject_train.get(sid, [])) for sid in subjects}
        shard_counts = {sid: 1 for sid in subjects}
        extra = requested_clients - len(subjects)
        while extra > 0:
            sid = max(
                subjects,
                key=lambda s: sample_counts.get(s, 0) / max(1, shard_counts.get(s, 1)),
            )
            shard_counts[sid] += 1
            extra -= 1
        shard_plan = {sid: split_list(subject_train.get(sid, []), shard_counts[sid]) for sid in subjects}
        groups = []

    out_root = data_root / args.out_name
    if args.clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    label_sorted = sorted(label_ids)
    lab2idx = {lab: i for i, lab in enumerate(label_sorted)}
    class_names = [ACTIVITY_NAME.get(lab, f"act_{lab}") for lab in label_sorted]

    clients = []
    cid = 0
    if shard_plan is None:
        for grp in groups:
            xs = []
            ys = []
            for sid in grp:
                for x, y in subject_train.get(sid, []):
                    xs.append(x)
                    ys.append(lab2idx[int(y)])
            if not xs:
                continue
            xx = np.stack(xs, axis=0).astype(np.float32)
            yy = np.asarray(ys, dtype=np.int64)
            rel = f"clients/client_{cid:05d}/train.npz"
            write_npz(out_root / rel, xx, yy)
            clients.append(
                {
                    "client_id": cid,
                    "center_id": 0,
                    "center_name": "pamap2",
                    "subject_ids": [int(v) for v in grp],
                    "train_npz": rel,
                }
            )
            cid += 1
    else:
        for sid in subjects:
            parts = shard_plan.get(sid, [])
            total_parts = len(parts)
            for part_idx, part in enumerate(parts):
                if not part:
                    continue
                xs = [x for x, _ in part]
                ys = [lab2idx[int(y)] for _, y in part]
                xx = np.stack(xs, axis=0).astype(np.float32)
                yy = np.asarray(ys, dtype=np.int64)
                rel = f"clients/client_{cid:05d}/train.npz"
                write_npz(out_root / rel, xx, yy)
                clients.append(
                    {
                        "client_id": cid,
                        "center_id": 0,
                        "center_name": "pamap2",
                        "subject_ids": [int(sid)],
                        "subject_shard": part_idx,
                        "subject_shard_count": total_parts,
                        "train_npz": rel,
                    }
                )
                cid += 1

    # global test
    xs = []
    ys = []
    for sid in sorted(subject_test.keys()):
        for x, y in subject_test[sid]:
            xs.append(x)
            ys.append(lab2idx[int(y)])
    if xs:
        x_test = np.stack(xs, axis=0).astype(np.float32)
        y_test = np.asarray(ys, dtype=np.int64)
    else:
        x_test = np.zeros((0, 1, 28, 28), dtype=np.float32)
        y_test = np.zeros((0,), dtype=np.int64)
    write_npz(out_root / "global" / "test.npz", x_test, y_test)

    manifest: Dict[str, object] = {
        "version": 1,
        "dataset": args.out_name,
        "source_dataset": "PAMAP2",
        "n_centers": 1,
        "centers": [{"center_id": 0, "center_name": "pamap2"}],
        "n_clients": len(clients),
        "clients": clients,
        "num_classes": len(label_sorted),
        "class_names": class_names,
        "label_ids": label_sorted,
        "input_shape": [1, 28, 28],
        "global_test_npz": "global/test.npz",
        "split": {
            "seed": int(args.seed),
            "window_size": ws,
            "window_step": st,
            "test_ratio": float(args.test_ratio),
            "max_windows_per_subject": max_win,
        },
        "source": {
            "zip_path": str(zip_path),
            "protocol_dir": str(protocol_dir),
            "subjects": [int(s) for s in sorted(subject_train.keys())],
        },
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    n_train = sum(int(np.load(out_root / c["train_npz"], allow_pickle=False)["x"].shape[0]) for c in clients)
    print(f"[done] wrote {out_root}/manifest.json")
    print(f"[done] n_clients={len(clients)}, train_windows={n_train}, test_windows={int(x_test.shape[0])}, classes={len(label_sorted)}")
    print(f"[done] class_names={class_names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
