#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare federated WISDM smartphone sensor dataset (real-world mobile).

Source:
  https://www.cis.fordham.edu/wisdm/includes/datasets/latest/WISDM_ar_latest.tar.gz

Output:
  datasets/fed_wisdm_xxx/
    manifest.json
    clients/client_00000/train.npz
    ...
    global/test.npz

Encoding:
  Raw 3-axis window -> flatten (window_size*3) -> pad/truncate to 784 -> (1,28,28)
"""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


WISDM_URL = "https://www.cis.fordham.edu/wisdm/includes/datasets/latest/WISDM_ar_latest.tar.gz"


def download_if_missing(dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {WISDM_URL} -> {dst}")
    urllib.request.urlretrieve(WISDM_URL, str(dst))


def ensure_extracted(tar_path: Path, out_dir: Path) -> Path:
    marker = out_dir / "WISDM_ar_v1.1" / "WISDM_ar_v1.1_raw.txt"
    if marker.exists():
        return marker
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(out_dir)
    if not marker.exists():
        # fallback search
        cands = list(out_dir.rglob("WISDM_ar_v1.1_raw.txt"))
        if not cands:
            raise FileNotFoundError(f"Cannot find WISDM raw file after extraction: {out_dir}")
        return cands[0]
    return marker


def parse_raw(path: Path) -> List[Tuple[int, str, int, float, float, float]]:
    rows: List[Tuple[int, str, int, float, float, float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.endswith(";"):
                line = line[:-1]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 6:
                continue
            try:
                user = int(parts[0])
                act = parts[1]
                ts = int(parts[2])
                x = float(parts[3])
                y = float(parts[4])
                z = float(parts[5])
            except Exception:
                continue
            rows.append((user, act, ts, x, y, z))
    return rows


def window_to_image28(arr_xyz: np.ndarray) -> np.ndarray:
    # arr_xyz shape: (T, 3)
    flat = arr_xyz.reshape(-1).astype(np.float32)  # (3*T,)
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="datasets")
    ap.add_argument("--out-name", type=str, default="fed_wisdm_8c")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-clients", type=int, default=8, help="0 表示每个 user 一个 client")
    ap.add_argument("--window-size", type=int, default=200)
    ap.add_argument("--window-step", type=int, default=100)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--max-windows-per-user", type=int, default=0, help="0=不限制")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    rng = np.random.RandomState(args.seed)
    data_root = Path(args.data_root)
    raw_root = data_root / "WISDM_raw"
    tar_path = raw_root / "wisdm_ar_latest.tar.gz"
    download_if_missing(tar_path)
    raw_file = ensure_extracted(tar_path, raw_root)

    rows = parse_raw(raw_file)
    if not rows:
        raise RuntimeError(f"No valid rows parsed from {raw_file}")

    # user -> activity -> list[(ts,x,y,z)]
    by_user_act: Dict[int, Dict[str, List[Tuple[int, float, float, float]]]] = defaultdict(lambda: defaultdict(list))
    for user, act, ts, x, y, z in rows:
        by_user_act[user][act].append((ts, x, y, z))

    act_names = sorted({act for _, act_map in by_user_act.items() for act in act_map.keys()})
    act_to_idx = {a: i for i, a in enumerate(act_names)}

    # Build windows per user
    user_train: Dict[int, List[Tuple[np.ndarray, int]]] = defaultdict(list)
    user_test: Dict[int, List[Tuple[np.ndarray, int]]] = defaultdict(list)
    ws = int(args.window_size)
    st = int(args.window_step)
    max_win = int(args.max_windows_per_user or 0)

    for user in sorted(by_user_act.keys()):
        samples: List[Tuple[np.ndarray, int]] = []
        for act, recs in by_user_act[user].items():
            recs = sorted(recs, key=lambda t: t[0])
            arr = np.asarray([[r[1], r[2], r[3]] for r in recs], dtype=np.float32)  # (N,3)
            if arr.shape[0] < ws:
                continue
            for i in range(0, arr.shape[0] - ws + 1, st):
                w = arr[i:i + ws]
                x = window_to_image28(w)
                y = act_to_idx[act]
                samples.append((x, y))
        if not samples:
            continue
        rng.shuffle(samples)
        if max_win > 0:
            samples = samples[:max_win]
        n_test = int(round(len(samples) * float(args.test_ratio)))
        n_test = min(max(n_test, 1), max(len(samples) - 1, 1)) if len(samples) >= 2 else 0
        test_part = samples[:n_test]
        train_part = samples[n_test:]
        if not train_part:
            train_part, test_part = samples, []
        user_train[user].extend(train_part)
        user_test[user].extend(test_part)

    users = sorted(user_train.keys())
    if not users:
        raise RuntimeError("No users with train windows produced; try smaller window-size/step.")

    if int(args.n_clients) <= 0:
        user_groups = [[u] for u in users]
    else:
        n_clients = min(int(args.n_clients), len(users))
        rng.shuffle(users)
        user_groups = [g for g in chunk_list(users, n_clients) if g]

    out_root = data_root / args.out_name
    if args.clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    clients = []
    cid = 0
    for grp in user_groups:
        xs = []
        ys = []
        for u in grp:
            for x, y in user_train[u]:
                xs.append(x)
                ys.append(y)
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
                "center_name": "wisdm",
                "user_ids": [int(v) for v in grp],
                "train_npz": rel,
            }
        )
        cid += 1

    # global test
    xs = []
    ys = []
    for u in sorted(user_test.keys()):
        for x, y in user_test[u]:
            xs.append(x)
            ys.append(y)
    if xs:
        x_test = np.stack(xs, axis=0).astype(np.float32)
        y_test = np.asarray(ys, dtype=np.int64)
    else:
        x_test = np.zeros((0, 1, 28, 28), dtype=np.float32)
        y_test = np.zeros((0,), dtype=np.int64)
    write_npz(out_root / "global" / "test.npz", x_test, y_test)

    manifest = {
        "version": 1,
        "dataset": args.out_name,
        "source_dataset": "WISDM_ar_v1.1_raw",
        "n_centers": 1,
        "centers": [{"center_id": 0, "center_name": "wisdm"}],
        "n_clients": len(clients),
        "clients": clients,
        "num_classes": len(act_names),
        "class_names": act_names,
        "input_shape": [1, 28, 28],
        "global_test_npz": "global/test.npz",
        "split": {
            "seed": int(args.seed),
            "window_size": ws,
            "window_step": st,
            "test_ratio": float(args.test_ratio),
            "max_windows_per_user": max_win,
        },
        "source": {
            "raw_file": str(raw_file),
            "n_rows": len(rows),
            "n_users": len(users),
        },
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    n_train = sum(int(np.load(out_root / c["train_npz"], allow_pickle=False)["x"].shape[0]) for c in clients)
    print(f"[done] wrote {out_root}/manifest.json")
    print(f"[done] n_clients={len(clients)}, train_windows={n_train}, test_windows={x_test.shape[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

