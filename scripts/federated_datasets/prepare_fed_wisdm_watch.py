#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare federated WISDM 507 consumer wearable dataset.

Expected raw input:
  datasets/WISDM_507_raw/wisdm_sm_sw.zip
or
  datasets/WISDM_507_raw/wisdm-dataset.zip

This script uses the newer official 51-subject smartwatch dataset and, by
default, builds windows from watch accelerometer streams.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np


OUTER_ZIP = "wisdm_sm_sw.zip"
INNER_ZIP = "wisdm-dataset.zip"


def _is_valid_zip(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return zf.testzip() is None
    except Exception:
        return False


def ensure_inner_zip(raw_root: Path) -> Path:
    inner = raw_root / INNER_ZIP
    if inner.exists() and _is_valid_zip(inner):
        return inner
    outer = raw_root / OUTER_ZIP
    if not outer.exists():
        raise FileNotFoundError(f"missing raw archive: {outer}")
    if not _is_valid_zip(outer):
        raise RuntimeError(f"invalid zip file: {outer}")
    with zipfile.ZipFile(outer, "r") as zf:
        if INNER_ZIP not in zf.namelist():
            raise FileNotFoundError(f"{INNER_ZIP} not found inside {outer}")
        raw_root.mkdir(parents=True, exist_ok=True)
        with zf.open(INNER_ZIP, "r") as src, inner.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    if not _is_valid_zip(inner):
        raise RuntimeError(f"extracted inner zip is invalid: {inner}")
    return inner


def load_activity_map(zf: zipfile.ZipFile) -> Dict[str, str]:
    text = zf.read("wisdm-dataset/activity_key.txt").decode("utf-8", "ignore")
    out: Dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        left, right = [v.strip() for v in line.split("=", 1)]
        if right:
            out[right] = left
    if not out:
        raise RuntimeError("failed to parse activity_key.txt")
    return out


def parse_sensor_rows(handle: io.BufferedReader) -> List[Tuple[int, str, int, float, float, float]]:
    rows: List[Tuple[int, str, int, float, float, float]] = []
    for raw in io.TextIOWrapper(handle, encoding="utf-8", errors="ignore"):
        line = raw.strip()
        if not line:
            continue
        if line.endswith(";"):
            line = line[:-1]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 6:
            continue
        try:
            subject = int(parts[0])
            act_code = parts[1]
            ts = int(parts[2])
            x = float(parts[3])
            y = float(parts[4])
            z = float(parts[5])
        except Exception:
            continue
        rows.append((subject, act_code, ts, x, y, z))
    return rows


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


def normalize_with_train_stats(x_train: np.ndarray, x_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0, keepdims=True).astype(np.float32)
    std = x_train.std(axis=0, keepdims=True).astype(np.float32)
    std = np.where(std > 1e-8, std, 1.0).astype(np.float32)
    return ((x_train - mean) / std).astype(np.float32), ((x_test - mean) / std).astype(np.float32)


def build_subject_windows(
    rows: Iterable[Tuple[int, str, int, float, float, float]],
    act_name_by_code: Dict[str, str],
    window_size: int,
    window_step: int,
) -> Dict[int, List[Tuple[np.ndarray, str]]]:
    by_subject: Dict[int, Dict[str, List[Tuple[int, float, float, float]]]] = defaultdict(lambda: defaultdict(list))
    for subject, act_code, ts, x, y, z in rows:
        by_subject[subject][act_code].append((ts, x, y, z))

    out: Dict[int, List[Tuple[np.ndarray, str]]] = {}
    for subject, act_map in by_subject.items():
        samples: List[Tuple[np.ndarray, str]] = []
        for act_code, recs in act_map.items():
            act_name = act_name_by_code.get(act_code)
            if act_name is None:
                continue
            recs = sorted(recs, key=lambda t: t[0])
            arr = np.asarray([[r[1], r[2], r[3]] for r in recs], dtype=np.float32)
            if arr.shape[0] < window_size:
                continue
            for i in range(0, arr.shape[0] - window_size + 1, window_step):
                samples.append((arr[i : i + window_size], act_name))
        if samples:
            out[subject] = samples
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="datasets")
    ap.add_argument("--out-name", type=str, default="fed_wisdm_watch_8c_paper")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-clients", type=int, default=8)
    ap.add_argument("--window-size", type=int, default=200)
    ap.add_argument("--window-step", type=int, default=100)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--max-windows-per-subject", type=int, default=0)
    ap.add_argument("--sensor", type=str, default="watch_accel", choices=["watch_accel"])
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    rng = np.random.RandomState(args.seed)
    data_root = Path(args.data_root)
    raw_root = data_root / "WISDM_507_raw"
    inner_zip = ensure_inner_zip(raw_root)

    member = "wisdm-dataset/raw/watch/accel/"
    with zipfile.ZipFile(inner_zip, "r") as zf:
        act_name_by_code = load_activity_map(zf)
        file_names = sorted(
            n
            for n in zf.namelist()
            if n.startswith(member) and n.endswith(".txt") and "/." not in n
        )
        if not file_names:
            raise RuntimeError(f"no watch accel files found in {inner_zip}")

        all_rows: List[Tuple[int, str, int, float, float, float]] = []
        for name in file_names:
            with zf.open(name, "r") as fh:
                all_rows.extend(parse_sensor_rows(fh))

    subject_windows = build_subject_windows(
        all_rows,
        act_name_by_code=act_name_by_code,
        window_size=int(args.window_size),
        window_step=int(args.window_step),
    )
    subjects = sorted(subject_windows.keys())
    if not subjects:
        raise RuntimeError("no usable subject windows produced")

    class_names = sorted({act for samples in subject_windows.values() for _, act in samples})
    act_to_idx = {act: i for i, act in enumerate(class_names)}

    subject_train: Dict[int, List[Tuple[np.ndarray, int]]] = {}
    subject_test: Dict[int, List[Tuple[np.ndarray, int]]] = {}
    max_win = int(args.max_windows_per_subject or 0)

    for subject in subjects:
        samples = subject_windows[subject]
        rng.shuffle(samples)
        if max_win > 0 and len(samples) > max_win:
            samples = samples[:max_win]

        x_raw = np.stack([w for w, _ in samples], axis=0).astype(np.float32)
        y = np.asarray([act_to_idx[a] for _, a in samples], dtype=np.int64)
        idx = np.arange(len(samples))
        rng.shuffle(idx)
        n_test = int(round(len(idx) * float(args.test_ratio)))
        if len(idx) >= 2:
            n_test = min(max(n_test, 1), len(idx) - 1)
        else:
            n_test = 0
        test_idx = idx[:n_test]
        train_idx = idx[n_test:]
        if train_idx.size == 0:
            train_idx, test_idx = idx, np.asarray([], dtype=np.int64)

        x_train_raw = x_raw[train_idx]
        x_test_raw = x_raw[test_idx] if test_idx.size else np.zeros((0, x_raw.shape[1], x_raw.shape[2]), dtype=np.float32)
        y_train = y[train_idx]
        y_test = y[test_idx] if test_idx.size else np.zeros((0,), dtype=np.int64)

        x_train_flat = x_train_raw.reshape(x_train_raw.shape[0], -1)
        x_test_flat = x_test_raw.reshape(x_test_raw.shape[0], -1) if x_test_raw.shape[0] else np.zeros((0, x_train_flat.shape[1]), dtype=np.float32)
        x_train_norm, x_test_norm = normalize_with_train_stats(x_train_flat, x_test_flat)

        subject_train[subject] = [
            (encode_to_image28(x_train_norm[i].reshape(args.window_size, 3)), int(y_train[i]))
            for i in range(x_train_norm.shape[0])
        ]
        subject_test[subject] = [
            (encode_to_image28(x_test_norm[i].reshape(args.window_size, 3)), int(y_test[i]))
            for i in range(x_test_norm.shape[0])
        ]

    n_clients = min(max(1, int(args.n_clients)), len(subjects))
    shuffled_subjects = subjects[:]
    rng.shuffle(shuffled_subjects)
    groups = [g for g in chunk_list(shuffled_subjects, n_clients) if g]

    out_root = data_root / args.out_name
    if args.clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    clients = []
    for cid, grp in enumerate(groups):
        xs: List[np.ndarray] = []
        ys: List[int] = []
        for subject in grp:
            for x, y in subject_train.get(subject, []):
                xs.append(x)
                ys.append(y)
        if not xs:
            continue
        rel = f"clients/client_{cid:05d}/train.npz"
        write_npz(out_root / rel, np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64))
        clients.append(
            {
                "client_id": cid,
                "center_id": 0,
                "center_name": "wisdm_watch",
                "subject_ids": [int(v) for v in grp],
                "train_npz": rel,
            }
        )

    xs_test: List[np.ndarray] = []
    ys_test: List[int] = []
    for subject in subjects:
        for x, y in subject_test.get(subject, []):
            xs_test.append(x)
            ys_test.append(y)
    if xs_test:
        x_test = np.stack(xs_test, axis=0).astype(np.float32)
        y_test = np.asarray(ys_test, dtype=np.int64)
    else:
        x_test = np.zeros((0, 1, 28, 28), dtype=np.float32)
        y_test = np.zeros((0,), dtype=np.int64)
    write_npz(out_root / "global" / "test.npz", x_test, y_test)

    manifest = {
        "version": 1,
        "dataset": args.out_name,
        "source_dataset": "WISDM_507_watch_accel",
        "n_centers": 1,
        "centers": [{"center_id": 0, "center_name": "wisdm_watch"}],
        "n_clients": len(clients),
        "clients": clients,
        "num_classes": len(class_names),
        "class_names": class_names,
        "input_shape": [1, 28, 28],
        "global_test_npz": "global/test.npz",
        "split": {
            "seed": int(args.seed),
            "window_size": int(args.window_size),
            "window_step": int(args.window_step),
            "test_ratio": float(args.test_ratio),
            "max_windows_per_subject": max_win,
            "sensor": args.sensor,
        },
        "source": {
            "outer_zip": str(raw_root / OUTER_ZIP),
            "inner_zip": str(inner_zip),
            "raw_member_prefix": member,
            "n_subjects": len(subjects),
            "n_raw_files": len(file_names),
            "n_rows": len(all_rows),
        },
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    n_train = 0
    for c in clients:
        n_train += int(np.load(out_root / c["train_npz"], allow_pickle=False)["x"].shape[0])
    print(f"[done] wrote {out_root}/manifest.json")
    print(
        f"[done] n_clients={len(clients)}, subjects={len(subjects)}, "
        f"train_windows={n_train}, test_windows={int(x_test.shape[0])}, classes={len(class_names)}"
    )
    print(f"[done] class_names={class_names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
