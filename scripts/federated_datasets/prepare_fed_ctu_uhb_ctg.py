#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare a federated CTU-UHB Intrapartum CTG dataset.

Dataset assumptions:
  - Raw root contains WFDB records (*.dat, *.hea) from PhysioNet CTU-UHB CTG.
  - Each record is one maternal case (female by definition for this dataset).
  - Binary label is derived from umbilical artery pH in the header.

Default task:
  low_pH = 1 if pH < 7.15 else 0

Features:
  windowed FHR + UC traces (2 channels), with per-record interpolation of zeros
  and per-record z-score normalization. A 392-sample window across 2 channels
  maps exactly into 1x28x28 after flattening (392 * 2 = 784).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from common_fed_windowed import chunk_list, encode_to_image28, write_npz

try:
    import wfdb  # type: ignore
except Exception as e:  # pragma: no cover
    wfdb = None
    WFDB_IMPORT_ERROR = e
else:
    WFDB_IMPORT_ERROR = None


PH_RE = re.compile(r"#pH\s+([0-9.]+)")


def _interp_zeros(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).copy()
    for j in range(x.shape[1]):
        col = x[:, j]
        bad = ~np.isfinite(col) | (col <= 0)
        if bad.all():
            x[:, j] = 0.0
            continue
        good_idx = np.flatnonzero(~bad)
        bad_idx = np.flatnonzero(bad)
        x[bad_idx, j] = np.interp(bad_idx.astype(np.float32), good_idx.astype(np.float32), col[good_idx]).astype(
            np.float32
        )
    return x


def _zscore_per_record(x: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=0, keepdims=True).astype(np.float32)
    std = x.std(axis=0, keepdims=True).astype(np.float32)
    std = np.where(std > 1e-6, std, 1.0).astype(np.float32)
    return ((x - mean) / std).astype(np.float32)


def _window_signal(sig: np.ndarray, label: int, window: int, step: int) -> Tuple[np.ndarray, np.ndarray]:
    xs: List[np.ndarray] = []
    ys: List[int] = []
    for i in range(0, sig.shape[0] - window + 1, step):
        seg = sig[i : i + window].reshape(-1)
        xs.append(seg.astype(np.float32))
        ys.append(int(label))
    if not xs:
        raise RuntimeError("no windows created; reduce window size/step")
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def _read_ph_from_header(hea_path: Path) -> float:
    txt = hea_path.read_text(encoding="utf-8", errors="ignore")
    m = PH_RE.search(txt)
    if not m:
        raise RuntimeError(f"missing pH in header: {hea_path}")
    return float(m.group(1))


def _load_record(record_path: Path) -> np.ndarray:
    if wfdb is None:
        raise RuntimeError(
            f"wfdb is required for CTU-UHB CTG preprocessing. Install with: pip install wfdb. import_error={WFDB_IMPORT_ERROR}"
        )
    rec = wfdb.rdrecord(str(record_path))
    sig = np.asarray(rec.p_signal, dtype=np.float32)
    if sig.ndim != 2 or sig.shape[1] < 2:
        raise RuntimeError(f"unexpected signal shape for {record_path}: {sig.shape}")
    sig = sig[:, :2]  # FHR, UC
    sig = _interp_zeros(sig)
    sig = _zscore_per_record(sig)
    return sig


def _stratified_record_split(record_items: Sequence[Tuple[str, int]], test_ratio: float, seed: int):
    rng = np.random.RandomState(seed)
    label_to_items: Dict[int, List[Tuple[str, int]]] = {}
    for item in record_items:
        label_to_items.setdefault(int(item[1]), []).append(item)
    train_items: List[Tuple[str, int]] = []
    test_items: List[Tuple[str, int]] = []
    for label, items in label_to_items.items():
        items = list(items)
        rng.shuffle(items)
        n = len(items)
        n_test = int(round(n * float(test_ratio)))
        if n >= 2:
            n_test = min(max(n_test, 1), n - 1)
        else:
            n_test = 0
        test_items.extend(items[:n_test])
        train_items.extend(items[n_test:])
    rng.shuffle(train_items)
    rng.shuffle(test_items)
    return train_items, test_items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="datasets")
    ap.add_argument("--raw-subdir", type=str, default="CTU_UHB_CTG_raw")
    ap.add_argument("--out-name", type=str, default="fed_ctu_uhb_ctg_8c")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-clients", type=int, default=8)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--window-size", type=int, default=392)
    ap.add_argument("--window-step", type=int, default=196)
    ap.add_argument("--ph-threshold", type=float, default=7.15)
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    raw_root = data_root / args.raw_subdir
    if not raw_root.exists():
        raise FileNotFoundError(f"raw root not found: {raw_root}")

    out_root = data_root / args.out_name
    if args.clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    record_names = [p.stem for p in sorted(raw_root.glob("*.hea")) if p.stem.isdigit()]
    if not record_names:
        raise RuntimeError(f"no .hea records found under {raw_root}")

    record_items: List[Tuple[str, int]] = []
    record_pH: Dict[str, float] = {}
    for rec in record_names:
        ph = _read_ph_from_header(raw_root / f"{rec}.hea")
        label = 1 if ph < float(args.ph_threshold) else 0
        record_items.append((rec, label))
        record_pH[rec] = ph

    train_records, test_records = _stratified_record_split(record_items, args.test_ratio, args.seed)
    if not train_records or not test_records:
        raise RuntimeError("train/test split failed; adjust test_ratio")

    # Build global test from held-out records only.
    test_x_parts: List[np.ndarray] = []
    test_y_parts: List[np.ndarray] = []
    for rec, label in test_records:
        sig = _load_record(raw_root / rec)
        xw, yw = _window_signal(sig, label, int(args.window_size), int(args.window_step))
        test_x_parts.append(encode_to_image28(xw))
        test_y_parts.append(yw)
    test_x = np.concatenate(test_x_parts, axis=0)
    test_y = np.concatenate(test_y_parts, axis=0)
    write_npz(out_root / "global" / "test.npz", test_x, test_y)

    # Assign train records to clients.
    train_ids = list(range(len(train_records)))
    groups = [g for g in chunk_list(train_ids, min(max(1, int(args.n_clients)), len(train_ids))) if g]
    clients = []
    for cid, grp in enumerate(groups):
        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        rec_names: List[str] = []
        for idx in grp:
            rec, label = train_records[idx]
            sig = _load_record(raw_root / rec)
            xw, yw = _window_signal(sig, label, int(args.window_size), int(args.window_step))
            xs.append(encode_to_image28(xw))
            ys.append(yw)
            rec_names.append(rec)
        xx = np.concatenate(xs, axis=0)
        yy = np.concatenate(ys, axis=0)
        rel = f"clients/client_{cid:05d}/train.npz"
        write_npz(out_root / rel, xx, yy)
        clients.append(
            {
                "client_id": cid,
                "center_id": 0,
                "center_name": "ctu_uhb_ctg",
                "subject_names": rec_names,
                "train_npz": rel,
            }
        )

    manifest = {
        "version": 1,
        "dataset": args.out_name,
        "source_dataset": "CTU-UHB Intrapartum CTG",
        "n_centers": 1,
        "centers": [{"center_id": 0, "center_name": "ctu_uhb_ctg"}],
        "n_clients": len(clients),
        "clients": clients,
        "num_classes": 2,
        "class_names": ["normal_pH", "low_pH"],
        "input_shape": [1, 28, 28],
        "global_test_npz": "global/test.npz",
        "split": {"seed": int(args.seed), "test_ratio": float(args.test_ratio), "split_type": "record_stratified"},
        "source": {
            "raw_root": str(raw_root),
            "female_only": True,
            "task_label_col": f"pH<{float(args.ph_threshold):.2f}",
            "window_size": int(args.window_size),
            "window_step": int(args.window_step),
            "n_records_total": len(record_items),
            "n_records_train": len(train_records),
            "n_records_test": len(test_records),
            "label_counts_total": {
                "normal_pH": int(sum(label == 0 for _, label in record_items)),
                "low_pH": int(sum(label == 1 for _, label in record_items)),
            },
            "label_counts_train": {
                "normal_pH": int(sum(label == 0 for _, label in train_records)),
                "low_pH": int(sum(label == 1 for _, label in train_records)),
            },
            "label_counts_test": {
                "normal_pH": int(sum(label == 0 for _, label in test_records)),
                "low_pH": int(sum(label == 1 for _, label in test_records)),
            },
            "note": "Record-level split. Label derived from header umbilical artery pH. Signals use FHR+UC only.",
        },
    }
    with (out_root / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[done] wrote {out_root / 'manifest.json'}")
    print(
        f"[done] total_records={len(record_items)} train_records={len(train_records)} "
        f"test_records={len(test_records)} n_clients={len(clients)}"
    )
    print(f"[done] test_windows={int(test_y.shape[0])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
