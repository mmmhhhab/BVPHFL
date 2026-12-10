#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare federated NInFEA dataset from the PhysioNet Non-Invasive Fetal ECG Arrhythmia Database.

All records are from pregnant women, so the whole dataset already satisfies a female-only filter.
Task used here: record-window classification (arrhythmia vs non-arrhythmia) using windowed ECG segments.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common_fed_windowed import encode_to_image28, materialize_grouped_dataset, normalize_with_train_stats, split_subject_data

try:
    import wfdb  # type: ignore
except Exception as e:  # pragma: no cover
    wfdb = None
    WFDB_IMPORT_ERROR = e
else:
    WFDB_IMPORT_ERROR = None


def _load_record(record_path: Path, channels: int) -> np.ndarray:
    if wfdb is None:
        raise RuntimeError(
            f"wfdb is required for NInFEA preprocessing. Install with: pip install wfdb. import_error={WFDB_IMPORT_ERROR}"
        )
    rec = wfdb.rdrecord(str(record_path))
    sig = np.asarray(rec.p_signal, dtype=np.float32)
    if sig.ndim != 2 or sig.shape[1] < channels:
        raise RuntimeError(f"unexpected signal shape for {record_path}: {sig.shape}")
    return sig[:, :channels]


def _window_signal(sig: np.ndarray, label: int, window: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    xs = []
    ys = []
    for i in range(0, sig.shape[0] - window + 1, step):
        seg = sig[i : i + window].reshape(-1)
        xs.append(seg.astype(np.float32))
        ys.append(int(label))
    if not xs:
        raise RuntimeError("no windows created; reduce window size/step")
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="datasets")
    ap.add_argument("--raw-subdir", type=str, default="NInFEA_raw")
    ap.add_argument("--out-name", type=str, default="fed_ninfea_8c")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-clients", type=int, default=8)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--window-size", type=int, default=130)
    ap.add_argument("--window-step", type=int, default=65)
    ap.add_argument("--channels", type=int, default=5)
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    raw_root = data_root / args.raw_subdir
    if not raw_root.exists():
        raise FileNotFoundError(f"raw root not found: {raw_root}")

    records_file = raw_root / "RECORDS"
    if not records_file.exists():
        raise FileNotFoundError(f"missing RECORDS file under {raw_root}")

    rng = np.random.RandomState(args.seed)
    subject_records = []
    class_names = ["non_arrhythmia", "arrhythmia"]

    record_names = [line.strip() for line in records_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    for rec_name in record_names:
        rec_path = raw_root / rec_name
        sig = _load_record(rec_path, int(args.channels))
        label = 1 if rec_name.upper().startswith("ARR_") else 0
        x, y = _window_signal(sig, label=label, window=int(args.window_size), step=int(args.window_step))
        x_train, y_train, x_test, y_test = split_subject_data(x, y, args.test_ratio, rng)
        x_train, x_test = normalize_with_train_stats(x_train.astype(np.float32), x_test.astype(np.float32))
        subject_records.append({
            "subject_name": rec_name,
            "x_train": encode_to_image28(x_train),
            "y_train": y_train,
            "x_test": encode_to_image28(x_test),
            "y_test": y_test,
        })

    out_root = data_root / args.out_name
    manifest = materialize_grouped_dataset(
        out_root=out_root,
        dataset_name=args.out_name,
        source_dataset="NInFEA",
        center_name="ninfea",
        class_names=class_names,
        subject_records=subject_records,
        n_clients=args.n_clients,
        seed=args.seed,
        source_meta={
            "raw_root": str(raw_root),
            "female_only": True,
            "task_label_col": "record_arrhythmia",
            "window_size": int(args.window_size),
            "window_step": int(args.window_step),
            "channels": int(args.channels),
            "note": "All NInFEA records are maternal/fetal recordings from pregnant women.",
        },
        clean=args.clean,
    )
    print(f"[done] wrote {out_root / 'manifest.json'}")
    print(f"[done] n_clients={manifest['n_clients']}, n_subject_records={len(subject_records)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
