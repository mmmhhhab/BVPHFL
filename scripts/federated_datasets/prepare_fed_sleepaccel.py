#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare federated SleepAccel / Apple Watch sleep dataset scaffold.

Expected local raw directory:
  datasets/SleepAccel_raw/

Supported subject files:
  - .npz with x/y or features/labels
  - .csv/.tsv/.parquet with a sleep-stage label column
  - .pkl containing DataFrame or dict{x,y} / dict{features,labels}

Recommended default label column:
  - sleep_stage

This scaffold assumes the user has already exported subject-wise, aligned
feature windows from the original sleep dataset.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common_fed_windowed import (
    discover_subject_files,
    encode_to_image28,
    materialize_grouped_dataset,
    normalize_with_train_stats,
    parse_drop_cols,
    split_subject_data,
    try_load_subject_file,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="datasets")
    ap.add_argument("--raw-subdir", type=str, default="SleepAccel_raw")
    ap.add_argument("--out-name", type=str, default="fed_sleepaccel_8c")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-clients", type=int, default=8)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--label-col", type=str, default="sleep_stage")
    ap.add_argument("--drop-cols", type=str, default="subject,subject_id,timestamp,session")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    raw_root = data_root / args.raw_subdir
    if not raw_root.exists():
        raise FileNotFoundError(f"raw root not found: {raw_root}")

    subject_files = discover_subject_files(raw_root, ["*.npz", "*.csv", "*.tsv", "*.parquet", "*.pkl", "*.pickle"])
    if not subject_files:
        raise RuntimeError(f"no subject files found under {raw_root}")

    drop_cols = parse_drop_cols(args.drop_cols)
    rng = np.random.RandomState(args.seed)
    subject_records = []
    class_names = None
    for fp in subject_files:
        x, y, cls = try_load_subject_file(fp, label_col=args.label_col, drop_cols=drop_cols)
        x_train, y_train, x_test, y_test = split_subject_data(x, y, args.test_ratio, rng)
        x_train, x_test = normalize_with_train_stats(x_train.astype(np.float32), x_test.astype(np.float32))
        subject_records.append({
            "subject_name": fp.stem,
            "x_train": encode_to_image28(x_train),
            "y_train": y_train,
            "x_test": encode_to_image28(x_test),
            "y_test": y_test,
        })
        if class_names is None or len(cls) > len(class_names):
            class_names = cls

    out_root = data_root / args.out_name
    manifest = materialize_grouped_dataset(
        out_root=out_root,
        dataset_name=args.out_name,
        source_dataset="SleepAccel",
        center_name="sleepaccel",
        class_names=class_names or [],
        subject_records=subject_records,
        n_clients=args.n_clients,
        seed=args.seed,
        source_meta={
            "raw_root": str(raw_root),
            "subject_files": [str(p) for p in subject_files],
            "task_label_col": args.label_col,
            "note": "Scaffold loader; expects pre-aligned/exported subject files.",
        },
        clean=args.clean,
    )
    print(f"[done] wrote {out_root / 'manifest.json'}")
    print(f"[done] n_clients={manifest['n_clients']}, n_subject_files={len(subject_files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
