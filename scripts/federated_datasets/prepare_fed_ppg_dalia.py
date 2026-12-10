#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare federated PPG-DaLiA dataset scaffold.

Expected local raw directory (user-provided):
  datasets/PPG_DaLiA_raw/

Supported subject file formats in this scaffold:
  - .npz with x/y or features/labels
  - .csv/.tsv/.parquet with a label column
  - .pkl containing DataFrame or dict{x,y} / dict{features,labels}

Recommended task for this repository:
  - hr_zone classification (default), or
  - activity classification if the local export already contains activity labels.

This is a preparation scaffold. Official raw PPG-DaLiA adapters may still need
project-specific normalization before large-scale experiments.
"""
from __future__ import annotations

import argparse
import pickle
import re
import shutil
import zipfile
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


RAW_ZIP_NAME = "ppg_dalia.zip"


def _is_female_ppg_subject(subject_dir: Path) -> bool:
    quest = subject_dir / f"{subject_dir.name}_quest.csv"
    if not quest.exists():
        return False
    txt = quest.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"#\s*GENDER,\s*([A-Za-z])", txt, re.IGNORECASE)
    return bool(m and m.group(1).lower() == "f")


class Latin1Unpickler(pickle._Unpickler):
    def __init__(self, file):
        super().__init__(file)
        self.encoding = "latin1"


def _load_pickle_any(path: Path):
    with path.open("rb") as f:
        try:
            return pickle.load(f)
        except Exception:
            f.seek(0)
            return Latin1Unpickler(f).load()


def _load_pickle_from_zip(zip_path: Path, member: str):
    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(member, "r") as f:
            return Latin1Unpickler(f).load()


def _resample_numeric(arr: np.ndarray, target_len: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n = arr.shape[0]
    if n == target_len:
        return arr.astype(np.float32)
    if target_len <= 0:
        raise ValueError("target_len must be positive")
    out = np.zeros((target_len, arr.shape[1]), dtype=np.float32)
    edges = np.linspace(0, n, target_len + 1, dtype=np.int64)
    for i in range(target_len):
        s, e = int(edges[i]), int(edges[i + 1])
        if e <= s:
            idx = min(max(s, 0), n - 1)
            out[i] = arr[idx]
        else:
            out[i] = arr[s:e].mean(axis=0)
    return out


def _resample_categorical(arr: np.ndarray, target_len: int) -> np.ndarray:
    arr = np.asarray(arr).reshape(-1)
    n = arr.shape[0]
    if n == target_len:
        return arr.copy()
    out = np.zeros((target_len,), dtype=np.int64)
    edges = np.linspace(0, n, target_len + 1, dtype=np.int64)
    for i in range(target_len):
        s, e = int(edges[i]), int(edges[i + 1])
        if e <= s:
            idx = min(max(s, 0), n - 1)
            out[i] = int(arr[idx])
        else:
            seg = arr[s:e].astype(np.int64)
            vals, cnts = np.unique(seg, return_counts=True)
            out[i] = int(vals[np.argmax(cnts)])
    return out


def _hr_to_zone(hr: np.ndarray) -> np.ndarray:
    hr = np.asarray(hr, dtype=np.float32).reshape(-1)
    # Conservative fixed thresholds so zones are consistent across subjects.
    bins = np.digitize(hr, [90.0, 110.0, 130.0], right=False)
    return bins.astype(np.int64)


def _window_features(x: np.ndarray, y: np.ndarray, window: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"x/y length mismatch: {x.shape[0]} vs {y.shape[0]}")
    xs = []
    ys = []
    for i in range(0, x.shape[0] - window + 1, step):
        seg_x = x[i : i + window]
        seg_y = y[i : i + window]
        vals, cnts = np.unique(seg_y, return_counts=True)
        xs.append(seg_x.reshape(-1))
        ys.append(int(vals[np.argmax(cnts)]))
    if not xs:
        raise RuntimeError("no windows created; reduce window size/step")
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def _extract_zip_if_needed(raw_root: Path) -> Path:
    zip_path = raw_root / RAW_ZIP_NAME
    if not zip_path.exists():
        return raw_root
    extract_root = raw_root / "PPG_FieldStudy"
    if extract_root.exists():
        return extract_root
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_root)
    return extract_root


def _build_subject_records_from_official_raw(raw_root: Path, *, label_mode: str, window_size: int, window_step: int):
    subject_records = []
    class_names = None

    zip_path = raw_root / RAW_ZIP_NAME
    extract_root = _extract_zip_if_needed(raw_root)

    subject_pkls = sorted(extract_root.glob("S*/S*.pkl"))
    if not subject_pkls and zip_path.exists():
      with zipfile.ZipFile(zip_path, "r") as zf:
        members = sorted(n for n in zf.namelist() if n.endswith(".pkl") and "/S" in n)
      for member in members:
        data = _load_pickle_from_zip(zip_path, member)
        subject_name = Path(member).stem
        x, y, cls = _subject_to_xy(data, label_mode=label_mode, window_size=window_size, window_step=window_step)
        subject_records.append((subject_name, x, y))
        if class_names is None or len(cls) > len(class_names):
            class_names = cls
      return subject_records, class_names or []

    for fp in subject_pkls:
        data = _load_pickle_any(fp)
        x, y, cls = _subject_to_xy(data, label_mode=label_mode, window_size=window_size, window_step=window_step)
        subject_records.append((fp.stem, x, y))
        if class_names is None or len(cls) > len(class_names):
            class_names = cls
    return subject_records, class_names or []


def _subject_to_xy(data: dict, *, label_mode: str, window_size: int, window_step: int):
    wrist = data["signal"]["wrist"]
    target_len = int(np.asarray(data["label"]).shape[0])
    acc = _resample_numeric(np.asarray(wrist["ACC"]), target_len)
    bvp = _resample_numeric(np.asarray(wrist["BVP"]), target_len)
    eda = _resample_numeric(np.asarray(wrist["EDA"]), target_len)
    temp = _resample_numeric(np.asarray(wrist["TEMP"]), target_len)
    feats = np.concatenate([acc, bvp, eda, temp], axis=1).astype(np.float32)

    if label_mode == "activity":
        act = _resample_categorical(np.asarray(data["activity"]), target_len)
        x, y = _window_features(feats, act, window_size, window_step)
        class_names = [str(v) for v in sorted(np.unique(y).tolist())]
    else:
        hr = np.asarray(data["label"], dtype=np.float32).reshape(-1)
        zones = _hr_to_zone(hr)
        x, y = _window_features(feats, zones, window_size, window_step)
        class_names = ["zone0", "zone1", "zone2", "zone3"]
    return x, y, class_names


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="datasets")
    ap.add_argument("--raw-subdir", type=str, default="PPG_DaLiA_raw")
    ap.add_argument("--out-name", type=str, default="fed_ppg_dalia_8c")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-clients", type=int, default=8)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--label-col", type=str, default="hr_zone")
    ap.add_argument("--drop-cols", type=str, default="subject,subject_id,timestamp,hr")
    ap.add_argument("--window-size", type=int, default=32)
    ap.add_argument("--window-step", type=int, default=16)
    ap.add_argument("--female-only", action="store_true")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    raw_root = data_root / args.raw_subdir
    if not raw_root.exists():
        raise FileNotFoundError(f"raw root not found: {raw_root}")

    rng = np.random.RandomState(args.seed)
    subject_records = []
    class_names = []

    official_extract_root = raw_root / "PPG_FieldStudy"
    official_has_subject_pkls = official_extract_root.exists() and any(official_extract_root.glob("S*/S*.pkl"))
    official_has_zip = (raw_root / RAW_ZIP_NAME).exists()

    if official_has_subject_pkls or official_has_zip:
        label_mode = "activity" if str(args.label_col).strip().lower() == "activity" else "hr_zone"
        raw_subjects, class_names = _build_subject_records_from_official_raw(
            raw_root,
            label_mode=label_mode,
            window_size=int(args.window_size),
            window_step=int(args.window_step),
        )
        if not raw_subjects:
            raise RuntimeError(f"no subject files found under official PPG-DaLiA raw structure: {raw_root}")
        for subject_name, x, y in raw_subjects:
            if args.female_only and not _is_female_ppg_subject((raw_root / "PPG_FieldStudy" / subject_name)):
                continue
            x_train, y_train, x_test, y_test = split_subject_data(x, y, args.test_ratio, rng)
            x_train, x_test = normalize_with_train_stats(x_train.astype(np.float32), x_test.astype(np.float32))
            subject_records.append({
                "subject_name": subject_name,
                "x_train": encode_to_image28(x_train),
                "y_train": y_train,
                "x_test": encode_to_image28(x_test),
                "y_test": y_test,
            })
    else:
        subject_files = discover_subject_files(raw_root, ["*.npz", "*.csv", "*.tsv", "*.parquet", "*.pkl", "*.pickle"])
        if not subject_files:
            raise RuntimeError(f"no subject files found under {raw_root}")
        drop_cols = parse_drop_cols(args.drop_cols)
        inferred_classes = None
        for fp in subject_files:
            if args.female_only and not _is_female_ppg_subject(fp.parent):
                continue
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
            if inferred_classes is None or len(cls) > len(inferred_classes):
                inferred_classes = cls
        class_names = inferred_classes or []

    if not subject_records:
        raise RuntimeError("no subject records left after filtering")

    out_root = data_root / args.out_name
    manifest = materialize_grouped_dataset(
        out_root=out_root,
        dataset_name=args.out_name,
        source_dataset="PPG-DaLiA",
        center_name="ppg_dalia",
        class_names=class_names or [],
        subject_records=subject_records,
        n_clients=args.n_clients,
        seed=args.seed,
        source_meta={
            "raw_root": str(raw_root),
            "task_label_col": args.label_col,
            "window_size": int(args.window_size),
            "window_step": int(args.window_step),
            "female_only": bool(args.female_only),
            "note": "Supports both exported subject files and official ppg_dalia.zip raw structure.",
        },
        clean=args.clean,
    )
    print(f"[done] wrote {out_root / 'manifest.json'}")
    print(f"[done] n_clients={manifest['n_clients']}, n_subject_records={len(subject_records)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
